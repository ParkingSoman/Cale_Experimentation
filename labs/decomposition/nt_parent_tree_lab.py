#!/usr/bin/env python3
"""Parent-First Continuous-Tree Lab (`nt_parent_tree_lab.py`).

Tests the Neuron-Gating Parent-Closure Hypothesis at an exact `3.17%` (`166,400` channels)
zero-SGD budget on the constant Zero-Overlap Caveman Eval v2 (`PLE=ON`, zero trace reruns):

  - `M0_Baseline_Smooth`   : Existing `SIMPLE_AGENTIC_SP` smooth-decay mask (`12.3%` orphans)
  - `M1_BlindEarly_64ch`   : Blind earliest-rung prefix (`~L00-10 @ 64ch`, `L11-39` 100% deleted, `0%` orphans)
  - `M2_BlindEarly_32ch`   : Blind earliest-rung prefix (`~L00-20 @ 32ch`, `L21-39` 100% deleted, `0%` orphans)
  - `M3_LeafPeel_Uniform32`: Bottom-Up Leaf-Peeled Continuous Tree (`5,200` exp @ `32ch`, `0%` orphans, uneven branches)
  - `M4_LeafPeel_Tapered`  : Bottom-Up Leaf-Peeled Continuous Tree + early-rung priority & thick-trunk-to-thin-leaf taper (`0%` orphans)

Two fast stages:
  - Stage A (`--stage delete_only`): Pure Deletion (untouched parent weights on kept channels,
    `_SharedOnlyMLPBlock` on 0-routed layers, zero PCG/folding) -> isolates pure tree topology!
  - Stage B (`--stage fold_top2`): Exact Cholesky/PCG Fold-Up (`nt_warp_sub3b.py --mask-npz`)
    on `M0` control + top 2 winning tree masks from Stage A -> apples-to-apples Delete-Only vs Fold-Up!

Usage:
  python3 nt_parent_tree_lab.py --self-test
  out/fast/env/bin/python -Bu nt_parent_tree_lab.py --stage delete_only
  out/fast/env/bin/python -Bu nt_parent_tree_lab.py --stage fold_top2
"""
from __future__ import annotations

import argparse
import gc
import heapq
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "8")
os.environ.setdefault("OMP_NUM_THREADS", "8")

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

FAST_OUT = THIS_DIR / "out/neuron_tree/nt_fast"
TREE_MAP_NPZ = FAST_OUT / "tree_map/tree_map_selfplay_exit.npz"
UOI8_SCORES_NPZ = FAST_OUT / "pillar8_uoi/uoi8_scores_f32.npz"
SP_SCORES_NPZ = FAST_OUT / "importance/channel_scores_nt_sp_uncond_coherent.npz"
M0_CKPT_DIR = FAST_OUT / "clean_rcm/ckpt_SIMPLE_AGENTIC_SP_PLE_ON"
LAB_OUT = FAST_OUT / "parent_tree_lab"
MASKS_DIR = LAB_OUT / "masks"

N_LAYERS = 40
N_EXPERTS = 256
N_CHANNELS = 512
TARGET_BUDGET_CH = 166_400  # Exact match to SIMPLE_AGENTIC_SP (5200 tiles * 32ch = 3.1738%)
BANDS = [
    ("L00-03", 0, 4),
    ("L04-11", 4, 12),
    ("L12-19", 12, 20),
    ("L20-27", 20, 28),
    ("L28-35", 28, 36),
    ("L36-39", 36, 40),
]


# ---------------------------------------------------------------------------
# 1. Conserved Gating Tree Topology & Channel Score Loader (Pure CPU, <1s)
# ---------------------------------------------------------------------------

def load_gating_tree(tree_map_path: Path = TREE_MAP_NPZ) -> Dict[str, Any]:
    """Load exact conserved parent-child gating tree from `tree_map_selfplay_exit.npz`."""
    tm = np.load(tree_map_path)
    node_idx = tm["node_index"]          # (N, 3): kind, layer, unit
    dag_rung = tm["dag_rung"]
    fan_out = tm["fan_out"]
    rev_val = tm["rev_value"]
    top_open_node = tm["top_open_node"]  # (40, 256, 16)
    top_open_val = tm["top_open_val"]    # (40, 256, 16)
    route_hits = tm["route_hits"]        # (40, 256)
    route_w2 = tm["route_w2"]            # (40, 256)
    write_rms = tm["write_rms"][:, :N_EXPERTS]

    routed_kind = 4
    rung_le = np.zeros((N_LAYERS, N_EXPERTS), dtype=np.float32)
    fan_le = np.zeros((N_LAYERS, N_EXPERTS), dtype=np.float32)
    rev_le = np.zeros((N_LAYERS, N_EXPERTS), dtype=np.float32)
    for nid in np.flatnonzero(node_idx[:, 0] == routed_kind):
        _, l, e = node_idx[nid]
        rung_le[l, e] = dag_rung[nid]
        fan_le[l, e] = fan_out[nid]
        rev_le[l, e] = rev_val[nid]

    # Primary strictly-earlier routed opener parent for every expert (-1 if opened directly by backbone)
    parent_of = np.full((N_LAYERS, N_EXPERTS), -1, dtype=np.int32)
    children_of: List[List[int]] = [[] for _ in range(N_LAYERS * N_EXPERTS)]
    for l in range(N_LAYERS):
        for e in range(N_EXPERTS):
            u = l * N_EXPERTS + e
            best_p = -1
            best_v = 0.0
            for k in range(top_open_node.shape[2]):
                nid = int(top_open_node[l, e, k])
                val = float(top_open_val[l, e, k])
                if nid < 0 or val <= 0.0:
                    continue
                kd, pl, pe = int(node_idx[nid, 0]), int(node_idx[nid, 1]), int(node_idx[nid, 2])
                if kd == routed_kind and pl < l and val > best_v:
                    best_v = val
                    best_p = pl * N_EXPERTS + pe
            if best_p >= 0:
                parent_of[l, e] = best_p
                children_of[best_p].append(u)

    val_raw = (np.sqrt(np.maximum(route_w2, 0.0)) * write_rms).astype(np.float64)
    val_norm = val_raw / np.maximum(val_raw.mean(axis=1, keepdims=True), 1e-12)

    return dict(
        rung_le=rung_le,
        fan_le=fan_le,
        rev_le=rev_le,
        route_hits=route_hits,
        val_raw=val_raw,
        val_norm=val_norm,
        parent_of=parent_of,
        children_of=children_of,
    )


def load_channel_scores() -> np.ndarray:
    """Load clean (40, 256, 512) channel importance for intra-expert top-k channel selection."""
    uoi = np.load(UOI8_SCORES_NPZ)["UoI_Sum_Geo"].astype(np.float32)
    # Normalize per-expert and add tiny tie-breaker from self-play S_place so even rare early experts rank cleanly
    if SP_SCORES_NPZ.exists():
        sp_p = np.load(SP_SCORES_NPZ)["S_place"].astype(np.float32)
        sp_scale = np.maximum(sp_p.max(axis=2, keepdims=True), 1e-12)
        u_scale = np.maximum(uoi.max(axis=2, keepdims=True), 1e-12)
        return (uoi / u_scale) + 0.05 * (sp_p / sp_scale)
    return uoi


def allocate_channels_from_counts(ch_counts: np.ndarray, ch_scores: np.ndarray) -> np.ndarray:
    """Given `(40, 256)` integer channel counts per expert, return `(40, 256, 512)` bool `drop` mask."""
    drop = np.ones((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=bool)
    for l in range(N_LAYERS):
        for e in range(N_EXPERTS):
            k = int(ch_counts[l, e])
            if k <= 0:
                continue
            if k >= N_CHANNELS:
                drop[l, e, :] = False
            else:
                top_c = np.argpartition(ch_scores[l, e], N_CHANNELS - k)[-k:]
                drop[l, e, top_c] = False
    return drop


def count_orphans(exp_live: np.ndarray, parent_of: np.ndarray) -> int:
    orph = 0
    for l in range(N_LAYERS):
        for e in np.flatnonzero(exp_live[l]):
            p = int(parent_of[l, e])
            if p >= 0 and not exp_live[p // N_EXPERTS, p % N_EXPERTS]:
                orph += 1
    return orph


def audit_mask_topology(name: str, drop: np.ndarray, tree: Dict[str, Any]) -> Dict[str, Any]:
    keep = ~drop
    ch_kept = keep.sum(axis=2)
    exp_live = ch_kept > 0
    tot_ch = int(ch_kept.sum())
    tot_exp = int(exp_live.sum())
    orph = count_orphans(exp_live, tree["parent_of"])
    fan_alive = 100.0 * float(tree["fan_le"][exp_live].sum() / max(tree["fan_le"].sum(), 1e-12))
    band_ch_pct = {
        bn: round(100.0 * float(ch_kept[lo:hi].sum()) / max(tot_ch, 1), 1)
        for bn, lo, hi in BANDS
    }
    band_live_pct = {
        bn: round(100.0 * float(exp_live[lo:hi].mean()), 1)
        for bn, lo, hi in BANDS
    }
    active_layers = int((ch_kept.sum(axis=1) > 0).sum())
    return dict(
        name=name,
        total_ch=tot_ch,
        keep_pct=round(100.0 * tot_ch / (N_LAYERS * N_EXPERTS * N_CHANNELS), 4),
        live_experts=tot_exp,
        active_layers=active_layers,
        orphans=orph,
        orphan_pct=round(100.0 * orph / max(tot_exp, 1), 2),
        fan_out_alive_pct=round(fan_alive, 1),
        band_ch_share_pct=band_ch_pct,
        band_live_exp_pct=band_live_pct,
    )


# ---------------------------------------------------------------------------
# 2. Parent-Closed Continuous-Tree Mask Builders (Exact 166,400 Channels!)
# ---------------------------------------------------------------------------

def _peel_leaves_to_k(tree: Dict[str, Any], score_le: np.ndarray, target_k: int) -> np.ndarray:
    """Bottom-Up Leaf Peeling: repeatedly drop the lowest-value current LEAF until `target_k` remain.

    Mathematically guarantees 0 orphans (a parent is NEVER dropped while any child is alive).
    """
    parent_of = tree["parent_of"]
    children_of = tree["children_of"]
    score_flat = score_le.astype(np.float64).ravel()

    alive = np.ones(N_LAYERS * N_EXPERTS, dtype=bool)
    deg = np.array([len(children_of[u]) for u in range(N_LAYERS * N_EXPERTS)], dtype=np.int32)
    heap = [(float(score_flat[u]), u) for u in range(N_LAYERS * N_EXPERTS) if deg[u] == 0]
    heapq.heapify(heap)
    n_alive = N_LAYERS * N_EXPERTS

    while heap and n_alive > target_k:
        _sc, u = heapq.heappop(heap)
        if (not alive[u]) or deg[u] > 0:
            continue
        alive[u] = False
        n_alive -= 1
        p = int(parent_of[u // N_EXPERTS, u % N_EXPERTS])
        if p >= 0 and alive[p]:
            deg[p] -= 1
            if deg[p] == 0:
                heapq.heappush(heap, (float(score_flat[p]), p))
    assert n_alive == target_k, (n_alive, target_k)
    return alive.reshape(N_LAYERS, N_EXPERTS)


def _blind_early_prefix(tree: Dict[str, Any], target_k: int) -> np.ndarray:
    """Blind earliest-rung prefix (parent-closed): keep the earliest `target_k` experts by `(layer, dag_rung, -fan_out)`."""
    # Because every parent strictly satisfies `pl < l`, sorting by `(l, dag_rung, -fan_out)`
    # guarantees that all strictly earlier layers are 100% alive -> 0 orphans!
    parent_of = tree["parent_of"]
    rung_le = tree["rung_le"]
    fan_le = tree["fan_le"]

    order = sorted(
        range(N_LAYERS * N_EXPERTS),
        key=lambda u: (u // N_EXPERTS, float(rung_le[u // N_EXPERTS, u % N_EXPERTS]), -float(fan_le[u // N_EXPERTS, u % N_EXPERTS])),
    )
    alive = np.zeros(N_LAYERS * N_EXPERTS, dtype=bool)
    for u in order[:target_k]:
        alive[u] = True
    exp_live = alive.reshape(N_LAYERS, N_EXPERTS)
    assert count_orphans(exp_live, parent_of) == 0, "Blind prefix should have 0 orphans!"
    return exp_live


def build_tapered_leafpeel_counts(tree: Dict[str, Any], target_ch: int = TARGET_BUDGET_CH) -> np.ndarray:
    """Continuous Rooted Subtree + Thick-Trunk-to-Thin-Leaf Taper (`0` orphans, exact `target_ch`!).

    - Scores experts with early-rung priority: `val_norm / (dag_rung ** 1.0)`.
    - Peels leaves bottom-up to a continuous tree, allocating thicker trunks near the root
      (`96ch` on `L00-03`, `64ch` on `L04-11`, `32ch` on surviving deep branches `L12-39`).
    - Exact binary/step search on `K_experts` + boundary tile adjustment hits `target_ch` exactly.
    """
    score_early = tree["val_norm"] / np.maximum(tree["rung_le"].astype(np.float64), 1.0)
    tile_by_layer = np.array([96] * 4 + [64] * 8 + [32] * 28, dtype=np.int32)

    # Peel leaves one-by-one until total tapered channels <= target_ch
    parent_of = tree["parent_of"]
    children_of = tree["children_of"]
    score_flat = score_early.ravel()

    alive = np.ones(N_LAYERS * N_EXPERTS, dtype=bool)
    deg = np.array([len(children_of[u]) for u in range(N_LAYERS * N_EXPERTS)], dtype=np.int32)
    heap = [(float(score_flat[u]), u) for u in range(N_LAYERS * N_EXPERTS) if deg[u] == 0]
    heapq.heapify(heap)
    cur_ch = int(sum(int(tile_by_layer[l]) * N_EXPERTS for l in range(N_LAYERS)))

    while heap and cur_ch > target_ch:
        _sc, u = heapq.heappop(heap)
        if (not alive[u]) or deg[u] > 0:
            continue
        alive[u] = False
        cur_ch -= int(tile_by_layer[u // N_EXPERTS])
        p = int(parent_of[u // N_EXPERTS, u % N_EXPERTS])
        if p >= 0 and alive[p]:
            deg[p] -= 1
            if deg[p] == 0:
                heapq.heappush(heap, (float(score_flat[p]), p))

    exp_live = alive.reshape(N_LAYERS, N_EXPERTS)
    ch_counts = np.where(exp_live, tile_by_layer[:, None], 0).astype(np.int32)

    # Exact tiny remainder adjustment (at most 1-2 tiles of 32ch) on highest-score alive trunk experts
    rem = target_ch - int(ch_counts.sum())
    if rem > 0:
        assert rem % 32 == 0, rem
        n_add = rem // 32
        cands = [u for u in np.flatnonzero(alive) if ch_counts[u // N_EXPERTS, u % N_EXPERTS] + 32 <= 128]
        cands.sort(key=lambda u: -float(score_flat[u]))
        for u in cands[:n_add]:
            ch_counts[u // N_EXPERTS, u % N_EXPERTS] += 32

    assert int(ch_counts.sum()) == target_ch, (int(ch_counts.sum()), target_ch)
    assert count_orphans(ch_counts > 0, parent_of) == 0
    return ch_counts


def build_all_tree_masks(*, save_to_disk: bool = True) -> Tuple[Dict[str, np.ndarray], List[Dict[str, Any]]]:
    """Construct all 5 exact-3.17% (`166,400` ch) masks and verify invariants."""
    tree = load_gating_tree()
    ch_scores = load_channel_scores()
    masks: Dict[str, np.ndarray] = {}

    # M0: Baseline smooth mask from ckpt_SIMPLE_AGENTIC_SP_PLE_ON
    if M0_CKPT_DIR.exists():
        masks["M0_Baseline_Smooth"] = np.stack(
            [np.load(M0_CKPT_DIR / f"L{l:02d}.npz")["drop_l"].astype(bool) for l in range(N_LAYERS)],
            axis=0,
        )

    # M1: Blind Earliest-Rung Prefix @ 64ch (2,600 experts = ~L00-10, L11-39 100% pure-deleted!)
    live_m1 = _blind_early_prefix(tree, TARGET_BUDGET_CH // 64)
    masks["M1_BlindEarly_64ch"] = allocate_channels_from_counts(live_m1.astype(np.int32) * 64, ch_scores)

    # M2: Blind Earliest-Rung Prefix @ 32ch (5,200 experts = ~L00-20, L21-39 100% pure-deleted!)
    live_m2 = _blind_early_prefix(tree, TARGET_BUDGET_CH // 32)
    masks["M2_BlindEarly_32ch"] = allocate_channels_from_counts(live_m2.astype(np.int32) * 32, ch_scores)

    # M3: Bottom-Up Leaf-Peeled Continuous Tree @ uniform 32ch (5,200 experts, 0% orphans, uneven branches)
    live_m3 = _peel_leaves_to_k(tree, tree["val_norm"], TARGET_BUDGET_CH // 32)
    masks["M3_LeafPeel_Uniform32"] = allocate_channels_from_counts(live_m3.astype(np.int32) * 32, ch_scores)

    # M4: Bottom-Up Leaf-Peeled Continuous Tree + Thick-Trunk-to-Thin-Leaf Taper (0% orphans)
    counts_m4 = build_tapered_leafpeel_counts(tree, TARGET_BUDGET_CH)
    masks["M4_LeafPeel_Tapered"] = allocate_channels_from_counts(counts_m4, ch_scores)

    audits: List[Dict[str, Any]] = []
    if save_to_disk:
        MASKS_DIR.mkdir(parents=True, exist_ok=True)
    for name, drop in masks.items():
        aud = audit_mask_topology(name, drop, tree)
        assert aud["total_ch"] == TARGET_BUDGET_CH, f"{name} budget mismatch: {aud['total_ch']}"
        if name != "M0_Baseline_Smooth":
            assert aud["orphans"] == 0, f"{name} violated 0-orphan parent closure: {aud['orphans']}"
        audits.append(aud)
        if save_to_disk:
            np.savez(MASKS_DIR / f"{name}.npz", drop=drop.astype(bool))
    return masks, audits


# ---------------------------------------------------------------------------
# 3. Stage A: Ultra-Fast Pure-Deletion Runner (Zero Folding / Zero PCG)
# ---------------------------------------------------------------------------

def apply_pure_delete_mask(e: Any, drop: np.ndarray, *, dmask: bool = False, bits: int = 6) -> Dict[str, Any]:
    """Apply exact `(40, 256, 512)` Pure Deletion onto resident `PLE=ON` parent (0 folding, 0 PCG)."""
    import mlx.core as mx
    import mlx.nn as nn
    from nt_pack import PureDeleteMLPBlock, pack_aligned
    from rung_delete import delete as delete_writes

    class _SharedOnlyMLPBlock(nn.Module):
        """Fast 0-routed MLP block for 100%-deleted layers (keeps untouched shared_expert only!)."""
        def __init__(self, orig_mlp):
            super().__init__()
            self.shared_expert = orig_mlp.shared_expert
            self.shared_expert_gate = orig_mlp.shared_expert_gate

        def __call__(self, x):
            sc = mx.sigmoid(self.shared_expert_gate(x).astype(mx.float32))
            return (self.shared_expert(x).astype(mx.float32) * sc).astype(x.dtype)

    t0 = time.monotonic()
    n_zero_layers = 0
    for i, blk in enumerate(e.model.model.layers):
        drop_l = drop[i].astype(bool)
        if drop_l.all():
            blk["mlp"] = _SharedOnlyMLPBlock(blk.mlp)
            n_zero_layers += 1
            continue
        sw_orig = blk.mlp.switch_mlp
        writes, _, _ = delete_writes(sw_orig, drop_l)
        sw_new = pack_aligned(sw_orig, drop_l, writes, bias=None, bits=bits, tile=32, fused_1shot=True)
        dead_np = drop_l.all(axis=1)
        dm_mx = mx.array(dead_np) if (dmask and dead_np.any()) else None
        blk["mlp"] = PureDeleteMLPBlock(blk.mlp, sw_new, dead_expert_mask=dm_mx)
        del sw_orig, writes
    gc.collect()
    mx.clear_cache()
    return dict(n_zero_layers=n_zero_layers, dmask=bool(dmask), apply_s=round(time.monotonic() - t0, 2))


def run_stage_delete_only(
    *,
    arms: Optional[List[str]] = None,
    dmask: bool = False,
    task_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Run Pure-Deletion bakeoff on `M0–M4` with `probe_fast` + Constant Zero-Overlap Eval v2."""
    import mlx.core as mx
    from nt_caveman_eval import eval_engine_on_caveman_suite
    from nt_fast_engine import ensure_ref_probs, fast_resident, probe_fast
    from tree_run import worker

    LAB_OUT.mkdir(parents=True, exist_ok=True)
    masks, audits = build_all_tree_masks(save_to_disk=True)
    audit_by_name = {a["name"]: a for a in audits}
    arm_names = [a for a in (arms or list(masks.keys())) if a in masks]

    results: List[Dict[str, Any]] = []
    with worker():
        ref_probs = ensure_ref_probs()
        for name in arm_names:
            print(f"\n==================== STAGE 3A PURE DELETE: {name} (dmask={int(dmask)}) ====================", flush=True)
            e = fast_resident()
            e._ple_off = False
            app_info = apply_pure_delete_mask(e, masks[name], dmask=dmask)
            pr = probe_fast(e, ref_probs)
            print(
                f"  [probe_fast] KL={pr['kl']:.4f} NLL={pr['nll']:.4f} (parent={pr['parent_nll']:.4f}) "
                f"hits={pr['hits']}/{pr['total']} | zero_layers={app_info['n_zero_layers']} | apply={app_info['apply_s']}s",
                flush=True,
            )
            tag = f"v2_puredel_{name}_dm{int(dmask)}"
            ev = eval_engine_on_caveman_suite(
                e,
                tag=tag,
                model_label=f"PureDel:{name}",
                suite_version="v2",
                ple_off=False,
                task_ids=task_ids,
                temperature=0.0,
                verbose=True,
            )
            results.append(dict(
                arm=name,
                mode="delete_only",
                dmask=bool(dmask),
                topology=audit_by_name[name],
                apply=app_info,
                probe=pr,
                eval_tag=tag,
                summary=ev["summary"],
            ))
            del e
            gc.collect()
            mx.clear_cache()

    out_json = LAB_OUT / f"results_delete_only_dm{int(dmask)}.json"
    out_md = LAB_OUT / f"RESULTS_delete_only_dm{int(dmask)}.md"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    out_md.write_text(_render_summary_md("Stage 3A: Pure-Deletion Parent-First Tree Bakeoff", results), encoding="utf-8")
    print(f"\n[DONE Stage 3A] Saved:\n  {out_json}\n  {out_md}", flush=True)
    return dict(results=results, json_path=str(out_json), md_path=str(out_md))


def _render_summary_md(title: str, rows: List[Dict[str, Any]]) -> str:
    lines = [
        f"# {title}",
        "",
        "| Arm | Mode | Orphans | `fan_out` Alive | Active Layers | `KL` | `Hits/128` | **Eval v2** | Logic | Search | Epist | Agentic | Autopsy |",
        "|---|---|---:|---:|---:|---:|---:|:---:|:---:|:---:|:---:|:---:|---|",
    ]
    for r in rows:
        top = r["topology"]
        pr = r["probe"]
        sm = r["summary"]
        bg = sm["by_group"]
        lines.append(
            f"| `{r['arm']}` | `{r['mode']}` | {top['orphans']} ({top['orphan_pct']}%) | "
            f"{top['fan_out_alive_pct']}% | {top['active_layers']}/40 | "
            f"{pr['kl']:.4f} | {pr['hits']}/{pr['total']} | **{sm['score_str']}** | "
            f"{bg.get('logic','-')} | {bg.get('search','-')} | {bg.get('epistemic','-')} | {bg.get('agentic','-')} | "
            f"`{sm['audit_counts']}` |"
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 4. Stage B: Tree Folding (`Fold-Up`) Comparison via `nt_warp_sub3b.py --mask-npz`
# ---------------------------------------------------------------------------

def run_stage_fold(arms: List[str], *, dmask: bool = False) -> Dict[str, Any]:
    """Fold dropped children into the surviving parent-closed tree masks & evaluate on Eval v2."""
    import mlx.core as mx
    from nt_a2_ckpt import load_a2_checkpoint
    from nt_caveman_eval import eval_engine_on_caveman_suite
    from nt_fast_engine import ensure_ref_probs, probe_fast
    from tree_run import worker

    LAB_OUT.mkdir(parents=True, exist_ok=True)
    masks, audits = build_all_tree_masks(save_to_disk=True)
    audit_by_name = {a["name"]: a for a in audits}
    py_exe = str(THIS_DIR / "out/fast/env/bin/python")
    dye_rel = "out/neuron_tree/nt_fast/agentic_selfplay/agentic_selfplay_v1.json"

    results: List[Dict[str, Any]] = []
    for name in arms:
        assert name in masks, f"Unknown arm {name}"
        mask_p = MASKS_DIR / f"{name}.npz"
        if name == "M0_Baseline_Smooth" and M0_CKPT_DIR.exists():
            tag_ckpt = "SIMPLE_AGENTIC_SP_PLE_ON"
            ckpt_dir = M0_CKPT_DIR
        else:
            tag_ckpt = f"FOLD_{name}_dm{int(dmask)}"
            ckpt_dir = FAST_OUT / "clean_rcm" / f"ckpt_{tag_ckpt}"

        if not (ckpt_dir / "meta.json").exists():
            cmd = [
                py_exe, "-Bu", str(THIS_DIR / "nt_warp_sub3b.py"),
                "--preset", "CLEAN_40L_RAGGED_PLE128",
                "--ple-on",
                "--dye", dye_rel,
                "--mask-npz", str(mask_p),
                "--tag", tag_ckpt,
            ]
            if dmask:
                cmd.append("--mask-dead-experts")
            print(f"\n=== [Stage 3B Fold-Up Build] {' '.join(cmd)} ===", flush=True)
            subprocess.run(cmd, cwd=str(THIS_DIR), check=True)

        with worker():
            ref_probs = ensure_ref_probs()
            e, _meta = load_a2_checkpoint(ckpt_dir, ple_off=False)
            e._ple_off = False
            pr = probe_fast(e, ref_probs)
            eval_tag = f"v2_fold_{name}_dm{int(dmask)}"
            ev = eval_engine_on_caveman_suite(
                e,
                tag=eval_tag,
                model_label=f"Fold:{name}",
                suite_version="v2",
                ple_off=False,
                temperature=0.0,
                verbose=True,
            )
            results.append(dict(
                arm=name,
                mode="fold_up",
                dmask=bool(dmask),
                topology=audit_by_name[name],
                probe=pr,
                eval_tag=eval_tag,
                summary=ev["summary"],
            ))
            del e
            gc.collect()
            mx.clear_cache()

    out_json = LAB_OUT / f"results_fold_dm{int(dmask)}.json"
    out_md = LAB_OUT / f"RESULTS_fold_dm{int(dmask)}.md"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    out_md.write_text(_render_summary_md("Stage 3B: Fold-Up Parent-First Tree Comparison", results), encoding="utf-8")
    print(f"\n[DONE Stage 3B] Saved:\n  {out_json}\n  {out_md}", flush=True)
    return dict(results=results, json_path=str(out_json), md_path=str(out_md))


# ---------------------------------------------------------------------------
# 5. Pure-CPU Self-Test (<3s, Zero Metal)
# ---------------------------------------------------------------------------

def run_self_test() -> None:
    print("=== Pure-CPU Self-Test: nt_parent_tree_lab.py ===", flush=True)
    masks, audits = build_all_tree_masks(save_to_disk=True)
    print(f"  Built & saved {len(masks)} exact-3.17% ({TARGET_BUDGET_CH:,} ch) masks to {MASKS_DIR}:")
    for a in audits:
        print(
            f"    {a['name']:<22s} | live={a['live_experts']:4d} | layers={a['active_layers']:2d}/40 | "
            f"orphans={a['orphans']:3d} ({a['orphan_pct']:4.1f}%) | fan_out={a['fan_out_alive_pct']:5.1f}% | "
            f"bands_ch={a['band_ch_share_pct']}"
        )
        assert a["total_ch"] == TARGET_BUDGET_CH
        if a["name"] != "M0_Baseline_Smooth":
            assert a["orphans"] == 0
    print("  [PASS] All 5 masks verified exact budget, 0% orphans on M1-M4, saved for Pure-Delete & Fold-Up!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Parent-First Continuous-Tree Lab (Delete-Only vs Fold-Up)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--stage", choices=["delete_only", "fold"], default="delete_only")
    ap.add_argument("--arms", nargs="*", default=None)
    ap.add_argument("--dmask", action="store_true", help="Mask dead experts out of router softmax (default False = pure untouched routing)")
    ap.add_argument("--tasks", nargs="*", default=None)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return
    if args.stage == "delete_only":
        run_stage_delete_only(arms=args.arms, dmask=args.dmask, task_ids=args.tasks)
    else:
        fold_arms = args.arms or ["M0_Baseline_Smooth", "M3_LeafPeel_Uniform32", "M4_LeafPeel_Tapered"]
        run_stage_fold(fold_arms, dmask=args.dmask)


if __name__ == "__main__":
    main()
