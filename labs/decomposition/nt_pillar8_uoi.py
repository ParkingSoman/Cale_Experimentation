#!/usr/bin/env python3
"""8-Pillar Ultra-Diverse Union-of-Intersections Single-Arm `<3B` Discovery (`nt_pillar8_uoi.py`).

Core Hypothesis:
    Core = Union_{p=1..8} ( Intersection_{t in Pillar p} Trace_t )

Every pillar p in {1..8} has maximum internal surface diversity (16 distinct domains/formats;
16 real programming/formal languages in P7; 16 distinct mock tool schemas in P8) so within-pillar
intersection cancels surface quirks and isolates Principle p alone.

Strictly ZERO anti-traces, ZERO folding, ZERO SGD, and ONE single `<3B` arm (`UoI_Sum_Geo` at 3.2%
MoE = 166,912 channels = ~2.99B standalone, dead-expert router mask ON).

Usage:
  python3 nt_pillar8_uoi.py --self-test
  python3 nt_pillar8_uoi.py --measure
  python3 nt_pillar8_uoi.py --eval-single-arm [--full-eval] [--ple-mode on|sple128]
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
from typing import Any, Dict, List, Sequence, Tuple

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from nt_pillar7_uoi import _equalize_group_maps_preserve_layer_scale, compute_uoi_layer
from nt_pillar8_diverse import EVAL_OVERLAP_RE, PILLAR_NAMES_8
from nt_trace_intersection import (
    D_MODEL,
    FAST_OUT,
    IM_END_ID,
    LAYER_CHANNELS,
    N_CHANNELS,
    N_EXPERTS,
    N_LAYERS,
    PULLBACK_PATH,
    THINK_CLOSE_ID,
    THINK_OPEN_ID,
    TOTAL_CHANNELS,
    compute_layer_core_masks,
    intersection_scores_from_matrix,
    jaccard_top_k,
    params_for_channels,
    select_global_tiles,
)

PILLAR_SHORT_8: Dict[str, str] = {
    "p1_abstraction": "P1_Abstract",
    "p2_deduction": "P2_Deduct",
    "p3_abduction": "P3_Abduct",
    "p4_falsification": "P4_Falsify",
    "p5_causal": "P5_Causal",
    "p6_epistemic": "P6_Epist",
    "p7_formalization_multilang": "P7_MultiLang",
    "p8_tool_calling_multischema": "P8_MultiTool",
}

OUT_DIR = FAST_OUT / "pillar8_uoi"
DEFAULT_CORPUS = OUT_DIR / "diverse_8pillar_v1.json"


# =============================================================================
# 1. Corpus Loader (Strictly 0 Anti-Traces, 8 Ultra-Diverse Pillars)
# =============================================================================

def load_pillar8_corpus(corpus_path: Path = DEFAULT_CORPUS) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    assert corpus_path.exists(), f"Missing 8-pillar trace bank: {corpus_path}"
    d = json.loads(corpus_path.read_text(encoding="utf-8"))
    assert "antidye_trails" not in d and int(d.get("n_antidye", 0)) == 0, "Zero anti-traces required!"

    p_set = set(PILLAR_NAMES_8)
    by_pillar: Dict[str, List[Dict[str, Any]]] = {p: [] for p in PILLAR_NAMES_8}
    for t in d["bright_trails"]:
        k = str(t.get("kind", ""))
        if k not in p_set:
            continue
        ids = [int(x) for x in t["ids"]]
        assert THINK_OPEN_ID in ids and THINK_CLOSE_ID in ids and ids[-1] == IM_END_ID, (
            f"Incomplete trail {t.get('id')} ({k})"
        )
        by_pillar[k].append(dict(id=str(t["id"]), pillar=k, ids=ids))

    traces: List[Dict[str, Any]] = []
    pillar_indices: List[np.ndarray] = []
    split_a_by_pillar: List[np.ndarray] = []
    split_b_by_pillar: List[np.ndarray] = []

    for p in PILLAR_NAMES_8:
        rows = sorted(by_pillar[p], key=lambda r: r["id"])
        assert len(rows) >= 6, f"Pillar {p} has too few complete traces ({len(rows)})"
        start = len(traces)
        traces.extend(rows)
        idxs = np.arange(start, start + len(rows), dtype=np.int32)
        pillar_indices.append(idxs)
        split_a_by_pillar.append(idxs[0::2])
        split_b_by_pillar.append(idxs[1::2])

    meta = dict(
        source=str(corpus_path),
        antidye_count=0,
        n_total=len(traces),
        total_tokens=int(sum(len(t["ids"]) for t in traces)),
        pillars=list(PILLAR_NAMES_8),
        pillar_counts={p: int(len(by_pillar[p])) for p in PILLAR_NAMES_8},
        pillar_tokens={p: int(sum(len(r["ids"]) for r in by_pillar[p])) for p in PILLAR_NAMES_8},
        pillar_indices=[x.tolist() for x in pillar_indices],
        split_a_by_pillar=[x.tolist() for x in split_a_by_pillar],
        split_b_by_pillar=[x.tolist() for x in split_b_by_pillar],
        trace_ids=[t["id"] for t in traces],
        trace_pillars=[t["pillar"] for t in traces],
        trace_lens=[len(t["ids"]) for t in traces],
    )
    return traces, meta


# =============================================================================
# 2. Pure-CPU Self-Test
# =============================================================================

def run_self_test(corpus_path: Path = DEFAULT_CORPUS) -> None:
    print("=== Pure-CPU Self-Test: nt_pillar8_uoi.py ===", flush=True)
    G, T_p = 8, 8
    N_syn = G * T_p
    groups = [np.arange(g * T_p, (g + 1) * T_p, dtype=np.int32) for g in range(G)]
    E_syn = np.zeros((5, N_syn), dtype=np.float64)
    E_syn[0, :] = 10.0                # Universal across all 8 pillars
    E_syn[1, groups[6]] = 10.0        # Pure P7 multi-language specialist
    E_syn[2, groups[7]] = 10.0        # Pure P8 multi-schema tool specialist
    E_syn[3, 0] = 80.0                # Single-trace surface spike
    E_syn[4, :] = 0.01                # Flat dust

    cm = compute_layer_core_masks(E_syn, (0.80, 0.90, 0.95))
    uoi = compute_uoi_layer(E_syn, groups, cm)
    assert uoi["Sum_Geo"][0] > uoi["Sum_Geo"][1] > 100.0 * uoi["Sum_Geo"][3]
    assert uoi["Sum_Geo"][2] > 100.0 * uoi["Sum_Geo"][3]
    assert uoi["Sum_Geo"][2] > 50.0 * uoi["Sum_Geo"][4]
    print("  [PASS] Test 1: 8-Pillar UoI recovers Universal + P7 + P8 specialists while crushing Spike & Dust", flush=True)

    if corpus_path.exists():
        traces, meta = load_pillar8_corpus(corpus_path)
        assert meta["antidye_count"] == 0 and len(meta["pillars"]) == 8
        print(
            f"  [PASS] Test 2: Real 8-pillar bank verified ({meta['n_total']} traces, "
            f"{meta['total_tokens']:,} toks, counts={meta['pillar_counts']})",
            flush=True,
        )
    else:
        print(f"  [INFO] Corpus not yet downloaded at {corpus_path} (will verify after Colab gen)", flush=True)
    print("ALL PURE-CPU SELF-TESTS PASSED!", flush=True)


# =============================================================================
# 3. Single-Pass M5 Metal Measurement + 8x8 Diversity Audit + Single <3B Mask
# =============================================================================

def run_measure(
    corpus_path: Path = DEFAULT_CORPUS,
    *,
    batch_size: int = 8,
    target_keep_frac: float = 0.032,
    tile: int = 32,
) -> Dict[str, Any]:
    import mlx.core as mx
    from nt_fast_engine import _dequant_experts, _router_topk, fast_ram_guard, fast_resident
    from tree_run import worker

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    traces, meta = load_pillar8_corpus(corpus_path)
    N = len(traces)
    G = len(PILLAR_NAMES_8)
    lens = np.array([len(t["ids"]) for t in traces], dtype=np.int32)
    valid_lens = np.maximum(lens - 1, 1).astype(np.float64)

    p_groups = [np.array(x, dtype=np.int32) for x in meta["pillar_indices"]]
    p_split_a = [np.array(x, dtype=np.int32) for x in meta["split_a_by_pillar"]]
    p_split_b = [np.array(x, dtype=np.int32) for x in meta["split_b_by_pillar"]]

    sort_order = np.argsort(lens)
    batches: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for st in range(0, N, batch_size):
        b_idx = sort_order[st : min(N, st + batch_size)]
        max_len = int(lens[b_idx].max())
        pad_ids = np.full((len(b_idx), max_len), IM_END_ID, dtype=np.int32)
        for bi, ti in enumerate(b_idx):
            seq = traces[int(ti)]["ids"]
            pad_ids[bi, : len(seq)] = seq
        batches.append((b_idx.astype(np.int32), pad_ids, lens[b_idx].astype(np.int32)))

    total_padded_toks = sum(int(p.size) for _, p, _ in batches)
    print(
        f"\n=== 8-PILLAR DIVERSE UoI SINGLE-PASS METAL MEASUREMENT ===\n"
        f"  Traces : {N} clean complete-to-EOS 8-pillar traces (0 anti-traces)\n"
        f"  Counts : {meta['pillar_counts']}\n"
        f"  Tokens : {meta['total_tokens']:,} real ({total_padded_toks:,} padded across {len(batches)} batches)\n",
        flush=True,
    )

    with np.load(PULLBACK_PATH) as pb:
        G_place_all = pb["G_place_pull"].astype(np.float32)
        G_router_all = pb["G_router_pull"].astype(np.float32)
        G_sh_all = pb["G_sh_pull"].astype(np.float32)
        G_exit_all = pb["G_exit_pull"].astype(np.float32)
        exit_scale = float(pb["exit_scale"])

    uoi_sum_geo = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    uoi_max_geo = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    split_a_sum_geo = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    split_b_sum_geo = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    hard_hc80 = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=bool)
    hard_hc90 = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=bool)

    geo_dot = np.zeros((G, G), dtype=np.float64)
    geo_norm2 = np.zeros(G, dtype=np.float64)
    hist_c90_75 = np.zeros(G + 1, dtype=np.int64)
    per_pillar_c90 = np.zeros(G, dtype=np.int64)
    per_pillar_c90_75 = np.zeros(G, dtype=np.int64)

    tok_trace_parts, tok_valid_parts = [], []
    for b_idx, pad_ids, b_lens in batches:
        _, T_b = pad_ids.shape
        pos_grid = np.arange(T_b, dtype=np.int32)[None, :]
        valid_grid = (pos_grid > 0) & (pos_grid < b_lens[:, None])
        tr_grid = np.repeat(b_idx[:, None], T_b, axis=1)
        tok_trace_parts.append(tr_grid.ravel())
        tok_valid_parts.append(valid_grid.ravel())
    tok_trace_all = np.concatenate(tok_trace_parts, axis=0)
    tok_valid_all = np.concatenate(tok_valid_parts, axis=0)

    with worker():
        e = fast_resident()
        net = e.model.model
        mx.set_cache_limit(256 << 20)

        h_chunks, ids_chunks = [], []
        for _, pad_ids, _ in batches:
            z = mx.array(pad_ids)
            h_b = mx.tile(net.embed_tokens(z), (1, 1, 4))
            mx.eval(h_b)
            ids_chunks.append(z)
            h_chunks.append(h_b)

        for l in range(N_LAYERS):
            tl = time.monotonic()
            fast_ram_guard(15.0)
            b = net.layers[l]
            sw = b.mlp.switch_mlp
            att = b.linear_attn if b.is_linear else b.self_attn

            x_parts, ix_parts, pr_parts, rms_parts = [], [], [], []
            for bi in range(len(h_chunks)):
                z = ids_chunks[bi]
                hc = h_chunks[bi]
                B_cur, T_b = int(hc.shape[0]), int(hc.shape[1])
                if "ple" in b:
                    b.ple.ple_embedding.schedule_host_inputs(z, None)
                    hc = hc + b.ple(hc, z, None, None if b.is_linear else "causal")
                a_in, ha, ia = b.attn_hyper_connection(hc)
                if b.is_linear:
                    a_out = att(a_in, mask=None, cache=None)
                else:
                    pos_b = mx.broadcast_to(mx.arange(T_b)[None, None, :], (3, B_cur, T_b))
                    a_out = att(a_in, mask="causal", cache=None, position_ids=pos_b)
                x_c, hx_c, mi_c = b.mlp_hyper_connection(ha, write=(a_out, ia))
                idx_c, prob_c = _router_topk(b.mlp.gate(x_c), b.mlp.norm_topk_prob)
                rms_c = mx.sqrt(mx.mean(hx_c.astype(mx.float32) ** 2, axis=-1))
                y_c = b.mlp(x_c)
                h_next = hx_c + (y_c[..., None, :] * mi_c[..., None]).reshape(hx_c.shape)
                mx.eval(h_next, x_c, idx_c, prob_c, rms_c)
                h_chunks[bi] = h_next
                x_parts.append(x_c.reshape(-1, D_MODEL))
                ix_parts.append(np.asarray(idx_c, dtype=np.int32).reshape(-1, 8))
                pr_parts.append(np.asarray(prob_c, dtype=np.float32).reshape(-1, 8))
                rms_parts.append(np.asarray(rms_c, dtype=np.float32).reshape(-1))

            x_gpu = mx.concatenate(x_parts, axis=0)
            ix_np = np.concatenate(ix_parts, axis=0)
            pr_np = np.concatenate(pr_parts, axis=0)
            rms_np = np.concatenate(rms_parts, axis=0)
            del x_parts, ix_parts, pr_parts, rms_parts

            med_rms = float(np.median(rms_np[tok_valid_all]))
            tok_rel = np.where(
                tok_valid_all,
                np.clip(med_rms / np.maximum(rms_np, 1e-4), 0.0, 4.0),
                0.0,
            ).astype(np.float32)
            w_np = pr_np * tok_rel[:, None]

            flat_ix = ix_np.ravel()
            order = np.argsort(flat_ix, kind="stable")
            splits = np.cumsum(np.bincount(flat_ix, minlength=N_EXPERTS))[:-1]
            rows = np.split(order, splits)
            w_flat = w_np.ravel()

            G_tot_mx = mx.array(G_place_all[l] + G_router_all[l] + G_sh_all[l] + exit_scale * G_exit_all[l])
            mx.eval(G_tot_mx)

            E_layer = np.zeros((N_EXPERTS, N_CHANNELS, N), dtype=np.float32)
            for st in range(0, N_EXPERTS, 16):
                sub = list(range(st, st + 16))
                g_m, u_m, d_m = _dequant_experts(sw, sub)
                q_tot = mx.maximum(mx.sum((d_m @ G_tot_mx) * d_m, axis=-1), 0.0)

                eval_list = [q_tot]
                batch_meta = []
                for j, ex in enumerate(sub):
                    r_idx = rows[ex]
                    if len(r_idx) == 0:
                        continue
                    we = w_flat[r_idx]
                    ok = we > 0.0
                    if not ok.any():
                        continue
                    tok_i = (r_idx[ok] // 8).astype(np.int32)
                    tr_i = tok_trace_all[tok_i]
                    we_mx = mx.array(we[ok], dtype=mx.float32)[:, None]
                    xe = x_gpu[mx.array(tok_i)].astype(mx.float32)
                    t_pre = xe @ g_m[j].T
                    z = (t_pre * mx.sigmoid(t_pre) * (xe @ u_m[j].T)) * we_mx
                    z2 = z * z
                    e_seq = mx.zeros((N, N_CHANNELS), dtype=mx.float32).at[mx.array(tr_i)].add(z2)
                    e_seq = e_seq * q_tot[j][None, :]
                    bi = len(eval_list)
                    eval_list.append(e_seq)
                    batch_meta.append((ex, bi))

                mx.eval(*eval_list)
                for ex, bi in batch_meta:
                    es = np.asarray(eval_list[bi], dtype=np.float32).T
                    E_layer[ex] = (es / valid_lens[None, :]).astype(np.float32)
                del eval_list, g_m, u_m, d_m

            net.layers[l] = None
            del x_gpu, G_tot_mx

            E_flat = E_layer.reshape(LAYER_CHANNELS, N)
            core_mats = compute_layer_core_masks(E_flat, (0.80, 0.90, 0.95))
            uoi_l = compute_uoi_layer(E_flat, p_groups, core_mats)
            uoi_a = compute_uoi_layer(E_flat, p_split_a, core_mats)
            uoi_b = compute_uoi_layer(E_flat, p_split_b, core_mats)

            uoi_sum_geo[l] = uoi_l["Sum_Geo"].reshape(N_EXPERTS, N_CHANNELS)
            uoi_max_geo[l] = uoi_l["Max_Geo"].reshape(N_EXPERTS, N_CHANNELS)
            split_a_sum_geo[l] = uoi_a["Sum_Geo"].reshape(N_EXPERTS, N_CHANNELS)
            split_b_sum_geo[l] = uoi_b["Sum_Geo"].reshape(N_EXPERTS, N_CHANNELS)
            hard_hc80[l] = uoi_l["HardCore80"].reshape(N_EXPERTS, N_CHANNELS)
            hard_hc90[l] = uoi_l["HardCore90"].reshape(N_EXPERTS, N_CHANNELS)

            pgeo = uoi_l["per_group_geo"]
            geo_dot += pgeo @ pgeo.T
            geo_norm2 += np.sum(pgeo * pgeo, axis=1)
            per_pillar_c90 += uoi_l["per_group_c90_all"].sum(axis=1)
            per_pillar_c90_75 += uoi_l["per_group_c90_75"].sum(axis=1)
            hist_c90_75 += np.bincount(uoi_l["per_group_c90_75"].sum(axis=0), minlength=G + 1)

            del E_layer, E_flat, core_mats
            if (l + 1) % 4 == 0 or l == 0:
                mx.clear_cache()
                print(
                    f"  [L{l:02d}/39] {time.monotonic() - tl:.1f}s (tot {time.monotonic() - t0:.1f}s) | "
                    f"HC80={hard_hc80[l].mean()*100:5.2f}% HC90={hard_hc90[l].mean()*100:5.2f}%",
                    flush=True,
                )

        del e, h_chunks, ids_chunks
        gc.collect()
        mx.clear_cache()

    geo_cos: Dict[str, Dict[str, float]] = {}
    for i, pi in enumerate(PILLAR_NAMES_8):
        si = PILLAR_SHORT_8[pi]
        geo_cos[si] = {}
        for j, pj in enumerate(PILLAR_NAMES_8):
            sj = PILLAR_SHORT_8[pj]
            denom = math.sqrt(max(float(geo_norm2[i] * geo_norm2[j]), 1e-30))
            geo_cos[si][sj] = round(float(geo_dot[i, j] / denom), 4)

    n_target = int((round(target_keep_frac * TOTAL_CHANNELS) // tile) * tile)
    drop_single = select_global_tiles(uoi_sum_geo, n_target, tile=tile)
    mask_path = OUT_DIR / f"mask_8Pillar_UoI_Sum_Geo_3p2_t{tile}.npz"
    np.savez_compressed(mask_path, drop=drop_single.astype(bool))
    np.savez_compressed(
        OUT_DIR / "uoi8_scores_f32.npz",
        UoI_Sum_Geo=uoi_sum_geo,
        UoI_Max_Geo=uoi_max_geo,
    )

    k32 = int(round(0.032 * TOTAL_CHANNELS))
    repro_32 = round(jaccard_top_k(split_a_sum_geo, split_b_sum_geo, k32), 4)

    report = dict(
        wall_s=round(time.monotonic() - t0, 1),
        corpus=meta,
        single_arm_mask=str(mask_path),
        single_arm_tile=tile,
        single_arm_params=params_for_channels(int((~drop_single).sum())),
        natural_hc80=params_for_channels(int(hard_hc80.sum())),
        natural_hc90=params_for_channels(int(hard_hc90.sum())),
        split_repro_top3p2_jaccard=repro_32,
        pillar_geo_cosine_8x8=geo_cos,
        per_pillar_hc90={
            PILLAR_SHORT_8[p]: params_for_channels(int(per_pillar_c90[i])) for i, p in enumerate(PILLAR_NAMES_8)
        },
        per_pillar_c90_75={
            PILLAR_SHORT_8[p]: params_for_channels(int(per_pillar_c90_75[i])) for i, p in enumerate(PILLAR_NAMES_8)
        },
        universal_vs_specialist_c90_75={
            f"{k}_of_8": int(hist_c90_75[k]) for k in range(1, G + 1)
        },
    )
    (OUT_DIR / "uoi8_report.json").write_text(json.dumps(report, indent=2))

    print("\n================ 8-PILLAR DIVERSE UoI X-RAY ================", flush=True)
    print(f"Wall: {report['wall_s']}s | {N} traces | Split-A/B Jaccard @3.2% = {repro_32}", flush=True)
    print(f"Single <3B Arm: {report['single_arm_params']} -> {mask_path.name}", flush=True)
    print(f"Natural HC80: {report['natural_hc80']} | Natural HC90: {report['natural_hc90']}", flush=True)
    print("\n8x8 PILLAR GEO-COSINE MATRIX (Lower off-diagonal = Cleaner Conceptual Separation!):", flush=True)
    cols = [PILLAR_SHORT_8[p] for p in PILLAR_NAMES_8]
    print(" " * 15 + " ".join(f"{c[:7]:>7s}" for c in cols), flush=True)
    for si in cols:
        vals = " ".join(f"{geo_cos[si][sj]:7.3f}" for sj in cols)
        print(f"  {si:13s}: {vals}", flush=True)
    print("============================================================\n", flush=True)
    return report


# =============================================================================
# 4. Single-Arm `<3B` Live Evaluation (Zero Fold, Fast Kernel, Escalation Gate)
# =============================================================================

def run_single_arm_eval(
    mask_path: Path | None = None,
    *,
    tile: int = 32,
    ple_mode: str = "on",
    full_eval: bool = False,
    dead_expert_mask: bool = True,
) -> Dict[str, Any]:
    import mlx.core as mx
    from nt_fast_engine import ensure_ref_probs, fast_resident, probe_fast
    from nt_instant_fold_m5 import run_small_smoke_test
    from nt_pack import PureDeleteMLPBlock, pack_aligned
    from nt_tool_audit import _eval_probes_on_engine, _install_sple128_on_net, build_micro_probes
    from nt_warp_eval import run_full_warp_eval
    from rung_delete import delete as delete_writes
    from tree_run import worker

    if mask_path is None:
        mask_path = OUT_DIR / f"mask_8Pillar_UoI_Sum_Geo_3p2_t{tile}.npz"
    assert mask_path.exists(), f"Missing single-arm mask {mask_path}; run --measure first!"

    t0 = time.monotonic()
    drop_all = np.load(mask_path)["drop"].astype(bool)
    keep_ch = int((~drop_all).sum())
    p_info = params_for_channels(keep_ch)
    probes = build_micro_probes()

    tag = f"SingleArm_8Pillar_UoI_3p2_t{tile}_{ple_mode}"
    print(f"\n=== SINGLE-ARM <3B EVAL: {tag} ({p_info['standalone_B']:.2f}B, {p_info['keep_pct']:.2f}% MoE, tile={tile}) ===", flush=True)

    with worker():
        ref = ensure_ref_probs()
        e = fast_resident()
        net = e.model.model
        mx.set_cache_limit(512 << 20)
        if ple_mode == "sple128":
            _install_sple128_on_net(net)
            e._ple_off = True
        else:
            e._ple_off = False

        for li in range(N_LAYERS):
            blk = net.layers[li]
            orig_mlp = blk.mlp
            dl = drop_all[li]
            writes_init, _, _ = delete_writes(orig_mlp.switch_mlp, dl)
            sw_del = pack_aligned(orig_mlp.switch_mlp, dl, writes_init, bias=None, bits=6, tile=tile)
            d_mask = None
            if dead_expert_mask:
                dead_l = dl.all(axis=1)
                if dead_l.any() and (~dead_l).sum() >= 8:
                    d_mask = mx.array(dead_l)
            blk["mlp"] = PureDeleteMLPBlock(orig_mlp, sw_del, dead_expert_mask=d_mask)
            del orig_mlp
        gc.collect()
        mx.clear_cache()

        pr = probe_fast(e, ref)
        tp = _eval_probes_on_engine(e, probes, do_rollouts=True, prefill_step_size=1024)["summary"]
        print(
            f"  [Fast Screen] KL={pr['kl']:.4f} hits={pr['hits']}/{pr['total']} | "
            f"ToolGood={tp['overall_p_good']:.3f} (S1={tp['S1_Schema']['mean_p_good']:.2f} "
            f"S2={tp['S2_CopyOutput']['mean_p_good']:.2f} S3={tp['S3_ErrorPivot']['mean_p_good']:.2f} "
            f"S4={tp['S4_Syntax']['mean_p_good']:.2f} S5={tp['S5_State']['mean_p_good']:.2f} Roll={tp.get('rollout_pass')})",
            flush=True,
        )

        smk = run_small_smoke_test(e, max_new_tokens=2048)
        tot_smk_tok = sum(r.get("n_tokens", 0) for r in smk["rows"])
        smk_tps = round(tot_smk_tok / max(float(smk["wall_s"]), 1e-6), 1)
        print(f"  [Smoke Throughput] {tot_smk_tok} toks in {smk['wall_s']}s -> {smk_tps:.1f} agg tok/s", flush=True)

        harness_summary = None
        warp_full = None
        if full_eval or smk.get("gate_pass", False):
            print("\n  [ESCALATING TO BLIND D1-D5 TOOL HARNESS + FULL WARP EVAL!]", flush=True)
            from nt_help_menu_harness import build_demo_tasks, run_help_session

            h_rows = []
            for task in build_demo_tasks():
                with tempfile.TemporaryDirectory(prefix=f"ws_{task['id']}_") as td:
                    ws = Path(td)
                    for rel, body in task["files"].items():
                        fp = ws / rel
                        fp.parent.mkdir(parents=True, exist_ok=True)
                        fp.write_text(body, encoding="utf-8")
                    sess = run_help_session(
                        e, task["prompt"], ws,
                        help_only=False, max_turns=8, temperature=0.0, verbose=False,
                    )
                    passed, detail = task["verify"](ws, sess["final_reply"])
                    h_rows.append(dict(id=task["id"], passed=bool(passed), verify_detail=detail, **sess))
            n_hp = sum(1 for r in h_rows if r["passed"])
            harness_summary = dict(
                passed=f"{n_hp}/{len(h_rows)}",
                tasks={
                    r["id"]: dict(
                        passed=r["passed"],
                        calls=r.get("n_exec_calls", 0) + r.get("n_help_calls", 0),
                        ok_calls=r.get("n_ok_calls", 0),
                        detail=r.get("verify_detail", "")[:140],
                    )
                    for r in h_rows
                },
            )
            print(f"  [D1-D5 Harness] passed={harness_summary['passed']}", flush=True)
            warp_full = run_full_warp_eval(e, batch_size=8)

        del e
        gc.collect()
        mx.clear_cache()

    out = dict(
        tag=tag,
        ple_mode=ple_mode,
        tile=tile,
        dead_expert_mask=dead_expert_mask,
        mask=str(mask_path),
        **p_info,
        probe_fast=pr,
        tool_probes=tp,
        smoke_agg_tok_per_s=smk_tps,
        smoke=smk,
        harness=harness_summary,
        warp_full=warp_full,
        wall_s=round(time.monotonic() - t0, 1),
    )
    out_p = OUT_DIR / f"eval_{tag}.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\n[SINGLE-ARM COMPLETE] Saved -> {out_p} (wall={out['wall_s']}s)", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--measure", action="store_true")
    ap.add_argument("--eval-single-arm", action="store_true")
    ap.add_argument("--full-eval", action="store_true")
    ap.add_argument("--ple-mode", default="on", choices=("on", "sple128"))
    ap.add_argument("--tile", type=int, default=32)
    ap.add_argument("--corpus", type=str, default=str(DEFAULT_CORPUS))
    ap.add_argument("--mask", type=str, default="")
    args = ap.parse_args()

    if args.self_test:
        run_self_test(Path(args.corpus))
        return
    if args.measure:
        run_measure(Path(args.corpus), tile=args.tile)
    if args.eval_single_arm:
        mp = Path(args.mask) if args.mask else None
        run_single_arm_eval(mp, tile=args.tile, ple_mode=args.ple_mode, full_eval=args.full_eval)


if __name__ == "__main__":
    main()
