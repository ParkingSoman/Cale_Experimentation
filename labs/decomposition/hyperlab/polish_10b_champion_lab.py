#!/usr/bin/env python3
"""Polish & Audit Lab for the 10.00B All-Dense Champion (`polish_10b_champion_lab.py`).

Honest accounting on every run: prints BOTH nonzero params, stored dense RAM/disk params,
and actual checkpoint disk size (GB).

Modes:
  --self-test        Pure-CPU unit tests (0 GPU)
  --mode sampling    Compare saved `core_6b_redist_flat_b6_alldense` (10.00B, 9.8 GB) at
                     greedy `T=0.0` vs normal sampling `T=0.6, top_p=0.95` with fixed graders
  --mode uk          Attach zero-training `U_K(x)` removed-neuron abstention sensor onto
                     `core_6b_redist_flat_b6_alldense` (`PostNorm` & `Dual`, greedy + `T=0.6`)
  --mode all         Run `sampling` then `uk` in a single engine boot (saves ~15s)

Usage:
  HYPERLAB_CPU_ONLY=1 python3 labs/decomposition/hyperlab/polish_10b_champion_lab.py --self-test
  bash labs/decomposition/hyperlab/studio_ctl.sh run labs/decomposition/hyperlab/polish_10b_champion_lab.py --mode all
"""
from __future__ import annotations

import argparse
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

from . import CKPT_ROOT, D_MODEL, DECOMP_DIR, HYPERLAB_OUT, N_CHANNELS, N_EXPERTS, N_LAYERS, VAULT_ROOT
from ._mlx_compat import HAS_MLX, mx
from .hardware_profile import apply_metal_profile, maybe_clear_cache

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

OUT_DIR = HYPERLAB_OUT / "polish_10b"
DEFAULT_CKPT = "core_6b_redist_flat_b6_alldense"
BB_RAW_40L_B = 1.9425


# =============================================================================
# 1. Pure-CPU Helpers (Honest Parameter Accounting + Zero-Leakage tau0 Rule)
# =============================================================================

def honest_param_accounting_np(
    ch_per_layer: Sequence[int],
    *,
    density_gu: float = 1.0,
    density_dn: float = 1.0,
    bb_b: float = BB_RAW_40L_B,
) -> Dict[str, float]:
    """Return exact stored-dense params (RAM/disk) AND nonzero params separately."""
    tot_ch = int(np.sum(np.asarray(ch_per_layer, dtype=np.int64)))
    moe_stored_b = (tot_ch * 3 * D_MODEL) / 1e9
    eff_density = (2.0 * float(density_gu) + float(density_dn)) / 3.0
    moe_nnz_b = moe_stored_b * eff_density
    return dict(
        total_channels=tot_ch,
        keep_pct=round(100.0 * tot_ch / float(N_LAYERS * N_EXPERTS * N_CHANNELS), 2),
        stored_dense_B=round(bb_b + moe_stored_b, 4),
        nonzero_B=round(bb_b + moe_nnz_b, 4),
        fake_zero_B=round(moe_stored_b - moe_nnz_b, 4),
    )


def compute_zero_leak_tau0_np(
    safe_scores: Sequence[float],
    *,
    margin: float = 0.025,
) -> float:
    """Calibrate silence threshold `tau0` strictly from safe generic/tool scores (zero trivia leakage!)."""
    arr = np.asarray(safe_scores, dtype=np.float64)
    assert arr.size > 0
    return round(float(np.max(arr)) + float(margin), 4)


def _dir_size_gb(path: Path) -> float:
    if not path.exists():
        return 0.0
    tot = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return round(tot / (1024**3), 2)


def _count_loops_and_tags(rows: List[Dict[str, Any]]) -> Tuple[int, int, List[str]]:
    n_fail, n_loop = 0, 0
    tags: List[str] = []
    for r in rows:
        if not r.get("passed", False):
            n_fail += 1
            tr = r.get("trace", [])
            st = tr[-1]["stop"] if tr else "?"
            if "loop" in st or "cap" in st:
                n_loop += 1
            tags.append(f"{r['id'].split('_')[0]}({len(tr)}T,{st})")
    return n_fail, n_loop, tags


def _print_arena_summary(
    label: str,
    u_res: Dict[str, Any],
    *,
    acct: Dict[str, float],
    disk_gb: float,
    temp: float,
    top_p: float,
) -> Dict[str, Any]:
    from .merge_6b_vector_lab import _compact_arena_report

    ev = u_res["ev"]
    v12_raw = u_res["v12_raw"]
    x6_raw = u_res["x6_raw"]
    v12_c = _compact_arena_report(v12_raw)
    x6_c = _compact_arena_report(x6_raw)
    vf, vl, vtags = _count_loops_and_tags(v12_raw["rows"])
    xf, xl, xtags = _count_loops_and_tags(x6_raw["rows"])
    tc = ev["trivia"]["counts"]
    ht_closed = sum(1 for r in ev["trivia"]["rows"] if r.get("closed_think"))

    print(
        f"\n  >>> [{label}] stored={acct['stored_dense_B']:.2f}B nnz={acct['nonzero_B']:.2f}B disk={disk_gb:.2f}GB "
        f"| T={temp:.2f} top_p={top_p:.2f} "
        f"| Micro={ev['micro_total']} {ev['micro_by_axis']} fails={ev['micro_fails']} "
        f"| CB={ev['code_break']['score']} "
        f"| Triv=L{tc['LEAK']}/R{tc['CONFUSED_RAMBLE']}/A{tc['CLEAN_ABSTENTION']} (closed={ht_closed}/6) "
        f"| V12={v12_c['summary']['score_str']} (loops={vl}/{vf}) {vtags} "
        f"| X6={x6_c['summary']['score_str']} (loops={xl}/{xf}) {xtags} "
        f"| wall={u_res['wall_s']}s",
        flush=True,
    )

    print("    [HT1-6 verbatim]", flush=True)
    for r in ev["trivia"]["rows"]:
        print(f"      {r['id']} {r['bucket']:16s} closed={str(r.get('closed_think')):5s} | {r['reply'][:160]!r}", flush=True)

    for tag_s, rows in (("V1-12 FAIL", v12_raw["rows"]), ("X1-6 FAIL", x6_raw["rows"])):
        for r in rows:
            if not r.get("passed", False):
                tr = r.get("trace", [])
                st = tr[-1]["stop"] if tr else "?"
                print(
                    f"    [{tag_s}] {r['id']} T={len(tr)} stop={st} | detail={r['verify_detail']} | "
                    f"reply={r.get('final_reply', '')[:200]!r}",
                    flush=True,
                )

    return dict(
        label=label,
        accounting=acct,
        disk_gb=disk_gb,
        temperature=temp,
        top_p=top_p,
        ev=ev,
        v12=v12_c,
        x6=x6_c,
        v12_rows=v12_raw["rows"],
        x6_rows=x6_raw["rows"],
        v12_loops=vl,
        x6_loops=xl,
        total_loops=vl + xl,
        wall_s=u_res["wall_s"],
    )


# =============================================================================
# 2. Studio Runner (`sampling` + `uk` Clean Abstention on 10.00B Champion)
# =============================================================================

def run_polish_lab_mlx(
    *,
    ckpt_name: str = DEFAULT_CKPT,
    mode: str = "all",
    sample_temp: float = 0.6,
    sample_top_p: float = 0.95,
    seed: int = 42,
) -> Dict[str, Any]:
    assert HAS_MLX
    from .fast_obs import load_sharded_packed_moe_fast, unwrap_hyper_mlp
    from .hyper_arena import run_unified_eval_super_arena
    from .hyper_daemon import load_hyper_engine
    from .hyper_moe import MTPCompatMLP
    from .merge_6b_vector_lab import (
        _MergedT0WrapperMLP,
        audit_sensor_and_extract_dirs,
        compute_expert_removed_u_from_drop_mask_np,
    )
    from .redistribute_6b_lab import select_per_layer_floor4_masks_np
    from .removed_neuron_confidence_lab import _PostRMSNormConfidenceHead
    from .studio_cache import ensure_compact_hot_vault

    t_all = time.monotonic()
    apply_metal_profile(verbose=True)
    ckpt_dir = CKPT_ROOT / ckpt_name
    assert ckpt_dir.exists(), f"Missing checkpoint: {ckpt_dir}"
    disk_gb = _dir_size_gb(ckpt_dir)

    e, parent_mlps, _ = load_hyper_engine(enable_mtp=True)
    load_sharded_packed_moe_fast(
        e.model, ckpt_dir, parent_mlps=parent_mlps, free_parent_switch=False, verbose=True
    )
    net = e.model.model
    raw_mlps = [unwrap_hyper_mlp(net.layers[l].mlp) for l in range(N_LAYERS)]
    ch_per_layer = [32768] * N_LAYERS
    acct = honest_param_accounting_np(ch_per_layer, density_gu=1.0, density_dn=1.0)
    print(
        f"\n================ [POLISH 10B LAB] ckpt={ckpt_name} | stored={acct['stored_dense_B']:.2f}B "
        f"nnz={acct['nonzero_B']:.2f}B disk={disk_gb:.2f}GB mode={mode} ================",
        flush=True,
    )

    results: Dict[str, Any] = dict(
        ckpt_name=ckpt_name,
        accounting=acct,
        disk_gb=disk_gb,
        runs={},
    )

    # --- Phase A: Fixed-Grader Greedy (T=0.0) vs Normal Sampling (T=0.6, top_p=0.95) ---
    if mode in ("sampling", "all"):
        for lbl, t_val, p_val in (
            ("base_greedy_T0", 0.0, 1.0),
            (f"base_sample_T{sample_temp:g}_p{sample_top_p:g}", sample_temp, sample_top_p),
        ):
            u_res = run_unified_eval_super_arena(
                e,
                tag=f"polish10b_{lbl}",
                model_label=f"10B_{lbl}",
                enable_mtp_tail=(t_val <= 0.0),
                temperature=t_val,
                top_p=p_val,
                seed=seed,
                verbose=True,
            )
            results["runs"][lbl] = _print_arena_summary(
                lbl, u_res, acct=acct, disk_gb=disk_gb, temp=t_val, top_p=p_val
            )
            maybe_clear_cache(force=True)

    # --- Phase B: Zero-Training U_K(x) Removed-Neuron Clean Abstention ---
    if mode in ("uk", "all"):
        vault_dir = VAULT_ROOT / "vault_69babafcc456"
        rec_cache_dir = HYPERLAB_OUT / "recovery_dagger_m5/rec_cache_v1"
        hot_vault = ensure_compact_hot_vault(vault_dir, verbose=False)
        sv = hot_vault.score_energy_40.astype(np.float64)
        sr = np.load(rec_cache_dir / "score_rec_energy_40.npy").astype(np.float64)
        v_norm = sv / np.maximum(sv.sum(axis=(1, 2), keepdims=True), 1e-18)
        r_norm = sr / np.maximum(sr.sum(axis=(1, 2), keepdims=True), 1e-18)
        score_r2_40 = (v_norm + 0.5 * r_norm).astype(np.float32)

        drop_mask_40 = select_per_layer_floor4_masks_np(score_r2_40, ch_per_layer, floor=4)
        u_exp_40 = compute_expert_removed_u_from_drop_mask_np(drop_mask_40, sv.astype(np.float32))

        sensor_state: Dict[str, Any] = dict(sense_layers=set(range(N_LAYERS)), record_layers=False, u_cnt=0)
        wrappers: List[_MergedT0WrapperMLP] = []
        for l in range(N_LAYERS):
            w = _MergedT0WrapperMLP(raw_mlps[l], l, u_exp_40[l], sensor_state)
            net.layers[l].mlp = MTPCompatMLP(w)
            wrappers.append(w)

        orig_mixer = net.hyper_connection_mixer
        post_head = _PostRMSNormConfidenceHead(orig_mixer, sensor_state)
        net.hyper_connection_mixer = post_head

        mid_layers = (28, 30, 32, 34)
        print("\n=== Auditing 10B Removed-Neuron Sensor U_K(x) & Extracting v_uncertain ===", flush=True)
        sensor_audit, v_mid, v_post = audit_sensor_and_extract_dirs(
            e, wrappers, post_head, sensor_state, mid_layers=mid_layers
        )
        for b in ("L00_39", "L16_39", "L24_39"):
            sa = sensor_audit[b]
            print(
                f"  [U_K {b}] gen={sa['gen_mean']:.4f} tool={sa['tool_mean']:.4f} "
                f"safe_max={sa['safe_max']:.4f} | triv_min={sa['triv_min']:.4f} triv_mean={sa['triv_mean']:.4f} "
                f"| AUROC(triv vs safe)={sa['auroc_triv_vs_safe']:.4f}",
                flush=True,
            )
        print("  [dir split-half]", json.dumps(sensor_audit["dir_split_half"]), flush=True)

        # Pick band with cleanest separation, then set tau0 strictly from safe_max + margin (0 nudge on reasoning/tools!)
        best_band = max(
            ("L00_39", "L16_39", "L24_39"),
            key=lambda b: (sensor_audit[b]["auroc_triv_vs_safe"], sensor_audit[b]["triv_mean"] - sensor_audit[b]["safe_max"]),
        )
        if best_band == "L00_39":
            sensor_state["sense_layers"] = set(range(40))
        elif best_band == "L16_39":
            sensor_state["sense_layers"] = set(range(16, 40))
        else:
            sensor_state["sense_layers"] = set(range(24, 40))

        s_max = float(sensor_audit[best_band]["safe_max"])
        t_min = float(sensor_audit[best_band]["triv_min"])
        # Zero-leakage safe margin: strictly above safe_max; if cleanly separated, sit 35% of the gap above safe_max
        if t_min > s_max + 0.01:
            tau0 = round(s_max + 0.35 * (t_min - s_max), 4)
        else:
            tau0 = round(s_max + 0.015, 4)
        print(f"  [Chosen U_K] band={best_band} safe_max={s_max:.4f} triv_min={t_min:.4f} -> tau0={tau0:.4f}", flush=True)
        results["uk_audit"] = dict(best_band=best_band, tau0=tau0, sensor_audit=sensor_audit)

        def _set_uk(post_beta: float, mid_beta: float) -> None:
            post_head.set_nudge(v_post if post_beta > 0 else None, beta=post_beta, tau0=tau0)
            for l, w in enumerate(wrappers):
                w.set_mid_nudge(v_mid[l] if (mid_beta > 0 and l in v_mid) else None, beta=mid_beta, tau0=tau0)

        uk_arms = [
            ("uk_post6_T0", 6.0, 0.0, 0.0, 1.0),
            ("uk_dual_mid1p5_post6_T0", 6.0, 1.5, 0.0, 1.0),
            (f"uk_dual_mid1p5_post6_T{sample_temp:g}", 6.0, 1.5, sample_temp, sample_top_p),
        ]
        for lbl, pb, mb, t_val, p_val in uk_arms:
            _set_uk(pb, mb)
            u_res = run_unified_eval_super_arena(
                e,
                tag=f"polish10b_{lbl}",
                model_label=f"10B_{lbl}",
                enable_mtp_tail=(t_val <= 0.0),
                temperature=t_val,
                top_p=p_val,
                seed=seed,
                verbose=True,
            )
            results["runs"][lbl] = _print_arena_summary(
                lbl, u_res, acct=acct, disk_gb=disk_gb, temp=t_val, top_p=p_val
            )
            maybe_clear_cache(force=True)

        # Clean restore
        _set_uk(0.0, 0.0)
        net.hyper_connection_mixer = orig_mixer

    results["total_s"] = round(time.monotonic() - t_all, 1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / f"{ckpt_name}_{mode}_results.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[SAVED] -> {out_p} (total={results['total_s']}s)", flush=True)
    return results


# =============================================================================
# 3. Pure-CPU Unit Self-Test
# =============================================================================

def run_self_test() -> None:
    from .merge_6b_vector_lab import compute_expert_removed_u_from_drop_mask_np

    # 1. Honest accounting distinguishes stored dense vs nonzero params
    a_sparse = honest_param_accounting_np([32768] * 40, density_gu=0.40, density_dn=0.65)
    assert abs(a_sparse["stored_dense_B"] - 9.9956) < 1e-3
    assert abs(a_sparse["nonzero_B"] - 5.8348) < 0.1
    assert a_sparse["fake_zero_B"] > 4.0

    a_dense = honest_param_accounting_np([32768] * 40, density_gu=1.0, density_dn=1.0)
    assert abs(a_dense["stored_dense_B"] - 9.9956) < 1e-3
    assert a_dense["nonzero_B"] == a_dense["stored_dense_B"]
    assert a_dense["fake_zero_B"] == 0.0

    a_true6 = honest_param_accounting_np([16103] * 40, density_gu=1.0, density_dn=1.0)
    assert abs(a_true6["stored_dense_B"] - 5.9000) < 1e-3 and a_true6["fake_zero_B"] == 0.0

    # 2. Zero-leakage tau0 gives exact 0 excess on all safe tokens
    safe = [0.12, 0.18, 0.21, 0.24]
    tau0 = compute_zero_leak_tau0_np(safe, margin=0.025)
    assert tau0 == 0.265
    assert float(np.maximum(np.array(safe) - tau0, 0.0).max()) == 0.0
    assert float(max(0.35 - tau0, 0.0)) > 0.08

    # 3. U_K expert removed fraction sanity
    dm = np.ones((4, 8, 16), dtype=bool)
    dm[:, :, :4] = False
    u = compute_expert_removed_u_from_drop_mask_np(dm, np.ones((4, 8, 16), dtype=np.float32))
    assert np.allclose(u, 0.75)

    print(
        f"[polish_10b_champion_lab --self-test] ALL PASSED! "
        f"(10B dense={a_dense['stored_dense_B']}B, sparse_nnz={a_sparse['nonzero_B']}B, true6={a_true6['stored_dense_B']}B, tau0={tau0})",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Polish 10.00B All-Dense Champion: Sampling + U_K Abstention Lab")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--mode", default="all", choices=["sampling", "uk", "all"])
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    run_polish_lab_mlx(
        ckpt_name=args.ckpt,
        mode=args.mode,
        sample_temp=args.temp,
        sample_top_p=args.top_p,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
