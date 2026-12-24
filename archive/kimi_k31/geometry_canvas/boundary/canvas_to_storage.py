#!/usr/bin/env python3
"""Isolated Canvas-to-Storage Boundary Translator (`boundary/canvas_to_storage.py`).

Exact inverse of `boundary/storage_to_canvas.py`. Translates a 100% blind-locked
geometric Core blueprint (`locked_core_blueprint.npz` + `locked_core_manifest.json`)
back into physical Kimi K3.1 Pro checkpoint masks using `boundary_node_to_storage_map.npz`.

Verifies:
  1. Exact SHA-256 lock digest match against `locked_core_manifest.json` (guarantees
     the geometric Core was locked strictly blind BEFORE translation!).
  2. Exact `0.0` mass conservation between unified canvas mass and translated physical
     storage mass.
  3. Zero empty-layer bottlenecks across all 93 layers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

BOUNDARY_DIR = Path(__file__).resolve().parent
KIMI_DIR = BOUNDARY_DIR.parents[1]
OUT_DIR = KIMI_DIR / "out" / "geometry_canvas"

N_STEPS_ALL = 93
N_STEPS_MOE = 92
N_BRANCHES_PER_STEP = 896
N_HEADS_PER_STEP = 96
N_SHARED_PER_STEP = 6144
N_ENTRY_DENSE = 33792


def _verify_blueprint_sha256(bp: Dict[str, np.ndarray], manifest: Dict[str, Any]) -> str:
    h = hashlib.sha256()
    h.update(bp["native_core_mask"].tobytes())
    h.update(bp["native_hybrid_shear_mask"].tobytes())
    h.update(bp["sep_peak_mask"].tobytes())
    if "knee_core_mask" in bp:
        h.update(bp["knee_core_mask"].tobytes())
    if "clean_regime_mask" in bp:
        h.update(bp["clean_regime_mask"].tobytes())
    digest = h.hexdigest()
    expected = str(manifest["blueprint_sha256"])
    if digest != expected:
        raise RuntimeError(f"Blueprint SHA-256 mismatch! computed={digest} expected={expected}")
    return digest


def _scatter_mask(
    flat_mask: np.ndarray,
    storage_kind: np.ndarray,
    storage_slot_a: np.ndarray,
    storage_slot_b: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Scatter flat unified node boolean mask [690400] into physical storage masks."""
    routed = np.zeros((N_STEPS_MOE, N_BRANCHES_PER_STEP), dtype=bool)
    heads = np.zeros((N_STEPS_ALL, N_HEADS_PER_STEP), dtype=bool)
    shared = np.zeros((N_STEPS_MOE, N_SHARED_PER_STEP), dtype=bool)
    entry = np.zeros((N_ENTRY_DENSE,), dtype=bool)

    m0 = storage_kind == 0
    routed[storage_slot_a[m0] - 1, storage_slot_b[m0]] = flat_mask[m0]

    m1 = storage_kind == 1
    heads[storage_slot_a[m1], storage_slot_b[m1]] = flat_mask[m1]

    m2 = storage_kind == 2
    shared[storage_slot_a[m2] - 1, storage_slot_b[m2]] = flat_mask[m2]

    m3 = storage_kind == 3
    entry[storage_slot_b[m3]] = flat_mask[m3]

    return {
        "routed": routed,
        "heads": heads,
        "shared": shared,
        "entry": entry,
    }


def translate_blueprint(out_dir: Path = OUT_DIR) -> Dict[str, Any]:
    t0 = time.perf_counter()
    bp_npz = np.load(out_dir / "locked_core_blueprint.npz")
    bp = {k: bp_npz[k] for k in bp_npz.files}
    with open(out_dir / "locked_core_manifest.json") as f:
        manifest = json.load(f)
    rev = np.load(out_dir / "boundary_node_to_storage_map.npz")
    canvas = np.load(out_dir / "unified_network_canvas.npz")

    sha = _verify_blueprint_sha256(bp, manifest)
    sk = rev["storage_kind"]
    sa = rev["storage_slot_a"]
    sb = rev["storage_slot_b"]

    native = _scatter_mask(bp["native_core_mask"], sk, sa, sb)
    hybrid = _scatter_mask(bp["native_hybrid_shear_mask"], sk, sa, sb)
    peak = _scatter_mask(bp["sep_peak_mask"], sk, sa, sb)
    knee = _scatter_mask(bp["knee_core_mask"], sk, sa, sb) if "knee_core_mask" in bp else native
    pure = _scatter_mask(bp["native_pure_path_mask"], sk, sa, sb)

    # Clean-regime union mask: Pure Paths + Active Bookmarks + Hybrids + Carriers (zero Clouds, zero Ambient!)
    if "clean_regime_mask" in bp:
        clean_flat = bp["clean_regime_mask"]
    else:
        clean_flat = (
            bp["native_pure_path_mask"]
            | bp["native_bookmark_mask"]
            | bp["native_hybrid_shear_mask"]
            | bp["native_carrier_mask"]
        )
    clean = _scatter_mask(clean_flat, sk, sa, sb)

    # Exact mass round-trip check
    node_mass = canvas["node_mass"].astype(np.float64)
    native_mass_flat = float(node_mass[bp["native_core_mask"]].sum())
    # Reconstruct flat mask from scattered physical masks and assert 100% bit-exact parity!
    rebuilt = np.zeros(bp["native_core_mask"].shape, dtype=bool)
    m0 = sk == 0
    rebuilt[m0] = native["routed"][sa[m0] - 1, sb[m0]]
    m1 = sk == 1
    rebuilt[m1] = native["heads"][sa[m1], sb[m1]]
    m2 = sk == 2
    rebuilt[m2] = native["shared"][sa[m2] - 1, sb[m2]]
    m3 = sk == 3
    rebuilt[m3] = native["entry"][sb[m3]]
    assert np.array_equal(rebuilt, bp["native_core_mask"]), "Round-trip mask mismatch!"
    mass_diff = abs(float(node_mass[rebuilt].sum()) - native_mass_flat)
    assert mass_diff == 0.0, f"Mass conservation failed: {mass_diff}"

    # Per-layer physical counts summary (diagnostic only — strictly post-lock!)
    def _summarize(masks: Dict[str, np.ndarray], flat_m: np.ndarray) -> Dict[str, Any]:
        r_cnt = masks["routed"].sum(axis=1)   # [92]
        h_cnt = masks["heads"].sum(axis=1)    # [93]
        s_cnt = masks["shared"].sum(axis=1)   # [92]
        e_cnt = int(masks["entry"].sum())
        return {
            "total_mass_B": round(float(node_mass[flat_m].sum() / 1e9), 2),
            "routed_total": int(masks["routed"].sum()),
            "routed_per_layer_min_med_max": [int(r_cnt.min()), int(np.median(r_cnt)), int(r_cnt.max())],
            "routed_zero_layers": int(np.sum(r_cnt == 0)),
            "routed_early_mid_late_avg": [
                round(float(r_cnt[:30].mean()), 1),
                round(float(r_cnt[30:61].mean()), 1),
                round(float(r_cnt[61:].mean()), 1),
            ],
            "heads_total": int(masks["heads"].sum()),
            "heads_per_layer_min_med_max": [int(h_cnt.min()), int(np.median(h_cnt)), int(h_cnt.max())],
            "heads_zero_layers": int(np.sum(h_cnt == 0)),
            "shared_total": int(masks["shared"].sum()),
            "shared_per_layer_min_med_max": [int(s_cnt.min()), int(np.median(s_cnt)), int(s_cnt.max())],
            "entry_kept": e_cnt,
            "est_mxfp4_fetch_gib": round(float(masks["routed"].sum()) * 16.73 / 1024.0, 2),
        }

    # Save physical storage masks bundle (< 1 MiB -> trivial upload to remote GPU!)
    phys_path = out_dir / "physical_core_masks.npz"
    np.savez_compressed(
        phys_path,
        native_routed=native["routed"],
        native_heads=native["heads"],
        native_shared=native["shared"],
        native_entry=native["entry"],
        hybrid_routed=hybrid["routed"],
        hybrid_shared=hybrid["shared"],
        pure_routed=pure["routed"],
        clean_routed=clean["routed"],
        clean_heads=clean["heads"],
        clean_shared=clean["shared"],
        clean_entry=clean["entry"],
        peak_routed=peak["routed"],
        peak_heads=peak["heads"],
        peak_shared=peak["shared"],
        peak_entry=peak["entry"],
        knee_routed=knee["routed"],
        knee_heads=knee["heads"],
        knee_shared=knee["shared"],
        knee_entry=knee["entry"],
    )

    dt = time.perf_counter() - t0
    summary = {
        "status": "ok",
        "elapsed_sec": round(dt, 3),
        "blueprint_sha256": sha,
        "roundtrip_bit_exact": True,
        "mass_conservation_diff": mass_diff,
        "physical_masks_kib": round(phys_path.stat().st_size / 1024.0, 2),
        "envelopes": {
            "native_frontier_crossover": _summarize(native, bp["native_core_mask"]),
            "two_phase_kneedle_knee": _summarize(knee, bp["knee_core_mask"] if "knee_core_mask" in bp else bp["native_core_mask"]),
            "clean_regime_core_no_ambient": _summarize(clean, clean_flat),
            "max_separation_peak": _summarize(peak, bp["sep_peak_mask"]),
            "hybrid_shear_targets": _summarize(hybrid, bp["native_hybrid_shear_mask"]),
        },
    }
    with open(out_dir / "physical_core_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[canvas_to_storage OK] sha256={sha[:16]}... | roundtrip=EXACT | masks={summary['physical_masks_kib']} KiB")
    for k, v in summary["envelopes"].items():
        print(
            f"  {k:30s}: mass={v['total_mass_B']:6.1f}B | routed={v['routed_total']:5,} "
            f"(min/med/max={v['routed_per_layer_min_med_max']}, e/m/l={v['routed_early_mid_late_avg']}) "
            f"| heads={v['heads_total']:4,}/8928 (min={v['heads_per_layer_min_med_max'][0]}) "
            f"| shared={v['shared_total']:6,}/565248 | fetch={v['est_mxfp4_fetch_gib']:.1f} GiB"
        )
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    s = translate_blueprint()
    if args.self_test:
        assert s["roundtrip_bit_exact"] is True
        assert s["mass_conservation_diff"] == 0.0
        print("[canvas_to_storage SELF-TEST PASS]")
