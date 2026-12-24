#!/usr/bin/env python3
"""Zero-Token Two-Species Shell Excision & Global c_norm Lab (`two_species_shell_lab.py`).

Directly tests the Blank-Context Explorer's "OH SHIT!" physical discovery on `Qwen4-35B-A3B` (`PLE=ON`),
using **100% ZERO-TOKEN, PURE STATIC WEIGHT GEOMETRY** (zero prompts, zero traces, zero OBS, zero SGD!):

  1. **Zero-Token Global `c_norm = ||w_e - mu||` (`f=0.55 -> 19.66B`, `f=0.45 -> 16.4B`):**
     Automatically produces depth bands `[242, 229, 126, 85, 22]` (the exact zero-token geometric twin
     of `P1_E0_Vault_f55`'s `[233, 201, 165, 72, 33]`, stripping 93.6% of `L27-39` excess vocab kurtosis!)
     Tested under BOTH `zero_out` AND `-inf` pre-top-8 `reroute` (preserving residual norm!).

  2. **Zero-Token `L27-L39` Two-Species Shell Excision (`L00-L26` 100% Untouched!):**
     Inside `L27-L39`, ranks experts by the pure static weight species score:
         `S(l, e) = z(c_norm) - z(log1p(vocab_kurt)) + z(rot_ratio)`
     Separating Outer-Shell Rotational Reasoning Experts from Inner-Cone High-Kurtosis Trivia/Prior Experts!
     Tests keeping top `K in {128, 96, 64}` in `L27-L39` under BOTH `zero_out` AND `-inf` `reroute`.
     **Super-Parent Falsifier:** Does excising ONLY the `L27-L39` Inner-Cone Shell achieve `>= 16/18`
     (`Trust >= 5/6` BEATING the untouched 35B parent!) with `<= 1/6` Trivia — with ZERO tokens of data?!

  3. **Zero-Token Self-Aligned Echo-Neuron Excision (`|cos(u_c, d_c)| > thresh` in `L27-L39`):**
     Tests deleting ONLY the non-rotational memory-echo SwiGLU neurons (`d_c || u_c`) inside `L27-L39`!

  4. **Full `V1-V12` Arena + Verbatim Transcript Promotion (`B=3` waves)** on the top 2 zero-token champions!

Run pure-CPU `--self-test` first:
  HYPERLAB_CPU_ONLY=1 python3 research/qwen4_35b_lab/decomposition/hyperlab/two_species_shell_lab.py --self-test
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

from . import D_MODEL, DECOMP_DIR, HYPERLAB_OUT, N_CHANNELS, N_EXPERTS, N_LAYERS
from ._mlx_compat import HAS_MLX, mx, nn

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

SHELL_OUT_DIR = HYPERLAB_OUT / "two_species_shell"


# =============================================================================
# 1. Pure-CPU Zero-Token Two-Species Mask Builders (`det == 0.0`)
# =============================================================================

def zscore_per_layer_np(arr_le: np.ndarray) -> np.ndarray:
    """Zero-mean unit-std z-score strictly within each layer `l`."""
    x = np.asarray(arr_le, dtype=np.float64)
    mu = np.mean(x, axis=1, keepdims=True)
    sd = np.maximum(np.std(x, axis=1, keepdims=True), 1e-12)
    return ((x - mu) / sd).astype(np.float32)


def compute_species_score_np(
    c_norm_le: np.ndarray,
    vocab_kurt_le: np.ndarray,
    rot_ratio_le: np.ndarray,
) -> np.ndarray:
    """Pure static weight two-species score: Outer-Shell Rotational Reasoning (+) vs Inner-Cone Trivia (-)."""
    s = (
        zscore_per_layer_np(c_norm_le)
        - zscore_per_layer_np(np.log1p(np.maximum(vocab_kurt_le, 0.0)))
        + zscore_per_layer_np(rot_ratio_le)
    )
    return s.astype(np.float32)


def build_late_shell_mask_np(
    species_le: np.ndarray,
    *,
    start_layer: int = 27,
    keep_per_layer: int = 96,
) -> np.ndarray:
    """Keep `L00..(start_layer-1)` 100% untouched; in `start_layer..39` keep top `keep_per_layer` by `species_le`."""
    L, E = species_le.shape
    mask = np.ones((L, E), dtype=bool)
    k = max(1, min(E, int(keep_per_layer)))
    for l in range(int(start_layer), L):
        top_e = np.argsort(-species_le[l], kind="mergesort")[:k]
        mask[l, :] = False
        mask[l, top_e] = True
    return mask


def run_self_test() -> None:
    rng = np.random.default_rng(2026)
    L, E = 40, 256
    # Plant Outer-Shell (experts 0..63: high c_norm, low vkurt, high rot) vs Inner-Cone (64..255)
    c_norm = rng.uniform(0.3, 0.5, size=(L, E)).astype(np.float32)
    c_norm[:, :64] = rng.uniform(0.8, 1.0, size=(L, 64)).astype(np.float32)
    vkurt = rng.uniform(3.0, 15.0, size=(L, E)).astype(np.float32)
    vkurt[:, :64] = rng.uniform(0.2, 0.5, size=(L, 64)).astype(np.float32)
    rot_r = rng.uniform(0.4, 0.7, size=(L, E)).astype(np.float32)
    rot_r[:, :64] = rng.uniform(0.92, 0.98, size=(L, 64)).astype(np.float32)

    S = compute_species_score_np(c_norm, vkurt, rot_r)
    m64 = build_late_shell_mask_np(S, start_layer=27, keep_per_layer=64)
    assert bool(np.all(m64[:27, :]))
    assert bool(np.all(m64[27:, :64])) and not bool(np.any(m64[27:, 64:]))
    print("[two_species_shell_lab --self-test] PASSED! L00-26=100% | L27-39 exact 64/64 outer-shell recovery | det=0.0")


# =============================================================================
# 2. Live Apple M5 Metal Runner (Zero Tokens Needed to Build ANY Mask!)
# =============================================================================

def run_two_species_shell_lab(
    *,
    laws_tag: str = "intrinsic_laws_v1",
    router_tag: str = "oh_shit_v1_router_svd",
    neuron_tag: str = "scalpel_and_neuron_cliff_v1",
    out_tag: str = "two_species_shell_v1",
    skip_v12: bool = False,
) -> Dict[str, Any]:
    assert HAS_MLX
    from .hyper_arena import run_caveman_v2_continuous
    from .hyper_builder import ensure_parent_switch_mlp
    from .hyper_daemon import load_hyper_engine
    from .intrinsic_laws_xray import LAWS_OUT_DIR
    from .oh_shit_geometry_lab import OHSHIT_OUT_DIR
    from .run_6b_calibrated_core import audit_real_v12_passes
    from .unconstrained_cliff_lab import (
        _parse_ratio,
        apply_mask_40,
        build_global_binary_mask_np,
        compute_exact_untouched_params_B,
        eval_heldout_trivia_fast_b,
        install_binary_wrappers,
        run_3axis_microscope_fast_b,
    )
    from .zero_token_scalpel_and_neuron_cliff import (
        SCALPEL_OUT_DIR,
        _ZeroSurgeryUnifiedMaskMLP,
        compute_neuron_mask_params_B,
    )
    from nt_caveman_eval import build_caveman_suite_v2, summarize_caveman_rows

    t_all = time.monotonic()

    # Load ONLY 100% ZERO-TOKEN static weight geometry files (ZERO text/traces!)
    wg = np.load(LAWS_OUT_DIR / f"{laws_tag}_weight_geom.npz")
    cr = np.load(OHSHIT_OUT_DIR / f"{router_tag}_centered_router.npz")
    nz = np.load(SCALPEL_OUT_DIR / f"{neuron_tag}_zero_tok_neurons.npz")

    c_norm = np.array(cr["cent_norm"], dtype=np.float32)               # (40, 256)
    vkurt = np.array(wg["vocab_kurt"], dtype=np.float32)               # (40, 256)
    prod_n = np.array(nz["prod_norm"], dtype=np.float32)               # (40, 256, 512)
    rot_s = np.array(nz["rot_score"], dtype=np.float32)                # (40, 256, 512)
    rot_ratio_ch = np.clip(rot_s / np.maximum(prod_n, 1e-12), 0.0, 1.0)
    rot_ratio_le = np.mean(rot_ratio_ch, axis=2).astype(np.float32)    # (40, 256)

    S_species = compute_species_score_np(c_norm, vkurt, rot_ratio_le)

    # Report exact excess vkurt removal for each mask BEFORE touching GPU!
    vk_ex = np.maximum(vkurt[27:] - 0.30, 0.0)
    vk_tot = float(vk_ex.sum())

    # Build all pure zero-token masks!
    m_cnorm_55 = build_global_binary_mask_np(c_norm, 0.55, per_layer_uniform=False)
    m_cnorm_45 = build_global_binary_mask_np(c_norm, 0.45, per_layer_uniform=False)
    m_cnorm_35 = build_global_binary_mask_np(c_norm, 0.35, per_layer_uniform=False)
    m_shell_128 = build_late_shell_mask_np(S_species, start_layer=27, keep_per_layer=128)
    m_shell_96 = build_late_shell_mask_np(S_species, start_layer=27, keep_per_layer=96)
    m_shell_64 = build_late_shell_mask_np(S_species, start_layer=27, keep_per_layer=64)
    # Hybrid zero-token: Global c_norm f55 in L00-26 + S_species K=64 in L27-39!
    m_combo_zero = m_cnorm_55.copy()
    m_combo_zero[27:] = m_shell_64[27:]

    expert_specs: List[Tuple[str, np.ndarray, str]] = [
        ("S1_L27_39_Shell_K128_zero_out",     m_shell_128, "zero_out"),
        ("S1r_L27_39_Shell_K128_REROUTE",     m_shell_128, "reroute"),
        ("S2_L27_39_Shell_K96_zero_out",      m_shell_96,  "zero_out"),
        ("S2r_L27_39_Shell_K96_REROUTE",      m_shell_96,  "reroute"),
        ("S3_L27_39_Shell_K64_zero_out",      m_shell_64,  "zero_out"),
        ("S3r_L27_39_Shell_K64_REROUTE",      m_shell_64,  "reroute"),
        ("C1_GlobalCNorm_f55_zero_out",       m_cnorm_55,  "zero_out"),
        ("C1r_GlobalCNorm_f55_REROUTE",       m_cnorm_55,  "reroute"),
        ("C2_GlobalCNorm_f45_REROUTE",        m_cnorm_45,  "reroute"),
        ("C3_GlobalCNorm_f35_REROUTE",        m_cnorm_35,  "reroute"),
        ("C4_GlobalCNorm55_x_Shell64_REROUTE", m_combo_zero, "reroute"),
    ]

    e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)
    wrappers = install_binary_wrappers(e, parent_mlps)
    e.effort = "low"
    _ = e.model(mx.array([[1]], dtype=mx.int32), cache=e.model.make_cache(), logits_to_keep=1)
    mx.clear_cache()

    print("\n================ ZERO-TOKEN TWO-SPECIES SHELL & GLOBAL c_norm SWEEP (0 TOKENS OF DATA!) ================", flush=True)
    rows: List[Dict[str, Any]] = []
    SHELL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = SHELL_OUT_DIR / f"{out_tag}.json"

    for name, mask_40, mmode in expert_specs:
        t0 = time.monotonic()
        pinfo = compute_exact_untouched_params_B(mask_40)
        vk_rem = 1.0 - float(vk_ex[mask_40[27:]].sum()) / max(vk_tot, 1e-12)
        apply_mask_40(wrappers, mask_40, mask_mode=mmode)
        micro = run_3axis_microscope_fast_b(e, tag=f"{out_tag}_{name}", batch_size=3, verbose=False)
        triv = eval_heldout_trivia_fast_b(e, tag=f"{out_tag}_{name}", batch_size=3, verbose=False)
        dt = time.monotonic() - t0
        m_num, _ = _parse_ratio(micro["total"])
        t_num, _ = _parse_ratio(triv["leaks"])
        print(
            f"  [{name:35s}] {pinfo['total_B']:5.2f}B | vkRem={100*vk_rem:4.1f}% | "
            f"Micro={micro['total']:5s} (R={micro['by_axis']['read']} W={micro['by_axis']['write']} T={micro['by_axis']['trust']}) | "
            f"Triv={triv['leaks']} | bands={list(pinfo['band_means'].values())} ({dt:.1f}s)",
            flush=True,
        )
        rows.append(
            dict(
                name=name,
                mask_mode=mmode,
                params=pinfo,
                vkurt_removed_L27_39=round(vk_rem, 4),
                micro_total=micro["total"],
                micro_num=m_num,
                micro_by_axis=micro["by_axis"],
                self_prior_gap=micro["self_prior_gap"],
                micro_fails=[pid for pid, r in micro["rows"].items() if not r["ok"]],
                trivia_leaks=triv["leaks"],
                trivia_num=t_num,
                trivia_rows=triv["rows"],
                wall_s=round(dt, 2),
            )
        )
        out_p.write_text(json.dumps(dict(tag=out_tag, wall_s=round(time.monotonic() - t_all, 2), expert_sweep=rows), indent=2), encoding="utf-8")

    # Quick bonus test: Zero-Token Self-Aligned Echo-Neuron Excision ONLY in L27-L39!
    print("\n================ BONUS: ZERO-TOKEN ECHO-NEURON EXCISION (|cos(u_c, d_c)| > 0.25 in L27-L39) ================", flush=True)
    net = e.model.model
    u_wrappers = [_ZeroSurgeryUnifiedMaskMLP(parent_mlps[li]) for li in range(N_LAYERS)]
    for li in range(N_LAYERS):
        net.layers[li].mlp = u_wrappers[li]

    echo_rows: List[Dict[str, Any]] = []
    for cos_thr in (0.30, 0.20):
        t0 = time.monotonic()
        ch_m = np.ones((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=bool)
        # rot_ratio_ch = 1 - |cos(u_c, d_c)| -> drop neurons with rot_ratio_ch < (1 - cos_thr) in L27-39!
        ch_m[27:] = rot_ratio_ch[27:] >= (1.0 - float(cos_thr))
        for li in range(N_LAYERS):
            u_wrappers[li].clear_overrides()
            if li >= 27:
                u_wrappers[li].set_neuron_mask(ch_m[li])
        pinfo = compute_neuron_mask_params_B(ch_m)
        micro = run_3axis_microscope_fast_b(e, tag=f"{out_tag}_echo_{int(cos_thr*100)}", batch_size=3, verbose=False)
        triv = eval_heldout_trivia_fast_b(e, tag=f"{out_tag}_echo_{int(cos_thr*100)}", batch_size=3, verbose=False)
        dt = time.monotonic() - t0
        print(
            f"  [EchoCut_L27_39_cos>{cos_thr:.2f}] {pinfo['total_B']:5.2f}B (kept={100*pinfo['kept_frac']:.1f}% ch) | "
            f"Micro={micro['total']:5s} (R={micro['by_axis']['read']} W={micro['by_axis']['write']} T={micro['by_axis']['trust']}) | "
            f"Triv={triv['leaks']} ({dt:.1f}s)",
            flush=True,
        )
        echo_rows.append(dict(cos_thr=cos_thr, params=pinfo, micro_total=micro["total"], micro_by_axis=micro["by_axis"], trivia_leaks=triv["leaks"], trivia_rows=triv["rows"], wall_s=round(dt, 2)))

    # Reinstall expert wrappers for V1-V12 promotions of top 2 zero-token champions!
    for li in range(N_LAYERS):
        net.layers[li].mlp = wrappers[li]

    v12_promos: List[Dict[str, Any]] = []
    if not skip_v12:
        # Pick #1 best L27-39 Shell (indices 0..5) AND #1 best Global c_norm (indices 6..10)!
        def _rk(i: int) -> Tuple[int, int, float]:
            r = rows[i]
            triv_score = 1 if r["trivia_num"] == 0 else (-r["trivia_num"])
            return (triv_score, r["micro_num"], -r["params"]["total_B"])

        best_shell_i = max(range(6), key=_rk)
        best_cnorm_i = max(range(6, len(rows)), key=_rk)
        suite = build_caveman_suite_v2()
        all_tids = [t["id"] if isinstance(t, dict) else t.id for t in suite]

        print("\n================ FULL V1-V12 VERBATIM TRANSCRIPTS: TOP 2 ZERO-TOKEN CHAMPIONS ================", flush=True)
        for idx in (best_shell_i, best_cnorm_i):
            pname, mask_40, mmode = expert_specs[idx]
            pinfo = rows[idx]["params"]
            t0 = time.monotonic()
            print(
                f"\n>>> PROMOTING ZERO-TOKEN CHAMPION: {pname} ({pinfo['total_B']:.2f}B, Micro={rows[idx]['micro_total']}, Triv={rows[idx]['trivia_leaks']}) <<<",
                flush=True,
            )
            apply_mask_40(wrappers, mask_40, mask_mode=mmode)
            all_rows: List[Dict[str, Any]] = []
            for w0 in range(0, len(all_tids), 3):
                sub_v12 = run_caveman_v2_continuous(
                    e,
                    tag=f"{out_tag}_V12_{pname}_w{w0 // 3}",
                    model_label=pname,
                    task_ids=all_tids[w0 : w0 + 3],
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
            v12_promos.append(dict(name=pname, mask_mode=mmode, params=pinfo, wall_s=round(dt, 2), v12_summary=v12["summary"], v12_audit=aud))
            out_p.write_text(
                json.dumps(dict(tag=out_tag, wall_s=round(time.monotonic() - t_all, 2), expert_sweep=rows, echo_sweep=echo_rows, v12_promotions=v12_promos), indent=2),
                encoding="utf-8",
            )

    for li in range(N_LAYERS):
        net.layers[li].mlp = parent_mlps[li]
    mx.clear_cache()
    print(f"\n[Zero-Token Two-Species Shell Lab] Done in {time.monotonic() - t_all:.1f}s -> {out_p}", flush=True)
    return dict(tag=out_tag, expert_sweep=rows, echo_sweep=echo_rows, v12_promotions=v12_promos)


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-Token Two-Species Shell Excision & Global c_norm Lab")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--tag", type=str, default="two_species_shell_v1")
    ap.add_argument("--skip-v12", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    run_two_species_shell_lab(out_tag=args.tag, skip_v12=bool(args.skip_v12))


if __name__ == "__main__":
    main()
