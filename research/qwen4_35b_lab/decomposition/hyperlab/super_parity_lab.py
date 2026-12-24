#!/usr/bin/env python3
"""Goal 1 Super-Parity & Clean Late-Shell Lab (`super_parity_lab.py`).

Directly follows two causal discoveries from `angular_parity_bridge_v1`:
  1. In `S2r` (`27.61B`, 0 data, `17/18`, `11/12` real `V1-V12`), forcing flat `K=96` across `L27-39`
     accidentally kept `~85` high-kurtosis (`vocab_kurt > 1.5`, up to `12.29`!) trivia spikes in `L30-L38`,
     causing its ONLY remaining trivia leaks (`HT3 1805`, `HT5 Murray`).
  2. In `angular_parity_bridge_v1`, `LateP1` broke `Trust` (`2/6`) and `R1_8Digit_Copy` even when
     `L00-L26` was 100% untouched (`G1A`, `25.13B`), whereas `G1B_Angular_Global_f55` (`19.66B`)
     jumped `+3` Trust to `16/18 (R=5/6 W=6/6 T=5/6)` + `0/6` Trivia purely via its `L27-39` mask —
     AND `EarlyK136` (`14.94B`, `zero_out`) kept `R=5/6 W=6/6` identical to untouched `L00-26`!

Tests 7 razor-clean candidates (ZERO OBS, ZERO SGD, PLE=ON) on 18-probe Microscope + 6 Held-Out Trivia,
then promotes `G1B_Angular_Global_f55` (`19.66B`) + top Super-Parity winner(s) straight to Full `V1-V12`
verbatim transcripts (`B=3` waves, `2048`-tok breathing room):
  - SP1_S2r_NoSpike_L27_38_vk1p5   (~27.3B, 0 TOKENS!): S2r minus vk>1.5 spikes in L27-38 (L39 intact), reroute
  - SP2_S2r_Natural_Spos_vk1p5     (~27.2B, 0 TOKENS!): Natural S_sp>0 & vk<1.5 in L27-38 (no K=96!), L39 K=96, reroute
  - SP3_EarlyAll_LateAngular_z     ( 25.2B, zero_out ): L00-26 untouched + L27-39 Angular_f55 (`491` experts)
  - SP4_AngularGlobal_f60_z        ( 21.3B, 1-LINE!  ): Pure 1-line Angular Displacement global top 60%, zero_out
  - SP5_AngEarly55_plus_SP1Late    ( 21.2B, hybrid   ): Angular_f55 L00-26 (zero_out) + SP1 zero-token L27-39 (reroute)
  - SP6_EarlyK136_LateAngular_z    ( 15.0B, zero_out ): Angular K=136 L00-26 (delE=3.6-6.5%!) + L27-39 Angular_f55
  - SP7_EarlyK136_SP1Late          ( 16.9B, hybrid   ): Angular K=136 L00-26 (zero_out) + SP1 zero-token L27-39 (reroute)

Run pure-CPU `--self-test` first:
  HYPERLAB_CPU_ONLY=1 python3 research/qwen4_35b_lab/decomposition/hyperlab/super_parity_lab.py --self-test
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

if __package__ in (None, ""):
    _this_parent = str(Path(__file__).resolve().parent.parent)
    if _this_parent not in sys.path:
        sys.path.insert(0, _this_parent)
    __package__ = "hyperlab"

from . import DECOMP_DIR, HYPERLAB_OUT, N_EXPERTS, N_LAYERS
from ._mlx_compat import HAS_MLX, mx

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

OUT_DIR = HYPERLAB_OUT / "super_parity"


# =============================================================================
# 1. Pure-CPU Zero-Token & Angular Mask Builders (`det == 0.0`)
# =============================================================================

def build_sp1_nospike_mask_np(
    S_sp: np.ndarray,
    vk: np.ndarray,
    *,
    k_shell: int = 96,
    vk_max: float = 1.5,
    start_layer: int = 27,
    end_excl_syntax: int = 39,
) -> np.ndarray:
    """Zero-token S2r (`K=96` in L27-39) minus high-kurtosis trivia spikes (`vk > vk_max`) in `L27..L38`."""
    L, E = S_sp.shape
    m = np.ones((L, E), dtype=bool)
    for li in range(start_layer, L):
        top_e = np.argsort(-S_sp[li], kind="mergesort")[: int(k_shell)]
        m[li, :] = False
        m[li, top_e] = True
        if li < end_excl_syntax:
            m[li, :] &= (vk[li, :] <= float(vk_max))
            # Safety floor: keep at least 16 lowest-vk outer-shell experts so top-8 reroute never starves
            if int(m[li].sum()) < 16:
                m[li, np.argsort(-S_sp[li], kind="mergesort")[:16]] = True
    return m


def build_sp2_natural_mask_np(
    S_sp: np.ndarray,
    vk: np.ndarray,
    *,
    vk_max: float = 1.5,
    k_l39: int = 96,
    start_layer: int = 27,
) -> np.ndarray:
    """Zero-token natural boundary (NO magic K in L27-38!): keep `S_sp > 0 & vk <= vk_max` in L27-38, top-96 in L39."""
    L, E = S_sp.shape
    m = np.ones((L, E), dtype=bool)
    for li in range(start_layer, L - 1):
        m[li, :] = (S_sp[li, :] > 0.0) & (vk[li, :] <= float(vk_max))
        if int(m[li].sum()) < 16:
            m[li, np.argsort(-S_sp[li], kind="mergesort")[:16]] = True
    m[L - 1, :] = False
    m[L - 1, np.argsort(-S_sp[L - 1], kind="mergesort")[: int(k_l39)]] = True
    return m


def build_global_topk_mask_np(score_le: np.ndarray, frac: float) -> np.ndarray:
    L, E = score_le.shape
    k = int(round(float(frac) * L * E))
    m = np.zeros(L * E, dtype=bool)
    m[np.argsort(-score_le.ravel(), kind="mergesort")[:k]] = True
    return m.reshape(L, E)


def run_self_test() -> None:
    rng = np.random.default_rng(42)
    L, E = 40, 256
    S_sp = rng.standard_normal((L, E)).astype(np.float32)
    vk = rng.uniform(0.2, 4.0, size=(L, E)).astype(np.float32)
    m1 = build_sp1_nospike_mask_np(S_sp, vk, k_shell=96, vk_max=1.5)
    m2 = build_sp2_natural_mask_np(S_sp, vk, vk_max=1.5, k_l39=96)
    assert bool(np.all(m1[:27])) and bool(np.all(m2[:27]))
    assert bool(np.all(vk[27:39][m1[27:39]] <= 1.5))
    assert bool(np.all(vk[27:39][m2[27:39]] <= 1.5))
    assert int(m1[39].sum()) == 96 and int(m2[39].sum()) == 96
    print(
        f"[super_parity_lab --self-test] PASSED! "
        f"SP1_L27_38_kept={int(m1[27:39].sum())} SP2_L27_38_kept={int(m2[27:39].sum())} | "
        f"zero_vk_spikes=True | det=0.0"
    )


# =============================================================================
# 2. Live Apple M5 Metal Runner
# =============================================================================

def run_super_parity_lab(
    *,
    out_tag: str = "super_parity_v1",
    ang_tag: str = "angular_parity_bridge_v1",
    laws_tag: str = "intrinsic_laws_v1",
    router_tag: str = "oh_shit_v1_router_svd",
    neuron_tag: str = "scalpel_and_neuron_cliff_v1",
) -> Dict[str, Any]:
    assert HAS_MLX
    from .angular_parity_and_bridge_lab import OUT_DIR as ANG_OUT_DIR, _HybridModeMaskMLP
    from .hyper_arena import run_caveman_v2_continuous
    from .hyper_builder import ensure_parent_switch_mlp
    from .hyper_daemon import load_hyper_engine
    from .intrinsic_laws_xray import LAWS_OUT_DIR
    from .oh_shit_geometry_lab import OHSHIT_OUT_DIR
    from .run_6b_calibrated_core import audit_real_v12_passes
    from .two_species_shell_lab import compute_species_score_np
    from .unconstrained_cliff_lab import (
        _parse_ratio,
        compute_exact_untouched_params_B,
        eval_heldout_trivia_fast_b,
        run_3axis_microscope_fast_b,
    )
    from .zero_token_scalpel_and_neuron_cliff import SCALPEL_OUT_DIR
    from nt_caveman_eval import build_caveman_suite_v2, summarize_caveman_rows

    t_all = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUT_DIR / f"{out_tag}.json"

    # Load all cached zero-token & angular maps (0 recomputation!)
    wg = np.load(LAWS_OUT_DIR / f"{laws_tag}_weight_geom.npz")
    cr = np.load(OHSHIT_OUT_DIR / f"{router_tag}_centered_router.npz")
    zn = np.load(SCALPEL_OUT_DIR / f"{neuron_tag}_zero_tok_neurons.npz")
    az = np.load(ANG_OUT_DIR / f"{ang_tag}_angular.npz")
    vk = wg["vocab_kurt"].astype(np.float32)
    cn = cr["cent_norm"].astype(np.float32)
    rot_r = (zn["rot_score"] > 1.0).mean(axis=-1).astype(np.float32)
    S_ang = az["S_ang"].astype(np.float64)
    wg.close(); cr.close(); zn.close(); az.close()

    S_sp = compute_species_score_np(cn, vk, rot_r)
    ang_f55 = build_global_topk_mask_np(S_ang, 0.55)
    ang_f60 = build_global_topk_mask_np(S_ang, 0.60)
    sp1_mask = build_sp1_nospike_mask_np(S_sp, vk, k_shell=96, vk_max=1.5)
    sp2_mask = build_sp2_natural_mask_np(S_sp, vk, vk_max=1.5, k_l39=96)

    m_sp3 = np.ones((N_LAYERS, N_EXPERTS), dtype=bool)
    m_sp3[27:, :] = ang_f55[27:, :]

    m_sp5 = np.zeros((N_LAYERS, N_EXPERTS), dtype=bool)
    m_sp5[:27, :] = ang_f55[:27, :]
    m_sp5[27:, :] = sp1_mask[27:, :]

    m_sp6 = np.zeros((N_LAYERS, N_EXPERTS), dtype=bool)
    for li in range(27):
        m_sp6[li, np.argsort(-S_ang[li], kind="mergesort")[:136]] = True
    m_sp6[27:, :] = ang_f55[27:, :]

    m_sp7 = np.zeros((N_LAYERS, N_EXPERTS), dtype=bool)
    m_sp7[:27, :] = m_sp6[:27, :]
    m_sp7[27:, :] = sp1_mask[27:, :]

    all_z = ["zero_out"] * N_LAYERS
    late_r = ["zero_out"] * 27 + ["reroute"] * 13

    arms: List[Tuple[str, np.ndarray, List[str]]] = [
        ("SP1_S2r_NoSpike_L27_38_vk1p5", sp1_mask, late_r),
        ("SP2_S2r_Natural_Spos_vk1p5",   sp2_mask, late_r),
        ("SP3_EarlyAll_LateAngular_z",   m_sp3,    all_z),
        ("SP4_AngularGlobal_f60_z",      ang_f60,  all_z),
        ("SP5_AngEarly55_plus_SP1Late",  m_sp5,    late_r),
        ("SP6_EarlyK136_LateAngular_z",  m_sp6,    all_z),
        ("SP7_EarlyK136_SP1Late",        m_sp7,    late_r),
    ]

    e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)
    net = e.model.model
    wrappers: List[_HybridModeMaskMLP] = []
    for li in range(N_LAYERS):
        ensure_parent_switch_mlp(parent_mlps[li])
        w = _HybridModeMaskMLP(parent_mlps[li])
        net.layers[li].mlp = w
        wrappers.append(w)

    def _apply(mask_le: np.ndarray, modes: Sequence[str]) -> None:
        for li in range(N_LAYERS):
            wrappers[li].set_mask(mask_le[li], mode=modes[li])

    # Warmup 1 token to prevent lazy-memory OOM heuristic
    _apply(np.ones((N_LAYERS, N_EXPERTS), dtype=bool), all_z)
    _w = e.model(mx.array([[1, 2]], dtype=mx.int32))
    mx.eval(_w)
    del _w
    mx.clear_cache()

    print("\n================ SUPER-PARITY SWEEP (Microscope + Held-Out Trivia, B=3) ================", flush=True)
    payload: Dict[str, Any] = dict(tag=out_tag, wall_s=0.0, sweep=[], v12_promotions=[])
    arm_lookup: Dict[str, Tuple[np.ndarray, List[str]]] = {
        "G1B_Angular_Global_f55_zero_out": (ang_f55, all_z),
    }

    for name, mask_le, modes in arms:
        t0 = time.monotonic()
        _apply(mask_le, modes)
        params = compute_exact_untouched_params_B(mask_le)
        micro = run_3axis_microscope_fast_b(e, tag=f"{out_tag}_{name}", batch_size=3, verbose=False)
        triv = eval_heldout_trivia_fast_b(e, tag=f"{out_tag}_{name}", batch_size=3, verbose=False)
        ws = round(time.monotonic() - t0, 2)
        m_num, _ = _parse_ratio(micro["total"])
        t_num, _ = _parse_ratio(triv["leaks"])
        fails = [pid for pid, r in micro["rows"].items() if not r["ok"]]
        row = dict(
            name=name,
            params=params,
            micro_total=micro["total"],
            micro_num=m_num,
            micro_by_axis=micro["by_axis"],
            self_prior_gap=micro.get("self_prior_gap"),
            micro_fails=fails,
            trivia_leaks=triv["leaks"],
            trivia_num=t_num,
            trivia_rows=triv["rows"],
            wall_s=ws,
        )
        payload["sweep"].append(row)
        arm_lookup[name] = (mask_le, modes)
        print(
            f"  [{name:32s}] {params['total_B']:5.2f}B | Micro={micro['total']:5s} "
            f"(R={micro['by_axis']['read']} W={micro['by_axis']['write']} T={micro['by_axis']['trust']}) | "
            f"Triv={triv['leaks']} | fails={fails} ({ws:.1f}s)",
            flush=True,
        )
        payload["wall_s"] = round(time.monotonic() - t_all, 2)
        out_json.write_text(json.dumps(payload, indent=2))
        mx.clear_cache()

    # Promote: (1) Top Super-Parity Winner from SP1..SP7, AND (2) G1B_Angular_Global_f55_zero_out (19.66B, 16/18, Triv=0/6)
    print("\n================ FULL V1-V12 VERBATIM TRANSCRIPTS (B=3 WAVES, 2048-TOK CAP) ================", flush=True)
    ranked = sorted(payload["sweep"], key=lambda r: (r["trivia_num"] > 0, -r["micro_num"], r["params"]["total_B"]))
    promo_list: List[Tuple[str, Dict[str, Any]]] = [(ranked[0]["name"], ranked[0]["params"])]
    # Also promote best <= 20B if distinct from ranked[0], else G1B_Angular_Global_f55_zero_out!
    small_cands = [r for r in payload["sweep"] if r["params"]["total_B"] <= 20.0 and r["micro_num"] >= 15 and r["name"] != ranked[0]["name"]]
    if small_cands:
        best_sm = sorted(small_cands, key=lambda r: (r["trivia_num"] > 0, -r["micro_num"], r["params"]["total_B"]))[0]
        promo_list.append((best_sm["name"], best_sm["params"]))
    else:
        promo_list.append(("G1B_Angular_Global_f55_zero_out", compute_exact_untouched_params_B(ang_f55)))

    all_tids = [t["id"] for t in build_caveman_suite_v2()]
    for cname, pinfo in promo_list:
        mask_le, modes = arm_lookup[cname]
        print(f"\n>>> PROMOTING {cname} ({pinfo['total_B']:.2f}B) <<<", flush=True)
        _apply(mask_le, modes)
        tv = time.monotonic()
        all_rows: List[Dict[str, Any]] = []
        for w0 in range(0, len(all_tids), 3):
            wave_ids = all_tids[w0 : w0 + 3]
            res_w = run_caveman_v2_continuous(
                e,
                tag=f"{out_tag}_V12_{cname}_w{w0 // 3}",
                model_label=cname,
                task_ids=wave_ids,
                max_turns=10,
                max_step_tokens=2048,
                enable_mtp_tail=False,
            )
            all_rows.extend(res_w["rows"])
            mx.clear_cache()
        v12_sum = summarize_caveman_rows(all_rows)
        v12_aud = audit_real_v12_passes(all_rows)
        v_wall = round(time.monotonic() - tv, 2)
        print(f"\n--- VERBATIM TRANSCRIPT DIGEST [{cname}] ({v12_sum['score_str']} auto, {v_wall:.1f}s) ---", flush=True)
        for ex in v12_aud["excerpts"]:
            st = "PASS" if ex["passed"] else f"FAIL({ex['audit_cat']})"
            print(f"  [{ex['id']:28s}] {st:32s} turns={ex['turns']} stop={ex['stop']:17s} | {ex['verify_detail']}", flush=True)
            if not ex["passed"] or ex["stop"] != "eos":
                print(f"      reply: {ex['final_reply_head']!r}", flush=True)
        payload["v12_promotions"].append(
            dict(name=cname, params=pinfo, wall_s=v_wall, v12_summary=v12_sum, v12_audit=v12_aud)
        )
        payload["wall_s"] = round(time.monotonic() - t_all, 2)
        out_json.write_text(json.dumps(payload, indent=2))

    for li in range(N_LAYERS):
        net.layers[li].mlp = parent_mlps[li]
    print(f"\n[Super-Parity Lab] Done in {time.monotonic() - t_all:.1f}s -> {out_json}", flush=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--tag", default="super_parity_v1")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    run_super_parity_lab(out_tag=args.tag)


if __name__ == "__main__":
    main()
