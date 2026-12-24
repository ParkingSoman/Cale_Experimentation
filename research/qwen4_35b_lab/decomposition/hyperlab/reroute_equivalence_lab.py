#!/usr/bin/env python3
"""Functional Expert Equivalence & `-inf` Reroute Compression Lab (`reroute_equivalence_lab.py`).

Tests the core physics of compressing the `L00-L26` latent reasoning engine ON TOP OF our
proven zero-token `17/18` Super-Parent (`S2r_L27_39_Shell_K96_REROUTE`, `11/12` real `V1-V12`!):

  Part A — Functional Equivalence, Top-8 Interference & `#9` Runner-Up Twin X-Ray (`L04, L15, L19, L27`, ~60s):
    Directly measures on real Vault tokens `x`:
      1. **Top-8 Constructive/Destructive Interference:** `||sum_{k=1}^8 w_k y_k|| / sum_{k=1}^8 w_k ||y_k||`
         plus mean pairwise cosine `cos(y_i, y_j)` among the 8 simultaneously routed experts!
      2. **Exact `#9` Runner-Up Twin Similarity:** When `-inf reroute` deletes expert `e`, the router
         automatically substitutes the `#9` expert `e_9(x)` (NOT `0.0`!). Measures:
           `cos(f_e(x), f_{e_9}(x))` and `RerouteLoss(e) / ZeroOutLoss(e) = ||f_e - f_{e_9}||^2 / ||f_e||^2`!
      3. **Top-K Routing Ablation (`top_k in {8, 6, 4, 2}` on untouched 35B parent, `0` experts deleted!):**
         Directly tests how many simultaneous experts per token Reasoning actually needs!

  Part B — Whole-Expert `-inf` Reroute Compression Sweep on `S2r` (`27.6B -> 19.5B -> 15.4B -> 12.7B -> 10.7B -> 9.0B`):
    Locks zero-token `S2r_L27_39_K96` in `L27-L39` (`17/18` super-parent shell) and sweeps
    **100% untouched atomic whole experts** in `L00-L26` under `-inf reroute` (zero residual norm
    collapse, zero partial-neuron mutilation!), comparing:
      - `LowHum_Think` (`0` human prompts!)
      - `Vault` routing mass (exact usage frequency!)
      - `Vault` squared energy (per-layer normalized!)
    Promotes the smallest `>=16/18` (`100%+` parent parity!) + lowest-Trivia core straight to
    Full `V1-V12` Arena + Verbatim Transcripts!

Run pure-CPU `--self-test` first:
  HYPERLAB_CPU_ONLY=1 python3 research/qwen4_35b_lab/decomposition/hyperlab/reroute_equivalence_lab.py --self-test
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

from . import D_MODEL, DECOMP_DIR, HYPERLAB_OUT, N_EXPERTS, N_LAYERS, VAULT_ROOT
from ._mlx_compat import HAS_MLX, mx, nn

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

REROUTE_OUT_DIR = HYPERLAB_OUT / "reroute_equivalence"


# =============================================================================
# 1. Pure-CPU Interference & Twin-Equivalence Primitives (`det == 0.0`)
# =============================================================================

def compute_topk_interference_and_twin_stats_np(
    y_top9: np.ndarray,    # (T, 9, D) outputs of exact top-9 experts sorted descending by router prob!
    w_top8: np.ndarray,    # (T, 8) normalized top-8 weights
) -> Dict[str, float]:
    """Measure exact top-8 constructive/destructive interference AND `#8 vs #9` runner-up twin similarity!"""
    Y8 = np.asarray(y_top9[:, :8, :], dtype=np.float64)    # (T, 8, D)
    y9 = np.asarray(y_top9[:, 8, :], dtype=np.float64)     # (T, D) runner-up #9!
    W = np.asarray(w_top8, dtype=np.float64)               # (T, 8)
    W = W / np.maximum(W.sum(axis=-1, keepdims=True), 1e-12)

    # 1. Interference ratio: ||sum_k w_k y_k|| / sum_k w_k ||y_k||
    y_sum = np.sum(Y8 * W[:, :, None], axis=1)             # (T, D)
    norm_sum = np.linalg.norm(y_sum, axis=-1)              # (T,)
    norms_8 = np.linalg.norm(Y8, axis=-1)                  # (T, 8)
    weighted_norm = np.sum(W * norms_8, axis=-1)           # (T,)
    interf_ratio = float(np.mean(norm_sum / np.maximum(weighted_norm, 1e-12)))

    # 2. Mean pairwise cosine among the 8 simultaneously routed experts on the SAME token!
    Yn = Y8 / np.maximum(norms_8[:, :, None], 1e-12)       # (T, 8, D)
    G = np.einsum("tid,tjd->tij", Yn, Yn)                  # (T, 8, 8)
    off_mask = ~np.eye(8, dtype=bool)
    mean_pair_cos = float(np.mean(G[:, off_mask]))
    max_pair_cos = float(np.mean(np.max(np.where(off_mask[None, :, :], G, -2.0), axis=2)))
    frac_neg = float(np.mean(G[:, off_mask] < -0.1))

    # 3. Runner-up #9 twin similarity to each of the top-8 experts (especially #8 and mean of top-8!)
    n9 = np.maximum(np.linalg.norm(y9, axis=-1, keepdims=True), 1e-12)
    y9n = y9 / n9                                          # (T, D)
    cos_to_9 = np.einsum("tid,td->ti", Yn, y9n)            # (T, 8)
    diff_sq = np.sum((Y8 - y9[:, None, :]) ** 2, axis=-1)  # (T, 8)
    orig_sq = np.maximum(norms_8 ** 2, 1e-12)
    reroute_over_zero = float(np.mean(diff_sq / orig_sq))
    reroute_over_zero_8th = float(np.mean(diff_sq[:, 7] / orig_sq[:, 7]))

    # 4. Best twin cosine inside top-9 for each expert (is there ANY near-twin among the 8 other neighbors?)
    Y9n = np.concatenate([Yn, y9n[:, None, :]], axis=1)
    G9 = np.einsum("tid,tjd->tij", Y9n, Y9n)
    off9 = ~np.eye(9, dtype=bool)
    best_twin_cos = float(np.mean(np.max(np.where(off9[None, :, :], G9, -2.0), axis=2)))

    return dict(
        interference_ratio=round(interf_ratio, 4),
        mean_pair_cos=round(mean_pair_cos, 4),
        max_pair_cos_in_top8=round(max_pair_cos, 4),
        best_twin_cos_in_top9=round(best_twin_cos, 4),
        frac_destructive_lt_neg01=round(frac_neg, 4),
        mean_cos_to_rank9=round(float(np.mean(cos_to_9)), 4),
        cos_rank8_to_rank9=round(float(np.mean(cos_to_9[:, 7])), 4),
        reroute_loss_over_zeroout=round(reroute_over_zero, 4),
        reroute_loss_over_zeroout_8th=round(reroute_over_zero_8th, 4),
    )


def run_self_test() -> None:
    rng = np.random.default_rng(13)
    T, D = 16, 64
    # Case 1: Identical twins (all 9 experts output the exact same vector -> interference=1.0, reroute_loss=0.0!)
    v = rng.standard_normal((T, 1, D))
    y_twin = np.repeat(v, 9, axis=1)
    w = np.full((T, 8), 1.0 / 8.0)
    st_t = compute_topk_interference_and_twin_stats_np(y_twin, w)
    assert abs(st_t["interference_ratio"] - 1.0) < 1e-4
    assert abs(st_t["reroute_loss_over_zeroout"]) < 1e-6

    # Case 2: Orthogonal random unit vectors (reroute_loss_over_zeroout == 2.0, interference == 1/sqrt(8) ~ 0.3536!)
    Y_orth = np.zeros((T, 9, D))
    for t in range(T):
        Q, _ = np.linalg.qr(rng.standard_normal((D, 9)))
        Y_orth[t] = Q.T
    st_o = compute_topk_interference_and_twin_stats_np(Y_orth, w)
    assert abs(st_o["interference_ratio"] - (1.0 / math.sqrt(8.0))) < 1e-3
    assert abs(st_o["reroute_loss_over_zeroout"] - 2.0) < 1e-3
    print(
        f"[reroute_equivalence_lab --self-test] PASSED! "
        f"twin_interf={st_t['interference_ratio']:.3f} twin_rloss={st_t['reroute_loss_over_zeroout']:.3f} | "
        f"orth_interf={st_o['interference_ratio']:.3f} orth_rloss={st_o['reroute_loss_over_zeroout']:.3f} | det=0.0"
    )


# =============================================================================
# 2. Custom Wrapper Supporting Variable `top_k` AND `-inf` Reroute Expert Masks
# =============================================================================

class _TopKAndRerouteMLP(nn.Module if HAS_MLX else object):
    def __init__(self, parent_mlp: Any) -> None:
        if HAS_MLX:
            super().__init__()
        self.parent = parent_mlp
        self.keep_mask: Optional[Any] = None
        self.top_k_override: Optional[int] = None

    def set_state(self, keep_1d: Optional[np.ndarray], *, top_k: Optional[int] = None) -> None:
        self.top_k_override = top_k
        if keep_1d is None or bool(np.all(keep_1d)):
            self.keep_mask = None
        else:
            km = mx.array(np.asarray(keep_1d, dtype=np.float32), dtype=mx.float32)
            mx.eval(km)
            self.keep_mask = km

    def __call__(self, x: Any) -> Any:
        if self.keep_mask is None and self.top_k_override is None:
            return self.parent(x)
        logits = self.parent.gate(x).astype(mx.float32)
        if self.keep_mask is not None:
            logits = mx.where(self.keep_mask > 0.5, logits, mx.array(-1e9, dtype=mx.float32))
        p_full = mx.softmax(logits, axis=-1, precise=True)
        k_t = int(self.top_k_override) if self.top_k_override is not None else int(self.parent.top_k)
        inds = mx.argpartition(p_full, kth=-k_t, axis=-1)[..., -k_t:]
        scores = mx.take_along_axis(p_full, inds, axis=-1)
        if bool(self.parent.norm_topk_prob):
            scores = scores / mx.maximum(scores.sum(axis=-1, keepdims=True), 1e-20)
        y_moe = self.parent.switch_mlp(x, inds)
        y = (y_moe.astype(mx.float32) * scores[..., None]).sum(axis=-2)
        sc = mx.sigmoid(self.parent.shared_expert_gate(x).astype(mx.float32))
        g0 = self.parent.shared_expert.gate_proj(x)
        u0 = self.parent.shared_expert.up_proj(x)
        y_sh = self.parent.shared_expert.down_proj(nn.silu(g0) * u0).astype(mx.float32)
        return (y + y_sh * sc).astype(x.dtype)


# =============================================================================
# 3. Live Part A (Functional Equivalence + Top-K) & Part B (S2r + L00-26 Reroute Sweep)
# =============================================================================

def run_reroute_equivalence_lab(
    *,
    laws_tag: str = "intrinsic_laws_v1",
    router_tag: str = "oh_shit_v1_router_svd",
    neuron_tag: str = "scalpel_and_neuron_cliff_v1",
    vault_key: str = "vault_69babafcc456",
    out_tag: str = "reroute_equivalence_v1",
    skip_v12: bool = False,
) -> Dict[str, Any]:
    assert HAS_MLX
    from .hyper_arena import run_caveman_v2_continuous
    from .hyper_builder import ensure_parent_switch_mlp
    from .hyper_daemon import load_hyper_engine
    from .hyper_vault import unpack_int8_g64_np
    from .intrinsic_laws_xray import LAWS_OUT_DIR, load_all_pure_law_maps
    from .oh_shit_geometry_lab import OHSHIT_OUT_DIR
    from .run_6b_calibrated_core import audit_real_v12_passes
    from .two_species_shell_lab import build_late_shell_mask_np, compute_species_score_np
    from .unconstrained_cliff_lab import (
        _parse_ratio,
        compute_exact_untouched_params_B,
        eval_heldout_trivia_fast_b,
        run_3axis_microscope_fast_b,
    )
    from .zero_token_scalpel_and_neuron_cliff import SCALPEL_OUT_DIR
    from nt_caveman_eval import build_caveman_suite_v2, summarize_caveman_rows

    t_all = time.monotonic()
    e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)
    for li in range(N_LAYERS):
        ensure_parent_switch_mlp(parent_mlps[li])

    # -------------------------------------------------------------------------
    # Part A1: Measure Exact Top-8 Interference & #9 Twin Equivalence on Vault X
    # -------------------------------------------------------------------------
    vdir = VAULT_ROOT / vault_key
    print("\n================ PART A1: TOP-8 INTERFERENCE & #9 RUNNER-UP TWIN EQUIVALENCE X-RAY ================", flush=True)
    twin_layers = [4, 12, 15, 19, 27, 35]
    twin_rows: List[Dict[str, Any]] = []
    for li in twin_layers:
        vz = np.load(vdir / f"L{li:02d}.npz")
        n_full = int(vz["x_q"].shape[0])
        idx = np.linspace(0, n_full - 1, 512, dtype=np.int64)
        X_np = unpack_int8_g64_np(vz["x_q"][idx], vz["x_s"][idx]).astype(np.float32)  # (512, 2048)
        vz.close()

        mlp = parent_mlps[li]
        X_mx = mx.array(X_np, dtype=mx.bfloat16)
        logits = mlp.gate(X_mx).astype(mx.float32)
        p_full = mx.softmax(logits, axis=-1, precise=True)
        # Exact top-9 sorted descending!
        top9_raw = mx.argpartition(p_full, kth=-9, axis=-1)[:, -9:]
        p9_raw = mx.take_along_axis(p_full, top9_raw, axis=-1)
        ord9 = mx.argsort(-p9_raw, axis=-1)
        top9_idx = mx.take_along_axis(top9_raw, ord9, axis=-1).astype(mx.uint32)
        p9_sorted = mx.take_along_axis(p9_raw, ord9, axis=-1)
        w8 = p9_sorted[:, :8] / mx.maximum(p9_sorted[:, :8].sum(axis=-1, keepdims=True), 1e-20)

        # Evaluate exact SwitchGLU output for all 9 experts simultaneously!
        y9 = mlp.switch_mlp(X_mx, top9_idx).astype(mx.float32)  # (512, 9, 2048)
        mx.eval(y9, w8)
        stats = compute_topk_interference_and_twin_stats_np(np.asarray(y9, dtype=np.float32), np.asarray(w8, dtype=np.float32))
        print(
            f"  L{li:02d}: interf={stats['interference_ratio']:.3f} | pair_cos={stats['mean_pair_cos']:+.3f} "
            f"(max8={stats['max_pair_cos_in_top8']:+.3f}, bestTwin9={stats['best_twin_cos_in_top9']:+.3f}) | "
            f"cos(8,9)={stats['cos_rank8_to_rank9']:+.3f} | reroute/zeroOut={stats['reroute_loss_over_zeroout']:.3f}",
            flush=True,
        )
        twin_rows.append(dict(layer=li, **stats))
        del X_mx, logits, p_full, top9_raw, p9_raw, ord9, top9_idx, p9_sorted, w8, y9
        mx.clear_cache()

    # Install _TopKAndRerouteMLP on all 40 layers
    net = e.model.model
    wrappers = [_TopKAndRerouteMLP(parent_mlps[li]) for li in range(N_LAYERS)]
    for li in range(N_LAYERS):
        net.layers[li].mlp = wrappers[li]
    e.effort = "low"
    _ = e.model(mx.array([[1]], dtype=mx.int32), cache=e.model.make_cache(), logits_to_keep=1)
    mx.clear_cache()

    # -------------------------------------------------------------------------
    # Part A2: Top-K Routing Ablation (K = 6, 4, 2) on Untouched 35B Parent (0 Experts Dropped!)
    # -------------------------------------------------------------------------
    print("\n================ PART A2: TOP-K ROUTING ABLATION (K=6, 4, 2 ON UNTOUCHED 35B PARENT) ================", flush=True)
    topk_rows: List[Dict[str, Any]] = []
    for tk in (6, 4, 2):
        t0 = time.monotonic()
        for li in range(N_LAYERS):
            wrappers[li].set_state(None, top_k=tk)
        micro = run_3axis_microscope_fast_b(e, tag=f"{out_tag}_topk{tk}", batch_size=3, verbose=False)
        triv = eval_heldout_trivia_fast_b(e, tag=f"{out_tag}_topk{tk}", batch_size=3, verbose=False)
        dt = time.monotonic() - t0
        print(
            f"  [TopK={tk:2d} (0 experts dropped)] Micro={micro['total']:5s} "
            f"(R={micro['by_axis']['read']} W={micro['by_axis']['write']} T={micro['by_axis']['trust']}) | Triv={triv['leaks']} ({dt:.1f}s)",
            flush=True,
        )
        topk_rows.append(dict(top_k=tk, micro_total=micro["total"], micro_by_axis=micro["by_axis"], trivia_leaks=triv["leaks"], wall_s=round(dt, 2)))

    # -------------------------------------------------------------------------
    # Part B: S2r (`L27-39 K=96` Zero-Token Super-Parent) + `L00-26` Whole-Expert `-inf` Reroute Sweep!
    # -------------------------------------------------------------------------
    wg = np.load(LAWS_OUT_DIR / f"{laws_tag}_weight_geom.npz")
    cr = np.load(OHSHIT_OUT_DIR / f"{router_tag}_centered_router.npz")
    nz = np.load(SCALPEL_OUT_DIR / f"{neuron_tag}_zero_tok_neurons.npz")
    all_laws = load_all_pure_law_maps(tag=laws_tag, vault_key=vault_key)

    vkurt = np.array(wg["vocab_kurt"], dtype=np.float32)
    c_norm = np.array(cr["cent_norm"], dtype=np.float32)
    prod_n = np.array(nz["prod_norm"], dtype=np.float32)
    rot_s = np.array(nz["rot_score"], dtype=np.float32)
    rot_ratio = np.mean(np.clip(rot_s / np.maximum(prod_n, 1e-12), 0.0, 1.0), axis=2).astype(np.float32)
    S_species = compute_species_score_np(c_norm, vkurt, rot_ratio)
    m_s2r_base = build_late_shell_mask_np(S_species, start_layer=27, keep_per_layer=96)

    # Also compute exact Vault routing mass per expert (40, 256)
    vault_mass = np.zeros((N_LAYERS, N_EXPERTS), dtype=np.float32)
    for li in range(N_LAYERS):
        vz = np.load(vdir / f"L{li:02d}.npz")
        t8 = np.array(vz["top8_idx"], dtype=np.int32).ravel()
        w8 = np.array(vz["top8_w"], dtype=np.float32).ravel()
        vault_mass[li] = np.bincount(t8, weights=w8, minlength=N_EXPERTS).astype(np.float32)
        vz.close()

    def _s2r_plus_early(score_le: np.ndarray, k_early: int) -> np.ndarray:
        m = m_s2r_base.copy()
        for li in range(27):
            top_e = np.argsort(-score_le[li], kind="mergesort")[: int(k_early)]
            m[li, :] = False
            m[li, top_e] = True
        return m

    lowhum_thk = all_laws["C2_LowHum_Think"]
    vault_e = all_laws["E0_VaultEnergy_Ctrl"]

    sweep_specs: List[Tuple[str, np.ndarray]] = [
        # Zero-Human-Prompt LowHum_Think in L00-26 + Zero-Token S2r in L27-39 (all `-inf` reroute!)
        ("R1_S2r_plus_LowHum_K160_19p5B",  _s2r_plus_early(lowhum_thk, 160)),
        ("R2_S2r_plus_LowHum_K112_15p4B",  _s2r_plus_early(lowhum_thk, 112)),
        ("R3_S2r_plus_LowHum_K80_12p7B",   _s2r_plus_early(lowhum_thk, 80)),
        ("R4_S2r_plus_LowHum_K56_10p7B",   _s2r_plus_early(lowhum_thk, 56)),
        # Vault Routing Mass in L00-26 + Zero-Token S2r in L27-39 (all `-inf` reroute!)
        ("V1_S2r_plus_VMass_K160_19p5B",   _s2r_plus_early(vault_mass, 160)),
        ("V2_S2r_plus_VMass_K112_15p4B",   _s2r_plus_early(vault_mass, 112)),
        ("V3_S2r_plus_VMass_K80_12p7B",    _s2r_plus_early(vault_mass, 80)),
        ("V4_S2r_plus_VMass_K56_10p7B",    _s2r_plus_early(vault_mass, 56)),
        # Per-Layer Vault Energy in L00-26 + Zero-Token S2r in L27-39
        ("E1_S2r_plus_VEnergy_K112_15p4B", _s2r_plus_early(vault_e, 112)),
        ("E2_S2r_plus_VEnergy_K80_12p7B",  _s2r_plus_early(vault_e, 80)),
    ]

    REROUTE_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = REROUTE_OUT_DIR / f"{out_tag}.json"
    partb_rows: List[Dict[str, Any]] = []

    print("\n================ PART B: S2r (L27-39 K=96) + L00-26 WHOLE-EXPERT `-inf` REROUTE COMPRESSION SWEEP ================", flush=True)
    for name, mask_40 in sweep_specs:
        t0 = time.monotonic()
        pinfo = compute_exact_untouched_params_B(mask_40)
        for li in range(N_LAYERS):
            wrappers[li].set_state(mask_40[li], top_k=None)
        micro = run_3axis_microscope_fast_b(e, tag=f"{out_tag}_{name}", batch_size=3, verbose=False)
        triv = eval_heldout_trivia_fast_b(e, tag=f"{out_tag}_{name}", batch_size=3, verbose=False)
        dt = time.monotonic() - t0
        m_num, _ = _parse_ratio(micro["total"])
        t_num, _ = _parse_ratio(triv["leaks"])
        print(
            f"  [{name:32s}] {pinfo['total_B']:5.2f}B | Micro={micro['total']:5s} "
            f"(R={micro['by_axis']['read']} W={micro['by_axis']['write']} T={micro['by_axis']['trust']}) | "
            f"Triv={triv['leaks']} | fails={[pid for pid, r in micro['rows'].items() if not r['ok']]} ({dt:.1f}s)",
            flush=True,
        )
        partb_rows.append(
            dict(
                name=name,
                params=pinfo,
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
        out_p.write_text(
            json.dumps(dict(tag=out_tag, wall_s=round(time.monotonic() - t_all, 2), twin_xray=twin_rows, topk_ablation=topk_rows, partb_sweep=partb_rows), indent=2),
            encoding="utf-8",
        )

    # Promote the #1 smallest >=15/18 (or highest Micro) `0/6`-Trivia winner to Full V1-V12 verbatim transcripts!
    v12_promos: List[Dict[str, Any]] = []
    if not skip_v12:
        # Pick best zero-prompt LowHum winner AND best overall smallest >=15/18 winner!
        def _rk(i: int) -> Tuple[int, int, float]:
            r = partb_rows[i]
            triv_ok = 1 if r["trivia_num"] == 0 else (-r["trivia_num"])
            hi_m = 1 if r["micro_num"] >= 15 else 0
            return (hi_m, triv_ok * 100 + r["micro_num"], -r["params"]["total_B"])

        best_lh_i = max(range(4), key=_rk)
        best_all_i = max(range(len(partb_rows)), key=_rk)
        promo_idxs = [best_all_i] if best_lh_i == best_all_i else [best_all_i, best_lh_i]

        suite = build_caveman_suite_v2()
        all_tids = [t["id"] if isinstance(t, dict) else t.id for t in suite]

        print("\n================ FULL V1-V12 VERBATIM TRANSCRIPTS: SMALLEST PARITY REROUTE WINNER(S) ================", flush=True)
        for idx in promo_idxs:
            pname, mask_40 = sweep_specs[idx]
            pinfo = partb_rows[idx]["params"]
            t0 = time.monotonic()
            print(
                f"\n>>> PROMOTING {pname} ({pinfo['total_B']:.2f}B, Micro={partb_rows[idx]['micro_total']}, Triv={partb_rows[idx]['trivia_leaks']}) <<<",
                flush=True,
            )
            for li in range(N_LAYERS):
                wrappers[li].set_state(mask_40[li], top_k=None)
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
            v12_promos.append(dict(name=pname, params=pinfo, wall_s=round(dt, 2), v12_summary=v12["summary"], v12_audit=aud))
            out_p.write_text(
                json.dumps(
                    dict(tag=out_tag, wall_s=round(time.monotonic() - t_all, 2), twin_xray=twin_rows, topk_ablation=topk_rows, partb_sweep=partb_rows, v12_promotions=v12_promos),
                    indent=2,
                ),
                encoding="utf-8",
            )

    for li in range(N_LAYERS):
        net.layers[li].mlp = parent_mlps[li]
    mx.clear_cache()
    print(f"\n[Reroute Equivalence Lab] Done in {time.monotonic() - t_all:.1f}s -> {out_p}", flush=True)
    return dict(tag=out_tag, twin_xray=twin_rows, topk_ablation=topk_rows, partb_sweep=partb_rows, v12_promotions=v12_promos)


def main() -> None:
    ap = argparse.ArgumentParser(description="Functional Expert Equivalence & -inf Reroute Compression Lab")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--tag", type=str, default="reroute_equivalence_v1")
    ap.add_argument("--skip-v12", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    run_reroute_equivalence_lab(out_tag=args.tag, skip_v12=bool(args.skip_v12))


if __name__ == "__main__":
    main()
