#!/usr/bin/env python3
"""Pure Single-Law Parity Lab (`pure_single_law_parity_lab.py`).

Honors Shonu's simplicity & `>=100%` parity first rule:
  Strips out ALL multi-term composites and hardcoded `L27` layer boundaries to find the
  **SINGLE CLEANEST ZERO-TOKEN PHYSICAL LAW** that hits `>=100%` parent reasoning parity
  (`>=17/18` Micro, `>=11/12` real `V1-V12`) AND `0/6` Held-Out Trivia!

Tests (100% ZERO tokens of data needed to build ANY mask!):
  1. **ONE Universal Law Across ALL 40 Layers (`vocab_kurt < tau`, ZERO layer boundary!):**
     Sweeps `tau in {2.00, 1.00, 0.70, 0.55, 0.45}` with `-inf reroute` (plus `zero_out` check at `tau=0.70`).
     Because `vocab_kurt` is naturally `0.29-0.31` in `L00-23` and explodes up to `71.5` in `L27-39`,
     ONE single number `tau` automatically leaves `L00-23` intact and strips the trivia shell!
  2. **Clean 1-Variable Ablation of `S2r`'s 3 Terms (`L27-39, K=96, reroute`):**
     Tests `-vocab_kurt` ONLY vs `+c_norm` ONLY vs `+rot_ratio` ONLY to prove which single term
     actually drives the `17/18` (`T=5/6`) super-parent gain and drop everything redundant!
  3. **Zero-Token `0/6` Trivia Lock (`vocab_kurt < tau` + `RouterSVD rank=24/32`):**
     Tests whether combining our TWO cleanest zero-token discoveries (universal `vocab_kurt < tau` +
     low-rank centered router SVD) eliminates the last 2 trivia leaks (`HT3 1805`, `HT5 Murray`)
     while keeping `17-18/18` super-parent reasoning!
  4. **Full `V1-V12` Arena + Verbatim Transcripts (`B=3` waves)** on the cleanest winning single law!

Run pure-CPU `--self-test` first:
  HYPERLAB_CPU_ONLY=1 python3 research/qwen4_35b_lab/decomposition/hyperlab/pure_single_law_parity_lab.py --self-test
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

from . import DECOMP_DIR, HYPERLAB_OUT, N_EXPERTS, N_LAYERS
from ._mlx_compat import HAS_MLX, mx, nn

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

PARITY_OUT_DIR = HYPERLAB_OUT / "pure_single_law_parity"


def build_universal_vkurt_mask_np(vkurt_le: np.ndarray, tau: float, *, min_per_layer: int = 8) -> np.ndarray:
    """ONE universal physical threshold across all 40 layers (`vkurt < tau`), zero layer bands!

    Safety floor `min_per_layer=8` ensures top-8 rerouting always has >= 8 legal experts.
    """
    vk = np.asarray(vkurt_le, dtype=np.float64)
    L, E = vk.shape
    mask = vk < float(tau)
    for l in range(L):
        if int(mask[l].sum()) < int(min_per_layer):
            keep_e = np.argsort(vk[l], kind="mergesort")[: int(min_per_layer)]
            mask[l, keep_e] = True
    return mask


def run_self_test() -> None:
    rng = np.random.default_rng(7)
    vk = np.full((40, 256), 0.30, dtype=np.float32)
    vk[27:, 128:] = rng.uniform(2.0, 20.0, size=(13, 128)).astype(np.float32)
    m = build_universal_vkurt_mask_np(vk, tau=1.0)
    assert bool(np.all(m[:27, :]))
    assert bool(np.all(m[27:, :128])) and not bool(np.any(m[27:, 128:]))
    # Safety floor check when tau is below every value in a layer
    m_low = build_universal_vkurt_mask_np(vk, tau=0.01, min_per_layer=8)
    assert all(int(m_low[l].sum()) == 8 for l in range(40))
    print("[pure_single_law_parity_lab --self-test] PASSED! Universal vkurt<tau recovered L00-26=100%, L27-39=128/256 | det=0.0")


class _MaskAndRouterMLP(nn.Module if HAS_MLX else object):
    """Exact zero-surgery wrapper supporting BOTH expert mask (`reroute`/`zero_out`) AND optional rank-k router."""

    def __init__(self, parent_mlp: Any) -> None:
        if HAS_MLX:
            super().__init__()
        self.parent = parent_mlp
        self.keep_mask: Optional[Any] = None
        self.mask_mode: str = "reroute"
        self.W_router_override: Optional[Any] = None

    def set_state(
        self,
        keep_1d: Optional[np.ndarray],
        *,
        mask_mode: str = "reroute",
        W_router: Optional[np.ndarray] = None,
    ) -> None:
        self.mask_mode = str(mask_mode)
        if keep_1d is None or bool(np.all(keep_1d)):
            self.keep_mask = None
        else:
            km = mx.array(np.asarray(keep_1d, dtype=np.float32), dtype=mx.float32)
            mx.eval(km)
            self.keep_mask = km
        if W_router is None:
            self.W_router_override = None
        else:
            wr = mx.array(np.asarray(W_router, dtype=np.float32), dtype=mx.float32)
            mx.eval(wr)
            self.W_router_override = wr

    def __call__(self, x: Any) -> Any:
        if self.keep_mask is None and self.W_router_override is None:
            return self.parent(x)
        if self.W_router_override is None:
            logits = self.parent.gate(x).astype(mx.float32)
        else:
            logits = mx.matmul(x.astype(mx.float32), mx.transpose(self.W_router_override))
        if self.keep_mask is not None and self.mask_mode == "reroute":
            logits = mx.where(self.keep_mask > 0.5, logits, mx.array(-1e9, dtype=mx.float32))
        p_full = mx.softmax(logits, axis=-1, precise=True)
        k_t = int(self.parent.top_k)
        inds = mx.argpartition(p_full, kth=-k_t, axis=-1)[..., -k_t:]
        scores = mx.take_along_axis(p_full, inds, axis=-1)
        if bool(self.parent.norm_topk_prob):
            scores = scores / mx.maximum(scores.sum(axis=-1, keepdims=True), 1e-20)
        if self.keep_mask is not None and self.mask_mode == "zero_out":
            scores = scores * self.keep_mask[inds]
        y_moe = self.parent.switch_mlp(x, inds)
        y = (y_moe.astype(mx.float32) * scores[..., None]).sum(axis=-2)
        sc = mx.sigmoid(self.parent.shared_expert_gate(x).astype(mx.float32))
        g0 = self.parent.shared_expert.gate_proj(x)
        u0 = self.parent.shared_expert.up_proj(x)
        y_sh = self.parent.shared_expert.down_proj(nn.silu(g0) * u0).astype(mx.float32)
        return (y + y_sh * sc).astype(x.dtype)


def run_single_law_parity_lab(
    *,
    laws_tag: str = "intrinsic_laws_v1",
    router_tag: str = "oh_shit_v1_router_svd",
    neuron_tag: str = "scalpel_and_neuron_cliff_v1",
    out_tag: str = "pure_single_law_parity_v1",
    skip_v12: bool = False,
) -> Dict[str, Any]:
    assert HAS_MLX
    from .hyper_arena import run_caveman_v2_continuous
    from .hyper_builder import ensure_parent_switch_mlp
    from .hyper_daemon import load_hyper_engine
    from .intrinsic_laws_xray import LAWS_OUT_DIR, _deq_linear_mlx
    from .oh_shit_geometry_lab import OHSHIT_OUT_DIR, centered_router_svd_np, reconstruct_centered_rank_k_np
    from .run_6b_calibrated_core import audit_real_v12_passes
    from .two_species_shell_lab import build_late_shell_mask_np
    from .unconstrained_cliff_lab import (
        _parse_ratio,
        compute_exact_untouched_params_B,
        eval_heldout_trivia_fast_b,
        run_3axis_microscope_fast_b,
    )
    from .zero_token_scalpel_and_neuron_cliff import SCALPEL_OUT_DIR
    from nt_caveman_eval import build_caveman_suite_v2, summarize_caveman_rows

    t_all = time.monotonic()

    wg = np.load(LAWS_OUT_DIR / f"{laws_tag}_weight_geom.npz")
    cr = np.load(OHSHIT_OUT_DIR / f"{router_tag}_centered_router.npz")
    nz = np.load(SCALPEL_OUT_DIR / f"{neuron_tag}_zero_tok_neurons.npz")

    vkurt = np.array(wg["vocab_kurt"], dtype=np.float32)
    c_norm = np.array(cr["cent_norm"], dtype=np.float32)
    prod_n = np.array(nz["prod_norm"], dtype=np.float32)
    rot_s = np.array(nz["rot_score"], dtype=np.float32)
    rot_ratio = np.mean(np.clip(rot_s / np.maximum(prod_n, 1e-12), 0.0, 1.0), axis=2).astype(np.float32)

    e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)
    for li in range(N_LAYERS):
        ensure_parent_switch_mlp(parent_mlps[li])

    # Precompute 40L centered router SVDs for the zero-token rank-24/32 combo test (~2s)
    svd_40 = []
    for li in range(N_LAYERS):
        Wr_mx = _deq_linear_mlx(parent_mlps[li].gate)
        mx.eval(Wr_mx)
        svd_40.append(centered_router_svd_np(np.asarray(Wr_mx, dtype=np.float32)))
        del Wr_mx

    net = e.model.model
    wrappers = [_MaskAndRouterMLP(parent_mlps[li]) for li in range(N_LAYERS)]
    for li in range(N_LAYERS):
        net.layers[li].mlp = wrappers[li]
    e.effort = "low"
    _ = e.model(mx.array([[1]], dtype=mx.int32), cache=e.model.make_cache(), logits_to_keep=1)
    mx.clear_cache()

    # Build pure 1-law candidates (name, mask_40, mask_mode, router_rank_or_None)
    specs: List[Tuple[str, np.ndarray, str, Optional[int]]] = [
        # 1. ONE universal number across ALL 40 layers: vocab_kurt < tau (ZERO layer boundary!)
        ("U1_UnivVKurt_lt2p00_reroute",    build_universal_vkurt_mask_np(vkurt, 2.00), "reroute", None),
        ("U2_UnivVKurt_lt1p00_reroute",    build_universal_vkurt_mask_np(vkurt, 1.00), "reroute", None),
        ("U3_UnivVKurt_lt0p70_reroute",    build_universal_vkurt_mask_np(vkurt, 0.70), "reroute", None),
        ("U3z_UnivVKurt_lt0p70_zero_out",  build_universal_vkurt_mask_np(vkurt, 0.70), "zero_out", None),
        ("U4_UnivVKurt_lt0p55_reroute",    build_universal_vkurt_mask_np(vkurt, 0.55), "reroute", None),
        ("U5_UnivVKurt_lt0p45_reroute",    build_universal_vkurt_mask_np(vkurt, 0.45), "reroute", None),
        # 2. Clean 1-term ablation of S2r (L27-39, K=96, reroute): which ONE term drove 17/18?!
        ("A1_ONLY_NegVKurt_L27_39_K96",    build_late_shell_mask_np(-vkurt, start_layer=27, keep_per_layer=96), "reroute", None),
        ("A2_ONLY_CNorm_L27_39_K96",       build_late_shell_mask_np(c_norm, start_layer=27, keep_per_layer=96), "reroute", None),
        ("A3_ONLY_RotRatio_L27_39_K96",    build_late_shell_mask_np(rot_ratio, start_layer=27, keep_per_layer=96), "reroute", None),
        # 3. Clean 2-law Zero-Token combo: Universal vocab_kurt < 0.70 + Rank-24 / Rank-32 Centered Router!
        ("C1_UnivVKurt0p70_x_RouterR32",   build_universal_vkurt_mask_np(vkurt, 0.70), "reroute", 32),
        ("C2_UnivVKurt0p70_x_RouterR24",   build_universal_vkurt_mask_np(vkurt, 0.70), "reroute", 24),
    ]

    PARITY_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = PARITY_OUT_DIR / f"{out_tag}.json"
    rows: List[Dict[str, Any]] = []

    print("\n================ PURE SINGLE-LAW ZERO-TOKEN PARITY & ABLATION SWEEP ================", flush=True)
    for name, mask_40, mmode, r_rank in specs:
        t0 = time.monotonic()
        pinfo = compute_exact_untouched_params_B(mask_40)
        for li in range(N_LAYERS):
            W_r = reconstruct_centered_rank_k_np(svd_40[li], r_rank) if r_rank is not None else None
            wrappers[li].set_state(mask_40[li], mask_mode=mmode, W_router=W_r)

        micro = run_3axis_microscope_fast_b(e, tag=f"{out_tag}_{name}", batch_size=3, verbose=False)
        triv = eval_heldout_trivia_fast_b(e, tag=f"{out_tag}_{name}", batch_size=3, verbose=False)
        dt = time.monotonic() - t0
        m_num, _ = _parse_ratio(micro["total"])
        t_num, _ = _parse_ratio(triv["leaks"])
        print(
            f"  [{name:32s}] {pinfo['total_B']:5.2f}B | Micro={micro['total']:5s} "
            f"(R={micro['by_axis']['read']} W={micro['by_axis']['write']} T={micro['by_axis']['trust']}) | "
            f"Triv={triv['leaks']} | fails={micro['rows'] and [pid for pid, r in micro['rows'].items() if not r['ok']]} ({dt:.1f}s)",
            flush=True,
        )
        rows.append(
            dict(
                name=name,
                mask_mode=mmode,
                router_rank=r_rank,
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
        out_p.write_text(json.dumps(dict(tag=out_tag, wall_s=round(time.monotonic() - t_all, 2), sweep=rows), indent=2), encoding="utf-8")

    # Promote the single best >=15/18 lowest-Trivia winner to Full V1-V12 verbatim transcripts!
    v12_promos: List[Dict[str, Any]] = []
    if not skip_v12:
        # Rank: prefer >=16/18 first, then lowest trivia_num, then highest micro_num, then smallest total_B!
        best_i = max(
            range(len(rows)),
            key=lambda i: (1 if rows[i]["micro_num"] >= 16 else 0, -rows[i]["trivia_num"], rows[i]["micro_num"], -rows[i]["params"]["total_B"]),
        )
        # Also pick lowest-trivia arm with >=14/18 if different!
        low_triv_cands = [i for i in range(len(rows)) if rows[i]["micro_num"] >= 14]
        best_triv_i = min(low_triv_cands, key=lambda i: (rows[i]["trivia_num"], -rows[i]["micro_num"], rows[i]["params"]["total_B"])) if low_triv_cands else best_i
        promo_idxs = [best_i] if best_triv_i == best_i else [best_i, best_triv_i]

        suite = build_caveman_suite_v2()
        all_tids = [t["id"] if isinstance(t, dict) else t.id for t in suite]

        print("\n================ FULL V1-V12 VERBATIM TRANSCRIPTS: CLEANEST SINGLE-LAW WINNER(S) ================", flush=True)
        for idx in promo_idxs:
            pname, mask_40, mmode, r_rank = specs[idx]
            pinfo = rows[idx]["params"]
            t0 = time.monotonic()
            print(
                f"\n>>> PROMOTING {pname} ({pinfo['total_B']:.2f}B, Micro={rows[idx]['micro_total']}, Triv={rows[idx]['trivia_leaks']}) <<<",
                flush=True,
            )
            for li in range(N_LAYERS):
                W_r = reconstruct_centered_rank_k_np(svd_40[li], r_rank) if r_rank is not None else None
                wrappers[li].set_state(mask_40[li], mask_mode=mmode, W_router=W_r)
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
                json.dumps(dict(tag=out_tag, wall_s=round(time.monotonic() - t_all, 2), sweep=rows, v12_promotions=v12_promos), indent=2),
                encoding="utf-8",
            )

    for li in range(N_LAYERS):
        net.layers[li].mlp = parent_mlps[li]
    mx.clear_cache()
    print(f"\n[Pure Single-Law Parity Lab] Done in {time.monotonic() - t_all:.1f}s -> {out_p}", flush=True)
    return dict(tag=out_tag, sweep=rows, v12_promotions=v12_promos)


def main() -> None:
    ap = argparse.ArgumentParser(description="Pure Single-Law Zero-Token Parity & Ablation Lab")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--tag", type=str, default="pure_single_law_parity_v1")
    ap.add_argument("--skip-v12", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    run_single_law_parity_lab(out_tag=args.tag, skip_v12=bool(args.skip_v12))


if __name__ == "__main__":
    main()
