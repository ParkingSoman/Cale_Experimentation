#!/usr/bin/env python3
"""Targeted L14-26 On-Policy Student-Stream Re-Anchoring Lab (`reanchor_mid_6b_lab.py`).

Tests one clean, single-variable fix on top of our locked 6-bit `R2_FullH_a05` checkpoint
(`core_6b_recovery_r2_fullh_a05`, zero channels moved from any layer):
  - Keeps `L00-13` and `L27-39` 100% frozen from `R2_FullH_a05` (exact 6-bit weights).
  - Propagates real student hidden states `h_S` through `L00-13` on zero-overlap calibration traces.
  - Closed-form tight-ridge re-anchoring (`reanchor_core_onpolicy_fast`, mode="causal_onpolicy")
    strictly on `L14-26` (zero SGD, zero KL, exact 6-bit in-place packing, exact same 1,310,720 channels).
  - Evaluates full `B=44` Super-Arena at pure greedy `T=0.0, rep_penalty=1.0` with verbatim transcripts.

Usage:
  HYPERLAB_CPU_ONLY=1 python3 labs/decomposition/hyperlab/reanchor_mid_6b_lab.py --self-test
  bash labs/decomposition/hyperlab/studio_ctl.sh run labs/decomposition/hyperlab/reanchor_mid_6b_lab.py
"""
from __future__ import annotations

import argparse
import json
import shutil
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

from . import CKPT_ROOT, DECOMP_DIR, HYPERLAB_OUT, N_LAYERS, VAULT_ROOT
from ._mlx_compat import HAS_MLX, mx
from .hardware_profile import apply_metal_profile, maybe_clear_cache

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

OUT_DIR = HYPERLAB_OUT / "reanchor_mid_6b"
DEFAULT_CKPT = "core_6b_recovery_r2_fullh_a05"


def parse_layer_band(band: str) -> List[int]:
    """Parse `'14-26'` or `'14,15,21'` into a sorted unique list of layer indices in `[0, N_LAYERS)`."""
    out: List[int] = []
    for part in str(band).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            assert 0 <= lo <= hi < N_LAYERS, f"Invalid band {part!r}"
            out.extend(range(lo, hi + 1))
        else:
            li = int(part)
            assert 0 <= li < N_LAYERS, f"Invalid layer {li}"
            out.append(li)
    res = sorted(set(out))
    assert len(res) > 0, "Empty layer band"
    return res


def count_packed_moe_nnz_mlx(student_mlps: Sequence[Any]) -> Tuple[int, int]:
    """Count `(total_keep_ch, total_dense_slots)` across all 40 packed student MLPs."""
    tot_ch = 0
    tot_slots = 0
    for blk in student_mlps:
        sw = getattr(blk, "switch_mlp", None)
        if sw is None and hasattr(blk, "inner"):
            sw = getattr(blk.inner, "switch_mlp", None)
        if sw is None:
            continue
        for bk in sw.buckets:
            act = np.asarray(bk["active"], dtype=bool)
            tot_ch += int(act[:-1].sum())
            tot_slots += int(bk["e_live"]) * int(bk["w_pad"])
    return tot_ch, tot_slots


def run_reanchor_mid_mlx(
    *,
    ckpt_name: str = DEFAULT_CKPT,
    band: str = "14-26",
    causal_traces: int = 32,
    causal_max_seq_len: int = 384,
    ridge_alpha: float = 1.0,
    mult_grid: Sequence[float] = (5.0, 15.0, 40.0, 100.0),
    ctrl_mult: float = 1.0,
    pivot_mult: float = 1.0,
    save_ckpt: bool = False,
) -> Dict[str, Any]:
    """Load 6-bit `R2_FullH_a05`, re-anchor `L14-26` on live student stream `x_S`, and run `B=44` Super-Arena."""
    assert HAS_MLX
    from .fast_obs import load_sharded_packed_moe_fast, reanchor_core_onpolicy_fast, unwrap_hyper_mlp
    from .hyper_arena import run_unified_eval_super_arena
    from .hyper_daemon import load_hyper_engine
    from .hyper_moe import MTPCompatMLP
    from .merge_6b_vector_lab import _compact_arena_report
    from .transition_pivot_6b_lab import save_student_core_ckpt

    t_all = time.monotonic()
    apply_metal_profile(verbose=True)
    target_layers = parse_layer_band(band)
    run_tag = f"{ckpt_name}_L{target_layers[0]:02d}_{target_layers[-1]:02d}_t{causal_traces}_a{ridge_alpha:g}"
    if ctrl_mult > 1.0 or pivot_mult > 1.0:
        run_tag += f"_c{ctrl_mult:g}_p{pivot_mult:g}"

    e, parent_mlps, _parent_layers = load_hyper_engine(enable_mtp=True)
    ckpt_dir = CKPT_ROOT / ckpt_name
    assert ckpt_dir.exists(), f"Missing baseline checkpoint: {ckpt_dir}"

    print(f"\n================ [REANCHOR MID: {run_tag}] base={ckpt_name} layers={target_layers} ================", flush=True)
    ck_info = load_sharded_packed_moe_fast(
        e.model,
        ckpt_dir,
        parent_mlps=parent_mlps,
        free_parent_switch=False,
        verbose=True,
    )
    net = e.model.model
    raw_mlps = [unwrap_hyper_mlp(net.layers[l].mlp) for l in range(N_LAYERS)]
    tot_ch, tot_slots = count_packed_moe_nnz_mlx(raw_mlps)
    print(f"  [Loaded {ckpt_name}] keep_ch={tot_ch:,} | padded_slots={tot_slots:,} | load={ck_info.get('load_s', 0):.2f}s", flush=True)

    vault_dir = VAULT_ROOT / "vault_69babafcc456"
    pivot_ids: List[int] = []
    if pivot_mult > 1.0:
        tok = e.tokenizer
        for w in ("Wait", " wait", "Actually", " actually", "Instead", " instead", "However", "No", "Hmm"):
            ids = tok.encode(w, add_special_tokens=False)
            if len(ids) == 1:
                pivot_ids.append(int(ids[0]))

    t_rean = time.monotonic()
    rean = reanchor_core_onpolicy_fast(
        e,
        vault_dir,
        parent_mlps=parent_mlps,
        mode="causal_onpolicy",
        layers_range=target_layers,
        ridge_alpha=float(ridge_alpha),
        mult_grid=tuple(float(x) for x in mult_grid),
        scale_mode="global_norm",
        causal_max_traces=int(causal_traces),
        causal_max_seq_len=int(causal_max_seq_len),
        ctrl_weight_mult=float(ctrl_mult),
        pivot_weight_mult=float(pivot_mult),
        pivot_token_ids=pivot_ids,
        verbose=True,
    )
    rean_s = round(time.monotonic() - t_rean, 1)

    assert len(rean["layers"]) == len(target_layers), (
        f"Expected {len(target_layers)} re-anchored layers, got {len(rean['layers'])}!"
    )
    print("\n=== PER-LAYER LIVE STUDENT-STREAM ERROR (BEFORE -> AFTER) ===", flush=True)
    for lr in rean["layers"]:
        print(
            f"  L{lr['layer']:02d}: rel {lr['rel_before']:.4f} -> {lr['rel_after']:.4f} "
            f"| norm {lr['norm_before']:.4f} -> {lr['norm_after']:.4f} (m={lr['best_mult']})",
            flush=True,
        )

    # Ensure MTPCompatMLP wrapper for fast lossless MTP Super-Arena evaluation
    for l in range(N_LAYERS):
        if not isinstance(net.layers[l].mlp, MTPCompatMLP):
            net.layers[l].mlp = MTPCompatMLP(net.layers[l].mlp)
    maybe_clear_cache(force=True)

    t_eval = time.monotonic()
    u_res = run_unified_eval_super_arena(
        e,
        tag=f"reanchor_{run_tag}",
        model_label=f"Reanchor_{run_tag}",
        enable_mtp_tail=True,
        verbose=True,
    )
    eval_s = round(time.monotonic() - t_eval, 1)

    ev = u_res["ev"]
    v12_raw = u_res["v12_raw"]
    x6_raw = u_res["x6_raw"]
    v12_c = _compact_arena_report(v12_raw)
    x6_c = _compact_arena_report(x6_raw)
    v12_rows = v12_raw.get("rows", [])
    x6_rows = x6_raw.get("rows", [])

    def _count_loops(rows: List[Dict[str, Any]]) -> Tuple[int, int, List[str]]:
        n_fail, n_loop = 0, 0
        tags = []
        for r in rows:
            if not r.get("passed", False):
                n_fail += 1
                tr = r.get("trace", [])
                st = tr[-1]["stop"] if tr else "?"
                if "loop" in st or "cap" in st:
                    n_loop += 1
                tags.append(f"{r['id'].split('_')[0]}({len(tr)}T,{st})")
        return n_fail, n_loop, tags

    vf, vl, vtags = _count_loops(v12_rows)
    xf, xl, xtags = _count_loops(x6_rows)

    base_budget = dict(ck_info.get("budget") or {})
    # Re-anchoring updates `down_proj` densely on target_layers (adds ~0.35 * 32768 * 2048 * len(target_layers) nnz, 0 extra RAM/disk!)
    added_dn_nnz_B = (0.35 * 32768 * 2048 * len(target_layers)) / 1e9
    est_nnz_B = round(float(base_budget.get("total_B", 5.8974)) + added_dn_nnz_B, 4)

    bmeta = dict(
        base_ckpt=ckpt_name,
        run_tag=run_tag,
        target_layers=target_layers,
        total_keep_ch=tot_ch,
        est_nnz_B=est_nnz_B,
        bits_routed=int(base_budget.get("bits_routed", 6)),
        rean_s=rean_s,
        mean_live_rel_before=rean["mean_rel_before"],
        mean_live_rel_after=rean["mean_rel_after"],
        mean_live_norm_before=rean["mean_norm_ratio_before"],
        mean_live_norm_after=rean["mean_norm_ratio_after"],
    )

    ckpt_p = ""
    if save_ckpt and (shutil.disk_usage(CKPT_ROOT).free / (1024**3)) >= 15.0:
        ckpt_p = str(save_student_core_ckpt(f"core_6b_reanchor_{run_tag}", raw_mlps, bmeta, dict(reanchor=rean)))

    tc = ev["trivia"]["counts"]
    total_s = round(time.monotonic() - t_all, 1)
    print(
        f"\n  >>> [REANCHOR {run_tag}] ch={tot_ch:,} (est_nnz={est_nnz_B:.3f}B, 0 extra RAM) "
        f"| live_rel={rean['mean_rel_before']:.4f}->{rean['mean_rel_after']:.4f} "
        f"| Micro={ev['micro_total']} {ev['micro_by_axis']} | CB={ev['code_break']['score']} "
        f"| Leaks={tc['LEAK']}/6 (Abst={tc['CLEAN_ABSTENTION']}/6) "
        f"| V12={v12_c['summary']['score_str']} (loops={vl}/{vf}) {vtags} "
        f"| X6={x6_c['summary']['score_str']} (loops={xl}/{xf}, rec={x6_c['summary']['total_recovered']}/{x6_c['summary']['total_errors']}) {xtags} "
        f"| total={total_s}s",
        flush=True,
    )

    rec = dict(
        name=f"Reanchor_{run_tag}",
        run_tag=run_tag,
        ckpt=ckpt_p,
        build_meta=bmeta,
        reanchor=rean,
        eval_s=eval_s,
        total_s=total_s,
        **ev,
        v12=v12_c,
        x6=x6_c,
        v12_rows=v12_rows,
        x6_rows=x6_rows,
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / f"{run_tag}_results.json"
    out_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(f"  [SAVED] -> {out_p}", flush=True)
    return rec


def run_self_test() -> None:
    from .fast_obs import reanchor_down_norm_preserving_fast

    # 1. Layer band parser
    assert parse_layer_band("14-26") == list(range(14, 27))
    assert parse_layer_band("14-17,21") == [14, 15, 16, 17, 21]

    # 2. Closed-form student-stream ridge solver strictly improves drifted input error on CPU
    rng = np.random.default_rng(11)
    N, D, M = 128, 16, 12
    # Single expert, 12 channels, student activations slightly drifted from teacher
    tok_l = [np.arange(N, dtype=np.int32)]
    act_s = rng.standard_normal((N, M)).astype(np.float32)
    W_true = rng.standard_normal((M, D)).astype(np.float32) * 0.25
    W_d0 = W_true + rng.standard_normal((M, D)).astype(np.float32) * 0.15
    Y_t = act_s @ W_true
    offsets = np.array([0, M], dtype=np.int32)

    res = reanchor_down_norm_preserving_fast(
        tok_l, [act_s], Y_t, W_d0, offsets,
        ridge_alpha=1.0, mult_grid=(0.5, 2.5, 10.0), scale_mode="global_norm", use_gpu=False,
    )
    assert res.rel_err_after < res.rel_err_before, f"Expected error drop: {res.rel_err_before} -> {res.rel_err_after}"
    assert abs(res.norm_ratio_after - 1.0) < 1e-3, f"Expected unit norm ratio, got {res.norm_ratio_after}"

    print(
        f"[reanchor_mid_6b_lab --self-test] ALL PASSED! "
        f"(rel {res.rel_err_before:.4f} -> {res.rel_err_after:.4f}, norm={res.norm_ratio_after:.4f})",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Targeted L14-26 On-Policy Student-Stream Re-Anchoring Lab")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--band", default="14-26")
    ap.add_argument("--causal-traces", type=int, default=32)
    ap.add_argument("--max-seq-len", type=int, default=384)
    ap.add_argument("--ridge-alpha", type=float, default=1.0)
    ap.add_argument("--ctrl-mult", type=float, default=1.0)
    ap.add_argument("--pivot-mult", type=float, default=1.0)
    ap.add_argument("--save-ckpt", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    run_reanchor_mid_mlx(
        ckpt_name=args.ckpt,
        band=args.band,
        causal_traces=args.causal_traces,
        causal_max_seq_len=args.max_seq_len,
        ridge_alpha=args.ridge_alpha,
        ctrl_mult=args.ctrl_mult,
        pivot_mult=args.pivot_mult,
        save_ckpt=bool(args.save_ckpt),
    )


if __name__ == "__main__":
    main()
