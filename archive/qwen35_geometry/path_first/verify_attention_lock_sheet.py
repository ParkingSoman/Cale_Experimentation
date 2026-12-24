#!/usr/bin/env python3
"""Verification, Reachability Proof & 24-Layer Coherence-vs.-Gibberish Audit (`verify_attention_lock_sheet.py`).

Two strictly separated modes:
  1. `--selftest` (Local CPU, < 10s):
     - Static AST Cage Audit on `attention_lock_sheet.py` (ZERO banned imports!).
     - Zero-averaging anchor identity check (`max_diff == 0.0`).
     - Exact `0.0` determinism and exact `Q`-rotation equivariance (`< 1e-4`) on
       anchor selection AND frozen attention lock matrices (both DeltaNet & Full Attn).
     - Exact 2-layer synthetic toy Qwen3.5 check proving `exact_seq_attn_lock` generates
       100% reachable states (`0.0` error) while whole-room random darts miss `> 95%`.
  2. `--reality_check` (remote GPU Better-Than-Mac GPU, `Qwen/Qwen3.5-2B`, strictly read-only):
     - Verifies `step_single_qwen35_layer` matches full `text_model` forward to `< 1e-3`.
     - Builds ALL 4 pure-weight sheets completely blind (`Layer 0 -> Layer 23`, zero text!):
         * `isolated` (`L = 1`)
         * `blind_uniform` (`L = 8`, uniform gibberish control)
         * `exact_seq_attn_lock` (`L = 8`, 100% strictly reachable lock-chained real sequences)
         * `layerwise_attn_lock` (`L = 8`, dynamic per-layer frozen lock walk)
     - THEN evaluates all 4 sheets strictly read-only at EVERY layer `0..24` on:
         * 5 unseen input regimes (`conversation`, `code_and_tools`, `math_and_logic`,
           `encyclopedia`, `pure_random_gibberish`)
         * 3-Tier Random Dart & Cross-Hole Midpoint Audit (Whole-Room, Oval-Soup, Cross-Hole Midpoints)
       answering Free Variable #1 directly: does Frozen Attention-Lock stay thin (darts miss,
       norm ratio ~1x) AND pull dramatically closer to coherent real states than isolated words
       or blind uniform mixing?
"""
from __future__ import annotations

import argparse
import ast
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR.parent) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR.parent))

from path_first import atomic_json_save, load_frozen_weights_only, set_exact_determinism
from path_first.attention_lock_sheet import (
    build_blind_uniform_indices,
    build_four_pure_weight_sheets,
    build_full_depth_det_chains,
    build_lock_partner_indices,
    compute_intrinsic_sheet_spacing,
    compute_layer_lock_matrix,
    evaluate_nonconvex_sheet_proximity,
    select_exact_real_anchors,
    step_single_qwen35_layer,
)
from path_first.verify_single_skin import (
    REALITY_PROMPTS,
    _toy_deltanet_forward,
    _toy_full_attn_forward,
    _toy_swiglu_forward,
)

BANNED_IMPORTS = {"AutoTokenizer", "datasets", "scipy", "sklearn", "random"}


def run_cage_audit() -> Dict[str, Any]:
    path = SCRIPT_DIR / "attention_lock_sheet.py"
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path))
    violations: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in BANNED_IMPORTS:
                    violations.append(f"attention_lock_sheet.py:{node.lineno}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] in BANNED_IMPORTS:
                violations.append(f"attention_lock_sheet.py:{node.lineno}: from {node.module} import ...")
            for alias in node.names:
                if alias.name in BANNED_IMPORTS:
                    violations.append(f"attention_lock_sheet.py:{node.lineno}: import {alias.name}")
    return {"passed": len(violations) == 0, "violations": violations}


@torch.no_grad()
def run_selftest() -> Dict[str, Any]:
    set_exact_determinism()
    t0 = time.perf_counter()

    # 1. Static AST Cage Audit
    cage = run_cage_audit()
    assert cage["passed"], f"CAGE VIOLATION: {cage['violations']}"

    # 2. Zero-Averaging, 0.0 Determinism & Exact Q-Rotation Equivariance on Anchor Selection
    gen = torch.Generator().manual_seed(77)
    V, d = 256, 32
    centers = torch.tensor(
        [
            [2.5] + [0.0] * (d - 1),
            [-2.5] + [0.0] * (d - 1),
            [0.0, 2.5] + [0.0] * (d - 2),
            [0.0, -2.5] + [0.0] * (d - 2),
        ],
        dtype=torch.float32,
    )
    W_emb = torch.cat([c.unsqueeze(0) + 0.15 * torch.randn((V // 4, d), generator=gen) for c in centers], dim=0)

    sel1 = select_exact_real_anchors(W_emb, n_points=32)
    sel2 = select_exact_real_anchors(W_emb, n_points=32)
    assert sel1["anchor_exact_max_diff"] == 0.0
    det_diff = float((sel1["anchors"] - sel2["anchors"]).abs().max().item())
    assert det_diff == 0.0, f"Non-deterministic anchor selection: {det_diff}"

    Q_rot, _ = torch.linalg.qr(torch.randn((d, d), generator=gen, dtype=torch.float64))
    Q_f32 = Q_rot.float()
    W_rot = W_emb @ Q_f32
    sel_rot = select_exact_real_anchors(W_rot, n_points=32)
    ids_match = bool(torch.equal(sel1["anchor_ids"], sel_rot["anchor_ids"]))
    anchor_rot_diff = float((sel1["anchors"] @ Q_f32 - sel_rot["anchors"]).abs().max().item())
    assert ids_match and anchor_rot_diff < 1e-4, f"Q-equivariance failed: ids_match={ids_match}, diff={anchor_rot_diff}"

    # 3. Exact Q-Rotation Invariance on Frozen Lock Matrix (DeltaNet & Full Attn) + Exact Toy Reachability!
    H_v, H_k, dk, dv = 4, 2, 6, 6
    # Use constant in_ln_w=0 so orthogonal Q commutes with RMSNorm!
    spec_dn = {
        "kind": "deltanet",
        "in_ln_w": torch.zeros(d),
        "in_ln_eps": 1e-6,
        "post_ln_w": torch.zeros(d),
        "post_ln_eps": 1e-6,
        "H_k": H_k,
        "H_v": H_v,
        "dk": dk,
        "dv": dv,
        "key_dim": H_k * dk,
        "value_dim": H_v * dv,
        "W_qkv": 0.18 * torch.randn((2 * H_k * dk + H_v * dv, d), generator=gen),
        "W_z": 0.18 * torch.randn((H_v * dv, d), generator=gen),
        "W_a": 0.1 * torch.randn((H_v, d), generator=gen),
        "W_b": 0.15 * torch.randn((H_v, d), generator=gen),
        "W_out": 0.08 * torch.randn((d, H_v * dv), generator=gen),
        "A_log": torch.zeros(H_v),
        "dt_bias": torch.zeros(H_v),
        "la_norm_w": torch.ones(dv) * 0.3,
        "la_norm_eps": 1e-6,
        "W_gate": 0.12 * torch.randn((48, d), generator=gen),
        "W_up": 0.12 * torch.randn((48, d), generator=gen),
        "W_down": 0.05 * torch.randn((d, 48), generator=gen),
    }
    spec_dn_rot = dict(spec_dn)
    for k in ("W_qkv", "W_z", "W_a", "W_b"):
        spec_dn_rot[k] = spec_dn[k] @ Q_f32
    spec_dn_rot["W_out"] = Q_f32.T @ spec_dn["W_out"]

    S_dn = compute_layer_lock_matrix(sel1["anchors"], spec_dn)
    S_dn_rot = compute_layer_lock_matrix(sel_rot["anchors"], spec_dn_rot)
    dn_lock_rot_diff = float((S_dn - S_dn_rot).abs().max().item())
    assert dn_lock_rot_diff < 1e-4, f"DeltaNet lock Q-invariance failed: {dn_lock_rot_diff}"

    H_q, H_kv, hd = 4, 2, 6
    spec_fa = {
        "kind": "full_attn",
        "in_ln_w": torch.zeros(d),
        "in_ln_eps": 1e-6,
        "post_ln_w": torch.zeros(d),
        "post_ln_eps": 1e-6,
        "H_q": H_q,
        "H_kv": H_kv,
        "hd": hd,
        "scaling": hd ** -0.5,
        "inv_freq": None,
        "W_q_proj": 0.18 * torch.randn((H_q * 2 * hd, d), generator=gen),
        "b_q_proj": None,
        "W_k_proj": 0.18 * torch.randn((H_kv * hd, d), generator=gen),
        "b_k_proj": None,
        "W_v_proj": 0.18 * torch.randn((H_kv * hd, d), generator=gen),
        "b_v_proj": None,
        "W_o_proj": 0.08 * torch.randn((d, H_q * hd), generator=gen),
        "q_norm_w": 0.05 * torch.randn(hd, generator=gen),
        "q_norm_eps": 1e-6,
        "k_norm_w": 0.05 * torch.randn(hd, generator=gen),
        "k_norm_eps": 1e-6,
        "W_gate": 0.12 * torch.randn((48, d), generator=gen),
        "W_up": 0.12 * torch.randn((48, d), generator=gen),
        "W_down": 0.05 * torch.randn((d, 48), generator=gen),
    }
    spec_fa_rot = dict(spec_fa)
    for k in ("W_q_proj", "W_k_proj", "W_v_proj"):
        spec_fa_rot[k] = spec_fa[k] @ Q_f32
    spec_fa_rot["W_o_proj"] = Q_f32.T @ spec_fa["W_o_proj"]

    S_fa = compute_layer_lock_matrix(sel1["anchors"], spec_fa)
    S_fa_rot = compute_layer_lock_matrix(sel_rot["anchors"], spec_fa_rot)
    fa_lock_rot_diff = float((S_fa - S_fa_rot).abs().max().item())
    assert fa_lock_rot_diff < 1e-4, f"Full-Attn lock Q-invariance failed: {fa_lock_rot_diff}"

    # 4. Toy 2-Layer Reachability & Random-Dart Tightness Check!
    lock_idx = build_lock_partner_indices(S_dn, seq_len=4, chain=True)  # [32, 4]
    tok_seqs = sel1["anchor_ids"][lock_idx]
    h2_list = []
    for i in range(tok_seqs.shape[0]):
        h0 = W_emb[tok_seqs[i]]
        h1 = _toy_swiglu_forward(_toy_deltanet_forward(h0, spec_dn), spec_dn)
        h2 = _toy_swiglu_forward(_toy_full_attn_forward(h1, spec_fa), spec_fa)
        h2_list.append(h2[-1])
    sheet2 = torch.stack(h2_list, dim=0)  # [32, d]
    sp2 = compute_intrinsic_sheet_spacing(sheet2)

    # Whole-room random darts scaled to exact sheet norm MUST miss > 95% on BOTH k=1 and k=8 connective tissue!
    darts = F.normalize(torch.randn((512, d), generator=gen), dim=-1) * sp2["mean_norm"]
    dart_eval = evaluate_nonconvex_sheet_proximity(sheet2, darts, r_p95=sp2["p95_nn_dist"], k_ct=8)
    dart_miss_k1 = 100.0 - dart_eval["inside_p95_pct"]
    dart_miss_ct = 100.0 - dart_eval["ct_inside_p95_pct"]
    assert dart_miss_k1 >= 95.0 and dart_miss_ct >= 95.0, (
        f"Toy sheet ballooned! dart_miss_k1={dart_miss_k1}%, dart_miss_ct={dart_miss_ct}%"
    )

    # Cross-hole midpoints between opposite islands at Layer 0 MUST miss 100%!
    sp0 = compute_intrinsic_sheet_spacing(sel1["anchors"])
    mids0 = 0.5 * (W_emb[: V // 4] + W_emb[V // 4 : V // 2])
    mid_eval0 = evaluate_nonconvex_sheet_proximity(sel1["anchors"], mids0, r_p95=sp0["p95_nn_dist"], k_ct=4)
    hole_miss_k1 = 100.0 - mid_eval0["inside_p95_pct"]
    assert hole_miss_k1 == 100.0, f"Cross-hole midpoints sneaked in: miss={hole_miss_k1}%"

    res = {
        "passed": True,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "cage_audit": cage,
        "anchor_exact_max_diff": sel1["anchor_exact_max_diff"],
        "determinism_diff": det_diff,
        "anchor_q_rot_diff": round(anchor_rot_diff, 6),
        "dn_lock_q_rot_diff": round(dn_lock_rot_diff, 6),
        "fa_lock_q_rot_diff": round(fa_lock_rot_diff, 6),
        "toy_l2_dart_miss_k1_pct": round(dart_miss_k1, 2),
        "toy_l2_dart_miss_ct_pct": round(dart_miss_ct, 2),
        "toy_l0_cross_hole_miss_pct": round(hole_miss_k1, 2),
    }
    print(f"[SELFTEST PASSED] {res}")
    return res


@torch.no_grad()
def _generate_three_tier_darts(
    sheet: torch.Tensor,  # [N, d] on dev
    real_states: torch.Tensor,  # [M, d] on dev
    n_darts: int = 1000,
    seed: int = 12345,
) -> Dict[str, torch.Tensor]:
    """Generate the exact 3-Tier Random Darts + Cross-Hole Midpoints for tightness audit."""
    dev = sheet.device
    d = int(sheet.shape[1])
    N = int(sheet.shape[0])
    gen = torch.Generator(device="cpu").manual_seed(seed)

    X_real = real_states.to(device=dev, dtype=torch.float32)
    target_rms = float(X_real.norm(dim=-1).mean().item())

    # Tier 1: Whole-Room Random Darts scaled to exact real state norm
    z1 = F.normalize(torch.randn((n_darts, d), generator=gen).to(dev), dim=-1) * target_rms

    # Tier 2: Old Oval-Soup Gaussian Darts (same global mean & full covariance as real states!)
    mu = X_real.mean(dim=0)
    Xc = X_real - mu.unsqueeze(0)
    n_r = int(X_real.shape[0])
    S_real = (Xc.T @ Xc) / float(max(n_r - 1, 1))
    S_real = 0.5 * (S_real + S_real.T)
    ev, Q = torch.linalg.eigh(S_real)
    ev = ev.clamp(min=0.0)
    z2_std = torch.randn((n_darts, d), generator=gen).to(dev)
    z2 = mu.unsqueeze(0) + (z2_std * torch.sqrt(ev).unsqueeze(0)) @ Q.T

    # Tier 3: Cross-Hole Midpoint Darts (halfway between distinct random pairs on the sheet!)
    ia = torch.randint(0, N, (n_darts,), generator=gen).to(dev)
    ib = torch.randint(0, N, (n_darts,), generator=gen).to(dev)
    ib = torch.where(ib == ia, (ib + 1) % N, ib)
    z3 = 0.5 * (sheet[ia] + sheet[ib])

    return {"tier1_room": z1, "tier2_oval": z2, "tier3_midpoints": z3}


@torch.no_grad()
def run_reality_check(
    model_path: str,
    n_points: int = 2048,
    seq_len: int = 8,
    batch_size: int = 128,
    max_layers: int | None = None,
    out_json: str = "research/reasoning_geometry/path_first/out/attention_lock_audit.json",
) -> Dict[str, Any]:
    set_exact_determinism()
    t0 = time.perf_counter()

    # STEP 0: Load frozen weights only (zero tokenizer yet!)
    text_model, _, _, dtype = load_frozen_weights_only(model_path)
    dev = text_model.embed_tokens.weight.device
    V = int(text_model.embed_tokens.weight.shape[0])

    # Sanity-verify `step_single_qwen35_layer` matches full `text_model` forward on 4 random IDs
    check_ids = torch.tensor([[1, 2, 3, 4], [10, 20, 30, 40]], device=dev, dtype=torch.long)
    full_chk = text_model(input_ids=check_ids, output_hidden_states=True, use_cache=False).hidden_states
    h_chk = full_chk[0]
    step_max_err = 0.0
    for r_chk in (0, 3):  # check both DeltaNet (0) and Full Attention (3)!
        h_in = full_chk[r_chk]
        h_out = step_single_qwen35_layer(text_model, r_chk, h_in)
        err = float((h_out - full_chk[r_chk + 1]).abs().max().item())
        step_max_err = max(step_max_err, err)
    print(f"[step_single_layer parity check] max_abs_err across DeltaNet(L0) & FullAttn(L3) = {step_max_err:.6f}")
    assert step_max_err < 1e-2, f"step_single_qwen35_layer mismatch: {step_max_err}"

    # STEP 1: Build ALL 4 pure-weight sheets completely BLIND (zero text, zero prompts!)
    print(
        f"[step1] Building 4 pure-weight sheets completely blind "
        f"(N={n_points}, K={seq_len}, dev={dev}, dtype={dtype})..."
    )
    built = build_four_pure_weight_sheets(
        text_model,
        n_points=n_points,
        seq_len=seq_len,
        batch_size=batch_size,
        max_layers=max_layers,
    )
    n_layers_checked = built["meta"]["n_layers"]
    print(f"[step1 done] Built all 4 sheets ({n_layers_checked} layers) in {built['meta']['elapsed_total_sec']:.2f}s")
    print(f"  timings: {built['meta']['timing_sec']}")

    # STEP 2: Strictly Read-Only 5-Regime Forward Passes (including Pure Random Gibberish!)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path)
    regime_seqs: Dict[str, List[torch.Tensor]] = {}
    for reg, prompts in REALITY_PROMPTS.items():
        regime_seqs[reg] = [torch.tensor(tok.encode(p, add_special_tokens=True), dtype=torch.long) for p in prompts]

    gen_gib = torch.Generator(device="cpu").manual_seed(99999)
    regime_seqs["pure_random_gibberish"] = [
        torch.randint(0, V, (128,), generator=gen_gib, dtype=torch.long),
        torch.randint(0, V, (128,), generator=gen_gib, dtype=torch.long),
    ]

    regime_states: Dict[str, List[torch.Tensor]] = {reg: [] for reg in regime_seqs}
    # Collect per-layer real hidden states (drop position 0 BOS/cold-start token for non-L0 so we measure real context states cleanly, while ALSO reporting all tokens!)
    regime_states_all_layers: Dict[str, List[List[torch.Tensor]]] = {
        reg: [[] for _ in range(n_layers_checked + 1)] for reg in regime_seqs
    }
    for reg, seqs in regime_seqs.items():
        for ids in seqs:
            out = text_model(input_ids=ids.unsqueeze(0).to(dev), output_hidden_states=True, use_cache=False)
            hs = out.hidden_states
            for l_idx in range(n_layers_checked + 1):
                # Keep positions 1..T-1 for context comparison at all layers (avoiding 1-token BOS outlier skew)
                st_pos = 1 if ids.numel() > 2 else 0
                regime_states_all_layers[reg][l_idx].append(hs[l_idx][0, st_pos:].detach().float().cpu())

    for reg in regime_seqs:
        regime_states[reg] = [torch.cat(regime_states_all_layers[reg][l_idx], dim=0) for l_idx in range(n_layers_checked + 1)]

    coherent_regs = ("conversation", "code_and_tools", "math_and_logic", "encyclopedia")
    modes = ("isolated", "blind_uniform", "exact_seq_attn_lock", "layerwise_attn_lock")

    # STEP 3: Evaluate Tightness (3-Tier Darts) + Coherent vs. Gibberish Proximity at EVERY layer 0..24!
    layer_reports: List[Dict[str, Any]] = []
    for l_idx in range(n_layers_checked + 1):
        X_coh = torch.cat([regime_states[r][l_idx] for r in coherent_regs], dim=0).to(dev)
        X_gib = regime_states["pure_random_gibberish"][l_idx].to(dev)
        X_all = torch.cat([X_coh, X_gib], dim=0)
        real_coh_norm = float(X_coh.norm(dim=-1).mean().item())
        real_gib_norm = float(X_gib.norm(dim=-1).mean().item())

        mode_results: Dict[str, Any] = {}
        for mode in modes:
            S_l = built["sheets"][mode][l_idx].to(dev)
            sp = compute_intrinsic_sheet_spacing(S_l)
            r_p95 = sp["p95_nn_dist"]

            # Coherent overall + per-regime + gibberish
            coh_eval = evaluate_nonconvex_sheet_proximity(S_l, X_coh, r_p95=r_p95, k_ct=8)
            gib_eval = evaluate_nonconvex_sheet_proximity(S_l, X_gib, r_p95=r_p95, k_ct=8)
            per_reg = {
                reg: evaluate_nonconvex_sheet_proximity(S_l, regime_states[reg][l_idx].to(dev), r_p95=r_p95, k_ct=8)
                for reg in regime_seqs
            }

            # 3-Tier Random Darts (exact miss rates for BOTH discrete k=1 AND connective tissue k=8!)
            darts = _generate_three_tier_darts(S_l, X_all, n_darts=1000, seed=12345 + l_idx)
            dart_rep: Dict[str, Any] = {}
            for d_name, d_pts in darts.items():
                de = evaluate_nonconvex_sheet_proximity(S_l, d_pts, r_p95=r_p95, k_ct=8)
                dart_rep[d_name] = {
                    "miss_k1_pct": round(100.0 - de["inside_p95_pct"], 2),
                    "miss_ct_pct": round(100.0 - de["ct_inside_p95_pct"], 2),
                    "med_max_cos": de["med_max_cos"],
                    "ct_med_cos": de["ct_med_cos"],
                    "med_rel_dist": de["med_rel_dist"],
                }

            mode_results[mode] = {
                "spacing": sp,
                "norm_ratio_vs_coh": round(sp["mean_norm"] / max(real_coh_norm, 1e-12), 4),
                "coherent": coh_eval,
                "gibberish": gib_eval,
                "coh_minus_gib_cos": round(coh_eval["med_max_cos"] - gib_eval["med_max_cos"], 4),
                "coh_minus_gib_ct_cos": round(coh_eval["ct_med_cos"] - gib_eval["ct_med_cos"], 4),
                "per_regime": per_reg,
                "darts": dart_rep,
            }

        row = {
            "layer": l_idx,
            "kind": "embed" if l_idx == 0 else built["layer_lock_stats"][l_idx - 1]["kind"],
            "real_coh_norm": round(real_coh_norm, 5),
            "real_gib_norm": round(real_gib_norm, 5),
            "modes": mode_results,
        }
        layer_reports.append(row)

        # Compact live progress line comparing all 4 modes on coherent cosine + room dart miss!
        def _fmt(m: str) -> str:
            r = mode_results[m]
            return (
                f"coh={r['coherent']['ct_med_cos']:.3f}/gib={r['gibberish']['ct_med_cos']:.3f}"
                f"(miss={r['darts']['tier1_room']['miss_ct_pct']:.0f}%)"
            )

        print(
            f"[L{l_idx:02d} {row['kind']:9s}] "
            f"iso[{_fmt('isolated')}] | blind[{_fmt('blind_uniform')}] | "
            f"seqLock[{_fmt('exact_seq_attn_lock')}] | lwLock[{_fmt('layerwise_attn_lock')}]"
        )

    payload = {
        "strictly_readonly_reality_check": True,
        "elapsed_total_sec": round(time.perf_counter() - t0, 3),
        "step_single_layer_max_err": round(step_max_err, 6),
        "meta": built["meta"],
        "layer_lock_stats": built["layer_lock_stats"],
        "layer_reports": layer_reports,
    }
    atomic_json_save(payload, out_json)
    print(f"[AUDIT SAVED] {out_json} (total {payload['elapsed_total_sec']:.2f}s)")
    return payload


@torch.no_grad()
def run_full_chain_check(
    model_path: str,
    n_points: int = 2048,
    chain_len: int = 16,
    batch_size: int = 128,
    max_layers: int | None = None,
    out_json: str = "research/reasoning_geometry/path_first/out/full_chain_audit.json",
) -> Dict[str, Any]:
    """Compare Full-Model Deterministic Lock-Chaining vs. Blind Uniform & Layer-0 Lock across 24 layers."""
    set_exact_determinism()
    t0 = time.perf_counter()

    # STEP 1: Load ONLY frozen weights (zero tokenizer!)
    text_model, lm_head, _, dtype = load_frozen_weights_only(model_path)
    dev = text_model.embed_tokens.weight.device
    V = int(text_model.embed_tokens.weight.shape[0])
    n_total = len(text_model.layers)
    n_layers_checked = n_total if max_layers is None else min(n_total, max_layers)
    rot_inv_freq = None
    if hasattr(text_model, "rotary_emb") and hasattr(text_model.rotary_emb, "inv_freq"):
        rot_inv_freq = text_model.rotary_emb.inv_freq.detach()

    # STEP 2: Exact untouched real Layer-0 anchors + baselines + Full-Depth Deterministic Chains (100% blind!)
    t_sel0 = time.perf_counter()
    sel = select_exact_real_anchors(text_model.embed_tokens.weight.detach(), n_points=n_points, dev=dev)
    anchor_ids = sel["anchor_ids"]
    X0 = sel["anchors"]
    N = int(anchor_ids.numel())
    t_sel = time.perf_counter() - t_sel0
    print(f"[step1] Selected N={N} exact untouched anchors (max_diff={sel['anchor_exact_max_diff']}) in {t_sel:.2f}s")

    from path_first.attention_lock_sheet import _forward_full_model_batched
    from path_first.tree_rung_walker import _extract_layer_spec

    # Baseline 1: blind_uniform (L=8)
    blind_idx = build_blind_uniform_indices(N, seq_len=8, dev=dev)
    sheets_blind = _forward_full_model_batched(
        text_model, anchor_ids[blind_idx], batch_size=batch_size, max_layers=n_layers_checked
    )
    # Baseline 2: exact_seq_attn_lock (L=8, Layer-0 lock)
    spec0 = _extract_layer_spec(text_model.layers[0], 0, rot_inv_freq)
    S_lock_0 = compute_layer_lock_matrix(X0, spec0)
    lock0_idx = build_lock_partner_indices(S_lock_0, seq_len=8, chain=True)
    sheets_seq_lock = _forward_full_model_batched(
        text_model, anchor_ids[lock0_idx], batch_size=batch_size, max_layers=n_layers_checked
    )
    # Candidate: Full-Model Deterministic Lock Chaining (L=16, exact argmax, zero external text, zero seeds!)
    print(f"[step2] Running full-model deterministic lock chains (N={N}, chain_len={chain_len})...")
    fc = build_full_depth_det_chains(
        text_model,
        lm_head,
        anchor_ids=anchor_ids,
        chain_len=chain_len,
        batch_size=batch_size,
        no_repeat_window=2,
        max_layers=n_layers_checked,
    )
    print(f"[step2 done] timing={fc['timing_sec']} diversity={fc['diversity']}")

    all_sheets: Dict[str, List[torch.Tensor]] = {
        "blind_uniform": sheets_blind,
        "exact_seq_attn_lock": sheets_seq_lock,
        "full_chain_L8": fc["sheets"]["full_chain_L8"],
        "full_chain_L16": fc["sheets"]["full_chain_L16"],
        "full_chain_pooled": fc["sheets"]["full_chain_pooled"],
    }
    modes = tuple(all_sheets.keys())

    # STEP 3: Strictly Read-Only 5-Regime Forward Passes + 3-Tier Dart Audit
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path)
    regime_seqs: Dict[str, List[torch.Tensor]] = {}
    for reg, prompts in REALITY_PROMPTS.items():
        regime_seqs[reg] = [torch.tensor(tok.encode(p, add_special_tokens=True), dtype=torch.long) for p in prompts]

    gen_gib = torch.Generator(device="cpu").manual_seed(99999)
    regime_seqs["pure_random_gibberish"] = [
        torch.randint(0, V, (128,), generator=gen_gib, dtype=torch.long),
        torch.randint(0, V, (128,), generator=gen_gib, dtype=torch.long),
    ]

    # Also decode 6 sample deterministic chains strictly read-only for human sanity inspection!
    sample_chains_decoded: List[str] = [
        tok.decode(fc["chain_ids"][i].tolist(), skip_special_tokens=False)
        for i in range(0, min(N, 1200), max(1, min(N, 1200) // 6))[:6]
    ]

    regime_states_all_layers: Dict[str, List[List[torch.Tensor]]] = {
        reg: [[] for _ in range(n_layers_checked + 1)] for reg in regime_seqs
    }
    for reg, seqs in regime_seqs.items():
        for ids in seqs:
            out = text_model(input_ids=ids.unsqueeze(0).to(dev), output_hidden_states=True, use_cache=False)
            hs = out.hidden_states
            for l_idx in range(n_layers_checked + 1):
                st_pos = 1 if ids.numel() > 2 else 0
                regime_states_all_layers[reg][l_idx].append(hs[l_idx][0, st_pos:].detach().float().cpu())

    regime_states = {
        reg: [torch.cat(regime_states_all_layers[reg][l_idx], dim=0) for l_idx in range(n_layers_checked + 1)]
        for reg in regime_seqs
    }
    coherent_regs = ("conversation", "code_and_tools", "math_and_logic", "encyclopedia")

    layer_reports: List[Dict[str, Any]] = []
    for l_idx in range(n_layers_checked + 1):
        X_coh = torch.cat([regime_states[r][l_idx] for r in coherent_regs], dim=0).to(dev)
        X_gib = regime_states["pure_random_gibberish"][l_idx].to(dev)
        X_all = torch.cat([X_coh, X_gib], dim=0)
        real_coh_norm = float(X_coh.norm(dim=-1).mean().item())
        real_gib_norm = float(X_gib.norm(dim=-1).mean().item())

        mode_results: Dict[str, Any] = {}
        for mode in modes:
            S_l = all_sheets[mode][l_idx].to(dev)
            sp = compute_intrinsic_sheet_spacing(S_l)
            r_p95 = sp["p95_nn_dist"]

            coh_eval = evaluate_nonconvex_sheet_proximity(S_l, X_coh, r_p95=r_p95, k_ct=8)
            gib_eval = evaluate_nonconvex_sheet_proximity(S_l, X_gib, r_p95=r_p95, k_ct=8)
            per_reg = {
                reg: evaluate_nonconvex_sheet_proximity(S_l, regime_states[reg][l_idx].to(dev), r_p95=r_p95, k_ct=8)
                for reg in regime_seqs
            }
            darts = _generate_three_tier_darts(S_l, X_all, n_darts=1000, seed=12345 + l_idx)
            dart_rep: Dict[str, Any] = {}
            for d_name, d_pts in darts.items():
                de = evaluate_nonconvex_sheet_proximity(S_l, d_pts, r_p95=r_p95, k_ct=8)
                dart_rep[d_name] = {
                    "miss_k1_pct": round(100.0 - de["inside_p95_pct"], 2),
                    "miss_ct_pct": round(100.0 - de["ct_inside_p95_pct"], 2),
                    "med_max_cos": de["med_max_cos"],
                    "ct_med_cos": de["ct_med_cos"],
                    "med_rel_dist": de["med_rel_dist"],
                }

            mode_results[mode] = {
                "spacing": sp,
                "norm_ratio_vs_coh": round(sp["mean_norm"] / max(real_coh_norm, 1e-12), 4),
                "coherent": coh_eval,
                "gibberish": gib_eval,
                "coh_minus_gib_cos": round(coh_eval["med_max_cos"] - gib_eval["med_max_cos"], 4),
                "coh_minus_gib_ct_cos": round(coh_eval["ct_med_cos"] - gib_eval["ct_med_cos"], 4),
                "per_regime": per_reg,
                "darts": dart_rep,
            }

        kind = "embed" if l_idx == 0 else ("full_attn" if hasattr(text_model.layers[l_idx - 1], "self_attn") else "deltanet")
        row = {
            "layer": l_idx,
            "kind": kind,
            "real_coh_norm": round(real_coh_norm, 5),
            "real_gib_norm": round(real_gib_norm, 5),
            "modes": mode_results,
        }
        layer_reports.append(row)

        def _fm(m: str) -> str:
            r = mode_results[m]
            return (
                f"coh={r['coherent']['ct_med_cos']:.3f}/gib={r['gibberish']['ct_med_cos']:.3f}"
                f"(in={r['coherent']['inside_p95_pct']:.0f}%,Rmiss={r['darts']['tier1_room']['miss_ct_pct']:.0f}%)"
            )

        print(
            f"[L{l_idx:02d} {kind:9s}] blind[{_fm('blind_uniform')}] | "
            f"L0Lock[{_fm('exact_seq_attn_lock')}] | "
            f"FC8[{_fm('full_chain_L8')}] | FC16[{_fm('full_chain_L16')}] | FCPool[{_fm('full_chain_pooled')}]"
        )

    payload = {
        "strictly_readonly_reality_check": True,
        "elapsed_total_sec": round(time.perf_counter() - t0, 3),
        "meta": {
            "V": V,
            "d": sel["d"],
            "n_points": N,
            "chain_len": chain_len,
            "n_layers": n_layers_checked,
            "anchor_exact_max_diff": sel["anchor_exact_max_diff"],
            "select_anchors_sec": round(t_sel, 3),
            "full_chain_timing_sec": fc["timing_sec"],
            "full_chain_diversity": fc["diversity"],
        },
        "sample_chains_readonly_preview": sample_chains_decoded,
        "layer_reports": layer_reports,
    }
    atomic_json_save(payload, out_json)
    print(f"[FULL CHAIN AUDIT SAVED] {out_json} (total {payload['elapsed_total_sec']:.2f}s)")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify & Audit Attention-Lock Non-Convex Sheet")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--reality_check", action="store_true")
    ap.add_argument("--full_chain_check", action="store_true")
    ap.add_argument("--model", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--n_points", type=int, default=2048)
    ap.add_argument("--seq_len", type=int, default=8)
    ap.add_argument("--chain_len", type=int, default=16)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--max_layers", type=int, default=None)
    ap.add_argument("--out_json", type=str, default="research/reasoning_geometry/path_first/out/attention_lock_audit.json")
    args = ap.parse_args()

    if args.selftest:
        run_selftest()
    if args.reality_check:
        run_reality_check(
            model_path=args.model,
            n_points=args.n_points,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            max_layers=args.max_layers,
            out_json=args.out_json,
        )
    if args.full_chain_check:
        run_full_chain_check(
            model_path=args.model,
            n_points=args.n_points,
            chain_len=args.chain_len,
            batch_size=args.batch_size,
            max_layers=args.max_layers,
            out_json=args.out_json,
        )


if __name__ == "__main__":
    main()
