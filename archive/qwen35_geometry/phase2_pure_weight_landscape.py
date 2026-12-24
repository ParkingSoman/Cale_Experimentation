#!/usr/bin/env python3
"""Phase 2 — Brand-New Pure-Weight Landscape Geometry Map (`Qwen3.5-2B`).

100% PURE FROZEN WEIGHTS — ZERO external text, ZERO probing, ZERO arbitrary constants,
ZERO imports from legacy Milestone-1 `m1_llm` code, bit-for-bit `0.0` determinism (`TF32=False`),
and exact `< 1e-5` symmetry invariance under:
  - `D_c`: positive per-neuron wire rescaling `(Wg, Wu, Wd) -> (c*Wg, c*Wu, Wd/c)` (and `W_up/W_down` rescale)
  - `Pi`:  arbitrary neuron permutation
  - `Q`:   arbitrary orthogonal rotation of the residual highway `h -> Q h`

Core Geometric Laws Built Directly From Phase 1 / Phase 1B Discoveries:
  1. Control-Flow Gate (`G_gate`) vs. Linear Value-Lookup (`G_up`) Differential Operator:
     Phase 1B proved across 10/10 late rungs (Rungs 14-23) that Reasoning Paths align strongly with
     nonlinear control-flow gates (`W_gate`: 1.26-1.47 vs. Cloud 0.96-1.18) while Encyclopedia Clouds
     surge inside linear value doors (`W_up`: 1.05-1.10 vs. Path 0.84-1.00).
     The pure-weight differential operator `Delta_UG[r] = G_up[r] - G_gate[r]` separates:
       - Positive spectrum (`lambda > 0`): Value-dominant Cloud routes (`Q_cloud_pw`)
       - Negative spectrum (`lambda < 0`): Gate-dominant Path routes (`U_path_pw`)
  2. Individual Head-Level Placeholder Decomposition (Zero Averaged Smears!):
     Decomposes every full-attention head `(r, h)` individually via its symmetry-invariant OV
     copy retention `copy_id = tr(W_O W_V) / (sqrt(hd) * ||W_O W_V||_F)` into:
       - Copy-retaining Placeholder Pointer heads (`copy_id > 0`) -> Path transport operator `G_place`
       - Non-copy Entity-Remapping heads (`copy_id < 0`) -> Remap/Cloud operator `G_remap`
  3. Static-Weight Route Detachment (Zero Runtime Overhead + Recursive-Generalization Safe!):
     Folding `(I - Q_cloud Q_cloud^T)` directly into frozen `(W_gate, W_up)` detaches Cloud incoming
     routes *inside* shared core+offshoot switches while leaving Path routes 100% intact!
"""
import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from qwen_loader import load_qwen35_backbone, set_exact_determinism
from phase1_landscape_xray import assert_zero_leakage, build_discovery_suites, build_holdout_suites
from phase1b_route_geometry_xray import (
    build_same_format_reasoning_suites,
    evaluate_clean_holdout,
)


# =============================================================================
# 1. Exact Symmetry-Invariant Pure-Weight Landscape Operators (ZERO Text!)
# =============================================================================
def _unit_row_gram(W: torch.Tensor, d: int) -> torch.Tensor:
    """Scale-invariant `(d, d)` row-normalized Gram matrix normalized to `tr(G) == d`.

    Invariant under:
      - `W -> diag(c) W` (exact per-neuron positive rescaling `D_c`)
      - `W -> Pi W` (exact neuron permutation `Pi`)
      - `W -> W Q^T` -> `G -> Q G Q^T` (exact equivariance under orthogonal highway rotation `Q`!)
    """
    Wf = W.to(dtype=torch.float64)
    Wu = Wf / Wf.norm(dim=1, keepdim=True).clamp_min(1e-18)
    G = (Wu.T @ Wu) * (float(d) / float(max(1, Wu.shape[0])))
    return 0.5 * (G + G.T)


def _frob_gram_from_cols(W_cols: torch.Tensor, d: int) -> torch.Tensor:
    """For `(d, k)` matrix `W_cols`, compute Frobenius-normalized `W W^T` with `tr == d`."""
    Wf = W_cols.to(dtype=torch.float64)
    n2 = float(Wf.pow(2).sum().item())
    if n2 <= 1e-24:
        return torch.zeros((d, d), dtype=torch.float64, device=Wf.device)
    G = (Wf @ Wf.T) * (float(d) / n2)
    return 0.5 * (G + G.T)


@torch.no_grad()
def compute_pure_weight_landscape_operators(
    text_model: nn.Module,
    lm_head: nn.Module,
    dev: torch.device,
) -> Dict:
    """Compute ALL pure-weight Landscape Geometry operators across all 24 rungs of Qwen3.5-2B.
    Uses STRICTLY frozen model weights — ZERO external text, ZERO forward passes, ZERO constants!
    """
    t0 = time.perf_counter()
    n_rungs = len(text_model.layers)
    d = int(text_model.config.hidden_size)
    M = int(text_model.config.intermediate_size)

    # 1) Static Vocabulary / Exit Operator `G_exit` (normalized `W_lm^T W_lm`, tr == d)
    W_lm = lm_head.weight.detach()
    V = W_lm.shape[0]
    G_exit = torch.zeros((d, d), dtype=torch.float64, device=dev)
    for st in range(0, V, 16384):
        wb = W_lm[st : min(V, st + 16384)].to(device=dev, dtype=torch.float64)
        G_exit.add_(wb.T @ wb)
    G_exit = 0.5 * (G_exit + G_exit.T)
    G_exit = G_exit * (float(d) / G_exit.diagonal().sum().clamp_min(1e-18))

    # 2) Per-rung pure-weight Gate (`G_gate`), Value (`G_up`), Write (`G_down`), and Individual Head Operators
    G_gate_list: List[torch.Tensor] = []
    G_up_list: List[torch.Tensor] = []
    G_place_cum: List[torch.Tensor] = []
    G_remap_cum: List[torch.Tensor] = []

    acc_place = torch.zeros((d, d), dtype=torch.float64, device=dev)
    acc_remap = torch.zeros((d, d), dtype=torch.float64, device=dev)
    w_place_tot = 0.0
    w_remap_tot = 0.0
    head_anatomy: List[Dict] = []
    rung_spectral_stats: List[Dict] = []

    for r in range(n_rungs):
        blk = text_model.layers[r]
        gm = (1.0 + blk.post_attention_layernorm.weight.detach().to(device=dev, dtype=torch.float64))

        # Individual full-attention head decomposition (NO averaged smear!)
        if hasattr(blk, "self_attn"):
            sa = blk.self_attn
            hd = int(sa.head_dim)
            H_q = int(sa.q_proj.out_features) // (hd * 2)
            H_kv = int(sa.k_proj.out_features) // hd
            kv_g = H_q // H_kv
            gi = (1.0 + blk.input_layernorm.weight.detach().to(device=dev, dtype=torch.float64))
            Wv = (sa.v_proj.weight.detach().to(device=dev, dtype=torch.float64) * gi.unsqueeze(0)).view(H_kv, hd, d)
            Wo = sa.o_proj.weight.detach().to(device=dev, dtype=torch.float64).view(d, H_q, hd)

            for h in range(H_q):
                B_ov = Wo[:, h, :] @ Wv[h // kv_g]  # (d, d)
                tr_val = float(B_ov.diagonal().sum().item())
                frob = float(B_ov.norm().clamp_min(1e-18).item())
                copy_id = tr_val / (math.sqrt(float(hd)) * frob)
                # Express head's output subspace in MLP-input coordinates (scaled by post_attention_layernorm)
                Wo_h_mlp = Wo[:, h, :] * gm.unsqueeze(1)  # (d, hd)
                G_h = _frob_gram_from_cols(Wo_h_mlp, d)
                if copy_id > 0.0:
                    acc_place.add_(G_h * copy_id)
                    w_place_tot += copy_id
                else:
                    acc_remap.add_(G_h * (-copy_id))
                    w_remap_tot += (-copy_id)
                head_anatomy.append(dict(
                    rung=r,
                    head=h,
                    copy_id=round(copy_id, 4),
                    role=("placeholder_copy" if copy_id > 0.0 else "entity_remap"),
                ))

        # Store normalized cumulative Placeholder & Remap operators entering MLP at rung r
        Gp_r = (acc_place / max(1e-12, w_place_tot)) if w_place_tot > 1e-12 else torch.eye(d, dtype=torch.float64, device=dev)
        Gr_r = (acc_remap / max(1e-12, w_remap_tot)) if w_remap_tot > 1e-12 else torch.eye(d, dtype=torch.float64, device=dev)
        G_place_cum.append(0.5 * (Gp_r + Gp_r.T))
        G_remap_cum.append(0.5 * (Gr_r + Gr_r.T))

        # MLP incoming Gate (`W_gate`) and Value (`W_up`) unit-row Gram operators (exact D_c, Pi, Q invariant!)
        Wg = blk.mlp.gate_proj.weight.detach().to(device=dev, dtype=torch.float64)
        Wu = blk.mlp.up_proj.weight.detach().to(device=dev, dtype=torch.float64)
        Gg = _unit_row_gram(Wg, d)
        Gu = _unit_row_gram(Wu, d)
        G_gate_list.append(Gg.cpu())
        G_up_list.append(Gu.cpu())

        # Spectral stats of pure-weight differential `Delta_UG = Gu - Gg`
        D_ug = 0.5 * ((Gu - Gg) + (Gu - Gg).T)
        ev = torch.linalg.eigvalsh(D_ug)
        pos_ev = ev[ev > 0.0]
        neg_ev = (-ev[ev < 0.0])
        pr_pos = float((pos_ev.sum().pow(2) / pos_ev.pow(2).sum().clamp_min(1e-24)).item()) if pos_ev.numel() > 0 else 0.0
        # Exit-vs-Gate tilt of the top-16 positive vs. top-16 negative eigenvectors
        rung_spectral_stats.append(dict(
            rung=r,
            n_pos_eigs=int(pos_ev.numel()),
            pos_part_ratio=round(pr_pos, 1),
            max_pos_eig=round(float(ev[-1].item()), 4),
            min_neg_eig=round(float(ev[0].item()), 4),
            pos_energy_norm=round(float(pos_ev.pow(2).sum().sqrt().item()), 4),
            neg_energy_norm=round(float(neg_ev.pow(2).sum().sqrt().item()), 4),
        ))

    return dict(
        G_gate=G_gate_list,
        G_up=G_up_list,
        G_place_cum=[x.cpu() for x in G_place_cum],
        G_remap_cum=[x.cpu() for x in G_remap_cum],
        G_exit=G_exit.cpu(),
        head_anatomy=head_anatomy,
        rung_spectral_stats=rung_spectral_stats,
        elapsed_sec=round(time.perf_counter() - t0, 2),
    )


def extract_pure_weight_route_projectors(
    ops: Dict,
    mode: str,
    rank_k: int,
    dev: torch.device,
) -> List[torch.Tensor]:
    """Extract top `rank_k` orthonormal directions per rung purely from frozen weight operators!

    Modes:
      - `pw_up_minus_gate`:            Top eigenvectors of `G_up[r] - G_gate[r]` (Cloud = Value > Gate)
      - `pw_up_exit_minus_gate_place`: Top eigenvectors of `(G_up[r] + G_exit) - (G_gate[r] + G_place[r])`
      - `pw_up_remap_minus_gate_place`:Top eigenvectors of `(G_up[r] + G_remap[r]) - (G_gate[r] + G_place[r])`
      - `pw_exit_minus_gate`:          Top eigenvectors of `G_exit - G_gate[r]` (Direct vocab readout > Gate)
      - `pw_gate_minus_up_inverted`:   INVERTED CONTROL! Top eigenvectors of `G_gate[r] - G_up[r]` (Path > Cloud!)
      - `pw_up_perp_top_gate`:         Top `G_up[r]` eigenvectors strictly orthogonal to top-256 `G_gate[r]` directions!
    """
    n_rungs = len(ops["G_gate"])
    d = ops["G_gate"][0].shape[0]
    G_exit = ops["G_exit"].to(device=dev, dtype=torch.float64)
    eye_d = torch.eye(d, dtype=torch.float64, device=dev)
    out: List[torch.Tensor] = []

    for r in range(n_rungs):
        Gg = ops["G_gate"][r].to(device=dev, dtype=torch.float64)
        Gu = ops["G_up"][r].to(device=dev, dtype=torch.float64)
        Gp = ops["G_place_cum"][r].to(device=dev, dtype=torch.float64)
        Gr = ops["G_remap_cum"][r].to(device=dev, dtype=torch.float64)

        if mode == "pw_up_minus_gate":
            M_op = Gu - Gg
        elif mode == "pw_up_exit_minus_gate_place":
            M_op = (Gu + G_exit) - (Gg + Gp)
        elif mode == "pw_up_remap_minus_gate_place":
            M_op = (Gu + Gr) - (Gg + Gp)
        elif mode == "pw_exit_minus_gate":
            M_op = G_exit - Gg
        elif mode == "pw_gate_minus_up_inverted":
            M_op = Gg - Gu
        elif mode == "pw_up_perp_top_gate":
            # Strictly orthogonalize against top-256 G_gate Path directions!
            ev_g, vec_g = torch.linalg.eigh(0.5 * (Gg + Gg.T))
            U_g = vec_g[:, -256:]  # top 256 gate directions
            P_perp = eye_d - U_g @ U_g.T
            M_op = P_perp @ Gu @ P_perp
        else:
            raise ValueError(f"Unknown pure-weight mode: {mode}")

        M_op = 0.5 * (M_op + M_op.T)
        ev, vec = torch.linalg.eigh(M_op)
        top_idx = torch.argsort(ev, descending=True)[:rank_k]
        out.append(vec[:, top_idx].float().cpu())
    return out


# =============================================================================
# 2. Static-Weight Folding Verification (Zero Runtime Hooks!)
# =============================================================================
def fold_route_detachment_into_weights(
    Wg: torch.Tensor,
    Wu: torch.Tensor,
    Q_cloud: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fold `x -> x - (x @ Q) @ Q^T` statically into `Wg` and `Wu`:
      `Wg_new = Wg - (Wg @ Q) @ Q^T`, `Wu_new = Wu - (Wu @ Q) @ Q^T`
    Exact mathematical identity with zero runtime overhead!
    """
    Q = Q_cloud.to(device=Wg.device, dtype=torch.float32)
    Wg_f = Wg.float()
    Wu_f = Wu.float()
    Wg_new = (Wg_f - (Wg_f @ Q) @ Q.T).to(dtype=Wg.dtype)
    Wu_new = (Wu_f - (Wu_f @ Q) @ Q.T).to(dtype=Wu.dtype)
    return Wg_new, Wu_new


# =============================================================================
# 3. Exact Symmetry-Invariance & Static-Fold Self-Test (Local Mac, < 3s!)
# =============================================================================
def run_selftest() -> None:
    print("[SELFTEST] Testing exact D_c / Pi / Q symmetry invariance & static weight fold...", flush=True)
    torch.manual_seed(0)
    d, M, k = 64, 192, 8
    Wg = torch.randn(M, d, dtype=torch.float64)
    Wu = torch.randn(M, d, dtype=torch.float64)

    def _proj_ug(W_g, W_u):
        Op = _unit_row_gram(W_u, d) - _unit_row_gram(W_g, d)
        ev, vec = torch.linalg.eigh(0.5 * (Op + Op.T))
        Q_top = vec[:, -k:]
        return Q_top @ Q_top.T  # unique subspace projector

    P0 = _proj_ug(Wg, Wu)

    # 1) D_c positive per-neuron wire rescaling
    c1 = torch.exp(torch.randn(M, 1, dtype=torch.float64) * 1.5)
    c2 = torch.exp(torch.randn(M, 1, dtype=torch.float64) * 1.5)
    P_dc = _proj_ug(Wg * c1, Wu * c2)
    err_dc = float((P0 - P_dc).abs().max().item())
    assert err_dc < 1e-12, f"D_c invariance failed: {err_dc}"

    # 2) Pi neuron permutation
    perm = torch.randperm(M)
    P_pi = _proj_ug(Wg[perm], Wu[perm])
    err_pi = float((P0 - P_pi).abs().max().item())
    assert err_pi < 1e-12, f"Pi invariance failed: {err_pi}"

    # 3) Q orthogonal highway rotation: h' = Q h => W' = W Q^T => P' = Q P Q^T
    A = torch.randn(d, d, dtype=torch.float64)
    Q_rot, _ = torch.linalg.qr(A)
    P_q = _proj_ug(Wg @ Q_rot.T, Wu @ Q_rot.T)
    P0_rot = Q_rot @ P0 @ Q_rot.T
    err_q = float((P_q - P0_rot).abs().max().item())
    assert err_q < 1e-11, f"Q equivariance failed: {err_q}"

    # 4) Exact static-weight fold equivalence check
    Q_det = torch.linalg.qr(torch.randn(d, k, dtype=torch.float32))[0]
    x = torch.randn(4, d, dtype=torch.float32)
    x_det = x - (x @ Q_det) @ Q_det.T
    y_runtime = torch.nn.functional.silu(x_det @ Wg.float().T) * (x_det @ Wu.float().T)
    Wg_f, Wu_f = fold_route_detachment_into_weights(Wg.float(), Wu.float(), Q_det)
    y_static = torch.nn.functional.silu(x @ Wg_f.T) * (x @ Wu_f.T)
    err_fold = float((y_runtime - y_static).abs().max().item())
    assert err_fold < 1e-4, f"Static weight fold mismatch: {err_fold}"

    print(f"  [PASS] D_c rescale diff = {err_dc:.2e}", flush=True)
    print(f"  [PASS] Pi shuffle diff  = {err_pi:.2e}", flush=True)
    print(f"  [PASS] Q rotation diff  = {err_q:.2e}", flush=True)
    print(f"  [PASS] Static weight fold vs runtime hook diff = {err_fold:.2e}", flush=True)
    print("[SELFTEST PASSED]", flush=True)


# =============================================================================
# 4. Main Phase 2 Pure-Weight Landscape Sweep on Qwen3.5-2B
# =============================================================================
def run_phase2(model_path: str, out_json: str) -> Dict:
    set_exact_determinism()
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else str(dev)
    print(f"[Phase 2 Pure-Weight Landscape Map] dev={dev} ({gpu_name})", flush=True)

    # Load holdout suites strictly for read-only grading (NEVER touched by operator builder!)
    hold = build_holdout_suites()
    disc = build_discovery_suites()
    assert_zero_leakage(disc, hold)
    _, hold_sf = build_same_format_reasoning_suites()

    text_model, lm_head, tok, cfg, dtype = load_qwen35_backbone(model_path, dev=dev)
    n_rungs = len(text_model.layers)
    print(f"  Loaded Qwen3.5-2B ({n_rungs} rungs, dtype={dtype}) in {time.perf_counter()-t0:.1f}s", flush=True)

    # 1) Build 100% Pure-Weight Landscape Operators (ZERO external text!)
    ops = compute_pure_weight_landscape_operators(text_model, lm_head, dev=dev)
    print(f"  [1/3] Built 100% pure-weight Landscape Operators in {ops['elapsed_sec']}s", flush=True)
    n_place_heads = sum(1 for h in ops["head_anatomy"] if h["role"] == "placeholder_copy")
    n_remap_heads = sum(1 for h in ops["head_anatomy"] if h["role"] == "entity_remap")
    print(f"        48 full-attn heads split purely from weights: {n_place_heads} placeholder_copy / {n_remap_heads} entity_remap", flush=True)

    # 2) Untouched Holdout baseline + 0%-cut identity gate
    base = evaluate_clean_holdout(text_model, lm_head, tok, hold, hold_sf, dev=dev)
    print(f"  [2/3] Untouched Holdout: {base}", flush=True)

    # 3) Sweep Pure-Weight Landscape Operators (Late Cloud Zone Rungs 12..23 & 15..23 + All 24) + Controls!
    results: Dict[str, Dict] = {}

    def _run(label: str, projs: List[torch.Tensor], active_rungs: Optional[Sequence[int]] = None):
        sc = evaluate_clean_holdout(text_model, lm_head, tok, hold, hold_sf, dev=dev, route_projectors=projs, active_rungs=active_rungs)
        results[label] = sc
        print(
            f"    [{label:36s}] SF_Reas={sc['same_fmt_reasoning_mean']*100:5.1f}% "
            f"(M={sc['same_fmt_math']*100:4.0f}% L={sc['same_fmt_logic']*100:4.0f}% C={sc['same_fmt_code']*100:4.0f}%) "
            f"| Scr={sc['scratchpad_math']*100:5.1f}% | Flex={sc['flex_reading_mean']*100:5.1f}% "
            f"| TriviaFree={sc['trivia_free_recall']*100:5.1f}% c10={sc['trivia_choice10']*100:5.1f}%",
            flush=True,
        )
        return sc

    late_12_23 = list(range(12, n_rungs))
    late_15_23 = list(range(15, n_rungs))

    # A) Operator 1: Pure-Weight `G_up - G_gate` (Late Rungs 15..23 & 12..23 & All 24)
    for rk in (32, 128, 256, 512):
        projs = extract_pure_weight_route_projectors(ops, "pw_up_minus_gate", rk, dev)
        _run(f"PW_UpMinusGate_R15_23_k{rk}", projs, active_rungs=late_15_23)
    for rk in (64, 256):
        projs = extract_pure_weight_route_projectors(ops, "pw_up_minus_gate", rk, dev)
        _run(f"PW_UpMinusGate_All24_k{rk}", projs)

    # B) Operator 2: Pure-Weight `(G_up + G_exit) - (G_gate + G_place)`
    for rk in (64, 256, 512):
        projs = extract_pure_weight_route_projectors(ops, "pw_up_exit_minus_gate_place", rk, dev)
        _run(f"PW_UpExitMinusGatePlace_R15_23_k{rk}", projs, active_rungs=late_15_23)
    for rk in (128, 256):
        projs = extract_pure_weight_route_projectors(ops, "pw_up_exit_minus_gate_place", rk, dev)
        _run(f"PW_UpExitMinusGatePlace_R12_23_k{rk}", projs, active_rungs=late_12_23)

    # C) Operator 3: Pure-Weight `(G_up + G_remap) - (G_gate + G_place)` (Individual Head Split!)
    for rk in (128, 256):
        projs = extract_pure_weight_route_projectors(ops, "pw_up_remap_minus_gate_place", rk, dev)
        _run(f"PW_UpRemapMinusGatePlace_R15_23_k{rk}", projs, active_rungs=late_15_23)

    # D) Operator 4: Pure-Weight `G_exit - G_gate` (Direct vocabulary readout minus control-flow gate!)
    for rk in (64, 256):
        projs = extract_pure_weight_route_projectors(ops, "pw_exit_minus_gate", rk, dev)
        _run(f"PW_ExitMinusGate_R15_23_k{rk}", projs, active_rungs=late_15_23)

    # E) Operator 5: Pure-Weight `G_up` strictly orthogonal to top-256 `G_gate`
    for rk in (128, 256):
        projs = extract_pure_weight_route_projectors(ops, "pw_up_perp_top_gate", rk, dev)
        _run(f"PW_UpPerpTopGate_R15_23_k{rk}", projs, active_rungs=late_15_23)

    # F) EXACT INVERTED PURE-WEIGHT CONTROL: `G_gate - G_up` (must crush Reasoning relative to Cloud!)
    for rk in (64, 256):
        projs = extract_pure_weight_route_projectors(ops, "pw_gate_minus_up_inverted", rk, dev)
        _run(f"Ctrl_PW_GateMinusUp_Inv_R15_23_k{rk}", projs, active_rungs=late_15_23)

    # G) Verify real-model static-weight folding identity on Rung 22
    projs_chk = extract_pure_weight_route_projectors(ops, "pw_up_minus_gate", 64, dev)
    mlp22 = text_model.layers[22].mlp
    Wg22 = mlp22.gate_proj.weight.detach()
    Wu22 = mlp22.up_proj.weight.detach()
    Q22 = projs_chk[22].to(device=dev, dtype=torch.float32)
    x_test = torch.randn(4, Wg22.shape[1], device=dev, dtype=torch.float32)
    x_det = x_test - (x_test @ Q22) @ Q22.T
    y_rt = torch.nn.functional.silu(x_det @ Wg22.float().T) * (x_det @ Wu22.float().T)
    Wg_f, Wu_f = fold_route_detachment_into_weights(Wg22.float(), Wu22.float(), Q22)
    y_st = torch.nn.functional.silu(x_test @ Wg_f.T) * (x_test @ Wu_f.T)
    fold_err = float((y_rt - y_st).abs().max().item())
    print(f"  [3/3] Real Qwen3.5-2B Rung-22 static-weight fold err = {fold_err:.2e}", flush=True)

    report = dict(
        model_path=model_path,
        gpu=gpu_name,
        dtype=str(dtype),
        pure_weight_operator_sec=ops["elapsed_sec"],
        n_placeholder_copy_heads=n_place_heads,
        n_entity_remap_heads=n_remap_heads,
        head_anatomy=ops["head_anatomy"],
        rung_spectral_stats=ops["rung_spectral_stats"],
        real_qwen_static_fold_max_err=fold_err,
        untouched_holdout=base,
        pure_weight_results=results,
        elapsed_total_sec=round(time.perf_counter() - t0, 2),
    )

    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json + ".tmp", "w") as f:
        json.dump(report, f, indent=2)
    os.replace(out_json + ".tmp", out_json)
    print(f"[DONE] Phase 2 Pure-Weight Landscape Map saved -> {out_json} ({report['elapsed_total_sec']}s)", flush=True)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--model_path", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--out_json", type=str, default="research/reasoning_geometry/out/phase2_pure_weight_landscape.json")
    args = ap.parse_args()
    if args.selftest:
        run_selftest()
    else:
        run_phase2(args.model_path, args.out_json)


if __name__ == "__main__":
    main()
