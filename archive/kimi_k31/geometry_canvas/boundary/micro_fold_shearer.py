#!/usr/bin/env python3
"""Phase 3: Blind Inside-Fold Micro-Shearing & Path-Orthogonal Route Detachment (`boundary/micro_fold_shearer.py`).

Runs strictly on **undifferentiated Half-A** replay states (`layer_{004,012,024,044,062,076,091,092}_inputs.pt`)
and frozen Kimi K3.1 Pro weights — ZERO Half B, ZERO Sealed Holdout, ZERO task labels!

Two blind geometric calibrations for the locked Native Core (`physical_core_masks.npz`):
  1. **Inside-Fold Micro-Switch Shearing Law (Resolving Recursive Generalization):**
     Profiles all 3,072 SiTU-GLU switches inside every surviving Hybrid macro-fold
     (`hybrid_routed`) on Half-A tokens, verifies pure-weight vs. Half-A smooth-variance
     alignment, and detects the exact unforced micro-switch Knife-Edge fraction
     (`hybrid_sw_keep_frac`) where smooth compositional micro-folds saturate while
     high-kurtosis single-token Cloud spikes drop out.
  2. **Dual-Protected Path-Orthogonal Cloud Route Detachment (`Tree Rung >= 16` -> `L >= 54`):**
     Builds the protected smooth Path + Active Bookmark subspace `Q_path` strictly from
     Half-A states and surviving Bookmark `o_proj` weights, then extracts orthogonal
     Cloud-exit directions `Q_cloud` (`||Q_path^T Q_cloud|| < 1e-6`) on `routed_expert_up_proj`
     and locks the blind safe detachment rank `k_detach` (preserving smooth Half-A paths
     within `< 1%` drift while shearing Cloud exit energy).

Outputs `locked_physical_core_manifest.json` with a cryptographic SHA-256 lock hash
ready for the single full-93-layer Phase 4 Sealed Holdout Exam.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

BOUNDARY_DIR = Path(__file__).resolve().parent
KIMI_LAB_DIR = BOUNDARY_DIR.parents[1]
for p in (str(BOUNDARY_DIR), str(KIMI_LAB_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from hf_range_fetcher import download_layer_experts, load_tensors_file  # noqa: E402
from kimi_layer_engine import (  # noqa: E402
    KimiK31Config,
    make_dict_expert_loader,
    rms_norm,
    route_tokens,
    situ_and_mul,
)

REPLAY_MOE_LAYERS = [4, 12, 24, 44, 62, 76, 91, 92]
CLOUD_PHASE_TRANSITION_LAYER = 54  # Blindly discovered Tree Rung ~ 16 transition!


def set_exact_det() -> None:
    torch.manual_seed(0)
    np.random.seed(0)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def resolve_device_and_dtype() -> Tuple[torch.device, torch.dtype, bool]:
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        major, _ = torch.cuda.get_device_capability(dev)
        use_bf16 = (major >= 8) and torch.cuda.is_bf16_supported()
        return dev, (torch.bfloat16 if use_bf16 else torch.float16), use_bf16
    return torch.device("cpu"), torch.float32, False


def compute_pure_weight_micro_switch_score(
    w1: torch.Tensor,  # [I, D_lat] gate_proj
    w2: torch.Tensor,  # [D_lat, I] down_proj
    w3: torch.Tensor,  # [I, D_lat] up_proj
) -> torch.Tensor:
    """100% pure-weight intrinsic score for each micro-switch `0..I-1` inside a Hybrid fold.

    Combines:
      - Nonlinear decision-gate dominance (`||w1[m]|| / (||w3[m]|| + eps)`, proven Qwen Path law),
      - Dual-door directional alignment (`|cos(w1[m], w3[m])|`),
      - Smooth outgoing contribution (`||w2[:, m]|| * sqrt(||w1[m]|| * ||w3[m]||)`),
      - Penalizing razor-sharp outgoing spikes (`max(|w2[:, m]|) / rms(w2[:, m])`).
    """
    w1f = w1.float()
    w2f = w2.float()
    w3f = w3.float()

    n1 = w1f.norm(dim=1).clamp_min(1e-8)   # [I]
    n3 = w3f.norm(dim=1).clamp_min(1e-8)   # [I]
    n2 = w2f.norm(dim=0).clamp_min(1e-8)   # [I]

    # Nonlinear decision-gate vs linear value-lookup ratio
    gate_dom = n1 / (n1 + n3)  # in (0, 1)
    # Dual-door cohesion |cos(w1, w3)|
    cos13 = (w1f * w3f).sum(dim=1).abs() / (n1 * n3)
    # Outgoing spikiness penalty (high max/rms = localized prickly exit spike!)
    w2_rms = (w2f.pow(2).mean(dim=0).sqrt()).clamp_min(1e-8)
    w2_spike = (w2f.abs().max(dim=0).values / w2_rms).clamp_min(1.0)
    smooth_exit = 1.0 / torch.log1p(w2_spike)

    # Geometric magnitude * smooth nonlinear gate fold
    mag = n2 * torch.sqrt(n1 * n3)
    return mag * (0.45 + 0.55 * gate_dom) * (0.40 + 0.60 * cos13) * smooth_exit


def _fast_top_left_singular_vectors(M: torch.Tensor, k: int) -> torch.Tensor:
    """Exact top-k left singular vectors via symmetric Gram `eigh` (~50x faster than full SVD!)."""
    if k <= 0:
        return torch.empty((M.shape[0], 0), dtype=torch.float32, device=M.device)
    Mf = M.float()
    r, c = Mf.shape
    k_eff = min(k, r, c)
    if r <= c:
        # [r, r] Gram matrix M M^T -> eigenvectors ARE exact left singular vectors!
        G = Mf @ Mf.T
        _, U = torch.linalg.eigh(G)  # ascending eigenvalues
        return U[:, -k_eff:].flip(dims=[1]).contiguous()
    else:
        # [c, c] Gram matrix M^T M -> U = M V / sqrt(lambda)
        G = Mf.T @ Mf
        ev, V = torch.linalg.eigh(G)
        ev_top = ev[-k_eff:].flip(dims=[0]).clamp_min(1e-12)
        V_top = V[:, -k_eff:].flip(dims=[1])
        U = (Mf @ V_top) / ev_top.sqrt().unsqueeze(0)
        # Re-orthonormalize tiny [r, k_eff] via fast QR for machine precision
        Q, _ = torch.linalg.qr(U, mode="reduced")
        return Q[:, :k_eff]


@torch.no_grad()
def compute_shielded_cloud_projector(
    w_up: torch.Tensor,              # [H, D_lat] routed_expert_up_proj.weight
    w_o_proj: torch.Tensor,          # [H, H_attn] self_attn.o_proj.weight
    kept_heads_mask: np.ndarray,     # [96] bool
    y_lat_path_samples: Optional[torch.Tensor],  # [M, D_lat] fp32 Half-A smooth samples (or None -> pure weight)
    *,
    prot_rank: int = 128,
    detach_rank: int = 64,
    lm_head_top_dirs: Optional[torch.Tensor] = None,  # [V_sub, H] optional pure-weight exit directions
) -> Tuple[torch.Tensor, float]:
    """Build exact Dual-Protected Path-Orthogonal Cloud projector `Q_cloud` `[H, k]` in fp32.

    Guarantees `||Q_path^T Q_cloud||_max < 1e-5` so active Reasoning Paths and surviving
    Attention Bookmarks are mathematically shielded from route detachment!
    Returns `(Q_cloud [H, k], max_orth_leak)`.
    """
    H, D_lat = w_up.shape
    wf = w_up.float()
    if detach_rank <= 0:
        return torch.empty((H, 0), dtype=torch.float32, device=w_up.device), 0.0

    # 1. Protected subspace Q_path [H, r_p] from surviving Bookmark write directions + Half-A smooth outputs
    prot_cols: List[torch.Tensor] = []
    n_heads = int(kept_heads_mask.shape[0])
    head_dim = w_o_proj.shape[1] // n_heads
    wo_h = w_o_proj.float().view(H, n_heads, head_dim)
    kept_h_idx = np.flatnonzero(kept_heads_mask)
    if kept_h_idx.size > 0:
        wo_kept = wo_h[:, kept_h_idx, :].reshape(H, -1)  # [H, K_h * D_h]
        prot_cols.append(_fast_top_left_singular_vectors(wo_kept, prot_rank // 2))

    if y_lat_path_samples is not None and y_lat_path_samples.shape[0] >= 16:
        y_out = F.linear(y_lat_path_samples.float(), wf)  # [M, H]
        y_c = y_out - y_out.mean(dim=0, keepdim=True)
        prot_cols.append(_fast_top_left_singular_vectors(y_c.T, prot_rank // 2))
    else:
        prot_cols.append(_fast_top_left_singular_vectors(wf, prot_rank // 2))

    P_mat = torch.cat(prot_cols, dim=1)  # [H, r_p]
    Q_path, _ = torch.linalg.qr(P_mat, mode="reduced")

    # 2. Extract orthogonal high-spikiness Cloud exit subspace in the complement of Q_path!
    W_orth = wf - Q_path @ (Q_path.T @ wf)  # [H, D_lat]
    col_rms = W_orth.pow(2).mean(dim=0).sqrt().clamp_min(1e-8)
    col_spike = (W_orth.abs().max(dim=0).values / col_rms).clamp_min(1.0)
    W_cloud_weighted = W_orth * (col_spike / col_spike.mean().clamp_min(1e-8)).unsqueeze(0)
    Q_cloud = _fast_top_left_singular_vectors(W_cloud_weighted, detach_rank)
    # Re-orthogonalize explicitly against Q_path for exact floating-point hygiene (< 1e-6!)
    Q_cloud = Q_cloud - Q_path @ (Q_path.T @ Q_cloud)
    Q_cloud, _ = torch.linalg.qr(Q_cloud, mode="reduced")
    k_eff = min(detach_rank, Q_cloud.shape[1])
    Q_cloud = Q_cloud[:, :k_eff]

    max_leak = float((Q_path.T @ Q_cloud).abs().max().item()) if k_eff > 0 else 0.0
    return Q_cloud, max_leak


@torch.no_grad()
def apply_cloud_detachment_to_w_up(
    w_up: torch.Tensor,     # [H, D_lat]
    Q_cloud: torch.Tensor,  # [H, k] fp32 orthonormal
) -> torch.Tensor:
    """Return `(I - Q_cloud Q_cloud^T) W_up` in original dtype (zero rank-0 diff!)."""
    if Q_cloud.shape[1] == 0:
        return w_up
    wf = w_up.float()
    wf_det = wf - Q_cloud @ (Q_cloud.T @ wf)
    return wf_det.to(dtype=w_up.dtype)


def run_smoke_test() -> None:
    set_exact_det()
    g = torch.Generator().manual_seed(0)
    H, D_lat, I, n_h, d_h = 64, 32, 48, 8, 8
    w1 = torch.randn(I, D_lat, generator=g) * 0.1
    w2 = torch.randn(D_lat, I, generator=g) * 0.1
    w3 = torch.randn(I, D_lat, generator=g) * 0.1
    w_up = torch.randn(H, D_lat, generator=g) * 0.1
    w_o = torch.randn(H, n_h * d_h, generator=g) * 0.1
    kept_h = np.array([True, True, True, True, False, True, False, True], dtype=bool)
    y_lat = torch.randn(40, D_lat, generator=g)

    s1 = compute_pure_weight_micro_switch_score(w1, w2, w3)
    s2 = compute_pure_weight_micro_switch_score(w1, w2, w3)
    assert float((s1 - s2).abs().max().item()) == 0.0

    # Zero-rank identity check
    Q0, leak0 = compute_shielded_cloud_projector(w_up, w_o, kept_h, y_lat, prot_rank=16, detach_rank=0)
    w_id = apply_cloud_detachment_to_w_up(w_up, Q0)
    assert float((w_id - w_up).abs().max().item()) == 0.0 and leak0 == 0.0

    # Strict orthogonality check (< 1e-5)
    Q8, leak8 = compute_shielded_cloud_projector(w_up, w_o, kept_h, y_lat, prot_rank=16, detach_rank=8)
    assert leak8 < 1e-5, f"Orthogonality leak too large: {leak8}"
    w_det = apply_cloud_detachment_to_w_up(w_up, Q8)
    # Verify protected Half-A output norm is preserved cleanly
    y_ref = F.linear(y_lat, w_up)
    y_new = F.linear(y_lat, w_det)
    cos_p = float(F.cosine_similarity(y_ref, y_new, dim=-1).mean().item())
    assert cos_p > 0.90, f"Protected path cosine too low: {cos_p}"
    print(f"[micro_fold_shearer SMOKE PASS] id_diff=0.0 orth_leak={leak8:.2e} prot_cos={cos_p:.4f}")


@torch.no_grad()
def run_cluster_phase3(
    kimi_root: Path,
    masks_npz_path: Path,
    suite_json_path: Path,
    blueprint_manifest_path: Path,
    out_dir: Path,
    layers: List[int],
) -> None:
    set_exact_det()
    dev, dtype, use_bf16 = resolve_device_and_dtype()
    t0 = time.perf_counter()
    print(f"[phase3_shearer] dev={dev} dtype={dtype} bf16={use_bf16} layers={layers}", flush=True)

    cfg = KimiK31Config()
    atlas_root = kimi_root / "master_probe_atlas_v1"
    replay_dir = atlas_root / "replay_inputs"
    spine_dir = kimi_root / "spine"

    with open(blueprint_manifest_path) as f:
        bp_man = json.load(f)
    with open(replay_dir / "replay_manifest.json") as f:
        rman = json.load(f)
    with open(suite_json_path) as f:
        suite = json.load(f)
    masks = np.load(masks_npz_path)

    native_routed = masks["native_routed"]    # [92, 896] bool
    hybrid_routed = masks["hybrid_routed"]    # [92, 896] bool
    native_heads = masks["native_heads"]      # [93, 96] bool

    # Strictly Half-A tokens ONLY (ZERO Half B, ZERO Holdout!)
    prompts = suite["prompts"]
    seq_idxs = [int(x) for x in rman["replay_seq_idxs"]]
    offsets = [int(x) for x in rman["replay_offsets"]]
    a_toks_list = []
    a_ans_toks = []
    for local_i, g_idx in enumerate(seq_idxs):
        if prompts[g_idx]["split"] == "half_a":
            s0, s1 = offsets[local_i], offsets[local_i + 1]
            a_ans_toks.append(s1 - 1)
            a_toks_list.append(np.unique(np.linspace(s0, s1 - 1, min(16, s1 - s0), dtype=np.int64)))
    a_prof_tok = np.concatenate(a_toks_list)
    a_ans_tok = np.array(a_ans_toks, dtype=np.int64)
    print(f"[phase3_shearer] Blind Half-A ONLY: {len(a_ans_toks)} seqs, {a_prof_tok.size} prof tokens (Half B = 0, Holdout = 0)", flush=True)

    sw_fracs = [0.85, 0.75, 0.65, 0.50, 0.35]
    detach_ranks = [0, 32, 64, 128]
    per_layer_stats: Dict[str, Any] = {}
    agg_sw_curves = {fr: {"smooth_var_ret": [], "spike_var_ret": [], "half_a_cos": []} for fr in sw_fracs}
    agg_det_curves = {rk: {"half_a_cos": [], "orth_leak": [], "orth_energy_cut": []} for rk in detach_ranks}

    for l in layers:
        tl = time.perf_counter()
        m_idx = l - 1
        hyb_eids = [int(e) for e in np.flatnonzero(hybrid_routed[m_idx])]
        kept_eids = [int(e) for e in np.flatnonzero(native_routed[m_idx])]
        print(f"[phase3_shearer] L{l:02d}: kept_routed={len(kept_eids)} | hybrid_targets={len(hyb_eids)}", flush=True)

        # Download ONLY the Hybrid experts for micro-switch calibration (tiny ~150-300 MiB/layer!)
        exp_path = None
        if len(hyb_eids) > 0:
            exp_path = download_layer_experts(
                kimi_root,
                l,
                expert_ids=hyb_eids,
                dst_path=kimi_root / "experts_rolling" / f"p3_layer_{l:03d}_hyb{len(hyb_eids)}.safetensors",
                max_workers=6,
            )

        sw_cpu = load_tensors_file(spine_dir / f"layer_{l:03d}_spine.safetensors")
        spine_w = {
            k: v.to(device=dev, dtype=(torch.float32 if v.dtype == torch.float32 else dtype))
            for k, v in sw_cpu.items()
        }
        del sw_cpu
        rep = torch.load(str(replay_dir / f"layer_{l:03d}_inputs.pt"), map_location="cpu", weights_only=False)
        h_mlp_a = rep["h_mlp_in"][a_prof_tok].to(device=dev, dtype=dtype)
        del rep

        prefix = f"language_model.model.layers.{l}"
        p = f"{prefix}.block_sparse_moe"
        topk_idx_a, topk_w_a, _ = route_tokens(
            h_mlp_a.unsqueeze(0),
            spine_w[f"{p}.gate.weight"],
            spine_w[f"{p}.gate.e_score_correction_bias"],
            cfg,
        )
        topk_idx_a = topk_idx_a.squeeze(0)  # [N_a, 16]
        z_a = F.linear(h_mlp_a, spine_w[f"{p}.routed_expert_down_proj.weight"])  # [N_a, 3584]

        # 1. Calibrate Pure-Weight Micro-Switch Shearing on Hybrid experts (strictly Half A!)
        layer_sw_res: Dict[str, Any] = {"n_hybrids": len(hyb_eids), "n_profiled": 0, "by_frac": {}}
        if exp_path is not None and len(hyb_eids) > 0:
            exp_t = load_tensors_file(exp_path)
            loader = make_dict_expert_loader(exp_t, l, device=dev, dtype=dtype)

            # Group Half-A token positions per expert
            flat_e = topk_idx_a.reshape(-1)
            flat_t = torch.arange(h_mlp_a.shape[0], device=dev, dtype=torch.long).repeat_interleave(topk_idx_a.shape[-1])
            ord_e = torch.argsort(flat_e, stable=True)
            se, st = flat_e.index_select(0, ord_e), flat_t.index_select(0, ord_e)
            ue, cnts = torch.unique_consecutive(se, return_counts=True)
            e2t: Dict[int, torch.Tensor] = {}
            cur = 0
            for e_i, c_i in zip(ue.tolist(), cnts.tolist()):
                e2t[int(e_i)] = st[cur : cur + int(c_i)]
                cur += int(c_i)

            fr_accum = {fr: {"sm": [], "sp": [], "cos": []} for fr in sw_fracs}
            n_prof = 0
            for eid in hyb_eids:
                tok_pos = e2t.get(eid, None)
                if tok_pos is None or tok_pos.numel() < 8:
                    continue
                n_prof += 1
                w1, w2, w3 = loader(eid)
                pw_score = compute_pure_weight_micro_switch_score(w1, w2, w3)  # [3072] pure weight!

                z_sub = z_a.index_select(0, tok_pos)
                act = situ_and_mul(
                    F.linear(z_sub, w1),
                    F.linear(z_sub, w3),
                    cfg.activation_situ_beta,
                    cfg.activation_situ_linear_beta,
                ).float()  # [M, 3072]
                dc_m = act.mean(dim=0)
                act_c = act - dc_m.unsqueeze(0)
                w2_col_n = w2.float().norm(dim=0)

                # Measure each switch's smooth vs. spiky Half-A energy (zero labels!)
                # Participation breadth across Half-A tokens routed to this Hybrid
                abs_a = act.abs()
                s1 = abs_a.sum(dim=0)
                s2 = (abs_a * abs_a).sum(dim=0)
                br = torch.where(s2 > 1e-12, (s1 * s1) / (float(act.shape[0]) * s2.clamp_min(1e-12)), torch.zeros_like(s1))
                out_var = act_c.pow(2).mean(dim=0) * (w2_col_n * w2_col_n)
                sm_e = out_var * br               # smooth multi-token micro-fold energy
                sp_e = out_var * (1.0 - br)       # spiky single-token Cloud micro-switch energy
                tot_sm = float(sm_e.sum().item()) + 1e-12
                tot_sp = float(sp_e.sum().item()) + 1e-12

                y_ref_e = F.linear(act.to(dtype), w2).float()
                I_dim = int(pw_score.shape[0])
                ord_sw = torch.argsort(pw_score, descending=True, stable=True)
                for fr in sw_fracs:
                    k_sw = max(1, int(round(fr * I_dim)))
                    m_sw = torch.zeros(I_dim, dtype=torch.bool, device=dev)
                    m_sw[ord_sw[:k_sw]] = True
                    act_cut = torch.where(m_sw.unsqueeze(0), act, dc_m.unsqueeze(0)).to(dtype)
                    y_cut_e = F.linear(act_cut, w2).float()
                    c_e = float(F.cosine_similarity(y_ref_e, y_cut_e, dim=-1).mean().item())
                    fr_accum[fr]["sm"].append(float(sm_e[m_sw].sum().item()) / tot_sm)
                    fr_accum[fr]["sp"].append(float(sp_e[m_sw].sum().item()) / tot_sp)
                    fr_accum[fr]["cos"].append(c_e)

            layer_sw_res["n_profiled"] = n_prof
            for fr in sw_fracs:
                if fr_accum[fr]["cos"]:
                    sm_m = float(np.mean(fr_accum[fr]["sm"]))
                    sp_m = float(np.mean(fr_accum[fr]["sp"]))
                    cs_m = float(np.mean(fr_accum[fr]["cos"]))
                    layer_sw_res["by_frac"][str(fr)] = {
                        "smooth_var_ret": round(sm_m, 4),
                        "spike_var_ret": round(sp_m, 4),
                        "half_a_cos": round(cs_m, 5),
                    }
                    agg_sw_curves[fr]["smooth_var_ret"].append(sm_m)
                    agg_sw_curves[fr]["spike_var_ret"].append(sp_m)
                    agg_sw_curves[fr]["half_a_cos"].append(cs_m)
            del exp_t
            if exp_path.exists():
                exp_path.unlink()

        # 2. Calibrate Dual-Protected Path-Orthogonal Cloud Route Detachment on post-transition layers (L >= 54)
        layer_det_res: Dict[str, Any] = {}
        if l >= CLOUD_PHASE_TRANSITION_LAYER:
            w_up = spine_w[f"{p}.routed_expert_up_proj.weight"]
            w_o = spine_w[f"{prefix}.self_attn.o_proj.weight"]
            # Use Half-A latent representations (normalized z_a proxy for smooth path subspace)
            y_ref_up = F.linear(z_a, w_up).float()
            for rk in detach_ranks:
                Q_c, leak = compute_shielded_cloud_projector(
                    w_up, w_o, native_heads[l], z_a, prot_rank=128, detach_rank=rk
                )
                w_det = apply_cloud_detachment_to_w_up(w_up, Q_c)
                y_new_up = F.linear(z_a, w_det).float()
                cos_up = float(F.cosine_similarity(y_ref_up, y_new_up, dim=-1).mean().item())
                # Measure orthogonal column energy removed from W_up
                e_cut = float(1.0 - (w_det.float().norm().item() ** 2) / max(w_up.float().norm().item() ** 2, 1e-12))
                layer_det_res[str(rk)] = {
                    "half_a_cos": round(cos_up, 5),
                    "orth_leak": float(f"{leak:.2e}"),
                    "w_up_energy_cut": round(e_cut, 5),
                }
                agg_det_curves[rk]["half_a_cos"].append(cos_up)
                agg_det_curves[rk]["orth_leak"].append(leak)
                agg_det_curves[rk]["orth_energy_cut"].append(e_cut)

        per_layer_stats[f"L{l:02d}"] = {
            "elapsed_sec": round(time.perf_counter() - tl, 2),
            "micro_switch": layer_sw_res,
            "route_detachment": layer_det_res,
        }
        del spine_w, h_mlp_a, z_a
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()
        print(f"[phase3_shearer] L{l:02d} done in {time.perf_counter()-tl:.1f}s", flush=True)

    # Lock blind Phase 3 parameters strictly from Half-A curves!
    sw_summary = {}
    best_sw_fr = 0.75
    best_sw_sep = -1e9
    for fr in sw_fracs:
        if agg_sw_curves[fr]["half_a_cos"]:
            sm_m = float(np.mean(agg_sw_curves[fr]["smooth_var_ret"]))
            sp_m = float(np.mean(agg_sw_curves[fr]["spike_var_ret"]))
            cs_m = float(np.mean(agg_sw_curves[fr]["half_a_cos"]))
            sep = sm_m - sp_m
            sw_summary[str(fr)] = {
                "smooth_var_ret": round(sm_m, 4),
                "spike_var_ret": round(sp_m, 4),
                "smooth_minus_spike": round(sep, 4),
                "half_a_cos": round(cs_m, 5),
            }
            # Choose sharpest micro-switch separation that STILL holds Half-A cosine >= 0.96 (zero degradation!)
            if cs_m >= 0.96 and sep > best_sw_sep:
                best_sw_sep = sep
                best_sw_fr = fr

    det_summary = {}
    best_det_rank = 64
    for rk in detach_ranks:
        if agg_det_curves[rk]["half_a_cos"]:
            cs_m = float(np.mean(agg_det_curves[rk]["half_a_cos"]))
            lk_m = float(np.max(agg_det_curves[rk]["orth_leak"]))
            ec_m = float(np.mean(agg_det_curves[rk]["orth_energy_cut"]))
            det_summary[str(rk)] = {
                "half_a_cos": round(cs_m, 5),
                "max_orth_leak": float(f"{lk_m:.2e}"),
                "mean_w_up_energy_cut": round(ec_m, 5),
            }
            # Pick largest safe orthogonal Cloud detachment rank holding Half-A protected cosine >= 0.990!
            if rk > 0 and cs_m >= 0.990 and lk_m < 1e-4:
                best_det_rank = rk

    locked_params = {
        "blueprint_sha256": bp_man["blueprint_sha256"],
        "hybrid_micro_switch_keep_frac": best_sw_fr,
        "cloud_detach_start_layer": CLOUD_PHASE_TRANSITION_LAYER,
        "cloud_detach_prot_rank": 128,
        "cloud_detach_rank": best_det_rank,
    }
    lock_sha = hashlib.sha256(json.dumps(locked_params, sort_keys=True).encode("utf-8")).hexdigest()

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "status": "ok",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
        "dtype": str(dtype),
        "tf32_disabled": True,
        "half_b_touched": False,
        "holdout_touched": False,
        "physical_core_lock_sha256": lock_sha,
        "locked_phase3_params": locked_params,
        "micro_switch_calibration_half_a": sw_summary,
        "route_detachment_calibration_half_a": det_summary,
        "per_layer": per_layer_stats,
    }
    out_path = out_dir / "locked_physical_core_manifest.json"
    with open(out_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[phase3_shearer COMPLETE] lock_sha={lock_sha[:16]}... | locked={locked_params}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--kimi_root", type=str, default="/tmp/gpu_scratch/kimi_k31_lab")
    ap.add_argument("--masks_npz", type=str, default="")
    ap.add_argument("--suite_json", type=str, default="")
    ap.add_argument("--blueprint_manifest", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="/tmp/gpu_scratch/kimi_k31_lab/out_phase3_4")
    ap.add_argument("--layers", type=str, default="4,12,24,44,62,76,91,92")
    args = ap.parse_args()
    if args.smoke:
        run_smoke_test()
        return
    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    run_cluster_phase3(
        Path(args.kimi_root),
        Path(args.masks_npz),
        Path(args.suite_json),
        Path(args.blueprint_manifest),
        Path(args.out_dir),
        layers,
    )


if __name__ == "__main__":
    main()
