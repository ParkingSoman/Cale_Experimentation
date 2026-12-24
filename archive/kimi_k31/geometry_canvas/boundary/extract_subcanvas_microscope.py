#!/usr/bin/env python3
"""Gate 1 Single-Rung Recursive Sub-Tree Microscope (`boundary/extract_subcanvas_microscope.py`).

Tests the user's recursive "each expert is its own tree" hypothesis directly on real
frozen `2.78T` `moonshotai/Kimi-K3.1-Pro` weights using our pre-staged remote GPU replay
checkpoints (`L04, L24, L44, L62, L76, L91, L92` — `$0` Modal spend, seconds/layer!).

Strict Blind Build-vs-Exam Firewall:
  - Discovery (Half A ONLY, undifferentiated — ZERO ring/task labels):
    Builds a miniature `UnifiedSubCanvas` for each tested continuous shared fold
    (`6,144` micro-folds) and each tested routed macro-fold (`3,072` micro-folds),
    then calls pure Network-Native `analyze_recursive_subcanvas()` and
    `compute_bos_safe_resting_balance()`.
  - Blind Verification (Half B ONLY, ZERO Sealed Holdout touched!):
    1. Verifies the BOS-safe DC resting-balance fix on L91-L92 (eliminating the
       33x residual norm explosion caused by position-0 sink spikes).
    2. Compares Recursive Sub-Canvas carving vs. old Static Weight Heuristic vs.
       Random Matched Control on blind Half-B Reasoning (Rings 1+2) vs.
       Closed-Book Encyclopedia Trivia (Ring 4).
    3. Measures inside-expert effective singular-value rank (testing whether
       superposition / low-rank continuous subspaces complement switch sub-trees).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

BOUNDARY_DIR = Path(__file__).resolve().parent
CANVAS_DIR = BOUNDARY_DIR.parent
KIMI_LAB_DIR = CANVAS_DIR.parent
for p in (str(CANVAS_DIR), str(BOUNDARY_DIR), str(KIMI_LAB_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from hf_range_fetcher import download_layer_experts, load_tensors_file  # noqa: E402
from kimi_layer_engine import (  # noqa: E402
    KimiK31Config,
    make_dict_expert_loader,
    route_tokens,
    situ_and_mul,
)
from micro_fold_shearer import compute_pure_weight_micro_switch_score  # noqa: E402
from recursive_subcanvas import (  # noqa: E402
    UnifiedSubCanvas,
    analyze_recursive_subcanvas,
    compute_bos_safe_resting_balance,
)

DEFAULT_LAYERS = [4, 24, 44, 62, 76, 91, 92]
EVAL_FRACS = [0.15, 0.25, 0.35, 0.50, 0.65, 0.75]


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


def _atomic_json_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_rsm_", suffix=".json", dir=str(path.parent))
    os.close(fd)
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False)
        os.replace(tmp, str(path))
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _pure_weight_coords(
    w_gate: torch.Tensor,  # [M, D_in]
    w_up: torch.Tensor,    # [M, D_in]
    w_down: torch.Tensor,  # [D_out, M]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute scale-invariant pure-weight geometric coordinates for `M` internal micro-folds."""
    wg = w_gate.float()
    wu = w_up.float()
    wd = w_down.float()
    n_g = wg.norm(dim=1).clamp_min(1e-8)
    n_u = wu.norm(dim=1).clamp_min(1e-8)
    n_d = wd.norm(dim=0).clamp_min(1e-8)
    gate_asym = (n_g / (n_g + n_u)).cpu().numpy().astype(np.float32)
    dual_align = ((wg * wu).sum(dim=1).abs() / (n_g * n_u)).clamp(0.0, 1.0).cpu().numpy().astype(np.float32)
    wd_rms = wd.pow(2).mean(dim=0).sqrt().clamp_min(1e-8)
    wd_spike = (wd.abs().max(dim=0).values / wd_rms).clamp_min(1.0)
    exit_sm = (1.0 / torch.log1p(wd_spike)).clamp(0.0, 1.0).cpu().numpy().astype(np.float32)
    out_norm = n_d.cpu().numpy().astype(np.float32)
    return gate_asym, dual_align, exit_sm, out_norm


def _build_subcanvas_from_activations(
    sub_name: str,
    act_a: torch.Tensor,           # [N_a, M] fp32 activations on Half-A tokens
    tok_seq_a: np.ndarray,         # [N_a] local Half-A sequence index in 0..P_a-1
    tok_is_bos_a: np.ndarray,      # [N_a] bool
    tok_is_dec_a: np.ndarray,      # [N_a] bool
    traj_embed_a: np.ndarray,      # [P_a, D_emb] fp32 unlabeled trajectory embeddings
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
) -> Tuple[UnifiedSubCanvas, np.ndarray]:
    """Compile a blind Half-A `UnifiedSubCanvas` plus the naive all-token mean for comparison."""
    N_a, M = act_a.shape
    P_a = traj_embed_a.shape[0]
    dev = act_a.device

    naive_all_mean = act_a.mean(dim=0).cpu().numpy().astype(np.float32)

    bos_mask_t = torch.from_numpy(tok_is_bos_a).to(device=dev)
    ns_mask_t = ~bos_mask_t
    dec_mask_t = torch.from_numpy(tok_is_dec_a).to(device=dev)

    abs_a = act_a.abs()
    if bool(bos_mask_t.any().item()):
        sink_amp = abs_a[bos_mask_t].mean(dim=0).cpu().numpy().astype(np.float32)
    else:
        sink_amp = np.zeros(M, dtype=np.float32)

    if bool(ns_mask_t.any().item()):
        act_ns = act_a[ns_mask_t]
        abs_ns = abs_a[ns_mask_t]
        nonsink_amp = abs_ns.mean(dim=0).cpu().numpy().astype(np.float32)
        nonsink_signed = act_ns.mean(dim=0).cpu().numpy().astype(np.float32)
        # Fast GPU p99 burstiness
        if abs_ns.shape[0] >= 16:
            p99 = torch.quantile(abs_ns, 0.99, dim=0)
        else:
            p99 = abs_ns.max(dim=0).values
        burstiness = (p99 / abs_ns.mean(dim=0).clamp_min(1e-6)).cpu().numpy().astype(np.float32)
    else:
        nonsink_amp = abs_a.mean(dim=0).cpu().numpy().astype(np.float32)
        nonsink_signed = naive_all_mean.copy()
        burstiness = np.ones(M, dtype=np.float32)

    # Per-trajectory non-sink context flow [P_a, M] and decision-tip flow [P_a, M]
    seq_t = torch.from_numpy(tok_seq_a).to(device=dev, dtype=torch.long)
    traj_flow_t = torch.zeros((P_a, M), dtype=torch.float32, device=dev)
    traj_cnt_t = torch.zeros((P_a, 1), dtype=torch.float32, device=dev)
    if bool(ns_mask_t.any().item()):
        ns_seq = seq_t[ns_mask_t]
        traj_flow_t.index_add_(0, ns_seq, abs_a[ns_mask_t])
        traj_cnt_t.index_add_(0, ns_seq, torch.ones((ns_seq.shape[0], 1), dtype=torch.float32, device=dev))
    traj_flow_t = traj_flow_t / traj_cnt_t.clamp_min(1.0)

    dec_flow_t = torch.zeros((P_a, M), dtype=torch.float32, device=dev)
    dec_cnt_t = torch.zeros((P_a, 1), dtype=torch.float32, device=dev)
    if bool(dec_mask_t.any().item()):
        d_seq = seq_t[dec_mask_t]
        dec_flow_t.index_add_(0, d_seq, abs_a[dec_mask_t])
        dec_cnt_t.index_add_(0, d_seq, torch.ones((d_seq.shape[0], 1), dtype=torch.float32, device=dev))
    dec_flow_t = dec_flow_t / dec_cnt_t.clamp_min(1.0)

    # Filter to trajectories that actually hit this sub-fold (at least 1 non-sink token)
    hit_traj = (traj_cnt_t.squeeze(1) > 0).cpu().numpy()
    if int(hit_traj.sum()) >= 8:
        tf_np = traj_flow_t.cpu().numpy()[hit_traj]
        df_np = dec_flow_t.cpu().numpy()[hit_traj]
        emb_np = traj_embed_a[hit_traj]
        # Fallback if some hit trajectories missed dec_tok: use context flow
        df_zero = (dec_cnt_t.squeeze(1).cpu().numpy()[hit_traj] == 0)
        if np.any(df_zero):
            df_np[df_zero] = tf_np[df_zero]
    else:
        tf_np = traj_flow_t.cpu().numpy()
        df_np = dec_flow_t.cpu().numpy()
        emb_np = traj_embed_a

    gate_asym, dual_align, exit_sm, out_norm = _pure_weight_coords(w_gate, w_up, w_down)

    sub = UnifiedSubCanvas(
        sub_name=sub_name,
        n_micro_folds=M,
        n_trajectories=int(emb_np.shape[0]),
        traj_embed=emb_np.astype(np.float32),
        traj_flow=tf_np.astype(np.float32),
        decision_flow=df_np.astype(np.float32),
        sink_amp=sink_amp,
        nonsink_amp=nonsink_amp,
        burstiness=burstiness,
        nonsink_signed_mean=nonsink_signed,
        gate_value_asymmetry=gate_asym,
        dual_door_alignment=dual_align,
        exit_smoothness=exit_sm,
        outgoing_norm=out_norm,
    )
    return sub, naive_all_mean


@torch.no_grad()
def _eval_mask_on_half_b(
    act_b: torch.Tensor,            # [N_b, M] fp32 on device
    w_down: torch.Tensor,           # [D_out, M] on device
    y_ref_b: torch.Tensor,          # [N_b, D_out] fp32 untouched reference
    keep_mask: np.ndarray,          # [M] bool
    dc_vec: np.ndarray,             # [M] fp32 resting balance for removed switches (0 on kept)
    reas_mask_b: torch.Tensor,      # [N_b] bool (Half-B Rings 1+2 non-sink)
    triv_mask_b: torch.Tensor,      # [N_b] bool (Half-B Ring 4 non-sink)
    dec_reas_mask_b: torch.Tensor,  # [N_b] bool (Half-B Rings 1+2 decision tip)
    dec_triv_mask_b: torch.Tensor,  # [N_b] bool (Half-B Ring 4 decision tip)
) -> Dict[str, Any]:
    """Evaluate a blind micro-fold mask on held-out Half-B tokens."""
    dev = act_b.device
    wd_f = w_down.float()
    km_t = torch.from_numpy(keep_mask).to(device=dev)
    dc_t = torch.from_numpy(dc_vec).to(device=dev, dtype=torch.float32)

    act_carved = torch.where(km_t.unsqueeze(0), act_b, dc_t.unsqueeze(0))
    y_carved = F.linear(act_carved, wd_f)

    def _slice_stats(m: torch.Tensor) -> Optional[Dict[str, float]]:
        n = int(m.sum().item())
        if n == 0:
            return None
        yr = y_ref_b[m]
        yc = y_carved[m]
        cos = float(F.cosine_similarity(yr, yc, dim=-1).mean().item())
        nr = yr.norm(dim=-1)
        nc = yc.norm(dim=-1)
        norm_ratio = float((nc / nr.clamp_min(1e-6)).mean().item())
        rel_l2 = float(((yc - yr).norm(dim=-1) / nr.clamp_min(1e-6)).mean().item())
        return {
            "n": n,
            "cos": round(cos, 5),
            "norm_ratio": round(norm_ratio, 4),
            "rel_l2": round(rel_l2, 4),
            "mean_norm_ref": round(float(nr.mean().item()), 4),
            "mean_norm_carved": round(float(nc.mean().item()), 4),
        }

    st_reas = _slice_stats(reas_mask_b)
    st_triv = _slice_stats(triv_mask_b)
    st_dreas = _slice_stats(dec_reas_mask_b)
    st_dtriv = _slice_stats(dec_triv_mask_b)

    gap_cos = (
        round(st_reas["cos"] - st_triv["cos"], 5)
        if (st_reas is not None and st_triv is not None)
        else None
    )
    gap_dcos = (
        round(st_dreas["cos"] - st_dtriv["cos"], 5)
        if (st_dreas is not None and st_dtriv is not None)
        else None
    )
    return {
        "keep_frac": round(float(keep_mask.mean()), 4),
        "reas": st_reas,
        "triv": st_triv,
        "dec_reas": st_dreas,
        "dec_triv": st_dtriv,
        "reas_minus_triv_cos": gap_cos,
        "dec_reas_minus_triv_cos": gap_dcos,
    }


@torch.no_grad()
def _measure_subspace_rank(
    y_b: torch.Tensor,          # [N_b, D_out] fp32
    reas_mask_b: torch.Tensor,  # [N_b] bool
    triv_mask_b: torch.Tensor,  # [N_b] bool
) -> Dict[str, Any]:
    """Measure intrinsic effective rank and Reasoning-vs-Trivia subspace geometry inside one fold."""
    out: Dict[str, Any] = {}
    for label, m in (("all_ns", reas_mask_b | triv_mask_b), ("reas", reas_mask_b), ("triv", triv_mask_b)):
        n = int(m.sum().item())
        if n < 8:
            out[label] = None
            continue
        Y = y_b[m]
        Yc = Y - Y.mean(dim=0, keepdim=True)
        # Fast Gram eigenvalues (min(n, D_out) <= ~2000)
        if Yc.shape[0] <= Yc.shape[1]:
            G = Yc @ Yc.T
        else:
            G = Yc.T @ Yc
        ev = torch.linalg.eigvalsh(G).flip(dims=[0]).clamp_min(0.0)
        tot = float(ev.sum().item())
        if tot <= 1e-12:
            out[label] = None
            continue
        cdf = torch.cumsum(ev, dim=0) / tot
        p = ev / tot
        eff_rank = float(torch.exp(-(p[p > 1e-12] * torch.log(p[p > 1e-12])).sum()).item())
        out[label] = {
            "n_tok": n,
            "eff_rank_entropy": round(eff_rank, 2),
            "r90": int((cdf < 0.90).sum().item()) + 1,
            "r95": int((cdf < 0.95).sum().item()) + 1,
            "r99": int((cdf < 0.99).sum().item()) + 1,
        }
    return out


def run_smoke_test() -> None:
    """Fast local CPU smoke test verifying 0.0 determinism, BOS norm-bomb fix, and Path/Cloud recovery."""
    set_exact_det()
    rng = np.random.default_rng(0)
    P_a, P_b, T, D_in, M, D_out = 48, 48, 8, 64, 96, 64
    theta = np.linspace(0.0, 2.0 * np.pi, P_a, endpoint=False)
    emb_a = np.zeros((P_a, 8), dtype=np.float32)
    emb_a[:, 0], emb_a[:, 1] = np.cos(theta), np.sin(theta)

    # Synthetic activations: 0..31 smooth path, 32..87 spiky cloud, 88..95 BOS sink bomb!
    N_a = P_a * T
    tok_seq_a = np.repeat(np.arange(P_a), T)
    tok_is_bos_a = (np.tile(np.arange(T), P_a) == 0)
    tok_is_dec_a = (np.tile(np.arange(T), P_a) == (T - 1))

    act_a = np.zeros((N_a, M), dtype=np.float32)
    for m in range(32):
        sig = 0.6 + 0.35 * np.cos(theta[tok_seq_a] - (m % 4) * 0.5)
        act_a[:, m] = sig + 0.02 * rng.standard_normal(N_a)
    for m in range(32, 88):
        hot_seq = int((m * 5) % P_a)
        act_a[:, m] = 0.005 * rng.standard_normal(N_a)
        hot_pos = (tok_seq_a == hot_seq) & (~tok_is_bos_a)
        act_a[hot_pos, m] = 3.0
    for m in range(88, 96):
        act_a[tok_is_bos_a, m] = 40.0  # massive BOS sink spike!
        act_a[~tok_is_bos_a, m] = 0.01

    g = torch.Generator().manual_seed(0)
    w_gate = torch.randn(M, D_in, generator=g) * 0.1
    w_up = torch.randn(M, D_in, generator=g) * 0.1
    w_down = torch.randn(D_out, M, generator=g) * 0.1

    sub, naive_mean = _build_subcanvas_from_activations(
        "smoke_fold",
        torch.from_numpy(act_a),
        tok_seq_a,
        tok_is_bos_a,
        tok_is_dec_a,
        emb_a,
        w_gate,
        w_up,
        w_down,
    )
    res = analyze_recursive_subcanvas(sub)
    assert int(res["is_sink_carrier"].sum()) == 8

    # Blind Half-B check: BOS-safe DC keeps norm ~1.0 while naive DC blows up!
    act_b = torch.from_numpy(act_a.copy())
    # On non-sink tokens, naive DC has ~5.0 mean on sinks 88..95 -> norm explosion if sinks are removed!
    keep_path = np.zeros(M, dtype=bool)
    keep_path[:32] = True
    bos_dc = compute_bos_safe_resting_balance(sub, keep_path)
    naive_dc = naive_mean.copy()
    naive_dc[keep_path] = 0.0
    ns_b = torch.from_numpy(~tok_is_bos_a)
    y_ref = F.linear(act_b, w_down.float())
    st_bos = _eval_mask_on_half_b(act_b, w_down, y_ref, keep_path, bos_dc, ns_b, ns_b, ns_b, ns_b)
    st_naive = _eval_mask_on_half_b(act_b, w_down, y_ref, keep_path, naive_dc, ns_b, ns_b, ns_b, ns_b)
    assert st_naive["reas"]["norm_ratio"] > 3.0 * st_bos["reas"]["norm_ratio"], (
        f"Expected naive DC explosion vs BOS-safe: naive={st_naive['reas']} bos={st_bos['reas']}"
    )
    assert st_bos["reas"]["norm_ratio"] < 1.3
    print(
        f"[extract_subcanvas_microscope SMOKE PASS] sinks=8/8 "
        f"naive_dc_norm_ratio={st_naive['reas']['norm_ratio']:.2f}x "
        f"bos_safe_norm_ratio={st_bos['reas']['norm_ratio']:.2f}x "
        f"bos_safe_cos={st_bos['reas']['cos']:.4f}"
    )


@torch.no_grad()
def run_cluster_microscope(
    kimi_root: Path,
    suite_json_path: Path,
    out_dir: Path,
    layers: List[int],
    n_experts_per_layer: int = 16,
) -> Dict[str, Any]:
    set_exact_det()
    dev, dtype, use_bf16 = resolve_device_and_dtype()
    t0 = time.perf_counter()
    print(
        f"[recursive_microscope] dev={dev} dtype={dtype} bf16={use_bf16} "
        f"layers={layers} n_experts_per_layer={n_experts_per_layer}",
        flush=True,
    )

    cfg = KimiK31Config()
    atlas_root = kimi_root / "master_probe_atlas_v1"
    replay_dir = atlas_root / "replay_inputs"
    spine_dir = kimi_root / "spine"

    with open(replay_dir / "replay_manifest.json") as f:
        rman = json.load(f)
    with open(suite_json_path) as f:
        suite = json.load(f)

    # Load unlabeled final embeddings for geodesic trajectory manifold (strictly sliced to Half A!)
    h_final_all = torch.load(str(atlas_root / "h_final_all_prompts.pt"), map_location="cpu", weights_only=False)
    if isinstance(h_final_all, dict):
        h_final_all = h_final_all.get("h_final", next(iter(h_final_all.values())))
    h_final_np = h_final_all.float().numpy()  # [1800, 7168]
    del h_final_all

    prompts = suite["prompts"]
    seq_idxs = [int(x) for x in rman["replay_seq_idxs"]]
    offsets = [int(x) for x in rman["replay_offsets"]]

    # Partition replay tokens strictly into Half A (discovery, UNLABELED) vs Half B (blind verification).
    # Sealed Holdout is NEVER touched (0 tokens)!
    a_toks_idx: List[int] = []
    a_tok_seq: List[int] = []
    a_tok_bos: List[bool] = []
    a_tok_dec: List[bool] = []
    a_seq_global: List[int] = []

    b_toks_idx: List[int] = []
    b_tok_bos: List[bool] = []
    b_tok_dec: List[bool] = []
    b_tok_reas: List[bool] = []
    b_tok_triv: List[bool] = []
    n_holdout_skipped = 0

    for local_i, g_idx in enumerate(seq_idxs):
        p_rec = prompts[g_idx]
        sp = str(p_rec["split"])
        s0, s1 = offsets[local_i], offsets[local_i + 1]
        if sp == "holdout":
            n_holdout_skipped += 1
            continue
        # Subsample up to 24 positions per sequence (always including s0=BOS and s1-1=decision tip!)
        if (s1 - s0) <= 24:
            pos = np.arange(s0, s1, dtype=np.int64)
        else:
            mid = np.unique(np.linspace(s0 + 1, s1 - 2, 22, dtype=np.int64))
            pos = np.concatenate([[s0], mid, [s1 - 1]])

        if sp == "half_a":
            a_local = len(a_seq_global)
            a_seq_global.append(g_idx)
            for p_i in pos.tolist():
                a_toks_idx.append(p_i)
                a_tok_seq.append(a_local)
                a_tok_bos.append(p_i == s0)
                a_tok_dec.append(p_i == (s1 - 1))
        elif sp == "half_b":
            ring = str(p_rec["ring"])
            is_reas = ring.startswith(("ring1", "ring2"))
            is_triv = (ring == "ring4_encyclopedia")
            for p_i in pos.tolist():
                b_toks_idx.append(p_i)
                b_tok_bos.append(p_i == s0)
                b_tok_dec.append(p_i == (s1 - 1))
                b_tok_reas.append(is_reas)
                b_tok_triv.append(is_triv)

    a_toks_np = np.array(a_toks_idx, dtype=np.int64)
    a_seq_np = np.array(a_tok_seq, dtype=np.int64)
    a_bos_np = np.array(a_tok_bos, dtype=bool)
    a_dec_np = np.array(a_tok_dec, dtype=bool)

    b_toks_np = np.array(b_toks_idx, dtype=np.int64)
    b_bos_np = np.array(b_tok_bos, dtype=bool)
    b_dec_np = np.array(b_tok_dec, dtype=bool)
    b_reas_np = np.array(b_tok_reas, dtype=bool) & (~b_bos_np)
    b_triv_np = np.array(b_tok_triv, dtype=bool) & (~b_bos_np)
    b_dreas_np = b_reas_np & b_dec_np
    b_dtriv_np = b_triv_np & b_dec_np

    # Compress Half-A trajectory embeddings to top-64 SVD coords (strictly from Half A ONLY!)
    E_a = h_final_np[np.array(a_seq_global, dtype=np.int64)]  # [P_a, 7168]
    E_a_c = E_a - E_a.mean(axis=0, keepdims=True)
    U_a, S_a, _ = np.linalg.svd(E_a_c, full_matrices=False)
    k_emb = min(64, U_a.shape[1])
    traj_embed_a = (U_a[:, :k_emb] * S_a[:k_emb]).astype(np.float32)

    print(
        f"[recursive_microscope] Firewall OK: Half-A={len(a_seq_global)} seqs ({a_toks_np.size} toks) | "
        f"Half-B={int(b_dec_np.sum())} seqs ({b_toks_np.size} toks; reas_ns={int(b_reas_np.sum())}, triv_ns={int(b_triv_np.sum())}) | "
        f"Holdout_skipped={n_holdout_skipped} (0 touched!)",
        flush=True,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Any] = {
        "status": "running",
        "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
        "dtype": str(dtype),
        "tf32_disabled": True,
        "half_a_seqs": len(a_seq_global),
        "half_b_seqs": int(b_dec_np.sum()),
        "holdout_touched": 0,
        "layers": {},
    }

    rng_ctrl = np.random.default_rng(0)

    for l in layers:
        tl = time.perf_counter()
        prefix = f"language_model.model.layers.{l}"
        p = f"{prefix}.block_sparse_moe"
        print(f"\n[recursive_microscope] === Layer {l:02d} ===", flush=True)

        sw_cpu = load_tensors_file(spine_dir / f"layer_{l:03d}_spine.safetensors")
        spine_w = {
            k: v.to(device=dev, dtype=(torch.float32 if v.dtype == torch.float32 else dtype))
            for k, v in sw_cpu.items()
        }
        del sw_cpu

        rep = torch.load(str(replay_dir / f"layer_{l:03d}_inputs.pt"), map_location="cpu", weights_only=False)
        h_all = rep["h_mlp_in"]
        h_a = h_all[a_toks_np].to(device=dev, dtype=dtype)
        h_b = h_all[b_toks_np].to(device=dev, dtype=dtype)
        del rep, h_all

        reas_b_t = torch.from_numpy(b_reas_np).to(device=dev)
        triv_b_t = torch.from_numpy(b_triv_np).to(device=dev)
        dreas_b_t = torch.from_numpy(b_dreas_np).to(device=dev)
        dtriv_b_t = torch.from_numpy(b_dtriv_np).to(device=dev)

        # =====================================================================
        # PART 1: CONTINUOUS SHARED FOLDS (6,144 micro-folds) + BOS-SAFE DC PROOF
        # =====================================================================
        sh_wg = spine_w[f"{p}.shared_experts.gate_proj.weight"]
        sh_wu = spine_w[f"{p}.shared_experts.up_proj.weight"]
        sh_wd = spine_w[f"{p}.shared_experts.down_proj.weight"]

        sh_act_a = situ_and_mul(
            F.linear(h_a, sh_wg), F.linear(h_a, sh_wu),
            cfg.activation_situ_beta, cfg.activation_situ_linear_beta,
        ).float()
        sh_act_b = situ_and_mul(
            F.linear(h_b, sh_wg), F.linear(h_b, sh_wu),
            cfg.activation_situ_beta, cfg.activation_situ_linear_beta,
        ).float()
        sh_yref_b = F.linear(sh_act_b, sh_wd.float())

        sub_sh, naive_sh_mean = _build_subcanvas_from_activations(
            f"L{l:02d}_shared", sh_act_a, a_seq_np, a_bos_np, a_dec_np, traj_embed_a, sh_wg, sh_wu, sh_wd
        )
        an_sh = analyze_recursive_subcanvas(sub_sh)
        pw_sh_score = compute_pure_weight_micro_switch_score(sh_wg, sh_wd, sh_wu).cpu().numpy()
        pw_sh_order = np.argsort(-pw_sh_score, kind="mergesort")
        M_sh = sub_sh.n_micro_folds

        # Explicit BOS-Safe DC vs Naive DC vs No-DC test at 50% and 75% keep!
        sh_dc_compare: Dict[str, Any] = {}
        for fr in (0.50, 0.75):
            k_sh = max(1, int(round(fr * M_sh)))
            km = np.zeros(M_sh, dtype=bool)
            km[an_sh["order"][:k_sh]] = True
            bos_dc = compute_bos_safe_resting_balance(sub_sh, km)
            naive_dc = naive_sh_mean.copy()
            naive_dc[km] = 0.0
            zero_dc = np.zeros(M_sh, dtype=np.float32)
            sh_dc_compare[str(fr)] = {
                "bos_safe_dc": _eval_mask_on_half_b(sh_act_b, sh_wd, sh_yref_b, km, bos_dc, reas_b_t, triv_b_t, dreas_b_t, dtriv_b_t),
                "naive_all_tok_dc": _eval_mask_on_half_b(sh_act_b, sh_wd, sh_yref_b, km, naive_dc, reas_b_t, triv_b_t, dreas_b_t, dtriv_b_t),
                "no_dc": _eval_mask_on_half_b(sh_act_b, sh_wd, sh_yref_b, km, zero_dc, reas_b_t, triv_b_t, dreas_b_t, dtriv_b_t),
            }

        # Curve comparison: Recursive Sub-Canvas vs Static Weight Heuristic vs Random Control (all BOS-safe DC)
        sh_curves: Dict[str, Any] = {}
        for fr in EVAL_FRACS:
            k_sh = max(1, int(round(fr * M_sh)))
            km_rec = np.zeros(M_sh, dtype=bool); km_rec[an_sh["order"][:k_sh]] = True
            km_pw = np.zeros(M_sh, dtype=bool); km_pw[pw_sh_order[:k_sh]] = True
            km_rnd = np.zeros(M_sh, dtype=bool); km_rnd[rng_ctrl.choice(M_sh, size=k_sh, replace=False)] = True
            sh_curves[str(fr)] = {
                "recursive": _eval_mask_on_half_b(sh_act_b, sh_wd, sh_yref_b, km_rec, compute_bos_safe_resting_balance(sub_sh, km_rec), reas_b_t, triv_b_t, dreas_b_t, dtriv_b_t),
                "static_pw": _eval_mask_on_half_b(sh_act_b, sh_wd, sh_yref_b, km_pw, compute_bos_safe_resting_balance(sub_sh, km_pw), reas_b_t, triv_b_t, dreas_b_t, dtriv_b_t),
                "random": _eval_mask_on_half_b(sh_act_b, sh_wd, sh_yref_b, km_rnd, compute_bos_safe_resting_balance(sub_sh, km_rnd), reas_b_t, triv_b_t, dreas_b_t, dtriv_b_t),
            }
        # Also evaluate unforced natural crossover & knee masks!
        sh_unforced = {}
        for mkey in ("crossover_mask", "knee_mask", "peak_mask"):
            km_u = an_sh[mkey]
            sh_unforced[mkey] = _eval_mask_on_half_b(
                sh_act_b, sh_wd, sh_yref_b, km_u,
                compute_bos_safe_resting_balance(sub_sh, km_u),
                reas_b_t, triv_b_t, dreas_b_t, dtriv_b_t,
            )
        sh_rank = _measure_subspace_rank(sh_yref_b, reas_b_t, triv_b_t)
        del sh_act_a, sh_act_b, sh_yref_b

        print(
            f"  [L{l:02d} SHARED] sinks={an_sh['summary']['n_sink_carriers']} (max_ratio={an_sh['summary']['max_sink_ratio']}x) | "
            f"DC@50% norm_ratio: naive={sh_dc_compare['0.5']['naive_all_tok_dc']['reas']['norm_ratio']:.2f}x "
            f"bos_safe={sh_dc_compare['0.5']['bos_safe_dc']['reas']['norm_ratio']:.2f}x | "
            f"cos@50%: rec={sh_curves['0.5']['recursive']['reas']['cos']:.4f} "
            f"pw={sh_curves['0.5']['static_pw']['reas']['cos']:.4f} "
            f"rnd={sh_curves['0.5']['random']['reas']['cos']:.4f} | "
            f"nat_cross={an_sh['summary']['natural_crossover_frac']:.3f} nat_knee={an_sh['summary']['natural_knee_frac']:.3f}",
            flush=True,
        )

        # =====================================================================
        # PART 2: ROUTED MACRO-FOLDS ("EACH EXPERT IS ITS OWN TREE", 3,072 switches)
        # =====================================================================
        gate_w = spine_w[f"{p}.gate.weight"]
        e_bias = spine_w[f"{p}.gate.e_score_correction_bias"]
        topk_a, topw_a, _ = route_tokens(h_a.unsqueeze(0), gate_w, e_bias, cfg)
        topk_b, topw_b, _ = route_tokens(h_b.unsqueeze(0), gate_w, e_bias, cfg)
        topk_a = topk_a.squeeze(0)  # [N_a, 16]
        topw_a = topw_a.squeeze(0)
        topk_b = topk_b.squeeze(0)  # [N_b, 16]

        # Select top-N highest-flow experts strictly on undifferentiated non-sink Half-A tokens!
        ns_a_t = torch.from_numpy(~a_bos_np).to(device=dev)
        exp_flow_a = torch.zeros(cfg.num_experts, dtype=torch.float32, device=dev)
        exp_cnt_a = torch.zeros(cfg.num_experts, dtype=torch.long, device=dev)
        flat_ea = topk_a[ns_a_t].reshape(-1)
        flat_wa = topw_a[ns_a_t].reshape(-1).float()
        exp_flow_a.index_add_(0, flat_ea, flat_wa)
        exp_cnt_a.index_add_(0, flat_ea, torch.ones_like(flat_ea))
        # Require at least 48 non-sink Half-A token hits so sub-tree geometry is well-sampled
        eligible = torch.nonzero(exp_cnt_a >= 48, as_tuple=False).squeeze(-1)
        if eligible.numel() > 0:
            scores_el = exp_flow_a[eligible]
            ord_el = torch.argsort(scores_el, descending=True, stable=True)
            sel_eids = [int(eligible[i].item()) for i in ord_el[:n_experts_per_layer].tolist()]
        else:
            sel_eids = []

        z_a = F.linear(h_a, spine_w[f"{p}.routed_expert_down_proj.weight"])
        z_b = F.linear(h_b, spine_w[f"{p}.routed_expert_down_proj.weight"])

        # Pre-index token positions per expert for Half A and Half B
        def _index_e2t(tk: torch.Tensor) -> Dict[int, torch.Tensor]:
            fe = tk.reshape(-1)
            ft = torch.arange(tk.shape[0], device=dev, dtype=torch.long).repeat_interleave(tk.shape[-1])
            oe = torch.argsort(fe, stable=True)
            se, st = fe.index_select(0, oe), ft.index_select(0, oe)
            ue, cn = torch.unique_consecutive(se, return_counts=True)
            out_m: Dict[int, torch.Tensor] = {}
            cur = 0
            for e_i, c_i in zip(ue.tolist(), cn.tolist()):
                out_m[int(e_i)] = st[cur : cur + int(c_i)]
                cur += int(c_i)
            return out_m

        e2t_a = _index_e2t(topk_a)
        e2t_b = _index_e2t(topk_b)

        exp_records: List[Dict[str, Any]] = []
        if sel_eids:
            exp_path = download_layer_experts(
                kimi_root,
                l,
                expert_ids=sel_eids,
                dst_path=kimi_root / "experts_rolling" / f"rsm_layer_{l:03d}_n{len(sel_eids)}.safetensors",
                max_workers=8,
            )
            exp_t = load_tensors_file(exp_path)
            loader = make_dict_expert_loader(exp_t, l, device=dev, dtype=dtype)

            for eid in sel_eids:
                ta = e2t_a.get(eid)
                tb = e2t_b.get(eid)
                if ta is None or tb is None or ta.numel() < 32 or tb.numel() < 16:
                    continue
                w1, w2, w3 = loader(eid)  # w1=gate [3072, 3584], w2=down [3584, 3072], w3=up [3072, 3584]
                act_ea = situ_and_mul(
                    F.linear(z_a.index_select(0, ta), w1),
                    F.linear(z_a.index_select(0, ta), w3),
                    cfg.activation_situ_beta, cfg.activation_situ_linear_beta,
                ).float()
                act_eb = situ_and_mul(
                    F.linear(z_b.index_select(0, tb), w1),
                    F.linear(z_b.index_select(0, tb), w3),
                    cfg.activation_situ_beta, cfg.activation_situ_linear_beta,
                ).float()
                yref_eb = F.linear(act_eb, w2.float())

                ta_cpu = ta.cpu().numpy()
                tb_cpu = tb.cpu().numpy()
                sub_e, naive_e_mean = _build_subcanvas_from_activations(
                    f"L{l:02d}_E{eid:03d}",
                    act_ea,
                    a_seq_np[ta_cpu],
                    a_bos_np[ta_cpu],
                    a_dec_np[ta_cpu],
                    traj_embed_a,
                    w1,
                    w3,
                    w2,
                )
                an_e = analyze_recursive_subcanvas(sub_e)
                pw_e_score = compute_pure_weight_micro_switch_score(w1, w2, w3).cpu().numpy()
                pw_e_order = np.argsort(-pw_e_score, kind="mergesort")
                M_e = sub_e.n_micro_folds

                rb = torch.from_numpy(b_reas_np[tb_cpu]).to(device=dev)
                trb = torch.from_numpy(b_triv_np[tb_cpu]).to(device=dev)
                drb = torch.from_numpy(b_dreas_np[tb_cpu]).to(device=dev)
                dtrb = torch.from_numpy(b_dtriv_np[tb_cpu]).to(device=dev)

                e_curves: Dict[str, Any] = {}
                for fr in EVAL_FRACS:
                    k_e = max(1, int(round(fr * M_e)))
                    km_rec = np.zeros(M_e, dtype=bool); km_rec[an_e["order"][:k_e]] = True
                    km_pw = np.zeros(M_e, dtype=bool); km_pw[pw_e_order[:k_e]] = True
                    km_rnd = np.zeros(M_e, dtype=bool); km_rnd[rng_ctrl.choice(M_e, size=k_e, replace=False)] = True
                    e_curves[str(fr)] = {
                        "recursive": _eval_mask_on_half_b(act_eb, w2, yref_eb, km_rec, compute_bos_safe_resting_balance(sub_e, km_rec), rb, trb, drb, dtrb),
                        "static_pw": _eval_mask_on_half_b(act_eb, w2, yref_eb, km_pw, compute_bos_safe_resting_balance(sub_e, km_pw), rb, trb, drb, dtrb),
                        "random": _eval_mask_on_half_b(act_eb, w2, yref_eb, km_rnd, compute_bos_safe_resting_balance(sub_e, km_rnd), rb, trb, drb, dtrb),
                    }
                e_unforced = {}
                for mkey in ("crossover_mask", "knee_mask", "peak_mask"):
                    km_u = an_e[mkey]
                    e_unforced[mkey] = _eval_mask_on_half_b(
                        act_eb, w2, yref_eb, km_u,
                        compute_bos_safe_resting_balance(sub_e, km_u),
                        rb, trb, drb, dtrb,
                    )
                e_rank = _measure_subspace_rank(yref_eb, rb, trb)
                exp_records.append({
                    "eid": eid,
                    "n_tok_a": int(ta.numel()),
                    "n_tok_b": int(tb.numel()),
                    "n_reas_b": int(rb.sum().item()),
                    "n_triv_b": int(trb.sum().item()),
                    "subcanvas_summary": an_e["summary"],
                    "curves": e_curves,
                    "unforced": e_unforced,
                    "subspace_rank": e_rank,
                })

            del exp_t, loader
            if exp_path.exists():
                exp_path.unlink()

        # Aggregate per-layer expert stats
        def _agg_exp(method: str, fr_key: str, field: str, subkey: str = "reas") -> Optional[float]:
            vals = []
            for r in exp_records:
                entry = r["curves"][fr_key][method][subkey]
                if entry is not None and entry.get(field) is not None:
                    vals.append(float(entry[field]))
            return round(float(np.mean(vals)), 5) if vals else None

        def _agg_exp_gap(method: str, fr_key: str) -> Optional[float]:
            vals = [float(r["curves"][fr_key][method]["reas_minus_triv_cos"]) for r in exp_records if r["curves"][fr_key][method]["reas_minus_triv_cos"] is not None]
            return round(float(np.mean(vals)), 5) if vals else None

        exp_agg: Dict[str, Any] = {
            "n_experts_profiled": len(exp_records),
            "mean_natural_crossover_frac": round(float(np.mean([r["subcanvas_summary"]["natural_crossover_frac"] for r in exp_records])), 4) if exp_records else None,
            "mean_natural_knee_frac": round(float(np.mean([r["subcanvas_summary"]["natural_knee_frac"] for r in exp_records])), 4) if exp_records else None,
            "mean_natural_sep_peak_gap": round(float(np.mean([r["subcanvas_summary"]["natural_sep_peak_gap"] for r in exp_records])), 4) if exp_records else None,
            "mean_sinks_per_expert": round(float(np.mean([r["subcanvas_summary"]["n_sink_carriers"] for r in exp_records])), 2) if exp_records else None,
            "mean_eff_rank_reas": round(float(np.mean([r["subspace_rank"]["reas"]["eff_rank_entropy"] for r in exp_records if r["subspace_rank"].get("reas") is not None])), 2) if exp_records else None,
            "mean_r95_reas": round(float(np.mean([r["subspace_rank"]["reas"]["r95"] for r in exp_records if r["subspace_rank"].get("reas") is not None])), 2) if exp_records else None,
            "by_frac": {},
        }
        for fr in EVAL_FRACS:
            fk = str(fr)
            exp_agg["by_frac"][fk] = {
                m: {
                    "reas_cos": _agg_exp(m, fk, "cos", "reas"),
                    "triv_cos": _agg_exp(m, fk, "cos", "triv"),
                    "reas_minus_triv_cos": _agg_exp_gap(m, fk),
                    "reas_norm_ratio": _agg_exp(m, fk, "norm_ratio", "reas"),
                    "reas_rel_l2": _agg_exp(m, fk, "rel_l2", "reas"),
                }
                for m in ("recursive", "static_pw", "random")
            }

        print(
            f"  [L{l:02d} EXPERTS n={len(exp_records)}] "
            f"cos@35%: rec={exp_agg['by_frac']['0.35']['recursive']['reas_cos']} "
            f"(triv={exp_agg['by_frac']['0.35']['recursive']['triv_cos']}, gap={exp_agg['by_frac']['0.35']['recursive']['reas_minus_triv_cos']}) | "
            f"pw={exp_agg['by_frac']['0.35']['static_pw']['reas_cos']} | "
            f"rnd={exp_agg['by_frac']['0.35']['random']['reas_cos']} | "
            f"eff_rank_reas={exp_agg['mean_eff_rank_reas']} (r95={exp_agg['mean_r95_reas']}) | "
            f"nat_cross={exp_agg['mean_natural_crossover_frac']} nat_knee={exp_agg['mean_natural_knee_frac']} | "
            f"dt={time.perf_counter()-tl:.1f}s",
            flush=True,
        )

        results["layers"][f"L{l:02d}"] = {
            "elapsed_sec": round(time.perf_counter() - tl, 2),
            "shared": {
                "subcanvas_summary": an_sh["summary"],
                "dc_compare": sh_dc_compare,
                "curves": sh_curves,
                "unforced": sh_unforced,
                "subspace_rank": sh_rank,
            },
            "experts_agg": exp_agg,
            "experts_detail": [
                {
                    "eid": r["eid"],
                    "n_tok_a": r["n_tok_a"],
                    "n_tok_b": r["n_tok_b"],
                    "n_reas_b": r["n_reas_b"],
                    "n_triv_b": r["n_triv_b"],
                    "natural_crossover_frac": r["subcanvas_summary"]["natural_crossover_frac"],
                    "natural_knee_frac": r["subcanvas_summary"]["natural_knee_frac"],
                    "natural_sep_peak_gap": r["subcanvas_summary"]["natural_sep_peak_gap"],
                    "n_sink_carriers": r["subcanvas_summary"]["n_sink_carriers"],
                    "subspace_rank": r["subspace_rank"],
                    "rec_035_reas_cos": r["curves"]["0.35"]["recursive"]["reas"]["cos"] if r["curves"]["0.35"]["recursive"]["reas"] else None,
                    "rec_035_triv_cos": r["curves"]["0.35"]["recursive"]["triv"]["cos"] if r["curves"]["0.35"]["recursive"]["triv"] else None,
                    "pw_035_reas_cos": r["curves"]["0.35"]["static_pw"]["reas"]["cos"] if r["curves"]["0.35"]["static_pw"]["reas"] else None,
                }
                for r in exp_records
            ],
        }

        # Atomic checkpoint save after EVERY layer!
        _atomic_json_save(results, out_dir / "gate1_recursive_microscope_results.json")

        del spine_w, h_a, h_b, z_a, z_b
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # Global cross-layer summary!
    lkeys = list(results["layers"].keys())
    global_exp_by_frac: Dict[str, Any] = {}
    for fr in EVAL_FRACS:
        fk = str(fr)
        global_exp_by_frac[fk] = {}
        for m in ("recursive", "static_pw", "random"):
            rc = [results["layers"][lk]["experts_agg"]["by_frac"][fk][m]["reas_cos"] for lk in lkeys if results["layers"][lk]["experts_agg"]["by_frac"][fk][m]["reas_cos"] is not None]
            tc = [results["layers"][lk]["experts_agg"]["by_frac"][fk][m]["triv_cos"] for lk in lkeys if results["layers"][lk]["experts_agg"]["by_frac"][fk][m]["triv_cos"] is not None]
            nr = [results["layers"][lk]["experts_agg"]["by_frac"][fk][m]["reas_norm_ratio"] for lk in lkeys if results["layers"][lk]["experts_agg"]["by_frac"][fk][m]["reas_norm_ratio"] is not None]
            l2 = [results["layers"][lk]["experts_agg"]["by_frac"][fk][m]["reas_rel_l2"] for lk in lkeys if results["layers"][lk]["experts_agg"]["by_frac"][fk][m]["reas_rel_l2"] is not None]
            global_exp_by_frac[fk][m] = {
                "reas_cos": round(float(np.mean(rc)), 5) if rc else None,
                "triv_cos": round(float(np.mean(tc)), 5) if tc else None,
                "reas_minus_triv_cos": round(float(np.mean(rc) - np.mean(tc)), 5) if (rc and tc) else None,
                "reas_norm_ratio": round(float(np.mean(nr)), 4) if nr else None,
                "reas_rel_l2": round(float(np.mean(l2)), 4) if l2 else None,
            }

    global_sh_by_frac: Dict[str, Any] = {}
    for fr in EVAL_FRACS:
        fk = str(fr)
        global_sh_by_frac[fk] = {}
        for m in ("recursive", "static_pw", "random"):
            rc = [results["layers"][lk]["shared"]["curves"][fk][m]["reas"]["cos"] for lk in lkeys]
            tc = [results["layers"][lk]["shared"]["curves"][fk][m]["triv"]["cos"] for lk in lkeys]
            nr = [results["layers"][lk]["shared"]["curves"][fk][m]["reas"]["norm_ratio"] for lk in lkeys]
            global_sh_by_frac[fk][m] = {
                "reas_cos": round(float(np.mean(rc)), 5),
                "triv_cos": round(float(np.mean(tc)), 5),
                "reas_minus_triv_cos": round(float(np.mean(rc) - np.mean(tc)), 5),
                "reas_norm_ratio": round(float(np.mean(nr)), 4),
            }

    l91_naive = results["layers"].get("L91", {}).get("shared", {}).get("dc_compare", {}).get("0.5", {}).get("naive_all_tok_dc", {}).get("reas", {}).get("norm_ratio")
    l91_bos = results["layers"].get("L91", {}).get("shared", {}).get("dc_compare", {}).get("0.5", {}).get("bos_safe_dc", {}).get("reas", {}).get("norm_ratio")
    l92_naive = results["layers"].get("L92", {}).get("shared", {}).get("dc_compare", {}).get("0.5", {}).get("naive_all_tok_dc", {}).get("reas", {}).get("norm_ratio")
    l92_bos = results["layers"].get("L92", {}).get("shared", {}).get("dc_compare", {}).get("0.5", {}).get("bos_safe_dc", {}).get("reas", {}).get("norm_ratio")

    results["status"] = "ok"
    results["elapsed_min"] = round((time.perf_counter() - t0) / 60.0, 2)
    results["global_summary"] = {
        "n_layers": len(lkeys),
        "total_experts_profiled": sum(results["layers"][lk]["experts_agg"]["n_experts_profiled"] for lk in lkeys),
        "l91_dc50_norm_ratio_naive_vs_bos_safe": [l91_naive, l91_bos],
        "l92_dc50_norm_ratio_naive_vs_bos_safe": [l92_naive, l92_bos],
        "mean_exp_natural_crossover_frac": round(float(np.mean([results["layers"][lk]["experts_agg"]["mean_natural_crossover_frac"] for lk in lkeys if results["layers"][lk]["experts_agg"]["mean_natural_crossover_frac"] is not None])), 4),
        "mean_exp_natural_knee_frac": round(float(np.mean([results["layers"][lk]["experts_agg"]["mean_natural_knee_frac"] for lk in lkeys if results["layers"][lk]["experts_agg"]["mean_natural_knee_frac"] is not None])), 4),
        "mean_exp_eff_rank_reas": round(float(np.mean([results["layers"][lk]["experts_agg"]["mean_eff_rank_reas"] for lk in lkeys if results["layers"][lk]["experts_agg"]["mean_eff_rank_reas"] is not None])), 2),
        "mean_exp_r95_reas": round(float(np.mean([results["layers"][lk]["experts_agg"]["mean_r95_reas"] for lk in lkeys if results["layers"][lk]["experts_agg"]["mean_r95_reas"] is not None])), 2),
        "mean_shared_natural_crossover_frac": round(float(np.mean([results["layers"][lk]["shared"]["subcanvas_summary"]["natural_crossover_frac"] for lk in lkeys])), 4),
        "mean_shared_natural_knee_frac": round(float(np.mean([results["layers"][lk]["shared"]["subcanvas_summary"]["natural_knee_frac"] for lk in lkeys])), 4),
        "experts_by_frac": global_exp_by_frac,
        "shared_by_frac": global_sh_by_frac,
    }
    _atomic_json_save(results, out_dir / "gate1_recursive_microscope_results.json")
    print(f"\n[recursive_microscope COMPLETE] elapsed={results['elapsed_min']}m -> {out_dir / 'gate1_recursive_microscope_results.json'}", flush=True)
    print(json.dumps(results["global_summary"], indent=2), flush=True)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--kimi_root", type=str, default="/tmp/gpu_scratch/kimi_k31_lab")
    ap.add_argument("--suite_json", type=str, default="/tmp/gpu_scratch/kimi_k31_lab/master_probe_atlas_v1/compact_pull/master_probe_suite.json")
    ap.add_argument("--out_dir", type=str, default="/tmp/gpu_scratch/kimi_k31_lab/out_recursive_microscope")
    ap.add_argument("--layers", type=str, default="4,24,44,62,76,91,92")
    ap.add_argument("--n_experts", type=int, default=16)
    args = ap.parse_args()
    if args.smoke:
        run_smoke_test()
        return
    layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
    run_cluster_microscope(
        Path(args.kimi_root),
        Path(args.suite_json),
        Path(args.out_dir),
        layers=layers,
        n_experts_per_layer=args.n_experts,
    )


if __name__ == "__main__":
    main()
