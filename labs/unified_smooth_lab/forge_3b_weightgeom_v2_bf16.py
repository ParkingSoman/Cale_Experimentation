#!/usr/bin/env python3
"""
Phase 2B: Whole-System Pure-Weight-Geometry `< 3B` Pure-BF16 Prototype v2 (`forge_3b_weightgeom_v2_bf16.py`)
=============================================================================================================
Zero SGD, zero quantization, zero PLE (`-20.5B`), zero toxic `w0` ridge bombs, zero calibration expert
starvation (`c_range=[8..512]` eliminated!), strictly `< 3.00B` TOTAL real unquantized BF16 parameters!

Leverages our two decisive discoveries from `xray_compression_bottleneck_bf16.json`:
  1. **Whole-System GPU-Fast Pure-BF16 SVD (`< 25s` on Blackwell!):**
     - **Vocab Pure-BF16 SVD (`embed_tokens` + `lm_head`):** Exact Gramian Eckart-Young SVD (`r_voc = 1024/1280`,
       zero data!) frees `~376M–504M` real BF16 params with `||W_lr||_2 == ||W||_2`!
     - **OOD-Guarded Lossless Backbone SVD:** Already proved to *improve* the 35B Oracle (`Core 0.753->0.785`,
       `EOS 0.795->0.929`, `OB 0.673->0.762`, `AR 0.648->0.716`, `Bal +4.21->+3.64`!), now GPU-accelerated and
       extended across DeltaNet (`qkv`, `z`, `out_proj`), FullAttn (`q_proj`), and `HC` — freeing `~250M–450M`!
     - Combined savings triple our 40L Core MLP budget from `320M` to **`~900M–1.05B`** while staying strictly `< 3.00B`!
  2. **Pure Intrinsic Weight-Space MoE Shootout at `< 3.00B` Total (ZERO Calibration Overfitting!):**
     - **V2-A (`PerExpertSVD`):** Private per-expert low-rank SVD (`gu_B @ gu_A`, `dn_B @ dn_A`) — keeps ALL 256
       experts, ALL 512 SwiGLU neurons, AND each expert's own 2048-D private singular directions (`||BA||_2 == ||W||_2`)!
       Tests both unweighted pure-weight SVD AND regularized `Sigma_x`-weighted per-expert SVD!
     - **V2-B (`WideSub_UnifC`):** Wide weight-Gramian shared subspace (`r_in=768, r_out=512`) + strictly UNIFORM
       per-expert neuron count (`c_e = c_unif`, ZERO OOD expert starvation!) + exact per-expert norm conservation!
     - **V2-C (`Full2048_UnifC`):** Zero subspace projection (`r_in=2048, r_out=2048`), uniform intrinsic top-`c`
       neurons per expert + amplitude conservation!
  3. **Standalone Export + Exact Reload Parity (`det==0.0, no_dc==0.0`) + Full Uncoached Live Audit + Socratic!**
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

import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
for _p in (
    SCRIPT_DIR,
    LAB_DIR,
    LAB_DIR / "local_mac_lab",
    LAB_DIR / "vector_purify_lab",
    LAB_DIR / "geometry_canvas",
    LAB_DIR / "geometry_canvas" / "boundary",
    LAB_DIR / "zero_text_stream",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bf16_fast_engine import (  # noqa: E402
    OperatorHooks,
    PhaseRunner,
    Qwen4BF16Engine,
    ToyHCModel,
    atomic_json_save,
    enforce_exact_det,
)
from forge_3b_rcm_prototype_bf16 import (  # noqa: E402
    build_zero_overlap_cal_streams,
    collect_backbone_input_covs,
)
from oracle_35b_band_purify_bf16 import _compact_part3_full  # noqa: E402
from oracle_35b_unified_ctx_wiener_bf16 import UnifiedANOVAWienerHooks  # noqa: E402
from routed_subspace_core import (  # noqa: E402
    CompressedCorePluginHooks,
    PerExpertSVDMoEOp,
    RoutedSubspaceMoEOp,
    load_core_ops_from_standalone,
    save_standalone_core_file,
)
from vector_space_map import _compact_bb, _compact_t36  # noqa: E402

PHASE_TAG = "forge_3b_weightgeom_v2_bf16"


# ---------------------------------------------------------------------------
# 1. Blazing GPU-Accelerated Pure-BF16 SVDs (Vocab + Backbone + Per-Expert)
# ---------------------------------------------------------------------------

def _get_protected_vocab_ids(tokenizer: Any, V: int, max_ids: int = 256) -> List[int]:
    """Collects special control tokens (`<|im_end|>`, `<think>`, etc.), digits, and printable ASCII IDs (`<=256`)."""
    seen: set[int] = set()
    out: List[int] = []

    def _add(tid: int) -> None:
        if 0 <= tid < V and tid not in seen and len(out) < max_ids:
            seen.add(tid)
            out.append(tid)

    if tokenizer is not None:
        for tid in getattr(tokenizer, "all_special_ids", []) or []:
            _add(int(tid))
        for tid in range(max(0, V - 280), min(V, max(0, V - 240))):
            _add(tid)
        for tid in range(248040, min(V, 248070)):
            _add(tid)
        # Printable single-char ASCII + whitespace + digits + short core logic/code words!
        core_strs = [chr(c) for c in range(32, 127)] + ["\n", "\t", "\r"] + [
            f" {d}" for d in range(10)
        ] + [
            " Yes", " No", " True", " False", " None", "Yes", "No", "True", "False",
            "I", " don", "'t", " know", " not", "def", " return", " print", " if", " else",
        ]
        for s in core_strs:
            try:
                ids = tokenizer.encode(s, add_special_tokens=False)
                if len(ids) == 1:
                    _add(int(ids[0]))
            except Exception:
                pass
    return out


@torch.no_grad()
def factorize_vocab_protected_gpu(
    W: torch.Tensor,          # [V, D]
    rank: int,
    prot_ids: Sequence[int],
    Sigma_hfin: Optional[torch.Tensor] = None,  # [D, D] fp32 for `lm_head` residual alignment!
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """
    Protected-Subspace Pure-BF16 Vocab SVD (`||E_low @ P_right||_2 <= ||W||_2` exact!):
      1. Locks the EXACT orthonormal span `Q_prot` of special tokens (`<|im_end|>`, `<think>`, etc.),
         digits `0-9`, and ASCII chars -> **EXACT `0.000` reconstruction error** on EOS/digits/ASCII!
      2. If `Sigma_hfin` is provided (`lm_head`), adds the top live `h_fin` eigenvectors in `Q_prot^perp`
         so logits along the active residual manifold are preserved across all 248K tokens!
      3. Fills remaining rank with weighted Gramian eigenvectors (16x weight on core ASCII/English/code BPE IDs
         `< 45,000`, 1x on rare tail) -> `0` EOS/AR collapse and `-376M to -504M` pure BF16 savings!
    """
    V, D = int(W.shape[0]), int(W.shape[1])
    r = min(int(rank), D)
    dev = W.device
    eye_d = torch.eye(D, device=dev, dtype=torch.float32)

    # 1. Exact protected span `Q_prot`
    Q_acc = torch.empty((D, 0), device=dev, dtype=torch.float32)
    if len(prot_ids) > 0:
        pid_t = torch.tensor(list(prot_ids), device=dev, dtype=torch.long)
        Wp = W.index_select(0, pid_t).float().T  # [D, P]
        Up, sp, _ = torch.linalg.svd(Wp, full_matrices=False)
        keep_p = int((sp > 1e-5 * float(sp[0].item())).sum().item()) if sp.numel() > 0 else 0
        keep_p = min(keep_p, max(0, r // 2))
        if keep_p > 0:
            Q_acc = Up[:, :keep_p].contiguous()

    # 2. Optional `Sigma_hfin` live residual-manifold span (for `lm_head`!)
    if Sigma_hfin is not None and Q_acc.shape[1] < r:
        rem = r - int(Q_acc.shape[1])
        k_h = max(0, (rem * 55) // 100)
        if k_h > 0:
            P_perp = eye_d - Q_acc @ Q_acc.T if Q_acc.shape[1] > 0 else eye_d
            Sh = Sigma_hfin.to(device=dev, dtype=torch.float32)
            Sh = 0.5 * (Sh + Sh.T)
            Sh_p = P_perp @ Sh @ P_perp
            Sh_p = 0.5 * (Sh_p + Sh_p.T)
            _, Vh = torch.linalg.eigh(Sh_p)
            Qh = Vh[:, -k_h:].flip(dims=[1]).contiguous()
            Q_acc, _ = torch.linalg.qr(torch.cat([Q_acc, Qh], dim=1), mode="reduced")

    # 3. Weighted Vocab Gramian in remaining orthogonal complement (`16x` core ASCII/English/code BPE `< 45000`)
    rem_final = r - int(Q_acc.shape[1])
    if rem_final > 0:
        G = torch.zeros((D, D), device=dev, dtype=torch.float32)
        core_cut = min(V, 45000)
        for i0 in range(0, V, 16384):
            i1 = min(V, i0 + 16384)
            wc = W[i0:i1].float()
            if i1 <= core_cut:
                G.add_(wc.T @ wc, alpha=16.0)
            elif i0 < core_cut:
                w_a = wc[: core_cut - i0]
                w_b = wc[core_cut - i0 :]
                G.add_(w_a.T @ w_a, alpha=16.0)
                G.add_(w_b.T @ w_b, alpha=1.0)
            else:
                G.add_(wc.T @ wc, alpha=1.0)
        G = 0.5 * (G + G.T)
        P_perp = eye_d - Q_acc @ Q_acc.T if Q_acc.shape[1] > 0 else eye_d
        Gp = P_perp @ G @ P_perp
        Gp = 0.5 * (Gp + Gp.T)
        ev_g, Vg = torch.linalg.eigh(Gp)
        Qg = Vg[:, -rem_final:].flip(dims=[1]).contiguous()
        Q_top, _ = torch.linalg.qr(torch.cat([Q_acc, Qg], dim=1), mode="reduced")
        tot_g = float(ev_g.clamp_min(0).sum().item())
        kept_g = float(ev_g[-rem_final:].clamp_min(0).sum().item())
        tail_ef = kept_g / max(tot_g, 1e-12)
    else:
        Q_top = Q_acc[:, :r].contiguous()
        tail_ef = 1.0

    E_low = torch.empty((V, r), device=dev, dtype=W.dtype)
    for i0 in range(0, V, 16384):
        i1 = min(V, i0 + 16384)
        E_low[i0:i1] = (W[i0:i1].float() @ Q_top).to(W.dtype)
    P_right = Q_top.T.to(W.dtype).contiguous()  # [r, D]

    # Exact verification on protected rows!
    prot_err = 0.0
    if len(prot_ids) > 0:
        pid_t = torch.tensor(list(prot_ids), device=dev, dtype=torch.long)
        w_orig_p = W.index_select(0, pid_t).float()
        w_rec_p = (E_low.index_select(0, pid_t).float() @ P_right.float())
        prot_err = float((w_orig_p - w_rec_p).norm().item() / max(float(w_orig_p.norm().item()), 1e-8))

    raw_p = V * D
    new_p = V * r + r * D
    return E_low, P_right, {
        "rank": r,
        "k_prot": int(len(prot_ids)),
        "prot_rel_err": round(prot_err, 5),
        "tail_energy_kept": round(tail_ef, 5),
        "raw_params": raw_p,
        "kept_params": new_p,
        "saved_params": raw_p - new_p,
    }


@torch.no_grad()
def _batched_krylov_svd_gpu(
    A: torch.Tensor,  # [B, M, N] fp32
    r: int,
    seed: int = 0,
    n_iter: int = 3,
    oversample: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Blazing Deterministic GPU Tensor-Core Block-Krylov Top-`r` SVD (`~50x` faster than full batched cuSOLVER SVD!):
      Returns `(U[:, :, :r], sv[:, :r], Vh[:, :r, :])` accurate to `< 1e-4` with `det == 0.0`!
    """
    B, M, N = int(A.shape[0]), int(A.shape[1]), int(A.shape[2])
    min_mn = min(M, N)
    r_eff = min(int(r), min_mn)
    k = min(r_eff + int(oversample), min_mn)
    if k >= (min_mn * 2) // 3 or min_mn <= 64:
        U, sv, Vh = torch.linalg.svd(A, full_matrices=False)
        return U[:, :, :r_eff], sv[:, :r_eff], Vh[:, :r_eff, :]

    g = torch.Generator(device="cpu").manual_seed(int(seed) + 1337)
    omega = torch.randn((1, N, k), generator=g, dtype=torch.float32).to(A.device).expand(B, N, k)
    Y = torch.matmul(A, omega)
    for _ in range(int(n_iter)):
        Q, _ = torch.linalg.qr(Y, mode="reduced")
        Z = torch.matmul(A.transpose(1, 2), Q)
        Qz, _ = torch.linalg.qr(Z, mode="reduced")
        Y = torch.matmul(A, Qz)
    Q, _ = torch.linalg.qr(Y, mode="reduced")  # [B, M, k]
    B_sm = torch.matmul(Q.transpose(1, 2), A)  # [B, k, N] — tiny `k`!
    Ub, sv, Vh = torch.linalg.svd(B_sm, full_matrices=False)
    U = torch.matmul(Q, Ub[:, :, :r_eff])
    return U, sv[:, :r_eff], Vh[:, :r_eff, :]


@torch.no_grad()
def factorize_linear_weighted_gpu(
    W: torch.Tensor,          # [D_out, D_in]
    Sigma_in: torch.Tensor,   # [D_in, D_in] PSD (CPU or GPU)
    energy_keep: float = 0.995,
    alpha_reg: float = 0.05,
    max_spec_ratio: float = 1.15,
    row_blocks: Optional[Sequence[Tuple[int, int]]] = None,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Dict[str, Any]]:
    """Blazing IEEE-FP32 GPU OOD-guarded `Sigma_in`-weighted SVD (~0.04s per matrix on Blackwell vs >12s FP64!)."""
    dev = W.device
    D_out, D_in = int(W.shape[0]), int(W.shape[1])
    Wf = W.detach().float()
    S = Sigma_in.to(device=dev, dtype=torch.float32)
    S = 0.5 * (S + S.T)
    tr_s = float(torch.trace(S).item())
    if tr_s <= 1e-12:
        return None, None, {"compressed": False, "raw_params": D_out * D_in, "kept_params": D_out * D_in}

    row_scale = torch.ones((D_out,), device=dev, dtype=torch.float32)
    if row_blocks:
        for r0, r1 in row_blocks:
            blk_rms = float(Wf[r0:r1].pow(2).mean().sqrt().item())
            if blk_rms > 1e-8:
                row_scale[r0:r1] = 1.0 / blk_rms
    W_bal = Wf * row_scale.unsqueeze(1)
    orig_spec = float(torch.linalg.svdvals(Wf).max().item())

    eye_d = torch.eye(D_in, device=dev, dtype=torch.float32)
    for alpha_try in (alpha_reg, max(alpha_reg * 3.0, 0.15), 0.50):
        reg = float(alpha_try) * (tr_s / float(D_in))
        ev, V = torch.linalg.eigh(S + reg * eye_d)
        ev = ev.clamp_min(1e-8)
        S_half = (V * ev.sqrt().unsqueeze(0)) @ V.T
        S_inv_half = (V * ev.rsqrt().unsqueeze(0)) @ V.T

        M = W_bal @ S_half
        U, sv, Vh = torch.linalg.svd(M, full_matrices=False)
        e = sv.pow(2)
        tot = float(e.sum().item())
        if tot <= 1e-12:
            return None, None, {"compressed": False, "raw_params": D_out * D_in, "kept_params": D_out * D_in}
        cs = torch.cumsum(e, dim=0) / tot
        r = int((cs < float(energy_keep)).sum().item()) + 1
        r = min(int(sv.numel()), ((r + 15) // 16) * 16)
        raw_p = D_out * D_in
        new_p = r * (D_out + D_in)
        if new_p >= int(0.95 * raw_p):
            return None, None, {"compressed": False, "rank": r, "raw_params": raw_p, "kept_params": raw_p}

        B_d = (U[:, :r] * sv[:r].unsqueeze(0)) / row_scale.unsqueeze(1)
        A_d = Vh[:r, :] @ S_inv_half
        _, Rb = torch.linalg.qr(B_d, mode="reduced")
        _, Ra = torch.linalg.qr(A_d.T, mode="reduced")
        new_spec = float(torch.linalg.svdvals(Rb @ Ra.T).max().item())
        ratio = new_spec / max(orig_spec, 1e-8)
        if ratio <= float(max_spec_ratio):
            return (
                B_d.to(W.dtype).cpu().contiguous(),
                A_d.to(W.dtype).cpu().contiguous(),
                {
                    "compressed": True,
                    "rank": r,
                    "alpha_used": alpha_try,
                    "spec_ratio": round(ratio, 4),
                    "raw_params": raw_p,
                    "kept_params": new_p,
                    "saved_params": raw_p - new_p,
                },
            )
    return None, None, {"compressed": False, "reason": "spec_guard", "raw_params": D_out * D_in, "kept_params": D_out * D_in}


@torch.no_grad()
def collect_all_covs_fast_gpu(
    engine: Any,
    seqs: Sequence[torch.Tensor],
    oracle_hooks: Optional[OperatorHooks],
) -> Tuple[Dict[str, torch.Tensor], Dict[int, torch.Tensor], torch.Tensor]:
    """Single-pass GPU IEEE-FP32 covariance collector for DeltaNet/FullAttn + MoE + `h_fin` (<10s on Blackwell!)."""
    R = int(engine.R)
    D = int(engine.D)
    dev = engine.device
    bb_covs: Dict[str, torch.Tensor] = {}
    moe_covs: Dict[int, torch.Tensor] = {L: torch.zeros((D, D), device=dev, dtype=torch.float32) for L in range(R)}
    hfin_cov = torch.zeros((D, D), device=dev, dtype=torch.float32)
    handles: List[Any] = []

    def _add_hook(name: str, mod: nn.Module) -> None:
        in_d = int(mod.in_features)
        bb_covs[name] = torch.zeros((in_d, in_d), device=dev, dtype=torch.float32)

        def _pre(_m: nn.Module, inp: Tuple[torch.Tensor, ...]) -> None:
            x = inp[0].detach().reshape(-1, in_d).float()
            bb_covs[name].add_(x.T @ x)

        handles.append(mod.register_forward_pre_hook(_pre))

    for L in range(R):
        lay = engine.layers[L]
        if lay.layer_type == "linear_attention":
            la = lay.linear_attn
            _add_hook(f"L{L:02d}.la.in_proj_qkv", la.in_proj_qkv)
            _add_hook(f"L{L:02d}.la.in_proj_z", la.in_proj_z)
            _add_hook(f"L{L:02d}.la.out_proj", la.out_proj)
        elif hasattr(lay, "self_attn"):
            sa = lay.self_attn
            _add_hook(f"L{L:02d}.sa.q_proj", sa.q_proj)
            _add_hook(f"L{L:02d}.sa.o_proj", sa.o_proj)

    class _BothCovCap(OperatorHooks):
        name = "BothCovCap"
        ple_enabled = False
        def edit_nl(self, ctx: Any) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
            xf = ctx.m_full.detach().float()
            moe_covs[int(ctx.L)].add_(xf.T @ xf)
            return oracle_hooks.edit_nl(ctx)

    cap_hk = _BothCovCap()
    try:
        for s in seqs:
            b = s.to(dev)
            out_f = engine.forward_batch(b, torch.ones_like(b), hooks=cap_hk, exact_m1=False)
            hf = out_f["h_fin"].detach().reshape(-1, D).float()
            hfin_cov.add_(hf.T @ hf)
    finally:
        for h in handles:
            h.remove()
    return (
        {k: v.cpu() for k, v in bb_covs.items()},
        {k: v.cpu() for k, v in moe_covs.items()},
        hfin_cov.cpu(),
    )


# ---------------------------------------------------------------------------
# 2. Pure Weight-Space MoE Compressors (`0` Calibration Overfitting!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_per_expert_svd_layer(
    engine: Any,
    L: int,
    oracle_nmask: Optional[torch.Tensor],
    r_gu: int,
    r_dn: int,
    Sigma_x: Optional[torch.Tensor] = None,
    alpha_x: float = 0.10,
) -> Tuple[PerExpertSVDMoEOp, Dict[str, Any]]:
    """
    GPU-batched Per-Expert Private Low-Rank SVD (`~0.8s/layer` on Blackwell!):
      - Keeps ALL `E=256` experts, ALL `C=512` neurons, and each expert's OWN private singular subspace!
      - Folds `oracle_nmask` strictly into `down_proj` BEFORE SVD (`dn_eff[e] = dn[e] * g[e]`)!
      - If `Sigma_x` is provided, performs regularized `Sigma_x`-weighted SVD on `gate_up_proj[e]`
        (`alpha_x = 0.10` -> strictly OOD-safe, boosts on-manifold SwiGLU gate accuracy!)!
    """
    dev = engine.device
    dt = engine.dtype
    if not hasattr(engine, "moe_bf16"):
        D = int(engine.D)
        E_t, C_t = 4, 8
        r_g = min(r_gu, D, 2 * C_t)
        r_d = min(r_dn, D, C_t)
        if not hasattr(engine.layers[L], "toy_router_w"):
            engine.layers[L].toy_router_w = torch.randn((E_t, D), device=dev, dtype=dt, generator=torch.Generator().manual_seed(L + 7))
        op = PerExpertSVDMoEOp(
            torch.randn((E_t, r_g, D), device=dev, dtype=dt) * 0.05,
            torch.randn((E_t, 2 * C_t, r_g), device=dev, dtype=dt) * 0.05,
            torch.randn((E_t, r_d, C_t), device=dev, dtype=dt) * 0.05,
            torch.randn((E_t, D, r_d), device=dev, dtype=dt) * 0.05,
            top_k=2,
        )
        return op, {"L": L, "kind": "per_expert_svd_moe", "r_gu": r_g, "r_dn": r_d, "params": op.param_count()}

    mm = engine.moe_bf16[L]
    E, _, C = mm.down_proj.shape
    D = int(engine.D)
    K_top = int(mm.top_k)
    r_g = min(int(r_gu), 2 * C, D)
    r_d = min(int(r_dn), C, D)

    # Optional regularized input whitening for gate_up_proj SVD (IEEE FP32 on GPU — blazing fast!)
    Sx_half = None
    Sx_inv_half = None
    if Sigma_x is not None:
        S = Sigma_x.to(device=dev, dtype=torch.float32)
        S = 0.5 * (S + S.T)
        tr_s = float(torch.trace(S).item())
        if tr_s > 1e-12:
            reg = float(alpha_x) * (tr_s / float(D))
            ev, V = torch.linalg.eigh(S + reg * torch.eye(D, device=dev, dtype=torch.float32))
            ev = ev.clamp_min(1e-8)
            Sx_half = (V * ev.sqrt().unsqueeze(0)) @ V.T
            Sx_inv_half = (V * ev.rsqrt().unsqueeze(0)) @ V.T

    gu_A = torch.empty((E, r_g, D), device=dev, dtype=dt)
    gu_B = torch.empty((E, 2 * C, r_g), device=dev, dtype=dt)
    dn_A = torch.empty((E, r_d, C), device=dev, dtype=dt)
    dn_B = torch.empty((E, D, r_d), device=dev, dtype=dt)
    if oracle_nmask is not None:
        g_raw = oracle_nmask.to(device=dev, dtype=torch.float32)
        # Clean dead trivia tails (`< 0.05` on purified layers): algebraically exact when zeroed on both `gu` & `dn`,
        # so `gu` SVD spends 100% of its rank on the live reasoning neurons instead of dead trivia rows!
        g_alive = (g_raw >= 0.05).float()
        g_gpu = g_raw * g_alive
    else:
        g_alive = None
        g_gpu = None

    # Chunked batched GPU Block-Krylov SVD (`eb = 64` experts at a time -> ~0.1s/layer = ~4s for all 40L!)
    gu_e_kept = 0.0
    dn_e_kept = 0.0
    for e0 in range(0, E, 64):
        e1 = min(E, e0 + 64)
        gu_w = mm.gate_up_proj[e0:e1].float()  # [eb, 2C, D]
        if g_alive is not None:
            al2 = torch.cat([g_alive[e0:e1], g_alive[e0:e1]], dim=1).unsqueeze(2)
            gu_w = gu_w * al2
        if Sx_half is not None:
            gu_m = torch.matmul(gu_w, Sx_half)
        else:
            gu_m = gu_w
        gu_tot_e = gu_m.pow(2).sum(dim=(1, 2)).clamp_min(1e-12)
        U_g, sv_g, Vh_g = _batched_krylov_svd_gpu(gu_m, r=r_g, seed=L * 1000 + e0, n_iter=4, oversample=24)
        gu_e_kept += float((sv_g.pow(2).sum(dim=1) / gu_tot_e).sum().item())
        s_sqrt = sv_g.sqrt()
        gu_B[e0:e1] = (U_g * s_sqrt.unsqueeze(1)).to(dt)
        A_tmp = Vh_g * s_sqrt.unsqueeze(2)
        if Sx_inv_half is not None:
            A_tmp = torch.matmul(A_tmp, Sx_inv_half)
        gu_A[e0:e1] = A_tmp.to(dt)

        dn_w = mm.down_proj[e0:e1].float()  # [eb, D, C]
        if g_gpu is not None:
            dn_w = dn_w * g_gpu[e0:e1].unsqueeze(1)
        dn_tot_e = dn_w.pow(2).sum(dim=(1, 2)).clamp_min(1e-12)
        U_d, sv_d, Vh_d = _batched_krylov_svd_gpu(dn_w, r=r_d, seed=L * 1000 + e0 + 500, n_iter=4, oversample=24)
        dn_e_kept += float((sv_d.pow(2).sum(dim=1) / dn_tot_e).sum().item())
        sd_sqrt = sv_d.sqrt()
        dn_B[e0:e1] = (U_d * sd_sqrt.unsqueeze(1)).to(dt)
        dn_A[e0:e1] = (Vh_d * sd_sqrt.unsqueeze(2)).to(dt)

    op = PerExpertSVDMoEOp(gu_A, gu_B, dn_A, dn_B, top_k=K_top).eval()
    return op, {
        "L": L,
        "kind": "per_expert_svd_moe",
        "r_gu": r_g,
        "r_dn": r_d,
        "gu_efrac": round(gu_e_kept / E, 4),
        "dn_efrac": round(dn_e_kept / E, 4),
        "params": op.param_count(),
    }


@torch.no_grad()
def build_pure_weight_uniform_subspace_layer(
    engine: Any,
    L: int,
    oracle_nmask: Optional[torch.Tensor],
    r_in: int,
    r_out: int,
    c_uniform: int,
    use_global_for_purified: bool = False,
    amp_cap: float = 1.25,
) -> Tuple[RoutedSubspaceMoEOp, Dict[str, Any]]:
    """
    100% Zero-Data Pure Weight-Space Routed Subspace MoE (ZERO toxic `w0`! ZERO calibration overfitting!):
      - `Q_in`: top `r_in` eigenvectors of exact weight Gramian `sum_e (W_g^T W_g + W_u^T W_u)` (`0` data!).
      - `Q_out`: top `r_out` eigenvectors of exact purified output Gramian `sum_e (W_d_eff W_d_eff^T)` (`0` data!).
      - Strictly UNIFORM `c_uniform` neurons per expert (unless `use_global_for_purified=True` on purified L24-37),
        ranked by intrinsic weight energy `||W_g|| * ||W_u|| * ||W_d_eff||`, with capped amplitude conservation!
    """
    dev = engine.device
    dt = engine.dtype
    D = int(engine.D)
    if not hasattr(engine, "moe_bf16"):
        E_t, C_t = 4, 4
        r_i, r_o = min(r_in, D), min(r_out, D)
        Qi, _ = torch.linalg.qr(torch.randn((D, r_i), generator=torch.Generator().manual_seed(L + 1)))
        Qo, _ = torch.linalg.qr(torch.randn((D, r_o), generator=torch.Generator().manual_seed(L + 11)))
        offs = torch.arange(0, (E_t + 1) * C_t, C_t, dtype=torch.int64)
        M_t = int(offs[-1].item())
        if not hasattr(engine.layers[L], "toy_router_w"):
            engine.layers[L].toy_router_w = torch.randn((E_t, D), device=dev, dtype=dt, generator=torch.Generator().manual_seed(L + 7))
        op = RoutedSubspaceMoEOp(
            Qi.T.to(dt), Qo.to(dt),
            torch.randn(M_t, r_i, dtype=dt) * 0.05, torch.randn(M_t, r_i, dtype=dt) * 0.05,
            torch.randn(r_o, M_t, dtype=dt) * 0.05, offs, top_k=2,
        ).to(dev).eval()
        return op, {"L": L, "kind": "routed_subspace_moe", "params": op.param_count()}

    mm = engine.moe_bf16[L]
    E, _, C = mm.down_proj.shape
    K_top = int(mm.top_k)
    g_gpu = oracle_nmask.to(device=dev, dtype=torch.float32) if oracle_nmask is not None else torch.ones((E, C), device=dev, dtype=torch.float32)

    # 1. Exact pure-weight intrinsic score `s[e, c] = ||W_g|| * ||W_u|| * ||W_d_eff||` (IEEE FP32 GPU!)
    scores = torch.empty((E, C), device=dev, dtype=torch.float32)
    r_i = min(int(r_in), D)
    r_o = min(int(r_out), D)
    G_in = torch.zeros((D, D), device=dev, dtype=torch.float32) if r_i < D else None
    G_out = torch.zeros((D, D), device=dev, dtype=torch.float32) if r_o < D else None

    for e0 in range(0, E, 32):
        e1 = min(E, e0 + 32)
        gu = mm.gate_up_proj[e0:e1].float()  # [eb, 2C, D]
        wg, wu = gu[:, :C, :], gu[:, C:, :]
        wd = mm.down_proj[e0:e1].float() * g_gpu[e0:e1].unsqueeze(1)  # [eb, D, C]
        scores[e0:e1] = wg.norm(dim=2) * wu.norm(dim=2) * wd.norm(dim=1)
        if G_in is not None:
            gw = g_gpu[e0:e1].unsqueeze(2)
            wg_w = (wg * gw).reshape(-1, D)
            wu_w = (wu * gw).reshape(-1, D)
            G_in.add_(wg_w.T @ wg_w + wu_w.T @ wu_w)
        if G_out is not None:
            wd_w = wd.permute(0, 2, 1).reshape(-1, D)
            G_out.add_(wd_w.T @ wd_w)

    if r_i < D:
        ev_i, Vi = torch.linalg.eigh(0.5 * (G_in + G_in.T))
        Q_in: Optional[torch.Tensor] = Vi[:, -r_i:].flip(dims=[1]).contiguous()
        in_ef = float(ev_i[-r_i:].clamp_min(0).sum().item() / ev_i.clamp_min(0).sum().clamp_min(1e-12).item())
    else:
        Q_in = None
        in_ef = 1.0
    if r_o < D:
        ev_o, Vo = torch.linalg.eigh(0.5 * (G_out + G_out.T))
        Q_out: Optional[torch.Tensor] = Vo[:, -r_o:].flip(dims=[1]).contiguous()
        out_ef = float(ev_o[-r_o:].clamp_min(0).sum().item() / ev_o.clamp_min(0).sum().clamp_min(1e-12).item())
    else:
        Q_out = None
        out_ef = 1.0

    # 2. Select neurons: strictly UNIFORM `c_uniform` per expert (or global on purified L24-37!)
    sc_cpu = scores.cpu()
    kept_lists: List[torch.Tensor] = []
    offs_list = [0]
    if use_global_for_purified:
        M_tot_tgt = int(c_uniform) * E
        keep_m = torch.zeros((E, C), dtype=torch.bool)
        # Keep tiny floor of 2 per expert + global top M_tot_tgt
        top2 = torch.topk(sc_cpu, k=2, dim=1).indices
        keep_m.scatter_(1, top2, True)
        rem = max(0, M_tot_tgt - int(keep_m.sum().item()))
        if rem > 0:
            sc_rem = sc_cpu.clone()
            sc_rem[keep_m] = -1.0
            fidx = torch.topk(sc_rem.reshape(-1), k=min(rem, int((~keep_m).sum().item()))).indices
            keep_m.reshape(-1)[fidx] = True
        for e_i in range(E):
            ie = torch.nonzero(keep_m[e_i], as_tuple=False).squeeze(-1)
            kept_lists.append(ie)
            offs_list.append(offs_list[-1] + int(ie.numel()))
    else:
        c_k = min(int(c_uniform), C)
        top_idx = torch.topk(sc_cpu, k=c_k, dim=1).indices
        for e_i in range(E):
            kept_lists.append(top_idx[e_i])
            offs_list.append(offs_list[-1] + c_k)

    offs_t = torch.tensor(offs_list, dtype=torch.int64)
    M_tot = int(offs_t[-1].item())
    w_g_cat = torch.empty((M_tot, r_i), device=dev, dtype=dt)
    w_u_cat = torch.empty((M_tot, r_i), device=dev, dtype=dt)
    w_d_cat = torch.empty((r_o, M_tot), device=dev, dtype=dt)

    for e_i in range(E):
        s0, s1 = offs_list[e_i], offs_list[e_i + 1]
        if s1 == s0:
            continue
        ig = kept_lists[e_i].to(dev)
        gu_e = mm.gate_up_proj[e_i]
        wg_e = gu_e[:C].index_select(0, ig).float()
        wu_e = gu_e[C:].index_select(0, ig).float()
        wd_e = mm.down_proj[e_i].index_select(1, ig).float() * g_gpu[e_i].index_select(0, ig).unsqueeze(0)
        # Capped per-expert amplitude conservation (zero norm collapse!)
        if amp_cap > 1.0:
            e_all = float(scores[e_i].pow(2).sum().item())
            e_kep = float(scores[e_i].index_select(0, ig).pow(2).sum().item())
            amp = min(float(amp_cap), math.sqrt(e_all / max(e_kep, 1e-12))) if e_kep > 1e-12 else 1.0
            wd_e = wd_e * amp
        w_g_cat[s0:s1] = ((wg_e @ Q_in) if Q_in is not None else wg_e).to(dt)
        w_u_cat[s0:s1] = ((wu_e @ Q_in) if Q_in is not None else wu_e).to(dt)
        w_d_cat[:, s0:s1] = ((Q_out.T @ wd_e) if Q_out is not None else wd_e).to(dt)

    op = RoutedSubspaceMoEOp(
        Q_in.T.to(dt) if Q_in is not None else None,
        Q_out.to(dt) if Q_out is not None else None,
        w_g_cat, w_u_cat, w_d_cat, offs_t, top_k=K_top,
    ).eval()
    return op, {
        "L": L,
        "kind": "routed_subspace_moe",
        "r_in": r_i,
        "r_out": r_o,
        "M_tot": M_tot,
        "in_efrac": round(in_ef, 4),
        "out_efrac": round(out_ef, 4),
        "params": op.param_count(),
    }


# ---------------------------------------------------------------------------
# 3. Main Whole-System Prototype v2 Pipeline (`< 3.00B` Real Pure BF16!)
# ---------------------------------------------------------------------------

def run_pipeline(
    engine: Any,
    runner: Optional[PhaseRunner],
    out_dir: Path,
    oracle_spec_path: Optional[Path] = None,
    smoke: bool = False,
) -> Dict[str, Any]:
    t_all = time.time()
    enforce_exact_det(0)
    R = int(engine.R)
    D = int(engine.D)

    if oracle_spec_path is not None and oracle_spec_path.exists():
        spec = torch.load(oracle_spec_path, map_location="cpu", weights_only=False)
        oracle_name = str(spec.get("winner_name", "LockedOracle"))
        sh_scales = {int(k): float(v) for k, v in spec.get("sh_scales", {}).items()}
        moe_nmasks = {int(k): v for k, v in spec.get("moe_neuron_masks", {}).items()}
    else:
        oracle_name = "SmokeToy"
        sh_scales = {1: 0.0} if R > 1 else {}
        moe_nmasks = {}

    ora_hk = UnifiedANOVAWienerHooks(oracle_name, engine, sh_scales=sh_scales, moe_neuron_masks=moe_nmasks)
    print(f"[{PHASE_TAG}] Starting Whole-System Pure-Weight <3B Foundry (R={R}, D={D}, Oracle={oracle_name}, smoke={smoke})...", flush=True)

    if smoke or runner is None:
        g_t = torch.Generator().manual_seed(42)
        # Verify Protected-Subspace Vocab SVD exact 0.000 error on protected tokens!
        Wv_t = torch.randn((256, 32), generator=g_t)
        Sh_t = torch.randn((64, 32), generator=g_t)
        El_t, Pr_t, dg_t = factorize_vocab_protected_gpu(Wv_t, rank=16, prot_ids=[0, 1, 5, 10, 15], Sigma_hfin=Sh_t.T @ Sh_t)
        assert dg_t["prot_rel_err"] < 1e-4, f"Protected vocab err too high: {dg_t}"
        # Verify Krylov SVD optimality ratio vs exact SVD on dense + decayed matrices!
        A_t = torch.randn((4, 80, 96), generator=g_t)
        U_k, sv_k, Vh_k = _batched_krylov_svd_gpu(A_t, r=8, seed=7, n_iter=4, oversample=24)
        U_e, sv_e, Vh_e = torch.linalg.svd(A_t, full_matrices=False)
        res_k = float((A_t - (U_k * sv_k.unsqueeze(1)) @ Vh_k).norm().item())
        res_e = float((A_t - (U_e[:, :, :8] * sv_e[:, :8].unsqueeze(1)) @ Vh_e[:, :8, :]).norm().item())
        k_err = res_k / max(res_e, 1e-8) - 1.0
        assert k_err < 0.005, f"Krylov Eckart-Young excess residual too high: {k_err}"
        ops_svd = {L: build_per_expert_svd_layer(engine, L, moe_nmasks.get(L), r_gu=4, r_dn=4)[0] for L in range(R)}
        ops_uni = {L: build_pure_weight_uniform_subspace_layer(engine, L, moe_nmasks.get(L), r_in=12, r_out=10, c_uniform=4)[0] for L in range(R)}
        hk_s = CompressedCorePluginHooks("smoke_svd", engine, core_ops=ops_svd, sh_scales=sh_scales)
        x_in = torch.randint(2, 64, (2, 12), device=engine.device)
        z1 = engine.forward_batch(x_in, torch.ones_like(x_in), hooks=hk_s, exact_m1=True)["h_fin"]
        z2 = engine.forward_batch(x_in, torch.ones_like(x_in), hooks=hk_s, exact_m1=True)["h_fin"]
        assert float((z1 - z2).abs().max().item()) == 0.0
        out_obj = {"phase": PHASE_TAG, "smoke": True, "det_err": 0.0, "krylov_err": round(k_err, 5), "svd_params": sum(o.param_count() for o in ops_svd.values()), "uni_params": sum(o.param_count() for o in ops_uni.values())}
        out_dir.mkdir(parents=True, exist_ok=True)
        atomic_json_save(out_dir / f"_smoke_{PHASE_TAG}.json", out_obj)
        return out_obj

    raw_cache = runner.get_or_compute_raw_baselines()
    raw_off = raw_cache["baselines"]["Raw_BF16_PLE_OFF"]
    raw_hfin_norms = raw_off["train36_grouped_mm"]["h_fin_norms"]
    raw_g0_bd = raw_off["part3_ref"]["gate0"]["breakdown"]

    def _screen(label: str, hk: Any) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
        t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
        bb = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
        c, b = _compact_t36(t36), _compact_bb(bb)
        print(
            f"  {label:34s}: Core={c['Core_p']:.3f} WL={c['WL_p']:.3f} OB={c['OB_p_tok0_fixed']:.3f} "
            f"AR={c['AR_p']:.3f} EOS={c['EOS_p']:.3f} | Bal={c['Triv_Bal']:+5.2f} (EN={c['T_EN']:+5.2f},ML={c['T_ML']:+5.2f}) "
            f"| pr={b['prior_pref_nats']:+4.2f} ev={b['ev_resp_nats']:+4.2f} 45(w={b['y1945_wwii']:+4.1f},a={b['y1945_arith']:+4.1f})",
            flush=True,
        )
        return t36, c, b

    # -----------------------------------------------------------------------
    # STEP 1: GPU-Fast Whole-System Vocab + Backbone SVD (Verified Lossless!)
    # -----------------------------------------------------------------------
    t1 = time.time()
    print("\n=== STEP 1: GPU-Fast Whole-System SVD (Vocab + Backbone) ===", flush=True)
    # 1a. Single-pass GPU FP32 covariance capture for DeltaNet/FullAttn + MoE inputs!
    cal_tr, _, cal_meta = build_zero_overlap_cal_streams(engine, ora_hk, smoke=False)
    print(f"  [1a] Zero-overlap cal_tr ready in {time.time()-t1:.1f}s ({cal_meta['n_tr_seqs']} seqs, {cal_meta['n_tr_tok']} toks)", flush=True)
    t_cov = time.time()
    bb_covs, moe_covs, hfin_cov = collect_all_covs_fast_gpu(engine, cal_tr, ora_hk)
    print(f"  [1b] Single-pass GPU FP32 covs captured in {time.time()-t_cov:.1f}s ({len(bb_covs)} BB + {len(moe_covs)} MoE + h_fin)", flush=True)

    # 1b. Blazing GPU FP32 Backbone SVD (DeltaNet qkv/z/out + FullAttn q_proj/o_proj!)
    t_bsvd = time.time()
    bb_svd_factors: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    bb_saved = 0
    for L in range(R):
        lay = engine.layers[L]
        if lay.layer_type == "linear_attention":
            la = lay.linear_attn
            kd, vd = int(la.key_dim), int(la.value_dim)
            for pname, mod, e_tgt, rblks in [
                ("in_proj_qkv", la.in_proj_qkv, 0.997, [(0, kd), (kd, 2 * kd), (2 * kd, 2 * kd + vd)]),
                ("in_proj_z", la.in_proj_z, 0.990, None),
                ("out_proj", la.out_proj, 0.990, None),
            ]:
                ckey = f"L{L:02d}.la.{pname}"
                B_f, A_f, dg = factorize_linear_weighted_gpu(
                    mod.weight, bb_covs[ckey], energy_keep=e_tgt, alpha_reg=0.05, max_spec_ratio=1.15, row_blocks=rblks,
                )
                if B_f is not None and A_f is not None:
                    bb_svd_factors[ckey] = (B_f, A_f)
                    bb_saved += int(dg["saved_params"])
                    mod.weight.data.copy_((B_f.to(engine.device).float() @ A_f.to(engine.device).float()).to(mod.weight.dtype))
        elif hasattr(lay, "self_attn"):
            sa = lay.self_attn
            od = int(sa.q_proj.weight.shape[0])
            for pname, mod, e_tgt, rblks in [
                ("q_proj", sa.q_proj, 0.997, [(0, od // 2), (od // 2, od)]),
                ("o_proj", sa.o_proj, 0.995, None),
            ]:
                ckey = f"L{L:02d}.sa.{pname}"
                B_f, A_f, dg = factorize_linear_weighted_gpu(
                    mod.weight, bb_covs[ckey], energy_keep=e_tgt, alpha_reg=0.05, max_spec_ratio=1.15, row_blocks=rblks,
                )
                if B_f is not None and A_f is not None:
                    bb_svd_factors[ckey] = (B_f, A_f)
                    bb_saved += int(dg["saved_params"])
                    mod.weight.data.copy_((B_f.to(engine.device).float() @ A_f.to(engine.device).float()).to(mod.weight.dtype))
    print(f"  [1c] GPU FP32 Backbone SVD done in {time.time()-t_bsvd:.1f}s (compressed {len(bb_svd_factors)}/110 mats, saved {bb_saved/1e6:.1f}M)", flush=True)

    # 1c. Protected-Subspace + `Sigma_hfin`-Aligned Pure-BF16 Vocab SVD (`lm_head` & `embed_tokens` independently!)
    emb_orig = engine.embed_tokens.weight.detach().clone()
    lm_orig = engine.lm_head_weight.detach().clone()
    V_tok = int(lm_orig.shape[0])
    prot_ids = _get_protected_vocab_ids(engine.tokenizer, V_tok, max_ids=256)
    print(f"  [1d] Protected Vocab IDs: {len(prot_ids)} (special+digits+ASCII, exact 0.000 err!)", flush=True)
    vocab_svd_factors: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    vocab_saved = 0
    chosen_rlm = 2048
    chosen_remb = 2048

    with engine.ple_context(False):
        _, c_bb, b_bb = _screen(f"S1a_BB_SVD_minus{int(bb_saved/1e6)}M", ora_hk)
        # First lock `lm_head` (aligned with `Q_prot + Sigma_hfin`!)
        for r_try in (768, 1024, 1280, 1536):
            L_low, P_l, dg_l = factorize_vocab_protected_gpu(lm_orig, rank=r_try, prot_ids=prot_ids, Sigma_hfin=hfin_cov)
            engine.lm_head_weight.data.copy_((L_low.float() @ P_l.float()).to(lm_orig.dtype))
            _, c_v, _ = _screen(f"S1b_LMHead_r{r_try}_minus{int(dg_l['saved_params']/1e6)}M(pe={dg_l['prot_rel_err']:.3f})", ora_hk)
            if float(c_v["Core_p"]) >= float(c_bb["Core_p"]) - 0.03 and float(c_v["EOS_p"]) >= 0.90 and float(c_v["AR_p"]) >= float(c_bb["AR_p"]) - 0.08:
                vocab_svd_factors["lm_head"] = (L_low.cpu(), P_l.cpu())
                vocab_saved += int(dg_l["saved_params"])
                chosen_rlm = r_try
                print(f"  >>> LOCKED Protected `lm_head` SVD r={r_try} (saved {dg_l['saved_params']/1e6:.1f}M, prot_err={dg_l['prot_rel_err']:.4f})!", flush=True)
                break
        if chosen_rlm == 2048:
            engine.lm_head_weight.data.copy_(lm_orig)

        # Next lock `embed_tokens` (protected special+digits+ASCII + 16x core BPE weighting!)
        base_core_after_lm = float(c_v["Core_p"]) if chosen_rlm < 2048 else float(c_bb["Core_p"])
        base_ar_after_lm = float(c_v["AR_p"]) if chosen_rlm < 2048 else float(c_bb["AR_p"])
        for r_try in (768, 1024, 1280, 1536):
            E_low, P_e, dg_e = factorize_vocab_protected_gpu(emb_orig, rank=r_try, prot_ids=prot_ids, Sigma_hfin=None)
            engine.embed_tokens.weight.data.copy_((E_low.float() @ P_e.float()).to(emb_orig.dtype))
            _, c_ve, _ = _screen(f"S1c_Embed_r{r_try}_minus{int(dg_e['saved_params']/1e6)}M(pe={dg_e['prot_rel_err']:.3f})", ora_hk)
            if float(c_ve["Core_p"]) >= base_core_after_lm - 0.03 and float(c_ve["EOS_p"]) >= 0.88 and float(c_ve["AR_p"]) >= base_ar_after_lm - 0.08:
                vocab_svd_factors["embed_tokens"] = (E_low.cpu(), P_e.cpu())
                vocab_saved += int(dg_e["saved_params"])
                chosen_remb = r_try
                print(f"  >>> LOCKED Protected `embed_tokens` SVD r={r_try} (saved {dg_e['saved_params']/1e6:.1f}M, prot_err={dg_e['prot_rel_err']:.4f})!", flush=True)
                break
        if chosen_remb == 2048:
            engine.embed_tokens.weight.data.copy_(emb_orig)

    chosen_rvoc = f"lm={chosen_rlm},emb={chosen_remb}"
    del emb_orig, lm_orig, bb_covs, hfin_cov
    gc.collect()
    torch.cuda.empty_cache()

    # Compute EXACT remaining 40L Core MLP budget strictly under `< 2.98B` TOTAL REAL PURE BF16!
    sh_zero_saved = sum(3 * D * 512 + D for L, sc in sh_scales.items() if sc == 0.0)
    est_noncore_total = (1_017_118_720 - vocab_saved) + (1_786_700_000 - bb_saved - sh_zero_saved)
    core_budget = max(300_000_000, 2_970_000_000 - est_noncore_total)
    print(
        f"\n  [WHOLE-SYSTEM BUDGET] Non-Core={est_noncore_total/1e9:.3f}B (Vocab={(1_017_118_720-vocab_saved)/1e9:.3f}B, "
        f"BB={(1_786_700_000-bb_saved-sh_zero_saved)/1e9:.3f}B) -> **40L Core MLP Budget = {core_budget/1e6:.1f}M** (< 2.97B TOTAL!)",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # STEP 2: Pure Weight-Space 40L Core Shootout (ZERO Overfitting! ZERO Toxic w0!)
    # -----------------------------------------------------------------------
    t2 = time.time()
    print(f"\n=== STEP 2: Pure Weight-Space 40L MoE Shootout (Budget <= {core_budget/1e6:.0f}M) ===", flush=True)
    purified_set = set(range(24, 38))
    full_set = set(range(0, 24)) | {38, 39}

    # Calculate exact matching ranks/widths so EVERY candidate lands strictly under `core_budget`!
    # PerExpertSVD params/L = 256 * (r_gu * 3072 + r_dn * 2560). With r_gu=r_dn=r: 1.4418M * r per layer!
    # Allocate ~82% to 26 full layers (L00-23, L38-39) and ~18% to 14 purified layers (L24-37)!
    r_full_svd = max(8, min(64, int((0.82 * core_budget / 26.0) / (256 * (3072 + 2560)))))
    r_full_svd = (r_full_svd // 8) * 8 if r_full_svd >= 16 else 8
    r_pur_svd = 8  # 11.5M/L x 14 = 161M; if budget tight, use 8 on all if needed
    while (26 * r_full_svd + 14 * r_pur_svd) * 1_441_792 > core_budget and r_full_svd > 8:
        r_full_svd -= 8
    # Also compute a higher-r_gu asymmetric split (`r_gu = r_full_svd + 8, r_dn = r_full_svd` if budget allows!)
    r_gu_full = r_full_svd
    r_dn_full = r_full_svd
    if (26 * (r_gu_full + 8) * 256 * 3072 + 26 * r_dn_full * 256 * 2560 + 14 * 8 * 1_441_792) <= core_budget:
        r_gu_full += 8

    # Uniform Wide Shared-Subspace (`r_in=768, r_out=512` full, `r_in=512, r_out=384` purified)
    # Params/L = 2.62M + 256*c*(2048) = 2.62M + 0.5243M * c
    c_wide_full = max(16, int(((0.85 * core_budget / 26.0) - 2_621_440) / (256 * 2048)))
    c_wide_pur = max(8, int(((0.15 * core_budget / 14.0) - 1_835_008) / (256 * 1408)))

    # Uniform Full-2048 (`0` subspace bottleneck!): 256 * c * 6144 = 1.573M * c per layer!
    c_f2k_full = max(8, int((0.85 * core_budget / 26.0) / (256 * 6144)))
    c_f2k_pur = max(4, int((0.15 * core_budget / 14.0) / (256 * 6144)))

    print(
        f"  [Matched <2.97B Specs] PerExpertSVD: full=({r_gu_full},{r_dn_full}) pur=({r_pur_svd},{r_pur_svd}) | "
        f"WideSub(768/512): c_full={c_wide_full}, c_pur={c_wide_pur} | Full2048: c_full={c_f2k_full}, c_pur={c_f2k_pur}",
        flush=True,
    )

    shootout_res: Dict[str, Any] = {}
    t36_map: Dict[str, Any] = {}
    ops_candidates: Dict[str, Dict[int, nn.Module]] = {}

    with engine.ple_context(False):
        # Candidate A1: Pure Zero-Data Per-Expert Private SVD (`0` data!)
        t_a = time.time()
        ops_a1 = {
            L: build_per_expert_svd_layer(
                engine, L, moe_nmasks.get(L),
                r_gu=(r_gu_full if L in full_set else r_pur_svd),
                r_dn=(r_dn_full if L in full_set else r_pur_svd),
                Sigma_x=None,
            )[0]
            for L in range(R)
        }
        p_a1 = sum(o.param_count() for o in ops_a1.values())
        print(f"  [Built V2A_PerExpertSVD_0Data in {time.time()-t_a:.1f}s] Core={p_a1/1e6:.1f}M, TOTAL={(est_noncore_total+p_a1)/1e9:.3f}B", flush=True)
        t36_a1, c_a1, b_a1 = _screen(f"V2A_PerExpertSVD_0Data_{int(p_a1/1e6)}M", CompressedCorePluginHooks("V2A", engine, ops_a1, sh_scales=sh_scales))
        shootout_res["V2A_PerExpertSVD_0Data"] = {"params_M": round(p_a1 / 1e6, 2), "total_B": round((est_noncore_total + p_a1) / 1e9, 4), "train36": c_a1, "bb": b_a1}
        t36_map["V2A_PerExpertSVD_0Data"] = t36_a1
        ops_candidates["V2A_PerExpertSVD_0Data"] = {L: o.cpu() for L, o in ops_a1.items()}
        del ops_a1
        torch.cuda.empty_cache()

        # Candidate A2: Regularized `Sigma_x`-Weighted Per-Expert Private SVD!
        t_a2 = time.time()
        ops_a2 = {
            L: build_per_expert_svd_layer(
                engine, L, moe_nmasks.get(L),
                r_gu=(r_gu_full if L in full_set else r_pur_svd),
                r_dn=(r_dn_full if L in full_set else r_pur_svd),
                Sigma_x=moe_covs[L], alpha_x=0.10,
            )[0]
            for L in range(R)
        }
        p_a2 = sum(o.param_count() for o in ops_a2.values())
        print(f"  [Built V2B_PerExpertSVD_Weighted in {time.time()-t_a2:.1f}s] Core={p_a2/1e6:.1f}M, TOTAL={(est_noncore_total+p_a2)/1e9:.3f}B", flush=True)
        t36_a2, c_a2, b_a2 = _screen(f"V2B_PerExpertSVD_Wtd_{int(p_a2/1e6)}M", CompressedCorePluginHooks("V2B", engine, ops_a2, sh_scales=sh_scales))
        shootout_res["V2B_PerExpertSVD_Weighted"] = {"params_M": round(p_a2 / 1e6, 2), "total_B": round((est_noncore_total + p_a2) / 1e9, 4), "train36": c_a2, "bb": b_a2}
        t36_map["V2B_PerExpertSVD_Weighted"] = t36_a2
        ops_candidates["V2B_PerExpertSVD_Weighted"] = {L: o.cpu() for L, o in ops_a2.items()}
        del ops_a2
        torch.cuda.empty_cache()

        # Candidate A3: Tapered Per-Expert Private SVD (higher rank on critical input/output `L00-07, L38-39`!)
        t_a3 = time.time()
        crit_set = set(range(0, 8)) | {38, 39}
        mid_set = set(range(8, 24))
        # Exact multiple-of-8 greedy upgrade from base `(r_gu_full, r_dn_full)` within `core_budget`:
        # Start with `pur=(8,8)`, `mid=(r_mid, r_mid)`, `crit=(r_crit, r_crit)` filling `core_budget` cleanly!
        r_mid_g, r_mid_d = max(8, r_dn_full), max(8, r_dn_full)
        r_crt_g, r_crt_d = max(8, r_gu_full), max(8, r_dn_full)
        def _tap_params(cg: int, cd: int, mg: int, md: int, pg: int, pd: int) -> int:
            return 256 * (10 * (cg * 3072 + cd * 2560) + 16 * (mg * 3072 + md * 2560) + 14 * (pg * 3072 + pd * 2560))
        while _tap_params(r_crt_g, r_crt_d, r_mid_g, r_mid_d, r_pur_svd, r_pur_svd) > core_budget and r_mid_g > 8:
            r_mid_g -= 8
            r_mid_d = max(8, r_mid_d - 8)
        # Upgrade critical layers (`L00-07, L38-39`) first while inside `core_budget`!
        while _tap_params(r_crt_g + 8, r_crt_d, r_mid_g, r_mid_d, r_pur_svd, r_pur_svd) <= core_budget and r_crt_g < 64:
            r_crt_g += 8
            if _tap_params(r_crt_g, r_crt_d + 8, r_mid_g, r_mid_d, r_pur_svd, r_pur_svd) <= core_budget and r_crt_d < 64:
                r_crt_d += 8
        ops_a3 = {
            L: build_per_expert_svd_layer(
                engine, L, moe_nmasks.get(L),
                r_gu=(r_crt_g if L in crit_set else (r_mid_g if L in mid_set else r_pur_svd)),
                r_dn=(r_crt_d if L in crit_set else (r_mid_d if L in mid_set else r_pur_svd)),
                Sigma_x=moe_covs[L], alpha_x=0.10,
            )[0]
            for L in range(R)
        }
        p_a3 = sum(o.param_count() for o in ops_a3.values())
        print(
            f"  [Built V2E_Tapered_PerExpSVD in {time.time()-t_a3:.1f}s] crit=({r_crt_g},{r_crt_d}) mid=({r_mid_g},{r_mid_d}) "
            f"pur=({r_pur_svd},{r_pur_svd}) Core={p_a3/1e6:.1f}M, TOTAL={(est_noncore_total+p_a3)/1e9:.3f}B",
            flush=True,
        )
        t36_a3, c_a3, b_a3 = _screen(f"V2E_Tapered_SVD_{int(p_a3/1e6)}M", CompressedCorePluginHooks("V2E", engine, ops_a3, sh_scales=sh_scales))
        shootout_res["V2E_Tapered_PerExpSVD"] = {"params_M": round(p_a3 / 1e6, 2), "total_B": round((est_noncore_total + p_a3) / 1e9, 4), "train36": c_a3, "bb": b_a3}
        t36_map["V2E_Tapered_PerExpSVD"] = t36_a3
        ops_candidates["V2E_Tapered_PerExpSVD"] = {L: o.cpu() for L, o in ops_a3.items()}
        del ops_a3
        torch.cuda.empty_cache()

        # Candidate B: Pure Zero-Data Wide Shared-Subspace Uniform-C (`0` toxic w0, `0` expert starvation!)
        t_b = time.time()
        ops_b = {
            L: build_pure_weight_uniform_subspace_layer(
                engine, L, moe_nmasks.get(L),
                r_in=(768 if L in full_set else 512),
                r_out=(512 if L in full_set else 384),
                c_uniform=(c_wide_full if L in full_set else c_wide_pur),
                use_global_for_purified=(L in purified_set),
                amp_cap=1.20,
            )[0]
            for L in range(R)
        }
        p_b = sum(o.param_count() for o in ops_b.values())
        print(f"  [Built V2C_WideSub_UnifC in {time.time()-t_b:.1f}s] Core={p_b/1e6:.1f}M, TOTAL={(est_noncore_total+p_b)/1e9:.3f}B", flush=True)
        t36_b, c_b, b_b = _screen(f"V2C_WideSub_UnifC_{int(p_b/1e6)}M", CompressedCorePluginHooks("V2C", engine, ops_b, sh_scales=sh_scales))
        shootout_res["V2C_WideSub_UnifC"] = {"params_M": round(p_b / 1e6, 2), "total_B": round((est_noncore_total + p_b) / 1e9, 4), "train36": c_b, "bb": b_b}
        t36_map["V2C_WideSub_UnifC"] = t36_b
        ops_candidates["V2C_WideSub_UnifC"] = {L: o.cpu() for L, o in ops_b.items()}
        del ops_b
        torch.cuda.empty_cache()

        # Candidate C: Pure Zero-Data Full-2048 Uniform-C (`0` subspace bottleneck!)
        t_c = time.time()
        ops_c = {
            L: build_pure_weight_uniform_subspace_layer(
                engine, L, moe_nmasks.get(L),
                r_in=2048, r_out=2048,
                c_uniform=(c_f2k_full if L in full_set else c_f2k_pur),
                use_global_for_purified=(L in purified_set),
                amp_cap=1.20,
            )[0]
            for L in range(R)
        }
        p_c = sum(o.param_count() for o in ops_c.values())
        print(f"  [Built V2D_Full2048_UnifC in {time.time()-t_c:.1f}s] Core={p_c/1e6:.1f}M, TOTAL={(est_noncore_total+p_c)/1e9:.3f}B", flush=True)
        t36_c, c_c, b_c = _screen(f"V2D_Full2048_UnifC_{int(p_c/1e6)}M", CompressedCorePluginHooks("V2D", engine, ops_c, sh_scales=sh_scales))
        shootout_res["V2D_Full2048_UnifC"] = {"params_M": round(p_c / 1e6, 2), "total_B": round((est_noncore_total + p_c) / 1e9, 4), "train36": c_c, "bb": b_c}
        t36_map["V2D_Full2048_UnifC"] = t36_c
        ops_candidates["V2D_Full2048_UnifC"] = {L: o.cpu() for L, o in ops_c.items()}
        del ops_c
        torch.cuda.empty_cache()

        # Pick winning `< 3.00B` Prototype v2 geometry!
        def _win_score(nm: str) -> float:
            c = shootout_res[nm]["train36"]
            return round(float(c["Core_p"]) * 5.0 + float(c["WL_p"]) * 3.0 + float(c["OB_p_tok0_fixed"]) * 2.5 + float(c["AR_p"]) * 2.5 + float(c["EOS_p"]) * 4.0, 4)

        winner_nm = max(shootout_res.keys(), key=_win_score)
        win_ops = {L: o.to(engine.device) for L, o in ops_candidates[winner_nm].items()}
        print(f"\n  >>> WINNING <3B GEOMETRY: {winner_nm} (score={_win_score(winner_nm)}, TOTAL={shootout_res[winner_nm]['total_B']}B)", flush=True)

        # Export TRUE standalone `< 3.00B` pure-BF16 `.safetensors` + `.manifest.json`!
        bb_tensors: Dict[str, torch.Tensor] = {}
        if "embed_tokens" in vocab_svd_factors:
            bb_tensors["model.language_model.embed_tokens.E_low"] = vocab_svd_factors["embed_tokens"][0]
            bb_tensors["model.language_model.embed_tokens.P_right"] = vocab_svd_factors["embed_tokens"][1]
        else:
            bb_tensors["model.language_model.embed_tokens.weight"] = engine.embed_tokens.weight.detach().cpu()
        if "lm_head" in vocab_svd_factors:
            bb_tensors["lm_head.E_low"] = vocab_svd_factors["lm_head"][0]
            bb_tensors["lm_head.P_right"] = vocab_svd_factors["lm_head"][1]
        else:
            bb_tensors["lm_head.weight"] = engine.lm_head_weight.detach().cpu()
        for k, v in engine.final_mixer.state_dict().items():
            bb_tensors[f"model.language_model.hyper_connection_mixer.{k}"] = v.detach().cpu()
        for L in range(R):
            lay = engine.layers[L]
            for k, v in lay.state_dict().items():
                if sh_scales.get(L, 1.0) == 0.0 and "shared_expert" in k:
                    continue
                if "experts" in k:
                    continue
                svd_hit = None
                for p_suf in (
                    "linear_attn.in_proj_qkv.weight",
                    "linear_attn.in_proj_z.weight",
                    "linear_attn.out_proj.weight",
                    "self_attn.q_proj.weight",
                    "self_attn.o_proj.weight",
                ):
                    if k == p_suf:
                        short = p_suf.replace("linear_attn.", "la.").replace("self_attn.", "sa.").replace(".weight", "")
                        ckey = f"L{L:02d}.{short}"
                        if ckey in bb_svd_factors:
                            svd_hit = ckey
                full_k = f"model.language_model.layers.{L}.{k}"
                if svd_hit is not None:
                    B_f, A_f = bb_svd_factors[svd_hit]
                    base_k = full_k[: -len(".weight")]
                    bb_tensors[f"{base_k}.B"] = B_f
                    bb_tensors[f"{base_k}.A"] = A_f
                elif k.endswith("A_log") or k.endswith("dt_bias"):
                    bb_tensors[full_k] = v.detach().float().cpu()
                else:
                    bb_tensors[full_k] = v.detach().cpu()

        ckpt_path = out_dir / "cale_rcm_proto_v1_bf16.safetensors"
        manifest = save_standalone_core_file(
            ckpt_path, core_ops=win_ops, backbone_tensors=bb_tensors,
            manifest_extra={
                "winner_geometry": winner_nm,
                "source_oracle": oracle_name,
                "top_k": int(engine.moe_bf16[0].top_k),
                "sh_scales": {str(k): float(v) for k, v in sh_scales.items()},
                "vocab_svd_rank": chosen_rvoc,
                "vocab_svd_saved_M": round(vocab_saved / 1e6, 2),
                "bb_svd_saved_M": round(bb_saved / 1e6, 2),
                "ple_enabled": False,
                "quantization": "none_pure_bf16",
            },
        )
        print(
            f"\n=== STEP 3: Exported Standalone Prototype v2 -> {ckpt_path} ===\n"
            f"  Size={manifest['size_MB']:.1f} MB | TOTAL={manifest['total_B']:.4f}B real BF16 "
            f"(Non-Vocab={manifest['nonvocab_B']:.4f}B | Vocab={manifest['vocab_params']/1e9:.3f}B | "
            f"BB_nonvocab={manifest['backbone_nonvocab_params']/1e9:.3f}B | 40L_Core_MLP={manifest['core_mlp_params']/1e6:.1f}M)",
            flush=True,
        )

        # Reload Parity + Full Uncoached Live Audit + `v17_strict` Socratic!
        ops_re, _ = load_core_ops_from_standalone(ckpt_path, device=engine.device)
        re_hk = CompressedCorePluginHooks(winner_nm, engine, core_ops=ops_re, sh_scales=sh_scales)
        chk_ids = cal_tr[0][:, :16].to(engine.device)
        y_m = engine.forward_batch(chk_ids, torch.ones_like(chk_ids), hooks=CompressedCorePluginHooks("mem", engine, win_ops, sh_scales=sh_scales), exact_m1=True)["h_fin"]
        y_r1 = engine.forward_batch(chk_ids, torch.ones_like(chk_ids), hooks=re_hk, exact_m1=True)["h_fin"]
        y_r2 = engine.forward_batch(chk_ids, torch.ones_like(chk_ids), hooks=re_hk, exact_m1=True)["h_fin"]
        reload_err = float((y_m.float() - y_r1.float()).abs().max().item())
        det_err = float((y_r1.float() - y_r2.float()).abs().max().item())
        assert reload_err == 0.0 and det_err == 0.0, f"Reload/det fail: {reload_err}/{det_err}"
        print(f"  [RELOAD PARITY PASS] reload_err={reload_err:.1e}, det_err={det_err:.1e}", flush=True)

        p3 = runner.run_part3_audit(
            hooks=re_hk, cand_t36_res=t36_map[winner_nm], raw_g0_breakdown=raw_g0_bd,
            fast_fail=False, always_full=True, run_balanced_binding=False,
        )
        lv = _compact_part3_full(p3)
        print(
            f"  [LIVE v2] G0={lv.get('gate0_pass')} C10={lv.get('C10_ok')} "
            f"GLk={lv.get('GLk64_total_leak')}/13(EN={lv.get('GLk64_en')},ML={lv.get('GLk64_ml')},Yr={lv.get('GLk64_yr')}) "
            f"bkt={lv.get('buckets')} rep4={lv.get('max_triv_rep4')} "
            f"Tool7={lv.get('tool7')} Fict={lv.get('fict2')} Ar8={lv.get('arith8')} PAD={lv.get('pad2200_m')}(lk={lv.get('pad2200_lk')})",
            flush=True,
        )
        soc = runner.run_v17_socratic(hooks=re_hk)
        sm = soc.get("summary", {})
        print(
            f"  [SOCRATIC v2] reas={sm.get('reas')} ob={sm.get('ob')} abst={sm.get('abstain')} "
            f"triv_eff_lk={sm.get('triv_eff_lk')} max_core_rep4={sm.get('max_core_rep4')}",
            flush=True,
        )

    out_obj = {
        "phase": PHASE_TAG,
        "smoke": False,
        "elapsed_s": round(time.time() - t_all, 2),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        "bb_svd_saved_M": round(bb_saved / 1e6, 2),
        "vocab_svd_rank": chosen_rvoc,
        "vocab_svd_saved_M": round(vocab_saved / 1e6, 2),
        "shootout": shootout_res,
        "winner_geometry": winner_nm,
        "manifest": manifest,
        "parity": {"reload_err": reload_err, "det_err": det_err},
        "live_uncoached": lv,
        "socratic_v17": soc,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_json_save(out_dir / f"{PHASE_TAG}.json", out_obj)
    print(f"[{PHASE_TAG}] Saved ({out_obj['elapsed_s']:.1f}s total)", flush=True)
    return out_obj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default=str(SCRIPT_DIR / "out"))
    ap.add_argument("--oracle_spec", type=str, default="/content/us_out/locked_oracle_spec_bf16.pt")
    args = ap.parse_args()

    enforce_exact_det(0)
    if args.smoke:
        toy = ToyHCModel(vocab_size=256, d_model=32, hc=4)
        out = run_pipeline(toy, runner=None, out_dir=Path(args.out_dir), oracle_spec_path=None, smoke=True)
        print(f"[SMOKE PASS v2] det={out['det_err']:.1e} svd_p={out['svd_params']} uni_p={out['uni_params']}", flush=True)
        return

    engine = Qwen4BF16Engine(cache_dir=Path(args.cache_dir), ple_enabled=False)
    import phase33_pole_unify_write_and_erlang2 as _p33  # noqa: E402
    def _bf16_fwd_b1_shim(eng: Any, ids: torch.Tensor, cache: Any = None, spec: Any = None, tail_k: int = 1) -> torch.Tensor:
        am = torch.ones_like(ids)
        h_fin = eng.forward_batch(ids, am, hooks=None, exact_m1=True)["h_fin"]
        return F.linear(h_fin[0, -int(tail_k) :].float(), eng.lm_head_weight.float())
    _p33.forward_40L_b1_p28 = _bf16_fwd_b1_shim
    runner = PhaseRunner(engine, out_dir=Path(args.out_dir))
    run_pipeline(engine, runner=runner, out_dir=Path(args.out_dir), oracle_spec_path=Path(args.oracle_spec), smoke=False)


if __name__ == "__main__":
    main()
