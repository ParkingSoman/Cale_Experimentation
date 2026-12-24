#!/usr/bin/env python3
"""Pure Static 336-Head & 4-Door Wiring Skeleton for Qwen3.5 (and general Hybrid/Transformer models).

ZERO forward passes, ZERO tokens, ZERO probing, ZERO arbitrary tuning constants, ZERO scipy.
Works dynamically for any model depth, width, GQA ratio, Full-Attention, or Gated DeltaNet layout.

Captures ALL 4 Head Doors for EVERY routing head in float32/float64 with exact RMSNorm `(1 + weight)`
folded cleanly:
  1. Source Reading Door:
       - Full-Attention: folded K_kv, V_kv (with k_norm `(1 + w)` and input_layernorm `(1 + w)`)
       - Gated DeltaNet: folded K, V (with conv1d filter gain), write door `beta`, retention door `alpha`
  2. Receiving Query & Output-Gate Door:
       - Full-Attention: folded Q (with q_norm `(1 + w)`) and per-head output gate `Gate` from q_proj
         (resolves shared-KV collapse where heads sharing a GQA KV group previously looked identical!)
       - Gated DeltaNet: folded Q (with conv1d filter gain) and output gate `z` (`in_proj_z`)
  3. Downstream Writing Door:
       - Full-Attention: `o_proj` slice `W_out[h]` -> all downstream switches' folded Gate & Up doors (`b >= r_h`)
       - Gated DeltaNet: `out_proj` slice `W_out[h]` (with gated norm gain) -> all downstream switches (`b >= r_h`)
  4. Exact Causal Head-to-Head Direct Wire Composition (`H2H[h1, h2]` for `r1 < r2`):
       - Dimensionless enrichment over isotropic chance `sqrt(D) * ||A_h2 @ W_out_h1||_F / (||A_h2||_F ||W_out_h1||_F)`
         across every sub-door (`K, V, Q, Gate/z, beta, alpha`).

Exact Symmetry Invariances (verified to < 1e-5, 0.0 run-to-run determinism with TF32=False):
  - SwiGLU wire rescaling `D_c` (`W_up[m] -> c_m W_up[m]`, `W_down[:, m] -> W_down[:, m] / c_m`)
  - Neuron permutation `Pi` (arbitrary switch reordering inside every block)
  - Highway orthogonal rotation `Q` (`R -> R Q^T`, `W -> Q W`)
  - Internal head-channel orthogonal rotations `U` and scalar door rescalings
  - Exact 0.0 isotropic baseline across different head dimensions (`d_sub = 1, 128, 256`) via
    trace-free centered Linear CKA (`M_A = A^T A - (||A||_F^2 / D) I_D`).

Unsupervised Head-Branch Discovery (ZERO pre-picked labels, ZERO hand-picked k):
  - Evaluates Spectral Clustering (normalized Laplacian, deterministic 0-seed farthest-first k-means)
    and Exact Deterministic UPGMA Hierarchical Clustering across `k = 2..16` by Newman-Girvan
    modularity Q, mean silhouette score, eigengap, and cross-view ARI robustness.
  - ONLY AFTER unsupervised clusters are locked, overlays read-only Step 2 functional scores
    (`step2_mixer_marks_xray.json`) to reveal every natural branch in the model.
"""
import argparse
import gc
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(SCRIPT_DIR)
for p in (SCRIPT_DIR, PARENT_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)


def set_exact_determinism() -> None:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# =============================================================================
# 1. Clean Modular Door Extractors (Importable for local_sym & Giant-Model Reuse)
# =============================================================================
@torch.no_grad()
def extract_full_attn_head_doors(
    q_w: torch.Tensor,
    k_w: torch.Tensor,
    v_w: torch.Tensor,
    o_w: torch.Tensor,
    in_ln_w: Optional[torch.Tensor] = None,
    q_norm_w: Optional[torch.Tensor] = None,
    k_norm_w: Optional[torch.Tensor] = None,
    head_dim: Optional[int] = None,
    rung: int = 0,
    zero_centered_rmsnorm: bool = True,
) -> List[Dict[str, Any]]:
    """Extract all 4-door folded matrices in float32 for every Full-Attention head in one block.

    Supports both Qwen3.5 gated `q_proj` (`out_features == 2 * H_q * hd`) and standard
    non-gated `q_proj` (`out_features == H_q * hd`, in which case `gate` is omitted).
    If `in_ln_w` is None, assumes weights are already folded into highway coordinates.
    """
    q_f = q_w.detach().float()
    k_f = k_w.detach().float()
    v_f = v_w.detach().float()
    o_f = o_w.detach().float()
    D = int(q_f.shape[1])

    if in_ln_w is not None:
        gi = (1.0 + in_ln_w.detach().float()) if zero_centered_rmsnorm else in_ln_w.detach().float()
        q_f = q_f * gi.unsqueeze(0)
        k_f = k_f * gi.unsqueeze(0)
        v_f = v_f * gi.unsqueeze(0)

    if head_dim is None:
        if q_norm_w is not None:
            head_dim = int(q_norm_w.numel())
        elif k_norm_w is not None:
            head_dim = int(k_norm_w.numel())
        else:
            raise ValueError("head_dim must be provided when q_norm_w and k_norm_w are None")
    hd = int(head_dim)

    has_output_gate = (int(q_f.shape[0]) == 2 * int(o_f.shape[1]))
    H_q = int(o_f.shape[1]) // hd
    H_kv = int(k_f.shape[0]) // hd
    kv_group = max(1, H_q // H_kv)

    if has_output_gate:
        q_and_gate = q_f.view(H_q, 2, hd, D)
        Wq_all = q_and_gate[:, 0, :, :]      # (H_q, hd, D)
        Wgate_all = q_and_gate[:, 1, :, :]   # (H_q, hd, D)
    else:
        Wq_all = q_f.view(H_q, hd, D)
        Wgate_all = None

    Wk_all = k_f.view(H_kv, hd, D)
    Wv_all = v_f.view(H_kv, hd, D)
    Wo_all = o_f.view(D, H_q, hd)

    if q_norm_w is not None:
        gq = (1.0 + q_norm_w.detach().float()) if zero_centered_rmsnorm else q_norm_w.detach().float()
        Wq_all = Wq_all * gq.view(1, hd, 1)
    if k_norm_w is not None:
        gk = (1.0 + k_norm_w.detach().float()) if zero_centered_rmsnorm else k_norm_w.detach().float()
        Wk_all = Wk_all * gk.view(1, hd, 1)

    doors: List[Dict[str, Any]] = []
    for h in range(H_q):
        kv_h = h // kv_group
        entry: Dict[str, Any] = {
            "rung": int(rung),
            "kind": "full_attn",
            "head": int(h),
            "id": f"L{rung:02d}_FAh{h:02d}",
            "kv_group_idx": int(kv_h),
            "K": Wk_all[kv_h].contiguous(),        # (hd, D)
            "V": Wv_all[kv_h].contiguous(),        # (hd, D)
            "Q": Wq_all[h].contiguous(),           # (hd, D)
            "gate": Wgate_all[h].contiguous() if Wgate_all is not None else None,  # (hd, D)
            "beta": None,
            "alpha": None,
            "O": Wo_all[:, h, :].contiguous(),     # (D, hd)
            "deltanet_static_retention": None,
            "conv_lag0_frac": None,
        }
        doors.append(entry)
    return doors


@torch.no_grad()
def extract_deltanet_head_doors(
    qkv_w: torch.Tensor,
    z_w: torch.Tensor,
    a_w: torch.Tensor,
    b_w: torch.Tensor,
    o_w: torch.Tensor,
    key_dim: int,
    value_dim: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    in_ln_w: Optional[torch.Tensor] = None,
    conv1d_w: Optional[torch.Tensor] = None,
    out_norm_w: Optional[torch.Tensor] = None,
    A_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    rung: int = 0,
    zero_centered_rmsnorm: bool = True,
) -> List[Dict[str, Any]]:
    """Extract all 4-door folded matrices in float32 for every Gated DeltaNet head in one block."""
    qkv_f = qkv_w.detach().float()
    z_f = z_w.detach().float()
    a_f = a_w.detach().float()
    b_f = b_w.detach().float()
    o_f = o_w.detach().float()
    D = int(qkv_f.shape[1])

    if in_ln_w is not None:
        gi = (1.0 + in_ln_w.detach().float()) if zero_centered_rmsnorm else in_ln_w.detach().float()
        qkv_f = qkv_f * gi.unsqueeze(0)
        z_f = z_f * gi.unsqueeze(0)
        a_f = a_f * gi.unsqueeze(0)
        b_f = b_f * gi.unsqueeze(0)

    conv_lag0_per_ch = None
    if conv1d_w is not None:
        wc = conv1d_w.detach().float()  # (C, 1, K)
        if wc.ndim == 3:
            wc = wc[:, 0, :]  # (C, K)
        ch_gain = wc.norm(dim=-1).clamp_min(1e-12)  # exact L2 filter energy gain per channel
        qkv_f = qkv_f * ch_gain.unsqueeze(1)
        lag0_e = wc[:, -1].pow(2)
        tot_e = wc.pow(2).sum(dim=-1).clamp_min(1e-12)
        conv_lag0_per_ch = lag0_e / tot_e

    Wq_flat, Wk_flat, Wv_flat = torch.split(qkv_f, [key_dim, key_dim, value_dim], dim=0)
    H_v = int(num_v_heads)
    hk = int(head_k_dim)
    hv = int(head_v_dim)
    H_k = int(key_dim) // hk
    kv_rep = max(1, H_v // H_k)

    Wq_all = Wq_flat.view(H_k, hk, D)
    Wk_all = Wk_flat.view(H_k, hk, D)
    Wv_all = Wv_flat.view(H_v, hv, D)
    Wz_all = z_f.view(H_v, hv, D)
    Wo_all = o_f.view(D, H_v, hv)

    if out_norm_w is not None:
        nw = out_norm_w.detach().float()
        # Qwen3_5RMSNormGated initializes weight to ones (standard scale, not zero-centered)
        if nw.numel() == hv:
            Wo_all = Wo_all * nw.view(1, 1, hv)
        elif nw.numel() == H_v * hv:
            Wo_all = Wo_all * nw.view(1, H_v, hv)

    static_alpha = None
    if A_log is not None and dt_bias is not None:
        g0 = -A_log.detach().float().exp() * torch.nn.functional.softplus(dt_bias.detach().float())
        static_alpha = g0.exp().clamp(0.0, 1.0)

    conv_q_lag0 = conv_k_lag0 = conv_v_lag0 = None
    if conv_lag0_per_ch is not None:
        cq, ck, cv = torch.split(conv_lag0_per_ch, [key_dim, key_dim, value_dim], dim=0)
        conv_q_lag0 = cq.view(H_k, hk).mean(dim=1)
        conv_k_lag0 = ck.view(H_k, hk).mean(dim=1)
        conv_v_lag0 = cv.view(H_v, hv).mean(dim=1)

    doors: List[Dict[str, Any]] = []
    for h in range(H_v):
        kh = h // kv_rep
        lag0_val = None
        if conv_q_lag0 is not None:
            lag0_val = float((conv_q_lag0[kh] + conv_k_lag0[kh] + conv_v_lag0[h]).item() / 3.0)
        doors.append({
            "rung": int(rung),
            "kind": "deltanet",
            "head": int(h),
            "id": f"L{rung:02d}_DNh{h:02d}",
            "kv_group_idx": int(kh),
            "K": Wk_all[kh].contiguous(),                 # (hk, D)
            "V": Wv_all[h].contiguous(),                  # (hv, D)
            "Q": Wq_all[kh].contiguous(),                 # (hk, D)
            "gate": Wz_all[h].contiguous(),               # (hv, D) output gate z
            "beta": b_f[h : h + 1, :].contiguous(),       # (1, D) write door
            "alpha": a_f[h : h + 1, :].contiguous(),      # (1, D) retention door
            "O": Wo_all[:, h, :].contiguous(),            # (D, hv)
            "deltanet_static_retention": float(static_alpha[h].item()) if static_alpha is not None else None,
            "conv_lag0_frac": lag0_val,
        })
    return doors


@torch.no_grad()
def extract_all_model_doors_and_mlps(
    text_model: nn.Module,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, torch.Tensor]]]:
    """Dynamically extract all routing head doors and folded MLP switch weights from any Qwen3.5 backbone."""
    all_doors: List[Dict[str, Any]] = []
    mlp_blocks: List[Dict[str, torch.Tensor]] = []
    cfg = getattr(text_model, "config", None)
    layer_types = getattr(cfg, "layer_types", None) if cfg is not None else None

    for r, blk in enumerate(text_model.layers):
        in_ln_w = blk.input_layernorm.weight.detach().cpu()
        post_ln_w = blk.post_attention_layernorm.weight.detach().cpu()

        is_full = False
        if layer_types is not None and r < len(layer_types):
            is_full = (layer_types[r] == "full_attention")
        else:
            is_full = hasattr(blk, "self_attn") and blk.self_attn is not None

        if is_full:
            sa = blk.self_attn
            qn_w = sa.q_norm.weight.detach().cpu() if hasattr(sa, "q_norm") and sa.q_norm is not None else None
            kn_w = sa.k_norm.weight.detach().cpu() if hasattr(sa, "k_norm") and sa.k_norm is not None else None
            all_doors.extend(
                extract_full_attn_head_doors(
                    q_w=sa.q_proj.weight.detach().cpu(),
                    k_w=sa.k_proj.weight.detach().cpu(),
                    v_w=sa.v_proj.weight.detach().cpu(),
                    o_w=sa.o_proj.weight.detach().cpu(),
                    in_ln_w=in_ln_w,
                    q_norm_w=qn_w,
                    k_norm_w=kn_w,
                    head_dim=int(sa.head_dim),
                    rung=r,
                )
            )
        else:
            la = blk.linear_attn
            c_w = la.conv1d.weight.detach().cpu() if hasattr(la, "conv1d") and la.conv1d is not None else None
            n_w = la.norm.weight.detach().cpu() if hasattr(la, "norm") and la.norm is not None else None
            a_log = la.A_log.detach().cpu() if hasattr(la, "A_log") and la.A_log is not None else None
            dt_b = la.dt_bias.detach().cpu() if hasattr(la, "dt_bias") and la.dt_bias is not None else None
            all_doors.extend(
                extract_deltanet_head_doors(
                    qkv_w=la.in_proj_qkv.weight.detach().cpu(),
                    z_w=la.in_proj_z.weight.detach().cpu(),
                    a_w=la.in_proj_a.weight.detach().cpu(),
                    b_w=la.in_proj_b.weight.detach().cpu(),
                    o_w=la.out_proj.weight.detach().cpu(),
                    key_dim=int(la.key_dim),
                    value_dim=int(la.value_dim),
                    num_v_heads=int(la.num_v_heads),
                    head_k_dim=int(la.head_k_dim),
                    head_v_dim=int(la.head_v_dim),
                    in_ln_w=in_ln_w,
                    conv1d_w=c_w,
                    out_norm_w=n_w,
                    A_log=a_log,
                    dt_bias=dt_b,
                    rung=r,
                )
            )

        gp = (1.0 + post_ln_w.float())
        wg = blk.mlp.gate_proj.weight.detach().cpu().float() * gp.unsqueeze(0)  # (M, D)
        wu = blk.mlp.up_proj.weight.detach().cpu().float() * gp.unsqueeze(0)    # (M, D)
        wd = blk.mlp.down_proj.weight.detach().cpu().float()                    # (D, M)
        mlp_blocks.append({
            "rung": r,
            "W_gate_folded": wg,
            "W_up_folded": wu,
            "W_down": wd,
        })

    return all_doors, mlp_blocks


# =============================================================================
# 2. Exact Symmetry-Invariant Door Operators (D_c, Pi, Q, U, Scale Invariant)
# =============================================================================
@torch.no_grad()
def compute_door_switch_coupling(
    door_mat: torch.Tensor,
    W_switch_unit: torch.Tensor,
    mode: str = "read",
) -> torch.Tensor:
    """Exact dimensionless coupling between a head door and unit-normalized switch wires.

    - mode == "read":  `door_mat` is `(d_sub, D)`, `W_switch_unit` is `(D, M)` unit columns (`W_down`).
      Returns `||door_mat @ W_switch_unit||_2 / ||door_mat||_F` (shape `(M,)`).
    - mode == "write": `door_mat` is `(D, d_sub)` (`W_out`), `W_switch_unit` is `(M, D)` unit rows (`W_gate`/`W_up`).
      Returns `||W_switch_unit @ door_mat||_2 / ||door_mat||_F` (shape `(M,)`).

    Exact isotropic baseline is `1 / sqrt(D)` independent of `d_sub` (1, 128, or 256).
    100% invariant to `D_c`, `Q`, internal head-channel rotation `U`, and door rescaling.
    """
    A = door_mat.float()
    W = W_switch_unit.float()
    frob = A.norm().clamp_min(1e-12)
    if mode == "read":
        proj = A @ W  # (d_sub, M)
        return proj.pow(2).sum(dim=0).sqrt() / frob
    elif mode == "write":
        proj = W @ A  # (M, d_sub)
        return proj.pow(2).sum(dim=1).sqrt() / frob
    else:
        raise ValueError(f"Unknown mode: {mode}")


@torch.no_grad()
def compute_door_cka(A1: torch.Tensor, A2: torch.Tensor) -> float:
    """Trace-free (isotropic-centered) Linear CKA between two highway-space door matrices `(d1, D)` and `(d2, D)`.

    Let `M_A = A^T A - (||A||_F^2 / D) I_D`.
    Returns `<M_1, M_2>_F / (||M_1||_F * ||M_2||_F)` in `[-1, 1]`.
    Exact random isotropic baseline = 0.0 regardless of `d1, d2` (`1, 128, 256`)!
    100% invariant to highway rotation `Q`, internal head rotations `U1, U2`, and scalar rescaling.
    """
    X1 = A1.double()
    X2 = A2.double()
    D = float(X1.shape[1])
    f1_sq = float(X1.pow(2).sum().item())
    f2_sq = float(X2.pow(2).sum().item())
    cross_sq = float((X1 @ X2.T).pow(2).sum().item())
    g1_sq = float((X1 @ X1.T).pow(2).sum().item())
    g2_sq = float((X2 @ X2.T).pow(2).sum().item())

    num = cross_sq - (f1_sq * f2_sq) / D
    den1 = max(g1_sq - (f1_sq * f1_sq) / D, 1e-30)
    den2 = max(g2_sq - (f2_sq * f2_sq) / D, 1e-30)
    val = num / math.sqrt(den1 * den2)
    return float(max(-1.0, min(1.0, val)))


@torch.no_grad()
def compute_head_to_head_composition(
    door_src: Dict[str, Any],
    door_dst: Dict[str, Any],
) -> Dict[str, float]:
    """Exact causal direct wire composition from `door_src["O"]` (`D x d_v`) into `door_dst`'s sub-doors.

    Returns dimensionless enrichment over isotropic chance (`1.0` = isotropic random, `> 1.0` = enriched wire):
      `sqrt(D) * ||A_dst @ O_src||_F / (||A_dst||_F * ||O_src||_F)`
    """
    O = door_src["O"].double()  # (D, dv)
    D = float(O.shape[0])
    sqrt_D = math.sqrt(D)
    o_norm = float(O.norm().item())
    out: Dict[str, float] = {}
    sq_vals: List[float] = []
    for key in ("K", "V", "Q", "gate", "beta", "alpha"):
        A = door_dst.get(key)
        if A is None or o_norm < 1e-12:
            out[key] = 0.0
            continue
        Af = A.double()
        a_norm = float(Af.norm().item())
        if a_norm < 1e-12:
            out[key] = 0.0
            continue
        comp = float((Af @ O).norm().item()) / (a_norm * o_norm) * sqrt_D
        out[key] = comp
        sq_vals.append(comp * comp)
    out["total"] = math.sqrt(sum(sq_vals) / max(1, len(sq_vals))) if sq_vals else 0.0
    return out


@torch.no_grad()
def _effective_rank_and_norm(M: torch.Tensor) -> Tuple[float, float]:
    """Return `(frob_norm, spectral_effective_rank)` via Shannon entropy of squared singular values (Q-invariant)."""
    X = M.double()
    frob = float(X.norm().item())
    if frob < 1e-12:
        return 0.0, 0.0
    if min(X.shape) == 1:
        return frob, 1.0
    # Use smaller Gram matrix for exact eigenvalues (fast & Q-invariant)
    G = (X @ X.T) if X.shape[0] <= X.shape[1] else (X.T @ X)
    evals = torch.linalg.eigvalsh(G).clamp_min(0.0)
    tot = float(evals.sum().item())
    if tot < 1e-30:
        return frob, 0.0
    p = evals / tot
    p = p[p > 1e-15]
    ent = -float((p * p.log()).sum().item())
    return frob, float(math.exp(ent))


@torch.no_grad()
def _batched_centered_cka_matrix(
    mats: List[Optional[torch.Tensor]],
    dev: torch.device,
    batch_rows: int = 2048,
) -> np.ndarray:
    """Compute exact N x N trace-free centered Linear CKA matrix for a list of `(d_i, D)` tensors on GPU/CPU.

    Uses bounded scratch memory (`O(batch_rows^2)`) so it scales cleanly to thousands of heads on giant models.
    Missing entries (`None`) produce 0.0 off-diagonal and 1.0 diagonal.
    """
    N = len(mats)
    valid_idx = [i for i, m in enumerate(mats) if m is not None and float(m.float().norm().item()) > 1e-12]
    if not valid_idx:
        return np.eye(N, dtype=np.float64)

    D = float(mats[valid_idx[0]].shape[1])
    # Pack valid matrices into chunks of <= batch_rows rows
    chunks: List[Tuple[torch.Tensor, List[Tuple[int, int, int]]]] = []
    cur_list: List[torch.Tensor] = []
    cur_meta: List[Tuple[int, int, int]] = []
    cur_r = 0
    for idx in valid_idx:
        m = mats[idx].to(device=dev, dtype=torch.float32)
        r = int(m.shape[0])
        if cur_r > 0 and cur_r + r > batch_rows:
            chunks.append((torch.cat(cur_list, dim=0), cur_meta))
            cur_list, cur_meta, cur_r = [], [], 0
        cur_list.append(m)
        cur_meta.append((idx, cur_r, cur_r + r))
        cur_r += r
    if cur_list:
        chunks.append((torch.cat(cur_list, dim=0), cur_meta))

    frob_sq = np.zeros(N, dtype=np.float64)
    gram_sq = np.zeros(N, dtype=np.float64)
    cross_sq = np.zeros((N, N), dtype=np.float64)

    for idx in valid_idx:
        m = mats[idx].to(device=dev, dtype=torch.float32)
        frob_sq[idx] = float(m.double().pow(2).sum().item())

    n_ch = len(chunks)
    for ci in range(n_ch):
        Ai, mi = chunks[ci]
        for cj in range(ci, n_ch):
            Aj, mj = chunks[cj]
            P = (Ai @ Aj.T).pow(2)  # (Ri, Rj) float32
            # Reduce per-head blocks using cumulative row/col sums or clean slice sums
            for idx_i, r0, r1 in mi:
                P_row = P[r0:r1]  # (d_i, Rj)
                # Sum over d_i first -> (Rj,) then sum segments of j! Much faster!
                col_s = P_row.double().sum(dim=0)  # (Rj,)
                for idx_j, c0, c1 in mj:
                    if cj == ci and idx_j < idx_i:
                        continue
                    val = float(col_s[c0:c1].sum().item())
                    cross_sq[idx_i, idx_j] = val
                    cross_sq[idx_j, idx_i] = val
                    if idx_i == idx_j:
                        gram_sq[idx_i] = val
            del P

    # Free chunk GPU memory
    del chunks
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    centered_diag = np.maximum(gram_sq - (frob_sq * frob_sq) / D, 1e-30)
    num = cross_sq - np.outer(frob_sq, frob_sq) / D
    denom = np.sqrt(np.outer(centered_diag, centered_diag))
    C = np.clip(num / np.maximum(denom, 1e-30), -1.0, 1.0)
    # Zero out invalid heads cleanly
    valid_mask = np.zeros(N, dtype=bool)
    valid_mask[valid_idx] = True
    invalid = ~valid_mask
    C[invalid, :] = 0.0
    C[:, invalid] = 0.0
    np.fill_diagonal(C, 1.0)
    return C


@torch.no_grad()
def _batched_h2h_subdoor_matrix(
    O_mats: List[torch.Tensor],
    A_mats: List[Optional[torch.Tensor]],
    rungs: List[int],
    dev: torch.device,
    batch_rows: int = 2048,
) -> np.ndarray:
    """Compute exact strictly-causal (`r_src < r_dst`) N x N Head-to-Head enrichment matrix.

    Entry `[i, j]` = `sqrt(D) * ||A_j @ O_i||_F / (||A_j||_F * ||O_i||_F)` for `rungs[i] < rungs[j]`, else 0.0.
    """
    N = len(O_mats)
    D = float(O_mats[0].shape[0])
    sqrt_D = math.sqrt(D)
    valid_dst = [j for j, a in enumerate(A_mats) if a is not None and float(a.float().norm().item()) > 1e-12]
    if not valid_dst:
        return np.zeros((N, N), dtype=np.float64)

    o_norms = np.array([float(O_mats[i].double().norm().item()) for i in range(N)], dtype=np.float64)
    a_norms = np.zeros(N, dtype=np.float64)
    for j in valid_dst:
        a_norms[j] = float(A_mats[j].double().norm().item())

    # Pack O_i^T (shape (dv, D)) and A_j (shape (da, D)) into bounded chunks
    def _pack(mat_list: List[Tuple[int, torch.Tensor]]) -> List[Tuple[torch.Tensor, List[Tuple[int, int, int]]]]:
        out_ch = []
        cl, cm, cr = [], [], 0
        for idx, m in mat_list:
            mt = m.to(device=dev, dtype=torch.float32)
            r = int(mt.shape[0])
            if cr > 0 and cr + r > batch_rows:
                out_ch.append((torch.cat(cl, dim=0), cm))
                cl, cm, cr = [], [], 0
            cl.append(mt)
            cm.append((idx, cr, cr + r))
            cr += r
        if cl:
            out_ch.append((torch.cat(cl, dim=0), cm))
        return out_ch

    o_chunks = _pack([(i, O_mats[i].T.contiguous()) for i in range(N)])
    a_chunks = _pack([(j, A_mats[j]) for j in valid_dst])

    H2H = np.zeros((N, N), dtype=np.float64)
    for O_blk, om in o_chunks:
        for A_blk, am in a_chunks:
            # P = (A_blk @ O_blk.T)^2 -> shape (Ra, Ro)
            P = (A_blk @ O_blk.T).pow(2)
            for idx_j, r0, r1 in am:
                col_s = P[r0:r1].double().sum(dim=0)  # (Ro,)
                rj = rungs[idx_j]
                an = a_norms[idx_j]
                for idx_i, c0, c1 in om:
                    if rungs[idx_i] >= rj:
                        continue
                    on = o_norms[idx_i]
                    if on < 1e-12 or an < 1e-12:
                        continue
                    val_sq = max(0.0, float(col_s[c0:c1].sum().item()))
                    H2H[idx_i, idx_j] = (math.sqrt(val_sq) / (an * on)) * sqrt_D
            del P

    del o_chunks, a_chunks
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return H2H


# =============================================================================
# 3. Pure-NumPy / PyTorch Deterministic Unsupervised Clustering (ZERO scipy!)
# =============================================================================
def _deterministic_kmeans(X: np.ndarray, k: int, max_iter: int = 100) -> np.ndarray:
    """Zero-seed deterministic k-means with farthest-first greedy initialization starting from highest-norm row."""
    N, d = X.shape
    if k <= 1:
        return np.zeros(N, dtype=np.int64)
    if k >= N:
        return np.arange(N, dtype=np.int64)

    # Deterministic farthest-first seed selection (0 random seeds, 0.0 run-to-run diff!)
    norms = np.sum(X * X, axis=1)
    first = int(np.argmax(norms))
    centers = [first]
    min_d2 = np.sum((X - X[first]) ** 2, axis=1)
    for _ in range(1, k):
        nxt = int(np.argmax(min_d2))
        centers.append(nxt)
        d2 = np.sum((X - X[nxt]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)

    C = X[centers].copy()
    labels = np.zeros(N, dtype=np.int64)
    for _ in range(max_iter):
        # Exact squared Euclidean distances (N, k)
        d2 = np.sum((X[:, None, :] - C[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(d2, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(k):
            mask = (labels == c)
            if np.any(mask):
                C[c] = X[mask].mean(axis=0)
            else:
                # Deterministically reassign empty cluster to farthest point from current centroids
                min_dist = d2.min(axis=1)
                C[c] = X[int(np.argmax(min_dist))]

    # Canonicalize cluster IDs deterministically by (descending size, lowest member index)
    return _canonicalize_labels(labels)


def _canonicalize_labels(labels: np.ndarray) -> np.ndarray:
    """Deterministic label relabeling: sorted by (-size, min_member_index)."""
    uniq = sorted(set(int(x) for x in labels))
    order = sorted(
        uniq,
        key=lambda c: (-int(np.sum(labels == c)), int(np.min(np.where(labels == c)[0]))),
    )
    remap = {old: new for new, old in enumerate(order)}
    return np.array([remap[int(x)] for x in labels], dtype=np.int64)


def _upgma_hierarchical(dist: np.ndarray) -> Tuple[List[List[float]], List[int], Dict[int, np.ndarray]]:
    """Exact deterministic O(N^3) UPGMA (average-linkage) hierarchical clustering with zero scipy.

    Returns:
      - merges: list of `[left_id, right_id, merge_dist, new_size]` (length N - 1)
      - leaf_order: deterministic dendrogram leaf permutation (length N)
      - cuts: dict mapping `k` in `2..min(16, N-1)` to canonicalized cluster labels
    """
    N = dist.shape[0]
    active: Dict[int, List[int]] = {i: [i] for i in range(N)}
    # Maintain pairwise cluster distance dict keyed by sorted tuple (a, b)
    D_mat = dist.astype(np.float64).copy()
    np.fill_diagonal(D_mat, np.inf)

    # Active cluster table indexed by slot 0..N-1 for vectorized fast O(N^2) min search!
    ids = list(range(N))
    sizes = np.ones(N, dtype=np.float64)
    members: Dict[int, List[int]] = {i: [i] for i in range(N)}
    tree_children: Dict[int, Tuple[int, int]] = {}
    merges: List[List[float]] = []
    cuts: Dict[int, np.ndarray] = {}

    next_id = N
    while len(ids) > 1:
        k_cur = len(ids)
        if 2 <= k_cur <= 16:
            lbl = np.zeros(N, dtype=np.int64)
            for c_idx, cid in enumerate(ids):
                for m in members[cid]:
                    lbl[m] = c_idx
            cuts[k_cur] = _canonicalize_labels(lbl)

        # Find deterministic minimum pair (tie-broken by lexicographic (i, j))
        m_cur = D_mat.shape[0]
        flat_idx = int(np.argmin(D_mat))
        a, b = divmod(flat_idx, m_cur)
        if a > b:
            a, b = b, a
        d_ab = float(D_mat[a, b])
        id_a, id_b = ids[a], ids[b]
        sz_a, sz_b = sizes[a], sizes[b]
        sz_new = sz_a + sz_b

        merges.append([float(id_a), float(id_b), round(d_ab, 6), float(sz_new)])
        tree_children[next_id] = (id_a, id_b)
        members[next_id] = members[id_a] + members[id_b]

        # Lance-Williams UPGMA distance update: d(ab, c) = (sz_a * d(a,c) + sz_b * d(b,c)) / (sz_a + sz_b)
        new_row = (sz_a * D_mat[a] + sz_b * D_mat[b]) / sz_new
        # Replace slot a with merged cluster and delete slot b
        D_mat[a, :] = new_row
        D_mat[:, a] = new_row
        D_mat[a, a] = np.inf
        keep = [idx for idx in range(m_cur) if idx != b]
        D_mat = D_mat[np.ix_(keep, keep)]
        ids[a] = next_id
        sizes[a] = sz_new
        ids.pop(b)
        sizes = np.delete(sizes, b)
        next_id += 1

    # Deterministic dendrogram leaf order (left-before-right DFS; heavier subtree first for visual polish)
    root = next_id - 1
    leaf_order: List[int] = []

    def _dfs(node: int) -> None:
        if node < N:
            leaf_order.append(node)
            return
        l_ch, r_ch = tree_children[node]
        if len(members[l_ch]) < len(members[r_ch]):
            l_ch, r_ch = r_ch, l_ch
        _dfs(l_ch)
        _dfs(r_ch)

    _dfs(root)
    return merges, leaf_order, cuts


def _mean_silhouette(dist: np.ndarray, labels: np.ndarray) -> float:
    """Exact mean silhouette score in pure NumPy (zero scipy/sklearn)."""
    N = dist.shape[0]
    uniq = np.unique(labels)
    if len(uniq) < 2 or len(uniq) >= N:
        return 0.0
    s_vals = np.zeros(N, dtype=np.float64)
    masks = {int(c): (labels == c) for c in uniq}
    counts = {int(c): int(masks[int(c)].sum()) for c in uniq}
    for i in range(N):
        ci = int(labels[i])
        if counts[ci] <= 1:
            s_vals[i] = 0.0
            continue
        a_i = float(dist[i, masks[ci]].sum() / (counts[ci] - 1))
        b_i = np.inf
        for c in uniq:
            c_int = int(c)
            if c_int == ci:
                continue
            mc = float(dist[i, masks[c_int]].mean())
            if mc < b_i:
                b_i = mc
        denom = max(a_i, b_i)
        s_vals[i] = (b_i - a_i) / denom if denom > 1e-12 else 0.0
    return float(s_vals.mean())


def _newman_girvan_modularity(W_aff: np.ndarray, labels: np.ndarray) -> float:
    """Exact Newman-Girvan weighted modularity Q on symmetric non-negative affinity matrix W_aff (zero diag)."""
    W = np.maximum(W_aff.astype(np.float64), 0.0).copy()
    np.fill_diagonal(W, 0.0)
    two_m = float(W.sum())
    if two_m < 1e-12:
        return 0.0
    deg = W.sum(axis=1)
    Q = 0.0
    for c in np.unique(labels):
        m = (labels == c)
        w_in = float(W[np.ix_(m, m)].sum())
        d_in = float(deg[m].sum())
        Q += (w_in - (d_in * d_in) / two_m)
    return float(Q / two_m)


def _within_between_ratio(S: np.ndarray, labels: np.ndarray) -> Tuple[float, float, float]:
    """Mean within-cluster off-diagonal similarity, mean between-cluster similarity, and their difference."""
    N = S.shape[0]
    same = (labels[:, None] == labels[None, :])
    eye = np.eye(N, dtype=bool)
    w_mask = same & (~eye)
    b_mask = (~same)
    w_mean = float(S[w_mask].mean()) if np.any(w_mask) else 0.0
    b_mean = float(S[b_mask].mean()) if np.any(b_mask) else 0.0
    return w_mean, b_mean, w_mean - b_mean


def _adjusted_rand_index(l1: np.ndarray, l2: np.ndarray) -> float:
    """Exact Adjusted Rand Index (ARI) in pure NumPy (zero scipy/sklearn)."""
    N = len(l1)
    if N < 2:
        return 1.0
    u1, inv1 = np.unique(l1, return_inverse=True)
    u2, inv2 = np.unique(l2, return_inverse=True)
    C = np.zeros((len(u1), len(u2)), dtype=np.int64)
    np.add.at(C, (inv1, inv2), 1)

    def _comb2(x: np.ndarray) -> np.ndarray:
        return x * (x - 1) // 2

    sum_comb_c = float(_comb2(C).sum())
    sum_comb_a = float(_comb2(C.sum(axis=1)).sum())
    sum_comb_b = float(_comb2(C.sum(axis=0)).sum())
    tot_comb = float(N * (N - 1) // 2)
    expected = (sum_comb_a * sum_comb_b) / max(1.0, tot_comb)
    max_idx = 0.5 * (sum_comb_a + sum_comb_b)
    denom = max_idx - expected
    if abs(denom) < 1e-12:
        return 1.0 if abs(sum_comb_c - expected) < 1e-12 else 0.0
    return float((sum_comb_c - expected) / denom)


def _run_spectral_clustering(
    S: np.ndarray,
    k_values: List[int],
) -> Tuple[List[float], int, Dict[int, np.ndarray]]:
    """Normalized symmetric Laplacian spectral clustering in exact float64 (zero scipy, zero random seeds)."""
    N = S.shape[0]
    W_aff = np.maximum(S.astype(np.float64), 0.0).copy()
    np.fill_diagonal(W_aff, 0.0)
    deg = W_aff.sum(axis=1)
    inv_sqrt_d = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    # Symmetric normalized Laplacian L_sym = I - D^{-1/2} W D^{-1/2}
    L_sym = np.eye(N, dtype=np.float64) - (inv_sqrt_d[:, None] * W_aff * inv_sqrt_d[None, :])
    L_sym = 0.5 * (L_sym + L_sym.T)
    evals, evecs = np.linalg.eigh(L_sym)
    evals = np.clip(evals, 0.0, 2.0)

    # Canonicalize eigenvector signs deterministically (max-abs entry positive) for 0.0 determinism
    for j in range(min(32, N)):
        col = evecs[:, j]
        pivot = int(np.argmax(np.abs(col)))
        if col[pivot] < 0.0:
            evecs[:, j] = -col

    top20 = [round(float(x), 6) for x in evals[: min(20, N)]]
    # Largest eigengap among k in [2..min(16, N-2)]
    best_gap = -1.0
    eigengap_k = 2
    for k in k_values:
        if k < N:
            gap = float(evals[k] - evals[k - 1])
            if gap > best_gap:
                best_gap = gap
                eigengap_k = int(k)

    labels_by_k: Dict[int, np.ndarray] = {}
    for k in k_values:
        if k >= N:
            continue
        U = evecs[:, :k].copy()
        row_norms = np.linalg.norm(U, axis=1, keepdims=True)
        U = U / np.maximum(row_norms, 1e-12)
        labels_by_k[k] = _deterministic_kmeans(U, k)

    return top20, eigengap_k, labels_by_k


# =============================================================================
# 4. Core End-to-End Skeleton Builder (Works on Full Model OR Local Slice!)
# =============================================================================
@torch.no_grad()
def compute_skeleton_from_doors_and_mlps(
    head_doors: List[Dict[str, Any]],
    mlp_blocks: List[Dict[str, torch.Tensor]],
    dev: torch.device,
    keep_full_switch_profiles: bool = False,
    k_max: int = 16,
) -> Dict[str, Any]:
    """Compute the full 4-Door Wiring Skeleton, 336x336 H2H matrix, Switch-Wiring similarity,
    and Unsupervised Clustering purely from extracted door & MLP weight matrices.

    100% invariant to `D_c`, `Pi`, and `Q`, with 0.0 determinism (`TF32=False`, zero seeds).
    Streams block-by-block in O(N_heads * M_block) scratch memory (scales cleanly to giant/MoE models!).
    """
    set_exact_determinism()
    N_heads = len(head_doors)
    n_blocks = len(mlp_blocks)
    rungs = [int(h["rung"]) for h in head_doors]
    M_per_block = [int(b["W_down"].shape[1]) for b in mlp_blocks]
    D = int(head_doors[0]["K"].shape[1])

    # 1. Per-head door norms & effective ranks (all Q-invariant)
    head_stats: List[Dict[str, Any]] = []
    for i, hd in enumerate(head_doors):
        norms: Dict[str, float] = {}
        eranks: Dict[str, float] = {}
        for k in ("K", "V", "Q", "gate", "beta", "alpha", "O"):
            mat = hd.get(k)
            if mat is not None:
                fn, er = _effective_rank_and_norm(mat)
                norms[k] = round(fn, 5)
                eranks[k] = round(er, 3)
        head_stats.append({
            "idx": i,
            "id": hd["id"],
            "rung": hd["rung"],
            "kind": hd["kind"],
            "head": hd["head"],
            "kv_group_idx": hd["kv_group_idx"],
            "door_norms": norms,
            "door_eff_ranks": eranks,
            "deltanet_static_retention": (
                round(hd["deltanet_static_retention"], 5) if hd.get("deltanet_static_retention") is not None else None
            ),
            "conv_lag0_frac": (
                round(hd["conv_lag0_frac"], 5) if hd.get("conv_lag0_frac") is not None else None
            ),
        })

    # 2. Highway-Space Trace-Free Centered Linear CKA across ALL 4 Doors (0.0 isotropic baseline!)
    CKA_K = _batched_centered_cka_matrix([h["K"] for h in head_doors], dev)
    CKA_V = _batched_centered_cka_matrix([h["V"] for h in head_doors], dev)
    CKA_Q = _batched_centered_cka_matrix([h["Q"] for h in head_doors], dev)
    CKA_gate = _batched_centered_cka_matrix([h["gate"] for h in head_doors], dev)
    CKA_O = _batched_centered_cka_matrix([h["O"].T.contiguous() for h in head_doors], dev)
    CKA_beta = _batched_centered_cka_matrix([h["beta"] for h in head_doors], dev)
    CKA_alpha = _batched_centered_cka_matrix([h["alpha"] for h in head_doors], dev)

    # Combine K+V for Source CKA (plus beta/alpha when BOTH heads have them); Q+gate for Query CKA
    has_gate = np.array([h["gate"] is not None for h in head_doors], dtype=bool)
    has_ba = np.array([(h["beta"] is not None and h["alpha"] is not None) for h in head_doors], dtype=bool)
    both_gate = np.outer(has_gate, has_gate)
    both_ba = np.outer(has_ba, has_ba)

    CKA_src = np.where(
        both_ba,
        0.25 * (CKA_K + CKA_V + CKA_beta + CKA_alpha),
        0.5 * (CKA_K + CKA_V),
    )
    CKA_qry = np.where(both_gate, 0.5 * (CKA_Q + CKA_gate), CKA_Q)
    CKA_write = CKA_O.copy()
    np.fill_diagonal(CKA_src, 1.0)
    np.fill_diagonal(CKA_qry, 1.0)
    np.fill_diagonal(CKA_write, 1.0)

    # 3. Exact Causal Head-to-Head Direct Wire Composition (r_src < r_dst)
    O_list = [h["O"] for h in head_doors]
    H2H_K = _batched_h2h_subdoor_matrix(O_list, [h["K"] for h in head_doors], rungs, dev)
    H2H_V = _batched_h2h_subdoor_matrix(O_list, [h["V"] for h in head_doors], rungs, dev)
    H2H_Q = _batched_h2h_subdoor_matrix(O_list, [h["Q"] for h in head_doors], rungs, dev)
    H2H_gate = _batched_h2h_subdoor_matrix(O_list, [h["gate"] for h in head_doors], rungs, dev)
    H2H_beta = _batched_h2h_subdoor_matrix(O_list, [h["beta"] for h in head_doors], rungs, dev)
    H2H_alpha = _batched_h2h_subdoor_matrix(O_list, [h["alpha"] for h in head_doors], rungs, dev)

    # RMS enrichment over active target sub-doors of destination head j
    dst_sub_count = np.zeros(N_heads, dtype=np.float64)
    for j, h in enumerate(head_doors):
        cnt = 3  # K, V, Q always present
        if h["gate"] is not None:
            cnt += 1
        if h["beta"] is not None:
            cnt += 1
        if h["alpha"] is not None:
            cnt += 1
        dst_sub_count[j] = float(cnt)
    H2H_sq_sum = (
        H2H_K ** 2 + H2H_V ** 2 + H2H_Q ** 2 + H2H_gate ** 2 + H2H_beta ** 2 + H2H_alpha ** 2
    )
    H2H_total = np.sqrt(H2H_sq_sum / np.maximum(dst_sub_count[None, :], 1.0))

    # Excess H2H wiring (centered at 1.0 isotropic baseline on causal pairs) -> H2H structural role cosine
    rungs_arr = np.array(rungs, dtype=np.int64)
    causal_mask = rungs_arr[:, None] < rungs_arr[None, :]
    E_h2h = np.where(causal_mask, H2H_total - 1.0, 0.0)
    S_h2h_role = np.zeros((N_heads, N_heads), dtype=np.float64)
    for i in range(N_heads):
        S_h2h_role[i, i] = 1.0
        ri = rungs[i]
        for j in range(i + 1, N_heads):
            rj = rungs[j]
            r_min = min(ri, rj)
            r_max = max(ri, rj)
            in_mask = (rungs_arr < r_min)
            out_mask = (rungs_arr > r_max)
            vi = np.concatenate([E_h2h[in_mask, i], E_h2h[i, out_mask]])
            vj = np.concatenate([E_h2h[in_mask, j], E_h2h[j, out_mask]])
            if vi.size > 0:
                ni = float(np.linalg.norm(vi))
                nj = float(np.linalg.norm(vj))
                val = float(np.dot(vi, vj) / (ni * nj)) if (ni > 1e-12 and nj > 1e-12) else 0.0
            else:
                val = 0.0
            S_h2h_role[i, j] = val
            S_h2h_role[j, i] = val

    # 4. Streaming Block-by-Block Switch-to-Head & Head-to-Switch Coupling (O(N_heads * M_block) RAM!)
    # Accumulate exact prefix sums for causal shared-block Pearson correlation across ALL switches!
    src_sum_x = np.zeros(N_heads, dtype=np.float64)
    src_sum_x2 = np.zeros(N_heads, dtype=np.float64)
    src_sum_xy = np.zeros((N_heads, N_heads), dtype=np.float64)
    qry_sum_x = np.zeros(N_heads, dtype=np.float64)
    qry_sum_x2 = np.zeros(N_heads, dtype=np.float64)
    qry_sum_xy = np.zeros((N_heads, N_heads), dtype=np.float64)

    S_sw_src = np.zeros((N_heads, N_heads), dtype=np.float64)
    S_sw_qry = np.zeros((N_heads, N_heads), dtype=np.float64)
    has_sw_up = np.zeros((N_heads, N_heads), dtype=bool)
    np.fill_diagonal(S_sw_src, 1.0)
    np.fill_diagonal(S_sw_qry, 1.0)

    # Also track per-block mean coupling (N_heads, n_blocks) for fast diagnostics & downstream summary
    block_mean_src = np.zeros((N_heads, n_blocks), dtype=np.float64)
    block_mean_qry = np.zeros((N_heads, n_blocks), dtype=np.float64)
    block_mean_write = np.zeros((N_heads, n_blocks), dtype=np.float64)

    # Optional full fp16 profiles (for saving compact .pt shards on remote GPU)
    M_uniform = len(set(M_per_block)) == 1
    full_src_fp16 = (
        torch.zeros((N_heads, n_blocks, M_per_block[0]), dtype=torch.float16)
        if (keep_full_switch_profiles and M_uniform and n_blocks > 0)
        else None
    )
    full_qry_fp16 = (
        torch.zeros((N_heads, n_blocks, M_per_block[0]), dtype=torch.float16)
        if (keep_full_switch_profiles and M_uniform and n_blocks > 0)
        else None
    )
    full_write_fp16 = (
        torch.zeros((N_heads, n_blocks, M_per_block[0]), dtype=torch.float16)
        if (keep_full_switch_profiles and M_uniform and n_blocks > 0)
        else None
    )

    # Forward pass over blocks b = 0 .. n_blocks - 1 (upstream switches -> strictly later heads r_h > b)
    cum_sw_up = 0
    for b in range(n_blocks):
        blk_r = int(mlp_blocks[b]["rung"])
        Wd = mlp_blocks[b]["W_down"].to(device=dev, dtype=torch.float32)  # (D, M)
        Wu = Wd / Wd.norm(dim=0, keepdim=True).clamp_min(1e-12)
        Mb = int(Wd.shape[1])

        P_src_b = torch.zeros((N_heads, Mb), device=dev, dtype=torch.float32)
        P_qry_b = torch.zeros((N_heads, Mb), device=dev, dtype=torch.float32)

        for i, hd in enumerate(head_doors):
            if hd["rung"] <= blk_r:
                continue
            # Source sub-doors (exact RMS over active sub-doors -> 1/sqrt(D) isotropic baseline)
            c_k = compute_door_switch_coupling(hd["K"].to(dev), Wu, mode="read")
            c_v = compute_door_switch_coupling(hd["V"].to(dev), Wu, mode="read")
            src_sq = c_k.pow(2) + c_v.pow(2)
            src_cnt = 2.0
            if hd["beta"] is not None:
                src_sq = src_sq + compute_door_switch_coupling(hd["beta"].to(dev), Wu, mode="read").pow(2)
                src_cnt += 1.0
            if hd["alpha"] is not None:
                src_sq = src_sq + compute_door_switch_coupling(hd["alpha"].to(dev), Wu, mode="read").pow(2)
                src_cnt += 1.0
            p_s = (src_sq / src_cnt).sqrt()
            P_src_b[i] = p_s

            # Query + Output-Gate sub-doors
            c_q = compute_door_switch_coupling(hd["Q"].to(dev), Wu, mode="read")
            if hd["gate"] is not None:
                c_g = compute_door_switch_coupling(hd["gate"].to(dev), Wu, mode="read")
                p_q = (0.5 * (c_q.pow(2) + c_g.pow(2))).sqrt()
            else:
                p_q = c_q
            P_qry_b[i] = p_q

        # Update prefix sums in float64
        P_src_d = P_src_b.double()
        P_qry_d = P_qry_b.double()
        block_mean_src[:, b] = P_src_d.mean(dim=1).cpu().numpy() * math.sqrt(float(D))
        block_mean_qry[:, b] = P_qry_d.mean(dim=1).cpu().numpy() * math.sqrt(float(D))

        src_sum_x += P_src_d.sum(dim=1).cpu().numpy()
        src_sum_x2 += P_src_d.pow(2).sum(dim=1).cpu().numpy()
        src_sum_xy += (P_src_d @ P_src_d.T).cpu().numpy()

        qry_sum_x += P_qry_d.sum(dim=1).cpu().numpy()
        qry_sum_x2 += P_qry_d.pow(2).sum(dim=1).cpu().numpy()
        qry_sum_xy += (P_qry_d @ P_qry_d.T).cpu().numpy()
        cum_sw_up += Mb

        if full_src_fp16 is not None:
            full_src_fp16[:, b, :] = (P_src_b * math.sqrt(float(D))).to(torch.float16).cpu()
            full_qry_fp16[:, b, :] = (P_qry_b * math.sqrt(float(D))).to(torch.float16).cpu()

        # Snapshot exact Pearson correlation for every head pair whose shared upstream range ends right here!
        # Specifically: next block rung is `next_r`, so any pair with `min(r_i, r_j)` in `(blk_r, next_r]` finishes here.
        next_r = int(mlp_blocks[b + 1]["rung"]) if (b + 1 < n_blocks) else (max(rungs) + 1)
        min_r_mat = np.minimum(rungs_arr[:, None], rungs_arr[None, :])
        finish_mask = (min_r_mat > blk_r) & (min_r_mat <= next_r)
        if np.any(finish_mask) and cum_sw_up > 1:
            N_f = float(cum_sw_up)
            # Src Pearson
            cov_s = src_sum_xy - np.outer(src_sum_x, src_sum_x) / N_f
            var_s = np.maximum(src_sum_x2 - (src_sum_x ** 2) / N_f, 1e-30)
            corr_s = np.clip(cov_s / np.sqrt(np.outer(var_s, var_s)), -1.0, 1.0)
            S_sw_src[finish_mask] = corr_s[finish_mask]
            # Qry Pearson
            cov_q = qry_sum_xy - np.outer(qry_sum_x, qry_sum_x) / N_f
            var_q = np.maximum(qry_sum_x2 - (qry_sum_x ** 2) / N_f, 1e-30)
            corr_q = np.clip(cov_q / np.sqrt(np.outer(var_q, var_q)), -1.0, 1.0)
            S_sw_qry[finish_mask] = corr_q[finish_mask]
            has_sw_up[finish_mask] = True

        del Wd, Wu, P_src_b, P_qry_b, P_src_d, P_qry_d

    # Backward pass over blocks b = n_blocks - 1 .. 0 (heads r_h <= b -> downstream switches Gate & Up)
    wr_sum_x = np.zeros(N_heads, dtype=np.float64)
    wr_sum_x2 = np.zeros(N_heads, dtype=np.float64)
    wr_sum_xy = np.zeros((N_heads, N_heads), dtype=np.float64)
    S_sw_write = np.zeros((N_heads, N_heads), dtype=np.float64)
    has_sw_dn = np.zeros((N_heads, N_heads), dtype=bool)
    np.fill_diagonal(S_sw_write, 1.0)

    cum_sw_dn = 0
    for b in range(n_blocks - 1, -1, -1):
        blk_r = int(mlp_blocks[b]["rung"])
        Wg = mlp_blocks[b]["W_gate_folded"].to(device=dev, dtype=torch.float32)  # (M, D)
        Wu = mlp_blocks[b]["W_up_folded"].to(device=dev, dtype=torch.float32)    # (M, D)
        Gh = Wg / Wg.norm(dim=1, keepdim=True).clamp_min(1e-12)
        Uh = Wu / Wu.norm(dim=1, keepdim=True).clamp_min(1e-12)
        Mb = int(Wg.shape[0])

        P_wr_b = torch.zeros((N_heads, Mb), device=dev, dtype=torch.float32)
        for i, hd in enumerate(head_doors):
            if hd["rung"] > blk_r:
                continue
            Oi = hd["O"].to(dev)
            cg = compute_door_switch_coupling(Oi, Gh, mode="write")
            cu = compute_door_switch_coupling(Oi, Uh, mode="write")
            P_wr_b[i] = (0.5 * (cg.pow(2) + cu.pow(2))).sqrt()

        P_wr_d = P_wr_b.double()
        block_mean_write[:, b] = P_wr_d.mean(dim=1).cpu().numpy() * math.sqrt(float(D))

        wr_sum_x += P_wr_d.sum(dim=1).cpu().numpy()
        wr_sum_x2 += P_wr_d.pow(2).sum(dim=1).cpu().numpy()
        wr_sum_xy += (P_wr_d @ P_wr_d.T).cpu().numpy()
        cum_sw_dn += Mb

        if full_write_fp16 is not None:
            full_write_fp16[:, b, :] = (P_wr_b * math.sqrt(float(D))).to(torch.float16).cpu()

        # Any pair with `max(r_i, r_j)` in `(prev_r, blk_r]` finishes its shared downstream blocks here!
        prev_r = int(mlp_blocks[b - 1]["rung"]) if (b - 1 >= 0) else (min(rungs) - 1)
        max_r_mat = np.maximum(rungs_arr[:, None], rungs_arr[None, :])
        finish_mask = (max_r_mat <= blk_r) & (max_r_mat > prev_r)
        if np.any(finish_mask) and cum_sw_dn > 1:
            N_f = float(cum_sw_dn)
            cov_w = wr_sum_xy - np.outer(wr_sum_x, wr_sum_x) / N_f
            var_w = np.maximum(wr_sum_x2 - (wr_sum_x ** 2) / N_f, 1e-30)
            corr_w = np.clip(cov_w / np.sqrt(np.outer(var_w, var_w)), -1.0, 1.0)
            S_sw_write[finish_mask] = corr_w[finish_mask]
            has_sw_dn[finish_mask] = True

        del Wg, Wu, Gh, Uh, P_wr_b, P_wr_d

    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # 5. Parameter-Free Unified 4-Door Similarity Matrices (equal weights, exact 0.0 isotropic baseline!)
    S_src = np.where(has_sw_up, 0.5 * (CKA_src + S_sw_src), CKA_src)
    S_qry = np.where(has_sw_up, 0.5 * (CKA_qry + S_sw_qry), CKA_qry)
    S_write = np.where(has_sw_dn, 0.5 * (CKA_write + S_sw_write), CKA_write)
    np.fill_diagonal(S_src, 1.0)
    np.fill_diagonal(S_qry, 1.0)
    np.fill_diagonal(S_write, 1.0)
    # Enforce exact floating-point symmetry
    S_src = 0.5 * (S_src + S_src.T)
    S_qry = 0.5 * (S_qry + S_qry.T)
    S_write = 0.5 * (S_write + S_write.T)
    S_h2h_role = 0.5 * (S_h2h_role + S_h2h_role.T)

    # Four equal views: Source Reading, Receiving Query+Gate, Downstream Writing, Head-to-Head Role
    S_unified = 0.25 * (S_src + S_qry + S_write + S_h2h_role)
    S_unified = 0.5 * (S_unified + S_unified.T)
    np.fill_diagonal(S_unified, 1.0)

    # Pure highway-CKA view and pure switch-wiring view for cross-view robustness audit!
    S_cka_4door = 0.25 * (CKA_src + CKA_qry + CKA_write + S_h2h_role)
    np.fill_diagonal(S_cka_4door, 1.0)
    S_sw_only = np.where(
        has_sw_up & has_sw_dn,
        (S_sw_src + S_sw_qry + S_sw_write) / 3.0,
        np.where(has_sw_dn, S_sw_write, S_unified),
    )
    S_sw_only = 0.5 * (S_sw_only + S_sw_only.T)
    np.fill_diagonal(S_sw_only, 1.0)

    # 6. Shared-KV Separation Audit (proving Step 3's shared-KV bug is fixed!)
    shared_kv_audit: List[Dict[str, Any]] = []
    for i in range(N_heads):
        if head_doors[i]["kind"] != "full_attn":
            continue
        for j in range(i + 1, N_heads):
            if (
                head_doors[j]["kind"] == "full_attn"
                and head_doors[i]["rung"] == head_doors[j]["rung"]
                and head_doors[i]["kv_group_idx"] == head_doors[j]["kv_group_idx"]
            ):
                shared_kv_audit.append({
                    "head_a": head_doors[i]["id"],
                    "head_b": head_doors[j]["id"],
                    "rung": head_doors[i]["rung"],
                    "kv_group": head_doors[i]["kv_group_idx"],
                    "S_src": round(float(S_src[i, j]), 4),
                    "S_qry": round(float(S_qry[i, j]), 4),
                    "S_write": round(float(S_write[i, j]), 4),
                    "S_h2h_role": round(float(S_h2h_role[i, j]), 4),
                    "S_unified": round(float(S_unified[i, j]), 4),
                })

    # 7. Unsupervised Clustering across k = 2..min(k_max, N_heads - 1) (ZERO pre-picked k, ZERO labels!)
    max_k_valid = min(k_max, N_heads - 1)
    k_values = list(range(2, max_k_valid + 1)) if max_k_valid >= 2 else []
    dist_unified = np.clip(1.0 - S_unified, 0.0, 2.0)
    np.fill_diagonal(dist_unified, 0.0)

    clustering_summary: Dict[str, Any] = {}
    spectral_labels_by_k: Dict[int, np.ndarray] = {}
    upgma_labels_by_k: Dict[int, np.ndarray] = {}
    upgma_order = list(range(N_heads))

    if len(k_values) > 0:
        evals_top20, eigengap_k, spectral_labels_by_k = _run_spectral_clustering(S_unified, k_values)
        upgma_merges, upgma_order, upgma_labels_by_k = _upgma_hierarchical(dist_unified)

        W_aff = np.maximum(S_unified, 0.0).copy()
        np.fill_diagonal(W_aff, 0.0)

        k_sweep: Dict[str, Any] = {}
        best_mod_val = -1e9
        best_mod_k = k_values[0]
        best_sil_val = -1e9
        best_sil_k = k_values[0]

        for k in k_values:
            sp_lbl = spectral_labels_by_k[k]
            up_lbl = upgma_labels_by_k[k]

            sp_sil = _mean_silhouette(dist_unified, sp_lbl)
            sp_mod = _newman_girvan_modularity(W_aff, sp_lbl)
            sp_w, sp_b, sp_gap = _within_between_ratio(S_unified, sp_lbl)

            up_sil = _mean_silhouette(dist_unified, up_lbl)
            up_mod = _newman_girvan_modularity(W_aff, up_lbl)
            up_w, up_b, up_gap = _within_between_ratio(S_unified, up_lbl)

            ari = _adjusted_rand_index(sp_lbl, up_lbl)
            k_sweep[str(k)] = {
                "spectral": {
                    "labels": [int(x) for x in sp_lbl],
                    "silhouette": round(sp_sil, 4),
                    "modularity": round(sp_mod, 4),
                    "within_mean": round(sp_w, 4),
                    "between_mean": round(sp_b, 4),
                    "within_minus_between": round(sp_gap, 4),
                    "cluster_sizes": [int(np.sum(sp_lbl == c)) for c in range(k)],
                },
                "upgma": {
                    "labels": [int(x) for x in up_lbl],
                    "silhouette": round(up_sil, 4),
                    "modularity": round(up_mod, 4),
                    "within_mean": round(up_w, 4),
                    "between_mean": round(up_b, 4),
                    "within_minus_between": round(up_gap, 4),
                    "cluster_sizes": [int(np.sum(up_lbl == c)) for c in range(k)],
                },
                "ari_spectral_vs_upgma": round(ari, 4),
            }
            if sp_mod > best_mod_val:
                best_mod_val = sp_mod
                best_mod_k = k
            if sp_sil > best_sil_val:
                best_sil_val = sp_sil
                best_sil_k = k

        # Objective natural k* = modularity maximizer (while reporting silhouette & eigengap winners beside it)
        k_star = best_mod_k

        # Cross-view robustness at k_star (compare Unified vs CKA-only vs Switch-Wiring-only)
        _, _, cka_lbls = _run_spectral_clustering(S_cka_4door, [k_star])
        _, _, sw_lbls = _run_spectral_clustering(S_sw_only, [k_star])
        view_robustness = {
            "k_eval": int(k_star),
            "ari_unified_vs_cka4door": round(_adjusted_rand_index(spectral_labels_by_k[k_star], cka_lbls[k_star]), 4),
            "ari_unified_vs_switch_wiring": round(_adjusted_rand_index(spectral_labels_by_k[k_star], sw_lbls[k_star]), 4),
            "ari_cka4door_vs_switch_wiring": round(_adjusted_rand_index(cka_lbls[k_star], sw_lbls[k_star]), 4),
        }

        clustering_summary = {
            "laplacian_eigenvalues_top20": evals_top20,
            "eigengap_best_k": int(eigengap_k),
            "upgma_dendrogram_order": [int(x) for x in upgma_order],
            "upgma_merges": upgma_merges,
            "k_sweep": k_sweep,
            "view_robustness": view_robustness,
            "selected_k": {
                "method": "spectral_max_modularity",
                "k_star": int(k_star),
                "k_best_modularity": int(best_mod_k),
                "best_modularity": round(best_mod_val, 4),
                "k_best_silhouette": int(best_sil_k),
                "best_silhouette": round(best_sil_val, 4),
                "k_best_eigengap": int(eigengap_k),
            },
        }

        # Attach cluster assignments & top H2H partners to head_stats
        for i in range(N_heads):
            head_stats[i]["cluster_spectral_best"] = int(spectral_labels_by_k[k_star][i])
            head_stats[i]["cluster_upgma_best"] = int(upgma_labels_by_k[k_star][i])

    # Top incoming & outgoing H2H partners per head + top 100 global H2H bridges
    all_bridges: List[Tuple[float, int, int]] = []
    for i in range(N_heads):
        # Incoming (k -> i)
        in_col = H2H_total[:, i]
        in_idx = np.argsort(-in_col)
        top_in = [
            {"id": head_doors[int(k)]["id"], "enrichment": round(float(in_col[k]), 3)}
            for k in in_idx[:5]
            if in_col[k] > 0.0
        ]
        # Outgoing (i -> k)
        out_row = H2H_total[i, :]
        out_idx = np.argsort(-out_row)
        top_out = [
            {"id": head_doors[int(k)]["id"], "enrichment": round(float(out_row[k]), 3)}
            for k in out_idx[:5]
            if out_row[k] > 0.0
        ]
        head_stats[i]["top_in_heads"] = top_in
        head_stats[i]["top_out_heads"] = top_out
        for j in range(N_heads):
            if H2H_total[i, j] > 0.0:
                all_bridges.append((float(H2H_total[i, j]), i, j))

    all_bridges.sort(key=lambda x: -x[0])
    top_100_bridges = [
        {
            "src": head_doors[i]["id"],
            "dst": head_doors[j]["id"],
            "src_rung": head_doors[i]["rung"],
            "dst_rung": head_doors[j]["rung"],
            "total": round(val, 4),
            "to_K": round(float(H2H_K[i, j]), 4),
            "to_V": round(float(H2H_V[i, j]), 4),
            "to_Q": round(float(H2H_Q[i, j]), 4),
            "to_gate": round(float(H2H_gate[i, j]), 4),
            "to_beta": round(float(H2H_beta[i, j]), 4),
            "to_alpha": round(float(H2H_alpha[i, j]), 4),
        }
        for val, i, j in all_bridges[:100]
    ]

    return {
        "heads": head_stats,
        "matrices_np": {
            "S_unified": S_unified,
            "S_src": S_src,
            "S_qry": S_qry,
            "S_write": S_write,
            "S_h2h_role": S_h2h_role,
            "S_sw_src": S_sw_src,
            "S_sw_qry": S_sw_qry,
            "S_sw_write": S_sw_write,
            "CKA_src": CKA_src,
            "CKA_qry": CKA_qry,
            "CKA_write": CKA_write,
            "H2H_total": H2H_total,
            "H2H_to_K": H2H_K,
            "H2H_to_V": H2H_V,
            "H2H_to_Q": H2H_Q,
            "H2H_to_gate": H2H_gate,
            "H2H_to_beta": H2H_beta,
            "H2H_to_alpha": H2H_alpha,
            "block_mean_src": block_mean_src,
            "block_mean_qry": block_mean_qry,
            "block_mean_write": block_mean_write,
        },
        "top_100_h2h_bridges": top_100_bridges,
        "shared_kv_audit": shared_kv_audit,
        "unsupervised_clustering": clustering_summary,
        "spectral_labels_by_k": spectral_labels_by_k,
        "upgma_labels_by_k": upgma_labels_by_k,
        "full_switch_profiles": (
            {"src": full_src_fp16, "qry": full_qry_fp16, "write": full_write_fp16}
            if full_src_fp16 is not None
            else None
        ),
    }


# =============================================================================
# 5. Strictly Post-Hoc Functional Overlay (ONLY AFTER Unsupervised Clusters Lock!)
# =============================================================================
OVERLAY_METRICS = [
    "push_trivia_net",
    "enc_specificity",
    "push_open_novel",
    "open_specificity",
    "push_cf_read",
    "push_cf_mem",
    "push_logic",
    "push_math",
    "push_code",
    "push_reasoning_mean",
    "push_everyday",
    "bm_closed_entity",
    "bm_closed_relation",
    "bm_closed_punct",
    "bm_closed_self",
    "bm_open_ctx_ans",
    "bm_open_entity",
    "copy_cos_closed_ent",
    "copy_cos_open_ctx",
    "out_parallelism_closed",
    "norm_closed_real",
]


def run_posthoc_step2_overlay(
    heads: List[Dict[str, Any]],
    clustering: Dict[str, Any],
    block_mean_src: np.ndarray,
    block_mean_write: np.ndarray,
    step2_json_path: str,
) -> Dict[str, Any]:
    """Overlay read-only Step 2 functional scores onto LOCKED unsupervised head clusters."""
    if not step2_json_path or not os.path.isfile(step2_json_path):
        return {"step2_source": None, "status": "step2_json_not_found"}

    with open(step2_json_path, "r") as f:
        s2 = json.load(f)

    s2_lookup: Dict[Tuple[int, str, int], Dict[str, Any]] = {}
    for row in s2.get("all_336_heads", []):
        key = (int(row["rung"]), str(row["kind"]), int(row["head"]))
        s2_lookup[key] = row

    N = len(heads)
    matched = 0
    metric_mat: Dict[str, np.ndarray] = {m: np.full(N, np.nan, dtype=np.float64) for m in OVERLAY_METRICS}
    for i, h in enumerate(heads):
        row = s2_lookup.get((int(h["rung"]), str(h["kind"]), int(h["head"])))
        if row is not None:
            matched += 1
            h["step2_overlay"] = {m: row.get(m) for m in OVERLAY_METRICS if m in row}
            for m in OVERLAY_METRICS:
                if m in row and row[m] is not None:
                    metric_mat[m][i] = float(row[m])
        else:
            h["step2_overlay"] = None

    k_star = int(clustering["selected_k"]["k_star"])
    k_sil = int(clustering["selected_k"]["k_best_silhouette"])
    eval_specs = [
        ("spectral_kstar", k_star, clustering["k_sweep"][str(k_star)]["spectral"]["labels"]),
        ("upgma_kstar", k_star, clustering["k_sweep"][str(k_star)]["upgma"]["labels"]),
    ]
    if k_sil != k_star:
        eval_specs.append(("spectral_k_sil", k_sil, clustering["k_sweep"][str(k_sil)]["spectral"]["labels"]))

    by_method: Dict[str, Any] = {}
    for name, k_val, lbl_list in eval_specs:
        labels = np.array(lbl_list, dtype=np.int64)
        r2_dict: Dict[str, Any] = {}
        global_mean: Dict[str, float] = {}
        global_std: Dict[str, float] = {}

        for m in OVERLAY_METRICS:
            vals = metric_mat[m]
            valid = ~np.isnan(vals)
            if int(valid.sum()) < k_val + 2:
                continue
            v = vals[valid]
            l_v = labels[valid]
            gm = float(v.mean())
            gs = float(v.std())
            global_mean[m] = gm
            global_std[m] = gs
            ss_tot = float(((v - gm) ** 2).sum())
            ss_between = 0.0
            for c in range(k_val):
                cm = (l_v == c)
                if np.any(cm):
                    ss_between += float(cm.sum()) * ((float(v[cm].mean()) - gm) ** 2)
            r2 = ss_between / ss_tot if ss_tot > 1e-18 else 0.0
            ss_within = max(ss_tot - ss_between, 1e-18)
            df1 = max(1, k_val - 1)
            df2 = max(1, int(valid.sum()) - k_val)
            f_stat = (ss_between / df1) / (ss_within / df2)
            r2_dict[m] = {"r2": round(r2, 4), "f_stat": round(f_stat, 2)}

        clusters_out: List[Dict[str, Any]] = []
        for c in range(k_val):
            idx = np.where(labels == c)[0]
            rungs_c = [heads[int(i)]["rung"] for i in idx]
            n_fa = sum(1 for i in idx if heads[int(i)]["kind"] == "full_attn")
            n_dn = sum(1 for i in idx if heads[int(i)]["kind"] == "deltanet")

            mean_m: Dict[str, float] = {}
            max_m: Dict[str, float] = {}
            z_m: Dict[str, float] = {}
            for m in OVERLAY_METRICS:
                vals = metric_mat[m][idx]
                vals = vals[~np.isnan(vals)]
                if vals.size == 0:
                    continue
                cm = float(vals.mean())
                mean_m[m] = round(cm, 4)
                max_m[m] = round(float(vals.max()), 4)
                gs = global_std.get(m, 0.0)
                z_m[m] = round((cm - global_mean[m]) / gs, 3) if gs > 1e-12 else 0.0

            top_enriched = sorted(z_m.items(), key=lambda kv: -kv[1])[:5]
            # Rank top heads in this cluster by peak functional push magnitude
            def _head_salience(i_h: int) -> float:
                ov = heads[i_h].get("step2_overlay") or {}
                return max(
                    abs(float(ov.get("push_trivia_net") or 0.0)),
                    abs(float(ov.get("push_open_novel") or 0.0)),
                    abs(float(ov.get("push_cf_read") or 0.0)),
                    abs(float(ov.get("push_reasoning_mean") or 0.0)),
                    abs(float(ov.get("push_everyday") or 0.0)),
                )

            ranked_idx = sorted([int(i) for i in idx], key=lambda ii: -_head_salience(ii))
            top_heads = [heads[ii]["id"] for ii in ranked_idx[:8]]

            # Top upstream & downstream switch blocks coupled to this cluster
            # Divide strictly by causal active-head count per block (r_h > b for src, r_h <= b for write)
            n_blks = block_mean_src.shape[1]
            rungs_c_arr = np.array(rungs_c, dtype=np.int64)
            blk_arr = np.arange(n_blks, dtype=np.int64)
            up_mask = (rungs_c_arr[:, None] > blk_arr[None, :])
            up_cnt = up_mask.sum(axis=0)
            up_blk = np.where(up_cnt > 0, (block_mean_src[idx] * up_mask).sum(axis=0) / np.maximum(up_cnt, 1), 0.0)
            dn_mask = (rungs_c_arr[:, None] <= blk_arr[None, :])
            dn_cnt = dn_mask.sum(axis=0)
            dn_blk = np.where(dn_cnt > 0, (block_mean_write[idx] * dn_mask).sum(axis=0) / np.maximum(dn_cnt, 1), 0.0)
            top_up_blks = [
                {"block": int(b), "enrichment": round(float(up_blk[b]), 3), "n_active_heads": int(up_cnt[b])}
                for b in np.argsort(-up_blk)[:5]
                if up_blk[b] > 0.0
            ]
            top_dn_blks = [
                {"block": int(b), "enrichment": round(float(dn_blk[b]), 3), "n_active_heads": int(dn_cnt[b])}
                for b in np.argsort(-dn_blk)[:5]
                if dn_blk[b] > 0.0
            ]

            clusters_out.append({
                "cluster_id": int(c),
                "size": int(idx.size),
                "n_full_attn": int(n_fa),
                "n_deltanet": int(n_dn),
                "rung_min": int(min(rungs_c)),
                "rung_med": round(float(np.median(rungs_c)), 1),
                "rung_max": int(max(rungs_c)),
                "top_heads": top_heads,
                "mean_metrics": mean_m,
                "max_metrics": max_m,
                "z_enrichment": z_m,
                "top_enriched_metrics": [{"metric": m, "z": z} for m, z in top_enriched],
                "top_upstream_switch_blocks": top_up_blks,
                "top_downstream_switch_blocks": top_dn_blks,
            })

        by_method[name] = {
            "k": int(k_val),
            "variance_explained_r2": r2_dict,
            "clusters": clusters_out,
        }

    return {
        "step2_source": os.path.basename(step2_json_path),
        "matched_heads": int(matched),
        "total_heads": int(N),
        "by_method": by_method,
    }


def _round_mat(mat: np.ndarray, decimals: int = 4) -> List[List[float]]:
    return np.round(mat, decimals=decimals).tolist()


# =============================================================================
# 6. Local Real-Weight Self-Test (Mac CPU < 5s on local_pack Layer 23!)
# =============================================================================
def run_local_self_test(local_pack_dir: str) -> None:
    """Fast local symmetry, determinism, and shared-KV separation check on real Qwen3.5-2B L23 weights."""
    set_exact_determinism()
    t0 = time.time()
    attn_p = os.path.join(local_pack_dir, "tail_l23_attn.pt")
    mlp_p = os.path.join(local_pack_dir, "tail_l23_mlp.pt")
    attn = torch.load(attn_p, map_location="cpu", weights_only=False)["l23_attn"]
    mlp = torch.load(mlp_p, map_location="cpu", weights_only=False)["l23_mlp"]

    # Build a 2-block real-weight test (L22 fake-shifted copy + L23 real) so causal upstream/downstream & H2H work
    doors_22 = extract_full_attn_head_doors(
        q_w=attn["self_attn.q_proj.weight"],
        k_w=attn["self_attn.k_proj.weight"],
        v_w=attn["self_attn.v_proj.weight"],
        o_w=attn["self_attn.o_proj.weight"],
        in_ln_w=attn["input_layernorm.weight"],
        q_norm_w=attn["self_attn.q_norm.weight"],
        k_norm_w=attn["self_attn.k_norm.weight"],
        rung=0,
    )
    doors_23 = extract_full_attn_head_doors(
        q_w=attn["self_attn.q_proj.weight"],
        k_w=attn["self_attn.k_proj.weight"],
        v_w=attn["self_attn.v_proj.weight"],
        o_w=attn["self_attn.o_proj.weight"],
        in_ln_w=attn["input_layernorm.weight"],
        q_norm_w=attn["self_attn.q_norm.weight"],
        k_norm_w=attn["self_attn.k_norm.weight"],
        rung=1,
    )
    gp = 1.0 + attn["post_attention_layernorm.weight"].float()
    # Use small deterministic slice of 512 switches for instant CPU check
    wg = mlp["mlp.gate_proj.weight"][:512].float() * gp.unsqueeze(0)
    wu = mlp["mlp.up_proj.weight"][:512].float() * gp.unsqueeze(0)
    wd = mlp["mlp.down_proj.weight"][:, :512].float()
    mlps = [
        {"rung": 0, "W_gate_folded": wg, "W_up_folded": wu, "W_down": wd},
        {"rung": 1, "W_gate_folded": wg, "W_up_folded": wu, "W_down": wd},
    ]
    doors = doors_22 + doors_23
    dev = torch.device("cpu")

    res1 = compute_skeleton_from_doors_and_mlps(doors, mlps, dev, k_max=6)
    res2 = compute_skeleton_from_doors_and_mlps(doors, mlps, dev, k_max=6)
    det_diff = float(np.max(np.abs(res1["matrices_np"]["S_unified"] - res2["matrices_np"]["S_unified"])))

    # 1) D_c wire rescaling invariance
    gen = torch.Generator().manual_seed(0)
    c_scale = torch.exp(torch.randn(512, generator=gen) * 0.7)
    mlps_dc = [
        {"rung": b["rung"], "W_gate_folded": b["W_gate_folded"], "W_up_folded": b["W_up_folded"] * c_scale.unsqueeze(1), "W_down": b["W_down"] / c_scale.unsqueeze(0)}
        for b in mlps
    ]
    res_dc = compute_skeleton_from_doors_and_mlps(doors, mlps_dc, dev, k_max=6)
    dc_diff = float(np.max(np.abs(res1["matrices_np"]["S_unified"] - res_dc["matrices_np"]["S_unified"])))

    # 2) Pi neuron permutation invariance
    perm = torch.randperm(512, generator=gen)
    mlps_pi = [
        {"rung": b["rung"], "W_gate_folded": b["W_gate_folded"][perm], "W_up_folded": b["W_up_folded"][perm], "W_down": b["W_down"][:, perm]}
        for b in mlps
    ]
    res_pi = compute_skeleton_from_doors_and_mlps(doors, mlps_pi, dev, k_max=6)
    pi_diff = float(np.max(np.abs(res1["matrices_np"]["S_unified"] - res_pi["matrices_np"]["S_unified"])))

    # 3) Q orthogonal highway rotation invariance
    D = wg.shape[1]
    A_rand = torch.randn((D, D), generator=gen, dtype=torch.float32)
    Q_orth, _ = torch.linalg.qr(A_rand)
    doors_q = []
    for hd in doors:
        hd_q = dict(hd)
        for k in ("K", "V", "Q", "gate", "beta", "alpha"):
            if hd.get(k) is not None:
                hd_q[k] = hd[k] @ Q_orth.T
        hd_q["O"] = Q_orth @ hd["O"]
        doors_q.append(hd_q)
    mlps_q = [
        {"rung": b["rung"], "W_gate_folded": b["W_gate_folded"] @ Q_orth.T, "W_up_folded": b["W_up_folded"] @ Q_orth.T, "W_down": Q_orth @ b["W_down"]}
        for b in mlps
    ]
    res_q = compute_skeleton_from_doors_and_mlps(doors_q, mlps_q, dev, k_max=6)
    q_diff_s = float(np.max(np.abs(res1["matrices_np"]["S_unified"] - res_q["matrices_np"]["S_unified"])))
    q_diff_h2h = float(np.max(np.abs(res1["matrices_np"]["H2H_total"] - res_q["matrices_np"]["H2H_total"])))

    # 4) Shared-KV separation check on real L23 Full-Attn heads!
    kv_pairs = [p for p in res1["shared_kv_audit"] if p["rung"] == 1]
    max_qry_same_kv = max(p["S_qry"] for p in kv_pairs)
    max_uni_same_kv = max(p["S_unified"] for p in kv_pairs)

    print(json.dumps({
        "local_self_test": "PASS" if (det_diff == 0.0 and dc_diff < 1e-5 and pi_diff < 1e-5 and q_diff_s < 1e-4 and q_diff_h2h < 1e-4 and max_uni_same_kv < 0.95) else "FAIL",
        "elapsed_s": round(time.time() - t0, 2),
        "det_diff": det_diff,
        "dc_diff": dc_diff,
        "pi_diff": pi_diff,
        "q_diff_S_unified": q_diff_s,
        "q_diff_H2H": q_diff_h2h,
        "shared_kv_max_S_qry": max_qry_same_kv,
        "shared_kv_max_S_unified": max_uni_same_kv,
        "sample_shared_kv_pair": kv_pairs[0],
    }, indent=2))


# =============================================================================
# 7. CLI Entry Point (Full Qwen3.5-2B Run on remote GPU or Local Mac)
# =============================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description="Pure Static 336-Head & 4-Door Wiring Skeleton")
    ap.add_argument("--model_path", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--out_dir", type=str, default="/tmp/gpu_scratch/whole_tree_qwen35_2b/static_skeleton")
    ap.add_argument("--json_out", type=str, default="")
    ap.add_argument("--step2_json", type=str, default="")
    ap.add_argument("--k_max", type=int, default=16)
    ap.add_argument("--verify_det", action="store_true", help="Run quick second-pass determinism check on CKA_Q & H2H_Q")
    ap.add_argument("--self_test_local", type=str, default="", help="Path to local_pack dir for fast Mac CPU self-test")
    args = ap.parse_args()

    if args.self_test_local:
        run_local_self_test(args.self_test_local)
        return

    set_exact_determinism()
    t0 = time.time()

    from transformers import Qwen3_5ForConditionalGeneration

    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    gpu_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else dev.type
    print(f"[skeleton] Loading native-bf16 weights of {args.model_path} on CPU -> {gpu_name} fp32/fp64 math (TF32=False)...", flush=True)

    # Load native bf16 checkpoint weights directly on CPU so there is ZERO bf16->fp16 truncation
    # on Turing GPUs and peak RAM stays < 6 GB; all subsequent math runs strictly in float32/float64!
    full = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    text_model = full.model.language_model
    cfg = text_model.config
    dtype = "native_bf16_weights_fp32_fp64_math"
    del full
    gc.collect()

    t_ext = time.time()
    head_doors, mlp_blocks = extract_all_model_doors_and_mlps(text_model)
    n_blocks = len(mlp_blocks)
    M = int(mlp_blocks[0]["W_down"].shape[1])
    D = int(cfg.hidden_size)
    n_heads = len(head_doors)
    n_fa = sum(1 for h in head_doors if h["kind"] == "full_attn")
    n_dn = sum(1 for h in head_doors if h["kind"] == "deltanet")
    print(f"[skeleton] Extracted {n_heads} heads ({n_fa} Full-Attn, {n_dn} DeltaNet) + {n_blocks}x{M} MLPs in {time.time() - t_ext:.1f}s", flush=True)

    # Free backbone weights before GPU matrix math so peak VRAM stays tiny (< 4 GB!)
    del text_model
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    t_comp = time.time()
    skel = compute_skeleton_from_doors_and_mlps(
        head_doors=head_doors,
        mlp_blocks=mlp_blocks,
        dev=dev,
        keep_full_switch_profiles=True,
        k_max=args.k_max,
    )
    print(f"[skeleton] Computed 4-door CKA, H2H, Switch-Wiring & Unsupervised Clustering in {time.time() - t_comp:.1f}s", flush=True)

    det_check_diff = 0.0
    if args.verify_det:
        cka_q_2 = _batched_centered_cka_matrix([h["Q"] for h in head_doors], dev)
        h2h_q_2 = _batched_h2h_subdoor_matrix([h["O"] for h in head_doors], [h["Q"] for h in head_doors], [h["rung"] for h in head_doors], dev)
        d1 = float(np.max(np.abs(skel["matrices_np"]["CKA_qry"] - cka_q_2))) if all(h["gate"] is None for h in head_doors) else float(np.max(np.abs(_batched_centered_cka_matrix([h["Q"] for h in head_doors], dev) - cka_q_2)))
        d2 = float(np.max(np.abs(skel["matrices_np"]["H2H_to_Q"] - h2h_q_2)))
        det_check_diff = max(d1, d2)
        print(f"[skeleton] Determinism check max diff = {det_check_diff:.3e}", flush=True)

    # Strictly POST-HOC functional overlay (ONLY AFTER unsupervised clusters are locked!)
    step2_path = args.step2_json
    if not step2_path:
        cand = os.path.join(PARENT_DIR, "shape_atlas", "out", "step2_mixer_marks_xray.json")
        if os.path.isfile(cand):
            step2_path = cand
    overlay = run_posthoc_step2_overlay(
        heads=skel["heads"],
        clustering=skel["unsupervised_clustering"],
        block_mean_src=skel["matrices_np"]["block_mean_src"],
        block_mean_write=skel["matrices_np"]["block_mean_write"],
        step2_json_path=step2_path,
    )

    # Build per-cluster switch branch summary + compact .pt artifacts (< 60 MiB each!)
    os.makedirs(args.out_dir, exist_ok=True)
    k_star = int(skel["unsupervised_clustering"]["selected_k"]["k_star"])
    lbl_star = np.array(skel["unsupervised_clustering"]["k_sweep"][str(k_star)]["spectral"]["labels"], dtype=np.int64)
    profs = skel["full_switch_profiles"]

    switch_branch_summary: List[Dict[str, Any]] = []
    cluster_src_fp16 = torch.zeros((k_star, n_blocks, M), dtype=torch.float16)
    cluster_qry_fp16 = torch.zeros((k_star, n_blocks, M), dtype=torch.float16)
    cluster_write_fp16 = torch.zeros((k_star, n_blocks, M), dtype=torch.float16)

    blk_t = torch.arange(n_blocks, dtype=torch.long)
    for c in range(k_star):
        c_idx = np.where(lbl_star == c)[0]
        c_idx_t = torch.tensor(c_idx, dtype=torch.long)
        rungs_c_t = torch.tensor([skel["heads"][int(i)]["rung"] for i in c_idx], dtype=torch.long)
        # Causal active-head count per block (r_h > b for src/qry, r_h <= b for write) — zero structural-zero dilution!
        up_cnt = (rungs_c_t[:, None] > blk_t[None, :]).sum(dim=0).float()    # (n_blocks,)
        dn_cnt = (rungs_c_t[:, None] <= blk_t[None, :]).sum(dim=0).float()   # (n_blocks,)
        src_c = torch.where(
            up_cnt[:, None] > 0,
            profs["src"][c_idx_t].float().sum(dim=0) / up_cnt[:, None].clamp_min(1.0),
            torch.zeros((n_blocks, M), dtype=torch.float32),
        )
        qry_c = torch.where(
            up_cnt[:, None] > 0,
            profs["qry"][c_idx_t].float().sum(dim=0) / up_cnt[:, None].clamp_min(1.0),
            torch.zeros((n_blocks, M), dtype=torch.float32),
        )
        wr_c = torch.where(
            dn_cnt[:, None] > 0,
            profs["write"][c_idx_t].float().sum(dim=0) / dn_cnt[:, None].clamp_min(1.0),
            torch.zeros((n_blocks, M), dtype=torch.float32),
        )
        cluster_src_fp16[c] = src_c.to(torch.float16)
        cluster_qry_fp16[c] = qry_c.to(torch.float16)
        cluster_write_fp16[c] = wr_c.to(torch.float16)

        # Top-16 upstream & downstream switches across all blocks
        flat_src = src_c.reshape(-1)
        top_up_v, top_up_i = torch.topk(flat_src, k=min(16, flat_src.numel()))
        flat_wr = wr_c.reshape(-1)
        top_dn_v, top_dn_i = torch.topk(flat_wr, k=min(16, flat_wr.numel()))

        switch_branch_summary.append({
            "cluster_id": int(c),
            "size": int(c_idx.size),
            "causal_up_head_count": [int(x) for x in up_cnt.tolist()],
            "causal_dn_head_count": [int(x) for x in dn_cnt.tolist()],
            "block_mean_src": [round(float(x), 4) for x in src_c.mean(dim=1).tolist()],
            "block_mean_qry": [round(float(x), 4) for x in qry_c.mean(dim=1).tolist()],
            "block_mean_write": [round(float(x), 4) for x in wr_c.mean(dim=1).tolist()],
            "top16_upstream_switches": [
                {"block": int(ii.item() // M), "switch": int(ii.item() % M), "enrichment": round(float(vv.item()), 4)}
                for vv, ii in zip(top_up_v, top_up_i)
                if float(vv.item()) > 0.0
            ],
            "top16_downstream_switches": [
                {"block": int(ii.item() // M), "switch": int(ii.item() % M), "enrichment": round(float(vv.item()), 4)}
                for vv, ii in zip(top_dn_v, top_dn_i)
                if float(vv.item()) > 0.0
            ],
        })

    # Save compact .pt files (every single file strictly < 60 MiB using .clone()!)
    mats_pt = {k: torch.from_numpy(v.astype(np.float32)) for k, v in skel["matrices_np"].items()}
    mats_pt["heads_meta"] = skel["heads"]
    mats_pt["upgma_dendrogram_order"] = torch.tensor(skel["unsupervised_clustering"]["upgma_dendrogram_order"], dtype=torch.int64)
    mats_pt["spectral_labels_by_k"] = {
        str(k): torch.tensor(v, dtype=torch.int64) for k, v in skel["spectral_labels_by_k"].items()
    }
    mats_pt["upgma_labels_by_k"] = {
        str(k): torch.tensor(v, dtype=torch.int64) for k, v in skel["upgma_labels_by_k"].items()
    }
    torch.save(mats_pt, os.path.join(args.out_dir, "head_wiring_matrices.pt"))

    torch.save(
        {
            "k_star": k_star,
            "labels_spectral_kstar": torch.from_numpy(lbl_star),
            "cluster_src_fp16": cluster_src_fp16,
            "cluster_qry_fp16": cluster_qry_fp16,
            "cluster_write_fp16": cluster_write_fp16,
        },
        os.path.join(args.out_dir, "cluster_switch_profiles.pt"),
    )

    # Shard full 336 x 24 x 6144 switch profiles in 2 clean halves (< 55 MiB each, using .clone()!)
    mid = n_blocks // 2
    for door_key in ("src", "qry", "write"):
        t_full = profs[door_key]
        torch.save(
            {"block_start": 0, "block_end": mid, "profile_fp16": t_full[:, :mid, :].clone()},
            os.path.join(args.out_dir, f"head_switch_{door_key}_part0.pt"),
        )
        torch.save(
            {"block_start": mid, "block_end": n_blocks, "profile_fp16": t_full[:, mid:, :].clone()},
            os.path.join(args.out_dir, f"head_switch_{door_key}_part1.pt"),
        )

    # Assert every saved .pt file is strictly < 80 MiB (90 MiB tunnel safety!)
    pt_sizes_mb: Dict[str, float] = {}
    for fn in sorted(os.listdir(args.out_dir)):
        if fn.endswith(".pt"):
            mb = os.path.getsize(os.path.join(args.out_dir, fn)) / (1024.0 * 1024.0)
            pt_sizes_mb[fn] = round(mb, 2)
            assert mb < 80.0, f"Artifact {fn} exceeded 80 MiB ({mb:.2f} MiB)!"

    # Build final compact JSON
    mats_np = skel["matrices_np"]
    out_json = {
        "meta": {
            "model_path": args.model_path,
            "gpu": gpu_name,
            "dtype": str(dtype),
            "tf32_disabled": True,
            "n_blocks": n_blocks,
            "hidden_size": D,
            "mlp_width": M,
            "n_heads": n_heads,
            "n_full_attn_heads": n_fa,
            "n_deltanet_heads": n_dn,
            "elapsed_s": round(time.time() - t0, 2),
            "det_check_diff": det_check_diff,
            "pt_files_mb": pt_sizes_mb,
        },
        "heads": skel["heads"],
        "matrices": {
            "S_unified": _round_mat(mats_np["S_unified"], 4),
            "S_src": _round_mat(mats_np["S_src"], 4),
            "S_qry": _round_mat(mats_np["S_qry"], 4),
            "S_write": _round_mat(mats_np["S_write"], 4),
            "S_h2h_role": _round_mat(mats_np["S_h2h_role"], 4),
            "H2H_total": _round_mat(mats_np["H2H_total"], 4),
        },
        "top_100_h2h_bridges": skel["top_100_h2h_bridges"],
        "shared_kv_audit": skel["shared_kv_audit"],
        "unsupervised_clustering": skel["unsupervised_clustering"],
        "posthoc_functional_overlay": overlay,
        "switch_branch_summary": switch_branch_summary,
    }

    json_path = args.json_out if args.json_out else os.path.join(args.out_dir, "head_static_skeleton.json")
    os.makedirs(os.path.dirname(os.path.abspath(json_path)), exist_ok=True)
    with open(json_path, "w") as f:
        json.dump(out_json, f)

    json_mb = os.path.getsize(json_path) / (1024.0 * 1024.0)
    sel = skel["unsupervised_clustering"]["selected_k"]
    print(f"[skeleton] DONE in {time.time() - t0:.1f}s! JSON={json_path} ({json_mb:.2f} MiB)", flush=True)
    print(f"[skeleton] Selected k*={sel['k_star']} (mod={sel['best_modularity']}, best_sil_k={sel['k_best_silhouette']} sil={sel['best_silhouette']}, eigengap_k={sel['k_best_eigengap']})", flush=True)
    print(f"[skeleton] Shared-KV L19 check:", [p for p in skel["shared_kv_audit"] if p["head_a"] == "L19_FAh01" and p["head_b"] == "L19_FAh03"], flush=True)


if __name__ == "__main__":
    main()
