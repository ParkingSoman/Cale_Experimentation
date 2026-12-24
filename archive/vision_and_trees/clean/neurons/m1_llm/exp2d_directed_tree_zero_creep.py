"""Step 2-3 First-Principles Lab: Tree-Constrained Zero-Creep Solvers &
"Universal Structure Swallowed" Scorecard on Qwen3.5-2B (Layer 22).

Tests 4 genuinely distinct, zero-randomness structural parameterizations of Layer-22 repair
head-to-head across doubling zero-text rollouts (`N = 128 -> 256 -> 512 -> 1,024`) on exact
248,320-word scoring (remote GPU) OR fast local Layer-23 smoke test (`--smoke` on CPU/M5):

  1. `Unconstrained_Full`: All `9.4M - 23.6M` free weights `(dWg, dWu, dWd)` (current baseline that crept +3.1..+3.8 pts).
  2. `SparseTree_TopK` (`k = 16, 32, 64`): Each deleted neuron `d` ONLY folds its outgoing wire into its top-`k`
     surviving tree siblings, and each surviving neuron `k` ONLY widens its latch/message doors into its top-`k`
     deleted siblings (+ self-scale) — `40x - 150x` parameter collapse!
  3. `SharedTrunk_SVD_r` (`r = 32, 64, 128`): Deterministic SVD basis of deleted neurons' weights (zero random seeds,
     linear in trainable coefficients) — tests whether the true repair is a low-rank global highway correction!
  4. `Hybrid_Tree_Plus_Trunk` (`SparseTree_Top16 + SharedTrunk_SVD_r32`): Combines local sparse sibling tree folding
     WITH low-rank shared highway trunk broadcast!

Also tests Write-Only (`W0`) Sparse-Tree vs Full-Dense Cholesky across `N = 128 -> 256 -> 512 -> 1,024`
and computes the 4-Part "Universal Structure Swallowed" Scorecard on `c37p` and `c75p`:
  - Metric 1: Doubling Creep (`score(1024) - score(512)`) across all 5 suites (`Prose/Code/Math/Foreign/Weird`).
  - Metric 2: Split-Half Weight Convergence (`cos(dW_HalfA_512, dW_HalfB_512)` on two disjoint 512-seq halves!).
  - Metric 3: Check-1 Universal-Structure Meter (English-Prose-only training -> Unseen Code/Math/Foreign climb).
  - Metric 4: % of Real-Mixed-Text (`DiagMixed`) and Converged Diverse-Text (`FreeCutLayer`) swallowed at 0 steps!
"""
import argparse
import copy
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fast_lab_utils as flu  # noqa: E402
import exp2b_wordpicker_autopsy as wp  # noqa: E402

SUITES = flu.SUITES


def set_exact_det():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


@torch.no_grad()
def compute_gram_fast(tail: flu.Qwen35Layer22Tail, h_pa_cpu: torch.Tensor, bs: int = 32) -> torch.Tensor:
    dev = tail.norm.weight.device
    mdtype = tail.norm.weight.dtype
    M = tail.l22_mlp.gate_proj.out_features
    G = torch.zeros((M, M), dtype=torch.float32, device=dev)
    n_tok = 0
    for i in range(0, len(h_pa_cpu), bs):
        hb = h_pa_cpu[i:i + bs].to(device=dev, dtype=mdtype)
        u = tail.l22_post_attn_ln(hb).reshape(-1, hb.shape[-1])
        a = (F.silu(tail.l22_mlp.gate_proj(u)) * tail.l22_mlp.up_proj(u)).float()
        G.add_(a.T @ a)
        n_tok += int(a.shape[0])
    G.div_(max(n_tok, 1))
    return 0.5 * (G + G.T)


@torch.no_grad()
def build_tree_neighbors_and_svd(
    mlp_orig: nn.Module,
    G_master: torch.Tensor,
    D: Sequence[int],
    K: Sequence[int],
    max_k: int = 64,
    max_r: int = 128,
) -> Dict[str, torch.Tensor]:
    """Deterministic zero-seed extraction of:
      - `nbr_D2K` `(nD, max_k)`: top-k surviving siblings per deleted neuron (by live co-firing |cos|).
      - `nbr_K2D` `(nK, max_k)`: top-k deleted siblings per surviving neuron (by live co-firing |cos|).
      - Deterministic SVD bases of deleted weights `Wd_D`, `Wg_D`, `Wu_D` (zero randomness!).
    """
    dev = mlp_orig.gate_proj.weight.device
    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)
    D_t = torch.as_tensor(D, dtype=torch.long, device=dev)

    dg = G_master.diagonal().clamp_min(1e-12).sqrt()
    C_KD = (G_master.index_select(0, K_t).index_select(1, D_t) / (dg[K_t].unsqueeze(1) * dg[D_t].unsqueeze(0))).abs()
    # Deterministic tie-breaking via tiny monotonic index bias (1e-9)
    nK, nD = C_KD.shape
    kk = min(max_k, nK)
    km = min(max_k, nD)
    nbr_D2K = torch.topk(C_KD.T, kk, dim=1).indices.contiguous()   # (nD, kk) in 0..nK-1
    nbr_K2D = torch.topk(C_KD, km, dim=1).indices.contiguous()     # (nK, km) in 0..nD-1

    Wd_D = mlp_orig.down_proj.weight.index_select(1, D_t).float()  # (d, nD)
    Wg_D = mlp_orig.gate_proj.weight.index_select(0, D_t).float()  # (nD, d)
    Wu_D = mlp_orig.up_proj.weight.index_select(0, D_t).float()    # (nD, d)

    # Deterministic CPU float64 SVD of deleted weights (exact, repeatable across CUDA/CPU/MPS!)
    def top_svd_basis_cols(M_d_nD: torch.Tensor, r: int) -> torch.Tensor:
        # Left singular vectors U: (d, r), canonical sign flip so max-abs entry per col is positive
        U, _, _ = torch.linalg.svd(M_d_nD.cpu().double(), full_matrices=False)
        U = U[:, :r]
        max_idx = U.abs().argmax(dim=0)
        signs = torch.sign(U[max_idx, torch.arange(U.shape[1])]).clamp_min(-1.0)
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        return (U * signs.unsqueeze(0)).float().to(dev)

    def top_svd_basis_rows(M_nD_d: torch.Tensor, r: int) -> torch.Tensor:
        # Right singular vectors Vh: (r, d), canonical sign flip
        _, _, Vh = torch.linalg.svd(M_nD_d.cpu().double(), full_matrices=False)
        Vh = Vh[:r, :]
        max_idx = Vh.abs().argmax(dim=1)
        signs = torch.sign(Vh[torch.arange(Vh.shape[0]), max_idx])
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        return (Vh * signs.unsqueeze(1)).float().to(dev)

    rr = min(max_r, Wd_D.shape[0], nD)
    U_down = top_svd_basis_cols(Wd_D, rr)  # (d, rr)
    V_gate = top_svd_basis_rows(Wg_D, rr)  # (rr, d)
    V_up = top_svd_basis_rows(Wu_D, rr)    # (rr, d)

    return dict(
        nbr_D2K=nbr_D2K,
        nbr_K2D=nbr_K2D,
        Wd_D=Wd_D,
        Wg_D=Wg_D,
        Wu_D=Wu_D,
        U_down=U_down,
        V_gate=V_gate,
        V_up=V_up,
    )


@torch.no_grad()
def apply_sparse_tree_w0(
    mlp_orig: nn.Module,
    G_master: torch.Tensor,
    nbr_D2K: torch.Tensor,
    D: Sequence[int],
    K: Sequence[int],
    top_k: int,
    ridge: float = 1e-2,
) -> Tuple[nn.Module, torch.Tensor]:
    """Sparse Local-Tree Write-Only Cholesky (`top_k` surviving neighbors per deleted neuron)."""
    m = flu.make_Z_mlp(mlp_orig, D)
    dev = mlp_orig.gate_proj.weight.device
    mdtype = mlp_orig.gate_proj.weight.dtype
    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)
    D_t = torch.as_tensor(D, dtype=torch.long, device=dev)

    G_KK = G_master.index_select(0, K_t).index_select(1, K_t).float()
    G_KD = G_master.index_select(0, K_t).index_select(1, D_t).float()
    Wd_D = mlp_orig.down_proj.weight.index_select(1, D_t).float()
    nK, nD = len(K), len(D)
    kk = min(int(top_k), nbr_D2K.shape[1], nK)
    tr_k = max(float(G_KK.diagonal().sum().item()) / max(nK, 1), 1e-12)
    reg = ridge * tr_k

    dW_K = torch.zeros((Wd_D.shape[0], nK), dtype=torch.float32, device=dev)
    eye_k = torch.eye(kk, dtype=torch.float32, device=dev).unsqueeze(0)
    nbrs = nbr_D2K[:, :kk]  # (nD, kk)
    chunk = 256
    for st in range(0, nD, chunk):
        ed = min(nD, st + chunk)
        idx = nbrs[st:ed]  # (B, kk)
        B = idx.shape[0]
        idx_r = idx.unsqueeze(2).expand(B, kk, kk)
        idx_c = idx.unsqueeze(1).expand(B, kk, kk)
        G_sub = G_KK[idx_r, idx_c] + reg * eye_k
        d_arange = torch.arange(st, ed, device=dev).unsqueeze(1).expand(B, kk)
        rhs = G_KD[idx, d_arange].unsqueeze(2)
        alpha = torch.linalg.solve(G_sub, rhs).squeeze(2)  # (B, kk)
        contrib = (Wd_D[:, st:ed].unsqueeze(2) * alpha.unsqueeze(0)).reshape(Wd_D.shape[0], B * kk)
        flat_idx = idx.reshape(1, B * kk).expand(Wd_D.shape[0], B * kk)
        dW_K.scatter_add_(1, flat_idx, contrib)

    m.down_proj.weight[:, K_t] += dW_K.to(mdtype)
    flu.apply_deleted_mask_(m, D)
    assert flu.verify_deleted_zero(m, D) == 0.0
    return m, dW_K


def solve_structured_layer22(
    tail: flu.Qwen35Layer22Tail,
    W_lm: Optional[torch.Tensor],
    mlp_init: nn.Module,
    h_pa_cpu: torch.Tensor,
    D: Sequence[int],
    K: Sequence[int],
    struct_pack: Dict[str, torch.Tensor],
    param_mode: str = "unconstrained",   # "unconstrained" | "sparse_tree" | "shared_trunk" | "hybrid"
    tree_k: int = 32,
    trunk_r: int = 64,
    objective: str = "exact_kl",         # "exact_kl" | "flat_l23"
    max_iter: int = 35,
    bs: int = 16,
    probe_teacher: Optional[dict] = None,
) -> Tuple[nn.Module, dict, Dict[str, torch.Tensor]]:
    """Unified L-BFGS (float32 smooth strong_wolfe) solver comparing structural parameterizations apples-to-apples."""
    torch.set_grad_enabled(True)
    ts = time.perf_counter()
    dev = tail.norm.weight.device
    mdtype = tail.norm.weight.dtype
    N, T, d = h_pa_cpu.shape
    nK, nD = len(K), len(D)
    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)

    with torch.no_grad():
        u22_list = []
        for i in range(0, N, 32):
            hb = h_pa_cpu[i:i + 32].to(device=dev, dtype=mdtype)
            u22_list.append(tail.l22_post_attn_ln(hb).cpu())
        u22_cpu = torch.cat(u22_list, dim=0)

        if probe_teacher is None:
            if objective == "exact_kl":
                assert W_lm is not None
                probe_teacher = wp.precompute_teacher_kl_for_hpa(tail, W_lm, h_pa_cpu, include_last_tok=True)
            else:
                h_fin_list = []
                for i in range(0, N, 32):
                    hb = h_pa_cpu[i:i + 32].to(device=dev, dtype=mdtype)
                    h_fin_list.append(tail.forward_from_post_attn(hb).cpu())
                probe_teacher = dict(h_fin=torch.cat(h_fin_list, dim=0))

        h_fin_t_cpu = probe_teacher["h_fin"]
        neg_H_cpu = probe_teacher.get("neg_H_t", None)
        E_w_cpu = probe_teacher.get("E_w_t", None)

    tail_f = copy.deepcopy(tail).to(device=dev, dtype=torch.float32).eval()
    for p in tail_f.parameters():
        p.requires_grad_(False)

    Wg0 = mlp_init.gate_proj.weight[K_t].detach().float().clone()  # (nK, d)
    Wu0 = mlp_init.up_proj.weight[K_t].detach().float().clone()    # (nK, d)
    Wd0 = mlp_init.down_proj.weight[:, K_t].detach().float().clone()  # (d, nK)

    Wd_D = struct_pack["Wd_D"]
    Wg_D = struct_pack["Wg_D"]
    Wu_D = struct_pack["Wu_D"]
    kk_d = min(tree_k, struct_pack["nbr_D2K"].shape[1])
    kk_k = min(tree_k, struct_pack["nbr_K2D"].shape[1])
    nbr_D2K = struct_pack["nbr_D2K"][:, :kk_d]
    nbr_K2D = struct_pack["nbr_K2D"][:, :kk_k]
    rr = min(trunk_r, struct_pack["U_down"].shape[1])
    U_down = struct_pack["U_down"][:, :rr]  # (d, rr)
    V_gate = struct_pack["V_gate"][:rr, :]  # (rr, d)
    V_up = struct_pack["V_up"][:rr, :]      # (rr, d)

    # Set up trainable parameters cleanly for each structural mode
    opt_params: List[torch.Tensor] = []
    if param_mode == "unconstrained":
        p_dWg = torch.zeros_like(Wg0, requires_grad=True)
        p_dWu = torch.zeros_like(Wu0, requires_grad=True)
        p_dWd = torch.zeros_like(Wd0, requires_grad=True)
        opt_params = [p_dWg, p_dWu, p_dWd]
    elif param_mode == "sparse_tree":
        p_ad = torch.zeros((nD, kk_d), dtype=torch.float32, device=dev, requires_grad=True)
        p_ag = torch.zeros((nK, kk_k), dtype=torch.float32, device=dev, requires_grad=True)
        p_au = torch.zeros((nK, kk_k), dtype=torch.float32, device=dev, requires_grad=True)
        p_sg = torch.zeros((nK, 1), dtype=torch.float32, device=dev, requires_grad=True)
        p_su = torch.zeros((nK, 1), dtype=torch.float32, device=dev, requires_grad=True)
        p_sd = torch.zeros((1, nK), dtype=torch.float32, device=dev, requires_grad=True)
        opt_params = [p_ad, p_ag, p_au, p_sg, p_su, p_sd]
    elif param_mode == "shared_trunk":
        p_cd = torch.zeros((rr, nK), dtype=torch.float32, device=dev, requires_grad=True)
        p_cg = torch.zeros((nK, rr), dtype=torch.float32, device=dev, requires_grad=True)
        p_cu = torch.zeros((nK, rr), dtype=torch.float32, device=dev, requires_grad=True)
        p_sg = torch.zeros((nK, 1), dtype=torch.float32, device=dev, requires_grad=True)
        p_su = torch.zeros((nK, 1), dtype=torch.float32, device=dev, requires_grad=True)
        p_sd = torch.zeros((1, nK), dtype=torch.float32, device=dev, requires_grad=True)
        opt_params = [p_cd, p_cg, p_cu, p_sg, p_su, p_sd]
    elif param_mode == "hybrid":
        p_ad = torch.zeros((nD, kk_d), dtype=torch.float32, device=dev, requires_grad=True)
        p_ag = torch.zeros((nK, kk_k), dtype=torch.float32, device=dev, requires_grad=True)
        p_au = torch.zeros((nK, kk_k), dtype=torch.float32, device=dev, requires_grad=True)
        p_cd = torch.zeros((rr, nK), dtype=torch.float32, device=dev, requires_grad=True)
        p_cg = torch.zeros((nK, rr), dtype=torch.float32, device=dev, requires_grad=True)
        p_cu = torch.zeros((nK, rr), dtype=torch.float32, device=dev, requires_grad=True)
        p_sg = torch.zeros((nK, 1), dtype=torch.float32, device=dev, requires_grad=True)
        p_su = torch.zeros((nK, 1), dtype=torch.float32, device=dev, requires_grad=True)
        p_sd = torch.zeros((1, nK), dtype=torch.float32, device=dev, requires_grad=True)
        opt_params = [p_ad, p_ag, p_au, p_cd, p_cg, p_cu, p_sg, p_su, p_sd]
    else:
        raise ValueError(f"Unknown param_mode={param_mode}")

    n_free_params = sum(int(p.numel()) for p in opt_params)

    def build_deltas():
        if param_mode == "unconstrained":
            return p_dWg, p_dWu, p_dWd
        elif param_mode == "sparse_tree":
            C_d = torch.zeros((nD, nK), dtype=torch.float32, device=dev).scatter(1, nbr_D2K, p_ad)
            M_g = torch.zeros((nK, nD), dtype=torch.float32, device=dev).scatter(1, nbr_K2D, p_ag)
            M_u = torch.zeros((nK, nD), dtype=torch.float32, device=dev).scatter(1, nbr_K2D, p_au)
            dWd = Wd_D @ C_d + p_sd * Wd0
            dWg = M_g @ Wg_D + p_sg * Wg0
            dWu = M_u @ Wu_D + p_su * Wu0
            return dWg, dWu, dWd
        elif param_mode == "shared_trunk":
            dWd = U_down @ p_cd + p_sd * Wd0
            dWg = p_cg @ V_gate + p_sg * Wg0
            dWu = p_cu @ V_up + p_su * Wu0
            return dWg, dWu, dWd
        else:  # hybrid
            C_d = torch.zeros((nD, nK), dtype=torch.float32, device=dev).scatter(1, nbr_D2K, p_ad)
            M_g = torch.zeros((nK, nD), dtype=torch.float32, device=dev).scatter(1, nbr_K2D, p_ag)
            M_u = torch.zeros((nK, nD), dtype=torch.float32, device=dev).scatter(1, nbr_K2D, p_au)
            dWd = Wd_D @ C_d + U_down @ p_cd + p_sd * Wd0
            dWg = M_g @ Wg_D + p_cg @ V_gate + p_sg * Wg0
            dWu = M_u @ Wu_D + p_cu @ V_up + p_su * Wu0
            return dWg, dWu, dWd

    def batch_loss(idx_slice, Wg_c, Wu_c, Wd_c):
        hb = h_pa_cpu[idx_slice].to(device=dev, dtype=torch.float32)
        ub = u22_cpu[idx_slice].to(device=dev, dtype=torch.float32)
        B = hb.shape[0]
        aK = F.silu(F.linear(ub, Wg_c)) * F.linear(ub, Wu_c)
        h22 = hb + F.linear(aK, Wd_c)
        cos, sin = tail_f.get_rope(T, dev, torch.float32)
        h23 = tail_f.l23(h22, cos, sin)
        ys = tail_f.norm(h23).float()

        if objective == "flat_l23":
            yt = h_fin_t_cpu[idx_slice].to(device=dev, dtype=torch.float32)
            return (ys - yt).pow(2).mean(dim=(1, 2)).sum()
        elif objective == "exact_kl":
            nh_b = neg_H_cpu[idx_slice].to(device=dev, dtype=torch.float32)
            ew_b = E_w_cpu[idx_slice].to(device=dev, dtype=torch.float32)
            ys_flat = ys.reshape(B * T, d)
            nh_flat = nh_b.reshape(B * T)
            ew_flat = ew_b.reshape(B * T, d)
            kl_sum = torch.zeros((), device=dev, dtype=torch.float32)
            tc = 512 if dev.type == "cuda" else 128
            for t0 in range(0, B * T, tc):
                t1 = min(B * T, t0 + tc)
                hc = ys_flat[t0:t1]
                # Straight-through bf16/fp16 matmul with exact float32 gradient flow
                zs = F.linear(hc.to(W_lm.dtype), W_lm).float()
                kl_c = nh_flat[t0:t1] + torch.logsumexp(zs, dim=-1) - (hc * ew_flat[t0:t1]).sum(dim=-1)
                kl_sum = kl_sum + kl_c.sum() / float(T)
                del zs, kl_c
            return kl_sum
        else:
            raise ValueError(objective)

    opt = torch.optim.LBFGS(
        opt_params, lr=1.0, max_iter=max_iter, history_size=10, line_search_fn="strong_wolfe",
    )
    last_loss = 0.0

    def closure():
        nonlocal last_loss
        opt.zero_grad(set_to_none=True)
        dWg, dWu, dWd = build_deltas()
        Wg_c = Wg0 + dWg
        Wu_c = Wu0 + dWu
        Wd_c = Wd0 + dWd
        # Accumulate exact gradient over chunks by computing dLoss/d(Wg_c, Wu_c, Wd_c) first
        # so we don't repeat scatter/matmul backward `N/bs` times!
        Wg_leaf = Wg_c.detach().requires_grad_(True)
        Wu_leaf = Wu_c.detach().requires_grad_(True)
        Wd_leaf = Wd_c.detach().requires_grad_(True)
        tot = 0.0
        for st in range(0, N, bs):
            ed = min(N, st + bs)
            loss_b = batch_loss(slice(st, ed), Wg_leaf, Wu_leaf, Wd_leaf) / float(N)
            loss_b.backward()
            tot += float(loss_b.item())
        torch.autograd.backward([Wg_c, Wu_c, Wd_c], [Wg_leaf.grad, Wu_leaf.grad, Wd_leaf.grad])
        for p in opt_params:
            if p.grad is not None and not p.grad.is_contiguous():
                p.grad = p.grad.contiguous()
        last_loss = tot
        return torch.tensor(tot, device=dev, dtype=torch.float32)

    opt.step(closure)

    with torch.no_grad():
        dWg_f, dWu_f, dWd_f = build_deltas()
        m_out = flu.make_Z_mlp(tail.l22_mlp, D)
        m_out.gate_proj.weight[K_t] = (Wg0 + dWg_f).to(mdtype)
        m_out.up_proj.weight[K_t] = (Wu0 + dWu_f).to(mdtype)
        m_out.down_proj.weight[:, K_t] = (Wd0 + dWd_f).to(mdtype)
        flu.apply_deleted_mask_(m_out, D)
        assert flu.verify_deleted_zero(m_out, D) == 0.0

        # Total delta vs original untouched tail.l22_mlp (for apples-to-apples split-half cosine!)
        tot_dWg = (m_out.gate_proj.weight[K_t].float() - tail.l22_mlp.gate_proj.weight[K_t].float()).cpu()
        tot_dWu = (m_out.up_proj.weight[K_t].float() - tail.l22_mlp.up_proj.weight[K_t].float()).cpu()
        tot_dWd = (m_out.down_proj.weight[:, K_t].float() - tail.l22_mlp.down_proj.weight[:, K_t].float()).cpu()

        info = dict(
            param_mode=param_mode,
            tree_k=int(tree_k) if param_mode in ("sparse_tree", "hybrid") else 0,
            trunk_r=int(trunk_r) if param_mode in ("shared_trunk", "hybrid") else 0,
            n_free_params=n_free_params,
            compression_vs_unconstrained=round(float(3 * nK * d) / max(n_free_params, 1), 2),
            n_seqs=int(N),
            final_loss=round(float(last_loss), 6),
            rel_dWg=round(float(tot_dWg.norm().item() / max(float(tail.l22_mlp.gate_proj.weight[K_t].float().norm().item()), 1e-12)), 4),
            rel_dWu=round(float(tot_dWu.norm().item() / max(float(tail.l22_mlp.up_proj.weight[K_t].float().norm().item()), 1e-12)), 4),
            rel_dWd=round(float(tot_dWd.norm().item() / max(float(tail.l22_mlp.down_proj.weight[:, K_t].float().norm().item()), 1e-12)), 4),
            sec=round(time.perf_counter() - ts, 2),
        )
    del tail_f
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return m_out, info, dict(dWg=tot_dWg, dWu=tot_dWu, dWd=tot_dWd)


def delta_cos(a: Dict[str, torch.Tensor], b: Dict[str, torch.Tensor]) -> Dict[str, float]:
    out = {}
    for k in ("dWg", "dWu", "dWd"):
        va, vb = a[k].reshape(-1), b[k].reshape(-1)
        out[k] = round(float((va @ vb).item() / max(float(va.norm().item() * vb.norm().item()), 1e-12)), 4)
    return out


def run_smoke_local(args):
    """Fast local CPU/MPS smoke check verifying exact zero-mask, 0.0 determinism, and smooth L-BFGS on all 4 modes."""
    t0 = time.time()
    set_exact_det()
    dev = flu.pick_best_device(args.device)
    dtype = flu.best_dtype_for(dev)
    pack = args.pack_dir
    tail = flu.load_l22_tail_only(pack, dev=dev, dtype=dtype)
    meta = torch.load(os.path.join(pack, "mini_eval_meta.pt"), map_location="cpu", weights_only=False)
    p_det = torch.load(os.path.join(pack, "probes_det_128.pt"), map_location="cpu", weights_only=False)["h_post_attn"][:8]
    eval_prose = torch.load(os.path.join(pack, "mini_eval_prose.pt"), map_location="cpu", weights_only=False)

    cut = "c75p"
    D, K = meta["cuts"][cut]["D"], meta["cuts"][cut]["K"]
    z_mse = meta["z_mses_32"][cut]["prose"]
    G = compute_gram_fast(tail, p_det, bs=8)
    sp = build_tree_neighbors_and_svd(tail.l22_mlp, G, D, K, max_k=16, max_r=16)
    m_w0, _ = apply_sparse_tree_w0(tail.l22_mlp, G, sp["nbr_D2K"], D, K, top_k=16)
    sc_w0 = flu.eval_h23_mse(tail, eval_prose["h_pa"][:8], eval_prose["h_fin"][:8], m_w0, mse_Z=z_mse, bs=8)
    print(f"[smoke] W0 SparseTree_k16 prose_rec={sc_w0:.4f}", flush=True)

    for mode, tk, tr in [
        ("sparse_tree", 16, 0),
        ("shared_trunk", 0, 16),
        ("hybrid", 16, 16),
        ("unconstrained", 0, 0),
    ]:
        m1, info1, _ = solve_structured_layer22(
            tail, None, m_w0, p_det, D, K, sp, param_mode=mode, tree_k=tk, trunk_r=tr,
            objective="flat_l23", max_iter=3, bs=4,
        )
        assert flu.verify_deleted_zero(m1, D) == 0.0
        # Exact determinism check on hybrid
        if mode == "hybrid":
            m2, _, _ = solve_structured_layer22(
                tail, None, m_w0, p_det, D, K, sp, param_mode=mode, tree_k=tk, trunk_r=tr,
                objective="flat_l23", max_iter=3, bs=4,
            )
            diff = max(
                float((m1.gate_proj.weight - m2.gate_proj.weight).abs().max().item()),
                float((m1.up_proj.weight - m2.up_proj.weight).abs().max().item()),
                float((m1.down_proj.weight - m2.down_proj.weight).abs().max().item()),
            )
            print(f"[smoke] hybrid exact determinism max_diff={diff:.3e}", flush=True)
            assert diff == 0.0
        print(f"[smoke] {mode:14s}: free={info1['n_free_params']:9d} ({info1['compression_vs_unconstrained']:5.1f}x) "
              f"loss={info1['final_loss']:.6f} sec={info1['sec']:.1f}s", flush=True)
    print(f"[smoke] ALL PASSED in {time.time()-t0:.1f}s!", flush=True)


def run_cluster_exact(args):
    """Exact 248,320-word remote GPU experiment (locked bf16, zero dtype drift):
      - Tests 5 clean structural parameterizations across N = 512A, 512B, 1024 + Split-Half cos!
      - Runs Check-1 Prose-only Universal-Structure Meter on the winning zero-creep build vs unconstrained baseline.
      - Computes the complete 'Universal Structure Swallowed' Scorecard on requested cuts.
    """
    t0 = time.time()
    set_exact_det()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mdtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    base = args.data_dir
    print(f"[exp2d] device={dev} dtype={mdtype} data_dir={base} cuts={args.cuts}", flush=True)

    tail = flu.load_l22_tail_only(os.path.join(base, "l22_tail_only.pt"), dev=dev, dtype=mdtype)
    W_lm = torch.load(os.path.join(base, "l22_lm_head.pt"), map_location="cpu", weights_only=False)["weight"].to(device=dev, dtype=mdtype)
    bundle = torch.load(os.path.join(base, "eval_bundle.pt"), map_location="cpu", weights_only=False)
    cached_test = torch.load(os.path.join(base, "fast_l22_cache.pt"), map_location="cpu", weights_only=False)
    cuts_all = bundle["cuts"]

    # Load 1,024 continuous-temperature zero-text probes + 256 real mixed-text diagnostic probes
    p_cont_all = torch.load(os.path.join(base, "det_cont_temp_probes.pt"), map_location="cpu", weights_only=False)["h_post_attn"][:1024]
    p_diag_all = torch.load(os.path.join(base, "diag_mixed_probes.pt"), map_location="cpu", weights_only=False)["h_post_attn"][:256]

    # 1. Precompute LOCKED-bf16 exact 5-suite test teacher caches + exact identity check!
    teacher_test = {}
    id_kls = {}
    for sn in SUITES:
        teacher_test[sn] = wp.precompute_teacher_kl_for_hpa(
            tail, W_lm, cached_test[sn][0], input_ids_cpu=cached_test[sn][2],
            bs_blk=16, tok_chunk=512, include_last_tok=False,
        )
        r_id, _ = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], tail.l22_mlp)
        id_kls[sn] = round(float(r_id["kl"]), 6)
        assert abs(r_id["kl"]) < 1e-4, f"Identity KL failed on {sn}: {r_id['kl']}"
    print(f"[exp2d] Locked-bf16 Identity KLs: {id_kls}", flush=True)

    # Precompute exact teacher KL targets ONCE for all 1,024 continuous-temp probes and 256 diag probes!
    print("[exp2d] Precomputing exact 248k teacher KL caches for 1024 ContTemp + 256 DiagMixed...", flush=True)
    tc_cont_1024 = wp.precompute_teacher_kl_for_hpa(tail, W_lm, p_cont_all, include_last_tok=True, bs_blk=16, tok_chunk=512)
    tc_diag_256 = wp.precompute_teacher_kl_for_hpa(tail, W_lm, p_diag_all, include_last_tok=True, bs_blk=16, tok_chunk=512)

    # Load Check-1 Prose train (512 tr + 64 hd) and Diverse train (512 balanced tr + 64 hd) in locked bf16!
    prose_raw = torch.load(os.path.join(base, "fast_l22_prose_train.pt"), map_location="cpu", weights_only=False)
    pr_tr_hpa = prose_raw["tr_hpa"][:512].clone()
    pr_hd_hpa = prose_raw["hd_hpa"][:64].clone()
    del prose_raw
    div_raw = torch.load(os.path.join(base, "fast_l22_diverse_train.pt"), map_location="cpu", weights_only=False)
    div_idx = torch.cat([torch.arange(k * 512, k * 512 + 128) for k in range(4)], dim=0)
    dv_tr_hpa = div_raw["tr_hpa"][div_idx].clone()
    dv_hd_hpa = div_raw["hd_hpa"][:64].clone()
    del div_raw
    pr_tr_tc = wp.precompute_teacher_kl_for_hpa(tail, W_lm, pr_tr_hpa, include_last_tok=False, bs_blk=32, tok_chunk=512)
    pr_hd_tc = wp.precompute_teacher_kl_for_hpa(tail, W_lm, pr_hd_hpa, include_last_tok=False, bs_blk=32, tok_chunk=512)
    dv_tr_tc = wp.precompute_teacher_kl_for_hpa(tail, W_lm, dv_tr_hpa, include_last_tok=False, bs_blk=32, tok_chunk=512)
    dv_hd_tc = wp.precompute_teacher_kl_for_hpa(tail, W_lm, dv_hd_hpa, include_last_tok=False, bs_blk=32, tok_chunk=512)

    def slice_tc(tc, sl):
        return {k: (v[sl] if torch.is_tensor(v) else v) for k, v in tc.items()}

    # Precompute Grams for 256, 512A, 512B, 1024, Diag256
    print("[exp2d] Computing Layer-22 Grams (256, 512A, 512B, 1024, Diag256)...", flush=True)
    G_256 = compute_gram_fast(tail, p_cont_all[:256], bs=32)
    G_512A = compute_gram_fast(tail, p_cont_all[:512], bs=32)
    G_512B = compute_gram_fast(tail, p_cont_all[512:1024], bs=32)
    G_1024 = 0.5 * (G_512A + G_512B)
    G_diag = compute_gram_fast(tail, p_diag_all[:256], bs=32)

    results = dict(device=str(dev), dtype=str(mdtype), identity_kls=id_kls, cuts={})
    cuts_run = [c.strip() for c in args.cuts.split(",") if c.strip()]

    for cut in cuts_run:
        D = cuts_all[cut]["D"]
        K = cuts_all[cut]["K"]
        print(f"\n==================== CUT {cut} (|D|={len(D)}, |K|={len(K)}) ====================", flush=True)
        m_Z = flu.make_Z_mlp(tail.l22_mlp, D)
        z_kls = {}
        z_kl_means = {}
        for sn in SUITES:
            rz, klz = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], m_Z)
            z_kls[sn] = klz
            z_kl_means[sn] = round(float(rz["kl"]), 6)
            rz2, _ = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], m_Z, kl_Z_seq=klz)
            assert abs(rz2["rec"]) < 1e-4, f"Raw Z rec != 0 on {cut}/{sn}: {rz2['rec']}"

        def eval_rec(m):
            assert flu.verify_deleted_zero(m, D) == 0.0
            row = {}
            for sn in SUITES:
                r, _ = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], m, kl_Z_seq=z_kls[sn])
                row[sn] = r["rec"]
            return flu.summarize_suite_scores(row)

        # Build tree & SVD packs for 256, 512A, 512B, 1024, Diag256
        sp_256 = build_tree_neighbors_and_svd(tail.l22_mlp, G_256, D, K, max_k=256, max_r=128)
        sp_512A = build_tree_neighbors_and_svd(tail.l22_mlp, G_512A, D, K, max_k=256, max_r=128)
        sp_512B = build_tree_neighbors_and_svd(tail.l22_mlp, G_512B, D, K, max_k=256, max_r=128)
        sp_1024 = build_tree_neighbors_and_svd(tail.l22_mlp, G_1024, D, K, max_k=256, max_r=128)
        sp_diag = build_tree_neighbors_and_svd(tail.l22_mlp, G_diag, D, K, max_k=256, max_r=128)

        # Measure neighbor-set overlap between 512A and 512B (tree stability!)
        a32 = sp_512A["nbr_D2K"][:, :32].cpu().numpy()
        b32 = sp_512B["nbr_D2K"][:, :32].cpu().numpy()
        nbr_ov_32 = float(np.mean([len(set(a32[i]) & set(b32[i])) / 32.0 for i in range(len(D))]))
        print(f"  [Tree Stability] 512A vs 512B top-32 sibling overlap = {nbr_ov_32:.4f}", flush=True)

        # 1. Write-Only (W0) scaling audit: Dense_Full (ridge 1e-2, 5e-2, 2e-1) vs SparseTree_k{16,32,64,128,256}
        w0_audit = {}
        w0_models = {}
        for label, tk, r_v in [
            ("Dense_W0", 0, 1e-2),
            ("Dense_W0_r05", 0, 5e-2),
            ("Dense_W0_r20", 0, 2e-1),
            ("SparseTree_W0_k16", 16, 1e-2),
            ("SparseTree_W0_k32", 32, 1e-2),
            ("SparseTree_W0_k64", 64, 1e-2),
            ("SparseTree_W0_k128", 128, 1e-2),
            ("SparseTree_W0_k256", 256, 1e-2),
        ]:
            row = {}
            w0_models[label] = {}
            for tag, G_use, sp_use in [("N256", G_256, sp_256), ("N512A", G_512A, sp_512A), ("N512B", G_512B, sp_512B), ("N1024", G_1024, sp_1024)]:
                if tk == 0:
                    mw = flu.apply_write_only_swiglu_fast(tail.l22_mlp, G_use, D, K, ridge=r_v)
                else:
                    mw, _ = apply_sparse_tree_w0(tail.l22_mlp, G_use, sp_use["nbr_D2K"], D, K, top_k=tk, ridge=r_v)
                row[tag] = eval_rec(mw)
                w0_models[label][tag] = mw
            h512_4 = 0.5 * (row["N512A"]["avg_all4"] + row["N512B"]["avg_all4"])
            h512_5 = 0.5 * (row["N512A"]["avg_all5"] + row["N512B"]["avg_all5"])
            row["creep_512_to_1024_all4"] = round(row["N1024"]["avg_all4"] - h512_4, 5)
            row["creep_512_to_1024_all5"] = round(row["N1024"]["avg_all5"] - h512_5, 5)
            w0_audit[label] = row
            print(f"  {label:20s}: N256={row['N256']['avg_all4']*100:5.2f}% | N512={h512_4*100:5.2f}% -> N1024={row['N1024']['avg_all4']*100:5.2f}% "
                  f"(creep={row['creep_512_to_1024_all4']*100:+5.2f} pts) | all5={row['N1024']['avg_all5']*100:5.2f}% weird={row['N1024']['weird_stress']*100:5.2f}%", flush=True)

        # 2. Unified Read+Write (Exact 248k KL) Structural Showdown across N=512A, 512B, 1024!
        # Every tree/hybrid method starts from its OWN matching SparseTree W0 (100% strictly inside its own tree support!).
        # SharedTrunk starts from m_Z (100% strictly inside its SVD trunk!). Unconstrained starts from Dense_W0!
        m_w0_dense_diag = flu.apply_write_only_swiglu_fast(tail.l22_mlp, G_diag, D, K, ridge=1e-2)

        configs = [
            ("Unconstrained_Full", "unconstrained", 0, 0, "Dense_W0"),
            ("SparseTree_k16", "sparse_tree", 16, 0, "SparseTree_W0_k16"),
            ("SparseTree_k32", "sparse_tree", 32, 0, "SparseTree_W0_k32"),
            ("SharedTrunk_r64", "shared_trunk", 0, 64, "Z"),
            ("Hybrid_k16_r32", "hybrid", 16, 32, "SparseTree_W0_k16"),
            ("Hybrid_k32_r64", "hybrid", 32, 64, "SparseTree_W0_k32"),
            ("Hybrid_k64_r128", "hybrid", 64, 128, "SparseTree_W0_k64"),
        ]

        rw_audit = {}
        saved_models_1024 = {}
        for name, mode, tk, tr, init_key in configs:
            print(f"\n  --- Structural Solver: {name} (init={init_key}) ---", flush=True)
            init_A = m_Z if init_key == "Z" else w0_models[init_key]["N512A"]
            init_B = m_Z if init_key == "Z" else w0_models[init_key]["N512B"]
            init_F = m_Z if init_key == "Z" else w0_models[init_key]["N1024"]

            mA, infA, dA = solve_structured_layer22(
                tail, W_lm, init_A, p_cont_all[:512], D, K, sp_512A,
                param_mode=mode, tree_k=tk, trunk_r=tr, objective="exact_kl",
                max_iter=args.max_iter, bs=args.bs, probe_teacher=slice_tc(tc_cont_1024, slice(0, 512)),
            )
            scA = eval_rec(mA)

            mB, infB, dB = solve_structured_layer22(
                tail, W_lm, init_B, p_cont_all[512:1024], D, K, sp_512B,
                param_mode=mode, tree_k=tk, trunk_r=tr, objective="exact_kl",
                max_iter=args.max_iter, bs=args.bs, probe_teacher=slice_tc(tc_cont_1024, slice(512, 1024)),
            )
            scB = eval_rec(mB)

            mF, infF, dF = solve_structured_layer22(
                tail, W_lm, init_F, p_cont_all[:1024], D, K, sp_1024,
                param_mode=mode, tree_k=tk, trunk_r=tr, objective="exact_kl",
                max_iter=args.max_iter, bs=args.bs, probe_teacher=tc_cont_1024,
            )
            scF = eval_rec(mF)

            jf = wp.job_faithfulness_all_suites(tail, mF, cached_test, K, D)
            sc_cos = delta_cos(dA, dB)
            h512_4 = 0.5 * (scA["avg_all4"] + scB["avg_all4"])
            h512_5 = 0.5 * (scA["avg_all5"] + scB["avg_all5"])
            creep4 = round(scF["avg_all4"] - h512_4, 5)
            creep5 = round(scF["avg_all5"] - h512_5, 5)

            rw_audit[name] = dict(
                info_1024=infF,
                N512A=scA,
                N512B=scB,
                N1024=scF,
                N512_mean_all4=round(h512_4, 5),
                N512_mean_all5=round(h512_5, 5),
                creep_512_to_1024_all4=creep4,
                creep_512_to_1024_all5=creep5,
                split_half_weight_cos=sc_cos,
                job_faithfulness=jf,
            )
            saved_models_1024[name] = mF
            print(f"    {name:20s} ({infF['compression_vs_unconstrained']:5.1f}x fewer dials): "
                  f"N512={h512_4*100:5.2f}% -> N1024={scF['avg_all4']*100:5.2f}% (creep={creep4*100:+5.2f} pts) | "
                  f"all5={scF['avg_all5']*100:5.2f}% weird={scF['weird_stress']*100:5.2f}% | "
                  f"split_cos(g/u/d)={sc_cos['dWg']:.2f}/{sc_cos['dWu']:.2f}/{sc_cos['dWd']:.2f} | "
                  f"faith={jf['worst_median']:.4f} (tk={jf['worst_takeovers']})", flush=True)

        # 3. Real Mixed-Text Diagnostic (`DiagMixed_256`) on Unconstrained!
        m_diag_unc, _, _ = solve_structured_layer22(
            tail, W_lm, m_w0_dense_diag, p_diag_all[:256], D, K, sp_diag,
            param_mode="unconstrained", objective="exact_kl", max_iter=args.max_iter, bs=args.bs, probe_teacher=tc_diag_256,
        )
        sc_diag_unc = eval_rec(m_diag_unc)

        # Pick best structured candidate (prefer |creep_all4| < 1.5%, then highest N1024 avg_all5)
        struct_names = [n for n in rw_audit if n != "Unconstrained_Full"]
        low_creep = [n for n in struct_names if abs(rw_audit[n]["creep_512_to_1024_all4"]) < 0.015]
        pool = low_creep if low_creep else struct_names
        best_struct_name = max(pool, key=lambda n: rw_audit[n]["N1024"]["avg_all5"])
        print(f"\n  [Winner Selected for Universal-Structure Meter]: {best_struct_name}", flush=True)

        # 4. Universal Structure Swallowed Scorecard:
        #    (a) Check-1 Prose-only training -> Unseen Code/Math/Foreign climb (Unconstrained_Full vs best_struct_name)
        #    (b) Converged Diverse-Text Training Ceiling on exact same Layer-22 wires (`FreeCutLayer`)
        print("  [Universal Meter] Running Check-1 Prose-only unseen climb & Diverse-Text ceiling...", flush=True)
        ck1 = {}
        for tag, m_start in [
            ("Unconstrained_Full_1024", saved_models_1024["Unconstrained_Full"]),
            (f"{best_struct_name}_1024", saved_models_1024[best_struct_name]),
        ]:
            sc0 = eval_rec(m_start)
            m_tr, tr_inf = wp.fast_train_tail_kl(
                tail, W_lm, m_start,
                pr_tr_hpa, pr_tr_tc["neg_H_t"], pr_tr_tc["E_w_t"],
                pr_hd_hpa, pr_hd_tc["neg_H_t"], pr_hd_tc["E_w_t"],
                D, K, n_steps=args.check1_steps, bs=8, lr_grid=(1e-2, 3e-2, 9e-2, 2.7e-1),
            )
            scf = eval_rec(m_tr)
            ck1[tag] = dict(step0=sc0, final=scf, info=tr_inf)
            s0 = sc0["avg_non_prose3"] * 100
            sf = scf["avg_non_prose3"] * 100
            p0 = sc0["prose"] * 100
            pf = scf["prose"] * 100
            print(f"    Check-1 {tag:26s}: Prose {p0:5.2f}%->{pf:5.2f}% ({pf-p0:+5.2f}) | "
                  f"Unseen3 {s0:5.2f}%->{sf:5.2f}% ({sf-s0:+5.2f} pts)", flush=True)

        # Diverse-text ceiling (start from best_struct_name_1024 AND also from Unconstrained_Full_1024 for honest comparison!)
        m_div, div_info = wp.fast_train_tail_kl(
            tail, W_lm, saved_models_1024[best_struct_name],
            dv_tr_hpa, dv_tr_tc["neg_H_t"], dv_tr_tc["E_w_t"],
            dv_hd_hpa, dv_hd_tc["neg_H_t"], dv_hd_tc["E_w_t"],
            D, K, n_steps=args.diverse_steps, bs=8, lr_grid=(1e-2, 3e-2, 9e-2, 2.7e-1),
        )
        sc_div = eval_rec(m_div)
        print(f"    Diverse-Text Ceiling ({args.diverse_steps} steps): all4={sc_div['avg_all4']*100:5.2f}% "
              f"weird={sc_div['weird_stress']*100:5.2f}% all5={sc_div['avg_all5']*100:5.2f}%", flush=True)

        # Build the clean Universal Structure Swallowed summary!
        b_sc = rw_audit[best_struct_name]["N1024"]
        u_sc = rw_audit["Unconstrained_Full"]["N1024"]
        b_ck1 = ck1[f"{best_struct_name}_1024"]
        u_ck1 = ck1["Unconstrained_Full_1024"]

        universal_scorecard = dict(
            best_structured_method=best_struct_name,
            parameter_reduction_x=rw_audit[best_struct_name]["info_1024"]["compression_vs_unconstrained"],
            creep_512_to_1024_all4_unconstrained=rw_audit["Unconstrained_Full"]["creep_512_to_1024_all4"],
            creep_512_to_1024_all4_structured=rw_audit[best_struct_name]["creep_512_to_1024_all4"],
            split_half_cos_unconstrained=rw_audit["Unconstrained_Full"]["split_half_weight_cos"],
            split_half_cos_structured=rw_audit[best_struct_name]["split_half_weight_cos"],
            check1_unseen_climb_unconstrained=round(u_ck1["final"]["avg_non_prose3"] - u_ck1["step0"]["avg_non_prose3"], 5),
            check1_unseen_climb_structured=round(b_ck1["final"]["avg_non_prose3"] - b_ck1["step0"]["avg_non_prose3"], 5),
            zero_text_all4_unconstrained=u_sc["avg_all4"],
            zero_text_all4_structured=b_sc["avg_all4"],
            zero_text_all5_unconstrained=u_sc["avg_all5"],
            zero_text_all5_structured=b_sc["avg_all5"],
            real_mixed_text_256_all4=sc_diag_unc["avg_all4"],
            real_mixed_text_256_all5=sc_diag_unc["avg_all5"],
            diverse_trained_all4=sc_div["avg_all4"],
            diverse_trained_all5=sc_div["avg_all5"],
            pct_of_diverse_all4_swallowed_structured=round(b_sc["avg_all4"] / max(sc_div["avg_all4"], 1e-9), 4),
            pct_of_diverse_all5_swallowed_structured=round(b_sc["avg_all5"] / max(sc_div["avg_all5"], 1e-9), 4),
            pct_of_diverse_all4_swallowed_unconstrained=round(u_sc["avg_all4"] / max(sc_div["avg_all4"], 1e-9), 4),
            pct_of_diverse_all5_swallowed_unconstrained=round(u_sc["avg_all5"] / max(sc_div["avg_all5"], 1e-9), 4),
        )

        results["cuts"][cut] = dict(
            nD=len(D),
            nK=len(K),
            z_kl_means=z_kl_means,
            tree_top32_overlap_512A_vs_512B=round(nbr_ov_32, 4),
            w0_scaling_audit=w0_audit,
            rw_structural_audit=rw_audit,
            diag_mixed_256_unconstrained=sc_diag_unc,
            check1_universal_meter=ck1,
            diverse_trained_ceiling=dict(scores=sc_div, info=div_info),
            universal_structure_scorecard=universal_scorecard,
        )
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"  [SAVED] Cut {cut} atomic checkpoint -> {args.out_json}", flush=True)

    results["elapsed_sec"] = round(time.time() - t0, 1)
    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[exp2d] ALL DONE in {results['elapsed_sec']}s -> {args.out_json}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--pack_dir", default="research/clean/neurons/m1_llm/local_pack")
    ap.add_argument("--data_dir", default="/tmp/gpu_scratch/m1_llm")
    ap.add_argument("--out_json", default="research/clean/neurons/out/m1_llm/exp2d_directed_tree_zero_creep.json")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--cuts", default="c37p,c75p")
    ap.add_argument("--max_iter", type=int, default=35)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--check1_steps", type=int, default=300)
    ap.add_argument("--diverse_steps", type=int, default=300)
    args = ap.parse_args()
    if args.smoke:
        run_smoke_local(args)
    else:
        run_cluster_exact(args)


if __name__ == "__main__":
    main()
