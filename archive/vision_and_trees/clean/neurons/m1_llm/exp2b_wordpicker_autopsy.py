"""Phase 1 Surgical Autopsy: Frozen Word-Picker Geometry, Per-Moment Live Slack,
Anti-Tilt Diversity Balancing & Two-Door Multiplying-Neuron Structure on Qwen3.5-2B (Layer 22).

Runs purely on standalone `l22_tail_only.pt` (~173 MB) + `l22_lm_head.pt` (~971 MB) in locked `bfloat16`
(ZERO `transformers` model load, <1s startup, works on both remote GPU Better-Than-Mac CUDA and Apple M5 MPS!).

Separates every physical piece cleanly on `c37p` (37.5% cut) and `c75p` (75% cut) across ALL 5 suites:
  0. Spectral anatomy of frozen 248,320-word picker `W_lm` (centered `M_static = (1/V) W_tilde^T W_tilde`)
     + exports `lm_head_static_metric.pt` (~16 MB) into `l22_local_pack/` for instant Apple M5 iteration!
  1. Write-Only (`0.00%` kept drift) showdown on BOTH `Diag_MixedText_256` & `Det_SelfRollout_512`:
       - `W0_FlatL22` (Cholesky on Layer-22 output)
       - `W0_FlatL23` (L-BFGS on flat Layer-23 output MSE)
       - `W0_StaticWP` (Piece #1 ONLY: prompt-free `16 MB` frozen `L_static` metric!)
       - `W0_ExactKL`  (Piece #1 + #2: exact 248,320-word teacher KL via exact algebraic cache!)
  2. Unified Read+Write (Layer-22 `K` ONLY, exact `D == 0.0`) showdown:
       - `RW_FlatL23_it35` (previous baseline)
       - `RW_StaticWP_it50` (Piece #1 ONLY, zero per-token dependence)
       - `RW_ExactKL_it35` & `RW_ExactKL_it70` (Piece #1 + #2, convergence & finite-probe overfit check)
       - `RW_ExactKL_Muon200` (SpectralMuon optimizer check on exact same probes!)
       - `RW_DivBalKL_it50` (Piece #3 Anti-Tilt Guard: pure-network Layer-22 diversity-balanced token weights!)
  3. Two-Door Component-Graft Autopsy (`gate_proj` vs `up_proj` vs `down_proj`) against converged
     diverse-text `FreeCutLayer` on exact same Layer-22 wires — reveals if ANY universal structure remains!
  4. Smoking-Gun Check-1 Unseen-Domain Climb (`Prose-only` training -> unseen `Code / Math / Foreign`)
     comparing `RW_FlatL23` vs `RW_StaticWP` vs `RW_ExactKL` on both `Diag_MixedText` and `Det_SelfRollout`!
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

torch.set_grad_enabled(True)

SUITES = flu.SUITES


def set_exact_det():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


# =============================================================================
# 1. Pure Frozen Word-Picker Static Metric (Piece #1: 100% Prompt-Free!)
# =============================================================================
@torch.no_grad()
def compute_static_wordpicker_metric(W_lm: torch.Tensor, mlp22: nn.Module, D_ref: Sequence[int]):
    """Compute exact centered static covariance of frozen 248,320-word picker `M_static = (1/V) W_tilde^T W_tilde`.

    Zeroes out the softmax all-words-equal shift direction (`W_lm.mean(0)`) with ZERO text or prompt dependence.
    Returns `(L_static_f32, stats_dict, save_blob)`.
    """
    dev = W_lm.device
    V, d = W_lm.shape
    # Chunked float64 accumulation on GPU/CPU for exact precision without 2GB fp32 copy
    w_sum = torch.zeros(d, dtype=torch.float64, device=dev)
    G_raw = torch.zeros((d, d), dtype=torch.float64, device=dev)
    chunk = 16384
    for i in range(0, V, chunk):
        wc = W_lm[i:i + chunk].float()
        w_sum.add_(wc.sum(dim=0).double())
        G_raw.add_((wc.T @ wc).double())
    w_mean = w_sum / float(V)
    M_static = G_raw / float(V) - torch.outer(w_mean, w_mean)
    M_static = 0.5 * (M_static + M_static.T)

    # Eigendecompose in float64 on CPU (0.04s, exact on both CUDA & MPS)
    ev, Q = torch.linalg.eigh(M_static.cpu())
    ev_pos = ev.clamp_min(0.0)
    # Normalize so mean eigenvalue == 1.0 (matches unit MSE scale cleanly!)
    mean_ev = float(ev_pos.mean().item())
    ev_norm = ev_pos / max(mean_ev, 1e-12)
    L_static = (ev_norm.sqrt().unsqueeze(1) * Q.T).float().to(dev)  # (d, d): ||L_static @ dh||^2 == dh^T M_norm dh

    # Spectral diagnostics
    p_ev = (ev_pos / ev_pos.sum().clamp_min(1e-12)).clamp_min(1e-18)
    eff_rank = float(torch.exp(-(p_ev * p_ev.log()).sum()).item())
    ev_desc = torch.flip(ev_norm, dims=[0])

    # Check how much of deleted neurons' down_proj energy sits in top-half vs bottom-half word-picker lanes
    Wd_D = mlp22.down_proj.weight[:, torch.as_tensor(D_ref, dtype=torch.long, device=mlp22.down_proj.weight.device)].float().cpu().double()
    proj = Q.T @ Wd_D  # ascending eigenvalue order
    e_bot = float(proj[:d // 2].pow(2).sum().item())
    e_top = float(proj[d // 2:].pow(2).sum().item())
    e_tot = max(e_bot + e_top, 1e-12)

    stats = dict(
        vocab_size=int(V),
        hidden_size=int(d),
        eff_rank=round(eff_rank, 1),
        ev_max=round(float(ev_desc[0].item()), 3),
        ev_top10_mean=round(float(ev_desc[:10].mean().item()), 3),
        ev_med=round(float(ev_desc[d // 2].item()), 4),
        ev_bot100_mean=round(float(ev_desc[-100:].mean().item()), 5),
        ev_min=round(float(ev_desc[-1].item()), 6),
        ratio_top10_to_bot100=round(float(ev_desc[:10].mean().item() / max(ev_desc[-100:].mean().item(), 1e-12)), 2),
        w_mean_norm=round(float(w_mean.norm().item()), 4),
        Wd_D_energy_top_half_frac=round(e_top / e_tot, 4),
        Wd_D_energy_bot_half_frac=round(e_bot / e_tot, 4),
    )
    save_blob = dict(
        L_static=L_static.cpu().to(torch.float32),
        eigvals_norm=ev_norm.float().cpu(),
        w_mean=w_mean.float().cpu(),
        stats=stats,
    )
    return L_static, stats, save_blob


# =============================================================================
# 2. Precompute Exact Locked-bf16 Teacher KL Cache & Sequence Diversity Weights
# =============================================================================
@torch.no_grad()
def precompute_teacher_kl_for_hpa(
    tail: flu.Qwen35Layer22Tail,
    W_lm: torch.Tensor,
    h_pa_cpu: torch.Tensor,
    input_ids_cpu: Optional[torch.Tensor] = None,
    bs_blk: int = 16,
    tok_chunk: int = 512,
    include_last_tok: bool = False,
) -> Dict[str, object]:
    """Compute exact fp32 teacher `(neg_H_t, E_w_t)` in locked tail dtype (`bf16`) from `h_post_attn`."""
    N, T, d = h_pa_cpu.shape
    T_use = T if include_last_tok else (T - 1)
    dev = tail.norm.weight.device
    mdtype = tail.norm.weight.dtype

    hf_list = []
    for i in range(0, N, bs_blk):
        hb = h_pa_cpu[i:i + bs_blk].to(device=dev, dtype=mdtype)
        hf = tail.forward_from_post_attn(hb)
        if not include_last_tok:
            hf = hf[:, :-1, :]
        hf_list.append(hf.cpu())
    hf_all = torch.cat(hf_list, dim=0)  # (N, T_use, d)
    hf_flat = hf_all.reshape(N * T_use, d)

    neg_H_flat = torch.empty(N * T_use, dtype=torch.float32)
    ew_flat = torch.empty((N * T_use, d), dtype=torch.float32)
    top1_flat = torch.empty(N * T_use, dtype=torch.int32)
    nll_t_sum = 0.0
    tgt_flat = input_ids_cpu[:, 1:].reshape(N * T_use) if (input_ids_cpu is not None and not include_last_tok) else None

    for i in range(0, N * T_use, tok_chunk):
        j = min(N * T_use, i + tok_chunk)
        hc = hf_flat[i:j].to(device=dev, dtype=mdtype)
        zt = F.linear(hc, W_lm).float()
        lse = torch.logsumexp(zt, dim=-1, keepdim=True)
        lpt = zt - lse
        pt = lpt.exp()
        # Exact float32 probability-weighted word vector (never cast pt to bf16 — loses 7-bit mantissa precision!)
        V_tot = W_lm.shape[0]
        ew = torch.zeros((j - i, d), device=dev, dtype=torch.float32)
        for v0 in range(0, V_tot, 32768):
            v1 = min(V_tot, v0 + 32768)
            ew += pt[:, v0:v1] @ W_lm[v0:v1].float()
        # Exact Bregman constant (<h_t, E_w> - logsumexp(z_t)): cancels bf16 GEMM offset to 0.000000 at identity!
        neg_H_flat[i:j] = ((hc.float() * ew).sum(dim=-1) - lse.squeeze(-1)).cpu()
        ew_flat[i:j] = ew.cpu()
        top1_flat[i:j] = zt.argmax(dim=-1).to(torch.int32).cpu()
        if tgt_flat is not None:
            tg = tgt_flat[i:j].to(dev)
            nll_t_sum += float((-lpt.gather(-1, tg.unsqueeze(-1)).squeeze(-1)).sum().item())
        del zt, lpt, pt

    return dict(
        h_fin=hf_all,
        neg_H_t=neg_H_flat.view(N, T_use),
        E_w_t=ew_flat.view(N, T_use, d),
        top1_t=top1_flat.view(N, T_use),
        nll_t_sum=nll_t_sum,
        tok_cnt=int(N * T_use),
        cache_dtype=str(mdtype),
    )


@torch.no_grad()
def compute_diversity_seq_weights(tail: flu.Qwen35Layer22Tail, h_pa_cpu: torch.Tensor, power: float = 4.0, alpha: float = 0.5, bs: int = 32) -> Tuple[torch.Tensor, dict]:
    """Pure-network, zero-text anti-tilt sequence weights from Layer-22 teacher activation density.

    Sequences whose Layer-22 firing pattern repeats across many probes (e.g., boilerplate loops) get
    downweighted; distinct rare circuits get upweighted. Mean weight == 1.0, strictly deterministic!
    """
    dev = tail.norm.weight.device
    mdtype = tail.norm.weight.dtype
    N = len(h_pa_cpu)
    feats = []
    for i in range(0, N, bs):
        hb = h_pa_cpu[i:i + bs].to(device=dev, dtype=mdtype)
        u = tail.l22_post_attn_ln(hb)
        a = (F.silu(tail.l22_mlp.gate_proj(u)) * tail.l22_mlp.up_proj(u)).float()
        # RMS firing profile per sequence across 6,144 neurons
        f_seq = a.pow(2).mean(dim=1).sqrt()  # (B, M)
        feats.append(F.normalize(f_seq, dim=-1).cpu())
    F_mat = torch.cat(feats, dim=0)  # (N, M)
    sim = (F_mat @ F_mat.T).clamp_min(0.0)
    density = sim.pow(power).sum(dim=1).clamp_min(1.0)
    w = density.pow(-alpha)
    w = w / w.mean().clamp_min(1e-12)
    stats = dict(
        w_min=round(float(w.min().item()), 4),
        w_med=round(float(w.median().item()), 4),
        w_max=round(float(w.max().item()), 4),
        eff_n=round(float((w.sum().pow(2) / w.pow(2).sum()).item()), 1),
        n_total=int(N),
    )
    return w.float(), stats


# =============================================================================
# 3. Unified Solver Lab: Flat L23 MSE vs Static Word-Picker vs Exact 248k KL
# =============================================================================
def solve_layer22_autopsy(
    tail: flu.Qwen35Layer22Tail,
    W_lm: torch.Tensor,
    mlp_init: nn.Module,
    h_pa_cpu: torch.Tensor,
    D: Sequence[int],
    K: Sequence[int],
    objective: str = "exact_kl",  # "flat_l23" | "static_wp" | "exact_kl" | "div_bal_kl"
    edit_scope: str = "cut_layer",  # "write_only" | "cut_layer"
    optimizer: str = "lbfgs",       # "lbfgs" | "muon"
    max_iter: int = 50,
    bs: int = 16,
    L_static: Optional[torch.Tensor] = None,
    probe_teacher: Optional[dict] = None,
    seq_weights: Optional[torch.Tensor] = None,
    muon_lr: float = 2e-2,
    muon_steps: int = 200,
) -> Tuple[nn.Module, dict]:
    """Direct zero-global-dial solver testing every Layer-22 Stage-1 objective cleanly on identical probes."""
    torch.set_grad_enabled(True)
    ts = time.perf_counter()
    dev = tail.norm.weight.device
    mdtype = tail.norm.weight.dtype
    N, T, d = h_pa_cpu.shape
    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)

    # Precompute u22 and targets ONCE
    with torch.no_grad():
        u22_list = []
        for i in range(0, N, 32):
            hb = h_pa_cpu[i:i + 32].to(device=dev, dtype=mdtype)
            u22_list.append(tail.l22_post_attn_ln(hb).cpu())
        u22_cpu = torch.cat(u22_list, dim=0)

        if probe_teacher is None:
            probe_teacher = precompute_teacher_kl_for_hpa(tail, W_lm, h_pa_cpu, include_last_tok=True)
        h_fin_t_cpu = probe_teacher["h_fin"]  # (N, T, d)
        neg_H_cpu = probe_teacher["neg_H_t"]
        E_w_cpu = probe_teacher["E_w_t"]

        if seq_weights is None:
            sw_cpu = torch.ones(N, dtype=torch.float32)
        else:
            sw_cpu = seq_weights.float().cpu()

    # Keep fp32 L23+norm copy for L-BFGS strong_wolfe smoothness (matches exp2_unified_solver!)
    use_f32_tail = (optimizer == "lbfgs")
    tail_f = copy.deepcopy(tail).to(device=dev, dtype=torch.float32 if use_f32_tail else mdtype).eval()
    for p in tail_f.parameters():
        p.requires_grad_(False)
    W_lm_use = W_lm  # keep in mdtype (bf16) for fast GEMM; logits cast to float32 inside loss

    Wg0 = mlp_init.gate_proj.weight[K_t].detach().float().clone()
    Wu0 = mlp_init.up_proj.weight[K_t].detach().float().clone()
    Wd0 = mlp_init.down_proj.weight[:, K_t].detach().float().clone()

    dWd = torch.zeros_like(Wd0, requires_grad=True)
    if edit_scope == "write_only":
        dWg = dWu = None
        opt_params = [dWd]
    else:
        dWg = torch.zeros_like(Wg0, requires_grad=True)
        dWu = torch.zeros_like(Wu0, requires_grad=True)
        opt_params = [dWg, dWu, dWd]

    def batch_loss(idx_slice):
        hb = h_pa_cpu[idx_slice].to(device=dev, dtype=torch.float32 if use_f32_tail else mdtype)
        ub = u22_cpu[idx_slice].to(device=dev, dtype=torch.float32 if use_f32_tail else mdtype)
        B = hb.shape[0]
        sw_b = sw_cpu[idx_slice].to(device=dev, dtype=torch.float32)  # (B,)

        if edit_scope == "write_only":
            Wg_c = Wg0 if use_f32_tail else Wg0.to(mdtype)
            Wu_c = Wu0 if use_f32_tail else Wu0.to(mdtype)
            Wd_c = (Wd0 + dWd) if use_f32_tail else (Wd0 + dWd).to(mdtype)
        else:
            Wg_c = (Wg0 + dWg) if use_f32_tail else (Wg0 + dWg).to(mdtype)
            Wu_c = (Wu0 + dWu) if use_f32_tail else (Wu0 + dWu).to(mdtype)
            Wd_c = (Wd0 + dWd) if use_f32_tail else (Wd0 + dWd).to(mdtype)

        aK = F.silu(F.linear(ub, Wg_c)) * F.linear(ub, Wu_c)
        h22 = hb + F.linear(aK, Wd_c)
        cos, sin = tail_f.get_rope(T, dev, h22.dtype)
        h23 = tail_f.l23(h22, cos, sin)
        ys = tail_f.norm(h23).float()  # (B, T, d)

        if objective == "flat_l23":
            yt = h_fin_t_cpu[idx_slice].to(device=dev, dtype=torch.float32)
            per_seq = (ys - yt).pow(2).mean(dim=(1, 2))
            return (per_seq * sw_b).sum()
        elif objective == "static_wp":
            assert L_static is not None
            yt = h_fin_t_cpu[idx_slice].to(device=dev, dtype=torch.float32)
            diff = ys - yt
            # ||L_static @ dh||^2 averaged over d, T
            proj = F.linear(diff, L_static)
            per_seq = proj.pow(2).mean(dim=(1, 2))
            return (per_seq * sw_b).sum()
        elif objective in ("exact_kl", "div_bal_kl"):
            nh_b = neg_H_cpu[idx_slice].to(device=dev, dtype=torch.float32)
            ew_b = E_w_cpu[idx_slice].to(device=dev, dtype=torch.float32)
            # Chunked lm_head forward+backward over tokens to keep VRAM well under 8 GB!
            kl_sum = torch.zeros((), device=dev, dtype=torch.float32)
            # Compute token-level exact KL cleanly; B*T <= 16*128 = 2048 -> chunk by 512 tokens
            ys_flat = ys.reshape(B * T, d)
            nh_flat = nh_b.reshape(B * T)
            ew_flat = ew_b.reshape(B * T, d)
            sw_tok = sw_b.unsqueeze(1).expand(B, T).reshape(B * T)
            tc = 512 if dev.type == "cuda" else 256
            for t0 in range(0, B * T, tc):
                t1 = min(B * T, t0 + tc)
                hc = ys_flat[t0:t1]
                # Straight-through cast to bf16 for fast GEMM while preserving exact float32 gradient flow
                zs = F.linear(hc.to(W_lm_use.dtype), W_lm_use).float()
                kl_c = nh_flat[t0:t1] + torch.logsumexp(zs, dim=-1) - (hc * ew_flat[t0:t1]).sum(dim=-1)
                kl_sum = kl_sum + (kl_c * sw_tok[t0:t1]).sum() / float(T)
                del zs, kl_c
            return kl_sum
        else:
            raise ValueError(f"Unknown objective: {objective}")

    final_loss = 0.0
    if optimizer == "lbfgs":
        opt = torch.optim.LBFGS(
            opt_params, lr=1.0, max_iter=max_iter, history_size=10, line_search_fn="strong_wolfe",
        )
        mb_lbfgs = min(bs, 8) if objective in ("exact_kl", "div_bal_kl") else bs
        # Deterministic micro-batch slices
        def closure():
            opt.zero_grad()
            tot = 0.0
            for i in range(0, N, mb_lbfgs):
                sl = slice(i, min(N, i + mb_lbfgs))
                lb = batch_loss(sl) / float(N)
                lb.backward()
                tot += float(lb.detach().item())
            for p in opt_params:
                if p.grad is not None:
                    p.grad = p.grad.contiguous()
            return torch.tensor(tot, device=dev)

        loss_t = opt.step(closure)
        final_loss = float(loss_t.item()) if loss_t is not None else 0.0
        del opt
    elif optimizer == "muon":
        # Deterministic Muon spectral steps over fixed cyclic mini-batches (zero random seeds!)
        def ns5(G):
            X = G.bfloat16() if (G.is_cuda and torch.cuda.is_bf16_supported()) else G.float()
            tr = X.shape[0] > X.shape[1]
            if tr:
                X = X.T
            X = X / (X.norm() + 1e-7)
            for _ in range(5):
                A = X @ X.T
                X = 3.4445 * X + (-4.7750 * A + 2.0315 * (A @ A)) @ X
            if tr:
                X = X.T
            sc = math.sqrt(max(G.shape) / min(G.shape)) / math.sqrt(max(G.shape))
            return X.float() * sc

        buf = [torch.zeros_like(p) for p in opt_params]
        warmup = max(1, int(0.08 * muon_steps))
        eff_bs = min(8, N)
        for step in range(1, muon_steps + 1):
            for p in opt_params:
                p.grad = None
            st_i = ((step - 1) * eff_bs) % N
            idx = [(st_i + k) % N for k in range(eff_bs)]
            lb = batch_loss(idx) / float(eff_bs)
            lb.backward()
            final_loss = float(lb.detach().item())
            if step <= warmup:
                lrs = float(step) / float(warmup)
            else:
                prog = float(step - warmup) / float(max(muon_steps - warmup, 1))
                lrs = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
            with torch.no_grad():
                for b_m, p in zip(buf, opt_params):
                    g = p.grad.float()
                    b_m.mul_(0.9).add_(g)
                    upd = ns5(g + 0.9 * b_m)
                    p.data.add_(upd, alpha=-muon_lr * lrs)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer}")

    del tail_f
    m_out = flu.clone_mlp(mlp_init)
    with torch.no_grad():
        if edit_scope == "cut_layer":
            m_out.gate_proj.weight[K_t] = (Wg0 + dWg).to(mdtype)
            m_out.up_proj.weight[K_t] = (Wu0 + dWu).to(mdtype)
        m_out.down_proj.weight[:, K_t] = (Wd0 + dWd).to(mdtype)
        flu.apply_deleted_mask_(m_out, D)
        assert flu.verify_deleted_zero(m_out, D) == 0.0

        rel_g = float((m_out.gate_proj.weight[K_t].float() - tail.l22_mlp.gate_proj.weight[K_t].float()).norm() / tail.l22_mlp.gate_proj.weight[K_t].float().norm().clamp_min(1e-12))
        rel_u = float((m_out.up_proj.weight[K_t].float() - tail.l22_mlp.up_proj.weight[K_t].float()).norm() / tail.l22_mlp.up_proj.weight[K_t].float().norm().clamp_min(1e-12))
        rel_d = float((m_out.down_proj.weight[:, K_t].float() - tail.l22_mlp.down_proj.weight[:, K_t].float()).norm() / tail.l22_mlp.down_proj.weight[:, K_t].float().norm().clamp_min(1e-12))

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    info = dict(
        objective=objective, edit_scope=edit_scope, optimizer=optimizer,
        n_seqs=int(N), final_loss=round(final_loss, 6),
        rel_dWg=round(rel_g, 4), rel_dWu=round(rel_u, 4), rel_dWd=round(rel_d, 4),
        sec=round(time.perf_counter() - ts, 2),
    )
    return m_out, info


# =============================================================================
# 4. All-Suite Job Faithfulness + Two-Door Movement & Dead-Space Autopsy
# =============================================================================
@torch.no_grad()
def job_faithfulness_all_suites(tail: flu.Qwen35Layer22Tail, mlp_cand: nn.Module, cached_eval: dict, K: Sequence[int], D: Sequence[int]) -> dict:
    """Measure kept-neuron job faithfulness across ALL 5 suites (reports per-suite + worst-case!)."""
    dev = tail.norm.weight.device
    mdtype = tail.norm.weight.dtype
    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)
    D_t = torch.as_tensor(D, dtype=torch.long, device=dev)
    out = {}
    worst_med, worst_tk = 1.0, 0
    for sn in SUITES:
        h_pa = cached_eval[sn][0][:32].to(device=dev, dtype=mdtype)
        u = tail.l22_post_attn_ln(h_pa).reshape(-1, h_pa.shape[-1])
        a_orig = (F.silu(tail.l22_mlp.gate_proj(u)) * tail.l22_mlp.up_proj(u)).float()
        a_cand = (F.silu(mlp_cand.gate_proj(u)) * mlp_cand.up_proj(u)).float()
        ak0 = a_orig[:, K_t]
        ak1 = a_cand[:, K_t]
        ad0 = a_orig[:, D_t]
        num = (ak0 * ak1).sum(dim=0)
        den = (ak0.norm(dim=0) * ak1.norm(dim=0)).clamp_min(1e-12)
        self_c = (num / den).cpu().numpy()
        # Dead-space takeover: how much candidate energy moves into deleted sibling span (max cos with D > self + 0.1)
        ak1_n = F.normalize(ak1, dim=0)
        ad0_n = F.normalize(ad0, dim=0)
        max_d = (ak1_n.T @ ad0_n).abs().max(dim=1).values.cpu().numpy() if len(D) > 0 else np.zeros(len(K))
        n_tk = int(np.sum((max_d - self_c) > 0.10))
        med = float(np.median(self_c))
        p10 = float(np.percentile(self_c, 10))
        worst_med = min(worst_med, med)
        worst_tk = max(worst_tk, n_tk)
        out[sn] = dict(median=round(med, 4), p10=round(p10, 4), n_lt_09=int(np.sum(self_c < 0.90)), n_takeover=n_tk)
    out["worst_median"] = round(worst_med, 4)
    out["worst_takeovers"] = int(worst_tk)
    return out


@torch.no_grad()
def two_door_autopsy(tail: flu.Qwen35Layer22Tail, mlp_stage1: nn.Module, mlp_trained: nn.Module, D: Sequence[int], K: Sequence[int], h_pa_probe: torch.Tensor) -> dict:
    """Dissect what converged training changed vs Stage-1 across gate_proj, up_proj, and down_proj!"""
    dev = tail.norm.weight.device
    mdtype = tail.norm.weight.dtype
    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)
    D_t = torch.as_tensor(D, dtype=torch.long, device=dev)

    res = {}
    # 1. Subspace projection of (trained - orig) & (stage1 - orig) onto deleted siblings' span!
    for name, attr, is_row in (("gate", "gate_proj", True), ("up", "up_proj", True), ("down", "down_proj", False)):
        W0 = getattr(tail.l22_mlp, attr).weight.float()
        W1 = getattr(mlp_stage1, attr).weight.float()
        Wt = getattr(mlp_trained, attr).weight.float()
        if is_row:
            d1 = W1[K_t] - W0[K_t]
            dt = Wt[K_t] - W0[K_t]
            WD = W0[D_t]  # (nD, d)
            # Orthonormal basis of deleted rows (rank <= min(nD, d))
            _, S_d, Vh_d = torch.linalg.svd(WD, full_matrices=False)
            r_eff = int((S_d > 1e-4 * S_d[0]).sum().item())
            V_d = Vh_d[:r_eff]  # (r, d)
            frac_d_tr = float((dt @ V_d.T).pow(2).sum() / dt.pow(2).sum().clamp_min(1e-12))
            frac_d_s1 = float((d1 @ V_d.T).pow(2).sum() / d1.pow(2).sum().clamp_min(1e-12))
        else:
            d1 = W1[:, K_t] - W0[:, K_t]
            dt = Wt[:, K_t] - W0[:, K_t]
            frac_d_tr = frac_d_s1 = -1.0
        cos_1t = float((d1 * dt).sum() / (d1.norm() * dt.norm()).clamp_min(1e-12))
        res[name] = dict(
            norm_s1=round(float(d1.norm().item()), 4),
            norm_tr=round(float(dt.norm().item()), 4),
            cos_s1_vs_tr=round(cos_1t, 4),
            frac_in_D_span_s1=round(frac_d_s1, 4),
            frac_in_D_span_tr=round(frac_d_tr, 4),
        )

    # 2. Gate opening vs closing (SiLU sign/activity on probe tokens)
    u = tail.l22_post_attn_ln(h_pa_probe[:32].to(device=dev, dtype=mdtype)).reshape(-1, tail.cfg["hidden_size"])
    g0 = F.silu(tail.l22_mlp.gate_proj(u))[:, K_t].float()
    g1 = F.silu(mlp_stage1.gate_proj(u))[:, K_t].float()
    gt = F.silu(mlp_trained.gate_proj(u))[:, K_t].float()
    dg1 = g1 - g0
    dgt = gt - g0
    res["gate_activation"] = dict(
        s1_pos_frac=round(float((dg1 > 0.02).float().mean().item()), 4),
        s1_neg_frac=round(float((dg1 < -0.02).float().mean().item()), 4),
        tr_pos_frac=round(float((dgt > 0.02).float().mean().item()), 4),
        tr_neg_frac=round(float((dgt < -0.02).float().mean().item()), 4),
    )
    return res


def make_graft_mlp(mlp_base: nn.Module, mlp_donor: nn.Module, D: Sequence[int], graft_parts: Sequence[str]) -> nn.Module:
    m = flu.clone_mlp(mlp_base)
    with torch.no_grad():
        for attr in graft_parts:
            getattr(m, attr).weight.copy_(getattr(mlp_donor, attr).weight)
        flu.apply_deleted_mask_(m, D)
        assert flu.verify_deleted_zero(m, D) == 0.0
    return m


# =============================================================================
# 5. Fast Exact-KL Muon Training (for Diverse-Text Reference & Check-1 Prose Probe)
# =============================================================================
def fast_train_tail_kl(
    tail: flu.Qwen35Layer22Tail,
    W_lm: torch.Tensor,
    mlp_init: nn.Module,
    tr_hpa: torch.Tensor,
    tr_neg_H: torch.Tensor,
    tr_Ew: torch.Tensor,
    hd_hpa: torch.Tensor,
    hd_neg_H: torch.Tensor,
    hd_Ew: torch.Tensor,
    D: Sequence[int],
    K: Sequence[int],
    n_steps: int = 200,
    bs: int = 8,
    lr_grid=(1e-2, 3e-2, 9e-2),
    seed: int = 1234,
) -> Tuple[nn.Module, dict]:
    """Fast exact-248k-KL Muon training on Layer-22 `K` with interior-extended held LR screen."""
    torch.set_grad_enabled(True)
    dev = tail.norm.weight.device
    mdtype = tail.norm.weight.dtype
    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)
    N_tr, T, d = tr_hpa.shape
    Tm1 = T - 1

    def ns5(G):
        X = G.bfloat16() if (G.is_cuda and torch.cuda.is_bf16_supported()) else G.float()
        tr = X.shape[0] > X.shape[1]
        if tr:
            X = X.T
        X = X / (X.norm() + 1e-7)
        for _ in range(5):
            A = X @ X.T
            X = 3.4445 * X + (-4.7750 * A + 2.0315 * (A @ A)) @ X
        if tr:
            X = X.T
        return X.float() * (math.sqrt(max(G.shape) / min(G.shape)) / math.sqrt(max(G.shape)))

    def run_once(lr_v: float, steps_v: int, use_flat_lr: bool = False):
        Wg0 = mlp_init.gate_proj.weight[K_t].detach().float().clone()
        Wu0 = mlp_init.up_proj.weight[K_t].detach().float().clone()
        Wd0 = mlp_init.down_proj.weight[:, K_t].detach().float().clone()
        dWg = torch.zeros_like(Wg0, requires_grad=True)
        dWu = torch.zeros_like(Wu0, requires_grad=True)
        dWd = torch.zeros_like(Wd0, requires_grad=True)
        params = [dWg, dWu, dWd]
        buf = [torch.zeros_like(p) for p in params]
        rng = np.random.default_rng(seed)
        warmup = max(1, int(0.08 * steps_v))

        for step in range(1, steps_v + 1):
            idx = rng.integers(0, N_tr, size=bs)
            for p in params:
                p.grad = None
            hb = tr_hpa[idx].to(device=dev, dtype=mdtype)
            ub = tail.l22_post_attn_ln(hb)
            aK = F.silu(F.linear(ub, (Wg0 + dWg).to(mdtype))) * F.linear(ub, (Wu0 + dWu).to(mdtype))
            h22 = hb + F.linear(aK, (Wd0 + dWd).to(mdtype))
            cos, sin = tail.get_rope(T, dev, mdtype)
            hf_s = tail.norm(tail.l23(h22, cos, sin))[:, :-1, :]  # (bs, Tm1, d)
            nh_b = tr_neg_H[idx].to(dev)
            ew_b = tr_Ew[idx].to(dev)
            # Chunked exact 248k KL
            hf_f = hf_s.reshape(bs * Tm1, d)
            nh_f = nh_b.reshape(bs * Tm1)
            ew_f = ew_b.reshape(bs * Tm1, d)
            loss = torch.zeros((), device=dev, dtype=torch.float32)
            for t0 in range(0, bs * Tm1, 512):
                t1 = min(bs * Tm1, t0 + 512)
                hc = hf_f[t0:t1]
                zs = F.linear(hc, W_lm).float()
                loss = loss + (nh_f[t0:t1] + torch.logsumexp(zs, dim=-1) - (hc.float() * ew_f[t0:t1]).sum(dim=-1)).sum() / float(bs * Tm1)
            loss.backward()

            if step <= warmup:
                lrs = float(step) / float(warmup)
            elif use_flat_lr:
                lrs = 1.0
            else:
                prog = float(step - warmup) / float(max(steps_v - warmup, 1))
                lrs = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
            with torch.no_grad():
                for bm, p in zip(buf, params):
                    g = p.grad.float()
                    bm.mul_(0.9).add_(g)
                    p.data.add_(ns5(g + 0.9 * bm), alpha=-lr_v * lrs)

        # Eval held KL on raw weights
        m_c = flu.clone_mlp(mlp_init)
        with torch.no_grad():
            m_c.gate_proj.weight[K_t] = (Wg0 + dWg).to(mdtype)
            m_c.up_proj.weight[K_t] = (Wu0 + dWu).to(mdtype)
            m_c.down_proj.weight[:, K_t] = (Wd0 + dWd).to(mdtype)
            flu.apply_deleted_mask_(m_c, D)
            hd_tot = 0.0
            nhd = len(hd_hpa)
            for i in range(0, nhd, 16):
                hb = hd_hpa[i:i + 16].to(device=dev, dtype=mdtype)
                hf = tail.forward_from_post_attn(hb, mlp_cand=m_c)[:, :-1, :]
                B = hb.shape[0]
                zs = F.linear(hf.reshape(B * Tm1, d), W_lm).float()
                kl_b = (
                    hd_neg_H[i:i + 16].to(dev).reshape(B * Tm1)
                    + torch.logsumexp(zs, dim=-1)
                    - (hf.reshape(B * Tm1, d).float() * hd_Ew[i:i + 16].to(dev).reshape(B * Tm1, d)).sum(dim=-1)
                ).mean()
                hd_tot += float(kl_b.item()) * B
        return m_c, hd_tot / max(nhd, 1)

    tried = {}
    scr_steps = min(45, max(12, n_steps // 4))
    for lr_v in lr_grid:
        _, hk = run_once(lr_v, scr_steps, use_flat_lr=True)
        tried[lr_v] = hk
    # Interior bracket loop
    for _ in range(3):
        best_lr = min(tried, key=lambda x: tried[x])
        if best_lr == min(tried) and best_lr > 1e-4:
            _, hk = run_once(best_lr / 3.0, scr_steps, use_flat_lr=True)
            tried[best_lr / 3.0] = hk
        elif best_lr == max(tried) and best_lr < 0.8:
            _, hk = run_once(best_lr * 3.0, scr_steps, use_flat_lr=True)
            tried[best_lr * 3.0] = hk
        else:
            break
    best_lr = min(tried, key=lambda x: tried[x])
    m_fin, hd_fin = run_once(best_lr, n_steps, use_flat_lr=False)
    return m_fin, dict(best_lr=best_lr, held_kl=round(hd_fin, 6), lr_grid={str(round(k, 6)): round(v, 6) for k, v in sorted(tried.items())})


# =============================================================================
# 6. Main Autopsy Orchestrator
# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="/tmp/gpu_scratch/m1_llm")
    ap.add_argument("--cuts", default="c37p,c75p")
    ap.add_argument("--out", default="/tmp/gpu_scratch/m1_llm/exp2b_wordpicker_autopsy.json")
    ap.add_argument("--n_det", type=int, default=512)
    ap.add_argument("--n_diag", type=int, default=256)
    ap.add_argument("--n_train_steps", type=int, default=200)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    set_exact_det()
    dev = flu.pick_best_device("auto")
    dtype = torch.bfloat16 if (dev.type in ("cuda", "mps")) else torch.float32
    print(f"=== Phase 1 Word-Picker & Two-Door Autopsy | dev={dev} dtype={dtype} smoke={args.smoke} ===", flush=True)

    if args.smoke:
        # Local Mac fast smoke test using `local_pack` + tiny synthetic `W_lm`!
        pack_dir = "research/clean/neurons/m1_llm/local_pack"
        pack = flu.load_local_m5_pack(pack_dir, dev=dev, dtype=dtype)
        tail = pack["tail"]
        d = tail.cfg["hidden_size"]
        gen = torch.Generator(device="cpu").manual_seed(0)
        W_lm = (torch.randn((2048, d), generator=gen) * 0.05).to(device=dev, dtype=dtype)
        L_static, wp_stats, _ = compute_static_wordpicker_metric(W_lm, tail.l22_mlp, pack["cuts"]["c75p"]["D"])
        print(f"  [Smoke] Static WP stats: {wp_stats}", flush=True)
        h_p = pack["h_det_128"][:4]
        pt = precompute_teacher_kl_for_hpa(tail, W_lm, h_p, include_last_tok=True, bs_blk=4, tok_chunk=128)
        sw, sw_st = compute_diversity_seq_weights(tail, h_p, bs=4)
        D, K = pack["cuts"]["c75p"]["D"], pack["cuts"]["c75p"]["K"]
        G_p = flu.compute_raw_gram_fast(tail, h_p, bs=4)
        m_w0 = flu.apply_write_only_swiglu_fast(tail.l22_mlp, G_p, D, K, ridge=1e-2)
        for obj, sc, opt_n in [("flat_l23", "write_only", "lbfgs"), ("static_wp", "cut_layer", "lbfgs"), ("exact_kl", "cut_layer", "lbfgs"), ("div_bal_kl", "cut_layer", "lbfgs"), ("exact_kl", "cut_layer", "muon")]:
            m_c, inf = solve_layer22_autopsy(
                tail, W_lm, m_w0, h_p, D, K,
                objective=obj, edit_scope=sc, optimizer=opt_n,
                max_iter=3, bs=2, L_static=L_static, probe_teacher=pt,
                seq_weights=sw if obj == "div_bal_kl" else None, muon_steps=4,
            )
            assert flu.verify_deleted_zero(m_c, D) == 0.0
            print(f"  [Smoke OK] {obj}/{sc}/{opt_n} -> {inf}", flush=True)
        print(f"=== SMOKE PASSED in {time.perf_counter()-t0:.1f}s! ===", flush=True)
        return

    # Full remote GPU Better-Than-Mac run (locked bf16!)
    tail = flu.load_l22_tail_only(os.path.join(args.data_dir, "l22_tail_only.pt"), dev=dev, dtype=dtype)
    W_lm = torch.load(os.path.join(args.data_dir, "l22_lm_head.pt"), map_location="cpu", weights_only=False)["weight"].to(device=dev, dtype=dtype)
    bundle = torch.load(os.path.join(args.data_dir, "eval_bundle.pt"), map_location="cpu", weights_only=False)
    cached_test = torch.load(os.path.join(args.data_dir, "fast_l22_cache.pt"), map_location="cpu", weights_only=False)
    p_det = torch.load(os.path.join(args.data_dir, "det_local_cone_probes.pt"), map_location="cpu", weights_only=False)
    p_diag = torch.load(os.path.join(args.data_dir, "diag_mixed_probes.pt"), map_location="cpu", weights_only=False)
    ct_path = os.path.join(args.data_dir, "det_cont_temp_probes.pt")
    h_ct = torch.load(ct_path, map_location="cpu", weights_only=False)["h_post_attn"][:args.n_det] if os.path.exists(ct_path) else None

    h_det = p_det["h_post_attn"][:args.n_det]
    h_diag = p_diag["h_post_attn"][:args.n_diag]
    cut_names = [c.strip() for c in args.cuts.split(",") if c.strip()]

    # 0. Spectral Anatomy of Frozen Word-Picker + Export 16 MB Static Metric for Apple M5!
    L_static, wp_stats, wp_blob = compute_static_wordpicker_metric(W_lm, tail.l22_mlp, bundle["cuts"]["c75p"]["D"])
    print(f"[Piece #1 Static Word-Picker] {wp_stats}", flush=True)
    lp_dir = os.path.join(args.data_dir, "l22_local_pack")
    os.makedirs(lp_dir, exist_ok=True)
    static_p = os.path.join(lp_dir, "lm_head_static_metric.pt")
    torch.save(wp_blob, static_p)
    print(f"Saved {static_p} ({os.path.getsize(static_p)/(1024**2):.1f} MiB)", flush=True)

    # 1. Precompute LOCKED-bf16 exact 5-suite teacher caches + identity & Raw-Z assertions!
    ts_ev = time.perf_counter()
    teacher_test = {}
    for sn in SUITES:
        teacher_test[sn] = precompute_teacher_kl_for_hpa(tail, W_lm, cached_test[sn][0], input_ids_cpu=cached_test[sn][2], bs_blk=16, tok_chunk=512, include_last_tok=False)
        r_id, _ = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], tail.l22_mlp)
        assert abs(r_id["kl"]) < 1e-4, f"Identity KL failed on {sn}: {r_id['kl']}"
    print(f"Precomputed locked-bf16 exact 5-suite teacher KL caches in {time.perf_counter()-ts_ev:.1f}s (all identity < 1e-4)", flush=True)

    z_kls = {}
    for cn in cut_names:
        mZ = flu.make_Z_mlp(tail.l22_mlp, bundle["cuts"][cn]["D"])
        z_kls[cn] = {}
        for sn in SUITES:
            rz, klz = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], mZ)
            z_kls[cn][sn] = klz
            rz2, _ = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], mZ, kl_Z_seq=klz)
            assert abs(rz2["rec"]) < 1e-4, f"Raw Z rec != 0 on {cn}/{sn}: {rz2['rec']}"

    def grade_exact(cn: str, m_cand: nn.Module) -> dict:
        assert flu.verify_deleted_zero(m_cand, bundle["cuts"][cn]["D"]) == 0.0
        row = {}
        for sn in SUITES:
            r, _ = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], m_cand, kl_Z_seq=z_kls[cn][sn])
            row[sn] = r["rec"]
        return flu.summarize_suite_scores(row)

    # Precompute probe Grams, exact teacher caches & diversity weights ONCE!
    G_diag = flu.compute_raw_gram_fast(tail, h_diag, bs=32)
    G_det = flu.compute_raw_gram_fast(tail, h_det, bs=32)
    pt_diag = precompute_teacher_kl_for_hpa(tail, W_lm, h_diag, include_last_tok=True, bs_blk=16, tok_chunk=512)
    pt_det = precompute_teacher_kl_for_hpa(tail, W_lm, h_det, include_last_tok=True, bs_blk=16, tok_chunk=512)
    sw_diag, sw_diag_st = compute_diversity_seq_weights(tail, h_diag)
    sw_det, sw_det_st = compute_diversity_seq_weights(tail, h_det)
    if h_ct is not None:
        G_ct = flu.compute_raw_gram_fast(tail, h_ct, bs=32)
        pt_ct = precompute_teacher_kl_for_hpa(tail, W_lm, h_ct, include_last_tok=True, bs_blk=16, tok_chunk=512)
        sw_ct, sw_ct_st = compute_diversity_seq_weights(tail, h_ct)
    else:
        G_ct = pt_ct = sw_ct = sw_ct_st = None
    print(f"[Diversity Weights] Diag={sw_diag_st} | Det={sw_det_st} | ContTemp={sw_ct_st}", flush=True)

    # Load fast train caches for Check-1 Prose probe + Diverse-Text Two-Door Autopsy (re-compute teacher in locked bf16!)
    prose_raw = torch.load(os.path.join(args.data_dir, "fast_l22_prose_train.pt"), map_location="cpu", weights_only=False)
    pr_tr_hpa = prose_raw["tr_hpa"][:512].clone()
    pr_hd_hpa = prose_raw["hd_hpa"][:64].clone()
    del prose_raw
    div_raw = torch.load(os.path.join(args.data_dir, "fast_l22_diverse_train.pt"), map_location="cpu", weights_only=False)
    div_idx = torch.cat([torch.arange(k * 512, k * 512 + 128) for k in range(4)], dim=0)
    dv_tr_hpa = div_raw["tr_hpa"][div_idx].clone()
    dv_hd_hpa = div_raw["hd_hpa"][:64].clone()
    del div_raw
    # Recompute exact locked-bf16 teacher targets on 512 train + 64 held seqs (~5s each) to guarantee zero P0-2 dtype drift!
    pr_tr_tc = precompute_teacher_kl_for_hpa(tail, W_lm, pr_tr_hpa, include_last_tok=False, bs_blk=32, tok_chunk=512)
    pr_hd_tc = precompute_teacher_kl_for_hpa(tail, W_lm, pr_hd_hpa, include_last_tok=False, bs_blk=32, tok_chunk=512)
    dv_tr_tc = precompute_teacher_kl_for_hpa(tail, W_lm, dv_tr_hpa, include_last_tok=False, bs_blk=32, tok_chunk=512)
    dv_hd_tc = precompute_teacher_kl_for_hpa(tail, W_lm, dv_hd_hpa, include_last_tok=False, bs_blk=32, tok_chunk=512)

    payload = dict(
        device=str(dev), dtype=str(dtype),
        n_det=len(h_det), n_diag=len(h_diag),
        static_wordpicker_stats=wp_stats,
        diversity_stats=dict(diag=sw_diag_st, det=sw_det_st),
        cuts={},
    )

    for cn in cut_names:
        print(f"\n================ CUT {cn} ================", flush=True)
        D, K = bundle["cuts"][cn]["D"], bundle["cuts"][cn]["K"]
        c_out = dict(nD=len(D), nK=len(K), builds={}, job_faith={}, check1_prose={}, two_door_autopsy={})

        saved_mlps = {}
        probe_sets = [
            ("Diag", h_diag, G_diag, pt_diag, sw_diag),
            ("Det", h_det, G_det, pt_det, sw_det),
        ]
        if h_ct is not None:
            probe_sets.append(("ContTemp", h_ct, G_ct, pt_ct, sw_ct))
        for p_tag, h_p, G_p, pt_p, sw_p in probe_sets:
            m_w0 = flu.apply_write_only_swiglu_fast(tail.l22_mlp, G_p, D, K, ridge=1e-2)
            sc_w0 = grade_exact(cn, m_w0)
            c_out["builds"][f"{p_tag}_W0_FlatL22"] = dict(scores=sc_w0, info=dict(edit_scope="write_only", objective="flat_l22"))
            print(f"  [{cn} {p_tag}_W0_FlatL22 ] A4={sc_w0['avg_all4']*100:5.2f}% Wr={sc_w0['weird_stress']*100:5.2f}% A5={sc_w0['avg_all5']*100:5.2f}%", flush=True)

            # Write-Only (0% drift!) showdown: FlatL23 vs StaticWP (Piece #1) vs ExactKL (Piece #1+#2)
            for b_name, obj in [("W0_FlatL23", "flat_l23"), ("W0_StaticWP", "static_wp"), ("W0_ExactKL", "exact_kl")]:
                m_c, inf = solve_layer22_autopsy(
                    tail, W_lm, m_w0, h_p, D, K,
                    objective=obj, edit_scope="write_only", optimizer="lbfgs",
                    max_iter=50, bs=16, L_static=L_static, probe_teacher=pt_p,
                )
                sc = grade_exact(cn, m_c)
                key = f"{p_tag}_{b_name}"
                c_out["builds"][key] = dict(scores=sc, info=inf)
                print(f"  [{cn} {key:<18}] A4={sc['avg_all4']*100:5.2f}% Wr={sc['weird_stress']*100:5.2f}% A5={sc['avg_all5']*100:5.2f}% ({inf['sec']}s)", flush=True)

            # Unified Read+Write (Layer-22 K ONLY) showdown!
            rw_specs = [
                ("RW_FlatL23_it35", "flat_l23", "lbfgs", 35, None),
                ("RW_StaticWP_it50", "static_wp", "lbfgs", 50, None),
                ("RW_ExactKL_it35", "exact_kl", "lbfgs", 35, None),
                ("RW_ExactKL_it70", "exact_kl", "lbfgs", 70, None),
                ("RW_DivBalKL_it50", "div_bal_kl", "lbfgs", 50, sw_p),
                ("RW_ExactKL_Muon", "exact_kl", "muon", 0, None),
            ]
            for b_name, obj, opt_n, mi, sw_use in rw_specs:
                m_c, inf = solve_layer22_autopsy(
                    tail, W_lm, m_w0, h_p, D, K,
                    objective=obj, edit_scope="cut_layer", optimizer=opt_n,
                    max_iter=mi, bs=16, L_static=L_static, probe_teacher=pt_p,
                    seq_weights=sw_use, muon_lr=2e-2, muon_steps=200,
                )
                sc = grade_exact(cn, m_c)
                key = f"{p_tag}_{b_name}"
                c_out["builds"][key] = dict(scores=sc, info=inf)
                if b_name in ("RW_FlatL23_it35", "RW_StaticWP_it50", "RW_ExactKL_it35", "RW_ExactKL_it70", "RW_DivBalKL_it50"):
                    jf = job_faithfulness_all_suites(tail, m_c, cached_test, K, D)
                    c_out["job_faith"][key] = jf
                    jf_s = f"faith_w={jf['worst_median']:.4f}(tk={jf['worst_takeovers']})"
                else:
                    jf_s = ""
                print(
                    f"  [{cn} {key:<18}] A4={sc['avg_all4']*100:5.2f}% (Pr={sc['prose']*100:4.1f} Co={sc['code']*100:4.1f} Ma={sc['math']*100:4.1f} Fo={sc['foreign_struct']*100:4.1f}) "
                    f"Wr={sc['weird_stress']*100:5.2f}% A5={sc['avg_all5']*100:5.2f}% | dG/U/D={inf['rel_dWg']:.2f}/{inf['rel_dWu']:.2f}/{inf['rel_dWd']:.2f} {jf_s} ({inf['sec']}s)",
                    flush=True,
                )
                if b_name in ("RW_FlatL23_it35", "RW_StaticWP_it50", "RW_ExactKL_it35", "RW_ExactKL_it70", "RW_DivBalKL_it50"):
                    saved_mlps[key] = m_c

        # Smoking-Gun Check-1 Test: Prose-Only Training -> Unseen Code/Math/Foreign Climb!
        print(f"  --- [{cn}] Check-1 Prose-Only Unseen Climb ({args.n_train_steps} steps) ---", flush=True)
        c1_keys = ["Diag_RW_FlatL23_it35", "Diag_RW_StaticWP_it50", "Diag_RW_ExactKL_it35", "Det_RW_FlatL23_it35", "Det_RW_ExactKL_it35"]
        if h_ct is not None:
            c1_keys.extend(["ContTemp_RW_FlatL23_it35", "ContTemp_RW_StaticWP_it50", "ContTemp_RW_ExactKL_it35", "ContTemp_RW_DivBalKL_it50"])
        for key in c1_keys:
            m_start = saved_mlps[key]
            sc0 = c_out["builds"][key]["scores"]
            m_fin, tr_inf = fast_train_tail_kl(
                tail, W_lm, m_start,
                pr_tr_hpa, pr_tr_tc["neg_H_t"], pr_tr_tc["E_w_t"],
                pr_hd_hpa, pr_hd_tc["neg_H_t"], pr_hd_tc["E_w_t"],
                D, K, n_steps=args.n_train_steps, bs=8,
            )
            sc1 = grade_exact(cn, m_fin)
            seen_d = sc1["prose"] - sc0["prose"]
            unseen_d = sc1["avg_non_prose3"] - sc0["avg_non_prose3"]
            c_out["check1_prose"][key] = dict(
                step0=sc0, final=sc1,
                seen_prose_gain=round(seen_d, 5),
                unseen_np3_climb=round(unseen_d, 5),
                train_info=tr_inf,
            )
            print(
                f"    [C1 {key:<22}] lr={tr_inf['best_lr']:.0e} | SeenPr {sc0['prose']*100:5.2f}%->{sc1['prose']*100:5.2f}% ({seen_d*100:+5.2f}) "
                f"| UnseenNP3 {sc0['avg_non_prose3']*100:5.2f}%->{sc1['avg_non_prose3']*100:5.2f}% ({unseen_d*100:+5.2f})",
                flush=True,
            )

        # Two-Door Component-Graft Autopsy against Diverse-Text FreeCutLayer (same Layer-22 wires!)
        print(f"  --- [{cn}] Two-Door Component-Graft Autopsy vs Diverse-Text FreeCutLayer ---", flush=True)
        m_div, dv_inf = fast_train_tail_kl(
            tail, W_lm, saved_mlps["Det_RW_ExactKL_it35"],
            dv_tr_hpa, dv_tr_tc["neg_H_t"], dv_tr_tc["E_w_t"],
            dv_hd_hpa, dv_hd_tc["neg_H_t"], dv_hd_tc["E_w_t"],
            D, K, n_steps=args.n_train_steps, bs=8,
        )
        sc_div = grade_exact(cn, m_div)
        aut = two_door_autopsy(tail, saved_mlps["Diag_RW_ExactKL_it35"], m_div, D, K, h_diag)
        grafts = {}
        for gname, parts in [
            ("graft_down_only", ["down_proj"]),
            ("graft_gate_only", ["gate_proj"]),
            ("graft_up_only", ["up_proj"]),
            ("graft_gate_plus_up", ["gate_proj", "up_proj"]),
        ]:
            mg = make_graft_mlp(saved_mlps["Diag_RW_ExactKL_it35"], m_div, D, parts)
            grafts[gname] = grade_exact(cn, mg)
        c_out["two_door_autopsy"] = dict(
            diverse_trained_scores=sc_div,
            diverse_train_info=dv_inf,
            movement_vs_diag_kl=aut,
            grafts_onto_diag_exactkl=grafts,
        )
        print(
            f"    [Autopsy {cn}] DiverseFree A4={sc_div['avg_all4']*100:5.2f}% | Grafts onto Diag_ExactKL ({c_out['builds']['Diag_RW_ExactKL_it35']['scores']['avg_all4']*100:5.2f}%): "
            f"+down={grafts['graft_down_only']['avg_all4']*100:5.2f}% +gate={grafts['graft_gate_only']['avg_all4']*100:5.2f}% "
            f"+up={grafts['graft_up_only']['avg_all4']*100:5.2f}% +gate+up={grafts['graft_gate_plus_up']['avg_all4']*100:5.2f}%",
            flush=True,
        )
        print(f"    [Two-Door Movement] {aut}", flush=True)

        payload["cuts"][cn] = c_out
        flu.save_json_atomic(args.out, payload)

    payload["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    flu.save_json_atomic(args.out, payload)
    print(f"\n=== Phase 1 Autopsy COMPLETE in {payload['elapsed_sec']}s -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
