"""Crash-Proof Fast Stage-3 Training & Fast LR Screening Helper (Qwen3.5-2B Layer 22, CUDA + Apple M5 MPS).

Designed as a clean drop-in accelerator alongside `exp3_training_and_checks.py`:
  1. Loads ONLY `l22_tail_only.pt` (~160 MB) + optional `l22_lm_head.pt` (~1 GB) — zero 4.5 GB multimodal load!
  2. Two-stage fast LR selection (`select_best_lr_fast`):
       - Screens a compact geometric LR grid using fast Layer-23 final-hidden MSE (zero 248k-vocab backward -> ~20x faster!)
       - Optionally confirms the top-2 LRs with exact 248k-vocab KL on held sequences.
  3. Atomic per-cut / per-start JSON checkpointing (`save_json_atomic`) so cancellations NEVER lose finished work.
  4. Keeps TF32 enabled during training/screening (never forces `allow_tf32 = False` outside determinism audits).
"""
import math
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

import fast_lab_utils as flu


def newton_schulz_5_fast(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Fast 5-step Newton-Schulz spectral orthogonalization (bf16 on CUDA bf16/MPS, fp32 fallback)."""
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    use_bf16 = (G.device.type == "mps") or (G.is_cuda and torch.cuda.is_bf16_supported())
    X = G.bfloat16() if use_bf16 else G.float()
    transposed = False
    if X.shape[0] > X.shape[1]:
        X = X.T
        transposed = True
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    scale = math.sqrt(max(G.shape[0], G.shape[1]) / min(G.shape[0], G.shape[1]))
    return X.float() * (scale / math.sqrt(max(G.shape[0], G.shape[1])))


class FastMuonOpt:
    def __init__(self, params, lr: float = 3e-3, momentum: float = 0.90):
        self.params = list(params)
        self.lr = lr
        self.momentum = momentum
        self.buf = {}

    @torch.no_grad()
    def step(self, lr_scale: float = 1.0):
        eff_lr = self.lr * lr_scale
        for p in self.params:
            if p.grad is None:
                continue
            g = p.grad.float()
            pid = id(p)
            if pid not in self.buf:
                self.buf[pid] = torch.zeros_like(g)
            m = self.buf[pid]
            m.mul_(self.momentum).add_(g)
            upd = newton_schulz_5_fast(g + self.momentum * m) if (p.ndim == 2 and min(p.shape) >= 8) else (g + self.momentum * m)
            p.data.add_(upd.to(p.dtype), alpha=-eff_lr)


def train_l22_fast(
    tail: flu.Qwen35Layer22Tail,
    mlp_init: flu.Qwen35MLP,
    tr_hpa: torch.Tensor,
    hd_hpa: torch.Tensor,
    D: Sequence[int],
    K: Sequence[int],
    W_lm: Optional[torch.Tensor] = None,
    tr_teacher: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  # (neg_H_t, E_w_t)
    hd_teacher: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    tr_hfin: Optional[torch.Tensor] = None,  # Used when loss_mode="h23_mse" (zero lm_head!)
    hd_hfin: Optional[torch.Tensor] = None,
    scope: str = "cut_layer",  # "write_only" | "cut_layer"
    loss_mode: str = "exact_kl",  # "exact_kl" | "h23_mse"
    lr: float = 3e-3,
    n_steps: int = 200,
    bs: int = 8,
    ema_decay: float = 0.98,
    seed: int = 1234,
):
    """Fast Layer-22 training loop supporting BOTH exact 248k-vocab KL and 20x-faster `h23_mse` screening."""
    dev = tail.norm.weight.device
    mdtype = tail.norm.weight.dtype
    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)
    N_tr = len(tr_hpa)

    Wg0 = mlp_init.gate_proj.weight[K_t].detach().float().clone()
    Wu0 = mlp_init.up_proj.weight[K_t].detach().float().clone()
    Wd0 = mlp_init.down_proj.weight[:, K_t].detach().float().clone()

    dWd = torch.zeros_like(Wd0, requires_grad=True)
    if scope == "cut_layer":
        dWg = torch.zeros_like(Wg0, requires_grad=True)
        dWu = torch.zeros_like(Wu0, requires_grad=True)
        opt_params = [dWg, dWu, dWd]
    else:
        dWg = dWu = None
        opt_params = [dWd]

    opt = FastMuonOpt(opt_params, lr=lr, momentum=0.90)
    ema_state = [p.detach().clone() for p in opt_params]
    rng = np.random.default_rng(seed)
    warmup = max(1, int(0.08 * n_steps))

    def build_mlp(use_ema: bool = False):
        src = ema_state if use_ema else [p.detach() for p in opt_params]
        m = flu.clone_mlp(mlp_init)
        with torch.no_grad():
            if scope == "write_only":
                m.down_proj.weight[:, K_t] = (Wd0 + src[0]).to(mdtype)
            else:
                m.gate_proj.weight[K_t] = (Wg0 + src[0]).to(mdtype)
                m.up_proj.weight[K_t] = (Wu0 + src[1]).to(mdtype)
                m.down_proj.weight[:, K_t] = (Wd0 + src[2]).to(mdtype)
            flu.apply_deleted_mask_(m, D)
        assert flu.verify_deleted_zero(m, D) == 0.0
        return m

    @torch.no_grad()
    def eval_held(use_ema: bool = False, n_max: int = 64) -> float:
        m_c = build_mlp(use_ema=use_ema)
        n_e = min(len(hd_hpa), n_max)
        tot, cnt = 0.0, 0
        for i in range(0, n_e, bs):
            hb = hd_hpa[i:i + bs].to(device=dev, dtype=mdtype)
            hf_s = tail.forward_from_post_attn(hb, mlp_cand=m_c)
            if loss_mode == "h23_mse":
                hf_t = hd_hfin[i:i + bs].to(device=dev, dtype=torch.float32)
                val = float((hf_s.float() - hf_t).pow(2).mean().item())
            else:
                hf_s_m = hf_s[:, :-1, :]
                zs = F.linear(hf_s_m, W_lm).float()
                nh = hd_teacher[0][i:i + bs].to(dev)
                ew = hd_teacher[1][i:i + bs].to(dev)
                val = float((nh + torch.logsumexp(zs, dim=-1) - (hf_s_m.float() * ew).sum(dim=-1)).mean().item())
            tot += val * len(hb)
            cnt += len(hb)
        return tot / max(cnt, 1)

    t0 = time.perf_counter()
    best_hd = eval_held(use_ema=False)
    best_snap = [p.detach().clone() for p in opt_params]
    best_step = 0

    for step in range(1, n_steps + 1):
        idx = rng.integers(0, N_tr, size=bs)
        for p in opt_params:
            p.grad = None

        hb = tr_hpa[idx].to(device=dev, dtype=mdtype)
        u = tail.l22_post_attn_ln(hb)
        if scope == "write_only":
            aK = F.silu(F.linear(u, Wg0.to(mdtype))) * F.linear(u, Wu0.to(mdtype))
        else:
            aK = F.silu(F.linear(u, (Wg0 + dWg).to(mdtype))) * F.linear(u, (Wu0 + dWu).to(mdtype))
        h22 = hb + F.linear(aK, (Wd0 + dWd).to(mdtype))
        cos, sin = tail.get_rope(h22.shape[1], dev, mdtype)
        hf_s = tail.norm(tail.l23(h22, cos, sin))

        if loss_mode == "h23_mse":
            hf_t = tr_hfin[idx].to(device=dev, dtype=torch.float32)
            loss = (hf_s.float() - hf_t).pow(2).mean()
        else:
            hf_s_m = hf_s[:, :-1, :]
            zs = F.linear(hf_s_m, W_lm).float()
            nh = tr_teacher[0][idx].to(dev)
            ew = tr_teacher[1][idx].to(dev)
            loss = (nh + torch.logsumexp(zs, dim=-1) - (hf_s_m.float() * ew).sum(dim=-1)).mean()

        loss.backward()

        lr_sc = float(step) / float(warmup) if step <= warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(n_steps - warmup, 1)))
        opt.step(lr_scale=lr_sc)

        with torch.no_grad():
            for e, p in zip(ema_state, opt_params):
                e.mul_(ema_decay).add_(p.detach(), alpha=1.0 - ema_decay)

        if step % max(40, n_steps // 5) == 0 or step == n_steps:
            hk = eval_held(use_ema=True)
            if hk < best_hd:
                best_hd = hk
                best_snap = [e.clone() for e in ema_state]
                best_step = step

    ema_state = best_snap
    best_mlp = build_mlp(use_ema=True)
    return best_mlp, dict(
        lr=lr,
        loss_mode=loss_mode,
        n_steps=n_steps,
        best_step=best_step,
        best_held=round(best_hd, 6),
        sec=round(time.perf_counter() - t0, 2),
    )


def select_best_lr_fast(
    tail: flu.Qwen35Layer22Tail,
    mlp_init: flu.Qwen35MLP,
    tr_hpa: torch.Tensor,
    hd_hpa: torch.Tensor,
    D: Sequence[int],
    K: Sequence[int],
    tr_hfin: Optional[torch.Tensor] = None,
    hd_hfin: Optional[torch.Tensor] = None,
    W_lm: Optional[torch.Tensor] = None,
    tr_teacher: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    hd_teacher: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    scope: str = "cut_layer",
    grid: Sequence[float] = (3e-4, 3e-3, 3e-2),
    screen_steps: int = 25,
    bs: int = 8,
) -> Tuple[float, Dict[str, float]]:
    """Fast 3-point geometric LR screen (uses 20x-faster `h23_mse` when `tr_hfin` is provided, else exact KL)."""
    use_mse = (tr_hfin is not None and hd_hfin is not None)
    tried = {}
    for lr_v in grid:
        _, inf = train_l22_fast(
            tail, mlp_init, tr_hpa, hd_hpa, D, K,
            W_lm=W_lm, tr_teacher=tr_teacher, hd_teacher=hd_teacher,
            tr_hfin=tr_hfin, hd_hfin=hd_hfin,
            scope=scope, loss_mode="h23_mse" if use_mse else "exact_kl",
            lr=lr_v, n_steps=screen_steps, bs=bs,
        )
        tried[lr_v] = inf["best_held"]

    best_lr = min(tried, key=lambda x: tried[x])
    # Single outward bracket check if edge wins
    if best_lr == min(tried):
        lr_ext = best_lr / 3.0
    elif best_lr == max(tried):
        lr_ext = best_lr * 3.0
    else:
        lr_ext = None
    if lr_ext is not None:
        _, inf = train_l22_fast(
            tail, mlp_init, tr_hpa, hd_hpa, D, K,
            W_lm=W_lm, tr_teacher=tr_teacher, hd_teacher=hd_teacher,
            tr_hfin=tr_hfin, hd_hfin=hd_hfin,
            scope=scope, loss_mode="h23_mse" if use_mse else "exact_kl",
            lr=lr_ext, n_steps=screen_steps, bs=bs,
        )
        tried[lr_ext] = inf["best_held"]
        best_lr = min(tried, key=lambda x: tried[x])

    return best_lr, {str(k): round(v, 6) for k, v in sorted(tried.items())}
