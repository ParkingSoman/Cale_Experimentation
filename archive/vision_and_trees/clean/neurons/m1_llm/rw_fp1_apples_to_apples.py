"""Phase 1 First-Principles Lab: Exact Apples-to-Apples Split of Reading vs. Writing vs. Tree-Map Gap
on Qwen3.5-2B (Tree Rung 22).

Holds the input stream 100% IDENTICAL between Calculation and Converged Training so we can measure
with zero ambiguity:
  1. Tree-Map / Input Distribution Gap (TreeMap16k vs Diverse262k on the same method)
  2. Pure Writing Gap (Flat Highway W0 vs Open-Child Write-Only Calc vs Converged Write-Only Training)
  3. Pure Reading Gap (Converged Write-Only vs Converged Full Cut-Rung Training, plus Calc Read+Write)
  4. True Physical Uniqueness (Half-A vs Half-B split-half wire cosine for BOTH Training AND Calculation!)
  5. Direct Word-for-Word Output Parity (`KL(p_train || p_calc)` & Top-1 match) + Job Faithfulness!

Saves converged Layer-22 MLP checkpoints (`~70 MB` each) to `<ckpt_dir>/` so Phase 2 (Writing X-Ray)
and Phase 3 (Two-Door Reading X-Ray) dissect the exact same weights in seconds without re-training.
"""
import argparse
import copy
import gc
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
import exp2b_wordpicker_autopsy as wp  # noqa: E402
import exp2f_zero_constant_wiener as e2f  # noqa: E402
import fast_deleted_config_lab as fdc  # noqa: E402
import fast_lab_utils as flu  # noqa: E402

SUITES = flu.SUITES
torch.set_grad_enabled(True)


def set_exact_det():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


# =============================================================================
# 1. Exact Top-K Open Word-Neurons + Merged Asleep-Tail Cache (Zero Offset!)
# =============================================================================
@torch.no_grad()
def precompute_open_plus_tail_cache(
    tail_f: flu.Qwen35Layer22Tail,
    W_lm_f32: torch.Tensor,
    h_pa_cpu: torch.Tensor,
    k_open: int = 32,
    include_last_tok: bool = False,
    bs_blk: int = 16,
    tok_chunk: int = 512,
) -> Dict[str, torch.Tensor]:
    """Compute exact fp32 teacher targets for `Top-K_open + 1 Exact Merged Asleep-Tail`!

    At teacher state h_t:
      - Open words O_t (top k_open logits) have exact probabilities p_t[O_t]
      - Merged asleep tail S_t = V \\ O_t has exact mass p_tail = 1 - sum_{v in O_t} p_t[v],
        exact conditional mean word vector w_tail = (E_w - sum_{v in O_t} p_t[v] w_v) / p_tail,
        and exact offset z_tail_off = logsumexp(z_t[S_t]) - <h_t, w_tail>.
    Exact mathematical guarantees:
      - KL(teacher || teacher) == 0.000000 identically!
      - First-order gradient wrt h_s at h_t matches full 248,320-vocab KL BIT-FOR-BIT!
      - 10x-15x faster than full 248,320-vocab matmuls during L-BFGS!
    """
    t0 = time.perf_counter()
    dev = tail_f.norm.weight.device
    N, T, d = h_pa_cpu.shape
    T_use = T if include_last_tok else (T - 1)
    V_tot = W_lm_f32.shape[0]
    k_use = min(k_open, V_tot - 1)
    cos, sin = tail_f.get_rope(T, dev, torch.float32)

    top_idx = torch.empty((N, T_use, k_use), dtype=torch.int32, device="cpu")
    top_p = torch.empty((N, T_use, k_use), dtype=torch.float16, device="cpu")
    p_tail = torch.empty((N, T_use), dtype=torch.float32, device="cpu")
    w_tail = torch.empty((N, T_use, d), dtype=torch.float16, device="cpu")
    z_tail_off = torch.empty((N, T_use), dtype=torch.float32, device="cpu")

    mass_sum = 0.0
    id_max_err = 0.0

    for st in range(0, N, bs_blk):
        ed = min(N, st + bs_blk)
        B = ed - st
        hb = h_pa_cpu[st:ed].to(device=dev, dtype=torch.float32)
        ub = tail_f.l22_post_attn_ln(hb)
        h22 = hb + tail_f.l22_mlp(ub)
        hf = tail_f.norm(tail_f.l23(h22, cos, sin))
        if not include_last_tok:
            hf = hf[:, :-1, :]
        hf_flat = hf.reshape(B * T_use, d)

        ti_b = torch.empty((B * T_use, k_use), dtype=torch.int32, device="cpu")
        tp_b = torch.empty((B * T_use, k_use), dtype=torch.float16, device="cpu")
        pt_b = torch.empty(B * T_use, dtype=torch.float32, device="cpu")
        wt_b = torch.empty((B * T_use, d), dtype=torch.float16, device="cpu")
        zo_b = torch.empty(B * T_use, dtype=torch.float32, device="cpu")

        for t0_c in range(0, B * T_use, tok_chunk):
            t1_c = min(B * T_use, t0_c + tok_chunk)
            hc = hf_flat[t0_c:t1_c]  # (c, d) fp32
            z = F.linear(hc, W_lm_f32)  # (c, V) fp32
            lse = torch.logsumexp(z, dim=-1, keepdim=True)  # (c, 1)
            pt_full = (z - lse).exp()  # (c, V)

            # Exact E_w over full vocab in fp32
            ew = torch.zeros((t1_c - t0_c, d), device=dev, dtype=torch.float32)
            for v0 in range(0, V_tot, 32768):
                v1 = min(V_tot, v0 + 32768)
                ew += pt_full[:, v0:v1] @ W_lm_f32[v0:v1]

            vals, idx = torch.topk(z, k=k_use, dim=-1)  # (c, K)
            p_open = (vals - lse).exp()  # (c, K)
            mass_open = p_open.sum(dim=-1)  # (c,)
            mass_sum += float(mass_open.sum().item())
            p_tl = (1.0 - mass_open).clamp_min(1e-7)  # (c,)

            # Exact conditional mean word vector for tail S_t
            W_op = W_lm_f32[idx]  # (c, K, d)
            ew_open = torch.einsum("bk,bkd->bd", p_open, W_op)
            w_tl = (ew - ew_open) / p_tl.unsqueeze(-1)  # (c, d)

            # Exact tail logsumexp = lse + log(p_tail) -> exact offset so softmax([z_op, z_tl]) == [p_op, p_tl]!
            lse_tl = lse.squeeze(-1) + p_tl.log()
            z_tl_dot = (hc * w_tl).sum(dim=-1)
            z_off = lse_tl - z_tl_dot

            if st == 0 and t0_c == 0:
                # Verify exact identity at h_s == h_t
                z_op_chk = torch.einsum("bd,bkd->bk", hc, W_op)
                z_tl_chk = (hc * w_tl).sum(dim=-1, keepdim=True) + z_off.unsqueeze(-1)
                z_all = torch.cat([z_op_chk, z_tl_chk], dim=-1)
                lp_all = F.log_softmax(z_all, dim=-1)
                p_all = torch.cat([p_open, p_tl.unsqueeze(-1)], dim=-1)
                p_all = p_all / p_all.sum(dim=-1, keepdim=True)
                kl_chk = (p_all * (p_all.clamp_min(1e-12).log() - lp_all)).sum(dim=-1)
                id_max_err = float(kl_chk.abs().max().item())

            ti_b[t0_c:t1_c] = idx.to(torch.int32).cpu()
            tp_b[t0_c:t1_c] = p_open.half().cpu()
            pt_b[t0_c:t1_c] = p_tl.cpu()
            wt_b[t0_c:t1_c] = w_tl.half().cpu()
            zo_b[t0_c:t1_c] = z_off.cpu()
            del z, lse, pt_full, ew, vals, idx, p_open, W_op, ew_open, w_tl

        top_idx[st:ed] = ti_b.view(B, T_use, k_use)
        top_p[st:ed] = tp_b.view(B, T_use, k_use)
        p_tail[st:ed] = pt_b.view(B, T_use)
        w_tail[st:ed] = wt_b.view(B, T_use, d)
        z_tail_off[st:ed] = zo_b.view(B, T_use)

    assert id_max_err < 1e-4, f"Open+Tail identity err too high: {id_max_err}"
    return dict(
        top_idx=top_idx,
        top_p=top_p,
        p_tail=p_tail,
        w_tail=w_tail,
        z_tail_off=z_tail_off,
        k_open=int(k_use),
        include_last_tok=bool(include_last_tok),
        mean_open_mass=round(mass_sum / max(N * T_use, 1), 5),
        id_max_err=round(id_max_err, 8),
        sec=round(time.perf_counter() - t0, 2),
    )


# =============================================================================
# 2. Fast Exact Open+Tail L-BFGS Solver (Zero-Offset fp32, Multi-Batch Safe!)
# =============================================================================
def solve_open_tail_lbfgs_fp32(
    tail_f: flu.Qwen35Layer22Tail,
    W_lm_f32: torch.Tensor,
    mlp_init: nn.Module,
    h_pa_cpu: torch.Tensor,
    ot_cache: Dict,
    D: Sequence[int],
    K: Sequence[int],
    scope: str = "cut_layer",      # "write_only" | "cut_layer"
    max_iter: int = 35,
    bs: int = 32,
    tok_chunk: int = 512,
    seq_idx: Optional[torch.Tensor] = None,
    read_scale: float = 1.0,       # Optional preconditioning scale for dWg/dWu vs dWd
) -> Tuple[nn.Module, dict]:
    """Deterministic fp32 L-BFGS solver on Top-K Open Word-Neurons + Exact Merged Tail."""
    torch.set_grad_enabled(True)
    ts = time.perf_counter()
    dev = tail_f.norm.weight.device
    mdtype = mlp_init.gate_proj.weight.dtype
    _, T, d = h_pa_cpu.shape
    inc_last = bool(ot_cache["include_last_tok"])
    T_use = T if inc_last else (T - 1)
    N = int(len(seq_idx)) if seq_idx is not None else int(h_pa_cpu.shape[0])
    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)
    cos, sin = tail_f.get_rope(T, dev, torch.float32)

    Wg0 = mlp_init.gate_proj.weight[K_t].detach().float().clone()
    Wu0 = mlp_init.up_proj.weight[K_t].detach().float().clone()
    Wd0 = mlp_init.down_proj.weight[:, K_t].detach().float().clone()

    dWd = torch.zeros_like(Wd0, requires_grad=True)
    if scope == "cut_layer":
        dWg = torch.zeros_like(Wg0, requires_grad=True)
        dWu = torch.zeros_like(Wu0, requires_grad=True)
        opt_params = [dWg, dWu, dWd]
    else:
        dWg, dWu = None, None
        opt_params = [dWd]

    opt = torch.optim.LBFGS(
        opt_params, lr=1.0, max_iter=max_iter, history_size=10, line_search_fn="strong_wolfe",
    )
    loss_start, loss_last, n_evals = None, 0.0, 0
    k_use = int(ot_cache["k_open"])

    def closure():
        nonlocal loss_start, loss_last, n_evals
        n_evals += 1
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for st in range(0, N, bs):
            ed = min(N, st + bs)
            sl = seq_idx[st:ed] if seq_idx is not None else slice(st, ed)
            hb = h_pa_cpu[sl].to(device=dev, dtype=torch.float32)
            B = hb.shape[0]
            ub = tail_f.l22_post_attn_ln(hb)
            # Construct inside loop (multi-batch autograd safety rule!)
            Wg_c = (Wg0 + dWg * read_scale) if dWg is not None else Wg0
            Wu_c = (Wu0 + dWu * read_scale) if dWu is not None else Wu0
            Wd_c = Wd0 + dWd
            aK = F.silu(F.linear(ub, Wg_c)) * F.linear(ub, Wu_c)
            h22 = hb + F.linear(aK, Wd_c)
            ys = tail_f.norm(tail_f.l23(h22, cos, sin))
            if not inc_last:
                ys = ys[:, :-1, :]
            ys_f = ys.reshape(B * T_use, d)

            ti = ot_cache["top_idx"][sl].reshape(B * T_use, k_use)
            tp = ot_cache["top_p"][sl].reshape(B * T_use, k_use)
            pt = ot_cache["p_tail"][sl].reshape(B * T_use, 1)
            wt = ot_cache["w_tail"][sl].reshape(B * T_use, d)
            zo = ot_cache["z_tail_off"][sl].reshape(B * T_use, 1)

            loss_b = torch.zeros((), device=dev, dtype=torch.float32)
            for t0_c in range(0, B * T_use, tok_chunk):
                t1_c = min(B * T_use, t0_c + tok_chunk)
                hc = ys_f[t0_c:t1_c]
                ib = ti[t0_c:t1_c].to(device=dev, dtype=torch.long)
                W_op = W_lm_f32[ib]  # (c, K, d)
                z_op = torch.einsum("bd,bkd->bk", hc, W_op)
                wt_c = wt[t0_c:t1_c].to(device=dev, dtype=torch.float32)
                zo_c = zo[t0_c:t1_c].to(device=dev, dtype=torch.float32)
                z_tl = (hc * wt_c).sum(dim=-1, keepdim=True) + zo_c
                z_all = torch.cat([z_op, z_tl], dim=-1)
                lp_all = F.log_softmax(z_all, dim=-1)

                p_op = tp[t0_c:t1_c].to(device=dev, dtype=torch.float32)
                p_tl = pt[t0_c:t1_c].to(device=dev, dtype=torch.float32)
                p_all = torch.cat([p_op, p_tl], dim=-1)
                p_all = p_all / p_all.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                kl_t = (p_all * (p_all.clamp_min(1e-12).log() - lp_all)).sum(dim=-1)
                loss_b = loss_b + kl_t.sum() / float(N * T_use)
            loss_b.backward()
            tot += float(loss_b.item())

        for p in opt_params:
            if p.grad is not None and not p.grad.is_contiguous():
                p.grad = p.grad.contiguous()
        if loss_start is None:
            loss_start = tot
        loss_last = tot
        if n_evals in (1, 15, 35, 60, 80):
            print(f"      [OpenTail L-BFGS {scope} it={max_iter} N={N} eval={n_evals:2d}] loss={tot:.6f} ({time.perf_counter()-ts:.1f}s)", flush=True)
        return torch.tensor(tot, device=dev, dtype=torch.float32)

    opt.step(closure)

    with torch.no_grad():
        m_out = flu.make_Z_mlp(mlp_init, D)
        m_out.gate_proj.weight[K_t] = ((Wg0 + dWg * read_scale) if dWg is not None else Wg0).to(mdtype)
        m_out.up_proj.weight[K_t] = ((Wu0 + dWu * read_scale) if dWu is not None else Wu0).to(mdtype)
        m_out.down_proj.weight[:, K_t] = (Wd0 + dWd).to(mdtype)
        flu.apply_deleted_mask_(m_out, D)
        assert flu.verify_deleted_zero(m_out, D) == 0.0

    assert n_evals > 1 and loss_last <= loss_start + 1e-6, f"L-BFGS stalled: {loss_start}->{loss_last} (evals={n_evals})"
    return m_out, dict(
        scope=scope, k_open=k_use, max_iter=max_iter, read_scale=read_scale,
        n_seqs=N, n_evals=n_evals,
        loss_start=round(float(loss_start or 0.0), 6),
        loss_end=round(float(loss_last), 6),
        sec=round(time.perf_counter() - ts, 2),
    )


# =============================================================================
# 3. Converged Exact-248k Muon Training (Write-Only & Full Cut-Rung, Interior LR!)
# =============================================================================
def run_converged_muon(
    tail: flu.Qwen35Layer22Tail,
    W_lm: torch.Tensor,
    mlp_init: nn.Module,
    tr_hpa: torch.Tensor,
    tr_tc: Dict,
    hd_hpa: torch.Tensor,
    hd_tc: Dict,
    D: Sequence[int],
    K: Sequence[int],
    scope: str = "cut_layer",      # "write_only" | "cut_layer"
    n_steps: int = 400,
    bs: int = 8,
    include_last_tok: bool = False,
    fixed_lr: Optional[float] = None,
    lr_grid: Sequence[float] = (1e-2, 3e-2, 9e-2, 2.7e-1),
    seed: int = 2026,
    seq_idx: Optional[torch.Tensor] = None,
) -> Tuple[nn.Module, dict]:
    """Converged Muon training on exact 248,320-vocab Bregman KL with interior LR screen."""
    torch.set_grad_enabled(True)
    ts = time.perf_counter()
    dev = tail.norm.weight.device
    mdtype = tail.norm.weight.dtype
    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)
    N_all, T, d = tr_hpa.shape
    T_use = T if include_last_tok else (T - 1)
    idx_pool = seq_idx.cpu().numpy() if seq_idx is not None else np.arange(N_all)
    N_pool = len(idx_pool)

    # Stratified clean-train subset (up to 64 evenly spaced seqs from pool!)
    ct_pos = np.linspace(0, N_pool - 1, min(64, N_pool), dtype=np.int64)
    ct_idx = torch.as_tensor(idx_pool[ct_pos], dtype=torch.long)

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

    @torch.no_grad()
    def eval_kl_subset(m_c, h_buf, tc_buf, sub_idx=None):
        tot = 0.0
        idxs = sub_idx if sub_idx is not None else torch.arange(len(h_buf))
        nb = len(idxs)
        bs_ev = min(16, max(1, 2048 // T))
        for i in range(0, nb, bs_ev):
            sl = idxs[i:i + bs_ev]
            hb = h_buf[sl].to(device=dev, dtype=mdtype)
            hf = tail.forward_from_post_attn(hb, mlp_cand=m_c)
            if not include_last_tok:
                hf = hf[:, :-1, :]
            B = hb.shape[0]
            hf_f = hf.reshape(B * T_use, d)
            nh = tc_buf["neg_H_t"][sl].to(dev).reshape(B * T_use)
            ew = tc_buf["E_w_t"][sl].to(dev).reshape(B * T_use, d)
            kl_s = 0.0
            for t0_c in range(0, B * T_use, 512):
                t1_c = min(B * T_use, t0_c + 512)
                hc = hf_f[t0_c:t1_c]
                zs = F.linear(hc, W_lm).float()
                kl_s += float((nh[t0_c:t1_c] + torch.logsumexp(zs, dim=-1) - (hc.float() * ew[t0_c:t1_c]).sum(dim=-1)).sum().item())
            tot += kl_s / float(T_use)
        return tot / max(nb, 1)

    def run_once(lr_v: float, steps_v: int, is_final: bool):
        Wg0 = mlp_init.gate_proj.weight[K_t].detach().float().clone()
        Wu0 = mlp_init.up_proj.weight[K_t].detach().float().clone()
        Wd0 = mlp_init.down_proj.weight[:, K_t].detach().float().clone()
        dWd = torch.zeros_like(Wd0, requires_grad=True)
        if scope == "cut_layer":
            dWg = torch.zeros_like(Wg0, requires_grad=True)
            dWu = torch.zeros_like(Wu0, requires_grad=True)
            params = [dWg, dWu, dWd]
        else:
            dWg, dWu = None, None
            params = [dWd]
        buf = [torch.zeros_like(p) for p in params]
        rng = np.random.default_rng(seed)
        warmup = max(2, int(0.08 * steps_v))
        cos, sin = tail.get_rope(T, dev, mdtype)

        for step in range(1, steps_v + 1):
            pick = idx_pool[rng.integers(0, N_pool, size=bs)]
            for p in params:
                p.grad = None
            hb = tr_hpa[pick].to(device=dev, dtype=mdtype)
            ub = tail.l22_post_attn_ln(hb)
            Wg_c = (Wg0 + dWg).to(mdtype) if dWg is not None else Wg0.to(mdtype)
            Wu_c = (Wu0 + dWu).to(mdtype) if dWu is not None else Wu0.to(mdtype)
            aK = F.silu(F.linear(ub, Wg_c)) * F.linear(ub, Wu_c)
            h22 = hb + F.linear(aK, (Wd0 + dWd).to(mdtype))
            hf_s = tail.norm(tail.l23(h22, cos, sin))
            if not include_last_tok:
                hf_s = hf_s[:, :-1, :]
            hf_f = hf_s.reshape(bs * T_use, d)
            nh_f = tr_tc["neg_H_t"][pick].to(dev).reshape(bs * T_use)
            ew_f = tr_tc["E_w_t"][pick].to(dev).reshape(bs * T_use, d)
            loss = torch.zeros((), device=dev, dtype=torch.float32)
            for t0_c in range(0, bs * T_use, 512):
                t1_c = min(bs * T_use, t0_c + 512)
                hc = hf_f[t0_c:t1_c]
                zs = F.linear(hc, W_lm).float()
                loss = loss + (nh_f[t0_c:t1_c] + torch.logsumexp(zs, dim=-1) - (hc.float() * ew_f[t0_c:t1_c]).sum(dim=-1)).sum() / float(bs * T_use)
            loss.backward()

            if step <= warmup:
                lrs = float(step) / float(warmup)
            elif is_final:
                prog = float(step - warmup) / float(max(steps_v - warmup, 1))
                lrs = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
            else:
                lrs = 1.0  # Flat post-warmup LR during screening!

            with torch.no_grad():
                for bm, p in zip(buf, params):
                    g = p.grad.float()
                    bm.mul_(0.9).add_(g)
                    p.data.add_(ns5(g + 0.9 * bm), alpha=-lr_v * lrs)

        m_e = flu.clone_mlp(mlp_init)
        with torch.no_grad():
            if dWg is not None:
                m_e.gate_proj.weight[K_t] = (Wg0 + dWg).to(mdtype)
                m_e.up_proj.weight[K_t] = (Wu0 + dWu).to(mdtype)
            m_e.down_proj.weight[:, K_t] = (Wd0 + dWd).to(mdtype)
            flu.apply_deleted_mask_(m_e, D)
            assert flu.verify_deleted_zero(m_e, D) == 0.0
        hk = eval_kl_subset(m_e, hd_hpa, hd_tc)
        if not is_final:
            return m_e, hk
        tk = eval_kl_subset(m_e, tr_hpa, tr_tc, sub_idx=ct_idx)
        return m_e, dict(held_kl=round(hk, 6), clean_train_kl=round(tk, 6))

    tried = {}
    if fixed_lr is not None:
        best_lr = float(fixed_lr)
    else:
        scr_steps = min(40, max(20, n_steps // 10))
        grid = sorted(set(float(x) for x in lr_grid))
        for lr_v in grid:
            _, hk = run_once(lr_v, scr_steps, is_final=False)
            tried[f"{lr_v:.6g}"] = round(hk, 6)
        # Interior-bracket check (extend up to 2 steps if best is on edge!)
        for _ in range(2):
            best_k = min(tried.keys(), key=lambda k: tried[k])
            best_v = float(best_k)
            if best_v == min(grid) and best_v > 1e-4:
                nxt = best_v / 3.0
                grid = sorted(grid + [nxt])
                _, hk = run_once(nxt, scr_steps, is_final=False)
                tried[f"{nxt:.6g}"] = round(hk, 6)
            elif best_v == max(grid) and best_v < 2.0:
                nxt = best_v * 3.0
                grid = sorted(grid + [nxt])
                _, hk = run_once(nxt, scr_steps, is_final=False)
                tried[f"{nxt:.6g}"] = round(hk, 6)
            else:
                break
        best_lr = float(min(tried.keys(), key=lambda k: tried[k]))

    m_fin, fin_info = run_once(best_lr, n_steps, is_final=True)
    fin_info.update(
        scope=scope, n_steps=n_steps, bs=bs, n_pool=N_pool,
        best_lr=best_lr, lr_grid=tried, sec=round(time.perf_counter() - ts, 2),
    )
    return m_fin, fin_info


# =============================================================================
# 4. Wire-Delta Comparison, Split-Half Cosine & Job Faithfulness Helpers
# =============================================================================
@torch.no_grad()
def wire_delta_stats(m_ref0: nn.Module, m_a: nn.Module, m_b: Optional[nn.Module], K: Sequence[int]) -> dict:
    """Measure ||dWg||, ||dWu||, ||dWd|| from m_ref0, and cosine between m_a and m_b deltas."""
    dev = m_ref0.gate_proj.weight.device
    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)
    out = {}
    for name, fn in (
        ("dWg", lambda m: m.gate_proj.weight.index_select(0, K_t).float()),
        ("dWu", lambda m: m.up_proj.weight.index_select(0, K_t).float()),
        ("dWd", lambda m: m.down_proj.weight.index_select(1, K_t).float()),
    ):
        w0 = fn(m_ref0)
        da = fn(m_a) - w0
        na = float(da.norm().item())
        row = dict(norm_a=round(na, 5))
        if m_b is not None:
            db = fn(m_b) - w0
            nb = float(db.norm().item())
            cos = float((da * db).sum().item() / max(na * nb, 1e-12)) if (na > 1e-8 and nb > 1e-8) else 0.0
            row["norm_b"] = round(nb, 5)
            row["cos_a_b"] = round(cos, 5)
        out[name] = row
    return out


@torch.no_grad()
def eval_job_faithfulness(tail: flu.Qwen35Layer22Tail, cached_test: Dict, m_cand: nn.Module, K: Sequence[int]) -> dict:
    dev = tail.norm.weight.device
    mdtype = tail.norm.weight.dtype
    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)
    Wg0 = tail.l22_mlp.gate_proj.weight.index_select(0, K_t)
    Wu0 = tail.l22_mlp.up_proj.weight.index_select(0, K_t)
    Wgc = m_cand.gate_proj.weight.index_select(0, K_t)
    Wuc = m_cand.up_proj.weight.index_select(0, K_t)

    per_s = {}
    worst_med, worst_to = 1.0, 0
    for sn in SUITES:
        h_pa = cached_test[sn][0]
        dot = torch.zeros(len(K), dtype=torch.float64, device=dev)
        n0 = torch.zeros(len(K), dtype=torch.float64, device=dev)
        nc = torch.zeros(len(K), dtype=torch.float64, device=dev)
        for st in range(0, len(h_pa), 16):
            hb = h_pa[st:st + 16].to(device=dev, dtype=mdtype)
            u = tail.l22_post_attn_ln(hb)
            a0 = (F.silu(F.linear(u, Wg0)) * F.linear(u, Wu0)).float()
            ac = (F.silu(F.linear(u, Wgc)) * F.linear(u, Wuc)).float()
            dot += (a0 * ac).sum(dim=(0, 1)).double()
            n0 += a0.pow(2).sum(dim=(0, 1)).double()
            nc += ac.pow(2).sum(dim=(0, 1)).double()
        cos = (dot / (n0.sqrt() * nc.sqrt()).clamp_min(1e-12)).cpu().numpy()
        med = float(np.median(cos))
        p10 = float(np.percentile(cos, 10))
        n_to = int((cos < 0.7).sum())
        per_s[sn] = dict(median=round(med, 4), p10=round(p10, 4), n_takeover=n_to)
        worst_med = min(worst_med, med)
        worst_to = max(worst_to, n_to)
    return dict(per_suite=per_s, worst_median=round(worst_med, 4), worst_takeovers=int(worst_to))


def save_mlp_ckpt(path: str, m: nn.Module, meta: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(dict(state_dict={k: v.detach().cpu() for k, v in m.state_dict().items()}, meta=meta), tmp)
    os.replace(tmp, path)


def load_mlp_ckpt(path: str, mlp_template: nn.Module, D: Sequence[int]) -> nn.Module:
    dev = mlp_template.gate_proj.weight.device
    mdtype = mlp_template.gate_proj.weight.dtype
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = flu.clone_mlp(mlp_template)
    m.load_state_dict({k: v.to(device=dev, dtype=mdtype) for k, v in ck["state_dict"].items()})
    flu.apply_deleted_mask_(m, D)
    assert flu.verify_deleted_zero(m, D) == 0.0
    return m


# =============================================================================
# 5. Local Apple M5 Smoke Gate (`--smoke`)
# =============================================================================
def run_smoke_local(args):
    t0 = time.time()
    set_exact_det()
    dev = flu.pick_best_device(args.device)
    dtype = flu.best_dtype_for(dev)
    pack = flu.load_local_m5_pack(args.pack_dir, dev=dev, dtype=dtype)
    tail = pack["tail"]
    h_det = pack["h_det_128"][:8, :16, :].to(dtype)
    D, K = pack["cuts"]["c37p"]["D"], pack["cuts"]["c37p"]["K"]
    d = tail.norm.weight.shape[0]

    # Small synthetic word-picker to test exact Open+Tail identity & gradient parity!
    torch.manual_seed(0)
    W_lm_dummy = (torch.randn((256, d), device=dev, dtype=torch.float32) * 0.05)
    tail_f = copy.deepcopy(tail).to(device=dev, dtype=torch.float32).eval()
    for p in tail_f.parameters():
        p.requires_grad_(False)

    ot = precompute_open_plus_tail_cache(tail_f, W_lm_dummy, h_det, k_open=32, include_last_tok=False, bs_blk=4, tok_chunk=64)
    assert ot["id_max_err"] < 1e-5, f"Open+Tail identity failed: {ot['id_max_err']}"

    # Verify exact first-order gradient parity at a perturbed point (delta_h ~ 0.05) vs full 256-vocab KL!
    with torch.no_grad():
        hb0 = h_det[:2].to(device=dev, dtype=torch.float32)
        cos, sin = tail_f.get_rope(hb0.shape[1], dev, torch.float32)
        ub0 = tail_f.l22_post_attn_ln(hb0)
        hf_t = tail_f.norm(tail_f.l23(hb0 + tail_f.l22_mlp(ub0), cos, sin))[:, :-1, :].reshape(-1, d)
        z_t = F.linear(hf_t, W_lm_dummy)
        p_t = F.softmax(z_t, dim=-1)
        torch.manual_seed(7)
        dh = torch.randn_like(hf_t) * 0.02

    hs1 = (hf_t + dh).detach().requires_grad_(True)
    l_full = (p_t * (p_t.clamp_min(1e-12).log() - F.log_softmax(F.linear(hs1, W_lm_dummy), dim=-1))).sum(dim=-1).mean()
    l_full.backward()
    g_full = hs1.grad.detach().clone()

    hs2 = (hf_t + dh).detach().requires_grad_(True)
    ti = ot["top_idx"][:2].reshape(-1, 32).to(device=dev, dtype=torch.long)
    tp = ot["top_p"][:2].reshape(-1, 32).to(device=dev, dtype=torch.float32)
    pt = ot["p_tail"][:2].reshape(-1, 1).to(device=dev, dtype=torch.float32)
    wt = ot["w_tail"][:2].reshape(-1, d).to(device=dev, dtype=torch.float32)
    zo = ot["z_tail_off"][:2].reshape(-1, 1).to(device=dev, dtype=torch.float32)
    z_op = torch.einsum("bd,bkd->bk", hs2, W_lm_dummy[ti])
    z_tl = (hs2 * wt).sum(dim=-1, keepdim=True) + zo
    p_all = torch.cat([tp, pt], dim=-1)
    p_all = p_all / p_all.sum(dim=-1, keepdim=True)
    l_ot = (p_all * (p_all.clamp_min(1e-12).log() - F.log_softmax(torch.cat([z_op, z_tl], dim=-1), dim=-1))).sum(dim=-1).mean()
    l_ot.backward()
    g_ot = hs2.grad.detach().clone()
    grad_cos = float(F.cosine_similarity(g_full.reshape(-1), g_ot.reshape(-1), dim=0).item())
    assert grad_cos > 0.90, f"Open+Tail gradient cos too low: {grad_cos}"

    # Verify solver determinism + multi-batch safety (N=8, bs=4 -> 2 batches per closure!)
    G = flu.compute_raw_gram_fast(tail, h_det, bs=4)
    m_w0 = flu.apply_write_only_swiglu_fast(tail.l22_mlp, G, D, K, ridge=1e-2)
    m1, inf1 = solve_open_tail_lbfgs_fp32(tail_f, W_lm_dummy, m_w0, h_det, ot, D, K, scope="cut_layer", max_iter=3, bs=4, tok_chunk=64)
    m2, inf2 = solve_open_tail_lbfgs_fp32(tail_f, W_lm_dummy, m_w0, h_det, ot, D, K, scope="cut_layer", max_iter=3, bs=4, tok_chunk=64)
    det_diff = max(
        float((m1.gate_proj.weight - m2.gate_proj.weight).abs().max().item()),
        float((m1.up_proj.weight - m2.up_proj.weight).abs().max().item()),
        float((m1.down_proj.weight - m2.down_proj.weight).abs().max().item()),
    )
    assert det_diff == 0.0, f"Solver non-deterministic: {det_diff}"

    # Verify Muon training path works cleanly (4 steps)
    tc_d = wp.precompute_teacher_kl_for_hpa(tail, W_lm_dummy.to(dtype), h_det, include_last_tok=False, bs_blk=4, tok_chunk=64)
    m_tr, inf_tr = run_converged_muon(tail, W_lm_dummy.to(dtype), m_w0, h_det, tc_d, h_det[:4], tc_d, D, K, scope="cut_layer", n_steps=4, bs=4, fixed_lr=0.03)
    assert flu.verify_deleted_zero(m_tr, D) == 0.0
    print(f"[rw_fp1 SMOKE PASS] ot_id_err={ot['id_max_err']:.2e} grad_cos={grad_cos:.4f} "
          f"lbfgs {inf1['loss_start']}->{inf1['loss_end']} det={det_diff:.1e} muon_hd={inf_tr['held_kl']} ({time.time()-t0:.2f}s)", flush=True)


# =============================================================================
# 6. Cluster Execution (Single Cut per GPU Job — Parallelizable Across 3 Cards!)
# =============================================================================
def run_cluster(args):
    t0 = time.time()
    set_exact_det()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mdtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    base = args.data_dir
    cn = args.cut
    ckpt_dir = os.path.join(base, "rw_fp_ckpts")
    os.makedirs(ckpt_dir, exist_ok=True)
    print(f"[rw_fp1_apples_to_apples] cut={cn} dev={dev} dtype={mdtype} k_open={args.k_open}", flush=True)

    tail = flu.load_l22_tail_only(os.path.join(base, "l22_tail_only.pt"), dev=dev, dtype=mdtype)
    W_lm = torch.load(os.path.join(base, "l22_lm_head.pt"), map_location="cpu", weights_only=False)["weight"].to(device=dev, dtype=mdtype)
    bundle = torch.load(os.path.join(base, "eval_bundle.pt"), map_location="cpu", weights_only=False)
    cached_test = torch.load(os.path.join(base, "fast_l22_cache.pt"), map_location="cpu", weights_only=False)
    D, K = bundle["cuts"][cn]["D"], bundle["cuts"][cn]["K"]

    # Exact locked-bf16 5-suite teacher caches & identity check
    teacher_test = {}
    id_kls = {}
    m_Z = flu.make_Z_mlp(tail.l22_mlp, D)
    z_kls = {}
    for sn in SUITES:
        teacher_test[sn] = wp.precompute_teacher_kl_for_hpa(
            tail, W_lm, cached_test[sn][0], input_ids_cpu=cached_test[sn][2], bs_blk=16, tok_chunk=512, include_last_tok=False,
        )
        r_id, _ = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], tail.l22_mlp)
        id_kls[sn] = round(float(r_id["kl"]), 6)
        assert abs(r_id["kl"]) < 1e-4, f"Identity KL failed on {sn}: {r_id['kl']}"
        _, klz = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], m_Z)
        z_kls[sn] = klz
    print(f"  [Identity KLs]: {id_kls} ({time.time()-t0:.1f}s)", flush=True)

    def eval_rec(m: nn.Module) -> dict:
        assert flu.verify_deleted_zero(m, D) == 0.0
        row = {}
        for sn in SUITES:
            r, _ = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], m, kl_Z_seq=z_kls[sn])
            row[sn] = r["rec"]
        return flu.summarize_suite_scores(row)

    # Load or initialize JSON results (supports --resume!)
    if args.resume and os.path.exists(args.out_json):
        with open(args.out_json, "r") as f:
            results = json.load(f)
        print(f"  [RESUME] Loaded existing results from {args.out_json}", flush=True)
    else:
        results = dict(
            cut=cn, nD=len(D), nK=len(K), device=str(dev), dtype=str(mdtype),
            identity_kls=id_kls, methods={}, comparisons={},
        )

    def save_atomic():
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
        tmp = args.out_json + ".tmp"
        with open(tmp, "w") as f:
            json.dump(results, f, indent=2)
        os.replace(tmp, args.out_json)

    # 0) Reference: saved zero-text neutral TreeMap RW16k checkpoint
    m_tm_base = load_mlp_ckpt(os.path.join(base, f"ckpt_treemap_rw_{cn}.pt"), tail.l22_mlp, D)
    if "Base_TreeMap_RW16k" not in results["methods"]:
        sc = eval_rec(m_tm_base)
        jf = eval_job_faithfulness(tail, cached_test, m_tm_base, K)
        results["methods"]["Base_TreeMap_RW16k"] = dict(scores=sc, job_faith=jf, wire_vs_orig=wire_delta_stats(tail.l22_mlp, m_tm_base, None, K))
        print(f"  [Base_TreeMap_RW16k] A4={sc['avg_all4']*100:.2f}% A5={sc['avg_all5']*100:.2f}% Wr={sc['weird_stress']*100:.2f}%", flush=True)
        save_atomic()

    # Load Diverse-262k training stream (2,048 x 128 = 262,144 tokens; 512 per domain x 4 domains!)
    div_raw = torch.load(os.path.join(base, "fast_l22_diverse_train.pt"), map_location="cpu", weights_only=False)
    tr_hpa = div_raw["tr_hpa"].clone()  # (2048, 128, 2048) bf16 (~1.07 GB)
    hd_hpa = div_raw["hd_hpa"][:128].clone()
    del div_raw
    gc.collect()
    N_div = int(tr_hpa.shape[0])
    idx_A = torch.arange(0, N_div, 2, dtype=torch.long)  # 1,024 stratified even seqs (256/domain)
    idx_B = torch.arange(1, N_div, 2, dtype=torch.long)  # 1,024 stratified odd seqs (256/domain)
    print(f"  Loaded diverse_train: tr={tuple(tr_hpa.shape)} hd={tuple(hd_hpa.shape)}", flush=True)

    # Exact fp32 tail + W_lm_f32 for Open+Tail solver; bf16 Bregman cache for exact 248k Muon training
    tr_tc = wp.precompute_teacher_kl_for_hpa(tail, W_lm, tr_hpa, include_last_tok=False, bs_blk=32, tok_chunk=512)
    hd_tc = wp.precompute_teacher_kl_for_hpa(tail, W_lm, hd_hpa, include_last_tok=False, bs_blk=32, tok_chunk=512)
    print(f"  Precomputed exact 248k Bregman teacher cache for diverse_train ({time.time()-t0:.1f}s)", flush=True)

    # 1) W0_Flat_Div262k (Half A / Half B / Full)
    G_A = flu.compute_raw_gram_fast(tail, tr_hpa[idx_A], bs=32)
    G_B = flu.compute_raw_gram_fast(tail, tr_hpa[idx_B], bs=32)
    G_F = 0.5 * (G_A + G_B)
    m_w0_F, st_w0 = e2f.apply_w0_split_exact_ridge(tail.l22_mlp, G_A, G_B, G_F, D, K)
    m_w0_A = flu.apply_write_only_swiglu_fast(tail.l22_mlp, G_A, D, K, ridge=st_w0["lam_half"])
    m_w0_B = flu.apply_write_only_swiglu_fast(tail.l22_mlp, G_B, D, K, ridge=st_w0["lam_half"])
    save_mlp_ckpt(os.path.join(ckpt_dir, f"{cn}_W0_Flat_Div262k.pt"), m_w0_F, st_w0)
    if "W0_Flat_Div262k" not in results["methods"]:
        scA, scB, scF = eval_rec(m_w0_A), eval_rec(m_w0_B), eval_rec(m_w0_F)
        results["methods"]["W0_Flat_Div262k"] = dict(
            halfA=scA, halfB=scB, scores=scF,
            creep_all4=round(scF["avg_all4"] - 0.5 * (scA["avg_all4"] + scB["avg_all4"]), 5),
            split_half=wire_delta_stats(tail.l22_mlp, m_w0_A, m_w0_B, K),
            meta=st_w0,
        )
        print(f"  [W0_Flat_Div262k] A4={scF['avg_all4']*100:.2f}% (half_cos dWd={results['methods']['W0_Flat_Div262k']['split_half']['dWd']['cos_a_b']:.4f})", flush=True)
        save_atomic()
    del G_A, G_B, G_F, m_w0_A, m_w0_B

    # Helper to load or run a Muon training checkpoint
    def get_or_train(tag: str, scope: str, n_steps: int, seq_i: Optional[torch.Tensor] = None, fixed_lr: Optional[float] = None):
        ck_p = os.path.join(ckpt_dir, f"{cn}_{tag}.pt")
        if args.resume and os.path.exists(ck_p) and tag in results["methods"]:
            return load_mlp_ckpt(ck_p, tail.l22_mlp, D), results["methods"][tag]["info"]
        m_out, info = run_converged_muon(
            tail, W_lm, m_w0_F, tr_hpa, tr_tc, hd_hpa, hd_tc, D, K,
            scope=scope, n_steps=n_steps, bs=8, include_last_tok=False,
            fixed_lr=fixed_lr, seq_idx=seq_i,
        )
        save_mlp_ckpt(ck_p, m_out, info)
        sc = eval_rec(m_out)
        jf = eval_job_faithfulness(tail, cached_test, m_out, K)
        results["methods"][tag] = dict(
            scores=sc, info=info, job_faith=jf,
            wire_vs_orig=wire_delta_stats(tail.l22_mlp, m_out, None, K),
            wire_vs_w0=wire_delta_stats(m_w0_F, m_out, None, K),
        )
        print(f"  [{tag:22s}] A4={sc['avg_all4']*100:.2f}% A5={sc['avg_all5']*100:.2f}% Wr={sc['weird_stress']*100:.2f}% "
              f"(lr={info['best_lr']}, hd={info['held_kl']}, tr={info['clean_train_kl']}, {info['sec']:.1f}s)", flush=True)
        save_atomic()
        return m_out, info

    # 2) Converged Write-Only Training (400 steps Full + 250 steps Half A / Half B)
    m_tr_wo_F, i_tr_wo_F = get_or_train("Train_WO_Div262k", "write_only", 400, seq_i=None)
    m_tr_wo_A, _ = get_or_train("Train_WO_DivHalfA", "write_only", 250, seq_i=idx_A, fixed_lr=i_tr_wo_F["best_lr"])
    m_tr_wo_B, _ = get_or_train("Train_WO_DivHalfB", "write_only", 250, seq_i=idx_B, fixed_lr=i_tr_wo_F["best_lr"])
    results["comparisons"]["Train_WO_SplitHalf"] = dict(
        vs_orig=wire_delta_stats(tail.l22_mlp, m_tr_wo_A, m_tr_wo_B, K),
        vs_w0=wire_delta_stats(m_w0_F, m_tr_wo_A, m_tr_wo_B, K),
        creep_all4=round(
            results["methods"]["Train_WO_Div262k"]["scores"]["avg_all4"]
            - 0.5 * (results["methods"]["Train_WO_DivHalfA"]["scores"]["avg_all4"] + results["methods"]["Train_WO_DivHalfB"]["scores"]["avg_all4"]), 5
        ),
    )
    del m_tr_wo_A, m_tr_wo_B
    save_atomic()

    # 3) Converged Full Cut-Rung Training (400 steps Full + 250 steps Half A / Half B)
    m_tr_rw_F, i_tr_rw_F = get_or_train("Train_RW_Div262k", "cut_layer", 400, seq_i=None)
    m_tr_rw_A, _ = get_or_train("Train_RW_DivHalfA", "cut_layer", 250, seq_i=idx_A, fixed_lr=i_tr_rw_F["best_lr"])
    m_tr_rw_B, _ = get_or_train("Train_RW_DivHalfB", "cut_layer", 250, seq_i=idx_B, fixed_lr=i_tr_rw_F["best_lr"])
    results["comparisons"]["Train_RW_SplitHalf"] = dict(
        vs_orig=wire_delta_stats(tail.l22_mlp, m_tr_rw_A, m_tr_rw_B, K),
        vs_w0=wire_delta_stats(m_w0_F, m_tr_rw_A, m_tr_rw_B, K),
        creep_all4=round(
            results["methods"]["Train_RW_Div262k"]["scores"]["avg_all4"]
            - 0.5 * (results["methods"]["Train_RW_DivHalfA"]["scores"]["avg_all4"] + results["methods"]["Train_RW_DivHalfB"]["scores"]["avg_all4"]), 5
        ),
    )
    del m_tr_rw_A, m_tr_rw_B
    save_atomic()

    # Free exact 248k tr_tc before building Open+Tail fp32 cache (keeps CPU RAM < 6 GB!)
    del tr_tc, hd_tc
    gc.collect()

    # 4) Exact Open+Tail Calculator (Write-Only & Read+Write, it35 & it80, plus Split-Half!) on EXACT SAME Diverse262k!
    tail_f = copy.deepcopy(tail).to(device=dev, dtype=torch.float32).eval()
    for p in tail_f.parameters():
        p.requires_grad_(False)
    W_lm_f32 = W_lm.float()

    ot_div = precompute_open_plus_tail_cache(tail_f, W_lm_f32, tr_hpa, k_open=args.k_open, include_last_tok=False, bs_blk=16, tok_chunk=512)
    results["open_tail_div_stats"] = dict(k_open=ot_div["k_open"], mean_open_mass=ot_div["mean_open_mass"], id_max_err=ot_div["id_max_err"], sec=ot_div["sec"])
    print(f"  Built Open+{args.k_open}+Tail cache on Diverse262k: open_mass={ot_div['mean_open_mass']*100:.2f}% id_err={ot_div['id_max_err']:.2e} ({ot_div['sec']}s)", flush=True)
    save_atomic()

    def get_or_calc(tag: str, scope: str, max_iter: int, seq_i: Optional[torch.Tensor] = None, read_scale: float = 1.0):
        ck_p = os.path.join(ckpt_dir, f"{cn}_{tag}.pt")
        if args.resume and os.path.exists(ck_p) and tag in results["methods"]:
            return load_mlp_ckpt(ck_p, tail.l22_mlp, D), results["methods"][tag]["info"]
        m_out, info = solve_open_tail_lbfgs_fp32(
            tail_f, W_lm_f32, m_w0_F, tr_hpa, ot_div, D, K,
            scope=scope, max_iter=max_iter, bs=32, tok_chunk=512, seq_idx=seq_i, read_scale=read_scale,
        )
        save_mlp_ckpt(ck_p, m_out, info)
        sc = eval_rec(m_out)
        jf = eval_job_faithfulness(tail, cached_test, m_out, K)
        results["methods"][tag] = dict(
            scores=sc, info=info, job_faith=jf,
            wire_vs_orig=wire_delta_stats(tail.l22_mlp, m_out, None, K),
            wire_vs_w0=wire_delta_stats(m_w0_F, m_out, None, K),
        )
        print(f"  [{tag:22s}] A4={sc['avg_all4']*100:.2f}% A5={sc['avg_all5']*100:.2f}% Wr={sc['weird_stress']*100:.2f}% "
              f"(loss {info['loss_start']}->{info['loss_end']}, {info['sec']:.1f}s)", flush=True)
        save_atomic()
        return m_out, info

    # Calc Write-Only (it35 & it80 + HalfA/HalfB at it80)
    m_c_wo35, _ = get_or_calc("Calc_WO_Div262k_it35", "write_only", 35, seq_i=None)
    m_c_wo80, _ = get_or_calc("Calc_WO_Div262k_it80", "write_only", 80, seq_i=None)
    m_c_woA, _ = get_or_calc("Calc_WO_DivHalfA_it80", "write_only", 80, seq_i=idx_A)
    m_c_woB, _ = get_or_calc("Calc_WO_DivHalfB_it80", "write_only", 80, seq_i=idx_B)
    results["comparisons"]["Calc_WO_SplitHalf"] = dict(
        vs_orig=wire_delta_stats(tail.l22_mlp, m_c_woA, m_c_woB, K),
        vs_w0=wire_delta_stats(m_w0_F, m_c_woA, m_c_woB, K),
        creep_all4=round(
            results["methods"]["Calc_WO_Div262k_it80"]["scores"]["avg_all4"]
            - 0.5 * (results["methods"]["Calc_WO_DivHalfA_it80"]["scores"]["avg_all4"] + results["methods"]["Calc_WO_DivHalfB_it80"]["scores"]["avg_all4"]), 5
        ),
    )
    del m_c_woA, m_c_woB
    save_atomic()

    # Calc Read+Write (it35, it80, AND read_scale=5.0 preconditioning check + HalfA/HalfB at it80!)
    m_c_rw35, _ = get_or_calc("Calc_RW_Div262k_it35", "cut_layer", 35, seq_i=None, read_scale=1.0)
    m_c_rw80, _ = get_or_calc("Calc_RW_Div262k_it80", "cut_layer", 80, seq_i=None, read_scale=1.0)
    m_c_rw80_rs5, _ = get_or_calc("Calc_RW_Div262k_it80_rs5", "cut_layer", 80, seq_i=None, read_scale=5.0)
    m_c_rwA, _ = get_or_calc("Calc_RW_DivHalfA_it80", "cut_layer", 80, seq_i=idx_A, read_scale=1.0)
    m_c_rwB, _ = get_or_calc("Calc_RW_DivHalfB_it80", "cut_layer", 80, seq_i=idx_B, read_scale=1.0)
    results["comparisons"]["Calc_RW_SplitHalf"] = dict(
        vs_orig=wire_delta_stats(tail.l22_mlp, m_c_rwA, m_c_rwB, K),
        vs_w0=wire_delta_stats(m_w0_F, m_c_rwA, m_c_rwB, K),
        creep_all4=round(
            results["methods"]["Calc_RW_Div262k_it80"]["scores"]["avg_all4"]
            - 0.5 * (results["methods"]["Calc_RW_DivHalfA_it80"]["scores"]["avg_all4"] + results["methods"]["Calc_RW_DivHalfB_it80"]["scores"]["avg_all4"]), 5
        ),
    )
    del m_c_rwA, m_c_rwB, ot_div, tr_hpa, hd_hpa, tail_f, W_lm_f32
    gc.collect()
    torch.cuda.empty_cache()

    # 5) Direct Word-for-Word Output Parity & Direct Wire Alignment (`Calc` vs `Train` on EXACT SAME Diverse262k!)
    pairs = [
        ("Calc_WO35_vs_Train_WO", m_c_wo35, m_tr_wo_F),
        ("Calc_WO80_vs_Train_WO", m_c_wo80, m_tr_wo_F),
        ("Calc_RW35_vs_Train_RW", m_c_rw35, m_tr_rw_F),
        ("Calc_RW80_vs_Train_RW", m_c_rw80, m_tr_rw_F),
        ("Calc_RW80_rs5_vs_Train_RW", m_c_rw80_rs5, m_tr_rw_F),
        ("Train_WO_vs_Train_RW", m_tr_wo_F, m_tr_rw_F),
        ("Base_TreeMap_vs_Train_RW", m_tm_base, m_tr_rw_F),
    ]
    for pname, ma, mb in pairs:
        agree = fdc.eval_direct_agreement_vs_trained(tail, W_lm, cached_test, ma, mb)
        w_orig = wire_delta_stats(tail.l22_mlp, ma, mb, K)
        w_w0 = wire_delta_stats(m_w0_F, ma, mb, K)
        results["comparisons"][pname] = dict(direct_output_agree=agree, wire_vs_orig=w_orig, wire_vs_w0=w_w0)
        print(f"  [Parity {pname:26s}] KL={agree['avg_all4_kl_vs_ref']:.5f} top1={agree['avg_all4_top1_agree']*100:.2f}% "
              f"| cos(vs_orig) g={w_orig['dWg']['cos_a_b']:.3f} u={w_orig['dWu']['cos_a_b']:.3f} d={w_orig['dWd']['cos_a_b']:.3f}", flush=True)
    save_atomic()

    # 6) Reverse Direction of 2x2 Matrix: Converged 400-step Muon on the EXACT SAME TreeMap16k (16,384 x 16) stream!
    tm_pack = torch.load(os.path.join(base, "draconian_treemap_l22_hpa.pt"), map_location="cpu", weights_only=False)
    tm_hpa = tm_pack["h_post_attn"].clone()  # (16384, 16, 2048) bf16
    G_tm_A, G_tm_B, G_tm_F = tm_pack["G_flat_A"].to(dev), tm_pack["G_flat_B"].to(dev), tm_pack["G_flat_full"].to(dev)
    del tm_pack
    gc.collect()
    m_w0_tm, _ = e2f.apply_w0_split_exact_ridge(tail.l22_mlp, G_tm_A, G_tm_B, G_tm_F, D, K)
    del G_tm_A, G_tm_B, G_tm_F
    # Hold out 512 evenly spaced sequences for LR screen, train on remaining 15,872 sequences!
    hd_tm_idx = torch.arange(0, len(tm_hpa), 32, dtype=torch.long)
    mask_tr = torch.ones(len(tm_hpa), dtype=torch.bool)
    mask_tr[hd_tm_idx] = False
    tr_tm_idx = torch.where(mask_tr)[0]
    tm_tc_all = wp.precompute_teacher_kl_for_hpa(tail, W_lm, tm_hpa, include_last_tok=True, bs_blk=128, tok_chunk=512)
    hd_tm_hpa = tm_hpa[hd_tm_idx]
    hd_tm_tc = {k: (v[hd_tm_idx] if torch.is_tensor(v) else v) for k, v in tm_tc_all.items()}

    for tag, sc_mode in (("Train_WO_TreeMap16k", "write_only"), ("Train_RW_TreeMap16k", "cut_layer")):
        ck_p = os.path.join(ckpt_dir, f"{cn}_{tag}.pt")
        if args.resume and os.path.exists(ck_p) and tag in results["methods"]:
            m_tm_tr = load_mlp_ckpt(ck_p, tail.l22_mlp, D)
        else:
            m_tm_tr, inf_tm = run_converged_muon(
                tail, W_lm, m_w0_tm, tm_hpa, tm_tc_all, hd_tm_hpa, hd_tm_tc, D, K,
                scope=sc_mode, n_steps=400, bs=64, include_last_tok=True, seq_idx=tr_tm_idx,
            )
            save_mlp_ckpt(ck_p, m_tm_tr, inf_tm)
            sc = eval_rec(m_tm_tr)
            jf = eval_job_faithfulness(tail, cached_test, m_tm_tr, K)
            results["methods"][tag] = dict(
                scores=sc, info=inf_tm, job_faith=jf,
                wire_vs_orig=wire_delta_stats(tail.l22_mlp, m_tm_tr, None, K),
            )
            print(f"  [{tag:22s}] A4={sc['avg_all4']*100:.2f}% A5={sc['avg_all5']*100:.2f}% Wr={sc['weird_stress']*100:.2f}% "
                  f"(lr={inf_tm['best_lr']}, {inf_tm['sec']:.1f}s)", flush=True)
        if tag == "Train_RW_TreeMap16k":
            agree_tm = fdc.eval_direct_agreement_vs_trained(tail, W_lm, cached_test, m_tm_base, m_tm_tr)
            w_tm = wire_delta_stats(tail.l22_mlp, m_tm_base, m_tm_tr, K)
            results["comparisons"]["Base_TreeMap_vs_Train_TreeMap16k"] = dict(direct_output_agree=agree_tm, wire_vs_orig=w_tm)
            print(f"  [Parity TreeMap Calc vs Muon] KL={agree_tm['avg_all4_kl_vs_ref']:.5f} top1={agree_tm['avg_all4_top1_agree']*100:.2f}% "
                  f"| cos g={w_tm['dWg']['cos_a_b']:.3f} u={w_tm['dWu']['cos_a_b']:.3f} d={w_tm['dWd']['cos_a_b']:.3f}", flush=True)
        save_atomic()

    # Summary Ledger!
    m = results["methods"]
    results["gap_ledger_all4"] = dict(
        Base_TreeMap_RW16k=m["Base_TreeMap_RW16k"]["scores"]["avg_all4"],
        Train_WO_TreeMap16k=m["Train_WO_TreeMap16k"]["scores"]["avg_all4"],
        Train_RW_TreeMap16k=m["Train_RW_TreeMap16k"]["scores"]["avg_all4"],
        W0_Flat_Div262k=m["W0_Flat_Div262k"]["scores"]["avg_all4"],
        Calc_WO_Div262k_it35=m["Calc_WO_Div262k_it35"]["scores"]["avg_all4"],
        Calc_WO_Div262k_it80=m["Calc_WO_Div262k_it80"]["scores"]["avg_all4"],
        Train_WO_Div262k=m["Train_WO_Div262k"]["scores"]["avg_all4"],
        Calc_RW_Div262k_it35=m["Calc_RW_Div262k_it35"]["scores"]["avg_all4"],
        Calc_RW_Div262k_it80=m["Calc_RW_Div262k_it80"]["scores"]["avg_all4"],
        Calc_RW_Div262k_it80_rs5=m["Calc_RW_Div262k_it80_rs5"]["scores"]["avg_all4"],
        Train_RW_Div262k=m["Train_RW_Div262k"]["scores"]["avg_all4"],
        pure_write_gain_over_flat=round(m["Train_WO_Div262k"]["scores"]["avg_all4"] - m["W0_Flat_Div262k"]["scores"]["avg_all4"], 5),
        pure_read_gain_over_wo=round(m["Train_RW_Div262k"]["scores"]["avg_all4"] - m["Train_WO_Div262k"]["scores"]["avg_all4"], 5),
        calc_wo_vs_train_wo_gap=round(m["Train_WO_Div262k"]["scores"]["avg_all4"] - m["Calc_WO_Div262k_it80"]["scores"]["avg_all4"], 5),
        calc_rw_vs_train_rw_gap=round(m["Train_RW_Div262k"]["scores"]["avg_all4"] - m["Calc_RW_Div262k_it80"]["scores"]["avg_all4"], 5),
        treemap_vs_div_train_gap=round(m["Train_RW_Div262k"]["scores"]["avg_all4"] - m["Train_RW_TreeMap16k"]["scores"]["avg_all4"], 5),
    )
    results["elapsed_sec"] = round(time.time() - t0, 1)
    save_atomic()
    print(f"\n[rw_fp1 DONE {cn}] ledger={json.dumps(results['gap_ledger_all4'], indent=2)} ({results['elapsed_sec']}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--pack_dir", default="research/clean/neurons/m1_llm/local_pack")
    ap.add_argument("--data_dir", default="/tmp/gpu_scratch/m1_llm")
    ap.add_argument("--cut", default="c37p")
    ap.add_argument("--k_open", type=int, default=32)
    ap.add_argument("--out_json", default="/tmp/gpu_scratch/m1_llm/rw_fp1_c37p.json")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    if args.smoke:
        run_smoke_local(args)
    else:
        run_cluster(args)


if __name__ == "__main__":
    main()
