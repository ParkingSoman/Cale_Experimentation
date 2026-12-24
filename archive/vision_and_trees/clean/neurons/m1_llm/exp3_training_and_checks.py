"""Stage 3: Converged Non-Memorizing Training Yardsticks, Check 1 (Seen Prose vs Unseen Code/Math/Foreign),
and Check 2 (Config-First Selective Capability Dialing & Priority-Weight Audit) on Qwen3.5-2B (Layer 22).

Strict scientific hygiene:
  - Exact full-248,320-vocab KL loss (zero top-k truncation).
  - Exact deleted-neuron zero-masking (`0.0`) re-enforced after EVERY optimizer step and asserted before eval.
  - Per-start held-selected optimal LR with automatic interior-bracket extension (zero hot-LR sabotage!).
  - Muon-style Newton-Schulz spectral step scaling on 2D weight matrices (`gate_proj, up_proj, down_proj`),
    linear warmup, cosine schedule, EMA shadow (`0.995`), and `clean_train_kl` vs `held_kl` audit!
  - Strictly separated wire scopes: `FreeW` (`down_proj[:, K]`), `FreeCutLayer` (`layers[22].mlp[K]`),
    and `FreeLocalPlusHead` (`layers[22].mlp[K] + layers[23] + lm_head`).
"""
import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm_common as lc  # noqa: E402
from exp2_unified_solver import (  # noqa: E402
    solve_unified_swiglu_lbfgs_gpu,
    summarize_suite_scores,
    unpack_sym_triu,
)

torch.set_grad_enabled(True)

SUITES = ("prose", "code", "math", "foreign_struct", "weird_stress")
CUTS = ("c2p", "c12p", "c37p", "c50p", "c75p")


# =============================================================================
# 1. Newton-Schulz Spectral Muon Optimizer (2D Matrices) + AdamW Fallback
# =============================================================================
def newton_schulz_5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Fast 5-step Newton-Schulz orthogonalization for Muon spectral updates (2D tensors)."""
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16() if (G.is_cuda and torch.cuda.is_bf16_supported()) else G.float()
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
    # Match RMS scale ~ sqrt(max(m, n)) * standard Muon scaling (normalized by sqrt(m*n))
    scale = math.sqrt(max(G.shape[0], G.shape[1]) / min(G.shape[0], G.shape[1]))
    return (X.float() * (scale / math.sqrt(max(G.shape[0], G.shape[1]))))


class SpectralMuonAdamW:
    """Clean Muon (for 2D weight deltas) + AdamW (for 1D/non-2D params) with momentum."""

    def __init__(self, params, lr: float = 3e-3, momentum: float = 0.90, weight_decay: float = 0.0):
        self.params = list(params)
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.buf = {}
        self.v = {}
        self.t = 0

    @torch.no_grad()
    def step(self, lr_scale: float = 1.0):
        self.t += 1
        eff_lr = self.lr * lr_scale
        for p in self.params:
            if p.grad is None:
                continue
            g = p.grad.float()
            pid = id(p)
            if p.ndim == 2 and min(p.shape) >= 8:
                if pid not in self.buf:
                    self.buf[pid] = torch.zeros_like(g)
                m = self.buf[pid]
                m.mul_(self.momentum).add_(g)
                upd = newton_schulz_5(g + self.momentum * m)
                if self.weight_decay > 0.0:
                    p.data.mul_(1.0 - eff_lr * self.weight_decay)
                p.data.add_(upd.to(p.dtype), alpha=-eff_lr)
            else:
                if pid not in self.buf:
                    self.buf[pid] = torch.zeros_like(g)
                    self.v[pid] = torch.zeros_like(g)
                m, v = self.buf[pid], self.v[pid]
                m.mul_(0.9).add_(g, alpha=0.1)
                v.mul_(0.999).addcmul_(g, g, value=0.001)
                mh = m / (1.0 - 0.9 ** self.t)
                vh = v / (1.0 - 0.999 ** self.t)
                # P0-3: Scale 1D params (RMSNorm/biases) down to match 2D Muon's ~1/sqrt(m*n) per-entry RMS!
                p.data.add_(mh / (vh.sqrt() + 1e-8), alpha=-eff_lr * 0.005)


# =============================================================================
# 2. Fast Cached-Trunk Full-Vocab KL Training Engine (Layer 22 / Local+Head)
# =============================================================================
def train_from_layer22_cached(
    text_model,
    lm_head,
    mlp_init,
    tr_hpa: torch.Tensor,
    tr_hfin: torch.Tensor,
    hd_hpa: torch.Tensor,
    hd_hfin: torch.Tensor,
    hd_ids: torch.Tensor,
    D,
    K,
    layer_idx: int,
    scope: str = "cut_layer",  # "write_only" | "cut_layer" | "local_plus_head"
    lr: float = 3e-3,
    n_steps: int = 600,
    bs: int = 8,
    ema_decay: float = 0.98,
    eval_steps=None,
    eval_callback=None,
    seed: int = 1234,
    tr_teacher=None,  # Optional (tr_neg_H, tr_Ew) for zero-approx fast exact KL!
    hd_teacher=None,  # Optional (hd_neg_H, hd_Ew)
    eval_raw_for_select: bool = False,
):
    """Train specified wires from cached Layer-22 `h_post_attn` using EXACT full-vocab KL loss."""
    torch.set_grad_enabled(True)
    blk_cut = text_model.layers[layer_idx]
    blk_next = text_model.layers[layer_idx + 1]
    dev = blk_cut.mlp.gate_proj.weight.device
    mdtype = blk_cut.mlp.gate_proj.weight.dtype
    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)
    D_t = torch.as_tensor(D, dtype=torch.long, device=dev)

    N_tr, T, _ = tr_hpa.shape
    text_pos, pos_emb, masks = lc.make_qwen35_pos_and_masks(text_model, bs, T, mdtype, dev=dev)

    # Editable delta parameters in float32 (kept cleanly zero on deleted D!)
    Wg0 = mlp_init.gate_proj.weight[K_t].detach().float().clone()
    Wu0 = mlp_init.up_proj.weight[K_t].detach().float().clone()
    Wd0 = mlp_init.down_proj.weight[:, K_t].detach().float().clone()

    dWd = torch.zeros_like(Wd0, requires_grad=True)
    opt_params = [dWd]
    if scope in ("cut_layer", "local_plus_head"):
        dWg = torch.zeros_like(Wg0, requires_grad=True)
        dWu = torch.zeros_like(Wu0, requires_grad=True)
        opt_params = [dWg, dWu, dWd]
    else:
        dWg = dWu = None

    # Optional Layer 23 + final norm editable copies for `local_plus_l23` (fits easily even on 8 GB GPUs!)
    blk23_edit = None
    head_edit = None
    norm_edit = None
    if scope == "local_plus_head":
        blk23_edit = copy.deepcopy(blk_next).to(device=dev, dtype=torch.float32).train()
        norm_edit = copy.deepcopy(text_model.norm).to(device=dev, dtype=torch.float32).train()
        head_edit = lm_head  # keep 508M-param tied lm_head frozen to prevent memorization & 8GB OOM!
        for mod in (blk23_edit, norm_edit):
            for p in mod.parameters():
                p.requires_grad_(True)
                opt_params.append(p)

    opt = SpectralMuonAdamW(opt_params, lr=lr, momentum=0.90, weight_decay=0.0)
    ema_state = [p.detach().clone() for p in opt_params]
    rng = np.random.default_rng(seed)

    def build_current_modules(use_ema: bool = False):
        src = ema_state if use_ema else [p.detach() for p in opt_params]
        m = lc.clone_mlp(mlp_init, dev=dev)
        with torch.no_grad():
            if scope == "write_only":
                m.down_proj.weight[:, K_t] = (Wd0 + src[0]).to(mdtype)
            else:
                m.gate_proj.weight[K_t] = (Wg0 + src[0]).to(mdtype)
                m.up_proj.weight[K_t] = (Wu0 + src[1]).to(mdtype)
                m.down_proj.weight[:, K_t] = (Wd0 + src[2]).to(mdtype)
            lc.apply_deleted_mask_mlp_(m, D)
        assert lc.verify_deleted_zero_mlp(m, D) == 0.0
        return m

    @torch.no_grad()
    def eval_kl_on_cached(hpa_c, hfin_c, teacher_c=None, use_ema=True, n_max=None, stratified_4=False):
        n_tot = len(hpa_c)
        if n_max is not None and n_max < n_tot:
            if stratified_4 and (n_tot % 4 == 0):
                # P0-5: Stratified equal per-domain slice across [Prose | Code | Math | Foreign]!
                q = n_tot // 4
                per_q = max(1, n_max // 4)
                eval_idx = np.concatenate([np.arange(k * q, k * q + per_q) for k in range(4)])
            else:
                eval_idx = np.linspace(0, n_tot - 1, num=n_max, dtype=np.int64)
        else:
            eval_idx = np.arange(n_tot, dtype=np.int64)

        m_c = build_current_modules(use_ema=use_ema)
        # P0-3: Swap EMA weights into Layer-23 & norm whenever evaluating use_ema=True!
        saved_l23_raw = None
        if scope == "local_plus_head" and use_ema:
            saved_l23_raw = [p.detach().clone() for p in opt_params[3:]]
            for p, e in zip(opt_params[3:], ema_state[3:]):
                p.copy_(e)
        small_gpu = dev.type == "cuda" and (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) < 14.0)
        ev_bs = (min(bs, 4) if teacher_c is not None else min(bs, 2)) if small_gpu else bs
        tot_kl, cnt = 0.0, 0
        try:
            for i in range(0, len(eval_idx), ev_bs):
                sl_idx = eval_idx[i:i + ev_bs]
                hb = hpa_c[sl_idx].to(device=dev, dtype=mdtype)
                B = hb.shape[0]
                tp, pe, ms = (text_pos, pos_emb, masks) if B == bs else lc.make_qwen35_pos_and_masks(text_model, B, T, mdtype, dev=dev)
                u = blk_cut.post_attention_layernorm(hb)
                h = hb + m_c(u)
                if scope == "local_plus_head":
                    h_n = blk23_edit(h.float(), position_embeddings=(pe[0].float(), pe[1].float()), attention_mask=ms[text_model.config.layer_types[layer_idx + 1]], position_ids=tp, use_cache=False)
                    hf_s = norm_edit(h_n)[:, :-1, :].to(mdtype)
                else:
                    h_n = blk_next(h, position_embeddings=pe, attention_mask=ms[text_model.config.layer_types[layer_idx + 1]], position_ids=tp, use_cache=False)
                    hf_s = text_model.norm(h_n)[:, :-1, :].to(mdtype)
                z_s = (head_edit if scope == "local_plus_head" else lm_head)(hf_s).float()
                if teacher_c is not None:
                    nh_b = teacher_c[0][sl_idx].to(dev)
                    ew_b = teacher_c[1][sl_idx].to(dev)
                    kl_b = (nh_b + torch.logsumexp(z_s, dim=-1) - (hf_s.float() * ew_b).sum(dim=-1)).mean()
                    del z_s, nh_b, ew_b
                else:
                    hf_t = hfin_c[sl_idx].to(device=dev, dtype=mdtype)
                    z_t = lm_head(hf_t[:, :-1, :]).float()
                    lpt = F.log_softmax(z_t, dim=-1)
                    lps = F.log_softmax(z_s, dim=-1)
                    kl_b = (lpt.exp() * (lpt - lps)).sum(dim=-1).mean()
                    del z_t, z_s, lpt, lps
                tot_kl += float(kl_b.item()) * B
                cnt += B
        finally:
            if saved_l23_raw is not None:
                for p, raw_p in zip(opt_params[3:], saved_l23_raw):
                    p.copy_(raw_p)
        del m_c
        return tot_kl / max(cnt, 1)

    eval_set = set(eval_steps) if eval_steps is not None else set()
    trajs = {}
    if 0 in eval_set and eval_callback is not None:
        trajs["0"] = eval_callback(build_current_modules(use_ema=False))

    warmup = max(1, int(0.08 * n_steps))
    best_hd_kl = eval_kl_on_cached(hd_hpa, hd_hfin, teacher_c=hd_teacher, use_ema=False)
    best_ema_snap = [p.detach().clone() for p in opt_params]
    best_step = 0

    small_vram = (dev.type == "cuda") and (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) < 14.0)
    mb = (min(bs, 4) if (tr_teacher is not None and scope != "local_plus_head") else min(bs, 2)) if small_vram else bs
    tp_mb, pe_mb, ms_mb = (text_pos, pos_emb, masks) if mb == bs else lc.make_qwen35_pos_and_masks(text_model, mb, T, mdtype, dev=dev)

    for step in range(1, n_steps + 1):
        idx = rng.integers(0, N_tr, size=bs)
        for p in opt_params:
            p.grad = None

        for j0 in range(0, bs, mb):
            j_idx = idx[j0:j0 + mb]
            hb = tr_hpa[j_idx].to(device=dev, dtype=mdtype)
            cur_b = len(j_idx)
            tp_c, pe_c, ms_c = (tp_mb, pe_mb, ms_mb) if cur_b == mb else lc.make_qwen35_pos_and_masks(text_model, cur_b, T, mdtype, dev=dev)

            u = blk_cut.post_attention_layernorm(hb)
            if scope == "write_only":
                aK = F.silu(F.linear(u, Wg0.to(mdtype))) * F.linear(u, Wu0.to(mdtype))
            else:
                aK = F.silu(F.linear(u, (Wg0 + dWg).to(mdtype))) * F.linear(u, (Wu0 + dWu).to(mdtype))
            h = hb + F.linear(aK, (Wd0 + dWd).to(mdtype))

            if scope == "local_plus_head":
                h_n = blk23_edit(
                    h.float(),
                    position_embeddings=(pe_c[0].float(), pe_c[1].float()),
                    attention_mask=ms_c[text_model.config.layer_types[layer_idx + 1]],
                    position_ids=tp_c,
                    use_cache=False,
                )
                hf_s = norm_edit(h_n)[:, :-1, :].to(mdtype)
                z_s = head_edit(hf_s).float()
            else:
                h_n = blk_next(
                    h,
                    position_embeddings=pe_c,
                    attention_mask=ms_c[text_model.config.layer_types[layer_idx + 1]],
                    position_ids=tp_c,
                    use_cache=False,
                )
                hf_s = text_model.norm(h_n)[:, :-1, :].to(mdtype)
                z_s = lm_head(hf_s).float()

            if tr_teacher is not None:
                nh_b = tr_teacher[0][j_idx].to(dev)
                ew_b = tr_teacher[1][j_idx].to(dev)
                loss = (nh_b + torch.logsumexp(z_s, dim=-1) - (hf_s.float() * ew_b).sum(dim=-1)).mean() * (float(cur_b) / float(bs))
                loss.backward()
                del z_s, nh_b, ew_b, loss
            else:
                hf_t = tr_hfin[j_idx].to(device=dev, dtype=mdtype)
                with torch.no_grad():
                    z_t = lm_head(hf_t[:, :-1, :]).float()
                    lpt = F.log_softmax(z_t, dim=-1)
                    pt = lpt.exp()
                    del z_t
                lps = F.log_softmax(z_s, dim=-1)
                loss = (pt * (lpt - lps)).sum(dim=-1).mean() * (float(cur_b) / float(bs))
                loss.backward()
                del z_s, lps, lpt, pt, loss

        # Cosine schedule with linear warmup (flat after warmup during LR screen so hot LRs cannot hide behind early decay!)
        if step <= warmup:
            lr_sc = float(step) / float(warmup)
        elif eval_raw_for_select:
            lr_sc = 1.0
        else:
            prog = float(step - warmup) / float(max(n_steps - warmup, 1))
            lr_sc = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.step(lr_scale=lr_sc)

        with torch.no_grad():
            for e, p in zip(ema_state, opt_params):
                e.mul_(ema_decay).add_(p.detach(), alpha=1.0 - ema_decay)

        if step in eval_set and eval_callback is not None:
            trajs[str(step)] = eval_callback(build_current_modules(use_ema=False))

        if (not eval_raw_for_select) and (step % max(50, n_steps // 6) == 0 or step == n_steps):
            hk = eval_kl_on_cached(hd_hpa, hd_hfin, teacher_c=hd_teacher, use_ema=True)
            if hk < best_hd_kl:
                best_hd_kl = hk
                best_ema_snap = [e.clone() for e in ema_state]
                best_step = step

    # Restore best EMA weights (for yardsticks; Check 1 also uses trajs + final!)
    final_mlp = build_current_modules(use_ema=False)
    extra_mods = None
    if eval_raw_for_select:
        clean_tr_kl = 0.0
        clean_hd_kl = eval_kl_on_cached(hd_hpa, hd_hfin, teacher_c=hd_teacher, use_ema=False)
        best_mlp = final_mlp
    else:
        ema_state = best_ema_snap
        best_mlp = build_current_modules(use_ema=True)
        # P0-3: Reload best_ema_snap into Layer-23 & norm BEFORE computing final clean_train_kl / held_kl!
        if scope == "local_plus_head":
            with torch.no_grad():
                for p, snap in zip(opt_params[3:], best_ema_snap[3:]):
                    p.copy_(snap)
            extra_mods = (blk23_edit, norm_edit, head_edit)
        clean_tr_kl = eval_kl_on_cached(tr_hpa, tr_hfin, teacher_c=tr_teacher, use_ema=True, n_max=min(128, N_tr), stratified_4=True)
        clean_hd_kl = eval_kl_on_cached(hd_hpa, hd_hfin, teacher_c=hd_teacher, use_ema=True)

    return best_mlp, final_mlp, extra_mods, dict(
        lr=lr, n_steps=n_steps, best_step=best_step,
        clean_train_kl=round(clean_tr_kl, 6), held_kl=round(clean_hd_kl, 6),
        trajs=trajs,
    )


def select_best_lr_on_held(
    text_model, lm_head, mlp_init, tr_hpa, tr_hfin, hd_hpa, hd_hfin, hd_ids,
    D, K, layer_idx, scope="cut_layer", screen_steps=60, bs=8,
    tr_teacher=None, hd_teacher=None,
):
    """Per-start held-selected optimal LR on RAW weights with full interior-bracket extension (P0-4)."""
    grid = [3e-3, 1e-2, 3e-2, 9e-2] if scope != "local_plus_head" else [3e-4, 1e-3, 3e-3, 1e-2]
    tried = {}

    def probe(lr_v):
        lr_k = round(float(lr_v), 8)
        if lr_k in tried:
            return tried[lr_k]
        _, _, _, info = train_from_layer22_cached(
            text_model, lm_head, mlp_init, tr_hpa, tr_hfin, hd_hpa, hd_hfin, hd_ids,
            D, K, layer_idx=layer_idx, scope=scope, lr=lr_k, n_steps=screen_steps, bs=bs,
            tr_teacher=tr_teacher, hd_teacher=hd_teacher, eval_raw_for_select=True,
        )
        tried[lr_k] = info["held_kl"]
        return info["held_kl"]

    for lr_v in grid:
        probe(lr_v)
    # P0-4: Keep extending outward until the winner sits STRICTLY in the interior (zero grid-edge clipping!)
    for _ in range(4):
        best_lr = min(tried, key=lambda x: tried[x])
        if best_lr == min(tried) and best_lr > 1e-5:
            probe(best_lr / 3.0)
        elif best_lr == max(tried) and best_lr < 1.0:
            probe(best_lr * 3.0)
        else:
            break
    best_lr = min(tried, key=lambda x: tried[x])
    return best_lr, {str(k): round(v, 6) for k, v in sorted(tried.items())}


@torch.no_grad()
def eval_local_plus_head(text_model, mlp22_cand, blk23_cand, norm_cand, head_cand, h_pa_cpu, h_fin_cpu, ids_cpu, layer_idx, kl_Z_seq, bs=8, teacher_cache=None):
    N, T, _ = h_pa_cpu.shape
    blk_cut = text_model.layers[layer_idx]
    dev = blk_cut.mlp.gate_proj.weight.device
    mdtype = blk_cut.mlp.gate_proj.weight.dtype
    if dev.type == "cuda" and (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) < 14.0):
        bs = min(bs, 4 if teacher_cache is not None else 2)
    kl_seqs = []
    for i in range(0, N, bs):
        hb = h_pa_cpu[i:i + bs].to(device=dev, dtype=mdtype)
        B = hb.shape[0]
        tp, pe, ms = lc.make_qwen35_pos_and_masks(text_model, B, T, mdtype, dev=dev)
        u = blk_cut.post_attention_layernorm(hb)
        h = hb + mlp22_cand(u)
        h_n = blk23_cand(h.float(), position_embeddings=(pe[0].float(), pe[1].float()), attention_mask=ms[text_model.config.layer_types[layer_idx + 1]], position_ids=tp, use_cache=False)
        hf_s = norm_cand(h_n)[:, :-1, :].to(mdtype)
        z_s = head_cand(hf_s).float()
        if teacher_cache is not None:
            nh_b = teacher_cache["neg_H_t"][i:i + bs].to(dev)
            ew_b = teacher_cache["E_w_t"][i:i + bs].to(dev)
            kl_tok = nh_b + torch.logsumexp(z_s, dim=-1) - (hf_s.float() * ew_b).sum(dim=-1)
            del z_s, nh_b, ew_b
        else:
            hf_t = h_fin_cpu[i:i + bs].to(device=dev, dtype=mdtype)
            z_t = text_model._orig_lm_head(hf_t[:, :-1, :]).float()
            lpt = F.log_softmax(z_t, dim=-1)
            lps = F.log_softmax(z_s, dim=-1)
            kl_tok = (lpt.exp() * (lpt - lps)).sum(dim=-1)
            del z_t, z_s, lpt, lps
        kl_seqs.append(kl_tok.mean(dim=1).cpu().numpy().astype(np.float64))
    kl_arr = np.concatenate(kl_seqs, axis=0)
    rec = round(float(1.0 - kl_arr.mean() / max(float(kl_Z_seq.mean()), 1e-12)), 5)
    return rec, kl_arr


@torch.no_grad()
def make_rand_surviving_mlp(mlp_orig, D, K, seed=9091):
    """Blank-slate magnitude-matched random surviving MLP (exact deleted D = 0.0)."""
    m = lc.make_Z_mlp(mlp_orig, D)
    dev = m.gate_proj.weight.device
    mdtype = m.gate_proj.weight.dtype
    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    for attr, is_row in (("gate_proj", True), ("up_proj", True), ("down_proj", False)):
        w0 = getattr(mlp_orig, attr).weight
        if is_row:
            ref = w0[K_t].float()
            rnd = torch.randn(ref.shape, generator=gen, dtype=torch.float32).to(dev)
            rnd = rnd * (ref.norm(dim=1, keepdim=True) / rnd.norm(dim=1, keepdim=True).clamp_min(1e-12))
            getattr(m, attr).weight[K_t] = rnd.to(mdtype)
        else:
            ref = w0[:, K_t].float()
            rnd = torch.randn(ref.shape, generator=gen, dtype=torch.float32).to(dev)
            rnd = rnd * (ref.norm(dim=0, keepdim=True) / rnd.norm(dim=0, keepdim=True).clamp_min(1e-12))
            getattr(m, attr).weight[:, K_t] = rnd.to(mdtype)
    lc.apply_deleted_mask_mlp_(m, D)
    assert lc.verify_deleted_zero_mlp(m, D) == 0.0
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="/tmp/gpu_scratch/m1_llm/eval_bundle.pt")
    ap.add_argument("--probes", default="/tmp/gpu_scratch/m1_llm/det_local_cone_probes.pt")
    ap.add_argument("--gram", default="/tmp/gpu_scratch/m1_llm/det_local_cone_gram.pt")
    ap.add_argument("--ckpt_dir", default="/tmp/gpu_scratch/m1_llm/ckpts_stage2")
    ap.add_argument("--out_dir", default="/tmp/gpu_scratch/m1_llm")
    ap.add_argument("--task", default="all", choices=["all", "yardsticks", "check1", "check2"])
    ap.add_argument("--cuts", default="c2p,c12p,c37p,c50p,c75p")
    ap.add_argument("--tag", default="")
    ap.add_argument("--n_steps", type=int, default=600)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    if args.smoke:
        args.n_steps = 20
        args.cuts = "c2p,c75p"

    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    p_det = torch.load(args.probes, map_location="cpu", weights_only=False)
    g_det = torch.load(args.gram, map_location="cpu", weights_only=False)
    layer_idx = int(bundle["layer_idx"])
    ridge_fixed = float(p_det.get("ridge_fixed", p_det.get("ridge_held", 1e-2)))
    h_det_all = p_det["h_post_attn"]
    M = int(g_det["M"])
    G_det = unpack_sym_triu(g_det["G_triu_f32"], M)

    cut_names = [c.strip() for c in args.cuts.split(",") if c.strip()]
    print(f"=== Stage 3 ({args.task}) | layer={layer_idx} | cuts={cut_names} | steps={args.n_steps} | smoke={args.smoke} ===", flush=True)

    text_model, lm_head, _, _ = lc.load_qwen35_text_backbone(bundle["model_dir"], dtype=lc.DEFAULT_DTYPE, dev=lc.DEV)
    mdtype = next(text_model.parameters()).dtype
    mdtype_str = str(mdtype)
    text_model._orig_lm_head = lm_head
    mlp22 = text_model.layers[layer_idx].mlp

    # Load permanent Layer-22 disk caches if built (P0-2: hard-assert single locked cache_dtype!)
    fast_test_p = os.path.join(args.out_dir, "fast_l22_cache.pt")
    fast_kl_p = os.path.join(args.out_dir, "fast_l22_test_kl_cache.pt")
    fast_div_p = os.path.join(args.out_dir, "fast_l22_diverse_train.pt")
    fast_pr_p = os.path.join(args.out_dir, "fast_l22_prose_train.pt")

    if os.path.exists(fast_test_p):
        cached_test = torch.load(fast_test_p, map_location="cpu", weights_only=False)
        assert cached_test.get("_cache_dtype") == mdtype_str, f"P0-2 cache dtype mismatch: {cached_test.get('_cache_dtype')} vs {mdtype_str}"
        print(f"[FastCache] Loaded {fast_test_p} (locked {mdtype_str})", flush=True)
    else:
        cached_test = {}
        for sn in SUITES:
            ids = bundle["test_suites"][sn]
            h_pa, h_fin = lc.forward_to_layer_post_attn(text_model, ids, layer_idx=layer_idx, bs=16, store_dtype=mdtype)
            cached_test[sn] = (h_pa, h_fin, ids)

    teacher_test = None
    z_kls_cached = None
    if os.path.exists(fast_kl_p):
        fk = torch.load(fast_kl_p, map_location="cpu", weights_only=False)
        assert fk.get("cache_dtype") == mdtype_str, f"P0-2 test KL cache dtype mismatch: {fk.get('cache_dtype')} vs {mdtype_str}"
        teacher_test = fk["teacher_test"]
        z_kls_cached = fk["z_kls"]
        print(f"[FastCache] Loaded exact teacher KL cache {fast_kl_p} ({mdtype_str}, parity: {fk['parity_audit']})", flush=True)

    div_tr_hpa = div_tr_hfin = div_hd_hpa = div_hd_hfin = None
    div_tr_tc = div_hd_tc = None
    pr_tr_hpa = pr_tr_hfin = pr_hd_hpa = pr_hd_hfin = None
    pr_tr_tc = pr_hd_tc = None

    if args.task in ("all", "yardsticks"):
        if os.path.exists(fast_div_p):
            fd = torch.load(fast_div_p, map_location="cpu", weights_only=False)
            assert fd.get("cache_dtype") == mdtype_str, f"P0-2 diverse train cache dtype mismatch: {fd.get('cache_dtype')} vs {mdtype_str}"
            print(f"[FastCache] Loaded {fast_div_p} ({mdtype_str})", flush=True)
            div_tr_hpa, div_tr_tc = fd["tr_hpa"], (fd["tr_neg_H"], fd["tr_Ew"])
            div_hd_hpa, div_hd_tc = fd["hd_hpa"], (fd["hd_neg_H"], fd["hd_Ew"])
        else:
            div_tr_hpa, div_tr_hfin = lc.forward_to_layer_post_attn(text_model, bundle["diverse_train"], layer_idx=layer_idx, bs=16, store_dtype=mdtype)
            div_hd_hpa, div_hd_hfin = lc.forward_to_layer_post_attn(text_model, bundle["diverse_held"], layer_idx=layer_idx, bs=16, store_dtype=mdtype)

    if args.task in ("all", "check1"):
        if os.path.exists(fast_pr_p):
            fp = torch.load(fast_pr_p, map_location="cpu", weights_only=False)
            assert fp.get("cache_dtype") == mdtype_str, f"P0-2 prose train cache dtype mismatch: {fp.get('cache_dtype')} vs {mdtype_str}"
            print(f"[FastCache] Loaded {fast_pr_p} ({mdtype_str})", flush=True)
            pr_tr_hpa, pr_tr_tc = fp["tr_hpa"], (fp["tr_neg_H"], fp["tr_Ew"])
            pr_hd_hpa, pr_hd_tc = fp["hd_hpa"], (fp["hd_neg_H"], fp["hd_Ew"])
        else:
            pr_tr_hpa, pr_tr_hfin = lc.forward_to_layer_post_attn(text_model, bundle["prose_train"], layer_idx=layer_idx, bs=16, store_dtype=mdtype)
            pr_hd_hpa, pr_hd_hfin = lc.forward_to_layer_post_attn(text_model, bundle["prose_held"], layer_idx=layer_idx, bs=16, store_dtype=mdtype)

    lc.offload_early_layers_after_cache_(text_model, layer_idx=layer_idx)
    # P0-4: NEVER silently halve effective `args.bs` on smaller GPUs (gradient accumulation inside train loop preserves constant effective bs=8!)

    z_kls = {}
    for cn in cut_names:
        mZ_chk = lc.make_Z_mlp(mlp22, bundle["cuts"][cn]["D"])
        if z_kls_cached is not None and cn in z_kls_cached:
            z_kls[cn] = z_kls_cached[cn]
        else:
            if teacher_test is not None:
                z_kls[cn] = {sn: lc.eval_candidate_fast_exact_kl(text_model, lm_head, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], mZ_chk, layer_idx=layer_idx)[1] for sn in SUITES}
            else:
                z_kls[cn] = {sn: lc.eval_candidate_from_layer(text_model, lm_head, *cached_test[sn], mZ_chk, layer_idx=layer_idx, bs=8)[1] for sn in SUITES}
        # P0-2: Hard-assert Raw_Z step-0 recovery == 0.0 across ALL 5 suites!
        for sn in SUITES:
            if teacher_test is not None:
                rz_chk, _ = lc.eval_candidate_fast_exact_kl(text_model, lm_head, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], mZ_chk, layer_idx=layer_idx, kl_Z_seq=z_kls[cn][sn])
            else:
                rz_chk, _ = lc.eval_candidate_from_layer(text_model, lm_head, *cached_test[sn], mZ_chk, layer_idx=layer_idx, kl_Z_seq=z_kls[cn][sn], bs=8)
            assert abs(rz_chk["rec"]) < 1e-4, f"P0-2 Raw_Z step-0 rec != 0 on {cn}/{sn}: {rz_chk['rec']}"

    def grade_mlp(cn, m_cand):
        assert lc.verify_deleted_zero_mlp(m_cand, bundle["cuts"][cn]["D"]) == 0.0
        row, kls = {}, {}
        for sn in SUITES:
            if teacher_test is not None:
                r, kl_s = lc.eval_candidate_fast_exact_kl(text_model, lm_head, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], m_cand, layer_idx=layer_idx, kl_Z_seq=z_kls[cn][sn])
            else:
                r, kl_s = lc.eval_candidate_from_layer(text_model, lm_head, *cached_test[sn], m_cand, layer_idx=layer_idx, kl_Z_seq=z_kls[cn][sn], bs=8)
            row[sn] = r["rec"]
            kls[sn] = kl_s
        return summarize_suite_scores(row), kls

    def load_stage2_starts(cn):
        ck = torch.load(os.path.join(args.ckpt_dir, f"stage2_{cn}.pt"), map_location="cpu", weights_only=False)
        starts = {}
        for k_name in ("W0", "Unified_1Hop_L22Only", "Diag_MixedText_1Hop"):
            m = lc.clone_mlp(mlp22)
            m.load_state_dict(ck[k_name])
            m = m.to(device=lc.DEV, dtype=mdtype).eval()
            assert lc.verify_deleted_zero_mlp(m, bundle["cuts"][cn]["D"]) == 0.0
            starts[k_name] = m
        return starts

    # =========================================================================
    # TASK 1: APPLES-TO-APPLES CONVERGED DIVERSE-TEXT TRAINING YARDSTICKS
    # =========================================================================
    if args.task in ("all", "yardsticks"):
        print("\n=== TASK 1: Apples-to-Apples Diverse-Text Converged Yardsticks ===", flush=True)
        div_hd_ids = bundle["diverse_held"]

        res_yard = dict(model_id=bundle["model_id"], layer_idx=layer_idx, n_steps=args.n_steps, cuts={})
        scr_st = 8 if args.smoke else 60

        for cn in cut_names:
            D, K = bundle["cuts"][cn]["D"], bundle["cuts"][cn]["K"]
            s2 = load_stage2_starts(cn)
            mZ = lc.make_Z_mlp(mlp22, D)
            mRand = make_rand_surviving_mlp(mlp22, D, K)
            print(f"\n--- Yardsticks Cut {cn} ({len(D)}/{M} deleted) ---", flush=True)

            cut_rec = {}
            # 1) FreeW (Write-Only)
            lr_w, grid_w = select_best_lr_on_held(text_model, lm_head, s2["W0"], div_tr_hpa, div_tr_hfin, div_hd_hpa, div_hd_hfin, div_hd_ids, D, K, layer_idx, scope="write_only", screen_steps=scr_st, bs=args.bs, tr_teacher=div_tr_tc, hd_teacher=div_hd_tc)
            m_fw, _, _, inf_fw = train_from_layer22_cached(text_model, lm_head, s2["W0"], div_tr_hpa, div_tr_hfin, div_hd_hpa, div_hd_hfin, div_hd_ids, D, K, layer_idx, scope="write_only", lr=lr_w, n_steps=args.n_steps, bs=args.bs, tr_teacher=div_tr_tc, hd_teacher=div_hd_tc)
            sc_fw, kl_fw = grade_mlp(cn, m_fw)
            cut_rec["FreeW_from_ZeroText"] = dict(scores=sc_fw, info=inf_fw, lr_grid=grid_w)

            # 2) FreeCutLayer from ZeroText_Unified_1Hop, Raw Z, and RandLayer (tests F2 structural head-start!)
            kls_cut = {}
            for s_lbl, m_st in (("FreeCutLayer_from_ZeroText", s2["Unified_1Hop_L22Only"]), ("FreeCutLayer_from_Z", mZ), ("FreeCutLayer_from_RandLayer", mRand)):
                lr_c, grid_c = select_best_lr_on_held(text_model, lm_head, m_st, div_tr_hpa, div_tr_hfin, div_hd_hpa, div_hd_hfin, div_hd_ids, D, K, layer_idx, scope="cut_layer", screen_steps=scr_st, bs=args.bs, tr_teacher=div_tr_tc, hd_teacher=div_hd_tc)
                m_fc, _, _, inf_fc = train_from_layer22_cached(text_model, lm_head, m_st, div_tr_hpa, div_tr_hfin, div_hd_hpa, div_hd_hfin, div_hd_ids, D, K, layer_idx, scope="cut_layer", lr=lr_c, n_steps=args.n_steps, bs=args.bs, tr_teacher=div_tr_tc, hd_teacher=div_hd_tc)
                sc_fc, kl_fc = grade_mlp(cn, m_fc)
                cut_rec[s_lbl] = dict(scores=sc_fc, info=inf_fc, lr_grid=grid_c)
                kls_cut[s_lbl] = kl_fc

            # 2x-step convergence check on medium/heavy cut (c37p or c75p)
            if cn in ("c37p", "c75p"):
                lr_2x = cut_rec["FreeCutLayer_from_ZeroText"]["info"]["lr"]
                m_2x, _, _, inf_2x = train_from_layer22_cached(text_model, lm_head, s2["Unified_1Hop_L22Only"], div_tr_hpa, div_tr_hfin, div_hd_hpa, div_hd_hfin, div_hd_ids, D, K, layer_idx, scope="cut_layer", lr=lr_2x, n_steps=args.n_steps * 2, bs=args.bs, tr_teacher=div_tr_tc, hd_teacher=div_hd_tc)
                sc_2x, _ = grade_mlp(cn, m_2x)
                cut_rec["FreeCutLayer_2xSteps_Check"] = dict(scores=sc_2x, info=inf_2x)

            # 3) FreeLocalPlusHead (Layer 22 + Layer 23 + norm; tied lm_head frozen; constant effective bs=args.bs!)
            bs_h = args.bs
            lr_h, grid_h = select_best_lr_on_held(text_model, lm_head, s2["Unified_1Hop_L22Only"], div_tr_hpa, div_tr_hfin, div_hd_hpa, div_hd_hfin, div_hd_ids, D, K, layer_idx, scope="local_plus_head", screen_steps=scr_st, bs=bs_h, tr_teacher=div_tr_tc, hd_teacher=div_hd_tc)
            m_fh, _, extra_h, inf_fh = train_from_layer22_cached(text_model, lm_head, s2["Unified_1Hop_L22Only"], div_tr_hpa, div_tr_hfin, div_hd_hpa, div_hd_hfin, div_hd_ids, D, K, layer_idx, scope="local_plus_head", lr=lr_h, n_steps=args.n_steps, bs=bs_h, tr_teacher=div_tr_tc, hd_teacher=div_hd_tc)
            row_h = {}
            for sn in SUITES:
                tc_sn = teacher_test[sn] if teacher_test is not None else None
                r_s, _ = eval_local_plus_head(text_model, m_fh, *extra_h, *cached_test[sn], layer_idx, z_kls[cn][sn], bs=8, teacher_cache=tc_sn)
                row_h[sn] = r_s
            cut_rec["FreeL22_Plus_L23All_from_ZeroText"] = dict(scores=summarize_suite_scores(row_h), info=inf_fh, lr_grid=grid_h)

            # Paired bootstrap CIs for F2 (ZeroText vs Z & RandLayer on exact same cut-layer wires!)
            cut_rec["boot_F2_ZeroText_vs_Z"] = {sn: lc.paired_boot_diff(kls_cut["FreeCutLayer_from_ZeroText"][sn], kls_cut["FreeCutLayer_from_Z"][sn], z_kls[cn][sn]) for sn in SUITES}
            cut_rec["boot_F2_ZeroText_vs_Rand"] = {sn: lc.paired_boot_diff(kls_cut["FreeCutLayer_from_ZeroText"][sn], kls_cut["FreeCutLayer_from_RandLayer"][sn], z_kls[cn][sn]) for sn in SUITES}
            res_yard["cuts"][cn] = cut_rec

            for k_b in ("FreeW_from_ZeroText", "FreeCutLayer_from_ZeroText", "FreeCutLayer_from_Z", "FreeCutLayer_from_RandLayer", "FreeL22_Plus_L23All_from_ZeroText"):
                sc = cut_rec[k_b]["scores"]
                inf = cut_rec[k_b]["info"]
                print(
                    f"  {k_b:<32} (lr={inf['lr']:.0e} tr={inf['clean_train_kl']:.4f} hd={inf['held_kl']:.4f}) | "
                    f"Pr={sc['prose']*100:5.2f} Co={sc['code']*100:5.2f} Ma={sc['math']*100:5.2f} Fo={sc['foreign_struct']*100:5.2f} Wr={sc['weird_stress']*100:5.2f} | A4={sc['avg_all4']*100:5.2f}",
                    flush=True,
                )

        res_yard["elapsed_sec"] = round(time.time() - t0, 1)
        suf = f"_{args.tag}" if args.tag else ""
        json.dump(res_yard, open(os.path.join(args.out_dir, f"exp3_yardsticks{suf}.json"), "w"), indent=1)
        del div_tr_hpa, div_tr_hfin

    # =========================================================================
    # TASK 2: CHECK 1 — SEEN ENGLISH PROSE vs UNSEEN CODE / MATH / FOREIGN / WEIRD
    # =========================================================================
    if args.task in ("all", "check1"):
        print("\n=== TASK 2 (Check 1): Seen English Prose vs. Unseen Code / Math / Foreign / Weird ===", flush=True)
        pr_hd_ids = bundle["prose_held"]

        c1_cuts = cut_names if args.smoke else [c for c in ("c2p", "c37p", "c50p", "c75p") if c in cut_names]
        eval_steps = [0, 5, 10, 20] if args.smoke else sorted(set([0, 25, 100, 200, min(300, args.n_steps), args.n_steps]))
        scr_st = 8 if args.smoke else 60

        res_c1 = dict(model_id=bundle["model_id"], layer_idx=layer_idx, eval_steps=eval_steps, cuts={})
        for cn in c1_cuts:
            D, K = bundle["cuts"][cn]["D"], bundle["cuts"][cn]["K"]
            s2 = load_stage2_starts(cn)
            mZ = lc.make_Z_mlp(mlp22, D)
            print(f"\n--- Check 1 Trajectory Cut {cn} (Cut-Layer Wires Only, Trained Strictly on Prose!) ---", flush=True)
            res_c1["cuts"][cn] = dict(summary={}, trajs={})

            for st_name, m_st in (
                ("Raw_Z", mZ),
                ("ZeroText_W0", s2["W0"]),
                ("ZeroText_Unified_1Hop", s2["Unified_1Hop_L22Only"]),
                ("Diag_MixedText_1Hop", s2["Diag_MixedText_1Hop"]),
            ):
                lr_s, grid_s = select_best_lr_on_held(text_model, lm_head, m_st, pr_tr_hpa, pr_tr_hfin, pr_hd_hpa, pr_hd_hfin, pr_hd_ids, D, K, layer_idx, scope="cut_layer", screen_steps=scr_st, bs=args.bs, tr_teacher=pr_tr_tc, hd_teacher=pr_hd_tc)
                kl_by_step = {}
                sc_by_step = {}

                def _cb(m_now):
                    sc_n, kl_n = grade_mlp(cn, m_now)
                    return dict(scores=sc_n, kls=kl_n)

                _, _, _, inf_t = train_from_layer22_cached(
                    text_model, lm_head, m_st, pr_tr_hpa, pr_tr_hfin, pr_hd_hpa, pr_hd_hfin, pr_hd_ids,
                    D, K, layer_idx, scope="cut_layer", lr=lr_s, n_steps=args.n_steps, bs=args.bs,
                    eval_steps=eval_steps, eval_callback=_cb, tr_teacher=pr_tr_tc, hd_teacher=pr_hd_tc,
                )
                for sk, val in inf_t["trajs"].items():
                    sc_by_step[sk] = val["scores"]
                    kl_by_step[sk] = val["kls"]

                s0 = sc_by_step["0"]
                s_fin = sc_by_step[str(args.n_steps)]
                # Peak unseen non-prose3 step & bootstrap 95% CIs vs step 0!
                peak_st = max(sc_by_step.keys(), key=lambda sk: sc_by_step[sk]["avg_non_prose3"])
                s_pk = sc_by_step[peak_st]
                boot_pk = {sn: lc.paired_boot_diff(kl_by_step[peak_st][sn], kl_by_step["0"][sn], z_kls[cn][sn]) for sn in ("code", "math", "foreign_struct", "weird_stress")}
                boot_fin = {sn: lc.paired_boot_diff(kl_by_step[str(args.n_steps)][sn], kl_by_step["0"][sn], z_kls[cn][sn]) for sn in ("code", "math", "foreign_struct", "weird_stress")}

                summ = dict(
                    lr=lr_s, lr_grid=grid_s,
                    clean_train_kl=inf_t["clean_train_kl"], held_kl=inf_t["held_kl"],
                    step0=s0, final=s_fin, peak_unseen_step=int(peak_st),
                    seen_prose_gain=round(s_fin["prose"] - s0["prose"], 5),
                    peak_unseen_np3_climb=round(s_pk["avg_non_prose3"] - s0["avg_non_prose3"], 5),
                    final_unseen_np3_climb=round(s_fin["avg_non_prose3"] - s0["avg_non_prose3"], 5),
                    peak_code_climb=round(s_pk["code"] - s0["code"], 5),
                    boot_peak_vs_s0=boot_pk,
                    boot_final_vs_s0=boot_fin,
                )
                res_c1["cuts"][cn]["summary"][st_name] = summ
                res_c1["cuts"][cn]["trajs"][st_name] = sc_by_step
                print(
                    f"  {st_name:<22} (lr={lr_s:.0e}) | SeenPr {s0['prose']*100:5.2f}->{s_fin['prose']*100:5.2f} ({summ['seen_prose_gain']*100:+5.2f}) | "
                    f"PeakUnseenNP3 {summ['peak_unseen_np3_climb']*100:+5.2f} (@{peak_st}) FinalNP3 {summ['final_unseen_np3_climb']*100:+5.2f} | "
                    f"CodeCI={boot_pk['code']['ci95']} MathCI={boot_pk['math']['ci95']} ForCI={boot_pk['foreign_struct']['ci95']}",
                    flush=True,
                )

        res_c1["elapsed_sec"] = round(time.time() - t0, 1)
        suf = f"_{args.tag}" if args.tag else ""
        json.dump(res_c1, open(os.path.join(args.out_dir, f"exp3_check1_trajectory{suf}.json"), "w"), indent=1)
        del pr_tr_hpa, pr_tr_hfin

    # =========================================================================
    # TASK 3: CHECK 2 — CONFIG-FIRST SELECTIVE CAPABILITY DIALING (ZERO TEXT!)
    # =========================================================================
    if args.task in ("all", "check2"):
        print("\n=== TASK 3 (Check 2): Zero-Text Selective Capability Dialing (Code Branch vs Foreign Branch) ===", flush=True)
        cd = bundle["cap_dial"]
        D_A, D_B, D_all, K_all = cd["D_A"], cd["D_B"], cd["D_all"], cd["K_all"]
        pos_A = [D_all.index(d_i) for d_i in D_A]
        pos_B = [D_all.index(d_i) for d_i in D_B]

        mZ_dial = lc.make_Z_mlp(mlp22, D_all)
        z_kl_dial = {sn: lc.eval_candidate_from_layer(text_model, lm_head, *cached_test[sn], mZ_dial, layer_idx=layer_idx, bs=8)[1] for sn in SUITES}

        def grade_dial(m_cand):
            assert lc.verify_deleted_zero_mlp(m_cand, D_all) == 0.0
            row = {}
            for sn in SUITES:
                r, _ = lc.eval_candidate_from_layer(text_model, lm_head, *cached_test[sn], m_cand, layer_idx=layer_idx, kl_Z_seq=z_kl_dial[sn], bs=8)
                row[sn] = r["rec"]
            return summarize_suite_scores(row)

        configs = {
            "all_0_off": (0.0, 0.0),
            "code_1_foreign_0": (1.0, 0.0),
            "code_0_foreign_1": (0.0, 1.0),
            "all_1_neutral": (1.0, 1.0),
        }
        dial_out = dict(info=cd, w0_dial={}, unified_1hop_dial={})
        max_it_d = 4 if args.smoke else 40

        for cname, (wA, wB) in configs.items():
            cw = np.zeros(len(D_all), dtype=np.float32)
            cw[pos_A] = wA
            cw[pos_B] = wB

            ts_w = time.time()
            m_w0 = lc.apply_write_only_swiglu(mlp22, G_det, D_all, K_all, ridge=ridge_fixed, child_weights=cw, dev=lc.DEV)
            sec_w = round(time.time() - ts_w, 3)
            sc_w = grade_dial(m_w0)
            dial_out["w0_dial"][cname] = dict(scores=sc_w, sec=sec_w)

            bs_d = 8 if args.smoke else 16
            m_1h, _, inf_1h = solve_unified_swiglu_lbfgs_gpu(
                text_model, m_w0, h_det_all, D_all, K_all, layer_idx=layer_idx,
                mode="post_L1_l22only", max_iter=max_it_d, bs=bs_d, child_weights=cw,
            )
            sc_1h = grade_dial(m_1h)
            jb_all = {sn: lc.job_test_swiglu_gpu(text_model, m_1h, cached_test[sn][0], D_all, K_all, layer_idx=layer_idx) for sn in SUITES}
            jb = jb_all["code"]
            dial_out["unified_1hop_dial"][cname] = dict(scores=sc_1h, meta=inf_1h, job_code=jb, job_all=jb_all)
            print(
                f"  [Dial {cname:<17}] W0 ({sec_w:.2f}s): Code={sc_w['code']*100:5.2f}% For={sc_w['foreign_struct']*100:5.2f}% | "
                f"Unified1Hop ({inf_1h['sec']:.1f}s): Code={sc_1h['code']*100:5.2f}% For={sc_1h['foreign_struct']*100:5.2f}% (faith={jb['self_corr_median']})",
                flush=True,
            )

        dial_out["elapsed_sec"] = round(time.time() - t0, 1)
        json.dump(dial_out, open(os.path.join(args.out_dir, "exp3_check2_dialing.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
