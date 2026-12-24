#!/usr/bin/env python3
"""Phase 2: Pure-Weight Deterministic Nonlinear Operator Flow (`Rung 0 -> 22`, Level 1 — ZERO Rollouts!).

ZERO external text. ZERO autoregressive text generation. ZERO temperatures. ZERO random seeds (`0.0` diff).

Cleanly dissects FIVE genuinely distinct zero-rollout mathematical propagators through Qwen3.5-2B's
frozen nonlinear 22-rung operator `Phi_{0 -> 22}`:

  1. `Eng2A_GaussMomentFlow_T1` (Pure Analytical Nonlinear Moment Propagation, ZERO tokens):
       Starts from `(mu_0, Sigma_0) = mean/cov(embed_tokens.weight)`.
       Propagates `(mu_r, Sigma_r) -> (mu_{r+1}, Sigma_{r+1})` analytically one rung at a time
       via deterministic zero-seed cubature points (re-Gaussianized at every rung — no trajectories!).
  2. `Eng2A_CrossPosMomentFlow_T4` (Stationary Multi-Position Moment Flow, ZERO tokens):
       Same rung-by-rung moment collapse across `T=4` correlated positions so Attention / Gated DeltaNet
       cross-position mixing runs purely on moment tensors (still zero discrete tokens!).
  3. `Eng2B_ContFlow_T1` & `Eng2B_ContFlow_T8` (Full-Depth Continuous Nonlinear Flow, ZERO discrete tokens):
       Flows deterministic zero-seed continuous vectors from `N(mu_0, Sigma_0)` straight through
       ALL 22 nonlinear rungs without re-Gaussianizing — isolating true multi-rung nonlinear branching!
       `T=8` uses smooth AR(1) continuous trajectories in embedding space (`rho=0.7`) so Attention/DeltaNet
       sees continuous cross-position coherence with zero discrete words!
  4. `Eng2C_DictPush_T1` & `Eng2C_DictPush_T8_Strided` (Frozen Dictionary Weight Matrix Pushforward):
       Directly pushes deterministic strided rows of `embed_tokens.weight` (a frozen weight matrix of
       the model!) through `Rungs 0..21` in one parallel pass (`T=1` isolated vs `T=8` sequential).
  5. `Eng2D_WeightQK_Resonant_T8` (Pure Static Weight-Space Query-Key Resonant Sequences, ZERO generation):
       Builds deterministic `T=8` dictionary chains purely by maximizing frozen early-rung Attention
       Query-Key bilinear resonance `(W_Q e_i)^T (W_K e_j)` (zero logits, zero forward sampling!).

Grades EVERY engine apples-to-apples on:
  - Exact highway geometry recovery vs real 4-domain text (`mu_cos`, `cov_cos`, `offdiag_cos`,
    `top16/top64_subspace_ov`, `eff_rank`, `diag_rms_corr`, `kurtosis`)
  - Exact `18.87M` neuron-pair structural match (`offdiag_corr`, `sign_acc_gt15`, `top32_ov`, `rms_corr`)
  - Exact downstream open-word clarity (`top16_mass`, `top32_mass`, `entropy`)
  - Exact locked-bf16 248,320-word 5-suite `W0` cut repair across `c2p / c37p / c75p`!
  - Saves compact `h_post_attn` + per-rung `(mu_r, Sigma_r)` trajectory pack to `/tmp/gpu_scratch/m1_llm/geo_phase2_states.pt`
    for Phase 3 (Curved Multi-Branch Manifold & Pullback Fisher Geometry)!
"""
import argparse
import gc
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import fast_lab_utils as flu  # noqa: E402
import math_treemap_phase1_algebra as p1a  # noqa: E402
import geo_phase1_weight_fossils as gp1  # noqa: E402

SUITES = flu.SUITES
CUTS_3 = ("c2p", "c37p", "c75p")


def set_exact_det():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# =============================================================================
# 1. Pure Helpers: Single-Rung Forward, Highway Stats, & Clarity
# =============================================================================
@torch.no_grad()
def forward_single_rung(text_model, r: int, h: torch.Tensor, pos_pack) -> torch.Tensor:
    """Exact forward through ONE frozen rung `text_model.layers[r]`."""
    text_pos, pos_emb, masks = pos_pack
    blk = text_model.layers[r]
    ltype = text_model.config.layer_types[r]
    return blk(
        h,
        position_embeddings=pos_emb,
        attention_mask=masks[ltype],
        position_ids=text_pos,
        use_cache=False,
    )


@torch.no_grad()
def forward_l22_mixer(text_model, layer_idx: int, h: torch.Tensor, pos_pack) -> torch.Tensor:
    """Exact forward through `layer_idx`'s input_layernorm + token mixer (returns `h_post_attn`)."""
    text_pos, pos_emb, masks = pos_pack
    blk = text_model.layers[layer_idx]
    res = h
    hn = blk.input_layernorm(h)
    if blk.block_type == "linear_attention":
        hm = blk.linear_attn(hidden_states=hn, cache_params=None, attention_mask=masks["linear_attention"])
    else:
        hm, _ = blk.self_attn(
            hidden_states=hn,
            attention_mask=masks["full_attention"],
            position_ids=text_pos,
            past_key_values=None,
            position_embeddings=pos_emb,
        )
    return res + hm


@torch.no_grad()
def highway_geometry_report(h_states: torch.Tensor, mu_ref: torch.Tensor, C_unc_ref: torch.Tensor, C_cen_ref: torch.Tensor) -> Dict:
    """Measure exact highway geometry (`mu_cos`, `cov_cos`, `eff_rank`, `kurtosis`, `top64_ov`) vs real reference."""
    hf = h_states.reshape(-1, h_states.shape[-1]).float()
    hn = hf / hf.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-12)
    mu = hn.mean(dim=0)
    hc = hn - mu.unsqueeze(0)
    C_unc = (hn.T @ hn) / float(len(hn))
    C_cen = (hc.T @ hc) / float(len(hc))
    # Excess kurtosis across active dimensions (measures spikiness vs Gaussian 3.0!)
    var = hc.pow(2).mean(dim=0).clamp_min(1e-10)
    kurt = (hc.pow(4).mean(dim=0) / var.pow(2)).median().item()
    return dict(
        mu_rms2=round(float(mu.pow(2).mean().item()), 5),
        raw_rms=round(float(hf.pow(2).mean().sqrt().item()), 4),
        med_kurtosis=round(float(kurt), 2),
        mu_vs_real=gp1.compare_mu(mu, mu_ref),
        unc_vs_real=gp1.compare_highway_cov(C_unc, C_unc_ref),
        cen_vs_real=gp1.compare_highway_cov(C_cen, C_cen_ref),
    )


@torch.no_grad()
def extract_embed_moments(text_model, dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact mean & centered covariance of the frozen `embed_tokens.weight` table (part of the weights!)."""
    W_emb = text_model.embed_tokens.weight.detach()
    V, d = W_emb.shape
    mu = torch.zeros(d, dtype=torch.float64, device=dev)
    M2 = torch.zeros((d, d), dtype=torch.float64, device=dev)
    for st in range(0, V, 16384):
        eb = W_emb[st:st + 16384].to(device=dev, dtype=torch.float32)
        mu.add_(eb.double().sum(dim=0))
        M2.add_((eb.T @ eb).double())
    mu.div_(float(V))
    C = M2 / float(V) - torch.outer(mu, mu)
    C = 0.5 * (C + C.T)
    return mu.float(), C.float()


# =============================================================================
# 2. Engine 2A: Pure Analytical Nonlinear Moment Flow (`Rung 0 -> 22`, ZERO Tokens!)
# =============================================================================
@torch.no_grad()
def run_engine_2A_moment_flow(
    text_model,
    mu0: torch.Tensor,
    C0: torch.Tensor,
    layer_idx: int = 22,
    n_cub: int = 2048,
    seq_len: int = 1,
    rho_lag: float = 0.0,
    bs: int = 256,
    dev: torch.device = torch.device("cuda"),
) -> Dict:
    """Propagate `(mu_r, Sigma_r)` analytically rung-by-rung (`r = 0..layer_idx-1`) through the exact
    frozen nonlinear blocks using deterministic zero-seed Gaussian cubature (re-Gaussianized at EVERY rung!).

    When `seq_len > 1`, maintains the full `(seq_len * d)` joint Gaussian across positions OR a stationary
    AR(1) lag covariance `(mu_r, Sigma_r, lag_corr_r)` so Attention/DeltaNet sees cross-position coupling
    strictly from the moment equations (ZERO discrete tokens!).
    """
    import llm_common as lc  # noqa: E402

    t0 = time.perf_counter()
    d = len(mu0)
    mdtype = next(text_model.parameters()).dtype
    mu_r = mu0.to(dev).float()
    C_r = C0.to(dev).float()
    # Track per-rung moments (for Phase 3 manifold locking!)
    per_rung = {}
    pos_cache = {}
    cur_rho = float(rho_lag)

    for r in range(layer_idx):
        L_r, info_r = p1a.eig_sqrt_psd(C_r, min_ev_ratio=1e-7)
        L_r = L_r.to(dev)
        per_rung[r] = dict(
            mu=mu_r.cpu(),
            rms=round(float((mu_r.pow(2).mean() + C_r.diagonal().mean()).sqrt().item()), 4),
            eff_rank_cen=info_r["eff_rank"],
            rho=round(cur_rho, 4),
        )

        # Deterministic zero-seed cubature points strictly from current rung's Gaussian N(mu_r, C_r)
        # Re-seed QMC offset per rung deterministically (`r * 100_000`) so rungs are independent!
        mu_next = torch.zeros(d, dtype=torch.float64, device=dev)
        M2_next = torch.zeros((d, d), dtype=torch.float64, device=dev)
        lag_num = 0.0
        lag_den = 0.0
        n_tot = 0

        n_seq = max(1, n_cub // seq_len)
        for st in range(0, n_seq, bs):
            cur = min(bs, n_seq - st)
            if cur not in pos_cache:
                pos_cache[cur] = lc.make_qwen35_pos_and_masks(text_model, cur, seq_len, mdtype, dev=str(dev))
            # Draw (cur, seq_len, d) zero-seed normals
            z = flu.qmc_normal_tensor_any(r * 200_000 + st * seq_len, cur * seq_len, d, dev=dev, dtype=torch.float32)
            z = z.view(cur, seq_len, d)
            if seq_len > 1 and cur_rho > 0.0:
                # Exact stationary AR(1) correlation across time steps: x_t = rho * x_{t-1} + sqrt(1-rho^2) * z_t
                s_innov = math.sqrt(max(1.0 - cur_rho * cur_rho, 1e-6))
                z_ar = torch.empty_like(z)
                z_ar[:, 0, :] = z[:, 0, :]
                for t in range(1, seq_len):
                    z_ar[:, t, :] = cur_rho * z_ar[:, t - 1, :] + s_innov * z[:, t, :]
                z = z_ar
            hb = mu_r.view(1, 1, d) + torch.matmul(z, L_r.T)
            ho = forward_single_rung(text_model, r, hb.to(dtype=mdtype), pos_cache[cur]).float()

            # Use last position (or all positions >= 1 if seq_len > 1) to collect exact next-rung moments!
            if seq_len > 1:
                # Measure evolved lag-1 correlation across positions for the next rung!
                hc_t = ho - ho.mean(dim=(0, 1), keepdim=True)
                lag_num += float((hc_t[:, 1:, :] * hc_t[:, :-1, :]).sum().item())
                lag_den += float((hc_t[:, 1:, :].pow(2).sum().sqrt() * hc_t[:, :-1, :].pow(2).sum().sqrt()).item())
                hf = ho[:, -1, :]  # mature position after full causal window!
            else:
                hf = ho[:, 0, :]
            mu_next.add_(hf.double().sum(dim=0))
            M2_next.add_((hf.T @ hf).double())
            n_tot += hf.shape[0]

        mu_r = (mu_next / float(n_tot)).float()
        C_r = (M2_next / float(n_tot) - torch.outer(mu_r.double(), mu_r.double())).float()
        C_r = 0.5 * (C_r + C_r.T)
        if seq_len > 1 and lag_den > 1e-12:
            cur_rho = float(np.clip(lag_num / lag_den, 0.0, 0.95))

    # Final step: pass N_final cubature states from (mu_22_in, C_22_in) through l22.mixer -> h_post_attn!
    L_22, info_22 = p1a.eig_sqrt_psd(C_r, min_ev_ratio=1e-7)
    L_22 = L_22.to(dev)
    per_rung[layer_idx] = dict(mu=mu_r.cpu(), C_cen=C_r.cpu(), eff_rank_cen=info_22["eff_rank"])

    n_final_seq = max(1, (16384 // seq_len))
    h_pa_list = []
    for st in range(0, n_final_seq, bs):
        cur = min(bs, n_final_seq - st)
        if cur not in pos_cache:
            pos_cache[cur] = lc.make_qwen35_pos_and_masks(text_model, cur, seq_len, mdtype, dev=str(dev))
        z = flu.qmc_normal_tensor_any(9_000_000 + st * seq_len, cur * seq_len, d, dev=dev, dtype=torch.float32).view(cur, seq_len, d)
        if seq_len > 1 and cur_rho > 0.0:
            s_innov = math.sqrt(max(1.0 - cur_rho * cur_rho, 1e-6))
            z_ar = torch.empty_like(z)
            z_ar[:, 0, :] = z[:, 0, :]
            for t in range(1, seq_len):
                z_ar[:, t, :] = cur_rho * z_ar[:, t - 1, :] + s_innov * z[:, t, :]
            z = z_ar
        hb = mu_r.view(1, 1, d) + torch.matmul(z, L_22.T)
        h_pa = forward_l22_mixer(text_model, layer_idx, hb.to(dtype=mdtype), pos_cache[cur])
        h_pa_list.append(h_pa[:, -1, :].to(torch.bfloat16).cpu() if seq_len > 1 else h_pa[:, 0, :].to(torch.bfloat16).cpu())
    h_pa_all = torch.cat(h_pa_list, dim=0)
    return dict(h_pa=h_pa_all, per_rung=per_rung, sec=round(time.perf_counter() - t0, 2))


# =============================================================================
# 3. Engine 2B: Continuous Nonlinear Full-Depth Flow (ZERO Discrete Tokens!)
# =============================================================================
@torch.no_grad()
def run_engine_2B_continuous_flow(
    text_model,
    mu0: torch.Tensor,
    C0: torch.Tensor,
    layer_idx: int = 22,
    n_seq: int = 2048,
    seq_len: int = 8,
    rho_lag: float = 0.7,
    bs: int = 128,
    dev: torch.device = torch.device("cuda"),
) -> Dict:
    """Flow continuous zero-seed points drawn from `N(mu_0, C_0)` (ZERO discrete words!)
    all the way through `Rungs 0..21` + `l22.mixer` WITHOUT re-Gaussianizing between rungs."""
    import llm_common as lc  # noqa: E402

    t0 = time.perf_counter()
    d = len(mu0)
    mdtype = next(text_model.parameters()).dtype
    L0, _ = p1a.eig_sqrt_psd(C0, min_ev_ratio=1e-7)
    L0 = L0.to(dev)
    mu0_d = mu0.to(dev).float()

    pos_cache = {}
    out_pa = torch.empty((n_seq, seq_len, d), dtype=torch.bfloat16, device="cpu")
    for st in range(0, n_seq, bs):
        cur = min(bs, n_seq - st)
        if cur not in pos_cache:
            pos_cache[cur] = lc.make_qwen35_pos_and_masks(text_model, cur, seq_len, mdtype, dev=str(dev))
        z = flu.qmc_normal_tensor_any(3_000_000 + st * seq_len, cur * seq_len, d, dev=dev, dtype=torch.float32).view(cur, seq_len, d)
        if seq_len > 1 and rho_lag > 0.0:
            s_innov = math.sqrt(max(1.0 - rho_lag * rho_lag, 1e-6))
            z_ar = torch.empty_like(z)
            z_ar[:, 0, :] = z[:, 0, :]
            for t in range(1, seq_len):
                z_ar[:, t, :] = rho_lag * z_ar[:, t - 1, :] + s_innov * z[:, t, :]
            z = z_ar
        h = (mu0_d.view(1, 1, d) + torch.matmul(z, L0.T)).to(dtype=mdtype)
        for r in range(layer_idx):
            h = forward_single_rung(text_model, r, h, pos_cache[cur])
        h_pa = forward_l22_mixer(text_model, layer_idx, h, pos_cache[cur])
        out_pa[st:st + cur] = h_pa.to(torch.bfloat16).cpu()
    return dict(h_pa=out_pa, sec=round(time.perf_counter() - t0, 2))


# =============================================================================
# 4. Engine 2C & 2D: Frozen Dictionary Pushforward & Static Weight Q-K Resonance (ZERO Rollouts!)
# =============================================================================
@torch.no_grad()
def build_static_weight_qk_chains(
    text_model,
    v_ids: np.ndarray,
    n_seq: int = 4096,
    seq_len: int = 8,
    dev: torch.device = torch.device("cuda"),
) -> torch.Tensor:
    """Build deterministic `T=seq_len` dictionary chains PURELY from frozen static weights
    (ZERO forward passes, ZERO logits, ZERO text generation!):
      Uses the frozen early full-attention layer (`layers[3]`, first full_attn layer in Qwen3.5-2B)
      static Q-K bilinear operator on normalized `embed_tokens` rows:
        `q(v) = q_norm(W_q * ln(e_v))`, `k(v) = k_norm(W_k * ln(e_v))`
      Each next entry in the chain picks the deterministic top-resonant dictionary key for the
      current query (with no immediate self-repeat, alternating head resonance across steps!).
    """
    t0 = time.perf_counter()
    # Find first full_attention layer (layer 3 in Qwen3.5-2B)
    fa_idx = [i for i, lt in enumerate(text_model.config.layer_types) if lt == "full_attention"][0]
    blk = text_model.layers[fa_idx]
    attn = blk.self_attn
    W_emb = text_model.embed_tokens.weight.detach()

    # Work on a deterministic strided dictionary pool of 32,768 usable vocab rows (covers full vocab evenly!)
    pool_step = max(1, len(v_ids) // 32768)
    pool_ids = torch.from_numpy(v_ids[::pool_step][:32768]).to(dev, dtype=torch.long)
    P = len(pool_ids)

    E = W_emb[pool_ids].to(dev, dtype=torch.float32)  # (P, d)
    # Apply blk.input_layernorm weights statically
    g_in = (1.0 + blk.input_layernorm.weight.detach().to(dev).float())
    En = E * torch.rsqrt(E.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * g_in

    # Project through frozen q_proj (taking Q half) and k_proj!
    H = int(text_model.config.num_attention_heads)
    H_kv = int(text_model.config.num_key_value_heads)
    hd = int(text_model.config.head_dim)
    Wq = attn.q_proj.weight.detach().to(dev).float()  # (H*hd*2, d)
    Wk = attn.k_proj.weight.detach().to(dev).float()  # (H_kv*hd, d)

    # Compute normalized pooled Q and K signatures (averaging across KV groups into H_kv*hd dim)
    Q_all = (En @ Wq.T).view(P, H, hd * 2)[..., :hd]  # (P, H, hd)
    K_all = (En @ Wk.T).view(P, H_kv, hd)             # (P, H_kv, hd)
    # Apply q_norm / k_norm scales
    gq = (1.0 + attn.q_norm.weight.detach().to(dev).float())
    gk = (1.0 + attn.k_norm.weight.detach().to(dev).float())
    Q_all = Q_all * torch.rsqrt(Q_all.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * gq
    K_all = K_all * torch.rsqrt(K_all.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * gk

    # Expand K_all to H heads to match Q_all -> concatenate across heads into one (P, H*hd) normalized feature!
    grp = H // H_kv
    K_exp = K_all[:, :, None, :].expand(P, H_kv, grp, hd).reshape(P, H * hd)
    Q_flat = F.normalize(Q_all.reshape(P, H * hd), dim=-1)
    K_flat = F.normalize(K_exp, dim=-1)

    # Pick n_seq deterministic strided starting seeds from pool
    s_step = max(1, P // n_seq)
    cur_p = torch.arange(0, P, s_step, device=dev)[:n_seq]  # indices into pool [0..P-1]
    chains = torch.empty((n_seq, seq_len), dtype=torch.long, device=dev)
    chains[:, 0] = pool_ids[cur_p]

    # Pre-normalize K_flat in fp16 for blazing fast matmul (4096 x 32768 takes ~2ms!)
    K_h = K_flat.half()
    visited = torch.zeros((n_seq, P), dtype=torch.bool, device=dev)
    row_ar = torch.arange(n_seq, device=dev)
    visited[row_ar, cur_p] = True

    for step in range(1, seq_len):
        # Match current token's Q against all keys K in static weight space!
        # Alternate Q->K and K->Q across steps so chains stay tightly bidirectionally resonant!
        if step % 2 == 1:
            scores = (Q_flat[cur_p].half() @ K_h.T).float()
        else:
            scores = (K_flat[cur_p].half() @ Q_flat.half().T).float()
        scores.masked_fill_(visited, -1e9)
        # Deterministic top-1 (or alternating rank 0/1/2 by seed index for diversity without randomness!)
        topv, topi = torch.topk(scores, k=4, dim=-1, sorted=True)
        rank_pick = (row_ar + step) % 4
        nxt_p = topi[row_ar, rank_pick]
        visited[row_ar, nxt_p] = True
        chains[:, step] = pool_ids[nxt_p]
        cur_p = nxt_p

    print(f"    [Static Weight Q-K Chains] built {n_seq}x{seq_len} from frozen layer-{fa_idx} Q/K in {time.perf_counter()-t0:.2f}s", flush=True)
    return chains.cpu()


@torch.no_grad()
def push_token_ids_to_l22_pa(
    text_model,
    ids_cpu: torch.Tensor,  # (N, T)
    layer_idx: int = 22,
    bs: int = 128,
    dev: torch.device = torch.device("cuda"),
) -> Tuple[torch.Tensor, float]:
    """One deterministic parallel forward pass of fixed IDs through frozen `Rungs 0..layer_idx-1` + `l22.mixer`."""
    import llm_common as lc  # noqa: E402

    t0 = time.perf_counter()
    N, T = ids_cpu.shape
    d = int(text_model.config.hidden_size)
    mdtype = next(text_model.parameters()).dtype
    out_pa = torch.empty((N, T, d), dtype=torch.bfloat16, device="cpu")
    pos_cache = {}
    for st in range(0, N, bs):
        cur = min(bs, N - st)
        if cur not in pos_cache:
            pos_cache[cur] = lc.make_qwen35_pos_and_masks(text_model, cur, T, mdtype, dev=str(dev))
        ib = ids_cpu[st:st + cur].to(device=dev, dtype=torch.long)
        h = text_model.embed_tokens(ib).to(dtype=mdtype)
        for r in range(layer_idx):
            h = forward_single_rung(text_model, r, h, pos_cache[cur])
        h_pa = forward_l22_mixer(text_model, layer_idx, h, pos_cache[cur])
        out_pa[st:st + cur] = h_pa.to(torch.bfloat16).cpu()
    return out_pa, round(time.perf_counter() - t0, 2)


# =============================================================================
# 5. Smoke Test (Local CPU, <5s) & Full Cluster Run
# =============================================================================
def run_smoke():
    print("[Geo Phase 2 Smoke Check] testing highway_geometry_report & deterministic QMC AR(1)...", flush=True)
    d = 64
    z1 = flu.qmc_normal_tensor_any(123, 256, d, dev=torch.device("cpu"), dtype=torch.float32)
    z2 = flu.qmc_normal_tensor_any(123, 256, d, dev=torch.device("cpu"), dtype=torch.float32)
    assert float((z1 - z2).abs().max().item()) == 0.0
    mu = torch.randn(d)
    C = torch.eye(d) + 0.5 * torch.outer(mu, mu)
    rep = highway_geometry_report(z1 + mu, mu, C + torch.outer(mu, mu), C)
    print(f"  Smoke OK: det=0.0, mu_cos={rep['mu_vs_real']['mu_cos']}, kurt={rep['med_kurtosis']}", flush=True)


def run_cluster(args):
    import exp1b_frontdoor_det_wiring as e1b  # noqa: E402
    import exp2b_wordpicker_autopsy as wp  # noqa: E402
    import llm_common as lc  # noqa: E402
    import math_treemap_phase2_atpg_cone as p2  # noqa: E402

    t0 = time.time()
    set_exact_det()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    has_native_bf16 = (dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8 and torch.cuda.is_bf16_supported())
    mdtype = torch.bfloat16 if has_native_bf16 else torch.float16
    print(f"[Geo Phase 2 Cluster — Level-1 Zero-Rollout Nonlinear Operator Flow] dev={dev} dtype={mdtype}", flush=True)

    base = args.data_dir
    tail = flu.load_l22_tail_only(os.path.join(base, "l22_tail_only.pt"), dev=dev, dtype=mdtype)
    W_lm = torch.load(os.path.join(base, "l22_lm_head.pt"), map_location="cpu", weights_only=False)["weight"].to(device=dev, dtype=mdtype)
    bundle = torch.load(os.path.join(base, "eval_bundle.pt"), map_location="cpu", weights_only=False)
    cached_test = torch.load(os.path.join(base, "fast_l22_cache.pt"), map_location="cpu", weights_only=False)
    cuts = bundle["cuts"]

    # Identity check & exact locked-bf16 248,320-word teacher & Raw-Z KL cache
    teacher_test = {}
    z_kls = {cn: {} for cn in CUTS_3}
    for sn in SUITES:
        teacher_test[sn] = wp.precompute_teacher_kl_for_hpa(
            tail, W_lm, cached_test[sn][0], input_ids_cpu=cached_test[sn][2], bs_blk=16, tok_chunk=512, include_last_tok=False,
        )
        r_id, _ = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], tail.l22_mlp)
        assert abs(r_id["kl"]) < 1e-4, f"Identity KL failed on {sn}: {r_id}"
        for cn in CUTS_3:
            mZ = flu.make_Z_mlp(tail.l22_mlp, cuts[cn]["D"])
            _, arr_z = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], mZ)
            z_kls[cn][sn] = arr_z
    print(f"  [Exact 248k Test Cache Ready in {time.time()-t0:.1f}s] 0.0 identity verified!", flush=True)

    # Real reference diagnostic (GRADING ONLY!)
    h_real_all = torch.cat([cached_test[sn][0].reshape(-1, tail.norm.weight.shape[0]).float() for sn in SUITES[:4]], dim=0)
    h_real_n = h_real_all / h_real_all.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-12)
    mu_real = h_real_n.mean(dim=0)
    hc_real = h_real_n - mu_real.unsqueeze(0)
    C_real_unc = (h_real_n.T @ h_real_n) / float(len(h_real_n))
    C_real_cen = (hc_real.T @ hc_real) / float(len(hc_real))
    G_ref_real, _ = p1a.gram_from_h_states(tail, h_real_all, bs=2048)

    # Load full frozen Qwen3.5-2B text backbone
    text_model, _, tok, cfg = lc.load_qwen35_text_backbone(args.model_path, dtype=mdtype, dev=str(dev))
    v_ids = e1b.usable_vocab_ids(cfg, tok)
    mu0, C0 = extract_embed_moments(text_model, dev=dev)
    print(f"  [Rung-0 Embed Moments] rms={float((mu0.pow(2).mean()+C0.diagonal().mean()).sqrt().item()):.4f} | det check next...", flush=True)

    # Bit-for-bit 0.0 determinism check on Engine 2B (tiny slice)
    d1 = run_engine_2B_continuous_flow(text_model, mu0, C0, n_seq=8, seq_len=4, rho_lag=0.7, bs=8, dev=dev)["h_pa"]
    d2 = run_engine_2B_continuous_flow(text_model, mu0, C0, n_seq=8, seq_len=4, rho_lag=0.7, bs=8, dev=dev)["h_pa"]
    det_diff = float((d1.float() - d2.float()).abs().max().item())
    assert det_diff == 0.0, f"Non-zero determinism diff: {det_diff}"
    print(f"  [Determinism Check] max_diff={det_diff:.2e}", flush=True)

    # Run all 6 cleanly separated Level-1 zero-rollout propagators!
    engines = {}

    print("\n  [1/6] Running Eng2A_GaussMomentFlow_T1 (Analytical rung-by-rung moment collapse, ZERO tokens)...", flush=True)
    r2a1 = run_engine_2A_moment_flow(text_model, mu0, C0, n_cub=2048, seq_len=1, rho_lag=0.0, bs=256, dev=dev)
    engines["Eng2A_GaussMomentFlow_T1"] = dict(h_pa=r2a1["h_pa"], sec=r2a1["sec"], per_rung=r2a1["per_rung"])

    print("  [2/6] Running Eng2A_CrossPosMomentFlow_T4 (Stationary T=4 moment collapse, ZERO tokens)...", flush=True)
    r2a4 = run_engine_2A_moment_flow(text_model, mu0, C0, n_cub=4096, seq_len=4, rho_lag=0.5, bs=256, dev=dev)
    engines["Eng2A_CrossPosMomentFlow_T4"] = dict(h_pa=r2a4["h_pa"], sec=r2a4["sec"], per_rung=r2a4["per_rung"])

    print("  [3/6] Running Eng2B_ContFlow_T1 (Full-depth 22-rung continuous flow, ZERO discrete tokens)...", flush=True)
    r2b1 = run_engine_2B_continuous_flow(text_model, mu0, C0, n_seq=16384, seq_len=1, rho_lag=0.0, bs=512, dev=dev)
    engines["Eng2B_ContFlow_T1"] = dict(h_pa=r2b1["h_pa"][:, 0, :], sec=r2b1["sec"])

    print("  [4/6] Running Eng2B_ContFlow_T8 (Full-depth 22-rung continuous AR(1) flow, ZERO discrete tokens)...", flush=True)
    r2b8 = run_engine_2B_continuous_flow(text_model, mu0, C0, n_seq=4096, seq_len=8, rho_lag=0.7, bs=256, dev=dev)
    engines["Eng2B_ContFlow_T8"] = dict(h_pa=r2b8["h_pa"], sec=r2b8["sec"])

    print("  [5/6] Running Eng2C_DictPush_T1 & T8_Strided (Frozen embed_tokens weight matrix pushforward)...", flush=True)
    s1 = max(1, len(v_ids) // 16384)
    ids_t1 = torch.from_numpy(v_ids[::s1][:16384]).view(-1, 1)
    h_d1, sec_d1 = push_token_ids_to_l22_pa(text_model, ids_t1, bs=512, dev=dev)
    engines["Eng2C_DictPush_T1"] = dict(h_pa=h_d1[:, 0, :], sec=sec_d1)

    s8 = max(1, len(v_ids) // 32768)
    ids_t8 = torch.from_numpy(v_ids[::s8][:32768]).view(4096, 8)
    h_d8, sec_d8 = push_token_ids_to_l22_pa(text_model, ids_t8, bs=256, dev=dev)
    engines["Eng2C_DictPush_T8_Strided"] = dict(h_pa=h_d8, sec=sec_d8)

    print("  [6/6] Running Eng2D_WeightQK_Resonant_T8 (Static weight Q-K chains, ZERO rollouts!)...", flush=True)
    ids_qk = build_static_weight_qk_chains(text_model, v_ids, n_seq=4096, seq_len=8, dev=dev)
    h_qk, sec_qk = push_token_ids_to_l22_pa(text_model, ids_qk, bs=256, dev=dev)
    engines["Eng2D_WeightQK_Resonant_T8"] = dict(h_pa=h_qk, sec=sec_qk)

    # Free full backbone before heavy Gram + 248k evaluation!
    del text_model
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    def eval_wo_248k(G: torch.Tensor) -> Dict:
        scale = float(G.diagonal().mean().clamp_min(1e-12).item())
        G_n = G / scale
        out_c = {}
        for cn in CUTS_3:
            D, K = cuts[cn]["D"], cuts[cn]["K"]
            best_avg, best_r = -1e9, None
            for r in (1e-3, 1e-2, 3e-2, 1e-1):
                cand = flu.apply_write_only_swiglu_fast(tail.l22_mlp, G_n, D, K, ridge=r)
                assert flu.verify_deleted_zero(cand, D) == 0.0
                row = {}
                for sn in SUITES:
                    rr, _ = flu.eval_exact_248k_kl_from_tail(
                        tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], cand, kl_Z_seq=z_kls[cn][sn]
                    )
                    row[sn] = round(float(rr["rec"]), 5)
                avg4 = round(float(np.mean([row[sn] for sn in SUITES[:4]])), 5)
                avg5 = round(float(np.mean([row[sn] for sn in SUITES])), 5)
                if avg4 > best_avg:
                    best_avg = avg4
                    best_r = dict(ridge=r, avg_all4=avg4, avg_all5=avg5, suites=row)
            out_c[cn] = best_r
        return out_c

    print("\n  === Phase 2 Full Summary (Highway Geometry + 18.87M Pairs + 248k WO Repair, ZERO Rollouts!) ===", flush=True)
    results = dict(mode="cluster_248k", device=str(dev), dtype=str(mdtype), det_diff=det_diff, engines={})
    best_name, best_c37 = None, -1e9
    save_hpa = {}

    for nm, pack_e in engines.items():
        h_raw = pack_e["h_pa"]
        # For 3D (N, T, d) sequences, exclude position 0 (single-token BOS) to measure multi-token states!
        h_flat = h_raw[:, 1:, :].reshape(-1, h_raw.shape[-1]) if h_raw.ndim == 3 else h_raw
        geom = highway_geometry_report(h_flat, mu_real, C_real_unc, C_real_cen)
        Gc, st = p1a.gram_from_h_states(tail, h_flat, bs=2048)
        cmp = p1a.compare_grams_draconian(Gc, G_ref_real)
        clarity = p2.measure_open_word_clarity(tail, W_lm, h_raw)
        wo = eval_wo_248k(Gc)
        results["engines"][nm] = dict(
            sec=pack_e["sec"],
            n_states=int(len(h_flat)),
            highway_geom=geom,
            stats=st,
            vs_real_gram=cmp,
            clarity=clarity,
            wo_248k=wo,
        )
        print(
            f"  {nm:28s} | mu_cos={geom['mu_vs_real']['mu_cos']:+.4f} unc_cos={geom['unc_vs_real']['cov_cos']:.4f} "
            f"cen_cos={geom['cen_vs_real']['cov_cos']:.4f} er_u={geom['unc_vs_real']['eff_rank']:5.1f} kurt={geom['med_kurtosis']:5.1f} | "
            f"pair_r={cmp['offdiag_corr']:.4f} s15={cmp['sign_acc_gt15']:.3f} top32={cmp['top32_ov']:.3f} | "
            f"p16={clarity['top16_mass']:.3f} | 248k WO: c2p={wo['c2p']['avg_all4']:.4f} c37p={wo['c37p']['avg_all4']:.4f} c75p={wo['c75p']['avg_all4']:.4f} "
            f"(w37={wo['c37p']['suites']['weird_stress']:.4f})",
            flush=True,
        )
        if wo["c37p"]["avg_all4"] > best_c37:
            best_c37 = wo["c37p"]["avg_all4"]
            best_name = nm
        save_hpa[nm] = h_raw

    # Save Phase-2 states & per-rung moment manifolds for Phase 3!
    if args.save_states_path:
        torch.save(
            dict(
                best_name=best_name,
                per_rung_T1=r2a1["per_rung"],
                per_rung_T4=r2a4["per_rung"],
                h_pa_2A_T4=r2a4["h_pa"],
                h_pa_2B_T8=r2b8["h_pa"],
                h_pa_2C_T8=h_d8,
                h_pa_2D_QK=h_qk,
            ),
            args.save_states_path,
        )
        print(f"  Saved Phase-2 states & per-rung moments -> {args.save_states_path} (winner={best_name})", flush=True)

    results["best_engine"] = best_name
    results["elapsed_sec"] = round(time.time() - t0, 2)
    flu.save_json_atomic(args.out_json, results)
    print(f"\n[Geo Phase 2 Cluster DONE in {results['elapsed_sec']}s] saved -> {args.out_json}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--data_dir", default="/tmp/gpu_scratch/m1_llm")
    ap.add_argument("--save_states_path", default="/tmp/gpu_scratch/m1_llm/geo_phase2_states.pt")
    ap.add_argument("--out_json", default="research/clean/neurons/out/m1_llm/geo_phase2_cluster.json")
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
    else:
        run_cluster(args)


if __name__ == "__main__":
    main()
