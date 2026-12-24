#!/usr/bin/env python3
"""Phase 1: 24-Rung Geometric X-Ray — Trained Statue (`Qwen3.5-2B`) vs. Scrambled Folds vs. Random Mud.

ZERO external text used to generate trails. ZERO artificial sampling knobs (`tau = 1.0`, zero
`top-p / top-k / repeat-pen`). Bit-for-bit `0.0` determinism (`TF32=False`, zero random seeds).

Measures across ALL 24 Tree Rungs (`r = 0..23`) and trail depths (`t in {0,3,7,15,23,47,63,95,127}`):
  1. Canyon Tightness: centered & uncentered effective rank (out of 2,048), permanent landmark
     offset fraction (`||mu||^2 / E[||h||^2]`), and median lane kurtosis (spikiness vs Gaussian 3.0).
  2. Exit-Wall Trail Sharpness & Capacity: conditional entropy `H(Y|trail_t)`, marginal diversity
     `H(Y_t)`, mutual information `I(trail_t; Y)`, Top-1 & Top-16 open-door probability mass.
  3. Interlocking Cross-Rung Creases: per-rung sculpting step size (`||delta_r|| / ||h_r||`),
     positive-pole SwiGLU selectivity & crease alignment, and Camera-View Ruler curvature
     (exit-wall Pullback Fisher trace) at Rung 22.
  4. Natural-Trail Self-Closure vs. Depth: surface geometry drift from step `t_prev -> t` and
     shallow (`t < 24`) vs. deep (`t >= 24`) canyon comparison on Rung 22's 18.87M neuron pairs!

Compares FOUR regimes on the exact same ruler:
  - `Trained_Qwen_Nat1`:   Frozen `Qwen3.5-2B` walking its own exact natural trails (`tau = 1.0`).
  - `Ctrl_ShuffledRungs`:  Exact frozen Qwen weights with rungs `1..22` deterministically permuted.
  - `Ctrl_RandomMud`:      Exact same architecture with deterministic RMS-matched random weights.
  - `Ref_Real4Domain`:     Observational reference only (64 each Prose/Code/Math/Foreign from
                           `eval_bundle.pt` — never used to build any map!).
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

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import fast_lab_utils as flu  # noqa: E402
import llm_common as lc  # noqa: E402

DEPTH_TAPS = (0, 3, 7, 15, 23, 47, 63, 95, 127)


def set_exact_det():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def safe_best_dtype(dev: torch.device) -> torch.dtype:
    """Gate native bf16 strictly on Ampere+ (`sm_80+`) to avoid Turing `lotus` conv1d crash."""
    if dev.type == "cuda":
        major, _ = torch.cuda.get_device_capability(dev)
        if major >= 8 and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    if dev.type == "mps":
        return torch.bfloat16
    return torch.float32


# =============================================================================
# 1. Pure-Weight Deterministic Stratified Dictionary Trailheads + Natural Tau=1.0
# =============================================================================
@torch.no_grad()
def build_stratified_dict_trailheads(W_embed: torch.Tensor, n_trails: int) -> np.ndarray:
    """Deterministically select `n_trails` dictionary pegs spanning `embed_tokens` geometry.

    Uses top-3 exact power-iteration axes of `embed_tokens.weight` (zero random seeds, zero external
    text, strictly invariant up to orthogonal rotation!) to stratify the vocabulary into 8 geometric
    octants and pick evenly spaced radial/angular quantiles inside every octant.
    """
    W = W_embed.detach().float()
    V, d = W.shape
    dev = W.device
    # Exclude degenerate zero rows if any
    norms = W.norm(dim=1)
    valid = torch.nonzero(norms > 1e-6, as_tuple=False).squeeze(1)
    Wv = W[valid]
    mu = Wv.mean(dim=0, keepdim=True)
    Wc = Wv - mu

    # Deterministic 3-axis orthogonal basis via covariance top eigenvectors (exact, zero randomness!)
    C = (Wc.T @ Wc) / float(len(Wc))
    C = 0.5 * (C + C.T)
    evals, evecs = torch.linalg.eigh(C.double())
    Q3 = evecs[:, -3:].float()  # top-3 principal axes (d, 3)
    # Canonical sign lock (largest-magnitude coordinate positive) so basis is 100% deterministic
    for k in range(3):
        idx_max = int(Q3[:, k].abs().argmax().item())
        if float(Q3[idx_max, k].item()) < 0.0:
            Q3[:, k] = -Q3[:, k]

    proj = Wc @ Q3  # (V_valid, 3)
    # 8 octants by signs of top-3 axes; inside each octant sort by continuous angle + norm
    octant = ((proj[:, 0] >= 0).long() * 4 + (proj[:, 1] >= 0).long() * 2 + (proj[:, 2] >= 0).long())
    score = proj[:, 0].abs() + 0.37 * proj[:, 1].abs() + 0.13 * proj[:, 2].abs()

    valid_np = valid.cpu().numpy()
    oct_np = octant.cpu().numpy()
    score_np = score.cpu().numpy()

    chosen: List[int] = []
    per_oct = n_trails // 8
    rem = n_trails - per_oct * 8
    for o in range(8):
        members = np.where(oct_np == o)[0]
        if len(members) == 0:
            continue
        order = members[np.argsort(score_np[members], kind="mergesort")]
        k_take = per_oct + (1 if o < rem else 0)
        if k_take <= 0:
            continue
        idx = np.linspace(0, len(order) - 1, k_take, dtype=np.int64)
        chosen.extend(valid_np[order[idx]].tolist())

    # Pad deterministically if an octant was short
    if len(chosen) < n_trails:
        extra_idx = np.linspace(0, len(valid_np) - 1, n_trails - len(chosen), dtype=np.int64)
        chosen.extend(valid_np[extra_idx].tolist())
    return np.asarray(chosen[:n_trails], dtype=np.int64)


def weyl_uniforms(n_trails: int, seq_len: int, stream_offset: int = 0) -> np.ndarray:
    """Deterministic low-discrepancy uniforms in `(0, 1)` via irrational prime-root Kronecker sequences."""
    primes = flu._prime_sqrt_fracs(seq_len + 4)
    idx = (np.arange(n_trails, dtype=np.float64) + 1.0 + float(stream_offset))[:, None]
    u = (idx * primes[None, :seq_len]) % 1.0
    # Guard exact 0/1 edges for searchsorted stability
    return np.clip(u, 1e-7, 1.0 - 1e-7).astype(np.float32)


@torch.no_grad()
def walk_natural_trails(
    text_model,
    lm_head,
    trailheads: np.ndarray,
    seq_len: int = 128,
    bs: int = 128,
    stream_offset: int = 0,
    dev: torch.device = torch.device("cuda"),
) -> Tuple[torch.Tensor, Dict]:
    """Walk exact unmodified natural trails (`tau = 1.0`, zero top-p/top-k/repeat-pen) deterministically.

    Returns `(token_ids (N, seq_len) int64 CPU, exit_wall_depth_stats dict)`.
    Strictly symmetry-invariant (`0.000` change under rescaling/permutation/rotation) because next-step
    selection depends ONLY on exact `softmax(logits, tau=1.0)` + deterministic Weyl uniform!
    """
    t0 = time.perf_counter()
    N = len(trailheads)
    V = lm_head.weight.shape[0]
    u_all = weyl_uniforms(N, seq_len, stream_offset=stream_offset)
    ids_out = torch.empty((N, seq_len), dtype=torch.long)

    taps = [t for t in DEPTH_TAPS if t < seq_len]
    tap_set = set(taps)
    # Accumulate exact exit-wall statistics at each tap depth
    h_cond_sum = {t: 0.0 for t in taps}
    top1_sum = {t: 0.0 for t in taps}
    top16_sum = {t: 0.0 for t in taps}
    marg_p = {t: torch.zeros(V, dtype=torch.float64, device=dev) for t in taps}
    cam_curv_sum = {t: 0.0 for t in taps}

    W_lm = lm_head.weight.detach().float()  # (V, d) — on GPU
    g_fin = (1.0 + text_model.norm.weight.detach().float())  # (d,)
    inv_ln2 = 1.0 / math.log(2.0)

    for st in range(0, N, bs):
        cur = min(bs, N - st)
        cur_in = torch.from_numpy(trailheads[st:st + cur]).to(device=dev, dtype=torch.long).unsqueeze(1)
        ids_out[st:st + cur, 0] = cur_in[:, 0].cpu()
        pkv = None

        for step in range(seq_len):
            out = text_model(input_ids=cur_in, past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            h_last = out.last_hidden_state[:, -1, :]  # already post-final-norm in Qwen3_5TextModel!
            logits = lm_head(h_last).float()          # (cur, V) exact tau = 1.0

            # Exact probability distribution at natural temperature 1.0
            log_p = F.log_softmax(logits, dim=-1)
            probs = log_p.exp()

            if step in tap_set:
                # Exact conditional entropy in bits: -sum p log2 p
                hc = -(probs * log_p).sum(dim=-1) * inv_ln2
                h_cond_sum[step] += float(hc.sum().item())
                top16, top16_idx = torch.topk(probs, k=min(16, V), dim=-1, sorted=True)
                top1_sum[step] += float(top16[:, 0].sum().item())
                top16_sum[step] += float(top16.sum().item())
                marg_p[step].add_(probs.double().sum(dim=0))

                # Camera-View Curvature (trace of Fisher metric pulled through lm_head top-64 open doors):
                # tr(Cov_{v~p}(w_v)) = E[||w_v||^2] - ||E[w_v]||^2  (exact open-door sensitivity!)
                k_f = min(64, V)
                pk, ik = torch.topk(probs, k=k_f, dim=-1, sorted=False)
                pk_norm = pk / pk.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                Wk = W_lm[ik] * g_fin.view(1, 1, -1)  # (cur, k_f, d)
                w_bar = (pk_norm.unsqueeze(-1) * Wk).sum(dim=1)  # (cur, d)
                e_w2 = (pk_norm * Wk.pow(2).sum(dim=-1)).sum(dim=1)  # (cur,)
                tr_F = (e_w2 - w_bar.pow(2).sum(dim=-1)).clamp_min(0.0)
                cam_curv_sum[step] += float(tr_F.sum().item())

            if step + 1 < seq_len:
                # Deterministic inverse-CDF sampling on exact softmax(logits, tau=1.0)
                cdf = torch.cumsum(probs, dim=-1)
                cdf[:, -1] = 1.0
                u_step = torch.from_numpy(u_all[st:st + cur, step]).to(device=dev).unsqueeze(1)
                nxt = torch.searchsorted(cdf, u_step).clamp(0, V - 1)  # (cur, 1)
                ids_out[st:st + cur, step + 1] = nxt[:, 0].cpu()
                cur_in = nxt

    depth_stats = {}
    for t in taps:
        mp = (marg_p[t] / float(N)).clamp_min(1e-15)
        h_marg = float(-(mp * mp.log()).sum().item() * inv_ln2)
        h_cond = h_cond_sum[t] / float(N)
        depth_stats[str(t)] = dict(
            H_cond_bits=round(h_cond, 4),
            H_marg_bits=round(h_marg, 4),
            MI_bits=round(max(0.0, h_marg - h_cond), 4),
            top1_mass=round(top1_sum[t] / float(N), 5),
            top16_mass=round(top16_sum[t] / float(N), 5),
            cam_curv_trace=round(cam_curv_sum[t] / float(N), 2),
        )
    return ids_out, dict(
        elapsed_sec=round(time.perf_counter() - t0, 2),
        n_trails=N,
        seq_len=seq_len,
        by_depth=depth_stats,
    )


# =============================================================================
# 2. Full 24-Rung Geometric X-Ray on Token Sequences (Zero Training, Parallel!)
# =============================================================================
@torch.no_grad()
def _cov_geometry_metrics(X_f32: torch.Tensor) -> Dict[str, float]:
    """Compute centered/uncentered eff_rank, permanent-offset frac, and median kurtosis on `(K, d)`."""
    # RMS-normalize each point to remove trivial global amplitude scale (pure shape geometry!)
    rms = X_f32.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-12)
    Xn = X_f32 / rms
    mu = Xn.mean(dim=0)
    Xc = Xn - mu.unsqueeze(0)

    n = float(len(Xn))
    C_unc = (Xn.T @ Xn) / n
    C_cen = (Xc.T @ Xc) / n
    ev_u = torch.linalg.eigvalsh(0.5 * (C_unc + C_unc.T).double()).clamp_min(1e-12)
    pu = ev_u / ev_u.sum()
    unc_eff = float(1.0 / (pu * pu).sum().item())

    ev_c = torch.linalg.eigvalsh(0.5 * (C_cen + C_cen.T).double()).clamp_min(1e-12)
    pc = ev_c / ev_c.sum()
    cen_eff = float(1.0 / (pc * pc).sum().item())

    var = Xc.pow(2).mean(dim=0).clamp_min(1e-10)
    kurt = float((Xc.pow(4).mean(dim=0) / var.pow(2)).median().item())
    offset_frac = float(mu.pow(2).mean().item())  # since E[||Xn||^2 / d] == 1.0!
    return dict(
        cen_eff_rank=round(cen_eff, 2),
        unc_eff_rank=round(unc_eff, 2),
        offset_frac=round(offset_frac, 5),
        med_kurtosis=round(kurt, 2),
        raw_rms=round(float(X_f32.pow(2).mean().sqrt().item()), 4),
    )


@torch.no_grad()
def run_24rung_xray(
    text_model,
    lm_head,
    token_ids: torch.Tensor,  # (N, T) int64 CPU
    bs: int = 16,
    dev: torch.device = torch.device("cuda"),
    mdtype: torch.dtype = torch.bfloat16,
    record_l22_gram: bool = True,
) -> Dict:
    """Pass `(N, T)` trails through ALL 24 rungs in parallel, measuring rung-by-rung & depth-by-depth geometry."""
    t0 = time.perf_counter()
    N, T = token_ids.shape
    L = len(text_model.layers)
    d = text_model.config.hidden_size
    M = text_model.config.intermediate_size
    taps = [t for t in DEPTH_TAPS if t < T]
    V = lm_head.weight.shape[0]
    inv_ln2 = 1.0 / math.log(2.0)

    # Per-rung streaming accumulators (exact float64 sums on GPU -> tiny memory!)
    # Sample 16 evenly spaced positions per trail for per-rung covariance (256 * 16 = 4,096 states/rung!)
    rung_pos_idx = torch.linspace(0, T - 1, min(16, T), dtype=torch.long)
    n_rp = len(rung_pos_idx)
    rung_states = [torch.empty((N * n_rp, d), dtype=torch.float32, device="cpu") for _ in range(L + 1)]
    step_delta_num = np.zeros(L, dtype=np.float64)
    step_delta_den = np.zeros(L, dtype=np.float64)
    attn_rms_sum = np.zeros(L, dtype=np.float64)
    mlp_rms_sum = np.zeros(L, dtype=np.float64)
    pos_frac_sum = np.zeros(L, dtype=np.float64)
    crease_align_num = np.zeros(L, dtype=np.float64)
    crease_align_den = np.zeros(L, dtype=np.float64)
    rung_tok_cnt = 0

    # Rung-22 depth-by-depth states (N, len(taps), d) + shallow/deep neuron Gram matrices
    l22_tap_states = torch.empty((N, len(taps), d), dtype=torch.float32, device="cpu")
    G22_shallow = torch.zeros((M, M), dtype=torch.float64, device=dev) if record_l22_gram else None
    G22_deep = torch.zeros((M, M), dtype=torch.float64, device=dev) if record_l22_gram else None
    G22_all = torch.zeros((M, M), dtype=torch.float64, device=dev) if record_l22_gram else None

    # Exit-wall stats on these exact trails (useful for Ref_Real4Domain as well!)
    h_cond_sum = {t: 0.0 for t in taps}
    top1_sum = {t: 0.0 for t in taps}
    top16_sum = {t: 0.0 for t in taps}
    marg_p = {t: torch.zeros(V, dtype=torch.float64, device=dev) for t in taps}
    cam_curv_sum = {t: 0.0 for t in taps}
    W_lm = lm_head.weight.detach().float()
    g_fin = (1.0 + text_model.norm.weight.detach().float())

    # Cache pos_pack for batch size `bs`
    pos_cache = {}
    def get_pos(cur_b: int):
        if cur_b not in pos_cache:
            pos_cache[cur_b] = lc.make_qwen35_pos_and_masks(text_model, cur_b, T, mdtype, dev=str(dev))
        return pos_cache[cur_b]

    for st in range(0, N, bs):
        cur = min(bs, N - st)
        ids_b = token_ids[st:st + cur].to(device=dev)
        text_pos, pos_emb, masks = get_pos(cur)

        h = text_model.embed_tokens(ids_b)  # (cur, T, d)
        # Store Rung 0 input (raw word pegs!)
        rung_states[0][st * n_rp:(st + cur) * n_rp] = h[:, rung_pos_idx, :].reshape(-1, d).float().cpu()

        for r in range(L):
            blk = text_model.layers[r]
            h_in = h
            hn = blk.input_layernorm(h_in)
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
            h_pa = h_in + hm
            u = blk.post_attention_layernorm(h_pa)
            g_pre = blk.mlp.gate_proj(u).float()
            up_pre = blk.mlp.up_proj(u).float()
            act = F.silu(g_pre) * up_pre
            h_mlp = blk.mlp.down_proj(act.to(mdtype))
            h = h_pa + h_mlp

            # Per-rung geometric metrics on sampled positions
            g_sub = g_pre[:, rung_pos_idx, :]
            pos_frac_sum[r] += float((g_sub > 0).float().mean().item()) * cur
            crease_align_num[r] += float(F.relu(g_sub).pow(2).sum().item())
            crease_align_den[r] += float(g_sub.pow(2).sum().item())

            delta = (h - h_in)[:, rung_pos_idx, :].float()
            h_sub = h_in[:, rung_pos_idx, :].float()
            step_delta_num[r] += float(delta.pow(2).sum().item())
            step_delta_den[r] += float(h_sub.pow(2).sum().item())
            attn_rms_sum[r] += float(hm[:, rung_pos_idx, :].float().pow(2).mean().sqrt().item()) * cur
            mlp_rms_sum[r] += float(h_mlp[:, rung_pos_idx, :].float().pow(2).mean().sqrt().item()) * cur

            rung_states[r + 1][st * n_rp:(st + cur) * n_rp] = h[:, rung_pos_idx, :].reshape(-1, d).float().cpu()

            if r == 22:
                l22_tap_states[st:st + cur] = h_pa[:, taps, :].float().cpu()
                if record_l22_gram:
                    # Exclude raw step 0; compare shallow (1..23) vs deep (24..T-1)
                    a_all = act[:, 1:, :].reshape(-1, M)
                    G22_all.add_((a_all.T @ a_all).double())
                    if T > 24:
                        a_sh = act[:, 1:24, :].reshape(-1, M)
                        a_dp = act[:, 24:, :].reshape(-1, M)
                        G22_shallow.add_((a_sh.T @ a_sh).double())
                        G22_deep.add_((a_dp.T @ a_dp).double())

        rung_tok_cnt += cur

        # Exit wall at tap positions
        h_fin = text_model.norm(h)
        for ti, t in enumerate(taps):
            logits = lm_head(h_fin[:, t, :]).float()
            log_p = F.log_softmax(logits, dim=-1)
            probs = log_p.exp()
            hc = -(probs * log_p).sum(dim=-1) * inv_ln2
            h_cond_sum[t] += float(hc.sum().item())
            top16, _ = torch.topk(probs, k=min(16, V), dim=-1, sorted=True)
            top1_sum[t] += float(top16[:, 0].sum().item())
            top16_sum[t] += float(top16.sum().item())
            marg_p[t].add_(probs.double().sum(dim=0))

            k_f = min(64, V)
            pk, ik = torch.topk(probs, k=k_f, dim=-1, sorted=False)
            pk_norm = pk / pk.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            Wk = W_lm[ik] * g_fin.view(1, 1, -1)
            w_bar = (pk_norm.unsqueeze(-1) * Wk).sum(dim=1)
            e_w2 = (pk_norm * Wk.pow(2).sum(dim=-1)).sum(dim=1)
            cam_curv_sum[t] += float((e_w2 - w_bar.pow(2).sum(dim=-1)).clamp_min(0.0).sum().item())

    # Summarize all 24 rungs (plus Rung 0 input = raw word pegs)
    rungs_report = []
    # Raw embedding peg geometry
    peg_geo = _cov_geometry_metrics(rung_states[0].to(dev))
    rungs_report.append(dict(rung="pegs_in", **peg_geo))

    for r in range(L):
        geo = _cov_geometry_metrics(rung_states[r + 1].to(dev))
        step_ratio = math.sqrt(step_delta_num[r] / max(step_delta_den[r], 1e-12))
        crease_al = crease_align_num[r] / max(crease_align_den[r], 1e-12)
        rungs_report.append(dict(
            rung=r,
            block_type=text_model.layers[r].block_type,
            **geo,
            step_sculpt_ratio=round(step_ratio, 4),
            attn_write_rms=round(attn_rms_sum[r] / max(rung_tok_cnt, 1), 4),
            mlp_write_rms=round(mlp_rms_sum[r] / max(rung_tok_cnt, 1), 4),
            mlp_pos_open_frac=round(pos_frac_sum[r] / max(rung_tok_cnt, 1), 5),
            crease_pos_energy_frac=round(crease_al, 5),
        ))

    # Depth-by-depth Rung 22 geometry + 1-step self-closure drift across taps
    depth_report = {}
    prev_mu = None
    prev_C = None
    for ti, t in enumerate(taps):
        Xt = l22_tap_states[:, ti, :].to(dev)
        gt = _cov_geometry_metrics(Xt)
        rms = Xt.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-12)
        Xn = Xt / rms
        mu_t = Xn.mean(dim=0)
        C_t = (Xn.T @ Xn) / float(len(Xn))
        if prev_mu is not None:
            mu_cos = float((mu_t @ prev_mu / (mu_t.norm() * prev_mu.norm()).clamp_min(1e-12)).item())
            cov_rel = float((C_t - prev_C).norm().item() / prev_C.norm().clamp_min(1e-12).item())
        else:
            mu_cos, cov_rel = None, None
        prev_mu, prev_C = mu_t, C_t

        mp = (marg_p[t] / float(N)).clamp_min(1e-15)
        h_marg = float(-(mp * mp.log()).sum().item() * inv_ln2)
        h_cond = h_cond_sum[t] / float(N)
        depth_report[str(t)] = dict(
            l22_cen_eff_rank=gt["cen_eff_rank"],
            l22_unc_eff_rank=gt["unc_eff_rank"],
            l22_offset_frac=gt["offset_frac"],
            l22_kurtosis=gt["med_kurtosis"],
            mu_cos_vs_prev_tap=round(mu_cos, 5) if mu_cos is not None else None,
            cov_rel_drift_vs_prev_tap=round(cov_rel, 5) if cov_rel is not None else None,
            H_cond_bits=round(h_cond, 4),
            H_marg_bits=round(h_marg, 4),
            MI_bits=round(max(0.0, h_marg - h_cond), 4),
            top1_mass=round(top1_sum[t] / float(N), 5),
            top16_mass=round(top16_sum[t] / float(N), 5),
            cam_curv_trace=round(cam_curv_sum[t] / float(N), 2),
        )

    grams = None
    if record_l22_gram:
        grams = dict(
            all=G22_all.cpu(),
            shallow=G22_shallow.cpu() if T > 24 else None,
            deep=G22_deep.cpu() if T > 24 else None,
        )

    del rung_states
    return dict(
        elapsed_sec=round(time.perf_counter() - t0, 2),
        rungs=rungs_report,
        by_depth=depth_report,
    ), grams


@torch.no_grad()
def compare_grams_fast(G_cand: torch.Tensor, G_ref: torch.Tensor, dev: torch.device) -> Dict[str, float]:
    """Compare two `6144x6144` neuron Gram matrices (scale-invariant offdiag corr, sign acc, rms corr)."""
    Gc = 0.5 * (G_cand.to(dev).double() + G_cand.to(dev).double().T)
    Gr = 0.5 * (G_ref.to(dev).double() + G_ref.to(dev).double().T)
    dc = Gc.diagonal().clamp_min(1e-12).sqrt()
    dr = Gr.diagonal().clamp_min(1e-12).sqrt()
    dcn, drn = dc - dc.mean(), dr - dr.mean()
    rms_corr = float((dcn @ drn / (dcn.norm() * drn.norm()).clamp_min(1e-12)).item())

    Cc = (Gc / (dc.unsqueeze(1) * dc.unsqueeze(0))).clamp(-1.0, 1.0)
    Cr = (Gr / (dr.unsqueeze(1) * dr.unsqueeze(0))).clamp(-1.0, 1.0)
    M = Cc.shape[0]
    iu = torch.triu_indices(M, M, offset=1, device=dev)
    vc = Cc[iu[0], iu[1]]
    vr = Cr[iu[0], iu[1]]
    vcc, vrc = vc - vc.mean(), vr - vr.mean()
    pear = float((vcc @ vrc / (vcc.norm() * vrc.norm()).clamp_min(1e-12)).item())
    mae = float((vc - vr).abs().mean().item())
    m15 = vr.abs() > 0.15
    sign15 = float(((vc[m15] * vr[m15]) > 0).float().mean().item()) if m15.any() else 1.0
    return dict(
        offdiag_corr=round(pear, 5),
        offdiag_mae=round(mae, 5),
        sign_acc_gt15=round(sign15, 5),
        rms_corr=round(rms_corr, 5),
    )


# =============================================================================
# 3. Deterministic Controls: Shuffled Rungs & RMS-Matched Random Mud
# =============================================================================
def _set_layer_indices_(layers):
    for idx, blk in enumerate(layers):
        if hasattr(blk, "layer_idx"):
            blk.layer_idx = idx
        if hasattr(blk, "self_attn") and hasattr(blk.self_attn, "layer_idx"):
            blk.self_attn.layer_idx = idx
        if hasattr(blk, "linear_attn") and hasattr(blk.linear_attn, "layer_idx"):
            blk.linear_attn.layer_idx = idx


def make_shuffled_rungs_view_(text_model) -> List[nn.Module]:
    """Deterministically permute blocks `1..22` (fixed derangement), returning original list to restore."""
    orig = list(text_model.layers)
    L = len(orig)
    if L <= 3:
        return orig
    # Fixed deterministic derangement on middle rungs 1..L-2; update layer_types & layer_idx so cache stays valid!
    n_mid = L - 2
    perm = [((i * 7 + 5) % n_mid) + 1 for i in range(n_mid)]
    assert len(set(perm)) == n_mid, f"Non-bijective perm for n_mid={n_mid}"
    new_layers = [orig[0]] + [orig[p] for p in perm] + [orig[L - 1]]
    _set_layer_indices_(new_layers)
    text_model.layers = nn.ModuleList(new_layers)
    text_model.config.layer_types = [blk.block_type for blk in new_layers]
    return orig


@torch.no_grad()
def randomize_weights_matched_rms_(text_model, lm_head, seed: int = 20261203):
    """Replace all linear projection weights in-place with deterministic RMS-matched Gaussian noise ("weird mud")."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    for mod in (text_model, lm_head):
        for name, p in mod.named_parameters():
            if p.ndim >= 2:
                std = float(p.detach().float().std().item())
                if std > 0.0:
                    w_rand = torch.randn(p.shape, generator=gen, dtype=torch.float32) * std
                    p.copy_(w_rand.to(device=p.device, dtype=p.dtype))


# =============================================================================
# 4. Local Smoke Mode (Fast <5s Sanity Test Without Full 2B Model!)
# =============================================================================
def run_smoke_local():
    t0 = time.perf_counter()
    print("=== Mesh Map Phase 1: Local --smoke verification ===", flush=True)
    dev = torch.device("cpu")
    torch.manual_seed(42)
    W_emb = torch.randn(256, 32)
    th1 = build_stratified_dict_trailheads(W_emb, 32)
    th2 = build_stratified_dict_trailheads(W_emb, 32)
    assert np.array_equal(th1, th2), "Trailhead determinism failed!"
    u1 = weyl_uniforms(32, 16)
    u2 = weyl_uniforms(32, 16)
    assert np.array_equal(u1, u2), "Weyl uniform determinism failed!"
    X_mud = torch.randn(512, 32)
    # Construct sparse multi-branch + permanent-offset "statue" states
    v = torch.randn(1, 32)
    U = torch.randn(4, 32)
    z = torch.randn(512, 4) * (torch.rand(512, 4) < 0.08).float() * 4.0
    X_statue = 1.5 * v + z @ U
    g_mud = _cov_geometry_metrics(X_mud)
    g_stat = _cov_geometry_metrics(X_statue)
    assert g_stat["cen_eff_rank"] < g_mud["cen_eff_rank"] * 0.25, f"Expected sharper statue: {g_stat} vs {g_mud}"
    assert g_stat["offset_frac"] > g_mud["offset_frac"] * 3.0, f"Expected higher offset: {g_stat} vs {g_mud}"
    assert g_stat["med_kurtosis"] > g_mud["med_kurtosis"] * 2.0, f"Expected higher kurtosis: {g_stat} vs {g_mud}"
    print(f"  Smoke PASSED in {time.perf_counter() - t0:.2f}s! statue={g_stat} vs mud={g_mud}", flush=True)


# =============================================================================
# 5. Main Cluster Entrypoint
# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--model_path", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--eval_bundle", type=str, default="/tmp/gpu_scratch/m1_llm/eval_bundle.pt")
    ap.add_argument("--out_json", type=str, default="mesh_map_phase1_xray.json")
    ap.add_argument("--n_trails", type=int, default=256)
    ap.add_argument("--seq_len", type=int, default=128)
    ap.add_argument("--gen_bs", type=int, default=128)
    ap.add_argument("--xray_bs", type=int, default=16)
    args = ap.parse_args()

    if args.smoke:
        run_smoke_local()
        return

    set_exact_det()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mdtype = safe_best_dtype(dev)
    t_all = time.perf_counter()
    print(f"[Phase 1 X-Ray] dev={dev} dtype={mdtype} N={args.n_trails} T={args.seq_len}", flush=True)

    text_model, lm_head, _tok, cfg = lc.load_qwen35_text_backbone(args.model_path, dtype=mdtype, dev=str(dev))
    print(f"  Loaded Qwen3.5-2B: layers={cfg.num_hidden_layers} d={cfg.hidden_size} M={cfg.intermediate_size} V={cfg.vocab_size}", flush=True)

    # 1) Pure-weight stratified dictionary trailheads (zero text, zero randomness!)
    trailheads = build_stratified_dict_trailheads(text_model.embed_tokens.weight, args.n_trails)
    print(f"  Built {len(trailheads)} stratified dictionary trailheads (unique={len(set(trailheads.tolist()))})", flush=True)

    # 0.0 determinism proof on 4 short trails
    det_a, _ = walk_natural_trails(text_model, lm_head, trailheads[:4], seq_len=16, bs=4, dev=dev)
    det_b, _ = walk_natural_trails(text_model, lm_head, trailheads[:4], seq_len=16, bs=4, dev=dev)
    det_diff = int((det_a != det_b).sum().item())
    assert det_diff == 0, f"Determinism check failed: {det_diff} token diffs!"
    print(f"  [Determinism check] 0 token diffs across repeat natural-trail walk!", flush=True)

    # 2) Regime A: Trained Qwen3.5-2B walking its OWN exact natural trails (tau = 1.0, ZERO external text!)
    print("\n--- [1/4] Trained_Qwen_Nat1 (Exact Natural Trails, tau=1.0, zero knobs) ---", flush=True)
    ids_qwen, walk_qwen = walk_natural_trails(
        text_model, lm_head, trailheads, seq_len=args.seq_len, bs=args.gen_bs, stream_offset=0, dev=dev,
    )
    xray_qwen, grams_qwen = run_24rung_xray(
        text_model, lm_head, ids_qwen, bs=args.xray_bs, dev=dev, mdtype=mdtype, record_l22_gram=True,
    )
    print(
        f"  Trained_Qwen_Nat1 done ({walk_qwen['elapsed_sec']}s walk + {xray_qwen['elapsed_sec']}s xray) | "
        f"L22 cen_eff={xray_qwen['rungs'][23]['cen_eff_rank']} kurt={xray_qwen['rungs'][23]['med_kurtosis']} | "
        f"t=23 H_cond={xray_qwen['by_depth']['23']['H_cond_bits']}b top16={xray_qwen['by_depth']['23']['top16_mass']:.3f} | "
        f"t=127 H_cond={xray_qwen['by_depth']['127']['H_cond_bits']}b top16={xray_qwen['by_depth']['127']['top16_mass']:.3f}",
        flush=True,
    )

    # 3) Regime B (Observational Reference ONLY): Real 4-Domain Trails (64 each Prose/Code/Math/Foreign)
    xray_real, grams_real = None, None
    if os.path.exists(args.eval_bundle):
        print("\n--- [2/4] Ref_Real4Domain (Observational Comparison Ruler ONLY) ---", flush=True)
        eb = torch.load(args.eval_bundle, map_location="cpu", weights_only=False)
        ts = eb["test_suites"]
        per_dom = args.n_trails // 4
        real_ids = torch.cat([
            ts["prose"][:per_dom, :args.seq_len],
            ts["code"][:per_dom, :args.seq_len],
            ts["math"][:per_dom, :args.seq_len],
            ts["foreign_struct"][:per_dom, :args.seq_len],
        ], dim=0).long()
        xray_real, grams_real = run_24rung_xray(
            text_model, lm_head, real_ids, bs=args.xray_bs, dev=dev, mdtype=mdtype, record_l22_gram=True,
        )
        print(
            f"  Ref_Real4Domain done ({xray_real['elapsed_sec']}s) | "
            f"L22 cen_eff={xray_real['rungs'][23]['cen_eff_rank']} kurt={xray_real['rungs'][23]['med_kurtosis']} | "
            f"t=127 H_cond={xray_real['by_depth']['127']['H_cond_bits']}b top16={xray_real['by_depth']['127']['top16_mass']:.3f}",
            flush=True,
        )

    # Compare Trained_Qwen_Nat1 shallow (t<24) vs deep (t>=24) vs all on Rung 22 18.87M neuron pairs!
    l22_gram_cmp = {}
    if grams_real is not None and grams_qwen is not None:
        l22_gram_cmp["nat1_all_vs_real_all"] = compare_grams_fast(grams_qwen["all"], grams_real["all"], dev)
        if grams_qwen["shallow"] is not None:
            l22_gram_cmp["nat1_shallow_1_23_vs_real_all"] = compare_grams_fast(grams_qwen["shallow"], grams_real["all"], dev)
            l22_gram_cmp["nat1_deep_24_127_vs_real_all"] = compare_grams_fast(grams_qwen["deep"], grams_real["all"], dev)
            l22_gram_cmp["nat1_shallow_vs_nat1_deep"] = compare_grams_fast(grams_qwen["shallow"], grams_qwen["deep"], dev)
        print("  [Rung-22 18.87M Neuron-Pair Match vs Real4Domain]", json.dumps(l22_gram_cmp), flush=True)

    # Free grams before controls
    del grams_qwen, grams_real
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4) Regime C: Control 1 — Shuffled Rungs (exact same rung weights, scrambled order!)
    print("\n--- [3/4] Ctrl_ShuffledRungs (Same Weights, Scrambled Rung Order) ---", flush=True)
    orig_layers = make_shuffled_rungs_view_(text_model)
    ids_shuf, walk_shuf = walk_natural_trails(
        text_model, lm_head, trailheads, seq_len=args.seq_len, bs=args.gen_bs, stream_offset=0, dev=dev,
    )
    xray_shuf, _ = run_24rung_xray(
        text_model, lm_head, ids_shuf, bs=args.xray_bs, dev=dev, mdtype=mdtype, record_l22_gram=False,
    )
    # Restore original layer list cleanly before randomizing for Control 2
    _set_layer_indices_(orig_layers)
    text_model.layers = nn.ModuleList(orig_layers)
    text_model.config.layer_types = [blk.block_type for blk in orig_layers]
    print(
        f"  Ctrl_ShuffledRungs done ({walk_shuf['elapsed_sec']}s + {xray_shuf['elapsed_sec']}s) | "
        f"L22 cen_eff={xray_shuf['rungs'][23]['cen_eff_rank']} kurt={xray_shuf['rungs'][23]['med_kurtosis']} | "
        f"t=127 H_cond={xray_shuf['by_depth']['127']['H_cond_bits']}b top16={xray_shuf['by_depth']['127']['top16_mass']:.3f}",
        flush=True,
    )

    # 5) Regime D: Control 2 — Random "Weird Mud" (RMS-matched random weights, zero learned geometry!)
    print("\n--- [4/4] Ctrl_RandomMud (Matched-Scale Random Weights = 'Weird Mud') ---", flush=True)
    randomize_weights_matched_rms_(text_model, lm_head, seed=20261203)
    ids_mud, walk_mud = walk_natural_trails(
        text_model, lm_head, trailheads, seq_len=args.seq_len, bs=args.gen_bs, stream_offset=0, dev=dev,
    )
    xray_mud, _ = run_24rung_xray(
        text_model, lm_head, ids_mud, bs=args.xray_bs, dev=dev, mdtype=mdtype, record_l22_gram=False,
    )
    print(
        f"  Ctrl_RandomMud done ({walk_mud['elapsed_sec']}s + {xray_mud['elapsed_sec']}s) | "
        f"L22 cen_eff={xray_mud['rungs'][23]['cen_eff_rank']} kurt={xray_mud['rungs'][23]['med_kurtosis']} | "
        f"t=127 H_cond={xray_mud['by_depth']['127']['H_cond_bits']}b top16={xray_mud['by_depth']['127']['top16_mass']:.3f}",
        flush=True,
    )

    out = dict(
        device=str(dev),
        gpu_name=torch.cuda.get_device_name(dev) if torch.cuda.is_available() else "cpu",
        dtype=str(mdtype),
        n_trails=args.n_trails,
        seq_len=args.seq_len,
        det_token_diff=det_diff,
        l22_gram_comparison=l22_gram_cmp,
        regimes=dict(
            Trained_Qwen_Nat1=dict(walk=walk_qwen, xray=xray_qwen),
            Ref_Real4Domain=dict(xray=xray_real) if xray_real is not None else None,
            Ctrl_ShuffledRungs=dict(walk=walk_shuf, xray=xray_shuf),
            Ctrl_RandomMud=dict(walk=walk_mud, xray=xray_mud),
        ),
        elapsed_total_sec=round(time.perf_counter() - t_all, 1),
    )
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nSaved {args.out_json} in {out['elapsed_total_sec']}s!", flush=True)


if __name__ == "__main__":
    main()
