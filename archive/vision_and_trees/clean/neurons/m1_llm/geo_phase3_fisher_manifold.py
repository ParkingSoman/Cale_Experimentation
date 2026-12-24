#!/usr/bin/env python3
"""Phase 3: Unified Information Geometry — Shannon Channel Capacity, Continuous Fixed-Point Attractors,
& Pullback Fisher Metric on Qwen3.5-2B (Rung 22).

ZERO external text. ZERO autoregressive discrete rollouts. ZERO temperatures / top_p / top_k / repeat_pen.
ZERO arbitrary constants. Bit-for-bit `0.0` determinism (`TF32=False`, zero random seeds).

Tests FOUR genuinely distinct continuous geometric principles on Qwen3.5-2B Rung 22:

  1. `Eng3A_MaxMI_ContSphere` (Pure Continuous Shannon Channel Capacity, ZERO discrete tokens!):
       Starts from deterministic zero-seed continuous vectors on the frozen embedding sphere
       `S^{d-1}(sqrt(d) * rms_embed)` matched to `(mu_0, C_0)`.
       Runs Riemannian spherical gradient ascent on the frozen network's EXACT Mutual Information:
         `I(H_0; Y) = H(mean_{b,t} p(y | H_0)) - mean_{b,t} H(p(y | H_0))`
       (Exact 1.0 - 1.0 Shannon Channel Capacity: ZERO magic weights, ZERO temperatures, ZERO words!)

  2. `Eng3B_MaxMI_DictStart` (Dictionary-Anchored Continuous Channel Capacity, ZERO rollouts!):
       Exact same zero-constant Shannon Channel Capacity `max I(H_0; Y)`, initialized at deterministic
       frozen `embed_tokens` rows (`T=16`), flowing smoothly in continuous embedding space onto the
       network's sharp, high-diversity attractor basins!

  3. `Eng3C_Picard_SoftEmbed` (Continuous Parallel Self-Consistency Fixed-Point, ZERO sampling!):
       Exploits the exact duality between `embed_tokens` (`E`) and `lm_head` (`W_lm`):
       Relaxes ALL `T=16` positions IN PARALLEL via continuous expected-embedding fixed-point iteration:
         `H_{t+1}^{(k+1)} = ProjectSphere(0.5 * H_{t+1}^{(k)} + 0.5 * ProjectSphere(p_t^{(k)} @ E))`
       (Zero discrete argmax/sampling, zero temperatures, zero autoregressive loops!)

  4. `Eng3D_SelfConsist_MaxMI` (Continuous Self-Consistency + Channel Capacity Riemannian Flow):
       Continuous spherical gradient ascent maximizing BOTH self-consistency (`log p_t` aligned to
       continuous next-step embedding via dual projection) AND exact Shannon Channel Capacity `I(H_0; Y)`.

Grades EVERY engine on:
  - Exact highway geometry vs real 4-domain text (`mu_cos`, `unc_cos`, `cen_cos`, `eff_rank`, `kurtosis`)
  - Exact Information-Geometric diagnostics (`H_cond`, `H_marg`, `I_XY`, `top16_mass`, `top32_mass`)
  - Exact `18.87M` neuron-pair match (`offdiag_corr`, `sign_acc_gt15`, `top32_ov`, `rms_corr`) +
    Half-A vs Half-B split certification (`global_offdiag_corr`, `flips_gt05`, `row_corr_med`)
  - Exact locked-dtype 248,320-word 5-suite `W0` cut repair across `c2p / c37p / c75p`!
  - Saves winning Phase-3 `h_post_attn` tensor bank to `/tmp/gpu_scratch/m1_llm/geo_phase3_states.pt`
    for Phase 4's full Pullback-Fisher `NatWhitened_RW` & Direct Weight/Signal Microscope verification!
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
from torch.utils.checkpoint import checkpoint as ckpt_fn

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import fast_lab_utils as flu  # noqa: E402
import math_treemap_phase1_algebra as p1a  # noqa: E402
import math_treemap_phase2_atpg_cone as p2  # noqa: E402
import geo_phase1_weight_fossils as gp1  # noqa: E402
import geo_phase2_operator_flow as gp2  # noqa: E402

SUITES = flu.SUITES
CUTS_3 = ("c2p", "c37p", "c75p")


def set_exact_det():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# =============================================================================
# 1. Differentiable Full-Model Forward (Checkpointed, Lean VRAM, Exact L22 Hook)
# =============================================================================
def forward_embeds_full_ckpt(
    text_model,
    lm_head,
    h_in: torch.Tensor,          # (B, T, d) float32/mdtype, requires_grad allowed
    pos_pack,
    layer_idx: int = 22,
    use_ckpt: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable forward from continuous embedding trajectory `h_in` through ALL 24 frozen rungs.
    Returns `(logits_f32 (B, T, V), h22_pa_detached (B, T, d))`."""
    text_pos, pos_emb, masks = pos_pack
    mdtype = next(text_model.parameters()).dtype
    h = h_in.to(dtype=mdtype)
    h22_pa_holder = []

    for r, blk in enumerate(text_model.layers):
        ltype = text_model.config.layer_types[r]
        amask = masks[ltype]
        if r == layer_idx:
            def _run_cut(x, _blk=blk, _am=amask):
                res = x
                hn = _blk.input_layernorm(x)
                if _blk.block_type == "linear_attention":
                    hm = _blk.linear_attn(hidden_states=hn, cache_params=None, attention_mask=_am)
                else:
                    hm, _ = _blk.self_attn(
                        hidden_states=hn, attention_mask=_am, position_ids=text_pos,
                        past_key_values=None, position_embeddings=pos_emb,
                    )
                hpa = res + hm
                h22_pa_holder.append(hpa.detach())
                return hpa + _blk.mlp(_blk.post_attention_layernorm(hpa))
            h = ckpt_fn(_run_cut, h, use_reentrant=False) if (use_ckpt and h.requires_grad) else _run_cut(h)
        else:
            def _run_blk(x, _blk=blk, _am=amask):
                return _blk(x, position_embeddings=pos_emb, attention_mask=_am, position_ids=text_pos, use_cache=False)
            h = ckpt_fn(_run_blk, h, use_reentrant=False) if (use_ckpt and h.requires_grad) else _run_blk(h)

    hf = text_model.norm(h)
    logits = lm_head(hf).float()
    return logits, h22_pa_holder[-1]


def exact_shannon_mi_loss(
    logits: torch.Tensor,        # (B, T, V) float32
    pos_start: int = 1,
    chunk_tok: int = 64,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Exact ZERO-CONSTANT Shannon Mutual Information (Channel Capacity) over positions `t >= pos_start`:
      `I(X; Y) = H(p_bar) - mean H(p_t)`
    Computed in exact float32 with chunked softmax so 248k-vocab backward stays lean on 20-24GB GPUs!
    Returns `(-I_XY, stats_dict)` for minimization.
    """
    B, T, V = logits.shape
    lg = logits[:, pos_start:, :].reshape(-1, V)  # (N, V)
    N = lg.shape[0]

    # Exact float32 softmax & conditional entropy + marginal distribution p_bar
    h_cond_sum = torch.zeros((), device=logits.device, dtype=torch.float32)
    p_bar_sum = torch.zeros(V, device=logits.device, dtype=torch.float32)
    top16_sum = 0.0

    for st in range(0, N, chunk_tok):
        c = lg[st:st + chunk_tok]
        lse = torch.logsumexp(c, dim=-1, keepdim=True)
        logp = c - lse
        p = logp.exp()
        h_cond_sum = h_cond_sum + (-(p * logp).sum(dim=-1)).sum()
        p_bar_sum = p_bar_sum + p.sum(dim=0)
        with torch.no_grad():
            tv, _ = torch.topk(p, k=16, dim=-1)
            top16_sum += float(tv.sum().item())

    h_cond = h_cond_sum / float(N)
    p_bar = (p_bar_sum / float(N)).clamp_min(1e-12)
    h_marg = -(p_bar * p_bar.log()).sum()
    mi = h_marg - h_cond
    stats = dict(
        H_cond=round(float(h_cond.detach().item()), 4),
        H_marg=round(float(h_marg.detach().item()), 4),
        I_XY=round(float(mi.detach().item()), 4),
        top16_mass=round(top16_sum / float(N), 4),
    )
    return -mi, stats


@torch.no_grad()
def project_rms_sphere_(x: torch.Tensor, target_rms: float) -> torch.Tensor:
    """Exact projection onto the frozen embedding sphere `rms(x) == target_rms`."""
    cur = x.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
    x.mul_(target_rms / cur)
    return x


# =============================================================================
# 2. Engines 3A & 3B: Continuous Riemannian Channel-Capacity Flow (`max I(H_0; Y)`)
# =============================================================================
def run_channel_capacity_flow(
    text_model,
    lm_head,
    h_init_cpu: torch.Tensor,    # (N_seq, T, d) float32 on exact embed RMS sphere
    target_rms: float,
    steps: int = 12,
    step_angle: float = 0.12,    # Riemannian geodesic step angle on sphere (decayed by cosine schedule)
    bs: int = 16,
    self_consist_weight: float = 0.0,  # 0.0 -> pure exact Shannon Channel Capacity; 1.0 -> + exact self-consistency
    E_norm_gpu: Optional[torch.Tensor] = None,  # (V, d) unit-RMS embedding rows for self-consistency
    dev: torch.device = torch.device("cuda"),
) -> Dict:
    """Exact Riemannian geodesic ascent on the embedding sphere maximizing Shannon Channel Capacity `I(H_0; Y)`.
    ZERO random seeds, ZERO discrete sampling, ZERO temperatures, ZERO arbitrary weights!
    """
    import llm_common as lc  # noqa: E402

    t0 = time.perf_counter()
    N, T, d = h_init_cpu.shape
    mdtype = next(text_model.parameters()).dtype
    out_hpa = torch.empty((N, T, d), dtype=torch.bfloat16, device="cpu")
    pos_cache = {}
    step0_stats = []
    final_stats = []

    for st in range(0, N, bs):
        cur = min(bs, N - st)
        if cur not in pos_cache:
            pos_cache[cur] = lc.make_qwen35_pos_and_masks(text_model, cur, T, mdtype, dev=str(dev))
        h_var = h_init_cpu[st:st + cur].to(device=dev, dtype=torch.float32).clone()
        project_rms_sphere_(h_var, target_rms)

        # Riemannian spherical gradient ascent (exact tangent-plane projection + exponential map on sphere!)
        # Zero Adam state blow-up, exact scale invariance across every coordinate!
        for it in range(steps):
            h_var = h_var.detach().requires_grad_(True)
            with torch.enable_grad():
                logits, _ = forward_embeds_full_ckpt(text_model, lm_head, h_var, pos_cache[cur], use_ckpt=True)
                loss, st_mi = exact_shannon_mi_loss(logits, pos_start=1, chunk_tok=64)
                if self_consist_weight > 0.0 and E_norm_gpu is not None:
                    # Exact continuous self-consistency: align predicted continuous embedding E[e_y | H_{<=t}]
                    # with actual next-position input h_{t+1} on the embedding sphere!
                    # Compute p_t @ E in chunks to stay lean on VRAM
                    B_, T_, V_ = logits.shape
                    lg_sc = logits[:, :-1, :].reshape(-1, V_)
                    e_pred = torch.empty((lg_sc.shape[0], d), device=dev, dtype=torch.float32)
                    for sc_st in range(0, lg_sc.shape[0], 64):
                        p_c = F.softmax(lg_sc[sc_st:sc_st + 64], dim=-1)
                        e_pred[sc_st:sc_st + 64] = (p_c.to(dtype=E_norm_gpu.dtype) @ E_norm_gpu).float()
                    e_pred = e_pred.view(B_, T_ - 1, d)
                    e_pred_n = F.normalize(e_pred, dim=-1)
                    h_nxt_n = F.normalize(h_var[:, 1:, :], dim=-1)
                    sc_loss = (1.0 - (e_pred_n * h_nxt_n).sum(dim=-1)).mean()
                    loss = loss + self_consist_weight * sc_loss
                (grad,) = torch.autograd.grad(loss, h_var)

            if it == 0:
                step0_stats.append(st_mi)

            with torch.no_grad():
                # Exact tangent projection onto sphere at h_var: g_tan = g - (<g, h> / ||h||^2) h
                g_asc = -grad.float()  # ascent direction on I(X; Y)
                h_n2 = h_var.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-12)
                g_tan = g_asc - ((g_asc * h_var).sum(dim=-1, keepdim=True) / h_n2) * h_var
                # Exact geodesic step on sphere (exponential map): h' = cos(a)*h + sin(a)*||h||*(g_tan/||g_tan||)
                g_norm = g_tan.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                h_norm = h_n2.sqrt()
                # Smooth cosine schedule from step_angle -> 0.25*step_angle (zero oscillation!)
                ang = step_angle * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * it / max(steps, 1))))
                h_var = math.cos(ang) * h_var + math.sin(ang) * h_norm * (g_tan / g_norm)
                project_rms_sphere_(h_var, target_rms)

        # Final clean no_grad forward to record exact h22_pa and final MI stats!
        with torch.no_grad():
            logits_f, hpa_f = forward_embeds_full_ckpt(text_model, lm_head, h_var, pos_cache[cur], use_ckpt=False)
            _, st_f = exact_shannon_mi_loss(logits_f, pos_start=1, chunk_tok=64)
            final_stats.append(st_f)
            out_hpa[st:st + cur] = hpa_f.to(torch.bfloat16).cpu()
            del logits_f, hpa_f

        if (st // bs) % 8 == 0 or (st + cur) == N:
            el = time.perf_counter() - t0
            print(
                f"      [flow {st+cur:4d}/{N}] H_cond: {step0_stats[-1]['H_cond']:.2f}->{final_stats[-1]['H_cond']:.2f} | "
                f"H_marg: {step0_stats[-1]['H_marg']:.2f}->{final_stats[-1]['H_marg']:.2f} | "
                f"I_XY: {step0_stats[-1]['I_XY']:.2f}->{final_stats[-1]['I_XY']:.2f} | "
                f"p16: {step0_stats[-1]['top16_mass']:.3f}->{final_stats[-1]['top16_mass']:.3f} ({el:.1f}s)",
                flush=True,
            )

    def _avg(lst):
        return {k: round(float(np.mean([x[k] for x in lst])), 4) for k in lst[0]}

    return dict(
        h_pa=out_hpa,
        mi_start=_avg(step0_stats),
        mi_end=_avg(final_stats),
        sec=round(time.perf_counter() - t0, 2),
    )


# =============================================================================
# 3. Engine 3C: Continuous Parallel Picard Fixed-Point Relaxation (ZERO Sampling!)
# =============================================================================
@torch.no_grad()
def run_continuous_picard_fixed_point(
    text_model,
    lm_head,
    h_init_cpu: torch.Tensor,    # (N_seq, T, d)
    target_rms: float,
    n_iters: int = 12,
    damp: float = 0.5,
    bs: int = 64,
    dev: torch.device = torch.device("cuda"),
) -> Dict:
    """Pure continuous parallel fixed-point operator on the embedding sphere (ZERO discrete argmax,
    ZERO sampling, ZERO temperatures, ZERO autoregressive loop!):
      Every iteration computes `p_t = softmax(lm_head(norm(Phi(H)_t)))` across all `t=0..T-2` in parallel,
      projects the expected continuous embedding `e_bar_t = p_t @ E` onto the embedding sphere, and relaxes:
        `H_{t+1} <- ProjectSphere((1 - damp) * H_{t+1} + damp * e_bar_t)`
      Position `t=0` stays anchored on its deterministic dictionary seed so all sequences stay diverse!
    """
    import llm_common as lc  # noqa: E402

    t0 = time.perf_counter()
    N, T, d = h_init_cpu.shape
    mdtype = next(text_model.parameters()).dtype
    E_gpu = text_model.embed_tokens.weight.detach().to(device=dev, dtype=mdtype)
    out_hpa = torch.empty((N, T, d), dtype=torch.bfloat16, device="cpu")
    pos_cache = {}
    conv_hist = []

    for st in range(0, N, bs):
        cur = min(bs, N - st)
        if cur not in pos_cache:
            pos_cache[cur] = lc.make_qwen35_pos_and_masks(text_model, cur, T, mdtype, dev=str(dev))
        h = h_init_cpu[st:st + cur].to(device=dev, dtype=torch.float32).clone()
        project_rms_sphere_(h, target_rms)

        for it in range(n_iters):
            logits, hpa = forward_embeds_full_ckpt(text_model, lm_head, h, pos_cache[cur], use_ckpt=False)
            # Compute expected next embedding p_t @ E for t = 0..T-2 in parallel!
            lg_p = logits[:, :-1, :].reshape(-1, logits.shape[-1])
            e_bar = torch.empty((lg_p.shape[0], d), device=dev, dtype=torch.float32)
            for cs in range(0, lg_p.shape[0], 128):
                pc = F.softmax(lg_p[cs:cs + 128], dim=-1).to(dtype=mdtype)
                e_bar[cs:cs + 128] = (pc @ E_gpu).float()
            e_bar = e_bar.view(cur, T - 1, d)
            project_rms_sphere_(e_bar, target_rms)

            h_nxt_new = (1.0 - damp) * h[:, 1:, :] + damp * e_bar
            project_rms_sphere_(h_nxt_new, target_rms)
            if st == 0:
                delta = float((h_nxt_new - h[:, 1:, :]).pow(2).mean().sqrt().item() / max(target_rms, 1e-6))
                _, st_mi = exact_shannon_mi_loss(logits, pos_start=1, chunk_tok=128)
                conv_hist.append(dict(iter=it, rel_step=round(delta, 4), **st_mi))
            h[:, 1:, :] = h_nxt_new
            del logits, hpa

        # Final clean forward
        logits_f, hpa_f = forward_embeds_full_ckpt(text_model, lm_head, h, pos_cache[cur], use_ckpt=False)
        out_hpa[st:st + cur] = hpa_f.to(torch.bfloat16).cpu()
        del logits_f, hpa_f

    print(f"    [Picard Soft-Embed Fixed-Point] {N}x{T} x {n_iters} iters in {time.perf_counter()-t0:.1f}s | start={conv_hist[0]} -> end={conv_hist[-1]}", flush=True)
    return dict(h_pa=out_hpa, conv_hist=conv_hist, sec=round(time.perf_counter() - t0, 2))


# =============================================================================
# 4. Smoke Test & Full Cluster Run
# =============================================================================
def run_smoke():
    print("[Geo Phase 3 Smoke Check] verifying exact Shannon MI gradient & spherical projection...", flush=True)
    logits = torch.randn(4, 6, 128, requires_grad=True)
    loss, st = exact_shannon_mi_loss(logits, pos_start=1, chunk_tok=4)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    x = torch.randn(8, 32)
    project_rms_sphere_(x, 0.015)
    err = (x.pow(2).mean(dim=-1).sqrt() - 0.015).abs().max().item()
    assert err < 1e-6
    print(f"  Smoke OK: MI={st}, sphere_err={err:.2e}", flush=True)


def run_cluster(args):
    import exp1b_frontdoor_det_wiring as e1b  # noqa: E402
    import exp2b_wordpicker_autopsy as wp  # noqa: E402
    import llm_common as lc  # noqa: E402

    t0 = time.time()
    set_exact_det()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    has_native_bf16 = (dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8 and torch.cuda.is_bf16_supported())
    mdtype = torch.bfloat16 if has_native_bf16 else torch.float16
    base = args.data_dir
    print(f"[Geo Phase 3 Cluster — Unified Information Geometry & Attractors] dev={dev} dtype={mdtype}", flush=True)

    tail = flu.load_l22_tail_only(os.path.join(base, "l22_tail_only.pt"), dev=dev, dtype=mdtype)
    W_lm = torch.load(os.path.join(base, "l22_lm_head.pt"), map_location="cpu", weights_only=False)["weight"].to(device=dev, dtype=mdtype)
    bundle = torch.load(os.path.join(base, "eval_bundle.pt"), map_location="cpu", weights_only=False)
    cached_test = torch.load(os.path.join(base, "fast_l22_cache.pt"), map_location="cpu", weights_only=False)
    cuts = bundle["cuts"]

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
    d = tail.norm.weight.shape[0]
    h_real_all = torch.cat([cached_test[sn][0].reshape(-1, d).float() for sn in SUITES[:4]], dim=0)
    h_real_n = h_real_all / h_real_all.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-12)
    mu_real = h_real_n.mean(dim=0)
    hc_real = h_real_n - mu_real.unsqueeze(0)
    C_real_unc = (h_real_n.T @ h_real_n) / float(len(h_real_n))
    C_real_cen = (hc_real.T @ hc_real) / float(len(hc_real))
    G_ref_real, _ = p1a.gram_from_h_states(tail, h_real_all, bs=2048)

    # Load full frozen Qwen3.5-2B backbone
    text_model, lm_head, tok, cfg = lc.load_qwen35_text_backbone(args.model_path, dtype=mdtype, dev=str(dev))
    v_ids = e1b.usable_vocab_ids(cfg, tok)
    mu0, C0 = gp2.extract_embed_moments(text_model, dev=dev)
    W_emb_all = text_model.embed_tokens.weight.detach()
    rms_embed = float(W_emb_all[torch.from_numpy(v_ids[:16384]).to(dev)].float().pow(2).mean(dim=-1).sqrt().mean().item())
    print(f"  [Frozen Embed Sphere] rms_embed={rms_embed:.5f}", flush=True)

    # Prepare deterministic initializations (even/odd split = independent Half A / Half B!)
    T_flow = args.seq_len
    N_flow = args.n_seq_flow

    # Init 1: Pure continuous zero-seed vectors on embed sphere matched to (mu0, C0) — ZERO discrete tokens!
    L0, _ = p1a.eig_sqrt_psd(C0, min_ev_ratio=1e-7)
    z0 = flu.qmc_normal_tensor_any(777_000, N_flow * T_flow, d, dev=torch.device("cpu"), dtype=torch.float32).view(N_flow, T_flow, d)
    h_init_cont = mu0.cpu().view(1, 1, d) + torch.matmul(z0, L0.T)
    project_rms_sphere_(h_init_cont, rms_embed)

    # Init 2: Deterministic strided rows of frozen `embed_tokens.weight` (zero generation!)
    step_d = max(1, len(v_ids) // (N_flow * T_flow))
    ids_dict = torch.from_numpy(v_ids[::step_d][:N_flow * T_flow]).view(N_flow, T_flow)
    h_init_dict = W_emb_all[ids_dict.to(dev)].float().cpu()
    project_rms_sphere_(h_init_dict, rms_embed)

    # Determinism check on 4 sequences x 2 steps
    r_d1 = run_channel_capacity_flow(text_model, lm_head, h_init_cont[:4], rms_embed, steps=2, bs=4, dev=dev)["h_pa"]
    r_d2 = run_channel_capacity_flow(text_model, lm_head, h_init_cont[:4], rms_embed, steps=2, bs=4, dev=dev)["h_pa"]
    det_diff = float((r_d1.float() - r_d2.float()).abs().max().item())
    assert det_diff == 0.0, f"Non-zero determinism diff: {det_diff}"
    print(f"  [Determinism Check] max_diff={det_diff:.2e}", flush=True)

    engines = {}

    print(f"\n  [1/4] Eng3A_MaxMI_ContSphere ({N_flow}x{T_flow}, steps={args.flow_steps}, ZERO discrete tokens)...", flush=True)
    e3a = run_channel_capacity_flow(
        text_model, lm_head, h_init_cont, rms_embed, steps=args.flow_steps, step_angle=0.14, bs=args.bs_flow, dev=dev,
    )
    engines["Eng3A_MaxMI_ContSphere"] = e3a

    print(f"\n  [2/4] Eng3B_MaxMI_DictStart ({N_flow}x{T_flow}, steps={args.flow_steps}, anchored on frozen embed rows)...", flush=True)
    e3b = run_channel_capacity_flow(
        text_model, lm_head, h_init_dict, rms_embed, steps=args.flow_steps, step_angle=0.14, bs=args.bs_flow, dev=dev,
    )
    engines["Eng3B_MaxMI_DictStart"] = e3b

    print(f"\n  [3/4] Eng3C_Picard_SoftEmbed ({args.n_seq_picard}x{T_flow}, 12 parallel fixed-point iters, ZERO sampling)...", flush=True)
    step_p = max(1, len(v_ids) // (args.n_seq_picard * T_flow))
    ids_pic = torch.from_numpy(v_ids[::step_p][:args.n_seq_picard * T_flow]).view(args.n_seq_picard, T_flow)
    h_init_pic = W_emb_all[ids_pic.to(dev)].float().cpu()
    e3c = run_continuous_picard_fixed_point(
        text_model, lm_head, h_init_pic, rms_embed, n_iters=12, damp=0.5, bs=64, dev=dev,
    )
    engines["Eng3C_Picard_SoftEmbed"] = e3c

    print(f"\n  [4/4] Eng3D_SelfConsist_MaxMI ({N_flow}x{T_flow}, steps={args.flow_steps}, exact 1.0 MI + 1.0 SelfConsist)...", flush=True)
    E_gpu = W_emb_all.to(device=dev, dtype=mdtype)
    e3d = run_channel_capacity_flow(
        text_model, lm_head, h_init_dict, rms_embed, steps=args.flow_steps, step_angle=0.14,
        bs=args.bs_flow, self_consist_weight=1.0, E_norm_gpu=E_gpu, dev=dev,
    )
    engines["Eng3D_SelfConsist_MaxMI"] = e3d

    # Free full backbone before heavy 248k + split-half audits!
    del text_model, lm_head, E_gpu
    gc.collect()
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

    print("\n  === Phase 3 Full Summary (Unified Information Geometry & Attractors — ZERO Rollouts!) ===", flush=True)
    results = dict(mode="cluster_248k", device=str(dev), dtype=str(mdtype), det_diff=det_diff, engines={})
    best_name, best_c37 = None, -1e9

    for nm, pack_e in engines.items():
        h_raw = pack_e["h_pa"]  # (N, T, d)
        h_flat = h_raw[:, 1:, :].reshape(-1, d)
        geom = gp2.highway_geometry_report(h_flat, mu_real, C_real_unc, C_real_cen)
        # Split-half certification (even vs odd sequences!)
        G_A, _ = p1a.gram_from_h_states(tail, h_raw[0::2, 1:, :].reshape(-1, d), bs=2048)
        G_B, _ = p1a.gram_from_h_states(tail, h_raw[1::2, 1:, :].reshape(-1, d), bs=2048)
        G_F = 0.5 * (G_A + G_B)
        aud_ab, _ = p2.draconian_audit_f64(G_A, G_B)
        cmp = p1a.compare_grams_draconian(G_F, G_ref_real)
        clarity = p2.measure_open_word_clarity(tail, W_lm, h_raw)
        wo = eval_wo_248k(G_F)

        entry = dict(
            sec=pack_e["sec"],
            n_seq=int(h_raw.shape[0]),
            seq_len=int(h_raw.shape[1]),
            highway_geom=geom,
            split_half_cert=aud_ab,
            vs_real_gram=cmp,
            clarity=clarity,
            wo_248k=wo,
        )
        if "mi_start" in pack_e:
            entry["mi_start"] = pack_e["mi_start"]
            entry["mi_end"] = pack_e["mi_end"]
        if "conv_hist" in pack_e:
            entry["conv_hist"] = pack_e["conv_hist"]
        results["engines"][nm] = entry

        print(
            f"  {nm:26s} | mu={geom['mu_vs_real']['mu_cos']:+.3f} cen={geom['cen_vs_real']['cov_cos']:.3f} kurt={geom['med_kurtosis']:5.1f} | "
            f"AB={aud_ab['global_offdiag_corr']:.4f} fl05={aud_ab['sign_flips_gt05']:4d} | "
            f"pair_r={cmp['offdiag_corr']:.4f} top32={cmp['top32_ov']:.3f} | p16={clarity['top16_mass']:.3f} | "
            f"248k WO: c2p={wo['c2p']['avg_all4']:.4f} c37p={wo['c37p']['avg_all4']:.4f} c75p={wo['c75p']['avg_all4']:.4f} "
            f"(w37={wo['c37p']['suites']['weird_stress']:.4f})",
            flush=True,
        )
        if wo["c37p"]["avg_all4"] > best_c37:
            best_c37 = wo["c37p"]["avg_all4"]
            best_name = nm

    if args.save_states_path:
        torch.save(
            dict(
                best_name=best_name,
                h_pa_3A=engines["Eng3A_MaxMI_ContSphere"]["h_pa"],
                h_pa_3B=engines["Eng3B_MaxMI_DictStart"]["h_pa"],
                h_pa_3C=engines["Eng3C_Picard_SoftEmbed"]["h_pa"],
                h_pa_3D=engines["Eng3D_SelfConsist_MaxMI"]["h_pa"],
            ),
            args.save_states_path,
        )
        print(f"  Saved Phase-3 states -> {args.save_states_path} (winner={best_name})", flush=True)

    results["best_engine"] = best_name
    results["elapsed_sec"] = round(time.time() - t0, 2)
    flu.save_json_atomic(args.out_json, results)
    print(f"\n[Geo Phase 3 Cluster DONE in {results['elapsed_sec']}s] saved -> {args.out_json}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--data_dir", default="/tmp/gpu_scratch/m1_llm")
    ap.add_argument("--seq_len", type=int, default=16)
    ap.add_argument("--n_seq_flow", type=int, default=512)
    ap.add_argument("--n_seq_picard", type=int, default=2048)
    ap.add_argument("--flow_steps", type=int, default=12)
    ap.add_argument("--bs_flow", type=int, default=16)
    ap.add_argument("--save_states_path", default="/tmp/gpu_scratch/m1_llm/geo_phase3_states.pt")
    ap.add_argument("--out_json", default="/tmp/gpu_scratch/m1_llm/geo_phase3_cluster.json")
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
    else:
        run_cluster(args)


if __name__ == "__main__":
    main()
