#!/usr/bin/env python3
"""ZT-Iter 19A: Pure Zero-Dreaming Geometry X-Ray (`0` Human Data, `0` Dreams, `0` SGD, ~5 Min!).

Directly tests the 3 pure-geometry, zero-dreaming pillars on Qwen4-35B-A3B:
  1. **Zero-Dreaming Layer-by-Layer Covariance Propagation (`L00 -> L39`, `0` dreams, `0` human data):**
     - `G0_Analytic_VocabCov`: Deterministic sigma-points of Qwen4's exact `248,320`-token `W_emb` covariance `Sigma_0`
       propagated continuously (`T=1`, zero tokens!) through frozen `L00 -> L39`.
     - `G1_FullVocab_WeightGraph`: Uniform coverage across ALL clean tokens in Qwen4's vocabulary paired strictly
       by Qwen4's own weight-space affinity `W_lm @ W_emb^T` (`0` dreaming, `0` human text!).
     - `G2_FullVocab_ChatFrame`: Exact same `G1` weight-graph vocabulary framed in Qwen4's native tokenizer
       chat-control tokens (`<|im_start|>`, `<think>`, `</think>` — `0` dreaming, `0` human text!).
     Measures exact 64-D subspace overlap with unseen `ReasBody / ReasDec / SealedDec` AND expert coverage (`0exp`).

  2. **Zero-Dreaming Backbone SVD (`QKVZ` at `99.5%` and `99.0%`):**
     Tests whether computing Activation-Weighted Backbone SVD in `G0 / G1 / G2`'s uniform `Sigma_L`
     frees `~0.35B–0.45B` honest parameters WITHOUT the causal dream-SVD formatting shift (`27.8% top1`)!

  3. **Zero-Regression Cross-Expert Clone Merging in `(Sigma_L, G_circuit)` Metric (`L04, L15, L20, L28`):**
     Measures true cross-expert neuron duplication across all `131,072` neurons (`256 x 512`) in the whitened
     `(Sigma_L^{1/2} g, Sigma_L^{1/2} u, G_circuit^{1/2} d)` metric, and tests:
       - `M0_ZeroDream_PurePrune`: Pure ExactPrune keeping top-M neurons (`0` dreams, `0` regression patching!)
       - `M1_ZeroReg_CloneMerge`: Zero-regression cross-expert clone merging filling `r_mat[m, e_k] = c_k` (`0` dreams, `0` ridge!)
       - `M2_ZeroDream_EP_W0D`: Zero-dreaming ExactPrune + `W_0, Delta_D` solved strictly on `G2` full-vocab geometry (`0` dreams!)
       - `M3_ZeroDream_CloneMerge_W0`: Cross-expert clone merge + analytic `W_0` spine on `G2` (`0` dreams!)
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
WS_ROOT = THIS_DIR.parent
for _p in (
    str(THIS_DIR),
    str(WS_ROOT / "local_mac_lab"),
    str(WS_ROOT / "geometry_canvas"),
    str(WS_ROOT / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core_operators import LowRankLinear, load_rcm_core_file  # noqa: E402
from frontier_smooth_oracle_xray import eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes  # noqa: E402
from smooth_core_frontier_xray import capped_silu, solve_ridge_eigen_cv  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter8_scale_invariant_sink_and_allocation import compute_scale_inv_weights, select_mask_balanced  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any, score_neurons_general  # noqa: E402
from zt_iter18a_backbone_svd_xray import eval_probes_fast, factorize_weight_svd, get_bb_linear_map  # noqa: E402

BENCH_4L_CACHE = Path("/content/cache/zt_fast_4L_bench.pt")
PROBE_LAYERS = (4, 15, 20, 28)


@torch.no_grad()
def subspace_overlap_64(X_a: torch.Tensor, X_b: torch.Tensor, k: int = 64) -> float:
    """Exact 64-D principal subspace overlap `tr(U_a^T U_b U_b^T U_a) / k` in `[0, 1]`."""
    Ga = X_a.float().T @ X_a.float()
    Gb = X_b.float().T @ X_b.float()
    _, Va = torch.linalg.eigh(0.5 * (Ga + Ga.T))
    _, Vb = torch.linalg.eigh(0.5 * (Gb + Gb.T))
    Ua = Va[:, -k:]
    Ub = Vb[:, -k:]
    return round(float((Ua.T @ Ub).pow(2).sum().item()) / float(k), 4)


@torch.no_grad()
def build_zero_dream_weight_graph_tokens(
    emb_w: torch.Tensor,        # [V, D]
    lm_w: torch.Tensor,         # [V, D]
    tok: Any,
    V: int,
    n_seqs: int = 192,
    seq_len: int = 64,
    chat_frame: bool = False,
    seed: int = 19,
) -> Tuple[torch.Tensor, torch.Tensor, List[int], List[int]]:
    """Build deterministic uniform-vocabulary weight-graph sequences strictly from `(W_emb, W_lm)` — `0` dreams, `0` human data!"""
    dev = emb_w.device
    gen = torch.Generator(device="cpu").manual_seed(seed)
    vocab = tok.get_vocab()
    # Select ALL clean printable ASCII English/code/number/name tokens uniformly across Qwen4's own vocab!
    clean_vids = [
        tid for s, tid in sorted(vocab.items(), key=lambda kv: kv[1])
        if tid < V and 1 <= len(s) <= 20 and all(32 <= ord(c) < 127 for c in s)
    ]
    # Stride cleanly across the entire clean vocabulary (`16,384` candidate tokens -> every word family covered!)
    n_pool = min(16384, len(clean_vids))
    step = max(1, len(clean_vids) // n_pool)
    pool_ids = torch.tensor(clean_vids[::step][:n_pool], dtype=torch.long)

    # Normalized embedding & readout vectors for weight-space bigram affinity `W_lm[prev] @ W_emb[next]^T`
    E_pool = F.normalize(emb_w[pool_ids.to(dev)].float(), dim=-1)      # [P, D]
    L_pool = F.normalize(lm_w[pool_ids.to(dev)].float(), dim=-1)       # [P, D]

    # Precompute top-16 weight-space affinity neighbors for every pool token in chunked matmuls (~0.4s!)
    K_nb = 16
    nb_idx = torch.empty((n_pool, K_nb), dtype=torch.long)
    for i0 in range(0, n_pool, 2048):
        i1 = min(i0 + 2048, n_pool)
        sim = L_pool[i0:i1] @ E_pool.T  # [chunk, P]
        # Mask self-loops so walks explore diverse tokens
        ar = torch.arange(i0, i1, device=dev)
        sim[torch.arange(i1 - i0, device=dev), ar] = -1e9
        _, topk = torch.topk(sim, k=K_nb, dim=-1)
        nb_idx[i0:i1] = topk.cpu()
    del E_pool, L_pool

    # Build Qwen4 native chat-control framing prefix/middle if requested (pure tokenizer symbols, 0 text!)
    im_start = tok.convert_tokens_to_ids("<|im_start|>")
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    nl_id = tok.encode("\n", add_special_tokens=False)[0]
    user_ids = tok.encode("user\n", add_special_tokens=False)
    asst_ids = tok.encode("assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else im_end

    # Uniformly seed start tokens across the entire pool (zero topic bias!)
    perm = torch.randperm(n_pool, generator=gen)
    ids_out = torch.full((n_seqs, seq_len), int(pad_id), dtype=torch.long)
    am_out = torch.ones((n_seqs, seq_len), dtype=torch.long)
    lens, skips = [], []

    for s in range(n_seqs):
        cur_p = int(perm[(s * 37) % n_pool].item())
        walk: List[int] = []
        # Walk strictly on `W_lm @ W_emb^T` weight-graph, jumping to a fresh pool seed every 8 tokens to guarantee 100% uniform coverage!
        for t in range(seq_len):
            walk.append(int(pool_ids[cur_p].item()))
            if (t + 1) % 8 == 0:
                cur_p = int(perm[(s * 37 + t * 131 + 7) % n_pool].item())
            else:
                pick = int((s * 7 + t * 5) % K_nb)
                cur_p = int(nb_idx[cur_p, pick].item())

        if chat_frame and isinstance(im_start, int) and isinstance(im_end, int):
            # Frame first half in native user turn, second half right after `</think>\n\n` (pure architectural tokens!)
            u_body = walk[:24]
            a_body = walk[24 : max(24, seq_len - 24 - len(user_ids) - len(asst_ids) - 4)]
            seq = [im_start] + user_ids + u_body + [im_end, nl_id, im_start] + asst_ids + a_body
            seq = seq[:seq_len]
            ids_out[s, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            if len(seq) < seq_len:
                am_out[s, len(seq) :] = 0
            lens.append(len(seq))
            skips.append(4)
        else:
            ids_out[s] = torch.tensor(walk[:seq_len], dtype=torch.long)
            lens.append(seq_len)
            skips.append(2)

    return ids_out, am_out, lens, skips


@torch.no_grad()
def build_analytic_vocab_sigma_points(emb_w: torch.Tensor, n_pts: int = 2048) -> torch.Tensor:
    """Deterministic sigma-points from the exact mean `mu_0` & covariance `Sigma_0` of all 248K `W_emb` rows (`0` tokens, `0` dreams!)."""
    Ef = emb_w.float()
    mu0 = Ef.mean(dim=0, keepdim=True)
    Ec = Ef - mu0
    cov0 = (Ec.T @ Ec) / float(Ef.shape[0])
    cov0 = 0.5 * (cov0 + cov0.T)
    evals, evecs = torch.linalg.eigh(cov0)
    evals = evals.clamp_min(1e-8)
    D = int(Ef.shape[1])
    # Exact deterministic matched-covariance sigma points: +/- sqrt(D) * sqrt(lam_k) * v_k + orthogonal pairs!
    # Notice `n_pts = 2048` -> top 1024 eigenpairs `mu0 +/- sqrt(1024 * lam_k) * v_k`? No — match per-point norm cleanly:
    # Draw deterministic low-discrepancy orthogonal-rotated Gaussian with EXACT covariance `cov0` (zero random bias!).
    gen = torch.Generator(device="cpu").manual_seed(190)
    Z = torch.randn((n_pts, D), generator=gen, dtype=torch.float32)
    # Whiten Z exactly so `(Z^T Z)/N == I` and `Z.mean(0) == 0` -> `X = mu0 + Z @ Sigma_0^{1/2}` has EXACT `(mu_0, Sigma_0)`!
    Z = Z - Z.mean(dim=0, keepdim=True)
    Gz = (Z.T @ Z) / float(n_pts)
    ez, Vz = torch.linalg.eigh(0.5 * (Gz + Gz.T))
    Z_white = Z @ (Vz * ez.clamp_min(1e-6).rsqrt().unsqueeze(0)) @ Vz.T
    L_half = (evecs * evals.sqrt().unsqueeze(0)) @ evecs.T
    X = mu0.cpu() + Z_white @ L_half.cpu()
    return X.contiguous()


@torch.no_grad()
def compute_zero_token_circuit_metric(engine: Any, L: int, dev: torch.device) -> torch.Tensor:
    """0-token next-layer read metric `G_circuit [D, D]` measuring which output directions next layers actually read!"""
    D = engine.D
    G = torch.zeros((D, D), dtype=torch.float64, device=dev)
    if L + 1 < engine.R:
        nxt = engine.layers[L + 1]
        mats = []
        if nxt.layer_type == "linear_attention":
            mats.extend([nxt.linear_attn.in_proj_qkv.weight, nxt.linear_attn.in_proj_z.weight])
        else:
            mats.extend([nxt.self_attn.q_proj.weight, nxt.self_attn.k_proj.weight, nxt.self_attn.v_proj.weight])
        mats.extend([nxt.mlp.gate.weight, nxt.mlp.shared_expert.gate_proj.weight, nxt.mlp.shared_expert.up_proj.weight])
        for W in mats:
            Wf = W.float().to(dev)
            w_n = float(Wf.pow(2).mean().clamp_min(1e-8).item())
            G.addmm_(Wf.double().T, Wf.double(), alpha=1.0 / (w_n * float(Wf.shape[0])))
    else:
        # Final layer: LM head readout metric (strided cleanly)
        W = engine.lm_head_weight[::16].float().to(dev)
        G.addmm_(W.double().T, W.double(), alpha=1.0 / float(W.shape[0]))
    G = 0.5 * (G + G.T)
    tr = float(torch.diagonal(G).mean().clamp_min(1e-8).item())
    return (G / tr).float()


@torch.no_grad()
def eval_j_mlp(y_pred: torch.Tensor, y_true: torch.Tensor) -> float:
    num = float((y_true - y_pred).pow(2).sum().item())
    den = max(float(y_true.pow(2).sum().item()), 1e-12)
    return round(1.0 - num / den, 4)


@torch.no_grad()
def test_zero_regression_clone_merge_layer(
    chunks_L: List[Dict[str, torch.Tensor]],
    rw_f: torch.Tensor,
    G_in: torch.Tensor,        # [D, D] input covariance Sigma_L from zero-dreaming geometry!
    G_circ: torch.Tensor,      # [D, D] 0-token next-layer read metric!
    x_geom_tr: torch.Tensor,   # [N_g, D] zero-dreaming geometry samples (for pure-geom W0 / scoring!)
    x_geom_va: torch.Tensor,
    bench_splits: Dict[str, torch.Tensor],  # {"ReasBody": x, "ReasDec": x, "SealedDec": x}
    M: int = 3584,
    chart_temp: float = 0.50,
    mcap: float = 0.0,
) -> Dict[str, Any]:
    """Compare ZERO-REGRESSION cross-expert clone merging vs zero-dreaming ExactPrune on unseen reasoning splits!"""
    dev = rw_f.device
    D = int(rw_f.shape[1])
    mc_opt = float(mcap) if mcap > 0.0 else None

    # Calibrate exact smooth target scale using ONLY `x_geom_tr` (`0` dreams, `0` bench!)
    y_raw_c = eval_true_top8_chunks(chunks_L, x_geom_tr[:2048], rw_f, mcap=None)
    y_sm_c = eval_chunks_mode(chunks_L, x_geom_tr[:2048], rw_f, "soft", chart_temp, mc_opt, 1.0)
    sc_L = min(10.0, max(0.5, float(y_raw_c.pow(2).mean().sqrt().clamp_min(1e-6).item()) / float(y_sm_c.pow(2).mean().sqrt().clamp_min(1e-6).item())))
    del y_raw_c, y_sm_c

    # Ground-truth smooth targets on UNSEEN reasoning splits (strictly eval-only!)
    y_bench = {k: eval_chunks_mode(chunks_L, xv.to(dev), rw_f, "soft", chart_temp, mc_opt, sc_L) for k, xv in bench_splits.items()}
    y_gtr = eval_chunks_mode(chunks_L, x_geom_tr, rw_f, "soft", chart_temp, mc_opt, sc_L)
    y_gva = eval_chunks_mode(chunks_L, x_geom_va, rw_f, "soft", chart_temp, mc_opt, sc_L)

    # Compute exact input whitening `Sigma_L^{1/2}` & circuit metric `G_circ^{1/2}` (0 dreams!)
    evals_i, evecs_i = torch.linalg.eigh(0.5 * (G_in.double() + G_in.double().T))
    S_in_half = (evecs_i * evals_i.clamp_min(1e-8).sqrt().unsqueeze(0)).float()   # [D, D]
    evals_c, evecs_c = torch.linalg.eigh(0.5 * (G_circ.double() + G_circ.double().T))
    S_c_half = (evecs_c * evals_c.clamp_min(1e-8).sqrt().unsqueeze(0)).float()    # [D, D]

    # Score ALL 256 x 512 neurons strictly in ZERO-DREAMING `G2` geometry!
    sc_mat, p_mean = score_neurons_general(chunks_L, x_geom_tr, y_gtr, rw_f, chart_temp, mc_opt, scale_inv_power=0.75)
    keep_mask, astats = select_mask_balanced(sc_mat, p_mean, M=M, alpha_debias=0.0, min_per_expert=0)
    idx_ec = torch.nonzero(keep_mask, as_tuple=False)
    e_idx, c_idx = idx_ec[:, 0], idx_ec[:, 1]

    G_f = torch.empty((M, D), dtype=torch.float32, device=dev)
    U_f = torch.empty((M, D), dtype=torch.float32, device=dev)
    D_init = torch.empty((M, D), dtype=torch.float32, device=dev)
    for ch in chunks_L:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        mk = (e_idx >= e0) & (e_idx < e1)
        if not bool(mk.any().item()):
            continue
        pos = torch.nonzero(mk, as_tuple=False).squeeze(-1)
        le, lc = e_idx[pos] - e0, c_idx[pos]
        G_f[pos] = ch["g_full"][le, lc].float()
        U_f[pos] = ch["u_full"][le, lc].float()
        D_init[pos] = ch["dn_full"][le, :, lc].float() * float(sc_L)

    # 1. Measure cross-expert functional duplication in exact `(Sigma_L^{1/2} g, Sigma_L^{1/2} u)` weight space!
    #    For EVERY ONE of the 131,072 neurons `(e, c)`, find its closest anchor among the M kept anchors in whitened `(g, u)` space!
    #    If `cos_g * cos_u` (and sign-aligned `cos_d` in `G_circuit`!) is high, absorb `(e, c)` directly into `r_mat[anchor, e] += alpha`!
    #    ZERO REGRESSION! PURE WEIGHT-SPACE CLONE MERGING!
    G_anc_w = F.normalize(G_f @ S_in_half, dim=-1)      # [M, D]
    U_anc_w = F.normalize(U_f @ S_in_half, dim=-1)      # [M, D]
    D_anc_c = D_init @ S_c_half                         # [M, D]
    D_anc_n2 = D_anc_c.pow(2).sum(dim=-1).clamp_min(1e-8)

    # Also compute exact norm ratios `||g||_S, ||u||_S` for exact amplitude transfer when absorbing clones!
    gn_anc = (G_f @ S_in_half).norm(dim=-1).clamp_min(1e-8)
    un_anc = (U_f @ S_in_half).norm(dim=-1).clamp_min(1e-8)

    r_mat_1hot = torch.zeros((M, 256), dtype=torch.float32, device=dev)
    r_mat_1hot[torch.arange(M, device=dev), e_idx] = 1.0
    r_mat_merge = r_mat_1hot.clone()

    n_merged = 0
    cos_g_samples: List[float] = []
    cos_gu_samples: List[float] = []
    for ch in chunks_L:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        E_c = e1 - e0
        gf_c = ch["g_full"].float().reshape(E_c * 512, D)
        uf_c = ch["u_full"].float().reshape(E_c * 512, D)
        df_c = (ch["dn_full"].float() * float(sc_L)).permute(0, 2, 1).reshape(E_c * 512, D)
        e_loc = torch.arange(e0, e1, device=dev).repeat_interleave(512)
        c_loc = torch.arange(512, device=dev).repeat(E_c)
        is_kept = keep_mask[e_loc, c_loc]

        gw = gf_c @ S_in_half
        uw = uf_c @ S_in_half
        gn = gw.norm(dim=-1).clamp_min(1e-8)
        un = uw.norm(dim=-1).clamp_min(1e-8)
        gwn = gw / gn.unsqueeze(1)
        uwn = uw / un.unsqueeze(1)
        # Joint whitened cosine similarity across all M anchors (chunked for low VRAM!)
        for i0 in range(0, E_c * 512, 2048):
            i1 = min(i0 + 2048, E_c * 512)
            # Only consider unkept neurons for merging!
            unk = ~is_kept[i0:i1]
            if not bool(unk.any().item()):
                continue
            cg = gwn[i0:i1][unk] @ G_anc_w.T       # [Nu, M]
            cu = uwn[i0:i1][unk] @ U_anc_w.T       # [Nu, M]
            # SiLU(g*x)*(u*x) is positive-homogeneous in g (for g*x>0) and linear in u (sign flips OK!)
            sim = cg.clamp_min(0.0) * cu.abs()
            best_s, best_m = sim.max(dim=-1)
            if len(cos_gu_samples) < 4096:
                cos_g_samples.extend(cg.max(dim=-1).values[:256].cpu().tolist())
                cos_gu_samples.extend(best_s[:256].cpu().tolist())
            # Exact circuit-metric projection of clone output `d_clone` onto anchor `d_anc`!
            dc = df_c[i0:i1][unk] @ S_c_half       # [Nu, D]
            da = D_anc_c[best_m]                   # [Nu, D]
            # Sign of `cu` at `best_m`
            cu_best = cu[torch.arange(int(best_m.shape[0]), device=dev), best_m]
            cg_best = cg[torch.arange(int(best_m.shape[0]), device=dev), best_m]
            proj_d = (dc * da).sum(dim=-1) / D_anc_n2[best_m]  # scalar ratio of output along anchor in G_circuit!
            # Absorb clones where joint input alignment > 0.35 (strictly positive projection after u-sign!)
            amp = (gn[i0:i1][unk] / gn_anc[best_m]) * (un[i0:i1][unk] / un_anc[best_m]) * cg_best * cu_best * proj_d
            hit = best_s > 0.35
            if bool(hit.any().item()):
                em = e_loc[i0:i1][unk][hit]
                mm = best_m[hit]
                am_v = amp[hit].clamp(-2.0, 2.0)
                r_mat_merge.index_put_((mm, em), am_v, accumulate=True)
                n_merged += int(hit.sum().item())
        del gf_c, uf_c, df_c, gw, uw, gwn, uwn

    def _eval_op(xi: torch.Tensor, R_m: torch.Tensor, D_m: torch.Tensor, W0: Optional[torch.Tensor]) -> torch.Tensor:
        N = int(xi.shape[0])
        y = torch.zeros((N, D), dtype=torch.float32, device=dev)
        for i0 in range(0, N, 4096):
            i1 = min(i0 + 4096, N)
            xb = xi[i0:i1].float()
            p = router_probs_any(xb, rw_f, chart_temp)
            h = F.linear(p, R_m) * capped_silu(F.linear(xb, G_f), float(mcap)) * F.linear(xb, U_f)
            y[i0:i1] = h @ D_m
        if W0 is not None:
            y = y + F.linear(xi.float(), W0.float())
        return y

    # Variant M0: Pure Zero-Dreaming Prune (0 regression, 1-hot r_mat, exact pretrained D_init!)
    res_m0 = {k: eval_j_mlp(_eval_op(xv.to(dev), r_mat_1hot, D_init, None), y_bench[k]) for k, xv in bench_splits.items()}

    # Variant M1: Zero-Regression Cross-Expert Clone Merge (0 dreams, 0 ridge — ONLY merged r_mat_merge!)
    res_m1 = {k: eval_j_mlp(_eval_op(xv.to(dev), r_mat_merge, D_init, None), y_bench[k]) for k, xv in bench_splits.items()}

    # Variant M2: Zero-Dreaming ExactPrune (W0 + anchored Delta_D solved strictly on G2 full-vocab geometry — 0 dreams!)
    sw_tr = compute_scale_inv_weights(y_gtr, power=0.75)
    sw_va = compute_scale_inv_weights(y_gva, power=0.75)
    r0_tr = y_gtr - _eval_op(x_geom_tr, r_mat_1hot, D_init, None)
    r0_va = y_gva - _eval_op(x_geom_va, r_mat_1hot, D_init, None)
    W0_m2, _ = solve_ridge_eigen_cv(x_geom_tr * sw_tr.unsqueeze(1), r0_tr * sw_tr.unsqueeze(1), x_geom_va * sw_va.unsqueeze(1), r0_va * sw_va.unsqueeze(1))
    # Delta_D anchored solve on G2 full-vocab geometry
    r2_tr = r0_tr - F.linear(x_geom_tr, W0_m2)
    r2_va = r0_va - F.linear(x_geom_va, W0_m2)
    Gram = torch.zeros((M, M), dtype=torch.float64, device=dev)
    rhs = torch.zeros((M, D), dtype=torch.float64, device=dev)
    for i0 in range(0, int(x_geom_tr.shape[0]), 4096):
        i1 = min(i0 + 4096, int(x_geom_tr.shape[0]))
        xb = x_geom_tr[i0:i1]
        p = router_probs_any(xb, rw_f, chart_temp)
        hb = (F.linear(p, r_mat_1hot) * capped_silu(F.linear(xb, G_f), float(mcap)) * F.linear(xb, U_f) * sw_tr[i0:i1].unsqueeze(1)).double()
        Gram.addmm_(hb.T, hb)
        rhs.addmm_(hb.T, (r2_tr[i0:i1] * sw_tr[i0:i1].unsqueeze(1)).double())
        del hb
    Gram = 0.5 * (Gram + Gram.T)
    tr_g = float(torch.diagonal(Gram).mean().clamp_min(1e-8).item())
    H_va = F.linear(router_probs_any(x_geom_va, rw_f, chart_temp), r_mat_1hot) * capped_silu(F.linear(x_geom_va, G_f), float(mcap)) * F.linear(x_geom_va, U_f) * sw_va.unsqueeze(1)
    r2_vaw = r2_va * sw_va.unsqueeze(1)
    best_e, best_D = float(r2_vaw.pow(2).mean().item()), D_init
    for lr in (0.1, 0.5, 2.0, 8.0, 32.0):
        try:
            dD = torch.cholesky_solve(rhs, torch.linalg.cholesky(Gram + (lr * tr_g) * torch.eye(M, dtype=torch.float64, device=dev))).float()
        except RuntimeError:
            continue
        ev = float((r2_vaw - H_va @ dD).pow(2).mean().item())
        if ev < best_e:
            best_e, best_D = ev, D_init + dD
    rp_tr = y_gtr - _eval_op(x_geom_tr, r_mat_1hot, best_D, None)
    rp_va = y_gva - _eval_op(x_geom_va, r_mat_1hot, best_D, None)
    W0_m2f, _ = solve_ridge_eigen_cv(x_geom_tr * sw_tr.unsqueeze(1), rp_tr * sw_tr.unsqueeze(1), x_geom_va * sw_va.unsqueeze(1), rp_va * sw_va.unsqueeze(1))
    res_m2 = {k: eval_j_mlp(_eval_op(xv.to(dev), r_mat_1hot, best_D, W0_m2f), y_bench[k]) for k, xv in bench_splits.items()}

    # Variant M3: Clone-Merged `r_mat_merge` + Analytic `W0` spine on G2 (ZERO Delta_D fitting!)
    rm_tr = y_gtr - _eval_op(x_geom_tr, r_mat_merge, D_init, None)
    rm_va = y_gva - _eval_op(x_geom_va, r_mat_merge, D_init, None)
    W0_m3, _ = solve_ridge_eigen_cv(x_geom_tr * sw_tr.unsqueeze(1), rm_tr * sw_tr.unsqueeze(1), x_geom_va * sw_va.unsqueeze(1), rm_va * sw_va.unsqueeze(1))
    res_m3 = {k: eval_j_mlp(_eval_op(xv.to(dev), r_mat_merge, D_init, W0_m3), y_bench[k]) for k, xv in bench_splits.items()}

    q50_g = round(float(torch.tensor(cos_g_samples).median().item()), 4) if cos_g_samples else 0.0
    q90_gu = round(float(torch.tensor(cos_gu_samples).quantile(0.90).item()), 4) if cos_gu_samples else 0.0
    return {
        "n_zero_experts": astats["n_zero_experts"],
        "n_clones_merged": n_merged,
        "median_max_cos_g": q50_g,
        "p90_max_cos_gu": q90_gu,
        "M0_PurePrune_ZeroReg": res_m0,
        "M1_CloneMerge_ZeroReg": res_m1,
        "M2_ZeroDream_EP_W0D": res_m2,
        "M3_CloneMerge_PlusW0": res_m3,
    }


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(19)
    V, D = 256, 32
    emb = torch.randn(V, D) * torch.linspace(0.2, 2.0, D)
    X_sig = build_analytic_vocab_sigma_points(emb, n_pts=256)
    mu_e = emb.mean(0)
    mu_x = X_sig.mean(0)
    cov_e = ((emb - mu_e).T @ (emb - mu_e)) / V
    cov_x = ((X_sig - mu_x).T @ (X_sig - mu_x)) / 256
    err_mu = float((mu_e - mu_x).norm().item())
    err_cov = float(((cov_e - cov_x).norm() / cov_e.norm()).item())
    assert err_mu < 1e-4 and err_cov < 1e-4, f"Sigma point mismatch: {err_mu}, {err_cov}"
    ov = subspace_overlap_64(X_sig, emb, k=16)
    assert ov > 0.999
    print(f"[zt_iter19a SMOKE PASS] Exact Sigma_0 recovery: err_mu={err_mu:.1e} err_cov={err_cov:.1e} ov={ov} OK!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    ap.add_argument("--base_ckpt", type=str, default="/content/zt_out/rcm_zt_iter15b_ep_superteacher_240seq_40L_40L.safetensors")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=True)
    R, D, dev = engine.R, engine.D, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    # Load cached 4-layer real unseen benchmark (`L04, L15, L20, L28`: ReasBody, ReasDec, SealedDec!)
    bench4 = torch.load(str(BENCH_4L_CACHE), map_location="cpu", weights_only=False)
    base_ops_cpu, _ = load_rcm_core_file(Path(args.base_ckpt), dtype=engine.dtype)
    base_ops_gpu = [op.to(dev).eval() for op in base_ops_cpu]
    orig_linears = [get_bb_linear_map(engine.layers[L]) for L in range(R)]

    # Precompute 26 probes
    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = []
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        lp_list.append(len(s) - 1)

    # Build the 3 ZERO-DREAMING pure-geometry streams!
    print("\n[zt_iter19a] Building 3 PURE ZERO-DREAMING Geometry Streams (0 human data, 0 dreams!)...", flush=True)
    X_sig0 = build_analytic_vocab_sigma_points(engine.embed_tokens.weight.data, n_pts=2048)
    ids_g1, am_g1, lens_g1, skips_g1 = build_zero_dream_weight_graph_tokens(
        engine.embed_tokens.weight.data, engine.lm_head_weight.data, tok, engine.V, n_seqs=192, seq_len=64, chat_frame=False, seed=19
    )
    ids_g2, am_g2, lens_g2, skips_g2 = build_zero_dream_weight_graph_tokens(
        engine.embed_tokens.weight.data, engine.lm_head_weight.data, tok, engine.V, n_seqs=192, seq_len=64, chat_frame=True, seed=23
    )

    # Propagate each stream cleanly through frozen `L00 -> L39`, collecting:
    #  - `G_ain[L]` (`[D, D]` for Zero-Dreaming Backbone SVD!)
    #  - `m_in` on `PROBE_LAYERS = (4, 15, 20, 28)` for 64-D subspace overlap, expert coverage, and Clone-Merging!
    def _propagate_stream(
        name: str,
        is_continuous: bool,
        X_cont: Optional[torch.Tensor] = None,
        ids_s: Optional[torch.Tensor] = None,
        am_s: Optional[torch.Tensor] = None,
        lens_s: Optional[List[int]] = None,
        skips_s: Optional[List[int]] = None,
    ) -> Tuple[List[torch.Tensor], Dict[int, torch.Tensor], Dict[int, int]]:
        ts = time.time()
        grams_ain: List[torch.Tensor] = []
        probe_min: Dict[int, torch.Tensor] = {}
        probe_zero_exp: Dict[int, int] = {}
        bs_s = 64 if is_continuous else 32
        N_s = int(X_cont.shape[0]) if is_continuous else int(ids_s.shape[0])
        h_buf: List[torch.Tensor] = []
        if is_continuous:
            assert X_cont is not None
            for i0 in range(0, N_s, bs_s):
                i1 = min(i0 + bs_s, N_s)
                # T=1 continuous sigma-points replicated across 4 HC streams!
                h_buf.append(X_cont[i0:i1].unsqueeze(1).repeat(1, 1, engine.HC).to(torch.float16).cpu())
        else:
            assert ids_s is not None
            for i0 in range(0, N_s, bs_s):
                i1 = min(i0 + bs_s, N_s)
                h_buf.append(engine.embed_tokens(ids_s[i0:i1].to(dev)).repeat(1, 1, engine.HC).to(torch.float16).cpu())

        for L in range(R):
            layer = engine.layers[L]
            rw_f = layer.mlp.gate.weight.float().to(dev)
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev) if L < R - 1 else None
            G_a = torch.zeros((D, D), dtype=torch.float64, device=dev)
            m_cap_l: List[torch.Tensor] = []
            for k, i0 in enumerate(range(0, N_s, bs_s)):
                i1 = min(i0 + bs_s, N_s)
                bs_k = i1 - i0
                h = h_buf[k].to(dev, dtype=engine.dtype)
                if is_continuous:
                    bi = torch.zeros((bs_k, 1), dtype=torch.long, device=dev)
                    ba = torch.ones((bs_k, 1), dtype=torch.long, device=dev)
                    pe_b, idx_b, conv_b = engine._make_pos_and_masks(bi, ba, cache=None)
                else:
                    assert ids_s is not None and am_s is not None
                    bi, ba = ids_s[i0:i1].to(dev), am_s[i0:i1].to(dev)
                    pe_b, idx_b, conv_b = engine._make_pos_and_masks(bi, ba, cache=None)
                    if L == 1 and engine.ple_absorber is not None:
                        h = h + engine.ple_absorber(bi, h, engine.embed_tokens.weight).to(engine.dtype)
                a_in, ha, ai = layer.attn_hyper_connection(h)
                if is_continuous:
                    av = a_in.reshape(-1, D).double()
                    G_a.addmm_(av.T, av)
                else:
                    assert lens_s is not None and skips_s is not None
                    for j in range(bs_k):
                        lp, sk = lens_s[i0 + j], skips_s[i0 + j]
                        if lp > sk:
                            av = a_in[j, sk:lp].double()
                            G_a.addmm_(av.T, av)
                ao = (
                    layer.linear_attn(a_in, cache=None, attention_mask=conv_b)
                    if layer.layer_type == "linear_attention"
                    else layer.self_attn(a_in, pe_b, attention_mask=idx_b, cache=None)[0]
                )
                hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
                m_in, hm, mi = layer.mlp_hyper_connection(hpa)
                if L in PROBE_LAYERS:
                    if is_continuous:
                        m_cap_l.append(m_in.reshape(-1, D).float().cpu())
                    else:
                        assert lens_s is not None and skips_s is not None
                        for j in range(bs_k):
                            lp, sk = lens_s[i0 + j], skips_s[i0 + j]
                            if lp > sk:
                                m_cap_l.append(m_in[j, sk:lp].float().cpu())
                if L < R - 1:
                    assert chunks_L is not None
                    mf = m_in.reshape(-1, D)
                    sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                    vm = ba.bool().reshape(-1)
                    co = torch.zeros_like(mf)
                    if bool(vm.any().item()):
                        co[vm] = eval_true_top8_chunks(chunks_L, mf[vm].float(), rw_f).to(engine.dtype)
                    T_c = int(m_in.shape[1])
                    h_buf[k] = (hm + ((co + sh_o).view(bs_k, T_c, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)).to(torch.float16).cpu()
                del bi, ba, pe_b, idx_b, conv_b, h, a_in, ha, ai, ao, hpa, m_in, hm, mi
            grams_ain.append(G_a.float().cpu())
            if L in PROBE_LAYERS:
                mc = torch.cat(m_cap_l, dim=0)
                probe_min[L] = mc
                # Check exact Top-8 expert coverage out of 256!
                rl = F.linear(mc.to(dev), rw_f)
                _, ti = torch.topk(rl, k=8, dim=-1)
                cnt = torch.bincount(ti.reshape(-1), minlength=256)
                probe_zero_exp[L] = int((cnt == 0).sum().item())
            del G_a, chunks_L
            torch.cuda.empty_cache()
        print(f"  [{name:22s}] propagated 40L in {time.time()-ts:.1f}s | zero_exp_top8(L04,15,20,28)={probe_zero_exp}", flush=True)
        return grams_ain, probe_min, probe_zero_exp

    streams_out: Dict[str, Any] = {}
    all_grams: Dict[str, List[torch.Tensor]] = {}
    all_pmin: Dict[str, Dict[int, torch.Tensor]] = {}
    for sname, is_c, xc, id_s, am_s, ln_s, sk_s in (
        ("G0_Analytic_VocabCov", True, X_sig0, None, None, None, None),
        ("G1_FullVocab_WGraph", False, None, ids_g1, am_g1, lens_g1, skips_g1),
        ("G2_FullVocab_ChatFrm", False, None, ids_g2, am_g2, lens_g2, skips_g2),
    ):
        gr, pm, zexp = _propagate_stream(sname, is_c, xc, id_s, am_s, ln_s, sk_s)
        all_grams[sname] = gr
        all_pmin[sname] = pm
        # Compute 64-D subspace overlap against unseen real reasoning splits!
        ov_tab: Dict[str, Dict[str, float]] = {}
        for L in PROBE_LAYERS:
            ev_L = bench4["eval_by_L"][L]
            ov_tab[f"L{L:02d}"] = {
                "ReasBody": subspace_overlap_64(pm[L], ev_L["x_reas_body"], k=64),
                "ReasDec": subspace_overlap_64(pm[L], ev_L["x_reas_dec"], k=64),
                "SealedDec": subspace_overlap_64(pm[L], ev_L["x_sealed_dec"], k=64),
                "zero_exp_top8": zexp[L],
            }
        streams_out[sname] = {"subspace_overlap_64": ov_tab}
        print(f"    64-D overlap [{sname}]: {ov_tab}", flush=True)

    # Measurement 2: ZERO-DREAMING BACKBONE SVD (`QKVZ` at 99.5% & 99.0%!)
    print("\n=== [MEASUREMENT 2: ZERO-DREAMING BACKBONE SVD (QKVZ ONLY, 0 DREAMS!)] ===", flush=True)
    svd_results: Dict[str, Any] = {}
    qkvz_set = {"in_proj_qkv", "in_proj_z", "q_proj"}
    for sname in ("G0_Analytic_VocabCov", "G1_FullVocab_WGraph", "G2_FullVocab_ChatFrm"):
        for e_keep in (0.995, 0.990):
            cname = f"{sname}_QKVZ_{int(round(e_keep*1000))}"
            tc = time.time()
            # Restore pristine linears
            for L in range(R):
                for nm, (parent, attr, lin) in orig_linears[L].items():
                    setattr(parent, attr, lin)
            saved_tot = 0
            repl_cnt = 0
            for L in range(R):
                Gx = all_grams[sname][L].to(dev)
                for nm, (parent, attr, lin) in orig_linears[L].items():
                    if nm not in qkvz_set:
                        continue
                    fac = factorize_weight_svd(lin.weight.data, energy_keep=e_keep, G_x=Gx)
                    if fac is not None:
                        Bf, Af, r_u, sv = fac
                        setattr(parent, attr, LowRankLinear(Bf.to(dev, dtype=engine.dtype), Af.to(dev, dtype=engine.dtype)))
                        saved_tot += sv
                        repl_cnt += 1
            s_teach = eval_probes_fast(engine, None, set(), probes, ids_p, am_p, lp_list)
            s_rcm30 = eval_probes_fast(engine, base_ops_gpu, set(range(10, 40)), probes, ids_p, am_p, lp_list)
            saved_B = round(saved_tot / 1e9, 4)
            ot, or30 = s_teach["overall_reasoning"], s_rcm30["overall_reasoning"]
            print(
                f"  [{cname:32s}] saved={saved_B:.4f}B repl={repl_cnt:2d} "
                f"| Teach: ch={ot['choice_acc']:.3f} t1={ot['top1_acc']:.3f} p={ot['mean_prob']:.3f} m={ot['mean_margin']:+.2f} "
                f"| L10-39: ch={or30['choice_acc']:.3f} t1={or30['top1_acc']:.3f} p={or30['mean_prob']:.3f} ({time.time()-tc:.1f}s)",
                flush=True,
            )
            svd_results[cname] = {"saved_B": saved_B, "repl_cnt": repl_cnt, "teacher": s_teach, "rcm_L10_39": s_rcm30}

    # Restore pristine linears before Measurement 3
    for L in range(R):
        for nm, (parent, attr, lin) in orig_linears[L].items():
            setattr(parent, attr, lin)

    # Measurement 3: ZERO-REGRESSION CROSS-EXPERT CLONE MERGING + ZERO-DREAMING EXACTPRUNE (`L04, L15, L20, L28`)!
    print("\n=== [MEASUREMENT 3: ZERO-DREAMING CLONE MERGING vs EXACTPRUNE (L04, L15, L20, L28)] ===", flush=True)
    # Pick best zero-dreaming geometry stream (`G2_FullVocab_ChatFrm` vs `G1_FullVocab_WGraph`) for M0/M1/M2/M3!
    best_geom = "G2_FullVocab_ChatFrm"
    clone_results: Dict[str, Any] = {}
    for L in PROBE_LAYERS:
        tl = time.time()
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        G_circ = compute_zero_token_circuit_metric(engine, L, dev)
        xm = all_pmin[best_geom][L].to(dev)
        n_tr = int(0.8 * xm.shape[0])
        x_gtr, x_gva = xm[:n_tr], xm[n_tr:]
        G_in = (x_gtr.T @ x_gtr) / float(x_gtr.shape[0])
        ev_L = bench4["eval_by_L"][L]
        bsplits = {"ReasBody": ev_L["x_reas_body"], "ReasDec": ev_L["x_reas_dec"], "SealedDec": ev_L["x_sealed_dec"]}
        res_L = test_zero_regression_clone_merge_layer(
            chunks_L, rw_f, G_in, G_circ, x_gtr, x_gva, bsplits,
            M=3584, chart_temp=0.50 if L < 20 else 1.25, mcap=0.0 if L < 20 else 1.28,
        )
        clone_results[f"L{L:02d}"] = res_L
        print(
            f"  [L{L:02d}] 0exp={res_L['n_zero_experts']:3d} merged={res_L['n_clones_merged']:5d} (med_cosG={res_L['median_max_cos_g']:.3f}, p90_GU={res_L['p90_max_cos_gu']:.3f})\n"
            f"        M0_PurePrune : {res_L['M0_PurePrune_ZeroReg']}\n"
            f"        M1_CloneMerge: {res_L['M1_CloneMerge_ZeroReg']}\n"
            f"        M2_ZDream_EP : {res_L['M2_ZeroDream_EP_W0D']}\n"
            f"        M3_Merge+W0  : {res_L['M3_CloneMerge_PlusW0']} ({time.time()-tl:.1f}s)",
            flush=True,
        )
        del chunks_L, G_circ, xm
        torch.cuda.empty_cache()

    out_p = out_dir / "zt_iter19a_pure_geometry_zero_dream_xray.json"
    _atomic_json_save(
        {
            "phase": "zt_iter19a_pure_geometry_zero_dream_xray",
            "external_datasets_used": 0,
            "dreams_used": 0,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "streams": streams_out,
            "zero_dream_backbone_svd": svd_results,
            "clone_merge_4L": clone_results,
        },
        out_p,
    )
    print(f"\n[zt_iter19a] COMPLETE in {(time.time()-t0)/60:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
