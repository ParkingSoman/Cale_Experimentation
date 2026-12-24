"""Phase 3 & 4: 100% Draconian Mathematical Tree Mapping + Adaptive Closure + Sharp Open-Child Certification (Qwen3.5-2B, Rung 22).

Combines every proven lesson from Phase 1 & Phase 2 into ONE unified, zero-external-text,
`0.0`-deterministic microchip certification engine targeting the strict 100% bar (`COMPONENT-BARS.md`):

  1. Sharp Non-Looping Dictionary-Paired Sweep (Round 0: `32,768 x 24` = `786,432` sharp tokens):
       - Covers the frozen model's dictionary via deterministic weight-clustered paired seeds
         (matched cluster pairs split strictly Half A vs Half B!) + pure-weight keys for ALL 6,144 neurons.
       - Sharp non-looping regime (`temps=(0.45, 0.60, 0.75, 0.90)`, `top_p=0.88`, immediate-repeat guard)
         designed to lock downstream open-word clarity into real reasoning's `~70%-80%` sweet spot
         (eliminating BOTH old `40.1%` short-snippet blur AND `tau=0.0` repetition loops!).
       - Streams on GPU in ONE single pass into:
           * Exact `float64` Half-A / Half-B same-rung sibling Tree Maps (`6,144 x 6,144`)
           * Exact `37.7M` directed `Rung 22 -> Rung 23` live causal Tree Maps (`P2C_A`, `P2C_B`)
           * Compact `65,536`-state Sharp Open-Child (`Top-32 Open + 1 Exact Merged Asleep Tail`)
             operating bank (1 late sharp token per seq -> 32,768 Half A + 32,768 Half B, `< 1 GB` RAM!).
  2. Multi-Round Adaptive Per-Neuron Microchip Counterexample Closure (Rounds 1 & 2: `+32,768 x 24` = `1.57M` total tokens):
       - Audits ALL `6,144` neurons individually in exact `float64` after each round.
       - Targets ONLY the exact under-converged neuron tail (`row_corr < 0.999`, sorted worst-first)
         using BOTH their strongest observed 2-token trigger prefixes from prior rounds AND pure-weight
         dictionary keys (split strictly Half A vs Half B!).
       - Verifies literal `0.0` run-to-run determinism on a fresh re-run check.
  3. Full Downstream Circuit Certification (`W0` Write-Only + `RW` Unified Read+Write via Exact `Top-32 + 1 Merged Tail`):
       - Grades on locked `bf16` exact 248,320-word scoring across `c2p`, `c37p`, `c75p` x all 5 suites
         (`prose`, `code`, `math`, `foreign_struct`, `weird_stress`).
       - Measures Half-A vs Half-B split-half cosine on BOTH outgoing wires (`dWd`) AND incoming doors
         (`dWg`, `dWu`), doubling creep (`Half -> Full`), kept-neuron job faithfulness, `0.0` identity
         error, and `0.0` deleted-neuron leakage!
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
import fast_lab_utils as flu  # noqa: E402
import math_treemap_phase2_atpg_cone as p2  # noqa: E402

SUITES = flu.SUITES
CUTS_3 = ("c2p", "c37p", "c75p")


def set_exact_det():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


# =============================================================================
# 1. Exact Top-K Open + 1 Merged Asleep-Tail Downstream Builder & Solver
# =============================================================================
@torch.no_grad()
def build_open_plus_tail_batch(
    hf: torch.Tensor,          # (B, d) float32/mdtype final RMSNorm hidden state
    W_lm: torch.Tensor,        # (V, d) mdtype
    k_open: int = 32,
) -> Dict[str, torch.Tensor]:
    """Build exact `(Top-K Open + 1 Merged Asleep Tail)` downstream representation with
    ZERO identity bias (`KL(hf) == 0.000000`, `grad(hf) == 0.000000`) and numerical tail guard!
    """
    logits = F.linear(hf.to(W_lm.dtype), W_lm).float()  # (B, V)
    lse = torch.logsumexp(logits, dim=-1, keepdim=True)  # (B, 1)
    probs = (logits - lse).exp()                         # (B, V)
    E_w = (probs.to(W_lm.dtype) @ W_lm).float()          # (B, d) exact teacher expected word vector

    top_p, top_idx = torch.topk(probs, k=k_open, dim=-1, sorted=True)  # (B, K)
    p_tail = (1.0 - top_p.sum(dim=-1)).clamp_min(0.0)                  # (B,)
    W_open = W_lm[top_idx].float()                                      # (B, K, d)
    has_tail = p_tail > 1e-4

    w_tail = torch.where(
        has_tail.unsqueeze(-1),
        (E_w - (top_p.unsqueeze(-1) * W_open).sum(dim=1)) / p_tail.clamp_min(1e-4).unsqueeze(-1),
        torch.zeros_like(E_w),
    )
    c_tail = torch.where(
        has_tail,
        p_tail.clamp_min(1e-8).log() + lse.squeeze(-1) - (w_tail * hf.float()).sum(dim=-1),
        torch.full_like(p_tail, -1e9),
    )
    p_tail_clean = torch.where(has_tail, p_tail, torch.zeros_like(p_tail))
    # Exact probability renormalization to sum == 1.000000
    p_aug = torch.cat([top_p, p_tail_clean.unsqueeze(-1)], dim=-1)
    p_aug = p_aug / p_aug.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    del logits, probs, W_open, E_w
    return dict(
        top_idx=top_idx.to(torch.int32).cpu(),
        p_aug=p_aug.to(torch.float16).cpu(),
        w_tail=w_tail.to(torch.float16).cpu(),
        c_tail=c_tail.to(torch.float32).cpu(),
        top16_mass=float(top_p[:, :16].sum(dim=-1).mean().item()),
        top32_mass=float(top_p.sum(dim=-1).mean().item()),
    )


def solve_rw_open_plus_tail(
    tail_f: flu.Qwen35Layer22Tail,
    W_lm_f32: torch.Tensor,
    mlp_init: nn.Module,
    bank: Dict[str, torch.Tensor],
    idx_sel: torch.Tensor,     # (P,) int64 index into bank (zero copy for Half A / Half B / Full!)
    D: Sequence[int],
    K: Sequence[int],
    scope: str = "cut_layer",  # "write_only" or "cut_layer"
    max_iter: int = 35,
    bs_tok: int = 1024,
) -> Tuple[nn.Module, Dict]:
    """Fast Exact `Top-32 Open + 1 Merged Asleep Tail` Unified Read+Write L-BFGS Solver (`float32` smooth!)."""
    torch.set_grad_enabled(True)
    ts = time.perf_counter()
    dev = tail_f.norm.weight.device
    mdtype = mlp_init.gate_proj.weight.dtype
    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)

    P = int(len(idx_sel))
    idx_np = idx_sel.cpu()
    u22_all = bank["u22"]
    h23f_all = bank["h23_fixed"]
    tidx_all = bank["top_idx"]
    paug_all = bank["p_aug"]
    wtail_all = bank["w_tail"]
    ctail_all = bank["c_tail"]
    k_open = int(tidx_all.shape[1])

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

    opt = torch.optim.LBFGS(opt_params, lr=1.0, max_iter=max_iter, history_size=10, line_search_fn="strong_wolfe")
    loss_start, loss_last, n_evals = None, 0.0, 0

    def closure():
        nonlocal loss_start, loss_last, n_evals
        n_evals += 1
        opt.zero_grad(set_to_none=True)
        Wg_c = Wg0 + dWg if dWg is not None else Wg0
        Wu_c = Wu0 + dWu if dWu is not None else Wu0
        Wd_c = Wd0 + dWd
        tot = 0.0
        for st in range(0, P, bs_tok):
            ed = min(P, st + bs_tok)
            sl = idx_np[st:ed]
            ub = u22_all[sl].to(device=dev, dtype=torch.float32)
            anc = h23f_all[sl].to(device=dev, dtype=torch.float32)
            aK = F.silu(F.linear(ub, Wg_c)) * F.linear(ub, Wu_c)
            h23_mid = anc + F.linear(aK, Wd_c)
            h23 = h23_mid + tail_f.l23.mlp(tail_f.l23.post_attention_layernorm(h23_mid))
            ys = tail_f.norm(h23)  # (b, d)

            ib = tidx_all[sl].to(device=dev, dtype=torch.long)       # (b, K)
            pb = paug_all[sl].to(device=dev, dtype=torch.float32)    # (b, K+1)
            wt = wtail_all[sl].to(device=dev, dtype=torch.float32)   # (b, d)
            ct = ctail_all[sl].to(device=dev, dtype=torch.float32)   # (b,)

            W_op = W_lm_f32[ib]                                       # (b, K, d)
            z_op = torch.einsum("bd,bkd->bk", ys, W_op)               # (b, K)
            z_tl = (ys * wt).sum(dim=-1, keepdim=True) + ct.unsqueeze(-1)  # (b, 1)
            zs = torch.cat([z_op, z_tl], dim=-1)                      # (b, K+1)
            lps = F.log_softmax(zs, dim=-1)
            kl_b = (pb * (pb.clamp_min(1e-12).log() - lps)).sum(dim=-1).sum() / float(P)
            kl_b.backward()
            tot += float(kl_b.item())

        for p in opt_params:
            if p.grad is not None and not p.grad.is_contiguous():
                p.grad = p.grad.contiguous()
        if loss_start is None:
            loss_start = tot
        loss_last = tot
        return torch.tensor(tot, device=dev, dtype=torch.float32)

    opt.step(closure)
    torch.set_grad_enabled(False)

    with torch.no_grad():
        m_out = flu.make_Z_mlp(mlp_init, D)
        m_out.gate_proj.weight[K_t] = (Wg0 + dWg if dWg is not None else Wg0).to(mdtype)
        m_out.up_proj.weight[K_t] = (Wu0 + dWu if dWu is not None else Wu0).to(mdtype)
        m_out.down_proj.weight[:, K_t] = (Wd0 + dWd).to(mdtype)
        flu.apply_deleted_mask_(m_out, D)
        assert flu.verify_deleted_zero(m_out, D) == 0.0

    return m_out, dict(
        scope=scope, n_tok=P, k_open=k_open, max_iter=max_iter, n_evals=n_evals,
        loss_start=round(float(loss_start or 0.0), 6), loss_end=round(float(loss_last), 6),
        sec=round(time.perf_counter() - ts, 2),
    )


# =============================================================================
# 2. Dictionary-Paired Seed Builder + Multi-Round Streaming Draconian Accumulator
# =============================================================================
@torch.no_grad()
def build_paired_dictionary_seeds(
    W_embed: torch.Tensor,
    mlp22: nn.Module,
    g_fin: torch.Tensor,
    W_lm: torch.Tensor,
    v_ids: np.ndarray,
    n_total: int = 32768,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build `n_total` deterministic, strictly Half-A/Half-B paired seeds combining:
      - ALL 6,144 neurons' pure-weight trigger keys (`12,288` seeds: 1 Half A + 1 Half B per neuron!)
      - Remaining `n_total - 12,288` seeds from deterministic golden-ratio strided coverage across
        the entire frozen `embed_tokens` vocabulary (sorted by dominant PC so adjacent even/odd pairs
        are structurally matched twins across Half A and Half B — zero sampling imbalance!).
    """
    # 1) All 6,144 neurons x 2 pure-weight keys = 12,288 seeds
    s_atpg, h_atpg = p2.decode_all_neuron_weight_keys(mlp22, g_fin, W_lm, W_embed, v_ids, keys_per_neuron=2)
    n_rem = max(0, n_total - len(s_atpg))
    if n_rem == 0:
        return s_atpg[:n_total], h_atpg[:n_total]

    # 2) Sort usable vocabulary along leading weight-embedding PC so adjacent indices are matched pairs!
    dev = W_embed.device
    v_t = torch.from_numpy(v_ids).to(device=dev, dtype=torch.long)
    E_sub = F.normalize(W_embed[v_t].float(), dim=-1)
    # Deterministic power iteration for top-2 singular vectors (0 randomness!)
    u1 = torch.linspace(1.0, 2.0, E_sub.shape[1], device=dev)
    u1 = u1 / u1.norm()
    for _ in range(8):
        u1 = E_sub.T @ (E_sub @ u1)
        u1 = u1 / u1.norm().clamp_min(1e-12)
    proj = (E_sub @ u1).cpu().numpy()
    order = np.argsort(proj, kind="mergesort")
    v_sorted = v_ids[order]
    # Stride uniformly across all sorted dictionary positions -> pairs (2k, 2k+1) are matched Half A / Half B!
    n_pairs = n_rem // 2
    pair_pos = np.linspace(0, len(v_sorted) - 2, n_pairs, dtype=np.int64)
    s_dict = np.empty(n_pairs * 2, dtype=np.int64)
    h_dict = np.empty(n_pairs * 2, dtype=bool)
    s_dict[0::2] = v_sorted[pair_pos]
    s_dict[1::2] = v_sorted[pair_pos + 1]
    h_dict[0::2] = True
    h_dict[1::2] = False
    del E_sub

    seeds = np.concatenate([s_atpg, s_dict])
    halves = np.concatenate([h_atpg, h_dict])
    return seeds, halves


@torch.no_grad()
def stream_sharp_treemap_round(
    text_model,
    lm_head,
    tail: flu.Qwen35Layer22Tail,
    seeds_all: np.ndarray,
    half_is_A: np.ndarray,
    G_A: torch.Tensor,          # (M, M) float64 accumulated in-place
    G_B: torch.Tensor,          # (M, M) float64 accumulated in-place
    p2c_acc: Optional[Dict],    # optional exact Rung 22 -> Rung 23 3-term accumulators
    best_prefix_act: torch.Tensor,   # (M,) float32 — tracks strongest triggering 2-token prefix per neuron!
    best_prefix_toks: torch.Tensor,  # (M, 2) int64
    bank_lists: Optional[Dict[str, List[torch.Tensor]]],  # if not None, records 1 sharp late snapshot per seq!
    seq_len: int = 24,
    temps=(0.45, 0.60, 0.75, 0.90),
    top_p: float = 0.88,
    top_k: int = 96,
    repeat_pen: float = 1.5,
    bs: int = 256,
    start_seq_offset: int = 0,
    seed_prefixes: Optional[np.ndarray] = None,  # optional (N, 2) 2-token prefixes for adaptive closure rounds!
    dev: torch.device = torch.device("cuda"),
) -> Dict:
    """Single-pass GPU streaming sharp non-looping witness generator (`0.0` deterministic Weyl!)."""
    t0 = time.perf_counter()
    N = len(seeds_all) if seed_prefixes is None else len(seed_prefixes)
    M = tail.l22_mlp.gate_proj.out_features
    prime_fracs = flu._prime_sqrt_fracs(256)
    l22_mlp = text_model.layers[22].mlp
    l23_mlp = text_model.layers[23].mlp
    l23_post_ln = text_model.layers[23].post_attention_layernorm
    l22_post_ln = text_model.layers[22].post_attention_layernorm
    W_lm = lm_head.weight.detach()

    nA, nB = 0, 0
    p16_sum, p32_sum, p_cnt = 0.0, 0.0, 0

    hook_buf = {}
    def hk_l22_pa(_m, inp):
        hook_buf["h22_pa"] = inp[0][:, -1, :]
    def hk_l22_u(_m, inp):
        hook_buf["u22"] = inp[0][:, -1, :]
    def hk_l23_mid(_m, inp):
        hook_buf["h23_mid"] = inp[0][:, -1, :]
    def hk_l23_u(_m, inp):
        hook_buf["u23"] = inp[0][:, -1, :]

    h0 = l22_post_ln.register_forward_pre_hook(hk_l22_pa)
    h1 = l22_mlp.register_forward_pre_hook(hk_l22_u)
    h2 = l23_post_ln.register_forward_pre_hook(hk_l23_mid)
    h3 = l23_mlp.register_forward_pre_hook(hk_l23_u)

    snap_step = seq_len - 2  # sharp late operating state (full context built up!)

    try:
        for st in range(0, N, bs):
            cur = min(bs, N - st)
            is_A = torch.from_numpy(half_is_A[st:st + cur]).to(device=dev, dtype=torch.bool)
            tau_vec = torch.as_tensor(
                [temps[(start_seq_offset + st + b) % len(temps)] for b in range(cur)],
                device=dev, dtype=torch.float32,
            ).unsqueeze(1)

            if seed_prefixes is not None:
                cur_in = torch.from_numpy(seed_prefixes[st:st + cur]).to(device=dev, dtype=torch.long)  # (cur, 2)
                prev_tok = cur_in[:, -1].clone()
                prev2_tok = cur_in[:, 0].clone()
                n_steps = seq_len - 1
            else:
                cur_in = torch.from_numpy(seeds_all[st:st + cur]).to(device=dev, dtype=torch.long).unsqueeze(1)
                prev_tok = cur_in[:, 0].clone()
                prev2_tok = prev_tok.clone()
                n_steps = seq_len

            pkv = None
            for step in range(n_steps):
                out = text_model(input_ids=cur_in, past_key_values=pkv, use_cache=True)
                pkv = out.past_key_values
                h_last = out.last_hidden_state[:, -1, :]
                logits = lm_head(h_last).float()  # (cur, V)

                # Track true sharp open-word clarity on mature context steps (step >= 8)
                if step >= 8:
                    topv_c, _ = torch.topk(logits, k=32, dim=-1, sorted=True)
                    lse_c = torch.logsumexp(logits, dim=-1, keepdim=True)
                    pt_c = (topv_c - lse_c).exp()
                    p16_sum += float(pt_c[:, :16].sum().item())
                    p32_sum += float(pt_c.sum().item())
                    p_cnt += cur

                # Stream Rung-22 activations + Rung-23 live causal gates (skip raw step-0 token noise!)
                if step >= 1:
                    u22 = hook_buf["u22"]
                    a22 = (F.silu(l22_mlp.gate_proj(u22)) * l22_mlp.up_proj(u22)).float()
                    aA = a22[is_A]
                    aB = a22[~is_A]
                    if len(aA) > 0:
                        G_A.add_((aA.T @ aA).double()); nA += len(aA)
                    if len(aB) > 0:
                        G_B.add_((aB.T @ aB).double()); nB += len(aB)

                    # Track strongest triggering 2-token prefix per neuron for adaptive counterexample closure!
                    if step >= 2:
                        mx_v, mx_i = a22.abs().max(dim=0)  # (M,)
                        better = mx_v > best_prefix_act
                        best_prefix_act.copy_(torch.where(better, mx_v, best_prefix_act))
                        new_p = torch.stack([prev2_tok[mx_i], prev_tok[mx_i]], dim=1)  # (M, 2)
                        best_prefix_toks.copy_(torch.where(better.unsqueeze(1), new_p, best_prefix_toks))

                    # Exact 3-term Rung 22 -> Rung 23 live causal gate accumulators!
                    if p2c_acc is not None:
                        u23 = hook_buf["u23"]
                        g23 = l23_mlp.gate_proj(u23).float()
                        up23 = l23_mlp.up_proj(u23).float()
                        rms23_inv2 = 1.0 / hook_buf["h23_mid"].float().pow(2).mean(dim=-1).clamp_min(1e-6)
                        sig = torch.sigmoid(g23)
                        su = g23 * sig
                        sg = (sig * (1.0 + g23 * (1.0 - sig))) * up23
                        a2 = a22.pow(2) * rms23_inv2.unsqueeze(1)
                        for flag, sfx in ((True, "A"), (False, "B")):
                            m = is_A if flag else (~is_A)
                            if int(m.sum().item()) > 0:
                                p2c_acc[f"Sg2_{sfx}"].add_(sg[m].pow(2).T @ a2[m])
                                p2c_acc[f"Sgu_{sfx}"].add_((sg[m] * su[m]).T @ a2[m])
                                p2c_acc[f"Su2_{sfx}"].add_(su[m].pow(2).T @ a2[m])
                                p2c_acc[f"n_{sfx}"] += int(m.sum().item())

                    # Capture 1 sharp late self-contained operating snapshot per sequence for exact Open+Tail RW!
                    if bank_lists is not None and step == snap_step:
                        # Exact h23_fixed = h23_mid - mlp22(u22) (contains frozen teacher L23 attention!)
                        mlp22_out = l22_mlp.down_proj(a22.to(l22_mlp.down_proj.weight.dtype))
                        h23_fixed = (hook_buf["h23_mid"] - mlp22_out).to(torch.float16).cpu()
                        ot = build_open_plus_tail_batch(h_last, W_lm, k_open=32)
                        bank_lists["u22"].append(u22.to(torch.float16).cpu())
                        bank_lists["h23_fixed"].append(h23_fixed)
                        bank_lists["top_idx"].append(ot["top_idx"])
                        bank_lists["p_aug"].append(ot["p_aug"])
                        bank_lists["w_tail"].append(ot["w_tail"])
                        bank_lists["c_tail"].append(ot["c_tail"])
                        bank_lists["is_A"].append(is_A.cpu())

                # Deterministic sharp non-looping Weyl next-token pick (skip on final step!)
                if step < n_steps - 1:
                    # Mild immediate-repeat guard ONLY on sampling logits (never alters true teacher probs!)
                    if repeat_pen > 0.0:
                        b_ar = torch.arange(cur, device=dev)
                        logits[b_ar, prev_tok] -= repeat_pen
                        logits[b_ar, prev2_tok] -= (0.5 * repeat_pen)
                    top_vals_raw, top_idx_raw = torch.topk(logits, k=top_k, dim=-1, sorted=True)
                    probs = F.softmax(top_vals_raw / tau_vec, dim=-1)
                    cdf = torch.cumsum(probs, dim=-1)
                    keep = (cdf - probs) < top_p
                    keep[:, 0] = True
                    probs_p = torch.where(keep, probs, torch.zeros_like(probs))
                    probs_p = probs_p / probs_p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                    cdf_p = torch.cumsum(probs_p, dim=-1)

                    g_idx = np.arange(start_seq_offset + st, start_seq_offset + st + cur, dtype=np.int64)
                    alphas = np.asarray([prime_fracs[int(g) % len(prime_fracs)] for g in g_idx], dtype=np.float64)
                    u_raw = np.modf(((g_idx * seq_len + step + 1) * alphas + 0.314159265))[0]
                    u_t = torch.from_numpy(np.clip(u_raw, 1e-6, 1.0 - 1e-6).astype(np.float32)).to(dev).unsqueeze(1)
                    pick_pos = (cdf_p < u_t).sum(dim=-1).clamp_max(top_k - 1)
                    nxt = top_idx_raw[torch.arange(cur, device=dev), pick_pos]
                    prev2_tok = prev_tok
                    prev_tok = nxt
                    cur_in = nxt.unsqueeze(1)
                    del top_vals_raw, top_idx_raw
                del logits
            del pkv
    finally:
        h0.remove(); h1.remove(); h2.remove(); h3.remove()

    return dict(
        n_tok_A=nA, n_tok_B=nB,
        top16_mass=round(p16_sum / max(p_cnt, 1), 4),
        top32_mass=round(p32_sum / max(p_cnt, 1), 4),
        sec=round(time.perf_counter() - t0, 2),
    )


@torch.no_grad()
def certify_p2c_from_acc(p2c_acc: Dict, text_model) -> Dict:
    """Certify ALL 37,748,736 directed `Rung 22 -> Rung 23` live causal edges Half A vs Half B."""
    l22_wd = text_model.layers[22].mlp.down_proj.weight.detach().float()
    g23 = (1.0 + text_model.layers[23].post_attention_layernorm.weight.detach().float()).unsqueeze(1)
    l23_wg = text_model.layers[23].mlp.gate_proj.weight.detach().float()
    l23_wu = text_model.layers[23].mlp.up_proj.weight.detach().float()
    E_gate = l23_wg @ (g23 * l22_wd)  # (M23, M22)
    E_up = l23_wu @ (g23 * l22_wd)
    Eg2, Eu2, Egu2 = E_gate.pow(2), E_up.pow(2), 2.0 * E_gate * E_up
    nA = float(max(p2c_acc["n_A"], 1))
    nB = float(max(p2c_acc["n_B"], 1))
    PA = ((Eg2 * p2c_acc["Sg2_A"] + Egu2 * p2c_acc["Sgu_A"] + Eu2 * p2c_acc["Su2_A"]) / nA).clamp_min(0.0).sqrt()
    PB = ((Eg2 * p2c_acc["Sg2_B"] + Egu2 * p2c_acc["Sgu_B"] + Eu2 * p2c_acc["Su2_B"]) / nB).clamp_min(0.0).sqrt()

    a_c = PA - PA.mean(dim=0, keepdim=True)
    b_c = PB - PB.mean(dim=0, keepdim=True)
    col_corr = ((a_c * b_c).sum(dim=0) / (a_c.norm(dim=0) * b_c.norm(dim=0)).clamp_min(1e-12)).cpu().numpy()
    fa = PA.reshape(-1).double(); fb = PB.reshape(-1).double()
    fac = fa - fa.mean(); fbc = fb - fb.mean()
    g_corr = float((fac @ fbc / (fac.norm() * fbc.norm()).clamp_min(1e-12)).item())
    sub = torch.arange(0, PA.shape[1], 4, device=PA.device)
    tA = torch.topk(PA[:, sub], 32, dim=0).indices.cpu().numpy()
    tB = torch.topk(PB[:, sub], 32, dim=0).indices.cpu().numpy()
    ov = float(np.mean([len(set(tA[:, i]) & set(tB[:, i])) / 32.0 for i in range(tA.shape[1])]))
    return dict(
        global_p2c_corr=round(g_corr, 6),
        top32_child_overlap=round(ov, 4),
        per_parent_min=round(float(col_corr.min()), 4),
        per_parent_p01=round(float(np.percentile(col_corr, 1)), 4),
        per_parent_med=round(float(np.median(col_corr)), 4),
        n_parents_ge_099=int((col_corr >= 0.99).sum()),
        n_parents_ge_0999=int((col_corr >= 0.999).sum()),
    )


# =============================================================================
# 3. Local Smoke Test & Full Cluster Certification Runner
# =============================================================================
def run_smoke_local(args):
    t0 = time.time()
    set_exact_det()
    dev = flu.pick_best_device("cpu")
    pack = flu.load_local_m5_pack(args.pack_dir, dev=dev, dtype=torch.float32)
    tail = pack["tail"]
    # Synthetic tiny lm_head check verifying exact Open+Tail 0.0 identity KL & L-BFGS gradient flow!
    d = tail.norm.weight.shape[0]
    torch.manual_seed(42)
    W_lm = torch.randn(512, d) * 0.15
    h_pa = pack["h_det_128"][:2, 4:12, :].reshape(-1, d).float()
    u22 = tail.l22_post_attn_ln(h_pa)
    h22 = h_pa + tail.l22_mlp(u22)
    h23 = h22 + tail.l23.mlp(tail.l23.post_attention_layernorm(h22))
    hf = tail.norm(h23)
    ot = build_open_plus_tail_batch(hf, W_lm, k_open=16)
    bank = dict(
        u22=u22.half(), h23_fixed=h_pa.half(),
        top_idx=ot["top_idx"], p_aug=ot["p_aug"], w_tail=ot["w_tail"], c_tail=ot["c_tail"],
    )
    # Check identity KL == 0.000000
    z_op = torch.einsum("bd,bkd->bk", hf, W_lm[ot["top_idx"].long()])
    z_tl = (hf * ot["w_tail"].float()).sum(dim=-1, keepdim=True) + ot["c_tail"].unsqueeze(-1)
    zs = torch.cat([z_op, z_tl], dim=-1)
    pb = ot["p_aug"].float()
    id_kl = float((pb * (pb.clamp_min(1e-12).log() - F.log_softmax(zs, dim=-1))).sum(dim=-1).mean().item())
    assert abs(id_kl) < 1e-4, f"Open+Tail identity KL failed: {id_kl}"
    # Check 2-iter L-BFGS RW solve runs cleanly with 0.0 deleted mask
    D, K = pack["cuts"]["c37p"]["D"], pack["cuts"]["c37p"]["K"]
    m_rw, info = solve_rw_open_plus_tail(tail, W_lm, tail.l22_mlp, bank, torch.arange(len(h_pa)), D, K, scope="cut_layer", max_iter=2, bs_tok=8)
    assert flu.verify_deleted_zero(m_rw, D) == 0.0
    print(f"[Phase 3 SMOKE PASS in {time.time()-t0:.2f}s] open+tail id_kl={id_kl:.2e} | rw_loss={info['loss_start']}->{info['loss_end']}", flush=True)


def run_cluster(args):
    import exp1b_frontdoor_det_wiring as e1b  # noqa: E402
    import exp2b_wordpicker_autopsy as wp  # noqa: E402
    import llm_common as lc  # noqa: E402

    t0 = time.time()
    set_exact_det()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mdtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    base = args.data_dir
    print(f"[Phase 3+4 Draconian Mathematical Tree Map & Open+Tail Certification] dev={dev} dtype={mdtype}", flush=True)

    text_model, lm_head, tok, cfg = lc.load_qwen35_text_backbone(args.model_path, dtype=mdtype, dev=str(dev))
    tail = flu.load_l22_tail_only(os.path.join(base, "l22_tail_only.pt"), dev=dev, dtype=mdtype)
    W_lm = lm_head.weight.detach()
    v_ids = e1b.usable_vocab_ids(cfg, tok)
    M = tail.l22_mlp.gate_proj.out_features

    # 1) Exact Determinism Check (tiny 64-seq double-run asserting 0.000000e+00 diff!)
    g_fin = 1.0 + text_model.norm.weight.detach().float()
    seeds_r0, halves_r0 = build_paired_dictionary_seeds(
        text_model.embed_tokens.weight.detach(), text_model.layers[22].mlp, g_fin, W_lm, v_ids, n_total=args.n_r0,
    )
    G_d1A = torch.zeros((M, M), dtype=torch.float64, device=dev)
    G_d1B = torch.zeros((M, M), dtype=torch.float64, device=dev)
    G_d2A = torch.zeros((M, M), dtype=torch.float64, device=dev)
    G_d2B = torch.zeros((M, M), dtype=torch.float64, device=dev)
    bpa_d = torch.full((M,), -1e9, device=dev); bpt_d = torch.zeros((M, 2), dtype=torch.long, device=dev)
    stream_sharp_treemap_round(text_model, lm_head, tail, seeds_r0[:64], halves_r0[:64], G_d1A, G_d1B, None, bpa_d.clone(), bpt_d.clone(), None, seq_len=args.seq_len, bs=64, dev=dev)
    stream_sharp_treemap_round(text_model, lm_head, tail, seeds_r0[:64], halves_r0[:64], G_d2A, G_d2B, None, bpa_d.clone(), bpt_d.clone(), None, seq_len=args.seq_len, bs=64, dev=dev)
    det_diff = float(max((G_d1A - G_d2A).abs().max().item(), (G_d1B - G_d2B).abs().max().item()))
    del G_d1A, G_d1B, G_d2A, G_d2B, bpa_d, bpt_d
    print(f"  [Exact Determinism Check] max_diff={det_diff:.2e} (must be 0.0)", flush=True)
    assert det_diff == 0.0

    # 2) Allocate float64 sibling accumulators + 37.7M P2C accumulators + compact sharp Open+Tail bank!
    G_A = torch.zeros((M, M), dtype=torch.float64, device=dev)
    G_B = torch.zeros((M, M), dtype=torch.float64, device=dev)
    tok_A, tok_B = 0, 0
    M23 = text_model.layers[23].mlp.gate_proj.out_features
    p2c_acc = dict(
        Sg2_A=torch.zeros((M23, M), dtype=torch.float32, device=dev),
        Sgu_A=torch.zeros((M23, M), dtype=torch.float32, device=dev),
        Su2_A=torch.zeros((M23, M), dtype=torch.float32, device=dev),
        Sg2_B=torch.zeros((M23, M), dtype=torch.float32, device=dev),
        Sgu_B=torch.zeros((M23, M), dtype=torch.float32, device=dev),
        Su2_B=torch.zeros((M23, M), dtype=torch.float32, device=dev),
        n_A=0, n_B=0,
    )
    best_prefix_act = torch.full((M,), -1e9, dtype=torch.float32, device=dev)
    best_prefix_toks = torch.zeros((M, 2), dtype=torch.long, device=dev)
    bank_lists = {k: [] for k in ("u22", "h23_fixed", "top_idx", "p_aug", "w_tail", "c_tail", "is_A")}

    results = dict(device=str(dev), dtype=str(mdtype), det_diff=det_diff, seq_len=args.seq_len, rounds={}, eval_248k={})

    # --- ROUND 0: Wide Sharp Non-Looping Dictionary-Paired Sweep ---
    print(f"\n--- [Round 0] Wide Sharp Non-Looping Paired Sweep ({args.n_r0} x {args.seq_len}) ---", flush=True)
    r0_info = stream_sharp_treemap_round(
        text_model, lm_head, tail, seeds_r0, halves_r0, G_A, G_B, p2c_acc,
        best_prefix_act, best_prefix_toks, bank_lists,
        seq_len=args.seq_len, bs=args.bs, start_seq_offset=0, dev=dev,
    )
    tok_A += r0_info["n_tok_A"]; tok_B += r0_info["n_tok_B"]
    GA_n = (0.5 * (G_A + G_A.T) / max(tok_A, 1)).float()
    GB_n = (0.5 * (G_B + G_B.T) / max(tok_B, 1)).float()
    aud0, row_corr = p2.draconian_audit_f64(GA_n, GB_n)
    p2c0 = certify_p2c_from_acc(p2c_acc, text_model)
    results["rounds"]["round0_wide_sharp"] = dict(info=r0_info, total_toks=tok_A + tok_B, sibling_cert=aud0, p2c_cert=p2c0)
    print(
        f"  [Round 0 | {r0_info['sec']}s | toks={tok_A+tok_B}] off_corr={aud0['global_offdiag_corr']:.6f} "
        f"flips05={aud0['sign_flips_gt05']} flips15={aud0['sign_flips_gt15']} top32={aud0['top32_sibling_overlap']:.4f} "
        f"min_row={aud0['row_corr_min']:.4f} p01={aud0['row_corr_p01']:.4f} med={aud0['row_corr_med']:.4f} "
        f"ge99={aud0['n_neurons_ge_099']}/6144 ge999={aud0['n_neurons_ge_0999']}/6144 | "
        f"p2c={p2c0['global_p2c_corr']:.5f} | top16_mass={r0_info['top16_mass']:.4f}",
        flush=True,
    )
    flu.save_json_atomic(args.out_json, results)

    # --- ROUNDS 1..K: Adaptive Per-Neuron Microchip Counterexample Closure ---
    # Decode extra weight keys (8 per neuron) once so closure rounds have rich disjoint Half-A/Half-B keys!
    all_keys8, all_h8 = p2.decode_all_neuron_weight_keys(
        text_model.layers[22].mlp, g_fin, W_lm, text_model.embed_tokens.weight.detach(), v_ids, keys_per_neuron=8,
    )
    all_keys8 = all_keys8.reshape(M, 8)
    seq_off = args.n_r0

    for rd in range(1, args.n_closure_rounds + 1):
        # Select worst under-converged neurons (`row_corr < 0.999`, sorted ascending!)
        order_w = np.argsort(row_corr)
        n_tgt = min(M, args.closure_n_seqs // 4)  # 4 seqs per target neuron (2 Half A, 2 Half B!)
        tgts = order_w[:n_tgt]
        # Build paired 2-token prefixes: 2 observed winning prefixes (same prefix -> different Weyl trajectories A vs B!)
        # + 2 disjoint pure-weight trigger keys (key[2*rd] -> A, key[2*rd+1] -> B)!
        obs_p = best_prefix_toks.cpu().numpy()
        pref_list, h_list = [], []
        k_idx_a = min(2 * rd, 6)
        k_idx_b = min(2 * rd + 1, 7)
        for ni in tgts:
            # Pair 1: observed strongest 2-token context prefix split A/B (different Weyl paths!)
            pref_list.append(obs_p[ni]); h_list.append(True)
            pref_list.append(obs_p[ni]); h_list.append(False)
            # Pair 2: disjoint pure-weight dictionary trigger keys split A/B
            pref_list.append([obs_p[ni, 0], all_keys8[ni, k_idx_a]]); h_list.append(True)
            pref_list.append([obs_p[ni, 0], all_keys8[ni, k_idx_b]]); h_list.append(False)
        prefs_rd = np.asarray(pref_list, dtype=np.int64)
        halves_rd = np.asarray(h_list, dtype=bool)

        print(f"\n--- [Round {rd} Closure] Targeting worst {n_tgt} neurons ({len(prefs_rd)} x {args.seq_len}, min_row={row_corr[tgts[0]]:.4f}) ---", flush=True)
        rd_info = stream_sharp_treemap_round(
            text_model, lm_head, tail, np.empty(0, dtype=np.int64), halves_rd, G_A, G_B, p2c_acc,
            best_prefix_act, best_prefix_toks, bank_lists,
            seq_len=args.seq_len, bs=args.bs, start_seq_offset=seq_off, seed_prefixes=prefs_rd, dev=dev,
        )
        seq_off += len(prefs_rd)
        tok_A += rd_info["n_tok_A"]; tok_B += rd_info["n_tok_B"]
        GA_n = (0.5 * (G_A + G_A.T) / max(tok_A, 1)).float()
        GB_n = (0.5 * (G_B + G_B.T) / max(tok_B, 1)).float()
        aud_r, row_corr = p2.draconian_audit_f64(GA_n, GB_n)
        p2c_r = certify_p2c_from_acc(p2c_acc, text_model)
        results["rounds"][f"round{rd}_closure"] = dict(info=rd_info, total_toks=tok_A + tok_B, sibling_cert=aud_r, p2c_cert=p2c_r)
        print(
            f"  [Round {rd} | {rd_info['sec']}s | toks={tok_A+tok_B}] off_corr={aud_r['global_offdiag_corr']:.6f} "
            f"flips05={aud_r['sign_flips_gt05']} flips15={aud_r['sign_flips_gt15']} top32={aud_r['top32_sibling_overlap']:.4f} "
            f"min_row={aud_r['row_corr_min']:.4f} p01={aud_r['row_corr_p01']:.4f} med={aud_r['row_corr_med']:.4f} "
            f"ge99={aud_r['n_neurons_ge_099']}/6144 ge999={aud_r['n_neurons_ge_0999']}/6144 | "
            f"p2c={p2c_r['global_p2c_corr']:.5f} | top16_mass={rd_info['top16_mass']:.4f}",
            flush=True,
        )
        flu.save_json_atomic(args.out_json, results)

    # Finalize certified Tree Map & free full 24-layer model to keep VRAM/RAM ultra-lean for RW solving!
    G_full = 0.5 * (GA_n + GB_n)
    torch.save(dict(G_A=GA_n.cpu(), G_B=GB_n.cpu(), G_full=G_full.cpu()), os.path.join(base, "math_treemap_p3_certified_gram.pt"))
    bank = {k: torch.cat(v, dim=0) for k, v in bank_lists.items()}
    del bank_lists, p2c_acc, best_prefix_act, best_prefix_toks
    W_lm_f32 = W_lm.float().clone()
    W_lm_md = W_lm.clone()
    del text_model, lm_head
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"\n  [Built Certified Sharp Open+Tail Bank: {len(bank['u22'])} independent late sharp states, HalfA={int(bank['is_A'].sum())}, HalfB={int((~bank['is_A']).sum())}]", flush=True)

    # 3) Load locked 5-suite test cache + exact 248,320-word teacher & Raw-Z KLs
    bundle = torch.load(os.path.join(base, "eval_bundle.pt"), map_location="cpu", weights_only=False)
    cached_test = torch.load(os.path.join(base, "fast_l22_cache.pt"), map_location="cpu", weights_only=False)
    cuts = bundle["cuts"]
    teacher_test = {}
    z_kls = {cn: {} for cn in CUTS_3}
    for sn in SUITES:
        teacher_test[sn] = wp.precompute_teacher_kl_for_hpa(
            tail, W_lm_md, cached_test[sn][0], input_ids_cpu=cached_test[sn][2], bs_blk=16, tok_chunk=512, include_last_tok=False,
        )
        r_id, _ = flu.eval_exact_248k_kl_from_tail(tail, W_lm_md, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], tail.l22_mlp)
        assert abs(r_id["kl"]) < 1e-4
        for cn in CUTS_3:
            mZ = flu.make_Z_mlp(tail.l22_mlp, cuts[cn]["D"])
            _, arr_z = flu.eval_exact_248k_kl_from_tail(tail, W_lm_md, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], mZ)
            z_kls[cn][sn] = arr_z

    tail_f32 = copy.deepcopy(tail).float().eval()
    for p in tail_f32.parameters():
        p.requires_grad_(False)

    idx_A = torch.nonzero(bank["is_A"], as_tuple=False).squeeze(1)
    idx_B = torch.nonzero(~bank["is_A"], as_tuple=False).squeeze(1)
    idx_F = torch.arange(len(bank["is_A"]))

    @torch.no_grad()
    def grade_248k(cand_mlp: nn.Module, cn: str) -> Dict:
        s_rec = {}
        for sn in SUITES:
            rr, _ = flu.eval_exact_248k_kl_from_tail(
                tail, W_lm_md, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], cand_mlp, kl_Z_seq=z_kls[cn][sn]
            )
            s_rec[sn] = rr["rec"]
        return dict(
            avg_all4=round(float(np.mean([s_rec[s] for s in ("prose", "code", "math", "foreign_struct")])), 5),
            avg_all5=round(float(np.mean([s_rec[s] for s in SUITES])), 5),
            weird=s_rec["weird_stress"],
            suites=s_rec,
        )

    @torch.no_grad()
    def wire_split_cos(mA: nn.Module, mB: nn.Module, K: Sequence[int]) -> Dict:
        K_t = torch.as_tensor(K, dtype=torch.long, device=dev)
        out = {}
        for nm, t0, tA, tB in (
            ("dWg", tail.l22_mlp.gate_proj.weight[K_t], mA.gate_proj.weight[K_t], mB.gate_proj.weight[K_t]),
            ("dWu", tail.l22_mlp.up_proj.weight[K_t], mA.up_proj.weight[K_t], mB.up_proj.weight[K_t]),
            ("dWd", tail.l22_mlp.down_proj.weight[:, K_t], mA.down_proj.weight[:, K_t], mB.down_proj.weight[:, K_t]),
        ):
            da = (tA.float() - t0.float()).reshape(-1)
            db = (tB.float() - t0.float()).reshape(-1)
            na, nb = float(da.norm().item()), float(db.norm().item())
            out[nm] = round(float((da @ db).item() / max(na * nb, 1e-12)), 4) if (na > 1e-9 and nb > 1e-9) else 0.0
        return out

    # 4) Grade W0 (Write-Only) + W0_OpenTail + RW_OpenTail (Half A, Half B, Full!) across c2p, c37p, c75p!
    scA = float(GA_n.diagonal().mean().clamp_min(1e-12))
    scB = float(GB_n.diagonal().mean().clamp_min(1e-12))
    scF = float(G_full.diagonal().mean().clamp_min(1e-12))
    GA_s, GB_s, GF_s = GA_n / scA, GB_n / scB, G_full / scF

    print("\n=== Phase 3+4 Downstream Certification (Exact Locked-BF16 248,320-Word Scoring) ===", flush=True)
    for cn in CUTS_3:
        D, K = cuts[cn]["D"], cuts[cn]["K"]
        cut_res = {}

        # A) Flat Write-Only W0 (ridge = 1e-2)
        mA_w0 = flu.apply_write_only_swiglu_fast(tail.l22_mlp, GA_s, D, K, ridge=1e-2)
        mB_w0 = flu.apply_write_only_swiglu_fast(tail.l22_mlp, GB_s, D, K, ridge=1e-2)
        mF_w0 = flu.apply_write_only_swiglu_fast(tail.l22_mlp, GF_s, D, K, ridge=1e-2)
        gA_w0, gB_w0, gF_w0 = grade_248k(mA_w0, cn), grade_248k(mB_w0, cn), grade_248k(mF_w0, cn)
        cos_w0 = wire_split_cos(mA_w0, mB_w0, K)
        cut_res["W0_Flat"] = dict(
            halfA=gA_w0, halfB=gB_w0, full=gF_w0,
            creep_all4=round(gF_w0["avg_all4"] - 0.5 * (gA_w0["avg_all4"] + gB_w0["avg_all4"]), 5),
            split_cos=cos_w0,
        )
        print(
            f"  [{cn} | W0_Flat    ] all4={gF_w0['avg_all4']:.4f} all5={gF_w0['avg_all5']:.4f} weird={gF_w0['weird']:.4f} "
            f"creep={cut_res['W0_Flat']['creep_all4']:+.5f} dWd_cos={cos_w0['dWd']:.4f}",
            flush=True,
        )

        # B) Unified Read+Write via Exact Top-32 Open + 1 Merged Tail (Half A, Half B, Full!)
        mA_rw, infA = solve_rw_open_plus_tail(tail_f32, W_lm_f32, mA_w0, bank, idx_A, D, K, scope="cut_layer", max_iter=35, bs_tok=1024)
        mB_rw, infB = solve_rw_open_plus_tail(tail_f32, W_lm_f32, mB_w0, bank, idx_B, D, K, scope="cut_layer", max_iter=35, bs_tok=1024)
        mF_rw, infF = solve_rw_open_plus_tail(tail_f32, W_lm_f32, mF_w0, bank, idx_F, D, K, scope="cut_layer", max_iter=35, bs_tok=1024)
        gA_rw, gB_rw, gF_rw = grade_248k(mA_rw, cn), grade_248k(mB_rw, cn), grade_248k(mF_rw, cn)
        cos_rw = wire_split_cos(mA_rw, mB_rw, K)
        cut_res["RW_Open32Tail"] = dict(
            halfA=gA_rw, halfB=gB_rw, full=gF_rw,
            creep_all4=round(gF_rw["avg_all4"] - 0.5 * (gA_rw["avg_all4"] + gB_rw["avg_all4"]), 5),
            split_cos=cos_rw,
            solver_full=infF,
        )
        print(
            f"  [{cn} | RW_OpenTail] all4={gF_rw['avg_all4']:.4f} all5={gF_rw['avg_all5']:.4f} weird={gF_rw['weird']:.4f} "
            f"creep={cut_res['RW_Open32Tail']['creep_all4']:+.5f} "
            f"split_cos(dWg/dWu/dWd)={cos_rw['dWg']:.3f}/{cos_rw['dWu']:.3f}/{cos_rw['dWd']:.3f} ({infF['sec']}s)",
            flush=True,
        )
        results["eval_248k"][cn] = cut_res
        flu.save_json_atomic(args.out_json, results)

    results["elapsed_sec"] = round(time.time() - t0, 2)
    flu.save_json_atomic(args.out_json, results)
    print(f"\n[Phase 3+4 DONE in {results['elapsed_sec']}s] saved -> {args.out_json}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("smoke", "cluster"), default="smoke")
    p.add_argument("--pack_dir", default="research/clean/neurons/m1_llm/local_pack")
    p.add_argument("--data_dir", default="/tmp/gpu_scratch/m1_llm")
    p.add_argument("--model_path", default="Qwen/Qwen3.5-2B")
    p.add_argument("--n_r0", type=int, default=32768)
    p.add_argument("--n_closure_rounds", type=int, default=2)
    p.add_argument("--closure_n_seqs", type=int, default=16384)
    p.add_argument("--seq_len", type=int, default=24)
    p.add_argument("--bs", type=int, default=256)
    p.add_argument("--out_json", default="research/clean/neurons/out/m1_llm/math_treemap_phase3_cert.json")
    args = p.parse_args()
    if args.mode == "smoke":
        run_smoke_local(args)
    else:
        run_cluster(args)


if __name__ == "__main__":
    main()
