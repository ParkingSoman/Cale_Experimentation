"""Phase 4 (Asshole Chip Manufacturer Mode): Literal 100% N-Detect Tree Mapping & Full-Stream Unified Read+Write (Qwen3.5-2B, Rung 22).

Fixes BOTH root causes discovered by our Phase 3 forensic autopsy (`7045011`):
  1. Bug-Fixed Matched Half-A / Half-B Symmetry (`abs(tau_A - tau_B) == 0.0`, ABBA key pairing):
       Phase 3 had `len(temps)==4` colliding with alternating `even/odd` halves (`tau_A=0.60` vs
       `tau_B=0.75`) plus Half-A always receiving rank-0 keys -> 15/15 worst pairs had `|R_A|>|R_B|`.
       Phase 4 enforces exact matched temperature pairs `temps[(seq//2) % len(temps)]`, symmetric
       ABBA neuron keys, and disjoint Weyl prime streams (`0..127` vs `128..255`).
  2. Strict Lock-Off Per-Neuron `N-Detect` Closure (`Round 0` + up to `4` adaptive rounds):
       After each round, audits ALL 6,144 neurons individually in exact `float64` (recording worst
       neurons, worst pairs, `rms_rel_err`, sign flips `>0.05`/`>0.15`, and `37.7M` P2C edges).
       LOCKS OFF every neuron already meeting `row_corr >= 0.999` and `max_pair_diff < 0.015`,
       directing 100% of remaining search exclusively onto the shrinking uncertified tail using
       each neuron's top-4 distinct observed 2-token trigger prefixes + ABBA weight keys!
       Keeps `G_base` (unskewed base) separate from `G_closed` (adaptive tail-closed) so base
       mixture never skews toward rare neurons.
  3. Zero-Throwaway Full-Stream Unified Read+Write (`327,680` Sharp Tokens = `163,840` per Half!):
       Pre-allocates a lean `4.1 GB` CPU buffer holding ALL `10` mature sharp tokens (`step 13..22`)
       from all `32,768` Round-0 sequences (5x more sharp snapshots than Phase 3, 25% more than
       `RW_ExactKL_Full16k` at 2x sharper `80%` open-word clarity!). Grades BOTH:
         - `W_Only_Open32Tail_327k` (outgoing wires only + open downstream doors, 0% kept drift)
         - `RW_Open32Tail_327k` (ONE unified incoming+outgoing solver across all cuts `c2p/c37p/c75p`)
       on locked `bf16` exact 248,320-word scoring + Half-A vs Half-B split cosine (`dWg/dWu/dWd`)!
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
import math_treemap_phase3_certify as p3  # noqa: E402

SUITES = flu.SUITES
CUTS_3 = ("c2p", "c37p", "c75p")


def set_exact_det():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


# =============================================================================
# 1. Forensic Asshole-Mode Audit (Exact Float64 Across All 6,144 Neurons & 18.87M Pairs!)
# =============================================================================
@torch.no_grad()
def forensic_audit_f64(G_A: torch.Tensor, G_B: torch.Tensor) -> Tuple[Dict, np.ndarray, np.ndarray]:
    """Exact float64 microchip audit returning `(summary, row_corr, row_max_diff)` + top-10 weirdest pairs."""
    dev = G_A.device
    M = G_A.shape[0]
    GA = 0.5 * (G_A.double() + G_A.double().T)
    GB = 0.5 * (G_B.double() + G_B.double().T)
    dA = GA.diagonal().clamp_min(1e-12).sqrt()
    dB = GB.diagonal().clamp_min(1e-12).sqrt()
    rms_avg = 0.5 * (dA + dB)
    rms_rel = ((dA - dB).abs() / rms_avg.clamp_min(1e-12)).cpu().numpy()

    CA = (GA / (dA.unsqueeze(1) * dA.unsqueeze(0))).clamp(-1.0, 1.0)
    CB = (GB / (dB.unsqueeze(1) * dB.unsqueeze(0))).clamp(-1.0, 1.0)
    CA.fill_diagonal_(0.0)
    CB.fill_diagonal_(0.0)

    cA = CA - CA.mean(dim=1, keepdim=True)
    cB = CB - CB.mean(dim=1, keepdim=True)
    row_corr = ((cA * cB).sum(dim=1) / (cA.norm(dim=1) * cB.norm(dim=1)).clamp_min(1e-12)).cpu().numpy()
    diff_mat = (CA - CB).abs()
    row_max_diff = diff_mat.max(dim=1).values.cpu().numpy()

    iu = torch.triu_indices(M, M, offset=1, device=dev)
    va = CA[iu[0], iu[1]]
    vb = CB[iu[0], iu[1]]
    vac = va - va.mean()
    vbc = vb - vb.mean()
    g_corr = float((vac @ vbc / (vac.norm() * vbc.norm()).clamp_min(1e-12)).item())
    dv = (va - vb).abs()
    vmid = 0.5 * (va + vb)
    m05 = vmid.abs() > 0.05
    m15 = vmid.abs() > 0.15
    flips05 = int(((va[m05] * vb[m05]) < 0.0).sum().item())
    flips15 = int(((va[m15] * vb[m15]) < 0.0).sum().item())

    # Top-10 weirdest individual pairs out of 18,871,296!
    top_v, top_k = torch.topk(dv, 10)
    worst_pairs = []
    for v, k in zip(top_v.tolist(), top_k.tolist()):
        i, j = int(iu[0][k].item()), int(iu[1][k].item())
        worst_pairs.append(dict(
            i=i, j=j, diff=round(v, 5),
            R_A=round(float(CA[i, j].item()), 4), R_B=round(float(CB[i, j].item()), 4),
            rms_err_i=round(float(rms_rel[i]), 4), rms_err_j=round(float(rms_rel[j]), 4),
        ))

    # Top-32 sibling overlap
    tA = torch.topk(CA.float().abs(), 32, dim=1).indices.cpu().numpy()
    tB = torch.topk(CB.float().abs(), 32, dim=1).indices.cpu().numpy()
    top32_ov = float(np.mean([len(set(tA[i]) & set(tB[i])) / 32.0 for i in range(M)]))

    # Worst-10 neurons
    worst_n_idx = np.argsort(row_corr)[:10]
    worst_neurons = [
        dict(n=int(i), row_corr=round(float(row_corr[i]), 5), max_diff=round(float(row_max_diff[i]), 5), rms_rel_err=round(float(rms_rel[i]), 4))
        for i in worst_n_idx
    ]

    # Exact pass counts
    pass_999 = (row_corr >= 0.999) & (row_max_diff < 0.015)
    summary = dict(
        global_offdiag_corr=round(g_corr, 6),
        global_mae=round(float(dv.mean().item()), 6),
        global_max_err=round(float(dv.max().item()), 5),
        sign_flips_gt05=flips05,
        total_gt05=int(m05.sum().item()),
        sign_flips_gt15=flips15,
        total_gt15=int(m15.sum().item()),
        top32_sibling_overlap=round(top32_ov, 4),
        row_corr_min=round(float(row_corr.min()), 5),
        row_corr_p01=round(float(np.percentile(row_corr, 1)), 5),
        row_corr_p05=round(float(np.percentile(row_corr, 5)), 5),
        row_corr_med=round(float(np.median(row_corr)), 5),
        row_corr_max=round(float(row_corr.max()), 5),
        n_ge_099=int((row_corr >= 0.99).sum()),
        n_ge_0995=int((row_corr >= 0.995).sum()),
        n_ge_0999=int((row_corr >= 0.999).sum()),
        n_pass_strict=int(pass_999.sum()),
        n_lt_099=int((row_corr < 0.99).sum()),
        rms_rel_err_med=round(float(np.median(rms_rel)), 5),
        rms_rel_err_p99=round(float(np.percentile(rms_rel, 99)), 5),
        rms_rel_err_max=round(float(rms_rel.max()), 5),
        worst_10_neurons=worst_neurons,
        worst_10_pairs=worst_pairs,
    )
    return summary, row_corr, row_max_diff


# =============================================================================
# 2. Symmetric ABBA Seed Builder (ZERO Half-A vs Half-B Bias!)
# =============================================================================
@torch.no_grad()
def build_abba_paired_seeds(
    W_embed: torch.Tensor,
    mlp22: nn.Module,
    g_fin: torch.Tensor,
    W_lm: torch.Tensor,
    v_ids: np.ndarray,
    n_total: int = 32768,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build `n_total` strictly symmetric paired seeds `(seeds, half_is_A, all_keys8_M_x_8)`.
    Guarantees:
      - Every adjacent pair `(2k, 2k+1)` has EXACTLY one Half-A and one Half-B entry.
      - Neuron keys use ABBA alternation: even neuron puts rank-0 in A, odd neuron puts rank-0 in B!
      - Dictionary PC-sorted pairs use ABBA alternation: even pair puts lower-PC in A, odd puts higher-PC in A!
    """
    M = mlp22.gate_proj.out_features
    raw_k8, _ = p2.decode_all_neuron_weight_keys(mlp22, g_fin, W_lm, W_embed, v_ids, keys_per_neuron=8)
    keys8 = raw_k8.reshape(M, 8)  # (M, 8)

    s_atpg = np.empty(M * 2, dtype=np.int64)
    h_atpg = np.empty(M * 2, dtype=bool)
    for i in range(M):
        if (i % 2) == 0:
            s_atpg[2 * i], h_atpg[2 * i] = keys8[i, 0], True
            s_atpg[2 * i + 1], h_atpg[2 * i + 1] = keys8[i, 1], False
        else:
            s_atpg[2 * i], h_atpg[2 * i] = keys8[i, 1], True
            s_atpg[2 * i + 1], h_atpg[2 * i + 1] = keys8[i, 0], False

    n_rem = max(0, n_total - len(s_atpg))
    if n_rem == 0:
        return s_atpg[:n_total], h_atpg[:n_total], keys8

    dev = W_embed.device
    v_t = torch.from_numpy(v_ids).to(device=dev, dtype=torch.long)
    E_sub = F.normalize(W_embed[v_t].float(), dim=-1)
    u1 = torch.linspace(1.0, 2.0, E_sub.shape[1], device=dev)
    u1 = u1 / u1.norm()
    for _ in range(8):
        u1 = E_sub.T @ (E_sub @ u1)
        u1 = u1 / u1.norm().clamp_min(1e-12)
    proj = (E_sub @ u1).cpu().numpy()
    v_sorted = v_ids[np.argsort(proj, kind="mergesort")]
    del E_sub

    n_pairs = n_rem // 2
    pair_pos = np.linspace(0, len(v_sorted) - 2, n_pairs, dtype=np.int64)
    s_dict = np.empty(n_pairs * 2, dtype=np.int64)
    h_dict = np.empty(n_pairs * 2, dtype=bool)
    for k in range(n_pairs):
        p = int(pair_pos[k])
        if (k % 2) == 0:
            s_dict[2 * k], h_dict[2 * k] = v_sorted[p], True
            s_dict[2 * k + 1], h_dict[2 * k + 1] = v_sorted[p + 1], False
        else:
            s_dict[2 * k], h_dict[2 * k] = v_sorted[p + 1], True
            s_dict[2 * k + 1], h_dict[2 * k + 1] = v_sorted[p], False

    return np.concatenate([s_atpg, s_dict]), np.concatenate([h_atpg, h_dict]), keys8


# =============================================================================
# 3. Bug-Fixed Matched-Temp Streaming Engine + Pre-Allocated 327k Sharp Bank!
# =============================================================================
@torch.no_grad()
def stream_matched_sharp_round(
    text_model,
    lm_head,
    tail: flu.Qwen35Layer22Tail,
    seeds_all: np.ndarray,
    half_is_A: np.ndarray,
    G_A: torch.Tensor,
    G_B: torch.Tensor,
    p2c_acc: Optional[Dict],
    top4_act: torch.Tensor,     # (M, 4) float32 — top-4 distinct strongest triggering 2-token prefixes!
    top4_toks: torch.Tensor,    # (M, 4, 2) int64
    bank_prealloc: Optional[Dict[str, torch.Tensor]] = None,
    bank_steps: Tuple[int, ...] = (),  # e.g. tuple(range(13, 23)) -> 10 mature tokens/seq!
    seq_len: int = 24,
    temps=(0.45, 0.60, 0.75, 0.90),
    top_p: float = 0.88,
    top_k: int = 96,
    repeat_pen: float = 1.5,
    bs: int = 256,
    start_seq_offset: int = 0,
    seed_prefixes: Optional[np.ndarray] = None,
    dev: torch.device = torch.device("cuda"),
) -> Dict:
    """Bug-fixed matched-temperature streaming generator (`tau_A == tau_B` identically on every pair!)."""
    t0 = time.perf_counter()
    N = len(seeds_all) if seed_prefixes is None else len(seed_prefixes)
    M = tail.l22_mlp.gate_proj.out_features
    prime_fracs = flu._prime_sqrt_fracs(256)
    l22_mlp = text_model.layers[22].mlp
    l23_mlp = text_model.layers[23].mlp
    l23_post_ln = text_model.layers[23].post_attention_layernorm
    W_lm = lm_head.weight.detach()

    # Verify exact temperature parity between Half A and Half B!
    pair_ids = (start_seq_offset + np.arange(N, dtype=np.int64)) // 2
    taus_np = np.asarray([temps[int(p) % len(temps)] for p in pair_ids], dtype=np.float32)
    tau_A_mean = float(taus_np[half_is_A].mean()) if half_is_A.any() else 0.0
    tau_B_mean = float(taus_np[~half_is_A].mean()) if (~half_is_A).any() else 0.0
    assert abs(tau_A_mean - tau_B_mean) < 1e-5, f"Temperature imbalance! A={tau_A_mean} B={tau_B_mean}"

    nA, nB = 0, 0
    p16_sum, p32_sum, p_cnt = 0.0, 0.0, 0
    bank_step_set = set(bank_steps)
    bank_cursor = 0

    hook_buf = {}
    def hk_l22_u(_m, inp):
        hook_buf["u22"] = inp[0][:, -1, :]
    def hk_l23_mid(_m, inp):
        hook_buf["h23_mid"] = inp[0][:, -1, :]
    def hk_l23_u(_m, inp):
        hook_buf["u23"] = inp[0][:, -1, :]

    h1 = l22_mlp.register_forward_pre_hook(hk_l22_u)
    h2 = l23_post_ln.register_forward_pre_hook(hk_l23_mid)
    h3 = l23_mlp.register_forward_pre_hook(hk_l23_u)

    try:
        for st in range(0, N, bs):
            cur = min(bs, N - st)
            is_A = torch.from_numpy(half_is_A[st:st + cur]).to(device=dev, dtype=torch.bool)
            tau_vec = torch.from_numpy(taus_np[st:st + cur]).to(device=dev).unsqueeze(1)

            if seed_prefixes is not None:
                cur_in = torch.from_numpy(seed_prefixes[st:st + cur]).to(device=dev, dtype=torch.long)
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
                logits = lm_head(h_last).float()

                if step >= 8:
                    topv_c, _ = torch.topk(logits, k=32, dim=-1, sorted=True)
                    lse_c = torch.logsumexp(logits, dim=-1, keepdim=True)
                    pt_c = (topv_c - lse_c).exp()
                    p16_sum += float(pt_c[:, :16].sum().item())
                    p32_sum += float(pt_c.sum().item())
                    p_cnt += cur

                if step >= 1:
                    u22 = hook_buf["u22"]
                    a22 = (F.silu(l22_mlp.gate_proj(u22)) * l22_mlp.up_proj(u22)).float()
                    aA = a22[is_A]
                    aB = a22[~is_A]
                    if len(aA) > 0:
                        G_A.add_((aA.T @ aA).double()); nA += len(aA)
                    if len(aB) > 0:
                        G_B.add_((aB.T @ aB).double()); nB += len(aB)

                    # Track top-4 distinct strongest 2-token trigger prefixes per neuron!
                    if step >= 2:
                        mx_v, mx_i = a22.abs().max(dim=0)
                        new_p = torch.stack([prev2_tok[mx_i], prev_tok[mx_i]], dim=1)  # (M, 2)
                        # Check if stronger than weakest slot (slot 3) and not duplicate of slot 0..2
                        dup = ((top4_toks[:, :, 0] == new_p[:, 0:1]) & (top4_toks[:, :, 1] == new_p[:, 1:2])).any(dim=1)
                        min_slot_v, min_slot_idx = top4_act.min(dim=1)
                        upd = (mx_v > min_slot_v) & (~dup)
                        if upd.any():
                            rows_u = torch.nonzero(upd, as_tuple=False).squeeze(1)
                            cols_u = min_slot_idx[rows_u]
                            top4_act[rows_u, cols_u] = mx_v[rows_u]
                            top4_toks[rows_u, cols_u] = new_p[rows_u]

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

                    # Pre-allocated ZERO-COPY full-stream sharp Open+Tail capture!
                    if bank_prealloc is not None and (step in bank_step_set):
                        sl_end = bank_cursor + cur
                        if sl_end <= len(bank_prealloc["is_A"]):
                            mlp22_out = l22_mlp.down_proj(a22.to(l22_mlp.down_proj.weight.dtype))
                            h23_fixed = (hook_buf["h23_mid"] - mlp22_out).to(torch.float16).cpu()
                            ot = p3.build_open_plus_tail_batch(h_last, W_lm, k_open=32)
                            bank_prealloc["u22"][bank_cursor:sl_end] = u22.to(torch.float16).cpu()
                            bank_prealloc["h23_fixed"][bank_cursor:sl_end] = h23_fixed
                            bank_prealloc["top_idx"][bank_cursor:sl_end] = ot["top_idx"]
                            bank_prealloc["p_aug"][bank_cursor:sl_end] = ot["p_aug"]
                            bank_prealloc["w_tail"][bank_cursor:sl_end] = ot["w_tail"]
                            bank_prealloc["c_tail"][bank_cursor:sl_end] = ot["c_tail"]
                            bank_prealloc["is_A"][bank_cursor:sl_end] = is_A.cpu()
                            bank_cursor = sl_end

                if step < n_steps - 1:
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

                    # Strictly independent prime streams for Half A (0..127) vs Half B (128..255)!
                    g_idx = np.arange(start_seq_offset + st, start_seq_offset + st + cur, dtype=np.int64)
                    is_A_np = half_is_A[st:st + cur]
                    p_slot = (g_idx // 2) % 128 + np.where(is_A_np, 0, 128)
                    alphas = prime_fracs[p_slot]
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
        h1.remove(); h2.remove(); h3.remove()

    return dict(
        n_tok_A=nA, n_tok_B=nB, bank_filled=bank_cursor,
        tau_A_mean=round(tau_A_mean, 5), tau_B_mean=round(tau_B_mean, 5),
        top16_mass=round(p16_sum / max(p_cnt, 1), 4),
        top32_mass=round(p32_sum / max(p_cnt, 1), 4),
        sec=round(time.perf_counter() - t0, 2),
    )


# =============================================================================
# 4. Local Smoke Test & Full Cluster Runner
# =============================================================================
def run_smoke_local(args):
    t0 = time.time()
    set_exact_det()
    dev = flu.pick_best_device("cpu")
    pack = flu.load_local_m5_pack(args.pack_dir, dev=dev, dtype=torch.float32)
    tail = pack["tail"]
    G_A = flu.compute_raw_gram_fast(tail, pack["h_det_128"][0::2], bs=16)
    G_B = flu.compute_raw_gram_fast(tail, pack["h_det_128"][1::2], bs=16)
    aud_same, rc_s, md_s = forensic_audit_f64(G_A, G_A)
    assert aud_same["n_pass_strict"] == 6144 and aud_same["sign_flips_gt05"] == 0 and aud_same["global_max_err"] == 0.0
    # Verify matched-temp logic has 0.00000 diff!
    temps = (0.45, 0.60, 0.75, 0.90)
    N = 1024
    hA = np.zeros(N, dtype=bool); hA[0::2] = True
    taus = np.asarray([temps[(i // 2) % len(temps)] for i in range(N)], dtype=np.float32)
    assert abs(float(taus[hA].mean()) - float(taus[~hA].mean())) < 1e-6
    print(f"[Phase 4 SMOKE PASS in {time.time()-t0:.2f}s] self_pass={aud_same['n_pass_strict']}/6144 | tau_diff=0.0", flush=True)


def run_cluster(args):
    import exp1b_frontdoor_det_wiring as e1b  # noqa: E402
    import exp2b_wordpicker_autopsy as wp  # noqa: E402
    import llm_common as lc  # noqa: E402

    t0 = time.time()
    set_exact_det()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mdtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    base = args.data_dir
    print(f"[Phase 4 Asshole Chip Manufacturer Mode: 100% N-Detect + 327k Full-Stream RW] dev={dev} dtype={mdtype}", flush=True)

    text_model, lm_head, tok, cfg = lc.load_qwen35_text_backbone(args.model_path, dtype=mdtype, dev=str(dev))
    tail = flu.load_l22_tail_only(os.path.join(base, "l22_tail_only.pt"), dev=dev, dtype=mdtype)
    W_lm = lm_head.weight.detach()
    v_ids = e1b.usable_vocab_ids(cfg, tok)
    M, d = tail.l22_mlp.gate_proj.weight.shape
    M23 = text_model.layers[23].mlp.gate_proj.out_features

    g_fin = 1.0 + text_model.norm.weight.detach().float()
    seeds_r0, halves_r0, keys8 = build_abba_paired_seeds(
        text_model.embed_tokens.weight.detach(), text_model.layers[22].mlp, g_fin, W_lm, v_ids, n_total=args.n_r0,
    )

    # 1) Exact 0.0 Determinism Check!
    Gd1A = torch.zeros((M, M), dtype=torch.float64, device=dev); Gd1B = torch.zeros((M, M), dtype=torch.float64, device=dev)
    Gd2A = torch.zeros((M, M), dtype=torch.float64, device=dev); Gd2B = torch.zeros((M, M), dtype=torch.float64, device=dev)
    t4a = torch.full((M, 4), -1e9, device=dev); t4t = torch.zeros((M, 4, 2), dtype=torch.long, device=dev)
    stream_matched_sharp_round(text_model, lm_head, tail, seeds_r0[:64], halves_r0[:64], Gd1A, Gd1B, None, t4a.clone(), t4t.clone(), seq_len=args.seq_len, bs=64, dev=dev)
    stream_matched_sharp_round(text_model, lm_head, tail, seeds_r0[:64], halves_r0[:64], Gd2A, Gd2B, None, t4a.clone(), t4t.clone(), seq_len=args.seq_len, bs=64, dev=dev)
    det_diff = float(max((Gd1A - Gd2A).abs().max().item(), (Gd1B - Gd2B).abs().max().item()))
    del Gd1A, Gd1B, Gd2A, Gd2B, t4a, t4t
    print(f"  [Exact Determinism Check] max_diff={det_diff:.2e} (must be 0.0)", flush=True)
    assert det_diff == 0.0

    # 2) Pre-allocate lean 4.1 GB Full-Stream Sharp Open+Tail Bank (`n_bank = n_r0 * len(bank_steps)`)!
    bank_steps = tuple(range(args.seq_len - 1 - args.snaps_per_seq, args.seq_len - 1))  # e.g., 10 late sharp steps (13..22)
    n_bank = args.n_r0 * len(bank_steps)
    print(f"  [Pre-allocating Full-Stream Sharp Bank: {n_bank} snapshots ({len(bank_steps)}/seq, steps {bank_steps[0]}..{bank_steps[-1]}), ~{n_bank*6200/1e9:.2f} GB RAM]", flush=True)
    bank = dict(
        u22=torch.empty((n_bank, d), dtype=torch.float16),
        h23_fixed=torch.empty((n_bank, d), dtype=torch.float16),
        top_idx=torch.empty((n_bank, 32), dtype=torch.int32),
        p_aug=torch.empty((n_bank, 33), dtype=torch.float16),
        w_tail=torch.empty((n_bank, d), dtype=torch.float16),
        c_tail=torch.empty((n_bank,), dtype=torch.float32),
        is_A=torch.empty((n_bank,), dtype=torch.bool),
    )

    G_A = torch.zeros((M, M), dtype=torch.float64, device=dev)
    G_B = torch.zeros((M, M), dtype=torch.float64, device=dev)
    tok_A, tok_B = 0, 0
    p2c_acc = dict(
        Sg2_A=torch.zeros((M23, M), dtype=torch.float32, device=dev),
        Sgu_A=torch.zeros((M23, M), dtype=torch.float32, device=dev),
        Su2_A=torch.zeros((M23, M), dtype=torch.float32, device=dev),
        Sg2_B=torch.zeros((M23, M), dtype=torch.float32, device=dev),
        Sgu_B=torch.zeros((M23, M), dtype=torch.float32, device=dev),
        Su2_B=torch.zeros((M23, M), dtype=torch.float32, device=dev),
        n_A=0, n_B=0,
    )
    top4_act = torch.full((M, 4), -1e9, dtype=torch.float32, device=dev)
    top4_toks = torch.zeros((M, 4, 2), dtype=torch.long, device=dev)

    results = dict(device=str(dev), dtype=str(mdtype), det_diff=det_diff, seq_len=args.seq_len, n_bank=n_bank, rounds={}, eval_248k={})

    # --- ROUND 0: Bug-Fixed Matched-Temp Wide Sharp Sweep + Full 327k Sharp Bank ---
    print(f"\n--- [Round 0] Bug-Fixed Matched-Temp Wide Sharp Sweep ({args.n_r0} x {args.seq_len}) ---", flush=True)
    r0_info = stream_matched_sharp_round(
        text_model, lm_head, tail, seeds_r0, halves_r0, G_A, G_B, p2c_acc,
        top4_act, top4_toks, bank_prealloc=bank, bank_steps=bank_steps,
        seq_len=args.seq_len, bs=args.bs, start_seq_offset=0, dev=dev,
    )
    tok_A += r0_info["n_tok_A"]; tok_B += r0_info["n_tok_B"]
    G_base_A = (0.5 * (G_A + G_A.T) / max(tok_A, 1)).float()
    G_base_B = (0.5 * (G_B + G_B.T) / max(tok_B, 1)).float()
    aud0, row_corr, row_max_diff = forensic_audit_f64(G_base_A, G_base_B)
    p2c0 = p3.certify_p2c_from_acc(p2c_acc, text_model)
    results["rounds"]["round0_base_matched"] = dict(info=r0_info, total_toks=tok_A + tok_B, sibling_cert=aud0, p2c_cert=p2c0)
    print(
        f"  [Round 0 | {r0_info['sec']}s | tau A/B={r0_info['tau_A_mean']}/{r0_info['tau_B_mean']} | bank={r0_info['bank_filled']}] "
        f"off_corr={aud0['global_offdiag_corr']:.6f} max_err={aud0['global_max_err']:.5f} flips05={aud0['sign_flips_gt05']} "
        f"min/p01/med/max={aud0['row_corr_min']:.4f}/{aud0['row_corr_p01']:.4f}/{aud0['row_corr_med']:.4f}/{aud0['row_corr_max']:.4f} "
        f"ge99={aud0['n_ge_099']} ge995={aud0['n_ge_0995']} ge999={aud0['n_ge_0999']} strict={aud0['n_pass_strict']}/6144 "
        f"rms_err(med/max)={aud0['rms_rel_err_med']:.4f}/{aud0['rms_rel_err_max']:.4f} | p2c={p2c0['global_p2c_corr']:.5f} | top16={r0_info['top16_mass']:.4f}",
        flush=True,
    )
    flu.save_json_atomic(args.out_json, results)

    # --- ROUNDS 1..K: Strict Lock-Off Per-Neuron `N-Detect` Closure! ---
    seq_off = args.n_r0
    GA_n, GB_n = G_base_A, G_base_B

    for rd in range(1, args.n_closure_rounds + 1):
        # LOCK OFF every neuron already passing `row_corr >= 0.999` and `max_diff < 0.015`!
        uncert = np.where((row_corr < 0.999) | (row_max_diff >= 0.015))[0]
        if len(uncert) == 0:
            print(f"  [EARLY EXIT Round {rd}] ALL 6,144 / 6,144 NEURONS PASSED STRICT 0.999+ / <0.015 BAR!", flush=True)
            break
        # Sort remaining uncertified neurons worst-first!
        uncert = uncert[np.argsort(row_corr[uncert])]
        # Allocate `closure_n_seqs` exclusively to uncertified neurons (strictly matched A/B pairs!)
        max_pairs_per_n = min(32, max(2, (args.closure_n_seqs // 2) // max(len(uncert), 1)))
        n_tgt = min(len(uncert), (args.closure_n_seqs // 2) // max_pairs_per_n)
        tgts = uncert[:n_tgt]

        obs_t4 = top4_toks.cpu().numpy()  # (M, 4, 2)
        pref_list, h_list = [], []
        for idx_t, ni in enumerate(tgts):
            for p_i in range(max_pairs_per_n):
                slot = p_i % 4
                if p_i < 4:
                    # Pair from distinct observed strongest 2-token prefixes (identical prefix -> A and B!)
                    pr = obs_t4[ni, slot]
                    pref_list.append(pr); h_list.append(True)
                    pref_list.append(pr); h_list.append(False)
                else:
                    # Pair from ABBA pure-weight trigger keys paired with observed context token
                    ka = keys8[ni, (2 * (p_i - 4)) % 8]
                    kb = keys8[ni, (2 * (p_i - 4) + 1) % 8]
                    ctx = obs_t4[ni, slot, 0]
                    if ((idx_t + p_i) % 2) == 0:
                        pref_list.append([ctx, ka]); h_list.append(True)
                        pref_list.append([ctx, kb]); h_list.append(False)
                    else:
                        pref_list.append([ctx, kb]); h_list.append(True)
                        pref_list.append([ctx, ka]); h_list.append(False)

        prefs_rd = np.asarray(pref_list, dtype=np.int64)
        halves_rd = np.asarray(h_list, dtype=bool)
        print(
            f"\n--- [Round {rd} Lock-Off Closure] {len(uncert)} uncertified -> targeting worst {n_tgt} x {max_pairs_per_n*2} seqs = {len(prefs_rd)} seqs (min_row={row_corr[tgts[0]]:.4f}) ---",
            flush=True,
        )
        rd_info = stream_matched_sharp_round(
            text_model, lm_head, tail, np.empty(0, dtype=np.int64), halves_rd, G_A, G_B, p2c_acc,
            top4_act, top4_toks, bank_prealloc=None,
            seq_len=args.seq_len, bs=args.bs, start_seq_offset=seq_off, seed_prefixes=prefs_rd, dev=dev,
        )
        seq_off += len(prefs_rd)
        tok_A += rd_info["n_tok_A"]; tok_B += rd_info["n_tok_B"]
        GA_n = (0.5 * (G_A + G_A.T) / max(tok_A, 1)).float()
        GB_n = (0.5 * (G_B + G_B.T) / max(tok_B, 1)).float()
        aud_r, row_corr, row_max_diff = forensic_audit_f64(GA_n, GB_n)
        p2c_r = p3.certify_p2c_from_acc(p2c_acc, text_model)
        results["rounds"][f"round{rd}_lockoff"] = dict(
            n_uncert_before=int(len(uncert)), n_targeted=int(n_tgt), seqs_per_target=int(max_pairs_per_n * 2),
            info=rd_info, total_toks=tok_A + tok_B, sibling_cert=aud_r, p2c_cert=p2c_r,
        )
        print(
            f"  [Round {rd} | {rd_info['sec']}s | toks={tok_A+tok_B}] off_corr={aud_r['global_offdiag_corr']:.6f} "
            f"max_err={aud_r['global_max_err']:.5f} flips05={aud_r['sign_flips_gt05']} top32={aud_r['top32_sibling_overlap']:.4f} "
            f"min/p01/med/max={aud_r['row_corr_min']:.4f}/{aud_r['row_corr_p01']:.4f}/{aud_r['row_corr_med']:.4f}/{aud_r['row_corr_max']:.4f} "
            f"ge99={aud_r['n_ge_099']} ge995={aud_r['n_ge_0995']} ge999={aud_r['n_ge_0999']} strict={aud_r['n_pass_strict']}/6144 "
            f"rms_err(med/max)={aud_r['rms_rel_err_med']:.4f}/{aud_r['rms_rel_err_max']:.4f} | p2c={p2c_r['global_p2c_corr']:.5f}",
            flush=True,
        )
        flu.save_json_atomic(args.out_json, results)

    # Save certified Grams & free 24-layer model cleanly before full-stream 327k RW solving!
    G_base_F = 0.5 * (G_base_A + G_base_B)
    G_closed_F = 0.5 * (GA_n + GB_n)
    torch.save(dict(G_base_A=G_base_A.cpu(), G_base_B=G_base_B.cpu(), G_A=GA_n.cpu(), G_B=GB_n.cpu()), os.path.join(base, "math_treemap_p4_100pct_gram.pt"))
    W_lm_f32 = W_lm.float().clone()
    W_lm_md = W_lm.clone()
    del text_model, lm_head, p2c_acc, top4_act, top4_toks, G_A, G_B
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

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

    n_valid = int(r0_info["bank_filled"])
    idx_A = torch.nonzero(bank["is_A"][:n_valid], as_tuple=False).squeeze(1)
    idx_B = torch.nonzero(~bank["is_A"][:n_valid], as_tuple=False).squeeze(1)
    idx_F = torch.arange(n_valid)
    print(f"\n=== Phase 4 Full-Stream Certification ({n_valid} Sharp Tokens: HalfA={len(idx_A)}, HalfB={len(idx_B)}) ===", flush=True)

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

    def norm_G(G):
        return G / float(G.diagonal().mean().clamp_min(1e-12))

    GbA, GbB, GbF = norm_G(G_base_A), norm_G(G_base_B), norm_G(G_base_F)
    GcA, GcB, GcF = norm_G(GA_n), norm_G(GB_n), norm_G(G_closed_F)

    for cn in CUTS_3:
        D, K = cuts[cn]["D"], cuts[cn]["K"]
        cut_res = {}

        # 1) Unskewed Base W0 vs Adaptive Tail-Closed W0
        for tag, gA, gB, gF in (("W0_Base", GbA, GbB, GbF), ("W0_Closed", GcA, GcB, GcF)):
            mA = flu.apply_write_only_swiglu_fast(tail.l22_mlp, gA, D, K, ridge=1e-2)
            mB = flu.apply_write_only_swiglu_fast(tail.l22_mlp, gB, D, K, ridge=1e-2)
            mF = flu.apply_write_only_swiglu_fast(tail.l22_mlp, gF, D, K, ridge=1e-2)
            rA, rB, rF = grade_248k(mA, cn), grade_248k(mB, cn), grade_248k(mF, cn)
            sc = wire_split_cos(mA, mB, K)
            cut_res[tag] = dict(halfA=rA, halfB=rB, full=rF, creep_all4=round(rF["avg_all4"] - 0.5 * (rA["avg_all4"] + rB["avg_all4"]), 5), split_cos=sc)
            print(f"  [{cn} | {tag:22s}] all4={rF['avg_all4']:.4f} all5={rF['avg_all5']:.4f} weird={rF['weird']:.4f} creep={cut_res[tag]['creep_all4']:+.5f} dWd_cos={sc['dWd']:.4f}", flush=True)
            if tag == "W0_Base":
                mA_init, mB_init, mF_init = mA, mB, mF

        # 2) W_Only_Open32Tail_327k (Outgoing Wires ONLY + Open Downstream Doors across ALL 327,680 sharp tokens!)
        mA_wo, iA_wo = p3.solve_rw_open_plus_tail(tail_f32, W_lm_f32, mA_init, bank, idx_A, D, K, scope="write_only", max_iter=35, bs_tok=2048)
        mB_wo, iB_wo = p3.solve_rw_open_plus_tail(tail_f32, W_lm_f32, mB_init, bank, idx_B, D, K, scope="write_only", max_iter=35, bs_tok=2048)
        mF_wo, iF_wo = p3.solve_rw_open_plus_tail(tail_f32, W_lm_f32, mF_init, bank, idx_F, D, K, scope="write_only", max_iter=35, bs_tok=2048)
        rA_wo, rB_wo, rF_wo = grade_248k(mA_wo, cn), grade_248k(mB_wo, cn), grade_248k(mF_wo, cn)
        sc_wo = wire_split_cos(mA_wo, mB_wo, K)
        cut_res["W_Only_Open32Tail_327k"] = dict(
            halfA=rA_wo, halfB=rB_wo, full=rF_wo,
            creep_all4=round(rF_wo["avg_all4"] - 0.5 * (rA_wo["avg_all4"] + rB_wo["avg_all4"]), 5),
            split_cos=sc_wo, solver_full=iF_wo,
        )
        print(
            f"  [{cn} | W_Only_OpenTail_327k  ] all4={rF_wo['avg_all4']:.4f} all5={rF_wo['avg_all5']:.4f} weird={rF_wo['weird']:.4f} "
            f"creep={cut_res['W_Only_Open32Tail_327k']['creep_all4']:+.5f} dWd_cos={sc_wo['dWd']:.4f} ({iF_wo['sec']}s)",
            flush=True,
        )

        # 3) RW_Open32Tail_327k (ONE Unified Read+Write Solver across ALL 327,680 sharp tokens!)
        mA_rw, iA_rw = p3.solve_rw_open_plus_tail(tail_f32, W_lm_f32, mA_init, bank, idx_A, D, K, scope="cut_layer", max_iter=35, bs_tok=2048)
        mB_rw, iB_rw = p3.solve_rw_open_plus_tail(tail_f32, W_lm_f32, mB_init, bank, idx_B, D, K, scope="cut_layer", max_iter=35, bs_tok=2048)
        mF_rw, iF_rw = p3.solve_rw_open_plus_tail(tail_f32, W_lm_f32, mF_init, bank, idx_F, D, K, scope="cut_layer", max_iter=35, bs_tok=2048)
        rA_rw, rB_rw, rF_rw = grade_248k(mA_rw, cn), grade_248k(mB_rw, cn), grade_248k(mF_rw, cn)
        sc_rw = wire_split_cos(mA_rw, mB_rw, K)
        cut_res["RW_Open32Tail_327k"] = dict(
            halfA=rA_rw, halfB=rB_rw, full=rF_rw,
            creep_all4=round(rF_rw["avg_all4"] - 0.5 * (rA_rw["avg_all4"] + rB_rw["avg_all4"]), 5),
            split_cos=sc_rw, solver_full=iF_rw,
        )
        print(
            f"  [{cn} | RW_OpenTail_327k      ] all4={rF_rw['avg_all4']:.4f} all5={rF_rw['avg_all5']:.4f} weird={rF_rw['weird']:.4f} "
            f"creep={cut_res['RW_Open32Tail_327k']['creep_all4']:+.5f} "
            f"split_cos(dWg/dWu/dWd)={sc_rw['dWg']:.3f}/{sc_rw['dWu']:.3f}/{sc_rw['dWd']:.3f} ({iF_rw['sec']}s)",
            flush=True,
        )
        results["eval_248k"][cn] = cut_res
        flu.save_json_atomic(args.out_json, results)

    results["elapsed_sec"] = round(time.time() - t0, 2)
    flu.save_json_atomic(args.out_json, results)
    print(f"\n[Phase 4 DONE in {results['elapsed_sec']}s] saved -> {args.out_json}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("smoke", "cluster"), default="smoke")
    p.add_argument("--pack_dir", default="research/clean/neurons/m1_llm/local_pack")
    p.add_argument("--data_dir", default="/tmp/gpu_scratch/m1_llm")
    p.add_argument("--model_path", default="Qwen/Qwen3.5-2B")
    p.add_argument("--n_r0", type=int, default=32768)
    p.add_argument("--snaps_per_seq", type=int, default=10)
    p.add_argument("--n_closure_rounds", type=int, default=4)
    p.add_argument("--closure_n_seqs", type=int, default=16384)
    p.add_argument("--seq_len", type=int, default=24)
    p.add_argument("--bs", type=int, default=256)
    p.add_argument("--out_json", default="research/clean/neurons/out/m1_llm/math_treemap_phase4_100pct.json")
    args = p.parse_args()
    if args.mode == "smoke":
        run_smoke_local(args)
    else:
        run_cluster(args)


if __name__ == "__main__":
    main()
