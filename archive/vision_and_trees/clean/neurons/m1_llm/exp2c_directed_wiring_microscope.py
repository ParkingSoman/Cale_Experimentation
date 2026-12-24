"""Step 1 First-Principles Microscope: True Directed Parent->Child Wiring,
Tree Rungs (Rung-1 Leaves vs. Rung-2 Parents), Two-Door Sibling Geometry,
and Split-Half Creep Autopsy on Qwen3.5-2B Layer 22 -> Layer 23 + Word-Picker.

Runs cleanly on BOTH:
  - Local Apple M5 / CPU (`research/clean/neurons/m1_llm/local_pack/`, ~10-40s, zero download), AND
  - remote GPU Better-Than-Mac CUDA GPU (`/tmp/gpu_scratch/m1_llm/`, with full N=1,024 `det_cont_temp_probes.pt`).

Measures:
  1. True 1st-Order Directed Wiring (`L22 -> L23 MLP latch/msg`, `L22 -> L23 Attn`, `L22 -> Static Word-Picker`):
       - Exact tree sparsity (effective number of direct Layer-23 children per Layer-22 parent).
       - Rung-1 Leaf vs. Rung-2 Parent classification inside Layer 22.
       - Live Microchip Backward Sensitivity (`d L23_act / d L22_act`) vs. Pure 1st-Order Highway Weights
         (measures dead/gated-shut edges and reconvergent attention paths directly!).
  2. Two-Door Sibling Geometry Inside Layer 22 (Pure Weights vs. Live Co-Firing):
       - Shared latch (`W_gate`), shared message (`W_up`), shared outgoing wire (`W_down`),
         shared directed Layer-23 children (`E_gate`, `E_up`), and sign-flipped (`-up, -down`) twins!
       - How much of real co-firing (`G[K, d]`) is captured by top-k pure-weight vs. top-k live neighbors.
  3. Split-Half Creep & Tree-Sparsity Autopsy (`N/2` vs `N`):
       - Unconstrained `nK x nD` Cholesky vs. Sparse Local-Tree `top-k` (`k = 4, 8, 16, 32, 64, 128`)
         Cholesky on `c2p`, `c37p`, and `c75p` — testing whether eliminating small-eigenvalue
         inversion noise collapses doubling creep AND improves generalization!
       - Split-half weight-delta agreement (`cos(dW_A, dW_B)`) and Rung-1 vs. Rung-2 repair breakdown.
"""
import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fast_lab_utils as flu  # noqa: E402

SUITES = flu.SUITES


def set_exact_det():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


@torch.no_grad()
def compute_directed_wiring_weights(tail: flu.Qwen35Layer22Tail, L_static: torch.Tensor) -> Dict:
    """Pure-weight 1st-order directed Parent->Child wiring out of Layer 22 (ZERO examples!)."""
    dev = tail.norm.weight.device
    W_d22 = tail.l22_mlp.down_proj.weight.float()          # (d, M22) = (2048, 6144)
    g_l23_mlp = (1.0 + tail.l23.post_attention_layernorm.weight.float()).unsqueeze(1)  # (d, 1)
    g_l23_att = (1.0 + tail.l23.input_layernorm.weight.float()).unsqueeze(1)           # (d, 1)
    g_fin = (1.0 + tail.norm.weight.float()).unsqueeze(1)                              # (d, 1)

    W_g23 = tail.l23.mlp.gate_proj.weight.float()          # (M23, d)
    W_u23 = tail.l23.mlp.up_proj.weight.float()            # (M23, d)

    # 1st-order direct wiring matrices: (M23, M22)
    Wd_scaled_mlp23 = W_d22 * g_l23_mlp                    # (d, M22)
    E_gate = W_g23 @ Wd_scaled_mlp23                       # (6144, 6144)
    E_up = W_u23 @ Wd_scaled_mlp23                         # (6144, 6144)

    # Energy per Layer-22 neuron into Layer-23 MLP (latch + msg), Layer-23 Attn (Q/K/V), and Word-Picker
    e_l23_gate = E_gate.pow(2).sum(dim=0)                  # (M22,)
    e_l23_up = E_up.pow(2).sum(dim=0)                      # (M22,)
    e_l23_mlp = e_l23_gate + e_l23_up

    Wd_scaled_att = W_d22 * g_l23_att
    e_l23_q = (tail.l23.self_attn.q_proj.weight.float() @ Wd_scaled_att).pow(2).sum(dim=0)
    e_l23_k = (tail.l23.self_attn.k_proj.weight.float() @ Wd_scaled_att).pow(2).sum(dim=0)
    e_l23_v = (tail.l23.self_attn.v_proj.weight.float() @ Wd_scaled_att).pow(2).sum(dim=0)
    e_l23_attn = e_l23_q + e_l23_k + e_l23_v

    Wd_scaled_fin = W_d22 * g_fin
    L_st = L_static.to(device=dev, dtype=torch.float32)
    e_wp = (L_st @ Wd_scaled_fin).pow(2).sum(dim=0)        # (M22,)
    e_raw = W_d22.pow(2).sum(dim=0).clamp_min(1e-12)

    # Sparsity of L22 -> L23 direct children per Layer-22 parent
    E_comb2 = E_gate.pow(2) + E_up.pow(2)                  # (M23, M22)
    p = E_comb2 / E_comb2.sum(dim=0, keepdim=True).clamp_min(1e-12)
    # Effective number of children (exp(entropy)) & top-k energy concentration
    ent = -(p * p.clamp_min(1e-18).log()).sum(dim=0)
    eff_children = torch.exp(ent)                          # (M22,)
    p_sorted, _ = torch.sort(p, dim=0, descending=True)
    top1_frac = p_sorted[0]
    top16_frac = p_sorted[:16].sum(dim=0)
    top64_frac = p_sorted[:64].sum(dim=0)
    top256_frac = p_sorted[:256].sum(dim=0)

    # Compare against random isotropic vectors in d=2048 through the same W_g23/W_u23 (exact null baseline!)
    gen = torch.Generator(device="cpu").manual_seed(0)
    R_iso = F.normalize(torch.randn((W_d22.shape[0], 256), generator=gen), dim=0).to(dev)
    Er_comb2 = (W_g23 @ (R_iso * g_l23_mlp)).pow(2) + (W_u23 @ (R_iso * g_l23_mlp)).pow(2)
    pr = Er_comb2 / Er_comb2.sum(dim=0, keepdim=True).clamp_min(1e-12)
    eff_children_null = torch.exp(-(pr * pr.clamp_min(1e-18).log()).sum(dim=0))
    pr_sorted, _ = torch.sort(pr, dim=0, descending=True)

    # Normalized Leaf-vs-Parent ratio (compare against isotropic null baseline so scale differences don't fool us!)
    e_l23_tot = e_l23_mlp + e_l23_attn
    er_mlp = Er_comb2.sum(dim=0)
    er_att = (
        (tail.l23.self_attn.q_proj.weight.float() @ (R_iso * g_l23_att)).pow(2).sum(dim=0)
        + (tail.l23.self_attn.k_proj.weight.float() @ (R_iso * g_l23_att)).pow(2).sum(dim=0)
        + (tail.l23.self_attn.v_proj.weight.float() @ (R_iso * g_l23_att)).pow(2).sum(dim=0)
    )
    er_wp = (L_st @ (R_iso * g_fin)).pow(2).sum(dim=0)

    # Relative gain vs isotropic random direction (1.0 = isotropic average; >1 = actively aimed at that target!)
    wp_gain = (e_wp / e_raw) / float(er_wp.mean().item())
    l23_mlp_gain = (e_l23_mlp / e_raw) / float(er_mlp.mean().item())
    l23_attn_gain = (e_l23_attn / e_raw) / float(er_att.mean().item())
    l23_tot_gain = (e_l23_tot / e_raw) / float((er_mlp + er_att).mean().item())
    # Leafness score: fraction of normalized target pull going straight to Word-Picker vs Layer 23
    leaf_frac = wp_gain / (wp_gain + l23_tot_gain).clamp_min(1e-12)

    def qstats(t: torch.Tensor):
        v = t.float().cpu().numpy()
        return dict(
            mean=round(float(v.mean()), 4),
            p10=round(float(np.percentile(v, 10)), 4),
            p25=round(float(np.percentile(v, 25)), 4),
            med=round(float(np.percentile(v, 50)), 4),
            p75=round(float(np.percentile(v, 75)), 4),
            p90=round(float(np.percentile(v, 90)), 4),
            p99=round(float(np.percentile(v, 99)), 4),
        )

    summary = dict(
        eff_children_l23_mlp=qstats(eff_children),
        eff_children_isotropic_null=qstats(eff_children_null),
        top1_child_energy_frac=qstats(top1_frac),
        top16_children_energy_frac=qstats(top16_frac),
        top64_children_energy_frac=qstats(top64_frac),
        top256_children_energy_frac=qstats(top256_frac),
        null_top16_frac=round(float(pr_sorted[:16].sum(dim=0).mean().item()), 4),
        null_top64_frac=round(float(pr_sorted[:64].sum(dim=0).mean().item()), 4),
        wp_gain_vs_null=qstats(wp_gain),
        l23_mlp_gain_vs_null=qstats(l23_mlp_gain),
        l23_attn_gain_vs_null=qstats(l23_attn_gain),
        leaf_frac_norm=qstats(leaf_frac),
        n_strong_leaf_gt_060=int((leaf_frac > 0.60).sum().item()),
        n_mixed_040_060=int(((leaf_frac >= 0.40) & (leaf_frac <= 0.60)).sum().item()),
        n_strong_parent_lt_040=int((leaf_frac < 0.40).sum().item()),
    )
    return dict(
        summary=summary,
        E_gate=E_gate,
        E_up=E_up,
        leaf_frac=leaf_frac.cpu(),
        eff_children=eff_children.cpu(),
    )


def compute_live_microchip_sensitivity(
    tail: flu.Qwen35Layer22Tail,
    h_pa_cpu: torch.Tensor,
    E_gate: torch.Tensor,
    E_up: torch.Tensor,
    n_seqs: int = 16,
    n_sample_parents: int = 64,
    bs: int = 8,
) -> Dict:
    """Microchip Backward/Forward Sensitivity (`d L23_mlp_act / d L22_act`) vs. Pure 1st-Order Weights.

    Uses exact finite-difference directional derivatives (JVP via tangent perturbation on Layer-22 activations)
    through live frozen Layer 23 (RMSNorm + Gated Full Attention + RMSNorm + SwiGLU MLP) to measure:
      - How well 1st-order highway weights predict live causal gating strength (`Parent -> Child`)!
      - How much extra signal comes from live gate openness + Layer-23 attention reconvergence!
    """
    dev = tail.norm.weight.device
    mdtype = tail.norm.weight.dtype
    M22 = tail.l22_mlp.down_proj.in_features
    M23 = tail.l23.mlp.down_proj.in_features

    # Deterministically pick stratified sample of Layer-22 parents (spread across top/mid/low norm)
    with torch.no_grad():
        norms = tail.l22_mlp.down_proj.weight.float().norm(dim=0)
        order = torch.argsort(norms, descending=True)
        stride = max(M22 // n_sample_parents, 1)
        sample_p = order[::stride][:n_sample_parents].cpu()

        # Accumulate RMS live Jacobian J_live[c, p] (M23, n_sample_parents) and exact-direct (no-attn) J_noattn
        # Note: for a single parent p, perturbing h22 by eps * W_down[:, p] gives the exact sensitivity
        # of Layer-23 MLP activations to parent p's firing!
        W_d22 = tail.l22_mlp.down_proj.weight.float()  # (d, M22)
        W_p = W_d22[:, sample_p.to(dev)]               # (d, P)

        # First run base forward to capture h22, attn_out, and post-attn stream (and live gate derivatives!)
        n_use = min(n_seqs, len(h_pa_cpu))
        # Exact analytic 1-hop live derivative (direct highway through live RMSNorm + live SwiGLU gates, NO attn):
        # For each token t, d(a23_c)/d(h22_post_attn) = (d_silu(g23_c)*u23_c)*W_g23[c] + (silu(g23_c))*W_u23[c]
        # times live RMSNorm Jacobian. We compute BOTH direct-live (analytic) AND full-live (with L23 attention!)
        j_full_rms2 = torch.zeros((M23, len(sample_p)), dtype=torch.float64, device=dev)
        j_direct_rms2 = torch.zeros((M23, len(sample_p)), dtype=torch.float64, device=dev)
        j_signed_full = torch.zeros((M23, len(sample_p)), dtype=torch.float64, device=dev)
        n_tok = 0

        eps = 1e-2
        for st in range(0, n_use, bs):
            hb = h_pa_cpu[st:st + bs].to(device=dev, dtype=mdtype)
            B, T, d = hb.shape
            u22 = tail.l22_post_attn_ln(hb)
            a22 = F.silu(tail.l22_mlp.gate_proj(u22)) * tail.l22_mlp.up_proj(u22)  # (B, T, M22)
            h22 = hb + tail.l22_mlp.down_proj(a22)
            cos, sin = tail.get_rope(T, dev, mdtype)

            # Base Layer 23 pass
            att_out = tail.l23.self_attn(tail.l23.input_layernorm(h22), cos, sin)
            h23_mid = h22 + att_out
            u23_base = tail.l23.post_attention_layernorm(h23_mid)
            a23_base = (F.silu(tail.l23.mlp.gate_proj(u23_base)) * tail.l23.mlp.up_proj(u23_base)).float()

            # Compute exact sensitivity for each sampled parent p (vectorized over B, T)
            # Perturb h22 along W_p[:, pi] scaled by live firing sign/activity weight (or unit firing = causal wire!)
            for pi in range(len(sample_p)):
                wp = W_p[:, pi].to(mdtype).view(1, 1, d)
                # Direct-only (bypass L23 attention recompute -> pure direct highway through live RMSNorm + live L23 gates)
                u23_dir = tail.l23.post_attention_layernorm(h23_mid + eps * wp)
                a23_dir = (F.silu(tail.l23.mlp.gate_proj(u23_dir)) * tail.l23.mlp.up_proj(u23_dir)).float()
                da_dir = (a23_dir - a23_base) / eps  # (B, T, M23)
                j_direct_rms2[:, pi] += da_dir.pow(2).sum(dim=(0, 1)).double()

                # Full L23 (including L23 Gated Full Attention!)
                h22_p = h22 + eps * wp
                att_p = tail.l23.self_attn(tail.l23.input_layernorm(h22_p), cos, sin)
                u23_full = tail.l23.post_attention_layernorm(h22_p + att_p)
                a23_full = (F.silu(tail.l23.mlp.gate_proj(u23_full)) * tail.l23.mlp.up_proj(u23_full)).float()
                da_full = (a23_full - a23_base) / eps
                j_full_rms2[:, pi] += da_full.pow(2).sum(dim=(0, 1)).double()
                j_signed_full[:, pi] += da_full.sum(dim=(0, 1)).double()

            n_tok += B * T

        j_full = (j_full_rms2 / max(n_tok, 1)).sqrt().float()      # (M23, P)
        j_direct = (j_direct_rms2 / max(n_tok, 1)).sqrt().float()  # (M23, P)

        # Compare against pure 1st-order highway weights E_comb = sqrt(E_gate^2 + E_up^2)
        sp_dev = sample_p.to(dev)
        e_wt = (E_gate[:, sp_dev].pow(2) + E_up[:, sp_dev].pow(2)).sqrt()  # (M23, P)

        def col_corrs(A: torch.Tensor, B: torch.Tensor) -> List[float]:
            cs = []
            for i in range(A.shape[1]):
                a = A[:, i] - A[:, i].mean()
                b = B[:, i] - B[:, i].mean()
                den = (a.norm() * b.norm()).clamp_min(1e-12)
                cs.append(float((a @ b / den).item()))
            return cs

        def topk_overlap(A: torch.Tensor, B: torch.Tensor, k: int = 32) -> float:
            ia = torch.topk(A, k, dim=0).indices.cpu().numpy()
            ib = torch.topk(B, k, dim=0).indices.cpu().numpy()
            ovs = [len(set(ia[:, i]) & set(ib[:, i])) / float(k) for i in range(A.shape[1])]
            return float(np.mean(ovs))

        c_wt_vs_dir = col_corrs(e_wt, j_direct)
        c_wt_vs_full = col_corrs(e_wt, j_full)
        c_dir_vs_full = col_corrs(j_direct, j_full)

        # Effective live children count vs static weight children count
        p_live = j_full.pow(2) / j_full.pow(2).sum(dim=0, keepdim=True).clamp_min(1e-12)
        eff_live = torch.exp(-(p_live * p_live.clamp_min(1e-18).log()).sum(dim=0))
        p_live_sorted, _ = torch.sort(p_live, dim=0, descending=True)

        # Dead-edge check: among top-32 static weight children, what fraction stay in top-128 live children?
        ia32 = torch.topk(e_wt, 32, dim=0).indices.cpu().numpy()
        ib128 = torch.topk(j_full, 128, dim=0).indices.cpu().numpy()
        alive_top32_in_top128 = float(np.mean([len(set(ia32[:, i]) & set(ib128[:, i])) / 32.0 for i in range(e_wt.shape[1])]))

        return dict(
            n_seqs=n_use,
            n_sample_parents=len(sample_p),
            corr_pure_weight_vs_live_direct_med=round(float(np.median(c_wt_vs_dir)), 4),
            corr_pure_weight_vs_live_full_med=round(float(np.median(c_wt_vs_full)), 4),
            corr_live_direct_vs_live_full_med=round(float(np.median(c_dir_vs_full)), 4),
            top32_overlap_wt_vs_live_full=round(topk_overlap(e_wt, j_full, 32), 4),
            top32_overlap_dir_vs_full=round(topk_overlap(j_direct, j_full, 32), 4),
            top32_wt_surviving_in_top128_live=round(alive_top32_in_top128, 4),
            live_eff_children_med=round(float(eff_live.median().item()), 1),
            live_eff_children_p10=round(float(np.percentile(eff_live.cpu().numpy(), 10)), 1),
            live_eff_children_p90=round(float(np.percentile(eff_live.cpu().numpy(), 90)), 1),
            live_top16_energy_frac_med=round(float(p_live_sorted[:16].sum(dim=0).median().item()), 4),
            live_top64_energy_frac_med=round(float(p_live_sorted[:64].sum(dim=0).median().item()), 4),
        )


@torch.no_grad()
def compute_layer22_gram(tail: flu.Qwen35Layer22Tail, h_pa_cpu: torch.Tensor, bs: int = 32) -> torch.Tensor:
    dev = tail.norm.weight.device
    mdtype = tail.norm.weight.dtype
    M = tail.l22_mlp.gate_proj.out_features
    G = torch.zeros((M, M), dtype=torch.float32, device=dev)
    n_tok = 0
    for i in range(0, len(h_pa_cpu), bs):
        hb = h_pa_cpu[i:i + bs].to(device=dev, dtype=mdtype)
        u = tail.l22_post_attn_ln(hb).reshape(-1, hb.shape[-1])
        a = (F.silu(tail.l22_mlp.gate_proj(u)) * tail.l22_mlp.up_proj(u)).float()
        G.add_(a.T @ a)
        n_tok += int(a.shape[0])
    G.div_(max(n_tok, 1))
    return 0.5 * (G + G.T)


@torch.no_grad()
def analyze_two_door_sibling_geometry(
    tail: flu.Qwen35Layer22Tail,
    E_gate: torch.Tensor,
    G_det: torch.Tensor,
    G_diag: torch.Tensor,
    D: Sequence[int],
    K: Sequence[int],
) -> Dict:
    """Measure pure-weight two-door sibling structure vs. live co-firing sparsity (including double-negative twins!)."""
    dev = tail.norm.weight.device
    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)
    D_t = torch.as_tensor(D, dtype=torch.long, device=dev)

    Wg = F.normalize(tail.l22_mlp.gate_proj.weight.float(), dim=1)   # (M, d)
    Wu = F.normalize(tail.l22_mlp.up_proj.weight.float(), dim=1)     # (M, d)
    Wd = F.normalize(tail.l22_mlp.down_proj.weight.float().T, dim=1) # (M, d)
    Ec = F.normalize(E_gate.T.float(), dim=1)                        # (M, M23)

    S_gate = Wg[K_t] @ Wg[D_t].T       # (nK, nD)
    S_up = Wu[K_t] @ Wu[D_t].T
    S_down = Wd[K_t] @ Wd[D_t].T
    S_child = Ec[K_t] @ Ec[D_t].T

    # Two-door sign-invariant twin score:
    # SwiGLU(u) = SiLU(g·u)*(u_w·u)*d_w is INVARIANT under (u_w, d_w) -> (-u_w, -d_w)!
    # So true twin alignment = S_gate * (S_up * S_down) OR S_gate * |S_up| where sign(S_up) == sign(S_down)!
    S_same_sign_twin = S_gate.clamp_min(0) * S_up.clamp_min(0) * S_down.clamp_min(0)
    S_double_neg_twin = S_gate.clamp_min(0) * (-S_up).clamp_min(0) * (-S_down).clamp_min(0)

    # Live co-firing cosine similarity between K and D
    def gram_cos(G: torch.Tensor):
        dg = G.diagonal().clamp_min(1e-12).sqrt()
        return G.index_select(0, K_t).index_select(1, D_t) / (dg[K_t].unsqueeze(1) * dg[D_t].unsqueeze(0))

    C_det = gram_cos(G_det)
    C_diag = gram_cos(G_diag)

    # Check how strong max twins are & how sparse live co-firing is
    abs_det = C_det.abs()
    abs_diag = C_diag.abs()

    # Check energy concentration of live co-firing per deleted neuron (is co-firing sparse like a tree?)
    c2_diag = C_diag.pow(2)
    c2_sorted, _ = torch.sort(c2_diag, dim=0, descending=True)
    tot_c2 = c2_diag.sum(dim=0).clamp_min(1e-12)

    # How much of G_diag[K, D]^2 energy is captured by top-k neighbors picked by different criteria?
    capture = {}
    for label, score_mat in [
        ("weight_gate_abs", S_gate.abs()),
        ("weight_up_abs", S_up.abs()),
        ("weight_down_abs", S_down.abs()),
        ("weight_child23_abs", S_child.abs()),
        ("weight_twodoor_combined", (S_gate.abs() * S_up.abs()) + 0.5 * S_down.abs()),
        ("live_det_abs", abs_det),
        ("oracle_diag_abs", abs_diag),
    ]:
        row = {}
        for k in (8, 16, 32, 64, 128, 256):
            kk = min(k, len(K))
            idx = torch.topk(score_mat, kk, dim=0).indices  # (kk, nD)
            gathered = torch.gather(c2_diag, 0, idx).sum(dim=0) / tot_c2
            row[f"top{k}"] = round(float(gathered.mean().item()), 4)
        capture[label] = row

    # Check sign-flipped twins specifically: count pairs with S_gate > 0.25 and (S_up < -0.25 and S_down < -0.25)
    n_same_strong = int(((S_gate > 0.25) & (S_up > 0.25) & (S_down > 0.25)).sum().item())
    n_dneg_strong = int(((S_gate > 0.25) & (S_up < -0.25) & (S_down < -0.25)).sum().item())
    n_gate_only_strong = int((S_gate > 0.30).sum().item())
    n_down_only_strong = int((S_down.abs() > 0.30).sum().item())

    return dict(
        max_abs_cos_gate_med=round(float(S_gate.abs().max(dim=0).values.median().item()), 4),
        max_abs_cos_up_med=round(float(S_up.abs().max(dim=0).values.median().item()), 4),
        max_abs_cos_down_med=round(float(S_down.abs().max(dim=0).values.median().item()), 4),
        max_abs_cos_child23_med=round(float(S_child.abs().max(dim=0).values.median().item()), 4),
        max_abs_live_det_med=round(float(abs_det.max(dim=0).values.median().item()), 4),
        max_abs_live_diag_med=round(float(abs_diag.max(dim=0).values.median().item()), 4),
        frac_live_diag_pairs_lt_005=round(float((abs_diag < 0.05).float().mean().item()), 4),
        frac_live_diag_pairs_lt_010=round(float((abs_diag < 0.10).float().mean().item()), 4),
        diag_cofire_energy_top16=round(float((c2_sorted[:16].sum(dim=0) / tot_c2).mean().item()), 4),
        diag_cofire_energy_top64=round(float((c2_sorted[:64].sum(dim=0) / tot_c2).mean().item()), 4),
        diag_cofire_energy_top256=round(float((c2_sorted[:256].sum(dim=0) / tot_c2).mean().item()), 4),
        strong_pairs_same_sign=n_same_strong,
        strong_pairs_double_neg=n_dneg_strong,
        strong_pairs_gate_gt_030=n_gate_only_strong,
        strong_pairs_down_abs_gt_030=n_down_only_strong,
        cofire_energy_capture_by_criterion=capture,
    )


@torch.no_grad()
def apply_sparse_tree_write_only(
    mlp_orig: torch.nn.Module,
    G_master: torch.Tensor,
    score_KD: torch.Tensor,
    D: Sequence[int],
    K: Sequence[int],
    top_k: int,
    ridge: float = 1e-2,
) -> Tuple[torch.nn.Module, torch.Tensor]:
    """Sparse Local-Tree Write-Only Repair:
    Each deleted neuron d ONLY folds its outgoing wire into its top-k surviving tree neighbors
    (inverting a tiny k x k local matrix per deleted neuron instead of a noisy 3840 x 3840 matrix!).
    Returns `(mlp_repaired, dW_K)` where `dW_K` is `(d, nK)`.
    """
    m = flu.make_Z_mlp(mlp_orig, D)
    dev = mlp_orig.gate_proj.weight.device
    mdtype = mlp_orig.gate_proj.weight.dtype
    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)
    D_t = torch.as_tensor(D, dtype=torch.long, device=dev)

    G_KK = G_master.index_select(0, K_t).index_select(1, K_t).float()
    G_KD = G_master.index_select(0, K_t).index_select(1, D_t).float()
    Wd_D = mlp_orig.down_proj.weight.index_select(1, D_t).float()  # (d, nD)

    nK, nD = len(K), len(D)
    kk = min(int(top_k), nK)
    tr_k = max(float(G_KK.diagonal().sum().item()) / max(nK, 1), 1e-12)
    reg = ridge * tr_k

    # Pick top-k neighbors per deleted neuron d: (kk, nD)
    nbrs = torch.topk(score_KD, kk, dim=0).indices  # (kk, nD) in 0..nK-1

    # Batched small (kk x kk) Cholesky solve across all nD deleted neurons!
    # Process in chunks of 256 deleted neurons to stay tiny in RAM/VRAM
    dW_K = torch.zeros((Wd_D.shape[0], nK), dtype=torch.float32, device=dev)
    eye_k = torch.eye(kk, dtype=torch.float32, device=dev).unsqueeze(0)
    chunk = 256
    for st in range(0, nD, chunk):
        ed = min(nD, st + chunk)
        idx = nbrs[:, st:ed].T  # (B, kk)
        B = idx.shape[0]
        # Gather G_sub: (B, kk, kk)
        idx_r = idx.unsqueeze(2).expand(B, kk, kk)
        idx_c = idx.unsqueeze(1).expand(B, kk, kk)
        G_sub = G_KK[idx_r, idx_c] + reg * eye_k
        # Gather rhs g_kd: (B, kk, 1)
        d_arange = torch.arange(st, ed, device=dev).unsqueeze(1).expand(B, kk)
        rhs = G_KD[idx, d_arange].unsqueeze(2)  # (B, kk, 1)
        # Solve on CPU if MPS (LAPACK fast), else directly on dev
        if dev.type == "mps":
            alpha = torch.linalg.solve(G_sub.cpu(), rhs.cpu()).squeeze(2).to(dev)
        else:
            alpha = torch.linalg.solve(G_sub, rhs).squeeze(2)  # (B, kk)

        # Accumulate Wd_D[:, d] * alpha[d, r] into dW_K[:, nbr[d, r]]
        # Vectorized scatter_add:
        W_chunk = Wd_D[:, st:ed]  # (d, B)
        # (d, B, kk) -> (d, B*kk)
        contrib = (W_chunk.unsqueeze(2) * alpha.unsqueeze(0)).reshape(Wd_D.shape[0], B * kk)
        flat_idx = idx.reshape(1, B * kk).expand(Wd_D.shape[0], B * kk)
        dW_K.scatter_add_(1, flat_idx, contrib)

    m.down_proj.weight[:, K_t] += dW_K.to(mdtype)
    flu.apply_deleted_mask_(m, D)
    assert flu.verify_deleted_zero(m, D) == 0.0
    return m, dW_K


@torch.no_grad()
def eval_suites_fast(tail, eval_packs, z_mses, mlp_cand, bs=16) -> Dict[str, float]:
    row = {}
    for s in SUITES:
        row[s] = flu.eval_h23_mse(tail, eval_packs[s]["h_pa"], eval_packs[s]["h_fin"], mlp_cand, mse_Z=z_mses[s], bs=bs)
    return flu.summarize_suite_scores(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack_dir", default="research/clean/neurons/m1_llm/local_pack")
    ap.add_argument("--out_json", default="research/clean/neurons/out/m1_llm/exp2c_directed_wiring_microscope.json")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--sens_seqs", type=int, default=8)
    ap.add_argument("--sens_parents", type=int, default=32)
    args = ap.parse_args()

    t0 = time.time()
    set_exact_det()
    dev = flu.pick_best_device(args.device)
    dtype = flu.best_dtype_for(dev)
    print(f"[exp2c] device={dev} dtype={dtype} pack_dir={args.pack_dir}", flush=True)

    tail = flu.load_l22_tail_only(args.pack_dir, dev=dev, dtype=dtype)
    meta = torch.load(os.path.join(args.pack_dir, "mini_eval_meta.pt"), map_location="cpu", weights_only=False)
    lm_st = torch.load(os.path.join(args.pack_dir, "lm_head_static_metric.pt"), map_location="cpu", weights_only=False)
    L_static = lm_st["L_static"]

    p_det = torch.load(os.path.join(args.pack_dir, "probes_det_128.pt"), map_location="cpu", weights_only=False)["h_post_attn"]
    p_diag = torch.load(os.path.join(args.pack_dir, "probes_diag_128.pt"), map_location="cpu", weights_only=False)["h_post_attn"]
    eval_packs = {s: torch.load(os.path.join(args.pack_dir, f"mini_eval_{s}.pt"), map_location="cpu", weights_only=False) for s in SUITES}

    # Exact identity sanity check!
    id_err = flu.eval_h23_mse(tail, eval_packs["prose"]["h_pa"], eval_packs["prose"]["h_fin"], tail.l22_mlp, mse_Z=None, bs=16)
    print(f"[exp2c] identity_h23_mse={id_err:.3e}", flush=True)

    # 1. Pure-weight 1st-order directed wiring (L22 -> L23 + Word-Picker)
    t1 = time.time()
    dw = compute_directed_wiring_weights(tail, L_static)
    print(f"[exp2c] Part 1A Directed Wiring ({time.time()-t1:.1f}s):", json.dumps(dw["summary"], indent=2), flush=True)

    # 1B. Microchip live causal sensitivity (L22 -> L23) vs 1st-order highway weights
    t2 = time.time()
    sens = compute_live_microchip_sensitivity(
        tail, p_diag, dw["E_gate"], dw["E_up"], n_seqs=args.sens_seqs, n_sample_parents=args.sens_parents, bs=4
    )
    print(f"[exp2c] Part 1B Microchip Live Sensitivity ({time.time()-t2:.1f}s):", json.dumps(sens, indent=2), flush=True)

    # 2. Compute Grams: Full 128, Half A (0..64), Half B (64..128) on Det & Full 128 on Diag
    t3 = time.time()
    G_det_full = compute_layer22_gram(tail, p_det, bs=16)
    G_det_A = compute_layer22_gram(tail, p_det[:64], bs=16)
    G_det_B = compute_layer22_gram(tail, p_det[64:128], bs=16)
    G_diag_full = compute_layer22_gram(tail, p_diag, bs=16)
    print(f"[exp2c] Grams computed in {time.time()-t3:.1f}s", flush=True)

    # 3. Sibling geometry & Split-Half Sparse-Tree vs Full-Dense Cholesky Autopsy on c2p, c37p, c75p
    cuts_out = {}
    for cut in ("c2p", "c37p", "c75p"):
        D = meta["cuts"][cut]["D"]
        K = meta["cuts"][cut]["K"]
        z_mses = meta["z_mses_32"][cut]
        print(f"\n[exp2c] === Cut {cut} (|D|={len(D)}, |K|={len(K)}) ===", flush=True)

        sib = analyze_two_door_sibling_geometry(tail, dw["E_gate"], G_det_full, G_diag_full, D, K)
        print(f"  Sibling summary: max_gate={sib['max_abs_cos_gate_med']}, max_down={sib['max_abs_cos_down_med']}, "
              f"max_live_diag={sib['max_abs_live_diag_med']}, top64_capture(wt_comb vs det vs diag)="
              f"{sib['cofire_energy_capture_by_criterion']['weight_twodoor_combined']['top64']} / "
              f"{sib['cofire_energy_capture_by_criterion']['live_det_abs']['top64']} / "
              f"{sib['cofire_energy_capture_by_criterion']['oracle_diag_abs']['top64']}", flush=True)

        # Build pure-weight sibling score & live-det sibling score for sparse tree folding
        K_t = torch.as_tensor(K, dtype=torch.long, device=dev)
        D_t = torch.as_tensor(D, dtype=torch.long, device=dev)
        Wg = F.normalize(tail.l22_mlp.gate_proj.weight.float(), dim=1)
        Wu = F.normalize(tail.l22_mlp.up_proj.weight.float(), dim=1)
        Wd = F.normalize(tail.l22_mlp.down_proj.weight.float().T, dim=1)
        S_wt_comb = (Wg[K_t] @ Wg[D_t].T).abs() * (Wu[K_t] @ Wu[D_t].T).abs() + 0.5 * (Wd[K_t] @ Wd[D_t].T).abs()

        def norm_abs(G):
            dg = G.diagonal().clamp_min(1e-12).sqrt()
            return (G.index_select(0, K_t).index_select(1, D_t) / (dg[K_t].unsqueeze(1) * dg[D_t].unsqueeze(0))).abs()

        S_det_A = norm_abs(G_det_A)
        S_det_B = norm_abs(G_det_B)
        S_det_full = norm_abs(G_det_full)

        # Compare Full-Dense Cholesky vs Sparse Tree top-k (on Half A=64, Half B=64, Full=128) -> Creep + Split-Half Agreement!
        sweep = {}
        # Full dense (nK x nK inversion)
        m_A = flu.apply_write_only_swiglu_fast(tail.l22_mlp, G_det_A, D, K, ridge=1e-2)
        m_B = flu.apply_write_only_swiglu_fast(tail.l22_mlp, G_det_B, D, K, ridge=1e-2)
        m_F = flu.apply_write_only_swiglu_fast(tail.l22_mlp, G_det_full, D, K, ridge=1e-2)
        dA = (m_A.down_proj.weight[:, K_t] - tail.l22_mlp.down_proj.weight[:, K_t]).float()
        dB = (m_B.down_proj.weight[:, K_t] - tail.l22_mlp.down_proj.weight[:, K_t]).float()
        cos_AB_full = float((dA * dB).sum().item() / max(float(dA.norm().item() * dB.norm().item()), 1e-12))
        sc_A = eval_suites_fast(tail, eval_packs, z_mses, m_A)
        sc_B = eval_suites_fast(tail, eval_packs, z_mses, m_B)
        sc_F = eval_suites_fast(tail, eval_packs, z_mses, m_F)
        half_avg_4 = 0.5 * (sc_A["avg_all4"] + sc_B["avg_all4"])
        sweep["Dense_Full_nK"] = dict(
            n64_avg_all4=round(half_avg_4, 5),
            n128_all4=sc_F["avg_all4"],
            n128_weird=sc_F["weird_stress"],
            n128_all5=sc_F["avg_all5"],
            creep_64_to_128_all4=round(sc_F["avg_all4"] - half_avg_4, 5),
            split_half_dW_cos=round(cos_AB_full, 4),
            dW_norm_128=round(float((m_F.down_proj.weight[:, K_t] - tail.l22_mlp.down_proj.weight[:, K_t]).float().norm().item()), 3),
        )
        print(f"  Dense_Full_nK:  N64={half_avg_4*100:5.2f}% -> N128={sc_F['avg_all4']*100:5.2f}% (creep={(sc_F['avg_all4']-half_avg_4)*100:+5.2f} pts) | weird={sc_F['weird_stress']*100:5.2f}% | split_cos={cos_AB_full:.4f}", flush=True)

        # Sparse Local-Tree top-k using live Det neighbors vs Pure-Weight neighbors
        for mode_name, sA, sB, sF in [
            ("SparseTree_DetNbr", S_det_A, S_det_B, S_det_full),
            ("SparseTree_PureWtNbr", S_wt_comb, S_wt_comb, S_wt_comb),
        ]:
            for tk in (8, 16, 32, 64, 128):
                msA, dwA = apply_sparse_tree_write_only(tail.l22_mlp, G_det_A, sA, D, K, top_k=tk, ridge=1e-2)
                msB, dwB = apply_sparse_tree_write_only(tail.l22_mlp, G_det_B, sB, D, K, top_k=tk, ridge=1e-2)
                msF, dwF = apply_sparse_tree_write_only(tail.l22_mlp, G_det_full, sF, D, K, top_k=tk, ridge=1e-2)
                cos_AB = float((dwA * dwB).sum().item() / max(float(dwA.norm().item() * dwB.norm().item()), 1e-12))
                s_A = eval_suites_fast(tail, eval_packs, z_mses, msA)
                s_B = eval_suites_fast(tail, eval_packs, z_mses, msB)
                s_F = eval_suites_fast(tail, eval_packs, z_mses, msF)
                h4 = 0.5 * (s_A["avg_all4"] + s_B["avg_all4"])
                key = f"{mode_name}_k{tk}"
                sweep[key] = dict(
                    n64_avg_all4=round(h4, 5),
                    n128_all4=s_F["avg_all4"],
                    n128_weird=s_F["weird_stress"],
                    n128_all5=s_F["avg_all5"],
                    creep_64_to_128_all4=round(s_F["avg_all4"] - h4, 5),
                    split_half_dW_cos=round(cos_AB, 4),
                    dW_norm_128=round(float(dwF.norm().item()), 3),
                )
                print(f"  {key:24s}: N64={h4*100:5.2f}% -> N128={s_F['avg_all4']*100:5.2f}% (creep={(s_F['avg_all4']-h4)*100:+5.2f} pts) | weird={s_F['weird_stress']*100:5.2f}% | split_cos={cos_AB:.4f}", flush=True)

        # Also check Rung-1 Leaf vs Rung-2 Parent composition of deleted set D
        lf = dw["leaf_frac"].numpy()
        lf_D = lf[D]
        cuts_out[cut] = dict(
            nD=len(D),
            nK=len(K),
            D_leaf_frac_med=round(float(np.median(lf_D)), 4),
            D_n_strong_leaf=int((lf_D > 0.60).sum()),
            D_n_strong_parent=int((lf_D < 0.40).sum()),
            sibling_geometry=sib,
            sparse_tree_vs_dense_sweep=sweep,
        )

    out = dict(
        device=str(dev),
        dtype=str(dtype),
        identity_h23_mse=id_err,
        directed_wiring_weights=dw["summary"],
        microchip_live_sensitivity=sens,
        cuts=cuts_out,
        elapsed_sec=round(time.time() - t0, 1),
    )
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[exp2c] DONE in {out['elapsed_sec']}s -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
