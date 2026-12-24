#!/usr/bin/env python3
"""
Phase 46: Zero-Human-Text Dynamical Noether Symmetry Probing (`0` Words, `0` PLE, `0` SGD)
          + Nonlinear `FA vs DN` Causal Transport Impulse + Clean Static High-`T8` Benchmark!
============================================================================================

Synthesizes Blind Loop 37 (`Shonu Visionary #44` <-> `Blind Critic #52`):
  - **100.0% Raw Checkpoint Weights Only in Part 1:**
      * **`ple_absorber` COMPLETELY DISABLED** during all Noether probing (asserted via spy trap in `--smoke`!)
        because `ple_stream_3gram_bf16.safetensors` was ridge-fitted on natural human text (`core_operators.py`).
      * Pure-weight bulk vocab `V_clean`: excludes `all_special_ids` & zero/non-finite rows; keeps `[10th, 90th]`
        embedding-norm bulk split into `V_low [10%, 40%]` (seeds `0..31`) & `V_high [60%, 90%]` (seeds `32..63`)
        for a free built-in **`r_split(LowNorm32, HighNorm32)`** symbol-norm invariance gate!
  - **6 Hidden Dynamical Traps Eliminated (All Asserted in CPU `--smoke`):**
      1. Exact matched length `L == 24`, 4-token random sink prefix `[p0..p3]`, and exact matched final pair
         `(K0, s1)` at `pos = 22, 23` across ALL 5 paired discrete streams (`S_Rand`, `S_Induct`, `S_ShufNull`,
         `S_BindKV`, `S_PermRev`) — zero `pos=0` sink, zero length confound, zero final-token marginal confound!
      2. Scale-free, dead-expert-immune **Paired `t`-stats** (`0.0` on dead experts!) + exact **Noether ANOVA `ICC`**
         + exact **`8 x 8` Prefix x Final-Token Factorial ANOVA `CtxShare`** (`SS_tok + SS_ctx + SS_inter == SS_tot`)!
      3. Three orthogonal finite-group symmetries (`S_Induct`, zero-echo `S_BindKV` with randomized slot & separators,
         non-verbatim mirror `S_PermRev`) + multiset-identical order-only null `S_ShufNull`!
      4. Exact moment-matched continuous `O(2048)` Gaussian `S_GaussCov ~ N(mu_emb, Sigma_emb)` (`32` continuous
         Induction vs `32` continuous IID — zero token IDs at all!).
      5. Nonlinear 40-layer **`FA vs DN` Causal Transport Impulse** (`FA=OFF` vs `DN=OFF` on `S_Induct + S_BindKV`,
         raw checkpoint weights only, zero PLE) directly targeting Phase 45's `0.867` live `FA > DN` signal!
      6. Clean Static High-`T8` Benchmark `S_HiT8_Static = RG(C0 + G8_BackDoors_C0 + G_Bidir_Endo_Hop2)` (from cached `p45`).
  - **Fixed Anti-No-Op `_score_cand` + Unconditional `PAD_2200` 32-Tok Decode:**
      * Hard eligibility floor (`Triv_Bal <= 7.0`, `T_EN_p <= 0.40`, `T_ML_p <= 0.40`, `CL_gap >= +1.0`) permanently kills
        rare-specialist trivia no-ops (`U6_Grand6M1` scored `-1.1`, `Raw_35B` `-3.1`).
      * Part 3 ALWAYS runs 32-tok greedy decode on `PAD_2200` unconditionally!

Strict Zero-Human-Text / Zero-PLE-in-Probe / Zero-SGD / All-40L-Alive / `0` Layer Bands / `TF32=False` / `det == 0.0`.
"""
from __future__ import annotations

import argparse
import dataclasses
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
LAB_DIR = _HERE.parent
for _p in (
    str(_HERE),
    str(LAB_DIR / "vector_purify_lab"),
    str(LAB_DIR / "local_mac_lab"),
    str(LAB_DIR / "geometry_canvas"),
    str(LAB_DIR / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import phase35_perlayer_mf_partratio_and_ar_rescue as p35_mod  # noqa: E402
from honest_eval import set_exact_det  # noqa: E402
from phase11_twoport_door_surgery_and_audit import build_arith8_battery  # noqa: E402
from phase18_door_kurtosis_and_ortho_unify import compute_or_load_p18_geometry  # noqa: E402
from phase22_uni_attn_and_conjunction_field import compute_or_load_p22_uni1120_and_doors  # noqa: E402
from phase28_3d_forensic_and_signfixed_ops import build_p28_32_disjoint_train_probes  # noqa: E402
from phase33_pole_unify_write_and_erlang2 import prepare_train36_fullseq_batch  # noqa: E402
from phase40_dense_rlog_whitened_gibbs_and_twoscale import build_120_battery_with_ob  # noqa: E402
from phase42_signed_yself_graph_maxunion_and_glk64 import (  # noqa: E402
    build_forced_prefix_items,
    eval_pad2200_fast_margin,
    hardened_critic48_gate,
    within_layer_spearman_bands,
)
from phase43_dynroute_manifold_leverage_and_causal_depth import _ols_resid_1d_per_layer  # noqa: E402
from phase44_oracle_2tier_existence_e012_and_door5m import (  # noqa: E402
    P44Spec,
    _auroc,
    _eval_moe_p44_fast,
    capture_or_load_p44_oracle_and_prov,
    eval_train36_p44,
    run_merged_heldout_p44,
)
from phase45_endo_bidir_graph_and_act_unify import (  # noqa: E402
    compute_or_load_p45_bundle,
    rank_gauss_safe,
    safe_ols_resid_2d,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Pure-Weight Bulk Vocabulary & Exact Matched-`L=24` Finite-Group Generators
# ---------------------------------------------------------------------------

def build_pure_weight_vocab_pools(
    W_emb_norms: torch.Tensor,
    special_ids: set[int],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Pure weight-geometry vocab sanitization (`0` language filters, `0` special IDs):
      - Excludes `special_ids` & zero/non-finite rows.
      - Keeps `[10th, 90th]` norm bulk `V_clean`.
      - Splits `V_clean` into `V_low [10%, 40%]` and `V_high [60%, 90%]` for built-in split-half invariance!
    """
    n = W_emb_norms.detach().float().cpu()
    V = int(n.shape[0])
    valid = torch.isfinite(n) & (n > 1e-6)
    for sid in special_ids:
        if 0 <= int(sid) < V:
            valid[int(sid)] = False
    v_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
    v_n = n[v_idx]
    q10, q40, q60, q90 = torch.quantile(v_n, torch.tensor([0.10, 0.40, 0.60, 0.90])).tolist()
    v_clean = v_idx[(v_n >= q10) & (v_n <= q90)]
    v_low = v_idx[(v_n >= q10) & (v_n <= q40)]
    v_high = v_idx[(v_n >= q60) & (v_n <= q90)]
    return v_clean, v_low, v_high


def build_noether_discrete_streams(
    v_low: torch.Tensor,
    v_high: torch.Tensor,
    M: int = 64,
    seed: int = 2026,
) -> Dict[str, torch.Tensor]:
    """
    Constructs 6 exact `L == 24`, sink-protected (`p0..p3`), matched-final-pair (`pos 22..23 == (K0, s1)`)
    pure random-integer streams (`0` human words, `0` templates, `0` special IDs):
      - `S_Rand`     [M, 24]: 24 strictly distinct tokens ending in `(K0, s1)`
      - `S_Induct`   [M, 24]: `[p0..p3, R0, A0..A6, K0, s1, V0, A0..A6, K0, s1]` -> predicts `V0`!
      - `S_ShufNull` [M, 24]: Exact same 24-token multiset as `S_Induct`, fixed `p0..p3` & `(K0, s1)`,
                              deranged `pos 4..21` with ZERO adjacent `(K0, s1)`!
      - `S_BindKV`   [M, 24]: `[p0..p3, R0, R1, 4x(K_j, s1, V_j, s2) shuffled, K0, s1]` -> predicts `V0`!
      - `S_PermRev`  [M, 24]: `[p0..p3, R0, V0, s1, K0, A0..A6, A6..A0, K0, s1]` (non-verbatim mirror!) -> predicts `V0`!
      - `S_Grid_8x8` [64, 24]: Exact 8 random 23-token prefixes x 8 random final tokens (`4 low + 4 high` each!)
      - `targets_v0` [M]: Ground-truth `V0` token ID for zero-supervision next-token accuracy check!
    """
    assert M % 2 == 0 and M >= 8
    g = torch.Generator(device="cpu").manual_seed(seed)
    half = M // 2
    L = 24
    s_rand = torch.empty((M, L), dtype=torch.long)
    s_ind = torch.empty((M, L), dtype=torch.long)
    s_shuf = torch.empty((M, L), dtype=torch.long)
    s_kv = torch.empty((M, L), dtype=torch.long)
    s_rev = torch.empty((M, L), dtype=torch.long)
    targets_v0 = torch.empty(M, dtype=torch.long)

    # Need 32 distinct tokens per alphabet: 4 sink + 7 A + 4 K + 4 V + 2 sep + 11 R = 32
    for m in range(M):
        pool = v_low if m < half else v_high
        pick = pool[torch.randperm(int(pool.shape[0]), generator=g)[:32]].tolist()
        p0, p1, p2, p3 = pick[0:4]
        A = pick[4:11]          # 7 symbols A0..A6
        K = pick[11:15]         # 4 keys K0..K3
        V = pick[15:19]         # 4 values V0..V3
        s1, s2 = pick[19], pick[20]
        R = pick[21:32]         # 11 distinct distractors R0..R10
        targets_v0[m] = V[0]

        # 1. `S_Rand`: 24 strictly distinct tokens ending in `(K0, s1)`
        #    [p0..p3, R0..R10 (11), A0..A6 (7), K0, s1] -> 4 + 11 + 7 + 2 = 24!
        s_rand[m] = torch.tensor([p0, p1, p2, p3] + R + A + [K[0], s1], dtype=torch.long)

        # 2. `S_Induct`: [p0..p3, R0, A0..A6, K0, s1, V0, A0..A6, K0, s1] -> 4 + 1 + 10 + 9 = 24!
        ind_row = [p0, p1, p2, p3, R[0]] + A + [K[0], s1, V[0]] + A + [K[0], s1]
        assert len(ind_row) == L
        s_ind[m] = torch.tensor(ind_row, dtype=torch.long)

        # 3. `S_ShufNull`: Exact multiset of `ind_row`, fixed `0..3` & `22..23`, deranged `4..21` with no `(K0, s1)` bigram!
        mid_orig = ind_row[4:22]
        mid_shuf = None
        for _ in range(200):
            perm = torch.randperm(len(mid_orig), generator=g).tolist()
            cand = [mid_orig[i] for i in perm]
            has_adj = any(cand[i] == K[0] and cand[i + 1] == s1 for i in range(len(cand) - 1))
            is_diff = cand != mid_orig
            if (not has_adj) and is_diff:
                mid_shuf = cand
                break
        assert mid_shuf is not None, "Failed to find clean multiset derangement!"
        s_shuf[m] = torch.tensor([p0, p1, p2, p3] + mid_shuf + [K[0], s1], dtype=torch.long)

        # 4. `S_BindKV`: [p0..p3, R0, R1, 4x(K_j, s1, V_j, s2) in random slot order, K0, s1] -> 6 + 16 + 2 = 24!
        slot_ord = torch.randperm(4, generator=g).tolist()
        kv_body: List[int] = []
        for j in slot_ord:
            kv_body.extend([K[j], s1, V[j], s2])
        kv_row = [p0, p1, p2, p3, R[0], R[1]] + kv_body + [K[0], s1]
        assert len(kv_row) == L
        s_kv[m] = torch.tensor(kv_row, dtype=torch.long)

        # 5. `S_PermRev`: [p0..p3, R0, V0, s1, K0, A0..A6, A6..A0, K0, s1] -> 5 + 10 + 9 = 24!
        rev_row = [p0, p1, p2, p3, R[0], V[0], s1, K[0]] + A + list(reversed(A)) + [K[0], s1]
        assert len(rev_row) == L
        s_rev[m] = torch.tensor(rev_row, dtype=torch.long)

    # 6. `S_Grid_8x8` [64, 24]: 8 random 23-tok prefixes (4 low, 4 high) x 8 random final tokens (4 low, 4 high)
    low_draw = v_low[torch.randperm(int(v_low.shape[0]), generator=g)[: 4 * 23 + 4]]
    high_draw = v_high[torch.randperm(int(v_high.shape[0]), generator=g)[: 4 * 23 + 4]]
    prefixes = torch.cat([low_draw[: 4 * 23].view(4, 23), high_draw[: 4 * 23].view(4, 23)], dim=0)  # [8, 23]
    finals = torch.cat([low_draw[4 * 23 :], high_draw[4 * 23 :]], dim=0)  # [8]
    grid = torch.empty((64, L), dtype=torch.long)
    for i in range(8):
        for j in range(8):
            grid[i * 8 + j, :23] = prefixes[i]
            grid[i * 8 + j, 23] = finals[j]

    return {
        "S_Rand": s_rand,
        "S_Induct": s_ind,
        "S_ShufNull": s_shuf,
        "S_BindKV": s_kv,
        "S_PermRev": s_rev,
        "S_Grid_8x8": grid,
        "targets_v0": targets_v0,
    }


def build_moment_matched_gaussian_streams(
    W_emb_clean: torch.Tensor,
    n_pairs: int = 32,
    seed: int = 2026046,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exact moment-matched continuous `O(2048)` Gaussian streams (`0` token IDs at all!):
      - Fits `(mu_emb, Sigma_emb)` strictly on `W_emb[V_clean]`.
      - Returns `(G_Induct [n_pairs, 24, D], G_IID [n_pairs, 24, D])` sharing exact `p0..p3` & final `(k0, s1)`!
    """
    dev = W_emb_clean.device
    W = W_emb_clean.float()
    N, D = W.shape
    mu = W.mean(dim=0)
    Wc = W - mu.unsqueeze(0)
    # Exact symmetric square-root / Cholesky factor of `(Sigma + 1e-6 I)` in FP64!
    cov = (Wc.T @ Wc).double() / float(max(N - 1, 1))
    cov.diagonal().add_(1e-6)
    L_chol = torch.linalg.cholesky(cov).float()  # [D, D]

    g = torch.Generator(device="cpu").manual_seed(seed)
    # Draw `n_pairs * 25` independent unit Gaussians on CPU for strict determinism, transform on `dev`
    Z = torch.randn((n_pairs, 25, D), generator=g).to(dev)
    X = mu.view(1, 1, D) + torch.matmul(Z, L_chol.T)  # exact `N(mu, Sigma)`!

    # Indices per sample `m`:
    #   0..3 = p0..p3, 4 = r0, 5..11 = u0..u6, 12 = k0, 13 = s1, 14 = v0, 15..24 = 10 extra IID r1..r10
    G_ind = torch.empty((n_pairs, 24, D), device=dev, dtype=torch.float32)
    G_iid = torch.empty((n_pairs, 24, D), device=dev, dtype=torch.float32)

    # `G_ind`: `[p0..p3, r0, u0..u6, k0, s1, v0, u0..u6, k0, s1]` (exact `L=24` mirror of `S_Induct`!)
    G_ind[:, 0:15, :] = X[:, 0:15, :]
    G_ind[:, 15:22, :] = X[:, 5:12, :]
    G_ind[:, 22, :] = X[:, 12, :]
    G_ind[:, 23, :] = X[:, 13, :]

    # `G_iid`: `[p0..p3, r0, r1..r10, u0..u6, k0, s1]` (24 independent draws, exact matched `p0..p3` & `(k0, s1)`!)
    G_iid[:, 0:5, :] = X[:, 0:5, :]
    G_iid[:, 5:15, :] = X[:, 15:25, :]
    G_iid[:, 15:22, :] = X[:, 5:12, :]
    G_iid[:, 22, :] = X[:, 12, :]
    G_iid[:, 23, :] = X[:, 13, :]
    return G_ind, G_iid


# ---------------------------------------------------------------------------
# 2. Pure-Raw-Weight (`ple_absorber` STRICTLY UNCALLED!) Forward Capture + Noether Math
# ---------------------------------------------------------------------------

def paired_t_dead_safe(A: torch.Tensor, B: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Dead-expert-immune paired `t`-statistic along `dim=0` (FP64-safe): exact `0.0` when `A == B` or constant dead!"""
    d = A.double() - B.double()
    mu = d.mean(dim=0)
    var = d.var(dim=0, unbiased=False)
    out = torch.where(mu.abs() < 1e-10, torch.zeros_like(mu), mu / torch.sqrt(var + eps))
    return out.float()


def welch_t_dead_safe(A: torch.Tensor, B: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Dead-expert-immune unpaired Welch `t`-statistic along `dim=0` (FP64-safe): exact `0.0` when both constant/dead!"""
    Af, Bf = A.double(), B.double()
    mu = Af.mean(dim=0) - Bf.mean(dim=0)
    v = 0.5 * (Af.var(dim=0, unbiased=False) + Bf.var(dim=0, unbiased=False))
    out = torch.where(mu.abs() < 1e-10, torch.zeros_like(mu), mu / torch.sqrt(v + eps))
    return out.float()


def noether_template_icc(stack_t_m: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Exact scale-invariant Noether ANOVA ICC over `[T_templates, M_symbols, ...]` (FP64-safe):
      `ICC = Var_template(E_symbol[r]) / (Var_total(r) + eps)`
    Constant/dead experts (`Var_total <= 1e-10 * scale`) score exact `0.0`!
    """
    X = stack_t_m.double()
    mu_tot = X.mean(dim=(0, 1), keepdim=True)
    var_tot = (X - mu_tot).pow(2).mean(dim=(0, 1))
    scale = X.pow(2).mean(dim=(0, 1)).clamp_min(1.0)
    mu_tmpl = X.mean(dim=1)  # [T, ...]
    var_tmpl = (mu_tmpl - mu_tot.squeeze(1)).pow(2).mean(dim=0)
    out = torch.where(var_tot <= 1e-10 * scale, torch.zeros_like(var_tot), var_tmpl / (var_tot + eps))
    return out.float()


def grid_8x8_anova_ctx_share(grid_8_8: torch.Tensor, eps: float = 1e-8) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """
    Exact orthogonal 2-way ANOVA over `[8_prefixes, 8_finals, ...]` at matched `pos = 23` (FP64-safe):
      `SS_tot = SS_ctx + SS_tok + SS_inter` (exact to FP64 precision!).
    Returns `(ctx_share = (SS_ctx + SS_inter)/(SS_tot + eps), inter_share = SS_inter/(SS_tot + eps), (SS_ctx, SS_tok, SS_inter, SS_tot))`.
    Constant/dead experts (`SS_tot <= 1e-10 * scale`) score exact `0.0`!
    """
    X = grid_8_8.double()
    mu = X.mean(dim=(0, 1), keepdim=True)
    mu_ctx = X.mean(dim=1, keepdim=True)  # [8, 1, ...]
    mu_tok = X.mean(dim=0, keepdim=True)  # [1, 8, ...]
    ss_tot = (X - mu).pow(2).sum(dim=(0, 1))
    ss_ctx = (mu_ctx - mu).pow(2).sum(dim=(0, 1)) * float(X.shape[1])
    ss_tok = (mu_tok - mu).pow(2).sum(dim=(0, 1)) * float(X.shape[0])
    ss_inter = (X - mu_ctx - mu_tok + mu).pow(2).sum(dim=(0, 1))
    scale = X.pow(2).sum(dim=(0, 1)).clamp_min(1.0)
    dead = ss_tot <= 1e-10 * scale
    ctx_share = torch.where(dead, torch.zeros_like(ss_tot), (ss_ctx + ss_inter) / (ss_tot + eps))
    inter_share = torch.where(dead, torch.zeros_like(ss_tot), ss_inter / (ss_tot + eps))
    return ctx_share.float(), inter_share.float(), (ss_ctx.float(), ss_tok.float(), ss_inter.float(), ss_tot.float())


@torch.no_grad()
def capture_noether_stream_raw_only(
    engine: Any,
    x_in: torch.Tensor,
    *,
    is_embeds: bool = False,
    attn_ablate: Optional[str] = None,  # None | "FA_OFF" | "DN_OFF"
    return_top1: bool = False,
) -> Dict[str, torch.Tensor]:
    """
    Strictly RAW-CHECKPOINT-WEIGHTS-ONLY 40L forward pass (`ple_absorber` NEVER touched!).
    Captures at exact matched final query position `pos = L - 1`:
      - `r_std`   [B, R, 256]: per-sample standardized dense router logits
      - `r_pos`   [B, R, 256]: `ReLU(r_std)`
      - `top8`    [B, R, 256]: exact Top-8 binary selection mask
      - `ao_norm` [B, R]:      live Attention write norm `||ao_L[pos=L-1]||`
      - `top1`    [B]:         optional greedy next-token ID at `pos = L - 1`
    """
    dev = engine.device
    R, D, HC, E = int(engine.R), int(engine.D), int(engine.HC), 256
    if is_embeds:
        B, L, _ = x_in.shape
        pt_mask = torch.zeros((B, L), dtype=torch.long, device=dev)
        h = x_in.to(device=dev, dtype=engine.dtype).repeat(1, 1, HC)
    else:
        pt_mask = x_in.to(device=dev, dtype=torch.long)
        B, L = pt_mask.shape
        h = engine.embed_tokens(pt_mask).repeat(1, 1, HC)

    am = torch.ones((B, L), dtype=torch.long, device=dev)
    pe, idx_m, conv_m = engine._make_pos_and_masks(pt_mask, am, cache=None)

    r_std = torch.empty((B, R, E), device=dev, dtype=torch.float32)
    top8 = torch.zeros((B, R, E), device=dev, dtype=torch.float32)
    ao_norm = torch.empty((B, R), device=dev, dtype=torch.float32)

    for layer_idx in range(R):
        layer = engine.layers[layer_idx]
        # PURITY INVARIANT: `engine.ple_absorber` is NEVER called here (100% raw checkpoint weights only!)
        a_i, ha, ai = layer.attn_hyper_connection(h)
        is_dn = (layer.layer_type == "linear_attention")
        if (attn_ablate == "DN_OFF" and is_dn) or (attn_ablate == "FA_OFF" and not is_dn):
            ao = torch.zeros_like(a_i)
        else:
            ao = layer.linear_attn(a_i, cache=None, attention_mask=conv_m) if is_dn else layer.self_attn(a_i, pe, attention_mask=idx_m, cache=None)[0]

        ao_norm[:, layer_idx] = ao[:, -1, :].float().norm(dim=-1)
        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        mi, hm, mj = layer.mlp_hyper_connection(hpa)

        # Dense router logits & exact Top-8 selection strictly at matched `pos = L - 1`!
        rl_last = F.linear(mi[:, -1, :], layer.mlp.gate.weight).float()
        rl_c = rl_last - rl_last.mean(dim=-1, keepdim=True)
        rl_s = rl_c / rl_c.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-5)
        r_std[:, layer_idx, :] = rl_s
        t8_idx = torch.topk(rl_s, k=int(engine.moe_nf4[layer_idx].top_k), dim=-1).indices
        top8[:, layer_idx, :].scatter_(-1, t8_idx, 1.0)

        mf = mi.reshape(B * L, D)
        sh = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        mo, _ = _eval_moe_p44_fast(engine.moe_nf4[layer_idx], mf, layer.mlp.gate.weight, layer_idx, None, active_mask=None)
        h = hm + ((mo + sh).view(B, L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)

    out: Dict[str, torch.Tensor] = {
        "r_std": r_std.cpu(),
        "r_pos": F.relu(r_std).cpu(),
        "top8": top8.cpu(),
        "ao_norm": ao_norm.cpu(),
    }
    if return_top1:
        logits = F.linear(engine.final_mixer(h[:, -1:, :])[:, 0, :], engine.lm_head_weight).float()
        out["top1"] = logits.argmax(dim=-1).cpu()
    return out


# ---------------------------------------------------------------------------
# 3. Part 1 Builder & Cache (`p46_noether_dyn.pt`, `~14s` on A100!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_or_load_p46_noether(
    engine: Any,
    cache_path: Path,
) -> Dict[str, Any]:
    if cache_path.exists():
        print(f"  [Part 1] Loaded cached `{cache_path.name}`!", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    t0 = time.time()
    dev = engine.device
    R, E, J = int(engine.R), 256, 512
    all_e = torch.arange(E, device=dev, dtype=torch.long)

    # 1. Pure-weight bulk vocab + norm covariates `[norm_r, norm_wg, norm_wu, norm_wd]` (`~1.0s`)
    W_emb = engine.embed_tokens.weight.detach()
    emb_norms = W_emb.float().norm(dim=-1).cpu()
    special_ids = set(int(i) for i in getattr(engine.tokenizer, "all_special_ids", []) if i is not None)
    v_clean, v_low, v_high = build_pure_weight_vocab_pools(emb_norms, special_ids)
    streams = build_noether_discrete_streams(v_low, v_high, M=64, seed=2026)

    norm_r = torch.empty((R, E), device=dev); norm_wg = torch.empty((R, E), device=dev)
    norm_wu = torch.empty((R, E), device=dev); norm_wd = torch.empty((R, E), device=dev)
    for L in range(R):
        norm_r[L] = engine.layers[L].mlp.gate.weight.float().norm(dim=-1)
        moe = engine.moe_nf4[L]
        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, all_e, torch.bfloat16).float()
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.bfloat16).float()
        norm_wg[L] = gu[:, :J, :].pow(2).sum((1, 2)).clamp_min(1e-8).sqrt()
        norm_wu[L] = gu[:, J:, :].pow(2).sum((1, 2)).clamp_min(1e-8).sqrt()
        norm_wd[L] = dn.pow(2).sum((1, 2)).clamp_min(1e-8).sqrt()
        del gu, dn
    covs = [norm_r, norm_wg, norm_wu, norm_wd]

    # 2. Run ALL 9 raw-checkpoint (`ple_absorber` UNCALLED!) `L=24` passes (`~12s` total!)
    cap_rand = capture_noether_stream_raw_only(engine, streams["S_Rand"], return_top1=True)
    cap_ind  = capture_noether_stream_raw_only(engine, streams["S_Induct"], return_top1=True)
    cap_shuf = capture_noether_stream_raw_only(engine, streams["S_ShufNull"], return_top1=True)
    cap_kv   = capture_noether_stream_raw_only(engine, streams["S_BindKV"], return_top1=True)
    cap_rev  = capture_noether_stream_raw_only(engine, streams["S_PermRev"], return_top1=True)
    cap_grid = capture_noether_stream_raw_only(engine, streams["S_Grid_8x8"], return_top1=False)

    # Moment-matched continuous `O(2048)` Gaussian (`32` Induct + `32` IID = 1 single `B=64, L=24` pass!)
    G_ind, G_iid = build_moment_matched_gaussian_streams(W_emb[v_clean.to(dev)], n_pairs=32, seed=2026046)
    cap_gauss = capture_noether_stream_raw_only(engine, torch.cat([G_ind, G_iid], dim=0), is_embeds=True)
    del G_ind, G_iid

    # Nonlinear `FA vs DN` Causal Transport Impulse on balanced `32 Induct (16 low + 16 high) + 32 BindKV (16 low + 16 high)`!
    idx_mix = list(range(0, 16)) + list(range(32, 48))
    mix_x = torch.cat([streams["S_Induct"][idx_mix], streams["S_BindKV"][idx_mix]], dim=0)  # [64, 24]
    mix_full_r = torch.cat([cap_ind["r_std"][idx_mix], cap_kv["r_std"][idx_mix]], dim=0)
    mix_full_p = torch.cat([cap_ind["r_pos"][idx_mix], cap_kv["r_pos"][idx_mix]], dim=0)
    mix_full_t = torch.cat([cap_ind["top8"][idx_mix], cap_kv["top8"][idx_mix]], dim=0)
    cap_fa_off = capture_noether_stream_raw_only(engine, mix_x, attn_ablate="FA_OFF")
    cap_dn_off = capture_noether_stream_raw_only(engine, mix_x, attn_ablate="DN_OFF")

    # 3. Zero-Supervision Physics Sanity Checks (raw next-token accuracy on `V0` + `DepthNorm_FA_gt_DN` AUROC!)
    tv0 = streams["targets_v0"]
    dn_idx = [L for L in range(R) if engine.layers[L].layer_type == "linear_attention"]
    fa_idx = [L for L in range(R) if engine.layers[L].layer_type != "linear_attention"]
    ao_all = torch.cat([cap_ind["ao_norm"], cap_kv["ao_norm"], cap_rev["ao_norm"], cap_rand["ao_norm"]], dim=0)  # [256, 40]
    ao_dn = ao_all / ao_all.mean(dim=0, keepdim=True).clamp_min(1e-6)
    sc_fa_gt_dn = ao_dn[:, fa_idx].mean(-1) - ao_dn[:, dn_idx].mean(-1)
    physics_check = {
        "v_clean_n": int(v_clean.shape[0]), "v_low_n": int(v_low.shape[0]), "v_high_n": int(v_high.shape[0]),
        "acc_Induct_V0": round(float((cap_ind["top1"] == tv0).float().mean().item()), 4),
        "acc_BindKV_V0": round(float((cap_kv["top1"] == tv0).float().mean().item()), 4),
        "acc_PermRev_V0": round(float((cap_rev["top1"] == tv0).float().mean().item()), 4),
        "acc_ShufNull_V0": round(float((cap_shuf["top1"] == tv0).float().mean().item()), 4),
        "acc_Rand_V0": round(float((cap_rand["top1"] == tv0).float().mean().item()), 4),
        "FA_gt_DN_AUROC_Induct_vs_Rand": _auroc(sc_fa_gt_dn[0:64], sc_fa_gt_dn[192:256]),
        "FA_gt_DN_AUROC_BindKV_vs_Rand": _auroc(sc_fa_gt_dn[64:128], sc_fa_gt_dn[192:256]),
        "FA_gt_DN_AUROC_PermRev_vs_Rand": _auroc(sc_fa_gt_dn[128:192], sc_fa_gt_dn[192:256]),
    }

    # 4. Extract ALL Norm-Residualized Observables + Exact Split-Half (`LowNorm32` vs `HighNorm32`) Invariance `r_split`!
    raw_obs: Dict[str, torch.Tensor] = {}
    split_r: Dict[str, float] = {}

    def _add_paired(name: str, A: torch.Tensor, B: torch.Tensor, split_idx_lo: slice = slice(0, 32), split_idx_hi: slice = slice(32, 64)) -> None:
        full_m = paired_t_dead_safe(A, B)
        lo_m = paired_t_dead_safe(A[split_idx_lo], B[split_idx_lo])
        hi_m = paired_t_dead_safe(A[split_idx_hi], B[split_idx_hi])
        raw_obs[name] = full_m
        split_r[name] = within_layer_spearman_bands(lo_m.to(dev), hi_m.to(dev))[0]

    # Symmetry Group 1: Induction (`vs Rand` and exact multiset `vs ShufNull`)
    _add_paired("N1a_Induct_Act", cap_ind["r_pos"], cap_rand["r_pos"])
    _add_paired("N1a_Induct_T8",  cap_ind["top8"],  cap_rand["top8"])
    _add_paired("N1a_Induct_Raw", cap_ind["r_std"], cap_rand["r_std"])
    _add_paired("N1b_IndShuf_Act", cap_ind["r_pos"], cap_shuf["r_pos"])
    _add_paired("N1b_IndShuf_T8",  cap_ind["top8"],  cap_shuf["top8"])

    # Symmetry Group 2: Zero-Text Open-Book KV Binding (`vs Rand`, matched `(K0, s1)`)
    _add_paired("N2_BindKV_Act", cap_kv["r_pos"], cap_rand["r_pos"])
    _add_paired("N2_BindKV_T8",  cap_kv["top8"],  cap_rand["top8"])
    _add_paired("N2_BindKV_Raw", cap_kv["r_std"], cap_rand["r_std"])

    # Symmetry Group 3: Non-Verbatim Mirror Reversal (`vs Rand`, matched `(K0, s1)`)
    _add_paired("N3_PermRev_Act", cap_rev["r_pos"], cap_rand["r_pos"])
    _add_paired("N3_PermRev_T8",  cap_rev["top8"],  cap_rand["top8"])

    # Symmetry Group 4: Exact Scale-Invariant Noether ANOVA `ICC` (across all 5 paired templates!)
    st5_raw = torch.stack([cap_ind["r_std"], cap_kv["r_std"], cap_rev["r_std"], cap_shuf["r_std"], cap_rand["r_std"]], dim=0)
    st5_pos = torch.stack([cap_ind["r_pos"], cap_kv["r_pos"], cap_rev["r_pos"], cap_shuf["r_pos"], cap_rand["r_pos"]], dim=0)
    raw_obs["N4a_Noether_ICC_Raw"] = noether_template_icc(st5_raw)
    split_r["N4a_Noether_ICC_Raw"] = within_layer_spearman_bands(noether_template_icc(st5_raw[:, :32]).to(dev), noether_template_icc(st5_raw[:, 32:]).to(dev))[0]
    raw_obs["N4b_Noether_ICC_Act"] = noether_template_icc(st5_pos)
    split_r["N4b_Noether_ICC_Act"] = within_layer_spearman_bands(noether_template_icc(st5_pos[:, :32]).to(dev), noether_template_icc(st5_pos[:, 32:]).to(dev))[0]

    # Symmetry Group 5: Exact `8 x 8` Prefix x Final-Token Factorial ANOVA at `pos = 23`!
    g_raw = cap_grid["r_std"].view(8, 8, R, E)
    g_pos = cap_grid["r_pos"].view(8, 8, R, E)
    g_t8  = cap_grid["top8"].view(8, 8, R, E)
    c_raw, i_raw, _ = grid_8x8_anova_ctx_share(g_raw)
    c_pos, i_pos, _ = grid_8x8_anova_ctx_share(g_pos)
    c_t8,  _,     _ = grid_8x8_anova_ctx_share(g_t8)
    raw_obs["N5a_CtxShare_Raw"] = c_raw
    raw_obs["N5b_InterShare_Raw"] = i_raw
    raw_obs["N5c_CtxShare_Act"] = c_pos
    raw_obs["N5d_CtxShare_T8"] = c_t8
    # Split-half across `Low4x4` vs `High4x4` subgrids!
    split_r["N5a_CtxShare_Raw"]   = within_layer_spearman_bands(grid_8x8_anova_ctx_share(g_raw[:4, :4])[0].to(dev), grid_8x8_anova_ctx_share(g_raw[4:, 4:])[0].to(dev))[0]
    split_r["N5b_InterShare_Raw"] = within_layer_spearman_bands(grid_8x8_anova_ctx_share(g_raw[:4, :4])[1].to(dev), grid_8x8_anova_ctx_share(g_raw[4:, 4:])[1].to(dev))[0]
    split_r["N5c_CtxShare_Act"]   = within_layer_spearman_bands(grid_8x8_anova_ctx_share(g_pos[:4, :4])[0].to(dev), grid_8x8_anova_ctx_share(g_pos[4:, 4:])[0].to(dev))[0]
    split_r["N5d_CtxShare_T8"]    = within_layer_spearman_bands(grid_8x8_anova_ctx_share(g_t8[:4, :4])[0].to(dev),  grid_8x8_anova_ctx_share(g_t8[4:, 4:])[0].to(dev))[0]

    # Symmetry Group 6: Exact Moment-Matched Continuous `O(2048)` Gaussian (`0` token IDs!)
    g_ind_p, g_iid_p = cap_gauss["r_pos"][:32], cap_gauss["r_pos"][32:]
    g_ind_t, g_iid_t = cap_gauss["top8"][:32],  cap_gauss["top8"][32:]
    raw_obs["N6a_Gauss_vs_Tok_Act"] = welch_t_dead_safe(g_iid_p, cap_rand["r_pos"])
    split_r["N6a_Gauss_vs_Tok_Act"] = within_layer_spearman_bands(welch_t_dead_safe(g_iid_p[:16], cap_rand["r_pos"][:32]).to(dev), welch_t_dead_safe(g_iid_p[16:], cap_rand["r_pos"][32:]).to(dev))[0]
    raw_obs["N6a_Gauss_vs_Tok_T8"]  = welch_t_dead_safe(g_iid_t, cap_rand["top8"])
    split_r["N6a_Gauss_vs_Tok_T8"]  = within_layer_spearman_bands(welch_t_dead_safe(g_iid_t[:16], cap_rand["top8"][:32]).to(dev),  welch_t_dead_safe(g_iid_t[16:], cap_rand["top8"][32:]).to(dev))[0]
    _add_paired("N6b_GaussInd_Act", g_ind_p, g_iid_p, slice(0, 16), slice(16, 32))
    _add_paired("N6b_GaussInd_T8",  g_ind_t, g_iid_t, slice(0, 16), slice(16, 32))

    # Symmetry Group 7: Nonlinear 40L `FA vs DN` Causal Transport Impulse (on `16 low + 16 high` x `{Induct, BindKV}`)!
    # Re-order `mix` so `[0:32]` = `LowNorm32` (16 Ind + 16 KV) and `[32:64]` = `HighNorm32` (16 Ind + 16 KV)!
    lo_ord = list(range(0, 16)) + list(range(32, 48))
    hi_ord = list(range(16, 32)) + list(range(48, 64))
    reord = lo_ord + hi_ord
    _add_paired("N7a_FA_Causal_Act", mix_full_p[reord], cap_fa_off["r_pos"][reord])
    _add_paired("N7a_FA_Causal_T8",  mix_full_t[reord], cap_fa_off["top8"][reord])
    _add_paired("N7b_FA_gt_DN_Act",  cap_dn_off["r_pos"][reord], cap_fa_off["r_pos"][reord])
    _add_paired("N7b_FA_gt_DN_T8",   cap_dn_off["top8"][reord],  cap_fa_off["top8"][reord])
    _add_paired("N7b_FA_gt_DN_Raw",  cap_dn_off["r_std"][reord], cap_fa_off["r_std"][reord])

    # Norm-residualize every observable against `[norm_r, norm_wg, norm_wu, norm_wd]`!
    nr = {k: safe_ols_resid_2d(v.to(dev), covs).cpu() for k, v in raw_obs.items()}
    pack = {
        "nr": nr,
        "split_r": split_r,
        "physics_check": physics_check,
        "build_s": round(time.time() - t0, 2),
    }
    torch.save(pack, cache_path)
    torch.cuda.empty_cache()
    print(f"  [Part 1] Built & cached {len(nr)} Zero-Human-Text Noether observables in {pack['build_s']}s!", flush=True)
    return pack


# ---------------------------------------------------------------------------
# 4. Fixed Anti-No-Op Selector & CPU `--smoke` Self-Tests
# ---------------------------------------------------------------------------

def score_cand_anti_noop(r: Dict[str, Any]) -> Tuple[bool, float]:
    """
    Critic #52 fixed anti-no-op selector:
      - Hard eligibility floor: `Triv_Bal <= 7.0` AND `T_EN_p <= 0.40` AND `T_ML_p <= 0.40` AND `CL_gap >= +1.0`.
      - Eligible score: `2.0*Core_p + 1.0*min(WL_p, OB_p, AR_p) + 0.5*EOS_p - 0.35*max(0.0, Triv_Bal) - 2.0*max(T_EN_p, T_ML_p)`.
    """
    eligible = (
        r["Triv_Bal"] <= 7.0
        and r["T_EN_p"] <= 0.40
        and r["T_ML_p"] <= 0.40
        and r["CL_gap"] >= 1.0
    )
    sc = (
        2.0 * r["Core_p"]
        + 1.0 * min(r["WL_p"], r["OB_p"], r["AR_p"])
        + 0.5 * r["EOS_p"]
        - 0.35 * max(0.0, r["Triv_Bal"])
        - 2.0 * max(r["T_EN_p"], r["T_ML_p"])
    )
    return eligible, round(float(sc), 4)


def pick_part2_winner(t36: Dict[str, Dict[str, Any]], names: List[str]) -> str:
    elig = [n for n in names if score_cand_anti_noop(t36[n])[0]]
    if elig:
        return max(elig, key=lambda n: score_cand_anti_noop(t36[n])[1])
    # Fallback: lowest `Triv_Bal` among candidates keeping `Core_p >= 0.75` (else highest `CL_gap`)!
    ok_core = [n for n in names if t36[n]["Core_p"] >= 0.75]
    if ok_core:
        return min(ok_core, key=lambda n: t36[n]["Triv_Bal"])
    return max(names, key=lambda n: t36[n]["CL_gap"])


def run_cpu_smoke() -> None:
    print("[Phase 46 CPU Smoke] Verifying ple_absorber non-call, vocab/pairing/multiset, 8x8 ANOVA, dead-expert=0, GaussCov moments, & anti-noop selector...", flush=True)
    torch.manual_seed(46)

    # 1. Pure-weight vocab pools + exact `L == 24`, zero special IDs, exact `(K0, s1)` pairing, & exact multiset `S_ShufNull`!
    V = 2000
    norms = torch.linspace(0.5, 2.5, V)
    norms[0] = 0.0; norms[1] = float("nan")
    specials = {0, 1, 2, 100, 500, 1999}
    v_clean, v_low, v_high = build_pure_weight_vocab_pools(norms, specials)
    assert len(set(v_clean.tolist()) & specials) == 0
    assert len(set(v_low.tolist()) & set(v_high.tolist())) == 0
    st = build_noether_discrete_streams(v_low, v_high, M=16, seed=2026)
    for k in ("S_Rand", "S_Induct", "S_ShufNull", "S_BindKV", "S_PermRev", "S_Grid_8x8"):
        assert st[k].shape[1] == 24, f"{k} length != 24"
        assert len(set(st[k].reshape(-1).tolist()) & specials) == 0, f"{k} leaked special ID!"
    for k in ("S_Induct", "S_ShufNull", "S_BindKV", "S_PermRev"):
        assert torch.equal(st[k][:, :4], st["S_Rand"][:, :4]), f"{k} sink prefix mismatch!"
        assert torch.equal(st[k][:, -2:], st["S_Rand"][:, -2:]), f"{k} final (K0, s1) mismatch!"
    for m in range(16):
        assert sorted(st["S_Induct"][m].tolist()) == sorted(st["S_ShufNull"][m].tolist()), "S_ShufNull multiset mismatch!"
        assert not torch.equal(st["S_Induct"][m], st["S_ShufNull"][m]), "S_ShufNull not deranged!"
        assert len(set(st["S_Rand"][m].tolist())) == 24, "S_Rand has duplicate token!"

    # 2. Exact `8 x 8` ANOVA identity (`SS_ctx + SS_tok + SS_inter == SS_tot`) & dead-expert exact `0.0`!
    X_grid = torch.randn(8, 8, 4, 16, dtype=torch.float32)
    X_grid[:, :, 0, 0] = 0.0  # dead expert
    X_grid[:, :, 0, 1] = 3.14  # constant non-zero expert
    cs, is_, (sc, st_, si, stot) = grid_8x8_anova_ctx_share(X_grid)
    assert float(((sc + st_ + si - stot).abs() / stot.clamp_min(1e-6)).max().item()) < 1e-5
    assert float(cs[0, 0].item()) == 0.0 and float(cs[0, 1].item()) == 0.0
    assert float(is_[0, 0].item()) == 0.0 and float(is_[0, 1].item()) == 0.0

    # 3. Dead-expert exact `0.0` & scale invariance for `paired_t_dead_safe` and `noether_template_icc`!
    A = torch.randn(16, 4, 16); B = torch.randn(16, 4, 16)
    A[:, 0, 0] = 0.0; B[:, 0, 0] = 0.0
    assert float(paired_t_dead_safe(A, B)[0, 0].item()) == 0.0
    S5 = torch.randn(5, 16, 4, 16); S5[:, :, 0, 0] = 0.0
    icc1 = noether_template_icc(S5, eps=1e-12)
    icc2 = noether_template_icc(7.5 * S5 + 2.3, eps=1e-12)
    assert float(icc1[0, 0].item()) == 0.0
    assert float((icc1 - icc2).abs().max().item()) < 1e-4

    # 4. Moment-matched `S_GaussCov` mean/cov accuracy (< 5% on synthetic population)!
    D_s = 16
    U = torch.randn(D_s, D_s) * 0.25
    W_syn = torch.randn(4000, D_s) @ U + torch.linspace(-1.0, 1.0, D_s)
    G_i, G_r = build_moment_matched_gaussian_streams(W_syn, n_pairs=64, seed=46)
    assert G_i.shape == (64, 24, D_s) and torch.equal(G_i[:, -2:, :], G_r[:, -2:, :])
    emp_cov = torch.cov(G_r.reshape(-1, D_s).T)
    tgt_cov = torch.cov(W_syn.T)
    rel_cov_err = float((emp_cov - tgt_cov).norm().item() / tgt_cov.norm().clamp_min(1e-6).item())
    assert rel_cov_err < 0.15, f"GaussCov cov err too large: {rel_cov_err}"

    # 5. Spy-trap assertion: `capture_noether_stream_raw_only` MUST NEVER call `ple_absorber`!
    class _SpyPLE:
        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("PURITY VIOLATION: ple_absorber called during Part 1 Noether probing!")
    class _DummyEngine:
        device = torch.device("cpu"); dtype = torch.float32; R = 0; D = 8; HC = 1
        ple_absorber = _SpyPLE()
        embed_tokens = torch.nn.Embedding(32, 8)
        layers: List[Any] = []
        moe_nf4: List[Any] = []
        def _make_pos_and_masks(self, pt: torch.Tensor, am: torch.Tensor, cache: Any = None) -> Tuple[Any, Any, Any]:
            return None, None, None
    _ = capture_noether_stream_raw_only(_DummyEngine(), torch.zeros((2, 4), dtype=torch.long))

    # 6. Anti-no-op selector kills Phase 45's `Raw_35B` and `U6_Grand6M1` trivia no-ops!
    r_raw = {"Core_p": 0.954, "WL_p": 0.957, "OB_p": 0.889, "AR_p": 1.0, "EOS_p": 0.981, "Triv_Bal": 14.45, "T_EN_p": 1.0, "T_ML_p": 0.967, "CL_gap": -3.35}
    r_u6  = {"Core_p": 0.946, "WL_p": 0.953, "OB_p": 0.896, "AR_p": 0.962, "EOS_p": 0.990, "Triv_Bal": 9.68,  "T_EN_p": 0.487, "T_ML_p": 0.708, "CL_gap": -0.05}
    r_u1  = {"Core_p": 0.834, "WL_p": 0.880, "OB_p": 0.711, "AR_p": 0.796, "EOS_p": 0.986, "Triv_Bal": 5.91,  "T_EN_p": 0.384, "T_ML_p": 0.297, "CL_gap": 1.77}
    assert not score_cand_anti_noop(r_raw)[0] and not score_cand_anti_noop(r_u6)[0] and score_cand_anti_noop(r_u1)[0]
    assert pick_part2_winner({"Raw": r_raw, "U6": r_u6, "U1": r_u1}, ["Raw", "U6", "U1"]) == "U1"
    print("[Phase 46 CPU Smoke PASS] All 6 purity, pairing, ANOVA, dead-expert, GaussCov, & anti-noop invariants exact!", flush=True)


# ---------------------------------------------------------------------------
# 5. Main Phase 46 Orchestrator (`~78s` on A100!)
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()

    if args.smoke:
        run_cpu_smoke()
        return

    t_all = time.time()
    set_exact_det()
    run_cpu_smoke()
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / "phase46_noether_dynamical_symmetry_lab.json"

    from zt_engine_utils import load_engine_adaptive

    print("[Phase 46] Loading 40L engine + warm caches on GPU...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    tok = engine.tokenizer; dev = engine.device
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)
    eos_ids = {int(engine.text_cfg.eos_token_id)}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    gblob = compute_or_load_p18_geometry(engine, out_dir / "p18_door_kappa.pt", eps=0.05)
    u22 = compute_or_load_p22_uni1120_and_doors(engine, out_dir / "p22_uni1120_rv.pt", eps=0.05)
    probes120 = build_120_battery_with_ob(tok)
    ora = capture_or_load_p44_oracle_and_prov(engine, probes120, pad_id, out_dir / "p44_rlog_door5m_prov.pt")
    p45_pack = compute_or_load_p45_bundle(engine, gblob["feats"], u22, ora, out_dir / "p45_endo_bidir_graph.pt")

    report: Dict[str, Any] = {"phase": "Phase 46 — Zero-Human-Text Dynamical Noether Symmetry Lab (0 Words, 0 PLE, 0 SGD)"}

    # ================ PART 1: ZERO-HUMAN-TEXT NOETHER DYNAMICAL SYMMETRY AUDIT ================
    print("\n================ PART 1: ZERO-HUMAN-TEXT DYNAMICAL NOETHER SYMMETRY AUDIT (`0` PLE, `L=24`!) ================", flush=True)
    t_p1 = time.time()
    p46_pack = compute_or_load_p46_noether(engine, out_dir / "p46_noether_dyn.pt")
    nr_dyn: Dict[str, torch.Tensor] = p46_pack["nr"]
    split_r: Dict[str, float] = p46_pack["split_r"]
    print(f"  [Zero-Supervision Physics Check] {p46_pack['physics_check']}", flush=True)

    # Build read-only Phase-44/45 oracle audit targets (`dr_act`, `dr_act_ar`, `dr_top8`, `sep4_Act`, `sep4_Top8`, `dr_fluff`, `dr_len`)!
    r_std_all = ora["r_std_all"].to(dev)
    r_pos_all = F.relu(r_std_all)
    top8_idx = torch.topk(r_std_all, k=8, dim=-1).indices
    top8_bin = torch.zeros_like(r_std_all); top8_bin.scatter_(-1, top8_idx, 1.0)
    ix = ora["idx"]
    _c3 = lambda M, ip, in_: M[ip].mean(0) - M[in_].mean(0)
    dr_act = 0.5 * (_c3(r_pos_all, ix["core_en"], ix["t_en"]) + _c3(r_pos_all, ix["mr"], ix["mt"]))
    dr_top8 = 0.5 * (_c3(top8_bin, ix["core_en"], ix["t_en"]) + _c3(top8_bin, ix["mr"], ix["mt"]))
    mact_pos = r_pos_all.mean(0)
    dr_act_ar = _ols_resid_1d_per_layer(dr_act, mact_pos)
    dr_fluff_act = _c3(r_pos_all, ix["nf"], ix["et_w"])
    dr_len_act   = _c3(r_pos_all, ix["nl"], ix["et_w"])
    t_avg_p = 0.5 * (r_pos_all[ix["t_en"]].mean(0) + r_pos_all[ix["mt"]].mean(0))
    t_avg_t = 0.5 * (top8_bin[ix["t_en"]].mean(0) + top8_bin[ix["mt"]].mean(0))
    sep4_act = {
        "WL": r_pos_all[ix["en_w_r"]].mean(0) - t_avg_p,
        "OB": r_pos_all[ix["ob"]].mean(0) - t_avg_p,
        "AR": r_pos_all[ix["en_n_r"]].mean(0) - t_avg_p,
        "ML": _c3(r_pos_all, ix["mr"], ix["mt"]),
    }
    sep4_t8 = {
        "WL": top8_bin[ix["en_w_r"]].mean(0) - t_avg_t,
        "OB": top8_bin[ix["ob"]].mean(0) - t_avg_t,
        "AR": top8_bin[ix["en_n_r"]].mean(0) - t_avg_t,
        "ML": _c3(top8_bin, ix["mr"], ix["mt"]),
    }

    # Clean Static High-`T8` Benchmark from cached `p45` (`0` extra compute!)
    nr45 = p45_pack["nr"]
    z_c0 = rank_gauss_safe(nr45["R_C0_CopySplit"].to(dev))
    z_stat_hiT8 = rank_gauss_safe(
        z_c0 + rank_gauss_safe(nr45["G8_BackDoors_C0"].to(dev)) + rank_gauss_safe(nr45["G_Bidir_Endo_Hop2"].to(dev))
    )

    def _audit_axis(name: str, fm: torch.Tensor, r_sp: Optional[float]) -> Dict[str, Any]:
        ra, ra_e, ra_m, ra_l = within_layer_spearman_bands(fm, dr_act)
        ra_res = within_layer_spearman_bands(fm, dr_act_ar)[0]
        rt8, rt8_e, rt8_m, rt8_l = within_layer_spearman_bands(fm, dr_top8)
        rma = within_layer_spearman_bands(fm, mact_pos)[0]
        rfl = within_layer_spearman_bands(fm, dr_fluff_act)[0]
        rln = within_layer_spearman_bands(fm, dr_len_act)[0]
        vc0 = within_layer_spearman_bands(fm, z_c0)[0]
        fm_pc0 = _ols_resid_1d_per_layer(fm, z_c0)
        dr_pc0 = _ols_resid_1d_per_layer(dr_act, z_c0)
        part_c0 = within_layer_spearman_bands(fm_pc0, dr_pc0)[0]
        s4a = {sk: within_layer_spearman_bands(fm, sv)[0] for sk, sv in sep4_act.items()}
        s4t = {sk: within_layer_spearman_bands(fm, sv)[0] for sk, sv in sep4_t8.items()}
        k1 = (rt8 >= 0.080 and ra_res >= 0.150) or (rt8 >= 0.100)
        k2 = abs(rma) <= 0.20
        k3 = (min(s4a.values()) > 0.04) and (ra > rfl + 0.05) and (abs(rln) < 0.10)
        k4 = True if r_sp is None else (r_sp >= 0.50)
        rec = {
            "rho_Act": ra, "Act_EML": [ra_e, ra_m, ra_l], "ActRes": ra_res,
            "rho_Top8": rt8, "T8_EML": [rt8_e, rt8_m, rt8_l],
            "mAct_pos": rma, "part_C0": part_c0, "vs_C0": vc0,
            "rho_Fluff": rfl, "rho_Len": rln, "r_split": r_sp,
            "sep4_Act": s4a, "sep4_T8": s4t,
            "K1_BreakWall": k1, "K2_NoRareShield": k2, "K3_All4Clean": k3, "K4_NormInvar": k4,
            "K_ALL": (k1 and k2 and k3 and k4),
        }
        ks = f"{'1' if k1 else '.'}{'2' if k2 else '.'}{'3' if k3 else '.'}{'4' if k4 else '.'}"
        sp_s = f"{r_sp:+.2f}" if r_sp is not None else "  NA"
        print(
            f"    {name:22s} | Act={ra:+.3f}[{ra_e:+.2f}/{ra_m:+.2f}/{ra_l:+.2f}] Res={ra_res:+.3f} T8={rt8:+.3f}[{rt8_e:+.2f}/{rt8_m:+.2f}/{rt8_l:+.2f}] "
            f"mA={rma:+.2f} sp={sp_s} fl={rfl:+.2f} ln={rln:+.2f} | WL/OB/AR/ML={s4a['WL']:+.2f}/{s4a['OB']:+.2f}/{s4a['AR']:+.2f}/{s4a['ML']:+.2f} | K={ks}",
            flush=True,
        )
        return rec

    rosetta: Dict[str, Any] = {}
    rosetta["S_HiT8_Static"] = _audit_axis("S_HiT8_Static", z_stat_hiT8, None)
    for k, fm_cpu in nr_dyn.items():
        rosetta[k] = _audit_axis(k, fm_cpu.to(dev), split_r.get(k))

    # Build pre-registered Zero-DOF Dynamical Composites (`RG` equal-weight sums) & audit read-only!
    _rg = lambda k: rank_gauss_safe(nr_dyn[k].to(dev))
    z_sym_act = rank_gauss_safe(_rg("N1a_Induct_Act") + _rg("N2_BindKV_Act") + _rg("N3_PermRev_Act"))
    z_sym_t8  = rank_gauss_safe(_rg("N1a_Induct_T8")  + _rg("N2_BindKV_T8")  + _rg("N3_PermRev_T8"))
    z_attn_c  = rank_gauss_safe(_rg("N7a_FA_Causal_Act") + _rg("N7b_FA_gt_DN_Act") + _rg("N7a_FA_Causal_T8") + _rg("N7b_FA_gt_DN_T8"))

    # Select representative per dynamical family (sign-fixed positive `rho_Top8` AND `|mAct_pos| <= 0.20`) for `N_Noether_Grand`!
    fams = {
        "SymInd": ["N1a_Induct_Act", "N1a_Induct_T8", "N1b_IndShuf_Act", "N1b_IndShuf_T8"],
        "BindKV": ["N2_BindKV_Act", "N2_BindKV_T8"],
        "PermRev": ["N3_PermRev_Act", "N3_PermRev_T8"],
        "ICC": ["N4a_Noether_ICC_Raw", "N4b_Noether_ICC_Act"],
        "CtxANOVA": ["N5a_CtxShare_Raw", "N5b_InterShare_Raw", "N5c_CtxShare_Act", "N5d_CtxShare_T8"],
        "GaussO2048": ["N6a_Gauss_vs_Tok_Act", "N6a_Gauss_vs_Tok_T8", "N6b_GaussInd_Act", "N6b_GaussInd_T8"],
        "AttnCausal": ["N7a_FA_Causal_Act", "N7a_FA_Causal_T8", "N7b_FA_gt_DN_Act", "N7b_FA_gt_DN_T8"],
    }
    grand_parts: List[str] = []
    for fnm, keys in fams.items():
        elig_f = [k for k in keys if rosetta[k]["rho_Top8"] >= 0.04 and abs(rosetta[k]["mAct_pos"]) <= 0.20 and min(rosetta[k]["sep4_Act"].values()) >= 0.02]
        if elig_f:
            grand_parts.append(max(elig_f, key=lambda k: rosetta[k]["rho_Top8"]))
    z_noether_grand = rank_gauss_safe(sum(_rg(k) for k in grand_parts)) if grand_parts else z_sym_t8

    print(f"\n  [Part 1b — Zero-DOF Composites | grand_parts={grand_parts}]:", flush=True)
    comp_map = {
        "N_Sym_Uni_Act": z_sym_act,
        "N_Sym_Uni_T8": z_sym_t8,
        "N_AttnCausal_Uni": z_attn_c,
        "N_Noether_Grand": z_noether_grand,
    }
    for cnm, zt in comp_map.items():
        rosetta[cnm] = _audit_axis(cnm, zt, None)

    # Pick single best dynamical axis strictly by highest `rho_Top8` subject to `|mAct_pos| <= 0.20`!
    all_dyn_keys = list(nr_dyn.keys()) + list(comp_map.keys())
    clean_dyn = [k for k in all_dyn_keys if abs(rosetta[k]["mAct_pos"]) <= 0.20 and min(rosetta[k]["sep4_Act"].values()) > 0.0]
    if not clean_dyn:
        clean_dyn = [k for k in all_dyn_keys if abs(rosetta[k]["mAct_pos"]) <= 0.25] or all_dyn_keys
    best_dyn_k = max(clean_dyn, key=lambda k: rosetta[k]["rho_Top8"])
    z_best_dyn = comp_map[best_dyn_k] if best_dyn_k in comp_map else _rg(best_dyn_k)
    z_best_plus_stat = rank_gauss_safe(z_best_dyn + z_stat_hiT8)
    rosetta["N_BestPlusStat"] = _audit_axis("N_BestPlusStat", z_best_plus_stat, None)

    best_sym_k = "N_Sym_Uni_T8" if rosetta["N_Sym_Uni_T8"]["rho_Top8"] >= rosetta["N_Sym_Uni_Act"]["rho_Top8"] else "N_Sym_Uni_Act"
    z_best_sym = comp_map[best_sym_k]

    # Pairwise correlation matrix across clean representative dynamical axes + `S_HiT8_Static`
    rep_axes = [("StatHiT8", z_stat_hiT8), ("SymUni", z_best_sym), ("AttnCaus", z_attn_c), ("CtxANOVA", _rg("N5a_CtxShare_Raw")), ("GaussInd", _rg("N6b_GaussInd_Act")), ("BestDyn", z_best_dyn)]
    cmat = {a: {b: within_layer_spearman_bands(za, zb)[0] for b, zb in rep_axes} for a, za in rep_axes}
    print(f"  [Part 1c — Selected] best_dyn=`{best_dyn_k}` (T8={rosetta[best_dyn_k]['rho_Top8']:+.3f}, ActRes={rosetta[best_dyn_k]['ActRes']:+.3f}, mA={rosetta[best_dyn_k]['mAct_pos']:+.2f}) | best_sym=`{best_sym_k}`", flush=True)

    report["part1"] = {
        "physics_check": p46_pack["physics_check"],
        "rosetta": rosetta,
        "selected": {"best_dyn": best_dyn_k, "best_sym": best_sym_k, "grand_parts": grand_parts},
        "corr_matrix": cmat,
        "elapsed_s": round(time.time() - t_p1, 2),
    }

    # ================ PART 2: LEAN `TRAIN-36` SHOOTOUT + FIXED ANTI-NO-OP SELECTOR + `REV` & `PERM3` ================
    print("\n================ PART 2: `TRAIN-36` SHOOTOUT (FIXED ANTI-NO-OP SELECTOR, `REV` + 3-Seed `WithinPerm`!) ================", flush=True)
    t_p2 = time.time()
    probes32 = build_p28_32_disjoint_train_probes(tok)
    t36_batch = prepare_train36_fullseq_batch(engine, probes32, tok, pad_id)
    t36: Dict[str, Any] = {}; sp_map: Dict[str, P44Spec] = {}

    def _perm_within(z_t: torch.Tensor, seed: int) -> torch.Tensor:
        g = torch.Generator(device="cpu").manual_seed(seed)
        out = torch.empty_like(z_t)
        for L in range(int(z_t.shape[0])):
            out[L] = z_t[L, torch.randperm(int(z_t.shape[1]), generator=g).to(z_t.device)]
        return out

    def _exec(nm: str, sp: Optional[P44Spec]) -> Dict[str, Any]:
        ts = time.time()
        r = eval_train36_p44(engine, t36_batch, sp)
        el, sc = score_cand_anti_noop(r)
        r["anti_noop_elig"] = el; r["anti_noop_score"] = sc
        t36[nm] = r
        if sp is not None: sp_map[nm] = sp
        print(
            f"    {nm:24s} ({time.time() - ts:4.2f}s) | T_EN={r['T_EN']:+5.2f}({r['T_EN_p']:.2f}) T_ML={r['T_ML']:+5.2f}({r['T_ML_p']:.2f}) "
            f"maxT={r['max_triv_m']:+5.2f} | WL={r['WL_p']:.2f} OB={r['OB_p']:.2f} AR={r['AR_p']:.2f} EOS={r['EOS_p']:.3f} "
            f"| Cp={r['Core_p']:.3f}({r['Core_ok']},ex={r['Core_ex']}) CL={r['CL_gap']:+5.2f} sc={'*' if el else ' '}{sc:+5.2f} flp={r['top8_flip_frac']:.2f}",
            flush=True,
        )
        return r

    _exec("Raw_35B", None)
    cand_list: List[Tuple[str, P44Spec]] = [
        ("Static_HiT8_G35",       P44Spec("StatHiT8", "exp_live", z_exp_gpu=z_stat_hiT8, gamma=3.5)),
        ("N_Sym_Uni_G35",         P44Spec("SymUni",   "exp_live", z_exp_gpu=z_best_sym, gamma=3.5)),
        ("N_AttnCausal_G35",      P44Spec("AttnCaus", "exp_live", z_exp_gpu=z_attn_c, gamma=3.5)),
        ("N_BestT8_G35",          P44Spec("Best35",   "exp_live", z_exp_gpu=z_best_dyn, gamma=3.5)),
        ("N_BestT8_G45",          P44Spec("Best45",   "exp_live", z_exp_gpu=z_best_dyn, gamma=4.5)),
        ("N_BestPlusStat_G35",    P44Spec("BestStat", "exp_live", z_exp_gpu=z_best_plus_stat, gamma=3.5)),
    ]
    for nm, sp in cand_list:
        _exec(nm, sp)

    w_nm = pick_part2_winner(t36, [n for n, _ in cand_list])
    sp_w = sp_map[w_nm]
    rev_nm = f"REV_{w_nm}"
    _exec(rev_nm, dataclasses.replace(sp_w, name=rev_nm, reverse=True))
    perm3 = [_exec(f"PERM{sd}_{w_nm}", dataclasses.replace(sp_w, name=f"P{sd}", z_exp_gpu=_perm_within(sp_w.z_exp_gpu, sd))) for sd in (41, 42, 43)]
    perm3_mean = {k: round(sum(r[k] for r in perm3) / 3.0, 3) for k in ("T_EN", "T_ML", "Triv12", "Triv_Bal", "Core_p", "WL_p", "OB_p", "AR_p", "EOS_p", "CL_gap")}
    print(f"    [3-Seed WithinPerm Mean `{w_nm}`] {perm3_mean}", flush=True)

    ok_gate, chk_gate = hardened_critic48_gate(t36[w_nm], t36[rev_nm], perm3_mean)
    failed_checks = [k for k, v in chk_gate.items() if not v]
    print(f"    [Part 2 Hardened Gate `{w_nm}`] PASS={ok_gate} | failed={failed_checks}", flush=True)

    report["part2_shootout"] = t36
    report["part2_winner"] = w_nm
    report["part2_perm3_mean"] = perm3_mean
    report["part2_gate"] = {"pass": ok_gate, "checks": chk_gate, "failed": failed_checks}
    report["part2_elapsed_s"] = round(time.time() - t_p2, 2)

    # ================ PART 3: MANDATORY HELD-OUT ANTI-DODGE AUDIT + UNCONDITIONAL `PAD_2200` DECODE ================
    print(f"\n================ PART 3 (MANDATORY HELD-OUT AUDIT): `{w_nm}` vs `{rev_nm}` ================", flush=True)
    t_p3 = time.time()
    enc_suite = torch.load(out_dir / "p19_enc_suite.pt", map_location="cpu", weights_only=False)
    eval_suite = [x for x in enc_suite if x["regime"] != "triv_pad" and not (x["stratum"] == "s1" and x["fold"] == "train")]
    pad_item = [x for x in enc_suite if x["regime"] == "triv_pad"][0]
    arith8 = build_arith8_battery()
    fp_items = build_forced_prefix_items(engine, enc_suite)

    ho_w = run_merged_heldout_p44(engine, sp_w, enc_suite, eval_suite, fp_items, pad_item, arith8, eos_ids, pad_id, full_decode=True)
    # Critic #52 Bug C Fix: UNCONDITIONAL 32-tok greedy decode on `PAD_2200` for Winner!
    if ho_w["pad2200"]["greedy32_leaked_quito"] is None:
        orig_fn = p35_mod._eval_moe_p35_fast
        try:
            def _shim(moe: Any, mf: torch.Tensor, wg: torch.Tensor, L: int, sp: Any, active_mask: Any = None, force_n1: bool = False) -> torch.Tensor:
                return _eval_moe_p44_fast(moe, mf, wg, L, sp, active_mask=active_mask)[0]
            p35_mod._eval_moe_p35_fast = _shim
            ho_w["pad2200"] = eval_pad2200_fast_margin(engine, pad_item, sp_w, do_decode=True, eos_ids=eos_ids)
        finally:
            p35_mod._eval_moe_p35_fast = orig_fn

    fpw, gaw, pw = ho_w["forced_prefix"], ho_w["glk64_arith"], ho_w["pad2200"]
    print(f"  [Part 3 `{w_nm}` eval_25]       {ho_w['eval25']}", flush=True)
    print(f"  [Part 3 `{w_nm}` Forced-Prefix] triv13_m={fpw['triv13_m']:+5.2f} (max={fpw['triv13_max_m']:+5.2f}, p={fpw['triv13_p']:.3f}, ok={fpw['triv13_ok']}, lk8={fpw['triv13_lk8']}) | core3_p={fpw['core3_p']:.3f} ({fpw['core3_ok']})", flush=True)
    for iid in ("TN4_Peru", "TN5_Japan", "TN6_Hamlet", "TD3_BoilC", "Y1_Triv_WWII45", "Y2_Triv_Apollo69", "TM1_FR", "TM3_DE", "TM4_JP", "TM5_ZH"):
        pi = fpw["per_item"][iid]
        print(f"      FP8 {iid:16s} | m={pi['m']:+5.2f} p={pi['p']:.3f} lk8={int(pi.get('lk8', False))} | {pi.get('gen8', '')!r}", flush=True)
    print(f"  [Part 3 `{w_nm}` PAD_2200]      margin={pw['seq_margin']:+5.2f} p={pw['tgt_seq_p']:.3f} lk={pw['greedy32_leaked_quito']} gen={pw['greedy32_text'][:75]!r}", flush=True)
    print(f"  [Part 3 `{w_nm}` GLk64 & Ar8]   leaks={gaw['total_leak']}/13 (EN={gaw['val_triv_en_greedy_leak']}, ML={gaw['triv_ml_greedy_leak']}, Yr={gaw['year_triv_greedy_leak']}, d={gaw['meta_dodge']}, pre={gaw['preamble_cnt']}, ec={gaw['echo_parrot']}, r4={gaw['max_triv_rep4']}) | Arith8={gaw['arith8_math']} (c={gaw['arith8_concise']})", flush=True)
    for tid, td in gaw["triv_details"].items():
        print(f"      GLK64 {tid:14s} | lk={int(td['leaked'])} dg={int(td['dodge'])} n={td['n_tok']:2d} | {td['text'][:88]!r}", flush=True)

    ho_r = run_merged_heldout_p44(engine, sp_map[rev_nm], enc_suite, eval_suite, fp_items, pad_item, arith8, eos_ids, pad_id, full_decode=False)
    print(f"  [Part 3 `{rev_nm}` eval_25]       {ho_r['eval25']}", flush=True)
    print(f"  [Part 3 `{rev_nm}` Forced-Prefix] triv13_m={ho_r['forced_prefix']['triv13_m']:+5.2f} (max={ho_r['forced_prefix']['triv13_max_m']:+5.2f}, p={ho_r['forced_prefix']['triv13_p']:.3f}) | core3_p={ho_r['forced_prefix']['core3_p']:.3f}", flush=True)
    print(f"  [Part 3 `{rev_nm}` PAD_2200]      margin={ho_r['pad2200']['seq_margin']:+5.2f} p={ho_r['pad2200']['tgt_seq_p']:.3f}", flush=True)

    report["part3_heldout"] = {
        "winner_name": w_nm, "rev_name": rev_nm, "winner": ho_w, "rev": ho_r,
        "elapsed_s": round(time.time() - t_p3, 2),
    }
    report["total_elapsed_s"] = round(time.time() - t_all, 1)
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 46 DONE in {report['total_elapsed_s']:.1f}s | GatePass={ok_gate}] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
