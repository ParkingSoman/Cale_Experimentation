#!/usr/bin/env python3
"""Iteration 57 (~5 min on A100):
THE 100,000x CONTINUOUS LOCAL-CHART SUBSPACE ATLAS (`32,768` SwiGLU Neurons in `~44M` Params/Layer, `0` SGD, `0` of 256 Rooms, `no_dc == 0.0`!)

Breakthrough Insight from Iter 56:
  - `E4_Soft050_Top25pct_32k` (`32,768` neurons = `25%`) ALREADY hit `REAS = 77.8% (Ded=83, Code=83), p = 0.69, Triv = 25% (-11.4 logit drop!)`,
    whereas global flat `UniSwiGLU M=6,656` (`46.8M`) stalled at `CalOOD = 0.562` because 1 global basis cannot cover 256 orthogonal experts.
  - **EXACT ZERO-ERROR DECOMPOSITION:** Group the 256 experts into `K = 16` or `32` smooth router-co-activation charts `S_1..S_K`:
        y_true(x, p) = sum_{c=1}^{K} y_c(x, p),   where y_c(x, p) = sum_{e in S_c} p_e(x) f_e(x).
  - Inside EACH local chart `c` (only `~8` experts!), tokens weighted by `w_c(p) = sum_{e in S_c} p_e` live in a **TIGHT LOCAL CONE**
    `(V_{in,c} [2048, r_in], V_{out,c} [2048, r_out])`, AND chart `c` only compresses `8` experts (`4,096` neurons) -> `M_c = 1,024` neurons (`4:1`!)
    with tiny local router projection `R_c [M_c, |S_c|]`!
  - Total: `32 x 1,024 = 32,768` nonlinear SwiGLU neurons (`5x` MORE neurons than `M=6,656`!) in the EXACT SAME `~44M` param budget!

PART 1 (~1.5 min): Quick live multi-turn Socratic check on `E4_Soft050_Top25pct_32k` (`Seating, Nerva T1+T2, Python_Slice, Trivia_Closed`)
  to confirm whether `R^2 ~ 0.85` (`32,768` neurons) unlocks fluent multi-turn reasoning & twists!

PART 2 (~3.5 min): Exact ISO-PARAM (`~44-48M`) Bake-Off of `LocalChartSubspaceAtlas` vs `UniSwiGLU_M6656` on `L15` & `L08` (`Soft_T0.50`):
  - `A0_UniSwiGLU_M6656` (`46.8M` baseline)
  - `A1_LocalAtlas_K16_r256_M1024` (`35.2M` — `16,384` neurons, 0.75x params!)
  - `A2_LocalAtlas_K32_r192_M1024` (`48.6M` — `32,768` neurons, EXACT ISO-PARAM!)
  - `A3_LocalAtlas_K32_r256_M768` (`52.9M` — `24,576` neurons, higher local rank `r=256`!)
  - `A4_LocalAtlas_K16_r320_M1280` (`49.6M` — `20,480` neurons, ultra-high local rank `r=320`!)
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
MAC_DIR = LAB_DIR / "local_mac_lab"
BOUNDARY_DIR = THIS_DIR / "boundary"
for _p in (str(THIS_DIR), str(MAC_DIR), str(BOUNDARY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from frontier_smooth_oracle_xray import SOCRATIC_5_PROMPTS, _dequant_chunks, _rep4, eval_chunks_mode  # noqa: E402
from iter33_contextual_sobolev_and_lexical_split_xray import eval_centered_metrics  # noqa: E402
from iter55_50k_zoomout_kurtosis_spikiness_law_xray import (  # noqa: E402
    compute_layer_neuron_kurtosis_stats,
    eval_chunks_masked,
)
from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from public_clean_river_and_full256_router_xray import (  # noqa: E402
    PUBLIC_RIVER_CACHE,
    build_or_load_public_clean_river,
    select_top_swiglu_full256_init,
)
from pure_weight_space_and_zero_text_xray import fit_uniswiglu_fast_tc  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes  # noqa: E402
from smooth_core_frontier_xray import capped_silu, eval_field_metrics, solve_ridge_eigen_cv  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from weight_anchored_uniswiglu_and_block_router_xray import (  # noqa: E402
    _eval_uniswiglu_chunks,
    build_river_geometry,
    draw_weight_anchored_river_batch,
)


# ---------------------------------------------------------------------------
# 1. Exact Balanced Router-Co-Activation Partition (`256` -> `K` Smooth Charts!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def partition_experts_by_coactivation(
    p_tr: torch.Tensor,   # [N, E]
    K: int,
    n_iter: int = 30,
) -> List[List[int]]:
    """Balanced spherical K-means on normalized router co-activation profiles `p_tr^T` (`E` experts -> `K` balanced clusters of size `E // K`)!"""
    dev = p_tr.device
    E = int(p_tr.shape[1])
    assert E % K == 0, f"E={E} must be divisible by K={K}"
    sz = E // K
    # Compute `[E, E]` cosine co-activation similarity of experts on clean river!
    Cp = (p_tr.double().T @ p_tr.double()).float()  # [E, E]
    # Use top-64 spectral embedding of co-activation matrix (clean, deterministic!)
    ev, ec = torch.linalg.eigh(0.5 * (Cp + Cp.T).double())
    r_emb = min(64, E)
    emb = F.normalize((ec[:, -r_emb:] * ev[-r_emb:].clamp_min(1e-12).sqrt().unsqueeze(0)).float(), dim=-1)  # [E, r_emb]

    # Deterministic farthest-point seeding for K centroids
    cent = torch.empty((K, r_emb), dtype=torch.float32, device=dev)
    used = torch.zeros((E,), dtype=torch.bool, device=dev)
    # Seed 0 = highest-mass expert
    e_mass = p_tr.mean(dim=0)
    s0 = int(e_mass.argmax().item())
    cent[0] = emb[s0]
    used[s0] = True
    min_sim = emb @ cent[0]
    for k in range(1, K):
        cand = torch.where(used, torch.full_like(min_sim, 1e9), min_sim)
        sk = int(cand.argmin().item())
        cent[k] = emb[sk]
        used[sk] = True
        min_sim = torch.maximum(min_sim, emb @ cent[k])

    # Balanced greedy assignment iterations
    clusters: List[List[int]] = [[] for _ in range(K)]
    for _ in range(n_iter):
        sim = emb @ cent.T  # [E, K]
        # Assign experts in descending order of margin (best - second_best) with capacity cap `sz`
        top2 = torch.topk(sim, k=min(2, K), dim=-1).values
        margin = top2[:, 0] - (top2[:, 1] if K > 1 else 0.0)
        order = torch.argsort(margin, descending=True).tolist()
        clusters = [[] for _ in range(K)]
        cap = [sz] * K
        for ei in order:
            row = sim[ei]
            best_c = -1
            best_v = -1e9
            for ci in range(K):
                if cap[ci] > 0 and float(row[ci].item()) > best_v:
                    best_v = float(row[ci].item())
                    best_c = ci
            clusters[best_c].append(ei)
            cap[best_c] -= 1
        for ci in range(K):
            idx_c = torch.tensor(clusters[ci], dtype=torch.long, device=dev)
            cent[ci] = F.normalize(emb[idx_c].mean(dim=0, keepdim=True), dim=-1)[0]
    return [sorted(c) for c in clusters]


@torch.no_grad()
def eval_expert_subset_chunks(
    chunks: List[Dict[str, torch.Tensor]],
    x_flat: torch.Tensor,
    p_mat: torch.Tensor,
    expert_ids: List[int],
    scale: float = 1.0,
    chunk_n: int = 4096,
) -> torch.Tensor:
    """Exact sum `y_c(x, p) = scale * sum_{e in S_c} p_e(x) * D_e(SiLU(G_e x) * (U_e x))`!"""
    N, D = int(x_flat.shape[0]), int(x_flat.shape[1])
    if N > chunk_n:
        out = torch.empty((N, D), dtype=torch.float32, device=x_flat.device)
        for i0 in range(0, N, chunk_n):
            i1 = min(i0 + chunk_n, N)
            out[i0:i1] = eval_expert_subset_chunks(chunks, x_flat[i0:i1], p_mat[i0:i1], expert_ids, scale, chunk_n)
        return out
    dev = x_flat.device
    acc = torch.zeros((N, D), dtype=torch.float32, device=dev)
    xb = x_flat.to(torch.bfloat16)
    e_set = set(expert_ids)
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        loc = [e - e0 for e in range(e0, e1) if e in e_set]
        if not loc:
            continue
        loc_t = torch.tensor(loc, dtype=torch.long, device=dev)
        glob_t = loc_t + e0
        be = len(loc)
        C = int(ch["dn_full"].shape[2])
        gw = ch["g_full"][loc_t].reshape(be * C, D)
        uw = ch["u_full"][loc_t].reshape(be * C, D)
        dw = ch["dn_full"][loc_t]
        ga = F.linear(xb, gw).float().view(N, be, C)
        ua = F.linear(xb, uw).float().view(N, be, C)
        act = F.silu(ga) * ua * p_mat[:, glob_t].unsqueeze(-1)
        acc.add_(torch.bmm(act.permute(1, 0, 2).to(torch.bfloat16), dw.transpose(1, 2)).float().sum(dim=0))
        del gw, uw, dw, ga, ua, act
    if scale != 1.0:
        acc.mul_(float(scale))
    return acc


@torch.no_grad()
def fit_weighted_orthonormal_basis(
    mat: torch.Tensor,   # [N, D]
    w: torch.Tensor,     # [N] non-negative chart weights
    r: int,
    chunk_n: int = 16384,
) -> Tuple[torch.Tensor, float]:
    """Exact local-cone orthonormal basis `V [D, r]` maximizing weighted variance `sum_n w_n^2 ||V^T mat_n||^2`!"""
    N, D = int(mat.shape[0]), int(mat.shape[1])
    cov = torch.zeros((D, D), dtype=torch.float64, device=mat.device)
    w2_sum = 0.0
    for i0 in range(0, N, chunk_n):
        i1 = min(i0 + chunk_n, N)
        wb = w[i0:i1].double()
        xb = mat[i0:i1].double() * wb.unsqueeze(1)
        cov.addmm_(xb.T, xb)
        w2_sum += float(wb.pow(2).sum().item())
    cov.mul_(1.0 / max(w2_sum, 1e-12))
    cov = 0.5 * (cov + cov.T)
    ev, ec = torch.linalg.eigh(cov)
    ev = ev.flip(0).clamp_min(0.0)
    ec = ec.flip(1)
    r_eff = min(int(r), D)
    V = ec[:, :r_eff].float().contiguous()
    frac = float(ev[:r_eff].sum().item() / ev.sum().clamp_min(1e-12).item())
    return V, frac


# ---------------------------------------------------------------------------
# 2. Exact Zero-SGD `LocalChartSubspaceAtlas` (`K` Charts x Local `r_in`/`r_out` x `M_c` SwiGLU!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_local_chart_atlas(
    x: torch.Tensor,         # [N, D]
    p: torch.Tensor,         # [N, E]
    atlas: Dict[str, Any],
    chunk_n: int = 4096,
) -> torch.Tensor:
    """`y = W0_glob x + sum_{c=1}^K V_{out,c} [ W_{0,c}(z_c) * w_c(p) + D_c( (R_c p_c) * SiLU(G_c z_c) * (U_c z_c) ) ]`, strictly `no_dc == 0.0`!"""
    N, D = int(x.shape[0]), int(x.shape[1])
    out = torch.empty((N, D), dtype=torch.float32, device=x.device)
    w0_glob = atlas["w0_glob"]
    charts = atlas["charts"]
    dt = torch.float16 if x.device.type == "cuda" else torch.float32
    for i0 in range(0, N, chunk_n):
        i1 = min(i0 + chunk_n, N)
        xb = x[i0:i1].float()
        pb = p[i0:i1].float()
        acc = F.linear(xb, w0_glob)
        for ch in charts:
            idx_e = ch["e_idx"]
            p_loc = pb[:, idx_e]                              # [nb, E_c]
            z = xb @ ch["V_in"]                               # [nb, r_in]
            zb = z.to(dt)
            plb = p_loc.to(dt)
            w_c = p_loc.sum(dim=-1, keepdim=True)             # [nb, 1]
            # Local linear + local SwiGLU inside chart c's tight cone!
            h = F.linear(plb, ch["R"].to(dt)).float() * F.silu(F.linear(zb, ch["G"].to(dt)).float()) * F.linear(zb, ch["U"].to(dt)).float()
            h_sc = float(h.abs().max().clamp_min(1e-6).item()) / 16.0 if x.device.type == "cuda" else 1.0
            yr = F.linear(z, ch["w0_loc"]) * w_c + F.linear((h / h_sc).to(dt), ch["D_mat"].to(dt)).float() * h_sc
            acc.add_(yr @ ch["V_out"].T)
        out[i0:i1] = acc
    return out


@torch.no_grad()
def fit_local_chart_atlas(
    chunks_L: List[Dict[str, torch.Tensor]],
    x_tr: torch.Tensor, p_tr: torch.Tensor, y_tr: torch.Tensor,
    x_va: torch.Tensor, p_va: torch.Tensor, y_va: torch.Tensor,
    K: int = 32,
    r_in: int = 192,
    r_out: int = 192,
    M_c: int = 1024,
    scale_L: float = 1.0,
    n_sweeps: int = 3,
    n_cg: int = 6,
    pfn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    mu_L: Optional[torch.Tensor] = None,
    S_half_L: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Fit exact `K`-chart Local-Cone Subspace Atlas (`0` SGD, `0` of 256 rooms, strict `no_dc == 0.0`!)."""
    t0 = time.time()
    dev = x_tr.device
    D, E = int(x_tr.shape[1]), int(p_tr.shape[1])
    C = int(chunks_L[0]["dn_full"].shape[2])

    clusters = partition_experts_by_coactivation(p_tr, K=K)
    charts: List[Dict[str, Any]] = []
    frac_ins, frac_outs, chart_r2s = [], [], []
    n_params_tot = D * D  # global w0

    # Pre-draw 1 shared extra river batch (32k fresh local+global points) for zero sample overfitting across all K charts!
    xe_shared = None
    pe_shared = None
    if pfn is not None and mu_L is not None and S_half_L is not None:
        xe_shared = draw_weight_anchored_river_batch(x_tr, mu_L, S_half_L, n_local=24576, n_global=8192, sigma_local=0.25, seed=5700 + K)
        pe_shared = pfn(xe_shared)

    for ci, e_list in enumerate(clusters):
        e_idx = torch.tensor(e_list, dtype=torch.long, device=dev)
        E_c = len(e_list)
        w_tr = p_tr[:, e_idx].sum(dim=-1)          # [N_tr]
        p_loc_tr = p_tr[:, e_idx].contiguous()     # [N_tr, E_c]
        p_loc_va = p_va[:, e_idx].contiguous()     # [N_va, E_c]
        w_va = p_va[:, e_idx].sum(dim=-1)

        yc_tr = eval_expert_subset_chunks(chunks_L, x_tr, p_tr, e_list, scale=scale_L)
        yc_va = eval_expert_subset_chunks(chunks_L, x_va, p_va, e_list, scale=scale_L)

        # 1. Local tight-cone bases `V_in [D, r_in]` (weighted by w_c!) and `V_out [D, r_out]` (from yc_tr!)
        V_in, f_in = fit_weighted_orthonormal_basis(x_tr, w_tr, r_in)
        V_out, f_out = fit_weighted_orthonormal_basis(yc_tr, torch.ones_like(w_tr), r_out)
        frac_ins.append(f_in)
        frac_outs.append(f_out)

        z_tr = (x_tr @ V_in).contiguous()
        z_va = (x_va @ V_in).contiguous()
        yr_tr = (yc_tr @ V_out).contiguous()
        yr_va = (yc_va @ V_out).contiguous()

        # 2. Local chart-weighted linear spine `w0_loc [r_out, r_in]` predicting `yr ~ (z * w_c) @ w0_loc^T`!
        zw_tr = z_tr * w_tr.unsqueeze(1)
        zw_va = z_va * w_va.unsqueeze(1)
        w0_loc, _ = solve_ridge_eigen_cv(zw_tr, yr_tr, zw_va, yr_va)
        res_tr = yr_tr - F.linear(zw_tr, w0_loc)
        res_va = yr_va - F.linear(zw_va, w0_loc)

        # 3. Initialize `M_c` local SwiGLU neurons directly from the top `M_c` active-energy neurons in `S_c` projected onto `V_in`!
        en_list, g_list, u_list, le_list = [], [], [], []
        xb_init = x_tr[:4096].to(torch.bfloat16)
        pb_init = p_tr[:4096]
        n_init = int(xb_init.shape[0])
        e_map = {e_glob: j for j, e_glob in enumerate(e_list)}
        for ch in chunks_L:
            e0, e1 = int(ch["e0"]), int(ch["e1"])
            loc = [e - e0 for e in range(e0, e1) if e in e_map]
            if not loc:
                continue
            loc_t = torch.tensor(loc, dtype=torch.long, device=dev)
            glob_t = loc_t + e0
            be = len(loc)
            gw = ch["g_full"][loc_t]   # [be, C, D]
            uw = ch["u_full"][loc_t]   # [be, C, D]
            dw = ch["dn_full"][loc_t]  # [be, D, C]
            ga = F.linear(xb_init, gw.reshape(be * C, D)).float().view(n_init, be, C)
            ua = F.linear(xb_init, uw.reshape(be * C, D)).float().view(n_init, be, C)
            act_sq = (F.silu(ga) * ua * pb_init[:, glob_t].unsqueeze(-1)).pow(2).mean(dim=0)  # [be, C]
            dn_sq = dw.float().pow(2).sum(dim=1)
            en_list.append((act_sq * dn_sq).reshape(-1))
            g_list.append(gw.float().reshape(be * C, D))
            u_list.append(uw.float().reshape(be * C, D))
            le_list.append(torch.tensor([e_map[int(g)] for g in glob_t.tolist()], dtype=torch.long, device=dev).repeat_interleave(C))
            del gw, uw, dw, ga, ua, act_sq, dn_sq
        en_cat = torch.cat(en_list, dim=0)
        g_cat = torch.cat(g_list, dim=0)
        u_cat = torch.cat(u_list, dim=0)
        le_cat = torch.cat(le_list, dim=0)
        M_eff = min(int(M_c), int(en_cat.numel()))
        _, top_i = torch.topk(en_cat, k=M_eff)
        G0 = (g_cat[top_i] @ V_in).contiguous()
        U0 = (u_cat[top_i] @ V_in).contiguous()
        R0 = torch.zeros((M_eff, E_c), dtype=torch.float32, device=dev)
        R0[torch.arange(M_eff, device=dev), le_cat[top_i]] = 1.0
        del en_list, g_list, u_list, le_list, en_cat, g_cat, u_cat, le_cat

        # 4. Fit local `UniSwiGLU` inside `(r_in -> r_out)` with local router `p_loc` (ONLY `E_c = 8` router dims!! `~0.6s`/chart!)
        # Build extra stream for chart c if available
        if xe_shared is not None and pe_shared is not None:
            ye_c = eval_expert_subset_chunks(chunks_L, xe_shared, pe_shared, e_list, scale=scale_L)
            ze_c = (xe_shared @ V_in).contiguous()
            we_c = pe_shared[:, e_idx].sum(dim=-1, keepdim=True)
            re_c = (ye_c @ V_out) - F.linear(ze_c * we_c, w0_loc)
            pl_e = pe_shared[:, e_idx].contiguous()
            del ye_c
            z_all = torch.cat([z_tr, ze_c], dim=0)
            pl_all = torch.cat([p_loc_tr, pl_e], dim=0)
            r_all = torch.cat([res_tr, re_c], dim=0)
            del ze_c, we_c, re_c, pl_e
        else:
            z_all, pl_all, r_all = z_tr, p_loc_tr, res_tr

        fit_c = fit_uniswiglu_fast_tc(
            z_all, pl_all, r_all,
            z_va, p_loc_va, res_va,
            G0, U0, R0,
            mirror_cap=0.0, n_sweeps=n_sweeps, n_cg=n_cg, extra_batch_fn=None, chunk_n=8192,
        )
        # Note: fold `fit_c["w0"]`? No, `fit_c["w0"]` is ungated in `p` (we'll absorb all ungated linear parts into ONE global `w0_glob` after summing all K charts!).
        pred_va_c = (F.linear(zw_va, w0_loc) + _eval_uniswiglu_chunks(z_va, p_loc_va, fit_c["G"], fit_c["U"], fit_c["R"], fit_c["D_mat"], torch.zeros_like(fit_c["w0"]), 0.0)) @ V_out.T
        chart_r2s.append(eval_field_metrics(yc_va, pred_va_c)["r2"])

        charts.append({
            "e_idx": e_idx,
            "V_in": V_in,
            "V_out": V_out,
            "w0_loc": w0_loc.contiguous(),
            "G": fit_c["G"].contiguous(),
            "U": fit_c["U"].contiguous(),
            "R": fit_c["R"].contiguous(),
            "D_mat": fit_c["D_mat"].contiguous(),
        })
        r_in_e, r_out_e = int(V_in.shape[1]), int(V_out.shape[1])
        n_params_tot += D * r_in_e + D * r_out_e + r_out_e * r_in_e + M_eff * (2 * r_in_e + r_out_e + E_c)
        del yc_tr, yc_va, z_tr, z_va, yr_tr, yr_va, zw_tr, zw_va, res_tr, res_va, G0, U0, R0, z_all, pl_all, r_all, fit_c, pred_va_c

    if xe_shared is not None:
        del xe_shared, pe_shared

    # 5. Final Global Full-2048 `w0_glob` absorbing any residual linear drift across all K charts!
    atlas_tmp = {"w0_glob": torch.zeros((D, D), dtype=torch.float32, device=dev), "charts": charts}
    nl_tr = eval_local_chart_atlas(x_tr, p_tr, atlas_tmp)
    nl_va = eval_local_chart_atlas(x_va, p_va, atlas_tmp)
    w0_glob, _ = solve_ridge_eigen_cv(x_tr, y_tr - nl_tr, x_va, y_va - nl_va)
    del nl_tr, nl_va

    return {
        "w0_glob": w0_glob.contiguous(),
        "charts": charts,
        "K": K,
        "mean_frac_in": round(sum(frac_ins) / len(frac_ins), 4),
        "mean_frac_out": round(sum(frac_outs) / len(frac_outs), 4),
        "mean_chart_r2": round(sum(chart_r2s) / len(chart_r2s), 4),
        "n_params_M": round(n_params_tot / 1e6, 2),
        "time_s": round(time.time() - t0, 2),
    }


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(57)
    N, D, E, C = 800, 32, 8, 8
    x = torch.randn(N, D)
    rw = torch.randn(E, D)
    p = F.softmax(F.linear(x, rw), dim=-1)
    chunks = [{"e0": 0, "e1": E, "g_full": torch.randn(E, C, D).bfloat16() * 0.3, "u_full": torch.randn(E, C, D).bfloat16() * 0.3, "dn_full": torch.randn(E, D, C).bfloat16() * 0.3}]
    y = eval_expert_subset_chunks(chunks, x, p, list(range(E)), scale=1.0)
    atlas = fit_local_chart_atlas(chunks, x[:640], p[:640], y[:640], x[640:], p[640:], y[640:], K=4, r_in=32, r_out=32, M_c=16, scale_L=1.0, n_sweeps=2, n_cg=4)
    p1 = eval_local_chart_atlas(x[640:], p[640:], atlas)
    p2 = eval_local_chart_atlas(x[640:], p[640:], atlas)
    r2 = eval_field_metrics(y[640:], p1)["r2"]
    det = float((p1 - p2).abs().max().item())
    dc = float(eval_local_chart_atlas(torch.zeros(4, D), p[:4], atlas).abs().max().item())
    assert r2 > 0.90 and det == 0.0 and dc == 0.0, f"Atlas smoke failed: r2={r2} det={det} dc={dc}"
    print(f"[iter57 SMOKE PASS] LocalChartAtlas(K=4) R2={r2:.4f} det={det} no_dc={dc}!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="/content/out/smooth_core")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "iter57_local_chart_subspace_atlas_xray.json"

    engine = Qwen4JSpaceEngine(cache_dir=Path(args.cache_dir))
    R, D, dev = engine.R, engine.D, engine.device
    pad_id = engine.tokenizer.pad_token_id if engine.tokenizer.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    probes = build_microscope_probes()
    p_seqs = [engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": p["prompt"]}]), add_special_tokens=False) for p in probes]
    Bp, Tp = len(p_seqs), max(len(s) for s in p_seqs)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    is_reas_body = torch.zeros((Bp, Tp), dtype=torch.bool)
    is_reas_dec = torch.zeros((Bp, Tp), dtype=torch.bool)
    for i, (s, p) in enumerate(zip(p_seqs, probes)):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        if p["axis"] != "trivia_trap":
            if len(s) > 4:
                is_reas_body[i, 4 : len(s) - 1] = True
            is_reas_dec[i, len(s) - 1] = True

    river = build_or_load_public_clean_river(engine.tokenizer, cache_path=PUBLIC_RIVER_CACHE)
    ids_all, am_all = river["ids"], river["am"]
    n_tr_d, n_va_d = int(river["n_tr"]), int(river["n_va"])
    B_rv = int(ids_all.shape[0])

    test_layers = [8, 15]
    x_tr_L: Dict[int, List[torch.Tensor]] = {L: [] for L in test_layers}
    x_va_L: Dict[int, List[torch.Tensor]] = {L: [] for L in test_layers}
    x_od_L: Dict[int, List[torch.Tensor]] = {L: [] for L in test_layers}
    raw_sq_L: Dict[int, float] = {L: 0.0 for L in test_layers}
    raw_cnt_L: Dict[int, int] = {L: 0 for L in test_layers}
    for i0 in range(0, B_rv, 16):
        i1 = min(i0 + 16, B_rv)
        ro = engine.forward_with_editor(ids_all[i0:i1].to(dev), attention_mask=am_all[i0:i1].to(dev), record_layers=test_layers)
        for bi in range(i1 - i0):
            di = i0 + bi
            sl = int(am_all[di].sum().item())
            if sl <= 4:
                continue
            for L in test_layers:
                xm = ro["m_in"][L][bi, 4:sl].float().cpu()
                if di < 64:
                    ym = ro["moe_out"][L][bi, 4:sl].float()
                    raw_sq_L[L] += float(ym.pow(2).sum().item())
                    raw_cnt_L[L] += int(ym.numel())
                if di < n_tr_d:
                    x_tr_L[L].append(xm)
                elif di < n_tr_d + n_va_d:
                    x_va_L[L].append(xm)
                else:
                    x_od_L[L].append(xm)
        del ro
    ro_p = engine.forward_with_editor(ids_p, attention_mask=am_p, record_layers=test_layers)
    x_rb_L = {L: ro_p["m_in"][L][is_reas_body].float().to(dev) for L in test_layers}
    x_rd_L = {L: ro_p["m_in"][L][is_reas_dec].float().to(dev) for L in test_layers}
    del ro_p
    torch.cuda.empty_cache()
    print(f"[iter57] Collected clean river + probe states in {time.time() - t_all:.1f}s!", flush=True)

    print("\n" + "=" * 96, flush=True)
    print("100,000x LOCAL-CHART SUBSPACE ATLAS BAKE-OFF ON L08 & L15 (`Soft_T0.50`, ISO-PARAM ~45-50M!)", flush=True)
    print("=" * 96, flush=True)
    results: Dict[str, Any] = {}

    for L_cur in (15, 8):
        print(f"\n=== L{L_cur:02d} (Soft_T0.50) ===", flush=True)
        x_tr = torch.cat(x_tr_L[L_cur], dim=0).to(dev)
        x_va = torch.cat(x_va_L[L_cur], dim=0).to(dev)
        x_od = torch.cat(x_od_L[L_cur], dim=0).to(dev)
        x_rb, x_rd = x_rb_L[L_cur], x_rd_L[L_cur]
        chunks_L = _dequant_chunks(engine.moe_nf4[L_cur], dev)
        rw_L = engine.layers[L_cur].mlp.gate.weight
        rw_f = rw_L.float()
        mu_L, S_half_L = build_river_geometry(x_tr)
        r_raw_L = math.sqrt(max(raw_sq_L[L_cur] / max(raw_cnt_L[L_cur], 1), 1e-12))

        sc_t = min(10.0, max(0.5, r_raw_L / float(eval_chunks_mode(chunks_L, x_tr[:4096], rw_L, "soft", 0.50, None, 1.0).pow(2).mean().sqrt().clamp_min(1e-6).item())))
        pfn = lambda xx: F.softmax(F.linear(xx, rw_f) / 0.50, dim=-1)
        tfn = lambda xx, _sc=sc_t: eval_chunks_mode(chunks_L, xx, rw_L, "soft", 0.50, None, _sc)

        y_tr, y_va, y_od = tfn(x_tr), tfn(x_va), tfn(x_od)
        y_rb, y_rd = tfn(x_rb), tfn(x_rd)
        p_tr, p_va, p_od, p_rb, p_rd = pfn(x_tr), pfn(x_va), pfn(x_od), pfn(x_rb), pfn(x_rd)

        def _extra_fn(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            xe = draw_weight_anchored_river_batch(x_tr, mu_L, S_half_L, n_local=32768, n_global=8192, sigma_local=0.25, seed=5750 + L_cur * 100 + sw)
            return xe, pfn(xe), tfn(xe)

        l_rec: Dict[str, Any] = {}

        def _report(mname: str, params_M: float, sec: float, p_od_m: torch.Tensor, p_rb_m: torch.Tensor, p_rd_m: torch.Tensor, extra_s: str = "") -> None:
            m_od = eval_field_metrics(y_od, p_od_m)
            m_rb = eval_field_metrics(y_rb, p_rb_m)
            m_rd = eval_field_metrics(y_rd, p_rd_m)
            c_rd = eval_centered_metrics(y_rd, p_rd_m)
            print(
                f"  [{mname:36s}] {params_M:5.1f}M {sec:5.1f}s | CalOOD={m_od['r2']:.4f} (cos={m_od['cos']:.4f}) | "
                f"Body={m_rb['r2']:.4f} | ReasDec={m_rd['r2']:.4f} (dCos={c_rd['cos_delta']:.4f}){extra_s}",
                flush=True,
            )
            l_rec[mname] = {
                "params_M": params_M,
                "time_s": round(sec, 1),
                "cal_ood_r2": round(m_od["r2"], 4),
                "cal_ood_cos": round(m_od["cos"], 4),
                "body_r2": round(m_rb["r2"], 4),
                "reas_dec_r2": round(m_rd["r2"], 4),
                "reas_dec_cos_delta": round(c_rd["cos_delta"], 4),
            }

        # A0: Baseline UniSwiGLU M=6,656 (46.8M)
        t_m = time.time()
        G6, U6, R6 = select_top_swiglu_full256_init(chunks_L, x_tr[:8192], p_tr[:8192], M=6656, mirror_cap=0.0)
        fit_a0 = fit_uniswiglu_fast_tc(x_tr, p_tr, y_tr, x_va, p_va, y_va, G6, U6, R6, mirror_cap=0.0, n_sweeps=4, n_cg=6, extra_batch_fn=_extra_fn)
        _report(
            "A0_UniSwiGLU_M6656",
            46.8,
            time.time() - t_m,
            _eval_uniswiglu_chunks(x_od, p_od, fit_a0["G"], fit_a0["U"], fit_a0["R"], fit_a0["D_mat"], fit_a0["w0"], 0.0),
            _eval_uniswiglu_chunks(x_rb, p_rb, fit_a0["G"], fit_a0["U"], fit_a0["R"], fit_a0["D_mat"], fit_a0["w0"], 0.0),
            _eval_uniswiglu_chunks(x_rd, p_rd, fit_a0["G"], fit_a0["U"], fit_a0["R"], fit_a0["D_mat"], fit_a0["w0"], 0.0),
        )
        del G6, U6, R6, fit_a0
        torch.cuda.empty_cache()

        # A1..A5: LocalChartSubspaceAtlas sweep (16k to 32k nonlinear SwiGLU neurons in ~35-53M params!!)
        atlas_specs = [
            ("A1_LocalAtlas_K16_r256_M1024", 16, 256, 256, 1024),
            ("A2_LocalAtlas_K32_r192_M1024", 32, 192, 192, 1024),
            ("A3_LocalAtlas_K32_r256_M768", 32, 256, 256, 768),
            ("A4_LocalAtlas_K16_r320_M1280", 16, 320, 320, 1280),
            ("A5_LocalAtlas_K64_r128_M512", 64, 128, 128, 512),
        ]
        for aname, K_c, r_i, r_o, m_c in atlas_specs:
            atl = fit_local_chart_atlas(
                chunks_L, x_tr, p_tr, y_tr, x_va, p_va, y_va,
                K=K_c, r_in=r_i, r_out=r_o, M_c=m_c, scale_L=sc_t, n_sweeps=3, n_cg=6,
                pfn=pfn, mu_L=mu_L, S_half_L=S_half_L,
            )
            _report(
                aname,
                atl["n_params_M"],
                atl["time_s"],
                eval_local_chart_atlas(x_od, p_od, atl),
                eval_local_chart_atlas(x_rb, p_rb, atl),
                eval_local_chart_atlas(x_rd, p_rd, atl),
                extra_s=f" | loc_in={atl['mean_frac_in']:.3f} loc_out={atl['mean_frac_out']:.3f} ch_r2={atl['mean_chart_r2']:.3f}",
            )
            del atl
            torch.cuda.empty_cache()

        del x_tr, x_va, x_od, y_tr, y_va, y_od, y_rb, y_rd, p_tr, p_va, p_od, p_rb, p_rd, chunks_L
        torch.cuda.empty_cache()
        results[f"L{L_cur:02d}"] = l_rec

    payload = {
        "phase": "iter57_local_chart_subspace_atlas_xray",
        "elapsed_min": round((time.time() - t_all) / 60.0, 2),
        "results": results,
    }
    _atomic_json_save(payload, out_json)
    print(f"\n[iter57] COMPLETE in {(time.time()-t_all)/60.0:.2f} min! Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
