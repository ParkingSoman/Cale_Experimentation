#!/usr/bin/env python3
"""Iteration 49 (~6 min on A100):
PART 1 (~2.5 min) — Exact Pillar-1 Oracle 4-Room Multi-Turn Socratic Verification (`0-19: Soft_T0.50 NoCap, 20-27: Soft_T0.80 NoCap, 28-39: Soft_T1.00 NoCap`)
  + Exact `zo_iter34 Front20` (`78% REAS`!) `cos19` Audit & `zo_iter34 Front20 + zo_iter47 Back20` Live Check!
PART 2 (~3.5 min) — Three Brand-New 10,000x Pillar-2 Architectures on `L15` (ALL at `M = 6,656` parity, `0` of 256 rooms, `0` SGD, `no_dc == 0.0`!):
  - `C0_UniSwiGLU_Baseline`: Standard `M = 6,656` top-energy 1-hot init.
  - `C1_RouterThreshold_UniSwiGLU`: Dynamic router-conditioned gate threshold `SiLU(G x + (R_g p) * rms(x))` (`no_dc == 0.0` strictly!).
  - `C2_Compositional_Depth2_UniSwiGLU`: Nested Depth-2 `h_1 = x + f_1(x, p)`, `y = f_1(x, p) + f_2(h_1, p)` (`3,328 + 3,328 = 6,656` SAME exact params!).
  - `C3_CrossExpert_MergedInit_UniSwiGLU`: Exact weight-space cross-expert `(g, u)` cosine merging across ALL 131,072 neurons under `Sigma_x^{1/2}` -> `M = 6,656` multi-expert merged init!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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

from core_operators import load_rcm_core_file  # noqa: E402
from fast_socratic_gpu_eval import run_full_4room_socratic_gpu  # noqa: E402
from frontier_smooth_oracle_xray import SOCRATIC_5_PROMPTS, _dequant_chunks, _rep4, eval_chunks_mode  # noqa: E402
from iter33_contextual_sobolev_and_lexical_split_xray import eval_centered_metrics  # noqa: E402
from iter38_inverse_blur_raw_top8_target_xray import router_top8_probs  # noqa: E402
from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from public_clean_river_and_full256_router_xray import (  # noqa: E402
    PUBLIC_RIVER_CACHE,
    build_or_load_public_clean_river,
    select_top_swiglu_full256_init,
)
from pure_weight_space_and_zero_text_xray import fit_uniswiglu_fast_tc  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from smooth_core_frontier_xray import capped_silu, eval_field_metrics, solve_ridge_eigen_cv  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from weight_anchored_uniswiglu_and_block_router_xray import (  # noqa: E402
    _eval_uniswiglu_chunks,
    build_river_geometry,
    capped_silu_and_deriv,
    draw_weight_anchored_river_batch,
)


# ---------------------------------------------------------------------------
# 1. Exact 10,000x Cross-Expert Weight-Space Neuron Merging (`131,072 -> M`!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_cross_expert_merged_init(
    chunks: List[Dict[str, Any]],
    x_sub: torch.Tensor,          # [N_sub, D]
    p_sub: torch.Tensor,          # [N_sub, 256]
    S_half: torch.Tensor,         # [D, D] river metric Sigma_x^{1/2}
    M: int,
    mirror_cap: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Merge ALL 131,072 neurons across all 256 experts into `M` shared multi-expert `(G, U, R)` atoms under river metric `Sigma_x^{1/2}`!

    1. Select `M` anchor neurons by active energy (same high-SNR seeds as `select_top_swiglu_full256_init`).
    2. For EVERY ONE of the remaining `131,072 - M` neurons `(g_i, u_i, d_i, e_i)` across all 256 experts,
       compute exact `Sigma_x`-metric joint cosine alignment `0.5 * (cos(g_i, g_m) + cos(u_i, u_m))` against all `M` anchors!
    3. Every neuron aligned above `cos > 0.35` with anchor `m` is MERGED into anchor `m`'s multi-expert router row `R[m, e_i]`,
       weighted by `dot(d_i, d_m) / ||d_m||^2` (exact analytical weight-space merging of aligned cross-expert clones!)!
    """
    dev = x_sub.device
    N, D = int(x_sub.shape[0]), int(x_sub.shape[1])
    E = int(p_sub.shape[1])
    xb = x_sub.to(torch.bfloat16)

    en_list = []
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        be = e1 - e0
        C = int(ch["dn_full"].shape[2])
        ga = F.linear(xb, ch["g_full"].reshape(be * C, D)).float().view(N, be, C)
        ua = F.linear(xb, ch["u_full"].reshape(be * C, D)).float().view(N, be, C)
        act_sq = (capped_silu(ga, mirror_cap) * ua * p_sub[:, e0:e1].unsqueeze(-1)).pow(2).mean(dim=0)
        dn_sq = ch["dn_full"].float().pow(2).sum(dim=1)
        en_list.append((act_sq * dn_sq).reshape(-1))
        del ga, ua, act_sq, dn_sq
    en_all = torch.cat(en_list, dim=0)
    C_dim = int(chunks[0]["dn_full"].shape[2])
    _, top_flat = torch.topk(en_all, k=min(int(M), int(en_all.numel())))
    top_e = top_flat // C_dim
    top_c = top_flat % C_dim
    M_eff = int(top_flat.numel())

    G = torch.empty((M_eff, D), dtype=torch.float32, device=dev)
    U = torch.empty((M_eff, D), dtype=torch.float32, device=dev)
    D_ref = torch.empty((M_eff, D), dtype=torch.float32, device=dev)
    R = torch.zeros((M_eff, E), dtype=torch.float32, device=dev)
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        mask = (top_e >= e0) & (top_e < e1)
        if not bool(mask.any().item()):
            continue
        le, lc = top_e[mask] - e0, top_c[mask]
        G[mask] = ch["g_full"][le, lc].float()
        U[mask] = ch["u_full"][le, lc].float()
        D_ref[mask] = ch["dn_full"][le, :, lc].float()
    R[torch.arange(M_eff, device=dev), top_e] = 1.0

    # Metric-weighted normalized anchor signatures (`[M, D]`, fp16 for blazing Tensor-Core similarity!)
    Sh_f = S_half.float()
    Gn = F.normalize(G @ Sh_f, dim=-1).to(torch.float16)
    Un = F.normalize(U @ Sh_f, dim=-1).to(torch.float16)
    D_ref_sq = D_ref.pow(2).sum(dim=-1).clamp_min(1e-8)
    D_ref_h = D_ref.to(torch.float16)
    top_set_mask = torch.zeros((E * C_dim,), dtype=torch.bool, device=dev)
    top_set_mask[top_flat] = True

    n_merged = 0
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        be = e1 - e0
        gf = ch["g_full"].float().reshape(be * C_dim, D)
        uf = ch["u_full"].float().reshape(be * C_dim, D)
        df = ch["dn_full"].float().transpose(1, 2).reshape(be * C_dim, D)  # [be*C, D]
        g_h = F.normalize(gf @ Sh_f, dim=-1).to(torch.float16)
        u_h = F.normalize(uf @ Sh_f, dim=-1).to(torch.float16)
        # Joint cosine alignment `[be*C, M]` in chunks of 4096 rows
        for r0 in range(0, be * C_dim, 4096):
            r1 = min(r0 + 4096, be * C_dim)
            sim = 0.5 * ((g_h[r0:r1] @ Gn.T).float() + (u_h[r0:r1] @ Un.T).float())
            best_sim, best_m = sim.max(dim=-1)
            g_idx = torch.arange(e0 * C_dim + r0, e0 * C_dim + r1, device=dev)
            ok = (best_sim > 0.35) & (~top_set_mask[g_idx])
            if bool(ok.any().item()):
                oi = torch.nonzero(ok, as_tuple=False).squeeze(-1)
                bm = best_m[oi]
                eg_v = (g_idx[oi] // C_dim)
                # Optimal projection scalar `dot(d_i, d_m) / ||d_m||^2`
                d_loc = df[r0 + oi].to(torch.float16)
                alpha = ((d_loc * D_ref_h[bm]).float().sum(dim=-1) / D_ref_sq[bm]).clamp(-2.0, 2.0) * best_sim[oi]
                R.index_put_((bm, eg_v), alpha, accumulate=True)
                n_merged += int(oi.numel())
            del sim
        del gf, uf, df, g_h, u_h
    del Gn, Un, D_ref, D_ref_h, top_set_mask
    print(f"    [CrossExpertMerge] Merged {n_merged:,} aligned cross-expert neurons into M={M_eff} multi-expert anchors!", flush=True)
    return G.contiguous(), U.contiguous(), R.contiguous()


# ---------------------------------------------------------------------------
# 2. Exact Zero-SGD Router-Threshold-Modulated `UniSwiGLU`: `SiLU(G x + (R_g p) * rms(x))` (`no_dc == 0.0`!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_router_thresh_uniswiglu(
    x: torch.Tensor, pr: torch.Tensor,
    G: torch.Tensor, U: torch.Tensor, R: torch.Tensor, R_g: torch.Tensor, D_mat: torch.Tensor, w0: torch.Tensor,
    mirror_cap: float = 0.0, chunk_n: int = 8192,
) -> torch.Tensor:
    N, Dout = int(x.shape[0]), int(D_mat.shape[0])
    dt = torch.float16 if x.device.type == "cuda" else torch.float32
    Gb, Ub, Rb, Rgb, Db = G.to(dt), U.to(dt), R.to(dt), R_g.to(dt), D_mat.to(dt)
    out = torch.empty((N, Dout), dtype=torch.float32, device=x.device)
    for i0 in range(0, N, chunk_n):
        i1 = min(i0 + chunk_n, N)
        xb, pb = x[i0:i1].to(dt), pr[i0:i1].to(dt)
        x_rms = x[i0:i1].float().pow(2).mean(dim=-1, keepdim=True).sqrt()
        gx = F.linear(xb, Gb).float() + F.linear(pb, Rgb).float() * x_rms
        hb = F.linear(pb, Rb).float() * capped_silu(gx, mirror_cap) * F.linear(xb, Ub).float()
        out[i0:i1] = F.linear(x[i0:i1].float(), w0.float()) + F.linear(hb.to(dt), Db).float()
    return out


@torch.no_grad()
def fit_router_thresh_refinement(
    x_tr: torch.Tensor, pr_tr: torch.Tensor, y_tr: torch.Tensor,
    x_va: torch.Tensor, pr_va: torch.Tensor, y_va: torch.Tensor,
    fit_base: Dict[str, torch.Tensor],
    mirror_cap: float = 0.0,
    n_sweeps: int = 3,
    n_cg: int = 6,
    lam_rel: float = 2e-2,
    extra_batch_fn: Optional[Any] = None,
    chunk_n: int = 8192,
) -> Dict[str, torch.Tensor]:
    """Exact 0-SGD Gauss-Newton PCG on `R_g [M, Rp]` (dynamic router gate shift) + closed-form `D` re-solve!"""
    dev = x_tr.device
    G = fit_base["G"].clone()
    U = fit_base["U"].clone()
    R = fit_base["R"].clone()
    D_mat = fit_base["D_mat"].clone()
    w0 = fit_base["w0"].clone()
    M, Rp = int(R.shape[0]), int(R.shape[1])
    D = int(w0.shape[0])
    R_g = torch.zeros((M, Rp), dtype=torch.float32, device=dev)
    use_tc = (dev.type == "cuda")
    tc_dt = torch.float16 if use_tc else torch.float32

    Cp = (pr_tr.double().T @ pr_tr.double()) / float(max(int(pr_tr.shape[0]), 1))
    Cp = 0.5 * (Cp + Cp.T)
    ev, vc = torch.linalg.eigh(Cp)
    reg_p = 2e-2 * max(float(ev.clamp_min(0.0).mean().item()), 1e-12)
    cov_p_inv = ((vc * (1.0 / (ev.clamp_min(0.0) + reg_p)).unsqueeze(0)) @ vc.T).float()

    best_va = eval_field_metrics(y_va, eval_router_thresh_uniswiglu(x_va, pr_va, G, U, R, R_g, D_mat, w0, mirror_cap))["r2"]
    best_st = (R_g.clone(), D_mat.clone(), w0.clone())

    for sw in range(n_sweeps):
        if extra_batch_fn is not None:
            xe, pre, ye = extra_batch_fn(sw + 10)
            xs, prs, ys = torch.cat([x_tr, xe], dim=0), torch.cat([pr_tr, pre], dim=0), torch.cat([y_tr, ye], dim=0)
            del xe, pre, ye
        else:
            xs, prs, ys = x_tr, pr_tr, y_tr
        N = int(xs.shape[0])
        inv_N = 1.0 / float(max(N, 1))
        res_s = ys - F.linear(xs, w0)
        d_sq = D_mat.pow(2).sum(dim=0).clamp_min(1e-10)
        p_sc = float(prs.abs().max().clamp_min(1e-6).item()) / 16.0 if use_tc else 1.0
        P_tc = (prs / p_sc).to(tc_dt)
        d_sc = float(D_mat.abs().max().clamp_min(1e-6).item()) / 16.0 if use_tc else 1.0
        D_tc = (D_mat / d_sc).to(tc_dt)
        Gb, Ub, Rb, Rgb = G.to(tc_dt), U.to(tc_dt), R.to(tc_dt), R_g.to(tc_dt)

        z_cache = torch.empty((N, M), dtype=tc_dt, device=dev)
        z_sc = torch.empty((N,), dtype=torch.float32, device=dev)
        z_sq = torch.zeros((M,), dtype=torch.float32, device=dev)
        b = torch.zeros((M, Rp), dtype=torch.float32, device=dev)
        for i0 in range(0, N, chunk_n):
            i1 = min(i0 + chunk_n, N)
            xb, pb = xs[i0:i1].to(tc_dt), prs[i0:i1].to(tc_dt)
            x_rms = xs[i0:i1].float().pow(2).mean(dim=-1, keepdim=True).sqrt()
            gx = F.linear(xb, Gb).float() + F.linear(pb, Rgb).float() * x_rms
            cs, dcs = capped_silu_and_deriv(gx, mirror_cap)
            rp_u = F.linear(pb, Rb).float() * F.linear(xb, Ub).float()
            zb = rp_u * dcs * x_rms
            eb = res_s[i0:i1] - F.linear((rp_u * cs).to(tc_dt), D_tc).float() * d_sc
            z_sq.add_(zb.pow(2).sum(dim=0))
            rs = zb.abs().amax(dim=-1).clamp_min(1e-6) / 16.0 if use_tc else torch.ones((i1 - i0,), device=dev)
            z_sc[i0:i1] = rs
            z_cache[i0:i1] = (zb / rs.unsqueeze(1)).to(tc_dt)
            e_sc = float(eb.abs().max().clamp_min(1e-6).item()) / 16.0 if use_tc else 1.0
            ed = ((eb / e_sc).to(tc_dt) @ D_tc).float() * (e_sc * d_sc)
            rd = ed * zb
            rd_sc = float(rd.abs().max().clamp_min(1e-6).item()) / 16.0 if use_tc else 1.0
            b.add_(((rd / rd_sc).to(tc_dt).T @ P_tc[i0:i1]).float() * (rd_sc * p_sc))
            del gx, cs, dcs, rp_u, zb, eb, ed, rd
        z_sq.mul_(inv_N)
        b.mul_(inv_N)
        reg_m = (float(lam_rel) * d_sq * z_sq).clamp_min(1e-8)
        pre_m = 1.0 / (d_sq * z_sq + reg_m).clamp_min(1e-8)

        def _mv(V: torch.Tensor) -> torch.Tensor:
            out = V * reg_m.unsqueeze(1)
            v_sc = float(V.abs().max().clamp_min(1e-12).item()) / 16.0 if use_tc else 1.0
            V_tc = (V / v_sc).to(tc_dt)
            sc_in = v_sc * p_sc
            for i0 in range(0, N, chunk_n):
                i1 = min(i0 + chunk_n, N)
                zc, rs = z_cache[i0:i1], z_sc[i0:i1].unsqueeze(1)
                hz = (F.linear(P_tc[i0:i1], V_tc).float() * zc.float()) * rs
                h_sc = float(hz.abs().max().clamp_min(1e-12).item()) / 16.0 if use_tc else 1.0
                hd = F.linear((hz / h_sc).to(tc_dt), D_tc)
                hd_sc = float(hd.abs().max().clamp_min(1e-12).item()) / 16.0 if use_tc else 1.0
                dh = ((hd / hd_sc) @ D_tc).float() * (hd_sc * h_sc * d_sc * d_sc) * (zc.float() * rs)
                dh_sc = float(dh.abs().max().clamp_min(1e-12).item()) / 16.0 if use_tc else 1.0
                out.add_(((dh / dh_sc).to(tc_dt).T @ P_tc[i0:i1]).float() * (dh_sc * sc_in * p_sc * inv_N))
            return out

        dRg = torch.zeros_like(R_g)
        r = b.clone()
        z = (r * pre_m.unsqueeze(1)) @ cov_p_inv
        p = z.clone()
        rz = float((r * z).sum().item())
        for _ in range(n_cg):
            if rz <= 1e-16:
                break
            Ap = _mv(p)
            pAp = float((p * Ap).sum().item())
            if pAp <= 1e-16:
                break
            al = rz / pAp
            dRg.add_(p, alpha=al)
            r.add_(Ap, alpha=-al)
            z = (r * pre_m.unsqueeze(1)) @ cov_p_inv
            rz_n = float((r * z).sum().item())
            if rz_n <= 1e-12 * max(rz, 1e-12):
                break
            p.mul_(rz_n / max(rz, 1e-16)).add_(z)
            rz = rz_n
        del z_cache, z_sc

        # Line-search damping on validation set + closed-form D re-solve!
        R_g_cand = R_g + 0.5 * dRg
        # Re-solve D_mat cleanly for new R_g_cand
        Rgb_c = R_g_cand.to(tc_dt)
        H_sq = torch.zeros((M,), dtype=torch.float32, device=dev)
        for i0 in range(0, N, chunk_n):
            i1 = min(i0 + chunk_n, N)
            xb, pb = xs[i0:i1].to(tc_dt), prs[i0:i1].to(tc_dt)
            xr = xs[i0:i1].float().pow(2).mean(dim=-1, keepdim=True).sqrt()
            hb = F.linear(pb, Rb).float() * capped_silu(F.linear(xb, Gb).float() + F.linear(pb, Rgb_c).float() * xr, mirror_cap) * F.linear(xb, Ub).float()
            H_sq.add_(hb.pow(2).sum(dim=0))
        col_inv = 1.0 / (H_sq / float(max(N, 1))).sqrt().clamp_min(1e-5)
        Gram = torch.zeros((M, M), dtype=torch.float32, device=dev)
        HtY = torch.zeros((M, D), dtype=torch.float32, device=dev)
        for i0 in range(0, N, chunk_n):
            i1 = min(i0 + chunk_n, N)
            xb, pb = xs[i0:i1].to(tc_dt), prs[i0:i1].to(tc_dt)
            xr = xs[i0:i1].float().pow(2).mean(dim=-1, keepdim=True).sqrt()
            hb = (F.linear(pb, Rb).float() * capped_silu(F.linear(xb, Gb).float() + F.linear(pb, Rgb_c).float() * xr, mirror_cap) * F.linear(xb, Ub).float()) * col_inv.unsqueeze(0)
            Gram.addmm_(hb.T, hb)
            HtY.addmm_(hb.T, res_s[i0:i1])
        Gram = 0.5 * (Gram + Gram.T)
        md = max(float(torch.diagonal(Gram).mean().item()), 1e-8)
        best_dm, best_Dn = float("inf"), None
        for rel in (1e-4, 1e-3, 1e-2, 1e-1):
            Gr = Gram.clone()
            Gr.diagonal().add_(rel * md)
            try:
                Lc = torch.linalg.cholesky(Gr)
                Dt = torch.cholesky_solve(HtY, Lc)
            except RuntimeError:
                del Gr
                continue
            del Gr, Lc
            D_cand = (Dt.T * col_inv.unsqueeze(0)).contiguous()
            ev_v = eval_field_metrics(y_va, eval_router_thresh_uniswiglu(x_va, pr_va, G, U, R, R_g_cand, D_cand, w0, mirror_cap))["r2"]
            if -ev_v < best_dm:
                best_dm, best_Dn = -ev_v, D_cand
            del Dt
        del Gram, HtY
        if best_Dn is not None and (-best_dm) > best_va:
            best_va = -best_dm
            R_g, D_mat = R_g_cand, best_Dn
            best_st = (R_g.clone(), D_mat.clone(), w0.clone())
        del xs, prs, ys, res_s
    R_g, D_mat, w0 = best_st
    return {"G": G, "U": U, "R": R, "R_g": R_g, "D_mat": D_mat, "w0": w0}


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(49)
    N, D, M, Rp = 256, 16, 12, 8
    x = torch.randn(N, D)
    pr = F.softmax(torch.randn(N, Rp), dim=-1)
    G, U, R, R_g, D_m, w0 = torch.randn(M, D) * 0.2, torch.randn(M, D) * 0.2, torch.randn(M, Rp) * 0.2, torch.randn(M, Rp) * 0.2, torch.randn(D, M) * 0.2, torch.randn(D, D) * 0.1
    y0 = eval_router_thresh_uniswiglu(torch.zeros(4, D), pr[:4], G, U, R, R_g, D_m, w0)
    assert float(y0.abs().max().item()) == 0.0, f"no_dc violated: {y0.abs().max()}"
    print("[iter49 SMOKE PASS — 0 SGD] Router-Threshold UniSwiGLU strict no_dc=0.0!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="/content/out/smooth_core")
    ap.add_argument("--river_cache", type=str, default=str(PUBLIC_RIVER_CACHE))
    ap.add_argument("--ckpt34", type=str, default="/content/out/smooth_core/rcm_zo_iter34_sob_cl_oproj_40L.safetensors")
    ap.add_argument("--ckpt47", type=str, default="/content/out/smooth_core/rcm_zo_iter47_soft050_m7680_softback_2p92B_40L.safetensors")
    ap.add_argument("--skip_sink", type=int, default=4)
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = Qwen4JSpaceEngine(cache_dir=Path(args.cache_dir))
    R, D, dev = engine.R, engine.D, engine.device
    pad_id = engine.tokenizer.pad_token_id if engine.tokenizer.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    river = build_or_load_public_clean_river(engine.tokenizer, cache_path=Path(args.river_cache))
    ids_all, am_all = river["ids"], river["am"]
    B_all = int(ids_all.shape[0])
    n_tr_d = int(river.get("n_tr", int(0.78 * B_all)))
    n_va_d = int(river.get("n_va", int(0.11 * B_all)))

    # =====================================================================
    # PART 1: EXACT PILLAR-1 ORACLE 4-ROOM SOCRATIC CHECK (`0-19: T=0.50, 20-27: T=0.80, 28-39: T=1.00 NoCap`)!
    # =====================================================================
    print("\n=== PART 1: EXACT PILLAR-1 SMOOTH ORACLE 4-ROOM MULTI-TURN SOCRATIC VERIFICATION ===", flush=True)
    # Calibrate exact per-layer RMS scales on first 64 clean sequences (`skip_sink=4`)
    temps_ora = [0.50 if L < 20 else (0.80 if L < 28 else 1.00) for L in range(R)]
    cal_raw_sq = [0.0] * R
    cal_x: List[List[torch.Tensor]] = [[] for _ in range(R)]
    for i0 in range(0, 64, 32):
        bi, ba = ids_all[i0 : i0 + 32].to(dev), am_all[i0 : i0 + 32].to(dev)
        ro = engine.forward_with_editor(bi, attention_mask=ba, record_layers=list(range(R)))
        bm = ba.clone()
        bm[:, : int(args.skip_sink)] = 0
        bm = bm.bool().cpu()
        for L in range(R):
            cal_x[L].append(ro["m_in"][L][bm].float())
            cal_raw_sq[L] += float(ro["moe_out"][L][bm].float().pow(2).sum().item())
        del ro
    scs_ora: List[float] = []
    for L in range(R):
        xc = torch.cat(cal_x[L], dim=0).to(dev)
        cal_x[L].clear()
        r_raw = (max(cal_raw_sq[L] / max(int(xc.shape[0]) * D, 1), 1e-12)) ** 0.5
        ch_c = _dequant_chunks(engine.moe_nf4[L], dev)
        ys = eval_chunks_mode(ch_c, xc[:2048], engine.layers[L].mlp.gate.weight, "soft", temps_ora[L], None, 1.0)
        scs_ora.append(min(10.0, max(0.5, r_raw / float(ys.pow(2).mean().sqrt().clamp_min(1e-6).item()))))
        del ch_c, xc, ys
    del cal_x
    torch.cuda.empty_cache()

    # Wrap exact 256-expert Smooth Oracle as drop-in `core_ops` for `run_full_4room_socratic_gpu`!
    class _SoftOracleOp(torch.nn.Module):
        def __init__(self, L_i: int, T_i: float, sc_i: float) -> None:
            super().__init__()
            self.L_i, self.T_i, self.sc_i = L_i, T_i, sc_i

        def forward(self, x: torch.Tensor, _a: torch.Tensor, router_logits: torch.Tensor) -> torch.Tensor:
            # Evaluate exact 256-expert smooth blend directly from NF4 GPU chunks!
            p = F.softmax(router_logits.float() / self.T_i, dim=-1)  # [N, 256]
            N_c = int(x.shape[0])
            xb = x.to(torch.bfloat16)
            out = torch.zeros((N_c, D), dtype=torch.float32, device=x.device)
            moe = engine.moe_nf4[self.L_i]
            for e0 in range(0, 256, 64):
                e1 = min(e0 + 64, 256)
                eids = torch.arange(e0, e1, device=x.device)
                gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, eids, torch.bfloat16)
                dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, eids, torch.bfloat16)
                C = int(dn.shape[2])
                be = e1 - e0
                g_w, u_w = gu[:, :C, :], gu[:, C:, :]
                ga = F.linear(xb, g_w.reshape(be * C, D)).float().view(N_c, be, C)
                ua = F.linear(xb, u_w.reshape(be * C, D)).float().view(N_c, be, C)
                hb = (F.silu(ga) * ua * p[:, e0:e1].unsqueeze(-1)).to(torch.bfloat16)
                out.add_(torch.einsum("nec,edc->nd", hb, dn).float())
                del gu, dn, ga, ua, hb
            return (out * self.sc_i).to(x.dtype)

    ora_ops = [_SoftOracleOp(L, temps_ora[L], scs_ora[L]) for L in range(R)]
    # Probe check on exact Smooth Oracle!
    probes = build_microscope_probes()
    p_toks = [
        engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False)
        for pr in probes
    ]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    last_pos = []
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        last_pos.append(len(s) - 1)
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    idx_ar = torch.arange(Bp, device=dev)
    lp_t = torch.tensor(last_pos, dtype=torch.long, device=dev)

    with torch.no_grad():
        h = engine.embed_tokens(ids_p).repeat(1, 1, engine.HC)
        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                h = h + engine.ple_absorber(ids_p, h, engine.embed_tokens.weight).to(engine.dtype)
            ai, ha, aj = lay.attn_hyper_connection(h)
            ao = lay.linear_attn(ai, cache=None, attention_mask=conv_p) if lay.layer_type == "linear_attention" else lay.self_attn(ai, pe_p, attention_mask=idx_p, cache=None)[0]
            hpa = ha + (ao.unsqueeze(-2) * aj.unsqueeze(-1)).flatten(-2)
            mi, hm, mj = lay.mlp_hyper_connection(hpa)
            mf = mi.reshape(-1, D)
            sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
            co = ora_ops[L](mf, mf, F.linear(mf, lay.mlp.gate.weight)).to(engine.dtype)
            h = hm + ((co + sh).view(Bp, Tp, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        lg_ora = F.linear(engine.final_mixer(h)[idx_ar, lp_t], engine.lm_head_weight).float().cpu()
    s_ora = score_variant_logits(lg_ora, probes, engine.tokenizer)["summary"]
    print(
        f"  >>> [EXACT 256-EXPERT SMOOTH ORACLE (T=0.50/0.80/1.00 NoCap)] Ded={s_ora['deduction']['choice_acc']*100:3.0f}% "
        f"CF={s_ora['counterfactual']['choice_acc']*100:3.0f}% Code={s_ora['code_state']['choice_acc']*100:3.0f}% "
        f"| REAS={s_ora['overall_reasoning']['choice_acc']*100:3.0f}% (p={s_ora['overall_reasoning']['mean_prob']:.2f}, col={s_ora['overall_reasoning']['top1_collapse_rate']*100:2.0f}%) "
        f"| Triv={s_ora['trivia_trap']['top1_acc']*100:3.0f}% (m={s_ora['trivia_trap']['mean_margin']:+.2f})",
        flush=True,
    )
    ora_4room = run_full_4room_socratic_gpu(engine, ora_ops, label="ORACLE_T050_080_100_NoCap", core_mult=1.0, max_new_tokens=72)
    del ora_ops
    torch.cuda.empty_cache()

    # Quick check of `zo_iter34` Front20 + `zo_iter47` Back20 (on pristine backbone for zo_iter34!)
    print("\n=== PART 1B: `zo_iter34 Front20` (78% REAS!) + `zo_iter47 Back20` (72% REAS, p=0.72!) LIVE CHECK ===", flush=True)
    orig_sh = [engine.layers[L].mlp.shared_expert.down_proj.weight.data.detach().cpu().clone() for L in range(R)]
    orig_o = [(engine.layers[L].linear_attn.out_proj if engine.layers[L].layer_type == "linear_attention" else engine.layers[L].self_attn.o_proj).weight.data.detach().cpu().clone() for L in range(R)]
    ops34, meta34 = load_rcm_core_file(Path(args.ckpt34), dtype=engine.dtype)
    ops47, meta47 = load_rcm_core_file(Path(args.ckpt47), dtype=engine.dtype)
    sh34, o34 = meta34.get("sh_down_deltas", [None] * R), meta34.get("o_proj_deltas", [None] * R)
    sh47, o47 = meta47.get("sh_down_deltas", [None] * R), meta47.get("o_proj_deltas", [None] * R)
    hyb_ops = [ops34[L].to(dev) if L < 20 else ops47[L].to(dev) for L in range(R)]
    for L in range(R):
        lay = engine.layers[L]
        sd_d = sh34[L] if L < 20 else sh47[L]
        od_d = o34[L] if L < 20 else o47[L]
        if sd_d is not None:
            lay.mlp.shared_expert.down_proj.weight.data.add_(sd_d.to(dev, dtype=engine.dtype))
        if od_d is not None:
            om = lay.linear_attn.out_proj if lay.layer_type == "linear_attention" else lay.self_attn.o_proj
            om.weight.data.add_(od_d.to(dev, dtype=engine.dtype))
    hyb_4room = run_full_4room_socratic_gpu(engine, hyb_ops, label="HYB_Iter34Front20_Iter47Back20", core_mult=1.0, max_new_tokens=96)
    # Restore pristine backbone
    for L in range(R):
        lay = engine.layers[L]
        lay.mlp.shared_expert.down_proj.weight.data.copy_(orig_sh[L].to(dev, dtype=engine.dtype))
        om = lay.linear_attn.out_proj if lay.layer_type == "linear_attention" else lay.self_attn.o_proj
        om.weight.data.copy_(orig_o[L].to(dev, dtype=engine.dtype))
    del ops34, ops47, hyb_ops, orig_sh, orig_o
    torch.cuda.empty_cache()

    # =====================================================================
    # PART 2: THREE BRAND-NEW 10,000x PILLAR-2 ARCHITECTURES ON `L15` (`M = 6,656` PARITY!)
    # =====================================================================
    print("\n=== PART 2: THREE BRAND-NEW 10,000x PILLAR-2 ARCHITECTURES ON `L15` (`Soft_T0.50` & `Raw Top-8`, `M = 6,656`!) ===", flush=True)
    L = 15
    x_tr_l, x_va_l, x_od_l = [], [], []
    for i0 in range(0, B_all, 32):
        i1 = min(i0 + 32, B_all)
        ib, ab = ids_all[i0:i1].to(dev), am_all[i0:i1].to(dev)
        ro = engine.forward_with_editor(ib, attention_mask=ab, record_layers=(L,))
        for k in range(i1 - i0):
            gi = i0 + k
            nv = int(am_all[gi].sum().item())
            st = min(int(args.skip_sink), nv)
            if nv <= st:
                continue
            if gi < n_tr_d:
                x_tr_l.append(ro["m_in"][L][k, st:nv].float().cpu())
            elif gi < n_tr_d + n_va_d:
                x_va_l.append(ro["m_in"][L][k, st:nv].float().cpu())
            else:
                x_od_l.append(ro["m_in"][L][k, st:nv].float().cpu())
        del ro
    x_tr, x_va, x_od = torch.cat(x_tr_l, dim=0).to(dev), torch.cat(x_va_l, dim=0).to(dev), torch.cat(x_od_l, dim=0).to(dev)
    del x_tr_l, x_va_l, x_od_l

    is_rd = torch.zeros((Bp, Tp), dtype=torch.bool)
    for i, (s, pr) in enumerate(zip(p_toks, probes)):
        if pr["axis"] != "trivia_trap":
            is_rd[i, len(s) - 1] = True
    ro_p = engine.forward_with_editor(ids_p, attention_mask=am_p, record_layers=(L,))
    x_rd = ro_p["m_in"][L][is_rd].float().to(dev)
    del ro_p

    chunks_L = _dequant_chunks(engine.moe_nf4[L], dev)
    rw_L = engine.layers[L].mlp.gate.weight
    rw_f = rw_L.float()
    mu_L, S_half_L = build_river_geometry(x_tr)

    p2_res: Dict[str, Any] = {}
    for mode_nm, is_soft in (("Soft_T0.50", True), ("Raw_Top8", False)):
        if is_soft:
            tfn = lambda xi: eval_chunks_mode(chunks_L, xi, rw_L, "soft", 0.50, None, scs_ora[L])
            p_raw_fn = lambda xi: F.softmax(F.linear(xi, rw_f) / 0.50, dim=-1)
        else:
            tfn = lambda xi: eval_chunks_mode(chunks_L, xi, rw_L, "top8", 1.0, None, 1.0)
            p_raw_fn = lambda xi: router_top8_probs(xi, rw_f)
        y_tr, y_va, y_od, y_rd = tfn(x_tr), tfn(x_va), tfn(x_od), tfn(x_rd)
        p_tr = p_raw_fn(x_tr)
        inv_r = 1.0 / float(p_tr.pow(2).mean().sqrt().clamp_min(1e-6).item())
        mk_p = lambda xi, _pf=p_raw_fn, _iv=inv_r: _pf(xi) * _iv
        pr_tr, pr_va, pr_od, pr_rd = mk_p(x_tr), mk_p(x_va), mk_p(x_od), mk_p(x_rd)

        def _st(sw: int, _mk=mk_p, _tf=tfn) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            xe = draw_weight_anchored_river_batch(x_tr, mu_L, S_half_L, n_local=32768, n_global=8192, sigma_local=0.25, seed=49000 + sw)
            return xe, _mk(xe), _tf(xe)

        print(f"\n  --- L15 TARGET = {mode_nm} (`M = 6,656` Parity!) ---", flush=True)
        M_tot = 6656
        G0, U0, R0 = select_top_swiglu_full256_init(chunks_L, x_tr[:4096], p_tr[:4096], M=M_tot, mirror_cap=0.0)
        R0 = R0 * (1.0 / inv_r)

        def _log(nm: str, dt_s: float, po: torch.Tensor, prd: torch.Tensor) -> None:
            mo = eval_field_metrics(y_od, po)
            mrd = eval_centered_metrics(y_rd, prd)
            p2_res[f"{mode_nm}_{nm}"] = {
                "time_s": round(dt_s, 1),
                "cal_ood_r2": round(float(mo["r2"]), 4), "cal_ood_cos": round(float(mo["cos"]), 4),
                "reas_dec_r2": mrd["r2"], "reas_dec_dCos": mrd["cos_delta"],
            }
            print(
                f"    [{nm:34s} ({dt_s:4.1f}s)] CalOOD={mo['r2']:.4f} (cos={mo['cos']:.4f}) | "
                f"ReasDec(R2={mrd['r2']:.4f}, dCos={mrd['cos_delta']:.4f})",
                flush=True,
            )

        # C0: Baseline UniSwiGLU
        tc = time.time()
        f0 = fit_uniswiglu_fast_tc(x_tr, pr_tr, y_tr, x_va, pr_va, y_va, G0.clone(), U0.clone(), R0.clone(), mirror_cap=0.0, n_sweeps=5, n_cg=6, extra_batch_fn=_st, chunk_n=8192)
        _log("C0_UniSwiGLU_M6656", time.time() - tc,
             _eval_uniswiglu_chunks(x_od, pr_od, f0["G"], f0["U"], f0["R"], f0["D_mat"], f0["w0"], mirror_cap=0.0),
             _eval_uniswiglu_chunks(x_rd, pr_rd, f0["G"], f0["U"], f0["R"], f0["D_mat"], f0["w0"], mirror_cap=0.0))

        # C1: Router-Threshold-Modulated UniSwiGLU (`SiLU(G x + (R_g p)*rms(x))`, `no_dc==0.0`!)
        tc = time.time()
        f1 = fit_router_thresh_refinement(x_tr, pr_tr, y_tr, x_va, pr_va, y_va, f0, mirror_cap=0.0, n_sweeps=3, n_cg=6, extra_batch_fn=_st, chunk_n=8192)
        _log("C1_RouterThresh_SiLU(Gx+Rg*p*rms)", time.time() - tc,
             eval_router_thresh_uniswiglu(x_od, pr_od, f1["G"], f1["U"], f1["R"], f1["R_g"], f1["D_mat"], f1["w0"], mirror_cap=0.0),
             eval_router_thresh_uniswiglu(x_rd, pr_rd, f1["G"], f1["U"], f1["R"], f1["R_g"], f1["D_mat"], f1["w0"], mirror_cap=0.0))
        del f0, f1
        torch.cuda.empty_cache()

        # C2: Compositional Depth-2 UniSwiGLU (`h1 = x + alpha*f1(x,p)` -> `y = f1(x,p) + f2(h1,p)`, `3328+3328=6656` SAME exact params!)
        tc = time.time()
        M1 = M_tot // 2
        f2a = fit_uniswiglu_fast_tc(x_tr, pr_tr, y_tr, x_va, pr_va, y_va, G0[:M1].clone(), U0[:M1].clone(), R0[:M1].clone(), mirror_cap=0.0, n_sweeps=5, n_cg=6, extra_batch_fn=_st, chunk_n=8192)
        y1_tr = _eval_uniswiglu_chunks(x_tr, pr_tr, f2a["G"], f2a["U"], f2a["R"], f2a["D_mat"], f2a["w0"], mirror_cap=0.0)
        y1_va = _eval_uniswiglu_chunks(x_va, pr_va, f2a["G"], f2a["U"], f2a["R"], f2a["D_mat"], f2a["w0"], mirror_cap=0.0)
        y1_od = _eval_uniswiglu_chunks(x_od, pr_od, f2a["G"], f2a["U"], f2a["R"], f2a["D_mat"], f2a["w0"], mirror_cap=0.0)
        y1_rd = _eval_uniswiglu_chunks(x_rd, pr_rd, f2a["G"], f2a["U"], f2a["R"], f2a["D_mat"], f2a["w0"], mirror_cap=0.0)
        # Scale `alpha` so `alpha * f1(x)` has ~0.5x RMS of `x` (rich nonlinear state deformation, strictly no_dc=0.0!)
        al_d2 = 0.5 * float(x_tr.pow(2).mean().sqrt().item() / max(y1_tr.pow(2).mean().sqrt().item(), 1e-6))
        h1_tr, h1_va, h1_od, h1_rd = x_tr + al_d2 * y1_tr, x_va + al_d2 * y1_va, x_od + al_d2 * y1_od, x_rd + al_d2 * y1_rd
        def _st_d2(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            xe, pe, ye = _st(sw + 20)
            y1e = _eval_uniswiglu_chunks(xe, pe, f2a["G"], f2a["U"], f2a["R"], f2a["D_mat"], f2a["w0"], mirror_cap=0.0)
            return xe + al_d2 * y1e, pe, ye - y1e
        f2b = fit_uniswiglu_fast_tc(h1_tr, pr_tr, y_tr - y1_tr, h1_va, pr_va, y_va - y1_va, G0[M1:].clone(), U0[M1:].clone(), R0[M1:].clone(), mirror_cap=0.0, n_sweeps=5, n_cg=6, extra_batch_fn=_st_d2, chunk_n=8192)
        _log("C2_Compositional_Depth2_3328x2", time.time() - tc,
             y1_od + _eval_uniswiglu_chunks(h1_od, pr_od, f2b["G"], f2b["U"], f2b["R"], f2b["D_mat"], f2b["w0"], mirror_cap=0.0),
             y1_rd + _eval_uniswiglu_chunks(h1_rd, pr_rd, f2b["G"], f2b["U"], f2b["R"], f2b["D_mat"], f2b["w0"], mirror_cap=0.0))
        del f2a, f2b, y1_tr, y1_va, y1_od, y1_rd, h1_tr, h1_va, h1_od, h1_rd
        torch.cuda.empty_cache()

        # C3: Cross-Expert Weight-Space Merged Init (`131,072 -> M=6,656` multi-expert merged anchors!)
        tc = time.time()
        Gm, Um, Rm = build_cross_expert_merged_init(chunks_L, x_tr[:4096], p_tr[:4096], S_half_L, M=M_tot, mirror_cap=0.0)
        Rm = Rm * (1.0 / inv_r)
        f3 = fit_uniswiglu_fast_tc(x_tr, pr_tr, y_tr, x_va, pr_va, y_va, Gm, Um, Rm, mirror_cap=0.0, n_sweeps=5, n_cg=6, extra_batch_fn=_st, chunk_n=8192)
        _log("C3_CrossExpert_MergedInit_M6656", time.time() - tc,
             _eval_uniswiglu_chunks(x_od, pr_od, f3["G"], f3["U"], f3["R"], f3["D_mat"], f3["w0"], mirror_cap=0.0),
             _eval_uniswiglu_chunks(x_rd, pr_rd, f3["G"], f3["U"], f3["R"], f3["D_mat"], f3["w0"], mirror_cap=0.0))
        del f3, Gm, Um, Rm, G0, U0, R0, y_tr, y_va, y_od, y_rd, p_tr
        torch.cuda.empty_cache()

    payload = {
        "phase": "iter49_oracle_4room_zo34_and_10kx_cores_xray",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "part1_oracle_probe": s_ora,
        "part1_oracle_4room": ora_4room,
        "part1b_hyb34_47_4room": hyb_4room,
        "part2_10kx_cores": p2_res,
    }
    out_p = out_dir / "iter49_oracle_4room_zo34_and_10kx_cores_xray.json"
    _atomic_json_save(payload, out_p)
    print(f"\n[iter49] COMPLETE in {(time.time()-t0)/60.0:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
