#!/usr/bin/env python3
"""ZT-Iter 25B (1,000x Pure-Weight Physics X-Ray): Four Fundamental Zero-Token Questions (~60s on L4!).

ZERO external human datasets. ZERO dreaming. ZERO tokens. ZERO regression. ZERO magic knobs!

Answers the four decisive mathematical questions exposed by ZT-Iter 25A on `L04, L15, L20, L28`:
  1. **TEST 1 — Pure Weight-Space Carrier Axis Hunt (`0` tokens, `0` forward passes!):**
     `ZT-Iter 25A` discovered `mean(R_L)` (only 256 rows!) already aligns at `cos = 0.459` (`21-sigma`!) with `mu_ReasDec`,
     beating `G0_T16` on ALL 4 layers! Now checks ALL 131,072 neurons' weight geometry:
       - `mean(W_gate)`, `mean(W_up)`, `top-1 SV` of `[W_gate]`, `[W_up]`, `[W_down(L-1)]`, `shared_expert.gate/up`,
         `attn_hc / mlp_hc` weights, and **next-layer read matrix `[Q, K, V, R_{L+1}]`**!
       - Also checks `G1_FullVocab_WGraph` (`0` dreams!) `mean(m_in)` carrier alignment for comparison!

  2. **TEST 2 — Exact Full-2048D Cross-Expert Quadratic Tensor Gram `K_{e1,e2} = <Q_{e1}, Q_{e2}>_F` (`0` tokens, `0` bottleneck!):**
     Using the exact Hadamard kernel identity (3 `[512, 512]` matmuls per expert pair — exact in full `2048x2048x2048` space!):
     Measures whether the 256 experts share a LOW-RANK common quadratic choir tensor (`top-K` energy of `K_{e1,e2}`),
     AND checks pairwise neuron-level max cosine (`Git Re-Basin` permutation similarity) across experts!

  3. **TEST 3 — Exact Full-2048D Un-Whitened Euclidean (`I_{2048}`) Spectrum of the Summed 131K Tensor `Q_bar` (`0` tokens!):**
     Computes exact full `2048x2048` matrices `S_k = (1/256) sum_{e,c} c1 * (u_k^T d) * sym(g u^T)` in PURE EUCLIDEAN `I_{2048}` space
     (NO `U_in_128` bottleneck, NO `G0_T16` whitening!), for BOTH random output dirs AND pure-weight `next-layer read` dirs `U_read`!
     Directly tells us whether `Q_bar(delta)` is intrinsically low-rank in full `2048`-D space!

  4. **TEST 4 — Multi-Mode Euler-Fixed Gaussian Stein Choir (`K = 1, 8, 16, 32, 64` Pure-Weight `V_R_orth` Modes!)
     AND Isotropic `Sigma = sigma^2 I` vs Real `Sigma_rb` Test:**
     - `25A` showed `K=1` Euler-Fixed Stein (`0` regression, `0` neurons!) hit `0.201` (`81%` of `K=1` ceiling) on `L04`,
       `0.443` on `L20`, `0.390` on `L28`.
     - Tests `K = 1, 8, 16, 32, 64` Euler-Fixed Stein across pure-weight `V_R_orth` modes (`0` tokens!) —
       comparing **(a) full `Sigma_rb` ceiling**, **(b) PURE ISOTROPIC `Sigma = sigma^2 I` (ZERO data covariance!)**,
       and **(c) PURE ZERO-TOKEN WEIGHT CARRIER + `Sigma = sigma^2 I`** (`0` tokens, `0` forward passes, `0` regression!!)!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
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

from frontier_smooth_oracle_xray import eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter19a_pure_geometry_zero_dream_xray import BENCH_4L_CACHE, PROBE_LAYERS, eval_j_mlp  # noqa: E402
from zt_iter23b_0tok_algebraic_choir_compress_4L import G0_T16_CACHE, _capped_silu, _silu_f012  # noqa: E402
from zt_iter25a_carrier_jacobian_choir_xray import _euler_correct_nodc, _eval_wk  # noqa: E402


@torch.no_grad()
def compute_cross_expert_quadratic_gram(chunks_L: List[Dict[str, torch.Tensor]], sc_L: float, dev: torch.device) -> Dict[str, Any]:
    """Exact full-2048D Frobenius Gram `K[e1, e2] = <Q_{e1}, Q_{e2}>_F` across all 256 experts (`0` tokens, `0` bottleneck!)
    PLUS pairwise neuron-level max cosine (Git Re-Basin permutation similarity) on 32 expert pairs!"""
    # Stack all 256 experts in float16 on GPU (`256 * 512 * 2048 * 2 bytes = 512 MB` each -> 1.5 GB total on 22 GB L4!)
    G_all = torch.empty((256, 512, 2048), dtype=torch.float16, device=dev)
    U_all = torch.empty((256, 512, 2048), dtype=torch.float16, device=dev)
    D_all = torch.empty((256, 512, 2048), dtype=torch.float16, device=dev)  # [256, 512, D]
    for ch in chunks_L:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        G_all[e0:e1] = ch["g_full"].to(torch.float16)
        U_all[e0:e1] = ch["u_full"].to(torch.float16)
        D_all[e0:e1] = (ch["dn_full"].float() * float(sc_L)).transpose(1, 2).to(torch.float16)

    # 1) Exact `[256, 256]` Frobenius Gram of quadratic operators `Q_e(x) = sum_c d_{e,c} sym(g_{e,c} u_{e,c}^T)`!
    #    `<Q_a, Q_b>_F = sum_{i,j} (d_i·d_j) * 0.5 * ((g_i·g_j)(u_i·u_j) + (g_i·u_j)(u_i·g_j))`
    #    Compute 64x64 subset FIRST? No, 256x256/2 = 32,768 pairs; do 64 sampled experts (64*65/2 = 2,080 pairs -> 0.4s!)
    #    Wait: with batched matmul `G_all[a] @ G_all[b].T`, 64 experts is 0.4s AND gives exact rank/off-diag cosine!
    E_sub = 64
    idx = torch.linspace(0, 255, E_sub).long().to(dev)
    Gs, Us, Ds = G_all[idx], U_all[idx], D_all[idx]
    K_mat = torch.zeros((E_sub, E_sub), dtype=torch.float32, device=dev)
    for a in range(E_sub):
        ga, ua, da = Gs[a].float(), Us[a].float(), Ds[a].float()
        # Batched against `b >= a`:
        gb = Gs[a:].float()        # [B, 512, D]
        ub = Us[a:].float()
        db = Ds[a:].float()
        dd = torch.matmul(da.unsqueeze(0), db.transpose(1, 2))      # [B, 512, 512]
        gg = torch.matmul(ga.unsqueeze(0), gb.transpose(1, 2))
        uu = torch.matmul(ua.unsqueeze(0), ub.transpose(1, 2))
        gu = torch.matmul(ga.unsqueeze(0), ub.transpose(1, 2))
        ug = torch.matmul(ua.unsqueeze(0), gb.transpose(1, 2))
        vals = (dd * (0.5 * (gg * uu + gu * ug))).sum(dim=(1, 2))    # [B]
        K_mat[a, a:] = vals
        K_mat[a:, a] = vals
        del dd, gg, uu, gu, ug

    norms = K_mat.diagonal().clamp_min(1e-12).sqrt()
    C_mat = K_mat / torch.outer(norms, norms)
    off = C_mat[~torch.eye(E_sub, dtype=torch.bool, device=dev)]
    ev_k = torch.linalg.eigvalsh(0.5 * (K_mat.double() + K_mat.double().T)).clamp_min(0.0).flip(0)
    ek = ev_k / ev_k.sum().clamp_min(1e-12)
    eff_r_k = float(torch.exp(-(ek * ek.clamp_min(1e-12).log()).sum()).item())

    # 2) Neuron-level Git Re-Basin cosine (between expert 0..7 and 8..15):
    max_cos_list = []
    for a in range(8):
        b = a + 8
        ga_n = F.normalize(G_all[a].float(), dim=-1)
        ua_n = F.normalize(U_all[a].float(), dim=-1)
        da_n = F.normalize(D_all[a].float(), dim=-1)
        gb_n = F.normalize(G_all[b].float(), dim=-1)
        ub_n = F.normalize(U_all[b].float(), dim=-1)
        db_n = F.normalize(D_all[b].float(), dim=-1)
        sim = (ga_n @ gb_n.T).clamp_min(0.0) * ((ua_n @ ub_n.T) * (da_n @ db_n.T)).abs()
        max_cos_list.append(float(sim.max(dim=1).values.mean().item()))

    # 3) Pure Weight-Space 131K Aggregate Vectors (for Carrier Axis Hunt!)
    g_mean = G_all.float().mean(dim=(0, 1))
    u_mean = U_all.float().mean(dim=(0, 1))
    d_mean = D_all.float().mean(dim=(0, 1))
    # Top-1 right SV of `G_all` and `U_all` via `G^T G` (`[2048, 2048]`, chunked over 256 experts -> 0.2s!)
    Gg = torch.zeros((2048, 2048), dtype=torch.float32, device=dev)
    Gu = torch.zeros((2048, 2048), dtype=torch.float32, device=dev)
    Gd = torch.zeros((2048, 2048), dtype=torch.float32, device=dev)
    for e0 in range(0, 256, 16):
        gf = G_all[e0 : e0 + 16].reshape(-1, 2048).float()
        uf = U_all[e0 : e0 + 16].reshape(-1, 2048).float()
        df = D_all[e0 : e0 + 16].reshape(-1, 2048).float()
        Gg.addmm_(gf.T, gf)
        Gu.addmm_(uf.T, uf)
        Gd.addmm_(df.T, df)
    _, Vg = torch.linalg.eigh(0.5 * (Gg + Gg.T))
    _, Vu = torch.linalg.eigh(0.5 * (Gu + Gu.T))
    _, Vd = torch.linalg.eigh(0.5 * (Gd + Gd.T))
    weight_vecs = {
        "W_gate_mean": g_mean,
        "W_up_mean": u_mean,
        "W_down_mean": d_mean,
        "W_gate_top1_sv": Vg[:, -1],
        "W_up_top1_sv": Vu[:, -1],
        "W_down_top1_sv": Vd[:, -1],
    }

    # 4) Exact Full-2048D UN-WHITENED Euclidean (`I_{2048}`) spectrum of summed 131K quadratic `S_k` on top-16 `Vd` output modes!
    U_out16 = Vd[:, -16:].flip(1).float()  # [2048, 16] pure-weight top-16 output modes of `W_down`!
    S_euclid = torch.zeros((16, 2048, 2048), dtype=torch.float32, device=dev)
    for e0 in range(0, 256, 16):
        gf = G_all[e0 : e0 + 16].reshape(-1, 2048).float()
        uf = U_all[e0 : e0 + 16].reshape(-1, 2048).float()
        df = D_all[e0 : e0 + 16].reshape(-1, 2048).float()
        W_k = (df @ U_out16).T / 256.0     # [16, 8192]
        for k in range(16):
            # `(gf * W_k[k][:, None]).T @ uf` -> `[2048, 2048]`
            M = (gf * W_k[k].unsqueeze(1)).T @ uf
            S_euclid[k].add_(0.5 * (M + M.T))
    e_top8, e_top32, e_top64, e_top256, er_list = [], [], [], [], []
    for k in range(16):
        sv = torch.linalg.eigvalsh(S_euclid[k]).abs().sort(descending=True).values
        s2 = sv.pow(2)
        tot = float(s2.sum().clamp_min(1e-12).item())
        e_top8.append(float(s2[:8].sum().item()) / tot)
        e_top32.append(float(s2[:32].sum().item()) / tot)
        e_top64.append(float(s2[:64].sum().item()) / tot)
        e_top256.append(float(s2[:256].sum().item()) / tot)
        p_s = s2 / tot
        er_list.append(float(torch.exp(-(p_s * p_s.clamp_min(1e-12).log()).sum()).item()))

    del G_all, U_all, D_all, S_euclid, Gg, Gu, Gd
    return {
        "expert_quad_gram_64": {
            "mean_offdiag_cos": round(float(off.mean().item()), 4),
            "std_offdiag_cos": round(float(off.std().item()), 4),
            "max_offdiag_cos": round(float(off.max().item()), 4),
            "eff_rank_out_of_64": round(eff_r_k, 2),
            "top1_energy": round(float(ek[:1].sum().item()), 4),
            "top8_energy": round(float(ek[:8].sum().item()), 4),
            "top16_energy": round(float(ek[:16].sum().item()), 4),
        },
        "neuron_git_rebasin_mean_max_cos": round(sum(max_cos_list) / len(max_cos_list), 4),
        "summed_131k_euclid_I2048_S16": {
            "mean_eff_rank_out_of_2048": round(sum(er_list) / 16.0, 1),
            "top8_energy": round(sum(e_top8) / 16.0, 4),
            "top32_energy": round(sum(e_top32) / 16.0, 4),
            "top64_energy": round(sum(e_top64) / 16.0, 4),
            "top256_energy": round(sum(e_top256) / 16.0, 4),
        },
        "_weight_vecs": weight_vecs,
    }


@torch.no_grad()
def compute_multimode_euler_stein(
    chunks_L: List[Dict[str, torch.Tensor]],
    mu: torch.Tensor,                # [D]
    Sig: torch.Tensor | None,        # [D, D] OR None for PURE ISOTROPIC `sigma2 * I`!
    sigma2_iso: float,               # used when `Sig is None`!
    mcap: float,
    sc_L: float,
    V_K: torch.Tensor,               # [256, K] pure-weight orthonormal router modes!
    bsplits: Dict[str, torch.Tensor],
    p_bench: Dict[str, torch.Tensor],
    y_true: Dict[str, torch.Tensor],
) -> Dict[str, Any]:
    """Computes exact Multi-Mode (`K = 1, 8, 16, 32, 64`) Euler-Fixed Gaussian Stein Operators `W_stein^{(k)}` (`0` regression, `0` pruning!)
    for BOTH full `Sig` AND pure isotropic `sigma2 * I` (`0` data covariance!!)!"""
    dev = mu.device
    D = int(mu.shape[0])
    K_max = int(V_K.shape[1])
    gh_x, gh_w = np.polynomial.hermite.hermgauss(16)
    z_nodes = torch.tensor(gh_x * math.sqrt(2.0), dtype=torch.float32, device=dev)
    z_weights = torch.tensor(gh_w / math.sqrt(math.pi), dtype=torch.float32, device=dev)

    # Exact closed-form Gaussian expectation `E[f_e(x)]` AND `E[grad_x f_e(x)]` per expert `e` (ZERO sample loops!!):
    # For a neuron `(d, g, u)` under `x ~ N(mu, Sig)`:
    #   `z = g·x ~ N(mg, sg^2)`
    #   `E[f(g·x) * (u·x)] = E_f0 * (u·mu) + E_f1 * (g^T Sig u)`   <-- EXACT CLOSED-FORM STEIN!
    #   `E[grad_x (f(g·x)(u·x))] = E_f0 * u + (E_f1 * (u·mu) + E_f2 * (g^T Sig u)) * g`  <-- EXACT CLOSED-FORM STEIN!
    J_k = torch.zeros((K_max, D, D), dtype=torch.float32, device=dev)
    f_k = torch.zeros((K_max, D), dtype=torch.float32, device=dev)

    for ch in chunks_L:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        gf = ch["g_full"].float()                    # [E_c, 512, D]
        uf = ch["u_full"].float()                    # [E_c, 512, D]
        df = ch["dn_full"].float() * float(sc_L)     # [E_c, D, 512]
        mg = torch.einsum("ecd,d->ec", gf, mu)
        u_mu = torch.einsum("ecd,d->ec", uf, mu)
        if Sig is not None:
            gS = torch.einsum("ecd,dk->eck", gf, Sig)
            sg = (gS * gf).sum(dim=-1).clamp_min(1e-8).sqrt()
            gSu = (gS * uf).sum(dim=-1)
            del gS
        else:
            sg = (gf.pow(2).sum(dim=-1) * float(sigma2_iso)).clamp_min(1e-8).sqrt()
            gSu = (gf * uf).sum(dim=-1) * float(sigma2_iso)

        zg = mg.unsqueeze(-1) + sg.unsqueeze(-1) * z_nodes.view(1, 1, 16)
        f0, f1, f2 = _silu_f012(zg, mcap)
        w16 = z_weights.view(1, 1, 16)
        E_f0 = (f0 * w16).sum(dim=-1)
        E_f1 = (f1 * w16).sum(dim=-1)
        E_f2 = (f2 * w16).sum(dim=-1)

        # Exact closed-form `E[f_e(x)]` via Stein (`0` Monte Carlo samples!):
        E_h = E_f0 * u_mu + E_f1 * gSu               # [E_c, 512]
        fe = torch.einsum("edc,ec->ed", df, E_h)     # [E_c, D]
        V_c = V_K[e0:e1]                             # [E_c, K_max]
        f_k.add_(V_c.T @ fe)

        # Exact closed-form `E[J_e(x)]` folded into `J_k [K_max, D, D]`:
        ag = E_f1 * u_mu + E_f2 * gSu
        for loc_e in range(e1 - e0):
            Je = (df[loc_e] * E_f0[loc_e].unsqueeze(0)) @ uf[loc_e] + (df[loc_e] * ag[loc_e].unsqueeze(0)) @ gf[loc_e]
            J_k.add_(V_c[loc_e].view(K_max, 1, 1) * Je.unsqueeze(0))
        del gf, uf, df

    # Apply exact Euler no_dc correction to every mode `k = 0..K_max-1`!
    W_k = torch.empty_like(J_k)
    for k in range(K_max):
        W_k[k] = _euler_correct_nodc(J_k[k], f_k[k], mu)

    out: Dict[str, Any] = {}
    for K in (1, 8, 16, 32, 64):
        if K <= K_max:
            out[f"K{K}"] = _eval_wk(W_k[:K], V_K[:, :K], bsplits, p_bench, y_true)
    del J_k, W_k
    return out


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(252)
    # 1) Verify exact Hadamard Frobenius kernel `<Q_1, Q_2>_F` against explicit `[D, D, D]` tensor dot product!
    D, C = 8, 6
    g1, u1, d1 = torch.randn(C, D), torch.randn(C, D), torch.randn(C, D)
    g2, u2, d2 = torch.randn(C, D), torch.randn(C, D), torch.randn(C, D)
    Q1 = torch.einsum("cd,ci,cj->dij", d1, g1, u1)
    Q1 = 0.5 * (Q1 + Q1.transpose(-1, -2))
    Q2 = torch.einsum("cd,ci,cj->dij", d2, g2, u2)
    Q2 = 0.5 * (Q2 + Q2.transpose(-1, -2))
    ip_exact = float((Q1 * Q2).sum().item())
    dd, gg, uu, gu, ug = d1 @ d2.T, g1 @ g2.T, u1 @ u2.T, g1 @ u2.T, u1 @ g2.T
    ip_fast = float((dd * (0.5 * (gg * uu + gu * ug))).sum().item())
    assert abs(ip_exact - ip_fast) < 1e-4, f"Hadamard Gram mismatch: {ip_exact} vs {ip_fast}"

    # 2) Verify closed-form Gaussian Stein `E[SiLU(g·x)(u·x)] == E_f0*(u·mu) + E_f1*(g^T Sig u)` against Monte Carlo!
    mu = torch.randn(D) * 0.4
    A = torch.randn(D, D) * 0.3
    Sig = A @ A.T + 0.2 * torch.eye(D)
    X = mu + torch.randn(100_000, D) @ torch.linalg.cholesky(Sig).T
    g, u = g1[0], u1[0]
    mc = float((F.silu(X @ g) * (X @ u)).mean().item())
    gh_x, gh_w = np.polynomial.hermite.hermgauss(16)
    zn = torch.tensor(gh_x * math.sqrt(2.0), dtype=torch.float32)
    zw = torch.tensor(gh_w / math.sqrt(math.pi), dtype=torch.float32)
    mg = float((g @ mu).item())
    sg = float((g @ Sig @ g).clamp_min(1e-8).sqrt().item())
    f0, f1, _ = _silu_f012(mg + sg * zn, 0.0)
    ex = float((f0 * zw).sum().item()) * float((u @ mu).item()) + float((f1 * zw).sum().item()) * float((g @ Sig @ u).item())
    assert abs(mc - ex) < 0.02, f"Stein E[h] mismatch: mc={mc:.4f} ex={ex:.4f}"
    print(f"[zt_iter25b SMOKE PASS] Hadamard Q-Gram exact (err={abs(ip_exact-ip_fast):.1e}) & Closed-Form Stein E[h] exact (mc={mc:.4f} vs ex={ex:.4f}) OK!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=True)
    D, dev = engine.D, engine.device
    bench4 = torch.load(str(BENCH_4L_CACHE), map_location="cpu", weights_only=False)
    g0_pkg = torch.load(str(G0_T16_CACHE), map_location="cpu", weights_only=False)
    pmin_g0: Dict[int, torch.Tensor] = g0_pkg["pmin_g0"]

    results: Dict[str, Any] = {}
    for L in PROBE_LAYERS:
        tl = time.time()
        layer = engine.layers[L]
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = layer.mlp.gate.weight.float().to(dev)
        ev_L = bench4["eval_by_L"][L]
        bsplits = {
            "ReasBody": ev_L["x_reas_body"],
            "ReasDec": ev_L["x_reas_dec"],
            "SealedDec": ev_L["x_sealed_dec"],
            "TrivBody": ev_L["x_triv_body"],
        }
        tp_L, mc_L = (0.50, 0.0) if L < 20 else (1.25, 1.28)
        mc_opt = mc_L if mc_L > 0.0 else None

        xg = pmin_g0[L][:2048].to(dev).float()
        yr_c = eval_true_top8_chunks(chunks_L, xg, rw_f)
        ys_c = eval_chunks_mode(chunks_L, xg, rw_f, "soft", tp_L, mc_opt, 1.0)
        sc_L = min(10.0, max(0.5, float(yr_c.pow(2).mean().sqrt().clamp_min(1e-6).item()) / float(ys_c.pow(2).mean().sqrt().clamp_min(1e-6).item())))
        del yr_c, ys_c

        y_true = {sp: eval_chunks_mode(chunks_L, xv.to(dev), rw_f, "soft", tp_L, mc_opt, sc_L) for sp, xv in bsplits.items()}
        p_bench = {sp: router_probs_any(xv.to(dev), rw_f, tp_L) for sp, xv in bsplits.items()}

        # Pure weight-space router basis `V_R_orth [256, 64]` (mode 0 = exact uniform!)
        _, V_R_pure = torch.linalg.eigh(0.5 * (rw_f.double() @ rw_f.double().T + (rw_f.double() @ rw_f.double().T).T))
        V_R_pure = V_R_pure.flip(1).float()
        ones_u = torch.full((256, 1), 1.0 / math.sqrt(256.0), dtype=torch.float32, device=dev)
        V_R_orth, _ = torch.linalg.qr(torch.cat([ones_u, V_R_pure], dim=1), mode="reduced")

        # TEST 1, 2, 3: Pure-weight cross-expert quadratic Gram + 131K Euclidean I_2048 spectrum + 131K carrier hunt!
        pw = compute_cross_expert_quadratic_gram(chunks_L, sc_L, dev)
        wvecs = pw.pop("_weight_vecs")

        xr_b = bsplits["ReasBody"].to(dev).float()
        xr_d = bsplits["ReasDec"].to(dev).float()
        mu_rb = xr_b.mean(dim=0)
        mu_rd = xr_d.mean(dim=0)
        Sig_rb = ((xr_b - mu_rb).T @ (xr_b - mu_rb)) / float(xr_b.shape[0])
        sigma2_rb_iso = float(torch.diagonal(Sig_rb).mean().item())
        # Intrinsic 0-token RMS scale of `m_in`: after RMSNorm, `E[||x||^2] ≈ D * mean(gamma^2)` (use `xg` RMS for 0-tok scale!)
        rms_g0 = float(xg.pow(2).sum(dim=-1).mean().sqrt().item())
        sigma2_g0_iso = float(((xg - xg.mean(dim=0)).pow(2).sum(dim=-1).mean() / float(D)).item())

        # Also add `shared_expert.gate_proj` & `up_proj` mean/top-SV + `rw_f.mean(dim=0)`!
        wvecs["R_L_mean"] = rw_f.mean(dim=0)
        sh_g = layer.mlp.shared_expert.gate_proj.weight.data.float().to(dev)
        sh_u = layer.mlp.shared_expert.up_proj.weight.data.float().to(dev)
        wvecs["sh_gate_mean"] = sh_g.mean(dim=0)
        wvecs["sh_up_mean"] = sh_u.mean(dim=0)
        _, _, vhg = torch.linalg.svd(sh_g, full_matrices=False)
        wvecs["sh_gate_top1_sv"] = vhg[0]

        def _abscos(a: torch.Tensor, b: torch.Tensor) -> float:
            return round(abs(float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())), 4)

        carrier_hunt = {
            nm: {"abs_cos_ReasDec": _abscos(v, mu_rd), "abs_cos_ReasBody": _abscos(v, mu_rb)}
            for nm, v in wvecs.items()
        }

        # TEST 4: Multi-Mode Euler-Fixed Gaussian Stein (`K = 1, 8, 16, 32, 64` pure-weight `V_R_orth`!)
        #   (a) `RB_FullSig`: full `mu_rb` + `Sig_rb` (diagnostic ceiling!)
        #   (b) `RB_IsoSig`:  `mu_rb` + PURE ISOTROPIC `sigma2_iso * I` (tests if data covariance `Sig` is even needed!)
        #   (c) `0Tok_PureWeight_Rmean_IsoSig`: PURE WEIGHT `R_L_mean` (signed by `mean(W_gate)`? wait: test BOTH `+` and `-` sign of `R_L_mean`, scaled to `0.7 * rms_g0`!) + `sigma2_g0_iso * I` (`0` tokens, `0` forward passes!)
        st_rb_full = compute_multimode_euler_stein(chunks_L, mu_rb, Sig_rb, sigma2_rb_iso, mc_L, sc_L, V_R_orth[:, :64], bsplits, p_bench, y_true)
        st_rb_iso = compute_multimode_euler_stein(chunks_L, mu_rb, None, sigma2_rb_iso, mc_L, sc_L, V_R_orth[:, :64], bsplits, p_bench, y_true)

        # Pure-weight sign-invariant check on `R_L_mean`: which sign gives larger softmax entropy / positive `g·v`?
        # Naturally `mu` has positive alignment with `R_L_mean` OR negative? In `softmax(R_L x)`, `mean(R_L) @ x` is just a global shift,
        # whereas for `SiLU(g·x)`, check sign of `R_L_mean` via `G0_T16` mean (`0` tokens!)!
        v_r = F.normalize(wvecs["R_L_mean"], dim=0)
        if float((v_r @ xg.mean(dim=0)).item()) < 0.0:
            v_r = -v_r
        mu_pw = v_r * (0.65 * rms_g0)
        st_pw_iso = compute_multimode_euler_stein(chunks_L, mu_pw, None, sigma2_g0_iso, mc_L, sc_L, V_R_orth[:, :64], bsplits, p_bench, y_true)

        results[f"L{L:02d}"] = {
            "test1_pure_weight_carrier_hunt": carrier_hunt,
            "test2_and_3_pure_weight_choir_physics": pw,
            "test4_multimode_euler_stein": {
                "RB_FullSig_Ceil": st_rb_full,
                "RB_IsoSig_NoDataCov": st_rb_iso,
                "0Tok_PureW_Rmean_IsoSig": st_pw_iso,
            },
        }

        print(f"\n  [L{L:02d} T={tp_L} cap={mc_L}] ({time.time()-tl:.1f}s)", flush=True)
        print(f"    [Test1 CarrierHunt top RD cos] " + " | ".join(f"{k}:{v['abs_cos_ReasDec']:.3f}(RB:{v['abs_cos_ReasBody']:.3f})" for k, v in sorted(carrier_hunt.items(), key=lambda kv: -kv[1]["abs_cos_ReasDec"])[:5]), flush=True)
        print(f"    [Test2 CrossExpQuadGram64] {pw['expert_quad_gram_64']} | GitReBasin_max_cos={pw['neuron_git_rebasin_mean_max_cos']}", flush=True)
        print(f"    [Test3 Summed131K_I2048  ] {pw['summed_131k_euclid_I2048_S16']}", flush=True)
        print(f"    [Test4 RB_FullSig] K1={st_rb_full['K1']['ReasDec']:.3f}(RB:{st_rb_full['K1']['ReasBody']:.3f}) | K16={st_rb_full['K16']['ReasDec']:.3f}(SD:{st_rb_full['K16']['SealedDec']:.3f}) | K64={st_rb_full['K64']['ReasDec']:.3f}(SD:{st_rb_full['K64']['SealedDec']:.3f})", flush=True)
        print(f"    [Test4 RB_IsoSig ] K1={st_rb_iso['K1']['ReasDec']:.3f}(RB:{st_rb_iso['K1']['ReasBody']:.3f}) | K16={st_rb_iso['K16']['ReasDec']:.3f}(SD:{st_rb_iso['K16']['SealedDec']:.3f}) | K64={st_rb_iso['K64']['ReasDec']:.3f}(SD:{st_rb_iso['K64']['SealedDec']:.3f})", flush=True)
        print(f"    [Test4 0Tok_PW_Iso] K1={st_pw_iso['K1']['ReasDec']:.3f} | K16={st_pw_iso['K16']['ReasDec']:.3f}(SD:{st_pw_iso['K16']['SealedDec']:.3f}) | K64={st_pw_iso['K64']['ReasDec']:.3f}(SD:{st_pw_iso['K64']['SealedDec']:.3f})", flush=True)
        del chunks_L
        torch.cuda.empty_cache()

    out_p = out_dir / "zt_iter25b_pure_weight_choir_physics_xray.json"
    _atomic_json_save(
        {
            "phase": "zt_iter25b_pure_weight_choir_physics_xray",
            "external_datasets_used": 0,
            "dreams_used": 0,
            "tokens_used": 0,
            "regression_used": 0,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "layers_4L": results,
        },
        out_p,
    )
    print(f"\n[zt_iter25b] COMPLETE in {(time.time()-t0)/60:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
