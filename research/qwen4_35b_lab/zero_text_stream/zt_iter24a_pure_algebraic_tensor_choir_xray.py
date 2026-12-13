#!/usr/bin/env python3
"""ZT-Iter 24A: Pure Algebraic `131K`-Summed Bilinear Choir Tensor + Wick/Isserlis `W_0^{odd}` X-Ray (~90s on L4!).

ZERO external human datasets. ZERO dreaming. ZERO tokens. ZERO regression. ZERO probe-tuned knobs!
Reads cached `/content/cache/zt_g0_t16_cache.pt` + `/content/cache/zt_fast_4L_bench.pt` directly (no 40L forward pass!).

Tests THREE decisive, mathematically derived questions on `L04, L15, L20, L28`:
  1. **DIAGNOSTIC 1 (Manifold & Router Anatomy of `G0_T16` vs Pure Weight-Space `R_L`):**
     - Measures exact subspace overlap, mean cosine, and active expert count `exp(H(p_bar))` of `G0_T16` vs `ReasDec`.
     - Tests **Pure Weight-Space Router SVD (`R_L R_L^T` and `R_L Sig_G0 R_L^T` — ZERO OOD attractor collapse!)**
       to see if pure weight-space router geometry fixes `L15`'s `top8 = 98.3%` collapse cleanly!

  2. **DIAGNOSTIC 2 (Exact Closed-Form Wick/Isserlis `W_0^{odd}` — NO Euler Factor-of-2 Blowup, NO `Sigma^{-1}`!):**
     - Splits `Full_S3_Deg2 = (c0 u·x + c2 (g·x)^2 u·x) [ODD] + c1 (g·x)(u·x) [EVEN]`.
     - Computes the EXACT Isserlis/Wick linear projection of the ODD-PARITY `131,072`-neuron cubic sum:
         `W_0^{Wick} = sum_{e,c} p_bar_e * d [ (c0 + c2*(g^T M2 g)) u^T + 2*c2*(g^T M2 u) g^T ]`
       (exact analytical cancellation of `Sigma^{-1}`, ZERO matrix inverse, ZERO ridge `lambda`, ZERO DC bias!).
     - Measures `Orth_Deg1_Quad + W_0^{Wick}` vs `Full_S3_Deg2 (97-99.9%)` on unseen `ReasBody, ReasDec, SealedDec, TrivBody`!

  3. **DIAGNOSTIC 3 (THE 1,000x TEST: Sum ALL `131,072` Neurons FIRST -> Compress the Summed Bilinear Tensor `T_L`!):**
     - Instead of pruning 96% of individual neurons (`M2/M4/M6` got `0.001-0.13`!), we SUM ALL `131,072` neurons'
       quadratic forms algebraically FIRST inside a compact Tucker subspace `(W_router [256, K], U_out [D, r_o], U_in [D, r_i])`:
         `C[k, a, i, j] = sum_{e,c} W_{e,k} * c1 * (u_out_a^T d) * sym((u_in_i^T g)(u_in_j^T u))`
       and evaluate the compressed `< 3B` Tucker tensor (`10M-35M` params/layer -> `0.4B-1.4B` across all 40L!)
       directly on strictly unseen `ReasDec` & `SealedDec`!
     - Compares **3 zero-token subspace sources** (`G0_T16`, **Pure Weight-Space `(R_L, W_read/W_emb)`**, and
       **Diagnostic Oracle Subspace** from `ReasBody` ONLY -> exact intrinsic low-rank compressibility ceiling of Qwen4's choir!).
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
from zt_iter23b_0tok_algebraic_choir_compress_4L import G0_T16_CACHE, _silu_f012  # noqa: E402


def _subspace_overlap(G1: torch.Tensor, G2: torch.Tensor, k: int) -> float:
    _, V1 = torch.linalg.eigh(0.5 * (G1.double() + G1.double().T))
    _, V2 = torch.linalg.eigh(0.5 * (G2.double() + G2.double().T))
    U1 = V1[:, -k:]
    U2 = V2[:, -k:]
    return float((U1.T @ U2).pow(2).sum().item()) / float(k)


def _top_eigs(G: torch.Tensor, r: int) -> torch.Tensor:
    _, V = torch.linalg.eigh(0.5 * (G.double() + G.double().T))
    return V[:, -r:].flip(1).float()  # [D, r] orthonormal columns


@torch.no_grad()
def eval_tucker_bilinear_choir(
    chunks_L: List[Dict[str, torch.Tensor]],
    c1_all: torch.Tensor,           # [256, 512]
    sc_L: float,
    U_in: torch.Tensor,             # [D, r_i] orthonormal
    U_out: torch.Tensor,            # [D, r_o] orthonormal
    R_enc: torch.Tensor,            # [256, K] maps p(x) -> alpha(x) = p(x) @ R_enc
    W_dec: torch.Tensor,            # [256, K] combines experts: C[k] = sum_e W_dec[e, k] * Q_e
    bench_splits: Dict[str, torch.Tensor],
    p_bench: Dict[str, torch.Tensor],
    y_true: Dict[str, torch.Tensor],
    W0_add: torch.Tensor | None = None,
) -> Dict[str, Any]:
    """Exact algebraic summation of ALL 131,072 neurons into Tucker core `C [K, r_o, r_i, r_i]` — ZERO pruning, ZERO regression!"""
    dev = U_in.device
    K = int(W_dec.shape[1])
    r_o = int(U_out.shape[1])
    r_i = int(U_in.shape[1])

    # Accumulate `C [K, r_o, r_i, r_i]` directly from ALL 131,072 neurons!
    # Memory check: K=16, r_o=128, r_i=128 -> 33.5M floats = 134 MB! Super light on 22 GiB L4!
    C = torch.zeros((K, r_o, r_i, r_i), dtype=torch.float32, device=dev)
    for ch in chunks_L:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        gf = ch["g_full"].float()                    # [E_c, 512, D]
        uf = ch["u_full"].float()                    # [E_c, 512, D]
        df = ch["dn_full"].float() * float(sc_L)     # [E_c, D, 512]
        c1 = c1_all[e0:e1]                           # [E_c, 512]

        # Project into `(U_in, U_out)`:
        # `gp [E_c, 512, r_i]`, `up [E_c, 512, r_i]`, `dp [E_c, r_o, 512]`
        gp = torch.matmul(gf, U_in)
        up = torch.matmul(uf, U_in)
        dp = torch.einsum("edc,da->eac", df, U_out) * c1.unsqueeze(1)  # [E_c, r_o, 512]

        # First sum over `c=512` per expert -> `Q_e [E_c, r_o, r_i, r_i]`?
        # Even faster & lower memory: fold `W_dec[e0:e1, :]` (`[E_c, K]`) FIRST!
        # `dp_k[k, a, e, c] = W_dec[e, k] * dp[e, a, c]`; reshape `(e, c)` -> `N_c = E_c * 512`!
        gp_f = gp.reshape(-1, r_i)                   # [N_c, r_i]
        up_f = up.reshape(-1, r_i)                   # [N_c, r_i]
        # Pairwise outer product per neuron? `[N_c, r_i, r_i]` is too big if `N_c = 16384`.
        # Instead contract `e` -> `k` in small `k` chunks or compute `B_e[e, a, i, j]` expert-by-expert (`E_c <= 32`)!
        # Wait: `gp[e]` is `[512, r_i]`, `dp[e]` is `[r_o, 512]` -> `(dp[e] * gp[e]^T) @ up[e]`?
        # Loop over `loc_e` in chunk (`E_c` experts, 256 total): for each expert `e`:
        # `dp_e [r_o, 512]`, `gp_e [512, r_i]`, `up_e [512, r_i]`:
        # `Q_e [r_o, r_i, r_i] = einsum("ac,ci,cj->aij", dp_e, gp_e, up_e)` -> ONLY `[128, 128, 128]` = 8 MB!
        w_chunk = W_dec[e0:e1]                       # [E_c, K]
        for loc_e in range(e1 - e0):
            # Symmetrized `[r_o, r_i, r_i]`
            Qe = torch.einsum("ac,ci,cj->aij", dp[loc_e], gp[loc_e], up[loc_e])
            Qe = 0.5 * (Qe + Qe.transpose(-1, -2))
            # Add `w_chunk[loc_e, k] * Qe` to `C[k]`
            C.add_(w_chunk[loc_e].view(K, 1, 1, 1) * Qe.unsqueeze(0))
        del gf, uf, df, gp, up, dp

    # Evaluate on unseen bench splits!
    # For input `x [N, D]`: `z = x @ U_in [N, r_i]`, `alpha = p(x) @ R_enc [N, K]`
    # `y_sub[n, a] = sum_{k, i, j} alpha[n, k] * C[k, a, i, j] * z[n, i] * z[n, j]`
    # Compute efficiently: `Cz[n, k, a, j]`? Better: `ZZ[n, i, j] = z[n,i]*z[n,j]` -> flatten `(i,j)` to `r_i*r_i`:
    # `C_mat [K*r_o, r_i*r_i]` -> `out_ka = (ZZ @ C_mat.T).view(N, K, r_o)` -> `y_sub = einsum("nk,nka->na", alpha, out_ka)`!
    C_mat = C.reshape(K * r_o, r_i * r_i)
    r2_no_w0: Dict[str, float] = {}
    r2_with_w0: Dict[str, float] = {}
    for sp, xv_cpu in bench_splits.items():
        xv = xv_cpu.to(dev).float()
        N_sp = int(xv.shape[0])
        z = xv @ U_in                                # [N, r_i]
        alpha = p_bench[sp] @ R_enc                  # [N, K]
        y_sub = torch.empty((N_sp, r_o), dtype=torch.float32, device=dev)
        for i0 in range(0, N_sp, 128):
            i1 = min(i0 + 128, N_sp)
            zb = z[i0:i1]
            zz = (zb.unsqueeze(2) * zb.unsqueeze(1)).reshape(i1 - i0, r_i * r_i)  # [b, r_i^2]
            out_ka = (zz @ C_mat.T).view(i1 - i0, K, r_o)
            y_sub[i0:i1] = torch.einsum("nk,nka->na", alpha[i0:i1], out_ka)
        yp = y_sub @ U_out.T
        r2_no_w0[sp] = eval_j_mlp(yp, y_true[sp])
        if W0_add is not None:
            r2_with_w0[sp] = eval_j_mlp(yp + xv @ W0_add.T, y_true[sp])

    # Honest symmetric parameter count (upper triangle of `[r_i, r_i]` + bases `U_in, U_out, R_enc`):
    core_params = K * r_o * (r_i * (r_i + 1) // 2)
    basis_params = 2048 * (r_i + r_o) + 256 * K
    tot_M = (core_params + basis_params) / 1e6
    del C, C_mat
    return {
        "shape": f"K{K}_ro{r_o}_ri{r_i}",
        "params_M_per_layer": round(tot_M, 2),
        "params_B_40L": round(tot_M * 40.0 / 1000.0, 3),
        "r2_quad_only": r2_no_w0,
        "r2_quad_plus_W0Wick": r2_with_w0 if W0_add is not None else {},
    }


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(24)
    # 1) Verify exact Isserlis/Wick closed-form linear projection of cubic `(g·x)^2 (u·x)` on centered Gaussian `x ~ N(0, Sig)`!
    D = 12
    A = torch.randn(D, D) * 0.4
    Sig = A @ A.T + 0.5 * torch.eye(D)
    L_s = torch.linalg.cholesky(Sig)
    N = 120_000
    X = torch.randn(N, D) @ L_s.T
    g = torch.randn(D) * 0.5
    u = torch.randn(D) * 0.5
    y = ((X @ g).pow(2)) * (X @ u)
    # Empirical exact OLS `w_ols = (X^T X)^{-1} X^T y`
    w_ols = torch.linalg.solve(X.T @ X, X.T @ y)
    # Analytic Wick/Isserlis formula: `w_wick = (g^T Sig g) u + 2 (g^T Sig u) g` (ZERO matrix inverse!)
    gSg = float((g @ Sig @ g).item())
    gSu = float((g @ Sig @ u).item())
    w_wick = gSg * u + 2.0 * gSu * g
    rel_err = float((w_wick - w_ols).norm().item() / w_wick.norm().clamp_min(1e-8).item())
    assert rel_err < 0.03, f"Wick identity mismatch: rel_err={rel_err:.4f}"

    # 2) Verify Tucker exact algebraic reconstruction when `r_i = r_o = D` and `K = E` (`R_enc = W_dec = I`)!
    Dm, Em, Cm = 8, 4, 6
    chunks = [{
        "e0": 0, "e1": Em,
        "g_full": torch.randn(Em, Cm, Dm),
        "u_full": torch.randn(Em, Cm, Dm),
        "dn_full": torch.randn(Em, Dm, Cm),
    }]
    c1_all = torch.randn(Em, Cm)
    X_t = torch.randn(16, Dm)
    P_t = F.softmax(torch.randn(16, Em), dim=-1)
    gx = torch.einsum("nd,ecd->nec", X_t, chunks[0]["g_full"])
    ux = torch.einsum("nd,ecd->nec", X_t, chunks[0]["u_full"])
    y_ex = torch.einsum("ne,nec,edc->nd", P_t, c1_all.unsqueeze(0) * gx * ux, chunks[0]["dn_full"])
    # Check `eval_tucker_bilinear_choir` recovers `y_ex` to `R2 = 1.0000`!
    res = eval_tucker_bilinear_choir(
        chunks, c1_all, 1.0,
        torch.eye(Dm), torch.eye(Dm), torch.eye(Em), torch.eye(Em),
        {"t": X_t}, {"t": P_t}, {"t": y_ex}, W0_add=None,
    )
    assert res["r2_quad_only"]["t"] > 0.9999, f"Tucker exactness failed: {res}"
    print(f"[zt_iter24a SMOKE PASS] Wick/Isserlis exact (rel_err={rel_err:.4f}) & Tucker 131K-sum exact (R2={res['r2_quad_only']['t']:.6f}) OK!")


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

    gh_x, gh_w = np.polynomial.hermite.hermgauss(16)
    z_nodes = torch.tensor(gh_x * math.sqrt(2.0), dtype=torch.float32, device=dev)
    z_weights = torch.tensor(gh_w / math.sqrt(math.pi), dtype=torch.float32, device=dev)

    results: Dict[str, Any] = {}
    for L in PROBE_LAYERS:
        tl = time.time()
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        ev_L = bench4["eval_by_L"][L]
        bsplits = {
            "ReasBody": ev_L["x_reas_body"],
            "ReasDec": ev_L["x_reas_dec"],
            "SealedDec": ev_L["x_sealed_dec"],
            "TrivBody": ev_L["x_triv_body"],
        }
        tp_L, mc_L = (0.50, 0.0) if L < 20 else (1.25, 1.28)
        mc_opt = mc_L if mc_L > 0.0 else None

        xg = pmin_g0[L][:3072].to(dev).float()
        N_g0 = int(xg.shape[0])
        yr_c = eval_true_top8_chunks(chunks_L, xg[:2048], rw_f)
        ys_c = eval_chunks_mode(chunks_L, xg[:2048], rw_f, "soft", tp_L, mc_opt, 1.0)
        sc_L = min(10.0, max(0.5, float(yr_c.pow(2).mean().sqrt().clamp_min(1e-6).item()) / float(ys_c.pow(2).mean().sqrt().clamp_min(1e-6).item())))
        del yr_c, ys_c

        y_true = {sp: eval_chunks_mode(chunks_L, xv.to(dev), rw_f, "soft", tp_L, mc_opt, sc_L) for sp, xv in bsplits.items()}
        p_bench = {sp: router_probs_any(xv.to(dev), rw_f, tp_L) for sp, xv in bsplits.items()}
        P_g0 = router_probs_any(xg, rw_f, tp_L)

        # =====================================================================
        # DIAGNOSTIC 1: `G0_T16` vs `ReasBody/ReasDec` Geometry & Pure Weight-Space Router SVD (`R_L R_L^T`)!
        # =====================================================================
        xr_b = bsplits["ReasBody"].to(dev).float()
        xr_d = bsplits["ReasDec"].to(dev).float()
        M2_g0 = (xg.T @ xg) / float(N_g0)
        mu_g0 = xg.mean(dim=0)
        Sig_g0 = ((xg - mu_g0).T @ (xg - mu_g0)) / float(N_g0)
        M2_rb = (xr_b.T @ xr_b) / float(xr_b.shape[0])
        M2_rd = (xr_d.T @ xr_d) / float(xr_d.shape[0])

        def _eff_experts(P: torch.Tensor) -> float:
            pb = P.mean(dim=0).clamp_min(1e-12)
            return float(torch.exp(-(pb * pb.log()).sum()).item())

        mean_cos_g0_rd = float(F.cosine_similarity(mu_g0.unsqueeze(0), xr_d.mean(dim=0, keepdim=True)).item())
        ov64_g0_rd = _subspace_overlap(M2_g0, M2_rd, 64)
        ov128_g0_rd = _subspace_overlap(M2_g0, M2_rd, 128)
        ov256_g0_rd = _subspace_overlap(M2_g0, M2_rd, 256)
        ov64_rb_rd = _subspace_overlap(M2_rb, M2_rd, 64)
        ov128_rb_rd = _subspace_overlap(M2_rb, M2_rd, 128)
        ov256_rb_rd = _subspace_overlap(M2_rb, M2_rd, 256)

        # Pure Weight-Space Router SVD: `G_R_pure = R_L R_L^T` (`[256, 256]`, ZERO tokens, ZERO forward pass!)
        # AND `G_R_M2 = R_L M2_g0 R_L^T` (`[256, 256]`)!
        _, V_R_pure = torch.linalg.eigh(0.5 * (rw_f.double() @ rw_f.double().T + (rw_f.double() @ rw_f.double().T).T))
        V_R_pure = V_R_pure.flip(1).float()  # [256, 256]
        # Add constant `1/sqrt(256)` vector as mode 0 (`K=1` mean-choir!) + top `K-1` orthogonalized `V_R_pure`!
        ones_u = torch.full((256, 1), 1.0 / math.sqrt(256.0), dtype=torch.float32, device=dev)
        # Orthonormalize `[ones_u, V_R_pure]` via QR so mode 0 is EXACT uniform mean choir and rest are pure weight-space router modes!
        V_R_orth, _ = torch.linalg.qr(torch.cat([ones_u, V_R_pure], dim=1), mode="reduced")  # [256, 256]

        # Test Pure Weight-Space `V_R_orth[:, :K]` vs `G0_T16` router projection at `K = 1, 16, 32, 64`!
        Ks = (1, 16, 32, 64)
        p_wspace_K = {K: {sp: (p_bench[sp] @ V_R_orth[:, :K]) @ V_R_orth[:, :K].T for sp in bsplits} for K in Ks}
        y_wspace_K = {K: {sp: torch.zeros_like(y_true[sp]) for sp in bsplits} for K in Ks}

        # =====================================================================
        # DIAGNOSTIC 2: EXACT CLOSED-FORM WICK / ISSERLIS `W_0^{odd}` (`0` TOKENS, `0` REGRESSION, `0` `Sigma^{-1}`!)
        # =====================================================================
        # Compute `c0, c1, c2` (Deg-2 Hermite) + `c1_d1` (Orth Deg-1) across ALL 131,072 neurons under `G0_T16`!
        c1_d1_all = torch.zeros((256, 512), dtype=torch.float32, device=dev)
        c1_d2_all = torch.zeros((256, 512), dtype=torch.float32, device=dev)
        W0_wick_M2 = torch.zeros((D, D), dtype=torch.float32, device=dev)     # using M2_g0 + uniform p_bar=1/256
        W0_wick_pbar = torch.zeros((D, D), dtype=torch.float32, device=dev)   # using M2_g0 + G0 p_bar
        W0_wick_Sig = torch.zeros((D, D), dtype=torch.float32, device=dev)    # using centered Sig_g0 + G0 p_bar
        y_orth_q = {sp: torch.zeros_like(y_true[sp]) for sp in bsplits}
        y_deg2_q = {sp: torch.zeros_like(y_true[sp]) for sp in bsplits}
        y_deg2_odd = {sp: torch.zeros_like(y_true[sp]) for sp in bsplits}

        p_bar_g0 = P_g0.mean(dim=0)
        p_unif = torch.full((256,), 1.0 / 256.0, dtype=torch.float32, device=dev)

        for ch in chunks_L:
            e0, e1 = int(ch["e0"]), int(ch["e1"])
            gf = ch["g_full"].float()
            uf = ch["u_full"].float()
            df = ch["dn_full"].float() * float(sc_L)

            mg = torch.einsum("ecd,d->ec", gf, mu_g0)
            sg = (torch.einsum("ecd,dk->eck", gf, Sig_g0) * gf).sum(dim=-1).clamp_min(1e-8).sqrt()
            zg = mg.unsqueeze(-1) + sg.unsqueeze(-1) * z_nodes.view(1, 1, 16)
            f0, f1, f2 = _silu_f012(zg, mc_L)
            w16 = z_weights.view(1, 1, 16)
            E_f0 = (f0 * w16).sum(dim=-1)
            E_f1 = (f1 * w16).sum(dim=-1)
            E_f2 = (f2 * w16).sum(dim=-1)

            c1_d1 = E_f1
            c2_d2 = 0.5 * E_f2
            c1_d2 = E_f1 - mg * E_f2
            c0_d2 = E_f0 - mg * E_f1 + 0.5 * (mg * mg - sg * sg) * E_f2
            c1_d1_all[e0:e1] = c1_d1
            c1_d2_all[e0:e1] = c1_d2

            # Wick/Isserlis exact closed-form linear projection of ODD part `(c0_d2 + c2_d2 (g·x)^2) (u·x)`!
            gM2g = (torch.einsum("ecd,dk->eck", gf, M2_g0) * gf).sum(dim=-1)
            gM2u = (torch.einsum("ecd,dk->eck", gf, M2_g0) * uf).sum(dim=-1)
            gSg = sg * sg
            gSu = (torch.einsum("ecd,dk->eck", gf, Sig_g0) * uf).sum(dim=-1)

            # Weighting by `p_unif` (zero G0 OOD router skew!) AND by `p_bar_g0` AND centered `Sig_g0`:
            au_m2 = c0_d2 + c2_d2 * gM2g
            ag_m2 = 2.0 * c2_d2 * gM2u
            au_sg = c0_d2 + c2_d2 * gSg
            ag_sg = 2.0 * c2_d2 * gSu

            pu_c = p_unif[e0:e1].unsqueeze(1)
            pg_c = p_bar_g0[e0:e1].unsqueeze(1)
            W0_wick_M2.add_(torch.einsum("edc,ec,eck->dk", df, pu_c * au_m2, uf) + torch.einsum("edc,ec,eck->dk", df, pu_c * ag_m2, gf))
            W0_wick_pbar.add_(torch.einsum("edc,ec,eck->dk", df, pg_c * au_m2, uf) + torch.einsum("edc,ec,eck->dk", df, pg_c * ag_m2, gf))
            W0_wick_Sig.add_(torch.einsum("edc,ec,eck->dk", df, pu_c * au_sg, uf) + torch.einsum("edc,ec,eck->dk", df, pu_c * ag_sg, gf))

            for sp, xv_cpu in bsplits.items():
                xv = xv_cpu.to(dev).float()
                gx = torch.einsum("nd,ecd->nec", xv, gf)
                ux = torch.einsum("nd,ecd->nec", xv, uf)
                pv = p_bench[sp][:, e0:e1]
                # Pure weight-space router projection check (using exact capped SiLU)
                h_ex = (F.silu(gx) if mc_L == 0.0 else torch.where(F.silu(gx) > 0, mc_L * torch.tanh(F.silu(gx) / mc_L), F.silu(gx))) * ux
                ye_ex = torch.einsum("nec,edc->ned", h_ex, df)
                for K in Ks:
                    y_wspace_K[K][sp].add_(torch.einsum("ne,ned->nd", p_wspace_K[K][sp][:, e0:e1], ye_ex))
                # Parity pieces
                y_orth_q[sp].add_(torch.einsum("ne,nec,edc->nd", pv, c1_d1.unsqueeze(0) * gx * ux, df))
                y_deg2_q[sp].add_(torch.einsum("ne,nec,edc->nd", pv, c1_d2.unsqueeze(0) * gx * ux, df))
                y_deg2_odd[sp].add_(torch.einsum("ne,nec,edc->nd", pv, (c0_d2.unsqueeze(0) + c2_d2.unsqueeze(0) * gx * gx) * ux, df))
                del gx, ux, h_ex, ye_ex
            del gf, uf, df

        wick_res = {
            "W0_Wick_UnifM2_Only": {sp: eval_j_mlp(bsplits[sp].to(dev).float() @ W0_wick_M2.T, y_true[sp]) for sp in bsplits},
            "W0_Wick_UnifM2_vs_OddOnly": {sp: eval_j_mlp(bsplits[sp].to(dev).float() @ W0_wick_M2.T, y_deg2_odd[sp]) for sp in bsplits},
            "OrthQuad_Plus_W0_Wick_UnifM2": {sp: eval_j_mlp(y_orth_q[sp] + bsplits[sp].to(dev).float() @ W0_wick_M2.T, y_true[sp]) for sp in bsplits},
            "Deg2Quad_Plus_W0_Wick_UnifM2": {sp: eval_j_mlp(y_deg2_q[sp] + bsplits[sp].to(dev).float() @ W0_wick_M2.T, y_true[sp]) for sp in bsplits},
            "Deg2Quad_Plus_W0_Wick_G0pbar": {sp: eval_j_mlp(y_deg2_q[sp] + bsplits[sp].to(dev).float() @ W0_wick_pbar.T, y_true[sp]) for sp in bsplits},
            "Deg2Quad_Plus_W0_Wick_UnifSig": {sp: eval_j_mlp(y_deg2_q[sp] + bsplits[sp].to(dev).float() @ W0_wick_Sig.T, y_true[sp]) for sp in bsplits},
        }

        # =====================================================================
        # DIAGNOSTIC 3: SUM ALL `131,072` NEURONS FIRST -> TUCKER BILINEAR CHOIR COMPRESSION!
        # =====================================================================
        # Subspace A (LITERALLY 0-TOKEN): `U_in` from `M2_g0`, `U_out` from `G0_T16` smooth outputs, `W_r` from Pure Weight-Space `V_R_orth`!
        y_g0_sm = eval_chunks_mode(chunks_L, xg[:2048], rw_f, "soft", tp_L, mc_opt, sc_L)
        Gy_g0 = (y_g0_sm.T @ y_g0_sm) / float(y_g0_sm.shape[0])
        U_in_g0_128 = _top_eigs(M2_g0, 128)
        U_out_g0_128 = _top_eigs(Gy_g0, 128)
        U_in_g0_256 = _top_eigs(M2_g0, 256)
        U_out_g0_256 = _top_eigs(Gy_g0, 256)
        del y_g0_sm, Gy_g0

        # Subspace B (DIAGNOSTIC CEILING ONLY — fit on `ReasBody`, judged strictly on unseen `ReasDec` & `SealedDec`!):
        Gy_rb = (y_true["ReasBody"].T @ y_true["ReasBody"]) / float(y_true["ReasBody"].shape[0])
        U_in_rb_128 = _top_eigs(M2_rb, 128)
        U_out_rb_128 = _top_eigs(Gy_rb, 128)
        U_in_rb_256 = _top_eigs(M2_rb, 256)
        U_out_rb_256 = _top_eigs(Gy_rb, 256)
        # Also `ReasBody` router modes `V_rb`:
        Gp_rb = (p_bench["ReasBody"].double().T @ p_bench["ReasBody"].double()) / float(p_bench["ReasBody"].shape[0])
        _, V_rb = torch.linalg.eigh(0.5 * (Gp_rb + Gp_rb.T))
        V_rb = V_rb.flip(1).float()

        tucker_tests: Dict[str, Any] = {}
        # 1) Static mean-choir (`K=1`, `r_o=256, r_i=256` -> 9.4M params/layer = 0.38B across 40L!)
        tucker_tests["0Tok_K1_256x256_OrthQ"] = eval_tucker_bilinear_choir(
            chunks_L, c1_d1_all, sc_L, U_in_g0_256, U_out_g0_256, V_R_orth[:, :1], V_R_orth[:, :1], bsplits, p_bench, y_true, W0_wick_M2
        )
        tucker_tests["0Tok_K16_128x128_OrthQ"] = eval_tucker_bilinear_choir(
            chunks_L, c1_d1_all, sc_L, U_in_g0_128, U_out_g0_128, V_R_orth[:, :16], V_R_orth[:, :16], bsplits, p_bench, y_true, W0_wick_M2
        )
        tucker_tests["0Tok_K32_128x128_OrthQ"] = eval_tucker_bilinear_choir(
            chunks_L, c1_d1_all, sc_L, U_in_g0_128, U_out_g0_128, V_R_orth[:, :32], V_R_orth[:, :32], bsplits, p_bench, y_true, W0_wick_M2
        )
        # Diagnostic Intrinsic Compressibility Ceiling (using ReasBody subspaces, evaluated on strictly unseen ReasDec & SealedDec!)
        tucker_tests["Ceil_K1_256x256_OrthQ"] = eval_tucker_bilinear_choir(
            chunks_L, c1_d1_all, sc_L, U_in_rb_256, U_out_rb_256, V_rb[:, :1], V_rb[:, :1], bsplits, p_bench, y_true, W0_wick_M2
        )
        tucker_tests["Ceil_K16_128x128_OrthQ"] = eval_tucker_bilinear_choir(
            chunks_L, c1_d1_all, sc_L, U_in_rb_128, U_out_rb_128, V_rb[:, :16], V_rb[:, :16], bsplits, p_bench, y_true, W0_wick_M2
        )
        tucker_tests["Ceil_K32_128x128_OrthQ"] = eval_tucker_bilinear_choir(
            chunks_L, c1_d1_all, sc_L, U_in_rb_128, U_out_rb_128, V_rb[:, :32], V_rb[:, :32], bsplits, p_bench, y_true, W0_wick_M2
        )
        tucker_tests["Ceil_K32_128x128_Deg2Q"] = eval_tucker_bilinear_choir(
            chunks_L, c1_d2_all, sc_L, U_in_rb_128, U_out_rb_128, V_rb[:, :32], V_rb[:, :32], bsplits, p_bench, y_true, W0_wick_M2
        )

        results[f"L{L:02d}"] = {
            "diag1_manifold_and_router": {
                "mean_cos_G0_vs_ReasDec": round(mean_cos_g0_rd, 4),
                "subspace_overlap_G0_vs_ReasDec": {"k64": round(ov64_g0_rd, 4), "k128": round(ov128_g0_rd, 4), "k256": round(ov256_g0_rd, 4)},
                "subspace_overlap_ReasBody_vs_ReasDec": {"k64": round(ov64_rb_rd, 4), "k128": round(ov128_rb_rd, 4), "k256": round(ov256_rb_rd, 4)},
                "eff_active_experts_out_of_256": {
                    "G0_T16": round(_eff_experts(P_g0), 1),
                    "ReasBody": round(_eff_experts(p_bench["ReasBody"]), 1),
                    "ReasDec": round(_eff_experts(p_bench["ReasDec"]), 1),
                },
                "pure_weight_router_V_R_K": {f"K{K}": {sp: eval_j_mlp(y_wspace_K[K][sp], y_true[sp]) for sp in bsplits} for K in Ks},
            },
            "diag2_wick_isserlis_odd": wick_res,
            "diag3_tucker_131k_summed_choir": tucker_tests,
        }

        print(f"\n  [L{L:02d} T={tp_L} cap={mc_L}] ({time.time()-tl:.1f}s)", flush=True)
        d1 = results[f"L{L:02d}"]["diag1_manifold_and_router"]
        print(f"    [Manifold] cos={d1['mean_cos_G0_vs_ReasDec']:.3f} | ov(G0,RD)={d1['subspace_overlap_G0_vs_ReasDec']} vs ov(RB,RD)={d1['subspace_overlap_ReasBody_vs_ReasDec']} | eff_exp={d1['eff_active_experts_out_of_256']}", flush=True)
        print(f"    [PureW-Rtr] K1={d1['pure_weight_router_V_R_K']['K1']['ReasDec']:.3f} K16={d1['pure_weight_router_V_R_K']['K16']['ReasDec']:.3f} K32={d1['pure_weight_router_V_R_K']['K32']['ReasDec']:.3f} K64={d1['pure_weight_router_V_R_K']['K64']['ReasDec']:.3f}", flush=True)
        print(f"    [WickOdd ] UnifM2_vs_Odd={wick_res['W0_Wick_UnifM2_vs_OddOnly']} | OrthQ+Wick={wick_res['OrthQuad_Plus_W0_Wick_UnifM2']} | Deg2Q+Wick={wick_res['Deg2Quad_Plus_W0_Wick_UnifM2']}", flush=True)
        for tn, tv in tucker_tests.items():
            print(f"    [Tucker {tn:24s} ({tv['params_B_40L']:.2f}B/40L)] Q_only(RD={tv['r2_quad_only']['ReasDec']:.3f}, SD={tv['r2_quad_only']['SealedDec']:.3f}) | Q+Wick(RD={tv['r2_quad_plus_W0Wick']['ReasDec']:.3f}, SD={tv['r2_quad_plus_W0Wick']['SealedDec']:.3f})", flush=True)

        del chunks_L
        torch.cuda.empty_cache()

    out_p = out_dir / "zt_iter24a_pure_algebraic_tensor_choir_xray.json"
    _atomic_json_save(
        {
            "phase": "zt_iter24a_pure_algebraic_tensor_choir_xray",
            "external_datasets_used": 0,
            "dreams_used": 0,
            "tokens_used": 0,
            "regression_used": 0,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "layers_4L": results,
        },
        out_p,
    )
    print(f"\n[zt_iter24a] COMPLETE in {(time.time()-t0)/60:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
