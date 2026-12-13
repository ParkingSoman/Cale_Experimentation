#!/usr/bin/env python3
"""ZT-Iter 25C: Shonu's "Unified Cone" (Simultaneous Diagonalization / Shared-Frame Quadratic) X-Ray (~45s on L4!).

ZERO external human datasets. ZERO dreaming. ZERO tokens. ZERO regression. ZERO magic knobs!

Tests Shonu's exact 3D-to-2048D geometric hypothesis on `L04, L15, L20, L28`:
  Do all `2,048` output quadratic bowls `S_k = (1/256) sum_{e,c} c1 * d_{e,c,k} sym(g_{e,c} u_{e,c}^T)`
  share ONE unified `2,048`-D coordinate frame `Q` (a "Unified Cone": `y(x) = D (Q x)^2`, `0.34B/40L`)
  or ONE unified paired frame `(A, B)` (`y(x) = D ((A x) * (B x))`, `0.50B/40L`), with trivia sticking out off-axis?

Runs three clean, falsifiable 0-token algebraic tests per layer:
  1. **Exact Commutator Test (`||[S_a, S_b]||_F`):**
     `0.0` = exact commuting shared cone; `1.0` = independently tilted random bowls.
     Tested in BOTH pure Euclidean `I_{2048}` (circular cone) AND `G0_T16` / `ReasBody` whitened metrics (elliptical cone!).
  2. **Symmetric Shared-Frame Cone (`y = D (Q x)^2`, `0.34B/40L`):**
     Recovers `Q in O(2048)` via random-pencil `eigh(sum w_k S_k)` + fast Riemannian simultaneous diagonalization,
     measures exact diagonal energy fraction `sum ||diag(Q^T S_k Q)||^2 / sum ||S_k||_F^2` (vs random `1/2048 = 0.00049`),
     and evaluates the full 2,048-output Symmetric Cone directly on unseen `ReasBody, ReasDec, SealedDec, TrivBody`!
  3. **Paired SwiGLU Cone (`y = D ((A x) * (B x))`, `0.50B/40L`):**
     Recovers `(A, B) in O(2048)^2` via alternating orthogonal joint-SVD on unsymmetrized `M_k = sum d_k g u^T`,
     measures exact paired diagonal energy fraction, and evaluates directly on unseen splits!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
from zt_iter23b_0tok_algebraic_choir_compress_4L import G0_T16_CACHE  # noqa: E402


@torch.no_grad()
def _commutator_score(S_list: torch.Tensor) -> float:
    """Mean normalized commutator `||S_a S_b - S_b S_a||_F / (sqrt(2) ||S_a||_F ||S_b||_F)` over pairs (`0`=commutes, `1`=random)."""
    K = int(S_list.shape[0])
    norms = S_list.reshape(K, -1).norm(dim=-1).clamp_min(1e-12)
    vals = []
    n_pairs = min(K, 12)
    for a in range(n_pairs):
        Sa = S_list[a]
        for b in range(a + 1, n_pairs):
            Sb = S_list[b]
            comm = Sa @ Sb - Sb @ Sa
            vals.append(float(comm.norm().item()) / (math.sqrt(2.0) * float(norms[a].item()) * float(norms[b].item())))
    return float(sum(vals) / max(len(vals), 1))


@torch.no_grad()
def _joint_diag_orthogonal(S_list: torch.Tensor, n_steps: int = 20) -> Tuple[torch.Tensor, float, float]:
    """Simultaneously diagonalize symmetric matrices `S_list [K, D, D]` via random-pencil init + polar Riemannian ascent
    on `F(Q) = sum_k ||diag(Q^T S_k Q)||^2`. Returns `(Q [D, D], init_diag_frac, opt_diag_frac)`."""
    K, D, _ = S_list.shape
    dev = S_list.device
    tot_f2 = float(S_list.pow(2).sum().clamp_min(1e-12).item())

    # 1) Exact random-pencil initialization `Q = eigvecs(sum_k w_k S_k)` (exact in 1 step if slices truly share frame Q!)
    gen = torch.Generator(device=dev).manual_seed(253)
    w = torch.randn((K,), generator=gen, device=dev, dtype=torch.float32)
    M_pen = torch.einsum("k,kij->ij", w, S_list)
    _, Q = torch.linalg.eigh(0.5 * (M_pen + M_pen.T))
    Q = Q.float()

    def _diag_frac(Qm: torch.Tensor) -> float:
        # `diag(Q^T S_k Q)_i = sum_{a,b} Q_{a,i} S_k[a,b] Q_{b,i} = ((S_k @ Q) * Q).sum(dim=0)`
        # Vectorized across K: `SQ = einsum("kab,bi->kai", S_list, Qm)` -> `d = (SQ * Qm.unsqueeze(0)).sum(dim=1)`
        SQ = torch.matmul(S_list, Qm.unsqueeze(0))           # [K, D, D]
        diag_v = (SQ * Qm.unsqueeze(0)).sum(dim=1)           # [K, D]
        return float(diag_v.pow(2).sum().item()) / tot_f2

    init_frac = _diag_frac(Q)

    # 2) Fast Riemannian gradient ascent on `O(D)` (`F(Q) = 0.5 * sum_k ||diag(Q^T S_k Q)||^2`, grad `G = 2 sum_k S_k Q diag(d_k)`):
    #    Use polar retraction `Q_new = U V^T` via `svd` (or Newton-Schulz) with adaptive step!
    lr = 1.0
    cur_frac = init_frac
    for _ in range(n_steps):
        SQ = torch.matmul(S_list, Q.unsqueeze(0))            # [K, D, D]
        diag_v = (SQ * Q.unsqueeze(0)).sum(dim=1)            # [K, D]
        # Euclidean gradient: `G = sum_k (S_k @ Q) * diag_v[k, None, :]` -> `[D, D]`
        G = torch.einsum("kdi,ki->di", SQ, diag_v)
        # Riemannian tangent projection onto `T_Q O(D)`: `skew = 0.5 * (Q^T G - G^T Q)` -> `Q_step = Q @ exp(eta * skew)`
        QtG = Q.T @ G
        skew = 0.5 * (QtG - QtG.T)
        sk_norm = float(skew.norm().clamp_min(1e-12).item())
        # Cayley transform `Q_cand = Q @ (I - t/2 skew)^{-1} (I + t/2 skew)` is exact on O(D) and faster than SVD!
        I_d = torch.eye(D, device=dev, dtype=torch.float32)
        improved = False
        for mult in (1.0, 0.3, 0.1):
            step = (lr * mult) / sk_norm
            A_c = 0.5 * step * skew
            # `(I - A_c) X = (I + A_c)` -> exact orthogonal Cayley update!
            U_cay = torch.linalg.solve(I_d - A_c, I_d + A_c)
            Q_cand = Q @ U_cay
            f_cand = _diag_frac(Q_cand)
            if f_cand > cur_frac + 1e-6:
                Q = Q_cand
                cur_frac = f_cand
                lr = min(4.0, lr * mult * 1.5)
                improved = True
                break
        if not improved:
            lr *= 0.25
            if lr < 1e-3:
                break

    return Q, init_frac, cur_frac


@torch.no_grad()
def _joint_svd_orthogonal(M_list: torch.Tensor, n_steps: int = 12) -> Tuple[torch.Tensor, torch.Tensor, float, float]:
    """Simultaneous paired diagonalization `M_k ≈ A^T diag(d_k) B` (`A, B in O(D)`) for asymmetric SwiGLU slices `M_k [K, D, D]`."""
    K, D, _ = M_list.shape
    dev = M_list.device
    tot_f2 = float(M_list.pow(2).sum().clamp_min(1e-12).item())

    gen = torch.Generator(device=dev).manual_seed(254)
    w = torch.randn((K,), generator=gen, device=dev, dtype=torch.float32)
    M_pen = torch.einsum("k,kij->ij", w, M_list)
    U, _, Vh = torch.linalg.svd(M_pen, full_matrices=False)
    A = U.T.float()     # [D, D] rows are left frame vectors (`A M_k B^T`)
    B = Vh.float()      # [D, D] rows are right frame vectors

    def _pdiag_frac(Am: torch.Tensor, Bm: torch.Tensor) -> float:
        # `diag(A M_k B^T)_i = (A_i^T M_k B_i) = ((Am @ M_k) * Bm).sum(dim=-1)`
        AM = torch.matmul(Am.unsqueeze(0), M_list)           # [K, D, D]
        dv = (AM * Bm.unsqueeze(0)).sum(dim=-1)              # [K, D]
        return float(dv.pow(2).sum().item()) / tot_f2

    init_frac = _pdiag_frac(A, B)
    cur_frac = init_frac
    # Alternating orthogonal Procrustes on `A` and `B`:
    # Given `B` and `dv[k, i]`, maximizing `sum_k dv[k, i] * (A_i^T (M_k B_i))` over `A in O(D)` is exact Procrustes `SVD(sum_k diag(dv_k) B M_k^T)`!
    for _ in range(n_steps):
        AM = torch.matmul(A.unsqueeze(0), M_list)
        dv = (AM * B.unsqueeze(0)).sum(dim=-1)               # [K, D]
        # Update B: maximize `tr(B @ sum_k (diag(dv_k) @ A @ M_k)^T)` -> `G_B = sum_k dv[k, :, None] * (A @ M_k)`
        G_B = torch.einsum("ki,kid->id", dv, AM)             # [D, D]
        ub, _, vhb = torch.linalg.svd(G_B, full_matrices=False)
        B_new = ub @ vhb
        # Update A: `MBt = M_k @ B_new^T` -> `G_A = sum_k dv[k, :, None] * (B_new @ M_k^T)`
        BMt = torch.matmul(B_new.unsqueeze(0), M_list.transpose(-1, -2))  # [K, D, D]
        dv2 = (BMt * A.unsqueeze(0)).sum(dim=-1)
        G_A = torch.einsum("ki,kid->id", dv2, BMt)
        ua, _, vha = torch.linalg.svd(G_A, full_matrices=False)
        A_new = ua @ vha
        f_new = _pdiag_frac(A_new, B_new)
        if f_new > cur_frac + 1e-6:
            A, B, cur_frac = A_new, B_new, f_new
        else:
            break

    return A, B, init_frac, cur_frac


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(253)
    # Construct a SYNTHETIC "Unified Cone" (`K=8` slices sharing exact frame `Q_true in O(32)`) and verify 100.0% recovery!
    D, K = 32, 8
    Q_true, _ = torch.linalg.qr(torch.randn(D, D))
    lam = torch.randn(K, D)
    S_cone = torch.einsum("ki,ai,bi->kab", lam, Q_true, Q_true)
    comm_cone = _commutator_score(S_cone)
    Q_rec, f_init, f_opt = _joint_diag_orthogonal(S_cone, n_steps=5)
    assert comm_cone < 1e-5 and f_init > 0.9999 and f_opt > 0.9999, f"Cone recovery failed: comm={comm_cone} f_init={f_init}"

    # Construct a SYNTHETIC Paired Cone `M_k = A_true^T diag(d_k) B_true` and verify 100.0% recovery!
    A_true, _ = torch.linalg.qr(torch.randn(D, D))
    B_true, _ = torch.linalg.qr(torch.randn(D, D))
    M_cone = torch.einsum("ki,ia,ib->kab", lam, A_true, B_true)
    _, _, pf_init, pf_opt = _joint_svd_orthogonal(M_cone, n_steps=5)
    assert pf_init > 0.9999 and pf_opt > 0.9999, f"Paired cone failed: {pf_init} {pf_opt}"

    # Compare against random non-commuting matrices (expected comm ~ 1.0, diag_frac ~ 1/D = 0.031!)
    R_rand = torch.randn(K, D, D)
    R_sym = 0.5 * (R_rand + R_rand.transpose(-1, -2))
    comm_rand = _commutator_score(R_sym)
    _, rf_init, rf_opt = _joint_diag_orthogonal(R_sym, n_steps=5)
    print(f"[zt_iter25c SMOKE PASS] Synthetic Cone: comm={comm_cone:.1e} sym_diag={f_init:.4f} pair_diag={pf_init:.4f} | Random: comm={comm_rand:.3f} diag={rf_init:.3f}->{rf_opt:.3f} OK!")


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

        xg = pmin_g0[L][:2048].to(dev).float()
        yr_c = eval_true_top8_chunks(chunks_L, xg, rw_f)
        ys_c = eval_chunks_mode(chunks_L, xg, rw_f, "soft", tp_L, mc_opt, 1.0)
        sc_L = min(10.0, max(0.5, float(yr_c.pow(2).mean().sqrt().clamp_min(1e-6).item()) / float(ys_c.pow(2).mean().sqrt().clamp_min(1e-6).item())))
        del yr_c, ys_c

        y_true = {sp: eval_chunks_mode(chunks_L, xv.to(dev), rw_f, "soft", tp_L, mc_opt, sc_L) for sp, xv in bsplits.items()}

        # Build 16 pure-weight output slices `M_k` & `S_k` (`[16, 2048, 2048]`, ALL 131,072 neurons summed with uniform 1/256 * 0.5!)
        # Choose top-16 pure-weight output directions `U_out16` from `sum d d^T` (`0` tokens!)
        Gd = torch.zeros((D, D), dtype=torch.float32, device=dev)
        for ch in chunks_L:
            df = ch["dn_full"].float().transpose(1, 2).reshape(-1, D)
            Gd.addmm_(df.T, df)
        _, Vd = torch.linalg.eigh(0.5 * (Gd + Gd.T))
        U_out16 = Vd[:, -16:].flip(1).float()  # [D, 16]
        del Gd, Vd

        M_euclid = torch.zeros((16, D, D), dtype=torch.float32, device=dev)
        for ch in chunks_L:
            gf = ch["g_full"].float().reshape(-1, D)
            uf = ch["u_full"].float().reshape(-1, D)
            df = (ch["dn_full"].float() * float(sc_L)).transpose(1, 2).reshape(-1, D)
            W_k = (df @ U_out16).T * (0.5 / 256.0)  # [16, N_c] (`c1 = 0.5` pure-weight zero-token slope of SiLU(0)!)
            for k in range(16):
                M_euclid[k].addmm_((gf * W_k[k].unsqueeze(1)).T, uf)
            del gf, uf, df, W_k
        S_euclid = 0.5 * (M_euclid + M_euclid.transpose(-1, -2))

        # 1) Pure Euclidean (`I_{2048}`, circular cone!) Commutator + Symmetric Cone + Paired Cone!
        comm_euc = _commutator_score(S_euclid)
        Q_euc, sym_euc_init, sym_euc_opt = _joint_diag_orthogonal(S_euclid, n_steps=15)
        A_euc, B_euc, pair_euc_init, pair_euc_opt = _joint_svd_orthogonal(M_euclid, n_steps=10)

        # Evaluate FULL 2,048-output Euclidean Symmetric Cone `y = D_sym (Q x)^2` (`0.34B/40L`)
        # AND FULL 2,048-output Paired Cone `y = D_pair ((A x) * (B x))` (`0.50B/40L`) directly on unseen splits!
        # Exact projection of ALL 2,048 outputs onto frame `Q_euc`:
        # `D_sym[:, i] = (1/256) * 0.5 * sum_{e,c} d_{e,c} * (g_{e,c}·q_i) * (u_{e,c}·q_i)`!
        # Exact projection of ALL 2,048 outputs onto paired frame `(A_euc, B_euc)`:
        # `D_pair[:, i] = (1/256) * 0.5 * sum_{e,c} d_{e,c} * (g_{e,c}·a_i) * (u_{e,c}·b_i)`!
        D_sym = torch.zeros((D, D), dtype=torch.float32, device=dev)
        D_pair = torch.zeros((D, D), dtype=torch.float32, device=dev)
        for ch in chunks_L:
            gf = ch["g_full"].float().reshape(-1, D)
            uf = ch["u_full"].float().reshape(-1, D)
            df = (ch["dn_full"].float() * float(sc_L)).transpose(1, 2).reshape(-1, D)
            # `(gf @ Q_euc) * (uf @ Q_euc)` is `[N_c, D]` -> `df.T @ (...)` is `[D, D]`!
            gq = gf @ Q_euc
            uq = uf @ Q_euc
            D_sym.addmm_(df.T, gq * uq)
            ga = gf @ A_euc.T
            ub = uf @ B_euc.T
            D_pair.addmm_(df.T, ga * ub)
            del gf, uf, df, gq, uq, ga, ub
        D_sym.mul_(0.5 / 256.0)
        D_pair.mul_(0.5 / 256.0)

        r2_sym_euc: Dict[str, float] = {}
        r2_pair_euc: Dict[str, float] = {}
        for sp, xv_cpu in bsplits.items():
            xv = xv_cpu.to(dev).float()
            yp_s = ((xv @ Q_euc).pow(2)) @ D_sym.T
            yp_p = ((xv @ A_euc.T) * (xv @ B_euc.T)) @ D_pair.T
            r2_sym_euc[sp] = eval_j_mlp(yp_s, y_true[sp])
            r2_pair_euc[sp] = eval_j_mlp(yp_p, y_true[sp])

        # 2) Elliptical Cone Check in `G0_T16` (`M2_g0^{1/2}`) AND `ReasBody` (`M2_rb^{1/2}`) metrics!
        def _elliptical_cone_check(X_ref: torch.Tensor) -> Dict[str, Any]:
            M2 = (X_ref.T @ X_ref) / float(X_ref.shape[0])
            ev, V = torch.linalg.eigh(0.5 * (M2.double() + M2.double().T))
            L_half = ((V * ev.clamp_min(1e-8).sqrt().unsqueeze(0)) @ V.T).float()
            L_inv = ((V * (1.0 / ev.clamp_min(1e-5).sqrt()).unsqueeze(0)) @ V.T).float()
            # Whitened slices `S_w[k] = L_half @ S_euclid[k] @ L_half`, `M_w[k] = L_half @ M_euclid[k] @ L_half`
            S_w = torch.matmul(torch.matmul(L_half.unsqueeze(0), S_euclid), L_half.unsqueeze(0))
            S_w = 0.5 * (S_w + S_w.transpose(-1, -2))
            M_w = torch.matmul(torch.matmul(L_half.unsqueeze(0), M_euclid), L_half.unsqueeze(0))
            comm_w = _commutator_score(S_w)
            Q_w, si, so = _joint_diag_orthogonal(S_w, n_steps=15)
            A_w, B_w, pi, po = _joint_svd_orthogonal(M_w, n_steps=10)
            # Pull frames back to `x`-space: `Q_x = L_inv @ Q_w` (`(Q_w^T L_half g) * (Q_w^T L_half u)` -> `z = L_inv^T x`? Wait:
            # `x^T S x = (L_inv x)^T (L_half S L_half) (L_inv x)`! So `z = (L_inv x)` projected onto `Q_w` is `x @ (L_inv @ Q_w)`!)
            Qx = L_inv @ Q_w                         # [D, D] -> `(x @ Qx)^2`
            D_w = torch.zeros((D, D), dtype=torch.float32, device=dev)
            for ch in chunks_L:
                gf = ch["g_full"].float().reshape(-1, D)
                uf = ch["u_full"].float().reshape(-1, D)
                df = (ch["dn_full"].float() * float(sc_L)).transpose(1, 2).reshape(-1, D)
                # Whitened `g_tilde = gf @ L_half`, projected onto `Q_w`: `gf @ (L_half @ Q_w)`!
                LQ = L_half @ Q_w
                D_w.addmm_(df.T, (gf @ LQ) * (uf @ LQ))
                del gf, uf, df
            D_w.mul_(0.5 / 256.0)
            r2_w = {sp: eval_j_mlp(((xv.to(dev).float() @ Qx).pow(2)) @ D_w.T, y_true[sp]) for sp, xv in bsplits.items()}
            del S_w, M_w, Q_w, A_w, B_w, D_w
            return {
                "commutator": round(comm_w, 4),
                "sym_diag_frac_init_opt": [round(si, 4), round(so, 4)],
                "pair_diag_frac_init_opt": [round(pi, 4), round(po, 4)],
                "r2_sym_cone_0.34B_40L": r2_w,
            }

        ell_g0 = _elliptical_cone_check(xg)
        ell_rb = _elliptical_cone_check(bsplits["ReasBody"].to(dev).float())

        results[f"L{L:02d}"] = {
            "random_baseline_diag_frac": round(1.0 / float(D), 5),
            "euclidean_circular_cone_0Tok": {
                "commutator": round(comm_euc, 4),
                "sym_diag_frac_init_opt": [round(sym_euc_init, 4), round(sym_euc_opt, 4)],
                "pair_diag_frac_init_opt": [round(pair_euc_init, 4), round(pair_euc_opt, 4)],
                "r2_sym_cone_0.34B_40L": r2_sym_euc,
                "r2_pair_cone_0.50B_40L": r2_pair_euc,
            },
            "elliptical_cone_G0T16_0Tok": ell_g0,
            "elliptical_cone_ReasBody_Ceil": ell_rb,
        }
        print(f"\n  [L{L:02d} T={tp_L} cap={mc_L}] ({time.time()-tl:.1f}s)", flush=True)
        print(f"    [Euclid 0-Tok] comm={comm_euc:.4f} | sym_diag={sym_euc_init:.4f}->{sym_euc_opt:.4f} | pair_diag={pair_euc_init:.4f}->{pair_euc_opt:.4f} | R2_sym(RD={r2_sym_euc['ReasDec']:.3f}) R2_pair(RD={r2_pair_euc['ReasDec']:.3f})", flush=True)
        print(f"    [Ellip  G0   ] comm={ell_g0['commutator']:.4f} | sym_diag={ell_g0['sym_diag_frac_init_opt']} | pair_diag={ell_g0['pair_diag_frac_init_opt']} | R2_sym(RD={ell_g0['r2_sym_cone_0.34B_40L']['ReasDec']:.3f}, SD={ell_g0['r2_sym_cone_0.34B_40L']['SealedDec']:.3f})", flush=True)
        print(f"    [Ellip  RB   ] comm={ell_rb['commutator']:.4f} | sym_diag={ell_rb['sym_diag_frac_init_opt']} | pair_diag={ell_rb['pair_diag_frac_init_opt']} | R2_sym(RD={ell_rb['r2_sym_cone_0.34B_40L']['ReasDec']:.3f}, SD={ell_rb['r2_sym_cone_0.34B_40L']['SealedDec']:.3f})", flush=True)
        del chunks_L, M_euclid, S_euclid, D_sym, D_pair
        torch.cuda.empty_cache()

    out_p = out_dir / "zt_iter25c_unified_cone_simultaneous_diag_xray.json"
    _atomic_json_save(
        {
            "phase": "zt_iter25c_unified_cone_simultaneous_diag_xray",
            "external_datasets_used": 0,
            "dreams_used": 0,
            "tokens_used": 0,
            "regression_used": 0,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "layers_4L": results,
        },
        out_p,
    )
    print(f"\n[zt_iter25c] COMPLETE in {(time.time()-t0)/60:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
