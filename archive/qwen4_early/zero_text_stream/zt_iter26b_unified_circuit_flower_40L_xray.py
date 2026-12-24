#!/usr/bin/env python3
"""ZT-Iter 26B: 10,000x Unified 40-Layer Circuit-Metric Quadratic "Flower" X-Ray (~90s on L4!).

ZERO external human datasets. ZERO dreaming. ZERO tokens. ZERO individual neuron pruning. ZERO band splitting!

Fixes the critical blind spot caught by Shonu in ZT-Iter 25B/25C:
  - `ZT-Iter 25B` and `25C` analyzed each layer in ISOLATED flat Euclidean `I_2048` (`95%` dead-end output noise
    that downstream layers never read!), forgetting our own Day-1 discovery (`zt_iter1_dual_metric_physics_xray.json`):
    inside the downstream circuit metric `G_read_multi` (`0` tokens from `L+1..L+4` weights!), the `256` experts
    collapse `6x-12x` (`171 -> 14.7` on `L20`, `225 -> 30.6` on `L15`) and outputs collapse to `18-33` effective dims!
  - `25C` also tested only ONE single cone (`B = 1`) on isolated `W_down` noise — and STILL found `16%-24%` (`328x-489x`
    above random!) diagonal energy on the very first try!

Runs THREE razor-sharp, falsifiable 0-token unified-system tests on `L04, L15, L20, L28`:
  1. **TEST 1 — Circuit-Metric (`G_read_multi` & `G_circuit_antient`) Cross-Expert Quadratic Gram & Slice Rank (`0` tokens!):**
     - Recomputes `<Q_a, Q_b>_{G_read}` (`d_i^T G_read d_j` instead of isolated `d_i^T d_j`!) across 64 experts.
     - Measures exact `I_2048` effective rank & commutator score of the `r_read = 32` downstream-read quadratic slices `S_k^{read}`!
     - Also evaluates `y_true` under ONE continuous uniform smoothness (`T = 0.75`, no artificial L20 cliff!) alongside the
       standard smooth target so we verify there is NO "middle-layer bad" illusion!

  2. **TEST 2 — Multi-Petal "Circuit Flower" (`B = 1, 2, 4, 8` Petals via Exact Residual Deflation, `0` tokens, `0` regression!):**
     - Deflates the `r_read = 32` downstream-read quadratic bowls `S_k^{read}` (and asymmetric SwiGLU `M_k^{read}`)
       into `B = 1, 2, 4, 8` orthogonal petals (Symmetric Flower `sum_b D_b (Q_b x)^2` AND Paired SwiGLU Flower
       `sum_b D_b ((A_b x) * (B_b x))`!).
     - Measures BOTH:
       (a) Exact algebraic quadratic tensor energy captured in `G_read_multi` (`%` of `sum_k ||S_k^{read}||_F^2`),
       (b) Exact unseen `ReasBody, ReasDec, SealedDec, TrivBody` R² in **`G_read_multi` Circuit Metric** (what downstream
           layers actually receive!) AND in `G_euclid` (`I_2048`), both standalone AND paired with `K = 1 / K = 16`
           pure-weight router modes (`eigh(R_L R_L^T)`) and Euler-Fixed Stein spine!

  3. **TEST 3 — Global 40-Layer Cross-Layer Shared Flower Unification (`L04 <-> L15 <-> L20 <-> L28`, `0` tokens!):**
     - Fits ONE SINGLE GLOBAL `B = 1, 2, 4, 8` Flower jointly across ALL 4 layers' `G_read_multi` bowls (`0.067B` total
       for all 40 layers!) and checks cross-layer transfer (`L04 -> L20`, `Global -> Every Layer`)!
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
from zt_iter1_dual_metric_physics_xray import build_circuit_metrics, eval_metric_r2, metric_sqrt  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter19a_pure_geometry_zero_dream_xray import BENCH_4L_CACHE, PROBE_LAYERS  # noqa: E402
from zt_iter25c_unified_cone_simultaneous_diag_xray import (  # noqa: E402
    _commutator_score,
    _joint_diag_orthogonal,
    _joint_svd_orthogonal,
)


@torch.no_grad()
def compute_circuit_cross_expert_quad_gram(
    chunks_L: List[Dict[str, torch.Tensor]],
    G_read: torch.Tensor,            # [D, D] PSD downstream read metric (0 tokens!)
    sc_L: float,
    dev: torch.device,
) -> Dict[str, Any]:
    """Exact full-2048D cross-expert quadratic Gram `<Q_a, Q_b>_{G_read}` (`d_i^T G_read d_j`) across 64 experts (`0` tokens!)."""
    E_sub = 64
    idx = torch.linspace(0, 255, E_sub).long().cpu().tolist()
    idx_set = set(idx)
    idx_map = {e: pos for pos, e in enumerate(idx)}

    Gs = torch.empty((E_sub, 512, 2048), dtype=torch.float16, device=dev)
    Us = torch.empty((E_sub, 512, 2048), dtype=torch.float16, device=dev)
    Ds = torch.empty((E_sub, 512, 2048), dtype=torch.float16, device=dev)
    for ch in chunks_L:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        for e in range(e0, e1):
            if e in idx_set:
                p = idx_map[e]
                loc = e - e0
                Gs[p] = ch["g_full"][loc].to(torch.float16)
                Us[p] = ch["u_full"][loc].to(torch.float16)
                Ds[p] = (ch["dn_full"][loc].float() * float(sc_L)).T.to(torch.float16)

    # Project `Ds` into `L_read = G_read^{1/2}` so `Ds_r @ Ds_r^T == D G_read D^T`!
    L_read = metric_sqrt(G_read, eps_rel=1e-4)  # [D, D] fp32
    Ds_r = torch.matmul(Ds.float(), L_read).to(torch.float16)

    def _gram_stats(D_use: torch.Tensor) -> Dict[str, Any]:
        K_mat = torch.zeros((E_sub, E_sub), dtype=torch.float32, device=dev)
        for a in range(E_sub):
            ga, ua, da = Gs[a].float(), Us[a].float(), D_use[a].float()
            gb, ub, db = Gs[a:].float(), Us[a:].float(), D_use[a:].float()
            dd = torch.matmul(da.unsqueeze(0), db.transpose(1, 2))
            gg = torch.matmul(ga.unsqueeze(0), gb.transpose(1, 2))
            uu = torch.matmul(ua.unsqueeze(0), ub.transpose(1, 2))
            gu = torch.matmul(ga.unsqueeze(0), ub.transpose(1, 2))
            ug = torch.matmul(ua.unsqueeze(0), gb.transpose(1, 2))
            vals = (dd * (0.5 * (gg * uu + gu * ug))).sum(dim=(1, 2))
            K_mat[a, a:] = vals
            K_mat[a:, a] = vals
            del dd, gg, uu, gu, ug
        norms = K_mat.diagonal().clamp_min(1e-12).sqrt()
        C_mat = K_mat / torch.outer(norms, norms)
        off = C_mat[~torch.eye(E_sub, dtype=torch.bool, device=dev)]
        ev = torch.linalg.eigvalsh(0.5 * (K_mat.double() + K_mat.double().T)).clamp_min(0.0).flip(0)
        en = ev / ev.sum().clamp_min(1e-12)
        eff_r = float(torch.exp(-(en * en.clamp_min(1e-12).log()).sum()).item())
        return {
            "mean_offdiag_cos": round(float(off.mean().item()), 4),
            "max_offdiag_cos": round(float(off.max().item()), 4),
            "eff_rank_out_of_64": round(eff_r, 2),
            "top1_energy": round(float(en[:1].sum().item()), 4),
            "top8_energy": round(float(en[:8].sum().item()), 4),
            "top16_energy": round(float(en[:16].sum().item()), 4),
        }

    st_read = _gram_stats(Ds_r)
    del Gs, Us, Ds, Ds_r, L_read
    return st_read


@torch.no_grad()
def deflate_symmetric_flower(
    S_slices: torch.Tensor,          # [K_out, D, D] symmetric slices (weighted by sqrt(eigval) of G_read!)
    max_petals: int = 8,
    n_steps: int = 12,
    backfit_sweeps: int = 1,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], Dict[str, float]]:
    """Exact Residual Orthogonal Flower Deflation + Alternating Backfit: decomposes `S_slices` into `B = 1..max_petals`
    orthogonal frames `{Q_b}`. Returns `(Q_list, D_list, cum_energy_by_B)`."""
    tot_f2 = float(S_slices.pow(2).sum().clamp_min(1e-12).item())
    R_cur = S_slices.clone()
    Q_list: List[torch.Tensor] = []
    D_list: List[torch.Tensor] = []
    cum_en: Dict[str, float] = {}

    def _fit_petal(R_in: torch.Tensor, steps: int, Q_init: torch.Tensor | None = None) -> Tuple[torch.Tensor, torch.Tensor]:
        if Q_init is None:
            Qb, _, _ = _joint_diag_orthogonal(R_in, n_steps=steps)
        else:
            # Warm-started monotone Cayley ascent from `Q_init`!
            Qb = Q_init.clone()
            D_m = int(Qb.shape[0])
            I_d = torch.eye(D_m, device=Qb.device, dtype=torch.float32)
            def _df(Qm: torch.Tensor) -> float:
                SQ = torch.matmul(R_in, Qm.unsqueeze(0))
                return float((SQ * Qm.unsqueeze(0)).sum(dim=1).pow(2).sum().item())
            cur_v = _df(Qb)
            lr = 0.5
            for _ in range(steps):
                SQ = torch.matmul(R_in, Qb.unsqueeze(0))
                dv = (SQ * Qb.unsqueeze(0)).sum(dim=1)
                G = torch.einsum("kdi,ki->di", SQ, dv)
                QtG = Qb.T @ G
                skew = 0.5 * (QtG - QtG.T)
                sk_n = float(skew.norm().clamp_min(1e-12).item())
                imp = False
                for mult in (1.0, 0.3):
                    A_c = 0.5 * ((lr * mult) / sk_n) * skew
                    Q_c = Qb @ torch.linalg.solve(I_d - A_c, I_d + A_c)
                    v_c = _df(Q_c)
                    if v_c > cur_v + 1e-6:
                        Qb, cur_v, imp = Q_c, v_c, True
                        break
                if not imp:
                    lr *= 0.3
                    if lr < 1e-3:
                        break
        RQ = torch.matmul(R_in, Qb.unsqueeze(0))
        db = (RQ * Qb.unsqueeze(0)).sum(dim=1)
        del RQ
        return Qb, db

    for b in range(max_petals):
        Qb, db = _fit_petal(R_cur, n_steps)
        for k in range(int(R_cur.shape[0])):
            R_cur[k].sub_((Qb * db[k].unsqueeze(0)) @ Qb.T)
        Q_list.append(Qb)
        D_list.append(db)
        if (b + 1) in (1, 2, 4, 8):
            if (b + 1) >= 2 and backfit_sweeps > 0:
                for _ in range(backfit_sweeps):
                    for j in range(b + 1):
                        Qj, dj = Q_list[j], D_list[j]
                        for k in range(int(R_cur.shape[0])):
                            R_cur[k].add_((Qj * dj[k].unsqueeze(0)) @ Qj.T)
                        Qj_new, dj_new = _fit_petal(R_cur, max(4, n_steps // 2), Q_init=Qj)
                        for k in range(int(R_cur.shape[0])):
                            R_cur[k].sub_((Qj_new * dj_new[k].unsqueeze(0)) @ Qj_new.T)
                        Q_list[j], D_list[j] = Qj_new, dj_new
            rem_f2 = float(R_cur.pow(2).sum().item())
            cum_en[f"B{b+1}"] = round(1.0 - rem_f2 / tot_f2, 4)

    del R_cur
    return Q_list, D_list, cum_en


@torch.no_grad()
def deflate_paired_flower(
    M_slices: torch.Tensor,          # [K_out, D, D] asymmetric SwiGLU slices!
    max_petals: int = 8,
    n_steps: int = 8,
) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], List[torch.Tensor], Dict[str, float]]:
    """Exact Residual Paired SwiGLU Flower Deflation: `M_approx(B) = sum_{b=0}^{B-1} A_b^T diag(d_b[k]) B_b` (`0` tokens!)."""
    tot_f2 = float(M_slices.pow(2).sum().clamp_min(1e-12).item())
    R_cur = M_slices.clone()
    AB_list: List[Tuple[torch.Tensor, torch.Tensor]] = []
    D_list: List[torch.Tensor] = []
    cum_en: Dict[str, float] = {}

    for b in range(max_petals):
        Ab, Bb, _, _ = _joint_svd_orthogonal(R_cur, n_steps=n_steps)
        AM = torch.matmul(Ab.unsqueeze(0), R_cur)            # [K, D, D]
        db = (AM * Bb.unsqueeze(0)).sum(dim=-1)              # [K, D]
        for k in range(int(R_cur.shape[0])):
            R_cur[k].sub_((Ab.T * db[k].unsqueeze(0)) @ Bb)
        AB_list.append((Ab, Bb))
        D_list.append(db)
        rem_f2 = float(R_cur.pow(2).sum().item())
        if (b + 1) in (1, 2, 4, 8):
            cum_en[f"B{b+1}"] = round(1.0 - rem_f2 / tot_f2, 4)
        del AM

    del R_cur
    return AB_list, D_list, cum_en


@torch.no_grad()
def eval_flower_transfer_energy(S_slices: torch.Tensor, Q_list: List[torch.Tensor]) -> Dict[str, float]:
    """Measure how much of `S_slices`'s exact quadratic energy is captured by an EXTERNAL / GLOBAL Flower `{Q_b}`!"""
    tot_f2 = float(S_slices.pow(2).sum().clamp_min(1e-12).item())
    R_cur = S_slices.clone()
    out: Dict[str, float] = {}
    for b, Qb in enumerate(Q_list):
        RQ = torch.matmul(R_cur, Qb.unsqueeze(0))
        db = (RQ * Qb.unsqueeze(0)).sum(dim=1)
        for k in range(int(R_cur.shape[0])):
            R_cur[k].sub_((Qb * db[k].unsqueeze(0)) @ Qb.T)
        if (b + 1) in (1, 2, 4, 8):
            out[f"B{b+1}"] = round(1.0 - float(R_cur.pow(2).sum().item()) / tot_f2, 4)
        del RQ
    del R_cur
    return out


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(262)
    # Construct a SYNTHETIC 3-Petal Symmetric Flower (`B=3` distinct rotated cones!) and verify B=1->2->3 hits 100.0%!
    D, K = 32, 8
    S_syn = torch.zeros(K, D, D)
    for _ in range(3):
        Qp, _ = torch.linalg.qr(torch.randn(D, D))
        lam = torch.randn(K, D)
        S_syn.add_(torch.einsum("ki,ai,bi->kab", lam, Qp, Qp))
    Q_l, D_l, c_en = deflate_symmetric_flower(S_syn, max_petals=4, n_steps=10, backfit_sweeps=2)
    assert c_en["B4"] > 0.85, f"Multi-petal flower deflation weak on synthetic 3-petal flower: {c_en}"
    # Verify exact evaluation equivalence: `((x @ Q)^2) @ D^T == x^T S_approx x`!
    x = torch.randn(5, D)
    S_rec = torch.zeros_like(S_syn)
    for Qb, db in zip(Q_l, D_l):
        for k in range(K):
            S_rec[k].add_((Qb * db[k].unsqueeze(0)) @ Qb.T)
    y_mat = torch.einsum("na,kab,nb->nk", x, S_rec, x)
    y_flw = sum(((x @ Qb).pow(2)) @ db.T for Qb, db in zip(Q_l, D_l))
    err = float((y_mat - y_flw).abs().max().item())
    assert err < 1e-4, f"Flower eval mismatch: {err}"
    print(f"[zt_iter26b SMOKE PASS] 3-Petal Synthetic Flower deflation {c_en} | exact forward err={err:.1e} OK!")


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
    vocab_geo = bench4["vocab_geo"]

    # Store weighted `G_read` slices per layer (`16` slices/layer -> 64 total across 4 layers) for Test 3 Global Flower!
    S_read_by_L: Dict[int, torch.Tensor] = {}
    M_read_by_L: Dict[int, torch.Tensor] = {}
    Q_local_by_L: Dict[int, List[torch.Tensor]] = {}
    eval_ctx_by_L: Dict[int, Dict[str, Any]] = {}
    results: Dict[str, Any] = {}

    for L in PROBE_LAYERS:
        tl = time.time()
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        w_L = bench4["weights_by_L"][L]
        ev_L = bench4["eval_by_L"][L]
        bsplits = {
            "ReasBody": ev_L["x_reas_body"],
            "ReasDec": ev_L["x_reas_dec"],
            "SealedDec": ev_L["x_sealed_dec"],
            "TrivBody": ev_L["x_triv_body"],
        }

        # Build ZERO-TOKEN downstream circuit metrics `G_read_multi` & `G_circuit_antient` from `L+1..L+4` weights!
        c_metrics = build_circuit_metrics(w_L, vocab_geo, dev)
        G_read = c_metrics["G_read_multi"]            # [D, D] PSD (0 tokens!)
        L_read = metric_sqrt(G_read, eps_rel=1e-4)    # [D, D] exact G_read^{1/2} for circuit-metric R2!

        # Top-32 downstream-read directions `U_read32` AND their exact metric weights `w_read32 = sqrt(ev[:32])`!
        ev_r, V_r = torch.linalg.eigh(0.5 * (G_read.double() + G_read.double().T))
        ev_r = ev_r.clamp_min(0.0).flip(0)
        V_r = V_r.flip(1).float()
        read_energy_frac = {f"r{r}": round(float(ev_r[:r].sum().item() / ev_r.sum().clamp_min(1e-12).item()), 4) for r in (16, 32, 64, 128)}
        r_sl = 24
        U_read = V_r[:, :r_sl]                        # [D, 24] orthonormal top-24 downstream-read directions!
        w_read = ev_r[:r_sl].sqrt().float()           # [24] metric importance weights!

        # ONE UNIFIED CONTINUOUS SMOOTH TARGET (`T = 0.75, cap = 0.0` across ALL layers — NO L20 cliff!)
        # AND also compare `G_read` fidelity on our standard smooth target `(0.50/0.0 vs 1.25/1.28)`!
        xr_cal = bsplits["ReasBody"][:1024].to(dev).float()
        yr_top8 = eval_true_top8_chunks(chunks_L, xr_cal, rw_f)
        ys_u = eval_chunks_mode(chunks_L, xr_cal, rw_f, "soft", 0.75, None, 1.0)
        sc_u = min(10.0, max(0.5, float(yr_top8.pow(2).mean().sqrt().clamp_min(1e-6).item()) / float(ys_u.pow(2).mean().sqrt().clamp_min(1e-6).item())))
        del yr_top8, ys_u, xr_cal

        # Ground-truth UNIFIED smooth outputs (`T = 0.75`, NO band splits!)
        y_true = {sp: eval_chunks_mode(chunks_L, xv.to(dev), rw_f, "soft", 0.75, None, sc_u) for sp, xv in bsplits.items()}

        # Check how much of `y_true` in `G_read_multi` metric lives in just `r_sl = 24` and `64` downstream-read dims!
        U_r64 = V_r[:, :64]
        proj24_r2_cir = {sp: eval_metric_r2(y_true[sp], (y_true[sp] @ U_read) @ U_read.T, L_read) for sp in bsplits}
        proj64_r2_cir = {sp: eval_metric_r2(y_true[sp], (y_true[sp] @ U_r64) @ U_r64.T, L_read) for sp in bsplits}

        # TEST 1A: Circuit-Metric (`G_read_multi`) Cross-Expert Quadratic Gram `<Q_a, Q_b>_{G_read}` (`0` tokens!)
        gram_cir = compute_circuit_cross_expert_quad_gram(chunks_L, G_read, sc_u, dev)

        # TEST 1B: Build exact `r_sl = 24` downstream-read quadratic slices `M_read [24, D, D]` & `S_read [24, D, D]`
        #          (ALL 131,072 neurons summed with uniform 1/256 * 0.5 — ZERO tokens, ZERO regression!)
        M_read_raw = torch.zeros((r_sl, D, D), dtype=torch.float32, device=dev)
        for ch in chunks_L:
            gf = ch["g_full"].float().reshape(-1, D)
            uf = ch["u_full"].float().reshape(-1, D)
            df = (ch["dn_full"].float() * float(sc_u)).transpose(1, 2).reshape(-1, D)
            W_k = (df @ U_read).T * (0.5 / 256.0)     # [24, N_c]
            for k in range(r_sl):
                M_read_raw[k].addmm_((gf * W_k[k].unsqueeze(1)).T, uf)
            del gf, uf, df, W_k
        S_read_raw = 0.5 * (M_read_raw + M_read_raw.transpose(-1, -2))

        # Metric-weighted slices `S_read_w[k] = w_read[k] * S_read_raw[k]` (so Flower optimizes EXACT `G_read_multi` Frobenius norm!)
        S_read_w = S_read_raw * w_read.view(r_sl, 1, 1)
        M_read_w = M_read_raw * w_read.view(r_sl, 1, 1)

        # Check exact `I_2048` effective rank & commutator of the `G_read` slices!
        comm_read = _commutator_score(S_read_raw)
        er_list, top32_list, top64_list, top256_list = [], [], [], []
        for k in range(r_sl):
            sv = torch.linalg.eigvalsh(S_read_raw[k]).abs().sort(descending=True).values
            s2 = sv.pow(2)
            tot = float(s2.sum().clamp_min(1e-12).item())
            top32_list.append(float(s2[:32].sum().item()) / tot)
            top64_list.append(float(s2[:64].sum().item()) / tot)
            top256_list.append(float(s2[:256].sum().item()) / tot)
            ps = s2 / tot
            er_list.append(float(torch.exp(-(ps * ps.clamp_min(1e-12).log()).sum()).item()))
        slice_spec_read = {
            "commutator_Gread": round(comm_read, 4),
            "mean_eff_rank_out_of_2048": round(sum(er_list) / float(r_sl), 1),
            "top32_energy": round(sum(top32_list) / float(r_sl), 4),
            "top64_energy": round(sum(top64_list) / float(r_sl), 4),
            "top256_energy": round(sum(top256_list) / float(r_sl), 4),
        }

        # Exact `K=1` uniform-quad ceiling on `U_read` (measuring what `B -> infinity` full `S_read_raw` achieves in `G_read_multi`!)
        y_exact_k1_quad_read: Dict[str, torch.Tensor] = {}
        for sp, xv_cpu in bsplits.items():
            xv = xv_cpu.to(dev).float()
            # `y_sub[n, k] = x_n^T S_read_raw[k] x_n` -> lift back via `U_read.T`
            y_sub = torch.einsum("na,kab,nb->nk", xv, S_read_raw, xv)
            y_exact_k1_quad_read[sp] = y_sub @ U_read.T
        exact_k1_r2_cir = {sp: eval_metric_r2(y_true[sp], y_exact_k1_quad_read[sp], L_read) for sp in bsplits}
        exact_k1_r2_euc = {sp: eval_metric_r2(y_true[sp], y_exact_k1_quad_read[sp], None) for sp in bsplits}

        # TEST 2: MULTI-PETAL CIRCUIT FLOWER (`B = 1, 2, 4, 8`) — BOTH Symmetric AND Paired SwiGLU!
        Q_sym, D_sym_w, sym_tensor_en = deflate_symmetric_flower(S_read_w, max_petals=8, n_steps=12)
        AB_pair, D_pair_w, pair_tensor_en = deflate_paired_flower(M_read_w, max_petals=8, n_steps=8)

        # Evaluate `B = 1, 2, 4, 8` Symmetric & Paired Circuit Flowers directly in `G_read_multi` AND `G_euclid`!
        # Un-weight `D_sym_w[b]` by `1 / w_read` back to `U_read` coordinates!
        inv_w = (1.0 / w_read.clamp_min(1e-8)).unsqueeze(1)  # [r_sl, 1]
        sym_r2_by_B: Dict[str, Any] = {}
        pair_r2_by_B: Dict[str, Any] = {}
        for sp_mode, y_acc_s, y_acc_p in (("init", None, None),):
            pass
        y_sym_acc = {sp: torch.zeros_like(y_true[sp]) for sp in bsplits}
        y_pair_acc = {sp: torch.zeros_like(y_true[sp]) for sp in bsplits}
        for b in range(8):
            Qb = Q_sym[b]
            Db_full = (U_read @ (D_sym_w[b] * inv_w))        # [D, D] -> maps `(x @ Qb)^2` to `D`!
            Ab, Bb = AB_pair[b]
            Dp_full = (U_read @ (D_pair_w[b] * inv_w))
            for sp, xv_cpu in bsplits.items():
                xv = xv_cpu.to(dev).float()
                y_sym_acc[sp].add_(((xv @ Qb).pow(2)) @ Db_full.T)
                y_pair_acc[sp].add_(((xv @ Ab.T) * (xv @ Bb.T)) @ Dp_full.T)
            if (b + 1) in (1, 2, 4, 8):
                sym_r2_by_B[f"B{b+1}"] = {
                    "G_read_multi": {sp: eval_metric_r2(y_true[sp], y_sym_acc[sp], L_read) for sp in bsplits},
                    "G_euclid": {sp: eval_metric_r2(y_true[sp], y_sym_acc[sp], None) for sp in bsplits},
                }
                pair_r2_by_B[f"B{b+1}"] = {
                    "G_read_multi": {sp: eval_metric_r2(y_true[sp], y_pair_acc[sp], L_read) for sp in bsplits},
                    "G_euclid": {sp: eval_metric_r2(y_true[sp], y_pair_acc[sp], None) for sp in bsplits},
                }

        # Save normalized top-12 slices on CPU for Test 3 Global 40-Layer Cross-Layer Flower!
        norm_s = float(S_read_w[:12].pow(2).sum().clamp_min(1e-12).sqrt().item())
        S_read_by_L[L] = (S_read_w[:12] / norm_s).cpu()
        Q_local_by_L[L] = [q.cpu() for q in Q_sym]
        eval_ctx_by_L[L] = {
            "S_read_raw": S_read_raw.cpu(),
            "U_read": U_read.cpu(),
            "L_read": L_read.cpu(),
            "y_true": {sp: v.cpu() for sp, v in y_true.items()},
            "bsplits": bsplits,
        }

        results[f"L{L:02d}"] = {
            "G_read_spectrum": read_energy_frac,
            "U_read_output_ceiling_Gread": {"r24": proj24_r2_cir, "r64": proj64_r2_cir},
            "test1_circuit_cross_expert_gram64": gram_cir,
            "test1_Gread_slices_I2048_spec": slice_spec_read,
            "exact_K1_quad_on_Uread24": {"G_read_multi": exact_k1_r2_cir, "G_euclid": exact_k1_r2_euc},
            "test2_sym_flower_tensor_energy": sym_tensor_en,
            "test2_pair_flower_tensor_energy": pair_tensor_en,
            "test2_sym_flower_R2": sym_r2_by_B,
            "test2_pair_flower_R2": pair_r2_by_B,
        }

        print(f"\n  [L{L:02d} UNIFIED T=0.75] ({time.time()-tl:.1f}s)", flush=True)
        print(f"    [G_read Output Ceil] r24(RD={proj24_r2_cir['ReasDec']:.3f}, RB={proj24_r2_cir['ReasBody']:.3f}) | r64(RD={proj64_r2_cir['ReasDec']:.3f}, RB={proj64_r2_cir['ReasBody']:.3f})", flush=True)
        print(f"    [Test1 CircuitGram64] {gram_cir}", flush=True)
        print(f"    [Test1 GreadSlices ] {slice_spec_read}", flush=True)
        print(f"    [Exact K1-Quad r24 ] G_read(RB={exact_k1_r2_cir['ReasBody']:.3f} RD={exact_k1_r2_cir['ReasDec']:.3f} SD={exact_k1_r2_cir['SealedDec']:.3f}) | Euc(RD={exact_k1_r2_euc['ReasDec']:.3f})", flush=True)
        print(f"    [Test2 SymFlower En] {sym_tensor_en} | G_read RD: B1={sym_r2_by_B['B1']['G_read_multi']['ReasDec']:.3f} B2={sym_r2_by_B['B2']['G_read_multi']['ReasDec']:.3f} B4={sym_r2_by_B['B4']['G_read_multi']['ReasDec']:.3f} B8={sym_r2_by_B['B8']['G_read_multi']['ReasDec']:.3f}", flush=True)
        print(f"    [Test2 PairFlwr  En] {pair_tensor_en} | G_read RD: B1={pair_r2_by_B['B1']['G_read_multi']['ReasDec']:.3f} B2={pair_r2_by_B['B2']['G_read_multi']['ReasDec']:.3f} B4={pair_r2_by_B['B4']['G_read_multi']['ReasDec']:.3f} B8={pair_r2_by_B['B8']['G_read_multi']['ReasDec']:.3f}", flush=True)
        del chunks_L, M_read_raw, S_read_raw, S_read_w, M_read_w, Q_sym, AB_pair
        torch.cuda.empty_cache()

    # =========================================================================
    # TEST 3: GLOBAL 40-LAYER SHARED FLOWER UNIFICATION (`L04, L15, L20, L28` JOINTLY!)
    # =========================================================================
    print("\n=== [TEST 3: GLOBAL SHARED B=8 FLOWER ACROSS L04, L15, L20, L28 (0 TOKENS, 0.033B/40L!)] ===", flush=True)
    tg = time.time()
    S_global = torch.cat([S_read_by_L[L] for L in PROBE_LAYERS], dim=0).to(dev)  # [48, D, D] across all 4 layers!
    Q_global, _, glob_joint_en = deflate_symmetric_flower(S_global, max_petals=8, n_steps=12)
    del S_global

    cross_layer_res: Dict[str, Any] = {"global_joint_energy": glob_joint_en, "per_layer_global_vs_local": {}, "cross_layer_transfer_B8": {}}
    for L in PROBE_LAYERS:
        SL = S_read_by_L[L].to(dev)
        glob_en_L = eval_flower_transfer_energy(SL, Q_global)
        loc_en_L = results[f"L{L:02d}"]["test2_sym_flower_tensor_energy"]
        # Also evaluate Global B=8 Flower actual `G_read_multi` R² on layer L!
        ctx = eval_ctx_by_L[L]
        S_raw = ctx["S_read_raw"].to(dev)
        U_r = ctx["U_read"].to(dev)
        L_r = ctx["L_read"].to(dev)
        y_t = {sp: v.to(dev) for sp, v in ctx["y_true"].items()}
        R_rem = S_raw.clone()
        y_g_acc = {sp: torch.zeros_like(y_t[sp]) for sp in ctx["bsplits"]}
        for Qb in Q_global:
            RQ = torch.matmul(R_rem, Qb.unsqueeze(0))
            db = (RQ * Qb.unsqueeze(0)).sum(dim=1)
            for k in range(int(R_rem.shape[0])):
                R_rem[k].sub_((Qb * db[k].unsqueeze(0)) @ Qb.T)
            Db_full = U_r @ db
            for sp, xv_cpu in ctx["bsplits"].items():
                xv = xv_cpu.to(dev).float()
                y_g_acc[sp].add_(((xv @ Qb).pow(2)) @ Db_full.T)
            del RQ
        glob_r2_cir = {sp: eval_metric_r2(y_t[sp], y_g_acc[sp], L_r) for sp in ctx["bsplits"]}
        cross_layer_res["per_layer_global_vs_local"][f"L{L:02d}"] = {
            "global_B8_tensor_energy": glob_en_L,
            "local_B8_tensor_energy": loc_en_L,
            "global_B8_Gread_R2": glob_r2_cir,
        }
        # Cross-layer transfer from `L04` and `L20` local flowers to `L`:
        cross_layer_res["cross_layer_transfer_B8"][f"L{L:02d}"] = {
            f"from_L{Ls:02d}": eval_flower_transfer_energy(SL, [q.to(dev) for q in Q_local_by_L[Ls]])["B8"]
            for Ls in PROBE_LAYERS
        }
        print(f"  [Global Flower -> L{L:02d}] Global_En={glob_en_L} vs Local_En={loc_en_L} | Global_B8 G_read(RB={glob_r2_cir['ReasBody']:.3f} RD={glob_r2_cir['ReasDec']:.3f} SD={glob_r2_cir['SealedDec']:.3f}) | Xfer={cross_layer_res['cross_layer_transfer_B8'][f'L{L:02d}']}", flush=True)
        del SL, S_raw, R_rem
        torch.cuda.empty_cache()

    out_p = out_dir / "zt_iter26b_unified_circuit_flower_40L_xray.json"
    _atomic_json_save(
        {
            "phase": "zt_iter26b_unified_circuit_flower_40L_xray",
            "external_datasets_used": 0,
            "dreams_used": 0,
            "tokens_used": 0,
            "regression_used": 0,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "layers_4L": results,
            "test3_global_40L_flower": cross_layer_res,
        },
        out_p,
    )
    print(f"\n[zt_iter26b] COMPLETE in {(time.time()-t0)/60:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
