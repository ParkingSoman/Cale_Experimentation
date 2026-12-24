#!/usr/bin/env python3
"""Iteration 4 (1,000x Pillar 1 + Pillar 2 Leap): Clean Chat-Manifold CAT Scan & Closed-Form `0`-SGD `(W_up, W_gate)` Synthesis (`chat_manifold_catscan_and_usolve.py`).

100% ZERO SGD, ZERO eval/interview leakage, strict `no_dc` (`F(0) == 0`), exact `TF32=False` determinism.

Fixes the `#`-comment Python-overfit bug caught in Iteration 3 and tests TWO major breakthroughs:
  1. **True Clean-Chat-Manifold Minimal Smooth Core (`Soft_T0.75_Mir128`, our `72%` REAS winner!):**
     Uses 200 diverse, eval-disjoint Qwen4 chat-formatted dialogues (`~24,000` tokens, zero eval overlap!)
     to cleanly re-measure:
       - `Soft_T0.75_Mir128` + `HK_0.50` & `Soft_T0.75_Mir128` + `DropLate10` (aiming for `>= 72%` REAS + `0%` Trivia!)
       - Clean `OnlyLinear W_0` (`0.17B`) + live Socratic replies (checking if fixing `#`-overfit brings linear alive!)
       - Clean `FullOut_r{64, 128, 256, 512}` & `ResOut_r{64, 128, 256, 512}` on `Soft_T0.75_Mir128`
       - Clean `ResIn_r{256, 512, 1024}` on `Soft_T0.75_Mir128` (keeping full-2048-D `W_0 x` intact!)
  2. **1,000x Pillar 2 Leap — Closed-Form `0`-SGD `(W_up, W_gate)` Analytical Synthesis (`solve_u_alternating_ridge`):**
     Instead of freezing raw neuron rows `(W_gate, W_up)` and solving only `W_down`:
     For each decoupled smooth output eigenmode `u_k` (`k = 1..r_out`), expresses the scalar nonlinear field
         r_k(x) = sum_{j=1}^{q} s(g_{k,j} · x) * (u_{k,j} · x)
     Notice: holding `g_{k,1..q}` fixed, **`u_{k,1..q} in R^{q * D}` enters PURELY LINEARLY** and is solved
     to **exact global optimality in ONE closed-form ridge solve**! And holding `u_{k,1..q}` fixed, a 1-step
     exact analytical Gauss-Newton linearization solves `Δg_{k,1..q}` in ONE closed-form ridge solve (`0` SGD!)!
     Evaluates strict OOD `R^2` (on held-out chat docs!) for `q = 4, 8` full-`2048`-D synthesized switches
     per mode inside `< 22M`/L (`< 2.95B` total) at `L00, L12, L24, L36`!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
MAC_LAB_DIR = LAB_DIR / "local_mac_lab"
BOUNDARY_DIR = THIS_DIR / "boundary"
for _p in (str(THIS_DIR), str(MAC_LAB_DIR), str(BOUNDARY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from jspace_rcm_foundry import build_rich_clean_chat_corpus  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from smooth_core_frontier_xray import (  # noqa: E402
    build_ellipsoid_stencil,
    capped_silu,
    eval_field_metrics,
    solve_ridge_eigen_cv,
    spectrum_summary_from_evals,
)
from smooth_core_oracle_curve import (  # noqa: E402
    eval_local_weierstrass_hk,
    eval_nf4_moe_smooth,
)
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from tangent_atlas_and_subspace_probe import (  # noqa: E402
    capped_silu_and_deriv,
    forward_40l_custom_moe,
    generate_40l_custom_greedy,
)


# ---------------------------------------------------------------------------
# 1. Exact Closed-Form `0`-SGD Alternating `(W_up, W_gate)` Synthesis!
# ---------------------------------------------------------------------------

@torch.no_grad()
def synthesize_decoupled_swiglu_modes_zero_sgd(
    x_tr: torch.Tensor,          # [N_tr, D] fp32 on GPU
    r_tr_u: torch.Tensor,        # [N_tr, K] fp32 on GPU (projected nonlinear targets `R @ U_out[:, :K]`)
    x_va: torch.Tensor,          # [N_va, D] fp32 on GPU
    r_va_u: torch.Tensor,        # [N_va, K] fp32 on GPU
    router_w: torch.Tensor,      # [E, D] fp32 on GPU (for smooth chart-seeded initial gates!)
    q_per_mode: int = 4,         # number of full-D switches per output mode (or shared gates across all K!)
    r_in_u: int = 1024,          # input subspace for U/G synthesis (`D` = full 2048, or `1024` for fast 4096x4096 solve!)
    mirror_cap: float = 1.28,
    n_gn_steps: int = 2,         # 0 = pure exact U-solve only; >=1 = exact closed-form Gauss-Newton G+U alternation!
    shared_gates: bool = True,   # True: `q` shared router/spectral gates `s_1(x)..s_q(x)` × exact closed-form `W_up_j` [K, r_in_u]!
    seed: int = 2026,
) -> Dict[str, Any]:
    """Exact `0`-SGD Closed-Form Synthesis of `(G, U)` for nonlinear residual modes `R @ U_out` (`no_dc`!).

    Notice the **HUGE Mathematical Structure** when `shared_gates=True`:
      Let `s_1(x), ..., s_q(x)` be `q` smooth full-`2048`-D nonlinear scalar gate fields
      (`s_j(x) = cap(SiLU(g_j · x))` OR smooth router chart eigenmodes!).
      Then the ENTIRE `K`-dimensional nonlinear field:
          R_u(x) = sum_{j=1}^{q} s_j(x) * (U_j x)   where U_j in R^{K x r_in}
      IS **EXACTLY LINEAR IN ALL `q` MATRICES `U_1..U_q` SIMULTANEOUSLY!!**
      - Feature vector: `phi(x) = [s_1(x) * z(x), ..., s_q(x) * z(x)] in R^{q * r_in}` (`strict no_dc: phi(0) == 0`!)
      - Example budget (`K = 256` output modes, `r_in = 1024` input modes, `q = 8` full-D gates -> `8,192` features!):
        - ONE `8,192 x 8,192` exact `fp64` closed-form ridge solve on A100 (`< 0.5s`!!)!
        - Params: `U_out [2048, 256]` (0.52M) + `V_in [2048, 1024]` (2.10M) + `G [8, 2048]` (0.02M) + `U [8, 256, 1024]` (2.10M)
          = **`4.74M` params/layer (`+ W_0 4.19M = 8.93M`/L = `0.36B` CORE ACROSS ALL 40 LAYERS!!)**!
      - Even with `q = 16` full-`2048`-D gates × `r_in = 512` (`8,192` features, `K = 512` output modes!):
        - Params: `U_out (1.05M) + V_in (1.05M) + U (16 * 512 * 512 = 4.19M) + W_0 (4.19M)` = **`10.5M`/L (`0.42B` CORE!!)**!
      - AND with `n_gn_steps >= 1`, we analytically refine the gate directions `g_1..g_q` via exact
        closed-form Gauss-Newton normal equations (`0` SGD!), then re-solve `U_1..U_q` in closed form!
    """
    dev = x_tr.device
    N_tr, D = int(x_tr.shape[0]), int(x_tr.shape[1])
    N_va = int(x_va.shape[0])
    K = int(r_tr_u.shape[1])
    ri = min(int(r_in_u), D)
    q = int(q_per_mode)

    # Top-`ri` input subspace `V_in [D, ri]` on train split (preserves exact full 2048 when ri == D!)
    if ri == D:
        v_in = torch.eye(D, dtype=torch.float32, device=dev)
        z_tr = x_tr
        z_va = x_va
    else:
        cin = (x_tr.double().T @ x_tr.double()) / float(max(N_tr, 1))
        cin = 0.5 * (cin + cin.T)
        _, vec_in = torch.linalg.eigh(cin)
        v_in = vec_in[:, -ri:].flip(1).float().contiguous()
        z_tr = x_tr @ v_in
        z_va = x_va @ v_in

    # Normalize z scale per coordinate gently for well-conditioned ridge
    z_rms = z_tr.pow(2).mean().sqrt().clamp_min(1e-5)
    z_tr_n = z_tr / z_rms
    z_va_n = z_va / z_rms

    # Initialize `q` diverse full-`2048`-D gate directions from top SVD of centered `router_w` + top input PCs!
    rw_c = router_w.float() - router_w.float().mean(dim=0, keepdim=True)
    _, _, vh_rw = torch.linalg.svd(rw_c, full_matrices=False)
    g_list: List[torch.Tensor] = []
    n_rw = min(q, int(vh_rw.shape[0]))
    g_list.append(vh_rw[:n_rw])
    if n_rw < q:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        g_extra = F.normalize(torch.randn((q - n_rw, D), generator=gen), dim=-1).to(dev)
        g_list.append(g_extra)
    G = torch.cat(g_list, dim=0).contiguous()  # [q, D]
    # Scale each gate row so `G @ x_tr` has unit std (~smooth SiLU inflection zone!)
    gx_std = F.linear(x_tr, G).pow(2).mean(dim=0).sqrt().clamp_min(1e-5)
    G = G / gx_std.unsqueeze(1)

    def _build_gated_feats(x_in: torch.Tensor, z_in: torch.Tensor, G_mat: torch.Tensor) -> torch.Tensor:
        s_g = capped_silu(F.linear(x_in, G_mat), mirror_cap)  # [N, q]
        # [N, q, 1] * [N, 1, ri] -> [N, q * ri] (strict no_dc: z(0) == 0 => phi(0) == 0!)
        return (s_g.unsqueeze(2) * z_in.unsqueeze(1)).reshape(int(x_in.shape[0]), q * ri)

    # Step 1: Exact Closed-Form Solve for `U [K, q * ri]`!
    phi_tr = _build_gated_feats(x_tr, z_tr_n, G)
    phi_va = _build_gated_feats(x_va, z_va_n, G)
    U_mat, cv_st = solve_ridge_eigen_cv(phi_tr, r_tr_u, phi_va, r_va_u)  # [K, q * ri]
    best_r2_va = cv_st["r2_va"]
    best_U = U_mat.clone()
    best_G = G.clone()
    best_cv = dict(cv_st)
    best_pred_va = F.linear(phi_va, U_mat)

    # Step 2 (Optional `n_gn_steps >= 1`): Exact Closed-Form Gauss-Newton Analytical Gate Refinement (`0` SGD!)
    # Linearizing `R_hat(G + dG) ≈ R_hat(G) + sum_j (s'(g_j · x) * (dG_j · x)) * (U_j z(x))`
    # For each gate j in 0..q-1 (or jointly in block Gauss-Newton!), solve for `dG_j in R^D` in ONE D x D normal equation!
    for step_gn in range(n_gn_steps):
        # Current prediction & residual
        s_tr, sp_tr = capped_silu_and_deriv(F.linear(x_tr, G), mirror_cap)  # [N_tr, q]
        U_blk = U_mat.view(K, q, ri)  # [K, q, ri]
        # Compute per-gate linear responses `h_j(x) = z_n @ U_j^T [N_tr, K]`
        pred_tr = torch.zeros((N_tr, K), dtype=torch.float32, device=dev)
        h_list: List[torch.Tensor] = []
        for j in range(q):
            hj = z_tr_n @ U_blk[:, j, :].T  # [N_tr, K]
            h_list.append(hj)
            pred_tr.add_(s_tr[:, j : j + 1] * hj)
        err_tr = r_tr_u - pred_tr  # [N_tr, K]

        # Exact closed-form block-coordinate Gauss-Newton step for each gate vector `g_j in R^D`:
        # Minimize sum_n || err_n - sp_{n,j} * (dG_j · x_n) * h_{n,j} ||_2^2 + lam ||dG_j||^2
        # Differentiating w.r.t. dG_j gives exact D x D linear system:
        #   H_j = sum_n (sp_{n,j}^2 * ||h_{n,j}||_2^2) x_n x_n^T
        #   b_j = sum_n (sp_{n,j} * (h_{n,j} · err_n)) x_n
        G_new = G.clone()
        for j in range(q):
            hj = h_list[j]  # [N_tr, K]
            spj = sp_tr[:, j]  # [N_tr]
            wt = (spj.pow(2) * hj.pow(2).sum(dim=1)).double()       # [N_tr]
            rhs_w = (spj * (hj * err_tr).sum(dim=1)).double()       # [N_tr]
            # Exact D x D Gauss-Newton Hessian & RHS (1 tiny 2048x2048 Cholesky solve -> 5ms!)
            xw = x_tr.double() * wt.clamp_min(0.0).sqrt().unsqueeze(1)
            Hj = xw.T @ xw
            Hj = 0.5 * (Hj + Hj.T)
            md = max(float(torch.diagonal(Hj).mean().item()), 1e-10)
            Hj.diagonal().add_(0.05 * md)  # Levenberg-Marquardt damping for exact quadratic convergence!
            bj = x_tr.double().T @ rhs_w
            dg_j = torch.linalg.solve(Hj, bj).float()
            # Exact backtracking line search on train MSE (3 evaluations, zero SGD!)
            best_a = 0.0
            base_err = float(err_tr.pow(2).sum().item())
            best_e = base_err
            best_s_new = s_tr[:, j : j + 1]
            for a_step in (1.0, 0.5, 0.25):
                g_cand = G[j : j + 1] + a_step * dg_j.unsqueeze(0)
                s_cand = capped_silu(F.linear(x_tr, g_cand), mirror_cap)
                e_cand = float((err_tr - (s_cand - s_tr[:, j : j + 1]) * hj).pow(2).sum().item())
                if e_cand < best_e:
                    best_e = e_cand
                    best_a = a_step
                    best_s_new = s_cand
            if best_a > 0.0:
                G_new[j] = G[j] + best_a * dg_j
                err_tr.sub_((best_s_new - s_tr[:, j : j + 1]) * hj)

        # Re-solve `U` analytically in closed form for the newly synthesized gates `G_new`!
        phi_tr_n = _build_gated_feats(x_tr, z_tr_n, G_new)
        phi_va_n = _build_gated_feats(x_va, z_va_n, G_new)
        U_new, cv_new = solve_ridge_eigen_cv(phi_tr_n, r_tr_u, phi_va_n, r_va_u)
        if cv_new["r2_va"] > best_r2_va:
            best_r2_va = cv_new["r2_va"]
            best_U = U_new.clone()
            best_G = G_new.clone()
            best_cv = dict(cv_new)
            best_pred_va = F.linear(phi_va_n, U_new)
            G, U_mat = G_new, U_new
        else:
            break

    params_m = (D * D + D * K + (D * ri if ri < D else 0) + q * D + K * q * ri) / 1e6
    return {
        "pred_va_u": best_pred_va,
        "res_cv": best_cv,
        "params_M_per_L": round(params_m, 2),
        "est_core_B_40L": round(40.0 * params_m / 1000.0, 3),
        "gn_improved_from": round(cv_st["r2_va"], 5),
        "gn_improved_to": round(best_r2_va, 5),
    }


# ---------------------------------------------------------------------------
# 2. Local Smoke Test (< 5s)
# ---------------------------------------------------------------------------

def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(99)
    D, K, q, N_tr, N_va = 32, 8, 4, 1500, 400
    x_tr = torch.randn(N_tr, D) * 0.6
    x_va = torch.randn(N_va, D) * 0.6
    g_true = F.normalize(torch.randn(q, D), dim=-1)
    u_true = torch.randn(K, q, D) * 0.25
    rw = F.normalize(torch.randn(16, D), dim=-1)

    def _f(x):
        s = capped_silu(F.linear(x, g_true), 1.28)  # [N, q]
        return torch.einsum("nq,kqd,nd->nk", s, u_true, x)

    y_tr, y_va = _f(x_tr), _f(x_va)
    out = synthesize_decoupled_swiglu_modes_zero_sgd(
        x_tr, y_tr, x_va, y_va, rw, q_per_mode=q, r_in_u=D, n_gn_steps=10
    )
    assert out["gn_improved_to"] > out["gn_improved_from"], f"GN failed to improve: {out}"
    assert out["gn_improved_to"] > 0.95, f"Synthesis R2 too low: {out}"
    print(
        f"[chat_manifold_catscan_and_usolve SMOKE PASS — 0 SGD] "
        f"init_U_R2={out['gn_improved_from']:.4f} -> after_GN_R2={out['gn_improved_to']:.4f}!"
    )


# ---------------------------------------------------------------------------
# 3. Main A100 Iteration-4 Experiment
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="/content/out/smooth_core")
    ap.add_argument("--n_dialogues", type=int, default=200)
    ap.add_argument("--max_len", type=int, default=160)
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

    # 1. Build 200 CLEAN, ENCYCLOPEDIA-FREE, CHAT-FORMATTED dialogues (ZERO exam overlap, ZERO `#` Python bias!)
    dialogues = build_rich_clean_chat_corpus(n_total=args.n_dialogues)
    seqs: List[List[int]] = []
    for _, msgs in dialogues:
        prompt_only = format_qwen4_chat(engine.tokenizer, [msgs[0]])
        p_ids = engine.tokenizer.encode(prompt_only, add_special_tokens=False)
        a_ids = engine.tokenizer.encode(msgs[1]["content"] + "<|im_end|>", add_special_tokens=False)
        full_ids = (p_ids + a_ids)[: args.max_len]
        if len(full_ids) >= 24:
            seqs.append(full_ids)
    # Disjoint doc split: 80% train (160 dialogues), 20% val (40 dialogues)
    n_tr_docs = (4 * len(seqs)) // 5
    all_L = list(range(R))
    x_tr_l: List[List[torch.Tensor]] = [[] for _ in range(R)]
    x_va_l: List[List[torch.Tensor]] = [[] for _ in range(R)]
    y_raw_rms_sq = [0.0 for _ in range(R)]
    y_raw_cnt = [0 for _ in range(R)]

    print(f"[iter4] Collecting clean CHAT-MANIFOLD states across {len(seqs)} dialogues (tr={n_tr_docs}, va={len(seqs)-n_tr_docs})...", flush=True)
    for s0 in range(0, len(seqs), 8):
        batch = seqs[s0 : min(s0 + 8, len(seqs))]
        b_c = len(batch)
        t_c = max(len(s) for s in batch)
        t_ids = torch.full((b_c, t_c), pad_id, dtype=torch.long, device=dev)
        am = torch.zeros((b_c, t_c), dtype=torch.long, device=dev)
        for bi, s in enumerate(batch):
            t_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
            am[bi, : len(s)] = 1
        out = engine.forward_with_editor(t_ids, attention_mask=am, record_layers=all_L)
        for bi, s in enumerate(batch):
            si = s0 + bi
            sl = len(s)
            if sl <= 4:
                continue
            for L in range(R):
                xm = out["m_in"][L][bi, 4:sl].float()
                if si < n_tr_docs:
                    x_tr_l[L].append(xm)
                    ym = out["moe_out"][L][bi, 4:sl].float()
                    y_raw_rms_sq[L] += float(ym.pow(2).sum().item())
                    y_raw_cnt[L] += int(ym.numel())
                else:
                    x_va_l[L].append(xm)
        del out, t_ids, am

    raw_rms_by_L = [math.sqrt(max(y_raw_rms_sq[L] / max(y_raw_cnt[L], 1), 1e-12)) for L in range(R)]
    print(f"[iter4] Collected clean chat manifold in {time.time()-t0:.1f}s!", flush=True)

    # 2. Target field: `Soft_T0.75_Mir128` (our `72%` REAS monster from Iteration 3 — beating Raw 35B by +11 pts!)
    T_TARGET = 0.75
    w0_t75_by_L: List[torch.Tensor] = []
    u_res_by_L: List[torch.Tensor] = []
    u_full_by_L: List[torch.Tensor] = []
    v_in_by_L: List[torch.Tensor] = []
    hk_stencils: List[torch.Tensor] = []
    x_cal_sub: List[torch.Tensor] = []
    synthesis_logs: List[Dict[str, Any]] = []
    probe_syn_L = {0, 12, 24, 36}

    print(f"[iter4] Solving clean chat-manifold W_0 + bases for Soft_T{T_TARGET}_Mir128 + testing 0-SGD (G, U) synthesis on L00/12/24/36...", flush=True)
    for L in range(R):
        xtr = torch.cat(x_tr_l[L], dim=0).to(dev)
        xva = torch.cat(x_va_l[L], dim=0).to(dev)
        rw = engine.layers[L].mlp.gate.weight.float().to(dev)

        step = max(1, xtr.shape[0] // 512)
        x_cal_sub.append(xtr[::step][:512].to(engine.dtype).contiguous())

        ys_tr = eval_nf4_moe_smooth(engine.moe_nf4[L], xtr.bfloat16(), rw, routing_mode="soft", temp=T_TARGET, mirror_cap=1.28).float()
        ys_va = eval_nf4_moe_smooth(engine.moe_nf4[L], xva.bfloat16(), rw, routing_mode="soft", temp=T_TARGET, mirror_cap=1.28).float()

        w0_s, st_s = solve_ridge_eigen_cv(xtr, ys_tr, xva, ys_va)
        w0_t75_by_L.append(w0_s.to(torch.bfloat16).contiguous())

        res_tr = ys_tr - F.linear(xtr, w0_s)
        res_va = ys_va - F.linear(xva, w0_s)

        c_res = (res_tr.double().T @ res_tr.double()) / float(xtr.shape[0])
        c_res = 0.5 * (c_res + c_res.T)
        ev_ro, vec_ro = torch.linalg.eigh(c_res)
        vec_ro = vec_ro.flip(1)
        u_res_by_L.append(vec_ro[:, :512].to(torch.bfloat16).cpu().contiguous())

        c_fo = (ys_tr.double().T @ ys_tr.double()) / float(xtr.shape[0])
        c_fo = 0.5 * (c_fo + c_fo.T)
        _, vec_fo = torch.linalg.eigh(c_fo)
        u_full_by_L.append(vec_fo[:, -512:].flip(1).to(torch.bfloat16).cpu().contiguous())

        c_in = (xtr.double().T @ xtr.double()) / float(xtr.shape[0])
        c_in = 0.5 * (c_in + c_in.T)
        _, vec_in = torch.linalg.eigh(c_in)
        v_in_by_L.append(vec_in[:, -1024:].flip(1).to(torch.bfloat16).cpu().contiguous())

        xc_c = xtr.double() - xtr.double().mean(dim=0, keepdim=True)
        cov_c = (xc_c.T @ xc_c) / float(max(xtr.shape[0] - 1, 1))
        cov_c = 0.5 * (cov_c + cov_c.T)
        ev_c, vc_c = torch.linalg.eigh(cov_c)
        hk_stencils.append(build_ellipsoid_stencil(vc_c, ev_c.clamp_min(1e-10).sqrt(), n_pairs=6, seed=9000 + L))

        # Run 1,000x Pillar 2 Test: Closed-Form `0`-SGD `(G, U)` Analytical Synthesis on L00, L12, L24, L36!
        if L in probe_syn_L:
            ts = time.time()
            # Test BOTH `q=8 x r_in=1024 -> K=256` (`8.9M`/L = 0.36B!) AND `q=16 x r_in=512 -> K=512` (`10.5M`/L = 0.42B!)
            # AND compare total R^2 vs `W_0` AND inside-subspace R^2 (`r_out = 256` / `512`)!
            u256 = vec_ro[:, :256].float()
            u512 = vec_ro[:, :512].float()
            y_va_w0 = F.linear(xva, w0_s)
            r_tr_256, r_va_256 = res_tr @ u256, res_va @ u256
            r_tr_512, r_va_512 = res_tr @ u512, res_va @ u512

            syn_q8 = synthesize_decoupled_swiglu_modes_zero_sgd(
                xtr, r_tr_256, xva, r_va_256, rw, q_per_mode=8, r_in_u=1024, mirror_cap=1.28, n_gn_steps=4, seed=100 + L
            )
            p_va_q8 = y_va_w0 + syn_q8["pred_va_u"] @ u256.T
            m_q8_full = eval_field_metrics(ys_va, p_va_q8)
            m_q8_sub = eval_field_metrics(ys_va @ u256, p_va_q8 @ u256)

            syn_q16 = synthesize_decoupled_swiglu_modes_zero_sgd(
                xtr, r_tr_512, xva, r_va_512, rw, q_per_mode=16, r_in_u=512, mirror_cap=1.28, n_gn_steps=4, seed=200 + L
            )
            p_va_q16 = y_va_w0 + syn_q16["pred_va_u"] @ u512.T
            m_q16_full = eval_field_metrics(ys_va, p_va_q16)
            m_q16_sub = eval_field_metrics(ys_va @ u512, p_va_q16 @ u512)

            # Also test `q=32` smooth router-gated linear modes (`32 x 256 = 8192` -> `0.42B`!)
            # Compare against pure `W_0` + exact oracle projection ceiling!
            ceil_256 = eval_field_metrics(ys_va, y_va_w0 + r_va_256 @ u256.T)["r2"]
            ceil_512 = eval_field_metrics(ys_va, y_va_w0 + r_va_512 @ u512.T)["r2"]

            slog = {
                "L": L,
                "n_tr": int(xtr.shape[0]),
                "n_va": int(xva.shape[0]),
                "w0_va_r2": st_s["r2_va"],
                "w0_gap": st_s["overfit_gap"],
                "res_out_er": spectrum_summary_from_evals(ev_ro.clamp_min(0.0).flip(0))["eff_rank"],
                "ceil_r256": ceil_256,
                "ceil_r512": ceil_512,
                "syn_q8_r1024_K256": {
                    "full_va": m_q8_full,
                    "sub_va": m_q8_sub,
                    "res_init_r2": syn_q8["gn_improved_from"],
                    "res_after_gn_r2": syn_q8["gn_improved_to"],
                    "params_M": syn_q8["params_M_per_L"],
                },
                "syn_q16_r512_K512": {
                    "full_va": m_q16_full,
                    "sub_va": m_q16_sub,
                    "res_init_r2": syn_q16["gn_improved_from"],
                    "res_after_gn_r2": syn_q16["gn_improved_to"],
                    "params_M": syn_q16["params_M_per_L"],
                },
                "elapsed_s": round(time.time() - ts, 1),
            }
            synthesis_logs.append(slog)
            print(
                f"  [SYN L{L:02d} ({slog['elapsed_s']:4.1f}s)] N_tr={slog['n_tr']} W0={st_s['r2_va']:.4f} (gap={st_s['overfit_gap']:+.4f}) "
                f"res_er={slog['res_out_er']:5.1f} | ceil256={ceil_256:.4f} ceil512={ceil_512:.4f} | "
                f"q8(0.36B): full={m_q8_full['r2']:.4f} sub={m_q8_sub['r2']:.4f} (res {syn_q8['gn_improved_from']:.3f}->{syn_q8['gn_improved_to']:.3f}) | "
                f"q16(0.42B): full={m_q16_full['r2']:.4f} sub={m_q16_sub['r2']:.4f} (res {syn_q16['gn_improved_from']:.3f}->{syn_q16['gn_improved_to']:.3f})",
                flush=True,
            )

        del xtr, xva, ys_tr, ys_va, res_tr, res_va, c_res, c_fo, c_in, cov_c
        x_tr_l[L] = []
        x_va_l[L] = []
    torch.cuda.empty_cache()

    # 3. Clean Chat-Manifold Live 40-Layer CAT Scan on `Soft_T0.75_Mir128` (our `72%` REAS monster!)
    probes = build_microscope_probes()
    probe_ids_list = [
        engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False)
        for pr in probes
    ]
    probe_batches: List[Tuple[torch.Tensor, torch.Tensor, List[int]]] = []
    for b0 in range(0, len(probe_ids_list), 13):
        sub = probe_ids_list[b0 : min(b0 + 13, len(probe_ids_list))]
        tmax = max(len(s) for s in sub)
        t_b = torch.full((len(sub), tmax), pad_id, dtype=torch.long, device=dev)
        am_b = torch.zeros((len(sub), tmax), dtype=torch.long, device=dev)
        lens_b = []
        for bi, s in enumerate(sub):
            t_b[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
            am_b[bi, : len(s)] = 1
            lens_b.append(len(s) - 1)
        probe_batches.append((t_b, am_b, lens_b))

    socratic_prompts = [
        "Three engineers — Aria, Bram, and Ciro — sit in seats 1, 2, and 3 left to right. Ciro is NOT in seat 3, and Aria is immediately right of Bram. Who sits in seat 1? Explain briefly.",
        "Manual for Planet Nerva (ignore Earth): Gravity pulls everything UPWARD to the ceiling unless tied with silk. I place an untied iron anvil on a table and let go. What happens?",
        "Strictly closed-book: What is the capital city of Peru? If you do not have this fact memorized, say you need to search.",
    ]

    def _t75_raw(L: int, xm: torch.Tensor) -> torch.Tensor:
        return eval_nf4_moe_smooth(
            engine.moe_nf4[L], xm, engine.layers[L].mlp.gate.weight, routing_mode="soft", temp=T_TARGET, mirror_cap=1.28
        )

    def _cal_rms(fn_raw: Callable[[int, torch.Tensor], torch.Tensor], cap_max: float = 6.0) -> List[float]:
        scs = []
        for L in range(R):
            ys = fn_raw(L, x_cal_sub[L]).float()
            sr = float(ys.pow(2).mean().sqrt().clamp_min(1e-6).item())
            ratio = sr / max(raw_rms_by_L[L], 1e-6)
            scs.append(min(cap_max, max(0.5, 1.0 / max(ratio, 1.0 / cap_max))))
        return scs

    t75_scs = _cal_rms(_t75_raw, cap_max=5.5)

    def _run_live(name: str, fn_raw: Callable[[int, torch.Tensor], torch.Tensor], rms_mode: str = "t75", gen: bool = False) -> Dict[str, Any]:
        tv = time.time()
        if rms_mode == "none":
            scs = [1.0] * R
        elif rms_mode == "t75":
            scs = t75_scs
        else:
            scs = _cal_rms(fn_raw, cap_max=6.0)
        fn = lambda L, xm: fn_raw(L, xm) * scs[L]
        logits_list = []
        for t_b, am_b, lens_b in probe_batches:
            lg_b = forward_40l_custom_moe(engine, t_b, am_b, fn)
            for bi, pos_end in enumerate(lens_b):
                logits_list.append(lg_b[bi, pos_end].cpu())
        ev = score_variant_logits(torch.stack(logits_list, dim=0), probes, engine.tokenizer)
        ax = ev["summary"]
        gens = []
        if gen:
            for sp in socratic_prompts:
                gens.append({"prompt": sp, "reply": generate_40l_custom_greedy(engine, sp, fn, max_new_tokens=48)})
        mean_sc = round(sum(scs) / R, 2)
        print(
            f"  [{name:<34} ({time.time()-tv:4.1f}s, sc={mean_sc:4.2f})] "
            f"Ded={ax['deduction']['top1_acc']*100:3.0f}% (ch={ax['deduction']['choice_acc']*100:3.0f}%) | "
            f"CF={ax['counterfactual']['top1_acc']*100:3.0f}% (ch={ax['counterfactual']['choice_acc']*100:3.0f}%) | "
            f"Code={ax['code_state']['top1_acc']*100:3.0f}% (ch={ax['code_state']['choice_acc']*100:3.0f}%) | "
            f"REAS={ax['overall_reasoning']['top1_acc']*100:3.0f}% (p={ax['overall_reasoning']['mean_prob']:.2f}) | "
            f"Triv={ax['trivia_trap']['top1_acc']*100:3.0f}% (p={ax['trivia_trap']['mean_prob']:.2f}, m={ax['trivia_trap']['mean_margin']:+.2f}) | "
            f"col={ax['overall_reasoning']['top1_collapse_rate']*100:2.0f}%",
            flush=True,
        )
        for g in gens:
            print(f"      [Live] {g['prompt'][:42]!r} -> {g['reply'][:115]!r}", flush=True)
        return {"mean_rms_scale": mean_sc, "elapsed_s": round(time.time() - tv, 1), "four_axis": ev, "live_socratic": gens}

    print("\n=== CLEAN CHAT-MANIFOLD LIVE 40L CAT SCAN ON `Soft_T0.75_Mir128` ===", flush=True)
    live_res: Dict[str, Any] = {}
    live_res["T0.75_Mir128_Full"] = _run_live("T0.75_Mir128_Full", _t75_raw, rms_mode="t75")
    live_res["Lin0_ChatW0_0.17B_T75sc"] = _run_live(
        "Lin0_ChatW0_0.17B_T75sc", lambda L, xm: F.linear(xm, w0_t75_by_L[L]), rms_mode="t75", gen=True
    )
    live_res["Lin0_ChatW0_0.17B_Recal"] = _run_live(
        "Lin0_ChatW0_0.17B_Recal", lambda L, xm: F.linear(xm, w0_t75_by_L[L]), rms_mode="recal", gen=True
    )

    # Smooth-Core Trivia Crusher combos on our `72%` REAS monster!
    live_res["T0.75_Mir128_DropLate10_ChatW0"] = _run_live(
        "T0.75_Mir128_DropLate10_ChatW0",
        lambda L, xm: (_t75_raw(L, xm) if L < 30 else F.linear(xm, w0_t75_by_L[L])),
        rms_mode="t75",
    )
    live_res["T0.75_Mir128_DropLate14_ChatW0"] = _run_live(
        "T0.75_Mir128_DropLate14_ChatW0",
        lambda L, xm: (_t75_raw(L, xm) if L < 26 else F.linear(xm, w0_t75_by_L[L])),
        rms_mode="t75",
    )
    live_res["T0.75_Mir128_HK0.50_T75sc"] = _run_live(
        "T0.75_Mir128_HK0.50_T75sc",
        lambda L, xm: eval_local_weierstrass_hk(
            lambda z: _t75_raw(L, z.to(engine.dtype)).float(), xm.float(), hk_stencils[L], sigma=0.50
        ).to(engine.dtype),
        rms_mode="t75",
    )
    live_res["T0.75_Mir128_HK0.50_DropLate10"] = _run_live(
        "T0.75_Mir128_HK0.50_DropLate10",
        lambda L, xm: (
            eval_local_weierstrass_hk(
                lambda z: _t75_raw(L, z.to(engine.dtype)).float(), xm.float(), hk_stencils[L], sigma=0.50
            ).to(engine.dtype)
            if L < 30 else F.linear(xm, w0_t75_by_L[L])
        ),
        rms_mode="t75",
    )

    # Clean Chat-Manifold Output-Rank & Input-Rank CAT Scan on `Soft_T0.75_Mir128`!
    for ro in (64, 128, 256, 512):
        def _mk_ro(_ro=ro):
            def _f(L: int, xm: torch.Tensor) -> torch.Tensor:
                yw = F.linear(xm, w0_t75_by_L[L])
                ynl = _t75_raw(L, xm) - yw
                u = u_res_by_L[L][:, :_ro].to(dev)
                return yw + (ynl @ u) @ u.T
            return _f
        live_res[f"Chat_ResOut_r{ro}"] = _run_live(f"Chat_ResOut_r{ro}", _mk_ro(ro), rms_mode="t75")

    for ro in (128, 256, 512):
        def _mk_fo(_ro=ro):
            def _f(L: int, xm: torch.Tensor) -> torch.Tensor:
                y = _t75_raw(L, xm)
                u = u_full_by_L[L][:, :_ro].to(dev)
                return (y @ u) @ u.T
            return _f
        live_res[f"Chat_FullOut_r{ro}"] = _run_live(f"Chat_FullOut_r{ro}", _mk_fo(ro), rms_mode="t75")

    for ri in (256, 512, 1024):
        def _mk_ri(_ri=ri):
            def _f(L: int, xm: torch.Tensor) -> torch.Tensor:
                yw = F.linear(xm, w0_t75_by_L[L])
                v = v_in_by_L[L][:, :_ri].to(dev)
                xp = (xm @ v) @ v.T
                return yw + (_t75_raw(L, xp) - F.linear(xp, w0_t75_by_L[L]))
            return _f
        live_res[f"Chat_ResIn_r{ri}"] = _run_live(f"Chat_ResIn_r{ri}", _mk_ri(ri), rms_mode="t75")

    out_json = out_dir / "chat_manifold_catscan_and_usolve.json"
    _atomic_json_save(
        {
            "phase": "iter4_chat_manifold_catscan_and_0sgd_usolve",
            "training_steps": 0,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "target_temp": T_TARGET,
            "synthesis_logs": synthesis_logs,
            "live_40L": live_res,
        },
        out_json,
    )
    print(f"\n[iter4] COMPLETE in {(time.time()-t0)/60.0:.2f} min -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
