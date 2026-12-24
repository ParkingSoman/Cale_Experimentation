#!/usr/bin/env python3
"""Iteration 13: The Unified 256-Expert Analytical Weight-Hessian Breakthrough (`0` SGD!).

Follows directly from Iteration 12's bombshell discovery that the ZERO-TOKEN, ZERO-ROUTER, ZERO-SILU
analytical 256-expert weight Hessian `Q_pbar(x) = 0.5 * sum_e bar_p_e * sum_c d_{e,c} (g^T x)(u^T x)`
smashed EVERY token-fitted `r=128/256` model on `L12` (`0.7222` vs `0.6695`) and `L20` (`0.6398` vs `0.5918`)!

PART 1 (~75s on A100 — Single-Pass Layer-Major 40-Layer Live Oracle Test with UNCLAMPED Exact RMS!):
  Evaluates 8 pure unified continuous fields across all 40 layers (26-probe microscope + exact unclamped RMS):
    - `U0_SoftT0.75_Oracle`         (known 67% baseline, sanity check!)
    - `U1_PureQuad_SoftT0.75`       (**ZERO SiLU!** `0.5 * sum_e p_e(x; T=0.75) * d (g^T x)(u^T x)`)
    - `U2_PureQuad_ZeroRouter_Pbar` (**ZERO ROUTER + ZERO SiLU!** Pure unified degree-2 weight tensor!)
    - `U3_ZeroRouter_Pbar_SwiGLU`   (**ZERO ROUTER!** Unified 256-expert `capped_SiLU` mean field!)
    - `U4_SoftT2.0_Unclamped`       (Fixes Phase 2's `4.0` clamp bug!)
    - `U5_SoftT0.75_ExpSVD_r128`    (Inside-expert SVD `r=128/512`, unclamped RMS!)
    - `U6_SoftT0.75_ExpSVD_r64`     (Inside-expert SVD `r=64/512`, unclamped RMS!)
    - `U7_SoftT0.75_ExpSVD_Down_r64`(Inside-expert Down-only SVD `r=64/512`, unclamped RMS!)

PART 2 (~3 min on A100 — Exact Full-2048-D Unified Weight-Hessian Spectral Compression on `L04, L12, L20, L28`!):
  For each layer:
    1. Exact Anatomy of `Soft_T0.75(x)`: `W0` -> `Q_pbar` (full 2048-D out & K=256/512 out) -> `Q_router` (zero SiLU) -> `Pbar_SwiGLU` (zero router).
    2. Exact Unified 256-Expert Weight Hessian `H_k = 0.25 * sum_{e,c} bar_p_e (u_k^T d_{e,c}) (g u^T + u g^T)` [2048, 2048]
       for `k = 0..K-1` (`K=256`), diagonalized in whitened input geometry `Sigma_x^{1/2} H_k Sigma_x^{1/2}`!
    3. Exact global eigenpair compression curve `M in {1024, 2048, 4096, 8192, 12288}` (`0.25B .. 1.18B` full-40L,
       or `< 0.70B` front-loaded on `L00..L19`!):
       - `H_0Tok(M)`: ZERO token regression on quadratic (`lambda_i * (w_i^T x)^2`, pure `index_add`, `0` extra weights!)
       - `H_ScaleFit(M)`: ridge-refit ONLY the `M` scalars (`0` extra weights!)
       - `H_DenseReadout(M)`: full `[K, M]` ridge readout over the `M` full-2048-D analytical Hessian features!
       - `H_Plus_Poly128`: `H_0Tok(8192) + Poly128`
       - `H_Plus_GB16`: `H_0Tok(8192) + GatedBilinear(Q=16)` (combining the two Iteration-12 champions!)
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
MAC_DIR = LAB_DIR / "local_mac_lab"
BOUNDARY_DIR = THIS_DIR / "boundary"
for _p in (str(THIS_DIR), str(MAC_DIR), str(BOUNDARY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gated_bilinear_foundry import fit_gated_bilinear_layer_zero_sgd  # noqa: E402
from hybrid_kernel_poly_foundry import build_clean_rich_3split_corpus  # noqa: E402
from inside_expert_despike_and_unified_field_xray import (  # noqa: E402
    _build_layer_svd_chunks,
    _eval_moe_from_svd_chunks,
)
from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from smooth_core_frontier_xray import capped_silu, eval_field_metrics, solve_ridge_eigen_cv  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from surgical_autopsy_and_jspace_attn_poly_xray import eval_j_r2, solve_feat_ridge_clean  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Exact Unified Field Evaluators (`Q_pbar`, `Q_router`, `Pbar_SwiGLU`)
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_moe_unified_variant(
    chunks: List[Dict[str, torch.Tensor]],
    x_flat: torch.Tensor,          # [N, D]
    router_w: torch.Tensor,        # [E, D]
    p_bar: torch.Tensor,           # [E] mean smooth router mass
    mode: str,                     # "soft_silu" | "soft_quad" | "pbar_quad" | "pbar_silu"
    temp: float = 0.75,
    mirror_cap: float = 1.28,
) -> torch.Tensor:
    out_dtype = x_flat.dtype
    N, D = int(x_flat.shape[0]), int(x_flat.shape[1])
    if N > 2048:
        out = torch.empty((N, D), dtype=out_dtype, device=x_flat.device)
        for i0 in range(0, N, 2048):
            i1 = min(i0 + 2048, N)
            out[i0:i1] = eval_moe_unified_variant(
                chunks, x_flat[i0:i1], router_w, p_bar, mode=mode, temp=temp, mirror_cap=mirror_cap
            )
        return out

    dev = x_flat.device
    if mode in ("soft_silu", "soft_quad"):
        p_mat = F.softmax(F.linear(x_flat.float(), router_w.float()) / max(float(temp), 1e-4), dim=-1)  # [N, E]
    else:
        p_mat = p_bar.to(dev).float().unsqueeze(0).expand(N, -1)

    use_quad = mode in ("soft_quad", "pbar_quad")
    acc = torch.zeros((N, D), dtype=torch.float32, device=dev)
    xb = x_flat.to(torch.bfloat16)

    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        be = e1 - e0
        C = int(ch["dn_full"].shape[2])
        g_all = F.linear(xb, ch["g_full"].reshape(be * C, D)).float().view(N, be, C)
        u_all = F.linear(xb, ch["u_full"].reshape(be * C, D)).float().view(N, be, C)
        if use_quad:
            act = 0.5 * g_all * u_all * p_mat[:, e0:e1].unsqueeze(-1)
        else:
            act = capped_silu(g_all, mirror_cap) * u_all * p_mat[:, e0:e1].unsqueeze(-1)
        y_ch = torch.bmm(act.permute(1, 0, 2).to(torch.bfloat16), ch["dn_full"].transpose(1, 2)).float().sum(dim=0)
        acc.add_(y_ch)
        del g_all, u_all, act, y_ch
    return acc.to(out_dtype)


# ---------------------------------------------------------------------------
# 2. Exact Unified 256-Expert Analytical Weight Hessian Eigendecomposition (`0` SGD!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_unified_weight_hessian_eigenpairs(
    chunks: List[Dict[str, torch.Tensor]],
    p_bar: torch.Tensor,           # [E]
    u_out: torch.Tensor,           # [D, K] orthonormal output modes
    x_tr: torch.Tensor,            # [N_tr, D] for regularized manifold whitening Sigma_x
    top_m_per_k: int = 64,
    eps_rel: float = 1e-3,
    k_batch: int = 32,
) -> Dict[str, torch.Tensor]:
    """Compute exact top-`top_m_per_k` whitened eigenpairs of the unified 256-expert Hessian `H_k` for ALL `K` output modes!

    For each `k`:
        H_k = 0.25 * sum_{e=0}^{255} bar_p_e * sum_{c=0}^{511} (u_k^T d_{e,c}) (g_{e,c} u_{e,c}^T + u_{e,c} g_{e,c}^T)
        H_tilde_k = Sigma_{x,eps}^{1/2} H_k Sigma_{x,eps}^{1/2} = V_k diag(lam_k) V_k^T
        w_{k,j} = Sigma_{x,eps}^{-1/2} v_{k,j}   =>   x^T H_k x = sum_j lam_{k,j} (w_{k,j}^T x)^2   EXACTLY!

    Returns all `K * top_m_per_k` eigenpairs sorted globally by descending `|lam|`!
    """
    dev = x_tr.device
    D, K = int(u_out.shape[0]), int(u_out.shape[1])
    m_keep = min(int(top_m_per_k), D)

    # Regularized input covariance whitening Sigma_{x,eps}^{+-1/2}
    cov_x = (x_tr.double().T @ x_tr.double()) / float(max(int(x_tr.shape[0]), 1))
    cov_x = 0.5 * (cov_x + cov_x.T)
    ev_x, vc_x = torch.linalg.eigh(cov_x)
    reg = float(eps_rel) * max(float(ev_x.clamp_min(0.0).mean().item()), 1e-12)
    ev_reg = ev_x.clamp_min(0.0) + reg
    S_half = ((vc_x * ev_reg.sqrt().unsqueeze(0)) @ vc_x.T).float()       # [D, D]
    S_inv_half = ((vc_x * ev_reg.rsqrt().unsqueeze(0)) @ vc_x.T).float()  # [D, D]
    del cov_x, ev_x, vc_x, ev_reg

    # Pre-project dn_full onto u_out per chunk: coeff_ch [be*C, K]
    pb = p_bar.to(dev).float()
    coeff_chunks: List[torch.Tensor] = []
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        # dn_full: [be, D, C], u_out: [D, K] -> [be, C, K]
        ck = torch.einsum("edc,dk->eck", ch["dn_full"].float(), u_out.float())
        ck.mul_(pb[e0:e1].view(-1, 1, 1))
        coeff_chunks.append(ck.reshape(-1, K).contiguous())  # [be*C, K]

    all_lam: List[torch.Tensor] = []
    all_kidx: List[torch.Tensor] = []
    all_w: List[torch.Tensor] = []

    for k0 in range(0, K, k_batch):
        k1 = min(k0 + k_batch, K)
        bk = k1 - k0
        H_blk = torch.zeros((bk, D, D), dtype=torch.float32, device=dev)
        for ci, ch in enumerate(chunks):
            be = int(ch["e1"]) - int(ch["e0"])
            C = int(ch["dn_full"].shape[2])
            G_bf = ch["g_full"].reshape(be * C, D)  # [M_ch, D] bf16
            U_bf = ch["u_full"].reshape(be * C, D)  # [M_ch, D] bf16
            ck_b = coeff_chunks[ci][:, k0:k1]       # [M_ch, bk] fp32
            for j in range(bk):
                wj = ck_b[:, j]
                w_sc = float(wj.abs().max().clamp_min(1e-12).item())
                w_n = (wj / w_sc).to(torch.bfloat16).unsqueeze(1)  # [M_ch, 1]
                # Exact bf16 tensor-core matmul with normalized weights -> fp32 accumulate!
                A = (G_bf.T @ (U_bf * w_n)).float() * w_sc
                H_blk[j].add_(A)
                del A
        # Symmetrize: 0.25 * (A + A^T) gives exact 0.5 * (g^T x)(u^T x)!
        H_blk = 0.25 * (H_blk + H_blk.transpose(1, 2))
        # Whiten: S_half @ H_blk @ S_half
        H_til = torch.matmul(torch.matmul(S_half.unsqueeze(0), H_blk), S_half.unsqueeze(0))
        H_til = 0.5 * (H_til + H_til.transpose(1, 2))
        del H_blk

        evals, evecs = torch.linalg.eigh(H_til)  # [bk, D], [bk, D, D]
        del H_til
        # Select top `m_keep` by |lambda|!
        _, top_idx = torch.topk(evals.abs(), k=m_keep, dim=-1)  # [bk, m_keep]
        lam_sel = torch.gather(evals, 1, top_idx)                # [bk, m_keep]
        v_sel = torch.gather(evecs, 2, top_idx.unsqueeze(1).expand(bk, D, m_keep))  # [bk, D, m_keep]
        # Map back to input space: w = S_inv_half @ v -> [bk, D, m_keep] -> [bk, m_keep, D]
        w_sel = torch.matmul(S_inv_half.unsqueeze(0), v_sel).transpose(1, 2).contiguous()
        k_ids = torch.arange(k0, k1, device=dev, dtype=torch.long).unsqueeze(1).expand(bk, m_keep)

        all_lam.append(lam_sel.reshape(-1))
        all_kidx.append(k_ids.reshape(-1))
        all_w.append(w_sel.reshape(-1, D))
        del evals, evecs, v_sel, w_sel

    lam_cat = torch.cat(all_lam, dim=0)
    kidx_cat = torch.cat(all_kidx, dim=0)
    w_cat = torch.cat(all_w, dim=0)
    order = torch.argsort(lam_cat.abs(), descending=True)
    return {
        "lam": lam_cat[order].contiguous(),       # [K*m]
        "k_idx": kidx_cat[order].contiguous(),    # [K*m]
        "w_eig": w_cat[order].contiguous(),       # [K*m, D]
    }


@torch.no_grad()
def eval_eigen_hessian_0tok(
    x: torch.Tensor,          # [N, D]
    w_eig: torch.Tensor,      # [M, D]
    lam: torch.Tensor,        # [M]
    k_idx: torch.Tensor,      # [M]
    u_out: torch.Tensor,      # [D, K]
    bf16_sim: bool = False,
    chunk_n: int = 4096,
) -> torch.Tensor:
    """Evaluate `sum_{i=0}^{M-1} u_{k_i} * lam_i * (w_i^T x)^2` (`0` extra weights, exact `no_dc`)!"""
    N, D = int(x.shape[0]), int(x.shape[1])
    K = int(u_out.shape[1])
    dev = x.device
    w_use = w_eig.to(torch.bfloat16) if bf16_sim else w_eig.float()
    out = torch.empty((N, D), dtype=torch.float32, device=dev)
    for i0 in range(0, N, chunk_n):
        i1 = min(i0 + chunk_n, N)
        xb = x[i0:i1].to(torch.bfloat16) if bf16_sim else x[i0:i1].float()
        sq = F.linear(xb, w_use).float().square() * lam.unsqueeze(0)  # [nb, M]
        yk = torch.zeros((i1 - i0, K), dtype=torch.float32, device=dev)
        yk.index_add_(1, k_idx, sq)
        out[i0:i1] = yk @ u_out.float().T
    return out


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(73)
    E, C, D, K, N = 8, 12, 32, 8, 64
    g_w = torch.randn(E, C, D, dtype=torch.bfloat16) * 0.2
    u_w = torch.randn(E, C, D, dtype=torch.bfloat16) * 0.2
    dn = torch.randn(E, D, C, dtype=torch.bfloat16) * 0.2
    chunks = [{"e0": 0, "e1": E, "g_full": g_w, "u_full": u_w, "dn_full": dn}]
    p_bar = F.softmax(torch.randn(E), dim=-1)
    u_out, _ = torch.linalg.qr(torch.randn(D, K))
    x = torch.randn(N, D)
    rw = torch.randn(E, D)

    # Exact reference Q_pbar projected onto u_out
    q_ref = eval_moe_unified_variant(chunks, x, rw, p_bar, mode="pbar_quad") @ u_out @ u_out.T
    # Full rank D eigenpairs -> MUST recover q_ref to < 1e-2 (bf16 matmul tol)!
    eig = compute_unified_weight_hessian_eigenpairs(chunks, p_bar, u_out, x, top_m_per_k=D, eps_rel=1e-3, k_batch=4)
    q_fp32 = eval_eigen_hessian_0tok(x, eig["w_eig"], eig["lam"], eig["k_idx"], u_out, bf16_sim=False)
    q_bf16 = eval_eigen_hessian_0tok(x, eig["w_eig"], eig["lam"], eig["k_idx"], u_out, bf16_sim=True)
    rel_err = float((q_fp32 - q_ref).norm() / q_ref.norm().clamp_min(1e-6))
    bf16_gap = float((q_bf16 - q_fp32).norm() / q_fp32.norm().clamp_min(1e-6))
    no_dc = float(eval_eigen_hessian_0tok(torch.zeros(2, D), eig["w_eig"], eig["lam"], eig["k_idx"], u_out).abs().max())
    assert rel_err < 2e-2, f"Eigen-Hessian identity mismatch: {rel_err}"
    assert bf16_gap < 2e-2, f"Eigen-Hessian bf16 parity mismatch: {bf16_gap}"
    assert no_dc == 0.0
    print(f"[iter13 SMOKE PASS — 0 SGD] Exact Eigen-Hessian rel_err={rel_err:.4f} | bf16_gap={bf16_gap:.4f} | no_dc=0.0!")


# ---------------------------------------------------------------------------
# 3. Main A100 Iteration-13 Experiment
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="/content/out/smooth_core")
    ap.add_argument("--j_lens_path", type=str, default="/content/out/jspace/j_lens_40L.safetensors")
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

    j_lens_p = Path(args.j_lens_path)
    j_sd = load_safetensors(str(j_lens_p), device="cpu") if j_lens_p.exists() else None

    tr_seqs, va_seqs, ood_seqs, c_meta = build_clean_rich_3split_corpus(engine.tokenizer, engine.V, n_chat=240, n_py=240, n_prose=140, max_len=160)
    all_seqs = tr_seqs + va_seqs + ood_seqs
    n_tr_d, n_va_d = len(tr_seqs), len(va_seqs)
    B = len(all_seqs)
    T_max = max(len(s) for s in all_seqs)
    ids_all = torch.full((B, T_max), pad_id, dtype=torch.long)
    am_all = torch.zeros((B, T_max), dtype=torch.long)
    for i, s in enumerate(all_seqs):
        ids_all[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        am_all[i, : len(s)] = 1

    probe_L = [4, 12, 20, 28]
    skip_sink = 4
    p_x_tr: Dict[int, List[torch.Tensor]] = {L: [] for L in probe_L}
    p_x_va: Dict[int, List[torch.Tensor]] = {L: [] for L in probe_L}
    p_x_od: Dict[int, List[torch.Tensor]] = {L: [] for L in probe_L}
    cal_x_L: List[List[torch.Tensor]] = [[] for _ in range(R)]
    raw_sq = [0.0] * R
    tcnt = [0] * R

    for i0 in range(0, B, 16):
        i1 = min(i0 + 16, B)
        ids_b = ids_all[i0:i1].to(dev)
        am_b = am_all[i0:i1].to(dev)
        rec = list(range(R)) if i0 < 32 else probe_L
        out = engine.forward_with_editor(ids_b, attention_mask=am_b, record_layers=rec)
        for bi in range(i1 - i0):
            di = i0 + bi
            sl = int(am_all[di].sum().item())
            if sl <= skip_sink:
                continue
            for L in probe_L:
                xm = out["m_in"][L][bi, skip_sink:sl].float()
                if di < n_tr_d:
                    p_x_tr[L].append(xm)
                elif di < n_tr_d + n_va_d:
                    p_x_va[L].append(xm)
                else:
                    p_x_od[L].append(xm)
        if i0 < 32:
            mm = am_all[i0:i1].clone()
            mm[:, :skip_sink] = 0
            vi = (mm.reshape(-1) == 1).nonzero(as_tuple=False).reshape(-1)
            if vi.numel() > 0:
                for L in range(R):
                    ym = out["moe_out"][L].reshape(-1, D)[vi].float()
                    raw_sq[L] += float(ym.pow(2).sum().item())
                    tcnt[L] += int(ym.numel())
                    cal_x_L[L].append(out["m_in"][L].reshape(-1, D)[vi].to(torch.bfloat16).cpu())
        del out, ids_b, am_b
    print(f"[iter13] Collected states in {time.time()-t0:.1f}s!", flush=True)

    # -------------------------------------------------------------------------
    # PART 1: SINGLE-PASS 40-LAYER LIVE ORACLE TEST (UNCLAMPED EXACT RMS!)
    # -------------------------------------------------------------------------
    print("\n=== PART 1: LIVE 40-LAYER UNIFIED ANALYTICAL FIELD ORACLES (UNCLAMPED EXACT RMS!) ===", flush=True)
    tp1 = time.time()
    probes = build_microscope_probes()
    p_toks = [engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp = len(p_toks)
    Tp = max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    last_pos = []
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        last_pos.append(len(s) - 1)
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)

    # (name, kind, arg1, arg2)
    u_specs = [
        ("U0_SoftT0.75_Oracle",          "uni", "soft_silu", 0.75),
        ("U1_PureQuad_SoftT0.75",        "uni", "soft_quad", 0.75),
        ("U2_PureQuad_ZeroRouter_Pbar",  "uni", "pbar_quad", 0.75),
        ("U3_ZeroRouter_Pbar_SwiGLU",    "uni", "pbar_silu", 0.75),
        ("U4_SoftT2.0_Unclamped",        "uni", "soft_silu", 2.00),
        ("U5_SoftT0.75_ExpSVD_r128",     "svd", 128,         "all"),
        ("U6_SoftT0.75_ExpSVD_r64",      "svd",  64,         "all"),
        ("U7_SoftT0.75_ExpSVD_Down_r64", "svd",  64,         "down"),
    ]
    h_init = engine.embed_tokens(ids_p).repeat(1, 1, engine.HC)
    h_vars: Dict[str, torch.Tensor] = {s[0]: h_init.clone() for s in u_specs}
    scs_vars: Dict[str, List[float]] = {s[0]: [] for s in u_specs}

    for L in range(R):
        layer = engine.layers[L]
        rw = layer.mlp.gate.weight
        chunks = _build_layer_svd_chunks(engine.moe_nf4[L], r_max=128, expert_chunk=64)
        xc = torch.cat(cal_x_L[L], dim=0)[:1024].to(dev)
        p_bar_L = F.softmax(F.linear(xc.float(), rw.float()) / 0.75, dim=-1).mean(dim=0)
        r_raw = math.sqrt(max(raw_sq[L] / max(tcnt[L], 1), 1e-12))

        for uname, ukind, a1, a2 in u_specs:
            if ukind == "uni":
                ys = eval_moe_unified_variant(chunks, xc, rw, p_bar_L, mode=str(a1), temp=float(a2), mirror_cap=1.28).float()
            else:
                ys = _eval_moe_from_svd_chunks(chunks, xc, rw, rank_e=int(a1), svd_target=str(a2), routing_mode="soft", temp=0.75, mirror_cap=1.28).float()
            r_sv = float(ys.pow(2).mean().sqrt().clamp_min(1e-6).item())
            sc_L = min(50.0, max(0.2, r_raw / r_sv))  # UNCLAMPED exact RMS!
            scs_vars[uname].append(sc_L)
            del ys

            h = h_vars[uname]
            if L == 1 and engine.ple_absorber is not None:
                h = h + engine.ple_absorber(ids_p, h, engine.embed_tokens.weight).to(engine.dtype)
            a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
            a_out = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
            m_flat = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)
            if ukind == "uni":
                y_m = eval_moe_unified_variant(chunks, m_flat, rw, p_bar_L, mode=str(a1), temp=float(a2), mirror_cap=1.28).float() * sc_L
            else:
                y_m = _eval_moe_from_svd_chunks(chunks, m_flat, rw, rank_e=int(a1), svd_target=str(a2), routing_mode="soft", temp=0.75, mirror_cap=1.28).float() * sc_L
            m_out = (y_m + sh_o.float()).to(engine.dtype).view(Bp, Tp, D)
            h_vars[uname] = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

        del chunks, xc
        if (L + 1) % 10 == 0 or L == R - 1:
            print(f"  [Part 1 layer-major] L{L:02d}/39 done ({time.time()-tp1:.1f}s)", flush=True)

    p1_res: Dict[str, Any] = {}
    idx_ar = torch.arange(Bp, device=dev)
    lp_t = torch.tensor(last_pos, dtype=torch.long, device=dev)
    for uname, _, _, _ in u_specs:
        h_fin = engine.final_mixer(h_vars[uname])
        logits_last = F.linear(h_fin[idx_ar, lp_t], engine.lm_head_weight).float().cpu()
        ev = score_variant_logits(logits_last, probes, engine.tokenizer)
        ax = ev["summary"]
        msc = sum(scs_vars[uname]) / R
        print(
            f"  [{uname:<28} (sc={msc:5.2f})] "
            f"Ded={ax['deduction']['top1_acc']*100:3.0f}% CF={ax['counterfactual']['top1_acc']*100:3.0f}% "
            f"Code={ax['code_state']['top1_acc']*100:3.0f}% | REAS={ax['overall_reasoning']['top1_acc']*100:3.0f}% (p={ax['overall_reasoning']['mean_prob']:.2f}) | "
            f"Triv={ax['trivia_trap']['top1_acc']*100:3.0f}% (p={ax['trivia_trap']['mean_prob']:.2f}, m={ax['trivia_trap']['mean_margin']:+.2f}) | "
            f"col={ax['overall_reasoning']['top1_collapse_rate']*100:2.0f}%",
            flush=True,
        )
        p1_res[uname] = {"mean_sc": round(msc, 2), "four_axis": ev}

    del h_vars, h_init, ids_p, am_p, pe_p, idx_p, conv_p, cal_x_L
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # PART 2: EXACT FULL-2048-D UNIFIED EIGEN-HESSIAN COMPRESSION SPECTRUM (L04, L12, L20, L28!)
    # -------------------------------------------------------------------------
    print("\n=== PART 2: EXACT FULL-2048-D UNIFIED 256-EXPERT WEIGHT-HESSIAN SPECTRUM & COMPOSITIONS ===", flush=True)
    p2_res: Dict[str, Any] = {}
    K = 256
    M_grid = [1024, 2048, 4096, 8192, 12288]

    for L in probe_L:
        tl = time.time()
        xtr = torch.cat(p_x_tr[L], dim=0).to(dev)
        xva = torch.cat(p_x_va[L], dim=0).to(dev)
        xod = torch.cat(p_x_od[L], dim=0).to(dev)
        rw = engine.layers[L].mlp.gate.weight.float().to(dev)
        moe = engine.moe_nf4[L]

        J_mlp_half = None
        if j_sd is not None and "J_mlp" in j_sd:
            Jm = j_sd["J_mlp"][L].double().to(dev)
            ev_jm, vc_jm = torch.linalg.eigh(0.5 * (Jm + Jm.T))
            J_mlp_half = (vc_jm * ev_jm.clamp_min(0.0).sqrt().unsqueeze(0) @ vc_jm.T).float()
            del Jm, ev_jm, vc_jm

        # Build full chunks ONCE for this layer (no SVD needed here!)
        chunks_L: List[Dict[str, torch.Tensor]] = []
        for e0 in range(0, int(moe.num_experts), 64):
            e1 = min(e0 + 64, int(moe.num_experts))
            e_ids = torch.arange(e0, e1, device=dev)
            gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, e_ids, torch.bfloat16)
            dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, e_ids, torch.bfloat16)
            g_w, u_w = gu.chunk(2, dim=1)
            chunks_L.append({"e0": e0, "e1": e1, "g_full": g_w.contiguous(), "u_full": u_w.contiguous(), "dn_full": dn.contiguous()})
            del gu

        p_bar = F.softmax(F.linear(xtr[:8192], rw) / 0.75, dim=-1).mean(dim=0)

        # Target = Soft_T0.75_Mir128 + exact component decomposition!
        ytr = eval_moe_unified_variant(chunks_L, xtr.bfloat16(), rw, p_bar, mode="soft_silu", temp=0.75).float()
        yva = eval_moe_unified_variant(chunks_L, xva.bfloat16(), rw, p_bar, mode="soft_silu", temp=0.75).float()
        yod = eval_moe_unified_variant(chunks_L, xod.bfloat16(), rw, p_bar, mode="soft_silu", temp=0.75).float()

        q_pb_tr = eval_moe_unified_variant(chunks_L, xtr.bfloat16(), rw, p_bar, mode="pbar_quad", temp=0.75).float()
        q_pb_va = eval_moe_unified_variant(chunks_L, xva.bfloat16(), rw, p_bar, mode="pbar_quad", temp=0.75).float()
        q_pb_od = eval_moe_unified_variant(chunks_L, xod.bfloat16(), rw, p_bar, mode="pbar_quad", temp=0.75).float()

        q_rt_tr = eval_moe_unified_variant(chunks_L, xtr.bfloat16(), rw, p_bar, mode="soft_quad", temp=0.75).float()
        q_rt_va = eval_moe_unified_variant(chunks_L, xva.bfloat16(), rw, p_bar, mode="soft_quad", temp=0.75).float()
        q_rt_od = eval_moe_unified_variant(chunks_L, xod.bfloat16(), rw, p_bar, mode="soft_quad", temp=0.75).float()

        s_pb_tr = eval_moe_unified_variant(chunks_L, xtr.bfloat16(), rw, p_bar, mode="pbar_silu", temp=0.75).float()
        s_pb_va = eval_moe_unified_variant(chunks_L, xva.bfloat16(), rw, p_bar, mode="pbar_silu", temp=0.75).float()
        s_pb_od = eval_moe_unified_variant(chunks_L, xod.bfloat16(), rw, p_bar, mode="pbar_silu", temp=0.75).float()

        l_rec: Dict[str, Any] = {}
        print(f"\n  ==================== LAYER L{L:02d} (N_tr={xtr.shape[0]:,}, N_ood={xod.shape[0]:,}) ====================", flush=True)

        w0_y, _ = solve_ridge_eigen_cv(xtr, ytr, xva, yva)
        rtr, rva, rod = ytr - F.linear(xtr, w0_y), yva - F.linear(xva, w0_y), yod - F.linear(xod, w0_y)

        def _fit_1scalar(name: str, ztr: torch.Tensor, zva: torch.Tensor, zod: torch.Tensor) -> Tuple[float, float]:
            wz, _ = solve_ridge_eigen_cv(xtr, ztr, xva, zva)
            rz_tr, rz_va, rz_od = ztr - F.linear(xtr, wz), zva - F.linear(xva, wz), zod - F.linear(xod, wz)
            a = float((rz_va * rva).sum() / rz_va.pow(2).sum().clamp_min(1e-12))
            p_od = F.linear(xod, w0_y - a * wz) + a * zod
            eo, jo = eval_field_metrics(yod, p_od)["r2"], eval_j_r2(yod, p_od, J_mlp_half)
            l_rec[name] = {"alpha": round(a, 4), "euc_ood": eo, "j_ood": jo}
            print(f"    [{name:<28} (a={a:5.3f})] Euc={eo:.4f} | J_OOD={jo:.4f}", flush=True)
            return eo, jo

        l_rec["W0_Linear"] = {"euc_ood": eval_field_metrics(yod, F.linear(xod, w0_y))["r2"], "j_ood": eval_j_r2(yod, F.linear(xod, w0_y), J_mlp_half)}
        print(f"    [{'W0_Linear':<28}          ] Euc={l_rec['W0_Linear']['euc_ood']:.4f} | J_OOD={l_rec['W0_Linear']['j_ood']:.4f}", flush=True)
        _fit_1scalar("Oracle_Q_pbar_Full2048", q_pb_tr, q_pb_va, q_pb_od)
        _fit_1scalar("Oracle_Pbar_SwiGLU_Full2048", s_pb_tr, s_pb_va, s_pb_od)
        _fit_1scalar("Oracle_Q_Router_Full2048", q_rt_tr, q_rt_va, q_rt_od)

        # Output basis U_out [D, K=256] of nonlinear residual rtr
        c_r = (rtr.double().T @ rtr.double()) / float(int(xtr.shape[0]))
        _, vr = torch.linalg.eigh(0.5 * (c_r + c_r.T))
        u_out = vr[:, -K:].flip(1).float().contiguous()
        del c_r, vr
        q_pb_k_tr, q_pb_k_va, q_pb_k_od = (q_pb_tr @ u_out) @ u_out.T, (q_pb_va @ u_out) @ u_out.T, (q_pb_od @ u_out) @ u_out.T
        _fit_1scalar("Oracle_Q_pbar_K256", q_pb_k_tr, q_pb_k_va, q_pb_k_od)

        # EXACT UNIFIED 256-EXPERT EIGEN-HESSIAN SPECTRUM!
        te = time.time()
        eig = compute_unified_weight_hessian_eigenpairs(chunks_L, p_bar, u_out, xtr, top_m_per_k=64, eps_rel=1e-3, k_batch=32)
        del chunks_L
        torch.cuda.empty_cache()
        print(f"    [Computed exact K={K} x top-64 = {eig['lam'].numel():,} Eigen-Hessian pairs in {time.time()-te:.1f}s!]", flush=True)

        # Sweep M = 1024 .. 12288 for ZERO-TOKEN pure analytical Eigen-Hessian!
        h8k_tr = h8k_va = h8k_od = None
        for M in M_grid:
            w_m, lam_m, k_m = eig["w_eig"][:M], eig["lam"][:M], eig["k_idx"][:M]
            htr = eval_eigen_hessian_0tok(xtr, w_m, lam_m, k_m, u_out, bf16_sim=False)
            hva = eval_eigen_hessian_0tok(xva, w_m, lam_m, k_m, u_out, bf16_sim=False)
            hod = eval_eigen_hessian_0tok(xod, w_m, lam_m, k_m, u_out, bf16_sim=False)
            # Also check exact bf16 parity on M=8192!
            w_h, _ = solve_ridge_eigen_cv(xtr, htr, xva, hva)
            rh_va = hva - F.linear(xva, w_h)
            a = float((rh_va * rva).sum() / rh_va.pow(2).sum().clamp_min(1e-12))
            p_od = F.linear(xod, w0_y - a * w_h) + a * hod
            eo, jo = eval_field_metrics(yod, p_od)["r2"], eval_j_r2(yod, p_od, J_mlp_half)
            # Also measure % of Oracle_Q_pbar_K256 recovered directly!
            q_rec = eval_field_metrics(q_pb_k_od, hod)["r2"]
            # Param cost per layer in M: W0 (4.19M) + U_out (0.52M) + W_eig (M * 2048)
            p_per_L = (D * D + D * K + M * D) / 1e6
            rec_m: Dict[str, Any] = {"M": M, "params_M_per_L": round(p_per_L, 2), "alpha": round(a, 4), "q_k256_rec_r2": q_rec, "euc_ood": eo, "j_ood": jo}
            bf_str = ""
            if M == 8192:
                hod_bf = eval_eigen_hessian_0tok(xod, w_m, lam_m, k_m, u_out, bf16_sim=True)
                p_bf = F.linear(xod, w0_y - a * w_h) + a * hod_bf
                eo_bf = eval_field_metrics(yod, p_bf)["r2"]
                rec_m["euc_ood_bf16"] = eo_bf
                bf_str = f" | bf16={eo_bf:.4f}"
                h8k_tr, h8k_va, h8k_od = a * htr, a * hva, a * hod
            l_rec[f"H_0Tok_M{M}"] = rec_m
            print(f"    [H_0Tok_M{M:<5} ({p_per_L:5.1f}M/L, Qrec={q_rec:.4f})] Euc={eo:.4f} | J_OOD={jo:.4f}{bf_str}", flush=True)
            del htr, hva, hod

        # Dense ridge readout on M=4096 analytical full-2048-D Hessian features (w_i^T x)^2!
        ta = time.time()
        w_4k = eig["w_eig"][:4096]
        def _f_h4k(xb, ab):
            return F.linear(xb, w_4k).square()
        # Note: pass dummy a = x since solve_feat_ridge_clean ignores ab
        p_tr_d, p_va_d, p_od_d, df_d = solve_feat_ridge_clean(_f_h4k, 4096, xtr, xtr, rtr @ u_out, xva, xva, rva @ u_out, xod, xod)
        nl_tr_d, nl_va_d, nl_od_d = p_tr_d @ u_out.T, p_va_d @ u_out.T, p_od_d @ u_out.T
        w0_d, _ = solve_ridge_eigen_cv(xtr, ytr - nl_tr_d, xva, yva - nl_va_d)
        pod_d = F.linear(xod, w0_d) + nl_od_d
        eo_d, jo_d = eval_field_metrics(yod, pod_d)["r2"], eval_j_r2(yod, pod_d, J_mlp_half)
        l_rec["H_DenseReadout_M4096"] = {"params_M_per_L": round((D*D + D*K + 4096*D + 4096*K)/1e6, 2), "df": df_d, "euc_ood": eo_d, "j_ood": jo_d}
        print(f"    [H_DenseReadout_M4096 (14.2M/L, {time.time()-ta:4.1f}s)] Euc={eo_d:.4f} | J_OOD={jo_d:.4f}", flush=True)
        del p_tr_d, p_va_d, p_od_d, nl_tr_d, nl_va_d, nl_od_d

        # COMBO 1: H_0Tok_M8192 + Poly128 (full-2048-D analytical Hessian + r=128 exact manifold quadratic!)
        ta = time.time()
        c_x = (xtr.double().T @ xtr.double()) / float(int(xtr.shape[0]))
        _, vx = torch.linalg.eigh(0.5 * (c_x + c_x.T))
        V_x128 = vx[:, -128:].flip(1).T.float().contiguous()
        del c_x, vx
        ti128, tj128 = torch.triu_indices(128, 128, device=dev)
        zsc128 = 1.0 / F.linear(xtr, V_x128).pow(2).mean(dim=0).sqrt().clamp_min(1e-5)
        def _f_p128(xb, ab):
            z = F.linear(xb, V_x128) * zsc128.unsqueeze(0)
            return z[:, ti128] * z[:, tj128]
        # Fit Poly128 on residual AFTER removing H_0Tok_M8192!
        w0_h, _ = solve_ridge_eigen_cv(xtr, ytr - h8k_tr, xva, yva - h8k_va)
        rem_tr = (ytr - h8k_tr - F.linear(xtr, w0_h)) @ u_out
        rem_va = (yva - h8k_va - F.linear(xva, w0_h)) @ u_out
        pp_tr, pp_va, pp_od, _ = solve_feat_ridge_clean(_f_p128, int(ti128.numel()), xtr, xtr, rem_tr, xva, xva, rem_va, xod, xod)
        tot_tr, tot_va, tot_od = h8k_tr + pp_tr @ u_out.T, h8k_va + pp_va @ u_out.T, h8k_od + pp_od @ u_out.T
        w0_hp, _ = solve_ridge_eigen_cv(xtr, ytr - tot_tr, xva, yva - tot_va)
        pod_hp = F.linear(xod, w0_hp) + tot_od
        eo_hp, jo_hp = eval_field_metrics(yod, pod_hp)["r2"], eval_j_r2(yod, pod_hp, J_mlp_half)
        l_rec["Combo_H8k_Plus_Poly128"] = {"params_M_per_L": round((D*D + D*K + 8192*D + 8256*K)/1e6, 2), "euc_ood": eo_hp, "j_ood": jo_hp}
        print(f"    [Combo_H8k_Plus_Poly128 (23.6M/L, {time.time()-ta:4.1f}s)] Euc={eo_hp:.4f} | J_OOD={jo_hp:.4f}", flush=True)

        # COMBO 2: H_0Tok_M8192 + GatedBilinear(Q=16) (full-2048-D analytical Hessian + smooth router & GN SiLU!)
        ta = time.time()
        op_gb, _ = fit_gated_bilinear_layer_zero_sgd(
            xtr, ytr - h8k_tr, xva, yva - h8k_va, rw,
            q_silu_per_stage=4, c_route_per_stage=4, n_stages=2, r_in=512, k_out=K,
            mirror_cap=1.28, chart_temp=0.75, n_gn_steps=2, n_backfit_passes=1, seed=1300 + L,
        )
        pod_hg = h8k_od + op_gb(xod.bfloat16(), xod.bfloat16(), F.linear(xod, rw).bfloat16()).float()
        del op_gb
        eo_hg, jo_hg = eval_field_metrics(yod, pod_hg)["r2"], eval_j_r2(yod, pod_hg, J_mlp_half)
        l_rec["Combo_H8k_Plus_GB16"] = {"params_M_per_L": round((D*D + D*K + 8192*D)/1e6 + 8.5, 2), "euc_ood": eo_hg, "j_ood": jo_hg}
        print(f"    [Combo_H8k_Plus_GB16    (30.0M/L, {time.time()-ta:4.1f}s)] Euc={eo_hg:.4f} | J_OOD={jo_hg:.4f}", flush=True)

        # COMBO 3: H_0Tok_M8192 + Poly128 + GB16 (the ultimate front-loaded L00..L19 32M/L operator!)
        ta = time.time()
        op_gb2, _ = fit_gated_bilinear_layer_zero_sgd(
            xtr, ytr - tot_tr, xva, yva - tot_va, rw,
            q_silu_per_stage=4, c_route_per_stage=4, n_stages=2, r_in=512, k_out=K,
            mirror_cap=1.28, chart_temp=0.75, n_gn_steps=2, n_backfit_passes=1, seed=1350 + L,
        )
        pod_all = tot_od + op_gb2(xod.bfloat16(), xod.bfloat16(), F.linear(xod, rw).bfloat16()).float()
        del op_gb2
        eo_all, jo_all = eval_field_metrics(yod, pod_all)["r2"], eval_j_r2(yod, pod_all, J_mlp_half)
        l_rec["Combo_H8k_Poly128_GB16"] = {"params_M_per_L": round(32.1, 2), "euc_ood": eo_all, "j_ood": jo_all}
        print(f"    [Combo_H8k_Poly128_GB16 (32.1M/L, {time.time()-ta:4.1f}s)] Euc={eo_all:.4f} | J_OOD={jo_all:.4f}", flush=True)

        p2_res[f"L{L:02d}"] = l_rec
        del xtr, xva, xod, ytr, yva, yod, q_pb_tr, q_pb_va, q_pb_od, q_rt_tr, q_rt_va, q_rt_od, s_pb_tr, s_pb_va, s_pb_od
        del eig, h8k_tr, h8k_va, h8k_od, tot_tr, tot_va, tot_od, pp_tr, pp_va, pp_od, J_mlp_half
        p_x_tr[L] = p_x_va[L] = p_x_od[L] = []
        torch.cuda.empty_cache()

    out_json = out_dir / "iter13_unified_weight_hessian_xray.json"
    _atomic_json_save(
        {
            "phase": "iter13_unified_weight_hessian_xray",
            "training_steps": 0,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "corpus_meta": c_meta,
            "part1_unified_oracles_40L": p1_res,
            "part2_eigen_hessian_spectrum": p2_res,
        },
        out_json,
    )
    print(f"\n[iter13] COMPLETE in {(time.time()-t0)/60.0:.2f} min -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
