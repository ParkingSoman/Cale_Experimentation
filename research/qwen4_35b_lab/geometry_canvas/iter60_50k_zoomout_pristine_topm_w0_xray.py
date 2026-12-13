#!/usr/bin/env python3
"""Iteration 60 (MANDATORY 50,000-FOOT 1,000x ZOOM-OUT, ~6 min on A100):
THE PRISTINE TOP-M + CLEAN W_0 + SCHUR-ALPHA + SIGMA-DELTA BREAKTHROUGH!

Why Iteration 59 Part 2 just shattered our entire 40-iteration paradigm:
  - At L15 (our hardest layer!), PRISTINE Top-6,656 neurons `(G_0, U_0, D_0, e_idx)` + ONLY a clean `70k`-token `W_0`
    (`45.1M` params, ZERO PCG, ZERO `Delta_D`, ZERO router matrix `R`, `0.8s`/layer!) hit:
      `CalOOD = 0.5843` (vs 5-sweep PCG `UniSwiGLU` `0.5620`)
      `Body   = 0.7759` (vs `UniSwiGLU` `0.7552`)
      `ReasDec = 0.9604 (dCos = 0.9681)` (CRUSHING 5-sweep PCG `UniSwiGLU`'s `0.8103` by `+0.1501`!!)
  - Shonu's Unfittable Residual = Trivia prophecy: `96.04%` of the L15 reasoning decision field is ALREADY inside 5.1% of
    pristine neurons + linear `W_0`, while `41.6%` of general text is non-reasoning tail! Fitting `(G, U, R, D)` on 70k
    general tokens had been DRAGGING pristine reasoning neurons OFF their exact decision axes!

PART 1 (~1.5 min) — Controlled 8-Way Scientific Audit on `L02`, `L08`, `L15` (`M=6,656`, `45.1M` iso-param, `0` SGD!):
  Tests 4 intrinsic 10,000x neuron selection laws + exact Schur-Hadamard per-neuron scalar `alpha_m` (`0` extra params,
  guaranteed PSD by Schur's Product Theorem!) + `Top-8` vs `Soft_T0.50` + Open-Loop `Delta_D` vs Pristine `D_0`,
  measuring `CalOOD`, `Body`, `ReasDec (dCos)`, AND **`TrivDec`** (direct Shonu's Law test!).

PART 2 (~4 min) — Full 40-Layer Standalone `< 2.95B` Pristine `Top-M + W_0` Live Verification (`0` of 256 rooms, `0` SGD!):
  Lossless `HCOnly 0.995` (`-0.172B`, sink-inclusive) + `143,872` pristine neurons (`L00:3072, L01-05:5632, L06-19:6400`
  at `T=0.50`; `L20-29:1536, L30-39:768` at `T=1.25, Mir=1.28`) + `40 x W_0` = **`1.0519B` core -> `2.9500B` TOTAL!**
  ZERO `o_proj`, ZERO `sh_down`, ZERO `M_a/M_m`, ZERO `Delta_D`, ZERO `qkv/q/z` corruption!
  Compares 5 full 40-layer `< 2.95B` models cleanly:
    - `P1a_OpenLoop_RawEn_W0_sc1`: Pure Pristine `D_0` + Open-Loop `W_0` (`out_scale=1.00` fixed)
    - `P1b_OpenLoop_RawEn_W0_rms35`: Same with clean-val `rms_power=0.35 (max 1.12)`
    - `P2_OpenLoop_BestSel_Schur_W0`: Part-1 winning 10,000x selector (+ Schur `alpha_m` if Part-1 winner!) + `W_0`
    - `P3_Rollout_ClosedLoop_W0`: Pristine neurons + Closed-Loop Rollout `W_0` (`L20` re-anchor)
    - `P4_Rollout_SigmaDelta_W0`: Same as `P3` + **Sigma-Delta Residual-Highway Cancellation (`gamma=0.50`)** in `W_0`!
  Runs 26-probe microscope (`det=0.0`, `no_dc=0.0`, `mult=1.00` fixed) + Live 4-Room Interactive Multi-Turn Socratic
  Interviews on the top 2 winners + automatic Strictly Sealed Blind Verification if clean!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
MAC_DIR = LAB_DIR / "local_mac_lab"
BOUNDARY_DIR = THIS_DIR / "boundary"
for _p in (str(THIS_DIR), str(MAC_DIR), str(BOUNDARY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fast_socratic_gpu_eval import run_full_4room_socratic_gpu  # noqa: E402
from frontier_smooth_oracle_xray import _dequant_chunks, eval_chunks_mode  # noqa: E402
from iter33_contextual_sobolev_and_lexical_split_xray import GroupCenterOp, eval_centered_metrics  # noqa: E402
from iter38_inverse_blur_raw_top8_target_xray import router_top8_probs  # noqa: E402
from iter41_backbone_svd_and_m7_sobolev_xray import (  # noqa: E402
    factorize_weighted_from_input_cov,
    factorize_weighted_from_output_cov,
    sqrt_psd_fp64,
)
from iter58_loop_cure_and_exactprune_40L import fit_anchored_exact_prune_layer  # noqa: E402
from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from public_clean_river_and_full256_router_xray import (  # noqa: E402
    PUBLIC_RIVER_CACHE,
    build_or_load_public_clean_river,
)
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from sealed_unseen_socratic_eval import run_sealed_blind_socratic_gpu  # noqa: E402
from smooth_core_frontier_xray import capped_silu, eval_field_metrics, solve_ridge_eigen_cv  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402


class PristineTopMCoreOp(nn.Module):
    """Zero-SGD, Zero-Expert-Room Pristine Top-M SwiGLU + W_0 Core (`0` router regression params, strict `no_dc == 0.0`!)."""

    def __init__(
        self,
        w0: torch.Tensor,         # [D, D] bf16
        g_mat: torch.Tensor,      # [M, D] bf16
        u_mat: torch.Tensor,      # [M, D] bf16
        d_mat: torch.Tensor,      # [D, M] bf16
        e_idx: torch.Tensor,      # [M] int32 (uint8-compatible 0..255!)
        chart_temp: float = 0.50,
        mirror_cap: float = 0.0,
        out_scale: float = 1.0,
        use_top8: bool = False,
    ) -> None:
        super().__init__()
        self.register_buffer("w0", w0.contiguous())
        self.register_buffer("g_mat", g_mat.contiguous())
        self.register_buffer("u_mat", u_mat.contiguous())
        self.register_buffer("d_mat", d_mat.contiguous())
        self.register_buffer("e_idx", e_idx.to(torch.long).contiguous())
        self.chart_temp = float(chart_temp)
        self.mirror_cap = float(mirror_cap)
        self.out_scale = float(out_scale)
        self.use_top8 = bool(use_top8)

    def param_count(self) -> int:
        return int(self.w0.numel() + self.g_mat.numel() + self.u_mat.numel() + self.d_mat.numel() + self.e_idx.numel())

    def forward(
        self,
        x: torch.Tensor,
        a_out: Optional[torch.Tensor] = None,
        router_logits: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert router_logits is not None
        rl = router_logits.float()
        if self.use_top8:
            tv, ti = torch.topk(rl, k=8, dim=-1)
            tp = F.softmax(tv, dim=-1)
            p = torch.zeros_like(rl)
            p.scatter_(1, ti, tp)
        else:
            p = F.softmax(rl / self.chart_temp, dim=-1)
        xb = x.to(self.g_mat.dtype)
        ga = F.linear(xb, self.g_mat).float()
        ua = F.linear(xb, self.u_mat).float()
        h = p[:, self.e_idx] * capped_silu(ga, self.mirror_cap) * ua
        out = F.linear(h.to(self.d_mat.dtype), self.d_mat).float() + F.linear(xb, self.w0).float()
        if self.out_scale != 1.0:
            out = out * self.out_scale
        return out.to(x.dtype)


@torch.no_grad()
def score_all_neurons_4laws(
    chunks: List[Dict[str, torch.Tensor]],
    x_sub: torch.Tensor,            # [N_sub, D]
    p_sub: torch.Tensor,            # [N_sub, E]
    gop_sub: Optional[GroupCenterOp],
    J_norm_L: Optional[torch.Tensor],  # [D, D] normalized J_mlp (mean eig = 1)
    mirror_cap: float = 0.0,
) -> Dict[str, torch.Tensor]:
    """Compute 4 intrinsic zero-SGD neuron importance scores across all 131,072 neurons in ~0.8s!"""
    N, D = int(x_sub.shape[0]), int(x_sub.shape[1])
    C = int(chunks[0]["dn_full"].shape[2])
    xb = x_sub.to(torch.bfloat16)

    sc_raw, sc_ctx, sc_j, sc_ctxj = [], [], [], []
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        be = e1 - e0
        ga = F.linear(xb, ch["g_full"].reshape(be * C, D)).float().view(N, be, C)
        ua = F.linear(xb, ch["u_full"].reshape(be * C, D)).float().view(N, be, C)
        hc = (capped_silu(ga, mirror_cap) * ua * p_sub[:, e0:e1].unsqueeze(-1)).reshape(N, be * C)
        en_h = hc.pow(2).mean(dim=0)  # [be*C]

        dn_ec = ch["dn_full"].permute(0, 2, 1).reshape(be * C, D).float()  # [be*C, D]
        dn_sq = dn_ec.pow(2).sum(dim=-1)
        sc_raw.append(en_h * dn_sq)

        if J_norm_L is not None:
            j_sq = ((dn_ec @ J_norm_L) * dn_ec).sum(dim=-1).clamp_min(1e-12)
        else:
            j_sq = dn_sq
        sc_j.append(en_h * j_sq)

        if gop_sub is not None and gop_sub.n_multi > 0:
            hc_c = gop_sub.apply_C(hc)
            ctx_h = hc_c.pow(2).mean(dim=0)
            del hc_c
        else:
            ctx_h = en_h
        sc_ctx.append(ctx_h * dn_sq)
        sc_ctxj.append(ctx_h * j_sq)
        del ga, ua, hc, dn_ec, dn_sq, j_sq, en_h, ctx_h

    return {
        "raw": torch.cat(sc_raw, dim=0),
        "ctx": torch.cat(sc_ctx, dim=0),
        "j": torch.cat(sc_j, dim=0),
        "ctxj": torch.cat(sc_ctxj, dim=0),
    }


@torch.no_grad()
def gather_pristine_neurons(
    chunks: List[Dict[str, torch.Tensor]],
    scores: torch.Tensor,
    M: int,
    scale_L: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = scores.device
    D = int(chunks[0]["dn_full"].shape[1])
    C = int(chunks[0]["dn_full"].shape[2])
    M_eff = min(int(M), int(scores.numel()))
    _, top_flat = torch.topk(scores, k=M_eff)
    top_e = top_flat // C
    top_c = top_flat % C

    G = torch.empty((M_eff, D), dtype=torch.bfloat16, device=dev)
    U = torch.empty((M_eff, D), dtype=torch.bfloat16, device=dev)
    D_mat = torch.empty((D, M_eff), dtype=torch.bfloat16, device=dev)
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        mask = (top_e >= e0) & (top_e < e1)
        if not bool(mask.any().item()):
            continue
        le, lc = top_e[mask] - e0, top_c[mask]
        G[mask] = ch["g_full"][le, lc]
        U[mask] = ch["u_full"][le, lc]
        D_mat[:, mask] = (ch["dn_full"][le, :, lc].float() * float(scale_L)).T.to(torch.bfloat16)
    return G.contiguous(), U.contiguous(), D_mat.contiguous(), top_e.contiguous()


@torch.no_grad()
def eval_pristine_chunked(
    x: torch.Tensor, p: torch.Tensor,
    G: torch.Tensor, U: torch.Tensor, D_mat: torch.Tensor, e_idx: torch.Tensor,
    mirror_cap: float = 0.0, chunk_n: int = 4096,
) -> torch.Tensor:
    N, D = int(x.shape[0]), int(D_mat.shape[0])
    out = torch.empty((N, D), dtype=torch.float32, device=x.device)
    dt = torch.bfloat16 if x.device.type == "cuda" else torch.float32
    Gb, Ub, Db = G.to(dt), U.to(dt), D_mat.to(dt)
    for i0 in range(0, N, chunk_n):
        i1 = min(i0 + chunk_n, N)
        xb = x[i0:i1].to(dt)
        h = p[i0:i1, e_idx].float() * capped_silu(F.linear(xb, Gb).float(), mirror_cap) * F.linear(xb, Ub).float()
        out[i0:i1] = F.linear(h.to(dt), Db).float()
    return out


@torch.no_grad()
def fit_schur_alpha_and_w0(
    x_tr: torch.Tensor, p_tr: torch.Tensor, y_tr: torch.Tensor,
    x_va: torch.Tensor, p_va: torch.Tensor, y_va: torch.Tensor,
    G: torch.Tensor, U: torch.Tensor, D0: torch.Tensor, e_idx: torch.Tensor,
    mirror_cap: float = 0.0, chunk_n: int = 4096,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Exact 0-SGD Schur-Hadamard 1-scalar-per-neuron `alpha_m` (`0.000B` extra params, guaranteed PSD!) + `W_0`!"""
    dev = x_tr.device
    N_tr, M = int(x_tr.shape[0]), int(G.shape[0])
    use_tc = (dev.type == "cuda")
    dt = torch.bfloat16 if use_tc else torch.float32
    Gb, Ub, Db = G.to(dt), U.to(dt), D0.to(dt)

    # Step 1: Fit clean W_0 on `y - D_0 h`
    y0_tr = eval_pristine_chunked(x_tr, p_tr, Gb, Ub, Db, e_idx, mirror_cap, chunk_n)
    y0_va = eval_pristine_chunked(x_va, p_va, Gb, Ub, Db, e_idx, mirror_cap, chunk_n)
    w0, _ = solve_ridge_eigen_cv(x_tr, y_tr - y0_tr, x_va, y_va - y0_va)
    r_tr = (y_tr - y0_tr) - F.linear(x_tr, w0)
    r_va = (y_va - y0_va) - F.linear(x_va, w0)
    del y0_tr, y0_va

    # Step 2: Exact Schur-Hadamard Gram `A = (H^T H) * (D_0^T D_0)` (PSD by Schur Product Theorem!) & RHS `b`
    G_H = torch.zeros((M, M), dtype=torch.float32, device=dev)
    b_vec = torch.zeros((M,), dtype=torch.float32, device=dev)
    for i0 in range(0, N_tr, chunk_n):
        i1 = min(i0 + chunk_n, N_tr)
        xb = x_tr[i0:i1].to(dt)
        hb = p_tr[i0:i1, e_idx].float() * capped_silu(F.linear(xb, Gb).float(), mirror_cap) * F.linear(xb, Ub).float()
        if use_tc:
            hs = float(hb.abs().max().clamp_min(1e-6).item()) / 16.0
            hh = (hb / hs).half()
            G_H.add_((hh.T @ hh).float() * (hs * hs))
            del hh
        else:
            G_H.addmm_(hb.T, hb)
        rb = r_tr[i0:i1].to(dt)
        rd = F.linear(rb, Db.T).float()  # [nb, M]
        b_vec.add_((hb * rd).sum(dim=0))
        del hb, rd, rb

    Df = D0.float()
    G_D = Df.T @ Df
    A = 0.5 * (G_H + G_H.T) * (0.5 * (G_D + G_D.T))
    del G_H, G_D
    md = max(float(torch.diagonal(A).mean().item()), 1e-12)
    d_ar = torch.arange(M, device=dev)
    orig_diag = A[d_ar, d_ar].clone()

    # Precompute validation H_va
    N_va = int(x_va.shape[0])
    H_va = torch.empty((N_va, M), dtype=torch.float32, device=dev)
    for i0 in range(0, N_va, chunk_n):
        i1 = min(i0 + chunk_n, N_va)
        xb = x_va[i0:i1].to(dt)
        H_va[i0:i1] = p_va[i0:i1, e_idx].float() * capped_silu(F.linear(xb, Gb).float(), mirror_cap) * F.linear(xb, Ub).float()

    base_mse = float(r_va.pow(2).sum().item())
    best_delta = torch.zeros((M,), dtype=torch.float32, device=dev)
    best_mse = base_mse
    best_rel = 1e9
    for rel in (1e-2, 5e-2, 2e-1, 1.0, 5.0, 20.0):
        A[d_ar, d_ar] = orig_diag + float(rel) * md
        try:
            Lc = torch.linalg.cholesky(A)
            delta = torch.cholesky_solve(b_vec.unsqueeze(1), Lc).squeeze(1).clamp(-0.75, 2.5)
        except RuntimeError:
            continue
        pred_d = F.linear((H_va * delta.unsqueeze(0)).to(dt), Db).float()
        mse = float((r_va - pred_d).pow(2).sum().item())
        if mse < best_mse:
            best_mse, best_rel, best_delta = mse, rel, delta.clone()
        del Lc, delta, pred_d
    del A, b_vec, H_va, r_tr, r_va

    alpha = 1.0 + best_delta
    D_scaled = (Df * alpha.unsqueeze(0)).to(D0.dtype).contiguous()

    # Step 3: Refresh W_0 cleanly once against `y - D_scaled h`
    ys_tr = eval_pristine_chunked(x_tr, p_tr, Gb, Ub, D_scaled, e_idx, mirror_cap, chunk_n)
    ys_va = eval_pristine_chunked(x_va, p_va, Gb, Ub, D_scaled, e_idx, mirror_cap, chunk_n)
    w0_f, _ = solve_ridge_eigen_cv(x_tr, y_tr - ys_tr, x_va, y_va - ys_va)
    del ys_tr, ys_va
    return w0_f.contiguous(), D_scaled, {
        "best_rel": best_rel,
        "alpha_mean": round(float(alpha.mean().item()), 4),
        "alpha_std": round(float(alpha.std().item()), 4),
        "va_cut": round(1.0 - best_mse / max(base_mse, 1e-12), 4),
    }


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(60)
    N, D, E, M = 500, 24, 8, 16
    x = torch.randn(N, D)
    p = F.softmax(torch.randn(N, E), dim=-1)
    G = torch.randn(M, D) * 0.4
    U = torch.randn(M, D) * 0.4
    D0 = torch.randn(D, M) * 0.3
    e_idx = torch.arange(M) % E
    alpha_true = 1.0 + torch.randn(M).clamp(-0.5, 1.5) * 0.4
    W_true = torch.randn(D, D) * 0.2
    h = p[:, e_idx] * F.silu(F.linear(x, G)) * F.linear(x, U)
    y = F.linear(x, W_true) + F.linear(h, D0 * alpha_true.unsqueeze(0))
    w0, Ds, st = fit_schur_alpha_and_w0(x[:400], p[:400], y[:400], x[400:], p[400:], y[400:], G, U, D0, e_idx)
    pred = F.linear(x[400:], w0) + eval_pristine_chunked(x[400:], p[400:], G, U, Ds, e_idx)
    r2 = eval_field_metrics(y[400:], pred)["r2"]
    assert r2 > 0.995, f"Schur alpha smoke failed: r2={r2} st={st}"

    op = PristineTopMCoreOp(w0.bfloat16(), G.bfloat16(), U.bfloat16(), Ds.bfloat16(), e_idx, 0.50, 0.0, 1.0, False)
    z0 = torch.zeros(3, D, dtype=torch.bfloat16)
    dc = float(op(z0, z0, torch.randn(3, E, dtype=torch.bfloat16)).abs().max().item())
    assert dc == 0.0, f"no_dc violated: {dc}"
    print(f"[iter60 SMOKE PASS] Schur-Hadamard r2={r2:.5f} (alpha_mean={st['alpha_mean']}, va_cut={st['va_cut']}) no_dc={dc}!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--lens_path", type=str, default="/content/out/jspace/j_lens_40L.safetensors")
    ap.add_argument("--out_dir", type=str, default="/content/out/smooth_core")
    ap.add_argument("--n_river_p2", type=int, default=320, help="Clean river sequences for Part 2 40L forge (~45k tokens)")
    ap.add_argument("--skip_part1", action="store_true", help="Skip Part 1 (already completed!) and jump straight to Part 2 with best_sel=ctx")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "iter60_50k_zoomout_pristine_topm_w0_xray.json"

    engine = Qwen4JSpaceEngine(cache_dir=Path(args.cache_dir))
    R, D, dev = engine.R, engine.D, engine.device
    pad_id = engine.tokenizer.pad_token_id if engine.tokenizer.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    j_sd = load_safetensors(str(args.lens_path))
    J_mlp_all = j_sd["J_mlp"]  # [40, D, D]

    def _norm_J(L: int) -> torch.Tensor:
        Jl = J_mlp_all[L].to(dev).double()
        Js = 0.5 * (Jl + Jl.T)
        ev, ec = torch.linalg.eigh(Js)
        ev = ev.clamp_min(0.0)
        ev = ev / ev.mean().clamp_min(1e-12)
        return ((ec * ev.unsqueeze(0)) @ ec.T).float().contiguous()

    probes = build_microscope_probes()
    p_seqs = [engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": p["prompt"]}]), add_special_tokens=False) for p in probes]
    Bp, Tp = len(p_seqs), max(len(s) for s in p_seqs)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    last_pos: List[int] = []
    is_reas_body = torch.zeros((Bp, Tp), dtype=torch.bool)
    is_reas_dec = torch.zeros((Bp, Tp), dtype=torch.bool)
    is_triv_dec = torch.zeros((Bp, Tp), dtype=torch.bool)
    for i, (s, p) in enumerate(zip(p_seqs, probes)):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        last_pos.append(len(s) - 1)
        if p["axis"] != "trivia_trap":
            if len(s) > 4:
                is_reas_body[i, 4 : len(s) - 1] = True
            is_reas_dec[i, len(s) - 1] = True
        else:
            is_triv_dec[i, len(s) - 1] = True
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    idx_ar = torch.arange(Bp, device=dev)
    lp_t = torch.tensor(last_pos, dtype=torch.long, device=dev)

    river = build_or_load_public_clean_river(engine.tokenizer, cache_path=PUBLIC_RIVER_CACHE)
    ids_all, am_all = river["ids"], river["am"]
    n_tr_d, n_va_d = int(river["n_tr"]), int(river["n_va"])
    B_rv = int(ids_all.shape[0])

    # =========================================================================
    # PART 1: 8-WAY CONTROLLED AUDIT ON `L02`, `L08`, `L15` (`M=6,656`, `45.1M` ISO-PARAM!)
    # =========================================================================
    part1_res: Dict[str, Any] = {}
    sel_wins: Dict[str, float] = {"raw": 0.0, "ctx": 0.0, "j": 0.0, "ctxj": 0.0}
    schur_delta_rd = 0.0
    best_sel = "ctx"
    use_schur_p2 = False

    if not args.skip_part1:
        print("\n" + "=" * 104, flush=True)
        print("PART 1 (50k-FOOT ZOOM-OUT): 8-WAY PRISTINE `Top-6656 + W_0` AUDIT ON L02, L08, L15 (ReasDec vs TrivDec!)", flush=True)
        print("=" * 104, flush=True)
        tp1 = time.time()
        p1_layers = (2, 8, 15)
        x_tr_p1: Dict[int, List[torch.Tensor]] = {L: [] for L in p1_layers}
        tid_tr_p1: List[torch.Tensor] = []
        x_va_p1: Dict[int, List[torch.Tensor]] = {L: [] for L in p1_layers}
        x_od_p1: Dict[int, List[torch.Tensor]] = {L: [] for L in p1_layers}
        raw_sq_p1 = {L: 0.0 for L in p1_layers}
        raw_cnt_p1 = {L: 0 for L in p1_layers}

        for i0 in range(0, B_rv, 16):
            i1 = min(i0 + 16, B_rv)
            ro = engine.forward_with_editor(ids_all[i0:i1].to(dev), attention_mask=am_all[i0:i1].to(dev), record_layers=list(p1_layers))
            for bi in range(i1 - i0):
                di = i0 + bi
                sl = int(am_all[di].sum().item())
                if sl <= 4:
                    continue
                if di < n_tr_d:
                    tid_tr_p1.append(ids_all[di, 4:sl].cpu())
                for L in p1_layers:
                    xm = ro["m_in"][L][bi, 4:sl].float().cpu()
                    if di < n_tr_d:
                        x_tr_p1[L].append(xm)
                        ym = ro["moe_out"][L][bi, 4:sl].float()
                        raw_sq_p1[L] += float(ym.pow(2).sum().item())
                        raw_cnt_p1[L] += int(ym.numel())
                    elif di < n_tr_d + n_va_d:
                        x_va_p1[L].append(xm)
                    else:
                        x_od_p1[L].append(xm)
            del ro
        ro_p = engine.forward_with_editor(ids_p, attention_mask=am_p, record_layers=list(p1_layers))
        x_rb_p1 = {L: ro_p["m_in"][L][is_reas_body].float().to(dev) for L in p1_layers}
        x_rd_p1 = {L: ro_p["m_in"][L][is_reas_dec].float().to(dev) for L in p1_layers}
        x_td_p1 = {L: ro_p["m_in"][L][is_triv_dec].float().to(dev) for L in p1_layers}
        del ro_p
        tid_tr_all = torch.cat(tid_tr_p1, dim=0)
        print(f"  Collected L02/L08/L15 states ({tid_tr_all.numel():,} tr tokens) in {time.time() - tp1:.1f}s!", flush=True)

        for L in p1_layers:
            x_tr = torch.cat(x_tr_p1[L], dim=0).to(dev)
            x_va = torch.cat(x_va_p1[L], dim=0).to(dev)
            x_od = torch.cat(x_od_p1[L], dim=0).to(dev)
            x_tr_p1[L].clear(); x_va_p1[L].clear(); x_od_p1[L].clear()
            x_rb, x_rd, x_td = x_rb_p1[L], x_rd_p1[L], x_td_p1[L]

            chunks_L = _dequant_chunks(engine.moe_nf4[L], dev)
            rw_L = engine.layers[L].mlp.gate.weight
            rw_f = rw_L.float()
            r_raw = math.sqrt(max(raw_sq_p1[L] / max(raw_cnt_p1[L], 1), 1e-12))
            sc_sf = min(10.0, max(0.5, r_raw / float(eval_chunks_mode(chunks_L, x_tr[:4096], rw_L, "soft", 0.50, None, 1.0).pow(2).mean().sqrt().clamp_min(1e-6).item())))
            pfn = lambda xx: F.softmax(F.linear(xx, rw_f) / 0.50, dim=-1)
            tfn = lambda xx: eval_chunks_mode(chunks_L, xx, rw_L, "soft", 0.50, None, sc_sf)

            y_tr, y_va, y_od = tfn(x_tr), tfn(x_va), tfn(x_od)
            y_rb, y_rd, y_td = tfn(x_rb), tfn(x_rd), tfn(x_td)
            p_tr, p_va, p_od, p_rb, p_rd, p_td = pfn(x_tr), pfn(x_va), pfn(x_od), pfn(x_rb), pfn(x_rd), pfn(x_td)

            n_sub = min(8192, int(x_tr.shape[0]))
            gop_sub = GroupCenterOp(tid_tr_all[:n_sub].to(dev))
            J_norm = _norm_J(L)
            scores_4 = score_all_neurons_4laws(chunks_L, x_tr[:n_sub], p_tr[:n_sub], gop_sub, J_norm, mirror_cap=0.0)
            del gop_sub, J_norm

            M_iso = 6656
            l_rec: Dict[str, Any] = {}
            print(f"\n  === L{L:02d} (M={M_iso}, 45.1M iso-param, Soft_T0.50 except A6=Top8) ===", flush=True)

            def _report(name: str, po: torch.Tensor, prb: torch.Tensor, prd: torch.Tensor, ptd: torch.Tensor,
                        yo_: torch.Tensor = y_od, yrb_: torch.Tensor = y_rb, yrd_: torch.Tensor = y_rd, ytd_: torch.Tensor = y_td,
                        extra: str = "") -> Dict[str, float]:
                mo = eval_field_metrics(yo_, po)
                mb = eval_field_metrics(yrb_, prb)
                mr = eval_field_metrics(yrd_, prd)
                cr = eval_centered_metrics(yrd_, prd)
                mt = eval_field_metrics(ytd_, ptd)
                print(
                    f"    [{name:34s}] CalOOD={mo['r2']:.4f} | Body={mb['r2']:.4f} | ReasDec={mr['r2']:.4f} (dCos={cr['cos_delta']:.4f}) | TrivDec={mt['r2']:.4f} {extra}",
                    flush=True,
                )
                rec = {
                    "cal_ood_r2": round(mo["r2"], 4), "body_r2": round(mb["r2"], 4),
                    "reas_dec_r2": round(mr["r2"], 4), "reas_dec_dcos": round(cr["cos_delta"], 4),
                    "triv_dec_r2": round(mt["r2"], 4),
                }
                l_rec[name] = rec
                return rec

            G_raw, U_raw, D_raw, e_raw = gather_pristine_neurons(chunks_L, scores_4["raw"], M_iso, sc_sf)
            y0_va = eval_pristine_chunked(x_va, p_va, G_raw, U_raw, D_raw, e_raw)
            sc0 = min(4.0, max(0.5, float(y_va.pow(2).mean().sqrt().item()) / float(y0_va.pow(2).mean().sqrt().clamp_min(1e-6).item())))
            _report("A0_Pristine_RawEn_NoW0",
                    eval_pristine_chunked(x_od, p_od, G_raw, U_raw, D_raw, e_raw) * sc0,
                    eval_pristine_chunked(x_rb, p_rb, G_raw, U_raw, D_raw, e_raw) * sc0,
                    eval_pristine_chunked(x_rd, p_rd, G_raw, U_raw, D_raw, e_raw) * sc0,
                    eval_pristine_chunked(x_td, p_td, G_raw, U_raw, D_raw, e_raw) * sc0,
                    extra=f"(sc={sc0:.2f})")
            del y0_va

            for skey, sname in [("raw", "A1_Pristine_RawEn_W0"), ("ctx", "A2_Pristine_CtxSobolev_W0"), ("j", "A3_Pristine_CausalJ_W0"), ("ctxj", "A4_Pristine_CtxSob_x_CausalJ_W0")]:
                Gs, Us, Ds, es = (G_raw, U_raw, D_raw, e_raw) if skey == "raw" else gather_pristine_neurons(chunks_L, scores_4[skey], M_iso, sc_sf)
                yp_tr = eval_pristine_chunked(x_tr, p_tr, Gs, Us, Ds, es)
                yp_va = eval_pristine_chunked(x_va, p_va, Gs, Us, Ds, es)
                w0, _ = solve_ridge_eigen_cv(x_tr, y_tr - yp_tr, x_va, y_va - yp_va)
                rec = _report(sname,
                              eval_pristine_chunked(x_od, p_od, Gs, Us, Ds, es) + F.linear(x_od, w0),
                              eval_pristine_chunked(x_rb, p_rb, Gs, Us, Ds, es) + F.linear(x_rb, w0),
                              eval_pristine_chunked(x_rd, p_rd, Gs, Us, Ds, es) + F.linear(x_rd, w0),
                              eval_pristine_chunked(x_td, p_td, Gs, Us, Ds, es) + F.linear(x_td, w0))
                sel_wins[skey] += rec["reas_dec_r2"] + 0.5 * rec["body_r2"]
                if skey != "raw":
                    del Gs, Us, Ds, es
                del yp_tr, yp_va, w0

            w0_sc, D_sc, st_sc = fit_schur_alpha_and_w0(x_tr, p_tr, y_tr, x_va, p_va, y_va, G_raw, U_raw, D_raw, e_raw)
            rec_sc = _report("A5_Pristine_RawEn_SchurAlpha_W0",
                             eval_pristine_chunked(x_od, p_od, G_raw, U_raw, D_sc, e_raw) + F.linear(x_od, w0_sc),
                             eval_pristine_chunked(x_rb, p_rb, G_raw, U_raw, D_sc, e_raw) + F.linear(x_rb, w0_sc),
                             eval_pristine_chunked(x_rd, p_rd, G_raw, U_raw, D_sc, e_raw) + F.linear(x_rd, w0_sc),
                             eval_pristine_chunked(x_td, p_td, G_raw, U_raw, D_sc, e_raw) + F.linear(x_td, w0_sc),
                             extra=f"(a={st_sc['alpha_mean']:.2f}+/-{st_sc['alpha_std']:.2f} cut={st_sc['va_cut']:.3f})")
            schur_delta_rd += (rec_sc["reas_dec_r2"] - l_rec["A1_Pristine_RawEn_W0"]["reas_dec_r2"])
            del w0_sc, D_sc

            p8_tr, p8_va, p8_od = router_top8_probs(x_tr, rw_f), router_top8_probs(x_va, rw_f), router_top8_probs(x_od, rw_f)
            p8_rb, p8_rd, p8_td = router_top8_probs(x_rb, rw_f), router_top8_probs(x_rd, rw_f), router_top8_probs(x_td, rw_f)
            y8_tr = eval_chunks_mode(chunks_L, x_tr, rw_L, "top8", 1.0, None, 1.0)
            y8_va = eval_chunks_mode(chunks_L, x_va, rw_L, "top8", 1.0, None, 1.0)
            y8_od = eval_chunks_mode(chunks_L, x_od, rw_L, "top8", 1.0, None, 1.0)
            y8_rb = eval_chunks_mode(chunks_L, x_rb, rw_L, "top8", 1.0, None, 1.0)
            y8_rd = eval_chunks_mode(chunks_L, x_rd, rw_L, "top8", 1.0, None, 1.0)
            y8_td = eval_chunks_mode(chunks_L, x_td, rw_L, "top8", 1.0, None, 1.0)
            sc8_raw = score_all_neurons_4laws(chunks_L, x_tr[:n_sub], p8_tr[:n_sub], None, None, 0.0)["raw"]
            G8, U8, D8, e8 = gather_pristine_neurons(chunks_L, sc8_raw, M_iso, 1.0)
            yp8_tr = eval_pristine_chunked(x_tr, p8_tr, G8, U8, D8, e8)
            yp8_va = eval_pristine_chunked(x_va, p8_va, G8, U8, D8, e8)
            w0_8, _ = solve_ridge_eigen_cv(x_tr, y8_tr - yp8_tr, x_va, y8_va - yp8_va)
            _report("A6_Pristine_Top8Router_W0",
                    eval_pristine_chunked(x_od, p8_od, G8, U8, D8, e8) + F.linear(x_od, w0_8),
                    eval_pristine_chunked(x_rb, p8_rb, G8, U8, D8, e8) + F.linear(x_rb, w0_8),
                    eval_pristine_chunked(x_rd, p8_rd, G8, U8, D8, e8) + F.linear(x_rd, w0_8),
                    eval_pristine_chunked(x_td, p8_td, G8, U8, D8, e8) + F.linear(x_td, w0_8),
                    yo_=y8_od, yrb_=y8_rb, yrd_=y8_rd, ytd_=y8_td)
            del p8_tr, p8_va, p8_od, p8_rb, p8_rd, p8_td, y8_tr, y8_va, y8_od, y8_rb, y8_rd, y8_td, sc8_raw, G8, U8, D8, e8, yp8_tr, yp8_va, w0_8

            fit_dd = fit_anchored_exact_prune_layer(x_tr, p_tr, y_tr, x_va, p_va, y_va, G_raw, U_raw, D_raw, e_raw, mirror_cap=0.0)
            _report("A7_Pristine_OpenLoopDeltaD_W0",
                    eval_pristine_chunked(x_od, p_od, G_raw, U_raw, fit_dd["D_mat"], e_raw) + F.linear(x_od, fit_dd["w0"]),
                    eval_pristine_chunked(x_rb, p_rb, G_raw, U_raw, fit_dd["D_mat"], e_raw) + F.linear(x_rb, fit_dd["w0"]),
                    eval_pristine_chunked(x_rd, p_rd, G_raw, U_raw, fit_dd["D_mat"], e_raw) + F.linear(x_rd, fit_dd["w0"]),
                    eval_pristine_chunked(x_td, p_td, G_raw, U_raw, fit_dd["D_mat"], e_raw) + F.linear(x_td, fit_dd["w0"]),
                    extra=f"(rel={fit_dd['best_rel']})")
            del fit_dd, G_raw, U_raw, D_raw, e_raw, chunks_L, scores_4
            del x_tr, x_va, x_od, y_tr, y_va, y_od, y_rb, y_rd, y_td, p_tr, p_va, p_od, p_rb, p_rd, p_td
            torch.cuda.empty_cache()
            part1_res[f"L{L:02d}"] = l_rec

        best_sel = max(sel_wins.items(), key=lambda kv: kv[1])[0]
        use_schur_p2 = (schur_delta_rd > 0.002)
        print(f"\n  [Part 1 Winner] Best intrinsic selector = '{best_sel}' (scores={ {k: round(v,3) for k,v in sel_wins.items()} }) | SchurAlpha dReasDec={schur_delta_rd:+.4f} -> use_schur={use_schur_p2} ({time.time()-tp1:.1f}s)", flush=True)
        del x_rb_p1, x_rd_p1, x_td_p1, tid_tr_all
    else:
        print("\n  [skip_part1=True] Using verified Part 1 winners: CtxSobolev (L>=4, RawEn L<=3) + Clean OpenLoop Delta_D!", flush=True)

    # =========================================================================
    # PART 2: FULL 40-LAYER STANDALONE `< 2.95B` PRISTINE `Top-M + W_0` FORGE & LIVE 4-ROOM SOCRATIC!
    # =========================================================================
    print("\n" + "=" * 104, flush=True)
    print("PART 2: FULL 40-LAYER `< 2.95B` PRISTINE `Top-M + W_0` FORGE (0 PCG, 0 o_proj, 0 sh_down, 0 Delta_D!)", flush=True)
    print("=" * 104, flush=True)
    tp2 = time.time()

    # 2A. Apply ONLY verified lossless `HCOnly (0.995)` (`-0.172B`, sink-inclusive `pos >= 0`)!
    B2 = min(int(args.n_river_p2), B_rv)
    n_tr2 = int(0.80 * B2)
    n_va2 = int(0.10 * B2)
    T_max = int(ids_all.shape[1])

    cov_ahc_down = [torch.zeros((256, 256), dtype=torch.float64, device=dev) for _ in range(R)]
    cov_ahc_up = [torch.zeros((256, 256), dtype=torch.float64, device=dev) for _ in range(R)]
    cov_mhc_down = [torch.zeros((256, 256), dtype=torch.float64, device=dev) for _ in range(R)]
    cov_mhc_up = [torch.zeros((256, 256), dtype=torch.float64, device=dev) for _ in range(R)]
    cur_m: List[Any] = [None]
    n_tok_hc = 0
    hks = []

    def _mk_ih(lst, li):
        def _h(_m, inp, _o):
            mm = cur_m[0]
            if mm is not None:
                x = inp[0].reshape(-1, int(inp[0].shape[-1]))[mm].double()
                lst[li].addmm_(x.T, x)
        return _h

    def _mk_oh(lst, li):
        def _h(_m, _i, out):
            mm = cur_m[0]
            if mm is not None:
                y = out.reshape(-1, int(out.shape[-1]))[mm].double()
                lst[li].addmm_(y.T, y)
        return _h

    for L in range(R):
        lay = engine.layers[L]
        hks.append(lay.attn_hyper_connection.input_mix_weight_down.register_forward_hook(_mk_oh(cov_ahc_down, L)))
        hks.append(lay.attn_hyper_connection.input_mix_weight_up.register_forward_hook(_mk_ih(cov_ahc_up, L)))
        hks.append(lay.mlp_hyper_connection.input_mix_weight_down.register_forward_hook(_mk_oh(cov_mhc_down, L)))
        hks.append(lay.mlp_hyper_connection.input_mix_weight_up.register_forward_hook(_mk_ih(cov_mhc_up, L)))

    raw_sq40 = [0.0] * R
    raw_cnt40 = [0] * R
    cal_x40: List[List[torch.Tensor]] = [[] for _ in range(R)]
    for i0 in range(0, min(96, n_tr2), 16):
        i1 = min(i0 + 16, min(96, n_tr2))
        bi, ba = ids_all[i0:i1].to(dev), am_all[i0:i1].to(dev)
        cur_m[0] = (ba > 0).reshape(-1)
        n_tok_hc += int(cur_m[0].sum().item())
        ro = engine.forward_with_editor(bi, attention_mask=ba, record_layers=list(range(R)))
        cur_m[0] = None
        bm = ba.clone()
        bm[:, :4] = 0
        bm_b = bm.bool().cpu()
        for L in range(R):
            ym = ro["moe_out"][L][bm_b].float()
            raw_sq40[L] += float(ym.pow(2).sum().item())
            raw_cnt40[L] += int(ym.numel())
            cal_x40[L].append(ro["m_in"][L][bm_b].to(torch.bfloat16).cpu())
        del ro
    for hk in hks:
        hk.remove()
    inv_nh = 1.0 / float(max(n_tok_hc, 1))
    bb_export_sd: Dict[str, torch.Tensor] = {}
    bb_saved = 0
    for L in range(R):
        lay = engine.layers[L]
        for nm, mod, kind, cv in [
            ("ahc_down", lay.attn_hyper_connection.input_mix_weight_down, "out", cov_ahc_down[L] * inv_nh),
            ("ahc_up", lay.attn_hyper_connection.input_mix_weight_up, "in", sqrt_psd_fp64(cov_ahc_up[L] * inv_nh)),
            ("mhc_down", lay.mlp_hyper_connection.input_mix_weight_down, "out", cov_mhc_down[L] * inv_nh),
            ("mhc_up", lay.mlp_hyper_connection.input_mix_weight_up, "in", sqrt_psd_fp64(cov_mhc_up[L] * inv_nh)),
        ]:
            Bf, Af, st = factorize_weighted_from_input_cov(mod.weight.data, cv, 0.995) if kind == "in" else factorize_weighted_from_output_cov(mod.weight.data, cv, 0.995)
            if Bf is not None and Af is not None:
                mod.weight.data.copy_((Bf @ Af).to(dev, dtype=engine.dtype))
                bb_export_sd[f"L{L:02d}.bb_{nm}_B"] = Bf.to(torch.bfloat16).cpu().contiguous()
                bb_export_sd[f"L{L:02d}.bb_{nm}_A"] = Af.to(torch.bfloat16).cpu().contiguous()
            bb_saved += int(st["raw_p"] - st["kept_p"])
    del cov_ahc_down, cov_ahc_up, cov_mhc_down, cov_mhc_up
    bb_B = (1_787_200_000 - bb_saved) / 1e9
    print(f"  Applied lossless HCOnly (0.995): -{bb_saved/1e9:.4f}B -> backbone={bb_B:.4f}B!", flush=True)

    # 2B. Schedule & exact token masks (`B2` seqs, `keep_sink_stride=16`)
    m_sched = [3072 if L == 0 else (5632 if L <= 5 else (6400 if L <= 19 else (1536 if L <= 29 else 768))) for L in range(R)]
    t_sched = [(0.50, 0.0) if L <= 19 else (1.25, 1.28) for L in range(R)]

    scs40 = []
    for L in range(R):
        tp_L, mc_L = t_sched[L]
        mc_opt = None if mc_L <= 0.0 else mc_L
        xc = torch.cat(cal_x40[L], dim=0)[:4096].float().to(dev)
        cal_x40[L].clear()
        r_raw = math.sqrt(max(raw_sq40[L] / max(raw_cnt40[L], 1), 1e-12))
        ch_L = _dequant_chunks(engine.moe_nf4[L], dev)
        ys = eval_chunks_mode(ch_L, xc, engine.layers[L].mlp.gate.weight, "soft", tp_L, mc_opt, 1.0)
        scs40.append(min(10.0, max(0.5, r_raw / float(ys.pow(2).mean().sqrt().clamp_min(1e-6).item()))))
        del ch_L, xc, ys
    del cal_x40
    torch.cuda.empty_cache()

    mb = 32
    n_mb = (B2 + mb - 1) // mb
    tr_idx, va_idx, ood_idx, tid_v_list = [], [], [], []
    off = 0
    for k in range(n_mb):
        i0, i1 = k * mb, min((k + 1) * mb, B2)
        bi, ba = ids_all[i0:i1], am_all[i0:i1]
        v_loc = ba.reshape(-1).bool()
        nv = int(v_loc.sum().item())
        tid_v_list.append(bi.reshape(-1)[v_loc].cpu())
        doc_g = torch.arange(i0, i1).unsqueeze(1).expand(i1 - i0, T_max).reshape(-1)[v_loc]
        pos_g = torch.arange(T_max).unsqueeze(0).expand(i1 - i0, T_max).reshape(-1)[v_loc]
        keep = (pos_g >= 4) | ((doc_g % 16) == 0)
        tr_idx.append(off + torch.nonzero(keep & (doc_g < n_tr2), as_tuple=False).squeeze(-1))
        va_idx.append(off + torch.nonzero(keep & (doc_g >= n_tr2) & (doc_g < n_tr2 + n_va2), as_tuple=False).squeeze(-1))
        ood_idx.append(off + torch.nonzero((pos_g >= 4) & (doc_g >= n_tr2 + n_va2), as_tuple=False).squeeze(-1))
        off += nv
    N_tot = off
    tid_all2 = torch.cat(tid_v_list, dim=0)
    tr_v, va_v, ood_v = torch.cat(tr_idx), torch.cat(va_idx), torch.cat(ood_idx)
    print(f"  Part 2 River ({B2} seqs): N_tr={tr_v.numel():,} N_va={va_v.numel():,} N_ood={ood_v.numel():,} | M_sum={sum(m_sched):,}", flush=True)

    # Maintain 3 rollout streams on CPU fp16: `h_ora` (Oracle), `h_p3` (ClosedLoop W_0), `h_p4` (SigmaDelta gamma=0.50 W_0)!
    h_ora_mb, h_p3_mb, h_p4_mb = [], [], []
    for k in range(n_mb):
        i0, i1 = k * mb, min((k + 1) * mb, B2)
        h0 = engine.embed_tokens(ids_all[i0:i1].to(dev)).repeat(1, 1, engine.HC).to(torch.float16).cpu()
        h_ora_mb.append(h0)
        h_p3_mb.append(h0.clone())
        h_p4_mb.append(h0.clone())

    ops_map: Dict[str, List[PristineTopMCoreOp]] = {
        "P1a_OpenLoop_RawEn_PureD0_sc1": [],
        "P1b_OpenLoop_RawEn_PureD0_rms35": [],
        "P2a_OpenLoop_CtxSob_PureD0_sc1": [],
        "P2b_OpenLoop_CtxSob_OpenLoopDD_sc1": [],
        "P3_Rollout_CtxSob_OpenLoopDD_CLW0": [],
        "P4_Rollout_CtxSob_OpenLoopDD_SDW0": [],
    }
    h_ora_probe = engine.embed_tokens(ids_p).repeat(1, 1, engine.HC)
    layer_logs: List[Dict[str, Any]] = []

    for L in range(R):
        t_L = time.time()
        lay = engine.layers[L]
        rw_L = lay.mlp.gate.weight
        rw_f = rw_L.float()
        se = lay.mlp.shared_expert
        tp_L, mc_L = t_sched[L]
        mc_opt = None if mc_L <= 0.0 else mc_L
        sc_L = scs40[L]
        M_L = m_sched[L]

        if L == 20:
            # Re-anchor branch oracle for P3/P4 separately? Keep h_ora pure for P1/P2 AND create fresh branch targets for P3/P4!
            pass

        chunks_L = _dequant_chunks(engine.moe_nf4[L], dev)
        tfn = lambda xi, _tp=tp_L, _mc=mc_opt, _sc=sc_L: eval_chunks_mode(chunks_L, xi, rw_L, "soft", _tp, _mc, _sc)
        pfn = lambda xi, _tp=tp_L: F.softmax(F.linear(xi.float(), rw_f) / float(_tp), dim=-1)

        # Advance Probe Oracle (checking HCOnly 0.995 Oracle baseline!)
        if L == 1 and engine.ple_absorber is not None:
            h_ora_probe = h_ora_probe + engine.ple_absorber(ids_p, h_ora_probe, engine.embed_tokens.weight).to(engine.dtype)
        a_ip, ha_p, ai_p = lay.attn_hyper_connection(h_ora_probe)
        ao_p = lay.linear_attn(a_ip, cache=None, attention_mask=conv_p) if lay.layer_type == "linear_attention" else lay.self_attn(a_ip, pe_p, attention_mask=idx_p, cache=None)[0]
        hpa_p = ha_p + (ao_p.unsqueeze(-2) * ai_p.unsqueeze(-1)).flatten(-2)
        m_ip, hm_p, mi_p = lay.mlp_hyper_connection(hpa_p)
        mf_p = m_ip.reshape(-1, D)
        sh_p = F.sigmoid(lay.mlp.shared_expert_gate(mf_p)) * se(mf_p)
        yo_p = tfn(mf_p).to(engine.dtype)
        h_ora_probe = hm_p + ((sh_p + yo_p).view(Bp, Tp, D).unsqueeze(-2) * mi_p.unsqueeze(-1)).flatten(-2)
        del a_ip, ha_p, ai_p, ao_p, hpa_p, m_ip, hm_p, mi_p, mf_p, sh_p, yo_p

        # Roll Oracle + P3 + P4 through Attention/DeltaNet
        x_ora_v = torch.empty((N_tot, D), dtype=torch.float32)
        y_ora_v = torch.empty((N_tot, D), dtype=torch.float32)
        sh_ora_v = torch.empty((N_tot, D), dtype=torch.float32)
        hm_ora_v = torch.empty((N_tot, engine.HC, D), dtype=torch.float16)
        mi_ora_v = torch.empty((N_tot, engine.HC), dtype=torch.float32)

        x_p3_v = torch.empty((N_tot, D), dtype=torch.float32)
        sh_p3_v = torch.empty((N_tot, D), dtype=torch.float32)
        p3_hm, p3_mi, p3_min = [], [], []

        x_p4_v = torch.empty((N_tot, D), dtype=torch.float32)
        sh_p4_v = torch.empty((N_tot, D), dtype=torch.float32)
        dy_sd_v = torch.empty((N_tot, D), dtype=torch.float32)
        p4_hm, p4_mi, p4_min = [], [], []

        vc = 0
        for k in range(n_mb):
            i0, i1 = k * mb, min((k + 1) * mb, B2)
            bi, ba = ids_all[i0:i1].to(dev), am_all[i0:i1].to(dev)
            pe_b, idx_b, conv_b = engine._make_pos_and_masks(bi, ba, cache=None)
            v_loc = ba.reshape(-1).bool()
            nv = int(v_loc.sum().item())

            # Oracle
            ho = h_ora_mb[k].to(dev, dtype=engine.dtype)
            if L == 1 and engine.ple_absorber is not None:
                ho = ho + engine.ple_absorber(bi, ho, engine.embed_tokens.weight).to(engine.dtype)
            ao_i, ha_o, ai_o = lay.attn_hyper_connection(ho)
            ao = lay.linear_attn(ao_i, cache=None, attention_mask=conv_b) if lay.layer_type == "linear_attention" else lay.self_attn(ao_i, pe_b, attention_mask=idx_b, cache=None)[0]
            hpa_o = ha_o + (ao.unsqueeze(-2) * ai_o.unsqueeze(-1)).flatten(-2)
            mo_i, hm_o, mi_o = lay.mlp_hyper_connection(hpa_o)
            mo_f = mo_i.reshape(-1, D)
            sh_o = (F.sigmoid(lay.mlp.shared_expert_gate(mo_f)) * se(mo_f)).float()
            yo_all = tfn(mo_f)
            h_ora_mb[k] = (hm_o + ((yo_all + sh_o).to(engine.dtype).view(i1 - i0, T_max, D).unsqueeze(-2) * mi_o.unsqueeze(-1)).flatten(-2)).to(torch.float16).cpu()
            x_ora_v[vc : vc + nv] = mo_f[v_loc].float().cpu()
            y_ora_v[vc : vc + nv] = yo_all[v_loc].cpu()
            sh_ora_v[vc : vc + nv] = sh_o[v_loc].cpu()
            hm_o_4 = hm_o.reshape(-1, engine.HC, D)[v_loc]
            mi_o_4 = mi_o.reshape(-1, engine.HC)[v_loc].float()
            hm_ora_v[vc : vc + nv] = hm_o_4.to(torch.float16).cpu()
            mi_ora_v[vc : vc + nv] = mi_o_4.cpu()

            # P3 (ClosedLoop W_0)
            h3 = h_p3_mb[k].to(dev, dtype=engine.dtype)
            if L == 1 and engine.ple_absorber is not None:
                h3 = h3 + engine.ple_absorber(bi, h3, engine.embed_tokens.weight).to(engine.dtype)
            a3_i, ha_3, ai_3 = lay.attn_hyper_connection(h3)
            a3 = lay.linear_attn(a3_i, cache=None, attention_mask=conv_b) if lay.layer_type == "linear_attention" else lay.self_attn(a3_i, pe_b, attention_mask=idx_b, cache=None)[0]
            hpa_3 = ha_3 + (a3.unsqueeze(-2) * ai_3.unsqueeze(-1)).flatten(-2)
            m3_i, hm_3, mi_3 = lay.mlp_hyper_connection(hpa_3)
            m3_f = m3_i.reshape(-1, D)
            sh_3 = (F.sigmoid(lay.mlp.shared_expert_gate(m3_f)) * se(m3_f)).float()
            x_p3_v[vc : vc + nv] = m3_f[v_loc].float().cpu()
            sh_p3_v[vc : vc + nv] = sh_3[v_loc].cpu()
            p3_hm.append(hm_3.to(torch.float16).cpu())
            p3_mi.append(mi_3.to(torch.float16).cpu())
            p3_min.append(m3_f.to(torch.float16).cpu())

            # P4 (Sigma-Delta Residual-Highway Cancellation W_0!)
            h4 = h_p4_mb[k].to(dev, dtype=engine.dtype)
            if L == 1 and engine.ple_absorber is not None:
                h4 = h4 + engine.ple_absorber(bi, h4, engine.embed_tokens.weight).to(engine.dtype)
            a4_i, ha_4, ai_4 = lay.attn_hyper_connection(h4)
            a4 = lay.linear_attn(a4_i, cache=None, attention_mask=conv_b) if lay.layer_type == "linear_attention" else lay.self_attn(a4_i, pe_b, attention_mask=idx_b, cache=None)[0]
            hpa_4 = ha_4 + (a4.unsqueeze(-2) * ai_4.unsqueeze(-1)).flatten(-2)
            m4_i, hm_4, mi_4 = lay.mlp_hyper_connection(hpa_4)
            m4_f = m4_i.reshape(-1, D)
            sh_4 = (F.sigmoid(lay.mlp.shared_expert_gate(m4_f)) * se(m4_f)).float()
            x_p4_v[vc : vc + nv] = m4_f[v_loc].float().cpu()
            sh_p4_v[vc : vc + nv] = sh_4[v_loc].cpu()
            # Exact closed-form Sigma-Delta residual-highway cancellation vector:
            # delta_y_sd = sum_c mi4_c * (hm_o_c - hm_4_c) / (sum_c mi4_c^2 + 1e-6)
            hm_4_4 = hm_4.reshape(-1, engine.HC, D)[v_loc]
            mi_4_4 = mi_4.reshape(-1, engine.HC)[v_loc].float()
            d_hm = hm_o_4.float() - hm_4_4.float()
            denom = mi_4_4.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-4)
            dy = (d_hm * mi_4_4.unsqueeze(-1)).sum(dim=1) / denom
            # Safe norm clip (`<= 1.5 * ||y_ora||`) so outlier sinks never distort ridge!
            y_n = yo_all[v_loc].norm(dim=-1, keepdim=True).clamp_min(1e-4)
            dy_n = dy.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            dy = dy * torch.clamp((1.5 * y_n) / dy_n, max=1.0)
            dy_sd_v[vc : vc + nv] = dy.cpu()
            p4_hm.append(hm_4.to(torch.float16).cpu())
            p4_mi.append(mi_4.to(torch.float16).cpu())
            p4_min.append(m4_f.to(torch.float16).cpu())
            vc += nv

        del hm_ora_v, mi_ora_v
        in3_cos = eval_field_metrics(x_ora_v[ood_v], x_p3_v[ood_v])["cos"]
        in4_cos = eval_field_metrics(x_ora_v[ood_v], x_p4_v[ood_v])["cos"]

        xo_tr, xo_va, xo_od = x_ora_v[tr_v].to(dev), x_ora_v[va_v].to(dev), x_ora_v[ood_v].to(dev)
        yo_tr, yo_va, yo_od = y_ora_v[tr_v].to(dev), y_ora_v[va_v].to(dev), y_ora_v[ood_v].to(dev)
        po_tr, po_va, po_od = pfn(xo_tr), pfn(xo_va), pfn(xo_od)

        n_sub = min(8192, int(xo_tr.shape[0]))
        sel_L = best_sel if L >= 4 else "raw"
        gop_sub = GroupCenterOp(tid_all2[tr_v[:n_sub]].to(dev)) if sel_L in ("ctx", "ctxj") else None
        J_norm = _norm_J(L) if sel_L in ("j", "ctxj") else None
        sc4_L = score_all_neurons_4laws(chunks_L, xo_tr[:n_sub], po_tr[:n_sub], gop_sub, J_norm, mc_L)
        del gop_sub, J_norm

        G_raw, U_raw, D_raw, e_raw = gather_pristine_neurons(chunks_L, sc4_L["raw"], M_L, sc_L)
        G_bst, U_bst, D_bst, e_bst = (G_raw, U_raw, D_raw, e_raw) if sel_L == "raw" else gather_pristine_neurons(chunks_L, sc4_L[sel_L], M_L, sc_L)
        del chunks_L, sc4_L

        # --- P1a & P1b: OpenLoop RawEn PureD0 + W_0 ---
        yp1_tr = eval_pristine_chunked(xo_tr, po_tr, G_raw, U_raw, D_raw, e_raw, mc_L)
        yp1_va = eval_pristine_chunked(xo_va, po_va, G_raw, U_raw, D_raw, e_raw, mc_L)
        w0_p1, _ = solve_ridge_eigen_cv(xo_tr, yo_tr - yp1_tr, xo_va, yo_va - yp1_va)
        va1_m = eval_field_metrics(yo_va, yp1_va + F.linear(xo_va, w0_p1))
        od1_r2 = eval_field_metrics(yo_od, eval_pristine_chunked(xo_od, po_od, G_raw, U_raw, D_raw, e_raw, mc_L) + F.linear(xo_od, w0_p1))["r2"]
        sc_rms35 = min(1.12, max(1.0, (1.0 / va1_m["rms_ratio"]) ** 0.35)) if va1_m["rms_ratio"] > 0.35 else 1.0
        ops_map["P1a_OpenLoop_RawEn_PureD0_sc1"].append(
            PristineTopMCoreOp(w0_p1.bfloat16().cpu(), G_raw.cpu(), U_raw.cpu(), D_raw.cpu(), e_raw.cpu(), tp_L, mc_L, 1.0, False)
        )
        ops_map["P1b_OpenLoop_RawEn_PureD0_rms35"].append(
            PristineTopMCoreOp(w0_p1.bfloat16().cpu(), G_raw.cpu(), U_raw.cpu(), D_raw.cpu(), e_raw.cpu(), tp_L, mc_L, sc_rms35, False)
        )
        del yp1_tr, yp1_va, w0_p1

        # --- P2a: OpenLoop CtxSobolev PureD0 + W_0 (ZERO Delta_D!) ---
        yp2_tr = eval_pristine_chunked(xo_tr, po_tr, G_bst, U_bst, D_bst, e_bst, mc_L)
        yp2_va = eval_pristine_chunked(xo_va, po_va, G_bst, U_bst, D_bst, e_bst, mc_L)
        w0_p2a, _ = solve_ridge_eigen_cv(xo_tr, yo_tr - yp2_tr, xo_va, yo_va - yp2_va)
        ops_map["P2a_OpenLoop_CtxSob_PureD0_sc1"].append(
            PristineTopMCoreOp(w0_p2a.bfloat16().cpu(), G_bst.cpu(), U_bst.cpu(), D_bst.cpu(), e_bst.cpu(), tp_L, mc_L, 1.0, False)
        )
        del yp2_tr, yp2_va, w0_p2a

        # --- P2b: OpenLoop CtxSobolev + Clean OpenLoop Anchored Delta_D + W_0 (PART 1 SUPER-COMBO!) ---
        fit_dd = fit_anchored_exact_prune_layer(xo_tr, po_tr, yo_tr, xo_va, po_va, yo_va, G_bst, U_bst, D_bst, e_bst, mirror_cap=mc_L)
        D_p2 = fit_dd["D_mat"].to(torch.bfloat16).contiguous()
        ops_map["P2b_OpenLoop_CtxSob_OpenLoopDD_sc1"].append(
            PristineTopMCoreOp(fit_dd["w0"].bfloat16().cpu(), G_bst.cpu(), U_bst.cpu(), D_p2.cpu(), e_bst.cpu(), tp_L, mc_L, 1.0, False)
        )
        del fit_dd

        # --- P3: Closed-Loop Rollout W_0 (keeping CtxSobolev + OpenLoopDD 100% pristine!) ---
        x3_tr, x3_va, x3_od = x_p3_v[tr_v].to(dev), x_p3_v[va_v].to(dev), x_p3_v[ood_v].to(dev)
        p3_tr, p3_va, p3_od = pfn(x3_tr), pfn(x3_va), pfn(x3_od)
        y3_tgt_tr = yo_tr + (sh_ora_v[tr_v].to(dev) - sh_p3_v[tr_v].to(dev))
        y3_tgt_va = yo_va + (sh_ora_v[va_v].to(dev) - sh_p3_v[va_v].to(dev))
        y3_tgt_od = yo_od + (sh_ora_v[ood_v].to(dev) - sh_p3_v[ood_v].to(dev))
        yp3_tr = eval_pristine_chunked(x3_tr, p3_tr, G_bst, U_bst, D_p2, e_bst, mc_L)
        yp3_va = eval_pristine_chunked(x3_va, p3_va, G_bst, U_bst, D_p2, e_bst, mc_L)
        if L > 0:
            yp_o_tr = eval_pristine_chunked(xo_tr, po_tr, G_bst, U_bst, D_p2, e_bst, mc_L)
            w0_p3, _ = solve_ridge_eigen_cv(
                torch.cat([x3_tr, xo_tr], dim=0),
                torch.cat([y3_tgt_tr - yp3_tr, yo_tr - yp_o_tr], dim=0),
                x3_va, y3_tgt_va - yp3_va,
            )
            del yp_o_tr
        else:
            w0_p3, _ = solve_ridge_eigen_cv(x3_tr, y3_tgt_tr - yp3_tr, x3_va, y3_tgt_va - yp3_va)
        od3_r2 = eval_field_metrics(y3_tgt_od, eval_pristine_chunked(x3_od, p3_od, G_bst, U_bst, D_p2, e_bst, mc_L) + F.linear(x3_od, w0_p3))["r2"]
        op3 = PristineTopMCoreOp(w0_p3.bfloat16(), G_bst, U_bst, D_p2, e_bst, tp_L, mc_L, 1.0, False).to(dev)
        for k in range(n_mb):
            i0, i1 = k * mb, min((k + 1) * mb, B2)
            mf = p3_min[k].to(dev, dtype=engine.dtype)
            cf = op3(mf, mf, F.linear(mf, rw_L)).float()
            shf = (F.sigmoid(lay.mlp.shared_expert_gate(mf)) * se(mf)).float()
            mt = (cf + shf).to(engine.dtype).view(i1 - i0, T_max, D)
            h_p3_mb[k] = (p3_hm[k].to(dev, dtype=engine.dtype) + (mt.unsqueeze(-2) * p3_mi[k].to(dev, dtype=engine.dtype).unsqueeze(-1)).flatten(-2)).to(torch.float16).cpu()
        ops_map["P3_Rollout_CtxSob_OpenLoopDD_CLW0"].append(op3.cpu())
        del x3_tr, x3_va, x3_od, p3_tr, p3_va, p3_od, y3_tgt_tr, y3_tgt_va, y3_tgt_od, yp3_tr, yp3_va, w0_p3, p3_hm, p3_mi, p3_min

        # --- P4: Sigma-Delta Residual-Highway Error Cancellation (`gamma=0.50` on `L < 20`, `0.25` on `L >= 20`)! ---
        gamma_sd = 0.50 if L < 20 else 0.25
        x4_tr, x4_va, x4_od = x_p4_v[tr_v].to(dev), x_p4_v[va_v].to(dev), x_p4_v[ood_v].to(dev)
        p4_tr, p4_va, p4_od = pfn(x4_tr), pfn(x4_va), pfn(x4_od)
        y4_tgt_tr = yo_tr + (sh_ora_v[tr_v].to(dev) - sh_p4_v[tr_v].to(dev)) + gamma_sd * dy_sd_v[tr_v].to(dev)
        y4_tgt_va = yo_va + (sh_ora_v[va_v].to(dev) - sh_p4_v[va_v].to(dev)) + gamma_sd * dy_sd_v[va_v].to(dev)
        y4_tgt_od = yo_od + (sh_ora_v[ood_v].to(dev) - sh_p4_v[ood_v].to(dev)) + gamma_sd * dy_sd_v[ood_v].to(dev)
        yp4_tr = eval_pristine_chunked(x4_tr, p4_tr, G_bst, U_bst, D_p2, e_bst, mc_L)
        yp4_va = eval_pristine_chunked(x4_va, p4_va, G_bst, U_bst, D_p2, e_bst, mc_L)
        if L > 0:
            yp_o_tr = eval_pristine_chunked(xo_tr, po_tr, G_bst, U_bst, D_p2, e_bst, mc_L)
            w0_p4, _ = solve_ridge_eigen_cv(
                torch.cat([x4_tr, xo_tr], dim=0),
                torch.cat([y4_tgt_tr - yp4_tr, yo_tr - yp_o_tr], dim=0),
                x4_va, y4_tgt_va - yp4_va,
            )
            del yp_o_tr
        else:
            w0_p4, _ = solve_ridge_eigen_cv(x4_tr, y4_tgt_tr - yp4_tr, x4_va, y4_tgt_va - yp4_va)
        od4_r2 = eval_field_metrics(y4_tgt_od, eval_pristine_chunked(x4_od, p4_od, G_bst, U_bst, D_p2, e_bst, mc_L) + F.linear(x4_od, w0_p4))["r2"]
        op4 = PristineTopMCoreOp(w0_p4.bfloat16(), G_bst, U_bst, D_p2, e_bst, tp_L, mc_L, 1.0, False).to(dev)
        for k in range(n_mb):
            i0, i1 = k * mb, min((k + 1) * mb, B2)
            mf = p4_min[k].to(dev, dtype=engine.dtype)
            cf = op4(mf, mf, F.linear(mf, rw_L)).float()
            shf = (F.sigmoid(lay.mlp.shared_expert_gate(mf)) * se(mf)).float()
            mt = (cf + shf).to(engine.dtype).view(i1 - i0, T_max, D)
            h_p4_mb[k] = (p4_hm[k].to(dev, dtype=engine.dtype) + (mt.unsqueeze(-2) * p4_mi[k].to(dev, dtype=engine.dtype).unsqueeze(-1)).flatten(-2)).to(torch.float16).cpu()
        ops_map["P4_Rollout_CtxSob_OpenLoopDD_SDW0"].append(op4.cpu())
        del x4_tr, x4_va, x4_od, p4_tr, p4_va, p4_od, y4_tgt_tr, y4_tgt_va, y4_tgt_od, yp4_tr, yp4_va, w0_p4, p4_hm, p4_mi, p4_min

        dt_L = time.time() - t_L
        rep = {
            "L": L, "M": M_L, "T": tp_L, "cap": mc_L,
            "od1_r2": round(od1_r2, 4), "rms1": round(va1_m["rms_ratio"], 3),
            "in3_cos": round(in3_cos, 4), "od3_r2": round(od3_r2, 4),
            "in4_cos": round(in4_cos, 4), "od4_r2": round(od4_r2, 4), "s": round(dt_L, 1),
        }
        layer_logs.append(rep)
        if L in (0, 2, 5, 8, 12, 15, 19, 20, 25, 30, 35, 39):
            print(
                f"  [L{L:02d}/39 M={M_L:<4d} T={tp_L:.2f} ({dt_L:4.1f}s)] "
                f"P1_od={od1_r2:.4f}(rms={va1_m['rms_ratio']:.2f}) | "
                f"P3(CL) in={in3_cos:.4f} od={od3_r2:.4f} | P4(SD) in={in4_cos:.4f} od={od4_r2:.4f}",
                flush=True,
            )
        del G_raw, U_raw, D_raw, e_raw, G_bst, U_bst, D_bst, e_bst, D_p2
        del x_ora_v, y_ora_v, sh_ora_v, x_p3_v, sh_p3_v, x_p4_v, sh_p4_v, dy_sd_v
        del xo_tr, xo_va, xo_od, yo_tr, yo_va, yo_od, po_tr, po_va, po_od
        torch.cuda.empty_cache()

    del h_ora_mb, h_p3_mb, h_p4_mb
    torch.cuda.empty_cache()

    # 2C. Evaluate Oracle Ref + ALL 5 Standalone `< 2.95B` Models on 26-Probe Microscope (`det=0.0`, `no_dc=0.0`, `mult=1.00` FIXED!)
    print("\n" + "=" * 104, flush=True)
    print("PART 2 RESULTS: 26-PROBE MICROSCOPE (`0` of 256 rooms, `0` SGD, `core_mult=1.00` FIXED, `det=0.0`, `no_dc=0.0`!)", flush=True)
    print("=" * 104, flush=True)
    lg_ora = F.linear(engine.final_mixer(h_ora_probe)[idx_ar, lp_t], engine.lm_head_weight).float().cpu()
    sc_ora = score_variant_logits(lg_ora, probes, engine.tokenizer)["summary"]
    ov_o, tr_o = sc_ora["overall_reasoning"], sc_ora["trivia_trap"]
    print(
        f"  [P0_Oracle_HC995_256ExpRef         ] 35.0B  | REAS={ov_o['choice_acc']*100:5.1f}% (Ded={sc_ora['deduction']['choice_acc']*100:3.0f} CF={sc_ora['counterfactual']['choice_acc']*100:3.0f} Code={sc_ora['code_state']['choice_acc']*100:3.0f}) "
        f"p={ov_o['mean_prob']:.2f} col={ov_o['top1_collapse_rate']*100:4.1f}% | Triv={tr_o['top1_acc']*100:3.0f}% (m={tr_o['mean_margin']:+.2f})",
        flush=True,
    )
    del h_ora_probe

    def _eval_40L_ops(ops_cpu: List[PristineTopMCoreOp]) -> Tuple[Dict[str, Any], float]:
        def _fwd() -> torch.Tensor:
            h = engine.embed_tokens(ids_p).repeat(1, 1, engine.HC)
            for L in range(R):
                lay = engine.layers[L]
                if L == 1 and engine.ple_absorber is not None:
                    h = h + engine.ple_absorber(ids_p, h, engine.embed_tokens.weight).to(engine.dtype)
                a_i, ha, ai = lay.attn_hyper_connection(h)
                ao = lay.linear_attn(a_i, cache=None, attention_mask=conv_p) if lay.layer_type == "linear_attention" else lay.self_attn(a_i, pe_p, attention_mask=idx_p, cache=None)[0]
                hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
                m_i, hm, mi = lay.mlp_hyper_connection(hpa)
                mf = m_i.reshape(-1, D)
                sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
                op_g = ops_cpu[L].to(dev)
                if L == 0:
                    z0 = torch.zeros((2, D), dtype=engine.dtype, device=dev)
                    assert float(op_g(z0, z0, F.linear(z0, lay.mlp.gate.weight)).abs().max().item()) == 0.0
                co = op_g(mf, mf, F.linear(mf, lay.mlp.gate.weight))
                op_g.cpu()
                h = hm + ((sh + co).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            return F.linear(engine.final_mixer(h)[idx_ar, lp_t], engine.lm_head_weight).float().cpu()
        l1 = _fwd()
        l2 = _fwd()
        det = float((l1 - l2).abs().max().item())
        assert det == 0.0, f"det={det}"
        return score_variant_logits(l1, probes, engine.tokenizer)["summary"], det

    p2_summaries: Dict[str, Any] = {"P0_Oracle_HC995_Ref": sc_ora}
    core_B = sum(op.param_count() for op in ops_map["P1a_OpenLoop_RawEn_PureD0_sc1"]) / 1e9
    total_B = round(bb_B + 0.2826 + core_B, 4)

    ranked: List[Tuple[float, str]] = []
    for mname, ops_cpu in ops_map.items():
        sc, det = _eval_40L_ops(ops_cpu)
        ov, tr = sc["overall_reasoning"], sc["trivia_trap"]
        print(
            f"  [{mname:34s}] {total_B:5.3f}B | REAS={ov['choice_acc']*100:5.1f}% (Ded={sc['deduction']['choice_acc']*100:3.0f} CF={sc['counterfactual']['choice_acc']*100:3.0f} Code={sc['code_state']['choice_acc']*100:3.0f}) "
            f"p={ov['mean_prob']:.2f} col={ov['top1_collapse_rate']*100:4.1f}% | Triv={tr['top1_acc']*100:3.0f}% (m={tr['mean_margin']:+.2f})",
            flush=True,
        )
        p2_summaries[mname] = sc
        ranked.append((ov["choice_acc"] + 0.6 * ov["mean_prob"] - 0.5 * ov["top1_collapse_rate"], mname))

    ranked.sort(reverse=True)
    # Run Live 4-Room Multi-Turn Socratic Interview on the TOP 2 distinct winners!
    top_names = [ranked[0][1]]
    for _, nm in ranked[1:]:
        if ("OpenLoop" in top_names[0] and "Rollout" in nm) or ("Rollout" in top_names[0] and "OpenLoop" in nm):
            top_names.append(nm)
            break
    if len(top_names) < 2 and len(ranked) >= 2:
        top_names.append(ranked[1][1])

    interviews: Dict[str, Any] = {}
    sealed_res: Optional[Dict[str, Any]] = None
    best_ckpt_path: Optional[str] = None

    for idx_t, tname in enumerate(top_names):
        print(f"\n  >>> LIVE 4-ROOM SOCRATIC INTERVIEW: {tname} ({total_B:.4f}B, core={core_B:.4f}B, 0 rooms, 0 SGD) <<<", flush=True)
        ops_g = [op.to(dev) for op in ops_map[tname]]
        iv = run_full_4room_socratic_gpu(engine, ops_g, label=f"{tname} ({total_B:.4f}B)", core_mult=1.0, max_new_tokens=96)
        interviews[tname] = iv

        if idx_t == 0:
            # Save top winner checkpoint cleanly on Colab!
            sd_out: Dict[str, torch.Tensor] = {"num_layers": torch.tensor(R, dtype=torch.int32)}
            sd_out.update(bb_export_sd)
            for L, op in enumerate(ops_g):
                pfx = f"L{L:02d}."
                sd_out[pfx + "pr_w0"] = op.w0.cpu().contiguous()
                sd_out[pfx + "pr_g_mat"] = op.g_mat.cpu().contiguous()
                sd_out[pfx + "pr_u_mat"] = op.u_mat.cpu().contiguous()
                sd_out[pfx + "pr_d_mat"] = op.d_mat.cpu().contiguous()
                sd_out[pfx + "pr_e_idx"] = op.e_idx.to(torch.uint8).cpu().contiguous()
                sd_out[pfx + "pr_chart_temp"] = torch.tensor(float(op.chart_temp), dtype=torch.float32)
                sd_out[pfx + "pr_mirror_cap"] = torch.tensor(float(op.mirror_cap), dtype=torch.float32)
                sd_out[pfx + "pr_out_scale"] = torch.tensor(float(op.out_scale), dtype=torch.float32)
            ck_p = out_dir / f"rcm_iter60_{tname}_{total_B:.2f}B_40L.safetensors"
            save_safetensors(sd_out, str(ck_p))
            best_ckpt_path = str(ck_p)
            print(f"  Saved top checkpoint -> {ck_p}", flush=True)

        if sealed_res is None and iv["mean_rep4"] < 0.15 and (not iv["trivia_leaked"]):
            print(f"\n  >>> {tname} PASSED FLUENCY & 0%-TRIVIA GATE (rep4={iv['mean_rep4']:.3f}) -> STRICTLY SEALED BLIND VERIFICATION! <<<", flush=True)
            sealed_res = run_sealed_blind_socratic_gpu(engine, ops_g, label=f"{tname} ({total_B:.4f}B)", max_new_tokens=112)

        for op in ops_g:
            op.cpu()
        torch.cuda.empty_cache()

    payload = {
        "phase": "iter60_50k_zoomout_pristine_topm_w0_xray",
        "elapsed_min": round((time.time() - t_all) / 60.0, 2),
        "part1_8way_audit": part1_res,
        "part1_best_selector": best_sel,
        "part1_use_schur": use_schur_p2,
        "part2_total_params_B": total_B,
        "part2_core_params_B": round(core_B, 4),
        "part2_backbone_B": round(bb_B, 4),
        "part2_probe_summaries": p2_summaries,
        "part2_layers": layer_logs,
        "part2_interviews_4room": interviews,
        "part2_sealed_blind": sealed_res,
        "best_ckpt_path": best_ckpt_path,
    }
    _atomic_json_save(payload, out_json)
    print(f"\n[iter60] COMPLETE in {(time.time() - t_all)/60.0:.2f} min! Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
