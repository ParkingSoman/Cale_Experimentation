#!/usr/bin/env python3
"""Iteration 40 (MANDATORY DIVISIBLE-BY-5 50,000-FOOT 10,000x ZOOM-OUT!):
M7 (`zo_iter39`) Surgical Autopsy & RMS-Starvation Check + M7 Width/Bottleneck/RouterLinear Scaling Law + 1.79B Backbone SVD Compression Audit (`0` SGD!).

Iteration 39 (`zo_iter39_rawtop8_m7_full40_reanchor10`, `2.9454B`) just achieved our FIRST EVER pass of the
fluency & 0%-trivia gate (`mean_rep4 = 0.073`, `Ded = 83%`, explained `items[:-1]`, perfect honest trivia refusal
on BOTH main & sealed blind suites) — YET still had `col = 46%` (`#` prefix), `p = 0.08`, and missed multi-turn twists.

In ~7.5 minutes on A100 (strictly Public Clean River `skip_sink=4`, ZERO puzzle cousins!), Iteration 40 zooms out to 50,000 ft:
  PART 1 (~3.5 min) — Surgical Autopsy & RMS-Starvation Check on `zo_iter39` against TRUE `Raw 35B Top-8`:
    - `Z0_Iter39_Full40`: Baseline `zo_iter39` (`2.945B`, `max_out_scale=1.12`)
    - `Z0b_Iter39_RMS_Restore`: Strictly `va_fn_rms`-derived scale (`(1/rms)^0.65` uncapped, ZERO probe peeking!)
      testing whether `-28%` norm starvation on `L05..L36` caused the `#` collapse (`col=46%`) & `p=0.08`!
    - `Z1_L00_09`, `Z2_L10_19`, `Z3_L20_29`, `Z4_L30_39`, `Z5_Back20`, `Z6_Front20` against TRUE `Raw 35B Top-8`!
  PART 2 (~3 min) — `M7` Capacity, Bottleneck, & `RouterLinear + SwiGLU` Scaling Law on `L15` & `L28` (vs TRUE `Raw 35B Top-8`!):
    - `S0_M7_M2048` (`17.3M`), `S1_M7_M4608` (`33.7M`), `S2_M7_M9216` (`63.2M` — does `M7` scale steeply with width?!)
    - `S3_M7_Bneck1024_M8192` (`32.0M` — `2x` more neurons in `r=1024` subspace!)
    - `S4_M7_RouterLinear2048_Plus_SwiGLU3200` (`33.6M` — exact shared router-modulated linear Jacobian + SwiGLU!)
  PART 3 (~30s) — Exact `1.79B` Backbone Spectral Compression Audit (`GatedDeltaNet` & `Self-Attention` under real `Sigma_in`):
    - Measures exact `r50, r90, r95, r99, eff_rank` of every backbone linear projection on `L04, L15, L20, L28`
      to see how much REAL parameter budget (`0.5B–0.8B`!) can be losslessly reclaimed from the `1.79B` backbone!
"""
from __future__ import annotations

import argparse
import json
import math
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
from pure_weight_space_and_zero_text_xray import fit_uniswiglu_fast_tc, pcg_fast_cached_tensorcore, solve_D_fast_cholesky_or_cv  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from smooth_core_frontier_xray import eval_field_metrics, solve_ridge_eigen_cv, spectrum_summary_from_evals  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from weight_anchored_uniswiglu_and_block_router_xray import (  # noqa: E402
    _eval_uniswiglu_chunks,
    build_river_geometry,
    draw_weight_anchored_river_batch,
)


# ---------------------------------------------------------------------------
# 1. Exact Zero-SGD Shared Router-Linear Solver: `W_0 x + D_l ((R_l p) * (U_l x))`
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_router_linear(
    x: torch.Tensor, pr: torch.Tensor,
    U_l: torch.Tensor, R_l: torch.Tensor, D_l: torch.Tensor, w0: torch.Tensor,
    chunk_n: int = 8192,
) -> torch.Tensor:
    """Evaluate `W_0 x + D_l ((R_l p) * (U_l x))` — exact `no_dc == 0.0`, `33%` fewer params/unit than SwiGLU!"""
    N, Dout = int(x.shape[0]), int(D_l.shape[0])
    dt = torch.float16 if x.device.type == "cuda" else torch.float32
    Ub, Rb, Db = U_l.to(dt), R_l.to(dt), D_l.to(dt)
    out = torch.empty((N, Dout), dtype=torch.float32, device=x.device)
    for i0 in range(0, N, chunk_n):
        i1 = min(i0 + chunk_n, N)
        xb, pb = x[i0:i1].to(dt), pr[i0:i1].to(dt)
        hb = F.linear(pb, Rb).float() * F.linear(xb, Ub).float()
        out[i0:i1] = F.linear(x[i0:i1].float(), w0.float()) + F.linear(hb.to(dt), Db).float()
    return out


@torch.no_grad()
def fit_router_linear_fast_tc(
    x_tr: torch.Tensor, pr_tr: torch.Tensor, y_tr: torch.Tensor,
    x_va: torch.Tensor, pr_va: torch.Tensor, y_va: torch.Tensor,
    M_lin: int = 2048,
    n_sweeps: int = 4,
    n_cg: int = 6,
    lam_rel: float = 1.5e-2,
    extra_batch_fn: Optional[Any] = None,
    chunk_n: int = 8192,
) -> Dict[str, Any]:
    """Exact `0`-SGD alternating PCG + Cholesky solver for `W_0 x + D_l ((R_l p) * (U_l x))` (no `G` matrix!)."""
    dev = x_tr.device
    N_tr, D = int(x_tr.shape[0]), int(x_tr.shape[1])
    Rp = int(pr_tr.shape[1])
    use_tc = (dev.type == "cuda")
    tc_dt = torch.float16 if use_tc else torch.float32

    def _cov_inv(Z: torch.Tensor, eps_r: float = 2e-2) -> torch.Tensor:
        C = (Z.double().T @ Z.double()) / float(max(int(Z.shape[0]), 1))
        C = 0.5 * (C + C.T)
        ev, vc = torch.linalg.eigh(C)
        reg = eps_r * max(float(ev.clamp_min(0.0).mean().item()), 1e-12)
        return ((vc * (1.0 / (ev.clamp_min(0.0) + reg)).unsqueeze(0)) @ vc.T).float()

    cov_x_inv = _cov_inv(x_tr)
    cov_p_inv = _cov_inv(pr_tr)

    w0, _ = solve_ridge_eigen_cv(x_tr, y_tr, x_va, y_va)
    # Deterministic orthogonal/random normalized init in input & router spaces
    gen = torch.Generator(device="cpu").manual_seed(4040)
    U_l = F.normalize(torch.randn((M_lin, D), generator=gen), dim=-1).to(dev)
    R_l = F.normalize(torch.randn((M_lin, Rp), generator=gen), dim=-1).to(dev)

    def _solve_D(xs, prs, res_s, res_va, U_c, R_c, fixed_rel=None):
        Ub, Rb = U_c.to(tc_dt), R_c.to(tc_dt)
        H_tr_sq = torch.zeros((M_lin,), dtype=torch.float32, device=dev)
        for i0 in range(0, int(xs.shape[0]), chunk_n):
            i1 = min(i0 + chunk_n, int(xs.shape[0]))
            hb = F.linear(prs[i0:i1].to(tc_dt), Rb).float() * F.linear(xs[i0:i1].to(tc_dt), Ub).float()
            H_tr_sq.add_(hb.pow(2).sum(dim=0))
        col_inv = 1.0 / (H_tr_sq / float(max(int(xs.shape[0]), 1))).sqrt().clamp_min(1e-5)
        Gram = torch.zeros((M_lin, M_lin), dtype=torch.float32, device=dev)
        HtY = torch.zeros((M_lin, D), dtype=torch.float32, device=dev)
        for i0 in range(0, int(xs.shape[0]), chunk_n):
            i1 = min(i0 + chunk_n, int(xs.shape[0]))
            hb = (F.linear(prs[i0:i1].to(tc_dt), Rb).float() * F.linear(xs[i0:i1].to(tc_dt), Ub).float()) * col_inv.unsqueeze(0)
            Gram.addmm_(hb.T, hb)
            HtY.addmm_(hb.T, res_s[i0:i1])
        Gram = 0.5 * (Gram + Gram.T)
        md = max(float(torch.diagonal(Gram).mean().item()), 1e-8)
        Hv = torch.empty((int(x_va.shape[0]), M_lin), dtype=torch.float32, device=dev)
        for i0 in range(0, int(x_va.shape[0]), chunk_n):
            i1 = min(i0 + chunk_n, int(x_va.shape[0]))
            Hv[i0:i1] = (F.linear(pr_va[i0:i1].to(tc_dt), Rb).float() * F.linear(x_va[i0:i1].to(tc_dt), Ub).float()) * col_inv.unsqueeze(0)
        rels = (1e-4, 5e-4, 2e-3, 1e-2, 5e-2, 2e-1, 1.0) if fixed_rel is None else (
            max(1e-4, fixed_rel * 0.1), max(1e-4, fixed_rel * 0.35), fixed_rel, min(5.0, fixed_rel * 3.0)
        )
        best_mse, best_r, best_D = float("inf"), 1e-2, None
        for rel in rels:
            Gr = Gram.clone()
            Gr.diagonal().add_(rel * md)
            try:
                Lc = torch.linalg.cholesky(Gr)
                Dt = torch.cholesky_solve(HtY, Lc).T.float()
            except RuntimeError:
                del Gr
                continue
            del Gr, Lc
            mse = float((res_va - F.linear(Hv, Dt)).pow(2).sum().item())
            if mse < best_mse:
                best_mse, best_r, best_D = mse, rel, (Dt * col_inv.unsqueeze(0)).contiguous()
        del Gram, HtY, Hv
        assert best_D is not None
        return best_D, best_r

    def _pcg_lin(mode: str, X_in: torch.Tensor, xs: torch.Tensor, prs: torch.Tensor, res_s: torch.Tensor, U_c: torch.Tensor, R_c: torch.Tensor, D_c: torch.Tensor, cov_inv: torch.Tensor):
        N, Din = int(X_in.shape[0]), int(X_in.shape[1])
        inv_N = 1.0 / float(max(N, 1))
        d_sq = D_c.pow(2).sum(dim=0).clamp_min(1e-10)
        x_sc = float(X_in.abs().max().clamp_min(1e-6).item()) / 16.0 if use_tc else 1.0
        X_tc = (X_in / x_sc).to(tc_dt)
        d_sc = float(D_c.abs().max().clamp_min(1e-6).item()) / 16.0 if use_tc else 1.0
        D_tc = (D_c / d_sc).to(tc_dt)
        Ub, Rb = U_c.to(tc_dt), R_c.to(tc_dt)
        z_cache = torch.empty((N, M_lin), dtype=tc_dt, device=dev)
        z_sc = torch.empty((N,), dtype=torch.float32, device=dev)
        z_sq = torch.zeros((M_lin,), dtype=torch.float32, device=dev)
        b = torch.zeros((M_lin, Din), dtype=torch.float32, device=dev)
        for i0 in range(0, N, chunk_n):
            i1 = min(i0 + chunk_n, N)
            zb = F.linear(xs[i0:i1].to(tc_dt), Ub).float() if mode == "R" else F.linear(prs[i0:i1].to(tc_dt), Rb).float()
            z_sq.add_(zb.pow(2).sum(dim=0))
            rs = zb.abs().amax(dim=-1).clamp_min(1e-6) / 16.0 if use_tc else torch.ones((i1 - i0,), device=dev)
            z_sc[i0:i1] = rs
            z_cache[i0:i1] = (zb / rs.unsqueeze(1)).to(tc_dt)
            eb = res_s[i0:i1]
            e_sc = float(eb.abs().max().clamp_min(1e-6).item()) / 16.0 if use_tc else 1.0
            ed = ((eb / e_sc).to(tc_dt) @ D_tc).float() * (e_sc * d_sc)
            rd = ed * zb
            rd_sc = float(rd.abs().max().clamp_min(1e-6).item()) / 16.0 if use_tc else 1.0
            b.add_(((rd / rd_sc).to(tc_dt).T @ X_tc[i0:i1]).float() * (rd_sc * x_sc))
        z_sq.mul_(inv_N)
        b.mul_(inv_N)
        reg_m = (float(lam_rel) * d_sq * z_sq).clamp_min(1e-8)
        pre_m = 1.0 / (d_sq * z_sq + reg_m).clamp_min(1e-8)

        def _mv(V: torch.Tensor) -> torch.Tensor:
            out = V * reg_m.unsqueeze(1)
            v_sc = float(V.abs().max().clamp_min(1e-12).item()) / 16.0 if use_tc else 1.0
            V_tc = (V / v_sc).to(tc_dt)
            sc_in = v_sc * x_sc
            for i0 in range(0, N, chunk_n):
                i1 = min(i0 + chunk_n, N)
                zc, rs = z_cache[i0:i1], z_sc[i0:i1].unsqueeze(1)
                hz = (F.linear(X_tc[i0:i1], V_tc).float() * zc.float()) * rs
                h_sc = float(hz.abs().max().clamp_min(1e-12).item()) / 16.0 if use_tc else 1.0
                hd = F.linear((hz / h_sc).to(tc_dt), D_tc)
                hd_sc = float(hd.abs().max().clamp_min(1e-12).item()) / 16.0 if use_tc else 1.0
                dh = ((hd / hd_sc) @ D_tc).float() * (hd_sc * h_sc * d_sc * d_sc) * (zc.float() * rs)
                dh_sc = float(dh.abs().max().clamp_min(1e-12).item()) / 16.0 if use_tc else 1.0
                out.add_(((dh / dh_sc).to(tc_dt).T @ X_tc[i0:i1]).float() * (dh_sc * sc_in * x_sc * inv_N))
            return out

        A = R_c.clone() if mode == "R" else U_c.clone()
        r = b - _mv(A)
        z = (r * pre_m.unsqueeze(1)) @ cov_inv
        p = z.clone()
        rz = float((r * z).sum().item())
        if rz <= 1e-16:
            del z_cache, z_sc
            return A
        for _ in range(n_cg):
            Ap = _mv(p)
            pAp = float((p * Ap).sum().item())
            if pAp <= 1e-16:
                break
            alpha = rz / pAp
            A.add_(p, alpha=alpha)
            r.add_(Ap, alpha=-alpha)
            z = (r * pre_m.unsqueeze(1)) @ cov_inv
            rz_n = float((r * z).sum().item())
            if rz_n <= 1e-12 * max(rz, 1e-12):
                break
            p.mul_(rz_n / max(rz, 1e-16)).add_(z)
            rz = rz_n
        del z_cache, z_sc
        return A

    D_l, best_rel = _solve_D(x_tr, pr_tr, y_tr - F.linear(x_tr, w0), y_va - F.linear(x_va, w0), U_l, R_l, fixed_rel=None)
    best_va = eval_field_metrics(y_va, eval_router_linear(x_va, pr_va, U_l, R_l, D_l, w0))["r2"]
    best_state = (w0.clone(), U_l.clone(), R_l.clone(), D_l.clone())

    for sw in range(n_sweeps):
        if extra_batch_fn is not None:
            xe, pre, ye = extra_batch_fn(sw + 1)
            xs, prs, ys = torch.cat([x_tr, xe], dim=0), torch.cat([pr_tr, pre], dim=0), torch.cat([y_tr, ye], dim=0)
            del xe, pre, ye
        else:
            xs, prs, ys = x_tr, pr_tr, y_tr
        res_s = ys - F.linear(xs, w0)
        R_n = _pcg_lin("R", prs, xs, prs, res_s, U_l, R_l, D_l, cov_p_inv)
        U_n = _pcg_lin("U", xs, xs, prs, res_s, U_l, R_n, D_l, cov_x_inv)
        R_n = R_n / R_n.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        U_n = U_n / U_n.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        D_n, best_rel = _solve_D(xs, prs, res_s, y_va - F.linear(x_va, w0), U_n, R_n, fixed_rel=best_rel)
        nl_s = eval_router_linear(xs, prs, U_n, R_n, D_n, torch.zeros_like(w0))
        nl_v = eval_router_linear(x_va, pr_va, U_n, R_n, D_n, torch.zeros_like(w0))
        w0_n, _ = solve_ridge_eigen_cv(xs, ys - nl_s, x_va, y_va - nl_v)
        va_r2 = eval_field_metrics(y_va, F.linear(x_va, w0_n) + nl_v)["r2"]
        del nl_s, nl_v, res_s
        if extra_batch_fn is not None:
            del xs, prs, ys
        if va_r2 > best_va + 1e-5:
            best_va = va_r2
            w0, U_l, R_l, D_l = w0_n, U_n, R_n, D_n
            best_state = (w0.clone(), U_l.clone(), R_l.clone(), D_l.clone())
        else:
            lam_rel = min(lam_rel * 2.5, 1.0)

    w0, U_l, R_l, D_l = best_state
    return {"w0": w0, "U_l": U_l, "R_l": R_l, "D_l": D_l, "best_va": best_va}


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(40)
    N, D, M, Rp = 1800, 24, 16, 12
    x = torch.randn(N, D) * 0.5
    pr = F.softmax(torch.randn(N, Rp) * 2.0, dim=-1) * 3.0
    w0_t = torch.randn(D, D) * 0.15
    Ut, Rt, Dt = torch.randn(M, D) * 0.3, torch.randn(M, Rp) * 0.3, torch.randn(D, M) * 0.3
    y = eval_router_linear(x, pr, Ut, Rt, Dt, w0_t)
    assert float(eval_router_linear(torch.zeros(2, D), pr[:2], Ut, Rt, Dt, w0_t).abs().max().item()) == 0.0
    fit = fit_router_linear_fast_tc(x[:1400], pr[:1400], y[:1400], x[1400:], pr[1400:], y[1400:], M_lin=M, n_sweeps=12, n_cg=6)
    yp = eval_router_linear(x[1400:], pr[1400:], fit["U_l"], fit["R_l"], fit["D_l"], fit["w0"])
    r2 = eval_field_metrics(y[1400:], yp)["r2"]
    assert r2 > 0.98, f"RouterLinear recovery too low: {r2}"
    print(f"[iter40 SMOKE PASS — 0 SGD] RouterLinear exact recovery R2={r2:.5f} | no_dc=0.0!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="/content/out/smooth_core")
    ap.add_argument("--iter39_ckpt", type=str, default="/content/out/smooth_core/rcm_zo_iter39_rawtop8_m7_full40_reanchor10_40L.safetensors")
    ap.add_argument("--iter39_json", type=str, default="/content/out/smooth_core/zo_foundry_zo_iter39_rawtop8_m7_full40_reanchor10.json")
    ap.add_argument("--max_new_tokens", type=int, default=56)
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

    ops_39, meta_39 = load_rcm_core_file(Path(args.iter39_ckpt), dtype=engine.dtype)
    ops_39 = [op.to(dev) for op in ops_39]
    sh_d39 = [t.to(dev, dtype=engine.dtype) if t is not None else None for t in meta_39.get("sh_down_deltas", [None] * R)]
    o_d39 = [t.to(dev, dtype=engine.dtype) if t is not None else None for t in meta_39.get("o_proj_deltas", [None] * R)]

    # Compute strictly va_fn_rms-derived uncapped scale multiplier (ZERO probe peeking!) from Iter 39's JSON!
    rms_boost = [1.0] * R
    if Path(args.iter39_json).exists():
        j39 = json.loads(Path(args.iter39_json).read_text(encoding="utf-8"))
        for row in j39.get("layers", []):
            L_i = int(row["L"])
            r_va = float(row.get("fn_va_rms", 1.0))
            sc_old = float(row.get("out_scale", 1.0))
            if r_va > 0.35:
                sc_new = min(1.50, max(1.0, (1.0 / r_va) ** 0.70))
                rms_boost[L_i] = sc_new / max(sc_old, 1e-6)
        print(f"[iter40] Strictly va_v-calibrated RMS-restore boost (mean={sum(rms_boost)/R:.3f}, max={max(rms_boost):.3f})", flush=True)

    # -------------------------------------------------------------------------
    # PART 1: 8-WAY SURGICAL AUTOPSY & RMS-RESTORE TEST OF `zo_iter39` vs TRUE `Raw 35B Top-8`!
    # -------------------------------------------------------------------------
    def _p(fn):
        return [fn(L) for L in range(R)]

    plans: Dict[str, List[str]] = {
        "Z0_Iter39_Full40":          _p(lambda L: "i39"),
        "Z0b_Iter39_RMS_Restore":    _p(lambda L: "i39_rms"),
        "Z1_Iter39_L00_09_Only":     _p(lambda L: "i39" if L < 10 else "top8"),
        "Z2_Iter39_L10_19_Only":     _p(lambda L: "i39" if 10 <= L < 20 else "top8"),
        "Z3_Iter39_L20_29_Only":     _p(lambda L: "i39" if 20 <= L < 30 else "top8"),
        "Z4_Iter39_L30_39_Only":     _p(lambda L: "i39" if L >= 30 else "top8"),
        "Z5_Iter39_Back20_L20_39":   _p(lambda L: "i39" if L >= 20 else "top8"),
        "Z6_Iter39_Front20_L00_19":  _p(lambda L: "i39" if L < 20 else "top8"),
    }

    def _run_step(L: int, mk: str, h_in: torch.Tensor, ids_b: torch.Tensor, pe_b: Any, idx_b: Any, conv_b: Any, cache: Optional[Any], chunks_L: Optional[List[Dict[str, torch.Tensor]]]) -> torch.Tensor:
        layer = engine.layers[L]
        se = layer.mlp.shared_expert
        rw = layer.mlp.gate.weight
        o_mod = layer.linear_attn.out_proj if layer.layer_type == "linear_attention" else layer.self_attn.o_proj
        is_c = mk in ("i39", "i39_rms")
        use_o = is_c and (o_d39[L] is not None)
        if use_o:
            o_mod.weight.data.add_(o_d39[L])
        try:
            if L == 1 and engine.ple_absorber is not None:
                h_in = h_in + engine.ple_absorber(ids_b, h_in, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(h_in)
            ao = layer.linear_attn(a_in, cache=cache, attention_mask=conv_b) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_b, attention_mask=idx_b, cache=cache)[0]
        finally:
            if use_o:
                o_mod.weight.data.sub_(o_d39[L])
        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        m_in, hm, mi = layer.mlp_hyper_connection(hpa)
        bsz, tlen, _ = m_in.shape
        mf = m_in.reshape(-1, D)
        g_sh = F.sigmoid(layer.mlp.shared_expert_gate(mf))
        h_sh = g_sh * (F.silu(se.gate_proj(mf)) * se.up_proj(mf))
        sh_o = se.down_proj(h_sh).float()
        if is_c:
            if sh_d39[L] is not None:
                sh_o = sh_o + F.linear(h_sh, sh_d39[L]).float()
            y_m = ops_39[L](mf, mf, F.linear(mf, rw)).float()
            if mk == "i39_rms":
                y_m = y_m * rms_boost[L]
        else:
            assert chunks_L is not None
            y_m = eval_chunks_mode(chunks_L, mf, rw, "top8", 1.0, None, 1.0)
        mo = (y_m + sh_o).to(engine.dtype).view(bsz, tlen, D)
        return hm + (mo.unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)

    print("\n=== PART 1A: 8-WAY `zo_iter39` SURGICAL AUTOPSY & RMS-RESTORE (26 PROBES vs RAW 35B TOP-8) ===", flush=True)
    probes = build_microscope_probes()
    p_toks = [engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    last_pos = []
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        last_pos.append(len(s) - 1)
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    h_init = engine.embed_tokens(ids_p).repeat(1, 1, engine.HC)
    h_vars = {k: h_init.clone() for k in plans}
    for L in range(R):
        chunks_L = _dequant_chunks(engine.moe_nf4[L], dev)
        for vn, pl in plans.items():
            h_vars[vn] = _run_step(L, pl[L], h_vars[vn], ids_p, pe_p, idx_p, conv_p, None, chunks_L)
        del chunks_L

    probe_scores: Dict[str, Any] = {}
    idx_ar, lp_t = torch.arange(Bp, device=dev), torch.tensor(last_pos, dtype=torch.long, device=dev)
    for vn, hf in h_vars.items():
        lg = F.linear(engine.final_mixer(hf)[idx_ar, lp_t], engine.lm_head_weight).float().cpu()
        s = score_variant_logits(lg, probes, engine.tokenizer)["summary"]
        probe_scores[vn] = s
        print(
            f"  [{vn:26s}] Ded={s['deduction']['choice_acc']*100:3.0f}% CF={s['counterfactual']['choice_acc']*100:3.0f}% "
            f"Code={s['code_state']['choice_acc']*100:3.0f}% | REAS={s['overall_reasoning']['choice_acc']*100:3.0f}% "
            f"(p={s['overall_reasoning']['mean_prob']:.2f}) | Triv={s['trivia_trap']['top1_acc']*100:3.0f}% "
            f"(p={s['trivia_trap']['mean_prob']:.2f}, m={s['trivia_trap']['mean_margin']:+.2f}) | col={s['overall_reasoning']['top1_collapse_rate']*100:2.0f}%",
            flush=True,
        )
    del h_vars, h_init
    torch.cuda.empty_cache()

    print(f"\n=== PART 1B: 8-WAY LIVE 5-PROMPT SOCRATIC GENERATION (max_new={args.max_new_tokens}) ===", flush=True)
    eos_set = {int(engine.text_cfg.eos_token_id)}
    for ts in ("<|im_end|>", "<|endoftext|>"):
        tid = engine.tokenizer.convert_tokens_to_ids(ts)
        if isinstance(tid, int) and tid >= 0:
            eos_set.add(tid)
    prompt_ids_list = [
        (pn, engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": pt}]), add_special_tokens=False))
        for pn, pt in SOCRATIC_5_PROMPTS
    ]
    streams: List[Dict[str, Any]] = []
    for vn in plans:
        for pn, pids in prompt_ids_list:
            streams.append({"vname": vn, "pname": pn, "plan": plans[vn], "hist": list(pids), "gen": [], "done": False, "cache": DynamicCache(config=engine.text_cfg), "h": None})
    t_gen = time.time()
    for step in range(int(args.max_new_tokens)):
        active = [st for st in streams if not st["done"]]
        if not active:
            break
        for st in active:
            cur_ids = torch.tensor([st["hist"]] if step == 0 else [[st["hist"][-1]]], dtype=torch.long, device=dev)
            cur_am = torch.ones((1, len(st["hist"])), dtype=torch.long, device=dev)
            pe_s, idx_s, conv_s = engine._make_pos_and_masks(cur_ids, cur_am, cache=st["cache"])
            st["cur_ids"], st["pe"], st["idx"], st["conv"] = cur_ids, pe_s, idx_s, conv_s
            st["h"] = engine.embed_tokens(cur_ids).repeat(1, 1, engine.HC)
        for L in range(R):
            need_q = any(st["plan"][L] == "top8" for st in active)
            chunks_L = _dequant_chunks(engine.moe_nf4[L], dev) if need_q else None
            for st in active:
                st["h"] = _run_step(L, st["plan"][L], st["h"], st["cur_ids"], st["pe"], st["idx"], st["conv"], st["cache"], chunks_L)
            if chunks_L is not None:
                del chunks_L
        for st in active:
            nxt = int(torch.argmax(F.linear(engine.final_mixer(st["h"])[0, -1], engine.lm_head_weight).float()).item())
            st["h"] = None
            if nxt in eos_set:
                st["done"] = True
            else:
                st["gen"].append(nxt)
                st["hist"].append(nxt)
    socratic_out: Dict[str, Dict[str, Any]] = {vn: {} for vn in plans}
    for st in streams:
        txt = engine.tokenizer.decode(st["gen"], skip_special_tokens=True).strip()
        socratic_out[st["vname"]][st["pname"]] = {"text": txt, "rep4": _rep4(txt)}
        st["cache"] = None
    del streams, ops_39, sh_d39, o_d39
    torch.cuda.empty_cache()

    print(f"  [Live gen complete in {time.time()-t_gen:.1f}s!]", flush=True)
    for vn in plans:
        reps = [socratic_out[vn][pn]["rep4"] for pn, _ in SOCRATIC_5_PROMPTS]
        print(f"\n--- [{vn}] mean_rep4={sum(reps)/len(reps):.3f} ---", flush=True)
        for pn, _ in SOCRATIC_5_PROMPTS:
            print(f"  {pn:12s} (rep={socratic_out[vn][pn]['rep4']:.2f}): {socratic_out[vn][pn]['text'].replace(chr(10), ' | ')[:205]}", flush=True)

    # -------------------------------------------------------------------------
    # PART 2: M7 WIDTH SCALING (`M=2048/4608/9216`) + BOTTLENECK-M7 + `RouterLinear + SwiGLU` ON L15 & L28!
    # PART 3: `1.79B` BACKBONE SPECTRAL COMPRESSION AUDIT (`GatedDeltaNet` & `Self-Attention`)!
    # -------------------------------------------------------------------------
    river = build_or_load_public_clean_river(engine.tokenizer, cache_path=PUBLIC_RIVER_CACHE)
    ids_all, am_all = river["ids"], river["am"]
    n_tr_d, n_va_d = int(river["n_tr"]), int(river["n_va"])
    B = int(ids_all.shape[0])

    # Part 3: Exact `Sigma_in`-weighted SVD spectrum of backbone attention/DeltaNet projections on L04, L15, L20, L28 (~20s!)
    print("\n=== PART 3: `1.79B` BACKBONE SPECTRAL COMPRESSION AUDIT (`L04, L15, L20, L28`) ===", flush=True)
    bb_layers = [4, 15, 20, 28]
    a_in_L: Dict[int, List[torch.Tensor]] = {L: [] for L in bb_layers}
    z_o_L: Dict[int, List[torch.Tensor]] = {L: [] for L in bb_layers}
    x_tr_L: Dict[int, List[torch.Tensor]] = {L: [] for L in (15, 28)}
    x_va_L: Dict[int, List[torch.Tensor]] = {L: [] for L in (15, 28)}
    x_od_L: Dict[int, List[torch.Tensor]] = {L: [] for L in (15, 28)}
    y_od_L: Dict[int, List[torch.Tensor]] = {L: [] for L in (15, 28)}

    hooks = []
    cap_a: Dict[int, torch.Tensor] = {}
    cap_z: Dict[int, torch.Tensor] = {}
    for L in bb_layers:
        layer = engine.layers[L]
        o_m = layer.linear_attn.out_proj if layer.layer_type == "linear_attention" else layer.self_attn.o_proj
        a_m = layer.linear_attn if layer.layer_type == "linear_attention" else layer.self_attn
        def _mk_ah(_L=L):
            def _fn(_mod, inp):
                cap_a[_L] = inp[0].detach()
            return _fn
        def _mk_zh(_L=L):
            def _fn(_mod, inp):
                cap_z[_L] = inp[0].detach()
            return _fn
        hooks.append(a_m.register_forward_pre_hook(_mk_ah()))
        hooks.append(o_m.register_forward_pre_hook(_mk_zh()))

    try:
        for i0 in range(0, B, 32):
            i1 = min(i0 + 32, B)
            bi, ba = ids_all[i0:i1].to(dev), am_all[i0:i1].to(dev)
            ro = engine.forward_with_editor(bi, attention_mask=ba, record_layers=[15, 28])
            bm = ba.clone()
            bm[:, :4] = 0
            bm_c = bm.bool().cpu()
            bm_g = bm.bool()
            if i0 < 128:
                for L in bb_layers:
                    a_in_L[L].append(cap_a[L][bm_g].float().cpu())
                    z_o_L[L].append(cap_z[L][bm_g].float().cpu())
            for L in (15, 28):
                mv = ro["m_in"][L][bm_c].float()
                if i0 < n_tr_d:
                    x_tr_L[L].append(mv)
                elif i0 < n_tr_d + n_va_d:
                    x_va_L[L].append(mv)
                else:
                    x_od_L[L].append(mv)
                    y_od_L[L].append(ro["moe_out"][L][bm_c].float())
            del ro
    finally:
        for hk in hooks:
            hk.remove()
    cap_a.clear()
    cap_z.clear()

    bb_audit: Dict[str, Any] = {}
    for L in bb_layers:
        layer = engine.layers[L]
        xa = torch.cat(a_in_L[L], dim=0).to(dev)
        zo = torch.cat(z_o_L[L], dim=0).to(dev)
        a_in_L[L].clear()
        z_o_L[L].clear()
        Ca = (xa.double().T @ xa.double()) / float(int(xa.shape[0]))
        Cz = (zo.double().T @ zo.double()) / float(int(zo.shape[0]))
        o_m = layer.linear_attn.out_proj if layer.layer_type == "linear_attention" else layer.self_attn.o_proj
        Wo = o_m.weight.double()
        So = Wo @ (Cz @ Wo.T)
        ev_o = torch.linalg.eigvalsh(0.5 * (So + So.T)).clamp_min(0.0).flip(0)
        sp_o = spectrum_summary_from_evals(ev_o)

        if layer.layer_type == "linear_attention":
            in_proj = getattr(layer.linear_attn, "in_proj_qkv", None) or getattr(layer.linear_attn, "in_proj_qkvz", None)
            Wi = in_proj.weight.double()
            # Project through input covariance: eigvals of Wi @ Ca @ Wi^T == eigvals of (Ca^{1/2} Wi^T Wi Ca^{1/2}) [2048x2048]!
            ev_c, vc_c = torch.linalg.eigh(0.5 * (Ca + Ca.T))
            Ca_h = (vc_c * ev_c.clamp_min(0.0).sqrt().unsqueeze(0)) @ vc_c.T
            Si = Ca_h @ (Wi.T @ Wi) @ Ca_h
            ev_i = torch.linalg.eigvalsh(0.5 * (Si + Si.T)).clamp_min(0.0).flip(0)
            sp_i = spectrum_summary_from_evals(ev_i)
            in_shape = list(Wi.shape)
        else:
            Wq = layer.self_attn.q_proj.weight.double()
            ev_c, vc_c = torch.linalg.eigh(0.5 * (Ca + Ca.T))
            Ca_h = (vc_c * ev_c.clamp_min(0.0).sqrt().unsqueeze(0)) @ vc_c.T
            Si = Ca_h @ (Wq.T @ Wq) @ Ca_h
            ev_i = torch.linalg.eigvalsh(0.5 * (Si + Si.T)).clamp_min(0.0).flip(0)
            sp_i = spectrum_summary_from_evals(ev_i)
            in_shape = list(Wq.shape)
        bb_audit[f"L{L:02d}_{layer.layer_type}"] = {"in_shape": in_shape, "in_spec": sp_i, "o_shape": list(Wo.shape), "o_spec": sp_o}
        print(
            f"  [L{L:02d} {layer.layer_type:16s}] IN{in_shape}: eff_r={sp_i['eff_rank']:6.1f} (r90={sp_i['r90']:4d}, r95={sp_i['r95']:4d}, r99={sp_i['r99']:4d}) | "
            f"OUT{list(Wo.shape)}: eff_r={sp_o['eff_rank']:6.1f} (r90={sp_o['r90']:4d}, r95={sp_o['r95']:4d}, r99={sp_o['r99']:4d})",
            flush=True,
        )
        del xa, zo, Ca, Cz, So, Si
    torch.cuda.empty_cache()

    # Part 2: M7 Scaling Law & RouterLinear+SwiGLU Bake-Off on L15 & L28!
    is_rb = torch.zeros((Bp, Tp), dtype=torch.bool)
    is_rd = torch.zeros((Bp, Tp), dtype=torch.bool)
    for i, (s, pr) in enumerate(zip(p_toks, probes)):
        if pr["axis"] != "trivia_trap":
            if len(s) > 5:
                is_rb[i, 4 : len(s) - 1] = True
            is_rd[i, len(s) - 1] = True
    ro_p = engine.forward_with_editor(ids_p, attention_mask=am_p, record_layers=[15, 28])
    x_rb_L = {L: ro_p["m_in"][L][is_rb].float().to(dev) for L in (15, 28)}
    x_rd_L = {L: ro_p["m_in"][L][is_rd].float().to(dev) for L in (15, 28)}
    y_rb_L = {L: ro_p["moe_out"][L][is_rb].float().to(dev) for L in (15, 28)}
    y_rd_L = {L: ro_p["moe_out"][L][is_rd].float().to(dev) for L in (15, 28)}
    del ro_p
    torch.cuda.empty_cache()

    print("\n=== PART 2: M7 SCALING LAW (`M=2048/4608/9216`) + BOTTLENECK-M7 + `RouterLinear+SwiGLU` vs RAW 35B TOP-8 ===", flush=True)
    scale_res: Dict[str, Any] = {}
    for L in (15, 28):
        x_tr = torch.cat(x_tr_L[L], dim=0).to(dev)
        x_va = torch.cat(x_va_L[L], dim=0).to(dev)
        x_od = torch.cat(x_od_L[L], dim=0).to(dev)
        y_od = torch.cat(y_od_L[L], dim=0).to(dev)
        x_rb, x_rd, y_rb, y_rd = x_rb_L[L], x_rd_L[L], y_rb_L[L], y_rd_L[L]
        del x_tr_L[L], x_va_L[L], x_od_L[L], y_od_L[L]

        chunks_L = _dequant_chunks(engine.moe_nf4[L], dev)
        rw_L = engine.layers[L].mlp.gate.weight
        rw_f = rw_L.float()
        tfn = lambda xi: eval_chunks_mode(chunks_L, xi, rw_L, "top8", 1.0, None, 1.0)
        y_tr, y_va = tfn(x_tr), tfn(x_va)
        mu_L, S_half_L = build_river_geometry(x_tr)

        p_tr = router_top8_probs(x_tr, rw_f)
        inv_r = 1.0 / float(p_tr.pow(2).mean().sqrt().clamp_min(1e-6).item())
        pr_tr = p_tr * inv_r
        pr_va = router_top8_probs(x_va, rw_f) * inv_r
        pr_od = router_top8_probs(x_od, rw_f) * inv_r
        pr_rb = router_top8_probs(x_rb, rw_f) * inv_r
        pr_rd = router_top8_probs(x_rd, rw_f) * inv_r

        def _mk_p(xi: torch.Tensor) -> torch.Tensor:
            return router_top8_probs(xi, rw_f) * inv_r

        def _st(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            xe = draw_weight_anchored_river_batch(x_tr, mu_L, S_half_L, n_local=32768, n_global=8192, sigma_local=0.25, seed=40000 + L * 100 + sw)
            return xe, _mk_p(xe), tfn(xe)

        print(f"\n  --- LAYER L{L:02d} (Raw 35B Top-8 Target, `p_top8` Full256 Router) ---", flush=True)

        def _log(name: str, p_M: float, dt_s: float, po: torch.Tensor, prb: torch.Tensor, prd: torch.Tensor) -> None:
            mo = eval_field_metrics(y_od, po)
            mrb = eval_field_metrics(y_rb, prb)
            mrd = eval_centered_metrics(y_rd, prd)
            scale_res[f"L{L:02d}_{name}"] = {
                "params_M": p_M, "time_s": round(dt_s, 1),
                "cal_ood_r2": round(float(mo["r2"]), 4), "cal_ood_cos": round(float(mo["cos"]), 4),
                "reas_body_r2": round(float(mrb["r2"]), 4),
                "reas_dec_r2": mrd["r2"], "reas_dec_dCos": mrd["cos_delta"],
            }
            print(
                f"    [{name:34s} ({p_M:4.1f}M, {dt_s:4.1f}s)] CalOOD={mo['r2']:.4f} (cos={mo['cos']:.4f}) | "
                f"Body={mrb['r2']:.4f} | ReasDec(R2={mrd['r2']:.4f}, dCos={mrd['cos_delta']:.4f})",
                flush=True,
            )

        # S0/S1/S2: Pure M7 width scaling: M = 2048, 4608, 9216!
        G_big, U_big, R_big = select_top_swiglu_full256_init(chunks_L, x_tr[:4096], p_tr[:4096], M=9216, mirror_cap=0.0)
        R_big = R_big * (1.0 / inv_r)
        del p_tr

        for nm, M_c, p_M in (("S0_M7_M2048", 2048, 17.3), ("S1_M7_M4608", 4608, 33.7), ("S2_M7_M9216", 9216, 63.2)):
            tc = time.time()
            fit = fit_uniswiglu_fast_tc(x_tr, pr_tr, y_tr, x_va, pr_va, y_va, G_big[:M_c].clone(), U_big[:M_c].clone(), R_big[:M_c].clone(), mirror_cap=0.0, n_sweeps=5, n_cg=6, extra_batch_fn=_st, chunk_n=8192)
            _log(
                nm, p_M, time.time() - tc,
                _eval_uniswiglu_chunks(x_od, pr_od, fit["G"], fit["U"], fit["R"], fit["D_mat"], fit["w0"], mirror_cap=0.0),
                _eval_uniswiglu_chunks(x_rb, pr_rb, fit["G"], fit["U"], fit["R"], fit["D_mat"], fit["w0"], mirror_cap=0.0),
                _eval_uniswiglu_chunks(x_rd, pr_rd, fit["G"], fit["U"], fit["R"], fit["D_mat"], fit["w0"], mirror_cap=0.0),
            )
            del fit
            torch.cuda.empty_cache()

        # S3: Bottleneck M7 (`r_in=r_out=1024, M=8192` -> 35.6M, 2x neurons!)
        tc = time.time()
        w0_bn, _ = solve_ridge_eigen_cv(x_tr, y_tr, x_va, y_va)
        rt_bn, rv_bn = y_tr - F.linear(x_tr, w0_bn), y_va - F.linear(x_va, w0_bn)
        Cx = (x_tr.double().T @ x_tr.double()) / float(int(x_tr.shape[0]))
        _, vx = torch.linalg.eigh(0.5 * (Cx + Cx.T))
        Pin = vx[:, -1024:].T.float().contiguous()
        Cy = (rt_bn.double().T @ rt_bn.double()) / float(int(rt_bn.shape[0]))
        _, vy = torch.linalg.eigh(0.5 * (Cy + Cy.T))
        Pout = vy[:, -1024:].float().contiguous()

        def _st_bn(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            xe = draw_weight_anchored_river_batch(x_tr, mu_L, S_half_L, n_local=32768, n_global=8192, sigma_local=0.25, seed=40500 + L * 100 + sw)
            return F.linear(xe, Pin), _mk_p(xe), (tfn(xe) - F.linear(xe, w0_bn)) @ Pout

        fbn = fit_uniswiglu_fast_tc(
            F.linear(x_tr, Pin), pr_tr, rt_bn @ Pout, F.linear(x_va, Pin), pr_va, rv_bn @ Pout,
            (G_big[:8192] @ Pin.T).contiguous(), (U_big[:8192] @ Pin.T).contiguous(), R_big[:8192].clone(),
            mirror_cap=0.0, n_sweeps=5, n_cg=6, extra_batch_fn=_st_bn, chunk_n=8192,
        )
        _log(
            "S3_M7_Bneck1024_M8192", 35.6, time.time() - tc,
            F.linear(x_od, w0_bn) + _eval_uniswiglu_chunks(F.linear(x_od, Pin), pr_od, fbn["G"], fbn["U"], fbn["R"], fbn["D_mat"], fbn["w0"], mirror_cap=0.0) @ Pout.T,
            F.linear(x_rb, w0_bn) + _eval_uniswiglu_chunks(F.linear(x_rb, Pin), pr_rb, fbn["G"], fbn["U"], fbn["R"], fbn["D_mat"], fbn["w0"], mirror_cap=0.0) @ Pout.T,
            F.linear(x_rd, w0_bn) + _eval_uniswiglu_chunks(F.linear(x_rd, Pin), pr_rd, fbn["G"], fbn["U"], fbn["R"], fbn["D_mat"], fbn["w0"], mirror_cap=0.0) @ Pout.T,
        )
        del fbn, w0_bn, rt_bn, rv_bn, Cx, Cy, vx, vy, Pin, Pout
        torch.cuda.empty_cache()

        # S4: Shared RouterLinear (`M_lin=2048`, `8.9M`) + SwiGLU (`M=3200`, `20.5M`) + `W_0` (`4.2M`) = `33.6M`!
        tc = time.time()
        flin = fit_router_linear_fast_tc(x_tr, pr_tr, y_tr, x_va, pr_va, y_va, M_lin=2048, n_sweeps=4, n_cg=6, extra_batch_fn=_st, chunk_n=8192)
        yl_tr = eval_router_linear(x_tr, pr_tr, flin["U_l"], flin["R_l"], flin["D_l"], flin["w0"])
        yl_va = eval_router_linear(x_va, pr_va, flin["U_l"], flin["R_l"], flin["D_l"], flin["w0"])
        yl_od = eval_router_linear(x_od, pr_od, flin["U_l"], flin["R_l"], flin["D_l"], flin["w0"])
        yl_rb = eval_router_linear(x_rb, pr_rb, flin["U_l"], flin["R_l"], flin["D_l"], flin["w0"])
        yl_rd = eval_router_linear(x_rd, pr_rd, flin["U_l"], flin["R_l"], flin["D_l"], flin["w0"])

        def _st_hyb(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            xe = draw_weight_anchored_river_batch(x_tr, mu_L, S_half_L, n_local=32768, n_global=8192, sigma_local=0.25, seed=40700 + L * 100 + sw)
            pe = _mk_p(xe)
            return xe, pe, tfn(xe) - eval_router_linear(xe, pe, flin["U_l"], flin["R_l"], flin["D_l"], flin["w0"])

        fsw = fit_uniswiglu_fast_tc(x_tr, pr_tr, y_tr - yl_tr, x_va, pr_va, y_va - yl_va, G_big[:3200].clone(), U_big[:3200].clone(), R_big[:3200].clone(), mirror_cap=0.0, n_sweeps=5, n_cg=6, extra_batch_fn=_st_hyb, chunk_n=8192)
        _log(
            "S4_M7_RouterLin2048_SwiGLU3200", 33.6, time.time() - tc,
            yl_od + _eval_uniswiglu_chunks(x_od, pr_od, fsw["G"], fsw["U"], fsw["R"], fsw["D_mat"], fsw["w0"], mirror_cap=0.0),
            yl_rb + _eval_uniswiglu_chunks(x_rb, pr_rb, fsw["G"], fsw["U"], fsw["R"], fsw["D_mat"], fsw["w0"], mirror_cap=0.0),
            yl_rd + _eval_uniswiglu_chunks(x_rd, pr_rd, fsw["G"], fsw["U"], fsw["R"], fsw["D_mat"], fsw["w0"], mirror_cap=0.0),
        )
        del flin, fsw, yl_tr, yl_va, yl_od, yl_rb, yl_rd, G_big, U_big, R_big, chunks_L, x_tr, x_va, x_od, y_tr, y_va, y_od
        torch.cuda.empty_cache()

    payload = {
        "phase": "iter40_50k_zoomout_m7_autopsy_scaling_and_backbone",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "part1_probe_scores": probe_scores,
        "part1_socratic_replies": socratic_out,
        "part2_m7_scaling": scale_res,
        "part3_backbone_svd_audit": bb_audit,
    }
    out_p = out_dir / "iter40_50k_zoomout_m7_autopsy_scaling_and_backbone.json"
    _atomic_json_save(payload, out_p)
    print(f"\n[iter40] COMPLETE in {(time.time()-t0)/60.0:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
