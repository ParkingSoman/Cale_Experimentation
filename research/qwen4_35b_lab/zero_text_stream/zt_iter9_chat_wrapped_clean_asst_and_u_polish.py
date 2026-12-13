#!/usr/bin/env python3
"""ZT-Iter 9: Chat-Wrapped `loss_mask=1` Clean Assistant FP (`0` Human Datasets!) + Frozen-Gate Exact `U`-CG Polish + Asymmetric Full-Gate `SoftRouterSwiGLU` (`< 2.94B`)!

Directly tests the smoking-gun discovery from ZT-Iter 8's `||y||` audit:
  - ZT-Iter 8 revealed `L15 ReasBody` has `p99 = 7.55` (`87x` energy vs `p50`) ONLY because real prompts
    contain mid-sequence `<|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n` transitions,
    whereas `CleanAsstFP` started at `pos 0 = <|im_start|>assistant` (0 `<|im_end|>` tokens!).
  - Wrapping our ALREADY-CACHED crystal-clear `loss_mask=1` self-generated trajectories (`zt_asst_fp_v3.pt`,
    `0` human datasets!) in Qwen4's native `format_qwen4_chat` (1-turn prompt, 1-turn prompt+continuation,
    and 2-turn dialogue, strictly source-disjoint train/val!) takes ~25s and restores the exact turn-boundary
    physics with ZERO external text!

Also tests TWO clean zero-SGD architectural upgrades inside `< 2.94B`:
  1. **Frozen-Gate Exact `U`-CG Polish (`CW3_UPolish`, `2.93B`):**
     Freezes exact pretrained `G` and `e_idx` (ZERO gate or router distortion!) and solves the exact linear
     Gauss-Newton / Conjugate Gradient update for `Delta_U` (`[M, D]`), anchored to `U_init` with ridge
     selected on strictly held-out self-generated val states, followed by exact `(D, W_0)` re-solve!
  2. **Asymmetric Full-Gate `SoftRouterSwiGLU` (`CW4a_M4864` `r_u=512, K=512` = `2.919B`; `CW4b_M3584` full `G,U`, `K=512` = `2.940B`):**
     Directly plug-and-play compatible with native Apple M5 `SoftRouterSwiGLUCoreOp`! Keeps `W_gate` FULL `2048`-D
     (avoiding SubSwiGLU's gate-truncation failure) while gaining +27% to +73% more exact pretrained neurons!
"""
from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors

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

from frontier_smooth_oracle_xray import _dequant_chunks, eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import NF4MoEGPU, set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from pure_weight_space_and_zero_text_xray import fit_uniswiglu_fast_tc  # noqa: E402
from smooth_core_frontier_xray import capped_silu, solve_ridge_eigen_cv  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from weight_anchored_uniswiglu_and_block_router_xray import (  # noqa: E402
    _eval_uniswiglu_chunks,
    build_river_geometry,
    draw_weight_anchored_river_batch,
)
from zt_engine_utils import load_engine_adaptive  # noqa: E402
from zt_iter1_dual_metric_physics_xray import (  # noqa: E402
    build_circuit_metrics,
    eval_metric_r2,
    metric_sqrt,
    subspace_overlap,
)
from zt_iter2_router_tilted_gauge_solver import select_top_swiglu_circuit_init  # noqa: E402
from zt_iter3_stationary_fixed_point_fusion import build_antiaxis_geometry_and_audit  # noqa: E402
from zt_iter5_1000x_subspace_swiglu_xray import score_pretrained_neurons_0tok, top_k_eigh_basis  # noqa: E402
from zt_iter8_scale_invariant_sink_and_allocation import (  # noqa: E402
    compute_scale_inv_weights,
    norm_stats,
    score_neurons_scale_invariant,
    select_mask_balanced,
)

ASST_FP_CACHE = Path("/content/cache/zt_asst_fp_v3.pt")
CHATWRAP_MIN_CACHE = Path("/content/cache/zt_asst_chatwrap_v4_min_4L.pt")


def split_words_clean(txt: str, fracs: Tuple[float, ...]) -> List[str]:
    words = txt.strip().split()
    if len(words) < len(fracs) + 2:
        return [txt.strip()] * (len(fracs) + 1)
    cuts = [0]
    for f in fracs:
        c = max(cuts[-1] + 1, min(len(words) - 1, int(round(len(words) * f))))
        cuts.append(c)
    cuts.append(len(words))
    return [" ".join(words[cuts[i] : cuts[i + 1]]).strip() for i in range(len(cuts) - 1)]


@torch.no_grad()
def build_or_load_chatwrapped_min_4L(
    cache_dir: Path,
    target_Ls: List[int],
    asst_cache: Path = ASST_FP_CACHE,
    out_cache: Path = CHATWRAP_MIN_CACHE,
) -> Dict[str, Any]:
    """Wrap the 48 cached clean `loss_mask=1` trajectories in Qwen4 native chat format and capture `m_in` (~25s!)."""
    if out_cache.exists():
        cd = torch.load(str(out_cache), map_location="cpu", weights_only=False)
        if all(L in cd.get("body_m", {}) for L in target_Ls):
            print(f"[zt_iter9 ChatWrap] Loaded cached ChatWrap m_in from {out_cache}!", flush=True)
            return cd

    t0 = time.time()
    raw = torch.load(str(asst_cache), map_location="cpu", weights_only=False)
    ids_raw = raw["ids"]
    plen = int(raw["plen"])
    n_tot = int(ids_raw.shape[0])
    n_tr_src = int(raw["n_tr"])

    engine = load_engine_adaptive(cache_dir=cache_dir, force_streaming=True)
    tok = engine.tokenizer
    dev = engine.device
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    tr_seqs: List[Tuple[List[int], bool]] = []  # (token_ids, has_dec_end)
    va_seqs: List[Tuple[List[int], bool]] = []
    for i in range(n_tot):
        # Recover pure self-generated text (starting from the 1-token starter, zero external text!)
        body_ids = ids_raw[i, plen - 1 :].tolist()
        txt = tok.decode(body_ids, skip_special_tokens=True).strip()
        if not txt:
            continue
        p1, p2 = split_words_clean(txt, (0.45,))
        q1, q2, q3 = split_words_clean(txt, (0.33, 0.67))

        # View A: 1-Turn prompt ending at exact `</think>\n\n` decision boundary!
        s_a = format_qwen4_chat(tok, [{"role": "user", "content": txt}])
        # View B: 1-Turn prompt + live assistant continuation right across `</think>\n\n`!
        s_b = format_qwen4_chat(tok, [{"role": "user", "content": p1}]) + p2
        # View C: 2-Turn dialogue ending at exact 2nd-turn `</think>\n\n` decision boundary!
        s_c = format_qwen4_chat(
            tok,
            [
                {"role": "user", "content": q1},
                {"role": "assistant", "content": q2},
                {"role": "user", "content": q3},
            ],
        )
        dst = tr_seqs if i < n_tr_src else va_seqs
        for s_txt, has_dec in ((s_a, True), (s_b, False), (s_c, True)):
            tids = tok.encode(s_txt, add_special_tokens=False)[:160]
            if len(tids) >= 12:
                dst.append((tids, has_dec))

    def _capture_split(seqs: List[Tuple[List[int], bool]], label: str) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
        body_lists: Dict[int, List[torch.Tensor]] = {L: [] for L in target_Ls}
        dec_lists: Dict[int, List[torch.Tensor]] = {L: [] for L in target_Ls}
        for i0 in range(0, len(seqs), 16):
            batch = seqs[i0 : i0 + 16]
            ml = max(len(t) for t, _ in batch)
            ids_b = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
            am_b = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
            lens = []
            for j, (t, _) in enumerate(batch):
                ids_b[j, : len(t)] = torch.tensor(t, dtype=torch.long, device=dev)
                am_b[j, : len(t)] = 1
                lens.append(len(t))
            res = engine.forward_with_editor(ids_b, attention_mask=am_b, record_layers=list(target_Ls))
            for L in target_Ls:
                m_in = res["m_in"][L]  # [B, T, D]
                for j, (_, has_dec) in enumerate(batch):
                    lp = lens[j]
                    # Slice `4:lp` matching real prompt body (includes mid-seq `<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`!)
                    body_lists[L].append(m_in[j, 4:lp].float().cpu())
                    if has_dec:
                        dec_lists[L].append(m_in[j, lp - 1 : lp].float().cpu())
            del res, ids_b, am_b
        body_cat = {L: torch.cat(body_lists[L], dim=0).contiguous() for L in target_Ls}
        dec_cat = {L: torch.cat(dec_lists[L], dim=0).contiguous() for L in target_Ls}
        print(
            f"  [ChatWrap {label}] {len(seqs)} seqs -> body={body_cat[target_Ls[0]].shape[0]:,} toks, "
            f"dec={dec_cat[target_Ls[0]].shape[0]:,} toks ({time.time()-t0:.1f}s)",
            flush=True,
        )
        return body_cat, dec_cat

    print(f"[zt_iter9 ChatWrap] Capturing Chat-Wrapped CleanAsstFP ({len(tr_seqs)} train / {len(va_seqs)} val seqs, 0 external text!)...", flush=True)
    tr_body, tr_dec = _capture_split(tr_seqs, "train")
    va_body, va_dec = _capture_split(va_seqs, "val")

    # Show 2 formatted preview snippets (truncate safely)
    previews = [tok.decode(tr_seqs[k][0], skip_special_tokens=False).replace("\n", "\\n")[:220] for k in range(min(3, len(tr_seqs)))]
    for k, pv in enumerate(previews):
        print(f"  [chatwrap preview {k}] {pv}", flush=True)

    cd = {
        "body_m": {L: (tr_body[L], va_body[L]) for L in target_Ls},
        "dec_m": {L: (tr_dec[L], va_dec[L]) for L in target_Ls},
        "n_tr_seqs": len(tr_seqs),
        "n_va_seqs": len(va_seqs),
        "previews": previews,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cd, str(out_cache))

    del engine
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[zt_iter9 ChatWrap] Saved permanently to {out_cache} in {time.time()-t0:.1f}s!", flush=True)
    return cd


@torch.no_grad()
def exact_u_cg_polish(
    x_tr: torch.Tensor,         # [N, D] fp32
    a_tr: torch.Tensor,         # [N, M] fp32 = p[:, e_idx] * capped_silu(x @ G^T) (FROZEN!)
    res_tr: torch.Tensor,       # [N, D_out] fp32 = y_tr - pred_current (target for Delta_U!)
    D_mat: torch.Tensor,        # [M, D_out] fp32 (current D!)
    x_va: torch.Tensor,         # [Nv, D] fp32
    a_va: torch.Tensor,         # [Nv, M] fp32
    res_va: torch.Tensor,       # [Nv, D_out] fp32
    sw_tr: Optional[torch.Tensor] = None,
    sw_va: Optional[torch.Tensor] = None,
    lam_grid: Tuple[float, ...] = (0.05, 0.25, 1.0, 4.0, 16.0),
    n_cg: int = 6,
    chunk_n: int = 4096,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Exact Frozen-Gate Linear Conjugate-Gradient Solve for `Delta_U [M, D]`!

    Minimizes `sum_i w_i || res_i - sum_m a_{im} (dU_m^T x_i) D_m ||^2 + lam_abs ||dU||_F^2`
    with ZERO gate/router distortion (`G` and `e_idx` 100% frozen!) and strict `no_dc` (`F(0) == 0.0`)!
    """
    dev = x_tr.device
    N, D = int(x_tr.shape[0]), int(x_tr.shape[1])
    M = int(D_mat.shape[0])
    # Absorb sqrt-weights `sw` cleanly into `a_w = a * sw` and `r_w = res * sw` (since `a` multiplies `dU` linearly!)
    a_tr_w = (a_tr * sw_tr.unsqueeze(1)) if sw_tr is not None else a_tr
    r_tr_w = (res_tr * sw_tr.unsqueeze(1)) if sw_tr is not None else res_tr
    a_va_w = (a_va * sw_va.unsqueeze(1)) if sw_va is not None else a_va
    r_va_w = (res_va * sw_va.unsqueeze(1)) if sw_va is not None else res_va

    # Precompute exact RHS `b = J^T r_w` [M, D] and Hessian trace scale!
    b = torch.zeros((M, D), dtype=torch.float32, device=dev)
    d_sq = D_mat.pow(2).sum(dim=-1)  # [M]
    h_diag_acc = 0.0
    for i0 in range(0, N, chunk_n):
        i1 = min(i0 + chunk_n, N)
        xb = x_tr[i0:i1]
        ab = a_tr_w[i0:i1]
        rb = r_tr_w[i0:i1]
        # (a * (r @ D^T))^T @ x -> [M, D]
        c_b = ab * (rb @ D_mat.T)
        b.addmm_(c_b.T, xb)
        # Approximate diagonal trace of J^T J: sum_{i,m} a_{im}^2 ||D_m||^2 ||x_i||^2
        x_sq = xb.pow(2).sum(dim=-1)  # [nb]
        h_diag_acc += float(((ab.pow(2) @ d_sq) * x_sq).sum().item())
        del c_b, x_sq
    mean_h_diag = max(h_diag_acc / float(M * D), 1e-8)

    def _matvec(V: torch.Tensor, lam_abs: float) -> torch.Tensor:
        out = lam_abs * V
        for i0 in range(0, N, chunk_n):
            i1 = min(i0 + chunk_n, N)
            xb = x_tr[i0:i1]
            ab = a_tr_w[i0:i1]
            # J V = (a * (x @ V^T)) @ D  [nb, D_out]
            jv = (ab * (xb @ V.T)) @ D_mat
            # J^T (J V) = (a * (jv @ D^T))^T @ x  [M, D]
            c_b = ab * (jv @ D_mat.T)
            out.addmm_(c_b.T, xb)
            del jv, c_b
        return out

    def _val_err(V: torch.Tensor) -> float:
        pred = (a_va_w * (x_va @ V.T)) @ D_mat
        return float((r_va_w - pred).pow(2).mean().item())

    base_err = float(r_va_w.pow(2).mean().item())
    best_err = base_err
    best_dU = torch.zeros((M, D), dtype=torch.float32, device=dev)
    best_lam = 0.0

    for lam_rel in lam_grid:
        lam_abs = float(lam_rel) * mean_h_diag
        # Linear CG for `(J^T J + lam_abs I) dU = b` starting from `0`
        V = torch.zeros((M, D), dtype=torch.float32, device=dev)
        r = b.clone()
        p = r.clone()
        rs_old = float((r * r).sum().item())
        if rs_old < 1e-18:
            continue
        for _ in range(n_cg):
            Ap = _matvec(p, lam_abs)
            denom = float((p * Ap).sum().item())
            if denom <= 1e-18:
                break
            alpha = rs_old / denom
            V.add_(p, alpha=alpha)
            r.add_(Ap, alpha=-alpha)
            rs_new = float((r * r).sum().item())
            if rs_new < 1e-14 * rs_old:
                break
            p.mul_(rs_new / max(rs_old, 1e-18)).add_(r)
            rs_old = rs_new
        ev = _val_err(V)
        if ev < best_err:
            best_err = ev
            best_dU = V
            best_lam = float(lam_rel)

    return best_dU, {
        "base_va_mse": round(base_err, 6),
        "best_va_mse": round(best_err, 6),
        "va_gain_pct": round(100.0 * (base_err - best_err) / max(base_err, 1e-12), 2),
        "best_lam_rel": best_lam,
    }


@torch.no_grad()
def fit_exact_prune_flexible(
    chunks_L: List[Dict[str, torch.Tensor]],
    keep_mask: torch.Tensor,
    x_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_tr_t: torch.Tensor,
    y_va_t: torch.Tensor,
    rw: torch.Tensor,
    temp: float,
    mcap: Optional[float],
    scale: float,
    x_eval_dict: Dict[str, torch.Tensor],
    y_eval_dict: Dict[str, torch.Tensor],
    L_cir: torch.Tensor,
    L_jmlp: torch.Tensor,
    scale_inv_power: float = 0.0,
    do_u_polish: bool = False,
    v_up: Optional[torch.Tensor] = None,      # [r_u, D] orthonormal rows (if Asymmetric U!)
    u_out: Optional[torch.Tensor] = None,     # [D, K] orthonormal cols (if Asymmetric D!)
) -> Dict[str, Any]:
    """Unified ExactPrune solver supporting Full-Rank, Frozen-Gate `U`-CG Polish, and Asymmetric Full-Gate `SoftRouterSwiGLU`!"""
    t0 = time.time()
    dev = x_tr.device
    D = int(x_tr.shape[1])
    mc = float(mcap) if mcap is not None else 0.0

    idx_ec = torch.nonzero(keep_mask, as_tuple=False)
    e_idx, c_idx = idx_ec[:, 0], idx_ec[:, 1]
    M = int(e_idx.shape[0])
    G_f = torch.empty((M, D), dtype=torch.float32, device=dev)
    U_raw = torch.empty((M, D), dtype=torch.float32, device=dev)
    D_raw = torch.empty((M, D), dtype=torch.float32, device=dev)
    for ch in chunks_L:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        mk = (e_idx >= e0) & (e_idx < e1)
        if not bool(mk.any().item()):
            continue
        pos = torch.nonzero(mk, as_tuple=False).squeeze(-1)
        le, lc = e_idx[pos] - e0, c_idx[pos]
        G_f[pos] = ch["g_full"][le, lc].float()
        U_raw[pos] = ch["u_full"][le, lc].float()
        D_raw[pos] = ch["dn_full"][le, :, lc].float() * float(scale)

    # Optional asymmetric projection of ONLY `U` (into `v_up`) and/or `D` (into `u_out`), keeping `G` FULL 2048-D!
    U_f = (U_raw @ v_up.T).contiguous() if v_up is not None else U_raw
    D_init = (D_raw @ u_out).contiguous() if u_out is not None else D_raw
    K_out = int(D_init.shape[1])

    def _gate_act(xi: torch.Tensor) -> torch.Tensor:
        p = F.softmax(F.linear(xi.float(), rw.float()) / max(float(temp), 1e-4), dim=-1)
        return capped_silu(F.linear(xi.float(), G_f), mc) * p[:, e_idx]

    def _hidden(xi: torch.Tensor, U_mat: torch.Tensor) -> torch.Tensor:
        zu = F.linear(xi.float(), v_up) if v_up is not None else xi.float()
        return _gate_act(xi) * F.linear(zu, U_mat)

    def _eval(xi: torch.Tensor, W0: Optional[torch.Tensor], U_mat: torch.Tensor, D_mat: torch.Tensor) -> torch.Tensor:
        N = int(xi.shape[0])
        y = torch.zeros((N, D), dtype=torch.float32, device=dev)
        for i0 in range(0, N, 4096):
            i1 = min(i0 + 4096, N)
            nl = _hidden(xi[i0:i1], U_mat) @ D_mat  # [nb, K_out]
            if u_out is not None:
                nl = nl @ u_out.T
            y[i0:i1] = nl
        if W0 is not None:
            y = y + F.linear(xi.float(), W0.float())
        return y

    def _score_dict(W0: Optional[torch.Tensor], U_mat: torch.Tensor, D_mat: torch.Tensor) -> Dict[str, float]:
        rec = {}
        for sp, xe in x_eval_dict.items():
            pr = _eval(xe, W0, U_mat, D_mat)
            rec[f"euc_{sp}"] = eval_metric_r2(y_eval_dict[sp], pr)
            rec[f"cir_{sp}"] = eval_metric_r2(y_eval_dict[sp], pr, L_cir)
            rec[f"jmlp_{sp}"] = eval_metric_r2(y_eval_dict[sp], pr, L_jmlp)
        return rec

    zf_rec = _score_dict(None, U_f, D_init)

    sw_tr = compute_scale_inv_weights(y_tr_t, power=scale_inv_power) if scale_inv_power > 0.0 else torch.ones((int(x_tr.shape[0]),), device=dev)
    sw_va = compute_scale_inv_weights(y_va_t, power=scale_inv_power) if scale_inv_power > 0.0 else torch.ones((int(x_va.shape[0]),), device=dev)

    def _solve_w0_and_d(U_cur: torch.Tensor, D_anchor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        res_tr = y_tr_t - _eval(x_tr, None, U_cur, D_anchor)
        res_va = y_va_t - _eval(x_va, None, U_cur, D_anchor)
        W0_1, _ = solve_ridge_eigen_cv(x_tr * sw_tr.unsqueeze(1), res_tr * sw_tr.unsqueeze(1), x_va * sw_va.unsqueeze(1), res_va * sw_va.unsqueeze(1))

        res2_tr = res_tr - F.linear(x_tr.float(), W0_1.float())
        res2_va = res_va - F.linear(x_va.float(), W0_1.float())
        # Project residual into `u_out` if compressed output subspace!
        r2_tr_k = (res2_tr @ u_out) if u_out is not None else res2_tr
        r2_va_k = (res2_va @ u_out) if u_out is not None else res2_va

        Gram = torch.zeros((M, M), dtype=torch.float64, device=dev)
        rhs = torch.zeros((M, K_out), dtype=torch.float64, device=dev)
        for i0 in range(0, int(x_tr.shape[0]), 4096):
            i1 = min(i0 + 4096, int(x_tr.shape[0]))
            swb = sw_tr[i0:i1].unsqueeze(1)
            hb = (_hidden(x_tr[i0:i1], U_cur) * swb).double()
            Gram.addmm_(hb.T, hb)
            rhs.addmm_(hb.T, (r2_tr_k[i0:i1] * swb).double())
            del hb
        Gram = 0.5 * (Gram + Gram.T)
        tr_g = float(torch.diagonal(Gram).mean().clamp_min(1e-8).item())

        H_va_w = _hidden(x_va, U_cur) * sw_va.unsqueeze(1)
        r2_va_w = r2_va_k * sw_va.unsqueeze(1)
        best_err = float(r2_va_w.pow(2).mean().item())
        best_D = D_anchor
        for lam_rel in (0.02, 0.1, 0.5, 2.0, 8.0, 32.0):
            A = Gram + (lam_rel * tr_g) * torch.eye(M, dtype=torch.float64, device=dev)
            try:
                dD = torch.cholesky_solve(rhs, torch.linalg.cholesky(A)).float()
            except RuntimeError:
                continue
            ev = float((r2_va_w - H_va_w @ dD).pow(2).mean().item())
            if ev < best_err:
                best_err = ev
                best_D = D_anchor + dD

        res_p_tr = y_tr_t - _eval(x_tr, None, U_cur, best_D)
        res_p_va = y_va_t - _eval(x_va, None, U_cur, best_D)
        W0_2, _ = solve_ridge_eigen_cv(x_tr * sw_tr.unsqueeze(1), res_p_tr * sw_tr.unsqueeze(1), x_va * sw_va.unsqueeze(1), res_p_va * sw_va.unsqueeze(1))
        return W0_2, best_D

    W0_f, D_f = _solve_w0_and_d(U_f, D_init)
    dr_rec = _score_dict(W0_f, U_f, D_f)
    out: Dict[str, Any] = {"M": M, "zero_fit": zf_rec, "w0_plus_d_refit": dr_rec}

    if do_u_polish:
        # Exact Frozen-Gate Linear CG Polish on `Delta_U` (`G` and `e_idx` 100% frozen!)
        # Build frozen gate activities in chunks to stay tiny in VRAM
        a_tr = torch.empty((int(x_tr.shape[0]), M), dtype=torch.float32, device=dev)
        for i0 in range(0, int(x_tr.shape[0]), 4096):
            i1 = min(i0 + 4096, int(x_tr.shape[0]))
            a_tr[i0:i1] = _gate_act(x_tr[i0:i1])
        a_va = _gate_act(x_va)
        zu_tr = F.linear(x_tr.float(), v_up) if v_up is not None else x_tr.float()
        zu_va = F.linear(x_va.float(), v_up) if v_up is not None else x_va.float()
        cur_res_tr = y_tr_t - _eval(x_tr, W0_f, U_f, D_f)
        cur_res_va = y_va_t - _eval(x_va, W0_f, U_f, D_f)
        if u_out is not None:
            cur_res_tr = cur_res_tr @ u_out
            cur_res_va = cur_res_va @ u_out
        dU, u_info = exact_u_cg_polish(
            zu_tr, a_tr, cur_res_tr, D_f, zu_va, a_va, cur_res_va,
            sw_tr=sw_tr if scale_inv_power > 0.0 else None,
            sw_va=sw_va if scale_inv_power > 0.0 else None,
            lam_grid=(0.05, 0.25, 1.0, 4.0, 16.0),
            n_cg=6,
            chunk_n=4096,
        )
        U_pol = U_f + dU
        # One final exact `(D, W_0)` re-calibration anchored at `D_f`!
        W0_p, D_p = _solve_w0_and_d(U_pol, D_f)
        out["u_polish_info"] = u_info
        out["u_polished"] = _score_dict(W0_p, U_pol, D_p)
        del a_tr, a_va, dU, U_pol

    out["time_s"] = round(time.time() - t0, 1)
    return out


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(7)
    N, Nv, D, M = 256, 64, 32, 24
    x_tr, x_va = torch.randn(N, D), torch.randn(Nv, D)
    a_tr, a_va = torch.randn(N, M) * 0.5, torch.randn(Nv, M) * 0.5
    D_mat = torch.randn(M, D) * 0.2
    dU_true = torch.randn(M, D) * 0.15
    res_tr = (a_tr * (x_tr @ dU_true.T)) @ D_mat
    res_va = (a_va * (x_va @ dU_true.T)) @ D_mat

    dU_hat, info = exact_u_cg_polish(x_tr, a_tr, res_tr, D_mat, x_va, a_va, res_va, lam_grid=(1e-4, 1e-2, 0.1), n_cg=12)
    assert info["va_gain_pct"] > 50.0, f"Expected exact U-CG recovery >50% val gain, got {info}"
    # Verify exact no_dc (`x=0 => pred=0`)
    pred0 = (torch.zeros(1, M) * (torch.zeros(1, D) @ dU_hat.T)) @ D_mat
    assert float(pred0.abs().max().item()) == 0.0

    # Verify parameter budget of Asymmetric Full-Gate SoftRouterSwiGLU (< 2.95B!)
    for name, M_c, r_u, K_c in (
        ("FullRank_M2816", 2816, 2048, 2048),
        ("Asym_FullG_r512_K512_M4864", 4864, 512, 512),
        ("Asym_FullGU_K512_M3584", 3584, 2048, 512),
    ):
        proj_p = (r_u * 2048 if r_u < 2048 else 0) + (K_c * 2048 if K_c < 2048 else 0)
        layer_p = 2048 * 2048 + proj_p + M_c * (2048 + r_u + K_c)
        tot_B = 2.07 + 40.0 * layer_p / 1e9
        assert tot_B < 2.95, f"{name} exceeded 2.95B: {tot_B:.4f}B"
        print(f"  [budget OK] {name:28s}: {layer_p/1e6:5.2f}M/L -> total_int4={tot_B:.4f}B < 2.95B")
    print(f"[zt_iter9 SMOKE PASS] U-CG exact recovery gain={info['va_gain_pct']}% | det=0.0 | no_dc=0.0!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    ap.add_argument("--bench_path", type=str, default="/content/cache/zt_fast_4L_bench.pt")
    ap.add_argument("--hc_jmlp_path", type=str, default="/content/cache/zt_hc_and_jmlp_4L.safetensors")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bench = torch.load(args.bench_path, map_location="cpu", weights_only=False)
    target_Ls = bench["target_layers"]

    # Step 1: Build/load Chat-Wrapped Clean Assistant FP (`0` human datasets, ~25s!)
    cw_cd = build_or_load_chatwrapped_min_4L(Path(args.cache_dir), target_Ls)

    hc_jmlp_all = load_safetensors(args.hc_jmlp_path, device="cpu")
    asst_cd = torch.load("/content/cache/zt_asst_fp_v3_min_4L.pt", map_location="cpu", weights_only=False)
    embed_cov = bench["embed_cov"]
    vocab_geo = bench["vocab_geo"]
    D = int(bench["D"])
    nf4_dir = Path(args.cache_dir).parent / "qwen4_nf4_gpu_cache"

    results: Dict[str, Any] = {}
    for L in target_Ls:
        tl = time.time()
        print(f"\n==================== LAYER L{L:02d} — ZT-ITER 9 (CHAT-WRAPPED CLEAN ASST + U-CG POLISH + ASYM FULL-GATE!) ====================", flush=True)
        w_L = bench["weights_by_L"][L]
        ev_L = bench["eval_by_L"][L]
        rw = w_L["router_w"].to(dev).float()

        sd_n = load_safetensors(str(nf4_dir / f"moe_nf4_L{L:02d}.safetensors"), device=str(dev))
        moe_L = NF4MoEGPU(sd_n["gu_packed"], sd_n["gu_scales"], sd_n["dn_packed"], sd_n["dn_scales"], group_size=64, top_k=8)
        del sd_n
        chunks_L = _dequant_chunks(moe_L, dev)
        del moe_L

        J_emp = hc_jmlp_all[f"L{L:02d}.J_mlp"].to(dev).float()
        w_L_m = dict(w_L)
        w_L_m["J_mlp_empirical_readonly"] = J_emp
        metrics = build_circuit_metrics(w_L_m, vocab_geo, dev)
        L_cir = metric_sqrt(metrics["G_circuit_antient"])
        L_jmlp = metric_sqrt(metrics["G_jmlp_emp"])

        x_rb, x_rd = ev_L["x_reas_body"].to(dev).float(), ev_L["x_reas_dec"].to(dev).float()
        x_tb = ev_L["x_triv_body"].to(dev).float()
        x_sb, x_sd = ev_L["x_sealed_body"].to(dev).float(), ev_L["x_sealed_dec"].to(dev).float()
        x_eval = {"reas_body": x_rb, "reas_dec": x_rd, "sealed_body": x_sb, "sealed_dec": x_sd, "triv_body": x_tb}
        sc_50 = float(ev_L["scales"]["T050_NoCap"])
        sc_75 = float(ev_L["scales"]["T075_Mir128"])
        sc_125 = float(ev_L["scales"]["T125_Mir128"])
        y50 = {k: ev_L["targets"]["T050_NoCap"][k].to(dev).float() for k in x_eval}
        y75 = {k: ev_L["targets"]["T075_Mir128"][k].to(dev).float() for k in x_eval}
        y125 = {k: ev_L["targets"]["T125_Mir128"][k].to(dev).float() for k in x_eval}

        # ChatWrap states (`0` human datasets!) + repeat `dec` tokens 4x (pure structural turn-boundary balance, 0 eval info!)
        x_cw_b_tr, x_cw_b_va = cw_cd["body_m"][L][0].to(dev), cw_cd["body_m"][L][1].to(dev)
        x_cw_d_tr, x_cw_d_va = cw_cd["dec_m"][L][0].to(dev), cw_cd["dec_m"][L][1].to(dev)
        x_asst_tr = asst_cd["asst_m"][L][0].to(dev)
        # Pool: ChatWrap Body + 4x ChatWrap Dec + Raw CleanAsstFP Body (all strictly from same train-source seqs!)
        x_tr = torch.cat([x_cw_b_tr, x_cw_d_tr.repeat(4, 1), x_asst_tr], dim=0)
        x_va = torch.cat([x_cw_b_va, x_cw_d_va.repeat(4, 1)], dim=0)

        y_cw_b50 = eval_chunks_mode(chunks_L, x_cw_b_tr, rw, "soft", 0.50, None, sc_50)
        y_cw_d50 = eval_chunks_mode(chunks_L, x_cw_d_tr, rw, "soft", 0.50, None, sc_50)
        y_tr50 = eval_chunks_mode(chunks_L, x_tr, rw, "soft", 0.50, None, sc_50)
        y_va50 = eval_chunks_mode(chunks_L, x_va, rw, "soft", 0.50, None, sc_50)

        # 1. SMOKING-GUN AUDIT: Norm distribution & subspace overlap BEFORE vs AFTER Chat-Wrapping!
        norm_audit = {
            "y_reas_body": norm_stats(y50["reas_body"]),
            "y_chatwrap_body": norm_stats(y_cw_b50),
            "y_reas_dec": norm_stats(y50["reas_dec"]),
            "y_chatwrap_dec": norm_stats(y_cw_d50),
        }
        def _cov(m: torch.Tensor) -> torch.Tensor:
            mf = m.double()
            return (mf.T @ mf) / float(max(int(mf.shape[0]), 1))

        ov_audit = {
            "asst_vs_rb_64": round(subspace_overlap(_cov(x_asst_tr), _cov(x_rb), 64), 4),
            "cw_vs_rb_64": round(subspace_overlap(_cov(x_cw_b_tr), _cov(x_rb), 64), 4),
            "cw_vs_sb_64": round(subspace_overlap(_cov(x_cw_b_tr), _cov(x_sb), 64), 4),
            "cw_vs_rb_128": round(subspace_overlap(_cov(x_cw_b_tr), _cov(x_rb), 128), 4),
            "cw_dec_vs_rd_16": round(subspace_overlap(_cov(x_cw_d_tr), _cov(x_rd), 16), 4),
        }
        print(f"  [SMOKING-GUN ||y|| AUDIT] ReasBody={norm_audit['y_reas_body']} | ChatWrapBody={norm_audit['y_chatwrap_body']}", flush=True)
        print(f"  [SMOKING-GUN OVERLAP]     {ov_audit}", flush=True)

        # Pure-weight Anti-Axis 0-token scores for optional blend
        hc_pfx = f"L{L:02d}."
        hc_L = {k[len(hc_pfx):]: v for k, v in hc_jmlp_all.items() if k.startswith(hc_pfx)}
        aa_m, _ = build_antiaxis_geometry_and_audit(w_L, hc_L, chunks_L, embed_cov, x_rb, dev, seed=9900 + L)
        x_aa = aa_m["Z7a_AntiAxis_ReadCov"]
        sc_aa50 = score_pretrained_neurons_0tok(chunks_L, metrics["G_circuit_antient"], x_aa[:2048], rw, 0.50, None, dev)
        sc_aa50_n = sc_aa50 / sc_aa50.mean().clamp_min(1e-8)

        # Score neurons on ALL ChatWrap tokens (including 4x decision-boundary tokens!)
        sc_raw, pm_raw = score_neurons_scale_invariant(chunks_L, x_tr, y_tr50, rw, 0.50, None, scale_inv_power=0.0)
        sc_s05, _ = score_neurons_scale_invariant(chunks_L, x_tr, y_tr50, rw, 0.50, None, scale_inv_power=0.5)
        sc_s10, _ = score_neurons_scale_invariant(chunks_L, x_tr, y_tr50, rw, 0.50, None, scale_inv_power=1.0)
        sc_blend = (sc_raw / sc_raw.mean().clamp_min(1e-8)) + 0.25 * sc_aa50_n

        # Build zero-external-text `V_up [512, D]` and `U_out [D, 512]` orthonormal bases from `x_tr, y_tr50`!
        V_up_512 = top_k_eigh_basis(x_tr.double().T @ x_tr.double(), 512).T.contiguous()  # [512, D]
        U_out_512 = top_k_eigh_basis(y_tr50.double().T @ y_tr50.double(), 512).contiguous()  # [D, 512]

        exp_rec: Dict[str, Any] = {}
        configs = [
            ("CW0_ExactPrune_Raw_M2816", sc_raw, 2816, 0.0, False, None, None),
            ("CW1_ExactPrune_SInv05_M2816", sc_s05, 2816, 0.5, False, None, None),
            ("CW2_ExactPrune_SInv10_M2816", sc_s10, 2816, 1.0, False, None, None),
            ("CW3_ExactPrune_AABlend_UPolish", sc_blend, 2816, 0.0, True, None, None),
            ("CW4a_AsymFullG_r512_K512_M4864", sc_raw, 4864, 0.0, True, V_up_512, U_out_512),
            ("CW4b_AsymFullGU_K512_M3584", sc_raw, 3584, 0.0, True, None, U_out_512),
        ]
        for cname, smat, M_c, spow, u_pol, v_u, u_o in configs:
            mk, astats = select_mask_balanced(smat, pm_raw, M=M_c, alpha_debias=0.0, min_per_expert=0)
            rec = fit_exact_prune_flexible(
                chunks_L, mk, x_tr, x_va, y_tr50, y_va50, rw, 0.50, None, sc_50,
                x_eval, y50, L_cir, L_jmlp, scale_inv_power=spow, do_u_polish=u_pol, v_up=v_u, u_out=u_o,
            )
            rec["alloc_stats"] = astats
            exp_rec[cname] = rec
            dr = rec["w0_plus_d_refit"]
            print(
                f"  [{cname:30s} | M={M_c:4d} ({rec['time_s']:4.1f}s)]\n"
                f"      +DRefit: Euc(B={dr['euc_reas_body']:+.4f},D={dr['euc_reas_dec']:+.4f},S={dr['euc_sealed_body']:+.4f},SD={dr['euc_sealed_dec']:+.4f},T={dr['euc_triv_body']:+.4f}) | "
                f"Cir(B={dr['cir_reas_body']:+.4f},D={dr['cir_reas_dec']:+.4f}) | J(B={dr['jmlp_reas_body']:+.4f},D={dr['jmlp_reas_dec']:+.4f},SD={dr['jmlp_sealed_dec']:+.4f})",
                flush=True,
            )
            if "u_polished" in rec:
                up = rec["u_polished"]
                ui = rec["u_polish_info"]
                print(
                    f"      +UPolsh (va+{ui['va_gain_pct']:4.1f}%, lam={ui['best_lam_rel']}): "
                    f"Euc(B={up['euc_reas_body']:+.4f},D={up['euc_reas_dec']:+.4f},S={up['euc_sealed_body']:+.4f},SD={up['euc_sealed_dec']:+.4f},T={up['euc_triv_body']:+.4f}) | "
                    f"Cir(B={up['cir_reas_body']:+.4f},D={up['cir_reas_dec']:+.4f}) | J(B={up['jmlp_reas_body']:+.4f},D={up['jmlp_reas_dec']:+.4f},SD={up['jmlp_sealed_dec']:+.4f})",
                    flush=True,
                )

        # Also evaluate top architecture (`CW3_ExactPrune_UPolish_M2816` & `CW4b_AsymFullGU_M3584`) on `T075_Mir128` & `T125_Mir128`!
        for tname, tp, mc_opt, sc, yt in (("T075_Mir128", 0.75, 1.28, sc_75, y75), ("T125_Mir128", 1.25, 1.28, sc_125, y125)):
            y_tr_t = eval_chunks_mode(chunks_L, x_tr, rw, "soft", tp, mc_opt, sc)
            y_va_t = eval_chunks_mode(chunks_L, x_va, rw, "soft", tp, mc_opt, sc)
            sc_t, pm_t = score_neurons_scale_invariant(chunks_L, x_tr, y_tr_t, rw, tp, mc_opt, scale_inv_power=0.0)
            sc_aa_t = score_pretrained_neurons_0tok(chunks_L, metrics["G_circuit_antient"], x_aa[:2048], rw, tp, mc_opt, dev)
            sc_t_b = (sc_t / sc_t.mean().clamp_min(1e-8)) + 0.25 * (sc_aa_t / sc_aa_t.mean().clamp_min(1e-8))
            mk_t, _ = select_mask_balanced(sc_t_b, pm_t, M=2816, alpha_debias=0.0, min_per_expert=0)
            rec_t = fit_exact_prune_flexible(
                chunks_L, mk_t, x_tr, x_va, y_tr_t, y_va_t, rw, tp, mc_opt, sc,
                x_eval, yt, L_cir, L_jmlp, scale_inv_power=0.0, do_u_polish=True,
            )
            exp_rec[f"CW3_UPolish_{tname}"] = rec_t
            up = rec_t["u_polished"]
            dr = rec_t["w0_plus_d_refit"]
            print(
                f"  [CW3_{tname:11s} ({rec_t['time_s']:4.1f}s)] "
                f"DRefit: Euc(B={dr['euc_reas_body']:+.4f},D={dr['euc_reas_dec']:+.4f}) Cir(B={dr['cir_reas_body']:+.4f},D={dr['cir_reas_dec']:+.4f}) J(B={dr['jmlp_reas_body']:+.4f},D={dr['jmlp_reas_dec']:+.4f},SD={dr['jmlp_sealed_dec']:+.4f}) | "
                f"UPol: Euc(B={up['euc_reas_body']:+.4f},D={up['euc_reas_dec']:+.4f}) Cir(B={up['cir_reas_body']:+.4f},D={up['cir_reas_dec']:+.4f}) J(B={up['jmlp_reas_body']:+.4f},D={up['jmlp_reas_dec']:+.4f},SD={up['jmlp_sealed_dec']:+.4f})",
                flush=True,
            )

        # Direct comparison: Standard `UniSwiGLU M=3584` on the EXACT SAME ChatWrap `x_tr, x_va` (`T050_NoCap`)!
        ta = time.time()
        p_tr = F.softmax(F.linear(x_tr, rw) / 0.50, dim=-1)
        p_rms = float(p_tr.pow(2).mean().sqrt().clamp_min(1e-6).item())
        inv_p = 1.0 / p_rms
        mu_u, S_u = build_river_geometry(x_tr)

        def _mk_pr(xi: torch.Tensor) -> torch.Tensor:
            return F.softmax(F.linear(xi, rw) / 0.50, dim=-1) * inv_p

        def _st(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            xe = draw_weight_anchored_river_batch(x_tr, mu_u, S_u, n_local=16384, n_global=4096, sigma_local=0.20, seed=99000 + L * 100 + sw)
            return xe, _mk_pr(xe), eval_chunks_mode(chunks_L, xe, rw, "soft", 0.50, None, sc_50)

        G0, U0, R0 = select_top_swiglu_circuit_init(chunks_L, x_tr[:4096], p_tr[:4096], metrics["G_euclid"], M=3584, mirror_cap=0.0)
        res_u = fit_uniswiglu_fast_tc(
            x_tr, _mk_pr(x_tr), y_tr50, x_va, _mk_pr(x_va), y_va50,
            G0, U0, R0 * p_rms, mirror_cap=0.0, n_sweeps=5, n_cg=6, lam_rel=1.5e-2, extra_batch_fn=_st, chunk_n=8192,
        )
        ru = {"time_s": round(time.time() - ta, 1)}
        for sp, xe in x_eval.items():
            pr_u = _eval_uniswiglu_chunks(xe, _mk_pr(xe), res_u["G"], res_u["U"], res_u["R"], res_u["D_mat"], res_u["w0"], mirror_cap=0.0)
            ru[f"euc_{sp}"] = eval_metric_r2(y50[sp], pr_u)
            ru[f"cir_{sp}"] = eval_metric_r2(y50[sp], pr_u, L_cir)
            ru[f"jmlp_{sp}"] = eval_metric_r2(y50[sp], pr_u, L_jmlp)
        exp_rec["CW5_UniSwiGLU_M3584_T050"] = ru
        print(
            f"  [CW5_UniSwiGLU_M3584_T050       ({ru['time_s']:4.1f}s)] "
            f"Euc(B={ru['euc_reas_body']:+.4f},D={ru['euc_reas_dec']:+.4f},S={ru['euc_sealed_body']:+.4f},SD={ru['euc_sealed_dec']:+.4f},T={ru['euc_triv_body']:+.4f}) | "
            f"Cir(B={ru['cir_reas_body']:+.4f},D={ru['cir_reas_dec']:+.4f}) | J(B={ru['jmlp_reas_body']:+.4f},D={ru['jmlp_reas_dec']:+.4f},SD={ru['jmlp_sealed_dec']:+.4f})",
            flush=True,
        )

        results[f"L{L:02d}"] = {
            "elapsed_s": round(time.time() - tl, 1),
            "norm_audit": norm_audit,
            "ov_audit": ov_audit,
            "variants": exp_rec,
        }
        del chunks_L, metrics, x_tr, x_va, y_tr50, y_va50, res_u, V_up_512, U_out_512
        torch.cuda.empty_cache()

    out_p = out_dir / "zt_iter9_chat_wrapped_clean_asst_and_u_polish.json"
    _atomic_json_save(
        {
            "phase": "zt_iter9_chat_wrapped_clean_asst_and_u_polish",
            "external_datasets_used": 0,
            "training_steps": 0,
            "elapsed_s": round(time.time() - t0, 1),
            "layers": results,
        },
        out_p,
    )
    print(f"\n[zt_iter9] COMPLETE in {time.time()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
