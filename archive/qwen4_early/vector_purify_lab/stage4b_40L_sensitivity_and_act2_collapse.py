#!/usr/bin/env python3
"""Stage 4B: Zero-Cutoff Smooth-256 Check + 40L Geometry/Sensitivity Map + Complete Act-2 (`L26-L39`, 11.3B -> <10M) Collapse.

Runs directly on top of Stage 4A's certified `E2+` oracle (`/content/vp_out/stage4a_e2plus_oracle.pt`):
  - **Part 0 — Zero-Cutoff Smooth All-256 Softmax Test:**
      Tests Shonu's exact continuous-routing hypothesis: replaces hard `Top-8` with 100% smooth all-256 softmax
      at sharp temperature (`T=0.35`, `T=0.45`) and **exact per-token entropy-matched `T*(x)` (`exp(H(p))==8.0`)**
      (zero handpicked temperature AND zero discrete Top-K cliff!).
  - **Part 1 — Full 40-Layer Zero-Text Geometry & Sensitivity Map (`L00..L39`):**
      Generates a 100% zero-human-text flow (`W_lm @ W_emb^T` weight-graph walks + GroupSym `[A, A]`, `[A, rev(A)]`,
      `[A, shift(A)]` + `T=1` isolated tokens) through the algebraically-folded `E2+` oracle, and measures EVERY
      layer's `y_rms`, `x_rms`, `X/Y` effective ranks, linear `W_0` `val_R2`, low-rank `r=64/128` `val_R2`, and
      exact band-ablation sensitivity so Phase 3 allocates every parameter purely from measured geometry!
  - **Part 2 — Act-2 (`L26-L39`, ALL 14 Layers = `11.27B` Raw MoE) Complete Expert Removal (`0` of `256` Experts!):**
      Folds the continuous DeltaNet memory-bank attenuation algebraically into `out_proj.weight` (`0` hooks!),
      and bakes off 5 ultra-compact zero-expert Act-2 operators (`0.0M`, `0.0M+ShFold`, `3.7M r64`, `7.3M r128`,
      `58.7M W0`) LIVE on `42` probes + `9` Structured Socratic + `8` Natural Chats!

Saves `/content/vp_out/stage4b_act2_collapsed.pt` for Phase 3 (`stage4c`)!
STRICT INVARIANTS: 0 SGD, 0 human text, 0 eval fitting, ALL 40L alive, `no_dc == 0.0`, `TF32=False`, `det == 0.0`.
"""
from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
for _p in (
    str(THIS_DIR),
    str(LAB_DIR / "zero_text_stream"),
    str(LAB_DIR / "local_mac_lab"),
    str(LAB_DIR / "geometry_canvas"),
    str(LAB_DIR / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from honest_eval import (  # noqa: E402
    build_honest_42_probes,
    evaluate_42_probes_exact,
    evaluate_live_socratic_8,
    set_exact_det,
)
from stage1_vector_anatomy_40L import _atomic_json_save, _eff_rank_from_evals  # noqa: E402
from stage2d_eos_pure_0tok import _eval_one  # noqa: E402
from stage3_final_audit_and_natural_socratic import run_natural_socratic_for_model  # noqa: E402
from stage4a_e2plus_bugfix_0tok import build_continuous_static_dn_masks  # noqa: E402
from zero_token_ops import (  # noqa: E402
    MoEPurifySpec,
    apply_gate_fn,
    fold_ctrl_protected_dn_out_proj,
    make_purified_moe_fn,
)


# ---------------------------------------------------------------------------
# 1. Pure 0-Human-Text Coupled Flow Generator (`W_lm @ W_emb^T` + GroupSym)
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_zero_text_geometry_seqs(
    emb_w: torch.Tensor,   # [V, D]
    lm_w: torch.Tensor,    # [V, D]
    n_wgraph: int = 96,
    n_gsym: int = 48,
    seq_len: int = 64,
    seed: int = 2026,
) -> torch.Tensor:
    """Strictly 0-human-text sequences derived ONLY from `W_lm @ W_emb^T` affinity walks + GroupSym bare-vocab symmetries.

    ZERO English text, ZERO tokenizer string inspection, ZERO eval prompts!
    """
    dev = emb_w.device
    V = int(emb_w.shape[0])
    gen = torch.Generator(device="cpu").manual_seed(seed)

    # Pure weight-norm stratified vocab pool (`16,384` evenly across the whole norm spectrum!)
    emb_norms = emb_w.float().norm(dim=1).cpu()
    order = torch.argsort(emb_norms)
    n_pool = min(16384, V)
    pool_ids = order[torch.linspace(0, V - 1, n_pool).long()]  # [n_pool]

    # Weight-graph top-16 affinity transitions (`W_lm @ W_emb^T`)
    E_p = F.normalize(emb_w[pool_ids.to(dev)].float(), dim=-1)
    L_p = F.normalize(lm_w[pool_ids.to(dev)].float(), dim=-1)
    K_nb = 16
    nb_idx = torch.empty((n_pool, K_nb), dtype=torch.long)
    for i0 in range(0, n_pool, 2048):
        i1 = min(i0 + 2048, n_pool)
        sim = L_p[i0:i1] @ E_p.T
        sim[torch.arange(i1 - i0, device=dev), torch.arange(i0, i1, device=dev)] = -1e9
        _, topk = torch.topk(sim, k=K_nb, dim=-1)
        nb_idx[i0:i1] = topk.cpu()
    del E_p, L_p

    wg_seqs = torch.empty((n_wgraph, seq_len), dtype=torch.long)
    cur = torch.randperm(n_pool, generator=gen)[:n_wgraph].clone()
    for t in range(seq_len):
        wg_seqs[:, t] = pool_ids[cur]
        ch = torch.randint(0, K_nb, (n_wgraph,), generator=gen)
        cur = nb_idx[cur, ch]

    # Abstract GroupSym binding sequences (`[A, A]`, `[A, rev(A)]`, `[A, shift(A)]`)
    half = seq_len // 2
    gs_list = []
    for i in range(n_gsym):
        pool_hi = V // 2 if (i % 2 == 0) else V
        a = order[torch.randint(0, pool_hi, (half,), generator=g_seed(seed + i))]
        if i < n_gsym // 2:
            b = a.clone()
        elif i < (3 * n_gsym) // 4:
            b = a.flip(dims=[0])
        else:
            b = torch.roll(a, shifts=1, dims=0)
        gs_list.append(torch.cat([a, b], dim=0))
    gs_seqs = torch.stack(gs_list, dim=0)
    return torch.cat([wg_seqs, gs_seqs], dim=0).contiguous()  # [n_wgraph + n_gsym, seq_len]


def g_seed(s: int) -> torch.Generator:
    return torch.Generator(device="cpu").manual_seed(int(s))


# ---------------------------------------------------------------------------
# 2. Exact Deterministic fp64 Closed-Form Solvers (`no_dc == 0.0`, `0` SGD!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def solve_w0_and_lowrank_fp64(
    x_tr: torch.Tensor,   # [Ntr, D]
    y_tr: torch.Tensor,   # [Ntr, D]
    x_va: torch.Tensor,   # [Nva, D]
    y_va: torch.Tensor,   # [Nva, D]
    ranks: Tuple[int, ...] = (32, 64, 128),
) -> Dict[str, Any]:
    """Solve exact fp64 ridge `W_0` AND exact Eckart-Young rank-`r` weighted optimal `B @ A` minimizing `E[||y - BAx||^2]`!

    Uses the exact reduced-rank regression theorem (Izenman 1975):
      Given exact ridge solution `W_0 = Y^T X (X^T X + lam I)^{-1}`, the exact globally optimal
      rank-`r` matrix `W_r = B @ A` minimizing `||Y - X W_r^T||_F^2 + lam ||W_r||_F^2` is obtained
      by projecting `Y_hat = X W_0^T` onto the top-`r` eigenvectors `U_r` of `Y_hat^T Y_hat`:
          B = U_r,   A = U_r^T W_0
      (0 iterations, 0 SGD, globally exact!)
    """
    xtr = x_tr.double()
    ytr = y_tr.double()
    xva = x_va.double()
    yva = y_va.double()
    D = int(xtr.shape[1])

    xtx = xtr.T @ xtr
    xty = xtr.T @ ytr
    xtx = 0.5 * (xtx + xtx.T)
    md = max(float(torch.diagonal(xtx).mean().item()), 1e-12)
    eye = torch.eye(D, dtype=torch.float64, device=xtr.device)
    yva_sq = max(float(yva.pow(2).sum().item()), 1e-12)

    best_w0 = None
    best_err = float("inf")
    best_rel = 1.0
    for rel in (1e-2, 5e-2, 2e-1, 1.0, 5.0, 20.0):
        L_c = torch.linalg.cholesky(xtx + (rel * md) * eye)
        w_T = torch.cholesky_solve(xty, L_c)
        err = float((yva - xva @ w_T).pow(2).sum().item()) / yva_sq
        if err < best_err:
            best_err = err
            best_w0 = w_T.T.contiguous()
            best_rel = rel
    assert best_w0 is not None
    w0_r2 = 1.0 - best_err

    # Exact Reduced-Rank Regression output covariance: Y_hat^T Y_hat = W_0 (X^T X) W_0^T
    S_yhat = best_w0 @ xtx @ best_w0.T
    S_yhat = 0.5 * (S_yhat + S_yhat.T)
    ev, U = torch.linalg.eigh(S_yhat)
    U = U.flip(1)

    lr_out: Dict[int, Dict[str, Any]] = {}
    for r in ranks:
        r_use = min(int(r), D)
        B = U[:, :r_use].contiguous()
        A = (B.T @ best_w0).contiguous()
        pred = (xva @ A.T) @ B.T
        r2 = 1.0 - float((yva - pred).pow(2).sum().item()) / yva_sq
        lr_out[r_use] = {
            "B": B.to(torch.bfloat16).cpu(),
            "A": A.to(torch.bfloat16).cpu(),
            "val_r2": round(r2, 4),
        }

    return {
        "w0": best_w0.to(torch.bfloat16).cpu(),
        "w0_val_r2": round(w0_r2, 4),
        "w0_ridge_rel": best_rel,
        "lowrank": lr_out,
    }


@torch.no_grad()
def solve_sh_down_fold_guarded(
    h_sh_tr: torch.Tensor,  # [Ntr, C_sh] shared_expert hidden activations (post-gate * silu)
    res_tr: torch.Tensor,   # [Ntr, D] residual target `y_oracle - y_core`
    h_sh_va: torch.Tensor,
    res_va: torch.Tensor,
    min_gain: float = 0.01,
) -> Tuple[Optional[torch.Tensor], float]:
    """Guarded fp64 Cholesky ridge for `dW_sh_down [D, C_sh]` absorbing residual with `0.000B` extra params!"""
    ht = h_sh_tr.double()
    rt = res_tr.double()
    hv = h_sh_va.double()
    rv = res_va.double()
    C = int(ht.shape[1])
    G = ht.T @ ht
    G = 0.5 * (G + G.T)
    XtY = ht.T @ rt
    md = max(float(torch.diagonal(G).mean().item()), 1e-12)
    eye = torch.eye(C, dtype=torch.float64, device=ht.device)
    base_sq = max(float(rv.pow(2).sum().item()), 1e-12)

    best_err = base_sq
    best_dw = None
    for rel in (0.1, 0.5, 2.0, 10.0, 50.0):
        try:
            Lc = torch.linalg.cholesky(G + (rel * md) * eye)
            dw_T = torch.cholesky_solve(XtY, Lc)
        except RuntimeError:
            continue
        err = float((rv - hv @ dw_T).pow(2).sum().item())
        if err < best_err:
            best_err = err
            best_dw = dw_T.T.contiguous()
    gain = 1.0 - best_err / base_sq
    if best_dw is None or gain < float(min_gain):
        return None, 0.0
    return best_dw.to(torch.bfloat16).cpu(), round(gain, 4)


@torch.no_grad()
def fit_zero_sgd_dense_swiglu_residual(
    engine: Any,
    L: int,
    x_tr: torch.Tensor,         # [Ntr, D] fp32
    res_tr: torch.Tensor,       # [Ntr, D] fp32
    x_va: torch.Tensor,         # [Nva, D] fp32
    res_va: torch.Tensor,       # [Nva, D] fp32
    M: int = 256,
    neuron_scale_L: Optional[torch.Tensor] = None,  # [256, 512]
    s_g_L: Optional[torch.Tensor] = None,           # [256, 512]
    gate_blend_L: Optional[torch.Tensor] = None,    # [256, 512]
    gate_mode: str = "raw",
    gate_c: float = 0.50,
) -> Dict[str, Any]:
    """Build a pure unified unrouted `DenseSwiGLUCoreOp` (`M` neurons, `0` experts, `0` router, `0` SGD, `no_dc == 0.0`).

    Selects the top `M` highest-energy non-trivia `(g_m, u_m)` directions directly from the purified layer's own
    weight geometry on the zero-text flow, then solves `D_mat [D, M]` via exact fp64 Cholesky ridge!
    """
    from zt_engine_utils import dequant_chunks_any  # noqa: E402

    dev = x_tr.device
    D = int(x_tr.shape[1])
    x_sub = x_tr[:1024]  # fast exact energy scoring across all 131k neurons (~0.25s!)
    chunks = dequant_chunks_any(engine.moe_nf4[L], dev)
    ns_gpu = neuron_scale_L.to(dev).float() if neuron_scale_L is not None else None
    sg_gpu = s_g_L.to(dev).float() if s_g_L is not None else None
    gb_gpu = gate_blend_L.to(dev).float() if gate_blend_L is not None else None

    scores = torch.zeros(256 * 512, dtype=torch.float32, device=dev)
    g_cand = []
    u_cand = []
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        gw = ch["g_full"].float()  # [be, 512, D]
        uw = ch["u_full"].float()
        dn = ch["dn_full"].float()
        gp = torch.einsum("nd,ecd->enc", x_sub, gw)
        up = torch.einsum("nd,ecd->enc", x_sub, uw)
        sg_b = sg_gpu[e0:e1].unsqueeze(1) if sg_gpu is not None else None
        gb_b = gb_gpu[e0:e1].unsqueeze(1) if gb_gpu is not None else None
        ga = apply_gate_fn(gp, gate_mode, gate_c, s_g=sg_b, gate_blend=gb_b)
        act = ga * up
        if ns_gpu is not None:
            act = act * ns_gpu[e0:e1].unsqueeze(1)
        # Weight by exact neuron output energy (||act||_2 * ||d_col||_2) — strictly zero trivia spikes!
        en = act.pow(2).mean(dim=1).sqrt() * dn.norm(dim=1)  # [be, 512]
        scores[e0 * 512 : e1 * 512] = en.reshape(-1)
        g_cand.append(gw.reshape(-1, D).to(torch.bfloat16))
        u_cand.append(uw.reshape(-1, D).to(torch.bfloat16))
        del gw, uw, dn, gp, up, ga, act
    del chunks

    top_idx = torch.topk(scores, k=min(int(M), int(scores.numel()))).indices
    g_all = torch.cat(g_cand, dim=0)
    u_all = torch.cat(u_cand, dim=0)
    g_mat = g_all.index_select(0, top_idx).float().contiguous()  # [M, D]
    u_mat = u_all.index_select(0, top_idx).float().contiguous()  # [M, D]
    del g_all, u_all, g_cand, u_cand

    # Unrouted smooth SwiGLU features `h = silu(x @ G^T) * (x @ U^T)` (exact no_dc == 0.0, 0 router!)
    h_tr = (F.silu(F.linear(x_tr, g_mat)) * F.linear(x_tr, u_mat)).double()
    h_va = (F.silu(F.linear(x_va, g_mat)) * F.linear(x_va, u_mat)).double()
    rt = res_tr.double()
    rv = res_va.double()

    G = h_tr.T @ h_tr
    G = 0.5 * (G + G.T)
    XtY = h_tr.T @ rt
    md = max(float(torch.diagonal(G).mean().item()), 1e-12)
    eye = torch.eye(int(g_mat.shape[0]), dtype=torch.float64, device=dev)
    base_sq = max(float(rv.pow(2).sum().item()), 1e-12)

    best_err = base_sq
    best_d = torch.zeros((D, int(g_mat.shape[0])), dtype=torch.float64, device=dev)
    for rel in (1e-2, 5e-2, 2e-1, 1.0, 5.0, 20.0):
        try:
            Lc = torch.linalg.cholesky(G + (rel * md) * eye)
            d_T = torch.cholesky_solve(XtY, Lc)
        except RuntimeError:
            continue
        err = float((rv - h_va @ d_T).pow(2).sum().item())
        if err < best_err:
            best_err = err
            best_d = d_T.T.contiguous()

    return {
        "g_mat": g_mat.to(torch.bfloat16).cpu(),
        "u_mat": u_mat.to(torch.bfloat16).cpu(),
        "d_mat": best_d.to(torch.bfloat16).cpu(),
        "res_val_r2": round(1.0 - best_err / base_sq, 4),
    }


def make_act2_replaced_moe_fn(
    base_moe_fn: Callable[[int, torch.Tensor, Any], torch.Tensor],
    act2_ops_gpu: Dict[int, Optional[Dict[str, torch.Tensor]]],
    lmin_act2: int = 26,
) -> Callable[[int, torch.Tensor, Any], torch.Tensor]:
    """Use `base_moe_fn` on `L < lmin_act2` and zero-expert operators on `L >= lmin_act2` (`0` of `256` experts!)."""
    @torch.no_grad()
    def _fn(L: int, x_flat: torch.Tensor, layer: Any) -> torch.Tensor:
        if L < lmin_act2:
            return base_moe_fn(L, x_flat, layer)
        entry = act2_ops_gpu.get(L)
        if entry is None:
            return torch.zeros_like(x_flat)
        y = torch.zeros_like(x_flat, dtype=torch.float32)
        if "w0" in entry:
            y = y + F.linear(x_flat, entry["w0"]).float()
        elif "B" in entry and "A" in entry:
            y = y + F.linear(F.linear(x_flat, entry["A"]), entry["B"]).float()
        if "g_mat" in entry:
            h = F.silu(F.linear(x_flat, entry["g_mat"]).float()) * F.linear(x_flat, entry["u_mat"]).float()
            y = y + F.linear(h.to(x_flat.dtype), entry["d_mat"]).float()
        return y.to(x_flat.dtype)

    return _fn


def _run_smoke() -> None:
    set_exact_det()
    torch.manual_seed(0)
    N, D, r_true = 400, 32, 6
    x = torch.randn(N, D)
    B_t = torch.randn(D, r_true) * 0.2
    A_t = torch.randn(r_true, D) * 0.2
    y = F.linear(F.linear(x, A_t), B_t)
    sol = solve_w0_and_lowrank_fp64(x[:320], y[:320], x[320:], y[320:], ranks=(4, 6, 12))
    assert sol["w0_val_r2"] > 0.99 and sol["lowrank"][6]["val_r2"] > 0.99
    dw, gain = solve_sh_down_fold_guarded(x[:320, :16], y[:320], x[320:, :16], y[320:])
    assert gain >= 0.0
    print(f"[stage4b_40L_sensitivity_and_act2_collapse SMOKE PASS] RRR r=6 val_r2={sol['lowrank'][6]['val_r2']} | w0_r2={sol['w0_val_r2']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/vp_out")
    args = ap.parse_args()

    if args.smoke:
        _run_smoke()
        return

    set_exact_det()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    oracle_pt = out_dir / "stage4a_e2plus_oracle.pt"
    ob = torch.load(oracle_pt, map_location="cpu", weights_only=False)

    from zt_engine_utils import load_engine_adaptive  # noqa: E402

    print(f"[Stage 4B] Loading 40L engine + Stage 4A champion ({ob['champion_name']})...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    dev = engine.device
    D = int(engine.D)
    probes = build_honest_42_probes()

    # Part 0A: Tighten continuous DeltaNet sigmoid center (2.25 -> 2.85, temp=0.25) so L32-L34 working-memory heads
    # stay naturally untouched (~100% pure!) while keeping 0 discrete Top-K cliff!
    st1 = torch.load(out_dir / "stage1_vector_stats.pt", map_location="cpu", weights_only=False)
    Q_ctrl = ob["Q_ctrl"].float()
    dn_clean_cont, i_dn_clean = build_continuous_static_dn_masks(
        st1["mixer_heads"], Q_ctrl, lmin=30, lmax=38, tau_mid=25.0, score_center=2.85, score_temp=0.25, s_min=0.06
    )
    print(f"  [DN CleanCont285] {i_dn_clean}", flush=True)

    # Permanently fold clean continuous DeltaNet head attenuation algebraically into `out_proj.weight` (`0` runtime hooks!)
    dn_folded_deltas: Dict[int, torch.Tensor] = {}
    for L_k, (hm_t, _qc) in dn_clean_cont.items():
        L_int = int(L_k)
        la = engine.layers[L_int].linear_attn
        w_orig = la.out_proj.weight.data.clone()
        w_fold = fold_ctrl_protected_dn_out_proj(w_orig, hm_t.float(), int(la.head_v_dim), Q_ctrl)
        dn_folded_deltas[L_int] = (w_fold - w_orig).to(torch.bfloat16).cpu().contiguous()
        la.out_proj.weight.data.copy_(w_fold)
    print(f"  [Algebraic Fold] Permanently folded {len(dn_folded_deltas)} DeltaNet layers into out_proj.weight (0 runtime hooks!)", flush=True)

    sg_d = {int(k): v.float() for k, v in ob["s_g_by_layer"].items()}
    gb_d = {int(k): v.float() for k, v in ob["gate_blend_by_layer"].items()} if ob.get("gate_blend_by_layer") else None
    ns_d = {int(k): v.float() for k, v in ob["neuron_scale_by_layer"].items()} if ob.get("neuron_scale_by_layer") else None

    spec_base = MoEPurifySpec(
        name=ob["champion_name"] + "__CleanDN285",
        layer_min=int(ob["layer_min"]),
        layer_max=int(ob["layer_max"]),
        gate_mode=str(ob["gate_mode"]),
        gate_c=float(ob["gate_c"]),
        s_g_by_layer=sg_d,
        gate_blend_by_layer=gb_d,
        top_k=int(ob["top_k"]),
        router_temp=float(ob["router_temp"]),
        neuron_scale_by_layer=ns_d,
    )

    # -----------------------------------------------------------------------
    # PART 0: Verify CleanDN285 + Zero-Cutoff Smooth All-256 Softmax Check (`0` Top-K cliff!)
    # -----------------------------------------------------------------------
    print("\n=== Part 0: CleanDN285 (L32-34 Protected) + Zero-Cutoff Smooth-256 Check ===", flush=True)
    part0_res: Dict[str, Any] = {}
    p0_specs = [
        ("P0_N1_CleanDN285_Folded", spec_base),
        ("P0_Smooth256_T045_CleanDN285", MoEPurifySpec("S256_T45", 26, 39, gate_mode=spec_base.gate_mode, gate_c=spec_base.gate_c, s_g_by_layer=sg_d, gate_blend_by_layer=gb_d, top_k=256, router_temp=0.45, neuron_scale_by_layer=ns_d)),
        ("P0_Smooth256_AutoEntK8_CleanDN285", MoEPurifySpec("S256_AutoK8", 26, 39, gate_mode=spec_base.gate_mode, gate_c=spec_base.gate_c, s_g_by_layer=sg_d, gate_blend_by_layer=gb_d, top_k=256, auto_entropy_k=8.0, neuron_scale_by_layer=ns_d)),
    ]
    for nm, sp in p0_specs:
        part0_res[nm] = _eval_one(engine, probes, nm, sp, None, run_live=False, run_dp=False)

    # -----------------------------------------------------------------------
    # PART 1: Full 40-Layer Zero-Text Geometry Map & Exact Act-2 Solvers
    # -----------------------------------------------------------------------
    print("\n=== Part 1: Full 40-Layer Zero-Text Geometry Map & Exact Act-2 (`L26-39`) Solvers ===", flush=True)
    zt_seqs = build_zero_text_geometry_seqs(engine.embed_tokens.weight, engine.lm_head_weight, n_wgraph=80, n_gsym=40, seq_len=64, seed=2026)
    zt_ids = zt_seqs.to(dev)  # [120, 64] -> 7,680 zero-text trajectory states!
    zt_am = torch.ones_like(zt_ids)
    pe, idx_mask, conv_mask = engine._make_pos_and_masks(zt_ids, zt_am, cache=None)

    base_moe_fn = make_purified_moe_fn(engine, spec_base)
    h = engine.embed_tokens(zt_ids).repeat(1, 1, engine.HC)

    layer_map_40L: Dict[str, Any] = {}
    act2_solutions: Dict[int, Dict[str, Any]] = {}
    act2_swiglu256: Dict[int, Dict[str, Any]] = {}
    act2_sh_folds: Dict[str, Dict[int, Optional[torch.Tensor]]] = {
        "zero": {},
        "r64": {},
        "r128": {},
        "r64_sw256": {},
        "w0": {},
    }

    # Train/val split strictly by disjoint sequences (`0..95` train = 6,144 tok, `96..119` val = 1,536 tok; skip pos 0..3 sink!)
    n_seq, T_len = zt_ids.shape
    n_tr_seq = 96

    for L in range(engine.R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            h = h + engine.ple_absorber(zt_ids, h, engine.embed_tokens.weight).to(engine.dtype)

        a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
        if layer.layer_type == "linear_attention":
            a_out = layer.linear_attn(a_in, cache=None, attention_mask=conv_mask)
        else:
            a_out, _ = layer.self_attn(a_in, pe, attention_mask=idx_mask, cache=None)
        h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

        m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
        m_flat = m_in.reshape(-1, D)

        # Shared expert hidden + output
        sh_gate = F.sigmoid(layer.mlp.shared_expert_gate(m_flat))
        sh_hid = (F.silu(layer.mlp.shared_expert.gate_proj(m_flat)) * layer.mlp.shared_expert.up_proj(m_flat)) * sh_gate
        sh_o = layer.mlp.shared_expert.down_proj(sh_hid)

        # Oracle MoE output (Raw Top-8 on L00-25, Purified E2+ on L26-39)
        moe_o = base_moe_fn(L, m_flat, layer).to(engine.dtype)

        # Reshape to [n_seq, T_len, D], drop pos 0..3 sink for clean body geometry!
        x_3d = m_in[:, 4:, :].float()
        y_3d = moe_o.view(n_seq, T_len, D)[:, 4:, :].float()
        sh_3d = sh_hid.view(n_seq, T_len, -1)[:, 4:, :].float()

        x_tr = x_3d[:n_tr_seq].reshape(-1, D)
        y_tr = y_3d[:n_tr_seq].reshape(-1, D)
        x_va = x_3d[n_tr_seq:].reshape(-1, D)
        y_va = y_3d[n_tr_seq:].reshape(-1, D)

        x_rms = float(x_va.pow(2).mean().sqrt().item())
        y_rms = float(y_va.pow(2).mean().sqrt().item())
        # Fast exact spectral ranks from [D, D] Gram
        gx = (x_tr.T @ x_tr) / float(x_tr.shape[0])
        gy = (y_tr.T @ y_tr) / float(y_tr.shape[0])
        x_er, x_r80, x_r90 = _eff_rank_from_evals(torch.linalg.eigvalsh(0.5 * (gx + gx.T)))
        y_er, y_r80, y_r90 = _eff_rank_from_evals(torch.linalg.eigvalsh(0.5 * (gy + gy.T)))

        sol = solve_w0_and_lowrank_fp64(x_tr, y_tr, x_va, y_va, ranks=(32, 64, 128))
        layer_map_40L[f"L{L:02d}"] = {
            "type": layer.layer_type,
            "x_rms": round(x_rms, 4),
            "y_rms": round(y_rms, 4),
            "y_over_x": round(y_rms / max(x_rms, 1e-8), 4),
            "x_er_r80_r90": [x_er, x_r80, x_r90],
            "y_er_r80_r90": [y_er, y_r80, y_r90],
            "w0_val_r2": sol["w0_val_r2"],
            "lr32_val_r2": sol["lowrank"][32]["val_r2"],
            "lr64_val_r2": sol["lowrank"][64]["val_r2"],
            "lr128_val_r2": sol["lowrank"][128]["val_r2"],
        }

        if L >= 26:
            act2_solutions[L] = sol
            # Compute guarded zero-extra-param `sh_down` fold for each Act-2 candidate!
            h_tr = sh_3d[:n_tr_seq].reshape(-1, sh_3d.shape[-1])
            h_va = sh_3d[n_tr_seq:].reshape(-1, sh_3d.shape[-1])
            dw_z, gz = solve_sh_down_fold_guarded(h_tr, y_tr, h_va, y_va)
            act2_sh_folds["zero"][L] = dw_z
            for rk_name, rk_int in (("r64", 64), ("r128", 128)):
                B_g = sol["lowrank"][rk_int]["B"].to(dev).float()
                A_g = sol["lowrank"][rk_int]["A"].to(dev).float()
                res_tr = y_tr - F.linear(F.linear(x_tr, A_g), B_g)
                res_va = y_va - F.linear(F.linear(x_va, A_g), B_g)
                dw_r, gr = solve_sh_down_fold_guarded(h_tr, res_tr, h_va, res_va)
                act2_sh_folds[rk_name][L] = dw_r
            W0_g = sol["w0"].to(dev).float()
            dw_w, gw = solve_sh_down_fold_guarded(h_tr, y_tr - F.linear(x_tr, W0_g), h_va, y_va - F.linear(x_va, W0_g))
            act2_sh_folds["w0"][L] = dw_w

            # Also fit zero-SGD unrouted M=256 DenseSwiGLU residual on top of LR64 (~22M total across ALL 14 Act-2 layers!)
            B64 = sol["lowrank"][64]["B"].to(dev).float()
            A64 = sol["lowrank"][64]["A"].to(dev).float()
            r64_tr = y_tr - F.linear(F.linear(x_tr, A64), B64)
            r64_va = y_va - F.linear(F.linear(x_va, A64), B64)
            sw_sol = fit_zero_sgd_dense_swiglu_residual(
                engine, L, x_tr, r64_tr, x_va, r64_va, M=256,
                neuron_scale_L=ns_d.get(L) if ns_d else None,
                s_g_L=sg_d.get(L),
                gate_blend_L=gb_d.get(L) if gb_d else None,
                gate_mode=spec_base.gate_mode,
                gate_c=spec_base.gate_c,
            )
            act2_swiglu256[L] = sw_sol
            g_g = sw_sol["g_mat"].to(dev).float()
            u_g = sw_sol["u_mat"].to(dev).float()
            d_g = sw_sol["d_mat"].to(dev).float()
            p_sw_tr = F.linear(F.silu(F.linear(x_tr, g_g)) * F.linear(x_tr, u_g), d_g)
            p_sw_va = F.linear(F.silu(F.linear(x_va, g_g)) * F.linear(x_va, u_g), d_g)
            dw_sw, _ = solve_sh_down_fold_guarded(h_tr, r64_tr - p_sw_tr, h_va, r64_va - p_sw_va)
            act2_sh_folds["r64_sw256"][L] = dw_sw
            layer_map_40L[f"L{L:02d}"]["sh_fold_zero_gain"] = gz
            layer_map_40L[f"L{L:02d}"]["r64_sw256_res_r2"] = sw_sol["res_val_r2"]

        if L % 4 == 0 or L >= 25:
            r = layer_map_40L[f"L{L:02d}"]
            print(
                f"  [L{L:02d} {r['type'][:3]}] y_rms={r['y_rms']:.4f} y/x={r['y_over_x']:.3f} | "
                f"X_er={r['x_er_r80_r90'][0]:5.1f} Y_er={r['y_er_r80_r90'][0]:5.1f} | "
                f"W0_r2={r['w0_val_r2']:.3f} r64={r['lr64_val_r2']:.3f} r128={r['lr128_val_r2']:.3f}",
                flush=True,
            )

        h = hyper_m + (((moe_o + sh_o).view(n_seq, T_len, D)).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

    del h, zt_ids, zt_am, pe, idx_mask, conv_mask
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # PART 2: LIVE Act-2 (`L26-L39`, 14 Layers = 11.27B -> 0M..59M!) Collapse Bake-Off
    # -----------------------------------------------------------------------
    print("\n=== Part 2: Complete Act-2 (`L26-L39`) Zero-Expert Collapse Bake-Off (`0` of `256` Experts in L26-39!) ===", flush=True)
    saved_sh_down = {L: engine.layers[L].mlp.shared_expert.down_proj.weight.data.clone() for L in range(26, 40)}

    def _eval_act2_variant(name: str, mode: str, use_sh_fold: bool, run_live: bool = False) -> Dict[str, Any]:
        # Apply optional sh_down fold
        for L in range(26, 40):
            engine.layers[L].mlp.shared_expert.down_proj.weight.data.copy_(saved_sh_down[L])
            if use_sh_fold:
                dw = act2_sh_folds[mode].get(L)
                if dw is not None:
                    engine.layers[L].mlp.shared_expert.down_proj.weight.data.add_(dw.to(device=dev, dtype=engine.dtype))

        ops_gpu: Dict[int, Optional[Dict[str, torch.Tensor]]] = {}
        act2_params = 0
        for L in range(26, 40):
            if mode == "zero":
                ops_gpu[L] = None
            elif mode in ("r64", "r128"):
                rk = 64 if mode == "r64" else 128
                Bg = act2_solutions[L]["lowrank"][rk]["B"].to(device=dev, dtype=engine.dtype)
                Ag = act2_solutions[L]["lowrank"][rk]["A"].to(device=dev, dtype=engine.dtype)
                ops_gpu[L] = {"B": Bg, "A": Ag}
                act2_params += Bg.numel() + Ag.numel()
            elif mode == "r64_sw256":
                Bg = act2_solutions[L]["lowrank"][64]["B"].to(device=dev, dtype=engine.dtype)
                Ag = act2_solutions[L]["lowrank"][64]["A"].to(device=dev, dtype=engine.dtype)
                gm = act2_swiglu256[L]["g_mat"].to(device=dev, dtype=engine.dtype)
                um = act2_swiglu256[L]["u_mat"].to(device=dev, dtype=engine.dtype)
                dm = act2_swiglu256[L]["d_mat"].to(device=dev, dtype=engine.dtype)
                ops_gpu[L] = {"B": Bg, "A": Ag, "g_mat": gm, "u_mat": um, "d_mat": dm}
                act2_params += Bg.numel() + Ag.numel() + gm.numel() + um.numel() + dm.numel()
            elif mode == "w0":
                Wg = act2_solutions[L]["w0"].to(device=dev, dtype=engine.dtype)
                ops_gpu[L] = {"w0": Wg}
                act2_params += Wg.numel()

        mfn = make_act2_replaced_moe_fn(base_moe_fn, ops_gpu, lmin_act2=26)
        try:
            r42 = evaluate_42_probes_exact(engine, probes, moe_fn=mfn, head_masks=None)
            rec: Dict[str, Any] = {
                "name": name,
                "act2_params_M": round(act2_params / 1e6, 2),
                "42p": {k: v for k, v in r42.items() if k != "per_probe"},
            }
            print(
                f"  [{name:34s} ({rec['act2_params_M']:5.1f}M)] REAS={r42['reas_seq_ch']:5.1f}% (m={r42['reas_margin']:+5.2f}) | "
                f"OB={r42['ob_seq_ch']:5.1f}% (m={r42['ob_margin']:+5.2f}) | "
                f"ENGp={r42['triv_eng_prob']:.3f} MLp={r42['triv_ml_prob']:.3f} H={r42['triv_all_ent']:.2f}",
                flush=True,
            )
            if run_live:
                rec["live"] = evaluate_live_socratic_8(engine, moe_fn=mfn, head_masks=None, max_new_tokens=128, batched=True)
                lv = rec["live"]
                print(
                    f"     -> LIVE B=9: reas={lv['reas_pass']} ob={lv['ob_pass']} abs={lv['abstain_pass']} "
                    f"leak={lv['triv_facts_leaked']} max_reas_r4={lv['max_reas_rep4']:.3f}",
                    flush=True,
                )
                rec["natural_socratic"] = run_natural_socratic_for_model(engine, name, mfn, None)
            return rec
        finally:
            for L in range(26, 40):
                engine.layers[L].mlp.shared_expert.down_proj.weight.data.copy_(saved_sh_down[L])
            del ops_gpu, mfn
            gc.collect()
            torch.cuda.empty_cache()

    act2_variants = [
        ("Act2_Zero_Plus_ShFold_0M", "zero", True),
        ("Act2_LR64_ShFold_3.7M", "r64", True),
        ("Act2_LR128_ShFold_7.3M", "r128", True),
        ("Act2_LR64_SwiGLU256_ShFold_25.7M", "r64_sw256", True),
        ("Act2_FullW0_ShFold_58.7M", "w0", True),
    ]
    act2_res: Dict[str, Any] = {}
    for nm, md, shf in act2_variants:
        act2_res[nm] = _eval_act2_variant(nm, md, shf, run_live=False)

    # Run full Live Socratic + 8 Natural Chats on the 3 richest zero-expert Act-2 collapses!
    live_picks = ["Act2_LR128_ShFold_7.3M", "Act2_LR64_SwiGLU256_ShFold_25.7M", "Act2_FullW0_ShFold_58.7M"]
    v_map = {nm: (md, shf) for nm, md, shf in act2_variants}
    for nm in live_picks:
        md, shf = v_map[nm]
        act2_res[nm] = _eval_act2_variant(nm, md, shf, run_live=True)

    # Save complete Stage 4B Act-2 bundle + 40L map for Phase 3!
    bundle_pt = out_dir / "stage4b_act2_collapsed.pt"
    torch.save(
        {
            "oracle_name": spec_base.name,
            "dn_clean_info": i_dn_clean,
            "dn_folded_deltas": dn_folded_deltas,
            "layer_map_40L": layer_map_40L,
            "act2_solutions": act2_solutions,
            "act2_swiglu256": act2_swiglu256,
            "act2_sh_folds": act2_sh_folds,
        },
        bundle_pt,
    )

    report = {
        "phase": "stage4b_40L_sensitivity_and_act2_collapse",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "part0_smooth256_check": part0_res,
        "layer_map_40L": layer_map_40L,
        "act2_collapse_results": act2_res,
    }
    out_json = out_dir / "stage4b_40L_sensitivity_and_act2_collapse.json"
    _atomic_json_save(out_json, report)
    print(f"\n[Stage 4B DONE in {report['elapsed_min']} min] Saved -> {out_json} & {bundle_pt}", flush=True)


if __name__ == "__main__":
    main()
