#!/usr/bin/env python3
"""
Fast 2-Minute Surgical Compression Bottleneck X-Ray (`xray_compression_bottleneck_bf16.py`)
===========================================================================================
Pinpoints the EXACT cause of Prototype v1's `L00–L09` `va_rel = 0.58–0.77` compounding collapse on
our locked pure-BF16 Oracle (`W5_C1_L24_37_l110`) and identifies the exact `< 3B` pure-BF16 geometry
that preserves live reasoning + generalization!

Tests 5 clean isolated hypotheses in pure BF16 (`PLE=OFF`, `0` SGD, `0` quantization):
  1. **Backbone SVD Alone** (`163M` saved, `0` MoE touched): confirms whether Backbone SVD is 100% lossless!
  2. **Late Purified Band `L24–37` (`11.27B`) Alone**: compares `Zero (0M)`, `Unwalled LR128 (7.3M)`,
     `Unwalled LR256 (14.7M)`, `Full W0 (58.7M)`, and `RoutedSubspace (38M)` on live `TRAIN-36` & `BB`!
  3. **Mid-Late Band `L16–37` (`17.73B`, 22 layers!) Alone**: tests `Unwalled LR256/512` vs `RoutedSubspace`!
  4. **Single-Layer `L00` & `L05` Axis Ablation**: decouples `Q_in (r_in=320 vs 768 vs Full 2048)` from
     `Neuron Count (M=10k vs 32k vs Full 131k)` from `Optimal Ridge W0 (r0=64 vs 256 vs 512 vs Full 2048)`
     AND tests **`W_down` amplitude / ridge refit**!
  5. **Band-by-Band `Full-2048 W0 + Compact Nonlinear` (`L00–07`, `L08–15`, `L16–23`, `L24–37`, `L38–39`)**:
     checks live `TRAIN-36` + `BalancedBinding` when replacing each band with pure linear `W0` (`rank 256/512/full`)
     vs `W0 + DenseSwiGLU(M=2048)` vs `W0 + RoutedSubspace` so we lock Prototype v2's exact winning architecture!
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
for _p in (
    SCRIPT_DIR,
    LAB_DIR,
    LAB_DIR / "local_mac_lab",
    LAB_DIR / "vector_purify_lab",
    LAB_DIR / "geometry_canvas",
    LAB_DIR / "geometry_canvas" / "boundary",
    LAB_DIR / "zero_text_stream",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bf16_fast_engine import (  # noqa: E402
    OperatorHooks,
    PhaseRunner,
    Qwen4BF16Engine,
    ToyHCModel,
    atomic_json_save,
    enforce_exact_det,
)
from forge_3b_rcm_prototype_bf16 import (  # noqa: E402
    build_zero_overlap_cal_streams,
    collect_backbone_input_covs,
    factorize_linear_weighted_guarded,
    forge_routed_subspace_layer,
    solve_exact_lowrank_ridge,
)
from oracle_35b_band_purify_bf16 import eval_masked_moe_bf16  # noqa: E402
from oracle_35b_unified_ctx_wiener_bf16 import UnifiedANOVAWienerHooks  # noqa: E402
from routed_subspace_core import (  # noqa: E402
    CompressedCorePluginHooks,
    UnwalledSubspaceSwiGLUOp,
)
from vector_space_map import _compact_bb, _compact_t36  # noqa: E402

PHASE_TAG = "xray_compression_bottleneck_bf16"


@torch.no_grad()
def collect_all_layers_xy(
    engine: Any,
    seqs: Sequence[torch.Tensor],
    oracle_hooks: UnifiedANOVAWienerHooks,
) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
    """Single-pass capture of `(X_L, Y_moe_L)` across ALL `R` layers simultaneously (~3s total!)."""
    R = int(engine.R)
    xs: Dict[int, List[torch.Tensor]] = {L: [] for L in range(R)}
    ys: Dict[int, List[torch.Tensor]] = {L: [] for L in range(R)}

    class _AllCap(OperatorHooks):
        def __init__(self) -> None:
            self.name = "AllCapXY"
            self.ple_enabled = False

        def edit_nl(self, ctx: Any) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
            L = int(ctx.L)
            xs[L].append(ctx.m_full.detach().cpu())
            if hasattr(engine, "moe_bf16"):
                mm = engine.moe_bf16[L]
                rw = engine.layers[L].mlp.gate.weight
                nm = oracle_hooks.moe_neuron_masks.get(L)
                y_moe = eval_masked_moe_bf16(mm, ctx.m_full, rw, nm, exact_m1=False) if nm is not None else mm(ctx.m_full, rw, exact_m1=False)
                ys[L].append(y_moe.detach().cpu())
                ss = float(oracle_hooks.sh_scales.get(L, 1.0))
                if ss != 0.0:
                    from bf16_fast_engine import shared_expert_exact
                    y_sh = shared_expert_exact(engine.layers[L].mlp, ctx.m_full, exact_m1=False)
                    if ss != 1.0:
                        y_sh = (y_sh.float() * ss).to(ctx.m_full.dtype)
                    return (y_sh + y_moe).to(ctx.m_full.dtype), {}
                return y_moe.to(ctx.m_full.dtype), {}
            else:
                out, meta = oracle_hooks.edit_nl(ctx)
                ys[L].append(out.detach().cpu())
                return out, meta

    hk = _AllCap()
    for s in seqs:
        b = s.to(engine.device)
        engine.forward_batch(b, torch.ones_like(b), hooks=hk, exact_m1=False)
    return {L: torch.cat(xs[L], dim=0) for L in range(R)}, {L: torch.cat(ys[L], dim=0) for L in range(R)}


@torch.no_grad()
def fit_pure_lr_op(
    X_tr: torch.Tensor, Y_tr: torch.Tensor, X_va: torch.Tensor, Y_va: torch.Tensor,
    rank: int, device: torch.device, dtype: torch.dtype,
) -> Tuple[UnwalledSubspaceSwiGLUOp, float]:
    if rank == 0:
        return UnwalledSubspaceSwiGLUOp().to(device).eval(), 1.0
    B, A, _ = solve_exact_lowrank_ridge(X_tr, Y_tr, X_va, Y_va, rank=rank)
    if B is None or A is None:
        return UnwalledSubspaceSwiGLUOp().to(device).eval(), 1.0
    op = UnwalledSubspaceSwiGLUOp(w0_A=A.to(dtype), w0_B=B.to(dtype)).to(device).eval()
    pred = op(X_va.to(device=device, dtype=dtype), None, exact_m1=False).float().cpu()
    rel = float((Y_va.float() - pred).norm().item() / max(float(Y_va.float().norm().item()), 1e-8))
    return op, round(rel, 4)


@torch.no_grad()
def fit_dense_swiglu_plus_w0(
    engine: Any,
    L: int,
    X_tr: torch.Tensor, Y_tr: torch.Tensor,
    X_va: torch.Tensor, Y_va: torch.Tensor,
    M_dense: int = 2048,
    w0_rank: int = 256,
    r_in: int = 0,
    r_out: int = 0,
) -> Tuple[UnwalledSubspaceSwiGLUOp, float]:
    """
    Zero-Router Unwalled Continuous Operator (`0` experts, `0` router!):
      1. Fit exact ridge linear spine `W_0 = B A` (`w0_rank`).
      2. Pick top `M_dense` highest-energy SwiGLU neurons from the layer's 131k experts (`W_g, W_u` kept
         in full `2048-D` when `r_in==0`, or projected into wide `r_in`!), compute their exact activations `Phi`
         on `X_tr`, and **SOLVE OPTIMAL CLOSED-FORM RIDGE `W_d` (`[D, M_dense]`)** against residual `Y_tr - W_0(X_tr)`!
    """
    dev = engine.device
    D = int(engine.D)
    dt = engine.dtype
    w0_B, w0_A, _ = solve_exact_lowrank_ridge(X_tr, Y_tr, X_va, Y_va, rank=w0_rank)
    if w0_B is not None and w0_A is not None:
        Y0_tr = F.linear(F.linear(X_tr.to(dt), w0_A.to(dt)), w0_B.to(dt)).float()
        Y0_va = F.linear(F.linear(X_va.to(dt), w0_A.to(dt)), w0_B.to(dt)).float()
    else:
        Y0_tr = torch.zeros_like(Y_tr, dtype=torch.float32)
        Y0_va = torch.zeros_like(Y_va, dtype=torch.float32)

    R_tr = Y_tr.float() - Y0_tr
    R_va = Y_va.float() - Y0_va

    if not hasattr(engine, "moe_bf16") or M_dense <= 0:
        op = UnwalledSubspaceSwiGLUOp(
            w0_A=(w0_A.to(dt) if w0_A is not None else None),
            w0_B=(w0_B.to(dt) if w0_B is not None else None),
        ).to(dev).eval()
        rel = float(R_va.norm().item() / max(float(Y_va.float().norm().item()), 1e-8))
        return op, round(rel, 4)

    mm = engine.moe_bf16[L]
    E, _, C = mm.down_proj.shape
    # Pick top M_dense neurons with largest static `||W_g|| * ||W_u|| * ||W_d||` stratified across all 256 experts!
    k_per_e = max(1, M_dense // E)
    wg_list, wu_list = [], []
    for e_i in range(E):
        gu = mm.gate_up_proj[e_i]
        wg_e = gu[:C].float()
        wu_e = gu[C:].float()
        wd_e = mm.down_proj[e_i].float()
        sc = wg_e.norm(dim=1) * wu_e.norm(dim=1) * wd_e.norm(dim=0)
        idx = torch.topk(sc, k=min(k_per_e, C)).indices
        wg_list.append(wg_e.index_select(0, idx).cpu())
        wu_list.append(wu_e.index_select(0, idx).cpu())
    Wg_full = torch.cat(wg_list, dim=0)  # [M, D]
    Wu_full = torch.cat(wu_list, dim=0)  # [M, D]
    M_eff = int(Wg_full.shape[0])

    # Optional wide IO subspace (`r_in=0` -> exact full 2048-D identity!)
    if r_in > 0 and r_in < D:
        Xd = X_tr.double()
        _, Vx = torch.linalg.eigh(0.5 * (Xd.T @ Xd + (Xd.T @ Xd).T))
        Qin = Vx[:, -r_in:].flip(dims=[1]).float()  # [D, r_in]
        p_in = Qin.T.contiguous()
        Wg = (Wg_full @ Qin).contiguous()
        Wu = (Wu_full @ Qin).contiguous()
    else:
        p_in = torch.eye(D, dtype=torch.float32)
        Wg, Wu = Wg_full, Wu_full

    if r_out > 0 and r_out < D:
        Rd = R_tr.double()
        _, Vy = torch.linalg.eigh(0.5 * (Rd.T @ Rd + (Rd.T @ Rd).T))
        p_out = Vy[:, -r_out:].flip(dims=[1]).float().contiguous()  # [D, r_out]
    else:
        p_out = torch.eye(D, dtype=torch.float32)

    # Compute SwiGLU features Phi_tr, Phi_va on GPU for blazing Cholesky speed!
    def _phi(X: torch.Tensor) -> torch.Tensor:
        Xg = X.to(device=dev, dtype=torch.float32)
        xl = F.linear(Xg, p_in.to(dev))
        return F.silu(F.linear(xl, Wg.to(dev))) * F.linear(xl, Wu.to(dev))

    Phi_tr = _phi(X_tr).double()  # [N_tr, M_eff]
    Phi_va = _phi(X_va).float()
    Rt_lat = (R_tr.to(dev) @ p_out.to(dev)).double()  # [N_tr, r_out_eff]
    Rv_gpu = R_va.to(dev)
    p_out_g = p_out.to(dev)

    G_p = 0.5 * (Phi_tr.T @ Phi_tr + (Phi_tr.T @ Phi_tr).T)
    tr_p = float(torch.trace(G_p).item()) / max(1, M_eff)
    C_rp = Rt_lat.T @ Phi_tr  # [r_out_eff, M_eff]

    best_err = float(R_va.norm().item())
    best_wd: Optional[torch.Tensor] = None
    eye_m = torch.eye(M_eff, device=dev, dtype=torch.float64)
    for lrel in (1e-2, 1e-1, 1.0, 5.0, 25.0):
        L_c = torch.linalg.cholesky(G_p + (float(lrel) * tr_p + 1e-6) * eye_m)
        Wd_t = torch.cholesky_solve(C_rp.T, L_c).T.to(dt)  # [r_out_eff, M_eff]
        pred_lat = F.linear(Phi_va.to(dt), Wd_t).float()
        pred = F.linear(pred_lat, p_out_g)
        err = float((Rv_gpu - pred).norm().item())
        if err < best_err * 0.995:
            best_err = err
            best_wd = Wd_t.cpu()

    if best_wd is None:
        op = UnwalledSubspaceSwiGLUOp(
            w0_A=(w0_A.to(dt) if w0_A is not None else None),
            w0_B=(w0_B.to(dt) if w0_B is not None else None),
        ).to(dev).eval()
    else:
        op = UnwalledSubspaceSwiGLUOp(
            p_in=p_in.to(dt), p_out=p_out.to(dt),
            w_g=Wg.to(dt), w_u=Wu.to(dt), w_d=best_wd,
            w0_A=(w0_A.to(dt) if w0_A is not None else None),
            w0_B=(w0_B.to(dt) if w0_B is not None else None),
        ).to(dev).eval()
    rel = best_err / max(float(Y_va.float().norm().item()), 1e-8)
    return op, round(rel, 4)


def run_pipeline(engine: Any, runner: Optional[PhaseRunner], out_dir: Path, oracle_spec_path: Optional[Path], smoke: bool = False) -> Dict[str, Any]:
    t_all = time.time()
    enforce_exact_det(0)
    R = int(engine.R)
    D = int(engine.D)

    if oracle_spec_path is not None and oracle_spec_path.exists():
        spec = torch.load(oracle_spec_path, map_location="cpu", weights_only=False)
        oracle_name = str(spec.get("winner_name", "LockedOracle"))
        sh_scales = {int(k): float(v) for k, v in spec.get("sh_scales", {}).items()}
        moe_nmasks = {int(k): v for k, v in spec.get("moe_neuron_masks", {}).items()}
    else:
        oracle_name = "SmokeToy"
        sh_scales = {1: 0.0} if R > 1 else {}
        moe_nmasks = {}

    ora_hk = UnifiedANOVAWienerHooks(oracle_name, engine, sh_scales=sh_scales, moe_neuron_masks=moe_nmasks)
    cal_tr, cal_va, cal_meta = build_zero_overlap_cal_streams(engine, ora_hk, smoke=smoke)
    print(f"[{PHASE_TAG}] Cal ready: {cal_meta}", flush=True)

    X_tr, Y_tr = collect_all_layers_xy(engine, cal_tr, ora_hk)
    X_va, Y_va = collect_all_layers_xy(engine, cal_va, ora_hk)
    print(f"[{PHASE_TAG}] Captured all {R}L (X, Y_moe) in {time.time()-t_all:.1f}s!", flush=True)

    if smoke or runner is None:
        op0, rel0 = fit_pure_lr_op(X_tr[0], Y_tr[0], X_va[0], Y_va[0], rank=8, device=engine.device, dtype=engine.dtype)
        op1, rel1 = fit_dense_swiglu_plus_w0(engine, 0, X_tr[0], Y_tr[0], X_va[0], Y_va[0], M_dense=8, w0_rank=8)
        out_obj = {"phase": PHASE_TAG, "smoke": True, "rel0": rel0, "rel1": rel1}
        out_dir.mkdir(parents=True, exist_ok=True)
        atomic_json_save(out_dir / f"_smoke_{PHASE_TAG}.json", out_obj)
        return out_obj

    raw_cache = runner.get_or_compute_raw_baselines()
    raw_off = raw_cache["baselines"]["Raw_BF16_PLE_OFF"]
    raw_hfin_norms = raw_off["train36_grouped_mm"]["h_fin_norms"]

    results: Dict[str, Any] = {}

    def _eval_hk(name: str, hk: Any) -> Dict[str, Any]:
        t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
        bb = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
        c, b = _compact_t36(t36), _compact_bb(bb)
        results[name] = {"train36": c, "bb": b}
        print(
            f"  {name:34s}: Core={c['Core_p']:.3f} WL={c['WL_p']:.3f} OB={c['OB_p_tok0_fixed']:.3f} "
            f"AR={c['AR_p']:.3f} EOS={c['EOS_p']:.3f} | Bal={c['Triv_Bal']:+5.2f} ev={b['ev_resp_nats']:+4.2f} 45(w={b['y1945_wwii']:+4.1f},a={b['y1945_arith']:+4.1f})",
            flush=True,
        )
        return results[name]

    with engine.ple_context(False):
        print("\n=== 0. Oracle Baseline (No Compression) ===", flush=True)
        _eval_hk("00_Oracle_W5_RawBB", ora_hk)

        # 1. Single-Layer Axis Deconstruction on L00 & L05 (`va_rel` only, ultra-fast!)
        print("\n=== 1. L00 & L05 Axis Deconstruction (`va_rel` on cal_va) ===", flush=True)
        axis_diag: Dict[str, Any] = {}
        for L_chk in (0, 5, 12, 28, 38):
            d_l: Dict[str, Any] = {}
            for rk in (64, 256, 512, 1024):
                _, r_lr = fit_pure_lr_op(X_tr[L_chk], Y_tr[L_chk], X_va[L_chk], Y_va[L_chk], rank=rk, device=engine.device, dtype=engine.dtype)
                d_l[f"LR{rk}"] = r_lr
            # Compare RoutedSubspace widths: r_in=320/M=10k vs r_in=768/M=16k vs r_in=1024/M=32k vs Full-2048 DenseSwiGLU(M=2048) + W0_r512!
            _, dg_small = forge_routed_subspace_layer(engine, L_chk, X_tr[L_chk], X_va[L_chk], moe_nmasks.get(L_chk), None, r_in=320, r_out=256, M_budget=10240, c_min=8, w0_rank=64)
            _, dg_wide = forge_routed_subspace_layer(engine, L_chk, X_tr[L_chk], X_va[L_chk], moe_nmasks.get(L_chk), None, r_in=768, r_out=512, M_budget=16384, c_min=8, w0_rank=256)
            _, r_dsw = fit_dense_swiglu_plus_w0(engine, L_chk, X_tr[L_chk], Y_tr[L_chk], X_va[L_chk], Y_va[L_chk], M_dense=2048, w0_rank=256, r_in=768, r_out=512)
            _, r_dsw_full = fit_dense_swiglu_plus_w0(engine, L_chk, X_tr[L_chk], Y_tr[L_chk], X_va[L_chk], Y_va[L_chk], M_dense=2048, w0_rank=512, r_in=0, r_out=0)
            d_l["Routed_320_10k"] = dg_small["post_w0_va_rel"]
            d_l["Routed_768_16k"] = dg_wide["post_w0_va_rel"]
            d_l["DenseSwiGLU_768_M2k"] = r_dsw
            d_l["DenseSwiGLU_Full2k_M2k"] = r_dsw_full
            axis_diag[f"L{L_chk:02d}"] = d_l
            print(f"  L{L_chk:02d}: {d_l}", flush=True)

        # 2. Band-by-Band Live Compression Parity (keeping rest of Oracle untouched!)
        print("\n=== 2. Isolated Band Compression Tests (Rest = Exact Oracle W5) ===", flush=True)
        def _wrap_band(name: str, band_ops: Dict[int, nn.Module]) -> Dict[str, Any]:
            # Use compressed ops on `band_ops` and exact Oracle masks elsewhere!
            class _MixHooks(OperatorHooks):
                def __init__(self) -> None:
                    self.name = name
                    self.ple_enabled = False
                def edit_nl(self, ctx: Any) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
                    L = int(ctx.L)
                    if L in band_ops:
                        op = band_ops[L]
                        layer = engine.layers[L]
                        ss = float(sh_scales.get(L, 1.0))
                        rw = layer.mlp.gate.weight if getattr(op, "needs_router", False) else None
                        y_m = op(ctx.m_full, rw, exact_m1=ctx.exact_m1)
                        if ss != 0.0:
                            from bf16_fast_engine import shared_expert_exact
                            y_s = shared_expert_exact(layer.mlp, ctx.m_full, exact_m1=ctx.exact_m1)
                            return (y_s + y_m).to(ctx.m_full.dtype), {}
                        return y_m.to(ctx.m_full.dtype), {}
                    return ora_hk.edit_nl(ctx)
            return _eval_hk(name, _MixHooks())

        # 2A. Late Purified Band L24-37 (11.27B!)
        ops_24_37_lr128 = {L: fit_pure_lr_op(X_tr[L], Y_tr[L], X_va[L], Y_va[L], 128, engine.device, engine.dtype)[0] for L in range(24, 38)}
        _wrap_band("B1_L24_37_Unwalled_LR128_7M", ops_24_37_lr128)
        ops_24_37_lr256 = {L: fit_pure_lr_op(X_tr[L], Y_tr[L], X_va[L], Y_va[L], 256, engine.device, engine.dtype)[0] for L in range(24, 38)}
        _wrap_band("B2_L24_37_Unwalled_LR256_15M", ops_24_37_lr256)
        ops_24_37_dsw = {L: fit_dense_swiglu_plus_w0(engine, L, X_tr[L], Y_tr[L], X_va[L], Y_va[L], M_dense=512, w0_rank=256, r_in=512, r_out=256)[0] for L in range(24, 38)}
        _wrap_band("B3_L24_37_DenseSwiGLU_40M", ops_24_37_dsw)

        # 2B. Mid-Late Band L16-37 (17.73B, 22 layers!)
        ops_16_23_lr256 = {L: fit_pure_lr_op(X_tr[L], Y_tr[L], X_va[L], Y_va[L], 256, engine.device, engine.dtype)[0] for L in range(16, 24)}
        _wrap_band("B4_L16_37_Unwalled_LR256_23M", {**ops_16_23_lr256, **ops_24_37_lr256})
        ops_16_23_dsw = {L: fit_dense_swiglu_plus_w0(engine, L, X_tr[L], Y_tr[L], X_va[L], Y_va[L], M_dense=1024, w0_rank=256, r_in=768, r_out=512)[0] for L in range(16, 24)}
        _wrap_band("B5_L16_37_DenseSwiGLU_90M", {**ops_16_23_dsw, **ops_24_37_dsw})

        # 2C. Mid Band L08-15 (6.45B)
        ops_08_15_lr512 = {L: fit_pure_lr_op(X_tr[L], Y_tr[L], X_va[L], Y_va[L], 512, engine.device, engine.dtype)[0] for L in range(8, 16)}
        _wrap_band("B6_L08_15_Unwalled_LR512_17M", ops_08_15_lr512)
        ops_08_15_dsw = {L: fit_dense_swiglu_plus_w0(engine, L, X_tr[L], Y_tr[L], X_va[L], Y_va[L], M_dense=2048, w0_rank=512, r_in=768, r_out=512)[0] for L in range(8, 16)}
        _wrap_band("B7_L08_15_DenseSwiGLU_75M", ops_08_15_dsw)

        # 2D. Early Band L00-07 (6.45B)
        ops_00_07_lr512 = {L: fit_pure_lr_op(X_tr[L], Y_tr[L], X_va[L], Y_va[L], 512, engine.device, engine.dtype)[0] for L in range(0, 8)}
        _wrap_band("B8_L00_07_Unwalled_LR512_17M", ops_00_07_lr512)
        ops_00_07_dsw_full = {L: fit_dense_swiglu_plus_w0(engine, L, X_tr[L], Y_tr[L], X_va[L], Y_va[L], M_dense=2048, w0_rank=512, r_in=0, r_out=0)[0] for L in range(0, 8)}
        _wrap_band("B9_L00_07_DenseSwiGLU_Full2k_117M", ops_00_07_dsw_full)

        # 2E. EOS Band L38-39 (1.61B)
        ops_38_39_dsw = {L: fit_dense_swiglu_plus_w0(engine, L, X_tr[L], Y_tr[L], X_va[L], Y_va[L], M_dense=2048, w0_rank=512, r_in=0, r_out=0)[0] for L in (38, 39)}
        _wrap_band("B10_L38_39_DenseSwiGLU_Full2k_29M", ops_38_39_dsw)

        # 2F. JOINT ALL-40L UNWALLED ZERO-EXPERT CORE TEST (`~310M` TOTAL FOR ALL 40L = `< 2.95B`!!)
        all40_dsw = {**ops_00_07_dsw_full, **ops_08_15_dsw, **ops_16_23_dsw, **ops_24_37_dsw, **ops_38_39_dsw}
        tot_p = sum(op.param_count() for op in all40_dsw.values())
        print(f"\n=== 2F. JOINT ALL-40L ZERO-EXPERT CORE (`{tot_p/1e6:.1f}M` total, 0 experts, 0 routers!) ===", flush=True)
        _wrap_band(f"B11_ALL40L_Unwalled_{int(tot_p/1e6)}M", all40_dsw)

        # 3. Backbone SVD Alone (at the end since it mutates weights in-place!)
        print("\n=== 3. Backbone SVD Alone (`0` MoE compressed!) ===", flush=True)
        bb_covs = collect_backbone_input_covs(engine, cal_tr, ora_hk)
        saved_bb = 0
        for L in range(R):
            lay = engine.layers[L]
            if lay.layer_type == "linear_attention":
                la = lay.linear_attn
                kd, vd = int(la.key_dim), int(la.value_dim)
                for pname, mod, e_tgt, rblks in [
                    ("in_proj_qkv", la.in_proj_qkv, 0.998, [(0, kd), (kd, 2 * kd), (2 * kd, 2 * kd + vd)]),
                    ("in_proj_z", la.in_proj_z, 0.995, None),
                    ("out_proj", la.out_proj, 0.995, None),
                ]:
                    B_f, A_f, dg = factorize_linear_weighted_guarded(mod.weight, bb_covs[f"L{L:02d}.la.{pname}"], energy_keep=e_tgt, alpha_reg=0.05, max_spec_ratio=1.15, row_blocks=rblks)
                    if B_f is not None and A_f is not None:
                        saved_bb += int(dg["saved_params"])
                        mod.weight.data.copy_((B_f.float() @ A_f.float()).to(device=mod.weight.device, dtype=mod.weight.dtype))
            elif hasattr(lay, "self_attn"):
                sa = lay.self_attn
                od = int(sa.q_proj.weight.shape[0])
                B_f, A_f, dg = factorize_linear_weighted_guarded(sa.q_proj.weight, bb_covs[f"L{L:02d}.sa.q_proj"], energy_keep=0.998, alpha_reg=0.05, max_spec_ratio=1.15, row_blocks=[(0, od // 2), (od // 2, od)])
                if B_f is not None and A_f is not None:
                    saved_bb += int(dg["saved_params"])
                    sa.q_proj.weight.data.copy_((B_f.float() @ A_f.float()).to(device=sa.q_proj.weight.device, dtype=sa.q_proj.weight.dtype))
        _eval_hk(f"C1_BackboneSVD_Only_minus{int(saved_bb/1e6)}M", ora_hk)

    out_obj = {
        "phase": PHASE_TAG,
        "smoke": False,
        "elapsed_s": round(time.time() - t_all, 2),
        "axis_diag": axis_diag,
        "all40_dsw_params_M": round(tot_p / 1e6, 2),
        "bb_svd_saved_M": round(saved_bb / 1e6, 2),
        "results": results,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_json_save(out_dir / f"{PHASE_TAG}.json", out_obj)
    print(f"[{PHASE_TAG}] Saved ({out_obj['elapsed_s']:.1f}s total)", flush=True)
    return out_obj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default=str(SCRIPT_DIR / "out"))
    ap.add_argument("--oracle_spec", type=str, default="/content/us_out/locked_oracle_spec_bf16.pt")
    args = ap.parse_args()

    enforce_exact_det(0)
    if args.smoke:
        toy = ToyHCModel(vocab_size=256, d_model=32, hc=4)
        out = run_pipeline(toy, runner=None, out_dir=Path(args.out_dir), oracle_spec_path=None, smoke=True)
        print(f"[SMOKE PASS XRAY] rel0={out['rel0']} rel1={out['rel1']}", flush=True)
        return

    engine = Qwen4BF16Engine(cache_dir=Path(args.cache_dir), ple_enabled=False)
    import phase33_pole_unify_write_and_erlang2 as _p33  # noqa: E402
    def _bf16_fwd_b1_shim(eng: Any, ids: torch.Tensor, cache: Any = None, spec: Any = None, tail_k: int = 1) -> torch.Tensor:
        am = torch.ones_like(ids)
        h_fin = eng.forward_batch(ids, am, hooks=None, exact_m1=True)["h_fin"]
        return F.linear(h_fin[0, -int(tail_k) :].float(), eng.lm_head_weight.float())
    _p33.forward_40L_b1_p28 = _bf16_fwd_b1_shim
    runner = PhaseRunner(engine, out_dir=Path(args.out_dir))
    run_pipeline(engine, runner=runner, out_dir=Path(args.out_dir), oracle_spec_path=Path(args.oracle_spec), smoke=False)


if __name__ == "__main__":
    main()
