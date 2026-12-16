#!/usr/bin/env python3
r"""
Phase 3 — Extreme Zero-Tradeoff Pure-BF16 Compression Ladder (`< 2.0B -> < 1.5B -> < 1.0B -> < 500M`)
====================================================================================================
Strictly zero SGD, zero quantization, zero PLE, `TF32=False`, `det==0.0`, `no_dc==0.0`, exact
inclusive integer safetensors float-param accounting (`save_cold_standalone_rcm`)!

Reuses the cached 40L purified oracle covariances & NL pairs from Phase 2 (`_cached_phase2_covs_*.pt`)
and tests 4 progressively smaller pure-BF16 architectural rungs, exporting ONLY rungs that hold
`>= 100%` of Raw frontier reasoning (`Irred >= raw_irred`, `EOS >= 0.95`, `Arith8 == 8/8`):

  - **Rung 1 (`~1.55B`, `< 2.0B`):** Adaptive per-layer purified `CRPM-SVD` (`L00-15: 24/16`,
    `L16-23: 12/8`, `L24-39: W_0 r=96`) + tighter pure-BF16 two-factor backbone.
  - **Rung 2 (`~1.12B`, `< 1.5B`):** Adaptive `CRPM-SVD` (`L00-11: 16/12`, `L12-19: 8/6`,
    `L20-39: W_0 r=64`) + compact pure-BF16 two-factor backbone.
  - **Rung 3 (`~0.83B`, `< 1.0B`):** Strict opaque-block `CChartSwiOp` (`0` experts, `0` routers,
    `0` shared_expert!) + compact pure-BF16 two-factor backbone.
  - **Rung 4 (`~0.46B`, `< 500M` Stretch):** 5-band shared-basis `BandSharedSubspaceNLOp` +
    ultra-compact pure-BF16 two-factor backbone (`< 1 GB` pure BF16 on Apple M5!).
"""
from __future__ import annotations

import argparse
import gc
import math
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
    str(SCRIPT_DIR),
    str(LAB_DIR / "vector_purify_lab"),
    str(LAB_DIR / "zero_text_stream"),
    str(LAB_DIR / "local_mac_lab"),
    str(LAB_DIR / "geometry_canvas"),
    str(LAB_DIR / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from bf16_fast_engine import (  # noqa: E402
    PhaseRunner,
    Qwen4BF16Engine,
    ToyHCModel,
    enforce_exact_det,
)
from forge_pafc_sub3b_bf16 import (  # noqa: E402
    CoreOpsPluginHooks,
    _extract_backbone_tensors_from_engine,
    factorize_backbone_groups,
    fit_purified_crpm_layer_f64,
    harvest_calibration_covariances_and_nl,
    restore_backbone_groups,
)
from mac_core_runtime import save_cold_standalone_rcm  # noqa: E402
from pafc_compress_ops import (  # noqa: E402
    fit_cchartswi_f64,
    fit_sigma_weighted_svd_f64,
)
from phase3_extreme_compress_ops import BandSharedSubspaceNLOp  # noqa: E402
from purify_pafc_full40l_bf16 import _compact_socratic_full  # noqa: E402
from purify_pafc_stage1d_bf16 import regrade_glk64_claim_first  # noqa: E402
from purify_pafc_stage1f_bf16 import (  # noqa: E402
    StaticFoldedPAFCContextV3,
    eval_cf_matrix_6x2_1f,
    eval_strict_conjunctive_native_tool,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Analytical FP64 Band-Shared Nonlinear Fitter (`BandSharedSubspaceNLOp`!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def fit_band_shared_nl_band_f64(
    X_by_layer: Dict[int, torch.Tensor],
    Y_by_layer: Dict[int, torch.Tensor],
    band_layers: Sequence[int],
    *,
    band_key: str,
    r_in: int = 192,
    r_out: int = 192,
    H_l: int = 128,
    r0: int = 48,
    ridge_frac: float = 1e-2,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Dict[int, BandSharedSubspaceNLOp]:
    """
    Fits ONE shared orthonormal `(p_in: [r_in, D], p_out: [D, r_out])` manifold across an entire
    functional layer band (`band_layers`), plus per-layer closed-form FP64 linear skip + zero-DC
    SwiGLU latent core (`H_l`) + optional `W_0` residual (`r0`)! Zero SGD!
    """
    X_cat = torch.cat([X_by_layer[L].detach().to(dtype=torch.float64, device="cpu") for L in band_layers], dim=0)
    Y_cat = torch.cat([Y_by_layer[L].detach().to(dtype=torch.float64, device="cpu") for L in band_layers], dim=0)
    D = int(X_cat.shape[1])
    ri = min(int(r_in), D, int(X_cat.shape[0]))
    ro = min(int(r_out), D, int(Y_cat.shape[0]))

    # Shared band input & output orthonormal eigenbases via FP64 Gram eigendecomposition!
    Gx = (X_cat.T @ X_cat) / max(1, int(X_cat.shape[0]))
    Gy = (Y_cat.T @ Y_cat) / max(1, int(Y_cat.shape[0]))
    _, vx = torch.linalg.eigh(0.5 * (Gx + Gx.T))
    _, vy = torch.linalg.eigh(0.5 * (Gy + Gy.T))
    p_in_f64 = vx[:, -ri:].flip(dims=[1]).T.contiguous()     # [ri, D]
    p_out_f64 = vy[:, -ro:].flip(dims=[1]).contiguous()      # [D, ro]
    p_in_dt = p_in_f64.to(out_dtype).contiguous()
    p_out_dt = p_out_f64.to(out_dtype).contiguous()

    ops: Dict[int, BandSharedSubspaceNLOp] = {}
    for L in band_layers:
        X64 = X_by_layer[L].detach().to(dtype=torch.float64, device="cpu")
        Y64 = Y_by_layer[L].detach().to(dtype=torch.float64, device="cpu")
        N = int(X64.shape[0])
        xl = X64 @ p_in_f64.T    # [N, ri]
        yl = Y64 @ p_out_f64     # [N, ro]

        # 1. Exact closed-form FP64 linear skip `w_lin: [ro, ri]`
        Gxl = (xl.T @ xl) / max(1, N)
        lam_l = max(1e-6, ridge_frac * float(torch.trace(Gxl).item()) / max(1, ri))
        w_lin = torch.linalg.solve(Gxl + lam_l * torch.eye(ri, dtype=torch.float64), (xl.T @ yl) / max(1, N)).T  # [ro, ri]
        res_l = yl - xl @ w_lin.T

        # 2. Degree-1 homogeneous SwiGLU residual via unit-sphere random-feature / SVD-anchored basis (`H_l`)
        s = torch.linalg.vector_norm(xl, dim=-1, keepdim=True).clamp_min(1e-12)
        u = xl / s  # [N, ri]
        if H_l > 0:
            # Deterministic SVD-anchored directions from residual-weighted unit vectors (zero SGD!)
            gen = torch.Generator(device="cpu").manual_seed(9100 + int(L))
            # Pick H_l top-energy residual-weighted unit directions as exact gate/up prototypes!
            res_n = torch.linalg.vector_norm(res_l, dim=-1)
            k_top = min(int(H_l), N)
            top_idx = torch.topk(res_n, k=k_top).indices
            W_g = u[top_idx].clone()
            if k_top < int(H_l):
                extra = torch.randn((int(H_l) - k_top, ri), generator=gen, dtype=torch.float64)
                extra = extra / extra.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                W_g = torch.cat([W_g, extra], dim=0)
            W_g = (W_g * 2.0).contiguous()  # sharp directional gating on unit sphere
            # Orthogonal paired up-projections via deterministic signed rotation
            W_u = torch.roll(W_g, shifts=1, dims=1).contiguous()
            Phi = (F.silu(u @ W_g.T) * (u @ W_u.T)) * s  # [N, H_l], strictly degree-1 homogeneous!
            Gp = (Phi.T @ Phi) / max(1, N)
            lam_p = max(1e-5, ridge_frac * float(torch.trace(Gp).item()) / max(1, int(H_l)))
            W_d = torch.linalg.solve(Gp + lam_p * torch.eye(int(H_l), dtype=torch.float64), (Phi.T @ res_l) / max(1, N)).T  # [ro, H_l]
            y_pred_lat = xl @ w_lin.T + Phi @ W_d.T
        else:
            W_g = torch.empty((0, ri), dtype=torch.float64)
            W_u = torch.empty((0, ri), dtype=torch.float64)
            W_d = torch.empty((ro, 0), dtype=torch.float64)
            y_pred_lat = xl @ w_lin.T

        # 3. Optional low-rank orthogonal residual `W_0` (`r0`) capturing out-of-band linear energy!
        w0_A = w0_B = None
        if r0 > 0:
            Y_rem = Y64 - y_pred_lat @ p_out_f64.T
            Gx_l = (X64.T @ X64) / max(1, N)
            lam_0 = max(1e-6, ridge_frac * float(torch.trace(Gx_l).item()) / max(1, D))
            W0 = torch.linalg.solve(Gx_l + lam_0 * torch.eye(D, dtype=torch.float64), (X64.T @ Y_rem) / max(1, N)).T
            w0_B, w0_A, _ = fit_sigma_weighted_svd_f64(W0, Gx_l, min(int(r0), D), out_dtype=out_dtype)

        ops[int(L)] = BandSharedSubspaceNLOp(
            p_in=p_in_dt, p_out=p_out_dt,
            w_lin=w_lin.to(out_dtype).contiguous(),
            w_gate=W_g.to(out_dtype).contiguous(),
            w_up=W_u.to(out_dtype).contiguous(),
            w_down=W_d.to(out_dtype).contiguous(),
            w0_A=w0_A, w0_B=w0_B, band_key=band_key,
        )
    return ops


# ---------------------------------------------------------------------------
# 2. Main Phase 3 Extreme Pure-BF16 Compression Ladder Runner
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_phase3_ladder(
    oracle_spec_path: Path,
    cache_dir: Path,
    out_dir: Path,
    allow_pareto_oracle: bool = False,
) -> None:
    t0 = time.time()
    enforce_exact_det(0)
    out_dir.mkdir(parents=True, exist_ok=True)

    assert oracle_spec_path.exists(), f"Missing oracle spec: {oracle_spec_path}"
    spec_doc = torch.load(oracle_spec_path, map_location="cpu", weights_only=False)
    p1_pass = bool(spec_doc.get("pillar1_hard_exit_passed", False) or spec_doc.get("hard_exit", {}).get("ALL_PASS", False))
    oracle_name = str(spec_doc.get("config_name", "Stage1_Oracle"))
    if not allow_pareto_oracle:
        assert p1_pass, f"PILLAR-1 GATE VIOLATION: {oracle_spec_path} has pillar1_hard_exit_passed=False!"

    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir)
    raw_baselines = runner.get_or_compute_raw_baselines(force_recompute=False)
    raw_t36 = raw_baselines["baselines"]["Raw_BF16_PLE_OFF"]["train36"]
    raw_irred = float(raw_t36["Irred_Core_p"])
    raw_g0_bd = raw_baselines["baselines"]["Raw_BF16_PLE_OFF"]["part3_ref"]["gate0"]["breakdown"]
    raw_hfin_norms = raw_t36["h_fin_norms"]

    dn_layers = [L for L in range(20, 39) if engine.layers[L].layer_type == "linear_attention"]
    folder = StaticFoldedPAFCContextV3(engine, moe_layers=list(range(40)), dn_layers=dn_layers, sh_layers=(0, 1, 2, 3))

    # Apply oracle statically
    from diag_dual_gain_and_l00_split_bf16 import apply_dual_gain_moe_and_shared_bf16
    from purify_pafc_stage1h_bf16 import compute_folded_dn_weight_f64
    apply_dual_gain_moe_and_shared_bf16(
        engine, folder,
        sh_scales_0123=spec_doc["sh_scales"],
        moe_dual_cfgs=spec_doc["moe_dual_cfgs"],
        sh_neuron_gains=spec_doc.get("sh_neuron_gains"),
    )
    dn_chan_cfgs = spec_doc.get("dn_chan_cfgs") or {}
    dn_dw_map = spec_doc.get("dn_delta_w") or {}
    for Li in sorted(set(dn_chan_cfgs.keys()) | set(dn_dw_map.keys())):
        layer = engine.layers[int(Li)]
        if int(Li) not in folder._pristine_dn:
            folder._pristine_dn[int(Li)] = layer.linear_attn.out_proj.weight.detach().cpu().clone()
        W0 = folder._pristine_dn[int(Li)].to(device=engine.device, dtype=torch.float64)
        W_f64, _ = compute_folded_dn_weight_f64(W0, dn_chan_cfgs.get(Li), dn_dw_map.get(Li))
        layer.linear_attn.out_proj.weight.copy_(W_f64.to(engine.dtype))
        folder._dirty_dn.add(int(Li))

    cov_cache_p = out_dir / f"_cached_phase2_covs_{oracle_name}.pt"
    assert cov_cache_p.exists(), f"Run forge_pafc_sub3b_bf16.py first to cache {cov_cache_p}!"
    harv_pur = torch.load(cov_cache_p, map_location="cpu", weights_only=False)
    print(f"[PHASE 3 LADDER] Loaded cached 40L covariances -> {cov_cache_p.name} (Raw Irred={raw_irred:.4f})", flush=True)

    dev = engine.device
    dt = engine.dtype
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ladder_rows: Dict[str, Any] = {}

    def _run_rung(rung_name: str, bb_kwargs: Dict[str, Any], build_ops_fn: Any) -> Dict[str, Any]:
        t_r = time.time()
        fac = factorize_backbone_groups(engine, harv_pur["covs"], **bb_kwargs)
        ops: Dict[int, nn.Module] = build_ops_fn()
        for L in ops:
            ops[L] = ops[L].to(dev).eval()
        hk = CoreOpsPluginHooks(engine, ops)
        t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
        p3 = runner.run_part3_audit(hk, t36, raw_g0_breakdown=raw_g0_bd, fast_fail=False, always_full=True, run_balanced_binding=False)
        soc = p3.pop("v17_socratic", None) or runner.run_v17_socratic(hooks=hk)
        gl_cf = regrade_glk64_claim_first(p3, engine, runner)["buckets_claim_first"]
        cf = eval_cf_matrix_6x2_1f(engine, hooks=hk)
        nat_s = eval_strict_conjunctive_native_tool(engine, runner, hooks=hk)["strict_conjunctive"]

        bb_t = _extract_backbone_tensors_from_engine(engine, ops)
        # Deduplicate shared band keys for exact serialized float param sum!
        nl_seen: Dict[str, int] = {}
        for L, op in ops.items():
            for ek, ev in op.export_tensors(f"core_ops.L{L:02d}").items():
                if ek not in nl_seen and ev.is_floating_point():
                    nl_seen[ek] = int(ev.numel())
        bb_p = sum(int(t.numel()) for t in bb_t.values() if t.is_floating_point())
        nl_p = sum(nl_seen.values())
        tot_p = bb_p + nl_p
        tot_B = round(tot_p / 1e9, 4)
        ar8 = p3["glk64_arith"]["arith8_math"]
        ir = float(t36["Irred_Core_p"])
        eos = float(t36["EOS_p"])
        passes_zero_tradeoff = bool(ir >= raw_irred and eos >= 0.95 and str(ar8) == "8/8")

        print(
            f"  [LADDER {rung_name:24s}] ({time.time()-t_r:5.1f}s) TOTAL={tot_B:.3f}B (bb={bb_p/1e9:.3f}B, nl={nl_p/1e9:.3f}B) | "
            f"Ir={ir:.4f}(Raw={raw_irred:.4f}) EOS={eos:.4f} Ar8={ar8} PASS={passes_zero_tradeoff} | "
            f"GLk={gl_cf} | NT={nat_s['td_score']}/{nat_s['fict_nat_score']} | Soc={soc['summary']['all9']}(r4={soc['summary']['max_core_rep4']})",
            flush=True,
        )
        ckpt_path = None
        if passes_zero_tradeoff:
            ckpt_path = ckpt_dir / f"cale_rcm_{rung_name}_{tot_B:.2f}B_bf16.safetensors"
            man = save_cold_standalone_rcm(
                ckpt_path, engine.text_cfg, bb_t, ops,
                {
                    "rung": rung_name, "oracle_source": oracle_name,
                    "pillar1_hard_exit_passed": bool(p1_pass),
                    "pillar1_hard_exit_detail": spec_doc.get("hard_exit", {}),
                    "zero_tradeoff_pass": True, "top_k": int(engine.top_k),
                },
            )
            print(f"    -> EXPORTED ZERO-TRADEOFF PURE-BF16 CHECKPOINT: {ckpt_path} ({man['total_B']:.4f}B, {man['size_MB']} MB)!", flush=True)

        restore_backbone_groups(engine, fac["saved"])
        for L in list(ops.keys()):
            del ops[L]
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {
            "total_B": tot_B, "bb_B": round(bb_p / 1e9, 4), "nl_B": round(nl_p / 1e9, 4),
            "Irred": ir, "EOS": eos, "arith8": ar8, "zero_tradeoff_pass": passes_zero_tradeoff,
            "glk64_cf": gl_cf, "native_tool_strict": nat_s, "socratic": _compact_socratic_full(soc),
            "cf_summary": cf["summary"], "ckpt_path": str(ckpt_path) if ckpt_path else None,
        }

    # Rung 1 (~1.55B, < 2.0B): Adaptive purified CRPM-SVD (`L00-15: 24/16`, `L16-23: 12/8`, `L24-39: W_0 r=96`)
    ladder_rows["R1_Sub2B_AdaptCRPM"] = _run_rung(
        "R1_Sub2B_AdaptCRPM",
        dict(emb_rank=512, lm_rank=640, dn_qkv_rank=640, dn_z_rank=448, dn_out_rank=448, fa_q_rank=448, fa_gate_rank=192, fa_o_rank=480, hc_rank=48),
        lambda: {
            L: (
                fit_purified_crpm_layer_f64(harv_pur["nl_X"][L], harv_pur["nl_Y_moe"][L], engine.moe_bf16[L], engine.layers[L].mlp.gate.weight, mode="per_expert_svd", r_gu=24, r_dn=16, top_k=int(engine.top_k), out_dtype=dt)
                if L < 16
                else (
                    fit_purified_crpm_layer_f64(harv_pur["nl_X"][L], harv_pur["nl_Y_moe"][L], engine.moe_bf16[L], engine.layers[L].mlp.gate.weight, mode="per_expert_svd", r_gu=12, r_dn=8, top_k=int(engine.top_k), out_dtype=dt)
                    if L < 24
                    else fit_purified_crpm_layer_f64(harv_pur["nl_X"][L], harv_pur["nl_Y_moe"][L], None, None, mode="w0_only", r0=96, out_dtype=dt)
                )
            )
            for L in range(40)
        },
    )

    # Rung 2 (~1.12B, < 1.5B): Tight Adaptive CRPM-SVD (`L00-11: 16/12`, `L12-19: 8/6`, `L20-39: W_0 r=64`)
    ladder_rows["R2_Sub1p5B_TightCRPM"] = _run_rung(
        "R2_Sub1p5B_TightCRPM",
        dict(emb_rank=384, lm_rank=512, dn_qkv_rank=512, dn_z_rank=384, dn_out_rank=384, fa_q_rank=384, fa_gate_rank=160, fa_o_rank=384, hc_rank=32),
        lambda: {
            L: (
                fit_purified_crpm_layer_f64(harv_pur["nl_X"][L], harv_pur["nl_Y_moe"][L], engine.moe_bf16[L], engine.layers[L].mlp.gate.weight, mode="per_expert_svd", r_gu=16, r_dn=12, top_k=int(engine.top_k), out_dtype=dt)
                if L < 12
                else (
                    fit_purified_crpm_layer_f64(harv_pur["nl_X"][L], harv_pur["nl_Y_moe"][L], engine.moe_bf16[L], engine.layers[L].mlp.gate.weight, mode="per_expert_svd", r_gu=8, r_dn=6, top_k=int(engine.top_k), out_dtype=dt)
                    if L < 20
                    else fit_purified_crpm_layer_f64(harv_pur["nl_X"][L], harv_pur["nl_Y_moe"][L], None, None, mode="w0_only", r0=64, out_dtype=dt)
                )
            )
            for L in range(40)
        },
    )

    # Rung 3 (~0.83B, < 1.0B): Strict Opaque CChartSwi (`0` experts, `0` routers, `0` shared_expert!)
    ladder_rows["R3_Sub1B_OpaqueChartSwi"] = _run_rung(
        "R3_Sub1B_OpaqueChartSwi",
        dict(emb_rank=384, lm_rank=512, dn_qkv_rank=512, dn_z_rank=384, dn_out_rank=384, fa_q_rank=384, fa_gate_rank=160, fa_o_rank=384, hc_rank=32),
        lambda: {
            L: (
                fit_cchartswi_f64(harv_pur["nl_X"][L], harv_pur["nl_Y_tot"][L], r_in=256, r_out=256, G=8, H_c=128, r0=128, out_dtype=dt)
                if L < 20
                else fit_cchartswi_f64(harv_pur["nl_X"][L], harv_pur["nl_Y_tot"][L], r_in=192, r_out=192, G=4, H_c=64, r0=64, out_dtype=dt)
            )
            for L in range(40)
        },
    )

    # Rung 4 (~0.46B, < 500M Stretch!): 5-Band Shared-Basis BandSharedSubspaceNLOp + Ultra-Compact Backbone!
    def _build_band_shared_40l() -> Dict[int, nn.Module]:
        ops_all: Dict[int, nn.Module] = {}
        bands = [
            ("b0_00_07", list(range(0, 8)),   224, 224, 160, 48),
            ("b1_08_15", list(range(8, 16)),  224, 224, 160, 48),
            ("b2_16_23", list(range(16, 24)), 192, 192, 128, 32),
            ("b3_24_31", list(range(24, 32)), 160, 160, 64,  24),
            ("b4_32_39", list(range(32, 40)), 160, 160, 64,  24),
        ]
        for bkey, blays, ri, ro, hl, r0_b in bands:
            ops_all.update(
                fit_band_shared_nl_band_f64(
                    harv_pur["nl_X"], harv_pur["nl_Y_tot"], blays,
                    band_key=bkey, r_in=ri, r_out=ro, H_l=hl, r0=r0_b, out_dtype=dt,
                )
            )
        return ops_all

    ladder_rows["R4_Sub500M_BandSharedNL"] = _run_rung(
        "R4_Sub500M_BandSharedNL",
        dict(emb_rank=256, lm_rank=256, dn_qkv_rank=256, dn_z_rank=192, dn_out_rank=192, fa_q_rank=256, fa_gate_rank=128, fa_o_rank=256, hc_rank=16),
        _build_band_shared_40l,
    )

    pristine_chk = folder.restore_pristine(verify_exact=True)
    assert pristine_chk["byte_exact_restored"], f"Pristine restore mismatch: {pristine_chk}"

    out_path = out_dir / "forge_phase3_ladder_bf16.json"
    _atomic_json_save(
        out_path,
        {
            "phase": "phase3_extreme_compression_ladder_bf16",
            "elapsed_s": round(time.time() - t0, 1),
            "oracle_source": oracle_name,
            "pillar1_hard_exit_passed": bool(p1_pass),
            "raw_irred": raw_irred,
            "ladder_rows": ladder_rows,
            "pristine_restore_verified": pristine_chk,
        },
    )
    print(f"[forge_phase3_ladder_bf16] Saved -> {out_path} in {time.time()-t0:.1f}s!", flush=True)


def run_smoke() -> None:
    enforce_exact_det(0)
    torch.manual_seed(0)
    toy = ToyHCModel(vocab_size=64, d_model=32, hc=4, seed=777)
    cal_seqs = [[int(x) for x in torch.randint(1, 60, (12,)).tolist()] for _ in range(16)]
    harv = harvest_calibration_covariances_and_nl(toy, cal_seqs, pad_id=0, max_nl_tokens_per_layer=160)
    ops = fit_band_shared_nl_band_f64(harv["nl_X"], harv["nl_Y_tot"], [0, 1], band_key="b0", r_in=12, r_out=12, H_l=8, r0=4, out_dtype=torch.float32)
    for L, op in ops.items():
        z0 = torch.zeros(2, 32)
        assert float(op(z0, None, exact_m1=True).abs().max().item()) == 0.0, f"no_dc fail on L{L}"
        x1 = torch.randn(4, 32)
        y1 = op(x1, None, exact_m1=True)
        y3 = op(3.0 * x1, None, exact_m1=True)
        assert float((y3 - 3.0 * y1).abs().max().item()) < 1e-4, "Degree-1 homogeneity fail!"
    print("[forge_phase3_ladder SMOKE PASS] BandSharedSubspaceNLOp exact 0.0 no_dc & degree-1 OOD scaling verified!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--oracle_spec", type=str, default="/content/us_out/pafc_pillar1_locked_oracle_spec.pt")
    ap.add_argument("--allow_pareto_oracle", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
    else:
        run_phase3_ladder(Path(args.oracle_spec), Path(args.cache_dir), Path(args.out_dir), allow_pareto_oracle=bool(args.allow_pareto_oracle))
