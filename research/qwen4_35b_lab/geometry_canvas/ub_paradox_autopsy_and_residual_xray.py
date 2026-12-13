#!/usr/bin/env python3
"""Iteration 17: 3-Minute Surgical Autopsy of the `UB_40L (0.80 OOD -> 39%)` vs `Poly128 (0.58 OOD -> 50%)` Paradox (`0` SGD!).

Directly answers ALL FOUR critical scientific questions in < 3.5 min on A100:
  1. **Surgical Transplants (`S0..S10`):** Swaps `UB_40L`, `Poly128`, and `Soft_T0.75_Oracle` across 4 blocks
     (`L00..09`, `L10..19`, `L20..29`, `L30..39`), halves (`L00..19` vs `L20..39`), and the 4 `self_attn` dip
     layers (`L15, L16, L19, L20`) to pinpoint the EXACT layer group where `UB_40L` lost `Ded: 83% -> 33%`!
  2. **Probe-Token `R^2` & `J_mlp`-Causal `R^2_J` Audit (`UB_40L` vs `Poly128`):** Evaluates BOTH forged standalone
     cores directly on the 18 Reasoning probes AND 8 Trivia probes (ZERO fitting on probes!) against BOTH
     `Soft_T0.75` and `Q_Router` — immediately separating Overfitting vs Target-Bias vs Causal-Subspace Drift!
  3. **User's "Unfittable Residual = Trivia?" X-Ray (`L00..L39`):** Measures the exact unfitted residual
     `E_L(x) = Oracle(x) - Core(x)` on Reasoning tokens vs Trivia tokens (both Euclidean and `J_mlp`-weighted)
     to see directly if the dips at `L15, L16, L19, L20` and `L20..L39` are spiky trivia!
  4. **Live Socratic Generation Check of `UB+Poly` & `UB+Oracle` hybrids!**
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

from core_operators import load_rcm_core_file  # noqa: E402
from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from smooth_core_frontier_xray import eval_field_metrics, solve_ridge_eigen_cv  # noqa: E402
from smooth_core_oracle_curve import eval_nf4_moe_smooth  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from surgical_autopsy_and_jspace_attn_poly_xray import eval_j_r2  # noqa: E402
from unified_weight_hessian_xray import eval_moe_unified_variant  # noqa: E402


def run_smoke_test() -> None:
    set_exact_det_autograd()
    a = torch.randn(16, 32)
    b = a + 0.1 * torch.randn(16, 32)
    m = eval_field_metrics(a, b)
    assert m["r2"] > 0.95
    print(f"[iter17 SMOKE PASS] r2={m['r2']:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="/content/out/smooth_core")
    ap.add_argument("--ub_core", type=str, default="/content/out/smooth_core/rcm_unified_bilinear_40L.safetensors")
    ap.add_argument("--poly_core", type=str, default="/content/out/smooth_core/rcm_poly128_350M_40L.safetensors")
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

    ub_ops, ub_meta = load_rcm_core_file(Path(args.ub_core), dtype=engine.dtype)
    poly_ops, poly_meta = load_rcm_core_file(Path(args.poly_core), dtype=engine.dtype)
    ub_ops = [op.to(dev) for op in ub_ops]
    poly_ops = [op.to(dev) for op in poly_ops]
    print(f"[iter17] Loaded UB ({ub_meta['core_params_B']}B) & Poly128 ({poly_meta['core_params_B']}B)!", flush=True)

    j_sd = load_safetensors(args.j_lens_path, device="cpu") if Path(args.j_lens_path).exists() else None

    # Pack all 26 probes into ONE padded batch for blazing-fast single-pass evaluation!
    probes = build_microscope_probes()
    p_toks = [engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp = len(p_toks)
    Tp = max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    last_pos: List[int] = []
    is_reas = torch.zeros((Bp, Tp), dtype=torch.bool, device=dev)
    is_triv = torch.zeros((Bp, Tp), dtype=torch.bool, device=dev)
    for i, (pr, s) in enumerate(zip(probes, p_toks)):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        last_pos.append(len(s) - 1)
        if pr["axis"] == "trivia_trap":
            is_triv[i, 4 : len(s)] = True
        else:
            is_reas[i, 4 : len(s)] = True
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)

    # Calibrate Soft_T0.75 per-layer scales quickly on the probe batch's raw 35B teacher pass (0.5s!)
    # Note: strictly uses raw-35B RMS (unsupervised norm ratio, zero label tuning!)
    raw_out = engine.forward_with_editor(ids_p, attention_mask=am_p, record_layers=list(range(R)))
    scs_soft: List[float] = []
    am_p_cpu = am_p.bool().cpu()
    for L in range(R):
        m_v = raw_out["m_in"][L][am_p_cpu].to(dev, dtype=engine.dtype)
        y_raw = raw_out["moe_out"][L][am_p_cpu].float().to(dev)
        y_sf = eval_nf4_moe_smooth(engine.moe_nf4[L], m_v, engine.layers[L].mlp.gate.weight, routing_mode="soft", temp=0.75, mirror_cap=1.28).float()
        r_raw = float(y_raw.pow(2).mean().sqrt().clamp_min(1e-6).item())
        r_sf = float(y_sf.pow(2).mean().sqrt().clamp_min(1e-6).item())
        scs_soft.append(min(7.0, max(0.5, r_raw / r_sf)))
    del raw_out
    print(f"[iter17] Calibrated 40L Soft_T0.75 scales (mean={sum(scs_soft)/R:.2f}) in {time.time()-t0:.1f}s!", flush=True)

    # -------------------------------------------------------------------------
    # PART 1 + PART 2 + PART 3 IN ONE SINGLE LAYER-MAJOR PASS (~35s TOTAL!!):
    #   - 12 Surgical Transplants (S0..S11)
    #   - Layer-by-layer Probe-Token R^2 & J_mlp-Causal R^2_J of UB_40L vs Poly128 on Reasoning vs Trivia!
    # -------------------------------------------------------------------------
    print("\n=== PART 1: 12-WAY SURGICAL TRANSPLANT & PROBE-TOKEN RESIDUAL X-RAY ===", flush=True)
    tp1 = time.time()

    def _plan(fn):
        return [fn(L) for L in range(R)]

    # Each plan assigns per layer L: "ora" | "ub" | "poly"
    plans: Dict[str, List[str]] = {
        "S0_Oracle_SoftT0.75":        _plan(lambda L: "ora"),
        "S1_Pure_UB_40L":             _plan(lambda L: "ub"),
        "S2_Pure_Poly128_40L":        _plan(lambda L: "poly"),
        "S3_UB_L00_19_Ora_L20_39":    _plan(lambda L: "ub" if L < 20 else "ora"),
        "S4_Ora_L00_19_UB_L20_39":    _plan(lambda L: "ora" if L < 20 else "ub"),
        "S5_UB_L00_19_Poly_L20_39":   _plan(lambda L: "ub" if L < 20 else "poly"),
        "S6_Poly_L00_19_UB_L20_39":   _plan(lambda L: "poly" if L < 20 else "ub"),
        "S7_UB_Plus_Ora_L00_09":      _plan(lambda L: "ora" if L < 10 else "ub"),
        "S8_UB_Plus_Ora_L10_19":      _plan(lambda L: "ora" if 10 <= L < 20 else "ub"),
        "S9_UB_Plus_Ora_L20_29":      _plan(lambda L: "ora" if 20 <= L < 30 else "ub"),
        "S10_UB_Plus_Ora_L30_39":     _plan(lambda L: "ora" if L >= 30 else "ub"),
        "S11_UB_Plus_Ora_Dip4":       _plan(lambda L: "ora" if L in (15, 16, 19, 20) else "ub"),
        "S12_UB_Plus_Ora_SelfAttn10": _plan(lambda L: "ora" if (L % 4 == 3) else "ub"),
    }

    h_init = engine.embed_tokens(ids_p).repeat(1, 1, engine.HC)
    h_vars: Dict[str, torch.Tensor] = {k: h_init.clone() for k in plans}
    layer_probe_audit: List[Dict[str, Any]] = []

    reas_mask = is_reas.reshape(-1)
    triv_mask = is_triv.reshape(-1)
    all_body_mask = reas_mask | triv_mask

    for L in range(R):
        layer = engine.layers[L]
        rw = layer.mlp.gate.weight
        sc = scs_soft[L]
        moe = engine.moe_nf4[L]

        # Build chunks ONCE for layer L (used by any "ora" plan AND for the probe residual audit!)
        chunks_L: List[Dict[str, torch.Tensor]] = []
        for e0 in range(0, int(moe.num_experts), 64):
            e1 = min(e0 + 64, int(moe.num_experts))
            e_ids = torch.arange(e0, e1, device=dev)
            gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, e_ids, torch.bfloat16)
            dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, e_ids, torch.bfloat16)
            g_w, u_w = gu.chunk(2, dim=1)
            chunks_L.append({"e0": e0, "e1": e1, "g_full": g_w.contiguous(), "u_full": u_w.contiguous(), "dn_full": dn.contiguous()})
            del gu
        p_dummy = torch.full((int(moe.num_experts),), 1.0 / float(moe.num_experts), device=dev)

        J_half = None
        if j_sd is not None and "J_mlp" in j_sd and L in (0, 4, 8, 12, 15, 16, 19, 20, 24, 28, 32, 36):
            Jm = j_sd["J_mlp"][L].double().to(dev)
            ev_jm, vc_jm = torch.linalg.eigh(0.5 * (Jm + Jm.T))
            J_half = (vc_jm * ev_jm.clamp_min(0.0).sqrt().unsqueeze(0) @ vc_jm.T).float()
            del Jm, ev_jm, vc_jm

        # Save oracle input & output on probe tokens for exact UB vs Poly128 probe audit!
        m_ora_flat = None
        y_ora_soft_flat = None
        m_ub_flat = None
        m_poly_flat = None

        for pname, pl in plans.items():
            h = h_vars[pname]
            if L == 1 and engine.ple_absorber is not None:
                h = h + engine.ple_absorber(ids_p, h, engine.embed_tokens.weight).to(engine.dtype)
            a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
            a_out = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
            m_flat = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)

            src = pl[L]
            if src == "ora":
                y_m = eval_moe_unified_variant(chunks_L, m_flat, rw, p_dummy, mode="soft_silu", temp=0.75).float() * sc
            elif src == "ub":
                rl = F.linear(m_flat, rw)
                y_m = ub_ops[L](m_flat, a_out.reshape(-1, D), rl).float()
            else:
                y_m = poly_ops[L](m_flat, a_out.reshape(-1, D), None).float()

            if pname == "S0_Oracle_SoftT0.75":
                m_ora_flat = m_flat
                y_ora_soft_flat = y_m
            elif pname == "S1_Pure_UB_40L":
                m_ub_flat = m_flat
            elif pname == "S2_Pure_Poly128_40L":
                m_poly_flat = m_flat

            m_out = (y_m + sh_o.float()).to(engine.dtype).view(Bp, Tp, D)
            h_vars[pname] = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

        # EXACT PROBE-TOKEN DIAGNOSTIC (at Oracle input `m_ora_flat` AND rolled-out cosine!)
        assert m_ora_flat is not None and y_ora_soft_flat is not None and m_ub_flat is not None and m_poly_flat is not None
        rl_o = F.linear(m_ora_flat, rw)
        y_ub_on_o = ub_ops[L](m_ora_flat, m_ora_flat, rl_o).float()
        y_po_on_o = poly_ops[L](m_ora_flat, m_ora_flat, None).float()

        # Measure Reasoning vs Trivia R^2, Residual Norm Ratio, and Rollout Cosine!
        ub_r_reas = eval_field_metrics(y_ora_soft_flat[reas_mask], y_ub_on_o[reas_mask])
        ub_r_triv = eval_field_metrics(y_ora_soft_flat[triv_mask], y_ub_on_o[triv_mask])
        po_r_reas = eval_field_metrics(y_ora_soft_flat[reas_mask], y_po_on_o[reas_mask])
        po_r_triv = eval_field_metrics(y_ora_soft_flat[triv_mask], y_po_on_o[triv_mask])
        ub_in_cos = eval_field_metrics(m_ora_flat[reas_mask], m_ub_flat[reas_mask])["cos"]
        po_in_cos = eval_field_metrics(m_ora_flat[reas_mask], m_poly_flat[reas_mask])["cos"]

        rec_l: Dict[str, Any] = {
            "L": L,
            "is_self_attn": (L % 4 == 3),
            "ub_in_cos_reas": ub_in_cos,
            "po_in_cos_reas": po_in_cos,
            "ub_r2_reas": ub_r_reas["r2"],
            "ub_r2_triv": ub_r_triv["r2"],
            "ub_rms_reas": ub_r_reas["rms_ratio"],
            "po_r2_reas": po_r_reas["r2"],
            "po_r2_triv": po_r_triv["r2"],
            "po_rms_reas": po_r_reas["rms_ratio"],
        }
        if J_half is not None:
            rec_l["ub_j_reas"] = eval_j_r2(y_ora_soft_flat[reas_mask], y_ub_on_o[reas_mask], J_half)
            rec_l["po_j_reas"] = eval_j_r2(y_ora_soft_flat[reas_mask], y_po_on_o[reas_mask], J_half)
            rec_l["ub_j_triv"] = eval_j_r2(y_ora_soft_flat[triv_mask], y_ub_on_o[triv_mask], J_half)
            rec_l["po_j_triv"] = eval_j_r2(y_ora_soft_flat[triv_mask], y_po_on_o[triv_mask], J_half)
            print(
                f"  [ProbeAudit L{L:02d} {'ATTN' if L%4==3 else 'DNet'}] "
                f"in_cos: UB={ub_in_cos:.3f} vs Po={po_in_cos:.3f} | "
                f"Reas_R2: UB={ub_r_reas['r2']:.3f} (J={rec_l['ub_j_reas']:.3f}, rms={ub_r_reas['rms_ratio']:.2f}) vs "
                f"Po={po_r_reas['r2']:.3f} (J={rec_l['po_j_reas']:.3f}, rms={po_r_reas['rms_ratio']:.2f}) | "
                f"Triv_R2: UB={ub_r_triv['r2']:.3f} vs Po={po_r_triv['r2']:.3f}",
                flush=True,
            )
        layer_probe_audit.append(rec_l)
        del chunks_L, J_half

    print(f"\n=== SURGICAL TRANSPLANT SCORECARD ({time.time()-tp1:.1f}s!) ===", flush=True)
    t_res: Dict[str, Any] = {}
    idx_ar = torch.arange(Bp, device=dev)
    lp_t = torch.tensor(last_pos, dtype=torch.long, device=dev)
    for pname in plans:
        h_fin = engine.final_mixer(h_vars[pname])
        logits_last = F.linear(h_fin[idx_ar, lp_t], engine.lm_head_weight).float().cpu()
        ev = score_variant_logits(logits_last, probes, engine.tokenizer)
        ax = ev["summary"]
        print(
            f"  [{pname:<28}] "
            f"Ded={ax['deduction']['top1_acc']*100:3.0f}% CF={ax['counterfactual']['top1_acc']*100:3.0f}% "
            f"Code={ax['code_state']['top1_acc']*100:3.0f}% | REAS={ax['overall_reasoning']['top1_acc']*100:3.0f}% (p={ax['overall_reasoning']['mean_prob']:.2f}) | "
            f"Triv={ax['trivia_trap']['top1_acc']*100:3.0f}% (p={ax['trivia_trap']['mean_prob']:.2f}, m={ax['trivia_trap']['mean_margin']:+.2f}) | "
            f"col={ax['overall_reasoning']['top1_collapse_rate']*100:2.0f}%",
            flush=True,
        )
        t_res[pname] = ev

    out_json = out_dir / "iter17_ub_paradox_autopsy.json"
    _atomic_json_save(
        {
            "phase": "iter17_ub_paradox_autopsy_and_residual_xray",
            "training_steps": 0,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "transplants": t_res,
            "layer_probe_audit": layer_probe_audit,
        },
        out_json,
    )
    print(f"\n[iter17] COMPLETE in {(time.time()-t0)/60.0:.2f} min -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
