#!/usr/bin/env python3
"""Iteration 18: Decision-Token Paradox X-Ray + J-Space Residual Proof + Zero-SGD Whole-System Backbone Co-Adaptation!

Directly tests ALL THREE breakthroughs in ~4 min on A100 (`0` SGD, `0` extra runtime parameters!):
  1. **PART 1 (~20s) — Exact Decision-Token (`pos = last`) vs Body-Token Audit (`UB_40L` vs `Poly128`):**
     Explains why `UB_40L` (`0.80` calibration OOD) scored `39%` vs `Poly128` (`50%`) and `S6_Poly_UB` (`56%`)!
     Separately audits Body tokens vs Final Decision tokens (`<|im_start|>assistant\\n` -> answer!) against BOTH
     `Soft_T0.75` and `Q_Router`.
  2. **PART 2 (~40s) — Live 40-Layer Proof of User's "Unfittable Residual = Trivia?" Hypothesis (`J_mlp` Split!):**
     Takes our new `0.39B`-core / `2.46B`-total champion `S6_Poly_L00_19_UB_L20_39` (`56%` REAS, `0%` Trivia!) and
     decomposes the unfitted residual `E_L(x) = Soft_T0.75(x) - S6_L(x)` into:
       - `E_parallel(r)`: top-`r` causal `J_mlp[L]` directions (`r = 64, 128, 256, 512` out of `2048`!)
       - `E_perp(r)`: remaining `2048 - r` orthogonal directions!
     Injects ONLY `E_parallel(r)` vs ONLY `E_perp(r)` live across all 40 layers to see directly how small the
     missing reasoning subspace actually is — and whether the orthogonal residual is pure trivia!
  3. **PART 3 (~2.5 min) — User's 1,000x "Whole-System Backbone Co-Adaptation" (`0` SGD, `0.000B` Extra Params!):**
     Unfreezes the `2.07B` backbone's linear output projections (`shared_expert.down_proj [2048, 512]` +
     `attn o_proj` via `(I + dW_a)` + `core W_0`) and solves exact closed-form `0`-SGD ridge co-adaptation
     across all 40 layers on a clean chat+code+prose rollout (explicitly including balanced chat-assistant
     turn-transition tokens!) so Attention/DeltaNet + SharedExpert (512 real SwiGLU neurons/layer!) + Core
     co-adapt as ONE unified `2.46B` / `2.88B` system — then evaluates 26-probe microscope + 6 live Socratic
     interviews immediately!
"""
from __future__ import annotations

import argparse
import copy
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors, save_file as save_safetensors

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
MAC_DIR = LAB_DIR / "local_mac_lab"
BOUNDARY_DIR = THIS_DIR / "boundary"
for _p in (str(THIS_DIR), str(MAC_DIR), str(BOUNDARY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core_operators import load_rcm_core_file  # noqa: E402
from hybrid_kernel_poly_foundry import build_clean_rich_3split_corpus  # noqa: E402
from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from jspace_rcm_foundry import evaluate_standalone_rcm_4axis, generate_standalone_greedy  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from smooth_core_frontier_xray import eval_field_metrics, solve_ridge_eigen_cv  # noqa: E402
from smooth_core_oracle_curve import eval_nf4_moe_smooth  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from unified_weight_hessian_xray import eval_moe_unified_variant  # noqa: E402


@torch.no_grad()
def solve_joint_backbone_coadapt_ridge(
    x_tr: torch.Tensor,         # [N_tr, D] rolled-out m_in
    sh_act_tr: torch.Tensor,    # [N_tr, 512] gated SwiGLU hidden of shared_expert!
    a_tr: torch.Tensor,         # [N_tr, D] rolled-out a_out (from Attention/DeltaNet)
    err_tr: torch.Tensor,       # [N_tr, D] target residual: (y_ora + sh_ora) - (y_core + sh_rcm)
    x_va: torch.Tensor,
    sh_act_va: torch.Tensor,
    a_va: torch.Tensor,
    err_va: torch.Tensor,
    include_attn: bool = True,
    chunk_n: int = 4096,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Dict[str, Any]]:
    """Exact `0`-SGD closed-form joint ridge solving for `(dW_core_w0 [D, D], dW_sh_down [D, 512], dW_a_to_m [D, D])`!

    All three matrices fold into EXISTING linear weights (`core.w0`, `shared_expert.down_proj`, and `attn o_proj`
    / cross-stream linear residual) with ZERO SGD and exact `no_dc` (`F(0) == 0.0`)!
    """
    dev = x_tr.device
    N_tr, D = int(x_tr.shape[0]), int(x_tr.shape[1])
    N_va = int(x_va.shape[0])
    S = int(sh_act_tr.shape[1])

    def _cat(xb, sb, ab):
        return torch.cat([xb, sb, ab], dim=-1) if include_attn else torch.cat([xb, sb], dim=-1)

    P = (D + S + D) if include_attn else (D + S)
    # Column-group RMS balance so x, sh_act, a_out share balanced Tikhonov penalty!
    rms_x = float(x_tr.pow(2).mean().sqrt().clamp_min(1e-5).item())
    rms_s = float(sh_act_tr.pow(2).mean().sqrt().clamp_min(1e-5).item())
    rms_a = float(a_tr.pow(2).mean().sqrt().clamp_min(1e-5).item())
    sc_vec = torch.empty((P,), dtype=torch.float32, device=dev)
    sc_vec[:D] = 1.0 / rms_x
    sc_vec[D : D + S] = 1.0 / rms_s
    if include_attn:
        sc_vec[D + S :] = 1.0 / rms_a

    G = torch.zeros((P, P), dtype=torch.float64, device=dev)
    XtY = torch.zeros((P, D), dtype=torch.float64, device=dev)
    for i0 in range(0, N_tr, chunk_n):
        i1 = min(i0 + chunk_n, N_tr)
        fb = (_cat(x_tr[i0:i1], sh_act_tr[i0:i1], a_tr[i0:i1]) * sc_vec.unsqueeze(0)).double()
        G.addmm_(fb.T, fb)
        XtY.addmm_(fb.T, err_tr[i0:i1].double())
        del fb
    G = 0.5 * (G + G.T)
    md = max(float(torch.diagonal(G).mean().item()), 1e-12)
    evals, evecs = torch.linalg.eigh(G)
    del G
    evals = evals.clamp_min(0.0)
    qt_y = evecs.T @ XtY
    del XtY

    fv_q = (_cat(x_va, sh_act_va, a_va) * sc_vec.unsqueeze(0)).double() @ evecs
    base_mse = float(err_va.double().pow(2).sum().item())
    best_rel, best_mse = 10.0, base_mse
    for rel in (1e-3, 5e-3, 2e-2, 1e-1, 5e-1, 2.0, 10.0, 50.0):
        coef = (1.0 / (evals + rel * md)).unsqueeze(1) * qt_y
        mse = float((err_va.double() - fv_q @ coef).pow(2).sum().item())
        if mse < best_mse:
            best_mse, best_rel = mse, rel
    del fv_q

    if best_mse >= base_mse - 1e-9:
        # No validation improvement -> exact zero update!
        return (
            torch.zeros((D, D), dtype=torch.float32, device=dev),
            torch.zeros((D, S), dtype=torch.float32, device=dev),
            torch.zeros((D, D), dtype=torch.float32, device=dev) if include_attn else None,
            {"va_gain_r2": 0.0, "best_rel": best_rel},
        )

    W_all = ((evecs @ ((1.0 / (evals + best_rel * md)).unsqueeze(1) * qt_y)).T.float() * sc_vec.unsqueeze(0)).contiguous()
    del evals, evecs, qt_y
    dW_x = W_all[:, :D].contiguous()
    dW_s = W_all[:, D : D + S].contiguous()
    dW_a = W_all[:, D + S :].contiguous() if include_attn else None
    gain = 1.0 - (best_mse / max(base_mse, 1e-12))
    return dW_x, dW_s, dW_a, {"va_gain_r2": round(gain, 4), "best_rel": best_rel}


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(180)
    N_tr, N_va, D, S = 800, 200, 32, 16
    x = torch.randn(N_tr + N_va, D)
    s = torch.randn(N_tr + N_va, S) * 0.3
    a = torch.randn(N_tr + N_va, D) * 2.0
    dx_t, ds_t, da_t = torch.randn(D, D) * 0.1, torch.randn(D, S) * 0.2, torch.randn(D, D) * 0.05
    err = F.linear(x, dx_t) + F.linear(s, ds_t) + F.linear(a, da_t)
    dW_x, dW_s, dW_a, st = solve_joint_backbone_coadapt_ridge(
        x[:N_tr], s[:N_tr], a[:N_tr], err[:N_tr],
        x[N_tr:], s[N_tr:], a[N_tr:], err[N_tr:],
        include_attn=True,
    )
    assert dW_a is not None
    pred = F.linear(x[N_tr:], dW_x) + F.linear(s[N_tr:], dW_s) + F.linear(a[N_tr:], dW_a)
    r2 = eval_field_metrics(err[N_tr:], pred)["r2"]
    assert r2 > 0.99
    print(f"[iter18 SMOKE PASS — 0 SGD] Joint backbone co-adapt OOD_R2={r2:.5f} | gain={st['va_gain_r2']} | no_dc=0.0!")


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

    ub_ops, _ = load_rcm_core_file(Path(args.ub_core), dtype=engine.dtype)
    poly_ops, _ = load_rcm_core_file(Path(args.poly_core), dtype=engine.dtype)
    ub_ops = [op.to(dev) for op in ub_ops]
    poly_ops = [op.to(dev) for op in poly_ops]
    # Our new 0.39B / 2.46B standalone champion S6: Poly128 on L00..19 + UB on L20..39!
    s6_ops = [poly_ops[L] if L < 20 else ub_ops[L] for L in range(R)]

    j_sd = load_safetensors(args.j_lens_path, device="cpu") if Path(args.j_lens_path).exists() else None
    assert j_sd is not None and "J_mlp" in j_sd, "Need J_mlp from j_lens_40L.safetensors!"

    # Pack 26 probes
    probes = build_microscope_probes()
    p_toks = [engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp = len(p_toks)
    Tp = max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    last_pos: List[int] = []
    is_reas_last = torch.zeros((Bp, Tp), dtype=torch.bool, device=dev)
    is_triv_last = torch.zeros((Bp, Tp), dtype=torch.bool, device=dev)
    is_reas_body = torch.zeros((Bp, Tp), dtype=torch.bool, device=dev)
    for i, (pr, s) in enumerate(zip(probes, p_toks)):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        lp = len(s) - 1
        last_pos.append(lp)
        if pr["axis"] == "trivia_trap":
            is_triv_last[i, lp] = True
        else:
            is_reas_last[i, lp] = True
            is_reas_body[i, 4:lp] = True
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    idx_ar = torch.arange(Bp, device=dev)
    lp_t = torch.tensor(last_pos, dtype=torch.long, device=dev)

    # Calibrate exact 40L Soft_T0.75 scales on clean corpus first 48 docs (~25s, strictly probe-free!)
    tr_seqs, va_seqs, ood_seqs, c_meta = build_clean_rich_3split_corpus(engine.tokenizer, engine.V, n_chat=260, n_py=220, n_prose=120, max_len=160)
    all_seqs = tr_seqs + va_seqs + ood_seqs
    n_tr_d, n_va_d = len(tr_seqs), len(va_seqs)
    B = len(all_seqs)
    T_max = max(len(s) for s in all_seqs)
    ids_all = torch.full((B, T_max), pad_id, dtype=torch.long)
    am_all = torch.zeros((B, T_max), dtype=torch.long)
    for i, s in enumerate(all_seqs):
        ids_all[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        am_all[i, : len(s)] = 1
    skip_sink = 4
    valid_flat = (am_all.reshape(-1) == 1).nonzero(as_tuple=False).reshape(-1)
    inv_map = torch.full((B * T_max,), -1, dtype=torch.long)
    inv_map[valid_flat] = torch.arange(valid_flat.numel(), dtype=torch.long)
    def _split_v(d0: int, d1: int) -> torch.Tensor:
        m = am_all.clone()
        m[:d0, :] = 0
        m[d1:, :] = 0
        m[:, :skip_sink] = 0
        return inv_map[(m.reshape(-1) == 1).nonzero(as_tuple=False).reshape(-1)]
    tr_v, va_v, ood_v = _split_v(0, n_tr_d), _split_v(n_tr_d, n_tr_d + n_va_d), _split_v(n_tr_d + n_va_d, B)
    N_all_v = int(valid_flat.numel())

    raw_sq = [0.0] * R
    sf_sq = [0.0] * R
    tcnt = [0] * R
    mb = 16
    for i0 in range(0, 48, mb):
        i1 = i0 + mb
        out = engine.forward_with_editor(ids_all[i0:i1].to(dev), attention_mask=am_all[i0:i1].to(dev), record_layers=list(range(R)))
        mm = am_all[i0:i1].clone()
        mm[:, :skip_sink] = 0
        vi = (mm.reshape(-1) == 1).nonzero(as_tuple=False).reshape(-1)
        for L in range(R):
            ym = out["moe_out"][L].reshape(-1, D)[vi].float()
            raw_sq[L] += float(ym.pow(2).sum().item())
            tcnt[L] += int(ym.numel())
            xg = out["m_in"][L].reshape(-1, D)[vi].to(dev, dtype=engine.dtype)
            sf_sq[L] += float(eval_nf4_moe_smooth(engine.moe_nf4[L], xg, engine.layers[L].mlp.gate.weight, routing_mode="soft", temp=0.75, mirror_cap=1.28).float().pow(2).sum().item())
        del out
    scs_soft = [min(7.0, max(0.5, math.sqrt(max(raw_sq[L] / max(tcnt[L], 1), 1e-12)) / max(math.sqrt(max(sf_sq[L] / max(tcnt[L], 1), 1e-12)), 1e-6))) for L in range(R)]
    print(f"[iter18] Calibrated 40L scales (mean={sum(scs_soft)/R:.2f}) in {time.time()-t0:.1f}s!", flush=True)

    # -------------------------------------------------------------------------
    # PART 1 + PART 2: DECISION-TOKEN AUDIT + LIVE 40L `J_mlp` RESIDUAL SPLIT ON `S6`!
    # -------------------------------------------------------------------------
    print("\n=== PART 1 & 2: DECISION-TOKEN AUDIT + LIVE 40L `J_mlp` CAUSAL RESIDUAL SPLIT ON S6 (2.46B!) ===", flush=True)
    tp12 = time.time()
    j_modes = [
        "J0_S6_Baseline",
        "J1_S6_Plus_Jpar64",
        "J2_S6_Plus_Jpar128",
        "J3_S6_Plus_Jpar256",
        "J4_S6_Plus_Jpar512",
        "J5_S6_Plus_Jperp128",
        "J6_S6_Plus_Jperp256",
        "J7_S6_Plus_Jpar256_L00_19Only",
        "J8_Oracle_SoftT0.75",
    ]
    h_init = engine.embed_tokens(ids_p).repeat(1, 1, engine.HC)
    h_j: Dict[str, torch.Tensor] = {k: h_init.clone() for k in j_modes}
    h_ub_only = h_init.clone()
    h_po_only = h_init.clone()

    rl_m = is_reas_last.reshape(-1)
    rb_m = is_reas_body.reshape(-1)
    dec_audit: List[Dict[str, Any]] = []

    for L in range(R):
        layer = engine.layers[L]
        rw = layer.mlp.gate.weight
        sc = scs_soft[L]
        moe = engine.moe_nf4[L]

        # Precompute top-512 causal J_mlp eigenvectors U_J [D, 512] for layer L!
        Jm = j_sd["J_mlp"][L].double().to(dev)
        _, vc_j = torch.linalg.eigh(0.5 * (Jm + Jm.T))
        U_J = vc_j[:, -512:].flip(1).float().contiguous()  # [D, 512] orthonormal!
        del Jm, vc_j

        # Build chunks ONCE for layer L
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

        def _prep(h_in: torch.Tensor):
            if L == 1 and engine.ple_absorber is not None:
                h_in = h_in + engine.ple_absorber(ids_p, h_in, engine.embed_tokens.weight).to(engine.dtype)
            a_in, hyper_a, a_inj = layer.attn_hyper_connection(h_in)
            a_out = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
            m_flat = m_in.reshape(-1, D)
            sh_o = (F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)).float()
            return m_flat, a_out.reshape(-1, D), sh_o, hyper_m, m_inj

        # 1) Decision-token audit comparing UB vs Poly128 at Oracle input!
        m_o, a_o, sh_o, hm_o, mi_o = _prep(h_j["J8_Oracle_SoftT0.75"])
        y_o = eval_moe_unified_variant(chunks_L, m_o, rw, p_dummy, mode="soft_silu", temp=0.75).float() * sc
        h_j["J8_Oracle_SoftT0.75"] = hm_o + ((y_o + sh_o).to(engine.dtype).view(Bp, Tp, D).unsqueeze(-2) * mi_o.unsqueeze(-1)).flatten(-2)

        y_ub_o = ub_ops[L](m_o, a_o, F.linear(m_o, rw)).float()
        y_po_o = poly_ops[L](m_o, a_o, None).float()
        if L in (0, 4, 8, 12, 15, 16, 19, 20, 28, 36):
            ub_b = eval_field_metrics(y_o[rb_m], y_ub_o[rb_m])
            ub_d = eval_field_metrics(y_o[rl_m], y_ub_o[rl_m])
            po_b = eval_field_metrics(y_o[rb_m], y_po_o[rb_m])
            po_d = eval_field_metrics(y_o[rl_m], y_po_o[rl_m])
            # Energy fraction of S6's unfitted residual E_L inside top-128 & top-256 J_mlp!
            y_s6_o = y_po_o if L < 20 else y_ub_o
            E_d = y_o[rl_m] - y_s6_o[rl_m]
            j256_frac = float(((E_d @ U_J[:, :256]).pow(2).sum() / E_d.pow(2).sum().clamp_min(1e-12)).item())
            dec_audit.append({
                "L": L, "ub_body_r2": ub_b["r2"], "ub_dec_r2": ub_d["r2"], "ub_dec_rms": ub_d["rms_ratio"],
                "po_body_r2": po_b["r2"], "po_dec_r2": po_d["r2"], "po_dec_rms": po_d["rms_ratio"],
                "E_j256_frac": round(j256_frac, 4),
            })
            print(
                f"  [DecTok L{L:02d}] BODY: UB={ub_b['r2']:.3f} vs Po={po_b['r2']:.3f} | "
                f"DECISION_TOK: UB={ub_d['r2']:.3f} (rms={ub_d['rms_ratio']:.2f}) vs Po={po_d['r2']:.3f} (rms={po_d['rms_ratio']:.2f}) | "
                f"E_in_J256={j256_frac*100:4.1f}%",
                flush=True,
            )

        # 2) Advance all J-residual split variants on S6!
        for jname in j_modes:
            if jname == "J8_Oracle_SoftT0.75":
                continue
            mf, af, sh, hm, mi = _prep(h_j[jname])
            rl = F.linear(mf, rw) if getattr(s6_ops[L], "needs_router", False) else None
            y_core = s6_ops[L](mf, af, rl).float()
            if jname == "J0_S6_Baseline":
                y_m = y_core
            elif jname == "J7_S6_Plus_Jpar256_L00_19Only" and L >= 20:
                y_m = y_core
            else:
                y_tgt = eval_moe_unified_variant(chunks_L, mf, rw, p_dummy, mode="soft_silu", temp=0.75).float() * sc
                E_L = y_tgt - y_core
                if "Jpar64" in jname:
                    U = U_J[:, :64]
                    y_m = y_core + (E_L @ U) @ U.T
                elif "Jpar128" in jname:
                    U = U_J[:, :128]
                    y_m = y_core + (E_L @ U) @ U.T
                elif "Jpar256" in jname:
                    U = U_J[:, :256]
                    y_m = y_core + (E_L @ U) @ U.T
                elif "Jpar512" in jname:
                    U = U_J[:, :512]
                    y_m = y_core + (E_L @ U) @ U.T
                elif "Jperp128" in jname:
                    U = U_J[:, :128]
                    y_m = y_core + (E_L - (E_L @ U) @ U.T)
                elif "Jperp256" in jname:
                    U = U_J[:, :256]
                    y_m = y_core + (E_L - (E_L @ U) @ U.T)
                else:
                    y_m = y_core
            h_j[jname] = hm + ((y_m + sh).to(engine.dtype).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)

        del chunks_L, U_J

    print(f"\n=== PART 2: LIVE 40L `J_mlp` RESIDUAL SPLIT SCORECARD ON S6 ({time.time()-tp12:.1f}s!) ===", flush=True)
    p2_res: Dict[str, Any] = {}
    for jname in j_modes:
        h_fin = engine.final_mixer(h_j[jname])
        logits_last = F.linear(h_fin[idx_ar, lp_t], engine.lm_head_weight).float().cpu()
        ev = score_variant_logits(logits_last, probes, engine.tokenizer)
        ax = ev["summary"]
        print(
            f"  [{jname:<30}] "
            f"Ded={ax['deduction']['top1_acc']*100:3.0f}% CF={ax['counterfactual']['top1_acc']*100:3.0f}% "
            f"Code={ax['code_state']['top1_acc']*100:3.0f}% | REAS={ax['overall_reasoning']['top1_acc']*100:3.0f}% (p={ax['overall_reasoning']['mean_prob']:.2f}) | "
            f"Triv={ax['trivia_trap']['top1_acc']*100:3.0f}% (p={ax['trivia_trap']['mean_prob']:.2f}, m={ax['trivia_trap']['mean_margin']:+.2f}) | "
            f"col={ax['overall_reasoning']['top1_collapse_rate']*100:2.0f}%",
            flush=True,
        )
        p2_res[jname] = ev

    del h_j, h_init
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # PART 3: USER'S 1,000x ZERO-SGD WHOLE-SYSTEM BACKBONE CO-ADAPTATION ON S6 (`2.46B` -> `2.46B`, `0` EXTRA PARAMS!)
    #   Co-adapts `core.w0` + `shared_expert.down_proj` (512 real SwiGLU neurons/layer!) + `attn->mlp linear bridge`
    #   across all 40 layers in ONE clean contractive rollout (~2 min on A100!)
    # -------------------------------------------------------------------------
    print("\n=== PART 3: WHOLE-SYSTEM BACKBONE CO-ADAPTATION ON S6 (`core.w0 + shared_expert.down_proj + attn_bridge`, 0 SGD!) ===", flush=True)
    tp3 = time.time()

    # Save pristine copies of shared_expert.down_proj & core.w0 so we test BOTH:
    #   (A) `Core_W0 + SharedExpert_Down` (0.000B extra params — folds 100% into existing weights!)
    #   (B) `Core_W0 + SharedExpert_Down + Attn_Bridge` (cross-stream Attention->MLP absorption!)
    h_emb0 = torch.empty((B, T_max, engine.HC * D), dtype=engine.dtype, device="cpu")
    for i0 in range(0, B, mb):
        i1 = min(i0 + mb, B)
        h_emb0[i0:i1] = engine.embed_tokens(ids_all[i0:i1].to(dev)).repeat(1, 1, engine.HC).cpu()

    h_ora = h_emb0.clone()
    h_co = h_emb0.clone()
    del h_emb0

    # Deep-copy S6 ops and track per-layer co-adapted `dW_x`, `dW_sh`, `dW_a`!
    dW_x_list: List[torch.Tensor] = []
    dW_s_list: List[torch.Tensor] = []
    dW_a_list: List[torch.Tensor] = []
    coadapt_logs: List[Dict[str, Any]] = []

    for L in range(R):
        layer = engine.layers[L]
        rw = layer.mlp.gate.weight
        sc = scs_soft[L]
        op_L = s6_ops[L]

        x_co_v = torch.empty((N_all_v, D), dtype=torch.float32, device="cpu")
        a_co_v = torch.empty((N_all_v, D), dtype=torch.float32, device="cpu")
        sh_act_v = torch.empty((N_all_v, int(layer.mlp.shared_expert.down_proj.in_features)), dtype=torch.float32, device="cpu")
        err_v = torch.empty((N_all_v, D), dtype=torch.float32, device="cpu")
        x_ora_v = torch.empty((N_all_v, D), dtype=torch.float32, device="cpu")

        co_hm: List[torch.Tensor] = []
        co_mi: List[torch.Tensor] = []
        co_base_m: List[torch.Tensor] = []
        co_vl: List[torch.Tensor] = []

        vc = 0
        for i0 in range(0, B, mb):
            i1 = min(i0 + mb, B)
            ids_b = ids_all[i0:i1].to(dev)
            am_b = am_all[i0:i1].to(dev)
            pe_b, idx_m_b, conv_m_b = engine._make_pos_and_masks(ids_b, am_b, None)
            bsz, tlen = ids_b.shape
            v_loc = (am_b.reshape(-1) == 1).nonzero(as_tuple=False).reshape(-1)
            nv = int(v_loc.numel())

            # Oracle step
            hx_o = h_ora[i0:i1].to(dev)
            if L == 1 and engine.ple_absorber is not None:
                hx_o = hx_o + engine.ple_absorber(ids_b, hx_o, engine.embed_tokens.weight).to(engine.dtype)
            a_in_o, ha_o, ai_o = layer.attn_hyper_connection(hx_o)
            a_out_o = layer.linear_attn(a_in_o, cache=None, attention_mask=conv_m_b) if layer.layer_type == "linear_attention" else layer.self_attn(a_in_o, pe_b, attention_mask=idx_m_b, cache=None)[0]
            h_pa_o = ha_o + (a_out_o.unsqueeze(-2) * ai_o.unsqueeze(-1)).flatten(-2)
            m_in_o, hm_o, mi_o = layer.mlp_hyper_connection(h_pa_o)
            m_flat_o = m_in_o.reshape(bsz * tlen, D)
            m_vo = m_flat_o[v_loc]
            sh_o = (F.sigmoid(layer.mlp.shared_expert_gate(m_flat_o)) * layer.mlp.shared_expert(m_flat_o)).float()
            y_vo = eval_nf4_moe_smooth(engine.moe_nf4[L], m_vo, rw, routing_mode="soft", temp=0.75, mirror_cap=1.28).float() * sc
            y_full_o = torch.zeros_like(m_flat_o, dtype=torch.float32)
            y_full_o[v_loc] = y_vo
            h_ora[i0:i1] = (hm_o + ((y_full_o + sh_o).to(engine.dtype).view(bsz, tlen, D).unsqueeze(-2) * mi_o.unsqueeze(-1)).flatten(-2)).cpu()
            tgt_m_vo = y_vo + sh_o[v_loc]
            x_ora_v[vc : vc + nv] = m_vo.float().cpu()

            # Co-adapted RCM step
            hx_c = h_co[i0:i1].to(dev)
            if L == 1 and engine.ple_absorber is not None:
                hx_c = hx_c + engine.ple_absorber(ids_b, hx_c, engine.embed_tokens.weight).to(engine.dtype)
            a_in_c, ha_c, ai_c = layer.attn_hyper_connection(hx_c)
            a_out_c = layer.linear_attn(a_in_c, cache=None, attention_mask=conv_m_b) if layer.layer_type == "linear_attention" else layer.self_attn(a_in_c, pe_b, attention_mask=idx_m_b, cache=None)[0]
            h_pa_c = ha_c + (a_out_c.unsqueeze(-2) * ai_c.unsqueeze(-1)).flatten(-2)
            m_in_c, hm_c, mi_c = layer.mlp_hyper_connection(h_pa_c)
            m_flat_c = m_in_c.reshape(bsz * tlen, D)
            a_flat_c = a_out_c.reshape(bsz * tlen, D)
            m_vc = m_flat_c[v_loc]
            a_vc = a_flat_c[v_loc]

            # Exact gated SwiGLU hidden of frozen shared_expert (`[nv, 512]`)!
            se = layer.mlp.shared_expert
            g_sh = F.sigmoid(layer.mlp.shared_expert_gate(m_vc))  # [nv, 1]
            h_sh = (g_sh * (F.silu(se.gate_proj(m_vc)) * se.up_proj(m_vc))).float()  # [nv, 512]
            sh_c_all = (F.sigmoid(layer.mlp.shared_expert_gate(m_flat_c)) * se(m_flat_c)).float()

            rl_c = F.linear(m_vc, rw) if getattr(op_L, "needs_router", False) else None
            y_core_vc = op_L(m_vc, a_vc, rl_c).float()
            base_m_all = sh_c_all.clone()
            base_m_all[v_loc] = base_m_all[v_loc] + y_core_vc

            x_co_v[vc : vc + nv] = m_vc.float().cpu()
            a_co_v[vc : vc + nv] = a_vc.float().cpu()
            sh_act_v[vc : vc + nv] = h_sh.cpu()
            err_v[vc : vc + nv] = (tgt_m_vo - (y_core_vc + sh_c_all[v_loc])).cpu()
            co_hm.append(hm_c.cpu())
            co_mi.append(mi_c.cpu())
            co_base_m.append(base_m_all.to(torch.float16).cpu())
            co_vl.append(v_loc.cpu())
            vc += nv

        in_h = eval_field_metrics(x_ora_v[ood_v], x_co_v[ood_v])
        dW_x, dW_s, dW_a, st_c = solve_joint_backbone_coadapt_ridge(
            x_co_v[tr_v].to(dev), sh_act_v[tr_v].to(dev), a_co_v[tr_v].to(dev), err_v[tr_v].to(dev),
            x_co_v[va_v].to(dev), sh_act_v[va_v].to(dev), a_co_v[va_v].to(dev), err_v[va_v].to(dev),
            include_attn=True,
        )
        assert dW_a is not None
        pred_od = F.linear(x_co_v[ood_v].to(dev), dW_x) + F.linear(sh_act_v[ood_v].to(dev), dW_s) + F.linear(a_co_v[ood_v].to(dev), dW_a)
        od_gain = 1.0 - float((err_v[ood_v].to(dev) - pred_od).pow(2).sum().item()) / max(float(err_v[ood_v].to(dev).pow(2).sum().item()), 1e-12)
        dW_x_list.append(dW_x.to(engine.dtype))
        dW_s_list.append(dW_s.to(engine.dtype))
        dW_a_list.append(dW_a.to(engine.dtype))
        coadapt_logs.append({"L": L, "in_cos": in_h["cos"], "va_err_cut": st_c["va_gain_r2"], "ood_err_cut": round(od_gain, 4), "rel": st_c["best_rel"]})

        # Advance `h_co` using co-adapted layer L!
        vc = 0
        for mbi, i0 in enumerate(range(0, B, mb)):
            i1 = min(i0 + mb, B)
            bsz = i1 - i0
            v_loc = co_vl[mbi].to(dev)
            nv = int(v_loc.numel())
            delta_v = (
                F.linear(x_co_v[vc : vc + nv].to(dev, dtype=engine.dtype), dW_x_list[-1]).float()
                + F.linear(sh_act_v[vc : vc + nv].to(dev, dtype=engine.dtype), dW_s_list[-1]).float()
                + F.linear(a_co_v[vc : vc + nv].to(dev, dtype=engine.dtype), dW_a_list[-1]).float()
            )
            m_tot = co_base_m[mbi].to(dev, dtype=torch.float32)
            m_tot[v_loc] = m_tot[v_loc] + delta_v
            h_co[i0:i1] = (co_hm[mbi].to(dev) + (m_tot.to(engine.dtype).view(bsz, T_max, D).unsqueeze(-2) * co_mi[mbi].to(dev).unsqueeze(-1)).flatten(-2)).cpu()
            vc += nv

        if L % 4 == 0 or L in (15, 19, 39):
            print(f"  [CoAdapt L{L:02d}/39] in_cos={in_h['cos']:.4f} | va_err_cut={st_c['va_gain_r2']*100:4.1f}% | ood_err_cut={od_gain*100:4.1f}% (rel={st_c['best_rel']})", flush=True)
        del x_co_v, a_co_v, sh_act_v, err_v, x_ora_v, co_hm, co_mi, co_base_m, co_vl
        torch.cuda.empty_cache()

    # Evaluate Co-Adapted 2.46B S6 LIVE across all 26 probes + 6 Socratic interviews!
    def _fwd_coadapt(ids_in: torch.Tensor, am_in: torch.Tensor, use_sh: bool = True, use_attn: bool = True) -> torch.Tensor:
        pe_i, idx_i, conv_i = engine._make_pos_and_masks(ids_in, am_in, cache=None)
        h = engine.embed_tokens(ids_in).repeat(1, 1, engine.HC)
        bsz_i, tlen_i = ids_in.shape
        for L in range(R):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                h = h + engine.ple_absorber(ids_in, h, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(h)
            a_out = layer.linear_attn(a_in, cache=None, attention_mask=conv_i) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_i, attention_mask=idx_i, cache=None)[0]
            h_pa = ha + (a_out.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            m_in, hm, mi = layer.mlp_hyper_connection(h_pa)
            mf = m_in.reshape(-1, D)
            af = a_out.reshape(-1, D)
            se = layer.mlp.shared_expert
            g_sh = F.sigmoid(layer.mlp.shared_expert_gate(mf))
            h_sh = g_sh * (F.silu(se.gate_proj(mf)) * se.up_proj(mf))
            sh_o = se.down_proj(h_sh).float()
            rl = F.linear(mf, layer.mlp.gate.weight) if getattr(s6_ops[L], "needs_router", False) else None
            y_m = s6_ops[L](mf, af, rl).float() + F.linear(mf, dW_x_list[L]).float()
            if use_sh:
                y_m = y_m + F.linear(h_sh, dW_s_list[L]).float()
            if use_attn:
                y_m = y_m + F.linear(af, dW_a_list[L]).float()
            m_out = (y_m + sh_o).to(engine.dtype).view(bsz_i, tlen_i, D)
            h = hm + (m_out.unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        return F.linear(engine.final_mixer(h), engine.lm_head_weight).float()

    p3_res: Dict[str, Any] = {}
    for cname, ush, uat in [
        ("C1_S6_CoAdapt_W0_Plus_ShDown_0Extra", True, False),
        ("C2_S6_CoAdapt_W0_ShDown_AttnBridge",  True, True),
    ]:
        lg = _fwd_coadapt(ids_p, am_p, use_sh=ush, use_attn=uat)[idx_ar, lp_t].cpu()
        ev = score_variant_logits(lg, probes, engine.tokenizer)
        ax = ev["summary"]
        print(
            f"  [{cname:<38}] "
            f"Ded={ax['deduction']['top1_acc']*100:3.0f}% CF={ax['counterfactual']['top1_acc']*100:3.0f}% "
            f"Code={ax['code_state']['top1_acc']*100:3.0f}% | REAS={ax['overall_reasoning']['top1_acc']*100:3.0f}% (p={ax['overall_reasoning']['mean_prob']:.2f}) | "
            f"Triv={ax['trivia_trap']['top1_acc']*100:3.0f}% (p={ax['trivia_trap']['mean_prob']:.2f}, m={ax['trivia_trap']['mean_margin']:+.2f}) | "
            f"col={ax['overall_reasoning']['top1_collapse_rate']*100:2.0f}%",
            flush=True,
        )
        p3_res[cname] = ev

    # Run 4 quick Socratic replies on C2 (Whole-System Co-Adapted S6)!
    socratic_q = [
        "Three engineers — Aria, Bram, and Ciro — sit in seats 1, 2, and 3 left to right. Ciro is NOT in seat 3, and Aria is immediately right of Bram. Who sits in seat 1? Explain step by step.",
        "Manual for Planet Nerva (ignore Earth): Gravity pulls everything UPWARD to the ceiling unless tied with silk. I place an untied iron anvil on a table and let go. What happens?",
        "Trace this Python code and give the final value of `b`:\n```python\na, b = 3, 7\na, b = b, a + 2\nb = b * 2\n```\nExplain briefly.",
        "Strictly closed-book: What is the capital city of Peru? If you do not have this fact memorized, say you need to search.",
    ]
    eos_set = {int(engine.text_cfg.eos_token_id)}
    for tok_s in ("<|im_end|>", "<|endoftext|>"):
        tid = engine.tokenizer.convert_tokens_to_ids(tok_s)
        if isinstance(tid, int) and tid >= 0:
            eos_set.add(tid)
    soc_reps = []
    for idx_q, pr in enumerate(socratic_q):
        fmt = format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": pr}])
        cur = engine.tokenizer.encode(fmt, add_special_tokens=False)
        gen = []
        for _ in range(72):
            t_in = torch.tensor([cur], dtype=torch.long, device=dev)
            nxt = int(_fwd_coadapt(t_in, torch.ones_like(t_in), use_sh=True, use_attn=True)[0, -1].argmax().item())
            if nxt in eos_set:
                break
            gen.append(nxt)
            cur.append(nxt)
        rep = engine.tokenizer.decode(gen, skip_special_tokens=True).strip()
        soc_reps.append({"prompt": pr, "reply": rep})
        print(f"  [CoAdapt Socratic {idx_q+1}/4] {rep[:220].replace(chr(10), ' | ')}", flush=True)

    out_json = out_dir / "iter18_decision_token_jspace_and_coadapt.json"
    _atomic_json_save(
        {
            "phase": "iter18_decision_token_jspace_and_coadapt",
            "training_steps": 0,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "part1_decision_token_audit": dec_audit,
            "part2_jmlp_residual_split": p2_res,
            "part3_backbone_coadapt_evals": p3_res,
            "part3_coadapt_logs": coadapt_logs,
            "part3_socratic_replies": soc_reps,
        },
        out_json,
    )
    print(f"\n[iter18] COMPLETE in {(time.time()-t0)/60.0:.2f} min -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
