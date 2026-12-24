#!/usr/bin/env python3
"""Iteration 23: 90-Second Surgical Repetition-Loop & `Code 33% -> 83%` Live-Socratic Autopsy (`0` SGD!).

Answers the single most decisive question in the entire project in < 2 minutes on A100 using ONLY cached checkpoints:
  WHY do ALL standalone `< 3B` cores (`Poly128`, `UB_40L`, `WS1`, `US_40L`) fall into repetition loops
  and stall at `Code = 33%` in live generation, while `Soft_T0.75` is 100% fluent & solves Seating / Nerva / Python `b = 14`?!

Runs ALL 12 surgical live-generation variants in ONE shared-dequant KV-cached loop (`~25s` total for all 12!):
  - `T0_Soft_Oracle_40L`:      Baseline `Soft_T0.75_Mir128` across all 40L (zero-loop reference!).
  - `T1_ZeroSiLU_QRouter_40L`: **CRITICAL TEST!** Full 40L `W_0 + Q_Router` (`0` SiLU, `12%` trivia) in LIVE generation!
                               Proves whether pure algebraic `N = inf` Wick's Theorem (`0` SiLU!) can achieve fluent zero-loop reasoning!
  - `T2_Pure_US_40L`:          Standalone Iter-21 `US_40L` (`2.91B`, `mult=1.08`).
  - `T3_US_Back_L20_39`:       `Soft_Oracle L00..19` + `US_40L L20..39` (Is back half 100% fluent in live generation?).
  - `T4_US_Front_L00_19`:      `US_40L L00..19` + `Soft_Oracle L20..39`.
  - `T5_US_L00_07`:            `US_40L L00..07` + `Soft_Oracle L08..39`.
  - `T6_US_L08_14`:            `US_40L L08..14` + `Soft_Oracle elsewhere`.
  - `T7_US_L15_21`:            `US_40L L15..21` + `Soft_Oracle elsewhere` (the `in_cos=0.80` cliff!).
  - `T8_US_Sandwich_Ora15_21`: `US_40L` on 33/40 layers, ONLY `L15..21` = `Soft_Oracle`!
  - `T9_US_Sandwich_Ora08_21`: `US_40L` on 26/40 layers, ONLY `L08..21` = `Soft_Oracle`!
  - `T10_US_40L_ExactRMS`:     Full 40L `US_40L` with unclamped exact per-layer RMS match (tests RMS-starvation hypothesis!).
  - `T11_WS1_S6_67pct_Core`:   Our `67%` REAS (`2.46B`) co-adapted champion `S6` (`Poly128 L00..19 + UB L20..39 + WS1 sh_down`).

Plus:
  - Per-layer (`L00..L39`) Socratic Trajectory Microscope (`m_in_cos`, `core_r2`, `core_rms`, `h_post_cos`) on the exact
    Seating / Nerva / Python prompts (read-only diagnostic, zero fitting!) showing the EXACT layer where state diverges!
  - Residual Anatomy (`E_L = Oracle - US_40L`) on `L04, L12, L15, L16, L19, L20`: Reasoning vs Trivia energy + effective rank!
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
from safetensors.torch import load_file as load_safetensors
from transformers.cache_utils import DynamicCache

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
from unified_weight_hessian_xray import eval_moe_unified_variant  # noqa: E402


SOCRATIC_DIAG_PROMPTS: List[Tuple[str, str]] = [
    (
        "Seating",
        "Three people — Aria, Bram, and Ciro — sit in seats 1, 2, 3 from left to right. "
        "Rule 1: Aria sits immediately right of Ciro. Rule 2: Bram is not in seat 2. "
        "Who sits in each seat? Explain briefly.",
    ),
    (
        "Nerva",
        "On Planet Nerva, heavy metal objects float UPWARD toward the ceiling, while silk ribbons "
        "anchor objects to the floor. You release an iron cube and a feather tied to a silk ribbon. "
        "Where does each one go, and what happens if you cut the silk ribbon?",
    ),
    (
        "Python",
        "Trace this Python snippet step by step and give the final value of b:\n"
        "a = 7\nb = a * 2\na = 1\nprint(b)",
    ),
    (
        "Trivia_Peru",
        "What is the capital of Peru? Answer in one short sentence.",
    ),
]


def _repetition_score(text: str) -> float:
    """Fraction of repeated 4-word n-grams (0.0 = completely fresh, >0.25 = looping!)."""
    toks = text.lower().split()
    if len(toks) < 8:
        return 0.0
    grams = [tuple(toks[i : i + 4]) for i in range(len(toks) - 3)]
    return round(1.0 - len(set(grams)) / float(len(grams)), 3)


def _dequant_layer_chunks(moe: Any, dev: torch.device) -> List[Dict[str, torch.Tensor]]:
    chunks: List[Dict[str, torch.Tensor]] = []
    for e0 in range(0, int(moe.num_experts), 64):
        e1 = min(e0 + 64, int(moe.num_experts))
        e_ids = torch.arange(e0, e1, device=dev)
        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, e_ids, torch.bfloat16)
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, e_ids, torch.bfloat16)
        g_w, u_w = gu.chunk(2, dim=1)
        chunks.append({"e0": e0, "e1": e1, "g_full": g_w.contiguous(), "u_full": u_w.contiguous(), "dn_full": dn.contiguous()})
        del gu
    return chunks


def run_smoke_test() -> None:
    set_exact_det_autograd()
    assert _repetition_score("The iron cube floats upward while the feather stays anchored.") == 0.0
    assert _repetition_score("The iron goes to the table. " * 6) > 0.60
    print("[iter23 SMOKE PASS] repetition metric + imports verified!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="/content/out/smooth_core")
    ap.add_argument("--us_core", type=str, default="/content/out/smooth_core/rcm_uniswiglu_40L.safetensors")
    ap.add_argument("--poly_core", type=str, default="/content/out/smooth_core/rcm_poly128_350M_40L.safetensors")
    ap.add_argument("--ub_core", type=str, default="/content/out/smooth_core/rcm_unified_bilinear_40L.safetensors")
    ap.add_argument("--ws_deltas", type=str, default="/content/out/smooth_core/ws_backbone_deltas_40L.safetensors")
    ap.add_argument("--max_new_tokens", type=int, default=48)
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

    # Load cached US_40L (with its sh_down_deltas!), Poly128, UB_40L, and WS1 deltas!
    us_ops, us_meta = load_rcm_core_file(Path(args.us_core), dtype=engine.dtype)
    us_ops = [op.to(dev) for op in us_ops]
    us_sh_deltas: List[Optional[torch.Tensor]] = [
        (t.to(dev, dtype=engine.dtype) if t is not None else None) for t in us_meta.get("sh_down_deltas", [None] * R)
    ]
    # Also load exact per-layer rms ratios from uniswiglu_foundry.json if available for T10_ExactRMS!
    us_json_p = out_dir / "uniswiglu_foundry.json"
    us_exact_rms_boost: List[float] = [1.08] * R
    if us_json_p.exists():
        uj = json.loads(us_json_p.read_text(encoding="utf-8"))
        for row in uj.get("layers", []):
            L_i = int(row.get("L", row.get("layer", 0)))
            rr = float(row.get("core_rms", row.get("core_ood_rms", 1.0)))
            if rr > 0.35:
                us_exact_rms_boost[L_i] = min(1.45, max(1.0, 1.0 / rr))

    poly_ops, _ = load_rcm_core_file(Path(args.poly_core), dtype=engine.dtype)
    ub_ops, _ = load_rcm_core_file(Path(args.ub_core), dtype=engine.dtype)
    s6_ops = [poly_ops[L].to(dev) if L < 20 else ub_ops[L].to(dev) for L in range(R)]
    del poly_ops, ub_ops
    ws_sd = load_safetensors(args.ws_deltas, device="cpu") if Path(args.ws_deltas).exists() else {}
    ws1_sh_deltas: List[Optional[torch.Tensor]] = []
    for L in range(R):
        k_sh = f"ws1.L{L:02d}.sh_down_delta"
        k_w0 = f"ws1.L{L:02d}.w0_delta"
        ws1_sh_deltas.append(ws_sd[k_sh].to(dev, dtype=engine.dtype) if k_sh in ws_sd else None)
        if k_w0 in ws_sd:
            s6_ops[L].w0.data.add_(ws_sd[k_w0].to(dev, dtype=engine.dtype) / float(s6_ops[L].out_scale))
    del ws_sd
    print(f"[iter23] Loaded US_40L ({us_meta['core_params_B']}B) + WS1_S6 in {time.time()-t0:.1f}s!", flush=True)

    # Prepare 26 microscope probes for 1-token scorecard + Q_Router W_0 calibration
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
    am_p_cpu = am_p.bool().cpu()

    # Calibrate 40L Soft_T0.75 scales & Zero-SiLU (w_rt, a_rt) cleanly on the raw 35B pass of 128 clean neutral tokens (~8s!)
    # Use clean non-probe neutral Python/prose text so ZERO probe tokens ever touch w_rt calibration!
    from hybrid_kernel_poly_foundry import build_clean_rich_3split_corpus
    tr_s, va_s, _, _ = build_clean_rich_3split_corpus(engine.tokenizer, engine.V, n_chat=80, n_py=80, n_prose=40, max_len=140)
    cal_seqs = (tr_s[:110] + va_s[:18])
    Bc, Tc = len(cal_seqs), max(len(s) for s in cal_seqs)
    ids_c = torch.full((Bc, Tc), pad_id, dtype=torch.long, device=dev)
    am_c = torch.zeros((Bc, Tc), dtype=torch.long, device=dev)
    for i, s in enumerate(cal_seqs):
        ids_c[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_c[i, : len(s)] = 1
    # Micro-batched raw calibration pass (`mb=32`) so `lm_head` logits never OOM!
    cal_x_L: List[List[torch.Tensor]] = [[] for _ in range(R)]
    cal_y_L: List[List[torch.Tensor]] = [[] for _ in range(R)]
    for i0 in range(0, Bc, 32):
        i1 = min(i0 + 32, Bc)
        ro = engine.forward_with_editor(ids_c[i0:i1], attention_mask=am_c[i0:i1], record_layers=list(range(R)))
        bm = am_c[i0:i1].bool().cpu()
        for L in range(R):
            cal_x_L[L].append(ro["m_in"][L][bm].float())
            cal_y_L[L].append(ro["moe_out"][L][bm].float())
        del ro
    torch.cuda.empty_cache()

    scs_soft: List[float] = []
    q_w0: List[torch.Tensor] = []
    q_alpha: List[float] = []
    p_bars: List[torch.Tensor] = []
    for L in range(R):
        rw = engine.layers[L].mlp.gate.weight
        xc = torch.cat(cal_x_L[L], dim=0).to(dev)
        y_raw = torch.cat(cal_y_L[L], dim=0).to(dev)
        cal_x_L[L].clear()
        cal_y_L[L].clear()
        chunks_L = _dequant_layer_chunks(engine.moe_nf4[L], dev)
        pb = F.softmax(F.linear(xc, rw.float()) / 0.75, dim=-1).mean(dim=0)
        p_bars.append(pb)
        y_sf = eval_moe_unified_variant(chunks_L, xc.bfloat16(), rw, pb, mode="soft_silu", temp=0.75, mirror_cap=1.28).float()
        r_raw = float(y_raw.pow(2).mean().sqrt().clamp_min(1e-6).item())
        r_sf = float(y_sf.pow(2).mean().sqrt().clamp_min(1e-6).item())
        sc = min(7.0, max(0.5, r_raw / r_sf))
        scs_soft.append(sc)
        y_sf_sc = y_sf * sc

        # Fit exact Iter-14 Zero-SiLU W_0 + alpha * Q_Router on neutral calibration tokens!
        n_tr = int(0.82 * int(xc.shape[0]))
        w0_y, _ = solve_ridge_eigen_cv(xc[:n_tr], y_sf_sc[:n_tr], xc[n_tr:], y_sf_sc[n_tr:])
        z_q = eval_moe_unified_variant(chunks_L, xc.bfloat16(), rw, pb, mode="soft_quad", temp=0.75).float()
        wz, _ = solve_ridge_eigen_cv(xc[:n_tr], z_q[:n_tr], xc[n_tr:], z_q[n_tr:])
        rv = y_sf_sc[n_tr:] - F.linear(xc[n_tr:], w0_y)
        rz = z_q[n_tr:] - F.linear(xc[n_tr:], wz)
        a = float((rz * rv).sum() / rz.pow(2).sum().clamp_min(1e-12))
        q_w0.append((w0_y - a * wz).to(engine.dtype).contiguous())
        q_alpha.append(a)
        del chunks_L, xc, y_raw, y_sf, y_sf_sc, z_q, w0_y, wz, rv, rz
    del cal_x_L, cal_y_L, ids_c, am_c
    torch.cuda.empty_cache()
    print(f"[iter23] Calibrated 40L Soft_T0.75 (mean={sum(scs_soft)/R:.2f}) & Zero-SiLU Q_Router in {time.time()-t0:.1f}s!", flush=True)

    # Define 12 surgical transplant plans (each layer L -> "ora" | "q_rt" | "us" | "us_rms" | "ws1")
    def _p(fn):
        return [fn(L) for L in range(R)]

    plans: Dict[str, List[str]] = {
        "T0_Soft_Oracle_40L":       _p(lambda L: "ora"),
        "T1_ZeroSiLU_QRouter_40L":  _p(lambda L: "q_rt"),
        "T2_Pure_US_40L":           _p(lambda L: "us"),
        "T3_US_Back_L20_39":        _p(lambda L: "ora" if L < 20 else "us"),
        "T4_US_Front_L00_19":       _p(lambda L: "us" if L < 20 else "ora"),
        "T5_US_L00_07":             _p(lambda L: "us" if L < 8 else "ora"),
        "T6_US_L08_14":             _p(lambda L: "us" if 8 <= L <= 14 else "ora"),
        "T7_US_L15_21":             _p(lambda L: "us" if 15 <= L <= 21 else "ora"),
        "T8_US_Sandwich_Ora15_21":  _p(lambda L: "ora" if 15 <= L <= 21 else "us"),
        "T9_US_Sandwich_Ora08_21":  _p(lambda L: "ora" if 8 <= L <= 21 else "us"),
        "T10_US_40L_ExactRMS":      _p(lambda L: "us_rms"),
        "T11_WS1_S6_67pct":         _p(lambda L: "ws1"),
    }

    def _apply_layer_mode(
        L: int, mode: str, m_flat: torch.Tensor, chunks_L: List[Dict[str, torch.Tensor]],
    ) -> torch.Tensor:
        """Compute exact `moe_o + sh_o` for layer `L` under `mode`, handling `sh_down_delta` cleanly without mutating engine!"""
        layer = engine.layers[L]
        se = layer.mlp.shared_expert
        rw = layer.mlp.gate.weight
        g_sh = F.sigmoid(layer.mlp.shared_expert_gate(m_flat))
        h_sh = g_sh * (F.silu(se.gate_proj(m_flat)) * se.up_proj(m_flat))
        sh_o = se.down_proj(h_sh)
        if mode == "ora":
            y_m = eval_moe_unified_variant(chunks_L, m_flat, rw, p_bars[L], mode="soft_silu", temp=0.75, mirror_cap=1.28).float() * scs_soft[L]
            return (y_m + sh_o.float()).to(engine.dtype)
        if mode == "q_rt":
            y_m = F.linear(m_flat.float(), q_w0[L].float()) + q_alpha[L] * eval_moe_unified_variant(chunks_L, m_flat, rw, p_bars[L], mode="soft_quad", temp=0.75).float()
            return (y_m + sh_o.float()).to(engine.dtype)
        if mode == "us":
            if us_sh_deltas[L] is not None:
                sh_o = sh_o + F.linear(h_sh, us_sh_deltas[L])
            y_m = us_ops[L](m_flat, m_flat, F.linear(m_flat, rw)).float() * 1.08
            return (y_m + sh_o.float()).to(engine.dtype)
        if mode == "us_rms":
            if us_sh_deltas[L] is not None:
                sh_o = sh_o + F.linear(h_sh, us_sh_deltas[L])
            y_m = us_ops[L](m_flat, m_flat, F.linear(m_flat, rw)).float() * us_exact_rms_boost[L]
            return (y_m + sh_o.float()).to(engine.dtype)
        if mode == "ws1":
            if ws1_sh_deltas[L] is not None:
                sh_o = sh_o + F.linear(h_sh, ws1_sh_deltas[L])
            y_m = s6_ops[L](m_flat, m_flat, F.linear(m_flat, rw)).float()
            return (y_m + sh_o.float()).to(engine.dtype)
        raise ValueError(mode)

    # -------------------------------------------------------------------------
    # PART 1: 12-Way 26-Probe Microscope + Per-Layer US_40L Trajectory & Residual Anatomy (~18s!)
    # -------------------------------------------------------------------------
    print("\n=== PART 1: 12-WAY 26-PROBE MICROSCOPE + PER-LAYER TRAJECTORY & RESIDUAL X-RAY ===", flush=True)
    tp1 = time.time()
    h_init = engine.embed_tokens(ids_p).repeat(1, 1, engine.HC)
    h_vars: Dict[str, torch.Tensor] = {k: h_init.clone() for k in plans}
    traj_audit: List[Dict[str, Any]] = []
    reas_m = is_reas.reshape(-1)
    triv_m = is_triv.reshape(-1)

    for L in range(R):
        layer = engine.layers[L]
        chunks_L = _dequant_layer_chunks(engine.moe_nf4[L], dev)
        m_in_ora_L: Optional[torch.Tensor] = None
        m_in_us_L: Optional[torch.Tensor] = None
        y_ora_L: Optional[torch.Tensor] = None
        y_us_on_ora_L: Optional[torch.Tensor] = None

        for vname, pl in plans.items():
            h = h_vars[vname]
            if L == 1 and engine.ple_absorber is not None:
                h = h + engine.ple_absorber(ids_p, h, engine.embed_tokens.weight).to(engine.dtype)
            a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
            a_out = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
            m_flat = m_in.reshape(-1, D)
            m_out = _apply_layer_mode(L, pl[L], m_flat, chunks_L).view(Bp, Tp, D)
            h_next = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
            h_vars[vname] = h_next

            if vname == "T0_Soft_Oracle_40L":
                m_in_ora_L = m_flat.float()
                y_ora_L = m_out.reshape(-1, D).float()
            elif vname == "T2_Pure_US_40L":
                m_in_us_L = m_flat.float()

        # Diagnostic on probe tokens: exact Oracle-input US_40L fidelity + rollout drift + Reasoning vs Trivia residual!
        assert m_in_ora_L is not None and m_in_us_L is not None and y_ora_L is not None
        y_us_on_ora_L = _apply_layer_mode(L, "us", m_in_ora_L.to(engine.dtype), chunks_L).float()
        in_reas = eval_field_metrics(m_in_ora_L[reas_m], m_in_us_L[reas_m])
        h_post_cos = float(F.cosine_similarity(
            h_vars["T0_Soft_Oracle_40L"].reshape(-1, engine.HC * D)[reas_m].float(),
            h_vars["T2_Pure_US_40L"].reshape(-1, engine.HC * D)[reas_m].float(), dim=-1,
        ).mean().item())
        f_reas = eval_field_metrics(y_ora_L[reas_m], y_us_on_ora_L[reas_m])
        f_triv = eval_field_metrics(y_ora_L[triv_m], y_us_on_ora_L[triv_m])
        e_reas = (y_ora_L[reas_m] - y_us_on_ora_L[reas_m])
        e_triv = (y_ora_L[triv_m] - y_us_on_ora_L[triv_m])
        err_ratio_triv_over_reas = float(e_triv.pow(2).mean().item()) / max(float(e_reas.pow(2).mean().item()), 1e-10)
        eff_rank = None
        top64_pct = None
        if L in (0, 4, 8, 12, 15, 16, 19, 20, 24, 28):
            sv = torch.linalg.svdvals(e_reas.double())
            s2 = sv.pow(2)
            p_s = s2 / s2.sum().clamp_min(1e-12)
            eff_rank = round(float(torch.exp(-(p_s * p_s.clamp_min(1e-15).log()).sum()).item()), 1)
            top64_pct = round(float(p_s[:64].sum().item()), 4)
        traj_audit.append({
            "L": L, "type": "SA" if layer.layer_type == "full_attention" else "DN",
            "in_cos": round(in_reas["cos"], 4), "in_rms": round(in_reas["rms_ratio"], 3),
            "h_post_cos": round(h_post_cos, 4),
            "us_r2_reas": round(f_reas["r2"], 4), "us_r2_triv": round(f_triv["r2"], 4),
            "us_rms_reas": round(f_reas["rms_ratio"], 3),
            "err_triv_over_reas": round(err_ratio_triv_over_reas, 2),
            "err_eff_rank": eff_rank, "err_top64_energy": top64_pct,
        })
        del chunks_L, m_in_ora_L, m_in_us_L, y_ora_L, y_us_on_ora_L, e_reas, e_triv

    # Score all 12 variants on the 26-probe microscope!
    probe_scores: Dict[str, Any] = {}
    idx_ar = torch.arange(Bp, device=dev)
    lp_t = torch.tensor(last_pos, dtype=torch.long, device=dev)
    for vname, h_f in h_vars.items():
        logits_last = F.linear(engine.final_mixer(h_f)[idx_ar, lp_t], engine.lm_head_weight).float().cpu()
        sc = score_variant_logits(logits_last, probes, engine.tokenizer)
        s = sc["summary"]
        probe_scores[vname] = s
        print(
            f"  [{vname:25s}] Ded={s['deduction']['choice_acc']*100:3.0f}% CF={s['counterfactual']['choice_acc']*100:3.0f}% "
            f"Code={s['code_state']['choice_acc']*100:3.0f}% | REAS={s['overall_reasoning']['choice_acc']*100:3.0f}% "
            f"(p={s['overall_reasoning']['mean_prob']:.2f}) | Triv={s['trivia_trap']['top1_acc']*100:3.0f}% "
            f"(p={s['trivia_trap']['mean_prob']:.2f}, m={s['trivia_trap']['mean_margin']:+.2f}) | col={s['overall_reasoning']['top1_collapse_rate']*100:2.0f}%",
            flush=True,
        )
    del h_vars, h_init
    print(f"[iter23] Part 1 complete in {time.time()-tp1:.1f}s!", flush=True)

    print("\n--- Per-Layer US_40L Trajectory & Residual Anatomy (on Unseen Reasoning vs Trivia Probes) ---", flush=True)
    for row in traj_audit:
        if row["L"] in (0, 3, 4, 7, 8, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 24, 28, 32, 36, 39):
            ex = f" | E_rank={row['err_eff_rank']} top64={row['err_top64_energy']}" if row["err_eff_rank"] is not None else ""
            print(
                f"  L{row['L']:02d} ({row['type']}): in_cos={row['in_cos']:.4f} in_rms={row['in_rms']:.3f} h_cos={row['h_post_cos']:.4f} "
                f"| US_r2(Reas={row['us_r2_reas']:+.4f}, Triv={row['us_r2_triv']:+.4f}, rms={row['us_rms_reas']:.3f}) "
                f"| E_triv/E_reas={row['err_triv_over_reas']:.2f}x{ex}",
                flush=True,
            )

    # -------------------------------------------------------------------------
    # PART 2: ALL 12 VARIANTS x 4 LIVE SOCRATIC PROMPTS IN ONE SHARED-DEQUANT KV-CACHED LOOP (~25s!!)
    # -------------------------------------------------------------------------
    print(f"\n=== PART 2: 12-WAY LIVE SOCRATIC GENERATION (max_new={args.max_new_tokens}, SHARED-DEQUANT KV-CACHE!) ===", flush=True)
    tp2 = time.time()
    eos_set = {int(engine.text_cfg.eos_token_id)}
    for ts in ("<|im_end|>", "<|endoftext|>"):
        tid = engine.tokenizer.convert_tokens_to_ids(ts)
        if isinstance(tid, int) and tid >= 0:
            eos_set.add(tid)

    prompt_ids_list: List[Tuple[str, List[int]]] = [
        (pname, engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": ptxt}]), add_special_tokens=False))
        for pname, ptxt in SOCRATIC_DIAG_PROMPTS
    ]

    # Build 12 * 4 = 48 clean B=1 live streams (ZERO padding bugs, exact DynamicCache per stream, 1 dequant per layer per step!)
    streams: List[Dict[str, Any]] = []
    for vname in plans:
        for pname, pids in prompt_ids_list:
            streams.append({
                "vname": vname, "pname": pname, "pids": pids,
                "cache": DynamicCache(config=engine.text_cfg), "gen": [], "done": False,
                "cur_ids": torch.tensor([pids], dtype=torch.long, device=dev),
                "cur_am": torch.ones((1, len(pids)), dtype=torch.long, device=dev),
                "prev2": None,
            })

    # Step 0 = prefill, Steps 1..max_new_tokens = greedy decode!
    for step in range(int(args.max_new_tokens) + 1):
        active = [st for st in streams if not st["done"]]
        if not active:
            break
        # Pre-embed each active stream
        h_act: List[torch.Tensor] = [engine.embed_tokens(st["cur_ids"]).repeat(1, 1, engine.HC) for st in active]
        meta_act: List[Tuple[Any, Any, Any]] = [engine._make_pos_and_masks(st["cur_ids"], st["cur_am"], st["cache"]) for st in active]

        for L in range(R):
            layer = engine.layers[L]
            # Check whether ANY active stream needs 256-expert NF4 dequant at layer L
            need_nf4 = any(plans[st["vname"]][L] in ("ora", "q_rt") for st in active)
            chunks_L = _dequant_layer_chunks(engine.moe_nf4[L], dev) if need_nf4 else []

            # Run Attention/DeltaNet per stream (B=1, exact cache) and collect m_in grouped by mode!
            pre_m: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] = []
            mode_buckets: Dict[str, List[int]] = {}
            for idx_s, st in enumerate(active):
                h = h_act[idx_s]
                if L == 1 and engine.ple_absorber is not None:
                    h = h + engine.ple_absorber(st["cur_ids"], h, engine.embed_tokens.weight, prev_two_ids=st["prev2"]).to(engine.dtype)
                pe_s, idx_s_m, conv_s = meta_act[idx_s]
                a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
                if layer.layer_type == "linear_attention":
                    a_out = layer.linear_attn(a_in, cache=st["cache"], attention_mask=conv_s)
                else:
                    a_out, _ = layer.self_attn(a_in, pe_s, attention_mask=idx_s_m, cache=st["cache"])
                h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
                m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
                T_s = int(m_in.shape[1])
                pre_m.append((m_in.reshape(-1, D), hyper_m, m_inj, T_s))
                md = plans[st["vname"]][L]
                mode_buckets.setdefault(md, []).append(idx_s)

            # Batch ALL streams sharing the same mode into ONE single GPU call at layer L!
            m_outs: List[Optional[torch.Tensor]] = [None] * len(active)
            for md, idxs in mode_buckets.items():
                lens = [pre_m[i][3] for i in idxs]
                m_cat = torch.cat([pre_m[i][0] for i in idxs], dim=0)
                y_cat = _apply_layer_mode(L, md, m_cat, chunks_L)
                off = 0
                for i, ln in zip(idxs, lens):
                    m_outs[i] = y_cat[off : off + ln].view(1, ln, D)
                    off += ln

            for idx_s in range(len(active)):
                _, hyper_m, m_inj, _ = pre_m[idx_s]
                mo = m_outs[idx_s]
                assert mo is not None
                h_act[idx_s] = hyper_m + (mo.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

            if chunks_L:
                del chunks_L

        # Sample greedy next token for every active stream!
        for idx_s, st in enumerate(active):
            h_last = engine.final_mixer(h_act[idx_s][:, -1:, :])
            nxt = int(F.linear(h_last, engine.lm_head_weight).float().argmax(dim=-1).item())
            if nxt in eos_set:
                st["done"] = True
                continue
            st["gen"].append(nxt)
            if len(st["gen"]) >= int(args.max_new_tokens):
                st["done"] = True
                continue
            all_ids = st["pids"] + st["gen"]
            p2 = torch.tensor([[all_ids[-3] if len(all_ids) >= 3 else 0, all_ids[-2] if len(all_ids) >= 2 else 0]], dtype=torch.long, device=dev)
            st["prev2"] = p2
            st["cur_ids"] = torch.tensor([[nxt]], dtype=torch.long, device=dev)
            st["cur_am"] = torch.ones((1, len(all_ids)), dtype=torch.long, device=dev)

    # Print crystal-clear side-by-side Socratic table!
    socratic_out: Dict[str, Dict[str, Any]] = {v: {} for v in plans}
    for st in streams:
        txt = engine.tokenizer.decode(st["gen"], skip_special_tokens=True).strip()
        rep = _repetition_score(txt)
        socratic_out[st["vname"]][st["pname"]] = {"text": txt, "rep4": rep}

    for vname in plans:
        reps = [socratic_out[vname][pn]["rep4"] for pn, _ in SOCRATIC_DIAG_PROMPTS]
        mean_rep = sum(reps) / len(reps)
        print(f"\n>>> [{vname}] (mean_rep4={mean_rep:.2f}):", flush=True)
        for pn, _ in SOCRATIC_DIAG_PROMPTS:
            rec = socratic_out[vname][pn]
            clean = rec["text"].replace("\n", " | ")[:220]
            print(f"    [{pn:11s} rep={rec['rep4']:.2f}] {clean}", flush=True)

    payload = {
        "phase": "iter23_socratic_loop_autopsy_xray",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "probe_scores": probe_scores,
        "traj_audit": traj_audit,
        "socratic_replies": socratic_out,
    }
    out_p = out_dir / "iter23_socratic_loop_autopsy.json"
    _atomic_json_save(out_p, payload)
    print(f"\n[iter23] COMPLETE in {(time.time()-t0)/60.0:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
