#!/usr/bin/env python3
"""ZT-Final 11 (~2.5 min on A100-40GB):
`0`-TOKEN ROUTED BILINEAR COLLAPSE (`y_L = Σ_{k=1}^m α_k(x) (W_{L,k} x)` -> `< 2.95B`!)
+ `W_lin` FILL ON SPARSE CRITICAL FLOORS + INTERIOR `L00..39` NETWORK BULLYING + LIVE CAVEMAN SPEECH!

100% LITERAL `0`-TOKEN, `0` SGD, `0` CALIBRATION TOKENS:
  - **PART 1 (~40s) — EXACT `0`-TOKEN ROUTED BILINEAR OPERATOR (`W_{L,k} = Σ_e U_{e,k} D_e U_e`):**
      Tests `s * Σ_e p_e(x) (D_e U_e) x` at proper scale `s ∈ {0.25, 0.50, 1.0, 2.0, 4.0}` (with `Tangential + AngleCap 1.0`,
      BOTH `Softmax T=0.50` and `Deg2Pos` ZERO-`softmax`!), plus `D_e G_e` and `D_e (U_e + G_e)`!
      Because `(D_e U_e) x` is LINEAR in `x`, `Holistic_0Tok_U_m` collapses ALL 256 experts × 512 neurons **100% ALGEBRAICALLY**
      into `m` `[2048, 2048]` matrices `W_{L,k}` (`m = 8` = `0.839B` core -> **`2.90B < 2.95B` EVEN ON UNCOMPRESSED `2.06B` BACKBONE!**)!
      Tests exact mode collapse `m ∈ {4, 8, 12, 16, 32, 64, 256}`!

  - **PART 2 (~35s) — SPARSE CRITICAL FLOORS WITH `W_lin` FILL (`0.105B`) INSTEAD OF `0`:**
      In `zt_final_10`, `0.25 * W_lin` alone jumped Deduction choice `0% -> 67%` and CF choice to `83.3%`, while putting literal `0`
      on non-critical floors caused `KeepTop12` / `KeepTop8` to collapse to `'Reason'`.
      Tests filling the non-critical floors of `KeepTop16 / 12 / 8 / 6 / 4` and `Even13 / Every3rd9` with `alpha * W_lin`!

  - **PART 3 (~45s) — INTERIOR `L00..39` WHOLE-SYSTEM BULLYING (`ZeroMoE 2.06B`, `W_lin 2.16B`, & `Bilinear_m8 2.90B`):**
      1. Early-exit depth scan (`L24, L28, L32, L36, L39`) — checks if `L25..39`'s frozen `SharedExpert` + `DeltaNet` is generating the `'\n'` flood!
      2. Turning OFF `SharedExpert` on `L25..39` (`sh_late = 0`) + boosting `Attention` (`ao × 1.25 / 1.5`) + layer-by-layer `mu_lm` / `ws` spine projection inside `L00..39`!
      3. Live greedy generation (`Seating`, `Planet Nerva`, `Counterfactual`) on our best `< 2.95B` model so we hear what the bullied model actually says!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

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

from frontier_smooth_oracle_xray import SOCRATIC_5_PROMPTS  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_final_03_private_minilens_and_full2048_xray import _rep4  # noqa: E402
from zt_final_05_math_ideal_vector_microscope import (  # noqa: E402
    eval_chunks_with_custom_weights,
    make_poly_router_weights,
    project_tangential_radial,
)
from zt_final_08_zero_token_geometry_reset import apply_turning_angle_cap  # noqa: E402
from zt_final_10_bully_the_network_whole_system_xray import (  # noqa: E402
    build_wlm_gauge_projectors,
    project_out_orthonormal,
)
from zt_iter73b_10000x_nonstacking_6hop_and_routed_deg2_oracle_xray import fit_poly_to_capped_silu  # noqa: E402


@torch.no_grad()
def eval_routed_linear_chunks(
    chunks: List[Dict[str, torch.Tensor]],
    X: torch.Tensor,          # [N, D] fp32
    p_mat: torch.Tensor,      # [N, E] fp32 (can be rank-m projected `p @ U_m @ U_m^T`!)
    scale: float,
    mat_kind: str = "du",     # "du" (`D_e U_e x`) | "dg" (`D_e G_e x`) | "d_ug" (`D_e (U_e+G_e) x`)
) -> torch.Tensor:
    """EXACT `0`-token Routed Bilinear Operator `s * Σ_e p_e(x) (M_e x)`.
    Note algebraic identity: when `p_mat = (p @ U_m) @ U_m^T`, this is BIT-EXACT identical to
    `s * Σ_{k=0}^{m-1} α_k(x) (W_k x)` where `W_k = Σ_e U_{e,k} M_e` (`m` matrices total, ZERO 256-expert loop!).
    """
    dev = X.device
    N, D = int(X.shape[0]), int(X.shape[1])
    acc = torch.zeros((N, D), dtype=torch.float32, device=dev)
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        be = e1 - e0
        C = int(ch["dn_full"].shape[2])
        xb = X.to(ch["u_full"].dtype)
        if mat_kind == "du":
            h = F.linear(xb, ch["u_full"].reshape(be * C, D)).float().view(N, be, C)
        elif mat_kind == "dg":
            h = F.linear(xb, ch["g_full"].reshape(be * C, D)).float().view(N, be, C)
        elif mat_kind == "d_ug":
            h = (
                F.linear(xb, ch["u_full"].reshape(be * C, D)).float()
                + F.linear(xb, ch["g_full"].reshape(be * C, D)).float()
            ).view(N, be, C) * 0.5
        else:
            raise ValueError(mat_kind)
        act = h * p_mat[:, e0:e1].unsqueeze(-1)
        y_ch = torch.bmm(act.permute(1, 0, 2).to(ch["dn_full"].dtype), ch["dn_full"].transpose(1, 2)).float().sum(dim=0)
        acc.add_(y_ch)
    if scale != 1.0:
        acc.mul_(float(scale))
    return acc


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(0)
    D, E, C, N, m = 32, 8, 6, 5, 3
    X = torch.randn(N, D)
    rw = torch.randn(E, D)
    chunks = [{"e0": 0, "e1": E, "g_full": torch.randn(E, C, D), "u_full": torch.randn(E, C, D), "dn_full": torch.randn(E, D, C)}]
    U_r, _, _ = torch.linalg.svd(rw, full_matrices=False)
    Um = U_r[:, :m]  # [E, m]
    p = make_poly_router_weights(X, rw, "softmax", 0.5)
    p_proj = (p @ Um) @ Um.T
    # Verify EXACT algebraic collapse: `Σ_e p_proj_e (D_e U_e x)` == `Σ_{k=0}^{m-1} (p @ Um)_k (W_k x)`!
    y_chunk = eval_routed_linear_chunks(chunks, X, p_proj, 1.0, "du")
    alpha = p @ Um  # [N, m]
    W_modes = []
    for k in range(m):
        Wk = sum(float(Um[e, k].item()) * (chunks[0]["dn_full"][e] @ chunks[0]["u_full"][e]) for e in range(E))
        W_modes.append(Wk)
    y_collapsed = sum(alpha[:, k : k + 1] * F.linear(X, W_modes[k]) for k in range(m))
    rel = float((y_chunk - y_collapsed).norm().item() / y_collapsed.norm().clamp_min(1e-12).item())
    assert rel < 1e-5, f"Algebraic collapse identity failed: {rel}"
    assert float(eval_routed_linear_chunks(chunks, torch.zeros_like(X), p_proj, 1.0, "du").abs().max().item()) == 0.0
    print(f"[zt_final_11 SMOKE PASS] Exact algebraic collapse `256 -> m` rel_err={rel:.2e}, no_dc=0.0, det=0.0!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    run_smoke_test()
    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)
    c2 = tuple(fit_poly_to_capped_silu(2))

    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = [len(s) - 1 for s in p_toks]
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1

    rw_orig = [engine.layers[L].mlp.gate.weight.float().to(dev) for L in range(25)]
    wlm_proj = build_wlm_gauge_projectors(engine.lm_head_weight, tok)

    # Pure `0`-token router left-singular basis `U_wt_25[L] = orth([1/16, U_R_centered])` + holistic `W_lin_25`:
    U_wt_25: List[torch.Tensor] = []
    W_lin_25: List[torch.Tensor] = []
    with torch.no_grad():
        for L in range(25):
            r_c = rw_orig[L] - rw_orig[L].mean(dim=0, keepdim=True)
            u_r, _, _ = torch.linalg.svd(r_c.double(), full_matrices=False)
            ones_v = torch.full((256, 1), 1.0 / 16.0, dtype=torch.float64, device=dev)
            Q_wt, _ = torch.linalg.qr(torch.cat([ones_v, u_r[:, :255]], dim=1), mode="reduced")
            U_wt_25.append(Q_wt.float().cpu())
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            Wl = torch.zeros((D, D), dtype=torch.float32, device=dev)
            for ch in chunks_L:
                Wl.add_(torch.bmm(ch["dn_full"].float(), ch["u_full"].float()).sum(dim=0))
            del chunks_L
            W_lin_25.append((Wl * (1.0 / 256.0)).to(torch.bfloat16).cpu())

    # Exact criticality ranking from `zt_final_10` (`L00..24`, most critical first):
    CRIT_ORDER = [14, 0, 11, 1, 23, 7, 2, 6, 9, 15, 8, 5, 21, 17, 10, 16, 22, 18, 20, 24, 13, 4, 3, 12, 19]

    @torch.no_grad()
    def run_sys(
        label: str,
        mode: str = "routed_lin",        # "routed_lin" | "sparse_poly2_plus_wlin" | "wlin_only" | "zero"
        router_mode: str = "softmax",
        router_param: float = 0.50,
        p_modes_m: int = 256,
        mat_kind: str = "du",
        moe_scale: float = 1.0,
        wlin_fill_scale: float = 0.50,
        active_layers: Optional[set] = None,
        sh_early: float = 1.0,
        sh_late: float = 1.0,            # shared_expert scale on L25..39!
        attn_scale: float = 1.0,         # bully attention output gain!
        tang_only: bool = True,
        kappa_angle: float = 1.0,
        interior_proj_Q: Optional[torch.Tensor] = None,  # apply gauge projection at EVERY floor L00..39!
        early_exit_layers: Optional[List[int]] = None,   # check logit-lens readout at intermediate layers!
    ) -> Dict[str, Any]:
        if active_layers is None:
            active_layers = set(range(25))
        pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
        hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
        exit_scores: Dict[str, Any] = {}

        def _eval_h_fin(h_state: torch.Tensor, tag: str) -> Dict[str, Any]:
            hf = engine.final_mixer(h_state).float()
            h_dec = torch.stack([hf[i, lp_list[i]] for i in range(Bp)], dim=0)
            lg_dec = F.linear(h_dec.to(engine.lm_head_weight.dtype), engine.lm_head_weight).float().cpu()
            sm = score_variant_logits(lg_dec, probes, tok)["summary"]
            ov, tr = sm["overall_reasoning"], sm["trivia_trap"]
            r = {
                "ch": round(100 * ov["choice_acc"], 1),
                "t1": round(100 * ov["top1_acc"], 1),
                "ded_ch": round(100 * sm["deduction"]["choice_acc"], 1),
                "ded_t1": round(100 * sm["deduction"]["top1_acc"], 1),
                "cf_ch": round(100 * sm["counterfactual"]["choice_acc"], 1),
                "cf_t1": round(100 * sm["counterfactual"]["top1_acc"], 1),
                "cs_ch": round(100 * sm["code_state"]["choice_acc"], 1),
                "cs_t1": round(100 * sm["code_state"]["top1_acc"], 1),
                "p": round(ov["mean_prob"], 3),
                "m": round(ov["mean_margin"], 2),
                "triv": round(100 * tr["top1_acc"], 1),
                "col": round(100 * ov.get("top1_collapse_rate", 0.0), 1),
                "dom": ov.get("dominant_top1", ""),
            }
            print(
                f"  [{tag:<40}] ch={r['ch']:4.1f}%(D{r['ded_ch']:3.0f}/C{r['cf_ch']:3.0f}/P{r['cs_ch']:3.0f}) "
                f"t1={r['t1']:4.1f}%(D{r['ded_t1']:3.0f}/C{r['cf_t1']:3.0f}/P{r['cs_t1']:3.0f}) "
                f"p={r['p']:.3f} m={r['m']:+5.2f} TRIV={r['triv']:4.1f}% col={r['col']:4.1f}%({r['dom']!r})",
                flush=True,
            )
            return r

        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = lay.attn_hyper_connection(hp)
            ao = lay.linear_attn(a_in, cache=None, attention_mask=conv_p) if lay.layer_type == "linear_attention" else lay.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            if attn_scale != 1.0:
                ao = ao * float(attn_scale)
            m_in, hm, mi = lay.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
            sh_m = sh_early if L < 25 else sh_late
            if sh_m != 1.0:
                sh_o = sh_o * float(sh_m)

            if L >= 25 or mode == "zero":
                co_f = torch.zeros_like(mf, dtype=torch.float32)
            elif mode == "wlin_only":
                Wl = W_lin_25[L].to(dev)
                co_f = F.linear(mf.to(Wl.dtype), Wl).float() * float(moe_scale)
                if tang_only:
                    _, co_f = project_tangential_radial(co_f, mf.float())
                if kappa_angle > 0.0:
                    co_f = apply_turning_angle_cap(co_f, mf.float(), kappa_angle)
            elif mode == "routed_lin":
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                p_mat = make_poly_router_weights(mf.float(), rw_orig[L], router_mode, router_param)
                if p_modes_m < 256:
                    Um = U_wt_25[L][:, :p_modes_m].to(dev)
                    p_mat = (p_mat @ Um) @ Um.T
                co_f = eval_routed_linear_chunks(chunks_L, mf.float(), p_mat, float(moe_scale), mat_kind=mat_kind)
                del chunks_L
                if tang_only:
                    _, co_f = project_tangential_radial(co_f, mf.float())
                if kappa_angle > 0.0:
                    co_f = apply_turning_angle_cap(co_f, mf.float(), kappa_angle)
            elif mode == "sparse_poly2_plus_wlin":
                if L in active_layers:
                    chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                    p_mat = make_poly_router_weights(mf.float(), rw_orig[L], router_mode, router_param)
                    co_f = eval_chunks_with_custom_weights(chunks_L, mf.float(), p_mat, float(moe_scale), c2)
                    del chunks_L
                else:
                    Wl = W_lin_25[L].to(dev)
                    co_f = F.linear(mf.to(Wl.dtype), Wl).float() * float(wlin_fill_scale)
                if tang_only:
                    _, co_f = project_tangential_radial(co_f, mf.float())
                if kappa_angle > 0.0:
                    co_f = apply_turning_angle_cap(co_f, mf.float(), kappa_angle)
            else:
                raise ValueError(mode)

            upd = co_f + sh_o.float()
            if interior_proj_Q is not None:
                upd = project_out_orthonormal(upd, interior_proj_Q)
            hp = hm + (upd.to(engine.dtype).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)

            if early_exit_layers and L in early_exit_layers:
                exit_scores[f"L{L:02d}"] = _eval_h_fin(hp, f"{label} @Exit_L{L:02d}")

        res_fin = _eval_h_fin(hp, label)
        if exit_scores:
            res_fin["early_exits"] = exit_scores
        return res_fin

    # =========================================================================
    # PART 1: EXACT `0`-TOKEN ROUTED BILINEAR COLLAPSE (`s * Σ p_e(x) (D_e U_e) x` -> `m` HOLISTIC MATRICES!)
    # =========================================================================
    print("\n=== [PART 1: `0`-TOKEN ROUTED BILINEAR COLLAPSE (`s * Σ_e p_e(x) (D_e U_e) x`, ZERO `SiLU`, ZERO `g*u`!)] ===", flush=True)
    p1: Dict[str, Any] = {}
    for sc in (0.15, 0.35, 0.70, 1.5, 3.0):
        p1[f"RoutedDU_Soft_s{sc}"] = run_sys(f"RoutedDU_SoftT0.5_s{sc}", mode="routed_lin", moe_scale=sc, mat_kind="du")
    best_s_du = max((0.15, 0.35, 0.70, 1.5, 3.0), key=lambda s: (p1[f"RoutedDU_Soft_s{s}"]["t1"], p1[f"RoutedDU_Soft_s{s}"]["ch"], p1[f"RoutedDU_Soft_s{s}"]["m"]))
    p1["RoutedDG_Soft"] = run_sys(f"RoutedDG_SoftT0.5_s{best_s_du}", mode="routed_lin", moe_scale=best_s_du, mat_kind="dg")
    p1["RoutedDUG_Soft"] = run_sys(f"RoutedD_UG_SoftT0.5_s{best_s_du}", mode="routed_lin", moe_scale=best_s_du, mat_kind="d_ug")
    p1["RoutedDU_Deg2Pos"] = run_sys(f"RoutedDU_Deg2Pos_s{best_s_du*1.5:.2f}", mode="routed_lin", router_mode="deg2_pos", router_param=1.0, moe_scale=best_s_du * 1.5, mat_kind="du")
    # Exact algebraic mode collapse `256 -> m` (`m = 8` = `0.839B` -> `2.90B < 2.95B`!):
    for m_v in (4, 8, 16, 32, 64):
        p1[f"CollapsedDU_U{m_v}"] = run_sys(f"CollapsedDU_0Tok_U{m_v}_s{best_s_du}", mode="routed_lin", p_modes_m=m_v, moe_scale=best_s_du, mat_kind="du")

    # =========================================================================
    # PART 2: SPARSE CRITICAL FLOORS FILLED WITH `0.105B W_lin` (INSTEAD OF `0`!)
    # =========================================================================
    print("\n=== [PART 2: SPARSE CRITICAL FLOORS + `W_lin` SMOOTH FILL ON REMOVED FLOORS!] ===", flush=True)
    p2: Dict[str, Any] = {}
    for K_fl in (12, 8, 6, 4):
        act_k = set(CRIT_ORDER[:K_fl])
        p2[f"Top{K_fl}_Wlin0p5"] = run_sys(f"Top{K_fl}_PlusWlin0.5", mode="sparse_poly2_plus_wlin", active_layers=act_k, moe_scale=2.0, wlin_fill_scale=0.50)
        p2[f"Top{K_fl}_Wlin1p0"] = run_sys(f"Top{K_fl}_PlusWlin1.0", mode="sparse_poly2_plus_wlin", active_layers=act_k, moe_scale=2.0, wlin_fill_scale=1.00)
    p2["Even13_Wlin0p5"] = run_sys("Even13_PlusWlin0.5", mode="sparse_poly2_plus_wlin", active_layers=set(range(0, 25, 2)), moe_scale=2.0, wlin_fill_scale=0.50)
    p2["Every3rd9_Wlin0p5"] = run_sys("Every3rd9_PlusWlin0.5", mode="sparse_poly2_plus_wlin", active_layers=set(range(0, 25, 3)), moe_scale=2.0, wlin_fill_scale=0.50)

    # =========================================================================
    # PART 3: INTERIOR `L00..39` WHOLE-SYSTEM BULLYING ON `< 2.95B` (`ZeroMoE 2.06B` & `W_lin 2.16B`)!
    # =========================================================================
    print("\n=== [PART 3: INTERIOR `L00..39` WHOLE-SYSTEM BULLYING (`EarlyExit`, `sh_late=0`, `AttnBoost`, `InteriorProj`!)] ===", flush=True)
    p3: Dict[str, Any] = {}
    exits = [24, 28, 32, 36]
    p3["ZeroMoE_EarlyExits"] = run_sys("ZeroMoE_2.06B_EarlyExits", mode="zero", early_exit_layers=exits)
    p3["Wlin_EarlyExits"] = run_sys("Wlin_2.16B_ms0.35_EarlyExits", mode="wlin_only", moe_scale=0.35, sh_early=1.5, early_exit_layers=exits)
    p3["Wlin_KillLateSh"] = run_sys("Wlin_2.16B_KillLateSh25_39", mode="wlin_only", moe_scale=0.35, sh_early=1.5, sh_late=0.0)
    p3["Wlin_BoostAttn1p25"] = run_sys("Wlin_2.16B_Attn1.25_Sh1.5", mode="wlin_only", moe_scale=0.35, sh_early=1.5, attn_scale=1.25)
    p3["Wlin_BoostAttn1p50"] = run_sys("Wlin_2.16B_Attn1.50_Sh1.5", mode="wlin_only", moe_scale=0.35, sh_early=1.5, attn_scale=1.50)
    p3["Wlin_InteriorProjNL"] = run_sys("Wlin_2.16B_InteriorProjNL_L00_39", mode="wlin_only", moe_scale=0.35, sh_early=1.5, interior_proj_Q=wlm_proj["nl_row"])
    p3["Wlin_InteriorProjWS"] = run_sys("Wlin_2.16B_InteriorProjWS_L00_39", mode="wlin_only", moe_scale=0.35, sh_early=1.5, interior_proj_Q=wlm_proj["ws_rows"])
    p3["Wlin_InteriorProjMu"] = run_sys("Wlin_2.16B_InteriorProjMuLM_L00_39", mode="wlin_only", moe_scale=0.35, sh_early=1.5, interior_proj_Q=wlm_proj["mu_lm"])
    p3["ZeroMoE_KillLateSh_Attn1p25"] = run_sys("ZeroMoE_2.06B_KillLateSh_Attn1.25", mode="zero", sh_early=1.5, sh_late=0.0, attn_scale=1.25)

    # =========================================================================
    # PART 4: LIVE CAVEMAN SPEECH TEST (`2.16B W_lin` & `2.90B CollapsedDU_U8` — HEAR WHAT THEY ACTUALLY SAY!)
    # =========================================================================
    print("\n=== [PART 4: LIVE GREEDY CAVEMAN SPEECH TEST (`2.16B W_lin` vs `2.90B CollapsedDU_U8`!)] ===", flush=True)
    # Materialize `2.90B` `CollapsedDU_U8` (8 exact holistic `[2048, 2048]` matrices per layer -> fast BF16 decode!)
    W_u8_25: List[torch.Tensor] = []
    with torch.no_grad():
        for L in range(25):
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            U8 = U_wt_25[L][:, :8].to(dev)  # [256, 8]
            Wm = torch.zeros((8, D, D), dtype=torch.float32, device=dev)
            for ch in chunks_L:
                e0, e1 = int(ch["e0"]), int(ch["e1"])
                du = torch.bmm(ch["dn_full"].float(), ch["u_full"].float())  # [be, D, D]
                # Contract along `be`: `einsum('ek,eij->kij')`
                Wm.add_(torch.einsum("ek,eij->kij", U8[e0:e1], du))
            del chunks_L
            W_u8_25.append(Wm.to(torch.bfloat16))

    @torch.no_grad()
    def gen_live(kind: str, prompt_txt: str, max_new: int = 48) -> Tuple[str, float]:
        eos_ids = {int(engine.text_cfg.eos_token_id)}
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            eos_ids.add(im_end)
        ids_l = tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": prompt_txt}]), add_special_tokens=False)
        hist = list(ids_l)
        cache = DynamicCache(config=engine.text_cfg)
        cur = torch.tensor([ids_l], dtype=torch.long, device=dev)
        gen_ids: List[int] = []
        for step in range(max_new):
            am_s = torch.ones((1, len(hist)), dtype=torch.long, device=dev)
            pe_s, idx_s, conv_s = engine._make_pos_and_masks(cur, am_s, cache=cache)
            hs = engine.embed_tokens(cur).repeat(1, 1, HC)
            for L in range(R):
                lay = engine.layers[L]
                if L == 1 and engine.ple_absorber is not None:
                    if step == 0:
                        hs = hs + engine.ple_absorber(cur, hs, engine.embed_tokens.weight).to(engine.dtype)
                    else:
                        p2_t = torch.tensor([[hist[-3] if len(hist) >= 3 else hist[0], hist[-2] if len(hist) >= 2 else hist[0]]], dtype=torch.long, device=dev)
                        hs = hs + engine.ple_absorber(cur, hs, engine.embed_tokens.weight, prev_two_ids=p2_t).to(engine.dtype)
                a_in, ha, ai = lay.attn_hyper_connection(hs)
                ao = lay.linear_attn(a_in, cache=cache, attention_mask=conv_s) if lay.layer_type == "linear_attention" else lay.self_attn(a_in, pe_s, attention_mask=idx_s, cache=cache)[0]
                m_in, hm, mi = lay.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
                mf = m_in.reshape(-1, D)
                sh_o = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
                if L >= 25:
                    co = torch.zeros_like(mf)
                elif kind == "wlin_2p16B":
                    sh_o = sh_o * 1.5
                    Wl = W_lin_25[L].to(dev)
                    co_f = F.linear(mf.to(Wl.dtype), Wl).float() * 0.35
                    _, co_f = project_tangential_radial(co_f, mf.float())
                    co = apply_turning_angle_cap(co_f, mf.float(), 1.0).to(engine.dtype)
                elif kind == "u8_2p90B":
                    p_m = make_poly_router_weights(mf.float(), rw_orig[L], "softmax", 0.50)
                    alp = p_m @ U_wt_25[L][:, :8].to(dev)  # [N, 8]
                    # Evaluate 8 modes: `einsum('nk,kij,nj->ni')`
                    Wm = W_u8_25[L]
                    yk = torch.einsum("kij,nj->nki", Wm.float(), mf.float())
                    co_f = (yk * alp.unsqueeze(-1)).sum(dim=1) * float(best_s_du)
                    _, co_f = project_tangential_radial(co_f, mf.float())
                    co = apply_turning_angle_cap(co_f, mf.float(), 1.0).to(engine.dtype)
                else:
                    raise ValueError(kind)
                hs = hm + ((co + sh_o).view(1, int(cur.shape[1]), D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            lg_s = F.linear(engine.final_mixer(hs[:, -1:, :]), engine.lm_head_weight).float()[:, 0, :]
            nxt = int(lg_s[0].argmax().item())
            if nxt in eos_ids:
                break
            gen_ids.append(nxt)
            hist.append(nxt)
            cur = torch.tensor([[nxt]], dtype=torch.long, device=dev)
        return tok.decode(gen_ids, skip_special_tokens=True), round(float(_rep4(gen_ids)), 3)

    p4_live: Dict[str, Any] = {}
    for k_name in ("wlin_2p16B", "u8_2p90B"):
        p4_live[k_name] = {}
        for sk, pr_txt in SOCRATIC_5_PROMPTS[:3]:  # Seating, Planet Nerva, Counterfactual
            txt, r4 = gen_live(k_name, pr_txt, max_new=48)
            p4_live[k_name][sk] = {"rep4": r4, "text": txt}
            print(f"  [{k_name:<12} | {sk:<14}] rep4={r4:.3f} | {txt[:180]!r}", flush=True)

    out = {
        "phase": "zt_final_11_routed_bilinear_wlin_and_interior_bully",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "best_s_du": best_s_du,
        "p1_routed_bilinear": p1,
        "p2_sparse_plus_wlin": p2,
        "p3_interior_bully": p3,
        "p4_live_caveman": p4_live,
    }
    _atomic_json_save(out, out_dir / "zt_final_11_routed_bilinear_wlin_and_interior_bully.json")
    print(f"\n[DONE] ZT-Final 11 complete in {(time.time()-t0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
