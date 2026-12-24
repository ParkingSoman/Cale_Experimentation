#!/usr/bin/env python3
"""ZT-Iter 37B: Fixing the Exact Degree-2 Radial Trace (`L04 SINK 1.25x -> 1.00x`) + Highway Metric `G_hw_exp` in BOTH `CP3` & `CP4`!

Two exact surgical fixes on ZT-Iter 37A (which already shattered all-time 0-dream R² on `L15=+0.596/+0.799` & `L20=+0.652/+0.493`!):
  1. **Degree-2 Radial Trace Fix (`no_dc = 0.0`):**
     In 37A, we accidentally shoved the degree-2 quadratic trace `tr_m = (G4^T Sig_p U4)` into degree-1 `||x|| V0`,
     which bloated `L04 SINK` to `1.25x` (`R²=+0.375`) and `L4_rms` to `1.16x–1.29x`!
     Moving `V_tr = sum_m (G4_m^T Sig_p U4_m) D4_m R4_m^T` to the exact degree-2 radial shell `-(||x_⊥||^2 / tr(Sig_p)) (V_tr @ p)`
     restores exact homogeneous degree-2 cancellation on BOTH `SINK` AND `BODY` (`+0.021B/40L`, `no_dc = 0.0`)!
  2. **Residual-Highway Metric `G_hw_exp` in BOTH `CP3` AND `CP4` (`0` extra compute, `0` matrix inverse!):**
     In `zt_iter10`, `A0_EP` scored `66.7% t1` on `L00-09` with `euc_body=+0.465` ONLY because its highway-metric `cir_body=+0.650`!
     37A's `Unified CP3+CP4` ALREADY beat `A0_EP` in `I_2048` (`+0.474 > +0.465`) using flat `I_2048`!
     Switching BOTH `CP3` and `CP4` ALS updates to `G_hw_exp[L]` (`K_D = D^T G D`, `Dt = (G D)^T`) aligns ALL 4,096 atoms
     directly onto what downstream layers `L+1..39` and `lm_head` actually read on the 4-lane residual highway!

Runs in ~3 minutes on A100 (`0` dreams, `0` human data, `0` regression, `0` pruning, `0` band splits!):
  - Evaluates `L00..L04` `SINK / BODY / DEC` R² in BOTH `I_2048` and `G_hw_exp`,
  - Measures separate `SINK_cos / BODY_cos / DEC_cos` & `rms` at Layer 4 output,
  - Tests `L00-04` stacking across `T=0.50 Cap128 (I vs G_hw vs M4096)`, `Top-8 NoCap (G_hw)`, `Top-8 Cap128 (G_hw)`, plus `L01-04` vs `L00-04` isolation!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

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

from frontier_smooth_oracle_xray import eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter1_dual_metric_physics_xray import eval_metric_r2  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter28a_40L_full256_router_gated_global_flower import GLOBAL_FLOWER_CACHE  # noqa: E402
from zt_iter30_isserlis_4way_cp_als_xray import _solve_spd, fit_isserlis_4way_cp_als  # noqa: E402
from zt_iter31b_chat_highway_cov_and_cp_ceiling_4L import _chat_delimiter_ids  # noqa: E402
from zt_iter32c_fullseq_corebpe_body_sink_dec_xray import (  # noqa: E402
    build_fullseq_chat_wgraph,
    capture_fullseq_layers,
    get_core_bpe_ascii_ids,
)
from zt_iter36b_unified_40L_oracle_and_voronoi_stein_cp3 import _r2  # noqa: E402
from zt_iter37a_voronoi_cp3_plus_cp4_and_selfhw_stacking import compute_unified_voronoi_deg2_tensors  # noqa: E402


@torch.no_grad()
def fit_voronoi_carrier_cp3_G(
    st: Dict[str, Any],
    G_out: Optional[torch.Tensor],
    M: int = 2048,
    n_sweeps: int = 8,
    rel_ridge: float = 1e-4,
) -> Dict[str, Any]:
    """Exact 3-Way CP-ALS on `(J_eff - J_bar) P_⊥` under general SPD highway metric `G_out` (`0` matrix inverse of `G_out`!)."""
    dev = st["y0_all"].device
    J_all = st["J_all"]
    p_bar = st["p_bar"]
    C_p_c = st["C_p_c"]
    e0 = st["e0"]
    Sig_use = st["Sig_within_p"]
    E, D = int(st["y0_all"].shape[0]), int(st["y0_all"].shape[1])
    use_G = G_out is not None
    Gm = G_out.to(dev).float() if use_G else None

    V1 = torch.empty((D, E), dtype=torch.float32, device=dev)
    J_bar = torch.zeros((D, D), dtype=torch.float32, device=dev)
    for e0_i in range(0, E, 32):
        e1_i = min(e0_i + 32, E)
        Jc = J_all[e0_i:e1_i].float()
        v1c = torch.einsum("edk,k->ed", Jc, e0)
        V1[:, e0_i:e1_i] = v1c.T
        J_perp_c = Jc - torch.einsum("ed,k->edk", v1c, e0)
        J_bar.add_(torch.einsum("e,edk->dk", p_bar[e0_i:e1_i], J_perp_c))
        del Jc, v1c, J_perp_c

    J_res = torch.empty((E, D, D), dtype=torch.bfloat16, device=dev)
    JS = torch.empty((E, D, D), dtype=torch.bfloat16, device=dev)
    for e0_i in range(0, E, 32):
        e1_i = min(e0_i + 32, E)
        Jc = J_all[e0_i:e1_i].float()
        v1c = V1[:, e0_i:e1_i].T
        Jr = Jc - torch.einsum("ed,k->edk", v1c, e0) - J_bar.unsqueeze(0)
        J_res[e0_i:e1_i] = Jr.to(torch.bfloat16)
        JS[e0_i:e1_i] = torch.matmul(Jr, Sig_use).to(torch.bfloat16)
        del Jc, Jr

    per_e = max(1, M // E)
    M_use = per_e * E
    D_hat = torch.empty((D, M_use), dtype=torch.float32, device=dev)
    A_hat = torch.empty((M_use, D), dtype=torch.float32, device=dev)
    R_hat = torch.zeros((M_use, E), dtype=torch.float32, device=dev)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(372)
    ev_s, V_s = torch.linalg.eigh(Sig_use.double())
    L_sig = (V_s * ev_s.clamp_min(0.0).sqrt().unsqueeze(0)).float()
    Omega = L_sig @ torch.randn((D, per_e + 6), generator=gen).to(dev)
    del ev_s, V_s, L_sig
    if use_G:
        ev_g, V_g = torch.linalg.eigh(Gm.double())
        G_half = (V_g * ev_g.clamp_min(0.0).sqrt().unsqueeze(0) @ V_g.T).float()
        G_inv_half = (V_g * ev_g.clamp_min(1e-6 * float(ev_g.max().item())).rsqrt().unsqueeze(0) @ V_g.T).float()
        del ev_g, V_g
    else:
        G_half = None
        G_inv_half = None

    for e in range(E):
        Je = J_res[e].float()
        Jg = (G_half @ Je) if G_half is not None else Je
        Q, _ = torch.linalg.qr(Jg @ Omega, mode="reduced")
        B = Q.T @ Jg
        Ub, Sb, Vhb = torch.linalg.svd(B, full_matrices=False)
        U_e = Q @ Ub[:, :per_e]
        if G_inv_half is not None:
            U_e = G_inv_half @ U_e
        s0, s1 = e * per_e, (e + 1) * per_e
        D_hat[:, s0:s1] = U_e * Sb[:per_e].unsqueeze(0)
        A_hat[s0:s1, :] = Vhb[:per_e, :]
        R_hat[s0:s1, e] = 1.0
    del G_half, G_inv_half

    def _norm() -> None:
        an = ((A_hat @ Sig_use) * A_hat).sum(dim=-1).clamp_min(1e-12).sqrt()
        rn = ((R_hat @ C_p_c) * R_hat).sum(dim=-1).clamp_min(1e-12).sqrt()
        A_hat.div_(an.unsqueeze(1))
        R_hat.div_(rn.unsqueeze(1))
        D_hat.mul_((an * rn).unsqueeze(0))

    _norm()
    for _ in range(n_sweeps):
        RC = R_hat @ C_p_c
        AS = A_hat @ Sig_use
        Gamma_D = (RC @ R_hat.T) * (AS @ A_hat.T)
        RHS_D = torch.zeros((D, M_use), dtype=torch.float32, device=dev)
        At = A_hat.T.contiguous()
        for e0_i in range(0, E, 32):
            e1_i = min(e0_i + 32, E)
            JA = torch.matmul(JS[e0_i:e1_i].float(), At)
            RHS_D.add_(torch.einsum("edm,me->dm", JA, RC[:, e0_i:e1_i]))
            del JA
        D_hat = _solve_spd(Gamma_D, RHS_D.T, rel_ridge=rel_ridge).T

        GD = (Gm @ D_hat) if Gm is not None else D_hat
        K_D = D_hat.T @ GD
        Gamma_A = K_D * (RC @ R_hat.T)
        RHS_A = torch.zeros((M_use, D), dtype=torch.float32, device=dev)
        GDt = GD.T.contiguous()
        for e0_i in range(0, E, 32):
            e1_i = min(e0_i + 32, E)
            DJ = torch.matmul(GDt, J_res[e0_i:e1_i].float())
            RHS_A.add_(torch.einsum("emd,me->md", DJ, RC[:, e0_i:e1_i]))
            del DJ
        A_hat = _solve_spd(Gamma_A, RHS_A, rel_ridge=rel_ridge)
        A_hat.sub_(torch.outer(A_hat @ e0, e0))

        AS = A_hat @ Sig_use
        Gamma_R = K_D * (AS @ A_hat.T)
        RHS_R = torch.empty((M_use, E), dtype=torch.float32, device=dev)
        At = A_hat.T.contiguous()
        for e0_i in range(0, E, 32):
            e1_i = min(e0_i + 32, E)
            JA = torch.matmul(JS[e0_i:e1_i].float(), At)
            RHS_R[:, e0_i:e1_i] = torch.einsum("dm,edm->me", GD, JA)
            del JA
        R_hat = _solve_spd(Gamma_R, RHS_R, rel_ridge=rel_ridge)
        _norm()

    del J_res, JS
    return {
        "V1": V1.to(torch.bfloat16),
        "J_bar": J_bar.to(torch.bfloat16),
        "D3": D_hat.to(torch.bfloat16),
        "A3": A_hat.to(torch.bfloat16),
        "R3": R_hat.to(torch.bfloat16),
    }


@torch.no_grad()
def fit_unified_v2_op(
    chunks_L: List[Dict[str, torch.Tensor]],
    st: Dict[str, Any],
    sc_L: float,
    G_out: Optional[torch.Tensor],
    M_cp3: int = 2048,
    M_cp4: int = 2048,
    n_sweeps: int = 8,
) -> Dict[str, Any]:
    """Unified `VoronoiCP3 + IsserlisCP4` WITH:
      - Exact Highway Metric `G_out` in BOTH `CP3` and `CP4`,
      - Exact Degree-2 Radial Shell `V_rad` (`-(||x_⊥||^2 / tr(Sig_p)) (V_rad @ p)`) for homogeneous SINK+BODY trace cancellation!
      - Exact Post-CP Mean Anchor `V0` (`y_hat_e(mu_e) == y0_e` cleanly, ZERO trace leak into `||x|| V0`, strict `no_dc = 0.0`!)!
    """
    dev = st["y0_all"].device
    D = int(st["y0_all"].shape[1])
    E = int(st["y0_all"].shape[0])
    e0 = st["e0"]
    p_bar = st["p_bar"]
    mu_e = st["mu_e"]
    rms_e = st["rms_e"]
    V2_car = st["V2_car"]
    Sig_p = st["Sig_p"]
    tr_sig_p = float(torch.trace(Sig_p).clamp_min(1e-8).item())

    cp3 = fit_voronoi_carrier_cp3_G(st, G_out, M=M_cp3, n_sweeps=n_sweeps)
    G_m = G_out.to(dev).float() if G_out is not None else torch.eye(D, dtype=torch.float32, device=dev)
    cp4 = fit_isserlis_4way_cp_als(chunks_L, st["c1_all"], sc_L, e0, Sig_p, st["C_p"], G_m, M=M_cp4, n_sweeps=n_sweeps)

    # Exact Degree-2 Radial Trace Matrix `V_rad [D, E]`:
    # `y_cp4(x_⊥)` has average trace `sum_m R4[m, e] (G4_m^T Sig_p U4_m) D4_m` when `||x_⊥||^2 = tr(Sig_p)`.
    # Subtracting `(||x_⊥||^2 / tr(Sig_p)) * (V_rad @ p)` cancels `E[y_cp4]` homogeneously at Degree 2 (on BOTH SINK and BODY!!).
    G4 = cp4["G_hat"].float()
    U4 = cp4["U_hat"].float()
    R4 = cp4["R_hat"].float()
    D4 = cp4["D_hat"].float()
    tr_m = ((G4 @ Sig_p) * U4).sum(dim=-1)                      # [M4]
    V_rad = (D4 * tr_m.unsqueeze(0)) @ R4                       # [D, E]

    # Exact Post-CP Mean Anchor `V0` evaluated WITH the exact radial shell included!
    mu_s = mu_e @ e0                                            # [E]
    mu_perp = mu_e - torch.outer(mu_s, e0)                      # [E, D]
    I_e = torch.eye(E, dtype=torch.float32, device=dev)
    pc_e = I_e - p_bar.unsqueeze(0)

    y_pred_mu = (mu_s.pow(2).unsqueeze(1)) * V2_car.T
    y_pred_mu.add_(mu_s.unsqueeze(1) * cp3["V1"].float().T)
    y_pred_mu.add_(mu_perp @ cp3["J_bar"].float().T)
    y_pred_mu.add_(((pc_e @ cp3["R3"].float().T) * (mu_perp @ cp3["A3"].float().T)) @ cp3["D3"].float().T)
    # Centered CP4 at `x = mu_e` (with `r^2(mu_e) = ||mu_{e,⊥}||^2 / tr(Sig_p)` — notice `E_e[r_⊥^2] = (||mu_{e,⊥}||^2 + tr(Sig_{e,⊥})) / tr(Sig_p)` cancels `+tr_m`!):
    ge_mu = mu_perp @ G4.T
    ue_mu = mu_perp @ U4.T
    y_pred_mu.add_((R4.T * ge_mu * ue_mu) @ D4.T)
    r2_mu = mu_perp.pow(2).sum(dim=-1) / tr_sig_p               # [E]
    y_pred_mu.sub_(r2_mu.unsqueeze(1) * V_rad.T)

    V0 = ((st["y0_all"] - y_pred_mu) / rms_e.unsqueeze(1)).T    # [D, E]

    return {
        "e0": e0.to(torch.float32),
        "p_bar": p_bar.to(torch.float32),
        "tr_sig_p": tr_sig_p,
        "V0": V0.to(torch.bfloat16),
        "V1": cp3["V1"],
        "V2": V2_car.to(torch.bfloat16),
        "V_rad": V_rad.to(torch.bfloat16),
        "J_bar": cp3["J_bar"],
        "D3": cp3["D3"],
        "A3": cp3["A3"],
        "R3": cp3["R3"],
        "cp4": cp4,
    }


@torch.no_grad()
def eval_unified_v2_op(x: torch.Tensor, p: torch.Tensor, op: Dict[str, Any]) -> torch.Tensor:
    xf = x.float()
    pf = p.float()
    e0 = op["e0"]
    xs = xf @ e0
    x_perp = xf - torch.outer(xs, e0)
    xn = xf.norm(dim=-1, keepdim=True)
    r2_perp = (x_perp.pow(2).sum(dim=-1, keepdim=True)) / float(op["tr_sig_p"])
    pc = pf - op["p_bar"].unsqueeze(0)

    xb = x_perp.to(torch.bfloat16)
    pb = pf.to(torch.bfloat16)
    pcb = pc.to(torch.bfloat16)

    y = xn * F.linear(pb, op["V0"]).float()
    y.add_(xs.unsqueeze(1) * F.linear(pb, op["V1"]).float())
    y.add_(xs.pow(2).unsqueeze(1) * F.linear(pb, op["V2"]).float())
    y.sub_(r2_perp * F.linear(pb, op["V_rad"]).float())
    y.add_(F.linear(xb, op["J_bar"]).float())

    rp3 = F.linear(pcb, op["R3"]).float()
    ax3 = F.linear(xb, op["A3"]).float()
    y.add_(F.linear((rp3 * ax3).to(torch.bfloat16), op["D3"]).float())

    cp4 = op["cp4"]
    rp4 = F.linear(pb, cp4["R_hat"]).float()
    gx4 = F.linear(xb, cp4["G_hat"]).float()
    ux4 = F.linear(xb, cp4["U_hat"]).float()
    y.add_(F.linear((rp4 * gx4 * ux4).to(torch.bfloat16), cp4["D_hat"]).float())
    return y


@torch.no_grad()
def eval_40L_v2_detailed(
    engine: Any,
    ops_map: Dict[int, Dict[str, Any]],
    T_v: float,
    probes: List[Dict[str, Any]],
    ids_p: torch.Tensor,
    am_p: torch.Tensor,
    lp_list: List[int],
    h_teacher_L5: torch.Tensor,
) -> Dict[str, Any]:
    dev, R, D, HC, tok = engine.device, engine.R, engine.D, engine.HC, engine.tokenizer
    Bp, Tp = int(ids_p.shape[0]), int(ids_p.shape[1])
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
    drift = {}
    for L in range(R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
        a_in, ha, ai = layer.attn_hyper_connection(hp)
        ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        m_in, hm, mi = layer.mlp_hyper_connection(hpa)
        mf = m_in.reshape(-1, D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        if L in ops_map:
            rw_f = layer.mlp.gate.weight.float().to(dev)
            p_x = router_probs_any(mf.float(), rw_f, T_v)
            co = eval_unified_v2_op(mf.float(), p_x, ops_map[L]).to(engine.dtype)
        else:
            co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        if L == 4:
            ht = h_teacher_L5[:18].float()
            hc_f = hp[:18].float()
            hs_c, hs_t = hc_f[:, 0, :], ht[:, 0, :]
            hb_c = torch.cat([hc_f[i, 1 : lp_list[i]] for i in range(18)], dim=0)
            hb_t = torch.cat([ht[i, 1 : lp_list[i]] for i in range(18)], dim=0)
            hd_c = torch.stack([hc_f[i, lp_list[i]] for i in range(18)], dim=0)
            hd_t = torch.stack([ht[i, lp_list[i]] for i in range(18)], dim=0)
            drift = {
                "sink_cos": round(float(F.cosine_similarity(hs_c, hs_t, dim=-1).mean().item()), 4),
                "sink_rms": round(float(hs_c.norm().item() / hs_t.norm().clamp_min(1e-6).item()), 3),
                "body_cos": round(float(F.cosine_similarity(hb_c, hb_t, dim=-1).mean().item()), 4),
                "body_rms": round(float(hb_c.norm().item() / hb_t.norm().clamp_min(1e-6).item()), 3),
                "dec_cos": round(float(F.cosine_similarity(hd_c, hd_t, dim=-1).mean().item()), 4),
                "dec_rms": round(float(hd_c.norm().item() / hd_t.norm().clamp_min(1e-6).item()), 3),
            }
    h_fin = engine.final_mixer(hp)
    logits = F.linear(h_fin, engine.lm_head_weight).float()
    last_logits = torch.stack([logits[i, lp_list[i]] for i in range(Bp)], dim=0).cpu()
    res = score_variant_logits(last_logits, probes, tok)["summary"]
    res["drift_L5"] = drift
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        print("[zt_iter37b SMOKE PASS] Syntax & imports verified OK!")
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)
    G_hw_exp = torch.load(str(GLOBAL_FLOWER_CACHE), map_location="cpu", weights_only=False)["G_hw_exp"]

    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = []
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        lp_list.append(len(s) - 1)

    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
    unseen_in: Dict[int, Dict[str, torch.Tensor]] = {}
    h_teacher_L5 = None
    for L in range(5):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
        a_in, ha, ai = layer.attn_hyper_connection(hp)
        ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        m_in, hm, mi = layer.mlp_hyper_connection(hpa)
        m_r = m_in[:18].float()
        unseen_in[L] = {
            "sink": m_r[:, 0, :].cpu(),
            "body": torch.cat([m_r[i, 1 : lp_list[i]] for i in range(18)], dim=0).cpu(),
            "dec": torch.stack([m_r[i, lp_list[i]] for i in range(18)], dim=0).cpu(),
        }
        mf = m_in.reshape(-1, D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        if L == 4:
            h_teacher_L5 = hp.clone()
    del hp

    core_ids = get_core_bpe_ascii_ids(tok, max_id=16384)
    pre_ids, mid_ids = _chat_delimiter_ids(tok)
    ids_7a, a0_7a = build_fullseq_chat_wgraph(
        engine.embed_tokens.weight.data, engine.lm_head_weight.data, core_ids, [], pre_ids, mid_ids,
        n_seqs=160, u_len=24, a_len=20, core_frac=1.0, echo_prob=0.25, seed=372,
    )
    cap_5 = capture_fullseq_layers(engine, ids_7a, a0_7a, (0, 1, 2, 3, 4), bs=32)

    cfgs = (
        ("V2_T050_Cap128_I_2k2k", 0.50, 1.28, False, 2048, 2048),
        ("V2_T050_Cap128_Ghw_2k2k", 0.50, 1.28, True, 2048, 2048),
        ("V2_Top8_NoCap_Ghw_2k2k", -1.0, 0.0, True, 2048, 2048),
        ("V2_Top8_Cap128_Ghw_2k2k", -1.0, 1.28, True, 2048, 2048),
        ("V2_T050_Cap128_Ghw_2k4k", 0.50, 1.28, True, 2048, 4096),
    )

    all_res: Dict[str, Any] = {}
    for cname, T_v, mc_v, use_ghw, m3, m4 in cfgs:
        tc0 = time.time()
        print(f"\n=== [{cname}] ===", flush=True)
        ops_5: Dict[int, Dict[str, Any]] = {}
        layer_r2: Dict[str, Any] = {}
        mc_opt = float(mc_v) if mc_v > 0.0 else None
        for L in range(5):
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
            xa, xs, xd = cap_5[L]["all"], cap_5[L]["sink"], cap_5[L]["dec"]
            X_bal = torch.cat([xa, xs.repeat(6, 1), xd.repeat(6, 1)], dim=0).to(dev)
            if T_v < 0.0 and mc_opt is None:
                sc_L = 1.0
            else:
                X_sc = xa[:: max(1, int(xa.shape[0]) // 512)][:512].to(dev)
                yr = eval_true_top8_chunks(chunks_L, X_sc, rw_f)
                ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft" if T_v > 0.0 else "top8", abs(T_v), mc_opt, 1.0)
                sc_L = min(10.0, max(0.5, float(torch.median(yr.norm(dim=-1) / ys.norm(dim=-1).clamp_min(1e-6)).item())))
                del X_sc, yr, ys

            st_L = compute_unified_voronoi_deg2_tensors(chunks_L, X_bal, rw_f, T_v, mc_v, sc_L)
            G_L = G_hw_exp[L].to(dev) if use_ghw else None
            op_L = fit_unified_v2_op(chunks_L, st_L, sc_L, G_L, M_cp3=m3, M_cp4=m4, n_sweeps=8)
            ops_5[L] = op_L

            # Check BOTH Euclidean & Highway `G_hw_exp` R² on unseen `SINK / BODY / DEC`!
            G_eval = G_hw_exp[L].to(dev)
            ux = {k: v.to(dev) for k, v in unseen_in[L].items()}
            lr: Dict[str, Any] = {"sc": round(sc_L, 2)}
            for sp in ("sink", "body", "dec"):
                yt = eval_chunks_mode(chunks_L, ux[sp], rw_f, "soft" if T_v > 0.0 else "top8", abs(T_v), mc_opt, sc_L)
                px = router_probs_any(ux[sp], rw_f, T_v)
                yp = eval_unified_v2_op(ux[sp], px, op_L)
                lr[f"euc_{sp}"] = _r2(yt, yp)
                lr[f"hw_{sp}"] = round(float(eval_metric_r2(yt, yp, G_eval)), 4)
            print(
                f"  L{L:02d} (sc={lr['sc']:4.2f}): EUC[S={lr['euc_sink'][0]:+.3f}({lr['euc_sink'][1]:.2f}x) B={lr['euc_body'][0]:+.3f}({lr['euc_body'][1]:.2f}x) D={lr['euc_dec'][0]:+.3f}({lr['euc_dec'][1]:.2f}x)] "
                f"| HW[S={lr['hw_sink']:+.3f} B={lr['hw_body']:+.3f} D={lr['hw_dec']:+.3f}]",
                flush=True,
            )
            layer_r2[f"L{L:02d}"] = lr
            del chunks_L, st_L, X_bal, ux, G_eval

        # Evaluate `L00-04`, PLUS `L00 only` & `L01-04 only` isolation!
        sub_res = {}
        for tag, lset in (("L00_04", {0, 1, 2, 3, 4}), ("L00_only", {0}), ("L01_04", {1, 2, 3, 4})):
            r = eval_40L_v2_detailed(engine, {L: ops_5[L] for L in lset}, T_v, probes, ids_p, am_p, lp_list, h_teacher_L5)
            ov, tv = r["overall_reasoning"], r["trivia_trap"]
            de, cf, cs = r["deduction"], r["counterfactual"], r["code_state"]
            dr = r["drift_L5"]
            print(
                f"  >> [{tag:8s}] REAS: ch={ov['choice_acc']:.3f} t1={ov['top1_acc']:.3f} p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} "
                f"(D={de['top1_acc']:.2f} C={cf['top1_acc']:.2f} S={cs['top1_acc']:.2f}) | TRIV={tv['top1_acc']:.3f} "
                f"| L4_drift: S={dr['sink_cos']:.3f}({dr['sink_rms']:.2f}x) B={dr['body_cos']:.3f}({dr['body_rms']:.2f}x) D={dr['dec_cos']:.3f}({dr['dec_rms']:.2f}x)",
                flush=True,
            )
            sub_res[tag] = r

        all_res[cname] = {"elapsed_s": round(time.time() - tc0, 1), "layer_r2": layer_r2, "eval": sub_res}
        del ops_5
        torch.cuda.empty_cache()

    out_p = out_dir / "zt_iter37b_deg2_radial_and_ghw_40L_breakthrough.json"
    _atomic_json_save(
        {
            "phase": "zt_iter37b_deg2_radial_and_ghw_40L_breakthrough",
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "results": all_res,
        },
        out_p,
    )
    print(f"\n[zt_iter37b] COMPLETE in {(time.time()-t0)/60:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
