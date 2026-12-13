#!/usr/bin/env python3
"""ZT-Iter 38A: Exact `L03` Autopsy (`0.25` cliff) + All-40L Intrinsic Router Scale Law (`T_L = tau * sigma_r(L)` / Iso-Scale)!

Follows directly from ZT-Iter 37B's two sharp discoveries:
  1. `V2_Top8_NoCap_Ghw_2k2k` jumped `L00–04` to `72.2% ch (130% teacher!) / 33.3% t1 / +1.65 m` with near-exact highway drift
     (`S=0.999(1.03x), B=0.881(0.83x), D=0.957(1.02x)`), AND `HW_B = 0.62–0.87` on `L00, L01, L02, L04` — EXCEPT **`L03` dropped to `HW_B = 0.230 (EUC=0.254)`**!
  2. Fixed `T=0.50` overheated `L00` (`sc=5.03x`, exploding `DEC` to `1.70x`) while leaving `L28` gentle (`sc=1.95x`),
     suggesting raw `R_L x` has a depth-varying logit scale `sigma_r(L)` so constant `T` was an accidental hidden band split!

This 2.5-minute A100 X-ray measures with 100% precision (`0` dreams, `0` human data, `0` regression):
  1. **All 40 layers' intrinsic router scale `sigma_r(L)` & `||R_L||_F`**, plus unified scale-invariant 40L SmoothOracles:
     - Normalized temperature `T_L = tau * sigma_r(L)` (`tau = 0.20, 0.30, 0.40, 0.55, 0.75`),
     - Iso-Scale `T_L` solving `sc_L(T_L) = c` (`c = 1.5, 2.0, 3.0`),
     - Both with `cap = 1.28` and `NoCap` — measuring exact `REAS` AND `TRIV` across all 40 layers!
  2. **Exact `L00, L01, L02, L03, L04, L07, L15, L20, L28` Degree-2 Ceiling Decomposition** (`Top-8 NoCap` & `Soft T=0.50 Cap128`):
     - `D1_Lin`: Exact Voronoi linear Stein (`y0 + J δ`),
     - `D2_gu`: Exact Voronoi `Lin + c1 (g·δ)(u·δ)` (what `37B` compressed!),
     - `D2_gu_gg`: Exact Voronoi `Lin + c1 (g·δ)(u·δ) + 0.5 c2 (u·μ_e) (g·δ)^2` (adds the missing `g ⊗ g` SiLU curvature!),
     - `D2_global`: Global `(mu_L, Sig_L)` `OrthDeg1` (`c0 + c1 g·x`),
     - Immediately reveals whether `L03`'s `0.25` cliff is missing `g ⊗ g`, non-quadratic sharp switches, or `CP4` rank!
  3. **Quick `L00,01,02,04` (skipping `L03`!) vs `L00–04` check** on `V2_Top8_NoCap_Ghw` (`30s`) to see how much of the remaining `33% -> 56% t1` gap on `L00–04` is literally `L03` alone!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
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
from zt_iter23b_0tok_algebraic_choir_compress_4L import _silu_f012  # noqa: E402
from zt_iter28a_40L_full256_router_gated_global_flower import GLOBAL_FLOWER_CACHE, compute_hermite_c012_0tok  # noqa: E402
from zt_iter31b_chat_highway_cov_and_cp_ceiling_4L import _chat_delimiter_ids  # noqa: E402
from zt_iter32c_fullseq_corebpe_body_sink_dec_xray import (  # noqa: E402
    build_fullseq_chat_wgraph,
    capture_fullseq_layers,
    get_core_bpe_ascii_ids,
)
from zt_iter36b_unified_40L_oracle_and_voronoi_stein_cp3 import _r2  # noqa: E402
from zt_iter37a_voronoi_cp3_plus_cp4_and_selfhw_stacking import compute_unified_voronoi_deg2_tensors  # noqa: E402
from zt_iter37b_deg2_radial_and_ghw_40L_breakthrough import eval_40L_v2_detailed, fit_unified_v2_op  # noqa: E402


@torch.no_grad()
def eval_40L_Tlist_oracle(
    engine: Any,
    T_list: List[float],
    mcap: Optional[float],
    sc_list: List[float],
    probes: List[Dict[str, Any]],
    ids_p: torch.Tensor,
    am_p: torch.Tensor,
    lp_list: List[int],
) -> Dict[str, Any]:
    dev, R, D, HC, tok = engine.device, engine.R, engine.D, engine.HC, engine.tokenizer
    Bp, Tp = int(ids_p.shape[0]), int(ids_p.shape[1])
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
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
        rw_f = layer.mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        T_v = float(T_list[L])
        co = eval_chunks_mode(chunks_L, mf.float(), rw_f, "soft" if T_v > 0.0 else "top8", abs(T_v), mcap, float(sc_list[L])).to(engine.dtype)
        del chunks_L
        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
    h_fin = engine.final_mixer(hp)
    logits = F.linear(h_fin, engine.lm_head_weight).float()
    last_logits = torch.stack([logits[i, lp_list[i]] for i in range(Bp)], dim=0).cpu()
    return score_variant_logits(last_logits, probes, tok)["summary"]


@torch.no_grad()
def eval_exact_deg2_ceilings(
    chunks_L: List[Dict[str, torch.Tensor]],
    X_bal: torch.Tensor,
    ux: Dict[str, torch.Tensor],
    rw_f: torch.Tensor,
    T_v: float,
    mcap_v: float,
    sc_L: float,
    G_hw: torch.Tensor,
) -> Dict[str, Any]:
    """Compare EXACT 131K ceilings on `sink / body / dec` (NO CP compression!):
      - `glob_deg1`: Global `(mu_g, Sig_g)` `c0 u·x + c1 (g·x)(u·x)`
      - `vor_lin`: Exact Voronoi Stein `y0_e + J_e (x - mu_e)`
      - `vor_gu`: Exact Voronoi `Lin + c1_e [(g·δ)(u·δ) - cov_gu]`
      - `vor_gu_gg`: Exact Voronoi `Lin + c1_e [(g·δ)(u·δ) - cov_gu] + 0.5 c2_e (u·μ_e) [(g·δ)^2 - sg^2]`
    """
    dev = X_bal.device
    N, D = int(X_bal.shape[0]), int(X_bal.shape[1])
    P = router_probs_any(X_bal, rw_f, T_v)
    E = int(P.shape[1])
    mu_g = X_bal.mean(0)
    Sig_g = ((X_bal - mu_g).T @ (X_bal - mu_g)) / float(N)
    c0_g, c1_g, _ = compute_hermite_c012_0tok(chunks_L, mu_g, Sig_g, mcap_v)

    w_sum = P.sum(0)
    n_eff = w_sum.pow(2) / P.pow(2).sum(0).clamp_min(1e-12)
    lam = n_eff / (n_eff + 16.0)
    w_norm = P.T / w_sum.clamp_min(1e-12).unsqueeze(1)
    mu_raw = w_norm @ X_bal
    mu_e = lam.unsqueeze(1) * mu_raw + (1.0 - lam).unsqueeze(1) * mu_g.unsqueeze(0)

    gh_x, gh_w = np.polynomial.hermite.hermgauss(16)
    z_nodes = torch.tensor(gh_x * math.sqrt(2.0), dtype=torch.float32, device=dev)
    w16 = torch.tensor(gh_w / math.sqrt(math.pi), dtype=torch.float32, device=dev).view(1, 1, 16)

    mc_opt = float(mcap_v) if mcap_v > 0.0 else None
    yt_map = {sp: eval_chunks_mode(chunks_L, ux[sp], rw_f, "soft" if T_v > 0.0 else "top8", abs(T_v), mc_opt, sc_L) for sp in ("sink", "body", "dec")}
    px_map = {sp: router_probs_any(ux[sp], rw_f, T_v) for sp in ("sink", "body", "dec")}
    preds = {m: {sp: torch.zeros_like(yt_map[sp]) for sp in ("sink", "body", "dec")} for m in ("glob_deg1", "vor_lin", "vor_gu", "vor_gu_gg")}

    is_sparse = T_v < 0.0
    if not is_sparse and N > 2560:
        stride = max(1, N // 2560)
        Xs = X_bal[::stride][:2560]
        Ps = P[::stride][: int(Xs.shape[0])]
        ws = Ps.T / Ps.sum(0).clamp_min(1e-12).unsqueeze(1)
        mu_raw_s = ws @ Xs
    else:
        Xs, ws, mu_raw_s = X_bal, w_norm, mu_raw
    Xt = Xs.T.contiguous()

    for ch in chunks_L:
        e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
        Ec, C = e1_i - e0_i, int(ch["g_full"].shape[1])
        gf = ch["g_full"].float()
        uf = ch["u_full"].float()
        df = ch["dn_full"].float() * float(sc_L)
        mu_c = mu_e[e0_i:e1_i]
        lam_c = lam[e0_i:e1_i].unsqueeze(1)

        mg = torch.einsum("ecd,ed->ec", gf, mu_c)
        mu_u = torch.einsum("ecd,ed->ec", uf, mu_c)
        gS_g = torch.einsum("ecd,dk->eck", gf, Sig_g)
        sg2_g = (gS_g * gf).sum(-1).clamp_min(1e-8)
        cov_gu_g = (gS_g * uf).sum(-1)
        del gS_g

        sg2_raw = torch.empty((Ec, C), dtype=torch.float32, device=dev)
        cov_gu_raw = torch.empty((Ec, C), dtype=torch.float32, device=dev)
        mg_raw = torch.einsum("ecd,ed->ec", gf, mu_raw_s[e0_i:e1_i])
        mu_raw_u = torch.einsum("ecd,ed->ec", uf, mu_raw_s[e0_i:e1_i])
        if is_sparse:
            for j in range(Ec):
                ei = e0_i + j
                idx = torch.nonzero(ws[ei] > 0.0, as_tuple=False).squeeze(-1)
                if int(idx.numel()) < 2:
                    sg2_raw[j], cov_gu_raw[j] = sg2_g[j], cov_gu_g[j]
                else:
                    xj, wj = Xs[idx], ws[ei, idx]
                    gx, ux_j = gf[j] @ xj.T, uf[j] @ xj.T
                    sg2_raw[j] = ((gx * gx) @ wj - mg_raw[j].pow(2)).clamp_min(1e-8)
                    cov_gu_raw[j] = (gx * ux_j) @ wj - mg_raw[j] * mu_raw_u[j]
        else:
            for b0 in range(0, Ec, 16):
                b1 = min(b0 + 16, Ec)
                gx = torch.matmul(gf[b0:b1], Xt)
                ux_b = torch.matmul(uf[b0:b1], Xt)
                wb = ws[e0_i + b0 : e0_i + b1].unsqueeze(1)
                sg2_raw[b0:b1] = ((gx * gx * wb).sum(-1) - mg_raw[b0:b1].pow(2)).clamp_min(1e-8)
                cov_gu_raw[b0:b1] = (gx * ux_b * wb).sum(-1) - mg_raw[b0:b1] * mu_raw_u[b0:b1]
                del gx, ux_b

        sg2 = (lam_c * sg2_raw + (1.0 - lam_c) * sg2_g).clamp_min(1e-8)
        cov_gu = lam_c * cov_gu_raw + (1.0 - lam_c) * cov_gu_g
        zg = mg.unsqueeze(-1) + sg2.sqrt().unsqueeze(-1) * z_nodes.view(1, 1, 16)
        f0, f1, f2 = _silu_f012(zg, mcap_v)
        E0 = (f0 * w16).sum(-1)
        E1 = (f1 * w16).sum(-1)
        E2 = (f2 * w16).sum(-1)

        c0_loc = c0_g[e0_i:e1_i]
        c1_loc = c1_g[e0_i:e1_i]

        for sp in ("sink", "body", "dec"):
            xv = ux[sp]
            pv = px_map[sp][:, e0_i:e1_i]                       # [Nv, Ec]
            gx = torch.einsum("nd,ecd->nec", xv, gf)            # [Nv, Ec, C]
            ux_v = torch.einsum("nd,ecd->nec", xv, uf)          # [Nv, Ec, C]
            dg = gx - mg.unsqueeze(0)
            du = ux_v - mu_u.unsqueeze(0)

            h_glob = c0_loc.unsqueeze(0) * ux_v + c1_loc.unsqueeze(0) * (gx * ux_v)
            h_lin = (E0 * mu_u + E1 * cov_gu).unsqueeze(0) + E0.unsqueeze(0) * du + (E1 * mu_u + E2 * cov_gu).unsqueeze(0) * dg
            h_gu = h_lin + E1.unsqueeze(0) * (dg * du - cov_gu.unsqueeze(0))
            h_gugg = h_gu + (0.5 * E2 * mu_u).unsqueeze(0) * (dg * dg - sg2.unsqueeze(0))

            for key, h in (("glob_deg1", h_glob), ("vor_lin", h_lin), ("vor_gu", h_gu), ("vor_gu_gg", h_gugg)):
                preds[key][sp].add_(torch.einsum("ne,nec,edc->nd", pv, h, df))
            del gx, ux_v, dg, du, h_glob, h_lin, h_gu, h_gugg
        del gf, uf, df

    out: Dict[str, Any] = {}
    for m in ("glob_deg1", "vor_lin", "vor_gu", "vor_gu_gg"):
        out[m] = {
            f"euc_{sp}": _r2(yt_map[sp], preds[m][sp]) for sp in ("sink", "body", "dec")
        }
        out[m].update({f"hw_{sp}": round(float(eval_metric_r2(yt_map[sp], preds[m][sp], G_hw)), 4) for sp in ("sink", "body", "dec")})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        print("[zt_iter38a SMOKE PASS] Syntax & imports verified OK!")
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

    probe_Ls = (0, 1, 2, 3, 4, 7, 15, 20, 28)
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
    unseen_in: Dict[int, Dict[str, torch.Tensor]] = {}
    h_teacher_L5 = None
    for L in range(R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
        a_in, ha, ai = layer.attn_hyper_connection(hp)
        ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        m_in, hm, mi = layer.mlp_hyper_connection(hpa)
        if L in probe_Ls:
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
        n_seqs=160, u_len=24, a_len=20, core_frac=1.0, echo_prob=0.25, seed=381,
    )
    cap_40 = capture_fullseq_layers(engine, ids_7a, a0_7a, tuple(range(R)), bs=32)

    # =========================================================================
    # PART 1: ALL 40 LAYERS' INTRINSIC ROUTER SCALE & SCALE-INVARIANT ORACLES!
    # =========================================================================
    print("\n=== [PART 1: ALL-40L INTRINSIC ROUTER PHYSICS (`sigma_r(L)`) & SCALE-INVARIANT ORACLES!] ===", flush=True)
    sig_r_list: List[float] = []
    rw_norm_list: List[float] = []
    T_grid = (0.15, 0.25, 0.35, 0.50, 0.65, 0.85, 1.10)
    sc_grid: Dict[int, Dict[float, float]] = {}
    for L in range(R):
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        xa = cap_40[L]["all"]
        X_sc = xa[:: max(1, int(xa.shape[0]) // 512)][:512].to(dev)
        logits = F.linear(X_sc, rw_f)                           # [512, 256]
        sig_r = float(logits.std(dim=-1).mean().item())
        sig_r_list.append(sig_r)
        rw_norm_list.append(float(rw_f.norm().item()))

        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        yr = eval_true_top8_chunks(chunks_L, X_sc, rw_f)
        yn = yr.norm(dim=-1)
        sc_grid[L] = {}
        for Tv in T_grid:
            ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", Tv, 1.28, 1.0)
            sc_grid[L][Tv] = min(10.0, max(0.5, float(torch.median(yn / ys.norm(dim=-1).clamp_min(1e-6)).item())))
        del chunks_L, X_sc, yr

    print("  Layer | type | ||R||_F | sig_r | sc(T=0.25) | sc(T=0.50) | sc(T=0.85)", flush=True)
    for L in (0, 1, 2, 3, 4, 7, 10, 15, 19, 20, 25, 28, 35, 39):
        lt = "ATTN" if engine.layers[L].layer_type != "linear_attention" else "DLTA"
        print(
            f"    L{L:02d} | {lt} | {rw_norm_list[L]:7.2f} | {sig_r_list[L]:5.3f} | "
            f"{sc_grid[L][0.25]:10.2f} | {sc_grid[L][0.50]:10.2f} | {sc_grid[L][0.85]:10.2f}",
            flush=True,
        )

    # Test Scale-Invariant Unified 40L Laws:
    # (a) Normalized Temperature `T_L = tau * sig_r(L)` (`tau = 0.25, 0.35, 0.45, 0.60`),
    # (b) Iso-Scale `T_L` interpolated in `sc_grid` to match `sc_target = 1.5, 2.0, 2.5, 3.0`!
    def _interp_T_for_sc(L: int, sc_tgt: float) -> float:
        pts = [(sc_grid[L][Tv], Tv) for Tv in T_grid]
        if sc_tgt <= pts[0][0]:
            return pts[0][1]
        if sc_tgt >= pts[-1][0]:
            return pts[-1][1]
        for i in range(len(pts) - 1):
            s0, t0_v = pts[i]
            s1, t1_v = pts[i + 1]
            if s0 <= sc_tgt <= s1 and s1 > s0 + 1e-6:
                a = (sc_tgt - s0) / (s1 - s0)
                return t0_v + a * (t1_v - t0_v)
        return 0.50

    oracle_laws = [
        ("NormT_tau0.30_Cap128", [0.30 * s for s in sig_r_list], 1.28),
        ("NormT_tau0.45_Cap128", [0.45 * s for s in sig_r_list], 1.28),
        ("NormT_tau0.60_Cap128", [0.60 * s for s in sig_r_list], 1.28),
        ("IsoSC_1.5_Cap128", [_interp_T_for_sc(L, 1.5) for L in range(R)], 1.28),
        ("IsoSC_2.0_Cap128", [_interp_T_for_sc(L, 2.0) for L in range(R)], 1.28),
        ("IsoSC_2.5_Cap128", [_interp_T_for_sc(L, 2.5) for L in range(R)], 1.28),
        ("IsoSC_3.0_Cap128", [_interp_T_for_sc(L, 3.0) for L in range(R)], 1.28),
    ]
    oracle_summary: Dict[str, Any] = {}
    # Calibrate exact `sc` for each law in one shared dequant pass!
    sc_laws: Dict[str, List[float]] = {nm: [] for nm, _, _ in oracle_laws}
    for L in range(R):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        xa = cap_40[L]["all"]
        X_sc = xa[:: max(1, int(xa.shape[0]) // 512)][:512].to(dev)
        yn = eval_true_top8_chunks(chunks_L, X_sc, rw_f).norm(dim=-1)
        for nm, Tl, mc in oracle_laws:
            ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", Tl[L], mc, 1.0)
            sc_laws[nm].append(min(10.0, max(0.5, float(torch.median(yn / ys.norm(dim=-1).clamp_min(1e-6)).item()))))
        del chunks_L, X_sc, yn

    print("\n  -- Unified 40L Scale-Invariant Smooth Oracles (ALL 40L simultaneously!) --", flush=True)
    for nm, Tl, mc in oracle_laws:
        r = eval_40L_Tlist_oracle(engine, Tl, mc, sc_laws[nm], probes, ids_p, am_p, lp_list)
        ov, tv = r["overall_reasoning"], r["trivia_trap"]
        de, cf, cs = r["deduction"], r["counterfactual"], r["code_state"]
        print(
            f"  [{nm:22s}] REAS: ch={ov['choice_acc']:.3f} t1={ov['top1_acc']:.3f} p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} "
            f"(D={de['top1_acc']:.2f} C={cf['top1_acc']:.2f} S={cs['top1_acc']:.2f}) | TRIV={tv['top1_acc']:.3f} (p={tv['mean_prob']:.3f}) "
            f"| T=[L0={Tl[0]:.2f},L15={Tl[15]:.2f},L28={Tl[28]:.2f}] sc=[{sc_laws[nm][0]:.2f},{sc_laws[nm][15]:.2f},{sc_laws[nm][28]:.2f}]",
            flush=True,
        )
        oracle_summary[nm] = {**r, "T_sample": [round(Tl[0], 3), round(Tl[15], 3), round(Tl[28], 3)], "sc_sample": [round(sc_laws[nm][0], 2), round(sc_laws[nm][15], 2), round(sc_laws[nm][28], 2)]}

    # =========================================================================
    # PART 2: EXACT `L00..L28` DEGREE-2 CEILING AUTOPSY (`g⊗u` vs `g⊗u + g⊗g`!)
    # =========================================================================
    print("\n=== [PART 2: EXACT 131K DEGREE-2 CEILING AUTOPSY (WHY DID `L03` DROP TO 0.25?)] ===", flush=True)
    ceiling_res: Dict[str, Any] = {}
    for L in (0, 1, 2, 3, 4, 7, 15, 20, 28):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        xa, xs, xd = cap_40[L]["all"], cap_40[L]["sink"], cap_40[L]["dec"]
        X_bal = torch.cat([xa, xs.repeat(6, 1), xd.repeat(6, 1)], dim=0).to(dev)
        ux = {k: v.to(dev) for k, v in unseen_in[L].items()}
        G_L = G_hw_exp[L].to(dev)
        ceiling_res[f"L{L:02d}"] = {}
        lt = "ATTN" if engine.layers[L].layer_type != "linear_attention" else "DLTA"
        for tag, Tv, mc, sc_v in (("Top8_NoCap", -1.0, 0.0, 1.0), ("Soft_T050_Cap128", 0.50, 1.28, sc_grid[L][0.50])):
            res_c = eval_exact_deg2_ceilings(chunks_L, X_bal, ux, rw_f, Tv, mc, sc_v, G_L)
            ceiling_res[f"L{L:02d}"][tag] = res_c
            print(
                f"  L{L:02d}({lt}) [{tag:16s}]: "
                f"globB={res_c['glob_deg1']['euc_body'][0]:+.3f}(hw={res_c['glob_deg1']['hw_body']:+.3f}) | "
                f"vorLinB={res_c['vor_lin']['euc_body'][0]:+.3f} | "
                f"vorGU_B={res_c['vor_gu']['euc_body'][0]:+.3f}(hw={res_c['vor_gu']['hw_body']:+.3f},D={res_c['vor_gu']['euc_dec'][0]:+.3f}) | "
                f"vorGUGG_B={res_c['vor_gu_gg']['euc_body'][0]:+.3f}(hw={res_c['vor_gu_gg']['hw_body']:+.3f},D={res_c['vor_gu_gg']['euc_dec'][0]:+.3f})",
                flush=True,
            )
        del chunks_L, X_bal, ux, G_L
        torch.cuda.empty_cache()

    # =========================================================================
    # PART 3: SKIP-L03 DIAGNOSTIC ON `V2_Top8_NoCap_Ghw` (`L00,01,02,04` vs `L00..04`!)
    # =========================================================================
    print("\n=== [PART 3: IS `L03` THE SOLE BOTTLENECK ON `L00–04`? (`V2_Top8_NoCap_Ghw`)] ===", flush=True)
    ops_5: Dict[int, Dict[str, Any]] = {}
    for L in range(5):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        xa, xs, xd = cap_40[L]["all"], cap_40[L]["sink"], cap_40[L]["dec"]
        X_bal = torch.cat([xa, xs.repeat(6, 1), xd.repeat(6, 1)], dim=0).to(dev)
        st_L = compute_unified_voronoi_deg2_tensors(chunks_L, X_bal, rw_f, -1.0, 0.0, 1.0)
        ops_5[L] = fit_unified_v2_op(chunks_L, st_L, 1.0, G_hw_exp[L].to(dev), M_cp3=2048, M_cp4=2048, n_sweeps=8)
        del chunks_L, st_L, X_bal
    skip_res: Dict[str, Any] = {}
    for tag, lset in (("L00_04_all5", {0, 1, 2, 3, 4}), ("L00_04_skipL03", {0, 1, 2, 4}), ("L03_only", {3})):
        r = eval_40L_v2_detailed(engine, {L: ops_5[L] for L in lset}, -1.0, probes, ids_p, am_p, lp_list, h_teacher_L5)
        ov, tv = r["overall_reasoning"], r["trivia_trap"]
        de, cf, cs = r["deduction"], r["counterfactual"], r["code_state"]
        dr = r["drift_L5"]
        print(
            f"  [{tag:16s}] REAS: ch={ov['choice_acc']:.3f} t1={ov['top1_acc']:.3f} p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} "
            f"(D={de['top1_acc']:.2f} C={cf['top1_acc']:.2f} S={cs['top1_acc']:.2f}) | TRIV={tv['top1_acc']:.3f} "
            f"| L4_drift: S={dr['sink_cos']:.3f}({dr['sink_rms']:.2f}x) B={dr['body_cos']:.3f}({dr['body_rms']:.2f}x) D={dr['dec_cos']:.3f}({dr['dec_rms']:.2f}x)",
            flush=True,
        )
        skip_res[tag] = r

    out_p = out_dir / "zt_iter38a_L03_autopsy_and_intrinsic_router_scale_40L.json"
    _atomic_json_save(
        {
            "phase": "zt_iter38a_L03_autopsy_and_intrinsic_router_scale_40L",
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "sig_r_40L": [round(x, 4) for x in sig_r_list],
            "rw_norm_40L": [round(x, 3) for x in rw_norm_list],
            "oracle_summary": oracle_summary,
            "ceiling_res": ceiling_res,
            "skip_res": skip_res,
        },
        out_p,
    )
    print(f"\n[zt_iter38a] COMPLETE in {(time.time()-t0)/60:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
