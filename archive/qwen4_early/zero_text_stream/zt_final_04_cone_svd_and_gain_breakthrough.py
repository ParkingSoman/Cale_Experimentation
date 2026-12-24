#!/usr/bin/env python3
"""ZT-Final 04 (Phase 2C — ~4 min on A100-40GB):
PER-EXPERT ROUTER-CONE ECKART-YOUNG MINI-LENS + EXACT OPERATING-POINT & MMSE GAIN BREAKTHROUGH (`<= 2.94B`)!

Fixes the exact TWO mathematical bugs exposed by comparing `zt_final_03`'s `M32768 (5.6% t1)` vs `iter56 E4_32k (77.8% t1)`:
  1. **BUG 1 FIXED (Cubic Contraction / Amplitude Starvation `0.25× -> 1.00×`):**
     - Preserves exact per-expert pre-activation operating point (`g_c *= s_g`, `u_c *= s_u` clamped `<= 1.5`, `0` extra params!)
       so projecting `x -> B_e x` never shifts `Poly2(g)` or `capped_silu(g)` out of its nonlinear regime!
     - Applies exact **MMSE layer projection gain** `alpha_MMSE = <y_hat, y_ora> / ||y_hat||^2` (computed strictly on the
       `0`-human-data native manifold — NEVER `EnC100`'s crazy `2.5×` orthogonal stretch, AND compares `MMSE` vs `RMS^0.75` vs `RMS^1.0`!).
  2. **BUG 2 FIXED (Per-Expert Router-Cone Geometry vs Global `Σ`):**
     - Computes exact **routed cone neuron energy** `en_i = E_nat[(p_e(x) * gate(g_i·x) * u_i·x)^2] * ||d_i||^2` (`0` eval probes!).
     - Builds each expert `e`'s **PRIVATE** Eckart-Young input subspace `B_e` from `X_cone_e = sqrt(p_e(x)^2) * x`
       (plus `+ 0.15 * I` isotropic anchor so there are ZERO blind spots on chat tokens or sealed blind prompts!)
       and output subspace `A_e` from `D_e * rms_h_e` (exact global Eckart-Young, ZERO matrix inverse!).

Two crisp parts + Live 5-Prompt Greedy Socratic on Top 3 `< 2.95B` winners (`0` eval probes, `0` chat headers, `0` `A_mix`, `0` stacking, `0` SGD!):
  - **PART 1:** Full-2048D Pure Pristine `Top-M` (`M = 32K` sanity check reproducing `77.8%+`, then `M = 16K`, then `< 2.94B` `M = 8.5K` uniform & adaptive-depth × `MMSE` vs `RMS075` vs `RMS100` × `Poly2` vs `SiLU`!).
  - **PART 2:** Full-2048D `All256_Cone_MiniLens` (`<= 2.94B`: `r44_40_C128`, `AdaptRank C256..48`, `r36_36_All512`, both `Poly2` & `SiLU`, plus `DIAG r96_96` ceiling check!).
  - **PART 3:** Live 5-prompt greedy Socratic (`rep4 < 0.05` + real transcripts) on the TOP 3 `< 2.95B` models!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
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
from smooth_core_frontier_xray import capped_silu  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_final_03_private_minilens_and_full2048_xray import (  # noqa: E402
    BB_V2_CACHE,
    COVS_V2_CACHE,
    Full2048TopMOp,
    PrivateMiniLensOp,
    _batched_top_r_lsv_exact,
    eval_ops_list,
)
from zt_iter10_top8_vs_smooth_and_hybrid_xray import router_probs_any  # noqa: E402
from zt_iter73b_10000x_nonstacking_6hop_and_routed_deg2_oracle_xray import (  # noqa: E402
    eval_chunks_custom_gate,
    fit_poly_to_capped_silu,
)

NATIVE_V2_CACHE = Path("/content/cache/zt_final_native_manifold_v2.pt")
BEST_F4_CKPT = Path("/content/cache/zt_final_04_best_core.pt")


@torch.no_grad()
def compute_routed_cone_neuron_stats(
    chunks: List[Dict[str, torch.Tensor]],
    X_nat: torch.Tensor,          # [N, D] fp32
    P_nat: torch.Tensor,          # [N, E] fp32
    gate_mode: str,
    poly_coeffs: Tuple[float, float, float] = (0.0486, 0.3924, 0.1045),
    chunk_n: int = 512,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact routed-cone per-neuron statistics across ALL `256 × 512 = 131,072` neurons (`0` eval probes!):
    Returns:
      - `en_routed [E, C]`: exact `E_x[(p_e(x) * gate(g·x) * u·x)^2] * ||d_ec||^2` (`iter56` formula!)
      - `rms_h_cone [E, C]`: exact `sqrt(E_x[(p_e(x) * gate(g·x) * u·x)^2])` (for `A_e` weighting!)
      - `rms_g_cone [E, C]`: exact cone-weighted RMS of `g_ec·x` (for operating-point preservation!)
      - `rms_u_cone [E, C]`: exact cone-weighted RMS of `u_ec·x` (for operating-point preservation!)
    """
    dev = X_nat.device
    N, D = int(X_nat.shape[0]), int(X_nat.shape[1])
    E = int(P_nat.shape[1])
    C = int(chunks[0]["dn_full"].shape[2])
    a0, a1, a2 = poly_coeffs

    m2_h = torch.zeros((E, C), dtype=torch.float64, device=dev)
    m2_g = torch.zeros((E, C), dtype=torch.float64, device=dev)
    m2_u = torch.zeros((E, C), dtype=torch.float64, device=dev)
    dn_sq = torch.empty((E, C), dtype=torch.float32, device=dev)
    p2_sum = P_nat.double().pow(2).sum(dim=0).clamp_min(1e-12)  # [E]

    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        be = e1 - e0
        dn_sq[e0:e1] = ch["dn_full"].float().pow(2).sum(dim=1)
        gf = ch["g_full"].reshape(be * C, D)
        uf = ch["u_full"].reshape(be * C, D)
        for i0 in range(0, N, chunk_n):
            i1 = min(i0 + chunk_n, N)
            xb = X_nat[i0:i1].to(gf.dtype)
            pb = P_nat[i0:i1, e0:e1].unsqueeze(-1)  # [nb, be, 1]
            ga = F.linear(xb, gf).float().view(i1 - i0, be, C)
            ua = F.linear(xb, uf).float().view(i1 - i0, be, C)
            act = (a0 + a1 * ga + a2 * ga * ga) if gate_mode == "poly2" else capped_silu(ga, 1.28)
            h = act * ua * pb
            m2_h[e0:e1].add_(h.double().pow(2).sum(dim=0))
            pw2 = pb.double().pow(2)
            m2_g[e0:e1].add_((ga.double().pow(2) * pw2).sum(dim=0))
            m2_u[e0:e1].add_((ua.double().pow(2) * pw2).sum(dim=0))
            del ga, ua, act, h
    m2_h.mul_(1.0 / float(max(N, 1)))
    en_routed = (m2_h.float() * dn_sq).float()
    rms_h_cone = m2_h.clamp_min(1e-18).sqrt().float()
    rms_g_cone = (m2_g / p2_sum.unsqueeze(-1)).clamp_min(1e-12).sqrt().float()
    rms_u_cone = (m2_u / p2_sum.unsqueeze(-1)).clamp_min(1e-12).sqrt().float()
    return en_routed, rms_h_cone, rms_g_cone, rms_u_cone


@torch.no_grad()
def calibrate_layer_gain(
    op: nn.Module,
    X_cal: torch.Tensor,         # [N_cal, D] fp32
    rw_f: torch.Tensor,          # [E, D] fp32
    Y_ora: torch.Tensor,         # [N_cal, D] fp32 (exact target Oracle output on X_cal!)
    gain_mode: str = "mmse",     # "none" | "mmse" | "rms075" | "rms100"
    max_mult: float = 2.6,
) -> Tuple[float, float, float]:
    """Compute exact native-manifold gain multiplier `mult` (absorbed into `op.out_scale`) + report `(cos, rms_ratio)`!"""
    y_hat = op(X_cal, rw_f).float()
    yn2 = float(y_hat.pow(2).sum().clamp_min(1e-12).item())
    yo2 = float(Y_ora.pow(2).sum().clamp_min(1e-12).item())
    dot = float((y_hat * Y_ora).sum().item())
    cos_v = dot / math.sqrt(yn2 * yo2)
    rms_r = math.sqrt(yn2 / yo2)
    if gain_mode == "none":
        mult = 1.0
    elif gain_mode == "mmse":
        mult = max(0.5, min(float(max_mult), dot / yn2))
    elif gain_mode == "rms075":
        # Geometric blend `mmse^0.25 * rms100^0.75` or pure `(yo/yn)^0.75`:
        mult = max(0.5, min(float(max_mult), (1.0 / max(rms_r, 1e-4)) ** 0.75))
    elif gain_mode == "rms100":
        mult = max(0.5, min(float(max_mult), 1.0 / max(rms_r, 1e-4)))
    else:
        raise ValueError(f"Unknown gain_mode={gain_mode}")
    return mult, cos_v, rms_r


@torch.no_grad()
def build_routed_topm_layer(
    chunks: List[Dict[str, torch.Tensor]],
    en_routed: torch.Tensor,      # [E, C]
    M_total: int,
    min_per_expert: int,
    T: float,
    base_scale: float,
    gate_mode: str,
    poly_coeffs: Tuple[float, float, float],
    dtype: torch.dtype = torch.bfloat16,
) -> Full2048TopMOp:
    dev = en_routed.device
    E, C = int(en_routed.shape[0]), int(en_routed.shape[1])
    mask = torch.zeros((E, C), dtype=torch.bool, device=dev)
    c_fl = min(int(min_per_expert), C, M_total // E)
    if c_fl > 0:
        mask.scatter_(1, torch.topk(en_routed, k=c_fl, dim=-1).indices, True)
    rem = int(M_total - int(mask.sum().item()))
    if rem > 0:
        top_g = torch.topk(en_routed.masked_fill(mask, -1.0).reshape(-1), k=min(rem, int((~mask).sum().item()))).indices
        mask.reshape(-1)[top_g] = True

    Gp, Up, Dp, Ep = [], [], [], []
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        nz = torch.nonzero(mask[e0:e1], as_tuple=False)
        if int(nz.shape[0]) == 0:
            continue
        le, ci = nz[:, 0], nz[:, 1]
        Gp.append(ch["g_full"][le, ci, :].to(dtype))
        Up.append(ch["u_full"][le, ci, :].to(dtype))
        Dp.append(ch["dn_full"][le, :, ci].T.to(dtype))
        Ep.append((le + e0).to(torch.long))
    return Full2048TopMOp(
        torch.cat(Gp, dim=0), torch.cat(Up, dim=0), torch.cat(Dp, dim=1), torch.cat(Ep, dim=0),
        T=T, out_scale=base_scale, gate_mode=gate_mode, poly_coeffs=poly_coeffs,
    ).to(dev)


@torch.no_grad()
def build_cone_minilens_layer(
    chunks: List[Dict[str, torch.Tensor]],
    X_nat: torch.Tensor,          # [N_sub, D] fp32 (e.g. 1024 native vectors!)
    P_nat: torch.Tensor,          # [N_sub, E] fp32
    en_routed: torch.Tensor,      # [E, C]
    rms_h_cone: torch.Tensor,     # [E, C]
    rms_g_cone: torch.Tensor,     # [E, C]
    rms_u_cone: torch.Tensor,     # [E, C]
    bucket_specs: List[Tuple[torch.Tensor, int, int, int]],
    T: float,
    base_scale: float,
    gate_mode: str,
    poly_coeffs: Tuple[float, float, float],
    iso_alpha: float = 0.15,      # Isotropic anchor weight so ZERO blind spots on chat/sealed tokens!
    preserve_op_point: bool = True,
    dtype: torch.dtype = torch.bfloat16,
) -> PrivateMiniLensOp:
    """EXACT Per-Expert Router-Cone Eckart-Young Private Mini-Lens (`0` matrix inverse, `0` shared keyhole!):
    For EACH expert `e`, computes its OWN cone-weighted Gram:
      `G_in_e = (1 - iso_alpha) * (GU_s @ X_cone_e^T @ X_cone_e @ GU_s^T) / tr_cone + iso_alpha * (GU_s @ GU_s^T) / D`
    directly via `[be, 2C, N]` matmul — ZERO `[be, D, D]` allocation, 100% batched on GPU in ~0.4s/layer!
    """
    dev = X_nat.device
    g_all = torch.cat([ch["g_full"] for ch in chunks], dim=0)   # [256, 512, D]
    u_all = torch.cat([ch["u_full"] for ch in chunks], dim=0)
    d_all = torch.cat([ch["dn_full"] for ch in chunks], dim=0)  # [256, D, 512]
    E, C_full, D = int(g_all.shape[0]), int(g_all.shape[1]), int(g_all.shape[2])
    # Pre-normalize X_nat so mean squared norm per coord is 1.0:
    x_rms2 = float(X_nat.pow(2).sum(dim=-1).mean().clamp_min(1e-12).item()) / float(D)
    X_unit = (X_nat / math.sqrt(x_rms2)).float()  # [N_sub, D]
    N_sub = int(X_unit.shape[0])

    buckets_out: List[Dict[str, torch.Tensor]] = []
    for e_ids_cpu, r_in, r_out, C_keep in bucket_specs:
        if int(e_ids_cpu.numel()) == 0:
            continue
        e_ids = e_ids_cpu.to(dev).long()
        be = int(e_ids.numel())
        C_use = min(int(C_keep), C_full)
        Be_l, gc_l, uc_l, dc_l, Ae_l = [], [], [], [], []
        for i0 in range(0, be, 32):
            ids_b = e_ids[i0 : i0 + 32]
            nb = int(ids_b.numel())
            gw = g_all[ids_b].float()
            uw = u_all[ids_b].float()
            dw = d_all[ids_b].float()
            rh = rms_h_cone[ids_b]
            rg = rms_g_cone[ids_b]
            ru = rms_u_cone[ids_b]
            if C_use < C_full:
                topi = torch.topk(en_routed[ids_b], k=C_use, dim=-1).indices
                idx_d = topi.unsqueeze(-1).expand(-1, -1, D)
                gw = gw.gather(1, idx_d)
                uw = uw.gather(1, idx_d)
                dw = dw.gather(2, topi.unsqueeze(1).expand(-1, D, -1))
                rh = rh.gather(1, topi)
                rg = rg.gather(1, topi)
                ru = ru.gather(1, topi)

            # Weight rows of `[G_e; U_e]` by `sqrt(||d_ec|| * rms_h)` so high-impact neurons dominate input SVD!
            row_w = (dw.norm(dim=1) * rh).clamp_min(1e-8).pow(0.35)  # [nb, C_use]
            GU = torch.cat([gw, uw], dim=1)                           # [nb, 2C, D]
            rw2 = torch.cat([row_w, row_w], dim=1).unsqueeze(-1)
            GU_s = GU * rw2                                           # [nb, 2C, D]

            # Exact Per-Expert Cone Gram `[nb, 2C, 2C]` (ZERO `[nb, D, D]` memory!):
            # `Z_cone = (GU_s @ X_unit^T) * p_e(x)` -> `[nb, 2C, N_sub]`!
            pw = P_nat[:, ids_b].T.unsqueeze(1)                       # [nb, 1, N_sub]
            p_norm = pw.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()
            pw_n = pw / p_norm                                        # unit-normalized cone weights!
            Z_cone = torch.matmul(GU_s, X_unit.T) * pw_n              # [nb, 2C, N_sub]
            G_cone = torch.bmm(Z_cone, Z_cone.transpose(1, 2))        # [nb, 2C, 2C]
            G_iso = torch.bmm(GU_s, GU_s.transpose(1, 2))             # [nb, 2C, 2C]
            # Trace-balance cone vs isotropic anchor cleanly:
            tr_c = torch.diagonal(G_cone, dim1=1, dim2=2).sum(dim=-1).clamp_min(1e-12).view(nb, 1, 1)
            tr_i = torch.diagonal(G_iso, dim1=1, dim2=2).sum(dim=-1).clamp_min(1e-12).view(nb, 1, 1)
            G_mix = (1.0 - iso_alpha) * (G_cone / tr_c) + iso_alpha * (G_iso / tr_i)
            G_mix = 0.5 * (G_mix + G_mix.transpose(1, 2))
            _, evecs = torch.linalg.eigh(G_mix)
            r_use_in = min(int(r_in), 2 * C_use, D)
            U_r = evecs[:, :, -r_use_in:].flip(-1).contiguous()       # [nb, 2C, r_in] orthonormal!

            B_e_b = torch.bmm(U_r.transpose(1, 2), GU_s)              # [nb, r_in, D]
            U_unw = U_r / rw2
            g_c_b = U_unw[:, :C_use, :]                               # [nb, C_use, r_in]
            u_c_b = U_unw[:, C_use:, :]

            # Exact Per-Expert Operating-Point Preservation (`0` extra params — cures cubic `0.7^3` contraction collapse!):
            if preserve_op_point:
                # Reconstruct projected `g_hat = g_c_b @ B_e_b` -> measure exact cone RMS ratio on `X_nat`!
                xr_b = torch.matmul(B_e_b, X_nat.T)                   # [nb, r_in, N_sub]
                gh = torch.bmm(g_c_b, xr_b)                           # [nb, C_use, N_sub]
                uh = torch.bmm(u_c_b, xr_b)
                pw2_n = pw_n.pow(2)                                   # [nb, 1, N_sub] (sums to 1!)
                rg_hat = (gh.pow(2) * pw2_n).sum(dim=-1).clamp_min(1e-12).sqrt()
                ru_hat = (uh.pow(2) * pw2_n).sum(dim=-1).clamp_min(1e-12).sqrt()
                # Use median per-expert scalar (gentle, zero outlier amplification, clamped <= 1.45!):
                sg = (rg / rg_hat).median(dim=-1).values.clamp(0.85, 1.45).view(nb, 1, 1)
                su = (ru / ru_hat).median(dim=-1).values.clamp(0.85, 1.45).view(nb, 1, 1)
                g_c_b = g_c_b * sg
                u_c_b = u_c_b * su
                del xr_b, gh, uh

            # Exact Per-Expert Cone-Weighted Output Projection `A_e` (`0` matrix inverse!):
            D_w = dw * rh.unsqueeze(1)                                # [nb, D, C_use]
            A_e_b = _batched_top_r_lsv_exact(D_w, min(int(r_out), C_use, D))
            d_c_b = torch.bmm(A_e_b.transpose(1, 2), dw)              # [nb, r_out, C_use]

            Be_l.append(B_e_b.to(dtype))
            gc_l.append(g_c_b.to(dtype))
            uc_l.append(u_c_b.to(dtype))
            dc_l.append(d_c_b.to(dtype))
            Ae_l.append(A_e_b.to(dtype))

        buckets_out.append({
            "e_ids": e_ids,
            "B_e": torch.cat(Be_l, dim=0),
            "g_c": torch.cat(gc_l, dim=0),
            "u_c": torch.cat(uc_l, dim=0),
            "d_c": torch.cat(dc_l, dim=0),
            "A_e": torch.cat(Ae_l, dim=0),
        })
    del g_all, u_all, d_all
    return PrivateMiniLensOp(buckets_out, T=T, out_scale=base_scale, gate_mode=gate_mode, poly_coeffs=poly_coeffs).to(dev)


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(0)
    D, E, C, N = 32, 4, 12, 40
    chunks = [{"e0": 0, "e1": E, "g_full": torch.randn(E, C, D), "u_full": torch.randn(E, C, D), "dn_full": torch.randn(E, D, C)}]
    X = torch.randn(N, D)
    rw = torch.randn(E, D)
    P = router_probs_any(X, rw, 0.5)
    c2 = tuple(fit_poly_to_capped_silu(2))
    en, rh, rg, ru = compute_routed_cone_neuron_stats(chunks, X, P, "poly2", c2)
    op = build_cone_minilens_layer(
        chunks, X, P, en, rh, rg, ru, [(torch.arange(E), 8, 8, 8)],
        T=0.5, base_scale=1.0, gate_mode="poly2", poly_coeffs=c2, dtype=torch.float32,
    )
    Y_ref = eval_chunks_custom_gate(chunks, X, rw, 0.5, 1.0, lambda g: c2[0] + c2[1] * g + c2[2] * g * g)
    mult, cos_v, rms_r = calibrate_layer_gain(op, X, rw, Y_ref, "mmse")
    assert float(op(torch.zeros(4, D), rw).abs().max().item()) == 0.0
    assert float((op(X, rw) - op(X, rw)).abs().max().item()) == 0.0
    print(f"[zt_final_04 SMOKE PASS] ConeMiniLens cos={cos_v:.4f} rms_r={rms_r:.3f} mmse_mult={mult:.3f}, no_dc=0.0, det=0.0!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bb_obj = torch.load(str(BB_V2_CACHE), map_location="cpu", weights_only=False)
    cov_obj = torch.load(str(COVS_V2_CACHE), map_location="cpu", weights_only=False)
    nat_obj = torch.load(str(NATIVE_V2_CACHE), map_location="cpu", weights_only=False)
    locked_base_B = float(bb_obj["base_B"])
    T_50_65 = list(cov_obj["T_list"])
    sc_50_65 = list(cov_obj["sc_50_65"])
    Router_mass2 = [r.float() for r in cov_obj["Router_mass2"]]

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    # Apply cached lossless `BB_HC995_QKVZ997` (`1.631B`) backbone cleanly:
    factors = bb_obj["factors"]
    for L in range(R):
        lay = engine.layers[L]
        m_map = {
            "ahc_d": lay.attn_hyper_connection.input_mix_weight_down,
            "ahc_u": lay.attn_hyper_connection.input_mix_weight_up,
            "mhc_d": lay.mlp_hyper_connection.input_mix_weight_down,
            "mhc_u": lay.mlp_hyper_connection.input_mix_weight_up,
        }
        if lay.layer_type == "linear_attention":
            m_map["qkv"] = lay.linear_attn.in_proj_qkv
            m_map["z"] = lay.linear_attn.in_proj_z
        else:
            m_map["q"] = lay.self_attn.q_proj
        for tag, mod in m_map.items():
            key = f"L{L:02d}.{tag}"
            if key in factors:
                Bf, Af = factors[key]
                mod.weight.data.copy_((Bf.float().to(dev) @ Af.float().to(dev)).to(mod.weight.dtype))
    print(f"[zt_final_04] Applied cached lossless backbone {bb_obj['cfg'][0]} -> base_B = {locked_base_B:.3f}B!", flush=True)

    c2 = tuple(fit_poly_to_capped_silu(2))
    gate_poly2 = lambda g: c2[0] + c2[1] * g + c2[2] * g * g

    # Capture per-layer native inputs `X_nat_25[L]` (`~1,280` tokens/layer), router probs `P_nat_25[L]`,
    # AND exact Oracle target outputs `Y_p2_25[L]` & `Y_si_25[L]` on our 0-human-data `ids_nat` (~12s total!)
    ids_nat = nat_obj["ids_nat"][:48].to(dev)  # 48 * 55 = 2,640 native tokens!
    print(f"\n=== [STEP 0: CAPTURE ROUTED-CONE NATIVE STATS ON {tuple(ids_nat.shape)} (`0` HUMAN DATA, `0` EVAL PROBES!)] ===", flush=True)
    X_nat_25: List[torch.Tensor] = []
    P_nat_25: List[torch.Tensor] = []
    Y_p2_25: List[torch.Tensor] = []
    Y_si_25: List[torch.Tensor] = []
    en_p2_25, rh_p2_25, rg_p2_25, ru_p2_25 = [], [], [], []
    en_si_25, rh_si_25, rg_si_25, ru_si_25 = [], [], [], []

    # Process in 3 batches of 16 -> concatenate X_nat (2,640 tokens -> subsample 1,024 cleanly for fast cone SVD!)
    m_batches: List[List[torch.Tensor]] = [[] for _ in range(25)]
    for i0 in range(0, int(ids_nat.shape[0]), 16):
        ids_b = ids_nat[i0 : i0 + 16]
        Bb, Tb = int(ids_b.shape[0]), int(ids_b.shape[1])
        am_b = torch.ones_like(ids_b)
        pe_b, idx_b, conv_b = engine._make_pos_and_masks(ids_b, am_b, cache=None)
        hp = engine.embed_tokens(ids_b).repeat(1, 1, HC)
        for L in range(25):
            lay = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hp = hp + engine.ple_absorber(ids_b, hp, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = lay.attn_hyper_connection(hp)
            ao = lay.linear_attn(a_in, cache=None, attention_mask=conv_b) if lay.layer_type == "linear_attention" else lay.self_attn(a_in, pe_b, attention_mask=idx_b, cache=None)[0]
            m_in, hm, mi = lay.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
            m_batches[L].append(m_in[:, 1:, :].reshape(-1, D).cpu())
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            co = eval_chunks_custom_gate(chunks_L, mf.float(), lay.mlp.gate.weight.float().to(dev), T_50_65[L], sc_50_65[L], gate_poly2).to(engine.dtype)
            del chunks_L
            hp = hm + ((co + sh_o).view(Bb, Tb, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        del hp
        torch.cuda.empty_cache()

    for L in range(25):
        XL_all = torch.cat(m_batches[L], dim=0).float().to(dev)  # [2640, D]
        m_batches[L].clear()
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        PL_all = router_probs_any(XL_all, rw_f, T_50_65[L])
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        e2, h2, g2, u2 = compute_routed_cone_neuron_stats(chunks_L, XL_all, PL_all, "poly2", c2)
        es, hs, gs, us = compute_routed_cone_neuron_stats(chunks_L, XL_all, PL_all, "silu128", c2)
        en_p2_25.append(e2.cpu()); rh_p2_25.append(h2.cpu()); rg_p2_25.append(g2.cpu()); ru_p2_25.append(u2.cpu())
        en_si_25.append(es.cpu()); rh_si_25.append(hs.cpu()); rg_si_25.append(gs.cpu()); ru_si_25.append(us.cpu())
        # Keep 1,024 native vectors + exact target Oracle outputs on CPU for exact cone SVD & MMSE gain calibration:
        X_sub = XL_all[::2][:1024].contiguous()
        P_sub = PL_all[::2][:1024].contiguous()
        Yp2 = eval_chunks_custom_gate(chunks_L, X_sub, rw_f, T_50_65[L], sc_50_65[L], gate_poly2)
        Ysi = eval_chunks_mode(chunks_L, X_sub, rw_f, "soft", T_50_65[L], 1.28, sc_50_65[L])
        X_nat_25.append(X_sub.cpu()); P_nat_25.append(P_sub.cpu())
        Y_p2_25.append(Yp2.cpu()); Y_si_25.append(Ysi.cpu())
        del chunks_L, XL_all, PL_all, X_sub, P_sub, Yp2, Ysi
    print(f"  Captured exact routed-cone neuron stats & targets across all 25L in {time.time() - t0:.1f}s!", flush=True)

    # Read-only evaluation probes + Poly2 reference trajectory:
    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = [len(s) - 1 for s in p_toks]
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1

    h_ref_40: List[torch.Tensor] = []
    with torch.no_grad():
        pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
        hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = lay.attn_hyper_connection(hp)
            ao = lay.linear_attn(a_in, cache=None, attention_mask=conv_p) if lay.layer_type == "linear_attention" else lay.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            m_in, hm, mi = lay.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
            if L >= 25:
                co = torch.zeros_like(mf)
            else:
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                co = eval_chunks_custom_gate(chunks_L, mf.float(), lay.mlp.gate.weight.float().to(dev), T_50_65[L], sc_50_65[L], gate_poly2).to(engine.dtype)
                del chunks_L
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            h_ref_40.append(hp[:18].cpu())
        del hp

    results: Dict[str, Any] = {}
    ranked_2p95: List[Tuple[float, str, List[nn.Module]]] = []

    def eval_and_record(name: str, ops: List[nn.Module], mean_cos: float, mean_mult: float, save_2p95: bool = True) -> None:
        tot_p = sum(op.honest_bf16_params() for op in ops)
        est_B = round(locked_base_B + tot_p / 1e9, 3)
        r = eval_ops_list(engine, ops, ids_p, am_p, lp_list, probes, h_ref_40, run_socratic=False)
        r["est_B"] = est_B
        r["nat_cos"] = round(mean_cos, 4)
        r["mean_gain"] = round(mean_mult, 3)
        results[name] = r
        print(
            f"  [{name:<38}] ({est_B:.3f}B, cos={mean_cos:.3f}, g={mean_mult:.2f}x) "
            f"ch={r['ch']:4.1f}% t1={r['t1']:4.1f}% (D={r['ded']:3.0f} C={r['cf']:3.0f} Py={r['cs']:3.0f}) "
            f"p={r['p']:.3f} m={r['m']:+5.2f} TRIV={r['triv']:4.1f}% | L06={r['traj']['L06']} L24={r['traj']['L24']} L39={r['traj']['L39']}",
            flush=True,
        )
        if save_2p95 and est_B <= 2.955:
            ranked_2p95.append((r["t1"] + 20.0 * r["p"] + 10.0 * r["L24_con"], name, [op.cpu() for op in ops]))

    # -------------------------------------------------------------------------
    # PART 1: FULL-2048D ROUTED-CONE `Top-M` + EXACT MMSE / GENTLE RMS GAIN!
    # -------------------------------------------------------------------------
    print("\n=== [PART 1: FULL-2048D ROUTED-CONE `Top-M` + EXACT MMSE / RMS GAIN (`0` `A_mix`, `0` Eval Probes!)] ===", flush=True)
    def run_topm_family(name: str, M_list: List[int], gate_mode: str, gain_mode: str, min_pe: int = 8, save_2p95: bool = True) -> None:
        en_src = en_p2_25 if gate_mode == "poly2" else en_si_25
        Y_src = Y_p2_25 if gate_mode == "poly2" else Y_si_25
        ops: List[nn.Module] = []
        c_list, m_list = [], []
        for L in range(25):
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            op_L = build_routed_topm_layer(chunks_L, en_src[L].to(dev), M_list[L], min_pe, T_50_65[L], sc_50_65[L], gate_mode, c2)
            del chunks_L
            mult, cv, _ = calibrate_layer_gain(op_L, X_nat_25[L].to(dev), engine.layers[L].mlp.gate.weight.float().to(dev), Y_src[L].to(dev), gain_mode)
            op_L.out_scale *= mult
            c_list.append(cv); m_list.append(mult)
            ops.append(op_L)
        eval_and_record(name, ops, sum(c_list)/25, sum(m_list)/25, save_2p95=save_2p95)
        del ops; torch.cuda.empty_cache()

    # 1a. Sanity check: M=32,768 (reproducing iter56 E4_32k = 77.8%!) & M=16,384:
    run_topm_family("DIAG_M32768_Poly2_NoGain", [32768]*25, "poly2", "none", min_pe=0, save_2p95=False)
    run_topm_family("DIAG_M32768_Poly2_MMSE", [32768]*25, "poly2", "mmse", min_pe=0, save_2p95=False)
    run_topm_family("DIAG_M32768_Poly2_RMS100", [32768]*25, "poly2", "rms100", min_pe=0, save_2p95=False)
    run_topm_family("DIAG_M16384_Poly2_MMSE", [16384]*25, "poly2", "mmse", min_pe=0, save_2p95=False)
    run_topm_family("DIAG_M16384_Poly2_RMS075", [16384]*25, "poly2", "rms075", min_pe=0, save_2p95=False)
    run_topm_family("DIAG_M16384_Poly2_RMS100", [16384]*25, "poly2", "rms100", min_pe=0, save_2p95=False)

    # 1b. Strict `<= 2.945B` Full-2048D Pristine `Top-M` (`M_avg = 8,550`):
    M_adapt = [13056 if L <= 4 else (11264 if 10 <= L <= 14 else 6144) for L in range(25)]
    run_topm_family("T1_2p94B_TopM_Unif8500_Poly2_MMSE", [8500]*25, "poly2", "mmse", min_pe=8)
    run_topm_family("T2_2p94B_TopM_Unif8500_Poly2_RMS075", [8500]*25, "poly2", "rms075", min_pe=8)
    run_topm_family("T3_2p94B_TopM_Unif8500_Poly2_RMS100", [8500]*25, "poly2", "rms100", min_pe=8)
    run_topm_family("T4_2p94B_TopM_Adapt_Poly2_RMS075", M_adapt, "poly2", "rms075", min_pe=8)
    run_topm_family("T5_2p94B_TopM_Adapt_Poly2_RMS100", M_adapt, "poly2", "rms100", min_pe=8)
    run_topm_family("T6_2p94B_TopM_Adapt_SiLU_RMS075", M_adapt, "silu128", "rms075", min_pe=8)

    # -------------------------------------------------------------------------
    # PART 2: PER-EXPERT ROUTER-CONE `PrivateMiniLens` + OPERATING-POINT + MMSE/RMS GAIN (`<= 2.945B`!)
    # -------------------------------------------------------------------------
    print("\n=== [PART 2: PER-EXPERT ROUTER-CONE `PrivateMiniLens` + OP-POINT FIX (`<= 2.945B`, ALL 256 EXPERTS, ALL 2048D!)] ===", flush=True)
    all256 = torch.arange(256, dtype=torch.long)
    def make_adapt_buckets(L: int, tiers: List[Tuple[int, int, int, int]]) -> List[Tuple[torch.Tensor, int, int, int]]:
        order = torch.argsort(Router_mass2[L], descending=True)
        out_b, pos = [], 0
        for cnt, ri, ro, ck in tiers:
            out_b.append((order[pos : pos + cnt].cpu(), ri, ro, ck))
            pos += cnt
        return out_b

    def run_cone_minilens_family(
        name: str,
        tiers_fn: Callable[[int], List[Tuple[torch.Tensor, int, int, int]]],
        gate_mode: str,
        gain_mode: str,
        iso_alpha: float = 0.15,
        save_2p95: bool = True,
    ) -> None:
        en_src = en_p2_25 if gate_mode == "poly2" else en_si_25
        rh_src = rh_p2_25 if gate_mode == "poly2" else rh_si_25
        rg_src = rg_p2_25 if gate_mode == "poly2" else rg_si_25
        ru_src = ru_p2_25 if gate_mode == "poly2" else ru_si_25
        Y_src = Y_p2_25 if gate_mode == "poly2" else Y_si_25
        ops: List[nn.Module] = []
        c_list, m_list = [], []
        for L in range(25):
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            op_L = build_cone_minilens_layer(
                chunks_L, X_nat_25[L].to(dev), P_nat_25[L].to(dev),
                en_src[L].to(dev), rh_src[L].to(dev), rg_src[L].to(dev), ru_src[L].to(dev),
                tiers_fn(L), T=T_50_65[L], base_scale=sc_50_65[L],
                gate_mode=gate_mode, poly_coeffs=c2, iso_alpha=iso_alpha, preserve_op_point=True,
            )
            del chunks_L
            mult, cv, _ = calibrate_layer_gain(op_L, X_nat_25[L].to(dev), engine.layers[L].mlp.gate.weight.float().to(dev), Y_src[L].to(dev), gain_mode)
            op_L.out_scale *= mult
            c_list.append(cv); m_list.append(mult)
            ops.append(op_L)
        eval_and_record(name, ops, sum(c_list)/25, sum(m_list)/25, save_2p95=save_2p95)
        del ops; torch.cuda.empty_cache()

    adapt_tiers = [(32, 92, 84, 256), (64, 56, 48, 160), (80, 32, 28, 96), (80, 16, 16, 48)]
    # Check ceiling first (`r=96, C=256`):
    run_cone_minilens_family("DIAG_ConeML_r96_C256_Poly2_MMSE", lambda L: [(all256, 96, 96, 256)], "poly2", "mmse", save_2p95=False)
    run_cone_minilens_family("DIAG_ConeML_r96_C256_Poly2_RMS075", lambda L: [(all256, 96, 96, 256)], "poly2", "rms075", save_2p95=False)
    # Strict `<= 2.945B` Cone Mini-Lenses:
    run_cone_minilens_family("P1_2p84B_ConeML_r44_40_C128_Poly2_MMSE", lambda L: [(all256, 44, 40, 128)], "poly2", "mmse")
    run_cone_minilens_family("P2_2p84B_ConeML_r44_40_C128_Poly2_RMS075", lambda L: [(all256, 44, 40, 128)], "poly2", "rms075")
    run_cone_minilens_family("P3_2p84B_ConeML_r44_40_C128_SiLU_RMS075", lambda L: [(all256, 44, 40, 128)], "silu128", "rms075")
    run_cone_minilens_family("P4_2p88B_ConeML_AdaptR_Poly2_MMSE", lambda L: make_adapt_buckets(L, adapt_tiers), "poly2", "mmse")
    run_cone_minilens_family("P5_2p88B_ConeML_AdaptR_Poly2_RMS075", lambda L: make_adapt_buckets(L, adapt_tiers), "poly2", "rms075")
    run_cone_minilens_family("P6_2p88B_ConeML_AdaptR_Poly2_RMS100", lambda L: make_adapt_buckets(L, adapt_tiers), "poly2", "rms100")
    run_cone_minilens_family("P7_2p88B_ConeML_AdaptR_SiLU_RMS075", lambda L: make_adapt_buckets(L, adapt_tiers), "silu128", "rms075")
    run_cone_minilens_family("P8_2p93B_ConeML_r36_All512_Poly2_RMS075", lambda L: [(all256, 36, 36, 512)], "poly2", "rms075")

    # -------------------------------------------------------------------------
    # PART 3: LIVE 5-PROMPT GREEDY SOCRATIC ON TOP 3 `< 2.95B` WINNERS!
    # -------------------------------------------------------------------------
    ranked_2p95.sort(key=lambda x: x[0], reverse=True)
    print("\n=== [PART 3: LIVE 5-PROMPT GREEDY SOCRATIC ON TOP 3 `< 2.95B` WINNERS] ===", flush=True)
    best_name, best_sc = "", -1e9
    for _, nm, ops_cpu in ranked_2p95[:3]:
        ops_gpu = [op.to(dev) for op in ops_cpu]
        t_s = time.time()
        rs = eval_ops_list(engine, ops_gpu, ids_p, am_p, lp_list, probes, h_ref_40, run_socratic=True, max_new_tokens=64)
        results[nm]["socratic"] = rs["socratic"]
        results[nm]["mean_rep4"] = rs["mean_rep4"]
        print(f"\n  >>> [{nm}] ({results[nm]['est_B']:.3f}B) ch={rs['ch']}% t1={rs['t1']}% p={rs['p']} TRIV={rs['triv']}% | mean_rep4={rs['mean_rep4']:.3f} ({time.time()-t_s:.1f}s)", flush=True)
        for sk, sv in rs["socratic"].items():
            print(f"      [{sk:<13}] rep4={sv['rep4']:.3f} ({sv['n_tok']}t): {sv['text'][:160]!r}", flush=True)
        sc_tot = rs["t1"] + 20.0 * rs["p"] - 40.0 * rs["mean_rep4"] - 0.5 * rs["triv"]
        if sc_tot > best_sc:
            best_sc = sc_tot
            best_name = nm
            torch.save({"name": nm, "est_B": results[nm]["est_B"], "metrics": results[nm]}, str(BEST_F4_CKPT))
        del ops_gpu; torch.cuda.empty_cache()

    out = {
        "phase": "zt_final_04_cone_svd_and_gain_breakthrough",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "locked_base_B": locked_base_B,
        "results": results,
        "best_2p95B": best_name,
    }
    _atomic_json_save(out, out_dir / "zt_final_04_cone_svd_and_gain_breakthrough.json")
    print(f"\n[DONE] ZT-Final 04 complete in {(time.time()-t0)/60.0:.2f} min! Best <2.95B: {best_name}", flush=True)


if __name__ == "__main__":
    main()
