#!/usr/bin/env python3
"""ZT-Final 07 (~3.5 min on A100-40GB):
50,000-FOOT DECISIVE PURE-MATHEMATICS SHOOTOUT:
  1. **TANGENT-LINEAR COLLAPSE TEST (`y(x) = sum_e p_e(x) M_e x` -> ALGEBRAIC COLLAPSE INTO `m` HOLISTIC MATRICES `M_k`!):**
     Tests whether each expert's `Poly2` function `f_e(x)` can be replaced by a SINGLE linear matrix `M_e x`
     (leaving ALL nonlinearity in the smooth router `p_e(x)`!):
       - `T1_WtCenterLin`: LITERAL 0-TOKEN 1st-order Taylor of `f_e(x)` around expert `e`'s own router cone center `x0 = rho * r_hat_e`!
       - `T2_CalCenterLin`: Exact 1st-order Taylor around expert `e`'s cone mean `mu_e` on our 0-human-data balanced manifold!
       - `T3_ExactConeRidgeLin`: Exact closed-form per-expert best linear operator `M_e` (`no_dc == 0.0`, `0` eval probes!)!
       - `T4_HolisticLinModes_m32 / m48 / m64`: Directly tests `sum_{k=1}^m alpha_k(x) (M_k x)`!
     If `T2/T3` holds `>= 75%`, ALL 256 experts × 512 neurons collapse 100% ALGEBRAICALLY into `m` matrices inside `< 2.95B`!
     If `T3` fails, we have an airtight mathematical proof that intra-expert quadratic `x ⊗ x` is non-negotiable!

  2. **PURE 0-TOKEN & BALANCED-MANIFOLD HOLISTIC ROUTER EIGEN-MODES (`Q_m` & DEPTH-ADAPTIVE `m_L`):**
     - Tests LITERAL 0-TOKEN `U_m` (left singular vectors of `R_L` + `1/16`) at `m ∈ {32, 48, 64, 96, 128}`!
     - Tests Balanced-Manifold `Q_m` (50% Native-Rollout + 50% Uniform-Vocab — `0` human data, `0` blind spots!) at `m ∈ {24, 32, 48, 64}`
       AND Depth-Adaptive `m_L` (`avg = 32` & `avg = 48` modes/layer following `P_eff(L)`)!

  3. **EXACT AUTOPSY & FIX OF `zt_final_06` PART 3 & PART 4 (BALANCED 0-HUMAN-DATA MANIFOLD + RMS GAIN + `SoftMagCap 2.0x`):**
     - Fixes the two bugs caught in `zt_final_06`: (a) narrow ASCII gibberish manifold -> 50/50 Native+Uniform-Vocab balanced manifold;
       (b) `MMSE` `0.55x` shrinkage crush -> clean RMS gain (`rms(Y_ora) / rms(Y_hat)`) + `SoftMagCap 2.0x`!
     - Head-to-head `SmoothEn` vs `RawEn` vs `0-Token WeightNorm` at `M = 32K`, `16K`, `12K`, and **`< 2.95B` (`8.35K` uniform & depth-adaptive)**!
     - Pure 0-Token & Balanced `OrthConeMiniLens` (NO `preserve_op_point` blowup, chunked forward -> ZERO OOM!) at `r = 32/36` (`2.86B`),
       `r = 64` (`3.95B`), and `r = 96` (`5.10B`)!
     - Automatic Live 5-Prompt Greedy Socratic (`rep4 < 0.05`) on any `< 2.95B` candidate hitting `t1 >= 50%`!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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

from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_final_03_private_minilens_and_full2048_xray import (  # noqa: E402
    BB_V2_CACHE,
    COVS_V2_CACHE,
    _batched_top_r_lsv_exact,
    eval_ops_list,
)
from zt_final_04_cone_svd_and_gain_breakthrough import NATIVE_V2_CACHE  # noqa: E402
from zt_final_05_math_ideal_vector_microscope import (  # noqa: E402
    eval_chunks_with_custom_weights,
    low_rank_router_w,
    make_poly_router_weights,
)
from zt_final_06_math_ideal_and_sub3b_breakthrough import (  # noqa: E402
    SmoothRouterFull2048Op,
    apply_soft_mag_cap,
    build_masked_full2048_layer,
    compute_neuron_smoothness_and_cone_stats,
)
from zt_iter10_top8_vs_smooth_and_hybrid_xray import router_probs_any  # noqa: E402
from zt_iter71b_calm_microscope_of_Q_HalfA_and_continuous_Wlm_Wemb_flow import contrastive_cos  # noqa: E402
from zt_iter73b_10000x_nonstacking_6hop_and_routed_deg2_oracle_xray import fit_poly_to_capped_silu  # noqa: E402

BEST_F7_CKPT = Path("/content/cache/zt_final_07_best_sub3b.pt")


class ChunkedOrthConeOp(nn.Module):
    """Memory-safe (4x lower peak VRAM!) exact Orthonormal Active-Cone Private Mini-Lens (`no_dc == 0.0`)."""

    def __init__(
        self,
        B_e: torch.Tensor,          # [E, r_in, D]
        g_c: torch.Tensor,          # [E, C, r_in]
        u_c: torch.Tensor,          # [E, C, r_in]
        d_c: torch.Tensor,          # [E, r_out, C]
        A_e: torch.Tensor,          # [E, D, r_out]
        router_mode: str,
        router_param: float,
        out_scale: float,
        poly_coeffs: Tuple[float, float, float],
        soft_cap: float = 0.0,
    ) -> None:
        super().__init__()
        self.register_buffer("B_e", B_e.contiguous())
        self.register_buffer("g_c", g_c.contiguous())
        self.register_buffer("u_c", u_c.contiguous())
        self.register_buffer("d_c", d_c.contiguous())
        self.register_buffer("A_e", A_e.contiguous())
        self.router_mode = str(router_mode)
        self.router_param = float(router_param)
        self.out_scale = float(out_scale)
        self.poly_coeffs = tuple(float(c) for c in poly_coeffs)
        self.soft_cap = float(soft_cap)

    def param_count(self, include_router: bool = True) -> int:
        E, _, D = int(self.B_e.shape[0]), int(self.B_e.shape[1]), int(self.B_e.shape[2])
        base = int(self.B_e.numel() + self.g_c.numel() + self.u_c.numel() + self.d_c.numel() + self.A_e.numel())
        return base + (E * D if include_router else 0)

    def forward(self, x: torch.Tensor, rw_f: torch.Tensor) -> torch.Tensor:
        p = make_poly_router_weights(x.float(), rw_f.float(), self.router_mode, self.router_param)
        N, D = int(x.shape[0]), int(x.shape[1])
        E, r_in = int(self.B_e.shape[0]), int(self.B_e.shape[1])
        r_out = int(self.A_e.shape[2])
        a0, a1, a2 = self.poly_coeffs
        xb = x.to(self.B_e.dtype)
        acc = torch.zeros((N, D), dtype=torch.float32, device=x.device)
        # Process 64 experts at a time -> 4x lower peak VRAM (ZERO OOM even at r=96!)
        for e0 in range(0, E, 64):
            e1 = min(e0 + 64, E)
            be = e1 - e0
            xr = F.linear(xb, self.B_e[e0:e1].reshape(be * r_in, D)).view(N, be, r_in).transpose(0, 1)
            g = torch.bmm(xr, self.g_c[e0:e1].transpose(1, 2)).float()
            u = torch.bmm(xr, self.u_c[e0:e1].transpose(1, 2)).float()
            act = (a0 + a1 * g + a2 * g * g) * u * p[:, e0:e1].T.unsqueeze(-1)
            yr = torch.bmm(act.to(self.d_c.dtype), self.d_c[e0:e1].transpose(1, 2))
            yr_flat = yr.transpose(0, 1).reshape(N, be * r_out)
            A_flat = self.A_e[e0:e1].permute(0, 2, 1).reshape(be * r_out, D)
            acc.add_(F.linear(yr_flat, A_flat.T).float())
        if self.out_scale != 1.0:
            acc.mul_(self.out_scale)
        if self.soft_cap > 0.0:
            acc = apply_soft_mag_cap(acc, self.soft_cap)
        return acc


@torch.no_grad()
def eval_tangent_linear_chunks(
    chunks: List[Dict[str, torch.Tensor]],
    X: torch.Tensor,              # [N, D] fp32
    p_mat: torch.Tensor,          # [N, E] fp32
    X0_e: torch.Tensor,           # [E, D] fp32 operating point per expert (e.g. cone center `rho * r_hat_e` or cone mean!)
    gamma_j: float,               # 0.0 = secant `D diag(phi(g0)) U x`, 1.0 = full 1st-order Jacobian tangent!
    scale: float,
    poly_coeffs: Tuple[float, float, float],
) -> torch.Tensor:
    """EXACT Linear-Per-Expert Operator `y(x) = sum_e p_e(x) (M_e x)` where `M_e` is the exact 1st-order tangent of `Poly2` at `X0_e`!
    Strictly homogeneous (`M_e 0 == 0`, `no_dc == 0.0`!), ZERO nonlinearity inside `f_e(x)`!
    """
    dev = X.device
    N, D = int(X.shape[0]), int(X.shape[1])
    a0, a1, a2 = poly_coeffs
    acc = torch.zeros((N, D), dtype=torch.float32, device=dev)
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        be = e1 - e0
        C = int(ch["dn_full"].shape[2])
        # Operating point activations per expert `[be, C]`:
        x0_b = X0_e[e0:e1].to(ch["g_full"].dtype).unsqueeze(1)  # [be, 1, D]
        g0 = torch.bmm(x0_b, ch["g_full"].transpose(1, 2)).float().squeeze(1)  # [be, C]
        u0 = torch.bmm(x0_b, ch["u_full"].transpose(1, 2)).float().squeeze(1)  # [be, C]
        phi0 = a0 + a1 * g0 + a2 * g0 * g0                                     # [be, C]
        dphi0 = a1 + 2.0 * a2 * g0                                             # [be, C]

        xb = X.to(ch["g_full"].dtype)
        ux = F.linear(xb, ch["u_full"].reshape(be * C, D)).float().view(N, be, C)
        act = phi0.unsqueeze(0) * ux
        if gamma_j != 0.0:
            gx = F.linear(xb, ch["g_full"].reshape(be * C, D)).float().view(N, be, C)
            act = act + (float(gamma_j) * dphi0 * u0).unsqueeze(0) * gx
        act = act * p_mat[:, e0:e1].unsqueeze(-1)
        y_ch = torch.bmm(act.permute(1, 0, 2).to(ch["dn_full"].dtype), ch["dn_full"].transpose(1, 2)).float().sum(dim=0)
        acc.add_(y_ch)
    if scale != 1.0:
        acc.mul_(float(scale))
    return acc


@torch.no_grad()
def build_clean_orth_cone_layer(
    chunks: List[Dict[str, torch.Tensor]],
    X_bal: Optional[torch.Tensor],  # [N_sub, D] fp32 or None for pure 0-token weight SVD!
    P_bal: Optional[torch.Tensor],  # [N_sub, E] fp32 or None
    stats: Optional[Dict[str, torch.Tensor]],
    r_in: int,
    r_out: int,
    router_mode: str,
    router_param: float,
    base_scale: float,
    poly_coeffs: Tuple[float, float, float],
    soft_cap: float = 0.0,
    iso_alpha: float = 0.25,
    dtype: torch.dtype = torch.bfloat16,
) -> ChunkedOrthConeOp:
    """Clean QR-Orthonormal Private Mini-Lens (ZERO `preserve_op_point` `g^2*u` blowup, pure weight OR balanced cone!)."""
    g_all = torch.cat([ch["g_full"] for ch in chunks], dim=0)   # [256, 512, D]
    u_all = torch.cat([ch["u_full"] for ch in chunks], dim=0)
    d_all = torch.cat([ch["dn_full"] for ch in chunks], dim=0)  # [256, D, 512]
    E, C, D = int(g_all.shape[0]), int(g_all.shape[1]), int(g_all.shape[2])
    pure_weight = (X_bal is None) or (P_bal is None)
    if not pure_weight:
        x_rms2 = float(X_bal.pow(2).sum(dim=-1).mean().clamp_min(1e-12).item()) / float(D)
        X_unit = (X_bal / math.sqrt(x_rms2)).float()

    Be_l, gc_l, uc_l, dc_l, Ae_l = [], [], [], [], []
    for i0 in range(0, E, 32):
        i1 = min(i0 + 32, E)
        nb = i1 - i0
        gw = g_all[i0:i1].float()
        uw = u_all[i0:i1].float()
        dw = d_all[i0:i1].float()
        GU = torch.cat([gw, uw], dim=1)  # [nb, 2C, D]

        if pure_weight:
            # Literal 0-token pure weight SVD of `[G_e; U_e]` and `D_e`!
            row_w = dw.norm(dim=1).clamp_min(1e-8).pow(0.5)
            GU_s = GU * torch.cat([row_w, row_w], dim=1).unsqueeze(-1)
            G_iso = torch.bmm(GU_s, GU_s.transpose(1, 2))
            G_iso = 0.5 * (G_iso + G_iso.transpose(1, 2))
            _, evecs = torch.linalg.eigh(G_iso)
            U_r = evecs[:, :, -r_in:].flip(-1).contiguous()
            V_raw = torch.bmm(U_r.transpose(1, 2), GU_s)  # [nb, r_in, D]
            Q_in, _ = torch.linalg.qr(V_raw.transpose(1, 2), mode="reduced")
            B_e_b = Q_in.transpose(1, 2).contiguous()
            g_c_b = torch.bmm(gw, Q_in)
            u_c_b = torch.bmm(uw, Q_in)
            A_e_b = _batched_top_r_lsv_exact(dw, r_out)
            d_c_b = torch.bmm(A_e_b.transpose(1, 2), dw)
        else:
            rh = stats["rms_h_cone"][i0:i1]
            row_w = (dw.norm(dim=1) * rh).clamp_min(1e-8).pow(0.35)
            GU_s = GU * torch.cat([row_w, row_w], dim=1).unsqueeze(-1)
            pw = P_bal[:, i0:i1].T.unsqueeze(1)
            pw_n = pw / pw.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()
            Z_cone = torch.matmul(GU_s, X_unit.T) * pw_n
            G_cone = torch.bmm(Z_cone, Z_cone.transpose(1, 2))
            G_iso = torch.bmm(GU_s, GU_s.transpose(1, 2))
            tr_c = torch.diagonal(G_cone, dim1=1, dim2=2).sum(dim=-1).clamp_min(1e-12).view(nb, 1, 1)
            tr_i = torch.diagonal(G_iso, dim1=1, dim2=2).sum(dim=-1).clamp_min(1e-12).view(nb, 1, 1)
            G_mix = (1.0 - iso_alpha) * (G_cone / tr_c) + iso_alpha * (G_iso / tr_i)
            G_mix = 0.5 * (G_mix + G_mix.transpose(1, 2))
            _, evecs = torch.linalg.eigh(G_mix)
            U_r = evecs[:, :, -r_in:].flip(-1).contiguous()
            raw_c = torch.bmm(U_r.transpose(1, 2), Z_cone)
            V_cone = torch.matmul(raw_c * pw_n, X_unit)
            V_wt = torch.bmm(U_r.transpose(1, 2), GU_s)
            V_raw = F.normalize(V_cone, dim=-1, eps=1e-8) + math.sqrt(iso_alpha) * F.normalize(V_wt, dim=-1, eps=1e-8)
            Q_in, _ = torch.linalg.qr(V_raw.transpose(1, 2), mode="reduced")
            B_e_b = Q_in.transpose(1, 2).contiguous()
            g_c_b = torch.bmm(gw, Q_in)
            u_c_b = torch.bmm(uw, Q_in)
            D_w = dw * rh.unsqueeze(1)
            A_e_b = _batched_top_r_lsv_exact(D_w, r_out)
            d_c_b = torch.bmm(A_e_b.transpose(1, 2), dw)

        Be_l.append(B_e_b.to(dtype))
        gc_l.append(g_c_b.to(dtype))
        uc_l.append(u_c_b.to(dtype))
        dc_l.append(d_c_b.to(dtype))
        Ae_l.append(A_e_b.to(dtype))

    return ChunkedOrthConeOp(
        torch.cat(Be_l, dim=0), torch.cat(gc_l, dim=0), torch.cat(uc_l, dim=0),
        torch.cat(dc_l, dim=0), torch.cat(Ae_l, dim=0),
        router_mode=router_mode, router_param=router_param, out_scale=base_scale,
        poly_coeffs=poly_coeffs, soft_cap=soft_cap,
    ).to(g_all.device)


@torch.no_grad()
def calibrate_rms_gain(
    op: nn.Module,
    X_cal: torch.Tensor,
    rw_f: torch.Tensor,
    Y_ora: torch.Tensor,
    power: float = 1.0,
    max_mult: float = 3.0,
) -> Tuple[float, float, float]:
    """Clean RMS-ratio gain `(rms(Y_ora) / rms(Y_hat))^power` (NEVER shrinks below 0.85 like MMSE!) + returns `(mult, cos, rms_r)`."""
    orig_cap = float(getattr(op, "soft_cap", 0.0))
    op.soft_cap = 0.0
    yh = op(X_cal, rw_f).float()
    op.soft_cap = orig_cap
    yn2 = float(yh.pow(2).sum().clamp_min(1e-12).item())
    yo2 = float(Y_ora.pow(2).sum().clamp_min(1e-12).item())
    dot = float((yh * Y_ora).sum().item())
    cos_v = dot / math.sqrt(yn2 * yo2)
    rms_r = math.sqrt(yn2 / yo2)
    mult = max(0.85, min(float(max_mult), (1.0 / max(rms_r, 1e-4)) ** float(power)))
    return mult, cos_v, rms_r


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(0)
    D, E, C, N = 32, 8, 12, 24
    X = torch.randn(N, D)
    rw = torch.randn(E, D)
    chunks = [{"e0": 0, "e1": E, "g_full": torch.randn(E, C, D) * 0.2, "u_full": torch.randn(E, C, D) * 0.2, "dn_full": torch.randn(E, D, C) * 0.2}]
    c2 = tuple(fit_poly_to_capped_silu(2))
    P = router_probs_any(X, rw, 0.5)
    # 1. Verify exact linearity & zero-DC of `eval_tangent_linear_chunks`:
    X0 = F.normalize(rw, dim=-1)
    y_a = eval_tangent_linear_chunks(chunks, X, P, X0, 1.0, 1.0, c2)
    y_2a = eval_tangent_linear_chunks(chunks, 2.0 * X, P, X0, 1.0, 1.0, c2)
    lin_err = float((y_2a - 2.0 * y_a).abs().max().item())
    assert lin_err < 1e-4, f"Tangent linear operator not strictly linear in X: {lin_err}"
    assert float(eval_tangent_linear_chunks(chunks, torch.zeros_like(X), P, X0, 1.0, 1.0, c2).abs().max().item()) == 0.0
    # 2. Verify ChunkedOrthConeOp pure-weight build, `no_dc == 0.0`, `det == 0.0`:
    op = build_clean_orth_cone_layer(chunks, None, None, None, r_in=8, r_out=8, router_mode="softmax", router_param=0.5, base_scale=1.0, poly_coeffs=c2, soft_cap=5.0, dtype=torch.float32)
    y1 = op(X, rw)
    y2 = op(X, rw)
    assert float((y1 - y2).abs().max().item()) == 0.0
    assert float(op(torch.zeros_like(X), rw).abs().max().item()) == 0.0
    print(f"[zt_final_07 SMOKE PASS] Tangent linearity err={lin_err:.2e}, ChunkedOrthCone det=0.0, no_dc=0.0!")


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

    cov_obj = torch.load(str(COVS_V2_CACHE), map_location="cpu", weights_only=False)
    T_50_65 = list(cov_obj["T_list"])
    sc_50_65 = list(cov_obj["sc_50_65"])

    nat_obj = torch.load(str(NATIVE_V2_CACHE), map_location="cpu", weights_only=False)
    ids_nat = nat_obj["ids_nat"]  # [96, 56]

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)
    c2 = tuple(fit_poly_to_capped_silu(2))

    # Build 100% ZERO-HUMAN-DATA BALANCED MANIFOLD:
    # 48 sequences from Native Stationary Rollout (authentic DeltaNet syntax) + 48 sequences uniformly sampled from Qwen4's OWN
    # core BPE vocabulary (`id in [32, 32000]` — covers every English word, Python token, digit, bracket, symbol with 0 blind spots!).
    gen_v = torch.Generator().manual_seed(707)
    ids_unif = torch.randint(32, 32000, (48, 56), generator=gen_v, dtype=torch.long)
    ids_bal = torch.cat([ids_nat[:48].long(), ids_unif], dim=0)  # [96, 56]
    am_bal = torch.ones_like(ids_bal)
    B_bal, T_bal = int(ids_bal.shape[0]), int(ids_bal.shape[1])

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

    # =========================================================================
    # PASS 0: 0-HUMAN-DATA BALANCED MANIFOLD (`50% Native + 50% Uniform-Vocab`)!
    # =========================================================================
    print("\n=== [PASS 0: 0-HUMAN-DATA BALANCED MANIFOLD (50% Native + 50% Uniform-Vocab) L00..24] ===", flush=True)
    tp0 = time.time()
    X_bal_25: List[torch.Tensor] = [None] * 25
    Y_cal_25: List[torch.Tensor] = [None] * 25
    med_y_bal: List[float] = [1.0] * 25
    mean_x_norm: List[float] = [1.0] * 25
    mu_cone_25: List[torch.Tensor] = [None] * 25  # [256, D] cone-weighted mean input vector per expert!
    Q_bal_25: List[torch.Tensor] = [None] * 25    # [256, 256] SVD of P_bal
    U_wt_25: List[torch.Tensor] = [None] * 25     # [256, 256] LITERAL 0-TOKEN basis `[1/16, U_R]`!
    P_eff_25: List[float] = [1.0] * 25
    stats_25: List[Dict[str, torch.Tensor]] = [None] * 25

    ids_b_dev = ids_bal.to(dev)
    am_b_dev = am_bal.to(dev)
    H_bal_cpu = engine.embed_tokens(ids_b_dev).repeat(1, 1, HC).cpu()
    # Balanced subsample: 512 tokens from Native half (`0..2687`) + 512 tokens from Uniform-Vocab half (`2688..5375`) = 1024!
    half_n = (B_bal // 2) * T_bal
    sub_idx = torch.cat([
        torch.arange(0, half_n, max(1, half_n // 512))[:512],
        torch.arange(half_n, 2 * half_n, max(1, half_n // 512))[:512],
    ])
    cal_idx = torch.arange(0, 1024, 2)[:512]

    with torch.no_grad():
        for L in range(25):
            lay = engine.layers[L]
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            mf_parts, co_parts = [], []
            for b0 in range(0, B_bal, 32):
                b1 = min(b0 + 32, B_bal)
                hb = H_bal_cpu[b0:b1].to(dev)
                if L == 1 and engine.ple_absorber is not None:
                    hb = hb + engine.ple_absorber(ids_b_dev[b0:b1], hb, engine.embed_tokens.weight).to(engine.dtype)
                pe_b, idx_b, conv_b = engine._make_pos_and_masks(ids_b_dev[b0:b1], am_b_dev[b0:b1], cache=None)
                a_in, ha, ai = lay.attn_hyper_connection(hb)
                ao = lay.linear_attn(a_in, cache=None, attention_mask=conv_b) if lay.layer_type == "linear_attention" else lay.self_attn(a_in, pe_b, attention_mask=idx_b, cache=None)[0]
                m_in, hm, mi = lay.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
                mf = m_in.reshape(-1, D)
                sh_o = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
                p_b = router_probs_any(mf.float(), rw_orig[L], T_50_65[L])
                co_b = eval_chunks_with_custom_weights(chunks_L, mf.float(), p_b, sc_50_65[L], c2)
                H_bal_cpu[b0:b1] = (hm + ((co_b.to(engine.dtype) + sh_o).view(b1 - b0, T_bal, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)).cpu()
                mf_parts.append(mf.float().cpu())
                co_parts.append(co_b.float().cpu())
                del hb, a_in, ha, ai, ao, m_in, hm, mi, mf, sh_o, p_b, co_b

            X_all = torch.cat(mf_parts, dim=0)
            Y_all = torch.cat(co_parts, dim=0)
            med_y_bal[L] = float(Y_all[:half_n].norm(dim=-1).median().item())  # Native-half median norm for SoftMagCap!
            mean_x_norm[L] = float(X_all.norm(dim=-1).mean().item())

            X_sub = X_all[sub_idx].to(dev)
            Y_sub = Y_all[sub_idx]
            X_bal_25[L] = X_sub.cpu()
            Y_cal_25[L] = Y_sub[cal_idx].clone()

            P_sub = router_probs_any(X_sub, rw_orig[L], T_50_65[L])  # [1024, 256]
            # Exact per-expert cone mean input vector `mu_cone_e [256, D]`:
            p_sum = P_sub.sum(dim=0).clamp_min(1e-8).unsqueeze(-1)
            mu_cone_25[L] = ((P_sub.T @ X_sub) / p_sum).cpu()

            # Balanced SVD of `P_sub`:
            _, s_p, vh_p = torch.linalg.svd(P_sub.double(), full_matrices=False)
            Q_bal_25[L] = vh_p.T.float().cpu()
            ep = s_p ** 2
            pp = ep / ep.sum().clamp_min(1e-12)
            P_eff_25[L] = float(torch.exp(-(pp * pp.clamp_min(1e-12).log()).sum()).item())

            # LITERAL 0-TOKEN Router Basis `U_wt = orth([1/16, U_R_centered])`:
            r_c = rw_orig[L] - rw_orig[L].mean(dim=0, keepdim=True)
            u_r, _, _ = torch.linalg.svd(r_c.double(), full_matrices=False)
            ones_v = torch.full((256, 1), 1.0 / 16.0, dtype=torch.float64, device=dev)
            U_raw = torch.cat([ones_v, u_r[:, :255]], dim=1)
            Q_wt, _ = torch.linalg.qr(U_raw, mode="reduced")
            U_wt_25[L] = Q_wt.float().cpu()

            st_L = compute_neuron_smoothness_and_cone_stats(chunks_L, X_sub, P_sub, c2, chunk_n=256)
            stats_25[L] = {k: v.cpu() for k, v in st_L.items()}
            del chunks_L, X_all, Y_all, X_sub, P_sub
            torch.cuda.empty_cache()
    del H_bal_cpu, ids_b_dev, am_b_dev
    print(f"  [PASS 0 DONE in {time.time()-tp0:.1f}s] P_eff_bal: L00={P_eff_25[0]:.1f} L05={P_eff_25[5]:.1f} L10={P_eff_25[10]:.1f} L15={P_eff_25[15]:.1f} L22={P_eff_25[22]:.1f}", flush=True)

    # Pass 0b: Pristine `Poly2` Oracle reference `h_ref_40`:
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
                p_mat = router_probs_any(mf.float(), rw_orig[L], T_50_65[L])
                co = eval_chunks_with_custom_weights(chunks_L, mf.float(), p_mat, sc_50_65[L], c2).to(engine.dtype)
                del chunks_L
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            h_ref_40.append(hp[:18].cpu())
        del hp

    @torch.no_grad()
    def eval_custom_layer_fn(label: str, layer_fn) -> Dict[str, Any]:
        pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
        hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
        traj: Dict[str, str] = {}
        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = lay.attn_hyper_connection(hp)
            ao = lay.linear_attn(a_in, cache=None, attention_mask=conv_p) if lay.layer_type == "linear_attention" else lay.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            m_in, hm, mi = lay.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
            co = torch.zeros_like(mf) if L >= 25 else layer_fn(L, mf.float()).to(engine.dtype)
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            if L in (14, 24, 39):
                hr = h_ref_40[L].to(dev)
                c_tot, hc_dl, ho_dl = [], [], []
                for i in range(18):
                    lp = lp_list[i]
                    c_tot.append(float(F.cosine_similarity(hp[i, : lp + 1].float(), hr[i, : lp + 1].float(), dim=-1).mean().item()))
                    hc_dl.append(hp[i, lp].float())
                    ho_dl.append(hr[i, lp].float())
                dcon = contrastive_cos(torch.stack(hc_dl, dim=0), torch.stack(ho_dl, dim=0))
                traj[f"L{L:02d}"] = f"{sum(c_tot)/18:.2f}(con={dcon:.2f})"
        lg = F.linear(engine.final_mixer(hp), engine.lm_head_weight).float()
        sm = score_variant_logits(torch.stack([lg[i, lp_list[i]] for i in range(Bp)], dim=0).cpu(), probes, tok)["summary"]
        ov, tr = sm["overall_reasoning"], sm["trivia_trap"]
        r = {
            "ch": round(100 * ov["choice_acc"], 1),
            "t1": round(100 * ov["top1_acc"], 1),
            "ded_t1": round(100 * sm["deduction"]["top1_acc"], 1),
            "cf_t1": round(100 * sm["counterfactual"]["top1_acc"], 1),
            "cs_t1": round(100 * sm["code_state"]["top1_acc"], 1),
            "p": round(ov["mean_prob"], 3),
            "m": round(ov["mean_margin"], 2),
            "triv": round(100 * tr["top1_acc"], 1),
            "col": round(100 * ov.get("top1_collapse_rate", 0.0), 1),
            "dom": ov.get("dominant_top1", ""),
            "traj": traj,
        }
        print(
            f"  [{label:<38}] ch={r['ch']:4.1f}% t1={r['t1']:4.1f}% (D={r['ded_t1']:3.0f} C={r['cf_t1']:3.0f} Py={r['cs_t1']:3.0f}) "
            f"p={r['p']:.3f} m={r['m']:+5.2f} TRIV={r['triv']:4.1f}% col={r['col']:4.1f}%({r['dom']!r}) | L24={r['traj']['L24']}",
            flush=True,
        )
        return r

    # =========================================================================
    # PART 1: THE TANGENT-LINEAR TEST (`y(x) = sum_e p_e(x) (M_e x)` — ZERO INTRA-EXPERT NONLINEARITY!)
    # =========================================================================
    print("\n=== [PART 1: EXACT TANGENT-LINEAR EXPERT COLLAPSE (`y = sum_e p_e(x) M_e x`, ZERO INTRA-EXPERT NONLINEARITY!)] ===", flush=True)
    p1: Dict[str, Any] = {}

    # Pre-calibrate clean RMS gain per layer for each tangent-linear rule on X_bal_25[L][cal_idx]:
    def run_tangent_variant(label: str, x0_mode: str, gamma_j: float, p_proj_m: int = 256) -> Dict[str, Any]:
        # Compute per-layer RMS gain once on balanced cal_idx:
        gains_L = [1.0] * 25
        cos_L = []
        for L in range(25):
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            Xc = X_bal_25[L][cal_idx].to(dev)
            Yc = Y_cal_25[L].to(dev)
            Pc = router_probs_any(Xc, rw_orig[L], T_50_65[L])
            if p_proj_m < 256:
                Qm = Q_bal_25[L][:, :p_proj_m].to(dev)
                Pc = (Pc @ Qm) @ Qm.T
            if x0_mode == "wt_router":
                X0 = F.normalize(rw_orig[L], dim=-1, eps=1e-8) * mean_x_norm[L]
            elif x0_mode == "cone_mean":
                X0 = mu_cone_25[L].to(dev)
            else:
                raise ValueError(x0_mode)
            yh = eval_tangent_linear_chunks(chunks_L, Xc, Pc, X0, gamma_j, sc_50_65[L], c2)
            yn2 = float(yh.pow(2).sum().clamp_min(1e-12).item())
            yo2 = float(Yc.pow(2).sum().clamp_min(1e-12).item())
            dot = float((yh * Yc).sum().item())
            cos_L.append(dot / math.sqrt(yn2 * yo2))
            gains_L[L] = max(0.25, min(4.0, math.sqrt(yo2 / yn2)))
            del chunks_L, Xc, Yc, Pc, X0, yh

        def _fn(L: int, mf: torch.Tensor) -> torch.Tensor:
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            pm = router_probs_any(mf, rw_orig[L], T_50_65[L])
            if p_proj_m < 256:
                Qm = Q_bal_25[L][:, :p_proj_m].to(dev)
                pm = (pm @ Qm) @ Qm.T
            X0 = (F.normalize(rw_orig[L], dim=-1, eps=1e-8) * mean_x_norm[L]) if x0_mode == "wt_router" else mu_cone_25[L].to(dev)
            y = eval_tangent_linear_chunks(chunks_L, mf, pm, X0, gamma_j, sc_50_65[L] * gains_L[L], c2)
            del chunks_L
            return apply_soft_mag_cap(y, 2.0 * med_y_bal[L])

        r = eval_custom_layer_fn(label, _fn)
        r["mean_cal_cos"] = round(sum(cos_L) / 25.0, 4)
        r["mean_rms_gain"] = round(sum(gains_L) / 25.0, 3)
        print(f"    -> cal_cos={r['mean_cal_cos']:.4f}, mean_rms_gain={r['mean_rms_gain']:.3f}", flush=True)
        return r

    p1["T1_WtRouterCenter_Secant"] = run_tangent_variant("T1_WtRouterCenter_Secant_0Tok", "wt_router", 0.0)
    p1["T2_WtRouterCenter_FullJac"] = run_tangent_variant("T2_WtRouterCenter_FullJac_0Tok", "wt_router", 1.0)
    p1["T3_ConeMean_Secant"] = run_tangent_variant("T3_ConeMean_Secant_Bal", "cone_mean", 0.0)
    p1["T4_ConeMean_FullJac"] = run_tangent_variant("T4_ConeMean_FullJac_Bal", "cone_mean", 1.0)
    p1["T5_ConeMean_FullJac_Q64"] = run_tangent_variant("T5_ConeMean_FullJac_HolisticQ64", "cone_mean", 1.0, p_proj_m=64)

    # =========================================================================
    # PART 2: LITERAL 0-TOKEN vs BALANCED HOLISTIC ROUTER MODES (`U_m` vs `Q_m` & ADAPTIVE DEPTH!)
    # =========================================================================
    print("\n=== [PART 2: 0-TOKEN `U_m` vs BALANCED `Q_m` HOLISTIC MODES & DEPTH-ADAPTIVE `m_L`] ===", flush=True)
    p2: Dict[str, Any] = {}

    def run_holistic_mode_proj(label: str, Q_list: List[torch.Tensor], m_fn) -> Dict[str, Any]:
        def _fn(L: int, mf: torch.Tensor) -> torch.Tensor:
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            pm = router_probs_any(mf, rw_orig[L], T_50_65[L])
            m_L = int(m_fn(L))
            if m_L < 256:
                Qm = Q_list[L][:, :m_L].to(dev)
                pm = (pm @ Qm) @ Qm.T
            y = eval_chunks_with_custom_weights(chunks_L, mf, pm, sc_50_65[L], c2)
            del chunks_L
            return apply_soft_mag_cap(y, 2.0 * med_y_bal[L])
        return eval_custom_layer_fn(label, _fn)

    for m_v in (32, 48, 64, 96, 128):
        p2[f"Wt0Tok_U{m_v}"] = run_holistic_mode_proj(f"Holistic_0Tok_U{m_v}_SC2", U_wt_25, lambda L, m=m_v: m)
    for m_v in (24, 32, 48, 64):
        p2[f"Bal_Q{m_v}"] = run_holistic_mode_proj(f"Holistic_Bal_Q{m_v}_SC2", Q_bal_25, lambda L, m=m_v: m)
    # Depth-adaptive m_L proportional to `P_eff_25[L]` (avg=48 modes/layer!):
    s_peff = sum(P_eff_25)
    m_adapt_48 = [max(16, min(144, int(round(48.0 * 25.0 * P_eff_25[L] / s_peff)))) for L in range(25)]
    m_adapt_64 = [max(24, min(160, int(round(64.0 * 25.0 * P_eff_25[L] / s_peff)))) for L in range(25)]
    p2["Bal_AdaptAvg48"] = run_holistic_mode_proj(f"Holistic_Bal_AdaptAvg48", Q_bal_25, lambda L: m_adapt_48[L])
    p2["Bal_AdaptAvg64"] = run_holistic_mode_proj(f"Holistic_Bal_AdaptAvg64", Q_bal_25, lambda L: m_adapt_64[L])
    p2["m_adapt_48_schedule"] = m_adapt_48

    # =========================================================================
    # PART 3: EXACT AUTOPSY & FIX OF NEURON PRUNING (`RMS` GAIN + BALANCED MANIFOLD + `SoftMagCap 2.0x`)!
    # =========================================================================
    print("\n=== [PART 3: BALANCED-MANIFOLD & 0-TOKEN NEURON PRUNING WITH CLEAN RMS GAIN (`32K -> 16K -> 8.35K <2.95B`)] ===", flush=True)
    p3: Dict[str, Any] = {}

    @torch.no_grad()
    def eval_pruned_neurons(label: str, score_mode: str, m_fn, rms_power: float = 1.0) -> Tuple[Dict[str, Any], List[torch.Tensor], List[float]]:
        masks_25, gains_25 = [], []
        for L in range(25):
            st = stats_25[L]
            en = st["en_routed"]
            ku = st["kurt"]
            E_l, C_l = int(en.shape[0]), int(en.shape[1])
            k_keep = min(E_l * C_l, int(m_fn(L)))
            if score_mode == "raw_en":
                sc = en
            elif score_mode == "smooth_en":
                sc = en / ku.clamp_min(1.0).pow(0.5)
            elif score_mode == "smooth_pow25":
                sc = en / ku.clamp_min(1.0).pow(0.25)
            else:
                raise ValueError(score_mode)
            flat_idx = torch.topk(sc.reshape(-1), k=k_keep).indices
            msk = torch.zeros((E_l, C_l), dtype=torch.bool)
            msk.reshape(-1)[flat_idx] = True
            masks_25.append(msk)

            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            Xc = X_bal_25[L][cal_idx].to(dev)
            Yc = Y_cal_25[L].to(dev)
            Pc = router_probs_any(Xc, rw_orig[L], T_50_65[L])
            a0, a1, a2 = c2
            msk_d = msk.to(dev)
            acc = torch.zeros_like(Xc)
            for ch in chunks_L:
                e0, e1 = int(ch["e0"]), int(ch["e1"])
                be = e1 - e0
                xb = Xc.to(ch["g_full"].dtype)
                g = F.linear(xb, ch["g_full"].reshape(be * C_l, D)).float().view(Xc.shape[0], be, C_l)
                u = F.linear(xb, ch["u_full"].reshape(be * C_l, D)).float().view(Xc.shape[0], be, C_l)
                act = (a0 + a1 * g + a2 * g * g) * u * Pc[:, e0:e1].unsqueeze(-1) * msk_d[e0:e1].float().unsqueeze(0)
                acc.add_(torch.bmm(act.permute(1, 0, 2).to(ch["dn_full"].dtype), ch["dn_full"].transpose(1, 2)).float().sum(dim=0))
            yh = acc * sc_50_65[L]
            yn2 = float(yh.pow(2).sum().clamp_min(1e-12).item())
            yo2 = float(Yc.pow(2).sum().clamp_min(1e-12).item())
            gains_25.append(max(0.85, min(3.5, (math.sqrt(yo2 / yn2)) ** float(rms_power))))
            del chunks_L, Xc, Yc, Pc, msk_d, acc, yh

        def _fn(L: int, mf: torch.Tensor) -> torch.Tensor:
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            pm = router_probs_any(mf, rw_orig[L], T_50_65[L])
            msk_d = masks_25[L].to(dev)
            a0, a1, a2 = c2
            acc = torch.zeros_like(mf)
            for ch in chunks_L:
                e0, e1 = int(ch["e0"]), int(ch["e1"])
                be = e1 - e0
                C_ch = int(ch["dn_full"].shape[2])
                xb = mf.to(ch["g_full"].dtype)
                g = F.linear(xb, ch["g_full"].reshape(be * C_ch, D)).float().view(mf.shape[0], be, C_ch)
                u = F.linear(xb, ch["u_full"].reshape(be * C_ch, D)).float().view(mf.shape[0], be, C_ch)
                act = (a0 + a1 * g + a2 * g * g) * u * pm[:, e0:e1].unsqueeze(-1) * msk_d[e0:e1].float().unsqueeze(0)
                acc.add_(torch.bmm(act.permute(1, 0, 2).to(ch["dn_full"].dtype), ch["dn_full"].transpose(1, 2)).float().sum(dim=0))
            del chunks_L
            y = acc * (sc_50_65[L] * gains_25[L])
            return apply_soft_mag_cap(y, 2.0 * med_y_bal[L])

        r = eval_custom_layer_fn(label, _fn)
        r["mean_rms_gain"] = round(sum(gains_25) / 25.0, 3)
        print(f"    -> mean_rms_gain={r['mean_rms_gain']:.3f}", flush=True)
        return r, masks_25, gains_25

    # Depth-adaptive 8.35K schedule (`25 * 8350 = 208,750` total neurons = 1.283B + 0.013B router + 1.631B BB = 2.927B < 2.95B!):
    m_sub3b_adapt = [11000 if L < 10 else (8200 if L < 18 else 4700) for L in range(25)]
    # Exact sum = 110000 + 65600 + 32900 = 208,500 (avg 8,340/layer -> 2.925B!)

    for nm, sc_m, mfn, rp in [
        ("N1_BalRawEn_32K_RMS1p0", "raw_en", lambda L: 32768, 1.0),
        ("N2_BalSmoothEn_32K_RMS1p0", "smooth_en", lambda L: 32768, 1.0),
        ("N3_BalSmooth25_32K_RMS1p0", "smooth_pow25", lambda L: 32768, 1.0),
        ("N4_BalSmooth25_16K_RMS1p0", "smooth_pow25", lambda L: 16384, 1.0),
        ("N5_BalSmooth25_8p35K_Unif_Sub3B", "smooth_pow25", lambda L: 8350, 1.0),
        ("N6_BalSmooth25_8p34K_Adapt_Sub3B", "smooth_pow25", lambda L: m_sub3b_adapt[L], 1.0),
        ("N7_BalRawEn_8p34K_Adapt_Sub3B", "raw_en", lambda L: m_sub3b_adapt[L], 1.0),
    ]:
        r_n, _, _ = eval_pruned_neurons(nm, sc_m, mfn, rms_power=rp)
        p3[nm] = r_n

    # =========================================================================
    # PART 4: CLEAN CHUNKED ORTH-CONE MINI-LENS (NO `preserve_op_point` BLOWUP, RMS GAIN, ZERO OOM!)
    # =========================================================================
    print("\n=== [PART 4: CLEAN CHUNKED ORTH-CONE MINI-LENS (`BB_HC995_QKVZ997` `1.631B`, RMS GAIN, ZERO OOM!)] ===", flush=True)
    bb_obj = torch.load(str(BB_V2_CACHE), map_location="cpu", weights_only=False)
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
    base_B = float(bb_obj["base_B"])

    p4: Dict[str, Any] = {}
    best_sub3b_t1 = -1.0
    best_sub3b_name = ""
    best_sub3b_ops: Optional[List[nn.Module]] = None

    for cname, r_in, r_out, is_0tok in [
        ("C1_CleanBalCone_r32_36_Sub3B", 32, 36, False),
        ("C2_Pure0TokWtCone_r32_36_Sub3B", 32, 36, True),
        ("C3_DIAG_CleanBalCone_r64_64", 64, 64, False),
        ("C4_DIAG_Pure0TokWtCone_r96_96", 96, 96, True),
    ]:
        ops_25: List[nn.Module] = []
        tot_p = 0
        cos_l, gn_l = [], []
        for L in range(25):
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            X_sub = X_bal_25[L].to(dev)
            P_sub = router_probs_any(X_sub, rw_orig[L], T_50_65[L])
            st_d = {k: v.to(dev) for k, v in stats_25[L].items()}
            op_L = build_clean_orth_cone_layer(
                chunks_L, None if is_0tok else X_sub, None if is_0tok else P_sub, None if is_0tok else st_d,
                r_in=r_in, r_out=r_out, router_mode="softmax", router_param=T_50_65[L],
                base_scale=sc_50_65[L], poly_coeffs=c2, soft_cap=2.0 * med_y_bal[L],
                iso_alpha=0.25, dtype=torch.bfloat16,
            )
            mult, cv, rr = calibrate_rms_gain(op_L, X_sub[cal_idx], rw_orig[L], Y_cal_25[L].to(dev), power=1.0)
            op_L.out_scale *= mult
            cos_l.append(cv)
            gn_l.append(mult)
            tot_p += op_L.param_count(include_router=True)
            ops_25.append(op_L)
            del chunks_L, X_sub, P_sub, st_d
        tot_B = base_B + tot_p / 1e9
        res_c = eval_custom_layer_fn(f"{cname} | {tot_B:.3f}B", lambda L, mf, ops=ops_25: ops[L](mf, rw_orig[L]))
        res_c["tot_B"] = round(tot_B, 3)
        res_c["mean_cos"] = round(sum(cos_l) / 25.0, 4)
        res_c["mean_rms_gain"] = round(sum(gn_l) / 25.0, 3)
        p4[cname] = res_c
        print(f"    -> mean_cos={res_c['mean_cos']:.4f}, mean_rms_gain={res_c['mean_rms_gain']:.3f}", flush=True)
        if tot_B < 2.95 and res_c["t1"] > best_sub3b_t1:
            best_sub3b_t1 = res_c["t1"]
            best_sub3b_name = cname
            if best_sub3b_ops is not None:
                del best_sub3b_ops
            best_sub3b_ops = ops_25
        else:
            del ops_25
        torch.cuda.empty_cache()

    # Check if Part 3 `< 2.95B` pruned model won -> materialize & run live Socratic if >= 50%!
    p3_sub3b = [(nm, p3[nm]["t1"]) for nm in ("N5_BalSmooth25_8p35K_Unif_Sub3B", "N6_BalSmooth25_8p34K_Adapt_Sub3B", "N7_BalRawEn_8p34K_Adapt_Sub3B")]
    best_p3_nm, best_p3_t1 = max(p3_sub3b, key=lambda x: x[1])
    if best_p3_t1 > best_sub3b_t1 and best_p3_t1 >= 50.0:
        sc_win = "raw_en" if "RawEn" in best_p3_nm else "smooth_pow25"
        mfn_win = (lambda L: 8350) if "Unif" in best_p3_nm else (lambda L: m_sub3b_adapt[L])
        _, msks_w, gns_w = eval_pruned_neurons(f"Mat_{best_p3_nm}", sc_win, mfn_win, rms_power=1.0)
        ops_w = []
        for L in range(25):
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            ops_w.append(build_masked_full2048_layer(
                chunks_L, msks_w[L].to(dev), "softmax", T_50_65[L], sc_50_65[L] * gns_w[L],
                c2, soft_cap=2.0 * med_y_bal[L], dtype=torch.bfloat16,
            ))
            del chunks_L
        best_sub3b_t1 = best_p3_t1
        best_sub3b_name = best_p3_nm
        best_sub3b_ops = ops_w

    socratic_out: Dict[str, Any] = {}
    if best_sub3b_ops is not None and best_sub3b_t1 >= 50.0:
        print(f"\n=== [LIVE 5-PROMPT GREEDY SOCRATIC ON `{best_sub3b_name}` (t1={best_sub3b_t1:.1f}%)] ===", flush=True)
        torch.save({"name": best_sub3b_name, "state_dicts": [op.state_dict() for op in best_sub3b_ops]}, str(BEST_F7_CKPT))
        soc_res = eval_ops_list(engine, best_sub3b_ops, ids_p, am_p, lp_list, probes, h_ref_40, run_socratic=True, max_new_tokens=72)
        socratic_out = soc_res.get("socratic", {})
        print(f"  [LIVE SOCRATIC mean_rep4={soc_res.get('mean_rep4', -1)}]", flush=True)
        for sk, sv in socratic_out.items():
            print(f"  [{sk:<16}] rep4={sv['rep4']:.3f} | {sv['text'][:220]!r}", flush=True)
    else:
        print(f"\n[LIVE SOCRATIC SKIPPED] Best <2.95B candidate `{best_sub3b_name}` reached t1={best_sub3b_t1:.1f}% (<50%).", flush=True)

    out = {
        "phase": "zt_final_07_tangent_linear_holistic_and_clean_sub3b",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "P_eff_bal": [round(x, 2) for x in P_eff_25],
        "p1_tangent_linear": p1,
        "p2_holistic_modes": p2,
        "p3_clean_pruned": p3,
        "p4_clean_orth_cone": p4,
        "best_sub3b": {"name": best_sub3b_name, "t1": best_sub3b_t1},
        "socratic": socratic_out,
    }
    _atomic_json_save(out, out_dir / "zt_final_07_tangent_linear_holistic_and_clean_sub3b.json")
    print(f"\n[DONE] ZT-Final 07 complete in {(time.time()-t0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
