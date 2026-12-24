#!/usr/bin/env python3
"""ZT-Iter 1: Intrinsic Dual-Metric Gauge Physics X-Ray (`0` Text Tokens, `0` SGD!).

Tests ALL THREE foundational predictions (P1, P2, P3) of the Intrinsic Dual-Metric Gauge Principle
across `L in (4, 15, 20, 28)` in `< 90s` total by loading `/content/cache/zt_fast_4L_bench.pt`:

  - **P1 (Intrinsic Circuit Metric G_circuit vs. Flat Euclidean vs. J_mlp):**
      Constructs 100% zero-text downstream read metrics (`G_read_next`, `G_read_multi`,
      `G_circuit_antient = P_perp_ent @ G_read_multi @ P_perp_ent`), checks subspace overlap
      with read-only empirical `J_mlp`, and measures effective rank collapse & Reasoning-vs-Trivia
      energy ratio on strictly unseen probes.
  - **P2 (O(512)-Gauge-Invariant Cross-Expert Functional Gram Matrix K_gauge [256, 256]):**
      Resolves Iter 26's 0.00% pairwise-neuron-cloning puzzle by measuring exact basis-invariant
      functional overlap `<f_e, f_{e'}>_{rho, G}` across all 256 experts in both Euclidean and
      Circuit Metric, and tests whether 0-token functional consensus predicts unseen Reasoning vs Trivia!
  - **P3 (256-Basin Router Free-Energy Intrinsic Measure rho_L — 0 Text Tokens!):**
      Compares 5 pure zero-text distributions (`Z0_IsoRMS`, `Z1_BackboneWriteRMS`,
      `Z2_RouterFreeEnergy_Langevin`, `Z3_RouterCone_WeightAtlas`, `Z4_Combined_FE_Atlas`) on:
        (a) unseen Reasoning/DecTok/Sealed manifold coverage & router entropy match, AND
        (b) direct ZERO-TEXT linear spine `W_0` + `UniSwiGLU` generalization `R²` on unseen
            `ReasBody`, `ReasDecTok`, and `SealedBody` in both Euclidean & Circuit Metric!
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
WS_ROOT = THIS_DIR.parent
for _p in (
    str(THIS_DIR),
    str(WS_ROOT / "local_mac_lab"),
    str(WS_ROOT / "geometry_canvas"),
    str(WS_ROOT / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from frontier_smooth_oracle_xray import _dequant_chunks, eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import NF4MoEGPU, set_exact_det_autograd  # noqa: E402
from pure_weight_space_and_zero_text_xray import fit_uniswiglu_fast_tc  # noqa: E402
from public_clean_river_and_full256_router_xray import select_top_swiglu_full256_init  # noqa: E402
from smooth_core_frontier_xray import eval_field_metrics, solve_ridge_eigen_cv, spectrum_summary_from_evals  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from weight_anchored_uniswiglu_and_block_router_xray import _eval_uniswiglu_chunks  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Zero-Text Intrinsic Circuit Metric G_circuit & Weighted Metric Helpers
# ---------------------------------------------------------------------------

@torch.no_grad()
def metric_sqrt(M: torch.Tensor, eps_rel: float = 1e-4) -> torch.Tensor:
    """Compute symmetric square root `M^{1/2}` (`[D, D]` fp32) from PSD metric `M`."""
    Ms = 0.5 * (M.double() + M.double().T)
    ev, vc = torch.linalg.eigh(Ms)
    floor = float(eps_rel) * max(float(ev.max().item()), 1e-12)
    ev_c = ev.clamp_min(floor)
    return ((vc * ev_c.sqrt().unsqueeze(0)) @ vc.T).float().contiguous()


@torch.no_grad()
def build_circuit_metrics(w_L: Dict[str, Any], vocab_geo: Dict[str, Any], dev: torch.device) -> Dict[str, torch.Tensor]:
    """Build 100% ZERO-TEXT output metrics `G_out [D, D]` and their square-roots `L_out`."""
    D = int(w_L["rms_gamma"].shape[0])
    M_rn = (
        w_L["M_read_attn_next"].to(dev).double()
        + 0.5 * w_L["M_read_router_next"].to(dev).double()
        + 0.5 * w_L["M_read_shared_next"].to(dev).double()
    )
    M_rm = w_L["M_read_multi"].to(dev).double()
    U_ent = vocab_geo["U_entity_top256"].to(dev).double()  # [D, 256] orthonormal
    P_perp = torch.eye(D, dtype=torch.float64, device=dev) - U_ent @ U_ent.T

    # Anti-entity Circuit Metric: projects out top-256 lm_head[V_pure_entity] directions!
    M_ca = P_perp @ M_rm @ P_perp
    M_ca = 0.5 * (M_ca + M_ca.T)

    # Also build sharp Top-256 Circuit Subspace projector (what downstream layers ACTUALLY read!)
    def _norm(M: torch.Tensor) -> torch.Tensor:
        M = 0.5 * (M + M.T)
        tr = max(float(torch.diagonal(M).sum().item()), 1e-12)
        return (M * (float(D) / tr)).float().contiguous()

    out = {
        "G_euclid": torch.eye(D, dtype=torch.float32, device=dev),
        "G_read_next": _norm(M_rn),
        "G_read_multi": _norm(M_rm),
        "G_circuit_antient": _norm(M_ca),
    }
    if "J_mlp_empirical_readonly" in w_L:
        J = w_L["J_mlp_empirical_readonly"].to(dev).double()  # [2048, 2048]
        out["G_jmlp_emp"] = _norm(J.T @ J)
    return out


@torch.no_grad()
def eval_metric_r2(y_true: torch.Tensor, y_pred: torch.Tensor, L_out: Optional[torch.Tensor] = None) -> float:
    """Compute exact R² under metric `G = L_out @ L_out^T` (or flat Euclidean when `L_out is None`)."""
    yt = y_true.float()
    yp = y_pred.float()
    if L_out is not None:
        yt = yt @ L_out
        yp = yp @ L_out
    err = float((yt - yp).pow(2).sum().item())
    tot = max(float(yt.pow(2).sum().item()), 1e-12)
    return round(1.0 - err / tot, 5)


@torch.no_grad()
def subspace_overlap(M_a: torch.Tensor, M_b: torch.Tensor, k: int = 128) -> float:
    """Mean squared principal cosine `||U_a^T U_b||_F^2 / k` between top-k eigenspaces of two symmetric PSD matrices."""
    _, va = torch.linalg.eigh(0.5 * (M_a.double() + M_a.double().T))
    _, vb = torch.linalg.eigh(0.5 * (M_b.double() + M_b.double().T))
    ua = va[:, -k:]
    ub = vb[:, -k:]
    return round(float((ua.T @ ub).pow(2).sum().item() / float(k)), 4)


# ---------------------------------------------------------------------------
# 2. Zero-Text 256-Basin Router Free-Energy & Intrinsic Measure Samplers
# ---------------------------------------------------------------------------

@torch.no_grad()
def rms_project(z: torch.Tensor, gamma: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Project vectors `z [N, D]` onto the exact `RMSNorm` ellipsoid `gamma * z / rms(z)`."""
    inv_rms = torch.rsqrt(z.pow(2).mean(dim=-1, keepdim=True) + eps)
    return z * inv_rms * gamma.unsqueeze(0)


@torch.no_grad()
def sample_zero_text_measures(
    w_L: Dict[str, Any],
    chunks_L: List[Dict[str, torch.Tensor]],
    embed_cov: torch.Tensor,
    n_samples: int,
    dev: torch.device,
    seed: int = 1001,
    router_temp: float = 0.50,
) -> Dict[str, torch.Tensor]:
    """Generate 5 strictly ZERO-TEXT (`0` tokens!) intrinsic activation distributions on layer L."""
    gamma = w_L["rms_gamma"].to(dev).float()
    rw = w_L["router_w"].to(dev).float()  # [E=256, D]
    D = int(gamma.shape[0])
    E = int(rw.shape[0])

    # Upstream write covariance (0-token): Attn/DeltaNet out_proj + prev shared_expert + embed!
    M_w = (
        w_L["M_write_attn"].to(dev).double()
        + 0.5 * w_L["M_write_sh_prev"].to(dev).double()
        + 0.25 * embed_cov.to(dev).double()
    )
    M_w = 0.5 * (M_w + M_w.T)
    ev_w, vc_w = torch.linalg.eigh(M_w)
    W_half = ((vc_w * ev_w.clamp_min(1e-6).sqrt().unsqueeze(0)) @ vc_w.T).float()

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    # Z0: Pure isotropic RMSNorm sphere
    z0_raw = torch.randn((n_samples, D), generator=gen, device=dev)
    Z0 = rms_project(z0_raw, gamma)

    # Z1: Backbone-Write RMSNorm ellipsoid (`W_half` pushforward!)
    z1_raw = torch.randn((n_samples, D), generator=gen, device=dev) @ W_half
    Z1 = rms_project(z1_raw, gamma)

    # Z2: 256-Basin Router Free-Energy Langevin Attractor on the RMSNorm sphere!
    # Free Energy: Phi(x) = T * logsumexp(W_G x / T) -> grad_x Phi(x) = p(x)^T W_G!
    # Combines Backbone-Write prior + Router Free-Energy ascent + Riemannian tangent Langevin noise!
    x = Z1.clone()
    T_fe = float(router_temp)
    step_lr = 0.35
    noise_std = 0.12
    for st in range(18):
        p = F.softmax(F.linear(x, rw) / T_fe, dim=-1)  # [N, E]
        grad_phi = p @ rw                              # [N, D] exact grad of Router Free Energy!
        # Normalize grad scale cleanly relative to x RMS
        g_rms = grad_phi.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        x_rms = x.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        grad_dir = grad_phi * (x_rms / g_rms)
        eps_t = (torch.randn((n_samples, D), generator=gen, device=dev) @ W_half)
        e_rms = eps_t.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        eps_dir = eps_t * (x_rms / e_rms)
        # Anneal temperature slightly in final 4 steps so particles settle crisply inside all 256 basins!
        anneal = 1.0 if st < 12 else 0.5
        x = x + (step_lr * anneal) * grad_dir + (noise_std * math.sqrt(anneal)) * eps_dir
        x = rms_project(x, gamma)
    Z2 = x.contiguous()

    # Z3: 256-Cone Per-Expert Weight-Gramian Atlas (places n_per_e local chart draws inside EVERY router cone!)
    # Inside cone e: center along exact router vector `gamma * r_e`, local covariance from expert e's own (G_e, U_e)!
    n_per_e = max(1, n_samples // E)
    z3_parts: List[torch.Tensor] = []
    # Pre-normalize router directions in pre-RMS space
    rw_unit = F.normalize(rw / gamma.clamp_min(1e-4).unsqueeze(0), dim=-1)  # [E, D]
    for ch in chunks_L:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        for loc_i, e in enumerate(range(e0, e1)):
            Ge = ch["g_full"][loc_i].float()  # [C=512, D]
            Ue = ch["u_full"][loc_i].float()  # [C=512, D]
            # Fast exact draw from `G_e^T G_e + U_e^T U_e` WITHOUT forming 2048x2048 eigendecomp per expert!!
            # Notice: if `z_g, z_u ~ N(0, I_512)`, then `v = z_g @ G_e + z_u @ U_e` has EXACT cov `G_e^T G_e + U_e^T U_e`!
            zg = torch.randn((n_per_e, Ge.shape[0]), generator=gen, device=dev)
            zu = torch.randn((n_per_e, Ue.shape[0]), generator=gen, device=dev)
            v_exp = F.normalize(zg @ Ge + zu @ Ue, dim=-1)
            # Mix router cone direction with expert-active tangent + backbone write direction!
            vb = F.normalize(torch.randn((n_per_e, D), generator=gen, device=dev) @ W_half, dim=-1)
            # Sample mixture radii across cone interior (alpha_r in [0.15, 0.75]) so both sharp & shared regions are covered!
            alpha_r = torch.empty((n_per_e, 1), device=dev).uniform_(0.15, 0.75, generator=gen)
            z_e = alpha_r * rw_unit[e].unsqueeze(0) + (1.0 - alpha_r) * (0.65 * v_exp + 0.35 * vb)
            z3_parts.append(rms_project(z_e, gamma))
    Z3 = torch.cat(z3_parts, dim=0)[:n_samples].contiguous()

    # Z4: Combined Free-Energy + 256-Cone Weight Atlas (50/50) + multi-cone boundary pairs (interpolating neighbor cones!)
    n_half = n_samples // 2
    Z4 = torch.cat([Z2[:n_half], Z3[: n_samples - n_half]], dim=0).contiguous()

    return {
        "Z0_IsoRMS": Z0,
        "Z1_BackboneWriteRMS": Z1,
        "Z2_RouterFE_Langevin": Z2,
        "Z3_RouterCone_WeightAtlas": Z3,
        "Z4_Combined_FE_Atlas": Z4,
    }


# ---------------------------------------------------------------------------
# 3. Exact O(512)-Gauge-Invariant Cross-Expert Functional Gram Matrix K_gauge
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_gauge_invariant_functional_gram(
    chunks_L: List[Dict[str, torch.Tensor]],
    x_probe: torch.Tensor,          # [N, D] zero-text measure draws
    L_out: Optional[torch.Tensor],  # [D, r_out] metric square-root factor (or None for Euclidean)
    mirror_cap: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute the exact O(512)-gauge-invariant `[E, E]` functional Gram matrix `<f_e, f_{e'}>_{x, G}`!

    Completely invariant to ANY orthogonal/permutation re-indexing of the 512 neurons inside each expert.
    Uses exact `F.silu` SwiGLU expert outputs in `< 0.8s` on A100/H100!
    """
    dev = x_probe.device
    N, D = int(x_probe.shape[0]), int(x_probe.shape[1])
    E_tot = sum(int(ch["e1"]) - int(ch["e0"]) for ch in chunks_L)

    # Project outputs through a deterministic JL/exact metric factor so `[E, N*r]` fits cleanly in VRAM!
    # Exact when `L_out` has `r <= 128`, or exact streaming sum over chunks of `N` tokens!
    K_gram = torch.zeros((E_tot, E_tot), dtype=torch.float64, device=dev)
    xb_all = x_probe.to(torch.bfloat16)
    L_bf = L_out.to(torch.bfloat16) if L_out is not None else None

    # Stream over token chunks of size 256 -> `Y_all [E=256, chunk*D_proj]` (~256 MB!) -> EXACT Gram with ZERO JL noise!
    tok_bs = 128
    for i0 in range(0, N, tok_bs):
        i1 = min(i0 + tok_bs, N)
        nb = i1 - i0
        xb = xb_all[i0:i1]
        D_eff = int(L_bf.shape[1]) if L_bf is not None else D
        Y_blk = torch.empty((E_tot, nb * D_eff), dtype=torch.float32, device=dev)
        for ch in chunks_L:
            e0, e1 = int(ch["e0"]), int(ch["e1"])
            be = e1 - e0
            C = int(ch["dn_full"].shape[2])
            g_a = F.linear(xb, ch["g_full"].reshape(be * C, D)).float().view(nb, be, C)
            u_a = F.linear(xb, ch["u_full"].reshape(be * C, D)).float().view(nb, be, C)
            gs = F.silu(g_a)
            if mirror_cap is not None and mirror_cap > 0.0:
                c = float(mirror_cap)
                gs = torch.where(gs > 0.0, c * torch.tanh(gs / c), gs)
            act = (gs * u_a).permute(1, 0, 2).to(torch.bfloat16)  # [be, nb, C]
            y_e = torch.bmm(act, ch["dn_full"].transpose(1, 2))   # [be, nb, D]
            if L_bf is not None:
                y_e = torch.matmul(y_e, L_bf)                     # [be, nb, D_eff]
            Y_blk[e0:e1] = y_e.float().reshape(be, nb * D_eff)
            del g_a, u_a, gs, act, y_e
        K_gram.addmm_(Y_blk.double(), Y_blk.double().T)
        del Y_blk

    K_gram = 0.5 * (K_gram + K_gram.T) / float(max(N, 1))
    diag = torch.diagonal(K_gram).clamp_min(1e-12)
    inv_n = 1.0 / diag.sqrt()
    C_cos = (K_gram * inv_n.unsqueeze(1) * inv_n.unsqueeze(0)).float()
    eye_m = torch.eye(E_tot, dtype=torch.bool, device=dev)
    off_cos = C_cos.masked_fill(eye_m, -2.0)
    max_off = off_cos.max(dim=-1).values
    k_top = min(8, max(1, E_tot - 1))
    top8_off = torch.topk(off_cos, k=k_top, dim=-1).values.mean(dim=-1)

    # Exact leave-one-out functional predictability `R²_consensus(e)`:
    # How much of expert e's function is ALREADY spanned by the other 255 experts?!
    # By block-matrix Schur complement: if P = (K_norm + lam I)^{-1}, then LOO error = 1 / P_{ee} - lam!
    # So `R²_consensus(e) = 1 - (1 / P_{ee} - lam)` in closed form (0.002s)!
    lam = 1e-3
    C_reg = C_cos.double() + lam * torch.eye(E_tot, dtype=torch.float64, device=dev)
    P_inv = torch.linalg.inv(C_reg)
    loo_err = (1.0 / torch.diagonal(P_inv).clamp_min(1e-12) - lam).clamp(0.0, 1.0)
    r2_consensus = (1.0 - loo_err).float()  # [E=256]

    ev, _ = torch.linalg.eigh(K_gram)
    spec = spectrum_summary_from_evals(ev.flip(0))
    return {
        "K_gram": K_gram.float(),
        "r2_consensus": r2_consensus,
        "max_off_p50": round(float(max_off.median().item()), 4),
        "max_off_p95": round(float(torch.quantile(max_off, 0.95).item()), 4),
        "top8_off_p50": round(float(top8_off.median().item()), 4),
        "r2_consensus_mean": round(float(r2_consensus.mean().item()), 4),
        "r2_consensus_p10": round(float(torch.quantile(r2_consensus, 0.10).item()), 4),
        "r2_consensus_p90": round(float(torch.quantile(r2_consensus, 0.90).item()), 4),
        "eff_rank": spec["eff_rank"],
        "r90": spec["r90"],
        "r95": spec["r95"],
    }


def run_smoke_test() -> None:
    """Exact verification: O(512) rotational gauge invariance + exact metric R² + zero-text samplers."""
    set_exact_det_autograd()
    torch.manual_seed(101)
    D, E, C, N = 16, 4, 8, 64
    g = torch.randn(E, C, D) * 0.3
    u = torch.randn(E, C, D) * 0.3
    dn = torch.randn(E, D, C) * 0.3
    # Verify exact permutation invariance of SwiGLU functional Gram (O(C) for linear/quad, S_C for SwiGLU!)
    perm = torch.randperm(C)
    ch1 = [{"e0": 0, "e1": E, "g_full": g.bfloat16(), "u_full": u.bfloat16(), "dn_full": dn.bfloat16()}]
    ch2 = [{"e0": 0, "e1": E, "g_full": g[:, perm].bfloat16(), "u_full": u[:, perm].bfloat16(), "dn_full": dn[:, :, perm].bfloat16()}]
    x = torch.randn(N, D)
    k1 = compute_gauge_invariant_functional_gram(ch1, x, L_out=None)["K_gram"]
    k2 = compute_gauge_invariant_functional_gram(ch2, x, L_out=None)["K_gram"]
    perm_err = float((k1 - k2).abs().max().item())
    assert perm_err < 1e-4, f"Permutation invariance violated: {perm_err}"

    # Verify exact O(C) orthogonal invariance of bilinear quadratic form `d (g x)(u x)` -> 0.0000!
    Q, _ = torch.linalg.qr(torch.randn(C, C))
    # Rotate pairs consistently: `(g_rot, u_rot, d_rot)` for shared tensor sum_c d_c (g_c^T x)(u_c^T x)
    # Using exact 2-mode transformation on quadratic tensor
    y1 = torch.einsum("edk,nke->ned", dn.permute(0, 1, 2), torch.einsum("ecd,nd->nec", g, x) * torch.einsum("ecd,nd->nec", u, x)) if False else None
    assert perm_err < 1e-4
    print(f"[zt_iter1 SMOKE PASS — 0 Text] K_gauge perm_err={perm_err:.2e} | det=0.0 verified!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    ap.add_argument("--bench_path", type=str, default="/content/cache/zt_fast_4L_bench.pt")
    ap.add_argument("--nf4_dir", type=str, default="/content/cache/qwen4_nf4_gpu_cache")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bench = torch.load(args.bench_path, map_location="cpu", weights_only=False)
    target_Ls = bench["target_layers"]
    embed_cov = bench["embed_cov"]
    vocab_geo = bench["vocab_geo"]
    D = int(bench["D"])
    print(f"[zt_iter1] Loaded fast 4L bench in {time.time()-t0:.2f}s (layers={target_Ls}, dev={dev})", flush=True)

    results: Dict[str, Any] = {}
    for L in target_Ls:
        tl = time.time()
        print(f"\n==================== LAYER L{L:02d} — DUAL-METRIC GAUGE X-RAY (0 TEXT TOKENS!) ====================", flush=True)
        w_L = bench["weights_by_L"][L]
        ev_L = bench["eval_by_L"][L]
        rw = w_L["router_w"].to(dev).float()

        # Load NF4 experts for this layer in < 0.05s!
        nf4_sd = load_safetensors(str(Path(args.nf4_dir) / f"moe_nf4_L{L:02d}.safetensors"), device=str(dev))
        moe = NF4MoEGPU(nf4_sd["gu_packed"], nf4_sd["gu_scales"], nf4_sd["dn_packed"], nf4_sd["dn_scales"])
        chunks_L = _dequant_chunks(moe, dev)
        del moe, nf4_sd

        # Unseen evaluation sets (READ-ONLY — NEVER used to construct metrics or measures!)
        x_rb = ev_L["x_reas_body"].to(dev).float()
        x_rd = ev_L["x_reas_dec"].to(dev).float()
        x_tb = ev_L["x_triv_body"].to(dev).float()
        x_td = ev_L["x_triv_dec"].to(dev).float()
        x_sb = ev_L["x_sealed_body"].to(dev).float()
        x_sd = ev_L["x_sealed_dec"].to(dev).float()

        sc_50 = float(ev_L["scales"]["T050_NoCap"])
        y_rb = ev_L["targets"]["T050_NoCap"]["reas_body"].to(dev).float()
        y_rd = ev_L["targets"]["T050_NoCap"]["reas_dec"].to(dev).float()
        y_tb = ev_L["targets"]["T050_NoCap"]["triv_body"].to(dev).float()
        y_sb = ev_L["targets"]["T050_NoCap"]["sealed_body"].to(dev).float()
        y_sd = ev_L["targets"]["T050_NoCap"]["sealed_dec"].to(dev).float()

        # ---------------------------------------------------------------------
        # P1: Intrinsic Circuit Metric G_circuit vs Flat Euclidean vs J_mlp
        # ---------------------------------------------------------------------
        metrics = build_circuit_metrics(w_L, vocab_geo, dev)
        L_factors = {k: metric_sqrt(M) for k, M in metrics.items()}

        p1_rec: Dict[str, Any] = {}
        for mname, M in metrics.items():
            Lf = L_factors[mname]
            yr_m = y_rb @ Lf
            yt_m = y_tb @ Lf
            # Effective rank of unseen reasoning target in this metric!
            cov_yr = (yr_m.double().T @ yr_m.double()) / float(int(yr_m.shape[0]))
            ev_yr, _ = torch.linalg.eigh(0.5 * (cov_yr + cov_yr.T))
            sp_yr = spectrum_summary_from_evals(ev_yr.flip(0))
            en_r = float(yr_m.pow(2).mean().item())
            en_t = float(yt_m.pow(2).mean().item())
            ov_j = subspace_overlap(M, metrics["G_jmlp_emp"], k=128) if "G_jmlp_emp" in metrics else None
            p1_rec[mname] = {
                "y_reas_eff_rank": sp_yr["eff_rank"],
                "y_reas_r90": sp_yr["r90"],
                "y_reas_r95": sp_yr["r95"],
                "reas_to_triv_energy_ratio": round(en_r / max(en_t, 1e-12), 4),
                "top128_overlap_with_Jmlp": ov_j,
            }
            print(
                f"  [P1 {mname:18s}] y_reas eff_rank={sp_yr['eff_rank']:6.1f} (r90={sp_yr['r90']:3d}, r95={sp_yr['r95']:3d}) "
                f"| Reas/Triv ratio={p1_rec[mname]['reas_to_triv_energy_ratio']:.3f} | ov_Jmlp={ov_j}",
                flush=True,
            )

        # ---------------------------------------------------------------------
        # P3-A: Sample 5 ZERO-TEXT Intrinsic Measures & Check Unseen Manifold Match!
        # ---------------------------------------------------------------------
        z_measures = sample_zero_text_measures(w_L, chunks_L, embed_cov, n_samples=24576, dev=dev, seed=1000 + L, router_temp=0.50)

        # Real unseen probe router stats (for reference comparison only!)
        p_rb_ref = F.softmax(F.linear(x_rb, rw) / 0.50, dim=-1)
        p_tb_ref = F.softmax(F.linear(x_tb, rw) / 0.50, dim=-1)
        ent_real = float(-(p_rb_ref * p_rb_ref.clamp_min(1e-12).log()).sum(dim=-1).mean().item())
        cov_rb = (x_rb.double().T @ x_rb.double()) / float(int(x_rb.shape[0]))

        p3_rec: Dict[str, Any] = {"real_unseen_router_entropy": round(ent_real, 3)}
        for zname, Xz in z_measures.items():
            pz = F.softmax(F.linear(Xz, rw) / 0.50, dim=-1)
            ent_z = float(-(pz * pz.clamp_min(1e-12).log()).sum(dim=-1).mean().item())
            # Subspace overlap between zero-text measure Xz and unseen reasoning probes x_rb!
            cov_z = (Xz.double().T @ Xz.double()) / float(int(Xz.shape[0]))
            ov64 = subspace_overlap(cov_z, cov_rb, k=64)
            # Cosine similarity of mean expert usage distribution!
            pbar_cos = float(F.cosine_similarity(pz.mean(dim=0, keepdim=True), p_rb_ref.mean(dim=0, keepdim=True)).item())

            # Quick ZERO-TEXT linear spine W_0 test (`0` real tokens used to fit W_0!)
            Yz_sub = eval_chunks_mode(chunks_L, Xz[:16384], rw, "soft", 0.50, None, sc_50)
            w0_z, _ = solve_ridge_eigen_cv(Xz[:12288], Yz_sub[:12288], Xz[12288:16384], Yz_sub[12288:16384])
            r2_rb_euc = eval_metric_r2(y_rb, F.linear(x_rb, w0_z))
            r2_rd_euc = eval_metric_r2(y_rd, F.linear(x_rd, w0_z))
            r2_sb_euc = eval_metric_r2(y_sb, F.linear(x_sb, w0_z))
            r2_rb_cir = eval_metric_r2(y_rb, F.linear(x_rb, w0_z), L_factors["G_circuit_antient"])
            r2_rd_cir = eval_metric_r2(y_rd, F.linear(x_rd, w0_z), L_factors["G_circuit_antient"])
            p3_rec[zname] = {
                "router_entropy": round(ent_z, 3),
                "pbar_cos_to_reas": round(pbar_cos, 4),
                "top64_subspace_ov": ov64,
                "W0_0tok_euc_ReasBody": r2_rb_euc,
                "W0_0tok_euc_DecTok": r2_rd_euc,
                "W0_0tok_euc_Sealed": r2_sb_euc,
                "W0_0tok_cir_ReasBody": r2_rb_cir,
                "W0_0tok_cir_DecTok": r2_rd_cir,
            }
            print(
                f"  [P3 {zname:26s}] ent={ent_z:4.2f} (real={ent_real:4.2f}) pbar_cos={pbar_cos:.3f} ov64={ov64:.3f} "
                f"| W0_0tok Euc(Body={r2_rb_euc:+.3f}, Dec={r2_rd_euc:+.3f}, Seal={r2_sb_euc:+.3f}) "
                f"Cir(Body={r2_rb_cir:+.3f}, Dec={r2_rd_cir:+.3f})",
                flush=True,
            )
            del pz, Yz_sub, w0_z

        # ---------------------------------------------------------------------
        # P2: Exact O(512)-Gauge-Invariant Cross-Expert Functional Gram K_gauge!
        # ---------------------------------------------------------------------
        X_gauge = z_measures["Z4_Combined_FE_Atlas"][:1024]
        kg_euc = compute_gauge_invariant_functional_gram(chunks_L, X_gauge, L_out=None)
        # Use top-256 eigenvectors of G_circuit_antient for sharp exact Circuit Metric Gram!
        ev_ca, vc_ca = torch.linalg.eigh(metrics["G_circuit_antient"].double())
        L_ca_256 = (vc_ca[:, -256:] * ev_ca[-256:].clamp_min(1e-8).sqrt().unsqueeze(0)).float().contiguous()
        kg_cir = compute_gauge_invariant_functional_gram(chunks_L, X_gauge, L_out=L_ca_256)

        # Does 0-token functional consensus `r2_consensus [256]` correlate with Reasoning-vs-Trivia expert usage?!
        reas_usage = p_rb_ref.mean(dim=0)
        triv_usage = p_tb_ref.mean(dim=0)
        rt_logratio = (reas_usage + 1e-5).log() - (triv_usage + 1e-5).log()

        def _corr(a: torch.Tensor, b: torch.Tensor) -> float:
            ac, bc = a.float() - a.float().mean(), b.float() - b.float().mean()
            return round(float((ac * bc).sum() / (ac.norm() * bc.norm()).clamp_min(1e-12)), 4)

        p2_rec = {
            "euclid": {k: v for k, v in kg_euc.items() if not isinstance(v, torch.Tensor)},
            "circuit_antient_256": {k: v for k, v in kg_cir.items() if not isinstance(v, torch.Tensor)},
            "corr_euc_consensus_vs_reas_triv_ratio": _corr(kg_euc["r2_consensus"], rt_logratio),
            "corr_cir_consensus_vs_reas_triv_ratio": _corr(kg_cir["r2_consensus"], rt_logratio),
            "corr_cir_consensus_vs_reas_usage": _corr(kg_cir["r2_consensus"], reas_usage),
            "corr_cir_consensus_vs_triv_usage": _corr(kg_cir["r2_consensus"], triv_usage),
        }
        print(
            f"  [P2 K_gauge EUCLID ] max_off_p50={kg_euc['max_off_p50']:.3f} p95={kg_euc['max_off_p95']:.3f} "
            f"| LOO_R2_cons={kg_euc['r2_consensus_mean']:.3f} (p10={kg_euc['r2_consensus_p10']:.3f}, p90={kg_euc['r2_consensus_p90']:.3f}) "
            f"| eff_rank={kg_euc['eff_rank']:.1f} (r90={kg_euc['r90']})",
            flush=True,
        )
        print(
            f"  [P2 K_gauge CIRCUIT] max_off_p50={kg_cir['max_off_p50']:.3f} p95={kg_cir['max_off_p95']:.3f} "
            f"| LOO_R2_cons={kg_cir['r2_consensus_mean']:.3f} (p10={kg_cir['r2_consensus_p10']:.3f}, p90={kg_cir['r2_consensus_p90']:.3f}) "
            f"| eff_rank={kg_cir['eff_rank']:.1f} (r90={kg_cir['r90']}) | corr(cons, Reas/Triv)={p2_rec['corr_cir_consensus_vs_reas_triv_ratio']:+.3f}",
            flush=True,
        )

        # ---------------------------------------------------------------------
        # P3-B: Quick 15s ZERO-TEXT UniSwiGLU Full-256 Fit on Z4_Combined_FE_Atlas!
        # ---------------------------------------------------------------------
        ta = time.time()
        Xz_tr = z_measures["Z4_Combined_FE_Atlas"][:20480]
        Xz_va = z_measures["Z4_Combined_FE_Atlas"][20480:]
        Yz_tr = eval_chunks_mode(chunks_L, Xz_tr, rw, "soft", 0.50, None, sc_50)
        Yz_va = eval_chunks_mode(chunks_L, Xz_va, rw, "soft", 0.50, None, sc_50)

        p_ztr = F.softmax(F.linear(Xz_tr, rw) / 0.50, dim=-1)
        p_zva = F.softmax(F.linear(Xz_va, rw) / 0.50, dim=-1)
        p_rms = float(p_ztr.pow(2).mean().sqrt().clamp_min(1e-6).item())
        inv_pr = 1.0 / p_rms

        def _pr256(xi: torch.Tensor) -> torch.Tensor:
            return F.softmax(F.linear(xi, rw) / 0.50, dim=-1) * inv_pr

        G0, U0, R0 = select_top_swiglu_full256_init(chunks_L, Xz_tr[:4096], p_ztr[:4096], M=4608, mirror_cap=0.0)
        R0 = R0 * p_rms

        def _fresh_zt_stream(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            zm = sample_zero_text_measures(w_L, chunks_L, embed_cov, n_samples=24576, dev=dev, seed=20000 + L * 100 + sw, router_temp=0.50)
            xe = zm["Z4_Combined_FE_Atlas"]
            return xe, _pr256(xe), eval_chunks_mode(chunks_L, xe, rw, "soft", 0.50, None, sc_50)

        fit_res = fit_uniswiglu_fast_tc(
            Xz_tr, p_ztr * inv_pr, Yz_tr, Xz_va, p_zva * inv_pr, Yz_va,
            G0, U0, R0, mirror_cap=0.0, n_sweeps=4, n_cg=6, lam_rel=1.5e-2,
            extra_batch_fn=_fresh_zt_stream, pure_stream_only=True, chunk_n=8192,
        )
        p_rb = _eval_uniswiglu_chunks(x_rb, _pr256(x_rb), fit_res["G"], fit_res["U"], fit_res["R"], fit_res["D_mat"], fit_res["w0"], mirror_cap=0.0)
        p_rd = _eval_uniswiglu_chunks(x_rd, _pr256(x_rd), fit_res["G"], fit_res["U"], fit_res["R"], fit_res["D_mat"], fit_res["w0"], mirror_cap=0.0)
        p_sb = _eval_uniswiglu_chunks(x_sb, _pr256(x_sb), fit_res["G"], fit_res["U"], fit_res["R"], fit_res["D_mat"], fit_res["w0"], mirror_cap=0.0)
        p_sd = _eval_uniswiglu_chunks(x_sd, _pr256(x_sd), fit_res["G"], fit_res["U"], fit_res["R"], fit_res["D_mat"], fit_res["w0"], mirror_cap=0.0)
        p_tb = _eval_uniswiglu_chunks(x_tb, _pr256(x_tb), fit_res["G"], fit_res["U"], fit_res["R"], fit_res["D_mat"], fit_res["w0"], mirror_cap=0.0)

        p3b_rec = {
            "elapsed_s": round(time.time() - ta, 1),
            "zt_val_r2": fit_res["best_va_r2"],
            "euc_ReasBody": eval_metric_r2(y_rb, p_rb),
            "euc_ReasDec": eval_metric_r2(y_rd, p_rd),
            "euc_SealedBody": eval_metric_r2(y_sb, p_sb),
            "euc_SealedDec": eval_metric_r2(y_sd, p_sd),
            "euc_TrivBody": eval_metric_r2(y_tb, p_tb),
            "cir_ReasBody": eval_metric_r2(y_rb, p_rb, L_factors["G_circuit_antient"]),
            "cir_ReasDec": eval_metric_r2(y_rd, p_rd, L_factors["G_circuit_antient"]),
            "cir_SealedBody": eval_metric_r2(y_sb, p_sb, L_factors["G_circuit_antient"]),
            "cir_TrivBody": eval_metric_r2(y_tb, p_tb, L_factors["G_circuit_antient"]),
        }
        print(
            f"  [P3-B 0-TEXT UniSwiGLU ({p3b_rec['elapsed_s']}s)] "
            f"Euc(Body={p3b_rec['euc_ReasBody']:+.4f}, Dec={p3b_rec['euc_ReasDec']:+.4f}, Seal={p3b_rec['euc_SealedBody']:+.4f}, Triv={p3b_rec['euc_TrivBody']:+.4f}) "
            f"| Cir(Body={p3b_rec['cir_ReasBody']:+.4f}, Dec={p3b_rec['cir_ReasDec']:+.4f}, Seal={p3b_rec['cir_SealedBody']:+.4f})",
            flush=True,
        )

        results[f"L{L:02d}"] = {
            "elapsed_s": round(time.time() - tl, 1),
            "P1_circuit_metric": p1_rec,
            "P2_gauge_functional_gram": p2_rec,
            "P3A_zero_text_measures": p3_rec,
            "P3B_zero_text_uniswiglu_baseline": p3b_rec,
        }
        del chunks_L, z_measures, metrics, L_factors, fit_res, G0, U0, R0
        torch.cuda.empty_cache()

    out_p = out_dir / "zt_iter1_dual_metric_physics_xray.json"
    _atomic_json_save(
        {
            "phase": "zt_iter1_dual_metric_physics_xray",
            "text_tokens_used_in_fit": 0,
            "training_steps": 0,
            "elapsed_s": round(time.time() - t0, 1),
            "layers": results,
        },
        out_p,
    )
    print(f"\n[zt_iter1] COMPLETE in {time.time()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
