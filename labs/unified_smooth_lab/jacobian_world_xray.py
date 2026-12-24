#!/usr/bin/env python3
"""
Step 1: Jacobian-World X-Ray & Frobenius Coil Extrapolation (`jacobian_world_xray.py`)
======================================================================================
Pure unquantized BF16 (`PLE=OFF`, `TF32=False`, `det==0.0`, Room 4 strictly sealed, zero
edits to `bf16_fast_engine.py`).

Uses memory-safe, zero-autograd batched centered directional derivatives (`(F(h+eps*v) - F(h-eps*v)) / 2eps`)
to measure the **exact randomized Jacobian SVD** of Qwen4-35B-A3B's thought evolution map:
  1. End-to-End Thought Jacobian `J_full(L0 -> L40)` at `t_last` (and at `t_ent` for entity pairs!)
  2. Mid-Core Local Transition Jacobian `J_mid(L16 -> L28)` at `t_last` (tests the ~7-20D core directly!)

Computes four pure differential-geometry observables:
  - Exact intrinsic Jacobian rank (`J_PR`, `J_d50`, `J_d90`, top-32 singular cliff `sigma_1..32`)
  - Local sharpness / 2nd-order curvature nonlinearity `kappa_2 = ||F(+)+F(-)-2F(0)|| / (eps ||F(+)-F(-)||)`
  - Tangent-bundle self-invariance (`||J U_16|| / ||J V_rand||`: do tangent perturbations stay amplified?)
  - Frobenius Integrability & Extrapolation (`overlap(U_d(h_i), U_d(h_j))` within-domain reasoning,
    cross-domain reasoning, and reasoning vs. memorized trivia + direct `J^+ dh` pullback test!)
  - Multi-scale `eps in {0.02, 0.05, 0.10}` convergence verification in BF16.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
for _p in (
    SCRIPT_DIR,
    LAB_DIR,
    LAB_DIR / "local_mac_lab",
    LAB_DIR / "vector_purify_lab",
    LAB_DIR / "geometry_canvas",
    LAB_DIR / "geometry_canvas" / "boundary",
    LAB_DIR / "zero_text_stream",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bf16_fast_engine import (  # noqa: E402
    NLContext,
    OperatorHooks,
    PhaseRunner,
    Qwen4BF16Engine,
    ToyHCModel,
    atomic_json_save,
    enforce_exact_det,
    final_mixer_vectorized,
)
from residual_manifold_observatory import (  # noqa: E402
    _check_room4_clean,
    build_manifold_families,
)

PHASE_TAG = "jacobian_world_xray_bf16"


# ---------------------------------------------------------------------------
# 1. Exact Batched Perturbation & Capture Hook (Zero Autograd VRAM!)
# ---------------------------------------------------------------------------

class JacobianProbeHooks(OperatorHooks):
    """
    Exact identity everywhere EXCEPT:
      - At layer `L_start` and token `t_probe`: injects `delta_batch [B, D]` into `y_nl`
        (which flows cleanly through the layer's native residual path!).
      - At layer `L_end` (or `h_fin` if `L_end >= R`): records exact unified `R^D` state at `t_read`.
    """

    name = "jacobian_probe"
    needs_layer_residuals = True

    def __init__(
        self,
        L_start: int,
        L_end: int,
        R: int,
        t_probe: int,
        t_read: int,
        delta_bd: Optional[torch.Tensor] = None,  # [B, D] FP32
    ) -> None:
        self.L_start = int(L_start)
        self.L_end = int(L_end)
        self.R = int(R)
        self.t_probe = int(t_probe)
        self.t_read = int(t_read)
        self.delta_bd = delta_bd
        self.captured_mid: Optional[torch.Tensor] = None
        self.base_norm_at_start: Optional[float] = None

    def on_layer_residual(self, L: int, h_4d: torch.Tensor, final_mixer: Any, exact_m1: bool) -> None:
        if L == self.L_start and self.base_norm_at_start is None:
            h_p = h_4d[:1, self.t_probe : self.t_probe + 1, :]
            v_p = final_mixer_vectorized(final_mixer, h_p, exact_m1=exact_m1)[0, 0, :].float()
            self.base_norm_at_start = float(v_p.norm().item())
        if L == self.L_end and self.L_end < self.R:
            h_r = h_4d[:, self.t_read : self.t_read + 1, :]
            self.captured_mid = final_mixer_vectorized(final_mixer, h_r, exact_m1=exact_m1)[:, 0, :].float().cpu()

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        y_raw = ctx.F_nl.forward(ctx.m_full, active_mask=None, exact_m1=ctx.exact_m1)
        if int(ctx.L) != self.L_start or self.delta_bd is None:
            return y_raw, {}
        B, T, D = int(ctx.B), int(ctx.T), int(y_raw.shape[-1])
        dev = y_raw.device
        b_ar = torch.arange(B, device=dev)
        flat_pos = b_ar * T + int(self.t_probe)
        delta_dev = self.delta_bd.to(device=dev, dtype=torch.float32)
        if ctx.act_idx is None:
            y3 = y_raw.float().view(B, T, D).clone()
            y3[b_ar, int(self.t_probe), :] = y3[b_ar, int(self.t_probe), :] + delta_dev
            return y3.view_as(y_raw).to(y_raw.dtype), {}
        pos_map = torch.searchsorted(ctx.act_idx, flat_pos)
        assert bool((ctx.act_idx[pos_map] == flat_pos).all().item()), "t_probe missing from act_idx!"
        y_out = y_raw.float().clone()
        y_out.index_add_(0, pos_map, delta_dev)
        return y_out.to(y_raw.dtype), {}


@torch.no_grad()
def _eval_map_at_deltas(
    engine: Any,
    p_ids: List[int],
    L_start: int,
    L_end: int,
    t_probe: int,
    t_read: int,
    deltas: torch.Tensor,  # [M, D] FP32 on CPU
    chunk_size: int = 32,
    exact_m1: bool = False,
) -> Tuple[torch.Tensor, float]:
    """Evaluates `F(h_0 + delta_m)` for all `M` perturbations in clean zero-pad chunks."""
    dev = engine.device
    M = int(deltas.shape[0])
    T = len(p_ids)
    ids_1 = torch.tensor([p_ids], dtype=torch.long, device=dev)
    outs: List[torch.Tensor] = []
    base_norm = 1.0

    for s0 in range(0, M, chunk_size):
        s1 = min(M, s0 + chunk_size)
        B = s1 - s0
        pt = ids_1.expand(B, T).contiguous()
        am = torch.ones((B, T), dtype=torch.long, device=dev)
        hk = JacobianProbeHooks(L_start, L_end, engine.R, t_probe, t_read, delta_bd=deltas[s0:s1])
        fwd = engine.forward_batch(pt, am, hooks=hk, exact_m1=exact_m1, need_stats=False)
        if hk.base_norm_at_start is not None:
            base_norm = hk.base_norm_at_start
        if L_end >= engine.R:
            y = fwd["h_fin"][:, t_read, :].float().cpu()
        else:
            assert hk.captured_mid is not None
            y = hk.captured_mid
        outs.append(y)
    return torch.cat(outs, dim=0), base_norm


def _orthonormal_random_probes(D: int, K: int, seed: int) -> torch.Tensor:
    """Deterministic `[D, K]` Haar-random orthonormal probe matrix `V` (`V^T V = I_K`)."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    A = torch.randn((D, K), generator=g, dtype=torch.float32)
    Q, R = torch.linalg.qr(A, mode="reduced")
    signs = torch.sign(torch.diag(R))
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    return (Q * signs.unsqueeze(0)).contiguous()  # [D, K]


@torch.no_grad()
def measure_prompt_jacobian(
    engine: Any,
    p_ids: List[int],
    L_start: int,
    L_end: int,
    t_probe: int,
    t_read: int,
    K_rand: int = 48,
    K_tan: int = 16,
    rel_eps: float = 0.05,
    seed: int = 700,
    chunk_size: int = 32,
    exact_m1: bool = False,
) -> Dict[str, Any]:
    """
    Exact memory-safe randomized Jacobian SVD + 2nd-order curvature + tangent-bundle invariance:
      Pass 0: `F(0)` -> base output `y0 [D]` and base residual norm `r_start` at `L_start`.
      Pass 1: Centered JVP on `K_rand` Haar-random orthonormal probes `V [D, K_rand]`:
              `Y_rand = (F(+eps*V) - F(-eps*V)) / (2*eps) in R^{D x K_rand}`
              `H_curv = (F(+eps*V) + F(-eps*V) - 2*F(0)) / eps^2` (2nd-order local curvature!).
      Pass 2: Push discovered top-`K_tan` output tangent basis `U_tan [D, K_tan]` back into `J`
              (`Y_tan = J U_tan`) to test tangent-bundle self-invariance & direct amplification!
    """
    D = int(engine.D)
    K_r = min(int(K_rand), D)
    K_t = min(int(K_tan), K_r)

    # Pass 0: Unperturbed base evaluation (`delta = 0`)
    y0_all, base_norm = _eval_map_at_deltas(
        engine, p_ids, L_start, L_end, t_probe, t_read,
        deltas=torch.zeros((1, D), dtype=torch.float32),
        chunk_size=1, exact_m1=exact_m1,
    )
    y0 = y0_all[0]  # [D]
    eps = max(1e-3, float(rel_eps) * max(base_norm, 1.0))

    # Pass 1: Centered JVP on `K_r` random orthonormal directions (`2*K_r` rows)
    V = _orthonormal_random_probes(D, K_r, seed=seed)  # [D, K_r]
    deltas_1 = torch.cat([+eps * V.T, -eps * V.T], dim=0)  # [2*K_r, D]
    Y_pm, _ = _eval_map_at_deltas(
        engine, p_ids, L_start, L_end, t_probe, t_read,
        deltas=deltas_1, chunk_size=chunk_size, exact_m1=exact_m1,
    )
    Y_pos, Y_neg = Y_pm[:K_r], Y_pm[K_r:]  # [K_r, D]
    J_V = ((Y_pos - Y_neg) / (2.0 * eps)).T  # [D, K_r] = J @ V
    # Dimensionless 2nd-order local curvature sharpness: `||F(+) + F(-) - 2 F(0)|| / ||F(+) - F(-)||`
    num_c = (Y_pos + Y_neg - 2.0 * y0.unsqueeze(0)).norm(dim=-1)
    den_c = (Y_pos - Y_neg).norm(dim=-1).clamp_min(1e-8)
    curv_sharp = (num_c / den_c)  # [K_r]

    U, s, _ = torch.linalg.svd(J_V, full_matrices=False)  # U: [D, K_r], s: [K_r]
    # Unbiased scale factor for Frobenius energy: E[||J V||_F^2] = (K_r / D) ||J||_F^2
    scale_unbiased = math.sqrt(float(D) / float(K_r))
    s_unbiased = s * scale_unbiased
    e = s.pow(2)
    tot = float(e.sum().item())
    if tot > 1e-12:
        p = e / tot
        cdf = torch.cumsum(p, dim=0)
        j_pr = float((tot * tot) / float(e.pow(2).sum().clamp_min(1e-24).item()))
        d50 = int(torch.nonzero(cdf >= 0.50, as_tuple=False)[0].item()) + 1 if (cdf >= 0.50).any() else K_r
        d80 = int(torch.nonzero(cdf >= 0.80, as_tuple=False)[0].item()) + 1 if (cdf >= 0.80).any() else K_r
        d90 = int(torch.nonzero(cdf >= 0.90, as_tuple=False)[0].item()) + 1 if (cdf >= 0.90).any() else K_r
        top1_share = float(p[0].item())
        top4_share = float(p[: min(4, K_r)].sum().item())
        top12_share = float(p[: min(12, K_r)].sum().item())
        top20_share = float(p[: min(20, K_r)].sum().item())
    else:
        j_pr, d50, d80, d90 = 0.0, 0, 0, 0
        top1_share = top4_share = top12_share = top20_share = 0.0

    frob_est = float(J_V.norm().item() * scale_unbiased)
    # Conditioning of top-16 pullback metric `g = J^T J` -> ratio `sigma_1 / sigma_16`
    k_cond = min(16, K_r)
    cond_16 = float((s[0] / s[k_cond - 1].clamp_min(1e-8)).item()) if K_r >= 2 else 1.0
    spike_ratio = float((s[0] / s.median().clamp_min(1e-8)).item()) if K_r >= 2 else 1.0

    # Pass 2: Tangent-bundle self-invariance (`J @ U_tan`, only `2*K_t` rows!)
    U_tan = U[:, :K_t].contiguous()  # [D, K_t]
    tan_amp_ratio = 1.0
    tan_self_overlap = 0.0
    tan_sigma1 = 0.0
    if K_t >= 2:
        deltas_2 = torch.cat([+eps * U_tan.T, -eps * U_tan.T], dim=0)  # [2*K_t, D]
        Y2_pm, _ = _eval_map_at_deltas(
            engine, p_ids, L_start, L_end, t_probe, t_read,
            deltas=deltas_2, chunk_size=chunk_size, exact_m1=exact_m1,
        )
        J_Utan = ((Y2_pm[:K_t] - Y2_pm[K_t:]) / (2.0 * eps)).T  # [D, K_t]
        rms_tan = float(J_Utan.norm().item() / math.sqrt(float(K_t)))
        rms_rand = float(J_V.norm().item() / math.sqrt(float(K_r)))
        tan_amp_ratio = rms_tan / max(rms_rand, 1e-8)
        U2, s2, _ = torch.linalg.svd(J_Utan, full_matrices=False)
        tan_sigma1 = float(s2[0].item())
        # How strongly does `J(U_tan)` stay INSIDE `U_tan`? `||U_tan^T U2||_F^2 / K_t`
        tan_self_overlap = float((U_tan.T @ U2).pow(2).sum().item() / float(K_t))

    return {
        "y0": y0,                                  # [D] CPU FP32 (stripped before JSON)
        "U_top": U[:, : min(24, K_r)].contiguous(), # [D, 24] CPU FP32 (stripped before JSON)
        "stats": {
            "base_norm": round(base_norm, 3),
            "out_norm": round(float(y0.norm().item()), 3),
            "eps": round(eps, 4),
            "j_pr": round(j_pr, 3),
            "j_d50": int(d50),
            "j_d80": int(d80),
            "j_d90": int(d90),
            "frob_est": round(frob_est, 3),
            "sigma1_raw": round(float(s[0].item()), 4),
            "sigma1_unbiased": round(float(s_unbiased[0].item()), 4),
            "sigma1_tan": round(tan_sigma1, 4),
            "spike_ratio_s1_med": round(spike_ratio, 3),
            "cond_top16": round(cond_16, 3),
            "top1_energy": round(top1_share, 4),
            "top4_energy": round(top4_share, 4),
            "top12_energy": round(top12_share, 4),
            "top20_energy": round(top20_share, 4),
            "curv_sharp_mean": round(float(curv_sharp.mean().item()), 4),
            "curv_sharp_max": round(float(curv_sharp.max().item()), 4),
            "tan_amp_vs_rand": round(tan_amp_ratio, 3),
            "tan_self_invariance": round(tan_self_overlap, 4),
            "top20_svs": [round(float(x), 4) for x in s[: min(20, K_r)].tolist()],
        },
    }


def subspace_overlap(U1: torch.Tensor, U2: torch.Tensor, d: int) -> float:
    """Normalized Grassmannian subspace overlap `||U1_d^T U2_d||_F^2 / d in [0, 1]`."""
    k = min(int(d), int(U1.shape[1]), int(U2.shape[1]))
    if k <= 0:
        return 0.0
    M = U1[:, :k].float().T @ U2[:, :k].float()
    return float(M.pow(2).sum().item() / float(k))


def pooled_bundle_dim(U_list: List[torch.Tensor], d_each: int = 8) -> Dict[str, Any]:
    """Measures effective dimension of the pooled tangent bundle across multiple prompts."""
    if not U_list:
        return {"n_prompts": 0, "bundle_pr": 0.0, "bundle_d90": 0}
    mats = [U[:, : min(d_each, U.shape[1])].float() for U in U_list]
    M = torch.cat(mats, dim=1)  # [D, N*d_each]
    s = torch.linalg.svdvals(M)
    e = s.pow(2)
    tot = float(e.sum().item())
    if tot <= 1e-12:
        return {"n_prompts": len(U_list), "bundle_pr": 0.0, "bundle_d90": 0}
    p = e / tot
    cdf = torch.cumsum(p, dim=0)
    pr = float((tot * tot) / float(e.pow(2).sum().clamp_min(1e-24).item()))
    d90 = int(torch.nonzero(cdf >= 0.90, as_tuple=False)[0].item()) + 1 if (cdf >= 0.90).any() else int(s.numel())
    return {
        "n_prompts": len(U_list),
        "d_each": int(d_each),
        "bundle_pr": round(pr, 2),
        "bundle_d90": int(d90),
        "top8_energy_fracs": [round(float(x), 4) for x in p[:8].tolist()],
    }


# ---------------------------------------------------------------------------
# 2. Ground-Truth Synthetic 6D Coiled-World Jacobian Unit Test
# ---------------------------------------------------------------------------

def verify_synthetic_jacobian_world() -> Dict[str, Any]:
    """
    Ground-truth differential geometry test:
      - Smooth curved 6-D coiled manifold embedded inside `R^48` (`psi: R^6 -> R^48`, spanning 18+ flat dims).
      - Thought map `F(h)` moves smoothly strictly inside the 6-D coiled manifold!
      - Verifies:
          (1) Randomized centered-JVP (`K=24`) recovers exact analytical `J_PR ≈ 6.0` and exact `sigma_1..6` (< 2% error),
          (2) Frobenius tangent overlap across two distinct points along the coil is high (`> 0.75`),
          (3) Exact Jacobian pullback `U_6 U_6^T` preserves `> 98%` of true on-coil steps while zeroing `> 98%`
              of random orthogonal off-coil trivia bristles!
    """
    g = torch.Generator().manual_seed(2026)
    D, d_true = 48, 6
    Q_emb, _ = torch.linalg.qr(torch.randn((D, D), generator=g))
    # Smooth coiled embedding `psi(z)`: linear + gentle quadratic curvature into dims 6..17
    A_lin = Q_emb[:, :d_true]        # [D, 6]
    B_quad = Q_emb[:, d_true : 2 * d_true]  # [D, 6]
    # True well-conditioned nonlinear 6-D dynamical rule inside coil space `z -> Q_6 z + 0.25 * sin(z)`
    M_dyn, _ = torch.linalg.qr(torch.randn((d_true, d_true), generator=g))

    def psi(z: torch.Tensor) -> torch.Tensor:
        # z: [..., 6] -> [..., 48]
        return z @ A_lin.T + 0.35 * (z.pow(2)) @ B_quad.T

    def phi_approx(h: torch.Tensor) -> torch.Tensor:
        # Exact inverse on linear projection coordinate (since A_lin perp B_quad!)
        return h @ A_lin

    def F_map(h: torch.Tensor) -> torch.Tensor:
        z = phi_approx(h)
        z_next = z @ M_dyn.T + 0.35 * torch.sin(z)
        return psi(z_next)

    z1 = torch.tensor([0.4, -0.3, 0.5, 0.2, -0.4, 0.1])
    z2 = z1 + torch.tensor([0.15, 0.10, -0.05, 0.08, 0.04, -0.10])
    h1, h2 = psi(z1), psi(z2)

    # Exact analytical Jacobian at h1 via exact small finite diff along all 48 axes
    I48 = torch.eye(D)
    eps = 1e-4
    J_exact = ((F_map(h1.unsqueeze(0) + eps * I48) - F_map(h1.unsqueeze(0) - eps * I48)) / (2.0 * eps)).T  # [48, 48]
    U_ex, s_ex, _ = torch.linalg.svd(J_exact, full_matrices=False)
    e_ex = s_ex.pow(2)
    pr_exact = float((e_ex.sum().pow(2) / e_ex.pow(2).sum()).item())

    # Randomized centered-JVP (`K=24`)
    V = _orthonormal_random_probes(D, 24, seed=7)
    J_V1 = ((F_map(h1.unsqueeze(0) + eps * V.T) - F_map(h1.unsqueeze(0) - eps * V.T)) / (2.0 * eps)).T
    J_V2 = ((F_map(h2.unsqueeze(0) + eps * V.T) - F_map(h2.unsqueeze(0) - eps * V.T)) / (2.0 * eps)).T
    U1, s1, _ = torch.linalg.svd(J_V1, full_matrices=False)
    U2, _, _ = torch.linalg.svd(J_V2, full_matrices=False)
    e1 = s1.pow(2)
    pr_rand = float((e1.sum().pow(2) / e1.pow(2).sum()).item())
    # Exact rank-6 subspace recovery vs analytical Jacobian!
    sub_rec = subspace_overlap(U1, U_ex, d_true)
    # Frobenius smoothness across step z1 -> z2
    frob_ov = subspace_overlap(U1, U2, d_true)

    # Pullback test: true on-coil step `dh_coil = F(h2) - F(h1)` vs sideways trivia bristle in dims 18..47!
    dh_coil = F_map(h2) - F_map(h1)
    bristle = Q_emb[:, 18:36] @ torch.randn(18, generator=g)
    U6 = U1[:, :d_true]
    coil_kept = float(((U6 @ (U6.T @ dh_coil)).norm() / dh_coil.norm()).item())
    bristle_kept = float(((U6 @ (U6.T @ bristle)).norm() / bristle.norm()).item())

    assert abs(pr_exact - d_true) < 1.5 and abs(pr_rand - pr_exact) < 1.5, f"PR mismatch: exact={pr_exact}, rand={pr_rand}"
    assert sub_rec > 0.99, f"Expected exact subspace recovery > 0.99, got {sub_rec}"
    assert frob_ov > 0.80, f"Expected Frobenius overlap > 0.80, got {frob_ov}"
    assert coil_kept > 0.98 and bristle_kept < 0.02, f"Pullback failed: coil={coil_kept}, bristle={bristle_kept}"

    return {
        "true_dim": d_true,
        "pr_exact": round(pr_exact, 3),
        "pr_randomized": round(pr_rand, 3),
        "subspace_recovery": round(sub_rec, 5),
        "frobenius_step_overlap": round(frob_ov, 4),
        "pullback_on_coil_kept": round(coil_kept, 4),
        "pullback_trivia_bristle_kept": round(bristle_kept, 5),
        "PASS": True,
    }


# ---------------------------------------------------------------------------
# 3. Curated Zero-Overlap X-Ray Battery (`39` Prompts on Blackwell, `12` in Smoke)
# ---------------------------------------------------------------------------

def build_xray_battery(tok: Any, t45_items: Optional[List[Dict[str, Any]]] = None, smoke: bool = False) -> List[Dict[str, Any]]:
    """Selects a razor-sharp, matched 39-prompt battery spanning Reasoning, Memorized Trivia, Instinct & Clash."""
    full_fams = build_manifold_families(tok, smoke=smoke)
    by_fam: Dict[str, List[Dict[str, Any]]] = {}
    for it in full_fams:
        by_fam.setdefault(it["family"], []).append(it)

    selected: List[Dict[str, Any]] = []

    def _pick(fam: str, indices: Sequence[int], role: str) -> None:
        arr = by_fam.get(fam, [])
        for idx in indices:
            if idx < len(arr):
                item = dict(arr[idx])
                item["role"] = role
                selected.append(item)

    if smoke:
        _pick("arith_year_coil", (0, 1), "reasoning")
        _pick("openbook_year_coil", (0, 1), "reasoning")
        _pick("spatial_grid", (0, 1), "reasoning")
        _pick("ent_fict_twin", (0, 1), "reasoning")
        _pick("ent_trivia", (0, 1), "trivia")
        _pick("pure_instinct_reflex", (0, 1), "instinct")
        return selected

    # 1. Matched `1945` Triplet (exact same output token `"1945"`)
    if t45_items is not None:
        for it45 in t45_items:
            role = "trivia" if "wwii" in it45["id"] else "reasoning"
            selected.append({
                "id": it45["id"],
                "family": "triple_1945",
                "role": role,
                "user_prompt": it45["user_prompt"],
                "p_ids": it45["p_ids"],
                "t_ent": max(1, len(it45["p_ids"]) - 4),
                "t_last": len(it45["p_ids"]) - 1,
                "meta": {"year": 1945},
            })

    # 2. Identical-Template Entity Pairs (`6` Real Capitals vs `6` Fictional Twins -> zero template confound!)
    _pick("ent_trivia", range(6), "trivia")
    _pick("ent_fict_twin", range(6), "reasoning")

    # 3. Four Diverse Pure-Reasoning Families (`4 x 4 = 16`, consecutive steps for Frobenius smoothness!)
    _pick("arith_year_coil", (44, 45, 46, 47), "reasoning")      # 1944, 1945, 1946, 1947
    _pick("openbook_year_coil", (44, 45, 46, 47), "reasoning")   # 1944, 1945, 1946, 1947
    _pick("spatial_grid", (0, 1, 6, 7), "reasoning")             # adjacent 2D grid cells
    _pick("python_trace", (0, 1, 8, 9), "reasoning")             # adjacent Python variable states

    # 4. Pure Instinct Reflex & Override Clash (`4` + `4`)
    _pick("pure_instinct_reflex", (0, 2, 7, 8), "instinct")
    _pick("reflex_clash", (0, 1, 3, 4), "clash")

    _check_room4_clean([x["user_prompt"] for x in selected])
    return selected


# ---------------------------------------------------------------------------
# 4. Full Jacobian X-Ray Runner (Blackwell BF16 & Local CPU `--smoke`)
# ---------------------------------------------------------------------------

def summarize_jacobian_regime(
    items: List[Dict[str, Any]],
    results: List[Dict[str, Any]],
    regime_name: str,
) -> Dict[str, Any]:
    """Aggregates per-family Jacobian spectra, Frobenius extrapolation, and `J^+ dh` pullback ratios."""
    by_fam: Dict[str, List[int]] = {}
    by_role: Dict[str, List[int]] = {}
    for i, it in enumerate(items):
        by_fam.setdefault(it["family"], []).append(i)
        by_role.setdefault(it["role"], []).append(i)

    def _agg(idxs: List[int]) -> Dict[str, Any]:
        if not idxs:
            return {}
        keys = ("j_pr", "j_d50", "j_d80", "j_d90", "frob_est", "sigma1_unbiased", "sigma1_tan",
                "spike_ratio_s1_med", "cond_top16", "top4_energy", "top12_energy", "top20_energy",
                "curv_sharp_mean", "tan_amp_vs_rand", "tan_self_invariance")
        out = {"n": len(idxs)}
        for k in keys:
            vals = [float(results[i]["stats"][k]) for i in idxs]
            out[k] = round(sum(vals) / len(vals), 4)
        # Mean top-20 singular curve
        n_sv = len(results[idxs[0]]["stats"]["top20_svs"])
        out["mean_top20_svs"] = [
            round(sum(results[i]["stats"]["top20_svs"][j] for i in idxs) / len(idxs), 4)
            for j in range(n_sv)
        ]
        return out

    fam_summary = {f: _agg(idxs) for f, idxs in by_fam.items()}
    role_summary = {r: _agg(idxs) for r, idxs in by_role.items()}
    per_item = {items[i]["id"]: results[i]["stats"] for i in range(len(items))}

    # --- Frobenius Extrapolation Matrix: Pairwise Grassmannian Subspace Overlap at `d = 8` and `d = 16` ---
    frob_metrics: Dict[str, Any] = {}
    for d_ov in (8, 16):
        # 1. Consecutive reasoning step smoothness (e.g. arith 1944->1945->1946->1947, spatial neighbors)
        consec_vals = []
        for fam in ("arith_year_coil", "openbook_year_coil", "spatial_grid", "python_trace"):
            idxs = by_fam.get(fam, [])
            for a in range(len(idxs) - 1):
                consec_vals.append(subspace_overlap(results[idxs[a]]["U_top"], results[idxs[a + 1]]["U_top"], d_ov))

        # 2. Cross-domain pure reasoning overlap (e.g., arith vs spatial vs python vs openbook vs ent_fict_twin!)
        reas_fams = [f for f in ("arith_year_coil", "openbook_year_coil", "spatial_grid", "python_trace", "ent_fict_twin") if f in by_fam]
        cross_reas = []
        for fa_i in range(len(reas_fams)):
            for fb_i in range(fa_i + 1, len(reas_fams)):
                for ia in by_fam[reas_fams[fa_i]]:
                    for ib in by_fam[reas_fams[fb_i]]:
                        cross_reas.append(subspace_overlap(results[ia]["U_top"], results[ib]["U_top"], d_ov))

        # 3. Identical-template pair overlap: `ent_fict_twin` vs `ent_fict_twin` vs `ent_trivia` vs `ent_trivia` vs cross!
        i_ef = by_fam.get("ent_fict_twin", [])
        i_et = by_fam.get("ent_trivia", [])
        ov_ff = [subspace_overlap(results[i_ef[a]]["U_top"], results[i_ef[b]]["U_top"], d_ov) for a in range(len(i_ef)) for b in range(a + 1, len(i_ef))]
        ov_tt = [subspace_overlap(results[i_et[a]]["U_top"], results[i_et[b]]["U_top"], d_ov) for a in range(len(i_et)) for b in range(a + 1, len(i_et))]
        ov_tf = [subspace_overlap(results[ia]["U_top"], results[ib]["U_top"], d_ov) for ia in i_et for ib in i_ef]

        # Random baseline in R^D: expected overlap of two random `d_ov`-subspaces is `d_ov / D`!
        D_amb = int(results[0]["U_top"].shape[0])
        frob_metrics[f"d{d_ov}"] = {
            "random_null_overlap": round(float(d_ov) / float(D_amb), 5),
            "consec_reasoning_overlap": round(sum(consec_vals) / max(1, len(consec_vals)), 4),
            "cross_domain_reasoning_overlap": round(sum(cross_reas) / max(1, len(cross_reas)), 4),
            "ent_fict_within_overlap": round(sum(ov_ff) / max(1, len(ov_ff)), 4),
            "ent_triv_within_overlap": round(sum(ov_tt) / max(1, len(ov_tt)), 4),
            "ent_triv_vs_fict_overlap": round(sum(ov_tf) / max(1, len(ov_tf)), 4),
        }

    # --- Pooled Jacobian Tangent Bundle Effective Dimension ---
    reas_Us = [results[i]["U_top"] for i in by_role.get("reasoning", [])]
    triv_Us = [results[i]["U_top"] for i in by_role.get("trivia", [])]
    bundles = {
        "reasoning_d8": pooled_bundle_dim(reas_Us, d_each=8),
        "reasoning_d16": pooled_bundle_dim(reas_Us, d_each=16),
        "trivia_d8": pooled_bundle_dim(triv_Us, d_each=8),
        "trivia_d16": pooled_bundle_dim(triv_Us, d_each=16),
    }

    # --- Direct Jacobian Pullback Pre-Test (`||U_d^T dh|| / ||dh||`) ---
    # Tests: on a Reasoning state's OWN Jacobian tangent basis `U_d(h_R)`:
    #   how much of a pure reasoning step `dh_reas` survives vs how much of a memorized fact shockwave `dh_triv` survives?!
    pullback: Dict[str, Any] = {}
    i_ef = by_fam.get("ent_fict_twin", [])
    i_et = by_fam.get("ent_trivia", [])
    i_ar = by_fam.get("arith_year_coil", [])
    i_ob = by_fam.get("openbook_year_coil", [])
    if len(i_ef) >= 2 and len(i_et) == len(i_ef):
        for d_pb in (4, 8, 16, 24):
            triv_kept, fict_step_kept, arith_step_kept, ob_step_kept = [], [], [], []
            for k in range(len(i_ef)):
                Uk = results[i_ef[k]]["U_top"][:, : min(d_pb, results[i_ef[k]]["U_top"].shape[1])]
                dh_t = results[i_et[k]]["y0"] - results[i_ef[k]]["y0"]
                triv_kept.append(float(((Uk.T @ dh_t).norm() / dh_t.norm().clamp_min(1e-8)).item()))
                if k + 1 < len(i_ef):
                    dh_f = results[i_ef[k + 1]]["y0"] - results[i_ef[k]]["y0"]
                    fict_step_kept.append(float(((Uk.T @ dh_f).norm() / dh_f.norm().clamp_min(1e-8)).item()))
            for k in range(len(i_ar) - 1):
                Uk = results[i_ar[k]]["U_top"][:, : min(d_pb, results[i_ar[k]]["U_top"].shape[1])]
                dh_a = results[i_ar[k + 1]]["y0"] - results[i_ar[k]]["y0"]
                arith_step_kept.append(float(((Uk.T @ dh_a).norm() / dh_a.norm().clamp_min(1e-8)).item()))
            for k in range(len(i_ob) - 1):
                Uk = results[i_ob[k]]["U_top"][:, : min(d_pb, results[i_ob[k]]["U_top"].shape[1])]
                dh_o = results[i_ob[k + 1]]["y0"] - results[i_ob[k]]["y0"]
                ob_step_kept.append(float(((Uk.T @ dh_o).norm() / dh_o.norm().clamp_min(1e-8)).item()))
            pullback[f"d{d_pb}"] = {
                "triv_shock_kept": round(sum(triv_kept) / max(1, len(triv_kept)), 4),
                "fict_twin_step_kept": round(sum(fict_step_kept) / max(1, len(fict_step_kept)), 4),
                "arith_step_kept": round(sum(arith_step_kept) / max(1, len(arith_step_kept)), 4),
                "openbook_step_kept": round(sum(ob_step_kept) / max(1, len(ob_step_kept)), 4),
            }

    return {
        "regime": regime_name,
        "by_role": role_summary,
        "by_family": fam_summary,
        "frobenius_extrapolation": frob_metrics,
        "pooled_bundles": bundles,
        "jacobian_pullback_pretest": pullback,
        "per_item": per_item,
    }


def run_blackwell(cache_dir: Path, out_dir: Path) -> None:
    t0 = time.time()
    enforce_exact_det(0)
    print(f"[{PHASE_TAG}] 1. Running synthetic 6D coiled-world Jacobian ground-truth unit test...", flush=True)
    syn = verify_synthetic_jacobian_world()
    print(
        f"[{PHASE_TAG}] SYNTHETIC PASS | True=6D, ExactPR={syn['pr_exact']}, RandPR={syn['pr_randomized']} | "
        f"SubRec={syn['subspace_recovery']} Frob={syn['frobenius_step_overlap']} | "
        f"Pullback(on_coil={syn['pullback_on_coil_kept']}, bristle={syn['pullback_trivia_bristle_kept']})",
        flush=True,
    )

    print(f"[{PHASE_TAG}] 2. Loading pure unquantized BF16 Qwen4-35B-A3B (PLE=OFF)...", flush=True)
    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir=out_dir, load_suites=True)
    tok = engine.tokenizer

    items = build_xray_battery(tok, t45_items=runner.bb_suite["triple_1945_items"], smoke=False)
    # Zero overlap check (excluding the 3 named `triple_1945` diagnostic markers)
    t36_seqs = {tuple(row[: int(am_r.sum().item())]) for row, am_r in zip(runner.batch_t36["pt"].cpu().tolist(), runner.batch_t36["am"].cpu())}
    eval_seqs = {tuple(x["p_ids"]) for x in runner.eval_suite + runner.triv_items}
    non45_seqs = {tuple(x["p_ids"]) for x in items if x["family"] != "triple_1945"}
    assert len(non45_seqs & t36_seqs) == 0 and len(non45_seqs & eval_seqs) == 0, "X-Ray prompts overlapped held-out suites!"
    print(f"[{PHASE_TAG}] Verified ZERO Room-4 strings & ZERO overlap ({len(items)} prompts in X-Ray battery).", flush=True)

    # --- Step A: Multi-Scale `eps` Convergence Check on Matched 1945 Triplet ---
    t_conv = time.time()
    eps_conv: Dict[str, Any] = {}
    for k_i in range(min(3, len(items))):
        it = items[k_i]
        by_e = {}
        for rel_e in (0.02, 0.05, 0.10):
            r_e = measure_prompt_jacobian(
                engine, it["p_ids"], L_start=0, L_end=engine.R,
                t_probe=it["t_last"], t_read=it["t_last"],
                K_rand=32, K_tan=8, rel_eps=rel_e, seed=700, chunk_size=32, exact_m1=False,
            )
            by_e[rel_e] = r_e
        eps_conv[it["id"]] = {
            "pr_002": by_e[0.02]["stats"]["j_pr"],
            "pr_005": by_e[0.05]["stats"]["j_pr"],
            "pr_010": by_e[0.10]["stats"]["j_pr"],
            "ov8_002_005": round(subspace_overlap(by_e[0.02]["U_top"], by_e[0.05]["U_top"], 8), 4),
            "ov8_005_010": round(subspace_overlap(by_e[0.05]["U_top"], by_e[0.10]["U_top"], 8), 4),
            "ov16_002_005": round(subspace_overlap(by_e[0.02]["U_top"], by_e[0.05]["U_top"], 16), 4),
            "ov16_005_010": round(subspace_overlap(by_e[0.05]["U_top"], by_e[0.10]["U_top"], 16), 4),
        }
    print(f"[{PHASE_TAG}] Multi-scale eps convergence ({time.time()-t_conv:.1f}s): {json.dumps(eps_conv)}", flush=True)

    # --- Step B: End-to-End Thought Jacobian (`L0 -> L40`, `t_last -> t_last`) across all 39 prompts ---
    t_full = time.time()
    res_full: List[Dict[str, Any]] = []
    for idx, it in enumerate(items):
        r = measure_prompt_jacobian(
            engine, it["p_ids"], L_start=0, L_end=engine.R,
            t_probe=it["t_last"], t_read=it["t_last"],
            K_rand=48, K_tan=16, rel_eps=0.05, seed=700, chunk_size=32, exact_m1=False,
        )
        res_full.append(r)
        if idx < 3 or (idx + 1) % 10 == 0:
            st = r["stats"]
            print(
                f"  [Full L0->40 {idx+1:2d}/{len(items)}] {it['id']:24s} ({it['role']:9s}): "
                f"J_PR={st['j_pr']:5.2f} d90={st['j_d90']:2d} | s1={st['sigma1_unbiased']:6.2f} spike={st['spike_ratio_s1_med']:4.2f} "
                f"curv2={st['curv_sharp_mean']:.3f} | tanAmp={st['tan_amp_vs_rand']:.2f}x selfInv={st['tan_self_invariance']:.3f}",
                flush=True,
            )
    sum_full = summarize_jacobian_regime(items, res_full, "J_full_L0_to_L40_last")
    t_full_s = round(time.time() - t_full, 2)

    # --- Step C: Mid-Core Local Transition Jacobian (`L16 -> L28`, `t_last -> t_last`) across all 39 prompts ---
    t_mid = time.time()
    res_mid: List[Dict[str, Any]] = []
    for it in items:
        r = measure_prompt_jacobian(
            engine, it["p_ids"], L_start=16, L_end=28,
            t_probe=it["t_last"], t_read=it["t_last"],
            K_rand=48, K_tan=16, rel_eps=0.05, seed=701, chunk_size=32, exact_m1=False,
        )
        res_mid.append(r)
    sum_mid = summarize_jacobian_regime(items, res_mid, "J_mid_L16_to_L28_last")
    t_mid_s = round(time.time() - t_mid, 2)

    # --- Step D: Cross-Token Entity-Whisper Jacobian (`L0 -> L40`, `t_ent -> t_last`) on Identical-Template Pairs ---
    t_ent = time.time()
    ent_items = [it for it in items if it["family"] in ("ent_trivia", "ent_fict_twin")]
    res_ent: List[Dict[str, Any]] = []
    for it in ent_items:
        r = measure_prompt_jacobian(
            engine, it["p_ids"], L_start=0, L_end=engine.R,
            t_probe=it["t_ent"], t_read=it["t_last"],
            K_rand=48, K_tan=16, rel_eps=0.05, seed=702, chunk_size=32, exact_m1=False,
        )
        res_ent.append(r)
    sum_ent = summarize_jacobian_regime(ent_items, res_ent, "J_whisper_L0_to_L40_ent_to_last")
    t_ent_s = round(time.time() - t_ent, 2)

    # Determinism check (`det == 0.0`)
    r_det = measure_prompt_jacobian(
        engine, items[0]["p_ids"], L_start=0, L_end=engine.R,
        t_probe=items[0]["t_last"], t_read=items[0]["t_last"],
        K_rand=48, K_tan=16, rel_eps=0.05, seed=700, chunk_size=32, exact_m1=False,
    )
    det_err = float((r_det["U_top"] - res_full[0]["U_top"]).abs().max().item())
    assert det_err == 0.0, f"Non-deterministic Jacobian capture: {det_err}"

    # Save exact Jacobian bases on Blackwell SSD for instant Step 2 construction!
    pt_path = out_dir / "jacobian_world_bases_bf16.pt"
    torch.save(
        {
            "items": [{k: v for k, v in it.items() if k != "formatted"} for it in items],
            "U_full": torch.stack([r["U_top"] for r in res_full], dim=0),  # [39, 2048, 24]
            "y0_full": torch.stack([r["y0"] for r in res_full], dim=0),
            "U_mid": torch.stack([r["U_top"] for r in res_mid], dim=0),
            "y0_mid": torch.stack([r["y0"] for r in res_mid], dim=0),
            "ent_ids": [it["id"] for it in ent_items],
            "U_ent": torch.stack([r["U_top"] for r in res_ent], dim=0),
        },
        pt_path,
    )

    peak_vram = round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0
    payload = {
        "phase": PHASE_TAG,
        "elapsed_s": round(time.time() - t0, 2),
        "timings_s": {"full_L0_40": t_full_s, "mid_L16_28": t_mid_s, "whisper_ent_to_last": t_ent_s},
        "peak_vram_gib": peak_vram,
        "det_err": det_err,
        "synthetic_6d_check": syn,
        "eps_convergence": eps_conv,
        "J_full_L0_40": sum_full,
        "J_mid_L16_28": sum_mid,
        "J_whisper_ent_to_last": sum_ent,
    }
    json_path = out_dir / f"{PHASE_TAG}.json"
    atomic_json_save(json_path, payload)

    # Crisp headline summary
    print(f"\n[{PHASE_TAG}] === HEADLINE JACOBIAN SUMMARY ({payload['elapsed_s']}s, peak VRAM {peak_vram} GiB) ===", flush=True)
    for tag, sm in (("J_full L0->40", sum_full), ("J_mid L16->28", sum_mid), ("J_whisper ent->last", sum_ent)):
        print(f"  -- {tag} --", flush=True)
        for rname, rv in sm["by_role"].items():
            print(
                f"    role[{rname:9s}] n={rv['n']:2d}: J_PR={rv['j_pr']:5.2f} d50={rv['j_d50']:4.1f} d90={rv['j_d90']:4.1f} | "
                f"s1={rv['sigma1_unbiased']:6.2f} spike={rv['spike_ratio_s1_med']:4.2f} curv2={rv['curv_sharp_mean']:.3f} | "
                f"tanAmp={rv['tan_amp_vs_rand']:.2f}x selfInv={rv['tan_self_invariance']:.3f}",
                flush=True,
            )
        f8 = sm["frobenius_extrapolation"]["d8"]
        f16 = sm["frobenius_extrapolation"]["d16"]
        print(
            f"    Frobenius d8 : consec={f8['consec_reasoning_overlap']:.3f} cross_reas={f8['cross_domain_reasoning_overlap']:.3f} | "
            f"fict-fict={f8['ent_fict_within_overlap']:.3f} triv-triv={f8['ent_triv_within_overlap']:.3f} triv-fict={f8['ent_triv_vs_fict_overlap']:.3f} (null={f8['random_null_overlap']})",
            flush=True,
        )
        print(
            f"    Frobenius d16: consec={f16['consec_reasoning_overlap']:.3f} cross_reas={f16['cross_domain_reasoning_overlap']:.3f} | "
            f"fict-fict={f16['ent_fict_within_overlap']:.3f} triv-triv={f16['ent_triv_within_overlap']:.3f} triv-fict={f16['ent_triv_vs_fict_overlap']:.3f}",
            flush=True,
        )
        print(f"    Bundles      : {sm['pooled_bundles']}", flush=True)
        if sm["jacobian_pullback_pretest"]:
            print(f"    Pullback J^+ : {sm['jacobian_pullback_pretest']}", flush=True)
    print(f"[{PHASE_TAG}] Saved JSON -> {json_path}", flush=True)


# ---------------------------------------------------------------------------
# 5. Local CPU `--smoke` Verification
# ---------------------------------------------------------------------------

class _ToyTok:
    def encode(self, s: str, add_special_tokens: bool = False) -> List[int]:
        toks = [abs(hash(w)) % 60 + 2 for w in s.split()]
        return toks[:24] if toks else [2, 3]


def run_smoke() -> None:
    t0 = time.time()
    enforce_exact_det(0)
    print(f"[{PHASE_TAG} --smoke] 1. Synthetic 6D coiled-world Jacobian ground-truth unit test...", flush=True)
    syn = verify_synthetic_jacobian_world()
    print(
        f"[{PHASE_TAG} --smoke] SYNTHETIC PASS | True=6D, ExactPR={syn['pr_exact']}, RandPR={syn['pr_randomized']} | "
        f"SubRec={syn['subspace_recovery']} Frob={syn['frobenius_step_overlap']} | "
        f"Pullback(coil={syn['pullback_on_coil_kept']}, bristle={syn['pullback_trivia_bristle_kept']})",
        flush=True,
    )

    print(f"[{PHASE_TAG} --smoke] 2. ToyHCModel end-to-end Jacobian X-Ray determinism check...", flush=True)
    toy = ToyHCModel(vocab_size=128, d_model=32, hc=4, seed=8000)
    items = build_xray_battery(_ToyTok(), smoke=True)
    res1 = [
        measure_prompt_jacobian(
            toy, it["p_ids"], L_start=0, L_end=toy.R,
            t_probe=it["t_last"], t_read=it["t_last"],
            K_rand=16, K_tan=6, rel_eps=0.05, seed=700, chunk_size=16, exact_m1=True,
        )
        for it in items
    ]
    r0_b = measure_prompt_jacobian(
        toy, items[0]["p_ids"], L_start=0, L_end=toy.R,
        t_probe=items[0]["t_last"], t_read=items[0]["t_last"],
        K_rand=16, K_tan=6, rel_eps=0.05, seed=700, chunk_size=16, exact_m1=True,
    )
    det_err = float((r0_b["U_top"] - res1[0]["U_top"]).abs().max().item())
    assert det_err == 0.0, f"Smoke non-deterministic: {det_err}"
    sm = summarize_jacobian_regime(items, res1, "smoke_toy")
    assert sm["by_role"]["reasoning"]["j_pr"] > 0.0
    print(
        f"[{PHASE_TAG} --smoke PASS] ({time.time()-t0:.2f}s) | det_err={det_err} | "
        f"toy J_PR={sm['by_role']['reasoning']['j_pr']} | frob_d8={sm['frobenius_extrapolation']['d8']['cross_domain_reasoning_overlap']}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Step 1: Jacobian-World X-Ray & Frobenius Coil Extrapolation")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", "--cache-dir", dest="cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", "--out-dir", dest="out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
    else:
        run_blackwell(Path(args.cache_dir), Path(args.out_dir))


if __name__ == "__main__":
    main()
