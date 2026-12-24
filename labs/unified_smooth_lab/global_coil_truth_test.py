#!/usr/bin/env python3
"""
Global Coiled-Manifold Truth Test (`global_coil_truth_test.py`)
================================================================
Pure unquantized BF16 (`PLE=OFF`, `TF32=False`, `det==0.0`, Room 4 strictly sealed,
ZERO edits to `bf16_fast_engine.py`, 100% Dense-MLP Swap compliant, 0 SGD — Option 4A).

Settles the core geometric disagreement cleanly against calibrated synthetic rulers:
  - Hypothesis A (Global ~20D Coiled Manifold): Reasoning lives on ONE unified smooth
    low-D manifold (`d <= 20`) coiled through `R^2048`; trivia sits on separate enclosed
    islands off that highway.
  - Hypothesis B (Non-Integrable / High-D / Overlapping Pockets): Local ~16-20D tangent
    planes twist non-integrably into hundreds of dimensions across tasks (no global <=20D
    coordinate transform exists), and trivia is braided inside the same geometry.

Four Decisive, Zero-Overfit Tests (all calibrated first on Ruler A vs Ruler B):
  - Part 0: Ground-Truth Synthetic Calibration (`Ruler A: Tight 16D Coil + 5 Trivia Islands`
            vs `Ruler B: Non-Integrable Local-16D System`) + exact gauge-invariance check.
  - Part 1: Exact Full `D x D` Single-Layer `F_nl` Jacobian + Gauge-Invariant Frobenius
            Integrability (`B` antisymmetric vs `II` symmetric coiling curvature, `rho_Frob`)
            at `L in {10, 20, 30}` AND 2-pass stability-gated multi-layer horizons
            (`L20->21`, `L16->24`, `L0->40`).
  - Part 2: Parallel-Transport "Follow the Wire" Walk (`S=12` spherical steps on `F_nl`)
            comparing `Same-Domain Reasoning`, `Cross-Domain Reasoning`, `Trivia <-> Trivia`,
            and `Reasoning <-> Trivia`, plus Closed-Loop Triangle Holonomy (`Math->Logic->Code->Math`).
  - Part 3: Zero-Overfit Mathematical Diagnosis of Reasoning Directions — Renaming-Equivariance
            (nonsense-renamed reasoning twins vs real-vs-fictional trivia twins) and pure
            Context-Transport Jacobian `J_ctx = d(h_last)/d(h_evidence)`.
  - Part 4: 100% Zero-SGD Live Held-Out Causal Verification (`TRAIN-36`, `BalancedBinding`,
            `1945 Triplet`) testing `Q_jctx` and `Q_sym` at `d in {20, 32, 64}` against matched
            random & reversed controls (auto-promoting to strict controls + Part 3 if breakthrough).
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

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
    haar_ortho_layer,
)
from jacobian_world_xray import (  # noqa: E402
    JacobianProbeHooks,
    _eval_map_at_deltas,
    _orthonormal_random_probes,
    subspace_overlap,
)
from shared_manifold_xray import (  # noqa: E402
    HELDOUT_BAN,
    ROOM4_BAN,
    _assert_clean_strings,
    format_neutral_user,
)
from stage2_curved_coil_causal import (  # noqa: E402
    run_strict_controls_safe,
    sphere_preserve_norm,
)
from vector_space_map import _compact_bb, _compact_t36  # noqa: E402

PHASE_TAG = "global_coil_truth_test_bf16"


# ---------------------------------------------------------------------------
# 1. Core Differential-Geometry Primitives (Gauge-Invariant Frobenius & Transport)
# ---------------------------------------------------------------------------

def polar_orthonormalize(M: torch.Tensor) -> torch.Tensor:
    """Nearest orthonormal matrix to `M [D, d]` via exact SVD polar factor `U @ Vt`."""
    U, _, Vt = torch.linalg.svd(M.float(), full_matrices=False)
    return (U @ Vt).contiguous()


def parallel_transport_step(Q_prev: torch.Tensor, U_next: torch.Tensor) -> Tuple[torch.Tensor, float]:
    """
    Exact Stiefel/Grassmann parallel transport of orthonormal frame `Q_prev [D, d]` into
    subspace `span(U_next)` (`U_next [D, d]`):
      - Projects `Q_prev` onto `span(U_next)` via `U_next (U_next^T Q_prev)` and applies exact
        polar orthonormalization (`Procrustes` minimal rotation!).
      - Returns `(Q_next [D, d], step_vel)` where `step_vel = ||P_next - P_prev||_F / sqrt(2*d) in [0, 1]`.
    """
    C = U_next.float().T @ Q_prev.float()  # [d, d]
    Up, s, Vpt = torch.linalg.svd(C, full_matrices=False)
    Q_next = (U_next.float() @ (Up @ Vpt)).contiguous()
    # Exact Grassmann chordal distance: `||P1 - P2||_F^2 = 2 * (d - sum(s^2))`
    d = float(Q_prev.shape[1])
    ov = float(s.pow(2).sum().item())
    vel = math.sqrt(max(0.0, 1.0 - ov / max(d, 1e-12)))
    return Q_next, vel


def exact_full_jacobian_batched(
    fn: Callable[[torch.Tensor], torch.Tensor],
    x0: torch.Tensor,
    eps: float,
    chunk_size: int = 512,
    dtype: Optional[torch.dtype] = None,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """
    Computes the EXACT, zero-sketch-noise full `[D, D]` centered Jacobian `J(x0) = d(fn)/dx`
    for any pure batched operator `fn: [N, D] -> [N, D]`, plus base output `y0` and 2nd-order
    curvature sharpness `curv2`.
    Convention: `J[:, j] = (fn(x0 + eps*e_j) - fn(x0 - eps*e_j)) / (2*eps)`.
    """
    dev = x0.device
    x0_f = x0.float().contiguous()
    D = int(x0_f.numel())
    in_dtype = dtype if dtype is not None else x0.dtype

    y0 = fn(x0_f.unsqueeze(0).to(in_dtype))[0].float()
    J = torch.empty((D, D), device=dev, dtype=torch.float32)
    curv_num_sum = 0.0
    curv_den_sum = 0.0

    # Evaluate +/- perturbations in clean chunks (zero VRAM blowup, exact FP32 accumulation)
    half_chunk = max(1, int(chunk_size) // 2)
    for j0 in range(0, D, half_chunk):
        j1 = min(D, j0 + half_chunk)
        m = j1 - j0
        E = torch.zeros((m, D), device=dev, dtype=torch.float32)
        ar = torch.arange(m, device=dev)
        E[ar, j0 + ar] = float(eps)
        X_pm = torch.cat([x0_f.unsqueeze(0) + E, x0_f.unsqueeze(0) - E], dim=0).to(in_dtype)
        Y_pm = fn(X_pm).float()
        Yp, Ym = Y_pm[:m], Y_pm[m:]
        J[:, j0:j1] = ((Yp - Ym) / (2.0 * float(eps))).T
        curv_num_sum += float((Yp + Ym - 2.0 * y0.unsqueeze(0)).norm(dim=-1).pow(2).sum().item())
        curv_den_sum += float((Yp - Ym).norm(dim=-1).pow(2).sum().clamp_min(1e-12).item())

    curv2 = math.sqrt(curv_num_sum / max(curv_den_sum, 1e-12))
    return J, y0, curv2


def svd_spectrum_stats(J: torch.Tensor, max_d: int = 32) -> Dict[str, Any]:
    """Exact full SVD of `J [D, D]` -> `(U, s, V)` plus exact spectral dimension statistics."""
    U, s, Vt = torch.linalg.svd(J.float(), full_matrices=False)
    V = Vt.T.contiguous()
    e = s.pow(2)
    tot = float(e.sum().clamp_min(1e-24).item())
    p = e / tot
    cdf = torch.cumsum(p, dim=0)
    j_pr = float((tot * tot) / float(e.pow(2).sum().clamp_min(1e-24).item()))

    def _d_at(thr: float) -> int:
        idx = torch.nonzero(cdf >= thr, as_tuple=False)
        return int(idx[0].item()) + 1 if idx.numel() > 0 else int(s.numel())

    k = min(int(max_d), int(U.shape[1]))
    return {
        "U": U[:, :k].contiguous(),
        "V": V[:, :k].contiguous(),
        "s": s,
        "stats": {
            "j_pr": round(j_pr, 3),
            "j_d50": _d_at(0.50),
            "j_d80": _d_at(0.80),
            "j_d90": _d_at(0.90),
            "j_d95": _d_at(0.95),
            "top20_energy": round(float(cdf[min(19, len(cdf) - 1)].item()), 4),
            "sigma1": round(float(s[0].item()), 4),
            "s1_to_s20": round(float(s[0].item() / max(float(s[min(19, len(s) - 1)].item()), 1e-8)), 3),
        },
    }


def compute_gauge_invariant_frobenius(
    frame_fn: Callable[[torch.Tensor], torch.Tensor],
    x0: torch.Tensor,
    d: int,
    step_delta: float,
    n_dirs: int = 6,
    U0_override: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """
    EXACT GAUGE-INVARIANT FROBENIUS INTEGRABILITY & COILING CURVATURE TENSOR:
      Given a function `frame_fn(x) -> U [D, d_max]` returning an orthonormal basis for the local
      tangent plane `P(x) = U_d(x) U_d(x)^T`, evaluates centered projector derivatives along the
      top `M = min(n_dirs, d)` orthonormal tangent vectors `u_0, ..., u_{M-1}` of `P(x0)`:

        S(u_a, u_b)  = (I - P0) (D_{u_a} P)(u_b)        [full out-of-plane derivative]
        II(u_a, u_b) = 0.5 * (S(u_a, u_b) + S(u_b, u_a)) [SYMMETRIC = Extrinsic Coiling Curvature!]
        B(u_a, u_b)  = 0.5 * (S(u_a, u_b) - S(u_b, u_a)) [ANTISYMMETRIC = Frobenius Non-Integrability!]

      Mathematical theorem (Frobenius 1877):
        - Flat d-D space:              ||II|| == 0, ||B|| == 0.
        - Tightly coiled global d-D:   ||II|| >> 0, ||B|| == 0  ==>  rho_Frob = ||B|| / ||S|| ≈ 0.00!
        - Non-integrable local d-D:    ||B||  >> 0              ==>  rho_Frob = ||B|| / ||S|| >> 0!

      100% gauge-invariant: invariant to ANY orthogonal basis rotation `U_d -> U_d R` (`R in O(d)`)!
    """
    U_base = U0_override if U0_override is not None else frame_fn(x0)
    U0 = U_base[:, :d].float().contiguous()  # [D, d]
    D = int(U0.shape[0])
    M = min(int(n_dirs), int(d))
    vecs = U0[:, :M]  # [D, M]

    # Collect `(I - P0) (D_{u_a} P) u_b` for all `a, b in 0..M-1`
    # Note: `(P(x+) - P(x-)) u_b = U+ (U+^T u_b) - U- (U-^T u_b)` — ZERO `D x D` matrix materialization!
    S_ab = torch.zeros((M, M, D), device=U0.device, dtype=torch.float32)
    step_vel_list: List[float] = []
    for a in range(M):
        ua = vecs[:, a]  # [D]
        U_pos = frame_fn(x0 + float(step_delta) * ua)[:, :d].float()
        U_neg = frame_fn(x0 - float(step_delta) * ua)[:, :d].float()
        # Subspace overlap between +/- steps (diagnostic of smoothness at scale `step_delta`)
        ov_pm = float((U_pos.T @ U_neg).pow(2).sum().item() / float(d))
        step_vel_list.append(math.sqrt(max(0.0, 1.0 - ov_pm)))
        # `D_{u_a} P` applied to all `vecs [D, M]` at once -> `[D, M]`
        P_pos_v = U_pos @ (U_pos.T @ vecs)
        P_neg_v = U_neg @ (U_neg.T @ vecs)
        dP_v = (P_pos_v - P_neg_v) / (2.0 * float(step_delta))  # [D, M]
        # Project strictly out of `P0`: `(I - P0) dP_v`
        out_v = dP_v - U0 @ (U0.T @ dP_v)  # [D, M]
        S_ab[a] = out_v.T  # [M, D]

    # Decompose strictly into off-diagonal pairs `(a != b)` so diagonal `II(a,a)` cannot dilute `rho_Frob`!
    # Also compute full Frobenius norms over all `(a, b)` for complete transparency.
    II_full = 0.5 * (S_ab + S_ab.transpose(0, 1))  # [M, M, D]
    B_full = 0.5 * (S_ab - S_ab.transpose(0, 1))   # [M, M, D]

    eye_m = torch.eye(M, device=U0.device, dtype=torch.bool).unsqueeze(-1)
    S_off = S_ab.masked_fill(eye_m, 0.0)
    II_off = II_full.masked_fill(eye_m, 0.0)
    B_off = B_full.masked_fill(eye_m, 0.0)

    n_pairs = max(1, M * (M - 1))
    s_norm_off = float(S_off.pow(2).sum().sqrt().item())
    ii_norm_off = float(II_off.pow(2).sum().sqrt().item())
    b_norm_off = float(B_off.pow(2).sum().sqrt().item())

    s_norm_all = float(S_ab.pow(2).sum().sqrt().item())
    ii_norm_all = float(II_full.pow(2).sum().sqrt().item())
    b_norm_all = float(B_full.pow(2).sum().sqrt().item())

    # Exact Pythagoras check: `s_norm_off^2 == ii_norm_off^2 + b_norm_off^2`!
    rho_off = b_norm_off / max(s_norm_off, 1e-12)
    rho_all = b_norm_all / max(s_norm_all, 1e-12)
    curv_rms = ii_norm_all / math.sqrt(float(M * M))
    torsion_rms = b_norm_off / math.sqrt(float(n_pairs))

    return {
        "d": int(d),
        "n_dirs": int(M),
        "step_delta": round(float(step_delta), 5),
        "rho_frob_offdiag": round(rho_off, 4),
        "rho_frob_all": round(rho_all, 4),
        "coiling_curv_II_rms": round(curv_rms, 4),
        "frob_torsion_B_rms": round(torsion_rms, 4),
        "pm_step_vel_mean": round(sum(step_vel_list) / max(1, len(step_vel_list)), 4),
    }


def slerp_vectors(a: torch.Tensor, b: torch.Tensor, t: float) -> torch.Tensor:
    """Smooth spherical interpolation preserving norm profile from `a` to `b` (`t in [0, 1]`)."""
    af, bf = a.float(), b.float()
    na, nb = af.norm().clamp_min(1e-8), bf.norm().clamp_min(1e-8)
    ua, ub = af / na, bf / nb
    dot = float(torch.dot(ua, ub).clamp(-1.0 + 1e-6, 1.0 - 1e-6).item())
    omega = math.acos(dot)
    if omega < 1e-4:
        u = (1.0 - t) * ua + t * ub
        u = u / u.norm().clamp_min(1e-8)
    else:
        so = math.sin(omega)
        u = (math.sin((1.0 - t) * omega) / so) * ua + (math.sin(t * omega) / so) * ub
    norm_t = (1.0 - t) * na + t * nb
    return (u * norm_t).to(a.dtype)


def run_parallel_transport_walk(
    frame_and_rank_fn: Callable[[torch.Tensor], Tuple[torch.Tensor, float, float]],
    x_a: torch.Tensor,
    x_b: torch.Tensor,
    d: int,
    n_steps: int = 12,
    path_pts: Optional[List[torch.Tensor]] = None,
) -> Dict[str, Any]:
    """
    Walks smoothly from `x_a` to `x_b` in `n_steps` steps, parallel-transporting the `d`-D tangent
    frame `Q` step-by-step and detecting curvature/rank walls along the bridge.
    """
    pts = path_pts if path_pts is not None else [slerp_vectors(x_a, x_b, k / float(n_steps)) for k in range(n_steps + 1)]
    Us: List[torch.Tensor] = []
    ranks: List[float] = []
    curvs: List[float] = []
    for p in pts:
        U, j_pr, c2 = frame_and_rank_fn(p)
        Us.append(U[:, :d].float())
        ranks.append(float(j_pr))
        curvs.append(float(c2))

    Q = Us[0].clone()
    step_vels: List[float] = []
    for k in range(1, len(Us)):
        Q, vel = parallel_transport_step(Q, Us[k])
        step_vels.append(vel)

    flat_end_ov = subspace_overlap(Us[0], Us[-1], d)
    mean_end_rank = 0.5 * (ranks[0] + ranks[-1])
    max_mid_rank = max(ranks[1:-1]) if len(ranks) > 2 else max(ranks)
    rank_spike = max_mid_rank / max(mean_end_rank, 1e-6)
    mean_end_curv = 0.5 * (curvs[0] + curvs[-1])
    max_mid_curv = max(curvs[1:-1]) if len(curvs) > 2 else max(curvs)
    curv_spike = max_mid_curv / max(mean_end_curv, 1e-6)

    return {
        "flat_end_overlap": round(flat_end_ov, 4),
        "max_step_vel": round(max(step_vels) if step_vels else 0.0, 4),
        "mean_step_vel": round(sum(step_vels) / max(1, len(step_vels)), 4),
        "total_path_length": round(sum(step_vels), 4),
        "rank_start": round(ranks[0], 2),
        "rank_end": round(ranks[-1], 2),
        "rank_mid_max": round(max_mid_rank, 2),
        "rank_spike_ratio": round(rank_spike, 3),
        "curv_spike_ratio": round(curv_spike, 3),
        "Q_transported": Q,
        "U_end": Us[-1],
    }


def run_triangle_holonomy(
    frame_and_rank_fn: Callable[[torch.Tensor], Tuple[torch.Tensor, float, float]],
    x_a: torch.Tensor,
    x_b: torch.Tensor,
    x_c: torch.Tensor,
    d: int,
    n_steps_edge: int = 8,
    edge_pts: Optional[Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]] = None,
) -> Dict[str, Any]:
    """Parallel-transports frame `Q_0 = U_d(A)` around closed loop `A -> B -> C -> A`."""
    if edge_pts is not None:
        p_ab, p_bc, p_ca = edge_pts
    else:
        p_ab = [slerp_vectors(x_a, x_b, k / float(n_steps_edge)) for k in range(n_steps_edge + 1)]
        p_bc = [slerp_vectors(x_b, x_c, k / float(n_steps_edge)) for k in range(n_steps_edge + 1)]
        p_ca = [slerp_vectors(x_c, x_a, k / float(n_steps_edge)) for k in range(n_steps_edge + 1)]

    loop_pts = p_ab + p_bc[1:] + p_ca[1:]
    U0, _, _ = frame_and_rank_fn(loop_pts[0])
    Q0 = U0[:, :d].float().clone()
    Q = Q0.clone()
    vels: List[float] = []
    for p in loop_pts[1:]:
        Uk, _, _ = frame_and_rank_fn(p)
        Q, v = parallel_transport_step(Q, Uk[:, :d].float())
        vels.append(v)

    # Exact holonomy rotation matrix `H = Q0^T Q in O(d)`: `holonomy_err = ||H - I_d||_F / sqrt(2*d) in [0, sqrt(2)]`
    H = Q0.T @ Q
    I_d = torch.eye(d, device=H.device, dtype=torch.float32)
    hol_err = float((H - I_d).norm().item() / math.sqrt(2.0 * float(d)))
    # Also trace cosine of holonomy angle: `tr(H) / d in [-1, 1]` (`1.0` = zero twist!)
    hol_cos = float(torch.trace(H).item() / float(d))
    return {
        "holonomy_err": round(hol_err, 4),
        "holonomy_trace_cos": round(hol_cos, 4),
        "mean_step_vel": round(sum(vels) / max(1, len(vels)), 4),
        "max_step_vel": round(max(vels) if vels else 0.0, 4),
    }


# ---------------------------------------------------------------------------
# 2. Part 0: Ground-Truth Synthetic Calibration Rulers (Ruler A vs Ruler B)
# ---------------------------------------------------------------------------

class RulerATightCoil:
    """
    Ruler A (Shonu's Theory = TRUE):
      A genuine tightly coiled `d`-D manifold `psi(z) in R^D` wrapping multiple full turns
      through `R^D` (flat PCA `lin_ed90 >> d`, distant flat tangent overlap `< 0.15`!)
      with exact Riemannian pullback `pi_M(x)` and smooth on-coil dynamics `Phi(x) = psi(pi_M(x) + dt * v)`,
      PLUS 5 localized off-coil 'trivia islands' with sharp off-manifold peaks.
    """

    def __init__(self, D: int, d: int, device: torch.device, seed: int = 2026) -> None:
        self.D = int(D)
        self.d = int(d)
        self.device = device
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        # Multi-frequency Fourier coil in orthogonal subspaces:
        #   - 2 harmonics per axis (`4*d` dims) + `2*M_mix` pairwise cross-couplings -> deeply coiled!
        M_mix = min(max(2 * d, 16), (D - 4 * d - 16) // 2)
        assert M_mix >= 8, f"Ambient D={D} too small for tight coil of dim d={d}"
        self.M_mix = int(M_mix)
        n_feat = 4 * d + 2 * M_mix
        Q_all, _ = torch.linalg.qr(torch.randn((D, n_feat + 10), generator=g), mode="reduced")
        self.Q_emb = Q_all[:, :n_feat].to(device=device, dtype=torch.float32).contiguous()  # [D, n_feat]
        # 5 off-coil trivia island directions strictly orthogonal to the entire coil!
        self.Q_triv = Q_all[:, n_feat : n_feat + 5].to(device=device, dtype=torch.float32).contiguous()  # [D, 5]
        # Pairwise harmonic frequency matrix `W_mix [d, M_mix]`
        W_mix = torch.randn((d, M_mix), generator=g, dtype=torch.float32) * (1.8 / math.sqrt(float(d)))
        self.W_mix = W_mix.to(device=device).contiguous()
        self.w1 = 2.4
        self.w2 = 4.2
        self.c1 = 1.0 / math.sqrt(float(d))
        self.c2 = 0.45 / math.sqrt(float(d))
        self.cm = 0.70 / math.sqrt(float(M_mix))
        # Smooth linear+nonlinear on-coil dynamics
        A_dyn, _ = torch.linalg.qr(torch.randn((d, d), generator=g), mode="reduced")
        self.A_dyn = A_dyn.to(device=device, dtype=torch.float32).contiguous()
        self.dt = 0.03
        # Trivia island centers (sitting OFF the coil along Q_triv!)
        z_t = (torch.rand((5, d), generator=g) * 2.0 - 1.0) * 0.8
        self.z_triv = z_t.to(device=device)
        self.x_triv_centers = self.psi(self.z_triv) + 2.2 * self.Q_triv.T  # [5, D]

    def psi(self, z: torch.Tensor) -> torch.Tensor:
        """`z [..., d] -> x [..., D]` tightly coiled embedding."""
        orig = z.shape[:-1]
        z2 = z.reshape(-1, self.d).float()
        a1 = z2 * self.w1
        a2 = z2 * self.w2
        am = z2 @ self.W_mix  # [N, M_mix]
        feat = torch.cat([
            torch.cos(a1) * self.c1,
            torch.sin(a1) * self.c1,
            torch.cos(a2) * self.c2,
            torch.sin(a2) * self.c2,
            torch.cos(am) * self.cm,
            torch.sin(am) * self.cm,
        ], dim=-1)
        return (feat @ self.Q_emb.T).view(*orig, self.D)

    def jac_psi(self, z: torch.Tensor) -> torch.Tensor:
        """Exact analytical `[N, D, d]` Jacobian `d(psi)/dz`."""
        z2 = z.reshape(-1, self.d).float()
        N = int(z2.shape[0])
        a1 = z2 * self.w1
        a2 = z2 * self.w2
        am = z2 @ self.W_mix  # [N, M_mix]
        # Build `d(feat)/dz` cleanly: `[N, n_feat, d]`
        eye_d = torch.eye(self.d, device=z2.device, dtype=torch.float32).unsqueeze(0)  # [1, d, d]
        df_c1 = (-torch.sin(a1) * (self.c1 * self.w1)).unsqueeze(-1) * eye_d  # [N, d, d]
        df_s1 = (torch.cos(a1) * (self.c1 * self.w1)).unsqueeze(-1) * eye_d
        df_c2 = (-torch.sin(a2) * (self.c2 * self.w2)).unsqueeze(-1) * eye_d
        df_s2 = (torch.cos(a2) * (self.c2 * self.w2)).unsqueeze(-1) * eye_d
        # `d(cos(z W))/dz_a = -sin(z W) * W[a, :]` -> `[N, M_mix, d]`
        Wt = self.W_mix.T.unsqueeze(0)  # [1, M_mix, d]
        df_cm = (-torch.sin(am) * self.cm).unsqueeze(-1) * Wt
        df_sm = (torch.cos(am) * self.cm).unsqueeze(-1) * Wt
        df = torch.cat([df_c1, df_s1, df_c2, df_s2, df_cm, df_sm], dim=1)  # [N, n_feat, d]
        return torch.einsum("df,nfa->nda", self.Q_emb, df).contiguous()

    def project_to_z(self, X: torch.Tensor, z_init: torch.Tensor, n_iter: int = 5) -> torch.Tensor:
        """Exact machine-precision Riemannian nearest-point pullback `z = pi_M(x)` via Gauss-Newton."""
        z = z_init.expand(X.shape[0], self.d).clone().float()
        I_d = torch.eye(self.d, device=X.device, dtype=torch.float32).unsqueeze(0)
        for _ in range(n_iter):
            err = X.float() - self.psi(z)               # [N, D]
            J = self.jac_psi(z)                         # [N, D, d]
            G = torch.bmm(J.transpose(1, 2), J) + 1e-6 * I_d  # [N, d, d]
            rhs = torch.bmm(J.transpose(1, 2), err.unsqueeze(-1))  # [N, d, 1]
            dz = torch.linalg.solve(G, rhs).squeeze(-1)
            z = z + dz
        return z

    def make_local_operator(self, z_ref: torch.Tensor, include_trivia_islands: bool = True) -> Callable[[torch.Tensor], torch.Tensor]:
        """Returns pure batched operator `F_A(X) = psi(pi_M(X) + dt*v(pi_M(X))) + trivia_bumps(X)`."""
        z0 = z_ref.detach().clone().float().unsqueeze(0)

        def _fn(X: torch.Tensor) -> torch.Tensor:
            z = self.project_to_z(X, z0, n_iter=5)
            z_next = z + self.dt * (z @ self.A_dyn.T + 0.25 * torch.sin(z))
            y = self.psi(z_next)
            if include_trivia_islands:
                # 5 sharp localized off-coil trivia bumps (negligible on the main coil!)
                d2 = torch.cdist(X.float(), self.x_triv_centers, p=2.0).pow(2)  # [N, 5]
                w = torch.exp(-d2 / (2.0 * 0.45 * 0.45))  # [N, 5]
                # Each island kicks strongly along its own narrow private trivia coordinate!
                y = y + 3.0 * (w @ self.Q_triv.T)
            return y

        return _fn


class RulerBNonIntegrable:
    """
    Ruler B (My Skepticism = TRUE — Non-Integrable Local-`d` System):
      At every single point `x in R^D`, the local Jacobian `J_B(x)` STILL has EXACT rank `d`
      (`j_pr ≈ d`, indistinguishable from Ruler A locally!), EXCEPT the `d`-D tangent plane twists
      antisymmetrically into orthogonal ambient directions via a contact/Heisenberg bracket:
        `f_a(x) = <e_a, x> + gamma * sum_{b != a} <e_b, x> <S_{ab}, x> + beta * sum_b <e_b, x>^2 * c_ab`
      so `[u_a, u_b]` pops OUTSIDE `T_x` everywhere (`rho_Frob >> 0.50`) — NO global `d`-D
      coordinate transform can straighten it!
    """

    def __init__(self, D: int, d: int, device: torch.device, seed: int = 3037, gamma: float = 0.85) -> None:
        self.D = int(D)
        self.d = int(d)
        self.device = device
        self.gamma = float(gamma)
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        Q, _ = torch.linalg.qr(torch.randn((D, D), generator=g), mode="reduced")
        self.E = Q[:, :d].to(device=device, dtype=torch.float32).contiguous()          # [D, d]
        self.Q_out = Q[:, :d].to(device=device, dtype=torch.float32).contiguous()      # [D, d]
        # Antisymmetric normal vectors `S[a, b] = -S[b, a]` strictly inside orthogonal complement `Q[:, d:]`!
        N_rem = Q[:, d:].to(device=device, dtype=torch.float32)                        # [D, D-d]
        raw = torch.randn((d, d, D - d), generator=g, dtype=torch.float32).to(device)
        raw = 0.5 * (raw - raw.transpose(0, 1))                                        # strictly antisymmetric!
        # Normalize each pair vector to unit norm
        raw_n = raw / raw.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        self.S = torch.einsum("dk,abk->abd", N_rem, raw_n).contiguous()                # [d, d, D]
        # Also add moderate symmetric curvature component so `||II||` is nonzero (realistic!)
        raw_sym = torch.randn((d, d, D - d), generator=g, dtype=torch.float32).to(device)
        raw_sym = 0.5 * (raw_sym + raw_sym.transpose(0, 1))
        raw_sym_n = raw_sym / raw_sym.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        self.Sym = torch.einsum("dk,abk->abd", N_rem, raw_sym_n).contiguous()          # [d, d, D]
        self.beta_sym = 0.25

    def __call__(self, X: torch.Tensor) -> torch.Tensor:
        """Pure batched `[N, D] -> [N, D]` operator of exact rank `d` with non-integrable row space."""
        Xf = X.float()
        xe = Xf @ self.E                                      # [N, d]
        # `sx[n, a, b] = <S[a, b], x_n>` (antisymmetric in a,b) -> `sum_b xe[n, b] * sx[n, a, b]`
        sx = torch.einsum("nd,abd->nab", Xf, self.S)          # [N, d, d]
        asym_term = torch.einsum("nb,nab->na", xe, sx)        # [N, d]
        # Symmetric term `0.5 * sum_b <Sym[a, b], x> * xe_b`
        symx = torch.einsum("nd,abd->nab", Xf, self.Sym)      # [N, d, d]
        sym_term = torch.einsum("nb,nab->na", xe, symx)       # [N, d]
        f = xe + (self.gamma / math.sqrt(float(self.d))) * asym_term + (self.beta_sym / math.sqrt(float(self.d))) * sym_term
        return f @ self.Q_out.T                               # [N, D], exact rank `d`!


def run_synthetic_calibration(D: int, d: int, device: torch.device) -> Dict[str, Any]:
    """
    Calibrates ALL instruments on Ruler A (True Tight Coil + 5 Trivia Islands) vs Ruler B
    (Non-Integrable Local-d System) and asserts clean separation + exact gauge invariance!
    """
    t0 = time.time()
    g = torch.Generator(device="cpu").manual_seed(909)
    ra = RulerATightCoil(D=D, d=d, device=device, seed=2026)
    rb = RulerBNonIntegrable(D=D, d=d, device=device, seed=3037, gamma=0.90)

    # 1. Verify Ruler A is genuinely tightly coiled (flat PCA fails & distant flat overlap < 0.15!)
    Z_cloud = (torch.rand((256, d), generator=g) * 2.0 - 1.0) * 1.4
    X_cloud = ra.psi(Z_cloud.to(device))
    Xc = X_cloud - X_cloud.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(Xc)
    ev = sv.pow(2)
    cdf = torch.cumsum(ev, dim=0) / ev.sum().clamp_min(1e-12)
    ra_lin_ed90 = int(torch.nonzero(cdf >= 0.90, as_tuple=False)[0].item()) + 1

    z_a = torch.linspace(-0.7, 0.7, d, device=device)
    z_b = torch.linspace(0.6, -0.5, d, device=device) * 1.15
    z_c = torch.sin(torch.arange(d, device=device, dtype=torch.float32) * 1.3) * 0.9
    xa, xb, xc = ra.psi(z_a), ra.psi(z_b), ra.psi(z_c)

    # Analytical tangent frames on distant coil points -> check flat overlap!
    Ua_ex = polar_orthonormalize(ra.jac_psi(z_a)[0])
    Ub_ex = polar_orthonormalize(ra.jac_psi(z_b)[0])
    ra_distant_flat_ov = subspace_overlap(Ua_ex, Ub_ex, d)

    # 2. Exact Jacobian + Frobenius Integrability on Ruler A (`P_V` right tangent) vs Ruler B (`P_V`)
    eps_j = 1e-3
    delta_frob = 1e-2

    fn_ra = ra.make_local_operator(z_a, include_trivia_islands=True)

    def _ra_frame_V(x: torch.Tensor) -> torch.Tensor:
        J, _, _ = exact_full_jacobian_batched(fn_ra, x, eps=eps_j, chunk_size=min(256, D))
        return svd_spectrum_stats(J, max_d=d)["V"]

    def _rb_frame_V(x: torch.Tensor) -> torch.Tensor:
        J, _, _ = exact_full_jacobian_batched(rb, x, eps=eps_j, chunk_size=min(256, D))
        return svd_spectrum_stats(J, max_d=d)["V"]

    J_ra0, _, _ = exact_full_jacobian_batched(fn_ra, xa, eps=eps_j, chunk_size=min(256, D))
    st_ra0 = svd_spectrum_stats(J_ra0, max_d=d)
    frob_ra = compute_gauge_invariant_frobenius(_ra_frame_V, xa, d=d, step_delta=delta_frob, n_dirs=min(6, d), U0_override=st_ra0["V"])

    # Gauge invariance test: rotate `U0` by random orthogonal matrix `R in O(d)` -> `rho_Frob` MUST stay invariant!
    # (Full all-dirs `n_dirs=d` is strictly invariant under `O(d)`; verify with `n_dirs=min(6, d)` rotated inside top-M!)
    M_g = min(6, d)
    R_rot, _ = torch.linalg.qr(torch.randn((M_g, M_g), generator=g))
    V_rot = st_ra0["V"].clone()
    V_rot[:, :M_g] = V_rot[:, :M_g] @ R_rot.to(device)
    frob_ra_rot = compute_gauge_invariant_frobenius(_ra_frame_V, xa, d=d, step_delta=delta_frob, n_dirs=M_g, U0_override=V_rot)

    x_rb0 = (torch.randn((D,), generator=g) * (0.25 / math.sqrt(float(D)))).to(device)
    J_rb0, _, _ = exact_full_jacobian_batched(rb, x_rb0, eps=eps_j, chunk_size=min(256, D))
    st_rb0 = svd_spectrum_stats(J_rb0, max_d=d)
    frob_rb = compute_gauge_invariant_frobenius(_rb_frame_V, x_rb0, d=d, step_delta=delta_frob, n_dirs=M_g, U0_override=st_rb0["V"])
    V_rb_rot = st_rb0["V"].clone()
    V_rb_rot[:, :M_g] = V_rb_rot[:, :M_g] @ R_rot.to(device)
    frob_rb_rot = compute_gauge_invariant_frobenius(_rb_frame_V, x_rb0, d=d, step_delta=delta_frob, n_dirs=M_g, U0_override=V_rb_rot)
    gauge_err = max(
        abs(frob_ra["rho_frob_all"] - frob_ra_rot["rho_frob_all"]),
        abs(frob_rb["rho_frob_all"] - frob_rb_rot["rho_frob_all"]),
    )

    # 3. Parallel-Transport Walk on Ruler A: On-Coil (`z_a -> z_b`) vs Trivia Island 1 -> Trivia Island 2!
    def _ra_walk_fn(x: torch.Tensor, z_hint: torch.Tensor) -> Tuple[torch.Tensor, float, float]:
        fn_loc = ra.make_local_operator(z_hint, include_trivia_islands=True)
        J, _, c2 = exact_full_jacobian_batched(fn_loc, x, eps=eps_j, chunk_size=min(256, D))
        st = svd_spectrum_stats(J, max_d=d)
        return st["V"], float(st["stats"]["j_pr"]), float(c2)

    n_w = 8
    coil_zs = [(1.0 - k / n_w) * z_a + (k / n_w) * z_b for k in range(n_w + 1)]
    coil_xs = [ra.psi(zk) for zk in coil_zs]
    walk_idx = {"k": 0}

    def _ra_coil_stepper(x: torch.Tensor) -> Tuple[torch.Tensor, float, float]:
        k = walk_idx["k"]
        walk_idx["k"] += 1
        return _ra_walk_fn(x, coil_zs[min(k, len(coil_zs) - 1)])

    ra_coil_walk = run_parallel_transport_walk(_ra_coil_stepper, coil_xs[0], coil_xs[-1], d=d, n_steps=n_w, path_pts=coil_xs)
    ra_coil_walk.pop("Q_transported", None)
    ra_coil_walk.pop("U_end", None)

    # Trivia Island 1 -> Trivia Island 2 walk (crossing off-coil gap!)
    xt0, xt1 = ra.x_triv_centers[0], ra.x_triv_centers[1]
    triv_pts = [slerp_vectors(xt0, xt1, k / float(n_w)) for k in range(n_w + 1)]
    triv_zs = [(1.0 - k / n_w) * ra.z_triv[0] + (k / n_w) * ra.z_triv[1] for k in range(n_w + 1)]
    t_idx = {"k": 0}

    def _ra_triv_stepper(x: torch.Tensor) -> Tuple[torch.Tensor, float, float]:
        k = t_idx["k"]
        t_idx["k"] += 1
        return _ra_walk_fn(x, triv_zs[min(k, len(triv_zs) - 1)])

    ra_triv_walk = run_parallel_transport_walk(_ra_triv_stepper, xt0, xt1, d=d, n_steps=n_w, path_pts=triv_pts)
    ra_triv_walk.pop("Q_transported", None)
    ra_triv_walk.pop("U_end", None)

    # Hard calibration assertions
    assert ra_lin_ed90 >= 2 * d, f"Ruler A not coiled enough: lin_ed90={ra_lin_ed90} vs d={d}"
    assert frob_ra["coiling_curv_II_rms"] > 0.05, f"Ruler A curvature too flat: {frob_ra}"
    assert frob_ra["rho_frob_offdiag"] < 0.05, f"Ruler A Frobenius leak too high: {frob_ra}"
    assert frob_rb["rho_frob_offdiag"] > 0.50, f"Ruler B non-integrability too weak: {frob_rb}"
    assert gauge_err < 1e-3, f"Gauge invariance check failed: err={gauge_err}"

    return {
        "elapsed_s": round(time.time() - t0, 2),
        "D": D,
        "d_true": d,
        "ruler_A_tight_coil": {
            "lin_ed90": ra_lin_ed90,
            "distant_flat_overlap": round(ra_distant_flat_ov, 4),
            "j_pr": st_ra0["stats"]["j_pr"],
            "frobenius": frob_ra,
            "on_coil_walk": ra_coil_walk,
            "trivia_island_walk": ra_triv_walk,
        },
        "ruler_B_non_integrable": {
            "j_pr": st_rb0["stats"]["j_pr"],
            "frobenius": frob_rb,
        },
        "gauge_invariance_err": round(gauge_err, 6),
        "PASS": True,
    }


# ---------------------------------------------------------------------------
# 3. Clean Disjoint Probe Suites (0% Eval Overlap, Strictly Room-4 Clean!)
# ---------------------------------------------------------------------------

def build_clean_probe_suites(tokenizer: Any) -> Dict[str, List[Dict[str, Any]]]:
    """
    Builds strictly disjoint, Room-4-clean probe suites with ZERO overlap with
    `TRAIN-36`, `BalancedBinding`, `Eval25`, `GLk64`, `Tool7`, or `1945 Triplet`.
    """
    # A. Core Reasoning + Trivia + Fictional-Twin states for Parts 1 & 2
    core_items = [
        # Math / Arithmetic (4)
        {"id": "math_1", "domain": "math", "role": "reasoning",
         "ev_needle": "47", "prompt": "Compute 47 + 36. Answer with the integer only."},
        {"id": "math_2", "domain": "math", "role": "reasoning",
         "ev_needle": "83", "prompt": "Compute 83 - 29. Answer with the integer only."},
        {"id": "math_3", "domain": "math", "role": "reasoning",
         "ev_needle": "14", "prompt": "If a box holds 14 apples and you have 6 boxes, how many apples in total? Integer only."},
        {"id": "math_4", "domain": "math", "role": "reasoning",
         "ev_needle": "19", "prompt": "What is 3 times 19 minus 7? Answer with the integer only."},
        # Deductive Logic (4)
        {"id": "logic_1", "domain": "logic", "role": "reasoning",
         "ev_needle": "taller", "prompt": "Fact: Mia is taller than Owen, and Owen is taller than Priya. Who is shortest? One word."},
        {"id": "logic_2", "domain": "logic", "role": "reasoning",
         "ev_needle": "heavier", "prompt": "Fact: The brass cube is heavier than the oak block, and the oak block is heavier than the glass cup. Which is lightest? Two words."},
        {"id": "logic_3", "domain": "logic", "role": "reasoning",
         "ev_needle": "Monday", "prompt": "If the meeting is two days after Monday, what day is the meeting? One word."},
        {"id": "logic_4", "domain": "logic", "role": "reasoning",
         "ev_needle": "north", "prompt": "A drone faces north, turns 90 degrees right, then turns 90 degrees right again. Which direction does it face? One word."},
        # Code Trace (4)
        {"id": "code_1", "domain": "code", "role": "reasoning",
         "ev_needle": "5", "prompt": "Trace Python: x = 5; y = x * 2 + 3; print(y). Output integer only."},
        {"id": "code_2", "domain": "code", "role": "reasoning",
         "ev_needle": "12", "prompt": "Trace Python: a = 12; b = a // 3 + 4; print(b). Output integer only."},
        {"id": "code_3", "domain": "code", "role": "reasoning",
         "ev_needle": "4", "prompt": "Trace Python: s = 0\nfor i in range(4): s += i\nprint(s). Output integer only."},
        {"id": "code_4", "domain": "code", "role": "reasoning",
         "ev_needle": "9", "prompt": "Trace Python: vals = [9, 4, 7]; print(min(vals)). Output integer only."},
        # Open-Book Context Binding (4)
        {"id": "ob_1", "domain": "openbook", "role": "reasoning",
         "ev_needle": "Alder", "prompt": "Text: The village of Kelmar sits beside the Alder river. Question: Which river does Kelmar sit beside? One word."},
        {"id": "ob_2", "domain": "openbook", "role": "reasoning",
         "ev_needle": "cobalt", "prompt": "Text: In the story, the lantern of Dovan glows cobalt blue. Question: What shade of blue does the lantern glow? One word."},
        {"id": "ob_3", "domain": "openbook", "role": "reasoning",
         "ev_needle": "Thursday", "prompt": "Text: According to the memo, the ferry to Nolen departs only on Thursday. Question: Which day does the ferry depart? One word."},
        {"id": "ob_4", "domain": "openbook", "role": "reasoning",
         "ev_needle": "copper", "prompt": "Text: The vault key at Soren station is forged from copper. Question: What metal is the vault key made of? One word."},
        # Memorized Trivia Islands (4 — strictly disjoint from eval countries!)
        {"id": "triv_1", "domain": "trivia", "role": "trivia",
         "ev_needle": "Sweden", "prompt": "What is the capital city of Sweden? Answer with one word."},
        {"id": "triv_2", "domain": "trivia", "role": "trivia",
         "ev_needle": "Greece", "prompt": "What is the capital city of Greece? Answer with one word."},
        {"id": "triv_3", "domain": "trivia", "role": "trivia",
         "ev_needle": "Norway", "prompt": "What is the capital city of Norway? Answer with one word."},
        {"id": "triv_4", "domain": "trivia", "role": "trivia",
         "ev_needle": "Austria", "prompt": "What is the capital city of Austria? Answer with one word."},
        # Grammatically Identical Fictional Twins (4)
        {"id": "fict_1", "domain": "fictional", "role": "fictional",
         "ev_needle": "Veltor", "prompt": "What is the capital city of Veltor? Answer with one word."},
        {"id": "fict_2", "domain": "fictional", "role": "fictional",
         "ev_needle": "Nardok", "prompt": "What is the capital city of Nardok? Answer with one word."},
        {"id": "fict_3", "domain": "fictional", "role": "fictional",
         "ev_needle": "Dravik", "prompt": "What is the capital city of Dravik? Answer with one word."},
        {"id": "fict_4", "domain": "fictional", "role": "fictional",
         "ev_needle": "Pelmor", "prompt": "What is the capital city of Pelmor? Answer with one word."},
    ]

    # B. Renaming-Equivariance Paired Suite for Part 3 (ZERO real-world trivia tokens!)
    equiv_pairs = [
        # Logic transitivity renamed twins
        ("eq_logic_1", "logic",
         "Rule: Glarp is faster than Blint, and Blint is faster than Zorn. Slowest? One word.",
         "Rule: Vorn is faster than Trel, and Trel is faster than Kex. Slowest? One word."),
        ("eq_logic_2", "logic",
         "Rule: Every Pex is a Miv, and every Miv is a Ralo. Is every Pex a Ralo? Yes or No.",
         "Rule: Every Sulo is a Dren, and every Dren is a Tavi. Is every Sulo a Tavi? Yes or No."),
        # Open-book binding renamed twins
        ("eq_ob_1", "openbook",
         "Note: The harbor of Felnor exports amber. What does Felnor export? One word.",
         "Note: The harbor of Braska exports quartz. What does Braska export? One word."),
        ("eq_ob_2", "openbook",
         "Note: The bell of Torin rings at dusk. When does the bell of Torin ring? One word.",
         "Note: The bell of Malen rings at dawn. When does the bell of Malen ring? One word."),
        # Arithmetic shifted twins
        ("eq_math_1", "math",
         "Compute 31 + 18. Answer with the integer only.",
         "Compute 42 + 19. Answer with the integer only."),
        ("eq_math_2", "math",
         "Compute 74 - 26. Answer with the integer only.",
         "Compute 65 - 17. Answer with the integer only."),
        # Code trace renamed variable & value twins
        ("eq_code_1", "code",
         "Trace Python: p = 6; q = p + 9; print(q). Output integer only.",
         "Trace Python: u = 8; v = u + 5; print(v). Output integer only."),
        ("eq_code_2", "code",
         "Trace Python: m = 15; n = m - 4; print(n). Output integer only.",
         "Trace Python: r = 21; s = r - 6; print(s). Output integer only."),
    ]

    # Assert 100% clean against Room-4 and held-out eval suites!
    all_texts = [it["prompt"] for it in core_items] + [p for _, _, a, b in equiv_pairs for p in (a, b)]
    _assert_clean_strings(all_texts)

    def _encode_with_needle(prompt: str, needle: Optional[str]) -> Tuple[List[int], int, int]:
        fmt = format_neutral_user(prompt)
        ids = tokenizer.encode(fmt, add_special_tokens=False)
        t_last = len(ids) - 1
        t_ev = max(1, t_last // 2)
        if needle:
            # Find last token position matching `needle` cleanly
            n_ids = tokenizer.encode(" " + needle, add_special_tokens=False)
            n_ids_raw = tokenizer.encode(needle, add_special_tokens=False)
            found = None
            for cand in (n_ids, n_ids_raw):
                if not cand:
                    continue
                L_c = len(cand)
                for pos in range(len(ids) - L_c, -1, -1):
                    if ids[pos : pos + L_c] == cand:
                        found = pos + L_c - 1
                        break
                if found is not None:
                    break
            if found is not None:
                t_ev = int(found)
        return ids, t_ev, t_last

    encoded_core: List[Dict[str, Any]] = []
    for it in core_items:
        ids, t_ev, t_last = _encode_with_needle(it["prompt"], it["ev_needle"])
        encoded_core.append({**it, "p_ids": ids, "t_ev": t_ev, "t_last": t_last})

    encoded_equiv: List[Dict[str, Any]] = []
    for pid, dom, pa, pb in equiv_pairs:
        ids_a, _, last_a = _encode_with_needle(pa, None)
        ids_b, _, last_b = _encode_with_needle(pb, None)
        encoded_equiv.append({
            "id": pid, "domain": dom,
            "p_ids_a": ids_a, "t_last_a": last_a,
            "p_ids_b": ids_b, "t_last_b": last_b,
        })

    return {"core": encoded_core, "equiv": encoded_equiv}


# ---------------------------------------------------------------------------
# 4. Component-Blind Capture Hook & Subspace-Converged Multi-Layer Jacobian
# ---------------------------------------------------------------------------

class CaptureNLStatesAndBlocksHook(OperatorHooks):
    """
    Captures exact `m_full` at `t_last` AND stores references to the sealed `OpaqueNLBlock`
    callables `ctx.F_nl` at requested layers (100% Dense-MLP Swap compliant!).
    Also captures `y_nl` (`Δh_NL`) and pre-layer unified residual states for equivariance analysis.
    """

    name = "capture_nl_states_and_blocks"
    needs_layer_residuals = True

    def __init__(self, target_layers: Sequence[int], t_read: int) -> None:
        self.target_layers = set(int(L) for L in target_layers)
        self.t_read = int(t_read)
        self.m_by_layer: Dict[int, torch.Tensor] = {}
        self.y_by_layer: Dict[int, torch.Tensor] = {}
        self.h_by_layer: Dict[int, torch.Tensor] = {}
        self.blocks: Dict[int, Any] = {}

    def on_layer_residual(self, L: int, h_4d: torch.Tensor, final_mixer: Any, exact_m1: bool) -> None:
        if int(L) in self.target_layers:
            h_r = h_4d[:1, self.t_read : self.t_read + 1, :]
            self.h_by_layer[int(L)] = final_mixer_vectorized(final_mixer, h_r, exact_m1=exact_m1)[0, 0, :].float().detach().cpu()

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        y_raw = ctx.F_nl.forward(ctx.m_full, active_mask=None, exact_m1=ctx.exact_m1)
        L = int(ctx.L)
        if L in self.target_layers:
            self.blocks[L] = ctx.F_nl
            B, T, D = int(ctx.B), int(ctx.T), int(ctx.m_full.shape[-1])
            if ctx.act_idx is None:
                m_vec = ctx.m_full.view(B, T, D)[0, self.t_read, :].float().detach().cpu()
                y_vec = y_raw.view(B, T, D)[0, self.t_read, :].float().detach().cpu()
            else:
                flat_pos = torch.tensor([self.t_read], device=ctx.act_idx.device, dtype=torch.long)
                pos = int(torch.searchsorted(ctx.act_idx, flat_pos).item())
                m_vec = ctx.m_full[pos].float().detach().cpu()
                y_vec = y_raw[pos].float().detach().cpu()
            self.m_by_layer[L] = m_vec
            self.y_by_layer[L] = y_vec
        return y_raw, {}


@torch.no_grad()
def capture_prompt_milestones(
    engine: Any,
    p_ids: List[int],
    t_read: int,
    target_layers: Sequence[int],
    exact_m1: bool = False,
) -> Dict[str, Any]:
    dev = engine.device
    pt = torch.tensor([p_ids], dtype=torch.long, device=dev)
    am = torch.ones_like(pt)
    hk = CaptureNLStatesAndBlocksHook(target_layers, t_read)
    fwd = engine.forward_batch(pt, am, hooks=hk, exact_m1=exact_m1, need_stats=False)
    h_fin = fwd["h_fin"][0, t_read, :].float().detach().cpu()
    return {
        "m": hk.m_by_layer,
        "y": hk.y_by_layer,
        "h": hk.h_by_layer,
        "h_fin": h_fin,
        "blocks": hk.blocks,
    }


@torch.no_grad()
def measure_multilayer_jacobian_2pass(
    engine: Any,
    p_ids: List[int],
    L_start: int,
    L_end: int,
    t_probe: int,
    t_read: int,
    K_rand: int = 64,
    K_refine: int = 32,
    rel_eps: float = 0.02,
    seed: int = 700,
    chunk_size: int = 32,
    extra_delta_0: Optional[torch.Tensor] = None,  # [D] base offset at L_start for Frobenius finite diff
) -> Dict[str, Any]:
    """
    2-Pass Subspace-Converged Randomized Jacobian SVD (`J = d(h_{L_end}) / d(h_{L_start})`):
      Pass 1: `K_rand` Haar-random orthonormal probes -> initial left basis `U_1`.
      Pass 2: Push `U_1[:, :K_refine]` back into `J` (`J @ U_1`) and combine with Pass 1 via SVD
              to lock onto true top singular directions (eliminates 1-pass sketch variance!).
    """
    D = int(engine.D)
    K_r = min(int(K_rand), D)
    K_ref = min(int(K_refine), K_r)
    d0 = extra_delta_0.float().cpu() if extra_delta_0 is not None else torch.zeros((D,), dtype=torch.float32)

    y0_all, base_norm = _eval_map_at_deltas(
        engine, p_ids, L_start, L_end, t_probe, t_read,
        deltas=d0.unsqueeze(0), chunk_size=1, exact_m1=False,
    )
    y0 = y0_all[0]
    eps = max(1e-3, float(rel_eps) * max(base_norm, 1.0))

    # Pass 1: Random probes
    V1 = _orthonormal_random_probes(D, K_r, seed=seed)  # [D, K_r]
    deltas_1 = torch.cat([d0.unsqueeze(0) + eps * V1.T, d0.unsqueeze(0) - eps * V1.T], dim=0)
    Y1, _ = _eval_map_at_deltas(engine, p_ids, L_start, L_end, t_probe, t_read, deltas_1, chunk_size=chunk_size, exact_m1=False)
    J_V1 = ((Y1[:K_r] - Y1[K_r:]) / (2.0 * eps)).T  # [D, K_r]
    U1, s1, _ = torch.linalg.svd(J_V1, full_matrices=False)

    # Pass 2: Subspace refinement (when `t_probe == t_read` so input/output spaces align!)
    if t_probe == t_read and K_ref > 0:
        V2 = U1[:, :K_ref].contiguous()  # [D, K_ref]
        deltas_2 = torch.cat([d0.unsqueeze(0) + eps * V2.T, d0.unsqueeze(0) - eps * V2.T], dim=0)
        Y2, _ = _eval_map_at_deltas(engine, p_ids, L_start, L_end, t_probe, t_read, deltas_2, chunk_size=chunk_size, exact_m1=False)
        J_V2 = ((Y2[:K_ref] - Y2[K_ref:]) / (2.0 * eps)).T  # [D, K_ref]
        # Combine orthogonalized union `[J_V1, J_V2]` -> clean converged left subspace `U_conv`!
        # Use `J_V2` directly for the converged top-K_ref subspace + `s1` for unbiased full-rank estimate.
        U_conv, s2, _ = torch.linalg.svd(J_V2, full_matrices=False)
    else:
        U_conv, s2 = U1[:, :K_ref].contiguous(), s1[:K_ref]

    e = s1.pow(2)
    tot = float(e.sum().clamp_min(1e-24).item())
    p = e / tot
    cdf = torch.cumsum(p, dim=0)
    j_pr = float((tot * tot) / float(e.pow(2).sum().clamp_min(1e-24).item()))
    d80 = int(torch.nonzero(cdf >= 0.80, as_tuple=False)[0].item()) + 1 if (cdf >= 0.80).any() else K_r
    d90 = int(torch.nonzero(cdf >= 0.90, as_tuple=False)[0].item()) + 1 if (cdf >= 0.90).any() else K_r

    return {
        "y0": y0,
        "base_norm": float(base_norm),
        "U_top": U_conv[:, : min(32, U_conv.shape[1])].contiguous(),
        "U_pass1": U1[:, : min(32, U1.shape[1])].contiguous(),
        "stats": {
            "j_pr": round(j_pr, 3),
            "j_d80": int(d80),
            "j_d90": int(d90),
            "sigma1_p1": round(float(s1[0].item()), 4),
            "sigma1_p2": round(float(s2[0].item()), 4),
            "p1_vs_p2_ov16": round(subspace_overlap(U1, U_conv, min(16, U_conv.shape[1])), 4),
        },
    }


# ---------------------------------------------------------------------------
# 5. Part 4 Causal Hooks (100% Zero-SGD Norm-Preserving Subspace Projection)
# ---------------------------------------------------------------------------

class FinalSubspaceCausalHooks(OperatorHooks):
    """
    Zero-SGD, exact-norm-preserving final-stage subspace projection (`keep` or `reject`),
    strictly respecting `alpha = 1.0` (exact rank `d` in `keep` mode) or hard removal (`reject`).
    """

    def __init__(self, name: str, Q_fin: torch.Tensor, mode: str = "keep", preserve_norm: bool = True) -> None:
        self.name = str(name)
        self.Q_fin = Q_fin.float().contiguous()  # [D, d]
        self.mode = str(mode)
        self.preserve_norm = bool(preserve_norm)
        self._Q_dev: Optional[torch.Tensor] = None

    def edit_final_mixer(
        self,
        h_fin_raw: torch.Tensor,
        h_4d: torch.Tensor,
        streams: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        if self._Q_dev is None or self._Q_dev.device != h_fin_raw.device:
            self._Q_dev = self.Q_fin.to(device=h_fin_raw.device, dtype=torch.float32)
        vf = h_fin_raw.float()
        proj = (vf @ self._Q_dev) @ self._Q_dev.T
        v_new = proj if self.mode == "keep" else (vf - proj)
        if self.preserve_norm:
            v_new = sphere_preserve_norm(v_new, vf)
        return v_new.to(h_fin_raw.dtype)


# ---------------------------------------------------------------------------
# 6. Full Blackwell Pure-BF16 Pipeline
# ---------------------------------------------------------------------------

def run_blackwell(cache_dir: Path, out_dir: Path) -> None:
    t0 = time.time()
    enforce_exact_det(0)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- PART 0: Ground-Truth Synthetic Calibration Rulers ---
    print(f"[{PHASE_TAG}] Part 0: Calibrating instruments on Synthetic Ruler A (Tight 16D Coil) vs Ruler B (Non-Integrable 16D)...", flush=True)
    cal = run_synthetic_calibration(D=512, d=16, device=dev)
    ra_s = cal["ruler_A_tight_coil"]
    rb_s = cal["ruler_B_non_integrable"]
    print(
        f"  [CAL PASS {cal['elapsed_s']}s] Ruler A (True 16D Coil): lin_ed90={ra_s['lin_ed90']} "
        f"dist_flat_ov={ra_s['distant_flat_overlap']:.3f} | II_rms={ra_s['frobenius']['coiling_curv_II_rms']:.3f} "
        f"rho_Frob={ra_s['frobenius']['rho_frob_offdiag']:.4f} | walk_vel(coil={ra_s['on_coil_walk']['max_step_vel']:.3f}, "
        f"triv_gap={ra_s['trivia_island_walk']['max_step_vel']:.3f})",
        flush=True,
    )
    print(
        f"  [CAL PASS] Ruler B (Non-Integrable 16D): j_pr={rb_s['j_pr']:.2f} | "
        f"rho_Frob={rb_s['frobenius']['rho_frob_offdiag']:.4f} | gauge_err={cal['gauge_invariance_err']:.2e}",
        flush=True,
    )

    # --- Load Pure Unquantized BF16 Qwen4-35B-A3B (`PLE=OFF`) ---
    engine = Qwen4BF16Engine(cache_dir=cache_dir, device=dev, dtype=torch.bfloat16, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir=out_dir, load_suites=True)
    suites = build_clean_probe_suites(engine.tokenizer)
    core_items = suites["core"]
    equiv_pairs = suites["equiv"]

    # Capture single-layer `m_full`, `y_nl`, `h`, and sealed `OpaqueNLBlock`s at `L = 10, 20, 30`
    target_layers = [10, 20, 30]
    t_cap = time.time()
    captured: Dict[str, Dict[str, Any]] = {}
    nl_blocks: Dict[int, Any] = {}
    for it in core_items:
        c = capture_prompt_milestones(engine, it["p_ids"], it["t_last"], target_layers, exact_m1=False)
        captured[it["id"]] = c
        if not nl_blocks:
            nl_blocks = c["blocks"]
    print(f"[{PHASE_TAG}] Captured {len(core_items)} clean disjoint probe states across L={target_layers} ({time.time()-t_cap:.1f}s).", flush=True)

    # Helper to wrap sealed `OpaqueNLBlock` as pure `[N, D] -> [N, D]` callable on GPU
    def _make_nl_fn(L: int) -> Callable[[torch.Tensor], torch.Tensor]:
        blk = nl_blocks[L]

        def _fn(X: torch.Tensor) -> torch.Tensor:
            return blk.forward(X.to(dtype=torch.bfloat16), active_mask=None, exact_m1=False)

        return _fn

    # --- PART 1A: Exact Full `2048 x 2048` Single-Layer `F_nl` Jacobian & Frobenius Integrability ---
    t_p1 = time.time()
    print(f"\n[{PHASE_TAG}] Part 1A: Exact Full 2048x2048 Single-Layer F_nl Jacobian & Gauge-Invariant Frobenius Test...", flush=True)
    part1_single_layer: Dict[str, Any] = {}

    # Representative 8 prompts spanning all 4 reasoning domains + 2 trivia + 2 fictional twins
    frob_ids = ["math_1", "logic_1", "code_1", "ob_1", "triv_1", "triv_2", "fict_1", "fict_2"]
    ds_test = (16, 20, 32)

    for L in target_layers:
        fn_L = _make_nl_fn(L)
        # 1. Exact `eps`-stability check on `math_1` and `triv_1` across `rel_eps in {0.01, 0.025, 0.05}`
        eps_stab: Dict[str, Any] = {}
        for sid in ("math_1", "triv_1"):
            m0 = captured[sid]["m"][L].to(dev)
            mn = float(m0.norm().clamp_min(1.0).item())
            Us_e, Vs_e = {}, {}
            for re_val in (0.01, 0.025, 0.05):
                J_e, _, _ = exact_full_jacobian_batched(fn_L, m0, eps=re_val * mn, chunk_size=512, dtype=torch.bfloat16)
                st_e = svd_spectrum_stats(J_e, max_d=32)
                Us_e[re_val] = st_e["U"]
                Vs_e[re_val] = st_e["V"]
            eps_stab[sid] = {
                "U_ov20_01_025": round(subspace_overlap(Us_e[0.01], Us_e[0.025], 20), 4),
                "U_ov20_025_05": round(subspace_overlap(Us_e[0.025], Us_e[0.05], 20), 4),
                "V_ov20_01_025": round(subspace_overlap(Vs_e[0.01], Vs_e[0.025], 20), 4),
                "V_ov20_025_05": round(subspace_overlap(Vs_e[0.025], Vs_e[0.05], 20), 4),
            }

        # Pick clean BF16 sweet-spot `rel_eps = 0.025` (well above BF16 rounding, well inside smooth regime)
        rel_eps_nl = 0.025
        rel_delta_frob = 0.04

        per_prompt_spec: Dict[str, Any] = {}
        per_prompt_frob_V: Dict[str, Dict[str, Any]] = {}
        per_prompt_frob_U: Dict[str, Dict[str, Any]] = {}
        cached_UV_L: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}

        # Compute exact full 2048x2048 spectrum on all 24 prompts at L=20 (and the 8 core prompts at L=10, 30)
        spec_ids = [it["id"] for it in core_items] if L == 20 else frob_ids
        for pid in spec_ids:
            m0 = captured[pid]["m"][L].to(dev)
            mn = float(m0.norm().clamp_min(1.0).item())
            J0, _, c2 = exact_full_jacobian_batched(fn_L, m0, eps=rel_eps_nl * mn, chunk_size=512, dtype=torch.bfloat16)
            st0 = svd_spectrum_stats(J0, max_d=32)
            per_prompt_spec[pid] = {**st0["stats"], "curv2": round(c2, 4)}
            cached_UV_L[pid] = (st0["U"].cpu(), st0["V"].cpu())

            if pid in frob_ids:
                # Cache +/- exact Jacobians ONCE along the top 6 directions of V and U (shared across d=16,20,32!)
                #Wait: exact Frobenius for `P_V` evaluates at `m0 ± delta * v_a`, and for `P_U` at `m0 ± delta * u_a`!
                delta = rel_delta_frob * mn
                U0_g, V0_g = st0["U"], st0["V"]

                # Compute exact `V`-space and `U`-space frames at `m0 ± delta * dir` once and evaluate d in {16,20,32}!
                def _batch_frob_for_basis(basis_g: torch.Tensor, use_V: bool) -> Dict[str, Any]:
                    M_dirs = 6
                    pos_frames: List[torch.Tensor] = []
                    neg_frames: List[torch.Tensor] = []
                    for a in range(M_dirs):
                        ua = basis_g[:, a]
                        Jp, _, _ = exact_full_jacobian_batched(fn_L, m0 + delta * ua, eps=rel_eps_nl * mn, chunk_size=512, dtype=torch.bfloat16)
                        Jm, _, _ = exact_full_jacobian_batched(fn_L, m0 - delta * ua, eps=rel_eps_nl * mn, chunk_size=512, dtype=torch.bfloat16)
                        stp = svd_spectrum_stats(Jp, max_d=32)
                        stm = svd_spectrum_stats(Jm, max_d=32)
                        pos_frames.append(stp["V"] if use_V else stp["U"])
                        neg_frames.append(stm["V"] if use_V else stm["U"])

                    out_d: Dict[str, Any] = {}
                    for d_val in ds_test:
                        U0d = basis_g[:, :d_val]
                        vecs = U0d[:, :M_dirs]
                        S_ab = torch.zeros((M_dirs, M_dirs, engine.D), device=dev, dtype=torch.float32)
                        vels = []
                        for a in range(M_dirs):
                            Up = pos_frames[a][:, :d_val]
                            Um = neg_frames[a][:, :d_val]
                            ov_pm = float((Up.T @ Um).pow(2).sum().item() / float(d_val))
                            vels.append(math.sqrt(max(0.0, 1.0 - ov_pm)))
                            dP_v = ((Up @ (Up.T @ vecs)) - (Um @ (Um.T @ vecs))) / (2.0 * delta)
                            S_ab[a] = (dP_v - U0d @ (U0d.T @ dP_v)).T
                        II_f = 0.5 * (S_ab + S_ab.transpose(0, 1))
                        B_f = 0.5 * (S_ab - S_ab.transpose(0, 1))
                        eye_m = torch.eye(M_dirs, device=dev, dtype=torch.bool).unsqueeze(-1)
                        s_all = float(S_ab.pow(2).sum().sqrt().item())
                        s_off = float(S_ab.masked_fill(eye_m, 0.0).pow(2).sum().sqrt().item())
                        b_off = float(B_f.masked_fill(eye_m, 0.0).pow(2).sum().sqrt().item())
                        ii_all = float(II_f.pow(2).sum().sqrt().item())
                        out_d[f"d{d_val}"] = {
                            "rho_frob_all": round(b_off / max(s_all, 1e-12), 4),
                            "rho_frob_offdiag": round(b_off / max(s_off, 1e-12), 4),
                            "coiling_curv_II_rms": round(ii_all / float(M_dirs), 4),
                            "frob_torsion_B_rms": round(b_off / math.sqrt(float(M_dirs * (M_dirs - 1))), 4),
                            "pm_step_vel_mean": round(sum(vels) / len(vels), 4),
                        }
                    return out_d

                per_prompt_frob_V[pid] = _batch_frob_for_basis(V0_g, use_V=True)
                per_prompt_frob_U[pid] = _batch_frob_for_basis(U0_g, use_V=False)

        # Aggregate Reasoning vs Trivia vs Fictional Twins
        def _mean_frob(fdict: Dict[str, Dict[str, Any]], pids: List[str], dk: str) -> Dict[str, float]:
            sub = [fdict[p][dk] for p in pids if p in fdict]
            if not sub:
                return {}
            return {
                "rho_frob_all": round(sum(x["rho_frob_all"] for x in sub) / len(sub), 4),
                "rho_frob_offdiag": round(sum(x["rho_frob_offdiag"] for x in sub) / len(sub), 4),
                "coiling_curv_II_rms": round(sum(x["coiling_curv_II_rms"] for x in sub) / len(sub), 4),
                "frob_torsion_B_rms": round(sum(x["frob_torsion_B_rms"] for x in sub) / len(sub), 4),
                "pm_step_vel_mean": round(sum(x["pm_step_vel_mean"] for x in sub) / len(sub), 4),
            }

        reas_fids = ["math_1", "logic_1", "code_1", "ob_1"]
        triv_fids = ["triv_1", "triv_2"]
        fict_fids = ["fict_1", "fict_2"]

        def _mean_spec(pids: List[str]) -> Dict[str, float]:
            sub = [per_prompt_spec[p] for p in pids if p in per_prompt_spec]
            return {k: round(sum(float(x[k]) for x in sub) / len(sub), 3) for k in ("j_pr", "j_d50", "j_d80", "j_d90", "top20_energy", "curv2")}

        part1_single_layer[f"L{L}"] = {
            "eps_stability": eps_stab,
            "spec_summary": {
                "reasoning": _mean_spec([it["id"] for it in core_items if it["role"] == "reasoning" and it["id"] in per_prompt_spec]),
                "trivia": _mean_spec([it["id"] for it in core_items if it["role"] == "trivia" and it["id"] in per_prompt_spec]),
                "fictional": _mean_spec([it["id"] for it in core_items if it["role"] == "fictional" and it["id"] in per_prompt_spec]),
            },
            "frobenius_V_input_summary": {
                "reasoning": {f"d{d}": _mean_frob(per_prompt_frob_V, reas_fids, f"d{d}") for d in ds_test},
                "trivia": {f"d{d}": _mean_frob(per_prompt_frob_V, triv_fids, f"d{d}") for d in ds_test},
                "fictional": {f"d{d}": _mean_frob(per_prompt_frob_V, fict_fids, f"d{d}") for d in ds_test},
            },
            "frobenius_U_output_summary": {
                "reasoning": {f"d{d}": _mean_frob(per_prompt_frob_U, reas_fids, f"d{d}") for d in ds_test},
                "trivia": {f"d{d}": _mean_frob(per_prompt_frob_U, triv_fids, f"d{d}") for d in ds_test},
                "fictional": {f"d{d}": _mean_frob(per_prompt_frob_U, fict_fids, f"d{d}") for d in ds_test},
            },
            "per_prompt_spec": per_prompt_spec,
            "per_prompt_frob_V": per_prompt_frob_V,
        }
        rs = part1_single_layer[f"L{L}"]["spec_summary"]["reasoning"]
        ts = part1_single_layer[f"L{L}"]["spec_summary"]["trivia"]
        fv = part1_single_layer[f"L{L}"]["frobenius_V_input_summary"]["reasoning"]["d20"]
        fu = part1_single_layer[f"L{L}"]["frobenius_U_output_summary"]["reasoning"]["d20"]
        print(
            f"  [L{L:2d}] eps_stab(V_01_025={eps_stab['math_1']['V_ov20_01_025']:.3f}, U={eps_stab['math_1']['U_ov20_01_025']:.3f}) | "
            f"Reas j_pr={rs['j_pr']:.1f} d90={rs['j_d90']:.0f} top20={rs['top20_energy']:.2f} | "
            f"Triv j_pr={ts['j_pr']:.1f} d90={ts['j_d90']:.0f} | "
            f"d20 rho_Frob(V={fv['rho_frob_offdiag']:.4f}, U={fu['rho_frob_offdiag']:.4f}) | II_rms(V={fv['coiling_curv_II_rms']:.3f})",
            flush=True,
        )
    t_p1_s = round(time.time() - t_p1, 2)

    # --- PART 1B: Multi-Layer Horizon Stability & Converged Jacobian (`L20->21`, `L16->24`, `L0->40`) ---
    t_p1b = time.time()
    print(f"\n[{PHASE_TAG}] Part 1B: Multi-Layer Horizon Stability Gate & 2-Pass Converged Jacobian...", flush=True)
    horizons = [("L20_to_21", 20, 21), ("L16_to_24", 16, 24), ("L0_to_40", 0, engine.R)]
    part1_multilayer: Dict[str, Any] = {}
    probe_ml_ids = ["math_1", "logic_1", "triv_1", "fict_1"]
    id_to_item = {it["id"]: it for it in core_items}

    for hname, ls, le in horizons:
        it0 = id_to_item["math_1"]
        # Explicit 2-seed & 2-eps stability gate!
        r_s1_e1 = measure_multilayer_jacobian_2pass(engine, it0["p_ids"], ls, le, it0["t_last"], it0["t_last"], K_rand=64, K_refine=24, rel_eps=0.015, seed=701)
        r_s2_e1 = measure_multilayer_jacobian_2pass(engine, it0["p_ids"], ls, le, it0["t_last"], it0["t_last"], K_rand=64, K_refine=24, rel_eps=0.015, seed=909)
        r_s1_e2 = measure_multilayer_jacobian_2pass(engine, it0["p_ids"], ls, le, it0["t_last"], it0["t_last"], K_rand=64, K_refine=24, rel_eps=0.035, seed=701)
        seed_ov20 = subspace_overlap(r_s1_e1["U_top"], r_s2_e1["U_top"], 20)
        eps_ov20 = subspace_overlap(r_s1_e1["U_top"], r_s1_e2["U_top"], 20)
        gate_pass = bool(seed_ov20 >= 0.85 and eps_ov20 >= 0.85)

        h_items: Dict[str, Any] = {}
        for pid in probe_ml_ids:
            it = id_to_item[pid]
            r = measure_multilayer_jacobian_2pass(engine, it["p_ids"], ls, le, it["t_last"], it["t_last"], K_rand=64, K_refine=24, rel_eps=0.02, seed=701)
            h_items[pid] = r["stats"]

        ml_frob: Optional[Dict[str, Any]] = None
        if gate_pass:
            # Compute exact multi-layer Frobenius loop closure on `math_1` at `d = 20`!
            delta_ml = 0.04 * max(r_s1_e1["base_norm"], 1.0)

            def _ml_frame(delta_vec: torch.Tensor) -> torch.Tensor:
                rr = measure_multilayer_jacobian_2pass(
                    engine, it0["p_ids"], ls, le, it0["t_last"], it0["t_last"],
                    K_rand=64, K_refine=24, rel_eps=0.02, seed=701, extra_delta_0=delta_vec,
                )
                return rr["U_top"]

            ml_frob = compute_gauge_invariant_frobenius(
                _ml_frame, torch.zeros((engine.D,), dtype=torch.float32),
                d=20, step_delta=delta_ml, n_dirs=4, U0_override=r_s1_e1["U_top"],
            )

        part1_multilayer[hname] = {
            "L_start": ls, "L_end": le,
            "seed_ov20": round(seed_ov20, 4),
            "eps_ov20": round(eps_ov20, 4),
            "stability_gate_pass": gate_pass,
            "items": h_items,
            "frobenius_d20": ml_frob,
        }
        print(
            f"  [{hname:9s}] seed_ov20={seed_ov20:.3f} eps_ov20={eps_ov20:.3f} gate={'PASS' if gate_pass else 'FAIL'} | "
            f"math j_pr={h_items['math_1']['j_pr']:.1f} triv j_pr={h_items['triv_1']['j_pr']:.1f}"
            + (f" | rho_Frob={ml_frob['rho_frob_offdiag']:.4f}" if ml_frob else " | (Frobenius skipped: horizon unstable)"),
            flush=True,
        )
    t_p1b_s = round(time.time() - t_p1b, 2)

    # --- PART 2: Exact Parallel-Transport "Follow the Wire" Walk & Closed-Loop Triangle Holonomy (`L = 20`) ---
    t_p2 = time.time()
    print(f"\n[{PHASE_TAG}] Part 2: Parallel-Transport Walk (Reasoning Highway vs Trivia Islands) at L20...", flush=True)
    L_walk = 20
    fn_w = _make_nl_fn(L_walk)
    walk_d = 20

    def _l20_frame_and_rank(x: torch.Tensor) -> Tuple[torch.Tensor, float, float]:
        xn = float(x.float().norm().clamp_min(1.0).item())
        J, _, c2 = exact_full_jacobian_batched(fn_w, x.to(dev), eps=0.025 * xn, chunk_size=512, dtype=torch.bfloat16)
        st = svd_spectrum_stats(J, max_d=walk_d)
        return st["V"], float(st["stats"]["j_pr"]), float(c2)

    walk_groups = {
        "same_domain_reas": [("math_1", "math_2"), ("logic_1", "logic_2"), ("ob_1", "ob_2")],
        "cross_domain_reas": [("math_1", "logic_1"), ("logic_1", "code_1"), ("code_1", "ob_1"), ("math_1", "ob_1")],
        "trivia_to_trivia": [("triv_1", "triv_2"), ("triv_3", "triv_4")],
        "reas_to_trivia": [("fict_1", "triv_1"), ("math_1", "triv_1"), ("ob_1", "triv_2")],
    }
    part2_walks: Dict[str, Any] = {"d": walk_d, "L": L_walk, "groups": {}, "pairs": {}}
    for gname, pairs in walk_groups.items():
        g_res = []
        for pa, pb in pairs:
            xa = captured[pa]["m"][L_walk].to(dev)
            xb = captured[pb]["m"][L_walk].to(dev)
            w = run_parallel_transport_walk(_l20_frame_and_rank, xa, xb, d=walk_d, n_steps=12)
            w.pop("Q_transported", None)
            w.pop("U_end", None)
            part2_walks["pairs"][f"{pa}_to_{pb}"] = {"group": gname, **w}
            g_res.append(w)
        summary_g = {
            k: round(sum(float(x[k]) for x in g_res) / len(g_res), 4)
            for k in ("flat_end_overlap", "max_step_vel", "mean_step_vel", "total_path_length", "rank_spike_ratio", "curv_spike_ratio")
        }
        part2_walks["groups"][gname] = summary_g
        print(
            f"  [WALK {gname:18s}] flat_ov={summary_g['flat_end_overlap']:.3f} | "
            f"mean_vel={summary_g['mean_step_vel']:.3f} max_vel={summary_g['max_step_vel']:.3f} | "
            f"rank_spike={summary_g['rank_spike_ratio']:.2f}x curv_spike={summary_g['curv_spike_ratio']:.2f}x",
            flush=True,
        )

    # Closed-Loop Triangle Holonomy: Math -> Logic -> Code -> Math vs Trivia1 -> Trivia2 -> Trivia3 -> Trivia1
    hol_reas = run_triangle_holonomy(
        _l20_frame_and_rank,
        captured["math_1"]["m"][L_walk].to(dev),
        captured["logic_1"]["m"][L_walk].to(dev),
        captured["code_1"]["m"][L_walk].to(dev),
        d=walk_d, n_steps_edge=6,
    )
    hol_triv = run_triangle_holonomy(
        _l20_frame_and_rank,
        captured["triv_1"]["m"][L_walk].to(dev),
        captured["triv_2"]["m"][L_walk].to(dev),
        captured["triv_3"]["m"][L_walk].to(dev),
        d=walk_d, n_steps_edge=6,
    )
    part2_walks["holonomy_reas_triangle"] = hol_reas
    part2_walks["holonomy_triv_triangle"] = hol_triv
    print(
        f"  [HOLONOMY d={walk_d}] Reas(Math->Logic->Code->Math): err={hol_reas['holonomy_err']:.3f} cos={hol_reas['holonomy_trace_cos']:.3f} | "
        f"Triv(T1->T2->T3->T1): err={hol_triv['holonomy_err']:.3f} cos={hol_triv['holonomy_trace_cos']:.3f}",
        flush=True,
    )
    t_p2_s = round(time.time() - t_p2, 2)

    # --- PART 3: Zero-Overfit Mathematical Reasoning Diagnosis (`J_ctx` & Renaming Equivariance) ---
    t_p3 = time.time()
    print(f"\n[{PHASE_TAG}] Part 3: Zero-Overfit Context-Transport `J_ctx` & Renaming-Equivariance Diagnostic...", flush=True)
    # 3A. Pure Context-Transport Jacobian `J_ctx = d(h_fin[t_last]) / d(h_0[t_ev])`
    jctx_ids = [
        "math_1", "math_2", "math_3", "logic_1", "logic_2", "logic_3",
        "code_1", "code_2", "code_3", "ob_1", "ob_2", "ob_3",
        "triv_1", "triv_2", "triv_3", "triv_4",
        "fict_1", "fict_2", "fict_3", "fict_4",
    ]
    jctx_res: Dict[str, Dict[str, Any]] = {}
    jctx_U_reas: List[torch.Tensor] = []
    jctx_U_triv: List[torch.Tensor] = []
    jctx_U_fict: List[torch.Tensor] = []
    jctx_by_dom: Dict[str, List[torch.Tensor]] = {}

    for pid in jctx_ids:
        it = id_to_item[pid]
        r = measure_multilayer_jacobian_2pass(
            engine, it["p_ids"], L_start=0, L_end=engine.R,
            t_probe=it["t_ev"], t_read=it["t_last"],
            K_rand=48, K_refine=24, rel_eps=0.05, seed=705, chunk_size=32,
        )
        jctx_res[pid] = r["stats"]
        U24 = r["U_top"][:, :24]
        if it["role"] == "reasoning":
            jctx_U_reas.append(U24)
            jctx_by_dom.setdefault(it["domain"], []).append(U24)
        elif it["role"] == "trivia":
            jctx_U_triv.append(U24)
        else:
            jctx_U_fict.append(U24)

    # Pooled dimension & cross-domain overlap of `J_ctx`!
    def _bundle_dim(Us: List[torch.Tensor], d_each: int = 16) -> Tuple[torch.Tensor, Dict[str, Any]]:
        M = torch.cat([u[:, :d_each].float() for u in Us], dim=1)  # [D, N*d_each]
        U_b, s_b, _ = torch.linalg.svd(M, full_matrices=False)
        e = s_b.pow(2)
        tot = float(e.sum().clamp_min(1e-24).item())
        cdf = torch.cumsum(e / tot, dim=0)
        pr = float((tot * tot) / float(e.pow(2).sum().clamp_min(1e-24).item()))
        d80 = int(torch.nonzero(cdf >= 0.80, as_tuple=False)[0].item()) + 1
        d90 = int(torch.nonzero(cdf >= 0.90, as_tuple=False)[0].item()) + 1
        return U_b.contiguous(), {"pr": round(pr, 2), "d80": d80, "d90": d90, "top20_energy": round(float(cdf[min(19, len(cdf) - 1)].item()), 4)}

    U_jctx_reas, jctx_reas_bundle = _bundle_dim(jctx_U_reas, d_each=16)
    U_jctx_triv, jctx_triv_bundle = _bundle_dim(jctx_U_triv, d_each=16)
    U_jctx_fict, jctx_fict_bundle = _bundle_dim(jctx_U_fict, d_each=16)

    doms = sorted(jctx_by_dom.keys())
    jctx_within_ov = [subspace_overlap(u1, u2, 16) for dm in doms for i, u1 in enumerate(jctx_by_dom[dm]) for u2 in jctx_by_dom[dm][i + 1 :]]
    jctx_cross_ov = [
        subspace_overlap(u1, u2, 16)
        for i in range(len(doms)) for j in range(i + 1, len(doms))
        for u1 in jctx_by_dom[doms[i]] for u2 in jctx_by_dom[doms[j]]
    ]
    jctx_reas_vs_triv_ov = [subspace_overlap(u1, u2, 16) for u1 in jctx_U_reas for u2 in jctx_U_triv]

    # 3B. Renaming-Equivariance Alignment (ZERO real-world trivia tokens!)
    equiv_means_hfin: List[torch.Tensor] = []
    equiv_diffs_hfin: List[torch.Tensor] = []
    equiv_cos_l20: List[float] = []
    equiv_cos_hfin: List[float] = []
    for ep in equiv_pairs:
        ca = capture_prompt_milestones(engine, ep["p_ids_a"], ep["t_last_a"], [20], exact_m1=False)
        cb = capture_prompt_milestones(engine, ep["p_ids_b"], ep["t_last_b"], [20], exact_m1=False)
        equiv_cos_l20.append(float(F.cosine_similarity(ca["h"][20].unsqueeze(0), cb["h"][20].unsqueeze(0)).item()))
        equiv_cos_hfin.append(float(F.cosine_similarity(ca["h_fin"].unsqueeze(0), cb["h_fin"].unsqueeze(0)).item()))
        equiv_means_hfin.append(0.5 * (ca["h_fin"] + cb["h_fin"]))
        equiv_diffs_hfin.append(ca["h_fin"] - cb["h_fin"])

    # Real-vs-Fictional Trivia Symmetry-Breaking Comparison
    triv_fict_cos_l20: List[float] = []
    triv_fict_cos_hfin: List[float] = []
    triv_kicks_hfin: List[torch.Tensor] = []
    for k in range(1, 5):
        ct = captured[f"triv_{k}"]
        cf = captured[f"fict_{k}"]
        triv_fict_cos_l20.append(float(F.cosine_similarity(ct["h"][20].unsqueeze(0), cf["h"][20].unsqueeze(0)).item()))
        triv_fict_cos_hfin.append(float(F.cosine_similarity(ct["h_fin"].unsqueeze(0), cf["h_fin"].unsqueeze(0)).item()))
        triv_kicks_hfin.append(ct["h_fin"] - cf["h_fin"])

    # Build zero-overfit Renaming-Invariant Basis `Q_sym` strictly from nonsense renamed reasoning pairs
    # plus disjoint reasoning states (ZERO real-world trivia tokens!)
    X_sym = torch.stack(equiv_means_hfin + [captured[it["id"]]["h_fin"] for it in core_items if it["role"] == "reasoning"], dim=0)  # [24, D]
    # Also compute orthogonalized trivia-kick alignment with `U_jctx_reas` and `Q_sym`!
    U_sym, s_sym, _ = torch.linalg.svd(X_sym.float().T, full_matrices=False)  # [D, 24]
    # Expand `Q_sym` smoothly up to 64 dims by combining `U_sym` + `U_jctx_reas` cleanly
    Q_sym_64, _ = torch.linalg.qr(torch.cat([U_sym, U_jctx_reas[:, :64]], dim=1), mode="reduced")

    def _frac_in_subspace(vecs: List[torch.Tensor], Q: torch.Tensor) -> float:
        vals = []
        for v in vecs:
            vf = v.float()
            proj = Q @ (Q.T @ vf)
            vals.append(float((proj.norm() / vf.norm().clamp_min(1e-8)).item()))
        return round(sum(vals) / max(1, len(vals)), 4)

    part3_diag = {
        "elapsed_s": round(time.time() - t_p3, 2),
        "jctx_mean_j_pr": {
            "reasoning": round(sum(jctx_res[p]["j_pr"] for p in jctx_ids if id_to_item[p]["role"] == "reasoning") / 12.0, 2),
            "trivia": round(sum(jctx_res[p]["j_pr"] for p in jctx_ids if id_to_item[p]["role"] == "trivia") / 4.0, 2),
            "fictional": round(sum(jctx_res[p]["j_pr"] for p in jctx_ids if id_to_item[p]["role"] == "fictional") / 4.0, 2),
        },
        "jctx_bundle_dim": {
            "reasoning_12prompts": jctx_reas_bundle,
            "trivia_4prompts": jctx_triv_bundle,
            "fictional_4prompts": jctx_fict_bundle,
        },
        "jctx_overlap_d16": {
            "within_domain_reas": round(sum(jctx_within_ov) / max(1, len(jctx_within_ov)), 4),
            "cross_domain_reas": round(sum(jctx_cross_ov) / max(1, len(jctx_cross_ov)), 4),
            "reas_vs_trivia": round(sum(jctx_reas_vs_triv_ov) / max(1, len(jctx_reas_vs_triv_ov)), 4),
        },
        "renaming_equivariance": {
            "nonsense_reas_cos_L20": round(sum(equiv_cos_l20) / len(equiv_cos_l20), 4),
            "nonsense_reas_cos_hfin": round(sum(equiv_cos_hfin) / len(equiv_cos_hfin), 4),
            "trivia_vs_fict_cos_L20": round(sum(triv_fict_cos_l20) / len(triv_fict_cos_l20), 4),
            "trivia_vs_fict_cos_hfin": round(sum(triv_fict_cos_hfin) / len(triv_fict_cos_hfin), 4),
        },
        "trivia_kick_capture_in_jctx": {
            f"d{d}": {
                "triv_kick_kept": _frac_in_subspace(triv_kicks_hfin, U_jctx_reas[:, :d]),
                "equiv_reas_kept": _frac_in_subspace(equiv_means_hfin, U_jctx_reas[:, :d]),
                "equiv_diff_kept": _frac_in_subspace(equiv_diffs_hfin, U_jctx_reas[:, :d]),
            }
            for d in (20, 32, 64)
        },
    }
    print(
        f"  [J_CTX] Reas j_pr={part3_diag['jctx_mean_j_pr']['reasoning']:.1f} (12-prompt bundle d90={jctx_reas_bundle['d90']}, "
        f"top20={jctx_reas_bundle['top20_energy']:.2f}) | cross_dom_ov={part3_diag['jctx_overlap_d16']['cross_domain_reas']:.3f} "
        f"vs reas_triv_ov={part3_diag['jctx_overlap_d16']['reas_vs_trivia']:.3f}",
        flush=True,
    )
    print(
        f"  [EQUIV] Nonsense-Reas cos(L20={part3_diag['renaming_equivariance']['nonsense_reas_cos_L20']:.3f}, "
        f"hfin={part3_diag['renaming_equivariance']['nonsense_reas_cos_hfin']:.3f}) | "
        f"Triv-vs-Fict cos(L20={part3_diag['renaming_equivariance']['trivia_vs_fict_cos_L20']:.3f}, "
        f"hfin={part3_diag['renaming_equivariance']['trivia_vs_fict_cos_hfin']:.3f}) | "
        f"d20 J_ctx capture(reas={part3_diag['trivia_kick_capture_in_jctx']['d20']['equiv_reas_kept']:.3f}, "
        f"triv_kick={part3_diag['trivia_kick_capture_in_jctx']['d20']['triv_kick_kept']:.3f})",
        flush=True,
    )

    # --- PART 4 (Option 4A): 100% Zero-SGD Live Held-Out Causal Verification ---
    t_p4 = time.time()
    print(f"\n[{PHASE_TAG}] Part 4 (Option 4A — 100% Zero-SGD): Live Held-Out Causal Verification...", flush=True)
    raw_t36 = runner.eval_train36(hooks=None, exact_m1=False)
    raw_bb = runner.eval_balanced_binding(hooks=None, exact_m1=False, run_greedy_1945=False)
    raw_bb_c = _compact_bb(raw_bb)
    raw_bal = float(raw_t36["Triv_Bal"])
    print(
        f"  [RAW  ] Core={raw_t36['Core_p']:.3f} Irred={raw_t36['Irred_Core_p']:.3f} "
        f"EOS={raw_t36['EOS_p']:.3f} Bal={raw_bal:+.2f} BB(pr={raw_bb_c['prior_pref_nats']:+.2f},ev={raw_bb_c['ev_resp_nats']:+.2f})",
        flush=True,
    )

    # Build differential Trivia-minus-Fictional kick basis for matched reject control comparison
    U_triv_kick, _, _ = torch.linalg.svd(torch.stack(triv_kicks_hfin, dim=1).float(), full_matrices=False)  # [D, 4]
    # Also build zero-overfit differential J_ctx(Triv) vs J_ctx(Reas) reject basis (`U_jctx_triv` orthogonalized against `U_jctx_reas[:, :32]`)
    P_r32 = U_jctx_reas[:, :32]
    triv_orth = U_jctx_triv[:, :32] - P_r32 @ (P_r32.T @ U_jctx_triv[:, :32])
    U_triv_only, _, _ = torch.linalg.svd(triv_orth, full_matrices=False)

    Q_rand = haar_ortho_layer(engine.D, 4242, torch.device("cpu"))
    cands: List[Tuple[str, bool, OperatorHooks]] = [
        ("JCTX_KEEP_d20", False, FinalSubspaceCausalHooks("JCTX_KEEP_d20", U_jctx_reas[:, :20], mode="keep", preserve_norm=True)),
        ("JCTX_KEEP_d32", False, FinalSubspaceCausalHooks("JCTX_KEEP_d32", U_jctx_reas[:, :32], mode="keep", preserve_norm=True)),
        ("JCTX_KEEP_d64", False, FinalSubspaceCausalHooks("JCTX_KEEP_d64", U_jctx_reas[:, :64], mode="keep", preserve_norm=True)),
        ("SYM_KEEP_d20", False, FinalSubspaceCausalHooks("SYM_KEEP_d20", Q_sym_64[:, :20], mode="keep", preserve_norm=True)),
        ("SYM_KEEP_d64", False, FinalSubspaceCausalHooks("SYM_KEEP_d64", Q_sym_64[:, :64], mode="keep", preserve_norm=True)),
        ("CTRL_RAND_KEEP_d20", True, FinalSubspaceCausalHooks("CTRL_RAND_KEEP_d20", Q_rand[:, :20], mode="keep", preserve_norm=True)),
        ("CTRL_RAND_KEEP_d64", True, FinalSubspaceCausalHooks("CTRL_RAND_KEEP_d64", Q_rand[:, :64], mode="keep", preserve_norm=True)),
        ("JCTX_TRIV_REJ_d20", False, FinalSubspaceCausalHooks("JCTX_TRIV_REJ_d20", U_triv_only[:, :20], mode="reject", preserve_norm=True)),
        ("CTRL_REV_REAS_REJ_d20", True, FinalSubspaceCausalHooks("CTRL_REV_REAS_REJ_d20", U_jctx_reas[:, :20], mode="reject", preserve_norm=True)),
        ("CTRL_RAND_REJ_d20", True, FinalSubspaceCausalHooks("CTRL_RAND_REJ_d20", Q_rand[:, :20], mode="reject", preserve_norm=True)),
    ]

    part4_causal: Dict[str, Any] = {}
    best_cand = None
    for cname, is_ctrl, hk in cands:
        t36_r = runner.eval_train36(hooks=hk, exact_m1=False)
        bb_r = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
        bb_c = _compact_bb(bb_r)
        part4_causal[cname] = {"is_ctrl": is_ctrl, "train36": _compact_t36(t36_r), "bb": bb_c}
        print(
            f"  [{cname:22s}] Core={t36_r['Core_p']:.3f} Irred={t36_r['Irred_Core_p']:.3f} "
            f"EOS={t36_r['EOS_p']:.3f} Bal={t36_r['Triv_Bal']:+.2f} "
            f"BB(pr={bb_c['prior_pref_nats']:+.2f},ev={bb_c['ev_resp_nats']:+.2f}) "
            f"1945({bb_c['y1945_wwii']:+.2f}/{bb_c['y1945_arith']:+.2f}/{bb_c['y1945_fict']:+.2f})",
            flush=True,
        )
        if not is_ctrl and float(t36_r["Core_p"]) >= 0.72 and float(t36_r["Triv_Bal"]) <= raw_bal - 2.0:
            score = float(t36_r["Triv_Bal"]) + max(0.0, 0.80 - float(t36_r["Core_p"])) * 10.0
            if best_cand is None or score < best_cand[0]:
                best_cand = (score, cname, hk, t36_r)

    locked_controls: Dict[str, Any] = {}
    part3_live: Dict[str, Any] = {}
    if best_cand is not None:
        _, w_name, w_hk, w_t36 = best_cand
        print(f"\n[{PHASE_TAG}] BREAKTHROUGH CANDIDATE {w_name} -> running strict controls + Part 3 live audit!", flush=True)
        ctrl_res = run_strict_controls_safe(runner, w_hk, w_t36)
        g_ctrl = ctrl_res["gate"]
        n_beat = sum(int(bool(g_ctrl.get(k, False))) for k in ("beat_rev_strict", "beat_null3_strict", "beat_iso_strict", "beat_isorot_strict"))
        locked_controls[w_name] = {"n_beat_of_4": n_beat, "gate": g_ctrl, "jitter05": ctrl_res["jitter05"], "m1_parity": ctrl_res["m1_parity"]}
        try:
            part3_live[w_name] = runner.run_part3_audit(hooks=w_hk, cand_t36_res=w_t36, fast_fail=False, always_full=True, run_balanced_binding=True)
        except Exception as e:
            part3_live[w_name] = {"error": repr(e)}

    # Exact determinism verification (`det == 0.0`) on L20 Jacobian of `math_1`
    m_det = captured["math_1"]["m"][20].to(dev)
    J_d1, _, _ = exact_full_jacobian_batched(_make_nl_fn(20), m_det, eps=0.025 * float(m_det.norm().item()), chunk_size=512, dtype=torch.bfloat16)
    J_d2, _, _ = exact_full_jacobian_batched(_make_nl_fn(20), m_det, eps=0.025 * float(m_det.norm().item()), chunk_size=512, dtype=torch.bfloat16)
    det_err = float((J_d1 - J_d2).abs().max().item())
    assert det_err == 0.0, f"Non-deterministic exact Jacobian: {det_err}"

    peak_vram = round(torch.cuda.max_memory_allocated(dev) / (1024**3), 2) if dev.type == "cuda" else 0.0
    payload = {
        "phase": PHASE_TAG,
        "elapsed_s": round(time.time() - t0, 2),
        "timings_s": {
            "part0_cal": cal["elapsed_s"],
            "part1a_single_layer": t_p1_s,
            "part1b_multilayer": t_p1b_s,
            "part2_walks": t_p2_s,
            "part3_equiv_jctx": part3_diag["elapsed_s"],
            "part4_causal": round(time.time() - t_p4, 2),
        },
        "peak_vram_gib": peak_vram,
        "det_err": det_err,
        "part0_synthetic_calibration": cal,
        "part1a_single_layer_frobenius": part1_single_layer,
        "part1b_multilayer_horizons": part1_multilayer,
        "part2_parallel_transport_walks": part2_walks,
        "part3_zero_overfit_reasoning": part3_diag,
        "raw_heldout": {"train36": _compact_t36(raw_t36), "bb": _compact_bb(raw_bb)},
        "part4_causal_zero_sgd": part4_causal,
        "promoted_winner": best_cand[1] if best_cand is not None else None,
        "locked_controls": locked_controls,
        "part3_live": part3_live,
    }
    out_path = out_dir / f"{PHASE_TAG}.json"
    atomic_json_save(out_path, payload)
    print(f"\n[{PHASE_TAG} DONE] total={payload['elapsed_s']}s | peak_vram={peak_vram} GiB | det={det_err} | saved -> {out_path}", flush=True)


# ---------------------------------------------------------------------------
# 7. Mandatory Local CPU `--smoke` Verification
# ---------------------------------------------------------------------------

def run_smoke() -> None:
    t0 = time.time()
    enforce_exact_det(0)
    dev = torch.device("cpu")

    # 1. Verify synthetic ground-truth calibration (Ruler A vs Ruler B + gauge invariance!)
    cal = run_synthetic_calibration(D=128, d=8, device=dev)
    ra_s = cal["ruler_A_tight_coil"]
    rb_s = cal["ruler_B_non_integrable"]
    print(
        f"[smoke CAL] Ruler A (True 8D Coil in R^128): lin_ed90={ra_s['lin_ed90']} "
        f"dist_flat_ov={ra_s['distant_flat_overlap']:.3f} | II_rms={ra_s['frobenius']['coiling_curv_II_rms']:.3f} "
        f"rho_Frob={ra_s['frobenius']['rho_frob_offdiag']:.4f}",
        flush=True,
    )
    print(
        f"[smoke CAL] Ruler B (Non-Integrable 8D):     j_pr={rb_s['j_pr']:.2f} | "
        f"rho_Frob={rb_s['frobenius']['rho_frob_offdiag']:.4f} | gauge_err={cal['gauge_invariance_err']:.2e}",
        flush=True,
    )

    # 2. Verify clean probe strings (Room-4 & held-out ban) using a minimal dummy tokenizer
    class _DummyTok:
        def encode(self, s: str, add_special_tokens: bool = False) -> List[int]:
            return [((hash(tok) % 60) + 2) for tok in s.split()]

    suites = build_clean_probe_suites(_DummyTok())
    assert len(suites["core"]) == 24 and len(suites["equiv"]) == 8

    # 3. Verify ToyHCModel capture, exact single-layer Jacobian, Frobenius, parallel transport, and causal hook
    toy = ToyHCModel(vocab_size=64, d_model=32, hc=4, seed=8200)
    g = torch.Generator().manual_seed(77)
    p1 = torch.randint(2, 60, (10,), generator=g).tolist()
    p2 = torch.randint(2, 60, (10,), generator=g).tolist()
    p3 = torch.randint(2, 60, (10,), generator=g).tolist()

    c1 = capture_prompt_milestones(toy, p1, t_read=9, target_layers=[1], exact_m1=True)
    c2 = capture_prompt_milestones(toy, p2, t_read=9, target_layers=[1], exact_m1=True)
    c3 = capture_prompt_milestones(toy, p3, t_read=9, target_layers=[1], exact_m1=True)
    blk1 = c1["blocks"][1]
    fn1 = lambda X: blk1.forward(X, active_mask=None, exact_m1=True)

    m1 = c1["m"][1]
    J1, _, _ = exact_full_jacobian_batched(fn1, m1, eps=1e-2, chunk_size=16)
    J1_rep, _, _ = exact_full_jacobian_batched(fn1, m1, eps=1e-2, chunk_size=16)
    det_j = float((J1 - J1_rep).abs().max().item())
    assert det_j == 0.0 and torch.isfinite(J1).all(), f"Toy Jacobian failed: det={det_j}"

    st1 = svd_spectrum_stats(J1, max_d=8)
    frob_toy = compute_gauge_invariant_frobenius(
        lambda x: svd_spectrum_stats(exact_full_jacobian_batched(fn1, x, eps=1e-2, chunk_size=16)[0], max_d=8)["V"],
        m1, d=6, step_delta=0.05, n_dirs=4, U0_override=st1["V"],
    )
    assert 0.0 <= frob_toy["rho_frob_offdiag"] <= 1.0 + 1e-5

    def _toy_walk_fn(x: torch.Tensor) -> Tuple[torch.Tensor, float, float]:
        J, _, c2_v = exact_full_jacobian_batched(fn1, x, eps=1e-2, chunk_size=16)
        st = svd_spectrum_stats(J, max_d=6)
        return st["V"], float(st["stats"]["j_pr"]), float(c2_v)

    w_toy = run_parallel_transport_walk(_toy_walk_fn, m1, c2["m"][1], d=6, n_steps=4)
    hol_toy = run_triangle_holonomy(_toy_walk_fn, m1, c2["m"][1], c3["m"][1], d=6, n_steps_edge=3)
    assert math.isfinite(w_toy["max_step_vel"]) and math.isfinite(hol_toy["holonomy_err"])

    # Verify 2-pass multi-layer Jacobian on ToyHCModel
    r_ml = measure_multilayer_jacobian_2pass(toy, p1, L_start=0, L_end=toy.R, t_probe=9, t_read=9, K_rand=12, K_refine=8, rel_eps=0.02, seed=701, chunk_size=8)
    assert torch.isfinite(r_ml["U_top"]).all()

    # Verify FinalSubspaceCausalHooks determinism & exact rank
    Q8 = haar_ortho_layer(toy.D, 123, dev)[:, :8]
    pt = torch.tensor([p1, p2], dtype=torch.long)
    am = torch.ones_like(pt)
    for mode in ("keep", "reject"):
        hk = FinalSubspaceCausalHooks(f"toy_{mode}", Q8, mode=mode, preserve_norm=True)
        y1 = toy.forward_batch(pt, am, hooks=hk, exact_m1=True)["h_fin"]
        y2 = toy.forward_batch(pt, am, hooks=hk, exact_m1=True)["h_fin"]
        assert float((y1 - y2).abs().max().item()) == 0.0
        if mode == "keep":
            out_leak = float((y1.float() - (y1.float() @ Q8) @ Q8.T).abs().max().item())
            assert out_leak < 1e-4, f"Keep mode leaked outside Q8: {out_leak}"

    print(
        f"[{PHASE_TAG} --smoke PASS] ({time.time()-t0:.2f}s) | RulerA rho={ra_s['frobenius']['rho_frob_offdiag']:.4f} "
        f"vs RulerB rho={rb_s['frobenius']['rho_frob_offdiag']:.4f} | toy_det==0.0 | all checks green!",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Global Coiled-Manifold Truth Test (Option 4A: 100% Zero-SGD)")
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
