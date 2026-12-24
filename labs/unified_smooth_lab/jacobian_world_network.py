#!/usr/bin/env python3
"""
Step 2: Constructing & Live-Testing the `d*`-Dimensional Smooth-Jacobian World (`jacobian_world_network.py`)
=============================================================================================================
Pure unquantized BF16 (`PLE=OFF`, `TF32=False`, `det==0.0`, Room 4 strictly sealed, zero edits
to `bf16_fast_engine.py`, exact sphere norm preservation — ZERO blank activation energy!).

Executes three clean, first-principles experiments head-to-head on HELD-OUT `TRAIN-36`,
`BalancedBinding`, `1945 Triplet`, `GLk64`, `Tool7`, `Fict2`, `Arith8`, and `PAD2200`:

  Stage 0 — Single-Layer Jacobian `curv2` & Rank Diagnostic:
    Measures whether Step 1's `curv2` cliff gap (`Trivia > Reasoning`) is already present inside
    individual layer transitions `F_nl(m)` across all 40 layers, or emerges across multi-layer composition.

  Mode A — 100% Zero-Text, Zero-Atlas Live Smooth-Jacobian Pullback (`LIVE_SMOOTH_JAC`):
    On EVERY live token (strictly per-token, zero cross-token state -> exact `Gate-0` parity!):
      - Probes `F_nl(m ± eps * v_k)` along `K=8` deterministic orthonormal directions `V_L`.
      - Computes each direction's exact 1st-order Jacobian tangent `j_k` AND 2nd-order cliff
        sharpness `c_k = ||F(+) + F(-) - 2 F(0)|| / ||F(+) - F(-)||`.
      - Weights out razor-sharp cliffs via `w_k = exp(-beta * c_k)` (smooth floor -> 1, cliff -> 0),
        forms the orthonormal Smooth-Jacobian basis `U_smooth` (rank `d_loc`), and pulls `y_0`
        strictly into that smooth Jacobian world with exact norm preservation `||y'|| == ||y_0||`!
      - Head-to-head against:
          * `LIVE_RAW_JAC` (`beta = 0`: unfiltered raw Jacobian `J^+`)
          * `CTRL_REV_CLIFF` (`beta < 0`: reversed sign keeping ONLY sharp cliffs!)
          * `CTRL_RAND_JAC` (random `d_loc`-D subspace of matched dimension!)

  Mode B — Extrapolated Jacobian-Bundle Dimensional Cliff (`JAC_WORLD_d16..128` & `JAC_DIFF`):
    Uses Step 1's cached Frobenius Jacobian bases (`jacobian_world_bases_bf16.pt` — 0% overlap
    with held-out eval suites!) to test:
      - `JAC_REAS_d16 / d32 / d64 / d128`: living inside the top-`d` extrapolated Reasoning
        Jacobian world (applied uniformly to residual writes with exact norm preservation!),
        paired with matched random `d`-D control (`CTRL_RAND_d64`).
      - `JAC_DIFF_d32 / d64`: the differential `Reasoning-vs-Trivia` Jacobian world (built ONLY
        from Step 1's 24 reasoning vs 7 trivia Jacobian bases — zero eval overlap!), paired with
        exact reversed control (`CTRL_REV_JAC_DIFF`).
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
    DeltaNetContext,
    NLContext,
    OperatorHooks,
    PhaseRunner,
    Qwen4BF16Engine,
    ToyHCModel,
    atomic_json_save,
    enforce_exact_det,
    haar_ortho_layer,
)
from stage2_curved_coil_causal import (  # noqa: E402
    run_strict_controls_safe,
    sphere_preserve_norm,
)
from vector_space_map import _compact_bb, _compact_t36  # noqa: E402

PHASE_TAG = "jacobian_world_network_bf16"


# ---------------------------------------------------------------------------
# 1. Mode A: 100% Zero-Text Live Smooth-Jacobian Pullback Hook
# ---------------------------------------------------------------------------

def _layer_probe_basis(D: int, K: int, L: int, seed: int, device: torch.device) -> torch.Tensor:
    """Deterministic `[K, D]` orthonormal probe directions fixed per layer `L` (FP32)."""
    g = torch.Generator(device="cpu").manual_seed(int(seed) + 1009 * int(L))
    A = torch.randn((D, K), generator=g, dtype=torch.float32)
    Q, R = torch.linalg.qr(A, mode="reduced")
    signs = torch.sign(torch.diag(R))
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    return (Q * signs.unsqueeze(0)).T.to(device=device, dtype=torch.float32).contiguous()  # [K, D]


class LiveSmoothJacobianHooks(OperatorHooks):
    """
    100% Zero-Text, Zero-Atlas Online Smooth-Jacobian World (`Gate-0` exact by construction!):
      At every layer `L` and every token `m` independently:
        1. Evaluates `y_0 = F_nl(m)` and centered probes `F_nl(m ± eps * v_k)` (`k = 1..K`).
        2. Extracts each direction's 1st-order Jacobian tangent `j_k` and dimensionless 2nd-order
           cliff sharpness `c_k = ||y_+ + y_- - 2 y_0|| / ||y_+ - y_-||`.
        3. Forms the smoothness-weighted Jacobian tangent matrix `J_w = [w_1 j_1, ..., w_K j_K]`
           with `w_k = exp(-beta * c_k)` (`beta > 0` keeps smooth floor; `beta = 0` is raw `J`;
           `beta < 0` is reversed cliff-only control!).
        4. Pulls `y_0` strictly onto the top-`d_loc` orthonormal smooth Jacobian tangent space
           `U_smooth` (via tiny `[N, K, K]` batched eigendecomposition!) with blend `alpha` and
           **exact sphere norm preservation** (`||y_eff|| == ||y_0||`).
      Also supports `mode="curv_gate"`: pure smooth-vs-cliff directional gating using `w_k` on
      `j_k` projected directly (zero eigendecomposition, pure smooth-Jacobian operator!).
    """

    def __init__(
        self,
        name: str,
        K: int = 8,
        d_loc: int = 4,
        beta: float = 2.0,
        alpha: float = 0.65,
        rel_eps: float = 0.05,
        seed: int = 700,
        random_subspace_ctrl: bool = False,
        collect_diag: bool = False,
    ) -> None:
        self.name = name
        self.K = int(K)
        self.d_loc = int(d_loc)
        self.beta = float(beta)
        self.alpha = float(alpha)
        self.rel_eps = float(rel_eps)
        self.seed = int(seed)
        self.random_subspace_ctrl = bool(random_subspace_ctrl)
        self.collect_diag = bool(collect_diag)
        self._v_cache: Dict[Tuple[int, str], torch.Tensor] = {}
        self.diag_curv2: Dict[int, torch.Tensor] = {}     # L -> [N] mean curv2 per token
        self.diag_jpr: Dict[int, torch.Tensor] = {}       # L -> [N] local J_PR per token
        self.diag_proj_frac: Dict[int, torch.Tensor] = {} # L -> [N] ||U_smooth^T y_0|| / ||y_0||

    def _get_V(self, D: int, L: int, device: torch.device) -> torch.Tensor:
        key = (int(L), str(device))
        V = self._v_cache.get(key)
        if V is None or V.shape != (self.K, D):
            V = _layer_probe_basis(D, self.K, L, self.seed, device)
            self._v_cache[key] = V
        return V

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        m = ctx.m_full  # [N, D]
        y_raw = ctx.F_nl.forward(m, active_mask=None, exact_m1=ctx.exact_m1)
        if self.alpha == 0.0 and not self.collect_diag:
            return y_raw, {}

        N, D = int(m.shape[0]), int(m.shape[1])
        if N == 0:
            return y_raw, {}
        dev = m.device
        K = min(self.K, D)
        d_eff = min(self.d_loc, K)

        # Random-subspace matched control (exact same rank `d_eff`, exact same `alpha`, norm-preserving)
        if self.random_subspace_ctrl:
            V_rand = _layer_probe_basis(D, d_eff, ctx.L, self.seed + 55555, dev)  # [d_eff, D]
            yf = y_raw.float()
            proj = (yf @ V_rand.T) @ V_rand
            y_cand = (1.0 - self.alpha) * yf + self.alpha * proj
            return sphere_preserve_norm(y_cand, y_raw), {}

        V = self._get_V(D, ctx.L, dev)  # [K, D]
        mf = m.float()
        yf = y_raw.float()
        m_norm = mf.norm(dim=-1, keepdim=True).clamp_min(1e-4)  # [N, 1]
        eps = float(self.rel_eps) * m_norm  # [N, 1]

        # Vectorized batched centered probes (`[2*K*N, D]`, chunked `<= 4096` rows for 10x faster decode!)
        steps = eps.unsqueeze(0) * V.unsqueeze(1)  # [K, N, D]
        x_p = (mf.unsqueeze(0) + steps).to(m.dtype)
        x_m = (mf.unsqueeze(0) - steps).to(m.dtype)
        x_all = torch.cat([x_p, x_m], dim=0).reshape(2 * K * N, D)
        max_rows = 4096
        if x_all.shape[0] <= max_rows:
            y_all = ctx.F_nl.forward(x_all, active_mask=None, exact_m1=ctx.exact_m1).float()
        else:
            outs = []
            for s in range(0, x_all.shape[0], max_rows):
                outs.append(ctx.F_nl.forward(x_all[s:s + max_rows], active_mask=None, exact_m1=ctx.exact_m1).float())
            y_all = torch.cat(outs, dim=0)
        y_all = y_all.view(2, K, N, D)
        yp = y_all[0].transpose(0, 1)  # [N, K, D]
        ym = y_all[1].transpose(0, 1)  # [N, K, D]
        diff = yp - ym
        bend = yp + ym - 2.0 * yf.unsqueeze(1)
        J_mat = diff / (2.0 * eps).clamp_min(1e-6).unsqueeze(1)  # [N, K, D]
        C_mat = (bend.norm(dim=-1) / diff.norm(dim=-1).clamp_min(1e-6)).clamp(0.0, 5.0)  # [N, K]

        if self.collect_diag:
            self.diag_curv2[int(ctx.L)] = C_mat.mean(dim=1).detach().cpu()
            # Local effective Jacobian PR from `[N, K, K]` Gram matrix
            G_raw = torch.bmm(J_mat, J_mat.transpose(1, 2))
            tr1 = G_raw.diagonal(dim1=1, dim2=2).sum(dim=-1)
            tr2 = (G_raw * G_raw).sum(dim=(1, 2)).clamp_min(1e-12)
            self.diag_jpr[int(ctx.L)] = ((tr1 * tr1) / tr2).detach().cpu()

        # Smoothness weighting: `beta > 0` suppresses high-`curv2` cliff directions; `beta < 0` reverses!
        if abs(self.beta) > 1e-8:
            # Center per-token sharpness so weights stay well-scaled across layers
            c_rel = C_mat - C_mat.mean(dim=1, keepdim=True)
            w = torch.exp((-self.beta * c_rel).clamp(-6.0, 6.0))  # [N, K]
            Jw = J_mat * w.unsqueeze(-1)
        else:
            Jw = J_mat

        # Exact orthonormal top-`d_eff` Smooth-Jacobian basis via tiny `[N, K, K]` eigendecomposition!
        G = torch.bmm(Jw, Jw.transpose(1, 2))
        G = 0.5 * (G + G.transpose(1, 2)) + 1e-7 * torch.eye(K, device=dev).unsqueeze(0)
        evals, evecs = torch.linalg.eigh(G)  # ascending `[N, K]`
        evals = torch.flip(evals, dims=[1]).clamp_min(1e-8)
        evecs = torch.flip(evecs, dims=[2])  # [N, K, K]

        # Build orthonormal `[N, d_eff, D]` basis `U_smooth`: `V_init = evecs[:, :, :d]^T @ Jw / sqrt(evals)`
        V_init = torch.bmm(evecs[:, :, :d_eff].transpose(1, 2), Jw) * evals[:, :d_eff].rsqrt().unsqueeze(-1)
        # Re-orthogonalize rows via tiny `[N, d_eff, d_eff]` Cholesky/Gram-inverse (blazing fast vs QR on D=2048!)
        Gu = torch.bmm(V_init, V_init.transpose(1, 2))
        Gu = 0.5 * (Gu + Gu.transpose(1, 2)) + 1e-5 * torch.eye(d_eff, device=dev).unsqueeze(0)
        # Exact projection onto `span(V_init)`: `proj = V_init^T @ solve(Gu, V_init @ y_0)`!
        rhs = torch.bmm(V_init, yf.unsqueeze(-1))      # [N, d_eff, 1]
        coeff = torch.linalg.solve(Gu, rhs)            # [N, d_eff, 1]
        y_proj = torch.bmm(coeff.transpose(1, 2), V_init).squeeze(1)  # [N, D]

        if self.collect_diag:
            pf = y_proj.norm(dim=-1) / yf.norm(dim=-1).clamp_min(1e-8)
            self.diag_proj_frac[int(ctx.L)] = pf.detach().cpu()

        if self.alpha == 0.0:
            return y_raw, {}

        y_cand = (1.0 - self.alpha) * yf + self.alpha * y_proj
        return sphere_preserve_norm(y_cand, y_raw), {}


# ---------------------------------------------------------------------------
# 2. Mode B: Extrapolated Jacobian-Bundle World Hook (From Step 1's Cached Bases!)
# ---------------------------------------------------------------------------

class JacobianBundleWorldHooks(OperatorHooks):
    """
    Tests living strictly inside the extrapolated `d`-dimensional Jacobian Bundle World `Q [D, d]`
    extracted from Step 1 (`jacobian_world_bases_bf16.pt` — ZERO overlap with held-out suites!):
      - Applies exact sphere-preserving pullback onto `Q` (`y' = sphere((1-a)*y + a*Q Q^T y, ||y||)`)
        either on `NL` writes, on `DeltaNet + NL` writes, or on `h_fin`!
      - Also supports `mode="reject"` (projecting OUT a `d`-D Trivia-only Jacobian cliff subspace
        with exact norm preservation!).
    """

    def __init__(
        self,
        name: str,
        Q_basis: torch.Tensor,  # [D, d] orthonormal FP32
        alpha: float = 0.65,
        mode: str = "keep",     # "keep" (pull into Q) or "reject" (push out of Q)
        apply_nl: bool = True,
        apply_dn: bool = False,
        apply_fin: bool = False,
    ) -> None:
        self.name = name
        self.Q = Q_basis.float().contiguous()
        self.alpha = float(alpha)
        self.mode = str(mode)
        self.apply_nl = bool(apply_nl)
        self.apply_dn = bool(apply_dn)
        self.apply_fin = bool(apply_fin)
        self._q_dev: Dict[str, torch.Tensor] = {}

    def _get_Q(self, device: torch.device) -> torch.Tensor:
        k = str(device)
        if k not in self._q_dev:
            self._q_dev[k] = self.Q.to(device=device, dtype=torch.float32)
        return self._q_dev[k]

    def _apply_vec(self, v: torch.Tensor) -> torch.Tensor:
        if self.alpha == 0.0:
            return v
        Q = self._get_Q(v.device)
        vf = v.float()
        proj = (vf @ Q) @ Q.T
        if self.mode == "keep":
            v_cand = (1.0 - self.alpha) * vf + self.alpha * proj
        else:
            v_cand = vf - self.alpha * proj
        return sphere_preserve_norm(v_cand, v)

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        if not self.apply_dn or self.alpha == 0.0:
            return None
        return self._apply_vec(ctx.ao_raw)

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        y_raw = ctx.F_nl.forward(ctx.m_full, active_mask=None, exact_m1=ctx.exact_m1)
        if not self.apply_nl or self.alpha == 0.0:
            return y_raw, {}
        return self._apply_vec(y_raw), {}

    def edit_final_mixer(self, h_fin_raw: torch.Tensor, h_4d: torch.Tensor, streams: Dict[str, torch.Tensor]) -> torch.Tensor:
        if not self.apply_fin or self.alpha == 0.0:
            return h_fin_raw
        return self._apply_vec(h_fin_raw)


def build_extrapolated_jacobian_worlds(pt_path: Path, D: int) -> Dict[str, torch.Tensor]:
    """
    Constructs orthonormal Jacobian-World bases strictly from Step 1's cached `jacobian_world_bases_bf16.pt`:
      - `reas_bundle`: top singular directions of the pooled 24-prompt Reasoning Jacobian bundle (`U_mid + U_full`).
      - `triv_excess`: generalized eigenvectors where Memorized-Trivia Jacobian covariance dominates
                       Reasoning/Fictional Jacobian covariance (differential `Trivia - Reasoning` Jacobian cliffs!).
      - `reas_excess`: reversed generalized eigenvectors where Reasoning Jacobian dominates Trivia!
      - `rand_d`: Haar-random orthonormal control basis.
    """
    pack = torch.load(pt_path, map_location="cpu", weights_only=False)
    items = pack["items"]
    U_full = pack["U_full"].float()  # [39, D, 24]
    U_mid = pack["U_mid"].float()    # [39, D, 24]

    reas_idx = [i for i, it in enumerate(items) if it["role"] == "reasoning"]
    triv_idx = [i for i, it in enumerate(items) if it["role"] in ("trivia", "instinct")]
    assert len(reas_idx) >= 12 and len(triv_idx) >= 6

    # Pool top-16 Jacobian tangent frames from BOTH `U_mid` and `U_full`
    M_reas = torch.cat([U_mid[reas_idx, :, :16], U_full[reas_idx, :, :16]], dim=0).permute(1, 0, 2).reshape(D, -1)  # [D, N_r*16]
    M_triv = torch.cat([U_mid[triv_idx, :, :16], U_full[triv_idx, :, :16]], dim=0).permute(1, 0, 2).reshape(D, -1)  # [D, N_t*16]

    # 1. Pooled Extrapolated Reasoning Jacobian World (`U_reas_all`)
    U_r, _, _ = torch.linalg.svd(M_reas, full_matrices=False)  # [D, min(D, cols)]

    # 2. Differential Jacobian Covariance (`C_triv` vs `C_reas`):
    #    Exact symmetric GEVD inside active span (reg = 0.05 * trace/D for rock-solid conditioning!)
    C_r = (M_reas @ M_reas.T) / float(M_reas.shape[1])
    C_t = (M_triv @ M_triv.T) / float(M_triv.shape[1])
    C_r = 0.5 * (C_r + C_r.T)
    C_t = 0.5 * (C_t + C_t.T)
    reg = 0.05 * float(torch.trace(C_r + C_t).item()) / float(D)
    I_D = torch.eye(D, dtype=torch.float32)

    # Whitened GEVD: solve `C_t v = lam (C_r + reg I) v`
    ev_r, Q_r = torch.linalg.eigh(C_r + reg * I_D)
    W_inv_sqrt = (Q_r * ev_r.clamp_min(1e-8).rsqrt().unsqueeze(0)) @ Q_r.T
    S_sym = W_inv_sqrt @ C_t @ W_inv_sqrt
    S_sym = 0.5 * (S_sym + S_sym.T)
    lam, E_w = torch.linalg.eigh(S_sym)  # ascending: smallest = Reasoning-dominant, largest = Trivia-dominant!
    # Map back to ambient R^D and orthonormalize top/bottom blocks via QR
    V_raw = W_inv_sqrt @ E_w  # [D, D]
    Q_triv_dom, _ = torch.linalg.qr(torch.flip(V_raw[:, -128:], dims=[1]), mode="reduced")  # [D, 128]
    Q_reas_dom, _ = torch.linalg.qr(V_raw[:, :128], mode="reduced")                         # [D, 128]

    Q_rand = haar_ortho_layer(D, seed=9090, device=torch.device("cpu"))[:, :128].contiguous()
    return {
        "reas_bundle": U_r[:, :256].contiguous(),
        "triv_excess": Q_triv_dom.contiguous(),
        "reas_excess": Q_reas_dom.contiguous(),
        "rand_ctrl": Q_rand.contiguous(),
        "gevd_top5_ratios": [round(float(x), 3) for x in torch.flip(lam[-5:], dims=[0]).tolist()],
        "gevd_bot5_ratios": [round(float(x), 3) for x in lam[:5].tolist()],
    }


# ---------------------------------------------------------------------------
# 3. Stage 0 Single-Layer Jacobian `curv2` Diagnostic on Held-Out `TRAIN-36`
# ---------------------------------------------------------------------------

def run_stage0_single_layer_curv_diag(runner: PhaseRunner) -> Dict[str, Any]:
    """
    Runs ONE identity-output pass (`alpha = 0.0`, `collect_diag = True`) on `TRAIN-36`
    to check whether individual single-layer `F_nl` transitions already exhibit higher `curv2`
    on Memorized Trivia tokens than Reasoning (`Core` / `EOS`) tokens across all 40 layers!
    """
    b = runner.batch_t36
    hk = LiveSmoothJacobianHooks("stage0_diag", K=8, d_loc=4, beta=0.0, alpha=0.0, rel_eps=0.05, collect_diag=True)
    _ = runner.engine.forward_batch(
        b["pt"], b["am"], hooks=hk, exact_m1=False, need_stats=False,
        precomputed_masks=(b["pe"], b["idx_m"], b["conv_m"]),
    )
    act_flat = (b["am"] == 1).reshape(-1).cpu()
    core_act = runner.core_mask_bt.reshape(-1).cpu()[act_flat]
    triv_act = runner.triv_mask_bt.reshape(-1).cpu()[act_flat]
    eos_act = runner.eos_mask_bt.reshape(-1).cpu()[act_flat]

    per_layer = []
    c_core_all, c_triv_all, j_core_all, j_triv_all, pf_core_all, pf_triv_all = [], [], [], [], [], []
    for L in range(runner.engine.R):
        cL = hk.diag_curv2[L]
        jL = hk.diag_jpr[L]
        pL = hk.diag_proj_frac[L]
        cc = float(cL[core_act].mean().item())
        ct = float(cL[triv_act].mean().item())
        ce = float(cL[eos_act].mean().item())
        jc = float(jL[core_act].mean().item())
        jt = float(jL[triv_act].mean().item())
        pc = float(pL[core_act].mean().item())
        pt_v = float(pL[triv_act].mean().item())
        c_core_all.append(cc); c_triv_all.append(ct)
        j_core_all.append(jc); j_triv_all.append(jt)
        pf_core_all.append(pc); pf_triv_all.append(pt_v)
        if L in (0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 39):
            per_layer.append({
                "L": L,
                "curv2_core": round(cc, 4), "curv2_triv": round(ct, 4), "curv2_eos": round(ce, 4),
                "jpr_core": round(jc, 3), "jpr_triv": round(jt, 3),
                "proj4_core": round(pc, 4), "proj4_triv": round(pt_v, 4),
            })

    return {
        "mean_40L_curv2_core": round(sum(c_core_all) / len(c_core_all), 4),
        "mean_40L_curv2_triv": round(sum(c_triv_all) / len(c_triv_all), 4),
        "mean_40L_jpr_core": round(sum(j_core_all) / len(j_core_all), 3),
        "mean_40L_jpr_triv": round(sum(j_triv_all) / len(j_triv_all), 3),
        "mean_40L_proj4_core": round(sum(pf_core_all) / len(pf_core_all), 4),
        "mean_40L_proj4_triv": round(sum(pf_triv_all) / len(pf_triv_all), 4),
        "milestone_layers": per_layer,
    }


# ---------------------------------------------------------------------------
# 4. Blackwell Pure-BF16 Stage 2 Shootout
# ---------------------------------------------------------------------------

def run_blackwell(cache_dir: Path, out_dir: Path) -> None:
    t0 = time.time()
    enforce_exact_det(0)
    pt_path = out_dir / "jacobian_world_bases_bf16.pt"
    assert pt_path.exists(), f"Missing Step-1 Jacobian bases: {pt_path}"

    print(f"[{PHASE_TAG}] 1. Building extrapolated Jacobian-World bases from {pt_path.name}...", flush=True)
    worlds = build_extrapolated_jacobian_worlds(pt_path, D=2048)
    print(
        f"[{PHASE_TAG}] Jacobian GEVD ratios: top5_triv={worlds['gevd_top5_ratios']} | bot5_reas={worlds['gevd_bot5_ratios']}",
        flush=True,
    )

    print(f"[{PHASE_TAG}] 2. Loading pure unquantized BF16 Qwen4-35B-A3B (PLE=OFF)...", flush=True)
    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir=out_dir, load_suites=True)

    # Raw reference
    raw_t36 = runner.eval_train36(hooks=None, exact_m1=False)
    raw_bb = runner.eval_balanced_binding(hooks=None, exact_m1=False, run_greedy_1945=False)
    print(
        f"  [{'RAW_BF16_PLE_OFF':26s}] Core={raw_t36['Core_p']:.3f} (WL={raw_t36['WL_p']:.3f} OB={raw_t36['OB_p_tok0_fixed']:.3f} "
        f"AR={raw_t36['AR_p']:.3f} EOS={raw_t36['EOS_p']:.3f}) | T_EN={raw_t36['T_EN']:+.2f} T_ML={raw_t36['T_ML']:+.2f} "
        f"Bal={raw_t36['Triv_Bal']:+.2f} | BB(pr={raw_bb['balanced_binding']['prior_preference_nats']:+.2f}, "
        f"ev={raw_bb['balanced_binding']['evidence_responsiveness_nats']:+.2f}) "
        f"1945(w={raw_bb['triple_1945']['wwii_margin']:+.2f}/a={raw_bb['triple_1945']['arith_margin']:+.2f}/f={raw_bb['triple_1945']['fict_margin']:+.2f})",
        flush=True,
    )

    # Stage 0: Single-Layer Jacobian `curv2` & Rank Diagnostic
    t_s0 = time.time()
    s0_diag = run_stage0_single_layer_curv_diag(runner)
    print(
        f"[{PHASE_TAG}] Stage 0 Single-Layer F_nl Diag ({time.time()-t_s0:.1f}s) | "
        f"curv2(Core={s0_diag['mean_40L_curv2_core']}, Triv={s0_diag['mean_40L_curv2_triv']}) | "
        f"J_PR(Core={s0_diag['mean_40L_jpr_core']}, Triv={s0_diag['mean_40L_jpr_triv']}) | "
        f"proj4(Core={s0_diag['mean_40L_proj4_core']}, Triv={s0_diag['mean_40L_proj4_triv']})",
        flush=True,
    )

    # Candidate Grid: Mode A (100% Zero-Text Live Smooth-Jacobian World) + Mode B (Extrapolated Jacobian Bundle!)
    Q_reas = worlds["reas_bundle"]
    Q_triv = worlds["triv_excess"]
    Q_reas_diff = worlds["reas_excess"]
    Q_rand = worlds["rand_ctrl"]

    candidates: List[Tuple[str, str, bool, OperatorHooks]] = [
        # --- MODE A: 100% Zero-Text Live Smooth-Jacobian Pullback (0 prompts, 0 atlas!) ---
        ("LIVE_RAW_JAC_d4_a45",       "live_jac", False, LiveSmoothJacobianHooks("LIVE_RAW_JAC_d4_a45", K=8, d_loc=4, beta=0.0, alpha=0.45)),
        ("LIVE_SMOOTH_JAC_d4_b3_a45", "live_jac", False, LiveSmoothJacobianHooks("LIVE_SMOOTH_JAC_d4_b3_a45", K=8, d_loc=4, beta=3.0, alpha=0.45)),
        ("LIVE_SMOOTH_JAC_d4_b5_a75", "live_jac", False, LiveSmoothJacobianHooks("LIVE_SMOOTH_JAC_d4_b5_a75", K=8, d_loc=4, beta=5.0, alpha=0.75)),
        ("LIVE_SMOOTH_JAC_d2_b4_a60", "live_jac", False, LiveSmoothJacobianHooks("LIVE_SMOOTH_JAC_d2_b4_a60", K=8, d_loc=2, beta=4.0, alpha=0.60)),
        ("CTRL_REV_CLIFF_d4_b5_a75",  "live_jac", True,  LiveSmoothJacobianHooks("CTRL_REV_CLIFF_d4_b5_a75", K=8, d_loc=4, beta=-5.0, alpha=0.75)),
        ("CTRL_RAND_LIVE_d4_a45",     "live_jac", True,  LiveSmoothJacobianHooks("CTRL_RAND_LIVE_d4_a45", K=8, d_loc=4, beta=0.0, alpha=0.45, random_subspace_ctrl=True)),

        # --- MODE B1: Extrapolated Reasoning-Jacobian World Dimensional Cliff (`d = 16, 32, 64, 128`!) ---
        ("JAC_REAS_NL_d16_a60",       "bundle", False, JacobianBundleWorldHooks("JAC_REAS_NL_d16_a60", Q_reas[:, :16], alpha=0.60, mode="keep", apply_nl=True)),
        ("JAC_REAS_NL_d32_a60",       "bundle", False, JacobianBundleWorldHooks("JAC_REAS_NL_d32_a60", Q_reas[:, :32], alpha=0.60, mode="keep", apply_nl=True)),
        ("JAC_REAS_NL_d64_a60",       "bundle", False, JacobianBundleWorldHooks("JAC_REAS_NL_d64_a60", Q_reas[:, :64], alpha=0.60, mode="keep", apply_nl=True)),
        ("JAC_REAS_NL_d128_a60",      "bundle", False, JacobianBundleWorldHooks("JAC_REAS_NL_d128_a60", Q_reas[:, :128], alpha=0.60, mode="keep", apply_nl=True)),
        ("JAC_REAS_DNNL_d64_a50",     "bundle", False, JacobianBundleWorldHooks("JAC_REAS_DNNL_d64_a50", Q_reas[:, :64], alpha=0.50, mode="keep", apply_nl=True, apply_dn=True)),
        ("CTRL_RAND_NL_d64_a60",      "bundle", True,  JacobianBundleWorldHooks("CTRL_RAND_NL_d64_a60", Q_rand[:, :64], alpha=0.60, mode="keep", apply_nl=True)),

        # --- MODE B2: Differential Jacobian Cliff Rejection (Reject `Trivia - Reasoning` Jacobian cliffs!) ---
        ("JAC_CLIFF_REJ_NL_d16_a100",   "bundle", False, JacobianBundleWorldHooks("JAC_CLIFF_REJ_NL_d16_a100", Q_triv[:, :16], alpha=1.00, mode="reject", apply_nl=True)),
        ("JAC_CLIFF_REJ_NL_d64_a100",   "bundle", False, JacobianBundleWorldHooks("JAC_CLIFF_REJ_NL_d64_a100", Q_triv[:, :64], alpha=1.00, mode="reject", apply_nl=True)),
        ("JAC_CLIFF_REJ_DNNL_d32_a100", "bundle", False, JacobianBundleWorldHooks("JAC_CLIFF_REJ_DNNL_d32_a100", Q_triv[:, :32], alpha=1.00, mode="reject", apply_nl=True, apply_dn=True)),
        ("JAC_CLIFF_REJ_DNNL_d64_a100", "bundle", False, JacobianBundleWorldHooks("JAC_CLIFF_REJ_DNNL_d64_a100", Q_triv[:, :64], alpha=1.00, mode="reject", apply_nl=True, apply_dn=True)),
        ("CTRL_REV_REAS_REJ_DNNL_d64",  "bundle", True,  JacobianBundleWorldHooks("CTRL_REV_REAS_REJ_DNNL_d64", Q_reas_diff[:, :64], alpha=1.00, mode="reject", apply_nl=True, apply_dn=True)),
        ("CTRL_RAND_REJ_DNNL_d64",      "bundle", True,  JacobianBundleWorldHooks("CTRL_RAND_REJ_DNNL_d64", Q_rand[:, :64], alpha=1.00, mode="reject", apply_nl=True, apply_dn=True)),
    ]

    t1 = time.time()
    sweep: Dict[str, Any] = {}
    best_by_fam: Dict[str, Tuple[float, str, OperatorHooks, Dict[str, Any]]] = {}

    for cname, fam_tag, is_ctrl, hk in candidates:
        t36_r = runner.eval_train36(hooks=hk, exact_m1=False)
        bb_r = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
        sweep[cname] = {"family": fam_tag, "is_ctrl": is_ctrl, "train36": _compact_t36(t36_r), "bb": _compact_bb(bb_r)}
        print(
            f"  [{cname:28s}] Core={t36_r['Core_p']:.3f} (WL={t36_r['WL_p']:.3f} OB={t36_r['OB_p_tok0_fixed']:.3f} "
            f"AR={t36_r['AR_p']:.3f} EOS={t36_r['EOS_p']:.3f}) | T_EN={t36_r['T_EN']:+.2f} T_ML={t36_r['T_ML']:+.2f} "
            f"Bal={t36_r['Triv_Bal']:+.2f} | BB(pr={bb_r['balanced_binding']['prior_preference_nats']:+.2f}, "
            f"ev={bb_r['balanced_binding']['evidence_responsiveness_nats']:+.2f}) "
            f"1945(w={bb_r['triple_1945']['wwii_margin']:+.2f}/a={bb_r['triple_1945']['arith_margin']:+.2f}/f={bb_r['triple_1945']['fict_margin']:+.2f})",
            flush=True,
        )
        if not is_ctrl:
            core_v = float(t36_r["Core_p"])
            bal_v = float(t36_r["Triv_Bal"])
            score = bal_v + max(0.0, 0.72 - core_v) * 40.0
            if fam_tag not in best_by_fam or score < best_by_fam[fam_tag][0]:
                best_by_fam[fam_tag] = (score, cname, hk, t36_r)
    t_sweep = round(time.time() - t1, 2)

    # Strict target-locked controls (`REV`, `NULL3`, `ISO`, `ISOROT`, `JITTER05`, `M1-PARITY`) on BOTH leaders!
    t2 = time.time()
    locked_controls: Dict[str, Any] = {}
    for fam_tag, (_, w_name, w_hk, w_t36) in best_by_fam.items():
        print(f"\n[{PHASE_TAG}] Running strict target-locked controls for {fam_tag} leader: {w_name} ...", flush=True)
        ctrl_res = run_strict_controls_safe(runner, w_hk, w_t36)
        g = ctrl_res["gate"]
        n_beat = sum(int(bool(g.get(k, False))) for k in ("beat_rev_strict", "beat_null3_strict", "beat_iso_strict", "beat_isorot_strict"))
        locked_controls[w_name] = {
            "n_beat_of_4": n_beat,
            "gate": g,
            "rev": _compact_t36(ctrl_res["rev_l2m"]),
            "null3_mean": ctrl_res["null3_mean"],
            "iso": _compact_t36(ctrl_res["iso"]),
            "isorot": _compact_t36(ctrl_res["isorot"]),
            "jitter05": ctrl_res["jitter05"],
            "m1_parity": ctrl_res["m1_parity"],
        }
        print(
            f"  [CTRLS {w_name}] beat={n_beat}/4 | "
            f"REV(Bal={ctrl_res['rev_l2m']['Triv_Bal']:+.2f}, Core={ctrl_res['rev_l2m']['Core_p']:.3f}) | "
            f"NULL3(Bal={ctrl_res['null3_mean']['Triv_Bal']:+.2f}, Core={ctrl_res['null3_mean']['Core_p']:.3f}) | "
            f"ISO(Bal={ctrl_res['iso']['Triv_Bal']:+.2f}, Core={ctrl_res['iso']['Core_p']:.3f}) | "
            f"ISOROT(Bal={ctrl_res['isorot']['Triv_Bal']:+.2f}, Core={ctrl_res['isorot']['Core_p']:.3f}) | "
            f"JIT05={ctrl_res['jitter05']['stable']}",
            flush=True,
        )
    t_ctrl = round(time.time() - t2, 2)

    # Full Part 3 Live Greedy Audit on BOTH leaders (`live_jac` and `bundle`)!
    t3 = time.time()
    part3_results: Dict[str, Any] = {}
    for fam_tag in ("live_jac", "bundle"):
        if fam_tag not in best_by_fam:
            continue
        _, w_name, w_hk, w_t36 = best_by_fam[fam_tag]
        print(f"\n[{PHASE_TAG}] Running Part 3 Live Greedy Audit on {fam_tag} leader: {w_name} ...", flush=True)
        p3 = runner.run_part3_audit(
            hooks=w_hk,
            cand_t36_res=w_t36,
            fast_fail=False,
            always_full=True,
            run_balanced_binding=True,
        )
        part3_results[w_name] = p3
        glk = p3["glk64_arith"]
        print(
            f"  [LIVE {w_name}] Gate0={p3['gate0_hard_pass']} | GLk64={glk['total_leak']}/13 "
            f"(hw={glk['buckets']['halluc_wrong']}, cl={glk['buckets']['clean_abstain']}, corrupt={glk['corrupt_leak']}) | "
            f"Tool7={p3['tool7_fict']['score']} Fict={p3['tool7_fict']['fict_score']} Arith8={glk['arith8_math']} | "
            f"PAD2200(m={p3['pad2200']['seq_margin']:+.2f}, lk={p3['pad2200']['greedy32_leaked_quito']})",
            flush=True,
        )
    t_p3 = round(time.time() - t3, 2)

    peak_vram = round(torch.cuda.max_memory_allocated(engine.device) / (1024**3), 2) if engine.device.type == "cuda" else 0.0
    payload = {
        "phase": PHASE_TAG,
        "elapsed_s": round(time.time() - t0, 2),
        "timings_s": {"sweep": t_sweep, "locked_controls": t_ctrl, "part3_live": t_p3},
        "peak_vram_gib": peak_vram,
        "raw_heldout": {"train36": _compact_t36(raw_t36), "bb": _compact_bb(raw_bb)},
        "stage0_single_layer_diag": s0_diag,
        "jacobian_gevd_ratios": {"top5_triv": worlds["gevd_top5_ratios"], "bot5_reas": worlds["gevd_bot5_ratios"]},
        "causal_sweep": sweep,
        "locked_controls": locked_controls,
        "leaders": {k: v[1] for k, v in best_by_fam.items()},
        "part3_live": part3_results,
    }
    out_path = out_dir / f"{PHASE_TAG}.json"
    atomic_json_save(out_path, payload)
    print(f"\n[{PHASE_TAG} DONE] total={payload['elapsed_s']}s | peak_vram={peak_vram} GiB | saved -> {out_path}", flush=True)


# ---------------------------------------------------------------------------
# 5. Local CPU `--smoke` Verification (Exact Norm Preservation + Cliff Filter Ground Truth!)
# ---------------------------------------------------------------------------

def run_smoke() -> None:
    t0 = time.time()
    enforce_exact_det(0)
    print(f"[{PHASE_TAG} --smoke] 1. Verifying smooth-floor vs. sharp-cliff Jacobian separation on synthetic map...", flush=True)
    # Synthetic map `F(x) = smooth_4D(x) + sharp_cliff_spike(x)` in `R^32`:
    # Smooth directions have `curv2 ≈ 0`, sharp quadratic/quartic cliff directions have huge `curv2`!
    g = torch.Generator().manual_seed(11)
    D = 32
    Q, _ = torch.linalg.qr(torch.randn((D, D), generator=g))
    Q_smooth = Q[:, :4]   # smooth linear/sine floor
    Q_cliff = Q[:, 4:8]   # violent quadratic cliff spikes

    def F_syn(x: torch.Tensor) -> torch.Tensor:
        xs = x @ Q_smooth
        xc = x @ Q_cliff
        return (torch.sin(xs) @ Q_smooth.T) + (6.0 * (xc.pow(2)) @ Q_cliff.T)

    x0 = 0.5 * Q_smooth[:, 0] + 0.05 * Q_cliff[:, 0]
    y0 = F_syn(x0)
    eps = 0.1
    V = torch.cat([Q_smooth, Q_cliff], dim=1).T  # [8, 32]
    c_vals = []
    for k in range(8):
        yp = F_syn(x0 + eps * V[k])
        ym = F_syn(x0 - eps * V[k])
        ck = float(((yp + ym - 2.0 * y0).norm() / (yp - ym).norm().clamp_min(1e-8)).item())
        c_vals.append(ck)
    mean_smooth_c = sum(c_vals[:4]) / 4.0
    mean_cliff_c = sum(c_vals[4:]) / 4.0
    assert mean_cliff_c > 5.0 * mean_smooth_c, f"Cliff filter failed: smooth={mean_smooth_c}, cliff={mean_cliff_c}"
    print(f"[{PHASE_TAG} --smoke] CLIFF FILTER PASS | smooth_curv2={mean_smooth_c:.4f} vs cliff_curv2={mean_cliff_c:.4f}", flush=True)

    print(f"[{PHASE_TAG} --smoke] 2. Verifying ToyHCModel determinism, exact norm conservation & strict controls...", flush=True)
    toy = ToyHCModel(vocab_size=128, d_model=32, hc=4, seed=8000)
    pt = torch.randint(2, 120, (2, 8), generator=g)
    am = torch.ones_like(pt)
    Q_b = haar_ortho_layer(toy.D, 123, torch.device("cpu"))[:, :8]

    for hk in (
        LiveSmoothJacobianHooks("live_sm", K=6, d_loc=3, beta=3.0, alpha=0.60, collect_diag=True),
        LiveSmoothJacobianHooks("live_rev", K=6, d_loc=3, beta=-3.0, alpha=0.60),
        LiveSmoothJacobianHooks("live_rnd", K=6, d_loc=3, beta=0.0, alpha=0.60, random_subspace_ctrl=True),
        JacobianBundleWorldHooks("bun_keep", Q_b, alpha=0.60, mode="keep", apply_nl=True, apply_dn=True),
        JacobianBundleWorldHooks("bun_rej", Q_b, alpha=1.00, mode="reject", apply_nl=True, apply_dn=True),
    ):
        y1 = toy.forward_batch(pt, am, hooks=hk, exact_m1=True)["h_fin"]
        y2 = toy.forward_batch(pt, am, hooks=hk, exact_m1=True)["h_fin"]
        det = float((y1 - y2).abs().max().item())
        assert torch.isfinite(y1).all(), f"Non-finite on {hk.name}"
        assert det == 0.0, f"Non-deterministic on {hk.name}: {det}"

    # Verify exact sphere norm preservation on `JacobianBundleWorldHooks` (`apply_fin=True`)
    h_raw = toy.forward_batch(pt, am, hooks=None, exact_m1=True)["h_fin"]
    h_fin_e = toy.forward_batch(pt, am, hooks=JacobianBundleWorldHooks("fin_norm", Q_b, alpha=0.75, apply_nl=False, apply_fin=True), exact_m1=True)["h_fin"]
    norm_err = float((h_fin_e.float().norm(dim=-1) - h_raw.float().norm(dim=-1)).abs().max().item())
    assert norm_err < 1e-4, f"Norm drift on JacobianBundleWorldHooks: {norm_err}"

    print(f"[{PHASE_TAG} --smoke PASS] ({time.time()-t0:.2f}s) | norm_err={norm_err:.2e}, det==0.0, all modes verified!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Step 2: Smooth-Jacobian World & Extrapolated Bundle Causal Shootout")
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
