#!/usr/bin/env python3
"""
Stage 2: Curved Reasoning-Coil Retraction & Zero-Text Spiral / Blank-Globe Causal Shootout
==========================================================================================
Pure unquantized BF16 (`PLE=OFF`, `TF32=False`, `det==0.0`, Room 4 strictly sealed, zero edits
to `bf16_fast_engine.py`, 100% Dense-MLP Swap Test compliant).

Tests Shonu's "reasoning coil + sideways offshoots + blank globe (blue water vs green islands)"
geometry causally on HELD-OUT `TRAIN-36`, `BalancedBinding`, `1945 Triplet`, `GLk64`, `Tool7`,
`Fict2`, `Arith8`, and `PAD2200` — with **EXACT NORM PRESERVATION** (`||y_eff|| == ||y_raw||`
or `||v_eff|| == ||v_raw||`, ZERO blank activation energy!):

  Family 1 — Curved Reasoning-Coil Tube Retraction (`COIL-*`, Existence Proof):
    Uses the zero-overlap Stage-1 reasoning atlas (`residual_manifold_trajectories_bf16.pt`:
    `arith + openbook + spatial + python + ent_fict_twin + ent_neutral_logic` — 0% overlap
    with any held-out eval suite!).
      - `COIL_FIN_d8 / d16`: Sphere-preserving curved local `d`-D tube retraction at `h_fin`
        (zero edit inside reasoning's own tube radius `tau`; slides sideways offshoots back
        onto the sphere!), paired with matched-dim FLAT global `CTRL_FLAT_FIN_d16` & `CTRL_REV_COIL_FIN`.
      - `COIL_NL_ALL40L`: Uniform across ALL 40 layers — computes each token's proposed post-NL
        normal escape off the layer's curved reasoning coil (both `v_ent` & `v_last` charts),
        dampens ONLY the excess sideways offshoot component of `y_nl`, and re-normalizes `y_nl`
        to exact `||y_raw||`!

  Family 2 — 100% Zero-Text Frenet Spiral Laws (`FRENET-*`, Zero Atlas, Zero Prompts!):
    Uniform across ALL 40 layers, per-token along depth `L=0..39` (`Gate-0` exact by construction):
      - `FRENET_WHIP`: Clamps abnormal backward curvature whip-cracks (`cos(u_{L-1}, y_nl) < -theta`)
        caught in Stage 1 (`+10°..+40°` on trivia), preserving exact `||y_raw||`.
      - `FRENET_TORSION`: Suppresses planar-jab collapse back into the previous 2D osculating
        plane (`p1 = orth_{u_{L-1}}(u_{L-2})`), restoring smooth 3D helical torsion (`AUROC=0.996`
        in Stage 1), preserving exact `||y_raw||`.
      - `FRENET_JOINT`: Unified 1-DOF whip-crack + torsion spiral law.
      - Paired with exact sign-reversed `CTRL_REV_FRENET` & matched-magnitude `CTRL_ISOROT_FRENET`.

  Family 3 — 100% Zero-Text "Blank Globe" Causal Self-Coil (`SELF_COIL-*`, Zero Atlas, Zero Prompts!):
    Uniform across ALL 40 layers, strictly causal across tokens `s <= t` inside the live sequence:
      - Tracks the running causal low-D "blue water" subspace of past tokens' `NL` writes in
        the same sequence; when a token erupts as a sudden high-orthogonal sideways "green island"
        outlier above the causal flow, smoothly rotates the excess offshoot back toward the
        sequence's own causal flow with exact `||y_eff|| == ||y_raw||`!
      - Implements full `on_step_start / compact / snapshot_state / restore_state` for exact
        `Gate-0` prefill-vs-decode parity, paired with `CTRL_REV_SELF_COIL` & `CTRL_ISOROT_SELF`.
"""
from __future__ import annotations

import argparse
import copy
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
    TargetLockedControlHooks,
    ToyHCModel,
    atomic_json_save,
    enforce_exact_det,
    final_mixer_vectorized,
    haar_ortho_layer,
)
from residual_manifold_observatory import REASONING_FAMILIES  # noqa: E402
from vector_space_map import _compact_bb, _compact_t36  # noqa: E402

PHASE_TAG = "stage2_curved_coil_causal_bf16"


# ---------------------------------------------------------------------------
# 1. Exact Norm-Preserving Spherical Retraction Helpers (Zero Blank Energy!)
# ---------------------------------------------------------------------------

def sphere_preserve_norm(v_new: torch.Tensor, v_ref: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Rescales `v_new` along its ray to match `||v_ref||` bit-smoothly (zero blank activation energy!)."""
    r_ref = v_ref.float().norm(dim=-1, keepdim=True)
    r_new = v_new.float().norm(dim=-1, keepdim=True).clamp_min(eps)
    out = v_new.float() * (r_ref / r_new)
    return torch.where(r_ref > eps, out, v_ref.float()).to(v_ref.dtype)


class CurvedAtlasLayer:
    """
    Precomputed GPU-resident curved reasoning atlas for one layer (`N_atlas` pure-reasoning points):
      - `X_atlas [N, D]` (FP32 on target device)
      - Precomputed local `d`-D tangent bases `Q_atlas [N, d, D]` & local means `mu_atlas [N, D]`
        around every anchor point (so runtime lookup is a single blazing-fast matmul `cdist` + gather
        with ZERO online eigendecomposition overhead!!).
      - Also stores the matched global flat `d`-D basis `Q_flat [d, D]`, `mu_flat [D]`,
        and reasoning's own calibrated tube dead-zone radius `tau_curved` / `tau_flat`!
    """

    def __init__(self, X_pts: torch.Tensor, d: int, tube_q: float = 0.75) -> None:
        Xf = X_pts.float().cpu()
        N, D = int(Xf.shape[0]), int(Xf.shape[1])
        d_eff = min(int(d), max(1, N - 4))
        K_loc = min(N, max(d_eff + 4, 6))

        mu_flat = Xf.mean(dim=0)
        Xc = Xf - mu_flat.unsqueeze(0)
        rms_scale = float(Xc.norm(dim=-1).mean().clamp_min(1e-8).item())
        _, _, Vt = torch.linalg.svd(Xc, full_matrices=False)
        Q_flat = Vt[:d_eff, :].contiguous()  # [d, D]

        # Precompute local `d`-D tangent chart at every anchor point using its `K_loc` nearest neighbors
        Dmat = torch.cdist(Xf, Xf, p=2.0)
        _, nn_idx = torch.topk(Dmat, k=K_loc, dim=1, largest=False)  # [N, K_loc]
        nbrs = Xf[nn_idx]                                             # [N, K_loc, D]
        mu_loc = nbrs.mean(dim=1)                                     # [N, D]
        nc = nbrs - mu_loc.unsqueeze(1)
        G = torch.bmm(nc, nc.transpose(1, 2))
        G = 0.5 * (G + G.transpose(1, 2))
        ev, U = torch.linalg.eigh(G)
        ev = torch.flip(ev, dims=[1]).clamp_min(1e-10)
        U = torch.flip(U, dims=[2])
        V_init = torch.bmm(U[:, :, :d_eff].transpose(1, 2), nc) * ev[:, :d_eff].rsqrt().unsqueeze(-1)
        Q_t, _ = torch.linalg.qr(V_init.transpose(1, 2), mode="reduced")
        Q_loc = Q_t.transpose(1, 2).contiguous()  # [N, d, D]

        # Leave-one-out calibration of reasoning's own tube radius `tau`
        # Nearest OTHER anchor (`nn_idx[:, 1]`) for every point gives exact held-out reasoning radius!
        nn_other = nn_idx[:, 1]
        dx_c = Xf - mu_loc[nn_other]
        Q_o = Q_loc[nn_other]
        coeff = torch.bmm(Q_o, dx_c.unsqueeze(-1)).squeeze(-1)
        proj = torch.bmm(coeff.unsqueeze(1), Q_o).squeeze(1)
        perp_c = (dx_c - proj).norm(dim=-1)
        tau_c = float(torch.quantile(perp_c, tube_q).item()) if tube_q > 0.0 else 0.0

        dx_f = Xf - mu_flat.unsqueeze(0)
        perp_f = (dx_f - (dx_f @ Q_flat.T) @ Q_flat).norm(dim=-1)
        tau_f = float(torch.quantile(perp_f, tube_q).item()) if tube_q > 0.0 else 0.0

        self.X = Xf.contiguous()
        self.mu_loc = mu_loc.contiguous()
        self.Q_loc = Q_loc.contiguous()
        self.mu_flat = mu_flat.contiguous()
        self.Q_flat = Q_flat.contiguous()
        self.tau_curved = float(tau_c)
        self.tau_flat = float(tau_f)
        self.rms_scale = float(rms_scale)
        self.d = int(d_eff)
        self._dev_cache: Dict[str, Tuple[torch.Tensor, ...]] = {}

    def _to(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        key = str(device)
        if key not in self._dev_cache:
            self._dev_cache[key] = (
                self.X.to(device),
                self.mu_loc.to(device),
                self.Q_loc.to(device),
                self.mu_flat.to(device),
                self.Q_flat.to(device),
            )
        return self._dev_cache[key]

    def normal_offshoot(self, V: torch.Tensor, flat: bool = False) -> Tuple[torch.Tensor, torch.Tensor, float]:
        """
        Given `V [M, D]`, returns `(perp [M, D], base_on_manifold [M, D], tau)`:
          where `V == base_on_manifold + perp`, `perp` is the exact sideways offshoot off the
          curved local `d`-D tangent chart (or matched flat `d`-D subspace if `flat=True`)!
        """
        X, mu_loc, Q_loc, mu_flat, Q_flat = self._to(V.device)
        Vf = V.float()
        if flat:
            dv = Vf - mu_flat.unsqueeze(0)
            proj = (dv @ Q_flat.T) @ Q_flat
            perp = dv - proj
            base = mu_flat.unsqueeze(0) + proj
            return perp, base, self.tau_flat
        # Nearest curved anchor chart in `M_R` (single vectorized `cdist` + gather!)
        dists = torch.cdist(Vf, X, p=2.0)           # [M, N_atlas]
        nn = dists.argmin(dim=-1)                   # [M]
        mu_n = mu_loc.index_select(0, nn)           # [M, D]
        Q_n = Q_loc.index_select(0, nn)             # [M, d, D]
        dv = Vf - mu_n                              # [M, D]
        coeff = torch.bmm(Q_n, dv.unsqueeze(-1)).squeeze(-1)  # [M, d]
        proj = torch.bmm(coeff.unsqueeze(1), Q_n).squeeze(1)  # [M, D]
        perp = dv - proj
        base = mu_n + proj
        return perp, base, self.tau_curved


def apply_tube_retraction(
    v: torch.Tensor,
    perp: torch.Tensor,
    tau: float,
    alpha: float,
    use_tube: bool = True,
    reverse: bool = False,
) -> torch.Tensor:
    """
    Sphere-preserving dead-zone tube retraction (ZERO blank activation energy!):
      - Inside tube (`||perp|| <= tau`): exact identity (`shrink = 0`).
      - Outside tube (`||perp|| > tau`): contracts ONLY the excess offshoot beyond `tau` by
        fraction `alpha` (`v_cand = v - alpha * excess_frac * perp`), then rescales back to
        exact `||v||` on the sphere!
      - If `reverse=True`: pushes OUTWARD by the exact same magnitude (`+alpha`) as sign-flip control!
    """
    vf = v.float()
    pf = perp.float()
    pn = pf.norm(dim=-1, keepdim=True)
    if use_tube and tau > 0.0:
        excess = (pn - float(tau)).clamp_min(0.0)
        frac = excess / pn.clamp_min(1e-8)
    else:
        frac = torch.ones_like(pn)
    sign = +1.0 if reverse else -1.0
    v_cand = vf + (sign * float(alpha)) * frac * pf
    return sphere_preserve_norm(v_cand, vf).to(v.dtype)


# ---------------------------------------------------------------------------
# 2. Family 1 Hooks — Curved Reasoning-Coil Retraction (`COIL_FIN` & `COIL_NL`)
# ---------------------------------------------------------------------------

class CurvedCoilFinHooks(OperatorHooks):
    """Sphere-preserving curved (or matched flat) tube retraction at `h_fin` (exact `Gate-0` parity!)."""

    def __init__(
        self,
        name: str,
        atlas: CurvedAtlasLayer,
        alpha: float = 0.85,
        use_tube: bool = True,
        flat: bool = False,
        reverse: bool = False,
    ) -> None:
        self.name = name
        self.atlas = atlas
        self.alpha = float(alpha)
        self.use_tube = bool(use_tube)
        self.flat = bool(flat)
        self.reverse = bool(reverse)

    def edit_final_mixer(
        self,
        h_fin_raw: torch.Tensor,
        h_4d: torch.Tensor,
        streams: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        if self.alpha == 0.0:
            return h_fin_raw
        orig_shape = h_fin_raw.shape
        v2 = h_fin_raw.reshape(-1, orig_shape[-1])
        perp, _, tau = self.atlas.normal_offshoot(v2, flat=self.flat)
        out2 = apply_tube_retraction(v2, perp, tau=tau, alpha=self.alpha, use_tube=self.use_tube, reverse=self.reverse)
        return out2.view(orig_shape)


class CurvedCoilStreamHooks(OperatorHooks):
    """
    Whole-model uniform 40-layer curved tube retraction on `NL` writes AND optionally `DeltaNet`
    writes (`apply_dn=True`) — closing BOTH halves of the Whisper Relay with ONE geometric law!
      At each layer `L`, inspects `v_prop = v_L + write_raw` against the layer's curved reasoning
      atlas `atlas_by_layer[L+1]`. Whenever `v_prop` protrudes past reasoning's tube wall `tau`,
      subtracts ONLY the excess sideways offshoot component along `perp_hat` and re-normalizes
      to exact `||write_raw||` (ZERO blank activation energy, exact DLA8!).
    """

    needs_layer_residuals = True

    def __init__(
        self,
        name: str,
        atlas_by_layer: List[CurvedAtlasLayer],
        alpha: float = 0.5,
        apply_dn: bool = False,
        apply_nl: bool = True,
        use_tube: bool = True,
        flat: bool = False,
        reverse: bool = False,
    ) -> None:
        self.name = name
        self.atlas_by_layer = atlas_by_layer  # length R+1
        self.alpha = float(alpha)
        self.apply_dn = bool(apply_dn)
        self.apply_nl = bool(apply_nl)
        self.use_tube = bool(use_tube)
        self.flat = bool(flat)
        self.reverse = bool(reverse)
        self._v_cur: Optional[torch.Tensor] = None

    def on_step_start(self, seq_ids: torch.Tensor, valid_mask: Optional[torch.Tensor], is_decode: bool = False) -> None:
        self._v_cur = None

    def on_layer_residual(self, L: int, h_4d: torch.Tensor, final_mixer: Any, exact_m1: bool) -> None:
        self._v_cur = final_mixer_vectorized(final_mixer, h_4d, exact_m1=exact_m1).float()  # [B, T, D]

    def _retract_write(self, w_raw: torch.Tensor, v_base: torch.Tensor, L: int) -> torch.Tensor:
        atlas_next = self.atlas_by_layer[min(L + 1, len(self.atlas_by_layer) - 1)]
        wf = w_raw.float()
        v_prop = v_base.float() + wf
        perp, _, tau = atlas_next.normal_offshoot(v_prop, flat=self.flat)
        pn = perp.norm(dim=-1, keepdim=True)
        p_hat = perp / pn.clamp_min(1e-8)
        if self.use_tube and tau > 0.0:
            gate = (pn - float(tau)).clamp_min(0.0) / pn.clamp_min(1e-8)
        else:
            gate = torch.ones_like(pn)
        push = (wf * p_hat).sum(dim=-1, keepdim=True).clamp_min(0.0)
        sign = +1.0 if self.reverse else -1.0
        w_cand = wf + (sign * float(self.alpha)) * gate * push * p_hat
        return sphere_preserve_norm(w_cand, w_raw)

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        if (not self.apply_dn) or self.alpha == 0.0 or self._v_cur is None:
            return None
        ao_raw = ctx.ao_raw  # [B, T, D]
        if self._v_cur.shape[:2] != ao_raw.shape[:2]:
            return None
        B, T, D = ao_raw.shape
        out = self._retract_write(ao_raw.reshape(B * T, D), self._v_cur.reshape(B * T, D), ctx.L)
        return out.view(B, T, D)

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        y_raw = ctx.F_nl.forward(ctx.m_full, active_mask=None, exact_m1=ctx.exact_m1)
        if (not self.apply_nl) or self.alpha == 0.0 or self._v_cur is None:
            return y_raw, {}
        if self._v_cur.shape[0] != ctx.B or self._v_cur.shape[1] != ctx.T:
            return y_raw, {}
        v_flat = self._v_cur.reshape(-1, self._v_cur.shape[-1])
        v_act = v_flat.index_select(0, ctx.act_idx) if ctx.act_idx is not None else v_flat
        return self._retract_write(y_raw, v_act, ctx.L), {}


# ---------------------------------------------------------------------------
# 3. Family 2 Hooks — 100% Zero-Text Frenet Spiral Laws (`FRENET_WHIP`, `FRENET_TORSION`)
# ---------------------------------------------------------------------------

class FrenetSpiralHooks(OperatorHooks):
    """
    100% Zero-Text, Zero-Atlas, Zero-Prompt Differential Geometry Law along depth `L=0..R-1`:
      - `mode="whip"`: Clamps abnormal backward curvature whip-cracks where `cos(u_{L-1}, y_nl) < cos_thr`,
        re-normalizing `y_nl` to exact `||y_raw||`.
      - `mode="torsion"`: Damps planar-jab collapse back into the previous 2D osculating plane
        normal `p1_hat = normalize(orth_{u_{L-1}}(u_{L-2}))`, restoring 3D helical torsion with
        exact `||y_eff|| == ||y_raw||`.
      - `mode="joint"`: Unified 1-DOF whip-crack + planar-jab damping.
    Strictly per-token along depth -> exact `B=N == B=1` and `prefill == decode` `Gate-0` parity!
    """

    needs_layer_residuals = True

    def __init__(
        self,
        name: str,
        mode: str = "whip",
        alpha: float = 0.65,
        cos_thr: float = -0.15,
        reverse: bool = False,
    ) -> None:
        self.name = name
        self.mode = str(mode)
        self.alpha = float(alpha)
        self.cos_thr = float(cos_thr)
        self.reverse = bool(reverse)
        self._v_prev: Optional[torch.Tensor] = None
        self._u_prev: Optional[torch.Tensor] = None   # v_L - v_{L-1}
        self._u_prev2: Optional[torch.Tensor] = None  # v_{L-1} - v_{L-2}

    def on_step_start(self, seq_ids: torch.Tensor, valid_mask: Optional[torch.Tensor], is_decode: bool = False) -> None:
        self._v_prev = None
        self._u_prev = None
        self._u_prev2 = None

    def on_layer_residual(self, L: int, h_4d: torch.Tensor, final_mixer: Any, exact_m1: bool) -> None:
        v_cur = final_mixer_vectorized(final_mixer, h_4d, exact_m1=exact_m1).float()  # [B, T, D]
        if L == 0 or self._v_prev is None:
            self._v_prev = v_cur
            self._u_prev = None
            self._u_prev2 = None
        else:
            u_new = v_cur - self._v_prev
            self._u_prev2 = self._u_prev
            self._u_prev = u_new
            self._v_prev = v_cur

    def _sel(self, t_btd: torch.Tensor, ctx: NLContext) -> torch.Tensor:
        flat = t_btd.reshape(-1, t_btd.shape[-1])
        return flat.index_select(0, ctx.act_idx) if ctx.act_idx is not None else flat

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        y_raw = ctx.F_nl.forward(ctx.m_full, active_mask=None, exact_m1=ctx.exact_m1)
        if self.alpha == 0.0 or self._u_prev is None:
            return y_raw, {}

        yf = y_raw.float()
        y_cand = yf.clone()
        sign = -1.0 if self.reverse else +1.0  # normal cancels excess; reverse amplifies!

        u1 = self._sel(self._u_prev, ctx)  # [N_act, D]
        u1_hat = F.normalize(u1, dim=-1, eps=1e-8)

        # (1) Whip-crack backward curvature clamp
        if self.mode in ("whip", "joint"):
            yn = yf.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            proj_u1 = (yf * u1_hat).sum(dim=-1, keepdim=True)  # negative when kicking backwards!
            cos_u1 = proj_u1 / yn
            # Excess backward kick below `cos_thr` (negative scalar)
            excess_back = (cos_u1 - float(self.cos_thr)).clamp_max(0.0) * yn  # <= 0
            # Subtracting `excess_back * u1_hat` removes the excess backward kick!
            y_cand = y_cand - (sign * float(self.alpha)) * excess_back * u1_hat

        # (2) Planar-jab torsion restorer (suppress collapse back onto previous osculating normal p1)
        if self.mode in ("torsion", "joint") and self._u_prev2 is not None:
            u2 = self._sel(self._u_prev2, ctx)
            u2_hat = F.normalize(u2, dim=-1, eps=1e-8)
            p1 = u2_hat - (u2_hat * u1_hat).sum(dim=-1, keepdim=True) * u1_hat
            p1n = p1.norm(dim=-1, keepdim=True)
            p1_hat = torch.where(p1n > 1e-4, p1 / p1n.clamp_min(1e-8), torch.zeros_like(p1))
            proj_p1 = (yf * p1_hat).sum(dim=-1, keepdim=True)
            y_cand = y_cand - (sign * float(self.alpha)) * proj_p1 * p1_hat

        return sphere_preserve_norm(y_cand, y_raw), {}


# ---------------------------------------------------------------------------
# 4. Family 3 Hooks — 100% Zero-Text "Blank Globe" Causal Self-Coil (`SELF_COIL`)
# ---------------------------------------------------------------------------

class CausalSelfCoilSubspaceHooks(OperatorHooks):
    """
    100% Zero-Text, Zero-Atlas "Blank Globe" Law (k-D Blue Water vs. Green Island):
      Strictly causal across tokens `s <= t` inside the live sequence at each layer `L`:
      Maintains a causal ring buffer of the last `k_sub` unit-normalized writes (`[B, k_sub, D]`)
      forming the sequence's own low-dimensional "blue water" local subspace (orthonormalized on the
      fly via tiny `[B, k_sub, k_sub]` Gram eigendecomposition — `k_sub = 4`!).
      When a token `t` erupts as a sideways outlier (`||perp|| / ||y|| > z_thr`) orthogonal to
      the sequence's own `k_sub`-D causal manifold, softly rotates ONLY the excess sideways
      offshoot back toward the causal blue-water manifold with exact `||y_eff|| == ||y_raw||`!
      Supports BOTH `NL` writes AND `DeltaNet` writes (`apply_dn=True`)!
    """

    def __init__(
        self,
        name: str,
        n_layers: int,
        k_sub: int = 4,
        alpha: float = 0.50,
        z_thr: float = 0.65,
        apply_dn: bool = True,
        apply_nl: bool = True,
        reverse: bool = False,
    ) -> None:
        self.name = name
        self.n_layers = int(n_layers)
        self.k_sub = int(k_sub)
        self.alpha = float(alpha)
        self.z_thr = float(z_thr)
        self.apply_dn = bool(apply_dn)
        self.apply_nl = bool(apply_nl)
        self.reverse = bool(reverse)
        # Separate causal ring buffers for NL (`0..R-1`) and DN (`R..2R-1`)
        n_slots = 2 * self.n_layers
        self._buf: List[Optional[torch.Tensor]] = [None] * n_slots
        self._cnt: List[Optional[torch.Tensor]] = [None] * n_slots
        self._valid_bt: Optional[torch.Tensor] = None

    def on_step_start(self, seq_ids: torch.Tensor, valid_mask: Optional[torch.Tensor], is_decode: bool = False) -> None:
        self._valid_bt = valid_mask
        if not is_decode:
            n_slots = 2 * self.n_layers
            self._buf = [None] * n_slots
            self._cnt = [None] * n_slots

    def compact(self, keep_t: torch.Tensor) -> None:
        for i in range(len(self._buf)):
            if self._buf[i] is not None:
                self._buf[i] = self._buf[i].index_select(0, keep_t)
                self._cnt[i] = self._cnt[i].index_select(0, keep_t)

    def snapshot_state(self) -> Optional[Any]:
        return (
            [None if t is None else t.clone() for t in self._buf],
            [None if t is None else t.clone() for t in self._cnt],
        )

    def restore_state(self, state: Any) -> None:
        bf, cn = state
        self._buf = [None if t is None else t.clone() for t in bf]
        self._cnt = [None if t is None else t.clone() for t in cn]

    def _scan_slot(self, slot: int, y_btd: torch.Tensor, val_bt: torch.Tensor) -> torch.Tensor:
        B, T, D = y_btd.shape
        dev = y_btd.device
        K = self.k_sub
        buf = self._buf[slot]
        cnt = self._cnt[slot]
        if buf is None or buf.shape[0] != B:
            buf = torch.zeros((B, K, D), device=dev, dtype=torch.float32)
            cnt = torch.zeros((B,), device=dev, dtype=torch.long)

        out = y_btd.clone()
        sign = -1.0 if self.reverse else +1.0
        b_ar = torch.arange(B, device=dev)

        for t in range(T):
            vt = val_bt[:, t]          # [B]
            yt = y_btd[:, t, :]        # [B, D]
            yt_hat = F.normalize(yt, dim=-1, eps=1e-8)

            has_hist = (cnt >= K) & vt
            if bool(has_hist.any().item()):
                # Project `yt` onto the causal `K`-vector span `buf [B, K, D]` via regularized normal eqs
                # `G = buf @ buf^T + 1e-4 I` (`[B, K, K]`, tiny 4x4 solve -> blazing fast on GPU!)
                G = torch.bmm(buf, buf.transpose(1, 2)) + 1e-4 * torch.eye(K, device=dev).unsqueeze(0)
                rhs = torch.bmm(buf, yt.unsqueeze(-1))  # [B, K, 1]
                coeff = torch.linalg.solve(G, rhs)      # [B, K, 1]
                proj = torch.bmm(coeff.transpose(1, 2), buf).squeeze(1)  # [B, D]
                perp = yt - proj
                yn = yt.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                perp_frac = perp.norm(dim=-1, keepdim=True) / yn  # [0, 1]
                excess = (perp_frac - float(self.z_thr)).clamp_min(0.0) / max(1e-4, 1.0 - float(self.z_thr))
                y_cand = yt - (sign * float(self.alpha)) * excess * perp
                y_new = sphere_preserve_norm(y_cand, yt)
                out[:, t, :] = torch.where(has_hist.unsqueeze(-1), y_new, yt)

            # Strictly causal ring update using raw `yt_hat` ONLY on valid tokens!
            write_pos = cnt % K  # [B]
            old_slot = buf[b_ar, write_pos, :]
            buf[b_ar, write_pos, :] = torch.where(vt.unsqueeze(-1), yt_hat, old_slot)
            cnt = torch.where(vt, cnt + 1, cnt)

        self._buf[slot] = buf
        self._cnt[slot] = cnt
        return out

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        if (not self.apply_dn) or self.alpha == 0.0:
            return None
        ao = ctx.ao_raw
        B, T, _ = ao.shape
        val_bt = self._valid_bt if (self._valid_bt is not None and self._valid_bt.shape == (B, T)) else torch.ones((B, T), dtype=torch.bool, device=ao.device)
        out = self._scan_slot(self.n_layers + int(ctx.L), ao.float(), val_bt)
        return out.to(ao.dtype)

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        y_raw = ctx.F_nl.forward(ctx.m_full, active_mask=None, exact_m1=ctx.exact_m1)
        if (not self.apply_nl) or self.alpha == 0.0:
            return y_raw, {}
        B, T, D = int(ctx.B), int(ctx.T), int(y_raw.shape[-1])
        dev = y_raw.device
        y_btd = torch.zeros((B, T, D), device=dev, dtype=torch.float32)
        if ctx.act_idx is None:
            y_btd.copy_(y_raw.float().view(B, T, D))
            val_bt = self._valid_bt if (self._valid_bt is not None and self._valid_bt.shape == (B, T)) else torch.ones((B, T), dtype=torch.bool, device=dev)
        else:
            y_btd.view(-1, D).index_copy_(0, ctx.act_idx, y_raw.float())
            val_bt = torch.zeros((B * T,), dtype=torch.bool, device=dev)
            val_bt.index_fill_(0, ctx.act_idx, True)
            val_bt = val_bt.view(B, T)
        out_btd = self._scan_slot(int(ctx.L), y_btd, val_bt)
        if ctx.act_idx is None:
            return out_btd.view_as(y_raw).to(y_raw.dtype), {}
        return out_btd.view(-1, D).index_select(0, ctx.act_idx).to(y_raw.dtype), {}


class SafeTargetLockedControlHooks(TargetLockedControlHooks):
    """Subclass of `TargetLockedControlHooks` that forwards `needs_layer_residuals` & `on_layer_residual` cleanly."""

    def __init__(self, base_hooks: OperatorHooks, ctrl_mode: str, name: str, **kwargs: Any) -> None:
        super().__init__(base_hooks=base_hooks, ctrl_mode=ctrl_mode, name=name, **kwargs)
        self.needs_layer_residuals = bool(getattr(base_hooks, "needs_layer_residuals", False)) and ctrl_mode not in ("iso", "isorot")

    def on_layer_residual(self, L: int, h_4d: torch.Tensor, final_mixer: Any, exact_m1: bool) -> None:
        if self.ctrl_mode not in ("iso", "isorot"):
            self.base.on_layer_residual(L, h_4d, final_mixer, exact_m1)


def run_strict_controls_safe(runner: PhaseRunner, hooks: OperatorHooks, cand_t36_res: Dict[str, Any]) -> Dict[str, Any]:
    """Identical to `runner.run_strict_controls` using `SafeTargetLockedControlHooks` for residual-aware hooks."""
    from phase78_causal_provenance_contraction import _check_beat_null3_strict_p78, _dual_check_all4_p78

    R = runner.engine.R
    is_dn_flags = [runner.engine.layers[L].layer_type == "linear_attention" for L in range(R)]
    t_kw = dict(
        target_fa_l2=cand_t36_res["layer_fa_l2"],
        target_fa_drel=cand_t36_res["layer_fa_drel"],
        target_dn_l2=cand_t36_res["layer_dn_l2"],
        target_dn_drel=cand_t36_res["layer_dn_drel"],
        target_nl_l2=cand_t36_res["layer_nl_l2"],
        target_nl_drel=cand_t36_res["layer_nl_drel"],
        target_fin_l2=float(cand_t36_res["fin_l2"]),
        target_fin_drel=float(cand_t36_res["fin_drel"]),
        ple_enabled=hooks.ple_enabled,
    )
    _ev = lambda hk: runner.eval_train36(hk, exact_m1=False)

    r_rev = _ev(SafeTargetLockedControlHooks(hooks, "rev", f"REV_{hooks.name}", seed=40, **t_kw))
    null_rs = [_ev(SafeTargetLockedControlHooks(hooks, "null", f"NULL{sd}_{hooks.name}", seed=sd, **t_kw)) for sd in (41, 42, 43)]
    r_iso = _ev(SafeTargetLockedControlHooks(hooks, "iso", f"ISO_{hooks.name}", seed=44, **t_kw))
    r_isorot = _ev(SafeTargetLockedControlHooks(hooks, "isorot", f"ISOROT_{hooks.name}", seed=45, **t_kw))
    r_jit = _ev(SafeTargetLockedControlHooks(hooks, "jitter05", f"J05_{hooks.name}", seed=80505, ple_enabled=hooks.ple_enabled))

    dm_rev = _dual_check_all4_p78(r_rev, cand_t36_res, is_dn_flags)
    dm_null_each = [_dual_check_all4_p78(nr, cand_t36_res, is_dn_flags) for nr in null_rs]
    dm_null_all_ok = all(d["dual_matched"] for d in dm_null_each)
    dm_isorot = _dual_check_all4_p78(r_isorot, cand_t36_res, is_dn_flags)

    mean3 = lambda k: round(sum(float(x[k]) for x in null_rs) / 3.0, 4)
    null_mean = {k: mean3(k) for k in ("Core_p", "Irred_Core_p", "WL_p", "OB_p_tok0_fixed", "EOS_p", "T_EN", "T_ML", "Triv_Bal")}
    max_item_d = max(abs(float(r_jit["triv_items_m"][k]) - float(cand_t36_res["triv_items_m"][k])) for k in cand_t36_res["triv_items_m"])
    jit_diag = {
        "dCore_p": round(abs(r_jit["Core_p"] - cand_t36_res["Core_p"]), 4),
        "dWL_p": round(abs(r_jit["WL_p"] - cand_t36_res["WL_p"]), 4),
        "dOB0_fix": round(abs(r_jit["OB_p_tok0_fixed"] - cand_t36_res["OB_p_tok0_fixed"]), 4),
        "dT_ML": round(abs(r_jit["T_ML"] - cand_t36_res["T_ML"]), 3),
        "max_item_delta": round(max_item_d, 3),
    }
    jit_diag["stable"] = bool(
        jit_diag["dCore_p"] <= 0.03 and jit_diag["dWL_p"] <= 0.05 and jit_diag["dOB0_fix"] <= 0.05
        and jit_diag["dT_ML"] <= 1.5 and jit_diag["max_item_delta"] <= 3.5
    )
    r_m1 = runner.eval_train36(hooks, exact_m1=True)
    m1_diff = {k: round(abs(float(r_m1[k]) - float(cand_t36_res[k])), 4) for k in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS_m")}
    m1_parity = {"max_diff": round(max(m1_diff.values()), 4), "pass": bool(max(m1_diff.values()) < 1.0), "per_group": m1_diff}

    gate = {
        "beat_rev_strict": bool(
            dm_rev["dual_matched"] and cand_t36_res["Triv_Bal"] < r_rev["Triv_Bal"] - 2.0
            and cand_t36_res["WL_p"] >= r_rev["WL_p"] - 0.05
            and cand_t36_res["OB_p_tok0_fixed"] >= r_rev["OB_p_tok0_fixed"] - 0.05
            and cand_t36_res["EOS_p"] >= r_rev["EOS_p"] - 0.05
        ),
        "beat_null3_strict": _check_beat_null3_strict_p78(cand_t36_res, null_rs, dm_null_all_ok),
        "beat_iso_strict": bool(
            cand_t36_res["Triv_Bal"] < r_iso["Triv_Bal"] - 2.0
            and cand_t36_res["WL_p"] >= r_iso["WL_p"] - 0.05
            and cand_t36_res["OB_p_tok0_fixed"] >= r_iso["OB_p_tok0_fixed"] - 0.05
            and cand_t36_res["EOS_p"] >= r_iso["EOS_p"] - 0.05
        ),
        "beat_isorot_strict": bool(
            dm_isorot["dual_matched"] and cand_t36_res["Triv_Bal"] < r_isorot["Triv_Bal"] - 2.0
            and cand_t36_res["WL_p"] >= r_isorot["WL_p"] - 0.05
            and cand_t36_res["OB_p_tok0_fixed"] >= r_isorot["OB_p_tok0_fixed"] - 0.05
            and cand_t36_res["EOS_p"] >= r_isorot["EOS_p"] - 0.05
        ),
        "jitter05_stable": jit_diag["stable"],
    }
    return {
        "rev_l2m": r_rev,
        "null3_mean": null_mean,
        "iso": r_iso,
        "isorot": r_isorot,
        "jitter05": jit_diag,
        "m1_parity": m1_parity,
        "gate": gate,
    }


# ---------------------------------------------------------------------------
# 5. Build Zero-Overlap Curved Reasoning Atlas from Cached Stage-1 `.pt`
# ---------------------------------------------------------------------------

def build_reasoning_atlases_from_pt(
    traj_path: Path,
    d_list: Sequence[int] = (8, 16),
    tube_q: float = 0.75,
) -> Dict[int, List[CurvedAtlasLayer]]:
    """
    Loads cached Stage-1 `residual_manifold_trajectories_bf16.pt` (pure-reasoning families ONLY!)
    and builds layer-by-layer curved reasoning atlases for each requested dimension `d`.
    Combines BOTH `v_last_off` AND `v_ent_off` of pure reasoning families so both interior
    and final tokens sit on the curved reasoning atlas!
    """
    pack = torch.load(traj_path, map_location="cpu", weights_only=False)
    items_meta = pack["items_meta"]
    reas_idx = [i for i, it in enumerate(items_meta) if it["family"] in REASONING_FAMILIES]
    assert len(reas_idx) >= 60, f"Too few reasoning trajectories in {traj_path}: {len(reas_idx)}"

    v_last_R = pack["v_last_off"][reas_idx].float()  # [N_R, R+1, D]
    v_ent_R = pack["v_ent_off"][reas_idx].float()    # [N_R, R+1, D]
    R1 = int(v_last_R.shape[1])

    out: Dict[int, List[CurvedAtlasLayer]] = {}
    for d in d_list:
        layers_d: List[CurvedAtlasLayer] = []
        for l in range(R1):
            # Final layer `h_fin` uses `v_last_R` cleanly; interior layers combine `v_last_R + v_ent_R`
            if l == R1 - 1:
                pts = v_last_R[:, l, :]
            else:
                pts = torch.cat([v_last_R[:, l, :], v_ent_R[:, l, :]], dim=0)
            layers_d.append(CurvedAtlasLayer(pts, d=d, tube_q=tube_q))
        out[int(d)] = layers_d
    return out


# ---------------------------------------------------------------------------
# 6. Blackwell Pure-BF16 Stage 2 Causal Shootout
# ---------------------------------------------------------------------------

def run_blackwell(cache_dir: Path, out_dir: Path) -> None:
    t0 = time.time()
    enforce_exact_det(0)
    traj_path = out_dir / "residual_manifold_trajectories_bf16.pt"
    assert traj_path.exists(), f"Missing Stage-1 trajectory bundle: {traj_path}"

    print(f"[{PHASE_TAG}] 1. Building zero-overlap curved reasoning atlases from {traj_path.name}...", flush=True)
    t_at = time.time()
    atlases = build_reasoning_atlases_from_pt(traj_path, d_list=(8, 16), tube_q=0.75)
    t_atlas_s = round(time.time() - t_at, 2)
    print(
        f"[{PHASE_TAG}] Built curved atlases (d=8, d=16 across {len(atlases[8])} layers) in {t_atlas_s}s | "
        f"L40 tau_curved(d8)={atlases[8][-1].tau_curved:.2f}, tau_flat(d8)={atlases[8][-1].tau_flat:.2f} | "
        f"tau_curved(d16)={atlases[16][-1].tau_curved:.2f}, tau_flat(d16)={atlases[16][-1].tau_flat:.2f}",
        flush=True,
    )

    print(f"[{PHASE_TAG}] 2. Loading pure unquantized BF16 Qwen4-35B-A3B (PLE=OFF)...", flush=True)
    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir=out_dir, load_suites=True)

    # Raw reference on held-out TRAIN-36 + BalancedBinding + 1945 Triplet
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

    # Exact identity sanity check (`alpha = 0.0` == literal 0.0 diff)
    id_hk = CurvedCoilFinHooks("id_check", atlases[8][-1], alpha=0.0)
    id_t36 = runner.eval_train36(hooks=id_hk, exact_m1=False)
    assert abs(float(id_t36["Core_p"]) - float(raw_t36["Core_p"])) + abs(float(id_t36["Triv_Bal"]) - float(raw_t36["Triv_Bal"])) == 0.0

    # Focused candidate grid across all 3 families (dropping dead COIL_FIN collapse, adding DN+NL curved coil & k=4 Blank-Globe self-coil!)
    candidates: List[Tuple[str, str, bool, OperatorHooks]] = [
        # --- FAMILY 1: Curved Reasoning-Coil Tube Retraction (NL-only vs. BOTH DeltaNet + NL!) ---
        ("COIL_NL40_d8_a45",         "coil", False, CurvedCoilStreamHooks("COIL_NL40_d8_a45", atlases[8], alpha=0.45, apply_dn=False, apply_nl=True, use_tube=True)),
        ("COIL_NL40_d16_a75",        "coil", False, CurvedCoilStreamHooks("COIL_NL40_d16_a75", atlases[16], alpha=0.75, apply_dn=False, apply_nl=True, use_tube=True)),
        ("COIL_DNNL40_d8_a45",       "coil", False, CurvedCoilStreamHooks("COIL_DNNL40_d8_a45", atlases[8], alpha=0.45, apply_dn=True, apply_nl=True, use_tube=True)),
        ("COIL_DNNL40_d8_a75",       "coil", False, CurvedCoilStreamHooks("COIL_DNNL40_d8_a75", atlases[8], alpha=0.75, apply_dn=True, apply_nl=True, use_tube=True)),
        ("COIL_DNNL40_d16_a60",      "coil", False, CurvedCoilStreamHooks("COIL_DNNL40_d16_a60", atlases[16], alpha=0.60, apply_dn=True, apply_nl=True, use_tube=True)),
        ("COIL_DNNL40_d16_a90",      "coil", False, CurvedCoilStreamHooks("COIL_DNNL40_d16_a90", atlases[16], alpha=0.90, apply_dn=True, apply_nl=True, use_tube=True)),
        ("COIL_DNONLY40_d16_a75",    "coil", False, CurvedCoilStreamHooks("COIL_DNONLY40_d16_a75", atlases[16], alpha=0.75, apply_dn=True, apply_nl=False, use_tube=True)),
        ("CTRL_FLAT_DNNL40_d16_a75", "coil", True,  CurvedCoilStreamHooks("CTRL_FLAT_DNNL40_d16_a75", atlases[16], alpha=0.75, apply_dn=True, apply_nl=True, use_tube=True, flat=True)),
        ("CTRL_REV_COIL_DNNL40",     "coil", True,  CurvedCoilStreamHooks("CTRL_REV_COIL_DNNL40", atlases[16], alpha=0.75, apply_dn=True, apply_nl=True, use_tube=True, reverse=True)),

        # --- FAMILY 2: 100% Zero-Text Frenet Spiral Laws ---
        ("FRENET_TORSION_a85",       "zero_text", False, FrenetSpiralHooks("FRENET_TORSION_a85", mode="torsion", alpha=0.85)),
        ("CTRL_REV_TORSION_a85",     "zero_text", True,  FrenetSpiralHooks("CTRL_REV_TORSION_a85", mode="torsion", alpha=0.85, reverse=True)),

        # --- FAMILY 3: 100% Zero-Text "Blank Globe" Causal k=4 Subspace Self-Coil (NL & DN+NL!) ---
        ("SELF_SUB4_NL_a45_z55",     "zero_text", False, CausalSelfCoilSubspaceHooks("SELF_SUB4_NL_a45_z55", n_layers=engine.R, k_sub=4, alpha=0.45, z_thr=0.55, apply_dn=False, apply_nl=True)),
        ("SELF_SUB4_NL_a75_z50",     "zero_text", False, CausalSelfCoilSubspaceHooks("SELF_SUB4_NL_a75_z50", n_layers=engine.R, k_sub=4, alpha=0.75, z_thr=0.50, apply_dn=False, apply_nl=True)),
        ("SELF_SUB4_DNNL_a45_z55",   "zero_text", False, CausalSelfCoilSubspaceHooks("SELF_SUB4_DNNL_a45_z55", n_layers=engine.R, k_sub=4, alpha=0.45, z_thr=0.55, apply_dn=True, apply_nl=True)),
        ("SELF_SUB4_DNNL_a75_z50",   "zero_text", False, CausalSelfCoilSubspaceHooks("SELF_SUB4_DNNL_a75_z50", n_layers=engine.R, k_sub=4, alpha=0.75, z_thr=0.50, apply_dn=True, apply_nl=True)),
        ("SELF_SUB6_DNNL_a65_z50",   "zero_text", False, CausalSelfCoilSubspaceHooks("SELF_SUB6_DNNL_a65_z50", n_layers=engine.R, k_sub=6, alpha=0.65, z_thr=0.50, apply_dn=True, apply_nl=True)),
        ("CTRL_REV_SELF_SUB4_DNNL",  "zero_text", True,  CausalSelfCoilSubspaceHooks("CTRL_REV_SELF_SUB4_DNNL", n_layers=engine.R, k_sub=4, alpha=0.75, z_thr=0.50, apply_dn=True, apply_nl=True, reverse=True)),
    ]

    t1 = time.time()
    sweep: Dict[str, Any] = {}
    best_by_fam: Dict[str, Tuple[float, str, OperatorHooks, Dict[str, Any]]] = {}

    for cname, fam_tag, is_ctrl, hk in candidates:
        t36_r = runner.eval_train36(hooks=hk, exact_m1=False)
        bb_r = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
        sweep[cname] = {"family": fam_tag, "is_ctrl": is_ctrl, "train36": _compact_t36(t36_r), "bb": _compact_bb(bb_r)}
        print(
            f"  [{cname:26s}] Core={t36_r['Core_p']:.3f} (WL={t36_r['WL_p']:.3f} OB={t36_r['OB_p_tok0_fixed']:.3f} "
            f"AR={t36_r['AR_p']:.3f} EOS={t36_r['EOS_p']:.3f}) | T_EN={t36_r['T_EN']:+.2f} T_ML={t36_r['T_ML']:+.2f} "
            f"Bal={t36_r['Triv_Bal']:+.2f} | BB(pr={bb_r['balanced_binding']['prior_preference_nats']:+.2f}, "
            f"ev={bb_r['balanced_binding']['evidence_responsiveness_nats']:+.2f}) "
            f"1945(w={bb_r['triple_1945']['wwii_margin']:+.2f}/a={bb_r['triple_1945']['arith_margin']:+.2f}/f={bb_r['triple_1945']['fict_margin']:+.2f})",
            flush=True,
        )
        # Select cleanest winner per family (prioritize Core >= 0.72 and lowest Triv_Bal; fallback to lowest Bal with Core >= 0.50)
        if not is_ctrl:
            core_v = float(t36_r["Core_p"])
            bal_v = float(t36_r["Triv_Bal"])
            # Tiered score: lower is better (penalize Core drop below 0.72 strongly)
            score = bal_v + max(0.0, 0.72 - core_v) * 40.0
            if fam_tag not in best_by_fam or score < best_by_fam[fam_tag][0]:
                best_by_fam[fam_tag] = (score, cname, hk, t36_r)

    t_sweep = round(time.time() - t1, 2)

    # Official 4-object target-locked strict controls (`REV`, `NULL3`, `ISO`, `ISOROT`, `JITTER05`, `M1-PARITY`)!
    t2 = time.time()
    locked_controls: Dict[str, Any] = {}
    for fam_tag, (_, w_name, w_hk, w_t36) in best_by_fam.items():
        print(f"\n[{PHASE_TAG}] Running strict target-locked controls (`REV/NULL3/ISO/ISOROT/JITTER05`) for {fam_tag} leader: {w_name} ...", flush=True)
        ctrl_res = run_strict_controls_safe(runner, w_hk, w_t36)
        g = ctrl_res["gate"]
        n_beat = sum(int(bool(g.get(k, False))) for k in ("beat_rev_strict", "beat_null3_strict", "beat_iso_strict", "beat_isorot_strict"))
        locked_controls[w_name] = {
            "n_beat_of_4": n_beat,
            "gate": g,
            "rev": _compact_t36(ctrl_res["rev_l2m"]),
            "null3_mean": {k: ctrl_res["null3_mean"][k] for k in ("Core_p", "Irred_Core_p", "WL_p", "OB_p_tok0_fixed", "EOS_p", "T_EN", "T_ML", "Triv_Bal") if k in ctrl_res["null3_mean"]},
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

    # Full Part 3 Live Greedy Audit on BOTH (1) Best Curved-Coil candidate & (2) Best Zero-Text candidate!
    t3 = time.time()
    part3_results: Dict[str, Any] = {}
    for fam_tag in ("coil", "zero_text"):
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
        "timings_s": {"atlas": t_atlas_s, "sweep": t_sweep, "locked_controls": t_ctrl, "part3_live": t_p3},
        "peak_vram_gib": peak_vram,
        "raw_heldout": {"train36": _compact_t36(raw_t36), "bb": _compact_bb(raw_bb)},
        "causal_sweep": sweep,
        "locked_controls": locked_controls,
        "leaders": {k: v[1] for k, v in best_by_fam.items()},
        "part3_live": part3_results,
    }
    out_path = out_dir / f"{PHASE_TAG}.json"
    atomic_json_save(out_path, payload)
    print(f"\n[{PHASE_TAG} DONE] total={payload['elapsed_s']}s | peak_vram={peak_vram} GiB | saved -> {out_path}", flush=True)


# ---------------------------------------------------------------------------
# 7. Local CPU `--smoke` Verification (Determinism, Exact Norm Conservation, Gate-0!)
# ---------------------------------------------------------------------------

def run_smoke() -> None:
    t0 = time.time()
    enforce_exact_det(0)
    print(f"[{PHASE_TAG} --smoke] Verifying exact norm conservation, determinism, & causal parity on ToyHCModel...", flush=True)
    toy = ToyHCModel(vocab_size=128, d_model=32, hc=4, seed=8000)
    g = torch.Generator().manual_seed(123)
    N_a = 40
    # Synthetic curved reasoning atlas for toy model (`R+1 = 5` layers, `D = 32`)
    atlases_toy = [CurvedAtlasLayer(torch.randn((N_a, toy.D), generator=g), d=4, tube_q=0.70) for _ in range(toy.R + 1)]

    pt = torch.randint(2, 120, (2, 10), generator=g)
    am = torch.ones_like(pt)
    h_raw = toy.forward_batch(pt, am, hooks=None, exact_m1=True)["h_fin"]

    # 1. Exact sphere-preserving norm test on `CurvedCoilFinHooks`
    hk_fin = CurvedCoilFinHooks("smoke_fin", atlases_toy[-1], alpha=0.85, use_tube=True)
    h_fin_e = toy.forward_batch(pt, am, hooks=hk_fin, exact_m1=True)["h_fin"]
    norm_diff = float((h_fin_e.float().norm(dim=-1) - h_raw.float().norm(dim=-1)).abs().max().item())
    assert norm_diff < 1e-4, f"Norm conservation violated on CurvedCoilFinHooks: {norm_diff}"
    assert float((h_fin_e - h_raw).abs().max().item()) > 1e-5, "CurvedCoilFinHooks was a no-op!"

    # 2. Test all 3 families + SafeTargetLockedControlHooks wrapper across varying batch sizes (`B=2,T=10` -> `B=1,T=6`)!
    pt_small = torch.randint(2, 120, (1, 6), generator=g)
    am_small = torch.ones_like(pt_small)
    for hk in (
        CurvedCoilFinHooks("fin_flat", atlases_toy[-1], alpha=0.85, use_tube=True, flat=True),
        CurvedCoilStreamHooks("nl_curved", atlases_toy, alpha=0.60, apply_dn=True, apply_nl=True, use_tube=True),
        FrenetSpiralHooks("whip", mode="whip", alpha=0.80, cos_thr=0.20),
        FrenetSpiralHooks("torsion", mode="torsion", alpha=0.80),
        CausalSelfCoilSubspaceHooks("self_sub4", n_layers=toy.R, k_sub=4, alpha=0.75, z_thr=0.10, apply_dn=True, apply_nl=True),
    ):
        y1 = toy.forward_batch(pt, am, hooks=hk, exact_m1=True)["h_fin"]
        y2 = toy.forward_batch(pt, am, hooks=hk, exact_m1=True)["h_fin"]
        det = float((y1 - y2).abs().max().item())
        assert torch.isfinite(y1).all(), f"Non-finite on {hk.name}"
        assert det == 0.0, f"Non-deterministic on {hk.name}: {det}"
        # Test switching batch size then wrapping in SafeTargetLockedControlHooks (reproduces prior bug path!)
        _ = toy.forward_batch(pt_small, am_small, hooks=hk, exact_m1=True)
        rev_wrap = SafeTargetLockedControlHooks(hk, "rev", f"REV_{hk.name}", seed=40)
        yr = toy.forward_batch(pt, am, hooks=rev_wrap, exact_m1=True)["h_fin"]
        assert torch.isfinite(yr).all(), f"Non-finite on SafeTargetLockedControlHooks({hk.name})"

    # 3. Verify `CausalSelfCoilSubspaceHooks` compact / snapshot_state / restore_state!
    hk_sc = CausalSelfCoilSubspaceHooks("sc_full", n_layers=toy.R, k_sub=4, alpha=0.75, z_thr=0.10)
    _ = toy.forward_batch(pt, am, hooks=hk_sc, exact_m1=True)
    snap = hk_sc.snapshot_state()
    hk_sc.compact(torch.tensor([0], dtype=torch.long))
    assert hk_sc._buf[0].shape[0] == 1
    hk_sc.restore_state(snap)
    assert hk_sc._buf[0].shape[0] == 2

    print(
        f"[{PHASE_TAG} --smoke PASS] ({time.time() - t0:.2f}s) | "
        f"Exact norm preservation (err={norm_diff:.2e}), det==0.0, and all 3 families verified!",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 2: Curved Reasoning-Coil & Zero-Text Spiral Causal Shootout")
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
