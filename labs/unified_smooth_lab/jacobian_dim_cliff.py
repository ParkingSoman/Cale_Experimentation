#!/usr/bin/env python3
"""
Step 2b: True Hard `alpha=1.0` `d*`-Dimensional World & Exact-Location Jacobian Cliff (`jacobian_dim_cliff.py`)
===============================================================================================================
Pure unquantized BF16 (`PLE=OFF`, `TF32=False`, `det==0.0`, Room 4 strictly sealed, zero edits
to `bf16_fast_engine.py`).

Fixes the TWO exact experimental bugs discovered in Step 2a (`jacobian_world_network.py`):
  Bug 1: `alpha=0.60` + `sphere_preserve_norm` did NOT constrain the model to `d*` dimensions
         (for small `d*`, keeping `0.40 * y_perp` and rescaling kept `~85%` of outside dims!).
  Bug 2: Applying `U_full (L40)` / `U_mid (L28)` globally to all `40` intermediate stages
         projected early thought states onto the wrong coordinate chart.

Tests FOUR clean, zero-hand-waving, LITERAL `alpha = 1.0` (`rank == d*`, ZERO outside coordinates!)
experiments on strictly HELD-OUT `TRAIN-36`, `BalancedBinding`, and `1945 Triplet`:
  1. True Dimensional-Cliff Curve (`d* = 1024 -> 512 -> 256 -> 128 -> 64 -> 32 -> 16`):
     Stage-aligned Reasoning-Coil frames `Q_L [2048, d*]` (from Stage 1's 384 disjoint pure-reasoning
     trajectories) vs matched Haar-random `Q_rand [2048, d*]`, BOTH with exact sphere norm
     preservation AND raw un-rescaled `Q Q^T` ("blank activation energy" check!), plus a
     Full-State `d*`-D bottleneck (`FA + DN + NL_in + NL_out + h_fin`).
  2. Curved Local Tangent Chart vs Flat Box at `alpha = 1.0` (`d* = 16, 32`):
     Directly tests whether a moving local `d*`-D tangent sheet rescues Reasoning at `16–32D`
     when a flat `16–32D` box collapses.
  3. Exact-Location End-to-End & Mid-Thought Jacobian World (`U_full` AT `h_fin`, `U_mid` AT `L16..28`):
     Tests Step 1's `3.1x` Jacobian separation AT THE EXACT SPACES WHERE THOSE JACOBIANS LIVE,
     with matched reversed and random controls.
  4. Automatic Strict Controls + Live Greedy Audit if ANY true `d*`-D world cuts `Triv_Bal` by >= 2.0 nats
     while keeping `Core >= 0.72` (never crashing JSON save on single-token tie assertions).
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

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
    FullAttnContext,
    NLContext,
    OperatorHooks,
    PhaseRunner,
    Qwen4BF16Engine,
    ToyHCModel,
    atomic_json_save,
    enforce_exact_det,
    haar_ortho_layer,
)
from residual_manifold_observatory import REASONING_FAMILIES  # noqa: E402
from stage2_curved_coil_causal import (  # noqa: E402
    CurvedAtlasLayer,
    run_strict_controls_safe,
    sphere_preserve_norm,
)
from vector_space_map import _compact_bb, _compact_t36  # noqa: E402

PHASE_TAG = "jacobian_dim_cliff_bf16"


# ---------------------------------------------------------------------------
# 1. Hard `alpha = 1.0` Per-Stage `d*`-Dimensional Coordinate World Hooks
# ---------------------------------------------------------------------------

class HardDimWorldHooks(OperatorHooks):
    """
    LITERAL `alpha = 1.0` `d*`-Dimensional Coordinate World (`rank == d*`, ZERO outside dims!):
      - `Q_per_layer`: list of `R` orthonormal bases `[D, d*]` (or `None` on untouched layers).
      - `Q_fin`: optional `[D, d*]` basis applied at `h_fin`.
      - `mode="keep"`: `v_world = Q (Q^T v)` (ZERO coordinates outside the `d*`-D world!).
      - `mode="reject"`: `v_world = v - Q (Q^T v)` (hard annihilates `Q`).
      - `preserve_norm=True`: rescales `v_world` onto exact `||v||` sphere (eliminates blank activation
        energy!); `preserve_norm=False`: raw projection `Q Q^T v` (directly tests blank activation energy!).
      - `apply_fa / apply_dn / apply_nl / apply_nl_in / apply_fin`: exact objects constrained to `d*` dims.
    """

    def __init__(
        self,
        name: str,
        Q_per_layer: Optional[List[Optional[torch.Tensor]]] = None,
        Q_fin: Optional[torch.Tensor] = None,
        mode: str = "keep",
        preserve_norm: bool = True,
        apply_fa: bool = True,
        apply_dn: bool = True,
        apply_nl: bool = True,
        apply_nl_in: bool = False,
        apply_fin: bool = False,
    ) -> None:
        self.name = name
        self.Q_per_layer = Q_per_layer
        self.Q_fin = Q_fin.float().contiguous() if Q_fin is not None else None
        self.mode = str(mode)
        self.preserve_norm = bool(preserve_norm)
        self.apply_fa = bool(apply_fa)
        self.apply_dn = bool(apply_dn)
        self.apply_nl = bool(apply_nl)
        self.apply_nl_in = bool(apply_nl_in)
        self.apply_fin = bool(apply_fin)
        self._cache: Dict[Tuple[int, str], torch.Tensor] = {}

    def _get_Q(self, idx: int, src: Optional[torch.Tensor], device: torch.device) -> Optional[torch.Tensor]:
        if src is None:
            return None
        key = (int(idx), str(device))
        q = self._cache.get(key)
        if q is None:
            q = src.to(device=device, dtype=torch.float32).contiguous()
            self._cache[key] = q
        return q

    def _proj(self, v: torch.Tensor, Q: Optional[torch.Tensor]) -> torch.Tensor:
        if Q is None:
            return v
        orig_shape = v.shape
        D = int(Q.shape[0])
        vf = v.reshape(-1, D).float()
        proj = (vf @ Q) @ Q.T
        cand = proj if self.mode == "keep" else (vf - proj)
        if self.preserve_norm:
            out = sphere_preserve_norm(cand, v.reshape(-1, D))
        else:
            out = cand.to(v.dtype)
        return out.view(orig_shape)

    def edit_fullattn(self, ctx: FullAttnContext) -> Optional[torch.Tensor]:
        if not self.apply_fa or self.Q_per_layer is None:
            return None
        Q = self._get_Q(ctx.L, self.Q_per_layer[ctx.L], ctx.x_in.device)
        if Q is None:
            return None
        return self._proj(ctx.eval_default(), Q)

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        if not self.apply_dn or self.Q_per_layer is None:
            return None
        Q = self._get_Q(ctx.L, self.Q_per_layer[ctx.L], ctx.ao_raw.device)
        if Q is None:
            return None
        return self._proj(ctx.ao_raw, Q)

    def transform_nl_pre_hc(self, L: int, hpa: torch.Tensor) -> Optional[torch.Tensor]:
        if not self.apply_nl_in or self.Q_per_layer is None:
            return None
        Q = self._get_Q(L, self.Q_per_layer[L], hpa.device)
        if Q is None:
            return None
        return self._proj(hpa, Q)

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        y_raw = ctx.F_nl.forward(ctx.m_full, active_mask=None, exact_m1=ctx.exact_m1)
        if not self.apply_nl or self.Q_per_layer is None:
            return y_raw, {}
        Q = self._get_Q(ctx.L, self.Q_per_layer[ctx.L], y_raw.device)
        if Q is None:
            return y_raw, {}
        return self._proj(y_raw, Q), {}

    def edit_final_mixer(self, h_fin_raw: torch.Tensor, h_4d: torch.Tensor, streams: Dict[str, torch.Tensor]) -> torch.Tensor:
        if not self.apply_fin or self.Q_fin is None:
            return h_fin_raw
        Q = self._get_Q(-1, self.Q_fin, h_fin_raw.device)
        return self._proj(h_fin_raw, Q)


# ---------------------------------------------------------------------------
# 2. Hard `alpha = 1.0` Curved Moving Tangent Chart Hooks (`d* = 16, 32`)
# ---------------------------------------------------------------------------

class HardCurvedChartHooks(OperatorHooks):
    """
    LITERAL `alpha = 1.0` Curved Moving Tangent Chart (`rank == d*` locally at EVERY thought!):
      - For each live token state `h` at stage `L`, finds its nearest point on the Reasoning Coil
        atlas (`CurvedAtlasLayer` built from disjoint Stage-1 Reasoning trajectories) and projects
        the write STRICTLY (`alpha = 1.0`, ZERO outside coordinates!) onto that point's local
        `d*`-dimensional tangent sheet `T_c M` (plus the radial direction `c` so the chart spans
        the local affine tangent plane), with exact sphere norm preservation!
    """

    def __init__(
        self,
        name: str,
        atlas_layers: List[CurvedAtlasLayer],
        preserve_norm: bool = True,
        apply_fa: bool = True,
        apply_dn: bool = True,
        apply_nl: bool = True,
        apply_fin: bool = False,
    ) -> None:
        self.name = name
        self.atlas_layers = atlas_layers
        self.preserve_norm = bool(preserve_norm)
        self.apply_fa = bool(apply_fa)
        self.apply_dn = bool(apply_dn)
        self.apply_nl = bool(apply_nl)
        self.apply_fin = bool(apply_fin)
        self.needs_layer_residuals = True
        self._h_cur: Dict[int, torch.Tensor] = {}
        self._xu_cache: Dict[Tuple[int, str], torch.Tensor] = {}

    def on_layer_residual(self, L: int, h_4d: torch.Tensor, final_mixer: Any, exact_m1: bool) -> None:
        # Store stage-`L` mean residual `[B, T, D]` for chart lookup (strictly causal per-token!)
        B, T, _ = h_4d.shape
        D = h_4d.shape[-1] // 4
        self._h_cur[int(L)] = h_4d.view(B, T, 4, D).mean(dim=2).detach()

    def _chart_proj(self, v: torch.Tensor, query_h: torch.Tensor, layer_idx: int) -> torch.Tensor:
        al = self.atlas_layers[layer_idx]
        dev = v.device
        orig_shape = v.shape
        D = int(v.shape[-1])
        vf = v.reshape(-1, D).float()
        qf = query_h.reshape(-1, D).float()
        # Look up nearest point on the curved reasoning coil by cosine similarity on unit sphere
        q_u = qf / qf.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        ckey = (int(layer_idx), str(dev))
        X_u = self._xu_cache.get(ckey)
        if X_u is None:
            X_u = (al.X / al.X.norm(dim=-1, keepdim=True).clamp_min(1e-8)).to(dev)
            self._xu_cache[ckey] = X_u
        nn_idx = (q_u @ X_u.T).argmax(dim=-1)  # [N]
        # Gather ONLY selected `[N, d, D]` local tangent bases (keeps GPU VRAM tiny!)
        Q_n = al.Q_loc.index_select(0, nn_idx.cpu()).to(device=dev, dtype=torch.float32)  # [N, d, D]
        # Hard `alpha = 1.0` projection: `v_tan = (Q_n @ v)^T @ Q_n` -> STRICT local rank `d*`!
        coeff = torch.bmm(Q_n, vf.unsqueeze(-1)).squeeze(-1)   # [N, d]
        v_tan = torch.bmm(coeff.unsqueeze(1), Q_n).squeeze(1)  # [N, D]
        if self.preserve_norm:
            out = sphere_preserve_norm(v_tan, v.reshape(-1, D))
        else:
            out = v_tan.to(v.dtype)
        return out.view(orig_shape)

    def edit_fullattn(self, ctx: FullAttnContext) -> Optional[torch.Tensor]:
        if not self.apply_fa:
            return None
        ao = ctx.eval_default()
        qh = self._h_cur.get(int(ctx.L), ctx.x_in)
        return self._chart_proj(ao, qh, int(ctx.L))

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        if not self.apply_dn:
            return None
        qh = self._h_cur.get(int(ctx.L), ctx.x_in)
        return self._chart_proj(ctx.ao_raw, qh, int(ctx.L))

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        y_raw = ctx.F_nl.forward(ctx.m_full, active_mask=None, exact_m1=ctx.exact_m1)
        if not self.apply_nl:
            return y_raw, {}
        qh = self._h_cur.get(int(ctx.L))
        if qh is not None:
            qh_flat = qh.reshape(-1, qh.shape[-1])
            if ctx.act_idx is not None:
                qh_flat = qh_flat.index_select(0, ctx.act_idx)
        else:
            qh_flat = ctx.m_full
        return self._chart_proj(y_raw, qh_flat, int(ctx.L)), {}

    def edit_final_mixer(self, h_fin_raw: torch.Tensor, h_4d: torch.Tensor, streams: Dict[str, torch.Tensor]) -> torch.Tensor:
        if not self.apply_fin:
            return h_fin_raw
        return self._chart_proj(h_fin_raw, h_fin_raw, len(self.atlas_layers) - 1)


# ---------------------------------------------------------------------------
# 3. Build Stage-Aligned Reasoning Bases & Exact-Location Jacobian Bases
# ---------------------------------------------------------------------------

def _gevd_diff_bases(M_reas: torch.Tensor, M_triv: torch.Tensor, D: int, max_d: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric whitened GEVD returning `(Q_triv_dom [D, max_d], Q_reas_dom [D, max_d])`."""
    C_r = (M_reas @ M_reas.T) / float(max(1, M_reas.shape[1]))
    C_t = (M_triv @ M_triv.T) / float(max(1, M_triv.shape[1]))
    C_r = 0.5 * (C_r + C_r.T)
    C_t = 0.5 * (C_t + C_t.T)
    reg = 0.05 * float(torch.trace(C_r + C_t).item()) / float(D)
    I_D = torch.eye(D, dtype=torch.float32)
    ev_r, Q_r = torch.linalg.eigh(C_r + reg * I_D)
    W_inv_sqrt = (Q_r * ev_r.clamp_min(1e-8).rsqrt().unsqueeze(0)) @ Q_r.T
    S_sym = W_inv_sqrt @ C_t @ W_inv_sqrt
    S_sym = 0.5 * (S_sym + S_sym.T)
    _, E_w = torch.linalg.eigh(S_sym)
    V_raw = W_inv_sqrt @ E_w
    Q_triv_dom, _ = torch.linalg.qr(torch.flip(V_raw[:, -max_d:], dims=[1]), mode="reduced")
    Q_reas_dom, _ = torch.linalg.qr(V_raw[:, :max_d], mode="reduced")
    return Q_triv_dom.contiguous(), Q_reas_dom.contiguous()


def build_all_bases(traj_path: Path, jac_path: Path, D: int = 2048) -> Dict[str, Any]:
    """
    Loads BOTH cached Stage-1 Reasoning trajectories and Step-1 Jacobian bases (0% eval overlap!):
      - `stage_U`: list of `R+1 = 41` full orthonormal PCA bases `[D, min(D, M)]` of the Stage-1
        Reasoning Coil (using BOTH `v_last` and `v_ent` of all 6 pure-reasoning families -> `~768` pts/layer,
        extended to full `D=2048` via deterministic orthogonal completion for `d=1024` cleanly!).
      - `stage_d90`: exact Stage-1 cumulative variance dimension at each milestone layer.
      - `atlas_d16`, `atlas_d32`: `CurvedAtlasLayer` stacks for local curved tangent charts (`alpha=1.0`).
      - `jac_full_reas [D, 256]`, `jac_full_triv_diff [D, 128]`, `jac_full_reas_diff [D, 128]`:
        built STRICTLY from `U_full` (L40 space ONLY — applied AT `h_fin`!).
      - `jac_mid_reas [D, 256]`, `jac_mid_triv_diff [D, 128]`, `jac_mid_reas_diff [D, 128]`:
        built STRICTLY from `U_mid` (L16..28 space ONLY — applied AT `L16..28`!).
    """
    tp = torch.load(traj_path, map_location="cpu", weights_only=False)
    items_meta = tp["items_meta"]
    reas_idx = [i for i, it in enumerate(items_meta) if it["family"] in REASONING_FAMILIES]
    v_last_R = tp["v_last_off"][reas_idx].float()  # [N_R, 41, D]
    v_ent_R = tp["v_ent_off"][reas_idx].float()    # [N_R, 41, D]
    R1 = int(v_last_R.shape[1])

    stage_U: List[torch.Tensor] = []
    stage_rand: List[torch.Tensor] = []
    atlas_d16: List[CurvedAtlasLayer] = []
    atlas_d32: List[CurvedAtlasLayer] = []
    stage_var_at_d: Dict[int, Dict[str, float]] = {}

    for L in range(R1):
        # Use uncentered second moment `X^T X` (we project actual vectors `v`, NOT centered deltas!)
        # Combine `v_last` and `v_ent` normalized to unit norm so both positions weight equally,
        # PLUS raw vectors so true radial coordinate stays in top-1!
        pts = torch.cat([v_last_R[:, L, :], v_ent_R[:, L, :]], dim=0)  # [2*N_R, D]
        # Exact SVD on `[D, 2*N_R]` (full_matrices=True gives complete orthonormal `[D, D]` ordered by variance!)
        U_full_L, S_L, _ = torch.linalg.svd(pts.T, full_matrices=True)  # U: [D, D]
        stage_U.append(U_full_L[:, :1024].contiguous())
        stage_rand.append(haar_ortho_layer(D, seed=12000 + L, device=torch.device("cpu"))[:, :1024].contiguous())
        if L in (0, 10, 20, 30, 40):
            ev = S_L.pow(2)
            cum = torch.cumsum(ev, dim=0) / ev.sum().clamp_min(1e-12)
            stage_var_at_d[L] = {
                f"d{d}": round(float(cum[min(d - 1, len(cum) - 1)].item()), 4)
                for d in (16, 32, 64, 128, 256, 512)
            }
        # Local curved tangent charts (`d=16, 32`) on Stage-1 Reasoning Coil (evenly strided to <=256 anchors for fast build)
        stride = max(1, int(pts.shape[0]) // 256)
        pts_a = pts[::stride]
        atlas_d16.append(CurvedAtlasLayer(pts_a, d=16, tube_q=0.75))
        atlas_d32.append(CurvedAtlasLayer(pts_a, d=32, tube_q=0.75))

    # Step-1 Exact-Location Jacobian Bases (`U_full` ONLY for `h_fin`, `U_mid` ONLY for `L16..28`!)
    jp = torch.load(jac_path, map_location="cpu", weights_only=False)
    j_items = jp["items"]
    j_reas = [i for i, it in enumerate(j_items) if it["role"] == "reasoning"]
    j_triv = [i for i, it in enumerate(j_items) if it["role"] in ("trivia", "instinct")]
    U_full_j = jp["U_full"].float()  # [39, D, 24]
    U_mid_j = jp["U_mid"].float()    # [39, D, 24]

    M_full_r = U_full_j[j_reas, :, :16].permute(1, 0, 2).reshape(D, -1)
    M_full_t = U_full_j[j_triv, :, :16].permute(1, 0, 2).reshape(D, -1)
    U_jf_r, _, _ = torch.linalg.svd(M_full_r, full_matrices=False)
    Q_jf_triv, Q_jf_reas = _gevd_diff_bases(M_full_r, M_full_t, D=D, max_d=128)

    M_mid_r = U_mid_j[j_reas, :, :16].permute(1, 0, 2).reshape(D, -1)
    M_mid_t = U_mid_j[j_triv, :, :16].permute(1, 0, 2).reshape(D, -1)
    U_jm_r, _, _ = torch.linalg.svd(M_mid_r, full_matrices=False)
    Q_jm_triv, Q_jm_reas = _gevd_diff_bases(M_mid_r, M_mid_t, D=D, max_d=128)

    return {
        "stage_U": stage_U,
        "stage_rand": stage_rand,
        "stage_var_at_d": stage_var_at_d,
        "atlas_d16": atlas_d16,
        "atlas_d32": atlas_d32,
        "jac_full_reas": U_jf_r[:, :256].contiguous(),
        "jac_full_triv_diff": Q_jf_triv,
        "jac_full_reas_diff": Q_jf_reas,
        "jac_mid_reas": U_jm_r[:, :256].contiguous(),
        "jac_mid_triv_diff": Q_jm_triv,
        "jac_mid_reas_diff": Q_jm_reas,
    }


# ---------------------------------------------------------------------------
# 4. Blackwell Pure-BF16 Execution
# ---------------------------------------------------------------------------

def _fmt_row(cname: str, t36_r: Dict[str, Any], bb_r: Dict[str, Any]) -> str:
    return (
        f"  [{cname:28s}] Core={t36_r['Core_p']:.3f} (WL={t36_r['WL_p']:.3f} OB={t36_r['OB_p_tok0_fixed']:.3f} "
        f"AR={t36_r['AR_p']:.3f} EOS={t36_r['EOS_p']:.3f}) | T_EN={t36_r['T_EN']:+.2f} T_ML={t36_r['T_ML']:+.2f} "
        f"Bal={t36_r['Triv_Bal']:+.2f} | BB(pr={bb_r['balanced_binding']['prior_preference_nats']:+.2f}, "
        f"ev={bb_r['balanced_binding']['evidence_responsiveness_nats']:+.2f}) "
        f"1945(w={bb_r['triple_1945']['wwii_margin']:+.2f}/a={bb_r['triple_1945']['arith_margin']:+.2f}/f={bb_r['triple_1945']['fict_margin']:+.2f})"
    )


def run_blackwell(cache_dir: Path, out_dir: Path) -> None:
    t0 = time.time()
    enforce_exact_det(0)
    traj_path = out_dir / "residual_manifold_trajectories_bf16.pt"
    jac_path = out_dir / "jacobian_world_bases_bf16.pt"
    assert traj_path.exists(), f"Missing {traj_path}"
    assert jac_path.exists(), f"Missing {jac_path}"

    print(f"[{PHASE_TAG}] 1. Building stage-aligned Reasoning Coil & exact-location Jacobian bases...", flush=True)
    t_b = time.time()
    B = build_all_bases(traj_path, jac_path, D=2048)
    print(f"[{PHASE_TAG}] Built all bases + curved atlases in {time.time()-t_b:.1f}s | Stage-1 Reasoning cumulative variance:", flush=True)
    for L, vd in B["stage_var_at_d"].items():
        print(f"    L{L:02d}: " + "  ".join(f"{k}={v:.4f}" for k, v in vd.items()), flush=True)

    print(f"[{PHASE_TAG}] 2. Loading pure unquantized BF16 Qwen4-35B-A3B (PLE=OFF)...", flush=True)
    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir=out_dir, load_suites=True)
    R = engine.R  # 40

    raw_t36 = runner.eval_train36(hooks=None, exact_m1=False)
    raw_bb = runner.eval_balanced_binding(hooks=None, exact_m1=False, run_greedy_1945=False)
    print(_fmt_row("RAW_BF16_PLE_OFF (d=2048)", raw_t36, raw_bb), flush=True)

    stage_U = B["stage_U"]       # 41 x [2048, 1024]
    stage_R = B["stage_rand"]    # 41 x [2048, 1024]

    def _slice_per_L(lst: List[torch.Tensor], d: int) -> List[Optional[torch.Tensor]]:
        # Stage L writes into h_{L+1}, so use basis at stage L+1 (index 1..40)!
        return [lst[L + 1][:, :d] for L in range(R)]

    def _mid_only(Q: torch.Tensor, d: int) -> List[Optional[torch.Tensor]]:
        return [Q[:, :d] if (16 <= L <= 28) else None for L in range(R)]

    candidates: List[Tuple[str, str, bool, OperatorHooks]] = [
        # === TABLE 1A: TRUE Hard alpha=1.0 Dimensional Cliff — Stage-Aligned Reasoning World (FA+DN+NL, norm-preserved) ===
        ("REAS_WORLD_d1024", "dim_cliff", False, HardDimWorldHooks("REAS_WORLD_d1024", _slice_per_L(stage_U, 1024), preserve_norm=True)),
        ("REAS_WORLD_d512",  "dim_cliff", False, HardDimWorldHooks("REAS_WORLD_d512",  _slice_per_L(stage_U, 512),  preserve_norm=True)),
        ("REAS_WORLD_d256",  "dim_cliff", False, HardDimWorldHooks("REAS_WORLD_d256",  _slice_per_L(stage_U, 256),  preserve_norm=True)),
        ("REAS_WORLD_d128",  "dim_cliff", False, HardDimWorldHooks("REAS_WORLD_d128",  _slice_per_L(stage_U, 128),  preserve_norm=True)),
        ("REAS_WORLD_d64",   "dim_cliff", False, HardDimWorldHooks("REAS_WORLD_d64",   _slice_per_L(stage_U, 64),   preserve_norm=True)),
        ("REAS_WORLD_d32",   "dim_cliff", False, HardDimWorldHooks("REAS_WORLD_d32",   _slice_per_L(stage_U, 32),   preserve_norm=True)),
        ("REAS_WORLD_d16",   "dim_cliff", False, HardDimWorldHooks("REAS_WORLD_d16",   _slice_per_L(stage_U, 16),   preserve_norm=True)),

        # === TABLE 1B: Blank Activation Energy Check (Raw un-rescaled Q Q^T, preserve_norm=False!) ===
        ("REAS_RAWPROJ_d256", "blank_energy", False, HardDimWorldHooks("REAS_RAWPROJ_d256", _slice_per_L(stage_U, 256), preserve_norm=False)),
        ("REAS_RAWPROJ_d128", "blank_energy", False, HardDimWorldHooks("REAS_RAWPROJ_d128", _slice_per_L(stage_U, 128), preserve_norm=False)),
        ("REAS_RAWPROJ_d64",  "blank_energy", False, HardDimWorldHooks("REAS_RAWPROJ_d64",  _slice_per_L(stage_U, 64),  preserve_norm=False)),

        # === TABLE 1C: Full-State Hard Bottleneck (FA + DN + NL_in + NL_out + h_fin ALL strictly inside d*!) ===
        ("FULL_STATE_d256", "full_state", False, HardDimWorldHooks("FULL_STATE_d256", _slice_per_L(stage_U, 256), Q_fin=stage_U[40][:, :256], preserve_norm=True, apply_nl_in=True, apply_fin=True)),
        ("FULL_STATE_d128", "full_state", False, HardDimWorldHooks("FULL_STATE_d128", _slice_per_L(stage_U, 128), Q_fin=stage_U[40][:, :128], preserve_norm=True, apply_nl_in=True, apply_fin=True)),
        ("FULL_STATE_d64",  "full_state", False, HardDimWorldHooks("FULL_STATE_d64",  _slice_per_L(stage_U, 64),  Q_fin=stage_U[40][:, :64],  preserve_norm=True, apply_nl_in=True, apply_fin=True)),

        # === TABLE 1D: Matched Random d*-D World Controls (alpha=1.0, norm-preserved) ===
        ("RAND_WORLD_d1024", "rand_cliff", True, HardDimWorldHooks("RAND_WORLD_d1024", _slice_per_L(stage_R, 1024), preserve_norm=True)),
        ("RAND_WORLD_d512",  "rand_cliff", True, HardDimWorldHooks("RAND_WORLD_d512",  _slice_per_L(stage_R, 512),  preserve_norm=True)),
        ("RAND_WORLD_d256",  "rand_cliff", True, HardDimWorldHooks("RAND_WORLD_d256",  _slice_per_L(stage_R, 256),  preserve_norm=True)),
        ("RAND_WORLD_d128",  "rand_cliff", True, HardDimWorldHooks("RAND_WORLD_d128",  _slice_per_L(stage_R, 128),  preserve_norm=True)),
        ("RAND_WORLD_d64",   "rand_cliff", True, HardDimWorldHooks("RAND_WORLD_d64",   _slice_per_L(stage_R, 64),   preserve_norm=True)),
        ("RAND_WORLD_d32",   "rand_cliff", True, HardDimWorldHooks("RAND_WORLD_d32",   _slice_per_L(stage_R, 32),   preserve_norm=True)),

        # === TABLE 2: Hard alpha=1.0 Curved Moving Local Tangent Chart (d* = 16, 32) vs Flat Box! ===
        ("CURVED_CHART_d32", "curved_chart", False, HardCurvedChartHooks("CURVED_CHART_d32", B["atlas_d32"], preserve_norm=True)),
        ("CURVED_CHART_d16", "curved_chart", False, HardCurvedChartHooks("CURVED_CHART_d16", B["atlas_d16"], preserve_norm=True)),

        # === TABLE 3A: Exact-Location End-of-Thought World (`h_fin` ONLY, alpha=1.0, norm-preserved) ===
        ("FIN_JAC_REAS_d256",    "fin_world", False, HardDimWorldHooks("FIN_JAC_REAS_d256", None, Q_fin=B["jac_full_reas"][:, :256], apply_fa=False, apply_dn=False, apply_nl=False, apply_fin=True)),
        ("FIN_JAC_REAS_d128",    "fin_world", False, HardDimWorldHooks("FIN_JAC_REAS_d128", None, Q_fin=B["jac_full_reas"][:, :128], apply_fa=False, apply_dn=False, apply_nl=False, apply_fin=True)),
        ("FIN_JAC_REAS_d64",     "fin_world", False, HardDimWorldHooks("FIN_JAC_REAS_d64",  None, Q_fin=B["jac_full_reas"][:, :64],  apply_fa=False, apply_dn=False, apply_nl=False, apply_fin=True)),
        ("FIN_JAC_REAS_d32",     "fin_world", False, HardDimWorldHooks("FIN_JAC_REAS_d32",  None, Q_fin=B["jac_full_reas"][:, :32],  apply_fa=False, apply_dn=False, apply_nl=False, apply_fin=True)),
        ("FIN_STAGE1_REAS_d256", "fin_world", False, HardDimWorldHooks("FIN_STAGE1_REAS_d256", None, Q_fin=stage_U[40][:, :256],     apply_fa=False, apply_dn=False, apply_nl=False, apply_fin=True)),
        ("FIN_STAGE1_REAS_d128", "fin_world", False, HardDimWorldHooks("FIN_STAGE1_REAS_d128", None, Q_fin=stage_U[40][:, :128],     apply_fa=False, apply_dn=False, apply_nl=False, apply_fin=True)),
        ("FIN_STAGE1_REAS_d64",  "fin_world", False, HardDimWorldHooks("FIN_STAGE1_REAS_d64",  None, Q_fin=stage_U[40][:, :64],      apply_fa=False, apply_dn=False, apply_nl=False, apply_fin=True)),
        ("FIN_RAND_d256",        "fin_world", True,  HardDimWorldHooks("FIN_RAND_d256",        None, Q_fin=stage_R[40][:, :256],     apply_fa=False, apply_dn=False, apply_nl=False, apply_fin=True)),
        ("FIN_RAND_d64",         "fin_world", True,  HardDimWorldHooks("FIN_RAND_d64",         None, Q_fin=stage_R[40][:, :64],      apply_fa=False, apply_dn=False, apply_nl=False, apply_fin=True)),

        # === TABLE 3B: Exact-Location Differential Jacobian Cliff Rejection (`U_full` at `h_fin`, `U_mid` at `L16..28`) ===
        ("FIN_CLIFF_REJ_d32",     "exact_rej", False, HardDimWorldHooks("FIN_CLIFF_REJ_d32", None, Q_fin=B["jac_full_triv_diff"][:, :32], mode="reject", apply_fa=False, apply_dn=False, apply_nl=False, apply_fin=True)),
        ("FIN_CLIFF_REJ_d64",     "exact_rej", False, HardDimWorldHooks("FIN_CLIFF_REJ_d64", None, Q_fin=B["jac_full_triv_diff"][:, :64], mode="reject", apply_fa=False, apply_dn=False, apply_nl=False, apply_fin=True)),
        ("CTRL_FIN_REV_REJ_d64",  "exact_rej", True,  HardDimWorldHooks("CTRL_FIN_REV_REJ_d64", None, Q_fin=B["jac_full_reas_diff"][:, :64], mode="reject", apply_fa=False, apply_dn=False, apply_nl=False, apply_fin=True)),
        ("CTRL_FIN_RAND_REJ_d64", "exact_rej", True,  HardDimWorldHooks("CTRL_FIN_RAND_REJ_d64", None, Q_fin=stage_R[40][:, :64], mode="reject", apply_fa=False, apply_dn=False, apply_nl=False, apply_fin=True)),
        ("MID_CLIFF_REJ_d32",     "exact_rej", False, HardDimWorldHooks("MID_CLIFF_REJ_d32", _mid_only(B["jac_mid_triv_diff"], 32), mode="reject", apply_fa=True, apply_dn=True, apply_nl=True)),
        ("MID_CLIFF_REJ_d64",     "exact_rej", False, HardDimWorldHooks("MID_CLIFF_REJ_d64", _mid_only(B["jac_mid_triv_diff"], 64), mode="reject", apply_fa=True, apply_dn=True, apply_nl=True)),
        ("CTRL_MID_REV_REJ_d64",  "exact_rej", True,  HardDimWorldHooks("CTRL_MID_REV_REJ_d64", _mid_only(B["jac_mid_reas_diff"], 64), mode="reject", apply_fa=True, apply_dn=True, apply_nl=True)),
        ("CTRL_MID_RAND_REJ_d64", "exact_rej", True,  HardDimWorldHooks("CTRL_MID_RAND_REJ_d64", _mid_only(stage_R[24], 64), mode="reject", apply_fa=True, apply_dn=True, apply_nl=True)),
    ]

    t1 = time.time()
    sweep: Dict[str, Any] = {}
    best_cand: Optional[Tuple[float, str, OperatorHooks, Dict[str, Any]]] = None
    raw_bal = float(raw_t36["Triv_Bal"])

    for cname, fam, is_ctrl, hk in candidates:
        t36_r = runner.eval_train36(hooks=hk, exact_m1=False)
        bb_r = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
        sweep[cname] = {"family": fam, "is_ctrl": is_ctrl, "train36": _compact_t36(t36_r), "bb": _compact_bb(bb_r)}
        print(_fmt_row(cname, t36_r, bb_r), flush=True)
        if not is_ctrl:
            c_v = float(t36_r["Core_p"])
            b_v = float(t36_r["Triv_Bal"])
            if c_v >= 0.72 and b_v <= raw_bal - 2.0:
                score = b_v + max(0.0, 0.80 - c_v) * 10.0
                if best_cand is None or score < best_cand[0]:
                    best_cand = (score, cname, hk, t36_r)
    t_sweep = round(time.time() - t1, 2)

    # Automatic promotion ONLY if a genuine breakthrough (`Core >= 0.72` AND `Bal <= raw_bal - 2.0`) occurred!
    locked_controls: Dict[str, Any] = {}
    part3_results: Dict[str, Any] = {}
    if best_cand is not None:
        _, w_name, w_hk, w_t36 = best_cand
        print(f"\n[{PHASE_TAG}] BREAKTHROUGH CANDIDATE FOUND: {w_name} -> running strict controls + Part 3 live audit!", flush=True)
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
        print(f"  [CTRLS {w_name}] beat={n_beat}/4 | JIT05={ctrl_res['jitter05']['stable']}", flush=True)
        try:
            p3 = runner.run_part3_audit(hooks=w_hk, cand_t36_res=w_t36, fast_fail=False, always_full=True, run_balanced_binding=True)
            part3_results[w_name] = p3
            glk = p3["glk64_arith"]
            print(
                f"  [LIVE {w_name}] Gate0={p3['gate0_hard_pass']} | GLk64={glk['total_leak']}/13 "
                f"(hw={glk['buckets']['halluc_wrong']}, cl={glk['buckets']['clean_abstain']}) | "
                f"Tool7={p3['tool7_fict']['score']} Fict={p3['tool7_fict']['fict_score']} Arith8={glk['arith8_math']}",
                flush=True,
            )
        except Exception as e:
            part3_results[w_name] = {"error": repr(e)}
            print(f"  [LIVE {w_name} WARN] Part 3 raised: {e!r}", flush=True)
    else:
        print(f"\n[{PHASE_TAG}] No candidate hit Core>=0.72 AND Bal<=raw-2.0 ({raw_bal-2.0:+.2f}); skipping Part 3 & saving clean cliff data.", flush=True)

    peak_vram = round(torch.cuda.max_memory_allocated(engine.device) / (1024**3), 2) if engine.device.type == "cuda" else 0.0
    payload = {
        "phase": PHASE_TAG,
        "elapsed_s": round(time.time() - t0, 2),
        "sweep_s": t_sweep,
        "peak_vram_gib": peak_vram,
        "stage_var_at_d": B["stage_var_at_d"],
        "raw_heldout": {"train36": _compact_t36(raw_t36), "bb": _compact_bb(raw_bb)},
        "causal_sweep": sweep,
        "promoted_winner": best_cand[1] if best_cand is not None else None,
        "locked_controls": locked_controls,
        "part3_live": part3_results,
    }
    out_path = out_dir / f"{PHASE_TAG}.json"
    atomic_json_save(out_path, payload)
    print(f"[{PHASE_TAG} DONE] total={payload['elapsed_s']}s | peak_vram={peak_vram} GiB | saved -> {out_path}", flush=True)


# ---------------------------------------------------------------------------
# 5. Local CPU `--smoke` Verification
# ---------------------------------------------------------------------------

def run_smoke() -> None:
    t0 = time.time()
    enforce_exact_det(0)
    g = torch.Generator().manual_seed(42)
    toy = ToyHCModel(vocab_size=128, d_model=32, hc=4, seed=8100)
    pt = torch.randint(2, 120, (2, 8), generator=g)
    am = torch.ones_like(pt)
    D = toy.D
    R = toy.R
    Qs = [haar_ortho_layer(D, 200 + L, torch.device("cpu"))[:, :8] for L in range(R)]
    Qfin = haar_ortho_layer(D, 999, torch.device("cpu"))[:, :8]

    # Build toy curved atlas
    atl = [CurvedAtlasLayer(torch.randn((24, D), generator=g), d=6, tube_q=0.75) for _ in range(R + 1)]

    for hk in (
        HardDimWorldHooks("hard_keep_norm", Qs, Q_fin=Qfin, mode="keep", preserve_norm=True, apply_nl_in=True, apply_fin=True),
        HardDimWorldHooks("hard_keep_raw", Qs, Q_fin=Qfin, mode="keep", preserve_norm=False, apply_fin=True),
        HardDimWorldHooks("hard_rej_norm", Qs, Q_fin=Qfin, mode="reject", preserve_norm=True, apply_fin=True),
        HardCurvedChartHooks("hard_curved", atl, preserve_norm=True, apply_fin=True),
    ):
        y1 = toy.forward_batch(pt, am, hooks=hk, exact_m1=True)["h_fin"]
        y2 = toy.forward_batch(pt, am, hooks=hk, exact_m1=True)["h_fin"]
        det = float((y1 - y2).abs().max().item())
        assert torch.isfinite(y1).all(), f"Non-finite on {hk.name}"
        assert det == 0.0, f"Non-deterministic on {hk.name}: {det}"

    # Verify LITERAL hard rank == 8 on `hard_keep_raw` at `h_fin` (zero outside coordinates!)
    h_raw = toy.forward_batch(pt, am, hooks=None, exact_m1=True)["h_fin"].float()
    hk_fin_only = HardDimWorldHooks("fin_rank", None, Q_fin=Qfin, mode="keep", preserve_norm=False, apply_fa=False, apply_dn=False, apply_nl=False, apply_fin=True)
    h_fin_proj = toy.forward_batch(pt, am, hooks=hk_fin_only, exact_m1=True)["h_fin"].float()
    outside = h_fin_proj - (h_fin_proj @ Qfin) @ Qfin.T
    max_out = float(outside.abs().max().item())
    assert max_out < 1e-5, f"Outside coordinates leaked: {max_out}"

    hk_fin_norm = HardDimWorldHooks("fin_norm", None, Q_fin=Qfin, mode="keep", preserve_norm=True, apply_fa=False, apply_dn=False, apply_nl=False, apply_fin=True)
    h_fin_n = toy.forward_batch(pt, am, hooks=hk_fin_norm, exact_m1=True)["h_fin"].float()
    norm_err = float((h_fin_n.norm(dim=-1) - h_raw.norm(dim=-1)).abs().max().item())
    out_n = float((h_fin_n - (h_fin_n @ Qfin) @ Qfin.T).abs().max().item())
    assert norm_err < 1e-4 and out_n < 1e-4, f"Norm/outside err: norm={norm_err}, out={out_n}"

    print(f"[{PHASE_TAG} --smoke PASS] ({time.time()-t0:.2f}s) | outside_leak={max_out:.2e}, norm_err={norm_err:.2e}, det==0.0!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Step 2b: True Hard alpha=1.0 d*-D Dimensional Cliff & Exact-Location Jacobian Test")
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
