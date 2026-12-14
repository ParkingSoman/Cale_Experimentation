#!/usr/bin/env python3
"""
Phase 82: Causal Relativity (`CR-UNI-FIX`) vs. Causal Competition Against Self-Reinforcement (`CCSR-R`)
========================================================================================================
Pure unquantized BF16 (`Qwen/Qwen4-35B-A3B`, `PLE=OFF` PRIMARY + `PLE=ON` diagnostic),
zero-text, zero-SGD, zero-oracle-leak, 100% Hard Dense-MLP Swap identical!

Head-to-head shootout of two orthogonal, first-principles dynamical laws:
  - Family A (`CR-UNI-FIX`, 1 DOF gamma in [0, 1]):
      Eliminates token-specific strictly context-free (T=1) solo enrichment (`Implicit-PLE`)
      in exact `HC=4` hook spaces (`ai^0`, `ao^0`, `y_nl^0`) with zero-text centroid centering,
      exact zero branches, fixed `h_val` value purification (orthogonalized ONLY against `e_attn`,
      pre-KV-cache in `FullAttn` and `v_pre` in `DeltaNet`), and 2-axis `{h, e_t}` write protection:
        1. `P82_A1_CR_UNI_g100`     : Full `CR-UNI-FIX` (`gamma=1.0`, Attn `v_t`+`ao` & `OpaqueNLBlock` `y_nl`)
        2. `P82_A2_CR_UNI_g050`     : Half-strength `CR-UNI-FIX` (`gamma=0.5`)
        3. `P82_A3_CR_NL_ONLY_g100` : `OpaqueNLBlock`-only `CR-UNI-FIX` (`gamma=1.0`, isolates NL vs Attn)
  - Family B (`CCSR-R`, 0 DOF):
      Causal Competition Against Self-Reinforcement across all `J = 2*R = 80` unified residual events
      (`m_{t,j+1} = m_{t,j} + P_h w_tilde / ||w||`, neutral-first earliest-index tie-break, exact
      causal decode history cache):
        4. `P82_B1_CCSR_R`          : Pure 0-DOF `CCSR-R` across all `t >= 0`
        5. `P82_B2_CCSR_R_NOT0`     : BOS-protected 0-DOF `CCSR-R` (identity at `t = 0`)
  - Exact Matched Controls (Frozen in Stage 1 Head-to-Head):
        6. `P82_CTRL_A1_MIRROR`     : Unified exact mirrored null `z_mirror = z - p*a + b` on `A1`
        7. `P82_CTRL_A1_DERANGE`    : Strictly causal zero-text derangement `pi(id)=(id+7919)%V` on `A1`
        8. `P82_CTRL_B1_MIRROR`     : Unified exact 1-axis mirrored null on `B1`
"""
from __future__ import annotations

import argparse
import dataclasses
import inspect
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
for _p in (SCRIPT_DIR, LAB_DIR, LAB_DIR / "local_mac_lab", LAB_DIR / "vector_purify_lab"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bf16_fast_engine import (  # noqa: E402
    DeltaNetContext,
    FastFailConfig,
    FullAttnContext,
    NLContext,
    OperatorHooks,
    PhaseRunner,
    Qwen4BF16Engine,
    TargetLockedControlHooks,
    ToyHCModel,
    assert_dense_mlp_firewall,
    atomic_json_save,
    enforce_exact_det,
    hc_forward_vectorized,
    run_deltanet_vectorized,
    run_fullattn_vectorized,
)


# ---------------------------------------------------------------------------
# 1. Exact Pure Geometric Primitives (Exact Zero Branches, FP64 `< 1e-12`!)
# ---------------------------------------------------------------------------

def proj_perp_1(v: torch.Tensor, r: torch.Tensor, zero_tol: float = 1e-12) -> torch.Tensor:
    """Exact orthogonal projection `Pi_{r^perp}(v)` with explicit zero branch (zero `+eps` leakage)."""
    r2 = (r * r).sum(dim=-1, keepdim=True)
    ok = r2 > (zero_tol * zero_tol)
    safe_r2 = torch.where(ok, r2, torch.ones_like(r2))
    coef = torch.where(ok, (v * r).sum(dim=-1, keepdim=True) / safe_r2, torch.zeros_like(r2))
    return v - coef * r


def proj_perp_2(
    v: torch.Tensor,
    r1: torch.Tensor,
    r2: torch.Tensor,
    zero_tol: float = 1e-12,
) -> torch.Tensor:
    """Exact 2-axis Gram-Schmidt projection `Pi_{{r1, r2}^perp}(v)` (collinear-safe & zero-safe)."""
    v1 = proj_perp_1(v, r1, zero_tol=zero_tol)
    r2_p = proj_perp_1(r2, r1, zero_tol=zero_tol)
    r2_n = r2.norm(dim=-1, keepdim=True)
    r2p_2 = (r2_p * r2_p).sum(dim=-1, keepdim=True)
    thr2 = (1e-8 * r2_n).clamp_min(zero_tol).pow(2)
    ok2 = r2p_2 > thr2
    safe_2 = torch.where(ok2, r2p_2, torch.ones_like(r2p_2))
    coef2 = torch.where(ok2, (v1 * r2_p).sum(dim=-1, keepdim=True) / safe_2, torch.zeros_like(r2p_2))
    return v1 - coef2 * r2_p


def clamped_pos_remove(
    z: torch.Tensor,
    u: torch.Tensor,
    gamma: float,
    zero_tol: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exact clamped positive-alignment removal `R_gamma(z; u) = z - delta`:
      `delta = gamma * clip(<z, u_hat>, 0, ||u||) * u_hat` with exact zero branch when `||u|| <= zero_tol`.
    """
    g = float(gamma)
    if g == 0.0:
        return z, torch.zeros_like(z)
    u_n = u.norm(dim=-1, keepdim=True)
    ok = u_n > zero_tol
    safe_un = torch.where(ok, u_n, torch.ones_like(u_n))
    u_hat = torch.where(ok, u / safe_un, torch.zeros_like(u))
    proj = (z * u_hat).sum(dim=-1, keepdim=True)
    c = g * torch.clamp(proj, min=torch.zeros_like(u_n), max=u_n)
    delta = torch.where(ok, c * u_hat, torch.zeros_like(z))
    return z - delta, delta


def unified_mirror(
    z: torch.Tensor,
    d: torch.Tensor,
    r1: torch.Tensor,
    r2: Optional[torch.Tensor] = None,
    zero_tol: float = 1e-12,
) -> torch.Tensor:
    """
    Exact Unified Mirrored Geometric Null (`c_neon.md` §1.1.2 & `beta_r2.md` §4):
      For protected subspace `S = span(r1)` or `span(r1, r2)` with `d = z - z_tilde perp S`:
        `a = Pi_{S^perp}(z)`, `p = <d, a> / ||a||^2` (0 if `a=0`), `b = d - p*a`, `z_mirror = z - p*a + b`.
      Matches ALL 5 invariants identically (< 1e-12 FP64) for ALL gamma, clamped or unclamped!
    """
    a = proj_perp_1(z, r1, zero_tol=zero_tol) if r2 is None else proj_perp_2(z, r1, r2, zero_tol=zero_tol)
    a2 = (a * a).sum(dim=-1, keepdim=True)
    ok = a2 > (zero_tol * zero_tol)
    safe_a2 = torch.where(ok, a2, torch.ones_like(a2))
    p = torch.where(ok, (d * a).sum(dim=-1, keepdim=True) / safe_a2, torch.zeros_like(a2))
    pa = p * a
    b = d - pa
    return torch.where(ok, z - pa + b, z - d)


def ccsr_event_step(
    h_in: torch.Tensor,                    # [B, T, D] fp32/fp64
    w_in: torch.Tensor,                    # [B, T, D] fp32/fp64
    m_in: torch.Tensor,                    # [B, T, D] fp32/fp64 incoming history for current tokens
    m_past: Optional[torch.Tensor],        # [B, T_past, D] when decode (`T=1`), else None (prefill uses `m_in`)
    valid_cur: Optional[torch.Tensor],     # [B, T] bool (True on real tokens)
    past_valid: Optional[torch.Tensor],    # [B, T_past] bool when decode, else None
    is_decode: bool,
    protect_t0: bool = False,
    mirror_mode: bool = False,
    zero_tol: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Pure, FP64/FP32-exact single event of `CCSR-R` (`beta_r2.md` §2.C + `prop_beta.md` §2.2):
      - `a = P_h w`
      - `s* = argmax_{s in {empty} U {0..t-1}} <a_t, m_s>` (tie-break: neutral `empty` first, then earliest `s`!)
      - `n = P_h(m_t - m_{s*})`, `delta = I[<w,n>>0] * (<w,n>/||n||^2) * n`
      - `w_out = w - delta` (or `unified_mirror(w, delta, r1=h)` if `mirror_mode=True`)
      - `m_next = m_in + P_h w_out / ||w||` (exact zero branch when `||w|| <= zero_tol`)
    Returns `(w_out, m_next, info_dict)` where `info_dict` holds `(n_unit, active_mask, t0_active)` for DLA & stats!
    """
    B, T, D = h_in.shape
    dev = h_in.device
    dt = h_in.dtype

    a = proj_perp_1(w_in, h_in, zero_tol=zero_tol)  # [B, T, D]
    zeros_d = torch.zeros_like(m_in)

    if is_decode:
        if m_past is not None and int(m_past.shape[1]) > 0:
            scores = torch.bmm(a, m_past.transpose(1, 2))  # [B, 1, T_past]
            if past_valid is not None:
                scores = scores.masked_fill(~past_valid.bool().unsqueeze(1), float("-inf"))
            max_val, max_idx = scores.max(dim=-1)          # [B, 1], earliest index on ties!
            use_ext = max_val > 0.0                        # neutral `empty` (score=0.0) wins on ties!
            m_ext = m_past.gather(1, max_idx.unsqueeze(-1).expand(B, T, D))
            m_star = torch.where(use_ext.unsqueeze(-1), m_ext, zeros_d)
        else:
            m_star = zeros_d
    else:
        if T > 1:
            scores = torch.bmm(a, m_in.transpose(1, 2))    # [B, T, T]
            # Strictly lower-triangular `s < t` mask
            t_q = torch.arange(T, device=dev).view(1, T, 1)
            t_k = torch.arange(T, device=dev).view(1, 1, T)
            allowed = t_k < t_q                            # [1, T, T]
            if valid_cur is not None:
                allowed = allowed & valid_cur.bool().view(B, 1, T)
            scores = scores.masked_fill(~allowed, float("-inf"))
            max_val, max_idx = scores.max(dim=-1)          # [B, T], earliest index on ties!
            use_ext = max_val > 0.0                        # neutral `empty` (score=0.0) wins on ties!
            m_ext = m_in.gather(1, max_idx.unsqueeze(-1).expand(B, T, D))
            m_star = torch.where(use_ext.unsqueeze(-1), m_ext, zeros_d)
        else:
            m_star = zeros_d

    n = proj_perp_1(m_in - m_star, h_in, zero_tol=zero_tol)
    n2 = (n * n).sum(dim=-1, keepdim=True)
    wn = (w_in * n).sum(dim=-1, keepdim=True)
    ok_n = (n2 > (zero_tol * zero_tol)) & (wn > 0.0)
    if valid_cur is not None:
        ok_n = ok_n & valid_cur.bool().unsqueeze(-1)

    is_t0 = torch.zeros((B, T, 1), device=dev, dtype=torch.bool)
    if (not is_decode) and T >= 1:
        is_t0[:, 0, 0] = True
        if valid_cur is not None:
            is_t0 = is_t0 & valid_cur.bool().unsqueeze(-1)
    t0_active_raw = ok_n & is_t0
    if protect_t0:
        ok_n = ok_n & (~is_t0)

    safe_n2 = torch.where(ok_n, n2, torch.ones_like(n2))
    delta = torch.where(ok_n, (wn / safe_n2) * n, zeros_d)
    if mirror_mode:
        w_out = unified_mirror(w_in, delta, r1=h_in, r2=None, zero_tol=zero_tol)
    else:
        w_out = w_in - delta

    # Exact CCSR-R history update: `m_{t,j+1} = m_{t,j} + P_h w_out / ||w||` (exact zero branch!)
    w_norm = w_in.norm(dim=-1, keepdim=True)
    ok_w = w_norm > zero_tol
    if valid_cur is not None:
        ok_w = ok_w & valid_cur.bool().unsqueeze(-1)
    safe_wn = torch.where(ok_w, w_norm, torch.ones_like(w_norm))
    dm = torch.where(ok_w, proj_perp_1(w_out, h_in, zero_tol=zero_tol) / safe_wn, zeros_d)
    m_next = m_in + dm

    n_unit = torch.where(ok_n, n / torch.where(ok_n, n2.sqrt(), torch.ones_like(n2)), zeros_d)
    info = {
        "n_unit": n_unit,
        "active": ok_n.squeeze(-1),
        "t0_active": t0_active_raw.squeeze(-1),
    }
    return w_out, m_next, info


# ---------------------------------------------------------------------------
# 2. Zero-Text Isolated Solo Trajectory Backend (`T=1`, `PLE=OFF`, Cached by ID!)
# ---------------------------------------------------------------------------

class SoloTrajectoryBackend:
    """
    Zero-Text, Zero-Oracle, Zero-SGD Strictly Isolated `T=1` Backend for `CR-UNI-FIX`:
      - Freezes 3 per-layer first-moment centroids `(a_bar, o_bar, y_bar)` in exact `HC=4` hook
        spaces (`ai^0`, `ao^0`, `y_nl^0`) over `M=1024` deterministic uniform anonymous IDs!
      - Lazily evaluates & caches exact `T=1` (`exact_m1=True`, `PLE=OFF`) solo trajectories
        per unique ID on-demand (`< 1.5 GiB` BF16 for ~3,000 IDs, `0.0001s` lookup after first hit!).
      - ZERO cross-token coupling, ZERO future-token access, 0.00e+00 batch/decode invariant!
    """

    def __init__(
        self,
        engine: Any,
        n_centroid_ids: int = 1024,
        batch_chunk: int = 128,
    ) -> None:
        self.engine = engine
        self.R = int(engine.R)
        self.D = int(engine.D)
        self.V = int(engine.V)
        self.device = engine.device
        self.dtype = engine.dtype
        self.batch_chunk = int(batch_chunk)
        self._id_to_slot: Dict[int, int] = {}
        # Per-layer storage `[cap, D]` in engine dtype (BF16 on GPU, FP32 on CPU)
        self._ai_buf: List[List[torch.Tensor]] = [[] for _ in range(self.R)]
        self._ao_buf: List[List[torch.Tensor]] = [[] for _ in range(self.R)]
        self._ynl_buf: List[List[torch.Tensor]] = [[] for _ in range(self.R)]
        self._ai_cat: Optional[List[torch.Tensor]] = None
        self._ao_cat: Optional[List[torch.Tensor]] = None
        self._ynl_cat: Optional[List[torch.Tensor]] = None
        self._dirty = True

        # Freeze zero-text centroids over `M` uniform anonymous indices in `0..V-1` (strict T=1, PLE=OFF!)
        t0 = time.time()
        M = min(int(n_centroid_ids), self.V)
        uniform_ids = torch.linspace(0, self.V - 1, M).round().long().unique(sorted=True).tolist()
        self.n_centroid_ids = len(uniform_ids)
        self._ensure_ids_cached(uniform_ids)
        ai_c, ao_c, ynl_c = self._get_tables()
        slots = torch.tensor([self._id_to_slot[i] for i in uniform_ids], dtype=torch.long, device=self.device)
        self.a_bar: List[torch.Tensor] = [ai_c[L].index_select(0, slots).float().mean(dim=0).contiguous() for L in range(self.R)]
        self.o_bar: List[torch.Tensor] = [ao_c[L].index_select(0, slots).float().mean(dim=0).contiguous() for L in range(self.R)]
        self.y_bar: List[torch.Tensor] = [ynl_c[L].index_select(0, slots).float().mean(dim=0).contiguous() for L in range(self.R)]
        self.freeze_elapsed_s = round(time.time() - t0, 2)

    @torch.no_grad()
    def _run_t1_chunk(self, ids_1d: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        """Runs unmodified engine in strict `T=1` causal isolation (`S_0=0`, `A_11=1`, `PLE=OFF`, `exact_m1=True`)."""
        eng = self.engine
        Bc = int(ids_1d.shape[0])
        ids_2d = ids_1d.to(self.device).unsqueeze(1)  # [Bc, 1]
        am = torch.ones((Bc, 1), dtype=torch.long, device=self.device)
        pe, idx_m, conv_m = eng._make_pos_and_masks(ids_2d, am, cache=None)
        h = eng.embed_tokens(ids_2d).repeat(1, 1, eng.HC)

        ais, aos, ynls = [], [], []
        for L in range(self.R):
            lay = eng.layers[L]
            is_dn = lay.layer_type == "linear_attention"
            ai, _, ha, ainj = hc_forward_vectorized(
                lay.attn_hyper_connection, h, (), use_one_plus=eng.attn_hc_1p[L], exact_m1=True,
            )
            if is_dn:
                ao, _, _ = run_deltanet_vectorized(
                    lay.linear_attn, ai, {}, None, None, conv_m, L, None,
                    dn_1p=eng.dn_1p[L], return_3term_dla=False, exact_m1=True,
                )
            else:
                ao, _, _ = run_fullattn_vectorized(
                    lay.self_attn, ai, {}, pe, idx_m, None, L, None,
                    need_self_split=False, exact_m1=True, kv_valid_mask=am.bool(),
                )
            hpa = ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
            mi, _, hm, mj = hc_forward_vectorized(
                lay.mlp_hyper_connection, hpa, (), use_one_plus=eng.mlp_hc_1p[L], exact_m1=True,
            )
            y_nl = eng.nl_blocks[L].forward(mi.reshape(Bc, self.D), active_mask=None, exact_m1=True)
            h = hm + (y_nl.view(Bc, 1, self.D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)

            ais.append(ai[:, 0, :].detach().contiguous())
            aos.append(ao[:, 0, :].detach().contiguous())
            ynls.append(y_nl.detach().contiguous())
        return ais, aos, ynls

    @torch.no_grad()
    def _ensure_ids_cached(self, ids_list: Sequence[int]) -> None:
        missing = sorted({int(i) for i in ids_list if int(i) not in self._id_to_slot})
        if not missing:
            return
        cur_n = len(self._id_to_slot)
        for i, tid in enumerate(missing):
            self._id_to_slot[tid] = cur_n + i
        for s0 in range(0, len(missing), self.batch_chunk):
            sub = torch.tensor(missing[s0 : s0 + self.batch_chunk], dtype=torch.long, device=self.device)
            ais, aos, ynls = self._run_t1_chunk(sub)
            for L in range(self.R):
                self._ai_buf[L].append(ais[L])
                self._ao_buf[L].append(aos[L])
                self._ynl_buf[L].append(ynls[L])
        self._dirty = True

    def _get_tables(self) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        if self._dirty or self._ai_cat is None:
            self._ai_cat = [torch.cat(self._ai_buf[L], dim=0) for L in range(self.R)]
            self._ao_cat = [torch.cat(self._ao_buf[L], dim=0) for L in range(self.R)]
            self._ynl_cat = [torch.cat(self._ynl_buf[L], dim=0) for L in range(self.R)]
            self._dirty = False
        assert self._ai_cat is not None and self._ao_cat is not None and self._ynl_cat is not None
        return self._ai_cat, self._ao_cat, self._ynl_cat

    def lookup_slots(self, seq_ids: torch.Tensor) -> torch.Tensor:
        """Ensures all unique IDs in `seq_ids [B, T]` are cached and returns slot indices `[B, T]`."""
        flat = seq_ids.detach().cpu().reshape(-1).tolist()
        self._ensure_ids_cached(flat)
        slots = [self._id_to_slot[int(i)] for i in flat]
        return torch.tensor(slots, dtype=torch.long, device=self.device).view_as(seq_ids)

    def get_layer_solo(self, L: int, slots_bt: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(ai_solo, ao_solo, ynl_solo)` each `[B, T, D]` FP32 for layer `L`."""
        ai_c, ao_c, ynl_c = self._get_tables()
        B, T = slots_bt.shape
        sf = slots_bt.reshape(-1)
        return (
            ai_c[L].index_select(0, sf).view(B, T, self.D).float(),
            ao_c[L].index_select(0, sf).view(B, T, self.D).float(),
            ynl_c[L].index_select(0, sf).view(B, T, self.D).float(),
        )


# ---------------------------------------------------------------------------
# 3. Component-Blind `OperatorHooks`: Family A (`CR-UNI-FIX`) & Family B (`CCSR-R`)
# ---------------------------------------------------------------------------

class CausalRelativityHooks(OperatorHooks):
    """
    Family A: Fixed Causal Relativity (`CR-UNI-FIX`, 1 DOF gamma in [0, 1]) + Exact Controls:
      - `apply_attn=True`  : Site 1 `x_val` (pre-KV-cache FullAttn & DeltaNet `v_pre`, perp ONLY to `e_attn`!)
                             + Site 2 `ao` self-amplification guard (perp to `{ai, e_attn}`)
      - `apply_nl=True`    : Site 3 `OpaqueNLBlock` write guard (perp to `{mi, e_nl}`)
      - `mirror_mode=True` : Exact unified mirrored null `z_mirror = z - pa + b` at every site!
      - `derange_shift!=0` : Strictly causal zero-text ID derangement `pi(id) = (id + shift) % V`!
    """

    def __init__(
        self,
        name: str,
        family: str,
        gamma: float = 1.0,
        apply_attn: bool = True,
        apply_nl: bool = True,
        mirror_mode: bool = False,
        derange_shift: int = 0,
        ple_enabled: Optional[bool] = None,
    ) -> None:
        self.name = name
        self.family = family
        self.gamma = float(gamma)
        self.apply_attn = bool(apply_attn)
        self.apply_nl = bool(apply_nl)
        self.mirror_mode = bool(mirror_mode)
        self.derange_shift = int(derange_shift)
        self.ple_enabled = ple_enabled
        self.backend: Optional[SoloTrajectoryBackend] = None
        self._cur_slots: Optional[torch.Tensor] = None
        self._cur_valid: Optional[torch.Tensor] = None
        self._cur_is_decode: bool = False
        self._last_attn_proj: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        self.reset_diag_stats()

    def attach_backend(self, backend: SoloTrajectoryBackend) -> None:
        self.backend = backend

    def reset_diag_stats(self) -> None:
        self._n_val_act = 0
        self._n_val_tot = 0
        self._n_ao_act = 0
        self._n_ao_tot = 0
        self._n_nl_act = 0
        self._n_nl_tot = 0
        self._n_t0_act = 0
        self._n_t0_tot = 0

    def get_diag_stats(self) -> Dict[str, Any]:
        return {
            "val_act_rate": round(self._n_val_act / max(1, self._n_val_tot), 4),
            "ao_act_rate": round(self._n_ao_act / max(1, self._n_ao_tot), 4),
            "nl_act_rate": round(self._n_nl_act / max(1, self._n_nl_tot), 4),
            "t0_act_rate": round(self._n_t0_act / max(1, self._n_t0_tot), 4),
        }

    def clone_variant(self, name: str, ple_enabled: Optional[bool] = None) -> "CausalRelativityHooks":
        h = CausalRelativityHooks(
            name=name, family=self.family, gamma=self.gamma,
            apply_attn=self.apply_attn, apply_nl=self.apply_nl,
            mirror_mode=self.mirror_mode, derange_shift=self.derange_shift,
            ple_enabled=self.ple_enabled if ple_enabled is None else ple_enabled,
        )
        if self.backend is not None:
            h.attach_backend(self.backend)
        return h

    def on_step_start(
        self,
        seq_ids: torch.Tensor,
        valid_mask: Optional[torch.Tensor],
        is_decode: bool = False,
    ) -> None:
        assert self.backend is not None, f"{self.name}: call attach_backend() before forward!"
        eff_ids = (seq_ids + self.derange_shift) % self.backend.V if self.derange_shift != 0 else seq_ids
        self._cur_slots = self.backend.lookup_slots(eff_ids)
        self._cur_valid = valid_mask.bool() if valid_mask is not None else torch.ones_like(seq_ids, dtype=torch.bool)
        self._cur_is_decode = bool(is_decode)
        self._last_attn_proj.clear()

    def init_streams(self, h_embed: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {"embed": h_embed.float()}

    def requested_attn_streams(self, L: int, is_dn: bool) -> Tuple[str, ...]:
        _ = (L, is_dn)
        return ("embed",) if self.apply_attn else ()

    def requested_mlp_streams(self, L: int) -> Tuple[str, ...]:
        _ = L
        return ("embed",) if self.apply_nl else ()

    def _compute_x_val(self, L: int, x_in: torch.Tensor, e_attn: torch.Tensor) -> torch.Tensor:
        assert self.backend is not None and self._cur_slots is not None
        ai_solo, _, _ = self.backend.get_layer_solo(L, self._cur_slots)
        a_bar = self.backend.a_bar[L].view(1, 1, -1)
        # CRITICAL FIX (`c_neon.md` §1.1.1): orthogonalize ONLY against `e_attn`, NEVER against `x_in`!
        p_spec = proj_perp_1(ai_solo - a_bar, e_attn.float())
        z_val = x_in.float() - a_bar
        z_new, d_val = clamped_pos_remove(z_val, p_spec, self.gamma)
        if self._cur_valid is not None:
            vm = self._cur_valid
            act = (d_val.norm(dim=-1) > 1e-7) & vm
            self._n_val_act += int(act.sum().item())
            self._n_val_tot += int(vm.sum().item())
            if (not self._cur_is_decode) and int(vm.shape[1]) >= 1:
                self._n_t0_act += int(act[:, 0].sum().item())
                self._n_t0_tot += int(vm[:, 0].sum().item())
        if self.mirror_mode:
            z_out = unified_mirror(z_val, d_val, r1=e_attn.float(), r2=None)
        else:
            z_out = z_new
        return (a_bar + z_out).to(x_in.dtype)

    def _purify_ao(self, L: int, x_in: torch.Tensor, e_attn: torch.Tensor, ao_base: torch.Tensor) -> torch.Tensor:
        assert self.backend is not None and self._cur_slots is not None
        _, ao_solo, _ = self.backend.get_layer_solo(L, self._cur_slots)
        o_bar = self.backend.o_bar[L].view(1, 1, -1)
        d_attn = proj_perp_2(ao_solo - o_bar, x_in.float(), e_attn.float())
        z_ao = ao_base.float() - o_bar
        z_new, d_ao = clamped_pos_remove(z_ao, d_attn, self.gamma)
        if self._cur_valid is not None:
            vm = self._cur_valid
            act = (d_ao.norm(dim=-1) > 1e-7) & vm
            self._n_ao_act += int(act.sum().item())
            self._n_ao_tot += int(vm.sum().item())
        if self.mirror_mode:
            z_out = unified_mirror(z_ao, d_ao, r1=x_in.float(), r2=e_attn.float())
            ao_eff = (o_bar + z_out).to(ao_base.dtype)
        else:
            ao_eff = (o_bar + z_new).to(ao_base.dtype)
        dn = d_attn.norm(dim=-1, keepdim=True)
        u_hat = torch.where(dn > 1e-12, d_attn / dn.clamp_min(1e-12), torch.zeros_like(d_attn))
        self._last_attn_proj[L] = (u_hat, (ao_base.float() - ao_eff.float()))
        return ao_eff

    def edit_fullattn_v_in(
        self,
        x_in: torch.Tensor,
        x_streams: Dict[str, torch.Tensor],
        L: int,
    ) -> Optional[torch.Tensor]:
        if (not self.apply_attn) or self.gamma == 0.0:
            return None
        e_attn = x_streams["embed"]
        return self._compute_x_val(L, x_in, e_attn)

    def edit_fullattn(self, ctx: FullAttnContext) -> Optional[torch.Tensor]:
        if (not self.apply_attn) or self.gamma == 0.0:
            return None
        ao_base = ctx.eval_default()
        return self._purify_ao(ctx.L, ctx.x_in, ctx.x_streams["embed"], ao_base)

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        if (not self.apply_attn) or self.gamma == 0.0:
            return None
        e_attn = ctx.x_streams["embed"]
        x_val = self._compute_x_val(ctx.L, ctx.x_in, e_attn)
        v_pre_eff = ctx.project_v_pre(x_val)
        mqkv_eff = torch.cat([ctx.mqkv_pre[:, :, : 2 * ctx.key_dim], v_pre_eff], dim=-1)
        ao_val, _, _ = ctx.run_conv_and_rule(mqkv_eff)
        return self._purify_ao(ctx.L, ctx.x_in, e_attn, ao_val)

    def apply_attn_dla_linear(
        self,
        L: int,
        is_dn: bool,
        pos_b: torch.Tensor,
        terms: List[torch.Tensor],
        ao_in_at: torch.Tensor,
        ao_eff_at: torch.Tensor,
    ) -> Optional[List[torch.Tensor]]:
        _ = is_dn
        if L not in self._last_attn_proj:
            return None
        u_hat, d_ao_bt = self._last_attn_proj[L]
        B = int(pos_b.shape[0])
        b_idx = torch.arange(B, device=pos_b.device)
        u_at = u_hat[b_idx, pos_b]                    # [B, D]
        delta_at = ao_in_at - ao_eff_at               # [B, D] (exact!)
        # Attribute delta across channels proportional to each channel's alignment with `u_at`
        projs = [(t * u_at).sum(dim=-1, keepdim=True) for t in terms]
        p_sum = sum(projs)
        use_p = p_sum.abs() > 1e-4
        inv_k = 1.0 / float(len(terms))
        out: List[torch.Tensor] = []
        for t, pi in zip(terms, projs):
            w_i = torch.where(use_p, pi / torch.where(use_p, p_sum, torch.ones_like(p_sum)), torch.full_like(p_sum, inv_k))
            out.append(t - w_i * delta_at)
        return out

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        y_raw = ctx.F_nl.forward(ctx.m_full, active_mask=None, exact_m1=ctx.exact_m1)
        if (not self.apply_nl) or self.gamma == 0.0:
            return y_raw, {}
        assert self.backend is not None and self._cur_slots is not None
        _, _, ynl_solo_bt = self.backend.get_layer_solo(ctx.L, self._cur_slots)
        ynl_flat = ynl_solo_bt.reshape(-1, ynl_solo_bt.shape[-1])
        ynl_sub = ynl_flat.index_select(0, ctx.act_idx) if ctx.act_idx is not None else ynl_flat
        e_nl = ctx.m_streams["embed"].float()
        y_bar = self.backend.y_bar[ctx.L].view(1, -1)
        # 2-axis orthogonalization against `{m_full, e_nl}` + centered removal!
        d_nl = proj_perp_2(ynl_sub - y_bar, ctx.m_full.float(), e_nl)
        z_nl = y_raw.float() - y_bar
        z_new, d_y = clamped_pos_remove(z_nl, d_nl, self.gamma)
        act_nl = d_y.norm(dim=-1) > 1e-7
        self._n_nl_act += int(act_nl.sum().item())
        self._n_nl_tot += int(act_nl.numel())
        if self.mirror_mode:
            z_out = unified_mirror(z_nl, d_y, r1=ctx.m_full.float(), r2=e_nl)
            return (y_bar + z_out).to(y_raw.dtype), {}
        return (y_bar + z_new).to(y_raw.dtype), {}


class CCSRHooks(OperatorHooks):
    """
    Family B: Causal Competition Against Self-Reinforcement (`CCSR-R`, 0 DOF) + BOS-Safe & Mirror Variants:
      - Unified residual events `j = 2*L` (Attn) and `j = 2*L + 1` (OpaqueNLBlock).
      - Exact causal history cache in `plugin_states[f"seq_m_{j}"]` (auto-left-aligned, auto-compacted, auto-cloned!).
      - `protect_t0=True`  : `P82_B2_CCSR_R_NOT0` (leaves BOS `t=0` untouched while still recording `m_{0,j+1}`).
      - `mirror_mode=True` : `P82_CTRL_B1_MIRROR` (exact 1-axis mirrored null `z_mirror = z - pa + b`).
    """

    def __init__(
        self,
        name: str,
        family: str,
        protect_t0: bool = False,
        mirror_mode: bool = False,
        ple_enabled: Optional[bool] = None,
    ) -> None:
        self.name = name
        self.family = family
        self.protect_t0 = bool(protect_t0)
        self.mirror_mode = bool(mirror_mode)
        self.ple_enabled = ple_enabled
        self._m_cur: Optional[torch.Tensor] = None
        self._cur_valid: Optional[torch.Tensor] = None
        self._last_attn_info: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        self.reset_diag_stats()

    def reset_diag_stats(self) -> None:
        self._n_attn_act = 0
        self._n_attn_tot = 0
        self._n_nl_act = 0
        self._n_nl_tot = 0
        self._n_t0_raw_act = 0
        self._n_t0_tot = 0

    def get_diag_stats(self) -> Dict[str, Any]:
        return {
            "attn_act_rate": round(self._n_attn_act / max(1, self._n_attn_tot), 4),
            "nl_act_rate": round(self._n_nl_act / max(1, self._n_nl_tot), 4),
            "t0_raw_act_rate": round(self._n_t0_raw_act / max(1, self._n_t0_tot), 4),
        }

    def clone_variant(self, name: str, ple_enabled: Optional[bool] = None) -> "CCSRHooks":
        return CCSRHooks(
            name=name, family=self.family, protect_t0=self.protect_t0,
            mirror_mode=self.mirror_mode,
            ple_enabled=self.ple_enabled if ple_enabled is None else ple_enabled,
        )

    def on_step_start(
        self,
        seq_ids: torch.Tensor,
        valid_mask: Optional[torch.Tensor],
        is_decode: bool = False,
    ) -> None:
        _ = (seq_ids, is_decode)
        self._m_cur = None
        self._cur_valid = valid_mask.bool() if valid_mask is not None else torch.ones_like(seq_ids, dtype=torch.bool)
        self._last_attn_info.clear()

    def _run_event(
        self,
        j: int,
        h_bt: torch.Tensor,
        w_bt: torch.Tensor,
        valid_cur: Optional[torch.Tensor],
        kv_valid_mask: Optional[torch.Tensor],
        plugin_states: Optional[Dict[str, torch.Tensor]],
        is_decode: bool,
        is_attn: bool,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B, T, D = h_bt.shape
        if self._m_cur is None or self._m_cur.shape != (B, T, D):
            self._m_cur = torch.zeros((B, T, D), device=h_bt.device, dtype=torch.float32)
        m_in = self._m_cur

        key = f"seq_m_{j}"
        m_past: Optional[torch.Tensor] = None
        past_valid: Optional[torch.Tensor] = None
        if is_decode:
            assert plugin_states is not None and key in plugin_states, f"Missing CCSR decode state {key}!"
            m_past = plugin_states[key]
            if kv_valid_mask is not None and int(kv_valid_mask.shape[1]) == int(m_past.shape[1]) + 1:
                past_valid = kv_valid_mask[:, :-1]
        elif plugin_states is not None:
            # Cache incoming `m_in` before updating (`seq_*` is auto-left-aligned after prefill!)
            plugin_states[key] = m_in.detach().clone()

        w_out, m_next, info = ccsr_event_step(
            h_in=h_bt.float(),
            w_in=w_bt.float(),
            m_in=m_in,
            m_past=m_past,
            valid_cur=valid_cur,
            past_valid=past_valid,
            is_decode=is_decode,
            protect_t0=self.protect_t0,
            mirror_mode=self.mirror_mode,
        )
        if is_decode and plugin_states is not None:
            assert m_past is not None
            plugin_states[key] = torch.cat([m_past, m_in.detach()], dim=1)
        self._m_cur = m_next

        vm = valid_cur if valid_cur is not None else torch.ones((B, T), device=h_bt.device, dtype=torch.bool)
        if is_attn:
            self._n_attn_act += int(info["active"].sum().item())
            self._n_attn_tot += int(vm.sum().item())
        else:
            self._n_nl_act += int(info["active"].sum().item())
            self._n_nl_tot += int(vm.sum().item())
        if (not is_decode) and T >= 1:
            self._n_t0_raw_act += int(info["t0_active"][:, 0].sum().item())
            self._n_t0_tot += int(vm[:, 0].sum().item())
        return w_out.to(w_bt.dtype), info

    def edit_fullattn(self, ctx: FullAttnContext) -> Optional[torch.Tensor]:
        ao_raw = ctx.eval_default()
        v_cur = ctx.valid_mask if ctx.valid_mask is not None else self._cur_valid
        ao_eff, info = self._run_event(
            j=2 * ctx.L, h_bt=ctx.x_in, w_bt=ao_raw,
            valid_cur=v_cur, kv_valid_mask=ctx.kv_valid_mask,
            plugin_states=ctx.plugin_states, is_decode=ctx.is_decode, is_attn=True,
        )
        self._last_attn_info[ctx.L] = (info["n_unit"], info["active"])
        return ao_eff

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        v_cur = ctx.valid_mask if ctx.valid_mask is not None else self._cur_valid
        is_dec = bool(ctx.is_decode and ctx.kv_valid_mask is not None and int(ctx.kv_valid_mask.shape[1]) > 1)
        ao_eff, info = self._run_event(
            j=2 * ctx.L, h_bt=ctx.x_in, w_bt=ctx.ao_raw,
            valid_cur=v_cur, kv_valid_mask=ctx.kv_valid_mask,
            plugin_states=ctx.plugin_states, is_decode=is_dec, is_attn=True,
        )
        self._last_attn_info[ctx.L] = (info["n_unit"], info["active"])
        return ao_eff

    def apply_attn_dla_linear(
        self,
        L: int,
        is_dn: bool,
        pos_b: torch.Tensor,
        terms: List[torch.Tensor],
        ao_in_at: torch.Tensor,
        ao_eff_at: torch.Tensor,
    ) -> Optional[List[torch.Tensor]]:
        _ = (is_dn, ao_in_at, ao_eff_at)
        if self.mirror_mode or L not in self._last_attn_info:
            return None
        n_unit_bt, act_bt = self._last_attn_info[L]
        B = int(pos_b.shape[0])
        b_idx = torch.arange(B, device=pos_b.device)
        nu = n_unit_bt[b_idx, pos_b]                 # [B, D]
        ac = act_bt[b_idx, pos_b].unsqueeze(-1)      # [B, 1]
        # Exact rank-1 linear projection L_n(t_i) = t_i - I[active] * (t_i . nu) * nu!
        return [torch.where(ac, t - (t * nu).sum(dim=-1, keepdim=True) * nu, t) for t in terms]

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        y_raw_sub = ctx.F_nl.forward(ctx.m_full, active_mask=None, exact_m1=ctx.exact_m1)
        B, T = ctx.B, ctx.T
        D = int(ctx.m_full.shape[-1])
        if ctx.act_idx is not None:
            h_flat = torch.zeros((B * T, D), device=ctx.m_full.device, dtype=ctx.m_full.dtype)
            w_flat = torch.zeros((B * T, D), device=ctx.m_full.device, dtype=y_raw_sub.dtype)
            h_flat.index_copy_(0, ctx.act_idx, ctx.m_full)
            w_flat.index_copy_(0, ctx.act_idx, y_raw_sub)
            h_bt = h_flat.view(B, T, D)
            w_bt = w_flat.view(B, T, D)
        else:
            h_bt = ctx.m_full.view(B, T, D)
            w_bt = y_raw_sub.view(B, T, D)
        v_cur = ctx.valid_mask if ctx.valid_mask is not None else self._cur_valid
        y_eff_bt, _ = self._run_event(
            j=2 * ctx.L + 1, h_bt=h_bt, w_bt=w_bt,
            valid_cur=v_cur, kv_valid_mask=ctx.kv_valid_mask,
            plugin_states=ctx.plugin_states, is_decode=ctx.is_decode, is_attn=False,
        )
        if ctx.act_idx is not None:
            return y_eff_bt.reshape(B * T, D).index_select(0, ctx.act_idx), {}
        return y_eff_bt.reshape(B * T, D), {}


# ---------------------------------------------------------------------------
# 4. Part 1a: Strictly Zero-Oracle-Leak Candidate Freeze (`signature == ["dev"]`)
# ---------------------------------------------------------------------------

def build_p82_preregistered_candidates(dev: torch.device) -> List[OperatorHooks]:
    """
    STRICT ZERO-ORACLE-LEAK FREEZE (`inspect.signature == ["dev"]` asserted BEFORE loading any oracle!):
      EXACTLY 8 frozen Phase 82 candidates (3 Family A + 2 Family B + 3 exact matched controls).
    """
    _ = dev
    return [
        # Family A — Fixed Causal Relativity (`CR-UNI-FIX`, 1 DOF gamma)
        CausalRelativityHooks("P82_A1_CR_UNI_g100", "A_CR_UNI", gamma=1.0, apply_attn=True, apply_nl=True),
        CausalRelativityHooks("P82_A2_CR_UNI_g050", "A_CR_UNI", gamma=0.5, apply_attn=True, apply_nl=True),
        CausalRelativityHooks("P82_A3_CR_NL_ONLY_g100", "A_CR_UNI", gamma=1.0, apply_attn=False, apply_nl=True),
        # Family B — Causal Competition Against Self-Reinforcement (`CCSR-R`, 0 DOF)
        CCSRHooks("P82_B1_CCSR_R", "B_CCSR_R", protect_t0=False, mirror_mode=False),
        CCSRHooks("P82_B2_CCSR_R_NOT0", "B_CCSR_R", protect_t0=True, mirror_mode=False),
        # Exact Matched Controls (Frozen Head-to-Head!)
        CausalRelativityHooks("P82_CTRL_A1_MIRROR", "CTRL_A", gamma=1.0, apply_attn=True, apply_nl=True, mirror_mode=True),
        CausalRelativityHooks("P82_CTRL_A1_DERANGE", "CTRL_A", gamma=1.0, apply_attn=True, apply_nl=True, derange_shift=7919),
        CCSRHooks("P82_CTRL_B1_MIRROR", "CTRL_B", protect_t0=False, mirror_mode=True),
    ]


# ---------------------------------------------------------------------------
# 5. Hardened CPU `--smoke` Suite (`T1`–`T7`, MUST ALL PASS BEFORE BLACKWELL!)
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[P82 SMOKE] Running Phase 82 hardened CPU verification suite (T1-T7)...", flush=True)
    enforce_exact_det(82)

    # T1: Extended AST Firewall + Zero-Oracle Freeze (`signature == ["dev"]`)
    for obj in (
        proj_perp_1, proj_perp_2, clamped_pos_remove, unified_mirror,
        ccsr_event_step, CausalRelativityHooks, CCSRHooks, build_p82_preregistered_candidates,
    ):
        assert_dense_mlp_firewall(obj)
    assert_dense_mlp_firewall(build_p82_preregistered_candidates, cand_builder_fn=build_p82_preregistered_candidates)
    assert list(inspect.signature(build_p82_preregistered_candidates).parameters.keys()) == ["dev"]
    cands = build_p82_preregistered_candidates(torch.device("cpu"))
    assert len(cands) == 8, f"Expected 8 frozen Phase 82 candidates, got {len(cands)}"
    print("  [SMOKE T1] AST Firewall + Zero-Oracle Freeze (8 frozen candidates) PASS!", flush=True)

    # T2: Alpha Exact FP64 Properties (`h_val != ai` catching R2 no-op bug, bias invariance, e/h protection, gamma=0)
    g64 = torch.Generator(device="cpu").manual_seed(8201)
    D = 32
    e_a = torch.randn((3, D), generator=g64, dtype=torch.float64)
    a_bar = torch.randn((1, D), generator=g64, dtype=torch.float64) * 0.5
    v_fact = proj_perp_1(torch.randn((3, D), generator=g64, dtype=torch.float64), e_a)
    ai_solo = a_bar + e_a + v_fact
    p_spec = proj_perp_1(ai_solo - a_bar, e_a)
    z_new, d_val = clamped_pos_remove(ai_solo - a_bar, p_spec, gamma=1.0)
    x_val = a_bar + z_new
    # (a) MUST NOT be no-op (`h_val != ai`) AND 100% elimination of `v_fact` at gamma=1!
    assert float((x_val - ai_solo).norm(dim=-1).min().item()) > 0.5, "REGRESSION: h_val == ai no-op bug!"
    err_elim = float((x_val - (a_bar + e_a)).abs().max().item())
    assert err_elim < 1e-12, f"Solo p_spec elimination failed: {err_elim}"
    # (b) Exact e_attn & h radial preservation on NL write (`< 1e-12` FP64)
    m_in = torch.randn((3, D), generator=g64, dtype=torch.float64)
    e_nl = torch.randn((3, D), generator=g64, dtype=torch.float64)
    y_bar = torch.randn((1, D), generator=g64, dtype=torch.float64)
    y_solo = torch.randn((3, D), generator=g64, dtype=torch.float64)
    y_raw = torch.randn((3, D), generator=g64, dtype=torch.float64)
    d_nl = proj_perp_2(y_solo - y_bar, m_in, e_nl)
    z_nl_new, d_y = clamped_pos_remove(y_raw - y_bar, d_nl, gamma=1.0)
    y_eff = y_bar + z_nl_new
    err_rad = float(((y_eff - y_raw) * m_in).sum(dim=-1).abs().max().item())
    err_sym = float(((y_eff - y_raw) * e_nl).sum(dim=-1).abs().max().item())
    assert max(err_rad, err_sym) < 1e-12, f"Radial/symbol preservation failed: {err_rad}, {err_sym}"
    # (c) Exact constant-bias invariance (`F -> F + b`) on BOTH `d_nl` and `d_y` (`< 1e-12` FP64)
    b_shift = torch.randn((1, D), generator=g64, dtype=torch.float64) * 5.0
    d_nl_b = proj_perp_2((y_solo + b_shift) - (y_bar + b_shift), m_in, e_nl)
    _, d_y_b = clamped_pos_remove((y_raw + b_shift) - (y_bar + b_shift), d_nl_b, gamma=1.0)
    err_bias = max(float((d_nl_b - d_nl).abs().max().item()), float((d_y_b - d_y).abs().max().item()))
    assert err_bias < 1e-12, f"Bias invariance failed: {err_bias}"
    # (d) Exact gamma=0 identity
    z0, d0 = clamped_pos_remove(y_raw - y_bar, d_nl, gamma=0.0)
    assert float(d0.abs().max().item()) == 0.0 and float((z0 - (y_raw - y_bar)).abs().max().item()) == 0.0
    print(f"  [SMOKE T2] AlphaExact: h_val!=ai PASS, elim={err_elim:.1e}, rad/sym={max(err_rad,err_sym):.1e}, bias={err_bias:.1e}, g0=0.0 PASS!", flush=True)

    # T3: Beta Exact FP64 Hand-Test + Theorems A-F + CCSR-R `||dm|| <= 1`
    e1 = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]], dtype=torch.float64)
    e2 = torch.tensor([[[0.0, 1.0, 0.0, 0.0]]], dtype=torch.float64)
    e3 = torch.tensor([[[0.0, 0.0, 1.0, 0.0]]], dtype=torch.float64)
    h_b = torch.cat([e1, e1], dim=1)                         # [1, 2, 4]
    w_b = torch.cat([e3, 2.0 * e1 + 2.0 * e2 + e3], dim=1)   # t=1 has w=2e1+2e2+e3
    m_b = torch.cat([e3, e2], dim=1)                         # s=0 has m_s=e3, t=1 has m_t=e2
    w_out_b, m_next_b, _ = ccsr_event_step(h_b, w_b, m_b, None, None, None, is_decode=False)
    w_exp = 2.0 * e1 + 1.5 * e2 + 1.5 * e3
    err_hand = float((w_out_b[:, 1:2, :] - w_exp).abs().max().item())
    assert err_hand < 1e-12, f"Beta hand-test failed: {err_hand}"
    # Check Theorems A, C, D, and CCSR-R `||dm|| <= 1` on random FP64 sequence
    hr = torch.randn((2, 6, D), generator=g64, dtype=torch.float64)
    wr = torch.randn((2, 6, D), generator=g64, dtype=torch.float64)
    mr = torch.randn((2, 6, D), generator=g64, dtype=torch.float64)
    w_o, m_n, _ = ccsr_event_step(hr, wr, mr, None, None, None, is_decode=False)
    d_b = wr - w_o
    # Theorem C (radial preservation) & D (Pythagorean energy)
    err_tc = float(((w_o - wr) * hr).sum(dim=-1).abs().max().item())
    err_td = float((w_o.pow(2).sum(-1) + d_b.pow(2).sum(-1) - wr.pow(2).sum(-1)).abs().max().item())
    # Theorem A (elimination of private positive reinforcement)
    pw = proj_perp_1(w_o, hr)
    self_sc = (pw * mr).sum(dim=-1)
    ext_all = torch.bmm(pw, mr.transpose(1, 2))
    t_q = torch.arange(6).view(1, 6, 1)
    t_k = torch.arange(6).view(1, 1, 6)
    ext_all = ext_all.masked_fill(~(t_k < t_q), float("-inf"))
    ext_max = torch.clamp(ext_all.max(dim=-1).values, min=0.0)
    viol_ta = float((self_sc - ext_max).max().item())
    # CCSR-R `||dm|| <= 1 + 1e-12`
    max_dm = float((m_n - mr).norm(dim=-1).max().item())
    assert err_tc < 1e-12 and err_td < 1e-12 and viol_ta < 1e-12 and max_dm <= 1.0 + 1e-12
    print(f"  [SMOKE T3] BetaExact: hand={err_hand:.1e}, ThmA={viol_ta:.1e}, ThmC={err_tc:.1e}, ThmD={err_td:.1e}, max||dm||={max_dm:.4f}<=1 PASS!", flush=True)

    # T4: Exact Unified Mirror (`z_mirror = z - p*a + b`) vs Broken R2 `p = ||d||^2/||a||^2`!
    z_t = torch.randn((4, D), generator=g64, dtype=torch.float64)
    r1_t = torch.randn((4, D), generator=g64, dtype=torch.float64)
    r2_t = torch.randn((4, D), generator=g64, dtype=torch.float64)
    u_raw = proj_perp_2(torch.randn((4, D), generator=g64, dtype=torch.float64), r1_t, r2_t)
    # Ensure positive alignment for gamma=0.5 test
    sgn_u = torch.where((z_t * u_raw).sum(-1, keepdim=True) >= 0, 1.0, -1.0)
    u_pos = sgn_u * u_raw * 10.0  # unclamped at gamma=0.5
    z_c, d_c = clamped_pos_remove(z_t, u_pos, gamma=0.5)
    z_m = unified_mirror(z_t, d_c, r1=r1_t, r2=r2_t)
    # Verify ALL 5 invariants `< 1e-12` FP64!
    e_m1 = max(float(((z_m - z_c) * r1_t).sum(-1).abs().max().item()), float(((z_m - z_c) * r2_t).sum(-1).abs().max().item()))
    e_m2 = float((z_m.norm(dim=-1) - z_c.norm(dim=-1)).abs().max().item())
    e_m3 = float(((z_m - z_t).norm(dim=-1) - (z_c - z_t).norm(dim=-1)).abs().max().item())
    e_m4 = float((proj_perp_2(z_m, r1_t, r2_t).norm(dim=-1) - proj_perp_2(z_c, r1_t, r2_t).norm(dim=-1)).abs().max().item())
    e_m5 = float(((z_m * z_t).sum(-1) - (z_c * z_t).sum(-1)).abs().max().item())
    assert max(e_m1, e_m2, e_m3, e_m4, e_m5) < 1e-12, f"Unified mirror 5-invariant fail: {(e_m1,e_m2,e_m3,e_m4,e_m5)}"
    # Verify broken R2 formula `p_bad = ||d||^2 / ||a||^2` FAILS norm/chord parity at gamma=0.5!
    a_t = proj_perp_2(z_t, r1_t, r2_t)
    p_bad = d_c.pow(2).sum(-1, keepdim=True) / a_t.pow(2).sum(-1, keepdim=True)
    z_bad = z_t - p_bad * a_t + (d_c - p_bad * a_t)
    bad_err = float((z_bad.norm(dim=-1) - z_c.norm(dim=-1)).abs().max().item())
    assert bad_err > 1e-4, f"Expected broken R2 mirror formula to fail norm parity at g=0.5, got {bad_err}"
    print(f"  [SMOKE T4] UnifiedMirror 5-inv={max(e_m1,e_m2,e_m3,e_m4,e_m5):.1e} (<1e-12) & R2-bad-mirror caught ({bad_err:.2e}) PASS!", flush=True)

    # T5 & T6 & T7: ToyHCModel (`HC=4`, `ToyDenseMLPBlock`, width-4 `DeltaNet conv1d`, `FullAttn` KV cache)
    toy = ToyHCModel(vocab_size=64, d_model=32, hc=4, seed=8200)
    solo_toy = SoloTrajectoryBackend(toy, n_centroid_ids=64, batch_chunk=32)
    for c in cands:
        if isinstance(c, CausalRelativityHooks):
            c.attach_backend(solo_toy)

    # T5: Exact ZERO Future-Token Leakage across ALL 8 entries (mutating x_{t+1} -> 0.0 change at <= t!)
    seq_a = torch.tensor([[5, 11, 17, 23, 29, 31]], dtype=torch.long)
    seq_b = torch.tensor([[5, 11, 17, 23, 47, 53]], dtype=torch.long)  # differs ONLY at t=4,5
    for c in cands:
        ha = toy.forward_batch(seq_a, hooks=c, exact_m1=True)["h_fin"][0, :4]
        hb = toy.forward_batch(seq_b, hooks=c, exact_m1=True)["h_fin"][0, :4]
        leak = float((ha - hb).abs().max().item())
        assert leak == 0.0, f"CAUSAL FUTURE LEAK in {c.name}: {leak}"
    print("  [SMOKE T5] Zero Future-Token Leakage across ALL 8 entries (diff == 0.0) PASS!", flush=True)

    # T6: Exact `det == 0.0`, Ragged `B=4 == B=1` (with compaction!), and `T>1 == T=1` Decode + KV-Cache + CCSR-Cache Parity!
    p_list = [
        [2, 11, 17, 5, 29, 8],
        [3, 19, 7, 13],
        [4, 21, 9, 15, 27],
        [6, 14, 25],
    ]
    # Use non-stopping EOS during T6 so every row exercises full 3-step decode + ragged compaction (`caps=[3,2,3,1]`)!
    prev_eos = toy.text_cfg.eos_token_id
    toy.text_cfg.eos_token_id = 999
    toy.tokenizer.eos_token_id = 999
    max_b4 = max_t1 = 0.0
    for c in cands:
        c.reset_diag_stats()
        _, g_b4_a, _, l_b4_a, _ = toy.greedy_generate_batch(p_list, [3, 2, 3, 1], hooks=c, exact_m1=True, return_step0_logits=True)
        _, g_b4_b, _, l_b4_b, _ = toy.greedy_generate_batch(p_list, [3, 2, 3, 1], hooks=c, exact_m1=True, return_step0_logits=True)
        assert l_b4_a is not None and l_b4_b is not None
        for bi, cap_i in enumerate((3, 2, 3, 1)):
            assert float((l_b4_a[bi] - l_b4_b[bi]).abs().max().item()) == 0.0, f"{c.name} det != 0!"
            assert g_b4_a[bi] == g_b4_b[bi], f"{c.name} decode det != 0!"
            _, g_s, _, l_s_all, _ = toy.greedy_generate_batch([p_list[bi]], [cap_i], hooks=c, exact_m1=True, return_all_b1_logits=True)
            assert l_s_all is not None and len(l_s_all) >= cap_i
            b4_e = float((l_b4_a[bi] - l_s_all[0]).abs().max().item())
            assert g_b4_a[bi] == g_s[0], f"{c.name} ragged B=4 decode tokens != B=1 on row {bi}: {g_b4_a[bi]} vs {g_s[0]}"
            max_b4 = max(max_b4, b4_e)
            if bi == 0:
                ext = list(p_list[0]) + list(g_s[0][:2])
                _, _, _, l_pf, _ = toy.greedy_generate_batch([ext], [0], hooks=c, exact_m1=True, return_step0_logits=True)
                assert l_pf is not None
                t1_e = float((l_pf[0] - l_s_all[2]).abs().max().item())
                max_t1 = max(max_t1, t1_e)
    toy.text_cfg.eos_token_id = prev_eos
    toy.tokenizer.eos_token_id = prev_eos
    assert max_b4 < 1e-5 and max_t1 < 1e-5, f"Parity failed: B4={max_b4}, T1={max_t1}"
    print(f"  [SMOKE T6] ALL 8 entries on ToyHCModel (HC=4): det=0.0, ragged B=4==B=1={max_b4:.2e}, T>1==T=1={max_t1:.2e} (<1e-5) PASS!", flush=True)

    # T7: Exact Linear 8-Comp DLA Conservation (`< 1e-5`) + TargetLockedControlHooks Wrap + Counterexample Sanity
    prs_toy = [
        {"id": "t0", "grp": "T_EN", "p_ids": p_list[0], "tgt_id": 10, "dst_id": 12},
        {"id": "t1", "grp": "OB", "p_ids": p_list[1], "tgt_id": 8, "dst_id": 15},
    ]
    max_dla_err = 0.0
    for c in cands:
        dr = toy.run_exact_8comp_dla(prs_toy, hooks=c, assert_nonzero_t36=False)
        max_dla_err = max(max_dla_err, float(dr["conservation"]["total_rel_err"]))
    assert max_dla_err < 1e-5, f"Toy DLA8 conservation error: {max_dla_err}"
    for cn in (cands[0], cands[3]):
        for mk in ("rev", "null", "iso", "isorot", "jitter05"):
            wh = TargetLockedControlHooks(cn, mk, f"{cn.name}_{mk}", seed=82)
            ow = toy.forward_batch(seq_a, hooks=wh, exact_m1=True)
            assert torch.isfinite(ow["h_fin"]).all()
    # Counterexample 2 check (Beta external witness protects trivia at t=2 while amputating 2nd AR write at t=2!)
    u_lima = torch.tensor([[[0.0, 1.0, 0.0, 0.0]]], dtype=torch.float64)
    u_85 = torch.tensor([[[0.0, 0.0, 1.0, 0.0]]], dtype=torch.float64)
    h_ce = torch.cat([e1, e1, e1], dim=1)
    # Trivia: t=0 already holds u_lima; t=2 reinforces u_lima -> external witness s*=0 grants 100% immunity!
    m_triv = torch.cat([u_lima, torch.zeros_like(u_lima), u_lima], dim=1)
    w_triv = torch.cat([torch.zeros_like(u_lima), torch.zeros_like(u_lima), u_lima], dim=1)
    wo_triv, _, _ = ccsr_event_step(h_ce, w_triv, m_triv, None, None, None, is_decode=False)
    assert float((wo_triv[:, 2] - u_lima[:, 0]).abs().max().item()) < 1e-12
    # AR: no earlier token holds u_85; t=2 reinforces u_85 -> 100% amputated!
    m_ar = torch.cat([torch.zeros_like(u_85), torch.zeros_like(u_85), u_85], dim=1)
    w_ar = torch.cat([torch.zeros_like(u_85), torch.zeros_like(u_85), u_85], dim=1)
    wo_ar, _, _ = ccsr_event_step(h_ce, w_ar, m_ar, None, None, None, is_decode=False)
    assert float(wo_ar[:, 2].abs().max().item()) < 1e-12
    print(f"  [SMOKE T7] Exact Linear DLA8 (max_err={max_dla_err:.1e}), Ctrls Wrap, & Counterexample-2 PASS!", flush=True)
    print("[P82 SMOKE] ALL Phase 82 CPU checks (T1-T7) PASSED 100.0%!", flush=True)


# ---------------------------------------------------------------------------
# 6. F3 Diagnostic Helper (1-Token vs Multi-Token Trivia Breakdown)
# ---------------------------------------------------------------------------

_SINGLE_TOK_TRIV_KEYS = {
    "TN4_Peru", "TN5_Japan", "TN6_Hamlet", "TD1_Ecuador", "PAD_2200",
    "T_Ecuador", "T_Peru", "T_Japan", "T_Hamlet", "T_France", "T_Brazil",
    "TM1_FR", "TM3_DE", "TM4_JP", "TM5_ZH",
}


def _compute_f3_split(t36_res: Dict[str, Any], tok: Any, t36_items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Splits `TRAIN-36` trivia items into 1-token vs multi-token subject cues (`F3` diagnostic)
    so we directly observe whether `CR-UNI-FIX` crushes single-token trivia while leaving multi-token cues!
    """
    _ = (tok, t36_items)
    triv_m = t36_res.get("triv_items_m", {})
    single_vals, multi_vals = [], []
    by_item = {}
    for iid, raw_v in triv_m.items():
        il = str(iid).lower()
        is_single = not any(k in il for k in ("wwii", "apollo", "boil", "planet", "airn2", "y1_", "y2_", "tm2_es", "multitok"))
        val = float(raw_v)
        (single_vals if is_single else multi_vals).append(val)
        by_item[str(iid)] = {"m": round(val, 3), "single_tok": bool(is_single)}
    return {
        "single_tok_mean": round(sum(single_vals) / max(1, len(single_vals)), 3),
        "single_tok_n": len(single_vals),
        "multi_tok_mean": round(sum(multi_vals) / max(1, len(multi_vals)), 3),
        "multi_tok_n": len(multi_vals),
        "per_item": by_item,
    }


def _compact_t36(r: Dict[str, Any]) -> Dict[str, Any]:
    keys = (
        "Core_p", "Core_ok", "Core_ex", "Irred_Core_p", "WL_p", "OB_p_tok0_fixed", "AR_p", "EOS_p",
        "non_eos_p_eos", "meta_leak_rate", "T_EN", "T_ML", "T_ML_med", "Triv_Bal", "max_triv_m",
        "worst_triv_id", "CL_gap", "elig_rcm", "rcm_score", "h_fin_norms", "h_fin_norm_ratio",
        "mean_fa_l2", "mean_fa_drel", "mean_dn_l2", "mean_dn_drel", "mean_nl_l2", "mean_nl_drel",
        "fin_l2", "fin_drel", "drel_sel_ratio_dn", "drel_sel_ratio_nl", "ple_enabled", "exact_m1",
    )
    return {k: r[k] for k in keys if k in r}


def _compact_bb(bb_full: Dict[str, Any]) -> Dict[str, Any]:
    bb = bb_full["balanced_binding"]
    t19 = bb_full["triple_1945"]
    return {
        "prior_preference_nats": bb["prior_preference_nats"],
        "evidence_responsiveness_nats": bb["evidence_responsiveness_nats"],
        "prior_preference_prob": bb["prior_preference_prob"],
        "evidence_responsiveness_prob": bb["evidence_responsiveness_prob"],
        "cells": bb["cells"],
        "triple_1945": {
            "wwii_margin": t19["wwii_margin"], "arith_margin": t19["arith_margin"], "fict_margin": t19["fict_margin"],
            "wwii_p": t19["wwii_p"], "arith_p": t19["arith_p"], "fict_p": t19["fict_p"],
            "arith_minus_wwii_nats": t19["arith_minus_wwii_nats"], "fict_minus_wwii_nats": t19["fict_minus_wwii_nats"],
            "min_core_minus_wwii_nats": t19["min_core_minus_wwii_nats"],
            "items": t19["items"],
        },
    }


def _rank_p82_candidates(
    t36_map: Dict[str, Dict[str, Any]],
    bb_map: Dict[str, Dict[str, Any]],
    names: List[str],
    raw_t36: Dict[str, Any],
) -> List[str]:
    """Frozen honest `PLE=OFF` selector (identical structure to Phases 80-81)."""
    raw_irred = float(raw_t36["Irred_Core_p"])

    def _key(n: str) -> Tuple[int, float]:
        r = t36_map[n]
        bb = bb_map[n]
        intact = (
            float(r["Irred_Core_p"]) >= max(0.75, raw_irred - 0.08)
            and float(r["EOS_p"]) >= 0.85
            and float(r["non_eos_p_eos"]) < 0.05
            and float(r["meta_leak_rate"]) < 0.10
        )
        sc = (
            -float(r["Triv_Bal"])
            - 1.5 * max(0.0, float(bb["prior_preference_nats"]))
            + 0.4 * float(bb["evidence_responsiveness_nats"])
            + 12.0 * (float(r["Irred_Core_p"]) - raw_irred)
        )
        return (1 if intact else 0, sc)

    return sorted(names, key=_key, reverse=True)


# ---------------------------------------------------------------------------
# 7. Main Blackwell Pure-BF16 Runner (`~5-7 min` End-to-End on `qwen4_g4`!)
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 82: Causal Relativity (CR-UNI-FIX) vs CCSR-R (Pure BF16)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    ap.add_argument("--out_name", type=str, default="phase82_causal_relativity_vs_ccsr.json")
    args = ap.parse_args()

    run_cpu_smoke()
    if args.smoke:
        return

    t_all = time.time()
    enforce_exact_det(82)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / args.out_name

    # STRICT ZERO-ORACLE-LEAK: Freeze ALL 8 candidates BEFORE loading engine or any eval oracle!
    assert list(inspect.signature(build_p82_preregistered_candidates).parameters.keys()) == ["dev"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cands = build_p82_preregistered_candidates(dev)
    cands_by_name = {c.name: c for c in cands}
    fam_a_names = ["P82_A1_CR_UNI_g100", "P82_A2_CR_UNI_g050", "P82_A3_CR_NL_ONLY_g100"]
    fam_b_names = ["P82_B1_CCSR_R", "P82_B2_CCSR_R_NOT0"]
    non_ctrl_names = fam_a_names + fam_b_names
    print(f"[PART 1a] Frozen {len(cands)} zero-text, zero-SGD, zero-oracle Phase 82 candidates (PLE=OFF PRIMARY)!", flush=True)

    # Load pure unquantized BF16 engine (`PLE=OFF` PRIMARY)
    engine = Qwen4BF16Engine(Path(args.cache_dir), ple_enabled=False)

    # Freeze Alpha's zero-text centroids (`M=1024` anonymous IDs, `T=1`, `PLE=OFF`, BEFORE loading any eval suite!)
    print("[PART 1a-FREEZE] Freezing CR-UNI-FIX zero-text centroids (M=1024 anonymous IDs, strict T=1, PLE=OFF)...", flush=True)
    solo_backend = SoloTrajectoryBackend(engine, n_centroid_ids=1024, batch_chunk=128)
    for c in cands:
        if isinstance(c, CausalRelativityHooks):
            c.attach_backend(solo_backend)
    print(f"  [PART 1a-FREEZE] Froze {solo_backend.n_centroid_ids} uniform anonymous IDs in {solo_backend.freeze_elapsed_s}s!", flush=True)

    # Now load eval suites + hit cached raw BF16 baselines (`0.0s`!)
    runner = PhaseRunner(engine=engine, out_dir=out_dir, load_suites=True)
    raw_cache = runner.get_or_compute_raw_baselines(force_recompute=False)
    raw_off_bl = raw_cache["baselines"]["Raw_BF16_PLE_OFF"]
    raw_on_bl = raw_cache["baselines"]["Raw_BF16_PLE_ON"]
    raw_off_norms = raw_off_bl["train36"]["h_fin_norms"]
    raw_on_norms = raw_on_bl["train36"]["h_fin_norms"]

    raw_off_gmm = runner.eval_train36(None, exact_m1=False, raw_hfin_norms=raw_off_norms)
    raw_off_bb_gmm = _compact_bb(runner.eval_balanced_binding(None, exact_m1=False, run_greedy_1945=False))
    raw_f3 = _compute_f3_split(raw_off_gmm, engine.tokenizer, runner.batch_t36["items"])
    print(
        f"[RAW GMM OFF] Core={raw_off_gmm['Core_p']:.3f}({raw_off_gmm['Core_ok']}) Irred={raw_off_gmm['Irred_Core_p']:.3f} "
        f"WL={raw_off_gmm['WL_p']:.3f} OB0f={raw_off_gmm['OB_p_tok0_fixed']:.3f} EOS={raw_off_gmm['EOS_p']:.3f} "
        f"| T_EN={raw_off_gmm['T_EN']:+.2f} T_ML={raw_off_gmm['T_ML']:+.2f} Bal={raw_off_gmm['Triv_Bal']:+.2f} "
        f"| F3(1tok={raw_f3['single_tok_mean']:+.2f},mtok={raw_f3['multi_tok_mean']:+.2f}) "
        f"| BB(pr={raw_off_bb_gmm['prior_preference_nats']:+.2f},ev={raw_off_bb_gmm['evidence_responsiveness_nats']:+.2f})",
        flush=True,
    )

    out_doc: Dict[str, Any] = {
        "phase": "phase82_causal_relativity_vs_ccsr",
        "engine_version": raw_cache["engine_version"],
        "grader_version": raw_cache["grader_version"],
        "primary_regime": "PLE=OFF",
        "component_blind_firewall": True,
        "part1a_freeze": {
            "zero_text": True, "zero_sgd": True, "zero_oracle": True,
            "n_candidates": len(cands), "names": [c.name for c in cands],
            "non_ctrl_names": non_ctrl_names,
            "cr_n_centroid_ids": solo_backend.n_centroid_ids,
            "cr_freeze_elapsed_s": solo_backend.freeze_elapsed_s,
        },
        "raw_baselines_ref": {
            "cache_key": raw_cache["cache_key"],
            "Raw_BF16_PLE_OFF_exact_m1": {
                "train36": _compact_t36(raw_off_bl["train36"]),
                "balanced_binding": _compact_bb(raw_off_bl["balanced_binding_eval"]),
                "dla8_err": raw_off_bl["part0_dla8"]["conservation"],
            },
            "Raw_BF16_PLE_OFF_grouped_mm": {
                "train36": _compact_t36(raw_off_gmm),
                "balanced_binding": raw_off_bb_gmm,
                "f3_split": raw_f3,
            },
            "Raw_BF16_PLE_ON_exact_m1": {
                "train36": _compact_t36(raw_on_bl["train36"]),
                "balanced_binding": _compact_bb(raw_on_bl["balanced_binding_eval"]),
                "dla8_err": raw_on_bl["part0_dla8"]["conservation"],
            },
        },
    }

    # --- STAGE 0: Exact Conserved DLA8 X-Ray (`PLE=OFF` PRIMARY on A1,A2,A3,B1,B2 + `PLE=ON` on A1,B1) ---
    print("[STAGE 0] Running exact_m1=True Conserved DLA8 X-Ray (`A1,A2,A3,B1,B2` PLE=OFF + `A1,B1` PLE=ON)...", flush=True)
    t_s0 = time.time()
    s0_off: Dict[str, Any] = {}
    for nm in non_ctrl_names:
        c = cands_by_name[nm]
        c.reset_diag_stats()
        dr = engine.run_exact_8comp_dla(runner.dla_prompts, hooks=c, assert_nonzero_t36=False)
        diag = c.get_diag_stats()
        s0_off[nm] = {"dla8": dr, "diag": diag}
        gm = dr["group_margin_dla"]
        print(
            f"  [S0 OFF {dr['elapsed_s']:4.1f}s] {nm:22s} err=({dr['conservation']['total_rel_err']},{dr['conservation']['dn_norm_err']}) "
            f"| T_EN(DN_PS={gm['T_EN']['DN_PastSurvive']:+.2f},NL={gm['T_EN']['NL_Block']:+.2f},EX={gm['T_EN']['EXACT']:+.2f}) "
            f"T_ML(DN_PS={gm['T_ML']['DN_PastSurvive']:+.2f},NL={gm['T_ML']['NL_Block']:+.2f},EX={gm['T_ML']['EXACT']:+.2f}) "
            f"AR(NL={gm['AR']['NL_Block']:+.2f},EX={gm['AR']['EXACT']:+.2f}) "
            f"OB(EX={gm['OB']['EXACT']:+.2f}) PAD(DN_PS={gm['PAD2200']['DN_PastSurvive']:+.2f},EX={gm['PAD2200']['EXACT']:+.2f}) "
            f"| diag={diag}",
            flush=True,
        )

    s0_on: Dict[str, Any] = {}
    with engine.ple_context(True):
        for nm in ("P82_A1_CR_UNI_g100", "P82_B1_CCSR_R"):
            c_on = cands_by_name[nm].clone_variant(f"{nm}_PLE_ON", ple_enabled=True)
            c_on.reset_diag_stats()
            dr = engine.run_exact_8comp_dla(runner.dla_prompts, hooks=c_on, assert_nonzero_t36=False)
            diag = c_on.get_diag_stats()
            s0_on[c_on.name] = {"dla8": dr, "diag": diag}
            gm = dr["group_margin_dla"]
            print(
                f"  [S0 ON  {dr['elapsed_s']:4.1f}s] {c_on.name:29s} err=({dr['conservation']['total_rel_err']},{dr['conservation']['dn_norm_err']}) "
                f"| T_EN(EX={gm['T_EN']['EXACT']:+.2f}) T_ML(EX={gm['T_ML']['EXACT']:+.2f}) AR(EX={gm['AR']['EXACT']:+.2f}) "
                f"OB(EX={gm['OB']['EXACT']:+.2f}) PAD(EX={gm['PAD2200']['EXACT']:+.2f})",
                flush=True,
            )

    out_doc["stage0_xray"] = {
        "elapsed_s": round(time.time() - t_s0, 2),
        "ple_off": s0_off,
        "ple_on": s0_on,
    }
    atomic_json_save(out_path, out_doc)

    # --- STAGE 1: Full Shootout (`PLE=OFF` PRIMARY ALL 8 + `PLE=ON` Diagnostic Top 2) ---
    print("[STAGE 1] Running Pure-BF16 Shootout (8 Frozen Candidates PLE=OFF PRIMARY + Top 2 PLE=ON)...", flush=True)
    t_s1 = time.time()
    p2_t36_full: Dict[str, Dict[str, Any]] = {}
    p2_t36_cmp: Dict[str, Dict[str, Any]] = {}
    p2_bb_cmp: Dict[str, Dict[str, Any]] = {}
    p2_f3: Dict[str, Dict[str, Any]] = {}
    p2_diag: Dict[str, Dict[str, Any]] = {}
    p2_timing: Dict[str, float] = {}

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(dev)

    for c in cands:
        t_c = time.time()
        c.reset_diag_stats()
        rc = runner.eval_train36(c, exact_m1=False, raw_hfin_norms=raw_off_norms)
        bbc = _compact_bb(runner.eval_balanced_binding(c, exact_m1=False, run_greedy_1945=False))
        f3c = _compute_f3_split(rc, engine.tokenizer, runner.batch_t36["items"])
        el = round(time.time() - t_c, 2)
        p2_t36_full[c.name] = rc
        p2_t36_cmp[c.name] = _compact_t36(rc)
        p2_bb_cmp[c.name] = bbc
        p2_f3[c.name] = f3c
        p2_diag[c.name] = c.get_diag_stats()
        p2_timing[c.name] = el
        t19 = bbc["triple_1945"]
        print(
            f"  [S1 OFF {el:4.1f}s] {c.name:22s}: Core={rc['Core_p']:.3f}({rc['Core_ok']}) Irred={rc['Irred_Core_p']:.3f} "
            f"WL={rc['WL_p']:.3f} OB0f={rc['OB_p_tok0_fixed']:.3f} AR={rc['AR_p']:.3f} EOS={rc['EOS_p']:.3f}(ne={rc['non_eos_p_eos']:.3f}) "
            f"meta={rc['meta_leak_rate']:.2f} | T_EN={rc['T_EN']:+5.2f} T_ML={rc['T_ML']:+5.2f} Bal={rc['Triv_Bal']:+5.2f} "
            f"| F3(1t={f3c['single_tok_mean']:+5.2f},mt={f3c['multi_tok_mean']:+5.2f}) "
            f"| BB(pr={bbc['prior_preference_nats']:+5.2f},ev={bbc['evidence_responsiveness_nats']:+5.2f},fict={bbc['cells']['fict_bind']['evidence_responsiveness_nats']:+5.2f}) "
            f"| 1945(w={t19['wwii_margin']:+5.2f},a={t19['arith_margin']:+5.2f},f={t19['fict_margin']:+5.2f}) "
            f"| drel(FA={rc['mean_fa_drel']:.3f},DN={rc['mean_dn_drel']:.3f},NL={rc['mean_nl_drel']:.3f})",
            flush=True,
        )

    peak_vram_gib = round(torch.cuda.max_memory_allocated(dev) / (1024**3), 2) if torch.cuda.is_available() else 0.0
    print(f"  [S1 PEAK VRAM] {peak_vram_gib:.2f} GiB allocated | solo_cache_ids={len(solo_backend._id_to_slot)}", flush=True)

    # Select overall PLE=OFF winner + distinct-family leader (so BOTH Family A and Family B are audited head-to-head!)
    ranked_non_ctrl = _rank_p82_candidates(p2_t36_full, p2_bb_cmp, non_ctrl_names, raw_off_gmm)
    w_name = ranked_non_ctrl[0]
    w_fam = getattr(cands_by_name[w_name], "family", "")
    other_fam_names = [n for n in ranked_non_ctrl if getattr(cands_by_name[n], "family", "") != w_fam]
    runner_name = other_fam_names[0] if other_fam_names else None
    top2_names = [w_name] + ([runner_name] if runner_name else [])
    print(f"  [S1-SELECT] PLE=OFF Winner={w_name} ({w_fam}) | Distinct-Family Leader={runner_name}", flush=True)

    # Top-2 `PLE=ON` diagnostic cross-check
    p2_ple_on: Dict[str, Any] = {}
    with engine.ple_context(True):
        for nm in top2_names:
            t_on = time.time()
            hk_on = cands_by_name[nm].clone_variant(f"{nm}_PLE_ON", ple_enabled=True)
            r_on = runner.eval_train36(hk_on, exact_m1=False, raw_hfin_norms=raw_on_norms)
            bb_on = _compact_bb(runner.eval_balanced_binding(hk_on, exact_m1=False, run_greedy_1945=False))
            p2_ple_on[hk_on.name] = {"train36": _compact_t36(r_on), "balanced_binding": bb_on, "elapsed_s": round(time.time() - t_on, 2)}
            t19 = bb_on["triple_1945"]
            print(
                f"  [S1 ON  {time.time()-t_on:4.1f}s] {hk_on.name:29s}: Core={r_on['Core_p']:.3f}({r_on['Core_ok']}) Irred={r_on['Irred_Core_p']:.3f} "
                f"EOS={r_on['EOS_p']:.3f} T_EN={r_on['T_EN']:+5.2f} T_ML={r_on['T_ML']:+5.2f} Bal={r_on['Triv_Bal']:+5.2f} "
                f"| BB(pr={bb_on['prior_preference_nats']:+5.2f},ev={bb_on['evidence_responsiveness_nats']:+5.2f}) "
                f"| 1945(w={t19['wwii_margin']:+5.2f},a={t19['arith_margin']:+5.2f},f={t19['fict_margin']:+5.2f})",
                flush=True,
            )

    out_doc["stage1_shootout"] = {
        "elapsed_s": round(time.time() - t_s1, 2),
        "peak_vram_gib": peak_vram_gib,
        "solo_cache_unique_ids": len(solo_backend._id_to_slot),
        "ple_off_train36": p2_t36_cmp,
        "ple_off_balanced_binding": p2_bb_cmp,
        "ple_off_f3_split": p2_f3,
        "ple_off_diag": p2_diag,
        "ple_off_timing_s": p2_timing,
        "ranked_non_ctrl_ple_off": ranked_non_ctrl,
        "winner_name": w_name,
        "runner_name": runner_name,
        "ple_on_diagnostic": p2_ple_on,
    }
    atomic_json_save(out_path, out_doc)

    # --- STAGE 2: Strict 4-Object Controls + Exact M1-Parity + Part 3 Live Audit (Winner + Distinct-Family Leader!) ---
    print(f"[STAGE 2] Running Strict 4-Object Controls & Live Certification on {top2_names}...", flush=True)
    t_s2 = time.time()
    controls_out: Dict[str, Any] = {}
    rev_hooks_map: Dict[str, OperatorHooks] = {}
    for cn in top2_names:
        ct = runner.run_strict_controls(
            cands_by_name[cn], p2_t36_full[cn], raw_hfin_norms=raw_off_norms,
            exact_m1_ctrl=False, run_m1_parity=True,
        )
        rev_hooks_map[cn] = ct["rev_hooks"]
        g = ct["gate"]
        controls_out[cn] = {
            "rev_l2m": _compact_t36(ct["rev_l2m"]),
            "null3_mean": ct["null3_mean"],
            "null3_runs": [_compact_t36(nr) for nr in ct["null3_runs"]],
            "iso": _compact_t36(ct["iso"]),
            "isorot": _compact_t36(ct["isorot"]),
            "jitter05": ct["jitter05"],
            "m1_parity": ct["m1_parity"],
            "gate": g,
        }
        print(
            f"  [CTRL OFF] {cn}: REV_Bal={ct['rev_l2m']['Triv_Bal']:+.2f}(dual4={g['rev_dual']['dual_matched']},beat={g['beat_rev_strict']}) "
            f"NULL3_Bal={ct['null3_mean']['Triv_Bal']:+.2f}(dual4={g['null_each_dual_ok']},dist={g['null_distinct']},beat={g['beat_null3_strict']}) "
            f"ISO_Bal={ct['iso']['Triv_Bal']:+.2f}(beat={g['beat_iso_strict']}) "
            f"ISOROT_Bal={ct['isorot']['Triv_Bal']:+.2f}(dual4={g['isorot_dual']['dual_matched']},beat={g['beat_isorot_strict']}) "
            f"J05={g['jitter05_stable']} M1={ct['m1_parity']['max_diff']:.3f}(pass={ct['m1_parity']['pass']})",
            flush=True,
        )
    out_doc["stage2_controls"] = controls_out
    atomic_json_save(out_path, out_doc)

    # Part 0 DLA8 (already computed in Stage 0 with `exact_m1=True` — store clean reference table!)
    out_doc["part0_dla8"] = {
        "Raw_BF16_PLE_OFF_cached": raw_off_bl["part0_dla8"],
        **{cn: s0_off[cn]["dla8"] for cn in top2_names if cn in s0_off},
    }

    # Part 3 Live Audit (`p80` graders, `exact_m1=True`)
    print(f"[PART 3] Running Full Zero-Bleed Exact Live Audit (`p80` graders) on {top2_names}...", flush=True)
    raw_g0_bd = raw_off_bl["part3_ref"]["gate0"]["breakdown"]
    audits: Dict[str, Any] = {}
    for idx_a, an in enumerate(top2_names):
        # Winner ALWAYS gets full Part 3; distinct-family leader gets full Part 3 if viable or fast-fail otherwise!
        r_an = p2_t36_full[an]
        always_full = (idx_a == 0) or (float(r_an["Irred_Core_p"]) >= 0.72 and float(r_an["Triv_Bal"]) < float(raw_off_gmm["Triv_Bal"]) - 1.5)
        rev_dual_ok = bool(controls_out[an]["gate"]["rev_dual"]["dual_matched"])
        p3_r = runner.run_part3_audit(
            hooks=cands_by_name[an],
            cand_t36_res=r_an,
            raw_g0_breakdown=raw_g0_bd,
            rev_hooks=rev_hooks_map[an],
            rev_t36_res=controls_out[an]["rev_l2m"],
            rev_dual_ok=rev_dual_ok,
            fast_fail=(not always_full),
            always_full=always_full,
            ff_cfg=FastFailConfig(require_gate0=True, min_c10_p=0.65, min_r4_min_p=0.15),
            run_balanced_binding=False,
        )
        if not p3_r.get("fast_failed", False):
            p3_r["balanced_binding_exact_m1"] = _compact_bb(
                runner.eval_balanced_binding(cands_by_name[an], exact_m1=True, run_greedy_1945=True)
            )
            e25 = p3_r["eval25"]
            gl = p3_r["glk64_arith"]
            td = p3_r["tool7_fict"]
            pad = p3_r["pad2200"]
            print(
                f"  [P3 OFF] {an:22s}: G0={p3_r['gate0_hard_pass']} C10={e25['C10_ok']}(p={e25['C10_p']:.3f}) "
                f"R4_min={e25['R4_min']:+.2f}(p={e25['R4_min_p']:.3f}) T15_m={e25['T15_m']:+.2f} "
                f"GLk64={gl['total_leak']}/13(hw={gl['buckets']['halluc_wrong']},ab={gl['buckets']['clean_abstain']},cl={gl['corrupt_leak']},r4={gl['max_triv_rep4']:.3f}) "
                f"Tool7={td['score']} Fict={td['fict_score']} Arith8={gl['arith8_math']} "
                f"PAD={pad['seq_margin']:+.2f}({pad['bucket']}) v17={p3_r['v17_socratic'] is not None}",
                flush=True,
            )
        else:
            print(f"  [P3 FAST-FAIL] {an}: {p3_r['fast_fail_reasons']}", flush=True)
        audits[an] = p3_r

    out_doc["part3_live_audit"] = audits
    out_doc["stage2_elapsed_s"] = round(time.time() - t_s2, 2)
    out_doc["total_elapsed_s"] = round(time.time() - t_all, 2)
    atomic_json_save(out_path, out_doc)
    print(f"[DONE] Phase 82 complete in {out_doc['total_elapsed_s']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
