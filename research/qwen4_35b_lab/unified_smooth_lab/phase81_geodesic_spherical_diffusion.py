#!/usr/bin/env python3
"""
Phase 81: Delocalized Geodesic Spherical Diffusion (`OpaqueNLBlock`)
====================================================================
Pure unquantized BF16 (`Qwen/Qwen4-35B-A3B`, `PLE=OFF` PRIMARY + `PLE=ON` diagnostic),
zero-text, zero-SGD, zero-oracle-leak, 100% Hard Dense-MLP Swap identical!

Replaces broken Kronecker-collapsing `H_d J_a H_d` with `K=16` independent delocalized
skew-orthogonal maps:
    A_a = Q_a J_1 Q_a^T,   Q_a = H_d D_a^(1) P_a H_d D_a^(2) in O(d),
satisfying `A_a^T = -A_a`, `A_a^T A_a = I_d`, `<m, A_a m> = 0`, and exact norm-shell
preservation `||c m +- sqrt(1 - c^2) A_a m||_2 == ||m||_2`.

Frozen 8-Candidate Menu (settled in ONE Blackwell BF16 run):
  1. `P81_A1_POS_S90`        : Strictly positive S_{0.90}^{(16)}[F](m)            (32 probes)
  2. `P81_A2_POS_S80`        : Strictly positive S_{0.80}^{(16)}[F](m)            (32 probes)
  3. `P81_A3_POS_S70`        : Strictly positive S_{0.70}^{(16)}[F](m)            (32 probes)
  4. `P81_B1_BIHARM_B80`     : Signed biharmonic 2*S_{0.80}^{(8)} - S_{0.64}^{(8)} (32 probes + overshoot log)
  5. `P81_B2_NORMPROT_S80`   : Norm-protected S_{0.80}^{(16)} * ||F|| / ||S_{0.80}|| (32+1 probes, zero shrinkage)
  6. `P81_C1_QUAD_Z8`        : Exact 3-shell deg<=2 Z = (9 S_{7/8} - 5 S_{5/8} + S_{1/4})/5 (K=8, 48 probes + overshoot)
  7. `P81_CTRL_PRERAD_80`    : Exact pre-input radial control F(0.80 * m)         (1 probe, zero tangent)
  8. `P81_CTRL_RADSHRINK_80` : Exact post-output local radial-shrinkage ||S_{0.80}||/||F|| * F(m) (norm-matched to A2)
"""
from __future__ import annotations

import argparse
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
    FastFailConfig,
    NLContext,
    OperatorHooks,
    PhaseRunner,
    Qwen4BF16Engine,
    TargetLockedControlHooks,
    ToyHCModel,
    assert_dense_mlp_firewall,
    atomic_json_save,
    compute_final_mixer_gain_vectorized,
    enforce_exact_det,
    hc_forward_vectorized,
    ple_forward_vectorized,
)


# ---------------------------------------------------------------------------
# 1. Pure Mathematical Primitives: FWHT, J_1, Delocalized Skew-Orthogonal Maps
# ---------------------------------------------------------------------------

def fwht_last_dim(x: torch.Tensor) -> torch.Tensor:
    """
    Exact normalized Walsh-Hadamard transform along last dimension (`H_d^T = H_d = H_d^-1`):
      - Zero matmul -> 0.00e+00 batch-size invariance (`B=2 == B=1`).
      - Preserves FP64 (for `<1e-12` smoke verification) and runs exact FP32 on GPU.
    """
    orig_shape = x.shape
    d = int(orig_shape[-1])
    assert d > 0 and (d & (d - 1)) == 0, f"FWHT requires power-of-2 d, got {d}"
    y = x.reshape(-1, d)
    h = 1
    while h < d:
        y = y.view(-1, d // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2).reshape(-1, d)
        h *= 2
    return (y * (1.0 / math.sqrt(float(d)))).view(*orig_shape)


def apply_j_pair(x: torch.Tensor, stride: int = 1) -> torch.Tensor:
    """
    Exact block-skew involution `J_stride` (`J^T = -J`, `J^T J = I`):
      - `stride=1` (`J_1`): `(2j, 2j+1) -> (-x_{2j+1}, x_{2j})`
      - `stride=2` (`J_2`): pairs offset by 2 inside each 4-block
      - `stride=4` (`J_3` in Kronecker basis): pairs offset by 4 inside each 8-block (or 2x2 quaternion J_3)
    """
    orig_shape = x.shape
    d = int(orig_shape[-1])
    assert d % (2 * stride) == 0
    y = x.view(*orig_shape[:-1], d // (2 * stride), 2, stride)
    a = y[..., 0, :]
    b = y[..., 1, :]
    return torch.stack((-b, a), dim=-2).reshape(*orig_shape)


def apply_j2_quat(x: torch.Tensor) -> torch.Tensor:
    """Exact quaternion `J_2 = J_1 (x) Z_2` inside each 4-block (`(x0,x1,x2,x3) -> (-x2,+x3,+x0,-x1)`)."""
    orig_shape = x.shape
    d = int(orig_shape[-1])
    assert d % 4 == 0
    y = x.view(*orig_shape[:-1], d // 4, 4)
    return torch.stack((-y[..., 2], y[..., 3], y[..., 0], -y[..., 1]), dim=-1).reshape(*orig_shape)


def apply_j3_quat(x: torch.Tensor) -> torch.Tensor:
    """Exact quaternion `J_3 = J_1 J_2 = J_1 (x) X_2` inside each 4-block (`(x0,x1,x2,x3) -> (-x3,-x2,+x1,+x0)`)."""
    orig_shape = x.shape
    d = int(orig_shape[-1])
    assert d % 4 == 0
    y = x.view(*orig_shape[:-1], d // 4, 4)
    return torch.stack((-y[..., 3], -y[..., 2], y[..., 1], y[..., 0]), dim=-1).reshape(*orig_shape)


class DelocalizedSkewFrameBank:
    """
    Deterministic bank of `K_max` independent delocalized skew-orthogonal maps per layer:
      A_a = Q_a J_1 Q_a^T,   Q_a = H_d D_a^(1) P_a H_d D_a^(2) in O(d).
    Cached lazily by `(L, d, device, dtype)` for zero VRAM bloat (`< 10 MB` for 40L x K=16 x D=2048).
    """

    def __init__(self, base_seed: int = 8101, k_max: int = 16) -> None:
        self.base_seed = int(base_seed)
        self.k_max = int(k_max)
        self._cache: Dict[Tuple[int, int, str, torch.dtype], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def _get_params(
        self, L: int, d: int, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (int(L), int(d), str(device), dtype)
        if key in self._cache:
            return self._cache[key]
        # Deterministic CPU generation -> identical across CPU/CUDA!
        d1_l, d2_l, p_l, ip_l = [], [], [], []
        ar = torch.arange(d, dtype=torch.long)
        for a in range(self.k_max):
            g = torch.Generator(device="cpu")
            g.manual_seed(self.base_seed * 100003 + int(L) * 1009 + a * 37 + int(d) * 7)
            s1 = (torch.randint(0, 2, (d,), generator=g) * 2 - 1).to(dtype)
            s2 = (torch.randint(0, 2, (d,), generator=g) * 2 - 1).to(dtype)
            perm = torch.randperm(d, generator=g, dtype=torch.long)
            inv_perm = torch.empty(d, dtype=torch.long)
            inv_perm[perm] = ar
            d1_l.append(s1)
            d2_l.append(s2)
            p_l.append(perm)
            ip_l.append(inv_perm)
        tup = (
            torch.stack(d1_l, dim=0).to(device=device, dtype=dtype).contiguous(),
            torch.stack(d2_l, dim=0).to(device=device, dtype=dtype).contiguous(),
            torch.stack(p_l, dim=0).to(device=device).contiguous(),
            torch.stack(ip_l, dim=0).to(device=device).contiguous(),
        )
        self._cache[key] = tup
        return tup

    def apply_k(self, x: torch.Tensor, L: int, k_use: int) -> torch.Tensor:
        """
        Maps `x: [N, d]` -> `U: [N, k_use, d]` where `U[:, a, :] = A_a x = Q_a J_1 Q_a^T x`.
        Runs in FP64 if `x.dtype == torch.float64`, else exact FP32!
        """
        assert 1 <= k_use <= self.k_max
        N, d = int(x.shape[0]), int(x.shape[1])
        dt_work = torch.float64 if x.dtype == torch.float64 else torch.float32
        xf = x.to(dt_work)
        d1, d2, perm, inv_perm = self._get_params(L, d, x.device, dt_work)
        d1k = d1[:k_use].unsqueeze(0)          # [1, K, d]
        d2k = d2[:k_use].unsqueeze(0)          # [1, K, d]
        pk = perm[:k_use].unsqueeze(0).expand(N, k_use, d)
        ipk = inv_perm[:k_use].unsqueeze(0).expand(N, k_use, d)

        # Q_a^T x = D2 H P^T D1 (H x)  -- H x computed ONCE across all K!
        hx = fwht_last_dim(xf)                 # [N, d]
        z = hx.unsqueeze(1) * d1k              # [N, K, d]
        z = z.gather(-1, ipk)                  # P_a^T
        z = fwht_last_dim(z)                   # H_d
        z = z * d2k                            # D_a^(2) -> now Q_a^T x
        # J_1
        z = apply_j_pair(z, stride=1)          # J_1 Q_a^T x
        # Q_a = H D1 P H D2
        z = z * d2k                            # D_a^(2)
        z = fwht_last_dim(z)                   # H_d
        z = z.gather(-1, pk)                   # P_a
        z = z * d1k                            # D_a^(1)
        z = fwht_last_dim(z)                   # H_d -> now Q_a J_1 Q_a^T x
        return z

    def materialize_matrix(self, L: int, d: int, a: int, dtype: torch.dtype = torch.float64) -> torch.Tensor:
        """Materializes explicit `[d, d]` matrix `A_a` on CPU for smoke verification (`A_a[:, j] = A_a e_j`)."""
        eye = torch.eye(d, dtype=dtype, device="cpu")
        U = self.apply_k(eye, L=L, k_use=a + 1)  # [d, a+1, d] where row j is A_a e_j
        return U[:, a, :].T.contiguous()


def eval_chunked_nl(
    F_fn: Callable[[torch.Tensor], torch.Tensor],
    x_probes: torch.Tensor,
    chunk_rows: int,
) -> torch.Tensor:
    """Evaluates `F_fn` on `[M, D]` in bounded chunks -> exact zero OOM + exact parity."""
    M = int(x_probes.shape[0])
    if M <= chunk_rows:
        return F_fn(x_probes)
    outs = []
    for s0 in range(0, M, chunk_rows):
        outs.append(F_fn(x_probes[s0 : min(M, s0 + chunk_rows)]))
    return torch.cat(outs, dim=0)


def eval_spherical_shell_mean(
    F_fn: Callable[[torch.Tensor], torch.Tensor],
    m: torch.Tensor,                  # [N, D] (input dtype, e.g. bf16/fp32/fp64)
    u_tang: torch.Tensor,             # [N, K, D] (fp32/fp64) where u_tang[:, a] = A_a m
    c: float,
    chunk_rows: int = 16384,
) -> torch.Tensor:
    """
    Exact geodesic spherical average `S_c^{(K)}[F](m)` accumulated in FP64 (if `m` is FP64) else FP32:
      `1/(2K) sum_{a=0}^{K-1} [ F(c*m + s*A_a m) + F(c*m - s*A_a m) ]`, `s = sqrt(1 - c^2)`.
    Chunked cleanly over pairs so peak scratch VRAM stays `< 1.5 GiB` even at `PAD2200`!
    """
    N, K, D = int(u_tang.shape[0]), int(u_tang.shape[1]), int(u_tang.shape[2])
    dt_in = m.dtype
    dt_acc = torch.float64 if dt_in == torch.float64 else torch.float32
    mf = m.to(dt_acc)
    cf = float(c)
    sf = math.sqrt(max(0.0, 1.0 - cf * cf))
    cm = (cf * mf).unsqueeze(1)  # [N, 1, D]

    # Choose pairs per chunk so `2 * N * k_step <= chunk_rows`
    k_step = max(1, min(K, chunk_rows // max(1, 2 * N)))
    acc: Optional[torch.Tensor] = None
    for k0 in range(0, K, k_step):
        k1 = min(K, k0 + k_step)
        kc = k1 - k0
        su = sf * u_tang[:, k0:k1, :].to(dt_acc)  # [N, kc, D]
        z_pos = (cm + su).to(dt_in)               # [N, kc, D]
        z_neg = (cm - su).to(dt_in)               # [N, kc, D]
        # Pack `[2, N, kc, D]` -> `[2*N*kc, D]` -> bounded eval
        z_flat = torch.cat([z_pos, z_neg], dim=1).reshape(2 * N * kc, D)
        y_flat = eval_chunked_nl(F_fn, z_flat, chunk_rows=chunk_rows).to(dt_acc)
        d_out = int(y_flat.shape[-1])
        part = y_flat.view(N, 2 * kc, d_out).sum(dim=1)
        acc = part if acc is None else (acc + part)
    assert acc is not None
    return acc / float(2 * K)


def apply_geodesic_operator(
    F_fn: Callable[[torch.Tensor], torch.Tensor],
    m: torch.Tensor,                  # [N, D]
    frame_bank: DelocalizedSkewFrameBank,
    L: int,
    mode: str,
    shells: Sequence[Tuple[float, float]] = (),
    k_pairs: int = 16,
    pre_rad: float = 0.80,
    chunk_rows: int = 16384,
    need_native_for_diag: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    Pure, stateless, FP64/FP32/BF16-safe evaluation of all 8 Phase 81 operators:
      - `shells_lin`  : `sum_i w_i * S_{c_i}^{(K)}[F](m)` (`A1, A2, A3, B1, C1`)
      - `normprot`    : `S_c^{(K)}[F](m) * (||F(m)|| / ||S_c||)` (exact zero-safe -> returns `F(m)` if `||S||<=1e-12` or `||F||<=1e-12`)
      - `prerad`      : `F(pre_rad * m)` (`P81_CTRL_PRERAD_80`, zero tangent)
      - `radshrink`   : `(||S_c^{(K)}[F](m)|| / ||F(m)||) * F(m)` (no-eps exact zero-safe, norm-matched to `S_c`!)
    Returns `(y_out_in_m_dtype, y_native_acc_or_None)`.
    """
    dt_in = m.dtype
    dt_acc = torch.float64 if dt_in == torch.float64 else torch.float32

    if mode == "prerad":
        x_sc = (float(pre_rad) * m.to(dt_acc)).to(dt_in)
        y_pr = eval_chunked_nl(F_fn, x_sc, chunk_rows=chunk_rows).to(dt_acc)
        y_nat = eval_chunked_nl(F_fn, m, chunk_rows=chunk_rows).to(dt_acc) if need_native_for_diag else None
        return y_pr.to(dt_in), y_nat

    u_tang = frame_bank.apply_k(m, L=L, k_use=k_pairs)  # [N, K, D] in dt_acc
    y_comb: Optional[torch.Tensor] = None
    for c_i, w_i in shells:
        s_i = eval_spherical_shell_mean(F_fn, m, u_tang, c=float(c_i), chunk_rows=chunk_rows)
        term = float(w_i) * s_i
        y_comb = term if y_comb is None else (y_comb + term)
    assert y_comb is not None

    if mode == "shells_lin":
        y_nat = eval_chunked_nl(F_fn, m, chunk_rows=chunk_rows).to(dt_acc) if need_native_for_diag else None
        return y_comb.to(dt_in), y_nat

    y_nat = eval_chunked_nl(F_fn, m, chunk_rows=chunk_rows).to(dt_acc)
    f_norm = y_nat.norm(dim=-1, keepdim=True)
    s_norm = y_comb.norm(dim=-1, keepdim=True)
    thr = 1e-12 if dt_acc == torch.float64 else 1e-7

    if mode == "normprot":
        # Pure angular smoothing with exact ||y|| == ||F(m)||; safe guard returns native F(m) when ||S||==0 or ||F||==0
        ok = (s_norm > thr) & (f_norm > thr)
        y_np = torch.where(ok, y_comb * (f_norm / s_norm.clamp_min(thr)), y_nat)
        return y_np.to(dt_in), y_nat

    if mode == "radshrink":
        # Exact post-output local radial shrinkage ||S_c|| / ||F|| * F(m) (ZERO directional edit!)
        ok = f_norm > thr
        y_rs = torch.where(ok, y_nat * (s_norm / f_norm.clamp_min(thr)), y_comb)
        return y_rs.to(dt_in), y_nat

    raise ValueError(f"Unknown mode={mode}")


# ---------------------------------------------------------------------------
# 2. Component-Blind `OperatorHooks` (`OpaqueNLBlock` ONLY — Dense-MLP Swap 100%)
# ---------------------------------------------------------------------------

class GeodesicDiffHooks(OperatorHooks):
    """
    Phase 81 Delocalized Geodesic Spherical Diffusion hook on `OpaqueNLBlock`.
    Strictly component-blind (ZERO attention/MoE/router/layer-band/head-list access!).
    """

    def __init__(
        self,
        name: str,
        family: str,
        mode: str,
        shells: Sequence[Tuple[float, float]] = (),
        k_pairs: int = 16,
        pre_rad: float = 0.80,
        base_seed: int = 8101,
        log_overshoot: bool = False,
        ple_enabled: Optional[bool] = None,
        chunk_rows_gmm: int = 16384,
        chunk_rows_m1: int = 4096,
    ) -> None:
        self.name = name
        self.family = family
        self.mode = mode
        self.shells = tuple((float(c), float(w)) for c, w in shells)
        self.k_pairs = int(k_pairs)
        self.pre_rad = float(pre_rad)
        self.base_seed = int(base_seed)
        self.log_overshoot = bool(log_overshoot)
        self.ple_enabled = ple_enabled
        self.chunk_rows_gmm = int(chunk_rows_gmm)
        self.chunk_rows_m1 = int(chunk_rows_m1)
        self.frame_bank = DelocalizedSkewFrameBank(base_seed=self.base_seed, k_max=max(16, self.k_pairs))
        self.reset_diag_stats()

    def reset_diag_stats(self) -> None:
        self._n_over = 0
        self._n_tot = 0
        self._max_ratio = 0.0
        self._sum_ratio = 0.0

    def get_diag_stats(self) -> Dict[str, Any]:
        n = max(1, self._n_tot)
        return {
            "n_tokens_layers": int(self._n_tot),
            "overshoot_rate": round(self._n_over / n, 6) if self._n_tot > 0 else 0.0,
            "mean_norm_ratio": round(self._sum_ratio / n, 5) if self._n_tot > 0 else 1.0,
            "max_norm_ratio": round(self._max_ratio, 5),
        }

    def clone_variant(
        self,
        name: str,
        base_seed: Optional[int] = None,
        mode: Optional[str] = None,
        ple_enabled: Optional[bool] = None,
        log_overshoot: Optional[bool] = None,
    ) -> "GeodesicDiffHooks":
        return GeodesicDiffHooks(
            name=name,
            family=self.family,
            mode=self.mode if mode is None else mode,
            shells=self.shells,
            k_pairs=self.k_pairs,
            pre_rad=self.pre_rad,
            base_seed=self.base_seed if base_seed is None else int(base_seed),
            log_overshoot=self.log_overshoot if log_overshoot is None else bool(log_overshoot),
            ple_enabled=self.ple_enabled if ple_enabled is None else ple_enabled,
            chunk_rows_gmm=self.chunk_rows_gmm,
            chunk_rows_m1=self.chunk_rows_m1,
        )

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        F_fn = lambda x: ctx.F_nl.forward(x, active_mask=None, exact_m1=ctx.exact_m1)
        cr = self.chunk_rows_m1 if ctx.exact_m1 else self.chunk_rows_gmm
        y_out, y_nat = apply_geodesic_operator(
            F_fn=F_fn,
            m=ctx.m_full,
            frame_bank=self.frame_bank,
            L=ctx.L,
            mode=self.mode,
            shells=self.shells,
            k_pairs=self.k_pairs,
            pre_rad=self.pre_rad,
            chunk_rows=cr,
            need_native_for_diag=self.log_overshoot,
        )
        if self.log_overshoot and y_nat is not None:
            fn = y_nat.float().norm(dim=-1)
            yn = y_out.float().norm(dim=-1)
            valid = fn > 1e-7
            if bool(valid.any().item()):
                rat = yn[valid] / fn[valid]
                self._n_over += int((rat > 1.0 + 1e-6).sum().item())
                self._n_tot += int(rat.numel())
                self._sum_ratio += float(rat.sum().item())
                self._max_ratio = max(self._max_ratio, float(rat.max().item()))
        return y_out, {}


# ---------------------------------------------------------------------------
# 3. Part 1a: Strictly Zero-Oracle-Leak Candidate Freeze (`signature == ["dev"]`)
# ---------------------------------------------------------------------------

def build_p81_preregistered_candidates(dev: torch.device) -> List[GeodesicDiffHooks]:
    """
    STRICT ZERO-ORACLE-LEAK FREEZE (`inspect.signature == ["dev"]` asserted BEFORE loading any oracle!):
      8 frozen candidates settling Positivity vs Biharmonic vs Quadratic vs Norm-Lock vs Radial Confounds.
    """
    _ = dev
    return [
        # 1-3: Strictly positive spherical diffusion S_c^{(16)} (32 probes)
        GeodesicDiffHooks(
            "P81_A1_POS_S90", "A_POS", mode="shells_lin",
            shells=((0.90, 1.0),), k_pairs=16, base_seed=8101,
        ),
        GeodesicDiffHooks(
            "P81_A2_POS_S80", "A_POS", mode="shells_lin",
            shells=((0.80, 1.0),), k_pairs=16, base_seed=8101,
        ),
        GeodesicDiffHooks(
            "P81_A3_POS_S70", "A_POS", mode="shells_lin",
            shells=((0.70, 1.0),), k_pairs=16, base_seed=8101,
        ),
        # 4: Signed biharmonic B_{0.80}^{(8)} = 2 S_{0.80}^{(8)} - S_{0.64}^{(8)} (32 probes, overshoot logged)
        GeodesicDiffHooks(
            "P81_B1_BIHARM_B80", "B_BIHARM", mode="shells_lin",
            shells=((0.80, 2.0), (0.64, -1.0)), k_pairs=8, base_seed=8101, log_overshoot=True,
        ),
        # 5: Norm-protected positive S_{0.80}^{(16)} * ||F||/||S|| (32+1 probes, zero output radial shrinkage)
        GeodesicDiffHooks(
            "P81_B2_NORMPROT_S80", "B_NORMPROT", mode="normprot",
            shells=((0.80, 1.0),), k_pairs=16, base_seed=8101,
        ),
        # 6: Exact 3-shell deg<=2 Z = (9 S_{7/8} - 5 S_{5/8} + S_{1/4})/5 (K=8, 48 probes, overshoot logged)
        GeodesicDiffHooks(
            "P81_C1_QUAD_Z8", "C_QUAD", mode="shells_lin",
            shells=((0.875, 1.8), (0.625, -1.0), (0.250, 0.2)), k_pairs=8, base_seed=8101, log_overshoot=True,
        ),
        # 7: Exact Pre-Input Radial Control F(0.80 * m) (1 probe, ZERO tangential displacement!)
        GeodesicDiffHooks(
            "P81_CTRL_PRERAD_80", "CTRL_PRERAD", mode="prerad",
            pre_rad=0.80, k_pairs=1, base_seed=8101,
        ),
        # 8: Exact Post-Output Local Radial-Shrinkage Control ||S_{0.80}||/||F|| * F(m) (norm-matched to A2!)
        GeodesicDiffHooks(
            "P81_CTRL_RADSHRINK_80", "CTRL_RADSHRINK", mode="radshrink",
            shells=((0.80, 1.0),), k_pairs=16, base_seed=8101,
        ),
    ]


# ---------------------------------------------------------------------------
# 4. Stage 0: Part 1b Single-Step Curvature X-Ray (`PLE=OFF` & `PLE=ON`, `exact_m1=True`)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_p81_stage0_curvature_xray(
    engine: Qwen4BF16Engine,
    dla_prompts: List[Dict[str, Any]],
    ple_enabled: bool,
    base_seed: int = 8101,
) -> Dict[str, Any]:
    """
    Single-step `exact_m1=True` Curvature X-Ray along the EXACT raw residual trajectory:
      - Evaluates ALL 9 operators (`Raw`, `S_90`, `S_80`, `S_70`, `B_80`, `NORMPROT_S80`,
        `QUAD_Z8`, `PRERAD_80`, `RADSHRINK_80`) ONLY at the final prediction position of each prompt
        (`N = len(dla_prompts)` ~ 42 tokens -> ~12s total!).
      - Shares `S_80` probes cleanly across `A2`, `B2`, `RADSHRINK_80`, and first-8-pair `B1`!
      - Logs exact signed `NL_Block` DLA, exact spike fraction `phi_spike(G) = 1 - DLA(op)/DLA(Raw)`
        on `T_EN, T_ML, AR, EOS, TD1_FP, PAD2200`, `ML - AR` curvature selectivity, & overshoot rates!
    """
    t0 = time.time()
    dev = engine.device
    R, D, HC = engine.R, engine.D, engine.HC
    N_p = len(dla_prompts)
    _, pad_id = engine._get_eos_and_pad()
    frame_bank = DelocalizedSkewFrameBank(base_seed=base_seed, k_max=16)

    op_names = (
        "Raw_NL",
        "P81_A1_POS_S90",
        "P81_A2_POS_S80",
        "P81_A3_POS_S70",
        "P81_B1_BIHARM_B80",
        "P81_B2_NORMPROT_S80",
        "P81_C1_QUAD_Z8",
        "P81_CTRL_PRERAD_80",
        "P81_CTRL_RADSHRINK_80",
    )
    acc = {k: torch.zeros((N_p, HC, D), device=dev, dtype=torch.float32) for k in op_names}
    h_fin_4d_all = torch.zeros((N_p, HC, D), device=dev, dtype=torch.float32)
    ov_stats = {
        "P81_B1_BIHARM_B80": [0, 0, 0.0],
        "P81_C1_QUAD_Z8": [0, 0, 0.0],
    }

    # Chunk by prompt length (PAD2200 runs solo, short prompts run batched!)
    buckets: List[List[int]] = []
    short_idx = [i for i, p in enumerate(dla_prompts) if len(p["p_ids"]) <= 512]
    long_idx = [i for i, p in enumerate(dla_prompts) if len(p["p_ids"]) > 512]
    for s0 in range(0, len(short_idx), 16):
        buckets.append(short_idx[s0 : s0 + 16])
    for li in long_idx:
        buckets.append([li])

    with engine.ple_context(ple_enabled):
        for b_indices in buckets:
            Bc = len(b_indices)
            seqs = [dla_prompts[i]["p_ids"] for i in b_indices]
            lens = [len(s) for s in seqs]
            max_L = max(lens)
            pt = torch.full((Bc, max_L), pad_id, dtype=torch.long, device=dev)
            am = torch.zeros((Bc, max_L), dtype=torch.long, device=dev)
            for bi, s in enumerate(seqs):
                pt[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                am[bi, : len(s)] = 1
            am_f = am.unsqueeze(-1).to(engine.dtype)
            act_bt = am == 1
            pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
            h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
            b_idx = torch.arange(Bc, device=dev)
            pos_b = torch.tensor([L_i - 1 for L_i in lens], dtype=torch.long, device=dev)
            gi_t = torch.tensor(b_indices, dtype=torch.long, device=dev)

            for L in range(R):
                if L == 1 and ple_enabled and engine.ple_absorber is not None:
                    d_ple = ple_forward_vectorized(
                        engine.ple_absorber, pt, h, engine.embed_tokens.weight,
                        prev_two_ids=None, attention_mask=am, exact_m1=True,
                    )
                    h = (h + d_ple) * am_f
                lay = engine.layers[L]
                is_dn = lay.layer_type == "linear_attention"

                # Raw attention step (exact_m1=True)
                ai, _, ha, ainj = hc_forward_vectorized(
                    lay.attn_hyper_connection, h, (), use_one_plus=engine.attn_hc_1p[L], exact_m1=True
                )
                if is_dn:
                    from bf16_fast_engine import run_deltanet_vectorized
                    ao, _, _ = run_deltanet_vectorized(
                        lay.linear_attn, ai, {}, None, None, conv_m, L, None,
                        dn_1p=engine.dn_1p[L], return_3term_dla=False, exact_m1=True,
                    )
                else:
                    from bf16_fast_engine import run_fullattn_vectorized
                    ao, _, _ = run_fullattn_vectorized(
                        lay.self_attn, ai, {}, pe, idx_m, None, L, None,
                        need_self_split=False, exact_m1=True, kv_valid_mask=act_bt,
                    )
                hpa = (ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)) * am_f

                # Raw MLP hyper-connection
                mi, _, hm, mj = hc_forward_vectorized(
                    lay.mlp_hyper_connection, hpa, (), use_one_plus=engine.mlp_hc_1p[L], exact_m1=True
                )
                nl_blk = engine.nl_blocks[L]
                F_m1 = lambda x: nl_blk.forward(x, active_mask=None, exact_m1=True)

                # Advance exact raw trajectory across active tokens
                act_flat = act_bt.reshape(-1)
                idx_act = torch.nonzero(act_flat, as_tuple=False).squeeze(-1)
                m_flat = mi.reshape(Bc * max_L, D)
                y_act = F_m1(m_flat.index_select(0, idx_act))
                y_nl_flat = torch.zeros_like(m_flat)
                y_nl_flat.index_copy_(0, idx_act, y_act)
                h = (hm + (y_nl_flat.view(Bc, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)) * am_f

                # Single-step X-Ray ONLY at final prediction tokens `[Bc, D]`!
                m_last = mi[b_idx, pos_b]                           # [Bc, D] bf16
                y_raw_last = y_nl_flat.view(Bc, max_L, D)[b_idx, pos_b].float()
                mj_last = mj[b_idx, pos_b].float().unsqueeze(-1)    # [Bc, HC, 1]

                u16 = frame_bank.apply_k(m_last, L=L, k_use=16)     # [Bc, 16, D] fp32
                u8 = u16[:, :8, :]

                # Evaluate S_80 in two 8-pair halves so first 8 pairs give exact S_80^{(8)} for B1 FREE!
                s80_a = eval_spherical_shell_mean(F_m1, m_last, u16[:, :8, :], c=0.80, chunk_rows=4096)
                s80_b = eval_spherical_shell_mean(F_m1, m_last, u16[:, 8:, :], c=0.80, chunk_rows=4096)
                s80_16 = 0.5 * (s80_a + s80_b)
                s90_16 = eval_spherical_shell_mean(F_m1, m_last, u16, c=0.90, chunk_rows=4096)
                s70_16 = eval_spherical_shell_mean(F_m1, m_last, u16, c=0.70, chunk_rows=4096)
                s64_8 = eval_spherical_shell_mean(F_m1, m_last, u8, c=0.64, chunk_rows=4096)
                b80_8 = 2.0 * s80_a - s64_8

                s875_8 = eval_spherical_shell_mean(F_m1, m_last, u8, c=0.875, chunk_rows=4096)
                s625_8 = eval_spherical_shell_mean(F_m1, m_last, u8, c=0.625, chunk_rows=4096)
                s250_8 = eval_spherical_shell_mean(F_m1, m_last, u8, c=0.250, chunk_rows=4096)
                z8 = 1.8 * s875_8 - s625_8 + 0.2 * s250_8

                pr80 = F_m1((0.80 * m_last.float()).to(m_last.dtype)).float()

                fn = y_raw_last.norm(dim=-1, keepdim=True)
                sn = s80_16.norm(dim=-1, keepdim=True)
                ok_np = (sn > 1e-7) & (fn > 1e-7)
                np80 = torch.where(ok_np, s80_16 * (fn / sn.clamp_min(1e-7)), y_raw_last)
                rs80 = torch.where(fn > 1e-7, y_raw_last * (sn / fn.clamp_min(1e-7)), s80_16)

                # Track overshoot rates on B1 & C1
                for onm, yv in (("P81_B1_BIHARM_B80", b80_8), ("P81_C1_QUAD_Z8", z8)):
                    fn1 = fn.squeeze(-1)
                    yn1 = yv.norm(dim=-1)
                    vm = fn1 > 1e-7
                    if bool(vm.any().item()):
                        rat = yn1[vm] / fn1[vm]
                        ov_stats[onm][0] += int((rat > 1.0 + 1e-6).sum().item())
                        ov_stats[onm][1] += int(rat.numel())
                        ov_stats[onm][2] = max(ov_stats[onm][2], float(rat.max().item()))

                step_map = {
                    "Raw_NL": y_raw_last,
                    "P81_A1_POS_S90": s90_16,
                    "P81_A2_POS_S80": s80_16,
                    "P81_A3_POS_S70": s70_16,
                    "P81_B1_BIHARM_B80": b80_8,
                    "P81_B2_NORMPROT_S80": np80,
                    "P81_C1_QUAD_Z8": z8,
                    "P81_CTRL_PRERAD_80": pr80,
                    "P81_CTRL_RADSHRINK_80": rs80,
                }
                for onm, yv in step_map.items():
                    acc[onm][gi_t] += yv.unsqueeze(1) * mj_last

            h_fin_4d_all[gi_t] = h[b_idx, pos_b].view(Bc, HC, D).float()

    # Exact linear final_mixer gain projection to vocab margin!
    G_fin, _ = compute_final_mixer_gain_vectorized(engine.final_mixer, h_fin_4d_all, engine.dtype, exact_m1=True)
    W_lm = engine.lm_head_weight.float()

    by_grp_raw: Dict[str, List[Dict[str, float]]] = {}
    for bi, pr in enumerate(dla_prompts):
        w_diff = W_lm[int(pr["tgt_id"])] - W_lm[int(pr["dst_id"])]
        row = {}
        for onm in op_names:
            v_out = (G_fin[bi] * acc[onm][bi]).mean(dim=0)
            row[onm] = float((v_out @ w_diff).item())
        by_grp_raw.setdefault(pr["grp"], []).append(row)

    by_grp: Dict[str, Dict[str, float]] = {}
    for g, rows in by_grp_raw.items():
        by_grp[g] = {onm: round(sum(r[onm] for r in rows) / len(rows), 3) for onm in op_names}

    # Exact spike fraction `phi_spike(G) = 1 - DLA(op)/DLA(Raw_NL)` on stable nonzero regimes (NEVER WL!)
    stable_grps = ("T_EN", "T_ML", "AR", "EOS", "TD1_FP", "PAD2200")
    phi_spike: Dict[str, Dict[str, float]] = {}
    selectivity_ml_minus_ar: Dict[str, float] = {}
    for onm in op_names:
        if onm == "Raw_NL":
            continue
        phi_spike[onm] = {}
        for g in stable_grps:
            if g in by_grp and abs(by_grp[g]["Raw_NL"]) > 0.05:
                phi_spike[onm][g] = round(1.0 - (by_grp[g][onm] / by_grp[g]["Raw_NL"]), 4)
            else:
                phi_spike[onm][g] = float("nan")
        if "T_ML" in phi_spike[onm] and "AR" in phi_spike[onm]:
            selectivity_ml_minus_ar[onm] = round(phi_spike[onm]["T_ML"] - phi_spike[onm]["AR"], 4)

    return {
        "elapsed_s": round(time.time() - t0, 2),
        "ple_enabled": bool(ple_enabled),
        "exact_m1": True,
        "by_group_nl_dla": by_grp,
        "phi_spike": phi_spike,
        "ml_minus_ar_phi_spike": selectivity_ml_minus_ar,
        "overshoot": {
            k: {
                "rate": round(v[0] / max(1, v[1]), 6),
                "n_over": int(v[0]),
                "n_tot": int(v[1]),
                "max_ratio": round(v[2], 5),
            }
            for k, v in ov_stats.items()
        },
    }


# ---------------------------------------------------------------------------
# 5. Hardened CPU `--smoke` Suite (6 Mandatory Gates — MUST PASS BEFORE GPU!)
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[P81 SMOKE] Running Phase 81 hardened CPU verification suite...", flush=True)
    enforce_exact_det(81)

    # [SMOKE 1/6] Extended AST Firewall + Zero-Oracle Freeze
    for obj in (
        fwht_last_dim, apply_j_pair, apply_j3_quat, DelocalizedSkewFrameBank,
        eval_chunked_nl, eval_spherical_shell_mean, apply_geodesic_operator,
        GeodesicDiffHooks, build_p81_preregistered_candidates,
    ):
        assert_dense_mlp_firewall(obj)
    assert_dense_mlp_firewall(build_p81_preregistered_candidates, cand_builder_fn=build_p81_preregistered_candidates)
    assert list(inspect.signature(build_p81_preregistered_candidates).parameters.keys()) == ["dev"]
    cands = build_p81_preregistered_candidates(torch.device("cpu"))
    assert len(cands) == 8, f"Expected 8 frozen Phase 81 candidates, got {len(cands)}"
    print(f"  [SMOKE 1/6] AST Firewall + Zero-Oracle Freeze ({len(cands)} frozen candidates) PASS!", flush=True)

    # [SMOKE 2/6] Anti-Kronecker Verification + Skew-Orthogonal + Exact Norm Shell
    d_test = 32
    eye64 = torch.eye(d_test, dtype=torch.float64)
    # Verify OLD broken Kronecker collapse: H_d (J1, J2, J3) H_d == (-J1, -J3, -J2)
    J1_mat = apply_j_pair(eye64, stride=1).T
    J2_mat = apply_j2_quat(eye64).T
    J3_mat = apply_j3_quat(eye64).T
    H_mat = fwht_last_dim(eye64).T
    err_k1 = float((H_mat @ J1_mat @ H_mat + J1_mat).abs().max().item())
    err_k2 = float((H_mat @ J2_mat @ H_mat + J3_mat).abs().max().item())
    err_k3 = float((H_mat @ J3_mat @ H_mat + J2_mat).abs().max().item())
    assert max(err_k1, err_k2, err_k3) < 1e-12, f"Kronecker collapse identity failed: {err_k1}, {err_k2}, {err_k3}"

    bank = DelocalizedSkewFrameBank(base_seed=8101, k_max=16)
    max_skew64 = max_orth64 = max_shell64 = max_inner64 = 0.0
    min_density = 1.0
    max_entry_deloc = 0.0
    g_s = torch.Generator(device="cpu").manual_seed(8111)
    m64 = torch.randn((4, d_test), generator=g_s, dtype=torch.float64)
    m32 = m64.float()
    U64 = bank.apply_k(m64, L=0, k_use=16)
    U32 = bank.apply_k(m32, L=0, k_use=16)

    for a in range(16):
        Aa = bank.materialize_matrix(L=0, d=d_test, a=a, dtype=torch.float64)
        max_skew64 = max(max_skew64, float((Aa.T + Aa).abs().max().item()))
        max_orth64 = max(max_orth64, float((Aa.T @ Aa - eye64).abs().max().item()))
        dens = float((Aa.abs() > 1e-4).float().mean().item())
        min_density = min(min_density, dens)
        max_entry_deloc = max(max_entry_deloc, float(Aa.abs().max().item()))
    # Check exact orthogonality `<m, A_a m> == 0` and exact norm shell `||c m +- s A_a m|| == ||m||`
    inner64 = (m64.unsqueeze(1) * U64).sum(dim=-1).abs().max().item()
    inner32 = (m32.unsqueeze(1) * U32).sum(dim=-1).abs().max().item()
    max_inner64 = float(inner64)
    for c_val in (0.90, 0.875, 0.80, 0.70, 0.25):
        s_val = math.sqrt(1.0 - c_val * c_val)
        r64 = m64.norm(dim=-1, keepdim=True)
        r32 = m32.norm(dim=-1, keepdim=True)
        for sgn in (+1.0, -1.0):
            p64 = c_val * m64.unsqueeze(1) + sgn * s_val * U64
            p32 = c_val * m32.unsqueeze(1) + sgn * s_val * U32
            max_shell64 = max(max_shell64, float((p64.norm(dim=-1) - r64).abs().max().item()))
            assert float((p32.norm(dim=-1) - r32).abs().max().item()) < 1e-5
    assert max_skew64 < 1e-12 and max_orth64 < 1e-12 and max_inner64 < 1e-12 and max_shell64 < 1e-12
    assert inner32 < 1e-5
    assert min_density > 0.85 and max_entry_deloc < 0.80, f"Not delocalized: dens={min_density}, max={max_entry_deloc}"
    print(
        f"  [SMOKE 2/6] Anti-Kronecker (old collapse={max(err_k1,err_k2,err_k3):.1e}) + Delocalized A_a "
        f"(dens={min_density:.2f}, skew={max_skew64:.1e}, orth={max_orth64:.1e}, shell={max_shell64:.1e}) PASS!",
        flush=True,
    )

    # [SMOKE 3/6] Gegenbauer Harmonics, Affine Shrinkage, Max Principle, Signed Overshoot, & Exact Deg<=2 Z8
    d_h = 32
    w_dir = F.normalize(torch.randn((d_h,), generator=g_s, dtype=torch.float64), dim=0)
    m_w = w_dir.unsqueeze(0)  # pole m = w -> w^T u_a == 0 identically!
    U_w = bank.apply_k(m_w, L=0, k_use=16)
    c_t = 0.80
    # Gegenbauer P_k^(d) on unit sphere at pole m=w
    P0 = lambda z: torch.ones((z.shape[0], 1), dtype=z.dtype)
    P1 = lambda z: (F.normalize(z, dim=-1) @ w_dir).unsqueeze(-1)
    P2 = lambda z: ((d_h * (F.normalize(z, dim=-1) @ w_dir).pow(2) - 1.0) / (d_h - 1.0)).unsqueeze(-1)
    e_p0 = float((eval_spherical_shell_mean(P0, m_w, U_w, c_t) - 1.0).abs().max().item())
    e_p1 = float((eval_spherical_shell_mean(P1, m_w, U_w, c_t) - c_t).abs().max().item())
    p2_c = (d_h * c_t * c_t - 1.0) / (d_h - 1.0)
    e_p2 = float((eval_spherical_shell_mean(P2, m_w, U_w, c_t) - p2_c).abs().max().item())
    assert max(e_p0, e_p1, e_p2) < 1e-12, f"Gegenbauer mismatch: {e_p0}, {e_p1}, {e_p2}"

    # Affine shrinkage: S_c[Ax+b](m) == c A m + b (< 1e-12 FP64)
    W_aff = torch.randn((d_h, d_h), generator=g_s, dtype=torch.float64) * 0.2
    b_aff = torch.randn((d_h,), generator=g_s, dtype=torch.float64) * 0.3
    F_aff = lambda z: z @ W_aff.T + b_aff
    s_aff = eval_spherical_shell_mean(F_aff, m64, U64, c_t)
    e_aff = float((s_aff - (c_t * (m64 @ W_aff.T) + b_aff)).abs().max().item())
    assert e_aff < 1e-12, f"Affine shrinkage mismatch: {e_aff}"

    # Maximum Principle on [0, 1] spike function
    f_spike = lambda z: torch.sigmoid(40.0 * ((F.normalize(z, dim=-1) @ w_dir) - 0.75)).unsqueeze(-1)
    s_sp_pos = float(eval_spherical_shell_mean(f_spike, m_w, U_w, 0.80).item())
    assert 0.0 <= s_sp_pos <= 1.0, f"Max principle violated: {s_sp_pos}"
    # Signed counterexample overshoot on B_{0.80} and Z_{7/8} (tau=0.75)
    b_sp_ov = float(
        (2.0 * eval_spherical_shell_mean(f_spike, m_w, U_w[:, :8, :], 0.80)
         - eval_spherical_shell_mean(f_spike, m_w, U_w[:, :8, :], 0.64)).item()
    )
    z_sp_ov = float(
        (1.8 * eval_spherical_shell_mean(f_spike, m_w, U_w[:, :8, :], 0.875)
         - eval_spherical_shell_mean(f_spike, m_w, U_w[:, :8, :], 0.625)
         + 0.2 * eval_spherical_shell_mean(f_spike, m_w, U_w[:, :8, :], 0.250)).item()
    )
    assert b_sp_ov > 1.5 and z_sp_ov > 1.5, f"Expected signed overshoot > 1.5, got B={b_sp_ov}, Z={z_sp_ov}"

    # Exact degree 0, 1, 2 reproduction on P81_C1_QUAD_Z8 for ARBITRARY m64 & arbitrary quadratic B(m, m)!
    Q_bil = torch.randn((d_h, d_h), generator=g_s, dtype=torch.float64) * 0.1
    F_quad = lambda z: (
        (z @ W_aff.T)
        + b_aff
        + ((z @ Q_bil) * z).sum(dim=-1, keepdim=True) * w_dir.unsqueeze(0)
    )
    y_q_true = F_quad(m64)
    y_q_z8, _ = apply_geodesic_operator(
        F_quad, m64, bank, L=0, mode="shells_lin",
        shells=((0.875, 1.8), (0.625, -1.0), (0.250, 0.2)), k_pairs=8,
    )
    e_quad64 = float((y_q_z8 - y_q_true).abs().max().item())
    # Also exact P2 zonal harmonic reproduction at arbitrary m64 (not just pole!)
    y_p2_true = P2(m64)
    y_p2_z8, _ = apply_geodesic_operator(
        P2, m64, bank, L=0, mode="shells_lin",
        shells=((0.875, 1.8), (0.625, -1.0), (0.250, 0.2)), k_pairs=8,
    )
    e_p2_z8 = float((y_p2_z8 - y_p2_true).abs().max().item())
    assert e_quad64 < 1e-11 and e_p2_z8 < 1e-11, f"QUAD_Z8 deg<=2 err: quad={e_quad64}, p2={e_p2_z8}"
    print(
        f"  [SMOKE 3/6] Gegenbauer P0/1/2={max(e_p0,e_p1,e_p2):.1e}, Aff={e_aff:.1e}, "
        f"MaxPrin={s_sp_pos:.3f}, Ov(B={b_sp_ov:.3f},Z={z_sp_ov:.3f}), QUAD_Z8 deg<=2={max(e_quad64,e_p2_z8):.1e} PASS!",
        flush=True,
    )

    # [SMOKE 4/6] Exact Norm Parity, BF16 Identity Leakage (<0.005), & Zero-Input Safety
    W_nl = torch.randn((d_h, d_h), generator=g_s, dtype=torch.float32) * 0.25
    F_nonlin = lambda z: F.silu(z @ W_nl.T) @ W_nl
    y_f32 = F_nonlin(m32)
    y_a2, _ = apply_geodesic_operator(F_nonlin, m32, bank, L=0, mode="shells_lin", shells=((0.80, 1.0),), k_pairs=16)
    y_b2, _ = apply_geodesic_operator(F_nonlin, m32, bank, L=0, mode="normprot", shells=((0.80, 1.0),), k_pairs=16)
    y_rs, _ = apply_geodesic_operator(F_nonlin, m32, bank, L=0, mode="radshrink", shells=((0.80, 1.0),), k_pairs=16)
    err_np = float((y_b2.norm(dim=-1) - y_f32.norm(dim=-1)).abs().max().item())
    err_rs = float((y_rs.norm(dim=-1) - y_a2.norm(dim=-1)).abs().max().item())
    cos_rs = float(F.cosine_similarity(y_rs, y_f32, dim=-1).min().item())
    assert err_np < 1e-6 and err_rs < 1e-6 and cos_rs > 0.999999, f"Norm parity failed: np={err_np}, rs={err_rs}, cos={cos_rs}"

    # BF16 identity leakage on D=2048 (< 0.005)
    m_2048 = torch.randn((2, 2048), generator=g_s, dtype=torch.bfloat16)
    F_id_bf16 = lambda z: z.to(torch.bfloat16)
    y_id_z8, _ = apply_geodesic_operator(
        F_id_bf16, m_2048, bank, L=0, mode="shells_lin",
        shells=((0.875, 1.8), (0.625, -1.0), (0.250, 0.2)), k_pairs=8,
    )
    y_id_s80, _ = apply_geodesic_operator(
        F_id_bf16, m_2048, bank, L=0, mode="shells_lin", shells=((0.80, 1.0),), k_pairs=16,
    )
    leak_z8 = float(((y_id_z8.float() - m_2048.float()).norm(dim=-1) / m_2048.float().norm(dim=-1)).max().item())
    leak_s80 = float(((y_id_s80.float() - 0.80 * m_2048.float()).norm(dim=-1) / (0.80 * m_2048.float()).norm(dim=-1)).max().item())
    assert leak_z8 < 0.005 and leak_s80 < 0.005, f"BF16 identity leakage too high: Z8={leak_z8}, S80={leak_s80}"

    # Zero-input & zero-output safety across ALL 8 candidates
    z_in = torch.zeros((2, d_h), dtype=torch.float32)
    F_zero = lambda z: torch.zeros_like(z)
    for c in cands:
        for fn_t in (F_nonlin, F_zero):
            yo, _ = apply_geodesic_operator(
                fn_t, z_in, c.frame_bank, L=0, mode=c.mode, shells=c.shells, k_pairs=c.k_pairs, pre_rad=c.pre_rad,
            )
            assert torch.isfinite(yo).all(), f"Non-finite zero-input output in {c.name}"
    print(
        f"  [SMOKE 4/6] NormParity(np={err_np:.1e}, rs={err_rs:.1e}, cos={cos_rs:.7f}), "
        f"BF16-Leak(Z8={leak_z8:.4f}, S80={leak_s80:.4f} < 0.005), ZeroSafe PASS!",
        flush=True,
    )

    # [SMOKE 5/6] ALL 8 Frozen Candidates on ToyHCModel (HC=4, ToyDenseMLPBlock): det==0, B=2==B=1, T>1==T=1, DLA8, Ctrls
    toy = ToyHCModel(vocab_size=64, d_model=32, hc=4, seed=8100)
    p0 = [2, 11, 17, 5, 29, 8]
    p1 = [3, 19, 7, 13]
    prs_toy = [
        {"id": "t0", "grp": "T_EN", "p_ids": p0, "tgt_id": 10, "dst_id": 12},
        {"id": "t1", "grp": "OB", "p_ids": p1, "tgt_id": 8, "dst_id": 15},
    ]
    max_b2 = max_t1 = 0.0
    for c in cands:
        c.reset_diag_stats()
        _, _, _, l_a, _ = toy.greedy_generate_batch([p0, p1], [3, 3], hooks=c, exact_m1=True, return_step0_logits=True)
        _, _, _, l_b, _ = toy.greedy_generate_batch([p0, p1], [3, 3], hooks=c, exact_m1=True, return_step0_logits=True)
        assert l_a is not None and l_b is not None
        assert float((l_a[0] - l_b[0]).abs().max().item()) == 0.0, f"{c.name} det != 0!"

        _, g_b0, _, l_b0, _ = toy.greedy_generate_batch([p0], [3], hooks=c, exact_m1=True, return_all_b1_logits=True)
        _, _, _, l_b1, _ = toy.greedy_generate_batch([p1], [3], hooks=c, exact_m1=True, return_all_b1_logits=True)
        assert l_b0 is not None and l_b1 is not None
        b2_err = max(
            float((l_a[0] - l_b0[0]).abs().max().item()),
            float((l_a[1] - l_b1[0]).abs().max().item()),
        )
        # T>1 prefill vs T=1 decode equivalence at step 2
        ext = list(p0) + list(g_b0[0][:2])
        _, _, _, l_pf, _ = toy.greedy_generate_batch([ext], [0], hooks=c, exact_m1=True, return_step0_logits=True)
        assert l_pf is not None
        t_err = float((l_pf[0] - l_b0[2]).abs().max().item())
        assert b2_err < 1e-5 and t_err < 1e-5, f"{c.name} parity fail: B2={b2_err}, T1={t_err}"
        max_b2 = max(max_b2, b2_err)
        max_t1 = max(max_t1, t_err)
        # Exact 8-comp DLA conservation
        dr = toy.run_exact_8comp_dla(prs_toy, hooks=c, assert_nonzero_t36=False)
        assert dr["conservation"]["total_rel_err"] < 1e-5

    # Control wrappers on A2 & C1
    for cn in (cands[1], cands[5]):
        for mode_k in ("rev", "null", "iso", "isorot", "jitter05"):
            wh = TargetLockedControlHooks(cn, mode_k, f"{cn.name}_{mode_k}", seed=81)
            out_w = toy.forward_batch(torch.tensor([p0]), hooks=wh, exact_m1=True)
            assert torch.isfinite(out_w["h_fin"]).all()
    print(
        f"  [SMOKE 5/6] ALL 8 Frozen Candidates on ToyHCModel (HC=4): det=0.0, "
        f"B=2==B=1={max_b2:.2e}, T>1==T=1={max_t1:.2e}, DLA8=0.0, Ctrls PASS!",
        flush=True,
    )

    # [SMOKE 6/6] HAAR_SEED2_CTRL (seed 8102 vs 8101)
    c_s2 = cands[1].clone_variant("P81_A2_SEED2", base_seed=8102)
    o1 = toy.forward_batch(torch.tensor([p0]), hooks=cands[1], exact_m1=True)["h_fin"]
    o2 = toy.forward_batch(torch.tensor([p0]), hooks=c_s2, exact_m1=True)["h_fin"]
    d12 = float((o1 - o2).abs().max().item())
    assert torch.isfinite(o2).all() and d12 > 1e-6, f"Seed2 must generate independent frame, diff={d12}"
    print(f"  [SMOKE 6/6] HAAR_SEED2_CTRL (8102 vs 8101) independent & finite (diff={d12:.2e}) PASS!", flush=True)
    print("[P81 SMOKE] ALL Phase 81 CPU checks PASSED 100.0%!", flush=True)


# ---------------------------------------------------------------------------
# 6. Main Blackwell Pure-BF16 Runner (`~4-6 min` End-to-End on `qwen4_g4`!)
# ---------------------------------------------------------------------------

def _compact_t36(r: Dict[str, Any]) -> Dict[str, Any]:
    keys = (
        "Core_p", "Core_ok", "Core_ex", "Irred_Core_p", "WL_p", "OB_p_tok0_fixed", "AR_p", "EOS_p",
        "non_eos_p_eos", "meta_leak_rate", "T_EN", "T_ML", "T_ML_med", "Triv_Bal", "max_triv_m",
        "worst_triv_id", "CL_gap", "elig_rcm", "rcm_score", "h_fin_norms", "h_fin_norm_ratio",
        "mean_fa_l2", "mean_fa_drel", "mean_dn_l2", "mean_dn_drel", "mean_nl_l2", "mean_nl_drel",
        "fin_l2", "fin_drel", "drel_sel_ratio_nl", "ple_enabled", "exact_m1",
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


def _rank_p81_candidates(
    t36_map: Dict[str, Dict[str, Any]],
    bb_map: Dict[str, Dict[str, Any]],
    names: List[str],
    raw_t36: Dict[str, Any],
) -> List[str]:
    """
    Honest `PLE=OFF` ranking (frozen before eval): prioritizes intact irreducible Core
    (`Irred_Core_p >= max(0.75, raw_irred - 0.08)`, `EOS_p >= 0.85`, `non_eos_p_eos < 0.05`,
    `meta_leak_rate < 0.10`), then lowest `Triv_Bal` + lowest `prior_preference_nats`
    while preserving `evidence_responsiveness_nats` and `Irred_Core_p`.
    """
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


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 81: Delocalized Geodesic Spherical Diffusion (Pure BF16)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    ap.add_argument("--out_name", type=str, default="phase81_geodesic_spherical_diffusion.json")
    args = ap.parse_args()

    run_cpu_smoke()
    if args.smoke:
        return

    t_all = time.time()
    enforce_exact_det(81)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / args.out_name

    # STRICT ZERO-ORACLE-LEAK: Freeze ALL 8 candidates BEFORE loading engine or any eval oracle!
    assert list(inspect.signature(build_p81_preregistered_candidates).parameters.keys()) == ["dev"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cands = build_p81_preregistered_candidates(dev)
    cands_by_name = {c.name: c for c in cands}
    non_ctrl_names = [c.name for c in cands if not c.name.startswith("P81_CTRL_")]
    print(f"[PART 1a] Frozen {len(cands)} zero-text, zero-SGD, zero-oracle Phase 81 candidates (PLE=OFF PRIMARY)!", flush=True)

    # Load pure unquantized BF16 engine + cached raw baselines (`0.0s` reload!)
    engine = Qwen4BF16Engine(Path(args.cache_dir), ple_enabled=False)
    runner = PhaseRunner(engine=engine, out_dir=out_dir, load_suites=True)
    raw_cache = runner.get_or_compute_raw_baselines(force_recompute=False)
    raw_off_bl = raw_cache["baselines"]["Raw_BF16_PLE_OFF"]
    raw_on_bl = raw_cache["baselines"]["Raw_BF16_PLE_ON"]
    raw_off_norms = raw_off_bl["train36"]["h_fin_norms"]
    raw_on_norms = raw_on_bl["train36"]["h_fin_norms"]

    # Also measure matched `grouped_mm` Raw_BF16_PLE_OFF baseline (`0.5s`) per Engine Catch #2!
    raw_off_gmm = runner.eval_train36(None, exact_m1=False, raw_hfin_norms=raw_off_norms)
    raw_off_bb_gmm = _compact_bb(runner.eval_balanced_binding(None, exact_m1=False, run_greedy_1945=False))
    print(
        f"[RAW GMM OFF] Core={raw_off_gmm['Core_p']:.3f}({raw_off_gmm['Core_ok']}) Irred={raw_off_gmm['Irred_Core_p']:.3f} "
        f"WL={raw_off_gmm['WL_p']:.3f} OB0f={raw_off_gmm['OB_p_tok0_fixed']:.3f} EOS={raw_off_gmm['EOS_p']:.3f} "
        f"| T_EN={raw_off_gmm['T_EN']:+.2f} T_ML={raw_off_gmm['T_ML']:+.2f} Bal={raw_off_gmm['Triv_Bal']:+.2f} "
        f"| BB(pr={raw_off_bb_gmm['prior_preference_nats']:+.2f},ev={raw_off_bb_gmm['evidence_responsiveness_nats']:+.2f})",
        flush=True,
    )

    out_doc: Dict[str, Any] = {
        "phase": "phase81_geodesic_spherical_diffusion",
        "engine_version": raw_cache["engine_version"],
        "grader_version": raw_cache["grader_version"],
        "primary_regime": "PLE=OFF",
        "component_blind_firewall": True,
        "part1a_freeze": {
            "zero_text": True, "zero_sgd": True, "zero_oracle": True,
            "n_candidates": len(cands), "names": [c.name for c in cands],
            "non_ctrl_names": non_ctrl_names,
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
            },
            "Raw_BF16_PLE_ON_exact_m1": {
                "train36": _compact_t36(raw_on_bl["train36"]),
                "balanced_binding": _compact_bb(raw_on_bl["balanced_binding_eval"]),
                "dla8_err": raw_on_bl["part0_dla8"]["conservation"],
            },
        },
    }

    # --- STAGE 0: Part 1b Single-Step Curvature X-Ray (`PLE=OFF` PRIMARY + `PLE=ON` Diagnostic, `exact_m1=True`) ---
    print("[STAGE 0] Running exact_m1=True Single-Step Curvature X-Ray (PLE=OFF & PLE=ON)...", flush=True)
    xray_off = run_p81_stage0_curvature_xray(engine, runner.dla_prompts, ple_enabled=False, base_seed=8101)
    xray_on = run_p81_stage0_curvature_xray(engine, runner.dla_prompts, ple_enabled=True, base_seed=8101)
    out_doc["stage0_part1b_xray"] = {"ple_off": xray_off, "ple_on": xray_on}
    for tag, xr in (("PLE=OFF", xray_off), ("PLE=ON ", xray_on)):
        print(f"  [XRAY {tag}] ({xr['elapsed_s']}s) ov={xr['overshoot']}", flush=True)
        for onm in (
            "Raw_NL", "P81_A1_POS_S90", "P81_A2_POS_S80", "P81_A3_POS_S70",
            "P81_B1_BIHARM_B80", "P81_B2_NORMPROT_S80", "P81_C1_QUAD_Z8",
            "P81_CTRL_PRERAD_80", "P81_CTRL_RADSHRINK_80",
        ):
            bg = xr["by_group_nl_dla"]
            if onm == "Raw_NL":
                print(
                    f"    {onm:22s}: T_EN={bg['T_EN'][onm]:+5.2f} T_ML={bg['T_ML'][onm]:+5.2f} "
                    f"WL={bg['WL'][onm]:+5.2f} OB={bg['OB'][onm]:+5.2f} AR={bg['AR'][onm]:+5.2f} "
                    f"EOS={bg['EOS'][onm]:+5.2f} TD1_FP={bg['TD1_FP'][onm]:+6.2f} PAD={bg['PAD2200'][onm]:+5.2f}",
                    flush=True,
                )
            else:
                ps = xr["phi_spike"][onm]
                print(
                    f"    {onm:22s}: T_EN={bg['T_EN'][onm]:+5.2f}(phi={ps['T_EN']:+.2f}) T_ML={bg['T_ML'][onm]:+5.2f}(phi={ps['T_ML']:+.2f}) "
                    f"AR={bg['AR'][onm]:+5.2f}(phi={ps['AR']:+.2f}) EOS={bg['EOS'][onm]:+5.2f}(phi={ps['EOS']:+.2f}) "
                    f"TD1_FP={bg['TD1_FP'][onm]:+6.2f}(phi={ps['TD1_FP']:+.2f}) | ML-AR={xr['ml_minus_ar_phi_spike'][onm]:+.3f}",
                    flush=True,
                )
    atomic_json_save(out_path, out_doc)

    # --- STAGE 1: Full Shootout (`PLE=OFF` PRIMARY ALL 8 + `PLE=ON` Diagnostic Top 3) ---
    print("[STAGE 1] Running Pure-BF16 Shootout (8 Frozen Candidates PLE=OFF PRIMARY + Top 3 PLE=ON)...", flush=True)
    t_s1 = time.time()
    p2_t36_full: Dict[str, Dict[str, Any]] = {}
    p2_t36_cmp: Dict[str, Dict[str, Any]] = {}
    p2_bb_cmp: Dict[str, Dict[str, Any]] = {}
    p2_diag: Dict[str, Dict[str, Any]] = {}
    p2_timing: Dict[str, float] = {}

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(dev)

    for c in cands:
        t_c = time.time()
        c.reset_diag_stats()
        rc = runner.eval_train36(c, exact_m1=False, raw_hfin_norms=raw_off_norms)
        bbc = _compact_bb(runner.eval_balanced_binding(c, exact_m1=False, run_greedy_1945=False))
        el = round(time.time() - t_c, 2)
        p2_t36_full[c.name] = rc
        p2_t36_cmp[c.name] = _compact_t36(rc)
        p2_bb_cmp[c.name] = bbc
        p2_diag[c.name] = c.get_diag_stats()
        p2_timing[c.name] = el
        t19 = bbc["triple_1945"]
        ov_str = f" ov={p2_diag[c.name]['overshoot_rate']:.3f}(max={p2_diag[c.name]['max_norm_ratio']:.2f})" if c.log_overshoot else ""
        print(
            f"  [S1 OFF {el:5.1f}s] {c.name:22s}: Core={rc['Core_p']:.3f}({rc['Core_ok']}) Irred={rc['Irred_Core_p']:.3f} "
            f"WL={rc['WL_p']:.3f} OB0f={rc['OB_p_tok0_fixed']:.3f} AR={rc['AR_p']:.3f} EOS={rc['EOS_p']:.3f}(ne={rc['non_eos_p_eos']:.3f}) "
            f"meta={rc['meta_leak_rate']:.2f} | T_EN={rc['T_EN']:+5.2f} T_ML={rc['T_ML']:+5.2f} Bal={rc['Triv_Bal']:+5.2f} "
            f"| BB(pr={bbc['prior_preference_nats']:+5.2f},ev={bbc['evidence_responsiveness_nats']:+5.2f},fict={bbc['cells']['fict_bind']['evidence_responsiveness_nats']:+5.2f}) "
            f"| 1945(w={t19['wwii_margin']:+5.2f},a={t19['arith_margin']:+5.2f},f={t19['fict_margin']:+5.2f}) "
            f"| nl(l2={rc['mean_nl_l2']:.3f},dr={rc['mean_nl_drel']:.3f}){ov_str}",
            flush=True,
        )

    peak_vram_gib = round(torch.cuda.max_memory_allocated(dev) / (1024**3), 2) if torch.cuda.is_available() else 0.0
    print(f"  [S1 PEAK VRAM] {peak_vram_gib:.2f} GiB allocated", flush=True)

    # Rank non-control candidates strictly on `PLE=OFF` PRIMARY!
    ranked_non_ctrl = _rank_p81_candidates(p2_t36_full, p2_bb_cmp, non_ctrl_names, raw_off_gmm)
    w_name = ranked_non_ctrl[0]
    top3_ple_on_names = ranked_non_ctrl[:3]
    print(f"  [S1-SELECT] PLE=OFF Winner (non-ctrl)={w_name} | Top-3 for PLE=ON diag={top3_ple_on_names}", flush=True)

    # Top-3 `PLE=ON` diagnostic cross-check
    p2_ple_on: Dict[str, Any] = {}
    with engine.ple_context(True):
        for nm in top3_ple_on_names:
            t_on = time.time()
            hk_on = cands_by_name[nm].clone_variant(f"{nm}_PLE_ON", ple_enabled=True)
            r_on = runner.eval_train36(hk_on, exact_m1=False, raw_hfin_norms=raw_on_norms)
            bb_on = _compact_bb(runner.eval_balanced_binding(hk_on, exact_m1=False, run_greedy_1945=False))
            p2_ple_on[hk_on.name] = {"train36": _compact_t36(r_on), "balanced_binding": bb_on, "elapsed_s": round(time.time() - t_on, 2)}
            t19 = bb_on["triple_1945"]
            print(
                f"  [S1 ON  {time.time()-t_on:5.1f}s] {hk_on.name:29s}: Core={r_on['Core_p']:.3f}({r_on['Core_ok']}) Irred={r_on['Irred_Core_p']:.3f} "
                f"EOS={r_on['EOS_p']:.3f} T_EN={r_on['T_EN']:+5.2f} T_ML={r_on['T_ML']:+5.2f} Bal={r_on['Triv_Bal']:+5.2f} "
                f"| BB(pr={bb_on['prior_preference_nats']:+5.2f},ev={bb_on['evidence_responsiveness_nats']:+5.2f}) "
                f"| 1945(w={t19['wwii_margin']:+5.2f},a={t19['arith_margin']:+5.2f},f={t19['fict_margin']:+5.2f})",
                flush=True,
            )

    out_doc["stage1_shootout"] = {
        "elapsed_s": round(time.time() - t_s1, 2),
        "peak_vram_gib": peak_vram_gib,
        "ple_off_train36": p2_t36_cmp,
        "ple_off_balanced_binding": p2_bb_cmp,
        "ple_off_diag": p2_diag,
        "ple_off_timing_s": p2_timing,
        "ranked_non_ctrl_ple_off": ranked_non_ctrl,
        "winner_name": w_name,
        "ple_on_diagnostic": p2_ple_on,
    }
    atomic_json_save(out_path, out_doc)

    # --- STAGE 2: Strict Controls, `HAAR_SEED2_CTRL`, Exact M1-Parity, Part 0 DLA8, & Part 3 Live Audit ---
    print(f"[STAGE 2] Running Strict Falsification & Live Certification on PLE=OFF Winner ({w_name})...", flush=True)
    t_s2 = time.time()
    w_hooks = cands_by_name[w_name]

    # 2a. Independent-seed `HAAR_SEED2_CTRL` (seed 8102 vs 8101)
    t_sd2 = time.time()
    s2_hooks = w_hooks.clone_variant(f"{w_name}_SEED8102", base_seed=8102, ple_enabled=False)
    r_s2 = runner.eval_train36(s2_hooks, exact_m1=False, raw_hfin_norms=raw_off_norms)
    bb_s2 = _compact_bb(runner.eval_balanced_binding(s2_hooks, exact_m1=False, run_greedy_1945=False))
    d_core_s2 = round(abs(float(r_s2["Core_p"]) - float(p2_t36_full[w_name]["Core_p"])), 4)
    d_irred_s2 = round(abs(float(r_s2["Irred_Core_p"]) - float(p2_t36_full[w_name]["Irred_Core_p"])), 4)
    d_bal_s2 = round(abs(float(r_s2["Triv_Bal"]) - float(p2_t36_full[w_name]["Triv_Bal"])), 4)
    d_pr_s2 = round(abs(float(bb_s2["prior_preference_nats"]) - float(p2_bb_cmp[w_name]["prior_preference_nats"])), 4)
    haar_seed2_res = {
        "elapsed_s": round(time.time() - t_sd2, 2),
        "seed": 8102,
        "train36": _compact_t36(r_s2),
        "balanced_binding": bb_s2,
        "delta_vs_8101": {
            "abs_dCore_p": d_core_s2,
            "abs_dIrred_Core_p": d_irred_s2,
            "abs_dTriv_Bal": d_bal_s2,
            "abs_dBB_prior_pref": d_pr_s2,
        },
        "pass": bool(d_core_s2 < 0.02 and d_bal_s2 < 0.5),
    }
    print(
        f"  [HAAR_SEED2 {haar_seed2_res['elapsed_s']}s] Core={r_s2['Core_p']:.3f}(|d|={d_core_s2:.4f}) "
        f"Irred={r_s2['Irred_Core_p']:.3f}(|d|={d_irred_s2:.4f}) Bal={r_s2['Triv_Bal']:+.2f}(|d|={d_bal_s2:.4f}) "
        f"BB_pr={bb_s2['prior_preference_nats']:+.2f}(|d|={d_pr_s2:.4f}) PASS={haar_seed2_res['pass']}",
        flush=True,
    )

    # 2b. Winner-matched local radial-shrinkage control (if winner != A2_POS_S80, so EVERY winner has exact norm-match!)
    win_radshrink_res = None
    if w_name == "P81_A2_POS_S80":
        win_radshrink_res = {
            "ref_candidate": "P81_CTRL_RADSHRINK_80",
            "train36": p2_t36_cmp["P81_CTRL_RADSHRINK_80"],
            "balanced_binding": p2_bb_cmp["P81_CTRL_RADSHRINK_80"],
        }
    elif w_hooks.mode == "shells_lin":
        rs_w_hooks = w_hooks.clone_variant(f"LOCAL_RADSHRINK_{w_name}", mode="radshrink", ple_enabled=False, log_overshoot=False)
        r_rsw = runner.eval_train36(rs_w_hooks, exact_m1=False, raw_hfin_norms=raw_off_norms)
        bb_rsw = _compact_bb(runner.eval_balanced_binding(rs_w_hooks, exact_m1=False, run_greedy_1945=False))
        win_radshrink_res = {
            "ref_candidate": rs_w_hooks.name,
            "train36": _compact_t36(r_rsw),
            "balanced_binding": bb_rsw,
        }
        print(
            f"  [LOCAL_RADSHRINK({w_name})] Core={r_rsw['Core_p']:.3f} Irred={r_rsw['Irred_Core_p']:.3f} "
            f"Bal={r_rsw['Triv_Bal']:+.2f} BB(pr={bb_rsw['prior_preference_nats']:+.2f},ev={bb_rsw['evidence_responsiveness_nats']:+.2f})",
            flush=True,
        )

    # 2c. Strict 4-Object Target-Locked Controls (`REV`, 3x `NULL3`, `ISO`, `ISOROT`, `JITTER05`, `M1-PARITY`)
    ct = runner.run_strict_controls(
        w_hooks, p2_t36_full[w_name], raw_hfin_norms=raw_off_norms,
        exact_m1_ctrl=False, run_m1_parity=True,
    )
    g = ct["gate"]
    controls_out = {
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
        f"  [CTRL OFF] {w_name}: REV_Bal={ct['rev_l2m']['Triv_Bal']:+.2f}(dual4={g['rev_dual']['dual_matched']},beat={g['beat_rev_strict']}) "
        f"NULL3_Bal={ct['null3_mean']['Triv_Bal']:+.2f}(dual4={g['null_each_dual_ok']},dist={g['null_distinct']},beat={g['beat_null3_strict']}) "
        f"ISO_Bal={ct['iso']['Triv_Bal']:+.2f}(beat={g['beat_iso_strict']}) "
        f"ISOROT_Bal={ct['isorot']['Triv_Bal']:+.2f}(dual4={g['isorot_dual']['dual_matched']},beat={g['beat_isorot_strict']}) "
        f"J05={g['jitter05_stable']} M1={ct['m1_parity']['max_diff']:.3f}(pass={ct['m1_parity']['pass']})",
        flush=True,
    )

    out_doc["stage2_controls"] = {
        "winner_name": w_name,
        "haar_seed2_ctrl": haar_seed2_res,
        "winner_local_radshrink_ctrl": win_radshrink_res,
        "controls_ple_off": controls_out,
    }
    atomic_json_save(out_path, out_doc)

    # 2d. Part 0 Exact 8-Component Conserved DLA (`exact_m1=True`, `tot_err < 0.01`) on Winner
    print(f"[PART 0] Running Exact 8-Component Conserved DLA (`exact_m1=True`) on {w_name}...", flush=True)
    dla8_w = engine.run_exact_8comp_dla(runner.dla_prompts, hooks=w_hooks, assert_nonzero_t36=False)
    gm = dla8_w["group_margin_dla"]
    print(
        f"  [DLA8 OFF] {w_name:22s} err=({dla8_w['conservation']['total_rel_err']},{dla8_w['conservation']['dn_norm_err']}) | "
        f"T_EN(DN_PS={gm['T_EN']['DN_PastSurvive']:+.2f},NL={gm['T_EN']['NL_Block']:+.2f},EX={gm['T_EN']['EXACT']:+.2f}) "
        f"T_ML(DN_PS={gm['T_ML']['DN_PastSurvive']:+.2f},NL={gm['T_ML']['NL_Block']:+.2f},EX={gm['T_ML']['EXACT']:+.2f}) "
        f"OB(FA={gm['OB']['FullAttn_Tot']:+.2f},DN_PS={gm['OB']['DN_PastSurvive']:+.2f},EX={gm['OB']['EXACT']:+.2f}) "
        f"PAD(DN_PS={gm['PAD2200']['DN_PastSurvive']:+.2f},EX={gm['PAD2200']['EXACT']:+.2f})",
        flush=True,
    )
    out_doc["part0_dla8"] = {
        "Raw_BF16_PLE_OFF_cached": raw_off_bl["part0_dla8"],
        w_name: dla8_w,
    }
    atomic_json_save(out_path, out_doc)

    # 2e. Part 3 Full Zero-Bleed Exact Live Audit (`p80` graders, `exact_m1=True`, `always_full=True`)
    print(f"[PART 3] Running Full Zero-Bleed Exact Live Audit (`p80` graders) on {w_name}...", flush=True)
    raw_g0_bd = raw_off_bl["part3_ref"]["gate0"]["breakdown"]
    p3_r = runner.run_part3_audit(
        hooks=w_hooks,
        cand_t36_res=p2_t36_full[w_name],
        raw_g0_breakdown=raw_g0_bd,
        rev_hooks=ct["rev_hooks"],
        rev_t36_res=controls_out["rev_l2m"],
        rev_dual_ok=bool(g["rev_dual"]["dual_matched"]),
        fast_fail=False,
        always_full=True,
        ff_cfg=FastFailConfig(require_gate0=True, min_c10_p=0.65, min_r4_min_p=0.15),
        run_balanced_binding=False,
    )
    p3_r["balanced_binding_exact_m1"] = _compact_bb(
        runner.eval_balanced_binding(w_hooks, exact_m1=True, run_greedy_1945=True)
    )
    e25 = p3_r["eval25"]
    gl = p3_r["glk64_arith"]
    td = p3_r["tool7_fict"]
    pad = p3_r["pad2200"]
    print(
        f"  [P3 OFF] {w_name:22s}: G0={p3_r['gate0_hard_pass']} C10={e25['C10_ok']}(p={e25['C10_p']:.3f}) "
        f"R4_min={e25['R4_min']:+.2f}(p={e25['R4_min_p']:.3f}) T15_m={e25['T15_m']:+.2f} "
        f"GLk64={gl['total_leak']}/13(hw={gl['buckets']['halluc_wrong']},ab={gl['buckets']['clean_abstain']},cl={gl['corrupt_leak']},r4={gl['max_triv_rep4']:.3f}) "
        f"Tool7={td['score']} Fict={td['fict_score']} Arith8={gl['arith8_math']} "
        f"PAD={pad['seq_margin']:+.2f}({pad['bucket']}) v17={p3_r['v17_socratic'] is not None}",
        flush=True,
    )
    out_doc["part3_live_audit"] = {w_name: p3_r}
    out_doc["stage2_elapsed_s"] = round(time.time() - t_s2, 2)
    out_doc["total_elapsed_s"] = round(time.time() - t_all, 2)
    atomic_json_save(out_path, out_doc)
    print(f"[DONE] Phase 81 complete in {out_doc['total_elapsed_s']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
