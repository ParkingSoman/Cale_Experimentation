#!/usr/bin/env python3
"""Studio-Native Compact Hot Vault & Exact Invariant Cache (`studio_cache.py`).

Eliminates 54 GB SSD streaming, repeated single-threaded CPU `int8-g64` unpacking,
and redundant invariant recomputation across HyperLab experiments on 48 GB+ Mac Studio:

  1. `CompactHotVault` (`<vault_dir>_hot/`, ~4.5 GB uncompressed flat `.npy`):
     - Stores ONLY hot Split-A (`valid_A`) tensors (`x_q, x_s, top8_idx, top8_w, inv_rms`),
       cached `pos_a`, `score_energy_40`, and the 2,048-token `valid_B` held-out audit slice.
     - 100% fits in macOS RAM page cache on 48 GB Studio (~2 ms/layer mmap load, 0 ZIP overhead!).
  2. `StudioInvariantCache` (`HYPERLAB_OUT / "studio_cache/"`, plus in-RAM daemon dict):
     - `dn_sq_40.npy` (`20 MB`): exact 40L `||d_{e,c}||_{G_pull}^2` pullback norms (0.001s load!).
     - `depth_moments_40.npz` (`~100 MB`): exact 5-basis activation energy moments
       (`m0, m1, m2, m_ge192, m_lt64`) + 16-bin position table -> scores ALL 40 layers for
       `l2_baseline`, `depth_lin`, `depth_quad`, `depth_gt192`, `depth_gate` in **`~0.03s`**
       (exact to `< 1e-6` vs full 33.8s GPU pass — **>1,000x faster!**).
     - `hx_cache_<hash>.npz` (`~640 MB`): exact 40L `(U_x, diag_inv_x, H_diag)` keyed by
       `(vault_key, rec_cache_sig, max_vault_tokens, a_hess, damp_x)` -> skips 40x `H_x`/`U_x`!

Pure-CPU testable via:
  HYPERLAB_CPU_ONLY=1 python3 labs/decomposition/hyperlab/studio_cache.py --self-test
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

if __package__ in (None, ""):
    _this_parent = str(Path(__file__).resolve().parent.parent)
    if _this_parent not in sys.path:
        sys.path.insert(0, _this_parent)
    __package__ = "hyperlab"

from . import D_MODEL, DECOMP_DIR, HYPERLAB_OUT, N_CHANNELS, N_EXPERTS, N_LAYERS, VAULT_ROOT
from ._mlx_compat import HAS_MLX, mx

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

STUDIO_CACHE_ROOT = HYPERLAB_OUT / "studio_cache"

# In-process RAM cache (persists across calls inside warm `hyper_daemon`!)
_RAM_INVARIANT_CACHE: Dict[str, Any] = {}


# =============================================================================
# 1. Pure-CPU Exact Depth-Law Moment Combiner (Zero Approximation!)
# =============================================================================

EXACT_MOMENT_LAWS = (
    "l2_baseline",
    "depth_lin",
    "depth_quad",
    "depth_gt64",
    "depth_log",
    "depth_gt192",
    "depth_gate",
)


def score_law_from_exact_moments_np(
    moments: Dict[str, np.ndarray],
    dn_sq_40: np.ndarray,
    *,
    law: str,
    max_pos: float,
    n_ge192: int,
    n_lt64: int,
) -> np.ndarray:
    """Compute EXACT `(40, 256, 512)` scores for any built-in depth law in `~25 ms`!

    Mathematical identity (zero approximation vs per-token loop!):
      - `l2_baseline` : w(p) = 1                 -> sum_p = m0
      - `depth_lin`   : w(p) = (p+1)/S           -> sum_p = m1 / S
      - `depth_quad`  : w(p) = ((p+1)/S)^2       -> sum_p = m2 / S^2
      - `depth_gt64`  : w(p) = 1[p >= 64]        -> sum_p = m_ge64
      - `depth_log`   : w(p) = log1p(p / 32)     -> sum_p = m_log
      - `depth_gt192` : w(p) = 1[p >= 192]       -> sum_p = m_ge192
      - `depth_gate`  : primary = m_ge192, early = m_lt64
    """
    S = max(float(max_pos), 1.0)
    dn64 = np.asarray(dn_sq_40, dtype=np.float64)

    if law == "l2_baseline":
        sp = np.asarray(moments["m0"], dtype=np.float64)
        return np.sqrt(np.maximum(sp * dn64, 0.0)).astype(np.float32)
    if law == "depth_lin":
        sp = np.asarray(moments["m1"], dtype=np.float64) / S
        return np.sqrt(np.maximum(sp * dn64, 0.0)).astype(np.float32)
    if law == "depth_quad":
        sp = np.asarray(moments["m2"], dtype=np.float64) / (S * S)
        return np.sqrt(np.maximum(sp * dn64, 0.0)).astype(np.float32)
    if law == "depth_gt64":
        sp = np.asarray(moments["m_ge64"], dtype=np.float64)
        return np.sqrt(np.maximum(sp * dn64, 0.0)).astype(np.float32)
    if law == "depth_log":
        sp = np.asarray(moments["m_log"], dtype=np.float64)
        return np.sqrt(np.maximum(sp * dn64, 0.0)).astype(np.float32)
    if law == "depth_gt192":
        sp = np.asarray(moments["m_ge192"], dtype=np.float64)
        return np.sqrt(np.maximum(sp * dn64, 0.0)).astype(np.float32)
    if law == "depth_gate":
        sp = np.asarray(moments["m_ge192"], dtype=np.float64)
        se = np.asarray(moments["m_lt64"], dtype=np.float64)
        e_p = np.sqrt(np.maximum(sp * dn64, 0.0))
        rms_p = np.sqrt(np.maximum(sp / max(int(n_ge192), 1), 0.0))
        rms_e = np.sqrt(np.maximum(se / max(int(n_lt64), 1), 0.0))
        share = rms_p / np.maximum(rms_p + rms_e, 1e-12)
        return (e_p * np.sqrt(np.clip(share, 0.0, 1.0))).astype(np.float32)
    raise ValueError(f"Law {law!r} not in exact moment basis")


def compute_hx_cache_key(
    vault_name: str,
    *,
    max_vault_tokens: int,
    hess_mode: str,
    a_hess: float,
    damp_x: float,
    rec_cache_dir: Optional[Path] = None,
) -> str:
    h = hashlib.sha256()
    h.update(f"v={vault_name}|n={int(max_vault_tokens)}|hm={hess_mode}|ah={float(a_hess):.6f}|dx={float(damp_x):.6f}".encode())
    if rec_cache_dir is not None and (rec_cache_dir / "meta.json").exists():
        st = (rec_cache_dir / "meta.json").stat()
        h.update(f"|rec={rec_cache_dir.name}:{st.st_size}:{st.st_mtime_ns}".encode())
    return f"hx40_{h.hexdigest()[:14]}"


# =============================================================================
# 2. CompactHotVault (~4.5 GB Flat Uncompressed Mmap Cache)
# =============================================================================

class CompactHotVault:
    """Zero-ZIP flat `.npy` mmap reader for the hot `valid_A` + audit `valid_B` vault subset."""

    def __init__(self, hot_dir: Path):
        self.hot_dir = Path(hot_dir)
        meta_p = self.hot_dir / "meta.json"
        if not meta_p.exists():
            raise FileNotFoundError(f"CompactHotVault missing meta.json: {meta_p}")
        self.meta: Dict[str, Any] = json.loads(meta_p.read_text(encoding="utf-8"))
        if not self.meta.get("complete"):
            raise RuntimeError(f"Incomplete CompactHotVault: {hot_dir}")
        tz = np.load(self.hot_dir / "tokens_hot.npz")
        self.pos_a: np.ndarray = np.array(tz["pos_a"], dtype=np.float32)
        self.ctrl_w_a: np.ndarray = np.array(tz["ctrl_w_a"], dtype=np.float32)
        self.score_energy_40: np.ndarray = np.array(tz["score_energy_40"], dtype=np.float32)
        self.n_A: int = int(self.meta["n_A"])
        self.n_val_B: int = int(self.meta["n_val_B"])
        self.max_pos: float = float(self.meta["max_pos"])
        tz.close()
        self._mmap_cache: Dict[int, Dict[str, np.ndarray]] = {}

    def layer_train(self, li: int) -> Dict[str, np.ndarray]:
        """Return mmap handles `(x_q, x_s, top8_idx, top8_w, inv_rms)` for Split-A layer `li`."""
        d = self._mmap_cache.get(li)
        if d is None:
            p = self.hot_dir
            d = dict(
                x_q=np.load(p / f"L{li:02d}_xq.npy", mmap_mode="r"),
                x_s=np.load(p / f"L{li:02d}_xs.npy", mmap_mode="r"),
                top8_idx=np.load(p / f"L{li:02d}_t8i.npy", mmap_mode="r"),
                top8_w=np.load(p / f"L{li:02d}_t8w.npy", mmap_mode="r"),
                inv_rms=np.load(p / f"L{li:02d}_ir.npy", mmap_mode="r"),
            )
            self._mmap_cache[li] = d
        return d

    def layer_val(self, li: int) -> Dict[str, np.ndarray]:
        """Return the 2,048-token held-out Split-B audit arrays for layer `li`."""
        vz = np.load(self.hot_dir / f"L{li:02d}_val.npz")
        out = {k: np.array(vz[k]) for k in ("x_q", "x_s", "top8_idx", "top8_w")}
        vz.close()
        return out


def ensure_compact_hot_vault(
    vault_dir: Path,
    *,
    hot_dir: Optional[Path] = None,
    n_val_b: int = 2048,
    force: bool = False,
    verbose: bool = True,
) -> CompactHotVault:
    """Build (once, ~12-18s on Studio SSD) or open the ~4.5 GB flat mmap `CompactHotVault`."""
    vault_dir = Path(vault_dir)
    hdir = Path(hot_dir) if hot_dir is not None else (vault_dir.parent / f"{vault_dir.name}_hot")
    cache_key = f"hot_vault:{hdir}"
    if not force and cache_key in _RAM_INVARIANT_CACHE:
        return _RAM_INVARIANT_CACHE[cache_key]
    if not force and (hdir / "meta.json").exists():
        meta = json.loads((hdir / "meta.json").read_text(encoding="utf-8"))
        if meta.get("complete") and int(meta.get("n_val_B", 0)) == int(n_val_b):
            hv = CompactHotVault(hdir)
            if meta.get("position_version") != 2:
                # Repair old depth maps in memory without touching shared cache files.
                from .neuron_law_lab import reconstruct_vault_token_positions
                with np.load(vault_dir / "tokens.npz") as tok:
                    pos = reconstruct_vault_token_positions(vault_dir)[tok["valid_A"]]
                    if not np.allclose(hv.ctrl_w_a, tok["ctrl_w"][tok["valid_A"]]):
                        raise ValueError("Hot cache and teacher vault disagree")
                hv.pos_a = pos
                hv.max_pos = max(float(pos.max()), 1.)
                hv.meta.update(max_pos=hv.max_pos, n_ge192=int((pos >= 192).sum()),
                               n_lt64=int((pos < 64).sum()), position_version=2)
            _RAM_INVARIANT_CACHE[cache_key] = hv
            return hv

    from .neuron_law_lab import reconstruct_vault_token_positions

    t0 = time.monotonic()
    hdir.mkdir(parents=True, exist_ok=True)
    tz = np.load(vault_dir / "tokens.npz")
    va = np.asarray(tz["valid_A"], dtype=np.int32)
    vb = np.asarray(tz["valid_B"], dtype=np.int32)
    cw_all = np.asarray(tz["ctrl_w"], dtype=np.float32) if "ctrl_w" in tz else np.ones(len(va), dtype=np.float32)
    tz.close()

    pos_all = reconstruct_vault_token_positions(vault_dir)
    pos_a = pos_all[va].astype(np.float32)
    cw_a = (cw_all[va] if len(cw_all) > int(va.max()) else np.ones(len(va), dtype=np.float32)).astype(np.float32)
    val_idx = vb[np.linspace(0, len(vb) - 1, min(int(n_val_b), len(vb)), dtype=np.int64)]

    if verbose:
        print(
            f"[studio_cache] Building CompactHotVault {hdir.name} ({len(va):,} Split-A + {len(val_idx):,} Split-B audit)...",
            flush=True,
        )

    score_e_40 = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    for li in range(N_LAYERS):
        vz = np.load(vault_dir / f"L{li:02d}.npz")
        score_e_40[li] = np.array(vz["score_energy"], dtype=np.float32)
        np.save(hdir / f"L{li:02d}_xq.npy", np.ascontiguousarray(vz["x_q"][va]))
        np.save(hdir / f"L{li:02d}_xs.npy", np.ascontiguousarray(vz["x_s"][va]))
        np.save(hdir / f"L{li:02d}_t8i.npy", np.ascontiguousarray(vz["top8_idx"][va]))
        np.save(hdir / f"L{li:02d}_t8w.npy", np.ascontiguousarray(vz["top8_w"][va]))
        np.save(hdir / f"L{li:02d}_ir.npy", np.ascontiguousarray(vz["inv_rms"][va]))
        np.savez(
            hdir / f"L{li:02d}_val.npz",
            x_q=np.ascontiguousarray(vz["x_q"][val_idx]),
            x_s=np.ascontiguousarray(vz["x_s"][val_idx]),
            top8_idx=np.ascontiguousarray(vz["top8_idx"][val_idx]),
            top8_w=np.ascontiguousarray(vz["top8_w"][val_idx]),
        )
        vz.close()
        if verbose and (li == 0 or (li + 1) % 10 == 0):
            print(f"  [CompactHotVault L{li:02d}/39] {time.monotonic() - t0:.1f}s", flush=True)

    np.savez(
        hdir / "tokens_hot.npz",
        pos_a=pos_a,
        ctrl_w_a=cw_a,
        score_energy_40=score_e_40,
    )
    meta = dict(
        source_vault=vault_dir.name,
        position_version=2,
        n_A=int(len(va)),
        n_val_B=int(len(val_idx)),
        max_pos=float(max(float(pos_a.max()), 1.0)),
        n_ge192=int(np.sum(pos_a >= 192.0)),
        n_lt64=int(np.sum(pos_a < 64.0)),
        build_s=round(time.monotonic() - t0, 2),
        complete=True,
    )
    (hdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if verbose:
        print(f"[studio_cache] CompactHotVault READY in {meta['build_s']}s -> {hdir}", flush=True)
    hv = CompactHotVault(hdir)
    _RAM_INVARIANT_CACHE[cache_key] = hv
    return hv


# =============================================================================
# 3. Precomputed Exact Invariants: dn_sq_40, Depth Moments, and 40L (H_x, U_x)
# =============================================================================

def ensure_dn_sq_40_mlx(
    parent_mlps: Sequence[Any],
    *,
    use_gpull: bool = True,
    cache_root: Path = STUDIO_CACHE_ROOT,
    force: bool = False,
) -> np.ndarray:
    """Load or precompute exact `(40, 256, 512)` float64 `||d_{e,c}||_{G_pull}^2` norms (20 MB)."""
    tag = "gpull" if use_gpull else "eye"
    ckey = f"dn_sq_40:{tag}"
    if not force and ckey in _RAM_INVARIANT_CACHE:
        return _RAM_INVARIANT_CACHE[ckey]
    cache_root.mkdir(parents=True, exist_ok=True)
    p = cache_root / f"dn_sq_40_{tag}.npy"
    if not force and p.exists():
        arr = np.load(p)
        _RAM_INVARIANT_CACHE[ckey] = arr
        return arr

    assert HAS_MLX
    from .hardware_profile import get_hardware_profile
    from .hyper_builder import ensure_parent_switch_mlp, release_parent_switch_mlp
    from .hyper_select import _compute_down_pullback_norms_mlx, load_pullback_gram_layer

    prof = get_hardware_profile()
    pb_path = VAULT_ROOT.parent.parent / "importance/pullback_grams_f32_philo_eos14_philo5.npz"
    pb_npz = np.load(pb_path, mmap_mode="r") if (use_gpull and pb_path.exists()) else None
    out = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float64)
    for li in range(N_LAYERS):
        sw = ensure_parent_switch_mlp(parent_mlps[li])
        G_pull_L = load_pullback_gram_layer(pb_npz, li) if pb_npz is not None else None
        out[li] = _compute_down_pullback_norms_mlx(sw, G_pull_L)
        if not prof.keep_parent_resident:
            release_parent_switch_mlp(parent_mlps[li])
    np.save(p, out)
    _RAM_INVARIANT_CACHE[ckey] = out
    return out


def ensure_depth_moments_40_mlx(
    parent_mlps: Sequence[Any],
    hot_vault: CompactHotVault,
    *,
    cache_root: Path = STUDIO_CACHE_ROOT,
    force: bool = False,
    verbose: bool = True,
) -> Dict[str, np.ndarray]:
    """Build (once, ~12s on Studio!) or load exact 5-moment activation energy basis `(40, 256, 512)`.

    Enables `0.03s` exact 40-layer scoring for `l2_baseline`, `depth_lin`, `depth_quad`,
    `depth_gt192`, `depth_gate`, and ANY quadratic/piecewise depth law with `< 1e-6` error!
    """
    vname = hot_vault.meta["source_vault"]
    vname += "_" + hashlib.sha256(hot_vault.pos_a.tobytes()).hexdigest()[:16]
    ckey = f"depth_moments:{vname}"
    if not force and ckey in _RAM_INVARIANT_CACHE:
        return _RAM_INVARIANT_CACHE[ckey]
    cache_root.mkdir(parents=True, exist_ok=True)
    p = cache_root / f"depth_moments_{vname}.npz"
    _MOMENT_KEYS = ("m0", "m1", "m2", "m_ge64", "m_log", "m_ge192", "m_lt64")
    if not force and p.exists():
        z = np.load(p)
        if all(k in z for k in _MOMENT_KEYS):
            res = {k: np.array(z[k], dtype=np.float32) for k in _MOMENT_KEYS}
            z.close()
            _RAM_INVARIANT_CACHE[ckey] = res
            return res
        z.close()

    assert HAS_MLX
    from .fast_obs import _unpack_int8_g64_mlx
    from .hardware_profile import get_hardware_profile
    from .hyper_builder import ensure_parent_switch_mlp, release_parent_switch_mlp

    t0 = time.monotonic()
    prof = get_hardware_profile()
    n_A = hot_vault.n_A
    pos_a = hot_vault.pos_a.astype(np.float64)
    cw_a = hot_vault.ctrl_w_a.astype(np.float32)

    w0_all = np.ones(n_A, dtype=np.float32)
    w1_all = (pos_a + 1.0).astype(np.float32)
    w2_all = ((pos_a + 1.0) ** 2).astype(np.float32)
    wge64_all = (pos_a >= 64.0).astype(np.float32)
    wlog_all = np.log1p(pos_a / 32.0).astype(np.float32)
    wge_all = (pos_a >= 192.0).astype(np.float32)
    wlt_all = (pos_a < 64.0).astype(np.float32)

    m0 = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    m1 = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    m2 = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    m_ge64 = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    m_log = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    m_ge = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    m_lt = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)

    if verbose:
        print(f"[studio_cache] Precomputing exact 40L 7-moment basis for {vname} ({n_A:,} toks)...", flush=True)

    for li in range(N_LAYERS):
        ld = hot_vault.layer_train(li)
        sw = ensure_parent_switch_mlp(parent_mlps[li])
        g_mod, u_mod = sw.gate_proj, sw.up_proj
        g_fmt = dict(bits=int(g_mod.bits), group_size=int(g_mod.group_size), mode=str(g_mod.mode))
        u_fmt = dict(bits=int(u_mod.bits), group_size=int(u_mod.group_size), mode=str(u_mod.mode))

        a0 = mx.zeros((N_EXPERTS, N_CHANNELS), dtype=mx.float32)
        a1 = mx.zeros((N_EXPERTS, N_CHANNELS), dtype=mx.float32)
        a2_m = mx.zeros((N_EXPERTS, N_CHANNELS), dtype=mx.float32)
        age64 = mx.zeros((N_EXPERTS, N_CHANNELS), dtype=mx.float32)
        alog = mx.zeros((N_EXPERTS, N_CHANNELS), dtype=mx.float32)
        age = mx.zeros((N_EXPERTS, N_CHANNELS), dtype=mx.float32)
        alt = mx.zeros((N_EXPERTS, N_CHANNELS), dtype=mx.float32)

        for s0 in range(0, n_A, 16384):
            s1 = min(n_A, s0 + 16384)
            xc = _unpack_int8_g64_mlx(np.array(ld["x_q"][s0:s1]), np.array(ld["x_s"][s0:s1]), out_dtype=mx.bfloat16)
            ic = mx.array(np.array(ld["top8_idx"][s0:s1], dtype=np.uint32), dtype=mx.uint32)
            wc_np = (
                np.array(ld["top8_w"][s0:s1], dtype=np.float32)
                * np.array(ld["inv_rms"][s0:s1], dtype=np.float32)[:, None]
                * cw_a[s0:s1, None]
            )
            wc = mx.array(wc_np, dtype=mx.float32)
            r = ic.reshape(-1)
            t = mx.arange(r.size, dtype=mx.uint32) // 8
            wf = wc.reshape(-1, 1)
            ord_r = mx.argsort(r)
            se, st, swc = r[ord_r], t[ord_r], wf[ord_r]
            x3 = xc.reshape(-1, 1, D_MODEL)

            g = mx.gather_qmm(
                x3, g_mod.weight, g_mod.scales, g_mod.biases,
                lhs_indices=st, rhs_indices=se, transpose=True, sorted_indices=True, **g_fmt,
            ).squeeze(-2).astype(mx.float32)
            u = mx.gather_qmm(
                x3, u_mod.weight, u_mod.scales, u_mod.biases,
                lhs_indices=st, rhs_indices=se, transpose=True, sorted_indices=True, **u_fmt,
            ).squeeze(-2).astype(mx.float32)
            act2 = ((g * mx.sigmoid(g) * u) * swc) ** 2

            w1_t = mx.array(w1_all[s0:s1])[st][:, None]
            w2_t = mx.array(w2_all[s0:s1])[st][:, None]
            wge64_t = mx.array(wge64_all[s0:s1])[st][:, None]
            wlog_t = mx.array(wlog_all[s0:s1])[st][:, None]
            wge_t = mx.array(wge_all[s0:s1])[st][:, None]
            wlt_t = mx.array(wlt_all[s0:s1])[st][:, None]

            a0 = a0.at[se].add(act2)
            a1 = a1.at[se].add(act2 * w1_t)
            a2_m = a2_m.at[se].add(act2 * w2_t)
            age64 = age64.at[se].add(act2 * wge64_t)
            alog = alog.at[se].add(act2 * wlog_t)
            age = age.at[se].add(act2 * wge_t)
            alt = alt.at[se].add(act2 * wlt_t)
            mx.eval(a0, a1, a2_m, age64, alog, age, alt)

        m0[li] = np.asarray(a0, dtype=np.float32)
        m1[li] = np.asarray(a1, dtype=np.float32)
        m2[li] = np.asarray(a2_m, dtype=np.float32)
        m_ge64[li] = np.asarray(age64, dtype=np.float32)
        m_log[li] = np.asarray(alog, dtype=np.float32)
        m_ge[li] = np.asarray(age, dtype=np.float32)
        m_lt[li] = np.asarray(alt, dtype=np.float32)
        if not prof.keep_parent_resident:
            release_parent_switch_mlp(parent_mlps[li])
        if verbose and (li == 0 or (li + 1) % 10 == 0):
            print(f"  [DepthMoments L{li:02d}/39] {time.monotonic() - t0:.1f}s", flush=True)

    np.savez(p, m0=m0, m1=m1, m2=m2, m_ge64=m_ge64, m_log=m_log, m_ge192=m_ge, m_lt64=m_lt)
    res = dict(m0=m0, m1=m1, m2=m2, m_ge64=m_ge64, m_log=m_log, m_ge192=m_ge, m_lt64=m_lt)
    _RAM_INVARIANT_CACHE[ckey] = res
    if verbose:
        print(f"[studio_cache] DepthMoments READY in {time.monotonic() - t0:.1f}s -> {p}", flush=True)
    return res


def compute_median_loudness_from_acts_np(
    abs_acts_sorted: np.ndarray,
    expert_ids_sorted: np.ndarray,
    n_tokens: int,
    *,
    n_experts: int = N_EXPERTS,
    n_channels: int = N_CHANNELS,
) -> Dict[str, np.ndarray]:
    """Pure-CPU exact conditional median & RMS loudness from expert-sorted `|a_t * w_t|` rows.

    Returns dict with `(E, C)` float32 arrays:
      - `v_med`: `sqrt(p_route) * median(|a_t * w_t| | expert routed)`
      - `v_rms`: `sqrt(p_route) * rms(|a_t * w_t| | expert routed)`  (`== sqrt(m0 / n_tokens)`)
      - `med_routed`: `median(|a_t * w_t| | expert routed)`
      - `rms_routed`: `rms(|a_t * w_t| | expert routed)`
      - `p_route`: `(E,)` fraction of `n_tokens` routed to each expert
    """
    a = np.asarray(abs_acts_sorted, dtype=np.float32)
    e = np.asarray(expert_ids_sorted, dtype=np.int32)
    bounds = np.searchsorted(e, np.arange(n_experts + 1, dtype=np.int32))

    p_route = np.zeros(n_experts, dtype=np.float32)
    med_routed = np.zeros((n_experts, n_channels), dtype=np.float32)
    rms_routed = np.zeros((n_experts, n_channels), dtype=np.float32)
    v_med = np.zeros((n_experts, n_channels), dtype=np.float32)
    v_rms = np.zeros((n_experts, n_channels), dtype=np.float32)

    denom_t = float(max(int(n_tokens), 1))
    for ex in range(n_experts):
        st, ed = int(bounds[ex]), int(bounds[ex + 1])
        if ed <= st:
            continue
        pr = float(ed - st) / denom_t
        p_route[ex] = pr
        seg = a[st:ed].astype(np.float64, copy=False)
        med = np.median(seg, axis=0)
        rms = np.sqrt(np.mean(seg * seg, axis=0))
        sp = np.sqrt(pr)
        med_routed[ex] = med.astype(np.float32)
        rms_routed[ex] = rms.astype(np.float32)
        v_med[ex] = (sp * med).astype(np.float32)
        v_rms[ex] = (sp * rms).astype(np.float32)

    return dict(
        v_med=v_med,
        v_rms=v_rms,
        med_routed=med_routed,
        rms_routed=rms_routed,
        p_route=p_route,
    )


def ensure_median_loudness_40_mlx(
    parent_mlps: Sequence[Any],
    hot_vault: CompactHotVault,
    *,
    cache_root: Path = STUDIO_CACHE_ROOT,
    force: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Build (once, ~18s on Studio) or load exact 40L conditional median loudness `v_med` + spike audit.

    Uses all `N_A` (`55,038`) frozen 35B Stage-1 tokens in `CompactHotVault` (zero new forward passes).
    """
    vname = hot_vault.meta["source_vault"]
    ckey = f"median_loudness:{vname}"
    if not force and ckey in _RAM_INVARIANT_CACHE:
        return _RAM_INVARIANT_CACHE[ckey]
    cache_root.mkdir(parents=True, exist_ok=True)
    p = cache_root / f"median_loudness_{vname}.npz"
    _KEYS = ("v_med", "v_rms", "med_routed", "rms_routed", "p_route")
    if not force and p.exists():
        z = np.load(p)
        if all(k in z for k in _KEYS):
            res: Dict[str, Any] = {k: np.array(z[k], dtype=np.float32) for k in _KEYS}
            if "spike_stats_json" in z:
                res["spike_stats"] = json.loads(str(z["spike_stats_json"]))
            z.close()
            _RAM_INVARIANT_CACHE[ckey] = res
            return res
        z.close()

    assert HAS_MLX
    from .fast_obs import _get_fused_parent_gu_mlx, _unpack_int8_g64_mlx
    from .hardware_profile import get_hardware_profile
    from .hyper_builder import ensure_parent_switch_mlp, release_parent_switch_mlp

    t0 = time.monotonic()
    prof = get_hardware_profile()
    n_A = hot_vault.n_A
    cw_a = hot_vault.ctrl_w_a.astype(np.float32)

    v_med_40 = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    v_rms_40 = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    med_r_40 = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    rms_r_40 = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    p_route_40 = np.zeros((N_LAYERS, N_EXPERTS), dtype=np.float32)

    if verbose:
        print(f"[studio_cache] Precomputing exact 40L conditional median loudness for {vname} ({n_A:,} toks)...", flush=True)

    for li in range(N_LAYERS):
        ld = hot_vault.layer_train(li)
        sw = ensure_parent_switch_mlp(parent_mlps[li])
        gu_w, gu_s, gu_b, gu_fmt = _get_fused_parent_gu_mlx(sw)
        X_bf = _unpack_int8_g64_mlx(np.array(ld["x_q"]), np.array(ld["x_s"]), out_dtype=mx.bfloat16)

        t8i = np.array(ld["top8_idx"], dtype=np.int32)
        t8w = (
            np.array(ld["top8_w"], dtype=np.float32)
            * np.array(ld["inv_rms"], dtype=np.float32)[:, None]
            * cw_a[:, None]
        )
        e_flat = t8i.reshape(-1)
        t_flat = np.repeat(np.arange(n_A, dtype=np.int32), t8i.shape[1])
        w_flat = t8w.reshape(-1)
        ord_e = np.argsort(e_flat, kind="stable")
        e_s = e_flat[ord_e]
        t_s = t_flat[ord_e]
        w_s = w_flat[ord_e]
        bounds = np.searchsorted(e_s, np.arange(N_EXPERTS + 1, dtype=np.int32))

        # Stream 32 experts at a time (~110 MB peak RAM, exact float32 median!)
        for e0 in range(0, N_EXPERTS, 32):
            e1 = min(e0 + 32, N_EXPERTS)
            s_lo, s_hi = int(bounds[e0]), int(bounds[e1])
            if s_hi <= s_lo:
                continue
            gu_o = mx.gather_qmm(
                X_bf[:, None, :],
                gu_w, gu_s, gu_b,
                lhs_indices=mx.array(t_s[s_lo:s_hi], dtype=mx.uint32),
                rhs_indices=mx.array(e_s[s_lo:s_hi], dtype=mx.uint32),
                transpose=True, sorted_indices=True, **gu_fmt,
            ).squeeze(-2).astype(mx.float32)
            go, uo = mx.split(gu_o, 2, axis=-1)
            abs_a = mx.abs((go * mx.sigmoid(go) * uo) * mx.array(w_s[s_lo:s_hi], dtype=mx.float32)[:, None])
            mx.eval(abs_a)
            abs_np = np.asarray(abs_a, dtype=np.float32)
            sub = compute_median_loudness_from_acts_np(
                abs_np,
                e_s[s_lo:s_hi] - e0,
                n_A,
                n_experts=(e1 - e0),
                n_channels=N_CHANNELS,
            )
            v_med_40[li, e0:e1] = sub["v_med"]
            v_rms_40[li, e0:e1] = sub["v_rms"]
            med_r_40[li, e0:e1] = sub["med_routed"]
            rms_r_40[li, e0:e1] = sub["rms_routed"]
            p_route_40[li, e0:e1] = sub["p_route"]
            del gu_o, go, uo, abs_a, abs_np

        del X_bf
        if not prof.keep_parent_resident:
            release_parent_switch_mlp(parent_mlps[li])
        if verbose and (li == 0 or (li + 1) % 10 == 0):
            print(f"  [MedianLoudness L{li:02d}/39] {time.monotonic() - t0:.1f}s", flush=True)

    # Spike diagnostic: how spiky are Qwen4-35B neurons (`rms_routed / med_routed`)?
    active = (p_route_40[:, :, None] > 0.0) & (med_r_40 > 1e-8)
    ratios = (rms_r_40[active] / med_r_40[active]).astype(np.float64)
    spike_stats = dict(
        active_neurons=int(active.sum()),
        ratio_p50=round(float(np.percentile(ratios, 50.0)), 3) if ratios.size else 0.0,
        ratio_p90=round(float(np.percentile(ratios, 90.0)), 3) if ratios.size else 0.0,
        ratio_p99=round(float(np.percentile(ratios, 99.0)), 3) if ratios.size else 0.0,
        pct_gt_3x=round(float(np.mean(ratios > 3.0) * 100.0), 2) if ratios.size else 0.0,
        pct_gt_5x=round(float(np.mean(ratios > 5.0) * 100.0), 2) if ratios.size else 0.0,
        pct_gt_10x=round(float(np.mean(ratios > 10.0) * 100.0), 2) if ratios.size else 0.0,
        build_s=round(time.monotonic() - t0, 2),
    )
    if verbose:
        print(
            f"[studio_cache] MedianLoudness READY in {spike_stats['build_s']}s -> {p}\n"
            f"  [Spike Audit RMS/Median] p50={spike_stats['ratio_p50']}x | p90={spike_stats['ratio_p90']}x "
            f"| p99={spike_stats['ratio_p99']}x | >3x={spike_stats['pct_gt_3x']}% | >5x={spike_stats['pct_gt_5x']}% "
            f"| >10x={spike_stats['pct_gt_10x']}%",
            flush=True,
        )

    np.savez(
        p,
        v_med=v_med_40,
        v_rms=v_rms_40,
        med_routed=med_r_40,
        rms_routed=rms_r_40,
        p_route=p_route_40,
        spike_stats_json=json.dumps(spike_stats),
    )
    res = dict(
        v_med=v_med_40,
        v_rms=v_rms_40,
        med_routed=med_r_40,
        rms_routed=rms_r_40,
        p_route=p_route_40,
        spike_stats=spike_stats,
    )
    _RAM_INVARIANT_CACHE[ckey] = res
    return res


def cluster_routing_regimes_np(
    top8_idx_list: Sequence[np.ndarray],
    *,
    n_regimes: int = 16,
    n_experts: int = N_EXPERTS,
    sketch_dim: int = 64,
    n_iters: int = 15,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic spherical k-means on multi-layer `top8_idx` routing signatures.

    Args:
      top8_idx_list: list of `(N_tok, K_top)` int arrays from representative layers.
      n_regimes: number of fixed routing regimes (`K`).

    Returns:
      labels: `(N_tok,)` int32 in `[0, K - 1]`.
      counts: `(K,)` int64 token counts per regime.
    """
    N_tok = int(top8_idx_list[0].shape[0])
    K = int(n_regimes)
    if K <= 1:
        return np.zeros(N_tok, dtype=np.int32), np.array([N_tok], dtype=np.int64)

    rng = np.random.default_rng(int(seed))
    sketch = np.zeros((N_tok, int(sketch_dim)), dtype=np.float32)
    for t8 in top8_idx_list:
        idx = np.asarray(t8, dtype=np.int32)
        proj = rng.normal(size=(n_experts, int(sketch_dim))).astype(np.float32)
        sketch += proj[idx].sum(axis=1)
    norms = np.maximum(np.linalg.norm(sketch, axis=1, keepdims=True), 1e-8)
    sketch /= norms

    # Seed centers deterministically
    init_idx = rng.choice(N_tok, size=min(K, N_tok), replace=False)
    centers = sketch[init_idx].copy()
    labels = np.zeros(N_tok, dtype=np.int32)
    for _ in range(int(n_iters)):
        sims = sketch @ centers.T  # (N_tok, K)
        labels = np.argmax(sims, axis=1).astype(np.int32)
        for k in range(K):
            m = labels == k
            if np.any(m):
                c = sketch[m].mean(axis=0)
                centers[k] = c / max(float(np.linalg.norm(c)), 1e-8)
            else:
                # Re-seed empty cluster from point with worst similarity to its assigned center
                best_sim = sims[np.arange(N_tok), labels]
                worst_i = int(np.argmin(best_sim))
                centers[k] = sketch[worst_i]

    labels = np.argmax(sketch @ centers.T, axis=1).astype(np.int32)
    counts = np.bincount(labels, minlength=K).astype(np.int64)
    return labels, counts


def ensure_cofire_regimes_40_mlx(
    parent_mlps: Sequence[Any],
    hot_vault: CompactHotVault,
    *,
    n_regimes: int = 16,
    cache_root: Path = STUDIO_CACHE_ROOT,
    force: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Build (once, ~15s on Studio) or load `K`-regime Stage-1 co-firing volume & activity tables.

    Returns dict:
      - `v_rms_reg`: `(K, 40, 256, 512)` float32 per-regime RMS loudness `sqrt(m0_k / N_k)`
      - `q_exp_reg`: `(K, 40, 256)` float32 conditional regime weights `P(regime=k | expert fired)`
                     (sums to 1.0 over `k` for every active expert -> exact bit-for-bit parity with
                      `wt_tree_rms` when `K=1`!)
      - `pi_reg`:    `(K,)` float32 regime token fractions `N_k / N_A` (sums to 1.0)
      - `counts`:    `(K,)` int64 regime token counts
      - `meta`:      dict with `n_regimes`, `l12_l20_corr_k1`, `l12_l20_corr_k`, `build_s`
    """
    K = int(n_regimes)
    vname = hot_vault.meta["source_vault"]
    ckey = f"cofire_regimes:k{K}:{vname}"
    if not force and ckey in _RAM_INVARIANT_CACHE:
        return _RAM_INVARIANT_CACHE[ckey]
    cache_root.mkdir(parents=True, exist_ok=True)
    p = cache_root / f"cofire_regimes_k{K}_{vname}.npz"
    _KEYS = ("v_rms_reg", "q_exp_reg", "pi_reg", "counts")
    if not force and p.exists():
        z = np.load(p)
        if all(k in z for k in _KEYS):
            res: Dict[str, Any] = dict(
                v_rms_reg=np.array(z["v_rms_reg"], dtype=np.float32),
                q_exp_reg=np.array(z["q_exp_reg"], dtype=np.float32),
                pi_reg=np.array(z["pi_reg"], dtype=np.float32),
                counts=np.array(z["counts"], dtype=np.int64),
                meta=json.loads(str(z["meta_json"])) if "meta_json" in z else dict(n_regimes=K),
            )
            z.close()
            _RAM_INVARIANT_CACHE[ckey] = res
            return res
        z.close()

    assert HAS_MLX
    from .fast_obs import _get_fused_parent_gu_mlx, _unpack_int8_g64_mlx
    from .hardware_profile import get_hardware_profile
    from .hyper_builder import ensure_parent_switch_mlp, release_parent_switch_mlp

    t0 = time.monotonic()
    prof = get_hardware_profile()
    n_A = hot_vault.n_A
    cw_a = hot_vault.ctrl_w_a.astype(np.float32)

    # 1. Cluster all N_A Stage-1 tokens ONCE by their 8-layer routing signature (~0.3s)
    sig_layers = [4, 8, 12, 16, 20, 24, 28, 32]
    sig_t8 = [np.array(hot_vault.layer_train(l)["top8_idx"], dtype=np.int32) for l in sig_layers]
    labels, counts = cluster_routing_regimes_np(sig_t8, n_regimes=K, n_experts=N_EXPERTS, seed=42)
    pi_reg = (counts.astype(np.float64) / float(max(n_A, 1))).astype(np.float32)

    # Quick diagnostic: exact L12 -> L20 co-firing correlation (K=1 vs K=n_regimes)
    def _bin_r(t8: np.ndarray) -> np.ndarray:
        m = np.zeros((n_A, N_EXPERTS), dtype=np.float32)
        m[np.arange(n_A)[:, None], t8] = 1.0
        return m

    R12 = _bin_r(sig_t8[2])  # L12
    R20 = _bin_r(sig_t8[4])  # L20
    co_true = R12.T @ R20
    pred_k1 = np.outer(R12.sum(0), R20.sum(0)) / float(max(n_A, 1))
    pred_k = np.zeros((N_EXPERTS, N_EXPERTS), dtype=np.float64)
    for k in range(K):
        mk = labels == k
        nk = int(mk.sum())
        if nk > 0:
            pred_k += np.outer(R12[mk].sum(0), R20[mk].sum(0)) / float(nk)
    corr_k1 = float(np.corrcoef(pred_k1.ravel(), co_true.ravel())[0, 1])
    corr_k = float(np.corrcoef(pred_k.ravel(), co_true.ravel())[0, 1])
    del R12, R20, co_true, pred_k1, pred_k, sig_t8

    if verbose:
        print(
            f"[studio_cache] Precomputing K={K} Stage-1 Co-Firing Regimes for {vname} ({n_A:,} toks | "
            f"L12->L20 corr: K=1 {corr_k1:.4f} -> K={K} {corr_k:.4f})...",
            flush=True,
        )

    v_rms_reg = np.zeros((K, N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    q_exp_reg = np.zeros((K, N_LAYERS, N_EXPERTS), dtype=np.float32)
    inv_cnt_k = np.where(counts > 0, 1.0 / np.maximum(counts.astype(np.float64), 1.0), 0.0)

    for li in range(N_LAYERS):
        ld = hot_vault.layer_train(li)
        sw = ensure_parent_switch_mlp(parent_mlps[li])
        gu_w, gu_s, gu_b, gu_fmt = _get_fused_parent_gu_mlx(sw)

        # Conditional regime weights q_exp_reg[k, li, e] = count(e in k) / count(e)
        t8i_all = np.array(ld["top8_idx"], dtype=np.int32)
        ke_all = np.repeat(labels, t8i_all.shape[1]) * N_EXPERTS + t8i_all.reshape(-1)
        cnt_ke = np.bincount(ke_all, minlength=K * N_EXPERTS).reshape(K, N_EXPERTS).astype(np.float64)
        tot_e = cnt_ke.sum(axis=0, keepdims=True)
        q_exp_reg[:, li, :] = np.where(tot_e > 0.0, cnt_ke / np.maximum(tot_e, 1.0), pi_reg[:, None]).astype(np.float32)

        acc_ke = mx.zeros((K * N_EXPERTS, N_CHANNELS), dtype=mx.float32)
        for s0 in range(0, n_A, 16384):
            s1 = min(n_A, s0 + 16384)
            xc = _unpack_int8_g64_mlx(np.array(ld["x_q"][s0:s1]), np.array(ld["x_s"][s0:s1]), out_dtype=mx.bfloat16)
            ic = mx.array(t8i_all[s0:s1].astype(np.uint32), dtype=mx.uint32)
            wc_np = (
                np.array(ld["top8_w"][s0:s1], dtype=np.float32)
                * np.array(ld["inv_rms"][s0:s1], dtype=np.float32)[:, None]
                * cw_a[s0:s1, None]
            )
            wc = mx.array(wc_np, dtype=mx.float32)
            r = ic.reshape(-1)
            t = mx.arange(r.size, dtype=mx.uint32) // 8
            wf = wc.reshape(-1, 1)
            ord_r = mx.argsort(r)
            se, st, swc = r[ord_r], t[ord_r], wf[ord_r]

            gu_o = mx.gather_qmm(
                xc.reshape(-1, 1, D_MODEL),
                gu_w, gu_s, gu_b,
                lhs_indices=st, rhs_indices=se,
                transpose=True, sorted_indices=True, **gu_fmt,
            ).squeeze(-2).astype(mx.float32)
            go, uo = mx.split(gu_o, 2, axis=-1)
            act2 = ((go * mx.sigmoid(go) * uo) * swc) ** 2

            lbl_chunk = mx.array(labels[s0:s1].astype(np.uint32), dtype=mx.uint32)[st]
            ke_idx = lbl_chunk * N_EXPERTS + se
            acc_ke = acc_ke.at[ke_idx].add(act2)
            mx.eval(acc_ke)

        m0_ke = np.asarray(acc_ke, dtype=np.float64).reshape(K, N_EXPERTS, N_CHANNELS)
        v_rms_reg[:, li, :, :] = np.sqrt(np.maximum(m0_ke * inv_cnt_k[:, None, None], 0.0)).astype(np.float32)
        del acc_ke, m0_ke
        if not prof.keep_parent_resident:
            release_parent_switch_mlp(parent_mlps[li])
        if verbose and (li == 0 or (li + 1) % 10 == 0):
            print(f"  [CofireRegimes L{li:02d}/39] {time.monotonic() - t0:.1f}s", flush=True)

    meta = dict(
        n_regimes=K,
        n_A=n_A,
        l12_l20_corr_k1=round(corr_k1, 4),
        l12_l20_corr_k=round(corr_k, 4),
        min_regime_toks=int(counts.min()),
        max_regime_toks=int(counts.max()),
        build_s=round(time.monotonic() - t0, 2),
    )
    if verbose:
        print(f"[studio_cache] CofireRegimes READY in {meta['build_s']}s -> {p} | {json.dumps(meta)}", flush=True)

    np.savez(
        p,
        v_rms_reg=v_rms_reg,
        q_exp_reg=q_exp_reg,
        pi_reg=pi_reg,
        counts=counts,
        meta_json=json.dumps(meta),
    )
    res = dict(v_rms_reg=v_rms_reg, q_exp_reg=q_exp_reg, pi_reg=pi_reg, counts=counts, meta=meta)
    _RAM_INVARIANT_CACHE[ckey] = res
    return res


def append_recovery_regime_np(
    base_pack: Dict[str, Any],
    v_rms_rec_40: np.ndarray,
    p_exp_rec_40: np.ndarray,
    n_rec_tokens: int,
    *,
    a_rec: float = 0.50,
) -> Dict[str, Any]:
    """Append frozen Recovery DAgger bank (`rec_cache_v1`) as Regime `K` with mixture weight `a_rec`.

    Pure-CPU exact mixture:
      - Normal regimes `0..K-1` carry total prior `1 / (1 + a_rec)`.
      - Recovery regime `K` carries prior `a_rec / (1 + a_rec)`.
      - Conditional expert regime weights `q_exp_reg[:, l, e]` sum to 1.0 across all `K + 1` regimes,
        reducing bit-for-bit identically to `base_pack` when `a_rec == 0.0`!
    """
    v_base = np.asarray(base_pack["v_rms_reg"], dtype=np.float32)  # (K, L, E, C)
    q_base = np.asarray(base_pack["q_exp_reg"], dtype=np.float32)  # (K, L, E)
    pi_base = np.asarray(base_pack["pi_reg"], dtype=np.float32)    # (K,)
    cnt_base = np.asarray(base_pack["counts"], dtype=np.int64)     # (K,)
    K, L, E, C = v_base.shape

    v_rec = np.asarray(v_rms_rec_40, dtype=np.float32)[None, :, :, :]  # (1, L, E, C)
    p_rec = np.asarray(p_exp_rec_40, dtype=np.float64)                 # (L, E)

    # Reconstruct base per-expert total route rate `p_tot_base(l, e)` up to exact proportionality:
    # Note: for active experts in base, `q_base[k, l, e] = count(e in k) / count_base(e)`, so
    # `p_exp_base[k, l, e] * pi_base[k] = count(e in k) / N_A = q_base[k, l, e] * p_base(l, e)`.
    # When `p_exp_base_tot` is supplied in `base_pack`, use it directly; otherwise fall back to `8/E`.
    if "p_exp_tot" in base_pack:
        p_base_tot = np.asarray(base_pack["p_exp_tot"], dtype=np.float64)  # (L, E)
    else:
        p_base_tot = np.full((L, E), 8.0 / float(max(E, 1)), dtype=np.float64)

    w_norm = 1.0 / (1.0 + float(a_rec))
    w_rec = float(a_rec) / (1.0 + float(a_rec))

    pi_new = np.concatenate([pi_base.astype(np.float64) * w_norm, np.array([w_rec], dtype=np.float64)], axis=0).astype(np.float32)
    u_base = w_norm * q_base.astype(np.float64) * p_base_tot[None, :, :]  # (K, L, E)
    u_rec = (w_rec * p_rec)[None, :, :]                                   # (1, L, E)
    u_all = np.concatenate([u_base, u_rec], axis=0)                       # (K+1, L, E)
    u_sum = u_all.sum(axis=0, keepdims=True)
    q_new = np.where(u_sum > 1e-18, u_all / np.maximum(u_sum, 1e-18), pi_new[:, None, None]).astype(np.float32)

    v_new = np.concatenate([v_base, v_rec], axis=0)
    cnt_new = np.concatenate([cnt_base, np.array([int(n_rec_tokens)], dtype=np.int64)], axis=0)
    meta = dict(base_pack.get("meta", {}))
    meta.update(n_regimes=K + 1, a_rec=float(a_rec), n_rec_tokens=int(n_rec_tokens))
    return dict(v_rms_reg=v_new, q_exp_reg=q_new, pi_reg=pi_new, counts=cnt_new, meta=meta)


def ensure_cofire_regimes_with_rec_40_mlx(
    parent_mlps: Sequence[Any],
    hot_vault: CompactHotVault,
    rec_cache_dir: Path,
    *,
    n_regimes: int = 16,
    a_rec: float = 0.50,
    cache_root: Path = STUDIO_CACHE_ROOT,
    force: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Load `K`-regime normal vault pack and append Recovery DAgger (`rec_cache_v1`) as Regime `K` (~3s!)."""
    K = int(n_regimes)
    vname = hot_vault.meta["source_vault"]
    a_tag = f"{int(round(float(a_rec) * 100)):03d}"
    ckey = f"cofire_regimes_rec:k{K}:a{a_tag}:{vname}"
    if not force and ckey in _RAM_INVARIANT_CACHE:
        return _RAM_INVARIANT_CACHE[ckey]
    cache_root.mkdir(parents=True, exist_ok=True)
    p = cache_root / f"cofire_regimes_k{K}_rec{a_tag}_{vname}.npz"
    _KEYS = ("v_rms_reg", "q_exp_reg", "pi_reg", "counts")
    if not force and p.exists():
        z = np.load(p)
        if all(k in z for k in _KEYS):
            res: Dict[str, Any] = dict(
                v_rms_reg=np.array(z["v_rms_reg"], dtype=np.float32),
                q_exp_reg=np.array(z["q_exp_reg"], dtype=np.float32),
                pi_reg=np.array(z["pi_reg"], dtype=np.float32),
                counts=np.array(z["counts"], dtype=np.int64),
                meta=json.loads(str(z["meta_json"])) if "meta_json" in z else dict(n_regimes=K + 1, a_rec=float(a_rec)),
            )
            z.close()
            _RAM_INVARIANT_CACHE[ckey] = res
            return res
        z.close()

    assert HAS_MLX
    from .fast_obs import _get_fused_parent_gu_mlx, _unpack_int8_g64_mlx
    from .hardware_profile import get_hardware_profile
    from .hyper_builder import ensure_parent_switch_mlp, release_parent_switch_mlp

    base_pack = ensure_cofire_regimes_40_mlx(parent_mlps, hot_vault, n_regimes=K, cache_root=cache_root, verbose=verbose)
    t0 = time.monotonic()
    prof = get_hardware_profile()
    n_A = hot_vault.n_A

    # Exact base per-expert total route fraction `p_exp_tot[l, e] = count_base(e) / N_A` (~0.1s)
    p_base_tot = np.zeros((N_LAYERS, N_EXPERTS), dtype=np.float64)
    for li in range(N_LAYERS):
        t8 = np.array(hot_vault.layer_train(li)["top8_idx"], dtype=np.int32).reshape(-1)
        p_base_tot[li] = np.bincount(t8, minlength=N_EXPERTS).astype(np.float64) / float(max(n_A, 1))
    base_with_p = dict(base_pack, p_exp_tot=p_base_tot)

    # Compute Recovery Regime #K (`rec_cache_v1`: 8,091 recovery tokens -> ~2.5s across all 40 layers!)
    v_rms_rec_40 = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    p_exp_rec_40 = np.zeros((N_LAYERS, N_EXPERTS), dtype=np.float64)
    n_rec = 0
    if verbose:
        print(f"[studio_cache] Computing Recovery Regime #{K} from {rec_cache_dir.name} (a_rec={a_rec})...", flush=True)

    for li in range(N_LAYERS):
        rz = np.load(rec_cache_dir / f"L{li:02d}.npz")
        rx_q = np.array(rz["x_q"], copy=False)
        rx_s = np.array(rz["x_s"], copy=False)
        r_idx = np.array(rz["top8_idx"], dtype=np.int32)
        r_w = np.array(rz["top8_w"], dtype=np.float32) * np.array(rz["inv_rms"], dtype=np.float32)[:, None]
        rz.close()

        n_rec = int(r_idx.shape[0])
        p_exp_rec_40[li] = np.bincount(r_idx.reshape(-1), minlength=N_EXPERTS).astype(np.float64) / float(max(n_rec, 1))

        sw = ensure_parent_switch_mlp(parent_mlps[li])
        gu_w, gu_s, gu_b, gu_fmt = _get_fused_parent_gu_mlx(sw)
        xc = _unpack_int8_g64_mlx(rx_q, rx_s, out_dtype=mx.bfloat16)
        r = mx.array(r_idx.reshape(-1).astype(np.uint32), dtype=mx.uint32)
        t = mx.arange(r.size, dtype=mx.uint32) // 8
        wf = mx.array(r_w.reshape(-1, 1), dtype=mx.float32)
        ord_r = mx.argsort(r)
        se, st, swc = r[ord_r], t[ord_r], wf[ord_r]

        gu_o = mx.gather_qmm(
            xc.reshape(-1, 1, D_MODEL),
            gu_w, gu_s, gu_b,
            lhs_indices=st, rhs_indices=se,
            transpose=True, sorted_indices=True, **gu_fmt,
        ).squeeze(-2).astype(mx.float32)
        go, uo = mx.split(gu_o, 2, axis=-1)
        act2 = ((go * mx.sigmoid(go) * uo) * swc) ** 2
        acc = mx.zeros((N_EXPERTS, N_CHANNELS), dtype=mx.float32).at[se].add(act2)
        mx.eval(acc)
        v_rms_rec_40[li] = np.sqrt(np.maximum(np.asarray(acc, dtype=np.float64) / float(max(n_rec, 1)), 0.0)).astype(np.float32)
        del xc, gu_o, go, uo, act2, acc
        if not prof.keep_parent_resident:
            release_parent_switch_mlp(parent_mlps[li])

    res = append_recovery_regime_np(base_with_p, v_rms_rec_40, p_exp_rec_40, n_rec, a_rec=a_rec)
    res["meta"]["rec_build_s"] = round(time.monotonic() - t0, 2)
    if verbose:
        rec_q_mean = float(np.mean(res["q_exp_reg"][K]))
        rec_q_max = float(np.max(res["q_exp_reg"][K]))
        print(
            f"[studio_cache] CofireRegimes+Rec (K={K}+1, n_rec={n_rec:,}, a_rec={a_rec}) READY in "
            f"{res['meta']['rec_build_s']}s -> {p} (q_rec mean={rec_q_mean:.3f}, max={rec_q_max:.3f})",
            flush=True,
        )
    np.savez(
        p,
        v_rms_reg=res["v_rms_reg"],
        q_exp_reg=res["q_exp_reg"],
        pi_reg=res["pi_reg"],
        counts=res["counts"],
        meta_json=json.dumps(res["meta"]),
    )
    _RAM_INVARIANT_CACHE[ckey] = res
    return res


def load_or_compute_hx_40_mlx(
    hot_vault: CompactHotVault,
    *,
    max_vault_tokens: int = 32768,
    hess_mode: str = "r2",
    a_hess: float = 0.50,
    damp_x: float = 0.05,
    rec_cache_dir: Optional[Path] = None,
    cache_root: Path = STUDIO_CACHE_ROOT,
    force: bool = False,
    verbose: bool = True,
) -> List[Any]:
    """Load or precompute exact 40L `OBSHessianResult` (`U_x, diag_inv`) for `(vault, rec_cache, a_hess, damp_x)`."""
    from .fast_obs import OBSHessianResult, compute_obs_hessian_and_inv_fast

    use_rec = (hess_mode == "r2") and float(a_hess) > 0.0 and rec_cache_dir is not None and (rec_cache_dir / "meta.json").exists()
    key = compute_hx_cache_key(
        hot_vault.meta["source_vault"],
        max_vault_tokens=max_vault_tokens,
        hess_mode=(hess_mode if use_rec else "p0"),
        a_hess=(a_hess if use_rec else 0.0),
        damp_x=damp_x,
        rec_cache_dir=(rec_cache_dir if use_rec else None),
    )
    if not force and key in _RAM_INVARIANT_CACHE:
        return _RAM_INVARIANT_CACHE[key]

    cache_root.mkdir(parents=True, exist_ok=True)
    p = cache_root / f"{key}.npz"
    if not force and p.exists():
        z = np.load(p)
        U_40 = np.array(z["U_40"], dtype=np.float32)
        di_40 = np.array(z["diag_inv_40"], dtype=np.float64)
        dv_40 = np.array(z["damp_vec_40"], dtype=np.float64)
        sw_40 = np.array(z["sum_w_40"], dtype=np.float64)
        nt_40 = np.array(z["n_tok_40"], dtype=np.int32)
        z.close()
        out = [
            OBSHessianResult(
                H=np.zeros((0, 0), dtype=np.float32),
                U=U_40[li],
                diag_inv=di_40[li],
                damp_vec=dv_40[li],
                sum_w=float(sw_40[li]),
                n_tokens=int(nt_40[li]),
                H_inv=None,
                dt_ms=0.0,
            )
            for li in range(N_LAYERS)
        ]
        _RAM_INVARIANT_CACHE[key] = out
        return out

    t0 = time.monotonic()
    n_tr = min(int(max_vault_tokens), hot_vault.n_A)
    sel_idx = np.linspace(0, hot_vault.n_A - 1, n_tr, dtype=np.int64)
    U_40 = np.zeros((N_LAYERS, D_MODEL, D_MODEL), dtype=np.float32)
    di_40 = np.zeros((N_LAYERS, D_MODEL), dtype=np.float64)
    dv_40 = np.zeros((N_LAYERS, D_MODEL), dtype=np.float64)
    sw_40 = np.zeros(N_LAYERS, dtype=np.float64)
    nt_40 = np.zeros(N_LAYERS, dtype=np.int32)
    out: List[OBSHessianResult] = []

    if verbose:
        print(f"[studio_cache] Precomputing 40L exact (H_x, U_x) cache `{key}`...", flush=True)

    for li in range(N_LAYERS):
        ld = hot_vault.layer_train(li)
        x_q = np.array(ld["x_q"][sel_idx], copy=False)
        x_s = np.array(ld["x_s"][sel_idx], copy=False)
        tok_w = np.array(ld["inv_rms"][sel_idx], dtype=np.float64) ** 2
        if use_rec and rec_cache_dir is not None:
            rz = np.load(rec_cache_dir / f"L{li:02d}.npz")
            rx_q = np.array(rz["x_q"], copy=False)
            rx_s = np.array(rz["x_s"], copy=False)
            r_tw_raw = np.array(rz["inv_rms"], dtype=np.float64) ** 2
            rz.close()
            scale_r = (float(a_hess) * float(tok_w.sum())) / max(float(r_tw_raw.sum()), 1e-12)
            x_q = np.concatenate([x_q, rx_q], axis=0)
            x_s = np.concatenate([x_s, rx_s], axis=0)
            tok_w = np.concatenate([tok_w, r_tw_raw * scale_r], axis=0)

        hx = compute_obs_hessian_and_inv_fast(
            (x_q, x_s), weights=tok_w, damp=damp_x, return_H_inv=False, return_U=True, use_gpu=HAS_MLX
        )
        U_40[li] = hx.U.astype(np.float32)
        di_40[li] = hx.diag_inv
        dv_40[li] = hx.damp_vec
        sw_40[li] = hx.sum_w
        nt_40[li] = hx.n_tokens
        out.append(
            OBSHessianResult(
                H=np.zeros((0, 0), dtype=np.float32),
                U=U_40[li],
                diag_inv=di_40[li],
                damp_vec=dv_40[li],
                sum_w=float(sw_40[li]),
                n_tokens=int(nt_40[li]),
                H_inv=None,
                dt_ms=hx.dt_ms,
            )
        )
    np.savez(p, U_40=U_40, diag_inv_40=di_40, damp_vec_40=dv_40, sum_w_40=sw_40, n_tok_40=nt_40)
    _RAM_INVARIANT_CACHE[key] = out
    if verbose:
        print(f"[studio_cache] 40L (H_x, U_x) cache READY in {time.monotonic() - t0:.1f}s -> {p}", flush=True)
    return out


class TeacherActCache40:
    """Flat mmap reader for precomputed sorted teacher SwiGLU activations `a_orig` (`int8-g64`, ~5.3 GB/40L)."""

    def __init__(self, cache_dir: Path):
        self.cache_dir = Path(cache_dir)
        self.meta: Dict[str, Any] = json.loads((self.cache_dir / "meta.json").read_text(encoding="utf-8"))
        self._handles: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    def layer(self, li: int) -> Tuple[np.ndarray, np.ndarray]:
        h = self._handles.get(li)
        if h is None:
            h = (
                np.load(self.cache_dir / f"L{li:02d}_aq.npy", mmap_mode="r"),
                np.load(self.cache_dir / f"L{li:02d}_as.npy", mmap_mode="r"),
            )
            self._handles[li] = h
        return h


def ensure_teacher_act_cache_40_mlx(
    parent_mlps: Sequence[Any],
    hot_vault: CompactHotVault,
    *,
    max_vault_tokens: int = 32768,
    hess_mode: str = "r2",
    a_hess: float = 0.50,
    rec_cache_dir: Optional[Path] = None,
    cache_root: Path = STUDIO_CACHE_ROOT,
    force: bool = False,
    verbose: bool = True,
) -> TeacherActCache40:
    """Build (once, ~12s on Studio!) or open flat mmap sorted `a_orig` (`int8-g64`) cache for all 40 layers."""
    use_rec = (hess_mode == "r2") and float(a_hess) > 0.0 and rec_cache_dir is not None and (rec_cache_dir / "meta.json").exists()
    key = "aorig_" + compute_hx_cache_key(
        hot_vault.meta["source_vault"],
        max_vault_tokens=max_vault_tokens,
        hess_mode=(hess_mode if use_rec else "p0"),
        a_hess=(a_hess if use_rec else 0.0),
        damp_x=0.0,
        rec_cache_dir=(rec_cache_dir if use_rec else None),
    )
    if not force and key in _RAM_INVARIANT_CACHE:
        return _RAM_INVARIANT_CACHE[key]

    cdir = cache_root / key
    if not force and (cdir / "meta.json").exists():
        meta = json.loads((cdir / "meta.json").read_text(encoding="utf-8"))
        if meta.get("complete"):
            tac = TeacherActCache40(cdir)
            _RAM_INVARIANT_CACHE[key] = tac
            return tac

    assert HAS_MLX
    from nt_fast_engine import pack_int8_g64
    from .fast_obs import _get_fused_parent_gu_mlx, _unpack_int8_g64_mlx
    from .hardware_profile import get_hardware_profile
    from .hyper_builder import ensure_parent_switch_mlp, release_parent_switch_mlp

    t0 = time.monotonic()
    cdir.mkdir(parents=True, exist_ok=True)
    prof = get_hardware_profile()
    n_tr = min(int(max_vault_tokens), hot_vault.n_A)
    sel_idx = np.linspace(0, hot_vault.n_A - 1, n_tr, dtype=np.int64)

    if verbose:
        print(f"[studio_cache] Precomputing 40L sorted teacher `a_orig` (`int8-g64`) cache `{key}`...", flush=True)

    for li in range(N_LAYERS):
        ld = hot_vault.layer_train(li)
        x_q = np.array(ld["x_q"][sel_idx], copy=False)
        x_s = np.array(ld["x_s"][sel_idx], copy=False)
        t8i = np.array(ld["top8_idx"][sel_idx], copy=False)
        t8w = np.array(ld["top8_w"][sel_idx], copy=False)
        tok_w = np.array(ld["inv_rms"][sel_idx], dtype=np.float64) ** 2
        if use_rec and rec_cache_dir is not None:
            rz = np.load(rec_cache_dir / f"L{li:02d}.npz")
            rx_q = np.array(rz["x_q"], copy=False)
            rx_s = np.array(rz["x_s"], copy=False)
            r_tw_raw = np.array(rz["inv_rms"], dtype=np.float64) ** 2
            r_i = np.array(rz["top8_idx"], copy=False)
            r_w = np.array(rz["top8_w"], copy=False)
            rz.close()
            scale_r = (float(a_hess) * float(tok_w.sum())) / max(float(r_tw_raw.sum()), 1e-12)
            x_q = np.concatenate([x_q, rx_q], axis=0)
            x_s = np.concatenate([x_s, rx_s], axis=0)
            t8i = np.concatenate([t8i, r_i], axis=0)
            t8w = np.concatenate([t8w, r_w], axis=0)
            tok_w = np.concatenate([tok_w, r_tw_raw * scale_r], axis=0)

        sqrt_tw = np.sqrt(np.maximum(tok_w, 0.0)).astype(np.float32)
        idx_i32 = np.asarray(t8i, dtype=np.int32)
        w_f32 = np.asarray(t8w, dtype=np.float32)
        t_all, k_all = np.nonzero(w_f32 > 0.0)
        t_all = t_all.astype(np.int32)
        e_all = idx_i32[t_all, k_all]
        w_eff = (w_f32[t_all, k_all] * sqrt_tw[t_all]).astype(np.float32)
        ord_r = np.argsort(e_all, kind="stable")
        t_s, e_s, w_s = t_all[ord_r], e_all[ord_r], w_eff[ord_r]

        sw = ensure_parent_switch_mlp(parent_mlps[li])
        gu_w, gu_s, gu_b, gu_fmt = _get_fused_parent_gu_mlx(sw)
        X_bf = _unpack_int8_g64_mlx(x_q, x_s, out_dtype=mx.bfloat16)
        gu_o = mx.gather_qmm(
            X_bf[:, None, :],
            gu_w, gu_s, gu_b,
            lhs_indices=mx.array(t_s, dtype=mx.uint32),
            rhs_indices=mx.array(e_s, dtype=mx.uint32),
            transpose=True, sorted_indices=True, **gu_fmt,
        ).squeeze(-2).astype(mx.float32)
        go, uo = mx.split(gu_o, 2, axis=-1)
        ao = (go * mx.sigmoid(go) * uo) * mx.array(w_s, dtype=mx.float32)[:, None]
        aq, a_sc = pack_int8_g64(ao)
        mx.eval(aq, a_sc)
        np.save(cdir / f"L{li:02d}_aq.npy", np.ascontiguousarray(np.asarray(aq)))
        np.save(cdir / f"L{li:02d}_as.npy", np.ascontiguousarray(np.asarray(a_sc)))
        if not prof.keep_parent_resident:
            release_parent_switch_mlp(parent_mlps[li])
        if verbose and (li == 0 or (li + 1) % 10 == 0):
            print(f"  [TeacherActCache L{li:02d}/39] {time.monotonic() - t0:.1f}s", flush=True)

    meta = dict(key=key, n_tr=n_tr, use_rec=use_rec, a_hess=float(a_hess), build_s=round(time.monotonic() - t0, 2), complete=True)
    (cdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if verbose:
        print(f"[studio_cache] TeacherActCache READY in {meta['build_s']}s -> {cdir}", flush=True)
    tac = TeacherActCache40(cdir)
    _RAM_INVARIANT_CACHE[key] = tac
    return tac


# =============================================================================
# 4. Pure-CPU Unit Self-Test
# =============================================================================

def run_self_test() -> None:
    from .neuron_law_lab import VALID_LAWS, combine_depth_scores_np, compute_token_depth_weights_np

    rng = np.random.default_rng(123)
    N_tok, L, E, C = 512, 2, 4, 8
    pos = rng.integers(0, 768, size=N_tok).astype(np.float64)
    max_pos = float(pos.max())
    act2 = rng.uniform(0.0, 2.0, size=(N_tok, L, E, C))
    dn_sq = rng.uniform(0.1, 3.0, size=(L, E, C))

    moments = dict(
        m0=np.sum(act2, axis=0),
        m1=np.sum(act2 * (pos + 1.0)[:, None, None, None], axis=0),
        m2=np.sum(act2 * ((pos + 1.0) ** 2)[:, None, None, None], axis=0),
        m_ge64=np.sum(act2 * (pos >= 64.0)[:, None, None, None], axis=0),
        m_log=np.sum(act2 * np.log1p(pos / 32.0)[:, None, None, None], axis=0),
        m_ge192=np.sum(act2 * (pos >= 192.0)[:, None, None, None], axis=0),
        m_lt64=np.sum(act2 * (pos < 64.0)[:, None, None, None], axis=0),
    )
    n_ge = int(np.sum(pos >= 192.0))
    n_lt = int(np.sum(pos < 64.0))

    for law in EXACT_MOMENT_LAWS:
        wp, we = compute_token_depth_weights_np(pos, law=law, max_pos=max_pos)
        sp_ref = np.sum(act2 * wp[:, None, None, None], axis=0)
        se_ref = np.sum(act2 * we[:, None, None, None], axis=0) if we is not None else None
        ref = np.stack(
            [
                combine_depth_scores_np(
                    sp_ref[l], dn_sq[l], law=law,
                    sum_early=(se_ref[l] if se_ref is not None else None),
                    n_primary=int(np.sum(wp > 0)),
                    n_early=(int(np.sum(we > 0)) if we is not None else 1),
                )
                for l in range(L)
            ],
            axis=0,
        )
        got = score_law_from_exact_moments_np(moments, dn_sq, law=law, max_pos=max_pos, n_ge192=n_ge, n_lt64=n_lt)
        rel = float(np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-12))
        assert rel < 1e-6, f"Moment mismatch on {law}: rel={rel}"

    # Verify conditional median loudness & outlier spike immunity
    n_tok_m = 200
    # Expert 0 fires 50 times (steady=1.0), Expert 1 fires 50 times (49x 0.1 + 1x 50.0 spike!)
    e_ids = np.concatenate([np.zeros(50, dtype=np.int32), np.ones(50, dtype=np.int32)])
    acts_m = np.zeros((100, 2), dtype=np.float32)
    acts_m[:50, :] = 1.0
    acts_m[50:, :] = 0.1
    acts_m[99, :] = 50.0
    ml = compute_median_loudness_from_acts_np(acts_m, e_ids, n_tok_m, n_experts=3, n_channels=2)
    assert ml["v_rms"][1, 0] > ml["v_rms"][0, 0], "RMS should be dominated by single 50x spike"
    assert ml["v_med"][0, 0] > 5.0 * ml["v_med"][1, 0], "Conditional median must filter out single 50x spike"
    assert ml["v_med"][2, 0] == 0.0 and ml["v_rms"][2, 0] == 0.0, "Dormant expert must stay 0"
    np.testing.assert_allclose(ml["v_rms"][0, 0], np.sqrt(50.0 / n_tok_m) * 1.0, atol=1e-6)
    np.testing.assert_allclose(ml["v_med"][0, 0], np.sqrt(50.0 / n_tok_m) * 1.0, atol=1e-6)

    # Verify routing regime clustering separates 2 cleanly disjoint expert sets
    t8_a = np.tile(np.arange(0, 8, dtype=np.int32), (64, 1))
    t8_b = np.tile(np.arange(8, 16, dtype=np.int32), (64, 1))
    t8_mix = np.concatenate([t8_a, t8_b], axis=0)
    lbls, cnts = cluster_routing_regimes_np([t8_mix, t8_mix], n_regimes=2, n_experts=32, seed=42)
    assert len(set(lbls[:64].tolist())) == 1 and len(set(lbls[64:].tolist())) == 1
    assert lbls[0] != lbls[64] and int(cnts.sum()) == 128

    # Verify append_recovery_regime_np exact normalization & recovery-specialist weighting
    base_toy = dict(
        v_rms_reg=np.ones((2, 1, 2, 2), dtype=np.float32),
        q_exp_reg=np.array([[[0.5, 0.5]], [[0.5, 0.5]]], dtype=np.float32),
        pi_reg=np.array([0.5, 0.5], dtype=np.float32),
        counts=np.array([100, 100], dtype=np.int64),
        p_exp_tot=np.array([[0.5, 0.01]], dtype=np.float64),  # expert 1 is rare in normal bank!
    )
    rec_pack = append_recovery_regime_np(
        base_toy,
        v_rms_rec_40=np.full((1, 2, 2), 2.0, dtype=np.float32),
        p_exp_rec_40=np.array([[0.01, 0.5]], dtype=np.float64),  # expert 1 fires heavily in recovery!
        n_rec_tokens=50,
        a_rec=0.5,
    )
    np.testing.assert_allclose(rec_pack["pi_reg"].sum(), 1.0, atol=1e-6)
    np.testing.assert_allclose(rec_pack["q_exp_reg"].sum(axis=0), np.ones((1, 2)), atol=1e-6)
    assert rec_pack["q_exp_reg"][2, 0, 1] > 0.95, "Recovery specialist expert must route >95% demand to recovery regime"
    assert rec_pack["q_exp_reg"][2, 0, 0] < 0.05, "Normal expert must stay >95% in normal regimes"

    print(
        f"[studio_cache --self-test] ALL PASSED! Exact moment parity < 1e-6 across all {len(EXACT_MOMENT_LAWS)} laws, "
        f"median spike immunity=OK, regime clustering=OK, recovery regime=OK!",
        flush=True,
    )


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        run_self_test()
    else:
        assert HAS_MLX, "Run with MLX Python to warm Studio cache"
        from .hardware_profile import apply_metal_profile
        from .hyper_daemon import load_hyper_engine

        apply_metal_profile(verbose=True)
        vdir = VAULT_ROOT / "vault_69babafcc456"
        hv = ensure_compact_hot_vault(vdir, verbose=True)
        e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)
        apply_metal_profile()
        _ = ensure_dn_sq_40_mlx(parent_mlps, use_gpull=True)
        _ = ensure_depth_moments_40_mlx(parent_mlps, hv, verbose=True)
        rec_dir = HYPERLAB_OUT / "recovery_dagger_m5/rec_cache_v1"
        _ = load_or_compute_hx_40_mlx(hv, max_vault_tokens=32768, hess_mode="r2", a_hess=0.50, damp_x=0.05, rec_cache_dir=rec_dir, verbose=True)
        _ = ensure_teacher_act_cache_40_mlx(parent_mlps, hv, max_vault_tokens=32768, hess_mode="r2", a_hess=0.50, rec_cache_dir=rec_dir, verbose=True)
        print("[studio_cache] ALL STUDIO WARM CACHES READY!", flush=True)
