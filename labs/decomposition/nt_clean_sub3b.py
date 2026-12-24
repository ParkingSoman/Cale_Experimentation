"""Clean Zero-SGD Pure-Standard-Qwen4 `<3B` Reasoning Core Extractor (`nt_clean_sub3b.py`).

Zero architectural hacks — 100% standard 40-layer Qwen4 MLP (`switch_mlp` + `shared_expert` ONLY):
  - ZERO `W0(r192)` low-rank linear bypass
  - ZERO `Prom` side-branch neurons
  - ZERO `DROP_36L` layer drops (all 40 layers intact)
  - ZERO `LexShield` hand-tuned per-band channel schedules (100% uniform `130 x 32` across all 40L!)
  - ZERO `ExternalLexiconHook`, ZERO `ToolCallGrammarMask`, ZERO `[[CALC]]` regex coprocessor
  - ZERO `tr[:512] + tr[-512:]` sequence splicing (100% complete-to-EOS trails!)
  - TRUE `0-of-20.5B PLE` Student Extraction: Teacher `h_T` runs `PLE=ON` (healthy teacher);
    Student `h_S` runs `PLE=OFF` (`0` PLE!) so Self-Healing 4-Stream PCG natively absorbs
    any residual structural PLE signal into the `<3B` standard Qwen4 weights.

Controlled 1-Variable A/B Presets (Both Exact `2.986B < 3.000B` Standalone at 32K Core-BPE):
  1. `CLEAN_40L_STD`        : 40L uniform `130 x 32` + joint `(d_dn, d_sh)` on ALL 40 layers (`sh_min_layer=0`).
  2. `CLEAN_40L_EARLY_SAFE` : 40L uniform `130 x 32` + joint `(d_dn, d_sh)` on `L04..L39`,
                              `d_dn`-only on `L00..L03` (`sh_min_layer=4`, keeping early `shared_expert` pristine).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from scipy.linalg import cho_factor, cho_solve

from nt_starvation_xray import classify_token_roles


def preset_spec(preset: str) -> Tuple[int, int, int, float, bool, bool]:
    """Return `(E_keep, C_k, sh_min_layer, base_bb_B, ragged_tiles, use_sple128)` for 40L pure standard Qwen4."""
    # Untouched 40L Backbone + 32K Core-BPE + 512 shared_expert = 1.964B
    # Routed MoE: 5,200 tiles * 32 ch * (3 * 2048) = 1.022B (+ 0.00026B emb->128) -> Total = 2.986B (< 3.000B!)
    if preset == "CLEAN_40L_STD":
        return 130, 32, 0, 1.964, False, False
    if preset == "CLEAN_40L_EARLY_SAFE":
        return 130, 32, 4, 1.964, False, False
    if preset == "CLEAN_40L_RAGGED_PLE128":
        return 130, 32, 4, 1.964, True, True
    raise ValueError(f"Unknown preset: {preset}")


def compute_layer_tile_budgets(total_tiles: int = 5200, n_layers: int = 40) -> np.ndarray:
    """Smooth 1-law causal-depth tile allocation across 40L (`sum == total_tiles`, 0 magic bands!)."""
    l_idx = np.arange(n_layers, dtype=np.float64)
    w = 1.0 + 1.5 * np.exp(-l_idx / 8.0) + 0.5 * np.exp(-(((l_idx - (n_layers - 1)) / 2.5) ** 2))
    raw = w * (total_tiles / w.sum())
    tiles = np.floor(raw).astype(np.int32)
    rem = int(total_tiles - tiles.sum())
    if rem > 0:
        frac_ord = np.argsort(-(raw - tiles))
        tiles[frac_ord[:rem]] += 1
    assert int(tiles.sum()) == int(total_tiles)
    return tiles


def select_ragged_tiles_for_layer(
    score_ec: np.ndarray,
    n_tiles_budget: int,
    *,
    tile: int = 32,
    max_tiles_per_expert: int = 4,
) -> np.ndarray:
    """Pick the top `n_tiles_budget` 32-channel tiles across all 256 experts by exact pullback energy.

    Each expert gets `k_e * tile` channels (`k_e in 0..max_tiles_per_expert`), naturally giving
    hot reasoning/digit/tool experts up to 128 channels while pruning dead/trivia experts to 0!
    Returns `drop_l` of shape `(256, 512)` bool with exact `(~drop_l).sum() == n_tiles_budget * tile`.
    """
    E, C = score_ec.shape
    n_t_max = min(C // tile, max_tiles_per_expert)
    ord_c = np.argsort(-score_ec, axis=1)  # (256, 512) descending channel indices per expert
    sorted_s = np.take_along_axis(score_ec, ord_c, axis=1)
    # Energy of each 32-channel tile block for every expert: shape (256, n_t_max)
    tile_scores = sorted_s[:, : n_t_max * tile].reshape(E, n_t_max, tile).sum(axis=2)
    flat = tile_scores.ravel()
    k = min(int(n_tiles_budget), flat.size)
    top_flat = np.argpartition(flat, flat.size - k)[-k:]
    drop_l = np.ones((E, C), dtype=bool)
    # Count tiles kept per expert; because sorted_s is monotone decreasing, keeping top-k tiles
    # always keeps a contiguous prefix `0 .. (k_e * tile - 1)` of each expert's top channels!
    counts = np.bincount(top_flat // n_t_max, minlength=E)
    for ex in np.flatnonzero(counts > 0):
        ch_keep = ord_c[ex, : int(counts[ex]) * tile]
        drop_l[ex, ch_keep] = False
    return drop_l


def compute_trail_token_weights(
    ids: List[int],
    tok,
    *,
    kind: str,
    med_len: float,
    w_bound: float = 2.0,
    w_tool: float = 1.6,
    w_post_tool: float = 1.35,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(tw_sel, tw_pcg)`:
      - `tw_sel`: gentle boundary + Pillar-8 emphasis for NEURON SELECTION (protects `<tool_call>`, `</think>`, `EOS`).
      - `tw_pcg`: calm, undistorted uniform weight for Self-Healing PCG (prevents memorizing specific dye numbers!).
    """
    T = len(ids)
    # Mild trail-length balance for selection; pure uniform for PCG so no small subset gets 16x squared leverage
    sel_base = float(np.sqrt(max(med_len, 1.0) / max(float(T), 1.0)))
    sel_base = float(np.clip(sel_base, 0.5, 1.6))
    stratum_sel = 1.25 if kind in ("arith", "archive", "test_box") else (0.90 if kind == "ultragen" else 1.0)

    tw_sel = np.full(T, sel_base * stratum_sel, dtype=np.float32)
    tw_sel[0] = 0.0
    roles = classify_token_roles(ids, tok)
    tw_sel = np.where(roles["post_tool_resp"], np.maximum(tw_sel, sel_base * stratum_sel * w_post_tool), tw_sel)
    tw_sel = np.where(roles["tool_call_emit"], np.maximum(tw_sel, sel_base * stratum_sel * w_tool), tw_sel)
    tw_sel = np.where(roles["think_close"] | roles["eos_stop"], np.maximum(tw_sel, sel_base * stratum_sel * w_bound), tw_sel)

    tw_pcg = np.ones(T, dtype=np.float32)
    tw_pcg[0] = 0.0
    # Very gentle 1.25x on control transitions only (1.56x squared, never 16x!)
    tw_pcg = np.where(roles["think_close"] | roles["eos_stop"] | roles["tool_call_emit"], 1.25, tw_pcg)
    return tw_sel, tw_pcg


def solve_clean_joint_pcg(
    X_sh_w: np.ndarray | None,  # (N, 512) float32 or None (when L < sh_min_layer)
    R_w: np.ndarray,            # (N, D) float32
    expert_data: list,          # list of (t_idx [m_e], a_e [m_e, C_e]) per kept expert (supports ragged C_e!)
    *,
    alpha_sh: float,
    alpha_e: float,
    n_pcg: int = 8,
):
    """Exact 2048-Channel Joint Vector-PCG for pure standard Qwen4 `(d_sh, d_dn)` ONLY!

    Supports BOTH uniform `C_e == 32` AND ragged per-expert `C_e in {32, 64, 96, 128}`!
    Because there is NO `W0` (2048) and NO `Prom` (128-256), the global block is at most
    `512 x 512` (~27x faster Cholesky than 2688x2688!).
    """
    N, D_out = R_w.shape
    E_eff = len(expert_data)
    has_sh = X_sh_w is not None and X_sh_w.shape[1] > 0
    P_sh = X_sh_w.shape[1] if has_sh else 0

    if has_sh:
        G0 = (X_sh_w.T @ X_sh_w).astype(np.float64)
        G0 = 0.5 * (G0 + G0.T)
        d0 = np.maximum(np.diag(G0), 0.0)
        p0 = d0[d0 > 1e-12]
        t0 = max(1e-6, 0.20 * (float(np.median(p0)) if p0.size > 0 else 1.0))
        lam0 = alpha_sh * np.maximum(d0, t0) + 1e-6
        G0[np.diag_indices(P_sh)] += lam0
        c0 = cho_factor(G0, overwrite_a=True, check_finite=False)
        B0 = (X_sh_w.T @ R_w).astype(np.float64)
    else:
        c0 = None
        lam0 = np.zeros(0, dtype=np.float64)
        B0 = np.zeros((0, D_out), dtype=np.float64)

    nonempty = []
    G_list = [None] * E_eff
    Be_list = [np.zeros((int(a_e.shape[1]), D_out), dtype=np.float64) for (_t_e, a_e) in expert_data]
    de_all = []
    for e_i, (t_e, a_e) in enumerate(expert_data):
        if len(t_e) >= 8 and a_e.shape[1] > 0:
            nonempty.append(e_i)
            Ge = (a_e.T @ a_e).astype(np.float64)
            G_list[e_i] = Ge
            Be_list[e_i] = (a_e.T @ R_w[t_e]).astype(np.float64)
            de_all.append(np.maximum(np.diag(Ge), 0.0))

    if de_all:
        de_cat = np.concatenate(de_all)
        pose = de_cat[de_cat > 1e-12]
        taue = max(1e-6, 0.20 * (float(np.median(pose)) if pose.size > 0 else 1.0))
    else:
        taue = 1e-6

    lame_list = [None] * E_eff
    ce_list = [None] * E_eff
    for e_i in nonempty:
        Ge = 0.5 * (G_list[e_i] + G_list[e_i].T)
        de_i = np.maximum(np.diag(Ge), 0.0)
        lame_i = alpha_e * np.maximum(de_i, taue) + 1e-6
        lame_list[e_i] = lame_i
        Ge[np.diag_indices(Ge.shape[0])] += lame_i
        ce_list[e_i] = cho_factor(Ge, overwrite_a=True, check_finite=False)
    del G_list

    steps = n_pcg if has_sh else min(n_pcg, 5)

    def _precond(r0_v, re_list):
        z0 = cho_solve(c0, r0_v, check_finite=False) if has_sh else np.zeros((0, D_out), dtype=np.float64)
        ze = [None] * E_eff
        for e_i in nonempty:
            ze[e_i] = cho_solve(ce_list[e_i], re_list[e_i], check_finite=False)
        return z0, ze

    def _apply_A(p0_v, pe_list):
        U = (X_sh_w @ p0_v.astype(np.float32)) if has_sh else np.zeros((N, D_out), dtype=np.float32)
        for e_i in nonempty:
            t_e, a_e = expert_data[e_i]
            U[t_e] += a_e @ pe_list[e_i].astype(np.float32)
        if has_sh:
            Ap0 = (X_sh_w.T @ U).astype(np.float64) + lam0[:, None] * p0_v
        else:
            Ap0 = np.zeros((0, D_out), dtype=np.float64)
        Ape = [None] * E_eff
        for e_i in nonempty:
            t_e, a_e = expert_data[e_i]
            Ape[e_i] = (a_e.T @ U[t_e]).astype(np.float64) + lame_list[e_i][:, None] * pe_list[e_i]
        return Ap0, Ape

    x0 = np.zeros_like(B0)
    xe = [np.zeros_like(Be_list[e_i]) for e_i in range(E_eff)]
    r0 = B0.copy()
    re_list = [Be_list[e_i].copy() if e_i in nonempty else None for e_i in range(E_eff)]
    r0_norm0 = float(np.sqrt(np.sum(r0 * r0) + sum(float(np.sum(re_list[e_i] * re_list[e_i])) for e_i in nonempty))) + 1e-12

    z0, ze = _precond(r0, re_list)
    p0 = z0.copy()
    pe = [ze[e_i].copy() if e_i in nonempty else None for e_i in range(E_eff)]
    rz = np.sum(r0 * z0, axis=0)
    for e_i in nonempty:
        rz = rz + np.sum(re_list[e_i] * ze[e_i], axis=0)

    for _ in range(steps):
        Ap0, Ape = _apply_A(p0, pe)
        pAp = np.sum(p0 * Ap0, axis=0)
        for e_i in nonempty:
            pAp = pAp + np.sum(pe[e_i] * Ape[e_i], axis=0)
        step = np.where(pAp > 1e-12, rz / np.maximum(pAp, 1e-12), 0.0)
        x0 += p0 * step[None, :]
        r0 -= Ap0 * step[None, :]
        for e_i in nonempty:
            xe[e_i] += pe[e_i] * step[None, :]
            re_list[e_i] -= Ape[e_i] * step[None, :]
        z0, ze = _precond(r0, re_list)
        rz_new = np.sum(r0 * z0, axis=0)
        for e_i in nonempty:
            rz_new = rz_new + np.sum(re_list[e_i] * ze[e_i], axis=0)
        beta = np.where(rz > 1e-12, rz_new / np.maximum(rz, 1e-12), 0.0)
        p0 = z0 + p0 * beta[None, :]
        for e_i in nonempty:
            pe[e_i] = ze[e_i] + pe[e_i] * beta[None, :]
        rz = rz_new

    r_final = float(np.sqrt(np.sum(r0 * r0) + sum(float(np.sum(re_list[e_i] * re_list[e_i])) for e_i in nonempty)))
    return x0.astype(np.float32), [arr.astype(np.float32) for arr in xe], r_final / r0_norm0, len(nonempty)


def _compute_pullback_weighted_energy(sw_orig, layer_cache, G_pull_L: np.ndarray | None):
    """Exact on-policy consumer-pullback-weighted L2 neuron energy on the CLEAN Pillars 1-8 dye!

    Computes `sqrt(E[(w_t * p_e * a_{e,c})^2]) * sqrt(d_{e,c}^T G_pull[L] d_{e,c})` across
    all (256, 512) channels directly from the clean dye activations (~1.5s/layer).
    ZERO dependency on old broken `philo_v5` masks!
    """
    import mlx.core as mx
    from tree_roots import matrix
    from rung_capture import D

    G_mx = mx.array(G_pull_L.astype(np.float32)) if G_pull_L is not None else None
    act_sq = np.zeros((256, 512), dtype=np.float64)

    chunk_data = []
    for (_hxc, xc, _mic, _ystar, idx_o, prob_o, sc_sel, _sc_pcg) in layer_cache:
        x_flat = xc.reshape(-1, D)
        ix_np = np.asarray(idx_o).reshape(-1, 8)
        pw_np = np.asarray(prob_o, dtype=np.float32).reshape(-1, 8) * np.asarray(sc_sel, dtype=np.float32).reshape(-1, 1)
        chunk_data.append((x_flat, ix_np, pw_np))

    for lo_e in range(0, 256, 32):
        hi_e = min(256, lo_e + 32)
        g_blk = matrix(sw_orig.gate_proj, lo_e, hi_e)  # (32, 512, D)
        u_blk = matrix(sw_orig.up_proj, lo_e, hi_e)
        d_blk = matrix(sw_orig.down_proj, lo_e, hi_e).astype(mx.float32)  # (32, D, 512) or (32, 512, D)
        if d_blk.shape[1] == D:
            # (32, D, 512) -> transpose to (32, 512, D)
            d_rows = mx.transpose(d_blk, (0, 2, 1))
        else:
            d_rows = d_blk
        if G_mx is not None:
            # Quadratic form d^T G d per channel: sum((d @ G) * d, axis=-1)
            dG = mx.matmul(d_rows, G_mx)
            dn_norm_sq = mx.maximum(mx.sum(dG * d_rows, axis=-1), 0.0)
        else:
            dn_norm_sq = mx.sum(d_rows * d_rows, axis=-1)
        mx.eval(g_blk, u_blk, dn_norm_sq)
        dn_sq_np = np.asarray(dn_norm_sq, dtype=np.float64)

        loc_sq = np.zeros((hi_e - lo_e, 512), dtype=np.float64)
        for x_flat, ix_np, pw_np in chunk_data:
            m_blk = (ix_np >= lo_e) & (ix_np < hi_e)
            if not m_blk.any():
                continue
            t_ids, k_ids = np.nonzero(m_blk)
            e_ids = ix_np[t_ids, k_ids] - lo_e
            w_ids = pw_np[t_ids, k_ids]
            order = np.argsort(e_ids)
            e_s, t_s, w_s = e_ids[order], t_ids[order], w_ids[order]
            uniq_e, st_e, ln_e = np.unique(e_s, return_index=True, return_counts=True)
            for ue, stu, lnu in zip(uniq_e, st_e, ln_e):
                xs = x_flat[mx.array(t_s[stu : stu + lnu])]
                ws = mx.array(w_s[stu : stu + lnu].astype(np.float32))[:, None]
                g = xs @ g_blk[int(ue)].T
                a = (g * mx.sigmoid(g) * (xs @ u_blk[int(ue)].T)).astype(mx.float32) * ws
                s2 = mx.sum(a * a, axis=0)
                mx.eval(s2)
                loc_sq[ue] += np.asarray(s2, dtype=np.float64)
        act_sq[lo_e:hi_e] = np.sqrt(np.maximum(loc_sq * dn_sq_np, 0.0))
        del g_blk, u_blk, d_blk, d_rows, dn_norm_sq

    return act_sq.astype(np.float32)


def extract_clean_sub3b(
    *,
    preset: str = "CLEAN_40L_STD",
    dye_json: Path | None = None,
    rel_cap_e: float = 0.45,
    n_pcg: int = 8,
    bits_routed: int = 6,
    student_ple_off: bool = True,
):
    import mlx.core as mx
    import mlx.nn as nn
    from tree_run import save
    from tree_roots import matrix
    from rung_capture import D
    from rung_delete import delete as delete_writes
    from nt_pack import pack_aligned
    from nt_fast_engine import fast_resident, fast_ram_guard, _router_topk, FAST_OUT
    from nt_sub3b_a2_v3 import PhiloA2MLPBlock
    from nt_a2_ckpt import save_a2_checkpoint

    t0 = time.monotonic()
    E_keep, C_k, sh_min_layer, base_bb_B, ragged_tiles, use_sple128 = preset_spec(preset)
    tile = 32
    total_tiles = 40 * E_keep * (C_k // tile)  # 5,200 tiles of 32 ch
    layer_tiles = compute_layer_tile_budgets(total_tiles, 40) if ragged_tiles else np.full(40, E_keep * (C_k // tile), dtype=np.int32)
    sple_B = (2048 * 128 + 128) / 1e9 if use_sple128 else 0.0
    rt_B = int(layer_tiles.sum()) * tile * 3 * D / 1e9
    total_32k_B = base_bb_B + sple_B + rt_B
    assert total_32k_B < 3.000, f"Exceeded 3.0B budget: {total_32k_B:.3f}B"

    dye_path = Path(dye_json) if dye_json is not None else (FAST_OUT / "trails/clean_dye_p1to8_v1.json")
    assert dye_path.exists(), f"Clean dye bank not found: {dye_path}"
    dye = json.loads(dye_path.read_text())
    trails = dye["trails"]
    assert len(trails) > 0

    print(
        f"\n[Clean-Sub3B {preset} | 40L Pure Standard Qwen4 | student_ple_off={student_ple_off} | use_sple128={use_sple128}]\n"
        f"  Arch: {'ragged-32tile' if ragged_tiles else f'uniform {E_keep}x{C_k}'} MoE ({rt_B:.3f}B) "
        f"+ 40L BB+32K+ShExp ({base_bb_B:.3f}B) + sPLE128 ({sple_B:.4f}B) = {total_32k_B:.3f}B (<3B!)\n"
        f"  Zero hacks: W0=0, Prom=0, DROP=0, LexShield=0, sh_min_layer={sh_min_layer}\n"
        f"  Dye bank: {dye_path.name} ({len(trails)} 100%-complete trails, {dye['total_tokens']:,} toks, "
        f"closed_</think>={dye['pct_closed_think']}%, real_EOS={dye['pct_real_eos']}%, <tool_call>={dye['total_tool_calls']})",
        flush=True,
    )

    # Mmap 4-stream consumer pullback Grams (weight-only downstream geometry, ~16MB/layer loaded lazily)
    pb_path = FAST_OUT / "importance/pullback_grams_f32_philo_eos14_philo5.npz"
    pb_npz = np.load(pb_path, mmap_mode="r") if pb_path.exists() else None
    exit_scale = float(pb_npz["exit_scale"]) if pb_npz is not None else 1.0

    e = fast_resident()
    net = e.model.model
    tok = e.tok
    mx.set_cache_limit(128 << 20)

    # If use_sple128: replace 20.5B 3-gram PLE table at L01 with 0.26M closed-form `emb_tokens -> 128`
    # on BOTH Teacher h_T and Student h_S (0 rows of 20.5B PLE read, KL=0.191 vs 0.930 crater, 0 trivia!)
    sple_dict = None
    if use_sple128:
        sple_npz_path = FAST_OUT / "clean_rcm/structural_ple_emb128.npz"
        assert sple_npz_path.exists(), f"Missing 0.26M structural PLE file: {sple_npz_path}"
        sz = np.load(sple_npz_path)
        sple_dict = dict(W_emb=sz["W_emb"].astype(np.float32), b_emb=sz["b_emb"].astype(np.float32))
        class _EmbPLE(nn.Module):
            context_len = 1
            eos_token_id = 0
            def __init__(self, embed_fn, W, b_vec):
                super().__init__()
                self.embed_fn = embed_fn
                self.W = mx.array(W.astype(np.float32))
                self.b = mx.array(b_vec.astype(np.float32))
            def schedule_host_inputs(self, *args, **kwargs):
                return None
            def __call__(self, input_ids, cache=None):
                return self.embed_fn(input_ids).astype(mx.float32) @ self.W + self.b
        for b_chk in net.layers:
            if "ple" in b_chk:
                b_chk["ple"].ple_embedding = _EmbPLE(net.embed_tokens, sple_dict["W_emb"], sple_dict["b_emb"])
        print(f"  Installed 0.26M closed-form emb->128 structural PLE (0 rows of 20.5B PLE read!)", flush=True)

    # Also pull any remaining zero-overlap closed-</think> UltraGen trails for broader full-rank PCG covariance!
    from nt_clean_dye import STRICT_BAN_RE
    ug_npy = FAST_OUT / "trails/ultragen72_T512.npy"
    existing_ug = {r["id"] for r in trails}
    extra_ug = []
    if ug_npy.exists():
        ug_all = np.load(ug_npy)
        tid_th_c = int(tok.control_id("</think>"))
        for r_i in range(len(ug_all)):
            uid = f"ug_cached_{r_i:03d}"
            if uid in existing_ug:
                continue
            tr_i = [int(x) for x in ug_all[r_i].tolist()]
            if tid_th_c not in tr_i:
                continue
            txt = tok.decode(tr_i, skip_special_tokens=False)
            if STRICT_BAN_RE.search(txt) is not None:
                continue
            extra_ug.append(dict(id=f"ug_full_{r_i:03d}", kind="ultragen", ids=tr_i, n_tokens=len(tr_i)))
    all_trails = trails + extra_ug

    # Precompute clean per-trail token weights (`tw_sel` for selection, calm uniform `tw_pcg` for PCG)
    lens = [len(r["ids"]) for r in all_trails]
    med_len = float(np.median(lens))
    chunks_meta, h_T, h_S = [], [], []
    total_toks = 0
    for r in all_trails:
        seq = r["ids"]
        tw_sel, tw_pcg = compute_trail_token_weights(seq, tok, kind=r["kind"], med_len=med_len)
        z = mx.array(np.asarray(seq, dtype=np.int32)[None, :])
        hr = mx.tile(net.embed_tokens(z), (1, 1, 4))
        mx.eval(hr)
        chunks_meta.append(
            (
                r["id"],
                z,
                mx.array(tw_sel[None, :, None], dtype=mx.float32),
                mx.array(tw_pcg[None, :, None], dtype=mx.float32),
            )
        )
        h_T.append(hr)
        h_S.append(hr)
        total_toks += len(seq)

    print(
        f"  Loaded {len(all_trails)} unspliced closed-</think> trails "
        f"({len(trails)} clean P1-8 + {len(extra_ug)} extra zero-overlap UltraGen = {total_toks:,} toks, med_len={med_len:.0f})",
        flush=True,
    )

    pos_cache = {}
    ckpt_layers = {}
    cov_list, pcg_rels, moe_rels = [], [], []

    for i, b in enumerate(net.layers):
        fast_ram_guard(15.0)
        has_ple = "ple" in b

        # 1. Advance pristine 40L Teacher `h_T` (ALWAYS PLE=ON!)
        h_T_out = []
        for c_i, (_tid, z, _tw_sel, _tw_pcg) in enumerate(chunks_meta):
            ht = h_T[c_i]
            T_c = int(z.shape[1])
            if T_c not in pos_cache:
                pos_cache[T_c] = mx.broadcast_to(mx.arange(T_c)[None, None, :], (3, 1, T_c))
            if has_ple:
                b.ple.ple_embedding.schedule_host_inputs(z, None)
                ht = ht + b.ple(ht, z, None, None if b.is_linear else "causal")
            a_in, ha, ia = b.attn_hyper_connection(ht)
            att = b.linear_attn if b.is_linear else b.self_attn
            a_out = att(a_in, mask=None, cache=None) if b.is_linear else att(a_in, mask="causal", cache=None, position_ids=pos_cache[T_c])
            xc_t, hxc_t, mic_t = b.mlp_hyper_connection(ha, write=(a_out, ia))
            y_t = b.mlp(xc_t)
            ht_n = hxc_t + (y_t[..., None, :] * mic_t[..., None]).reshape(hxc_t.shape)
            mx.eval(ht_n)
            h_T_out.append(ht_n)
            h_T[c_i] = None
        h_T = h_T_out

        # 2. Advance Student `h_S` (PLE=OFF when student_ple_off=True!) -> compute Self-Healing target `y_star`
        sw_orig = b.mlp.switch_mlp
        sh = b.mlp.shared_expert
        w_sh0 = int(sh.gate_proj.weight.shape[0])
        do_sh = i >= sh_min_layer

        # Drift correction: full 0.50 when L01 is aligned via sPLE128, gentle 0.35 on raw PLE=OFF
        beta_M = 0.50 if use_sple128 else (0.35 if i < 4 else 0.50)
        cap_M = 1.50 if use_sple128 else (1.25 if i < 4 else 1.50)

        layer_cache = []
        mass_e = np.zeros(256, dtype=np.float64)
        for c_i, ((_tid, z, tw_sel, tw_pcg), hs, ht_out) in enumerate(zip(chunks_meta, h_S, h_T)):
            T_c = int(z.shape[1])
            if has_ple and (use_sple128 or not student_ple_off):
                b.ple.ple_embedding.schedule_host_inputs(z, None)
                hs = hs + b.ple(hs, z, None, None if b.is_linear else "causal")
            a_in, ha, ia = b.attn_hyper_connection(hs)
            att = b.linear_attn if b.is_linear else b.self_attn
            a_out = att(a_in, mask=None, cache=None) if b.is_linear else att(a_in, mask="causal", cache=None, position_ids=pos_cache[T_c])
            xc, hxc, mic = b.mlp_hyper_connection(ha, write=(a_out, ia))

            idx_o, prob_o = _router_topk(b.mlp.gate(xc), b.mlp.norm_topk_prob)
            y_moe_T = mx.sum(sw_orig(xc, idx_o).astype(mx.float32) * prob_o[..., None].astype(mx.float32), axis=-2)
            y_sh_S = (sh(xc) * b.mlp._shared_expert_scale(xc)).astype(mx.float32)

            dH = ht_out.reshape(1, T_c, 4, D).astype(mx.float32) - hxc.reshape(1, T_c, 4, D).astype(mx.float32)
            mj = mic.astype(mx.float32)
            mj_sq = mx.maximum(mx.sum(mj * mj, axis=-1, keepdims=True), 1e-8)
            y_tot_base = y_sh_S + y_moe_T
            E0 = dH - y_tot_base[..., None, :] * mj[..., None]
            drift_corr = mx.sum(E0 * mj[..., None], axis=-2) / mj_sq
            y_ref_n = mx.maximum(mx.sqrt(mx.sum(y_moe_T * y_moe_T, axis=-1, keepdims=True)), 0.1)
            dc_n = mx.maximum(mx.sqrt(mx.sum(drift_corr * drift_corr, axis=-1, keepdims=True)), 1e-8)
            drift_corr = drift_corr * mx.minimum(float(cap_M) * y_ref_n / dc_n, 1.0)
            y_star = y_moe_T + float(beta_M) * drift_corr

            rms = mx.sqrt(mx.mean(hxc.astype(mx.float32) ** 2, axis=-1, keepdims=True))
            inv_rms = 1.0 / mx.maximum(rms, 1e-4)
            sc_sel = tw_sel * inv_rms
            sc_pcg = tw_pcg * inv_rms
            mx.eval(hxc, xc, mic, y_star, idx_o, prob_o, sc_sel, sc_pcg)

            ix_np = np.asarray(idx_o).reshape(-1)
            pw_np = (np.asarray(prob_o, dtype=np.float32).reshape(-1, 8) * np.asarray(sc_sel, dtype=np.float32).reshape(-1, 1)).reshape(-1)
            mass_e += np.bincount(ix_np, weights=pw_np, minlength=256)
            layer_cache.append((hxc, xc, mic, y_star.astype(xc.dtype), idx_o, prob_o.astype(mx.float16), sc_sel.astype(mx.float16), sc_pcg.astype(mx.float16)))
            h_S[c_i] = None

        # 3. Consumer-Pullback-Weighted Pillars 1-8 Neuron Selection (ZERO old broken mask bias!)
        if pb_npz is not None:
            G_pull_L = (
                np.array(pb_npz["G_place_pull"][i], dtype=np.float32)
                + np.array(pb_npz["G_router_pull"][i], dtype=np.float32)
                + np.array(pb_npz["G_sh_pull"][i], dtype=np.float32)
                + exit_scale * np.array(pb_npz["G_exit_pull"][i], dtype=np.float32)
            )
            tr_g = max(float(np.trace(G_pull_L)), 1e-12)
            G_pull_L *= float(D) / tr_g
        else:
            G_pull_L = None

        score_ec = _compute_pullback_weighted_energy(sw_orig, layer_cache, G_pull_L)
        del G_pull_L

        if ragged_tiles:
            drop_l = select_ragged_tiles_for_layer(
                score_ec, int(layer_tiles[i]), tile=tile, max_tiles_per_expert=4
            )
            kept_es = np.flatnonzero((~drop_l).any(axis=1))
        else:
            top_c_vals = np.partition(score_ec, 512 - C_k, axis=1)[:, -C_k:]
            kept_es = np.sort(np.argpartition(top_c_vals.sum(axis=1), 256 - E_keep)[-E_keep:])
            drop_l = np.ones((256, 512), dtype=bool)
            for ex in kept_es:
                ch_idx = np.argpartition(score_ec[ex], 512 - C_k)[-C_k:]
                drop_l[ex, ch_idx] = False
        cov_l = float(mass_e[kept_es].sum() / max(mass_e.sum(), 1e-12))
        cov_list.append(cov_l)

        # 4. Initial Pure-Deletion `sw_init` + Exact Joint Vector-PCG on `(d_sh, d_dn)` ONLY!
        writes_init, _, _ = delete_writes(sw_orig, drop_l)
        sw_init = pack_aligned(sw_orig, drop_l, writes_init, bias=None, bits=bits_routed, tile=tile)

        n_ke = len(kept_es)
        e_to_slot = np.full(256, -1, dtype=np.int32)
        c_ke = np.zeros(n_ke, dtype=np.int32)
        for sl, ex in enumerate(kept_es):
            e_to_slot[ex] = sl
            c_ke[sl] = int((~drop_l[ex]).sum())

        g_ke_mx = [None] * n_ke
        u_ke_mx = [None] * n_ke
        for lo_e in range(0, n_ke, 32):
            sl_slice = range(lo_e, min(n_ke, lo_e + 32))
            g_sub = [matrix(sw_orig.gate_proj, int(kept_es[s]), int(kept_es[s]) + 1)[0] for s in sl_slice]
            u_sub = [matrix(sw_orig.up_proj, int(kept_es[s]), int(kept_es[s]) + 1)[0] for s in sl_slice]
            mx.eval(*g_sub, *u_sub)
            for s, gm, um in zip(sl_slice, g_sub, u_sub):
                ch_mx = mx.array(np.flatnonzero(~drop_l[kept_es[s]]))
                g_ke_mx[s] = gm[ch_mx].astype(mx.bfloat16)
                u_ke_mx[s] = um[ch_mx].astype(mx.bfloat16)
        mx.eval(*g_ke_mx, *u_ke_mx)

        X_sh_w = np.empty((total_toks, w_sh0), dtype=np.float32) if do_sh else None
        R_w = np.empty((total_toks, D), dtype=np.float32)
        per_e_t = [[] for _ in range(n_ke)]
        per_e_a = [[] for _ in range(n_ke)]
        y_star_sq = 0.0
        tok_off = 0

        for (_hxc, xc, _mic, y_star, idx_o, prob_o, _sc_sel, sc_pcg) in layer_cache:
            y_r0 = mx.sum(sw_init(xc, idx_o).astype(mx.float32) * prob_o[..., None].astype(mx.float32), axis=-2)
            sc_f = sc_pcg.astype(mx.float32)
            rw_c = (y_star.astype(mx.float32) - y_r0) * sc_f
            ys_c = y_star.astype(mx.float32) * sc_f
            n_c = int(xc.size // D)

            if do_sh:
                g0 = sh.gate_proj(xc)
                act0 = (g0 * mx.sigmoid(g0) * sh.up_proj(xc)).astype(mx.float32)
                sc0 = b.mlp._shared_expert_scale(xc).astype(mx.float32)
                f0 = (act0 * sc0 * sc_f).reshape(n_c, w_sh0)
                mx.eval(rw_c, ys_c, f0)
                X_sh_w[tok_off : tok_off + n_c] = np.asarray(f0, dtype=np.float32)
            else:
                mx.eval(rw_c, ys_c)

            R_w[tok_off : tok_off + n_c] = np.asarray(rw_c, dtype=np.float32).reshape(n_c, D)
            y_star_sq += float(mx.sum(ys_c * ys_c).item())

            x_flat = xc.reshape(n_c, D)
            ix_np = np.asarray(idx_o).reshape(n_c, 8)
            pr_np = np.asarray(prob_o, dtype=np.float32).reshape(n_c, 8)
            sc_np = np.asarray(sc_pcg, dtype=np.float32).reshape(n_c)
            slots = e_to_slot[ix_np]
            valid = slots >= 0
            if valid.any():
                t_ids, k_ids = np.nonzero(valid)
                sl_ids = slots[t_ids, k_ids]
                wt_ids = pr_np[t_ids, k_ids] * sc_np[t_ids]
                order = np.argsort(sl_ids)
                sl_s, t_s, w_s = sl_ids[order], t_ids[order], wt_ids[order]
                uniq_s, start_s, len_s = np.unique(sl_s, return_index=True, return_counts=True)
                for us, st_u, ln_u in zip(uniq_s, start_s, len_s):
                    tl = t_s[st_u : st_u + ln_u]
                    xs_e = x_flat[mx.array(tl)]
                    ws_mx = mx.array(w_s[st_u : st_u + ln_u].astype(np.float32))[:, None]
                    ge = xs_e @ g_ke_mx[int(us)].T
                    ae = (ge * mx.sigmoid(ge) * (xs_e @ u_ke_mx[int(us)].T)).astype(mx.float32) * ws_mx
                    mx.eval(ae)
                    per_e_t[int(us)].append((tl + tok_off).astype(np.int32))
                    per_e_a[int(us)].append(np.asarray(ae, dtype=np.float32))
            tok_off += n_c

        del g_ke_mx, u_ke_mx, sw_init
        expert_data = [
            (
                np.concatenate(per_e_t[s]) if per_e_t[s] else np.zeros(0, dtype=np.int32),
                np.concatenate(per_e_a[s], axis=0) if per_e_a[s] else np.zeros((0, int(c_ke[s])), dtype=np.float32),
            )
            for s in range(n_ke)
        ]
        del per_e_t, per_e_a

        if use_sple128:
            a_e, a_sh = (1.0, 0.55) if i <= 13 else (2.2, 0.85)
        else:
            a_e, a_sh = (1.2, 0.90) if i <= 13 else (2.5, 1.40)
        dW_sh, d_dn_all, pcg_rel, n_healed = solve_clean_joint_pcg(
            X_sh_w, R_w, expert_data, alpha_sh=a_sh, alpha_e=a_e, n_pcg=n_pcg
        )

        res_post = R_w.copy()
        if do_sh:
            res_post -= X_sh_w @ dW_sh
        for s in range(n_ke):
            t_e, a_e_m = expert_data[s]
            if len(t_e) >= 8:
                res_post[t_e] -= a_e_m @ d_dn_all[s]
        rel_moe = float(np.sqrt(np.sum(res_post * res_post) / max(y_star_sq, 1e-12)))
        del X_sh_w, R_w, res_post, expert_data
        pcg_rels.append(pcg_rel)
        moe_rels.append(rel_moe)

        # Pack kept routed experts with radial safety cap (supports ragged C_e!)
        writes_new = writes_init.copy()
        kept_counts = (~drop_l).sum(axis=1)
        offsets = np.zeros(256, dtype=np.int64)
        offsets[1:] = np.cumsum(kept_counts[:-1])
        loc_cap = 0.35 if i < 4 else rel_cap_e
        for sl, ex in enumerate(kept_es):
            d_dn = d_dn_all[sl].astype(np.float64)
            if not np.any(d_dn):
                continue
            off = int(offsets[ex])
            c_s = int(c_ke[sl])
            orig_w = writes_init[off : off + c_s].astype(np.float64)
            n_orig = float(np.linalg.norm(orig_w)) + 1e-8
            n_dd = float(np.linalg.norm(d_dn)) + 1e-8
            if n_dd > loc_cap * n_orig:
                d_dn = d_dn * (loc_cap * n_orig / n_dd)
            writes_new[off : off + c_s] = (orig_w + d_dn).astype(np.float32)

        sw_new = pack_aligned(sw_orig, drop_l, writes_new, bias=None, bits=bits_routed, tile=tile)
        writes_save_np = writes_new.astype(np.float16)
        del writes_init, writes_new, d_dn_all

        dW_orig_np = dW_sh if do_sh else None
        dW_orig_mx = mx.array(dW_orig_np).astype(mx.bfloat16) if do_sh else None

        # Pure standard Qwen4 MLP (W0=None, Prom=None!)
        mlp_new = PhiloA2MLPBlock(b.mlp, sw_new, None, None, None, None, None, dW_orig_mx)
        for c_i, (hxc, xc, mic, *_rest) in enumerate(layer_cache):
            yn = mlp_new(xc)
            hn = hxc + (yn[..., None, :] * mic[..., None]).reshape(hxc.shape)
            mx.eval(hn)
            h_S[c_i] = hn

        # Zero-out PLE on the live model if raw student_ple_off=True (when NOT using 0.26M emb->128)
        if has_ple and student_ple_off and not use_sple128:
            class _ZPLEEmb:
                context_len = 1
                eos_token_id = 0
                def schedule_host_inputs(self, *args, **kwargs):
                    return None
            class _ZPLE(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.ple_embedding = _ZPLEEmb()
                def __call__(self, hidden_states, *args, **kwargs):
                    return mx.zeros_like(hidden_states)
            b["ple"] = _ZPLE()

        ckpt_layers[i] = dict(
            drop_l=drop_l,
            writes_new=writes_save_np,
            es_p=np.zeros(0, dtype=np.int32),
            cs_p=np.zeros(0, dtype=np.int32),
            W0_A=np.zeros((D, 0), dtype=np.float32),
            W0_B=np.zeros((0, D), dtype=np.float32),
            W_d_prom=np.zeros((0, D), dtype=np.float32),
            dW_orig=dW_orig_np,
        )
        del layer_cache, sw_orig
        b["mlp"] = mlp_new

        if (i + 1) % 5 == 0 or i in (0, 1, 3, 4, 39):
            print(
                f"  [{preset}] L{i:02d} {time.monotonic() - t0:5.1f}s | "
                f"E={n_ke:3d} T={int(layer_tiles[i]):3d} cov={cov_l*100:4.1f}% relM={rel_moe:.3f} pcg={pcg_rel:.3f} "
                f"do_sh={int(do_sh)} healed={n_healed}/{n_ke} mem={mx.get_active_memory() >> 20}MiB",
                flush=True,
            )

    if pb_npz is not None:
        pb_npz.close()
    del h_T, h_S, chunks_meta
    e._ple_off = bool(student_ple_off or use_sple128)
    gc.collect()
    mx.clear_cache()

    out_root = FAST_OUT / "clean_rcm"
    out_root.mkdir(parents=True, exist_ok=True)
    info = dict(
        preset=preset,
        n_layers=40,
        drop_layers=[],
        E_keep=E_keep,
        C_k=C_k,
        ragged_tiles=ragged_tiles,
        use_sple128=use_sple128,
        sh_min_layer=sh_min_layer,
        M_promote=0,
        r0_w0=0,
        student_ple_off=student_ple_off,
        dye_bank=str(dye_path),
        total_32k_B=round(total_32k_B, 3),
        mean_mass_cov=round(float(np.mean(cov_list)), 4),
        mean_rel_moe=round(float(np.mean(moe_rels)), 4),
        mean_pcg_rel=round(float(np.mean(pcg_rels)), 4),
        build_s=round(time.monotonic() - t0, 2),
    )
    ckpt_dir = out_root / f"ckpt_{preset}"
    save_a2_checkpoint(ckpt_dir, info, ckpt_layers, structural_ple=sple_dict)
    del ckpt_layers
    return e, info, ckpt_dir


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--preset",
        choices=["CLEAN_40L_STD", "CLEAN_40L_EARLY_SAFE", "CLEAN_40L_RAGGED_PLE128"],
        default="CLEAN_40L_RAGGED_PLE128",
    )
    p.add_argument("--dye", default=None)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--eval", action="store_true", help="Run probe + 7-Pillar + native P8 + epistemic + trivia + OOD")
    args = p.parse_args()

    if args.self_test:
        for pr in ("CLEAN_40L_STD", "CLEAN_40L_EARLY_SAFE", "CLEAN_40L_RAGGED_PLE128"):
            ek, ck, sh_l, bb, rag, sp = preset_spec(pr)
            sple_b = (2048 * 128 + 128) / 1e9 if sp else 0.0
            tot = bb + sple_b + (40 * ek * ck * 3 * 2048) / 1e9
            assert tot < 3.000, (pr, tot)
        tb = compute_layer_tile_budgets(5200, 40)
        assert int(tb.sum()) == 5200 and tb[0] > tb[20] and tb[39] > tb[35], tb
        rng = np.random.default_rng(7)
        fake_sc = rng.random((256, 512)).astype(np.float32)
        dl = select_ragged_tiles_for_layer(fake_sc, 160, tile=32, max_tiles_per_expert=4)
        cnts = (~dl).sum(axis=1)
        assert int(cnts.sum()) == 160 * 32 and int(cnts.max()) <= 128 and np.all(cnts % 32 == 0)
        N, P_sh, D_out = 240, 24, 8
        X_sh = rng.standard_normal((N, P_sh)).astype(np.float32)
        W_sh = rng.standard_normal((P_sh, D_out)).astype(np.float32) * 0.2
        Y = X_sh @ W_sh
        ed = []
        # Test ragged per-expert channel counts (4, 8, 12, 4, 8, 12)!
        for ei, ce in enumerate((4, 8, 12, 4, 8, 12)):
            te = np.arange(ei * 40, (ei + 1) * 40, dtype=np.int32)
            ae = rng.standard_normal((40, ce)).astype(np.float32)
            de = rng.standard_normal((ce, D_out)).astype(np.float32) * 0.2
            Y[te] += ae @ de
            ed.append((te, ae))
        ws, de_s, pcg_rel, nh = solve_clean_joint_pcg(X_sh, Y, ed, alpha_sh=1e-4, alpha_e=1e-4, n_pcg=10)
        assert pcg_rel < 1e-4 and nh == 6 and [a.shape[0] for a in de_s] == [4, 8, 12, 4, 8, 12], (pcg_rel, nh)
        ws0, de_s0, pcg_rel0, nh0 = solve_clean_joint_pcg(None, Y - X_sh @ W_sh, ed, alpha_sh=1e-4, alpha_e=1e-4, n_pcg=5)
        assert ws0.shape == (0, D_out) and pcg_rel0 < 1e-4, (ws0.shape, pcg_rel0)
        print(
            f"SELF-TEST PASSED: pure standard-Qwen4 <3B (2.986B), ragged tiles (L00={tb[0]}, L19={tb[19]}, L35={tb[35]}, L39={tb[39]}), "
            f"& ragged Joint PCG (pcg_rel={pcg_rel:.2e}) verified!"
        )
        return

    import mlx.core as mx
    from tree_run import worker, save
    from nt_fast_engine import probe_fast, ensure_ref_probs, FAST_OUT
    from nt_rcm_harness import NAKED_7PILLAR_TESTS, _score_generation
    from nt_rcm_socratic_eval import run_epistemic_and_trivia_suite
    from nt_rcm_topia_harness import run_ood_unscripted_suite
    from nt_clean_dye import _make_pillar8_tasks, run_native_p8_task

    out_root = FAST_OUT / "clean_rcm"
    out_root.mkdir(parents=True, exist_ok=True)
    with worker():
        ref = ensure_ref_probs()
        e, info, ckpt_dir = extract_clean_sub3b(preset=args.preset, dye_json=args.dye, student_ple_off=True)
        e.effort = "low"
        pr = probe_fast(e, ref)
        print(
            f"\n==================== CLEAN RESULT [{args.preset} | {info['total_32k_B']}B | 0-PLE!] ====================\n"
            f"Probe: KL={pr['kl']:.5f} NLL={pr['nll']:.4f} (parent={pr['parent_nll']:.4f}) "
            f"hits={pr['hits']}/{pr['total']} | cov={info['mean_mass_cov']*100:.1f}% "
            f"| relM={info['mean_rel_moe']:.3f} | pcg={info['mean_pcg_rel']:.3f} | build={info['build_s']}s",
            flush=True,
        )
        report = dict(preset=args.preset, ckpt=str(ckpt_dir), probe=pr, info=info)

        if args.eval:
            # 1. Unseen 7-Pillar Logic (zero crutches)
            print("\n--- Battery 1: Unseen Naked 7-Pillar Reasoning (0-PLE, 0 crutches) ---", flush=True)
            b1_rows = []
            for item in NAKED_7PILLAR_TESTS:
                pid = e.tok.encode_chat([dict(role="user", content=item["prompt"])])
                res = e.generate_batched([pid], batch_size=1, max_new_tokens=1536)[0]
                sc = _score_generation(e.tok, res["gen_ids"], res["text"])
                sc["id"] = item["id"]
                sc["stop"] = res["stop_reason"]
                ans_low = (sc["answer_preview"] or sc["think_preview"]).lower()
                sc["kw_hit"] = any(k.lower() in ans_low for k in item["check_keywords"])
                b1_rows.append(sc)
                print(
                    f"  [{item['id']:<16}] stop={sc['stop']:<7} tok={sc['n_tokens']:4d} "
                    f"closed={str(sc['closed_think']):<5} kw={sc['kw_hit']}\n"
                    f"      ANS: {(sc['answer_preview'] or '(NO </think>: ' + sc['think_preview'][:160] + ')')[:240]}",
                    flush=True,
                )
            report["battery1"] = b1_rows

            # 2. Fresh Unseen Native Tool-Use Check (native Qwen4 <tool_call> — ZERO regex/grammar/lexicon!)
            print("\n--- Battery 2: Native Qwen4 <tool_call> Check (Fresh Unseen Problems, 0 crutches) ---", flush=True)
            from nt_clean_dye import ARITH_TOOL, ARCHIVE_TOOL
            unseen_native_tools = [
                dict(
                    id="NT_Calc_1",
                    kind="arith",
                    tools=ARITH_TOOL,
                    prompt="A cargo barge carries 7391 crates per voyage across 4829 voyages, and 1945 crates are lost. Use `arith` to find the exact number of crates delivered.",
                    state={},
                    expected="35689194",
                ),
                dict(
                    id="NT_Calc_2",
                    kind="arith",
                    tools=ARITH_TOOL,
                    prompt="A cyclic wheel has 97 slots (0..96). Starting at 0, advance by `17 ** 5` steps and move backward by `2345` steps. Use `arith` to compute the exact final slot (0..96).",
                    state={},
                    expected="51",
                ),
                dict(
                    id="NT_Archive_1",
                    kind="archive",
                    tools=ARCHIVE_TOOL,
                    prompt="List the entries in `archive`, read `alpha` and `beta`, compute their sum, store it in `total`, and re-read `total` to verify.",
                    state={"alpha": "318", "beta": "429"},
                    expected="747",
                ),
            ]
            nt_rows = []
            for task in unseen_native_tools:
                r = run_native_p8_task(e, task, max_turns=6, max_step_tokens=768, max_total_tokens=1536)
                solved = task["expected"] in r["final_answer"].replace(",", "")
                nt_row = {k: v for k, v in r.items() if k != "ids"}
                nt_row["solved"] = solved
                nt_row["expected"] = task["expected"]
                nt_rows.append(nt_row)
                print(
                    f"  [{task['id']:<14}] solved={str(solved):<5} clean={str(r['finished_clean']):<5} "
                    f"calls={r['n_ok_calls']}/{r['n_calls']} <tc>={r['n_tool_open']} ans={r['final_answer'][:160]!r}",
                    flush=True,
                )
            report["native_tools"] = nt_rows

            # 3. Epistemic Calibration & Encyclopedia Trivia Silence (0-PLE!)
            ep_rows, triv_rows = run_epistemic_and_trivia_suite(e, max_tokens=512, include_trivia=True)
            report.update(epistemic_suite=ep_rows, trivia_suite=triv_rows)

            # 4. Unseen OOD_UNSCRIPTED_8
            report["ood_unscripted"] = run_ood_unscripted_suite(e, max_tokens=768)

        save(out_root / f"{args.preset}.json", report)
        print(f"Saved report -> {out_root / f'{args.preset}.json'}", flush=True)
        del e
        gc.collect()
        mx.clear_cache()


if __name__ == "__main__":
    main()
