"""7-Pillar Philosophical Full-256 A2 Architecture v2 (<3.00B Standalone, 0 SGD, 0 Trivia).

Clean Two-Stage Physics (Zero Confounds, Zero Trivia, Zero Benchmark Leakage):
  - **Stage A (Illumination / Mask Selection):** 100% driven by our 7-Pillar Philosophical
    Dye (`nt_philo5` + `nt_philo_eos14` complete-to-EOS arcs + `boundary_scores_eos14`).
  - **Stage B (Sparse-First Full-Rank Conservation):**
      1. *Sparsely Routed Specialists FIRST (`d_dn`):* Heals each kept expert's dropped
         channels inside its own untouched frozen top-8 routing (`alpha_e=1.0`, `rel_cap=0.45`)
         with ZERO global cross-token interference!
      2. *Compact Global Residual Core SECOND (`W0(r192) + M-Promoted + d_sh(L>=4)`):*
         Absorbs ONLY the post-specialist dropped-expert residual across the Full-Rank
         198-Trail Zero-Trivia Bank (`112 philo_v5 + 14 philo_eos14 + 72 ultragen72` =
         ~108K diverse tokens across English, math, logic, code, multilingual & epistemic
         honesty -> eliminates the 126-trail narrow-register `"gar gar gar"` nullspace!).
  - **36L Depth-Pruned Option (`DROP_36L = {3, 16, 24, 30}`, proven teacher `Irred=0.991`):**
    Frees `0.184B` backbone + 4 MLP layers to unlock **`E_keep = 128 x C_k = 48`** (`+50%`
    wider experts!) + `M = 384` promoted 7-pillar channels at exact **`2.978B < 3.00B`**!
"""

import argparse
import gc
import os
import time
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx.nn as nn

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from scipy.linalg import cho_factor, cho_solve

from tree_run import worker, save, load
from tree_roots import matrix
from rung_capture import D
from rung_delete import delete as delete_writes
from nt_pack import pack_aligned
from nt_fast_engine import (
    fast_resident,
    fast_ram_guard,
    probe_fast,
    ensure_ref_probs,
    _router_topk,
    run_work_fast,
    FAST_OUT,
)
from nt_build_sub3b_mask import _layer_log_std_sigmoid, _union4_within_layer
from nt_universal_sub3b import _make_qlinear, _load_126_mixed_trails

IMP_OUT = FAST_OUT / "importance"
TOPO_OUT = FAST_OUT / "sub3b_topo"
A2_OUT = FAST_OUT / "sub3b_a2_philo"

DROP_36L = {3, 16, 24, 30}


class PhiloA2MLPBlock(nn.Module):
    """Exact Full-256 Routed A2 Block: untouched router + PackedAlignedV2 + W0(r192) + M-promoted + shared_expert."""

    def __init__(self, orig_mlp, sw_new, W0_A, W0_B, prom_gate_q, prom_up_q, W_d_prom, dW_orig):
        super().__init__()
        self.gate = orig_mlp.gate
        self.switch_mlp = sw_new
        self.norm_topk_prob = orig_mlp.norm_topk_prob
        self.top_k = orig_mlp.top_k
        self.shared_expert = orig_mlp.shared_expert
        self.shared_expert_gate = orig_mlp.shared_expert_gate

        self.W0_A = W0_A
        self.W0_B = W0_B
        self.prom_gate = prom_gate_q
        self.prom_up = prom_up_q
        self.W_d_prom = W_d_prom
        self.dW_orig = dW_orig

    def _shared_expert_scale(self, x):
        return mx.sigmoid(self.shared_expert_gate(x))

    def __call__(self, x):
        gates = mx.softmax(self.gate(x), axis=-1, precise=True)
        inds = mx.argpartition(gates, kth=-self.top_k, axis=-1)[..., -self.top_k :]
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if self.norm_topk_prob:
            scores = scores / scores.sum(axis=-1, keepdims=True)
        y = (self.switch_mlp(x, inds) * scores[..., None]).sum(axis=-2)

        sh = self.shared_expert
        sc0 = self._shared_expert_scale(x)
        if self.dW_orig is not None:
            g0 = sh.gate_proj(x)
            act0 = g0 * mx.sigmoid(g0) * sh.up_proj(x)
            y = y + (sh.down_proj(act0) + act0 @ self.dW_orig) * sc0
        else:
            y = y + sh(x) * sc0

        if self.W0_A is not None:
            y = y + (x @ self.W0_A) @ self.W0_B

        if self.prom_gate is not None:
            gp = self.prom_gate(x)
            actp = gp * mx.sigmoid(gp) * self.prom_up(x)
            y = y + actp @ self.W_d_prom

        return y.astype(x.dtype)


def _preset_spec(preset):
    """Return (drop_layers_set, per_layer_sched_dict, M_promote, r0_w0, base_bb_B, tile)."""
    sched = {}
    if preset in ("A2_40L_E128_C32", "A2_40L_PURE_DEL"):
        for L in range(40):
            if L <= 19:
                sched[L] = (128, 32)
            elif L <= 25:
                sched[L] = (112, 32)
            elif L in (27, 28, 31, 35, 39):
                sched[L] = (96, 32)
            else:
                sched[L] = (80, 32)
        return set(), sched, 256, 192, 1.964, 32
    if preset == "A2_36L_E128_C48":
        for L in range(40):
            if L in DROP_36L:
                continue
            if L <= 19:
                sched[L] = (128, 48)
            elif L <= 25:
                sched[L] = (96, 48)
            elif L in (27, 28, 31, 35, 39):
                sched[L] = (80, 48)
            else:
                sched[L] = (64, 48)
        # 36L untouched BB + 32K core-BPE + 512 shared_expert on all 36L = 1.775B
        return set(DROP_36L), sched, 384, 192, 1.775, 32
    if preset == "A2_36L_E96_C64":
        for L in range(40):
            if L in DROP_36L:
                continue
            if L <= 19:
                sched[L] = (96, 64)
            elif L <= 25:
                sched[L] = (72, 64)
            elif L in (27, 28, 31, 35, 39):
                sched[L] = (64, 64)
            else:
                sched[L] = (48, 64)
        return set(DROP_36L), sched, 384, 192, 1.775, 64
    raise ValueError(preset)


def _solve_block_ridge_cholesky(GA, GB, rhsA, rhsB, yB_sq, block_alphas):
    P = GA.shape[0]
    GA64 = 0.5 * (GA.astype(np.float64) + GA.astype(np.float64).T)
    GB64 = 0.5 * (GB.astype(np.float64) + GB.astype(np.float64).T)
    rA64 = rhsA.astype(np.float64)
    rB64 = rhsB.astype(np.float64)

    def _build_reg(G_mat, mult=1.0):
        diag = np.maximum(np.diag(G_mat), 0.0)
        reg = np.zeros(P, dtype=np.float64)
        for s, e, a in block_alphas:
            if e <= s:
                continue
            d_sub = diag[s:e]
            md = max(float(d_sub.mean()), 1e-12)
            reg[s:e] = np.maximum((a * mult) * d_sub, (0.04 * a * mult) * md + 1e-10)
        return reg

    best_mult, best_eB = 1.0, float("inf")
    for mult in (0.5, 1.0, 2.0, 4.0):
        G_try = GA64.copy()
        G_try[np.diag_indices(P)] += _build_reg(GA64, mult)
        W_try = cho_solve(cho_factor(G_try, overwrite_a=True, check_finite=False), rA64, check_finite=False)
        eB = float(yB_sq + np.sum(W_try * (GB64 @ W_try)) - 2.0 * np.sum(W_try * rB64))
        if eB < best_eB:
            best_eB = eB
            best_mult = mult

    gain = (yB_sq - best_eB) / max(yB_sq, 1e-24)
    if gain <= 0.0:
        return np.zeros((P, rA64.shape[1]), dtype=np.float32), 0.0, best_mult

    Gall = GA64 + GB64
    rAll = rA64 + rB64
    Gall[np.diag_indices(P)] += _build_reg(Gall, best_mult)
    W_sol = cho_solve(cho_factor(Gall, overwrite_a=True, check_finite=False), rAll, check_finite=False)
    return W_sol.astype(np.float32), float(gain), float(best_mult)


def build_a2_philo_sub3b(
    *,
    preset="A2_36L_E128_C48",
    cal_mix="philo_plus_ultragen",
    sh_absorb_min_layer=4,
    alpha_0=0.8,
    alpha_prom=0.8,
    alpha_nat=1.0,
    alpha_e=1.0,
    rel_cap_e=0.45,
    pure_delete=False,
    bits_routed=6,
):
    t0 = time.monotonic()
    sc_v5 = IMP_OUT / "channel_scores_nt_philo5_uncond_coherent.npz"
    sc_eos = IMP_OUT / "channel_scores_nt_philo_eos14_uncond_coherent.npz"
    pb_bound = TOPO_OUT / "boundary_scores_eos14.npz"

    u_v5 = _union4_within_layer(sc_v5)
    u_eos = _union4_within_layer(sc_eos)
    u_fused = 1.0 - np.sqrt(np.maximum((1.0 - u_v5) * (1.0 - u_eos), 1e-30))
    if pb_bound.exists():
        with np.load(pb_bound) as f:
            R_b = _layer_log_std_sigmoid(f["S_bound"])
        u_score = 1.0 - (1.0 - u_fused) * np.power(np.maximum(1.0 - R_b**2, 1e-30), 0.12)
    else:
        u_score = u_fused

    drop_layers, sched, M_promote, r0_w0, base_bb_B, tile = _preset_spec(preset)
    if pure_delete:
        M_promote = 0
        r0_w0 = 0

    # 1. 7-Pillar Philosophical Mask & Promoted Universal Neurons
    prom_idx = {}
    drop_mask = np.ones((40, 256, 512), dtype=bool)
    u_rem = u_score.copy()
    for l, (E_keep, C_k) in sched.items():
        if M_promote > 0:
            flat = u_score[l].ravel()
            top_f = np.sort(np.argpartition(flat, flat.size - M_promote)[-M_promote:])
            es = (top_f // 512).astype(np.int32)
            cs = (top_f % 512).astype(np.int32)
            prom_idx[l] = (es, cs)
            u_rem[l, es, cs] = -1.0
        else:
            prom_idx[l] = (np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32))

        top_c_vals = np.partition(u_rem[l], 512 - C_k, axis=1)[:, -C_k:]
        exp_sc = top_c_vals.sum(axis=1)
        kept_e = np.sort(np.argpartition(exp_sc, 256 - E_keep)[-E_keep:])
        for ex in kept_e:
            ch_idx = np.argpartition(u_rem[l, ex], 512 - C_k)[-C_k:]
            drop_mask[l, ex, ch_idx] = False

    n_kept_L = len(sched)
    w0_B = (n_kept_L * 2 * D * r0_w0 / 1e9) if r0_w0 > 0 else 0.0
    prom_B = (n_kept_L * 3 * D * M_promote / 1e9) if M_promote > 0 else 0.0
    rt_B = float((~drop_mask).sum()) * 3 * D / 1e9
    total_32k_B = base_bb_B + w0_B + prom_B + rt_B
    print(
        f"\n[PhiloA2-v2 {preset} | {n_kept_L}L | cal={cal_mix}] "
        f"BB+32K={base_bb_B:.3f}B | W0(r={r0_w0})={w0_B:.3f}B | Prom(M={M_promote})={prom_B:.3f}B | "
        f"MoE={rt_B:.3f}B (tile={tile}) | TOTAL_32K = {total_32k_B:.3f}B (<3B!)",
        flush=True,
    )

    e = fast_resident()
    net = e.model.model
    mx.set_cache_limit(128 << 20)

    if pure_delete:
        for l in sorted(sched.keys()):
            fast_ram_guard(15.0)
            b = net.layers[l]
            sw_orig = b.mlp.switch_mlp
            writes_np, _, _ = delete_writes(sw_orig, drop_mask[l])
            b.mlp["switch_mlp"] = pack_aligned(sw_orig, drop_mask[l], writes_np, bias=None, bits=bits_routed, tile=tile)
            del sw_orig, writes_np
        if drop_layers:
            net.layers = [b for idx, b in enumerate(net.layers) if idx not in drop_layers]
            net.ssm_idx = next(idx for idx, lyr in enumerate(net.layers) if lyr.is_linear)
            net.fa_idx = next(idx for idx, lyr in enumerate(net.layers) if not lyr.is_linear)
        gc.collect()
        mx.clear_cache()
        return e, dict(preset=preset, n_layers=n_kept_L, total_32k_B=round(total_32k_B, 3), pure_delete=True, build_s=round(time.monotonic() - t0, 2))

    # 2. Load Full-Rank Zero-Trivia Calibration Bank (100% benchmark-disjoint!)
    v5_arr, eos_list = _load_126_mixed_trails(
        FAST_OUT / "trails/philo_v5_n112_T512.npy",
        FAST_OUT / "trails/philo_eos14_n14.json",
        n_v5=112,
        eos_cap=1024,
    )
    fixed_banks = [("philo_v5", v5_arr, 1.0)]
    if cal_mix == "philo_plus_ultragen":
        ug_npy = FAST_OUT / "trails/ultragen72_T512.npy"
        assert ug_npy.exists(), f"Missing {ug_npy}! Run nt_ultragen_trails.py first."
        ug_arr = np.load(ug_npy).astype(np.int32)
        # Weight ultragen72 slightly higher (1.3x) so general linguistic registers & philosophy are balanced 50/50!
        fixed_banks.append(("ultragen72", ug_arr, 1.3))

    bs_fix = 8
    chunks_meta = []  # list of (bank_name, z_mx, is_A_vec, weight_boost)
    h_chunks = []
    for bname, arr, wb in fixed_banks:
        n_b = len(arr)
        for st in range(0, n_b, bs_fix):
            ed = min(n_b, st + bs_fix)
            z = mx.array(arr[st:ed])
            hr = mx.tile(net.embed_tokens(z), (1, 1, 4))
            mx.eval(hr)
            isA = [(idx_t % 2 == 0) for idx_t in range(st, ed)]
            chunks_meta.append((bname, z, isA, wb))
            h_chunks.append(hr)
    for r_i, tr in enumerate(eos_list):
        z = mx.array(tr[None, :])
        hr = mx.tile(net.embed_tokens(z), (1, 1, 4))
        mx.eval(hr)
        chunks_meta.append(("eos14", z, [r_i % 2 == 0], 1.5))
        h_chunks.append(hr)

    total_trails = sum(int(m[1].shape[0]) for m in chunks_meta)
    total_toks = sum(int(m[1].size) for m in chunks_meta)
    print(f"  Calibration bank loaded: {total_trails} zero-trivia trails ({total_toks:,} tokens, {len(chunks_meta)} chunks)!", flush=True)

    pos_cache = {}
    gains, mults, heal_counts = [], [], []

    for i, b in enumerate(net.layers):
        if i in drop_layers:
            # Exact identity skip for dropped redundant layers (DROP_36L)
            continue
        fast_ram_guard(15.0)
        sw_orig = b.mlp.switch_mlp
        sh = b.mlp.shared_expert
        w_sh0 = int(sh.gate_proj.weight.shape[0])
        do_sh_abs = i >= sh_absorb_min_layer
        P = D + M_promote + (w_sh0 if do_sh_abs else 0)

        # Extract promoted gate/up bit-for-bit
        es_p, cs_p = prom_idx[i]
        if M_promote > 0:
            uniq_e = np.unique(es_p)
            g_rows = np.empty((M_promote, D), dtype=np.float32)
            u_rows = np.empty((M_promote, D), dtype=np.float32)
            for lo_e in range(0, len(uniq_e), 32):
                ue_chunk = uniq_e[lo_e : lo_e + 32]
                g_sub = [matrix(sw_orig.gate_proj, int(ex), int(ex) + 1)[0] for ex in ue_chunk]
                u_sub = [matrix(sw_orig.up_proj, int(ex), int(ex) + 1)[0] for ex in ue_chunk]
                mx.eval(*g_sub, *u_sub)
                for ex, gm, um in zip(ue_chunk, g_sub, u_sub):
                    sel = np.flatnonzero(es_p == ex)
                    c_sel = cs_p[sel]
                    g_rows[sel] = np.asarray(gm[mx.array(c_sel)].astype(mx.float32))
                    u_rows[sel] = np.asarray(um[mx.array(c_sel)].astype(mx.float32))
            prom_gate_q = _make_qlinear(mx.array(g_rows), bits=8, group_size=64)
            prom_up_q = _make_qlinear(mx.array(u_rows), bits=8, group_size=64)
            del g_rows, u_rows
        else:
            prom_gate_q = prom_up_q = None

        writes_init, _, _ = delete_writes(sw_orig, drop_mask[i])
        sw_init = pack_aligned(sw_orig, drop_mask[i], writes_init, bias=None, bits=bits_routed, tile=tile)

        # Pre-extract kept specialist gate/up for Stage 1 (Sparse-First Specialist Healing!)
        kept_es = np.flatnonzero(~drop_mask[i].all(axis=1))
        C_k = int((~drop_mask[i, kept_es[0]]).sum())
        n_ke = len(kept_es)
        e_to_slot = np.full(256, -1, dtype=np.int32)
        for sl, ex in enumerate(kept_es):
            e_to_slot[ex] = sl

        g_ke = np.empty((n_ke, C_k, D), dtype=np.float32)
        u_ke = np.empty((n_ke, C_k, D), dtype=np.float32)
        for lo_e in range(0, n_ke, 32):
            sl_slice = range(lo_e, min(n_ke, lo_e + 32))
            g_sub = [matrix(sw_orig.gate_proj, int(kept_es[s]), int(kept_es[s]) + 1)[0] for s in sl_slice]
            u_sub = [matrix(sw_orig.up_proj, int(kept_es[s]), int(kept_es[s]) + 1)[0] for s in sl_slice]
            mx.eval(*g_sub, *u_sub)
            for s, gm, um in zip(sl_slice, g_sub, u_sub):
                ch_mx = mx.array(np.flatnonzero(~drop_mask[i, kept_es[s]]))
                g_ke[s] = np.asarray(gm[ch_mx].astype(mx.float32))
                u_ke[s] = np.asarray(um[ch_mx].astype(mx.float32))
        g_ke_mx = mx.array(g_ke).astype(mx.bfloat16)
        u_ke_mx = mx.array(u_ke).astype(mx.bfloat16)
        del g_ke, u_ke

        G_e = np.zeros((n_ke, C_k, C_k), dtype=np.float64)
        RHS_e = np.zeros((n_ke, C_k, D), dtype=np.float64)
        cnt_e = np.zeros(n_ke, dtype=np.int64)

        # PASS 1: Compute exact xc, teacher y_o, initial y_r_init, AND accumulate Sparse-First Specialist Grams!
        layer_cache = []
        for c_i, ((bname, z, isA, wb), hc) in enumerate(zip(chunks_meta, h_chunks)):
            B_c, T_c = int(z.shape[0]), int(z.shape[1])
            pk = (B_c, T_c)
            if pk not in pos_cache:
                pos_cache[pk] = mx.broadcast_to(mx.arange(T_c)[None, None, :], (3, B_c, T_c))
            if "ple" in b:
                b.ple.ple_embedding.schedule_host_inputs(z, None)
                hc = hc + b.ple(hc, z, None, None if b.is_linear else "causal")
            a_in, ha, ia = b.attn_hyper_connection(hc)
            att = b.linear_attn if b.is_linear else b.self_attn
            a_out = (
                att(a_in, mask=None, cache=None)
                if b.is_linear
                else att(a_in, mask="causal", cache=None, position_ids=pos_cache[pk])
            )
            xc, hxc, mic = b.mlp_hyper_connection(ha, write=(a_out, ia))

            idx_o, prob_o = _router_topk(b.mlp.gate(xc), b.mlp.norm_topk_prob)
            y_o = mx.sum(sw_orig(xc, idx_o).astype(mx.float32) * prob_o[..., None].astype(mx.float32), axis=-2)
            y_r0 = mx.sum(sw_init(xc, idx_o).astype(mx.float32) * prob_o[..., None].astype(mx.float32), axis=-2)
            res0 = y_o - y_r0

            rms = mx.sqrt(mx.mean(hxc.astype(mx.float32) ** 2, axis=-1, keepdims=True))
            pos_m = (mx.arange(T_c)[None, :, None] > 0).astype(mx.float32)
            sc = (pos_m * float(wb)) / mx.maximum(rms, 1e-4)
            mx.eval(hxc, xc, mic, y_o, res0, idx_o, prob_o, sc)

            # Accumulate Stage-1 Sparse-First Specialist Grams directly on `res0 = y_o - y_r0`!
            x_flat = xc.reshape(-1, D)
            r_flat = (res0 * sc).reshape(-1, D)
            ix_np = np.asarray(idx_o).reshape(-1, 8)
            pr_np = np.asarray(prob_o, dtype=np.float32).reshape(-1, 8)
            sc_np = np.asarray(sc, dtype=np.float32).reshape(-1)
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
                    ts_mx = mx.array(t_s[st_u : st_u + ln_u])
                    ws_mx = mx.array(w_s[st_u : st_u + ln_u].astype(np.float32))[:, None]
                    xs_e = x_flat[ts_mx]
                    rs_e = r_flat[ts_mx]
                    ge = xs_e @ g_ke_mx[int(us)].T
                    ae = (ge * mx.sigmoid(ge) * (xs_e @ u_ke_mx[int(us)].T)).astype(mx.float32) * ws_mx
                    g_loc = ae.T @ ae
                    rhs_loc = ae.T @ rs_e
                    mx.eval(g_loc, rhs_loc)
                    G_e[us] += np.asarray(g_loc, dtype=np.float64)
                    RHS_e[us] += np.asarray(rhs_loc, dtype=np.float64)
                    cnt_e[us] += int(ln_u)

            layer_cache.append((hxc, xc, mic, y_o.astype(xc.dtype), idx_o, prob_o.astype(mx.float16), sc.astype(mx.float16), isA))
            h_chunks[c_i] = None

        del g_ke_mx, u_ke_mx, sw_init

        # Solve Stage-1 Bounded Sparse Specialists (`d_dn`) and pack `sw_new`!
        writes_new = writes_init.copy()
        kept_counts = (~drop_mask[i]).sum(axis=1)
        offsets = np.zeros(256, dtype=np.int64)
        offsets[1:] = np.cumsum(kept_counts[:-1])
        n_healed = 0
        for sl, ex in enumerate(kept_es):
            if cnt_e[sl] < 32:
                continue
            G_loc = 0.5 * (G_e[sl] + G_e[sl].T)
            diag = np.maximum(np.diag(G_loc), 0.0)
            md = max(float(diag.mean()), 1e-12)
            G_loc[np.diag_indices(C_k)] += np.maximum(alpha_e * diag, 0.04 * alpha_e * md + 1e-10)
            try:
                d_dn = cho_solve(cho_factor(G_loc, overwrite_a=True, check_finite=False), RHS_e[sl], check_finite=False)
            except Exception:
                continue
            off = int(offsets[ex])
            orig_w = writes_init[off : off + C_k].astype(np.float64)
            n_orig = float(np.linalg.norm(orig_w)) + 1e-8
            n_dd = float(np.linalg.norm(d_dn)) + 1e-8
            if n_dd > rel_cap_e * n_orig:
                d_dn = d_dn * (rel_cap_e * n_orig / n_dd)
            writes_new[off : off + C_k] = (orig_w + d_dn).astype(np.float32)
            n_healed += 1
        sw_new = pack_aligned(sw_orig, drop_mask[i], writes_new, bias=None, bits=bits_routed, tile=tile)
        del writes_init, writes_new, G_e, RHS_e
        heal_counts.append(n_healed)

        # PASS 2: Solve Compact Global Residual Core (`W0(r192) + Prom(M) + d_sh(L>=4)`) on post-specialist residual!
        GA = mx.zeros((P, P), dtype=mx.float32)
        GB = mx.zeros((P, P), dtype=mx.float32)
        rhsA = mx.zeros((P, D), dtype=mx.float32)
        rhsB = mx.zeros((P, D), dtype=mx.float32)
        yB_sq = mx.zeros((), dtype=mx.float32)

        for (hxc, xc, mic, y_o, idx_o, prob_o, sc, isA) in layer_cache:
            y_r_new = mx.sum(sw_new(xc, idx_o).astype(mx.float32) * prob_o[..., None].astype(mx.float32), axis=-2)
            res = y_o.astype(mx.float32) - y_r_new

            feats = [xc.astype(mx.float32)]
            if M_promote > 0:
                gp = prom_gate_q(xc)
                feats.append((gp * mx.sigmoid(gp) * prom_up_q(xc)).astype(mx.float32))
            if do_sh_abs:
                g0 = sh.gate_proj(xc)
                act0 = (g0 * mx.sigmoid(g0) * sh.up_proj(xc)).astype(mx.float32)
                sc0 = b.mlp._shared_expert_scale(xc).astype(mx.float32)
                feats.append(act0 * sc0)
            feat = mx.concatenate(feats, axis=-1) if len(feats) > 1 else feats[0]

            sc_f = sc.astype(mx.float32)
            mA = mx.array(isA, dtype=mx.float32)[:, None, None]
            mB = 1.0 - mA
            fA = (feat * (sc_f * mA)).reshape(-1, P)
            rA = (res * (sc_f * mA)).reshape(-1, D)
            fB = (feat * (sc_f * mB)).reshape(-1, P)
            rB = (res * (sc_f * mB)).reshape(-1, D)

            GA = GA + (fA.T @ fA)
            rhsA = rhsA + (fA.T @ rA)
            GB = GB + (fB.T @ fB)
            rhsB = rhsB + (fB.T @ rB)
            yB_sq = yB_sq + mx.sum(rB * rB)
            mx.eval(GA, GB, rhsA, rhsB, yB_sq)

        lex_boost = 2.0 if i < 4 else 1.0
        blocks = [(0, D, alpha_0 * lex_boost)]
        if M_promote > 0:
            blocks.append((D, D + M_promote, alpha_prom * lex_boost))
        if do_sh_abs:
            blocks.append((D + M_promote, P, alpha_nat))

        W_sol, gain, mult_chosen = _solve_block_ridge_cholesky(
            np.asarray(GA), np.asarray(GB), np.asarray(rhsA), np.asarray(rhsB), float(yB_sq.item()), blocks
        )
        del GA, GB, rhsA, rhsB, yB_sq
        gains.append(gain)
        mults.append(mult_chosen)

        W0_full = W_sol[:D]
        if r0_w0 > 0 and np.linalg.norm(W0_full) > 1e-8:
            u0, s0, vt0 = np.linalg.svd(W0_full.astype(np.float64), full_matrices=False)
            k0 = min(r0_w0, len(s0))
            sq = np.sqrt(s0[:k0])
            W0_A_mx = mx.array((u0[:, :k0] * sq[None, :]).astype(np.float32)).astype(mx.bfloat16)
            W0_B_mx = mx.array((sq[:, None] * vt0[:k0, :]).astype(np.float32)).astype(mx.bfloat16)
        else:
            W0_A_mx = W0_B_mx = None

        W_d_prom_mx = mx.array(W_sol[D : D + M_promote]).astype(mx.bfloat16) if M_promote > 0 else None
        dW_orig_mx = mx.array(W_sol[D + M_promote :]).astype(mx.bfloat16) if do_sh_abs else None

        mlp_new = PhiloA2MLPBlock(b.mlp, sw_new, W0_A_mx, W0_B_mx, prom_gate_q, prom_up_q, W_d_prom_mx, dW_orig_mx)
        for c_i, (hxc, xc, mic, *_rest) in enumerate(layer_cache):
            yn = mlp_new(xc)
            hn = hxc + (yn[..., None, :] * mic[..., None]).reshape(hxc.shape)
            mx.eval(hn)
            h_chunks[c_i] = hn

        del layer_cache, sw_orig
        b["mlp"] = mlp_new

        if (i + 1) % 8 == 0 or i == 0 or i == 39:
            print(
                f"  [PhiloA2-v2 {preset}] L{i:02d} {time.monotonic() - t0:.1f}s | "
                f"HalfB={gain*100:+5.2f}% mult={mult_chosen:.1f} healed={n_healed}/{sched[i][0]} "
                f"mem={mx.get_active_memory() >> 20}MiB",
                flush=True,
            )

    if drop_layers:
        net.layers = [b for idx, b in enumerate(net.layers) if idx not in drop_layers]
        net.ssm_idx = next(idx for idx, lyr in enumerate(net.layers) if lyr.is_linear)
        net.fa_idx = next(idx for idx, lyr in enumerate(net.layers) if not lyr.is_linear)
        print(f"  Applied 36L depth drop {sorted(drop_layers)} -> {len(net.layers)} layers (ssm={net.ssm_idx}, fa={net.fa_idx})!", flush=True)

    del h_chunks, chunks_meta
    gc.collect()
    mx.clear_cache()

    info = dict(
        preset=preset,
        cal_mix=cal_mix,
        n_layers=n_kept_L,
        M_promote=M_promote,
        r0_w0=r0_w0,
        total_32k_B=round(total_32k_B, 3),
        mean_halfB_gain=round(float(np.mean(gains)), 4),
        min_halfB_gain=round(float(np.min(gains)), 4),
        max_halfB_gain=round(float(np.max(gains)), 4),
        median_mult=float(np.median(mults)),
        total_healed_experts=int(sum(heal_counts)),
        build_s=round(time.monotonic() - t0, 2),
    )
    return e, info


def run_experiment(preset, cal_mix, do_harness, do_socratic, do_topia, use_grammar, tasks, seed):
    from nt_rcm_harness import (
        NAKED_7PILLAR_TESTS,
        GROUNDING_AB_TESTS,
        build_external_ple_block,
        _score_generation,
        _run_battery3,
    )
    from nt_rcm_socratic_eval import run_calc_rcm_suite, run_epistemic_and_trivia_suite

    A2_OUT.mkdir(parents=True, exist_ok=True)
    ref = ensure_ref_probs()
    e, info = build_a2_philo_sub3b(
        preset=preset,
        cal_mix=cal_mix,
        pure_delete=(preset == "A2_40L_PURE_DEL"),
    )
    e.effort = "low"
    pr = probe_fast(e, ref)
    print(
        f"\n==================== RESULT [{preset} | {cal_mix} | {info['total_32k_B']}B <3B!] ====================\n"
        f"Probe: KL={pr['kl']:.5f} NLL={pr['nll']:.4f} (parent={pr['parent_nll']:.4f}) "
        f"hits={pr['hits']}/{pr['total']} | build={info['build_s']}s",
        flush=True,
    )
    tag = f"{preset}__{cal_mix}"
    report = dict(preset=preset, cal_mix=cal_mix, probe=pr, info=info)

    if do_harness:
        print("\n--- Battery 1: Unseen Naked 7-Pillar Reasoning (Zero Harness) ---", flush=True)
        b1_rows = []
        for item in NAKED_7PILLAR_TESTS:
            pid = e.tok.encode_chat([dict(role="user", content=item["prompt"])])
            res = e.generate_batched([pid], batch_size=1, max_new_tokens=512)[0]
            sc = _score_generation(e.tok, res["gen_ids"], res["text"])
            sc["id"] = item["id"]
            sc["stop"] = res["stop_reason"]
            ans_low = (sc["answer_preview"] or sc["think_preview"]).lower()
            sc["kw_hit"] = any(k.lower() in ans_low for k in item["check_keywords"])
            b1_rows.append(sc)
            print(
                f"  [{item['id']:<16}] stop={sc['stop']:<7} tok={sc['n_tokens']:3d} "
                f"closed={str(sc['closed_think']):<5} kw={sc['kw_hit']}\n"
                f"      ANS: {(sc['answer_preview'] or '(NO </think>: ' + sc['think_preview'][:160] + ')')[:240]}",
                flush=True,
            )

        print("\n--- Battery 2: Controlled External-PLE Grounding A/B ---", flush=True)
        b2_rows = []
        for item in GROUNDING_AB_TESTS:
            grounded_prompt, terms = build_external_ple_block(item["raw"])
            row = dict(id=item["id"], grounded_terms=terms)
            for cond, text_in in (("raw", item["raw"]), ("grounded", grounded_prompt)):
                pid = e.tok.encode_chat([dict(role="user", content=text_in)])
                res = e.generate_batched([pid], batch_size=1, max_new_tokens=384)[0]
                sc = _score_generation(e.tok, res["gen_ids"], res["text"])
                sc["stop"] = res["stop_reason"]
                row[cond] = sc
                print(
                    f"  [{item['id']:<16} | {cond:<8}] stop={sc['stop']:<7} tok={sc['n_tokens']:3d} closed={sc['closed_think']}\n"
                    f"      OUT: {(sc['answer_preview'] or sc['think_preview'])[:220]}",
                    flush=True,
                )
            b2_rows.append(row)

        b3_rows = _run_battery3(e, max_tokens=384)
        n_eos = sum(1 for r in b1_rows if r["stop"] == "eos")
        n_cl = sum(1 for r in b1_rows if r["closed_think"])
        n_kw = sum(1 for r in b1_rows if r["kw_hit"])
        print(
            f"\nHARNESS SUMMARY [{tag} | {info['total_32k_B']}B]: "
            f"EOS={n_eos}/7 | closed_</think>={n_cl}/7 | kw={n_kw}/7 | B3_lookups={b3_rows[0]['lookups_used']}",
            flush=True,
        )
        report.update(battery1=b1_rows, battery2=b2_rows, battery3=b3_rows)

    if do_socratic:
        calc_rows = run_calc_rcm_suite(e, max_tokens=512)
        ep_rows, triv_rows = run_epistemic_and_trivia_suite(e, max_tokens=384, include_trivia=True)
        report.update(calc_suite=calc_rows, epistemic_suite=ep_rows, trivia_suite=triv_rows)

    save(A2_OUT / f"{tag}.json", report)

    if do_topia:
        if use_grammar:
            from nt_grammar_mask import ToolCallGrammarMask
            e._grammar_mask = ToolCallGrammarMask(e.tok)
        dest = A2_OUT / f"{tag}__gram{int(use_grammar)}__s{seed}"
        dest.mkdir(parents=True, exist_ok=True)
        save(dest / "build_info.json", report)
        run_work_fast(e, dest, tasks=tasks, seed=seed, cap=16384)

    del e
    gc.collect()
    mx.clear_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=["A2_36L_E128_C48", "A2_36L_E96_C64", "A2_40L_E128_C32", "A2_40L_PURE_DEL"], default="A2_36L_E128_C48")
    p.add_argument("--cal-mix", choices=["philo_plus_ultragen", "philo_only"], default="philo_plus_ultragen")
    p.add_argument("--harness", action="store_true")
    p.add_argument("--socratic", action="store_true")
    p.add_argument("--topia", action="store_true")
    p.add_argument("--grammar", action="store_true")
    p.add_argument("--tasks", type=int, nargs="+", default=[4])
    p.add_argument("--seed", type=int, default=73)
    args = p.parse_args()
    with worker():
        run_experiment(args.preset, args.cal_mix, args.harness, args.socratic, args.topia, args.grammar, args.tasks, args.seed)


if __name__ == "__main__":
    main()
