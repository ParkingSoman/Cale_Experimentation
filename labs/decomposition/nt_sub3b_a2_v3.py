"""7-Pillar Philosophical Full-256 A2 Architecture v3 (<3.00B Standalone, 0 SGD, 0 Trivia).

Combines all 4 empirical breakthroughs from our controlled ablations:
  1. **Zero Layer-Drop 40L Backbone (`KL_parent = 0.000`, `NLL_parent = 0.8432`):**
     Eliminates the `+0.233` KL / `+0.280` NLL cliff caused by dropping `{3, 16, 24, 30}`.
  2. **On-the-Fly Blended 7-Pillar Causal + Full-Rank Zero-Trivia Energy Selection:**
     Combines our 7-Pillar Philosophical Dye (`nt_philo5 + nt_philo_eos14 + boundary_eos14`)
     with exact on-policy L2 output energy (`sqrt(E[a^2]) * ||D||`) measured across all 198
     zero-trivia trails (`112 philo_v5 + 14 philo_eos14 + 72 ultragen72`) — jumping unseen
     routing-mass coverage from ~75% -> ~89% with ZERO trivia or benchmark leakage!
  3. **Sparse-First 2-Stage Conservation with Unclamped Full-Rank Ridge (`mult in 0.05..3.0`):**
     - Stage 1: Heals all `E_keep` routed specialists (`d_dn`) inside untouched frozen top-8 routing.
     - Stage 2: Solves compact `W0(r192) + M=256 Promoted + d_sh(L>=4)` on post-specialist residual
       across all 198 full-rank trails (108K tokens) with lexical protection on `L00-L03`.
  4. **Unclipped Thinking Runway (`max_new_tokens = 1536`):**
     Lets the `<3B` Caveman Genius RCM finish deep multi-step proofs naturally to `</think>` + `EOS`.

Exact <3.00B Standalone Parameter Count (40L, 32K Core-BPE, 0% Backbone SVD Loss):
  - Untouched 40L BB + 32K vocab + 512 shared_expert: 1.964B
  - W0 (rank 192):                                    0.031B
  - Promoted universal 7-pillar core (M=256):         0.063B
  - Full-256 Specialist MoE (tile=32, max_tiles=1):   0.901B  (128/112/112/88 x 32)
  - TOTAL 32K STANDALONE:                             2.959B  (< 3.000B!)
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


class PhiloA2MLPBlock(nn.Module):
    """Exact Full-256 Routed A2 Block: untouched router + PackedAlignedV2 + W0(r192) + M-promoted + shared_expert."""

    def __init__(
        self, orig_mlp, sw_new, W0_A, W0_B, prom_gate_q, prom_up_q, W_d_prom, dW_orig,
        dead_expert_mask=None, dW_up_orig=None,
    ):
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
        self.dead_expert_mask = dead_expert_mask
        self.dW_up_orig = dW_up_orig

    def _shared_expert_scale(self, x):
        return mx.sigmoid(self.shared_expert_gate(x))

    def __call__(self, x):
        logits = self.gate(x)
        if self.dead_expert_mask is not None:
            logits = mx.where(self.dead_expert_mask, -1e9, logits.astype(mx.float32))
        gates = mx.softmax(logits, axis=-1, precise=True)
        inds = mx.argpartition(gates, kth=-self.top_k, axis=-1)[..., -self.top_k :]
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if self.norm_topk_prob:
            scores = scores / scores.sum(axis=-1, keepdims=True)
        y = (self.switch_mlp(x, inds) * scores[..., None]).sum(axis=-2)

        sh = self.shared_expert
        sc0 = self._shared_expert_scale(x)
        if self.dW_orig is not None or self.dW_up_orig is not None:
            g0 = sh.gate_proj(x)
            u0 = sh.up_proj(x)
            if self.dW_up_orig is not None:
                u0 = u0 + x @ self.dW_up_orig
            act0 = g0 * mx.sigmoid(g0) * u0
            y_sh = sh.down_proj(act0)
            if self.dW_orig is not None:
                y_sh = y_sh + act0 @ self.dW_orig
            y = y + y_sh * sc0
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
    sched = {}
    if preset == "A2_40L_LEXSHIELD_299B":
        # Layer-Aware Component Separation (<3.000B standalone 32K, 0% BB SVD, 0 layer drop!):
        #   - L00-L03 Lexical Shield: 224 x 48 (~98% token coverage!), ZERO dense W0/Prom/d_sh distortion!
        #   - L04-L19 Reasoning Heart: 128 x 32 (~90% mass coverage) + W0(r192) + Prom(128) + d_sh + d_dn
        #   - L20-L25 Synthesis:        96 x 32 + W0(r192) + Prom(128) + d_sh + d_dn
        #   - L27,28,31,35,39 Exits:    96 x 32 + W0(r192) + Prom(128) + d_sh + d_dn
        #   - Remaining 9 late layers:  56 x 32 + W0(r192) + Prom(128) + d_sh + d_dn
        # Exact 32K Total = 1.9640 + 0.0283 (W0 on 36L) + 0.0283 (Prom on 36L) + 0.9736 (MoE) = 2.994B!
        for L in range(40):
            if L <= 3:
                sched[L] = (224, 48)
            elif L <= 19:
                sched[L] = (128, 32)
            elif L <= 25 or L in (27, 28, 31, 35, 39):
                sched[L] = (96, 32)
            else:
                sched[L] = (56, 32)
        return sched, 128, 192, 1.964, 32, 4
    if preset == "A2_40L_BLENDED_E128_C32":
        for L in range(40):
            if L <= 19:
                sched[L] = (128, 32)
            elif L <= 25:
                sched[L] = (112, 32)
            elif L in (27, 28, 31, 35, 39):
                sched[L] = (112, 32)
            else:
                sched[L] = (88, 32)
        return sched, 256, 192, 1.964, 32, 0
    if preset == "A2_40L_BLENDED_E160_C24":
        for L in range(40):
            if L <= 19:
                sched[L] = (160, 24)
            elif L <= 25:
                sched[L] = (144, 24)
            elif L in (27, 28, 31, 35, 39):
                sched[L] = (144, 24)
            else:
                sched[L] = (112, 24)
        return sched, 256, 192, 1.964, 32, 0
    raise ValueError(preset)


def _solve_block_ridge_cholesky(GA, GB, rhsA, rhsB, yB_sq, block_alphas, mult_grid=(0.4, 0.8, 1.5, 3.0)):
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
            reg[s:e] = np.maximum((a * mult) * d_sub, (0.02 * a * mult) * md + 1e-10)
        return reg

    best_mult, best_eB = 1.0, float("inf")
    for mult in mult_grid:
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


def _compute_layer_onpol_energy(sw_orig, layer_pass1_items):
    """Compute exact routed L2 output energy `sqrt(E[(p * a)^2]) * ||D||_2` for all (256, 512)
    channels directly from the live 198-trail activations at this layer (~1.5s/layer!).
    """
    act_sq = np.zeros((256, 512), dtype=np.float64)
    # Process in blocks of 32 experts so GPU RAM stays < 256 MiB!
    # First gather all token indices per expert across chunks
    # Store compact per-chunk (x_flat, ix_np, pw_np)
    chunk_data = []
    for (hxc, xc, mic, y_o, idx_o, prob_o, sc, isA) in layer_pass1_items:
        x_flat = xc.reshape(-1, D)
        ix_np = np.asarray(idx_o).reshape(-1, 8)
        pw_np = np.asarray(prob_o, dtype=np.float32).reshape(-1, 8) * np.asarray(sc, dtype=np.float32).reshape(-1, 1)
        chunk_data.append((x_flat, ix_np, pw_np))

    for lo_e in range(0, 256, 32):
        hi_e = min(256, lo_e + 32)
        # Dequantize gate, up, down for experts lo_e..hi_e once
        g_blk = matrix(sw_orig.gate_proj, lo_e, hi_e)  # (32, 512, D)
        u_blk = matrix(sw_orig.up_proj, lo_e, hi_e)
        d_blk = matrix(sw_orig.down_proj, lo_e, hi_e)  # (32, D, 512) or (32, 512, D)? Check shape!
        # In MLX SwitchLinear, down_proj weight has shape (E, D, 512) -> norm over axis=1 gives (32, 512)
        d_axis = 1 if d_blk.shape[1] == D else 2
        dn_norm_sq = mx.sum(d_blk.astype(mx.float32) ** 2, axis=d_axis)  # (32, 512)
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
        del g_blk, u_blk, d_blk, dn_norm_sq
    return act_sq.astype(np.float32)


def build_a2_philo_v3(
    *,
    preset="A2_40L_BLENDED_E128_C32",
    sh_absorb_min_layer=4,
    alpha_0=0.8,
    alpha_prom=0.8,
    alpha_nat=1.0,
    alpha_e=0.8,
    rel_cap_e=0.50,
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
        u_philo = 1.0 - (1.0 - u_fused) * np.power(np.maximum(1.0 - R_b**2, 1e-30), 0.12)
    else:
        u_philo = u_fused

    sched, M_promote_cfg, r0_w0_cfg, base_bb_B, tile, dense_min_layer = _preset_spec(preset)
    n_dense_L = sum(1 for L in range(40) if L >= dense_min_layer)
    tot_ch = sum(e_k * c_k for e_k, c_k in sched.values())
    w0_B = n_dense_L * 2 * D * r0_w0_cfg / 1e9
    prom_B = n_dense_L * 3 * D * M_promote_cfg / 1e9
    rt_B = tot_ch * 3 * D / 1e9
    total_32k_B = base_bb_B + w0_B + prom_B + rt_B
    print(
        f"\n[PhiloA2-v3 {preset} | 40L ZERO-DROP! dense_min_L={dense_min_layer}] "
        f"BB+32K={base_bb_B:.3f}B | W0(r={r0_w0_cfg}x{n_dense_L}L)={w0_B:.3f}B | "
        f"Prom(M={M_promote_cfg}x{n_dense_L}L)={prom_B:.3f}B | "
        f"MoE={rt_B:.3f}B (tile={tile}) | TOTAL_32K = {total_32k_B:.3f}B (<3B!)",
        flush=True,
    )

    e = fast_resident()
    net = e.model.model
    mx.set_cache_limit(128 << 20)

    # Load all 198 zero-trivia trails (112 philo_v5 + 14 philo_eos14 + 72 ultragen72)
    v5_arr, eos_list = _load_126_mixed_trails(
        FAST_OUT / "trails/philo_v5_n112_T512.npy",
        FAST_OUT / "trails/philo_eos14_n14.json",
        n_v5=112,
        eos_cap=1024,
    )
    ug_arr = np.load(FAST_OUT / "trails/ultragen72_T512.npy").astype(np.int32)

    bs_fix = 8
    chunks_meta, h_chunks = [], []
    for bname, arr, wb in (("philo_v5", v5_arr, 1.0), ("ultragen72", ug_arr, 1.3)):
        for st in range(0, len(arr), bs_fix):
            ed = min(len(arr), st + bs_fix)
            z = mx.array(arr[st:ed])
            hr = mx.tile(net.embed_tokens(z), (1, 1, 4))
            mx.eval(hr)
            chunks_meta.append((bname, z, [(idx_t % 2 == 0) for idx_t in range(st, ed)], wb))
            h_chunks.append(hr)
    for r_i, tr in enumerate(eos_list):
        z = mx.array(tr[None, :])
        hr = mx.tile(net.embed_tokens(z), (1, 1, 4))
        mx.eval(hr)
        chunks_meta.append(("eos14", z, [r_i % 2 == 0], 1.5))
        h_chunks.append(hr)

    print(
        f"  Calibration bank: {sum(int(m[1].shape[0]) for m in chunks_meta)} zero-trivia trails "
        f"({sum(int(m[1].size) for m in chunks_meta):,} tokens, {len(chunks_meta)} chunks)!",
        flush=True,
    )

    pos_cache = {}
    gains, mults, heal_counts, cov_list, ckpt_layers = [], [], [], [], []

    for i, b in enumerate(net.layers):
        fast_ram_guard(15.0)
        sw_orig = b.mlp.switch_mlp
        sh = b.mlp.shared_expert
        w_sh0 = int(sh.gate_proj.weight.shape[0])
        do_dense = i >= dense_min_layer
        M_promote = M_promote_cfg if do_dense else 0
        r0_w0 = r0_w0_cfg if do_dense else 0
        do_sh_abs = do_dense and (i >= sh_absorb_min_layer)
        P = (D if r0_w0 > 0 else 0) + M_promote + (w_sh0 if do_sh_abs else 0)
        E_keep, C_k = sched[i]

        # PASS 1: Compute live xc, teacher y_o, idx_o, prob_o on all 198 trails
        layer_cache = []
        mass_e = np.zeros(256, dtype=np.float64)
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

            rms = mx.sqrt(mx.mean(hxc.astype(mx.float32) ** 2, axis=-1, keepdims=True))
            pos_m = (mx.arange(T_c)[None, :, None] > 0).astype(mx.float32)
            sc = (pos_m * float(wb)) / mx.maximum(rms, 1e-4)
            mx.eval(hxc, xc, mic, y_o, idx_o, prob_o, sc)

            ix_np = np.asarray(idx_o).reshape(-1)
            pw_np = np.asarray(prob_o, dtype=np.float32).reshape(-1)
            mass_e += np.bincount(ix_np, weights=pw_np, minlength=256)
            layer_cache.append((hxc, xc, mic, y_o.astype(xc.dtype), idx_o, prob_o.astype(mx.float16), sc.astype(mx.float16), isA))
            h_chunks[c_i] = None

        # ON-THE-FLY BLENDED SCORING:
        # Exact 198-trail L2 output energy `E_onpol` weighted by 7-Pillar Causal Dye `(0.5 + u_philo)`!
        # Preserves true linear energy magnitude (no sigmoid flattening!) while elevating 7-pillar paths!
        energy_ec = _compute_layer_onpol_energy(sw_orig, layer_cache)
        score_ec = energy_ec * (0.5 + u_philo[i].astype(np.float32))

        # Select M_promote universal 7-pillar neurons (highest blended energy!)
        score_rem = score_ec.copy()
        if M_promote > 0:
            flat = score_ec.ravel()
            top_f = np.sort(np.argpartition(flat, flat.size - M_promote)[-M_promote:])
            es_p = (top_f // 512).astype(np.int32)
            cs_p = (top_f % 512).astype(np.int32)
            score_rem[es_p, cs_p] = -1.0
        else:
            es_p = np.zeros(0, dtype=np.int32)
            cs_p = np.zeros(0, dtype=np.int32)

        # Select top E_keep experts by exact sum of top C_k blended-energy channels!
        top_c_vals = np.partition(score_rem, 512 - C_k, axis=1)[:, -C_k:]
        exp_sc = top_c_vals.sum(axis=1)
        kept_es = np.sort(np.argpartition(exp_sc, 256 - E_keep)[-E_keep:])
        drop_l = np.ones((256, 512), dtype=bool)
        for ex in kept_es:
            ch_idx = np.argpartition(score_rem[ex], 512 - C_k)[-C_k:]
            drop_l[ex, ch_idx] = False
        cov_l = float(mass_e[kept_es].sum() / max(mass_e.sum(), 1e-12))
        cov_list.append(cov_l)

        # Extract promoted gate/up bit-for-bit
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

        # STAGE 1: Sparse-First Specialist Healing (`d_dn`) inside exact untouched top-8 routing!
        writes_init, _, _ = delete_writes(sw_orig, drop_l)
        sw_init = pack_aligned(sw_orig, drop_l, writes_init, bias=None, bits=bits_routed, tile=tile)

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
                ch_mx = mx.array(np.flatnonzero(~drop_l[kept_es[s]]))
                g_ke[s] = np.asarray(gm[ch_mx].astype(mx.float32))
                u_ke[s] = np.asarray(um[ch_mx].astype(mx.float32))
        g_ke_mx = mx.array(g_ke).astype(mx.bfloat16)
        u_ke_mx = mx.array(u_ke).astype(mx.bfloat16)
        del g_ke, u_ke

        G_e = np.zeros((n_ke, C_k, C_k), dtype=np.float64)
        RHS_e = np.zeros((n_ke, C_k, D), dtype=np.float64)
        cnt_e = np.zeros(n_ke, dtype=np.int64)

        for (hxc, xc, mic, y_o, idx_o, prob_o, sc, isA) in layer_cache:
            y_r0 = mx.sum(sw_init(xc, idx_o).astype(mx.float32) * prob_o[..., None].astype(mx.float32), axis=-2)
            res0 = (y_o.astype(mx.float32) - y_r0) * sc.astype(mx.float32)
            mx.eval(res0)
            x_flat = xc.reshape(-1, D)
            r_flat = res0.reshape(-1, D)
            ix_np = np.asarray(idx_o).reshape(-1, 8)
            pr_np = np.asarray(prob_o, dtype=np.float32).reshape(-1, 8)
            sc_np = np.asarray(sc, dtype=np.float32).reshape(-1)
            slots = e_to_slot[ix_np]
            valid = slots >= 0
            if not valid.any():
                continue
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

        del g_ke_mx, u_ke_mx, sw_init
        writes_new = writes_init.copy()
        kept_counts = (~drop_l).sum(axis=1)
        offsets = np.zeros(256, dtype=np.int64)
        offsets[1:] = np.cumsum(kept_counts[:-1])
        n_healed = 0
        # Protect lexical L00-L03 with tighter specialist cap (0.30) & stronger ridge (1.2)
        loc_alpha_e = 1.2 if i < 4 else alpha_e
        loc_rel_cap = 0.30 if i < 4 else rel_cap_e
        for sl, ex in enumerate(kept_es):
            if cnt_e[sl] < 32:
                continue
            G_loc = 0.5 * (G_e[sl] + G_e[sl].T)
            diag = np.maximum(np.diag(G_loc), 0.0)
            md = max(float(diag.mean()), 1e-12)
            G_loc[np.diag_indices(C_k)] += np.maximum(loc_alpha_e * diag, 0.02 * loc_alpha_e * md + 1e-10)
            try:
                d_dn = cho_solve(cho_factor(G_loc, overwrite_a=True, check_finite=False), RHS_e[sl], check_finite=False)
            except Exception:
                continue
            off = int(offsets[ex])
            orig_w = writes_init[off : off + C_k].astype(np.float64)
            n_orig = float(np.linalg.norm(orig_w)) + 1e-8
            n_dd = float(np.linalg.norm(d_dn)) + 1e-8
            if n_dd > loc_rel_cap * n_orig:
                d_dn = d_dn * (loc_rel_cap * n_orig / n_dd)
            writes_new[off : off + C_k] = (orig_w + d_dn).astype(np.float32)
            n_healed += 1
        sw_new = pack_aligned(sw_orig, drop_l, writes_new, bias=None, bits=bits_routed, tile=tile)
        writes_save_np = writes_new.astype(np.float16)
        del writes_init, writes_new, G_e, RHS_e
        heal_counts.append(n_healed)

        # STAGE 2: Compact Global Residual Core (`W0(r192) + Prom + d_sh`) ONLY on L >= dense_min_layer!
        if do_dense and P > 0:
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

            blocks = [(0, D, alpha_0)]
            if M_promote > 0:
                blocks.append((D, D + M_promote, alpha_prom))
            if do_sh_abs:
                blocks.append((D + M_promote, P, alpha_nat))

            W_sol, gain, mult_chosen = _solve_block_ridge_cholesky(
                np.asarray(GA), np.asarray(GB), np.asarray(rhsA), np.asarray(rhsB), float(yB_sq.item()), blocks
            )
            del GA, GB, rhsA, rhsB, yB_sq
            W0_full = W_sol[:D]
            u0, s0, vt0 = np.linalg.svd(W0_full.astype(np.float64), full_matrices=False)
            k0 = min(r0_w0, len(s0))
            sq = np.sqrt(s0[:k0])
            W0_A_np = (u0[:, :k0] * sq[None, :]).astype(np.float32)
            W0_B_np = (sq[:, None] * vt0[:k0, :]).astype(np.float32)
            W0_A_mx = mx.array(W0_A_np).astype(mx.bfloat16)
            W0_B_mx = mx.array(W0_B_np).astype(mx.bfloat16)
            W_d_prom_np = W_sol[D : D + M_promote] if M_promote > 0 else np.zeros((0, D), dtype=np.float32)
            W_d_prom_mx = mx.array(W_d_prom_np).astype(mx.bfloat16) if M_promote > 0 else None
            dW_orig_np = W_sol[D + M_promote :] if do_sh_abs else None
            dW_orig_mx = mx.array(dW_orig_np).astype(mx.bfloat16) if do_sh_abs else None
        else:
            gain, mult_chosen = 0.0, 0.0
            W0_A_np = np.zeros((D, 0), dtype=np.float32)
            W0_B_np = np.zeros((0, D), dtype=np.float32)
            W_d_prom_np = np.zeros((0, D), dtype=np.float32)
            dW_orig_np = None
            W0_A_mx = W0_B_mx = W_d_prom_mx = dW_orig_mx = None

        gains.append(gain)
        mults.append(mult_chosen)
        ckpt_layers.append(dict(
            drop_l=drop_l,
            writes_new=writes_save_np,
            es_p=es_p,
            cs_p=cs_p,
            W0_A=W0_A_np,
            W0_B=W0_B_np,
            W_d_prom=W_d_prom_np,
            dW_orig=dW_orig_np,
        ))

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
                f"  [PhiloA2-v3 {preset}] L{i:02d} {time.monotonic() - t0:.1f}s | "
                f"mass_cov={cov_l*100:4.1f}% HalfB={gain*100:+5.2f}% mult={mult_chosen:.2g} "
                f"healed={n_healed}/{E_keep} mem={mx.get_active_memory() >> 20}MiB",
                flush=True,
            )

    del h_chunks, chunks_meta
    gc.collect()
    mx.clear_cache()

    info = dict(
        preset=preset,
        n_layers=40,
        dense_min_layer=dense_min_layer,
        M_promote=M_promote_cfg,
        r0_w0=r0_w0_cfg,
        total_32k_B=round(total_32k_B, 3),
        mean_mass_cov=round(float(np.mean(cov_list)), 4),
        mean_halfB_gain=round(float(np.mean(gains[dense_min_layer:])), 4),
        min_halfB_gain=round(float(np.min(gains[dense_min_layer:])), 4),
        max_halfB_gain=round(float(np.max(gains[dense_min_layer:])), 4),
        median_mult=float(np.median(mults[dense_min_layer:])),
        total_healed_experts=int(sum(heal_counts)),
        build_s=round(time.monotonic() - t0, 2),
    )
    from nt_a2_ckpt import save_a2_checkpoint
    save_a2_checkpoint(A2_OUT / f"ckpt_{preset}", info, ckpt_layers)
    del ckpt_layers
    return e, info


def run_experiment(preset, do_harness, do_socratic, do_ood, do_topia, use_grammar, use_lexicon, tasks, seed):
    from nt_rcm_harness import (
        NAKED_7PILLAR_TESTS,
        GROUNDING_AB_TESTS,
        build_external_ple_block,
        _score_generation,
        _run_battery3,
    )
    from nt_rcm_socratic_eval import run_calc_rcm_suite, run_epistemic_and_trivia_suite
    from nt_rcm_topia_harness import rcm_topia_harness, run_ood_unscripted_suite

    A2_OUT.mkdir(parents=True, exist_ok=True)
    ref = ensure_ref_probs()
    e, info = build_a2_philo_v3(preset=preset)
    e.effort = "low"
    pr = probe_fast(e, ref)
    print(
        f"\n==================== RESULT [{preset} | {info['total_32k_B']}B <3B!] ====================\n"
        f"Probe: KL={pr['kl']:.5f} NLL={pr['nll']:.4f} (parent={pr['parent_nll']:.4f}) "
        f"hits={pr['hits']}/{pr['total']} | mean_mass_cov={info['mean_mass_cov']*100:.1f}% "
        f"| mean_HalfB={info['mean_halfB_gain']*100:+.2f}% | build={info['build_s']}s",
        flush=True,
    )
    report = dict(preset=preset, probe=pr, info=info)

    if do_harness:
        print("\n--- Battery 1: Unseen Naked 7-Pillar Reasoning (Unclipped 1536-tok Runway) ---", flush=True)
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
                f"      ANS: {(sc['answer_preview'] or '(NO </think>: ' + sc['think_preview'][:160] + ')')[:260]}",
                flush=True,
            )

        print("\n--- Battery 2: Controlled External-PLE Grounding A/B (768-tok Runway) ---", flush=True)
        b2_rows = []
        for item in GROUNDING_AB_TESTS:
            grounded_prompt, terms = build_external_ple_block(item["raw"])
            row = dict(id=item["id"], grounded_terms=terms)
            for cond, text_in in (("raw", item["raw"]), ("grounded", grounded_prompt)):
                pid = e.tok.encode_chat([dict(role="user", content=text_in)])
                res = e.generate_batched([pid], batch_size=1, max_new_tokens=768)[0]
                sc = _score_generation(e.tok, res["gen_ids"], res["text"])
                sc["stop"] = res["stop_reason"]
                row[cond] = sc
                print(
                    f"  [{item['id']:<16} | {cond:<8}] stop={sc['stop']:<7} tok={sc['n_tokens']:3d} closed={sc['closed_think']}\n"
                    f"      OUT: {(sc['answer_preview'] or sc['think_preview'])[:220]}",
                    flush=True,
                )
            b2_rows.append(row)

        b3_rows = _run_battery3(e, max_tokens=768)
        n_eos = sum(1 for r in b1_rows if r["stop"] == "eos")
        n_cl = sum(1 for r in b1_rows if r["closed_think"])
        n_kw = sum(1 for r in b1_rows if r["kw_hit"])
        print(
            f"\nHARNESS SUMMARY [{preset} | {info['total_32k_B']}B]: "
            f"EOS={n_eos}/7 | closed_</think>={n_cl}/7 | kw={n_kw}/7 | B3_lookups={b3_rows[0]['lookups_used']}",
            flush=True,
        )
        report.update(battery1=b1_rows, battery2=b2_rows, battery3=b3_rows)

    if do_socratic:
        calc_rows = run_calc_rcm_suite(e, max_tokens=1024)
        ep_rows, triv_rows = run_epistemic_and_trivia_suite(e, max_tokens=512, include_trivia=True)
        report.update(calc_suite=calc_rows, epistemic_suite=ep_rows, trivia_suite=triv_rows)

    if do_ood:
        ood_rows = run_ood_unscripted_suite(e, max_tokens=768)
        report.update(ood_unscripted=ood_rows)

    save(A2_OUT / f"{preset}.json", report)

    if do_topia:
        dest = A2_OUT / f"{preset}__gram{int(use_grammar)}__lex{int(use_lexicon)}__s{seed}"
        dest.mkdir(parents=True, exist_ok=True)
        save(dest / "build_info.json", report)
        with rcm_topia_harness(e, grammar_mask=use_grammar, external_lexicon=use_lexicon):
            run_work_fast(e, dest, tasks=tasks, seed=seed, cap=16384)

    del e
    gc.collect()
    mx.clear_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=["A2_40L_LEXSHIELD_299B", "A2_40L_BLENDED_E128_C32", "A2_40L_BLENDED_E160_C24"], default="A2_40L_LEXSHIELD_299B")
    p.add_argument("--harness", action="store_true")
    p.add_argument("--socratic", action="store_true")
    p.add_argument("--ood", action="store_true")
    p.add_argument("--topia", action="store_true")
    p.add_argument("--grammar", action="store_true")
    p.add_argument("--lexicon", action="store_true")
    p.add_argument("--tasks", type=int, nargs="+", default=[4])
    p.add_argument("--seed", type=int, default=73)
    args = p.parse_args()
    with worker():
        run_experiment(args.preset, args.harness, args.socratic, args.ood, args.topia, args.grammar, args.lexicon, args.tasks, args.seed)


if __name__ == "__main__":
    main()
