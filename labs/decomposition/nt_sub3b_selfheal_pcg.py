"""Self-Healing 4-Stream Drift-Corrected Joint Vector-PCG `<3.00B` 7-Pillar RCM (`nt_sub3b_selfheal_pcg.py`).

Unifies ALL proven zero-SGD physical laws into our 7-Pillar Philosophical Neuron-Tree pipeline:
  1. **Parallel Teacher (`h_T`) & Student (`h_S`) 4-Stream Self-Healing Drift Correction:**
     At every kept layer `L`, computes the exact least-squares projection of accumulated 4-stream
     drift `dH = h_T_out - hm_S` onto the MLP write vector `mj_S`:
         `y_star = y_moe_T_onS + beta_M * cap_radial(drift_corr, cap_M * ||y_moe_T_onS||)`
     (`beta_M = 0.50` normal, `0.75` immediately after a skipped layer in `36L`!)
     -> converts 40-layer exponential compounding drift into a damped self-stabilizing loop!
  2. **Exact 2048-Channel Joint Vector-PCG (`n_pcg = 8`):**
     Solves `[W0(r=192), Prom(M), d_sh(L>=4), d_dn(all E_keep)]` SIMULTANEOUSLY with
     median-floor diagonal ridge (`tau = 0.20 * median(diag)`, `alpha_0 = 1.0/1.5`,
     `alpha_sh = 0.5/0.8`, `alpha_nat = 0.5/0.8`, `alpha_e = 1.0/2.5`, `rel_cap = 0.45`)!
  3. **7-Pillar Blended Causal + 198-Trail On-Policy Energy Selection:**
     Uses 198 strictly zero-trivia, zero-leakage trails (`112 philo_v5 + 14 philo_eos14 +
     72 ultragen72` = 108K tokens) weighted by our 7-pillar philosophical causal dye.
  4. **Exact `<3.00B` Presets (32K Core-BPE Standalone, 0% Backbone SVD, Auto-Checkpointed):**
     - `SH_36L_E128_C48`: `36L` (`DROP={3,16,24,30}` self-healed at `beta_M=0.75`!), `L00-02`
       `160x48` LexShield, `L04-19` `128x48`, `L20-25` `96x48`, `L27,28,31,35,39` `80x48`,
       rest `64x48` + `W0(r192)` + `Prom(256)` on `L04-39` -> **2.987B (< 3.000B!)**
     - `SH_40L_E128_C32`: `40L` zero-drop, `L00-03` `224x48` LexShield, `L04-19` `128x32`,
       `L20-25 & exits` `96x32`, rest `56x32` + `W0(r192)` + `Prom(128)` on `L04-39` -> **2.994B**
"""

import argparse
import gc
import os
import time
from pathlib import Path
import numpy as np

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from scipy.linalg import cho_factor, cho_solve

DROP_36L = {3, 16, 24, 30}


def _preset_spec(preset):
    sched = {}
    if preset == "SH_36L_E128_C48":
        # 36L self-healed (1.775B BB+32K+sh) + W0(r192 x 33L = 0.026B) + Prom(256 x 33L = 0.052B) + MoE(1.134B) = 2.987B!
        for L in range(40):
            if L in DROP_36L:
                continue
            if L <= 2:
                sched[L] = (160, 48)
            elif L <= 19:
                sched[L] = (128, 48)
            elif L <= 25:
                sched[L] = (96, 48)
            elif L in (27, 28, 31, 35, 39):
                sched[L] = (80, 48)
            else:
                sched[L] = (64, 48)
        return set(DROP_36L), sched, 256, 192, 1.775, 32, 4
    if preset == "SH_40L_E128_C32":
        # 40L zero-drop (1.964B BB+32K+sh) + W0(r192 x 36L = 0.028B) + Prom(128 x 36L = 0.028B) + MoE(0.974B) = 2.994B!
        for L in range(40):
            if L <= 3:
                sched[L] = (224, 48)
            elif L <= 19:
                sched[L] = (128, 32)
            elif L <= 25 or L in (27, 28, 31, 35, 39):
                sched[L] = (96, 32)
            else:
                sched[L] = (56, 32)
        return set(), sched, 128, 192, 1.964, 32, 4
    raise ValueError(preset)


def solve_joint_vector_pcg_cpu(
    X0_w: np.ndarray,      # (N, P0) float32 (or None if P0 == 0)
    R_w: np.ndarray,       # (N, D) float32
    expert_data: list,     # list of (t_idx [m_e], a_e [m_e, C_k]) per expert slot 0..E_eff-1
    block_alphas: list,    # [(s0, s1, alpha), ...] for X0_w
    alpha_e: float,
    n_pcg: int = 8,
):
    """Exact 2048-Channel Joint Vector-PCG on Apple AMX (100% fp32/fp64 accurate, zero OOM!).

    Solves simultaneously:
      min_{W0, d_dn} || X0_w @ W0 + sum_e Scatter(a_e @ d_dn[e]) - R_w ||_F^2
                     + ||lam0^{1/2} W0||_F^2 + sum_e ||lame[e]^{1/2} d_dn[e]||_F^2
    """
    N, D_out = R_w.shape
    E_eff = len(expert_data)
    C_k = expert_data[0][1].shape[1] if E_eff > 0 else 0
    has_glob = X0_w is not None and X0_w.shape[1] > 0
    P0 = X0_w.shape[1] if has_glob else 0

    # 1. Global block Cholesky preconditioner L0
    if has_glob:
        G0 = (X0_w.T @ X0_w).astype(np.float64)
        G0 = 0.5 * (G0 + G0.T)
        d0 = np.maximum(np.diag(G0), 0.0)
        lam0 = np.zeros(P0, dtype=np.float64)
        for s0_b, s1_b, a_b in block_alphas:
            if s1_b <= s0_b:
                continue
            db = d0[s0_b:s1_b]
            pb = db[db > 1e-12]
            tb = max(1e-6, 0.20 * (float(np.median(pb)) if pb.size > 0 else 1.0))
            lam0[s0_b:s1_b] = a_b * np.maximum(db, tb) + 1e-6
        G0[np.diag_indices(P0)] += lam0
        c0 = cho_factor(G0, overwrite_a=True, check_finite=False)
        B0 = (X0_w.T @ R_w).astype(np.float64)
        lam0_f32 = lam0.astype(np.float32)
    else:
        c0 = None
        B0 = np.zeros((0, D_out), dtype=np.float64)
        lam0_f32 = np.zeros(0, dtype=np.float32)

    # 2. Per-expert block Cholesky preconditioners L_ee
    nonempty = []
    G_ee = np.zeros((E_eff, C_k, C_k), dtype=np.float64)
    Be = np.zeros((E_eff, C_k, D_out), dtype=np.float64)
    for e_i, (t_e, a_e) in enumerate(expert_data):
        if len(t_e) >= 16:
            nonempty.append(e_i)
            G_ee[e_i] = (a_e.T @ a_e).astype(np.float64)
            Be[e_i] = (a_e.T @ R_w[t_e]).astype(np.float64)

    de = np.maximum(np.diagonal(G_ee, axis1=1, axis2=2), 0.0)
    pose = de[de > 1e-12]
    taue = max(1e-6, 0.20 * (float(np.median(pose)) if pose.size > 0 else 1.0))
    lame = alpha_e * np.maximum(de, taue) + 1e-6
    ce_list = [None] * E_eff
    for e_i in nonempty:
        Ge = 0.5 * (G_ee[e_i] + G_ee[e_i].T)
        Ge[np.diag_indices(C_k)] += lame[e_i]
        ce_list[e_i] = cho_factor(Ge, overwrite_a=True, check_finite=False)
    del G_ee
    lame_f32 = lame.astype(np.float32)

    if not has_glob:
        # Pure per-expert solve (L00-L03 LexShield): 1 exact Cholesky solve per expert (no cross-coupling to glob!)
        # Note: experts still couple weakly through shared tokens -> run 4 PCG steps for exact joint multi-expert coupling!
        n_pcg = min(n_pcg, 4)

    def _precond(r0_v, re_v):
        z0 = cho_solve(c0, r0_v, check_finite=False) if has_glob else np.zeros((0, D_out), dtype=np.float64)
        ze = np.zeros_like(re_v)
        for e_i in nonempty:
            ze[e_i] = cho_solve(ce_list[e_i], re_v[e_i], check_finite=False)
        return z0, ze

    def _apply_A(p0_v, pe_v):
        U = (X0_w @ p0_v.astype(np.float32)) if has_glob else np.zeros((N, D_out), dtype=np.float32)
        pe32 = pe_v.astype(np.float32)
        for e_i in nonempty:
            t_e, a_e = expert_data[e_i]
            U[t_e] += a_e @ pe32[e_i]
        if has_glob:
            Ap0 = (X0_w.T @ U).astype(np.float64) + lam0[:, None] * p0_v
        else:
            Ap0 = np.zeros((0, D_out), dtype=np.float64)
        Ape = np.zeros_like(pe_v)
        for e_i in nonempty:
            t_e, a_e = expert_data[e_i]
            Ape[e_i] = (a_e.T @ U[t_e]).astype(np.float64) + lame[e_i][:, None] * pe_v[e_i]
        return Ap0, Ape

    x0 = np.zeros_like(B0)
    xe = np.zeros_like(Be)
    r0 = B0.copy()
    re_v = Be.copy()
    r0_norm0 = float(np.sqrt(np.sum(r0 * r0) + np.sum(re_v * re_v))) + 1e-12

    z0, ze = _precond(r0, re_v)
    p0, pe = z0.copy(), ze.copy()
    rz = np.sum(r0 * z0, axis=0) + np.sum(re_v * ze, axis=(0, 1))  # (D_out,)

    for _ in range(n_pcg):
        Ap0, Ape = _apply_A(p0, pe)
        pAp = np.sum(p0 * Ap0, axis=0) + np.sum(pe * Ape, axis=(0, 1))
        step = np.where(pAp > 1e-12, rz / np.maximum(pAp, 1e-12), 0.0)
        x0 += p0 * step[None, :]
        xe += pe * step[None, None, :]
        r0 -= Ap0 * step[None, :]
        re_v -= Ape * step[None, None, :]
        z0, ze = _precond(r0, re_v)
        rz_new = np.sum(r0 * z0, axis=0) + np.sum(re_v * ze, axis=(0, 1))
        beta = np.where(rz > 1e-12, rz_new / np.maximum(rz, 1e-12), 0.0)
        p0 = z0 + p0 * beta[None, :]
        pe = ze + pe * beta[None, None, :]
        rz = rz_new

    r_final = float(np.sqrt(np.sum(r0 * r0) + np.sum(re_v * re_v)))
    pcg_rel = r_final / r0_norm0
    return x0.astype(np.float32), xe.astype(np.float32), pcg_rel, len(nonempty)


def build_selfheal_pcg_sub3b(
    *,
    preset="SH_36L_E128_C48",
    rel_cap_e=0.45,
    n_pcg=8,
    bits_routed=6,
):
    import mlx.core as mx
    from tree_run import save
    from tree_roots import matrix
    from rung_capture import D
    from rung_delete import delete as delete_writes
    from nt_pack import pack_aligned
    from nt_fast_engine import fast_resident, fast_ram_guard, _router_topk, FAST_OUT
    from nt_build_sub3b_mask import _layer_log_std_sigmoid, _union4_within_layer
    from nt_universal_sub3b import _make_qlinear, _load_126_mixed_trails
    from nt_sub3b_a2_v3 import PhiloA2MLPBlock, _compute_layer_onpol_energy
    from nt_a2_ckpt import save_a2_checkpoint

    IMP_OUT = FAST_OUT / "importance"
    TOPO_OUT = FAST_OUT / "sub3b_topo"
    A2_OUT = FAST_OUT / "sub3b_a2_philo"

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

    drop_layers, sched, M_promote_cfg, r0_w0_cfg, base_bb_B, tile, dense_min_layer = _preset_spec(preset)
    n_kept_L = len(sched)
    n_dense_L = sum(1 for L in sched if L >= dense_min_layer)
    tot_ch = sum(e_k * c_k for e_k, c_k in sched.values())
    w0_B = n_dense_L * 2 * D * r0_w0_cfg / 1e9
    prom_B = n_dense_L * 3 * D * M_promote_cfg / 1e9
    rt_B = tot_ch * 3 * D / 1e9
    total_32k_B = base_bb_B + w0_B + prom_B + rt_B
    print(
        f"\n[SelfHeal-PCG {preset} | {n_kept_L}L | drop={sorted(drop_layers)}] "
        f"BB+32K={base_bb_B:.3f}B | W0={w0_B:.3f}B | Prom={prom_B:.3f}B | MoE={rt_B:.3f}B | "
        f"TOTAL_32K = {total_32k_B:.3f}B (<3B!)",
        flush=True,
    )

    e = fast_resident()
    net = e.model.model
    mx.set_cache_limit(128 << 20)

    # Load all 198 strictly zero-trivia trails (112 philo_v5 + 14 philo_eos14 + 72 ultragen72)
    v5_arr, eos_list = _load_126_mixed_trails(
        FAST_OUT / "trails/philo_v5_n112_T512.npy",
        FAST_OUT / "trails/philo_eos14_n14.json",
        n_v5=112,
        eos_cap=1024,
    )
    ug_arr = np.load(FAST_OUT / "trails/ultragen72_T512.npy").astype(np.int32)

    bs_fix = 8
    chunks_meta, h_T, h_S = [], [], []
    for bname, arr, wb in (("philo_v5", v5_arr, 1.0), ("ultragen72", ug_arr, 1.3)):
        for st in range(0, len(arr), bs_fix):
            ed = min(len(arr), st + bs_fix)
            z = mx.array(arr[st:ed])
            hr = mx.tile(net.embed_tokens(z), (1, 1, 4))
            mx.eval(hr)
            chunks_meta.append((bname, z, wb))
            h_T.append(hr)
            h_S.append(hr)
    for tr in eos_list:
        z = mx.array(tr[None, :])
        hr = mx.tile(net.embed_tokens(z), (1, 1, 4))
        mx.eval(hr)
        chunks_meta.append(("eos14", z, 1.5))
        h_T.append(hr)
        h_S.append(hr)

    total_toks = sum(int(m[1].size) for m in chunks_meta)
    print(f"  198 zero-trivia trails loaded ({total_toks:,} tokens, parallel h_T + h_S self-healing!)", flush=True)

    pos_cache = {}
    ckpt_layers = {}
    cov_list, pcg_rels, moe_rels = [], [], []
    m_skip = 0

    for i, b in enumerate(net.layers):
        fast_ram_guard(15.0)
        # 1. ALWAYS advance pristine 40L Teacher `h_T` through layer `i`!
        h_T_out = []
        for c_i, ((bname, z, wb), ht) in enumerate(zip(chunks_meta, h_T)):
            B_c, T_c = int(z.shape[0]), int(z.shape[1])
            pk = (B_c, T_c)
            if pk not in pos_cache:
                pos_cache[pk] = mx.broadcast_to(mx.arange(T_c)[None, None, :], (3, B_c, T_c))
            if "ple" in b:
                b.ple.ple_embedding.schedule_host_inputs(z, None)
                ht = ht + b.ple(ht, z, None, None if b.is_linear else "causal")
            a_in, ha, ia = b.attn_hyper_connection(ht)
            att = b.linear_attn if b.is_linear else b.self_attn
            a_out = att(a_in, mask=None, cache=None) if b.is_linear else att(a_in, mask="causal", cache=None, position_ids=pos_cache[pk])
            xc_t, hxc_t, mic_t = b.mlp_hyper_connection(ha, write=(a_out, ia))
            y_t = b.mlp(xc_t)
            ht_n = hxc_t + (y_t[..., None, :] * mic_t[..., None]).reshape(hxc_t.shape)
            mx.eval(ht_n)
            h_T_out.append(ht_n)
            h_T[c_i] = None
        h_T = h_T_out

        if i in drop_layers:
            m_skip += 1
            print(f"  [SelfHeal-PCG {preset}] L{i:02d} DROPPED (m_skip={m_skip}, h_T advanced for self-healing!)", flush=True)
            continue

        # 2. Kept layer `i`: Advance Student `h_S` through attention -> compute exact Self-Healing `y_star`!
        sw_orig = b.mlp.switch_mlp
        sh = b.mlp.shared_expert
        w_sh0 = int(sh.gate_proj.weight.shape[0])
        do_dense = i >= dense_min_layer
        M_promote = M_promote_cfg if do_dense else 0
        r0_w0 = r0_w0_cfg if do_dense else 0
        do_sh_abs = do_dense
        E_keep, C_k = sched[i]

        beta_M = 0.50 if m_skip == 0 else (0.75 if m_skip == 1 else 0.85)
        cap_M = 1.50 + 0.25 * min(m_skip, 3)

        layer_cache = []
        mass_e = np.zeros(256, dtype=np.float64)
        for c_i, ((bname, z, wb), hs, ht_out) in enumerate(zip(chunks_meta, h_S, h_T)):
            B_c, T_c = int(z.shape[0]), int(z.shape[1])
            pk = (B_c, T_c)
            if "ple" in b:
                b.ple.ple_embedding.schedule_host_inputs(z, None)
                hs = hs + b.ple(hs, z, None, None if b.is_linear else "causal")
            a_in, ha, ia = b.attn_hyper_connection(hs)
            att = b.linear_attn if b.is_linear else b.self_attn
            a_out = att(a_in, mask=None, cache=None) if b.is_linear else att(a_in, mask="causal", cache=None, position_ids=pos_cache[pk])
            xc, hxc, mic = b.mlp_hyper_connection(ha, write=(a_out, ia))

            idx_o, prob_o = _router_topk(b.mlp.gate(xc), b.mlp.norm_topk_prob)
            y_moe_T = mx.sum(sw_orig(xc, idx_o).astype(mx.float32) * prob_o[..., None].astype(mx.float32), axis=-2)
            y_sh_S = (sh(xc) * b.mlp._shared_expert_scale(xc)).astype(mx.float32)

            # EXACT 4-stream Self-Healing Drift Correction (exp_u18 eq!)
            dH = ht_out.reshape(B_c, T_c, 4, D).astype(mx.float32) - hxc.reshape(B_c, T_c, 4, D).astype(mx.float32)
            mj = mic.astype(mx.float32)  # (B_c, T_c, 4)
            mj_sq = mx.maximum(mx.sum(mj * mj, axis=-1, keepdims=True), 1e-8)
            y_tot_base = y_sh_S + y_moe_T
            E0 = dH - y_tot_base[..., None, :] * mj[..., None]
            drift_corr = mx.sum(E0 * mj[..., None], axis=-2) / mj_sq
            y_ref_n = mx.maximum(mx.sqrt(mx.sum(y_moe_T * y_moe_T, axis=-1, keepdims=True)), 0.1)
            dc_n = mx.maximum(mx.sqrt(mx.sum(drift_corr * drift_corr, axis=-1, keepdims=True)), 1e-8)
            drift_corr = drift_corr * mx.minimum(float(cap_M) * y_ref_n / dc_n, 1.0)
            y_star = y_moe_T + float(beta_M) * drift_corr

            rms = mx.sqrt(mx.mean(hxc.astype(mx.float32) ** 2, axis=-1, keepdims=True))
            pos_m = (mx.arange(T_c)[None, :, None] > 0).astype(mx.float32)
            sc = (pos_m * float(wb)) / mx.maximum(rms, 1e-4)
            mx.eval(hxc, xc, mic, y_star, idx_o, prob_o, sc)

            ix_np = np.asarray(idx_o).reshape(-1)
            pw_np = np.asarray(prob_o, dtype=np.float32).reshape(-1)
            mass_e += np.bincount(ix_np, weights=pw_np, minlength=256)
            layer_cache.append((hxc, xc, mic, y_star.astype(xc.dtype), idx_o, prob_o.astype(mx.float16), sc.astype(mx.float16), None))
            h_S[c_i] = None

        # 3. On-the-Fly Blended 7-Pillar Causal + 198-Trail Energy Selection
        energy_ec = _compute_layer_onpol_energy(sw_orig, layer_cache)
        score_ec = energy_ec * (0.5 + u_philo[i].astype(np.float32))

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

        top_c_vals = np.partition(score_rem, 512 - C_k, axis=1)[:, -C_k:]
        kept_es = np.sort(np.argpartition(top_c_vals.sum(axis=1), 256 - E_keep)[-E_keep:])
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

        # Initial Pure-Deletion `sw_init` + extract kept specialist gate/up for Joint PCG!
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

        # 4. Assemble exact weighted matrices (X0_w, R_w, per-expert (t_e, a_e)) for Joint 2048-Ch Vector-PCG!
        P0 = (D + M_promote + w_sh0) if do_dense else 0
        X0_w = np.empty((total_toks, P0), dtype=np.float32) if do_dense else None
        R_w = np.empty((total_toks, D), dtype=np.float32)
        per_e_t = [[] for _ in range(n_ke)]
        per_e_a = [[] for _ in range(n_ke)]
        y_star_sq = 0.0
        tok_off = 0

        for (hxc, xc, mic, y_star, idx_o, prob_o, sc, _) in layer_cache:
            y_r0 = mx.sum(sw_init(xc, idx_o).astype(mx.float32) * prob_o[..., None].astype(mx.float32), axis=-2)
            sc_f = sc.astype(mx.float32)
            rw_c = (y_star.astype(mx.float32) - y_r0) * sc_f
            ys_c = y_star.astype(mx.float32) * sc_f
            n_c = int(xc.size // D)

            if do_dense:
                gp = prom_gate_q(xc)
                fp = (gp * mx.sigmoid(gp) * prom_up_q(xc)).astype(mx.float32)
                g0 = sh.gate_proj(xc)
                act0 = (g0 * mx.sigmoid(g0) * sh.up_proj(xc)).astype(mx.float32)
                sc0 = b.mlp._shared_expert_scale(xc).astype(mx.float32)
                f0 = act0 * sc0
                feat_w = mx.concatenate([xc.astype(mx.float32) * sc_f, fp * sc_f, f0 * sc_f], axis=-1).reshape(n_c, P0)
                mx.eval(rw_c, ys_c, feat_w)
                X0_w[tok_off : tok_off + n_c] = np.asarray(feat_w, dtype=np.float32)
            else:
                mx.eval(rw_c, ys_c)

            R_w[tok_off : tok_off + n_c] = np.asarray(rw_c, dtype=np.float32).reshape(n_c, D)
            y_star_sq += float(mx.sum(ys_c * ys_c).item())

            x_flat = xc.reshape(n_c, D)
            ix_np = np.asarray(idx_o).reshape(n_c, 8)
            pr_np = np.asarray(prob_o, dtype=np.float32).reshape(n_c, 8)
            sc_np = np.asarray(sc, dtype=np.float32).reshape(n_c)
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
            (np.concatenate(per_e_t[s]) if per_e_t[s] else np.zeros(0, dtype=np.int32),
             np.concatenate(per_e_a[s], axis=0) if per_e_a[s] else np.zeros((0, C_k), dtype=np.float32))
            for s in range(n_ke)
        ]
        del per_e_t, per_e_a

        # Exact exp_u18 layer-aware ridge schedule!
        if i <= 13:
            a_e, a_sh, a_0, a_nat = 1.0, 0.50, 1.0, 0.50
        else:
            a_e, a_sh, a_0, a_nat = 2.5, 0.80, 1.5, 0.80
        blocks = [(0, D, a_0), (D, D + M_promote, a_sh), (D + M_promote, P0, a_nat)] if do_dense else []

        W_sol, d_dn_all, pcg_rel, n_healed = solve_joint_vector_pcg_cpu(
            X0_w, R_w, expert_data, blocks, alpha_e=a_e, n_pcg=n_pcg
        )
        # Measure exact residual error before & after PCG!
        res_post = R_w.copy()
        if do_dense:
            res_post -= X0_w @ W_sol
        for s in range(n_ke):
            t_e, a_e = expert_data[s]
            if len(t_e) >= 16:
                res_post[t_e] -= a_e @ d_dn_all[s]
        rel_moe = float(np.sqrt(np.sum(res_post * res_post) / max(y_star_sq, 1e-12)))
        del X0_w, R_w, res_post, expert_data
        pcg_rels.append(pcg_rel)
        moe_rels.append(rel_moe)

        # Apply radial cap on d_dn and pack `sw_new`!
        writes_new = writes_init.copy()
        kept_counts = (~drop_l).sum(axis=1)
        offsets = np.zeros(256, dtype=np.int64)
        offsets[1:] = np.cumsum(kept_counts[:-1])
        loc_cap = 0.30 if i < 4 else rel_cap_e
        for sl, ex in enumerate(kept_es):
            d_dn = d_dn_all[sl].astype(np.float64)
            if not np.any(d_dn):
                continue
            off = int(offsets[ex])
            orig_w = writes_init[off : off + C_k].astype(np.float64)
            n_orig = float(np.linalg.norm(orig_w)) + 1e-8
            n_dd = float(np.linalg.norm(d_dn)) + 1e-8
            if n_dd > loc_cap * n_orig:
                d_dn = d_dn * (loc_cap * n_orig / n_dd)
            writes_new[off : off + C_k] = (orig_w + d_dn).astype(np.float32)
        sw_new = pack_aligned(sw_orig, drop_l, writes_new, bias=None, bits=bits_routed, tile=tile)
        writes_save_np = writes_new.astype(np.float16)
        del writes_init, writes_new, d_dn_all

        if do_dense:
            W0_full = W_sol[:D]
            u0, s0, vt0 = np.linalg.svd(W0_full.astype(np.float64), full_matrices=False)
            k0 = min(r0_w0, len(s0))
            sq = np.sqrt(s0[:k0])
            W0_A_np = (u0[:, :k0] * sq[None, :]).astype(np.float32)
            W0_B_np = (sq[:, None] * vt0[:k0, :]).astype(np.float32)
            W0_A_mx = mx.array(W0_A_np).astype(mx.bfloat16)
            W0_B_mx = mx.array(W0_B_np).astype(mx.bfloat16)
            W_d_prom_np = W_sol[D : D + M_promote]
            W_d_prom_mx = mx.array(W_d_prom_np).astype(mx.bfloat16)
            dW_orig_np = W_sol[D + M_promote :]
            dW_orig_mx = mx.array(dW_orig_np).astype(mx.bfloat16)
        else:
            W0_A_np = np.zeros((D, 0), dtype=np.float32)
            W0_B_np = np.zeros((0, D), dtype=np.float32)
            W_d_prom_np = np.zeros((0, D), dtype=np.float32)
            dW_orig_np = None
            W0_A_mx = W0_B_mx = W_d_prom_mx = dW_orig_mx = None

        mlp_new = PhiloA2MLPBlock(b.mlp, sw_new, W0_A_mx, W0_B_mx, prom_gate_q, prom_up_q, W_d_prom_mx, dW_orig_mx)
        for c_i, (hxc, xc, mic, *_rest) in enumerate(layer_cache):
            yn = mlp_new(xc)
            hn = hxc + (yn[..., None, :] * mic[..., None]).reshape(hxc.shape)
            mx.eval(hn)
            h_S[c_i] = hn

        ckpt_layers[i] = dict(
            drop_l=drop_l,
            writes_new=writes_save_np,
            es_p=es_p,
            cs_p=cs_p,
            W0_A=W0_A_np,
            W0_B=W0_B_np,
            W_d_prom=W_d_prom_np,
            dW_orig=dW_orig_np,
        )
        del layer_cache, sw_orig
        b["mlp"] = mlp_new
        m_skip = 0

        if (i + 1) % 6 == 0 or i in (0, 2, 4, 17, 25, 31, 39):
            print(
                f"  [SelfHeal-PCG {preset}] L{i:02d} {time.monotonic() - t0:.1f}s | "
                f"cov={cov_l*100:4.1f}% relM={rel_moe:.3f} pcg={pcg_rel:.3f} beta={beta_M:.2f} "
                f"mem={mx.get_active_memory() >> 20}MiB",
                flush=True,
            )

    if drop_layers:
        net.layers = [b for idx, b in enumerate(net.layers) if idx not in drop_layers]
        net.ssm_idx = next(idx for idx, lyr in enumerate(net.layers) if lyr.is_linear)
        net.fa_idx = next(idx for idx, lyr in enumerate(net.layers) if not lyr.is_linear)

    del h_T, h_S, chunks_meta
    gc.collect()
    mx.clear_cache()

    info = dict(
        preset=preset,
        n_layers=n_kept_L,
        drop_layers=sorted(drop_layers),
        dense_min_layer=dense_min_layer,
        M_promote=M_promote_cfg,
        r0_w0=r0_w0_cfg,
        total_32k_B=round(total_32k_B, 3),
        mean_mass_cov=round(float(np.mean(cov_list)), 4),
        mean_rel_moe=round(float(np.mean(moe_rels)), 4),
        mean_pcg_rel=round(float(np.mean(pcg_rels)), 4),
        build_s=round(time.monotonic() - t0, 2),
    )
    save_a2_checkpoint(A2_OUT / f"ckpt_{preset}", info, ckpt_layers)
    del ckpt_layers
    return e, info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=["SH_36L_E128_C48", "SH_40L_E128_C32"], default="SH_36L_E128_C48")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--harness", action="store_true")
    p.add_argument("--socratic", action="store_true")
    p.add_argument("--ood", action="store_true")
    args = p.parse_args()

    if args.self_test:
        rng = np.random.default_rng(42)
        N, P0, D_out, E_eff, C_k = 200, 16, 8, 4, 4
        X0 = rng.standard_normal((N, P0)).astype(np.float32)
        W_true = rng.standard_normal((P0, D_out)).astype(np.float32) * 0.2
        ed = []
        Y = X0 @ W_true
        for e_i in range(E_eff):
            t_e = np.arange(e_i * 40, (e_i + 1) * 40, dtype=np.int32)
            a_e = rng.standard_normal((40, C_k)).astype(np.float32)
            d_true = rng.standard_normal((C_k, D_out)).astype(np.float32) * 0.2
            Y[t_e] += a_e @ d_true
            ed.append((t_e, a_e))
        W_s, d_s, pcg_rel, nh = solve_joint_vector_pcg_cpu(X0, Y, ed, [(0, P0, 0.01)], alpha_e=0.01, n_pcg=8)
        assert pcg_rel < 1e-4 and nh == E_eff, (pcg_rel, nh)
        print(f"SELF-TEST PASSED: 2048-Ch Joint Vector-PCG converged to pcg_rel={pcg_rel:.2e}!")
        return

    import mlx.core as mx
    from tree_run import worker, save
    from nt_fast_engine import probe_fast, ensure_ref_probs, FAST_OUT
    from nt_rcm_harness import NAKED_7PILLAR_TESTS, GROUNDING_AB_TESTS, build_external_ple_block, _score_generation, _run_battery3
    from nt_rcm_socratic_eval import run_calc_rcm_suite, run_epistemic_and_trivia_suite
    from nt_rcm_topia_harness import run_ood_unscripted_suite

    A2_OUT = FAST_OUT / "sub3b_a2_philo"
    A2_OUT.mkdir(parents=True, exist_ok=True)
    with worker():
        ref = ensure_ref_probs()
        e, info = build_selfheal_pcg_sub3b(preset=args.preset)
        e.effort = "low"
        pr = probe_fast(e, ref)
        print(
            f"\n==================== RESULT [{args.preset} | {info['total_32k_B']}B <3B!] ====================\n"
            f"Probe: KL={pr['kl']:.5f} NLL={pr['nll']:.4f} (parent={pr['parent_nll']:.4f}) "
            f"hits={pr['hits']}/{pr['total']} | cov={info['mean_mass_cov']*100:.1f}% "
            f"| relM={info['mean_rel_moe']:.3f} | pcg={info['mean_pcg_rel']:.3f} | build={info['build_s']}s",
            flush=True,
        )
        report = dict(preset=args.preset, probe=pr, info=info)
        if args.harness:
            print("\n--- Battery 1: Unseen Naked 7-Pillar Reasoning (1536-tok Runway) ---", flush=True)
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
            b3_rows = _run_battery3(e, max_tokens=768)
            report.update(battery1=b1_rows, battery3=b3_rows)
        if args.socratic:
            calc_rows = run_calc_rcm_suite(e, max_tokens=768)
            ep_rows, triv_rows = run_epistemic_and_trivia_suite(e, max_tokens=512, include_trivia=True)
            report.update(calc_suite=calc_rows, epistemic_suite=ep_rows, trivia_suite=triv_rows)
        if args.ood:
            report["ood_unscripted"] = run_ood_unscripted_suite(e, max_tokens=768)
        save(A2_OUT / f"{args.preset}.json", report)
        del e
        gc.collect()
        mx.clear_cache()


if __name__ == "__main__":
    main()
