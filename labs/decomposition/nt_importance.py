"""Stage 2A: Exact 4-Stream Consumer-Pullback x Pivoted-Schur x 4-Role Union Importance.

Ranks ALL 5,242,880 routed channels (40 layers x 256 experts x 512 channels)
across continuous Tree Rungs with ZERO physical layer quotas, ZERO external
task prompts, and ZERO token-imitation proxies:

  1. Exact 4-Stream Jacobian Consumer Pullback Grams (`G_place_pull[l]`,
     `G_router_pull[l]`, `G_sh_pull[l]`, `G_exit_pull[l]`):
     Uses exact `mean_mi[l]`, `mean_again[r]`, `mean_mgain[r]` (from Stage 1A's
     100%-conserved `tree_map_coherent.npz`) and `fgain_exit` (from
     `net.hyper_connection_mixer`). Because `mix_gain` already includes
     `1 / rms(H_{r,s})`, the pulled-back metric is 100% dimensionless and
     automatically eliminates the 58x early-vs-late scale bias while protecting:
       - Cross-Word Working-Memory Placemark doors (DeltaNet Q/K/V/a/b/z +
         FullAttn Q/K/V + QSA Sparse Block Indexer!)
       - Mode-Transition Router doors (centered MoE `W_router` — protects
         planning -> computation / tool-call hinges!)
       - Downstream Shared-MLP doors + Terminal `lm_head` exit doors!

  2. Exact Consumer-Weighted Pivoted-Cholesky Schur Residual (`LAPACK spstrf`):
     For each expert `e`, forms the exact 512x512 PSD consumer-weighted Gram:
         K_e = (Z_e^T Z_e / N_tok) (*) (W_{d,e} G_total_pull[l] W_{d,e}^T)
     and runs C/Fortran LAPACK pivoted Cholesky (`spstrf`, ~6.8s total across
     all 10,240 experts!). Automatically keeps ONE Twin and protects orthogonal
     rare reasoning hinges, while marking redundant Twins as safe to fold!

  3. 4-Role Probabilistic Union `OR` + Backward Primary Parent/Veto Closure:
     Combines 4 scale-invariant roles globally (`1 - prod_k (1 - R_k^2)` on
     dispersion-free `log_standardized_sigmoid` coordinates) AND walks backward
     in continuous `dag_rung` order so every kept reasoning expert preserves
     its #1 causal Opener and #1 causal Veto from `tree_map_coherent.npz`!

Exports exact `25%`, `35%`, and `50%` masks (`nt_schur_pullback` and
`nt_union4_closure`) in < 45s warm (~65s cold including 1-time snapshot).
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import os
import time
from pathlib import Path

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import scipy.linalg.lapack as lapack
import mlx.core as mx

from tree_roots import array, matrix
from tree_run import worker, save, load, sha, OUT
from rung_capture import mix_gain, D
from rung_math import HOME
from nt_fast_engine import (
    fast_resident,
    fast_ram_guard,
    build_parent_snapshot,
    unpack_int8_g64,
    _dequant_experts,
    FAST_OUT,
)

IMP_OUT = FAST_OUT / "importance"


def _frob_gram_mx(W_f32):
    """Exact Frobenius-normalized (D, D) Gram with tr(G) == D on MLX Metal GPU."""
    # W_f32: (out, D)
    n2 = mx.sum(W_f32 * W_f32)
    G = (W_f32.T @ W_f32) * (float(D) / mx.maximum(n2, 1e-24))
    return 0.5 * (G + G.T)


def _compute_exit_fgain(trails_path, n_seq=32, bs=16, tag="coherent"):
    """Exact mean mix_gain(net.hyper_connection_mixer, h_final) on trails (~4s)."""
    fg_path = IMP_OUT / f"fgain_exit_{tag}.npy"
    if fg_path.exists():
        return np.load(fg_path).astype(np.float32)

    IMP_OUT.mkdir(parents=True, exist_ok=True)
    ids = np.load(trails_path)[0::2][:n_seq].astype(np.int32)
    n, T = ids.shape
    e = fast_resident()
    mx.set_cache_limit(128 << 20)
    net = e.model.model
    h = mx.tile(net.embed_tokens(mx.array(ids)), (1, 1, 4))
    mx.eval(h)
    pos = mx.broadcast_to(mx.arange(T)[None, None, :], (3, bs, T))
    for i, b in enumerate(net.layers):
        chunks = []
        for st in range(0, n, bs):
            ed = min(n, st + bs)
            z = mx.array(ids[st:ed])
            if "ple" in b:
                b.ple.ple_embedding.schedule_host_inputs(z, None)
            y = b(
                h[st:ed],
                z,
                mask=None if b.is_linear else "causal",
                cache=None,
                position_ids=pos[:, : ed - st],
            )
            mx.async_eval(y)
            chunks.append(y)
        h = mx.concatenate(chunks, axis=0)
        mx.eval(h)
        net.layers[i] = None
        if (i + 1) % 10 == 0:
            mx.clear_cache()

    # Non-sink pos>0 mean mix_gain of final hyper_connection_mixer
    fg = mix_gain(net.hyper_connection_mixer, h).reshape(n, T, 4, D)[:, 1:, :, :]
    mean_fg = mx.mean(fg.astype(mx.float32), axis=(0, 1))
    mx.eval(mean_fg)
    out = np.asarray(mean_fg).astype(np.float32)
    np.save(fg_path, out)
    del e, h, fg, mean_fg
    gc.collect()
    mx.clear_cache()
    return out


def build_consumer_pullbacks(map_npz, fgain_exit, tag="coherent"):
    """Build exact 4-stream Jacobian consumer pullback Grams G_*_pull[0..39] (~4s)."""
    cache_p = IMP_OUT / f"pullback_grams_f32_{tag}.npz"
    if cache_p.exists():
        with np.load(cache_p) as f:
            return {k: f[k] for k in f.files}

    t0 = time.monotonic()
    IMP_OUT.mkdir(parents=True, exist_ok=True)
    with np.load(map_npz) as tm:
        mean_mi = tm["mean_mi"].astype(np.float32)  # (40, 4)
        mean_mgain = tm["mean_mgain"].astype(np.float32)  # (40, 4, D)
        mean_again = tm["mean_again"].astype(np.float32)  # (40, 4, D)

    e = fast_resident()
    mx.set_cache_limit(128 << 20)
    net = e.model.model

    G_mix = []
    G_router = []
    G_sh = []

    for r in range(40):
        b = net.layers[r]
        # 1. Cross-word working-memory Placemark read doors (DeltaNet or FullAttn + QSA Indexer!)
        if b.is_linear:
            dn = b.linear_attn
            Wqkv = matrix(dn.in_proj_qkv)  # (2*k + v, D)
            # Weight Q/K/V rows by depthwise conv1d RMS (exact local temporal read strength)
            cw = dn.conv1d.weight.astype(mx.float32)
            cw_rms = mx.sqrt(mx.sum(cw * cw, axis=(1, 2))).reshape(-1)
            Wqkv_c = Wqkv * cw_rms[:, None]
            k_dim = dn.key_dim
            Wq = Wqkv_c[:k_dim]
            Wk = Wqkv_c[k_dim : 2 * k_dim]
            Wv = Wqkv_c[2 * k_dim :]
            Wz = matrix(dn.in_proj_z)
            Wa = matrix(dn.in_proj_a)
            Wb = matrix(dn.in_proj_b)
            Gm = (
                _frob_gram_mx(Wq)
                + _frob_gram_mx(Wk)
                + _frob_gram_mx(Wv)
                + _frob_gram_mx(Wz)
                + _frob_gram_mx(Wa)
                + _frob_gram_mx(Wb)
            ) / 6.0
        else:
            fa = b.self_attn
            hd = fa.head_dim
            hq = fa.num_attention_heads
            hkv = fa.num_key_value_heads
            Wq_all = matrix(fa.q_proj).reshape(hq, 2 * hd, D)
            qn = (1.0 + fa.q_norm.weight.astype(mx.float32)).reshape(1, hd, 1)
            kn = (1.0 + fa.k_norm.weight.astype(mx.float32)).reshape(1, hd, 1)
            Wq_addr = (Wq_all[:, :hd, :] * qn).reshape(-1, D)
            Wq_gate = Wq_all[:, hd:, :].reshape(-1, D)
            Wk = (matrix(fa.k_proj).reshape(hkv, hd, D) * kn).reshape(-1, D)
            Wv = matrix(fa.v_proj)
            Widx = matrix(fa.indexer.index_qk_proj)
            Gm = (
                _frob_gram_mx(Wq_addr)
                + 0.5 * _frob_gram_mx(Wq_gate)
                + _frob_gram_mx(Wk)
                + _frob_gram_mx(Wv)
                + _frob_gram_mx(Widx)
            ) / 4.5

        # 2. Mode-Transition Router read door (centered across 256 experts!)
        W_gate = matrix(b.mlp.gate)  # (256, D)
        W_rc = W_gate - mx.mean(W_gate, axis=0, keepdims=True)
        Gr = _frob_gram_mx(W_rc)

        # 3. Shared-MLP read doors
        W_sh_g = matrix(b.mlp.shared_expert.gate_proj)
        W_sh_u = matrix(b.mlp.shared_expert.up_proj)
        W_sh_gt = matrix(b.mlp.shared_expert_gate)
        Gs = (_frob_gram_mx(W_sh_g) + _frob_gram_mx(W_sh_u) + _frob_gram_mx(W_sh_gt)) / 3.0

        mx.eval(Gm, Gr, Gs)
        G_mix.append(np.asarray(Gm).astype(np.float32))
        G_router.append(np.asarray(Gr).astype(np.float32))
        G_sh.append(np.asarray(Gs).astype(np.float32))
        net.layers[r] = None
        if (r + 1) % 10 == 0:
            mx.clear_cache()

    # 4. Terminal Exit Gram G_exit (`lm_head` or tied `embed_tokens`, streamed in 16k chunks!)
    lm_mod = net.embed_tokens if e.model.args.tie_word_embeddings else e.model.lm_head
    V = lm_mod.weight.shape[0]
    G_ex_acc = mx.zeros((D, D), dtype=mx.float32)
    n2_ex = 0.0
    for st in range(0, V, 16384):
        wb = matrix(lm_mod, st, min(V, st + 16384))
        G_ex_acc = G_ex_acc + (wb.T @ wb)
        n2_ex += float(mx.sum(wb * wb).item())
        mx.eval(G_ex_acc)
    G_exit = np.asarray(0.5 * (G_ex_acc + G_ex_acc.T) * (float(D) / max(n2_ex, 1e-24))).astype(np.float32)
    del G_ex_acc, e
    gc.collect()
    mx.clear_cache()

    # Exact 4-stream Jacobian pullbacks back to every layer l = 0..39!
    G_place_pull = np.zeros((40, D, D), dtype=np.float32)
    G_router_pull = np.zeros((40, D, D), dtype=np.float32)
    G_sh_pull = np.zeros((40, D, D), dtype=np.float32)
    G_exit_pull = np.zeros((40, D, D), dtype=np.float32)

    for l in range(40):
        mi_l = mean_mi[l]  # (4,)
        # Exit pullback for layer l
        tau_ex = np.sum(mi_l[:, None] * fgain_exit, axis=0)  # (D,)
        G_exit_pull[l] = (tau_ex[:, None] * G_exit) * tau_ex[None, :]
        # Downstream block consumers r = l+1..39
        acc_p = np.zeros((D, D), dtype=np.float32)
        acc_r = np.zeros((D, D), dtype=np.float32)
        acc_s = np.zeros((D, D), dtype=np.float32)
        for r in range(l + 1, 40):
            tau_a = np.sum(mi_l[:, None] * mean_again[r], axis=0)  # (D,)
            tau_m = np.sum(mi_l[:, None] * mean_mgain[r], axis=0)  # (D,)
            acc_p += (tau_a[:, None] * G_mix[r]) * tau_a[None, :]
            acc_r += (tau_m[:, None] * G_router[r]) * tau_m[None, :]
            acc_s += (tau_m[:, None] * G_sh[r]) * tau_m[None, :]
        G_place_pull[l] = acc_p
        G_router_pull[l] = acc_r
        G_sh_pull[l] = acc_s

    # Match terminal exit scale naturally to single-step L38 downstream consumer trace
    # so L39 has zero artificial cliff while keeping exact relative geometry!
    tr_38 = float(np.trace(G_place_pull[38] + G_router_pull[38] + G_sh_pull[38]))
    tr_ex39 = max(float(np.trace(G_exit_pull[39])), 1e-12)
    exit_scale = tr_38 / tr_ex39
    print(
        f"[Pullbacks] built in {time.monotonic() - t0:.1f}s | "
        f"tr(place+router+sh)[L0]={np.trace(G_place_pull[0]+G_router_pull[0]+G_sh_pull[0]):.3f} "
        f"[L20]={np.trace(G_place_pull[20]+G_router_pull[20]+G_sh_pull[20]):.3f} "
        f"[L38]={tr_38:.3f} | raw tr(exit)[L39]={tr_ex39:.3f} -> exit_scale={exit_scale:.3f}",
        flush=True,
    )

    out = dict(
        G_place_pull=G_place_pull,
        G_router_pull=G_router_pull,
        G_sh_pull=G_sh_pull,
        G_exit_pull=G_exit_pull,
        exit_scale=np.array(exit_scale, dtype=np.float32),
    )
    np.savez(cache_p, **out)
    return out


def _spstrf_one(K_mat, diag_floor=1e-4):
    """Exact C/Fortran LAPACK pivoted Cholesky Schur residuals for one 512x512 expert Gram."""
    M = K_mat.shape[0]
    d0 = np.maximum(np.diag(K_mat), 0.0)
    if float(d0.max()) <= 1e-24:
        return np.zeros(M, dtype=np.float32)
    # Symmetrize + tiny diagonal floor so all 512 channels get exact positive tie-broken residuals
    K = 0.5 * (K_mat + K_mat.T)
    K[np.diag_indices(M)] = d0 * (1.0 + diag_floor) + 1e-20 * float(d0.mean())
    c, piv, rank, _ = lapack.spstrf(K, lower=1, tol=1e-15, overwrite_a=1)
    schur = np.zeros(M, dtype=np.float32)
    if rank > 0:
        d_c = np.diag(c)[:rank]
        schur[piv[:rank] - 1] = (d_c * d_c).astype(np.float32)
    return schur


def score_all_channels(sdir, pullbacks, *, cond_route=True, tag_suffix="cond"):
    """Compute per-channel (40, 256, 512) consumer pullback & Pivoted-Schur scores (~35s!).

    When `cond_route=True` (default):
      1. Applies exact within-layer per-token `med(rms_h) / rms_h(t)` sink
         normalization (cures the 20,000x L36-39 massive-activation sink hijack
         while preserving exact inter-layer 4-stream Jacobian pullback scale!).
      2. Normalizes each expert's activation Gram conditionally on when that
         expert is actually routed (`1 / sum(w_e^2)` instead of `1 / N_tok`),
         protecting rare math/code/logic specialist experts from being starved
         by frequent punctuation/surface experts!
    """
    score_p = IMP_OUT / f"channel_scores_{tag_suffix}_coherent.npz"
    if score_p.exists():
        with np.load(score_p) as f:
            return {k: f[k] for k in f.files}

    t0 = time.monotonic()
    meta = load(sdir / "meta.json")
    if meta.get("ragged"):
        lens = [int(L) for L in meta["lens"]]
        n_tok = int(sum(lens))
        pos_ok = np.concatenate([(np.arange(L) > 0).astype(np.float32) for L in lens])
    else:
        seq_len = int(meta["seq_len"])
        n_trails = int(meta["n_trails"])
        n_tok = n_trails * seq_len
        pos_ok = ((np.arange(n_tok) % seq_len) > 0).astype(np.float32)
    inv_n = 1.0 / float(pos_ok.sum())

    exit_scale = float(pullbacks["exit_scale"])
    S_place = np.zeros((40, 256, 512), dtype=np.float32)
    S_router = np.zeros((40, 256, 512), dtype=np.float32)
    S_sh = np.zeros((40, 256, 512), dtype=np.float32)
    S_exit = np.zeros((40, 256, 512), dtype=np.float32)
    S_schur = np.zeros((40, 256, 512), dtype=np.float32)
    S_marg = np.zeros((40, 256, 512), dtype=np.float32)

    e = fast_resident()
    mx.set_cache_limit(256 << 20)
    net = e.model.model

    with ThreadPoolExecutor(max_workers=6) as pool:
        for l in range(40):
            fast_ram_guard(14.5)
            b = net.layers[l]
            sw = b.mlp.switch_mlp

            with np.load(sdir / f"L{l}.npz") as f:
                x_q = f["x_q"]
                x_s = f["x_s"]
                ix_np = f["ix"].astype(np.int32)  # (N_tok, 8)
                w_raw = f["w"].astype(np.float32)
                rms_h = f["rms_h"].astype(np.float32)

            # Exact within-layer relative per-token sink cure (median=1.0 -> zero layer distortion!)
            med_rms = float(np.median(rms_h[pos_ok > 0]))
            tok_rel = np.where(
                pos_ok > 0,
                np.clip(med_rms / np.maximum(rms_h, 1e-4), 0.0, 4.0),
                0.0,
            ).astype(np.float32)
            w_np = w_raw * tok_rel[:, None]

            x_gpu = unpack_int8_g64(mx.array(x_q), mx.array(x_s), out_dtype=mx.bfloat16)
            mx.eval(x_gpu)

            # Group token hits by expert
            flat_ix = ix_np.ravel()
            order = np.argsort(flat_ix, kind="stable")
            splits = np.cumsum(np.bincount(flat_ix, minlength=256))[:-1]
            rows = np.split(order, splits)
            w_flat = w_np.ravel()
            w_raw_flat = (w_raw * pos_ok[:, None]).ravel()

            Gp_mx = mx.array(pullbacks["G_place_pull"][l])
            Gr_mx = mx.array(pullbacks["G_router_pull"][l])
            Gs_mx = mx.array(pullbacks["G_sh_pull"][l])
            Ge_mx = mx.array(pullbacks["G_exit_pull"][l])
            Gtot_mx = Gp_mx + Gr_mx + Gs_mx + exit_scale * Ge_mx
            mx.eval(Gp_mx, Gr_mx, Gs_mx, Ge_mx, Gtot_mx)

            # Sweep 256 experts in batches of 16 on GPU with ONE Metal sync per batch (16x fewer syncs!)
            futs = []
            for st in range(0, 256, 16):
                sub = list(range(st, st + 16))
                g_m, u_m, d_m = _dequant_experts(sw, sub)  # (16, 512, D) f32

                qp = mx.maximum(mx.sum((d_m @ Gp_mx) * d_m, axis=-1), 0.0)
                qr = mx.maximum(mx.sum((d_m @ Gr_mx) * d_m, axis=-1), 0.0)
                qs = mx.maximum(mx.sum((d_m @ Gs_mx) * d_m, axis=-1), 0.0)
                qe = mx.maximum(mx.sum((d_m @ Ge_mx) * d_m, axis=-1), 0.0)
                K_out = (d_m @ Gtot_mx) @ mx.swapaxes(d_m, -1, -2)

                eval_list = [qp, qr, qs, qe]
                batch_meta = []
                for j, ex in enumerate(sub):
                    r_idx = rows[ex]
                    if len(r_idx) == 0:
                        continue
                    we = w_flat[r_idx]
                    ok = we > 0.0
                    if not ok.any():
                        continue
                    tok_i = (r_idx[ok] // 8).astype(np.int32)
                    we_ok = we[ok]
                    # Conditional-on-route normalization: divide by sum(w_raw^2) (with tiny floor for 1-hit noise)
                    # OR unconditional 1/N_tok!
                    if cond_route:
                        w_sum2 = float(np.sum(w_raw_flat[r_idx[ok]] ** 2))
                        # Scale by (mean_route_w2 = 8/256 / 8 ~ 1/256) so units match unconditional scale!
                        norm_e = (1.0 / max(w_sum2, 1e-6)) * (1.0 / 256.0)
                    else:
                        norm_e = inv_n
                    we_mx = mx.array(we_ok, dtype=mx.float32)[:, None]
                    xe = x_gpu[mx.array(tok_i)].astype(mx.float32)
                    t_pre = xe @ g_m[j].T
                    z = (t_pre * mx.sigmoid(t_pre) * (xe @ u_m[j].T)) * we_mx
                    G_act = (z.T @ z) * norm_e
                    ez2 = mx.maximum(mx.diagonal(G_act), 0.0)
                    K_e = G_act * K_out[j]
                    bi = len(eval_list)
                    eval_list.extend([ez2, K_e])
                    batch_meta.append((j, ex, bi))

                mx.eval(*eval_list)
                qp_np = np.asarray(eval_list[0])
                qr_np = np.asarray(eval_list[1])
                qs_np = np.asarray(eval_list[2])
                qe_np = np.asarray(eval_list[3])
                for j, ex, bi in batch_meta:
                    ez2_np = np.asarray(eval_list[bi])
                    S_place[l, ex] = ez2_np * qp_np[j]
                    S_router[l, ex] = ez2_np * qr_np[j]
                    S_sh[l, ex] = ez2_np * qs_np[j]
                    S_exit[l, ex] = ez2_np * qe_np[j]
                    S_marg[l, ex] = ez2_np * (qp_np[j] + qr_np[j] + qs_np[j] + exit_scale * qe_np[j])
                    futs.append((ex, pool.submit(_spstrf_one, np.asarray(eval_list[bi + 1]))))
                del eval_list, g_m, u_m, d_m, K_out

            for ex, fut in futs:
                S_schur[l, ex] = fut.result()

            net.layers[l] = None
            del x_gpu, futs, Gp_mx, Gr_mx, Gs_mx, Ge_mx, Gtot_mx
            if (l + 1) % 8 == 0 or l == 0:
                print(
                    f"  [Score:{tag_suffix}] L{l:02d} {time.monotonic() - t0:.1f}s | "
                    f"mean_marg={S_marg[l].mean():.4e} mean_schur={S_schur[l].mean():.4e} "
                    f"schur/marg={S_schur[l].sum()/max(S_marg[l].sum(),1e-24):.3f}",
                    flush=True,
                )

    del e
    gc.collect()
    mx.clear_cache()

    out = dict(
        S_place=S_place,
        S_router=S_router,
        S_sh=S_sh,
        S_exit=S_exit,
        S_schur=S_schur,
        S_marg=S_marg,
    )
    np.savez_compressed(score_p, **out)
    print(f"[Score:{tag_suffix}] COMPLETE in {time.monotonic() - t0:.1f}s -> {score_p}", flush=True)
    return out


def _log_std_sigmoid(x):
    """Dispersion-free scale-invariant `(0, 1)` coordinate (`rcore_unified_geometry_core.py`)."""
    xf = np.maximum(x.astype(np.float64), 0.0)
    nz = xf > 0
    if not nz.any():
        return np.zeros_like(xf, dtype=np.float64)
    m = float(xf[nz].mean())
    if m <= 1e-30:
        return np.zeros_like(xf, dtype=np.float64)
    lx = np.log1p(xf / m)
    sd = float(lx[nz].std())
    if sd <= 1e-12:
        return np.where(nz, 0.5, 0.0)
    z = (lx - float(lx[nz].mean())) / sd
    s = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
    return np.where(nz, s, 0.0)


def _apply_backward_parent_veto_closure(
    keep_mask, score_3d, map_npz, *, active_thresh=128, min_parent_k=64
):
    """Walk backward in continuous `dag_rung` order: protect #1 causal Opener & #1 Veto!

    For every kept expert retaining >= `active_thresh` channels (active branch), ensure its
    #1 causal routed Opener AND #1 causal routed Veto (from 100%-conserved
    tree map) retain at least `min_parent_k` top channels, then
    trim the lowest-scoring unprotected channels to preserve EXACT global budget!
    """
    target_keep = int(keep_mask.sum())
    with np.load(map_npz) as tm:
        node_index = tm["node_index"]
        dag_rung = tm["dag_rung"]
        top_open_node = tm["top_open_node"]
        top_open_val = tm["top_open_val"]
        top_veto_node = tm["top_veto_node"]
        top_veto_val = tm["top_veto_val"]

    ex_mask = node_index[:, 0] == 4
    ex_rungs = dag_rung[ex_mask].reshape(40, 256)
    # Order all 10,240 experts by continuous `dag_rung` DESCENDING (true logical depth!)
    order = np.argsort(-ex_rungs.ravel())
    keep = keep_mask.copy()
    protected = np.zeros_like(keep, dtype=bool)
    n_protected_parents = 0

    for flat_id in order:
        r, ex = divmod(int(flat_id), 256)
        if int(keep[r, ex].sum()) < active_thresh:
            continue
        # Protect #1 routed Opener (val > 0) and #1 routed Veto (val < 0)
        for nodes_arr, vals_arr, is_open in (
            (top_open_node[r, ex], top_open_val[r, ex], True),
            (top_veto_node[r, ex], top_veto_val[r, ex], False),
        ):
            for k in range(len(nodes_arr)):
                gid = int(nodes_arr[k])
                v = float(vals_arr[k])
                if gid < 0 or node_index[gid, 0] != 4:
                    continue
                if (is_open and v <= 0.0) or ((not is_open) and v >= 0.0):
                    continue
                lp, ep = int(node_index[gid, 1]), int(node_index[gid, 2])
                if int(keep[lp, ep].sum()) < min_parent_k:
                    top_ch = np.argsort(-score_3d[lp, ep])[:min_parent_k]
                    keep[lp, ep, top_ch] = True
                    protected[lp, ep, top_ch] = True
                    n_protected_parents += 1
                else:
                    # Still mark its top `min_parent_k` channels protected from trimming
                    top_ch = np.argsort(-score_3d[lp, ep])[:min_parent_k]
                    protected[lp, ep, top_ch] = True
                break

    # Trim lowest-scoring UNPROTECTED kept channels to hit exact `target_keep`!
    excess = int(keep.sum()) - target_keep
    if excess > 0:
        cand = np.flatnonzero((keep & (~protected)).ravel())
        if len(cand) >= excess:
            cand_scores = score_3d.ravel()[cand]
            drop_rel = np.argpartition(cand_scores, excess)[:excess]
            keep.ravel()[cand[drop_rel]] = False
    return keep, n_protected_parents


def build_tree_rung_masks(scores, map_npz, cuts=(0.25, 0.35, 0.50), *, prefix="nt_cond"):
    """Build exact global Tree-Rung masks (ZERO flat layer quotas!) & print full diagnostics."""
    with np.load(map_npz) as tm:
        node_index = tm["node_index"]
        rev_value = tm["rev_value"]
        fan_out = tm["fan_out"]
        ex_mask = node_index[:, 0] == 4
        ex_rev = rev_value[ex_mask].reshape(40, 256)
        ex_fan = fan_out[ex_mask].reshape(40, 256)

    S_place = scores["S_place"]
    S_router = scores["S_router"]
    S_sh = scores["S_sh"]
    S_exit = scores["S_exit"]
    S_schur = scores["S_schur"]

    # Macro Tree Backbone score per channel: rev_value * (1 + fan_out) * channel's non-redundant share
    # plus direct terminal exit coupling (naturally keeps L39's essential logit channels!)
    exp_schur_sum = np.maximum(S_schur.sum(axis=-1, keepdims=True), 1e-24)
    ch_share = S_schur / exp_schur_sum
    S_backbone = (ex_rev * (1.0 + ex_fan))[:, :, None] * ch_share

    # 1) Pure physical consumer-weighted Pivoted-Cholesky Schur score (`S_schur` — 0 hyperparameters!)
    #    Note: S_schur is already in exact dimensionless 4-stream consumer perturbation units across L0..39!
    score_schur = S_schur.astype(np.float64)

    # 2) Full 4-Role Probabilistic Union `OR` normalized by active-role count (fair at L39 where
    #    no downstream L40+ mixer/router exists — matches rcore_unified_geometry_core.py:128!):
    #      U_norm = 1 - (prod_{active k} (1 - R_k^2))^(1 / n_active)
    R_place = _log_std_sigmoid(S_place)
    R_router = _log_std_sigmoid(S_router)
    R_schur = _log_std_sigmoid(S_schur)
    R_back_a = _log_std_sigmoid(S_backbone)
    R_back_b = _log_std_sigmoid(S_exit)
    R_tree = np.power(0.5 * (R_back_a**4 + R_back_b**4), 0.25)

    # Layer-level active indicator (at L39, S_place==0 and S_router==0, so n_active=2 instead of 4)
    has_p = (S_place.max(axis=(1, 2), keepdims=True) > 0).astype(np.float64)
    has_r = (S_router.max(axis=(1, 2), keepdims=True) > 0).astype(np.float64)
    n_act = has_p + has_r + 2.0
    comp_prod = (
        np.where(has_p > 0, 1.0 - R_place**2, 1.0)
        * np.where(has_r > 0, 1.0 - R_router**2, 1.0)
        * (1.0 - R_schur**2)
        * (1.0 - R_tree**2)
    )
    score_union4 = 1.0 - np.power(np.maximum(comp_prod, 1e-30), 1.0 / n_act)
    # Tie-break smoothly by continuous Schur residual within identical saturation tails
    score_union4 = score_union4 + 1e-6 * R_schur

    # 3) Pure Caveman-Genius Reasoning-Core Union (`nt_*_core`):
    #    Uses R_place (Cross-Word Working Memory) + R_router (Mode-Transition Hinges) +
    #    R_schur (Twin-Deduplicated Residual) + R_backbone (Conserved Tree Fan-Out) —
    #    ZERO terminal S_exit vocabulary-memorization bias!
    #    Keep exact global 4-term OR (without L39 2x inflation) so L39 naturally keeps
    #    only its truly essential non-redundant Schur + Backbone channels (~15-25%) while
    #    investing maximum capacity in L00-L26 reasoning & planning-to-math trunks!
    score_core = 1.0 - (
        (1.0 - R_place**2)
        * (1.0 - R_router**2)
        * (1.0 - R_schur**2)
        * (1.0 - R_back_a**2)
    ) + 1e-6 * R_schur

    # Print layer-by-layer raw score profile BEFORE masking (verify 58x bias is cured!)
    print("\n=== Layer-by-Layer Consumer Pullback & Schur Profile (L00..L39) ===", flush=True)
    for l in range(0, 40, 4):
        print(
            f"  L{l:02d}..L{l+3:02d}: "
            f"place={S_place[l:l+4].mean():.3e} router={S_router[l:l+4].mean():.3e} "
            f"exit={S_exit[l:l+4].mean():.3e} schur={S_schur[l:l+4].mean():.3e}",
            flush=True,
        )

    summary = {}
    for name, sc in (
        (f"{prefix}_schur", score_schur),
        (f"{prefix}_union4", score_union4),
        (f"{prefix}_core", score_core),
    ):
        summary[name] = {}
        flat = sc.ravel()
        total = flat.size
        for cut in cuts:
            n_keep = int(round(total * (1.0 - cut)))
            thr_idx = total - n_keep
            part = np.argpartition(flat, thr_idx)
            keep = np.zeros(total, dtype=bool)
            keep[part[thr_idx:]] = True
            keep_3d = keep.reshape(40, 256, 512)
            # Apply Backward Primary Parent/Veto Closure along continuous `dag_rung`!
            # Bit-identical (128, 64) for cut <= 0.50; proportional scaling for extreme cuts (75%..97%)
            scale = min(1.0, (1.0 - cut) / 0.50)
            active_thresh = max(16, int(round(128 * scale)))
            min_parent_k = max(8, int(round(64 * scale)))
            keep_closed, n_prot = _apply_backward_parent_veto_closure(
                keep_3d, sc, map_npz, active_thresh=active_thresh, min_parent_k=min_parent_k
            )
            drop_3d = ~keep_closed
            pct = int(round(cut * 100))
            out_p = IMP_OUT / f"{name}_{pct}.npz"
            np.savez_compressed(out_p, drop=drop_3d)

            # Layer-by-layer kept fraction diagnostics
            kept_per_layer = keep_closed.mean(axis=(1, 2))
            zero_exp = int((keep_closed.sum(axis=-1) == 0).sum())
            full_exp = int((keep_closed.sum(axis=-1) == 512).sum())
            bands = {
                "L00-09": round(float(kept_per_layer[0:10].mean()), 3),
                "L10-19": round(float(kept_per_layer[10:20].mean()), 3),
                "L20-25": round(float(kept_per_layer[20:26].mean()), 3),
                "L26": round(float(kept_per_layer[26]), 3),
                "L27-35": round(float(kept_per_layer[27:36].mean()), 3),
                "L36-39": round(float(kept_per_layer[36:40].mean()), 3),
                "L39": round(float(kept_per_layer[39]), 3),
            }
            summary[name][f"cut_{pct}"] = dict(
                path=str(out_p),
                actual_drop=round(float(drop_3d.mean()), 5),
                n_protected_parents=n_prot,
                zeroed_experts=zero_exp,
                full_experts=full_exp,
                kept_min_layer=round(float(kept_per_layer.min()), 3),
                kept_max_layer=round(float(kept_per_layer.max()), 3),
                bands=bands,
                kept_per_layer=[round(float(x), 3) for x in kept_per_layer],
            )
            print(
                f"[{name} | {pct}% cut] drop={drop_3d.mean():.4f} prot_parents={n_prot} "
                f"zero_exp={zero_exp} minL={kept_per_layer.min():.3f} maxL={kept_per_layer.max():.3f} "
                f"bands={bands}",
                flush=True,
            )

    save(IMP_OUT / f"masks_summary_{prefix}.json", summary)
    return summary


def _select_global_tiles(score_3d: np.ndarray, total_channels: int, tile: int) -> np.ndarray:
    """Select exact global top `total_channels // tile` tiles across all (40, 256) experts.

    Zero layer quotas, zero per-expert caps. Inside each expert, channels are sorted
    descending so keeping `k_e` tiles always selects the exact top `k_e * tile` channels.
    Returns `drop_3d` (40, 256, 512) bool with exact `(~drop_3d).sum() == total_channels`.
    """
    L, E, W = score_3d.shape
    assert W % tile == 0 and total_channels % tile == 0, (W, total_channels, tile)
    n_slots = W // tile
    n_tiles_keep = total_channels // tile
    ord_c = np.argsort(-score_3d, axis=2)
    s_ord = np.take_along_axis(score_3d, ord_c, axis=2)
    t_scores = s_ord.reshape(L, E, n_slots, tile).sum(axis=3)  # (L, E, n_slots)
    flat = t_scores.ravel()
    top = np.argpartition(flat, flat.size - n_tiles_keep)[-n_tiles_keep:]
    t_keep = np.zeros(flat.size, dtype=bool)
    t_keep[top] = True
    n_t_e = t_keep.reshape(L, E, n_slots).sum(axis=2)  # (L, E)
    drop = np.ones((L, E, W), dtype=bool)
    for l in range(L):
        for ex in np.flatnonzero(n_t_e[l] > 0):
            drop[l, ex, ord_c[l, ex, : int(n_t_e[l, ex]) * tile]] = False
    assert int((~drop).sum()) == int(total_channels), (int((~drop).sum()), total_channels)
    return drop


def _select_layer_budget_tiles(score_3d: np.ndarray, layer_tiles: np.ndarray, tile: int) -> np.ndarray:
    """Select exact `layer_tiles[l]` tiles within each layer `l` using `score_3d[l]`."""
    L, E, W = score_3d.shape
    assert W % tile == 0 and len(layer_tiles) == L
    n_slots = W // tile
    drop = np.ones((L, E, W), dtype=bool)
    for l in range(L):
        k_l = int(layer_tiles[l])
        if k_l <= 0:
            continue
        ord_c = np.argsort(-score_3d[l], axis=1)
        s_ord = np.take_along_axis(score_3d[l], ord_c, axis=1)
        t_scores = s_ord.reshape(E, n_slots, tile).sum(axis=2)
        flat = t_scores.ravel()
        k_use = min(k_l, flat.size)
        top = np.argpartition(flat, flat.size - k_use)[-k_use:]
        t_keep = np.zeros(flat.size, dtype=bool)
        t_keep[top] = True
        n_t_e = t_keep.reshape(E, n_slots).sum(axis=1)
        for ex in np.flatnonzero(n_t_e > 0):
            drop[l, ex, ord_c[ex, : int(n_t_e[ex]) * tile]] = False
    return drop


def build_conserved_tree_masks(
    scores_cond: dict,
    map_npz: Path,
    *,
    total_channels: int = 166400,
    tiles=(8, 16, 32),
    prefix: str = "nt_unified",
) -> dict:
    """Build zero-quota unified Conserved Neuron-Tree masks + matched controls at exact `<3B` budget.

    Unified Laws (ZERO layer quotas, ZERO hardcoded bands, ZERO task token weights):
      1. `Law1_ConservedTree`:
           V(l, e, c) = rev_value(l, e) * (S_schur_cond(l, e, c) / sum_c' S_schur_cond(l, e, c'))
         Exact total conserved causal tree credit distributed across each expert's channels.
      2. `Law2_CondSchurNorm_Tree`:
           V(l, e, c) = rev_value(l, e) * (S_schur_cond(l, e, c) / mean_{e',c'} S_schur_cond(l, e', c'))
         Combines recursive tree value with within-layer conditional consumer importance
         without double-counting depth.

    Matched Sanity Controls (exact same `total_channels` = `166,400` -> `2.986B`):
      3. `Ctrl_FlatLayer`: uniform `total_channels / 40` per layer using `S_schur_cond`.
      4. `Ctrl_ReversedDepth`: exact `Law1` per-layer budgets reversed (`L00 <-> L39`).
    """
    IMP_OUT.mkdir(parents=True, exist_ok=True)
    with np.load(map_npz) as tm:
        ni = tm["node_index"]
        ex_m = ni[:, 0] == 4
        rv = tm["rev_value"][ex_m].reshape(40, 256).astype(np.float64)
        dr = tm["dag_rung"][ex_m].reshape(40, 256).astype(np.float64)
        rw2 = tm["route_w2"].astype(np.float64)

    ss_c = np.maximum(scores_cond["S_schur"].astype(np.float64), 0.0)
    ch_share = ss_c / np.maximum(ss_c.sum(axis=2, keepdims=True), 1e-24)
    law1 = rv[:, :, None] * ch_share

    # Pure downstream causal credit (strips +1.0 dead-leaf self-credit) in L2 amplitude units:
    dc = np.maximum(rv - 1.0, 0.0)
    law3 = np.sqrt(dc)[:, :, None] * ch_share

    ss_c_norm = ss_c / np.maximum(ss_c.mean(axis=(1, 2), keepdims=True), 1e-24)
    law2 = rv[:, :, None] * ss_c_norm

    summary = {}
    for tile in tiles:
        n_tot_tiles = total_channels // tile
        drop_law1 = _select_global_tiles(law1, total_channels, tile)
        drop_law2 = _select_global_tiles(law2, total_channels, tile)
        drop_law3 = _select_global_tiles(law3, total_channels, tile)

        # Matched Control 1: Flat per-layer budget (exact sum == n_tot_tiles)
        base_t = n_tot_tiles // 40
        flat_tiles = np.full(40, base_t, dtype=np.int32)
        flat_tiles[: n_tot_tiles - int(flat_tiles.sum())] += 1
        drop_flat = _select_layer_budget_tiles(ss_c_norm, flat_tiles, tile)

        # Matched Control 2: Law1 per-layer budgets reversed (L00 <-> L39)
        law1_layer_tiles = ((~drop_law1).sum(axis=(1, 2)) // tile).astype(np.int32)
        rev_tiles = law1_layer_tiles[::-1].copy()
        drop_rev = _select_layer_budget_tiles(law1, rev_tiles, tile)

        arms = [
            (f"{prefix}_law1_t{tile}", drop_law1),
            (f"{prefix}_law2_t{tile}", drop_law2),
            (f"{prefix}_law3_sqrtdc_t{tile}", drop_law3),
            (f"{prefix}_ctrl_flat_t{tile}", drop_flat),
            (f"{prefix}_ctrl_rev_t{tile}", drop_rev),
        ]
        for name, drop in arms:
            keep = ~drop
            n_ch = keep.sum(axis=2)
            assert int(n_ch.sum()) == int(total_channels), (name, int(n_ch.sum()), total_channels)
            out_p = IMP_OUT / f"{name}.npz"
            np.savez_compressed(out_p, drop=drop)
            kl = n_ch.mean(axis=1) / 512.0 * 100.0
            el = (n_ch > 0).sum(axis=1)
            live_mass = float((rw2 * (n_ch > 0)).sum() / max(rw2.sum(), 1e-24)) * 100.0
            mean_rung = float((dr * n_ch).sum() / max(float(n_ch.sum()), 1.0))
            ch_live = n_ch[n_ch > 0]
            bands = [round(float(kl[i : i + 8].mean()), 2) for i in range(0, 40, 8)]
            ebands = [round(float(el[i : i + 8].mean()), 1) for i in range(0, 40, 8)]
            rec = dict(
                path=str(out_p),
                tile=int(tile),
                total_channels=int(n_ch.sum()),
                keep_pct=round(float(keep.mean() * 100.0), 3),
                bands_pct=bands,
                live_experts_bands=ebands,
                live_route_mass_pct=round(live_mass, 2),
                mean_kept_dag_rung=round(mean_rung, 3),
                ch_per_live_med=int(np.median(ch_live)) if ch_live.size else 0,
                ch_per_live_p90=int(np.percentile(ch_live, 90)) if ch_live.size else 0,
                kept_per_layer_pct=[round(float(x), 3) for x in kl],
            )
            summary[name] = rec
            print(
                f"[{name:<26}] tile={tile:2d} kept={bands} liveE={ebands} "
                f"mass={live_mass:5.1f}% rung={mean_rung:.2f} medC={rec['ch_per_live_med']:3d}",
                flush=True,
            )

    save(IMP_OUT / f"masks_summary_{prefix}.json", summary)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trails", default=str(FAST_OUT / "trails/native_think_n64_T256.npy"))
    p.add_argument("--map", default=str(FAST_OUT / "tree_map/tree_map_coherent.npz"))
    p.add_argument("--n-trails", type=int, default=64)
    p.add_argument("--snap-tag", default="native_think")
    p.add_argument("--snap-dir", default=None)
    p.add_argument("--mode", choices=["cond", "uncond"], default="uncond")
    p.add_argument("--prefix", default="nt_think")
    p.add_argument("--cuts", type=float, nargs="+", default=[0.25, 0.35, 0.50])
    args = p.parse_args()

    with worker():
        t0 = time.monotonic()
        map_tag = Path(args.map).stem.replace("tree_map_", "")
        sdir = Path(args.snap_dir) if args.snap_dir else build_parent_snapshot(args.trails, args.snap_tag, n_trails=args.n_trails)
        fgain_exit = _compute_exit_fgain(args.trails, n_seq=32, bs=16, tag=f"{args.snap_tag}_{map_tag}")
        pullbacks = build_consumer_pullbacks(args.map, fgain_exit, tag=f"{args.snap_tag}_{map_tag}")
        cond = args.mode == "cond"
        scores = score_all_channels(sdir, pullbacks, cond_route=cond, tag_suffix=f"{args.prefix}_{args.mode}")
        build_tree_rung_masks(
            scores, args.map, cuts=tuple(args.cuts),
            prefix=args.prefix,
        )
        print(f"Stage 2A ({args.prefix}/{args.mode}) COMPLETE in {time.monotonic() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
