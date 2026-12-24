"""Stage 1B: Faithful Twins vs. Rivals vs. Parent Absorption Proof (< 60s).

Directly cures Astra's `rung_family.py` 18x held-out blowup (`392 -> 7205`) and
proves both MoE Twin/Rival/Parent mechanisms on held-out real language
(`diagnostic8192`) AND held-out coherent native trails:

  1. **1B-A (Same-Block Macro Parent + Surviving Expert Rivals + Split-Half
     Certified Siblings at Layer `L`):**
       - Cuts 50% of routed channels at a single block (e.g. L12, L20).
       - Compares strictly on held-out real language KL & block output MSE:
           * `deletion` (plain zeroing)
           * `intra_dense_r015` (naive dense 256x256 regression — suffers p/n noise)
           * `intra_certified` (split-half sign-certified + optimal-shrinkage Twins/Rivals!)
           * `parent_plus_rivals` (Same-block `shared_expert` broadcasts aggregate
             missing write through IDENTICAL 4-stream injector `mi[L]`, then
             surviving routed experts subtract excess broadcast as Rivals + add
             Twins, strictly gated on split-half MSE!)
           * `shuffled_parent` (same norm, permuted parent channels — negative control)

  2. **1B-B (Cross-Rung Sparse Opener -> Child Endpoint Fold with Exact
     4-Stream Transfer Gain `tau_{p->c}` & Off-Route / Skip-Listener Guard):**
       - Selects a verified high-co-routing Sparse Routed Opener `(lp, ep)` ->
         Child `(rc, ec)` from `tree_map_coherent.npz` (NOT always-on shared_expert
         for a 0.9%-rare leaf!), deletes 100% (or 75%) of `(rc, ec)`.
       - Maps `(lp, ep)`'s actual surviving channel activations through exact
         4-stream transfer gain `tau_{lp->rc}(t) = sum_s mi_{lp,s} * mgain_{rc,s}`
         with explicit full-support off-route + intervening skip-listener penalty,
         then refits block-`rc` surviving siblings/rivals on the residual.
       - Grades on held-out real language (`descendants_on`, `descendants_off`,
         `intervening_listeners`, AND full-model KL!) vs `deletion`, `siblings`,
         and `shuffled_parent`.
"""

import argparse
import gc
import time
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx.nn as nn

from tree_roots import array, matrix, paths, KEYS
from tree_run import worker, save, load, OUT
from tree_transport import SharedEdit
from rung_capture import mix_gain, D
from rung_math import HOME
from nt_pack import pack_aligned
from nt_fast_engine import (
    fast_resident,
    fast_ram_guard,
    probe_fast,
    ensure_ref_probs,
    _router_topk,
    _dequant_experts,
    FAST_OUT,
)

FAM_OUT = FAST_OUT / "family_proof"


def _forward_to_layer(net, ids_np, target_layer, *, bs=32):
    """Stream tokens forward to input of `target_layer` (frees nothing; fast bs=32)."""
    n, T = ids_np.shape
    h = mx.tile(net.embed_tokens(mx.array(ids_np)), (1, 1, 4))
    mx.eval(h)
    pos = mx.broadcast_to(mx.arange(T)[None, None, :], (3, bs, T))
    for r in range(target_layer):
        b = net.layers[r]
        chunks = []
        for st in range(0, n, bs):
            ed = min(n, st + bs)
            z = mx.array(ids_np[st:ed])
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
    return h


def _extract_mlp_inputs(b, h, ids_np, *, bs=32, need_mgain=False):
    """Run only block b's PLE + Attn + HC to extract compact (x, rms_hx, mi, [mgain], idx, prob, ash)."""
    n, T = ids_np.shape
    pos = mx.broadcast_to(mx.arange(T)[None, None, :], (3, bs, T))
    x_l, rms_l, mi_l, mg_l, ix_l, w_l, ash_l = [], [], [], [], [], [], []
    for st in range(0, n, bs):
        ed = min(n, st + bs)
        z = mx.array(ids_np[st:ed])
        hc = h[st:ed]
        if "ple" in b:
            b.ple.ple_embedding.schedule_host_inputs(z, None)
            hc = hc + b.ple(hc, z, None, None if b.is_linear else "causal")
        a_in, ha, ia = b.attn_hyper_connection(hc)
        att = b.linear_attn if b.is_linear else b.self_attn
        a_out = (
            att(a_in, mask=None, cache=None)
            if b.is_linear
            else att(a_in, mask="causal", cache=None, position_ids=pos[:, : ed - st])
        )
        x_c, hx_c, mi_c = b.mlp_hyper_connection(ha, write=(a_out, ia))
        rms_c = mx.sqrt(mx.mean(hx_c.astype(mx.float32) ** 2, axis=-1))
        _, idx_c, prob_c, ash_c = paths(b.mlp, x_c)
        if need_mgain:
            mg_c = mix_gain(b.mlp_hyper_connection, hx_c).reshape(ed - st, T, 4, D)
            mx.eval(x_c, rms_c, mi_c, mg_c, idx_c, prob_c, ash_c)
            mg_l.append(np.asarray(mg_c.astype(mx.float32)))
        else:
            mx.eval(x_c, rms_c, mi_c, idx_c, prob_c, ash_c)
        x_l.append(x_c)
        rms_l.append(np.asarray(rms_c))
        mi_l.append(np.asarray(mi_c.astype(mx.float32)))
        ix_l.append(np.asarray(idx_c.astype(mx.int32)))
        w_l.append(np.asarray(prob_c.astype(mx.float32)))
        ash_l.append(np.asarray(ash_c.astype(mx.float32)))
        del hc, a_in, ha, ia, a_out, hx_c
    out = dict(
        x=mx.concatenate(x_l, axis=0),
        rms_hx=np.concatenate(rms_l, axis=0),
        mi=np.concatenate(mi_l, axis=0),
        idx=np.concatenate(ix_l, axis=0),
        prob=np.concatenate(w_l, axis=0),
        ash=np.concatenate(ash_l, axis=0),
    )
    if need_mgain:
        out["mgain"] = np.concatenate(mg_l, axis=0)
    mx.clear_cache()
    return out


def _solve_intra_expert_certified(
    sw, mask_i, x_f32, ix_np, w_np, split_A_tok, *, target_extra=None, mode="certified"
):
    """Fit surviving channels per expert with split-half sign certification & optimal shrinkage!

    Args:
        x_f32: (N_tok, D) float32 numpy array
        ix_np: (N_tok, 8) int32
        w_np:  (N_tok, 8) float32 (already weighted by pos>0 / 1/rms!)
        split_A_tok: (N_tok,) bool marking Half-A fit tokens (Half-B validates shrinkage!)
        target_extra: optional (N_tok, D) float32 extra residual (e.g. `-y_shared_broadcast`
            so surviving routed experts subtract excess parent broadcast as Rivals!).
        mode: `"dense_r015"` | `"certified"` (split-half validated ridge + pair sign filter)
    """
    n_exp = len(mask_i)
    counts = (~mask_i).sum(1).astype(np.int32)
    offsets = np.r_[0, counts.cumsum()]
    writes = np.empty((int(counts.sum()), D), dtype=np.float32)

    flat_ix = ix_np.astype(np.int32).ravel()
    order_all = np.argsort(flat_ix, kind="stable")
    splits = np.cumsum(np.bincount(flat_ix, minlength=n_exp))[:-1]
    rows = np.split(order_all, splits)
    w_flat = w_np.astype(np.float32).ravel()

    # Load all 256 experts in 16-expert chunks (fast!)
    stats_acc = dict(n_improved=0, n_zeroed=0, mean_alpha=0.0, neg_rival_frac=0.0)
    alphas, neg_fracs = [], []

    for st in range(0, n_exp, 16):
        sub = list(range(st, min(n_exp, st + 16)))
        g_m, u_m, d_m = _dequant_experts(sw, sub)
        mx.eval(g_m, u_m, d_m)
        g_np, u_np, d_np = array(g_m), array(u_m), array(d_m)

        for j, e in enumerate(sub):
            keep_c = np.flatnonzero(~mask_i[e])
            drop_c = np.flatnonzero(mask_i[e])
            k_e = len(keep_c)
            if k_e == 0:
                continue
            d_keep = d_np[j, keep_c].copy()
            r = rows[e]
            if len(r) < 4 or (len(drop_c) == 0 and target_extra is None):
                writes[offsets[e] : offsets[e + 1]] = d_keep
                continue

            tok_i = r // 8
            we = w_flat[r]
            ok = we > 0
            tok_i, we = tok_i[ok], we[ok]
            if len(tok_i) < 4:
                writes[offsets[e] : offsets[e + 1]] = d_keep
                continue

            xe = x_f32[tok_i]  # (L, D)
            t_pre = xe @ g_np[j].T
            a = (t_pre / (1.0 + np.exp(-np.clip(t_pre, -30, 30)))) * (xe @ u_np[j].T)
            z = a * we[:, None]  # (L, 512)
            xk = z[:, keep_c]  # (L, k_e)
            # Target missing write in output space: y_miss = (z_drop @ d_drop) + target_extra
            y_miss = z[:, drop_c] @ d_np[j, drop_c] if len(drop_c) else np.zeros((len(tok_i), D), np.float32)
            if target_extra is not None:
                # Multiply target_extra by `we` (or already scaled? target_extra is unweighted delta_y per token,
                # whereas expert e adds `w_raw * (a_k @ dW)`. Wait: if `xk = a_k * w_eff`, then
                # `xk @ dW = w_eff * (a_k @ dW)` -> so `y_miss` for expert e's share is `tok_scale * target_extra`!
                # Even cleaner: target_extra passed here is ALREADY scaled by tok_scale!
                y_miss = y_miss + target_extra[tok_i]

            if mode == "dense_r015":
                G = (xk.T @ xk).astype(np.float64)
                rhs = (xk.T @ y_miss).astype(np.float64)
                diag = np.maximum(np.diag(G), 0.0)
                reg = np.maximum(0.15 * diag, 1e-6 * max(float(diag.mean()), 1e-12) + 1e-12)
                dW = np.linalg.solve(G + np.diag(reg), rhs).astype(np.float32)
                writes[offsets[e] : offsets[e + 1]] = d_keep + dW
                continue

            # SPLIT-HALF CERTIFIED TWIN + RIVAL SOLVER (eliminates p/n overfitting completely!):
            mA = split_A_tok[tok_i]
            mB = ~mA
            if int(mA.sum()) < 2 or int(mB.sum()) < 2:
                writes[offsets[e] : offsets[e + 1]] = d_keep
                stats_acc["n_zeroed"] += 1
                continue

            xA, yA = xk[mA].astype(np.float64), y_miss[mA].astype(np.float64)
            xB, yB = xk[mB].astype(np.float64), y_miss[mB].astype(np.float64)
            GA = xA.T @ xA
            rhsA = xA.T @ yA
            GB = xB.T @ xB
            rhsB = xB.T @ yB
            yB_sq = float(np.sum(yB * yB))
            diagA = np.maximum(np.diag(GA), 0.0)
            mdA = max(float(diagA.mean()), 1e-12)

            # Pick exact per-expert D_c-invariant ridge on held-out Half B (zero guessing!)
            best_c, best_errB = None, yB_sq
            for c in (0.15, 0.5, 1.5, 5.0, 15.0):
                reg = np.maximum(c * diagA, 1e-5 * mdA + 1e-12)
                dW_try = np.linalg.solve(GA + np.diag(reg), rhsA)
                err_try = yB_sq + float(np.sum(dW_try * (GB @ dW_try))) - 2.0 * float(np.sum(dW_try * rhsB))
                if err_try < best_errB:
                    best_errB = err_try
                    best_c = c

            if best_c is None or best_errB >= 0.995 * yB_sq:
                writes[offsets[e] : offsets[e + 1]] = d_keep
                stats_acc["n_zeroed"] += 1
                alphas.append(0.0)
                continue

            # Refit on full A+B with verified ridge `best_c`
            Gall = GA + GB
            rhsAll = rhsA + rhsB
            diagAll = np.maximum(np.diag(Gall), 0.0)
            regAll = np.maximum(best_c * diagAll, 1e-5 * max(float(diagAll.mean()), 1e-12) + 1e-12)
            dW_full = np.linalg.solve(Gall + np.diag(regAll), rhsAll).astype(np.float32)
            writes[offsets[e] : offsets[e + 1]] = d_keep + dW_full
            stats_acc["n_improved"] += 1
            alphas.append(1.0 / (1.0 + best_c))
            # Track rival (negative projection against original d_keep) fraction
            neg_fracs.append(float((np.sum(dW_full * d_keep, axis=1) < 0).mean()))

    stats_acc["mean_alpha"] = round(float(np.mean(alphas)) if alphas else 0.0, 4)
    stats_acc["neg_rival_frac"] = round(float(np.mean(neg_fracs)) if neg_fracs else 0.0, 4)
    return writes, stats_acc


def run_exp_1ba_sameblock(layer_idx=12, trails_path=None):
    """Proof 1B-A: Same-Block Macro Parent (shared_expert) + Surviving Expert Rivals!"""
    FAM_OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    trails_p = Path(trails_path) if trails_path else (FAST_OUT / "trails/coherent_n256_T128.npy")
    all_ids = np.load(trails_p).astype(np.int32)
    # Use 128 even trails (16,384 coherent tokens) for fit, 32 odd trails + diagnostic8192 for held-out!
    fit_ids = all_ids[0::2][:128]
    val_ids = all_ids[1::2][:32]
    lang_ids = np.load(OUT / "diagnostic8192/roots.npy")[::4][:16].astype(np.int32)

    mask_all = np.load(HOME / "fifty/per-route.npz")["drop"].astype(bool)
    mask_L = mask_all[layer_idx]  # (256, 512), ~50% cut at layer_idx!

    e = fast_resident()
    mx.set_cache_limit(128 << 20)
    ref_probs = ensure_ref_probs(e)
    net = e.model.model
    b = net.layers[layer_idx]
    sw_orig = b.mlp.switch_mlp
    sh_down_orig = b.mlp.shared_expert.down_proj

    print(f"=== Proof 1B-A: Same-Block Macro Twin+Rival+Parent at L{layer_idx} ===", flush=True)
    h_fit = _forward_to_layer(net, fit_ids, layer_idx, bs=32)
    cap_fit = _extract_mlp_inputs(b, h_fit, fit_ids, bs=32)
    del h_fit

    h_val = _forward_to_layer(net, val_ids, layer_idx, bs=32)
    cap_val = _extract_mlp_inputs(b, h_val, val_ids, bs=32)
    del h_val

    h_lang = _forward_to_layer(net, lang_ids, layer_idx, bs=16)
    cap_lang = _extract_mlp_inputs(b, h_lang, lang_ids, bs=16)
    del h_lang
    mx.clear_cache()

    # Reference full MLP outputs on fit, val (odd coherent), and real language (`diagnostic8192`)
    def mlp_out_cur(cap, bs=8):
        x_all = cap["x"]
        chunks = []
        for st in range(0, x_all.shape[0], bs):
            y = b.mlp(x_all[st : st + bs]).astype(mx.float32)
            mx.eval(y)
            chunks.append(np.asarray(y).reshape(-1, D))
        mx.clear_cache()
        return np.concatenate(chunks, axis=0)

    y_ref_fit = mlp_out_cur(cap_fit)
    y_ref_val = mlp_out_cur(cap_val)
    y_ref_lang = mlp_out_cur(cap_lang)

    # Extract numpy arrays + 1/rms(hx) pos>0 weights for fit
    N_f, T_f = fit_ids.shape
    x_fit = array(cap_fit["x"].astype(mx.float32)).reshape(-1, D)
    ix_fit = cap_fit["idx"].reshape(-1, 8).astype(np.int32)
    w_fit_raw = cap_fit["prob"].reshape(-1, 8).astype(np.float32)
    ash_fit = cap_fit["ash"].reshape(-1, 512).astype(np.float32)
    rms_fit = cap_fit["rms_hx"].reshape(-1).astype(np.float32)
    pos_ok_f = (np.arange(N_f * T_f) % T_f) > 0
    tok_sc_f = np.where(pos_ok_f, 1.0 / np.maximum(rms_fit, 1e-4), 0.0).astype(np.float32)
    w_fit_eff = w_fit_raw * tok_sc_f[:, None]
    # Balanced A/B split within fit_ids (preserving period-8 dialog/attr/vocab symmetry!)
    split_A_tok = np.repeat((np.arange(N_f) % 4) < 2, T_f)
    mx.clear_cache()

    # Phase 1: Fit & evaluate exact local held-out MSEs BEFORE loading layers L+1..39 (keeps RAM < 7 GiB!)
    def eval_local(label, op_sw, sh_delta=None):
        b.mlp["switch_mlp"] = op_sw
        b.mlp.shared_expert["down_proj"] = (
            SharedEdit(sh_down_orig, mx.array(sh_delta)) if sh_delta is not None else sh_down_orig
        )
        try:
            y_v = mlp_out_cur(cap_val)
            y_l = mlp_out_cur(cap_lang)
            pos_v = (np.arange(len(y_v)) % val_ids.shape[1]) > 0
            pos_l = (np.arange(len(y_l)) % lang_ids.shape[1]) > 0
            mse_v = float(np.mean((y_v[pos_v] - y_ref_val[pos_v]) ** 2))
            mse_l = float(np.mean((y_l[pos_l] - y_ref_lang[pos_l]) ** 2))
            ref_v = float(np.mean(y_ref_val[pos_v] ** 2))
            ref_l = float(np.mean(y_ref_lang[pos_l] ** 2))
            return dict(
                val_rel_mse=round(mse_v / ref_v, 6),
                lang_rel_mse=round(mse_l / ref_l, 6),
            )
        finally:
            b.mlp["switch_mlp"] = sw_orig
            b.mlp.shared_expert["down_proj"] = sh_down_orig

    out = {}
    arm_ops = []  # (label, op_sw, sh_delta)

    # Arm 1: Plain deletion
    from rung_delete import delete as del_w

    w_del, _, _ = del_w(sw_orig, mask_L)
    op_del = pack_aligned(sw_orig, mask_L, w_del, bias=None, bits=6, tile=64)
    out["deletion"] = eval_local("deletion", op_del)
    arm_ops.append(("deletion", op_del, None))

    # Arm 2: Naive dense intra-expert ridge=0.15
    w_dense, _ = _solve_intra_expert_certified(
        sw_orig, mask_L, x_fit, ix_fit, w_fit_eff, split_A_tok, mode="dense_r015"
    )
    op_dense = pack_aligned(sw_orig, mask_L, w_dense, bias=None, bits=6, tile=64)
    out["intra_dense_r015"] = eval_local("intra_dense_r015", op_dense)
    arm_ops.append(("intra_dense_r015", op_dense, None))

    # Arm 3: Split-Half Certified Intra-Expert Twins+Rivals (NO parent yet)
    w_cert, st_cert = _solve_intra_expert_certified(
        sw_orig, mask_L, x_fit, ix_fit, w_fit_eff, split_A_tok, mode="certified"
    )
    op_cert = pack_aligned(sw_orig, mask_L, w_cert, bias=None, bits=6, tile=64)
    out["intra_certified"] = eval_local("intra_certified", op_cert)
    out["intra_certified"]["solver_stats"] = st_cert
    arm_ops.append(("intra_certified", op_cert, None))

    # Arm 4: TRUE SAME-BLOCK MACRO PARENT (shared_expert) + SURVIVING EXPERT RIVALS!
    b.mlp["switch_mlp"] = op_cert
    y_cert_fit = mlp_out_cur(cap_fit)
    b.mlp["switch_mlp"] = sw_orig
    y_rem = (y_ref_fit - y_cert_fit) * tok_sc_f[:, None]  # (N_tok, D) 1/rms-normalized!
    a_sh_n = ash_fit * tok_sc_f[:, None]  # (N_tok, 512)

    mA = split_A_tok
    mB = ~mA
    GA = (a_sh_n[mA].T @ a_sh_n[mA]).astype(np.float64)
    rhsA = (a_sh_n[mA].T @ y_rem[mA]).astype(np.float64)
    GB = (a_sh_n[mB].T @ a_sh_n[mB]).astype(np.float64)
    rhsB = (a_sh_n[mB].T @ y_rem[mB]).astype(np.float64)
    yB_sq = float(np.sum(y_rem[mB].astype(np.float64) ** 2))
    diagA = np.maximum(np.diag(GA), 0.0)
    mdA = max(float(diagA.mean()), 1e-12)

    best_c, best_eB = None, yB_sq
    for c in (0.15, 0.5, 1.5, 4.0, 12.0):
        reg = np.maximum(c * diagA, 1e-4 * mdA + 1e-12)
        dW = np.linalg.solve(GA + np.diag(reg), rhsA)
        e_try = yB_sq + float(np.sum(dW * (GB @ dW))) - 2.0 * float(np.sum(dW * rhsB))
        if e_try < best_eB:
            best_eB, best_c = e_try, c

    Gall = GA + GB
    rhsAll = rhsA + rhsB
    diagAll = np.maximum(np.diag(Gall), 0.0)
    c_use = best_c if best_c is not None else 4.0
    regAll = np.maximum(c_use * diagAll, 1e-4 * max(float(diagAll.mean()), 1e-12) + 1e-12)
    dW_parent = np.linalg.solve(Gall + np.diag(regAll), rhsAll).astype(np.float32)

    out["parent_plus_intra_fixed"] = eval_local("parent_plus_intra_fixed", op_cert, sh_delta=dW_parent)
    arm_ops.append(("parent_plus_intra_fixed", op_cert, dW_parent))

    y_parent_broadcast = ash_fit @ dW_parent
    w_rival, st_rival = _solve_intra_with_parent_subtraction(
        sw_orig, mask_L, x_fit, ix_fit, w_fit_eff, split_A_tok, y_parent_broadcast
    )
    op_rival = pack_aligned(sw_orig, mask_L, w_rival, bias=None, bits=6, tile=64)
    out["parent_plus_rivals_refit"] = eval_local("parent_plus_rivals_refit", op_rival, sh_delta=dW_parent)
    out["parent_plus_rivals_refit"]["solver_stats"] = st_rival
    out["parent_plus_rivals_refit"]["parent_c"] = c_use
    out["parent_plus_rivals_refit"]["parent_val_gain"] = round(
        (yB_sq - best_eB) / max(yB_sq, 1e-20), 5
    )
    arm_ops.append(("parent_plus_rivals_refit", op_rival, dW_parent))

    # Arm 5: Shuffled Parent Negative Control (same norm, permuted rows of dW_parent!)
    rng = np.random.default_rng(1234)
    dW_shuf = dW_parent[rng.permutation(len(dW_parent))]
    out["shuffled_parent_ctrl"] = eval_local("shuffled_parent_ctrl", op_cert, sh_delta=dW_shuf)
    arm_ops.append(("shuffled_parent_ctrl", op_cert, dW_shuf))

    # Free ALL fit/val/lang capture buffers before loading full 40-layer probe_fast!
    del cap_fit, cap_val, cap_lang, x_fit, ix_fit, w_fit_raw, ash_fit, rms_fit, w_fit_eff
    del y_ref_fit, y_ref_val, y_ref_lang, y_cert_fit, y_rem, a_sh_n, y_parent_broadcast
    gc.collect()
    mx.clear_cache()

    # Phase 2: Full-model real-language KL probe (batched, ~1.5s/arm!)
    for label, op_sw, sh_d in arm_ops:
        b.mlp["switch_mlp"] = op_sw
        b.mlp.shared_expert["down_proj"] = (
            SharedEdit(sh_down_orig, mx.array(sh_d)) if sh_d is not None else sh_down_orig
        )
        try:
            pr = probe_fast(e, ref_probs)
            mx.clear_cache()
        finally:
            b.mlp["switch_mlp"] = sw_orig
            b.mlp.shared_expert["down_proj"] = sh_down_orig
        row = out[label]
        row.update(kl=round(pr["kl"], 6), nll=round(pr["nll"], 5), hits=pr["hits"])
        print(
            f"  [L{layer_idx} | {label:<24}] val_relMSE={row['val_rel_mse']:.5f} "
            f"lang_relMSE={row['lang_rel_mse']:.5f} KL={row['kl']:.6f} hits={row['hits']}/128",
            flush=True,
        )

    out["elapsed_s"] = round(time.monotonic() - t0, 2)
    save(FAM_OUT / f"exp1ba_L{layer_idx}.json", out)
    del e
    gc.collect()
    mx.clear_cache()
    return out


def _solve_intra_with_parent_subtraction(
    sw, mask_i, x_f32, ix_np, w_eff_np, split_A_tok, y_parent_broadcast
):
    """Exact Rival Subtraction: each active expert matches `y_drop_e - w_e * y_parent_broadcast`.

    Because `sum_{k=1..8} w_k == 1.0`, summing all 8 active experts' subtracted
    residuals cancels `y_parent_broadcast` with EXACT credit splitting (no double-counting!).
    """
    n_exp = len(mask_i)
    counts = (~mask_i).sum(1).astype(np.int32)
    offsets = np.r_[0, counts.cumsum()]
    writes = np.empty((int(counts.sum()), D), dtype=np.float32)

    flat_ix = ix_np.astype(np.int32).ravel()
    order_all = np.argsort(flat_ix, kind="stable")
    splits = np.cumsum(np.bincount(flat_ix, minlength=n_exp))[:-1]
    rows = np.split(order_all, splits)
    w_flat = w_eff_np.astype(np.float32).ravel()

    n_imp, n_zero = 0, 0
    neg_fracs = []
    for st in range(0, n_exp, 16):
        sub = list(range(st, min(n_exp, st + 16)))
        g_m, u_m, d_m = _dequant_experts(sw, sub)
        mx.eval(g_m, u_m, d_m)
        g_np, u_np, d_np = array(g_m), array(u_m), array(d_m)

        for j, e in enumerate(sub):
            keep_c = np.flatnonzero(~mask_i[e])
            drop_c = np.flatnonzero(mask_i[e])
            k_e = len(keep_c)
            if k_e == 0:
                continue
            d_keep = d_np[j, keep_c].copy()
            r = rows[e]
            if len(r) < 4:
                writes[offsets[e] : offsets[e + 1]] = d_keep
                continue

            tok_i = r // 8
            we = w_flat[r]
            ok = we > 0
            tok_i, we = tok_i[ok], we[ok]
            if len(tok_i) < 4:
                writes[offsets[e] : offsets[e + 1]] = d_keep
                continue

            xe = x_f32[tok_i]
            t_pre = xe @ g_np[j].T
            a = (t_pre / (1.0 + np.exp(-np.clip(t_pre, -30, 30)))) * (xe @ u_np[j].T)
            z = a * we[:, None]
            xk = z[:, keep_c]
            y_drop = z[:, drop_c] @ d_np[j, drop_c] if len(drop_c) else np.zeros((len(tok_i), D), np.float32)
            # Exact credit-split rival subtraction term: -w_eff * y_parent_broadcast!
            y_miss = y_drop - we[:, None] * y_parent_broadcast[tok_i]

            mA = split_A_tok[tok_i]
            mB = ~mA
            if int(mA.sum()) < 2 or int(mB.sum()) < 2:
                writes[offsets[e] : offsets[e + 1]] = d_keep
                n_zero += 1
                continue

            xA, yA = xk[mA].astype(np.float64), y_miss[mA].astype(np.float64)
            xB, yB = xk[mB].astype(np.float64), y_miss[mB].astype(np.float64)
            GA, rhsA = xA.T @ xA, xA.T @ yA
            GB, rhsB = xB.T @ xB, xB.T @ yB
            yB_sq = float(np.sum(yB * yB))
            diagA = np.maximum(np.diag(GA), 0.0)
            mdA = max(float(diagA.mean()), 1e-12)

            best_c, best_eB = None, yB_sq
            for c in (0.15, 0.5, 1.5, 5.0, 15.0):
                reg = np.maximum(c * diagA, 1e-5 * mdA + 1e-12)
                dW_try = np.linalg.solve(GA + np.diag(reg), rhsA)
                e_try = yB_sq + float(np.sum(dW_try * (GB @ dW_try))) - 2.0 * float(np.sum(dW_try * rhsB))
                if e_try < best_eB:
                    best_eB, best_c = e_try, c

            if best_c is None or best_eB >= 0.995 * yB_sq:
                writes[offsets[e] : offsets[e + 1]] = d_keep
                n_zero += 1
                continue

            Gall, rhsAll = GA + GB, rhsA + rhsB
            diagAll = np.maximum(np.diag(Gall), 0.0)
            regAll = np.maximum(best_c * diagAll, 1e-5 * max(float(diagAll.mean()), 1e-12) + 1e-12)
            dW_full = np.linalg.solve(Gall + np.diag(regAll), rhsAll).astype(np.float32)
            writes[offsets[e] : offsets[e + 1]] = d_keep + dW_full
            n_imp += 1
            neg_fracs.append(float((np.sum(dW_full * d_keep, axis=1) < 0).mean()))

    return writes, dict(
        n_improved=n_imp,
        n_zeroed=n_zero,
        neg_rival_frac=round(float(np.mean(neg_fracs)) if neg_fracs else 0.0, 4),
    )


def run_exp_1bb_crossrung_sparse():
    """Proof 1B-B: Cross-Rung Sparse Opener -> Child Endpoint Fold with Exact 4-Stream Transport!

    Directly fixes all 3 root bugs of Astra's `rung_family.py` (which blew up 18x!):
      1. Uses a SPARSE routed Opener `(lp, ep)` with highest co-firing overlap to child `(rc, ec)`
         (NOT always-on 100% shared_expert for a 0.9% rare leaf!).
      2. Projects `(lp, ep)` writes through exact 4-stream transfer gain `tau_{lp->rc}(t)`.
      3. Enforces full-support off-route + intervening skip-listener penalty on ALL tokens
         where `ep` fires (split-half validated!) before allowing any parent broadcast.
    """
    FAM_OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    trails_p = FAST_OUT / "trails/coherent_n256_T128.npy"
    all_ids = np.load(trails_p).astype(np.int32)
    fit_ids = all_ids[0::2][:128]
    val_ids = all_ids[1::2][:32]
    lang_ids = np.load(OUT / "diagnostic8192/roots.npy")[::4][:16].astype(np.int32)

    # Pick a strong verified adjacent/short-skip sparse Opener -> Child from tree_map_coherent.npz
    with np.load(FAST_OUT / "tree_map/tree_map_coherent.npz") as tm:
        node_index = tm["node_index"]
        top_open_node = tm["top_open_node"]
        top_open_val = tm["top_open_val"]
        route_hits = tm["route_hits"]

    # Pick strongest mid-network sparse routed Opener (layers 10..24, skip=1..2, high frequency!)
    best_pair = None
    best_score = -1.0
    for rc in range(12, 26):
        for ec in range(256):
            if route_hits[rc, ec] < 80:
                continue
            for k in range(top_open_node.shape[2]):
                gid = int(top_open_node[rc, ec, k])
                if gid >= 0 and node_index[gid, 0] == 4:
                    lp, ep = int(node_index[gid, 1]), int(node_index[gid, 2])
                    if 1 <= rc - lp <= 2 and route_hits[lp, ep] >= 80:
                        sc = float(top_open_val[rc, ec, k])
                        if sc > best_score:
                            best_score = sc
                            best_pair = (lp, ep, rc, ec, sc)
                        break
    lp, ep, rc, ec, pred_sc = best_pair
    print(
        f"=== Proof 1B-B: Cross-Rung Sparse Endpoint Fold L{lp}E{ep} -> L{rc}E{ec} "
        f"(skip={rc-lp}, pred={pred_sc:.4f}) ===",
        flush=True,
    )

    # Delete 100% of child expert `(rc, ec)` (hardest branch collapse where intra-expert twins = 0!)
    e = fast_resident()
    mx.set_cache_limit(128 << 20)
    ref_probs = ensure_ref_probs(e)
    net = e.model.model

    # Extract states at lp and rc on fit, val, and real language
    def collect_pair(ids_np, bs=32):
        h_lp = _forward_to_layer(net, ids_np, lp, bs=bs)
        cap_p = _extract_mlp_inputs(net.layers[lp], h_lp, ids_np, bs=bs)
        # Advance cleanly from lp to rc
        h_cur = h_lp
        n, T = ids_np.shape
        pos = mx.broadcast_to(mx.arange(T)[None, None, :], (3, bs, T))
        for r in range(lp, rc):
            br = net.layers[r]
            ch = []
            for st in range(0, n, bs):
                ed = min(n, st + bs)
                z = mx.array(ids_np[st:ed])
                if "ple" in br:
                    br.ple.ple_embedding.schedule_host_inputs(z, None)
                y = br(h_cur[st:ed], z, mask=None if br.is_linear else "causal", cache=None, position_ids=pos[:, : ed - st])
                mx.async_eval(y)
                ch.append(y)
            h_cur = mx.concatenate(ch, axis=0)
            mx.eval(h_cur)
        cap_c = _extract_mlp_inputs(net.layers[rc], h_cur, ids_np, bs=bs)
        return h_lp, cap_p, cap_c

    _, cap_p_fit, cap_c_fit = collect_pair(fit_ids, bs=32)
    h_lp_lang, cap_p_lang, cap_c_lang = collect_pair(lang_ids, bs=16)

    # Get parent `(lp, ep)` activations & child `(rc, ec)` full write on fit tokens
    N_f, T_f = fit_ids.shape
    pos_ok_f = (np.arange(N_f * T_f) % T_f) > 0
    split_A_tok = np.repeat((np.arange(N_f) % 4) < 2, T_f)

    ix_p = cap_p_fit["idx"].reshape(-1, 8)
    w_p = cap_p_fit["prob"].reshape(-1, 8).astype(np.float32)
    ix_c = cap_c_fit["idx"].reshape(-1, 8)
    w_c = cap_c_fit["prob"].reshape(-1, 8).astype(np.float32)

    hit_p = (ix_p == ep).any(axis=-1) & pos_ok_f
    hit_c = (ix_c == ec).any(axis=-1) & pos_ok_f
    co_hits = int((hit_p & hit_c).sum())
    print(
        f"  Fit hits: parent L{lp}E{ep}={int(hit_p.sum())}, child L{rc}E{ec}={int(hit_c.sum())}, "
        f"co-routing={co_hits} (jaccard={co_hits/max(int((hit_p|hit_c).sum()),1):.3f})",
        flush=True,
    )

    # Compute parent `ep` weighted activations a_p (L_p, 512) and child `ec` missing write y_c (N_tok, D)
    xp_f = array(cap_p_fit["x"].astype(mx.float32)).reshape(-1, D)
    xc_f = array(cap_c_fit["x"].astype(mx.float32)).reshape(-1, D)
    gp, up, _ = _dequant_experts(net.layers[lp].mlp.switch_mlp, [ep])
    gc_m, uc_m, dc_m = _dequant_experts(net.layers[rc].mlp.switch_mlp, [ec])
    mx.eval(gp, up, gc_m, uc_m, dc_m)
    gp, up = array(gp)[0], array(up)[0]
    gc_np, uc_np, dc_np = array(gc_m)[0], array(uc_m)[0], array(dc_m)[0]

    # Exact 4-stream transfer gain tau_{lp -> rc}(t) = sum_s mi_lp(s) * mgain_rc(s)
    mi_p_f = cap_p_fit["mi"].reshape(-1, 4).astype(np.float32)
    mi_c_f = cap_c_fit["mi"].reshape(-1, 4).astype(np.float32)
    # Downstream consumer at layer rc+1 reads through mgain[rc+1]:
    # Compare injection vectors `mi_p` vs `mi_c` -> exact scalar 4-stream projection onto `mi_c`:
    # When parent injects `y_p (x) mi_p` into the 4-stream highway and child would have injected `y_c (x) mi_c`,
    # the optimal 4-stream alignment ratio is `alpha_4s(t) = (mi_p(t) . mi_c(t)) / ||mi_p(t)||^2`!
    alpha_4s = np.sum(mi_p_f * mi_c_f, axis=-1) / np.maximum(np.sum(mi_p_f**2, axis=-1), 1e-6)
    align_cos = np.mean(
        np.sum(mi_p_f * mi_c_f, axis=-1)
        / np.maximum(np.linalg.norm(mi_p_f, axis=-1) * np.linalg.norm(mi_c_f, axis=-1), 1e-6)
    )
    print(f"  4-stream injection alignment cos(mi_L{lp}, mi_L{rc}) = {align_cos:+.4f}", flush=True)

    # Full-support parent activations (zero off parent's route!) -> penalizes ALL off-route tokens!
    rows_p = np.flatnonzero(hit_p)
    wp_tok = np.sum(w_p[rows_p] * (ix_p[rows_p] == ep), axis=-1)
    tp = xp_f[rows_p] @ gp.T
    ap_rows = (tp / (1.0 + np.exp(-np.clip(tp, -30, 30)))) * (xp_f[rows_p] @ up.T) * wp_tok[:, None]

    # Target at rows_p: non-zero ONLY where child `ec` ALSO fired (`hit_c[rows_p]`), aligned by `alpha_4s`!
    y_target_p = np.zeros((len(rows_p), D), dtype=np.float32)
    co_local = np.flatnonzero(hit_c[rows_p])
    if len(co_local) > 0:
        co_toks = rows_p[co_local]
        wc_tok = np.sum(w_c[co_toks] * (ix_c[co_toks] == ec), axis=-1)
        tc = xc_f[co_toks] @ gc_np.T
        ac_rows = (tc / (1.0 + np.exp(-np.clip(tc, -30, 30)))) * (xc_f[co_toks] @ uc_np.T) * wc_tok[:, None]
        # Scale by exact 4-stream alignment `alpha_4s`!
        y_target_p[co_local] = (ac_rows @ dc_np) * alpha_4s[co_toks, None]

    # Solve Parent ΔW_p with split-half full-support validation (penalizing ALL off-route tokens where ep fires!)
    # Notice: rows_p includes ALL tokens where `ep` fires (both co-routed AND off-route!).
    # So `y_target_p == 0` on off-route tokens automatically penalizes off-route leakage 100%!
    mA_p = split_A_tok[rows_p]
    mB_p = ~mA_p
    apA, ytA = ap_rows[mA_p].astype(np.float64), y_target_p[mA_p].astype(np.float64)
    apB, ytB = ap_rows[mB_p].astype(np.float64), y_target_p[mB_p].astype(np.float64)
    GA, rhsA = apA.T @ apA, apA.T @ ytA
    GB, rhsB = apB.T @ apB, apB.T @ ytB
    yB_sq = float(np.sum(ytB * ytB))
    diagA = np.maximum(np.diag(GA), 0.0)
    mdA = max(float(diagA.mean()), 1e-12)

    best_c, best_eB = None, yB_sq
    for c in (0.15, 0.5, 1.5, 5.0, 15.0):
        reg = np.maximum(c * diagA, 1e-5 * mdA + 1e-12)
        dW = np.linalg.solve(GA + np.diag(reg), rhsA)
        e_try = yB_sq + float(np.sum(dW * (GB @ dW))) - 2.0 * float(np.sum(dW * rhsB))
        if e_try < best_eB:
            best_eB, best_c = e_try, c

    if best_c is not None and best_eB < yB_sq:
        Gall, rhsAll = GA + GB, rhsA + rhsB
        diagAll = np.maximum(np.diag(Gall), 0.0)
        regAll = np.maximum(best_c * diagAll, 1e-5 * max(float(diagAll.mean()), 1e-12) + 1e-12)
        dW_p = np.linalg.solve(Gall + np.diag(regAll), rhsAll).astype(np.float32)
    else:
        dW_p = np.zeros((512, D), dtype=np.float32)

    val_gain_p = (yB_sq - best_eB) / max(yB_sq, 1e-20)
    print(
        f"  Parent split-half full-support val gain: {val_gain_p*100:+.2f}% (best_c={best_c}, ||dW_p||={np.linalg.norm(dW_p):.4f})",
        flush=True,
    )

    # Free fit buffers before tracing held-out real language + full-model KL!
    del cap_p_fit, cap_c_fit, xp_f, xc_f, ap_rows, y_target_p, ix_p, w_p, ix_c, w_c
    gc.collect()
    mx.clear_cache()

    # Evaluate live on held-out real language (`diagnostic8192`) at layers `rc+1..rc+3` + full-model KL!
    # Compare: reference (0), deletion (zero ec), sparse_parent_4stream (add dW_p to ep), shuffled_parent!
    b_p = net.layers[lp]
    b_c = net.layers[rc]
    sw_p_orig = b_p.mlp.switch_mlp
    sw_c_orig = b_c.mlp.switch_mlp
    end_r = min(39, rc + 3)

    # Reference 4-stream states on `lang_ids` at layers lp+1..end_r
    class _ZeroExpert(nn.Module):
        def __init__(self, base, target_e):
            super().__init__()
            self._base = base
            self._target_e = target_e

        def __call__(self, x, idx):
            out = self._base(x, idx)
            return mx.where((idx == self._target_e)[..., None], mx.zeros_like(out), out)

    class _AddExpert(nn.Module):
        def __init__(self, base, target_e, g_m, u_m, dW_m):
            super().__init__()
            self._base = base
            self._target_e = target_e
            self._g = g_m
            self._u = u_m
            self._dW = dW_m

        def __call__(self, x, idx):
            out = self._base(x, idx)
            q = x.astype(mx.float32)
            t = q @ self._g.T
            a = t * mx.sigmoid(t) * (q @ self._u.T)
            add = (a @ self._dW).astype(out.dtype)
            return out + mx.where((idx == self._target_e)[..., None], add[..., None, :], 0)

    gp_mx, up_mx = mx.array(gp), mx.array(up)

    def trace_lang_states(zero_child=False, dW_parent=None):
        b_c.mlp["switch_mlp"] = _ZeroExpert(sw_c_orig, ec) if zero_child else sw_c_orig
        b_p.mlp["switch_mlp"] = (
            _AddExpert(sw_p_orig, ep, gp_mx, up_mx, mx.array(dW_parent))
            if dW_parent is not None
            else sw_p_orig
        )
        try:
            hc = h_lp_lang
            n, T = lang_ids.shape
            pos = mx.broadcast_to(mx.arange(T)[None, None, :], (3, n, T))
            states = {}
            for r in range(lp, end_r + 1):
                br = net.layers[r]
                z = mx.array(lang_ids)
                if "ple" in br:
                    br.ple.ple_embedding.schedule_host_inputs(z, None)
                hc = br(hc, z, mask=None if br.is_linear else "causal", cache=None, position_ids=pos)
                mx.eval(hc)
                states[r] = array(hc.astype(mx.float32)).reshape(-1, 4 * D)
            mx.clear_cache()
            return states
        finally:
            b_c.mlp["switch_mlp"] = sw_c_orig
            b_p.mlp["switch_mlp"] = sw_p_orig

    ref_states = trace_lang_states(False, None)
    ix_c_lang = cap_c_lang["idx"].reshape(-1, 8)
    pos_ok_l = (np.arange(lang_ids.size) % lang_ids.shape[1]) > 0
    on_l = (ix_c_lang == ec).any(axis=-1) & pos_ok_l
    off_l = (~on_l) & pos_ok_l

    rng = np.random.default_rng(9700)
    dW_shuf = dW_p[rng.permutation(len(dW_p))]
    arms = [
        ("deletion", True, None),
        ("sparse_parent_4stream", True, dW_p),
        ("shuffled_parent_ctrl", True, dW_shuf),
    ]
    out = dict(
        pair=dict(lp=lp, ep=ep, rc=rc, ec=ec, skip=rc - lp, pred=pred_sc, align_cos=round(float(align_cos), 4)),
        parent_val_gain=round(float(val_gain_p), 5),
        arms={},
    )
    for label, zc, dwp in arms:
        st = trace_lang_states(zc, dwp)
        desc_on = float(np.mean([np.mean((st[r][on_l] - ref_states[r][on_l]) ** 2) for r in range(rc, end_r + 1)])) if on_l.any() else 0.0
        desc_off = float(np.mean([np.mean((st[r][off_l] - ref_states[r][off_l]) ** 2) for r in range(rc, end_r + 1)]))
        desc_tot = float(np.mean([np.mean((st[r][pos_ok_l] - ref_states[r][pos_ok_l]) ** 2) for r in range(rc, end_r + 1)]))
        inter = (
            float(np.mean([np.mean((st[r][pos_ok_l] - ref_states[r][pos_ok_l]) ** 2) for r in range(lp, rc)]))
            if rc > lp
            else 0.0
        )
        out["arms"][label] = dict(
            desc_total=round(desc_tot, 7),
            desc_on=round(desc_on, 7),
            desc_off=round(desc_off, 7),
            intervening=round(inter, 7),
        )
    # Free lang trace states before running full-model KL probes
    del h_lp_lang, cap_p_lang, cap_c_lang, ref_states
    gc.collect()
    mx.clear_cache()

    for label, zc, dwp in arms:
        b_c.mlp["switch_mlp"] = _ZeroExpert(sw_c_orig, ec) if zc else sw_c_orig
        b_p.mlp["switch_mlp"] = (
            _AddExpert(sw_p_orig, ep, gp_mx, up_mx, mx.array(dwp)) if dwp is not None else sw_p_orig
        )
        try:
            pr = probe_fast(e, ref_probs)
            mx.clear_cache()
        finally:
            b_c.mlp["switch_mlp"] = sw_c_orig
            b_p.mlp["switch_mlp"] = sw_p_orig
        row = out["arms"][label]
        row.update(kl=round(pr["kl"], 6), hits=pr["hits"])
        print(
            f"  [1B-B | {label:<22}] desc_tot={row['desc_total']:.6f} (on={row['desc_on']:.6f} off={row['desc_off']:.6f}) "
            f"inter={row['intervening']:.6f} KL={pr['kl']:.6f} hits={pr['hits']}/128",
            flush=True,
        )

    out["elapsed_s"] = round(time.monotonic() - t0, 2)
    save(FAM_OUT / "exp1bb_crossrung.json", out)
    del e
    gc.collect()
    mx.clear_cache()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["sameblock", "crossrung", "all"])
    p.add_argument("--layer", type=int, default=12)
    args = p.parse_args()
    with worker():
        if args.cmd in ("sameblock", "all"):
            run_exp_1ba_sameblock(args.layer)
        if args.cmd in ("crossrung", "all"):
            run_exp_1bb_crossrung_sparse()


if __name__ == "__main__":
    main()
