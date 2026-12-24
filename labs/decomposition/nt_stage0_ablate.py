"""Stage 0 Forensic Isolation & Zero-Cut Controls for Qwen4-35B-A3B.

Runs each arm in an isolated resident model process (zero cross-arm Metal RAM
creep) and streams all 4-stream absorber Gram matrices in O(1) RAM (<25 MiB).

Modes:
  - `unit`: Fast `nt_pack` unit & 100x scale-contrast test vs `rung_pack`.
  - `ref`: Compute & save parent `diagnostic8192` reference logprobs once (60 MiB).
  - `arm`: Build one named arm, score on held-out `diagnostic8192`, save to JSON.
  - `ablate`: Run the full orthogonal Stage-0 ablation matrix via clean per-arm
    subprocesses so Metal memory stays fresh across all arms.
  - `work`: Build one named arm and run autonomous Topia tasks (`rung_long`).
"""

import argparse
import gc
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import mlx.core as mx

from tree_roots import array, paths
from tree_run import worker, steady, save, load, OUT
from tree_metal import tr
from tree_transport import probe, SharedEdit
from rung_capture import block, native, D
from rung_graph import batches, observations, activity
from rung_math import HOME
from rung_run import resident
from rung_pack import pack as astra_pack
from rung_delete import delete as delete_writes
from rung_fold import simultaneous as astra_simultaneous
from nt_pack import pack_aligned, check as check_nt_pack

STAGE0_OUT = OUT / "nt_stage0"
FIFTY = HOME / "fifty"
REF_PROBS = STAGE0_OUT / "ref_probe_f16.npy"


def load_mask(name):
    p = FIFTY / f"{name}.npz"
    with np.load(p) as z:
        mask = z["drop"].astype(bool)
    assert mask.shape == (40, 256, 512), mask.shape
    return mask


def summarize_probe(rows):
    return dict(
        kl=float(np.mean([r["kl"] for r in rows])),
        nll=float(np.mean([r["nll"] for r in rows])),
        parent_nll=float(np.mean([r["parent"] for r in rows])),
        hits=int(sum(r["hits"] for r in rows)),
        total=int(len(rows) * 16),
    )


def ensure_ref_probs():
    STAGE0_OUT.mkdir(parents=True, exist_ok=True)
    if REF_PROBS.exists():
        return [x.astype(np.float32) for x in np.load(REF_PROBS)]
    e_ref = resident()
    rows = probe(e_ref)
    arr = np.stack([r.astype(np.float16) for r in rows], axis=0)
    np.save(REF_PROBS, arr)
    del e_ref
    gc.collect()
    mx.clear_cache()
    return [x.astype(np.float32) for x in arr]


def fit_expert_batch(
    a,
    w,
    d,
    drop_batch,
    *,
    ridge_scale=0.15,
    adaptive_ess=False,
    center_bias=False,
    astra_legacy_ridge=False,
):
    """Solve surviving channels for a batch of experts."""
    if center_bias:
        new_w, bias, _ = astra_simultaneous(
            a, w, d, drop_batch, legacy=astra_legacy_ridge
        )
        return new_w, bias

    n, _, _ = a.shape
    m = mx.array(drop_batch)
    count = (~drop_batch).sum(1)
    k = max(int(count.max()), 1)
    order = np.argsort(drop_batch, axis=1, kind="stable")[:, :k]
    idx = mx.array(order.astype("i"))
    valid = mx.array(np.arange(k)[None, :] < count[:, None])

    z = a * w
    x = mx.take_along_axis(z, idx[:, None, :], axis=2) * valid[:, None, :]
    gram = tr(x) @ x
    mean_diag = mx.sum(x * x, axis=(1, 2)) / mx.maximum(
        mx.array(count.astype("f")), 1.0
    )

    if adaptive_ess:
        w_sum = mx.sum(w, axis=(1, 2))
        w_sq = mx.sum(w * w, axis=(1, 2))
        ess = (w_sum * w_sum) / mx.maximum(w_sq, 1e-20)
        eff_scale = mx.minimum(
            mx.maximum(
                mx.array(ridge_scale, dtype=mx.float32),
                ridge_scale
                * mx.sqrt(mx.array(count.astype("f")) / mx.maximum(ess, 1.0)),
            ),
            2.0,
        )
    else:
        eff_scale = mx.array(ridge_scale, dtype=mx.float32)

    lam = mx.maximum(eff_scale * mean_diag, 1e-20)
    g = gram + lam[:, None, None] * mx.eye(k)
    y = z * m[:, None, :]
    beta = mx.linalg.solve(g, tr(x) @ y, stream=mx.cpu)
    missing = d * m[:, :, None]
    correction = beta @ missing
    base = mx.take_along_axis(d, idx[..., None], axis=1)
    return base + correction, mx.zeros((n, D), dtype=mx.float32)


def fit_layer_experts(
    sw,
    mask_i,
    z_inputs,
    *,
    ridge_scale=0.15,
    adaptive_ess=False,
    center_bias=False,
    astra_legacy_ridge=False,
):
    rows = observations(z_inputs)
    counts = (~mask_i).sum(1)
    offsets = np.r_[0, counts.cumsum()]
    writes = np.empty((int(counts.sum()), D), "f")
    bias_all = np.zeros((256, D), "f")
    for ids in batches(rows):
        _, _, d, _, _, a, w = activity(z_inputs, rows, sw, ids)
        if not mask_i[ids].any():
            old = array(d)
            for j, e in enumerate(ids):
                writes[offsets[e] : offsets[e + 1]] = old[j, ~mask_i[e]]
            continue
        new_w, b_e = fit_expert_batch(
            a,
            w,
            d,
            mask_i[ids],
            ridge_scale=ridge_scale,
            adaptive_ess=adaptive_ess,
            center_bias=center_bias,
            astra_legacy_ridge=astra_legacy_ridge,
        )
        mx.eval(new_w, b_e)
        ww = array(new_w)
        if center_bias:
            bias_all[ids] = array(b_e)
        for j, e in enumerate(ids):
            writes[offsets[e] : offsets[e + 1]] = ww[j, : counts[e]]
    assert np.isfinite(writes).all() and np.isfinite(bias_all).all()
    return writes, (bias_all if center_bias else None)


def solve_shared_from_grams(G_A, G_B, rhs_A, rhs_B, err_sq_B, n_elem_B, proj_sq_B):
    """Exact streaming closed-form split-half validation for 4-stream shared absorber!

    Exact identity on split B:
        sum_t || a_sh(t) dW (x) ix(t) - err4(t) ||_F^2
      = sum_t || err4(t) ||_F^2 + tr(dW^T G_B dW) - 2 tr(dW^T rhs_B)
    ZERO need to materialize full float32 residual tensors!
    """
    w_dim = G_A.shape[0]
    eig_diff = np.linalg.eigvalsh(G_A - G_B)
    noise_floor = float(np.max(np.abs(eig_diff))) / np.sqrt(2.0)
    mean_diag = max(float(np.trace(G_A)) / w_dim, 1e-12)
    base_mse_B = err_sq_B / max(n_elem_B, 1)

    eye = np.eye(w_dim, dtype=np.float64)
    cands = [
        max(noise_floor, 0.15 * mean_diag),
        max(2.0 * noise_floor, 0.50 * mean_diag),
        max(4.0 * noise_floor, 1.50 * mean_diag),
        max(8.0 * noise_floor, 4.00 * mean_diag),
    ]
    best_lam = None
    best_mse_B = base_mse_B
    for lam in cands:
        dW = np.linalg.solve(G_A + lam * eye, rhs_A)
        # Exact 4-stream residual energy on B via Gram identity!
        quad = float(np.sum(dW * (G_B @ dW)))
        lin = float(np.sum(dW * rhs_B))
        mse_try = (err_sq_B + quad - 2.0 * lin) / max(n_elem_B, 1)
        if mse_try < best_mse_B:
            best_mse_B = mse_try
            best_lam = lam

    gain_rel = (base_mse_B - best_mse_B) / max(base_mse_B, 1e-20)
    proj_ceiling = proj_sq_B / max(err_sq_B, 1e-20)
    stats = dict(
        val_mse_before=base_mse_B,
        val_mse_after=best_mse_B,
        val_rel_gain=gain_rel,
        proj_ceiling=proj_ceiling,
        noise_ratio=noise_floor / mean_diag,
        accepted=False,
    )
    if best_lam is None or gain_rel < 0.005:
        return None, stats

    G_all = G_A + G_B
    rhs_all = rhs_A + rhs_B
    lam_full = best_lam * (float(np.trace(G_all)) / max(float(np.trace(G_A)), 1e-12))
    dW_full = np.linalg.solve(G_all + lam_full * eye, rhs_all).astype(np.float32)
    if not np.isfinite(dW_full).all():
        return None, stats
    stats["accepted"] = True
    stats["dW_norm"] = float(np.linalg.norm(dW_full))
    return dW_full, stats


def build_arm(mask, arm, *, n_trails=256, ids_path=None, bits=6, tile=64):
    """Build one resident Qwen4 model for the requested Stage-0 ablation arm."""
    t0 = time.monotonic()
    e = resident()
    net = e.model.model
    layers = net.layers

    # Zero-cut packing controls
    if arm.startswith("zero_"):
        zero_mask = np.zeros((40, 256, 512), dtype=bool)
        for i, b in enumerate(layers):
            steady()
            sw = b.mlp.switch_mlp
            writes, bias, _ = delete_writes(sw, zero_mask[i])
            if arm == "zero_astra4":
                op = astra_pack(sw, zero_mask[i], writes, bias, bits=4)
            elif arm == "zero_nt4":
                op = pack_aligned(sw, zero_mask[i], writes, bias=None, bits=4, tile=64)
            elif arm == "zero_nt6":
                op = pack_aligned(sw, zero_mask[i], writes, bias=None, bits=6, tile=64)
            else:
                raise ValueError(arm)
            b.mlp["switch_mlp"] = op
            del sw, writes, bias
            mx.clear_cache()
        return e, dict(arm=arm, build_s=round(time.monotonic() - t0, 2))

    # Plain deletion controls
    if arm.startswith("delete_"):
        for i, b in enumerate(layers):
            steady()
            sw = b.mlp.switch_mlp
            writes, bias, _ = delete_writes(sw, mask[i])
            if arm == "delete_astra4":
                op = astra_pack(sw, mask[i], writes, bias, bits=4)
            elif arm == "delete_nt4":
                op = pack_aligned(sw, mask[i], writes, bias=None, bits=4, tile=tile)
            elif arm == "delete_nt6":
                op = pack_aligned(sw, mask[i], writes, bias=None, bits=6, tile=tile)
            elif arm == "delete_nt8":
                op = pack_aligned(sw, mask[i], writes, bias=None, bits=8, tile=tile)
            else:
                raise ValueError(arm)
            b.mlp["switch_mlp"] = op
            del sw, writes, bias
            mx.clear_cache()
        return e, dict(arm=arm, build_s=round(time.monotonic() - t0, 2))

    ids_src = Path(ids_path) if ids_path else (HOME / "ids.npy")
    all_ids = np.load(ids_src)
    fit_ids = all_ids[0::2][:n_trails]
    n_fit, seq_len = fit_ids.shape

    is_onpolicy = arm in ("fix_onpolicy_local", "fix_onpolicy_absorb")
    use_absorb = arm == "fix_onpolicy_absorb"

    h_ref = mx.tile(net.embed_tokens(mx.array(fit_ids)), (1, 1, 4))
    mx.eval(h_ref)
    h_cur = h_ref if is_onpolicy else None

    layer_stats = []
    bs = 8

    for i, b in enumerate(layers):
        steady()
        sw = b.mlp.switch_mlp

        # 1. Run untouched parent on h_ref
        ref_x_list, ref_ix_list, ref_w_list, ref_next = [], [], [], []
        for st in range(0, n_fit, bs):
            z = mx.array(fit_ids[st : st + bs])
            y_ref, state_ref = block(b, h_ref[st : st + bs], z)
            mx.eval(y_ref, state_ref["x"], state_ref["idx"], state_ref["prob"])
            ref_next.append(y_ref)
            if not is_onpolicy:
                ref_x_list.append(array(state_ref["x"].astype(mx.float32)).reshape(-1, D))
                ref_ix_list.append(array(state_ref["idx"]).reshape(-1, 8).astype("u1"))
                ref_w_list.append(array(state_ref["prob"]).reshape(-1, 8).astype("f4"))
            else:
                ref_ix_list.append(array(state_ref["idx"]).reshape(-1, 8).astype("u1"))
        h_ref_next = mx.concatenate(ref_next)
        mx.eval(h_ref_next)
        del ref_next

        if not is_onpolicy:
            z_fit = dict(
                x=np.concatenate(ref_x_list),
                ix=np.concatenate(ref_ix_list),
                w=np.concatenate(ref_w_list),
            )
            del ref_x_list, ref_ix_list, ref_w_list
            if arm == "astra_sib_4bit":
                writes, bias = fit_layer_experts(
                    sw, mask[i], z_fit, center_bias=True, astra_legacy_ridge=False
                )
                op = astra_pack(sw, mask[i], writes, bias, bits=4)
            elif arm == "fix_r10_nobias":
                writes, _ = fit_layer_experts(
                    sw, mask[i], z_fit, ridge_scale=1.0, center_bias=False
                )
                op = pack_aligned(sw, mask[i], writes, bias=None, bits=bits, tile=tile)
            elif arm == "fix_r015_nobias":
                writes, _ = fit_layer_experts(
                    sw, mask[i], z_fit, ridge_scale=0.15, center_bias=False
                )
                op = pack_aligned(sw, mask[i], writes, bias=None, bits=bits, tile=tile)
            elif arm == "fix_r015_ess_nobias":
                writes, _ = fit_layer_experts(
                    sw,
                    mask[i],
                    z_fit,
                    ridge_scale=0.15,
                    adaptive_ess=True,
                    center_bias=False,
                )
                op = pack_aligned(sw, mask[i], writes, bias=None, bits=bits, tile=tile)
            else:
                raise ValueError(arm)
            b.mlp["switch_mlp"] = op
            h_ref = h_ref_next
            del sw, writes, z_fit
            mx.clear_cache()
            if (i + 1) % 10 == 0 or i == 0:
                print(
                    f"[{arm}] L{i:02d} {time.monotonic() - t0:.1f}s "
                    f"mem={mx.get_active_memory() >> 20}MiB",
                    flush=True,
                )
            continue

        # 2. On-policy: run h_cur through attention + hyper-connection to get real x_cur
        cur_x_list, cur_ix_list, cur_w_list = [], [], []
        for st in range(0, n_fit, bs):
            z = mx.array(fit_ids[st : st + bs])
            aop = b.attn_hyper_connection
            mop = b.mlp_hyper_connection
            hc = h_cur[st : st + bs]
            if "ple" in b:
                b.ple.ple_embedding.schedule_host_inputs(z, None)
                hc = hc + b.ple(hc, z, None, None if b.is_linear else "causal")
            a_in, ha, ia = aop(hc)
            att = b.linear_attn if b.is_linear else b.self_attn
            pos = mx.broadcast_to(mx.arange(z.shape[1])[None, None, :], (3, *z.shape))
            a_out = (
                att(a_in, mask=None, cache=None)
                if b.is_linear
                else att(a_in, mask="causal", cache=None, position_ids=pos)
            )
            x_c, _, _ = mop(ha, write=(a_out, ia))
            _, idx_c, prob_c, _ = paths(b.mlp, x_c)
            mx.eval(x_c, idx_c, prob_c)
            cur_x_list.append(array(x_c.astype(mx.float32)).reshape(-1, D))
            cur_ix_list.append(array(idx_c).reshape(-1, 8).astype("u1"))
            cur_w_list.append(array(prob_c).reshape(-1, 8).astype("f4"))

        ix_cur_all = np.concatenate(cur_ix_list)
        ix_ref_all = np.concatenate(ref_ix_list)
        overlap = float(
            np.mean((ix_cur_all[:, :, None] == ix_ref_all[:, None, :]).any(-1))
        )
        z_cur = dict(
            x=np.concatenate(cur_x_list),
            ix=ix_cur_all,
            w=np.concatenate(cur_w_list),
        )
        del ref_ix_list, cur_x_list, cur_ix_list, cur_w_list

        # Fit surviving channels on actual shifted x_cur (M2 uncentered, bias=0)
        writes, _ = fit_layer_experts(
            sw,
            mask[i],
            z_cur,
            ridge_scale=0.15,
            adaptive_ess=True,
            center_bias=False,
        )
        op = pack_aligned(sw, mask[i], writes, bias=None, bits=bits, tile=tile)
        b.mlp["switch_mlp"] = op
        del sw, writes, z_cur

        # 3. Advance h_cur through packed block i (and stream exact 4-stream shared absorber grams!)
        cur_next = []
        if use_absorb:
            w_sh = int(b.mlp.shared_expert.gate_proj.weight.shape[0])
            G_A = np.zeros((w_sh, w_sh), dtype=np.float64)
            G_B = np.zeros((w_sh, w_sh), dtype=np.float64)
            rhs_A = np.zeros((w_sh, D), dtype=np.float64)
            rhs_B = np.zeros((w_sh, D), dtype=np.float64)
            err_sq_B = 0.0
            proj_sq_B = 0.0
            n_elem_B = 0
            for st in range(0, n_fit, bs):
                ed = min(n_fit, st + bs)
                z = mx.array(fit_ids[st:ed])
                hc = h_cur[st:ed]
                aop = b.attn_hyper_connection
                mop = b.mlp_hyper_connection
                if "ple" in b:
                    b.ple.ple_embedding.schedule_host_inputs(z, None)
                    hc = hc + b.ple(hc, z, None, None if b.is_linear else "causal")
                a_in, ha, ia = aop(hc)
                att = b.linear_attn if b.is_linear else b.self_attn
                pos = mx.broadcast_to(mx.arange(z.shape[1])[None, None, :], (3, *z.shape))
                a_out = (
                    att(a_in, mask=None, cache=None)
                    if b.is_linear
                    else att(a_in, mask="causal", cache=None, position_ids=pos)
                )
                x_c, hx_c, ix_c = mop(ha, write=(a_out, ia))
                y_c = b.mlp(x_c)
                rc = hx_c + (y_c[..., None, :] * ix_c[..., None]).reshape(hx_c.shape)
                _, _, _, ash_c = paths(b.mlp, x_c)
                mx.eval(rc, ix_c, ash_c)
                cur_next.append(rc)

                # Stream into balanced A (idx%4 < 2) / B (idx%4 >= 2) float64 Grams (<25 MiB!)
                err4 = (
                    array(h_ref_next[st:ed].astype(mx.float32))
                    - array(rc.astype(mx.float32))
                ).reshape(ed - st, seq_len, 4, D)
                ix_np = array(ix_c.astype(mx.float32)).reshape(ed - st, seq_len, 4)
                ash_np = array(ash_c.astype(mx.float32)).reshape(ed - st, seq_len, w_sh)

                ix2 = np.sum(ix_np * ix_np, axis=-1, keepdims=True)
                w_proj = np.sqrt(np.maximum(ix2, 1e-8))
                rhs_tok = np.sum(err4 * ix_np[..., None], axis=2) / w_proj  # (B, T, D)
                a_tok = ash_np * w_proj  # (B, T, w_sh)

                trail_idx = np.arange(st, ed)
                mA = (trail_idx % 4) < 2
                mB = ~mA
                if mA.any():
                    aa = a_tok[mA].reshape(-1, w_sh).astype(np.float64)
                    ra = rhs_tok[mA].reshape(-1, D).astype(np.float64)
                    G_A += aa.T @ aa
                    rhs_A += aa.T @ ra
                if mB.any():
                    ab = a_tok[mB].reshape(-1, w_sh).astype(np.float64)
                    rb = rhs_tok[mB].reshape(-1, D).astype(np.float64)
                    G_B += ab.T @ ab
                    rhs_B += ab.T @ rb
                    err_sq_B += float(np.sum(err4[mB].astype(np.float64) ** 2))
                    proj_sq_B += float(np.sum(rb**2))
                    n_elem_B += int(err4[mB].size)

            h_cur_next = mx.concatenate(cur_next)
            mx.eval(h_cur_next)
            del cur_next

            dW_sh, abs_stats = solve_shared_from_grams(
                G_A, G_B, rhs_A, rhs_B, err_sq_B, n_elem_B, proj_sq_B
            )
            if dW_sh is not None:
                delta_mx = mx.array(dW_sh)
                old_down = b.mlp.shared_expert.down_proj
                b.mlp.shared_expert["down_proj"] = SharedEdit(old_down, delta_mx)
                # Re-advance h_cur_next cleanly through the updated block so next layer sees exact stream!
                cur_next2 = []
                for st in range(0, n_fit, bs):
                    z = mx.array(fit_ids[st : st + bs])
                    if "ple" in b:
                        b.ple.ple_embedding.schedule_host_inputs(z, None)
                    yc = native(b, h_cur[st : st + bs], z)
                    mx.eval(yc)
                    cur_next2.append(yc)
                h_cur_next = mx.concatenate(cur_next2)
                mx.eval(h_cur_next)
                del cur_next2

            diff_n = float(
                mx.sqrt(
                    mx.mean(
                        (h_cur_next.astype(mx.float32) - h_ref_next.astype(mx.float32))
                        ** 2
                    )
                ).item()
            )
            ref_n = float(mx.sqrt(mx.mean(h_ref_next.astype(mx.float32) ** 2)).item())
            layer_stats.append(
                dict(
                    layer=i,
                    router_overlap=round(overlap, 4),
                    rel_drift=round(diff_n / max(ref_n, 1e-12), 4),
                    **abs_stats,
                )
            )
        else:
            for st in range(0, n_fit, bs):
                z = mx.array(fit_ids[st : st + bs])
                if "ple" in b:
                    b.ple.ple_embedding.schedule_host_inputs(z, None)
                yc = native(b, h_cur[st : st + bs], z)
                mx.eval(yc)
                cur_next.append(yc)
            h_cur_next = mx.concatenate(cur_next)
            mx.eval(h_cur_next)
            del cur_next
            diff_n = float(
                mx.sqrt(
                    mx.mean(
                        (h_cur_next.astype(mx.float32) - h_ref_next.astype(mx.float32))
                        ** 2
                    )
                ).item()
            )
            ref_n = float(mx.sqrt(mx.mean(h_ref_next.astype(mx.float32) ** 2)).item())
            layer_stats.append(
                dict(
                    layer=i,
                    router_overlap=round(overlap, 4),
                    rel_drift=round(diff_n / max(ref_n, 1e-12), 4),
                )
            )

        h_ref = h_ref_next
        h_cur = h_cur_next
        mx.clear_cache()
        if (i + 1) % 5 == 0 or i == 0:
            last = layer_stats[-1]
            extra = (
                f" abs={last['accepted']}({last['val_rel_gain']*100:+.1f}%)"
                if use_absorb
                else ""
            )
            print(
                f"[{arm}] L{i:02d} {time.monotonic() - t0:.1f}s "
                f"ov={last['router_overlap']:.3f} drift={last['rel_drift']:.4f}{extra} "
                f"mem={mx.get_active_memory() >> 20}MiB",
                flush=True,
            )

    del h_ref, h_cur
    gc.collect()
    mx.clear_cache()
    info = dict(
        arm=arm,
        bits=bits,
        tile=tile,
        n_trails=n_fit,
        build_s=round(time.monotonic() - t0, 2),
        layers=layer_stats,
    )
    if layer_stats:
        info["mean_router_overlap"] = round(
            float(np.mean([s["router_overlap"] for s in layer_stats])), 4
        )
        info["final_rel_drift"] = layer_stats[-1]["rel_drift"]
        if use_absorb:
            info["n_shared_accepted"] = int(sum(s["accepted"] for s in layer_stats))
    return e, info


def run_single_arm(mask_name, arm, out_json, *, n_trails=256, bits=6, tile=64):
    STAGE0_OUT.mkdir(parents=True, exist_ok=True)
    ref_probs = ensure_ref_probs()
    mask = None if arm.startswith("zero_") else load_mask(mask_name)
    e, info = build_arm(mask, arm, n_trails=n_trails, bits=bits, tile=tile)
    rows = probe(e, ref_probs)
    summ = summarize_probe(rows)
    res = load(out_json) if out_json.exists() else {}
    key = f"{arm}_b{bits}" if not arm.startswith(("zero_", "delete_", "astra_")) else arm
    res[key] = dict(info=info, probe=summ)
    save(out_json, res)
    print(
        f"RESULT [{mask_name} | {key:<24}] KL={summ['kl']:.5f} NLL={summ['nll']:.4f} "
        f"(parent={summ['parent_nll']:.4f}) hits={summ['hits']}/{summ['total']} "
        f"build={info['build_s']}s",
        flush=True,
    )


def run_ablate_driver(mask_name, arms, *, n_trails=256, bits=6, tile=64):
    """Run each arm in a fresh subprocess so Metal wired RAM stays clean."""
    script = str(Path(__file__).resolve())
    py = sys.executable
    # Ensure ref_probs exists once before launching arms
    subprocess.run([py, script, "ref"], check=True)
    for arm in arms:
        cmd = [
            py,
            script,
            "arm",
            "--mask",
            mask_name,
            "--arm",
            arm,
            "--n-trails",
            str(n_trails),
            "--bits",
            str(bits),
            "--tile",
            str(tile),
        ]
        print(f"\n>>> Launching isolated arm: {arm} (bits={bits}, tile={tile})", flush=True)
        subprocess.run(cmd, check=True)


def run_work(mask_name, arm, tasks, seed, *, n_trails=256, bits=6, tile=64):
    from rung_long import long_work

    STAGE0_OUT.mkdir(parents=True, exist_ok=True)
    mask = None if arm.startswith("zero_") else load_mask(mask_name)
    tag = f"{arm}_b{bits}" if not arm.startswith(("zero_", "delete_", "astra_")) else arm
    dest = STAGE0_OUT / f"{mask_name}-{tag}"
    dest.mkdir(parents=True, exist_ok=True)
    e, info = build_arm(mask, arm, n_trails=n_trails, bits=bits, tile=tile)
    e.identity.update(
        nt_stage0=dict(mask=mask_name, arm=arm, bits=bits, tile=tile, n_trails=n_trails)
    )
    save(dest / "build_info.json", info)
    gc.collect()
    mx.clear_cache()
    long_work(e, dest, tasks=tuple(tasks), seed=seed)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["unit", "ref", "arm", "ablate", "work"])
    p.add_argument("--mask", default="per-route", choices=["per-route", "blind"])
    p.add_argument("--arms", nargs="+", default=None)
    p.add_argument("--arm", default="fix_onpolicy_absorb")
    p.add_argument("--n-trails", type=int, default=256)
    p.add_argument("--bits", type=int, default=6)
    p.add_argument("--tile", type=int, default=64)
    p.add_argument("--tasks", type=int, nargs="+", default=[4])
    p.add_argument("--seed", type=int, default=73)
    args = p.parse_args()

    if args.mode == "unit":
        check_nt_pack()
        return
    if args.mode == "ablate":
        default_arms = [
            "zero_nt4",
            "zero_nt6",
            "delete_astra4",
            "delete_nt6",
            "astra_sib_4bit",
            "fix_r10_nobias",
            "fix_r015_nobias",
            "fix_r015_ess_nobias",
            "fix_onpolicy_local",
            "fix_onpolicy_absorb",
        ]
        run_ablate_driver(
            args.mask,
            args.arms or default_arms,
            n_trails=args.n_trails,
            bits=args.bits,
            tile=args.tile,
        )
        return

    with worker():
        if args.mode == "ref":
            ensure_ref_probs()
            print("Saved ref_probe_f16.npy", flush=True)
        elif args.mode == "arm":
            out_json = STAGE0_OUT / f"ablate_{args.mask}.json"
            run_single_arm(
                args.mask,
                args.arm,
                out_json,
                n_trails=args.n_trails,
                bits=args.bits,
                tile=args.tile,
            )
        elif args.mode == "work":
            run_work(
                args.mask,
                args.arm,
                args.tasks,
                args.seed,
                n_trails=args.n_trails,
                bits=args.bits,
                tile=args.tile,
            )


if __name__ == "__main__":
    main()
