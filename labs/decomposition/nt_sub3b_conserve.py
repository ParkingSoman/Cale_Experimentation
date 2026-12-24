"""<3B Pure-Philosophical RCM Conservation & Layer-Autopsy Lab (`0` SGD, `0` Extra Params).

Built to solve the <3B (`97%` routed cut) wall scientifically without smearing trivia:
  1. `autopsy`: 20-second Layer-Band Autopsy at `97%` Pure Deletion — restores one 4-layer
     band at a time to reveal which exact layers drive the `97%` KL/loop cliff.
  2. `shared_conserve` (Arm 3 — Zero Routed Smearing!):
     Keeps all surviving `3%` routed reasoning neurons 100% UNTOUCHED, and runs an exact
     causal on-policy `L00 -> L39` wave on our variable-length run-to-EOS philosophical
     trails, absorbing ONLY the 7-pillar philosophical reasoning residual `(y_orig - y_kept)`
     into each layer's existing `shared_expert.down_proj` (`SharedEdit`, split-half certified,
     ZERO extra parameters!).
  3. `twin_conserve` (Arm 4 — Strict R^2 >= 0.20 Surgical Intra-Core Folding + SharedEdit):
     ONLY folds a dropped channel into kept routed channels if Half-B error drops by >= 20%
     (rejecting unrelated/orthogonal smearing!), plus on-policy `shared_expert` conservation.
  4. Evaluates every candidate directly on our `<3B` Cognitive Harness Lab (Unseen 7-Pillar
     Naked Reasoning + External-PLE Grounding A/B + Active `[[DEFINE]]` Lookup) + live
     Topia G4 & Socratic Trivia Silence (`0` trivia leaks)!
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import os
import time
from pathlib import Path
import numpy as np
import mlx.core as mx

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from tree_run import worker, save, load
from tree_transport import SharedEdit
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
from nt_fold import (
    _launch_layer_certified_fast,
    _finalize_layer_certified_fast,
    _accum_shared_grams,
    fit_sameblock_shared_parent_from_grams,
)
from nt_sub3b_screen import MaskedGate

IMP_OUT = FAST_OUT / "importance"
CONS_OUT = FAST_OUT / "sub3b_conserve"


def run_layer_autopsy(mask_name="nt_philo_eos14_union4_97"):
    """Measure exact per-band KL impact at 97% Pure Deletion (~25s total)."""
    CONS_OUT.mkdir(parents=True, exist_ok=True)
    mask = np.load(IMP_OUT / f"{mask_name}.npz")["drop"].astype(bool)
    ref = ensure_ref_probs()

    print(f"\n=== 4-Layer Band Autopsy on {mask_name} (Restoring 1 Band at a Time) ===", flush=True)
    e = fast_resident()
    orig_sws = [b.mlp.switch_mlp for b in e.model.model.layers]
    del_sws = []
    for i, b in enumerate(e.model.model.layers):
        fast_ram_guard()
        writes, _, _ = delete_writes(orig_sws[i], mask[i])
        op = pack_aligned(orig_sws[i], mask[i], writes, bias=None, bits=6, tile=64)
        del_sws.append(op)
        b.mlp["switch_mlp"] = op
        del writes

    base_pr = probe_fast(e, ref)
    print(f"  [ALL 40L at 97% cut] KL={base_pr['kl']:.5f} NLL={base_pr['nll']:.4f} hits={base_pr['hits']}/{base_pr['total']}", flush=True)

    rows = []
    for b_st in range(0, 40, 4):
        b_ed = b_st + 4
        for l in range(b_st, b_ed):
            e.model.model.layers[l].mlp["switch_mlp"] = orig_sws[l]
        pr = probe_fast(e, ref)
        for l in range(b_st, b_ed):
            e.model.model.layers[l].mlp["switch_mlp"] = del_sws[l]
        dkl = base_pr["kl"] - pr["kl"]
        kept_pct = float((~mask[b_st:b_ed]).mean() * 100.0)
        rows.append(dict(band=f"L{b_st:02d}-L{b_ed-1:02d}", kept_pct=round(kept_pct, 2), kl=pr["kl"], dkl=round(dkl, 5), hits=pr["hits"]))
        print(
            f"  Restore L{b_st:02d}-L{b_ed-1:02d} (kept={kept_pct:4.2f}%): "
            f"KL={pr['kl']:.5f} (dKL={dkl:+.5f}) NLL={pr['nll']:.4f} hits={pr['hits']}/{pr['total']}",
            flush=True,
        )

    save(CONS_OUT / f"autopsy_{mask_name}.json", dict(base=base_pr, bands=rows))
    del e, orig_sws, del_sws
    gc.collect()
    mx.clear_cache()


def _load_eos_trails_capped(eos_json, max_tok_per_trail=2048):
    """Load variable-length EOS trails, keeping full prompt + tail around </think> & EOS if > max_tok."""
    d = load(Path(eos_json))
    trails = []
    for tr in d["trails"]:
        if len(tr) <= max_tok_per_trail:
            trails.append(tr)
        else:
            # Keep first half (prompt + early reasoning) and final half (</think> + full answer + EOS!)
            half = max_tok_per_trail // 2
            trails.append(tr[:half] + tr[-half:])
    return trails


def build_conserved_sub3b(
    mask,
    eos_json,
    *,
    arm="shared_conserve",
    router_mask=False,
    max_tok_per_trail=2048,
    min_fold_gain=0.20,
    bits=6,
    tile=64,
):
    """Causal on-policy L00->L39 conservation on variable-length run-to-EOS 7-pillar dye!

    Arms:
      - `shared_conserve`: 100% UNTOUCHED surviving routed neurons + split-half-certified
        on-policy `shared_expert.down_proj` conservation (ZERO routed smearing, ZERO extra params!).
      - `twin_conserve`: Strict high-R^2 (`gain >= min_fold_gain`) surgical intra-expert folding
        + on-policy `shared_expert.down_proj` conservation.
      - `full_conserve`: Standard split-half certified `nt_fold` (`gain >= 0.005`) + `shared_expert`.
    """
    t0 = time.monotonic()
    trails = _load_eos_trails_capped(eos_json, max_tok_per_trail=max_tok_per_trail)
    n_tr = len(trails)
    lens = np.array([len(tr) for tr in trails], dtype=np.int32)
    med_len = float(np.median(lens))
    trail_rms_scale = np.sqrt(lens / max(med_len, 1.0)).astype(np.float32)

    e = fast_resident()
    net = e.model.model
    mx.set_cache_limit(128 << 20)

    z_list = [mx.array(np.asarray(tr, dtype=np.int32)[None, :]) for tr in trails]
    h_cur_list = []
    for z in z_list:
        hr = mx.tile(net.embed_tokens(z), (1, 1, 4))
        mx.eval(hr)
        h_cur_list.append(hr)

    n_parent_acc = 0
    layer_stats = []

    # Monkey-patch threshold cleanly if using strict `twin_conserve`
    import nt_fold as _ntf
    orig_solve = _ntf._solve_one_expert_factored

    def _strict_solve(job):
        e_id, C_full, ok, alpha = orig_solve(job)
        if not ok:
            return e_id, None, False, 0.0
        # Re-verify strict Half-B variance reduction >= min_fold_gain!
        _, _, GB, _, RB, GddB, W_dd = job
        W64 = 0.5 * (W_dd.astype(np.float64) + W_dd.astype(np.float64).T)
        yB_sq = float(np.sum(GddB.astype(np.float64) * W64))
        C64 = C_full.astype(np.float64)
        # Residual norm^2 on Half B: tr((GddB + C^T GB C - 2 C^T RB) W)
        pred_B = C64.T @ GB.astype(np.float64) @ C64 - 2.0 * (C64.T @ RB.astype(np.float64))
        eB = yB_sq + float(np.sum(pred_B * W64))
        if (not np.isfinite(eB)) or (eB > (1.0 - min_fold_gain) * yB_sq):
            return e_id, None, False, 0.0
        return e_id, C_full, True, alpha

    with ThreadPoolExecutor(max_workers=6) as pool:
        for i, b in enumerate(net.layers):
            fast_ram_guard(15.0)
            sw_orig = b.mlp.switch_mlp
            sh = b.mlp.shared_expert
            dead = mask[i].all(axis=1)
            if router_mask and dead.any() and (~dead).sum() >= 8:
                b.mlp["gate"] = MaskedGate(b.mlp.gate, dead)

            # Step 1: Run attention & hyper-connections on live on-policy h_cur_list!
            x_list, hx_list, mi_list, ix_list, w_list, sc_list = [], [], [], [], [], []
            for r in range(n_tr):
                z = z_list[r]
                hc = h_cur_list[r]
                T_r = int(z.shape[1])
                pos = mx.broadcast_to(mx.arange(T_r)[None, None, :], (3, 1, T_r))
                if "ple" in b:
                    b.ple.ple_embedding.schedule_host_inputs(z, None)
                    hc = hc + b.ple(hc, z, None, None if b.is_linear else "causal")
                a_in, ha, ia = b.attn_hyper_connection(hc)
                att = b.linear_attn if b.is_linear else b.self_attn
                a_out = (
                    att(a_in, mask=None, cache=None)
                    if b.is_linear
                    else att(a_in, mask="causal", cache=None, position_ids=pos)
                )
                x_r, hx_r, mi_r = b.mlp_hyper_connection(ha, write=(a_out, ia))
                idx_r, prob_r = _router_topk(b.mlp.gate(x_r), b.mlp.norm_topk_prob)
                rms_r = mx.sqrt(mx.mean(hx_r.astype(mx.float32) ** 2, axis=-1)) * float(trail_rms_scale[r])
                mx.eval(x_r, hx_r, mi_r, idx_r, prob_r, rms_r)

                rms_np = np.asarray(rms_r).reshape(-1).astype(np.float32)
                pos_ok = (np.arange(T_r) > 0).astype(np.float32)
                tok_sc = np.where(pos_ok > 0, 1.0 / np.maximum(rms_np, 1e-4), 0.0).astype(np.float32)

                x_list.append(x_r)
                hx_list.append(hx_r)
                mi_list.append(mi_r)
                ix_list.append(idx_r)
                w_list.append(prob_r)
                sc_list.append(tok_sc)
                h_cur_list[r] = None

            # Step 2: Build op_new (either 100% untouched Pure Deletion OR surgical intra-expert fold)
            st_intra = dict(n_imp=0, n_zero=int((~dead).sum()), mean_alpha=0.0, neg_rival=0.0)
            if arm == "shared_conserve":
                writes_np, _, _ = delete_writes(sw_orig, mask[i])
                op_new = pack_aligned(sw_orig, mask[i], writes_np, bias=None, bits=bits, tile=tile)
                del writes_np
            else:
                x_gpu = mx.concatenate([x_r.reshape(-1, D) for x_r in x_list], axis=0)
                ix_np = np.concatenate([np.asarray(ix_r).reshape(-1, 8) for ix_r in ix_list], axis=0)
                w_np = np.concatenate([np.asarray(w_r).reshape(-1, 8) for w_r in w_list], axis=0)
                sc_all = np.concatenate(sc_list, axis=0)
                w_eff = w_np * sc_all[:, None]
                split_A_tok = np.concatenate(
                    [np.full(len(trails[r]), (r % 2 == 0), dtype=bool) for r in range(n_tr)]
                )
                if arm == "twin_conserve":
                    _ntf._solve_one_expert_factored = _strict_solve
                try:
                    futs, counts, keep_cs, drop_cs = _launch_layer_certified_fast(
                        sw_orig, mask[i], x_gpu, ix_np, w_eff, split_A_tok, pool
                    )
                    writes_mx, st_intra = _finalize_layer_certified_fast(
                        sw_orig, futs, counts, keep_cs, drop_cs
                    )
                finally:
                    _ntf._solve_one_expert_factored = orig_solve
                op_new = pack_aligned(sw_orig, mask[i], writes_mx, bias=None, bits=bits, tile=tile)
                del x_gpu, writes_mx, futs

            b.mlp["switch_mlp"] = op_new

            # Step 3: Accumulate split-half shared_expert Grams on live on-policy residuals!
            w_sh = int(sh.gate_proj.weight.shape[0])
            GA_sh = mx.zeros((w_sh, w_sh), dtype=mx.float32)
            GB_sh = mx.zeros((w_sh, w_sh), dtype=mx.float32)
            rhsA_sh = mx.zeros((w_sh, D), dtype=mx.float32)
            rhsB_sh = mx.zeros((w_sh, D), dtype=mx.float32)
            yB_sq_sh = mx.zeros((), dtype=mx.float32)

            ash_list = []
            nxt_list = []
            for r in range(n_tr):
                xc = x_list[r]
                ixc = ix_list[r]
                wc_f = w_list[r][..., None]
                y_o = mx.sum(sw_orig(xc, ixc).astype(mx.float32) * wc_f, axis=-2)
                op_out = op_new(xc, ixc)
                y_c = mx.sum(op_out.astype(mx.float32) * wc_f, axis=-2)

                g_s = sh.gate_proj(xc)
                act_s = g_s * mx.sigmoid(g_s) * sh.up_proj(xc)
                scale_s = b.mlp._shared_expert_scale(xc)
                ash_c = act_s * scale_s
                y_sh_c = sh.down_proj(act_s) * scale_s

                sc_3d = mx.array(sc_list[r].reshape(1, -1, 1))
                mA_r = mx.array([[[1.0 if (r % 2 == 0) else 0.0]]], dtype=mx.float32)
                GA_sh, rhsA_sh, GB_sh, rhsB_sh, yB_sq_sh = _accum_shared_grams(
                    y_o, y_c, ash_c, sc_3d, mA_r, GA_sh, rhsA_sh, GB_sh, rhsB_sh, yB_sq_sh
                )

                y_base = y_c.astype(xc.dtype) + y_sh_c
                h_base = hx_list[r] + (y_base[..., None, :] * mi_list[r][..., None]).reshape(hx_list[r].shape)
                mx.eval(GA_sh, rhsA_sh, GB_sh, rhsB_sh, yB_sq_sh, ash_c, h_base)
                ash_list.append(ash_c)
                nxt_list.append(h_base)
                hx_list[r] = None

            del sw_orig, x_list, ix_list, w_list

            dW_parent, p_gain, p_c = fit_sameblock_shared_parent_from_grams(
                np.asarray(GA_sh, dtype=np.float64),
                np.asarray(GB_sh, dtype=np.float64),
                np.asarray(rhsA_sh, dtype=np.float64),
                np.asarray(rhsB_sh, dtype=np.float64),
                float(yB_sq_sh.item()),
                min_gain=0.002,
            )
            parent_ok = False
            if dW_parent is not None:
                dW_mx = mx.array(dW_parent)
                b.mlp.shared_expert["down_proj"] = SharedEdit(sh.down_proj, dW_mx)
                parent_ok = True
                n_parent_acc += 1
                dW_bf = dW_mx.astype(nxt_list[0].dtype)
                for r in range(n_tr):
                    delta_y = ash_list[r] @ dW_bf
                    nxt_list[r] = nxt_list[r] + (
                        delta_y[..., None, :] * mi_list[r][..., None]
                    ).reshape(nxt_list[r].shape)
                    mx.eval(nxt_list[r])

            h_cur_list = nxt_list
            del ash_list, mi_list, GA_sh, GB_sh, rhsA_sh, rhsB_sh, yB_sq_sh
            layer_stats.append(dict(layer=i, n_imp=st_intra["n_imp"], parent_ok=parent_ok, parent_gain=round(p_gain, 4)))
            if (i + 1) % 8 == 0 or i == 0:
                print(
                    f"  [{arm}] L{i:02d} {time.monotonic() - t0:.1f}s | imp={st_intra['n_imp']} "
                    f"shared_ok={parent_ok}({p_gain*100:+.2f}%) mem={mx.get_active_memory() >> 20}MiB",
                    flush=True,
                )

    del h_cur_list, z_list
    gc.collect()
    mx.clear_cache()
    info = dict(
        arm=arm,
        router_mask=router_mask,
        n_trails=n_tr,
        n_parent_accepted=n_parent_acc,
        mean_parent_gain=round(float(np.mean([s["parent_gain"] for s in layer_stats if s["parent_ok"]])) if n_parent_acc else 0.0, 4),
        mean_imp_experts=round(float(np.mean([s["n_imp"] for s in layer_stats])), 1),
        build_s=round(time.monotonic() - t0, 2),
        layers=layer_stats,
    )
    return e, info


def run_eval_arm(mask_name, eos_json, arm, rmask, do_harness, do_topia, tasks, seed):
    from nt_rcm_harness import (
        NAKED_7PILLAR_TESTS,
        GROUNDING_AB_TESTS,
        build_external_ple_block,
        _score_generation,
        _run_battery3,
    )

    CONS_OUT.mkdir(parents=True, exist_ok=True)
    mask = np.load(IMP_OUT / f"{mask_name}.npz")["drop"].astype(bool)
    ref = ensure_ref_probs()
    e, info = build_conserved_sub3b(mask, eos_json, arm=arm, router_mask=rmask)
    e.effort = "low"
    pr = probe_fast(e, ref)
    print(
        f"\nRESULT [{mask_name} | {arm} | rmask={rmask}] "
        f"KL={pr['kl']:.5f} NLL={pr['nll']:.4f} (parent={pr['parent_nll']:.4f}) "
        f"hits={pr['hits']}/{pr['total']} shared_acc={info['n_parent_accepted']}/40 "
        f"(mean_gain={info['mean_parent_gain']*100:+.2f}%) build={info['build_s']}s",
        flush=True,
    )

    report = dict(mask=mask_name, arm=arm, rmask=rmask, probe=pr, info={k: v for k, v in info.items() if k != "layers"})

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
                f"      ANS: {(sc['answer_preview'] or '(NO </think>: ' + sc['think_preview'][:160] + ')')[:220]}",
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
                    f"      OUT: {(sc['answer_preview'] or sc['think_preview'])[:200]}",
                    flush=True,
                )
            b2_rows.append(row)

        b3_rows = _run_battery3(e, max_tokens=384)
        n_eos = sum(1 for r in b1_rows if r["stop"] == "eos")
        n_cl = sum(1 for r in b1_rows if r["closed_think"])
        n_kw = sum(1 for r in b1_rows if r["kw_hit"])
        print(
            f"\nHARNESS SUMMARY [{mask_name} | {arm}]: EOS={n_eos}/7 | closed_</think>={n_cl}/7 | kw={n_kw}/7 | B3={b3_rows[0]['lookups_used']}",
            flush=True,
        )
        report.update(battery1=b1_rows, battery2=b2_rows, battery3=b3_rows)

    tag = f"{mask_name}__{arm}__rm{int(rmask)}"
    save(CONS_OUT / f"{tag}.json", report)

    if do_topia:
        dest = CONS_OUT / f"{tag}__s{seed}"
        dest.mkdir(parents=True, exist_ok=True)
        save(dest / "build_info.json", report)
        run_work_fast(e, dest, tasks=tasks, seed=seed, cap=16384)

    del e
    gc.collect()
    mx.clear_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["autopsy", "run"])
    p.add_argument("--mask", default="nt_philo_eos14_union4_97")
    p.add_argument("--eos-json", default=str(FAST_OUT / "trails/philo_eos14_n14.json"))
    p.add_argument("--arm", choices=["shared_conserve", "twin_conserve", "full_conserve"], default="shared_conserve")
    p.add_argument("--rmask", action="store_true")
    p.add_argument("--harness", action="store_true")
    p.add_argument("--topia", action="store_true")
    p.add_argument("--tasks", type=int, nargs="+", default=[4])
    p.add_argument("--seed", type=int, default=73)
    args = p.parse_args()
    with worker():
        if args.cmd == "autopsy":
            run_layer_autopsy(args.mask)
        else:
            run_eval_arm(args.mask, args.eos_json, args.arm, args.rmask, args.harness, args.topia, args.tasks, args.seed)


if __name__ == "__main__":
    main()
