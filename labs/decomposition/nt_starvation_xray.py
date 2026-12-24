"""Phase-0 60-Second Circuit Starvation X-Ray (`nt_starvation_xray.py`).

Measures causally (before rebuilding any `<3B` core):
  1. Verifies our clean domain-free Pillar-8 native `<tool_call>` loop (`arith`,
     `archive`, `test_box`) on the frozen 35B parent (`effort="low"`).
  2. Measures the EXACT fraction of active top-8 routing mass and surviving
     kept channels under the old `ckpt_SH_40L_E128_C32` mask across 5 token roles:
       - `think_prose`    : ordinary tokens inside `<think>...</think>`
       - `think_close`    : 3-token window around `</think>`
       - `eos_stop`       : 3-token window around assistant `<|im_end|>`
       - `tool_call_emit` : tokens from `<tool_call>` through `</tool_call>`
       - `post_tool_resp` : assistant tokens right after a `role="tool"` turn
  3. Runs those same 6 Pillar-8 native tool tasks live on `ckpt_SH_40L_E128_C32`
     (`ple_off=True`, ZERO hacks/masks/lexicons) to record the exact Before baseline.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from nt_clean_dye import _make_pillar8_tasks, run_native_p8_task


def classify_token_roles(ids: List[int], tok) -> Dict[str, np.ndarray]:
    arr = np.asarray(ids, dtype=np.int32)
    T = len(arr)
    tid_im_s = int(tok.control_id("<|im_start|>"))
    tid_im_e = int(tok.control_id("<|im_end|>"))
    tid_th_o = int(tok.control_id("<think>"))
    tid_th_c = int(tok.control_id("</think>"))
    tid_tc_o = int(tok.control_id("<tool_call>"))
    tid_tc_c = int(tok.control_id("</tool_call>"))

    # Identify assistant spans and tool-response spans
    think_prose = np.zeros(T, dtype=bool)
    think_close = np.zeros(T, dtype=bool)
    eos_stop = np.zeros(T, dtype=bool)
    tool_call_emit = np.zeros(T, dtype=bool)
    post_tool_resp = np.zeros(T, dtype=bool)

    # Locate role headers `<|im_start|>role\n`
    im_starts = np.flatnonzero(arr == tid_im_s)
    saw_tool_turn = False
    for idx_s, pos in enumerate(im_starts):
        end_pos = int(im_starts[idx_s + 1]) if idx_s + 1 < len(im_starts) else T
        hdr = tok.decode(arr[pos + 1 : min(pos + 4, end_pos)].tolist(), skip_special_tokens=False).strip().lower()
        if hdr.startswith("tool"):
            saw_tool_turn = True
            continue
        if not hdr.startswith("assistant"):
            continue
        # Assistant turn: [pos .. end_pos)
        sub = arr[pos:end_pos]
        # EOS window at turn end
        im_e_local = np.flatnonzero(sub == tid_im_e)
        for p_e in im_e_local:
            g = pos + int(p_e)
            eos_stop[max(pos, g - 1) : min(T, g + 2)] = True
        # </think> window and prose
        th_o_local = np.flatnonzero(sub == tid_th_o)
        th_c_local = np.flatnonzero(sub == tid_th_c)
        if len(th_o_local):
            s_th = pos + int(th_o_local[0]) + 1
            e_th = (pos + int(th_c_local[0])) if len(th_c_local) else end_pos
            if e_th > s_th:
                think_prose[s_th:e_th] = True
            if saw_tool_turn:
                post_tool_resp[s_th : min(end_pos, s_th + 24)] = True
        for p_c in th_c_local:
            g = pos + int(p_c)
            think_close[max(pos, g - 1) : min(T, g + 2)] = True
        # <tool_call> ... </tool_call>
        tc_os = np.flatnonzero(sub == tid_tc_o)
        tc_cs = np.flatnonzero(sub == tid_tc_c)
        for o_i, p_o in enumerate(tc_os):
            g_o = pos + int(p_o)
            g_c = (pos + int(tc_cs[o_i]) + 1) if o_i < len(tc_cs) else end_pos
            tool_call_emit[g_o : min(T, g_c)] = True
        # Exclude boundary windows from plain think_prose so buckets are clean
        think_prose &= ~(think_close | eos_stop | tool_call_emit)

    return dict(
        think_prose=think_prose,
        think_close=think_close,
        eos_stop=eos_stop,
        tool_call_emit=tool_call_emit,
        post_tool_resp=post_tool_resp,
    )


def run_starvation_xray():
    import mlx.core as mx
    from tree_run import worker, save
    from nt_fast_engine import fast_resident, _router_topk, FAST_OUT
    from nt_a2_ckpt import load_a2_checkpoint

    t0 = time.monotonic()
    out_dir = FAST_OUT / "clean_rcm"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = FAST_OUT / "sub3b_a2_philo/ckpt_SH_40L_E128_C32"
    assert ckpt_dir.exists(), f"Missing {ckpt_dir}"

    # Load saved 40-layer kept-expert masks from SH_40L_E128_C32
    kept_expert_mask = np.zeros((40, 256), dtype=bool)
    kept_ch_counts = np.zeros((40, 256), dtype=np.float32)
    for L in range(40):
        f = np.load(ckpt_dir / f"L{L:02d}.npz")
        dl = f["drop_l"].astype(bool)
        kept_ch_counts[L] = (~dl).sum(axis=1).astype(np.float32)
        kept_expert_mask[L] = kept_ch_counts[L] > 0

    all_p8 = _make_pillar8_tasks()
    # Pick 2 arith, 2 archive, 2 test_box (6 quick tasks)
    probe_tasks = [all_p8[0], all_p8[2], all_p8[14], all_p8[15], all_p8[28], all_p8[32]]

    with worker():
        e = fast_resident()
        e.effort = "low"
        mx.set_cache_limit(128 << 20)
        tok = e.tok
        net = e.model.model

        # Step 1: Generate 6 pristine native <tool_call> trajectories on the 35B parent
        print("\n=== [X-Ray 1/3] Frozen 35B Parent on 6 Domain-Free Pillar-8 Native Tool Tasks ===", flush=True)
        parent_trails = []
        for task in probe_tasks:
            r = run_native_p8_task(e, task, max_turns=6, max_step_tokens=640, max_total_tokens=1408)
            parent_trails.append(r)
            print(
                f"  [Parent {task['id']}] clean={r['finished_clean']} toks={r['n_tokens']:4d} "
                f"calls={r['n_ok_calls']}/{r['n_calls']} <tc>={r['n_tool_open']} </think>={r['n_think_close']} "
                f"ans={r['final_answer'][:100]!r}",
                flush=True,
            )

        # Also pull 4 short complete-to-EOS trails from philo_eos14 (unspliced!)
        eos14 = json.loads((FAST_OUT / "trails/philo_eos14_n14.json").read_text())["trails"]
        short_eos = sorted(eos14, key=len)[:4]
        xray_seqs = [r["ids"] for r in parent_trails] + [list(map(int, tr)) for tr in short_eos]
        role_masks = [classify_token_roles(seq, tok) for seq in xray_seqs]
        roles = ("think_prose", "think_close", "eos_stop", "tool_call_emit", "post_tool_resp")
        role_tok_counts = {rk: int(sum(int(m[rk].sum()) for m in role_masks)) for rk in roles}
        print("\nX-Ray token counts by role:", role_tok_counts, flush=True)

        # Step 2: Single 40-layer pass measuring SH_40L routing-mass & active-channel survival by role!
        print("\n=== [X-Ray 2/3] Measuring SH_40L_E128_C32 Survival Across Token Roles (L00..L39) ===", flush=True)
        h_list = []
        z_list = []
        for seq in xray_seqs:
            z = mx.array(np.asarray(seq, dtype=np.int32)[None, :])
            h = mx.tile(net.embed_tokens(z), (1, 1, 4))
            mx.eval(h)
            z_list.append(z)
            h_list.append(h)

        # Accumulators: per-layer & global routing-mass coverage and weighted kept-channels per role
        role_mass_sum = {rk: np.zeros(40, dtype=np.float64) for rk in roles}
        role_ch_sum = {rk: np.zeros(40, dtype=np.float64) for rk in roles}
        role_n_sum = {rk: np.zeros(40, dtype=np.float64) for rk in roles}

        for L, b in enumerate(net.layers):
            ke_L = kept_expert_mask[L]  # (256,)
            kc_L = kept_ch_counts[L]    # (256,)
            nxt_h = []
            for s_i, (z, hc, rm) in enumerate(zip(z_list, h_list, role_masks)):
                T_s = int(z.shape[1])
                pos = mx.broadcast_to(mx.arange(T_s)[None, None, :], (3, 1, T_s))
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
                xc, hxc, mic = b.mlp_hyper_connection(ha, write=(a_out, ia))
                idx, prob = _router_topk(b.mlp.gate(xc), b.mlp.norm_topk_prob)
                y_mlp = b.mlp(xc)
                hn = hxc + (y_mlp[..., None, :] * mic[..., None]).reshape(hxc.shape)
                mx.eval(idx, prob, hn)

                ix_np = np.asarray(idx[0])                     # (T, 8)
                pr_np = np.asarray(prob[0], dtype=np.float32)  # (T, 8)
                kept_mass_t = (pr_np * ke_L[ix_np]).sum(axis=-1)    # (T,)
                kept_ch_t = (pr_np * kc_L[ix_np]).sum(axis=-1)      # (T,) expected channels per active slot
                for rk in roles:
                    m_r = rm[rk]
                    if m_r.any():
                        role_mass_sum[rk][L] += float(kept_mass_t[m_r].sum())
                        role_ch_sum[rk][L] += float(kept_ch_t[m_r].sum())
                        role_n_sum[rk][L] += float(m_r.sum())

                nxt_h.append(hn)
                h_list[s_i] = None
            h_list = nxt_h
            if (L + 1) % 10 == 0:
                mx.clear_cache()

        summary_roles = {}
        for rk in roles:
            tot_n = np.maximum(role_n_sum[rk], 1.0)
            layer_cov = role_mass_sum[rk] / tot_n
            layer_ch = role_ch_sum[rk] / tot_n
            summary_roles[rk] = dict(
                n_tokens=role_tok_counts[rk],
                mean_mass_cov=round(float(layer_cov.mean()), 4),
                early_L04_19_cov=round(float(layer_cov[4:20].mean()), 4),
                late_L20_39_cov=round(float(layer_cov[20:40].mean()), 4),
                min_layer_cov=round(float(layer_cov.min()), 4),
                min_layer_idx=int(np.argmin(layer_cov)),
                mean_w_channels=round(float(layer_ch.mean()), 2),
                per_layer_cov=[round(float(x), 4) for x in layer_cov],
            )
            print(
                f"  Role [{rk:14s}] toks={role_tok_counts[rk]:4d} | "
                f"mass_cov={summary_roles[rk]['mean_mass_cov']*100:5.1f}% "
                f"(L04-19={summary_roles[rk]['early_L04_19_cov']*100:5.1f}%, "
                f"L20-39={summary_roles[rk]['late_L20_39_cov']*100:5.1f}%, "
                f"worst=L{summary_roles[rk]['min_layer_idx']:02d}:{summary_roles[rk]['min_layer_cov']*100:4.1f}%)",
                flush=True,
            )

        del e, net, tok, b, h_list, z_list
        gc.collect()
        mx.clear_cache()

        # Step 3: Live Before baseline of SH_40L_E128_C32 (ple_off=True, ZERO hacks) on the 6 Pillar-8 tasks!
        print("\n=== [X-Ray 3/3] Live Before Baseline: SH_40L_E128_C32 (ple_off=True, 0 hacks) ===", flush=True)
        e_sh, _meta = load_a2_checkpoint(ckpt_dir, ple_off=True)
        e_sh.effort = "low"
        sh_live = []
        for task in probe_tasks:
            r = run_native_p8_task(e_sh, task, max_turns=4, max_step_tokens=512, max_total_tokens=1280)
            sh_live.append(
                dict(
                    id=r["id"],
                    kind=r["kind"],
                    finished_clean=r["finished_clean"],
                    n_tokens=r["n_tokens"],
                    n_calls=r["n_calls"],
                    n_ok_calls=r["n_ok_calls"],
                    n_tool_open=r["n_tool_open"],
                    n_think_close=r["n_think_close"],
                    step_stops=r["step_stops"],
                    final_answer=r["final_answer"],
                )
            )
            print(
                f"  [SH_40L_ple0 {task['id']}] clean={r['finished_clean']} toks={r['n_tokens']:4d} "
                f"calls={r['n_ok_calls']}/{r['n_calls']} <tc>={r['n_tool_open']} </think>={r['n_think_close']} "
                f"ans={r['final_answer'][:120]!r}",
                flush=True,
            )
        del e_sh
        gc.collect()
        mx.clear_cache()

        report = dict(
            ckpt=str(ckpt_dir),
            wall_s=round(time.monotonic() - t0, 2),
            parent_p8=[{k: v for k, v in r.items() if k != "ids"} for r in parent_trails],
            role_survival=summary_roles,
            sh40_ple0_before=sh_live,
        )
        out_p = out_dir / "starvation_xray.json"
        save(out_p, report)
        print(f"\nSTARVATION X-RAY SAVED -> {out_p} ({report['wall_s']}s)", flush=True)


if __name__ == "__main__":
    run_starvation_xray()
