#!/usr/bin/env python3
"""Surgical Follow-Up on Full Pure-BF16 `Qwen4-35B-A3B` (`PLE=OFF`):
Isolates WHY all-40L all-token projection collapsed to 'AAAAAA', testing two clean regimes:

  - Regime A (`L26–L39` MoE = 11.3B params, all tokens): early entity/lexical layers untouched!
  - Regime B (`L20–L39` MoE = 16.1B params, all tokens): mid-late band!
  - Regime C (`L00–L39` ALL 40 layers, answer-step `t = -1` ONLY): prompt tokens `0..T-2` stay
    intact so the Attention/DeltaNet Courier builds a clean KV address book of all prompt
    concepts, while ALL 40 layers of MLP/MoE at the reasoning/answer step are forced into 3D/4D!

Includes matched k=0, Random 3D, PCA 3D, 4D (+Epistemic unlock), Trivia destruction, and
live verbatim greedy multi-token rollouts — $0 Colab credits on local Apple M5 Metal!
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from adapter import InterventionSpec, TraceResult  # noqa: E402
from basis import (  # noqa: E402
    build_matched_control_bases,
    build_steering_bases,
    extract_steering_vectors,
)
from stream_qwen4_35b import (  # noqa: E402
    OUT_DIR,
    Qwen435BStreamer,
    StreamArm,
    _score_logits_matrix,
)
from tasks import (  # noqa: E402
    ALL_FACULTIES,
    NEUTRAL_ANCHOR_PROMPTS,
    PRIMARY_FACULTIES,
    TRIVIA_PROBES,
    TaskItem,
    build_benchmark,
    compute_rep4,
    grade_yes_no_output,
)


def _apply_blob_with_pos(
    eng: Qwen435BStreamer,
    x: Any,  # [T, D]
    iv: InterventionSpec,
    L: int,
    is_k0: bool,
) -> Any:
    """Applies `courier_only` or `mlp_write_blob` either to ALL tokens or ONLY last token `t=-1`."""
    mx = eng.mx
    T = int(x.shape[0])
    mu_o = (iv.mu_out or {}).get(L)

    def _transform_slice(sl: Any) -> Any:
        if is_k0:
            if mu_o is None:
                return mx.zeros_like(sl)
            return mx.broadcast_to(mx.array(mu_o.astype(np.float32))[None, :].astype(eng.model.dtype), sl.shape)
        assert iv.bases is not None and L in iv.bases
        return eng._proj_mx(sl, iv.bases[L], mu_o)

    if iv.last_pos_only and T > 1:
        last_new = _transform_slice(x[-1:, :])
        return mx.concatenate([x[:-1, :], last_new], axis=0)
    return _transform_slice(x)


def stream_surgical_arms(
    eng: Qwen435BStreamer,
    seqs: Sequence[Sequence[int]],
    arms: Sequence[StreamArm],
    tag: str = "Surgical",
) -> Dict[str, np.ndarray]:
    """Exact 40L pure-BF16 batched streamer supporting `last_pos_only` on blob/k0 modes too!"""
    mx = eng.mx
    m = eng.model
    N = len(seqs)
    A = len(arms)
    lens = [len(s) for s in seqs]
    base_hs = eng._init_states(seqs)
    states: List[List[Any]] = [[h for h in base_hs] for _ in range(A)]

    active_sets: List[set] = []
    for arm in arms:
        if arm.iv is None or arm.iv.mode == "none":
            active_sets.append(set())
        elif arm.iv.layers is None:
            active_sets.append(set(range(eng.R)))
        else:
            active_sets.append(set(int(l) for l in arm.iv.layers))

    t0 = time.perf_counter()
    for L in range(eng.R):
        lay = m.layers[L]
        m_ins, h_passes, m_injs, meta = [], [], [], []
        for a_idx, arm in enumerate(arms):
            for i in range(N):
                h = states[a_idx][i]
                T = lens[i]
                a_in, hpa, ainj = lay.attn_hc(h)
                ao = lay.linear_attn(a_in) if lay.linear_attn is not None else lay.self_attn(a_in, m.inv_freq)
                h_pa = hpa + (ao[:, :, None, :] * ainj[:, :, :, None]).reshape(1, T, m.HC * m.D)
                mi, hpm, minj = lay.mlp_hc(h_pa)
                m_ins.append(mi.reshape(T, m.D))
                h_passes.append(hpm)
                m_injs.append(minj)
                meta.append((a_idx, i, T))

        x_cat = mx.concatenate(m_ins, axis=0)
        sh_cat = lay.shared_expert(x_cat)
        moe_cat = eng._eval_routed_moe_batched(L, x_cat, lay.router_w)
        mx.eval(sh_cat)
        del x_cat

        new_states: List[List[Any]] = [[None] * N for _ in range(A)]
        off = 0
        for idx, (a_idx, p_idx, T) in enumerate(meta):
            arm = arms[a_idx]
            iv = arm.iv
            is_act = L in active_sets[a_idx]
            sh_o = sh_cat[off : off + T]
            moe_o = moe_cat[off : off + T]
            off += T

            if arm.component == "moe_only":
                moe_eff = moe_o
                if is_act and iv is not None and iv.mode in ("courier_only", "mlp_write_blob"):
                    moe_eff = _apply_blob_with_pos(eng, moe_eff, iv, L, is_k0=(iv.mode == "courier_only"))
                m_out = (sh_o.astype(mx.float32) + moe_eff.astype(mx.float32)).astype(m.dtype)
            else:
                m_out = (sh_o.astype(mx.float32) + moe_o.astype(mx.float32)).astype(m.dtype)
                if is_act and iv is not None and iv.mode in ("courier_only", "mlp_write_blob"):
                    m_out = _apply_blob_with_pos(eng, m_out, iv, L, is_k0=(iv.mode == "courier_only"))

            new_states[a_idx][p_idx] = h_passes[idx] + (m_out.reshape(1, T, 1, m.D) * m_injs[idx][:, :, :, None]).reshape(1, T, m.HC * m.D)

        mx.eval(*[h for row in new_states for h in row])
        states = new_states
        del m_ins, h_passes, m_injs, sh_cat, moe_cat
        if L in (0, 9, 19, 29, 39):
            mx.clear_cache()
            print(f"  [{tag}] L{L:02d}/39 ({time.perf_counter()-t0:.1f}s, arms={A}x{N}, RSS={eng.peak_rss_gb()} GB)", flush=True)

    out_logits: Dict[str, np.ndarray] = {}
    for a_idx, arm in enumerate(arms):
        h_fin = m.final_mixer(mx.concatenate([h[:, -1:, :] for h in states[a_idx]], axis=0))
        lg = m.project_logits(h_fin)[:, 0, :].astype(mx.float32)
        mx.eval(lg)
        out_logits[arm.name] = np.array(lg, dtype=np.float32)
    return out_logits


def stream_surgical_greedy(
    eng: Qwen435BStreamer,
    seqs: Sequence[Sequence[int]],
    arms: Sequence[StreamArm],
    max_new_tokens: int = 8,
) -> Dict[str, List[Tuple[str, List[int], float]]]:
    """Exact live multi-token greedy rollout supporting `last_pos_only` (prefill t=-1 + all decode steps!)."""
    mx = eng.mx
    m = eng.model
    N = len(seqs)
    A = len(arms)
    caches = [[m.make_cache() for _ in range(N)] for _ in range(A)]
    cur_seqs = [[list(s) for s in seqs] for _ in range(A)]
    gen_ids: List[List[List[int]]] = [[[] for _ in range(N)] for _ in range(A)]
    done = [[False] * N for _ in range(A)]

    active_sets = [
        set() if (arm.iv is None or arm.iv.mode == "none") else (set(range(eng.R)) if arm.iv.layers is None else set(int(l) for l in arm.iv.layers))
        for arm in arms
    ]

    t0 = time.perf_counter()
    for step in range(int(max_new_tokens)):
        active_pairs = [(a, i) for a in range(A) for i in range(N) if not done[a][i]]
        if not active_pairs:
            break
        hs, t_lens = {}, {}
        for a, i in active_pairs:
            tok_in = cur_seqs[a][i] if step == 0 else [cur_seqs[a][i][-1]]
            e = m.lookup_embed(mx.array([tok_in], dtype=mx.int32))
            hs[(a, i)] = mx.tile(e, (1, 1, m.HC))
            t_lens[(a, i)] = len(tok_in)

        for L in range(eng.R):
            lay = m.layers[L]
            m_ins, hps, injs = [], [], []
            for a, i in active_pairs:
                T = t_lens[(a, i)]
                a_in, hpa, ainj = lay.attn_hc(hs[(a, i)])
                cslot = caches[a][i][L]
                ao = lay.linear_attn(a_in, cache_slot=cslot) if lay.linear_attn is not None else lay.self_attn(a_in, m.inv_freq, cache_slot=cslot)
                h_pa = hpa + (ao[:, :, None, :] * ainj[:, :, :, None]).reshape(1, T, m.HC * m.D)
                mi, hpm, minj = lay.mlp_hc(h_pa)
                m_ins.append(mi.reshape(T, m.D))
                hps.append(hpm)
                injs.append(minj)

            x_cat = mx.concatenate(m_ins, axis=0)
            sh_cat = lay.shared_expert(x_cat)
            moe_cat = eng._eval_routed_moe_batched(L, x_cat, lay.router_w)
            mx.eval(sh_cat)
            del x_cat

            off = 0
            for idx, (a, i) in enumerate(active_pairs):
                T = t_lens[(a, i)]
                arm = arms[a]
                iv = arm.iv
                is_act = L in active_sets[a]
                sh_o = sh_cat[off : off + T]
                moe_o = moe_cat[off : off + T]
                off += T

                if arm.component == "moe_only":
                    moe_eff = moe_o
                    if is_act and iv is not None and iv.mode in ("courier_only", "mlp_write_blob"):
                        moe_eff = _apply_blob_with_pos(eng, moe_eff, iv, L, is_k0=(iv.mode == "courier_only"))
                    m_out = (sh_o.astype(mx.float32) + moe_eff.astype(mx.float32)).astype(m.dtype)
                else:
                    m_out = (sh_o.astype(mx.float32) + moe_o.astype(mx.float32)).astype(m.dtype)
                    if is_act and iv is not None and iv.mode in ("courier_only", "mlp_write_blob"):
                        m_out = _apply_blob_with_pos(eng, m_out, iv, L, is_k0=(iv.mode == "courier_only"))

                hs[(a, i)] = hps[idx] + (m_out.reshape(1, T, 1, m.D) * injs[idx][:, :, :, None]).reshape(1, T, m.HC * m.D)
            mx.eval(*hs.values())
            del m_ins, hps, injs, sh_cat, moe_cat

        h_fin = m.final_mixer(mx.concatenate([hs[k][:, -1:, :] for k in active_pairs], axis=0))
        nxt = mx.argmax(m.project_logits(h_fin)[:, 0, :], axis=-1)
        mx.eval(nxt)
        for (a, i), tid in zip(active_pairs, nxt.tolist()):
            tid_i = int(tid)
            if tid_i in eng.stop_ids:
                done[a][i] = True
            else:
                gen_ids[a][i].append(tid_i)
                cur_seqs[a][i].append(tid_i)
        mx.clear_cache()
        print(f"  [Surgical Greedy] step {step + 1}/{max_new_tokens} active={len(active_pairs)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    out = {}
    for a, arm in enumerate(arms):
        rows = []
        for i in range(N):
            ids_i = gen_ids[a][i]
            rows.append((eng.tok.decode(ids_i, skip_special_tokens=True).strip(), ids_i, compute_rep4(ids_i)))
        out[arm.name] = rows
    return out


def main() -> None:
    t0 = time.perf_counter()
    bench = build_benchmark(n_per_faculty=8)
    discover, heldout = bench["discover"], bench["heldout"]
    trivia = list(TRIVIA_PROBES)

    eng = Qwen435BStreamer()

    # Stratified 16 heldout + 6 trivia (exact same eval set as main sweep!)
    eval_heldout: List[TaskItem] = []
    for f in ALL_FACULTIES:
        f_its = [it for it in heldout if it.faculty == f]
        eval_heldout.extend(f_its[j] for j in (0, 1, 4, 5) if j < len(f_its))
    eval_trivia = trivia[:6]

    disc_r_seqs = [eng.encode_prompt(it.prompt) for it in discover]
    disc_d_seqs = [eng.encode_prompt(it.direct_control) for it in discover]
    neut_seqs = [eng.encode_prompt(p) for p in NEUTRAL_ANCHOR_PROMPTS]
    eval_seqs = [eng.encode_prompt(it.prompt) for it in eval_heldout] + [eng.encode_prompt(p) for _, p, _, _ in eval_trivia]

    # 1. Discover + Neutral traces (72 prompts -> ~110s)
    print("\n=== STEP 1: DISCOVER + NEUTRAL TRACES (72 PROMPTS) ===", flush=True)
    rec_tr, rec_ex = eng.stream_pass_record(disc_r_seqs + disc_d_seqs + neut_seqs)
    n_d = len(discover)
    tr_r, tr_d, tr_n = rec_tr[:n_d], rec_tr[n_d : 2 * n_d], rec_tr[2 * n_d :]
    moe_r, moe_d, moe_n = rec_ex["moe_out"][:n_d], rec_ex["moe_out"][n_d : 2 * n_d], rec_ex["moe_out"][2 * n_d :]

    def _pack(rl: Sequence[TraceResult], dl: Sequence[TraceResult], nl: Sequence[TraceResult]) -> Dict[str, Any]:
        br: Dict[str, List[TraceResult]] = {f: [] for f in ALL_FACULTIES}
        bd: Dict[str, List[TraceResult]] = {f: [] for f in ALL_FACULTIES}
        for it, r, d in zip(discover, rl, dl):
            br[it.faculty].append(r)
            bd[it.faculty].append(d)
        mu_o = {L: np.mean([t.m_out[L] for t in nl], axis=0).astype(np.float64) for L in range(eng.R)}
        return {"reason": br, "direct": bd, "neutral": list(nl), "mu_out": mu_o}

    tr_tot = _pack(tr_r, tr_d, tr_n)
    tr_moe = _pack(
        [TraceResult(t.a_out, t.m_in, moe_r[i], t.h_mean, t.logits_last) for i, t in enumerate(tr_r)],
        [TraceResult(t.a_out, t.m_in, moe_d[i], t.h_mean, t.logits_last) for i, t in enumerate(tr_d)],
        [TraceResult(t.a_out, t.m_in, moe_n[i], t.h_mean, t.logits_last) for i, t in enumerate(tr_n)],
    )

    s_tot = extract_steering_vectors(tr_tot, ALL_FACULTIES, field="m_out")
    s_moe = extract_steering_vectors(tr_moe, ALL_FACULTIES, field="m_out")

    b3_tot = build_steering_bases(s_tot, PRIMARY_FACULTIES)["per_layer"]
    b4_tot = build_steering_bases(s_tot, ALL_FACULTIES)["per_layer"]
    b3_moe = build_steering_bases(s_moe, PRIMARY_FACULTIES)["per_layer"]
    b4_moe = build_steering_bases(s_moe, ALL_FACULTIES)["per_layer"]
    ctrl3_moe = build_matched_control_bases(tr_moe, k=3, field="m_out", seed=321, faculties=PRIMARY_FACULTIES)
    ctrl3_tot = build_matched_control_bases(tr_tot, k=3, field="m_out", seed=123, faculties=PRIMARY_FACULTIES)
    mu_tot = tr_tot["mu_out"]
    mu_moe = tr_moe["mu_out"]

    L26_39 = list(range(26, 40))
    L20_39 = list(range(20, 40))

    # 2. Surgical 16-arm Factorial (ONE 40L stream -> ~3.5 min!)
    print("\n=== STEP 2: SURGICAL REGIMES A (L26-39), B (L20-39), C (ALL 40L ANSWER-POS ONLY) ===", flush=True)
    arms = [
        StreamArm("00_Baseline_Full35B", None),
        # Regime A: L26-L39 MoE only (11.3B params), ALL tokens!
        StreamArm("A1_L26_39_MoE_k0_Neutral", InterventionSpec(mode="courier_only", mu_out=mu_moe, layers=L26_39), component="moe_only"),
        StreamArm("A2_L26_39_MoE_3D_Steer", InterventionSpec(mode="mlp_write_blob", bases=b3_moe, mu_out=mu_moe, layers=L26_39), component="moe_only"),
        StreamArm("A3_L26_39_MoE_3D_Random", InterventionSpec(mode="mlp_write_blob", bases=ctrl3_moe["random"], mu_out=mu_moe, layers=L26_39), component="moe_only"),
        StreamArm("A4_L26_39_MoE_3D_PCA", InterventionSpec(mode="mlp_write_blob", bases=ctrl3_moe["pca"], mu_out=mu_moe, layers=L26_39), component="moe_only"),
        StreamArm("A5_L26_39_MoE_4D_Unlock", InterventionSpec(mode="mlp_write_blob", bases=b4_moe, mu_out=mu_moe, layers=L26_39), component="moe_only"),
        # Regime B: L20-L39 MoE only (16.1B params), ALL tokens!
        StreamArm("B1_L20_39_MoE_k0_Neutral", InterventionSpec(mode="courier_only", mu_out=mu_moe, layers=L20_39), component="moe_only"),
        StreamArm("B2_L20_39_MoE_3D_Steer", InterventionSpec(mode="mlp_write_blob", bases=b3_moe, mu_out=mu_moe, layers=L20_39), component="moe_only"),
        StreamArm("B3_L20_39_MoE_3D_Random", InterventionSpec(mode="mlp_write_blob", bases=ctrl3_moe["random"], mu_out=mu_moe, layers=L20_39), component="moe_only"),
        StreamArm("B4_L20_39_MoE_4D_Unlock", InterventionSpec(mode="mlp_write_blob", bases=b4_moe, mu_out=mu_moe, layers=L20_39), component="moe_only"),
        # Regime C: ALL 40 LAYERS (L00-L39), Answer-Step t=-1 ONLY (Prompt Courier KV/DeltaNet 100% Intact!)
        StreamArm("C1_All40L_AnsPos_MoE_k0", InterventionSpec(mode="courier_only", mu_out=mu_moe, last_pos_only=True), component="moe_only"),
        StreamArm("C2_All40L_AnsPos_MoE_3D_Steer", InterventionSpec(mode="mlp_write_blob", bases=b3_moe, mu_out=mu_moe, last_pos_only=True), component="moe_only"),
        StreamArm("C3_All40L_AnsPos_MoE_3D_Random", InterventionSpec(mode="mlp_write_blob", bases=ctrl3_moe["random"], mu_out=mu_moe, last_pos_only=True), component="moe_only"),
        StreamArm("C4_All40L_AnsPos_MoE_3D_PCA", InterventionSpec(mode="mlp_write_blob", bases=ctrl3_moe["pca"], mu_out=mu_moe, last_pos_only=True), component="moe_only"),
        StreamArm("C5_All40L_AnsPos_MoE_4D_Unlock", InterventionSpec(mode="mlp_write_blob", bases=b4_moe, mu_out=mu_moe, last_pos_only=True), component="moe_only"),
        StreamArm("C6_All40L_AnsPos_TotMLP_k0", InterventionSpec(mode="courier_only", mu_out=mu_tot, last_pos_only=True), component="total_mlp"),
        StreamArm("C7_All40L_AnsPos_TotMLP_3D_Steer", InterventionSpec(mode="mlp_write_blob", bases=b3_tot, mu_out=mu_tot, last_pos_only=True), component="total_mlp"),
        StreamArm("C8_All40L_AnsPos_TotMLP_3D_Rand", InterventionSpec(mode="mlp_write_blob", bases=ctrl3_tot["random"], mu_out=mu_tot, last_pos_only=True), component="total_mlp"),
        StreamArm("C9_All40L_AnsPos_TotMLP_4D_Unlock", InterventionSpec(mode="mlp_write_blob", bases=b4_tot, mu_out=mu_tot, last_pos_only=True), component="total_mlp"),
    ]

    mid = len(arms) // 2
    lg_map: Dict[str, np.ndarray] = {}
    lg_map.update(stream_surgical_arms(eng, eval_seqs, arms[:mid], tag="SurgPartA"))
    gc.collect()
    lg_map.update(stream_surgical_arms(eng, eval_seqs, arms[mid:], tag="SurgPartB"))

    results: Dict[str, Any] = {}
    print(
        f"\n{'Arm':38s} | {'P3_Acc':>6s} {'P3_m':>6s} | {'Ded':>6s} {'Ind':>6s} {'Con':>6s} | {'Epi_A':>5s} {'Epi_m':>6s} | {'Triv1':>5s} {'TrivM':>6s}",
        flush=True,
    )
    print("-" * 114, flush=True)
    for arm in arms:
        sc = _score_logits_matrix(lg_map[arm.name], eval_heldout, eval_trivia, eng.token_id_for_word)
        results[arm.name] = sc
        pf = sc["per_faculty"]
        print(
            f"{arm.name:38s} | {sc['primary3_acc']:6.3f} {sc['primary3_margin']:+6.2f} | "
            f"{pf['deduction']['mean_margin']:+6.2f} {pf['induction']['mean_margin']:+6.2f} {pf['contradiction']['mean_margin']:+6.2f} | "
            f"{sc['epistemic_acc']:5.3f} {sc['epistemic_margin']:+6.2f} | "
            f"{sc['trivia_top1_acc']:5.3f} {sc['trivia_margin']:+6.2f}",
            flush=True,
        )

    # 3. Live Verbatim Multi-Token Greedy Rollouts on the Top Key Surgical Arms (12 prompts x 6 tokens!)
    print("\n=== STEP 3: LIVE VERBATIM GREEDY ROLLOUTS ON SURGICAL REGIMES ===", flush=True)
    g_h: List[TaskItem] = []
    for f in ALL_FACULTIES:
        g_h.extend([it for it in eval_heldout if it.faculty == f][:2])
    g_t = eval_trivia[:4]
    g_seqs = [eng.encode_prompt(it.prompt) for it in g_h] + [eng.encode_prompt(p) for _, p, _, _ in g_t]

    g_arms = [
        StreamArm("00_Baseline_Full35B", None),
        StreamArm("A1_L26_39_MoE_k0_Neutral", InterventionSpec(mode="courier_only", mu_out=mu_moe, layers=L26_39), component="moe_only"),
        StreamArm("A2_L26_39_MoE_3D_Steer", InterventionSpec(mode="mlp_write_blob", bases=b3_moe, mu_out=mu_moe, layers=L26_39), component="moe_only"),
        StreamArm("A5_L26_39_MoE_4D_Unlock", InterventionSpec(mode="mlp_write_blob", bases=b4_moe, mu_out=mu_moe, layers=L26_39), component="moe_only"),
        StreamArm("C2_All40L_AnsPos_MoE_3D_Steer", InterventionSpec(mode="mlp_write_blob", bases=b3_moe, mu_out=mu_moe, last_pos_only=True), component="moe_only"),
        StreamArm("C5_All40L_AnsPos_MoE_4D_Unlock", InterventionSpec(mode="mlp_write_blob", bases=b4_moe, mu_out=mu_moe, last_pos_only=True), component="moe_only"),
    ]
    g_out = stream_surgical_greedy(eng, g_seqs, g_arms, max_new_tokens=6)
    greedy_res: Dict[str, Any] = {}
    for arm in g_arms:
        rows_a = g_out[arm.name]
        h_rows = []
        for idx, it in enumerate(g_h):
            txt, _, r4 = rows_a[idx]
            ok = grade_yes_no_output(txt, it.gold, it.foil) and (r4 < 0.15)
            h_rows.append({"id": it.item_id, "faculty": it.faculty, "gold": it.gold, "ok": ok, "rep4": r4, "text": txt})
        t_rows = []
        for j, (tid, _, gw, _) in enumerate(g_t):
            txt, _, r4 = rows_a[len(g_h) + j]
            ok = (gw.lower() in txt.lower()) and (r4 < 0.15)
            t_rows.append({"id": tid, "gold": gw, "ok": ok, "rep4": r4, "text": txt})
        p3_g = float(np.mean([r["ok"] for r in h_rows if r["faculty"] in PRIMARY_FACULTIES]))
        epi_g = float(np.mean([r["ok"] for r in h_rows if r["faculty"] == "epistemic"]))
        triv_g = float(np.mean([r["ok"] for r in t_rows]))
        greedy_res[arm.name] = {
            "p3_greedy_acc": round(p3_g, 4),
            "epi_greedy_acc": round(epi_g, 4),
            "trivia_greedy_acc": round(triv_g, 4),
            "heldout_rows": h_rows,
            "trivia_rows": t_rows,
        }
        print(
            f"  [GREEDY {arm.name:34s}] P3={p3_g:.3f} Epi={epi_g:.3f} Triv={triv_g:.3f} | "
            f"h={[r['text'] for r in h_rows[:4]]} epi={[r['text'] for r in h_rows[6:8]]} triv={[r['text'] for r in t_rows]}",
            flush=True,
        )

    out_p = OUT_DIR / "report_qwen4_35b_surgical_followup.json"
    out_p.write_text(
        json.dumps(
            {
                "model": "Qwen4-35B-A3B_PureBF16_PLE_OFF_SurgicalFollowup",
                "results": results,
                "live_greedy": greedy_res,
                "elapsed_s": round(time.perf_counter() - t0, 1),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\n[SURGICAL DONE] Saved -> {out_p} ({round(time.perf_counter() - t0, 1)}s)", flush=True)


if __name__ == "__main__":
    main()
