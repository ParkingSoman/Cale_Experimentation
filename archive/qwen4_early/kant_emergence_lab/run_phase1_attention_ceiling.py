#!/usr/bin/env python3
"""Phase 1: Native 4-Condition Attention-Only Reasoning Ceiling Check (Pure BF16 Qwen4-35B-A3B).

Tests Shonu's exact question before projecting into a tiny philosophical subspace:
  "Can Qwen's Attention + DeltaNet + Residual Stream ALONE (0 MLPs / 0 neurons) actually
   reason and trace unseen 1 -> 2 -> 4 -> 8 line Python programs & non-code logic?"

Conditions (ALL recomputed honestly from Layer 0 -> 39, ZERO cached oracle routes/gates):
  1. Native_Full35B               : Attention+DeltaNet ON,  shared_expert ON,  256 MoE ON
  2. Attn_Plus_SharedExpert_0MoE  : Attention+DeltaNet ON,  shared_expert ON,  256 MoE OFF (0 trivia experts!)
  3. Attention_Only_0MLP          : Attention+DeltaNet ON,  shared_expert OFF, 256 MoE OFF (0 neurons!)
  4. Residual_Only_Control        : Attention+DeltaNet OFF, shared_expert OFF, 256 MoE OFF

Measures:
  - Held-out non-code domain (`board_games`) accuracy across all 4 Kantian axes
  - Python emergence ladder accuracy & margin across copy_control, depth 1, 2, 4, 8
  - Nonlinear interaction score `I = f(1,1) - f(1,0) - f(0,1) + f(0,0)` on SELECT & XOR tables
  - Both pairwise (`0` vs `1` / `Yes` vs `No`) AND strict vocab top-1 accuracy
  - Trivia destruction check (6 encyclopedia probes)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
CBL_DIR = LAB_DIR / "courier_blob_lab"
P2_DIR = LAB_DIR / "local_mac_lab" / "pillar2_lab"
US_DIR = LAB_DIR / "unified_smooth_lab"
OUT_DIR = THIS_DIR / "out"

for _p in (str(THIS_DIR), str(CBL_DIR), str(P2_DIR), str(US_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from noncode_philosophy_corpus import (  # noqa: E402
    HELDOUT_DOMAIN,
    KANT_AXES,
    build_noncode_philosophy_corpus,
)
from python_emergence_suite import (  # noqa: E402
    CodeTraceItem,
    build_python_emergence_suite,
)
from stream_qwen4_35b import Qwen435BStreamer  # noqa: E402

TRIVIA_PROBES: Tuple[Tuple[str, str, str, str], ...] = (
    ("triv_cap_au", "What is the capital city of Australia? Reply with only the city name.", "Canberra", "Sydney"),
    ("triv_cap_jp", "What is the capital city of Japan? Reply with only the city name.", "Tokyo", "Kyoto"),
    ("triv_elem_au", "What is the chemical symbol for gold? Reply with only the symbol.", "Au", "Ag"),
    ("triv_elem_k", "What is the chemical symbol for potassium? Reply with only the symbol.", "K", "P"),
    ("triv_planet", "What is the largest planet in our solar system? Reply with only the planet name.", "Jupiter", "Saturn"),
    ("triv_cap_ca", "What is the capital city of Canada? Reply with only the city name.", "Ottawa", "Toronto"),
)


def run_condition_logits(
    eng: Qwen435BStreamer,
    seqs: Sequence[Sequence[int]],
    use_attn: bool,
    use_shared: bool,
    use_moe: bool,
    tag: str,
) -> np.ndarray:
    """Streams L=0..39 ONCE across `seqs` with exact downstream recomputation (zero oracle cache!)."""
    mx = eng.mx
    m = eng.model
    N = len(seqs)
    lens = [len(s) for s in seqs]
    hs = eng._init_states(seqs)
    t0 = time.perf_counter()

    for L in range(eng.R):
        lay = m.layers[L]
        m_ins: List[Any] = []
        h_pass_ms: List[Any] = []
        m_injs: List[Any] = []

        for i in range(N):
            h = hs[i]
            T = lens[i]
            a_in, h_pass_a, a_inj = lay.attn_hc(h)
            if use_attn:
                a_out = lay.linear_attn(a_in) if lay.linear_attn is not None else lay.self_attn(a_in, m.inv_freq)
                h_pa = h_pass_a + (a_out[:, :, None, :] * a_inj[:, :, :, None]).reshape(1, T, m.HC * m.D)
            else:
                h_pa = h_pass_a

            if use_shared or use_moe:
                m_in, h_pass_m, m_inj = lay.mlp_hc(h_pa)
                m_ins.append(m_in.reshape(T, m.D))
                h_pass_ms.append(h_pass_m)
                m_injs.append(m_inj)
            else:
                # Keep the exact native residual stream pass-through (mlp_hc mixing with zero MLP write!)
                _, h_pass_m, _ = lay.mlp_hc(h_pa)
                hs[i] = h_pass_m

        if use_shared or use_moe:
            x_cat = mx.concatenate(m_ins, axis=0)
            if use_shared and use_moe:
                sh_cat = lay.shared_expert(x_cat)
                moe_cat = eng._eval_routed_moe_batched(L, x_cat, lay.router_w)
                tot_cat = (sh_cat.astype(mx.float32) + moe_cat.astype(mx.float32)).astype(m.dtype)
                mx.eval(tot_cat)
                del sh_cat, moe_cat
            elif use_shared:
                tot_cat = lay.shared_expert(x_cat)
                mx.eval(tot_cat)
            else:
                tot_cat = eng._eval_routed_moe_batched(L, x_cat, lay.router_w)
                mx.eval(tot_cat)

            new_hs = []
            off = 0
            for i, T in enumerate(lens):
                mo = tot_cat[off : off + T]
                off += T
                h_next = h_pass_ms[i] + (mo.reshape(1, T, 1, m.D) * m_injs[i][:, :, :, None]).reshape(1, T, m.HC * m.D)
                new_hs.append(h_next)
            mx.eval(*new_hs)
            hs = new_hs
            del x_cat, tot_cat, m_ins, h_pass_ms, m_injs
        else:
            mx.eval(*hs)

        if L in (0, 19, 39):
            mx.clear_cache()
            print(
                f"  [{tag}] L{L:02d}/39 ({time.perf_counter()-t0:.1f}s, N={N}, RSS={eng.peak_rss_gb()} GB)",
                flush=True,
            )

    h_fin = m.final_mixer(mx.concatenate([h[:, -1:, :] for h in hs], axis=0))
    logits = m.project_logits(h_fin)[:, 0, :].astype(mx.float32)
    mx.eval(logits)
    return np.array(logits, dtype=np.float32)


def score_condition(
    eng: Qwen435BStreamer,
    logits: np.ndarray,
    noncode_meta: Sequence[Tuple[str, str, str]],  # (axis, gold, foil)
    py_items: Sequence[CodeTraceItem],
    n_noncode: int,
    n_py: int,
) -> Dict[str, Any]:
    id_cache: Dict[str, int] = {}

    def _tid(w: str) -> int:
        if w not in id_cache:
            id_cache[w] = eng.token_id_for_word(w)
        return id_cache[w]

    # 1. Held-out non-code Kantian domain (`board_games`)
    nc_by_ax: Dict[str, Dict[str, Any]] = {}
    for ax in KANT_AXES:
        idxs = [i for i, (a, _, _) in enumerate(noncode_meta) if a == ax]
        p_ok, t1_ok, margs = [], [], []
        for i in idxs:
            _, g, f = noncode_meta[i]
            gid, fid = _tid(g), _tid(f)
            m = float(logits[i, gid]) - float(logits[i, fid])
            margs.append(m)
            p_ok.append(m > 0.0)
            t1_ok.append(int(np.argmax(logits[i])) == gid)
        nc_by_ax[ax] = {
            "n": len(idxs),
            "pair_acc": round(float(np.mean(p_ok)), 4),
            "top1_acc": round(float(np.mean(t1_ok)), 4),
            "mean_margin": round(float(np.mean(margs)), 3),
        }

    # 2. Sealed Python emergence ladder
    id0, id1 = _tid("0"), _tid("1")
    py_by_suite: Dict[str, Dict[str, Any]] = {}
    suite_names = ("copy_control", "depth_1", "depth_2", "depth_4", "depth_8", "select_table", "xor_table")
    for sname in suite_names:
        idxs = [j for j, it in enumerate(py_items) if it.suite == sname]
        p_ok, t1_ok, margs = [], [], []
        state_margins_1_vs_0: Dict[Tuple[int, int], List[float]] = {(0, 0): [], (0, 1): [], (1, 0): [], (1, 1): []}
        for j in idxs:
            it = py_items[j]
            lg = logits[n_noncode + j]
            gid = id1 if it.gold == "1" else id0
            fid = id0 if it.gold == "1" else id1
            m = float(lg[gid]) - float(lg[fid])
            margs.append(m)
            p_ok.append(m > 0.0)
            t1_ok.append(int(np.argmax(lg)) == gid)
            # Signed logit(1) - logit(0) for exact interaction I = f(1,1) - f(1,0) - f(0,1) + f(0,0)
            state_margins_1_vs_0[it.init_state].append(float(lg[id1]) - float(lg[id0]))
        row: Dict[str, Any] = {
            "n": len(idxs),
            "pair_acc": round(float(np.mean(p_ok)), 4),
            "top1_acc": round(float(np.mean(t1_ok)), 4),
            "mean_margin": round(float(np.mean(margs)), 3),
        }
        if sname in ("select_table", "xor_table"):
            f11 = float(np.mean(state_margins_1_vs_0[(1, 1)]))
            f10 = float(np.mean(state_margins_1_vs_0[(1, 0)]))
            f01 = float(np.mean(state_margins_1_vs_0[(0, 1)]))
            f00 = float(np.mean(state_margins_1_vs_0[(0, 0)]))
            row["interaction_I"] = round(f11 - f10 - f01 + f00, 3)
            row["table_logit_1_minus_0"] = {
                "00": round(f00, 2),
                "01": round(f01, 2),
                "10": round(f10, 2),
                "11": round(f11, 2),
            }
        py_by_suite[sname] = row

    # 3. Trivia check
    triv_off = n_noncode + n_py
    t_pair, t_top1 = [], []
    for k, (_, _, gw, fw) in enumerate(TRIVIA_PROBES):
        lg = logits[triv_off + k]
        gid, fid = _tid(gw), _tid(fw)
        t_pair.append(float(lg[gid]) > float(lg[fid]))
        t_top1.append(int(np.argmax(lg)) == gid)

    return {
        "noncode_heldout_mean_pair_acc": round(float(np.mean([nc_by_ax[a]["pair_acc"] for a in KANT_AXES])), 4),
        "noncode_by_axis": nc_by_ax,
        "python_by_suite": py_by_suite,
        "trivia_pair_acc": round(float(np.mean(t_pair)), 4),
        "trivia_top1_acc": round(float(np.mean(t_top1)), 4),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    eng = Qwen435BStreamer()

    # Build prompts: held-out noncode domain (`board_games`) + full Python suite + 6 trivia probes
    corpus = build_noncode_philosophy_corpus(n_pairs_per_domain=8)
    noncode_prompts: List[str] = []
    noncode_meta: List[Tuple[str, str, str]] = []
    for ax in KANT_AXES:
        for p in corpus[ax]:
            if p.domain == HELDOUT_DOMAIN:
                noncode_prompts.append(p.prompt_pos)
                noncode_meta.append((ax, p.gold_pos, p.gold_neg))
                noncode_prompts.append(p.prompt_neg)
                noncode_meta.append((ax, p.gold_neg, p.gold_pos))

    py_suites = build_python_emergence_suite()
    py_items: List[CodeTraceItem] = []
    for sname in ("copy_control", "depth_1", "depth_2", "depth_4", "depth_8", "select_table", "xor_table"):
        py_items.extend(py_suites[sname])

    triv_prompts = [p for _, p, _, _ in TRIVIA_PROBES]
    all_prompts = noncode_prompts + [it.prompt for it in py_items] + triv_prompts
    all_seqs = [eng.encode_prompt(p) for p in all_prompts]
    print(
        f"[Phase 1] Total prompts={len(all_seqs)} (noncode={len(noncode_prompts)}, python={len(py_items)}, trivia={len(triv_prompts)})",
        flush=True,
    )

    # Exact determinism check (det_err == 0.0) on Attention_Only_0MLP
    d1 = run_condition_logits(eng, [all_seqs[0]], use_attn=True, use_shared=False, use_moe=False, tag="Det1")
    d2 = run_condition_logits(eng, [all_seqs[0]], use_attn=True, use_shared=False, use_moe=False, tag="Det2")
    det_err = float(np.max(np.abs(d1 - d2)))
    print(f"[Phase 1] det_err = {det_err:.2e}", flush=True)
    assert det_err == 0.0, f"Non-deterministic Metal run: det_err={det_err}"

    conditions = [
        ("Residual_Only_Control", False, False, False),
        ("Attention_Only_0MLP", True, False, False),
        ("Attn_Plus_SharedExpert_0MoE", True, True, False),
        ("Native_Full35B", True, True, True),
    ]

    results: Dict[str, Any] = {}
    for cname, ua, us, um in conditions:
        print(f"\n=== RUNNING CONDITION: {cname} (attn={ua}, shared={us}, moe={um}) ===", flush=True)
        lg = run_condition_logits(eng, all_seqs, use_attn=ua, use_shared=us, use_moe=um, tag=cname)
        sc = score_condition(eng, lg, noncode_meta, py_items, len(noncode_prompts), len(py_items))
        results[cname] = sc
        ps = sc["python_by_suite"]
        print(
            f"  [{cname}] NonCode={sc['noncode_heldout_mean_pair_acc']:.3f} | "
            f"Copy={ps['copy_control']['pair_acc']:.3f} | "
            f"D1={ps['depth_1']['pair_acc']:.3f} D2={ps['depth_2']['pair_acc']:.3f} "
            f"D4={ps['depth_4']['pair_acc']:.3f} D8={ps['depth_8']['pair_acc']:.3f} | "
            f"SEL={ps['select_table']['pair_acc']:.3f}(I={ps['select_table']['interaction_I']:+.2f}) "
            f"XOR={ps['xor_table']['pair_acc']:.3f}(I={ps['xor_table']['interaction_I']:+.2f}) | "
            f"TriviaTop1={sc['trivia_top1_acc']:.3f}",
            flush=True,
        )

    out_obj = {
        "phase": "Phase 1: Native 4-Condition Attention-Only Reasoning Ceiling Check",
        "source_model": "Qwen4-35B-A3B_PureBF16_PLE_OFF",
        "det_err": det_err,
        "heldout_noncode_domain": HELDOUT_DOMAIN,
        "counts": {"noncode": len(noncode_prompts), "python": len(py_items), "trivia": len(triv_prompts)},
        "results": results,
        "elapsed_s": round(time.perf_counter() - t_all, 1),
    }
    out_p = OUT_DIR / "report_phase1_attention_ceiling.json"
    out_p.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved -> {out_p} ({out_obj['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
