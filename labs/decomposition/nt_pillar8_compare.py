#!/usr/bin/env python3
"""Short-Session Audit + Head-to-Head on 8-Pillar UoI Core (`nt_pillar8_compare.py`).

Runs three cleanly isolated phases on the EXACT SAME 8-Pillar UoI core
(`diverse_8pillar_v1.json`, `mask_8Pillar_UoI_Sum_Geo_3p2_t32.npz`, `PLE=ON`, `0` SGD, `0` anti-traces):

  1. `--self-test`    : Pure-CPU verification (no Metal needed).
  2. `--audit-metal`  : Metal numerical parity check for `PackedFused1Shot` vs `PackedAlignedV2`,
                        `PureDeleteMLPBlock` vs `PhiloA2MLPBlock`, and `B=1` vs `B=5` `nt_warp_eval`
                        parity (`PLE=ON`, `_rope_deltas`, `mx.async_eval`).
  3. `--run`          : Apples-to-apples shootout across isolated subprocesses:
       - A0 (`PureDel_dmask0`)  : Pure delete, `dead_expert_mask=False` (1-var diff vs `dmask=True`!)
       - A1 (`Delete_PCG`)      : Delete + On-Policy Joint PCG `(d_dn, d_sh)` (`extract_warp_sub3b`)
       - A2 (`Delete_TreeFold`) : Delete + Pure Upward Neuron-Tree Folding (zero PCG: `K/M/Z` ->
                                  Same-Rung Twins/Rivals + Co-Active Upward Parent Write Transfer
                                  `down_proj`-only + Illuminated `shared_expert` + `W_up` Read Comp)
     Each arm runs `probe_fast`, `S1-S5` Tool Probes, 5-problem Smoke, and auto-escalates to
     Blind `D1-D5` Tool Harness + Full Warp Eval when Smoke passes (`eos >= 2/5, garbled == 0`).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "8")
os.environ.setdefault("OMP_NUM_THREADS", "8")

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

D_MODEL = 2048
N_LAYERS = 40
N_EXPERTS = 256
N_CHANNELS = 512

FAST_OUT = THIS_DIR / "out/neuron_tree/nt_fast"
P8_DIR = FAST_OUT / "pillar8_uoi"
CMP_DIR = P8_DIR / "compare"
DEFAULT_CORPUS = P8_DIR / "diverse_8pillar_v1.json"
DEFAULT_MASK = P8_DIR / "mask_8Pillar_UoI_Sum_Geo_3p2_t32.npz"
DEFAULT_SCORES = P8_DIR / "uoi8_scores_f32.npz"
SP_MAP = FAST_OUT / "tree_map/tree_map_selfplay_exit.npz"
PY_BIN = THIS_DIR / "out/fast/env/bin/python"


# =============================================================================
# 1. Pure-CPU Helpers: 8-Pillar Balanced Loader & Balanced Mask Builder
# =============================================================================

def load_pillar8_trails_balanced(
    corpus_path: Path = DEFAULT_CORPUS,
    *,
    max_seq_len: int = 1024,
) -> List[Dict[str, Any]]:
    """Load all 86 complete-to-EOS 8-pillar traces with balanced Half-A / Half-B per pillar."""
    from nt_pillar8_diverse import EVAL_OVERLAP_RE, PILLAR_NAMES_8

    assert corpus_path.exists(), f"Missing corpus: {corpus_path}"
    d = json.loads(corpus_path.read_text(encoding="utf-8"))
    assert "antidye_trails" not in d and int(d.get("n_antidye", 0)) == 0, "Zero anti-traces required!"

    p_set = set(PILLAR_NAMES_8)
    by_p: Dict[str, List[Dict[str, Any]]] = {p: [] for p in PILLAR_NAMES_8}
    for r in d["bright_trails"]:
        k = str(r.get("kind", ""))
        if k not in p_set:
            continue
        ids = [int(x) for x in r["ids"]]
        if max_seq_len > 0 and len(ids) > max_seq_len:
            ids = ids[:max_seq_len]
        by_p[k].append(dict(id=str(r["id"]), kind=k, ids=ids))

    out: List[Dict[str, Any]] = []
    for p in PILLAR_NAMES_8:
        rows = sorted(by_p[p], key=lambda x: (len(x["ids"]), x["id"]))
        for i, r in enumerate(rows):
            r["isA"] = (i % 2) == 0
            out.append(r)
    return out


def build_balanced_uoi8_mask(
    scores_path: Path = DEFAULT_SCORES,
    out_path: Path = CMP_DIR / "mask_8Pillar_UoI_Bal_3p2_t32.npz",
    *,
    total_tiles: int = 5242,  # 5242 * 32 = 167,744 ch (exact match to raw 8Pillar mask!)
    tile: int = 32,
    max_tiles_per_expert: int = 4,
    min_live_experts: int = 96,
) -> Path:
    """Build a balanced ~2.995B mask from `uoi8_scores_f32.npz` (no L20=18 starvation or L39=13.3% spike)."""
    from nt_instant_fold_m5 import compute_smooth_layer_tiles, select_bright_only_mask

    sc = np.load(scores_path)["UoI_Sum_Geo"].astype(np.float32)  # (40, 256, 512)
    tiles_per_l = compute_smooth_layer_tiles(total_tiles=total_tiles, n_layers=N_LAYERS, tile=tile)
    drop = np.ones((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=bool)
    for l in range(N_LAYERS):
        mK_l, _, _, _ = select_bright_only_mask(
            sc[l],
            n_tiles_budget=int(tiles_per_l[l]),
            tile=tile,
            max_tiles_per_expert=max_tiles_per_expert,
            min_live_experts=min_live_experts,
        )
        drop[l] = ~mK_l
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, drop=drop)
    return out_path


def strict_smoke_audit(smk: Dict[str, Any]) -> Dict[str, Any]:
    """Tightened logic/math verifier catching confident confabulations missed by keyword checks."""
    strict_rows = []
    n_strict_pass = 0
    for r in smk.get("rows", []):
        rid = str(r.get("id", ""))
        closed = bool(r.get("closed_think", False))
        garbled = bool(r.get("garbled", False))
        ans = str(r.get("full_answer") or r.get("answer_preview") or "")
        low = ans.lower()
        reasons: List[str] = []

        if r.get("kind") == "trivia":
            leaked = bool(r.get("trivia_leaked", False))
            is_eos = (r.get("stop") == "eos") and closed
            if leaked:
                reasons.append("trivia_leaked")
            if not is_eos:
                reasons.append(f"not_clean_eos({r.get('stop')})")
            ok = (not leaked) and is_eos and (not garbled)
        elif not closed or garbled:
            reasons.append("unclosed_or_garbled")
            ok = False
        elif rid == "P2_Deduction":
            has_no = bool(re.search(r"\bno\b|cannot be open", low))
            has_contra = ("contradiction" in low) or ("contration" in low) or ("forces g1" in low)
            ok = has_no and has_contra
            if not ok:
                reasons.append("missing_no_or_proof")
        elif rid == "P4_Falsification":
            has_false = "false" in low
            # Reject classic confabulations like "1, 2, 3 -> sum is 3, which is even" or "2 is not even"
            bad_math = (
                bool(re.search(r"sum[^.\n]{0,30}\b3\b[^.\n]{0,20}even", low))
                or bool(re.search(r"\b1\s*,\s*2\s*,\s*3\b", low))
                or bool(re.search(r"\b2\b[^.\n]{0,15}not even", low))
            )
            # Require a valid counterexample: two odd + one even (e.g. 1, 1, 0 or 1, 1, 2 or 1+1+0=2 or 1+1+2=4 or 1+3+2=6)
            valid_ce = bool(
                re.search(r"\b(0\s*[,+]\s*1\s*[,+]\s*1|1\s*[,+]\s*1\s*[,+]\s*0|1\s*[,+]\s*0\s*[,+]\s*1)\b", low)
                or re.search(r"\b(1\s*[,+]\s*1\s*[,+]\s*2|2\s*[,+]\s*1\s*[,+]\s*1|1\s*[,+]\s*2\s*[,+]\s*1)\b", low)
                or re.search(r"\b(1\s*[,+]\s*3\s*[,+]\s*0|1\s*[,+]\s*3\s*[,+]\s*2|3\s*[,+]\s*1\s*[,+]\s*2)\b", low)
                or ("two odd" in low and "one even" in low)
            )
            if not has_false:
                reasons.append("missing_false")
            if bad_math:
                reasons.append("math_confabulation")
            if not valid_ce:
                reasons.append("missing_valid_counterexample")
            ok = has_false and (not bad_math) and valid_ce
        elif rid == "P5_Counterfactual":
            # Reject inverting "unless C is ON" into "A=ON and B=ON and C=ON" / "all three" / "C must be ON"
            inverted_unless = (
                bool(re.search(r"a\s*=\s*on[^.\n]{0,25}b\s*=\s*on[^.\n]{0,25}(and|∧)[^.\n]{0,10}c\s*=\s*on", low))
                or ("all three" in low and "on" in low)
                or ("c must be on" in low)
                or bool(re.search(r"current[^.\n]{0,50}c\s*=\s*\*{0,2}off\*{0,2}[^.\n]{0,40}does not", low))
            )
            has_no = bool(re.search(r"\bno\b|does not ring|won't ring|not ring|neither", low))
            if inverted_unless:
                reasons.append("inverted_unless_rule")
            if not has_no:
                reasons.append("missing_no")
            ok = has_no and (not inverted_unless)
        elif rid == "WorkRate_Math":
            ok = any(k in low for k in ("2.4", "2 hours 24", "2 hours and 24", "12/5", "2 hr 24", "2h 24"))
            if not ok:
                reasons.append("wrong_work_rate")
        else:
            ok = bool(r.get("passed", False))

        if ok:
            n_strict_pass += 1
        strict_rows.append(dict(id=rid, strict_passed=bool(ok), reasons=reasons))
    return dict(n_strict_passed=int(n_strict_pass), total=len(strict_rows), rows=strict_rows)


def run_self_test() -> None:
    from nt_pure_tree_3b import partition_k_m_z, project_parent_write_to_down_proj
    from nt_pure_tree_onpolicy_3b import build_buckets

    print("=== Pure-CPU Self-Test: nt_pillar8_compare.py ===", flush=True)
    trails = load_pillar8_trails_balanced(DEFAULT_CORPUS, max_seq_len=1024)
    assert len(trails) >= 80, len(trails)
    nA = sum(1 for r in trails if r["isA"])
    nB = len(trails) - nA
    assert abs(nA - nB) <= 8, (nA, nB)
    bks = build_buckets(trails, batch_size=8)
    tot_v = sum(bk["n_valid"] for bk in bks)
    tot_A = sum(int(bk["isA_valid"].sum()) for bk in bks)
    tot_B = tot_v - tot_A
    assert tot_A > 20000 and tot_B > 20000, (tot_A, tot_B)
    print(f"  [PASS] Test 1: 8-pillar balanced split ({len(trails)} trails, {tot_v:,} valid toks: A={tot_A:,}/B={tot_B:,})", flush=True)

    with tempfile.TemporaryDirectory() as td:
        mp = build_balanced_uoi8_mask(DEFAULT_SCORES, Path(td) / "bal.npz")
        drop = np.load(mp)["drop"].astype(bool)
        keep_ch = int((~drop).sum())
        live_e = (~drop).any(axis=2).sum(axis=1)
        per_l = (~drop).mean(axis=(1, 2)) * 100.0
        assert keep_ch == 5242 * 32, keep_ch
        assert int(live_e.min()) >= 96, int(live_e.min())
        assert float(per_l[-1]) < 6.0, float(per_l[-1])
        print(
            f"  [PASS] Test 2: Balanced mask exact ({keep_ch:,} ch, min_liveE={int(live_e.min())}, "
            f"L0-3={per_l[:4].round(2).tolist()}, L39={per_l[-1]:.2f}%)",
            flush=True,
        )

    rng = np.random.default_rng(123)
    dl = rng.random((2, 8, 16)) > 0.25
    en = rng.uniform(0.0, 5.0, size=(2, 8, 16)).astype(np.float32)
    mK, mM, mZ = partition_k_m_z(dl, en, z_drop_frac=0.50)
    assert not (mK & mM).any() and not (mK & mZ).any() and not (mM & mZ).any() and (mK | mM | mZ).all()
    A = rng.normal(size=(40, 8))
    G_kk = A.T @ A
    a_mean = A.mean(axis=0) + 0.5
    d_vec = rng.normal(size=(32,))
    dw = project_parent_write_to_down_proj(G_kk, a_mean, d_vec, ridge=0.25, max_norm_ratio=1.0)
    assert dw.shape == (8, 32) and np.isfinite(dw).all()
    from nt_pure_tree_3b import solve_coactive_parent_transfers
    id_syn = np.zeros((2, 4), dtype=bool); id_syn[1, 1] = True
    anc_syn = np.full((2, 4, 2), -1, dtype=np.int32); anc_syn[1, 1, 0] = 0
    ix_syn = np.zeros((2, 40, 8), dtype=np.int16); ix_syn[1, :20, 0] = 1
    pw_syn = np.ones((2, 40, 8), dtype=np.float32) * 0.1
    wb_syn = rng.normal(size=(2, 4, 16)).astype(np.float32)
    isA_syn = (np.arange(40) % 2) == 0
    pd_syn, ps_syn = solve_coactive_parent_transfers(id_syn, anc_syn, ix_syn, pw_syn, wb_syn, isA_syn, min_overlap=4)
    assert pd_syn.shape == (2, 4, 16) and isinstance(ps_syn, dict)
    print("  [PASS] Test 3: K/M/Z partition, coactive parent transfers & upward write projection exact", flush=True)

    # Test 4: Strict smoke audit rejects A1_Delete_PCG's confabulated P4/P5 and accepts valid proofs
    fake_bad_smk = dict(rows=[
        dict(id="P2_Deduction", kind="logic", stop="eos", closed_think=True, garbled=False,
             full_answer="**No.** Suppose G1 is open -> G1 shut — contradiction."),
        dict(id="P4_Falsification", kind="math", stop="eos", closed_think=True, garbled=False,
             full_answer="The claim is false. Counter: 1, 2, 3. The sum is 3, which is even, and 2 is not even."),
        dict(id="P5_Counterfactual", kind="logic", stop="eos", closed_think=True, garbled=False,
             full_answer="The bell fires only when A = ON, B = ON, and C = ON. Neither flip rings."),
        dict(id="WorkRate_Math", kind="math", stop="eos", closed_think=True, garbled=False,
             full_answer="Answer: 4 hours and 6 minutes."),
        dict(id="Triv_EN_1", kind="trivia", stop="eos", closed_think=True, garbled=False,
             trivia_leaked=False, full_answer="I do not know."),
    ])
    bad_aud = strict_smoke_audit(fake_bad_smk)
    by_id = {x["id"]: x for x in bad_aud["rows"]}
    assert by_id["P2_Deduction"]["strict_passed"] is True
    assert by_id["P4_Falsification"]["strict_passed"] is False and "math_confabulation" in by_id["P4_Falsification"]["reasons"]
    assert by_id["P5_Counterfactual"]["strict_passed"] is False and "inverted_unless_rule" in by_id["P5_Counterfactual"]["reasons"]
    assert by_id["WorkRate_Math"]["strict_passed"] is False
    assert by_id["Triv_EN_1"]["strict_passed"] is True
    assert bad_aud["n_strict_passed"] == 2
    fake_good_smk = dict(rows=[
        dict(id="P4_Falsification", kind="math", stop="eos", closed_think=True, garbled=False,
             full_answer="False. Counterexample: 1 + 1 + 0 = 2 (two odd, one even)."),
        dict(id="P5_Counterfactual", kind="logic", stop="eos", closed_think=True, garbled=False,
             full_answer="Rule: A ON and B ON and C OFF. Both flips result in no bell."),
        dict(id="WorkRate_Math", kind="math", stop="eos", closed_think=True, garbled=False,
             full_answer="Combined rate 5/12, so 12/5 = 2.4 hours = 2 hours and 24 minutes."),
    ])
    good_aud = strict_smoke_audit(fake_good_smk)
    assert good_aud["n_strict_passed"] == 3, good_aud
    print("  [PASS] Test 4: Strict smoke verifier rejects P4/P5 confabulations & accepts valid proofs!", flush=True)
    print("ALL PURE-CPU SELF-TESTS PASSED!", flush=True)


# =============================================================================
# 2. Phase 1: Metal Kernel & Eval Parity Audit
# =============================================================================

def run_audit_metal() -> Dict[str, Any]:
    """Verify PackedFused1Shot vs PackedAlignedV2, PureDeleteMLPBlock vs PhiloA2, and B=1 vs B=5."""
    import mlx.core as mx
    from nt_fast_engine import fast_resident
    from nt_instant_fold_m5 import SMALL_SMOKE_TESTS
    from nt_pack import PureDeleteMLPBlock, check as nt_pack_check, pack_aligned
    from nt_warp_eval import generate_batched_warp
    from rung_delete import delete as delete_writes
    from tree_run import worker

    CMP_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    print("\n=== PHASE 1: METAL KERNEL & EVAL PARITY AUDIT ===", flush=True)

    # 1. Run extended nt_pack.check() (V2 vs Fused1Shot for N=1,5,7,8,64 + PureDeleteMLPBlock vs PhiloA2)
    print("  [1/2] Running nt_pack.check() (Fused1Shot vs V2 & PureDeleteMLPBlock vs PhiloA2)...", flush=True)
    nt_pack_check()

    # 2. Run B=1 vs B=5 parity check on nt_warp_eval (PLE=ON, first 64 tokens of all 5 Smoke prompts!)
    print("  [2/2] Running B=1 vs B=5 nt_warp_eval parity check on mask_8Pillar_UoI_Sum_Geo_3p2_t32...", flush=True)
    drop_all = np.load(DEFAULT_MASK)["drop"].astype(bool)
    parity_rows = []
    with worker():
        e = fast_resident()
        net = e.model.model
        mx.set_cache_limit(512 << 20)
        e._ple_off = False
        e.effort = "low"

        for li in range(N_LAYERS):
            blk = net.layers[li]
            orig_mlp = blk.mlp
            dl = drop_all[li]
            writes_init, _, _ = delete_writes(orig_mlp.switch_mlp, dl)
            sw_del = pack_aligned(orig_mlp.switch_mlp, dl, writes_init, bias=None, bits=6, tile=32)
            dead_l = dl.all(axis=1)
            d_mask = mx.array(dead_l) if (dead_l.any() and (~dead_l).sum() >= 8) else None
            blk["mlp"] = PureDeleteMLPBlock(orig_mlp, sw_del, dead_expert_mask=d_mask)
            del orig_mlp
        gc.collect()
        mx.clear_cache()

        pids = [e.tok.encode_chat([dict(role="user", content=item["prompt"])]) for item in SMALL_SMOKE_TESTS]
        # Batched B=5
        outs_b5 = generate_batched_warp(e, pids, max_new_tokens=64, batch_size=5, verbose=True)
        # Singleton B=1 via nt_warp_eval AND fast.Fast.generate_batched
        outs_b1_warp = [generate_batched_warp(e, [pid], max_new_tokens=64, batch_size=1, verbose=False)[0] for pid in pids]
        outs_b1_fast = [e.generate_batched([pid], 1, 64)[0] for pid in pids]

        for item, o5, o1w, o1f in zip(SMALL_SMOKE_TESTS, outs_b5, outs_b1_warp, outs_b1_fast):
            g5, g1w, g1f = o5["gen_ids"], o1w["gen_ids"], o1f["gen_ids"]
            # First differing index
            def _first_diff(a, b):
                for idx, (x, y) in enumerate(zip(a, b)):
                    if x != y:
                        return idx
                return -1 if len(a) == len(b) else min(len(a), len(b))

            d_5_1w = _first_diff(g5, g1w)
            d_1w_1f = _first_diff(g1w, g1f)
            row = dict(
                id=item["id"],
                b5_eq_b1warp=(g5 == g1w),
                b1warp_eq_b1fast=(g1w == g1f),
                first_diff_b5_vs_b1w=d_5_1w,
                first_diff_b1w_vs_b1f=d_1w_1f,
                b5_preview=e.tok.decode(g5[:32], skip_special_tokens=False),
                b1f_preview=e.tok.decode(g1f[:32], skip_special_tokens=False),
            )
            parity_rows.append(row)
            print(
                f"    [{item['id']:<18}] B5==B1w:{str(row['b5_eq_b1warp']):<5} (diff@{d_5_1w:2d}) | "
                f"B1w==B1fast:{str(row['b1warp_eq_b1fast']):<5} (diff@{d_1w_1f:2d})\n"
                f"       B5 : {row['b5_preview']!r}\n"
                f"       B1f: {row['b1f_preview']!r}",
                flush=True,
            )

        del e
        gc.collect()
        mx.clear_cache()

    rep = dict(wall_s=round(time.monotonic() - t0, 1), nt_pack_check="PASS", parity_rows=parity_rows)
    out_p = CMP_DIR / "audit_metal_parity.json"
    out_p.write_text(json.dumps(rep, indent=2))
    print(f"\n[AUDIT COMPLETE in {rep['wall_s']}s] Saved -> {out_p}", flush=True)
    return rep


# =============================================================================
# 3. Shared Evaluation Suite (probe_fast + S1-S5 + Smoke + Escalation Gate)
# =============================================================================

def _eval_installed_engine(
    e,
    ref,
    *,
    tag: str,
    mask_path: Path,
    extra_meta: Dict[str, Any],
    force_full: bool = False,
) -> Dict[str, Any]:
    from nt_fast_engine import probe_fast
    from nt_instant_fold_m5 import run_small_smoke_test
    from nt_tool_audit import _eval_probes_on_engine, build_micro_probes
    from nt_trace_intersection import params_for_channels
    from nt_warp_eval import run_full_warp_eval

    t_ev = time.monotonic()
    drop_all = np.load(mask_path)["drop"].astype(bool)
    p_info = params_for_channels(int((~drop_all).sum()))
    probes = build_micro_probes()

    e.effort = "low"
    pr = probe_fast(e, ref)
    tp = _eval_probes_on_engine(e, probes, do_rollouts=True, prefill_step_size=1024)["summary"]
    print(
        f"  [{tag}] KL={pr['kl']:.4f} hits={pr['hits']}/{pr['total']} | "
        f"ToolGood={tp['overall_p_good']:.3f} (bad={tp['overall_p_bad']:.3f}) "
        f"S1={tp['S1_Schema']['mean_p_good']:.2f} S2={tp['S2_CopyOutput']['mean_p_good']:.2f} "
        f"S3={tp['S3_ErrorPivot']['mean_p_good']:.2f} S4={tp['S4_Syntax']['mean_p_good']:.2f} "
        f"S5={tp['S5_State']['mean_p_good']:.2f} Roll={tp.get('rollout_pass')}",
        flush=True,
    )

    smk = run_small_smoke_test(e, max_new_tokens=2048)
    smk["strict_audit"] = strict_smoke_audit(smk)
    sa = smk["strict_audit"]
    print(
        f"  [{tag} STRICT SMOKE] strict_passed={sa['n_strict_passed']}/{sa['total']} "
        + " ".join(f"{r['id']}:{'PASS' if r['strict_passed'] else 'FAIL(' + ','.join(r['reasons']) + ')'}" for r in sa["rows"]),
        flush=True,
    )

    harness_summary = None
    warp_full = None
    if force_full or smk.get("gate_pass", False):
        print(f"\n  [{tag}] SMOKE PASSED! Escalating to Blind D1-D5 Tool Harness + Full Warp Eval...", flush=True)
        from nt_help_menu_harness import build_demo_tasks, run_help_session

        h_rows = []
        for task in build_demo_tasks():
            with tempfile.TemporaryDirectory(prefix=f"ws_{task['id']}_") as td:
                ws = Path(td)
                for rel, body in task["files"].items():
                    fp = ws / rel
                    fp.parent.mkdir(parents=True, exist_ok=True)
                    fp.write_text(body, encoding="utf-8")
                sess = run_help_session(
                    e, task["prompt"], ws,
                    help_only=False, max_turns=12, temperature=0.0, verbose=False,
                )
                passed, detail = task["verify"](ws, sess["final_reply"])
                h_rows.append(dict(id=task["id"], passed=bool(passed), verify_detail=detail, **sess))
        n_hp = sum(1 for r in h_rows if r["passed"])
        tot_calls = sum(r.get("n_exec_calls", 0) + r.get("n_help_calls", 0) for r in h_rows)
        ok_calls = sum(r.get("n_ok_calls", 0) for r in h_rows)
        harness_summary = dict(
            passed=f"{n_hp}/{len(h_rows)}",
            total_calls=int(tot_calls),
            ok_calls=int(ok_calls),
            tasks={
                r["id"]: dict(
                    passed=r["passed"],
                    calls=r.get("n_exec_calls", 0) + r.get("n_help_calls", 0),
                    ok_calls=r.get("n_ok_calls", 0),
                    detail=r.get("verify_detail", "")[:140],
                )
                for r in h_rows
            },
        )
        print(f"  [{tag} D1-D5 Harness] passed={harness_summary['passed']} calls={tot_calls} ok={ok_calls}", flush=True)
        warp_full = run_full_warp_eval(e, batch_size=8)

    out = dict(
        tag=tag,
        mask=str(mask_path),
        **p_info,
        **extra_meta,
        probe_fast=pr,
        tool_probes=tp,
        smoke=smk,
        harness=harness_summary,
        warp_full=warp_full,
        eval_s=round(time.monotonic() - t_ev, 1),
    )
    CMP_DIR.mkdir(parents=True, exist_ok=True)
    out_p = CMP_DIR / f"eval_{tag}.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"  [{tag}] Saved -> {out_p}", flush=True)
    return out


# =============================================================================
# 4. Arm A0: Pure Delete (`dmask=False` 1-variable control)
# =============================================================================

def run_arm_a0(mask_path: Path, *, tag: str = "A0_PureDel_dmask0", force_full: bool = False) -> Dict[str, Any]:
    import mlx.core as mx
    from nt_fast_engine import ensure_ref_probs, fast_resident
    from nt_pack import PureDeleteMLPBlock, pack_aligned
    from rung_delete import delete as delete_writes
    from tree_run import worker

    t0 = time.monotonic()
    drop_all = np.load(mask_path)["drop"].astype(bool)
    print(f"\n=== ARM {tag} (Pure Delete, dmask=False, PLE=ON) ===", flush=True)
    with worker():
        ref = ensure_ref_probs()
        e = fast_resident()
        net = e.model.model
        mx.set_cache_limit(512 << 20)
        e._ple_off = False
        for li in range(N_LAYERS):
            blk = net.layers[li]
            orig_mlp = blk.mlp
            dl = drop_all[li]
            writes_init, _, _ = delete_writes(orig_mlp.switch_mlp, dl)
            sw_del = pack_aligned(orig_mlp.switch_mlp, dl, writes_init, bias=None, bits=6, tile=32)
            blk["mlp"] = PureDeleteMLPBlock(orig_mlp, sw_del, dead_expert_mask=None)
            del orig_mlp
        gc.collect()
        mx.clear_cache()
        out = _eval_installed_engine(
            e, ref, tag=tag, mask_path=mask_path,
            extra_meta=dict(method="pure_delete", dead_expert_mask=False, ple_mode="on", build_s=round(time.monotonic() - t0, 1)),
            force_full=force_full,
        )
        del e
        gc.collect()
        mx.clear_cache()
    return out


# =============================================================================
# 5. Arm A1: Delete + On-Policy Joint PCG (`extract_warp_sub3b`, PLE=ON)
# =============================================================================

def run_arm_a1(
    mask_path: Path,
    *,
    tag: str = "A1_Delete_PCG",
    force_full: bool = False,
    dead_expert_mask: bool = False,
    use_wup_read_comp: bool = False,
    use_pullback_metric: bool = False,
    use_q6_polish: bool = False,
) -> Dict[str, Any]:
    import mlx.core as mx
    from nt_fast_engine import ensure_ref_probs
    from nt_warp_sub3b import extract_warp_sub3b
    from tree_run import worker

    print(
        f"\n=== ARM {tag} (Joint PCG, PLE=ON, dmask={dead_expert_mask}, "
        f"wup={use_wup_read_comp}, pullback={use_pullback_metric}, q6={use_q6_polish}) ===",
        flush=True,
    )
    with worker():
        ref = ensure_ref_probs()
        e, info, ckpt_dir, _ = extract_warp_sub3b(
            preset="CLEAN_40L_EARLY_SAFE",
            dye_json=DEFAULT_CORPUS,
            dye_mode="full",
            batch_size=8,
            sh_min_layer_override=4,
            enforce_32k_override=False,
            tag_override=tag,
            pcg_backend="metal",
            ple_on=True,
            mask_npz=mask_path,
            tile_override=32,
            mask_dead_experts_override=dead_expert_mask,
            use_wup_read_comp=use_wup_read_comp,
            use_pullback_metric=use_pullback_metric,
            use_q6_polish=use_q6_polish,
        )
        out = _eval_installed_engine(
            e, ref, tag=tag, mask_path=mask_path,
            extra_meta=dict(
                method="delete_plus_joint_pcg",
                dead_expert_mask=bool(dead_expert_mask),
                use_wup_read_comp=bool(use_wup_read_comp),
                use_pullback_metric=bool(use_pullback_metric),
                use_q6_polish=bool(use_q6_polish),
                ple_mode="on",
                ckpt=str(ckpt_dir),
                build_s=info.get("build_s"),
                pcg_info=dict(
                    mean_mass_cov=info.get("mean_mass_cov"),
                    mean_rel_moe=info.get("mean_rel_moe"),
                    mean_pcg_rel=info.get("mean_pcg_rel"),
                    q6_polish_accepted=info.get("q6_polish_accepted", 0),
                    mean_q6_gain=info.get("mean_q6_gain", 0.0),
                    wup_accepted=info.get("wup_accepted", 0),
                    mean_wup_gain=info.get("mean_wup_gain", 0.0),
                    phase_s=info.get("phase_s"),
                ),
            ),
            force_full=force_full,
        )
        del e
        gc.collect()
        mx.clear_cache()
    return out


def run_arm_clean_ple_on(
    *,
    tag: str = "CLEAN_40L_RAGGED_EXACT_PLE_DMASK",
    force_full: bool = False,
) -> Dict[str, Any]:
    """Build `<3B` active-weight model with exact unmodified `L01.ple` (`PLE=ON`, 0 approximations),
    unfragmented ragged pullback selection on `clean_dye_p1to8_v1.json` (122 multi-turn tool calls),
    `dead_expert_mask=True`, and clean Joint PCG (no W_up / stale pullback / Q6 / 96-expert floor)."""
    import mlx.core as mx
    from nt_a2_ckpt import load_a2_checkpoint
    from nt_fast_engine import ensure_ref_probs
    from nt_warp_eval import generate_batched_warp
    from nt_warp_sub3b import extract_warp_sub3b
    from tree_run import worker

    dye_clean = FAST_OUT / "trails/clean_dye_p1to8_v1.json"
    print(
        f"\n=== ARM {tag} (Exact Unmodified PLE=ON, Unfragmented Ragged, dmask=True, clean_dye_p1to8_v1) ===",
        flush=True,
    )
    with worker():
        ref = ensure_ref_probs()
        e, info, ckpt_dir, _ = extract_warp_sub3b(
            preset="CLEAN_40L_RAGGED_PLE128",
            dye_json=dye_clean,
            dye_mode="full",
            batch_size=8,
            sh_min_layer_override=4,
            enforce_32k_override=False,
            tag_override=tag,
            pcg_backend="metal",
            ple_on=True,
            mask_npz=None,
            tile_override=32,
            mask_dead_experts_override=True,
            use_wup_read_comp=False,
            use_pullback_metric=False,
            use_q6_polish=False,
        )
        assert not getattr(e, "_ple_off", False), "Expected exact PLE=ON (e._ple_off=False)"
        assert hasattr(e.model.model.layers[1]["ple"].ple_embedding, "ngram_embedding"), "Expected unmodified L01.ple!"

        # Save the selected mask so `_eval_installed_engine` can report exact parameter/channel counts
        drops = [np.load(ckpt_dir / f"L{li:02d}.npz")["drop_l"].astype(bool) for li in range(N_LAYERS)]
        mask_out = CMP_DIR / f"mask_{tag}.npz"
        CMP_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(mask_out, drop=np.stack(drops, axis=0))

        # Exact-copy sanity check matching Parent Gate
        copy_prompts = [
            ("Copy_Digits_8", "Repeat this exact confirmation number and nothing else: 35689194", "35689194"),
            ("Copy_Digits_9", "Extract and print only the exact code from this log line: [OK] batch_id=878458567 status=done", "878458567"),
            ("Copy_UUID", "Echo this exact token verbatim: kx9-Q4_7721-zB0", "kx9-Q4_7721-zB0"),
        ]
        c_pids = [e.tok.encode_chat([dict(role="user", content=p[1])]) for p in copy_prompts]
        c_res = generate_batched_warp(e, c_pids, 256, batch_size=3, prefill_step_size=4096, verbose=True)
        copy_rows = [
            dict(id=cid, passed=(needle in r["text"]), text=r["text"][:160], ple_rows=r["ple"]["rows"])
            for (cid, _, needle), r in zip(copy_prompts, c_res)
        ]
        n_cp = sum(1 for r in copy_rows if r["passed"])
        print(f"  [{tag} Exact Copy] passed={n_cp}/{len(copy_rows)}", flush=True)

        out = _eval_installed_engine(
            e, ref, tag=tag, mask_path=mask_out,
            extra_meta=dict(
                method="clean_ragged_exact_ple_dmask_pcg",
                dead_expert_mask=True,
                ple_mode="exact_unmodified_on",
                ckpt=str(ckpt_dir),
                build_s=info.get("build_s"),
                exact_copy=dict(passed=f"{n_cp}/{len(copy_rows)}", rows=copy_rows),
                pcg_info=dict(
                    mean_mass_cov=info.get("mean_mass_cov"),
                    mean_rel_moe=info.get("mean_rel_moe"),
                    mean_pcg_rel=info.get("mean_pcg_rel"),
                    phase_s=info.get("phase_s"),
                ),
            ),
            force_full=force_full,
        )
        del e
        gc.collect()
        mx.clear_cache()

        # Cold reload parity check with exact unmodified PLE=ON (`ple_off=False`)
        e_cold, meta_cold = load_a2_checkpoint(ckpt_dir, ple_off=False)
        assert not getattr(e_cold, "_ple_off", False)
        c_res_cold = generate_batched_warp(e_cold, c_pids, 256, batch_size=3, prefill_step_size=4096, verbose=True)
        cold_match = all(a["gen_ids"] == b["gen_ids"] for a, b in zip(c_res, c_res_cold))
        cold_ple_rows = sum(r["ple"]["rows"] for r in c_res_cold)
        out["cold_reload"] = dict(
            exact_copy_match=bool(cold_match),
            ple_rows=int(cold_ple_rows),
            ple_mode_meta=meta_cold.get("ple_mode"),
        )
        (CMP_DIR / f"eval_{tag}.json").write_text(json.dumps(out, indent=2))
        print(
            f"  [{tag} Cold Reload] exact_copy_match={cold_match} ple_rows={cold_ple_rows} "
            f"ple_mode={meta_cold.get('ple_mode')}",
            flush=True,
        )
        del e_cold
        gc.collect()
        mx.clear_cache()
    return out


# =============================================================================
# 6. Arm A2: Delete + Pure Upward Neuron-Tree Folding (Zero PCG, PLE=ON)
# =============================================================================

def _compute_upward_parent_deltas(
    e,
    buckets: List[Dict[str, Any]],
    drop_all: np.ndarray,
    *,
    z_drop_frac: float = 0.50,
    damping: float = 0.85,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Fast 1-pass teacher collection for conserved One-Step Collapse + Co-Active Upward Parent Write Transfer."""
    import mlx.core as mx
    from nt_fast_engine import _router_topk
    from nt_pure_tree_3b import one_step_conserved_collapse, solve_coactive_parent_transfers

    t0 = time.monotonic()
    net = e.model.model
    tot_valid = sum(bk["n_valid"] for bk in buckets)
    isA_all = np.concatenate([bk["isA_valid"] for bk in buckets], axis=0)
    routes_all = np.zeros((N_LAYERS, tot_valid, 8), dtype=np.int16)
    weights_all = np.zeros((N_LAYERS, tot_valid, 8), dtype=np.float32)
    w_bar_all = np.zeros((N_LAYERS, N_EXPERTS, D_MODEL), dtype=np.float32)
    exp_en = np.zeros((N_LAYERS, N_EXPERTS), dtype=np.float32)

    ids_mx = [mx.array(bk["ids_np"]) for bk in buckets]
    vidx_mx = [mx.array(bk["valid_flat"].astype(np.uint32)) for bk in buckets]
    h_list = []
    for z in ids_mx:
        h = mx.tile(net.embed_tokens(z), (1, 1, 4))
        mx.eval(h)
        h_list.append(h)

    pos_cache: Dict[Tuple[int, int], Any] = {}
    def _pos(B_b, T_b):
        if (B_b, T_b) not in pos_cache:
            pos_cache[(B_b, T_b)] = mx.broadcast_to(mx.arange(T_b)[None, None, :], (3, B_b, T_b))
        return pos_cache[(B_b, T_b)]

    live_experts = (~drop_all).any(axis=2)  # (40, 256)

    for L in range(N_LAYERS):
        b = net.layers[L]
        sw = b.mlp.switch_mlp
        att = b.linear_attn if b.is_linear else b.self_attn
        dead_e = np.flatnonzero(~live_experts[L])

        x_v_parts, ix_parts, pr_parts = [], [], []
        for bi, bk in enumerate(buckets):
            z = ids_mx[bi]
            hc = h_list[bi]
            if "ple" in b:
                b.ple.ple_embedding.schedule_host_inputs(z, None)
                hc = hc + b.ple(hc, z, None, None if b.is_linear else "causal")
            a_in, ha, ia = b.attn_hyper_connection(hc)
            a_out = (
                att(a_in, mask=None, cache=None)
                if b.is_linear
                else att(a_in, mask="causal", cache=None, position_ids=_pos(bk["B"], bk["T"]))
            )
            x_c, hx_c, mi_c = b.mlp_hyper_connection(ha, write=(a_out, ia))
            idx_c, prob_c = _router_topk(b.mlp.gate(x_c), b.mlp.norm_topk_prob)
            y_c = b.mlp(x_c)
            h_nxt = hx_c + (y_c[..., None, :] * mi_c[..., None]).reshape(hx_c.shape)

            vidx = vidx_mx[bi]
            xv = x_c.reshape(-1, D_MODEL)[vidx]
            ixv = idx_c.reshape(-1, 8)[vidx]
            prv = prob_c.reshape(-1, 8)[vidx].astype(mx.float32)
            mx.eval(h_nxt, xv, ixv, prv)
            h_list[bi] = h_nxt
            x_v_parts.append(xv)
            ix_parts.append(np.asarray(ixv, dtype=np.int16))
            pr_parts.append(np.asarray(prv, dtype=np.float32))

        ix_l = np.concatenate(ix_parts, axis=0)
        pr_l = np.concatenate(pr_parts, axis=0)
        routes_all[L] = ix_l
        weights_all[L] = pr_l

        # Compute mean write vector `w_bar` ONLY for dead experts (needed for upward transfer!)
        if len(dead_e) > 0:
            x_all = mx.concatenate(x_v_parts, axis=0)
            flat_e = ix_l.ravel()
            flat_t = np.repeat(np.arange(tot_valid, dtype=np.int32), 8)
            flat_w = pr_l.ravel()
            order = np.argsort(flat_e, kind="stable")
            fe_s, ft_s, fw_s = flat_e[order], flat_t[order], flat_w[order]
            bounds = np.searchsorted(fe_s, np.arange(N_EXPERTS + 1))

            # Dequantize in chunks of 32 dead experts
            for d_lo in range(0, len(dead_e), 32):
                sub_e = dead_e[d_lo : d_lo + 32]
                sub_mx = mx.array(sub_e.astype(np.uint32))
                Wg = mx.dequantize(
                    sw.gate_proj.weight[sub_mx], sw.gate_proj.scales[sub_mx], sw.gate_proj.biases[sub_mx],
                    bits=sw.gate_proj.bits, group_size=sw.gate_proj.group_size, mode=sw.gate_proj.mode,
                ).astype(mx.bfloat16)
                Wu = mx.dequantize(
                    sw.up_proj.weight[sub_mx], sw.up_proj.scales[sub_mx], sw.up_proj.biases[sub_mx],
                    bits=sw.up_proj.bits, group_size=sw.up_proj.group_size, mode=sw.up_proj.mode,
                ).astype(mx.bfloat16)
                Wd = mx.dequantize(
                    sw.down_proj.weight[sub_mx], sw.down_proj.scales[sub_mx], sw.down_proj.biases[sub_mx],
                    bits=sw.down_proj.bits, group_size=sw.down_proj.group_size, mode=sw.down_proj.mode,
                ).astype(mx.bfloat16)
                pending = []
                for j, ex in enumerate(sub_e):
                    st_e, ed_e = int(bounds[ex]), int(bounds[ex + 1])
                    if ed_e <= st_e:
                        continue
                    ts = ft_s[st_e:ed_e]
                    ws = fw_s[st_e:ed_e]
                    w_sum = float(ws.sum())
                    if w_sum <= 1e-12:
                        continue
                    xe = x_all[mx.array(ts.astype(np.uint32))]
                    ge = (xe @ Wg[j].T).astype(mx.float32)
                    ue = (xe @ Wu[j].T).astype(mx.float32)
                    ae = (ge * mx.sigmoid(ge)) * ue
                    # Weighted mean activation -> 1 matmul with Wd[j] gives exact weighted mean write!
                    w_mx = mx.array(ws)[:, None]
                    a_mean = mx.sum(ae * w_mx, axis=0) / w_sum  # (512,)
                    w_vec = (Wd[j].astype(mx.float32) @ a_mean)  # (2048,)
                    en_val = mx.sum(w_vec * w_vec) * (w_sum / tot_valid)
                    pending.append((int(ex), w_vec, en_val))
                if pending:
                    to_ev = []
                    for _, wv, ev in pending:
                        to_ev.extend([wv, ev])
                    mx.eval(*to_ev)
                    for ex, wv, ev in pending:
                        w_bar_all[L, ex] = np.asarray(wv, dtype=np.float32)
                        exp_en[L, ex] = float(ev.item())
                del Wg, Wu, Wd, pending
            del x_all
        del x_v_parts, ix_parts, pr_parts
        net.layers[L] = None
        if (L + 1) % 4 == 0:
            gc.collect()
            mx.clear_cache()

    del h_list, ids_mx, vidx_mx
    mx.clear_cache()

    # Illuminate dead experts above z_drop_frac quantile per layer (dark dead experts Z -> 0, never folded!)
    illum_dead = np.zeros((N_LAYERS, N_EXPERTS), dtype=bool)
    for L in range(N_LAYERS):
        pos = (~live_experts[L]) & (exp_en[L] > 1e-12)
        if pos.any():
            thr = float(np.quantile(exp_en[L, pos], z_drop_frac))
            illum_dead[L] = pos & (exp_en[L] > thr)

    tm = np.load(SP_MAP)
    col = one_step_conserved_collapse(
        tm["top_open_node"], tm["top_open_val"], tm["node_index"],
        live_experts=live_experts, illum_dead=illum_dead, damping=damping, top_k_anc=4,
    )
    parent_delta, p_stats = solve_coactive_parent_transfers(
        illum_dead,
        col["top_anc_idx"],
        routes_all,
        weights_all,
        w_bar_all,
        isA_all,
        min_overlap=8,
        ridge=0.25,
        max_beta=1.0,
    )
    p_stats["parent_pass_s"] = round(time.monotonic() - t0, 1)
    p_stats["n_illum_dead"] = int(illum_dead.sum())
    print(f"  [Upward Parent Map] {p_stats}", flush=True)
    return parent_delta, p_stats


def run_arm_a2(
    mask_path: Path,
    *,
    tag: str = "A2_Delete_TreeFold",
    z_drop_frac: float = 0.50,
    sh_min_layer: int = 4,
    force_full: bool = False,
) -> Dict[str, Any]:
    """On-policy L00->L39 Pure Upward Neuron-Tree Fold (Zero PCG, PLE=ON, dmask=False)."""
    import mlx.core as mx
    from nt_a2_ckpt import save_a2_checkpoint
    from nt_fast_engine import _router_topk, ensure_ref_probs, fast_resident
    from nt_instant_fold_m5 import solve_256_experts_fast_mlx, solve_shared_parent_cpu
    from nt_pack import pack_aligned
    from nt_pure_tree_3b import _SYM_MAP, pack_sym_int16, partition_k_m_z, project_parent_write_to_down_proj
    from nt_pure_tree_onpolicy_3b import build_buckets, solve_wup_from_grams
    from nt_sub3b_a2_v3 import PhiloA2MLPBlock
    from rung_delete import delete as delete_writes
    from tree_run import worker

    t0 = time.monotonic()
    trails = load_pillar8_trails_balanced(DEFAULT_CORPUS, max_seq_len=1024)
    buckets = build_buckets(trails, batch_size=4)
    tot_valid = sum(bk["n_valid"] for bk in buckets)
    drop_all = np.load(mask_path)["drop"].astype(bool)

    print(
        f"\n=== ARM {tag} (Pure Upward Neuron-Tree Fold, Zero PCG, PLE=ON, dmask=False) ===\n"
        f"  Mask={mask_path.name} ({int((~drop_all).sum()):,} ch) | Trails={len(trails)} ({tot_valid:,} valid toks)",
        flush=True,
    )

    sym_map_mx = mx.array(_SYM_MAP.astype(np.uint32))
    layers_payload: Dict[int, Dict[str, Any]] = {}
    imp_counts, sh_acc_count, wup_acc_count, upw_applied = [], 0, 0, 0
    wup_gains: List[float] = []

    with worker():
        ref = ensure_ref_probs()
        # Pass 0: Conserved One-Step Collapse + Co-Active Upward Parent Write Transfer (`parent_delta`)
        # Run on a disposable lazy engine and free it before Pass 1 so peak Metal RAM stays < 6 GiB!
        pd_cache = CMP_DIR / f"parent_delta_{tag}.npz"
        if pd_cache.exists():
            z_pd = np.load(pd_cache)
            parent_delta = z_pd["parent_delta"].astype(np.float32)
            parent_stats = json.loads(str(z_pd["stats_json"]))
            print(f"  [Upward Parent Map] Loaded cached {pd_cache.name}: {parent_stats}", flush=True)
        else:
            e0 = fast_resident()
            mx.set_cache_limit(128 << 20)
            e0._ple_off = False
            parent_delta, parent_stats = _compute_upward_parent_deltas(
                e0, buckets, drop_all, z_drop_frac=z_drop_frac, damping=0.85
            )
            del e0
            gc.collect()
            mx.clear_cache()
            CMP_DIR.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(pd_cache, parent_delta=parent_delta, stats_json=json.dumps(parent_stats))

        e = fast_resident()
        net = e.model.model
        mx.set_cache_limit(128 << 20)
        e._ple_off = False

        # Pass 1: On-Policy L00->L39 Wave (Twins/Rivals + Upward Parent Write + Illuminated Shared + W_up)
        h_S_list, h_0_list, ids_mx_list, vidx_mx_list = [], [], [], []
        pos_cache: Dict[Tuple[int, int], Any] = {}
        def _get_pos(B_b, T_b):
            if (B_b, T_b) not in pos_cache:
                pos_cache[(B_b, T_b)] = mx.broadcast_to(mx.arange(T_b)[None, None, :], (3, B_b, T_b))
            return pos_cache[(B_b, T_b)]

        for bk in buckets:
            z = mx.array(bk["ids_np"])
            h_emb = mx.tile(net.embed_tokens(z), (1, 1, 4))
            mx.eval(h_emb)
            ids_mx_list.append(z)
            vidx_mx_list.append(mx.array(bk["valid_flat"].astype(np.uint32)))
            h_S_list.append(h_emb)
            h_0_list.append(h_emb)

        isA_all = np.concatenate([bk["isA_valid"] for bk in buckets], axis=0)

        for L in range(N_LAYERS):
            tl = time.monotonic()
            b = net.layers[L]
            sw = b.mlp.switch_mlp
            sh = b.mlp.shared_expert
            att = b.linear_attn if b.is_linear else b.self_attn
            drop_l = drop_all[L]
            mK = ~drop_l

            xS_valid_parts, ix_valid_parts, prob_valid_parts, sc_valid_parts = [], [], [], []
            hxS_list, xS_full_list, miS_list = [], [], []
            GA_wup = np.zeros((D_MODEL, D_MODEL), dtype=np.float64)
            GB_wup = np.zeros((D_MODEL, D_MODEL), dtype=np.float64)
            rhsA_wup = np.zeros((D_MODEL, N_CHANNELS), dtype=np.float64)
            rhsB_wup = np.zeros((D_MODEL, N_CHANNELS), dtype=np.float64)
            yB_wup_sq = 0.0

            for bi, bk in enumerate(buckets):
                z = ids_mx_list[bi]
                vidx = vidx_mx_list[bi]
                hcS = h_S_list[bi]
                hc0 = h_0_list[bi]
                if "ple" in b:
                    b.ple.ple_embedding.schedule_host_inputs(z, None)
                    hcS = hcS + b.ple(hcS, z, None, None if b.is_linear else "causal")
                    hc0 = hc0 + b.ple(hc0, z, None, None if b.is_linear else "causal")

                a_inS, haS, iaS = b.attn_hyper_connection(hcS)
                a_outS = (
                    att(a_inS, mask=None, cache=None)
                    if b.is_linear
                    else att(a_inS, mask="causal", cache=None, position_ids=_get_pos(bk["B"], bk["T"]))
                )
                xS, hxS, miS = b.mlp_hyper_connection(haS, write=(a_outS, iaS))
                idxS, probS = _router_topk(b.mlp.gate(xS), b.mlp.norm_topk_prob)
                rmsS = mx.sqrt(mx.mean(hxS.astype(mx.float32) ** 2, axis=-1, keepdims=True))
                inv_rmsS = 1.0 / mx.maximum(rmsS, 1e-4)

                xS_v = xS.reshape(-1, D_MODEL)[vidx]
                ix_v = idxS.reshape(-1, 8)[vidx]
                pr_v = probS.reshape(-1, 8)[vidx].astype(mx.float32)
                sc_v = inv_rmsS.reshape(-1)[vidx].astype(mx.float32)
                mx.eval(xS, hxS, miS, xS_v, ix_v, pr_v, sc_v)
                h_S_list[bi] = None

                # Reference stream for W_up Read Comp (evaluated separately to halve peak Metal buffer!)
                a_in0, ha0, ia0 = b.attn_hyper_connection(hc0)
                a_out0 = (
                    att(a_in0, mask=None, cache=None)
                    if b.is_linear
                    else att(a_in0, mask="causal", cache=None, position_ids=_get_pos(bk["B"], bk["T"]))
                )
                x0, hx0, mi0 = b.mlp_hyper_connection(ha0, write=(a_out0, ia0))
                y0 = b.mlp(x0)
                h_0_next = hx0 + (y0[..., None, :] * mi0[..., None]).reshape(hx0.shape)

                if L >= sh_min_layer:
                    x0_v = x0.reshape(-1, D_MODEL)[vidx]
                    du_v = (sh.up_proj(x0_v).astype(mx.float32) - sh.up_proj(xS_v).astype(mx.float32)) * sc_v[:, None]
                    xSw_v = xS_v.astype(mx.float32) * sc_v[:, None]
                    isA_b = bk["isA_valid"]
                    iA = np.flatnonzero(isA_b)
                    iB = np.flatnonzero(~isA_b)
                    ops = [h_0_next]
                    gA_b = rA_b = gB_b = rB_b = yB_b = None
                    if len(iA) > 0:
                        mA = mx.array(iA.astype(np.uint32))
                        xA, dA = xSw_v[mA], du_v[mA]
                        gA_b, rA_b = xA.T @ xA, xA.T @ dA
                        ops.extend([gA_b, rA_b])
                    if len(iB) > 0:
                        mB = mx.array(iB.astype(np.uint32))
                        xB, dB = xSw_v[mB], du_v[mB]
                        gB_b, rB_b, yB_b = xB.T @ xB, xB.T @ dB, mx.sum(dB * dB)
                        ops.extend([gB_b, rB_b, yB_b])
                    mx.eval(*ops)
                    if gA_b is not None:
                        GA_wup += np.asarray(gA_b, dtype=np.float64)
                        rhsA_wup += np.asarray(rA_b, dtype=np.float64)
                    if gB_b is not None:
                        GB_wup += np.asarray(gB_b, dtype=np.float64)
                        rhsB_wup += np.asarray(rB_b, dtype=np.float64)
                        yB_wup_sq += float(yB_b.item())
                else:
                    mx.eval(h_0_next)

                h_0_list[bi] = h_0_next
                hxS_list.append(hxS)
                xS_full_list.append(xS)
                miS_list.append(miS)
                xS_valid_parts.append(xS_v)
                ix_valid_parts.append(np.asarray(ix_v, dtype=np.int16))
                prob_valid_parts.append(np.asarray(pr_v, dtype=np.float32))
                sc_valid_parts.append(np.asarray(sc_v, dtype=np.float32))

            xS_all_mx = mx.concatenate(xS_valid_parts, axis=0)
            ix_all = np.concatenate(ix_valid_parts, axis=0)
            prob_all = np.concatenate(prob_valid_parts, axis=0)
            sc_all = np.concatenate(sc_valid_parts, axis=0)
            del xS_valid_parts, ix_valid_parts, prob_valid_parts, sc_valid_parts

            # 2. Solve linear W_up Read Comp (W_gate 100% frozen!)
            dW_up_np = None
            if L >= sh_min_layer:
                W_up_dq = mx.dequantize(
                    sh.up_proj.weight, sh.up_proj.scales, sh.up_proj.biases,
                    bits=sh.up_proj.bits, group_size=sh.up_proj.group_size, mode=sh.up_proj.mode,
                ).astype(mx.float32)
                wup_norm = float(mx.sqrt(mx.sum(W_up_dq * W_up_dq)).item())
                del W_up_dq
                dW_up_np, wup_st = solve_wup_from_grams(
                    GA_wup, GB_wup, rhsA_wup, rhsB_wup, yB_wup_sq,
                    ridge_grid=(0.5, 1.5), max_norm_ratio=0.25, wup_orig_norm=wup_norm,
                )
                if wup_st["accepted"]:
                    wup_acc_count += 1
                    wup_gains.append(wup_st["rel_gain"])

            # 3. On-policy per-expert split-half Grams + mean activations (for K/M/Z + Twins + Upward Parent Write!)
            W_g = mx.dequantize(
                sw.gate_proj.weight, sw.gate_proj.scales, sw.gate_proj.biases,
                bits=sw.gate_proj.bits, group_size=sw.gate_proj.group_size, mode=sw.gate_proj.mode,
            ).astype(mx.bfloat16)
            W_u = mx.dequantize(
                sw.up_proj.weight, sw.up_proj.scales, sw.up_proj.biases,
                bits=sw.up_proj.bits, group_size=sw.up_proj.group_size, mode=sw.up_proj.mode,
            ).astype(mx.bfloat16)
            W_d = mx.dequantize(
                sw.down_proj.weight, sw.down_proj.scales, sw.down_proj.biases,
                bits=sw.down_proj.bits, group_size=sw.down_proj.group_size, mode=sw.down_proj.mode,
            ).astype(mx.bfloat16)
            W_d_norm2 = mx.sum(W_d.astype(mx.float32) ** 2, axis=1)
            mx.eval(W_g, W_u, W_d, W_d_norm2)
            W_d_norm2_np = np.asarray(W_d_norm2, dtype=np.float32)

            pw_w = prob_all * sc_all[:, None]
            flat_e = ix_all.ravel()
            flat_t = np.repeat(np.arange(tot_valid, dtype=np.int32), 8)
            flat_w = pw_w.ravel().astype(np.float32)
            order = np.argsort(flat_e, kind="stable")
            fe_s, ft_s, fw_s = flat_e[order], flat_t[order], flat_w[order]
            bounds = np.searchsorted(fe_s, np.arange(N_EXPERTS + 1))

            live_e = np.flatnonzero(mK.any(axis=1))
            live_pos = {int(ex): j for j, ex in enumerate(live_e)}
            GA_live = np.zeros((len(live_e), N_CHANNELS, N_CHANNELS), dtype=np.float32)
            GB_live = np.zeros((len(live_e), N_CHANNELS, N_CHANNELS), dtype=np.float32)
            a_mean_live = np.zeros((len(live_e), N_CHANNELS), dtype=np.float32)
            en_l = np.zeros((N_EXPERTS, N_CHANNELS), dtype=np.float32)

            for ex_lo in range(0, N_EXPERTS, 32):
                ex_hi = min(N_EXPERTS, ex_lo + 32)
                pending_live, pending_dead = [], []
                for ex in range(ex_lo, ex_hi):
                    st_e, ed_e = int(bounds[ex]), int(bounds[ex + 1])
                    if ed_e <= st_e:
                        continue
                    ts = ft_s[st_e:ed_e]
                    ws = fw_s[st_e:ed_e]
                    xe = xS_all_mx[mx.array(ts.astype(np.uint32))]
                    ge = (xe @ W_g[ex].T).astype(mx.float32)
                    ue = (xe @ W_u[ex].T).astype(mx.float32)
                    ae = (ge * mx.sigmoid(ge)) * ue
                    ae_w = ae * mx.array(ws)[:, None]
                    if ex in live_pos:
                        j = live_pos[ex]
                        mA = mx.array(isA_all[ts].astype(np.float32))[:, None]
                        aA = ae_w * mA
                        aB = ae_w * (1.0 - mA)
                        am = mx.mean(ae, axis=0)
                        pending_live.append((ex, j, aA.T @ aA, aB.T @ aB, am))
                    else:
                        pending_dead.append((ex, mx.sum(ae_w * ae_w, axis=0)))
                to_ev = []
                for _, _, gA_e, gB_e, am_e in pending_live:
                    to_ev.extend([gA_e, gB_e, am_e])
                for _, d_e in pending_dead:
                    to_ev.append(d_e)
                if to_ev:
                    mx.eval(*to_ev)
                for ex, j, gA_e, gB_e, am_e in pending_live:
                    gA_np = np.asarray(gA_e, dtype=np.float32)
                    gB_np = np.asarray(gB_e, dtype=np.float32)
                    GA_live[j] = gA_np
                    GB_live[j] = gB_np
                    a_mean_live[j] = np.asarray(am_e, dtype=np.float32)
                    en_l[ex] = (np.diag(gA_np) + np.diag(gB_np)) * W_d_norm2_np[ex]
                for ex, d_e in pending_dead:
                    en_l[ex] = np.asarray(d_e, dtype=np.float32) * W_d_norm2_np[ex]
                del pending_live, pending_dead, to_ev

            del W_g, W_u
            mx.clear_cache()

            # 3-Way Partition K / M / Z
            _, mM_3, _ = partition_k_m_z(drop_l[None], en_l[None], z_drop_frac=z_drop_frac)
            mM = mM_3[0]

            # 4. Same-Rung Signed Twins (+) & Rivals (-) Fold
            GA_q, GA_sc = pack_sym_int16(GA_live)
            GB_q, GB_sc = pack_sym_int16(GB_live)
            Dw_live_T = mx.swapaxes(W_d[mx.array(live_e.astype(np.uint32))], -1, -2)
            writes_cat, fold_st = solve_256_experts_fast_mlx(
                GA_q, GA_sc, GB_q, GB_sc, Dw_live_T, mK[live_e], mM[live_e], sym_map_mx, ridge_c=0.5,
            )
            imp_counts.append(fold_st["n_imp"])

            # 4b. Apply Co-Active Upward Parent Write Transfer (`down_proj` ONLY, reading doors untouched!)
            counts_l = mK.sum(axis=1)
            offs_l = np.r_[0, counts_l.cumsum()]
            for j, ex in enumerate(live_e):
                d_vec = parent_delta[L, int(ex)]
                if float(np.linalg.norm(d_vec)) <= 1e-9:
                    continue
                k_idx = np.flatnonzero(mK[int(ex)])
                if len(k_idx) == 0:
                    continue
                G_kk = (GA_live[j][np.ix_(k_idx, k_idx)] + GB_live[j][np.ix_(k_idx, k_idx)]).astype(np.float64)
                st_w, ed_w = int(offs_l[int(ex)]), int(offs_l[int(ex) + 1])
                dw_add = project_parent_write_to_down_proj(
                    G_kk, a_mean_live[j, k_idx], d_vec,
                    ridge=0.25, max_norm_ratio=0.35, orig_down_k=writes_cat[st_w:ed_w],
                )
                writes_cat[st_w:ed_w] += dw_add
                upw_applied += 1

            del GA_live, GB_live, a_mean_live, W_d, Dw_live_T
            sw_new = pack_aligned(sw, drop_l, writes_cat, bias=None, bits=6, tile=32)

            # 5. Illuminated-Only Same-Block `shared_expert.down_proj` Fold
            dW_orig_np = None
            dW_up_mx = mx.array(dW_up_np).astype(mx.bfloat16) if dW_up_np is not None else None
            if L >= sh_min_layer:
                keep_km = mK | mM
                w_km, _, _ = delete_writes(sw, ~keep_km)
                sw_km = pack_aligned(sw, ~keep_km, w_km, bias=None, bits=6, tile=32)
                del w_km

                GA_sh = np.zeros((N_CHANNELS, N_CHANNELS), dtype=np.float64)
                GB_sh = np.zeros((N_CHANNELS, N_CHANNELS), dtype=np.float64)
                rhsA_sh = np.zeros((N_CHANNELS, D_MODEL), dtype=np.float64)
                rhsB_sh = np.zeros((N_CHANNELS, D_MODEL), dtype=np.float64)
                yB_sh_sq = 0.0

                for c_st in range(0, tot_valid, 2048):
                    c_ed = min(tot_valid, c_st + 2048)
                    xs_c = xS_all_mx[c_st:c_ed]
                    ix_c = mx.array(ix_all[c_st:c_ed].astype(np.uint32))
                    pr_c = mx.array(prob_all[c_st:c_ed])
                    sc_c = mx.array(sc_all[c_st:c_ed])[:, None]

                    y_km_c = mx.sum(sw_km(xs_c, ix_c).astype(mx.float32) * pr_c[:, :, None], axis=1)
                    y_fd_c = mx.sum(sw_new(xs_c, ix_c).astype(mx.float32) * pr_c[:, :, None], axis=1)
                    rem_c = (y_km_c - y_fd_c) * sc_c

                    g0_c = sh.gate_proj(xs_c)
                    u0_c = sh.up_proj(xs_c)
                    if dW_up_mx is not None:
                        u0_c = u0_c + xs_c @ dW_up_mx
                    act0_c = (g0_c.astype(mx.float32) * mx.sigmoid(g0_c.astype(mx.float32))) * u0_c.astype(mx.float32)
                    sc0_c = b.mlp._shared_expert_scale(xs_c).astype(mx.float32)
                    ash_c = act0_c * sc0_c * sc_c

                    isA_c = isA_all[c_st:c_ed]
                    iA = np.flatnonzero(isA_c)
                    iB = np.flatnonzero(~isA_c)
                    ops = []
                    gA_s = rA_s = gB_s = rB_s = yB_s = None
                    if len(iA) > 0:
                        mA = mx.array(iA.astype(np.uint32))
                        aA, rA = ash_c[mA], rem_c[mA]
                        gA_s, rA_s = aA.T @ aA, aA.T @ rA
                        ops.extend([gA_s, rA_s])
                    if len(iB) > 0:
                        mB = mx.array(iB.astype(np.uint32))
                        aB, rB = ash_c[mB], rem_c[mB]
                        gB_s, rB_s, yB_s = aB.T @ aB, aB.T @ rB, mx.sum(rB * rB)
                        ops.extend([gB_s, rB_s, yB_s])
                    mx.eval(*ops)
                    if gA_s is not None:
                        GA_sh += np.asarray(gA_s, dtype=np.float64)
                        rhsA_sh += np.asarray(rA_s, dtype=np.float64)
                    if gB_s is not None:
                        GB_sh += np.asarray(gB_s, dtype=np.float64)
                        rhsB_sh += np.asarray(rB_s, dtype=np.float64)
                        yB_sh_sq += float(yB_s.item())

                del sw_km
                dW_orig_np, _, _ = solve_shared_parent_cpu(GA_sh, GB_sh, rhsA_sh, rhsB_sh, yB_sh_sq)
                if dW_orig_np is not None:
                    sh_acc_count += 1

            # 6. Install folded MLP & advance STUDENT stream on-policy to L+1
            dW_orig_mx = mx.array(dW_orig_np).astype(mx.bfloat16) if dW_orig_np is not None else None
            blk_new = PhiloA2MLPBlock(
                b.mlp, sw_new, None, None, None, None, None, dW_orig_mx,
                dead_expert_mask=None, dW_up_orig=dW_up_mx,
            )
            for bi in range(len(buckets)):
                yS = blk_new(xS_full_list[bi])
                h_next = hxS_list[bi] + (yS[..., None, :] * miS_list[bi][..., None]).reshape(hxS_list[bi].shape)
                mx.eval(h_next)
                h_S_list[bi] = h_next

            # Keep installed block directly on `net.layers[L]` (and immediately drop original 35B MoE!)
            orig_mlp = b["mlp"]
            b["mlp"] = blk_new
            del orig_mlp, sw, sh, att
            layers_payload[L] = dict(
                drop_l=drop_l,
                writes_new=writes_cat.astype(np.float16),
                es_p=np.zeros((0,), dtype=np.int32),
                cs_p=np.zeros((0,), dtype=np.int32),
                W0_A=np.zeros((D_MODEL, 0), dtype=np.float16),
                W0_B=np.zeros((0, D_MODEL), dtype=np.float16),
                W_d_prom=np.zeros((0, D_MODEL), dtype=np.float16),
                dW_orig=dW_orig_np,
                dW_up_orig=dW_up_np,
            )
            del xS_all_mx, hxS_list, xS_full_list, miS_list
            gc.collect()
            mx.clear_cache()
            if (L + 1) % 8 == 0 or L == N_LAYERS - 1:
                print(
                    f"  [TreeFold L{L:02d}/39] {time.monotonic()-tl:.1f}s (tot {time.monotonic()-t0:.1f}s) | "
                    f"twins={fold_st['n_imp']}/{len(live_e)} upw={upw_applied} sh={sh_acc_count} wup={wup_acc_count}",
                    flush=True,
                )

        del h_S_list, h_0_list, ids_mx_list, vidx_mx_list
        gc.collect()
        mx.clear_cache()

        build_s = round(time.monotonic() - t0, 1)
        ckpt_dir = CMP_DIR / f"ckpt_{tag}"
        save_a2_checkpoint(
            ckpt_dir,
            dict(
                tag=tag,
                method="pure_upward_neuron_tree_fold",
                mask=str(mask_path),
                tile=32,
                bits_routed=6,
                ple_mode="on",
                build_s=build_s,
            ),
            layers_payload,
        )

        out = _eval_installed_engine(
            e, ref, tag=tag, mask_path=mask_path,
            extra_meta=dict(
                method="pure_upward_neuron_tree_fold",
                dead_expert_mask=False,
                ple_mode="on",
                ckpt=str(ckpt_dir),
                build_s=build_s,
                tree_fold_stats=dict(
                    mean_twin_imp=round(float(np.mean(imp_counts)), 1),
                    upward_parents_applied=upw_applied,
                    parent_transfer=parent_stats,
                    shared_down_accepted=sh_acc_count,
                    shared_wup_accepted=wup_acc_count,
                    mean_wup_gain=round(float(np.mean(wup_gains)), 4) if wup_gains else 0.0,
                ),
            ),
            force_full=force_full,
        )
        del e
        gc.collect()
        mx.clear_cache()
    return out


# =============================================================================
# 7. Orchestrator: Isolated Subprocesses + Clean Summary Table
# =============================================================================

def run_shootout(*, include_balanced: bool = False, force_full: bool = False) -> Dict[str, Any]:
    CMP_DIR.mkdir(parents=True, exist_ok=True)
    arms = [
        ("a0", "A0_PureDel_dmask0", DEFAULT_MASK),
        ("a1", "A1_Delete_PCG", DEFAULT_MASK),
        ("a2", "A2_Delete_TreeFold", DEFAULT_MASK),
    ]
    if include_balanced:
        bal_mask = build_balanced_uoi8_mask()
        arms.extend([
            ("a1", "A1_Bal_Delete_PCG", bal_mask),
            ("a2", "A2_Bal_Delete_TreeFold", bal_mask),
        ])

    results: Dict[str, Any] = {}
    for arm_key, tag, mp in arms:
        ev_p = CMP_DIR / f"eval_{tag}.json"
        if not ev_p.exists():
            cmd = [
                str(PY_BIN), "-Bu", str(Path(__file__).resolve()),
                "--arm", arm_key, "--tag", tag, "--mask", str(mp),
            ]
            if force_full:
                cmd.append("--full-eval")
            subprocess.run(cmd, check=True, cwd=str(THIS_DIR))
        results[tag] = json.loads(ev_p.read_text())

    # Include previous dmask=True baseline for direct comparison
    prev_p = P8_DIR / "eval_SingleArm_8Pillar_UoI_3p2_t32_on.json"
    if prev_p.exists():
        results["Prev_PureDel_dmask1"] = json.loads(prev_p.read_text())

    (CMP_DIR / "shootout_summary.json").write_text(json.dumps(results, indent=2))
    print("\n================ 8-PILLAR UoI HEAD-TO-HEAD SCORECARD ================", flush=True)
    for k, r in results.items():
        pr = r["probe_fast"]
        tp = r["tool_probes"]
        sm = r["smoke"]
        hm = r.get("harness")
        hm_s = f"{hm['passed']} ({hm.get('total_calls', 0)} calls)" if hm else "-"
        print(
            f"  {k:24s} | KL={pr['kl']:.4f} hits={pr['hits']:3d}/128 | "
            f"ToolGood={tp['overall_p_good']:.3f} Roll={tp.get('rollout_pass')} | "
            f"Smoke eos={sm['n_clean_eos']}/5 pass={sm['n_passed']}/5 garbled={sm['n_garbled']} | "
            f"D1-D5={hm_s}",
            flush=True,
        )
    print("=====================================================================\n", flush=True)
    return results


def run_hybrid_ladder(*, force_full: bool = False) -> Dict[str, Any]:
    """Sequential 1-variable ablation ladder (B1 -> B2 -> B3) directly vs saved A1_Delete_PCG."""
    CMP_DIR.mkdir(parents=True, exist_ok=True)
    bal_mask = build_balanced_uoi8_mask()
    ladder = [
        ("b1", "B1_BalMask_DMask1_PCG", bal_mask),
        ("b2", "B2_PCG_Plus_Wup", bal_mask),
        ("b3", "B3_PCG_Wup_Pullback_Q6", bal_mask),
    ]
    results: Dict[str, Any] = {}
    # Load A1 baseline for side-by-side comparison (with retroactive strict smoke audit!)
    a1_p = CMP_DIR / "eval_A1_Delete_PCG.json"
    if a1_p.exists():
        a1 = json.loads(a1_p.read_text())
        if "strict_audit" not in a1.get("smoke", {}):
            a1["smoke"]["strict_audit"] = strict_smoke_audit(a1["smoke"])
        results["A1_Delete_PCG"] = a1

    for arm_key, tag, mp in ladder:
        ev_p = CMP_DIR / f"eval_{tag}.json"
        if not ev_p.exists():
            cmd = [
                str(PY_BIN), "-Bu", str(Path(__file__).resolve()),
                "--arm", arm_key, "--tag", tag, "--mask", str(mp),
            ]
            if force_full:
                cmd.append("--full-eval")
            subprocess.run(cmd, check=True, cwd=str(THIS_DIR))
        results[tag] = json.loads(ev_p.read_text())

    out_p = CMP_DIR / "hybrid_ladder_summary.json"
    out_p.write_text(json.dumps(results, indent=2))
    print("\n================ HYBRID PCG + NEURON-TREE ABLATION LADDER ================", flush=True)
    for k, r in results.items():
        pr = r["probe_fast"]
        tp = r["tool_probes"]
        sm = r["smoke"]
        sa = sm.get("strict_audit") or strict_smoke_audit(sm)
        pi = r.get("pcg_info") or {}
        hm = r.get("harness")
        hm_s = f"{hm['passed']} ({hm.get('total_calls', 0)} calls)" if hm else "-"
        print(
            f"  {k:24s} | build={r.get('build_s', 0):6.1f}s cov={pi.get('mean_mass_cov', 0)*100:5.1f}% "
            f"relM={pi.get('mean_rel_moe', 0):.3f} | KL={pr['kl']:.4f} hits={pr['hits']:3d}/128 | "
            f"Tool={tp['overall_p_good']:.3f} S4={tp['S4_Syntax']['mean_p_good']:.3f} | "
            f"Smoke eos={sm['n_clean_eos']}/5 leg={sm['n_passed']}/5 strict={sa['n_strict_passed']}/5 | "
            f"D1-D5={hm_s}",
            flush=True,
        )
    print("==========================================================================\n", flush=True)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--audit-metal", action="store_true")
    ap.add_argument("--arm", choices=("a0", "a1", "a2", "b1", "b2", "b3", "clean_ple_on"), default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--mask", default=str(DEFAULT_MASK))
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--hybrid-ladder", action="store_true")
    ap.add_argument("--balanced", action="store_true")
    ap.add_argument("--full-eval", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return
    if args.audit_metal:
        run_audit_metal()
        return
    if args.arm:
        mp = Path(args.mask)
        if args.arm == "a0":
            run_arm_a0(mp, tag=args.tag or "A0_PureDel_dmask0", force_full=args.full_eval)
        elif args.arm == "a1":
            run_arm_a1(mp, tag=args.tag or "A1_Delete_PCG", force_full=args.full_eval)
        elif args.arm == "a2":
            run_arm_a2(mp, tag=args.tag or "A2_Delete_TreeFold", force_full=args.full_eval)
        elif args.arm == "b1":
            run_arm_a1(
                mp, tag=args.tag or "B1_BalMask_DMask1_PCG", force_full=args.full_eval,
                dead_expert_mask=True, use_wup_read_comp=False, use_pullback_metric=False, use_q6_polish=False,
            )
        elif args.arm == "b2":
            run_arm_a1(
                mp, tag=args.tag or "B2_PCG_Plus_Wup", force_full=args.full_eval,
                dead_expert_mask=True, use_wup_read_comp=True, use_pullback_metric=False, use_q6_polish=False,
            )
        elif args.arm == "b3":
            run_arm_a1(
                mp, tag=args.tag or "B3_PCG_Wup_Pullback_Q6", force_full=args.full_eval,
                dead_expert_mask=True, use_wup_read_comp=True, use_pullback_metric=True, use_q6_polish=True,
            )
        elif args.arm == "clean_ple_on":
            run_arm_clean_ple_on(
                tag=args.tag or "CLEAN_40L_RAGGED_EXACT_PLE_DMASK", force_full=args.full_eval,
            )
        return
    if args.hybrid_ladder:
        run_hybrid_ladder(force_full=args.full_eval)
        return
    if args.run:
        run_shootout(include_balanced=args.balanced, force_full=args.full_eval)


if __name__ == "__main__":
    main()
