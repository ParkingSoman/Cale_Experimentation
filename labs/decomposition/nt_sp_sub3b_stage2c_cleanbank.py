#!/usr/bin/env python3
"""Stage 2C: Exact `nt_sp_union4_97` + Untouched 40L BB + Joint PCG + `PLE=ON` on a STRICTLY 0-Truncation Bank.

Enforces the Zero-Truncation Law on EVERY SINGLE TRAIL before touching the GPU:
  - Balanced closed `</think>` (`count(<think>) == count(</think>) >= 1`)
  - Real assistant EOS at the end (`ids[-1] == <|im_end|>` or `ids[-2:] == [<|im_end|>, \n]`)
  - ZERO `ultragen72_T512.npy` fixed-length slices, ZERO `T=192` truncations, ZERO anti-dye!

Bank (`clean_69k_zero_trunc_v1.json`):
  - All 93 trails from `clean_dye_p1to8_v1.json` (62,333 toks, 30 multi-turn tool calls, 100% clean)
  - Plus the 8 complete-to-EOS Python/code trails from `full_dye_v2.json` (7,202 toks, 100% clean)
  = 101 trails, 69,535 tokens, 100.0% closed `</think>`, 100.0% real assistant EOS!
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

FAST_OUT = THIS_DIR / "out/neuron_tree/nt_fast"
OUT_DIR = FAST_OUT / "sp_sub3b"
CLEAN_DYE_JSON = FAST_OUT / "trails/clean_dye_p1to8_v1.json"
FULL_DYE_V2_JSON = FAST_OUT / "aws_rcm/full_dye_v2.json"
BANK_OUT_JSON = OUT_DIR / "clean_69k_zero_trunc_v1.json"
SP_MASK_97 = FAST_OUT / "importance/nt_sp_union4_97.npz"

IM_END_ID = 248046
THINK_OPEN_ID = 248068
THINK_CLOSE_ID = 248069
NL_ID = 198


def assert_zero_truncation(trails: List[Dict[str, Any]]) -> None:
    """Hard gate: refuse to run if even ONE trail has unclosed <think> or missing real assistant EOS!"""
    for t in trails:
        ids = t["ids"]
        assert len(ids) > 10, f"Empty/tiny trail: {t.get('id')}"
        c_open = ids.count(THINK_OPEN_ID)
        c_close = ids.count(THINK_CLOSE_ID)
        assert c_close >= 1 and c_open == c_close, (
            f"TRUNCATED THINK in {t.get('id')}: open={c_open}, close={c_close}"
        )
        eos_ok = (ids[-1] == IM_END_ID) or (len(ids) >= 2 and ids[-2] == IM_END_ID and ids[-1] == NL_ID)
        assert eos_ok, f"TRUNCATED EOS in {t.get('id')}: tail={ids[-4:]}"


def build_zero_trunc_bank() -> Path:
    from transformers import AutoTokenizer

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(THIS_DIR / "out/fast/oQ3e-mtp/weights"))

    d1 = json.loads(CLEAN_DYE_JSON.read_text(encoding="utf-8"))
    trails = [dict(id=t["id"], kind=t["kind"], ids=t["ids"]) for t in d1["trails"]]
    seen_ids = {t["id"] for t in trails}

    # Add complete-to-EOS Python/code trails from full_dye_v2.json (zero overlap!)
    d2 = json.loads(FULL_DYE_V2_JSON.read_text(encoding="utf-8"))
    n_py_added = 0
    for t in d2["bright_trails"]:
        if t["id"] in seen_ids:
            continue
        txt = tok.decode(t["ids"], skip_special_tokens=False)
        if any(k in txt.lower() for k in ["def ", "import ", "python", "json", "bash", "shell"]):
            trails.append(dict(id=f"v2py_{t['id']}", kind=t["kind"], ids=t["ids"]))
            seen_ids.add(t["id"])
            n_py_added += 1

    # STRICT 0-TRUNCATION ASSERTION ON EVERY TRAIL!
    assert_zero_truncation(trails)
    tot_toks = sum(len(t["ids"]) for t in trails)
    payload = dict(
        tag="clean_69k_zero_trunc_v1",
        n_trails=len(trails),
        n_py_added=n_py_added,
        total_tokens=tot_toks,
        pct_closed_think=100.0,
        pct_real_eos=100.0,
        trails=trails,
    )
    BANK_OUT_JSON.write_text(json.dumps(payload), encoding="utf-8")
    print(
        f"[Zero-Trunc Bank VERIFIED] {BANK_OUT_JSON.name}: {len(trails)} trails ({n_py_added} v2 py/code added), "
        f"{tot_toks:,} toks | 100.0% closed </think> | 100.0% real EOS!",
        flush=True,
    )
    return BANK_OUT_JSON


def _load_task_metrics(dest: Path, task_id: int, seed: int = 73) -> Optional[List[Dict[str, Any]]]:
    p = dest / f"long/seed{seed}/G{task_id}.metrics.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    out = []
    for i, t in enumerate(d.get("turns", [])):
        out.append(
            dict(
                turn=i,
                artifact_pass=bool(t.get("artifact_pass")),
                tokens=int(t.get("tokens", 0)),
                decode_s=round(float(t.get("decode_s", 0.0)), 1),
                close=str(t.get("close", "")),
                tool_count=int(t.get("tool_count", 0)),
                invalid_calls=int(t.get("invalid_calls", 0)),
                parser_errors=int(t.get("parser_errors", 0)),
            )
        )
    return out


def main() -> None:
    import mlx.core as mx
    from nt_fast_engine import ensure_ref_probs, probe_fast, run_work_fast
    from nt_instant_fold_m5 import run_small_smoke_test
    from nt_warp_eval import run_full_warp_eval
    from nt_warp_sub3b import extract_warp_sub3b
    from tree_run import save, worker

    t0 = time.monotonic()
    bank_path = build_zero_trunc_bank()
    arm_tag = "STAGE2C_nt_sp_union4_97_clean69k_ple_on"

    with worker():
        ref = ensure_ref_probs()
        e, info, ckpt_dir, _keep_ids = extract_warp_sub3b(
            preset="CLEAN_40L_EARLY_SAFE",
            dye_json=bank_path,
            dye_mode="full",
            batch_size=8,
            sh_min_layer_override=4,
            enforce_32k_override=False,
            tag_override=arm_tag,
            pcg_backend="metal",
            ple_on=True,
            mask_npz=SP_MASK_97,
        )
        e.effort = "low"
        pr = probe_fast(e, ref)
        print(
            f"\n[diag8192 {arm_tag}] KL={pr['kl']:.5f} NLL={pr['nll']:.4f} "
            f"(parent={pr['parent_nll']:.4f}) hits={pr['hits']}/{pr['total']} "
            f"cov={info['mean_mass_cov']*100:.1f}% pcg={info['mean_pcg_rel']:.3f} build={info['build_s']}s",
            flush=True,
        )

        # 1. 5-problem Smoke Test
        sm = run_small_smoke_test(e, max_new_tokens=2048)
        sm_compact = {k: v for k, v in sm.items() if k != "rows"}
        sm_compact["rows"] = [
            {k: v for k, v in r.items() if k not in ("full_think", "full_answer")}
            for r in sm["rows"]
        ]
        print(
            f"  [Smoke {arm_tag}] passed={sm['n_passed']}/5 clean_eos={sm['n_clean_eos']}/5 "
            f"garbled={sm['n_garbled']}/5 triv_leak={sm['n_triv_leak']} wall={sm['wall_s']}s",
            flush=True,
        )

        # 2. Full Warp Eval (Battery-1 + Native Tools + Epistemic + Trivia + OOD8)
        ev = run_full_warp_eval(e, batch_size=8)

        # 3. Topia G4 (seed=73, cap=4096) — and G6 (s73) + G4 (s74) if G4 passes!
        dest = OUT_DIR / f"topia_{arm_tag}__s73"
        dest.mkdir(parents=True, exist_ok=True)
        print(f"\n=== [{arm_tag}] Topia G4 (seed=73, cap=4096) ===", flush=True)
        t_g4 = time.monotonic()
        run_work_fast(e, dest, tasks=[4], seed=73, cap=4096)
        g4_s = round(time.monotonic() - t_g4, 1)
        g4_res = _load_task_metrics(dest, 4, seed=73)
        g4_pass = bool(g4_res and len(g4_res) >= 2 and all(t["artifact_pass"] for t in g4_res))
        print(f"  [G4 s73 {arm_tag}] {g4_s:.1f}s -> {g4_res}", flush=True)

        g6_res = None
        g4_s74_res = None
        if g4_pass:
            print(f"\n=== [{arm_tag}] G4 PASSED 2/2! Running Topia G6 (s73) + G4 (s74) ===", flush=True)
            run_work_fast(e, dest, tasks=[6], seed=73, cap=4096)
            g6_res = _load_task_metrics(dest, 6, seed=73)
            print(f"  [G6 s73 {arm_tag}] -> {g6_res}", flush=True)

            dest74 = OUT_DIR / f"topia_{arm_tag}__s74"
            dest74.mkdir(parents=True, exist_ok=True)
            run_work_fast(e, dest74, tasks=[4], seed=74, cap=4096)
            g4_s74_res = _load_task_metrics(dest74, 4, seed=74)
            print(f"  [G4 s74 {arm_tag}] -> {g4_s74_res}", flush=True)

        del e
        gc.collect()
        mx.clear_cache()

    out_p = OUT_DIR / "stage2c_clean69k_ple_on.json"
    report = dict(
        arm=arm_tag,
        ple_mode="on",
        bank=str(bank_path),
        ckpt=str(ckpt_dir),
        info=info,
        probe=pr,
        smoke=sm_compact,
        G4_s73=g4_res,
        G4_s73_s=g4_s,
        G4_s73_pass=g4_pass,
        G6_s73=g6_res,
        G4_s74=g4_s74_res,
        wall_s=round(time.monotonic() - t0, 1),
    )
    report.update(ev)
    save(out_p, report)
    print(f"\n[Stage 2C COMPLETE in {report['wall_s']:.1f}s] Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
