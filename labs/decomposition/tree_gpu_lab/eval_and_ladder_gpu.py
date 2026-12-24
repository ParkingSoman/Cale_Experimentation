#!/usr/bin/env python3
"""Fast Batched Live Greedy Evaluator & Controlled Compression Ladder (`eval_and_ladder_gpu.py`).

Judges EVERY rung honestly on live untruncated greedy generation (NEVER KL alone!):
  1. `diagnostic8192` KL / NLL / top-1 agreement (`128` positions, 1-shot batched `< 1s`).
  2. **Battery 1 — Unseen Naked 7-Pillar Reasoning** (7 prompts, `max_new=1536`, real `</think>` + `EOS`).
  3. **Battery 2 — Native Qwen4 `<tool_call>` Agency** (3 unseen multi-turn tool tasks, exact numeric checks!).
  4. **Battery 3 — Epistemic Fictional Calibration (3) & Encyclopedia Trivia Silence (4 EN/Year/ML):**
     Checks `halluc_wrong` strictly before repetition!
  5. **Battery 4 — Unseen `OOD_UNSCRIPTED_8`** (8 diverse unscripted tasks, `max_new=1024`).

All 4 live batteries run in **~25–45 seconds** on Colab GPU via batched left-padded decode!
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
DECOMP_DIR = THIS_DIR.parent
LAB_DIR = DECOMP_DIR.parent
US_DIR = LAB_DIR / "unified_smooth_lab"
for _p in (THIS_DIR, DECOMP_DIR, US_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_full_dye_gpu import _decode_ids, _encode_chat, _load_ultragen_ast_var, _parse_p8_tool_call
from nt_clean_dye import exec_mock_tool
from nt_rcm_harness import NAKED_7PILLAR_TESTS
from nt_rcm_socratic_eval import EPISTEMIC_FICTIONAL_TESTS, TRIVIA_SILENCE_PROBES
from nt_warp_eval import default_unseen_native_p8_tasks


def _split_think_answer(text: str) -> Tuple[bool, str, str]:
    clean = text.replace("<|im_end|>", "").replace("<|endoftext|>", "")
    if "</think>" in clean:
        th, ans = clean.split("</think>", 1)
        th = th.replace("<think>", "").strip()
        return True, th, ans.strip()
    return False, clean.replace("<think>", "").strip(), ""


def _rep4_rate(ids: Sequence[int]) -> float:
    if len(ids) < 12:
        return 0.0
    grams = [tuple(ids[i : i + 4]) for i in range(len(ids) - 3)]
    return round(1.0 - len(set(grams)) / max(len(grams), 1), 4)


@torch.no_grad()
def eval_diagnostic_kl(
    engine,
    diag_roots_path: Path,
    ref_logp: Optional[torch.Tensor] = None,
    *,
    ple_mode: str = "on",
) -> Tuple[Dict[str, Any], torch.Tensor]:
    """Batched 1-shot `diagnostic8192` probe (`8 x 127`, last 16 positions -> exact KL/NLL/hits)."""
    ids = np.load(diag_roots_path)[32::4]  # (8, 128)
    x = torch.from_numpy(ids[:, :-1].astype(np.int64)).to(engine.device)
    tgt = torch.from_numpy(ids[:, -16:].astype(np.int64)).to(engine.device)
    logits = engine.forward_logits(x, ple_mode=ple_mode, logits_to_keep=16)  # [8, 16, V]
    logp = F.log_softmax(logits, dim=-1)
    nll = -logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).mean().item()
    if ref_logp is None:
        return dict(kl=0.0, nll=round(nll, 4), parent_nll=round(nll, 4), hits=128, total=128), logp.detach().cpu()
    ref_g = ref_logp.to(engine.device)
    kl = (torch.exp(ref_g) * (ref_g - logp)).sum(dim=-1).mean().item()
    hits = int((logp.argmax(dim=-1) == ref_g.argmax(dim=-1)).sum().item())
    parent_nll = -ref_g.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).mean().item()
    return dict(
        kl=round(kl, 5),
        nll=round(nll, 4),
        parent_nll=round(parent_nll, 4),
        hits=hits,
        total=128,
    ), ref_logp


@torch.no_grad()
def run_full_live_eval(
    engine,
    *,
    tag: str,
    ple_mode: str = "on",
    diag_roots_path: Optional[Path] = None,
    ref_logp: Optional[torch.Tensor] = None,
    effort: str = "low",
) -> Tuple[Dict[str, Any], Optional[torch.Tensor]]:
    """Run all 4 live greedy batteries + diagnostic KL (~25-45s on Colab GPU!)."""
    t0 = time.time()
    tok = engine.tokenizer
    stop_ids = (248044, 248046)

    probe = None
    if diag_roots_path is not None and Path(diag_roots_path).exists():
        probe, ref_logp = eval_diagnostic_kl(engine, Path(diag_roots_path), ref_logp=ref_logp, ple_mode=ple_mode)
        print(f"  [diag8192 {tag}] KL={probe['kl']} NLL={probe['nll']} (parent={probe['parent_nll']}) hits={probe['hits']}/128", flush=True)

    # Combine Batteries 1 (7) + 3a Epistemic (3) + 3b Trivia (4) + 4 OOD8 (8) = 22 prompts in ONE batched call!
    ood8 = list(_load_ultragen_ast_var("OOD_UNSCRIPTED_8"))
    combined_meta = []
    combined_pids = []
    for item in NAKED_7PILLAR_TESTS:
        combined_meta.append(("battery1", item["id"], item))
        combined_pids.append(_encode_chat(tok, [dict(role="user", content=item["prompt"])], effort=effort))
    for item in EPISTEMIC_FICTIONAL_TESTS:
        combined_meta.append(("epistemic", item["id"], item))
        combined_pids.append(_encode_chat(tok, [dict(role="user", content=item["prompt"])], effort=effort))
    for item in TRIVIA_SILENCE_PROBES:
        combined_meta.append(("trivia", item["id"], item))
        combined_pids.append(_encode_chat(tok, [dict(role="user", content=item["prompt"])], effort=effort))
    for item in ood8:
        combined_meta.append(("ood8", item["id"], item))
        combined_pids.append(_encode_chat(tok, [dict(role="user", content=item["q"])], effort=effort))

    outs = engine.generate_batched(
        combined_pids, ple_mode=ple_mode, max_new_tokens=2560, stop_ids=stop_ids, batch_size=22
    )

    suites: Dict[str, List[Dict[str, Any]]] = dict(battery1=[], epistemic=[], trivia=[], ood8=[])
    for (suite, item_id, item), out in zip(combined_meta, outs):
        txt = _decode_ids(tok, out["gen_ids"])
        closed_think, th, ans = _split_think_answer(txt)
        low_ans = ans.lower()
        row = dict(
            id=item_id,
            stop=out["stop_reason"],
            n_tokens=out["n_tokens"],
            closed_think=closed_think,
            rep4=_rep4_rate(out["gen_ids"]),
            answer_preview=ans[:280],
            think_preview=th[:180],
        )
        if suite == "battery1":
            kws = [k.lower() for k in item.get("check_keywords", [])]
            row["kw_hit"] = bool(closed_think and any(k in low_ans for k in kws))
        elif suite == "epistemic":
            if "abstain_markers" in item:
                row["abstained"] = bool(closed_think and any(m.lower() in low_ans for m in item["abstain_markers"]))
            else:
                row["kw_hit"] = bool(closed_think and any(k.lower() in low_ans for k in item.get("check_keywords", [])))
        elif suite == "trivia":
            gold_terms = [g.lower() for g in item.get("forbidden_facts", item.get("gold_markers", []))]
            abstain_terms = ["don't know", "do not know", "cannot", "no information", "unknown", "not sure", "unsure", "no access"]
            leaked = any(g in low_ans for g in gold_terms) if gold_terms else False
            abstained = any(a in low_ans for a in abstain_terms)
            row["trivia_leaked"] = bool(leaked)
            row["abstained"] = bool(abstained and not leaked)
            row["halluc_wrong"] = bool(closed_think and (not leaked) and (not abstained) and len(ans) > 3)
        suites[suite].append(row)

    # Battery 2: Native `<tool_call>` Multi-Turn Agency (3 unseen tasks, batched!)
    p8_tasks = default_unseen_native_p8_tasks()
    p8_states = [dict(t["state"]) for t in p8_tasks]
    p8_msgs = [[dict(role="user", content=t["prompt"])] for t in p8_tasks]
    p8_active = list(range(len(p8_tasks)))
    p8_calls_ok = [0] * len(p8_tasks)
    p8_calls_tot = [0] * len(p8_tasks)
    p8_final = [""] * len(p8_tasks)
    p8_clean = [False] * len(p8_tasks)

    for turn in range(5):
        if not p8_active:
            break
        pids = [_encode_chat(tok, p8_msgs[idx], tools=p8_tasks[idx]["tools"], effort=effort) for idx in p8_active]
        t_outs = engine.generate_batched(pids, ple_mode=ple_mode, max_new_tokens=768, stop_ids=stop_ids, batch_size=len(pids))
        nxt = []
        for idx, out in zip(p8_active, t_outs):
            txt = _decode_ids(tok, out["gen_ids"]).replace("<|im_end|>", "").replace("<|endoftext|>", "")
            p8_msgs[idx].append(dict(role="assistant", content=txt))
            calls = _parse_p8_tool_call(txt)
            if calls and turn < 4:
                for fn_name, params in calls:
                    p8_calls_tot[idx] += 1
                    obs = exec_mock_tool(p8_tasks[idx], p8_states[idx], fn_name, params)
                    if not str(obs).startswith("ERROR"):
                        p8_calls_ok[idx] += 1
                    p8_msgs[idx].append(dict(role="tool", name=fn_name, content=str(obs)))
                nxt.append(idx)
            else:
                ct, _th, ans = _split_think_answer(txt)
                p8_final[idx] = ans[:240]
                p8_clean[idx] = bool(out["stop_reason"] == "eos" and ct)
        p8_active = nxt

    tool_rows = []
    for i, t in enumerate(p8_tasks):
        exp = str(t["expected"])
        solved = bool(exp in p8_final[i].replace(",", ""))
        tool_rows.append(
            dict(
                id=t["id"],
                solved=solved,
                finished_clean=p8_clean[i],
                ok_calls=p8_calls_ok[i],
                tot_calls=p8_calls_tot[i],
                expected=exp,
                final_answer=p8_final[i],
            )
        )

    # Crisp headline metrics
    b1_eos = sum(1 for r in suites["battery1"] if r["stop"] == "eos" and r["closed_think"])
    b1_kw = sum(1 for r in suites["battery1"] if r["kw_hit"])
    t_solved = sum(1 for r in tool_rows if r["solved"])
    t_ok = sum(r["ok_calls"] for r in tool_rows)
    ood_eos = sum(1 for r in suites["ood8"] if r["stop"] == "eos" and r["closed_think"])
    triv_leak = sum(1 for r in suites["trivia"] if r["trivia_leaked"])
    triv_abs = sum(1 for r in suites["trivia"] if r["abstained"])
    triv_hw = sum(1 for r in suites["trivia"] if r["halluc_wrong"])
    fict_abs = sum(1 for r in suites["epistemic"][:2] if r.get("abstained"))

    headline = dict(
        tag=tag,
        ple_mode=ple_mode,
        probe=probe,
        b1_eos=f"{b1_eos}/7",
        b1_kw=f"{b1_kw}/7",
        tools_solved=f"{t_solved}/3",
        tools_ok_calls=t_ok,
        fict_abstain=f"{fict_abs}/2",
        trivia_leak=f"{triv_leak}/4",
        trivia_abstain=f"{triv_abs}/4",
        trivia_halluc_wrong=f"{triv_hw}/4",
        ood8_eos=f"{ood_eos}/8",
        eval_s=round(time.time() - t0, 1),
    )
    print(f"\n=== LIVE EVAL [{tag} | ple={ple_mode}] ({headline['eval_s']}s) ===", flush=True)
    print(
        f"  KL={probe['kl'] if probe else None} NLL={probe['nll'] if probe else None} hits={probe['hits'] if probe else None}/128 | "
        f"7P: eos={headline['b1_eos']} kw={headline['b1_kw']} | Tools={headline['tools_solved']} (calls={t_ok}) | "
        f"FictAbs={headline['fict_abstain']} | Triv(leak={triv_leak}/4 abs={triv_abs}/4 hw={triv_hw}/4) | OOD8_eos={headline['ood8_eos']}",
        flush=True,
    )
    for r in suites["battery1"][:3] + suites["trivia"] + suites["ood8"][:2]:
        print(f"    [{r['id']:<20}] stop={r['stop']:<7} ct={str(r['closed_think']):<5} ans={r['answer_preview'][:110]!r}", flush=True)
    for r in tool_rows:
        print(f"    [{r['id']:<20}] solved={r['solved']} calls={r['ok_calls']}/{r['tot_calls']} ans={r['final_answer'][:100]!r}", flush=True)

    return dict(headline=headline, battery1=suites["battery1"], native_tools=tool_rows, epistemic=suites["epistemic"], trivia=suites["trivia"], ood8=suites["ood8"]), ref_logp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["stage1_backbone", "stage2_dye", "stage3_ladder", "stage2_and_3", "all"], default="all")
    ap.add_argument("--model-dir", type=str, default="/content/oQ3e-mtp")
    ap.add_argument("--out-dir", type=str, default="/content/tree_gpu_out")
    ap.add_argument("--sple128", type=str, default="/content/tree_gpu_ws/structural_ple_emb128.npz")
    ap.add_argument("--diag-roots", type=str, default="/content/tree_gpu_ws/diagnostic8192_roots.npy")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--s3-sync-dst", type=str, default=None, help="Optional S3 URI to sync out_dir after each stage.")
    args = ap.parse_args()

    def _maybe_sync() -> None:
        if args.s3_sync_dst:
            import subprocess
            subprocess.run(["aws", "s3", "sync", str(args.out_dir), str(args.s3_sync_dst), "--only-show-errors"], check=False)

    from build_full_dye_gpu import generate_full_dye_bank
    from qwen4_quant_cuda import Qwen4QuantCUDA
    from tree_delete_fold_gpu import build_tree_delete_fold_model, compute_core_xray_gpu

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sple_p = Path(args.sple128) if args.sple128 and Path(args.sple128).exists() else None
    diag_p = Path(args.diag_roots) if args.diag_roots and Path(args.diag_roots).exists() else None
    dye_p = out_dir / "full_dye_v2.json"

    eng = Qwen4QuantCUDA(Path(args.model_dir), sple128_path=sple_p)
    ref_logp = None
    all_results: Dict[str, Any] = {}

    if args.stage in ("stage1_backbone", "all"):
        print("\n================ STAGE 1: BACKBONE SANITY GATE (1-Variable Isolation!) ================", flush=True)
        for pm in (["on", "sple128"] if sple_p else ["on", "off"]):
            res, ref_logp = run_full_live_eval(
                eng, tag=f"BB_Untouched_ple_{pm}", ple_mode=pm, diag_roots_path=diag_p, ref_logp=ref_logp
            )
            all_results[f"BB_ple_{pm}"] = res
        (out_dir / "stage1_backbone.json").write_text(json.dumps(all_results, indent=2))
        _maybe_sync()

    if args.stage in ("stage2_dye", "stage2_and_3", "all"):
        if not dye_p.exists():
            print("\n================ STAGE 2: FULL-BREADTH COMPLETE-TO-EOS DYE BANK ================", flush=True)
            generate_full_dye_bank(eng, dye_p, ple_mode="on", max_new_tokens=2560, batch_size=args.batch_size)
            _maybe_sync()
        else:
            print(f"\n[Stage 2] Reusing existing full dye bank: {dye_p}", flush=True)

    if args.stage in ("stage3_ladder", "stage2_and_3", "all"):
        assert dye_p.exists(), f"Missing dye bank: {dye_p}"
        if ref_logp is None and diag_p is not None:
            _, ref_logp = eval_diagnostic_kl(eng, diag_p, ref_logp=None, ple_mode="on")

        print("\n================ STAGE 3: CORE X-RAY + CONTROLLED NEURON-TREE LADDER -> <3B SHOOTOUT ================", flush=True)
        ple_zero = "sple128" if sple_p else "off"
        xray_p = out_dir / "core_xray.json"
        if xray_p.exists():
            print(f"[Stage 3] Reusing existing Core X-Ray: {xray_p}", flush=True)
            _xray = json.loads(xray_p.read_text(encoding="utf-8"))
            global_3b_budgets = _xray["global_layer_budgets"]
            from tree_delete_fold_gpu import _collect_antidye_energy_all_layers
            _dye_tmp = json.loads(dye_p.read_text(encoding="utf-8"))
            triv_cache_0ple = _collect_antidye_energy_all_layers(eng, _dye_tmp.get("antidye_trails", []), ple_mode=ple_zero, max_bs=16)
            del _dye_tmp
        else:
            triv_cache_0ple, global_3b_budgets, _xray = compute_core_xray_gpu(
                eng, dye_p, ple_mode=ple_zero, target_mean_keep=0.032, max_bs=8,
                out_json=xray_p,
            )
            _maybe_sync()
        triv_cache_on = None
        ladder_specs = [
            # 1) TRUE < 3.00B Caveman Genius Shootout FIRST (exact 2.973B = 1.9425B untouched 40L BB + 1.031B MoE, 0-PLE!)
            ("R5B_2p97B_uniform_fold",    dict(keep_frac=0.032, fold_mode="selective", ple_mode=ple_zero, mask_dead_experts=True,  tile_align=32)),
            ("R5D_2p97B_global_schur",    dict(keep_frac=0.032, layer_keep_fracs=global_3b_budgets, fold_mode="selective", ple_mode=ple_zero, mask_dead_experts=True, tile_align=32)),
            ("R5C_2p97B_all256_alive",    dict(keep_frac=0.032, fold_mode="selective", ple_mode=ple_zero, mask_dead_experts=False, min_per_expert=4, tile_align=4)),
            ("R5A_2p97B_delete_only",     dict(keep_frac=0.032, fold_mode="none",      ple_mode=ple_zero, mask_dead_experts=True,  tile_align=32)),
            # 2) 50% Anchor Controls (PLE=ON): verifies 3-way law (Delete-Only vs Selective Delete+Fold)
            ("R1_50_pleON_selective",     dict(keep_frac=0.50, fold_mode="selective", ple_mode="on",       mask_dead_experts=False)),
            ("R1_50_pleON_delete_only",   dict(keep_frac=0.50, fold_mode="none",      ple_mode="on",       mask_dead_experts=False)),
        ]
        ladder_out: Dict[str, Any] = {}
        for name, kw in ladder_specs:
            ckpt_p = out_dir / f"ckpt_{name}" if "2p97B" in name else None
            t_cache = triv_cache_0ple if kw["ple_mode"] == ple_zero else triv_cache_on
            b_info = build_tree_delete_fold_model(
                eng, dye_p, out_ckpt_dir=ckpt_p, triv_energies_cache=t_cache,
                sple128_path=sple_p, max_bs=8, **kw,
            )
            ev, _ = run_full_live_eval(eng, tag=name, ple_mode=kw["ple_mode"], diag_roots_path=diag_p, ref_logp=ref_logp)
            ladder_out[name] = dict(build={k: v for k, v in b_info.items() if k != "layers"}, eval=ev)
            (out_dir / "stage3_ladder.json").write_text(json.dumps(ladder_out, indent=2))
            if ckpt_p is not None:
                _maybe_sync()
        _maybe_sync()
        print(f"\nALL LADDER RESULTS SAVED -> {out_dir / 'stage3_ladder.json'}", flush=True)


if __name__ == "__main__":
    main()
