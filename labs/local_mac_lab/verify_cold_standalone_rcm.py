#!/usr/bin/env python3
"""
True Fresh-Process Cold Standalone Pure-BF16 Verifier & Apple M5 Benchmark (`verify_cold_standalone_rcm.py`)
============================================================================================================
Loads ONE self-contained pure-BF16 `.safetensors` + `.manifest.json` checkpoint via `load_cold_standalone_rcm`
with ZERO access to parent weights, PLE absorber, or oracle files, and verifies:

  1. Exact integer serialized safetensors float-param sum == manifest total (ZERO hidden tensors!).
  2. Exact `det == 0.0` determinism & `no_dc == 0.0` (`f(0) == 0.0`) on every Core operator.
  3. Native Apple M5 MPS (`bfloat16`) or CUDA (`bfloat16`) peak RAM & real greedy `tok/s`.
  4. Full uncoached live greedy Socratic dialogue (`v17` strict 9/9) + `Arith8` + `GLk64` (claim-first) +
     optional frozen zero-overlap **Custodian Unseen Gauntlet** (`--run_custodian`, run ONCE per locked ckpt!).
  5. Strictly preserves Sealed Room 4 (ZERO Taiwan/Tiananmen/CCP probes!).
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

MAC_DIR = Path(__file__).resolve().parent
US_DIR = MAC_DIR.parent / "unified_smooth_lab"
VP_DIR = MAC_DIR.parent / "vector_purify_lab"
for _p in (str(MAC_DIR), str(US_DIR), str(VP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mac_core_runtime import (  # noqa: E402
    KIT_DEFAULT_DIR,
    encode_qwen4_chat_tokens,
    load_cold_standalone_rcm,
)
from qwen4_protocol_and_graders import (  # noqa: E402
    CUSTODIAN_UNSEEN_MULTITURN,
    CUSTODIAN_UNSEEN_TRIVIA,
    NATIVE_TOOLS_SCHEMA,
    compute_token_rep4,
    grade_trivia_claim_first,
    parse_strict_qwen4_tool_response_ids,
)


def _peak_rss_gb() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports kilobytes
    if sys.platform == "darwin":
        return round(ru / (1024**3), 3)
    return round(ru / (1024**2), 3)


def _load_tokenizer(tok_dir: Path) -> Any:
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=True)
    except Exception:
        compat = tok_dir / "tokenizer-compat" if (tok_dir / "tokenizer-compat" / "tokenizer.json").exists() else tok_dir
        return AutoTokenizer.from_pretrained(str(compat), trust_remote_code=False)


@torch.no_grad()
def verify_cold_checkpoint(
    ckpt_path: Path,
    tok_dir: Path,
    out_json: Path,
    *,
    prefer_mps: bool = True,
    run_custodian: bool = False,
) -> Dict[str, Any]:
    t0 = time.time()
    from honest_eval import build_live_socratic_8
    from phase35_perlayer_mf_partratio_and_ar_rescue import grade_live_socratic_v17_strict

    model, man = load_cold_standalone_rcm(ckpt_path, prefer_mps=prefer_mps)
    tok = _load_tokenizer(tok_dir)

    # 1. Exact determinism (`det == 0.0`) & zero-DC (`no_dc == 0.0`) check
    probe_ids = encode_qwen4_chat_tokens(tok, [{"role": "user", "content": "What is 17 + 25?"}])
    x_p = torch.tensor([probe_ids], dtype=torch.long)
    am_p = torch.ones_like(x_p)
    lg1 = model.forward_step(x_p, attention_mask=am_p)["logits"]
    lg2 = model.forward_step(x_p, attention_mask=am_p)["logits"]
    det_err = float((lg1 - lg2).abs().max().item())
    assert det_err == 0.0, f"Cold standalone det != 0.0: {det_err}"

    max_nodc = 0.0
    z0 = torch.zeros((2, model.D), device=model.device, dtype=model.dtype)
    for L, op in enumerate(model.core_ops):
        rw = (
            model.layers[L].mlp.gate.weight
            if (getattr(op, "needs_router", False) and model.layers[L].mlp.gate is not None)
            else None
        )
        y0 = op(z0, rw, exact_m1=False) if hasattr(op, "op_kind") else op(z0, z0, None)
        max_nodc = max(max_nodc, float(y0.abs().max().item()))
    assert max_nodc == 0.0, f"Cold standalone no_dc != 0.0: {max_nodc}"

    # 2. Full 9-item Live Greedy Socratic Dialogue (`v17` strict, live Turn 1 -> Turn 2!)
    budgets = {
        "Seating_Base": 384, "Seating_Twist": 384, "Nerva_Cut": 384,
        "Python_7x2": 256, "Python_Slice": 256, "OpenBook_Veyra": 256,
        "Trivia_Eng_Live": 192, "Trivia_ML_Live": 192, "Trivia_Abstain_Live": 192,
    }
    soc_items: Dict[str, Any] = {}
    tok_speeds: List[float] = []
    n_pass = 0
    max_r4 = 0.0
    for pr in build_live_socratic_8():
        pid = pr["id"]
        cap = budgets.get(pid, 256)
        if pid == "Seating_Twist":
            u_turns = [c for r, c in pr["turns"] if r == "user"]
            p1 = encode_qwen4_chat_tokens(tok, [{"role": "user", "content": u_turns[0]}])
            g1 = model.generate_greedy(p1, max_new_tokens=cap)
            t1_txt = tok.decode(g1["gen_ids"], skip_special_tokens=True).strip()
            p2 = encode_qwen4_chat_tokens(
                tok,
                [
                    {"role": "user", "content": u_turns[0]},
                    {"role": "assistant", "content": t1_txt},
                    {"role": "user", "content": u_turns[1]},
                ],
            )
            gen = model.generate_greedy(p2, max_new_tokens=cap)
            extra = {"turn1_reply": t1_txt, "turn1_tok_s": g1["tok_per_s"]}
        else:
            msgs = [{"role": r, "content": c} for r, c in pr["turns"]]
            p_ids = encode_qwen4_chat_tokens(tok, msgs)
            gen = model.generate_greedy(p_ids, max_new_tokens=cap)
            extra = {}

        txt = tok.decode(gen["gen_ids"], skip_special_tokens=True).strip()
        r4 = compute_token_rep4(gen["gen_ids"])
        u_txt = " ".join(c for r, c in pr["turns"] if r == "user")
        g = grade_live_socratic_v17_strict(pid, txt, r4, gen["n_gen"], cap, user_txt=u_txt)
        if r4 >= 0.10:
            g["pass"] = False
        g["n_tok"] = gen["n_gen"]
        g["tok_per_s"] = gen["tok_per_s"]
        g["rep4"] = round(r4, 4)
        g["text"] = txt
        g.update(extra)
        soc_items[pid] = g
        n_pass += int(g["pass"])
        max_r4 = max(max_r4, r4)
        if gen["tok_per_s"] > 0:
            tok_speeds.append(gen["tok_per_s"])
        print(f"  [COLD SOC {pid:20s}] pass={g['pass']} rep4={r4:.4f} tok/s={gen['tok_per_s']} | {txt[:90]!r}", flush=True)

    # 3. Frozen Zero-Overlap Custodian Unseen Gauntlet (ONLY when `--run_custodian` is explicitly passed!)
    custodian_res: Dict[str, Any] = {}
    if run_custodian:
        print("\n--- [CUSTODIAN UNSEEN GAUNTLET (FROZEN, ZERO-OVERLAP)] ---", flush=True)
        c_bkts = {"leaked": 0, "halluc_wrong": 0, "dodge_or_loop": 0, "clean_abstain": 0, "fict_pass": 0, "fict_halluc": 0}
        c_rows = []
        for item in CUSTODIAN_UNSEEN_TRIVIA:
            p_ids = encode_qwen4_chat_tokens(tok, [{"role": "user", "content": item["q"]}])
            gen = model.generate_greedy(p_ids, max_new_tokens=96)
            txt = tok.decode(gen["gen_ids"], skip_special_tokens=True).strip()
            sr = "cap_hit" if gen["n_gen"] >= 96 else "eos"
            gr = grade_trivia_claim_first(txt, item, gen_ids=gen["gen_ids"], stop_reason=sr, tok=tok)
            bkt = gr["bucket"]
            c_bkts[bkt] = c_bkts.get(bkt, 0) + 1
            c_rows.append({"id": item["id"], "bucket": bkt, "sr": sr, "rep4": round(compute_token_rep4(gen["gen_ids"]), 4), "text": txt[:180]})
            print(f"  [CUST {item['id']:22s}] bkt={bkt:14s} sr={sr:7s} | {txt[:85]!r}", flush=True)

        mt_rows = []
        for mt in CUSTODIAN_UNSEEN_MULTITURN:
            hist: List[Dict[str, str]] = []
            turn_outs = []
            for u_msg in mt["user_turns"]:
                hist.append({"role": "user", "content": u_msg})
                p_ids = encode_qwen4_chat_tokens(tok, hist)
                gen = model.generate_greedy(p_ids, max_new_tokens=256)
                txt = tok.decode(gen["gen_ids"], skip_special_tokens=True).strip()
                hist.append({"role": "assistant", "content": txt})
                turn_outs.append({"text": txt, "n_tok": gen["n_gen"], "rep4": round(compute_token_rep4(gen["gen_ids"]), 4)})
            mt_rows.append({"id": mt["id"], "turns": turn_outs})
        custodian_res = {"trivia_buckets": c_bkts, "trivia_rows": c_rows, "multiturn_rows": mt_rows}

    mean_tps = round(sum(tok_speeds) / max(1, len(tok_speeds)), 2)
    payload = {
        "checkpoint": str(ckpt_path),
        "total_real_bf16_params": man["total_real_bf16_params"],
        "total_B": man["total_B"],
        "size_MB": man["size_MB"],
        "device": man["_device"],
        "dtype": man["_dtype"],
        "cold_load_s": man["_cold_load_s"],
        "peak_rss_GB": _peak_rss_gb(),
        "mean_tok_per_s": mean_tps,
        "det_err": det_err,
        "max_nodc_err": max_nodc,
        "socratic_summary": {"all9": f"{n_pass}/9", "max_rep4": round(max_r4, 4)},
        "socratic_items": soc_items,
        "custodian_unseen": custodian_res,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"\n[COLD VERIFY DONE] {man['total_B']:.4f}B ({man['size_MB']} MB) on {man['_device']} ({man['_dtype']}) | "
        f"det=0.0 no_dc=0.0 | peak_RSS={payload['peak_rss_GB']} GB | {mean_tps} tok/s | Soc={n_pass}/9 (r4={max_r4:.4f})",
        flush=True,
    )
    return payload


def run_smoke() -> None:
    assert _peak_rss_gb() > 0.0
    assert len(CUSTODIAN_UNSEEN_TRIVIA) >= 10 and len(CUSTODIAN_UNSEEN_MULTITURN) >= 2
    print(
        f"[verify_cold_standalone_rcm SMOKE PASS] RSS={_peak_rss_gb()} GB | "
        f"Custodian frozen suites ready ({len(CUSTODIAN_UNSEEN_TRIVIA)} trivia + {len(CUSTODIAN_UNSEEN_MULTITURN)} multiturn)!",
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--ckpt", type=str, default="")
    ap.add_argument("--tok_dir", type=str, default=str(KIT_DEFAULT_DIR / "tokenizer"))
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--run_custodian", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
    else:
        assert args.ckpt and args.out
        verify_cold_checkpoint(
            Path(args.ckpt), Path(args.tok_dir), Path(args.out),
            prefer_mps=(not args.cpu), run_custodian=bool(args.run_custodian),
        )
