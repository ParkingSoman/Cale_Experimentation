#!/usr/bin/env python3
"""Quick 30s diagnostic: why did Native Full 35B (PLE=OFF) score 50% on `p=1; q=0; print(p)`?

Tests 4 clean surface formats (same exact logic: Copy, NOT, SELECT) on BOTH
Native_Full35B AND Attention_Only_0MLP:
  A. `0/1` + 1-letter vars (`p`, `q`)
  B. `True/False` + 1-letter vars (`p`, `q`)
  C. `True/False` + word vars (`alpha`, `beta`)
  D. `0/1` + word vars (`alpha`, `beta`)
  E. `Yes/No` + 1-letter vars (`p`, `q` -> "Is p equal to 1? Reply Yes or No")
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
for _p in (str(THIS_DIR), str(LAB_DIR / "courier_blob_lab"), str(LAB_DIR / "local_mac_lab" / "pillar2_lab"), str(LAB_DIR / "unified_smooth_lab")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_phase1_attention_ceiling import run_condition_logits  # noqa: E402
from stream_qwen4_35b import Qwen435BStreamer  # noqa: E402


def build_diag_cases() -> List[Tuple[str, str, str, str, str]]:
    """Returns list of (format_tag, op_tag, prompt, gold_tok, foil_tok)."""
    cases: List[Tuple[str, str, str, str, str]] = []
    states = [(0, 0), (0, 1), (1, 0), (1, 1)]

    # Format A: 0/1 + p,q (original)
    for a, b in states:
        cases.append(("A_01_pq", "COPY", f"Trace this Python code and reply with only 0 or 1:\np = {a}\nq = {b}\nprint(p)", str(a), str(1 - a)))
        cases.append(("A_01_pq", "NOT", f"Trace this Python code and reply with only 0 or 1:\np = {a}\nq = {b}\np = 1 - p\nprint(p)", str(1 - a), str(a)))
        g_sel = b if a else 0
        cases.append(("A_01_pq", "SELECT", f"Trace this Python code and reply with only 0 or 1:\np = {a}\nq = {b}\np = q if p else 0\nprint(p)", str(g_sel), str(1 - g_sel)))

    # Format B: True/False + p,q
    tf = {0: "False", 1: "True"}
    for a, b in states:
        cases.append(("B_TF_pq", "COPY", f"Trace this Python code and reply with only True or False:\np = {tf[a]}\nq = {tf[b]}\nprint(p)", tf[a], tf[1 - a]))
        cases.append(("B_TF_pq", "NOT", f"Trace this Python code and reply with only True or False:\np = {tf[a]}\nq = {tf[b]}\np = not p\nprint(p)", tf[1 - a], tf[a]))
        g_sel = b if a else 0
        cases.append(("B_TF_pq", "SELECT", f"Trace this Python code and reply with only True or False:\np = {tf[a]}\nq = {tf[b]}\np = q if p else False\nprint(p)", tf[g_sel], tf[1 - g_sel]))

    # Format C: True/False + alpha, beta
    for a, b in states:
        cases.append(("C_TF_words", "COPY", f"Trace this Python code and reply with only True or False:\nalpha = {tf[a]}\nbeta = {tf[b]}\nprint(alpha)", tf[a], tf[1 - a]))
        cases.append(("C_TF_words", "NOT", f"Trace this Python code and reply with only True or False:\nalpha = {tf[a]}\nbeta = {tf[b]}\nalpha = not alpha\nprint(alpha)", tf[1 - a], tf[a]))
        g_sel = b if a else 0
        cases.append(("C_TF_words", "SELECT", f"Trace this Python code and reply with only True or False:\nalpha = {tf[a]}\nbeta = {tf[b]}\nalpha = beta if alpha else False\nprint(alpha)", tf[g_sel], tf[1 - g_sel]))

    # Format D: 0/1 + alpha, beta
    for a, b in states:
        cases.append(("D_01_words", "COPY", f"Trace this Python code and reply with only 0 or 1:\nalpha = {a}\nbeta = {b}\nprint(alpha)", str(a), str(1 - a)))
        cases.append(("D_01_words", "NOT", f"Trace this Python code and reply with only 0 or 1:\nalpha = {a}\nbeta = {b}\nalpha = 1 - alpha\nprint(alpha)", str(1 - a), str(a)))
        g_sel = b if a else 0
        cases.append(("D_01_words", "SELECT", f"Trace this Python code and reply with only 0 or 1:\nalpha = {a}\nbeta = {b}\nalpha = beta if alpha else 0\nprint(alpha)", str(g_sel), str(1 - g_sel)))

    return cases


def main() -> None:
    eng = Qwen435BStreamer()
    for w in ("0", "1", "True", "False", "Yes", "No"):
        ids = eng.tok.encode(w, add_special_tokens=False)
        print(f"  tok({w!r:7s}) -> {ids}", flush=True)

    cases = build_diag_cases()
    seqs = [eng.encode_prompt(c[2]) for c in cases]
    print(f"[Diag] Running {len(cases)} prompts across Attention_Only_0MLP & Native_Full35B...", flush=True)

    lg_attn = run_condition_logits(eng, seqs, use_attn=True, use_shared=False, use_moe=False, tag="Diag_AttnOnly")
    lg_full = run_condition_logits(eng, seqs, use_attn=True, use_shared=True, use_moe=True, tag="Diag_Full35B")

    for name, lg in (("Attention_Only_0MLP", lg_attn), ("Native_Full35B", lg_full)):
        print(f"\n=== {name} ===", flush=True)
        for fmt in ("A_01_pq", "B_TF_pq", "C_TF_words", "D_01_words"):
            row_parts = []
            for op in ("COPY", "NOT", "SELECT"):
                idxs = [i for i, c in enumerate(cases) if c[0] == fmt and c[1] == op]
                ok, pos_sc, neg_sc = [], [], []
                for i in idxs:
                    _, _, _, g, f = cases[i]
                    gid, fid = eng.token_id_for_word(g), eng.token_id_for_word(f)
                    m = float(lg[i, gid]) - float(lg[i, fid])
                    ok.append(m > 0.0)
                    # Canonical score for '1'/'True' minus '0'/'False'
                    p_tok = "1" if g in ("0", "1") else "True"
                    n_tok = "0" if g in ("0", "1") else "False"
                    sc = float(lg[i, eng.token_id_for_word(p_tok)]) - float(lg[i, eng.token_id_for_word(n_tok)])
                    (pos_sc if g == p_tok else neg_sc).append(sc)
                pairs = len(pos_sc) * len(neg_sc)
                auroc = sum((1.0 if p > n else (0.5 if p == n else 0.0)) for p in pos_sc for n in neg_sc) / max(1, pairs)
                row_parts.append(f"{op}: acc={np.mean(ok):.2f} auc={auroc:.2f}")
            print(f"  {fmt:12s} | " + " | ".join(row_parts), flush=True)
        # Print actual top-1 decoded token on A_01_pq COPY and C_TF_words COPY
        for fmt in ("A_01_pq", "C_TF_words"):
            idxs = [i for i, c in enumerate(cases) if c[0] == fmt and c[1] == "COPY"]
            preds = [f"gold={cases[i][3]} top1={eng.tok.decode([int(np.argmax(lg[i]))])!r}" for i in idxs]
            print(f"  [{fmt} COPY top1] " + ", ".join(preds), flush=True)


if __name__ == "__main__":
    main()
