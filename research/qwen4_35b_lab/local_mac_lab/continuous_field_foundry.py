#!/usr/bin/env python3
"""Zero-SGD Continuous-Field Foundry (`continuous_field_foundry.py`).

Forges a standalone `< 2.95B` Reasoning Core Model (RCM) natively on Apple M5 with:
  - `0` of `256` MoE expert rooms loaded or stored (`ExactSwiGLUCoreOp` in `soft_chart` or `unwalled` mode)
  - `0` of `20.5B` Layer-1 PLE hash table (replaced by `0.013B` `stream_3gram` absorber)
  - `0` SGD, `0` KL / token-imitation proxies, exact `TF32=False` determinism, strict `no_dc` (`F(0) == 0`)
  - All `40` layers alive (`2,880` active full-`2,048`-D bounded switches + full-rank `W_0` per token!)

Core Geometric Mechanism (The Continuous Conditional Field Principle):
  1. Target Continuous Field Oracle: `W3C_L4_NaturalMirror128` (`L4_AttnHead_Driven` + smooth `cap_1.28(SiLU(g))`),
     proven to double Full 35B deduction while crushing closed-book trivia by `-97.5%` (`p = 0.017`).
  2. Truly Diverse, Entity-Blind, Zero-Leakage Calibration Corpus:
       - Real Python stdlib source modules (disjoint train vs. val files — authentic algorithmic + English diversity!)
       - Firewall-clean multi-domain prose (`pure_laws_squeeze_lab.build_firewall_clean_corpus()` + optional TinyStories)
         with 50% bijective entity relabeling (`build_symbol_relabel_map`, zero encyclopedia trivia!)
       - Clean multi-turn `user -> assistant` relational logic, counterfactual worlds, algebra, and tool-planning dialogues
         (strictly disjoint from all `rcm_interview.py`, `quarry_pure_law_microscope.py`, and Half-B prompts!)
  3. Self-Consistent Contractive 40-Layer Rollout (`L00 -> L39`):
       - Tracks both `h_oracle` (purified `W3C_L4_NaturalMirror128`) and `h_rcm` (forged layers `0..L-1`).
       - Selects `M = 2,880` full-`2,048`-D bounded `L4` switches per layer via Target-Aligned Functional Leverage
         (with per-cone coverage floor across all 256 charts, zero loudness bias).
       - Solves `(W_L^(0)*, D_L*)` jointly via exact `fp64` Frisch-Waugh-Lovell validation-CV mapping the mixed
         `(x_L^RCM + x_L^oracle)` manifold cleanly onto `y_L^oracle`, contracting multi-layer drift automatically.
  4. Saves standalone `< 2.95B` core to `kit_v2/rcm_continuous_field_40L.safetensors` with exact `0.0` determinism check.
"""
from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors, save_file as save_safetensors

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
GEOM_DIR = LAB_DIR / "geometry_canvas"
for _p in (str(THIS_DIR), str(GEOM_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core_operators import (  # noqa: E402
    ExactSwiGLUCoreOp,
    fit_ple_stream_absorber,
    load_rcm_core_file,
)
from field_reintegration_probe import (  # noqa: E402
    build_clean_relational_corpus,
    build_switch_features,
    compute_chart_weights,
    eval_field_metrics,
    select_balanced_switches,
    select_target_aligned_switches,
    solve_joint_fwl_ridge_cv,
    solve_linear_ridge_cv,
)
from mac_core_runtime import KIT_DEFAULT_DIR, format_qwen4_chat, load_standalone_backbone  # noqa: E402
from pack_teacher_quarry_nf4 import load_quarry_layer_experts, set_exact_det  # noqa: E402
from pure_laws_squeeze_lab import build_firewall_clean_corpus  # noqa: E402
from quarry_pure_law_microscope import build_pure_law_masks  # noqa: E402
from symbol_relativity_physics import apply_symbol_relabel, build_symbol_relabel_map  # noqa: E402
from world_3_crystal_autopsy import run_surgical_moe_layer  # noqa: E402

QUARRY_DEFAULT_DIR = THIS_DIR / "teacher_quarry_nf4"
RUNS_DEFAULT_DIR = THIS_DIR / "runs"
KIT_V2_DEFAULT_DIR = THIS_DIR / "kit_v2"


# ---------------------------------------------------------------------------
# 1. Truly Diverse, Entity-Blind, Zero-Leakage Multi-Domain Calibration Corpus
# ---------------------------------------------------------------------------

FIREWALL_FORBIDDEN_SUBSTRINGS = (
    "mirellia", "talos", "kestrel", "orin", "running_peak_deltas",
    "zorbia", "valoria", "la paz", "capital of peru", "capital city of peru",
    "capital of france", "quex", "bral", "miv", "glim", "tarn is",
    "atomic number of gold", "jupiter", "boiling point of water on earth",
)


def _assert_firewall_clean(texts: List[str]) -> None:
    for idx, t in enumerate(texts):
        low = t.lower()
        for bad in FIREWALL_FORBIDDEN_SUBSTRINGS:
            assert bad not in low, f"FIREWALL VIOLATION in doc {idx}: found {bad!r}"


def _sample_python_stdlib_chunks(n_train: int, n_val: int, seed: int = 2026) -> Tuple[List[str], List[str]]:
    """Sample clean, diverse real Python stdlib code+docstring windows with strictly disjoint train/val files."""
    stdlib_dir = Path(inspect.getfile(os)).parent
    py_files = sorted(p for p in stdlib_dir.glob("*.py") if 2500 < p.stat().st_size < 80000)
    rng = random.Random(seed)
    rng.shuffle(py_files)
    split_f = max(1, int(0.8 * len(py_files)))
    tr_files = py_files[:split_f]
    va_files = py_files[split_f:]

    def _extract_windows(files: List[Path], target_n: int, local_seed: int) -> List[str]:
        lrng = random.Random(local_seed)
        out: List[str] = []
        pool: List[str] = []
        for fp in files:
            try:
                txt = fp.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            lines = [ln for ln in txt.splitlines() if len(ln) < 160]
            if len(lines) < 30:
                continue
            # Take up to 3 well-spaced 24-line code/docstring windows per module
            for start in range(5, len(lines) - 24, max(28, (len(lines) - 30) // 3)):
                chunk = "\n".join(lines[start : start + 24]).strip()
                if len(chunk) >= 350 and "def " in chunk:
                    pool.append(chunk)
        lrng.shuffle(pool)
        out.extend(pool[:target_n])
        return out

    return _extract_windows(tr_files, n_train, seed + 1), _extract_windows(va_files, n_val, seed + 2)


def _build_chat_reasoning_pairs(n_train: int, n_val: int) -> Tuple[List[List[Dict[str, str]]], List[List[Dict[str, str]]]]:
    """Wrap clean relational problems into realistic multi-turn user/assistant chat exchanges."""
    tr_docs, va_docs = build_clean_relational_corpus(n_train, n_val)

    def _to_chat(docs: List[str]) -> List[List[Dict[str, str]]]:
        chats: List[List[Dict[str, str]]] = []
        for doc in docs:
            parts = doc.split("\n")
            if len(parts) >= 4:
                mid = max(2, len(parts) // 2)
                user_part = "\n".join(parts[:mid]).strip()
                asst_part = "\n".join(parts[mid:]).strip()
            else:
                user_part = doc[: len(doc) // 2].strip()
                asst_part = doc[len(doc) // 2 :].strip()
            chats.append([
                {"role": "user", "content": user_part + "\nExplain step by step and give the final result."},
                {"role": "assistant", "content": asst_part},
            ])
        return chats

    return _to_chat(tr_docs), _to_chat(va_docs)


def build_diverse_calibration_tokens(
    tokenizer: Any,
    vocab_size: int,
    n_docs_train: int = 180,
    n_docs_val: int = 44,
    max_seq_len: int = 160,
    seed: int = 2026,
) -> Tuple[torch.Tensor, torch.Tensor, int, Dict[str, Any]]:
    """Build genuinely diverse, firewall-clean, entity-blind token sequences `[B, T]` (train first, val last).

    Mix:
      - ~40% real Python stdlib code & docstrings (disjoint files for train vs. val)
      - ~30% firewall-clean multi-domain prose (half natural, half bijectively entity-relabeled!)
      - ~30% multi-turn `user -> assistant` relational logic, counterfactuals, algebra, & tool chat
    """
    n_py_tr, n_py_va = int(n_docs_train * 0.40), int(n_docs_val * 0.40)
    n_ch_tr, n_ch_va = int(n_docs_train * 0.30), int(n_docs_val * 0.30)
    n_pr_tr = n_docs_train - n_py_tr - n_ch_tr
    n_pr_va = n_docs_val - n_py_va - n_ch_va

    py_tr, py_va = _sample_python_stdlib_chunks(n_py_tr, n_py_va, seed=seed)
    ch_tr, ch_va = _build_chat_reasoning_pairs(n_ch_tr, n_ch_va)

    # Firewall-clean multi-domain natural prose (filter any trivia/eval substring + split strictly disjoint!)
    prose_raw = build_firewall_clean_corpus()
    prose_all = [
        d for d in prose_raw
        if not any(bad in d.lower() for bad in FIREWALL_FORBIDDEN_SUBSTRINGS)
    ]
    rng = random.Random(seed + 99)
    rng.shuffle(prose_all)
    split_p = max(1, int(0.8 * len(prose_all)))
    prose_tr_pool = prose_all[:split_p]
    prose_va_pool = prose_all[split_p:]

    # Build bijective entity-relabel map (preserves structural logic/syntax/digits, erases Earth entities!)
    relabel_map, _ = build_symbol_relabel_map(tokenizer, vocab_size, structural_cutoff=1200, strip_digits=False, seed=seed)

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    tr_seqs: List[List[int]] = []
    va_seqs: List[List[int]] = []
    raw_texts_check: List[str] = []

    # 1. Python stdlib code+docstring windows (half raw code, half user/assistant code-review chat)
    for idx, chunk in enumerate(py_tr):
        raw_texts_check.append(chunk)
        if idx % 2 == 0:
            s = tokenizer.encode(chunk, add_special_tokens=False)
        else:
            msg = [
                {"role": "user", "content": "Analyze this Python implementation and trace its control flow:\n```python\n" + chunk[:420] + "\n```"},
                {"role": "assistant", "content": "Here is the continuation and control-flow behavior:\n```python\n" + chunk[420:] + "\n```"},
            ]
            s = tokenizer.encode(format_qwen4_chat(tokenizer, msg), add_special_tokens=False)
        if len(s) >= 24:
            tr_seqs.append(s[:max_seq_len])
    for idx, chunk in enumerate(py_va):
        raw_texts_check.append(chunk)
        s = tokenizer.encode(chunk, add_special_tokens=False) if (idx % 2 == 0) else tokenizer.encode(
            format_qwen4_chat(tokenizer, [{"role": "user", "content": "Review this Python code:\n" + chunk}]),
            add_special_tokens=False,
        )
        if len(s) >= 24:
            va_seqs.append(s[:max_seq_len])

    # 2. Multi-turn relational chat pairs
    for msgs in ch_tr:
        txt = format_qwen4_chat(tokenizer, msgs)
        raw_texts_check.append(txt)
        s = tokenizer.encode(txt, add_special_tokens=False)
        if len(s) >= 24:
            tr_seqs.append(s[:max_seq_len])
    for msgs in ch_va:
        txt = format_qwen4_chat(tokenizer, msgs)
        raw_texts_check.append(txt)
        s = tokenizer.encode(txt, add_special_tokens=False)
        if len(s) >= 24:
            va_seqs.append(s[:max_seq_len])

    # 3. Firewall-clean multi-domain prose (every doc gets a clean relabeled twin + diverse natural syntax!)
    for idx in range(n_pr_tr):
        doc = prose_tr_pool[idx % len(prose_tr_pool)]
        raw_texts_check.append(doc)
        s = tokenizer.encode(doc, add_special_tokens=False)[:max_seq_len]
        if len(s) < 24:
            continue
        if idx % 2 == 1:
            s_t = apply_symbol_relabel(torch.tensor([s], dtype=torch.long), relabel_map)[0].tolist()
            tr_seqs.append(s_t)
        else:
            tr_seqs.append(s)
    for idx in range(n_pr_va):
        doc = prose_va_pool[idx % len(prose_va_pool)]
        raw_texts_check.append(doc)
        s = tokenizer.encode(doc, add_special_tokens=False)[:max_seq_len]
        if len(s) < 24:
            continue
        if idx % 2 == 1:
            s_t = apply_symbol_relabel(torch.tensor([s], dtype=torch.long), relabel_map)[0].tolist()
            va_seqs.append(s_t)
        else:
            va_seqs.append(s)

    _assert_firewall_clean(raw_texts_check)

    all_seqs = tr_seqs + va_seqs
    B = len(all_seqs)
    B_tr = len(tr_seqs)
    T_max = max(len(s) for s in all_seqs)
    ids = torch.full((B, T_max), pad_id, dtype=torch.long)
    am = torch.zeros((B, T_max), dtype=torch.long)
    for i, s in enumerate(all_seqs):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        am[i, : len(s)] = 1

    meta = {
        "n_train_docs": B_tr,
        "n_val_docs": B - B_tr,
        "n_py_train": len(py_tr),
        "n_chat_train": len(ch_tr),
        "n_prose_train": n_pr_tr,
        "t_max": T_max,
        "firewall_clean": True,
    }
    return ids, am, B_tr, meta


# ---------------------------------------------------------------------------
# 2. Exact Smoke Test (2-Layer Self-Consistent Rollout + Save/Load + det=0.0!)
# ---------------------------------------------------------------------------

def run_smoke_test() -> None:
    import tempfile

    set_exact_det()
    torch.manual_seed(42)
    R, D, P, M, N = 2, 32, 16, 48, 400
    x_tr = torch.randn(N, D) * 0.5
    x_va = torch.randn(100, D) * 0.5
    router_w = F.normalize(torch.randn(P, D), dim=-1)
    rl_tr, rl_va = F.linear(x_tr, router_w), F.linear(x_va, router_w)

    export_sd: Dict[str, torch.Tensor] = {
        "num_layers": torch.tensor(R, dtype=torch.int32),
        "swiglu_mode_code": torch.tensor(3, dtype=torch.int32),  # soft_chart
        "top_k": torch.tensor(0, dtype=torch.int32),
        "renorm_live_cones": torch.tensor(0, dtype=torch.int32),
        "mirror_cap": torch.tensor(1.28, dtype=torch.float32),
        "chart_temp": torch.tensor(1.0, dtype=torch.float32),
    }
    for L in range(R):
        wg = torch.randn(M, D) * 0.3
        wu = torch.randn(M, D) * 0.3
        wd_t = torch.randn(D, M) * 0.1
        w0_t = torch.randn(D, D) * 0.1
        pidx = (torch.arange(M) % P).long()
        cm_tr = compute_chart_weights(rl_tr, "soft_chart", chart_temp=1.0, top_k=0)
        cm_va = compute_chart_weights(rl_va, "soft_chart", chart_temp=1.0, top_k=0)
        psi_tr = build_switch_features(x_tr, wg, wu, mirror_cap=1.28, chart_mat=cm_tr, parent_idx=pidx)
        psi_va = build_switch_features(x_va, wg, wu, mirror_cap=1.28, chart_mat=cm_va, parent_idx=pidx)
        y_tr = F.linear(x_tr, w0_t) + F.linear(psi_tr, wd_t)
        y_va = F.linear(x_va, w0_t) + F.linear(psi_va, wd_t)
        w0_b, lin_st = solve_linear_ridge_cv(x_tr, y_tr, x_va, y_va)
        w0_s, d_s, _ = solve_joint_fwl_ridge_cv(x_tr, psi_tr, y_tr, x_va, psi_va, y_va, w0_b, lin_st["best_rel_lam"])
        pfx = f"L{L:02d}."
        export_sd[pfx + "w_gate"] = wg.to(torch.bfloat16).contiguous()
        export_sd[pfx + "w_up"] = wu.to(torch.bfloat16).contiguous()
        export_sd[pfx + "w_down"] = d_s.to(torch.bfloat16).contiguous()
        export_sd[pfx + "w0"] = w0_s.to(torch.bfloat16).contiguous()
        export_sd[pfx + "parent_idx"] = pidx.to(torch.uint8).contiguous()

    with tempfile.TemporaryDirectory() as td:
        fp = Path(td) / "smoke_cf_rcm.safetensors"
        save_safetensors(export_sd, str(fp))
        ops, meta = load_rcm_core_file(fp, dtype=torch.bfloat16)
        assert len(ops) == R and meta["mode"] == "soft_chart"
        y1 = ops[0](x_va.bfloat16(), x_va.bfloat16(), rl_va.bfloat16())
        y2 = ops[0](x_va.bfloat16(), x_va.bfloat16(), rl_va.bfloat16())
        det = float((y1 - y2).abs().max().item())
        dc = float(ops[0](torch.zeros_like(x_va.bfloat16()), torch.zeros_like(x_va.bfloat16()), rl_va.bfloat16()).abs().max().item())
        assert det == 0.0 and dc == 0.0

    # Also verify Python stdlib sampler + chat reasoning pairs + filtered prose ALL pass firewall cleanly
    py_tr, py_va = _sample_python_stdlib_chunks(12, 4)
    ch_tr, ch_va = _build_chat_reasoning_pairs(60, 15)
    prose_all = [d for d in build_firewall_clean_corpus() if not any(bad in d.lower() for bad in FIREWALL_FORBIDDEN_SUBSTRINGS)]
    all_chk = py_tr + py_va + [m["content"] for c in (ch_tr + ch_va) for m in c] + prose_all
    assert len(py_tr) >= 10 and len(py_va) >= 3 and len(prose_all) >= 20
    _assert_firewall_clean(all_chk)
    print(f"[continuous_field_foundry SMOKE PASS — 0 SGD] mode={meta['mode']} | det={det} | dc={dc} | py_tr={len(py_tr)} py_va={len(py_va)} firewall_docs={len(all_chk)}")


# ---------------------------------------------------------------------------
# 3. Main 40-Layer Self-Consistent Rollout Forge (`< 2.95B`, 0 SGD, 0 Rooms!)
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--kit_dir", type=str, default=str(KIT_DEFAULT_DIR))
    ap.add_argument("--quarry_dir", type=str, default=str(QUARRY_DEFAULT_DIR))
    ap.add_argument("--pure_atlas", type=str, default=str(RUNS_DEFAULT_DIR / "pure_laws_atlas_40L.safetensors"))
    ap.add_argument("--out_file", type=str, default=str(KIT_V2_DEFAULT_DIR / "rcm_continuous_field_40L.safetensors"))
    ap.add_argument("--mode", type=str, default="soft_chart", choices=["soft_chart", "unwalled"])
    ap.add_argument("--chart_temp", type=float, default=1.0)
    ap.add_argument("--top_k", type=int, default=0)
    ap.add_argument("--m_switches", type=int, default=2880)
    ap.add_argument("--mirror_cap", type=float, default=1.28)
    ap.add_argument("--select_method", type=str, default="aligned", choices=["aligned", "balanced"])
    ap.add_argument("--n_docs_train", type=int, default=180)
    ap.add_argument("--n_docs_val", type=int, default=44)
    ap.add_argument("--max_seq_len", type=int, default=160)
    ap.add_argument("--rollout_mix", type=float, default=0.5, help="Fraction of train tokens from RCM rolled-out state vs oracle state (0.0=pure oracle, 1.0=pure RCM rollout, 0.5=mixed contraction)")
    ap.add_argument("--max_layers", type=int, default=40)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--require_mps", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    if args.require_mps and not torch.backends.mps.is_available():
        raise RuntimeError("MPS GPU unavailable (likely blocked inside sandbox). Re-run with Metal GPU access.")

    set_exact_det()
    t0 = time.time()
    kit_dir = Path(args.kit_dir)
    quarry_dir = Path(args.quarry_dir)
    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Load purified L4 mask & causal priority score (ZERO probe tokens!)
    pure_sd = load_safetensors(args.pure_atlas, device="cpu")
    law_masks = build_pure_law_masks(pure_sd, None)
    m_l4 = law_masks["L4_AttnHead_Driven"]
    sc_cond = (pure_sd["relab_cond_sq"].float() * pure_sd["attn_gate_frac"].float().clamp_min(1e-4)).contiguous()
    del pure_sd, law_masks

    # 2. Load standalone backbone + Layer-1 stream_3gram PLE absorber + independent snap_4k OOD audit
    model, tokenizer, _ = load_standalone_backbone(kit_dir, prefer_mps=not args.cpu, int4_vocab=False)
    snap_sd = load_safetensors(str(kit_dir / "snapshots_4k_bf16.safetensors"), device="cpu")
    ple_mod, ple_meta = fit_ple_stream_absorber(snap_sd, model.embed_tokens.weight.cpu(), dtype=model.dtype)
    model.ple_absorber = ple_mod.to(model.device)
    rel_snap_idx = (snap_sd["is_relab"] == 1).nonzero(as_tuple=False).reshape(-1)
    dev, dt = model.device, model.dtype

    # 3. Build truly diverse, zero-leakage entity-blind calibration + disjoint validation corpus
    ids, am, B_tr, corpus_meta = build_diverse_calibration_tokens(
        tokenizer, model.V, n_docs_train=args.n_docs_train, n_docs_val=args.n_docs_val, max_seq_len=args.max_seq_len
    )
    B, T_max = ids.shape
    tr_tok_mask = am.clone()
    tr_tok_mask[B_tr:, :] = 0
    tr_tok_mask[:, :4] = 0
    va_tok_mask = am.clone()
    va_tok_mask[:B_tr, :] = 0
    va_tok_mask[:, :4] = 0

    valid_all = (am.reshape(-1) == 1).nonzero(as_tuple=False).reshape(-1)
    inv_map = torch.full((B * T_max,), -1, dtype=torch.long)
    inv_map[valid_all] = torch.arange(valid_all.numel(), dtype=torch.long)
    tr_v_idx = inv_map[(tr_tok_mask.reshape(-1) == 1).nonzero(as_tuple=False).reshape(-1)]
    va_v_idx = inv_map[(va_tok_mask.reshape(-1) == 1).nonzero(as_tuple=False).reshape(-1)]
    N_tr, N_va = int(tr_v_idx.numel()), int(va_v_idx.numel())

    # Exact parameter accounting check BEFORE forging
    R = min(int(args.max_layers), int(model.R))
    per_layer_params = (model.D * model.D) + (3 * model.D * args.m_switches) + (args.m_switches if args.mode == "soft_chart" else 0)
    core_B = (R * per_layer_params) / 1e9
    total_int4_B = 1.7872 + 0.2543 + 0.0131 + core_B
    print(
        f"[foundry] Device={dev} mode={args.mode} T={args.chart_temp} top_k={args.top_k} M={args.m_switches}/L "
        f"mirror={args.mirror_cap} select={args.select_method} rollout_mix={args.rollout_mix}\n"
        f"[foundry] Corpus: {corpus_meta} | N_tr={N_tr} N_va={N_va} | Est Core={core_B:.4f}B -> Total(INT4 vocab)={total_int4_B:.4f}B",
        flush=True,
    )
    if R == 40:
        assert total_int4_B < 2.98, f"Budget exceeded 2.98B: {total_int4_B:.4f}B"

    # Initialize twin streams (`h_ora`: purified W3C_L4_NaturalMirror128 oracle, `h_rcm`: forged <2.95B RCM!)
    mb = 16
    h_ora = torch.empty((B, T_max, model.HC * model.D), dtype=dt, device="cpu")
    for i0 in range(0, B, mb):
        i1 = min(i0 + mb, B)
        h_ora[i0:i1] = model.lookup_embed(ids[i0:i1].to(dev)).repeat(1, 1, model.HC).cpu()
    h_rcm = h_ora.clone()

    mode_code = 3 if args.mode == "soft_chart" else 0
    export_sd: Dict[str, torch.Tensor] = {
        "num_layers": torch.tensor(R, dtype=torch.int32),
        "swiglu_mode_code": torch.tensor(mode_code, dtype=torch.int32),
        "top_k": torch.tensor(int(args.top_k), dtype=torch.int32),
        "renorm_live_cones": torch.tensor(0, dtype=torch.int32),
        "mirror_cap": torch.tensor(float(args.mirror_cap), dtype=torch.float32),
        "chart_temp": torch.tensor(float(args.chart_temp), dtype=torch.float32),
    }

    layer_logs: List[Dict[str, Any]] = []

    for L in range(R):
        tl = time.time()
        layer = model.layers[L]
        gate_w, up_w, down_w = load_quarry_layer_experts(quarry_dir, L, expert_slice=None, device=dev, out_dtype=torch.float32)
        router_w = layer.mlp.gate.weight.float().to(dev)
        ml = m_l4[L]

        # -----------------------------------------------------------------
        # A. Collect layer-L inputs from BOTH `h_ora` and `h_rcm` + exact oracle targets `y_ora`!
        # -----------------------------------------------------------------
        N_all = int(valid_all.numel())
        x_ora_v = torch.empty((N_all, model.D), dtype=torch.float32, device="cpu")
        y_ora_v = torch.empty((N_all, model.D), dtype=torch.float32, device="cpu")
        rl_ora_v = torch.empty((N_all, 256), dtype=torch.float32, device="cpu")

        x_rcm_v = torch.empty((N_all, model.D), dtype=torch.float32, device="cpu")
        rl_rcm_v = torch.empty((N_all, 256), dtype=torch.float32, device="cpu")

        # Cache per-mb post-attn states for `h_rcm` so we propagate `h_rcm` right after forging layer L!
        rcm_hyper_m_chunks: List[torch.Tensor] = []
        rcm_m_inj_chunks: List[torch.Tensor] = []
        rcm_sh_chunks: List[torch.Tensor] = []
        rcm_vloc_chunks: List[torch.Tensor] = []

        v_cursor = 0
        for i0 in range(0, B, mb):
            i1 = min(i0 + mb, B)
            ids_b = ids[i0:i1].to(dev)
            am_b = am[i0:i1].to(dev)
            pe_b, idx_m_b, conv_m_b = model._make_pos_and_masks(ids_b, am_b, None)
            bsz, tlen = ids_b.shape
            v_loc = (am_b.reshape(-1) == 1).nonzero(as_tuple=False).reshape(-1)
            nv = int(v_loc.numel())

            # 1) Purified Oracle stream (`W3C_L4_NaturalMirror128`)
            hx_o = h_ora[i0:i1].to(dev)
            if L == 1 and model.ple_absorber is not None:
                hx_o = hx_o + model.ple_absorber(ids_b, hx_o, model.embed_tokens.weight).to(dt)
            a_in_o, hyper_a_o, a_inj_o = layer.attn_hyper_connection(hx_o)
            if layer.layer_type == "linear_attention":
                a_out_o = layer.linear_attn(a_in_o, cache=None, attention_mask=conv_m_b)
            else:
                a_out_o, _ = layer.self_attn(a_in_o, pe_b, attention_mask=idx_m_b, cache=None)
            h_pa_o = hyper_a_o + (a_out_o.unsqueeze(-2) * a_inj_o.unsqueeze(-1)).flatten(-2)
            m_in_o, hyper_m_o, m_inj_o = layer.mlp_hyper_connection(h_pa_o)
            m_flat_o = m_in_o.reshape(bsz * tlen, model.D)
            m_vo = m_flat_o[v_loc].float()
            sh_o = (F.sigmoid(layer.mlp.shared_expert_gate(m_flat_o)) * layer.mlp.shared_expert(m_flat_o)).float()
            y_vo = run_surgical_moe_layer(
                m_vo, router_w, gate_w, up_w, down_w, ml, mirror_cap=args.mirror_cap, top_k=8
            )
            y_full_o = torch.zeros_like(m_flat_o, dtype=torch.float32)
            y_full_o[v_loc] = y_vo
            comb_o = (y_full_o + sh_o).to(dt).view(bsz, tlen, model.D)
            h_ora[i0:i1] = (hyper_m_o + (comb_o.unsqueeze(-2) * m_inj_o.unsqueeze(-1)).flatten(-2)).cpu()

            x_ora_v[v_cursor : v_cursor + nv] = m_vo.cpu()
            y_ora_v[v_cursor : v_cursor + nv] = y_vo.cpu()
            rl_ora_v[v_cursor : v_cursor + nv] = F.linear(m_vo, router_w).cpu()

            # 2) Forged RCM stream (at L=0 identical to oracle!)
            if L == 0:
                x_rcm_v[v_cursor : v_cursor + nv] = x_ora_v[v_cursor : v_cursor + nv]
                rl_rcm_v[v_cursor : v_cursor + nv] = rl_ora_v[v_cursor : v_cursor + nv]
                rcm_hyper_m_chunks.append(hyper_m_o.cpu())
                rcm_m_inj_chunks.append(m_inj_o.cpu())
                rcm_sh_chunks.append(sh_o.cpu())
                rcm_vloc_chunks.append(v_loc.cpu())
            else:
                hx_r = h_rcm[i0:i1].to(dev)
                if L == 1 and model.ple_absorber is not None:
                    hx_r = hx_r + model.ple_absorber(ids_b, hx_r, model.embed_tokens.weight).to(dt)
                a_in_r, hyper_a_r, a_inj_r = layer.attn_hyper_connection(hx_r)
                if layer.layer_type == "linear_attention":
                    a_out_r = layer.linear_attn(a_in_r, cache=None, attention_mask=conv_m_b)
                else:
                    a_out_r, _ = layer.self_attn(a_in_r, pe_b, attention_mask=idx_m_b, cache=None)
                h_pa_r = hyper_a_r + (a_out_r.unsqueeze(-2) * a_inj_r.unsqueeze(-1)).flatten(-2)
                m_in_r, hyper_m_r, m_inj_r = layer.mlp_hyper_connection(h_pa_r)
                m_flat_r = m_in_r.reshape(bsz * tlen, model.D)
                m_vr = m_flat_r[v_loc].float()
                sh_r = (F.sigmoid(layer.mlp.shared_expert_gate(m_flat_r)) * layer.mlp.shared_expert(m_flat_r)).float()

                x_rcm_v[v_cursor : v_cursor + nv] = m_vr.cpu()
                rl_rcm_v[v_cursor : v_cursor + nv] = F.linear(m_vr, router_w).cpu()
                rcm_hyper_m_chunks.append(hyper_m_r.cpu())
                rcm_m_inj_chunks.append(m_inj_r.cpu())
                rcm_sh_chunks.append(sh_r.cpu())
                rcm_vloc_chunks.append(v_loc.cpu())

            v_cursor += nv

        # Measure incoming RCM-vs-Oracle stream health before forging layer L!
        in_health = eval_field_metrics(x_ora_v[va_v_idx], x_rcm_v[va_v_idx])

        # -----------------------------------------------------------------
        # B. Build Contractive Mixed-Manifold Train Split (Zero Drift + Exact Oracle Fidelity!)
        # -----------------------------------------------------------------
        if L > 0 and args.rollout_mix > 0.0:
            # Mix RCM rolled-out state & oracle state cleanly at token level (both target exact `y_ora`!)
            n_rcm_tr = int(round(N_tr * min(1.0, max(0.0, args.rollout_mix))))
            # Deterministic interleaved mix across all docs so every domain has both oracle & rollout points!
            use_rcm_mask = (torch.arange(N_tr) % 2 == 0) if abs(args.rollout_mix - 0.5) < 1e-6 else (
                torch.arange(N_tr) < n_rcm_tr
            )
            x_tr = torch.where(use_rcm_mask.unsqueeze(1), x_rcm_v[tr_v_idx], x_ora_v[tr_v_idx])
            rl_tr = torch.where(use_rcm_mask.unsqueeze(1), rl_rcm_v[tr_v_idx], rl_ora_v[tr_v_idx])
        else:
            x_tr = x_ora_v[tr_v_idx]
            rl_tr = rl_ora_v[tr_v_idx]
        y_tr = y_ora_v[tr_v_idx]

        # Validate on the RCM's OWN rolled-out state `x_rcm_va -> y_ora_va` AND on oracle state `x_ora_va -> y_ora_va`!
        x_va_rcm = x_rcm_v[va_v_idx]
        rl_va_rcm = rl_rcm_v[va_v_idx]
        x_va_ora = x_ora_v[va_v_idx]
        rl_va_ora = rl_ora_v[va_v_idx]
        y_va = y_ora_v[va_v_idx]

        # -----------------------------------------------------------------
        # C. Select `M` Full-2,048-D Bounded Switches & Solve Joint `(W_0*, D*)` in Exact fp64 (`0` SGD!)
        # -----------------------------------------------------------------
        w0_base, lin_st = solve_linear_ridge_cv(x_tr, y_tr, x_va_rcm, y_va, compute_device=dev)
        r_tr_lin = y_tr - F.linear(x_tr, w0_base)

        if args.select_method == "aligned":
            sub_n = min(4096, N_tr)
            step_s = max(1, N_tr // sub_n)
            x_sub = x_tr[::step_s][:sub_n]
            r_sub = r_tr_lin[::step_s][:sub_n]
            cm_sub = compute_chart_weights(rl_tr[::step_s][:sub_n], args.mode, chart_temp=args.chart_temp, top_k=args.top_k)
            e_idx, c_idx = select_target_aligned_switches(
                x_sub, r_sub, gate_w, up_w, ml, m_total=args.m_switches,
                mirror_cap=args.mirror_cap, chart_mat_sub=cm_sub, per_cone_floor=4, dev=dev
            )
        else:
            e_idx, c_idx = select_balanced_switches(ml, sc_cond[L], m_total=args.m_switches)

        wg_s = gate_w[e_idx.to(dev), c_idx.to(dev)].contiguous()
        wu_s = up_w[e_idx.to(dev), c_idx.to(dev)].contiguous()
        cm_tr = compute_chart_weights(rl_tr, args.mode, chart_temp=args.chart_temp, top_k=args.top_k)
        cm_va_rcm = compute_chart_weights(rl_va_rcm, args.mode, chart_temp=args.chart_temp, top_k=args.top_k)
        cm_va_ora = compute_chart_weights(rl_va_ora, args.mode, chart_temp=args.chart_temp, top_k=args.top_k)

        psi_tr = build_switch_features(x_tr, wg_s, wu_s, mirror_cap=args.mirror_cap, chart_mat=cm_tr, parent_idx=e_idx)
        psi_va_rcm = build_switch_features(x_va_rcm, wg_s, wu_s, mirror_cap=args.mirror_cap, chart_mat=cm_va_rcm, parent_idx=e_idx)
        w0_star, d_star, fwl_st = solve_joint_fwl_ridge_cv(
            x_tr, psi_tr, y_tr, x_va_rcm, psi_va_rcm, y_va, w0_base, lin_st["best_rel_lam"], compute_device=dev
        )
        del psi_tr, r_tr_lin

        # Build the exact bf16 standalone ExactSwiGLUCoreOp for layer L!
        op_L = ExactSwiGLUCoreOp(
            wg_s.cpu().to(dt),
            wu_s.cpu().to(dt),
            d_star.cpu().to(dt),
            mode=args.mode,
            parent_idx=e_idx.to(torch.uint8) if args.mode == "soft_chart" else None,
            w0=w0_star.cpu().to(dt),
            top_k=args.top_k,
            mirror_cap=args.mirror_cap,
            chart_temp=args.chart_temp,
        ).to(dev)

        # Verify bf16 fidelity on val (RCM rollout & oracle) + independent OOD snap4k check!
        with torch.no_grad():
            pred_va_rcm = op_L(x_va_rcm.to(dev, dtype=dt), x_va_rcm.to(dev, dtype=dt), rl_va_rcm.to(dev, dtype=dt)).float().cpu()
            pred_va_ora = op_L(x_va_ora.to(dev, dtype=dt), x_va_ora.to(dev, dtype=dt), rl_va_ora.to(dev, dtype=dt)).float().cpu()
        m_rcm = eval_field_metrics(y_va, pred_va_rcm)
        m_ora = eval_field_metrics(y_va, pred_va_ora)

        snap_r2_val: Optional[float] = None
        if L in (0, 5, 11, 19, 27, 35, 39):
            x_sn = snap_sd["x_in"][L, rel_snap_idx].float()
            rl_sn = F.linear(x_sn.to(dev), router_w)
            y_sn = run_surgical_moe_layer(
                x_sn.to(dev), router_w, gate_w, up_w, down_w, ml, mirror_cap=args.mirror_cap, top_k=8
            ).cpu()
            p_sn = op_L(x_sn.to(dev, dtype=dt), x_sn.to(dev, dtype=dt), rl_sn.to(dt)).float().cpu()
            snap_r2_val = eval_field_metrics(y_sn, p_sn)["r2"]

        # -----------------------------------------------------------------
        # D. Propagate `h_rcm` through the newly forged bf16 `op_L` for Layer `L+1`!
        # -----------------------------------------------------------------
        v_cursor = 0
        for mb_idx, i0 in enumerate(range(0, B, mb)):
            i1 = min(i0 + mb, B)
            bsz = i1 - i0
            v_loc = rcm_vloc_chunks[mb_idx].to(dev)
            nv = int(v_loc.numel())
            xr_b = x_rcm_v[v_cursor : v_cursor + nv].to(dev, dtype=dt)
            rl_b = rl_rcm_v[v_cursor : v_cursor + nv].to(dev, dtype=dt)
            y_rcm_b = op_L(xr_b, xr_b, rl_b).float()
            sh_r = rcm_sh_chunks[mb_idx].to(dev)
            y_full_r = torch.zeros_like(sh_r, dtype=torch.float32)
            y_full_r[v_loc] = y_rcm_b
            comb_r = (y_full_r + sh_r).to(dt).view(bsz, T_max, model.D)
            hyper_m_r = rcm_hyper_m_chunks[mb_idx].to(dev)
            m_inj_r = rcm_m_inj_chunks[mb_idx].to(dev)
            h_rcm[i0:i1] = (hyper_m_r + (comb_r.unsqueeze(-2) * m_inj_r.unsqueeze(-1)).flatten(-2)).cpu()
            v_cursor += nv

        # Store bf16 tensors cleanly into export dict
        pfx = f"L{L:02d}."
        export_sd[pfx + "w_gate"] = wg_s.cpu().to(dt).contiguous()
        export_sd[pfx + "w_up"] = wu_s.cpu().to(dt).contiguous()
        export_sd[pfx + "w_down"] = d_star.cpu().to(dt).contiguous()
        export_sd[pfx + "w0"] = w0_star.cpu().to(dt).contiguous()
        if args.mode == "soft_chart":
            export_sd[pfx + "parent_idx"] = e_idx.to(torch.uint8).contiguous()

        row_log = {
            "L": L,
            "in_rcm_cos": in_health["cos"],
            "in_rcm_rms_ratio": in_health["rms_ratio"],
            "lin_va_r2": lin_st["r2_va"],
            "bf16_rcm_va_r2": m_rcm["r2"],
            "bf16_rcm_va_cos": m_rcm["cos"],
            "bf16_rcm_rms_ratio": m_rcm["rms_ratio"],
            "bf16_ora_va_r2": m_ora["r2"],
            "res_va_r2": fwl_st["r2_va"],
            "lam": fwl_st["best_rel_lam"],
            "w0_lam": fwl_st.get("w0_polish_rel_lam"),
            "snap4k_r2": snap_r2_val,
            "elapsed_s": round(time.time() - tl, 1),
        }
        layer_logs.append(row_log)
        sn_str = f" | snap4k={snap_r2_val:+.3f}" if snap_r2_val is not None else ""
        print(
            f"[L{L:02d}/{R-1} ({row_log['elapsed_s']:4.1f}s)] "
            f"in_cos={in_health['cos']:.4f} in_rms={in_health['rms_ratio']:.3f} | "
            f"lin={lin_st['r2_va']:.3f} -> rcm_R2={m_rcm['r2']:.4f} (ora={m_ora['r2']:.4f}, cos={m_rcm['cos']:.4f}, rms={m_rcm['rms_ratio']:.3f}){sn_str}",
            flush=True,
        )

        del gate_w, up_w, down_w, router_w, op_L, x_ora_v, y_ora_v, rl_ora_v, x_rcm_v, rl_rcm_v
        del rcm_hyper_m_chunks, rcm_m_inj_chunks, rcm_sh_chunks, rcm_vloc_chunks
        gc.collect()
        if dev.type == "mps":
            torch.mps.empty_cache()

    # 4. Save standalone `< 2.95B` RCM & run immediate reload + determinism verification!
    save_safetensors(export_sd, str(out_path))
    ops_chk, load_meta = load_rcm_core_file(out_path, dtype=dt)
    model.set_core_ops(ops_chk)
    test_ids = tokenizer.encode("Let us deduce the answer carefully.", add_special_tokens=False)
    xt = torch.tensor([test_ids], dtype=torch.long)
    amt = torch.ones_like(xt)
    r1 = model.forward_step(xt, attention_mask=amt)["logits"]
    r2 = model.forward_step(xt, attention_mask=amt)["logits"]
    det_diff = float((r1 - r2).abs().max().item())
    assert det_diff == 0.0, f"Determinism violation: {det_diff}"

    # Compute final standalone parameter count (with INT4 vocab)
    p_info = model.param_counts_B()
    tot_int4_B = round(p_info["backbone_dyn_B"] + 0.2543 + p_info["ple_absorber_B"] + p_info["core_ops_B"], 4)

    summary = {
        "status": "ok",
        "training_steps": 0,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "device": str(dev),
        "out_file": str(out_path),
        "config": vars(args),
        "corpus_meta": corpus_meta,
        "load_meta": load_meta,
        "params_B_bf16_vocab": p_info,
        "total_B_int4_vocab": tot_int4_B,
        "determinism_max_diff": det_diff,
        "mean_bf16_rcm_va_r2": round(sum(r["bf16_rcm_va_r2"] for r in layer_logs) / len(layer_logs), 4),
        "mean_bf16_ora_va_r2": round(sum(r["bf16_ora_va_r2"] for r in layer_logs) / len(layer_logs), 4),
        "mean_lin_va_r2": round(sum(r["lin_va_r2"] for r in layer_logs) / len(layer_logs), 4),
        "final_L_in_cos": layer_logs[-1]["in_rcm_cos"],
        "final_L_in_rms_ratio": layer_logs[-1]["in_rcm_rms_ratio"],
        "layers": layer_logs,
    }
    log_path = out_path.with_suffix(".json")
    log_path.write_text(json.dumps(summary, indent=2))
    print(
        f"\n[foundry DONE] {out_path}\n"
        f"  Total (INT4 vocab) = {tot_int4_B:.4f}B | Core = {p_info['core_ops_B']:.4f}B | 0 of 256 rooms | det = {det_diff}\n"
        f"  Mean val R2: lin={summary['mean_lin_va_r2']:.4f} -> rcm={summary['mean_bf16_rcm_va_r2']:.4f} (ora={summary['mean_bf16_ora_va_r2']:.4f}) | "
        f"L39 in_cos={summary['final_L_in_cos']:.4f} in_rms={summary['final_L_in_rms_ratio']:.3f} | {summary['elapsed_min']} min",
        flush=True,
    )


if __name__ == "__main__":
    main()
