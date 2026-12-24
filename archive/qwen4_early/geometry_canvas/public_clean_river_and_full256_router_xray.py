#!/usr/bin/env python3
"""Iteration 28: Public Zero-Puzzle-Cousin River + Full-256 Exact Router + Capacity/Optimizer Scaling X-Ray (`0` SGD!).

Tests the exact breakthroughs uncovered by Iteration 27 in ~4 minutes on A100:
  1. **100% Public Zero-Puzzle-Cousin River (`/content/cache/public_clean_river_v1.pt`, ~105k tokens, 5s build!):**
     - **40% `yahma/alpaca-cleaned`** (public general everyday instructions/Q&A, strictly filtered for zero test entities & zero encyclopedia trivia!) -> gives natural `<|im_start|>assistant\n<think>\n\n</think>\n\n` answer-start transitions WITHOUT a single hand-crafted puzzle cousin!
     - **30% `roneneldan/TinyStories`** (pure fiction, zero encyclopedia facts)
     - **30% real Python 3.13 stdlib modules** (real untouched code & English docstrings)
  2. **Removes the `r_pc = 96` Router Choke (`FULL 256-D p(x)` for only `+0.7M` params/layer!!):**
     Directly compares `r_pc = 96` vs **exact `256`-D `p(x)`** on `Soft_T0.50` & `Soft_T0.35` (`L15` & `L28`).
  3. **Separates Optimizer Ceiling vs Capacity Ceiling (`5` vs `12` sweeps, `M = 4,608` vs `M = 8,192`)** on BOTH `L15` and `L28`!
"""
from __future__ import annotations

import argparse
import inspect
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
MAC_DIR = LAB_DIR / "local_mac_lab"
BOUNDARY_DIR = THIS_DIR / "boundary"
for _p in (str(THIS_DIR), str(MAC_DIR), str(BOUNDARY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from clean_zerotrivia_river_and_t035_xray import STRICT_FIREWALL  # noqa: E402
from frontier_smooth_oracle_xray import _dequant_chunks, eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from pure_weight_space_and_zero_text_xray import fit_uniswiglu_fast_tc  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes  # noqa: E402
from smooth_core_frontier_xray import capped_silu, eval_field_metrics  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from unified_bilinear_cp_als_xray import build_natural_router_features  # noqa: E402
from weight_anchored_uniswiglu_and_block_router_xray import (  # noqa: E402
    _eval_uniswiglu_chunks,
    build_river_geometry,
    draw_weight_anchored_river_batch,
    select_top_swiglu_neurons_init,
)


PUBLIC_RIVER_CACHE = Path("/content/cache/public_clean_river_v1.pt")

# Extra trivia-ban keywords to keep public instruction samples free of encyclopedia trivia!
TRIVIA_BAN = (
    "capital of", "president of", "born in", "chemical symbol", "atomic number",
    "world war", "who wrote", "who invented", "largest ocean", "population of",
)


def build_or_load_public_clean_river(
    tokenizer: Any,
    cache_path: Path = PUBLIC_RIVER_CACHE,
    n_inst: int = 340,
    n_stories: int = 220,
    n_py: int = 220,
    max_len: int = 160,
    seed: int = 202628,
) -> Dict[str, Any]:
    """Build or load a 100% public, ZERO-puzzle-cousin, trivia-filtered river (`alpaca-cleaned` + `TinyStories` + Python stdlib)."""
    if cache_path.exists():
        data = torch.load(str(cache_path), map_location="cpu", weights_only=False)
        print(f"[iter28] Loaded cached Public Clean River ({data['ids'].shape}, {int(data['am'].sum()):,} tokens) from {cache_path}!", flush=True)
        return data

    t0 = time.time()
    rng = random.Random(seed)
    fw_re = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in STRICT_FIREWALL) + r")\b", re.IGNORECASE)
    tb_re = re.compile("|".join(re.escape(w) for w in TRIVIA_BAN), re.IGNORECASE)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    from datasets import load_dataset

    # 1. Public general instruction/Q&A from `yahma/alpaca-cleaned` (ZERO hand-written puzzle cousins!)
    inst_seqs: List[List[int]] = []
    try:
        ds_a = load_dataset("yahma/alpaca-cleaned", split="train")
        idxs = list(range(len(ds_a)))
        rng.shuffle(idxs)
        for ii in idxs:
            row = ds_a[ii]
            ins = str(row.get("instruction", "")).strip()
            inp = str(row.get("input", "")).strip()
            out = str(row.get("output", "")).strip()
            if not ins or len(out) < 40 or len(out) > 1200:
                continue
            u_txt = (ins + "\n" + inp).strip() if inp else ins
            full_t = u_txt + "\n" + out
            if fw_re.search(full_t) or tb_re.search(full_t):
                continue
            msgs = [{"role": "user", "content": u_txt}, {"role": "assistant", "content": out}]
            s = tokenizer.encode(format_qwen4_chat(tokenizer, msgs), add_special_tokens=False)[:max_len]
            if len(s) >= 36:
                inst_seqs.append(s)
            if len(inst_seqs) >= n_inst:
                break
        print(f"[iter28] Loaded {len(inst_seqs)} clean public alpaca-cleaned dialogues in {time.time()-t0:.1f}s!", flush=True)
    except Exception as exc:
        print(f"[iter28] alpaca-cleaned warning ({exc})", flush=True)

    # 2. Pure fiction stories from `roneneldan/TinyStories`
    story_seqs: List[List[int]] = []
    try:
        ds_s = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
        for idx, row in enumerate(ds_s):
            txt = str(row.get("text", "")).strip()
            if 280 <= len(txt) <= 1800 and not fw_re.search(txt):
                if len(story_seqs) % 2 == 0:
                    cut = min(300, max(120, len(txt) // 2))
                    msgs = [
                        {"role": "user", "content": "Continue this story:\n" + txt[:cut]},
                        {"role": "assistant", "content": txt[cut:]},
                    ]
                    s = tokenizer.encode(format_qwen4_chat(tokenizer, msgs), add_special_tokens=False)[:max_len]
                else:
                    s = tokenizer.encode(txt, add_special_tokens=False)[:max_len]
                if len(s) >= 32:
                    story_seqs.append(s)
            if len(story_seqs) >= n_stories:
                break
    except Exception as exc:
        print(f"[iter28] TinyStories warning ({exc})", flush=True)

    # 3. Disjoint real Python 3.13 stdlib modules
    stdlib_dir = Path(inspect.getfile(os)).parent
    py_files = sorted(p for p in stdlib_dir.glob("*.py") if 2000 < p.stat().st_size < 110000)
    rng.shuffle(py_files)
    nf = len(py_files)
    f_tr, f_va, f_od = py_files[: int(0.78 * nf)], py_files[int(0.78 * nf) : int(0.90 * nf)], py_files[int(0.90 * nf) :]

    def _py_seqs(files: List[Path], limit: int, lseed: int) -> List[List[int]]:
        lr = random.Random(lseed)
        pool: List[str] = []
        for fp in files:
            try:
                txt = fp.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            lines = [ln for ln in txt.splitlines() if len(ln) < 150 and not ln.strip().startswith("#")]
            if len(lines) < 26:
                continue
            step = max(16, (len(lines) - 24) // 6)
            for st in range(2, len(lines) - 22, step):
                ch = "\n".join(lines[st : st + 22]).strip()
                if len(ch) >= 260 and ("def " in ch or "class " in ch) and not fw_re.search(ch):
                    pool.append(ch)
        lr.shuffle(pool)
        out: List[List[int]] = []
        for idx, ch in enumerate(pool[:limit]):
            if idx % 2 == 0:
                cut = min(360, max(150, len(ch) // 2))
                msgs = [
                    {"role": "user", "content": "Continue this Python code:\n```python\n" + ch[:cut] + "\n```"},
                    {"role": "assistant", "content": "```python\n" + ch[cut:] + "\n```"},
                ]
                s = tokenizer.encode(format_qwen4_chat(tokenizer, msgs), add_special_tokens=False)[:max_len]
            else:
                s = tokenizer.encode(ch, add_special_tokens=False)[:max_len]
            if len(s) >= 32:
                out.append(s)
        return out

    def _split3(lst: List[List[int]]) -> Tuple[List[List[int]], List[List[int]], List[List[int]]]:
        n = len(lst)
        return lst[: int(0.78 * n)], lst[int(0.78 * n) : int(0.90 * n)], lst[int(0.90 * n) :]

    i_tr, i_va, i_od = _split3(inst_seqs)
    s_tr, s_va, s_od = _split3(story_seqs)
    tr_s = i_tr + s_tr + _py_seqs(f_tr, int(0.78 * n_py), seed + 11)
    va_s = i_va + s_va + _py_seqs(f_va, int(0.12 * n_py), seed + 12)
    od_s = i_od + s_od + _py_seqs(f_od, int(0.12 * n_py), seed + 13)
    rng.shuffle(tr_s)

    all_s = tr_s + va_s + od_s
    B = len(all_s)
    T = max(len(x) for x in all_s)
    ids = torch.full((B, T), pad_id, dtype=torch.long)
    am = torch.zeros((B, T), dtype=torch.long)
    for i, seq in enumerate(all_s):
        ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        am[i, : len(seq)] = 1

    data = {
        "ids": ids, "am": am,
        "n_tr": len(tr_s), "n_va": len(va_s), "n_od": len(od_s),
        "n_inst": len(inst_seqs), "n_stories": len(story_seqs), "n_py": B - len(inst_seqs) - len(story_seqs),
        "zero_puzzle_cousins": True, "source": "alpaca-cleaned + TinyStories + python3.13-stdlib",
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, str(cache_path))
    print(f"[iter28] Saved Public Clean River ({B} seqs = {int(am.sum()):,} tokens: {len(inst_seqs)} alpaca + {len(story_seqs)} stories + {B-len(inst_seqs)-len(story_seqs)} py) in {time.time()-t0:.1f}s -> {cache_path}", flush=True)
    return data


@torch.no_grad()
def select_top_swiglu_full256_init(
    chunks: List[Dict[str, torch.Tensor]],
    x_sub: torch.Tensor,
    p_sub: torch.Tensor,         # [N, E=256] exact smooth router probs!
    M: int,
    mirror_cap: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select top-M neurons across ALL 256 experts and initialize `R [M, 256]` directly as exact 1-hot expert indicators!"""
    dev = x_sub.device
    N, D = int(x_sub.shape[0]), int(x_sub.shape[1])
    E = int(p_sub.shape[1])
    xb = x_sub.to(torch.bfloat16)

    en_list: List[torch.Tensor] = []
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        be = e1 - e0
        C = int(ch["dn_full"].shape[2])
        ga = F.linear(xb, ch["g_full"].reshape(be * C, D)).float().view(N, be, C)
        ua = F.linear(xb, ch["u_full"].reshape(be * C, D)).float().view(N, be, C)
        act_sq = (capped_silu(ga, mirror_cap) * ua * p_sub[:, e0:e1].unsqueeze(-1)).pow(2).mean(dim=0)
        dn_sq = ch["dn_full"].float().pow(2).sum(dim=1)
        en_list.append((act_sq * dn_sq).reshape(-1))
        del ga, ua, act_sq, dn_sq
    en_all = torch.cat(en_list, dim=0)
    _, top_flat = torch.topk(en_all, k=min(int(M), int(en_all.numel())))

    C_dim = int(chunks[0]["dn_full"].shape[2])
    top_e = top_flat // C_dim
    top_c = top_flat % C_dim
    M_eff = int(top_flat.numel())
    G = torch.empty((M_eff, D), dtype=torch.float32, device=dev)
    U = torch.empty((M_eff, D), dtype=torch.float32, device=dev)
    R = torch.zeros((M_eff, E), dtype=torch.float32, device=dev)
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        mask = (top_e >= e0) & (top_e < e1)
        if not bool(mask.any().item()):
            continue
        idx_out = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        le = top_e[idx_out] - e0
        lc = top_c[idx_out]
        G[idx_out] = ch["g_full"][le, lc].float()
        U[idx_out] = ch["u_full"][le, lc].float()
    R.scatter_(1, top_e.unsqueeze(1), 1.0)
    return G, U, R


def run_smoke_test() -> None:
    set_exact_det_autograd()
    D, E, C, M = 16, 8, 4, 6
    chunks = [{"e0": 0, "e1": E, "g_full": torch.randn(E, C, D).bfloat16(), "u_full": torch.randn(E, C, D).bfloat16(), "dn_full": torch.randn(E, D, C).bfloat16()}]
    G, U, R = select_top_swiglu_full256_init(chunks, torch.randn(32, D), F.softmax(torch.randn(32, E), dim=-1), M=M, mirror_cap=0.0)
    assert G.shape == (M, D) and R.shape == (M, E) and float(R.sum().item()) == float(M)
    print(f"[iter28 SMOKE PASS] Full-256 router init verified: R={tuple(R.shape)}!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="/content/out/smooth_core")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = Qwen4JSpaceEngine(cache_dir=Path(args.cache_dir))
    R, D, dev = engine.R, engine.D, engine.device
    pad_id = engine.tokenizer.pad_token_id if engine.tokenizer.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    river = build_or_load_public_clean_river(engine.tokenizer)
    ids_all, am_all = river["ids"], river["am"]
    B = int(ids_all.shape[0])
    n_tr_d, n_va_d = int(river["n_tr"]), int(river["n_va"])

    probes = build_microscope_probes()
    p_toks = [engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    last_pos = []
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        last_pos.append(len(s) - 1)

    target_Ls = (15, 28)
    cap: Dict[int, Dict[str, List[torch.Tensor]]] = {L: {"tr": [], "va": [], "od": [], "raw_y": []} for L in target_Ls}
    for i0 in range(0, B, 32):
        i1 = min(i0 + 32, B)
        bi, ba = ids_all[i0:i1].to(dev), am_all[i0:i1].to(dev)
        ro = engine.forward_with_editor(bi, attention_mask=ba, record_layers=list(target_Ls))
        for L in target_Ls:
            m_b = ro["m_in"][L]
            y_b = ro["moe_out"][L]
            for j in range(i1 - i0):
                idx_g = i0 + j
                nv = int(ba[j].sum().item())
                sp = "tr" if idx_g < n_tr_d else ("va" if idx_g < n_tr_d + n_va_d else "od")
                cap[L][sp].append(m_b[j, :nv].float())
                if idx_g < 64:
                    cap[L]["raw_y"].append(y_b[j, :nv].float())
        del ro

    ro_p = engine.forward_with_editor(ids_p, attention_mask=am_p, record_layers=list(target_Ls))
    cap_p: Dict[int, Dict[str, torch.Tensor]] = {}
    for L in target_Ls:
        rb, rd, tb, td = [], [], [], []
        for i, pr in enumerate(probes):
            lp = last_pos[i]
            if pr["axis"] == "trivia_trap":
                tb.append(ro_p["m_in"][L][i, 4:lp].float())
                td.append(ro_p["m_in"][L][i, lp : lp + 1].float())
            else:
                rb.append(ro_p["m_in"][L][i, 4:lp].float())
                rd.append(ro_p["m_in"][L][i, lp : lp + 1].float())
        cap_p[L] = {
            "reas_body": torch.cat(rb, dim=0), "reas_dec": torch.cat(rd, dim=0),
            "triv_body": torch.cat(tb, dim=0), "triv_dec": torch.cat(td, dim=0),
        }
    del ro_p
    torch.cuda.empty_cache()

    results: Dict[str, Any] = {}
    for L in target_Ls:
        print(f"\n  ==================== LAYER L{L:02d} (PUBLIC CLEAN RIVER + FULL-256 ROUTER + SCALING!) ====================", flush=True)
        rw_L = engine.layers[L].mlp.gate.weight
        rw_f = rw_L.float()
        chunks_L = _dequant_chunks(engine.moe_nf4[L], dev)
        x_tr = torch.cat(cap[L]["tr"], dim=0).to(dev)
        x_va = torch.cat(cap[L]["va"], dim=0).to(dev)
        x_od = torch.cat(cap[L]["od"], dim=0).to(dev)
        x_rb, x_rd = cap_p[L]["reas_body"].to(dev), cap_p[L]["reas_dec"].to(dev)
        x_tb, x_td = cap_p[L]["triv_body"].to(dev), cap_p[L]["triv_dec"].to(dev)
        yr_cal = torch.cat(cap[L]["raw_y"], dim=0)[:4096].to(dev)
        r_raw = float(yr_cal.pow(2).mean().sqrt().clamp_min(1e-6).item())
        xc_cal = x_tr[:4096]
        del yr_cal
        mu_L, S_half_L = build_river_geometry(x_tr)

        def _sc(tp: float, mc: Optional[float]) -> float:
            ym = eval_chunks_mode(chunks_L, xc_cal, rw_L, "soft", tp, mc, 1.0)
            return min(10.0, max(0.5, r_raw / float(ym.pow(2).mean().sqrt().clamp_min(1e-6).item())))

        # (name, full256_router, temp, mirror_cap, M, n_sweeps)
        specs = [
            ("A0_rPC96_T050_M4608_5sw",    False, 0.50, 0.0,  4608, 5),
            ("A1_FULL256_T050_M4608_5sw",  True,  0.50, 0.0,  4608, 5),
            ("A2_FULL256_T050_M4608_12sw", True,  0.50, 0.0,  4608, 12),
            ("A3_FULL256_T050_M8192_5sw",  True,  0.50, 0.0,  8192, 5),
            ("A4_FULL256_T035_M4608_5sw",  True,  0.35, 0.0,  4608, 5),
            ("A5_FULL256_T075_M4608_5sw",  True,  0.75, 1.28, 4608, 5),
        ]

        for sname, use_full256, tp, mc, M_c, n_sw in specs:
            tc = time.time()
            mc_opt = None if mc <= 0.0 else mc
            sc = _sc(tp, mc_opt)
            tfn = lambda x, _tp=tp, _mc=mc_opt, _sc=sc: eval_chunks_mode(chunks_L, x, rw_L, "soft", _tp, _mc, _sc)

            p_tr_r = F.softmax(F.linear(x_tr, rw_f) / tp, dim=-1)
            p_va_r = F.softmax(F.linear(x_va, rw_f) / tp, dim=-1)
            p_od_r = F.softmax(F.linear(x_od, rw_f) / tp, dim=-1)
            if use_full256:
                # Exact full 256-D router probabilities (normalized cleanly by mean RMS for well-conditioned PCG!)
                p_rms = float(p_tr_r.pow(2).mean().sqrt().clamp_min(1e-6).item())
                inv_p = 1.0 / p_rms
                pr_tr, pr_va, pr_od = p_tr_r * inv_p, p_va_r * inv_p, p_od_r * inv_p

                def _mk_pr(xi: torch.Tensor) -> torch.Tensor:
                    return F.softmax(F.linear(xi, rw_f) / tp, dim=-1) * inv_p

                G0, U0, R0 = select_top_swiglu_full256_init(chunks_L, x_tr[:4096], p_tr_r[:4096], M=M_c, mirror_cap=mc)
                R0 = R0 * p_rms  # exact matching scale!
            else:
                pr_tr, pr_va, pr_od, r_meta = build_natural_router_features(p_tr_r, p_va_r, p_od_r, r_pc=96)
                pb_v, Cr_v, inv_r = r_meta["p_bar"].to(dev), r_meta["C_r"].to(dev), 1.0 / float(r_meta["pc_rms"].item())

                def _mk_pr(xi: torch.Tensor) -> torch.Tensor:
                    pp = F.softmax(F.linear(xi, rw_f) / tp, dim=-1)
                    return torch.cat([torch.ones((int(xi.shape[0]), 1), device=dev), ((pp - pb_v.unsqueeze(0)) @ Cr_v) * inv_r], dim=-1)

                G0, U0, R0 = select_top_swiglu_neurons_init(chunks_L, x_tr[:4096], p_tr_r[:4096], r_meta, M=M_c, mirror_cap=mc)

            pr_rb, pr_rd, pr_tb, pr_td = _mk_pr(x_rb), _mk_pr(x_rd), _mk_pr(x_tb), _mk_pr(x_td)
            y_tr, y_va, y_od = tfn(x_tr), tfn(x_va), tfn(x_od)
            y_rb, y_rd, y_tb, y_td = tfn(x_rb), tfn(x_rd), tfn(x_tb), tfn(x_td)

            def _st(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                xe = draw_weight_anchored_river_batch(x_tr, mu_L, S_half_L, n_local=32768, n_global=8192, sigma_local=0.25, seed=28000 + L * 50 + sw)
                return xe, _mk_pr(xe), tfn(xe)

            res = fit_uniswiglu_fast_tc(
                x_tr, pr_tr, y_tr, x_va, pr_va, y_va, G0, U0, R0,
                mirror_cap=mc, n_sweeps=n_sw, n_cg=6, lam_rel=1.5e-2, extra_batch_fn=_st, chunk_n=8192,
            )
            p_od_v = _eval_uniswiglu_chunks(x_od, pr_od, res["G"], res["U"], res["R"], res["D_mat"], res["w0"], mirror_cap=mc)
            p_rb_v = _eval_uniswiglu_chunks(x_rb, pr_rb, res["G"], res["U"], res["R"], res["D_mat"], res["w0"], mirror_cap=mc)
            p_rd_v = _eval_uniswiglu_chunks(x_rd, pr_rd, res["G"], res["U"], res["R"], res["D_mat"], res["w0"], mirror_cap=mc)
            p_tb_v = _eval_uniswiglu_chunks(x_tb, pr_tb, res["G"], res["U"], res["R"], res["D_mat"], res["w0"], mirror_cap=mc)
            p_td_v = _eval_uniswiglu_chunks(x_td, pr_td, res["G"], res["U"], res["R"], res["D_mat"], res["w0"], mirror_cap=mc)

            m_od = eval_field_metrics(y_od, p_od_v)["r2"]
            m_rb = eval_field_metrics(y_rb, p_rb_v)["r2"]
            m_rd = eval_field_metrics(y_rd, p_rd_v)["r2"]
            m_tb = eval_field_metrics(y_tb, p_tb_v)["r2"]
            m_td = eval_field_metrics(y_td, p_td_v)["r2"]
            pm = round((D * D + M_c * (3 * D + int(pr_tr.shape[1]))) / 1e6, 2)
            dt = time.time() - tc
            results[f"L{L:02d}_{sname}"] = {
                "params_M": pm, "time_s": round(dt, 1), "val_hist": res["val_hist"],
                "cal_ood": round(m_od, 4), "reas_body": round(m_rb, 4), "reas_dec": round(m_rd, 4),
                "triv_body": round(m_tb, 4), "triv_dec": round(m_td, 4),
            }
            print(
                f"    [L{L:02d} {sname:27s} ({pm:5.1f}M, {dt:4.1f}s)] "
                f"CalOOD={m_od:.4f} | Reas(Body={m_rb:.4f}, Dec={m_rd:.4f}) | Triv(Body={m_tb:.4f}, Dec={m_td:.4f})",
                flush=True,
            )
            del p_tr_r, p_va_r, p_od_r, pr_tr, pr_va, pr_od, pr_rb, pr_rd, pr_tb, pr_td
            del y_tr, y_va, y_od, y_rb, y_rd, y_tb, y_td, G0, U0, R0, res, p_od_v, p_rb_v, p_rd_v, p_tb_v, p_td_v
        del chunks_L, x_tr, x_va, x_od, x_rb, x_rd, x_tb, x_td
        torch.cuda.empty_cache()

    payload = {
        "phase": "iter28_public_clean_river_and_full256_router",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "river_meta": {k: v for k, v in river.items() if k not in ("ids", "am")},
        "results": results,
    }
    out_p = out_dir / "iter28_public_clean_river_and_full256.json"
    _atomic_json_save(payload, out_p)
    print(f"\n[iter28] COMPLETE in {(time.time()-t0)/60.0:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
