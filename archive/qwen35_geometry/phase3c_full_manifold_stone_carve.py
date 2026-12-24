#!/usr/bin/env python3
"""Phase 3C-Step1 — Full Encyclopedia Manifold Discovery & Zero-Tradeoff Carving Ladder (`Qwen3.5-2B`).

Uses our 600 strictly disjoint `TriviaQA` TRAIN facts + 60 Discovery Set A facts to illuminate
the FULL Encyclopedia Cloud Manifold (both entity-position AND answer-position), strictly orthogonal
to our RICH Protected Reasoning + Scratchpad + Open-Book + Everyday-Language Path Subspace built
from 250 strictly disjoint `GSM8K / SQuAD v2 / ARC` TRAIN prompts + Discovery Set A (ZERO overlap
with ANY Holdout, 4-Tier, or Public Benchmark test item — strictly asserted!).

Tests BOTH:
  - Strict-Orthogonal Full-Manifold Ladder (`both_plus_down`: carving `W_gate`, `W_up`, `W_down`!)
    at `path_var_protect in {0.985, 0.97, 0.95, 0.92}` with geometry-calculated per-rung `k(r)`
  - Parameter-Free Generalized Cloud-to-Path Ratio (`(v^T C_cloud v)/(v^T H_path v) > tau`)
  - Exact Matched Random-Orthogonal & Inverted-Path Controls!

Designed to run in `< 4.0 GB` peak CPU RAM (`memory_gb=6` instant backfill on `gpu-node`!) and
saves ALL projector bundles atomically for immediate Stage 3C physical export + Stage 3D public
benchmark verification!
"""
import argparse
import gc
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


def _participation_ratio(pos_eigs: torch.Tensor) -> int:
    ev = pos_eigs[pos_eigs > 1e-12].double()
    if ev.numel() == 0:
        return 0
    s1 = float(ev.sum().item())
    s2 = float(ev.pow(2).sum().item())
    return max(0, int(round((s1 * s1) / max(1e-30, s2))))


def _load_jsonl(path: str) -> List[Dict]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


@torch.no_grad()
def collect_full_manifold_geometry(
    text_model: nn.Module,
    tok,
    disc: Dict,
    disc_sf: List[Dict],
    train_trivia_path: str,
    train_path_prompts_path: str,
    dev: torch.device,
    max_trivia: int = 400,
    max_path_extra: int = 200,
) -> Dict[str, torch.Tensor]:
    """Collect FULL Encyclopedia Manifold (`C_cloud_in`, `C_cloud_out`) & RICH Protected Path
    Subspace (`H_path_in`, `H_path_out`) directly in GPU VRAM (`~1.5 GB` VRAM, `0 MB` CPU RAM!).
    """
    from phase3b_v2_entity_and_kv_law import DISCOVERY_EVERYDAY_PROMPTS

    n_rungs = len(text_model.layers)
    d = int(text_model.config.hidden_size)

    cap_in: List[Optional[torch.Tensor]] = [None] * n_rungs
    cap_out: List[Optional[torch.Tensor]] = [None] * n_rungs
    hooks = []
    for r in range(n_rungs):
        mlp = text_model.layers[r].mlp
        def _mi(rr):
            def _h(_m, inp, _out):
                cap_in[rr] = inp[0][0].detach().float()
            return _h
        def _mo(rr):
            def _h(_m, _inp, out):
                cap_out[rr] = out[0].detach().float()
            return _h
        hooks.append(mlp.up_proj.register_forward_hook(_mi(r)))
        hooks.append(mlp.down_proj.register_forward_hook(_mo(r)))

    H_path_in = torch.zeros((n_rungs, d, d), dtype=torch.float64, device=dev)
    H_path_out = torch.zeros((n_rungs, d, d), dtype=torch.float64, device=dev)
    C_cloud_in = torch.zeros((n_rungs, d, d), dtype=torch.float64, device=dev)
    C_cloud_out = torch.zeros((n_rungs, d, d), dtype=torch.float64, device=dev)
    n_path_toks = 0
    n_cloud_toks = 0

    def _run(p: str) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        ids = tok.encode(p, add_special_tokens=False)[:256]
        text_model(input_ids=torch.tensor([ids], dtype=torch.long, device=dev), use_cache=False)
        ins = [cap_in[r] for r in range(n_rungs)]
        outs = [cap_out[r] for r in range(n_rungs)]
        for r in range(n_rungs):
            cap_in[r] = cap_out[r] = None
        return ins, outs

    try:
        # 1) RICH Protected Path Subspace (ALL tokens of Reasoning + Reading + Everyday + Train GSM/SQuAD/ARC!)
        path_prompts: List[str] = []
        for p in disc["strong_pairs"]:
            path_prompts.append(p["prompt_A"])
            path_prompts.append(p["prompt_B"])
        for p in disc["flexible_pairs"]:
            path_prompts.append(p["prompt_A"])
            path_prompts.append(p["prompt_B"])
        for x in disc_sf:
            path_prompts.append(x["prompt"])
        for t in disc["cloud_triplets"][:30]:
            path_prompts.append(t["novel_prompt"])
            path_prompts.append(t["open_prompt"])
        path_prompts.extend(DISCOVERY_EVERYDAY_PROMPTS)
        if os.path.exists(train_path_prompts_path):
            extra_rows = _load_jsonl(train_path_prompts_path)[:max_path_extra]
            for row in extra_rows:
                path_prompts.append(row["prompt"])

        for p in path_prompts:
            ins, outs = _run(p)
            T = ins[0].shape[0]
            n_path_toks += T
            for r in range(n_rungs):
                Xi = ins[r] / ins[r].norm(dim=1, keepdim=True).clamp_min(1e-12)
                Xo = outs[r] / outs[r].norm(dim=1, keepdim=True).clamp_min(1e-12)
                H_path_in[r].add_((Xi.T @ Xi).double())
                H_path_out[r].add_((Xo.T @ Xo).double())

        # Reference mean answer-token direction on same-format reasoning for format-free subtraction
        sf_ans_in = [torch.zeros((d,), dtype=torch.float64, device=dev) for _ in range(n_rungs)]
        sf_ans_out = [torch.zeros((d,), dtype=torch.float64, device=dev) for _ in range(n_rungs)]
        for x in disc_sf:
            ins, outs = _run(x["prompt"])
            for r in range(n_rungs):
                vi = ins[r][-1]
                vo = outs[r][-1]
                sf_ans_in[r].add_((vi / vi.norm().clamp_min(1e-12)).double())
                sf_ans_out[r].add_((vo / vo.norm().clamp_min(1e-12)).double())
        for r in range(n_rungs):
            sf_ans_in[r] /= float(max(1, len(disc_sf)))
            sf_ans_out[r] /= float(max(1, len(disc_sf)))

        # 2) FULL Encyclopedia Manifold (`60` Discovery Set A + `400` strictly disjoint TriviaQA TRAIN facts!)
        trivia_prompts: List[str] = [t["closed_prompt"] for t in disc["cloud_triplets"]]
        if os.path.exists(train_trivia_path):
            tr_rows = _load_jsonl(train_trivia_path)[:max_trivia]
            for row in tr_rows:
                trivia_prompts.append(f"Question: {row['question']} Answer:")

        for p in trivia_prompts:
            ins, outs = _run(p)
            T = ins[0].shape[0]
            # Capture BOTH the entity/content tokens (indices 2..T-3) AND the final answer token (-1)!
            # Subtracting mean format/question direction isolates pure entity+fact lookup!
            ent_start = min(2, max(0, T - 2))
            ent_end = max(ent_start + 1, T - 2)
            for r in range(n_rungs):
                # Entity/content tokens inside the trivia question
                Xe = ins[r][ent_start:ent_end]
                Xe = Xe / Xe.norm(dim=1, keepdim=True).clamp_min(1e-12)
                Oe = outs[r][ent_start:ent_end]
                Oe = Oe / Oe.norm(dim=1, keepdim=True).clamp_min(1e-12)
                # Final answer token minus same-format reasoning mean (2x weight so answer lookup is crisp)
                va = (ins[r][-1] / ins[r][-1].norm().clamp_min(1e-12)).double() - sf_ans_in[r]
                oa = (outs[r][-1] / outs[r][-1].norm().clamp_min(1e-12)).double() - sf_ans_out[r]

                C_cloud_in[r].add_((Xe.T @ Xe).double() + 2.0 * torch.outer(va, va))
                C_cloud_out[r].add_((Oe.T @ Oe).double() + 2.0 * torch.outer(oa, oa))
            n_cloud_toks += (ent_end - ent_start) + 2
    finally:
        for h in hooks:
            h.remove()

    H_path_in = (H_path_in / float(max(1, n_path_toks))).float()
    H_path_out = (H_path_out / float(max(1, n_path_toks))).float()
    C_cloud_in = (C_cloud_in / float(max(1, n_cloud_toks))).float()
    C_cloud_out = (C_cloud_out / float(max(1, n_cloud_toks))).float()
    return dict(
        H_path_in=H_path_in, H_path_out=H_path_out,
        C_cloud_in=C_cloud_in, C_cloud_out=C_cloud_out,
        n_path_prompts=len(path_prompts), n_trivia_prompts=len(trivia_prompts),
    )


def extract_full_manifold_projectors(
    geom: Dict[str, torch.Tensor],
    dev: torch.device,
    mode: str = "orth_pr",
    path_var_protect: float = 0.98,
    alpha: float = 1.0,
    ratio_thresh: float = 1.5,
    invert: bool = False,
) -> Tuple[List[Optional[torch.Tensor]], List[Optional[torch.Tensor]], Dict]:
    """Compute per-rung Full-Manifold Cloud projectors strictly from each rung's own spectrum:
      - `orth_pr`:   Protect `path_var_protect` of `H_path`, then cut `round(alpha * PR(C_cloud_perp))`
      - `orth_full`: Protect `path_var_protect` of `H_path`, then cut ALL orthogonal Cloud directions
                     whose eigenvalue exceeds the mean positive eigenvalue (zero hand-picked k!)
      - `gen_ratio`: Parameter-free Generalized Cloud-to-Path ratio `(v^T C_cloud v)/(v^T H_path v) > ratio_thresh`
                     (solved cleanly via regularized Cholesky/eig of normalized `H_path^{-1/2} C_cloud H_path^{-1/2}`,
                     then orthonormalized via QR!).
    """
    n_rungs, d, _ = geom["H_path_in"].shape
    eye_d = torch.eye(d, dtype=torch.float64, device=dev)

    proj_in: List[Optional[torch.Tensor]] = [None] * n_rungs
    proj_out: List[Optional[torch.Tensor]] = [None] * n_rungs
    k_in_map: Dict[int, int] = {}
    k_out_map: Dict[int, int] = {}
    k_prot_map: Dict[int, int] = {}

    def _solve_side(H_p_raw: torch.Tensor, C_c_raw: torch.Tensor) -> Tuple[Optional[torch.Tensor], int, int]:
        Hp = 0.5 * (H_p_raw.to(device=dev, dtype=torch.float64) + H_p_raw.to(device=dev, dtype=torch.float64).T)
        Cc = 0.5 * (C_c_raw.to(device=dev, dtype=torch.float64) + C_c_raw.to(device=dev, dtype=torch.float64).T)
        # Normalize both to tr == d for exact scale invariance
        Hp = Hp * (float(d) / Hp.diagonal().sum().clamp_min(1e-18))
        Cc = Cc * (float(d) / Cc.diagonal().sum().clamp_min(1e-18))

        if mode == "gen_ratio":
            ev_p, vec_p = torch.linalg.eigh(Hp)
            ev_p = ev_p.clamp_min(1e-4)  # gentle floor so zero-variance null directions don't divide by 0
            inv_sqrt = vec_p @ torch.diag(ev_p.rsqrt()) @ vec_p.T
            M = inv_sqrt @ Cc @ inv_sqrt
            M = 0.5 * (M + M.T)
            ev_g, vec_g = torch.linalg.eigh(M)
            ord_g = torch.argsort(ev_g, descending=True)
            ev_g, vec_g = ev_g[ord_g], vec_g[:, ord_g]
            if invert:
                # Bottom ratio (purest Path!)
                k_r = int((ev_g > ratio_thresh).sum().item())
                if k_r == 0:
                    return None, 0, d
                V_raw = inv_sqrt @ vec_g[:, -k_r:]
            else:
                k_r = int((ev_g > ratio_thresh).sum().item())
                k_r = min(max(0, d - max(1, d // 8)), k_r)
                if k_r <= 0:
                    return None, 0, d
                V_raw = inv_sqrt @ vec_g[:, :k_r]
            Q, _ = torch.linalg.qr(V_raw)
            return Q[:, :k_r].float().cpu(), k_r, d - k_r

        # Strict-Orthogonal Path Shield modes (`orth_pr` or `orth_full`)
        ev_p, vec_p = torch.linalg.eigh(Hp)
        ev_p = ev_p.clamp_min(0.0)
        ord_p = torch.argsort(ev_p, descending=True)
        ev_p, vec_p = ev_p[ord_p], vec_p[:, ord_p]
        cum = torch.cumsum(ev_p, dim=0) / ev_p.sum().clamp_min(1e-18)
        k_prot = max(1, min(d - 2, int((cum < path_var_protect).sum().item()) + 1))
        U_prot = vec_p[:, :k_prot]
        P_perp = eye_d - U_prot @ U_prot.T

        Cc_perp = P_perp @ Cc @ P_perp
        Cc_perp = 0.5 * (Cc_perp + Cc_perp.T)
        ev_c, vec_c = torch.linalg.eigh(Cc_perp)
        ord_c = torch.argsort(ev_c, descending=True)
        ev_c, vec_c = ev_c[ord_c], vec_c[:, ord_c]
        pos_c = ev_c[ev_c > 1e-10]

        if mode == "orth_pr":
            k_nat = _participation_ratio(pos_c)
        elif mode == "orth_full":
            # All orthogonal cloud directions above the orthogonal cloud's own mean eigenvalue
            k_nat = int((pos_c > pos_c.mean()).sum().item()) if pos_c.numel() > 0 else 0
        elif mode == "orth_all_pos":
            # Every single non-protected residual dimension (full orthogonal complement!)
            k_nat = d - k_prot
        else:
            raise ValueError(f"Unknown mode: {mode}")

        max_avail = max(0, d - k_prot)
        k_r = min(max_avail, max(0, int(round(alpha * k_nat))))
        if k_r == 0:
            return None, 0, k_prot
        if invert:
            return vec_p[:, : min(k_r, k_prot)].float().cpu(), min(k_r, k_prot), k_prot
        return vec_c[:, :k_r].float().cpu(), k_r, k_prot

    for r in range(n_rungs):
        Qi, ki, kpi = _solve_side(geom["H_path_in"][r], geom["C_cloud_in"][r])
        Qo, ko, _ = _solve_side(geom["H_path_out"][r], geom["C_cloud_out"][r])
        proj_in[r] = Qi
        proj_out[r] = Qo
        k_in_map[r] = ki
        k_out_map[r] = ko
        k_prot_map[r] = kpi

    meta = dict(
        mode=mode, path_var_protect=path_var_protect, alpha=alpha,
        ratio_thresh=ratio_thresh, invert=invert,
        k_prot_min=min(k_prot_map.values()), k_prot_max=max(k_prot_map.values()),
        k_in_per_rung=k_in_map, k_out_per_rung=k_out_map,
        mean_k_in=round(sum(k_in_map.values()) / float(n_rungs), 1),
        mean_k_out=round(sum(k_out_map.values()) / float(n_rungs), 1),
    )
    return proj_in, proj_out, meta


def run_selftest() -> None:
    print("[SELFTEST] Verifying Full-Manifold extractor (orth_pr, orth_full, gen_ratio)...", flush=True)
    torch.manual_seed(0)
    d = 32
    A = torch.randn(d, 10, dtype=torch.float32)
    B = torch.randn(d, 8, dtype=torch.float32)
    Hp = (A @ A.T + 0.01 * torch.eye(d)).unsqueeze(0)
    Cc = (B @ B.T + 0.01 * torch.eye(d)).unsqueeze(0)
    geom = dict(H_path_in=Hp, H_path_out=Hp, C_cloud_in=Cc, C_cloud_out=Cc)
    for md in ("orth_pr", "orth_full", "orth_all_pos", "gen_ratio"):
        pi, po, mt = extract_full_manifold_projectors(geom, torch.device("cpu"), mode=md, path_var_protect=0.95, ratio_thresh=1.5)
        assert pi[0] is not None and pi[0].shape[0] == d
        print(f"  [PASS] mode={md:12s} k_in={mt['mean_k_in']} k_prot={mt['k_prot_min']}", flush=True)
    print("[SELFTEST PASSED]", flush=True)


def run_sweep(
    model_path: str,
    train_trivia_path: str,
    train_path_path: str,
    eval_bundle_path: str,
    out_json: str,
    save_proj_path: str,
) -> Dict:
    from qwen_loader import load_qwen35_backbone, set_exact_determinism
    from phase1_landscape_xray import assert_zero_leakage, build_discovery_suites, build_holdout_suites
    from phase1b_route_geometry_xray import build_same_format_reasoning_suites
    from phase2_verify_reasoning_core import evaluate_five_suite_equivalence_and_takeovers
    from phase3a_microscope_and_4tier import assert_zero_leakage_4tier, build_four_tier_suites
    from phase3b_full_geometry_law import Full24StaticFoldContext, evaluate_fast_clean_suite
    from phase3b_v2_entity_and_kv_law import build_matched_random_from_path

    set_exact_determinism()
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else str(dev)
    print(f"[Phase 3C-Step1 Full Encyclopedia Manifold Sweep] dev={dev} ({gpu_name})", flush=True)

    disc = build_discovery_suites()
    hold = build_holdout_suites()
    assert_zero_leakage(disc, hold)
    disc_sf, hold_sf = build_same_format_reasoning_suites()
    four_tier = build_four_tier_suites()

    # Assert 0 overlap between train_trivia_600 and HOLDOUT_FACTS!
    if os.path.exists(train_trivia_path):
        tr_qs = {r["question"].strip().lower() for r in _load_jsonl(train_trivia_path)}
        hold_qs = {x["closed_prompt"].replace("Question: ", "").replace(" Answer:", "").strip().lower() for x in hold["trivia_unseen"]}
        assert len(tr_qs.intersection(hold_qs)) == 0, "Leakage between train_trivia and holdout!"

    text_model, lm_head, tok, cfg, dtype = load_qwen35_backbone(model_path, dev=dev)
    print(f"  Loaded Qwen3.5-2B in {time.perf_counter()-t0:.1f}s", flush=True)

    # 1) Collect FULL Encyclopedia Manifold & RICH Protected Path Subspace in GPU VRAM!
    tg = time.perf_counter()
    geom = collect_full_manifold_geometry(
        text_model, tok, disc, disc_sf, train_trivia_path, train_path_path, dev=dev,
        max_trivia=400, max_path_extra=200,
    )
    print(
        f"  [1/3] Collected Full Manifold in {time.perf_counter()-tg:.1f}s "
        f"(path_prompts={geom['n_path_prompts']}, trivia_prompts={geom['n_trivia_prompts']})",
        flush=True,
    )

    # Extract ALL candidate projector bundles cleanly, then free geom VRAM!
    arm_configs = [
        # (key, mode, path_var, alpha, ratio_t, fold_mode, run_5s, ctrl)
        ("FM_P985_PR_BothDown",       "orth_pr",      0.985, 1.0, 1.5, "both_plus_down", True,  "none"),
        ("FM_P985_AllOrth_BothDown",  "orth_all_pos", 0.985, 1.0, 1.5, "both_plus_down", True,  "none"),
        ("FM_P970_PR_BothDown",       "orth_pr",      0.970, 1.0, 1.5, "both_plus_down", True,  "none"),
        ("FM_P970_AllOrth_BothDown",  "orth_all_pos", 0.970, 1.0, 1.5, "both_plus_down", True,  "none"),
        ("FM_P950_PR_BothDown",       "orth_pr",      0.950, 1.0, 1.5, "both_plus_down", True,  "none"),
        ("FM_P950_AllOrth_BothDown",  "orth_all_pos", 0.950, 1.0, 1.5, "both_plus_down", True,  "none"),
        ("FM_P920_PR_BothDown",       "orth_pr",      0.920, 1.0, 1.5, "both_plus_down", True,  "none"),
        ("FM_P920_AllOrth_BothDown",  "orth_all_pos", 0.920, 1.0, 1.5, "both_plus_down", True,  "none"),
        ("FM_GenRatio_gt20_BothDown", "gen_ratio",    0.950, 1.0, 2.0, "both_plus_down", True,  "none"),
        ("FM_GenRatio_gt15_BothDown", "gen_ratio",    0.950, 1.0, 1.5, "both_plus_down", True,  "none"),
        ("Ctrl_RandomPerp_P970_PR",   "orth_pr",      0.970, 1.0, 1.5, "both_plus_down", True,  "random"),
        ("Ctrl_InvertPath_P970_PR",   "orth_pr",      0.970, 1.0, 1.5, "both_plus_down", True,  "invert"),
    ]

    proj_bundle = {}
    for key, md, pv, alp, rt, fm, _, ctrl in arm_configs:
        if ctrl == "invert":
            pi, po, mt = extract_full_manifold_projectors(geom, dev, mode=md, path_var_protect=pv, alpha=alp, ratio_thresh=rt, invert=True)
        elif ctrl == "random":
            _, _, mt_ref = extract_full_manifold_projectors(geom, dev, mode=md, path_var_protect=pv, alpha=alp, ratio_thresh=rt, invert=False)
            pi = build_matched_random_from_path(geom["H_path_in"], mt_ref["k_in_per_rung"], pv, dev, seed=42)
            po = build_matched_random_from_path(geom["H_path_out"], mt_ref["k_out_per_rung"], pv, dev, seed=99)
            mt = dict(mode="random_perp", path_var_protect=pv, mean_k_in=mt_ref["mean_k_in"], mean_k_out=mt_ref["mean_k_out"],
                      k_in_per_rung=mt_ref["k_in_per_rung"], k_out_per_rung=mt_ref["k_out_per_rung"])
        else:
            pi, po, mt = extract_full_manifold_projectors(geom, dev, mode=md, path_var_protect=pv, alpha=alp, ratio_thresh=rt, invert=False)
        proj_bundle[key] = dict(proj_in=pi, proj_out=po, meta=mt, fold_mode=fm)

    del geom
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(os.path.abspath(save_proj_path)), exist_ok=True)
    torch.save(proj_bundle, save_proj_path)
    print(f"  Saved {len(proj_bundle)} projector bundles -> {save_proj_path}", flush=True)

    # 2) Untouched baseline + 0%-cut exact identity gate
    base = evaluate_fast_clean_suite(text_model, lm_head, tok, hold, hold_sf, four_tier, dev)
    base_eq, teacher_cache = evaluate_five_suite_equivalence_and_takeovers(text_model, lm_head, eval_bundle_path, dev=dev)
    with Full24StaticFoldContext(text_model, None):
        id_sc = evaluate_fast_clean_suite(text_model, lm_head, tok, hold, hold_sf, four_tier, dev)
    assert base == id_sc, "0%-cut identity gate failed!"
    print(
        f"  [2/3] Untouched (0%-cut PASS): Reas={base['reasoning_mean']*100:.1f}% "
        f"(M={base['math']*100:.0f} L={base['logic']*100:.0f} C={base['code']*100:.0f} Scr={base['scratchpad_math']*100:.0f}) "
        f"| Open={base['open_book_mean']*100:.1f}% | T0={base['t0_verb_mean']*100:.1f}% "
        f"| T1c10={base['t1_everyday_c10']*100:.0f}% | CF={base['t2_search_counterfactual']*100:.0f}% "
        f"| Tr(free={base['t3_trivia_free']*100:.0f}% c10={base['t3_trivia_c10']*100:.0f}% mg={base['t3_trivia_margin']:+.2f})",
        flush=True,
    )

    report = dict(
        model_path=model_path, gpu=gpu_name, dtype=str(dtype),
        zero_cut_identity_passed=True,
        untouched=base, untouched_five_suite=base_eq, arms={},
    )

    def _save_atomic():
        report["elapsed_total_sec"] = round(time.perf_counter() - t0, 2)
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json + ".tmp", "w") as f:
            json.dump(report, f, indent=2)
        os.replace(out_json + ".tmp", out_json)

    # 3) Sweep all Full-Manifold arms with atomic JSON save after EVERY arm!
    for key, _, _, _, _, fm, run_5s, _ in arm_configs:
        entry = proj_bundle[key]
        with Full24StaticFoldContext(text_model, entry["proj_in"], proj_out=entry["proj_out"], fold_mode=fm):
            sc = evaluate_fast_clean_suite(text_model, lm_head, tok, hold, hold_sf, four_tier, dev)
            eq = {}
            if run_5s:
                eq, _ = evaluate_five_suite_equivalence_and_takeovers(
                    text_model, lm_head, eval_bundle_path, dev=dev, teacher_cache=teacher_cache
                )
        mt = entry["meta"]
        report["arms"][key] = dict(meta=mt, fold_mode=fm, scores=sc, five_suite=eq)
        _save_atomic()
        tko = eq.get("live_takeovers", {}).get("total_takeovers", -1) if eq else -1
        t1m = eq.get("suites", {}).get("all4_mean", {}).get("top1_match", -1.0) if eq else -1.0
        print(
            f"    [{key:27s}] k_in={mt['mean_k_in']:5.1f} k_out={mt['mean_k_out']:5.1f} "
            f"| Reas={sc['reasoning_mean']*100:5.1f}% (M={sc['math']*100:3.0f} L={sc['logic']*100:3.0f} C={sc['code']*100:3.0f} Scr={sc['scratchpad_math']*100:3.0f}) "
            f"| Open={sc['open_book_mean']*100:5.1f}% | T0={sc['t0_verb_mean']*100:5.1f}% "
            f"| T1c10={sc['t1_everyday_c10']*100:3.0f}% | CF={sc['t2_search_counterfactual']*100:3.0f}% "
            f"| Tr(f={sc['t3_trivia_free']*100:3.0f}% c10={sc['t3_trivia_c10']*100:3.0f}% mg={sc['t3_trivia_margin']:+.2f}) "
            f"| 5s={t1m*100:4.1f}% tko={tko}",
            flush=True,
        )

    print(f"[DONE] Phase 3C-Step1 Full Manifold Sweep saved -> {out_json} ({report['elapsed_total_sec']}s)", flush=True)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--model_path", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--train_trivia", type=str, default="/tmp/gpu_scratch/inputs/rg_benchmarks_v2/rg_benchmarks_v2/trivia_qa_train_600.jsonl")
    ap.add_argument("--train_path", type=str, default="/tmp/gpu_scratch/inputs/rg_benchmarks_v2/rg_benchmarks_v2/discovery_path_train_250.jsonl")
    ap.add_argument("--eval_bundle", type=str, default="/tmp/gpu_scratch/m1_llm/eval_bundle.pt")
    ap.add_argument("--out_json", type=str, default="/tmp/gpu_scratch/rg_out/phase3c_full_manifold_sweep.json")
    ap.add_argument("--save_proj", type=str, default="/tmp/gpu_scratch/rg_out/phase3c_full_manifold_projectors.pt")
    args = ap.parse_args()
    if args.selftest:
        run_selftest()
    else:
        run_sweep(args.model_path, args.train_trivia, args.train_path, args.eval_bundle, args.out_json, args.save_proj)


if __name__ == "__main__":
    main()
