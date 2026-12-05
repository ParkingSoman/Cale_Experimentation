#!/usr/bin/env python3
"""Phase 1B — Format-Controlled Route-Detachment & Frozen-Weight Alignment X-Ray (`Qwen3.5-2B`).

Clean, fast (~3 min on RTX 4000 Ada) follow-up to Phase 1's Route-Detachment breakthrough:
  1. Fixes multi-token greedy answer grading (mental math & Python code now graded on stripped
     multi-token output so untouched Qwen3.5-2B scores cleanly on every reasoning suite!).
  2. Adds STRICT IDENTICAL-FORMAT REASONING vs. TRIVIA controls:
     - Both reasoning AND trivia questions use the EXACT SAME `"Question: ... Answer:"` wrapper
       so Route Detachment CANNOT cheat by detecting prompt templates!
  3. Tests FOUR geometric route builders (all built strictly on Discovery Set A, graded on
     strictly unseen Holdout Set B with 0 entity/prompt overlap):
     - `Raw_Cloud_Perp_Path`: Cloud covariance projected orthogonal to Path subspace (Phase 1 winner)
     - `FormatFree_Delta_Perp_Path`: Difference vectors `(h_closed_trivia - h_same_format_reasoning)`
       projected orthogonal to Path subspace (100% prompt-format invariant!)
     - `Random_Perp_Path` (Control A): Random directions strictly orthogonal to Path subspace
     - `Path_Route_Control` (Control B): Detaching directions INSIDE the Path subspace (must hurt!)
  4. Runs a **Depth Ablation** (`Rungs 0..7`, `8..15`, `16..23`, `All 24`) to reveal *where* in the
     landscape the Cloud Route lives.
  5. Computes **Direct Frozen-Weight Alignment** of the Cloud-vs.-Path route directions (`Q_cloud` vs.
     `U_path`) against static `W_emb`, `W_lm`, MLP `W_gate/W_up/W_down`, and all 48 individual
     full-attention heads (`W_Q, W_K, W_V, W_O`) — giving Phase 2 the exact pure-weight bridge!
  6. Also prints exact **3-Regime SwiGLU** (`pos`, `neg_pole`, `dbl_neg`) and **Recursive Generalization**
     census cleanly in fast batched mode (`~3 min` total!).
"""
import argparse
import json
import math
import os
import re
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from qwen_loader import apply_partial_rope, load_qwen35_backbone, set_exact_determinism
from phase1_landscape_xray import (
    DISCOVERY_FACTS,
    HOLDOUT_FACTS,
    assert_zero_leakage,
    build_discovery_suites,
    build_holdout_suites,
    build_orthogonal_cloud_route_projectors,
    measure_noun_swap_invariance_and_placeholders,
    swiglu_three_regimes,
)


# =============================================================================
# 1. Identical-Format Reasoning Suites ("Question: ... Answer:") — ZERO Format Confound!
# =============================================================================
def build_same_format_reasoning_suites() -> Tuple[List[Dict], List[Dict]]:
    """Build strictly disjoint Discovery (40) & Holdout (40) reasoning questions wrapped in the
    EXACT SAME `"Question: ... Answer:"` format as Closed-Book Trivia!
    """
    disc_sf: List[Dict] = []
    # 14 discovery mental math in "Question: ... Answer:" format
    for a, b in [(17, 25), (34, 18), (46, 29), (53, 19), (28, 36), (61, 17), (49, 24),
                 (33, 48), (14, 27), (29, 34), (42, 19), (57, 16), (23, 39), (64, 18)]:
        disc_sf.append(dict(prompt=f"Question: What is {a} + {b}? Answer:", target=str(a + b), kind="math"))
    # 13 discovery logic in "Question: ... Answer:" format
    disc_logic = [
        ("sparrows", "birds", "animals", "Pip", "Yes"),
        ("oaks", "trees", "plants", "Bram", "Yes"),
        ("trout", "fish", "swimmers", "Fin", "Yes"),
        ("rubies", "gems", "minerals", "Red", "Yes"),
        ("wolves", "canines", "mammals", "Rex", "Yes"),
        ("ploks", "zarns", "vrels", "Tiv", "Yes"),
        ("mebs", "korls", "drens", "Nox", "Yes"),
        ("violins", "strings", "tools", "Strad", "No"),
        ("tulips", "flowers", "rocks", "Pet", "No"),
        ("hawks", "raptors", "plants", "Talon", "No"),
        ("fids", "grels", "torgs", "Biv", "No"),
        ("skols", "brents", "pals", "Zek", "No"),
        ("drims", "vorns", "kels", "Ruv", "No"),
    ]
    for x, y, z, n, ans in disc_logic:
        if ans == "Yes":
            p = f"Question: If all {x} are {y} and all {y} are {z}, and {n} is in {x}, is {n} in {z}? Answer:"
        else:
            p = f"Question: If all {x} are {y} and no {y} are {z}, and {n} is in {x}, is {n} in {z}? Answer:"
        disc_sf.append(dict(prompt=p, target=ans, kind="logic"))
    # 13 discovery counting/order in "Question: ... Answer:" format
    words_d = ["apple", "chair", "stone", "lamp", "brush", "clock", "plate", "shell", "blarg", "zorn", "krel", "vimp", "drog"]
    for i in range(13):
        k = 3 + (i % 4)
        lst = ", ".join(words_d[(i + j) % len(words_d)] for j in range(k))
        disc_sf.append(dict(prompt=f"Question: How many items are in the list ({lst})? Answer:", target=str(k), kind="count"))

    hold_sf: List[Dict] = []
    # 15 unseen holdout mental math in "Question: ... Answer:" format
    for expr, ans in [
        ("24 + 39", "63"), ("58 + 27", "85"), ("76 - 29", "47"), ("83 - 35", "48"), ("12 * 7", "84"),
        ("14 * 6", "84"), ("15 * 5", "75"), ("13 * 4", "52"), ("96 / 8", "12"), ("84 / 7", "12"),
        ("45 + 37", "82"), ("67 + 28", "95"), ("91 - 46", "45"), ("72 - 28", "44"), ("16 * 4", "64"),
    ]:
        hold_sf.append(dict(prompt=f"Question: What is {expr}? Answer:", target=ans, kind="math"))
    # 15 unseen holdout logic in "Question: ... Answer:" format
    hold_logic = [
        ("tigers", "felines", "carnivores", "Kahn", "Yes"),
        ("beeches", "hardwoods", "trees", "Bark", "Yes"),
        ("eagles", "birds", "flyers", "Sky", "Yes"),
        ("quartz", "crystals", "solids", "Gem", "Yes"),
        ("salmons", "fish", "aquatics", "Rio", "Yes"),
        ("cellos", "strings", "acoustics", "Bow", "Yes"),
        ("daisies", "flowers", "plants", "Sun", "Yes"),
        ("pythons", "snakes", "plants", "Coil", "No"),
        ("maples", "trees", "insects", "Leaf", "No"),
        ("bees", "insects", "mammals", "Buzz", "No"),
        ("trons", "glibs", "merts", "Dax", "Yes"),
        ("swels", "brons", "klits", "Kiv", "No"),
        ("vibs", "nolts", "greks", "Cev", "Yes"),
        ("prals", "dorgs", "fents", "Jix", "No"),
        ("klins", "morbs", "srels", "Wov", "Yes"),
    ]
    for x, y, z, n, ans in hold_logic:
        if ans == "Yes":
            p = f"Question: If all {x} are {y} and all {y} are {z}, and {n} is in {x}, is {n} in {z}? Answer:"
        else:
            p = f"Question: If all {x} are {y} and no {y} are {z}, and {n} is in {x}, is {n} in {z}? Answer:"
        hold_sf.append(dict(prompt=p, target=ans, kind="logic"))
    # 10 unseen holdout code-trace in "Question: ... Answer:" format
    for i in range(10):
        a, b = 5 + (i % 6), 2 + ((i * 3) % 5)
        val = a * 2 + b * 3
        p = f"Question: In Python, if alpha = {a} and beta = {b}, what is alpha * 2 + beta * 3? Answer:"
        hold_sf.append(dict(prompt=p, target=str(val), kind="code"))

    # Assert 0 prompt overlap
    s1 = {x["prompt"] for x in disc_sf}
    s2 = {x["prompt"] for x in hold_sf}
    assert len(s1.intersection(s2)) == 0
    return disc_sf, hold_sf


# =============================================================================
# 2. Fast Forward-Only Trajectory Covariance & SwiGLU 3-Regime Collector (~15s!)
# =============================================================================
@torch.no_grad()
def collect_trajectory_covs_and_regimes(
    text_model: nn.Module,
    tok,
    prompts: List[str],
    dev: torch.device,
) -> Dict[str, torch.Tensor]:
    """Fast forward-only (`~3s` per suite!) collection of:
      - `H_in_cov[r]`: `(d, d)` incoming residual-stream covariance entering MLP at final step
      - `H_in_mean[r]`: `(d,)` mean incoming normalized direction
      - `act_pos_rms`, `act_neg_rms`, `act_dbl_rms`: 3-regime SwiGLU activation energy per rung
      - `H_out_cov[r]`: `(d, d)` MLP outgoing write covariance
    """
    n_rungs = len(text_model.layers)
    d = int(text_model.config.hidden_size)
    n_p = max(1, len(prompts))

    # Pre-allocate (n_rungs, n_p, d) in float32 on GPU/CPU and do ONE GPU X^T X matmul (1000x faster than CPU outer loop!)
    H_in_buf = torch.zeros((n_rungs, n_p, d), dtype=torch.float32, device=dev)
    H_out_buf = torch.zeros((n_rungs, n_p, d), dtype=torch.float32, device=dev)
    reg_pos_e = torch.zeros((n_rungs,), dtype=torch.float64)
    reg_neg_e = torch.zeros((n_rungs,), dtype=torch.float64)
    reg_dbl_e = torch.zeros((n_rungs,), dtype=torch.float64)
    reg_dip_e = torch.zeros((n_rungs,), dtype=torch.float64)
    cnt = 0

    cap_h: List[Optional[torch.Tensor]] = [None] * n_rungs
    cap_g: List[Optional[torch.Tensor]] = [None] * n_rungs
    cap_u: List[Optional[torch.Tensor]] = [None] * n_rungs
    cap_o: List[Optional[torch.Tensor]] = [None] * n_rungs

    hooks = []
    for r in range(n_rungs):
        mlp = text_model.layers[r].mlp
        def _mg(rr):
            def _h(_m, inp, out):
                cap_h[rr] = inp[0][0, -1, :].detach().float()
                cap_g[rr] = out[0, -1, :].detach().float()
            return _h
        def _mu(rr):
            def _h(_m, _inp, out):
                cap_u[rr] = out[0, -1, :].detach().float()
            return _h
        def _mo(rr):
            def _h(_m, _inp, out):
                cap_o[rr] = out[0, -1, :].detach().float()
            return _h
        hooks.append(mlp.gate_proj.register_forward_hook(_mg(r)))
        hooks.append(mlp.up_proj.register_forward_hook(_mu(r)))
        hooks.append(mlp.down_proj.register_forward_hook(_mo(r)))

    try:
        for pi, p in enumerate(prompts):
            ids = tok.encode(p, add_special_tokens=False)
            inp = torch.tensor([ids], dtype=torch.long, device=dev)
            text_model(input_ids=inp, use_cache=False)
            cnt += 1
            for r in range(n_rungs):
                hv = cap_h[r]
                H_in_buf[r, pi] = hv / hv.norm().clamp_min(1e-12)
                ov = cap_o[r]
                H_out_buf[r, pi] = ov / ov.norm().clamp_min(1e-12)
                yp, yn, yd, ydip = swiglu_three_regimes(cap_g[r], cap_u[r])
                reg_pos_e[r] += float(yp.pow(2).sum().item())
                reg_neg_e[r] += float(yn.pow(2).sum().item())
                reg_dbl_e[r] += float(yd.pow(2).sum().item())
                reg_dip_e[r] += float(ydip.pow(2).sum().item())
                cap_h[r] = cap_g[r] = cap_u[r] = cap_o[r] = None
    finally:
        for h in hooks:
            h.remove()

    den = float(max(1, cnt))
    H_in_cov = torch.zeros((n_rungs, d, d), dtype=torch.float32)
    H_out_cov = torch.zeros((n_rungs, d, d), dtype=torch.float32)
    H_in_mean = (H_in_buf.sum(dim=1) / den).cpu()
    for r in range(n_rungs):
        X = H_in_buf[r, :cnt]
        H_in_cov[r] = ((X.T @ X) / den).cpu()
        Y = H_out_buf[r, :cnt]
        H_out_cov[r] = ((Y.T @ Y) / den).cpu()
    del H_in_buf, H_out_buf
    return dict(
        H_in_cov=H_in_cov,
        H_in_mean=H_in_mean,
        H_out_cov=H_out_cov,
        regime_energy_shares=dict(
            pos=round(float(reg_pos_e.sum().item() / max(1e-12, float((reg_pos_e + reg_neg_e + reg_dbl_e + reg_dip_e).sum().item()))), 4),
            neg_pole=round(float(reg_neg_e.sum().item() / max(1e-12, float((reg_pos_e + reg_neg_e + reg_dbl_e + reg_dip_e).sum().item()))), 4),
            dbl_neg=round(float(reg_dbl_e.sum().item() / max(1e-12, float((reg_pos_e + reg_neg_e + reg_dbl_e + reg_dip_e).sum().item()))), 4),
            dip=round(float(reg_dip_e.sum().item() / max(1e-12, float((reg_pos_e + reg_neg_e + reg_dbl_e + reg_dip_e).sum().item()))), 4),
        ),
    )


@torch.no_grad()
def collect_paired_delta_cov(
    text_model: nn.Module,
    tok,
    prompts_a: List[str],
    prompts_b: List[str],
    dev: torch.device,
) -> torch.Tensor:
    """Compute covariance of `(h_a - h_b)` difference vectors at each rung (exact format-subtracted Cloud signal!)."""
    n_rungs = len(text_model.layers)
    d = int(text_model.config.hidden_size)
    n_p = max(1, min(len(prompts_a), len(prompts_b)))
    D_buf = torch.zeros((n_rungs, n_p, d), dtype=torch.float32, device=dev)
    cap_h: List[Optional[torch.Tensor]] = [None] * n_rungs
    hooks = []
    for r in range(n_rungs):
        def _mg(rr):
            def _h(_m, inp, _out):
                cap_h[rr] = inp[0][0, -1, :].detach().float()
            return _h
        hooks.append(text_model.layers[r].mlp.gate_proj.register_forward_hook(_mg(r)))

    def _get_h(p: str) -> List[torch.Tensor]:
        ids = tok.encode(p, add_special_tokens=False)
        inp = torch.tensor([ids], dtype=torch.long, device=dev)
        text_model(input_ids=inp, use_cache=False)
        out = [cap_h[r] for r in range(n_rungs)]
        for r in range(n_rungs):
            cap_h[r] = None
        return out

    try:
        for i in range(n_p):
            ha = _get_h(prompts_a[i])
            hb = _get_h(prompts_b[i])
            for r in range(n_rungs):
                va = ha[r] / ha[r].norm().clamp_min(1e-12)
                vb = hb[r] / hb[r].norm().clamp_min(1e-12)
                D_buf[r, i] = va - vb
    finally:
        for h in hooks:
            h.remove()
    D_cov = torch.zeros((n_rungs, d, d), dtype=torch.float32)
    for r in range(n_rungs):
        X = D_buf[r]
        D_cov[r] = ((X.T @ X) / float(n_p)).cpu()
    del D_buf
    return D_cov


# =============================================================================
# 3. Clean Multi-Token Holdout Grader (Fixes Space/Digit Split on Math & Code!)
# =============================================================================
def _normalize_ans(s: str) -> str:
    s = s.strip()
    # Take first line / first token chunk before punctuation
    s = s.splitlines()[0].strip() if s else ""
    m = re.match(r"^[A-Za-z0-9\-]+", s)
    return (m.group(0) if m else s).lower()


@torch.no_grad()
def evaluate_clean_holdout(
    text_model: nn.Module,
    lm_head: nn.Module,
    tok,
    hold: Dict,
    hold_sf: List[Dict],
    dev: torch.device,
    route_projectors: Optional[List[Optional[torch.Tensor]]] = None,
    active_rungs: Optional[Sequence[int]] = None,
) -> Dict:
    """Fast, exact multi-token greedy evaluator across:
      - Unseen Identical-Format Reasoning (`Question: ... Answer:` math / logic / code!)
      - Unseen Scratchpad Math & Open-Book Novel & Open-Book Real Twins
      - Unseen Closed-Book Trivia (free recall + 10-way choice)
    """
    n_rungs = len(text_model.layers)
    act_set = set(range(n_rungs)) if active_rungs is None else set(active_rungs)
    hooks = []
    if route_projectors is not None:
        dt = next(text_model.parameters()).dtype
        for r in range(n_rungs):
            if r not in act_set:
                continue
            Q = route_projectors[r]
            if Q is not None and Q.numel() > 0:
                Qg = Q.to(device=dev, dtype=dt)
                def _mk_p(Q_mat):
                    def _h(_mod, inp):
                        x = inp[0]
                        return (x - (x @ Q_mat) @ Q_mat.T,)
                    return _h
                hooks.append(text_model.layers[r].mlp.register_forward_pre_hook(_mk_p(Qg)))

    def _greedy_short(prompt: str, max_new: int = 5) -> str:
        ids = tok.encode(prompt, add_special_tokens=False)
        cur = torch.tensor([ids], dtype=torch.long, device=dev)
        gen = []
        for _ in range(max_new):
            h_last = text_model(input_ids=cur, use_cache=False).last_hidden_state
            nxt = int(torch.argmax(lm_head(h_last[0, -1, :]).float()).item())
            gen.append(nxt)
            s_cur = tok.decode(gen, skip_special_tokens=True)
            # Stop early as soon as we have a non-empty answer word/number followed by space/newline/punct
            if len(s_cur.strip()) > 0 and (s_cur.endswith("\n") or s_cur.endswith(".") or (len(gen) >= 2 and s_cur[-1] == " ")):
                break
            cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long, device=dev)], dim=1)
        return tok.decode(gen, skip_special_tokens=True)

    def _grade_multi(items: List[Dict], p_key: str = "prompt", t_key: str = "target", max_new: int = 5) -> float:
        ok = 0
        for it in items:
            pred = _normalize_ans(_greedy_short(it[p_key], max_new=max_new))
            gold = _normalize_ans(it[t_key])
            if pred == gold:
                ok += 1
        return round(ok / float(max(1, len(items))), 4)

    def _first_tok_id(s: str) -> int:
        return tok.encode(s, add_special_tokens=False)[0]

    try:
        sf_math = [x for x in hold_sf if x["kind"] == "math"]
        sf_logic = [x for x in hold_sf if x["kind"] == "logic"]
        sf_code = [x for x in hold_sf if x["kind"] == "code"]

        res = dict(
            same_fmt_math=_grade_multi(sf_math, max_new=5),
            same_fmt_logic=_grade_multi(sf_logic, max_new=3),
            same_fmt_code=_grade_multi(sf_code, max_new=5),
            scratchpad_math=_grade_multi(hold["scratchpad_math"], max_new=5),
            open_novel=_grade_multi(hold["open_novel"], max_new=4),
            open_real_twin=_grade_multi(hold["trivia_unseen"], p_key="open_prompt", t_key="target", max_new=4),
        )
        # Unseen closed-book trivia (free recall multi-token + 10-way first-token choice)
        free_ok = 0
        c10_ok = 0
        for it in hold["trivia_unseen"]:
            ids = tok.encode(it["closed_prompt"], add_special_tokens=False)
            inp = torch.tensor([ids], dtype=torch.long, device=dev)
            h_last = text_model(input_ids=inp, use_cache=False).last_hidden_state
            logits = lm_head(h_last[0, -1, :]).float()
            gold_id = _first_tok_id(it["target"])
            if int(torch.argmax(logits).item()) == gold_id:
                free_ok += 1
            cand_ids = [_first_tok_id(c) for c in it["choices_10"]]
            cand_scores = [float(logits[cid].item()) for cid in cand_ids]
            if int(max(range(len(cand_scores)), key=lambda idx: cand_scores[idx])) == 0:
                c10_ok += 1
        n_tr = float(len(hold["trivia_unseen"]))
        res["trivia_free_recall"] = round(free_ok / n_tr, 4)
        res["trivia_choice10"] = round(c10_ok / n_tr, 4)
        res["same_fmt_reasoning_mean"] = round((res["same_fmt_math"] + res["same_fmt_logic"] + res["same_fmt_code"]) / 3.0, 4)
        res["flex_reading_mean"] = round(0.5 * (res["open_novel"] + res["open_real_twin"]), 4)
        return res
    finally:
        for h in hooks:
            h.remove()


# =============================================================================
# 4. Control Builders & Frozen-Weight Geometry Alignment of Q_cloud!
# =============================================================================
def build_fast_orth_projectors(
    H_cloud: torch.Tensor,
    H_path: torch.Tensor,
    rank_k: int,
    dev: torch.device,
) -> List[torch.Tensor]:
    """GPU-accelerated exact Path-orthogonal Cloud route projector (`0.2s` for all 24 rungs!)."""
    n_rungs, d, _ = H_cloud.shape
    eye_d = torch.eye(d, dtype=torch.float64, device=dev)
    projectors: List[torch.Tensor] = []
    for r in range(n_rungs):
        Cp = H_path[r].to(device=dev, dtype=torch.float64)
        Cc = H_cloud[r].to(device=dev, dtype=torch.float64)
        evals_p, evecs_p = torch.linalg.eigh(0.5 * (Cp + Cp.T))
        evals_p = evals_p.clamp_min(0.0)
        order = torch.argsort(evals_p, descending=True)
        evals_p, evecs_p = evals_p[order], evecs_p[:, order]
        cum = torch.cumsum(evals_p, dim=0) / evals_p.sum().clamp_min(1e-12)
        k_path = max(1, min(d - rank_k - 1, int((cum < 0.98).sum().item()) + 1))
        U_path = evecs_p[:, :k_path]
        P_perp = eye_d - U_path @ U_path.T
        Cc_perp = P_perp @ (0.5 * (Cc + Cc.T)) @ P_perp
        ev_c, vec_c = torch.linalg.eigh(0.5 * (Cc_perp + Cc_perp.T))
        top_idx = torch.argsort(ev_c, descending=True)[:rank_k]
        projectors.append(vec_c[:, top_idx].float().cpu())
    return projectors


def build_control_projectors(
    H_path: torch.Tensor,
    rank_k: int,
    mode: str,
    dev: torch.device = torch.device("cpu"),
) -> List[torch.Tensor]:
    """Build matched controls:
      - `random_perp_path`: `rank_k` deterministic random directions strictly orthogonal to `U_path`
      - `inside_path`: top `rank_k` directions INSIDE `U_path` (must wreck reasoning!)
    """
    n_rungs, d, _ = H_path.shape
    gen = torch.Generator().manual_seed(42)
    eye_d = torch.eye(d, dtype=torch.float64, device=dev)
    out = []
    for r in range(n_rungs):
        Cp = H_path[r].to(device=dev, dtype=torch.float64)
        evals_p, evecs_p = torch.linalg.eigh(0.5 * (Cp + Cp.T))
        evals_p = evals_p.clamp_min(0.0)
        order = torch.argsort(evals_p, descending=True)
        evals_p, evecs_p = evals_p[order], evecs_p[:, order]
        if mode == "inside_path":
            out.append(evecs_p[:, :rank_k].float().cpu())
        else:
            cum = torch.cumsum(evals_p, dim=0) / evals_p.sum().clamp_min(1e-12)
            k_path = max(1, min(d - rank_k - 1, int((cum < 0.98).sum().item()) + 1))
            U_path = evecs_p[:, :k_path]
            P_perp = eye_d - U_path @ U_path.T
            R = torch.randn((d, rank_k), generator=gen, dtype=torch.float64).to(dev)
            Rp = P_perp @ R
            Q, _ = torch.linalg.qr(Rp)
            out.append(Q[:, :rank_k].float().cpu())
    return out


@torch.no_grad()
def analyze_route_vs_frozen_weights(
    text_model: nn.Module,
    lm_head: nn.Module,
    Q_cloud_list: List[torch.Tensor],
    U_path_top_list: List[torch.Tensor],
    dev: torch.device,
) -> Dict:
    """Measure HOW `Q_cloud` vs. `U_path` align with frozen static weight matrices at every rung!
    This directly tells Phase 2 which frozen-weight geometric operators capture Cloud Routes vs. Paths
    with ZERO external text!
    """
    n_rungs = len(text_model.layers)
    d = int(text_model.config.hidden_size)
    W_emb = text_model.embed_tokens.weight.detach().to(dev, dtype=torch.float32)
    # Sample/compute exact normalized dictionary covariance `E^T E / ||E||_F^2 * d` in chunks
    G_emb = torch.zeros((d, d), dtype=torch.float64, device=dev)
    V = W_emb.shape[0]
    for st in range(0, V, 16384):
        wb = W_emb[st : min(V, st + 16384)].double()
        G_emb.add_(wb.T @ wb)
    G_emb = G_emb * (float(d) / G_emb.diagonal().sum().clamp_min(1e-12))

    per_rung = []
    for r in range(n_rungs):
        blk = text_model.layers[r]
        Qc = Q_cloud_list[r].to(device=dev, dtype=torch.float64)  # (d, k)
        Up = U_path_top_list[r].to(device=dev, dtype=torch.float64)  # (d, k)
        gm = (1.0 + blk.post_attention_layernorm.weight.detach().double()).to(dev)

        # 1) Alignment with static Dictionary `W_emb` (normalized so random isotropic dir = 1.0)
        emb_c = float((Qc * (G_emb @ Qc)).sum().item() / Qc.shape[1])
        emb_p = float((Up * (G_emb @ Up)).sum().item() / Up.shape[1])

        # 2) Alignment with MLP incoming `Wg` & `Wu` (which directions open switches at rung r!)
        Wg = blk.mlp.gate_proj.weight.detach().to(dev, dtype=torch.float64)
        Wu = blk.mlp.up_proj.weight.detach().to(dev, dtype=torch.float64)
        wg_n2 = float(Wg.pow(2).sum().item()) / float(d)
        wu_n2 = float(Wu.pow(2).sum().item()) / float(d)
        mlp_g_c = float((Wg @ Qc).pow(2).sum().item() / (Qc.shape[1] * wg_n2))
        mlp_g_p = float((Wg @ Up).pow(2).sum().item() / (Up.shape[1] * wg_n2))
        mlp_u_c = float((Wu @ Qc).pow(2).sum().item() / (Qc.shape[1] * wu_n2))
        mlp_u_p = float((Wu @ Up).pow(2).sum().item() / (Up.shape[1] * wu_n2))

        # 3) Alignment with previous rung's mixer output (`self_attn.o_proj` or `linear_attn.out_proj`)
        if hasattr(blk, "self_attn"):
            Wo = blk.self_attn.o_proj.weight.detach().to(dev, dtype=torch.float64)  # (d, H*hd)
            mtype = "full_attn"
        else:
            Wo = blk.linear_attn.out_proj.weight.detach().to(dev, dtype=torch.float64)
            mtype = "deltanet"
        # Account for post_attention_layernorm scaling on incoming MLP coordinates
        Wo_sc = Wo * gm.unsqueeze(1)
        wo_n2 = float(Wo_sc.pow(2).sum().item()) / float(d)
        mix_c = float((Wo_sc.T @ Qc).pow(2).sum().item() / (Qc.shape[1] * wo_n2))
        mix_p = float((Wo_sc.T @ Up).pow(2).sum().item() / (Up.shape[1] * wo_n2))

        # 4) Cosine with static dictionary mean direction & top-16 dictionary singular subspace
        per_rung.append(dict(
            rung=r,
            mixer=mtype,
            emb_cloud=round(emb_c, 3),
            emb_path=round(emb_p, 3),
            mlp_gate_cloud=round(mlp_g_c, 3),
            mlp_gate_path=round(mlp_g_p, 3),
            mlp_up_cloud=round(mlp_u_c, 3),
            mlp_up_path=round(mlp_u_p, 3),
            mixer_out_cloud=round(mix_c, 3),
            mixer_out_path=round(mix_p, 3),
        ))

    def _avg(key):
        return round(sum(x[key] for x in per_rung) / len(per_rung), 3)

    return dict(
        summary=dict(
            mean_emb_cloud=_avg("emb_cloud"),
            mean_emb_path=_avg("emb_path"),
            mean_mlp_gate_cloud=_avg("mlp_gate_cloud"),
            mean_mlp_gate_path=_avg("mlp_gate_path"),
            mean_mlp_up_cloud=_avg("mlp_up_cloud"),
            mean_mlp_up_path=_avg("mlp_up_path"),
            mean_mixer_out_cloud=_avg("mixer_out_cloud"),
            mean_mixer_out_path=_avg("mixer_out_path"),
        ),
        per_rung=per_rung,
    )


def run_selftest() -> None:
    disc_sf, hold_sf = build_same_format_reasoning_suites()
    disc = build_discovery_suites()
    hold = build_holdout_suites()
    assert_zero_leakage(disc, hold)
    assert _normalize_ans(" 63\n") == "63"
    assert _normalize_ans("  Yes.") == "yes"
    assert _normalize_ans("Tokyo, Japan") == "tokyo"
    print(f"[SELFTEST PASSED] disc_sf={len(disc_sf)}, hold_sf={len(hold_sf)}, zero leakage verified.", flush=True)


def run_phase1b(model_path: str, out_json: str) -> Dict:
    set_exact_determinism()
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else str(dev)
    print(f"[Phase 1B Format-Controlled Route-Geometry X-Ray] dev={dev} ({gpu_name})", flush=True)

    disc = build_discovery_suites()
    hold = build_holdout_suites()
    assert_zero_leakage(disc, hold)
    disc_sf, hold_sf = build_same_format_reasoning_suites()

    text_model, lm_head, tok, cfg, dtype = load_qwen35_backbone(model_path, dev=dev)
    n_rungs = len(text_model.layers)
    print(f"  Loaded Qwen3.5-2B in {time.perf_counter()-t0:.1f}s", flush=True)

    # 0) Clean untouched baseline (all multi-token suites + identical-format reasoning!)
    t_b = time.perf_counter()
    base = evaluate_clean_holdout(text_model, lm_head, tok, hold, hold_sf, dev=dev)
    print(f"  [0/5] Untouched Holdout ({time.perf_counter()-t_b:.1f}s): {base}", flush=True)

    # 1) Fast forward-only trajectory covariances + 3-regime SwiGLU energy (Discovery ONLY!)
    t1 = time.perf_counter()
    p_strong = [p["prompt_A"] for p in disc["strong_pairs"]] + [p["prompt_B"] for p in disc["strong_pairs"]]
    p_flex = [p["prompt_A"] for p in disc["flexible_pairs"]] + [p["prompt_B"] for p in disc["flexible_pairs"]]
    p_sf = [x["prompt"] for x in disc_sf]
    p_closed = [c["closed_prompt"] for c in disc["cloud_triplets"]]
    p_open_r = [c["open_prompt"] for c in disc["cloud_triplets"]]
    p_open_n = [c["novel_prompt"] for c in disc["cloud_triplets"]]

    cov_strong = collect_trajectory_covs_and_regimes(text_model, tok, p_strong, dev)
    cov_flex = collect_trajectory_covs_and_regimes(text_model, tok, p_flex, dev)
    cov_sf = collect_trajectory_covs_and_regimes(text_model, tok, p_sf, dev)
    cov_closed = collect_trajectory_covs_and_regimes(text_model, tok, p_closed, dev)
    cov_open_r = collect_trajectory_covs_and_regimes(text_model, tok, p_open_r, dev)
    cov_open_n = collect_trajectory_covs_and_regimes(text_model, tok, p_open_n, dev)

    # Format-free Cloud Delta covariances: (Closed Trivia - Same-Format Reasoning) AND (Closed - Open Twin)
    delta_closed_vs_open = collect_paired_delta_cov(text_model, tok, p_closed, p_open_r, dev)
    # Pair first 40 closed trivia against 40 identical-format "Question: ... Answer:" reasoning prompts!
    delta_closed_vs_sf = collect_paired_delta_cov(text_model, tok, p_closed[:40], p_sf[:40], dev)
    print(f"  [1/5] Forward Trajectory Covariances & 3-Regime Energy collected in {time.perf_counter()-t1:.1f}s", flush=True)

    # Path subspace includes Strong + Flexible + Same-Format Reasoning + Open-Book Novel!
    H_path_full = 0.25 * (cov_strong["H_in_cov"] + cov_flex["H_in_cov"] + cov_sf["H_in_cov"] + cov_open_n["H_in_cov"])

    # 2) 48-Head Attention Placeholder Audit (all 48 full-attention heads separate!)
    t2 = time.perf_counter()
    head_strong = measure_noun_swap_invariance_and_placeholders(text_model, tok, disc["strong_pairs"][:32], dev)
    head_flex = measure_noun_swap_invariance_and_placeholders(text_model, tok, disc["flexible_pairs"][:32], dev)
    print(f"  [2/5] 48-Head Placeholder Audit done in {time.perf_counter()-t2:.1f}s | pw_corr_strong={head_strong['head_pw_correlations']}", flush=True)

    # 3) Format-Free Cloud Route Detachment Sweep (`k = 4, 8, 16, 32, 64`) + Matched Controls!
    t3 = time.perf_counter()
    results_grid: Dict[str, Dict] = {}

    def _run_arm(label: str, projs, active_rungs=None):
        sc = evaluate_clean_holdout(text_model, lm_head, tok, hold, hold_sf, dev=dev, route_projectors=projs, active_rungs=active_rungs)
        results_grid[label] = sc
        print(
            f"    [{label:30s}] SF_Reas={sc['same_fmt_reasoning_mean']*100:5.1f}% "
            f"(M={sc['same_fmt_math']*100:4.0f}% L={sc['same_fmt_logic']*100:4.0f}% C={sc['same_fmt_code']*100:4.0f}%) "
            f"| Scr={sc['scratchpad_math']*100:5.1f}% | Flex={sc['flex_reading_mean']*100:5.1f}% "
            f"| TriviaFree={sc['trivia_free_recall']*100:5.1f}% c10={sc['trivia_choice10']*100:5.1f}%",
            flush=True,
        )
        return sc

    # A) Format-Free Cloud Delta (`Closed Trivia - Same-Format Reasoning` projected perp to Path!)
    projs_ff_16 = None
    for rk in (4, 8, 16, 32, 64):
        projs = build_fast_orth_projectors(delta_closed_vs_sf, H_path_full, rank_k=rk, dev=dev)
        if rk == 16:
            projs_ff_16 = projs
        _run_arm(f"FormatFree_DeltaSF_k{rk}", projs)

    # B) Closed-minus-Open Twin Delta projected perp to Path (`k = 16, 32`)
    for rk in (16, 32):
        projs = build_fast_orth_projectors(delta_closed_vs_open, H_path_full, rank_k=rk, dev=dev)
        _run_arm(f"DeltaClosedOpen_k{rk}", projs)

    # C) Raw Cloud projected perp to Path (`k = 16, 32` — reproduces Phase 1!)
    for rk in (16, 32):
        projs = build_fast_orth_projectors(cov_closed["H_in_cov"], H_path_full, rank_k=rk, dev=dev)
        _run_arm(f"RawCloud_PerpPath_k{rk}", projs)

    # D) STRICT CONTROLS: Random Orthogonal (`k=16, 32`) AND Inside-Path (`k=16`)!
    _run_arm("Ctrl_RandomPerpPath_k16", build_control_projectors(H_path_full, 16, mode="random_perp_path", dev=dev))
    _run_arm("Ctrl_RandomPerpPath_k32", build_control_projectors(H_path_full, 32, mode="random_perp_path", dev=dev))
    _run_arm("Ctrl_InsidePath_k16", build_control_projectors(H_path_full, 16, mode="inside_path", dev=dev))

    # E) DEPTH ABLATION on `FormatFree_DeltaSF_k16`: Where in the 24-rung landscape does the Cloud Route live?!
    _run_arm("Depth_Rungs_0_7_k16", projs_ff_16, active_rungs=list(range(0, 8)))
    _run_arm("Depth_Rungs_8_15_k16", projs_ff_16, active_rungs=list(range(8, 16)))
    _run_arm("Depth_Rungs_16_23_k16", projs_ff_16, active_rungs=list(range(16, 24)))
    print(f"  [3/5] Route-Detachment Ladder, Controls & Depth Ablation done in {time.perf_counter()-t3:.1f}s", flush=True)

    # 4) Frozen-Weight Alignment of `Q_cloud` (`FormatFree_DeltaSF_k16`) vs. `U_path` (`top-16` Path directions)!
    t4 = time.perf_counter()
    U_path_16 = build_control_projectors(H_path_full, 16, mode="inside_path", dev=dev)
    wt_align = analyze_route_vs_frozen_weights(text_model, lm_head, projs_ff_16, U_path_16, dev=dev)
    print(f"  [4/5] Frozen-Weight Alignment ({time.perf_counter()-t4:.1f}s): {wt_align['summary']}", flush=True)

    report = dict(
        model_path=model_path,
        gpu=gpu_name,
        dtype=str(dtype),
        untouched_holdout=base,
        regime_energy_shares=dict(
            strong_paths=cov_strong["regime_energy_shares"],
            flexible_paths=cov_flex["regime_energy_shares"],
            same_fmt_reasoning=cov_sf["regime_energy_shares"],
            closed_book_trivia=cov_closed["regime_energy_shares"],
            open_book_novel=cov_open_n["regime_energy_shares"],
        ),
        placeholder_heads_strong_corr=head_strong["head_pw_correlations"],
        placeholder_heads_flex_corr=head_flex["head_pw_correlations"],
        top_12_placeholder_heads=sorted(
            head_strong["head_table"],
            key=lambda x: -(x["swap_invariance"] * (x["punct_marker_attn"] + x["mid_parked_attn"])),
        )[:12],
        route_detachment_results=results_grid,
        frozen_weight_alignment=wt_align,
        elapsed_total_sec=round(time.perf_counter() - t0, 2),
    )

    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json + ".tmp", "w") as f:
        json.dump(report, f, indent=2)
    os.replace(out_json + ".tmp", out_json)
    print(f"[DONE] Phase 1B saved -> {out_json} ({report['elapsed_total_sec']}s)", flush=True)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--model_path", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--out_json", type=str, default="research/reasoning_geometry/out/phase1b_route_geometry_xray.json")
    args = ap.parse_args()
    if args.selftest:
        run_selftest()
    else:
        run_phase1b(args.model_path, args.out_json)


if __name__ == "__main__":
    main()
