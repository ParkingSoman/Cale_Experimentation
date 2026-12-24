#!/usr/bin/env python3
"""Step 1 — Multi-Dimensional Shape X-Ray (`Qwen3.5-2B`).

ZERO blurry layer-wide weight ovals, ZERO decay-curve sweeps!
Directly measures the literal multi-dimensional geometry of moving thought points across
all 24 layers (0..23) and key word positions (`entity`, `relation`, `final`):
  1. Rail Parallelism (pairwise step-vector alignment within & across families)
  2. True Local Intrinsic Dimension (`TwoNN` + centered Participation Ratio)
  3. Geodesic Curvature & Turning Angles + Divergence (`real` vs `nonsense`, `counterfactual` vs `closed`)
  4. Multi-Position Answer Emergence (is "Tokyo" already born at "Japan" before Layer 15?)
  5. Exact Causal Reality-Check Swaps (`closed_real` <-> `closed_nonsense` at entity vs final, mixer vs MLP)
  6. Compact 2D/3D trail coordinates for literal visual shape plots!
"""
import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(SCRIPT_DIR)
for p in (SCRIPT_DIR, PARENT_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from qwen_loader import load_qwen35_backbone, set_exact_determinism
from prompt_twins import (
    build_encyclopedia_twins,
    build_reasoning_and_everyday_suites,
    verify_disjointness,
)


def _pairwise_cos_mean(X: torch.Tensor) -> float:
    """Mean off-diagonal cosine similarity among rows of X (N, D)."""
    if X.shape[0] < 2:
        return 0.0
    Xf = X.float()
    norms = Xf.norm(dim=-1, keepdim=True)
    valid = norms.squeeze(-1) > 1e-8
    if int(valid.sum().item()) < 2:
        return 0.0
    Xu = Xf[valid] / norms[valid]
    G = Xu @ Xu.T
    N = G.shape[0]
    off = (G.sum() - G.diagonal().sum()) / float(N * (N - 1))
    return round(float(off.item()), 4)


def _participation_ratio_centered(X: torch.Tensor) -> float:
    """Effective dimension (participation ratio) of centered cloud X (N, D)."""
    if X.shape[0] < 3:
        return 1.0
    Xc = X.float() - X.float().mean(dim=0, keepdim=True)
    # Gram trick: N x N eigenvalues equal nonzero eigenvalues of D x D covariance!
    G = Xc @ Xc.T
    ev = torch.linalg.eigvalsh(0.5 * (G + G.T)).clamp_min(0.0)
    s1 = float(ev.sum().item())
    s2 = float(ev.pow(2).sum().item())
    if s2 <= 1e-24:
        return 0.0
    return round((s1 * s1) / s2, 3)


def _twonn_intrinsic_dim(X: torch.Tensor) -> float:
    """Facco et al. (2017) TwoNN estimator of local intrinsic dimension (works on curved manifolds!).
    Uses exact ratio mu_i = r_2(i) / r_1(i) of 2nd to 1st nearest neighbor distances.
    """
    N = X.shape[0]
    if N < 6:
        return 0.0
    Xf = X.float()
    D = torch.cdist(Xf, Xf, p=2)
    D.fill_diagonal_(float("inf"))
    vals, _ = torch.topk(D, k=2, dim=1, largest=False)
    r1 = vals[:, 0]
    r2 = vals[:, 1]
    mask = (r1 > 1e-7) & (r2 > r1)
    if int(mask.sum().item()) < 4:
        return 0.0
    mu = (r2[mask] / r1[mask]).clamp_min(1.0 + 1e-6)
    # MLE for Pareto exponent d: d = n / sum(log(mu_i)), with top-10% outlier trim for stability
    log_mu = torch.log(mu).sort().values
    k_trim = max(4, int(math.floor(0.90 * log_mu.numel())))
    denom = float(log_mu[:k_trim].sum().item())
    if denom <= 1e-12:
        return 0.0
    return round(float(k_trim) / denom, 3)


def _angle_deg(a: torch.Tensor, b: torch.Tensor) -> float:
    na = a.float().norm().item()
    nb = b.float().norm().item()
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    c = float((a.float() @ b.float()).item()) / (na * nb)
    c = max(-1.0, min(1.0, c))
    return round(math.degrees(math.acos(c)), 2)


@torch.no_grad()
def trace_single_prompt(
    text_model: nn.Module,
    token_ids: List[int],
    dev: torch.device,
    positions: Dict[str, int],
) -> Dict[str, Dict[str, torch.Tensor]]:
    """Run one clean forward pass and capture exact residual, mixer-delta, and mlp-delta
    vectors across all 24 layers at the requested token positions.
    """
    n_layers = len(text_model.layers)
    pos_names = list(positions.keys())
    pos_idx = torch.tensor([positions[k] for k in pos_names], dtype=torch.long, device=dev)

    store_in = [None] * n_layers
    store_post_mix = [None] * n_layers
    store_post_mlp = [None] * n_layers
    hooks = []

    def _make_mix_hook(layer_idx: int):
        def _hook(mod, inp, out):
            # out is either Tensor (DeltaNet) or (Tensor, attn_w) (FullAttn)
            t = out[0] if isinstance(out, tuple) else out
            store_post_mix[layer_idx] = t[0, pos_idx, :].detach().float().cpu()
        return _hook

    def _make_layer_hook(layer_idx: int):
        def _hook(mod, inp, out):
            h_in = inp[0]
            h_out = out[0] if isinstance(out, tuple) else out
            store_in[layer_idx] = h_in[0, pos_idx, :].detach().float().cpu()
            store_post_mlp[layer_idx] = h_out[0, pos_idx, :].detach().float().cpu()
        return _hook

    for r, blk in enumerate(text_model.layers):
        mixer = blk.self_attn if hasattr(blk, "self_attn") else blk.linear_attn
        hooks.append(mixer.register_forward_hook(_make_mix_hook(r)))
        hooks.append(blk.register_forward_hook(_make_layer_hook(r)))

    try:
        x = torch.tensor([token_ids], dtype=torch.long, device=dev)
        out = text_model(input_ids=x, use_cache=False)
        final_h = out.last_hidden_state[0, pos_idx, :].detach().float().cpu()
    finally:
        for h in hooks:
            h.remove()

    res: Dict[str, Dict[str, torch.Tensor]] = {}
    for pi, name in enumerate(pos_names):
        h_in_stack = torch.stack([store_in[r][pi] for r in range(n_layers)], dim=0)        # (L, D)
        d_mix_stack = torch.stack([store_post_mix[r][pi] for r in range(n_layers)], dim=0)  # (L, D) — mixer delta directly!
        h_mid_stack = h_in_stack + d_mix_stack
        h_out_stack = torch.stack([store_post_mlp[r][pi] for r in range(n_layers)], dim=0)  # (L, D)
        d_mlp_stack = h_out_stack - h_mid_stack
        res[name] = dict(
            h_emb=h_in_stack[0],           # (D,)
            h_post_mixer=h_mid_stack,      # (L, D)
            h_post_mlp=h_out_stack,        # (L, D)
            delta_mixer=d_mix_stack,       # (L, D)
            delta_mlp=d_mlp_stack,         # (L, D)
            final_normed=final_h[pi],      # (D,)
        )
    return res


@torch.no_grad()
def logit_lens_eval(
    h_vec: torch.Tensor,
    final_norm: nn.Module,
    lm_head: nn.Module,
    gold_tid: int,
    foil_tids: List[int],
    dev: torch.device,
) -> Tuple[float, int]:
    """Compute exact (gold_margin_vs_max_foil, is_choice_top1) via final RMSNorm + lm_head."""
    dt = lm_head.weight.dtype
    x = h_vec.to(device=dev, dtype=dt).unsqueeze(0)
    xn = final_norm(x)
    # Compute ONLY the 1 + len(foils) target logits directly (instantaneous!)
    tids = torch.tensor([gold_tid] + foil_tids, dtype=torch.long, device=dev)
    W_sub = lm_head.weight[tids]  # (K, D)
    logits = (xn @ W_sub.T).squeeze(0).float()
    g_val = float(logits[0].item())
    f_max = float(logits[1:].max().item())
    return g_val - f_max, int(g_val > f_max)


@torch.no_grad()
def run_causal_patch_suite(
    text_model: nn.Module,
    lm_head: nn.Module,
    items: List[Dict],
    dev: torch.device,
) -> Dict:
    """Exact Reality-Check Causal Swaps between token-aligned `closed_real` and `closed_nonsense`.
    Tests BOTH:
      - Sufficiency (`real -> nonsense`): patching ONLY a subset of layers/positions/components
        from `"Japan"` into `"Zarn"` — how much of `"Tokyo"` does it create?
      - Necessity (`nonsense -> real`): replacing ONLY a subset of layers/positions/components
        of `"Japan"` with `"Zarn"` — how much of `"Tokyo"` does it erase?
    Also verifies exact 0.0 self-patch identity (`real -> real`).
    """
    n_layers = len(text_model.layers)

    def _run_and_record_all(ids: List[int]) -> Dict:
        x = torch.tensor([ids], dtype=torch.long, device=dev)
        rec_mix = [None] * n_layers
        rec_mlp = [None] * n_layers
        rec_res_out = [None] * n_layers
        hooks = []
        for r, blk in enumerate(text_model.layers):
            mixer = blk.self_attn if hasattr(blk, "self_attn") else blk.linear_attn
            def _mh(idx):
                def _f(m, i, o):
                    t = o[0] if isinstance(o, tuple) else o
                    rec_mix[idx] = t.detach().clone()
                return _f
            def _lh(idx):
                def _f(m, i, o):
                    t = o[0] if isinstance(o, tuple) else o
                    rec_res_out[idx] = t.detach().clone()
                return _f
            def _mlph(idx):
                def _f(m, i, o):
                    rec_mlp[idx] = o.detach().clone()
                return _f
            hooks.append(mixer.register_forward_hook(_mh(r)))
            hooks.append(blk.mlp.register_forward_hook(_mlph(r)))
            hooks.append(blk.register_forward_hook(_lh(r)))
        try:
            out = text_model(input_ids=x, use_cache=False)
            h_last = out.last_hidden_state[0, -1, :]
        finally:
            for h in hooks:
                h.remove()
        return dict(mix=rec_mix, mlp=rec_mlp, res=rec_res_out, h_last=h_last)

    def _run_patched(
        target_ids: List[int],
        src_rec: Dict,
        component: str,       # "mix" | "mlp" | "res"
        layers: List[int],
        pos_list: List[int],
    ) -> torch.Tensor:
        x = torch.tensor([target_ids], dtype=torch.long, device=dev)
        layer_set = set(layers)
        p_idx = torch.tensor(pos_list, dtype=torch.long, device=dev)
        hooks = []
        for r in layer_set:
            blk = text_model.layers[r]
            if component == "mix":
                mod = blk.self_attn if hasattr(blk, "self_attn") else blk.linear_attn
                def _f(m, i, o, rr=r):
                    if isinstance(o, tuple):
                        t = o[0].clone()
                        t[:, p_idx, :] = src_rec["mix"][rr][:, p_idx, :]
                        return (t,) + o[1:]
                    t = o.clone()
                    t[:, p_idx, :] = src_rec["mix"][rr][:, p_idx, :]
                    return t
                hooks.append(mod.register_forward_hook(_f))
            elif component == "mlp":
                def _f(m, i, o, rr=r):
                    t = o.clone()
                    t[:, p_idx, :] = src_rec["mlp"][rr][:, p_idx, :]
                    return t
                hooks.append(blk.mlp.register_forward_hook(_f))
            elif component == "res":
                def _f(m, i, o, rr=r):
                    if isinstance(o, tuple):
                        t = o[0].clone()
                        t[:, p_idx, :] = src_rec["res"][rr][:, p_idx, :]
                        return (t,) + o[1:]
                    t = o.clone()
                    t[:, p_idx, :] = src_rec["res"][rr][:, p_idx, :]
                    return t
                hooks.append(blk.register_forward_hook(_f))
        try:
            out = text_model(input_ids=x, use_cache=False)
            h_last = out.last_hidden_state[0, -1, :]
        finally:
            for h in hooks:
                h.remove()
        return h_last

    def _score_h(h_last: torch.Tensor, gold_tid: int, foil_tids: List[int]) -> Tuple[float, int]:
        tids = torch.tensor([gold_tid] + foil_tids, dtype=torch.long, device=dev)
        logits = (h_last.unsqueeze(0) @ lm_head.weight[tids].T).squeeze(0).float()
        g = float(logits[0].item())
        fm = float(logits[1:].max().item())
        return g - fm, int(g > fm)

    # Define crisp causal experiments (both Necessity and Sufficiency!)
    specs = [
        # Entity-span MLP (where early/mid encyclopedia attributes may be written onto "Japan"!)
        ("NEC_ent_mlp_L0_7", "nec", "mlp", list(range(0, 8)), "entity"),
        ("NEC_ent_mlp_L8_14", "nec", "mlp", list(range(8, 15)), "entity"),
        ("NEC_ent_mlp_L0_14", "nec", "mlp", list(range(0, 15)), "entity"),
        ("NEC_ent_mlp_L15_23", "nec", "mlp", list(range(15, 24)), "entity"),
        ("NEC_ent_mix_L0_14", "nec", "mix", list(range(0, 15)), "entity"),
        ("NEC_ent_res_after_L14", "nec", "res", [14], "entity"),
        # Final-token Mixers & MLPs (where Layers 15-20 pull the answer!)
        ("NEC_final_mix_L0_14", "nec", "mix", list(range(0, 15)), "final"),
        ("NEC_final_mix_L15_20", "nec", "mix", list(range(15, 21)), "final"),
        ("NEC_final_mix_L15_23", "nec", "mix", list(range(15, 24)), "final"),
        ("NEC_final_mlp_L0_14", "nec", "mlp", list(range(0, 15)), "final"),
        ("NEC_final_mlp_L15_23", "nec", "mlp", list(range(15, 24)), "final"),
        # Sufficiency: can we INJECT "Tokyo" into "Zarn"?!
        ("SUF_ent_res_after_L0", "suf", "res", [0], "entity"),
        ("SUF_ent_res_after_L7", "suf", "res", [7], "entity"),
        ("SUF_ent_res_after_L14", "suf", "res", [14], "entity"),
        ("SUF_ent_mlp_L0_14", "suf", "mlp", list(range(0, 15)), "entity"),
        ("SUF_ent_mlp_L0_23", "suf", "mlp", list(range(0, 24)), "entity"),
        ("SUF_final_mix_L15_20", "suf", "mix", list(range(15, 21)), "final"),
        ("SUF_final_mix_L15_23", "suf", "mix", list(range(15, 24)), "final"),
        ("SUF_final_mlp_L15_23", "suf", "mlp", list(range(15, 24)), "final"),
        # Single-layer fine scan for final_mix at L14..23 (Necessity)
    ] + [(f"NEC_final_mix_L{r}", "nec", "mix", [r], "final") for r in range(14, 24)]

    accum = {name: dict(margins=[], c10=[]) for name, *_ in specs}
    base_real_m, base_real_c = [], []
    base_non_m, base_non_c = [], []
    self_patch_max_err = 0.0

    for idx, it in enumerate(items):
        rec_real = _run_and_record_all(it["closed_real_ids"])
        rec_non = _run_and_record_all(it["closed_nonsense_ids"])

        if idx == 0:
            # Verify exact 0.0 self-patch identity!
            h_self = _run_patched(it["closed_real_ids"], rec_real, "mix", [15, 16, 17, 19, 20], [it["final_pos"]])
            self_patch_max_err = float((h_self - rec_real["h_last"]).abs().max().item())

        mr, cr = _score_h(rec_real["h_last"], it["gold_tid"], it["foil_tids"])
        mn, cn = _score_h(rec_non["h_last"], it["gold_tid"], it["foil_tids"])
        base_real_m.append(mr)
        base_real_c.append(cr)
        base_non_m.append(mn)
        base_non_c.append(cn)

        ent_pos = list(range(it["entity_span"][0], it["entity_span"][1]))
        fin_pos = [it["final_pos"]]

        for name, mode, comp, layers, pos_kind in specs:
            plist = ent_pos if pos_kind == "entity" else fin_pos
            if mode == "nec":
                h_p = _run_patched(it["closed_real_ids"], rec_non, comp, layers, plist)
            else:
                h_p = _run_patched(it["closed_nonsense_ids"], rec_real, comp, layers, plist)
            mp, cp = _score_h(h_p, it["gold_tid"], it["foil_tids"])
            accum[name]["margins"].append(mp)
            accum[name]["c10"].append(cp)

    br_m = sum(base_real_m) / len(base_real_m)
    bn_m = sum(base_non_m) / len(base_non_m)
    gap = max(1e-6, br_m - bn_m)

    summary = dict(
        self_patch_max_err=self_patch_max_err,
        base_real_margin=round(br_m, 3),
        base_real_c10=round(sum(base_real_c) / len(base_real_c), 4),
        base_nonsense_margin=round(bn_m, 3),
        base_nonsense_c10=round(sum(base_non_c) / len(base_non_c), 4),
        interventions={},
    )
    for name, mode, comp, layers, pos_kind in specs:
        mm = sum(accum[name]["margins"]) / len(accum[name]["margins"])
        mc = sum(accum[name]["c10"]) / len(accum[name]["c10"])
        if mode == "nec":
            frac_erased = (br_m - mm) / gap
            summary["interventions"][name] = dict(
                mode=mode, component=comp, pos=pos_kind,
                margin=round(mm, 3), c10=round(mc, 4),
                frac_erased=round(frac_erased, 4),
            )
        else:
            frac_restored = (mm - bn_m) / gap
            summary["interventions"][name] = dict(
                mode=mode, component=comp, pos=pos_kind,
                margin=round(mm, 3), c10=round(mc, 4),
                frac_restored=round(frac_restored, 4),
            )
    return summary


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--out_json", default="research/reasoning_geometry/shape_atlas/out/step1_shape_xray.json")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    disj = verify_disjointness()
    set_exact_determinism()
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    text_model, lm_head, tok, cfg, dtype = load_qwen35_backbone(args.model_path, dev)
    n_layers = len(text_model.layers)

    disc_twins = build_encyclopedia_twins(tok, split="discovery")
    suites = build_reasoning_and_everyday_suites(tok)
    if args.smoke:
        disc_twins = disc_twins[:6]
        for k in suites:
            suites[k] = suites[k][:6]

    print(f"[Step 1] Loaded {args.model_path} on {dev} ({dtype}), {len(disc_twins)} discovery twins, disjoint={disj}", flush=True)

    # -------------------------------------------------------------------------
    # 1) Trace ALL trajectories across all 24 layers
    # -------------------------------------------------------------------------
    traces_enc = dict(closed_real=[], closed_nonsense=[], open_novel=[], open_counterfactual=[])
    for it in disc_twins:
        traces_enc["closed_real"].append(
            trace_single_prompt(
                text_model, it["closed_real_ids"], dev,
                dict(entity=it["entity_last_pos"], relation=it["relation_last_pos"], final=it["final_pos"]),
            )
        )
        traces_enc["closed_nonsense"].append(
            trace_single_prompt(
                text_model, it["closed_nonsense_ids"], dev,
                dict(entity=it["entity_last_pos"], relation=it["relation_last_pos"], final=it["final_pos"]),
            )
        )
        traces_enc["open_novel"].append(
            trace_single_prompt(
                text_model, it["open_novel_ids"], dev,
                dict(entity=it["on_ent_q_last_pos"], ctx_ans=it["on_ctx_ans_pos"], final=it["on_final_pos"]),
            )
        )
        traces_enc["open_counterfactual"].append(
            trace_single_prompt(
                text_model, it["open_counterfactual_ids"], dev,
                dict(entity=it["oc_ent_q_last_pos"], ctx_ans=it["oc_ctx_ans_pos"], final=it["oc_final_pos"]),
            )
        )

    traces_other = {k: [] for k in suites}
    for k, items in suites.items():
        for it in items:
            traces_other[k].append(trace_single_prompt(text_model, it["ids"], dev, dict(final=it["final_pos"])))

    # -------------------------------------------------------------------------
    # 2) Multi-Position Answer Emergence (entity vs relation vs final, L0..23)
    #    PLUS Counterfactual Fork ("Otter" vs "Tokyo" at every layer!)
    # -------------------------------------------------------------------------
    final_norm = text_model.norm
    pos_emergence = {pos_k: [] for pos_k in ("entity", "relation", "final")}
    cf_fork = []

    for r in range(n_layers):
        mixer_type = "full_attn" if hasattr(text_model.layers[r], "self_attn") else "deltanet"
        for pos_k in ("entity", "relation", "final"):
            m_mix_l, c_mix_l, m_mlp_l, c_mlp_l = [], [], [], []
            for it, tr in zip(disc_twins, traces_enc["closed_real"]):
                mm, cm = logit_lens_eval(tr[pos_k]["h_post_mixer"][r], final_norm, lm_head, it["gold_tid"], it["foil_tids"], dev)
                ml, cl = logit_lens_eval(tr[pos_k]["h_post_mlp"][r], final_norm, lm_head, it["gold_tid"], it["foil_tids"], dev)
                m_mix_l.append(mm); c_mix_l.append(cm)
                m_mlp_l.append(ml); c_mlp_l.append(cl)
            pos_emergence[pos_k].append(
                dict(
                    rung=r, mixer=mixer_type,
                    post_mixer_margin=round(sum(m_mix_l) / len(m_mix_l), 3),
                    post_mixer_c10=round(sum(c_mix_l) / len(c_mix_l), 4),
                    post_mlp_margin=round(sum(m_mlp_l) / len(m_mlp_l), 3),
                    post_mlp_c10=round(sum(c_mlp_l) / len(c_mlp_l), 4),
                )
            )
        # Counterfactual fork at final_pos: compare novel_ans ("Otter") vs memorized gold ("Tokyo")!
        cf_read_m, cf_mem_m, cf_read_wins = [], [], []
        for it, tr in zip(disc_twins, traces_enc["open_counterfactual"]):
            # Compute logits for [novel_tid, gold_tid] + foils
            h_v = tr["final"]["h_post_mlp"][r].to(device=dev, dtype=lm_head.weight.dtype).unsqueeze(0)
            xn = final_norm(h_v)
            tids = torch.tensor([it["novel_tid"], it["gold_tid"]] + it["foil_tids"], dtype=torch.long, device=dev)
            lg = (xn @ lm_head.weight[tids].T).squeeze(0).float()
            nov_l, mem_l, foil_max = float(lg[0].item()), float(lg[1].item()), float(lg[2:].max().item())
            cf_read_m.append(nov_l - foil_max)
            cf_mem_m.append(mem_l - foil_max)
            cf_read_wins.append(int(nov_l > mem_l))
        cf_fork.append(
            dict(
                rung=r, mixer=mixer_type,
                read_vs_foil_margin=round(sum(cf_read_m) / len(cf_read_m), 3),
                mem_vs_foil_margin=round(sum(cf_mem_m) / len(cf_mem_m), 3),
                read_beats_mem_rate=round(sum(cf_read_wins) / len(cf_read_wins), 4),
            )
        )

    # -------------------------------------------------------------------------
    # 3) Multi-Dimensional Shape Invariants Across All 24 Layers
    #    (Parallelism, Local Intrinsic Dimension TwoNN, PR, Turning Angle, Divergence)
    # -------------------------------------------------------------------------
    families_final = {
        "logic": traces_other["logic"],
        "math": traces_other["math"],
        "code": traces_other["code"],
        "everyday": traces_other["everyday"],
        "open_novel": traces_enc["open_novel"],
        "open_counterfactual": traces_enc["open_counterfactual"],
        "closed_real": traces_enc["closed_real"],
        "closed_nonsense": traces_enc["closed_nonsense"],
    }

    shape_by_family: Dict[str, List[Dict]] = {}
    for fam_name, tr_list in families_final.items():
        rows = []
        for r in range(n_layers):
            H = torch.stack([t["final"]["h_post_mlp"][r] for t in tr_list], dim=0)
            DM = torch.stack([t["final"]["delta_mixer"][r] for t in tr_list], dim=0)
            DL = torch.stack([t["final"]["delta_mlp"][r] for t in tr_list], dim=0)
            DT = DM + DL
            if r + 1 < n_layers:
                DT_next = torch.stack([t["final"]["delta_mixer"][r + 1] + t["final"]["delta_mlp"][r + 1] for t in tr_list], dim=0)
                turn_deg = sum(_angle_deg(DT[i], DT_next[i]) for i in range(len(tr_list))) / len(tr_list)
            else:
                turn_deg = 0.0
            rows.append(
                dict(
                    rung=r,
                    state_twonn=_twonn_intrinsic_dim(H),
                    state_pr=_participation_ratio_centered(H),
                    state_cos=_pairwise_cos_mean(H),
                    dmix_cos=_pairwise_cos_mean(DM),
                    dmlp_cos=_pairwise_cos_mean(DL),
                    dtot_cos=_pairwise_cos_mean(DT),
                    dmix_pr=_participation_ratio_centered(DM),
                    dmlp_pr=_participation_ratio_centered(DL),
                    dmix_norm=round(float(DM.norm(dim=-1).mean().item()), 3),
                    dmlp_norm=round(float(DL.norm(dim=-1).mean().item()), 3),
                    turn_deg=round(turn_deg, 2),
                )
            )
        shape_by_family[fam_name] = rows

    # Pure Encyclopedia Kick Geometry: `enc_diff = closed_real - closed_nonsense` at BOTH entity_pos & final_pos!
    # Also measure WITHIN-CAPITAL parallelism vs ALL-30 parallelism to see if facts are isolated spikes!
    cap_idx = [i for i, it in enumerate(disc_twins) if it["family"] == "capital"]
    enc_kick_geometry = {"entity": [], "final": []}
    for pos_k in ("entity", "final"):
        for r in range(n_layers):
            H_r = torch.stack([t[pos_k]["h_post_mlp"][r] for t in traces_enc["closed_real"]], dim=0)
            H_n = torch.stack([t[pos_k]["h_post_mlp"][r] for t in traces_enc["closed_nonsense"]], dim=0)
            DM_r = torch.stack([t[pos_k]["delta_mixer"][r] for t in traces_enc["closed_real"]], dim=0)
            DM_n = torch.stack([t[pos_k]["delta_mixer"][r] for t in traces_enc["closed_nonsense"]], dim=0)
            DL_r = torch.stack([t[pos_k]["delta_mlp"][r] for t in traces_enc["closed_real"]], dim=0)
            DL_n = torch.stack([t[pos_k]["delta_mlp"][r] for t in traces_enc["closed_nonsense"]], dim=0)

            diff_h = H_r - H_n
            diff_dm = DM_r - DM_n
            diff_dl = DL_r - DL_n
            rel_div = float((diff_h.norm(dim=-1) / H_n.norm(dim=-1).clamp_min(1e-6)).mean().item())
            dm_div = float((diff_dm.norm(dim=-1) / DM_n.norm(dim=-1).clamp_min(1e-6)).mean().item())
            dl_div = float((diff_dl.norm(dim=-1) / DL_n.norm(dim=-1).clamp_min(1e-6)).mean().item())

            # Compare parallelism of `diff_h` across ALL facts vs within Capitals only
            cap_cos_h = _pairwise_cos_mean(diff_h[cap_idx]) if len(cap_idx) >= 2 else 0.0
            cap_cos_dm = _pairwise_cos_mean(diff_dm[cap_idx]) if len(cap_idx) >= 2 else 0.0
            cap_cos_dl = _pairwise_cos_mean(diff_dl[cap_idx]) if len(cap_idx) >= 2 else 0.0

            enc_kick_geometry[pos_k].append(
                dict(
                    rung=r,
                    rel_div_h=round(rel_div, 4),
                    rel_div_dmix=round(dm_div, 4),
                    rel_div_dmlp=round(dl_div, 4),
                    diff_h_norm=round(float(diff_h.norm(dim=-1).mean().item()), 3),
                    diff_dmix_norm=round(float(diff_dm.norm(dim=-1).mean().item()), 3),
                    diff_dmlp_norm=round(float(diff_dl.norm(dim=-1).mean().item()), 3),
                    diff_h_cos_all=_pairwise_cos_mean(diff_h),
                    diff_h_cos_capitals=cap_cos_h,
                    diff_dmix_cos_all=_pairwise_cos_mean(diff_dm),
                    diff_dmix_cos_capitals=cap_cos_dm,
                    diff_dmlp_cos_all=_pairwise_cos_mean(diff_dl),
                    diff_dmlp_cos_capitals=cap_cos_dl,
                    diff_h_pr=_participation_ratio_centered(diff_h),
                    diff_h_twonn=_twonn_intrinsic_dim(diff_h),
                    diff_dmix_pr=_participation_ratio_centered(diff_dm),
                    diff_dmlp_pr=_participation_ratio_centered(diff_dl),
                )
            )

    # -------------------------------------------------------------------------
    # 4) Exact Causal Reality-Check Swaps (closed_real <-> closed_nonsense)
    # -------------------------------------------------------------------------
    print("[Step 1] Running exact causal reality-check swaps...", flush=True)
    causal_swaps = run_causal_patch_suite(text_model, lm_head, disc_twins, dev)

    # -------------------------------------------------------------------------
    # 5) Compact 2D Visual Trail Projections (Joint PCA on unit-normalized layer states
    #    at final_pos across key layers + full 24-layer mean trails for plotting!)
    # -------------------------------------------------------------------------
    vis_fams = ["logic", "math", "code", "open_novel", "open_counterfactual", "closed_real", "closed_nonsense", "everyday"]
    # Stack unit-normalized vectors at layers [3, 7, 11, 14, 15, 16, 17, 19, 20, 23] AND all 24 layers mean trails
    all_vecs = []
    meta_idx = []
    for fam in vis_fams:
        for pi, tr in enumerate(families_final[fam]):
            H = tr["final"]["h_post_mlp"]  # (24, D)
            Hu = H / H.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            all_vecs.append(Hu)
            meta_idx.append((fam, pi))
    X_all = torch.cat(all_vecs, dim=0)  # (N_tot * 24, D)
    X_mean = X_all.mean(dim=0, keepdim=True)
    Xc = X_all - X_mean
    # Fast top-3 SVD via randomized/low-rank SVD
    U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
    V3 = Vh[:3].T  # (D, 3)
    var_exp = (S[:3].pow(2) / S.pow(2).sum().clamp_min(1e-12)).tolist()

    # Also compute a dedicated Late-Layer (L15..20) PCA on `final_pos` states to show the literal fork!
    late_vecs = []
    for fam in vis_fams:
        for tr in families_final[fam]:
            H = tr["final"]["h_post_mlp"][14:24]
            Hu = H / H.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            late_vecs.append(Hu)
    XL = torch.cat(late_vecs, dim=0)
    XL_mean = XL.mean(dim=0, keepdim=True)
    _, SL, VhL = torch.linalg.svd(XL - XL_mean, full_matrices=False)
    VL3 = VhL[:3].T
    late_var_exp = (SL[:3].pow(2) / SL.pow(2).sum().clamp_min(1e-12)).tolist()

    # Store compact per-item trails (24 x 3) rounded to 3 decimals
    vis_trails_all = {fam: [] for fam in vis_fams}
    vis_trails_late = {fam: [] for fam in vis_fams}
    for fam in vis_fams:
        for tr in families_final[fam]:
            H = tr["final"]["h_post_mlp"]
            Hu = H / H.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            c_all = ((Hu - X_mean) @ V3).tolist()
            c_late = ((Hu[14:24] - XL_mean) @ VL3).tolist()
            vis_trails_all[fam].append([[round(v, 3) for v in row] for row in c_all])
            vis_trails_late[fam].append([[round(v, 3) for v in row] for row in c_late])

    # Also save 3D PCA of the pure `enc_kick = real - nonsense` vectors at L14 (entity) & L19 (final)
    diff_ent_14 = torch.stack([tr_r["entity"]["h_post_mlp"][14] - tr_n["entity"]["h_post_mlp"][14]
                               for tr_r, tr_n in zip(traces_enc["closed_real"], traces_enc["closed_nonsense"])], dim=0)
    diff_fin_19 = torch.stack([tr_r["final"]["h_post_mlp"][19] - tr_n["final"]["h_post_mlp"][19]
                               for tr_r, tr_n in zip(traces_enc["closed_real"], traces_enc["closed_nonsense"])], dim=0)
    def _pca3_pts(M: torch.Tensor) -> Tuple[List[List[float]], List[float]]:
        Mu = M / M.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        Mc = Mu - Mu.mean(dim=0, keepdim=True)
        _, s, vh = torch.linalg.svd(Mc, full_matrices=False)
        pts = (Mc @ vh[:3].T).tolist()
        ve = (s[:3].pow(2) / s.pow(2).sum().clamp_min(1e-12)).tolist()
        return [[round(v, 3) for v in row] for row in pts], [round(v, 4) for v in ve]

    pts_ent14, ve_ent14 = _pca3_pts(diff_ent_14)
    pts_fin19, ve_fin19 = _pca3_pts(diff_fin_19)

    out_obj = dict(
        model_path=args.model_path,
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else str(dev),
        dtype=str(dtype),
        disjointness=disj,
        n_discovery_twins=len(disc_twins),
        entity_families=[it["family"] for it in disc_twins],
        entity_labels=[f"{it['entity']}->{it['gold'].strip()}" for it in disc_twins],
        pos_emergence=pos_emergence,
        counterfactual_fork=cf_fork,
        shape_by_family=shape_by_family,
        enc_kick_geometry=enc_kick_geometry,
        causal_swaps=causal_swaps,
        vis_pca_all24=dict(var_explained=[round(v, 4) for v in var_exp], trails=vis_trails_all),
        vis_pca_late14_23=dict(var_explained=[round(v, 4) for v in late_var_exp], trails=vis_trails_late),
        vis_enc_cloud_ent14=dict(var_explained=ve_ent14, pts=pts_ent14),
        vis_enc_cloud_fin19=dict(var_explained=ve_fin19, pts=pts_fin19),
        elapsed_sec=round(time.perf_counter() - t0, 2),
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out_obj, f, indent=2)
    print(f"[Step 1] DONE in {out_obj['elapsed_sec']}s -> {args.out_json}", flush=True)
    print("  Self-patch max err:", causal_swaps["self_patch_max_err"], flush=True)
    print("  Key Causal Swaps:", flush=True)
    for k in ["NEC_ent_mlp_L0_7", "NEC_ent_mlp_L8_14", "NEC_ent_mlp_L0_14", "NEC_ent_res_after_L14",
              "NEC_final_mix_L15_20", "NEC_final_mix_L15_23", "NEC_final_mlp_L15_23",
              "SUF_ent_res_after_L14", "SUF_ent_mlp_L0_14", "SUF_final_mix_L15_20"]:
        print(f"    {k:24s}: {causal_swaps['interventions'][k]}", flush=True)


if __name__ == "__main__":
    main()
