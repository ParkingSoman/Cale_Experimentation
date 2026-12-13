#!/usr/bin/env python3
"""Stage 5B: 100% Pure Static-Weight Core-vs-Bloat Act-1 Purification + Zero-Fitting 40L Survival Curve (`stage5b_pure_static_act1_xray_and_collapse.py`).

STRICT ZERO-FITTING DISCIPLINE:
  - ZERO token walks! ZERO self-generated rollouts! ZERO Cholesky ridge regression!
  - ZERO human text, ZERO SGD, ZERO quantization, ALL 40 layers alive, `no_dc == 0.0`, `det == 0.0`!

Follows Stage 5A's two huge pure-geometry discoveries:
  1. `Act2_DirectStatic_K2048` (`11.27B -> 176M`, ZERO fitting!) beat every ridge-fitted Act-2 model on natural
     conversation (`CoffeeCroissant $0.50`, `Python r4=0.025`, `RateLimiter r4=0.064`, `KnightsLiars`, `OB n=26 r4=0.00`,
     `0/5` trivia!). Here we add exact static `||d_col||` + explicit `Q_ctrl_ext` digit/operator weighting to cure
     its remaining `7*2=10` / `10-3=5` arithmetic slips!
  2. `A5_StaticWembLaser_ALL_L00_25` (100% static weights, ZERO forward passes!) jumped `REAS` to **`66.7% (m=+1.58)`**
     — BEATING Raw 35B (`55.6%, m=+1.50`) — even with unnormalized `W_emb` dot products!
     Here we:
       - Live-test `A5_StaticWembLaser_ALL_L00_25` immediately.
       - Compute **EXACT unit-cosine `W_emb_hat @ g_hat`** & **Static Router `W_emb_hat @ R_e`** separating
         Qwen4's `248,320` static vocab rows into **Core Structural/ASCII (`V_core`)** vs. **Multilingual/Non-ASCII
         (`V_non_ascii`, ~120.5k rows!) + High-Norm Rare Entities (`V_rare`)** — **0 forward passes!**
       - Measure how many of the `256` experts and `131,072` neurons per layer in `L00-L25` are purely
         **Multilingual/CJK/Rare-Entity Bloat** vs. **Core Reasoning**!
       - Test **100% ZERO-FITTING Direct Static Weight Survival on Act 1 (`L00-L25`)** ranked by pure static
         Core-vs-Bloat + static weight norm (`||g|| * ||u|| * ||d||`, NOT broken `A4` GroupSym Wiener!) at
         `50% / 25% / 12.5% / 6.25%` survival + **expert-level pure-static pruning** (`192 / 128 / 64 / 32` of 256 experts!)!
       - Also verify **100% ZERO-WALK Pure Bare-ID `P_ctx`-Weighted Backbone SVD** (using Stage 1's cached `P_ctx` — ZERO walks/rollouts!).
"""
from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
for _p in (
    str(THIS_DIR),
    str(LAB_DIR / "zero_text_stream"),
    str(LAB_DIR / "local_mac_lab"),
    str(LAB_DIR / "geometry_canvas"),
    str(LAB_DIR / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from honest_eval import (  # noqa: E402
    build_honest_42_probes,
    evaluate_42_probes_exact,
    evaluate_live_socratic_8,
    set_exact_det,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402
from stage3_final_audit_and_natural_socratic import run_natural_socratic_for_model  # noqa: E402
from stage4a_e2plus_bugfix_0tok import build_continuous_static_dn_masks  # noqa: E402
from stage5a_purify_act1_and_static_collapse_40L import (  # noqa: E402
    build_continuous_static_wemb_attenuator,
    build_direct_static_survival_mask,
    make_composed_40L_moe_fn,
)
from zero_token_ops import (  # noqa: E402
    MoEPurifySpec,
    fold_ctrl_protected_dn_out_proj,
    make_purified_moe_fn,
)


# ---------------------------------------------------------------------------
# 1. 100% Static Unit-Cosine `W_emb_hat` Core-ASCII vs. Multilingual/Rare Scan (0 Forward Passes!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_static_core_vs_bloat_map(
    engine: Any,
    lmin: int = 0,
    lmax: int = 25,
) -> Dict[str, Any]:
    """100% static weight algebra (`0` forward passes!): classify every Act-1 neuron AND every Act-1 expert
    into **Core ASCII/Code/Math/Control** vs. **Multilingual/Non-ASCII + High-Norm Rare-Entity Bloat**!

    Computes directly from static `W_emb` (`[248320, 2048]`):
      - `S_core = (1/|V_core|) W_emb_hat[V_core]^T W_emb_hat[V_core]` (low/med-norm printable ASCII + control tokens!)
      - `S_nonasc = (1/|V_nonasc|) W_emb_hat[V_nonasc]^T W_emb_hat[V_nonasc]` (~120.5k CJK/Arabic/Cyrillic rows!)
      - `S_rare = (1/|V_rare|) W_emb_hat[V_rare]^T W_emb_hat[V_rare]` (top-25% norm rare proper-noun/entity ASCII rows!)
    For EVERY neuron `(L, e, j)` in `L00..L25`:
      - `core_rayleigh`: `(g_hat^T S_core g_hat) / (g_hat^T (S_nonasc + S_rare) g_hat)`
      - `max_cos_core` vs `max_cos_bloat`: exact unit-cosine peak on `V_core` vs `V_nonasc U V_rare`!
      - `w_frob`: exact static weight Frobenius norm `||g|| * ||u|| * ||d||`!
    For EVERY router expert `W_router[L, e]` (`256` experts):
      - `exp_core_vs_nonasc`: exact static router affinity to Core ASCII vs Non-ASCII Multilingual tokens!
    """
    from zt_engine_utils import dequant_chunks_any  # noqa: E402

    t0 = time.time()
    dev = engine.device
    D = int(engine.D)
    V = int(engine.V)
    tok = engine.tokenizer

    W_emb_f = engine.embed_tokens.weight.float()  # [V, D]
    emb_norms = W_emb_f.norm(dim=1).cpu()
    W_emb_hat = (W_emb_f / W_emb_f.norm(dim=1, keepdim=True).clamp_min(1e-8)).to(torch.bfloat16)  # [V, D] unit norm!

    # Partition static vocabulary rows cleanly (`0` human text, strictly tokenizer character set & static weight norm!)
    is_ascii = torch.zeros(V, dtype=torch.bool)
    for tid in range(V):
        dec = tok.decode([tid], skip_special_tokens=False)
        if dec and all((32 <= ord(c) < 127) or c in ("\n", "\t", "\r") for c in dec):
            is_ascii[tid] = True
    # Ensure special chat control tokens are ALWAYS in core!
    for s_tok in ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"):
        tid = tok.convert_tokens_to_ids(s_tok)
        if isinstance(tid, int) and 0 <= tid < V:
            is_ascii[tid] = True

    asc_norms = emb_norms[is_ascii]
    q70_asc = float(torch.quantile(asc_norms, 0.70).item())
    core_mask = is_ascii & (emb_norms <= q70_asc)
    rare_asc_mask = is_ascii & (emb_norms > q70_asc)
    nonasc_mask = ~is_ascii

    core_idx = torch.nonzero(core_mask, as_tuple=False).squeeze(-1).to(dev)
    rare_idx = torch.nonzero(rare_asc_mask, as_tuple=False).squeeze(-1).to(dev)
    nonasc_idx = torch.nonzero(nonasc_mask, as_tuple=False).squeeze(-1).to(dev)
    print(
        f"  [Static Vocab Partition] V_core={int(core_idx.numel())} | V_rare_asc={int(rare_idx.numel())} | "
        f"V_non_ascii={int(nonasc_idx.numel())} (total={V})",
        flush=True,
    )

    # Exact 2048x2048 static unit-cosine covariance matrices (100% static weights, 0 forward passes!)
    W_core_f = W_emb_hat.index_select(0, core_idx).float()
    W_rare_f = W_emb_hat.index_select(0, rare_idx).float()
    W_non_f = W_emb_hat.index_select(0, nonasc_idx).float()
    S_core = (W_core_f.T @ W_core_f) / float(W_core_f.shape[0])
    S_rare = (W_rare_f.T @ W_rare_f) / float(W_rare_f.shape[0])
    S_non = (W_non_f.T @ W_non_f) / float(W_non_f.shape[0])
    S_bloat = 0.5 * (S_rare + S_non)
    del W_core_f, W_rare_f, W_non_f

    # Stratified 8192-row unit matrices for exact fast peak cosine (max_cos_core vs max_cos_nonasc vs max_cos_rare)
    Wc_sub = W_emb_hat.index_select(0, core_idx[torch.linspace(0, len(core_idx) - 1, min(16384, len(core_idx)), device=dev).long()])
    Wn_sub = W_emb_hat.index_select(0, nonasc_idx[torch.linspace(0, len(nonasc_idx) - 1, min(16384, len(nonasc_idx)), device=dev).long()])
    Wr_sub = W_emb_hat.index_select(0, rare_idx[torch.linspace(0, len(rare_idx) - 1, min(16384, len(rare_idx)), device=dev).long()])

    core_ratio_dict: Dict[int, torch.Tensor] = {}
    cos_margin_dict: Dict[int, torch.Tensor] = {}
    wfrob_dict: Dict[int, torch.Tensor] = {}
    exp_core_score: Dict[int, torch.Tensor] = {}
    diag: Dict[str, Any] = {}

    for L in range(lmin, lmax + 1):
        # 1. Exact static router Core-vs-NonASCII score for all 256 experts!
        rw = engine.layers[L].mlp.gate.weight.float()  # [256, D]
        rw_hat = rw / rw.norm(dim=1, keepdim=True).clamp_min(1e-8)
        e_core = (rw_hat @ S_core * rw_hat).sum(dim=1)
        e_non = (rw_hat @ S_non * rw_hat).sum(dim=1)
        e_rare = (rw_hat @ S_rare * rw_hat).sum(dim=1)
        exp_sc = (e_core / (0.5 * e_non + 0.5 * e_rare).clamp_min(1e-8)).cpu()
        exp_core_score[L] = exp_sc

        # 2. Exact static per-neuron Core-vs-Bloat Rayleigh + Unit-Cosine Margin + Static Frobenius norm!
        chunks = dequant_chunks_any(engine.moe_nf4[L], dev)
        cr_all = torch.zeros(256 * 512, dtype=torch.float32, device=dev)
        cm_all = torch.zeros(256 * 512, dtype=torch.float32, device=dev)
        wf_all = torch.zeros(256 * 512, dtype=torch.float32, device=dev)
        for ch in chunks:
            e0, e1 = int(ch["e0"]), int(ch["e1"])
            be = e1 - e0
            gf = ch["g_full"].float().reshape(be * 512, D)
            uf = ch["u_full"].float().reshape(be * 512, D)
            df = ch["dn_full"].float()  # [be, D, 512]
            wf = (gf.norm(dim=1) * uf.norm(dim=1) * df.norm(dim=1).reshape(-1))
            g_hat = gf / gf.norm(dim=1, keepdim=True).clamp_min(1e-8)

            rc = (g_hat @ S_core * g_hat).sum(dim=1)
            rb = (g_hat @ S_bloat * g_hat).sum(dim=1)
            cr = rc / rb.clamp_min(1e-8)

            gh_b = g_hat.to(torch.bfloat16)
            # Chunked max cosine against core vs bloat
            mc_c = torch.empty(be * 512, dtype=torch.float32, device=dev)
            mc_b = torch.empty(be * 512, dtype=torch.float32, device=dev)
            for s0 in range(0, be * 512, 4096):
                s1 = min(s0 + 4096, be * 512)
                g_s = gh_b[s0:s1]
                mc_c[s0:s1] = (g_s @ Wc_sub.T).max(dim=1).values.float()
                mc_n = (g_s @ Wn_sub.T).max(dim=1).values.float()
                mc_r = (g_s @ Wr_sub.T).max(dim=1).values.float()
                mc_b[s0:s1] = torch.maximum(mc_n, mc_r)

            base = e0 * 512
            cr_all[base : base + be * 512] = cr
            cm_all[base : base + be * 512] = mc_c - mc_b
            wf_all[base : base + be * 512] = wf
            del gf, uf, df, g_hat, gh_b
        del chunks

        core_ratio_dict[L] = cr_all.view(256, 512).cpu().to(torch.float16).contiguous()
        cos_margin_dict[L] = cm_all.view(256, 512).cpu().to(torch.float16).contiguous()
        wfrob_dict[L] = wf_all.view(256, 512).cpu().to(torch.float16).contiguous()
        diag[f"L{L:02d}"] = {
            "exp_core_ratio_min_med_max": [round(float(exp_sc.min()), 2), round(float(exp_sc.median()), 2), round(float(exp_sc.max()), 2)],
            "n_exp_bloat_lt09": int((exp_sc < 0.90).sum().item()),
            "frac_neuron_bloat_cos": round(float((cm_all < 0.0).float().mean().item()), 3),
            "frac_neuron_bloat_ray": round(float((cr_all < 0.95).float().mean().item()), 3),
        }
    torch.cuda.empty_cache()
    print(f"  [Static Core-vs-Bloat Scan L{lmin:02d}-L{lmax:02d}] Done in {time.time() - t0:.1f}s (0 forward passes!)", flush=True)
    return {
        "core_ratio": core_ratio_dict,
        "cos_margin": cos_margin_dict,
        "wfrob": wfrob_dict,
        "exp_core_score": exp_core_score,
        "diag": diag,
    }


def _run_smoke() -> None:
    set_exact_det()
    # Verify balanced expert + neuron static survival scoring shape
    s = torch.randn(256, 512).abs()
    m = build_direct_static_survival_mask(s, keep_k=1024)
    assert int(m.sum().item()) == 1024
    print("[stage5b_pure_static_act1_xray_and_collapse SMOKE PASS] Pure-static survival primitives verified!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/vp_out")
    args = ap.parse_args()

    if args.smoke:
        _run_smoke()
        return

    set_exact_det()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    ob = torch.load(out_dir / "stage4a_e2plus_oracle.pt", map_location="cpu", weights_only=False)
    st1 = torch.load(out_dir / "stage1_vector_stats.pt", map_location="cpu", weights_only=False)
    s5a = torch.load(out_dir / "stage5a_act1_0tok_stats.pt", map_location="cpu", weights_only=False)
    T = st1["tensors"]

    from zt_engine_utils import load_engine_adaptive  # noqa: E402

    print("[Stage 5B] Loading 40L engine + algebraic CleanDN285 fold (ZERO walks, ZERO rollouts, ZERO ridge!)...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    probes = build_honest_42_probes()

    Q_ctrl = ob["Q_ctrl"].float()
    dn_clean_cont, _ = build_continuous_static_dn_masks(
        st1["mixer_heads"], Q_ctrl, lmin=30, lmax=38, tau_mid=25.0, score_center=2.85, score_temp=0.25, s_min=0.06
    )
    for L_k, (hm_t, _qc) in dn_clean_cont.items():
        L_int = int(L_k)
        la = engine.layers[L_int].linear_attn
        la.out_proj.weight.data.copy_(fold_ctrl_protected_dn_out_proj(la.out_proj.weight.data, hm_t.float(), int(la.head_v_dim), Q_ctrl))

    sg_26 = {L: T["s_g"][L].float().view(256, 512).contiguous() for L in range(26, 40)}
    gb_26 = {int(k): v.float() for k, v in ob["gate_blend_by_layer"].items()}
    ns_26 = {int(k): v.float() for k, v in ob["neuron_scale_by_layer"].items()}
    spec_act2_base = MoEPurifySpec(
        "Act2_N1_Base", 26, 39, gate_mode=str(ob["gate_mode"]), gate_c=float(ob["gate_c"]),
        s_g_by_layer=sg_26, gate_blend_by_layer=gb_26, top_k=int(ob["top_k"]),
        router_temp=float(ob["router_temp"]), neuron_scale_by_layer=ns_26,
    )

    # -----------------------------------------------------------------------
    # PART 1: Live-Verify Stage 5A's 100%-Static Surprise Winner `A5` (`66.7%, m=+1.58`, 0 Forward Passes!)
    # -----------------------------------------------------------------------
    print("\n=== Part 1: Live Verification of 100%-Static `A5_StaticWembLaser_ALL_L00_25` (REAS=66.7%, 0 Forward Passes!) ===", flush=True)
    w_wemb_static = build_continuous_static_wemb_attenuator(
        s5a["in_peak_z"], s5a["in_peak_norm_ratio"], s5a["ctrl_align"], lmin=0, lmax=25, floor_val=0.05
    )
    sp_a5 = MoEPurifySpec("A5", 0, 25, gate_mode="raw", top_k=8, router_temp=1.0, neuron_scale_by_layer=w_wemb_static)
    mfn_a5 = make_composed_40L_moe_fn(engine, sp_a5, spec_act2_base)
    lv_a5 = evaluate_live_socratic_8(engine, moe_fn=mfn_a5, head_masks=None, max_new_tokens=128, batched=True)
    print(
        f"  [LIVE A5_StaticWembLaser] reas={lv_a5['reas_pass']} ob={lv_a5['ob_pass']} abs={lv_a5['abstain_pass']} "
        f"leak={lv_a5['triv_facts_leaked']} max_reas_r4={lv_a5['max_reas_rep4']:.3f}",
        flush=True,
    )
    nat_a5 = run_natural_socratic_for_model(engine, "A5_StaticWembLaser_40L", mfn_a5, None)
    del mfn_a5
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # PART 2: 100% Static Unit-Cosine `W_emb_hat` Core-vs-Bloat Scan (`0` Forward Passes!)
    # -----------------------------------------------------------------------
    print("\n=== Part 2: 100% Static Unit-Cosine `W_emb_hat` Core-vs-Bloat Map (`L00-L25`, 0 Forward Passes!) ===", flush=True)
    cache_cb = out_dir / "stage5b_static_core_bloat.pt"
    if cache_cb.exists():
        cb = torch.load(cache_cb, map_location="cpu", weights_only=False)
        print(f"  Loaded cached static Core-vs-Bloat map from {cache_cb}", flush=True)
    else:
        cb = compute_static_core_vs_bloat_map(engine, lmin=0, lmax=25)
        torch.save(cb, cache_cb)
    for L in (0, 2, 4, 6, 8, 10, 12, 15, 18, 20, 22, 24, 25):
        print(f"  [L{L:02d}] {cb['diag'][f'L{L:02d}']}", flush=True)

    # -----------------------------------------------------------------------
    # PART 3: Polish Zero-Fitting `Act2_DirectStatic` (`L26-L39`, 11.27B -> 88M..352M, ZERO FITTING!)
    # -----------------------------------------------------------------------
    print("\n=== Part 3: Zero-Fitting `Act2_DirectStatic` With Static `||d_col||` + `Q_ctrl_ext` Digit/Op Protection ===", flush=True)
    from zt_engine_utils import dequant_chunks_any  # noqa: E402

    act2_dnorm: Dict[int, torch.Tensor] = {}
    for L in range(26, 40):
        chunks = dequant_chunks_any(engine.moe_nf4[L], engine.device)
        dn_all = torch.zeros(256 * 512, dtype=torch.float32, device=engine.device)
        for ch in chunks:
            e0, e1 = int(ch["e0"]), int(ch["e1"])
            dn_all[e0 * 512 : e1 * 512] = ch["dn_full"].float().norm(dim=1).reshape(-1)
        del chunks
        act2_dnorm[L] = dn_all.view(256, 512).cpu()

    part3_act2: Dict[str, Any] = {}
    for keep_k in (4096, 2048, 1024):
        ns_k: Dict[int, torch.Tensor] = {}
        for L in range(26, 40):
            eg = s5a["E_gsym"][L].float().clamp_min(0.0)
            ca = s5a["ctrl_align"][L].float()
            dn = act2_dnorm[L].float()
            # Keep top 512 explicit Q_ctrl_ext (digits/ops/EOS/syntax!) + remaining top (scale * sqrt(E_gsym) * ||d||)!
            k_ctrl = min(512, keep_k // 2)
            m_ctrl = build_direct_static_survival_mask(ca * dn * ns_26[L], keep_k=k_ctrl)
            sc_rem = (ns_26[L] * eg.sqrt() * dn) * (1.0 - m_ctrl)
            m_rem = build_direct_static_survival_mask(sc_rem, keep_k=keep_k - k_ctrl)
            ns_k[L] = (ns_26[L] * (m_ctrl + m_rem).clamp_max(1.0)).contiguous()

        sp_k = MoEPurifySpec(
            f"Act2_StaticV2_K{keep_k}", 26, 39, gate_mode=spec_act2_base.gate_mode, gate_c=spec_act2_base.gate_c,
            s_g_by_layer=sg_26, gate_blend_by_layer=gb_26, top_k=spec_act2_base.top_k,
            router_temp=spec_act2_base.router_temp, neuron_scale_by_layer=ns_k,
        )
        mfn = make_composed_40L_moe_fn(engine, sp_a5, sp_k)
        r42 = evaluate_42_probes_exact(engine, probes, moe_fn=mfn, head_masks=None)
        lv = evaluate_live_socratic_8(engine, moe_fn=mfn, head_masks=None, max_new_tokens=128, batched=True)
        params_M = round((14 * keep_k * 3 * 2048) / 1e6, 1)
        part3_act2[f"K{keep_k}"] = {
            "act2_params_M": params_M,
            "42p": {k: v for k, v in r42.items() if k != "per_probe"},
            "live": lv,
        }
        print(
            f"  [A5 + Act2_StaticV2 K={keep_k:4d} ({params_M:5.1f}M, 0 fit!)] REAS={r42['reas_seq_ch']:5.1f}% OB={r42['ob_seq_ch']:5.1f}% ENGp={r42['triv_eng_prob']:.3f} | "
            f"LIVE reas={lv['reas_pass']} ob={lv['ob_pass']} abs={lv['abstain_pass']} leak={lv['triv_facts_leaked']} r4={lv['max_reas_rep4']:.3f}",
            flush=True,
        )
        del mfn
        torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # PART 4: 100% Static Zero-Fitting Act-1 (`L00-L25`) Pruning Curve (`0` Walks, `0` Ridge, NO A4!)
    # -----------------------------------------------------------------------
    print("\n=== Part 4: 100% Static Zero-Fitting Act-1 (`L00-L25`) Pruning Curve (Pure Static Core-vs-Bloat + ||g||*||u||*||d||!) ===", flush=True)
    part4_act1: Dict[str, Any] = {}

    # 4A. Expert-level 100% static pruning (`E_keep` out of `256` experts per layer, ranked strictly by static router `exp_core_score`!)
    for e_keep in (192, 128, 96, 64):
        es_d: Dict[int, torch.Tensor] = {}
        for L in range(26):
            sc_e = cb["exp_core_score"][L].float()
            top_e = torch.topk(sc_e, k=e_keep).indices
            m_e = torch.zeros(256, dtype=torch.float32)
            m_e[top_e] = 1.0
            es_d[L] = m_e
        sp_e = MoEPurifySpec(f"Act1_StaticExp{e_keep}", 0, 25, gate_mode="raw", top_k=8, router_temp=1.0, neuron_scale_by_layer=w_wemb_static, expert_scale_by_layer=es_d)
        mfn = make_composed_40L_moe_fn(engine, sp_e, spec_act2_base)
        r42 = evaluate_42_probes_exact(engine, probes, moe_fn=mfn, head_masks=None)
        moe_B = round((26 * e_keep * 512 * 3 * 2048) / 1e9, 2)
        rec = {"mode": "static_experts", "e_keep": e_keep, "act1_B": moe_B, "42p": {k: v for k, v in r42.items() if k != "per_probe"}}
        print(
            f"  [Act1 StaticExp {e_keep:3d}/256 ({moe_B:5.2f}B, 0 fit!)] REAS={r42['reas_seq_ch']:5.1f}% (m={r42['reas_margin']:+5.2f}) | "
            f"OB={r42['ob_seq_ch']:5.1f}% (m={r42['ob_margin']:+5.2f}) | ENGp={r42['triv_eng_prob']:.3f} H={r42['triv_all_ent']:.2f}",
            flush=True,
        )
        if e_keep in (128, 64):
            lv = evaluate_live_socratic_8(engine, moe_fn=mfn, head_masks=None, max_new_tokens=128, batched=True)
            rec["live"] = lv
            print(f"     -> LIVE B=9: reas={lv['reas_pass']} ob={lv['ob_pass']} abs={lv['abstain_pass']} leak={lv['triv_facts_leaked']} r4={lv['max_reas_rep4']:.3f}", flush=True)
        part4_act1[f"StaticExp_{e_keep}"] = rec
        del mfn
        torch.cuda.empty_cache()

    # 4B. Neuron-level 100% static pruning (`K` out of `131,072` neurons, ranked strictly by static `w_frob * sigmoid(cos_margin)`!)
    for k_keep in (65536, 32768, 16384, 8192):
        ns_k1: Dict[int, torch.Tensor] = {}
        for L in range(26):
            wf = cb["wfrob"][L].float()
            cm = cb["cos_margin"][L].float()
            cr = cb["core_ratio"][L].float()
            ca = s5a["ctrl_align"][L].float()
            # Pure static score: high weight Frobenius norm + core-ASCII affinity + ctrl alignment!
            sc = wf * (0.5 + torch.sigmoid(cm / 0.05)) * cr.clamp(0.5, 2.0) * (1.0 + ca)
            ns_k1[L] = (w_wemb_static[L] * build_direct_static_survival_mask(sc, keep_k=k_keep)).contiguous()
        sp_n = MoEPurifySpec(f"Act1_StaticNeur{k_keep}", 0, 25, gate_mode="raw", top_k=8, router_temp=1.0, neuron_scale_by_layer=ns_k1)
        mfn = make_composed_40L_moe_fn(engine, sp_n, spec_act2_base)
        r42 = evaluate_42_probes_exact(engine, probes, moe_fn=mfn, head_masks=None)
        moe_B = round((26 * k_keep * 3 * 2048) / 1e9, 2)
        rec = {"mode": "static_neurons", "k_keep": k_keep, "act1_B": moe_B, "42p": {k: v for k, v in r42.items() if k != "per_probe"}}
        print(
            f"  [Act1 StaticNeur {k_keep:5d}/131k ({moe_B:5.2f}B, 0 fit!)] REAS={r42['reas_seq_ch']:5.1f}% (m={r42['reas_margin']:+5.2f}) | "
            f"OB={r42['ob_seq_ch']:5.1f}% (m={r42['ob_margin']:+5.2f}) | ENGp={r42['triv_eng_prob']:.3f} H={r42['triv_all_ent']:.2f}",
            flush=True,
        )
        if k_keep in (65536, 32768, 16384):
            lv = evaluate_live_socratic_8(engine, moe_fn=mfn, head_masks=None, max_new_tokens=128, batched=True)
            rec["live"] = lv
            print(f"     -> LIVE B=9: reas={lv['reas_pass']} ob={lv['ob_pass']} abs={lv['abstain_pass']} leak={lv['triv_facts_leaked']} r4={lv['max_reas_rep4']:.3f}", flush=True)
        part4_act1[f"StaticNeur_{k_keep}"] = rec
        del mfn
        torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # PART 5: 40-Layer Band Zero-MoE Ablation Sensitivity Map (`L00..L25`, 5 clean bands!)
    # -----------------------------------------------------------------------
    print("\n=== Part 5: Act-1 5-Band Zero-MoE Sensitivity Map (`L00..L25`, Backbone 100% Alive!) ===", flush=True)
    part5_bands: Dict[str, Any] = {}
    for b_lo, b_hi in ((0, 4), (5, 9), (10, 14), (15, 19), (20, 25)):
        sp_z = MoEPurifySpec(f"Zero_L{b_lo:02d}_{b_hi:02d}", b_lo, b_hi, gate_mode="zero")
        mfn = make_composed_40L_moe_fn(engine, sp_z, spec_act2_base)
        r42 = evaluate_42_probes_exact(engine, probes, moe_fn=mfn, head_masks=None)
        part5_bands[f"L{b_lo:02d}_L{b_hi:02d}"] = {k: v for k, v in r42.items() if k != "per_probe"}
        print(
            f"  [ZeroMoE L{b_lo:02d}-L{b_hi:02d}] REAS={r42['reas_seq_ch']:5.1f}% (m={r42['reas_margin']:+5.2f}) | "
            f"OB={r42['ob_seq_ch']:5.1f}% (m={r42['ob_margin']:+5.2f}) | ENGp={r42['triv_eng_prob']:.3f} H={r42['triv_all_ent']:.2f}",
            flush=True,
        )
        del mfn
        torch.cuda.empty_cache()

    report = {
        "phase": "stage5b_pure_static_act1_xray_and_collapse",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "part1_a5_live": lv_a5,
        "part1_a5_natural": nat_a5,
        "part2_core_bloat_diag": cb["diag"],
        "part3_act2_static_v2": part3_act2,
        "part4_act1_static_curve": part4_act1,
        "part5_band_sensitivity": part5_bands,
    }
    out_json = out_dir / "stage5b_pure_static_act1_xray_and_collapse.json"
    _atomic_json_save(out_json, report)
    print(f"\n[Stage 5B DONE in {report['elapsed_min']} min] Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
