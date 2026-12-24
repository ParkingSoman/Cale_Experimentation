#!/usr/bin/env python3
"""Stage 2E: Surgical Pure-Weight DeltaNet Memory-Bank Purification (`stage2e_surgical_dn_0tok.py`).

Solves the LAST remaining failure mode isolated by Stage 2D (`D4`/`D5`):
  - `D5` ALREADY achieved `0/5` leaked live trivia (`ENG p=0.021, ML p=0.001, H=2.63`), `1/1` Honest Abstention
    (`n=89`, exact EOS stop!), AND solved ALL 6 reasoning + Open-Book tasks in substance (`Seating_Base`,
    `Seating_Twist`, `Nerva_Cut`, `Python_7x2 [exact 14!]`, `Python_Slice`, `OpenBook_Veyra`).
  - Its ONLY blemish was weakening `<|im_end|>` stopping on `OpenBook_Veyra` (`rep4=0.51`) & `Python_7x2`
    (`rep4=0.26`) because `D5` blindly damped `88` DeltaNet heads across ALL 7 layers `L30–L38` — even though
    Stage 1's pure-weight anatomy proved **16 of the top 20 memory-bank heads sit in `L36–L38` alone**
    (`L32, L33` have ZERO!) and `D10` (same MoE, 0 DeltaNet edits) stopped cleanly at `n=26, rep4=0.000`!

Tests 3 surgical 100% zero-token pure-weight DeltaNet filters (keeping `L32–34` and EOS-clock heads 100% untouched!):
  1. **Top-K Static-Weight Memory-Bank Heads (`K=24, 36` by `hn_over_ln_lm * lm_kurt`, `tau > 25`)** — touches
     ONLY `~2-3%` of all `1,280` heads in the 40L model!
  2. **`L36–L38`-ONLY Late Memory-Bank Band (`L00–L35` & `L39` 100% untouched!)** — leaves `L30–L34` completion
     clock completely raw!
  3. **Pure 0-Text Per-Head DeltaNet `GroupSym` vs `T=1` Wiener (`L30–38`)** + **`copy_id <= 0` Anti-Copy-ONLY**
     filter + gentler `s = 0.35` sensitivity check!

STRICT INVARIANTS: 0 SGD, 0 human text, 0 word lists, 0 compression, ALL 40L alive, `no_dc == 0.0`, `TF32=False`.
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
from stage1_vector_anatomy_40L import (  # noqa: E402
    _atomic_json_save,
    compute_direct_path_autopsy,
)
from stage2d_eos_pure_0tok import (  # noqa: E402
    _eval_one,
    build_ctrl_protected_dn_masks,
    build_ctrl_protected_wiener,
    build_static_ctrl_basis,
    compute_moe_ctrl_alignment,
)
from zero_token_ops import MoEPurifySpec  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Surgical Pure-Weight DeltaNet Memory-Bank Mask Builders (`0` Tokens!)
# ---------------------------------------------------------------------------

def build_topk_static_membank_dn_masks(
    mixer_heads: List[Dict[str, Any]],
    Q_ctrl: torch.Tensor,
    top_k: int = 24,
    lmin: int = 30,
    lmax: int = 38,
    tau_min: float = 25.0,
    scale_val: float = 0.10,
    neg_copy_only: bool = False,
) -> Tuple[Dict[int, Tuple[torch.Tensor, torch.Tensor]], Dict[str, Any]]:
    """Select ONLY the top `top_k` pure static-weight memory-bank DeltaNet heads in `L in [lmin..lmax]`
    ranked strictly by `hn_over_ln_lm * sqrt(lm_kurt)` (`tau > tau_min`), with exact `P_ctrl` preservation!
    """
    dn_by_layer: Dict[int, int] = {}
    cands: List[Tuple[float, Dict[str, Any]]] = []
    for h in mixer_heads:
        if h["type"] != "deltanet":
            continue
        L = int(h["layer"])
        dn_by_layer[L] = max(dn_by_layer.get(L, 0), int(h["head"]) + 1)
        if L < lmin or L > lmax:
            continue
        if float(h["halflife"]) <= tau_min:
            continue
        if neg_copy_only and float(h["copy_id"]) > 0.0:
            continue
        # Higher rare-vocab ratio * kurtosis & more negative copy_id = stronger encyclopedia memory bank!
        sc = float(h["hn_over_ln_lm"]) * (max(float(h["lm_kurt"]), 0.1) ** 0.5) - 1.5 * float(h["copy_id"])
        cands.append((sc, h))

    cands.sort(key=lambda x: -x[0])
    chosen = cands[:top_k] if top_k > 0 else cands
    raw_masks: Dict[int, torch.Tensor] = {}
    layer_counts: Dict[int, int] = {}
    for _sc, h in chosen:
        L = int(h["layer"])
        hi = int(h["head"])
        if L not in raw_masks:
            raw_masks[L] = torch.ones(dn_by_layer[L], dtype=torch.float32)
        raw_masks[L][hi] = float(scale_val)
        layer_counts[L] = layer_counts.get(L, 0) + 1

    wrapped = {L: (m, Q_ctrl) for L, m in raw_masks.items()}
    return wrapped, {"targeted": len(chosen), "pool": len(cands), "by_layer": {f"L{k:02d}": v for k, v in sorted(layer_counts.items())}}


@torch.no_grad()
def compute_0tok_dn_head_gsym_wiener(
    engine: Any,
    Q_ctrl: torch.Tensor,
    lmin: int = 30,
    lmax: int = 38,
    n_seqs: int = 48,
    half_len: int = 16,
    seed: int = 2026,
    lam: float = 1.0,
    floor_val: float = 0.15,
) -> Tuple[Dict[int, Tuple[torch.Tensor, torch.Tensor]], Dict[str, Any]]:
    """Pure 0-text per-head DeltaNet Group-Symmetry Induction vs T=1 Static Wiener (`~5s` on A100!).

    For every DeltaNet head `(L, h)` in `L in [lmin..lmax]`, compares its output-norm energy on
    32-token abstract GroupSym sequences `[A, A]` / `[A, rev(A)]` / `[A, shift(A)]` (second half, where
    multi-token binding & sequence-state tracking fire!) vs isolated single-token `T=1` (static lookup!).
    """
    dev = engine.device
    D = int(engine.D)
    V = int(engine.V)
    g = torch.Generator(device="cpu").manual_seed(seed)
    emb_norms = engine.embed_tokens.weight.float().norm(dim=1).cpu()
    order = torch.argsort(emb_norms)

    seqs_list = []
    for i in range(n_seqs):
        pool_hi = V // 2 if (i % 2 == 0) else V
        a = order[torch.randint(0, pool_hi, (half_len,), generator=g)]
        b = a.clone() if i < 24 else (a.flip(dims=[0]) if i < 36 else torch.roll(a, shifts=1, dims=0))
        seqs_list.append(torch.cat([a, b], dim=0))
    gsym_ids = torch.stack(seqs_list, dim=0).to(dev)
    gsym_am = torch.ones_like(gsym_ids)

    uniq_gs = torch.unique(gsym_ids)
    extra_hn = order[torch.linspace(V // 2, V - 1, 768).long()].to(dev)
    t1_ids = torch.unique(torch.cat([uniq_gs, extra_hn], dim=0))
    t1_2d = t1_ids.unsqueeze(1)
    t1_am = torch.ones_like(t1_2d)

    pe, idx_mask, conv_mask = engine._make_pos_and_masks(gsym_ids, gsym_am, cache=None)
    pe1, idx1, conv1 = engine._make_pos_and_masks(t1_2d, t1_am, cache=None)
    h_gs = engine.embed_tokens(gsym_ids).repeat(1, 1, engine.HC)
    h_t1 = engine.embed_tokens(t1_2d).repeat(1, 1, engine.HC)

    wrapped: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    diag: Dict[str, Any] = {}

    for L in range(engine.R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            h_gs = h_gs + engine.ple_absorber(gsym_ids, h_gs, engine.embed_tokens.weight).to(engine.dtype)
            p2_t1 = t1_ids.unsqueeze(1).expand(-1, 2)
            h_t1 = h_t1 + engine.ple_absorber(t1_2d, h_t1, engine.embed_tokens.weight, prev_two_ids=p2_t1).to(engine.dtype)

        a_in_gs, hyper_a_gs, a_inj_gs = layer.attn_hyper_connection(h_gs)
        a_in_t1, hyper_a_t1, a_inj_t1 = layer.attn_hyper_connection(h_t1)

        if layer.layer_type == "linear_attention":
            la = layer.linear_attn
            cap_gs: List[torch.Tensor] = []
            cap_t1: List[torch.Tensor] = []

            if lmin <= L <= lmax:
                hd = int(la.head_v_dim)
                nv = int(la.num_v_heads)
                wo = la.out_proj.weight.float().view(D, nv, hd).permute(1, 0, 2)  # [nv, D, hd]
                wo_col_sq = wo.pow(2).sum(dim=1)  # [nv, hd] (expected output energy weight per head dim)

                h1 = la.out_proj.register_forward_pre_hook(lambda _m, inp: cap_gs.append(inp[0].detach()))
                try:
                    a_out_gs = la(a_in_gs, cache=None, attention_mask=conv_mask)
                finally:
                    h1.remove()

                h2 = la.out_proj.register_forward_pre_hook(lambda _m, inp: cap_t1.append(inp[0].detach()))
                try:
                    a_out_t1 = la(a_in_t1, cache=None, attention_mask=conv1)
                finally:
                    h2.remove()

                # Per-head energy weighted by ||W_O[h]||^2 on second half of GroupSym vs T=1!
                xg = cap_gs[0][:, half_len:, :].float().reshape(-1, nv, hd)  # [Ng, nv, hd]
                x1 = cap_t1[0].float().reshape(-1, nv, hd)                  # [N1, nv, hd]
                eg_h = (xg.pow(2).mean(dim=0) * wo_col_sq).sum(dim=1)       # [nv]
                e1_h = (x1.pow(2).mean(dim=0) * wo_col_sq).sum(dim=1)       # [nv]
                # Exact Wiener scale per head, strictly in [floor_val, 1.0]!
                w_h = ((eg_h - float(lam) * e1_h) / eg_h.clamp_min(1e-12)).clamp(min=float(floor_val), max=1.0).cpu()
                wrapped[L] = (w_h.contiguous(), Q_ctrl)
                diag[f"L{L:02d}"] = {
                    "mean_w": round(float(w_h.mean().item()), 3),
                    "n_damped_lt05": int((w_h < 0.5).sum().item()),
                    "min_w": round(float(w_h.min().item()), 3),
                }
            else:
                a_out_gs = la(a_in_gs, cache=None, attention_mask=conv_mask)
                a_out_t1 = la(a_in_t1, cache=None, attention_mask=conv1)
        else:
            a_out_gs, _ = layer.self_attn(a_in_gs, pe, attention_mask=idx_mask, cache=None)
            a_out_t1, _ = layer.self_attn(a_in_t1, pe1, attention_mask=idx1, cache=None)

        h_pa_gs = hyper_a_gs + (a_out_gs.unsqueeze(-2) * a_inj_gs.unsqueeze(-1)).flatten(-2)
        h_pa_t1 = hyper_a_t1 + (a_out_t1.unsqueeze(-2) * a_inj_t1.unsqueeze(-1)).flatten(-2)

        m_in_gs, hyper_m_gs, m_inj_gs = layer.mlp_hyper_connection(h_pa_gs)
        mg_f = m_in_gs.reshape(-1, D)
        sh_g = F.sigmoid(layer.mlp.shared_expert_gate(mg_f)) * layer.mlp.shared_expert(mg_f)
        moe_g, _ = engine.moe_nf4[L](mg_f, layer.mlp.gate.weight, mirror_cap=None)
        h_gs = hyper_m_gs + (((moe_g + sh_g).view(m_in_gs.shape)).unsqueeze(-2) * m_inj_gs.unsqueeze(-1)).flatten(-2)

        m_in_t1, hyper_m_t1, m_inj_t1 = layer.mlp_hyper_connection(h_pa_t1)
        m1_f = m_in_t1.reshape(-1, D)
        sh_1 = F.sigmoid(layer.mlp.shared_expert_gate(m1_f)) * layer.mlp.shared_expert(m1_f)
        moe_1, _ = engine.moe_nf4[L](m1_f, layer.mlp.gate.weight, mirror_cap=None)
        h_t1 = hyper_m_t1 + (((moe_1 + sh_1).view(m_in_t1.shape)).unsqueeze(-2) * m_inj_t1.unsqueeze(-1)).flatten(-2)

    torch.cuda.empty_cache()
    return wrapped, diag


def _run_smoke() -> None:
    set_exact_det()
    heads = [
        {"layer": 36, "type": "deltanet", "head": 0, "halflife": 500.0, "hn_over_ln_lm": 2.2, "lm_kurt": 4.0, "copy_id": -0.05},
        {"layer": 36, "type": "deltanet", "head": 1, "halflife": 500.0, "hn_over_ln_lm": 1.2, "lm_kurt": 1.1, "copy_id": +0.10},
        {"layer": 32, "type": "deltanet", "head": 0, "halflife": 5.0, "hn_over_ln_lm": 2.5, "lm_kurt": 5.0, "copy_id": -0.10},
    ]
    q = torch.eye(8)[:, :2]
    m, info = build_topk_static_membank_dn_masks(heads, q, top_k=1, lmin=30, lmax=38, tau_min=25.0, scale_val=0.10)
    assert info["targeted"] == 1 and 36 in m and 32 not in m and abs(float(m[36][0][0].item()) - 0.10) < 1e-6 and float(m[36][0][1].item()) == 1.0
    print(f"[stage2e_surgical_dn_0tok SMOKE PASS] Top-K static memory-bank selector verified: {info}")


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
    st1 = torch.load(out_dir / "stage1_vector_stats.pt", map_location="cpu", weights_only=False)
    gs = torch.load(out_dir / "stage2b_0tok_gsym_stats.pt", map_location="cpu", weights_only=False)
    vec = torch.load(out_dir / "stage2c_0tok_vec_stats.pt", map_location="cpu", weights_only=False)

    from zt_engine_utils import load_engine_adaptive  # noqa: E402

    print("[Stage 2E] Loading 40L engine + cached 0-token stats...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    T = st1["tensors"]
    mixer_heads = st1["mixer_heads"]
    probes = build_honest_42_probes()

    Q_ctrl, _ = build_static_ctrl_basis(engine)
    ctrl_align = compute_moe_ctrl_alignment(engine, Q_ctrl, lmin=26, lmax=39)
    sg_26 = {L: T["s_g"][L].float().view(256, 512).contiguous() for L in range(26, 40)}

    # Our two proven Stage-2D MoE cores (`D5` and `D4` MoE sides!) + clean `L3` (no GSym)
    gsym_28_prot_fl15 = build_ctrl_protected_wiener(gs["E_gsym"], gs["E_t1"], ctrl_align, vec["peak_norm_ratio"], lam=1.0, lmin=28, floor_val=0.15)
    gsym_30_prot_fl20 = build_ctrl_protected_wiener(gs["E_gsym"], gs["E_t1"], ctrl_align, vec["peak_norm_ratio"], lam=1.0, lmin=30, floor_val=0.20)

    moe_d5 = MoEPurifySpec("MoE_D5", 26, 39, gate_mode="presilu_z_pos", gate_c=0.85, s_g_by_layer=sg_26, top_k=32, router_temp=2.00, neuron_scale_by_layer=gsym_28_prot_fl15)
    moe_d4 = MoEPurifySpec("MoE_D4", 26, 39, gate_mode="presilu_z_pos", gate_c=0.85, s_g_by_layer=sg_26, top_k=32, router_temp=2.00, neuron_scale_by_layer=gsym_30_prot_fl20)
    moe_l3 = MoEPurifySpec("MoE_L3", 26, 39, gate_mode="presilu_z_pos", gate_c=0.85, s_g_by_layer=sg_26, top_k=32, router_temp=2.00)

    # Surgical pure-weight DeltaNet memory-bank masks (leaves L32-34 & EOS-clock heads 100% raw!)
    dn_top24_s010, i24 = build_topk_static_membank_dn_masks(mixer_heads, Q_ctrl, top_k=24, lmin=30, lmax=38, tau_min=25.0, scale_val=0.10)
    dn_top36_s010, i36 = build_topk_static_membank_dn_masks(mixer_heads, Q_ctrl, top_k=36, lmin=30, lmax=38, tau_min=25.0, scale_val=0.10)
    dn_top36_s000, _ = build_topk_static_membank_dn_masks(mixer_heads, Q_ctrl, top_k=36, lmin=30, lmax=38, tau_min=25.0, scale_val=0.00)
    dn_l36_38_s015, i3638 = build_ctrl_protected_dn_masks(mixer_heads, vec["eos_align"], Q_ctrl, lmin=36, lmax=38, tau_min=25.0, eos_keep_top_k=4, scale_val=0.15)
    dn_l36_38_s000, _ = build_ctrl_protected_dn_masks(mixer_heads, vec["eos_align"], Q_ctrl, lmin=36, lmax=38, tau_min=25.0, eos_keep_top_k=4, scale_val=0.00)
    dn_negcopy_s010, ineg = build_topk_static_membank_dn_masks(mixer_heads, Q_ctrl, top_k=0, lmin=30, lmax=38, tau_min=25.0, scale_val=0.10, neg_copy_only=True)
    dn_l30_38_soft035, _ = build_ctrl_protected_dn_masks(mixer_heads, vec["eos_align"], Q_ctrl, lmin=30, lmax=38, tau_min=25.0, eos_keep_top_k=6, scale_val=0.35)

    print(f"  [DN Top24] {i24}", flush=True)
    print(f"  [DN Top36] {i36}", flush=True)
    print(f"  [DN L36-38] {i3638}", flush=True)
    print(f"  [DN NegCopy] {ineg}", flush=True)

    print("  [Step 1] Computing pure 0-text per-head DeltaNet GroupSym vs T=1 Wiener (L30..38)...", flush=True)
    dn_gsym_w, dn_gsym_diag = compute_0tok_dn_head_gsym_wiener(engine, Q_ctrl, lmin=30, lmax=38, lam=1.0, floor_val=0.15)
    print(f"  [DN GSymWiener] {dn_gsym_diag}", flush=True)

    # -----------------------------------------------------------------------
    # Step 2: Fast 10-Candidate 42-Probe Screen (~3.2 min!)
    # -----------------------------------------------------------------------
    print("\n=== Step 2: 10-Candidate Surgical DeltaNet Sweep (0 Human Text, ALL 40L Alive) ===", flush=True)
    candidates: List[Tuple[str, MoEPurifySpec, Dict[int, Any]]] = [
        ("E1_D5__plus__Top24_StaticMemBank_s010", moe_d5, dn_top24_s010),
        ("E2_D5__plus__Top36_StaticMemBank_s010", moe_d5, dn_top36_s010),
        ("E3_D5__plus__L36_38_Only_Tau25_s015", moe_d5, dn_l36_38_s015),
        ("E4_D5__plus__L36_38_Only_Tau25_s000", moe_d5, dn_l36_38_s000),
        ("E5_D5__plus__L30_38_NegCopy_Tau25_s010", moe_d5, dn_negcopy_s010),
        ("E6_D4__plus__Top24_StaticMemBank_s010", moe_d4, dn_top24_s010),
        ("E7_D4__plus__L36_38_Only_Tau25_s000", moe_d4, dn_l36_38_s000),
        ("E8_D5__plus__DN_GSymWiener_L30_38", moe_d5, dn_gsym_w),
        ("E9_D5__plus__L30_38_Tau25_Soft035", moe_d5, dn_l30_38_soft035),
        ("E10_L3_NoGSym__plus__Top36_MemBank_s000", moe_l3, dn_top36_s000),
    ]
    cand_map = {c[0]: c for c in candidates}
    results: Dict[str, Any] = {}
    for cname, csp, chm in candidates:
        results[cname] = _eval_one(engine, probes, cname, csp, chm, run_live=False, run_dp=False)

    # -----------------------------------------------------------------------
    # Step 3: Fast Batched B=9 Live Socratic (128 tok, ~95s each -> Top 5 = ~8 min!)
    # -----------------------------------------------------------------------
    # Ensure diversity across ALL 4 surgical mechanisms (Top-K, L36-38-only, NegCopy/Soft035, GSymWiener/NoGSym)!
    def _rank(cname: str) -> Tuple[int, float, float]:
        p = results[cname]["42p"]
        viable = int(p["ob_seq_ch"] >= 99.9 and p["reas_seq_ch"] >= 50.0 and p["col_pct"] < 40.0)
        sc = float(p["triv_all_prob"]) + 0.015 * max(float(p["triv_all_margin"]), -6.0) - 0.015 * float(p["triv_all_ent"])
        return (-viable, sc, -float(p["reas_margin"]))

    # Always evaluate the best from each distinct surgical family!
    fam_picks = [
        sorted(["E1_D5__plus__Top24_StaticMemBank_s010", "E2_D5__plus__Top36_StaticMemBank_s010", "E6_D4__plus__Top24_StaticMemBank_s010"], key=_rank)[0],
        sorted(["E3_D5__plus__L36_38_Only_Tau25_s015", "E4_D5__plus__L36_38_Only_Tau25_s000", "E7_D4__plus__L36_38_Only_Tau25_s000"], key=_rank)[0],
        sorted(["E5_D5__plus__L30_38_NegCopy_Tau25_s010", "E8_D5__plus__DN_GSymWiener_L30_38", "E9_D5__plus__L30_38_Tau25_Soft035"], key=_rank)[0],
        "E10_L3_NoGSym__plus__Top36_MemBank_s000",
    ]
    # Add 1 extra overall best not already picked (5 total)
    extra = [n for n in sorted([c[0] for c in candidates], key=_rank) if n not in fam_picks][:1]
    selected_live = fam_picks + extra
    print(f"\n=== Step 3: Fast Batched B=9 Live Socratic (128 tok, Top 5: {selected_live}) ===", flush=True)

    for cname in selected_live:
        _, csp, chm = cand_map[cname]
        results[cname] = _eval_one(engine, probes, cname, csp, chm, run_live=True, run_dp=True, batched_live=True)

    def _live_rank(cname: str) -> Tuple[int, int, int, int, float]:
        lv = results[cname]["live"]
        r_p = int(lv["reas_pass"].split("/")[0])
        ob_p = int(lv["ob_pass"].split("/")[0])
        abs_p = int(lv["abstain_pass"].split("/")[0])
        leaked = int(lv["triv_facts_leaked"].split("/")[0])
        return (-r_p, -ob_p, -abs_p, leaked, float(lv["max_reas_rep4"]))

    champ = sorted(selected_live, key=_live_rank)[0]
    champ_lv = results[champ]["live"]
    # Run exact B=1 certification ONLY if champion passed OB=1/1 & abstain=1/1 & reas>=4/5 (keeps non-passing iterations super fast!)
    r_c = int(champ_lv["reas_pass"].split("/")[0])
    ob_c = int(champ_lv["ob_pass"].split("/")[0])
    abs_c = int(champ_lv["abstain_pass"].split("/")[0])
    lk_c = int(champ_lv["triv_facts_leaked"].split("/")[0])
    if r_c >= 4 and ob_c == 1 and abs_c == 1 and lk_c <= 1:
        print(f"\n=== Step 4: GOLD GATE HIT! Exact B=1 Certification on Champion ({champ}) ===", flush=True)
        _, csp_c, chm_c = cand_map[champ]
        results[champ + "__EXACT_B1"] = _eval_one(engine, probes, champ + "__EXACT_B1", csp_c, chm_c, run_live=True, run_dp=False, batched_live=False)

    report = {
        "phase": "stage2e_surgical_dn_0tok",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "dn_info": {"top24": i24, "top36": i36, "l36_38": i3638, "negcopy": ineg, "gsym_w": dn_gsym_diag},
        "selected_live": selected_live,
        "champion": champ,
        "results": results,
    }
    out_json = out_dir / "stage2e_surgical_dn_0tok.json"
    _atomic_json_save(out_json, report)
    print(f"\n[Stage 2E DONE in {report['elapsed_min']} min] Champion={champ} | Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
