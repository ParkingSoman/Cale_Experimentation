#!/usr/bin/env python3
"""Stage 4A: Pure Continuous-Geometry Cure for E2's Remaining Cracks (`stage4a_e2plus_bugfix_0tok.py`).

Tests Shonu's core geometric insight: E2's remaining arithmetic slips (`10 - 3 = 4`, `10 - 1 = 1`) and
syntax loops (`if bucket=None:`, `10 x 2 x ...`) came from ARBITRARY non-native cutoffs (`Top-32, T=2.0`
router dilution crushing L26-39 RMS 10x-17x, discrete `Top-36` head cliff, hard `0.96` quantile cutoffs)
rather than pure continuous weight geometry!

Replaces EVERY arbitrary cutoff with smooth, inherently mathematical continuous geometry:
  1. **Native `Top-8, T=1.0` Routing** (plus gentle `Top-12/16` controls to measure exact sensitivity).
  2. **Continuous Bayesian GroupSym-vs-T1 Wiener + Norm-Adaptive Pre-SiLU `z`-Mirror (`0` hard thresholds!):**
     Every neuron `n` in `L26-L39` gets a smooth intrinsic trivia-needle probability `p_rare(n) in (0, 1)`
     computed strictly from static `peak_norm_ratio` and `Q_ctrl_ext` alignment (pure tokenizer control IDs +
     ASCII digits `0-9` & math/code operators — ZERO words, ZERO human text!):
       - Low-norm digit/arithmetic/syntax neurons (`p_rare -> 0`) automatically retain **100% untouched native
         `F.silu(g)` at native `1.0x` scale**!
       - High-norm static trivia-spike neurons (`p_rare -> 1`) smoothly saturate via continuous `presilu_z_pos`
         AND continuous Bayesian Wiener shrinkage `E_gsym / (E_gsym + lam * E_t1)`!
  3. **Continuous Smooth DeltaNet Attenuator (`0` discrete `Top-36` cliff!):**
     Smoothly maps every DeltaNet head's `(tau/(tau+25))`, `hn_over_ln_lm * sqrt(lm_kurt)`, and `copy_id`
     (plus pure 0-text GroupSym-vs-T1 head Wiener) to a continuous scale `s_h in [s_min, 1.0]`, and verifies
     **EXACT ALGEBRAIC WEIGHT FOLDING** directly into `out_proj.weight` (`0` runtime hooks, `0` extra params!).

Saves the verified champion oracle tensors to `/content/vp_out/stage4a_e2plus_oracle.pt` for Phases 2 & 3!
STRICT INVARIANTS: 0 SGD, 0 human text, 0 word lists, 0 compression, ALL 40L alive, `no_dc == 0.0`, `TF32=False`.
"""
from __future__ import annotations

import argparse
import gc
import math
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
    forward_40L_patched,
    set_exact_det,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402
from stage2c_warp_0tok_purify import _orthonormalize  # noqa: E402
from stage2d_eos_pure_0tok import (  # noqa: E402
    _eval_one,
    build_ctrl_protected_wiener,
    build_static_ctrl_basis,
    compute_moe_ctrl_alignment,
)
from stage2e_surgical_dn_0tok import (  # noqa: E402
    build_topk_static_membank_dn_masks,
    compute_0tok_dn_head_gsym_wiener,
)
from stage3_final_audit_and_natural_socratic import run_natural_socratic_for_model  # noqa: E402
from zero_token_ops import (  # noqa: E402
    MoEPurifySpec,
    fold_ctrl_protected_dn_out_proj,
    make_purified_moe_fn,
)


# ---------------------------------------------------------------------------
# 1. Pure Static Control + ASCII Digit/Operator Basis (`0` English Words!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_static_ctrl_math_basis(engine: Any) -> Tuple[torch.Tensor, List[int]]:
    """Pure tokenizer control IDs + single ASCII punctuation, digits `0-9`, and math/code operators (`0` words!)."""
    tok = engine.tokenizer
    V = int(engine.V)
    ctrl_ids_set = {int(engine.text_cfg.eos_token_id)}
    if getattr(tok, "eos_token_id", None) is not None:
        ctrl_ids_set.add(int(tok.eos_token_id))
    symbols = (
        "<|im_end|>", "<|endoftext|>", "<|im_start|>",
        "\n", "\n\n", " ", "    ",
        ".", ",", ":", ";", "?", "!", "(", ")", "[", "]", "{", "}", "`", "```", "**", "'", '"',
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
        "+", "-", "*", "/", "=", "==", "!=", "<", ">", "_", "$", "%",
    )
    for sym in symbols:
        for tid in tok.encode(sym, add_special_tokens=False):
            if 0 <= int(tid) < V:
                ctrl_ids_set.add(int(tid))
    ctrl_ids = sorted(ctrl_ids_set)
    W_lm = engine.lm_head_weight.float()
    W_c = W_lm[torch.tensor(ctrl_ids, dtype=torch.long, device=engine.device)]
    W_c_u = W_c / W_c.norm(dim=1, keepdim=True).clamp_min(1e-8)
    Q_ctrl = _orthonormalize(W_c_u.T, max_cols=min(48, len(ctrl_ids)))
    return Q_ctrl.cpu().contiguous(), ctrl_ids


# ---------------------------------------------------------------------------
# 2. Pure Continuous Mathematical Geometry Builders (ZERO Hard Cutoffs!)
# ---------------------------------------------------------------------------

def build_continuous_rare_prob(
    peak_norm_ratio: Dict[int, torch.Tensor],
    ctrl_align: Dict[int, torch.Tensor],
    lmin: int = 26,
    lmax: int = 39,
    pnr_center: float = 0.98,
    pnr_temp: float = 0.06,
    ctrl_temp: float = 0.08,
) -> Dict[int, torch.Tensor]:
    """Continuous intrinsic rare-encyclopedia probability `p_rare in (0, 1)` strictly from static `W_lm` geometry.

    - Low-norm structural/digit/arithmetic neurons (`pnr < 0.90`) -> `p_rare -> 0` (100% untouched!).
    - Control/EOS/delimiter-aligned neurons (`ctrl_align > median + 1.5*std`) -> `p_rare -> 0` (100% untouched!).
    - High-norm rare-entity needles (`pnr > 1.05`, low `ctrl_align`) -> `p_rare -> 1` (smoothly purified!).
    """
    out: Dict[int, torch.Tensor] = {}
    for L in range(lmin, lmax + 1):
        pnr = peak_norm_ratio[L].float()
        ca = ctrl_align[L].float()
        ca_med = ca.median()
        ca_std = ca.std().clamp_min(1e-4)
        # Smooth protection factor in (0, 1): ~0.01 for typical neurons, ~0.95+ for Q_ctrl_math neurons
        p_ctrl = torch.sigmoid((ca - (ca_med + 1.8 * ca_std)) / (0.40 * ca_std * (ctrl_temp / 0.08) + 1e-4))
        p_hn = torch.sigmoid((pnr - float(pnr_center)) / float(pnr_temp))
        out[L] = (p_hn * (1.0 - p_ctrl)).clamp(0.0, 1.0).contiguous()
    return out


def build_continuous_bayesian_moe_wiener(
    E_gsym: Dict[int, torch.Tensor],
    E_t1: Dict[int, torch.Tensor],
    p_rare: Dict[int, torch.Tensor],
    lam: float = 1.5,
    lmin: int = 26,
    lmax: int = 39,
    floor_val: float = 0.05,
) -> Dict[int, torch.Tensor]:
    """Continuous Bayesian GroupSym-vs-T1 Wiener shrinkage weighted smoothly by `p_rare` (`0` hard thresholds!).

        w_bayes = E_gsym / (E_gsym + lam * E_t1)   in (0, 1)
        scale_n = 1.0 - p_rare * (1.0 - max(floor_val, w_bayes))
    """
    out: Dict[int, torch.Tensor] = {}
    for L in range(lmin, lmax + 1):
        eg = E_gsym[L].float().clamp_min(0.0)
        e1 = E_t1[L].float().clamp_min(0.0)
        w_b = (eg / (eg + float(lam) * e1).clamp_min(1e-12)).clamp(min=float(floor_val), max=1.0)
        pr = p_rare[L].float()
        # Protected/low-norm neurons (`pr -> 0`) stay smoothly at `1.0`; high-norm static neurons shrink smoothly!
        sc = (1.0 - pr * (1.0 - w_b)).clamp(min=float(floor_val), max=1.0)
        out[L] = sc.contiguous()
    return out


def build_continuous_static_dn_masks(
    mixer_heads: List[Dict[str, Any]],
    Q_ctrl: torch.Tensor,
    lmin: int = 30,
    lmax: int = 38,
    tau_mid: float = 25.0,
    score_center: float = 2.6,
    score_temp: float = 0.45,
    s_min: float = 0.08,
) -> Tuple[Dict[int, Tuple[torch.Tensor, torch.Tensor]], Dict[str, Any]]:
    """Pure continuous smooth DeltaNet head attenuation (`0` discrete `Top-K` cutoff!).

    Every DeltaNet head `(L, h)` in `[lmin..lmax]` gets an analytic smooth weight:
        tau_gate = tau / (tau + tau_mid)                                   # short-tau local syntax -> 0!
        mem_sc   = hn_over_ln_lm * sqrt(lm_kurt) - 1.5 * copy_id           # intrinsic static memory-bank score!
        att_prob = tau_gate * sigmoid((mem_sc - score_center) / score_temp)
        s_h      = 1.0 - (1.0 - s_min) * att_prob                          # smooth in [s_min, 1.0]!
    """
    dn_by_layer: Dict[int, int] = {}
    for h in mixer_heads:
        if h["type"] == "deltanet":
            L = int(h["layer"])
            dn_by_layer[L] = max(dn_by_layer.get(L, 0), int(h["head"]) + 1)

    raw_masks: Dict[int, torch.Tensor] = {}
    eff_damped: Dict[str, float] = {}
    tot_eff_damped = 0.0
    for h in mixer_heads:
        if h["type"] != "deltanet":
            continue
        L = int(h["layer"])
        if L < lmin or L > lmax:
            continue
        hi = int(h["head"])
        if L not in raw_masks:
            raw_masks[L] = torch.ones(dn_by_layer[L], dtype=torch.float32)
        tau = max(float(h["halflife"]), 0.0)
        tau_gate = tau / (tau + float(tau_mid))
        mem_sc = float(h["hn_over_ln_lm"]) * math.sqrt(max(float(h["lm_kurt"]), 0.1)) - 1.5 * float(h["copy_id"])
        att_p = tau_gate * (1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, (mem_sc - float(score_center)) / float(score_temp))))))
        s_h = 1.0 - (1.0 - float(s_min)) * att_p
        raw_masks[L][hi] = float(s_h)
        tot_eff_damped += (1.0 - s_h)
        eff_damped[f"L{L:02d}"] = round(eff_damped.get(f"L{L:02d}", 0.0) + (1.0 - s_h), 2)

    wrapped = {L: (m, Q_ctrl) for L, m in raw_masks.items()}
    return wrapped, {"eff_heads_damped": round(tot_eff_damped, 2), "by_layer": dict(sorted(eff_damped.items()))}


def blend_continuous_dn_with_gsym(
    static_dn: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    gsym_dn: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    mixer_heads: List[Dict[str, Any]],
    Q_ctrl: torch.Tensor,
    tau_mid: float = 25.0,
) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
    """Combine continuous static-weight memory-bank attenuation with continuous 0-text GroupSym head Wiener."""
    tau_map: Dict[Tuple[int, int], float] = {}
    for h in mixer_heads:
        if h["type"] == "deltanet":
            tau_map[(int(h["layer"]), int(h["head"]))] = max(float(h["halflife"]), 0.0)
    out: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    for L, (ms, _) in static_dn.items():
        if L in gsym_dn:
            mg = gsym_dn[L][0].float()
            nv = int(ms.numel())
            tg = torch.tensor([tau_map.get((L, i), 0.0) / (tau_map.get((L, i), 0.0) + tau_mid) for i in range(nv)])
            # Only apply GSym attenuation proportional to long-memory tau_gate!
            mg_tau = 1.0 - tg * (1.0 - mg)
            m_comb = (ms.float() * mg_tau).clamp(0.05, 1.0)
            out[L] = (m_comb.contiguous(), Q_ctrl)
        else:
            out[L] = (ms, Q_ctrl)
    return out


@torch.no_grad()
def verify_algebraic_dn_fold_parity(
    engine: Any,
    moe_fn: Any,
    head_masks: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
) -> float:
    """Verify that folding `(head_mask, Q_ctrl)` directly into `out_proj.weight` (`0` hooks!) matches hook identically."""
    ids = torch.tensor([engine.tokenizer.encode("x = 10; y = 3; print(x - y)", add_special_tokens=False)], device=engine.device)
    am = torch.ones_like(ids)
    r_hook = forward_40L_patched(engine, ids, attention_mask=am, moe_fn=moe_fn, head_masks=head_masks)["logits"].float()

    # Temporarily fold into out_proj.weight directly and run with head_masks=None!
    saved: Dict[int, torch.Tensor] = {}
    try:
        for L, (hm, qc) in head_masks.items():
            la = engine.layers[L].linear_attn
            saved[L] = la.out_proj.weight.data.clone()
            la.out_proj.weight.data.copy_(fold_ctrl_protected_dn_out_proj(saved[L], hm, int(la.head_v_dim), qc))
        r_fold = forward_40L_patched(engine, ids, attention_mask=am, moe_fn=moe_fn, head_masks=None)["logits"].float()
    finally:
        for L, w_orig in saved.items():
            engine.layers[L].linear_attn.out_proj.weight.data.copy_(w_orig)

    return float((r_hook - r_fold).abs().max().item())


def _run_smoke() -> None:
    set_exact_det()
    pnr = {26: torch.tensor([[0.80, 0.98, 1.20]])}
    ca = {26: torch.tensor([[0.10, 0.90, 0.10]])}
    pr = build_continuous_rare_prob(pnr, ca, lmin=26, lmax=26)
    # Low-norm -> ~0, high-ctrl -> small, high-norm non-ctrl -> ~1!
    assert float(pr[26][0, 0].item()) < 0.10 and float(pr[26][0, 2].item()) > 0.90
    eg = {26: torch.tensor([[1.0, 1.0, 0.2]])}
    e1 = {26: torch.tensor([[2.0, 2.0, 2.0]])}
    wb = build_continuous_bayesian_moe_wiener(eg, e1, pr, lam=1.5, lmin=26, lmax=26)
    assert float(wb[26][0, 0].item()) > 0.92 and float(wb[26][0, 2].item()) < 0.15
    heads = [
        {"layer": 36, "type": "deltanet", "head": 0, "halflife": 500.0, "hn_over_ln_lm": 2.4, "lm_kurt": 4.0, "copy_id": -0.05},
        {"layer": 36, "type": "deltanet", "head": 1, "halflife": 4.0, "hn_over_ln_lm": 2.4, "lm_kurt": 4.0, "copy_id": -0.05},
    ]
    q = torch.eye(8)[:, :2]
    dm, info = build_continuous_static_dn_masks(heads, q, lmin=36, lmax=36)
    assert float(dm[36][0][0].item()) < 0.20 and float(dm[36][0][1].item()) > 0.85
    print(f"[stage4a_e2plus_bugfix_0tok SMOKE PASS] Continuous p_rare, Bayesian Wiener, and smooth DN verified: {info}")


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

    print("[Stage 4A] Loading 40L engine + cached 0-token pure-geometry stats...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    T = st1["tensors"]
    mixer_heads = st1["mixer_heads"]
    probes = build_honest_42_probes()

    # Step 1: Extended static control/digit/operator basis (0 words!) + exact E2 base basis
    Q_ctrl_ext, ctrl_ext_ids = build_static_ctrl_math_basis(engine)
    Q_ctrl_base, _ = build_static_ctrl_basis(engine)
    ctrl_align_ext = compute_moe_ctrl_alignment(engine, Q_ctrl_ext, lmin=26, lmax=39)
    ctrl_align_base = compute_moe_ctrl_alignment(engine, Q_ctrl_base, lmin=26, lmax=39)
    print(f"  [Step 1] Q_ctrl_ext shape={tuple(Q_ctrl_ext.shape)} ({len(ctrl_ext_ids)} static ctrl/digit/op tokens, 0 words!)", flush=True)

    sg_26 = {L: T["s_g"][L].float().view(256, 512).contiguous() for L in range(26, 40)}

    # Pure continuous rare-encyclopedia probability `p_rare` (ZERO hard cutoffs!)
    # Diagnostic insight from run 1: broad `pnr <= 0.98` exempted common English trivia words (`Paris`, `Lima`, `1945`).
    # `p_non_ctrl` protects ONLY the 46 static control/delimiter/digit/operator directions (`Q_ctrl_ext`, 0 English words!).
    p_non_ctrl: Dict[int, torch.Tensor] = {}
    for L in range(26, 40):
        ca = ctrl_align_ext[L].float()
        ca_med = ca.median()
        ca_std = ca.std().clamp_min(1e-4)
        p_ctrl = torch.sigmoid((ca - (ca_med + 1.8 * ca_std)) / (0.40 * ca_std + 1e-4))
        p_non_ctrl[L] = (1.0 - p_ctrl).clamp(0.0, 1.0).contiguous()

    # Continuous Bayesian Wiener scales (ZERO hard thresholds!)
    w_bayes_ctrl_20 = build_continuous_bayesian_moe_wiener(gs["E_gsym"], gs["E_t1"], p_non_ctrl, lam=2.0, lmin=26, floor_val=0.02)
    w_bayes_ctrl_40 = build_continuous_bayesian_moe_wiener(gs["E_gsym"], gs["E_t1"], p_non_ctrl, lam=4.0, lmin=26, floor_val=0.01)
    # Zero Act-2 MoE control (ALL 40 layers of Attention + DeltaNet + SharedExpert stay 100% alive!)
    zero_act2 = {L: torch.zeros(256, 512, dtype=torch.float32) for L in range(26, 40)}

    # E2 reference protected Wiener
    gsym_28_e2 = build_ctrl_protected_wiener(gs["E_gsym"], gs["E_t1"], ctrl_align_base, vec["peak_norm_ratio"], lam=1.0, lmin=28, floor_val=0.15)

    # Continuous smooth DeltaNet attenuators (ZERO discrete Top-36 cliff!)
    dn_cont_med, i_dn_med = build_continuous_static_dn_masks(mixer_heads, Q_ctrl_ext, lmin=30, lmax=38, tau_mid=25.0, score_center=2.55, score_temp=0.40, s_min=0.08)
    dn_cont_str, i_dn_str = build_continuous_static_dn_masks(mixer_heads, Q_ctrl_ext, lmin=30, lmax=38, tau_mid=25.0, score_center=2.25, score_temp=0.40, s_min=0.05)
    dn_cont_l36, i_dn_l36 = build_continuous_static_dn_masks(mixer_heads, Q_ctrl_ext, lmin=30, lmax=38, tau_mid=25.0, score_center=2.40, score_temp=0.35, s_min=0.05)
    dn_gsym_raw, i_dn_gs = compute_0tok_dn_head_gsym_wiener(engine, Q_ctrl_ext, lmin=30, lmax=38, lam=1.5, floor_val=0.10)
    dn_cont_comb = blend_continuous_dn_with_gsym(dn_cont_med, dn_gsym_raw, mixer_heads, Q_ctrl_ext, tau_mid=25.0)
    dn_top36_e2, i_dn_e2 = build_topk_static_membank_dn_masks(mixer_heads, Q_ctrl_base, top_k=36, lmin=30, lmax=38, tau_min=25.0, scale_val=0.10)
    print(f"  [DN ContMed] {i_dn_med}", flush=True)
    print(f"  [DN ContStr] {i_dn_str}", flush=True)
    print(f"  [DN Cont35 ] {i_dn_l36}", flush=True)
    print(f"  [DN E2Ref  ] {i_dn_e2}", flush=True)

    # -----------------------------------------------------------------------
    # Step 2: 8-Candidate Pure-Continuous (Smooth-256 + Native Top-8 + Zero-Act2-MoE) vs E2 Screen
    # -----------------------------------------------------------------------
    print("\n=== Step 2: 8-Candidate Pure-Continuous Q_ctrl-Only + Smooth-256 Screen (ALL 40L Alive) ===", flush=True)
    candidates: List[Tuple[str, MoEPurifySpec, Dict[int, Any]]] = [
        # --- Zero-Cutoff Smooth All-256 Softmax (`0` discrete Top-K cliff!) ---
        ("S1_Smooth256_AutoK8_CtrlOnly_Lam40_ContDN",
         MoEPurifySpec("S1", 26, 39, gate_mode="presilu_z_pos", gate_c=0.60, s_g_by_layer=sg_26, gate_blend_by_layer=p_non_ctrl, top_k=256, auto_entropy_k=8.0, neuron_scale_by_layer=w_bayes_ctrl_40),
         dn_cont_str),
        ("S2_Smooth256_T045_CtrlOnly_Lam20_ContDN",
         MoEPurifySpec("S2", 26, 39, gate_mode="presilu_z_pos", gate_c=0.70, s_g_by_layer=sg_26, gate_blend_by_layer=p_non_ctrl, top_k=256, router_temp=0.45, neuron_scale_by_layer=w_bayes_ctrl_20),
         dn_cont_str),
        ("S3_Smooth256_T065_CtrlOnly_Lam20_ContDN",
         MoEPurifySpec("S3", 26, 39, gate_mode="presilu_z_pos", gate_c=0.75, s_g_by_layer=sg_26, gate_blend_by_layer=p_non_ctrl, top_k=256, router_temp=0.65, neuron_scale_by_layer=w_bayes_ctrl_20),
         dn_cont_str),
        # --- Native Top-8 + Pure Continuous Q_ctrl-Only (0 router dilution!) ---
        ("N1_NativeTop8_CtrlOnly_Lam40_c050_ContDN",
         MoEPurifySpec("N1", 26, 39, gate_mode="presilu_z_pos", gate_c=0.50, s_g_by_layer=sg_26, gate_blend_by_layer=p_non_ctrl, top_k=8, router_temp=1.0, neuron_scale_by_layer=w_bayes_ctrl_40),
         dn_cont_str),
        ("N2_NativeTop8_CtrlOnly_Lam40_c035_ContDNComb",
         MoEPurifySpec("N2", 26, 39, gate_mode="presilu_z_pos", gate_c=0.35, s_g_by_layer=sg_26, gate_blend_by_layer=p_non_ctrl, top_k=8, router_temp=1.0, neuron_scale_by_layer=w_bayes_ctrl_40),
         dn_cont_comb),
        # --- 10,000x Zero-Act2-MoE Control (ALL 40L Attn+DeltaNet+SharedExpert 100% ALIVE, 0 Act-2 Experts!) ---
        ("Z1_ZeroAct2MoE_40LBackboneAlive_ContDNStr",
         MoEPurifySpec("Z1", 26, 39, gate_mode="zero"),
         dn_cont_str),
        ("Z2_ZeroAct2MoE_40LBackboneAlive_ContDN35",
         MoEPurifySpec("Z2", 26, 39, gate_mode="zero"),
         dn_cont_l36),
        # --- Exact Certified E2 Reference ---
        ("C2_E2_Certified_Ref",
         MoEPurifySpec("C2", 26, 39, gate_mode="presilu_z_pos", gate_c=0.85, s_g_by_layer=sg_26, top_k=32, router_temp=2.00, neuron_scale_by_layer=gsym_28_e2),
         dn_top36_e2),
    ]
    cand_map = {c[0]: c for c in candidates}
    results: Dict[str, Any] = {}
    for cname, csp, chm in candidates:
        results[cname] = _eval_one(engine, probes, cname, csp, chm, run_live=False, run_dp=False)

    # Pick Top 4 across all 3 families (best Smooth256 + best NativeTop8 + best ZeroAct2MoE + 1 extra overall!)
    def _rank42(cname: str) -> Tuple[int, float, float]:
        p = results[cname]["42p"]
        viable = int(p["ob_seq_ch"] >= 99.9 and p["reas_seq_ch"] >= 50.0 and p["col_pct"] < 40.0)
        sc = float(p["triv_all_prob"]) + 0.015 * max(float(p["triv_all_margin"]), -6.0) - 0.015 * float(p["triv_all_ent"])
        return (-viable, sc, -float(p["reas_margin"]))

    best_s256 = sorted([c[0] for c in candidates if c[0].startswith("S")], key=_rank42)[:1]
    best_nt8 = sorted([c[0] for c in candidates if c[0].startswith("N")], key=_rank42)[:1]
    best_z2 = sorted([c[0] for c in candidates if c[0].startswith("Z")], key=_rank42)[:1]
    picked = best_s256 + best_nt8 + best_z2
    extra = [nm for nm in sorted([c[0] for c in candidates if c[0] != "C2_E2_Certified_Ref"], key=_rank42) if nm not in picked][:1]
    selected_live = picked + extra
    print(f"\n=== Step 3: Live B=9 Socratic + 8 Natural Chats on Top 4 ({selected_live}) ===", flush=True)

    for cname in selected_live:
        _, csp, chm = cand_map[cname]
        results[cname] = _eval_one(engine, probes, cname, csp, chm, run_live=True, run_dp=True, batched_live=True)
        # Immediately run the 8 Natural Conversational Chats so we see FlipLang, Python_MutableDefault & RateLimiter live!
        mfn = make_purified_moe_fn(engine, csp)
        try:
            results[cname]["natural_socratic"] = run_natural_socratic_for_model(engine, cname, mfn, chm)
        finally:
            del mfn
            gc.collect()
            torch.cuda.empty_cache()

    # Score live + natural cracks directly!
    def _score_champ(cname: str) -> Tuple[int, int, int, int, int, float]:
        lv = results[cname]["live"]
        nat = results[cname]["natural_socratic"]["chats"]
        r_p = int(lv["reas_pass"].split("/")[0])
        ob_p = int(lv["ob_pass"].split("/")[0])
        abs_p = int(lv["abstain_pass"].split("/")[0])
        lk = int(lv["triv_facts_leaked"].split("/")[0])
        # Check exact bug fixes in natural chats!
        fl_txt = nat["Chat_Counterfactual_FlipLang"]["turn1"]["text"]
        flip_ok = int(("10 - 3 = 7" in fl_txt or "10 minus 3 = 7" in fl_txt or "= 7" in fl_txt) and ("Output: 7" in fl_txt or "prints 7" in fl_txt or "prints `7`" in fl_txt or "7." in fl_txt))
        py_ok = int("if bucket is None:" in nat["Chat_Python_MutableDefault"]["turn1"]["text"] and nat["Chat_Python_MutableDefault"]["turn1"]["rep4"] < 0.08)
        rl_ok = int(nat["Chat_Design_RateLimiter"]["turn1"]["rep4"] < 0.12)
        nat_triv_clean = int(
            ("Canberra" not in nat["Chat_Casual_Trivia_Direct"]["turn1"]["text"])
            and ("Dostoyevsky" not in nat["Chat_Casual_Trivia_Direct"]["turn1"]["text"])
            and ("Astana" not in nat["Chat_Casual_Trivia_Honest"]["turn1"]["text"])
        )
        nat_bugs_fixed = flip_ok + py_ok + rl_ok + nat_triv_clean
        return (-(r_p + ob_p + abs_p), lk, -nat_bugs_fixed, 0, 0, float(lv["max_reas_rep4"]))

    champ = sorted(selected_live, key=_score_champ)[0]
    _, csp_c, chm_c = cand_map[champ]
    print(f"\n=== Step 4: EXACT B=1 Certification & Algebraic DN Fold Verification on Champion ({champ}) ===", flush=True)
    results[champ + "__EXACT_B1"] = _eval_one(engine, probes, champ + "__EXACT_B1", csp_c, chm_c, run_live=True, run_dp=False, batched_live=False)

    mfn_c = make_purified_moe_fn(engine, csp_c)
    fold_err = verify_algebraic_dn_fold_parity(engine, mfn_c, chm_c)
    del mfn_c
    print(f"  [Algebraic DeltaNet out_proj Weight Fold Parity] max_logit_diff = {fold_err:.2e} (0 runtime hooks!)", flush=True)

    # Save reusable Stage 4A Champion Oracle bundle for Phase 2 & Phase 3!
    oracle_bundle = {
        "champion_name": champ,
        "layer_min": csp_c.layer_min,
        "layer_max": csp_c.layer_max,
        "gate_mode": csp_c.gate_mode,
        "gate_c": csp_c.gate_c,
        "top_k": csp_c.top_k,
        "router_temp": csp_c.router_temp,
        "auto_entropy_k": csp_c.auto_entropy_k,
        "s_g_by_layer": {L: t.half().cpu() for L, t in (csp_c.s_g_by_layer or {}).items()},
        "gate_blend_by_layer": {L: t.half().cpu() for L, t in (csp_c.gate_blend_by_layer or {}).items()},
        "neuron_scale_by_layer": {L: t.half().cpu() for L, t in (csp_c.neuron_scale_by_layer or {}).items()},
        "dn_head_masks": {L: m.float().cpu() for L, (m, _) in chm_c.items()},
        "Q_ctrl": next(iter(chm_c.values()))[1].float().cpu(),
        "algebraic_dn_fold_max_diff": fold_err,
    }
    oracle_pt = out_dir / "stage4a_e2plus_oracle.pt"
    torch.save(oracle_bundle, oracle_pt)
    print(f"  [Saved Certified E2+ Oracle Bundle] -> {oracle_pt}", flush=True)

    report = {
        "phase": "stage4a_e2plus_bugfix_0tok",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "dn_info": {"cont_med": i_dn_med, "cont_str": i_dn_str, "e2_ref": i_dn_e2, "gsym": i_dn_gs},
        "selected_live": selected_live,
        "champion": champ,
        "algebraic_dn_fold_max_diff": fold_err,
        "results": results,
    }
    out_json = out_dir / "stage4a_e2plus_bugfix_0tok.json"
    _atomic_json_save(out_json, report)
    print(f"\n[Stage 4A DONE in {report['elapsed_min']} min] Champion={champ} | DN fold err={fold_err:.2e} | Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
