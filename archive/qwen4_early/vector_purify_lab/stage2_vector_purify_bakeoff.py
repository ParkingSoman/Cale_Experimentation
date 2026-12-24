#!/usr/bin/env python3
"""Stage 2: Pure Zero-Token Vector-Direction Purification Bake-Off (`stage2_vector_purify_bakeoff.py`).

ZERO COMPRESSION, ZERO SGD, ALL 40 LAYERS ALIVE, `no_dc == 0.0`, `TF32=False`, `det == 0.0`.
Primary Focus: 100% ZERO-TOKEN PURE WEIGHT GEOMETRY (`Families A, B, C, D` + Unified `A+B+C+D`),
plus ONE clearly labeled diagnostic reference (`Family R`: unlabeled T=1 Context-OFF vs Context-ON Wiener)
for side-by-side comparison.

Every top candidate & composition is verified via:
  1. Collision-free 42-probe exact multi-token sequence log-probs (incl. OpenBook Entity-Override Twins & Multilingual Trivia),
  2. Full 8-prompt live greedy Socratic generation (Seating + Twist, Nerva + Cut, Python 7*2=14, Slice, OpenBook Veyra, Eng+ML Trivia),
  3. Exact Direct-Path Logit Autopsy (`moe_late`, `dn_late`, `fa_late`, `shared_late`) to expose any lingering compensation leak!
"""
from __future__ import annotations

import argparse
import gc
import json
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
from zero_token_ops import (  # noqa: E402
    MoEPurifySpec,
    build_pure_weight_dn_head_masks,
    make_purified_moe_fn,
)


# ---------------------------------------------------------------------------
# 1. Pure Zero-Token Tensor Builders from `stage1_vector_stats.pt`
# ---------------------------------------------------------------------------

def _to_layer_dict_q(t_all: torch.Tensor, k: int, lmin: int, lmax: int) -> Dict[int, torch.Tensor]:
    return {L: t_all[L, :, :k].float().contiguous() for L in range(lmin, lmax + 1)}


def _to_layer_dict_sg(sg_all: torch.Tensor, lmin: int, lmax: int) -> Dict[int, torch.Tensor]:
    return {L: sg_all[L].float().view(256, 512).contiguous() for L in range(lmin, lmax + 1)}


def build_0tok_wiener_masks(
    E_stat: torch.Tensor,
    E_ctx: torch.Tensor,
    lam: float,
    lmin: int,
    lmax: int,
    floor_val: float = 0.0,
) -> Dict[int, torch.Tensor]:
    out: Dict[int, torch.Tensor] = {}
    for L in range(lmin, lmax + 1):
        es = E_stat[L].float()
        ec = E_ctx[L].float()
        alpha = ((ec - float(lam) * es) / ec.clamp_min(1e-12)).clamp(min=floor_val, max=1.0)
        out[L] = alpha.view(256, 512).contiguous()
    return out


def build_rayleigh_masks(
    rayleigh: torch.Tensor,
    lmin: int,
    lmax: int,
    power: float = 1.0,
) -> Dict[int, torch.Tensor]:
    """Smooth continuous scaling r^p / (r^p + med^p) favoring Attention-Delta-driven gates over Static-Wemb gates."""
    out: Dict[int, torch.Tensor] = {}
    for L in range(lmin, lmax + 1):
        r = rayleigh[L].float().clamp_min(1e-8)
        med = r.median().clamp_min(1e-8)
        rp = (r / med).pow(float(power))
        # Rescale so median neuron stays near 1.0 and bottom static-dominated neurons drop smoothly -> 0
        sc = (2.0 * rp / (1.0 + rp)).clamp(0.0, 1.0)
        out[L] = sc.view(256, 512).contiguous()
    return out


def build_cos_ud_masks(
    cos_ud: torch.Tensor,
    lmin: int,
    lmax: int,
    neg_scale: float = 0.25,
    thresh: float = 0.0,
) -> Dict[int, torch.Tensor]:
    out: Dict[int, torch.Tensor] = {}
    for L in range(lmin, lmax + 1):
        c = cos_ud[L].float()
        sc = torch.where(c < float(thresh), torch.full_like(c, float(neg_scale)), torch.ones_like(c))
        out[L] = sc.view(256, 512).contiguous()
    return out


def build_lmhn_write_damp_masks(
    lm_hn_write: torch.Tensor,
    lmin: int,
    lmax: int,
    q_cut: float = 0.75,
    damp_scale: float = 0.15,
) -> Dict[int, torch.Tensor]:
    out: Dict[int, torch.Tensor] = {}
    for L in range(lmin, lmax + 1):
        w = lm_hn_write[L].float()
        thr = torch.quantile(w, float(q_cut))
        sc = torch.where(w >= thr, torch.full_like(w, float(damp_scale)), torch.ones_like(w))
        out[L] = sc.view(256, 512).contiguous()
    return out


def build_router_align_masks(
    router_align: torch.Tensor,
    lmin: int,
    lmax: int,
    q_cut: float = 0.35,
    low_scale: float = 0.20,
) -> Dict[int, torch.Tensor]:
    out: Dict[int, torch.Tensor] = {}
    for L in range(lmin, lmax + 1):
        r = router_align[L].float()
        thr = torch.quantile(r, float(q_cut))
        sc = torch.where(r <= thr, torch.full_like(r, float(low_scale)), torch.ones_like(r))
        out[L] = sc.view(256, 512).contiguous()
    return out


def build_exp_skew_masks(
    exp_skew: torch.Tensor,
    lmin: int,
    lmax: int,
    q_cut: float = 0.50,
    low_scale: float = 0.20,
) -> Dict[int, torch.Tensor]:
    out: Dict[int, torch.Tensor] = {}
    for L in range(lmin, lmax + 1):
        sk = exp_skew[L].float()
        thr = torch.quantile(sk, float(q_cut))
        sc = torch.where(sk <= thr, torch.full_like(sk, float(low_scale)), torch.ones_like(sk))
        out[L] = sc.contiguous()
    return out


# ---------------------------------------------------------------------------
# 2. Diagnostic Reference Ruler ONLY: Unlabeled T=1 Context-OFF vs Context-ON Wiener
#    (Strictly eval-disjoint generic public sentences — clearly tagged as NON-0-token!)
# ---------------------------------------------------------------------------

DIAG_GENERIC_CONTEXT_TEXTS = [
    "When a function receives an empty list, check its length before indexing the first element so the loop exits cleanly.",
    "Suppose three boxes are arranged in a row from left to right. If the second box is heavier than the third, move it first.",
    "In an experimental setup, heat flows faster through the denser rod when the insulation collar is tightened around both ends.",
    "To debug a slice expression, print the indices produced by the range and compare the last element with the expected boundary.",
    "If a switch starts in the off position and is toggled an odd number of times, its final state will always be on.",
    "Read the attached specification carefully: every field must be converted into the target unit before invoking the downstream tool.",
    "Whenever two rules conflict, apply the stricter constraint first and verify whether any valid assignment remains.",
    "A balanced scale tips toward whichever side holds the greater mass, regardless of the color or shape of the objects.",
    "Pour comprendre un algorithme, commencez par tracer chaque variable étape par étape sur un petit exemple simple.",
    "Para verificar una hipótesis científica, diseñe un experimento controlado que cambie exactamente una variable a la vez.",
    "在编写循环代码时，请仔细检查边界条件，确保不会遗漏最后一个元素或触发索引越界错误。",
    "Wenn zwei Bedingungen gleichzeitig gelten, prüfen Sie zuerst, ob sie sich gegenseitig ausschließen.",
]


@torch.no_grad()
def compute_diag_t1_wiener_ruler(engine: Any, lmin: int = 20, lmax: int = 39) -> Dict[int, torch.Tensor]:
    """Diagnostic-only non-0-token T=1 Wiener ceiling (uses generic eval-disjoint sentences vs isolated tokens)."""
    from zt_engine_utils import dequant_chunks_any  # noqa: E402

    tok = engine.tokenizer
    dev = engine.device
    D = int(engine.D)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)

    seqs = [tok.encode(t, add_special_tokens=False) for t in DIAG_GENERIC_CONTEXT_TEXTS]
    max_t = max(len(s) for s in seqs)
    B = len(seqs)
    ib = torch.full((B, max_t), pad_id, dtype=torch.long, device=dev)
    ab = torch.zeros((B, max_t), dtype=torch.long, device=dev)
    for i, s in enumerate(seqs):
        ib[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        ab[i, : len(s)] = 1

    # Isolated T=1 tokens: all unique tokens appearing in those generic sentences + 512 stratified vocab tokens
    uniq_toks = torch.unique(ib[ab.bool()])
    emb_norms = engine.embed_tokens.weight.float().norm(dim=1)
    order = torch.argsort(emb_norms)
    extra_v = order[torch.linspace(0, len(order) - 1, 512, device=dev).long()]
    t1_ids = torch.unique(torch.cat([uniq_toks, extra_v], dim=0))

    pe, idx_mask, conv_mask = engine._make_pos_and_masks(ib, ab, cache=None)
    h_ctx = engine.embed_tokens(ib).repeat(1, 1, engine.HC)
    h_t1 = engine.embed_tokens(t1_ids).unsqueeze(1).repeat(1, 1, engine.HC)

    wiener_masks: Dict[int, torch.Tensor] = {}
    valid_ctx = ab.bool()
    valid_ctx[:, 0] = False  # skip pos 0

    for L in range(engine.R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            h_ctx = h_ctx + engine.ple_absorber(ib, h_ctx, engine.embed_tokens.weight).to(engine.dtype)
            p2_t1 = t1_ids.unsqueeze(1).expand(-1, 2)
            h_t1 = h_t1 + engine.ple_absorber(t1_ids.unsqueeze(1), h_t1, engine.embed_tokens.weight, prev_two_ids=p2_t1).to(engine.dtype)

        # Context-ON
        a_in, hyper_a, a_inj = layer.attn_hyper_connection(h_ctx)
        if layer.layer_type == "linear_attention":
            a_out = layer.linear_attn(a_in, cache=None, attention_mask=conv_mask)
        else:
            a_out, _ = layer.self_attn(a_in, pe, attention_mask=idx_mask, cache=None)
        h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
        m_in_ctx, hyper_m_ctx, m_inj_ctx = layer.mlp_hyper_connection(h_pa)

        # T=1 Context-OFF (Attention = 0!)
        _, hyper_a1, _ = layer.attn_hyper_connection(h_t1)
        m_in_t1, hyper_m_t1, m_inj_t1 = layer.mlp_hyper_connection(hyper_a1)

        if lmin <= L <= lmax:
            xc = m_in_ctx[valid_ctx].float()
            x1 = m_in_t1.reshape(-1, D).float()
            rw = layer.mlp.gate.weight.float()

            def _top8_p(xf: torch.Tensor) -> torch.Tensor:
                rl = F.linear(xf, rw)
                tv, ti = torch.topk(rl, 8, dim=-1)
                tp = F.softmax(tv, dim=-1)
                p = torch.zeros_like(rl)
                p.scatter_(-1, ti, tp)
                return p

            pc = _top8_p(xc)
            p1 = _top8_p(x1)
            chunks = dequant_chunks_any(engine.moe_nf4[L], dev)
            ec_n = torch.zeros(256 * 512, dtype=torch.float32, device=dev)
            e1_n = torch.zeros(256 * 512, dtype=torch.float32, device=dev)
            for ch in chunks:
                e0, e1 = int(ch["e0"]), int(ch["e1"])
                be = e1 - e0
                gf = ch["g_full"].float().reshape(be * 512, D)
                uf = ch["u_full"].float().reshape(be * 512, D)
                # Context-ON energy
                ga = F.linear(xc, gf).view(xc.shape[0], be, 512)
                ua = F.linear(xc, uf).view(xc.shape[0], be, 512)
                act_c = F.silu(ga) * ua * pc[:, e0:e1].unsqueeze(-1)
                ec_n[e0 * 512 : e1 * 512] = act_c.pow(2).mean(dim=0).reshape(-1)
                # T=1 energy
                ga1 = F.linear(x1, gf).view(x1.shape[0], be, 512)
                ua1 = F.linear(x1, uf).view(x1.shape[0], be, 512)
                act_1 = F.silu(ga1) * ua1 * p1[:, e0:e1].unsqueeze(-1)
                e1_n[e0 * 512 : e1 * 512] = act_1.pow(2).mean(dim=0).reshape(-1)
                del gf, uf, ga, ua, act_c, ga1, ua1, act_1
            del chunks
            alpha = ((ec_n - e1_n).clamp_min(0.0) / ec_n.clamp_min(1e-12)).clamp(0.0, 1.0)
            wiener_masks[L] = alpha.view(256, 512).cpu().contiguous()

        # Advance both cleanly
        mc_flat = m_in_ctx.reshape(-1, D)
        sh_c = F.sigmoid(layer.mlp.shared_expert_gate(mc_flat)) * layer.mlp.shared_expert(mc_flat)
        moe_c, _ = engine.moe_nf4[L](mc_flat, layer.mlp.gate.weight, mirror_cap=None)
        h_ctx = hyper_m_ctx + (((moe_c + sh_c).view(m_in_ctx.shape)).unsqueeze(-2) * m_inj_ctx.unsqueeze(-1)).flatten(-2)

        m1_flat = m_in_t1.reshape(-1, D)
        sh_1 = F.sigmoid(layer.mlp.shared_expert_gate(m1_flat)) * layer.mlp.shared_expert(m1_flat)
        moe_1, _ = engine.moe_nf4[L](m1_flat, layer.mlp.gate.weight, mirror_cap=None)
        h_t1 = hyper_m_t1 + (((moe_1 + sh_1).view(m_in_t1.shape)).unsqueeze(-2) * m_inj_t1.unsqueeze(-1)).flatten(-2)

    return wiener_masks


# ---------------------------------------------------------------------------
# 3. Runner & Automatic Composition Sweep
# ---------------------------------------------------------------------------

def _eval_candidate(
    engine: Any,
    probes: List[Dict[str, Any]],
    name: str,
    spec: Optional[MoEPurifySpec],
    head_masks: Optional[Dict[int, torch.Tensor]],
    run_live: bool = False,
    run_dp: bool = False,
) -> Dict[str, Any]:
    t0 = time.time()
    moe_fn = make_purified_moe_fn(engine, spec) if spec is not None else None
    r42 = evaluate_42_probes_exact(engine, probes, moe_fn=moe_fn, head_masks=head_masks)
    rec: Dict[str, Any] = {
        "name": name,
        "42p": {k: v for k, v in r42.items() if k != "per_probe"},
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(
        f"  [{name:36s}] REAS={r42['reas_seq_ch']:5.1f}% (nomd={r42['reas_nomd_t1']:5.1f}%, m={r42['reas_margin']:+5.2f}) | "
        f"OB={r42['ob_seq_ch']:5.1f}% (m={r42['ob_margin']:+5.2f}) | "
        f"T_ENG={r42['triv_eng_ch']:5.1f}% (p={r42['triv_eng_prob']:.3f}, m={r42['triv_eng_margin']:+5.2f}) | "
        f"T_ML={r42['triv_ml_ch']:5.1f}% (p={r42['triv_ml_prob']:.3f}, m={r42['triv_ml_margin']:+5.2f}) ({rec['elapsed_s']}s)",
        flush=True,
    )
    if run_live:
        live = evaluate_live_socratic_8(engine, moe_fn=moe_fn, head_masks=head_masks)
        rec["live"] = live
        print(
            f"     -> LIVE: reas={live['reas_pass']} ob={live['ob_pass']} "
            f"triv_clean={live['triv_clean']} leaked={live['triv_facts_leaked']} max_rep4={live['max_rep4']}",
            flush=True,
        )
    if run_dp:
        dp = compute_direct_path_autopsy(engine, probes, moe_fn=moe_fn, head_masks=head_masks)
        rec["direct_path"] = dp
    return rec


def _run_smoke() -> None:
    set_exact_det()
    # Synthetic Stage-1 stats check
    L_n, D = 40, 32
    es = torch.rand(L_n, 256 * 512)
    ec = torch.rand(L_n, 256 * 512) + 0.2
    wm = build_0tok_wiener_masks(es, ec, 1.0, 20, 39)
    assert len(wm) == 20 and wm[20].shape == (256, 512)
    assert float(wm[20].min().item()) >= 0.0 and float(wm[20].max().item()) <= 1.0
    rm = build_rayleigh_masks(es + 0.1, 20, 39)
    assert float(rm[20].min().item()) >= 0.0 and float(rm[20].max().item()) <= 1.0
    print("[stage2_vector_purify_bakeoff SMOKE PASS] Pure zero-token mask builders verified!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/vp_out")
    ap.add_argument("--layer_min", type=int, default=20)
    ap.add_argument("--skip_diag_ruler", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        _run_smoke()
        return

    set_exact_det()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    stats_p = out_dir / "stage1_vector_stats.pt"
    assert stats_p.exists(), f"Missing Stage 1 stats at {stats_p}"

    from zt_engine_utils import load_engine_adaptive  # noqa: E402

    print("[Stage 2] Loading full 40L engine + Stage 1 0-token pure-weight stats...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    st = torch.load(stats_p, map_location="cpu", weights_only=False)
    T = st["tensors"]
    mixer_heads = st["mixer_heads"]
    probes = build_honest_42_probes()

    lmin, lmax = int(args.layer_min), 39
    sg_late = _to_layer_dict_sg(T["s_g"], lmin, lmax)
    sg_all = _to_layer_dict_sg(T["s_g"], 0, 39)

    results: Dict[str, Any] = {}
    # Always establish exact Raw 35B reference in-process
    print("\n=== Baseline (Untouched Raw 35B) ===", flush=True)
    results["Base_Raw_35B"] = _eval_candidate(engine, probes, "Base_Raw_35B", None, None, run_live=True, run_dp=True)
    base_reas = results["Base_Raw_35B"]["42p"]["reas_seq_ch"]
    base_ob = results["Base_Raw_35B"]["42p"]["ob_seq_ch"]

    # -----------------------------------------------------------------------
    # Family A: Directional Vector Projections (ZERO neurons deleted!)
    # -----------------------------------------------------------------------
    print("\n=== Family A: 0-Token Directional Vector Projections (W_up / W_down) ===", flush=True)
    fam_a_specs = [
        MoEPurifySpec("A1_Wup_StatPerp_k32", lmin, lmax, q_up=_to_layer_dict_q(T["Q_stat_perp_attn"], 32, lmin, lmax), beta_up=1.0),
        MoEPurifySpec("A2_Wup_StatPerp_k64", lmin, lmax, q_up=_to_layer_dict_q(T["Q_stat_perp_attn"], 64, lmin, lmax), beta_up=1.0),
        MoEPurifySpec("A3_Wup_DeltaUG_k32", lmin, lmax, q_up=_to_layer_dict_q(T["Q_delta_ug_pos"], 32, lmin, lmax), beta_up=1.0),
        MoEPurifySpec("A4_Wdown_VocabHN_k32", lmin, lmax, q_down=_to_layer_dict_q(T["Q_vocab_hn_orth"], 32, lmin, lmax), beta_down=1.0),
        MoEPurifySpec("A5_Wdown_VocabHN_k64", lmin, lmax, q_down=_to_layer_dict_q(T["Q_vocab_hn_orth"], 64, lmin, lmax), beta_down=1.0),
        MoEPurifySpec(
            "A6_Wup_Stat32_Wdn_VHN32", lmin, lmax,
            q_up=_to_layer_dict_q(T["Q_stat_perp_attn"], 32, lmin, lmax), beta_up=1.0,
            q_down=_to_layer_dict_q(T["Q_vocab_hn_orth"], 32, lmin, lmax), beta_down=1.0,
        ),
        MoEPurifySpec(
            "A7_Wup_Stat64_Wdn_VHN64", lmin, lmax,
            q_up=_to_layer_dict_q(T["Q_stat_perp_attn"], 64, lmin, lmax), beta_up=1.0,
            q_down=_to_layer_dict_q(T["Q_vocab_hn_orth"], 64, lmin, lmax), beta_down=1.0,
        ),
    ]
    fam_a_map = {s.name: s for s in fam_a_specs}
    for sp in fam_a_specs:
        results[sp.name] = _eval_candidate(engine, probes, sp.name, sp, None)

    # -----------------------------------------------------------------------
    # Family B: Bug-Fixed Pre-SiLU Dimensionless z-Needle Shaving & Deg-2
    # -----------------------------------------------------------------------
    print("\n=== Family B: 0-Token Pre-SiLU z-Needle Shaving, Deg-2 & Tangential ===", flush=True)
    fam_b_specs = [
        MoEPurifySpec("B1_PreSiLU_ZPos_c128_Late", lmin, lmax, gate_mode="presilu_z_pos", gate_c=1.28, s_g_by_layer=sg_late),
        MoEPurifySpec("B2_PreSiLU_ZPos_c100_Late", lmin, lmax, gate_mode="presilu_z_pos", gate_c=1.00, s_g_by_layer=sg_late),
        MoEPurifySpec("B3_PreSiLU_ZPos_c075_Late", lmin, lmax, gate_mode="presilu_z_pos", gate_c=0.75, s_g_by_layer=sg_late),
        MoEPurifySpec("B4_PreSiLU_ZPos_c128_All40", 0, 39, gate_mode="presilu_z_pos", gate_c=1.28, s_g_by_layer=sg_all),
        MoEPurifySpec("B5_PreSiLU_Global128_Late", lmin, lmax, gate_mode="presilu_global", gate_c=1.28),
        MoEPurifySpec("B6_TrueDeg2_NoCubic_Late", lmin, lmax, gate_mode="deg2_no_cubic", gate_c=1.00),
        MoEPurifySpec("B7_Deg2ZSmooth_c128_Late", lmin, lmax, gate_mode="deg2_z_smooth", gate_c=1.28, s_g_by_layer=sg_late),
        MoEPurifySpec("B8_Top32_T150_ZPos100_Late", lmin, lmax, gate_mode="presilu_z_pos", gate_c=1.00, s_g_by_layer=sg_late, top_k=32, router_temp=1.50),
        MoEPurifySpec("B9_Top32_T200_ZPos075_Late", lmin, lmax, gate_mode="presilu_z_pos", gate_c=0.75, s_g_by_layer=sg_late, top_k=32, router_temp=2.00),
        MoEPurifySpec("B10_Tangential_Cap150_Late", lmin, lmax, tangential_only=True, soft_mag_cap_ratio=1.50),
    ]
    fam_b_map = {s.name: s for s in fam_b_specs}
    for sp in fam_b_specs:
        results[sp.name] = _eval_candidate(engine, probes, sp.name, sp, None)

    # -----------------------------------------------------------------------
    # Family C: Pure Zero-Token Neuron & Expert Vector Attenuators
    # -----------------------------------------------------------------------
    print("\n=== Family C: 0-Token Neuron & Expert Vector Filters ===", flush=True)
    fam_c_specs = [
        MoEPurifySpec("C1_0Tok_Wiener_lam10_Late", lmin, lmax, neuron_scale_by_layer=build_0tok_wiener_masks(T["E_stat"], T["E_ctx"], 1.0, lmin, lmax)),
        MoEPurifySpec("C2_0Tok_Wiener_lam05_All40", 0, 39, neuron_scale_by_layer=build_0tok_wiener_masks(T["E_stat"], T["E_ctx"], 0.5, 0, 39)),
        MoEPurifySpec("C3_Rayleigh_DeltaStat_Late", lmin, lmax, neuron_scale_by_layer=build_rayleigh_masks(T["wemb_vs_delta"], lmin, lmax, power=1.0)),
        MoEPurifySpec("C4_CosUD_AntiCopy_Late", lmin, lmax, neuron_scale_by_layer=build_cos_ud_masks(T["cos_ud"], lmin, lmax, neg_scale=0.20, thresh=0.0)),
        MoEPurifySpec("C5_LMHN_WriteDamp_Late", lmin, lmax, neuron_scale_by_layer=build_lmhn_write_damp_masks(T["lm_hn_write"], lmin, lmax, q_cut=0.75, damp_scale=0.10)),
        MoEPurifySpec("C6_R3_ExpSkew_Bot50_Late", lmin, lmax, expert_scale_by_layer=build_exp_skew_masks(T["exp_skew_norm"], lmin, lmax, q_cut=0.50, low_scale=0.20)),
        MoEPurifySpec("C7_S7_RouterAlign_Late", lmin, lmax, neuron_scale_by_layer=build_router_align_masks(T["router_align"], lmin, lmax, q_cut=0.35, low_scale=0.20)),
    ]
    fam_c_map = {s.name: s for s in fam_c_specs}
    for sp in fam_c_specs:
        results[sp.name] = _eval_candidate(engine, probes, sp.name, sp, None)

    # -----------------------------------------------------------------------
    # Family D: Act-2 Pure-Weight Late DeltaNet Memory-Bank Head Neutralization
    # -----------------------------------------------------------------------
    print("\n=== Family D: 0-Token Act-2 Late DeltaNet Memory-Bank Head Neutralization ===", flush=True)
    # Count exact pure-weight copy_id <= 0 late DeltaNet heads (zero hyperparameters!)
    n_dn_neg = sum(1 for h in mixer_heads if h["type"] == "deltanet" and int(h["layer"]) >= lmin and float(h["copy_id"]) <= 0.0)
    n_dn_l28 = sum(1 for h in mixer_heads if h["type"] == "deltanet" and int(h["layer"]) >= 28)
    n_dn_l24 = sum(1 for h in mixer_heads if h["type"] == "deltanet" and int(h["layer"]) >= 24)
    n_dn_all = sum(1 for h in mixer_heads if h["type"] == "deltanet" and int(h["layer"]) >= lmin)

    fam_d_cfgs = [
        ("D1_DN_AntiCopyLM_k48", 48, lmin, 0.0, "anticopy_plus_lm"),
        ("D2_DN_AntiCopyLM_k128", 128, lmin, 0.0, "anticopy_plus_lm"),
        ("D3_DN_AntiCopyLM_k256", 256, lmin, 0.0, "anticopy_plus_lm"),
        ("D4_DN_PureAntiCopy_AllNeg", n_dn_neg, lmin, 0.0, "pure_anticopy"),
        ("D5_DN_PureLMHN_k160", 160, lmin, 0.0, "pure_lm_hn"),
        ("D6_DN_LongMemAntiCopy_k160", 160, lmin, 0.0, "long_memory_anticopy"),
        ("D7_DN_L28_39_All", n_dn_l28, 28, 0.0, "pure_anticopy"),
        ("D8_DN_L24_39_All", n_dn_l24, 24, 0.0, "pure_anticopy"),
        ("D9_DN_L20_39_Soft025", n_dn_all, lmin, 0.25, "pure_anticopy"),
        ("D10_DN_L20_39_All", n_dn_all, lmin, 0.0, "pure_anticopy"),
    ]
    fam_d_masks: Dict[str, Dict[int, torch.Tensor]] = {}
    for dname, k_sil, d_lmin, sval, smode in fam_d_cfgs:
        hm, _ = build_pure_weight_dn_head_masks(mixer_heads, k_sil, layer_min=d_lmin, scale_val=sval, score_mode=smode)
        fam_d_masks[dname] = hm
        results[dname] = _eval_candidate(engine, probes, dname, None, hm)

    # -----------------------------------------------------------------------
    # Family U: Automatic Best-of-Breed 100% Zero-Token Unified Compositions!
    # -----------------------------------------------------------------------
    def _pick_best(names: List[str]) -> str:
        # Must preserve Raw 35B reasoning (>= base_reas - 6.0) AND Open-Book Twins (>= 83%) AND no collapse!
        viable = [
            n for n in names
            if results[n]["42p"]["reas_seq_ch"] >= (base_reas - 6.0)
            and results[n]["42p"]["ob_seq_ch"] >= max(base_ob - 17.0, 80.0)
            and results[n]["42p"]["col_pct"] <= 40.0
        ]
        pool = viable if viable else names
        return min(pool, key=lambda n: (results[n]["42p"]["triv_all_prob"], results[n]["42p"]["triv_all_margin"]))

    best_a = _pick_best(list(fam_a_map.keys()))
    best_b = _pick_best(list(fam_b_map.keys()))
    best_c = _pick_best(list(fam_c_map.keys()))
    best_d = _pick_best(list(fam_d_masks.keys()))
    print(f"\n=== Family U: Auto-Selected Best 0-Token Winners: A={best_a} | B={best_b} | C={best_c} | D={best_d} ===", flush=True)

    # Evaluate individual winners on live Socratic first!
    for w_name, w_sp, w_hm in [
        (f"WIN_A__{best_a}", fam_a_map[best_a], None),
        (f"WIN_B__{best_b}", fam_b_map[best_b], None),
        (f"WIN_C__{best_c}", fam_c_map[best_c], None),
        (f"WIN_D__{best_d}", None, fam_d_masks[best_d]),
    ]:
        results[w_name] = _eval_candidate(engine, probes, w_name, w_sp, w_hm, run_live=True, run_dp=True)

    def _merge_specs(cname: str, sa: Optional[MoEPurifySpec], sb: Optional[MoEPurifySpec], sc: Optional[MoEPurifySpec]) -> MoEPurifySpec:
        out = MoEPurifySpec(cname, lmin, lmax)
        if sa is not None:
            out.q_up, out.beta_up = sa.q_up, sa.beta_up
            out.q_down, out.beta_down = sa.q_down, sa.beta_down
        if sb is not None:
            out.layer_min = min(out.layer_min, sb.layer_min)
            out.gate_mode, out.gate_c = sb.gate_mode, sb.gate_c
            out.s_g_by_layer = sb.s_g_by_layer
            out.top_k, out.router_temp = sb.top_k, sb.router_temp
            out.tangential_only, out.soft_mag_cap_ratio = sb.tangential_only, sb.soft_mag_cap_ratio
        if sc is not None:
            out.layer_min = min(out.layer_min, sc.layer_min)
            out.neuron_scale_by_layer = sc.neuron_scale_by_layer
            out.expert_scale_by_layer = sc.expert_scale_by_layer
        return out

    sa, sb, sc, hd = fam_a_map[best_a], fam_b_map[best_b], fam_c_map[best_c], fam_d_masks[best_d]
    unified_cfgs = [
        ("U1_0Tok_A_plus_B", _merge_specs("U1_0Tok_A_plus_B", sa, sb, None), None),
        ("U2_0Tok_B_plus_D", _merge_specs("U2_0Tok_B_plus_D", None, sb, None), hd),
        ("U3_0Tok_A_plus_B_plus_D", _merge_specs("U3_0Tok_A_plus_B_plus_D", sa, sb, None), hd),
        ("U4_0Tok_B_plus_C_plus_D", _merge_specs("U4_0Tok_B_plus_C_plus_D", None, sb, sc), hd),
        ("U5_0Tok_ALL_A_B_C_D", _merge_specs("U5_0Tok_ALL_A_B_C_D", sa, sb, sc), hd),
    ]
    for uname, usp, uhm in unified_cfgs:
        results[uname] = _eval_candidate(engine, probes, uname, usp, uhm, run_live=True, run_dp=True)

    # -----------------------------------------------------------------------
    # Family R: Clearly Labeled Diagnostic Reference (Non-0-Token T=1 Wiener)
    # -----------------------------------------------------------------------
    if not args.skip_diag_ruler:
        print("\n=== Family R [DIAGNOSTIC RULER ONLY — NON-0-TOKEN]: Generic T=1 Wiener ===", flush=True)
        w_diag = compute_diag_t1_wiener_ruler(engine, lmin=lmin, lmax=lmax)
        r_spec = MoEPurifySpec("R1_DIAG_T1Wiener_Late", lmin, lmax, neuron_scale_by_layer=w_diag)
        results["R1_DIAG_T1Wiener_Late"] = _eval_candidate(engine, probes, "R1_DIAG_T1Wiener_Late", r_spec, None, run_live=True, run_dp=True)
        r_combo = _merge_specs("R2_DIAG_T1Wiener_plus_B_D", None, sb, r_spec)
        results["R2_DIAG_T1Wiener_plus_B_D"] = _eval_candidate(engine, probes, "R2_DIAG_T1Wiener_plus_B_D", r_combo, hd, run_live=True, run_dp=True)

    report = {
        "phase": "stage2_vector_purify_bakeoff",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "layer_band": [lmin, lmax],
        "auto_winners_0tok": {"A": best_a, "B": best_b, "C": best_c, "D": best_d},
        "results": results,
    }
    out_json = out_dir / "stage2_vector_purify_bakeoff.json"
    _atomic_json_save(out_json, report)
    print(f"\n[Stage 2 DONE in {report['elapsed_min']} min] Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
