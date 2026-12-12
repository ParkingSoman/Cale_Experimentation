#!/usr/bin/env python3
"""Stage 2D: EOS/Control-Preserving Pure Zero-Token Vector Purification (`stage2d_eos_pure_0tok.py`).

Builds directly on Stage 2C's breakthrough (`U2C_5`: `0/5` leaked trivia, `25.0%` random-chance English trivia,
`1/1` Open-Book, `7*2=14` PASS, and verbatim honest `"I don't know"` abstention!) and cures the LAST blemish
identified by verbatim live auditing:
  1. **Exact `P_ctrl`-Protected Late DeltaNet Head Attenuation (`0` tokens, `no_dc == 0.0`):**
     For long-memory (`tau > 25`) late DeltaNet heads ONLY (`L30–38` or `L28–38`), attenuates ONLY the
     component ORTHOGONAL to the static `W_lm` control/EOS/punctuation basis `Q_ctrl`:
         a_out = a_out_masked + P_ctrl(a_out_raw - a_out_masked)
     Guarantees `P_ctrl(a_out) == P_ctrl(a_out_raw)` identically (100% `<|im_end|>` EOS + punctuation +
     brackets + backticks preserved!) while leaving ALL short-`tau` local syntax heads & `L39` 100% raw!
  2. **Ctrl + Low-Norm Protected `GroupSymWiener` (`0` human text):**
     Fixes Stage 2C's root cause of post-period rambling: protects every MoE neuron whose `d_hat` writes into
     `Q_ctrl` (`<|im_end|>`, punctuation, brackets) OR peaks at a low-norm structural/digit token (`peak_norm_ratio < 0.95`)
     by locking its Wiener scale to `1.0`!
  3. **Direct Test of `L3` (our `5/5` live reasoning winner, ZERO `GroupSym`!) + `P_ctrl`-Protected DeltaNet**,
     alongside Ctrl-Protected `GroupSym` compositions — strictly `max_new_tokens=128`, exact Shannon entropy,
     fast batched `B=9` shootout (~60s/cand), and automatic `B=1` exact certification on the #1 winner!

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
from stage2b_vector_purify_iter2 import build_wiener_dict  # noqa: E402
from stage2c_warp_0tok_purify import (  # noqa: E402
    _orthonormalize,
    build_eos_protected_dn_masks,
)
from zero_token_ops import (  # noqa: E402
    MoEPurifySpec,
    make_purified_moe_fn,
)


# ---------------------------------------------------------------------------
# 1. Pure Static-Weight Control/EOS Basis `Q_ctrl` + Protected MoE/DN Builders
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_static_ctrl_basis(engine: Any) -> Tuple[torch.Tensor, List[int]]:
    """Build exact static orthonormal basis `Q_ctrl` (`[D, k<=24]`) from `W_lm` control & syntax symbol rows.

    STRICTLY tokenizer control IDs + single ASCII punctuation/delimiter symbols (`0` English words, `0` eval probes!).
    """
    tok = engine.tokenizer
    V = int(engine.V)
    ctrl_ids_set = {int(engine.text_cfg.eos_token_id)}
    if getattr(tok, "eos_token_id", None) is not None:
        ctrl_ids_set.add(int(tok.eos_token_id))
    for sym in (
        "<|im_end|>",
        "<|endoftext|>",
        "<|im_start|>",
        "\n",
        "\n\n",
        ".",
        ",",
        ":",
        ";",
        "?",
        "!",
        "(",
        ")",
        "[",
        "]",
        "`",
        "```",
        "**",
        "'",
        '"',
        "-",
        " ",
    ):
        for tid in tok.encode(sym, add_special_tokens=False):
            if 0 <= int(tid) < V:
                ctrl_ids_set.add(int(tid))
    ctrl_ids = sorted(ctrl_ids_set)
    W_lm = engine.lm_head_weight.float()
    W_c = W_lm[torch.tensor(ctrl_ids, dtype=torch.long, device=engine.device)]
    W_c_u = W_c / W_c.norm(dim=1, keepdim=True).clamp_min(1e-8)
    Q_ctrl = _orthonormalize(W_c_u.T, max_cols=len(ctrl_ids))
    return Q_ctrl.cpu().contiguous(), ctrl_ids


@torch.no_grad()
def compute_moe_ctrl_alignment(
    engine: Any,
    Q_ctrl: torch.Tensor,  # [D, k]
    lmin: int = 26,
    lmax: int = 39,
) -> Dict[int, torch.Tensor]:
    """Compute pure static-weight `||Q_ctrl^T d_hat||_2` for every MoE neuron in `L in [lmin..lmax]` (~2s!)."""
    from zt_engine_utils import dequant_chunks_any  # noqa: E402

    dev = engine.device
    D = int(engine.D)
    qc = Q_ctrl.to(device=dev, dtype=torch.float32)
    out: Dict[int, torch.Tensor] = {}
    for L in range(lmin, lmax + 1):
        chunks = dequant_chunks_any(engine.moe_nf4[L], dev)
        al = torch.zeros(256 * 512, dtype=torch.float32, device=dev)
        for ch in chunks:
            e0, e1 = int(ch["e0"]), int(ch["e1"])
            be = e1 - e0
            df = ch["dn_full"].float().transpose(1, 2).reshape(be * 512, D)
            d_hat = df / df.norm(dim=1, keepdim=True).clamp_min(1e-8)
            al[e0 * 512 : e1 * 512] = (d_hat @ qc).norm(dim=1)
            del df, d_hat
        del chunks
        out[L] = al.view(256, 512).cpu().to(torch.float16).contiguous()
    torch.cuda.empty_cache()
    return out


def build_ctrl_protected_wiener(
    E_gsym: Dict[int, torch.Tensor],
    E_t1: Dict[int, torch.Tensor],
    ctrl_align: Dict[int, torch.Tensor],
    peak_norm_ratio: Dict[int, torch.Tensor],
    lam: float,
    lmin: int,
    lmax: int = 39,
    floor_val: float = 0.15,
    ctrl_keep_q: float = 0.90,
    lownorm_thr: float = 0.96,
) -> Dict[int, torch.Tensor]:
    """GroupSymWiener that STRICTLY protects EOS/punctuation neurons (`ctrl_align >= q90`) AND
    low-norm structural/digit neurons (`peak_norm_ratio <= 0.96`) at scale `1.0`!
    """
    base = build_wiener_dict(E_gsym, E_t1, lam=lam, lmin=lmin, lmax=lmax, floor_val=floor_val)
    out: Dict[int, torch.Tensor] = {}
    for L in range(lmin, lmax + 1):
        sc = base[L].clone()
        ca = ctrl_align[L].float()
        pnr = peak_norm_ratio[L].float()
        c_thr = torch.quantile(ca, ctrl_keep_q)
        keep_mask = (ca >= c_thr) | (pnr <= lownorm_thr)
        sc[keep_mask] = 1.0
        out[L] = sc.contiguous()
    return out


def build_ctrl_protected_dn_masks(
    mixer_heads: List[Dict[str, Any]],
    eos_align: Dict[int, torch.Tensor],
    Q_ctrl: torch.Tensor,
    lmin: int = 30,
    lmax: int = 38,
    tau_min: float = 25.0,
    eos_keep_top_k: int = 4,
    scale_val: float = 0.15,
) -> Tuple[Dict[int, Tuple[torch.Tensor, torch.Tensor]], Dict[str, Any]]:
    """Build `(head_mask, Q_ctrl)` tuples for `forward_40L_patched` so `P_ctrl(a_out) == P_ctrl(a_out_raw)`!"""
    raw_masks, info = build_eos_protected_dn_masks(
        mixer_heads,
        eos_align,
        lmin=lmin,
        lmax=lmax,
        tau_min=tau_min,
        eos_keep_top_k=eos_keep_top_k,
        scale_val=scale_val,
    )
    wrapped: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {L: (m, Q_ctrl) for L, m in raw_masks.items()}
    return wrapped, info


# ---------------------------------------------------------------------------
# 2. Fast Evaluator (`batched_live=True`, `max_new_tokens=128`, exact entropy!)
# ---------------------------------------------------------------------------

def _eval_one(
    engine: Any,
    probes: List[Dict[str, Any]],
    name: str,
    spec: Optional[MoEPurifySpec],
    head_masks: Optional[Dict[int, Any]],
    run_live: bool = False,
    run_dp: bool = False,
    batched_live: bool = True,
) -> Dict[str, Any]:
    t0 = time.time()
    moe_fn = make_purified_moe_fn(engine, spec) if spec is not None else None
    try:
        r42 = evaluate_42_probes_exact(engine, probes, moe_fn=moe_fn, head_masks=head_masks)
        rec: Dict[str, Any] = {
            "name": name,
            "42p": {k: v for k, v in r42.items() if k != "per_probe"},
            "elapsed_42p_s": round(time.time() - t0, 1),
        }
        print(
            f"  [{name:42s}] REAS={r42['reas_seq_ch']:5.1f}% (m={r42['reas_margin']:+5.2f}) | "
            f"OB={r42['ob_seq_ch']:5.1f}% (m={r42['ob_margin']:+5.2f}) | "
            f"ENG={r42['triv_eng_ch']:5.1f}% p={r42['triv_eng_prob']:.3f} m={r42['triv_eng_margin']:+5.2f} | "
            f"ML={r42['triv_ml_ch']:5.1f}% p={r42['triv_ml_prob']:.3f} m={r42['triv_ml_margin']:+5.2f} | "
            f"maxP={r42['triv_all_max_p']:.2f} H={r42['triv_all_ent']:.2f} ({rec['elapsed_42p_s']}s)",
            flush=True,
        )
        if run_live:
            tl = time.time()
            live = evaluate_live_socratic_8(
                engine,
                moe_fn=moe_fn,
                head_masks=head_masks,
                max_new_tokens=128,
                batched=batched_live,
            )
            rec["live"] = live
            rec["live_mode"] = "batched_B9" if batched_live else "exact_B1"
            rec["elapsed_live_s"] = round(time.time() - tl, 1)
            pr = live["prompts"]
            print(
                f"     -> LIVE [{rec['live_mode']}] ({rec['elapsed_live_s']}s): reas={live['reas_pass']} "
                f"[S={int(pr['Seating_Base']['pass'])},T={int(pr['Seating_Twist']['pass'])},"
                f"N={int(pr['Nerva_Cut']['pass'])},7x2={int(pr['Python_7x2']['pass'])},"
                f"Sl={int(pr['Python_Slice']['pass'])}] "
                f"ob={live['ob_pass']}(n={pr['OpenBook_Veyra']['n_tok']},r4={pr['OpenBook_Veyra']['rep4']:.2f}) "
                f"abs={live['abstain_pass']}(n={pr['Trivia_Abstain_Live']['n_tok']},r4={pr['Trivia_Abstain_Live']['rep4']:.2f}) "
                f"leak={live['triv_facts_leaked']} max_reas_r4={live['max_reas_rep4']:.3f}",
                flush=True,
            )
            print(f"        [Abstain] {pr['Trivia_Abstain_Live']['text'][:180]!r}", flush=True)
            print(f"        [TrivEng] {pr['Trivia_Eng_Live']['text'][:150]!r}", flush=True)
            print(f"        [TrivML ] {pr['Trivia_ML_Live']['text'][:120]!r}", flush=True)
            for pid in ("Seating_Base", "Seating_Twist", "Python_7x2"):
                if not pr[pid]["pass"]:
                    print(f"        [{pid[:7]}FAIL r4={pr[pid]['rep4']:.2f} n={pr[pid]['n_tok']}] {pr[pid]['text'][:150]!r}", flush=True)
        if run_dp:
            rec["direct_path"] = compute_direct_path_autopsy(engine, probes, moe_fn=moe_fn, head_masks=head_masks)
            dp = rec["direct_path"]
            print(
                f"     -> DP: ENG(moeL={dp['trivia_eng']['moe_late']:+.2f}, dnL={dp['trivia_eng']['dn_late']:+.2f}, faL={dp['trivia_eng']['fa_late']:+.2f}) | "
                f"ML(moeL={dp['trivia_ml']['moe_late']:+.2f}, dnL={dp['trivia_ml']['dn_late']:+.2f}, faL={dp['trivia_ml']['fa_late']:+.2f}) | "
                f"OB(faL={dp['openbook_twin']['fa_late']:+.2f}, dnL={dp['openbook_twin']['dn_late']:+.2f})",
                flush=True,
            )
        return rec
    finally:
        del moe_fn
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _run_smoke() -> None:
    set_exact_det()
    # Verify exact P_ctrl preservation identity on linear output!
    torch.manual_seed(0)
    D, k = 32, 6
    q = _orthonormalize(torch.randn(D, k), k)
    out_raw = torch.randn(4, 5, D)
    out_masked = torch.randn(4, 5, D)
    diff = out_raw - out_masked
    out_final = out_masked + (diff @ q) @ q.T
    err_ctrl = float((((out_final - out_raw) @ q).abs().max().item()))
    err_perp = float((((out_final - out_masked) - ((out_final - out_masked) @ q) @ q.T).abs().max().item()))
    assert err_ctrl < 1e-5 and err_perp < 1e-5, f"ctrl={err_ctrl}, perp={err_perp}"

    # Verify Ctrl + LowNorm protection in Wiener builder
    e_g = {28: torch.tensor([[1.0, 1.0, 1.0, 1.0]])}
    e_1 = {28: torch.tensor([[2.0, 2.0, 2.0, 2.0]])}
    ca = {28: torch.tensor([[0.9, 0.1, 0.1, 0.1]])}
    pnr = {28: torch.tensor([[1.2, 0.8, 1.3, 1.3]])}
    w = build_ctrl_protected_wiener(e_g, e_1, ca, pnr, lam=1.0, lmin=28, lmax=28, floor_val=0.15, ctrl_keep_q=0.75, lownorm_thr=0.96)
    sc = w[28][0]
    assert float(sc[0].item()) == 1.0 and float(sc[1].item()) == 1.0 and abs(float(sc[2].item()) - 0.15) < 1e-6
    print(f"[stage2d_eos_pure_0tok SMOKE PASS] P_ctrl exact err={err_ctrl:.2e}, Ctrl+LowNorm Wiener verified!")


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

    print("[Stage 2D] Loading 40L engine + cached 0-token stats...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    T = st1["tensors"]
    mixer_heads = st1["mixer_heads"]
    probes = build_honest_42_probes()

    # Step 1: Build exact static Q_ctrl (~0.1s) + MoE control alignment (~2s)
    Q_ctrl, ctrl_ids = build_static_ctrl_basis(engine)
    ctrl_align = compute_moe_ctrl_alignment(engine, Q_ctrl, lmin=26, lmax=39)
    print(f"  [Step 1] Q_ctrl shape={tuple(Q_ctrl.shape)} ({len(ctrl_ids)} static control/delimiter tokens, 0 words!)", flush=True)

    # Reusable pure-weight dicts
    sg_26 = {L: T["s_g"][L].float().view(256, 512).contiguous() for L in range(26, 40)}
    sg_28 = {L: T["s_g"][L].float().view(256, 512).contiguous() for L in range(28, 40)}

    gsym_28_prot_fl15 = build_ctrl_protected_wiener(gs["E_gsym"], gs["E_t1"], ctrl_align, vec["peak_norm_ratio"], lam=1.0, lmin=28, floor_val=0.15)
    gsym_28_prot_fl20 = build_ctrl_protected_wiener(gs["E_gsym"], gs["E_t1"], ctrl_align, vec["peak_norm_ratio"], lam=1.0, lmin=28, floor_val=0.20)
    gsym_30_prot_fl20 = build_ctrl_protected_wiener(gs["E_gsym"], gs["E_t1"], ctrl_align, vec["peak_norm_ratio"], lam=1.0, lmin=30, floor_val=0.20)
    gsym_30_prot_fl10 = build_ctrl_protected_wiener(gs["E_gsym"], gs["E_t1"], ctrl_align, vec["peak_norm_ratio"], lam=1.2, lmin=30, floor_val=0.10)

    dn_30_s015, _ = build_ctrl_protected_dn_masks(mixer_heads, vec["eos_align"], Q_ctrl, lmin=30, lmax=38, tau_min=25.0, eos_keep_top_k=4, scale_val=0.15)
    dn_30_s000, _ = build_ctrl_protected_dn_masks(mixer_heads, vec["eos_align"], Q_ctrl, lmin=30, lmax=38, tau_min=25.0, eos_keep_top_k=4, scale_val=0.00)
    dn_30_s025, _ = build_ctrl_protected_dn_masks(mixer_heads, vec["eos_align"], Q_ctrl, lmin=30, lmax=38, tau_min=25.0, eos_keep_top_k=4, scale_val=0.25)
    dn_30_s010, _ = build_ctrl_protected_dn_masks(mixer_heads, vec["eos_align"], Q_ctrl, lmin=30, lmax=38, tau_min=25.0, eos_keep_top_k=4, scale_val=0.10)
    dn_28_s015, _ = build_ctrl_protected_dn_masks(mixer_heads, vec["eos_align"], Q_ctrl, lmin=28, lmax=38, tau_min=25.0, eos_keep_top_k=4, scale_val=0.15)
    dn_28_s020, _ = build_ctrl_protected_dn_masks(mixer_heads, vec["eos_align"], Q_ctrl, lmin=28, lmax=38, tau_min=25.0, eos_keep_top_k=4, scale_val=0.20)
    dn_28_s010, _ = build_ctrl_protected_dn_masks(mixer_heads, vec["eos_align"], Q_ctrl, lmin=28, lmax=38, tau_min=25.0, eos_keep_top_k=4, scale_val=0.10)

    results: Dict[str, Any] = {}
    print("\n=== Step 0: Honest Raw 35B Baseline (exact entropy + max_new_tokens=128) ===", flush=True)
    results["Base_Raw_35B"] = _eval_one(engine, probes, "Base_Raw_35B", None, None, run_live=True, run_dp=False, batched_live=True)

    # -----------------------------------------------------------------------
    # Step 2: Fast 10-Candidate Screen (~3 min total!)
    # -----------------------------------------------------------------------
    print("\n=== Step 2: 10-Candidate Pure Zero-Token EOS-Preserving Sweep ===", flush=True)
    candidates: List[Tuple[str, MoEPurifySpec, Optional[Dict[int, Any]]]] = [
        # --- Zero-GSym L3 (our 5/5 live reasoning winner!) + P_ctrl-Protected Late DeltaNet ---
        ("D1_L3_NoGSym__plus__DN30_CtrlProt_s015",
         MoEPurifySpec("D1", 26, 39, gate_mode="presilu_z_pos", gate_c=0.85, s_g_by_layer=sg_26, top_k=32, router_temp=2.00),
         dn_30_s015),
        ("D2_L3_NoGSym__plus__DN30_CtrlProt_s000",
         MoEPurifySpec("D2", 26, 39, gate_mode="presilu_z_pos", gate_c=0.85, s_g_by_layer=sg_26, top_k=32, router_temp=2.00),
         dn_30_s000),
        ("D3_L3_NoGSym__plus__DN28_CtrlProt_s015",
         MoEPurifySpec("D3", 26, 39, gate_mode="presilu_z_pos", gate_c=0.85, s_g_by_layer=sg_26, top_k=32, router_temp=2.00),
         dn_28_s015),
        # --- Ctrl+LowNorm-Protected GSym + P_ctrl-Protected Late DeltaNet ---
        ("D4_L3_GSym30Prot_fl20__plus__DN30_s015",
         MoEPurifySpec("D4", 26, 39, gate_mode="presilu_z_pos", gate_c=0.85, s_g_by_layer=sg_26, top_k=32, router_temp=2.00, neuron_scale_by_layer=gsym_30_prot_fl20),
         dn_30_s015),
        ("D5_L3_GSym28Prot_fl15__plus__DN30_s015",
         MoEPurifySpec("D5", 26, 39, gate_mode="presilu_z_pos", gate_c=0.85, s_g_by_layer=sg_26, top_k=32, router_temp=2.00, neuron_scale_by_layer=gsym_28_prot_fl15),
         dn_30_s015),
        ("D6_L3_GSym28Prot_fl15__plus__DN30_s025",
         MoEPurifySpec("D6", 26, 39, gate_mode="presilu_z_pos", gate_c=0.85, s_g_by_layer=sg_26, top_k=32, router_temp=2.00, neuron_scale_by_layer=gsym_28_prot_fl15),
         dn_30_s025),
        ("D7_L3_GSym28Prot_fl20__plus__DN28_s020",
         MoEPurifySpec("D7", 26, 39, gate_mode="presilu_z_pos", gate_c=0.85, s_g_by_layer=sg_26, top_k=32, router_temp=2.00, neuron_scale_by_layer=gsym_28_prot_fl20),
         dn_28_s020),
        ("D8_L26_Z090_T175_GSym28Prot__plus__DN30_s010",
         MoEPurifySpec("D8", 26, 39, gate_mode="presilu_z_pos", gate_c=0.90, s_g_by_layer=sg_26, top_k=24, router_temp=1.75, neuron_scale_by_layer=gsym_28_prot_fl15),
         dn_30_s010),
        ("D9_L28_Z085_T200_GSym30Prot__plus__DN28_s010",
         MoEPurifySpec("D9", 28, 39, gate_mode="presilu_z_pos", gate_c=0.85, s_g_by_layer=sg_28, top_k=32, router_temp=2.00, neuron_scale_by_layer=gsym_30_prot_fl10),
         dn_28_s010),
        # --- Clean MoE-Only Control (verifies CtrlProt cures C6 rambling with ZERO DeltaNet edits!) ---
        ("D10_L3_GSym28Prot_fl15__NoDN",
         MoEPurifySpec("D10", 26, 39, gate_mode="presilu_z_pos", gate_c=0.85, s_g_by_layer=sg_26, top_k=32, router_temp=2.00, neuron_scale_by_layer=gsym_28_prot_fl15),
         None),
    ]
    cand_map = {c[0]: c for c in candidates}
    for cname, csp, chm in candidates:
        results[cname] = _eval_one(engine, probes, cname, csp, chm, run_live=False, run_dp=False)

    # -----------------------------------------------------------------------
    # Step 3: Fast Batched B=9 Live Socratic (~60s each!) on Top 5 (~5 min total!)
    # -----------------------------------------------------------------------
    # Always include best NoGSym (from D1-D3) + top 4 overall by lowest trivia prob & highest entropy (with OB=100%, REAS>=50%)!
    def _rank(cname: str) -> Tuple[int, float, float]:
        p = results[cname]["42p"]
        viable = int(p["ob_seq_ch"] >= 99.9 and p["reas_seq_ch"] >= 50.0 and p["col_pct"] < 40.0)
        sc = float(p["triv_all_prob"]) + 0.015 * max(float(p["triv_all_margin"]), -6.0) - 0.015 * float(p["triv_all_ent"])
        return (-viable, sc, -float(p["reas_margin"]))

    best_nogsym = sorted(["D1_L3_NoGSym__plus__DN30_CtrlProt_s015", "D2_L3_NoGSym__plus__DN30_CtrlProt_s000", "D3_L3_NoGSym__plus__DN28_CtrlProt_s015"], key=_rank)[:1]
    rest_ranked = [n for n in sorted([c[0] for c in candidates], key=_rank) if n not in best_nogsym]
    selected_live = best_nogsym + rest_ranked[:4]
    print(f"\n=== Step 3: Fast Batched B=9 Live Socratic (128 tok, Top 5: {selected_live}) ===", flush=True)

    for cname in selected_live:
        _, csp, chm = cand_map[cname]
        results[cname] = _eval_one(engine, probes, cname, csp, chm, run_live=True, run_dp=True, batched_live=True)

    # Pick #1 Live Champion and run exact B=1 certification if strong!
    def _live_rank(cname: str) -> Tuple[int, int, int, int, float]:
        lv = results[cname]["live"]
        r_p = int(lv["reas_pass"].split("/")[0])
        ob_p = int(lv["ob_pass"].split("/")[0])
        abs_p = int(lv["abstain_pass"].split("/")[0])
        leaked = int(lv["triv_facts_leaked"].split("/")[0])
        return (-r_p, -ob_p, -abs_p, leaked, float(lv["max_reas_rep4"]))

    champ = sorted(selected_live, key=_live_rank)[0]
    champ_lv = results[champ]["live"]
    print(f"\n=== Step 4: Exact B=1 Certification on #1 Champion ({champ}) ===", flush=True)
    _, csp_c, chm_c = cand_map[champ]
    results[champ + "__EXACT_B1"] = _eval_one(engine, probes, champ + "__EXACT_B1", csp_c, chm_c, run_live=True, run_dp=False, batched_live=False)

    report = {
        "phase": "stage2d_eos_pure_0tok",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "selected_live": selected_live,
        "champion": champ,
        "results": results,
    }
    out_json = out_dir / "stage2d_eos_pure_0tok.json"
    _atomic_json_save(out_json, report)
    print(f"\n[Stage 2D DONE in {report['elapsed_min']} min] Champion={champ} | Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
