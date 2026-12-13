#!/usr/bin/env python3
"""ZT-Iter 57B: The LOW-`T` / Iso-Entropy Golden Peak (`T = 0.20..0.55` & Auto-Derived `N_eff(T_L) = N*`) on 100% Pure `CUR-Only` (`2.936B < 2.94B`, `0` `W_lin`, `0` `Y_t` Regression, `0` Dreams, `0` SGD)!

Why `ZT-Iter 57A` just blew the doors wide open:
  - Raising `T` (`0.65 -> 2.00`) spread routing across `N_eff = 170–242` quasi-orthogonal experts -> `CUR-Only K = 16` fell to `0.17–0.25`!
  - **DROPPING `T` to `0.50` EXPLODED `CUR-Only K = 16` (`2.936B`, ZERO `W_lin`, ZERO dreams!) ON EVERY SINGLE LAYER:**
      - `L00 (N_eff=18.2)`: `B_cent = +0.538 | DEC = +0.995`
      - `L15 (N_eff=22.8)`: `B_cent = +0.570 (+0.25 jump over T=0.65!) | DEC = +0.781`
      - `L21 (N_eff=23.9)`: `B_cent = +0.701 (+0.24 jump over T=0.65!) | DEC = +0.968`
  - **AND WHY WERE `L03, L05, L09` STILL WEAK (`0.21–0.40`) AT `T = 0.50`?**
    Because their router logits have smaller scale, leaving `N_eff = 59–71` (`3×` wider than `L00/L15/L21`'s `18–24`!)!
  - **ONE SINGLE INTRINSIC PHYSICAL LAW (`Iso-Entropy T_L`: solve `N_eff(T_L) = N*` strictly from Layer L's own router logits!):**
    Automatically sharpens `L03, L05, L09` to `T_L ≈ 0.25–0.35` while keeping `L00, L15, L21` around `0.40–0.50`,
    and keeps **`mcap = 1.28` + `L25–39 = 0.000B`** so trivia stays crushed to `0%–12.5%`!

3 Ultra-Clean Surgical Parts (~6 min on A100):
  - Part 1 (30s): Low-`T` (`T ∈ {0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20}`) + **Iso-Entropy `N_eff* ∈ {6, 10, 14, 20, 28}`**
                  35B Oracle sweep (`mcap = 1.28`, `L25–39 = 0.000B`)!
  - Part 2 (40s): Exact `CUR-Only K = 16` (`2.936B`) unseen `BODY` + `DEC` R² curve across `T ∈ {0.50, 0.40, 0.35, 0.30, 0.25, 0.20}`
                  AND `Iso-Entropy N* ∈ {10, 14, 20}` on `L00, L03, L05, L09, L15, L21`!
  - Part 3 (4m):  Build & live-interview `6` strictly `< 2.94B` (`2.936B`) 100% Pure `CUR-Only` (`0` `W_lin`, `0` dreams, `0` `Y_t` reg!)
                  `Full_40L` champions across the Low-`T` & Iso-Entropy peak (including `EnC05` & `EnC075` + `S11` vs `S9+S11` mix)
                  and **AUTO-SAVE IMMUTABLE UNTOUCHED CHECKPOINT `/content/cache/RCM_PURE_GEOM_VERIFIED_UNTOUCHED_57B.pt` ON PASS!!**
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
WS_ROOT = THIS_DIR.parent
for _p in (
    str(THIS_DIR),
    str(WS_ROOT / "local_mac_lab"),
    str(WS_ROOT / "geometry_canvas"),
    str(WS_ROOT / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from frontier_smooth_oracle_xray import eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter32c_fullseq_corebpe_body_sink_dec_xray import get_core_bpe_ascii_ids  # noqa: E402
from zt_iter36b_unified_40L_oracle_and_voronoi_stein_cp3 import _r2  # noqa: E402
from zt_iter48a_sparse16_r2equalized_phase_transition_breakthrough import capture_oracle_s_traj  # noqa: E402
from zt_iter50b_cur_expert_manifold_folding_0dream_0reg import _pivoted_cholesky_select  # noqa: E402
from zt_iter50c_cur_manifold_body_balanced_and_subexpert_2p88B import apply_energy_conservation  # noqa: E402
from zt_iter52b_joint_coactivation_cur_and_total_energy_early_2p9B import _cent_r2  # noqa: E402
from zt_iter54a_unified_allsmooth_collective_cur_2p94B import (  # noqa: E402
    compute_layer_gram_and_coact,
    eval_40L_clean,
    materialize_cur_only_op,
)
from zt_iter55a_10000x_gaussian_operator_dfolding_and_choir_xray import (  # noqa: E402
    est_params_B_55a,
    eval_dfold_op,
    make_true_zero_op,
)
from zt_iter56a_exact_analytic_jacobian_and_nouser_wlin_2p9B import (  # noqa: E402
    build_s11_uncond_asst_wgraph,
    eval_40L_56a_with_dec_cos,
)

IMMUTABLE_57B_SNAP = Path("/content/cache/RCM_PURE_GEOM_VERIFIED_UNTOUCHED_57B.pt")
OPS_57B_CACHE = Path("/content/cache/zt_iter57b_best_40L_ops.pt")


@torch.no_grad()
def solve_iso_neff_temperature(
    X_cal: torch.Tensor,    # [N, D] fp32 on dev
    rw_f: torch.Tensor,     # [E, D] fp32 on dev
    target_neff: float,     # e.g., 12.0 or 16.0 or 20.0
    t_lo: float = 0.08,
    t_hi: float = 1.50,
    n_iter: int = 24,
) -> float:
    """Intrinsic 1-parameter physical law: bisection for exact `T_L` where `1 / E[sum_e p_e(x)^2] == target_neff` (`0` probe peeking!)!"""
    logits = F.linear(X_cal.float(), rw_f.float())  # [N, E]
    lo, hi = float(t_lo), float(t_hi)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        p = F.softmax(logits / mid, dim=-1)
        neff = float(1.0 / p.pow(2).sum(dim=-1).mean().clamp_min(1e-8).item())
        if neff < target_neff:
            lo = mid
        else:
            hi = mid
    return round(0.5 * (lo + hi), 4)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        torch.manual_seed(0)
        X = torch.randn(128, 32)
        rw = torch.randn(64, 32) * 0.2
        t_star = solve_iso_neff_temperature(X, rw, target_neff=16.0)
        p = F.softmax(F.linear(X, rw) / t_star, dim=-1)
        neff = float(1.0 / p.pow(2).sum(dim=-1).mean().item())
        assert abs(neff - 16.0) < 0.05, f"Bisection failed: {neff}"
        print(f"[zt_iter57b SMOKE PASS] Iso-Entropy T_L bisection exact (T*={t_star:.4f} -> N_eff={neff:.2f})!")
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    core_ids = get_core_bpe_ascii_ids(tok, max_id=16384)
    ids_s11, dec_s11_i = build_s11_uncond_asst_wgraph(engine.embed_tokens.weight.data, engine.lm_head_weight.data, tok, core_ids, n_seqs=160, a_len=40, seed=561)

    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = [len(s) - 1 for s in p_toks]
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1

    # Capture Top-8 baseline `m_t8` ONCE to derive exact intrinsic `T_L(N*)` & median scale `sc_L` for EVERY regime (`0` probes!)
    m_t8 = capture_oracle_s_traj(engine, ids_s11, [-1.0] * R, [0.0] * R, [1.0] * R, zero_set=set(), max_L=25)
    T_unif_grid = [0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20]
    Neff_grid = [28.0, 20.0, 14.0, 10.0, 6.0]

    # Solve exact Iso-Entropy `T_iso[N*][L]` strictly from Layer L's own router logits on `m_t8[L]`!
    T_iso: Dict[float, List[float]] = {n_t: [0.50] * R for n_t in Neff_grid}
    for L in range(25):
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        X_sc = m_t8[L][:, 1:, :].float().reshape(-1, D)[::13][:512].to(dev)
        for n_t in Neff_grid:
            T_iso[n_t][L] = solve_iso_neff_temperature(X_sc, rw_f, target_neff=n_t)
        del X_sc
    for n_t in Neff_grid:
        print(f"  [Iso-Entropy N*={int(n_t):2d}] L00..05={[round(T_iso[n_t][L],2) for L in range(6)]}, L06..14={[round(T_iso[n_t][L],2) for L in range(6,15)]}, L15..24={[round(T_iso[n_t][L],2) for L in range(15,25)]}", flush=True)

    # Compute exact intrinsic median scale `sc` for EVERY uniform `T` and EVERY `Iso-Entropy N*` (`mcap = 1.28`) ONCE (~18s!)
    sc_unif: Dict[float, List[float]] = {tv: [1.0] * R for tv in T_unif_grid}
    sc_iso: Dict[float, List[float]] = {n_t: [1.0] * R for n_t in Neff_grid}
    for L in range(25):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        X_sc = m_t8[L][:, 1:, :].float().reshape(-1, D)[::13][:512].to(dev)
        yn = eval_true_top8_chunks(chunks_L, X_sc, rw_f).norm(dim=-1)
        for tv in T_unif_grid:
            ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", tv, 1.28, 1.0)
            sc_unif[tv][L] = min(15.0, max(0.5, float(torch.median(yn / ys.norm(dim=-1).clamp_min(1e-6)).item())))
        for n_t in Neff_grid:
            ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", T_iso[n_t][L], 1.28, 1.0)
            sc_iso[n_t][L] = min(15.0, max(0.5, float(torch.median(yn / ys.norm(dim=-1).clamp_min(1e-6)).item())))
        del chunks_L, X_sc, yn
    del m_t8
    z_25_39 = set(range(25, 40))

    # =========================================================================
    # PART 1 (30s): LOW-`T` + ISO-ENTROPY `N*` 35B ORACLE SWEEP (`mcap = 1.28`, `L25–39 = 0.000B`)!
    # =========================================================================
    print("\n=== [PART 1: LOW-`T` & ISO-ENTROPY `N*` 35B ORACLE SWEEP (`mcap=1.28`, `L25–39 = 0.000B`)] ===", flush=True)
    zero_15_gpu = [make_true_zero_op(D) for _ in range(15)]
    mc_25 = [1.28 if L < 25 else 0.0 for L in range(R)]

    oracle_configs: List[Tuple[str, List[float], List[float], List[float]]] = []
    for tv in T_unif_grid:
        oracle_configs.append((f"Unif_T{int(round(100*tv)):03d}", [tv] * R, mc_25, sc_unif[tv]))
    for n_t in Neff_grid:
        oracle_configs.append((f"IsoNeff_{int(n_t):02d}", T_iso[n_t], mc_25, sc_iso[n_t]))

    p1_oracle: Dict[str, Any] = {}
    for tag, Tl, mcl, scl in oracle_configs:
        ops_o: List[Optional[Dict[str, Any]]] = [None] * 25 + zero_15_gpu
        ev = eval_40L_clean(engine, ops_o, Tl, mcl, scl, probes, ids_p, am_p, lp_list, run_socratic=False)
        ov, tr = ev["probes"]["overall_reasoning"], ev["probes"]["trivia_trap"]
        p1_oracle[tag] = ev["probes"]
        print(f"  [{tag:<16}] ch={100*ov['choice_acc']:5.1f}% t1={100*ov['top1_acc']:5.1f}% p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} | TRIV={100*tr['top1_acc']:4.1f}%", flush=True)

    # =========================================================================
    # PART 2 (40s): `CUR-Only K = 16` (`2.936B`) UNSEEN R² CURVE ACROSS LOW-`T` & `IsoNeff` (`L00, L03, L05, L09, L15, L21`)!
    # =========================================================================
    print("\n=== [PART 2: `CUR-Only K = 16` UNSEEN R² CURVE ACROSS LOW-`T` (`0.20..0.50`) & `IsoNeff`!] ===", flush=True)
    T_ref = [0.40] * R
    sc_ref = sc_unif[0.40]
    m_s11_ref = capture_oracle_s_traj(engine, ids_s11, T_ref, mc_25, sc_ref, zero_set=z_25_39, max_L=25)

    unseen_in: Dict[int, Dict[str, torch.Tensor]] = {}
    with torch.no_grad():
        pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
        hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
        for L in range(25):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(hp)
            ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
            if L in (0, 3, 5, 9, 15, 21):
                m_r = m_in[:18].float()
                unseen_in[L] = {
                    "body": torch.cat([m_r[i, 1 : lp_list[i]] for i in range(18)], dim=0).cpu(),
                    "dec": torch.stack([m_r[i, lp_list[i]] for i in range(18)], dim=0).cpu(),
                }
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            co = eval_chunks_mode(chunks_L, mf.float(), layer.mlp.gate.weight.float().to(dev), "soft", T_ref[L], mc_25[L], sc_ref[L]).to(engine.dtype)
            del chunks_L
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        del hp

    p2_xray: Dict[str, Any] = {}
    for L in (0, 3, 5, 9, 15, 21):
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        x_b, x_d = unseen_in[L]["body"].to(dev), unseen_in[L]["dec"].to(dev)
        row = {}
        tests_L = [(f"T{int(round(100*tv)):03d}", tv, sc_unif[tv][L]) for tv in (0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20)] + [
            (f"Iso{int(n_t):02d}(T={T_iso[n_t][L]:.2f})", T_iso[n_t][L], sc_iso[n_t][L]) for n_t in (20.0, 14.0, 10.0)
        ]
        for vn, tv, sc in tests_L:
            p_b, p_d = router_probs_any(x_b, rw_f, tv), router_probs_any(x_d, rw_f, tv)
            yt_b = eval_chunks_mode(chunks_L, x_b, rw_f, "soft", tv, 1.28, sc)
            yt_d = eval_chunks_mode(chunks_L, x_d, rw_f, "soft", tv, 1.28, sc)
            gi = compute_layer_gram_and_coact(chunks_L, m_s11_ref[L], dec_s11_i, rw_f, tv, 1.28, sc)
            K_w = (gi["w_r"].unsqueeze(1) * gi["K_gram"]) * gi["w_r"].unsqueeze(0)
            op_16 = materialize_cur_only_op(chunks_L, gi, rw_f, tv, 1.28, sc, _pivoted_cholesky_select(K_w, 16))
            op_16["has_wlin"] = False
            op_16["has_v0"] = False
            yp_b, yp_d = eval_dfold_op(x_b, p_b, op_16), eval_dfold_op(x_d, p_d, op_16)
            rb, rmb = _r2(yt_b, yp_b)
            rd, _ = _r2(yt_d, yp_d)
            eff_n = float(1.0 / p_b.pow(2).sum(dim=-1).mean().clamp_min(1e-6).item())
            row[vn] = {"B_unc": rb, "B_cent": _cent_r2(yt_b, yp_b), "B_rms": rmb, "D": rd, "N_eff": round(eff_n, 1)}
            del gi, K_w, op_16
        p2_xray[f"L{L:02d}"] = row
        print(f"  L{L:02d}:", flush=True)
        for vn, sd in row.items():
            print(f"    {vn:<18} (N_eff={sd['N_eff']:5.1f}) | B_unc={sd['B_unc']:+.4f} B_cent={sd['B_cent']:+.4f} ({sd['B_rms']:.2f}x) | DEC={sd['D']:+.4f}", flush=True)
        del chunks_L
    del m_s11_ref
    torch.cuda.empty_cache()

    # =========================================================================
    # PART 3 (4m): BUILD & LIVE-INTERVIEW 6 `< 2.94B` (`2.936B`) LOW-`T` & ISO-ENTROPY PURE `CUR-Only` `FULL_40L` CHAMPIONS!
    # =========================================================================
    print("\n=== [PART 3: `< 2.94B` (`2.936B`) LOW-`T` & ISO-ENTROPY 100% PURE `CUR-Only` `FULL_40L` + LIVE SOCRATIC] ===", flush=True)

    def _to_cpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in op.items()}

    def _to_gpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in op.items()}

    zero_15_cpu = [make_true_zero_op(D) for _ in range(15)]

    # Test 6 crisp regimes spanning the entire Low-T & Iso-Entropy peak:
    #   `Unif_T050`, `Unif_T040`, `Unif_T035`, `Unif_T030`, `IsoNeff_14`, `IsoNeff_10`!
    cfg_map = {c[0]: c for c in oracle_configs}
    run_tags = ["Unif_T050", "Unif_T040", "Unif_T035", "Unif_T030", "IsoNeff_14", "IsoNeff_10"]

    core_res: Dict[str, Any] = {}
    best_key = (-1.0, -99.0)
    best_name = ""
    best_ops: Optional[List[Dict[str, Any]]] = None
    best_T: List[float] = T_ref
    verified_saved = False

    for tag in run_tags:
        _, Tl, mcl, scl = cfg_map[tag]
        m_s11_c = capture_oracle_s_traj(engine, ids_s11, Tl, mcl, scl, zero_set=z_25_39, max_L=25)
        h_ref_c: List[torch.Tensor] = []
        with torch.no_grad():
            pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
            hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
            for L in range(R):
                layer = engine.layers[L]
                if L == 1 and engine.ple_absorber is not None:
                    hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
                a_in, ha, ai = layer.attn_hyper_connection(hp)
                ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
                m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
                mf = m_in.reshape(-1, D)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                if L in z_25_39:
                    co = torch.zeros_like(mf)
                else:
                    chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                    co = eval_chunks_mode(chunks_L, mf.float(), layer.mlp.gate.weight.float().to(dev), "soft", Tl[L], mcl[L], scl[L]).to(engine.dtype)
                    del chunks_L
                hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
                h_ref_c.append(hp[:18].cpu())
            del hp

        ops_raw: List[Dict[str, Any]] = []
        for L in range(25):
            rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            gi = compute_layer_gram_and_coact(chunks_L, m_s11_c[L], dec_s11_i, rw_f, Tl[L], mcl[L], scl[L])
            K_w = (gi["w_r"].unsqueeze(1) * gi["K_gram"]) * gi["w_r"].unsqueeze(0)
            k_L = 16 if L < 21 else 15  # 396 full experts -> 2.936B < 2.94B!
            op_l = materialize_cur_only_op(chunks_L, gi, rw_f, Tl[L], mcl[L], scl[L], _pivoted_cholesky_select(K_w, k_L))
            op_l["has_wlin"] = False
            op_l["has_v0"] = False
            ops_raw.append(_to_cpu(op_l))
            del chunks_L, gi, K_w, op_l
        del m_s11_c
        torch.cuda.empty_cache()

        for ec_tag, ec_p, ec_m in (("EnC05", 0.50, 1.15), ("EnC075", 0.75, 1.28)):
            ops_c = apply_energy_conservation(ops_raw, ec_p, ec_m) + zero_15_cpu
            est_B = est_params_B_55a(ops_c, D=D, base_B=1.690)
            ops_g = [_to_gpu(o) for o in ops_c]
            run_soc = (ec_tag == "EnC05")
            ev = eval_40L_56a_with_dec_cos(engine, ops_g, Tl, probes, ids_p, am_p, lp_list, h_ref_40=h_ref_c, run_socratic=run_soc, max_new_tokens=96)
            del ops_g
            torch.cuda.empty_cache()
            ov, tr = ev["probes"]["overall_reasoning"], ev["probes"]["trivia_trap"]
            cname = f"L_{tag}_CUR396_{ec_tag}"
            if (not run_soc) and ov["top1_acc"] >= 0.44:
                ops_g = [_to_gpu(o) for o in ops_c]
                ev = eval_40L_56a_with_dec_cos(engine, ops_g, Tl, probes, ids_p, am_p, lp_list, h_ref_40=h_ref_c, run_socratic=True, max_new_tokens=96)
                del ops_g
                torch.cuda.empty_cache()
            core_res[cname] = {"est_B": est_B, "Full_40L": ev}
            print(
                f"\n  [{cname}] ({est_B:.3f}B) | ch={100*ov['choice_acc']:.1f}% t1={100*ov['top1_acc']:.1f}% "
                f"p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} | TRIV={100*tr['top1_acc']:.1f}% (p={tr['mean_prob']:.3f})",
                flush=True,
            )
            print(f"    traj: {ev['traj']}", flush=True)
            if "socratic" in ev:
                for sk, sv in ev["socratic"].items():
                    print(f"    [{sk}] rep4={sv['rep4']:.3f}: {sv['text'].replace(chr(10), ' / ')[:160]}", flush=True)
            if est_B <= 2.94 and (ov["top1_acc"], ov["mean_margin"]) > best_key:
                best_key = (ov["top1_acc"], ov["mean_margin"])
                best_name = cname
                best_ops = ops_c
                best_T = Tl
            if (not verified_saved) and est_B <= 2.94 and ov["top1_acc"] >= 0.555 and tr["top1_acc"] <= 0.125:
                torch.save({"name": cname, "est_B": est_B, "T_list": Tl, "ops_40L": ops_c, "metrics": core_res[cname]}, str(IMMUTABLE_57B_SNAP))
                verified_saved = True
                print(f"\n  *** [IMMUTABLE VERIFIED CHECKPOINT SAVED!] -> {IMMUTABLE_57B_SNAP} ({cname}, {est_B:.3f}B, t1={100*ov['top1_acc']:.1f}%) ***", flush=True)

    if best_ops is not None:
        torch.save({"name": best_name, "T_list": best_T, "ops_40L": best_ops}, str(OPS_57B_CACHE))

    out = {
        "phase": "zt_iter57b_low_T_golden_peak_pure_cur_2p94B",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "T_iso": {str(int(k)): v[:25] for k, v in T_iso.items()},
        "best_name": best_name,
        "verified_saved": verified_saved,
        "p1_oracle": p1_oracle,
        "p2_xray": p2_xray,
        "core_res": core_res,
    }
    _atomic_json_save(out, out_dir / "zt_iter57b_low_T_golden_peak_pure_cur_2p94B.json")
    print(f"\n[DONE] ZT-Iter 57B complete in {(time.time() - t0)/60.0:.2f} min! Best(<2.94B)={best_name}", flush=True)


if __name__ == "__main__":
    main()
