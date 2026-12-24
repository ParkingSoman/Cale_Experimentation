#!/usr/bin/env python3
"""ZT-Iter 56B: Exact `W_lin` Cutoff (`L_cut`) Discovery + `PivChol` Intrinsic `K_L` Allocation + `S11_UncondAsst` (`<= 2.94B`, `0` Dreams, `0` Human Data, `0` SGD)!

Why `ZT-Iter 56A` just exposed the exact physical cliff inside `L00–24`:
  1. Simply switching `S9` -> `S11_UncondAsst` (ZERO garbled user turn!) jumped pure `CUR-Only` (`J0`, `2.936B`, `0` `W_lin`!)
     to a NEW ALL-TIME `< 2.94B` pure-geometry record: **`50.0% ch / 27.8% t1 / p = 0.124 / m = +0.15 | TRIV = 0.0%`**!
  2. Adding `S11_Uncond_Wlin` (`J3`, `2.896B`) **BEAT `J0` ON EVERY SINGLE METRIC FROM `L00` TO `L19`**
     (`L19`: `cos = 0.69 vs 0.60`, `tc = 0.58 vs 0.48`, `dc = 0.53 vs 0.49`, `sk = 1.00`) —
     **AND THEN IN JUST `L20..24`, `W_lin` MURDERED `dc` (`0.53 -> 0.34`, crashing `p` `18×` from `0.124 -> 0.007`)!**

3 Ultra-Clean Surgical Parts (~6 min on A100, ALL strictly `<= 2.94B`, `0` dreams, `0` human data, `L25–39 = 0.000B`!):
  - **Part 1 (30s):** Exact `L_cut ∈ {0, 3, 6, 10, 14, 17, 19, 21, 23, 25}` & damping `alpha_W ∈ {0.5, 0.75, 1.0}` sweep
    putting `CUR14 + alpha_W * S11_Wlin` on `L00..L_cut-1` and pure `CUR16_NoWlin_EnC` on `L_cut..24`!
  - **Part 2 (45s):** `PivChol` Intrinsic Error-Allocated `K_L` (using `PivChol` Schur error curves, NOT `CollPiv` which hurt `L21`!)
    tested BOTH as **100% Pure `CUR-Only` (`0` `W_lin` anywhere, `2.936B`)** AND **with `S11_Wlin` strictly on `L00..best_L_cut`**
    (reinvesting the freed `W_lin` budget from `L_cut..24` directly into extra `CUR` experts on `L_cut..24` -> `<= 2.935B`!)!
  - **Part 3 (2.5m):**
    (a) Test **`L00–05` `Top-8` (`Ind14K` + `W_lin` vs `NoWlin`, which hit `L05 tc = 0.85` in `52A`!) + `L06–24` `PivChol` Error-Allocated `CUR` (`<= 2.938B`)**!
    (b) Whole-System Coupled Compressed Highway (`m_rcm[L]`) of the best `<= 2.94B` recipe + Live Socratic + Auto-Save IMMUTABLE checkpoint!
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
from zt_iter44a_whole_system_coupled_40L_analytic_dD_and_drift_heal import GSYS_44A_CACHE  # noqa: E402
from zt_iter47a_crack_L06_24_mid_choir_and_full40L_breakthrough import build_s9_clean_chat_wgraph  # noqa: E402
from zt_iter48a_sparse16_r2equalized_phase_transition_breakthrough import capture_oracle_s_traj  # noqa: E402
from zt_iter50b_cur_expert_manifold_folding_0dream_0reg import _pivoted_cholesky_select  # noqa: E402
from zt_iter50c_cur_manifold_body_balanced_and_subexpert_2p88B import apply_energy_conservation  # noqa: E402
from zt_iter52b_joint_coactivation_cur_and_total_energy_early_2p9B import build_total_energy_ind_silu_op  # noqa: E402
from zt_iter54a_unified_allsmooth_collective_cur_2p94B import (  # noqa: E402
    allocate_global_K,
    compute_layer_gram_and_coact,
    materialize_cur_only_op,
)
from zt_iter55a_10000x_gaussian_operator_dfolding_and_choir_xray import (  # noqa: E402
    build_top_ind_init,
    est_params_B_55a,
    eval_dfold_op,
    make_true_zero_op,
)
from zt_iter56a_exact_analytic_jacobian_and_nouser_wlin_2p9B import (  # noqa: E402
    build_s11_uncond_asst_wgraph,
    eval_40L_56a_with_dec_cos,
    solve_centered_wlin_residual,
)

IMMUTABLE_56B_SNAP = Path("/content/cache/RCM_PURE_GEOM_VERIFIED_UNTOUCHED_56B.pt")
OPS_56B_CACHE = Path("/content/cache/zt_iter56b_best_40L_ops.pt")


@torch.no_grad()
def pivchol_err_curve(K_gram: torch.Tensor, w_r: torch.Tensor, K_max: int = 36) -> Tuple[List[int], List[float]]:
    """Compute exact `PivChol` ordered pivots `S[:K_max]` AND exact weighted residual curve `err[0..K_max]` (`0` target regression!)!"""
    K_w = (w_r.unsqueeze(1) * K_gram.double()) * w_r.unsqueeze(0)
    K_w = 0.5 * (K_w + K_w.T)
    S = _pivoted_cholesky_select(K_w, K_max)
    tot = max(1e-12, float(torch.trace(K_w).item()))
    R = K_w.clone()
    ec = [1.0]
    for j in S:
        d = float(R[j, j].item())
        if d > 1e-12:
            col = R[:, j].clone()
            R.addr_(col, col, alpha=-1.0 / d)
            R = 0.5 * (R + R.T)
        ec.append(max(0.0, float(torch.trace(R).item()) / tot))
    while len(ec) <= K_max:
        ec.append(ec[-1])
    return S, ec


def _scale_wlin(op: Dict[str, Any], alpha: float) -> Dict[str, Any]:
    op2 = dict(op)
    if op2.get("has_wlin", False) and op2.get("W_lin") is not None:
        if alpha <= 0.0:
            op2["has_wlin"] = False
            op2["W_lin"] = None
        else:
            op2["W_lin"] = (op2["W_lin"].float() * float(alpha)).to(torch.bfloat16)
    return op2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        torch.manual_seed(0)
        E, D = 24, 16
        F_m = torch.randn(E, D, dtype=torch.float64)
        K_g = F_m @ F_m.T
        w = torch.rand(E, dtype=torch.float64) + 0.1
        S, ec = pivchol_err_curve(K_g, w, K_max=10)
        assert len(S) == 10 and ec[0] == 1.0 and ec[-1] <= ec[0] and all(ec[i] >= ec[i + 1] - 1e-9 for i in range(len(ec) - 1))
        print(f"[zt_iter56b SMOKE PASS] PivChol Schur error curve monotonic (1.0 -> {ec[-1]:.4f}) & imports OK!")
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    layer_sens = {L: 1.0 for L in range(25)}
    if GSYS_44A_CACHE.exists():
        G_sys_40 = torch.load(str(GSYS_44A_CACHE), map_location="cpu", weights_only=False)["G_sys"]
        trs = [float(torch.trace(G_sys_40[L].double()).item()) for L in range(25)]
        mean_tr = sum(trs) / 25.0
        layer_sens = {L: (trs[L] / max(1e-12, mean_tr)) ** 0.20 for L in range(25)}
        del G_sys_40

    core_ids = get_core_bpe_ascii_ids(tok, max_id=16384)
    ids_s9, dec_s9 = build_s9_clean_chat_wgraph(engine.embed_tokens.weight.data, engine.lm_head_weight.data, tok, core_ids, n_seqs=160, u_len=4, a_len=28, seed=471)
    ids_s11, dec_s11_i = build_s11_uncond_asst_wgraph(engine.embed_tokens.weight.data, engine.lm_head_weight.data, tok, core_ids, n_seqs=320, a_len=40, seed=561)

    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = [len(s) - 1 for s in p_toks]
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1

    # Intrinsic median scale `sc_all` for ALL-SMOOTH `L00–05: T=0.50, L06–24: T=0.65, mcap=1.28, L25–39=ZERO`:
    m_t8 = capture_oracle_s_traj(engine, ids_s9, [-1.0] * R, [0.0] * R, [1.0] * R, zero_set=set(), max_L=25)
    sc_all = [1.0] * R
    for L in range(25):
        Tv = 0.50 if L < 6 else 0.65
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        X_sc = m_t8[L][:, 1:, :].float().reshape(-1, D)[::13][:512].to(dev)
        yn = eval_true_top8_chunks(chunks_L, X_sc, rw_f).norm(dim=-1)
        ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", Tv, 1.28, 1.0)
        sc_all[L] = min(10.0, max(0.5, float(torch.median(yn / ys.norm(dim=-1).clamp_min(1e-6)).item())))
        del chunks_L, X_sc, yn, ys
    del m_t8

    T_all = [0.50 if L < 6 else 0.65 for L in range(R)]
    mc_all = [1.28 if L < 25 else 0.0 for L in range(R)]
    z_25_39 = set(range(25, 40))

    m_s11_p = [capture_oracle_s_traj(engine, ids_s11[i : i + 160], T_all, mc_all, sc_all, zero_set=z_25_39, max_L=25) for i in range(0, 320, 160)]
    m_s11 = [torch.cat([p[L] for p in m_s11_p], dim=0) for L in range(25)]
    del m_s11_p

    # Capture Oracle `h_ref_all` on unseen probes:
    h_ref_all: List[torch.Tensor] = []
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
                co = eval_chunks_mode(chunks_L, mf.float(), layer.mlp.gate.weight.float().to(dev), "soft", T_all[L], mc_all[L], sc_all[L]).to(engine.dtype)
                del chunks_L
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            h_ref_all.append(hp[:18].cpu())
        del hp

    def _to_cpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in op.items()}

    def _to_gpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in op.items()}

    zero_15_cpu = [make_true_zero_op(D) for _ in range(15)]

    # Build BOTH `ops_nowlin` (`CUR16_EnC`) AND `ops_wlin` (`CUR14 + S11_Wlin`) + exact `PivChol` error curves ONCE (~45s)!
    ops_nowlin: List[Dict[str, Any]] = []
    ops_wlin: List[Dict[str, Any]] = []
    piv_S_25: Dict[int, List[int]] = {}
    piv_ec_25: Dict[int, List[float]] = {}
    for L in range(25):
        Tv, mc, sc = T_all[L], mc_all[L], sc_all[L]
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        gi = compute_layer_gram_and_coact(chunks_L, m_s11[L][:160], dec_s11_i, rw_f, Tv, mc, sc)
        S_ord, ec = pivchol_err_curve(gi["K_gram"], gi["w_r"], K_max=36)
        piv_S_25[L] = S_ord
        piv_ec_25[L] = ec

        o0 = materialize_cur_only_op(chunks_L, gi, rw_f, Tv, mc, sc, S_ord[: (16 if L < 21 else 15)])
        o0["has_wlin"] = False
        o0["has_v0"] = False
        ops_nowlin.append(_to_cpu(o0))

        ob = materialize_cur_only_op(chunks_L, gi, rw_f, Tv, mc, sc, S_ord[:14])
        ob["has_wlin"] = False
        ob["has_v0"] = False
        X_s11_b = m_s11[L][:, 1:, :].to(dev).float().reshape(-1, D)
        x_sink = m_s11[L][:, 0, :].to(dev).float().mean(dim=0, keepdim=True)
        o_w = solve_centered_wlin_residual(ob, chunks_L, X_s11_b, x_sink, rw_f, Tv, mc, sc, centered=False, lam_w=0.15)
        ops_wlin.append(_to_cpu(o_w))
        del chunks_L, gi, o0, ob, o_w, X_s11_b
    torch.cuda.empty_cache()

    ops_nowlin_enc = apply_energy_conservation(ops_nowlin, 0.5, 1.15)

    # =========================================================================
    # PART 1 (25s): EXACT `L_cut` & `alpha_W` SWEEP (`L00..L_cut-1` W_lin + `L_cut..24` Pure CUR-Only EnC)!
    # =========================================================================
    print("\n=== [PART 1: EXACT `L_cut` & `alpha_W` SWEEP (`L00..L_cut-1` S11_Wlin + `L_cut..24` Pure CUR-Only)] ===", flush=True)
    p1_sweep: Dict[str, Any] = {}
    best_lcut, best_aw = 0, 0.0
    best_p1_key = (-1.0, -1.0, -99.0)

    for L_cut in (0, 3, 6, 10, 14, 17, 19, 21, 23, 25):
        aw_list = [1.0] if L_cut in (0, 25) else [1.0, 0.70, 0.45]
        for aw in aw_list:
            ops_mix = [_scale_wlin(ops_wlin[L], aw) for L in range(L_cut)] + [ops_nowlin_enc[L] for L in range(L_cut, 25)] + zero_15_cpu
            est_B = est_params_B_55a(ops_mix, D=D, base_B=1.690)
            ops_g = [_to_gpu(o) for o in ops_mix]
            ev = eval_40L_56a_with_dec_cos(engine, ops_g, T_all, probes, ids_p, am_p, lp_list, h_ref_40=h_ref_all, run_socratic=False)
            del ops_g
            ov, tr = ev["probes"]["overall_reasoning"], ev["probes"]["trivia_trap"]
            tag = f"Lcut{L_cut:02d}_aw{int(100*aw):03d}"
            p1_sweep[tag] = {"est_B": est_B, "probes": ev["probes"], "traj": ev["traj"]}
            print(
                f"  [{tag:<14}] ({est_B:.3f}B) | ch={100*ov['choice_acc']:5.1f}% t1={100*ov['top1_acc']:5.1f}% "
                f"p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} | TRIV={100*tr['top1_acc']:4.1f}% | L19={ev['traj']['L19']} | L24={ev['traj']['L24']} | L39={ev['traj']['L39']}",
                flush=True,
            )
            k_p1 = (ov["top1_acc"], ov["mean_prob"], ov["mean_margin"])
            if k_p1 > best_p1_key:
                best_p1_key = k_p1
                best_lcut = L_cut
                best_aw = aw
    torch.cuda.empty_cache()
    print(f"\n  [Part 1 Winner] L_cut={best_lcut}, alpha_W={best_aw} -> top1={100*best_p1_key[0]:.1f}%, p={best_p1_key[1]:.3f}, m={best_p1_key[2]:+.2f}!", flush=True)

    # =========================================================================
    # PART 2 (45s): `PivChol` INTRINSIC ERROR-ALLOCATED `K_L` + `L00–05` `Top-8` HYBRID (`<= 2.94B`)!
    # =========================================================================
    print("\n=== [PART 2: `PivChol` ERROR-ALLOCATED `K_L` + `L00–05` `Top-8` HYBRID + LIVE SOCRATIC (`<= 2.94B`)] ===", flush=True)

    # 2A: Pure `CUR-Only` (`0` `W_lin` anywhere, `sum K_L = 396`, `2.936B < 2.94B`) with `PivChol` allocation!
    K_alloc_pure = allocate_global_K(piv_ec_25, layer_sens, total_K=396, K_min=5, K_max=34)
    print("  [PivChol Pure K_L (sum=396)]: " + " ".join(f"L{L:02d}:{K_alloc_pure[L]}" for L in range(25)), flush=True)

    # 2B: `L00..best_lcut-1` gets `S11_Wlin` (`best_lcut * 1.333` experts cost) + remaining experts allocated by `PivChol`!
    wlin_expert_equiv = int((best_lcut * D * D + 3145983) // 3145984)
    tot_k_mix = max(150, 396 - wlin_expert_equiv)
    K_alloc_mix = allocate_global_K(piv_ec_25, layer_sens, total_K=tot_k_mix, K_min=5, K_max=34)
    print(f"  [PivChol Mix K_L (L_cut={best_lcut}, sum={sum(K_alloc_mix.values())})]: " + " ".join(f"L{L:02d}:{K_alloc_mix[L]}" for L in range(25)), flush=True)

    ops_c1_pure_alloc: List[Dict[str, Any]] = []
    ops_c2_mix_alloc: List[Dict[str, Any]] = []
    for L in range(25):
        Tv, mc, sc = T_all[L], mc_all[L], sc_all[L]
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        gi = compute_layer_gram_and_coact(chunks_L, m_s11[L][:160], dec_s11_i, rw_f, Tv, mc, sc)

        op_p = materialize_cur_only_op(chunks_L, gi, rw_f, Tv, mc, sc, piv_S_25[L][: K_alloc_pure[L]])
        op_p["has_wlin"] = False
        op_p["has_v0"] = False
        ops_c1_pure_alloc.append(_to_cpu(op_p))

        op_m = materialize_cur_only_op(chunks_L, gi, rw_f, Tv, mc, sc, piv_S_25[L][: K_alloc_mix[L]])
        op_m["has_wlin"] = False
        op_m["has_v0"] = False
        if L < best_lcut and best_aw > 0.0:
            X_s11_b = m_s11[L][:, 1:, :].to(dev).float().reshape(-1, D)
            x_sink = m_s11[L][:, 0, :].to(dev).float().mean(dim=0, keepdim=True)
            op_m = solve_centered_wlin_residual(op_m, chunks_L, X_s11_b, x_sink, rw_f, Tv, mc, sc, centered=False, lam_w=0.15)
            op_m = _scale_wlin(op_m, best_aw)
            del X_s11_b
        ops_c2_mix_alloc.append(_to_cpu(op_m))
        del chunks_L, gi, op_p, op_m
    torch.cuda.empty_cache()

    # 2C: `L00–05` `Top-8` `TotEn14K` (`6 × 14336` + `Vor` = `0.560B` — hit `L05 tc = 0.85` in `52A`!) + `L06–24` `PivChol` Error-Allocated `CUR-Only` (`sum K_L = 216`, `0.680B`) -> `2.930B < 2.94B`!
    print("  [Building C3 & C4: L00–05 Top-8 TotEn14K + L06–24 S11 PivChol Error-Allocated CUR-Only (<= 2.935B)]", flush=True)
    T_t8e = [-1.0 if L < 6 else 0.65 for L in range(R)]
    mc_t8e = [0.0 if L < 6 else (1.28 if L < 25 else 0.0) for L in range(R)]
    sc_t8e = [1.0 if L < 6 else sc_all[L] for L in range(R)]
    m_s11_t8e_p = [capture_oracle_s_traj(engine, ids_s11[i : i + 160], T_t8e, mc_t8e, sc_t8e, zero_set=z_25_39, max_L=25) for i in range(0, 320, 160)]
    m_s11_t8e = [torch.cat([p[L] for p in m_s11_t8e_p], dim=0) for L in range(25)]
    del m_s11_t8e_p

    # Recompute exact `PivChol` error curves on `L06..24` under `T_t8e`:
    piv_S_mid: Dict[int, List[int]] = {}
    piv_ec_mid: Dict[int, List[float]] = {}
    for L in range(6, 25):
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        gi = compute_layer_gram_and_coact(chunks_L, m_s11_t8e[L][:160], dec_s11_i, rw_f, T_t8e[L], mc_t8e[L], sc_t8e[L])
        S_m, ec_m = pivchol_err_curve(gi["K_gram"], gi["w_r"], K_max=32)
        piv_S_mid[L] = S_m
        piv_ec_mid[L] = ec_m
        del chunks_L, gi

    # Exact budget: `L00–05` (`14,336` IndSiLU + `W_lin` = `6 * (14336*6144 + 4.194M) = 0.554B`) + `L06–24` (`220` CUR-Only = `0.692B`) = `2.936B < 2.94B`!
    K_alloc_mid = allocate_global_K(piv_ec_mid, {L: layer_sens[L] for L in range(6, 25)}, total_K=220, K_min=4, K_max=30)
    print("  [C3/C4 Mid K_L (sum=220)]: " + " ".join(f"L{L:02d}:{K_alloc_mid[L]}" for L in range(6, 25)), flush=True)

    ops_c3_t8_nowlin: List[Dict[str, Any]] = []
    ops_c4_t8_wlin: List[Dict[str, Any]] = []
    for L in range(25):
        Tv, mc, sc = T_t8e[L], mc_t8e[L], sc_t8e[L]
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        if L < 6:
            X_sc = m_s11_t8e[L][:160, 1:, :].to(dev).float().reshape(-1, D)[::13][:512]
            op_e_nw = build_top_ind_init(chunks_L, X_sc, rw_f, -1.0, 0.0, 1.0, M_keep=15360, unrouted=False, has_wlin=False)
            op_e_w0 = build_top_ind_init(chunks_L, X_sc, rw_f, -1.0, 0.0, 1.0, M_keep=14336, unrouted=False, has_wlin=False)
            X_b = m_s11_t8e[L][:, 1:, :].to(dev).float().reshape(-1, D)
            x_sk = m_s11_t8e[L][:, 0, :].to(dev).float().mean(dim=0, keepdim=True)
            op_e_w = solve_centered_wlin_residual(op_e_w0, chunks_L, X_b, x_sk, rw_f, -1.0, 0.0, 1.0, centered=False, lam_w=0.15)
            # Compute `body_rms_ratio` on `op_e_nw` for EnCons:
            yp_n = eval_dfold_op(X_sc[:256], router_probs_any(X_sc[:256], rw_f, -1.0), op_e_nw)
            yt_n = eval_true_top8_chunks(chunks_L, X_sc[:256], rw_f)
            op_e_nw["body_rms_ratio"] = round(float(yp_n.norm().item() / yt_n.norm().clamp_min(1e-6).item()), 4)
            ops_c3_t8_nowlin.append(_to_cpu(op_e_nw))
            ops_c4_t8_wlin.append(_to_cpu(op_e_w))
            del X_sc, X_b, op_e_nw, op_e_w0, op_e_w, yp_n, yt_n
        else:
            gi = compute_layer_gram_and_coact(chunks_L, m_s11_t8e[L][:160], dec_s11_i, rw_f, Tv, mc, sc)
            op_m = materialize_cur_only_op(chunks_L, gi, rw_f, Tv, mc, sc, piv_S_mid[L][: K_alloc_mid[L]])
            op_m["has_wlin"] = False
            op_m["has_v0"] = False
            ops_c3_t8_nowlin.append(_to_cpu(op_m))
            ops_c4_t8_wlin.append(_to_cpu(op_m))
            del gi, op_m
        del chunks_L
    del m_s11_t8e
    torch.cuda.empty_cache()

    # Evaluate Part 1 Winner + C1..C4 with FULL Live Socratic!
    ops_p1_win = [_scale_wlin(ops_wlin[L], best_aw) for L in range(best_lcut)] + [ops_nowlin_enc[L] for L in range(best_lcut, 25)] + zero_15_cpu
    ops_c2_enc = [ops_c2_mix_alloc[L] if (L < best_lcut and best_aw > 0.0) else apply_energy_conservation([ops_c2_mix_alloc[L]], 0.5, 1.15)[0] for L in range(25)] + zero_15_cpu
    ops_c4_enc = ops_c4_t8_wlin[:6] + apply_energy_conservation(ops_c4_t8_wlin[6:], 0.5, 1.15) + zero_15_cpu

    candidates = [
        (f"C0_Part1Win_Lcut{best_lcut:02d}_aw{int(100*best_aw)}", ops_p1_win, T_all),
        ("C1_S11_PureCUR_PivCholAlloc396_EnC", apply_energy_conservation(ops_c1_pure_alloc, 0.5, 1.15) + zero_15_cpu, T_all),
        (f"C2_S11_Mix_Lcut{best_lcut:02d}_PivCholAlloc", ops_c2_enc, T_all),
        ("C3_Top8Early15K_NoWlin + MidAlloc220_EnC", apply_energy_conservation(ops_c3_t8_nowlin[:6], 0.5, 1.18) + apply_energy_conservation(ops_c3_t8_nowlin[6:], 0.5, 1.15) + zero_15_cpu, T_t8e),
        ("C4_Top8Early14K_S11Wlin + MidAlloc220_EnC", ops_c4_enc, T_t8e),
    ]

    core_res: Dict[str, Any] = {}
    best_key = (-1.0, -99.0)
    best_name = ""
    best_ops: Optional[List[Dict[str, Any]]] = None
    best_T: List[float] = T_all
    verified_saved = False

    for cname, ops_c, Tl_c in candidates:
        est_B = est_params_B_55a(ops_c, D=D, base_B=1.690)
        ops_g = [_to_gpu(op) for op in ops_c]
        ev = eval_40L_56a_with_dec_cos(engine, ops_g, Tl_c, probes, ids_p, am_p, lp_list, h_ref_40=h_ref_all, run_socratic=True, max_new_tokens=96)
        del ops_g
        torch.cuda.empty_cache()
        ov, tr = ev["probes"]["overall_reasoning"], ev["probes"]["trivia_trap"]
        core_res[cname] = {"est_B": est_B, "Full_40L": ev}
        print(
            f"\n  [{cname}] ({est_B:.3f}B) | ch={100*ov['choice_acc']:.1f}% t1={100*ov['top1_acc']:.1f}% "
            f"p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} | TRIV={100*tr['top1_acc']:.1f}% (p={tr['mean_prob']:.3f})",
            flush=True,
        )
        print(f"    traj: {ev['traj']}", flush=True)
        for sk, sv in ev["socratic"].items():
            print(f"    [{sk}] rep4={sv['rep4']:.3f}: {sv['text'].replace(chr(10), ' / ')[:160]}", flush=True)
        if est_B <= 2.94 and (ov["top1_acc"], ov["mean_margin"]) > best_key:
            best_key = (ov["top1_acc"], ov["mean_margin"])
            best_name = cname
            best_ops = ops_c
            best_T = Tl_c
        if (not verified_saved) and est_B <= 2.94 and ov["top1_acc"] >= 0.555 and tr["top1_acc"] <= 0.125:
            torch.save({"name": cname, "est_B": est_B, "T_list": Tl_c, "ops_40L": ops_c, "metrics": core_res[cname]}, str(IMMUTABLE_56B_SNAP))
            verified_saved = True
            print(f"\n  *** [IMMUTABLE VERIFIED CHECKPOINT SAVED!] -> {IMMUTABLE_56B_SNAP} ({cname}, {est_B:.3f}B, t1={100*ov['top1_acc']:.1f}%) ***", flush=True)

    if best_ops is not None:
        torch.save({"name": best_name, "T_list": best_T, "ops_40L": best_ops}, str(OPS_56B_CACHE))

    out = {
        "phase": "zt_iter56b_wlin_lcut_sweep_pivchol_alloc_and_top8_early_2p94B",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "best_lcut": best_lcut,
        "best_aw": best_aw,
        "K_alloc_pure": K_alloc_pure,
        "K_alloc_mix": K_alloc_mix,
        "K_alloc_mid": K_alloc_mid,
        "best_name": best_name,
        "verified_saved": verified_saved,
        "p1_sweep": p1_sweep,
        "core_res": core_res,
    }
    _atomic_json_save(out, out_dir / "zt_iter56b_wlin_lcut_sweep_pivchol_alloc_and_top8_early_2p94B.json")
    print(f"\n[DONE] ZT-Iter 56B complete in {(time.time() - t0)/60.0:.2f} min! Best(<2.94B)={best_name}", flush=True)


if __name__ == "__main__":
    main()
