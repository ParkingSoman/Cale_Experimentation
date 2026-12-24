#!/usr/bin/env python3
"""ZT-Iter 51A: Clean 25-Layer (`L00..L24`) Pure-Geometry X-Ray + Exact CUR Phase-Transition Curve (`0` Dreams, `0` Regression, `L25–39 = 0.000B`)!

Focused, minimal surgical run (~3 min on A100) to answer TWO exact questions:
  1. **Part 1 (ALL 25 layers `L00..L24`, 40s):**
     Why did `50C M1` (`U2_K16x384n` coupled) lose `-0.17` cosine inside `L10..L14` (`0.83 -> 0.66`), even though
     `CUR` doubled `BODY R²` on `L09, L15, L21` (`0.26 -> 0.58`)?
     Prints EVERY layer `L = 0..24` side-by-side (`IndSiLU` vs `CUR K=16 full 512n` vs `CUR K=24 full 512n`) on
     unseen `BODY R²`, `DEC R²`, `RMS`, and intrinsic `S9` operator residual error (`err_s9`)!
  2. **Part 2 (Clean Uncoupled `Full_40L` Phase-Transition Sweep + `< 2.90B` Intrinsic Error-Allocated Core, 90s):**
     - `C0_IndSiLU_UnCpl_2p88B`: Clean uncoupled `IndSiLU + VorStein` baseline (`L00–05: 9.2K`, `L06–24: 6.1K`, `L25–39: ZERO`)
     - `C1_CUR_K16_UnCpl`: `L00–05: 9.2K IndSiLU`, `L06–24: K=16 FULL 512n CUR` (isolates `coupled` & `C_sub=384` bugs!)
     - `C2_CUR_K24_UnCpl`: Diagnostic ceiling (`K=24 FULL 512n CUR` on `L06–24`) — does it cross `L24 cos >= 0.70` & `>= 55.6% t1`?
     - `C3_CUR_K32_UnCpl`: Diagnostic ceiling (`K=32 FULL 512n CUR` on `L06–24`) — exact pure-geometry phase-transition threshold!
     - `C4_ErrAlloc_PureGeom_2p90B`: STRICTLY `< 2.90B`! Allocates `K_L ∈ [4, 24]` across `L06–24` strictly proportional
       to each layer's intrinsic `S9` operator residual error (ZERO probe peeking!) + picks `IndSiLU` vs `CUR` purely from `S9`!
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
from zt_iter45b_vector_criticality_map_and_smooth_flow_oracle import _make_zero_op  # noqa: E402
from zt_iter47a_crack_L06_24_mid_choir_and_full40L_breakthrough import build_s9_clean_chat_wgraph  # noqa: E402
from zt_iter48a_sparse16_r2equalized_phase_transition_breakthrough import capture_oracle_s_traj  # noqa: E402
from zt_iter50c_cur_manifold_body_balanced_and_subexpert_2p88B import (  # noqa: E402
    _est_params_B_50c,
    build_cur_sub_layer_op,
    eval_40L_50c,
    eval_cur_sub_op,
)

OPS_51A_CACHE = Path("/content/cache/zt_iter51a_best_40L_ops.pt")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "test.json"
            _atomic_json_save({"ok": True}, p)
            assert p.exists()
        print("[zt_iter51a SMOKE PASS] Imports & _atomic_json_save(obj, path) verified OK!")
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    # Pure-geometry `S9_WGraph` (`0` dreams, `0` human data, `0` probing):
    core_ids = get_core_bpe_ascii_ids(tok, max_id=16384)
    ids_s9, dec_s9 = build_s9_clean_chat_wgraph(engine.embed_tokens.weight.data, engine.lm_head_weight.data, tok, core_ids, n_seqs=160, u_len=4, a_len=28, seed=471)

    # Exact intrinsic median scale `sc_065` for `Soft T=0.65, mcap=1.28`:
    m_s9_t8 = capture_oracle_s_traj(engine, ids_s9, [-1.0] * R, [0.0] * R, [1.0] * R, zero_set=set(), max_L=25)
    sc_065 = [1.0] * R
    for L in range(6, 25):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        X_sc = m_s9_t8[L][:, 1:, :].float().reshape(-1, D)[::13][:512].to(dev)
        yn = eval_true_top8_chunks(chunks_L, X_sc, rw_f).norm(dim=-1)
        ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", 0.65, 1.28, 1.0)
        sc_065[L] = min(10.0, max(0.5, float(torch.median(yn / ys.norm(dim=-1).clamp_min(1e-6)).item())))
        del chunks_L, X_sc, yn, ys
    del m_s9_t8

    T_list = [-1.0 if L < 6 else 0.65 for L in range(R)]
    mc_list = [0.0 if L < 6 else 1.28 for L in range(R)]
    sc_list = [1.0 if L < 6 else sc_065[L] for L in range(R)]
    z_25_39 = set(range(25, 40))

    m_s9 = capture_oracle_s_traj(engine, ids_s9, T_list, mc_list, sc_list, zero_set=z_25_39, max_L=25)

    # Read-only 26-probe microscope + Oracle trajectory for ALL 25 layers (`L00..L24`):
    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = [len(s) - 1 for s in p_toks]
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1

    unseen_in: Dict[int, Dict[str, torch.Tensor]] = {}
    h_oracle_40: List[torch.Tensor] = []
    with torch.no_grad():
        pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
        hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
        for L in range(R):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(hp)
            ao = (
                layer.linear_attn(a_in, cache=None, attention_mask=conv_p)
                if layer.layer_type == "linear_attention"
                else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            )
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            m_in, hm, mi = layer.mlp_hyper_connection(hpa)
            if L < 25:
                m_r = m_in[:18].float()
                unseen_in[L] = {
                    "body": torch.cat([m_r[i, 1 : lp_list[i]] for i in range(18)], dim=0).cpu(),
                    "dec": torch.stack([m_r[i, lp_list[i]] for i in range(18)], dim=0).cpu(),
                }
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            if L in z_25_39:
                co = torch.zeros_like(mf)
            elif T_list[L] < 0.0:
                co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
            else:
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                co = eval_chunks_mode(chunks_L, mf.float(), layer.mlp.gate.weight.float().to(dev), "soft", T_list[L], mc_list[L], sc_list[L]).to(engine.dtype)
                del chunks_L
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            h_oracle_40.append(hp[:18].cpu())
        del hp
    print(f"  [Setup] Ready in {time.time() - t0:.1f}s", flush=True)

    # =========================================================================
    # PART 1: EXACT ALL-25-LAYER (`L00..L24`) X-RAY (`IndSiLU` vs `CUR K=16` vs `CUR K=24` vs `CUR K=32`)
    # Also caches ops in CPU RAM so Part 2 takes ZERO extra build time!!
    # =========================================================================
    print("\n=== [PART 1: ALL-25-LAYER (`L00..L24`) PURE-GEOMETRY X-RAY (`0` Dreams, `0` Reg)] ===", flush=True)
    print(f"  {'L':>3} | {'T':>5} | {'IndSiLU (B / D)':<19} | {'CUR K=16 (B / D)':<19} | {'CUR K=24 (B / D)':<19} | {'CUR K=32 (B / D)':<19} | {'S9_r2(Ind/C16)':<14}", flush=True)

    ops_ind_25: List[Dict[str, Any]] = []
    ops_k16_25: List[Dict[str, Any]] = []
    ops_k24_25: List[Dict[str, Any]] = []
    ops_k32_25: List[Dict[str, Any]] = []
    layer_table: Dict[str, Any] = {}
    s9_err_k16: Dict[int, float] = {}
    s9_prefer_ind: Dict[int, bool] = {}

    def _to_cpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in op.items()}

    def _to_gpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in op.items()}

    for L in range(25):
        Tv, mc, sc = T_list[L], mc_list[L], sc_list[L]
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        x_b, x_d = unseen_in[L]["body"].to(dev), unseen_in[L]["dec"].to(dev)
        p_b, p_d = router_probs_any(x_b, rw_f, Tv), router_probs_any(x_d, rw_f, Tv)
        # Intrinsic `S9` held-out body check (strictly `S9` own distribution — ZERO probe peeking for allocation!):
        x_s9_chk = m_s9[L][128:, 1:, :].to(dev).float().reshape(-1, D)[::4][:384]
        p_s9_chk = router_probs_any(x_s9_chk, rw_f, Tv)

        if Tv < 0.0:
            yt_b = eval_true_top8_chunks(chunks_L, x_b, rw_f)
            yt_d = eval_true_top8_chunks(chunks_L, x_d, rw_f)
            yt_s9 = eval_true_top8_chunks(chunks_L, x_s9_chk, rw_f)
        else:
            yt_b = eval_chunks_mode(chunks_L, x_b, rw_f, "soft", Tv, mc, sc)
            yt_d = eval_chunks_mode(chunks_L, x_d, rw_f, "soft", Tv, mc, sc)
            yt_s9 = eval_chunks_mode(chunks_L, x_s9_chk, rw_f, "soft", Tv, mc, sc)

        def _eval_pair(op_l: Dict[str, Any]) -> Tuple[float, float, float]:
            rb, _ = _r2(yt_b, eval_cur_sub_op(x_b, p_b, op_l))
            rd, _ = _r2(yt_d, eval_cur_sub_op(x_d, p_d, op_l))
            rs9, _ = _r2(yt_s9, eval_cur_sub_op(x_s9_chk, p_s9_chk, op_l))
            return round(float(rb), 3), round(float(rd), 3), round(float(rs9), 3)

        M_ind = 9216 if L < 6 else 6144
        op_ind = build_cur_sub_layer_op(chunks_L, m_s9[L], dec_s9, rw_f, Tv, mc, sc, K_exp=0, M_ind_silu=M_ind)
        r_ind = _eval_pair(op_ind)
        ops_ind_25.append(_to_cpu(op_ind))

        if L < 6:
            # Early Top-8 layers (`L00–05`) already hit `77.8% t1` with `9.2K` IndSiLU — keep them fixed for `C1..C3`!
            ops_k16_25.append(ops_ind_25[-1])
            ops_k24_25.append(ops_ind_25[-1])
            ops_k32_25.append(ops_ind_25[-1])
            layer_table[f"L{L:02d}"] = {"Ind": r_ind}
            print(f"  L{L:02d} | {Tv:>5.2f} | {r_ind[0]:+.3f} / {r_ind[1]:+.3f}     | (Ind 9.2K fixed)    | (Ind 9.2K fixed)    | (Ind 9.2K fixed)    | {r_ind[2]:+.3f} /  --- ", flush=True)
            del op_ind, chunks_L
            continue

        op_k16 = build_cur_sub_layer_op(chunks_L, m_s9[L], dec_s9, rw_f, Tv, mc, sc, K_exp=16, C_sub=512)
        op_k24 = build_cur_sub_layer_op(chunks_L, m_s9[L], dec_s9, rw_f, Tv, mc, sc, K_exp=24, C_sub=512)
        op_k32 = build_cur_sub_layer_op(chunks_L, m_s9[L], dec_s9, rw_f, Tv, mc, sc, K_exp=32, C_sub=512)
        r_16, r_24, r_32 = _eval_pair(op_k16), _eval_pair(op_k24), _eval_pair(op_k32)
        ops_k16_25.append(_to_cpu(op_k16))
        ops_k24_25.append(_to_cpu(op_k24))
        ops_k32_25.append(_to_cpu(op_k32))
        s9_err_k16[L] = max(0.05, 1.0 - r_16[2])
        s9_prefer_ind[L] = (r_ind[2] > r_16[2] + 0.03)
        layer_table[f"L{L:02d}"] = {"Ind": r_ind, "K16": r_16, "K24": r_24, "K32": r_32}
        print(
            f"  L{L:02d} | {Tv:>5.2f} | {r_ind[0]:+.3f} / {r_ind[1]:+.3f}     "
            f"| {r_16[0]:+.3f} / {r_16[1]:+.3f}     | {r_24[0]:+.3f} / {r_24[1]:+.3f}     "
            f"| {r_32[0]:+.3f} / {r_32[1]:+.3f}     | {r_ind[2]:+.3f} / {r_16[2]:+.3f}",
            flush=True,
        )
        del op_ind, op_k16, op_k24, op_k32, chunks_L

    # =========================================================================
    # PART 2: CLEAN UNCOUPLED `Full_40L` PHASE-TRANSITION SWEEP + `< 2.90B` INTRINSIC ERROR-ALLOCATED CORE!
    # =========================================================================
    print("\n=== [PART 2: UNCOUPLED `Full_40L` CUR PHASE-TRANSITION SWEEP (`0` Dreams, `0` Reg, `L25–39 = 0.000B`)] ===", flush=True)
    zero_15 = [_make_zero_op(D, dev) for _ in range(15)]

    # Build `C4_ErrAlloc_PureGeom_2p90B` strictly from intrinsic `S9` operator residual error (`0` probe peeking!):
    # Total mid budget for `L06–24` (`19` layers) = `228` basis-expert-equivalents (`19 * 12 = 228` -> `2.88B < 2.94B`!)
    # Allocate `K_L ∈ [4, 24]` proportional to `s9_err_k16[L]` (with `IndSiLU` on layers where `S9` preferred `IndSiLU`!):
    tot_w = sum(s9_err_k16[L] for L in range(6, 25))
    K_alloc: Dict[int, int] = {}
    for L in range(6, 25):
        K_alloc[L] = max(4, min(24, int(round(228.0 * s9_err_k16[L] / tot_w))))
    # Adjust cleanly to hit exact sum `<= 228` (`< 2.90B`!):
    while sum(K_alloc.values()) > 228:
        hi = max(K_alloc, key=lambda l: K_alloc[l])
        K_alloc[hi] -= 1
    while sum(K_alloc.values()) < 228:
        lo = max((l for l in K_alloc if K_alloc[l] < 24), key=lambda l: s9_err_k16[l] / (K_alloc[l] + 1))
        K_alloc[lo] += 1
    print(f"  [Intrinsic S9 Error Allocation] sum_K={sum(K_alloc.values())} (2.88B!): {K_alloc}", flush=True)

    ops_alloc_25: List[Dict[str, Any]] = list(ops_ind_25[:6])
    for L in range(6, 25):
        Tv, mc, sc = T_list[L], mc_list[L], sc_list[L]
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        if s9_prefer_ind[L]:
            op_a = build_cur_sub_layer_op(chunks_L, m_s9[L], dec_s9, rw_f, Tv, mc, sc, K_exp=0, M_ind_silu=K_alloc[L] * 512)
        else:
            op_a = build_cur_sub_layer_op(chunks_L, m_s9[L], dec_s9, rw_f, Tv, mc, sc, K_exp=K_alloc[L], C_sub=512)
        ops_alloc_25.append(_to_cpu(op_a))
        del op_a, chunks_L

    eval_specs = [
        ("C0_IndSiLU_UnCpl_2p88B", ops_ind_25),
        ("C1_CUR_K16_UnCpl_Diag", ops_k16_25),
        ("C2_CUR_K24_UnCpl_Diag", ops_k24_25),
        ("C3_CUR_K32_UnCpl_Diag", ops_k32_25),
        ("C4_ErrAlloc_PureGeom_2p88B", ops_alloc_25),
    ]

    core_res: Dict[str, Any] = {}
    best_score = (-1.0, -99.0)
    best_name = ""
    best_ops_cpu: Optional[List[Dict[str, Any]]] = None

    for cname, ops_cpu_25 in eval_specs:
        ops_gpu_40 = [_to_gpu(op) for op in ops_cpu_25] + zero_15
        est_B = _est_params_B_50c(ops_gpu_40, D=D, base_B=1.690)
        ev_c = eval_40L_50c(engine, ops_gpu_40, T_list, probes, ids_p, am_p, lp_list, h_ref_40=h_oracle_40, run_socratic=True, max_new_tokens=80)
        ov = ev_c["probes"]["overall_reasoning"]
        tr = ev_c["probes"]["trivia_trap"]
        core_res[cname] = {"est_B": est_B, "Full_40L": ev_c}
        print(
            f"\n  [{cname}] ({est_B:.3f}B) | "
            f"ch={100*ov['choice_acc']:.1f}% t1={100*ov['top1_acc']:.1f}% p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} | "
            f"TRIV={100*tr['top1_acc']:.1f}% (p={tr['mean_prob']:.3f}) | traj={ev_c['traj']}",
            flush=True,
        )
        for s_k, s_v in ev_c["socratic"].items():
            snip = s_v["text"].replace("\n", " / ")[:120]
            print(f"    [{s_k}] rep4={s_v['rep4']:.3f}: {snip}", flush=True)
        sc_key = (ov["top1_acc"], ov["mean_margin"])
        if sc_key > best_score:
            best_score = sc_key
            best_name = cname
            best_ops_cpu = ops_cpu_25
        del ops_gpu_40

    if best_ops_cpu is not None:
        torch.save({"name": best_name, "T_list": T_list, "ops_25": best_ops_cpu}, str(OPS_51A_CACHE))

    out = {
        "phase": "zt_iter51a_25layer_xray_and_cur_threshold_map",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "K_alloc": {str(k): v for k, v in K_alloc.items()},
        "layer_table": layer_table,
        "core_res": core_res,
    }
    _atomic_json_save(out, out_dir / "zt_iter51a_25layer_xray_and_cur_threshold_map.json")
    print(f"\n[DONE] ZT-Iter 51A complete in {(time.time() - t0)/60.0:.2f} min! Best={best_name}", flush=True)


if __name__ == "__main__":
    main()
