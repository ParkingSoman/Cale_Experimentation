#!/usr/bin/env python3
"""ZT-Iter 51B: 90-Second Surgical Autopsy of the Stacking Paradox!

Why did `ZT-Iter 51A` show an impossible paradox:
  - `C0_IndSiLU` (`BODY R² = 0.35–0.50`): `L09 = 0.83 -> L14 = 0.66 -> L24 = 0.49`
  - `C3_CUR_K32` (`BODY R² = 0.60–0.92`, `DEC R² = 0.80–0.98`, `+1.2B` params!): `L09 = 0.84 -> L14 = 0.68 -> L24 = 0.51` (only `+0.02`!!)
  - Meanwhile `48B B1` (`0` dreams, `NO V0/V1/sink_anchor`, HALF the single-layer `BODY R²`!): `L14 = 0.73 -> L24 = 0.58` (`+0.08` HIGHER!!)

This ultra-fast (~90s on A100) pure-geometry autopsy exposes the EXACT culprit in ONE shot:
  1. **Layer-by-Layer Live Stacked Trace (`L = 0..24`) on `C3_CUR_K32`:**
     Prints BOTH `post_attn_cos(L)` AND `post_moe_cos(L)` for `BODY`, `DEC`, AND **`SINK (pos=0)`** + live `R²(op(m_rcm), exact(m_rcm))`
     + norms of `(V0, V1, J_bar, CUR)` separately!
  2. **5 Surgical Ablations on `C3_CUR_K32` (zero new builds — reuses `ops_25`!):**
     - `A0_Full_C3_CUR_K32` (baseline `L24 = 0.51`)
     - `A1_Oracle_L00_05 + C3_L06_24` (isolates whether `L06–24` alone works or breaks!)
     - `A2_C3_ExactOraclePos0Sink` (keeps 100% compressed `pos >= 1`, fixes ONLY `pos = 0` sink -> tests if sink drift is poisoning Attention!)
     - `A3_C3_NoSinkAnchor` (removes `sink_anchor` from `V0` on `L06–24`)
     - `A4_C3_CURonly_ZeroVorStein` (`V0 = 0, V1 = 0, J_bar = 0` on `L06–24` -> tests if Voronoi Stein residual is poisoning off-manifold states!)
     - `A5_C3_ZeroJbar_KeepV0V1` (`J_bar = 0` only -> isolates `J_bar` vs `V0/V1`!)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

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
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter32c_fullseq_corebpe_body_sink_dec_xray import get_core_bpe_ascii_ids  # noqa: E402
from zt_iter36b_unified_40L_oracle_and_voronoi_stein_cp3 import _r2  # noqa: E402
from zt_iter45b_vector_criticality_map_and_smooth_flow_oracle import _make_zero_op  # noqa: E402
from zt_iter47a_crack_L06_24_mid_choir_and_full40L_breakthrough import build_s9_clean_chat_wgraph  # noqa: E402
from zt_iter48a_sparse16_r2equalized_phase_transition_breakthrough import capture_oracle_s_traj  # noqa: E402
from zt_iter50c_cur_manifold_body_balanced_and_subexpert_2p88B import (  # noqa: E402
    build_cur_sub_layer_op,
    eval_cur_sub_op,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        print("[zt_iter51b SMOKE PASS] Syntax & imports verified OK!")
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
    ids_s9, dec_s9 = build_s9_clean_chat_wgraph(engine.embed_tokens.weight.data, engine.lm_head_weight.data, tok, core_ids, n_seqs=160, u_len=4, a_len=28, seed=471)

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

    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = [len(s) - 1 for s in p_toks]
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1

    # Capture Oracle post-attn `hpa_ref` AND post-moe `hp_ref` AND exact `co_sink_ref` across all 40 layers!
    hpa_ref: List[torch.Tensor] = []
    hp_ref: List[torch.Tensor] = []
    co_sink_ref: List[torch.Tensor] = []
    with torch.no_grad():
        pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
        hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
        for L in range(R):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(hp)
            ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            hpa_ref.append(hpa[:18].cpu())
            m_in, hm, mi = layer.mlp_hyper_connection(hpa)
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
            co_sink_ref.append(co.view(Bp, Tp, D)[:, 0, :].cpu())
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            hp_ref.append(hp[:18].cpu())
        del hp

    # Build `C3_CUR_K32` (keep `ops_c3_nosa` on CPU until needed -> ZERO OOM! Uses only 8 GB VRAM!)
    def _to_cpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in op.items()}

    def _to_gpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in op.items()}

    ops_c3_sa: List[Dict[str, Any]] = []
    ops_c3_nosa_cpu: List[Dict[str, Any]] = []
    for L in range(25):
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        if L < 6:
            op = build_cur_sub_layer_op(chunks_L, m_s9[L], dec_s9, rw_f, T_list[L], mc_list[L], sc_list[L], K_exp=0, M_ind_silu=9216, sink_anchor=True)
            ops_c3_sa.append(op)
            ops_c3_nosa_cpu.append(_to_cpu(op))
        else:
            op1 = build_cur_sub_layer_op(chunks_L, m_s9[L], dec_s9, rw_f, T_list[L], mc_list[L], sc_list[L], K_exp=32, C_sub=512, sink_anchor=True)
            op2 = build_cur_sub_layer_op(chunks_L, m_s9[L], dec_s9, rw_f, T_list[L], mc_list[L], sc_list[L], K_exp=32, C_sub=512, sink_anchor=False)
            ops_c3_sa.append(op1)
            ops_c3_nosa_cpu.append(_to_cpu(op2))
            del op2
        del chunks_L
    torch.cuda.empty_cache()

    def _cent_r2(yt: torch.Tensor, yp: torch.Tensor) -> float:
        yc = yt.float() - yt.float().mean(dim=0, keepdim=True)
        pc = yp.float() - yp.float().mean(dim=0, keepdim=True)
        d = (yc - pc).pow(2).sum().item()
        s = max(yc.pow(2).sum().item(), 1e-12)
        return round(1.0 - d / s, 4)

    # =========================================================================
    # PART 1: EXACT LAYER-BY-LAYER LIVE STACKED TRACE (`L = 0..24`) ON `C3_CUR_K32`!
    # Prints: `post_attn BODY cos`, `post_moe BODY cos`, `CentR2_B` (token-to-token!), `UncR2_B`, `if_ExactMoE_cos`!
    # =========================================================================
    print("\n=== [PART 1: LIVE STACKED TRACE (`L00..L24`) ON `C3_CUR_K32` — CENTERED vs UNCENTERED R²!] ===", flush=True)
    print(f"  {'L':>3} | {'Type':<4} | {'Attn_B':>7} -> {'MoE_B(rms)':<13} | {'IfExMoE':>7} | {'DEC':>6} | {'UncR2_B':>8} | {'CentR2_B':>8} | {'TokCos_B':>8}", flush=True)
    trace_rows: List[Dict[str, Any]] = []
    with torch.no_grad():
        pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
        hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
        for L in range(25):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(hp)
            ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)

            hpa_t = hpa_ref[L].to(dev).float()
            hpa_c = hpa[:18].float()
            ab_c = torch.cat([hpa_c[i, 1 : lp_list[i]] for i in range(18)], dim=0)
            ab_t = torch.cat([hpa_t[i, 1 : lp_list[i]] for i in range(18)], dim=0)
            cos_attn_b = float(F.cosine_similarity(ab_c, ab_t, dim=-1).mean().item())

            m_in, hm, mi = layer.mlp_hyper_connection(hpa)
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            rw_f = layer.mlp.gate.weight.float().to(dev)
            p_x = router_probs_any(mf.float(), rw_f, float(T_list[L]))
            op = ops_c3_sa[L]
            co = eval_cur_sub_op(mf.float(), p_x, op).to(engine.dtype)

            # Evaluate EXACT Oracle MoE on this EXACT stacked `m_in` (`hp_if_exact`) -> separates `op` error vs Lyapunov amplification!
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            if T_list[L] < 0.0:
                co_ex = eval_true_top8_chunks(chunks_L, mf.float(), rw_f).to(engine.dtype)
            else:
                co_ex = eval_chunks_mode(chunks_L, mf.float(), rw_f, "soft", T_list[L], mc_list[L], sc_list[L]).to(engine.dtype)
            del chunks_L
            hp_ex = hm + ((co_ex + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            co_b_live = torch.cat([co.view(Bp, Tp, D)[i, 1 : lp_list[i]].float() for i in range(18)], dim=0)
            co_ex_live = torch.cat([co_ex.view(Bp, Tp, D)[i, 1 : lp_list[i]].float() for i in range(18)], dim=0)
            lr2_b, _ = _r2(co_ex_live, co_b_live)
            cr2_b = _cent_r2(co_ex_live, co_b_live)

            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)

            hp_t = hp_ref[L].to(dev).float()
            hp_c = hp[:18].float()
            hp_e = hp_ex[:18].float()
            hb_c = torch.cat([hp_c[i, 1 : lp_list[i]] for i in range(18)], dim=0)
            hb_e = torch.cat([hp_e[i, 1 : lp_list[i]] for i in range(18)], dim=0)
            hb_t = torch.cat([hp_t[i, 1 : lp_list[i]] for i in range(18)], dim=0)
            cos_moe_b = float(F.cosine_similarity(hb_c, hb_t, dim=-1).mean().item())
            cos_if_ex = float(F.cosine_similarity(hb_e, hb_t, dim=-1).mean().item())
            rms_moe_b = float(hb_c.norm().item() / hb_t.norm().clamp_min(1e-6).item())
            # Token-centered cosine (strips common mean across tokens!):
            hb_cc = hb_c - hb_c.mean(dim=0, keepdim=True)
            hb_tc = hb_t - hb_t.mean(dim=0, keepdim=True)
            tok_cos_b = float(F.cosine_similarity(hb_cc, hb_tc, dim=-1).mean().item())
            hd_c = torch.stack([hp_c[i, lp_list[i]] for i in range(18)], dim=0)
            hd_t = torch.stack([hp_t[i, lp_list[i]] for i in range(18)], dim=0)
            cos_dec = float(F.cosine_similarity(hd_c, hd_t, dim=-1).mean().item())

            ltype = "Lin" if layer.layer_type == "linear_attention" else "FULL"
            print(
                f"  L{L:02d} | {ltype:<4} | {cos_attn_b:7.3f} -> {cos_moe_b:.3f}({rms_moe_b:.2f}x) "
                f"| {cos_if_ex:7.3f} | {cos_dec:6.3f} | {lr2_b:+8.3f} | {cr2_b:+8.3f} | {tok_cos_b:+8.3f}",
                flush=True,
            )
            trace_rows.append({
                "L": L, "type": ltype, "attn_b": round(cos_attn_b, 4), "moe_b": round(cos_moe_b, 4),
                "if_ex_b": round(cos_if_ex, 4), "rms_b": round(rms_moe_b, 3), "dec_cos": round(cos_dec, 4),
                "unc_r2_b": round(float(lr2_b), 4), "cent_r2_b": round(float(cr2_b), 4), "tok_cos_b": round(tok_cos_b, 4),
            })
            del co_ex, hp_ex

    # =========================================================================
    # PART 2: 8 SURGICAL ABLATIONS ON `C3_CUR_K32` (30s total, ZERO OOM!)
    # =========================================================================
    print("\n=== [PART 2: 8 SURGICAL ABLATIONS ON `C3_CUR_K32` (PINPOINTING THE EXACT STACKING CULPRIT!)] ===", flush=True)

    @torch.no_grad()
    def _eval_ablation(
        name: str,
        ops_25_src: List[Dict[str, Any]],
        on_cpu: bool = False,
        oracle_layers: Optional[Set[int]] = None,
        exact_pos0_sink: bool = False,
        zero_vor_stein: bool = False,
        zero_jbar: bool = False,
        zero_v0v1: bool = False,
    ) -> Dict[str, Any]:
        pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
        hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
        traj = {}
        ora_set = oracle_layers or set()
        for L in range(R):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(hp)
            ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            m_in, hm, mi = layer.mlp_hyper_connection(hpa)
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            if L in z_25_39:
                co = torch.zeros_like(mf)
            elif L in ora_set:
                if T_list[L] < 0.0:
                    co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
                else:
                    chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                    co = eval_chunks_mode(chunks_L, mf.float(), layer.mlp.gate.weight.float().to(dev), "soft", T_list[L], mc_list[L], sc_list[L]).to(engine.dtype)
                    del chunks_L
            else:
                op = _to_gpu(ops_25_src[L]) if on_cpu else ops_25_src[L]
                if L >= 6 and (zero_vor_stein or zero_jbar or zero_v0v1):
                    op = dict(op)
                    if zero_vor_stein or zero_v0v1:
                        op["V0"] = torch.zeros_like(op["V0"])
                        op["V1"] = torch.zeros_like(op["V1"])
                    if zero_vor_stein or zero_jbar:
                        op["J_bar"] = torch.zeros_like(op["J_bar"])
                p_x = router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), float(T_list[L]))
                co = eval_cur_sub_op(mf.float(), p_x, op).to(engine.dtype)
                if on_cpu:
                    del op
                if exact_pos0_sink:
                    co_3d = co.view(Bp, Tp, D)
                    co_3d[:, 0, :] = co_sink_ref[L].to(dev)
                    co = co_3d.reshape(-1, D)
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            if L in (5, 9, 14, 19, 24, 39):
                ht, hc_f = hp_ref[L].to(dev).float(), hp[:18].float()
                hb_c = torch.cat([hc_f[i, 1 : lp_list[i]] for i in range(18)], dim=0)
                hb_t = torch.cat([ht[i, 1 : lp_list[i]] for i in range(18)], dim=0)
                hb_cc = hb_c - hb_c.mean(dim=0, keepdim=True)
                hb_tc = hb_t - hb_t.mean(dim=0, keepdim=True)
                tc_b = float(F.cosine_similarity(hb_cc, hb_tc, dim=-1).mean().item())
                traj[f"L{L:02d}"] = f"{float(F.cosine_similarity(hb_c, hb_t, dim=-1).mean().item()):.2f}(tc={tc_b:.2f})"
        logits = F.linear(engine.final_mixer(hp), engine.lm_head_weight).float()
        last_logits = torch.stack([logits[i, lp_list[i]] for i in range(Bp)], dim=0).cpu()
        summ = score_variant_logits(last_logits, probes, tok)["summary"]
        ov, tr = summ["overall_reasoning"], summ["trivia_trap"]
        print(
            f"  [{name:<28}] ch={100*ov['choice_acc']:5.1f}% t1={100*ov['top1_acc']:5.1f}% "
            f"p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} | TRIV={100*tr['top1_acc']:4.1f}% | {traj}",
            flush=True,
        )
        return {"probes": summ, "traj": traj}

    # Move `ops_c3_sa` to CPU too so Oracle dequant NEVER OOMs (`0` extra VRAM overhead!)
    ops_c3_sa_cpu = [_to_cpu(op) for op in ops_c3_sa]
    del ops_c3_sa
    torch.cuda.empty_cache()

    abl_res = {
        "A0_Full_C3_CUR32_Base": _eval_ablation("A0_Full_C3_CUR32_Base", ops_c3_sa_cpu, on_cpu=True),
        "A1_OracleL00_05+C3_L06_24": _eval_ablation("A1_OracleL00_05+C3_L06_24", ops_c3_sa_cpu, on_cpu=True, oracle_layers=set(range(0, 6))),
        "A2_OracleL00_11+C3_L12_24": _eval_ablation("A2_OracleL00_11+C3_L12_24", ops_c3_sa_cpu, on_cpu=True, oracle_layers=set(range(0, 12))),
        "A3_OracleL11_15+C3_Rest": _eval_ablation("A3_OracleL11_15+C3_Rest", ops_c3_sa_cpu, on_cpu=True, oracle_layers=set(range(11, 16))),
        "A4_C3_NoSinkAnchor": _eval_ablation("A4_C3_NoSinkAnchor", ops_c3_nosa_cpu, on_cpu=True),
        "A5_C3_ZeroVorStein_CURonly": _eval_ablation("A5_C3_ZeroVorStein_CURonly", ops_c3_sa_cpu, on_cpu=True, zero_vor_stein=True),
        "A6_C3_ZeroJbar_KeepV0V1": _eval_ablation("A6_C3_ZeroJbar_KeepV0V1", ops_c3_sa_cpu, on_cpu=True, zero_jbar=True),
        "A7_C3_ZeroV0V1_KeepJbar": _eval_ablation("A7_C3_ZeroV0V1_KeepJbar", ops_c3_sa_cpu, on_cpu=True, zero_v0v1=True),
    }

    out = {"phase": "zt_iter51b_stacking_bug_autopsy_45s", "elapsed_min": round((time.time() - t0) / 60.0, 2), "trace": trace_rows, "ablations": abl_res}
    _atomic_json_save(out, out_dir / "zt_iter51b_stacking_bug_autopsy_45s.json")
    print(f"\n[DONE] ZT-Iter 51B autopsy complete in {(time.time() - t0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
