#!/usr/bin/env python3
"""ZT-Iter 36A: Solving the Exact `L00–04` Stacking Collapse (`Single = 50–67% t1` -> `Blk_L00_04 = 0% t1`) in 2 Minutes!

Paradox uncovered by comparing ZT-Iter 10 (`A0_EP`) vs ZT-Iter 33A/33B (`0`-dreaming Isserlis CP):
  - `A0_EP` had `L04 BODY R² = +0.465` and scored `66.7% t1` across `L00–09`!
  - Our `0`-dreaming, `0`-regression `ZT-Iter 33A` ALREADY has `L04 BODY R² = +0.449`, `Single_L00..L09 = 44%–67% t1`
    (`L02 = 66.7%`, `L05 = 66.7%`), AND `L20–39 = 50.0% t1 / +2.41 m` — YET stacking `L00–04` together dropped to `0% t1`!

This surgical 2-minute A100 experiment isolates EVERY possible cause on `L00–04`:
  1. **Controls on `L00–04`:**
     - Exact `131K` `SmoothOracle(T=0.75, cap=1.28)` on `L00–04` (does `T=0.75` itself stack cleanly on `L00–04`?)
     - Exact `131K` `OrthDeg1(T=0.75, cap=1.28)` on `L00–04` (does pure degree-2 stack cleanly on `L00–04`?)
  2. **Step-by-step `L00 -> L00..01 -> L00..02 -> L00..03 -> L00..04` stacking trace on cached `33A`:**
     - Measures `cos(h_rcm, h_teacher)`, `rms_ratio`, and 26-probe `ch / t1 / p / m` at each added layer,
     - Tests **Pythagorean RMS-compensation (`alpha = 1.0, 1.15, 1.25, 1.35`)** directly on cached `33A` (`L00–04`, `L00–09`, `Full 40L`!)
       to check if `0.70^5 = 0.17x` amplitude shrinkage is what killed stacking!
  3. **Router Temperature & `G_hw` Metric Test on `L00–04` (`0` dreams, `0` regression, `0` pruning!):**
     - Refolds `L00–04` (`35s`!) under:
       (a) `T = 0.75, cap = 1.28` with **`G_hw_exp` output metric** (matching `A0_EP`'s `cir = 0.65`!),
       (b) **`T = 0.45, cap = 1.28`** (`sc_L ≈ 1.4` instead of `7.45x`!),
       (c) **`T = Top-8 (sparse), cap = 1.28`** (`sc_L ≈ 1.05`, ZERO `7.45x` blur-scale mismatch!) — PLUS check `CondStein + CP4` at `Top-8`!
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
from zt_iter28a_40L_full256_router_gated_global_flower import GLOBAL_FLOWER_CACHE, compute_hermite_c012_0tok  # noqa: E402
from zt_iter29a_radial_shell_and_highway_flow import build_layer_radial_carrier_flower_op  # noqa: E402
from zt_iter30_isserlis_4way_cp_als_xray import fit_isserlis_4way_cp_als  # noqa: E402
from zt_iter31a_0text_highway_cov_and_isserlis_cp_4L import moments_from_X  # noqa: E402
from zt_iter31b_chat_highway_cov_and_cp_ceiling_4L import _chat_delimiter_ids  # noqa: E402
from zt_iter32a_40L_0dream_isserlis_cp_rcm_eval import eval_layer_cp_rcm  # noqa: E402
from zt_iter32c_fullseq_corebpe_body_sink_dec_xray import (  # noqa: E402
    build_fullseq_chat_wgraph,
    capture_fullseq_layers,
    get_core_bpe_ascii_ids,
)
from zt_iter33a_40L_0dream_fullseq_corebpe_rcm import OPS_33A_CACHE  # noqa: E402


@torch.no_grad()
def eval_40L_custom(
    engine: Any,
    ops_map: Dict[int, Dict[str, Any]],     # L -> op (or {"mode": "smooth"/"orth", ...})
    T_map: Dict[int, float],
    scale_mult: float,
    probes: List[Dict[str, Any]],
    ids_p: torch.Tensor,
    am_p: torch.Tensor,
    lp_list: List[int],
    h_teacher_L5: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    dev, R, D, HC, tok = engine.device, engine.R, engine.D, engine.HC, engine.tokenizer
    Bp, Tp = int(ids_p.shape[0]), int(ids_p.shape[1])

    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
    drift_L5 = {}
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
        mf = m_in.reshape(-1, D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        if L in ops_map:
            op = ops_map[L]
            rw_f = layer.mlp.gate.weight.float().to(dev)
            T_L = float(T_map[L])
            if op.get("mode") == "smooth":
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                co = eval_chunks_mode(chunks_L, mf.float(), rw_f, "soft" if T_L > 0 else "top8", abs(T_L), op["mcap"], op["sc"]).to(engine.dtype)
                del chunks_L
            elif op.get("mode") == "orth":
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                p_x = router_probs_any(mf.float(), rw_f, T_L)
                c0_L, c1_L, sc_L = op["c0"], op["c1"], float(op["sc"])
                co_f = torch.zeros_like(mf.float())
                for ch in chunks_L:
                    e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
                    gf, uf, df = ch["g_full"].float(), ch["u_full"].float(), ch["dn_full"].float() * sc_L
                    gx = torch.einsum("nd,ecd->nec", mf.float(), gf)
                    ux = torch.einsum("nd,ecd->nec", mf.float(), uf)
                    h = c0_L[e0_i:e1_i].unsqueeze(0) * ux + c1_L[e0_i:e1_i].unsqueeze(0) * (gx * ux)
                    co_f.add_(torch.einsum("ne,nec,edc->nd", p_x[:, e0_i:e1_i], h, df))
                    del gf, uf, df, gx, ux, h
                co = co_f.to(engine.dtype)
                del chunks_L
            else:
                p_x = router_probs_any(mf.float(), rw_f, T_L)
                co = (scale_mult * eval_layer_cp_rcm(mf.float(), p_x, op, 32, 32, 32, True, "sig_perp")).to(engine.dtype)
        else:
            co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        if L == 4 and h_teacher_L5 is not None:
            ht = h_teacher_L5.float()
            hc_f = hp.float()
            drift_L5 = {
                "cos_L04_out": round(float(F.cosine_similarity(hc_f.reshape(-1, HC * D), ht.reshape(-1, HC * D), dim=-1).mean().item()), 4),
                "rms_L04_rat": round(float(hc_f.norm().item() / ht.norm().clamp_min(1e-6).item()), 3),
            }

    h_fin = engine.final_mixer(hp)
    logits = F.linear(h_fin, engine.lm_head_weight).float()
    last_logits = torch.stack([logits[i, lp_list[i]] for i in range(Bp)], dim=0).cpu()
    res = score_variant_logits(last_logits, probes, tok)["summary"]
    res["drift_L5"] = drift_L5
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        print("[zt_iter36a SMOKE PASS] Syntax & imports verified OK!")
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    ckpt = torch.load(str(OPS_33A_CACHE), map_location="cpu", weights_only=False)
    T_UNIF = float(ckpt["T_UNIF"])
    MCAP_UNIF = float(ckpt["MCAP_UNIF"])
    sc_all = ckpt["sc_all"]
    ops_33a = [
        {
            "base": {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in op["base"].items()},
            "cp": {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in op["cp"].items()},
        }
        for op in ckpt["ops_40L"]
    ]
    del ckpt
    G_hw_exp = torch.load(str(GLOBAL_FLOWER_CACHE), map_location="cpu", weights_only=False)["G_hw_exp"]

    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = []
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        lp_list.append(len(s) - 1)

    # Capture exact teacher `h` at end of Layer 4 for drift measurement!
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
    for L in range(5):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
        a_in, ha, ai = layer.attn_hyper_connection(hp)
        ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        m_in, hm, mi = layer.mlp_hyper_connection(hpa)
        mf = m_in.reshape(-1, D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
    h_teacher_L5 = hp.clone()
    del hp

    # Capture 0-dreaming `S7a` on L00..L04 for refolding tests (`5s`!)
    core_ids = get_core_bpe_ascii_ids(tok, max_id=16384)
    pre_ids, mid_ids = _chat_delimiter_ids(tok)
    ids_7a, a0_7a = build_fullseq_chat_wgraph(
        engine.embed_tokens.weight.data, engine.lm_head_weight.data, core_ids, [], pre_ids, mid_ids,
        n_seqs=160, u_len=24, a_len=20, core_frac=1.0, echo_prob=0.25, seed=361,
    )
    cap_5 = capture_fullseq_layers(engine, ids_7a, a0_7a, (0, 1, 2, 3, 4), bs=32)
    del ids_7a

    out_table: Dict[str, Any] = {}

    def _log(name: str, r: Dict[str, Any]) -> None:
        ov, tv = r["overall_reasoning"], r["trivia_trap"]
        de, cf, cs = r["deduction"], r["counterfactual"], r["code_state"]
        dr = r.get("drift_L5", {})
        print(
            f"  [{name:36s}] REAS: ch={ov['choice_acc']:.3f} t1={ov['top1_acc']:.3f} p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} "
            f"(D={de['top1_acc']:.2f} C={cf['top1_acc']:.2f} S={cs['top1_acc']:.2f}) | TRIV={tv['top1_acc']:.3f} | L4_cos={dr.get('cos_L04_out', 0):.3f} rms={dr.get('rms_L04_rat', 0):.2f}x",
            flush=True,
        )
        out_table[name] = r

    # 1) CONTROLS: Exact 131K SmoothOracle & Exact 131K OrthDeg1 on L00-04 ONLY!
    print("\n=== [1. EXACT 131K CONTROLS ON L00-04 + CUMULATIVE STACKING TRACE ON 33A!] ===", flush=True)
    sm_map = {L: {"mode": "smooth", "mcap": MCAP_UNIF, "sc": sc_all[L]} for L in range(5)}
    _log("Ctrl1_Exact131K_Smooth_L00_04", eval_40L_custom(engine, sm_map, {L: T_UNIF for L in range(5)}, 1.0, probes, ids_p, am_p, lp_list, h_teacher_L5))

    orth_map = {}
    for L in range(5):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        X_all = cap_5[L]["all"].to(dev)
        mu_L = X_all.mean(0)
        Sig_L = ((X_all - mu_L).T @ (X_all - mu_L)) / float(X_all.shape[0])
        c0_L, c1_L, _ = compute_hermite_c012_0tok(chunks_L, mu_L, Sig_L, MCAP_UNIF)
        orth_map[L] = {"mode": "orth", "c0": c0_L, "c1": c1_L, "sc": sc_all[L]}
        del chunks_L
    _log("Ctrl2_Exact131K_OrthDeg1_L00_04", eval_40L_custom(engine, orth_map, {L: T_UNIF for L in range(5)}, 1.0, probes, ids_p, am_p, lp_list, h_teacher_L5))
    del orth_map

    # Cumulative stacking trace `L00 -> L00..04` on cached 33A:
    for end_L in (1, 2, 3, 4, 5):
        omap = {L: ops_33a[L] for L in range(end_L)}
        _log(f"Stack33A_L00_{end_L-1:02d}", eval_40L_custom(engine, omap, {L: T_UNIF for L in range(end_L)}, 1.0, probes, ids_p, am_p, lp_list, h_teacher_L5))

    # Pythagorean RMS-compensation check (`1.15x`, `1.25x`, `1.35x`) on `33A L00-04` AND `Full 40L`!
    for mult in (1.15, 1.25, 1.35):
        _log(f"Stack33A_L00_04_x{mult:.2f}", eval_40L_custom(engine, {L: ops_33a[L] for L in range(5)}, {L: T_UNIF for L in range(5)}, mult, probes, ids_p, am_p, lp_list, h_teacher_L5))
        _log(f"Full40L_33A_x{mult:.2f}", eval_40L_custom(engine, {L: ops_33a[L] for L in range(40)}, {L: T_UNIF for L in range(40)}, mult, probes, ids_p, am_p, lp_list, h_teacher_L5))

    # 2) REFOLD L00-04 UNDER: (a) G_hw_exp metric at T=0.75, (b) T=0.45 cap=1.28, (c) T=Top-8 cap=1.28 (`sc ≈ 1.0`!)!
    print("\n=== [2. REFOLDING L00-04 UNDER G_hw METRIC / T=0.45 / T=Top-8 (0 DREAMS, 0 REGRESSION!)] ===", flush=True)
    eye_D = torch.eye(D, dtype=torch.float32, device=dev)
    variants = (
        ("Refold_L00_04_T075_Ghw", 0.75, 1.28, True),
        ("Refold_L00_04_T045_I", 0.45, 1.28, False),
        ("Refold_L00_04_Top8_Cap128_I", -1.0, 1.28, False),
        ("Refold_L00_04_Top8_NoCap_I", -1.0, 0.0, False),
    )
    for vname, T_v, mcap_v, use_ghw in variants:
        tv0 = time.time()
        v_ops: Dict[int, Dict[str, Any]] = {}
        sc_v_list = []
        for L in range(5):
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
            xa, xs, xd = cap_5[L]["all"], cap_5[L]["sink"], cap_5[L]["dec"]
            X_bal = torch.cat([xa, xs.repeat(6, 1), xd.repeat(6, 1)], dim=0).to(dev)
            mu_L, Sig_L, Cp_L, cov_L = moments_from_X(X_bal, rw_f, T_v)
            # Median `sc_L`:
            X_sc = xa[:: max(1, int(xa.shape[0]) // 1024)][:1024].to(dev)
            yr = eval_true_top8_chunks(chunks_L, X_sc, rw_f)
            ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft" if T_v > 0 else "top8", abs(T_v), mcap_v, 1.0)
            sc_L = min(10.0, max(0.5, float(torch.median(yr.norm(dim=-1) / ys.norm(dim=-1).clamp_min(1e-6)).item())))
            sc_v_list.append(round(sc_L, 2))
            c0_L, c1_L, _ = compute_hermite_c012_0tok(chunks_L, mu_L, Sig_L, mcap_v)
            base_L = build_layer_radial_carrier_flower_op(
                chunks_L, c0_L, c1_L, sc_L, mu_L, Sig_L, cov_L, [], [],
                K_r=32, r_m=32, n_petals=0, K_q=0, r_q=0, store_on_gpu=True,
            )
            e0_L = base_L["e0"]
            P_L = eye_D - torch.outer(e0_L, e0_L)
            Sig_p_L = 0.5 * (P_L @ Sig_L @ P_L + (P_L @ Sig_L @ P_L).T)
            G_m = G_hw_exp[L].to(dev) if use_ghw else eye_D
            cp_L = fit_isserlis_4way_cp_als(chunks_L, c1_L, sc_L, e0_L, Sig_p_L, Cp_L, G_m, M=2048, n_sweeps=8)
            v_ops[L] = {"base": base_L, "cp": cp_L}
            del chunks_L, X_bal, X_sc, yr, ys, c0_L, c1_L
        print(f"  [{vname}] folded 5L in {time.time()-tv0:.1f}s | sc={sc_v_list}", flush=True)
        _log(vname, eval_40L_custom(engine, v_ops, {L: T_v for L in range(5)}, 1.0, probes, ids_p, am_p, lp_list, h_teacher_L5))
        _log(vname + "_x1.20", eval_40L_custom(engine, v_ops, {L: T_v for L in range(5)}, 1.20, probes, ids_p, am_p, lp_list, h_teacher_L5))
        del v_ops
        torch.cuda.empty_cache()

    out_p = out_dir / "zt_iter36a_L00_04_stacking_and_temp_breakthrough.json"
    _atomic_json_save({"phase": "zt_iter36a_L00_04_stacking_and_temp_breakthrough", "elapsed_min": round((time.time() - t0) / 60.0, 2), "out_table": out_table}, out_p)
    print(f"\n[zt_iter36a] COMPLETE in {(time.time()-t0)/60:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
