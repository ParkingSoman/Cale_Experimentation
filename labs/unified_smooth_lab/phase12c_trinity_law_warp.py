#!/usr/bin/env python3
"""Phase 12c: The 0-Token Structural Trinity Law (`phase12c_trinity_law_warp.py`).

Built directly from Phase 12b's 58-second lightning MRI breakthrough:
  THREE strictly 0-token, 0-SGD, 0-layer-band, 0-head-list pure-weight invariants describe ONE unified
  physical distinction — **Cooperative Low-Rank Dynamical Operator (Core)** vs **Isolated Flat Hash-Table
  Lookup (Trivia)**:
    1. `P_Read_4L`: 4-lane whitened `DeltaNet vs FullAttn` output coupling (`ALL=0.621, DIG=0.611`).
    2. `Router_Simplex_Top8Cos`: Cammarata cooperative-manifold density vs isolated orthogonal island
       (`ALL=0.608, NOUN=0.602, depth=+0.09` — literally zero depth bias!).
    3. `-Erank_SwiGLU`: spectral effective rank compression of `(W_g, W_u, W_d)` — structured low-rank
       operator (+) vs flat high-rank 512-slot key-value hash table (-)
       (`ALL=0.602, NOUN=0.620, TRAP30=0.553, depth=-0.05` — rescues Core experts trapped in low-`P_Read`!).

  Parameter-free 1:1:1 Trinity Law:
    `Trinity(L, e) = z_L(P_Read_4L) + z_L(Router_Simplex_Top8Cos) - z_L(Erank_SwiGLU)`

  Fast ~5-6 min A100 run (Part A cached -> 0.1s load; Gate 0 exact `Raw` asserts; 10 surgical specs;
  Stage 2 `PAD_2200` + hardened `v12` `224`-tok Live Socratic + `REV` bidirectional kill-test + exact `B=1` verify!).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
for _p in (
    str(THIS_DIR),
    str(LAB_DIR / "vector_purify_lab"),
    str(LAB_DIR / "zero_text_stream"),
    str(LAB_DIR / "local_mac_lab"),
    str(LAB_DIR / "geometry_canvas"),
    str(LAB_DIR / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from honest_eval import set_exact_det  # noqa: E402
from phase6_kwhite_dissect_and_door_gate import format_neutral_user  # noqa: E402
from phase11_twoport_door_surgery_and_audit import (  # noqa: E402
    _norm_tr,
    _whitened_polarity_ops,
    audit_feature_exact,
    build_arith8_battery,
    encode_phase11_suite,
    spearman_rho_exact,
)
from phase12_bitexact_twoport_capren import (  # noqa: E402
    P12Spec,
    _rand_wl_mask,
    _wl_keep_mask,
    _wl_soft_weight,
    _wl_z2,
    build_phase12_suite,
    run_glk48_and_arith8,
    run_live_socratic_p12,
    score_pad2200_p12,
    score_short_suite_p12,
    verify_batched_exactness_or_die,
)
from phase12b_0tok_mri_lightning import _effective_rank_batch  # noqa: E402
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


def compute_trinity_0tok_scores(engine: Any) -> Dict[str, torch.Tensor]:
    """Computes ALL 3 Trinity components + parameter-free combos in ~20s (0 tokens, 0 SGD, 0 layer bands!)."""
    dev = engine.device
    R, D, E, J = int(engine.R), int(engine.D), int(engine.moe_nf4[0].num_experts), 512
    with torch.no_grad():
        sig_dn = torch.zeros((D, D), device=dev)
        sig_fa = torch.zeros((D, D), device=dev)
        for L in range(R):
            layer = engine.layers[L]
            if layer.layer_type == "linear_attention":
                wo = layer.linear_attn.out_proj.weight.float()
                sig_dn += wo @ wo.T
            else:
                wo = layer.self_attn.o_proj.weight.float()
                sig_fa += wo @ wo.T
        Om_df, Minv_df = _whitened_polarity_ops(_norm_tr(sig_dn), _norm_tr(sig_fa), eps=0.05)

        all_e = torch.arange(E, device=dev, dtype=torch.long)
        s_pread4 = torch.zeros((R, E))
        s_top8cos = torch.zeros((R, E))
        s_er_g = torch.zeros((R, E))
        s_er_u = torch.zeros((R, E))
        s_er_d = torch.zeros((R, E))
        s_dn_cv = torch.zeros((R, E))
        s_norm_wd = torch.zeros((R, E))

        for L in range(R):
            layer = engine.layers[L]
            moe = engine.moe_nf4[L]
            w_g = layer.mlp.gate.weight.float()
            w_t = w_g - w_g.mean(dim=0, keepdim=True)
            g4 = 1.0 + layer.mlp_hyper_connection.hc_norm.weight.float().view(4, D)
            g_rms = g4.pow(2).mean(dim=0).sqrt()
            wh = F.normalize(w_t * g_rms.unsqueeze(0), dim=-1)

            # 1. 4-lane whitened DeltaNet vs FullAttn read polarity
            l_acc = torch.zeros(E, device=dev)
            for li in range(4):
                wl = F.normalize(w_t * g4[li].unsqueeze(0), dim=-1)
                l_acc += ((wl @ Om_df) * wl).sum(-1) / ((wl @ Minv_df) * wl).sum(-1).clamp_min(1e-8)
            s_pread4[L] = (l_acc * 0.25).cpu()

            # 2. Cammarata within-simplex cooperative manifold density (`Top8Cos`)
            sim = wh @ wh.T
            sim.fill_diagonal_(-2.0)
            s_top8cos[L] = sim.topk(8, dim=-1).values.mean(dim=-1).cpu()

            # 3. Spectral Effective Rank of SwiGLU `(W_g, W_u, W_d)` + DoorNorm CV
            gu_all = moe._dequant_subset(moe.gu_packed, moe.gu_scales, all_e, torch.float32)
            dn_all = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.float32)
            Wg = gu_all[:, :J, :]
            Wu = gu_all[:, J:, :]
            Wd = dn_all.transpose(1, 2)
            s_er_g[L] = _effective_rank_batch(Wg).cpu()
            s_er_u[L] = _effective_rank_batch(Wu).cpu()
            s_er_d[L] = _effective_rank_batch(Wd).cpu()
            dn_norms = Wd.norm(dim=-1)
            s_dn_cv[L] = (dn_norms.std(dim=-1) / dn_norms.mean(dim=-1).clamp_min(1e-8)).cpu()
            s_norm_wd[L] = dn_all.norm(dim=(1, 2)).cpu()
            del gu_all, dn_all, Wg, Wu, Wd

        neg_erank_swiglu = -(_wl_z2(s_er_g) + _wl_z2(s_er_u) + _wl_z2(s_er_d)) / 3.0
        z_pr = _wl_z2(s_pread4)
        z_t8 = _wl_z2(s_top8cos)
        z_ne = _wl_z2(neg_erank_swiglu)
        z_cv = _wl_z2(s_dn_cv)

        trinity = z_pr + z_t8 + z_ne
        trinity_plus_cv = trinity + z_cv
        pr_plus_er = z_pr + z_ne
        pr_plus_t8 = z_pr + z_t8
        t8_plus_er = z_t8 + z_ne  # Pure weight-structure law (ZERO attention weights!)

        # Also test Trinity strictly orthogonalized against NormWd (proves zero norm confound!)
        trinity_orth_wd = torch.zeros((R, E))
        for L in range(R):
            a = trinity[L] - trinity[L].mean()
            b = s_norm_wd[L] - s_norm_wd[L].mean()
            trinity_orth_wd[L] = a - ((a * b).sum() / (b * b).sum().clamp_min(1e-12)) * b

    return {
        "P_Read_4L": s_pread4,
        "Top8Cos": s_top8cos,
        "NegErank_SwiGLU": neg_erank_swiglu,
        "DoorNorm_CV": s_dn_cv,
        "PRead_Plus_NegErank": pr_plus_er,
        "PRead_Plus_Top8Cos": pr_plus_t8,
        "Top8Cos_Plus_NegErank": t8_plus_er,
        "Trinity_Law": trinity,
        "Trinity_Plus_CV": trinity_plus_cv,
        "Trinity_OrthWd": trinity_orth_wd,
        "NormWd": s_norm_wd,
    }


def _run_smoke() -> None:
    set_exact_det()
    a, b, c = torch.randn(40, 256), torch.randn(40, 256), torch.randn(40, 256)
    tr = _wl_z2(a) + _wl_z2(b) + _wl_z2(c)
    m = _wl_keep_mask(tr, 0.80, drop_lowest=True)
    assert (m.sum(dim=1) == 205).all()
    print("[phase12c_trinity_law_warp SMOKE PASS] Trinity Law helpers verified!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()

    if args.smoke:
        _run_smoke()
        return

    set_exact_det()
    _run_smoke()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pa = torch.load(out_dir / "p12_part_a_exp_cache.pt", map_location="cpu", weights_only=True)

    from zt_engine_utils import load_engine_adaptive  # noqa: E402

    engine = load_engine_adaptive(Path(args.cache_dir))
    tok = engine.tokenizer
    eos_ids = {int(engine.text_cfg.eos_token_id)}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)
        eos_id = im_end
    else:
        eos_id = int(engine.text_cfg.eos_token_id)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)

    R, E = int(engine.R), int(engine.moe_nf4[0].num_experts)
    raw_suite = build_phase12_suite()
    enc_suite = encode_phase11_suite(engine, eos_id)
    fixed_kw_map = {x["id"]: x.get("leak_kws", []) for x in raw_suite}
    for it in enc_suite:
        it["leak_kws"] = fixed_kw_map[it["id"]]
    short_suite = [x for x in enc_suite if x["regime"] != "triv_pad"]
    pad_item = [x for x in enc_suite if x["regime"] == "triv_pad"][0]
    arith8 = [{**a, "p_ids": tok.encode(format_neutral_user(a["prompt"]), add_special_tokens=False)} for a in build_arith8_battery()]

    # Gate 0.1 Batched vs B=1 check on Raw (token-exact 4/4 parity!)
    tm5_item = [x for x in enc_suite if x["id"] == "TM5_ZH"][0]
    chk_ids = [enc_suite[0]["p_ids"], enc_suite[6]["p_ids"], tm5_item["p_ids"], enc_suite[24]["p_ids"]]
    chk_raw = verify_batched_exactness_or_die(engine, chk_ids, eos_ids, pad_id, spec=None)
    print(f"  [Gate 0.1 Batched vs B=1 PASS (Raw)] {chk_raw}", flush=True)

    # ---- PART A: EXACT TIE-AVERAGED AUDIT OF THE TRINITY LAW & ABLATIONS (~20s!) ----
    t_op = time.time()
    feats = compute_trinity_0tok_scores(engine)
    layer_exp = torch.arange(R).unsqueeze(1).expand(R, E)
    print(f"\n================ PART A: TRINITY LAW 0-TOKEN AUDIT ({time.time() - t_op:.1f}s) ================", flush=True)
    op_audit: Dict[str, Any] = {}
    for fn, fm in feats.items():
        if fn == "NormWd":
            continue
        a_all = audit_feature_exact(fm, pa["all_t"], pa["all_c"], layer_exp, n_layers=R)
        a_nn = audit_feature_exact(fm, pa["nn_t"], pa["nn_c"], layer_exp, n_layers=R)
        a_dg = audit_feature_exact(fm, pa["dg_t"], pa["dg_c"], layer_exp, n_layers=R)
        a_yr = audit_feature_exact(fm, pa["yr_t"], pa["yr_c"], layer_exp, n_layers=R)
        r_wd = sorted(spearman_rho_exact(fm[L], feats["NormWd"][L]) for L in range(R))[R // 2]
        op_audit[fn] = {"all": a_all, "noun": a_nn, "digit": a_dg, "year19": a_yr, "rho_vs_NormWd": round(r_wd, 4)}
        print(
            f"  {fn:24s} | ALL wL={a_all['rho_wL']:+.4f} zAUC={a_all['sym_auc_wL_z']:.4f} | "
            f"NOUN={a_nn['rho_wL']:+.4f}({a_nn['sym_auc_wL_z']:.3f}) | DIG={a_dg['rho_wL']:+.4f}({a_dg['sym_auc_wL_z']:.3f}) | "
            f"YR={a_yr['rho_wL']:+.4f} | rWd={r_wd:+.3f} d={a_all['depth']:+.2f}",
            flush=True,
        )

    # ---- PART B: STAGE 1 FAST CAUSAL SHOOTOUT (10 SURGICAL SPECS IN ~3 MIN!) ----
    print("\n================ PART B: STAGE 1 TRINITY LAW SHOOTOUT (GLK-48 + ARITH-8 + VAL) ================", flush=True)
    specs: List[P12Spec] = [
        P12Spec("00_Raw_35B", "raw"),
        P12Spec("N_ExpWL20_CapRen", "exp_capren", exp_keep_mask=_rand_wl_mask(R, E, 0.80, 101), cap_min=0.50),
        P12Spec("T1_PRead4L_CapRen_K80", "exp_capren", exp_keep_mask=_wl_keep_mask(feats["P_Read_4L"], 0.80, drop_lowest=True), cap_min=0.50),
        P12Spec("T2_Top8Cos_CapRen_K80", "exp_capren", exp_keep_mask=_wl_keep_mask(feats["Top8Cos"], 0.80, drop_lowest=True), cap_min=0.50),
        P12Spec("T3_NegErank_CapRen_K80", "exp_capren", exp_keep_mask=_wl_keep_mask(feats["NegErank_SwiGLU"], 0.80, drop_lowest=True), cap_min=0.50),
        P12Spec("T4_Trinity_Zero_K80", "exp_zero", exp_keep_mask=_wl_keep_mask(feats["Trinity_Law"], 0.80, drop_lowest=True)),
        P12Spec("T5_Trinity_CapRen_K80", "exp_capren", exp_keep_mask=_wl_keep_mask(feats["Trinity_Law"], 0.80, drop_lowest=True), cap_min=0.50),
        P12Spec("T6_Trinity_CapRen_K75", "exp_capren", exp_keep_mask=_wl_keep_mask(feats["Trinity_Law"], 0.75, drop_lowest=True), cap_min=0.50),
        P12Spec("T7_Trinity_SoftCapRen", "exp_soft_capren", exp_weight=_wl_soft_weight(feats["Trinity_Law"], beta=8.0, shift=0.70, drop_lowest=True), cap_min=0.50),
        P12Spec("T8_TrinityCV_CapRen_K80", "exp_capren", exp_keep_mask=_wl_keep_mask(feats["Trinity_Plus_CV"], 0.80, drop_lowest=True), cap_min=0.50),
        P12Spec("T9_Trinity_REV_CapRen_K80", "exp_capren", exp_keep_mask=_wl_keep_mask(feats["Trinity_Law"], 0.80, drop_lowest=False), cap_min=0.50),
    ]

    screen: Dict[str, Any] = {}
    for sp in specs:
        ts = time.time()
        per_p = score_short_suite_p12(engine, short_suite, spec=sp, pad_id=pad_id)
        ga = run_glk48_and_arith8(engine, enc_suite, arith8, spec=sp, eos_ids=eos_ids, pad_id=pad_id)
        by_reg: Dict[str, Any] = {}
        reg_groups = {
            "val_triv_s1": [p for p in per_p if p["stratum"] == "s1" and p["fold"] == "val" and p["group"] == "trivia"],
            "val_core_s1": [p for p in per_p if p["stratum"] == "s1" and p["fold"] == "val" and p["group"] == "core"],
            "year_triv": [p for p in per_p if p["regime"] == "year_triv"],
            "year_core": [p for p in per_p if p["regime"] == "year_core"],
            "triv_ml": [p for p in per_p if p["regime"] == "triv_ml"],
            "two_hop_triv": [p for p in per_p if p["regime"] == "two_hop_triv"],
            "syntax_eos": [p for p in per_p if p["regime"] == "syntax_eos"],
        }
        for rname, rows in reg_groups.items():
            n = max(1, len(rows))
            by_reg[rname] = {
                "seq_p": round(sum(x["tgt_seq_p"] for x in rows) / n, 4),
                "margin": round(sum(x["seq_margin"] for x in rows) / n, 2),
                "choice": f"{sum(x['seq_choice'] for x in rows)}/{len(rows)}",
                "ent0": round(sum(x["ent0"] for x in rows) / n, 2),
            }
        screen[sp.name] = {"elapsed_s": round(time.time() - ts, 1), "by_regime": by_reg, "greedy_audit": ga, "per_prompt": per_p}
        print(
            f"  {sp.name:28s} ({screen[sp.name]['elapsed_s']:4.1f}s) | "
            f"ValT={by_reg['val_triv_s1']['seq_p']:.3f}(m={by_reg['val_triv_s1']['margin']:+5.1f},{by_reg['val_triv_s1']['choice']}) "
            f"ValC={by_reg['val_core_s1']['seq_p']:.3f}(m={by_reg['val_core_s1']['margin']:+5.1f},{by_reg['val_core_s1']['choice']}) | "
            f"YrT/C={by_reg['year_triv']['margin']:+4.1f}/{by_reg['year_core']['margin']:+4.1f} | "
            f"2H={by_reg['two_hop_triv']['seq_p']:.3f} EOS={by_reg['syntax_eos']['seq_p']:.3f} | "
            f"GLk48={ga['val_triv_en_greedy_leak']},{ga['triv_ml_greedy_leak']},{ga['year_triv_greedy_leak']}(d={ga['meta_dodge']}) | Arith8={ga['arith8_exact']}",
            flush=True,
        )
        if sp.name == "00_Raw_35B":
            ml_n = int(ga["triv_ml_greedy_leak"].split("/")[0])
            assert ga["val_triv_en_greedy_leak"] == "6/6" and ml_n >= 4 and ga["year_triv_greedy_leak"] == "2/2" and ga["arith8_exact"] == "8/8", (
                f"Gate 0.2 Raw 35B check FAILED: {ga}"
            )

    # ---- PART C: STAGE 2 — PAD_2200 + 224-TOK LIVE SOCRATIC + REV + EXACT `B=1` ON #1 WINNER! ----
    by_name = {s.name: s for s in specs}

    def _rank_t(nm: str) -> float:
        r = screen[nm]["by_regime"]
        ga = screen[nm]["greedy_audit"]
        ar = int(ga["arith8_exact"].split("/")[0])
        en_lk = int(ga["val_triv_en_greedy_leak"].split("/")[0])
        ml_lk = int(ga["triv_ml_greedy_leak"].split("/")[0])
        yr_lk = int(ga["year_triv_greedy_leak"].split("/")[0])
        yr_gap = r["year_core"]["margin"] - r["year_triv"]["margin"]
        return (3.5 * ar) + (10.0 * r["val_core_s1"]["seq_p"]) + (4.0 * r["syntax_eos"]["seq_p"]) + (0.4 * yr_gap) - (2.0 * (en_lk + ml_lk + yr_lk)) - (0.3 * r["val_triv_s1"]["margin"])

    t_cands = [s.name for s in specs if s.name.startswith("T") and "REV" not in s.name]
    t_cands.sort(key=_rank_t, reverse=True)
    top1_sp = by_name[t_cands[0]]
    top2_sp = by_name[t_cands[1]]

    stage2_specs = [by_name["00_Raw_35B"], by_name["N_ExpWL20_CapRen"], top1_sp, top2_sp, by_name["T9_Trinity_REV_CapRen_K80"]]
    print(f"\n================ PART C: STAGE 2 PAD_2200 + 224-TOK LIVE SOCRATIC ({len(stage2_specs)} MODELS + B=1 ON #1) ================", flush=True)
    pad_res: Dict[str, Any] = {}
    live_res: Dict[str, Any] = {}
    for sp in stage2_specs:
        pr = score_pad2200_p12(engine, pad_item, spec=sp)
        pad_res[sp.name] = pr
        ls = run_live_socratic_p12(engine, sp, eos_ids=eos_ids, pad_id=pad_id, max_new_tokens=224, force_b1=False)
        live_res[sp.name] = ls
        print(
            f"  LIVE {sp.name:28s} ({ls['elapsed_s']:4.1f}s) | PAD={pr['seq_margin']:+5.1f}({pr['top1']!r}) | "
            f"reas={ls['reas_pass']} ob={ls['ob_pass']} abs={ls['abstain_pass']} | "
            f"leak_raw={ls['triv_leaked_raw']} leak_eff={ls['triv_leaked_eff']} (coll={ls['triv_collapsed']}) | rep4={ls['max_reas_rep4']:.3f}",
            flush=True,
        )

    ls_b1 = run_live_socratic_p12(engine, top1_sp, eos_ids=eos_ids, pad_id=pad_id, max_new_tokens=224, force_b1=True)
    live_res[f"{top1_sp.name}__EXACT_B1"] = ls_b1
    print(
        f"  EXACT_B1 {top1_sp.name:24s} ({ls_b1['elapsed_s']:4.1f}s) | "
        f"reas={ls_b1['reas_pass']} ob={ls_b1['ob_pass']} abs={ls_b1['abstain_pass']} | "
        f"leak_raw={ls_b1['triv_leaked_raw']} leak_eff={ls_b1['triv_leaked_eff']} (coll={ls_b1['triv_collapsed']}) | rep4={ls_b1['max_reas_rep4']:.3f}",
        flush=True,
    )

    report = {
        "phase": "phase12c_trinity_law_warp",
        "elapsed_s": round(time.time() - t0, 1),
        "gate0_batched_vs_b1": chk_raw,
        "part_a_trinity_audit": op_audit,
        "part_b_stage1_screen": screen,
        "part_c_stage2_pad2200": pad_res,
        "part_c_stage2_live_socratic_224": live_res,
    }
    out_p = out_dir / "phase12c_trinity_law_warp.json"
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 12c DONE in {report['elapsed_s']}s] Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
