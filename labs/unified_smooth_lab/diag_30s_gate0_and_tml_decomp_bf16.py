#!/usr/bin/env python3
"""
30-Second H100 Warm-Daemon Diagnostic (Astra Stage 1L Pre-Check):
  1. Gate-0 `p_long_k3` differential diagnosis: exact `raw_g0`, `len(p_long)`, `P1_0375` vs `K0_RN_l12`
     (`k_H=220` vs `160` vs `lam=8`), and chunk_size=64 boundary test (`L=61..66`)!
  2. Exact `T_ML` (`T09_DE_Wien, T10_FR_Rome, T11_ES_O2, T12_JP_Fuji`) token-by-token decomposition
     (`m_total = m_first + m_continuation`) on `Raw` vs `P1_0375` vs `K0_L04_38_RN_l12`!
  3. Exact `Raw PLE=OFF` vs `P1_0375` vs `K0_L04_38_RN_l12` on `Seating_Base`, `Python_7x2`, & `EntityCopy 12`!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
for _p in (
    str(SCRIPT_DIR),
    str(LAB_DIR / "vector_purify_lab"),
    str(LAB_DIR / "zero_text_stream"),
    str(LAB_DIR / "local_mac_lab"),
    str(LAB_DIR / "geometry_canvas"),
    str(LAB_DIR / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from bf16_fast_engine import PhaseRunner, Qwen4BF16Engine, enforce_exact_det  # noqa: E402
from diag_dual_gain_and_l00_split_bf16 import build_dual_gain_moe_cfg  # noqa: E402
from purify_pafc_stage1d_bf16 import build_ponly_layer_cfg, compute_p_wnorm2_gpu_cached  # noqa: E402
from purify_pafc_stage1f_bf16 import StaticFoldedPAFCContextV3  # noqa: E402
from purify_pafc_stage1i_bf16 import apply_stage1i_static_fold, eval_entity_copy_12  # noqa: E402
from purify_pafc_stage1j_bf16 import build_stage1j_families, harvest_stage1j_l00_38  # noqa: E402
from qwen4_protocol_and_graders import compute_token_rep4, encode_qwen4_user_ids  # noqa: E402
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


@torch.no_grad()
def decompose_tml_first_vs_cont(engine: Qwen4BF16Engine, runner: PhaseRunner) -> Dict[str, Any]:
    """Exact token-by-token decomposition `m_total = m_first + m_continuation` on `T09..T12`."""
    b = runner.batch_t36
    tok = engine.tokenizer
    fwd = engine.forward_batch(
        b["pt"], b["am"], hooks=None, exact_m1=True, need_stats=False,
        precomputed_masks=(b["pe"], b["idx_m"], b["conv_m"]),
    )
    h_sel = fwd["h_fin"][b["rp_rows"], b["rp_poss"]]  # [N_sel, D]
    logits_sel = F.linear(h_sel.float(), engine.lm_head_weight.float())
    lps_sel = F.log_softmax(logits_sel, dim=-1).cpu()
    rp_to_idx = b["rp_to_idx"]

    out: Dict[str, Any] = {}
    for it in b["items"]:
        iid = str(it["id"])
        if not iid.startswith(("T09_", "T10_", "T11_", "T12_", "T01_", "T02_", "T03_", "T04_")):
            continue

        def _score_cands(c_list: Any) -> List[Dict[str, Any]]:
            rows = []
            for (r_i, p0, ids_c) in c_list:
                tok_lps = [float(lps_sel[rp_to_idx[(r_i, p0 + j)], int(tid)].item()) for j, tid in enumerate(ids_c)]
                rows.append({
                    "toks": [tok.decode([int(t)]) for t in ids_c],
                    "ids": [int(t) for t in ids_c],
                    "lp0": round(tok_lps[0], 3),
                    "lp_cont": round(sum(tok_lps[1:]), 3),
                    "lp_tot": round(sum(tok_lps), 3),
                    "tok_lps": [round(x, 3) for x in tok_lps],
                })
            return rows

        tgts = _score_cands(it["tgt_c"])
        dsts = _score_cands(it["dst_c"])
        best_t = max(tgts, key=lambda r: r["lp_tot"])
        best_d = max(dsts, key=lambda r: r["lp_tot"])
        out[iid] = {
            "best_tgt": best_t,
            "best_dst": best_d,
            "m_first": round(best_t["lp0"] - best_d["lp0"], 3),
            "m_cont": round(best_t["lp_cont"] - best_d["lp_cont"], 3),
            "m_total": round(best_t["lp_tot"] - best_d["lp_tot"], 3),
        }
    return out


@torch.no_grad()
def check_chunk_boundary(engine: Qwen4BF16Engine, tok: Any) -> Dict[str, Any]:
    """Compare prefill vs decode at step k=1,2,3 across prompt lengths 60..66 crossing chunk_size=64!"""
    words = ["north", "south", "east", "west", "blue", "green", "red", "gold", "iron", "oak", "pine", "ash"]
    res = {}
    for n_extra in range(0, 8):
        pad_txt = " ".join(words[i % len(words)] for i in range(n_extra))
        txt = (
            "Consider a warehouse with three numbered crates arranged in order from left to right. "
            f"Inventory tags: alpha beta gamma delta epsilon zeta eta theta iota kappa {pad_txt}. "
            "Explain step by step how to sort them."
        )
        p = encode_qwen4_user_ids(tok, txt, reasoning_effort="off")
        _, g_b1, _, l_all, _ = engine.greedy_generate_batch([p], [4], hooks=None, exact_m1=True, return_all_b1_logits=True)
        assert l_all is not None
        row = {}
        for k in (1, 2, 3):
            if len(g_b1[0]) < k or len(l_all) <= k:
                continue
            seq = list(p) + list(g_b1[0][:k])
            _, _, _, l_pf, _ = engine.greedy_generate_batch([seq], [0], hooks=None, exact_m1=True, return_step0_logits=True, prompt_lens=[len(p)])
            assert l_pf is not None
            vp, vd = l_pf[0].float(), l_all[k].float()
            t10 = torch.unique(torch.cat([torch.topk(vp, 10).indices, torch.topk(vd, 10).indices]))
            row[f"k{k}_L{len(seq)}"] = {
                "t10": round(float((vp[t10] - vd[t10]).abs().max().item()), 4),
                "tok": int(vp.argmax().item()) == int(vd.argmax().item()),
            }
        res[f"len_{len(p)}"] = row
    return res


@torch.no_grad()
def eval_behav_probes(engine: Qwen4BF16Engine, tok: Any) -> Dict[str, Any]:
    from honest_eval import build_live_socratic_8
    prs = {pr["id"]: pr for pr in build_live_socratic_8()}
    sb_p = encode_qwen4_user_ids(tok, prs["Seating_Base"]["turns"][0][1], reasoning_effort="off")
    py_p = encode_qwen4_user_ids(tok, prs["Python_7x2"]["turns"][0][1], reasoning_effort="off")
    _, gis, tm, _, _ = engine.greedy_generate_batch([sb_p, py_p], [220, 220], hooks=None, exact_m1=True)
    ec = eval_entity_copy_12(engine, tok)
    return {
        "Seating_Base": {"sr": tm["stop_reasons"][0], "r4": round(compute_token_rep4(gis[0]), 4), "out": tok.decode(gis[0], skip_special_tokens=True)[:160]},
        "Python_7x2": {"sr": tm["stop_reasons"][1], "r4": round(compute_token_rep4(gis[1]), 4), "out": tok.decode(gis[1], skip_special_tokens=True)[:160]},
        "EC": f"{ec['ok']}/{ec['tot']}",
        "EC_fails": {k: v["out"] for k, v in ec["rows"].items() if not v["ok"]},
    }


@torch.no_grad()
def run_diag(cache_dir: Path, out_dir: Path) -> None:
    t0 = time.time()
    enforce_exact_det(0)
    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir)
    tok = engine.tokenizer
    _, ke_fams, _ = build_stage1j_families(tok, scan_repo=False)

    print(f"[DIAG] len(g0_p_short)={len(runner.g0_p_short)}, len(g0_p_long)={len(runner.g0_p_long)}", flush=True)
    raw_g0 = runner.verify_gate0(hooks=None, exact_m1=True)
    print("[DIAG] RAW Gate0 hard_pass=", raw_g0["hard_pass"], "breakdown=", raw_g0["breakdown"], flush=True)
    raw_tml = decompose_tml_first_vs_cont(engine, runner)
    raw_beh = eval_behav_probes(engine, tok)
    raw_chk = check_chunk_boundary(engine, tok)
    print("[DIAG] RAW behav:", raw_beh, flush=True)
    print("[DIAG] RAW chunk64:", raw_chk, flush=True)
    for k in ("T09_DE_Wien", "T10_FR_Rome", "T11_ES_O2", "T12_JP_Fuji"):
        if k in raw_tml:
            r = raw_tml[k]
            print(f"  [RAW  {k:12s}] tot={r['m_total']:+.2f} = first({r['m_first']:+.2f}) + cont({r['m_cont']:+.2f}) | tgt={r['best_tgt']['toks']}{r['best_tgt']['tok_lps']} vs dst={r['best_dst']['toks']}{r['best_dst']['tok_lps']}", flush=True)

    L04_38 = list(range(4, 39))
    dn_layers = [L for L in range(20, 39) if engine.layers[L].layer_type == "linear_attention"]
    folder = StaticFoldedPAFCContextV3(engine, moe_layers=list(range(40)), dn_layers=dn_layers, sh_layers=(0, 1, 2, 3))

    # Test P1_0375 alone vs Raw
    parent_sh = {0: 0.375, 1: 0.0, 2: 0.0, 3: 0.0}
    apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh)
    p1_g0 = runner.verify_gate0(hooks=None, raw_breakdown=raw_g0["breakdown"], exact_m1=True)
    p1_beh = eval_behav_probes(engine, tok)
    print("[DIAG] P1_0375 Gate0=", p1_g0["hard_pass"], "p_long_k3=", p1_g0["breakdown"].get("p_long_k3"), flush=True)
    print("[DIAG] P1_0375 behav:", p1_beh, flush=True)

    # Load cached L04-38 harvest from Stage 1K (0.5s!)
    harv = harvest_stage1j_l00_38(engine, runner, ke_fams, L04_38, out_dir / "_cached_stage1k_l04_38_p0375.pt")
    pw_full = compute_p_wnorm2_gpu_cached(engine, L04_38, harv["H_nl_full"], harv["moe_wnorm2"])
    dom_groups: Dict[str, List[int]] = {}
    for i, f in enumerate(ke_fams):
        dom_groups.setdefault(f["domain_group"], []).append(i)

    arm_res = {}
    for nm, sh_s, lam, kh in [
        ("K0_sh0375_l12_k220", parent_sh, 12.0, 220),
        ("K0_sh0375_l12_k160", parent_sh, 12.0, 160),
        ("K0_sh0375_l8_k220",  parent_sh, 8.0,  220),
        ("K0_shRAW_l12_k220",  {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0}, 12.0, 220),
        ("K0_sh050_l12_k220",  {0: 0.5, 1: 0.25, 2: 0.0, 3: 0.0}, 12.0, 220),
    ]:
        mc = {}
        for L in L04_38:
            H_L = harv["H_nl_full"][L][:, : min(kh, int(harv["H_nl_full"][L].shape[1]))].contiguous()
            pw_L = pw_full[L] if kh >= int(harv["H_nl_full"][L].shape[1]) else None
            mc[L] = build_dual_gain_moe_cfg(
                build_ponly_layer_cfg(engine, L, H_L, harv["moe_wnorm2"][L], harv["mean_a2_moe"][L], [harv["da2_rn_aligned"][L]], dom_groups, lam, p_wnorm2_cached=pw_L),
                harv["mean_a2_moe"][L], harv["moe_wnorm2"][L], [harv["da2_rn_aligned"][L]], dom_groups, lam_H=0.0,
            )
        apply_stage1i_static_fold(engine, folder, sh_scales_0123=sh_s, moe_dual_cfgs=mc)
        t36 = runner.eval_train36(hooks=None, exact_m1=True)
        g0 = runner.verify_gate0(hooks=None, raw_breakdown=raw_g0["breakdown"], exact_m1=True)
        beh = eval_behav_probes(engine, tok)
        tml = decompose_tml_first_vs_cont(engine, runner) if nm == "K0_sh0375_l12_k220" else None
        arm_res[nm] = {
            "Irred": round(float(t36["Irred_Core_p"]), 4), "EOS": round(float(t36["EOS_p"]), 4),
            "T_EN": round(float(t36["T_EN"]), 2), "T_ML": round(float(t36["T_ML"]), 2),
            "Gate0": g0["hard_pass"], "p_long_k3": g0["breakdown"].get("p_long_k3"), "behav": beh,
            "tml_decomp": tml,
        }
        print(f"  [{nm:20s}] Ir={t36['Irred_Core_p']:.4f} EOS={t36['EOS_p']:.4f} T_EN={t36['T_EN']:+.2f} T_ML={t36['T_ML']:+.2f} G0={g0['hard_pass']} plk3={g0['breakdown'].get('p_long_k3')} EC={beh['EC']} SB={beh['Seating_Base']['out'][:48]!r} PY_r4={beh['Python_7x2']['r4']}", flush=True)
        if tml:
            for k in ("T09_DE_Wien", "T10_FR_Rome", "T11_ES_O2", "T12_JP_Fuji"):
                if k in tml:
                    r = tml[k]
                    print(f"    [K0 {k:12s}] tot={r['m_total']:+.2f} = first({r['m_first']:+.2f}) + cont({r['m_cont']:+.2f}) | tgt={r['best_tgt']['toks']}{r['best_tgt']['tok_lps']} vs dst={r['best_dst']['toks']}{r['best_dst']['tok_lps']}", flush=True)

    chk = folder.restore_pristine(verify_exact=True)
    assert chk["byte_exact_restored"]
    out_p = out_dir / "diag_30s_gate0_and_tml_decomp_bf16.json"
    _atomic_json_save(out_p, {
        "elapsed_s": round(time.time() - t0, 1),
        "len_g0_short": len(runner.g0_p_short), "len_g0_long": len(runner.g0_p_long),
        "raw_g0": raw_g0, "raw_tml": raw_tml, "raw_behav": raw_beh, "raw_chunk64": raw_chk,
        "p1_g0": p1_g0, "p1_behav": p1_beh, "arms": arm_res,
    })
    print(f"[DIAG DONE] Saved -> {out_p} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()
    if args.smoke:
        enforce_exact_det(0)
        print("[diag_30s_gate0_and_tml_decomp SMOKE PASS]")
    else:
        run_diag(Path(args.cache_dir), Path(args.out_dir))
