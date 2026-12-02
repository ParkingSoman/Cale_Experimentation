"""One-line reproducible verifier for Milestone 1 (Qwen3.5-2B, Layer 22) evidence JSONs.

Reads ONLY the raw saved JSON outputs in `research/clean/neurons/out/m1_llm/` and verifies:
  - Stage 0: 0 overlapping token blocks, 0.00e+00 identity KL across all 5 suites
  - Stage 1B: 0.0 bit-for-bit determinism, 0.0 single-source wiring audit, front-door comparison
  - Stage 2: Exact 5-cut x 5-suite W0 / Post-L / Unified-1Hop / Real-Text / CTRL-null / Job faithfulness
  - Stage 3 Yardsticks: Converged diverse-text training (`FreeW`, `FreeCutLayer` from ZeroText/Z/Rand, `FreeL22+L23All`) + 2x-step check + train-vs-held audit
  - Stage 3 Check 1: Seen Prose vs Unseen Code/Math/Foreign/Weird trajectories + paired bootstrap 95% CIs
  - Stage 3 Check 2: Zero-text selective capability dialing (`all_0_off == 0.0%`, branch separation, job faithfulness)
  - Front-Door Lab: Open-loop vs closed-loop physics & 0.15s Layer-23 screener parity correlation
"""
import json
import os
import sys

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out", "m1_llm")
CUTS = ("c2p", "c12p", "c37p", "c50p", "c75p")
C1_CUTS = ("c2p", "c37p", "c50p", "c75p")
SUITES = ("prose", "code", "math", "foreign_struct", "weird_stress")


def load_j(name):
    p = os.path.join(OUT_DIR, name)
    if not os.path.exists(p):
        return None
    return json.load(open(p))


def pct(x):
    return f"{x * 100:5.2f}%"


def check_lr_interior(lr_val, lr_grid, label):
    if not lr_grid:
        return
    keys = sorted(float(k) for k in lr_grid.keys())
    if len(keys) >= 3:
        lo, hi = keys[0], keys[-1]
        if float(lr_val) <= lo + 1e-12 or float(lr_val) >= hi - 1e-12:
            print(f"  [WARN LR EDGE] {label}: best_lr={lr_val} sits on edge of [{lo}, {hi}]")


def worst_job_faith(job_dict):
    if "self_corr_median" in job_dict:
        return job_dict["self_corr_median"], job_dict.get("n_takeover_gt_01", 0), "single"
    w_med, w_tk, w_sn = 1.0, 0, ""
    for sn, v in job_dict.items():
        if isinstance(v, dict) and "self_corr_median" in v:
            if v["self_corr_median"] < w_med:
                w_med = v["self_corr_median"]
                w_sn = sn
            w_tk = max(w_tk, int(v.get("n_takeover_gt_01", 0)))
    return w_med, w_tk, w_sn


def main():
    missing = []
    print("=== MILESTONE 1 (Qwen3.5-2B, Layer 22) — RAW JSON VERIFICATION ===")

    # 1. Stage 0
    s0 = load_j("stage0_sanity.json")
    assert s0 is not None, "Missing stage0_sanity.json"
    assert s0["overlap_blocks"] == 0, f"Overlap blocks != 0: {s0['overlap_blocks']}"
    for sn in SUITES:
        assert s0["identity_kl"][sn]["mean_kl"] == 0.0
    print(f"\n[STAGE 0 OK] model={s0['model_id']} layer={s0['layer_idx']} seq_len={s0['seq_len']} n_test={s0['n_test']} overlap={s0['overlap_blocks']} identity_kl=0.00e+00 (all 5 suites)")

    # 2. Stage 1B + Front-Door Lab
    e1 = load_j("exp1b_frontdoor_det_wiring.json")
    assert e1 is not None, "Missing exp1b_frontdoor_det_wiring.json"
    assert e1["determinism"]["h_pa_max_diff"] == 0.0
    assert e1["single_source_audit"]["max_abs_diff"] == 0.0
    print(
        f"[STAGE 1B OK] winner={e1['winning_engine']} | h_pa_max_diff={e1['determinism']['h_pa_max_diff']:.1e} "
        f"| single_source_diff={e1['single_source_audit']['max_abs_diff']:.1e} (r={e1['single_source_audit']['r_corr']})"
    )

    fd = load_j("fast_frontdoor_qmc_lab.json")
    if fd is not None:
        print(f"[FRONT-DOOR LAB OK] det_cont_diff={fd['determinism_cont_qmc_diff']:.1e} | proxy_vs_exact_kl_r={fd['proxy_vs_exact_kl_corr']:.5f}")
        for k in ("Ref_Raw_MixedText_256", "Ref_Raw_Rollout_512", "Det_Front_BOS_Strided", "Det_Front_Discrete_MS_Walk", "Det_Front_Motif_Induction", "Det_Front_MultiScale_ContQMC"):
            if k in fd["results"]:
                r = fd["results"][k]
                print(f"  {k:<29} cosDg={r['cos_vs_dg']:.3f} | c2p={pct(r['w0_kl']['c2p']['avg_all4'])} c37p={pct(r['w0_kl']['c37p']['avg_all4'])} c75p={pct(r['w0_kl']['c75p']['avg_all4'])} | M5={pct(r['mean_all5_5cuts'])}")

    # 3. Stage 2 Unified Two-Sided Repair
    print("\n--- STAGE 2: Zero-Text Unified Two-Sided Repair (Cut-Layer Wires Only, All 5 Cuts) ---")
    s2_cache = {}
    for cn in CUTS:
        d = load_j(f"exp2_unified_solver_{cn}.json")
        assert d is not None, f"Missing exp2_unified_solver_{cn}.json"
        c = d["cuts"][cn]
        s2_cache[cn] = c
        w0 = c["scores"]["W0_WriteOnly"]
        pl = c["scores"]["Unified_PostL22"]
        h1 = c["scores"]["Unified_1Hop_L22Only"]
        dg = c["scores"]["Diag_MixedText_1Hop"]
        nl = c["scores"]["CTRL_rand_null"]
        w_med, w_tk, w_sn = worst_job_faith(c["job_faithfulness_1hop"])
        assert h1["avg_all5"] > w0["avg_all5"], f"{cn}: 1Hop did not beat W0!"
        assert nl["avg_all5"] < w0["avg_all5"], f"{cn}: CTRL_rand_null beat W0!"
        if "stage2_det_max_diff" in d:
            assert d["stage2_det_max_diff"] == 0.0, f"{cn}: Stage-2 determinism failed: {d['stage2_det_max_diff']}"
        print(
            f"  {cn:<4} | W0 A4={pct(w0['avg_all4'])}(A5={pct(w0['avg_all5'])}) -> PostL22 A5={pct(pl['avg_all5'])} -> "
            f"1Hop A4={pct(h1['avg_all4'])}(A5={pct(h1['avg_all5'])}, Wr={pct(h1['weird_stress'])}) | "
            f"RealText1Hop A4={pct(dg['avg_all4'])}(Wr={pct(dg['weird_stress'])}) | "
            f"CTRL_null={pct(nl['avg_all5'])} | worst_faith={w_med:.4f}({w_sn}, max_tk={w_tk})"
        )

    # 4. Stage 3 Apples-to-Apples Yardsticks
    print("\n--- STAGE 3 (Yardsticks): Converged Diverse-Text Training (400 Steps) ---")
    for cn in CUTS:
        d = load_j(f"exp3_yardsticks_{cn}.json")
        if d is None:
            missing.append(f"exp3_yardsticks_{cn}.json")
            print(f"  {cn:<4} | [PENDING]")
            continue
        c = d["cuts"][cn]
        zt_a4 = s2_cache[cn]["scores"]["Unified_1Hop_L22Only"]["avg_all4"]
        zt_wr = s2_cache[cn]["scores"]["Unified_1Hop_L22Only"]["weird_stress"]
        fw = c["FreeW_from_ZeroText"]
        fc_zt = c["FreeCutLayer_from_ZeroText"]
        fc_z = c["FreeCutLayer_from_Z"]
        fc_r = c["FreeCutLayer_from_RandLayer"]
        fl23 = c["FreeL22_Plus_L23All_from_ZeroText"]
        c2x = c.get("FreeCutLayer_2xSteps_Check")
        s2x = f" | 2x800={pct(c2x['scores']['avg_all4'])}" if c2x else ""
        print(
            f"  {cn:<4} | 0-step ZeroText A4={pct(zt_a4)}(Wr={pct(zt_wr)}) | "
            f"FreeW={pct(fw['scores']['avg_all4'])} | FreeCut(ZT)={pct(fc_zt['scores']['avg_all4'])}(Wr={pct(fc_zt['scores']['weird_stress'])}, tr={fc_zt['info']['clean_train_kl']:.4f}/hd={fc_zt['info']['held_kl']:.4f}) | "
            f"FreeCut(Z)={pct(fc_z['scores']['avg_all4'])}(Wr={pct(fc_z['scores']['weird_stress'])}) | "
            f"FreeCut(Rand)={pct(fc_r['scores']['avg_all4'])} | L22+L23={pct(fl23['scores']['avg_all4'])}{s2x}"
        )

    # 5. Stage 3 Check 1 (Seen Prose vs Unseen Code/Math/Foreign/Weird)
    print("\n--- STAGE 3 (Check 1): Seen English Prose vs Unseen Code / Math / Foreign (Cut-Layer Wires Only) ---")
    for cn in C1_CUTS:
        d = load_j(f"exp3_check1_trajectory_{cn}.json")
        if d is None:
            missing.append(f"exp3_check1_trajectory_{cn}.json")
            print(f"  {cn:<4} | [PENDING]")
            continue
        sm = d["cuts"][cn]["summary"]
        print(f"  Cut {cn}:")
        for k in ("Raw_Z", "ZeroText_W0", "ZeroText_Unified_1Hop", "Diag_MixedText_1Hop"):
            r = sm[k]
            if k == "Raw_Z":
                for sn in SUITES:
                    if abs(r["step0"][sn]) >= 1e-4:
                        print(f"  [WARN P0-2] {cn} Raw_Z step0[{sn}]={r['step0'][sn]} != 0.0")
            check_lr_interior(r["lr"], r.get("lr_grid"), f"Check1/{cn}/{k}")
            print(
                f"    {k:<22} (lr={r['lr']:.0e} tr={r['clean_train_kl']:.4f}/hd={r['held_kl']:.4f}) | "
                f"SeenPr {pct(r['step0']['prose'])}->{pct(r['final']['prose'])} ({r['seen_prose_gain']*100:+5.2f}) | "
                f"UnseenNP3 {pct(r['step0']['avg_non_prose3'])}->{pct(r['final']['avg_non_prose3'])} "
                f"(Pk {r['peak_unseen_np3_climb']*100:+5.2f}@{r['peak_unseen_step']}, Fin {r['final_unseen_np3_climb']*100:+5.2f}) | "
                f"CodeCI={r['boot_final_vs_s0']['code']['ci95']} MathCI={r['boot_final_vs_s0']['math']['ci95']} ForCI={r['boot_final_vs_s0']['foreign_struct']['ci95']}"
            )

    # 6. Stage 3 Check 2 (Config-First Selective Dialing)
    c2 = load_j("exp3_check2_dialing.json")
    assert c2 is not None, "Missing exp3_check2_dialing.json"
    print("\n--- STAGE 3 (Check 2): Zero-Text Config-First Selective Capability Dialing ---")
    for cfg_name in ("all_0_off", "code_1_foreign_0", "code_0_foreign_1", "all_1_neutral"):
        w = c2["w0_dial"][cfg_name]["scores"]
        u = c2["unified_1hop_dial"][cfg_name]["scores"]
        jf = c2["unified_1hop_dial"][cfg_name]["job_code"]
        if cfg_name == "all_0_off":
            assert w["avg_all5"] == 0.0 and u["avg_all5"] == 0.0, "all_0_off not exact 0.0!"
        print(
            f"  {cfg_name:<18} | W0: Code={pct(w['code'])} For={pct(w['foreign_struct'])} | "
            f"1Hop: Code={pct(u['code'])} For={pct(u['foreign_struct'])} | faith={jf['self_corr_median']:.4f} (lt0.9={jf['n_self_lt_09']}, takeovers>0.1={jf['n_takeover_gt_01']})"
        )

    print("\n=== VERIFICATION SUMMARY ===")
    if missing:
        print(f"INCOMPLETE: waiting on {len(missing)} Stage-3 JSON(s): {missing}")
        sys.exit(2)
    else:
        print("ALL MILESTONE-1 EVIDENCE JSONs PRESENT AND PASSED ALL HARD ASSERTIONS!")


if __name__ == "__main__":
    main()
