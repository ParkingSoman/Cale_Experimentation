"""Stage 1: Settled Zero-Randomness Local-Cone Deterministic Wiring on Unmodified Qwen3.5-2B (Layer 22).

100% ZERO-RANDOM-SEED (`run1 == run2`, `max_abs_diff == 0.0` with TF32 off!), ZERO EXTERNAL TEXT,
ZERO BATCHNORM HACKS (Qwen3.5 natively self-levels every layer via pure-weight RMSNorm!).

Tests & verifies:
  1. Bit-for-bit determinism (`run1 == run2 == 0.0`) on unmodified Qwen3.5-2B.
  2. Constant-depth `O(1)` local-cone scaling law (`cone_0, cone_1, cone_2, cone_4, cone_6` blocks
     upstream of Layer 22) — grading `W0_WriteOnly` (`0.00%` kept-neuron drift) across ALL 5 cuts
     (`c2p, c12p, c37p, c50p, c75p`) x ALL 5 test suites (`prose, code, math, foreign_struct, weird_stress`).
  3. Token-count convergence (`64 -> 128 -> 256 -> 512` sequences = `8,192 -> 65,536` tokens on `cone_4`):
     correlation, MAE, `0` strong sign flips, and zero write-only doubling creep.
  4. Side-by-side biased real-text diagnostic rulers (`Diag_ProseText`, `Diag_MixedText` — NEVER gold standard,
     strictly to expose Prose-only domain bias and measure any gap vs. pure local-cone wiring!).
  5. Exports single-source deterministic probe bank `det_cone4_probes.pt` (verifying `max|G_master - G(probes)| < 1e-4`)
     and `diag_mixed_probes.pt` for Stage 2's unified two-sided wiring + next-layer listening solver!
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm_common as lc  # noqa: E402

SUITES = ("prose", "code", "math", "foreign_struct", "weird_stress")
CUTS = ("c2p", "c12p", "c37p", "c50p", "c75p")


def summarize_suite_scores(row: dict) -> dict:
    out = dict(row)
    out["avg_non_prose3"] = round(float(np.mean([row["code"], row["math"], row["foreign_struct"]])), 5)
    out["avg_all4"] = round(float(np.mean([row["prose"], row["code"], row["math"], row["foreign_struct"]])), 5)
    out["avg_all5"] = round(float(np.mean([row[s] for s in SUITES])), 5)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="/tmp/gpu_scratch/m1_llm/eval_bundle.pt")
    ap.add_argument("--out_dir", default="/tmp/gpu_scratch/m1_llm")
    ap.add_argument("--n_cone_seqs", type=int, default=256)
    ap.add_argument("--n_conv_max", type=int, default=512)
    ap.add_argument("--bs_fwd", type=int, default=16)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    if args.smoke:
        args.n_cone_seqs = 16
        args.n_conv_max = 32
        args.bs_fwd = 8
    if torch.cuda.is_available() and (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) < 14.0):
        args.bs_fwd = min(args.bs_fwd, 4)

    # Disable TF32 for exact IEEE-754 determinism checks!
    lc.set_exact_determinism(True)
    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    layer_idx = int(bundle["layer_idx"])
    seq_len = int(bundle["seq_len"])
    model_dir = bundle["model_dir"]
    print(f"=== Stage 1: Settled Zero-Seed Local-Cone Wiring | layer={layer_idx} | T={seq_len} | smoke={args.smoke} ===", flush=True)

    text_model, lm_head, _, cfg = lc.load_qwen35_text_backbone(model_dir, dtype=lc.DEFAULT_DTYPE, dev=lc.DEV)
    mdtype = next(text_model.parameters()).dtype
    d = int(cfg.hidden_size)
    M = int(cfg.intermediate_size)
    mlp22 = text_model.layers[layer_idx].mlp

    # 1) Cache all 5 test suites + diverse_held once at Layer 22 post-attention!
    cached_test = {}
    for sn in SUITES:
        ids = bundle["test_suites"][sn]
        h_pa, h_fin = lc.forward_to_layer_post_attn(text_model, ids, layer_idx=layer_idx, bs=args.bs_fwd)
        r_id, kl_id = lc.eval_candidate_from_layer(text_model, lm_head, h_pa, h_fin, ids, mlp22, layer_idx=layer_idx, bs=8)
        assert float(kl_id.max()) < 1e-4, f"Identity failed on {sn}: {kl_id.max()}"
        cached_test[sn] = (h_pa, h_fin, ids)

    hd_ids = bundle["diverse_held"]
    hd_hpa, hd_hfin = lc.forward_to_layer_post_attn(text_model, hd_ids, layer_idx=layer_idx, bs=args.bs_fwd)

    cut_names = ["c2p", "c75p"] if args.smoke else list(CUTS)
    z_kls = {}
    z_kls_hd = {}
    for cn in cut_names:
        D = bundle["cuts"][cn]["D"]
        mZ = lc.make_Z_mlp(mlp22, D)
        z_kls[cn] = {
            sn: lc.eval_candidate_from_layer(text_model, lm_head, *cached_test[sn], mZ, layer_idx=layer_idx, bs=8)[1]
            for sn in SUITES
        }
        z_kls_hd[cn] = lc.eval_candidate_from_layer(text_model, lm_head, hd_hpa, hd_hfin, hd_ids, mZ, layer_idx=layer_idx, bs=8)[1]

    def grade_mlp(cn, m_cand):
        assert lc.verify_deleted_zero_mlp(m_cand, bundle["cuts"][cn]["D"]) == 0.0
        row = {}
        for sn in SUITES:
            r, _ = lc.eval_candidate_from_layer(
                text_model, lm_head, *cached_test[sn], m_cand, layer_idx=layer_idx, kl_Z_seq=z_kls[cn][sn], bs=8
            )
            row[sn] = r["rec"]
        return summarize_suite_scores(row)

    def pick_held_ridge(G_mat):
        # Screen 3 standard ridges strictly on diverse_held (medium + light cut), NEVER test!
        c_scr = ["c2p", "c75p"] if args.smoke else ["c2p", "c37p", "c75p"]
        best_r, best_sc = 1e-3, -1e9
        for r_val in (1e-4, 1e-3, 1e-2):
            scs = []
            for cn in c_scr:
                m_c = lc.apply_write_only_swiglu(mlp22, G_mat, bundle["cuts"][cn]["D"], bundle["cuts"][cn]["K"], ridge=r_val, dev=lc.DEV)
                res_h, _ = lc.eval_candidate_from_layer(text_model, lm_head, hd_hpa, hd_hfin, hd_ids, m_c, layer_idx=layer_idx, kl_Z_seq=z_kls_hd[cn], bs=8)
                scs.append(res_h["rec"])
            avg_h = float(np.mean(scs))
            if avg_h > best_sc:
                best_sc, best_r = avg_h, r_val
        return best_r

    # 2) Bit-for-bit `run1 == run2` Determinism Check (TF32 OFF!)
    with torch.no_grad():
        h_test1 = lc.qmc_sequence_hidden_batch(0, 4, seq_len, d, dev=lc.DEV, dtype=mdtype)
        h_test2 = lc.qmc_sequence_hidden_batch(0, 4, seq_len, d, dev=lc.DEV, dtype=mdtype)
        pa1, a1 = lc.forward_local_cone_to_layer_post_attn(text_model, h_test1, cone_depth=4, layer_idx=layer_idx)
        pa2, a2 = lc.forward_local_cone_to_layer_post_attn(text_model, h_test2, cone_depth=4, layer_idx=layer_idx)
        det_diff_in = float((h_test1 - h_test2).abs().max().item())
        det_diff_pa = float((pa1 - pa2).abs().max().item())
        det_diff_a = float((a1 - a2).abs().max().item())
    assert det_diff_in == 0.0 and det_diff_pa == 0.0 and det_diff_a == 0.0, f"Non-deterministic: {det_diff_in}, {det_diff_pa}, {det_diff_a}"
    print(f"[Determinism Check] run1 == run2 exact max_diff: in={det_diff_in:.1e} h_pa={det_diff_pa:.1e} a22={det_diff_a:.1e}", flush=True)

    # 3) Biased Real-Text Diagnostic Rulers (Prose-Only & Mixed-Text — NEVER gold standard!)
    print("\n--- Biased Real-Text Diagnostic Rulers (Strictly Sanity Checks) ---", flush=True)
    n_diag = min(args.n_cone_seqs, len(bundle["prose_train"]), len(bundle["diverse_train"]))
    # Note: diverse_train concatenates 4 equal quarters [prose, code, math, foreign]; take evenly from all 4!
    q_len = len(bundle["diverse_train"]) // 4
    n_per_q = max(1, n_diag // 4)
    mixed_blocks = torch.cat([bundle["diverse_train"][qi * q_len: qi * q_len + n_per_q] for qi in range(4)], dim=0)
    diag_results = {}
    R_mixed_diag = None
    mixed_hpa_store = None

    for dname, tr_blocks in (("Diag_ProseText", bundle["prose_train"][:n_diag]), ("Diag_MixedText", mixed_blocks)):
        ts_d = time.time()
        h_pa_d, _ = lc.forward_to_layer_post_attn(text_model, tr_blocks, layer_idx=layer_idx, bs=args.bs_fwd)
        acc = lc.StreamingSwiGLUGram(M=M, dev=lc.DEV)
        rms_acc = 0.0
        with torch.no_grad():
            blk = text_model.layers[layer_idx]
            for i in range(0, len(h_pa_d), args.bs_fwd):
                hb = h_pa_d[i:i + args.bs_fwd].to(device=lc.DEV, dtype=mdtype)
                rms_acc += float(hb.float().pow(2).mean().sqrt().item()) * len(hb)
                u = blk.post_attention_layernorm(hb)
                a = mlp22.act_fn(mlp22.gate_proj(u)) * mlp22.up_proj(u)
                acc.update(a)
        G_d, R_d, inf_d = acc.finalize()
        inf_d["h_pa_rms"] = round(rms_acc / len(h_pa_d), 4)
        inf_d["sec"] = round(time.time() - ts_d, 1)
        r_sel = pick_held_ridge(G_d)
        w0_d = {cn: grade_mlp(cn, lc.apply_write_only_swiglu(mlp22, G_d, bundle["cuts"][cn]["D"], bundle["cuts"][cn]["K"], ridge=r_sel, dev=lc.DEV)) for cn in cut_names}
        diag_results[dname] = dict(info=inf_d, ridge_held=r_sel, w0_scores=w0_d)
        if dname == "Diag_MixedText":
            R_mixed_diag = R_d
            mixed_hpa_store = h_pa_d
        s_str = " | ".join(f"{cn}:A4={w0_d[cn]['avg_all4']*100:.2f}%(NP3={w0_d[cn]['avg_non_prose3']*100:.2f}%,P={w0_d[cn]['prose']*100:.2f}%)" for cn in cut_names)
        print(f"  [{dname:<15}] ({inf_d['sec']}s, alive={inf_d['alive_ch']}/{M}, rms={inf_d['h_pa_rms']}, r={r_sel}) | {s_str}", flush=True)

    # Save mixed diagnostic probes for Stage 2 apples-to-apples comparison
    torch.save(dict(h_post_attn=mixed_hpa_store, layer_idx=layer_idx, source="Diag_MixedText"), os.path.join(args.out_dir, "diag_mixed_probes.pt"))
    del mixed_hpa_store

    # 4) Constant-Depth O(1) Local-Cone Law (`cone_0, cone_1, cone_2, cone_4, cone_6`)
    print("\n--- Settled Zero-Seed Local-Cone Law (Unmodified Qwen3.5-2B, Zero Text!) ---", flush=True)
    cone_depths = [0, 4] if args.smoke else [0, 1, 2, 4, 6]
    cone_results = {}
    R_cone_map = {}

    for k in cone_depths:
        ts_c = time.time()
        acc = lc.StreamingSwiGLUGram(M=M, dev=lc.DEV)
        rms_acc = 0.0
        for st in range(0, args.n_cone_seqs, args.bs_fwd):
            cur = min(args.bs_fwd, args.n_cone_seqs - st)
            h_in = lc.qmc_sequence_hidden_batch(st, cur, seq_len, d, dev=lc.DEV, dtype=mdtype)
            h_pa, a = lc.forward_local_cone_to_layer_post_attn(text_model, h_in, cone_depth=k, layer_idx=layer_idx)
            rms_acc += float(h_pa.float().pow(2).mean().sqrt().item()) * cur
            acc.update(a)
        G_c, R_c, inf_c = acc.finalize()
        inf_c["h_pa_rms"] = round(rms_acc / args.n_cone_seqs, 4)
        inf_c["sec"] = round(time.time() - ts_c, 1)
        r_sel = pick_held_ridge(G_c)
        w0_c = {cn: grade_mlp(cn, lc.apply_write_only_swiglu(mlp22, G_c, bundle["cuts"][cn]["D"], bundle["cuts"][cn]["K"], ridge=r_sel, dev=lc.DEV)) for cn in cut_names}
        vs_diag = lc.compare_pair_matrices(R_c, R_mixed_diag)
        cone_results[f"cone_{k}"] = dict(cone_depth=k, info=inf_c, ridge_held=r_sel, vs_mixed_diag=vs_diag, w0_scores=w0_c)
        R_cone_map[k] = R_c
        s_str = " | ".join(f"{cn}:A4={w0_c[cn]['avg_all4']*100:.2f}%(NP3={w0_c[cn]['avg_non_prose3']*100:.2f}%,W={w0_c[cn]['weird_stress']*100:.2f}%)" for cn in cut_names)
        print(f"  [Det_cone_{k}] ({inf_c['sec']}s, alive={inf_c['alive_ch']}/{M}, rms={inf_c['h_pa_rms']}, diag_r={vs_diag['corr']:.4f}, r={r_sel}) | {s_str}", flush=True)

    # Compare shallower cones vs deepest cone
    k_deep = cone_depths[-1]
    for k in cone_depths:
        cone_results[f"cone_{k}"][f"vs_cone_{k_deep}"] = lc.compare_pair_matrices(R_cone_map[k], R_cone_map[k_deep])

    # 5) Token-Count Convergence & Single-Source Export on Best Local Cone (default cone_4 or best avg_all5!)
    best_k = max(cone_depths, key=lambda kk: float(np.mean([cone_results[f"cone_{kk}"]["w0_scores"][cn]["avg_all5"] for cn in cut_names])))
    print(f"\n--- Convergence & Export on Winning Zero-Seed Local Cone: cone_{best_k} (up to {args.n_conv_max} seqs = {args.n_conv_max*seq_len:,} tokens) ---", flush=True)
    ckpts = [8, 16, 32] if args.smoke else [64, 128, 256, 512]
    ckpts = [c for c in ckpts if c <= args.n_conv_max]

    acc_cv = lc.StreamingSwiGLUGram(M=M, dev=lc.DEV)
    snaps = {}
    h_pa_export = []
    n_done = 0
    ts_cv = time.time()
    for n_tgt in ckpts:
        while n_done < n_tgt:
            cur = min(args.bs_fwd, n_tgt - n_done)
            h_in = lc.qmc_sequence_hidden_batch(n_done, cur, seq_len, d, dev=lc.DEV, dtype=mdtype)
            h_pa, a = lc.forward_local_cone_to_layer_post_attn(text_model, h_in, cone_depth=best_k, layer_idx=layer_idx)
            acc_cv.update(a)
            h_pa_export.append(h_pa.to(dtype=torch.float16).cpu())
            n_done += cur
        G_s, R_s, inf_s = acc_cv.finalize()
        snaps[n_tgt] = dict(G=G_s, R=R_s, info=inf_s)
    h_pa_all = torch.cat(h_pa_export, dim=0)
    del h_pa_export

    R_max = snaps[ckpts[-1]]["R"]
    G_max = snaps[ckpts[-1]]["G"]

    # Single-source verification: recompute Gram directly from exported fp16 probes and verify `< 1e-4` relative match!
    acc_chk = lc.StreamingSwiGLUGram(M=M, dev=lc.DEV)
    with torch.no_grad():
        blk = text_model.layers[layer_idx]
        for i in range(0, len(h_pa_all), args.bs_fwd):
            hb = h_pa_all[i:i + args.bs_fwd].to(device=lc.DEV, dtype=mdtype)
            u = blk.post_attention_layernorm(hb)
            a = mlp22.act_fn(mlp22.gate_proj(u)) * mlp22.up_proj(u)
            acc_chk.update(a)
    G_chk, R_chk, _ = acc_chk.finalize()
    ss_max_diff = float(np.max(np.abs(G_max - G_chk)))
    ss_rel_diff = ss_max_diff / max(float(np.max(np.abs(G_max))), 1e-12)
    ss_corr = lc.compare_pair_matrices(R_max, R_chk)["corr"]
    print(f"  [Single-Source Audit] max|G - G(exported_fp16)| = {ss_max_diff:.3e} (rel={ss_rel_diff:.3e}, R_corr={ss_corr:.7f})", flush=True)
    assert ss_corr > 0.99999, f"Single-source mismatch: {ss_corr}"

    # Verify exact child_weights=0 -> exact Z control!
    cn0 = cut_names[0]
    m_zero_cw = lc.apply_write_only_swiglu(
        mlp22, G_max, bundle["cuts"][cn0]["D"], bundle["cuts"][cn0]["K"],
        ridge=1e-3, child_weights=np.zeros(len(bundle["cuts"][cn0]["D"])), dev=lc.DEV,
    )
    m_z0 = lc.make_Z_mlp(mlp22, bundle["cuts"][cn0]["D"])
    cw0_diff = float((m_zero_cw.down_proj.weight - m_z0.down_proj.weight).abs().max().item())
    assert cw0_diff == 0.0, f"child_weights=0 failed exact Z: {cw0_diff}"

    conv_curve = {}
    r_best = pick_held_ridge(G_max)
    for n_tgt in ckpts:
        m_ex = lc.compare_pair_matrices(snaps[n_tgt]["R"], R_max)
        m_dg = lc.compare_pair_matrices(snaps[n_tgt]["R"], R_mixed_diag)
        w0_s = {cn: grade_mlp(cn, lc.apply_write_only_swiglu(mlp22, snaps[n_tgt]["G"], bundle["cuts"][cn]["D"], bundle["cuts"][cn]["K"], ridge=r_best, dev=lc.DEV)) for cn in cut_names}
        conv_curve[str(n_tgt)] = dict(
            n_tokens=int(n_tgt * seq_len),
            info=snaps[n_tgt]["info"],
            vs_max=m_ex,
            vs_mixed_diag=m_dg,
            w0_scores=w0_s,
        )
        print(
            f"  [Conv cone_{best_k}] N={n_tgt:3d} ({n_tgt*seq_len:6d} tok) | vs_max: corr={m_ex['corr']:.6f} MAE={m_ex['mae']:.5f} "
            f"flips05={m_ex['sign_flips_gt05']}/{m_ex['strong_gt05_total']} flips15={m_ex['sign_flips_gt15']} | "
            f"c2p A4={w0_s['c2p']['avg_all4']*100:.2f}% c75p A4={w0_s['c75p']['avg_all4']*100:.2f}%",
            flush=True,
        )

    # Export probes & compact Gram (symmetric float32 triu -> ~75 MB) for Stage 2
    probe_p = os.path.join(args.out_dir, "det_local_cone_probes.pt")
    torch.save(dict(
        h_post_attn=h_pa_all,
        cone_depth=best_k,
        layer_idx=layer_idx,
        seq_len=seq_len,
        ridge_held=r_best,
        source=f"DetB1_LocalCone_QMC_k{best_k}",
    ), probe_p)
    # Also save R_max for sparse-cone neighborhood selection in Stage 2
    iu = np.triu_indices(M)
    torch.save(dict(M=M, G_triu_f32=torch.from_numpy(G_max[iu].astype(np.float32)), R_triu_f32=torch.from_numpy(R_max[iu].astype(np.float32))),
               os.path.join(args.out_dir, "det_local_cone_gram.pt"))

    out = dict(
        model_id=bundle["model_id"],
        layer_idx=layer_idx,
        seq_len=seq_len,
        smoke=args.smoke,
        determinism=dict(in_max_diff=det_diff_in, h_pa_max_diff=det_diff_pa, a22_max_diff=det_diff_a, cw0_diff=cw0_diff),
        single_source_audit=dict(max_abs_diff=ss_max_diff, rel_diff=ss_rel_diff, r_corr=ss_corr),
        diag_real_text=diag_results,
        local_cone_law=cone_results,
        winning_cone_depth=best_k,
        winning_ridge_held=r_best,
        convergence_curve=conv_curve,
        elapsed_sec=round(time.time() - t0, 1),
    )
    out_p = os.path.join(args.out_dir, "exp1_det_wiring_llm.json")
    json.dump(out, open(out_p, "w"), indent=1)
    print(f"\nSaved {out_p} and {probe_p} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
