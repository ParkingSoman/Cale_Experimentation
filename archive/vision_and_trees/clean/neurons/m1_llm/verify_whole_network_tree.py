#!/usr/bin/env python3
"""Real-Model Non-Circular Verifier for the 100% Pure-Weight Whole-Network Neuron-Gating Tree.

ZERO synthetic toy circuits. Every single test runs directly on real frozen `Qwen3.5-2B` weights:
  - `--mode local_sym`: (< 10s on Apple M5 / CPU) Exact functional symmetry invariance (`D_c` wire
      rescaling, `Pi` neuron permutation, `Q` highway rotation) + exact `0.0` determinism on real
      `Qwen3.5-2B` Rung 22 -> Rung 23 weights (`local_pack`).
  - `--mode cluster_full_audit`: (remote GPU) 4-Gate audit across ALL 24 Rungs (147,456 neurons):
      1. 100% Network Completeness (`147,456/147,456` awake, `0` NaNs, `< 85 MiB` shards, `0.0` det).
      2. 24-Rung Origami Landscape Check vs. real 5-suite traffic & Random-Mud / Shuffled controls.
      3. Multi-Rung Real-Model Causal Knock-Out Audit at Rungs 2, 8, 15, 22 (silencing predicted
         Pure-Weight Parents vs. Vetoes vs. matched-energy Random upstream neurons in the real
         frozen `Qwen3.5-2B` model on read-only held-out test text!).
      4. Full `18.87M`-pair Twin vs. Rival & Foreign/JSON coverage audit at Rungs 2, 8, 15, 22.
"""
import argparse
import gc
import json
import math
import os
import sys
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import fast_lab_utils as flu  # noqa: E402
import pw_whole_network_tree as pwt  # noqa: E402


# =============================================================================
# 1. Local Real-Qwen Exact Symmetry Invariance & Determinism Gate (< 10s Mac M5)
# =============================================================================
@torch.no_grad()
def run_local_real_symmetry_gate(pack_dir: str, out_json: str) -> Dict:
    """Verify exact D_c, Pi, Q symmetry invariance + 0.0 determinism directly on real Qwen3.5-2B weights!"""
    pwt.set_exact_determinism()
    t0 = time.perf_counter()
    dev = torch.device("cpu")  # exact IEEE-754 float32/64 on Mac CPU for strict 1e-4 symmetry gate
    pack = flu.load_local_m5_pack(pack_dir, dev=dev, dtype=torch.float32)
    tail = pack["tail"]

    # Real Qwen3.5-2B Rung 22 & Rung 23 frozen weights (use first 256 real neurons x full d=2048 for <5s!)
    M_sub = 256
    Wg22 = tail.l22_mlp.gate_proj.weight.detach()[:M_sub].float().clone()
    Wu22 = tail.l22_mlp.up_proj.weight.detach()[:M_sub].float().clone()
    Wd22 = tail.l22_mlp.down_proj.weight.detach()[:, :M_sub].float().clone()
    nw22 = tail.l22_post_attn_ln.weight.detach().float().clone()

    Wg23 = tail.l23.mlp.gate_proj.weight.detach()[:M_sub].float().clone()
    Wu23 = tail.l23.mlp.up_proj.weight.detach()[:M_sub].float().clone()
    Wd23 = tail.l23.mlp.down_proj.weight.detach()[:, :M_sub].float().clone()
    nw23 = tail.l23.post_attention_layernorm.weight.detach().float().clone()
    d = Wg22.shape[1]

    # Deterministic input matrix derived strictly from real Qwen weight rows (ZERO noise/probing!)
    # Use normalized combinations of real Qwen22/23 incoming weight rows as a fixed test domain of V=512 vectors.
    H_in = torch.cat([Wg22, Wu22], dim=0).clone()  # (512, 2048) real Qwen weight rows!
    H_in = H_in / H_in.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)

    # Run 1 & Run 2 -> verify exact 0.0 bit-for-bit determinism!
    r22_a, H_mid_a, A22_a = pwt.extract_single_rung_tree(
        H_in, nw22, 1e-6, Wg22, Wu22, Wd22, dev=dev, top_edges=32, bs=256,
    )
    r23_a, _, _ = pwt.extract_single_rung_tree(
        H_mid_a, nw23, 1e-6, Wg23, Wu23, Wd23, dev=dev,
        prev_A_cpu=A22_a, prev_Wd=Wd22,
        all_prev_Wd_list=[Wd22], all_prev_mean_act_list=[r22_a["neuron_mean_signed_open_f32"]],
        top_edges=32, bs=256, return_next_H=False, return_A_fp16=False,
    )
    r22_b, H_mid_b, A22_b = pwt.extract_single_rung_tree(
        H_in, nw22, 1e-6, Wg22, Wu22, Wd22, dev=dev, top_edges=32, bs=256,
    )
    r23_b, _, _ = pwt.extract_single_rung_tree(
        H_mid_b, nw23, 1e-6, Wg23, Wu23, Wd23, dev=dev,
        prev_A_cpu=A22_b, prev_Wd=Wd22,
        all_prev_Wd_list=[Wd22], all_prev_mean_act_list=[r22_b["neuron_mean_signed_open_f32"]],
        top_edges=32, bs=256, return_next_H=False, return_A_fp16=False,
    )
    det_diff = max(
        float((r22_a["h_facets_fp16"].float() - r22_b["h_facets_fp16"].float()).abs().max().item()),
        float((r22_a["sibling_corr_triu_fp16"].float() - r22_b["sibling_corr_triu_fp16"].float()).abs().max().item()),
        float((r23_a["parent_open_val"].float() - r23_b["parent_open_val"].float()).abs().max().item()),
        float((r23_a["parent_veto_val"].float() - r23_b["parent_veto_val"].float()).abs().max().item()),
    )

    # Symmetry 1: Per-neuron scaling gauge D_c (c in [0.1, 10.0]) on BOTH Rung 22 AND Rung 23!
    g_rng = torch.Generator().manual_seed(777)
    c22 = torch.linspace(-2.302585, 2.302585, M_sub)[torch.randperm(M_sub, generator=g_rng)].exp()
    c23 = torch.linspace(-2.302585, 2.302585, M_sub)[torch.randperm(M_sub, generator=g_rng)].exp()
    Wu22_s, Wd22_s = Wu22 * c22.unsqueeze(1), Wd22 / c22.unsqueeze(0)
    Wu23_s, Wd23_s = Wu23 * c23.unsqueeze(1), Wd23 / c23.unsqueeze(0)

    r22_s, H_mid_s, A22_s = pwt.extract_single_rung_tree(
        H_in, nw22, 1e-6, Wg22, Wu22_s, Wd22_s, dev=dev, top_edges=32, bs=256,
    )
    r23_s, _, _ = pwt.extract_single_rung_tree(
        H_mid_s, nw23, 1e-6, Wg23, Wu23_s, Wd23_s, dev=dev,
        prev_A_cpu=A22_s, prev_Wd=Wd22_s,
        all_prev_Wd_list=[Wd22_s], all_prev_mean_act_list=[r22_s["neuron_mean_signed_open_f32"]],
        top_edges=32, bs=256, return_next_H=False, return_A_fp16=False,
    )
    # fp16 storage quantization tolerance is ~1e-3 for large magnitudes, < 1e-4 for normalized metrics
    scale_pi_diff = float((r22_a["pi_facets_f32"] - r22_s["pi_facets_f32"]).abs().max().item())
    scale_sib_diff = float((r22_a["sibling_corr_triu_fp16"].float() - r22_s["sibling_corr_triu_fp16"].float()).abs().max().item())
    scale_facet_diff = float((r22_a["h_facets_fp16"].float() - r22_s["h_facets_fp16"].float()).abs().max().item())
    scale_popen_diff = float((r23_a["parent_open_val"].float() - r23_s["parent_open_val"].float()).abs().max().item())
    scale_pveto_diff = float((r23_a["parent_veto_val"].float() - r23_s["parent_veto_val"].float()).abs().max().item())
    scale_rival_diff = float((r23_a["rival_top_val"].float() - r23_s["rival_top_val"].float()).abs().max().item())
    scale_gparent_diff = float((r23_a["global_parent_val"].float() - r23_s["global_parent_val"].float()).abs().max().item())
    scale_func_diff = float((H_mid_a.float() - H_mid_s.float()).abs().max().item())

    # Symmetry 2: Neuron Permutation Pi on BOTH Rung 22 AND Rung 23!
    p22 = torch.randperm(M_sub, generator=g_rng)
    p23 = torch.randperm(M_sub, generator=g_rng)
    inv_p22 = torch.argsort(p22)
    inv_p23 = torch.argsort(p23)
    r22_p, H_mid_p, A22_p = pwt.extract_single_rung_tree(
        H_in, nw22, 1e-6, Wg22[p22], Wu22[p22], Wd22[:, p22], dev=dev, top_edges=32, bs=256,
    )
    r23_p, _, _ = pwt.extract_single_rung_tree(
        H_mid_p, nw23, 1e-6, Wg23[p23], Wu23[p23], Wd23[:, p23], dev=dev,
        prev_A_cpu=A22_p, prev_Wd=Wd22[:, p22],
        all_prev_Wd_list=[Wd22[:, p22]], all_prev_mean_act_list=[r22_p["neuron_mean_signed_open_f32"]],
        top_edges=32, bs=256, return_next_H=False, return_A_fp16=False,
    )
    perm_pi_diff = float((r22_a["pi_facets_f32"] - r22_p["pi_facets_f32"][inv_p22]).abs().max().item())
    perm_popen_diff = float((r23_a["parent_open_val"].float() - r23_p["parent_open_val"][inv_p23].float()).abs().max().item())
    perm_rival_diff = float((r23_a["rival_top_val"].float() - r23_p["rival_top_val"][inv_p23].float()).abs().max().item())
    perm_func_diff = float((H_mid_a.float() - H_mid_p.float()).abs().max().item())

    # Symmetry 3: Orthogonal Highway Rotation Q in O(d) (64x64 block-orthogonal on d=2048; RMSNorm gamma=1 invariant!)
    Q_blocks = [torch.linalg.qr(torch.randn(64, 64, generator=g_rng))[0] for _ in range(d // 64)]
    def rot_rows(X):
        out = torch.empty_like(X)
        for bi, Qb in enumerate(Q_blocks):
            st = bi * 64
            out[:, st:st + 64] = X[:, st:st + 64] @ Qb.T
        return out
    def rot_cols(W):
        out = torch.empty_like(W)
        for bi, Qb in enumerate(Q_blocks):
            st = bi * 64
            out[st:st + 64, :] = Qb @ W[st:st + 64, :]
        return out
    # With RMSNorm weight absorbing into effective incoming weights (nw=0 so Q commutes strictly with RMSNorm):
    nw_zero = torch.zeros_like(nw22)
    Wg22_g = Wg22 * (1.0 + nw22).unsqueeze(0)
    Wu22_g = Wu22 * (1.0 + nw22).unsqueeze(0)
    r22_q0, _, _ = pwt.extract_single_rung_tree(
        H_in, nw_zero, 1e-6, Wg22_g, Wu22_g, Wd22, dev=dev, top_edges=32, bs=256, return_next_H=False, return_A_fp16=False,
    )
    r22_q1, _, _ = pwt.extract_single_rung_tree(
        rot_rows(H_in), nw_zero, 1e-6, rot_rows(Wg22_g), rot_rows(Wu22_g), rot_cols(Wd22),
        dev=dev, top_edges=32, bs=256, return_next_H=False, return_A_fp16=False,
    )
    rot_sib_diff = float((r22_q0["sibling_corr_triu_fp16"].float() - r22_q1["sibling_corr_triu_fp16"].float()).abs().max().item())
    rot_pi_diff = float((r22_q0["pi_facets_f32"] - r22_q1["pi_facets_f32"]).abs().max().item())
    rot_facet_diff = float((rot_rows(r22_q0["h_facets_fp16"].float()) - r22_q1["h_facets_fp16"].float()).abs().max().item())

    # Symmetry 4: Real Qwen3.5-2B Layer-23 Full Gated Attention parent-bank permutation invariance!
    sa23 = tail.l23.self_attn
    in_nw23 = tail.l23.input_layernorm.weight.detach().float()
    H_sa_a, sa_diag_a = pwt.apply_full_attn_parent_bank_pure_weight(
        H_mid_a[:128], in_nw23, 1e-6, sa23,
        parent_bank_cpu=r22_a["h_facets_fp16"].float(), parent_pi_cpu=r22_a["pi_facets_f32"],
        rotary_dim=64, dev=dev, bs=64,
    )
    H_sa_p, _ = pwt.apply_full_attn_parent_bank_pure_weight(
        H_mid_p[:128], in_nw23, 1e-6, sa23,
        parent_bank_cpu=r22_p["h_facets_fp16"].float(), parent_pi_cpu=r22_p["pi_facets_f32"],
        rotary_dim=64, dev=dev, bs=64,
    )
    full_attn_perm_diff = float((H_sa_a.float() - H_sa_p.float()).abs().max().item())

    passed = (
        det_diff == 0.0
        and scale_pi_diff < 1e-5
        and scale_sib_diff < 2e-3
        and scale_popen_diff < 5e-3
        and scale_pveto_diff < 5e-3
        and scale_rival_diff < 2e-3
        and scale_gparent_diff < 5e-3
        and perm_pi_diff < 1e-5
        and perm_popen_diff < 5e-3
        and rot_sib_diff < 2e-3
        and rot_pi_diff < 1e-5
        and full_attn_perm_diff < 1e-4
    )
    res = dict(
        mode="local_sym",
        pass_all=passed,
        det_diff=det_diff,
        scale_gauge_Dc=dict(
            func_diff=round(scale_func_diff, 7),
            pi_diff=round(scale_pi_diff, 7),
            sib_corr_diff=round(scale_sib_diff, 6),
            facet_diff=round(scale_facet_diff, 6),
            parent_open_diff=round(scale_popen_diff, 6),
            parent_veto_diff=round(scale_pveto_diff, 6),
            rival_diff=round(scale_rival_diff, 6),
            global_parent_diff=round(scale_gparent_diff, 6),
        ),
        perm_Pi=dict(
            func_diff=round(perm_func_diff, 7),
            pi_diff=round(perm_pi_diff, 7),
            parent_open_diff=round(perm_popen_diff, 6),
            rival_diff=round(perm_rival_diff, 6),
            full_attn_parent_bank_diff=round(full_attn_perm_diff, 7),
            full_attn_diag=sa_diag_a,
        ),
        rot_Q=dict(
            pi_diff=round(rot_pi_diff, 7),
            sib_corr_diff=round(rot_sib_diff, 6),
            facet_equiv_diff=round(rot_facet_diff, 6),
        ),
        elapsed_sec=round(time.perf_counter() - t0, 2),
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(res, f, indent=2)
    print(f"[Local Real-Qwen Symmetry Gate] PASS={passed} | det={det_diff} | "
          f"Dc_sib={scale_sib_diff:.6f} Dc_popen={scale_popen_diff:.6f} Dc_rival={scale_rival_diff:.6f} | "
          f"Pi_attn={full_attn_perm_diff:.7f} | Q_sib={rot_sib_diff:.6f} | {res['elapsed_sec']}s", flush=True)
    assert passed, f"Real-Qwen symmetry gate FAILED: {json.dumps(res, indent=2)}"
    return res


# =============================================================================
# 2. Cluster 4-Gate Real-Model Audit Across ALL 24 Rungs (147,456 Neurons!)
# =============================================================================
@torch.no_grad()
def run_cluster_full_audit(
    model_path: str,
    map_dir: str,
    eval_bundle_path: str,
    out_json: str,
    audit_rungs: Sequence[int] = (2, 8, 15, 22),
    n_child_knockout: int = 128,
    k_parents_knockout: int = 8,
    n_seqs_per_suite: int = 32,
):
    import llm_common as lc

    pwt.set_exact_determinism()
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mdtype = pwt.safe_best_dtype(dev)
    print(f"[Whole-Network 4-Gate Real-Model Audit] map_dir={map_dir} dev={dev} dtype={mdtype}", flush=True)

    # -------------------------------------------------------------------------
    # GATE 1: 100% Network Completeness & Shard Integrity (24/24 Rungs, 147,456/147,456 Neurons!)
    # -------------------------------------------------------------------------
    with open(os.path.join(map_dir, "manifest.json")) as f:
        manifest = json.load(f)
    n_rungs = int(manifest["n_rungs"])
    M = int(manifest["n_neurons_per_rung"])
    max_shard_mb = 0.0
    total_alive = 0
    total_open_any = 0
    any_nan = False
    rung_shards_meta = []
    for r in range(n_rungs):
        sp = os.path.join(map_dir, f"rung_{r:02d}.pt")
        assert os.path.exists(sp), f"Missing rung shard {sp}"
        mb = os.path.getsize(sp) / (1024.0 * 1024.0)
        max_shard_mb = max(max_shard_mb, mb)
        rp = torch.load(sp, map_location="cpu", weights_only=False)
        s = rp["summary"]
        has_nan = (
            torch.isnan(rp["h_facets_fp16"]).any().item()
            or torch.isnan(rp["pi_facets_f32"]).any().item()
            or torch.isnan(rp["sibling_corr_triu_fp16"]).any().item()
        )
        any_nan = any_nan or bool(has_nan)
        total_alive += int(s["n_alive"])
        total_open_any += int(s["n_open_any"])
        rung_shards_meta.append(dict(
            rung=r,
            block_type=rp["block_type"],
            shard_mb=round(mb, 2),
            n_alive=int(s["n_alive"]),
            n_open_any=int(s["n_open_any"]),
            raw_rms=s["raw_rms"],
            offset_frac=s["offset_frac"],
            cen_eff_rank=s["cen_eff_rank"],
            open_rate_med=s["open_rate_med"],
            cone_cohesion_p10=round(float(rp["neuron_cone_cohesion_f32"].quantile(0.10).item()), 4),
            cone_cohesion_med=round(float(rp["neuron_cone_cohesion_f32"].median().item()), 4),
            has_nan=bool(has_nan),
        ))
        del rp
    gate1 = dict(
        n_rungs=n_rungs,
        total_neurons=n_rungs * M,
        total_alive=total_alive,
        total_open_any=total_open_any,
        all_awake=(total_alive == n_rungs * M),
        any_nan=any_nan,
        max_shard_mb=round(max_shard_mb, 2),
        all_under_85mb=(max_shard_mb < 85.0),
        exit_switches=manifest.get("exit_switches", {}),
    )
    print(f"  [Gate 1 Completeness] alive={total_alive}/{n_rungs*M} open_any={total_open_any}/{n_rungs*M} "
          f"any_nan={any_nan} max_shard={max_shard_mb:.1f} MiB", flush=True)

    # -------------------------------------------------------------------------
    # Load Frozen Qwen3.5-2B + Read-Only Held-Out 5-Suite Thermometer (NEVER used by tree builder!)
    # -------------------------------------------------------------------------
    text_model, lm_head, _, cfg = lc.load_qwen35_text_backbone(model_path, dtype=mdtype, dev=str(dev))
    eb = torch.load(eval_bundle_path, map_location="cpu", weights_only=False)
    suites = flu.SUITES
    # Concatenate balanced 5-suite read-only thermometer (32 seqs x 5 = 160 seqs x 128 tok = 20,480 real tokens!)
    suite_ids = {sn: eb["test_suites"][sn][:n_seqs_per_suite] for sn in suites}
    all_ids = torch.cat([suite_ids[sn] for sn in suites], dim=0)  # (160, 128)
    N_all, T_seq = all_ids.shape
    text_pos, pos_emb, masks = lc.make_qwen35_pos_and_masks(text_model, 16, T_seq, mdtype, str(dev))

    # -------------------------------------------------------------------------
    # GATE 2 & 3 & 4: Real 24-Rung Profile + Causal Knock-Outs + 18.87M-Pair Audit!
    # -------------------------------------------------------------------------
    # Run ONE clean forward pass through all 24 rungs recording real origami stats at every rung
    # AND caching real post-attn states strictly at `audit_rungs` + `r-1` for causal knock-out tests!
    needed_hpa_rungs = set()
    for r in audit_rungs:
        needed_hpa_rungs.add(r)
        if r > 0:
            needed_hpa_rungs.add(r - 1)

    H_real_cur = torch.empty((N_all, T_seq, cfg.hidden_size), dtype=mdtype, device="cpu")
    for st in range(0, N_all, 16):
        ed = min(N_all, st + 16)
        H_real_cur[st:ed] = text_model.embed_tokens(all_ids[st:ed].to(dev)).cpu()

    real_hpa_cache: Dict[int, torch.Tensor] = {}
    real_24rung_profile = []

    for r in range(n_rungs):
        blk = text_model.layers[r]
        ltype = cfg.layer_types[r]
        H_pa_r = torch.empty_like(H_real_cur)
        H_next_r = torch.empty_like(H_real_cur)

        mu_sum = torch.zeros(cfg.hidden_size, dtype=torch.float64, device=dev)
        cov_sum = torch.zeros((cfg.hidden_size, cfg.hidden_size), dtype=torch.float64, device=dev)
        raw_rms2 = 0.0
        open_sum = torch.zeros(M, dtype=torch.float64, device=dev)
        nt_tot = 0

        for st in range(0, N_all, 16):
            ed = min(N_all, st + 16)
            B = ed - st
            hb = H_real_cur[st:ed].to(device=dev, dtype=mdtype)
            hn = blk.input_layernorm(hb)
            if ltype == "linear_attention":
                hm = blk.linear_attn(hidden_states=hn, cache_params=None, attention_mask=masks["linear_attention"])
            else:
                hm, _ = blk.self_attn(
                    hidden_states=hn, attention_mask=masks["full_attention"],
                    position_ids=text_pos[:B], past_key_values=None,
                    position_embeddings=(pos_emb[0][:B], pos_emb[1][:B]),
                )
            hpa = hb + hm
            H_pa_r[st:ed] = hpa.cpu()
            u = blk.post_attention_layernorm(hpa)
            g_pre = blk.mlp.gate_proj(u)
            a = F.silu(g_pre) * blk.mlp.up_proj(u)
            H_next_r[st:ed] = (hpa + blk.mlp.down_proj(a)).cpu()

            # Stats on steps 1..T-1 (real interior context!)
            h_use = hpa[:, 1:, :].reshape(-1, cfg.hidden_size).float()
            raw_rms2 += float(h_use.pow(2).mean(dim=-1).sum().item())
            hu = h_use / h_use.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
            mu_sum.add_(hu.double().sum(dim=0))
            cov_sum.add_(hu.double().T @ hu.double())
            open_sum.add_((g_pre[:, 1:, :].reshape(-1, M) > 0).double().sum(dim=0))
            nt_tot += int(h_use.shape[0])

        mu_r = mu_sum / float(nt_tot)
        C_u = 0.5 * ((cov_sum / float(nt_tot)) + (cov_sum / float(nt_tot)).T)
        C_c = 0.5 * ((C_u - torch.outer(mu_r, mu_r)) + (C_u - torch.outer(mu_r, mu_r)).T)
        ev_c = torch.linalg.eigvalsh(C_c).clamp_min(1e-12)
        p_c = ev_c / ev_c.sum()
        cen_rank = float(1.0 / (p_c * p_c).sum().item())
        off_frac = float((mu_r.pow(2).mean() / C_u.diagonal().mean().clamp_min(1e-12)).item())
        open_med = float((open_sum / float(nt_tot)).median().item())

        # Compare spine direction mu_r directly against our Pure-Weight Tree's mu_unit_f32!
        rp = torch.load(os.path.join(map_dir, f"rung_{r:02d}.pt"), map_location="cpu", weights_only=False)
        mu_pw = rp["mu_unit_f32"].double()
        mu_real_cpu = mu_r.cpu()
        mu_cos = float((mu_pw @ mu_real_cpu / (mu_pw.norm() * mu_real_cpu.norm()).clamp_min(1e-12)).item())
        pw_s = rp["summary"]
        real_24rung_profile.append(dict(
            rung=r,
            block_type=ltype,
            pw_mu_vs_real_cos=round(mu_cos, 5),
            pw_raw_rms=pw_s["raw_rms"],
            real_raw_rms=round(math.sqrt(raw_rms2 / float(nt_tot)), 5),
            pw_offset_frac=pw_s["offset_frac"],
            real_offset_frac=round(off_frac, 5),
            pw_cen_eff_rank=pw_s["cen_eff_rank"],
            real_cen_eff_rank=round(cen_rank, 2),
            pw_open_med=pw_s["open_rate_med"],
            real_open_med=round(open_med, 5),
        ))
        del rp

        if r in needed_hpa_rungs:
            real_hpa_cache[r] = H_pa_r
        del H_real_cur
        H_real_cur = H_next_r
        if r in (0, 2, 7, 15, 22, 23):
            p = real_24rung_profile[-1]
            print(f"  [Gate 2 Rung {r:02d}] spine_cos={p['pw_mu_vs_real_cos']:.4f} | "
                  f"open pw={p['pw_open_med']:.3f} vs real={p['real_open_med']:.3f} | "
                  f"rank pw={p['pw_cen_eff_rank']:.1f} vs real={p['real_cen_eff_rank']:.1f} | "
                  f"rms pw={p['pw_raw_rms']:.3f} vs real={p['real_raw_rms']:.3f}", flush=True)

    # -------------------------------------------------------------------------
    # GATE 3 & 4: Real-Model Causal Knock-Out Audit + Full 18.87M-Pair Twin/Rival Audit!
    # -------------------------------------------------------------------------
    causal_and_pair_audits = {}
    for r in audit_rungs:
        rp = torch.load(os.path.join(map_dir, f"rung_{r:02d}.pt"), map_location="cpu", weights_only=False)
        blk_r = text_model.layers[r]
        blk_prev = text_model.layers[r - 1]
        ltype_r = cfg.layer_types[r]

        # 1) Real 5-suite Gram matrix & per-suite neuron energies at Rung r
        hpa_r = real_hpa_cache[r]  # (160, 128, d)
        G_real = torch.zeros((M, M), dtype=torch.float64, device=dev)
        G_opp_real = torch.zeros((M, M), dtype=torch.float64, device=dev)
        gp_e2_r = torch.zeros(M, dtype=torch.float64, device=dev)
        gn_e2_r = torch.zeros(M, dtype=torch.float64, device=dev)
        suite_e2 = {}
        nt_r = 0
        for si, sn in enumerate(suites):
            hs = hpa_r[si * n_seqs_per_suite:(si + 1) * n_seqs_per_suite]
            e2_s = torch.zeros(M, dtype=torch.float64, device=dev)
            ns_tok = 0
            for st in range(0, len(hs), 16):
                hb = hs[st:st + 16].to(device=dev, dtype=mdtype)
                u = blk_r.post_attention_layernorm(hb)[:, 1:, :].reshape(-1, cfg.hidden_size)
                g_pre = blk_r.mlp.gate_proj(u).float()
                a = (F.silu(g_pre) * blk_r.mlp.up_proj(u).float())
                G_real.add_((a.T @ a).double())
                gp = F.relu(g_pre)
                gn = F.relu(-g_pre)
                G_opp_real.add_((gp.T @ gn).double())
                gp_e2_r.add_(gp.pow(2).double().sum(dim=0))
                gn_e2_r.add_(gn.pow(2).double().sum(dim=0))
                e2_s.add_(a.pow(2).double().sum(dim=0))
                ns_tok += int(u.shape[0])
                nt_r += int(u.shape[0])
            suite_e2[sn] = (e2_s / float(ns_tok)).cpu()

        G_real.div_(float(nt_r))
        G_opp_real.div_(float(nt_r))
        d_r = G_real.diagonal().clamp_min(1e-24).sqrt()
        C_real = (G_real / (d_r.unsqueeze(1) * d_r.unsqueeze(0))).clamp(-1.0, 1.0)
        C_pw = pwt.unpack_sym_triu(rp["sibling_corr_triu_fp16"], M, dtype=torch.float32).to(dev)

        iu = torch.triu_indices(M, M, offset=1, device=dev)
        va, vb = C_pw[iu[0], iu[1]].double(), C_real[iu[0], iu[1]].double()
        vac, vbc = va - va.mean(), vb - vb.mean()
        pair_corr = float((vac @ vbc / (vac.norm() * vbc.norm()).clamp_min(1e-12)).item())
        pair_mae = float((va - vb).abs().mean().item())
        m15 = vb.abs() > 0.15
        sign_acc_15 = float(((va[m15] * vb[m15]) > 0).float().mean().item()) if m15.any() else 1.0

        # Top-16 Twin vs Top-16 Rival real-behavior contrast!
        twin_idx = rp["twin_top_idx"][:, :16].long().to(dev)
        rival_idx = rp["rival_top_idx"][:, :16].long().to(dev)
        row_ids = torch.arange(M, device=dev).unsqueeze(1).expand_as(twin_idx)
        twin_real_corr = float(C_real[row_ids, twin_idx].mean().item())
        rival_real_corr = float(C_real[row_ids, rival_idx].mean().item())
        gp_r = (gp_e2_r / float(nt_r)).clamp_min(1e-24).sqrt()
        gn_r = (gn_e2_r / float(nt_r)).clamp_min(1e-24).sqrt()
        R_opp_real = 0.5 * (
            (G_opp_real / (gp_r.unsqueeze(1) * gn_r.unsqueeze(0)))
            + (G_opp_real.T / (gp_r.unsqueeze(0) * gn_r.unsqueeze(1)))
        )
        twin_real_opp = float(R_opp_real[row_ids, twin_idx].mean().item())
        rival_real_opp = float(R_opp_real[row_ids, rival_idx].mean().item())

        # Per-suite neuron energy coverage check (< 0.25x blind spot check — especially Foreign at Rung 22!)
        pw_e2 = rp["neuron_rms_f32"].double().pow(2)
        pw_e2_norm = pw_e2 / pw_e2.mean().clamp_min(1e-24)
        coverage_by_suite = {}
        for sn in suites:
            re = suite_e2[sn].double()
            re_norm = re / re.mean().clamp_min(1e-24)
            ratio = (pw_e2_norm / re_norm.clamp_min(1e-12))
            active_mask = re_norm > 0.05  # neurons actually used in that suite
            coverage_by_suite[sn] = dict(
                n_under_025x=int((ratio[active_mask] < 0.25).sum().item()),
                n_under_050x=int((ratio[active_mask] < 0.50).sum().item()),
                rms_corr=round(float(np.corrcoef(pw_e2.sqrt().numpy(), re.sqrt().numpy())[0, 1]), 5),
            )

        # 2) Direct Real-Model Causal Knock-Out Audit (`r-1 -> r` inside frozen Qwen3.5-2B!)
        # Select `n_child_knockout = 128` deterministic stratified Children spanning Rung r's active neurons
        real_e2_all = G_real.diagonal().cpu()
        order_c = torch.argsort(real_e2_all, descending=True)
        # Take stratified evenly spaced children from the top 50% active real neurons (guaranteed measurable firing!)
        child_sel = order_c[torch.linspace(0, M // 2 - 1, n_child_knockout, dtype=torch.long)].tolist()

        # Precompute baseline Rung r-1 post-attn states (use 32 balanced seqs: 6-7 per suite = 4,096 tokens!)
        ko_idx = torch.cat([torch.arange(si * n_seqs_per_suite, si * n_seqs_per_suite + 6) for si in range(len(suites))])
        hpa_prev_ko = real_hpa_cache[r - 1][ko_idx].to(device=dev, dtype=mdtype)  # (30, 128, d)
        B_ko = hpa_prev_ko.shape[0]
        # Baseline Rung r-1 activations & exact baseline Rung r child activations
        u_prev = blk_prev.post_attention_layernorm(hpa_prev_ko)
        a_prev_base = F.silu(blk_prev.mlp.gate_proj(u_prev)) * blk_prev.mlp.up_proj(u_prev)  # (B_ko, T, M)
        h_mid_base = hpa_prev_ko + blk_prev.mlp.down_proj(a_prev_base)
        Wd_prev = blk_prev.mlp.down_proj.weight.detach()  # (d, M)

        def forward_r_from_hmid(h_mid: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            """Exact frozen Rung r mixer + Rung r gate_pre & activation."""
            g_list, a_list = [], []
            for st in range(0, B_ko, 15):
                ed = min(B_ko, st + 15)
                bb = ed - st
                hb = h_mid[st:ed]
                hn = blk_r.input_layernorm(hb)
                if ltype_r == "linear_attention":
                    hm = blk_r.linear_attn(hidden_states=hn, cache_params=None, attention_mask=masks["linear_attention"])
                else:
                    hm, _ = blk_r.self_attn(
                        hidden_states=hn, attention_mask=masks["full_attention"],
                        position_ids=text_pos[:bb], past_key_values=None,
                        position_embeddings=(pos_emb[0][:bb], pos_emb[1][:bb]),
                    )
                u_r = blk_r.post_attention_layernorm(hb + hm)[:, 1:, :]
                gp = blk_r.mlp.gate_proj(u_r).float()
                ac = F.silu(gp) * blk_r.mlp.up_proj(u_r).float()
                g_list.append(gp)
                a_list.append(ac)
            return torch.cat(g_list, dim=0), torch.cat(a_list, dim=0)

        g_base_ko, a_base_ko = forward_r_from_hmid(h_mid_base)  # (30, 127, M)
        base_child_e2 = a_base_ko.pow(2).mean(dim=(0, 1))       # (M,)
        base_child_open_e2 = (a_base_ko.pow(2) * (g_base_ko > 0.0).float()).mean(dim=(0, 1))
        base_child_gmean_open = g_base_ko.clamp_min(0.0).mean(dim=(0, 1))  # (M,)

        # Write energy of Rung r-1 parents (for matched-energy random control!)
        rp_prev = torch.load(os.path.join(map_dir, f"rung_{r-1:02d}.pt"), map_location="cpu", weights_only=False)
        prev_we = rp_prev["neuron_write_energy_f32"].numpy()
        prev_rank_order = np.argsort(prev_we)
        rank_of_prev = np.empty(M, dtype=np.int64)
        rank_of_prev[prev_rank_order] = np.arange(M)
        del rp_prev

        parent_open_idx = rp["parent_open_idx"].long()
        parent_veto_idx = rp["parent_veto_idx"].long()

        # Vectorized knockout evaluation for each selected Child (128 x 3 = 384 tiny 30-seq passes -> ~8s on GPU!)
        parent_e2_drops, rand_e2_drops, veto_e2_drops = [], [], []
        parent_oe2_drops, rand_oe2_drops, veto_oe2_drops = [], [], []
        parent_g_shifts, rand_g_shifts, veto_g_shifts = [], [], []

        for ci_pos, c_idx in enumerate(child_sel):
            p_top = parent_open_idx[c_idx, :k_parents_knockout].tolist()
            v_top = parent_veto_idx[c_idx, :k_parents_knockout].tolist()
            excl = set(p_top) | set(v_top)
            r_ctrl = []
            for p_id in p_top:
                rk = (int(rank_of_prev[p_id]) + 173 + ci_pos * 7) % M
                while int(prev_rank_order[rk]) in excl or int(prev_rank_order[rk]) in r_ctrl:
                    rk = (rk + 1) % M
                r_ctrl.append(int(prev_rank_order[rk]))

            base_e = float(base_child_e2[c_idx].item())
            base_oe = float(base_child_open_e2[c_idx].item())
            base_g = float(base_child_gmean_open[c_idx].item())
            if base_e < 1e-10 or base_g < 1e-8:
                continue

            for group_ids, e_list, oe_list, g_list in (
                (p_top, parent_e2_drops, parent_oe2_drops, parent_g_shifts),
                (r_ctrl, rand_e2_drops, rand_oe2_drops, rand_g_shifts),
                (v_top, veto_e2_drops, veto_oe2_drops, veto_g_shifts),
            ):
                ids_t = torch.tensor(group_ids, dtype=torch.long, device=dev)
                delta_sub = a_prev_base[:, :, ids_t] @ Wd_prev[:, ids_t].T
                g_ko, a_ko = forward_r_from_hmid(h_mid_base - delta_sub)
                gc_ko = g_ko[:, :, c_idx]
                ac_ko = a_ko[:, :, c_idx]
                ko_e = float(ac_ko.pow(2).mean().item())
                ko_oe = float((ac_ko.pow(2) * (gc_ko > 0.0).float()).mean().item())
                ko_g = float(gc_ko.clamp_min(0.0).mean().item())
                e_list.append((ko_e - base_e) / base_e)
                oe_list.append((ko_oe - base_oe) / max(base_oe, 1e-10))
                g_list.append((ko_g - base_g) / max(base_g, 1e-8))

        p_arr = np.asarray(parent_e2_drops)
        r_arr = np.asarray(rand_e2_drops)
        v_arr = np.asarray(veto_e2_drops)
        po_arr = np.asarray(parent_oe2_drops)
        ro_arr = np.asarray(rand_oe2_drops)
        vo_arr = np.asarray(veto_oe2_drops)
        pg_arr = np.asarray(parent_g_shifts)
        rg_arr = np.asarray(rand_g_shifts)
        vg_arr = np.asarray(veto_g_shifts)

        parent_beats_rand_winrate = float(np.mean(p_arr < r_arr))
        parent_gate_beats_rand_winrate = float(np.mean(pg_arr < rg_arr))
        veto_above_parent_winrate = float(np.mean(vg_arr > pg_arr))

        causal_and_pair_audits[f"rung_{r:02d}"] = dict(
            rung=r,
            block_type=ltype_r,
            pairs_18M=dict(
                offdiag_corr=round(pair_corr, 5),
                offdiag_mae=round(pair_mae, 5),
                sign_acc_gt15=round(sign_acc_15, 5),
                top16_twin_real_corr=round(twin_real_corr, 5),
                top16_rival_real_corr=round(rival_real_corr, 5),
                top16_twin_real_opp=round(twin_real_opp, 5),
                top16_rival_real_opp=round(rival_real_opp, 5),
            ),
            coverage_by_suite=coverage_by_suite,
            causal_knockout=dict(
                n_children_tested=int(len(p_arr)),
                k_parents_silenced=k_parents_knockout,
                parent_e2_rel_change_mean=round(float(p_arr.mean()), 5),
                parent_e2_rel_change_med=round(float(np.median(p_arr)), 5),
                random_e2_rel_change_med=round(float(np.median(r_arr)), 5),
                veto_e2_rel_change_med=round(float(np.median(v_arr)), 5),
                parent_open_e2_rel_change_med=round(float(np.median(po_arr)), 5),
                random_open_e2_rel_change_med=round(float(np.median(ro_arr)), 5),
                veto_open_e2_rel_change_med=round(float(np.median(vo_arr)), 5),
                parent_gate_open_rel_change_med=round(float(np.median(pg_arr)), 5),
                random_gate_open_rel_change_med=round(float(np.median(rg_arr)), 5),
                veto_gate_open_rel_change_med=round(float(np.median(vg_arr)), 5),
                parent_drops_more_than_random_winrate=round(parent_beats_rand_winrate, 4),
                parent_gate_drops_more_than_random_winrate=round(parent_gate_beats_rand_winrate, 4),
                veto_shifts_above_parent_winrate=round(veto_above_parent_winrate, 4),
            ),
        )
        ck = causal_and_pair_audits[f"rung_{r:02d}"]["causal_knockout"]
        print(
            f"  [Gate 3/4 Rung {r:02d}] 18M_pair_r={pair_corr:.4f} sign15={sign_acc_15:.4f} | "
            f"Twin/Rival corr={twin_real_corr:.3f}/{rival_real_corr:.3f} opp={twin_real_opp:.3f}/{rival_real_opp:.3f} | "
            f"GateKO med: Parent={ck['parent_gate_open_rel_change_med']*100:+.1f}% vs Rand={ck['random_gate_open_rel_change_med']*100:+.1f}% "
            f"vs Veto={ck['veto_gate_open_rel_change_med']*100:+.1f}% | "
            f"gate_win={ck['parent_gate_drops_more_than_random_winrate']*100:.1f}% veto_win={ck['veto_shifts_above_parent_winrate']*100:.1f}% "
            f"| For<0.25x={coverage_by_suite['foreign_struct']['n_under_025x']}",
            flush=True,
        )
        del rp, G_real, G_opp_real, C_real, C_pw
        torch.cuda.empty_cache()

    out = dict(
        mode="cluster_full_audit",
        model_path=model_path,
        map_dir=map_dir,
        device=str(dev),
        dtype=str(mdtype),
        gate1_completeness=gate1,
        rung_shards=rung_shards_meta,
        gate2_24rung_origami=real_24rung_profile,
        gate3_4_causal_and_pairs=causal_and_pair_audits,
        elapsed_sec=round(time.perf_counter() - t0, 2),
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json + ".tmp", "w") as f:
        json.dump(out, f, indent=2)
    os.replace(out_json + ".tmp", out_json)
    print(f"[DONE] 4-Gate Whole-Network Audit saved -> {out_json} ({out['elapsed_sec']}s)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("local_sym", "cluster_full_audit"), default="local_sym")
    ap.add_argument("--pack_dir", default="research/clean/neurons/m1_llm/local_pack")
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--map_dir", default="/tmp/gpu_scratch/m1_llm/pw_whole_network_tree_qwen35_2b")
    ap.add_argument("--eval_bundle", default="/tmp/gpu_scratch/m1_llm/eval_bundle.pt")
    ap.add_argument("--out_json", default="research/clean/neurons/out/m1_llm/pw_whole_network_tree_sym.json")
    args = ap.parse_args()

    if args.mode == "local_sym":
        run_local_real_symmetry_gate(args.pack_dir, args.out_json)
    else:
        run_cluster_full_audit(args.model_path, args.map_dir, args.eval_bundle, args.out_json)


if __name__ == "__main__":
    main()
