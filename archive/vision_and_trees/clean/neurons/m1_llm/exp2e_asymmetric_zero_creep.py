"""Step 2B-3 First-Principles Asymmetric Zero-Creep Solver &
4-Part "Universal Structure Swallowed" Scorecard on Qwen3.5-2B (Layer 22).

Directly motivated by exact 248,320-word findings from `exp2d-c37p`:
  - `Dense_W0_r20` (Write-Only) ALREADY hits 58.15% All-4 / 62.14% All-5 / 78.12% Weird with only +0.52 pts creep!
  - Hard-truncating outgoing wires (`dW_down`) to `top-16` killed creep (-0.10 pts) but threw away -11 pts of
    distributed highway tail, forcing incoming doors to over-twist (146 takeovers).
  - Meanwhile in `Unconstrained_Full`, outgoing wires already agreed 0.55 across disjoint 512-seq halves,
    while unconstrained incoming doors (`dW_gate`, `dW_up`) were 74%-81% memorization noise (0.19 / 0.26)!

Tests 4 clean, genuinely distinct zero-creep mechanisms anchored on `Dense_W0_r20` across `512A, 512B, 1024`:
  1. `W0_ExactKL_Anchor`: Write-Only (`0.00%` kept-neuron drift!) refined via exact 248k word-picker slack.
  2. `Asym_FullOut_SparseIn_k32`: Full `Dense_W0_r20`-anchored outgoing wires + Sparse-Tree `top-32` incoming doors
     (64x fewer incoming-door dials; keeps 100% of distributed outgoing tail!).
  3. `Asym_FullOut_TrunkIn_r64`: Full `Dense_W0_r20`-anchored outgoing wires + Deterministic `rank-64` SVD incoming doors
     (32x fewer incoming-door dials; rock-solid weight-anchored incoming subspace!).
  4. `Natural_Energy_Anchor`: Full 2,048-lane Layer-22 repair with intrinsic scale-free quadratic anchor to
     `(Wg0, Wu0, Wd_W0r20)` — zero hard `top-k` truncation, smoothly damping noisy small-eigenvalue directions!

Computes the full 4-Part "Universal Structure Swallowed" Scorecard on the winner vs. `Unconstrained_Full`:
  1. `512 -> 1,024` doubling creep (all 5 suites, exact 248,320-word scoring)
  2. Split-half weight convergence (`cos(dW_512A, dW_512B)` for latch / message / outgoing)
  3. Check-1 Universal-Structure Meter (English-Prose-only training -> Unseen Code / Math / Foreign climb)
  4. % of Real-Mixed-Text (`DiagMixed_256`) and Converged Diverse-Text (`FreeCutLayer`) swallowed at 0 steps!
"""
import argparse
import copy
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fast_lab_utils as flu  # noqa: E402
import exp2b_wordpicker_autopsy as wp  # noqa: E402
import exp2d_directed_tree_zero_creep as e2d  # noqa: E402

SUITES = flu.SUITES


def solve_asymmetric_layer22(
    tail: flu.Qwen35Layer22Tail,
    W_lm: Optional[torch.Tensor],
    mlp_w0: nn.Module,
    h_pa_cpu: torch.Tensor,
    D: Sequence[int],
    K: Sequence[int],
    struct_pack: Dict[str, torch.Tensor],
    mode: str = "asym_sparse_in",  # "w0_exact_kl" | "asym_sparse_in" | "asym_trunk_in" | "natural_anchor"
    tree_k: int = 32,
    trunk_r: int = 64,
    anchor_in: float = 1e-2,       # intrinsic scale-free anchor (relative to ||W||^2 / nK -> KL units)
    anchor_out: float = 2e-3,
    objective: str = "exact_kl",   # "exact_kl" | "flat_l23"
    max_iter: int = 30,
    bs: int = 16,
    probe_teacher: Optional[dict] = None,
) -> Tuple[nn.Module, dict, Dict[str, torch.Tensor]]:
    torch.set_grad_enabled(True)
    ts = time.perf_counter()
    dev = tail.norm.weight.device
    mdtype = tail.norm.weight.dtype
    N, T, d = h_pa_cpu.shape
    nK, nD = len(K), len(D)
    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)

    with torch.no_grad():
        u22_list = []
        for i in range(0, N, 32):
            hb = h_pa_cpu[i:i + 32].to(device=dev, dtype=mdtype)
            u22_list.append(tail.l22_post_attn_ln(hb).cpu())
        u22_cpu = torch.cat(u22_list, dim=0)

        if probe_teacher is None:
            if objective == "exact_kl":
                assert W_lm is not None
                probe_teacher = wp.precompute_teacher_kl_for_hpa(tail, W_lm, h_pa_cpu, include_last_tok=True)
            else:
                hf_list = [tail.forward_from_post_attn(h_pa_cpu[i:i + 32].to(dev, mdtype)).cpu() for i in range(0, N, 32)]
                probe_teacher = dict(h_fin=torch.cat(hf_list, dim=0))

        h_fin_t_cpu = probe_teacher["h_fin"]
        neg_H_cpu = probe_teacher.get("neg_H_t", None)
        E_w_cpu = probe_teacher.get("E_w_t", None)

    tail_f = copy.deepcopy(tail).to(device=dev, dtype=torch.float32).eval()
    for p in tail_f.parameters():
        p.requires_grad_(False)

    # Anchor reference: original surviving incoming doors (Wg0, Wu0) and Dense_W0_r20 outgoing wires (Wd0)
    Wg0 = mlp_w0.gate_proj.weight[K_t].detach().float().clone()
    Wu0 = mlp_w0.up_proj.weight[K_t].detach().float().clone()
    Wd0 = mlp_w0.down_proj.weight[:, K_t].detach().float().clone()

    # Scale-free reference norms (mean squared entry of each surviving matrix -> ~O(1) dimensionless penalty!)
    wg_ms = max(float(Wg0.pow(2).mean().item()), 1e-8)
    wu_ms = max(float(Wu0.pow(2).mean().item()), 1e-8)
    wd_ms = max(float(Wd0.pow(2).mean().item()), 1e-8)

    Wg_D = struct_pack["Wg_D"]
    Wu_D = struct_pack["Wu_D"]
    kk_k = min(tree_k, struct_pack["nbr_K2D"].shape[1])
    nbr_K2D = struct_pack["nbr_K2D"][:, :kk_k]
    rr = min(trunk_r, struct_pack["V_gate"].shape[0])
    V_gate = struct_pack["V_gate"][:rr, :]
    V_up = struct_pack["V_up"][:rr, :]

    p_dWd = torch.zeros_like(Wd0, requires_grad=True)
    if mode == "w0_exact_kl":
        opt_params = [p_dWd]
    elif mode == "asym_sparse_in":
        p_ag = torch.zeros((nK, kk_k), dtype=torch.float32, device=dev, requires_grad=True)
        p_au = torch.zeros((nK, kk_k), dtype=torch.float32, device=dev, requires_grad=True)
        p_sg = torch.zeros((nK, 1), dtype=torch.float32, device=dev, requires_grad=True)
        p_su = torch.zeros((nK, 1), dtype=torch.float32, device=dev, requires_grad=True)
        opt_params = [p_dWd, p_ag, p_au, p_sg, p_su]
    elif mode == "asym_trunk_in":
        p_cg = torch.zeros((nK, rr), dtype=torch.float32, device=dev, requires_grad=True)
        p_cu = torch.zeros((nK, rr), dtype=torch.float32, device=dev, requires_grad=True)
        p_sg = torch.zeros((nK, 1), dtype=torch.float32, device=dev, requires_grad=True)
        p_su = torch.zeros((nK, 1), dtype=torch.float32, device=dev, requires_grad=True)
        opt_params = [p_dWd, p_cg, p_cu, p_sg, p_su]
    elif mode == "natural_anchor":
        p_dWg = torch.zeros_like(Wg0, requires_grad=True)
        p_dWu = torch.zeros_like(Wu0, requires_grad=True)
        opt_params = [p_dWd, p_dWg, p_dWu]
    else:
        raise ValueError(mode)

    n_free = sum(int(p.numel()) for p in opt_params)

    def build_deltas():
        if mode == "w0_exact_kl":
            z_g = torch.zeros_like(Wg0)
            z_u = torch.zeros_like(Wu0)
            return z_g, z_u, p_dWd
        elif mode == "asym_sparse_in":
            M_g = torch.zeros((nK, nD), dtype=torch.float32, device=dev).scatter(1, nbr_K2D, p_ag)
            M_u = torch.zeros((nK, nD), dtype=torch.float32, device=dev).scatter(1, nbr_K2D, p_au)
            return M_g @ Wg_D + p_sg * Wg0, M_u @ Wu_D + p_su * Wu0, p_dWd
        elif mode == "asym_trunk_in":
            return p_cg @ V_gate + p_sg * Wg0, p_cu @ V_up + p_su * Wu0, p_dWd
        else:
            return p_dWg, p_dWu, p_dWd

    def batch_loss(idx_slice, Wg_c, Wu_c, Wd_c):
        hb = h_pa_cpu[idx_slice].to(device=dev, dtype=torch.float32)
        ub = u22_cpu[idx_slice].to(device=dev, dtype=torch.float32)
        B = hb.shape[0]
        aK = F.silu(F.linear(ub, Wg_c)) * F.linear(ub, Wu_c)
        h22 = hb + F.linear(aK, Wd_c)
        cos, sin = tail_f.get_rope(T, dev, torch.float32)
        ys = tail_f.norm(tail_f.l23(h22, cos, sin)).float()
        if objective == "flat_l23":
            yt = h_fin_t_cpu[idx_slice].to(device=dev, dtype=torch.float32)
            return (ys - yt).pow(2).mean(dim=(1, 2)).sum()
        nh_b = neg_H_cpu[idx_slice].to(device=dev, dtype=torch.float32)
        ew_b = E_w_cpu[idx_slice].to(device=dev, dtype=torch.float32)
        ys_flat = ys.reshape(B * T, d)
        nh_flat = nh_b.reshape(B * T)
        ew_flat = ew_b.reshape(B * T, d)
        kl_sum = torch.zeros((), device=dev, dtype=torch.float32)
        tc = 512 if dev.type == "cuda" else 128
        for t0 in range(0, B * T, tc):
            t1 = min(B * T, t0 + tc)
            hc = ys_flat[t0:t1]
            zs = F.linear(hc.to(W_lm.dtype), W_lm).float()
            kl_c = nh_flat[t0:t1] + torch.logsumexp(zs, dim=-1) - (hc * ew_flat[t0:t1]).sum(dim=-1)
            kl_sum = kl_sum + kl_c.sum() / float(T)
            del zs, kl_c
        return kl_sum

    opt = torch.optim.LBFGS(
        opt_params, lr=1.0, max_iter=max_iter, history_size=10, line_search_fn="strong_wolfe",
    )
    last_data_loss = 0.0

    def closure():
        nonlocal last_data_loss
        opt.zero_grad(set_to_none=True)
        dWg, dWu, dWd = build_deltas()
        Wg_c = Wg0 + dWg
        Wu_c = Wu0 + dWu
        Wd_c = Wd0 + dWd

        # Leaf tensors for exact chunked data gradient
        Wg_leaf = Wg_c.detach().requires_grad_(mode != "w0_exact_kl")
        Wu_leaf = Wu_c.detach().requires_grad_(mode != "w0_exact_kl")
        Wd_leaf = Wd_c.detach().requires_grad_(True)
        tot_data = 0.0
        for st in range(0, N, bs):
            ed = min(N, st + bs)
            loss_b = batch_loss(slice(st, ed), Wg_leaf, Wu_leaf, Wd_leaf) / float(N)
            loss_b.backward()
            tot_data += float(loss_b.item())

        # Natural dimensionless quadratic anchor (applied to all modes on dWd, and to natural_anchor on dWg/dWu!)
        pen = torch.zeros((), device=dev, dtype=torch.float32)
        if anchor_out > 0.0:
            pen = pen + 0.5 * anchor_out * (dWd.pow(2).mean() / wd_ms)
        if mode == "natural_anchor" and anchor_in > 0.0:
            pen = pen + 0.5 * anchor_in * (dWg.pow(2).mean() / wg_ms + dWu.pow(2).mean() / wu_ms)
        if pen.requires_grad:
            pen.backward()

        # Push data gradients through structural parameterization
        if mode == "w0_exact_kl":
            torch.autograd.backward([Wd_c], [Wd_leaf.grad])
        else:
            torch.autograd.backward([Wg_c, Wu_c, Wd_c], [Wg_leaf.grad, Wu_leaf.grad, Wd_leaf.grad])

        for p in opt_params:
            if p.grad is not None and not p.grad.is_contiguous():
                p.grad = p.grad.contiguous()
        last_data_loss = tot_data
        return torch.tensor(tot_data + float(pen.item()), device=dev, dtype=torch.float32)

    opt.step(closure)

    with torch.no_grad():
        dWg_f, dWu_f, dWd_f = build_deltas()
        m_out = flu.make_Z_mlp(tail.l22_mlp, D)
        m_out.gate_proj.weight[K_t] = (Wg0 + dWg_f).to(mdtype)
        m_out.up_proj.weight[K_t] = (Wu0 + dWu_f).to(mdtype)
        m_out.down_proj.weight[:, K_t] = (Wd0 + dWd_f).to(mdtype)
        flu.apply_deleted_mask_(m_out, D)
        assert flu.verify_deleted_zero(m_out, D) == 0.0

        tot_dWg = (m_out.gate_proj.weight[K_t].float() - tail.l22_mlp.gate_proj.weight[K_t].float()).cpu()
        tot_dWu = (m_out.up_proj.weight[K_t].float() - tail.l22_mlp.up_proj.weight[K_t].float()).cpu()
        tot_dWd = (m_out.down_proj.weight[:, K_t].float() - tail.l22_mlp.down_proj.weight[:, K_t].float()).cpu()
        info = dict(
            mode=mode,
            n_free_params=n_free,
            anchor_in=anchor_in,
            anchor_out=anchor_out,
            n_seqs=int(N),
            final_data_loss=round(float(last_data_loss), 6),
            rel_dWg=round(float(tot_dWg.norm().item() / max(float(tail.l22_mlp.gate_proj.weight[K_t].float().norm().item()), 1e-12)), 4),
            rel_dWu=round(float(tot_dWu.norm().item() / max(float(tail.l22_mlp.up_proj.weight[K_t].float().norm().item()), 1e-12)), 4),
            rel_dWd=round(float(tot_dWd.norm().item() / max(float(tail.l22_mlp.down_proj.weight[:, K_t].float().norm().item()), 1e-12)), 4),
            sec=round(time.perf_counter() - ts, 2),
        )
    del tail_f
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return m_out, info, dict(dWg=tot_dWg, dWu=tot_dWu, dWd=tot_dWd)


def run_smoke_local(args):
    t0 = time.time()
    e2d.set_exact_det()
    dev = flu.pick_best_device(args.device)
    dtype = flu.best_dtype_for(dev)
    tail = flu.load_l22_tail_only(args.pack_dir, dev=dev, dtype=dtype)
    meta = torch.load(os.path.join(args.pack_dir, "mini_eval_meta.pt"), map_location="cpu", weights_only=False)
    p_det = torch.load(os.path.join(args.pack_dir, "probes_det_128.pt"), map_location="cpu", weights_only=False)["h_post_attn"][:8]
    D, K = meta["cuts"]["c75p"]["D"], meta["cuts"]["c75p"]["K"]
    G = e2d.compute_gram_fast(tail, p_det, bs=8)
    sp = e2d.build_tree_neighbors_and_svd(tail.l22_mlp, G, D, K, max_k=32, max_r=64)
    m_w0 = flu.apply_write_only_swiglu_fast(tail.l22_mlp, G, D, K, ridge=0.20)
    for m_name in ("w0_exact_kl", "asym_sparse_in", "asym_trunk_in", "natural_anchor"):
        m1, inf1, _ = solve_asymmetric_layer22(
            tail, None, m_w0, p_det, D, K, sp, mode=m_name, objective="flat_l23", max_iter=3, bs=4,
        )
        assert flu.verify_deleted_zero(m1, D) == 0.0
        print(f"[smoke] {m_name:16s}: free={inf1['n_free_params']:9d} loss={inf1['final_data_loss']:.5f} sec={inf1['sec']:.1f}s", flush=True)
    print(f"[smoke] ALL PASSED in {time.time()-t0:.1f}s!", flush=True)


def run_cluster(args):
    t0 = time.time()
    e2d.set_exact_det()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mdtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    base = args.data_dir
    print(f"[exp2e] device={dev} dtype={mdtype} cuts={args.cuts}", flush=True)

    tail = flu.load_l22_tail_only(os.path.join(base, "l22_tail_only.pt"), dev=dev, dtype=mdtype)
    W_lm = torch.load(os.path.join(base, "l22_lm_head.pt"), map_location="cpu", weights_only=False)["weight"].to(device=dev, dtype=mdtype)
    bundle = torch.load(os.path.join(base, "eval_bundle.pt"), map_location="cpu", weights_only=False)
    cached_test = torch.load(os.path.join(base, "fast_l22_cache.pt"), map_location="cpu", weights_only=False)
    cuts_all = bundle["cuts"]

    p_cont_all = torch.load(os.path.join(base, "det_cont_temp_probes.pt"), map_location="cpu", weights_only=False)["h_post_attn"][:1024]
    p_diag_all = torch.load(os.path.join(base, "diag_mixed_probes.pt"), map_location="cpu", weights_only=False)["h_post_attn"][:256]

    teacher_test = {}
    id_kls = {}
    for sn in SUITES:
        teacher_test[sn] = wp.precompute_teacher_kl_for_hpa(
            tail, W_lm, cached_test[sn][0], input_ids_cpu=cached_test[sn][2], bs_blk=16, tok_chunk=512, include_last_tok=False,
        )
        r_id, _ = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], tail.l22_mlp)
        id_kls[sn] = round(float(r_id["kl"]), 6)
        assert abs(r_id["kl"]) < 1e-4
    print(f"[exp2e] Identity KLs: {id_kls}", flush=True)

    tc_cont_1024 = wp.precompute_teacher_kl_for_hpa(tail, W_lm, p_cont_all, include_last_tok=True, bs_blk=16, tok_chunk=512)
    tc_diag_256 = wp.precompute_teacher_kl_for_hpa(tail, W_lm, p_diag_all, include_last_tok=True, bs_blk=16, tok_chunk=512)

    prose_raw = torch.load(os.path.join(base, "fast_l22_prose_train.pt"), map_location="cpu", weights_only=False)
    pr_tr_hpa = prose_raw["tr_hpa"][:512].clone()
    pr_hd_hpa = prose_raw["hd_hpa"][:64].clone()
    del prose_raw
    div_raw = torch.load(os.path.join(base, "fast_l22_diverse_train.pt"), map_location="cpu", weights_only=False)
    div_idx = torch.cat([torch.arange(k * 512, k * 512 + 128) for k in range(4)], dim=0)
    dv_tr_hpa = div_raw["tr_hpa"][div_idx].clone()
    dv_hd_hpa = div_raw["hd_hpa"][:64].clone()
    del div_raw
    pr_tr_tc = wp.precompute_teacher_kl_for_hpa(tail, W_lm, pr_tr_hpa, include_last_tok=False, bs_blk=32, tok_chunk=512)
    pr_hd_tc = wp.precompute_teacher_kl_for_hpa(tail, W_lm, pr_hd_hpa, include_last_tok=False, bs_blk=32, tok_chunk=512)
    dv_tr_tc = wp.precompute_teacher_kl_for_hpa(tail, W_lm, dv_tr_hpa, include_last_tok=False, bs_blk=32, tok_chunk=512)
    dv_hd_tc = wp.precompute_teacher_kl_for_hpa(tail, W_lm, dv_hd_hpa, include_last_tok=False, bs_blk=32, tok_chunk=512)

    def slice_tc(tc, sl):
        return {k: (v[sl] if torch.is_tensor(v) else v) for k, v in tc.items()}

    G_512A = e2d.compute_gram_fast(tail, p_cont_all[:512], bs=32)
    G_512B = e2d.compute_gram_fast(tail, p_cont_all[512:1024], bs=32)
    G_1024 = 0.5 * (G_512A + G_512B)
    G_diag = e2d.compute_gram_fast(tail, p_diag_all, bs=32)

    results = dict(device=str(dev), dtype=str(mdtype), identity_kls=id_kls, cuts={})
    for cut in [c.strip() for c in args.cuts.split(",") if c.strip()]:
        D, K = cuts_all[cut]["D"], cuts_all[cut]["K"]
        print(f"\n==================== CUT {cut} (|D|={len(D)}, |K|={len(K)}) ====================", flush=True)
        m_Z = flu.make_Z_mlp(tail.l22_mlp, D)
        z_kls = {}
        for sn in SUITES:
            _, klz = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], m_Z)
            z_kls[sn] = klz

        def eval_rec(m):
            assert flu.verify_deleted_zero(m, D) == 0.0
            row = {}
            for sn in SUITES:
                r, _ = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], m, kl_Z_seq=z_kls[sn])
                row[sn] = r["rec"]
            return flu.summarize_suite_scores(row)

        sp_512A = e2d.build_tree_neighbors_and_svd(tail.l22_mlp, G_512A, D, K, max_k=64, max_r=64)
        sp_512B = e2d.build_tree_neighbors_and_svd(tail.l22_mlp, G_512B, D, K, max_k=64, max_r=64)
        sp_1024 = e2d.build_tree_neighbors_and_svd(tail.l22_mlp, G_1024, D, K, max_k=64, max_r=64)
        sp_diag = e2d.build_tree_neighbors_and_svd(tail.l22_mlp, G_diag, D, K, max_k=64, max_r=64)

        w0_512A = flu.apply_write_only_swiglu_fast(tail.l22_mlp, G_512A, D, K, ridge=0.20)
        w0_512B = flu.apply_write_only_swiglu_fast(tail.l22_mlp, G_512B, D, K, ridge=0.20)
        w0_1024 = flu.apply_write_only_swiglu_fast(tail.l22_mlp, G_1024, D, K, ridge=0.20)
        w0_diag = flu.apply_write_only_swiglu_fast(tail.l22_mlp, G_diag, D, K, ridge=0.20)

        sc_w0_A, sc_w0_B, sc_w0_F = eval_rec(w0_512A), eval_rec(w0_512B), eval_rec(w0_1024)
        w0_512m = 0.5 * (sc_w0_A["avg_all4"] + sc_w0_B["avg_all4"])
        print(f"  Dense_W0_r20          : N512={w0_512m*100:5.2f}% -> N1024={sc_w0_F['avg_all4']*100:5.2f}% "
              f"(creep={(sc_w0_F['avg_all4']-w0_512m)*100:+5.2f} pts) | all5={sc_w0_F['avg_all5']*100:5.2f}% weird={sc_w0_F['weird_stress']*100:5.2f}%", flush=True)

        # 5 clean candidates anchored at Dense_W0_r20 (including Unconstrained_Full_NoAnchor for apples-to-apples!)
        configs = [
            ("Unconstrained_NoAnchor", "natural_anchor", 0, 0, 0.0, 0.0),
            ("W0_ExactKL_Anchored",    "w0_exact_kl",    0, 0, 0.0, 2e-3),
            ("Asym_FullOut_SparseIn",  "asym_sparse_in", 32, 0, 0.0, 2e-3),
            ("Asym_FullOut_TrunkIn",   "asym_trunk_in",  0, 64, 0.0, 2e-3),
            ("Natural_Energy_Anchor",  "natural_anchor", 0, 0, 5e-2, 5e-3),
        ]

        methods = {}
        models_1024 = {}
        for name, mode, tk, tr, a_in, a_out in configs:
            print(f"\n  --- {name} (mode={mode}, a_in={a_in}, a_out={a_out}) ---", flush=True)
            mA, iA, dA = solve_asymmetric_layer22(
                tail, W_lm, w0_512A, p_cont_all[:512], D, K, sp_512A,
                mode=mode, tree_k=tk, trunk_r=tr, anchor_in=a_in, anchor_out=a_out,
                max_iter=args.max_iter, bs=args.bs, probe_teacher=slice_tc(tc_cont_1024, slice(0, 512)),
            )
            scA = eval_rec(mA)
            mB, iB, dB = solve_asymmetric_layer22(
                tail, W_lm, w0_512B, p_cont_all[512:1024], D, K, sp_512B,
                mode=mode, tree_k=tk, trunk_r=tr, anchor_in=a_in, anchor_out=a_out,
                max_iter=args.max_iter, bs=args.bs, probe_teacher=slice_tc(tc_cont_1024, slice(512, 1024)),
            )
            scB = eval_rec(mB)
            mF, iF, dF = solve_asymmetric_layer22(
                tail, W_lm, w0_1024, p_cont_all[:1024], D, K, sp_1024,
                mode=mode, tree_k=tk, trunk_r=tr, anchor_in=a_in, anchor_out=a_out,
                max_iter=args.max_iter, bs=args.bs, probe_teacher=tc_cont_1024,
            )
            scF = eval_rec(mF)
            jf = wp.job_faithfulness_all_suites(tail, mF, cached_test, K, D)
            cos = e2d.delta_cos(dA, dB)
            h512_4 = 0.5 * (scA["avg_all4"] + scB["avg_all4"])
            h512_5 = 0.5 * (scA["avg_all5"] + scB["avg_all5"])
            creep4 = round(scF["avg_all4"] - h512_4, 5)
            creep5 = round(scF["avg_all5"] - h512_5, 5)
            methods[name] = dict(
                info_1024=iF, N512A=scA, N512B=scB, N1024=scF,
                N512_mean_all4=round(h512_4, 5), N512_mean_all5=round(h512_5, 5),
                creep_512_to_1024_all4=creep4, creep_512_to_1024_all5=creep5,
                split_half_weight_cos=cos, job_faithfulness=jf,
            )
            models_1024[name] = mF
            print(f"    {name:24s}: N512={h512_4*100:5.2f}% -> N1024={scF['avg_all4']*100:5.2f}% (creep={creep4*100:+5.2f} pts) | "
                  f"all5={scF['avg_all5']*100:5.2f}% weird={scF['weird_stress']*100:5.2f}% | "
                  f"split_cos(g/u/d)={cos['dWg']:.2f}/{cos['dWu']:.2f}/{cos['dWd']:.2f} | "
                  f"faith={jf['worst_median']:.4f} (tk={jf['worst_takeovers']})", flush=True)

        # Real mixed-text diagnostic (256 seqs, Natural_Energy_Anchor + Unconstrained)
        m_diag_unc, _, _ = solve_asymmetric_layer22(
            tail, W_lm, w0_diag, p_diag_all, D, K, sp_diag,
            mode="natural_anchor", anchor_in=0.0, anchor_out=0.0,
            max_iter=args.max_iter, bs=args.bs, probe_teacher=tc_diag_256,
        )
        sc_diag_unc = eval_rec(m_diag_unc)

        # Pick best zero-creep winner (prefer |creep_all4| < 1.5%, then highest N1024 avg_all5)
        cands = [n for n in methods if n != "Unconstrained_NoAnchor"]
        low_c = [n for n in cands if abs(methods[n]["creep_512_to_1024_all4"]) < 0.015]
        winner = max(low_c if low_c else cands, key=lambda n: methods[n]["N1024"]["avg_all5"])
        print(f"\n  [Winner for 4-Part Universal-Structure Scorecard]: {winner}", flush=True)

        # Check-1 Prose-only Universal Structure Meter on BOTH Unconstrained_NoAnchor AND winner!
        ck1 = {}
        for tag, m_start in [
            ("Unconstrained_NoAnchor", models_1024["Unconstrained_NoAnchor"]),
            (winner, models_1024[winner]),
        ]:
            sc0 = eval_rec(m_start)
            m_tr, tr_inf = wp.fast_train_tail_kl(
                tail, W_lm, m_start,
                pr_tr_hpa, pr_tr_tc["neg_H_t"], pr_tr_tc["E_w_t"],
                pr_hd_hpa, pr_hd_tc["neg_H_t"], pr_hd_tc["E_w_t"],
                D, K, n_steps=args.check1_steps, bs=8, lr_grid=(1e-2, 3e-2, 9e-2, 2.7e-1),
            )
            scf = eval_rec(m_tr)
            ck1[tag] = dict(step0=sc0, final=scf, info=tr_inf)
            print(f"    Check-1 {tag:24s}: Prose {sc0['prose']*100:5.2f}%->{scf['prose']*100:5.2f}% ({(scf['prose']-sc0['prose'])*100:+5.2f}) | "
                  f"Unseen3 {sc0['avg_non_prose3']*100:5.2f}%->{scf['avg_non_prose3']*100:5.2f}% ({(scf['avg_non_prose3']-sc0['avg_non_prose3'])*100:+5.2f} pts)", flush=True)

        # Converged Diverse-Text Ceiling on exact same Layer-22 wires
        m_div, div_inf = wp.fast_train_tail_kl(
            tail, W_lm, models_1024[winner],
            dv_tr_hpa, dv_tr_tc["neg_H_t"], dv_tr_tc["E_w_t"],
            dv_hd_hpa, dv_hd_tc["neg_H_t"], dv_hd_tc["E_w_t"],
            D, K, n_steps=args.diverse_steps, bs=8, lr_grid=(1e-2, 3e-2, 9e-2, 2.7e-1),
        )
        sc_div = eval_rec(m_div)
        print(f"    Diverse-Text Ceiling ({args.diverse_steps} steps): all4={sc_div['avg_all4']*100:5.2f}% "
              f"weird={sc_div['weird_stress']*100:5.2f}% all5={sc_div['avg_all5']*100:5.2f}%", flush=True)

        w_sc = methods[winner]["N1024"]
        u_sc = methods["Unconstrained_NoAnchor"]["N1024"]
        scorecard = dict(
            winner=winner,
            creep_512_to_1024_all4_unconstrained=methods["Unconstrained_NoAnchor"]["creep_512_to_1024_all4"],
            creep_512_to_1024_all4_winner=methods[winner]["creep_512_to_1024_all4"],
            split_half_cos_unconstrained=methods["Unconstrained_NoAnchor"]["split_half_weight_cos"],
            split_half_cos_winner=methods[winner]["split_half_weight_cos"],
            check1_unseen_climb_unconstrained=round(ck1["Unconstrained_NoAnchor"]["final"]["avg_non_prose3"] - ck1["Unconstrained_NoAnchor"]["step0"]["avg_non_prose3"], 5),
            check1_unseen_climb_winner=round(ck1[winner]["final"]["avg_non_prose3"] - ck1[winner]["step0"]["avg_non_prose3"], 5),
            zero_text_all4_winner=w_sc["avg_all4"],
            zero_text_all5_winner=w_sc["avg_all5"],
            zero_text_weird_winner=w_sc["weird_stress"],
            zero_text_all4_unconstrained=u_sc["avg_all4"],
            zero_text_all5_unconstrained=u_sc["avg_all5"],
            real_mixed_text_256_all4=sc_diag_unc["avg_all4"],
            real_mixed_text_256_all5=sc_diag_unc["avg_all5"],
            diverse_trained_all4=sc_div["avg_all4"],
            diverse_trained_all5=sc_div["avg_all5"],
            pct_diverse_all4_swallowed_winner=round(w_sc["avg_all4"] / max(sc_div["avg_all4"], 1e-9), 4),
            pct_diverse_all5_swallowed_winner=round(w_sc["avg_all5"] / max(sc_div["avg_all5"], 1e-9), 4),
            pct_diag_all4_swallowed_winner=round(w_sc["avg_all4"] / max(sc_diag_unc["avg_all4"], 1e-9), 4),
            pct_diag_all5_swallowed_winner=round(w_sc["avg_all5"] / max(sc_diag_unc["avg_all5"], 1e-9), 4),
        )
        print("  [4-PART UNIVERSAL STRUCTURE SCORECARD]:", json.dumps(scorecard, indent=2), flush=True)

        results["cuts"][cut] = dict(
            nD=len(D), nK=len(K),
            w0_r20=dict(N512A=sc_w0_A, N512B=sc_w0_B, N1024=sc_w0_F, creep_all4=round(sc_w0_F["avg_all4"] - w0_512m, 5)),
            methods=methods,
            diag_mixed_256_unconstrained=sc_diag_unc,
            check1_universal_meter=ck1,
            diverse_trained_ceiling=dict(scores=sc_div, info=div_inf),
            universal_structure_scorecard=scorecard,
        )
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"  [SAVED] {args.out_json}", flush=True)

    results["elapsed_sec"] = round(time.time() - t0, 1)
    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[exp2e] ALL DONE in {results['elapsed_sec']}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--pack_dir", default="research/clean/neurons/m1_llm/local_pack")
    ap.add_argument("--data_dir", default="/tmp/gpu_scratch/m1_llm")
    ap.add_argument("--out_json", default="research/clean/neurons/out/m1_llm/exp2e_asymmetric_zero_creep.json")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--cuts", default="c37p")
    ap.add_argument("--max_iter", type=int, default=30)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--check1_steps", type=int, default=200)
    ap.add_argument("--diverse_steps", type=int, default=200)
    args = ap.parse_args()
    if args.smoke:
        run_smoke_local(args)
    else:
        run_cluster(args)


if __name__ == "__main__":
    main()
