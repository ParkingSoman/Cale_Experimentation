"""Probe #2 (Fast ~3-Minute GPU Lab):
  1. Open-Downstream-Children Speed & Convergence (`top-16` / `top-32` OPEN word-neurons vs all 248,320;
     `max_iter=35` vs `100`; `W0_Open16` outgoing-only vs `RW_Open16` full cut-layer).
  2. TRUE Deleted-Neuron Priority Moment Weighting (`w(t; pi_D)`) vs Amplitude Distortion (`alpha_D`):
     Uses ONE shared dataset frequency table (`freq_ratio[i] = E_train[a_i^2] / E_treemap[a_i^2]`,
     1 second, ZERO training!), reads ONLY deleted neurons `pi_D = freq_ratio[D]` (never touches
     surviving neurons!), and weights each Tree-Map moment `t` by:
       w(t; pi_D) = (sum_{d in D} pi_d * a_d(t)^2) / (sum_{d in D} a_d(t)^2 + eps)
     keeping EVERY neuron's target amplitude at EXACT 1.0x truth (zero overshoot distortion!).
  3. Direct `Calc(Train Text)` parity check (`prose_train` & `diverse_train`) cleanly splitting
     Calculator/Solver Gap vs Tree-Map/Config Gap!
"""
import argparse
import copy
import gc
import json
import os
import sys
import time
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp2b_wordpicker_autopsy as wp  # noqa: E402
import exp2f_zero_constant_wiener as e2f  # noqa: E402
import exp3c_treemap_unified_rw as e3c  # noqa: E402
import fast_deleted_config_lab as fdc  # noqa: E402
import fast_lab_utils as flu  # noqa: E402

SUITES = flu.SUITES
torch.set_grad_enabled(True)


def set_exact_det():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


@torch.no_grad()
def compute_deleted_moment_weights(
    tail: flu.Qwen35Layer22Tail,
    u22_cpu: torch.Tensor,
    D: Sequence[int],
    pi_D: torch.Tensor,
    bs_tok: int = 2048,
) -> torch.Tensor:
    """Compute per-moment priority weight `w(t; pi_D)` induced STRICTLY by deleted neurons `D`:
      w(t) = (sum_{d in D} pi_d * a_d(t)^2) / (sum_{d in D} a_d(t)^2 + 1e-8)
    Normalized to mean 1.0.
    Exact guarantees:
      - pi_D == 1.0 -> w(t) == 1.0 identically (exact neutral build!)
      - Reads ONLY deleted neurons `D` — NEVER touches surviving neurons `K`!
      - Keeps every target output amplitude at exact 1.0x truth!
    """
    dev = tail.norm.weight.device
    mdtype = tail.norm.weight.dtype
    D_t = torch.as_tensor(D, dtype=torch.long, device=dev)
    Wg_D = tail.l22_mlp.gate_proj.weight.index_select(0, D_t)
    Wu_D = tail.l22_mlp.up_proj.weight.index_select(0, D_t)
    pi_f = pi_D.to(device=dev, dtype=torch.float32)

    P = int(u22_cpu.shape[0])
    w_out = torch.empty(P, dtype=torch.float32, device="cpu")
    for st in range(0, P, bs_tok):
        ed = min(P, st + bs_tok)
        ub = u22_cpu[st:ed].to(device=dev, dtype=mdtype)
        aD = (F.silu(F.linear(ub, Wg_D)) * F.linear(ub, Wu_D)).float()
        a2 = aD.pow(2)
        num = (a2 * pi_f.unsqueeze(0)).sum(dim=-1)
        den = a2.sum(dim=-1) + 1e-8
        w_out[st:ed] = (num / den).cpu()
    w_out = w_out / w_out.mean().clamp_min(1e-8)
    return w_out


@torch.no_grad()
def compute_weighted_gram_proto(
    tail: flu.Qwen35Layer22Tail,
    u22_cpu: torch.Tensor,
    w_tok_cpu: torch.Tensor,
    bs_tok: int = 2048,
) -> torch.Tensor:
    """Direct 0.1s moment-weighted Gram matrix `G(pi_D) = sum_t w(t) a(t) a(t)^T / sum_t w(t)`."""
    dev = tail.norm.weight.device
    mdtype = tail.norm.weight.dtype
    M = tail.l22_mlp.gate_proj.out_features
    G = torch.zeros((M, M), dtype=torch.float32, device=dev)
    w_sum = 0.0
    for st in range(0, len(u22_cpu), bs_tok):
        ed = min(len(u22_cpu), st + bs_tok)
        ub = u22_cpu[st:ed].to(device=dev, dtype=mdtype)
        wb = w_tok_cpu[st:ed].to(device=dev, dtype=torch.float32)
        a = (F.silu(tail.l22_mlp.gate_proj(ub)) * tail.l22_mlp.up_proj(ub)).float()
        aw = a * wb.clamp_min(0.0).sqrt().unsqueeze(1)
        G.add_(aw.T @ aw)
        w_sum += float(wb.sum().item())
    G.div_(max(w_sum, 1e-8))
    return 0.5 * (G + G.T)


def solve_proto_open_children_weighted(
    tail_f: flu.Qwen35Layer22Tail,
    W_lm_f32: torch.Tensor,
    mlp_init: nn.Module,
    proto: Dict,
    open_cache: Dict,
    D: Sequence[int],
    K: Sequence[int],
    w_tok_cpu: Optional[torch.Tensor] = None,
    scope: str = "cut_layer",
    max_iter: int = 35,
    bs_tok: int = 512,
) -> Tuple[nn.Module, dict]:
    """Fast Open-Child (`top-K_open`) repair with optional deleted-neuron moment weights `w_tok_cpu`."""
    torch.set_grad_enabled(True)
    ts = time.perf_counter()
    dev = tail_f.norm.weight.device
    mdtype = mlp_init.gate_proj.weight.dtype
    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)

    u22_c = proto["u22"]
    h23f_c = proto["h23_fixed"]
    idx_c = open_cache["top_idx"]
    p_c = open_cache["top_p"]
    P = int(u22_c.shape[0])
    w_norm = float(w_tok_cpu.sum().item()) if w_tok_cpu is not None else float(P)

    Wg0 = mlp_init.gate_proj.weight[K_t].detach().float().clone()
    Wu0 = mlp_init.up_proj.weight[K_t].detach().float().clone()
    Wd0 = mlp_init.down_proj.weight[:, K_t].detach().float().clone()

    dWd = torch.zeros_like(Wd0, requires_grad=True)
    if scope == "cut_layer":
        dWg = torch.zeros_like(Wg0, requires_grad=True)
        dWu = torch.zeros_like(Wu0, requires_grad=True)
        opt_params = [dWg, dWu, dWd]
    else:
        dWg, dWu = None, None
        opt_params = [dWd]

    opt = torch.optim.LBFGS(opt_params, lr=1.0, max_iter=max_iter, history_size=10, line_search_fn="strong_wolfe")
    loss_start, loss_last, n_evals = None, 0.0, 0

    def closure():
        nonlocal loss_start, loss_last, n_evals
        n_evals += 1
        opt.zero_grad(set_to_none=True)
        Wg_c = Wg0 + dWg if dWg is not None else Wg0
        Wu_c = Wu0 + dWu if dWu is not None else Wu0
        Wd_c = Wd0 + dWd
        tot = 0.0
        for st in range(0, P, bs_tok):
            ed = min(P, st + bs_tok)
            ub = u22_c[st:ed].to(device=dev, dtype=torch.float32)
            anc = h23f_c[st:ed].to(device=dev, dtype=torch.float32)
            aK = F.silu(F.linear(ub, Wg_c)) * F.linear(ub, Wu_c)
            h23_mid = anc + F.linear(aK, Wd_c)
            h23 = h23_mid + tail_f.l23.mlp(tail_f.l23.post_attention_layernorm(h23_mid))
            ys = tail_f.norm(h23)
            ib = idx_c[st:ed].to(device=dev, dtype=torch.long)
            pb = p_c[st:ed].to(device=dev, dtype=torch.float32)
            W_op = W_lm_f32[ib]
            zs = torch.einsum("bd,bkd->bk", ys, W_op)
            lps = F.log_softmax(zs, dim=-1)
            kl_t = (pb * (pb.clamp_min(1e-12).log() - lps)).sum(dim=-1)
            if w_tok_cpu is not None:
                wb = w_tok_cpu[st:ed].to(device=dev, dtype=torch.float32)
                loss_b = (wb * kl_t).sum() / max(w_norm, 1e-8)
            else:
                loss_b = kl_t.sum() / float(P)
            loss_b.backward()
            tot += float(loss_b.item())
        for p in opt_params:
            if p.grad is not None and not p.grad.is_contiguous():
                p.grad = p.grad.contiguous()
        if loss_start is None:
            loss_start = tot
        loss_last = tot
        return torch.tensor(tot, device=dev, dtype=torch.float32)

    opt.step(closure)

    with torch.no_grad():
        m_out = flu.make_Z_mlp(mlp_init, D)
        m_out.gate_proj.weight[K_t] = (Wg0 + dWg if dWg is not None else Wg0).to(mdtype)
        m_out.up_proj.weight[K_t] = (Wu0 + dWu if dWu is not None else Wu0).to(mdtype)
        m_out.down_proj.weight[:, K_t] = (Wd0 + dWd).to(mdtype)
        flu.apply_deleted_mask_(m_out, D)
        assert flu.verify_deleted_zero(m_out, D) == 0.0

    return m_out, dict(
        scope=scope, k_open=open_cache["k_open"], max_iter=max_iter, n_evals=n_evals,
        loss_start=round(float(loss_start or 0.0), 6), loss_end=round(float(loss_last), 6),
        sec=round(time.perf_counter() - ts, 2),
    )


def run_smoke_local(args):
    t0 = time.time()
    set_exact_det()
    dev = flu.pick_best_device(args.device)
    dtype = flu.best_dtype_for(dev)
    pack = flu.load_local_m5_pack(args.pack_dir, dev=dev, dtype=dtype)
    tail = pack["tail"]
    u_tok = tail.l22_post_attn_ln(pack["h_det_128"][:4, :16, :].to(dev, dtype)).reshape(-1, tail.norm.weight.shape[0]).cpu()
    D, K = pack["cuts"]["c37p"]["D"], pack["cuts"]["c37p"]["K"]
    w1 = compute_deleted_moment_weights(tail, u_tok, D, torch.ones(len(D)))
    assert float((w1 - 1.0).abs().max().item()) < 1e-4, "pi=1 must yield uniform weight 1.0!"
    print(f"[Probe2 SMOKE PASS] pi=1 max_dev={float((w1 - 1.0).abs().max().item()):.2e} ({time.time()-t0:.2f}s)", flush=True)


def run_cluster(args):
    t0 = time.time()
    set_exact_det()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mdtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    base = args.data_dir
    cuts_req = [c.strip() for c in args.cuts.split(",") if c.strip()]
    print(f"[Probe2: Open-Child Speed & True Deleted-Neuron Priority] dev={dev} dtype={mdtype} cuts={cuts_req}", flush=True)

    tail = flu.load_l22_tail_only(os.path.join(base, "l22_tail_only.pt"), dev=dev, dtype=mdtype)
    W_lm = torch.load(os.path.join(base, "l22_lm_head.pt"), map_location="cpu", weights_only=False)["weight"].to(device=dev, dtype=mdtype)
    bundle = torch.load(os.path.join(base, "eval_bundle.pt"), map_location="cpu", weights_only=False)
    cached_test = torch.load(os.path.join(base, "fast_l22_cache.pt"), map_location="cpu", weights_only=False)
    cuts_all = bundle["cuts"]
    M = tail.l22_mlp.gate_proj.out_features

    tm_pack = torch.load(os.path.join(base, "draconian_treemap_l22_hpa.pt"), map_location="cpu", weights_only=False)
    G_flat_F = tm_pack["G_flat_full"].to(dev)
    G_flat_A = tm_pack["G_flat_A"].to(dev)
    G_flat_B = tm_pack["G_flat_B"].to(dev)
    del tm_pack
    protos_blob = torch.load(os.path.join(base, "draconian_treemap_l22_protos.pt"), map_location="cpu", weights_only=False)
    proto_16k = protos_blob["proto_16k"]
    del protos_blob
    gc.collect()

    # Exact locked-bf16 5-suite eval cache
    teacher_test = {}
    for sn in SUITES:
        teacher_test[sn] = wp.precompute_teacher_kl_for_hpa(
            tail, W_lm, cached_test[sn][0], input_ids_cpu=cached_test[sn][2], bs_blk=16, tok_chunk=512, include_last_tok=False,
        )
        r_id, _ = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], tail.l22_mlp)
        assert abs(r_id["kl"]) < 1e-4

    # Compact prose & diverse train sets + 1-second zero-training shared frequency tables
    prose_raw = torch.load(os.path.join(base, "fast_l22_prose_train.pt"), map_location="cpu", weights_only=False)
    pr_tr_hpa = prose_raw["tr_hpa"][:128].clone()
    del prose_raw
    div_raw = torch.load(os.path.join(base, "fast_l22_diverse_train.pt"), map_location="cpu", weights_only=False)
    div_idx = torch.cat([torch.arange(k * 512, k * 512 + 32) for k in range(4)], dim=0)  # 128 balanced diverse
    dv_tr_hpa = div_raw["tr_hpa"][div_idx].clone()
    del div_raw
    gc.collect()

    freq_tables = {}
    for ds_name, tr_h in (("prose", pr_tr_hpa), ("diverse", dv_tr_hpa)):
        with torch.no_grad():
            e2_ds = torch.zeros(M, dtype=torch.float64, device=dev)
            n_t = 0
            for i in range(0, len(tr_h), 32):
                hb = tr_h[i:i + 32].to(device=dev, dtype=mdtype)
                u = tail.l22_post_attn_ln(hb)
                a = (F.silu(tail.l22_mlp.gate_proj(u)) * tail.l22_mlp.up_proj(u)).float()
                e2_ds += a.pow(2).sum(dim=(0, 1)).double()
                n_t += a.shape[0] * a.shape[1]
            e2_ds = (e2_ds / max(n_t, 1)).float()
            e2_tm = G_flat_F.diagonal().float().clamp_min(1e-8)
            fr = (e2_ds / e2_tm).clamp(0.0, 50.0)
            fr = fr / fr.mean().clamp_min(1e-8)
            freq_tables[ds_name] = fr

    # Exact fp32 tail + W_lm_f32
    tail_f = copy.deepcopy(tail).to(device=dev, dtype=torch.float32).eval()
    for p in tail_f.parameters():
        p.requires_grad_(False)
    W_lm_f32 = W_lm.float()

    # Precompute Open Word-Neurons on proto_16k ONCE
    oc16_p16 = fdc.precompute_open_word_children(W_lm_f32, proto_16k["h_fin_f32"], k_open=16, bs_tok=512)
    oc32_p16 = fdc.precompute_open_word_children(W_lm_f32, proto_16k["h_fin_f32"], k_open=32, bs_tok=512)
    print(f"  Open word-neurons on proto_16k: top16 mass={oc16_p16['mean_prob_mass']*100:.2f}% ({oc16_p16['sec']}s) | "
          f"top32 mass={oc32_p16['mean_prob_mass']*100:.2f}% ({oc32_p16['sec']}s)", flush=True)

    # Precompute Open Word-Neurons on prose_train & diverse_train (128x128 = 16,384 tokens each)
    tr_open = {}
    for ds_name, tr_h in (("prose", pr_tr_hpa), ("diverse", dv_tr_hpa)):
        tc_f = e3c.precompute_fp32_teacher_kl(tail_f, None, tr_h, bs_blk=16)
        oc_tr = fdc.precompute_open_word_children(W_lm_f32, tc_f["h_fin"], k_open=16, bs_tok=512)
        G_tr = flu.compute_raw_gram_fast(tail, tr_h, bs=32)
        tr_open[ds_name] = dict(tr_h=tr_h, oc=oc_tr, G=G_tr)
        print(f"  Open word-neurons on {ds_name}_train: top16 mass={oc_tr['mean_prob_mass']*100:.2f}% ({oc_tr['sec']}s)", flush=True)

    results = dict(
        device=str(dev), dtype=str(mdtype),
        proto16k_open=dict(top16_mass=oc16_p16["mean_prob_mass"], top32_mass=oc32_p16["mean_prob_mass"]),
        cuts={},
    )

    def save_atomic():
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
        tmp = args.out_json + ".tmp"
        with open(tmp, "w") as f:
            json.dump(results, f, indent=2)
        os.replace(tmp, args.out_json)

    for cn in cuts_req:
        D, K = cuts_all[cn]["D"], cuts_all[cn]["K"]
        m_Z = flu.make_Z_mlp(tail.l22_mlp, D)
        z_kls = {}
        for sn in SUITES:
            _, klz = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], m_Z)
            z_kls[sn] = klz

        def eval_rec(m: nn.Module) -> dict:
            assert flu.verify_deleted_zero(m, D) == 0.0
            row = {}
            for sn in SUITES:
                r, _ = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], m, kl_Z_seq=z_kls[sn])
                row[sn] = r["rec"]
            return flu.summarize_suite_scores(row)

        m_w0, st_w0 = e2f.apply_w0_split_exact_ridge(tail.l22_mlp, G_flat_A, G_flat_B, G_flat_F, D, K)
        print(f"\n==================== CUT {cn} (|D|={len(D)}, |K|={len(K)}) ====================", flush=True)
        c_res = dict(open_children_ablation={}, true_priority_config={}, calc_on_train_text={})

        # --- PART 1: Open-Children Speed & Convergence Ablation on proto_16k ---
        m_all248, i_all248 = e3c.solve_proto_lbfgs_fp32(tail_f, W_lm_f32, m_w0, proto_16k, None, D, K, max_iter=35, bs_tok=512)
        sc_248 = eval_rec(m_all248)
        c_res["open_children_ablation"]["RW_All248k_it35"] = dict(scores=sc_248, info=i_all248)
        print(f"  [All 248,320 words it35 ] A4={sc_248['avg_all4']*100:5.2f}% A5={sc_248['avg_all5']*100:5.2f}% Wr={sc_248['weird_stress']*100:5.2f}% | {i_all248['sec']:.1f}s", flush=True)
        del m_all248

        for tag, oc, sc_m, mit in (
            ("W0_Open16_it35", oc16_p16, "write_only", 35),
            ("W0_Open16_it100", oc16_p16, "write_only", 100),
            ("RW_Open16_it35", oc16_p16, "cut_layer", 35),
            ("RW_Open16_it100", oc16_p16, "cut_layer", 100),
            ("RW_Open32_it35", oc32_p16, "cut_layer", 35),
        ):
            m_op, i_op = solve_proto_open_children_weighted(tail_f, W_lm_f32, m_w0, proto_16k, oc, D, K, None, scope=sc_m, max_iter=mit, bs_tok=512)
            sc_op = eval_rec(m_op)
            c_res["open_children_ablation"][tag] = dict(scores=sc_op, info=i_op)
            spd = i_all248["sec"] / max(i_op["sec"], 0.01)
            print(f"  [{tag:22s}] A4={sc_op['avg_all4']*100:5.2f}% A5={sc_op['avg_all5']*100:5.2f}% Wr={sc_op['weird_stress']*100:5.2f}% "
                  f"| loss {i_op['loss_start']}->{i_op['loss_end']} | {i_op['sec']:.1f}s ({spd:.1f}x vs 248k)", flush=True)
            del m_op

        # --- PART 2: TRUE Deleted-Neuron Priority Moment Weighting `w(t; pi_D)` (Zero Training!) ---
        D_t = torch.as_tensor(D, dtype=torch.long, device=dev)
        for ds_name in ("prose", "diverse"):
            pi_D_raw = freq_tables[ds_name].index_select(0, D_t)
            tp_res = {}
            for p_pow in (1.0, 2.0):
                pi_D = pi_D_raw.clamp_min(1e-6).pow(p_pow)
                w_tok = compute_deleted_moment_weights(tail, proto_16k["u22"], D, pi_D)
                # Direct 0.1s weighted matrix solve (ZERO step-by-step solver!)
                G_w = compute_weighted_gram_proto(tail, proto_16k["u22"], w_tok)
                m_w0_p = flu.apply_write_only_swiglu_fast(tail.l22_mlp, G_w, D, K, ridge=st_w0["lam_full"])
                sc_w0_p = eval_rec(m_w0_p)
                # Fast Open-16 weighted solve (outgoing-only & cut-layer, starting from neutral m_w0_p)
                m_op_wo, i_op_wo = solve_proto_open_children_weighted(tail_f, W_lm_f32, m_w0_p, proto_16k, oc16_p16, D, K, w_tok, scope="write_only", max_iter=50, bs_tok=512)
                m_op_rw, i_op_rw = solve_proto_open_children_weighted(tail_f, W_lm_f32, m_w0_p, proto_16k, oc16_p16, D, K, w_tok, scope="cut_layer", max_iter=50, bs_tok=512)
                sc_wo_p = eval_rec(m_op_wo)
                sc_rw_p = eval_rec(m_op_rw)
                tp_res[f"pow_{p_pow}"] = dict(
                    w_tok_std=round(float(w_tok.std().item()), 4),
                    W0_DirectWeighted=sc_w0_p,
                    W0_Open16_TruePriority=dict(scores=sc_wo_p, info=i_op_wo),
                    RW_Open16_TruePriority=dict(scores=sc_rw_p, info=i_op_rw),
                )
                print(f"  [TruePriority {ds_name:7s} p={p_pow}] W0_Dir Pr={sc_w0_p['prose']*100:5.2f}% A4={sc_w0_p['avg_all4']*100:5.2f}% | "
                      f"W0_Op16 Pr={sc_wo_p['prose']*100:5.2f}% A4={sc_wo_p['avg_all4']*100:5.2f}% | "
                      f"RW_Op16 Pr={sc_rw_p['prose']*100:5.2f}% A4={sc_rw_p['avg_all4']*100:5.2f}% [{i_op_rw['sec']:.1f}s]", flush=True)
                del G_w, m_w0_p, m_op_wo, m_op_rw
            c_res["true_priority_config"][ds_name] = tp_res

        # --- PART 3: Direct `Calc(Train Text)` Parity Check ---
        for ds_name in ("prose", "diverse"):
            to = tr_open[ds_name]
            m_w0_tr = flu.apply_write_only_swiglu_fast(tail.l22_mlp, to["G"], D, K, ridge=1e-2)
            m_c_wo, i_c_wo = fdc.solve_seq_open_children_lbfgs(tail_f, W_lm_f32, m_w0_tr, to["tr_h"], to["oc"], D, K, scope="write_only", max_iter=50, bs=16)
            m_c_rw, i_c_rw = fdc.solve_seq_open_children_lbfgs(tail_f, W_lm_f32, m_w0_tr, to["tr_h"], to["oc"], D, K, scope="cut_layer", max_iter=50, bs=16)
            sc_c_wo = eval_rec(m_c_wo)
            sc_c_rw = eval_rec(m_c_rw)
            c_res["calc_on_train_text"][ds_name] = dict(
                W0_Flat_TrainText=eval_rec(m_w0_tr),
                W0_Open16_TrainText=dict(scores=sc_c_wo, info=i_c_wo),
                RW_Open16_TrainText=dict(scores=sc_c_rw, info=i_c_rw),
            )
            print(f"  [Calc({ds_name:7s} text)] W0_Op16 Pr={sc_c_wo['prose']*100:5.2f}% A4={sc_c_wo['avg_all4']*100:5.2f}% [{i_c_wo['sec']:.1f}s] | "
                  f"RW_Op16 Pr={sc_c_rw['prose']*100:5.2f}% A4={sc_c_rw['avg_all4']*100:5.2f}% [{i_c_rw['sec']:.1f}s]", flush=True)
            del m_w0_tr, m_c_wo, m_c_rw

        results["cuts"][cn] = c_res
        save_atomic()

    results["elapsed_sec"] = round(time.time() - t0, 1)
    save_atomic()
    print(f"\n[Probe2] ALL DONE in {results['elapsed_sec']}s -> {args.out_json}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--pack_dir", default="research/clean/neurons/m1_llm/local_pack")
    ap.add_argument("--data_dir", default="/tmp/gpu_scratch/m1_llm")
    ap.add_argument("--out_json", default="/tmp/gpu_scratch/m1_llm/fast_true_priority_openchild.json")
    ap.add_argument("--cuts", default="c37p,c75p")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    if args.smoke:
        run_smoke_local(args)
    else:
        run_cluster(args)


if __name__ == "__main__":
    main()
