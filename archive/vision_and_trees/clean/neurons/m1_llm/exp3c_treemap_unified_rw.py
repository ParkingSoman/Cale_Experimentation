"""Step 2: Apply Optimal Unified Read+Write + Live Word-Picker Repair Directly onto
Our Certified Draconian Tree Map (`Qwen3.5-2B`, Tree Rung 22).

Tests the core Milestone-1 hypothesis cleanly (ZERO external text, ZERO random seeds,
ZERO noise-filter crutches, strictly cut-rung `layers[22].mlp` surviving `K` wires only):
  Now that we have a certified draconian Tree Map (`Wide8k x 16 + PureWtATPG8k x 16`,
  `0 / 878,185` strong flips, `0.9973` directed P2C, `<0.2` pt Write-Only creep),
  does applying our proven Unified Read+Write + Exact 248,320-Word Live Word-Picker Slack
  directly onto it ALREADY reach our 4-Part Milestone-1 Universal-Structure Bar?

Compares 5 clean methods apples-to-apples per cut (`c2p`, `c37p`, `c75p`) on exact
locked-`bf16` 248,320-word scoring across all 5 suites (`prose`, `code`, `math`,
`foreign_struct`, `weird_stress`):
  A. `W0_SplitOpt_16k`        (Pure Write-Only, 0% drift, certified Tree Map baseline)
  B. `RW_FlatL23_16k`         (Unified Read+Write matching frozen Tree Rung 23 — no word-picker)
  C. `RW_ExactKL_Proto16k/32k`(Compact single-token blueprint, frozen L23 attn, 8x faster!)
  D. `RW_ExactKL_Full16k`     (Full L=16 Unified Read+Write + Live 248k Word-Picker Slack —
                               ZERO noise-filter crutches! Tested Half A / Half B / Full,
                               plus zero-extra-cost SplitBag & SplitWiener checks!)
  E. `Diag_RealMixed256_RW`   (Exact same solver on real mixed-domain text — sanity check)

Followed by the full 4-Part Universal-Structure Scorecard:
  1. Zero-creep (`Half -> Full`), split-half door agreement (`dWg / dWu / dWd`), job faithfulness
  2. Beats real mixed text (All-4, All-5, Foreign, Weird stress)
  3. % of converged 400-step diverse-text training swallowed (identical cut-rung wires)
  4. Smoking-Gun Check-1 (200-step English-Prose-Only -> unseen Code/Math/Foreign climb)
"""
import argparse
import copy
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
import exp2d_directed_tree_zero_creep as e2d  # noqa: E402
import exp2f_zero_constant_wiener as e2f  # noqa: E402
import fast_lab_utils as flu  # noqa: E402

SUITES = flu.SUITES
torch.set_grad_enabled(True)


def set_exact_det():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


# =============================================================================
# 1. Exact fp32 Teacher Bregman Cache (Zero bf16-vs-fp32 Step-0 L-BFGS Stalls!)
# =============================================================================
@torch.no_grad()
def precompute_fp32_teacher_kl(
    tail_f: flu.Qwen35Layer22Tail,
    W_lm_f32: Optional[torch.Tensor],
    h_pa_cpu: torch.Tensor,
    bs_blk: int = 64,
    tok_chunk: int = 512,
) -> Dict[str, torch.Tensor]:
    """Compute teacher `(h_fin_f32, neg_H_f32, E_w_f32)` in the EXACT same `fp32` `tail_f`
    and `W_lm_f32` used inside `L-BFGS strong_wolfe`, guaranteeing `loss(teacher) < 1e-6`!
    """
    t0 = time.perf_counter()
    dev = tail_f.norm.weight.device
    N, T, d = h_pa_cpu.shape
    cos, sin = tail_f.get_rope(T, dev, torch.float32)

    h_fin_all = torch.empty((N, T, d), dtype=torch.float32, device="cpu")
    for st in range(0, N, bs_blk):
        ed = min(N, st + bs_blk)
        hb = h_pa_cpu[st:ed].to(device=dev, dtype=torch.float32)
        ub = tail_f.l22_post_attn_ln(hb)
        h22 = hb + tail_f.l22_mlp(ub)
        hf = tail_f.norm(tail_f.l23(h22, cos, sin))
        h_fin_all[st:ed] = hf.cpu()

    neg_H_all = None
    E_w_all = None
    id_max_err = 0.0
    if W_lm_f32 is not None:
        V_tot = W_lm_f32.shape[0]
        hf_flat = h_fin_all.view(N * T, d)
        nh_flat = torch.empty(N * T, dtype=torch.float32, device="cpu")
        ew_flat = torch.empty((N * T, d), dtype=torch.float32, device="cpu")
        for st in range(0, N * T, tok_chunk):
            ed = min(N * T, st + tok_chunk)
            hc = hf_flat[st:ed].to(dev)
            zt = F.linear(hc, W_lm_f32)
            lse = torch.logsumexp(zt, dim=-1, keepdim=True)
            pt = (zt - lse).exp()
            ew = torch.zeros((ed - st, d), device=dev, dtype=torch.float32)
            for v0 in range(0, V_tot, 32768):
                v1 = min(V_tot, v0 + 32768)
                ew += pt[:, v0:v1] @ W_lm_f32[v0:v1]
            nh_flat[st:ed] = ((hc * ew).sum(dim=-1) - lse.squeeze(-1)).cpu()
            ew_flat[st:ed] = ew.cpu()
            del zt, lse, pt, ew
        neg_H_all = nh_flat.view(N, T)
        E_w_all = ew_flat.view(N, T, d)

        # Verify exact fp32 identity on first 256 tokens
        hc0 = hf_flat[:min(256, N * T)].to(dev)
        z0 = F.linear(hc0, W_lm_f32)
        id_max_err = float((nh_flat[:len(hc0)].to(dev) + torch.logsumexp(z0, dim=-1) - (hc0 * ew_flat[:len(hc0)].to(dev)).sum(dim=-1)).abs().max().item())
        del z0
        assert id_max_err < 1e-4, f"fp32 Bregman identity err too high: {id_max_err}"

    return dict(
        h_fin=h_fin_all,
        neg_H=neg_H_all,
        E_w=E_w_all,
        id_max_err=round(id_max_err, 8),
        sec=round(time.perf_counter() - t0, 2),
    )


def slice_teacher_cache(tc: Dict, mask: torch.Tensor) -> Dict:
    out = dict(
        h_fin=tc["h_fin"][mask],
        neg_H=tc["neg_H"][mask] if tc["neg_H"] is not None else None,
        E_w=tc["E_w"][mask] if tc["E_w"] is not None else None,
    )
    return out


# =============================================================================
# 2. Exact fp32 L-BFGS Solvers (Sequence L=16 & Compact Single-Token Blueprint)
# =============================================================================
def solve_seq_lbfgs_fp32(
    tail_f: flu.Qwen35Layer22Tail,
    W_lm_f32: Optional[torch.Tensor],
    mlp_init: nn.Module,
    h_pa_cpu: torch.Tensor,
    tc: Dict,
    D: Sequence[int],
    K: Sequence[int],
    objective: str = "exact_kl",  # "flat_l23" | "exact_kl"
    max_iter: int = 30,
    bs: int = 64,
    tok_chunk: int = 512,
    seq_idx: Optional[torch.Tensor] = None,
) -> Tuple[nn.Module, dict]:
    """Zero-crutch, zero-constant fp32 L-BFGS Unified Read+Write on Layer-22 surviving `K`."""
    torch.set_grad_enabled(True)
    ts = time.perf_counter()
    dev = tail_f.norm.weight.device
    mdtype = mlp_init.gate_proj.weight.dtype
    _, T, d = h_pa_cpu.shape
    N = int(len(seq_idx)) if seq_idx is not None else int(h_pa_cpu.shape[0])
    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)
    cos, sin = tail_f.get_rope(T, dev, torch.float32)

    Wg0 = mlp_init.gate_proj.weight[K_t].detach().float().clone()
    Wu0 = mlp_init.up_proj.weight[K_t].detach().float().clone()
    Wd0 = mlp_init.down_proj.weight[:, K_t].detach().float().clone()

    dWg = torch.zeros_like(Wg0, requires_grad=True)
    dWu = torch.zeros_like(Wu0, requires_grad=True)
    dWd = torch.zeros_like(Wd0, requires_grad=True)
    opt_params = [dWg, dWu, dWd]

    opt = torch.optim.LBFGS(
        opt_params, lr=1.0, max_iter=max_iter, history_size=10, line_search_fn="strong_wolfe",
    )
    loss_start = None
    loss_last = 0.0
    n_evals = 0

    def closure():
        nonlocal loss_start, loss_last, n_evals
        n_evals += 1
        opt.zero_grad(set_to_none=True)
        Wg_c = Wg0 + dWg
        Wu_c = Wu0 + dWu
        Wd_c = Wd0 + dWd
        tot = 0.0
        for st in range(0, N, bs):
            ed = min(N, st + bs)
            sl = seq_idx[st:ed] if seq_idx is not None else slice(st, ed)
            hb = h_pa_cpu[sl].to(device=dev, dtype=torch.float32)
            ub = tail_f.l22_post_attn_ln(hb)
            B = hb.shape[0]
            aK = F.silu(F.linear(ub, Wg_c)) * F.linear(ub, Wu_c)
            h22 = hb + F.linear(aK, Wd_c)
            ys = tail_f.norm(tail_f.l23(h22, cos, sin))
            if objective == "flat_l23":
                yt = tc["h_fin"][sl].to(device=dev, dtype=torch.float32)
                loss_b = (ys - yt).pow(2).mean(dim=(1, 2)).sum() / float(N)
            else:
                nh_b = tc["neg_H"][sl].to(device=dev, dtype=torch.float32).reshape(B * T)
                ew_b = tc["E_w"][sl].to(device=dev, dtype=torch.float32).reshape(B * T, d)
                ys_f = ys.reshape(B * T, d)
                kl_s = torch.zeros((), device=dev, dtype=torch.float32)
                for t0 in range(0, B * T, tok_chunk):
                    t1 = min(B * T, t0 + tok_chunk)
                    hc = ys_f[t0:t1]
                    zs = F.linear(hc, W_lm_f32)
                    kl_s = kl_s + (nh_b[t0:t1] + torch.logsumexp(zs, dim=-1) - (hc * ew_b[t0:t1]).sum(dim=-1)).sum() / float(T)
                    del zs
                loss_b = kl_s / float(N)
            loss_b.backward()
            tot += float(loss_b.item())
        for p in opt_params:
            if p.grad is not None and not p.grad.is_contiguous():
                p.grad = p.grad.contiguous()
        if loss_start is None:
            loss_start = tot
        loss_last = tot
        if n_evals in (1, 10, 20, 30, 40):
            print(f"      [seq L-BFGS {objective} N={N} eval={n_evals:2d}] loss={tot:.6f} ({time.perf_counter()-ts:.1f}s)", flush=True)
        return torch.tensor(tot, device=dev, dtype=torch.float32)

    opt.step(closure)

    with torch.no_grad():
        m_out = flu.make_Z_mlp(mlp_init, D)
        m_out.gate_proj.weight[K_t] = (Wg0 + dWg).to(mdtype)
        m_out.up_proj.weight[K_t] = (Wu0 + dWu).to(mdtype)
        m_out.down_proj.weight[:, K_t] = (Wd0 + dWd).to(mdtype)
        flu.apply_deleted_mask_(m_out, D)
        assert flu.verify_deleted_zero(m_out, D) == 0.0

    info = dict(
        objective=objective,
        n_seqs=int(N),
        seq_len=int(T),
        n_evals=int(n_evals),
        loss_start=round(float(loss_start or 0.0), 6),
        loss_end=round(float(loss_last), 6),
        sec=round(time.perf_counter() - ts, 2),
    )
    return m_out, info


def solve_proto_lbfgs_fp32(
    tail_f: flu.Qwen35Layer22Tail,
    W_lm_f32: Optional[torch.Tensor],
    mlp_init: nn.Module,
    proto: Dict,
    mask: Optional[torch.Tensor],
    D: Sequence[int],
    K: Sequence[int],
    max_iter: int = 35,
    bs_tok: int = 512,
) -> Tuple[nn.Module, dict]:
    """Fast exact-fp32 Unified Read+Write on compact single-token blueprints (frozen L23 attn!)."""
    torch.set_grad_enabled(True)
    ts = time.perf_counter()
    dev = tail_f.norm.weight.device
    mdtype = mlp_init.gate_proj.weight.dtype
    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)

    u22_c = proto["u22"][mask] if mask is not None else proto["u22"]
    h23f_c = proto["h23_fixed"][mask] if mask is not None else proto["h23_fixed"]
    P = int(u22_c.shape[0])
    use_kl = (W_lm_f32 is not None) and (proto.get("neg_H_f32") is not None)
    if use_kl:
        nh_c = proto["neg_H_f32"][mask] if mask is not None else proto["neg_H_f32"]
        ew_c = proto["E_w_f32"][mask] if mask is not None else proto["E_w_f32"]
    else:
        hf_c = proto["h_fin_f32"][mask] if mask is not None else proto["h_fin_f32"]

    Wg0 = mlp_init.gate_proj.weight[K_t].detach().float().clone()
    Wu0 = mlp_init.up_proj.weight[K_t].detach().float().clone()
    Wd0 = mlp_init.down_proj.weight[:, K_t].detach().float().clone()

    dWg = torch.zeros_like(Wg0, requires_grad=True)
    dWu = torch.zeros_like(Wu0, requires_grad=True)
    dWd = torch.zeros_like(Wd0, requires_grad=True)
    opt_params = [dWg, dWu, dWd]

    opt = torch.optim.LBFGS(
        opt_params, lr=1.0, max_iter=max_iter, history_size=10, line_search_fn="strong_wolfe",
    )
    loss_start = None
    loss_last = 0.0
    n_evals = 0

    def closure():
        nonlocal loss_start, loss_last, n_evals
        n_evals += 1
        opt.zero_grad(set_to_none=True)
        Wg_c = Wg0 + dWg
        Wu_c = Wu0 + dWu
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
            if use_kl:
                zs = F.linear(ys, W_lm_f32)
                nh_b = nh_c[st:ed].to(device=dev, dtype=torch.float32)
                ew_b = ew_c[st:ed].to(device=dev, dtype=torch.float32)
                loss_b = (nh_b + torch.logsumexp(zs, dim=-1) - (ys * ew_b).sum(dim=-1)).sum() / float(P)
                del zs
            else:
                hf_b = hf_c[st:ed].to(device=dev, dtype=torch.float32)
                loss_b = (ys - hf_b).pow(2).mean(dim=-1).sum() / float(P)
            loss_b.backward()
            tot += float(loss_b.item())
        for p in opt_params:
            if p.grad is not None and not p.grad.is_contiguous():
                p.grad = p.grad.contiguous()
        if loss_start is None:
            loss_start = tot
        loss_last = tot
        if n_evals in (1, 15, 30):
            print(f"      [proto L-BFGS P={P} eval={n_evals:2d}] loss={tot:.6f} ({time.perf_counter()-ts:.1f}s)", flush=True)
        return torch.tensor(tot, device=dev, dtype=torch.float32)

    opt.step(closure)

    with torch.no_grad():
        m_out = flu.make_Z_mlp(mlp_init, D)
        m_out.gate_proj.weight[K_t] = (Wg0 + dWg).to(mdtype)
        m_out.up_proj.weight[K_t] = (Wu0 + dWu).to(mdtype)
        m_out.down_proj.weight[:, K_t] = (Wd0 + dWd).to(mdtype)
        flu.apply_deleted_mask_(m_out, D)
        assert flu.verify_deleted_zero(m_out, D) == 0.0

    info = dict(
        n_proto=int(P),
        n_evals=int(n_evals),
        loss_start=round(float(loss_start or 0.0), 6),
        loss_end=round(float(loss_last), 6),
        sec=round(time.perf_counter() - ts, 2),
    )
    return m_out, info


# =============================================================================
# 3. Local Apple M5 Smoke Gate (`--smoke`)
# =============================================================================
def run_smoke_local(args):
    t0 = time.time()
    set_exact_det()
    dev = flu.pick_best_device(args.device)
    dtype = flu.best_dtype_for(dev)
    pack = flu.load_local_m5_pack(args.pack_dir, dev=dev, dtype=dtype)
    tail = pack["tail"]
    h_det = pack["h_det_128"][:16, :16, :].to(torch.bfloat16)
    D, K = pack["cuts"]["c75p"]["D"], pack["cuts"]["c75p"]["K"]
    d = tail.norm.weight.shape[0]
    W_lm_dummy = torch.randn((512, d), device=dev, dtype=torch.float32) * 0.05

    tail_f = copy.deepcopy(tail).to(device=dev, dtype=torch.float32).eval()
    for p in tail_f.parameters():
        p.requires_grad_(False)

    tc = precompute_fp32_teacher_kl(tail_f, W_lm_dummy, h_det, bs_blk=8, tok_chunk=64)
    print(f"[exp3c-smoke] fp32 Bregman cache OK: id_max_err={tc['id_max_err']:.2e}", flush=True)

    G = flu.compute_raw_gram_fast(tail, h_det, bs=8)
    m_w0 = flu.apply_write_only_swiglu_fast(tail.l22_mlp, G, D, K, ridge=1e-2)
    m1, inf1 = solve_seq_lbfgs_fp32(tail_f, W_lm_dummy, m_w0, h_det, tc, D, K, objective="exact_kl", max_iter=4, bs=8, tok_chunk=64)
    m2, inf2 = solve_seq_lbfgs_fp32(tail_f, W_lm_dummy, m_w0, h_det, tc, D, K, objective="exact_kl", max_iter=4, bs=8, tok_chunk=64)
    diff = max(
        float((m1.gate_proj.weight - m2.gate_proj.weight).abs().max().item()),
        float((m1.up_proj.weight - m2.up_proj.weight).abs().max().item()),
        float((m1.down_proj.weight - m2.down_proj.weight).abs().max().item()),
    )
    assert diff == 0.0, f"Determinism failed: {diff}"
    assert inf1["n_evals"] > 1 and inf1["loss_end"] < inf1["loss_start"], f"L-BFGS stalled: {inf1}"
    assert flu.verify_deleted_zero(m1, D) == 0.0
    print(f"[exp3c-smoke] seq ExactKL OK: evals={inf1['n_evals']} loss {inf1['loss_start']}->{inf1['loss_end']} det={diff:.1e} in {time.time()-t0:.2f}s", flush=True)


# =============================================================================
# 4. Full Cluster Run (Per-Cut Parallelizable, Atomic JSON Saves!)
# =============================================================================
def run_cluster(args):
    t0 = time.time()
    set_exact_det()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mdtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    base = args.data_dir
    cuts_req = [c.strip() for c in args.cuts.split(",") if c.strip()]
    print(f"[exp3c] CERTIFIED TREE-MAP UNIFIED READ+WRITE | dev={dev} dtype={mdtype} cuts={cuts_req}", flush=True)

    tail = flu.load_l22_tail_only(os.path.join(base, "l22_tail_only.pt"), dev=dev, dtype=mdtype)
    W_lm = torch.load(os.path.join(base, "l22_lm_head.pt"), map_location="cpu", weights_only=False)["weight"].to(device=dev, dtype=mdtype)
    bundle = torch.load(os.path.join(base, "eval_bundle.pt"), map_location="cpu", weights_only=False)
    cached_test = torch.load(os.path.join(base, "fast_l22_cache.pt"), map_location="cpu", weights_only=False)
    cuts_all = bundle["cuts"]

    # Load certified Tree-Map stream & compact single-token prototypes
    tm_pack = torch.load(os.path.join(base, "draconian_treemap_l22_hpa.pt"), map_location="cpu", weights_only=False)
    h_pa_all = tm_pack["h_post_attn"]     # (16384, 16, 2048) bf16
    is_A_all = tm_pack["is_half_A"]       # (16384,) bool
    is_B_all = ~is_A_all
    G_flat_A = tm_pack["G_flat_A"].to(dev)
    G_flat_B = tm_pack["G_flat_B"].to(dev)
    G_flat_F = tm_pack["G_flat_full"].to(dev)
    print(f"  Loaded certified Tree-Map stream: {tuple(h_pa_all.shape)} (HalfA={int(is_A_all.sum())}, HalfB={int(is_B_all.sum())})", flush=True)

    protos_blob = torch.load(os.path.join(base, "draconian_treemap_l22_protos.pt"), map_location="cpu", weights_only=False)
    proto_16k = protos_blob["proto_16k"]
    proto_32k = protos_blob["proto_32k"]

    p_diag_all = torch.load(os.path.join(base, "diag_mixed_probes.pt"), map_location="cpu", weights_only=False)["h_post_attn"][:256]

    # Exact locked-bf16 test suite caches + identity check
    teacher_test = {}
    id_kls = {}
    for sn in SUITES:
        teacher_test[sn] = wp.precompute_teacher_kl_for_hpa(
            tail, W_lm, cached_test[sn][0], input_ids_cpu=cached_test[sn][2], bs_blk=16, tok_chunk=512, include_last_tok=False,
        )
        r_id, _ = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], tail.l22_mlp)
        id_kls[sn] = round(float(r_id["kl"]), 6)
        assert abs(r_id["kl"]) < 1e-4, f"Identity KL failed on {sn}: {r_id['kl']}"
    print(f"  [Locked-bf16 Identity KLs]: {id_kls}", flush=True)

    # Precompute locked-bf16 teacher caches FIRST (freeing 3.1 GB raw files before allocating tc_16k!)
    import gc
    prose_raw = torch.load(os.path.join(base, "fast_l22_prose_train.pt"), map_location="cpu", weights_only=False)
    pr_tr_hpa = prose_raw["tr_hpa"][:512].clone()
    pr_hd_hpa = prose_raw["hd_hpa"][:64].clone()
    del prose_raw
    gc.collect()
    div_raw = torch.load(os.path.join(base, "fast_l22_diverse_train.pt"), map_location="cpu", weights_only=False)
    div_idx = torch.cat([torch.arange(k * 512, k * 512 + 128) for k in range(4)], dim=0)
    dv_tr_hpa = div_raw["tr_hpa"][div_idx].clone()
    dv_hd_hpa = div_raw["hd_hpa"][:64].clone()
    del div_raw
    gc.collect()
    pr_tr_tc = wp.precompute_teacher_kl_for_hpa(tail, W_lm, pr_tr_hpa, include_last_tok=False, bs_blk=32, tok_chunk=512)
    pr_hd_tc = wp.precompute_teacher_kl_for_hpa(tail, W_lm, pr_hd_hpa, include_last_tok=False, bs_blk=32, tok_chunk=512)
    dv_tr_tc = wp.precompute_teacher_kl_for_hpa(tail, W_lm, dv_tr_hpa, include_last_tok=False, bs_blk=32, tok_chunk=512)
    dv_hd_tc = wp.precompute_teacher_kl_for_hpa(tail, W_lm, dv_hd_hpa, include_last_tok=False, bs_blk=32, tok_chunk=512)

    # Exact fp32 tail + W_lm_f32 for zero-stall strong_wolfe solves!
    tail_f = copy.deepcopy(tail).to(device=dev, dtype=torch.float32).eval()
    for p in tail_f.parameters():
        p.requires_grad_(False)
    W_lm_f32 = W_lm.float()

    # Precompute exact fp32 teacher Bregman cache ONCE for full 16,384 x 16 & real mixed 256 x 128!
    print("  Precomputing exact fp32 teacher Bregman cache for 16,384 x 16 certified stream...", flush=True)
    tc_16k = precompute_fp32_teacher_kl(tail_f, W_lm_f32, h_pa_all, bs_blk=128, tok_chunk=512)
    print(f"    16k x 16 fp32 cache done in {tc_16k['sec']}s | id_max_err={tc_16k['id_max_err']:.2e}", flush=True)
    tc_diag = precompute_fp32_teacher_kl(tail_f, W_lm_f32, p_diag_all, bs_blk=16, tok_chunk=512)
    print(f"    RealMixed 256x128 fp32 cache done in {tc_diag['sec']}s | id_max_err={tc_diag['id_max_err']:.2e}", flush=True)

    # Index slices for Half A and Half B (ZERO extra 4.3 GB tensor copies!)
    idx_A = torch.nonzero(is_A_all, as_tuple=False).squeeze(1)
    idx_B = torch.nonzero(is_B_all, as_tuple=False).squeeze(1)

    if args.resume and os.path.exists(args.out_json):
        with open(args.out_json, "r") as f:
            results = json.load(f)
        print(f"  [RESUME] Loaded existing results from {args.out_json}", flush=True)
    else:
        results = dict(
            device=str(dev),
            dtype=str(mdtype),
            n_seqs=int(len(h_pa_all)),
            seq_len=16,
            identity_kls=id_kls,
            treemap_cert=tm_pack["sibling_cert"],
            treemap_peer_parity=tm_pack.get("peer_parity"),
            cuts={},
        )

    def save_atomic():
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
        tmp = args.out_json + ".tmp"
        with open(tmp, "w") as f:
            json.dump(results, f, indent=2)
        os.replace(tmp, args.out_json)

    for cut in cuts_req:
        D, K = cuts_all[cut]["D"], cuts_all[cut]["K"]
        print(f"\n==================== CUT {cut} (|D|={len(D)}, |K|={len(K)}) ====================", flush=True)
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

        def grade_method(mA: nn.Module, mB: nn.Module, mF: nn.Module, meta: dict) -> dict:
            scA, scB, scF = eval_rec(mA), eval_rec(mB), eval_rec(mF)
            h4 = 0.5 * (scA["avg_all4"] + scB["avg_all4"])
            h5 = 0.5 * (scA["avg_all5"] + scB["avg_all5"])
            dA = e2f.extract_delta_vs_orig(tail, mA, K)
            dB = e2f.extract_delta_vs_orig(tail, mB, K)
            cos = e2d.delta_cos(dA, dB)
            jf = wp.job_faithfulness_all_suites(tail, mF, cached_test, K, D)
            return dict(
                halfA=scA, halfB=scB, full=scF,
                half_avg_all4=round(h4, 5), half_avg_all5=round(h5, 5),
                creep_all4=round(scF["avg_all4"] - h4, 5),
                creep_all5=round(scF["avg_all5"] - h5, 5),
                split_half_cos=cos,
                job_faithfulness=jf,
                meta=meta,
            )

        cut_res = results["cuts"].setdefault(cut, dict(nD=len(D), nK=len(K), methods={}))

        # --- Method A: Pure Write-Only (`W0_SplitOpt_16k`, 0% kept drift) ---
        m_w0_F, st_w0 = e2f.apply_w0_split_exact_ridge(tail.l22_mlp, G_flat_A, G_flat_B, G_flat_F, D, K)
        lam_h = st_w0["lam_half"]
        m_w0_A = flu.apply_write_only_swiglu_fast(tail.l22_mlp, G_flat_A, D, K, ridge=lam_h)
        m_w0_B = flu.apply_write_only_swiglu_fast(tail.l22_mlp, G_flat_B, D, K, ridge=lam_h)
        if "W0_SplitOpt_16k" not in cut_res["methods"]:
            cut_res["methods"]["W0_SplitOpt_16k"] = grade_method(m_w0_A, m_w0_B, m_w0_F, st_w0)
            save_atomic()
        rA = cut_res["methods"]["W0_SplitOpt_16k"]
        print(f"  [A. W0_SplitOpt_16k    ] all4={rA['full']['avg_all4']*100:5.2f}% all5={rA['full']['avg_all5']*100:5.2f}% weird={rA['full']['weird_stress']*100:5.2f}% | "
              f"creep={rA['creep_all4']*100:+5.2f} pts | cos_d={rA['split_half_cos']['dWd']:.3f}", flush=True)

        # --- Method B: Next-Rung Unified Read+Write (`RW_FlatL23_16k`, NO word-picker) ---
        if "RW_FlatL23_16k" not in cut_res["methods"]:
            m_l23_A, i_l23_A = solve_seq_lbfgs_fp32(tail_f, None, m_w0_A, h_pa_all, tc_16k, D, K, objective="flat_l23", max_iter=35, bs=128, seq_idx=idx_A)
            m_l23_B, i_l23_B = solve_seq_lbfgs_fp32(tail_f, None, m_w0_B, h_pa_all, tc_16k, D, K, objective="flat_l23", max_iter=35, bs=128, seq_idx=idx_B)
            m_l23_F, i_l23_F = solve_seq_lbfgs_fp32(tail_f, None, m_w0_F, h_pa_all, tc_16k, D, K, objective="flat_l23", max_iter=35, bs=128)
            cut_res["methods"]["RW_FlatL23_16k"] = grade_method(m_l23_A, m_l23_B, m_l23_F, dict(A=i_l23_A, B=i_l23_B, F=i_l23_F))
            del m_l23_A, m_l23_B, m_l23_F
            save_atomic()
        rB = cut_res["methods"]["RW_FlatL23_16k"]
        print(f"  [B. RW_FlatL23_16k     ] all4={rB['full']['avg_all4']*100:5.2f}% all5={rB['full']['avg_all5']*100:5.2f}% weird={rB['full']['weird_stress']*100:5.2f}% | "
              f"creep={rB['creep_all4']*100:+5.2f} | cos(g/u/d)={rB['split_half_cos']['dWg']:.2f}/{rB['split_half_cos']['dWu']:.2f}/{rB['split_half_cos']['dWd']:.2f} | "
              f"faith={rB['job_faithfulness']['worst_median']:.4f} (tk={rB['job_faithfulness']['worst_takeovers']})", flush=True)

        # --- Method C: Compact Single-Token Blueprints (`Proto16k` & `Proto32k`, frozen L23 attn!) ---
        m_p32_F = None
        for tag, pr in (("RW_ExactKL_Proto16k", proto_16k), ("RW_ExactKL_Proto32k", proto_32k)):
            if tag not in cut_res["methods"]:
                pmA = pr["is_half_A"]
                pmB = ~pmA
                mA, iA = solve_proto_lbfgs_fp32(tail_f, W_lm_f32, m_w0_A, pr, pmA, D, K, max_iter=35, bs_tok=512)
                mB, iB = solve_proto_lbfgs_fp32(tail_f, W_lm_f32, m_w0_B, pr, pmB, D, K, max_iter=35, bs_tok=512)
                mF, iF = solve_proto_lbfgs_fp32(tail_f, W_lm_f32, m_w0_F, pr, None, D, K, max_iter=35, bs_tok=512)
                cut_res["methods"][tag] = grade_method(mA, mB, mF, dict(A=iA, B=iB, F=iF))
                if tag == "RW_ExactKL_Proto32k":
                    m_p32_F = mF
                del mA, mB
                if tag != "RW_ExactKL_Proto32k":
                    del mF
                save_atomic()
            elif tag == "RW_ExactKL_Proto32k":
                # Only recompute Full Proto32k (~4 min) so Check-1 has m_p32_F
                m_p32_F, _ = solve_proto_lbfgs_fp32(tail_f, W_lm_f32, m_w0_F, pr, None, D, K, max_iter=35, bs_tok=512)
            rC = cut_res["methods"][tag]
            print(f"  [C. {tag:19s}] all4={rC['full']['avg_all4']*100:5.2f}% all5={rC['full']['avg_all5']*100:5.2f}% weird={rC['full']['weird_stress']*100:5.2f}% | "
                  f"creep={rC['creep_all4']*100:+5.2f} | cos(g/u/d)={rC['split_half_cos']['dWg']:.2f}/{rC['split_half_cos']['dWu']:.2f}/{rC['split_half_cos']['dWd']:.2f} | "
                  f"faith={rC['job_faithfulness']['worst_median']:.4f} (tk={rC['job_faithfulness']['worst_takeovers']})", flush=True)

        # --- Method D (MAIN EVENT): Full Exact L=16 Unified Read+Write + Live Word-Picker (ZERO Crutches!) ---
        m_kl_A, i_kl_A = solve_seq_lbfgs_fp32(tail_f, W_lm_f32, m_w0_A, h_pa_all, tc_16k, D, K, objective="exact_kl", max_iter=args.max_iter, bs=args.bs, tok_chunk=512, seq_idx=idx_A)
        m_kl_B, i_kl_B = solve_seq_lbfgs_fp32(tail_f, W_lm_f32, m_w0_B, h_pa_all, tc_16k, D, K, objective="exact_kl", max_iter=args.max_iter, bs=args.bs, tok_chunk=512, seq_idx=idx_B)
        m_kl_F, i_kl_F = solve_seq_lbfgs_fp32(tail_f, W_lm_f32, m_w0_F, h_pa_all, tc_16k, D, K, objective="exact_kl", max_iter=args.max_iter, bs=args.bs, tok_chunk=512)
        cut_res["methods"]["RW_ExactKL_Full16k"] = grade_method(m_kl_A, m_kl_B, m_kl_F, dict(A=i_kl_A, B=i_kl_B, F=i_kl_F))
        rD = cut_res["methods"]["RW_ExactKL_Full16k"]
        print(f"  [D. RW_ExactKL_Full16k ] all4={rD['full']['avg_all4']*100:5.2f}% all5={rD['full']['avg_all5']*100:5.2f}% weird={rD['full']['weird_stress']*100:5.2f}% | "
              f"creep={rD['creep_all4']*100:+5.2f} | cos(g/u/d)={rD['split_half_cos']['dWg']:.2f}/{rD['split_half_cos']['dWu']:.2f}/{rD['split_half_cos']['dWd']:.2f} | "
              f"faith={rD['job_faithfulness']['worst_median']:.4f} (tk={rD['job_faithfulness']['worst_takeovers']}) [{i_kl_F['sec']}s]", flush=True)

        # Zero-extra-compute checks from the exact same Half-A & Half-B solves (0.2s each!)
        m_bag, st_bag = e2f.combine_split_wiener_exact(tail, m_w0_F, m_kl_A, m_kl_B, D, K, filter_mode="split_bag_avg")
        m_wn, st_wn = e2f.combine_split_wiener_exact(tail, m_w0_F, m_kl_A, m_kl_B, D, K, filter_mode="per_neuron")
        cut_res["methods"]["RW_ExactKL_Full16k_SplitBag"] = dict(
            full=eval_rec(m_bag), job_faithfulness=wp.job_faithfulness_all_suites(tail, m_bag, cached_test, K, D), stats=st_bag,
        )
        cut_res["methods"]["RW_ExactKL_Full16k_SplitWiener"] = dict(
            full=eval_rec(m_wn), job_faithfulness=wp.job_faithfulness_all_suites(tail, m_wn, cached_test, K, D), stats=st_wn,
        )
        print(f"  [D+. SplitBag / Wiener ] Bag={cut_res['methods']['RW_ExactKL_Full16k_SplitBag']['full']['avg_all4']*100:5.2f}% (all5={cut_res['methods']['RW_ExactKL_Full16k_SplitBag']['full']['avg_all5']*100:5.2f}%) | "
              f"Wiener={cut_res['methods']['RW_ExactKL_Full16k_SplitWiener']['full']['avg_all4']*100:5.2f}% (all5={cut_res['methods']['RW_ExactKL_Full16k_SplitWiener']['full']['avg_all5']*100:5.2f}%)", flush=True)

        # Save winning zero-crutch checkpoint for future adversarial review session!
        ckpt_p = os.path.join(base, f"ckpt_treemap_rw_{cut}.pt")
        torch.save(dict(
            cut=cut, D=D, K=K,
            state_dict={k: v.cpu() for k, v in m_kl_F.state_dict().items()},
            scores=rD["full"],
            creep_all4=rD["creep_all4"],
            split_half_cos=rD["split_half_cos"],
        ), ckpt_p)
        del m_kl_A, m_kl_B, m_bag, m_wn
        save_atomic()

        # --- Method E: Real Mixed-Text Diagnostic (exact same fp32 solver on 256 x 128 real text!) ---
        G_diag = flu.compute_raw_gram_fast(tail, p_diag_all, bs=32)
        m_w0_diag = flu.apply_write_only_swiglu_fast(tail.l22_mlp, G_diag, D, K, ridge=1e-2)
        m_diag_rw, i_diag = solve_seq_lbfgs_fp32(tail_f, W_lm_f32, m_w0_diag, p_diag_all, tc_diag, D, K, objective="exact_kl", max_iter=35, bs=16, tok_chunk=512)
        sc_diag = eval_rec(m_diag_rw)
        jf_diag = wp.job_faithfulness_all_suites(tail, m_diag_rw, cached_test, K, D)
        cut_res["methods"]["Diag_RealMixed256_RW_ExactKL"] = dict(full=sc_diag, job_faithfulness=jf_diag, meta=i_diag)
        print(f"  [E. RealMixed256 RW    ] all4={sc_diag['avg_all4']*100:5.2f}% all5={sc_diag['avg_all5']*100:5.2f}% weird={sc_diag['weird_stress']*100:5.2f}% | "
              f"faith={jf_diag['worst_median']:.4f} (tk={jf_diag['worst_takeovers']})", flush=True)
        del m_w0_diag, m_diag_rw, G_diag
        save_atomic()

        # --- Check-1 Smoking-Gun Test (200-step English-Prose-Only Training!) ---
        print("  --- Check-1 Smoking-Gun (English-Prose-Only Training -> Unseen Code/Math/Foreign) ---", flush=True)
        ck1 = {}
        for tag, m_start in (
            ("W0_SplitOpt_16k", m_w0_F),
            ("RW_ExactKL_Proto32k", m_p32_F),
            ("RW_ExactKL_Full16k", m_kl_F),
        ):
            sc0 = eval_rec(m_start)
            m_tr, tr_inf = wp.fast_train_tail_kl(
                tail, W_lm, m_start,
                pr_tr_hpa, pr_tr_tc["neg_H_t"], pr_tr_tc["E_w_t"],
                pr_hd_hpa, pr_hd_tc["neg_H_t"], pr_hd_tc["E_w_t"],
                D, K, n_steps=args.check1_steps, bs=8, lr_grid=(1e-2, 3e-2, 9e-2, 2.7e-1),
            )
            scf = eval_rec(m_tr)
            ck1[tag] = dict(
                step0=sc0, final=scf, info=tr_inf,
                prose_climb=round(scf["prose"] - sc0["prose"], 5),
                unseen3_climb=round(scf["avg_non_prose3"] - sc0["avg_non_prose3"], 5),
                code_climb=round(scf["code"] - sc0["code"], 5),
                math_climb=round(scf["math"] - sc0["math"], 5),
                foreign_climb=round(scf["foreign_struct"] - sc0["foreign_struct"], 5),
                weird_climb=round(scf["weird_stress"] - sc0["weird_stress"], 5),
            )
            print(f"    Check-1 {tag:22s}: Prose {sc0['prose']*100:5.2f}%->{scf['prose']*100:5.2f}% ({ck1[tag]['prose_climb']*100:+5.2f}) | "
                  f"Unseen3 {sc0['avg_non_prose3']*100:5.2f}%->{scf['avg_non_prose3']*100:5.2f}% ({ck1[tag]['unseen3_climb']*100:+5.2f} pts: "
                  f"Code {ck1[tag]['code_climb']*100:+.2f}, Math {ck1[tag]['math_climb']*100:+.2f}, Fgn {ck1[tag]['foreign_climb']*100:+.2f})", flush=True)
            del m_tr
        cut_res["check1_prose_only"] = ck1
        save_atomic()

        # --- Converged Diverse-Text Ceiling (400 Muon steps, identical Layer-22 K wires) ---
        m_div, div_inf = wp.fast_train_tail_kl(
            tail, W_lm, m_kl_F,
            dv_tr_hpa, dv_tr_tc["neg_H_t"], dv_tr_tc["E_w_t"],
            dv_hd_hpa, dv_hd_tc["neg_H_t"], dv_hd_tc["E_w_t"],
            D, K, n_steps=args.diverse_steps, bs=8, lr_grid=(1e-2, 3e-2, 9e-2, 2.7e-1),
        )
        sc_div = eval_rec(m_div)
        cut_res["diverse_trained_ceiling"] = dict(scores=sc_div, info=div_inf, n_steps=args.diverse_steps)
        print(f"  [Diverse-Text Ceiling ({args.diverse_steps} steps)] all4={sc_div['avg_all4']*100:5.2f}% all5={sc_div['avg_all5']*100:5.2f}% weird={sc_div['weird_stress']*100:5.2f}%", flush=True)
        del m_div

        # --- 4-Part Milestone-1 Scorecard Summary ---
        sc_main = rD["full"]
        scorecard = dict(
            cut=cut,
            zero_noise_filter_crutches=True,
            w0_all4=rA["full"]["avg_all4"],
            rw_flatl23_all4=rB["full"]["avg_all4"],
            rw_proto32k_all4=cut_res["methods"]["RW_ExactKL_Proto32k"]["full"]["avg_all4"],
            rw_full16k_all4=sc_main["avg_all4"],
            rw_full16k_all5=sc_main["avg_all5"],
            rw_full16k_weird=sc_main["weird_stress"],
            creep_half_to_full_all4=rD["creep_all4"],
            creep_half_to_full_all5=rD["creep_all5"],
            split_half_cos=rD["split_half_cos"],
            job_faithfulness_worst_med=rD["job_faithfulness"]["worst_median"],
            job_faithfulness_worst_takeovers=rD["job_faithfulness"]["worst_takeovers"],
            real_mixed256_all4=sc_diag["avg_all4"],
            real_mixed256_all5=sc_diag["avg_all5"],
            real_mixed256_weird=sc_diag["weird_stress"],
            margin_vs_real_all4=round(sc_main["avg_all4"] - sc_diag["avg_all4"], 5),
            margin_vs_real_all5=round(sc_main["avg_all5"] - sc_diag["avg_all5"], 5),
            diverse_trained_all4=sc_div["avg_all4"],
            diverse_trained_all5=sc_div["avg_all5"],
            pct_diverse_all4_swallowed=round(sc_main["avg_all4"] / max(sc_div["avg_all4"], 1e-9), 4),
            pct_diverse_all5_swallowed=round(sc_main["avg_all5"] / max(sc_div["avg_all5"], 1e-9), 4),
            check1_unseen_climb_w0=ck1["W0_SplitOpt_16k"]["unseen3_climb"],
            check1_unseen_climb_proto32k=ck1["RW_ExactKL_Proto32k"]["unseen3_climb"],
            check1_unseen_climb_full16k=ck1["RW_ExactKL_Full16k"]["unseen3_climb"],
        )
        cut_res["scorecard"] = scorecard
        print("  [4-PART SCORECARD]:", json.dumps(scorecard, indent=2), flush=True)
        del m_w0_A, m_w0_B, m_w0_F, m_p32_F, m_kl_F
        save_atomic()

    results["elapsed_sec"] = round(time.time() - t0, 1)
    save_atomic()
    print(f"\n[exp3c] ALL DONE in {results['elapsed_sec']}s -> {args.out_json}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--pack_dir", default="research/clean/neurons/m1_llm/local_pack")
    ap.add_argument("--data_dir", default="/tmp/gpu_scratch/m1_llm")
    ap.add_argument("--out_json", default="/tmp/gpu_scratch/m1_llm/exp3c_treemap_rw.json")
    ap.add_argument("--cuts", default="c37p")
    ap.add_argument("--max_iter", type=int, default=30)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--check1_steps", type=int, default=200)
    ap.add_argument("--diverse_steps", type=int, default=400)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    if args.smoke:
        run_smoke_local(args)
    else:
        run_cluster(args)


if __name__ == "__main__":
    main()
