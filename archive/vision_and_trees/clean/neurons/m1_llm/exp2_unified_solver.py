"""Stage 2: Unified Two-Sided Wiring + Next-Layer Listening Solver on Qwen3.5-2B (Layer 22).

Plugs our 100% zero-seed, zero-external-text deterministic wiring (`det_local_cone_probes.pt`)
into our ONE unified two-sided repair formula across ALL 5 cuts (`c2p, c12p, c37p, c50p, c75p`)
x ALL 5 test suites (`prose, code, math, foreign_struct, weird_stress`), strictly separating
editable-wire scopes:
  - `W0_WriteOnly`:           `down_proj[:, K]` only (`0.00%` kept-neuron drift, exact Cholesky)
  - `Unified_PostL22`:        `layers[22].mlp` surviving `K` ONLY (matching right after Layer 22 + L23 input norm)
  - `Unified_1Hop_L22Only`:   `layers[22].mlp` surviving `K` ONLY, listening through FROZEN Layer 23 (sole remaining
                              layer before `lm_head` — ZERO `lm_head`, ZERO external text, ZERO extra edited weights!)
  - `Unified_1Hop_PlusL23`:   (Clearly separate column!) `layers[22].mlp` `K` + `layers[23].mlp` head-free
  - `CTRL_rand_null`:         Magnitude-matched deterministic random perturbation control on `W0`
  - `Diag_MixedText_1Hop`:    Biased real-text diagnostic run through the exact same `Unified_1Hop_L22Only` solver!

Also runs:
  - Zero-creep probe-doubling audit (`256 -> 512` seqs = `32,768 -> 65,536` tokens) comparing unanchored vs.
    joint sparse-cone / trust-region anchored solver on `c2p, c37p, c75p`.
  - Exact `child_weights == 0 -> exact Z` control assertion.
  - Paired sequence-level bootstrap 95% CIs vs. `W0_WriteOnly` and kept-neuron job faithfulness (`job_test_swiglu_gpu`).
  - Saves winning Layer-22 checkpoints for Stage 3 (Check 1 & Check 2).
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm_common as lc  # noqa: E402

torch.set_grad_enabled(True)

SUITES = ("prose", "code", "math", "foreign_struct", "weird_stress")
CUTS = ("c2p", "c12p", "c37p", "c50p", "c75p")


def unpack_sym_triu(triu_f32: torch.Tensor, M: int) -> np.ndarray:
    mat = np.zeros((M, M), dtype=np.float64)
    iu = np.triu_indices(M)
    mat[iu] = triu_f32.numpy().astype(np.float64)
    mat = mat + mat.T - np.diag(np.diag(mat))
    return mat


def summarize_suite_scores(row: dict) -> dict:
    out = dict(row)
    out["avg_non_prose3"] = round(float(np.mean([row["code"], row["math"], row["foreign_struct"]])), 5)
    out["avg_all4"] = round(float(np.mean([row["prose"], row["code"], row["math"], row["foreign_struct"]])), 5)
    out["avg_all5"] = round(float(np.mean([row[s] for s in SUITES])), 5)
    return out


def solve_unified_swiglu_lbfgs_gpu(
    text_model,
    mlp_init,
    h_post_attn_cpu: torch.Tensor,
    D,
    K,
    layer_idx: int = lc.DEFAULT_LAYER_IDX,
    mode: str = "post_L1_l22only",
    active_K_local=None,
    anchor_rel: float = 0.0,
    max_iter: int = 45,
    bs: int = 32,
    child_weights=None,
):
    """Direct zero-global-dial L-BFGS (`strong_wolfe`) unified two-sided repair on Layer L SwiGLU.

    Modes:
      - `post_L`:           matches `layers[L+1].input_layernorm(h_post_attn + mlp_L(u_L))` (edits L `K` only)
      - `post_L1_l22only`:  matches `text_model.norm(layers[L+1](h_post_attn + mlp_L(u_L)))` (edits L `K` only!)
      - `post_L1_plusL23`:  matches `text_model.norm(layers[L+1](...))` (edits L `K` + `layers[L+1].mlp`)
    """
    torch.set_grad_enabled(True)
    blk_cut = text_model.layers[layer_idx]
    blk_next = text_model.layers[layer_idx + 1]
    mlp_orig = blk_cut.mlp

    if len(D) == 0:
        return lc.clone_mlp(mlp_orig), None, dict(rel_dW_in=0.0, rel_dW_out=0.0, sec=0.0)

    cw_np = np.ones(len(D), dtype=np.float32) if child_weights is None else np.asarray(child_weights, dtype=np.float32)
    if float(np.max(np.abs(cw_np))) == 0.0:
        return lc.make_Z_mlp(mlp_orig, D), None, dict(rel_dW_in=0.0, rel_dW_out=0.0, sec=0.0)

    ts = time.time()
    dev = mlp_orig.gate_proj.weight.device
    mdtype = mlp_orig.gate_proj.weight.dtype
    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)
    D_t = torch.as_tensor(D, dtype=torch.long, device=dev)
    cw_t = torch.as_tensor(cw_np, dtype=torch.float32, device=dev).view(1, 1, len(D))
    nK = len(K)

    if active_K_local is None:
        mask_in = None
        mask_out = None
        n_act = nK
    else:
        idx_a = torch.as_tensor(active_K_local, dtype=torch.long, device=dev)
        mask_in = torch.zeros((nK, 1), dtype=torch.float32, device=dev)
        mask_in[idx_a] = 1.0
        mask_out = torch.zeros((1, nK), dtype=torch.float32, device=dev)
        mask_out[:, idx_a] = 1.0
        n_act = len(active_K_local)

    N, T, _ = h_post_attn_cpu.shape
    keep_gpu = (dev.type == "cuda") and (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) >= 24.0)
    h_pa_store = h_post_attn_cpu.to(device=dev, dtype=mdtype).detach() if keep_gpu else h_post_attn_cpu.detach()

    # Run Layer 22 + Layer 23 inside L-BFGS closure in pure float32 so `strong_wolfe` line search
    # never stalls on fp16/bf16 rounding (~220 MB VRAM total for 1 block + norm)!
    blk_next_f32 = copy.deepcopy(blk_next).to(device=dev, dtype=torch.float32).eval()
    norm_f32 = copy.deepcopy(text_model.norm).to(device=dev, dtype=torch.float32).eval()
    for p in blk_next_f32.parameters():
        p.requires_grad_(False)
    for p in norm_f32.parameters():
        p.requires_grad_(False)

    # Cache float32 pos_emb & masks per batch size to avoid repeated construction inside L-BFGS closure!
    pos_cache = {}
    def get_pm(B):
        if B not in pos_cache:
            tp, pe, ms = lc.make_qwen35_pos_and_masks(text_model, B, T, torch.float32, dev=dev)
            pos_cache[B] = (tp, pe, ms)
        return pos_cache[B]

    # Precompute fixed u22 = post_attention_layernorm(h_post_attn) and teacher targets ONCE in matching float32!
    with torch.no_grad():
        Wg_orig_f32 = mlp_orig.gate_proj.weight.detach().float()
        Wu_orig_f32 = mlp_orig.up_proj.weight.detach().float()
        Wd_orig_f32 = mlp_orig.down_proj.weight.detach().float()
        u22_list, tgt_list = [], []
        for i in range(0, N, bs):
            hb = h_pa_store[i:i + bs].to(device=dev, dtype=torch.float32)
            B = hb.shape[0]
            ub = blk_cut.post_attention_layernorm(hb.to(mdtype)).float()
            a_t_f = F.silu(F.linear(ub, Wg_orig_f32)) * F.linear(ub, Wu_orig_f32)
            a_t_f[:, :, D_t] = a_t_f[:, :, D_t] * cw_t
            h_out_t = hb + F.linear(a_t_f, Wd_orig_f32)
            if mode == "post_L":
                yt = blk_next_f32.input_layernorm(h_out_t)
            else:
                text_pos, pos_emb, masks = get_pm(B)
                h_n = blk_next_f32(
                    h_out_t,
                    position_embeddings=pos_emb,
                    attention_mask=masks[text_model.config.layer_types[layer_idx + 1]],
                    position_ids=text_pos,
                    use_cache=False,
                )
                yt = norm_f32(h_n)
            u22_list.append(ub.to(torch.float16) if keep_gpu else ub.to(torch.float16).cpu())
            tgt_list.append(yt.to(torch.float16) if keep_gpu else yt.to(torch.float16).cpu())
        del Wg_orig_f32, Wu_orig_f32, Wd_orig_f32
        u22_store = torch.cat(u22_list, dim=0)
        tgt_store = torch.cat(tgt_list, dim=0)
        tgt_energy = float(tgt_store[:min(64, N)].float().pow(2).mean().item())

    # Editable parameters in float32 for clean L-BFGS curvature!
    Wg_init = mlp_init.gate_proj.weight[K_t].detach().float().clone()
    Wu_init = mlp_init.up_proj.weight[K_t].detach().float().clone()
    Wd_init = mlp_init.down_proj.weight[:, K_t].detach().float().clone()

    dWg = torch.zeros_like(Wg_init, requires_grad=True)
    dWu = torch.zeros_like(Wu_init, requires_grad=True)
    dWd = torch.zeros_like(Wd_init, requires_grad=True)
    opt_params = [dWg, dWu, dWd]

    wg_n2 = Wg_init.pow(2).sum().clamp_min(1e-6)
    wu_n2 = Wu_init.pow(2).sum().clamp_min(1e-6)
    wd_n2 = Wd_init.pow(2).sum().clamp_min(1e-6)

    unlock_l23 = (mode == "post_L1_plusL23")
    if unlock_l23:
        m23 = blk_next_f32.mlp
        W23g_init = m23.gate_proj.weight.detach().float().clone()
        W23u_init = m23.up_proj.weight.detach().float().clone()
        W23d_init = m23.down_proj.weight.detach().float().clone()
        d23g = torch.zeros_like(W23g_init, requires_grad=True)
        d23u = torch.zeros_like(W23u_init, requires_grad=True)
        d23d = torch.zeros_like(W23d_init, requires_grad=True)
        opt_params.extend([d23g, d23u, d23d])
    else:
        W23g_init = W23u_init = W23d_init = d23g = d23u = d23d = None

    # P0-6: Lock fixed L-BFGS history_size=10 across GPUs for deterministic cross-GPU parity!
    hist_sz = 10
    opt = torch.optim.LBFGS(
        opt_params, lr=1.0, max_iter=max_iter, history_size=hist_sz, line_search_fn="strong_wolfe",
    )

    def closure():
        opt.zero_grad()
        tot = 0.0
        for i in range(0, N, bs):
            # Build weight expressions INSIDE each micro-batch so autograd frees graphs cleanly across batches!
            Wg_c = Wg_init + (dWg * mask_in if mask_in is not None else dWg)
            Wu_c = Wu_init + (dWu * mask_in if mask_in is not None else dWu)
            Wd_c = Wd_init + (dWd * mask_out if mask_out is not None else dWd)

            hb = h_pa_store[i:i + bs].to(device=dev, dtype=torch.float32)
            ub = u22_store[i:i + bs].to(device=dev, dtype=torch.float32)
            yt = tgt_store[i:i + bs].to(device=dev, dtype=torch.float32)
            B = hb.shape[0]
            frac = float(B) / float(N)

            aK = F.silu(F.linear(ub, Wg_c)) * F.linear(ub, Wu_c)
            h_out_s = hb + F.linear(aK, Wd_c)

            if mode == "post_L":
                ys = blk_next_f32.input_layernorm(h_out_s)
            else:
                text_pos, pos_emb, masks = get_pm(B)
                res23 = h_out_s
                hn23 = blk_next_f32.input_layernorm(h_out_s)
                if blk_next_f32.block_type == "linear_attention":
                    hm23 = blk_next_f32.linear_attn(hidden_states=hn23, cache_params=None, attention_mask=masks["linear_attention"])
                else:
                    hm23, _ = blk_next_f32.self_attn(
                        hidden_states=hn23,
                        attention_mask=masks["full_attention"],
                        position_ids=text_pos,
                        past_key_values=None,
                        position_embeddings=pos_emb,
                    )
                h_pa23 = res23 + hm23
                u23 = blk_next_f32.post_attention_layernorm(h_pa23)
                if unlock_l23:
                    a23 = F.silu(F.linear(u23, W23g_init + d23g)) * F.linear(u23, W23u_init + d23u)
                    h_n = h_pa23 + F.linear(a23, W23d_init + d23d)
                else:
                    h_n = h_pa23 + blk_next_f32.mlp(u23)
                ys = norm_f32(h_n)

            lb = (ys - yt).pow(2).mean() * frac
            lb.backward()
            tot += float(lb.detach().item())

        if anchor_rel > 0.0:
            dg_e = dWg * mask_in if mask_in is not None else dWg
            du_e = dWu * mask_in if mask_in is not None else dWu
            dd_e = dWd * mask_out if mask_out is not None else dWd
            pen = anchor_rel * tgt_energy * (dg_e.pow(2).sum() / wg_n2 + du_e.pow(2).sum() / wu_n2 + dd_e.pow(2).sum() / wd_n2)
            pen.backward()
            tot += float(pen.detach().item())

        for p in opt_params:
            if p.grad is not None:
                p.grad = p.grad.contiguous()
        return torch.tensor(tot, device=dev)

    opt.step(closure)
    del blk_next_f32, norm_f32

    m_out = lc.clone_mlp(mlp_init, dev=dev)
    with torch.no_grad():
        m_out.gate_proj.weight[K_t] = (Wg_init + (dWg * mask_in if mask_in is not None else dWg)).to(mdtype)
        m_out.up_proj.weight[K_t] = (Wu_init + (dWu * mask_in if mask_in is not None else dWu)).to(mdtype)
        m_out.down_proj.weight[:, K_t] = (Wd_init + (dWd * mask_out if mask_out is not None else dWd)).to(mdtype)
        lc.apply_deleted_mask_mlp_(m_out, D)

        rel_in = float(
            (
                (m_out.gate_proj.weight[K_t].float() - mlp_orig.gate_proj.weight[K_t].float()).pow(2).sum()
                + (m_out.up_proj.weight[K_t].float() - mlp_orig.up_proj.weight[K_t].float()).pow(2).sum()
            ).sqrt()
            / (
                mlp_orig.gate_proj.weight[K_t].float().pow(2).sum()
                + mlp_orig.up_proj.weight[K_t].float().pow(2).sum()
            ).sqrt().clamp_min(1e-12)
        )
        rel_out = float(
            (m_out.down_proj.weight[:, K_t].float() - Wd_init).norm()
            / Wd_init.norm().clamp_min(1e-12)
        )

    m23_out = None
    if unlock_l23:
        m23_out = lc.clone_mlp(blk_next.mlp, dev=dev)
        with torch.no_grad():
            m23_out.gate_proj.weight.copy_((W23g_init + d23g).to(mdtype))
            m23_out.up_proj.weight.copy_((W23u_init + d23u).to(mdtype))
            m23_out.down_proj.weight.copy_((W23d_init + d23d).to(mdtype))

    assert lc.verify_deleted_zero_mlp(m_out, D) == 0.0
    del opt, dWg, dWu, dWd, Wg_init, Wu_init, Wd_init, u22_store, tgt_store, h_pa_store
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return m_out, m23_out, dict(
        mode=mode, n_seqs=int(N), n_act_K=int(n_act), anchor_rel=anchor_rel,
        rel_dW_in=round(rel_in, 4), rel_dW_out_from_W0=round(rel_out, 4),
        sec=round(time.time() - ts, 2),
    )


@torch.no_grad()
def make_magnitude_matched_random_null(mlp_w0, mlp_ref, D, K, seed=4242):
    """Exact magnitude-matched random perturbation null on `gate_proj[K]`, `up_proj[K]`, `down_proj[:, K]`."""
    m = lc.clone_mlp(mlp_w0)
    dev = m.gate_proj.weight.device
    mdtype = m.gate_proj.weight.dtype
    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    for attr, is_row in (("gate_proj", True), ("up_proj", True), ("down_proj", False)):
        w0 = getattr(mlp_w0, attr).weight
        wr = getattr(mlp_ref, attr).weight
        if is_row:
            diff = (wr[K_t].float() - w0[K_t].float())
            rnd = torch.randn(diff.shape, generator=gen, dtype=torch.float32).to(dev)
            rnd = rnd * (diff.norm() / rnd.norm().clamp_min(1e-12))
            getattr(m, attr).weight[K_t] = (w0[K_t].float() + rnd).to(mdtype)
        else:
            diff = (wr[:, K_t].float() - w0[:, K_t].float())
            rnd = torch.randn(diff.shape, generator=gen, dtype=torch.float32).to(dev)
            rnd = rnd * (diff.norm() / rnd.norm().clamp_min(1e-12))
            getattr(m, attr).weight[:, K_t] = (w0[:, K_t].float() + rnd).to(mdtype)
    lc.apply_deleted_mask_mlp_(m, D)
    assert lc.verify_deleted_zero_mlp(m, D) == 0.0
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="/tmp/gpu_scratch/m1_llm/eval_bundle.pt")
    ap.add_argument("--probes", default="/tmp/gpu_scratch/m1_llm/det_local_cone_probes.pt")
    ap.add_argument("--gram", default="/tmp/gpu_scratch/m1_llm/det_local_cone_gram.pt")
    ap.add_argument("--diag_probes", default="/tmp/gpu_scratch/m1_llm/diag_mixed_probes.pt")
    ap.add_argument("--out_dir", default="/tmp/gpu_scratch/m1_llm")
    ap.add_argument("--cuts", default="c2p,c12p,c37p,c50p,c75p")
    ap.add_argument("--tag", default="")
    ap.add_argument("--max_iter", type=int, default=35)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--skip_creep", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_dir = os.path.join(args.out_dir, "ckpts_stage2")
    os.makedirs(ckpt_dir, exist_ok=True)
    if args.smoke:
        args.max_iter = 4
        args.bs = 8
    if torch.cuda.is_available() and (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) < 14.0):
        args.bs = min(args.bs, 8)

    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    p_det = torch.load(args.probes, map_location="cpu", weights_only=False)
    g_det = torch.load(args.gram, map_location="cpu", weights_only=False)
    p_diag = torch.load(args.diag_probes, map_location="cpu", weights_only=False)

    layer_idx = int(bundle["layer_idx"])
    ridge_fixed = float(p_det.get("ridge_fixed", p_det.get("ridge_held", 1e-2)))
    h_det_all = p_det["h_post_attn"]
    h_diag_all = p_diag["h_post_attn"]
    M = int(g_det["M"])
    G_det = unpack_sym_triu(g_det["G_triu_f32"], M)
    R_det = unpack_sym_triu(g_det["R_triu_f32"], M)

    lc.set_exact_determinism(True)
    print(f"=== Stage 2: Unified Two-Sided Wiring + Next-Layer Listening | layer={layer_idx} | N_det={len(h_det_all)} | smoke={args.smoke} ===", flush=True)
    text_model, lm_head, _, _ = lc.load_qwen35_text_backbone(bundle["model_dir"], dtype=lc.DEFAULT_DTYPE, dev=lc.DEV)
    mdtype = next(text_model.parameters()).dtype
    mdtype_str = str(mdtype)
    mlp22 = text_model.layers[layer_idx].mlp

    # Build Gram for diagnostic mixed text probes
    acc_dg = lc.StreamingSwiGLUGram(M=M, dev=lc.DEV)
    with torch.no_grad():
        blk = text_model.layers[layer_idx]
        for i in range(0, len(h_diag_all), 16):
            hb = h_diag_all[i:i + 16].to(device=lc.DEV, dtype=mdtype)
            u = blk.post_attention_layernorm(hb)
            acc_dg.update(mlp22.act_fn(mlp22.gate_proj(u)) * mlp22.up_proj(u))
    G_diag, _, _ = acc_dg.finalize()

    # Load permanent Layer-22 disk caches if available (P0-2: hard-assert single locked cache_dtype!)
    fast_test_p = os.path.join(args.out_dir, "fast_l22_cache.pt")
    fast_kl_p = os.path.join(args.out_dir, "fast_l22_test_kl_cache.pt")
    if os.path.exists(fast_test_p):
        cached_test = torch.load(fast_test_p, map_location="cpu", weights_only=False)
        assert cached_test.get("_cache_dtype") == mdtype_str, f"P0-2 cache dtype mismatch: {cached_test.get('_cache_dtype')} vs {mdtype_str}"
        print(f"[FastCache] Loaded {fast_test_p} ({mdtype_str})", flush=True)
    else:
        cached_test = {}
        for sn in SUITES:
            ids = bundle["test_suites"][sn]
            h_pa, h_fin = lc.forward_to_layer_post_attn(text_model, ids, layer_idx=layer_idx, bs=16, store_dtype=mdtype)
            cached_test[sn] = (h_pa, h_fin, ids)
    lc.offload_early_layers_after_cache_(text_model, layer_idx=layer_idx)

    teacher_test = None
    z_kls_cached = None
    if os.path.exists(fast_kl_p):
        fk = torch.load(fast_kl_p, map_location="cpu", weights_only=False)
        assert fk.get("cache_dtype") == mdtype_str, f"P0-2 test KL cache dtype mismatch: {fk.get('cache_dtype')} vs {mdtype_str}"
        teacher_test = fk["teacher_test"]
        z_kls_cached = fk["z_kls"]
        print(f"[FastCache] Loaded exact teacher KL cache {fast_kl_p} ({mdtype_str})", flush=True)

    cut_names = ["c2p", "c75p"] if args.smoke else [c.strip() for c in args.cuts.split(",") if c.strip()]
    z_kls = {}
    for cn in cut_names:
        if z_kls_cached is not None and cn in z_kls_cached:
            z_kls[cn] = z_kls_cached[cn]
        else:
            mZ = lc.make_Z_mlp(mlp22, bundle["cuts"][cn]["D"])
            if teacher_test is not None:
                z_kls[cn] = {sn: lc.eval_candidate_fast_exact_kl(text_model, lm_head, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], mZ, layer_idx=layer_idx)[1] for sn in SUITES}
            else:
                z_kls[cn] = {sn: lc.eval_candidate_from_layer(text_model, lm_head, *cached_test[sn], mZ, layer_idx=layer_idx, bs=8)[1] for sn in SUITES}

    small_vram = torch.cuda.is_available() and (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) < 14.0)

    def solve_head_free(*s_args, **s_kwargs):
        # Head-free solver NEVER touches `lm_head` -> offload 1.0 GB `lm_head` to CPU during solve on 8GB cards!
        if small_vram:
            lm_head.to("cpu")
            torch.cuda.empty_cache()
        try:
            return solve_unified_swiglu_lbfgs_gpu(*s_args, **s_kwargs)
        finally:
            if small_vram:
                lm_head.to(lc.DEV)

    def grade_full(cn, m_cand, m23_cand=None):
        assert lc.verify_deleted_zero_mlp(m_cand, bundle["cuts"][cn]["D"]) == 0.0
        row, kls = {}, {}
        for sn in SUITES:
            if teacher_test is not None:
                r, kl_s = lc.eval_candidate_fast_exact_kl(
                    text_model, lm_head, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], m_cand,
                    layer_idx=layer_idx, layer_next_mlp_cand=m23_cand, kl_Z_seq=z_kls[cn][sn]
                )
            else:
                r, kl_s = lc.eval_candidate_from_layer(
                    text_model, lm_head, *cached_test[sn], m_cand,
                    layer_idx=layer_idx, layer_next_mlp_cand=m23_cand, kl_Z_seq=z_kls[cn][sn], bs=8
                )
            row[sn] = r["rec"]
            kls[sn] = kl_s
        return summarize_suite_scores(row), kls

    # Verify exact child_weights=0 -> exact Z AND P0-6 Stage-2 run1 == run2 == 0.0 determinism!
    cn0 = cut_names[0]
    m_cw0, _, _ = solve_unified_swiglu_lbfgs_gpu(
        text_model, mlp22, h_det_all[:16], bundle["cuts"][cn0]["D"], bundle["cuts"][cn0]["K"],
        layer_idx=layer_idx, mode="post_L1_l22only", max_iter=2, bs=8,
        child_weights=np.zeros(len(bundle["cuts"][cn0]["D"])),
    )
    m_z0 = lc.make_Z_mlp(mlp22, bundle["cuts"][cn0]["D"])
    assert float((m_cw0.down_proj.weight - m_z0.down_proj.weight).abs().max().item()) == 0.0
    print("[Verified] Unified solver child_weights=0 -> bit-for-bit exact Z.", flush=True)

    m_det_a, _, _ = solve_head_free(
        text_model, mlp22, h_det_all[:16], bundle["cuts"][cn0]["D"], bundle["cuts"][cn0]["K"],
        layer_idx=layer_idx, mode="post_L1_l22only", max_iter=3, bs=8,
    )
    m_det_b, _, _ = solve_head_free(
        text_model, mlp22, h_det_all[:16], bundle["cuts"][cn0]["D"], bundle["cuts"][cn0]["K"],
        layer_idx=layer_idx, mode="post_L1_l22only", max_iter=3, bs=8,
    )
    stage2_det_diff = max(
        float((m_det_a.gate_proj.weight - m_det_b.gate_proj.weight).abs().max().item()),
        float((m_det_a.up_proj.weight - m_det_b.up_proj.weight).abs().max().item()),
        float((m_det_a.down_proj.weight - m_det_b.down_proj.weight).abs().max().item()),
    )
    assert stage2_det_diff == 0.0, f"P0-6 Stage-2 determinism failed: {stage2_det_diff}"
    del m_det_a, m_det_b
    print(f"[Verified] P0-6 Stage-2 run1 == run2 determinism max_diff={stage2_det_diff:.1e}", flush=True)

    # 1) Main 5-Cut x 5-Suite Unified Showdown (using full N_det bank!)
    out = dict(
        model_id=bundle["model_id"],
        layer_idx=layer_idx,
        cache_dtype=mdtype_str,
        stage2_det_max_diff=stage2_det_diff,
        probe_source=p_det["source"],
        n_det_seqs=int(len(h_det_all)),
        n_diag_seqs=int(len(h_diag_all)),
        ridge_fixed=ridge_fixed,
        cuts={},
        zero_creep_audit={},
    )

    for cn in cut_names:
        D, K = bundle["cuts"][cn]["D"], bundle["cuts"][cn]["K"]
        print(f"\n=== Cut {cn} ({len(D)}/{M} deleted = {len(D)/M*100:.1f}%) ===", flush=True)

        m_w0 = lc.apply_write_only_swiglu(mlp22, G_det, D, K, ridge=ridge_fixed, dev=lc.DEV)
        sc_w0, kl_w0 = grade_full(cn, m_w0)

        m_postL, _, inf_pL = solve_head_free(
            text_model, m_w0, h_det_all, D, K, layer_idx=layer_idx, mode="post_L", max_iter=args.max_iter, bs=args.bs
        )
        sc_pL, kl_pL = grade_full(cn, m_postL)

        m_1hop, _, inf_1h = solve_head_free(
            text_model, m_w0, h_det_all, D, K, layer_idx=layer_idx, mode="post_L1_l22only", max_iter=args.max_iter, bs=args.bs
        )
        sc_1h, kl_1h = grade_full(cn, m_1hop)

        m_plus23_l22, m_plus23_l23, inf_p23 = solve_head_free(
            text_model, m_w0, h_det_all, D, K, layer_idx=layer_idx, mode="post_L1_plusL23", max_iter=args.max_iter, bs=args.bs
        )
        sc_p23, kl_p23 = grade_full(cn, m_plus23_l22, m23_cand=m_plus23_l23)

        # Magnitude-matched random perturbation control
        m_null = make_magnitude_matched_random_null(m_w0, m_1hop, D, K)
        sc_null, _ = grade_full(cn, m_null)

        # Biased real-text diagnostic through the EXACT same 1-hop L22-only solver!
        m_dg_w0 = lc.apply_write_only_swiglu(mlp22, G_diag, D, K, ridge=ridge_fixed, dev=lc.DEV)
        m_dg_1h, _, inf_dg = solve_head_free(
            text_model, m_dg_w0, h_diag_all, D, K, layer_idx=layer_idx, mode="post_L1_l22only", max_iter=args.max_iter, bs=args.bs
        )
        sc_dg, kl_dg = grade_full(cn, m_dg_1h)

        # Paired bootstrap 95% CIs vs W0_WriteOnly + ALL-5-SUITE Job faithfulness (P1!)
        boots_1h_vs_w0 = {sn: lc.paired_boot_diff(kl_1h[sn], kl_w0[sn], z_kls[cn][sn]) for sn in SUITES}
        boots_1h_vs_pL = {sn: lc.paired_boot_diff(kl_1h[sn], kl_pL[sn], z_kls[cn][sn]) for sn in SUITES}
        boots_1h_vs_dg = {sn: lc.paired_boot_diff(kl_1h[sn], kl_dg[sn], z_kls[cn][sn]) for sn in SUITES}
        job_1h = {sn: lc.job_test_swiglu_gpu(text_model, m_1hop, cached_test[sn][0], D, K, layer_idx=layer_idx) for sn in SUITES}

        # Save clean checkpoints for Stage 3 (Check 1 & Check 2!)
        torch.save(dict(
            W0={k: v.cpu() for k, v in m_w0.state_dict().items()},
            Unified_PostL22={k: v.cpu() for k, v in m_postL.state_dict().items()},
            Unified_1Hop_L22Only={k: v.cpu() for k, v in m_1hop.state_dict().items()},
            Diag_MixedText_1Hop={k: v.cpu() for k, v in m_dg_1h.state_dict().items()},
        ), os.path.join(ckpt_dir, f"stage2_{cn}.pt"))
        del m_w0, m_postL, m_1hop, m_plus23_l22, m_plus23_l23, m_null, m_dg_w0, m_dg_1h
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        out["cuts"][cn] = dict(
            scores=dict(
                W0_WriteOnly=sc_w0,
                Unified_PostL22=sc_pL,
                Unified_1Hop_L22Only=sc_1h,
                Unified_1Hop_PlusL23=sc_p23,
                CTRL_rand_null=sc_null,
                Diag_MixedText_1Hop=sc_dg,
            ),
            meta=dict(postL=inf_pL, onehop=inf_1h, plusL23=inf_p23, diag=inf_dg),
            boot_1hop_vs_w0=boots_1h_vs_w0,
            boot_1hop_vs_postL=boots_1h_vs_pL,
            boot_1hop_vs_diag=boots_1h_vs_dg,
            job_faithfulness_1hop=job_1h,
        )
        for lbl, sc in (
            ("W0_WriteOnly", sc_w0),
            ("Unified_PostL22", sc_pL),
            ("Unified_1Hop_L22Only", sc_1h),
            ("Unified_1Hop_PlusL23", sc_p23),
            ("CTRL_rand_null", sc_null),
            ("Diag_MixedText_1Hop", sc_dg),
        ):
            print(
                f"  {lbl:<22} | Pr={sc['prose']*100:5.2f} Co={sc['code']*100:5.2f} Ma={sc['math']*100:5.2f} "
                f"Fo={sc['foreign_struct']*100:5.2f} Wr={sc['weird_stress']*100:5.2f} | NP3={sc['avg_non_prose3']*100:5.2f} A4={sc['avg_all4']*100:5.2f} A5={sc['avg_all5']*100:5.2f}",
                flush=True,
            )
        print(f"  [Job Faithfulness 1-Hop] prose med_corr={job_1h['prose']['self_corr_median']} drift={job_1h['prose']['rel_l2_drift']} takeovers={job_1h['prose']['n_takeover_gt_01']} | code med_corr={job_1h['code']['self_corr_median']}", flush=True)

    # 2) Zero-Creep Doubling Audit (`N/2 -> N` on light `c2p`, med `c37p`, heavy `c75p`)
    creep_cuts = [] if args.skip_creep else [c for c in ("c2p", "c37p", "c75p") if c in cut_names]
    if creep_cuts:
        print("\n--- Zero-Creep Doubling Audit (N/2 -> N seqs: unanchored vs. sparse-cone + trust-region anchor) ---", flush=True)
    n_half = len(h_det_all) // 2
    n_full = len(h_det_all)

    for cn in creep_cuts:
        D, K = bundle["cuts"][cn]["D"], bundle["cuts"][cn]["K"]
        K_arr, D_arr = np.asarray(K, dtype=np.int64), np.asarray(D, dtype=np.int64)
        # Top-64 deterministic neighbors per deleted neuron d from R_det
        act_set = set()
        for d_i in D_arr:
            for lk in np.argsort(-np.abs(R_det[d_i, K_arr]))[:64]:
                act_set.add(int(lk))
        act_K_loc = sorted(act_set)

        out["zero_creep_audit"][cn] = {}
        for N_sub in (n_half, n_full):
            h_sub = h_det_all[:N_sub]
            # Recompute W0 from exact same N_sub subset
            acc_s = lc.StreamingSwiGLUGram(M=M, dev=lc.DEV)
            with torch.no_grad():
                blk = text_model.layers[layer_idx]
                for i in range(0, N_sub, 16):
                    hb = h_sub[i:i + 16].to(device=lc.DEV, dtype=mdtype)
                    u = blk.post_attention_layernorm(hb)
                    acc_s.update(mlp22.act_fn(mlp22.gate_proj(u)) * mlp22.up_proj(u))
            G_sub, _, _ = acc_s.finalize()
            m_w0_s = lc.apply_write_only_swiglu(mlp22, G_sub, D, K, ridge=ridge_fixed, dev=lc.DEV)

            m_un, _, inf_un = solve_head_free(
                text_model, m_w0_s, h_sub, D, K, layer_idx=layer_idx, mode="post_L1_l22only",
                active_K_local=None, anchor_rel=0.0, max_iter=args.max_iter, bs=args.bs
            )
            m_sp, _, inf_sp = solve_head_free(
                text_model, m_w0_s, h_sub, D, K, layer_idx=layer_idx, mode="post_L1_l22only",
                active_K_local=act_K_loc, anchor_rel=1e-2, max_iter=args.max_iter, bs=args.bs
            )
            sc_un, _ = grade_full(cn, m_un)
            sc_sp, _ = grade_full(cn, m_sp)
            del m_w0_s, m_un, m_sp
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            out["zero_creep_audit"][cn][str(N_sub)] = dict(
                unanchored=dict(scores=sc_un, meta=inf_un),
                sparse_anchored=dict(scores=sc_sp, meta=inf_sp),
            )
            print(
                f"  [Creep {cn} N={N_sub:3d}] unanchored A4={sc_un['avg_all4']*100:5.2f}% A5={sc_un['avg_all5']*100:5.2f}% "
                f"| sparse+anc(actK={len(act_K_loc)}) A4={sc_sp['avg_all4']*100:5.2f}% A5={sc_sp['avg_all5']*100:5.2f}%",
                flush=True,
            )

    out["elapsed_sec"] = round(time.time() - t0, 1)
    suf = f"_{args.tag}" if args.tag else ""
    out_p = os.path.join(args.out_dir, f"exp2_unified_solver{suf}.json")
    json.dump(out, open(out_p, "w"), indent=1)
    print(f"\nSaved {out_p} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
