#!/usr/bin/env python3
"""60-Second Pure-Weight `conv_kernel_dim=4` & Weight-QK Resonance Diagnostic (`Qwen3.5-2B`, All 24 Rungs).

ZERO probing. ZERO external text. ZERO lm_head / word-picker. ZERO rollouts. ZERO random seeds.
Builds directly on `P4_WeightMate_Pos2`'s massive jump (`R08 mu_cos 0.074->0.711, Foreign<0.25x 3301->325`)
by filling the model's exact `cfg.linear_conv_kernel_dim = 4` causal window behind the `pos 0` sink anchor:

  - P5_Conv4_EmbNN:    `[mu_emb, E_nn3, E_nn2, E_nn1, E_v]` (top-3 cosine neighbors in frozen `E`, `T=5`).
  - P6_Conv4_R3QK:     `[mu_emb, E_qk3, E_qk2, E_qk1, E_v]` (top-3 frozen Rung-3 `W_Q / W_K` resonant
                       predecessors in frozen `E` — pure static weight matmul, zero logits!).
  - P7_Conv4_SelfRep:  `[mu_emb, E_v, E_v, E_v, E_v]` (pure self-persistence control behind `mu_emb` sink!).
  - P8_Conv8_EmbNN:    `[mu_emb, E_nn7..E_nn1, E_v]` (`T=9` check: does `T=5` already saturate conv4?).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import fast_lab_utils as flu  # noqa: E402
import llm_common as lc  # noqa: E402
import pw_whole_network_tree as pwt  # noqa: E402


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--eval_bundle", default="/tmp/gpu_scratch/m1_llm/eval_bundle.pt")
    ap.add_argument("--n_stride", type=int, default=16384)
    ap.add_argument("--out_json", default="./diag_pw_conv4.json")
    args = ap.parse_args()

    pwt.set_exact_determinism()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mdtype = pwt.safe_best_dtype(dev)
    text_model, _, _, cfg = lc.load_qwen35_text_backbone(args.model_path, dtype=mdtype, dev=str(dev))
    n_layers, d, M = int(cfg.num_hidden_layers), int(cfg.hidden_size), int(cfg.intermediate_size)
    rms_eps = float(getattr(cfg, "rms_norm_eps", 1e-6))
    audit_rungs = (2, 8, 15, 22)

    # Read-only 5-suite real reference at Rungs 2, 8, 15, 22
    eb = torch.load(args.eval_bundle, map_location="cpu", weights_only=False)
    suites = flu.SUITES
    all_ids = torch.cat([eb["test_suites"][sn][:24] for sn in suites], dim=0)
    N_all, T_seq = all_ids.shape
    text_pos, pos_emb, masks = lc.make_qwen35_pos_and_masks(text_model, 16, T_seq, mdtype, str(dev))

    H_r = torch.empty((N_all, T_seq, d), dtype=mdtype, device="cpu")
    for st in range(0, N_all, 16):
        ed = min(N_all, st + 16)
        H_r[st:ed] = text_model.embed_tokens(all_ids[st:ed].to(dev)).cpu()

    real_refs = {}
    for r in range(n_layers):
        blk = text_model.layers[r]
        ltype = cfg.layer_types[r]
        H_next = torch.empty_like(H_r)
        if r in audit_rungs:
            G_r = torch.zeros((M, M), dtype=torch.float64, device=dev)
            mu_r = torch.zeros(d, dtype=torch.float64, device=dev)
            open_r = torch.zeros(M, dtype=torch.float64, device=dev)
            for_e2 = torch.zeros(M, dtype=torch.float64, device=dev)
            nt, nt_f = 0, 0
        for st in range(0, N_all, 16):
            ed = min(N_all, st + 16)
            B = ed - st
            hb = H_r[st:ed].to(dev, mdtype)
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
            u = blk.post_attention_layernorm(hpa)
            gp = blk.mlp.gate_proj(u)
            a = F.silu(gp) * blk.mlp.up_proj(u)
            H_next[st:ed] = (hpa + blk.mlp.down_proj(a)).cpu()
            if r in audit_rungs:
                hu = hpa[:, 1:, :].reshape(-1, d).float()
                hu_n = hu / hu.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-12)
                mu_r.add_(hu_n.double().sum(0))
                af = a[:, 1:, :].reshape(-1, M).float()
                G_r.add_((af.T @ af).double())
                open_r.add_((gp[:, 1:, :].reshape(-1, M) > 0).double().sum(0))
                nt += int(af.shape[0])
                for loc_i in range(st, ed):
                    if 72 <= loc_i < 96:
                        af_i = a[loc_i - st, 1:, :].float()
                        for_e2.add_(af_i.pow(2).double().sum(0))
                        nt_f += int(af_i.shape[0])
        if r in audit_rungs:
            G_r.div_(float(nt))
            dr = G_r.diagonal().clamp_min(1e-24).sqrt()
            Cr = (G_r / (dr.unsqueeze(1) * dr.unsqueeze(0))).clamp(-1.0, 1.0).cpu()
            real_refs[r] = dict(
                C=Cr, mu=(mu_r / float(nt)).cpu(),
                open_med=float((open_r / float(nt)).median().item()),
                for_e2=(for_e2 / float(nt_f)).cpu(),
            )
            del G_r
        H_r = H_next
    del H_r
    torch.cuda.empty_cache()

    W_emb = text_model.embed_tokens.weight.detach().float().cpu()
    valid = torch.nonzero(W_emb.norm(dim=1) > 1e-8, as_tuple=False).squeeze(1)
    mu_emb = W_emb.index_select(0, valid).mean(dim=0)
    idx_s = valid[torch.linspace(0, len(valid) - 1, args.n_stride, dtype=torch.long)]
    E_sub = W_emb.index_select(0, idx_s)  # (N, d)
    N = E_sub.shape[0]

    # 1) Top-7 pure-weight cosine neighbors inside E_sub (zero logits!)
    En = F.normalize(E_sub.to(dev), p=2, dim=-1)
    nn7 = torch.empty((N, 7), dtype=torch.long)
    for st in range(0, N, 2048):
        ed = min(N, st + 2048)
        sim = En[st:ed] @ En.T
        ar = torch.arange(ed - st, device=dev)
        sim[ar, ar + st] = -2.0
        nn7[st:ed] = torch.topk(sim, k=7, dim=-1).indices.cpu()
    del En

    # 2) Top-3 pure-weight Rung-3 Full-Attention QK-resonant predecessors in E_sub (pure static weights!)
    sa3 = text_model.layers[3].self_attn
    in3_w = text_model.layers[3].input_layernorm.weight.detach().to(dev, torch.float32)
    hd = int(sa3.head_dim)
    H_q = int(sa3.q_proj.out_features) // (hd * 2)
    H_kv = int(sa3.k_proj.out_features) // hd
    kv_g = H_q // H_kv
    pass_st = int(round(hd * float(getattr(cfg, "partial_rotary_factor", 0.25))))
    Wq3 = sa3.q_proj.weight.detach().to(dev, torch.float32)
    Wk3 = sa3.k_proj.weight.detach().to(dev, torch.float32)
    qn3 = sa3.q_norm.weight.detach().to(dev, torch.float32)
    kn3 = sa3.k_norm.weight.detach().to(dev, torch.float32)

    E_hn3 = pwt.qwen35_rmsnorm(E_sub.to(dev), in3_w, rms_eps)
    q3, _ = torch.chunk(F.linear(E_hn3, Wq3).view(N, H_q, hd * 2), 2, dim=-1)
    q3 = pwt.qwen35_rmsnorm(q3, qn3, rms_eps)[:, :, pass_st:].reshape(N, -1)
    k3 = pwt.qwen35_rmsnorm(F.linear(E_hn3, Wk3).view(N, H_kv, hd), kn3, rms_eps)
    k3 = k3.repeat_interleave(kv_g, dim=1)[:, :, pass_st:].reshape(N, -1)
    qk3 = torch.empty((N, 3), dtype=torch.long)
    for st in range(0, N, 2048):
        ed = min(N, st + 2048)
        sim = q3[st:ed] @ k3.T
        ar = torch.arange(ed - st, device=dev)
        sim[ar, ar + st] = -1e9
        qk3[st:ed] = torch.topk(sim, k=3, dim=-1).indices.cpu()
    del E_hn3, q3, k3
    torch.cuda.empty_cache()

    mu_exp = mu_emb.expand(N, d)
    configs = [
        ("P5_Conv4_EmbNN", torch.stack([mu_exp, E_sub[nn7[:, 2]], E_sub[nn7[:, 1]], E_sub[nn7[:, 0]], E_sub], dim=1)),
        ("P6_Conv4_R3QK",  torch.stack([mu_exp, E_sub[qk3[:, 2]], E_sub[qk3[:, 1]], E_sub[qk3[:, 0]], E_sub], dim=1)),
        ("P7_Conv4_Self",  torch.stack([mu_exp, E_sub, E_sub, E_sub, E_sub], dim=1)),
        ("P8_Conv8_EmbNN", torch.stack([mu_exp] + [E_sub[nn7[:, k]] for k in range(6, -1, -1)] + [E_sub], dim=1)),
    ]

    iu = torch.triu_indices(M, M, offset=1)
    bs = 512
    results = {}

    for cname, H_init in configs:
        t0 = time.perf_counter()
        T_c = H_init.shape[1]
        tp_c, pe_c, mk_c = lc.make_qwen35_pos_and_masks(text_model, bs, T_c, mdtype, str(dev))
        H_cur = H_init.to(dtype=mdtype).clone()
        c_res = {}

        for r in range(n_layers):
            blk = text_model.layers[r]
            ltype = cfg.layer_types[r]
            H_next = torch.empty_like(H_cur)
            H_pa_last = torch.empty((N, d), dtype=mdtype, device="cpu") if r in audit_rungs else None

            for st in range(0, N, bs):
                ed = min(N, st + bs)
                B = ed - st
                hb = H_cur[st:ed].to(dev, mdtype)
                hn = blk.input_layernorm(hb)
                if ltype == "linear_attention":
                    hm = blk.linear_attn(hidden_states=hn, cache_params=None, attention_mask=mk_c["linear_attention"])
                else:
                    hm, _ = blk.self_attn(
                        hidden_states=hn, attention_mask=mk_c["full_attention"],
                        position_ids=tp_c[:B], past_key_values=None,
                        position_embeddings=(pe_c[0][:B], pe_c[1][:B]),
                    )
                hpa = hb + hm
                if r in audit_rungs:
                    H_pa_last[st:ed] = hpa[:, -1, :].cpu()
                u = blk.post_attention_layernorm(hpa)
                a = F.silu(blk.mlp.gate_proj(u)) * blk.mlp.up_proj(u)
                H_next[st:ed] = (hpa + blk.mlp.down_proj(a)).cpu()

            if r in audit_rungs:
                ref = real_refs[r]
                Wg, Wu, Wd = blk.mlp.gate_proj.weight.detach(), blk.mlp.up_proj.weight.detach(), blk.mlp.down_proj.weight.detach()
                rp, _, _ = pwt.extract_single_rung_tree(
                    H_pa_last, blk.post_attention_layernorm.weight.detach(), rms_eps,
                    Wg, Wu, Wd, dev=dev, top_edges=16, bs=4096, return_next_H=False, return_A_fp16=False,
                )
                C_pw = pwt.unpack_sym_triu(rp["sibling_corr_triu_fp16"], M, dtype=torch.float32)
                va, vb = C_pw[iu[0], iu[1]].double(), ref["C"][iu[0], iu[1]].double()
                vac, vbc = va - va.mean(), vb - vb.mean()
                pr = float((vac @ vbc / (vac.norm() * vbc.norm()).clamp_min(1e-12)).item())
                m15 = vb.abs() > 0.15
                s15 = float(((va[m15] * vb[m15]) > 0).float().mean().item())
                mu_pw = rp["mu_unit_f32"].double()
                mu_cos = float((mu_pw @ ref["mu"] / (mu_pw.norm() * ref["mu"].norm()).clamp_min(1e-12)).item())
                pw_e2 = rp["neuron_rms_f32"].double().pow(2)
                pw_n = pw_e2 / pw_e2.mean().clamp_min(1e-24)
                fe_n = ref["for_e2"] / ref["for_e2"].mean().clamp_min(1e-24)
                f_under = int(((pw_n / fe_n.clamp_min(1e-12))[fe_n > 0.05] < 0.25).sum().item())
                s = rp["summary"]
                c_res[f"r{r:02d}"] = dict(
                    pair_r=round(pr, 4), sign15=round(s15, 4), mu_cos=round(mu_cos, 4),
                    open_med=s["open_rate_med"], real_open=round(ref["open_med"], 4),
                    off=s["offset_frac"], rank=s["cen_eff_rank"], n_open=s["n_open_any"],
                    for_u25=f_under,
                )
                del rp, H_pa_last
            H_cur = H_next

        c_res["sec"] = round(time.perf_counter() - t0, 1)
        results[cname] = c_res
        print(f"=== {cname} ({c_res['sec']}s) ===", flush=True)
        for r in audit_rungs:
            x = c_res[f"r{r:02d}"]
            print(f"  R{r:02d}: pair_r={x['pair_r']:.4f} sign15={x['sign15']:.4f} mu_cos={x['mu_cos']:.4f} "
                  f"open={x['open_med']:.3f}(real {x['real_open']:.3f}) off={x['off']:.3f} rank={x['rank']:5.1f} "
                  f"n_open={x['n_open']}/6144 For<0.25x={x['for_u25']}", flush=True)

    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[DONE] Saved -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
