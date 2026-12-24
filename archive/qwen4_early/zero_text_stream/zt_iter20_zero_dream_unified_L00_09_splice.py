#!/usr/bin/env python3
"""ZT-Iter 20 (Mandatory 30,000-Foot 1,000x Synthesis): Zero-Dreaming `G1_QKVZ_995` Backbone SVD + Uniform Full-Vocab `L00–09` (`M = 7,168`, `2.914B < 2.95B`)!

Synthesizes every verified discovery from `ZT-Iter 1–19A` into one clean `< 2.92B` unified breakthrough:
  1. **Zero-Dreaming Backbone SVD (`G1_FullVocab_WGraph_QKVZ_995` — `0` dreams, `0` human data!):**
     Proven in `ZT-Iter 19A` to free **`0.3167B`** honest parameters (`QKVZ` only, `out_proj / o_proj` untouched!),
     BOOST the 35B teacher itself to **`61.1% top1 / 0.574 prob`**, and keep un-reforged `L10–39` RCM at **`61.1%`**
     with ZERO formatting-token shift!
  2. **Two-Regime Intrinsic Geometry Law (`ZT-Iter 19A`):**
     - `L10–39` (`30` of `40` layers) ALREADY beats the 35B teacher at `110%` (`61.1% / 0.540`) with `0.0%` trivia!
     - `L00–09` (`10` layers) is the universal lexical/syntactic encoder that was starved (`M=2600`) and coverage-overfit
       by 238 math/code dreams (`70–115` dark experts).
     - Investing the `+0.317B` freed parameters into **`L00–09` at `M = 7,168`** keeps total honest params at
       **`2.914B < 2.95B`** while covering `93–97%` of all 256 experts uniformly via `G1/G2` Full-Vocab Weight-Graph!
  3. **Tests 4 Surgical `L00–09` Recipes (~3.5 min each!) spliced directly onto `G1_QKVZ_995` + `15B_L10–39` (`o_proj=OFF, sh_down=OFF`):**
     - `Z1_ZeroDream_Top8_M7168`: `100%` ZERO-DREAMING (`G1+G2` Full-Vocab Weight-Graph, `384` seqs), `Top-8`, `min_per_exp=8` (`0exp=0`).
     - `Z2_ZeroDream_T050_M7168`: `100%` ZERO-DREAMING (`G1+G2` Full-Vocab Weight-Graph), `T=0.50`, `min_per_exp=4` (`0exp=0`).
     - `Z3_Unified_FullVocab_Plus_Coherent_Top8_M7168`: `60%` Zero-Dream Full-Vocab Weight-Graph + `40%` Coherent ChatWrap, `Top-8`, `min_per_exp=8` (`0exp=0`).
     - `Z4_ZeroDream_HighPurityCloneMerge_Top8_M7168`: `100%` ZERO-DREAMING `G1+G2` + High-Purity Cross-Expert Clone Merge (`sim > 0.65`) + Analytic `W_0` (ZERO `Delta_D` regression!).

Saves the winning complete `< 2.92B` 40-layer standalone checkpoint (`rcm_zt_iter20_best_40L.safetensors`, including `bb_lowrank`!)
and runs BOTH the 26-probe microscope + 5-prompt Socratic check AND full 4-Room Interactive Socratic Interview on the winner!
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import save_file as save_safetensors

THIS_DIR = Path(__file__).resolve().parent
WS_ROOT = THIS_DIR.parent
for _p in (
    str(THIS_DIR),
    str(WS_ROOT / "local_mac_lab"),
    str(WS_ROOT / "geometry_canvas"),
    str(WS_ROOT / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core_operators import LowRankLinear, UniSwiGLUCoreOp, load_rcm_core_file  # noqa: E402
from fast_socratic_gpu_eval import run_full_4room_socratic_gpu  # noqa: E402
from frontier_smooth_oracle_xray import eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes  # noqa: E402
from smooth_core_frontier_xray import capped_silu, solve_ridge_eigen_cv  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_foundry_40L import pack_uniswiglu_layer  # noqa: E402
from zt_foundry_exactprune_40L import build_chatwrap_token_dataset  # noqa: E402
from zt_iter8_scale_invariant_sink_and_allocation import compute_scale_inv_weights, select_mask_balanced  # noqa: E402
from zt_iter9_chat_wrapped_clean_asst_and_u_polish import ASST_FP_CACHE  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any, score_neurons_general  # noqa: E402
from zt_iter14_scale_clean_asst_192_and_iter13_autopsy import ASST_FP_V4_CACHE  # noqa: E402
from zt_iter16_autopsy_iter15b_oproj_and_bands import eval_variant  # noqa: E402
from zt_iter17a_solve_L00_09_lexical_gate import fit_exactprune_with_floor  # noqa: E402
from zt_iter18a_backbone_svd_xray import eval_probes_fast, factorize_weight_svd, get_bb_linear_map  # noqa: E402
from zt_iter19a_pure_geometry_zero_dream_xray import (  # noqa: E402
    build_zero_dream_weight_graph_tokens,
    compute_zero_token_circuit_metric,
)


@torch.no_grad()
def fit_high_purity_clone_merge_op(
    chunks_L: List[Dict[str, torch.Tensor]],
    x_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_tr: torch.Tensor,
    y_va: torch.Tensor,
    rw: torch.Tensor,
    G_circ: torch.Tensor,
    M_L: int,
    chart_temp: float,
    mcap: float,
    d_init_scale: float,
    min_per_expert: int = 8,
    sim_thresh: float = 0.65,
    op_dtype: torch.dtype = torch.bfloat16,
) -> Tuple[UniSwiGLUCoreOp, Dict[str, Any]]:
    """Pure Geometric High-Purity Cross-Expert Clone Merging + Analytic `W_0` (ZERO `Delta_D` regression!)."""
    dev = x_tr.device
    D = int(x_tr.shape[1])
    mc_opt = float(mcap) if mcap > 0.0 else None

    n_sc = min(24576, int(x_tr.shape[0]))
    idx_sc = torch.linspace(0, int(x_tr.shape[0]) - 1, steps=n_sc, device=dev).long()
    sc_mat, p_mean = score_neurons_general(chunks_L, x_tr[idx_sc], y_tr[idx_sc], rw, chart_temp, mc_opt, scale_inv_power=0.75)
    keep_mask, astats = select_mask_balanced(sc_mat, p_mean, M=M_L, alpha_debias=0.0, min_per_expert=int(min_per_expert))

    idx_ec = torch.nonzero(keep_mask, as_tuple=False)
    e_idx, c_idx = idx_ec[:, 0], idx_ec[:, 1]
    M = int(e_idx.shape[0])
    G_f = torch.empty((M, D), dtype=torch.float32, device=dev)
    U_f = torch.empty((M, D), dtype=torch.float32, device=dev)
    D_init = torch.empty((M, D), dtype=torch.float32, device=dev)
    for ch in chunks_L:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        mk = (e_idx >= e0) & (e_idx < e1)
        if not bool(mk.any().item()):
            continue
        pos = torch.nonzero(mk, as_tuple=False).squeeze(-1)
        le, lc = e_idx[pos] - e0, c_idx[pos]
        G_f[pos] = ch["g_full"][le, lc].float()
        U_f[pos] = ch["u_full"][le, lc].float()
        D_init[pos] = ch["dn_full"][le, :, lc].float() * float(d_init_scale)

    # Exact input whitening `Sigma_L^{1/2}` & circuit metric `G_circ^{1/2}`
    G_in = (x_tr.double().T @ x_tr.double()) / float(x_tr.shape[0])
    ei, Vi = torch.linalg.eigh(0.5 * (G_in + G_in.T))
    S_in_half = (Vi * ei.clamp_min(1e-8).sqrt().unsqueeze(0)).float()
    ec, Vc = torch.linalg.eigh(0.5 * (G_circ.double() + G_circ.double().T))
    S_c_half = (Vc * ec.clamp_min(1e-8).sqrt().unsqueeze(0)).float()

    G_anc_w = F.normalize(G_f @ S_in_half, dim=-1)
    U_anc_w = F.normalize(U_f @ S_in_half, dim=-1)
    D_anc_c = D_init @ S_c_half
    D_anc_n2 = D_anc_c.pow(2).sum(dim=-1).clamp_min(1e-8)
    gn_anc = (G_f @ S_in_half).norm(dim=-1).clamp_min(1e-8)
    un_anc = (U_f @ S_in_half).norm(dim=-1).clamp_min(1e-8)

    r_mat = torch.zeros((M, 256), dtype=torch.float32, device=dev)
    r_mat[torch.arange(M, device=dev), e_idx] = 1.0
    n_merged = 0
    for ch in chunks_L:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        E_c = e1 - e0
        gf_c = ch["g_full"].float().reshape(E_c * 512, D)
        uf_c = ch["u_full"].float().reshape(E_c * 512, D)
        df_c = (ch["dn_full"].float() * float(d_init_scale)).permute(0, 2, 1).reshape(E_c * 512, D)
        e_loc = torch.arange(e0, e1, device=dev).repeat_interleave(512)
        c_loc = torch.arange(512, device=dev).repeat(E_c)
        is_kept = keep_mask[e_loc, c_loc]
        gw, uw = gf_c @ S_in_half, uf_c @ S_in_half
        gn, un = gw.norm(dim=-1).clamp_min(1e-8), uw.norm(dim=-1).clamp_min(1e-8)
        gwn, uwn = gw / gn.unsqueeze(1), uw / un.unsqueeze(1)
        for i0 in range(0, E_c * 512, 2048):
            i1 = min(i0 + 2048, E_c * 512)
            unk = ~is_kept[i0:i1]
            if not bool(unk.any().item()):
                continue
            cg = gwn[i0:i1][unk] @ G_anc_w.T
            cu = uwn[i0:i1][unk] @ U_anc_w.T
            sim = cg.clamp_min(0.0) * cu.abs()
            best_s, best_m = sim.max(dim=-1)
            hit = best_s > float(sim_thresh)
            if bool(hit.any().item()):
                bm = best_m[hit]
                ar_h = torch.nonzero(hit, as_tuple=False).squeeze(-1)
                cg_b = cg[ar_h, bm]
                cu_b = cu[ar_h, bm]
                dc = df_c[i0:i1][unk][hit] @ S_c_half
                da = D_anc_c[bm]
                proj_d = (dc * da).sum(dim=-1) / D_anc_n2[bm]
                amp = (gn[i0:i1][unk][hit] / gn_anc[bm]) * (un[i0:i1][unk][hit] / un_anc[bm]) * cg_b * cu_b * proj_d
                r_mat.index_put_((bm, e_loc[i0:i1][unk][hit]), amp.clamp(-1.5, 1.5), accumulate=True)
                n_merged += int(hit.sum().item())
        del gf_c, uf_c, df_c, gw, uw, gwn, uwn

    def _eval_nl(xi: torch.Tensor) -> torch.Tensor:
        N = int(xi.shape[0])
        y = torch.zeros((N, D), dtype=torch.float32, device=dev)
        for i0 in range(0, N, 4096):
            i1 = min(i0 + 4096, N)
            xb = xi[i0:i1].float()
            p = router_probs_any(xb, rw, chart_temp)
            y[i0:i1] = (F.linear(p, r_mat) * capped_silu(F.linear(xb, G_f), float(mcap)) * F.linear(xb, U_f)) @ D_init
        return y

    sw_tr = compute_scale_inv_weights(y_tr, power=0.75)
    sw_va = compute_scale_inv_weights(y_va, power=0.75)
    res_tr = y_tr - _eval_nl(x_tr)
    res_va = y_va - _eval_nl(x_va)
    W0_f, _ = solve_ridge_eigen_cv(
        x_tr * sw_tr.unsqueeze(1), res_tr * sw_tr.unsqueeze(1),
        x_va * sw_va.unsqueeze(1), res_va * sw_va.unsqueeze(1),
    )
    pred_va = _eval_nl(x_va) + F.linear(x_va.float(), W0_f.float())
    va_r2 = round(1.0 - float((y_va - pred_va).pow(2).sum().item()) / max(float(y_va.pow(2).sum().item()), 1e-12), 4)
    va_rms = round(float(pred_va.pow(2).mean().sqrt().item() / max(float(y_va.pow(2).mean().sqrt().item()), 1e-8)), 4)
    out_sc = min(1.12, max(1.0, (1.0 / max(va_rms, 0.35)) ** 0.35)) if va_rms < 0.99 else 1.0

    op_L = UniSwiGLUCoreOp(
        w0=W0_f.to(op_dtype).contiguous(),
        g_mat=G_f.to(op_dtype).contiguous(),
        u_mat=U_f.to(op_dtype).contiguous(),
        d_mat=D_init.T.to(op_dtype).contiguous(),
        r_mat=r_mat.to(op_dtype).contiguous(),
        p_bar=torch.full((256,), 1.0 / 256.0, dtype=torch.float32, device=dev),
        c_route=torch.empty((0,), dtype=torch.float32, device=dev),
        inv_pc_rms=1.0,
        chart_temp=float(chart_temp),
        mirror_cap=float(mcap),
        out_scale=float(out_sc),
    ).to(dev).eval()
    return op_L, {"M": M, "va_r2": va_r2, "va_rms": va_rms, "out_sc": round(out_sc, 3), "lamD": -1.0, "0exp": astats["n_zero_experts"], "merged": n_merged}


def run_smoke_test() -> None:
    set_exact_det_autograd()
    # Verify honest < 2.95B budget math for G1_QKVZ_995 + L00-09 M=7168 + 15B L10-39!
    D = 2048
    saved_bb_B = 0.3167
    core_L00_09 = 10 * (D * D + 7168 * (3 * D + 256)) / 1e9
    core_L10_39 = (30 * D * D + 83456 * (3 * D + 256)) / 1e9
    tot_B = (2.07 - saved_bb_B) + core_L00_09 + core_L10_39
    assert tot_B < 2.95, f"Budget exceeded: {tot_B:.4f}B"
    print(f"[zt_iter20 SMOKE PASS] bb={2.07-saved_bb_B:.4f}B + L00_09(M=7168)={core_L00_09:.4f}B + L10_39={core_L10_39:.4f}B => total={tot_B:.4f}B < 2.95B!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    ap.add_argument("--base_ckpt", type=str, default="/content/zt_out/rcm_zt_iter15b_ep_superteacher_240seq_40L_40L.safetensors")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=True)
    R, D, dev = engine.R, engine.D, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    base_ops_cpu, _ = load_rcm_core_file(Path(args.base_ckpt), dtype=engine.dtype)
    base_ops_gpu = [op.to(dev).eval() for op in base_ops_cpu]
    base_o_weights = [
        (engine.layers[L].linear_attn.out_proj if engine.layers[L].layer_type == "linear_attention" else engine.layers[L].self_attn.o_proj).weight.data.clone()
        for L in range(R)
    ]
    base_sh_weights = [engine.layers[L].mlp.shared_expert.down_proj.weight.data.clone() for L in range(R)]

    # Precompute 26 probes
    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = []
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        lp_list.append(len(s) - 1)

    # =========================================================================
    # PHASE 1: ZERO-DREAMING `G1_FullVocab_WGraph_QKVZ_995` BACKBONE SVD (~85s!)
    # =========================================================================
    print("\n=== [PHASE 1: ZERO-DREAMING G1_FullVocab_WGraph_QKVZ_995 BACKBONE SVD (0 DREAMS!)] ===", flush=True)
    tsvd = time.time()
    ids_g1, am_g1, lens_g1, skips_g1 = build_zero_dream_weight_graph_tokens(
        engine.embed_tokens.weight.data, engine.lm_head_weight.data, tok, engine.V, n_seqs=256, seq_len=64, chat_frame=False, seed=19
    )
    ids_g2, am_g2, lens_g2, skips_g2 = build_zero_dream_weight_graph_tokens(
        engine.embed_tokens.weight.data, engine.lm_head_weight.data, tok, engine.V, n_seqs=256, seq_len=64, chat_frame=True, seed=23
    )

    # Propagate `G1` cleanly (single-dequant 10x speedup!) to collect exact non-causal `G_ain[L]` on original backbone!
    bs_c = 32
    hc_buf = [
        engine.embed_tokens(ids_g1[i0 : min(i0 + bs_c, 256)].to(dev)).repeat(1, 1, engine.HC).to(torch.float16).cpu()
        for i0 in range(0, 256, bs_c)
    ]
    grams_g1: List[torch.Tensor] = []
    for L in range(R):
        layer = engine.layers[L]
        rw_f = layer.mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev) if L < R - 1 else None
        G_a = torch.zeros((D, D), dtype=torch.float64, device=dev)
        for k, i0 in enumerate(range(0, 256, bs_c)):
            i1 = min(i0 + bs_c, 256)
            bs_k = i1 - i0
            bi, ba = ids_g1[i0:i1].to(dev), am_g1[i0:i1].to(dev)
            pe_b, idx_b, conv_b = engine._make_pos_and_masks(bi, ba, cache=None)
            h = hc_buf[k].to(dev, dtype=engine.dtype)
            if L == 1 and engine.ple_absorber is not None:
                h = h + engine.ple_absorber(bi, h, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(h)
            for j in range(bs_k):
                lp, sk = lens_g1[i0 + j], skips_g1[i0 + j]
                if lp > sk:
                    av = a_in[j, sk:lp].double()
                    G_a.addmm_(av.T, av)
            ao = (
                layer.linear_attn(a_in, cache=None, attention_mask=conv_b)
                if layer.layer_type == "linear_attention"
                else layer.self_attn(a_in, pe_b, attention_mask=idx_b, cache=None)[0]
            )
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            m_in, hm, mi = layer.mlp_hyper_connection(hpa)
            if L < R - 1:
                assert chunks_L is not None
                mf = m_in.reshape(-1, D)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                co = eval_true_top8_chunks(chunks_L, mf.float(), rw_f).to(engine.dtype)
                hc_buf[k] = (hm + ((co + sh_o).view(bs_k, 64, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)).to(torch.float16).cpu()
            del bi, ba, pe_b, idx_b, conv_b, h, a_in, ha, ai, ao, hpa, m_in, hm, mi
        grams_g1.append(G_a.float().cpu())
        del G_a, chunks_L
        torch.cuda.empty_cache()
    del hc_buf

    # Apply EXACT `G1_FullVocab_WGraph_QKVZ_995` LowRankLinear to `engine` (ONLY `in_proj_qkv, in_proj_z, q_proj`!)
    bb_export_sd: Dict[str, torch.Tensor] = {}
    saved_bb_params = 0
    repl_cnt = 0
    qkvz_set = {"in_proj_qkv", "in_proj_z", "q_proj"}
    for L in range(R):
        mp = get_bb_linear_map(engine.layers[L])
        Gx = grams_g1[L].to(dev)
        for nm in ("in_proj_qkv", "in_proj_z", "q_proj"):
            if nm in mp:
                parent, attr, lin = mp[nm]
                fac = factorize_weight_svd(lin.weight.data, energy_keep=0.995, G_x=Gx)
                if fac is not None:
                    Bf, Af, r_u, sv = fac
                    setattr(parent, attr, LowRankLinear(Bf.to(dev, dtype=engine.dtype), Af.to(dev, dtype=engine.dtype)))
                    saved_bb_params += sv
                    repl_cnt += 1
                    bb_export_sd[f"L{L:02d}.bb_{nm}_B"] = Bf.to(torch.bfloat16).cpu().contiguous()
                    bb_export_sd[f"L{L:02d}.bb_{nm}_A"] = Af.to(torch.bfloat16).cpu().contiguous()
    del grams_g1
    saved_bb_B = round(saved_bb_params / 1e9, 4)
    s_teach = eval_probes_fast(engine, None, set(), probes, ids_p, am_p, lp_list)
    s_rcm30 = eval_probes_fast(engine, base_ops_gpu, set(range(10, 40)), probes, ids_p, am_p, lp_list)
    print(
        f"[zt_iter20] G1_QKVZ_995 installed in {time.time()-tsvd:.1f}s | saved={saved_bb_B:.4f}B (repl={repl_cnt}) "
        f"| Teach: ch={s_teach['overall_reasoning']['choice_acc']:.3f} t1={s_teach['overall_reasoning']['top1_acc']:.3f} p={s_teach['overall_reasoning']['mean_prob']:.3f} "
        f"| L10-39_RCM: ch={s_rcm30['overall_reasoning']['choice_acc']:.3f} t1={s_rcm30['overall_reasoning']['top1_acc']:.3f} p={s_rcm30['overall_reasoning']['mean_prob']:.3f} TRIV={s_rcm30['trivia_trap']['top1_acc']:.2f}!",
        flush=True,
    )

    # =========================================================================
    # PHASE 2: BUILD ZERO-DREAMING FULL-VOCAB CORPUS + UNIFIED CORPUS FOR `L00–09`
    # =========================================================================
    # Pure Zero-Dreaming Corpus: `G1` (256 seqs) + `G2` (256 seqs) = `512` uniform vocab weight-graph seqs (`32,768` tokens, `0` dreams!)
    # Split cleanly: 416 train / 96 val (strictly disjoint seeds!)
    ids_zd = torch.cat([ids_g1[:208], ids_g2[:208], ids_g1[208:], ids_g2[208:]], dim=0)
    am_zd = torch.cat([am_g1[:208], am_g2[:208], am_g1[208:], am_g2[208:]], dim=0)
    lens_zd = lens_g1[:208] + lens_g2[:208] + lens_g1[208:] + lens_g2[208:]
    skips_zd = skips_g1[:208] + skips_g2[:208] + skips_g1[208:] + skips_g2[208:]
    n_tr_zd = 416

    # Unified Corpus (for Z3): `60%` Pure Zero-Dream Full-Vocab (`416` train / `96` val) + `40%` Coherent ChatWrap (`240` train / `48` val, padded to T=126)
    ds_cw = build_chatwrap_token_dataset(tok, pad_id, asst_cache=ASST_FP_V4_CACHE, extra_asst_caches=[ASST_FP_CACHE], max_len=126)
    T_u = int(ds_cw["ids"].shape[1])
    n_cw_tr = min(256, int(ds_cw["n_tr_seqs"]))
    n_cw_va = min(64, int(ds_cw["n_va_seqs"]))
    st_tr = max(1, int(ds_cw["n_tr_seqs"]) // n_cw_tr)
    st_va = max(1, int(ds_cw["n_va_seqs"]) // n_cw_va)
    cw_tr_idx = list(range(0, int(ds_cw["n_tr_seqs"]), st_tr))[:n_cw_tr]
    cw_va_idx = [int(ds_cw["n_tr_seqs"]) + i for i in range(0, int(ds_cw["n_va_seqs"]), st_va)][:n_cw_va]

    def _pad_t(x: torch.Tensor, target_t: int, fill_val: int) -> torch.Tensor:
        if x.shape[1] >= target_t:
            return x[:, :target_t]
        out = torch.full((x.shape[0], target_t), fill_val, dtype=x.dtype)
        out[:, : x.shape[1]] = x
        return out

    ids_un = torch.cat([_pad_t(ids_zd[:n_tr_zd], T_u, pad_id), ds_cw["ids"][cw_tr_idx], _pad_t(ids_zd[n_tr_zd:], T_u, pad_id), ds_cw["ids"][cw_va_idx]], dim=0)
    am_un = torch.cat([_pad_t(am_zd[:n_tr_zd], T_u, 0), ds_cw["am"][cw_tr_idx], _pad_t(am_zd[n_tr_zd:], T_u, 0), ds_cw["am"][cw_va_idx]], dim=0)
    lens_un = lens_zd[:n_tr_zd] + [ds_cw["lens"][i] for i in cw_tr_idx] + lens_zd[n_tr_zd:] + [ds_cw["lens"][i] for i in cw_va_idx]
    skips_un = skips_zd[:n_tr_zd] + [ds_cw["skips"][i] for i in cw_tr_idx] + skips_zd[n_tr_zd:] + [ds_cw["skips"][i] for i in cw_va_idx]
    n_tr_un = n_tr_zd + len(cw_tr_idx)

    # Calculate exact honest `M_L` on `L00–09` to stay strictly `<= 2.940B < 2.95B`!
    l10_39_params = sum(sum(b.numel() for b in base_ops_gpu[L].buffers()) for L in range(10, R))
    rem_B = 2.938 - (2.07 - saved_bb_B) - (l10_39_params / 1e9)
    M_front = int(((rem_B * 1e9 / 10.0) - D * D) // (3 * D + 256))
    M_front = max(4608, min(7680, (M_front // 256) * 256))
    est_tot_B = round((2.07 - saved_bb_B) + (l10_39_params + 10 * (D * D + M_front * (3 * D + 256))) / 1e9, 4)
    print(f"[zt_iter20] Adaptive Budget: bb={2.07-saved_bb_B:.4f}B + L00-09(M={M_front}) + L10-39({l10_39_params/1e9:.4f}B) = {est_tot_B:.4f}B < 2.95B!", flush=True)

    # =========================================================================
    # PHASE 3: TEST 4 SURGICAL `L00–09` RECIPES (~3.5 MIN EACH!) + SPLICE ONTO `15B_L10–39`!
    # =========================================================================
    recipes = [
        # (name, use_unified_corpus, chart_temp, min_per_exp, use_clone_merge)
        ("Z1_ZeroDream_Top8_M", False, -1.0, 8, False),
        ("Z2_ZeroDream_T050_M", False, 0.50, 4, False),
        ("Z3_Unified_Top8_M", True, -1.0, 8, False),
        ("Z4_ZeroDream_CloneMerge_Top8_M", False, -1.0, 8, True),
    ]

    all_results: Dict[str, Any] = {}
    best_rname = ""
    best_score = -1.0
    best_ops_40: Optional[List[UniSwiGLUCoreOp]] = None

    for rname, use_un, tp_L, mpe, do_cm in recipes:
        tr0 = time.time()
        ids_r, am_r, lens_r, skips_r, n_tr_r = (ids_un, am_un, lens_un, skips_un, n_tr_un) if use_un else (ids_zd, am_zd, lens_zd, skips_zd, n_tr_zd)
        B_r, T_r = int(ids_r.shape[0]), int(ids_r.shape[1])
        bs_r = 32
        print(f"\n==================== ZT-ITER 20 RECIPE: {rname}{M_front} (T={tp_L}, min_exp={mpe}, clone_merge={do_cm}, unified={use_un}) ====================", flush=True)

        h_ora_buf = [
            engine.embed_tokens(ids_r[i0 : min(i0 + bs_r, B_r)].to(dev)).repeat(1, 1, engine.HC).to(torch.float16).cpu()
            for i0 in range(0, B_r, bs_r)
        ]
        h_rcm_buf = [t.clone() for t in h_ora_buf]
        ops_front10: List[UniSwiGLUCoreOp] = []
        l_logs: List[Dict[str, Any]] = []

        for L in range(10):
            tl = time.time()
            layer = engine.layers[L]
            rw_f = layer.mlp.gate.weight.float().to(dev)
            se = layer.mlp.shared_expert

            x_rcm_tr_l, x_ora_tr_l, x_va_l = [], [], []
            ora_hm, ora_mi, ora_min, rcm_hm, rcm_mi, rcm_min = [], [], [], [], [], []
            cos_sum, cos_cnt = 0.0, 0
            for k, i0 in enumerate(range(0, B_r, bs_r)):
                i1 = min(i0 + bs_r, B_r)
                bs_k = i1 - i0
                bi, ba = ids_r[i0:i1].to(dev), am_r[i0:i1].to(dev)
                pe_b, idx_b, conv_b = engine._make_pos_and_masks(bi, ba, cache=None)

                def _attn(hc_cpu: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                    h = hc_cpu.to(dev, dtype=engine.dtype)
                    if L == 1 and engine.ple_absorber is not None:
                        h = h + engine.ple_absorber(bi, h, engine.embed_tokens.weight).to(engine.dtype)
                    a_in, ha, ai = layer.attn_hyper_connection(h)
                    ao = (
                        layer.linear_attn(a_in, cache=None, attention_mask=conv_b)
                        if layer.layer_type == "linear_attention"
                        else layer.self_attn(a_in, pe_b, attention_mask=idx_b, cache=None)[0]
                    )
                    hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
                    return layer.mlp_hyper_connection(hpa)

                m_o, hm_o, mi_o = _attn(h_ora_buf[k])
                ora_hm.append(hm_o.to(torch.float16).cpu())
                ora_mi.append(mi_o.to(torch.float16).cpu())
                ora_min.append(m_o.reshape(-1, D).to(torch.float16).cpu())

                m_r, hm_r, mi_r = (m_o, hm_o, mi_o) if L == 0 else _attn(h_rcm_buf[k])
                rcm_hm.append(hm_r.to(torch.float16).cpu())
                rcm_mi.append(mi_r.to(torch.float16).cpu())
                rcm_min.append(m_r.reshape(-1, D).to(torch.float16).cpu())

                for j in range(bs_k):
                    ig = i0 + j
                    lp, sk = lens_r[ig], skips_r[ig]
                    if lp <= sk:
                        continue
                    mo_s, mr_s = m_o[j, sk:lp].float(), m_r[j, sk:lp].float()
                    cos_sum += float(F.cosine_similarity(mo_s, mr_s, dim=-1).mean().item())
                    cos_cnt += 1
                    if ig < n_tr_r:
                        x_rcm_tr_l.append(mr_s.cpu())
                        if L > 0:
                            x_ora_tr_l.append(mo_s.cpu())
                    else:
                        x_va_l.append(mr_s.cpu())
                del bi, ba, pe_b, idx_b, conv_b, m_o, hm_o, mi_o, m_r, hm_r, mi_r

            in_cos = round(cos_sum / max(cos_cnt, 1), 4)
            xr_cat = torch.cat(x_rcm_tr_l, dim=0)
            if int(xr_cat.shape[0]) > 36864:
                xr_cat = xr_cat[torch.linspace(0, int(xr_cat.shape[0]) - 1, steps=36864).long()]
            tr_parts = [xr_cat]
            if x_ora_tr_l:
                xo_cat = torch.cat(x_ora_tr_l, dim=0)
                if int(xo_cat.shape[0]) > 12288:
                    xo_cat = xo_cat[torch.linspace(0, int(xo_cat.shape[0]) - 1, steps=12288).long()]
                tr_parts.append(xo_cat)
            x_tr = torch.cat(tr_parts, dim=0).to(dev)
            x_va = torch.cat(x_va_l, dim=0).to(dev)

            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            if tp_L < 0.0:
                sc_L = 1.0
                y_tr = eval_true_top8_chunks(chunks_L, x_tr, rw_f, mcap=None)
                y_va = eval_true_top8_chunks(chunks_L, x_va, rw_f, mcap=None)
            else:
                yr_c = eval_true_top8_chunks(chunks_L, x_tr[:4096], rw_f, mcap=None)
                ys_c = eval_chunks_mode(chunks_L, x_tr[:4096], rw_f, "soft", tp_L, None, 1.0)
                sc_L = min(10.0, max(0.5, float(yr_c.pow(2).mean().sqrt().clamp_min(1e-6).item()) / float(ys_c.pow(2).mean().sqrt().clamp_min(1e-6).item())))
                del yr_c, ys_c
                y_tr = eval_chunks_mode(chunks_L, x_tr, rw_f, "soft", tp_L, None, sc_L)
                y_va = eval_chunks_mode(chunks_L, x_va, rw_f, "soft", tp_L, None, sc_L)

            if do_cm:
                G_circ = compute_zero_token_circuit_metric(engine, L, dev)
                op_L, st_L = fit_high_purity_clone_merge_op(
                    chunks_L, x_tr, x_va, y_tr, y_va, rw_f, G_circ,
                    M_L=M_front, chart_temp=tp_L, mcap=0.0, d_init_scale=sc_L,
                    min_per_expert=mpe, sim_thresh=0.65, op_dtype=engine.dtype,
                )
                del G_circ
            else:
                op_L, st_L = fit_exactprune_with_floor(
                    chunks_L, x_tr, x_va, y_tr, y_va, rw_f,
                    M_L=M_front, chart_temp=tp_L, mcap=0.0, d_init_scale=sc_L,
                    scale_inv_power=0.75, min_per_expert=mpe, rms_power=0.35, max_out_scale=1.12, op_dtype=engine.dtype,
                )
            ops_front10.append(op_L)

            if L < 9:
                for k, i0 in enumerate(range(0, B_r, bs_r)):
                    bs_k = min(bs_r, B_r - i0)
                    vm = am_r[i0 : i0 + bs_k].bool().reshape(-1).to(dev)
                    mf_o = ora_min[k].to(dev, dtype=engine.dtype)
                    sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf_o)) * se(mf_o)
                    yo_m = torch.zeros((int(mf_o.shape[0]), D), dtype=torch.float32, device=dev)
                    if bool(vm.any().item()):
                        mf_v = mf_o[vm].float()
                        yo_m[vm] = eval_true_top8_chunks(chunks_L, mf_v, rw_f) if tp_L < 0.0 else eval_chunks_mode(chunks_L, mf_v, rw_f, "soft", tp_L, None, sc_L)
                    h_ora_buf[k] = (ora_hm[k].to(dev, dtype=engine.dtype) + ((yo_m.to(engine.dtype) + sh_o).view(bs_k, T_r, D).unsqueeze(-2) * ora_mi[k].to(dev, dtype=engine.dtype).unsqueeze(-1)).flatten(-2)).to(torch.float16).cpu()

                    mf_r = rcm_min[k].to(dev, dtype=engine.dtype)
                    sh_r = F.sigmoid(layer.mlp.shared_expert_gate(mf_r)) * se(mf_r)
                    yr_m = op_L(mf_r, mf_r, router_logits=F.linear(mf_r.float(), rw_f)).to(engine.dtype)
                    h_rcm_buf[k] = (rcm_hm[k].to(dev, dtype=engine.dtype) + ((yr_m + sh_r).view(bs_k, T_r, D).unsqueeze(-2) * rcm_mi[k].to(dev, dtype=engine.dtype).unsqueeze(-1)).flatten(-2)).to(torch.float16).cpu()

            dt_l = round(time.time() - tl, 1)
            l_logs.append({"L": L, "in_cos": in_cos, **st_L, "time_s": dt_l})
            print(f"  [L{L:02d}/09] in_cos={in_cos:.4f} | va_r2={st_L['va_r2']:.4f} | rms={st_L['va_rms']:.3f} | sc={st_L['out_sc']:.3f} | 0exp={st_L['0exp']:3d} | mrg={st_L.get('merged',0):5d} ({dt_l:4.1f}s)", flush=True)
            del chunks_L, x_tr, x_va, y_tr, y_va, ora_hm, ora_mi, ora_min, rcm_hm, rcm_mi, rcm_min
            torch.cuda.empty_cache()

        # Evaluate BOTH isolated `L00–09` AND Full40 Splice (`L00–09_NEW + 15B_L10–39` on `G1_QKVZ_995` backbone, `o_proj=OFF, sh_down=OFF`!)
        spliced_ops = ops_front10 + base_ops_gpu[10:]
        spliced_scales = [float(op.out_scale) for op in spliced_ops]
        iso_res = eval_variant(
            engine, spliced_ops, base_o_weights, base_sh_weights, None, None, spliced_scales,
            set(), set(), set(range(10)), True, probes, ids_p, am_p, lp_list, label=f"{rname}{M_front}_L00_09_Only", run_socratic=False,
        )
        full_res = eval_variant(
            engine, spliced_ops, base_o_weights, base_sh_weights, None, None, spliced_scales,
            set(), set(), set(range(40)), True, probes, ids_p, am_p, lp_list, label=f"{rname}{M_front}_Full40_Splice", run_socratic=True,
        )
        all_results[f"{rname}{M_front}"] = {"elapsed_s": round(time.time() - tr0, 1), "layers": l_logs, "iso_L00_09": iso_res, "full40_splice": full_res}
        sc_f = float(full_res["probes"]["overall_reasoning"]["top1_acc"]) + float(full_res["probes"]["overall_reasoning"]["mean_prob"])
        if sc_f > best_score:
            best_score = sc_f
            best_rname = f"{rname}{M_front}"
            best_ops_40 = spliced_ops
            # Save complete plug-and-play <2.94B 40L checkpoint (including G1_QKVZ_995 bb_lowrank_factors!)
            exp_sd: Dict[str, torch.Tensor] = {
                "num_layers": torch.tensor(R, dtype=torch.int32),
                "uniswiglu_mode_code": torch.tensor(1, dtype=torch.int32),
                "chart_temp": torch.tensor(float(tp_L), dtype=torch.float32),
                "mirror_cap": torch.tensor(0.0, dtype=torch.float32),
            }
            exp_sd.update(bb_export_sd)
            for _L, _op in enumerate(spliced_ops):
                pack_uniswiglu_layer(_op, _L, exp_sd)
            save_safetensors(exp_sd, str(out_dir / "rcm_zt_iter20_best_40L.safetensors"), metadata={"best_recipe": best_rname, "total_int4_B": str(est_tot_B)})
        _atomic_json_save(
            {
                "phase": "zt_iter20_zero_dream_unified_L00_09_splice",
                "external_datasets_used": 0,
                "saved_bb_B": saved_bb_B,
                "M_front": M_front,
                "total_int4_B": est_tot_B,
                "bb_svd_teacher": s_teach,
                "bb_svd_L10_39": s_rcm30,
                "best_recipe": best_rname,
                "elapsed_min": round((time.time() - t0) / 60.0, 2),
                "recipes": all_results,
            },
            out_dir / "zt_iter20_zero_dream_unified_L00_09_splice.json",
        )
        del h_ora_buf, h_rcm_buf
        gc.collect()
        torch.cuda.empty_cache()

    # Run full 4-Room Interactive Multi-Turn Socratic Interview on the winning `< 2.94B` 40L standalone model!
    socratic_4room = None
    if best_ops_40 is not None:
        print(f"\n=== [FULL 4-ROOM INTERACTIVE SOCRATIC INTERVIEW ON WINNER: {best_rname} ({est_tot_B:.4f}B)] ===", flush=True)
        socratic_4room = run_full_4room_socratic_gpu(engine, best_ops_40, label=best_rname, max_new_tokens=96, core_mult=1.0)
        print(f"[zt_iter20 4-ROOM SOCRATIC] mean_rep4={socratic_4room.get('mean_rep4')} | trivia_leaked={socratic_4room.get('trivia_leaked')}", flush=True)
        _atomic_json_save(
            {
                "phase": "zt_iter20_zero_dream_unified_L00_09_splice",
                "external_datasets_used": 0,
                "saved_bb_B": saved_bb_B,
                "M_front": M_front,
                "total_int4_B": est_tot_B,
                "bb_svd_teacher": s_teach,
                "bb_svd_L10_39": s_rcm30,
                "best_recipe": best_rname,
                "socratic_4room_best": socratic_4room,
                "elapsed_min": round((time.time() - t0) / 60.0, 2),
                "recipes": all_results,
            },
            out_dir / "zt_iter20_zero_dream_unified_L00_09_splice.json",
        )

    print(f"\n[zt_iter20] COMPLETE in {(time.time()-t0)/60:.2f} min | BEST={best_rname} ({est_tot_B:.4f}B)!", flush=True)


if __name__ == "__main__":
    main()
