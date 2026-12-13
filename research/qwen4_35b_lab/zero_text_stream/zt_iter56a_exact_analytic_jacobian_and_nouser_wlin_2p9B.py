#!/usr/bin/env python3
"""ZT-Iter 56A: Cracking the `45×` `W_lin` Refusal-Bias Trap via **EXACT ANALYTIC JACOBIAN `W_Jac = E[∂(Y_256 - Y_CUR)/∂x]`** (`0` `Y_t` Regression!) + **Zero-Garbled-User `S11_UncondAsst`** (`2.896B < 2.94B`, `0` Dreams, `0` SGD)!

Why `ZT-Iter 55B` just handed us the missing key:
  - `G1 (CUR14 + W_lin, 2.896B)` ALREADY hit **`L24 = 0.66 (tc = 0.60, sk = 1.00, 0.86x)`** — beating `3.81B F9`
    (`L24 tc = 0.43`, `44.4% t1, p = 0.180`) by **`+0.17` in token-centered `L24` cosine** at **`0.92B` SMALLER size**!
  - Yet `G1` dropped `mean_prob` by **`45×` (`0.180 -> 0.004`)** and literally answered EVERY prompt with
    **`"This question seems very weird / complex"`** — because `S9` had a 4-word random word-salad `user` turn,
    causing Qwen4's 35B Oracle at `dec_pos` to trigger its refusal circuit, which `W_lin` baked straight into `L00–24`!

Two Pure-Geometry Fixes Tested Head-to-Head at `2.896B < 2.94B` (`L25–39 = 0.000B`, `0` dreams, `0` human data):
  1. **EXACT ANALYTIC RESIDUAL JACOBIAN `W_Jac = E[∂(Y_256 - Y_CUR)/∂x]` (LITERALLY ZERO `Y_t` REGRESSION!!):**
     Computed in closed form directly from the exact derivatives of `capped_silu(g·x)(u·x)` (and optional product-rule
     router derivative `∂p/∂x`) with Euler quadratic scaling `γ ∈ {0.50, 0.75, 1.00}` — mathematically IMPOSSIBLE
     to bake in any `"This question seems very weird"` refusal vector! Verified to `1e-5` against autograd in `--smoke`!
  2. **ZERO-GARBLED-USER `S11_UncondAsst` (`<|im_start|>system...<|im_start|>assistant\n<think>\n\n</think>\n\n[walk]`):**
     Removes the garbled user turn completely (plus mean-centered `W_lin_cent` with zero intercept bias!),
     and tracks explicit `DEC`-only cosine (`dc=...`) alongside `cos`, `tc`, `sk` at `L05..L39`!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import DynamicCache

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

from frontier_smooth_oracle_xray import SOCRATIC_5_PROMPTS, eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from smooth_core_frontier_xray import capped_silu  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from tangent_atlas_and_subspace_probe import capped_silu_and_deriv  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter31a_0text_highway_cov_and_isserlis_cp_4L import build_s3_vocab_wgraph_ids  # noqa: E402
from zt_iter31b_chat_highway_cov_and_cp_ceiling_4L import _chat_delimiter_ids  # noqa: E402
from zt_iter32c_fullseq_corebpe_body_sink_dec_xray import get_core_bpe_ascii_ids  # noqa: E402
from zt_iter36b_unified_40L_oracle_and_voronoi_stein_cp3 import _r2  # noqa: E402
from zt_iter43b_40L_silu_voronoi_stein_socratic_breakthrough import _rep4_score  # noqa: E402
from zt_iter47a_crack_L06_24_mid_choir_and_full40L_breakthrough import build_s9_clean_chat_wgraph  # noqa: E402
from zt_iter48a_sparse16_r2equalized_phase_transition_breakthrough import capture_oracle_s_traj  # noqa: E402
from zt_iter50b_cur_expert_manifold_folding_0dream_0reg import _pivoted_cholesky_select  # noqa: E402
from zt_iter50c_cur_manifold_body_balanced_and_subexpert_2p88B import apply_energy_conservation  # noqa: E402
from zt_iter52b_joint_coactivation_cur_and_total_energy_early_2p9B import _cent_r2  # noqa: E402
from zt_iter54a_unified_allsmooth_collective_cur_2p94B import (  # noqa: E402
    compute_layer_gram_and_coact,
    materialize_cur_only_op,
)
from zt_iter55a_10000x_gaussian_operator_dfolding_and_choir_xray import (  # noqa: E402
    build_top_ind_init,
    est_params_B_55a,
    eval_dfold_op,
    make_true_zero_op,
)

IMMUTABLE_56A_SNAP = Path("/content/cache/RCM_PURE_GEOM_VERIFIED_UNTOUCHED_56A.pt")
OPS_56A_CACHE = Path("/content/cache/zt_iter56a_best_40L_ops.pt")


@torch.no_grad()
def build_s11_uncond_asst_wgraph(
    W_emb: torch.Tensor,
    W_lm: torch.Tensor,
    tok: Any,
    core_ids: List[int],
    n_seqs: int = 320,
    a_len: int = 40,
    seed: int = 561,
) -> Tuple[torch.Tensor, int]:
    """ZERO-GARBLED-USER `0`-dreaming `W_lm @ W_emb^T` stream:
      `<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n[a_len clean walk]`
      Exact Qwen4 system + assistant-mode OS header with ZERO garbled user message -> ZERO refusal trigger!
    """
    hdr_txt = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    hdr_ids = tok.encode(hdr_txt, add_special_tokens=False)
    raw = build_s3_vocab_wgraph_ids(W_emb, W_lm, core_ids, hdr_ids[0], n_seqs=n_seqs, seq_len=1 + a_len, top_k=32, seed=seed)
    hdr_t = torch.tensor(hdr_ids, dtype=torch.long).unsqueeze(0).expand(n_seqs, -1)
    ids = torch.cat([hdr_t, raw[:, 1 : 1 + a_len]], dim=1)
    dec_pos = len(hdr_ids) - 1
    return ids, dec_pos


@torch.no_grad()
def compute_exact_residual_jacobian(
    chunks_L: List[Dict[str, torch.Tensor]],
    X_j: torch.Tensor,          # [N_j, D] fp32 on dev
    rw_f: torch.Tensor,         # [E, D] fp32 on dev
    T_v: float,
    mcap_v: float,
    sc_L: float,
    S_idx: List[int],
    A_mix: torch.Tensor,        # [E, K] fp32 on dev
    include_router_deriv: bool = False,
) -> torch.Tensor:
    """EXACT CLOSED-FORM ANALYTIC EXPECTED RESIDUAL JACOBIAN `E[∂(Y_256(x) - Y_CUR(x))/∂x]` (`[D, D]`, ZERO `Y_t` REGRESSION!)!

    Uses the exact identity `Y_256(x) - Y_CUR(x) = sum_{e=0}^{E-1} w_res_e(x) f_e(x)` where `w_res(x) = p(x) (I - A_pad)`.
      - Expert term: `E[sum_e w_res_e(x) ∂f_e/∂x] = sum_{e,c} d_{e,c} (α_bar_{e,c} g_{e,c}^T + β_bar_{e,c} u_{e,c}^T)`
      - Optional router product-rule term (`Soft T > 0`): `E[sum_e f_e(x) (∂w_res_e/∂x)^T]`!
    """
    dev = rw_f.device
    N, D = int(X_j.shape[0]), int(X_j.shape[1])
    P = router_probs_any(X_j, rw_f, T_v)  # [N, E]
    E = int(P.shape[1])
    K = len(S_idx)
    mc_opt = mcap_v if mcap_v > 0.0 else None

    # Exact residual weight matrix `M_res = I - A_pad` (`[E, E]`, so `w_res = P @ M_res`):
    A_pad = torch.zeros((E, E), dtype=torch.float32, device=dev)
    if K > 0:
        S_t = torch.tensor(S_idx, dtype=torch.long, device=dev)
        A_pad[:, S_t] = A_mix.float()
    W_res = P - torch.matmul(P, A_pad)  # [N, E]

    # Precompute router derivative factor `dP_coeff` if `include_router_deriv and T_v > 0`:
    # For `w_res = p @ M_res` where `M_res = I - A_pad`:
    # `∂w_res_e / ∂x = (1/T) * sum_a p_a (M_res_{a,e} - (p @ M_res)_e) r_a`
    # `= (1/T) * ( (p * M_res[:, e])^T R - w_res_e (p^T R) )`!
    R_bar = None
    M_res = None
    if include_router_deriv and T_v > 0.0:
        M_res = torch.eye(E, dtype=torch.float32, device=dev) - A_pad  # [E, E]
        R_bar = torch.matmul(P, rw_f)  # [N, D] = sum_a p_a r_a

    J_acc = torch.zeros((D, D), dtype=torch.float64, device=dev)
    for ch in chunks_L:
        e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
        gf, uf = ch["g_full"].float(), ch["u_full"].float()
        df = ch["dn_full"].float() * float(sc_L)
        for b0 in range(0, e1_i - e0_i, 16):
            b1 = min(b0 + 16, e1_i - e0_i)
            ec = b1 - b0
            e_sl = slice(e0_i + b0, e0_i + b1)
            wr = W_res[:, e_sl]  # [N, ec]
            gx = torch.einsum("ecd,nd->nec", gf[b0:b1], X_j)  # [N, ec, 512]
            ux = torch.einsum("ecd,nd->nec", uf[b0:b1], X_j)  # [N, ec, 512]
            phi, dphi = capped_silu_and_deriv(gx, mc_opt)     # [N, ec, 512]
            # Exact expert derivative expectations averaged over `N`:
            w3 = wr.unsqueeze(-1)  # [N, ec, 1]
            alpha_bar = (w3 * dphi * ux).mean(dim=0)  # [ec, 512]
            beta_bar = (w3 * phi).mean(dim=0)         # [ec, 512]
            # Accumulate `sum_{e,c} d_{e,c} (alpha_bar g^T + beta_bar u^T)`:
            da = df[b0:b1] * alpha_bar.unsqueeze(1)
            db = df[b0:b1] * beta_bar.unsqueeze(1)
            J_blk = torch.einsum("edc,eck->dk", da.double(), gf[b0:b1].double()) + torch.einsum("edc,eck->dk", db.double(), uf[b0:b1].double())
            J_acc.add_(J_blk)
            del alpha_bar, beta_bar, da, db, J_blk

            if include_router_deriv and T_v > 0.0 and M_res is not None and R_bar is not None:
                # Exact `f_e(x_n)` `[N, ec, D]`:
                fe = torch.einsum("edc,nec->ned", df[b0:b1], phi * ux)  # [N, ec, D]
                # `∂w_res_e/∂x` for `e in e_sl`: `[N, ec, D]`!
                # `(p * M_res[:, e_sl])` -> `[N, E, ec]` is big, so contract `(P @ diag) @ rw_f` cleanly:
                # Wait: `sum_a p_a M_res[a, e] r_a = ( (P[:,:,None] * rw_f[None,:,:]) )` -> do via `(P.T @ ...)` per `n`?
                # Even faster: `fe_t` `[N, ec, D]` -> we want `(1/(N*T)) sum_{n,e} fe[n,e,:] (sum_a P[n,a] M_res[a,e] r_a - wr[n,e] R_bar[n,:])^T`!
                # First term: `G_fe_M[n, a, d] = sum_{e in e_sl} fe[n, e, d] M_res[a, e]` -> `A_n = einsum('ned,ae->nad', fe, M_res[:, e_sl])`?
                # Better! Contract `n` FIRST? No, `P[n,a]` depends on `n`, so contract `e` -> `sum_{e} fe[n,e,d] M_res[a,e]`:
                # Notice `M_res[:, e_sl]` is `[E, ec]` (`256 × 16`)! `fe` is `[N, ec, D]`.
                # Let `Q_a_d = sum_n P[n, a] * sum_e fe[n, e, d] M_res[a, e] = sum_e M_res[a, e] * (sum_n P[n, a] fe[n, e, d])`!!
                # Look how tiny `S_aed = einsum('na,ned->aed', P, fe)`? Still `[256, 16, 2048]`, 32MB! Wait: sum over `e` FIRST:
                # `PM_e[n, a] = P[n, a] * M_res[a, e]` -> `sum_a PM_e[n,a] r_a` = `(P @ (M_res[:, e].unsqueeze(1) * rw_f))`? NO, loop `ec=16` is tiny!
                for k_loc in range(ec):
                    e_glob = e0_i + b0 + k_loc
                    # `dw_e = (1/T) * ( (P * M_res[:, e_glob]) @ rw_f - wr[:, k_loc:k_loc+1] * R_bar )` -> `[N, D]`!
                    dw_e = (torch.matmul(P * M_res[:, e_glob].unsqueeze(0), rw_f) - wr[:, k_loc : k_loc + 1] * R_bar) / float(T_v)
                    J_acc.addmm_(fe[:, k_loc, :].double().T, dw_e.double(), alpha=1.0 / float(N))
                    del dw_e
                del fe
            del gx, ux, phi, dphi, wr
        del gf, uf, df

    return J_acc.float()


@torch.no_grad()
def solve_centered_wlin_residual(
    op_init: Dict[str, Any],
    chunks_L: List[Dict[str, torch.Tensor]],
    X_body: torch.Tensor,       # [N, D] fp32 on dev (ZERO garbled-user `dec_pos`!)
    x_sink: torch.Tensor,       # [1, D] fp32 on dev
    rw_f: torch.Tensor,
    T_v: float,
    mcap_v: float,
    sc_L: float,
    centered: bool = True,
    lam_w: float = 0.15,
    bs: int = 1024,
) -> Dict[str, Any]:
    """Solve ONLY `W_lin [2048, 2048]` on frozen `CUR14` using clean `S11_UncondAsst` (`centered=True` strips ALL mean refusal bias!)."""
    dev = rw_f.device
    op = dict(op_init)
    op["has_wlin"] = False
    N, D = int(X_body.shape[0]), int(X_body.shape[1])
    mc_opt = mcap_v if mcap_v > 0.0 else None

    mu_x = X_body.mean(dim=0, keepdim=True) if centered else torch.zeros((1, D), device=dev)
    # First compute exact mean of `res` if centered:
    sum_res = torch.zeros((1, D), dtype=torch.float64, device=dev)
    if centered:
        for i0 in range(0, N, bs):
            i1 = min(i0 + bs, N)
            xb = X_body[i0:i1]
            pb = router_probs_any(xb, rw_f, T_v)
            yb = eval_true_top8_chunks(chunks_L, xb, rw_f) if (T_v < 0.0 and mc_opt is None) else eval_chunks_mode(chunks_L, xb, rw_f, "soft" if T_v > 0.0 else "top8", abs(T_v), mc_opt, sc_L)
            sum_res.add_((yb - eval_dfold_op(xb, pb, op)).double().sum(dim=0, keepdim=True))
            del xb, pb, yb
    mu_r = (sum_res / float(N)).float()

    G_x = torch.zeros((D, D), dtype=torch.float64, device=dev)
    B_x = torch.zeros((D, D), dtype=torch.float64, device=dev)
    for i0 in range(0, N, bs):
        i1 = min(i0 + bs, N)
        xb = X_body[i0:i1]
        pb = router_probs_any(xb, rw_f, T_v)
        yb = eval_true_top8_chunks(chunks_L, xb, rw_f) if (T_v < 0.0 and mc_opt is None) else eval_chunks_mode(chunks_L, xb, rw_f, "soft" if T_v > 0.0 else "top8", abs(T_v), mc_opt, sc_L)
        res = (yb - eval_dfold_op(xb, pb, op) - mu_r).double()
        xd = (xb - mu_x).double()
        G_x.addmm_(xd.T, xd)
        B_x.addmm_(xd.T, res)
        del xb, pb, yb, res, xd

    # Mildly anchor `pos = 0` sink (`2%` weight) so `W_lin` preserves `sk = 1.00`:
    ps = router_probs_any(x_sink, rw_f, T_v)
    ys_t = eval_true_top8_chunks(chunks_L, x_sink, rw_f) if (T_v < 0.0 and mc_opt is None) else eval_chunks_mode(chunks_L, x_sink, rw_f, "soft" if T_v > 0.0 else "top8", abs(T_v), mc_opt, sc_L)
    res_s = (ys_t - eval_dfold_op(x_sink, ps, op)).double()
    w_s = 0.02 * float(N)
    G_x.addmm_(x_sink.double().T, x_sink.double(), alpha=w_s)
    B_x.addmm_(x_sink.double().T, res_s, alpha=w_s)

    denom = float(N) + w_s
    G_x.div_(denom)
    B_x.div_(denom)
    G_x = 0.5 * (G_x + G_x.T)
    diag_g = torch.diagonal(G_x).clamp_min(0.0)
    tr_g = float(diag_g.mean().clamp_min(1e-12).item())
    lam_vec = float(lam_w) * diag_g + 1e-3 * tr_g
    idx = torch.arange(D, device=dev)
    G_x[idx, idx] += lam_vec
    L_ch, info = torch.linalg.cholesky_ex(G_x)
    W_sol = (torch.cholesky_solve(B_x, L_ch) if int(info.item()) == 0 else torch.linalg.lstsq(G_x, B_x).solution).float()
    op["has_wlin"] = True
    op["W_lin"] = W_sol.T.contiguous().to(torch.bfloat16)
    op["out_scale"] = 1.0
    del G_x, B_x, L_ch, W_sol
    return op


@torch.no_grad()
def eval_40L_56a_with_dec_cos(
    engine: Any,
    ops_40L: List[Dict[str, Any]],
    T_list: List[float],
    probes: List[Dict[str, Any]],
    ids_p: torch.Tensor,
    am_p: torch.Tensor,
    lp_list: List[int],
    h_ref_40: List[torch.Tensor],
    run_socratic: bool = True,
    max_new_tokens: int = 96,
) -> Dict[str, Any]:
    """40L eval tracking `cos`, `tc` (token-centered), `dc` (`DEC`-token-only cosine!), `sk` (`pos=0` sink), and norm ratio!"""
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    Bp, Tp = int(ids_p.shape[0]), int(ids_p.shape[1])
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
    traj: Dict[str, str] = {}
    for L in range(R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
        a_in, ha, ai = layer.attn_hyper_connection(hp)
        ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
        m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
        mf = m_in.reshape(-1, D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        op = ops_40L[L]
        if op.get("is_zero", False):
            co = torch.zeros_like(mf)
        else:
            px = router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), float(T_list[L]))
            co = eval_dfold_op(mf.float(), px, op).to(engine.dtype)
        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        if L in (5, 9, 14, 19, 24, 39):
            hr = h_ref_40[L].to(dev).float()
            h18 = hp[:18].float()
            cs, tcs, dcs, sks, nr = [], [], [], [], []
            for i in range(18):
                a_t = h18[i, 1 : lp_list[i] + 1]
                b_t = hr[i, 1 : lp_list[i] + 1]
                cs.append(float(F.cosine_similarity(a_t.reshape(1, -1), b_t.reshape(1, -1)).item()))
                a_c = (a_t - a_t.mean(dim=0, keepdim=True)).reshape(1, -1)
                b_c = (b_t - b_t.mean(dim=0, keepdim=True)).reshape(1, -1)
                tcs.append(float(F.cosine_similarity(a_c, b_c).item()))
                dcs.append(float(F.cosine_similarity(h18[i, lp_list[i] : lp_list[i] + 1], hr[i, lp_list[i] : lp_list[i] + 1]).item()))
                sks.append(float(F.cosine_similarity(h18[i, 0:1], hr[i, 0:1]).item()))
                nr.append(float(a_t.norm().item() / b_t.norm().clamp_min(1e-6).item()))
            traj[f"L{L:02d}"] = f"{sum(cs)/18:.2f}(tc={sum(tcs)/18:.2f},dc={sum(dcs)/18:.2f},sk={sum(sks)/18:.2f},{sum(nr)/18:.2f}x)"
    lg = F.linear(engine.final_mixer(hp), engine.lm_head_weight).float()
    sm = score_variant_logits(torch.stack([lg[i, lp_list[i]] for i in range(Bp)], dim=0).cpu(), probes, engine.tokenizer)["summary"]
    out: Dict[str, Any] = {"probes": sm, "traj": traj}

    if run_socratic:
        tok = engine.tokenizer
        eos_ids = {int(engine.text_cfg.eos_token_id)}
        if tok.eos_token_id is not None:
            eos_ids.add(int(tok.eos_token_id))
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            eos_ids.add(im_end)
        soc_out: Dict[str, Any] = {}
        for sk, sprompt in SOCRATIC_5_PROMPTS:
            prompt_ids = tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": sprompt}]), add_special_tokens=False)
            hist = list(prompt_ids)
            cache = DynamicCache(config=engine.text_cfg)
            cur = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
            gen_ids: List[int] = []
            for step in range(max_new_tokens):
                am_s = torch.ones((1, len(hist)), dtype=torch.long, device=dev)
                pe_s, idx_s, conv_s = engine._make_pos_and_masks(cur, am_s, cache=cache)
                hs = engine.embed_tokens(cur).repeat(1, 1, HC)
                for L in range(R):
                    layer = engine.layers[L]
                    if L == 1 and engine.ple_absorber is not None:
                        if step == 0:
                            hs = hs + engine.ple_absorber(cur, hs, engine.embed_tokens.weight).to(engine.dtype)
                        else:
                            p2 = torch.tensor([[hist[-3] if len(hist) >= 3 else -1, hist[-2] if len(hist) >= 2 else -1]], dtype=torch.long, device=dev)
                            hs = hs + engine.ple_absorber(cur, hs, engine.embed_tokens.weight, prev_two_ids=p2).to(engine.dtype)
                    a_in, ha, ai = layer.attn_hyper_connection(hs)
                    ao = layer.linear_attn(a_in, cache=cache, attention_mask=conv_s) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_s, attention_mask=idx_s, cache=cache)[0]
                    m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
                    mf = m_in.reshape(-1, D)
                    sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                    op = ops_40L[L]
                    if op.get("is_zero", False):
                        co = torch.zeros_like(mf)
                    else:
                        px = router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), float(T_list[L]))
                        co = eval_dfold_op(mf.float(), px, op).to(engine.dtype)
                    hs = hm + ((co + sh_o).view(1, int(cur.shape[1]), D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
                lg_s = F.linear(engine.final_mixer(hs[:, -1:, :]), engine.lm_head_weight).float()
                nxt = int(lg_s[0, 0].argmax().item())
                if nxt in eos_ids:
                    break
                gen_ids.append(nxt)
                hist.append(nxt)
                cur = torch.tensor([[nxt]], dtype=torch.long, device=dev)
            txt = tok.decode(gen_ids, skip_special_tokens=True).strip()
            soc_out[sk] = {"text": txt, "rep4": _rep4_score(txt), "n_tok": len(gen_ids)}
        out["socratic"] = soc_out
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        torch.manual_seed(0)
        E, C, D, K = 6, 8, 12, 2
        g_w = torch.randn(E, C, D) * 0.3
        u_w = torch.randn(E, C, D) * 0.3
        d_w = torch.randn(E, D, C) * 0.3
        rw = torch.randn(E, D) * 0.3
        chunks = [{"e0": 0, "e1": E, "g_full": g_w, "u_full": u_w, "dn_full": d_w}]
        S_idx = [1, 4]
        A_mix = torch.randn(E, K) * 0.2
        x0 = torch.randn(1, D)
        Tv, mc, sc = 0.65, 1.28, 1.3
        J_ana = compute_exact_residual_jacobian(chunks, x0, rw, Tv, mc, sc, S_idx, A_mix, include_router_deriv=True)

        def _f_res(x_vec: torch.Tensor) -> torch.Tensor:
            p = F.softmax((x_vec @ rw.T) / Tv, dim=-1)
            A_pad = torch.zeros(E, E)
            A_pad[:, torch.tensor(S_idx)] = A_mix
            wr = p - p @ A_pad
            y = torch.zeros(D)
            for e in range(E):
                phi = capped_silu(g_w[e] @ x_vec, mc)
                ux = u_w[e] @ x_vec
                y = y + wr[e] * (d_w[e] * sc @ (phi * ux))
            return y

        J_auto = torch.autograd.functional.jacobian(_f_res, x0.squeeze(0))
        err = float((J_ana - J_auto).abs().max().item())
        assert err < 1e-5, f"Analytic residual Jacobian mismatch: {err}"
        print(f"[zt_iter56a SMOKE PASS] Exact full product-rule residual Jacobian matches autograd (max_err={err:.2e})!")
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    core_ids = get_core_bpe_ascii_ids(tok, max_id=16384)
    ids_s9, dec_s9 = build_s9_clean_chat_wgraph(engine.embed_tokens.weight.data, engine.lm_head_weight.data, tok, core_ids, n_seqs=160, u_len=4, a_len=28, seed=471)
    dec_s9_i = int(dec_s9)
    # ZERO-GARBLED-USER `S11_UncondAsst` (`320` seqs × `~58` toks = `18,560` clean assistant-mode states, ZERO garbled user turn!):
    ids_s11, dec_s11_i = build_s11_uncond_asst_wgraph(engine.embed_tokens.weight.data, engine.lm_head_weight.data, tok, core_ids, n_seqs=320, a_len=40, seed=561)

    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = [len(s) - 1 for s in p_toks]
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1

    # Intrinsic median scale `sc_all` for ALL-SMOOTH `L00–05: T=0.50, L06–24: T=0.65, mcap=1.28, L25–39=ZERO`:
    m_t8 = capture_oracle_s_traj(engine, ids_s9, [-1.0] * R, [0.0] * R, [1.0] * R, zero_set=set(), max_L=25)
    sc_all = [1.0] * R
    for L in range(25):
        Tv = 0.50 if L < 6 else 0.65
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        X_sc = m_t8[L][:, 1:, :].float().reshape(-1, D)[::13][:512].to(dev)
        yn = eval_true_top8_chunks(chunks_L, X_sc, rw_f).norm(dim=-1)
        ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", Tv, 1.28, 1.0)
        sc_all[L] = min(10.0, max(0.5, float(torch.median(yn / ys.norm(dim=-1).clamp_min(1e-6)).item())))
        del chunks_L, X_sc, yn, ys
    del m_t8

    T_all = [0.50 if L < 6 else 0.65 for L in range(R)]
    mc_all = [1.28 if L < 25 else 0.0 for L in range(R)]
    z_25_39 = set(range(25, 40))

    m_s9 = capture_oracle_s_traj(engine, ids_s9, T_all, mc_all, sc_all, zero_set=z_25_39, max_L=25)
    m_s11_p = [capture_oracle_s_traj(engine, ids_s11[i : i + 160], T_all, mc_all, sc_all, zero_set=z_25_39, max_L=25) for i in range(0, 320, 160)]
    m_s11 = [torch.cat([p[L] for p in m_s11_p], dim=0) for L in range(25)]
    del m_s11_p

    # Capture Oracle `unseen_in` and `h_ref_all`:
    unseen_in: Dict[int, Dict[str, torch.Tensor]] = {}
    h_ref_all: List[torch.Tensor] = []
    with torch.no_grad():
        pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
        hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
        for L in range(R):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(hp)
            ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
            if L in (0, 3, 5, 9, 15, 21):
                m_r = m_in[:18].float()
                unseen_in[L] = {
                    "body": torch.cat([m_r[i, 1 : lp_list[i]] for i in range(18)], dim=0).cpu(),
                    "dec": torch.stack([m_r[i, lp_list[i]] for i in range(18)], dim=0).cpu(),
                }
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            if L in z_25_39:
                co = torch.zeros_like(mf)
            else:
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                co = eval_chunks_mode(chunks_L, mf.float(), layer.mlp.gate.weight.float().to(dev), "soft", T_all[L], mc_all[L], sc_all[L]).to(engine.dtype)
                del chunks_L
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            h_ref_all.append(hp[:18].cpu())
        del hp
    print(f"  [Setup] Ready in {time.time() - t0:.1f}s (S11_UncondAsst len={ids_s11.shape[1]}, ZERO garbled user turn!)", flush=True)

    # =========================================================================
    # PART 1 (40s): EXACT ANALYTIC JACOBIAN `W_Jac` vs `S11_UncondAsst` `W_lin` X-RAY (`L00, L03, L05, L09, L15, L21`)!
    # =========================================================================
    print("\n=== [PART 1: EXACT ANALYTIC JACOBIAN `W_Jac` (`0` `Y_t` REG!) vs `S11_UncondAsst` `W_lin` X-RAY] ===", flush=True)
    p1_res: Dict[str, Any] = {}
    for L in (0, 3, 5, 9, 15, 21):
        Tv, mc, sc = T_all[L], mc_all[L], sc_all[L]
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        x_b, x_d = unseen_in[L]["body"].to(dev), unseen_in[L]["dec"].to(dev)
        p_b, p_d = router_probs_any(x_b, rw_f, Tv), router_probs_any(x_d, rw_f, Tv)
        yt_b = eval_chunks_mode(chunks_L, x_b, rw_f, "soft", Tv, mc, sc)
        yt_d = eval_chunks_mode(chunks_L, x_d, rw_f, "soft", Tv, mc, sc)

        gi = compute_layer_gram_and_coact(chunks_L, m_s11[L][:160], dec_s11_i, rw_f, Tv, mc, sc)
        K_w = (gi["w_r"].unsqueeze(1) * gi["K_gram"]) * gi["w_r"].unsqueeze(0)
        S_14 = _pivoted_cholesky_select(K_w, 14)
        op_base = materialize_cur_only_op(chunks_L, gi, rw_f, Tv, mc, sc, S_14)
        op_base["has_wlin"] = False
        op_base["has_v0"] = False

        X_s11_b = m_s11[L][:, 1:, :].to(dev).float().reshape(-1, D)
        x_sink = m_s11[L][:, 0, :].to(dev).float().mean(dim=0, keepdim=True)
        X_j = X_s11_b[:: max(1, int(X_s11_b.shape[0]) // 512)][:512]

        J_exp = compute_exact_residual_jacobian(chunks_L, X_j, rw_f, Tv, mc, sc, S_14, op_base["A_mix"], include_router_deriv=False)
        J_full = compute_exact_residual_jacobian(chunks_L, X_j, rw_f, Tv, mc, sc, S_14, op_base["A_mix"], include_router_deriv=True)

        def _with_W(W_mat: torch.Tensor) -> Dict[str, Any]:
            o = dict(op_base)
            o["has_wlin"] = True
            o["W_lin"] = W_mat.to(torch.bfloat16)
            return o

        def _sc(op_l: Dict[str, Any]) -> Dict[str, Any]:
            yp_b, yp_d = eval_dfold_op(x_b, p_b, op_l), eval_dfold_op(x_d, p_d, op_l)
            rb, rmb = _r2(yt_b, yp_b)
            rd, _ = _r2(yt_d, yp_d)
            return {"B_unc": rb, "B_cent": _cent_r2(yt_b, yp_b), "B_rms": rmb, "D": rd}

        row = {
            "M0_CUR14_NoWlin": _sc(op_base),
            "M1a_WjacExp_g050": _sc(_with_W(0.50 * J_exp)),
            "M1b_WjacExp_g075": _sc(_with_W(0.75 * J_exp)),
            "M1c_WjacExp_g100": _sc(_with_W(1.00 * J_exp)),
            "M2a_WjacFull_g050": _sc(_with_W(0.50 * J_full)),
            "M2b_WjacFull_g075": _sc(_with_W(0.75 * J_full)),
            "M3_S11_Uncond_Wlin": _sc(solve_centered_wlin_residual(op_base, chunks_L, X_s11_b, x_sink, rw_f, Tv, mc, sc, centered=False, lam_w=0.15)),
            "M4_S11_Centered_Wlin": _sc(solve_centered_wlin_residual(op_base, chunks_L, X_s11_b, x_sink, rw_f, Tv, mc, sc, centered=True, lam_w=0.15)),
        }
        p1_res[f"L{L:02d}"] = row
        print(f"  L{L:02d} (T={Tv}):", flush=True)
        for vn, sd in row.items():
            print(f"    {vn:<22} | B_unc={sd['B_unc']:+.4f} B_cent={sd['B_cent']:+.4f} ({sd['B_rms']:.2f}x) | DEC={sd['D']:+.4f}", flush=True)
        del chunks_L, gi, K_w, X_s11_b, X_j, J_exp, J_full, op_base
    torch.cuda.empty_cache()

    # Auto-pick best Euler scale `gamma` for `WjacExp` and `WjacFull`:
    def _mean_bc_d(key: str) -> float:
        return sum(0.5 * p1_res[f"L{L:02d}"][key]["B_cent"] + 0.5 * p1_res[f"L{L:02d}"][key]["D"] for L in (0, 3, 5, 9, 15, 21)) / 6.0

    best_ge = max([(0.50, "M1a_WjacExp_g050"), (0.75, "M1b_WjacExp_g075"), (1.00, "M1c_WjacExp_g100")], key=lambda t: _mean_bc_d(t[1]))[0]
    best_gf = max([(0.50, "M2a_WjacFull_g050"), (0.75, "M2b_WjacFull_g075")], key=lambda t: _mean_bc_d(t[1]))[0]
    print(f"\n  [Auto-Selected Euler Scales] best_gamma_exp={best_ge}, best_gamma_full={best_gf}", flush=True)

    # =========================================================================
    # PART 2 (2.5m): `< 2.94B` `FULL_40L` PURE-GEOMETRY CHAMPIONS WITH `dc` (`DEC`-ONLY COS!) + LIVE SOCRATIC!
    # =========================================================================
    print("\n=== [PART 2: `< 2.94B` `FULL_40L` `W_Jac` (`0` `Y_t` REG!) vs `S11_UncondAsst` + `dc` AUTOPSY + LIVE SOCRATIC] ===", flush=True)

    def _to_cpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in op.items()}

    def _to_gpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in op.items()}

    zero_15_cpu = [make_true_zero_op(D) for _ in range(15)]

    ops_j0_nowlin: List[Dict[str, Any]] = []
    ops_j1_wje: List[Dict[str, Any]] = []
    ops_j2_wjf: List[Dict[str, Any]] = []
    ops_j3_s11u: List[Dict[str, Any]] = []
    ops_j4_s11c: List[Dict[str, Any]] = []

    for L in range(25):
        Tv, mc, sc = T_all[L], mc_all[L], sc_all[L]
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        gi = compute_layer_gram_and_coact(chunks_L, m_s11[L][:160], dec_s11_i, rw_f, Tv, mc, sc)
        K_w = (gi["w_r"].unsqueeze(1) * gi["K_gram"]) * gi["w_r"].unsqueeze(0)
        S_16 = _pivoted_cholesky_select(K_w, 16)
        S_14 = S_16[:14]

        o0 = materialize_cur_only_op(chunks_L, gi, rw_f, Tv, mc, sc, S_16 if L < 21 else S_16[:15])
        o0["has_wlin"] = False
        o0["has_v0"] = False
        ops_j0_nowlin.append(_to_cpu(o0))

        ob = materialize_cur_only_op(chunks_L, gi, rw_f, Tv, mc, sc, S_14)
        ob["has_wlin"] = False
        ob["has_v0"] = False

        X_s11_b = m_s11[L][:, 1:, :].to(dev).float().reshape(-1, D)
        x_sink = m_s11[L][:, 0, :].to(dev).float().mean(dim=0, keepdim=True)
        X_j = X_s11_b[:: max(1, int(X_s11_b.shape[0]) // 512)][:512]

        Je = compute_exact_residual_jacobian(chunks_L, X_j, rw_f, Tv, mc, sc, S_14, ob["A_mix"], include_router_deriv=False)
        Jf = compute_exact_residual_jacobian(chunks_L, X_j, rw_f, Tv, mc, sc, S_14, ob["A_mix"], include_router_deriv=True)

        o1 = dict(ob)
        o1["has_wlin"] = True
        o1["W_lin"] = (best_ge * Je).to(torch.bfloat16)
        o2 = dict(ob)
        o2["has_wlin"] = True
        o2["W_lin"] = (best_gf * Jf).to(torch.bfloat16)
        o3 = solve_centered_wlin_residual(ob, chunks_L, X_s11_b, x_sink, rw_f, Tv, mc, sc, centered=False, lam_w=0.15)
        o4 = solve_centered_wlin_residual(ob, chunks_L, X_s11_b, x_sink, rw_f, Tv, mc, sc, centered=True, lam_w=0.15)

        ops_j1_wje.append(_to_cpu(o1))
        ops_j2_wjf.append(_to_cpu(o2))
        ops_j3_s11u.append(_to_cpu(o3))
        ops_j4_s11c.append(_to_cpu(o4))
        del chunks_L, gi, K_w, o0, ob, X_s11_b, X_j, Je, Jf, o1, o2, o3, o4
    torch.cuda.empty_cache()

    core_res: Dict[str, Any] = {}
    best_key = (-1.0, -99.0)
    best_name = ""
    best_ops: Optional[List[Dict[str, Any]]] = None
    verified_saved = False

    def _eval_log(cname: str, ops_c: List[Dict[str, Any]], Tl_c: List[float]) -> Dict[str, Any]:
        nonlocal best_key, best_name, best_ops, verified_saved
        est_B = est_params_B_55a(ops_c, D=D, base_B=1.690)
        ops_g = [_to_gpu(op) for op in ops_c]
        ev = eval_40L_56a_with_dec_cos(engine, ops_g, Tl_c, probes, ids_p, am_p, lp_list, h_ref_40=h_ref_all, run_socratic=True, max_new_tokens=96)
        del ops_g
        torch.cuda.empty_cache()
        ov, tr = ev["probes"]["overall_reasoning"], ev["probes"]["trivia_trap"]
        core_res[cname] = {"est_B": est_B, "Full_40L": ev}
        print(
            f"\n  [{cname}] ({est_B:.3f}B) | ch={100*ov['choice_acc']:.1f}% t1={100*ov['top1_acc']:.1f}% "
            f"p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} | TRIV={100*tr['top1_acc']:.1f}% (p={tr['mean_prob']:.3f})",
            flush=True,
        )
        print(f"    traj: {ev['traj']}", flush=True)
        for sk, sv in ev["socratic"].items():
            print(f"    [{sk}] rep4={sv['rep4']:.3f}: {sv['text'].replace(chr(10), ' / ')[:160]}", flush=True)
        if est_B <= 2.94 and (ov["top1_acc"], ov["mean_margin"]) > best_key:
            best_key = (ov["top1_acc"], ov["mean_margin"])
            best_name = cname
            best_ops = ops_c
        if (not verified_saved) and est_B <= 2.94 and ov["top1_acc"] >= 0.555 and tr["top1_acc"] <= 0.125:
            torch.save({"name": cname, "est_B": est_B, "T_list": Tl_c, "ops_40L": ops_c, "metrics": core_res[cname]}, str(IMMUTABLE_56A_SNAP))
            verified_saved = True
            print(f"\n  *** [IMMUTABLE VERIFIED CHECKPOINT SAVED!] -> {IMMUTABLE_56A_SNAP} ({cname}, {est_B:.3f}B, t1={100*ov['top1_acc']:.1f}%) ***", flush=True)
        return ev

    _eval_log("J0_S11_CUR16_NoWlin_EnC", apply_energy_conservation(ops_j0_nowlin, 0.5, 1.15) + zero_15_cpu, T_all)
    ev1 = _eval_log(f"J1_CUR14 + ExactWjacExp_g{int(100*best_ge)}_0Reg", ops_j1_wje + zero_15_cpu, T_all)
    ev2 = _eval_log(f"J2_CUR14 + ExactWjacFull_g{int(100*best_gf)}_0Reg", ops_j2_wjf + zero_15_cpu, T_all)
    ev3 = _eval_log("J3_CUR14 + S11_Uncond_Wlin", ops_j3_s11u + zero_15_cpu, T_all)
    ev4 = _eval_log("J4_CUR14 + S11_Centered_Wlin", ops_j4_s11c + zero_15_cpu, T_all)

    # Also build `J5_Coupled`: Whole-System Coupled Compressed Highway (`m_rcm[L]`) for whichever of `J1..J4` won!
    j_map = {"j1": ev1, "j2": ev2, "j3": ev3, "j4": ev4}
    win_j = max(j_map, key=lambda k: (j_map[k]["probes"]["overall_reasoning"]["top1_acc"], j_map[k]["probes"]["overall_reasoning"]["mean_prob"]))
    print(f"\n  [Winner of J1..J4] {win_j} -> Building J5_Coupled_{win_j} (Whole-System Coupled Compressed Highway, 2.896B)!", flush=True)

    ops_j5_c: List[Dict[str, Any]] = []
    with torch.no_grad():
        N_s, T_s = int(ids_s11.shape[0]), int(ids_s11.shape[1])
        h_cpu = torch.cat([engine.embed_tokens(ids_s11[i : i + 160].to(dev)).repeat(1, 1, HC).cpu() for i in range(0, N_s, 160)], dim=0)
        for L in range(25):
            layer = engine.layers[L]
            Tv, mc, sc = T_all[L], mc_all[L], sc_all[L]
            m_rcm_L = torch.empty((N_s, T_s, D), dtype=torch.bfloat16, device="cpu")
            h_mid_parts = []
            for b0 in range(0, N_s, 80):
                b1 = min(b0 + 80, N_s)
                ids_b = ids_s11[b0:b1].to(dev)
                am_b = torch.ones((b1 - b0, T_s), dtype=torch.long, device=dev)
                pe_b, idx_b, conv_b = engine._make_pos_and_masks(ids_b, am_b, cache=None)
                hb = h_cpu[b0:b1].to(dev)
                if L == 1 and engine.ple_absorber is not None:
                    hb = hb + engine.ple_absorber(ids_b, hb, engine.embed_tokens.weight).to(engine.dtype)
                a_in, ha, ai = layer.attn_hyper_connection(hb)
                ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_b) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_b, attention_mask=idx_b, cache=None)[0]
                m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
                m_rcm_L[b0:b1] = m_in.cpu()
                h_mid_parts.append((hm.cpu(), mi.cpu()))
                del hb, a_in, ha, ai, ao, m_in, hm, mi

            rw_f = layer.mlp.gate.weight.float().to(dev)
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            gi = compute_layer_gram_and_coact(chunks_L, m_rcm_L[:160], dec_s11_i, rw_f, Tv, mc, sc)
            K_w = (gi["w_r"].unsqueeze(1) * gi["K_gram"]) * gi["w_r"].unsqueeze(0)
            S_14 = _pivoted_cholesky_select(K_w, 14)
            ob = materialize_cur_only_op(chunks_L, gi, rw_f, Tv, mc, sc, S_14)
            ob["has_wlin"] = False
            ob["has_v0"] = False
            X_b = m_rcm_L[:, 1:, :].to(dev).float().reshape(-1, D)
            x_sk = m_rcm_L[:, 0, :].to(dev).float().mean(dim=0, keepdim=True)
            X_j = X_b[:: max(1, int(X_b.shape[0]) // 512)][:512]
            if win_j == "j1":
                op_c = dict(ob)
                op_c["has_wlin"] = True
                op_c["W_lin"] = (best_ge * compute_exact_residual_jacobian(chunks_L, X_j, rw_f, Tv, mc, sc, S_14, ob["A_mix"], False)).to(torch.bfloat16)
            elif win_j == "j2":
                op_c = dict(ob)
                op_c["has_wlin"] = True
                op_c["W_lin"] = (best_gf * compute_exact_residual_jacobian(chunks_L, X_j, rw_f, Tv, mc, sc, S_14, ob["A_mix"], True)).to(torch.bfloat16)
            elif win_j == "j3":
                op_c = solve_centered_wlin_residual(ob, chunks_L, X_b, x_sk, rw_f, Tv, mc, sc, centered=False, lam_w=0.15)
            else:
                op_c = solve_centered_wlin_residual(ob, chunks_L, X_b, x_sk, rw_f, Tv, mc, sc, centered=True, lam_w=0.15)

            for b0, (hm_c, mi_c) in zip(range(0, N_s, 80), h_mid_parts):
                b1 = min(b0 + 80, N_s)
                mf = m_rcm_L[b0:b1].to(dev).reshape(-1, D)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                px = router_probs_any(mf.float(), rw_f, Tv)
                co = eval_dfold_op(mf.float(), px, op_c).to(engine.dtype)
                h_cpu[b0:b1] = (hm_c.to(dev) + ((co + sh_o).view(b1 - b0, T_s, D).unsqueeze(-2) * mi_c.to(dev).unsqueeze(-1)).flatten(-2)).cpu()
                del mf, sh_o, px, co
            ops_j5_c.append(_to_cpu(op_c))
            del chunks_L, gi, K_w, ob, X_b, X_j, op_c, m_rcm_L, h_mid_parts
        del h_cpu
    torch.cuda.empty_cache()

    _eval_log(f"J5_Coupled_{win_j}_2p90B", ops_j5_c + zero_15_cpu, T_all)

    if best_ops is not None:
        torch.save({"name": best_name, "T_list": T_all, "ops_40L": best_ops}, str(OPS_56A_CACHE))

    out = {
        "phase": "zt_iter56a_exact_analytic_jacobian_and_nouser_wlin_2p9B",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "best_ge": best_ge,
        "best_gf": best_gf,
        "win_j": win_j,
        "best_name": best_name,
        "verified_saved": verified_saved,
        "p1_res": p1_res,
        "core_res": core_res,
    }
    _atomic_json_save(out, out_dir / "zt_iter56a_exact_analytic_jacobian_and_nouser_wlin_2p9B.json")
    print(f"\n[DONE] ZT-Iter 56A complete in {(time.time() - t0)/60.0:.2f} min! Best(<2.94B)={best_name}", flush=True)


if __name__ == "__main__":
    main()
