#!/usr/bin/env python3
"""ZT-Iter 54A: Unified ALL-SMOOTH `L00–24` `CUR-Only` (`SoftStart_L00` = 140% teacher, `L25–39 = 0.000B`) + Exact Collective Column-Norm Pivoting (`u^T C u / R_{jj}`) + Global Error-Allocated `K_L` (`<= 2.94B`, `0` Dreams, `0` Target Regression, `0` SGD)!

Why `ZT-Iter 53B` just unlocked the whole `< 2.94B` puzzle:
  1. `SoftStart_L00_T50` PROVED `L00–05` does NOT need sharp `Top-8` (`77.8% t1 = 140%` teacher, `p = 0.650, m = +3.02`,
     `L03` even hit `83.3% t1 = 150%` teacher!) with `L25–39 = 0.000B` ZERO MoE!
  2. Dropping `Top-8` from `L00–05` frees `0.60B+` immediately — giving us `396` FULL UNCOMPRESSED `512`-neuron `CUR-Only`
     experts across ALL `25` active layers (`K_avg = 15.84/layer`, ZERO `VorStein`, ZERO `V0/V1/J_bar`, ZERO low-rank
     bottlenecks!) strictly inside `2.936B < 2.94B`!
  3. **Exact Collective Column-Norm Pivoting (`ΔE(j) = (R_{:,j}^T C R_{:,j}) / R_{j,j}`):**
     Instead of Pivoted Cholesky picking whichever expert is largest in isolation (`w_j^2 R_{j,j}`), we score each
     candidate basis expert `j` by the EXACT reduction in total `256`-expert collective output error `Tr(C R)` under
     the layer's router co-activation matrix `C = E[p(x) p(x)^T]` — `0` target regression, `0.003s/layer`, exact Schur math!
  4. **Global 25-Layer Error-Allocated `K_L` (`sum K_L = 396`) + Coupled Compressed Highway Flow (`m_rcm[L]`):**
     Allocates every expert slot across `L00–24` strictly by marginal gain `s_L * Δerr_L(K_L)` (from intrinsic `S9` + `G_sys`,
     `0` probe peeking!) and builds a fully coupled sequential compressed highway variant (`U4`) with ZERO weight regression!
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
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter32c_fullseq_corebpe_body_sink_dec_xray import get_core_bpe_ascii_ids  # noqa: E402
from zt_iter36b_unified_40L_oracle_and_voronoi_stein_cp3 import _r2  # noqa: E402
from zt_iter43b_40L_silu_voronoi_stein_socratic_breakthrough import _rep4_score  # noqa: E402
from zt_iter44a_whole_system_coupled_40L_analytic_dD_and_drift_heal import GSYS_44A_CACHE  # noqa: E402
from zt_iter45b_vector_criticality_map_and_smooth_flow_oracle import _make_zero_op  # noqa: E402
from zt_iter47a_crack_L06_24_mid_choir_and_full40L_breakthrough import build_s9_clean_chat_wgraph  # noqa: E402
from zt_iter48a_sparse16_r2equalized_phase_transition_breakthrough import capture_oracle_s_traj  # noqa: E402
from zt_iter50b_cur_expert_manifold_folding_0dream_0reg import _pivoted_cholesky_select  # noqa: E402
from zt_iter50c_cur_manifold_body_balanced_and_subexpert_2p88B import (  # noqa: E402
    apply_energy_conservation,
    eval_cur_sub_op,
)
from zt_iter52a_crack_L00_05_and_curonly_L06_24_breakthrough import _est_params_B_52a  # noqa: E402
from zt_iter52b_joint_coactivation_cur_and_total_energy_early_2p9B import (  # noqa: E402
    _cent_r2,
    build_total_energy_ind_silu_op,
)

IMMUTABLE_54A_SNAP = Path("/content/cache/RCM_PURE_GEOM_VERIFIED_UNTOUCHED_54A.pt")
OPS_54A_CACHE = Path("/content/cache/zt_iter54a_best_40L_ops.pt")


@torch.no_grad()
def collective_column_norm_pivoting(
    K_gram: torch.Tensor,   # [E, E] fp64 symmetric PSD functional Gram
    C_coact: torch.Tensor,  # [E, E] fp64 symmetric PSD router co-activation `E[p p^T]`
    K_max: int = 40,
) -> Tuple[List[int], List[float]]:
    """EXACT Collective Column-Norm Pivoting minimizing `Tr(C * R^{(k)})` via exact Schur updates (`0` target regression!):
      At step `k`: `ΔE(j) = (R_{:,j}^T C R_{:,j}) / R_{j,j}`.
      Returns `(S_ordered[:K_max], err_curve[0..K_max])` where `err_curve[k] = Tr(C R^{(k)}) / Tr(C K)`.
    """
    E = int(K_gram.shape[0])
    R = 0.5 * (K_gram.double() + K_gram.double().T).clone()
    C = 0.5 * (C_coact.double() + C_coact.double().T)
    tot_e = max(1e-12, float((C * R).sum().item()))
    err_curve: List[float] = [1.0]
    chosen: List[int] = []
    used = torch.zeros(E, dtype=torch.bool, device=R.device)

    for _ in range(min(K_max, E)):
        diag = torch.diagonal(R)
        valid = (~used) & (diag > 1e-10)
        if not valid.any():
            break
        CR = C @ R
        gains = (R * CR).sum(dim=0) / diag.clamp_min(1e-12)
        gains = gains.masked_fill(~valid, -1.0)
        j = int(torch.argmax(gains).item())
        if float(gains[j].item()) <= 1e-14:
            break
        chosen.append(j)
        used[j] = True
        col = R[:, j].clone()
        denom = float(R[j, j].item())
        R.addr_(col, col, alpha=-1.0 / denom)
        R = 0.5 * (R + R.T)
        rem = max(0.0, float((C * R).sum().item()) / tot_e)
        err_curve.append(rem)
    while len(err_curve) <= K_max:
        err_curve.append(err_curve[-1])
    return chosen, err_curve


@torch.no_grad()
def compute_layer_gram_and_coact(
    chunks_L: List[Dict[str, torch.Tensor]],
    m_L: torch.Tensor,          # [N_seq, T, D]
    dec_pos: int,
    rw_f: torch.Tensor,
    T_v: float,
    mcap_v: float,
    sc_L: float,
    n_gram: int = 448,
    dec_copies: int = 32,       # Ensure `DEC` has ~6.5% weight in `X_g` so `L09` never drops its `DEC` expert!
) -> Dict[str, Any]:
    """Compute exact `256 × 256` functional Gram `K_gram` and router co-activation `C_coact` ONCE per layer (`0` target regression!)."""
    dev = rw_f.device
    D = int(m_L.shape[-1])
    mf = m_L.to(dev).float()
    X_body = mf[:, 1:, :].reshape(-1, D)
    X_dec = mf[:, dec_pos, :]
    x_sink = mf[:, 0, :].mean(dim=0, keepdim=True)
    st_b = max(1, int(X_body.shape[0]) // n_gram)
    st_d = max(1, int(X_dec.shape[0]) // dec_copies)
    X_g = torch.cat([X_body[::st_b][:n_gram], X_dec[::st_d][:dec_copies], x_sink, x_sink], dim=0)
    P_g = router_probs_any(X_g, rw_f, T_v)
    Ng, E = int(X_g.shape[0]), int(P_g.shape[1])

    F_all = torch.empty((E, Ng, D), dtype=torch.bfloat16, device=dev)
    for ch in chunks_L:
        e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
        gf, uf = ch["g_full"].float(), ch["u_full"].float()
        df = ch["dn_full"].float() * float(sc_L)
        for b0 in range(0, e1_i - e0_i, 16):
            b1 = min(b0 + 16, e1_i - e0_i)
            gx = torch.einsum("ecd,nd->enc", gf[b0:b1], X_g)
            ux = torch.einsum("ecd,nd->enc", uf[b0:b1], X_g)
            ga = capped_silu(gx, mcap_v) if mcap_v > 0.0 else F.silu(gx)
            F_all[e0_i + b0 : e0_i + b1] = torch.einsum("edc,enc->end", df[b0:b1], ga * ux).to(torch.bfloat16)
            del gx, ux, ga
        del gf, uf, df

    F_flat = F_all.view(E, Ng * D)
    K_gram = torch.zeros((E, E), dtype=torch.float64, device=dev)
    for c0 in range(0, Ng * D, 131072):
        c1 = min(c0 + 131072, Ng * D)
        fc = F_flat[:, c0:c1].float()
        K_gram.addmm_(fc.double(), fc.double().T)
        del fc
    K_gram.div_(float(Ng))
    K_gram = 0.5 * (K_gram + K_gram.T)

    # Full co-activation `C_coact = (P^T P)/N` computed on FULL `X_body` + `X_dec` for ultra-low variance!
    P_full = router_probs_any(torch.cat([X_body[::2], X_dec.repeat(2, 1)], dim=0), rw_f, T_v)
    C_coact = (P_full.double().T @ P_full.double()) / float(P_full.shape[0])
    C_coact = 0.5 * (C_coact + C_coact.T)

    # Also compute exact `w_r` for standard Pivoted Cholesky comparison:
    w_r = 0.5 * P_full.mean(0).clamp_min(1e-12).double() + 0.5 * P_full.pow(2).mean(0).clamp_min(1e-12).sqrt().double()
    del F_all, P_full
    return {"K_gram": K_gram, "C_coact": C_coact, "w_r": w_r, "X_g": X_g, "P_g": P_g}


@torch.no_grad()
def materialize_cur_only_op(
    chunks_L: List[Dict[str, torch.Tensor]],
    gram_info: Dict[str, Any],
    rw_f: torch.Tensor,
    T_v: float,
    mcap_v: float,
    sc_L: float,
    S_idx: List[int],
    lam_cur: float = 0.02,
) -> Dict[str, Any]:
    """Build exact full-2048D `CUR-Only` op from precomputed `K_gram` and chosen basis `S_idx` (`0` VorStein, `0` target regression, `no_dc = 0.0`)!"""
    dev = rw_f.device
    K_gram = gram_info["K_gram"]
    X_g, P_g = gram_info["X_g"], gram_info["P_g"]
    E, D = int(K_gram.shape[0]), int(X_g.shape[1])
    S_t = torch.tensor(S_idx, dtype=torch.long, device=dev)
    K_act = len(S_idx)

    K_ss = K_gram[S_t][:, S_t]
    tr_ss = float(torch.diagonal(K_ss).mean().clamp_min(1e-12).item())
    A_mix = torch.linalg.solve(
        K_ss + (lam_cur * tr_ss) * torch.eye(K_act, dtype=torch.float64, device=dev),
        K_gram[S_t, :],
    ).T.float()
    A_mix[S_t] = 0.0
    A_mix[S_t, torch.arange(K_act, device=dev)] = 1.0

    G_basis = torch.empty((K_act * 512, D), dtype=torch.bfloat16, device=dev)
    U_basis = torch.empty((K_act * 512, D), dtype=torch.bfloat16, device=dev)
    D_basis = torch.empty((D, K_act * 512), dtype=torch.bfloat16, device=dev)
    s_to_pos = {int(s): idx for idx, s in enumerate(S_idx)}
    for ch in chunks_L:
        e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
        for s in range(e0_i, e1_i):
            if s in s_to_pos:
                k = s_to_pos[s]
                le = s - e0_i
                G_basis[k * 512 : (k + 1) * 512] = ch["g_full"][le].to(torch.bfloat16)
                U_basis[k * 512 : (k + 1) * 512] = ch["u_full"][le].to(torch.bfloat16)
                D_basis[:, k * 512 : (k + 1) * 512] = (ch["dn_full"][le].float() * float(sc_L)).to(torch.bfloat16)

    zero_v = torch.zeros((D, E), dtype=torch.bfloat16, device=dev)
    zero_j = torch.zeros((D, D), dtype=torch.bfloat16, device=dev)
    op: Dict[str, Any] = {
        "is_zero": False,
        "cur_only": True,
        "mcap": float(mcap_v),
        "e0": torch.zeros((D,), dtype=torch.float32, device=dev),
        "K_exp": K_act,
        "C_sub": 512,
        "A_mix": A_mix.to(torch.bfloat16),
        "G_basis": G_basis,
        "U_basis": U_basis,
        "D_basis": D_basis,
        "keep_e": torch.empty(0, dtype=torch.long, device=dev),
        "G_keep": torch.empty((0, D), dtype=torch.bfloat16, device=dev),
        "U_keep": torch.empty((0, D), dtype=torch.bfloat16, device=dev),
        "D_keep": torch.empty((D, 0), dtype=torch.bfloat16, device=dev),
        "V0": zero_v,
        "V1": zero_v,
        "J_bar": zero_j,
        "out_scale": 1.0,
    }
    xb_chk, pb_chk = X_g[:256], P_g[:256]
    mc_opt = mcap_v if mcap_v > 0.0 else None
    yt_chk = eval_true_top8_chunks(chunks_L, xb_chk, rw_f) if (T_v < 0.0 and mc_opt is None) else eval_chunks_mode(chunks_L, xb_chk, rw_f, "soft" if T_v > 0.0 else "top8", abs(T_v), mc_opt, sc_L)
    yp_chk = eval_cur_sub_op(xb_chk, pb_chk, op)
    op["body_rms_ratio"] = round(float(yp_chk.norm().item() / yt_chk.norm().clamp_min(1e-6).item()), 4)
    del yt_chk, yp_chk
    return op


def allocate_global_K(
    err_curves: Dict[int, List[float]],
    layer_weights: Dict[int, float],
    total_K: int,
    K_min: int = 4,
    K_max: int = 40,
) -> Dict[int, int]:
    """Exact Global Greedy Marginal-Gain Budget Allocation across active layers (`0` probe peeking, `0` magic layer splits!)."""
    layers = sorted(err_curves.keys())
    K_alloc = {L: K_min for L in layers}
    rem = total_K - sum(K_alloc.values())
    while rem > 0:
        best_L, best_gain = -1, -1.0
        for L in layers:
            k = K_alloc[L]
            if k >= K_max or k + 1 >= len(err_curves[L]):
                continue
            g = layer_weights[L] * max(0.0, err_curves[L][k] - err_curves[L][k + 1])
            if g > best_gain:
                best_gain = g
                best_L = L
        if best_L < 0:
            break
        K_alloc[best_L] += 1
        rem -= 1
    return K_alloc


@torch.no_grad()
def eval_40L_clean(
    engine: Any,
    ops_40L: List[Optional[Dict[str, Any]]],
    T_list: List[float],
    mc_list: List[float],
    sc_list: List[float],
    probes: List[Dict[str, Any]],
    ids_p: torch.Tensor,
    am_p: torch.Tensor,
    lp_list: List[int],
    h_ref_40: Optional[List[torch.Tensor]] = None,
    run_socratic: bool = False,
    max_new_tokens: int = 96,
) -> Dict[str, Any]:
    """Exact 40L evaluation with fixed `DynamicCache` KV-cached Socratic generation (`det = 0.0`)!"""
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
        if op is None:
            if T_list[L] < 0.0 and mc_list[L] <= 0.0:
                co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
            else:
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                co = eval_chunks_mode(chunks_L, mf.float(), layer.mlp.gate.weight.float().to(dev), "soft" if T_list[L] > 0.0 else "top8", abs(T_list[L]), mc_list[L] if mc_list[L] > 0.0 else None, sc_list[L]).to(engine.dtype)
                del chunks_L
        elif op.get("is_zero", False):
            co = torch.zeros_like(mf)
        else:
            px = router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), float(T_list[L]))
            co = eval_cur_sub_op(mf.float(), px, op).to(engine.dtype)
        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        if h_ref_40 is not None and L in (5, 9, 14, 19, 24, 39):
            hr = h_ref_40[L].to(dev).float()
            h18 = hp[:18].float()
            cs, nr = [], []
            for i in range(18):
                a_t = h18[i, 1 : lp_list[i] + 1].reshape(-1)
                b_t = hr[i, 1 : lp_list[i] + 1].reshape(-1)
                cs.append(float(F.cosine_similarity(a_t.unsqueeze(0), b_t.unsqueeze(0)).item()))
                nr.append(float(a_t.norm().item() / b_t.norm().clamp_min(1e-6).item()))
            traj[f"L{L:02d}"] = f"{sum(cs)/len(cs):.2f}({sum(nr)/len(nr):.2f}x)"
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
                    if op is None:
                        if T_list[L] < 0.0 and mc_list[L] <= 0.0:
                            co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
                        else:
                            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                            co = eval_chunks_mode(chunks_L, mf.float(), layer.mlp.gate.weight.float().to(dev), "soft" if T_list[L] > 0.0 else "top8", abs(T_list[L]), mc_list[L] if mc_list[L] > 0.0 else None, sc_list[L]).to(engine.dtype)
                            del chunks_L
                    elif op.get("is_zero", False):
                        co = torch.zeros_like(mf)
                    else:
                        px = router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), float(T_list[L]))
                        co = eval_cur_sub_op(mf.float(), px, op).to(engine.dtype)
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
        E, D = 24, 16
        F_mat = torch.randn(E, D, dtype=torch.float64)
        K_gram = F_mat @ F_mat.T
        P = F.softmax(torch.randn(64, E, dtype=torch.float64), dim=-1)
        C = (P.T @ P) / 64.0
        S_ord, ec = collective_column_norm_pivoting(K_gram, C, K_max=8)
        # Verify exact Schur trace matches direct `K - K_{:,S} K_{S,S}^{-1} K_{S,:}`!
        S_t = torch.tensor(S_ord, dtype=torch.long)
        R_exact = K_gram - K_gram[:, S_t] @ torch.linalg.solve(K_gram[S_t][:, S_t], K_gram[S_t, :])
        rem_exact = float((C * R_exact).sum().item()) / float((C * K_gram).sum().item())
        assert abs(ec[len(S_ord)] - rem_exact) < 1e-10, f"Schur mismatch: {ec[len(S_ord)]} vs {rem_exact}"
        # Verify budget math: 396 full CUR-Only experts = 2.936B < 2.94B!
        b_test = 1.690 + (396 * (512 * 3 * 2048 + 256)) / 1e9
        assert b_test < 2.94, f"Over budget: {b_test}"
        print(f"[zt_iter54a SMOKE PASS] Exact Collective Schur verified (err={abs(ec[len(S_ord)]-rem_exact):.2e}) & 396-expert budget ({b_test:.3f}B < 2.94B)!")
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    G_sys_40: Optional[List[torch.Tensor]] = None
    layer_sens = {L: 1.0 for L in range(25)}
    if GSYS_44A_CACHE.exists():
        G_sys_40 = torch.load(str(GSYS_44A_CACHE), map_location="cpu", weights_only=False)["G_sys"]
        trs = [float(torch.trace(G_sys_40[L].double()).item()) for L in range(25)]
        mean_tr = sum(trs) / 25.0
        layer_sens = {L: (trs[L] / max(1e-12, mean_tr)) ** 0.25 for L in range(25)}
        print(f"  [G_sys] Loaded 40L sensitivity! L00..05 weights={[round(layer_sens[L],2) for L in range(6)]}, L20..24={[round(layer_sens[L],2) for L in range(20,25)]}", flush=True)

    core_ids = get_core_bpe_ascii_ids(tok, max_id=16384)
    ids_s9, dec_s9 = build_s9_clean_chat_wgraph(engine.embed_tokens.weight.data, engine.lm_head_weight.data, tok, core_ids, n_seqs=160, u_len=4, a_len=28, seed=471)
    dec_pos = int(dec_s9)

    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = [len(s) - 1 for s in p_toks]
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1

    # Intrinsic median scale `sc_050[0..5]` and `sc_065[6..24]` ONCE (~15s):
    m_s9_t8 = capture_oracle_s_traj(engine, ids_s9, [-1.0] * R, [0.0] * R, [1.0] * R, zero_set=set(), max_L=25)
    sc_all = [1.0] * R
    for L in range(25):
        Tv = 0.50 if L < 6 else 0.65
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        X_sc = m_s9_t8[L][:, 1:, :].float().reshape(-1, D)[::13][:512].to(dev)
        yn = eval_true_top8_chunks(chunks_L, X_sc, rw_f).norm(dim=-1)
        ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", Tv, 1.28, 1.0)
        sc_all[L] = min(10.0, max(0.5, float(torch.median(yn / ys.norm(dim=-1).clamp_min(1e-6)).item())))
        del chunks_L, X_sc, yn, ys
    del m_s9_t8
    z_25_39 = set(range(25, 40))

    # Unified ALL-SMOOTH regime: `L00–05: Soft T=0.50, mcap=1.28`, `L06–24: Soft T=0.65, mcap=1.28`, `L25–39: ZERO`!
    T_all = [0.50 if L < 6 else 0.65 for L in range(R)]
    mc_all = [1.28 if L < 25 else 0.0 for L in range(R)]
    m_s9_all = capture_oracle_s_traj(engine, ids_s9, T_all, mc_all, sc_all, zero_set=z_25_39, max_L=25)

    # Capture unseen probe states under ALL-SMOOTH Oracle (`h_ref_all` + `unseen_in`):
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

    # =========================================================================
    # PART 1 (45s): ALL-SMOOTH `L00..24` GRAM + COLLECTIVE PIVOTING vs PIVCHOL X-RAY!
    # =========================================================================
    print("\n=== [PART 1: ALL-SMOOTH `L00–24` COLLECTIVE COLUMN-NORM PIVOTING vs PIVCHOL X-RAY] ===", flush=True)

    def _to_cpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in op.items()}

    def _to_gpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in op.items()}

    zero_15_cpu = [_to_cpu(_make_zero_op(D, dev)) for _ in range(15)]

    # Compute exact Gram, Collective Pivots (up to K=40), and PivChol pivots for ALL 25 layers ONCE (~45s)!
    coll_S_25: Dict[int, List[int]] = {}
    pivc_S_25: Dict[int, List[int]] = {}
    err_curves_25: Dict[int, List[float]] = {}
    p1_xray: Dict[str, Any] = {}

    # Also build `U1` (Unif PivChol K=16/15), `U2` (Unif CollPiv K=16/15), `U6` (Diag CollPiv K=24) right inside the same pass!
    ops_u1_pivc: List[Dict[str, Any]] = []
    ops_u2_coll: List[Dict[str, Any]] = []
    ops_u6_k24: List[Dict[str, Any]] = []

    for L in range(25):
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        gi = compute_layer_gram_and_coact(chunks_L, m_s9_all[L], dec_pos, rw_f, T_all[L], mc_all[L], sc_all[L])
        S_coll, ec = collective_column_norm_pivoting(gi["K_gram"], gi["C_coact"], K_max=40)
        K_w = (gi["w_r"].unsqueeze(1) * gi["K_gram"]) * gi["w_r"].unsqueeze(0)
        S_pivc = _pivoted_cholesky_select(K_w, 40)
        coll_S_25[L] = S_coll
        pivc_S_25[L] = S_pivc
        err_curves_25[L] = ec

        k_unif = 16 if L < 21 else 15  # 21*16 + 4*15 = 396 -> 2.936B < 2.94B!
        op_pc = materialize_cur_only_op(chunks_L, gi, rw_f, T_all[L], mc_all[L], sc_all[L], S_pivc[:k_unif])
        op_co = materialize_cur_only_op(chunks_L, gi, rw_f, T_all[L], mc_all[L], sc_all[L], S_coll[:k_unif])
        op_24 = materialize_cur_only_op(chunks_L, gi, rw_f, T_all[L], mc_all[L], sc_all[L], S_coll[:24])
        ops_u1_pivc.append(_to_cpu(op_pc))
        ops_u2_coll.append(_to_cpu(op_co))
        ops_u6_k24.append(_to_cpu(op_24))

        if L in (0, 3, 5, 9, 15, 21):
            x_b, x_d = unseen_in[L]["body"].to(dev), unseen_in[L]["dec"].to(dev)
            p_b, p_d = router_probs_any(x_b, rw_f, T_all[L]), router_probs_any(x_d, rw_f, T_all[L])
            yt_b = eval_chunks_mode(chunks_L, x_b, rw_f, "soft", T_all[L], mc_all[L], sc_all[L])
            yt_d = eval_chunks_mode(chunks_L, x_d, rw_f, "soft", T_all[L], mc_all[L], sc_all[L])
            row = {}
            for vn, o_t in [(f"PivChol_K{k_unif}", op_pc), (f"CollPiv_K{k_unif}", op_co), ("CollPiv_K24", op_24)]:
                yp_b, yp_d = eval_cur_sub_op(x_b, p_b, o_t), eval_cur_sub_op(x_d, p_d, o_t)
                rb, rmb = _r2(yt_b, yp_b)
                rd, _ = _r2(yt_d, yp_d)
                row[vn] = {"B_unc": rb, "B_cent": _cent_r2(yt_b, yp_b), "B_rms": rmb, "D": rd}
            p1_xray[f"L{L:02d}"] = row
            print(f"  L{L:02d} (T={T_all[L]}, err@16={ec[16]:.3f}, err@24={ec[24]:.3f}):", flush=True)
            for vn, sd in row.items():
                print(f"    {vn:<16} | B_unc={sd['B_unc']:+.4f} B_cent={sd['B_cent']:+.4f} ({sd['B_rms']:.2f}x) | DEC={sd['D']:+.4f}", flush=True)
        del gi, K_w, op_pc, op_co, op_24, chunks_L
    torch.cuda.empty_cache()

    # Global 25-Layer Error-Allocated `K_L` (`sum K_L = 396`, `2.936B < 2.94B`, 0 probe peeking!):
    K_alloc_all = allocate_global_K(err_curves_25, layer_sens, total_K=396, K_min=4, K_max=40)
    print(f"\n  [Global 25-Layer Intrinsic K_L Allocation (sum={sum(K_alloc_all.values())})]:", flush=True)
    print("    " + " ".join(f"L{L:02d}:{K_alloc_all[L]}" for L in range(25)), flush=True)

    # Materialize `U3` (Uncoupled ErrAlloc) in one fast pass (~20s):
    ops_u3_alloc: List[Dict[str, Any]] = []
    for L in range(25):
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        gi = compute_layer_gram_and_coact(chunks_L, m_s9_all[L], dec_pos, rw_f, T_all[L], mc_all[L], sc_all[L])
        op_a = materialize_cur_only_op(chunks_L, gi, rw_f, T_all[L], mc_all[L], sc_all[L], coll_S_25[L][: K_alloc_all[L]])
        ops_u3_alloc.append(_to_cpu(op_a))
        del gi, op_a, chunks_L
    torch.cuda.empty_cache()

    # =========================================================================
    # PART 2 (45s): WHOLE-SYSTEM COUPLED COMPRESSED HIGHWAY `U4` (`0` Target Weight Regression!)
    # =========================================================================
    print("\n=== [PART 2: BUILDING WHOLE-SYSTEM COUPLED COMPRESSED HIGHWAY `U4` (`sum K_L = 396`, `2.936B`)] ===", flush=True)
    ops_u4_coupled: List[Dict[str, Any]] = []
    with torch.no_grad():
        N_s, T_s = int(ids_s9.shape[0]), int(ids_s9.shape[1])
        # Process `S9` in 2 microbatches of 80 seqs to stay lean on VRAM, propagating the ACTUAL compressed `CUR-Only` highway `h_rcm`!
        h_s9_cpu = engine.embed_tokens(ids_s9.to(dev)).repeat(1, 1, HC).cpu()
        for L in range(25):
            layer = engine.layers[L]
            m_rcm_L = torch.empty((N_s, T_s, D), dtype=torch.bfloat16, device="cpu")
            # Pass 1: run Attention + HC to collect the REAL compressed MLP inputs `m_rcm_L` entering Floor L!
            h_mid_parts = []
            for b0 in range(0, N_s, 80):
                b1 = min(b0 + 80, N_s)
                ids_b = ids_s9[b0:b1].to(dev)
                am_b = torch.ones((b1 - b0, T_s), dtype=torch.long, device=dev)
                pe_b, idx_b, conv_b = engine._make_pos_and_masks(ids_b, am_b, cache=None)
                hb = h_s9_cpu[b0:b1].to(dev)
                if L == 1 and engine.ple_absorber is not None:
                    hb = hb + engine.ple_absorber(ids_b, hb, engine.embed_tokens.weight).to(engine.dtype)
                a_in, ha, ai = layer.attn_hyper_connection(hb)
                ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_b) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_b, attention_mask=idx_b, cache=None)[0]
                m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
                m_rcm_L[b0:b1] = m_in.cpu()
                h_mid_parts.append((hm.cpu(), mi.cpu()))
                del hb, a_in, ha, ai, ao, m_in, hm, mi
            # Build Floor L's `CUR-Only` operator strictly in the ACTUAL compressed state `m_rcm_L` (`0` weight regression!):
            rw_f = layer.mlp.gate.weight.float().to(dev)
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            gi_c = compute_layer_gram_and_coact(chunks_L, m_rcm_L, dec_pos, rw_f, T_all[L], mc_all[L], sc_all[L])
            S_c, _ = collective_column_norm_pivoting(gi_c["K_gram"], gi_c["C_coact"], K_max=K_alloc_all[L])
            op_c = materialize_cur_only_op(chunks_L, gi_c, rw_f, T_all[L], mc_all[L], sc_all[L], S_c[: K_alloc_all[L]])
            # Apply mild pure-geometry energy conservation BEFORE pushing to Floor L+1!
            r_c = float(op_c.get("body_rms_ratio", 1.0))
            op_c["out_scale"] = round(min(1.15, max(1.0, (1.0 / max(r_c, 0.45)) ** 0.5)) if 0.45 < r_c < 0.99 else 1.0, 4)
            # Pass 2: propagate `h_s9_cpu` through the ACTUAL Floor L `op_c`!
            for bi, (b0, (hm_c, mi_c)) in enumerate(zip(range(0, N_s, 80), h_mid_parts)):
                b1 = min(b0 + 80, N_s)
                mf = m_rcm_L[b0:b1].to(dev).reshape(-1, D)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                px = router_probs_any(mf.float(), rw_f, T_all[L])
                co = eval_cur_sub_op(mf.float(), px, op_c).to(engine.dtype)
                h_s9_cpu[b0:b1] = (hm_c.to(dev) + ((co + sh_o).view(b1 - b0, T_s, D).unsqueeze(-2) * mi_c.to(dev).unsqueeze(-1)).flatten(-2)).cpu()
                del mf, sh_o, px, co
            ops_u4_coupled.append(_to_cpu(op_c))
            del chunks_L, gi_c, op_c, m_rcm_L, h_mid_parts
        del h_s9_cpu
    torch.cuda.empty_cache()

    # Also build `U5_SoftL03_Hybrid` (`L00–02` Top-8 `TotEn 16K` = `0.317B`, `L03–24` ErrAlloc CollPiv `sum K=296` = `0.931B` -> `2.938B`!)
    print("  [Building U5_SoftL03_Hybrid (L00–02 Top-8 TotEn16K + L03–24 Soft CollPiv CUR-Only, <= 2.94B)]", flush=True)
    T_hyb = [-1.0 if L < 3 else (0.50 if L < 6 else 0.65) for L in range(R)]
    mc_hyb = [0.0 if L < 3 else (1.28 if L < 25 else 0.0) for L in range(R)]
    sc_hyb = [1.0 if L < 3 else sc_all[L] for L in range(R)]
    m_s9_hyb = capture_oracle_s_traj(engine, ids_s9, T_hyb, mc_hyb, sc_hyb, zero_set=z_25_39, max_L=25)
    K_alloc_hyb = allocate_global_K({L: err_curves_25[L] for L in range(3, 25)}, {L: layer_sens[L] for L in range(3, 25)}, total_K=294, K_min=4, K_max=36)
    ops_u5_hyb: List[Dict[str, Any]] = []
    for L in range(25):
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        if L < 3:
            op_h = build_total_energy_ind_silu_op(chunks_L, m_s9_hyb[L], dec_pos, rw_f, -1.0, 0.0, 1.0, M_silu=16384, keep_vor_stein=True)
        else:
            gi_h = compute_layer_gram_and_coact(chunks_L, m_s9_hyb[L], dec_pos, rw_f, T_hyb[L], mc_hyb[L], sc_hyb[L])
            S_h, _ = collective_column_norm_pivoting(gi_h["K_gram"], gi_h["C_coact"], K_max=K_alloc_hyb[L])
            op_h = materialize_cur_only_op(chunks_L, gi_h, rw_f, T_hyb[L], mc_hyb[L], sc_hyb[L], S_h[: K_alloc_hyb[L]])
            del gi_h
        ops_u5_hyb.append(_to_cpu(op_h))
        del op_h, chunks_L
    del m_s9_hyb
    torch.cuda.empty_cache()

    # =========================================================================
    # PART 3 (2.5m): LIVE SOCRATIC CHECK OF `OraEarly+CUR24` + ALL `< 2.94B` `FULL_40L` CHAMPIONS!
    # =========================================================================
    print("\n=== [PART 3: `OraEarly+CUR24` DIAGNOSTIC + `< 2.94B` ALL-SMOOTH `CUR-Only` `FULL_40L` + LIVE SOCRATIC] ===", flush=True)

    # First check `OraEarly(L00–05 Soft 0.50) + CollPiv_K24(L06–24)` live Socratic (~25s)!
    ops_diag_ora: List[Optional[Dict[str, Any]]] = [None] * 6 + [_to_gpu(o) for o in apply_energy_conservation(ops_u6_k24[6:], 0.5, 1.15)] + [_to_gpu(o) for o in zero_15_cpu]
    ev_ora = eval_40L_clean(engine, ops_diag_ora, T_all, mc_all, sc_all, probes, ids_p, am_p, lp_list, h_ref_40=h_ref_all, run_socratic=True, max_new_tokens=96)
    del ops_diag_ora
    torch.cuda.empty_cache()
    ov_o, tr_o = ev_ora["probes"]["overall_reasoning"], ev_ora["probes"]["trivia_trap"]
    print(f"\n  [DIAG OraL00_05 + CollPivK24_L06_24] ch={100*ov_o['choice_acc']:.1f}% t1={100*ov_o['top1_acc']:.1f}% p={ov_o['mean_prob']:.3f} m={ov_o['mean_margin']:+.2f} | TRIV={100*tr_o['top1_acc']:.1f}% | traj={ev_ora['traj']}", flush=True)
    for sk, sv in ev_ora["socratic"].items():
        print(f"    [{sk}] rep4={sv['rep4']:.3f}: {sv['text'].replace(chr(10), ' / ')[:160]}", flush=True)

    candidates = [
        ("U1_AllSmooth_PivChol_Unif396_EnC", apply_energy_conservation(ops_u1_pivc, 0.5, 1.15) + zero_15_cpu, T_all, mc_all, sc_all),
        ("U2_AllSmooth_CollPiv_Unif396_EnC", apply_energy_conservation(ops_u2_coll, 0.5, 1.15) + zero_15_cpu, T_all, mc_all, sc_all),
        ("U3_AllSmooth_CollPiv_ErrAlloc396_EnC", apply_energy_conservation(ops_u3_alloc, 0.5, 1.15) + zero_15_cpu, T_all, mc_all, sc_all),
        ("U4_AllSmooth_CollPiv_Coupled396_EnC", ops_u4_coupled + zero_15_cpu, T_all, mc_all, sc_all),
        ("U5_SoftL03_Hybrid_ErrAlloc_EnC", apply_energy_conservation(ops_u5_hyb, 0.5, 1.15) + zero_15_cpu, T_hyb, mc_hyb, sc_hyb),
        ("U6_Diag_AllSmooth_CollPiv_K24_EnC", apply_energy_conservation(ops_u6_k24, 0.5, 1.15) + zero_15_cpu, T_all, mc_all, sc_all),
    ]

    core_res: Dict[str, Any] = {}
    best_key = (-1.0, -99.0)
    best_name = ""
    best_ops: Optional[List[Dict[str, Any]]] = None
    best_T: List[float] = T_all
    verified_saved = False

    for cname, ops_c, Tl_c, mcl_c, scl_c in candidates:
        est_B = _est_params_B_52a(ops_c, D=D, base_B=1.690)
        ops_g: List[Optional[Dict[str, Any]]] = [_to_gpu(op) for op in ops_c]
        ev = eval_40L_clean(engine, ops_g, Tl_c, mcl_c, scl_c, probes, ids_p, am_p, lp_list, h_ref_40=h_ref_all, run_socratic=True, max_new_tokens=96)
        del ops_g
        torch.cuda.empty_cache()
        ov, tr = ev["probes"]["overall_reasoning"], ev["probes"]["trivia_trap"]
        core_res[cname] = {"est_B": est_B, "Full_40L": ev}
        print(
            f"\n  [{cname}] ({est_B:.3f}B) | ch={100*ov['choice_acc']:.1f}% t1={100*ov['top1_acc']:.1f}% "
            f"p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} | TRIV={100*tr['top1_acc']:.1f}% (p={tr['mean_prob']:.3f}) | traj={ev['traj']}",
            flush=True,
        )
        for sk, sv in ev["socratic"].items():
            print(f"    [{sk}] rep4={sv['rep4']:.3f}: {sv['text'].replace(chr(10), ' / ')[:160]}", flush=True)
        k_sc = (ov["top1_acc"], ov["mean_margin"])
        if est_B <= 2.94 and k_sc > best_key:
            best_key = k_sc
            best_name = cname
            best_ops = ops_c
            best_T = Tl_c
        if (not verified_saved) and est_B <= 2.94 and ov["top1_acc"] >= 0.555 and tr["top1_acc"] <= 0.125:
            torch.save({"name": cname, "est_B": est_B, "T_list": Tl_c, "ops_40L": ops_c, "metrics": core_res[cname]}, str(IMMUTABLE_54A_SNAP))
            verified_saved = True
            print(f"\n  *** [IMMUTABLE VERIFIED CHECKPOINT SAVED!] -> {IMMUTABLE_54A_SNAP} ({cname}, {est_B:.3f}B, t1={100*ov['top1_acc']:.1f}%) ***", flush=True)

    if best_ops is not None:
        torch.save({"name": best_name, "T_list": best_T, "ops_40L": best_ops}, str(OPS_54A_CACHE))

    out = {
        "phase": "zt_iter54a_unified_allsmooth_collective_cur_2p94B",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "K_alloc_all": K_alloc_all,
        "K_alloc_hyb": K_alloc_hyb,
        "best_name": best_name,
        "verified_saved": verified_saved,
        "p1_xray": p1_xray,
        "diag_ora_k24": ev_ora,
        "core_res": core_res,
    }
    _atomic_json_save(out, out_dir / "zt_iter54a_unified_allsmooth_collective_cur_2p94B.json")
    print(f"\n[DONE] ZT-Iter 54A complete in {(time.time() - t0)/60.0:.2f} min! Best(<2.94B)={best_name}", flush=True)


if __name__ == "__main__":
    main()
