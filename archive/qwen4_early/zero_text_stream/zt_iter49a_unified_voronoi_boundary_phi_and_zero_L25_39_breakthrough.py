#!/usr/bin/env python3
"""ZT-Iter 49A: Unified Joint `[||x|| p, (x·e0) p, x_perp]` + Real `capped_silu` + Anchored `ΔD` + `L25–39 = 0.000B` ZERO MoE (`2.91B < 2.94B`, `0` SGD, `0` Human Data)!

Unifies BOTH winners from ZT-Iter 48B Part 1:
  - In `48B`, `Old_VoronoiStein` (`V0(p) + V1(p)`) won `DEC` by `+0.15 to +0.24` (`L15 DEC = +0.845, L21 DEC = +0.716`),
    while `BoundaryW0` (`W_0 x`) won `BODY` by `+0.07 to +0.09` (`L15 BODY = +0.435, L21 BODY = +0.389`)!
  - And `B5` (`2.73B`, WITHOUT `V0/V1`, with only `8.5K` 1-word tokens!) ALREADY broke off `0.0%` on `Full_40L`
    (`L24 = 0.61`, `L39 = 0.82`, `Seating rep4 = 0.00` clean English, `TRIV = 0.0%`) while leaving `+0.20B` unused!

NOW COMBINE ALL FOUR UPGRADES AT ONCE (`2.91B < 2.94B`, `no_dc = 0.0`, `0` of `256` experts, `0` SGD, `0` human datasets!):
  1. **Unified `2560`-D Joint Linear Basis `Φ(x) = [||x|| p(x), (x·e0) p(x), x_perp]`:**
     Solves `(V0, V1, W_0)` JOINTLY in ONE closed-form `2560 × 2560` Eigen-CV Ridge (`0.15s/layer`, strictly `Φ(0) == 0 => no_dc = 0.0`!),
     capturing BOTH the `+0.24` router-gated Voronoi carrier/radial term AND the `+0.10` Voronoi boundary term!
  2. **Use the Full `< 2.92B` Budget on `L00–24` ONLY (`L25–39 = 0.000B` ZERO MoE!):**
     `L00–05`: `12,288` real `SiLU` switches/layer (`3.5×` more than `ExactPrune`!)
     `L06–24`: `5,504` real `SiLU` switches/layer (`1.5×` more than `ExactPrune`!)
     Exact honest total: `1.69B (QKVZ_995) + 0.131B (25 × Φ) + 1.095B (178,304 SiLU) = 2.916B < 2.94B`!
  3. **Well-Conditioned Multi-Turn Calibration (`~35,000` Tokens, `0` Human Data!) + Direct `0`-Dreaming `S9` Side-by-Side:**
     - **Track A (`0` Dreams!):** `S9_0Dream` (`320` seqs = `17,600` tokens, `0` generated tokens, `0` human data!)
     - **Track B (`0` Human Data, Multi-Turn `S10_ChatWrap`):** `128` uniform-vocab single-word-seeded `S10` continuations wrapped via
       `ChatWrap` (1-turn + continuation + 2-turn dialogue -> `~35,000` clean multi-turn tokens, `N >> M`, `0` human prompts/datasets!)
     - Tests BOTH `rms_power = 0.0` AND mild `rms_power = 0.30 (max 1.12x)` + `Coupled` compressed flow!

Judged strictly on `Full_40L` 26-probe (`ch / t1 / p / m`, `TRIV`) + Live Verbatim Socratic Dialogue (`Seating`, `Nerva`, `Python 7*2`, `Python [:-1]`, `Trivia`)!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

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

from fast_socratic_gpu_eval import _rep4_score  # noqa: E402
from frontier_smooth_oracle_xray import SOCRATIC_5_PROMPTS, eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from smooth_core_frontier_xray import capped_silu, solve_ridge_eigen_cv  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter8_scale_invariant_sink_and_allocation import compute_scale_inv_weights  # noqa: E402
from zt_iter9_chat_wrapped_clean_asst_and_u_polish import split_words_clean  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any, score_neurons_general  # noqa: E402
from zt_iter32c_fullseq_corebpe_body_sink_dec_xray import get_core_bpe_ascii_ids  # noqa: E402
from zt_iter36b_unified_40L_oracle_and_voronoi_stein_cp3 import _r2  # noqa: E402
from zt_iter47a_crack_L06_24_mid_choir_and_full40L_breakthrough import build_s9_clean_chat_wgraph  # noqa: E402
from zt_iter48a_sparse16_r2equalized_phase_transition_breakthrough import (  # noqa: E402
    build_s10_prefixfree_self_flow,
    capture_oracle_s_traj,
)

S10_49A_CACHE = Path("/content/cache/zt_iter49a_s10_128x80.pt")
OPS_49A_CACHE = Path("/content/cache/zt_iter49a_best_40L_ops.pt")


@torch.no_grad()
def build_phi_features(x: torch.Tensor, p: torch.Tensor, e0: torch.Tensor) -> torch.Tensor:
    """Unified `2560`-D linear basis `Φ(x) = [||x|| p(x), (x·e0) p(x), x_perp]` (`Φ(0) == 0` -> strictly `no_dc = 0.0`!)."""
    xf, pf = x.float(), p.float()
    xn = xf.norm(dim=-1, keepdim=True)
    xs = (xf @ e0).unsqueeze(1)
    xp = xf - xs * e0.unsqueeze(0)
    return torch.cat([xn * pf, xs * pf, xp], dim=-1)  # [N, 256 + 256 + 2048 = 2560]


@torch.no_grad()
def eval_phi_silu_op(x: torch.Tensor, p: torch.Tensor, op: Dict[str, Any]) -> torch.Tensor:
    """Exact runtime forward: `W_phi Φ(x) + D_keep (p[:, keep_e] * capped_silu(G_keep x) * (U_keep x))` (`no_dc = 0.0`, `0` of `256` experts!)."""
    if op.get("is_zero", False):
        return torch.zeros_like(x, dtype=torch.float32)
    xf, pf = x.float(), p.float()
    e0 = op["e0"]
    xs = xf @ e0
    xp = xf - torch.outer(xs, e0)
    xn = xf.norm(dim=-1, keepdim=True)
    pb = pf.to(torch.bfloat16)
    y = xn * F.linear(pb, op["V0"]).float()
    y.add_(xs.unsqueeze(1) * F.linear(pb, op["V1"]).float())
    y.add_(F.linear(xp.to(torch.bfloat16), op["W0"]).float())
    if int(op["keep_e"].numel()) > 0:
        xb = xf.to(torch.bfloat16)
        gk = F.linear(xb, op["G_keep"]).float()
        uk = F.linear(xb, op["U_keep"]).float()
        mc = float(op["mcap"])
        ga = capped_silu(gk, mc) if mc > 0.0 else F.silu(gk)
        pk = pf[:, op["keep_e"]]
        y.add_(F.linear((pk * ga * uk).to(torch.bfloat16), op["D_keep"]).float())
    return y


@torch.no_grad()
def fit_unified_phi_silu_layer_op(
    chunks_L: List[Dict[str, torch.Tensor]],
    x_tr: torch.Tensor,         # [Ntr, D] fp32 on GPU
    x_va: torch.Tensor,         # [Nva, D] fp32 on GPU
    y_tr: torch.Tensor,         # [Ntr, D] fp32 on GPU
    y_va: torch.Tensor,         # [Nva, D] fp32 on GPU
    rw_f: torch.Tensor,         # [256, D] fp32 on GPU
    M_L: int,
    T_v: float,
    mcap_v: float,
    sc_L: float,
    use_dD: bool = True,
    scale_inv_p: float = 0.5,
    rms_power: float = 0.0,
    max_out_sc: float = 1.12,
) -> Dict[str, Any]:
    """Closed-Form Unified Joint `[V0, V1, W0]` + Real `capped_silu (M_L)` + Anchored `ΔD` (`no_dc = 0.0`, `0` SGD)!"""
    dev = x_tr.device
    D = int(x_tr.shape[1])
    mc_opt = float(mcap_v) if mcap_v > 0.0 else None

    # Compute clean unit carrier direction `e0` from scale-invariant weighted mean of `x_tr`:
    sw_tr = compute_scale_inv_weights(y_tr, power=scale_inv_p) if scale_inv_p > 0.0 else torch.ones((int(x_tr.shape[0]),), device=dev)
    sw_va = compute_scale_inv_weights(y_va, power=scale_inv_p) if scale_inv_p > 0.0 else torch.ones((int(x_va.shape[0]),), device=dev)
    mu_w = (sw_tr.unsqueeze(1) * x_tr).sum(0) / sw_tr.sum().clamp_min(1e-8)
    e0 = mu_w / mu_w.norm().clamp_min(1e-8)

    # 1) Select top-`M_L` pretrained neurons via scale-invariant energy on `(x_tr, y_tr)` (strided to <= 20K for 1s speed!)
    if M_L > 0:
        n_tr = int(x_tr.shape[0])
        if n_tr > 20480:
            idx_s = torch.linspace(0, n_tr - 1, steps=20480, device=dev).long()
            sc_mat, _ = score_neurons_general(chunks_L, x_tr[idx_s], y_tr[idx_s], rw_f, T_v, mc_opt, scale_inv_power=scale_inv_p)
        else:
            sc_mat, _ = score_neurons_general(chunks_L, x_tr, y_tr, rw_f, T_v, mc_opt, scale_inv_power=scale_inv_p)
        top_idx = torch.topk(sc_mat.reshape(-1), k=min(M_L, sc_mat.numel()), largest=True).indices
        keep_e = (top_idx // 512).long()
        keep_c = (top_idx % 512).long()
        M = int(keep_e.numel())
        G_f = torch.empty((M, D), dtype=torch.float32, device=dev)
        U_f = torch.empty((M, D), dtype=torch.float32, device=dev)
        D_init = torch.empty((D, M), dtype=torch.float32, device=dev)
        for ch in chunks_L:
            e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
            mk = (keep_e >= e0_i) & (keep_e < e1_i)
            if not mk.any():
                continue
            pos = torch.nonzero(mk, as_tuple=False).squeeze(-1)
            le, lc = keep_e[pos] - e0_i, keep_c[pos]
            G_f[pos] = ch["g_full"][le, lc].float()
            U_f[pos] = ch["u_full"][le, lc].float()
            D_init[:, pos] = (ch["dn_full"][le, :, lc].float() * float(sc_L)).T
    else:
        keep_e = torch.empty(0, dtype=torch.long, device=dev)
        G_f = torch.empty((0, D), dtype=torch.float32, device=dev)
        U_f = torch.empty((0, D), dtype=torch.float32, device=dev)
        D_init = torch.empty((D, 0), dtype=torch.float32, device=dev)
        M = 0

    p_tr = router_probs_any(x_tr, rw_f, T_v)
    p_va = router_probs_any(x_va, rw_f, T_v)

    def _hidden(xi: torch.Tensor, pi: torch.Tensor) -> torch.Tensor:
        if M == 0:
            return torch.empty((int(xi.shape[0]), 0), dtype=torch.float32, device=dev)
        gk = F.linear(xi, G_f)
        ga = capped_silu(gk, mcap_v) if mcap_v > 0.0 else F.silu(gk)
        return ga * F.linear(xi, U_f) * pi[:, keep_e]

    def _eval_keep(xi: torch.Tensor, pi: torch.Tensor, D_mat: torch.Tensor) -> torch.Tensor:
        N = int(xi.shape[0])
        if M == 0:
            return torch.zeros((N, D), dtype=torch.float32, device=dev)
        out = torch.empty((N, D), dtype=torch.float32, device=dev)
        for i0 in range(0, N, 2048):
            i1 = min(i0 + 2048, N)
            out[i0:i1] = F.linear(_hidden(xi[i0:i1], pi[i0:i1]), D_mat)
        return out

    # 2) Unified Joint `Φ(x) = [||x|| p, (x·e0) p, x_perp]` Eigen-CV Ridge (`[2560]` features -> solves `V0, V1, W0` jointly!)
    phi_tr = build_phi_features(x_tr, p_tr, e0)
    phi_va = build_phi_features(x_va, p_va, e0)
    res_tr = y_tr - _eval_keep(x_tr, p_tr, D_init)
    res_va = y_va - _eval_keep(x_va, p_va, D_init)
    W_phi_1, _ = solve_ridge_eigen_cv(
        phi_tr * sw_tr.unsqueeze(1), res_tr * sw_tr.unsqueeze(1),
        phi_va * sw_va.unsqueeze(1), res_va * sw_va.unsqueeze(1),
    )

    best_D = D_init
    W_phi_f = W_phi_1

    # 3) Optional Anchored `ΔD` + Final Joint `W_phi` (`0.000B` extra params!)
    if use_dD and M > 0:
        res2_tr = res_tr - F.linear(phi_tr, W_phi_1)
        res2_va = res_va - F.linear(phi_va, W_phi_1)
        Gram = torch.zeros((M, M), dtype=torch.float64, device=dev)
        rhs = torch.zeros((M, D), dtype=torch.float64, device=dev)
        for i0 in range(0, int(x_tr.shape[0]), 2048):
            i1 = min(i0 + 2048, int(x_tr.shape[0]))
            swb = sw_tr[i0:i1].unsqueeze(1)
            hb = (_hidden(x_tr[i0:i1], p_tr[i0:i1]) * swb).double()
            Gram.addmm_(hb.T, hb)
            rhs.addmm_(hb.T, (res2_tr[i0:i1] * swb).double())
            del hb
        Gram = 0.5 * (Gram + Gram.T)
        tr_g = float(torch.diagonal(Gram).mean().clamp_min(1e-8).item())

        H_va_w = torch.empty((int(x_va.shape[0]), M), dtype=torch.float32, device=dev)
        for v0 in range(0, int(x_va.shape[0]), 2048):
            v1 = min(v0 + 2048, int(x_va.shape[0]))
            H_va_w[v0:v1] = _hidden(x_va[v0:v1], p_va[v0:v1]) * sw_va[v0:v1].unsqueeze(1)
        r2_va_w = res2_va * sw_va.unsqueeze(1)
        best_err = float(r2_va_w.pow(2).mean().item())
        for lam_rel in (0.05, 0.25, 1.0, 4.0, 16.0):
            A = Gram + (lam_rel * tr_g) * torch.eye(M, dtype=torch.float64, device=dev)
            L_ch, info = torch.linalg.cholesky_ex(A)
            del A
            if int(info.item()) != 0:
                del L_ch
                continue
            dD_t = torch.cholesky_solve(rhs, L_ch).float()
            del L_ch
            ev = float((r2_va_w - H_va_w @ dD_t).pow(2).mean().item())
            if ev < best_err:
                best_err = ev
                best_D = D_init + dD_t.T
            del dD_t
        del Gram, rhs, H_va_w, r2_va_w

        res_p_tr = y_tr - _eval_keep(x_tr, p_tr, best_D)
        res_p_va = y_va - _eval_keep(x_va, p_va, best_D)
        W_phi_f, _ = solve_ridge_eigen_cv(
            phi_tr * sw_tr.unsqueeze(1), res_p_tr * sw_tr.unsqueeze(1),
            phi_va * sw_va.unsqueeze(1), res_p_va * sw_va.unsqueeze(1),
        )

    # Mild optional validation variance restoration (identical to ExactPrune, strictly bounded `<= max_out_sc`)!
    out_sc = 1.0
    if rms_power > 0.0:
        pred_va = F.linear(phi_va, W_phi_f) + _eval_keep(x_va, p_va, best_D)
        va_rms_r = float((pred_va * sw_va.unsqueeze(1)).pow(2).mean().sqrt().item() / max(float((y_va * sw_va.unsqueeze(1)).pow(2).mean().sqrt().item()), 1e-8))
        if 0.40 < va_rms_r < 0.99:
            out_sc = min(float(max_out_sc), float(va_rms_r ** (-float(rms_power))))
        del pred_va

    W_phi_f = W_phi_f * out_sc
    best_D = best_D * out_sc
    V0_f = W_phi_f[:, :256]
    V1_f = W_phi_f[:, 256:512]
    W0_f = W_phi_f[:, 512:]
    del phi_tr, phi_va, p_tr, p_va

    return {
        "is_zero": False,
        "mcap": float(mcap_v),
        "e0": e0.to(torch.float32),
        "keep_e": keep_e,
        "G_keep": G_f.to(torch.bfloat16),
        "U_keep": U_f.to(torch.bfloat16),
        "D_keep": best_D.to(torch.bfloat16),
        "V0": V0_f.to(torch.bfloat16),
        "V1": V1_f.to(torch.bfloat16),
        "W0": W0_f.to(torch.bfloat16),
        "out_sc": round(out_sc, 3),
    }


def build_s10_chatwrap_dataset(
    tok: Any,
    pad_id: int,
    ids_s10: torch.Tensor,   # [N_src, T_src]
    dec_pos: int,
    max_len: int = 128,
) -> Dict[str, Any]:
    """Wrap Qwen4's OWN uniform-vocab prefix-free `S10` generations into multi-turn `ChatWrap` (`0` human prompts, `0` human data, `~35K` tokens, strictly source-disjoint 80/20 split!)!"""
    n_src = int(ids_s10.shape[0])
    n_tr_src = int(n_src * 0.8)
    tr_seqs: List[List[int]] = []
    va_seqs: List[List[int]] = []

    for i in range(n_src):
        dst = tr_seqs if i < n_tr_src else va_seqs
        # 1) Raw S10 sequence
        dst.append(ids_s10[i].tolist()[:max_len])
        body_ids = ids_s10[i, dec_pos + 1 :].tolist()
        txt = tok.decode(body_ids, skip_special_tokens=True).strip()
        if len(txt) < 20:
            continue
        p1, p2 = split_words_clean(txt, (0.45,))
        q1, q2, q3 = split_words_clean(txt, (0.33, 0.67))
        s_a = format_qwen4_chat(tok, [{"role": "user", "content": txt}])
        s_b = format_qwen4_chat(tok, [{"role": "user", "content": p1}]) + p2
        s_c = format_qwen4_chat(tok, [{"role": "user", "content": q1}, {"role": "assistant", "content": q2}, {"role": "user", "content": q3}])
        for s_txt in (s_a, s_b, s_c):
            tids = tok.encode(s_txt, add_special_tokens=False)[:max_len]
            if len(tids) >= 16:
                dst.append(tids)

    all_seqs = tr_seqs + va_seqs
    B = len(all_seqs)
    T = max(len(t) for t in all_seqs)
    ids_all = torch.full((B, T), pad_id, dtype=torch.long)
    am_all = torch.zeros((B, T), dtype=torch.long)
    for i, tids in enumerate(all_seqs):
        ids_all[i, : len(tids)] = torch.tensor(tids, dtype=torch.long)
        am_all[i, : len(tids)] = 1
    return {"ids": ids_all, "am": am_all, "n_tr": len(tr_seqs), "n_va": len(va_seqs)}


@torch.no_grad()
def eval_40L_phi(
    engine: Any,
    ops_40L: List[Dict[str, Any]],
    T_list: List[float],
    probes: List[Dict[str, Any]],
    ids_p: torch.Tensor,
    am_p: torch.Tensor,
    lp_list: List[int],
    h_ref_40: Optional[List[torch.Tensor]] = None,
    run_socratic: bool = True,
    max_new_tokens: int = 80,
) -> Dict[str, Any]:
    dev, R, D, HC, tok = engine.device, engine.R, engine.D, engine.HC, engine.tokenizer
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
        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        m_in, hm, mi = layer.mlp_hyper_connection(hpa)
        mf = m_in.reshape(-1, D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        if ops_40L[L].get("is_zero", False):
            co = torch.zeros_like(mf)
        else:
            p_x = router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), float(T_list[L]))
            co = eval_phi_silu_op(mf.float(), p_x, ops_40L[L]).to(engine.dtype)
        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        if h_ref_40 is not None and L in (5, 9, 14, 19, 24, 39):
            ht, hc_f = h_ref_40[L].to(dev).float(), hp[:18].float()
            hb_c = torch.cat([hc_f[i, 1 : lp_list[i]] for i in range(18)], dim=0)
            hb_t = torch.cat([ht[i, 1 : lp_list[i]] for i in range(18)], dim=0)
            traj[f"L{L:02d}"] = f"{float(F.cosine_similarity(hb_c, hb_t, dim=-1).mean().item()):.2f}({float(hb_c.norm().item()/hb_t.norm().clamp_min(1e-6).item()):.2f}x)"

    logits = F.linear(engine.final_mixer(hp), engine.lm_head_weight).float()
    last_logits = torch.stack([logits[i, lp_list[i]] for i in range(Bp)], dim=0).cpu()
    res: Dict[str, Any] = {"probes": score_variant_logits(last_logits, probes, tok)["summary"], "traj": traj}

    if run_socratic:
        eos_set = {int(engine.text_cfg.eos_token_id)}
        for s_tok in ("<|im_end|>", "<|endoftext|>"):
            tid = tok.convert_tokens_to_ids(s_tok)
            if isinstance(tid, int) and tid >= 0:
                eos_set.add(tid)
        soc_out: Dict[str, Any] = {}
        for sname, sprompt in SOCRATIC_5_PROMPTS:
            pids = tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": sprompt}]), add_special_tokens=False)
            cache = DynamicCache(config=engine.text_cfg)
            cur_ids = torch.tensor([pids], dtype=torch.long, device=dev)
            hist = list(pids)
            gen_ids: List[int] = []
            for step in range(max_new_tokens):
                T_cur = int(cur_ids.shape[1])
                am_s = torch.ones((1, len(hist)), dtype=torch.long, device=dev)
                pe_s, idx_s, conv_s = engine._make_pos_and_masks(cur_ids, am_s, cache=cache)
                h = engine.embed_tokens(cur_ids).repeat(1, 1, HC)
                p2 = None if step == 0 else torch.tensor([[hist[-3] if len(hist) >= 3 else hist[-2], hist[-2]]], dtype=torch.long, device=dev)
                for L in range(R):
                    layer = engine.layers[L]
                    if L == 1 and engine.ple_absorber is not None:
                        h = h + engine.ple_absorber(cur_ids, h, engine.embed_tokens.weight, prev_two_ids=p2).to(engine.dtype)
                    a_in, ha, ai = layer.attn_hyper_connection(h)
                    ao = layer.linear_attn(a_in, cache=cache, attention_mask=conv_s) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_s, attention_mask=idx_s, cache=cache)[0]
                    hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
                    m_in, hm, mi = layer.mlp_hyper_connection(hpa)
                    mf = m_in.reshape(-1, D)
                    sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                    if ops_40L[L].get("is_zero", False):
                        co = torch.zeros_like(mf)
                    else:
                        p_x = router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), float(T_list[L]))
                        co = eval_phi_silu_op(mf.float(), p_x, ops_40L[L]).to(engine.dtype)
                    h = hm + ((co + sh_o).view(1, T_cur, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
                lg = F.linear(engine.final_mixer(h)[:, -1, :], engine.lm_head_weight).float()
                nxt = int(lg[0].argmax().item())
                if nxt in eos_set:
                    break
                gen_ids.append(nxt)
                hist.append(nxt)
                cur_ids = torch.tensor([[nxt]], dtype=torch.long, device=dev)
            txt = tok.decode(gen_ids, skip_special_tokens=True).strip()
            soc_out[sname] = {"text": txt, "rep4": round(_rep4_score(txt), 4), "n_tok": len(gen_ids)}
        res["socratic"] = soc_out
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        print("[zt_iter49a SMOKE PASS] Syntax & imports verified OK!")
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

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

    core_ids = get_core_bpe_ascii_ids(tok, max_id=16384)
    # Track A (`0` dreaming!): `S9_CleanChat` (320 seqs = ~17,600 tokens!)
    ids_s9, dec_s9 = build_s9_clean_chat_wgraph(engine.embed_tokens.weight.data, engine.lm_head_weight.data, tok, core_ids, n_seqs=320, u_len=4, a_len=28, seed=491)
    am_s9 = torch.ones_like(ids_s9)
    ds_s9 = {"ids": ids_s9, "am": am_s9, "n_tr": 256, "n_va": 64}

    # Track B (`0` human data!): `128` uniform-vocab prefix-free `S10` + `ChatWrap` (~35K–45K clean multi-turn tokens!) — cached on SSD!
    if S10_49A_CACHE.exists():
        c10 = torch.load(str(S10_49A_CACHE), map_location="cpu", weights_only=False)
        ids_s10, dec_s10 = c10["ids"], int(c10["dec_pos"])
        print(f"  [S10] Loaded cached {tuple(ids_s10.shape)} from {S10_49A_CACHE}", flush=True)
    else:
        ts10 = time.time()
        ids_s10, dec_s10 = build_s10_prefixfree_self_flow(engine, core_ids, n_seqs=128, gen_len=72, seed=491)
        torch.save({"ids": ids_s10, "dec_pos": dec_s10}, str(S10_49A_CACHE))
        print(f"  [S10] Built & cached {tuple(ids_s10.shape)} in {time.time()-ts10:.1f}s -> {S10_49A_CACHE}", flush=True)
    ds_s10 = build_s10_chatwrap_dataset(tok, pad_id, ids_s10, dec_s10, max_len=128)
    n_tok_tr10 = int(ds_s10["am"][: ds_s10["n_tr"]].sum().item())
    n_tok_va10 = int(ds_s10["am"][ds_s10["n_tr"] :].sum().item())
    print(f"  [S10_ChatWrap] seqs={ds_s10['n_tr']} tr / {ds_s10['n_va']} va | valid toks={n_tok_tr10} tr / {n_tok_va10} va (0 human data!)", flush=True)

    # Precompute `sc_065` across `L00..24` (`5s`)
    m_tmp = capture_oracle_s_traj(engine, ids_s9[:64], [-1.0]*R, [0.0]*R, [1.0]*R, set(), max_L=25, bs=32)
    sc_065_25: List[float] = []
    for L in range(25):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        X_sc = m_tmp[L][:, 1:, :].float().reshape(-1, D)[::5][:512].to(dev)
        yn = eval_true_top8_chunks(chunks_L, X_sc, rw_f).norm(dim=-1)
        ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", 0.65, 1.28, 1.0)
        sc_065_25.append(min(10.0, max(0.5, float(torch.median(yn / ys.norm(dim=-1).clamp_min(1e-6)).item()))))
        del chunks_L, X_sc, yn, ys
    del m_tmp

    z_25_39 = set(range(25, 40))
    T_dn25 = [-1.0]*6 + [0.65]*19 + [-1.0]*15
    mc_dn25 = [0.0]*6 + [1.28]*19 + [0.0]*15
    sc_dn25 = [1.0]*6 + sc_065_25[6:25] + [1.0]*15
    M_dn25 = [12288]*6 + [5504]*19 + [0]*15  # 73,728 + 104,576 = 178,304 switches -> `1.69 + 0.131(Φ) + 1.095(SiLU) = 2.916B < 2.94B`!

    # Capture Oracle `T=0.65 (L06–24) | Zero L25–39` trajectory on probes!
    h_or_dn25: List[torch.Tensor] = []
    with torch.no_grad():
        pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
        hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
        for L in range(R):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(hp)
            ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            m_in, hm, mi = layer.mlp_hyper_connection(hpa)
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            if L in z_25_39:
                co = torch.zeros_like(mf)
            elif T_dn25[L] < 0.0:
                co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
            else:
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                co = eval_chunks_mode(chunks_L, mf.float(), layer.mlp.gate.weight.float().to(dev), "soft", T_dn25[L], mc_dn25[L], sc_dn25[L]).to(engine.dtype)
                del chunks_L
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            h_or_dn25.append(hp[:18].cpu())
        del hp

    def _build_49a_40L(
        ds: Dict[str, Any], Tl: List[float], mcl: List[float], scl: List[float], Ml: List[int],
        zset: Set[int], use_dd: bool, coupled: bool, rms_p: float,
    ) -> List[Dict[str, Any]]:
        ids_all, am_all = ds["ids"], ds["am"]
        N_s, T_l = int(ids_all.shape[0]), int(ids_all.shape[1])
        n_tr = int(ds["n_tr"])
        bs = 32

        # Keep `h_ora` and `h_rcm` in CPU pinned/regular BF16 to easily hold 512 x 128 x 4 x 2048 (~1 GiB)!
        h_ora = torch.empty((N_s, T_l, HC * D), dtype=engine.dtype, device="cpu")
        for i0 in range(0, N_s, bs):
            i1 = min(i0 + bs, N_s)
            h_ora[i0:i1] = engine.embed_tokens(ids_all[i0:i1].to(dev)).repeat(1, 1, HC).cpu()
        h_rcm = h_ora.clone() if coupled else None

        max_act = max((L for L in range(R) if L not in zset), default=-1)
        ops_40: List[Dict[str, Any]] = []
        for L in range(R):
            if L > max_act:
                ops_40.append({"is_zero": True})
                continue
            layer = engine.layers[L]
            rw_f = layer.mlp.gate.weight.float().to(dev)
            Tv, mc, sc, m_s = float(Tl[L]), float(mcl[L]), float(scl[L]), int(Ml[L])
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev) if L not in zset else None

            x_tr_l, y_tr_l, x_va_l, y_va_l = [], [], [], []
            m_rcm_buf = torch.empty((N_s, T_l, D), dtype=engine.dtype, device="cpu") if coupled else None
            hm_r_buf = torch.empty((N_s, T_l, HC * D), dtype=engine.dtype, device="cpu") if coupled else None
            mi_r_buf = torch.empty((N_s, T_l, HC), dtype=engine.dtype, device="cpu") if coupled else None
            sh_r_buf = torch.empty((N_s, T_l, D), dtype=engine.dtype, device="cpu") if coupled else None

            for i0 in range(0, N_s, bs):
                i1 = min(i0 + bs, N_s)
                bk = i1 - i0
                bi = ids_all[i0:i1].to(dev)
                ba = am_all[i0:i1].to(dev)
                pe, idx_m, conv_m = engine._make_pos_and_masks(bi, ba, cache=None)

                ho = h_ora[i0:i1].to(dev)
                if L == 1 and engine.ple_absorber is not None:
                    ho = ho + engine.ple_absorber(bi, ho, engine.embed_tokens.weight).to(engine.dtype)
                a_o, ha_o, ai_o = layer.attn_hyper_connection(ho)
                ao_o = layer.linear_attn(a_o, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_o, pe, attention_mask=idx_m, cache=None)[0]
                hpa_o = ha_o + (ao_o.unsqueeze(-2) * ai_o.unsqueeze(-1)).flatten(-2)
                m_o, hm_o, mi_o = layer.mlp_hyper_connection(hpa_o)
                mf_o = m_o.reshape(-1, D)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf_o)) * layer.mlp.shared_expert(mf_o)
                if L in zset:
                    co_o = torch.zeros_like(mf_o)
                elif Tv < 0.0:
                    co_o, _ = engine.moe_nf4[L](mf_o, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
                else:
                    co_o = eval_chunks_mode(chunks_L, mf_o.float(), rw_f, "soft", Tv, mc, sc).to(engine.dtype)
                h_ora[i0:i1] = (hm_o + ((co_o + sh_o).view(bk, T_l, D).unsqueeze(-2) * mi_o.unsqueeze(-1)).flatten(-2)).cpu()

                if coupled and h_rcm is not None:
                    hr = h_rcm[i0:i1].to(dev)
                    if L == 1 and engine.ple_absorber is not None:
                        hr = hr + engine.ple_absorber(bi, hr, engine.embed_tokens.weight).to(engine.dtype)
                    a_r, ha_r, ai_r = layer.attn_hyper_connection(hr)
                    ao_r = layer.linear_attn(a_r, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_r, pe, attention_mask=idx_m, cache=None)[0]
                    hpa_r = ha_r + (ao_r.unsqueeze(-2) * ai_r.unsqueeze(-1)).flatten(-2)
                    m_r, hm_r, mi_r = layer.mlp_hyper_connection(hpa_r)
                    mf_r = m_r.reshape(-1, D)
                    sh_r = F.sigmoid(layer.mlp.shared_expert_gate(mf_r)) * layer.mlp.shared_expert(mf_r)
                    m_rcm_buf[i0:i1] = m_r.cpu()
                    hm_r_buf[i0:i1] = hm_r.cpu()
                    mi_r_buf[i0:i1] = mi_r.cpu()
                    sh_r_buf[i0:i1] = sh_r.view(bk, T_l, D).cpu()
                    x_src_b = m_r.float()
                else:
                    x_src_b = m_o.float()

                y_src_b = co_o.float().view(bk, T_l, D)
                # Extract ONLY valid (non-pad) tokens split cleanly into train vs val!
                for j in range(bk):
                    idx_g = i0 + j
                    m_v = ba[j].bool()
                    if idx_g < n_tr:
                        x_tr_l.append(x_src_b[j, m_v].cpu())
                        y_tr_l.append(y_src_b[j, m_v].cpu())
                    else:
                        x_va_l.append(x_src_b[j, m_v].cpu())
                        y_va_l.append(y_src_b[j, m_v].cpu())

            if L in zset:
                ops_40.append({"is_zero": True})
                if coupled and h_rcm is not None:
                    for i0 in range(0, N_s, bs):
                        i1 = min(i0 + bs, N_s)
                        h_rcm[i0:i1] = hm_r_buf[i0:i1] + (sh_r_buf[i0:i1].unsqueeze(-2) * mi_r_buf[i0:i1].unsqueeze(-1)).flatten(-2)
                del m_rcm_buf, hm_r_buf, mi_r_buf, sh_r_buf, x_tr_l, y_tr_l, x_va_l, y_va_l
                continue

            x_tr = torch.cat(x_tr_l, dim=0).to(dev)
            y_tr = torch.cat(y_tr_l, dim=0).to(dev)
            x_va = torch.cat(x_va_l, dim=0).to(dev)
            y_va = torch.cat(y_va_l, dim=0).to(dev)
            del x_tr_l, y_tr_l, x_va_l, y_va_l

            op_L = fit_unified_phi_silu_layer_op(
                chunks_L, x_tr, x_va, y_tr, y_va, rw_f, m_s, Tv, mc, sc,
                use_dD=use_dd, scale_inv_p=0.5, rms_power=rms_p, max_out_sc=1.12,
            )
            ops_40.append(op_L)
            del chunks_L, x_tr, y_tr, x_va, y_va

            if coupled and h_rcm is not None and m_rcm_buf is not None:
                for i0 in range(0, N_s, bs):
                    i1 = min(i0 + bs, N_s)
                    bk = i1 - i0
                    mb = m_rcm_buf[i0:i1].to(dev).float().reshape(-1, D)
                    pb = router_probs_any(mb, rw_f, Tv)
                    yb = eval_phi_silu_op(mb, pb, op_L).to(engine.dtype).view(bk, T_l, D)
                    h_rcm[i0:i1] = (hm_r_buf[i0:i1].to(dev) + ((yb + sh_r_buf[i0:i1].to(dev)).unsqueeze(-2) * mi_r_buf[i0:i1].to(dev).unsqueeze(-1)).flatten(-2)).cpu()
                    del mb, pb, yb
                del m_rcm_buf, hm_r_buf, mi_r_buf, sh_r_buf
            torch.cuda.empty_cache()

        del h_ora
        if h_rcm is not None:
            del h_rcm
        return ops_40

    print("\n=== [ZT-Iter 49A: UNIFIED JOINT `Φ = [||x||p, (x·e0)p, x_perp]` + `SiLU` + `ΔD` + `L25–39 = 0.000B` (`2.91B`!)] ===", flush=True)
    specs = [
        ("P1_S9_0Dream_Phi_NoRMS_Coupled",      ds_s9,  True, True,  0.00),
        ("P2_S10_ChatWrap_Phi_NoRMS_Uncpl",     ds_s10, True, False, 0.00),
        ("P3_S10_ChatWrap_Phi_NoRMS_Coupled",   ds_s10, True, True,  0.00),
        ("P4_S10_ChatWrap_Phi_RMS030_Coupled",  ds_s10, True, True,  0.30),
    ]

    core_res: Dict[str, Any] = {}
    best_key = (-1.0, -1.0, -999.0)
    best_name = ""
    for cname, ds_i, udd, cpl, rmsp in specs:
        tc0 = time.time()
        ops_40 = _build_49a_40L(ds_i, T_dn25, mc_dn25, sc_dn25, M_dn25, z_25_39, use_dd=udd, coupled=cpl, rms_p=rmsp)
        r = eval_40L_phi(engine, ops_40, T_dn25, probes, ids_p, am_p, lp_list, h_or_dn25, run_socratic=True, max_new_tokens=96)
        ov, tv = r["probes"]["overall_reasoning"], r["probes"]["trivia_trap"]
        de, cf, cs = r["probes"]["deduction"], r["probes"]["counterfactual"], r["probes"]["code_state"]
        est_b = 1.69 + (25 * 2560 * D + sum(M_dn25) * 3 * D) / 1e9
        print(
            f"  [{cname:36s} {est_b:.2f}B {time.time()-tc0:5.1f}s] REAS: ch={ov['choice_acc']:.3f} t1={ov['top1_acc']:.3f} p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} "
            f"(D={de['top1_acc']:.2f} C={cf['top1_acc']:.2f} S={cs['top1_acc']:.2f}) | TRIV={tv['top1_acc']:.3f}(p={tv['mean_prob']:.3f}) | vs_or={r['traj']}",
            flush=True,
        )
        for sname, sd in r["socratic"].items():
            print(f"    [{cname} | {sname:12s} rep4={sd['rep4']:.2f}] -> {sd['text'][:240]!r}", flush=True)

        core_res[cname] = {"est_B": round(est_b, 3), "Full_40L": r}
        key = (float(ov["top1_acc"]), float(ov["choice_acc"]), float(ov["mean_margin"]))
        if key > best_key:
            best_key = key
            best_name = cname
            torch.save(
                {
                    "name": cname, "T_list": T_dn25, "mc_list": mc_dn25, "sc_list": sc_dn25,
                    "zero_set": sorted(z_25_39), "M_list": M_dn25, "est_B": est_b,
                    "ops_40L": [{k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in op.items()} for op in ops_40],
                },
                str(OPS_49A_CACHE),
            )
            print(f"  [CACHE UPDATED] New best Full_40L ({cname}: t1={best_key[0]:.3f}, ch={best_key[1]:.3f}, m={best_key[2]:+.2f}) -> {OPS_49A_CACHE}", flush=True)
        del ops_40
        torch.cuda.empty_cache()

    out_p = out_dir / "zt_iter49a_unified_voronoi_boundary_phi_and_zero_L25_39_breakthrough.json"
    _atomic_json_save(
        {
            "phase": "zt_iter49a_unified_voronoi_boundary_phi_and_zero_L25_39_breakthrough",
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "core_res": core_res,
            "best_name": best_name,
        },
        out_p,
    )
    print(f"\n[zt_iter49a] COMPLETE in {(time.time()-t0)/60:.2f} min (best={best_name}: t1={best_key[0]:.3f}, ch={best_key[1]:.3f}) -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
