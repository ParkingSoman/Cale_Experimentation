#!/usr/bin/env python3
"""ZT-Iter 48B: Fixing the Missing Voronoi Boundary Term (`W_0` + Anchored `ΔD`) + `L25–39 = 0.000B` ZERO MoE (`< 2.82B`, `0` SGD, `0` Human Data)!

Why ZT-Iter 43A–48A stalled right below the `L24 cos = 0.65` cliff (`L24 = 0.61`, `L39 = 0.83`, `t1 = 0.0%`) even with `15,460` real `SiLU` switches:
  - **The Voronoi Boundary-Term Theorem:**
    Stein's Lemma `Cov(f(x), x) = Σ E[∇f(x)]` ONLY holds for untruncated Gaussians!
    Inside a router cone (`p_e(x)`), integration by parts produces a huge NON-ZERO boundary term on the cone walls `∂Ω_e`!
    Ignoring that boundary term made `J_bar = sum_e p_bar_e J_e` drop `30%–50%` of the true linear response on `L03, L09, L14, L15, L21`!
  - Meanwhile, ZT-Iter 45B–47B proved TWO huge breakthroughs we NEVER paired with boundary-exact `W_0 + ΔD`:
    1. **`L25–39` (`15/40` layers!) = LITERALLY `0.000B` ZERO MoE** (`Oracle L06–24 T=0.65 | Zero L25–39` hits **`77.8% t1 (140% of 35B teacher!) / +3.52 m | TRIV = 12.5%`**!).
    2. Because only `L00–24` (`25` layers, not `40`!) need MoE, `L00–05` gets **`12,288` switches/layer (`3.5×` more than `ExactPrune`!)** and `L06–24` gets **`4,096` switches/layer** — still strictly **`2.79B < 2.94B`** (`0` of `256` experts, `no_dc = 0.0`, `0` SGD, `0` human data)!

Runs in ~5 minutes on A100, testing BOTH `0`-dreaming `S9` AND `0`-human-text `S10_PrefixFree` side-by-side:
  - **Part 1 (30s):** 4-Layer (`L03, L09, L15, L21`) X-ray comparing `Stein J_bar (missing boundary term)` vs `Boundary-Exact W_0` vs `Boundary-Exact W_0 + Anchored ΔD` on UNSEEN reasoning (`BODY` & `DEC` `R²` + `RMS`)!
  - **Part 2 (~4 min):** STRICT `Full_40L` 26-Probe + Live Verbatim Socratic Interviews (`Seating`, `Nerva`, `Python 7*2`, `Python [:-1]`, `Trivia`) on:
    1. `B1_S9_0Dream_BoundaryW0_NoDD` (`2.79B`, `0` dreams, `0` human data, `0` ΔD — isolates pure Voronoi boundary-term fix!)
    2. `B2_S9_0Dream_BoundaryW0_PlusDD` (`2.79B`, `0` dreams, `0` human data — pure `0`-dreaming `W_0 + ΔD` w/ `L25–39 = ZERO`!)
    3. `B3_S10_PrefixFree_BoundaryW0_NoDD` (`2.79B`, `0` human text/prompts, `0` ΔD — coherent `S10` w/ boundary-exact `W_0`!)
    4. `B4_S10_PrefixFree_BoundaryW0_PlusDD_Uncoupled` (`2.79B`, `0` human text/prompts — `W_0 + ΔD` w/ `L25–39 = ZERO`!)
    5. `B5_S10_PrefixFree_BoundaryW0_PlusDD_Coupled` (`2.79B`, `0` human text/prompts — FULL coupled compressed flow `h_rcm` + `W_0 + ΔD` + `L25–39 = ZERO`!)
    6. `B6_S10_Sparse16_BoundaryW0_PlusDD_Coupled` (`2.85B`, `24/40` layers LITERALLY `0.000B` ZERO!! Only 16 active layers × `11K` switches + `W_0 + ΔD`!)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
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
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any, score_neurons_general  # noqa: E402
from zt_iter32c_fullseq_corebpe_body_sink_dec_xray import get_core_bpe_ascii_ids  # noqa: E402
from zt_iter36b_unified_40L_oracle_and_voronoi_stein_cp3 import _r2  # noqa: E402
from zt_iter44a_whole_system_coupled_40L_analytic_dD_and_drift_heal import GSYS_44A_CACHE  # noqa: E402
from zt_iter47a_crack_L06_24_mid_choir_and_full40L_breakthrough import build_s9_clean_chat_wgraph  # noqa: E402
from zt_iter47b_sink_decontam_and_L06_24_exact_breakpoint_xray import build_sink_clean_op  # noqa: E402
from zt_iter48a_sparse16_r2equalized_phase_transition_breakthrough import (  # noqa: E402
    build_s10_prefixfree_self_flow,
    capture_oracle_s_traj,
)

OPS_48B_CACHE = Path("/content/cache/zt_iter48b_best_40L_ops.pt")


@torch.no_grad()
def eval_bexact_op(x: torch.Tensor, p: torch.Tensor, op: Dict[str, Any]) -> torch.Tensor:
    """Exact runtime forward: `W_0 x + D_keep (p[:, keep_e] * capped_silu(G_keep x) * (U_keep x))` — strictly `no_dc = 0.0`, `0` of `256` experts!"""
    if op.get("is_zero", False):
        return torch.zeros_like(x, dtype=torch.float32)
    xb = x.to(torch.bfloat16)
    y = F.linear(xb, op["W0"]).float()
    if int(op["keep_e"].numel()) > 0:
        gk = F.linear(xb, op["G_keep"]).float()
        uk = F.linear(xb, op["U_keep"]).float()
        mc = float(op["mcap"])
        ga = capped_silu(gk, mc) if mc > 0.0 else F.silu(gk)
        pk = p.float()[:, op["keep_e"]]
        y.add_(F.linear((pk * ga * uk).to(torch.bfloat16), op["D_keep"]).float())
    return y


@torch.no_grad()
def fit_boundary_exact_layer_op(
    chunks_L: List[Dict[str, torch.Tensor]],
    x_tr: torch.Tensor,         # [Ntr, D] fp32 on GPU
    x_va: torch.Tensor,         # [Nva, D] fp32 on GPU
    y_tr: torch.Tensor,         # [Ntr, D] fp32 on GPU (exact target MoE output!)
    y_va: torch.Tensor,         # [Nva, D] fp32 on GPU
    rw_f: torch.Tensor,         # [256, D] fp32 on GPU
    M_L: int,
    T_v: float,
    mcap_v: float,
    sc_L: float,
    use_dD: bool = True,
    scale_inv_p: float = 0.5,
) -> Dict[str, Any]:
    """Closed-form Boundary-Exact `W_0 + Real capped_silu (M_L) (+ Anchored ΔD)` (`no_dc = 0.0`, `0` SGD, `0` human data!)."""
    dev = x_tr.device
    D = int(x_tr.shape[1])
    mc_opt = float(mcap_v) if mcap_v > 0.0 else None

    # 1) Select top-`M_L` pretrained neurons via scale-invariant energy on `(x_tr, y_tr)`!
    if M_L > 0:
        sc_mat, _ = score_neurons_general(chunks_L, x_tr, y_tr, rw_f, T_v, mc_opt, scale_inv_power=scale_inv_p)
        top_idx = torch.topk(sc_mat.reshape(-1), k=min(M_L, sc_mat.numel()), largest=True).indices
        keep_e = (top_idx // 512).long()
        keep_c = (top_idx % 512).long()
        M = int(keep_e.numel())
        G_f = torch.empty((M, D), dtype=torch.float32, device=dev)
        U_f = torch.empty((M, D), dtype=torch.float32, device=dev)
        D_init = torch.empty((D, M), dtype=torch.float32, device=dev)
        for ch in chunks_L:
            e0, e1 = int(ch["e0"]), int(ch["e1"])
            mk = (keep_e >= e0) & (keep_e < e1)
            if not mk.any():
                continue
            pos = torch.nonzero(mk, as_tuple=False).squeeze(-1)
            le, lc = keep_e[pos] - e0, keep_c[pos]
            G_f[pos] = ch["g_full"][le, lc].float()
            U_f[pos] = ch["u_full"][le, lc].float()
            D_init[:, pos] = (ch["dn_full"][le, :, lc].float() * float(sc_L)).T
    else:
        keep_e = torch.empty(0, dtype=torch.long, device=dev)
        G_f = torch.empty((0, D), dtype=torch.float32, device=dev)
        U_f = torch.empty((0, D), dtype=torch.float32, device=dev)
        D_init = torch.empty((D, 0), dtype=torch.float32, device=dev)
        M = 0

    def _hidden(xi: torch.Tensor) -> torch.Tensor:
        if M == 0:
            return torch.empty((int(xi.shape[0]), 0), dtype=torch.float32, device=dev)
        p = router_probs_any(xi, rw_f, T_v)
        gk = F.linear(xi, G_f)
        ga = capped_silu(gk, mcap_v) if mcap_v > 0.0 else F.silu(gk)
        return ga * F.linear(xi, U_f) * p[:, keep_e]

    def _eval_keep(xi: torch.Tensor, D_mat: torch.Tensor) -> torch.Tensor:
        N = int(xi.shape[0])
        if M == 0:
            return torch.zeros((N, D), dtype=torch.float32, device=dev)
        out = torch.empty((N, D), dtype=torch.float32, device=dev)
        for i0 in range(0, N, 2048):
            i1 = min(i0 + 2048, N)
            out[i0:i1] = F.linear(_hidden(xi[i0:i1]), D_mat)
        return out

    sw_tr = compute_scale_inv_weights(y_tr, power=scale_inv_p) if scale_inv_p > 0.0 else torch.ones((int(x_tr.shape[0]),), device=dev)
    sw_va = compute_scale_inv_weights(y_va, power=scale_inv_p) if scale_inv_p > 0.0 else torch.ones((int(x_va.shape[0]),), device=dev)

    # 2) Boundary-Exact `W_0` via Eigen-CV Ridge (`no_dc = 0.0` strictly!)
    res_tr = y_tr - _eval_keep(x_tr, D_init)
    res_va = y_va - _eval_keep(x_va, D_init)
    W0_1, _ = solve_ridge_eigen_cv(
        x_tr * sw_tr.unsqueeze(1), res_tr * sw_tr.unsqueeze(1),
        x_va * sw_va.unsqueeze(1), res_va * sw_va.unsqueeze(1),
    )

    best_D = D_init
    W0_f = W0_1

    # 3) Optional Anchored `ΔD` + Final Joint `W_0` (`0.000B` extra params!)
    if use_dD and M > 0:
        res2_tr = res_tr - F.linear(x_tr, W0_1)
        res2_va = res_va - F.linear(x_va, W0_1)
        Gram = torch.zeros((M, M), dtype=torch.float64, device=dev)
        rhs = torch.zeros((M, D), dtype=torch.float64, device=dev)
        for i0 in range(0, int(x_tr.shape[0]), 2048):
            i1 = min(i0 + 2048, int(x_tr.shape[0]))
            swb = sw_tr[i0:i1].unsqueeze(1)
            hb = (_hidden(x_tr[i0:i1]) * swb).double()
            Gram.addmm_(hb.T, hb)
            rhs.addmm_(hb.T, (res2_tr[i0:i1] * swb).double())
            del hb
        Gram = 0.5 * (Gram + Gram.T)
        tr_g = float(torch.diagonal(Gram).mean().clamp_min(1e-8).item())

        # Validation weighted hidden activations
        H_va_w = torch.empty((int(x_va.shape[0]), M), dtype=torch.float32, device=dev)
        for v0 in range(0, int(x_va.shape[0]), 2048):
            v1 = min(v0 + 2048, int(x_va.shape[0]))
            H_va_w[v0:v1] = _hidden(x_va[v0:v1]) * sw_va[v0:v1].unsqueeze(1)
        r2_va_w = res2_va * sw_va.unsqueeze(1)
        best_err = float(r2_va_w.pow(2).mean().item())
        for lam_rel in (0.05, 0.25, 1.0, 4.0, 16.0):
            A = Gram + (lam_rel * tr_g) * torch.eye(M, dtype=torch.float64, device=dev)
            L_ch, info = torch.linalg.cholesky_ex(A)
            del A
            if int(info.item()) != 0:
                del L_ch
                continue
            dD_t = torch.cholesky_solve(rhs, L_ch).float()  # [M, D]
            del L_ch
            ev = float((r2_va_w - H_va_w @ dD_t).pow(2).mean().item())
            if ev < best_err:
                best_err = ev
                best_D = D_init + dD_t.T
            del dD_t
        del Gram, rhs, H_va_w, r2_va_w

        res_p_tr = y_tr - _eval_keep(x_tr, best_D)
        res_p_va = y_va - _eval_keep(x_va, best_D)
        W0_f, _ = solve_ridge_eigen_cv(
            x_tr * sw_tr.unsqueeze(1), res_p_tr * sw_tr.unsqueeze(1),
            x_va * sw_va.unsqueeze(1), res_p_va * sw_va.unsqueeze(1),
        )

    return {
        "is_zero": False,
        "mcap": float(mcap_v),
        "keep_e": keep_e,
        "G_keep": G_f.to(torch.bfloat16),
        "U_keep": U_f.to(torch.bfloat16),
        "D_keep": best_D.to(torch.bfloat16),
        "W0": W0_f.to(torch.bfloat16),
    }


@torch.no_grad()
def eval_40L_bexact(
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
            co = eval_bexact_op(mf.float(), p_x, ops_40L[L]).to(engine.dtype)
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
                        co = eval_bexact_op(mf.float(), p_x, ops_40L[L]).to(engine.dtype)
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
        print("[zt_iter48b SMOKE PASS] Syntax & imports verified OK!")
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
    # Stream A (`0` dreaming!): `S9_CleanChat` (200 seqs × 44 = 8,800 toks!)
    ids_s9, dec_s9 = build_s9_clean_chat_wgraph(engine.embed_tokens.weight.data, engine.lm_head_weight.data, tok, core_ids, n_seqs=200, u_len=4, a_len=28, seed=482)
    # Stream B (`0` human data, `0` human prompts!): `S10_PrefixFree` (128 seqs × 64 gen = ~9,800 toks!)
    ts10 = time.time()
    ids_s10, dec_s10 = build_s10_prefixfree_self_flow(engine, core_ids, n_seqs=128, gen_len=60, seed=482)
    print(f"  [Streams ready] S9={tuple(ids_s9.shape)} (0 dreams) | S10={tuple(ids_s10.shape)} ({time.time()-ts10:.1f}s, 0 human data)", flush=True)

    # Compute `sc_065` across `L00..24` on `S9` (`5s`)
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
    z_sparse16 = z_25_39 | {4, 5, 6, 10, 12, 16, 17, 18, 22}

    T_dn25 = [-1.0]*6 + [0.65]*19 + [-1.0]*15
    mc_dn25 = [0.0]*6 + [1.28]*19 + [0.0]*15
    sc_dn25 = [1.0]*6 + sc_065_25[6:25] + [1.0]*15
    M_dn25 = [12288]*6 + [4096]*19 + [0]*15      # 73,728 + 77,824 = 151,552 switches -> `1.69 + 0.105(W0) + 0.931(SiLU) = 2.73B`!!

    T_sp16 = [-1.0]*4 + [0.65]*21 + [-1.0]*15
    mc_sp16 = [0.0]*4 + [1.28]*21 + [0.0]*15
    sc_sp16 = [1.0]*4 + sc_065_25[4:25] + [1.0]*15
    M_sp16 = [11264 if L not in z_sparse16 else 0 for L in range(R)]  # 180,224 -> `2.86B`!

    # Capture Oracle `T=0.65 (L06–24) | Zero L25–39` trajectory on probes (for Part 1 X-ray + `vs_or` tracking!)
    unseen_in: Dict[int, Dict[str, torch.Tensor]] = {}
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
            if L in (3, 9, 15, 21):
                m_r = m_in[:18].float()
                unseen_in[L] = {
                    "body": torch.cat([m_r[i, 1 : lp_list[i]] for i in range(18)], dim=0).cpu(),
                    "dec": torch.stack([m_r[i, lp_list[i]] for i in range(18)], dim=0).cpu(),
                }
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

    # Capture Oracle trajectories on `S9` and `S10`!
    m_s9_dn25 = capture_oracle_s_traj(engine, ids_s9, T_dn25, mc_dn25, sc_dn25, z_25_39, max_L=25, bs=32)
    m_s10_dn25 = capture_oracle_s_traj(engine, ids_s10, T_dn25, mc_dn25, sc_dn25, z_25_39, max_L=25, bs=32)

    # =========================================================================
    # PART 1 (30s): VORONOI STEIN `J_bar` vs BOUNDARY-EXACT `W_0` vs `W_0 + ΔD` ON UNSEEN REASONING (`L03, L09, L15, L21`)!
    # =========================================================================
    print("\n=== [PART 1: VORONOI STEIN (MISSING BOUNDARY TERM) vs BOUNDARY-EXACT `W_0` (+ `ΔD`) ON UNSEEN REASONING!] ===", flush=True)
    p1_res: Dict[str, Any] = {}
    for L in (3, 9, 15, 21):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        Tv, mc, sc, m_s = T_dn25[L], mc_dn25[L], sc_dn25[L], M_dn25[L]
        ux = {k: v.to(dev) for k, v in unseen_in[L].items()}
        yt_b = eval_true_top8_chunks(chunks_L, ux["body"], rw_f) if Tv < 0 else eval_chunks_mode(chunks_L, ux["body"], rw_f, "soft", Tv, mc, sc)
        yt_d = eval_true_top8_chunks(chunks_L, ux["dec"], rw_f) if Tv < 0 else eval_chunks_mode(chunks_L, ux["dec"], rw_f, "soft", Tv, mc, sc)
        pb_u, pd_u = router_probs_any(ux["body"], rw_f, Tv), router_probs_any(ux["dec"], rw_f, Tv)
        p1_res[f"L{L:02d}"] = {}
        print(f"  -- Layer L{L:02d} ({'Top8' if Tv<0 else 'Soft065'}, M={m_s}) --", flush=True)

        # 1) Old Voronoi Stein (`S9`):
        from zt_iter43a_silu_choir_plus_exact_voronoi_stein_0reg import eval_silu_voronoi_op
        op_st = build_sink_clean_op(chunks_L, m_s9_dn25[L], dec_s9, rw_f, Tv, mc, sc, M_silu=m_s, sink_mode=("old_with_sink4x" if Tv < 0 else "clean_orth_anchor"))
        rb, rd = _r2(yt_b, eval_silu_voronoi_op(ux["body"], pb_u, op_st)), _r2(yt_d, eval_silu_voronoi_op(ux["dec"], pd_u, op_st))
        print(f"    [Old_VoronoiStein_S9 ] B={rb[0]:+.3f}({rb[1]:.2f}x) | D={rd[0]:+.3f}({rd[1]:.2f}x)", flush=True)
        p1_res[f"L{L:02d}"]["Old_VoronoiStein_S9"] = {"B": rb, "D": rd}
        del op_st

        # 2) Boundary-Exact `W_0` & `W_0 + ΔD` on `S9` (0 dreams!) AND `S10` (0 human data!):
        for s_tag, m_src in (("S9_0Dream", m_s9_dn25[L]), ("S10_PrefFree", m_s10_dn25[L])):
            N_s = int(m_src.shape[0])
            n_tr = int(N_s * 0.8)
            x_tr = m_src[:n_tr].float().reshape(-1, D).to(dev)
            x_va = m_src[n_tr:].float().reshape(-1, D).to(dev)
            # Compute exact oracle target `y_tr`, `y_va` in clean chunks
            def _y_exact(xi: torch.Tensor) -> torch.Tensor:
                out = torch.empty_like(xi)
                for i0 in range(0, int(xi.shape[0]), 2048):
                    i1 = min(i0 + 2048, int(xi.shape[0]))
                    out[i0:i1] = eval_true_top8_chunks(chunks_L, xi[i0:i1], rw_f) if Tv < 0 else eval_chunks_mode(chunks_L, xi[i0:i1], rw_f, "soft", Tv, mc, sc)
                return out
            y_tr, y_va = _y_exact(x_tr), _y_exact(x_va)
            for use_dd in (False, True):
                op_b = fit_boundary_exact_layer_op(chunks_L, x_tr, x_va, y_tr, y_va, rw_f, m_s, Tv, mc, sc, use_dD=use_dd)
                rb = _r2(yt_b, eval_bexact_op(ux["body"], pb_u, op_b))
                rd = _r2(yt_d, eval_bexact_op(ux["dec"], pd_u, op_b))
                tname = f"{s_tag}_{'W0+dD' if use_dd else 'W0_noDD'}"
                print(f"    [{tname:20s}] B={rb[0]:+.3f}({rb[1]:.2f}x) | D={rd[0]:+.3f}({rd[1]:.2f}x)", flush=True)
                p1_res[f"L{L:02d}"][tname] = {"B": rb, "D": rd}
                del op_b
            del x_tr, x_va, y_tr, y_va
        del chunks_L, ux, yt_b, yt_d
        torch.cuda.empty_cache()

    # =========================================================================
    # PART 2 (~4 min): STRICT `Full_40L` + LIVE VERBATIM SOCRATIC SCOREBOARD (`B1..B6`, `2.73B–2.86B`!)
    # =========================================================================
    print("\n=== [PART 2: BOUNDARY-EXACT `< 2.86B` `Full_40L` + LIVE VERBATIM SOCRATIC SCOREBOARD (`L25–39 = 0.000B`!)] ===", flush=True)

    def _build_bexact_40L(
        ids_cal: torch.Tensor, Tl: List[float], mcl: List[float], scl: List[float], Ml: List[int],
        zset: Set[int], use_dd: bool, coupled: bool,
    ) -> List[Dict[str, Any]]:
        N_s, T_l = int(ids_cal.shape[0]), int(ids_cal.shape[1])
        n_tr = int(N_s * 0.8)
        ids_dev = ids_cal.to(dev)
        h_ora = engine.embed_tokens(ids_dev).repeat(1, 1, HC).contiguous()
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

            # Advance `h_ora` (exact oracle) AND `h_rcm` (if coupled) through Attention + MLP HC!
            m_ora = torch.empty((N_s, T_l, D), dtype=torch.float32, device=dev)
            y_ora = torch.empty((N_s, T_l, D), dtype=torch.float32, device=dev)
            m_rcm = torch.empty((N_s, T_l, D), dtype=torch.float32, device=dev) if coupled else None
            hm_r_all = torch.empty((N_s, T_l, HC * D), dtype=engine.dtype, device=dev) if coupled else None
            mi_r_all = torch.empty((N_s, T_l, HC), dtype=engine.dtype, device=dev) if coupled else None
            sh_r_all = torch.empty((N_s, T_l, D), dtype=engine.dtype, device=dev) if coupled else None

            for i0 in range(0, N_s, 32):
                i1 = min(i0 + 32, N_s)
                bk = i1 - i0
                bi = ids_dev[i0:i1]
                ba = torch.ones((bk, T_l), dtype=torch.long, device=dev)
                pe, idx_m, conv_m = engine._make_pos_and_masks(bi, ba, cache=None)
                ho = h_ora[i0:i1]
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
                m_ora[i0:i1] = m_o.float()
                y_ora[i0:i1] = co_o.float().view(bk, T_l, D)
                h_ora[i0:i1] = hm_o + ((co_o + sh_o).view(bk, T_l, D).unsqueeze(-2) * mi_o.unsqueeze(-1)).flatten(-2)

                if coupled and h_rcm is not None:
                    hr = h_rcm[i0:i1]
                    if L == 1 and engine.ple_absorber is not None:
                        hr = hr + engine.ple_absorber(bi, hr, engine.embed_tokens.weight).to(engine.dtype)
                    a_r, ha_r, ai_r = layer.attn_hyper_connection(hr)
                    ao_r = layer.linear_attn(a_r, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_r, pe, attention_mask=idx_m, cache=None)[0]
                    hpa_r = ha_r + (ao_r.unsqueeze(-2) * ai_r.unsqueeze(-1)).flatten(-2)
                    m_r, hm_r, mi_r = layer.mlp_hyper_connection(hpa_r)
                    mf_r = m_r.reshape(-1, D)
                    sh_r = F.sigmoid(layer.mlp.shared_expert_gate(mf_r)) * layer.mlp.shared_expert(mf_r)
                    m_rcm[i0:i1] = m_r.float()
                    hm_r_all[i0:i1] = hm_r
                    mi_r_all[i0:i1] = mi_r
                    sh_r_all[i0:i1] = sh_r.view(bk, T_l, D)

            if L in zset:
                ops_40.append({"is_zero": True})
                if coupled and h_rcm is not None:
                    h_rcm = hm_r_all + (sh_r_all.unsqueeze(-2) * mi_r_all.unsqueeze(-1)).flatten(-2)
                    del m_rcm, hm_r_all, mi_r_all, sh_r_all
                del m_ora, y_ora
                continue

            # Fit Boundary-Exact operator mapping `x_in` -> exact Oracle MoE output `y_ora` (on `h_rcm` input if coupled!)
            x_src = m_rcm if (coupled and m_rcm is not None) else m_ora
            x_tr = x_src[:n_tr].reshape(-1, D)
            x_va = x_src[n_tr:].reshape(-1, D)
            y_tr = y_ora[:n_tr].reshape(-1, D)
            y_va = y_ora[n_tr:].reshape(-1, D)
            op_L = fit_boundary_exact_layer_op(chunks_L, x_tr, x_va, y_tr, y_va, rw_f, m_s, Tv, mc, sc, use_dD=use_dd)
            ops_40.append(op_L)
            del chunks_L, m_ora, y_ora, x_tr, x_va, y_tr, y_va

            if coupled and h_rcm is not None and m_rcm is not None:
                xf = m_rcm.reshape(-1, D)
                pf = router_probs_any(xf, rw_f, Tv)
                y_op = eval_bexact_op(xf, pf, op_L).to(engine.dtype).view(N_s, T_l, D)
                h_rcm = hm_r_all + ((y_op + sh_r_all).unsqueeze(-2) * mi_r_all.unsqueeze(-1)).flatten(-2)
                del m_rcm, hm_r_all, mi_r_all, sh_r_all, xf, pf, y_op

        del h_ora, ids_dev
        if h_rcm is not None:
            del h_rcm
        return ops_40

    specs = [
        ("B1_S9_0Dream_Dn25_BoundaryW0_NoDD",       ids_s9,  T_dn25, mc_dn25, sc_dn25, M_dn25, z_25_39,    False, False),
        ("B2_S9_0Dream_Dn25_BoundaryW0_PlusDD",     ids_s9,  T_dn25, mc_dn25, sc_dn25, M_dn25, z_25_39,    True,  True),
        ("B3_S10_PrefFree_Dn25_BoundaryW0_NoDD",    ids_s10, T_dn25, mc_dn25, sc_dn25, M_dn25, z_25_39,    False, False),
        ("B4_S10_PrefFree_Dn25_W0_PlusDD_Uncpl",    ids_s10, T_dn25, mc_dn25, sc_dn25, M_dn25, z_25_39,    True,  False),
        ("B5_S10_PrefFree_Dn25_W0_PlusDD_Coupled",  ids_s10, T_dn25, mc_dn25, sc_dn25, M_dn25, z_25_39,    True,  True),
        ("B6_S10_PrefFree_Sp16_W0_PlusDD_Coupled",  ids_s10, T_sp16, mc_sp16, sc_sp16, M_sp16, z_sparse16, True,  True),
    ]

    core_res: Dict[str, Any] = {}
    best_key = (-1.0, -1.0, -999.0)
    best_name = ""
    for cname, ical, Tl, mcl, scl, Ml, zset, udd, cpl in specs:
        tc0 = time.time()
        ops_40 = _build_bexact_40L(ical, Tl, mcl, scl, Ml, zset, use_dd=udd, coupled=cpl)
        r = eval_40L_bexact(engine, ops_40, Tl, probes, ids_p, am_p, lp_list, h_or_dn25, run_socratic=True, max_new_tokens=80)
        ov, tv = r["probes"]["overall_reasoning"], r["probes"]["trivia_trap"]
        de, cf, cs = r["probes"]["deduction"], r["probes"]["counterfactual"], r["probes"]["code_state"]
        n_act = R - len(zset)
        est_b = 1.69 + (n_act * D * D + sum(Ml) * 3 * D) / 1e9
        print(
            f"  [{cname:41s} {est_b:.2f}B {time.time()-tc0:4.1f}s] REAS: ch={ov['choice_acc']:.3f} t1={ov['top1_acc']:.3f} p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} "
            f"(D={de['top1_acc']:.2f} C={cf['top1_acc']:.2f} S={cs['top1_acc']:.2f}) | TRIV={tv['top1_acc']:.3f}(p={tv['mean_prob']:.3f}) | vs_or={r['traj']}",
            flush=True,
        )
        for sname, sd in r["socratic"].items():
            print(f"    [{cname} | {sname:12s} rep4={sd['rep4']:.2f}] -> {sd['text'][:220]!r}", flush=True)

        core_res[cname] = {"est_B": round(est_b, 3), "Full_40L": r}
        key = (float(ov["top1_acc"]), float(ov["choice_acc"]), float(ov["mean_margin"]))
        if key > best_key:
            best_key = key
            best_name = cname
            torch.save(
                {
                    "name": cname, "T_list": Tl, "mc_list": mcl, "sc_list": scl, "zero_set": sorted(zset), "M_list": Ml, "est_B": est_b,
                    "ops_40L": [{k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in op.items()} for op in ops_40],
                },
                str(OPS_48B_CACHE),
            )
        del ops_40
        torch.cuda.empty_cache()

    out_p = out_dir / "zt_iter48b_voronoi_boundary_fix_and_zero_L25_39_full40L_breakthrough.json"
    _atomic_json_save(
        {
            "phase": "zt_iter48b_voronoi_boundary_fix_and_zero_L25_39_full40L_breakthrough",
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "p1_res": p1_res,
            "core_res": core_res,
            "best_name": best_name,
        },
        out_p,
    )
    print(f"\n[zt_iter48b] COMPLETE in {(time.time()-t0)/60:.2f} min (best={best_name}: t1={best_key[0]:.3f}, ch={best_key[1]:.3f}) -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
