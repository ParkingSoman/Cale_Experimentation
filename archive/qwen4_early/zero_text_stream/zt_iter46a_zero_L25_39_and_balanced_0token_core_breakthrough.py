#!/usr/bin/env python3
"""ZT-Iter 46A: `L25–39 = 0.000B` Zero-MoE + Zero-Starvation Per-Expert Balanced `SiLU` + `Soft T=0.50` Mid Choir (`2.75B`, `0` Dreams, `0` Reg, `0` SGD)!

Unifies TWO landmark breakthroughs from ZT-Iter 45A/45B:
  1. **`L25–39` (`15/40` layers = `37.5%` of MoE!) Can Be Literally Deleted (`0.000B`):**
     - `Keep_L00_24` scored **`72.2% ch / 72.2% t1 (130% of 35B teacher!)`** while slashing trivia `87.5% -> 25.0%`!
     - `V7` (`L24–39 = ZERO` + pure vector spike clamp `1.5 rms * 0.75`) hit **`72.2% t1 (S=100%)`**, solved `Seating`, `Nerva`,
       `Python 7*2`, and `Python [:-1]` (`rep4=0.00`), and wiped Lima & Ulaanbaatar (`p=0.080`)!
     - That frees `37.5%` of our entire MoE budget AND removes the `15` trivia-heavy late layers completely!
  2. **The Hidden `ep2` Gibberish-Starvation Bug in `43A–45B`:**
     - `nonlin_score = ep2[e] * d_en * var_nonlin` multiplied by `ep2 = E[p_e^2]` on `S8` random word-salad walks!
     - Under `Top-8`, `~35` gibberish experts had `100x` larger `ep2`, hogging ALL `18,957` slots while starving `~200` real
       reasoning experts to `0` real `SiLU` neurons — explaining why `cal_traj` hit `0.95` on `S8` while real reasoning hit `0.64`!
     - **FIX:** Drop `ep2` bias completely! Give EVERY ONE of the `256` experts its own balanced `Top-k` neurons (testing BOTH
       `Uniform_PerExpert_TopK` and **LITERALLY `0`-TOKEN** `Pure0Tok_WeightNorm_PerExpert_TopK` `||d||·||g||·||u||`!), AND test
       pairing `Top-8` early (`L00–05`/`L00–09`) with `Soft T=0.50 Cap128` smooth mid choir (`L06–24`/`L10–24`, where `SiLU + Voronoi`
       already hit `R² = 0.69–0.97`!) and `0.000B` Zero MoE on `L25–39`!

Exact Honest Budget (`S1–S5`):
  - Backbone (`QKVZ_995`): `1.69B`
  - `L25–39` (`15` layers): **`0.000B`**!
  - `L00–24` Voronoi Stein `(V0, V1, J_bar)`: `25 × 5.24M = 0.131B`
  - `L00–24` Balanced Per-Expert Real `capped_silu` (`~150,000` switches total): `0.922B`
  - **TOTAL = `2.74B – 2.76B < 2.94B`**!

Runs in ~4 minutes on A100! Judged strictly on `Full_40L` 26-probe + Live Verbatim Socratic Dialogue!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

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
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter1_dual_metric_physics_xray import eval_metric_r2  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter23b_0tok_algebraic_choir_compress_4L import _silu_f012  # noqa: E402
from zt_iter32c_fullseq_corebpe_body_sink_dec_xray import get_core_bpe_ascii_ids  # noqa: E402
from zt_iter36b_unified_40L_oracle_and_voronoi_stein_cp3 import _r2  # noqa: E402
from zt_iter43a_silu_choir_plus_exact_voronoi_stein_0reg import eval_silu_voronoi_op  # noqa: E402
from zt_iter44a_whole_system_coupled_40L_analytic_dD_and_drift_heal import (  # noqa: E402
    GSYS_44A_CACHE,
    build_s8_uncond_wgraph,
    compute_layer_voronoi_gh_stats,
)
from zt_iter45b_vector_criticality_map_and_smooth_flow_oracle import _make_zero_op, _scale_op  # noqa: E402

OPS_46A_CACHE = Path("/content/cache/zt_iter46a_best_40L_ops.pt")


@torch.no_grad()
def build_balanced_silu_voronoi_op(
    chunks_L: List[Dict[str, torch.Tensor]],
    X_bal: torch.Tensor,
    rw_f: torch.Tensor,
    T_v: float,
    mcap_v: float,
    sc_L: float,
    k_per_expert: int = 24,            # `256 * 24 = 6,144` switches — ZERO expert starvation!
    select_mode: str = "per_expert_gh", # "ep2_starved" | "per_expert_gh" | "per_expert_0tok_wnorm" | "uniform_gh_global"
    G_out: Optional[torch.Tensor] = None,
    stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Zero-Starvation Per-Expert Balanced `capped_silu` + Exact Voronoi Stein(`S_rest`) (`0` Dreams, `0` Regression, `no_dc = 0.0`)!"""
    dev = X_bal.device
    D = int(X_bal.shape[1])
    if stats is None:
        stats = compute_layer_voronoi_gh_stats(chunks_L, X_bal, rw_f, T_v, mcap_v, sc_L, G_out=G_out)

    p_bar, ep2, e0, mu_e, rms_e = stats["p_bar"], stats["ep2"], stats["e0"], stats["mu_e"], stats["rms_e"]
    E = int(p_bar.shape[0])
    M_silu = int(E * k_per_expert)

    # Compute per-neuron selection score `[E, 512]` according to `select_mode`:
    Gm = G_out.to(dev).float() if G_out is not None else None
    keep_mask = torch.zeros((E, 512), dtype=torch.bool, device=dev)

    if M_silu > 0:
        if select_mode == "ep2_starved":
            top_idx = torch.topk(stats["nonlin_score"].reshape(-1), k=M_silu, largest=True).indices
            keep_e = (top_idx // 512).long()
            keep_c = (top_idx % 512).long()
            keep_mask[keep_e, keep_c] = True
        elif select_mode == "uniform_gh_global":
            # Divide out `ep2` -> pure unweighted per-neuron nonlinear residual energy globally across 256 experts!
            unw = stats["nonlin_score"] / ep2.clamp_min(1e-12).unsqueeze(1)
            top_idx = torch.topk(unw.reshape(-1), k=M_silu, largest=True).indices
            keep_e = (top_idx // 512).long()
            keep_c = (top_idx % 512).long()
            keep_mask[keep_e, keep_c] = True
        elif select_mode == "per_expert_gh":
            # EVERY SINGLE ONE of the 256 experts keeps its own Top-`k_per_expert` highest nonlinear-residual neurons!
            # Since `ep2[e]` is constant within expert `e`, ranking inside expert `e` is 100% invariant to `ep2[e]`!
            unw = stats["nonlin_score"] / ep2.clamp_min(1e-12).unsqueeze(1)
            top_c = torch.topk(unw, k=k_per_expert, dim=1, largest=True).indices  # [E, k]
            keep_e = torch.arange(E, device=dev).unsqueeze(1).expand(-1, k_per_expert).reshape(-1)
            keep_c = top_c.reshape(-1)
            keep_mask[keep_e, keep_c] = True
        elif select_mode == "per_expert_0tok_wnorm":
            # LITERALLY `0` TOKENS for neuron selection! Pure frozen weight energy `||d||_2 * ||g||_2 * ||u||_2` per expert!
            w_score = torch.zeros((E, 512), dtype=torch.float32, device=dev)
            for ch in chunks_L:
                e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
                gn = ch["g_full"].float().norm(dim=-1)
                un = ch["u_full"].float().norm(dim=-1)
                dn = ch["dn_full"].float().norm(dim=1)
                w_score[e0_i:e1_i] = dn * gn * un
            top_c = torch.topk(w_score, k=k_per_expert, dim=1, largest=True).indices
            keep_e = torch.arange(E, device=dev).unsqueeze(1).expand(-1, k_per_expert).reshape(-1)
            keep_c = top_c.reshape(-1)
            keep_mask[keep_e, keep_c] = True
        else:
            raise ValueError(f"Unknown select_mode={select_mode}")
    else:
        keep_e = torch.empty(0, dtype=torch.long, device=dev)
        keep_c = torch.empty(0, dtype=torch.long, device=dev)

    G_keep = torch.empty((M_silu, D), dtype=torch.bfloat16, device=dev)
    U_keep = torch.empty((M_silu, D), dtype=torch.bfloat16, device=dev)
    D_keep = torch.empty((D, M_silu), dtype=torch.bfloat16, device=dev)
    y0_rest = torch.empty((E, D), dtype=torch.float32, device=dev)
    J_rest = torch.empty((E, D, D), dtype=torch.bfloat16, device=dev)

    for ch, gh in zip(chunks_L, stats["cache_gh"]):
        e0_i, e1_i = int(gh["e0"]), int(gh["e1"])
        gf, uf = ch["g_full"].float(), ch["u_full"].float()
        df = ch["dn_full"].float() * float(sc_L)
        if M_silu > 0:
            m_sub = (keep_e >= e0_i) & (keep_e < e1_i)
            if m_sub.any():
                sm = torch.nonzero(m_sub, as_tuple=False).squeeze(-1)
                le = keep_e[sm] - e0_i
                lc = keep_c[sm]
                G_keep[sm] = gf[le, lc].to(torch.bfloat16)
                U_keep[sm] = uf[le, lc].to(torch.bfloat16)
                D_keep[:, sm] = df[le, :, lc].T.to(torch.bfloat16)
        rm = (~keep_mask[e0_i:e1_i]).float()
        y0_rest[e0_i:e1_i] = torch.einsum("edc,ec->ed", df, rm * gh["Eh"])
        Jc = torch.bmm(df * (rm * gh["b_lin"]).unsqueeze(1), uf)
        Jc.add_(torch.bmm(df * (rm * gh["a_lin"]).unsqueeze(1), gf))
        J_rest[e0_i:e1_i] = Jc.to(torch.bfloat16)
        del gf, uf, df, Jc

    V1_f = torch.empty((D, E), dtype=torch.float32, device=dev)
    J_bar_f = torch.zeros((D, D), dtype=torch.float32, device=dev)
    for e0_i in range(0, E, 32):
        e1_i = min(e0_i + 32, E)
        Jc = J_rest[e0_i:e1_i].float()
        v1c = torch.einsum("edk,k->ed", Jc, e0)
        V1_f[:, e0_i:e1_i] = v1c.T
        J_bar_f.add_(torch.einsum("e,edk->dk", p_bar[e0_i:e1_i], Jc - torch.einsum("ed,k->edk", v1c, e0)))
        del Jc, v1c

    mu_s = mu_e @ e0
    mu_perp = mu_e - torch.outer(mu_s, e0)
    V0_f = ((y0_rest - (mu_s.unsqueeze(1) * V1_f.T + (mu_perp @ J_bar_f.T))) / rms_e.unsqueeze(1)).T
    del J_rest

    n_zero_exp = int((keep_mask.sum(dim=1) == 0).sum().item())
    return {
        "mcap": float(mcap_v),
        "e0": e0.to(torch.float32),
        "p_bar": p_bar.to(torch.float32),
        "keep_e": keep_e,
        "G_keep": G_keep,
        "U_keep": U_keep,
        "D_keep": D_keep,
        "V0": V0_f.to(torch.bfloat16),
        "V1": V1_f.to(torch.bfloat16),
        "J_bar": J_bar_f.to(torch.bfloat16),
        "cp3": None,
        "n_zero_exp": n_zero_exp,
    }


@torch.no_grad()
def eval_40L_46a(
    engine: Any,
    ops_40L: Optional[List[Dict[str, Any]]],   # None -> teacher/oracle mode using `oracle_cfg`
    T_list: List[float],
    mc_list: List[float],
    sc_list: List[float],
    zero_set: Set[int],
    vec_clamp_rms: float,
    vec_scale: float,
    probes: List[Dict[str, Any]],
    ids_p: torch.Tensor,
    am_p: torch.Tensor,
    lp_list: List[int],
    h_teacher_40: Optional[List[torch.Tensor]] = None,
    run_socratic: bool = False,
    max_new_tokens: int = 72,
) -> Dict[str, Any]:
    """Unified exact 40L evaluator supporting BOTH Teacher/Smooth Oracles (`ops_40L=None`) AND `< 2.78B` Standalone Cores (`ops_40L!=None`) + Vector Spike Clamp!"""
    dev, R, D, HC, tok = engine.device, engine.R, engine.D, engine.HC, engine.tokenizer
    Bp, Tp = int(ids_p.shape[0]), int(ids_p.shape[1])
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
    traj: Dict[str, Any] = {}

    def _apply_vec_post(co_f: torch.Tensor) -> torch.Tensor:
        if vec_clamp_rms > 0.0:
            c = vec_clamp_rms * co_f.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
            co_f = c * torch.tanh(co_f / c)
        if abs(vec_scale - 1.0) > 1e-6:
            co_f = co_f * vec_scale
        return co_f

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
        if L in zero_set:
            co = torch.zeros_like(mf)
        elif ops_40L is not None:
            p_x = router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), float(T_list[L]))
            co = _apply_vec_post(eval_silu_voronoi_op(mf.float(), p_x, ops_40L[L])).to(engine.dtype)
        else:
            Tv, mc, sc = float(T_list[L]), float(mc_list[L]), float(sc_list[L])
            if Tv < 0.0 and mc <= 0.0 and abs(sc - 1.0) < 1e-6:
                co_raw, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
                co = _apply_vec_post(co_raw.float()).to(engine.dtype)
            else:
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                co_raw = eval_chunks_mode(
                    chunks_L, mf.float(), layer.mlp.gate.weight.float().to(dev),
                    "soft" if Tv > 0.0 else "top8", abs(Tv), (mc if mc > 0.0 else None), sc,
                )
                del chunks_L
                co = _apply_vec_post(co_raw).to(engine.dtype)
        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        if h_teacher_40 is not None and L in (4, 9, 15, 19, 24, 39):
            ht, hc_f = h_teacher_40[L].to(dev).float(), hp[:18].float()
            hb_c = torch.cat([hc_f[i, 1 : lp_list[i]] for i in range(18)], dim=0)
            hb_t = torch.cat([ht[i, 1 : lp_list[i]] for i in range(18)], dim=0)
            traj[f"L{L:02d}"] = f"{float(F.cosine_similarity(hb_c, hb_t, dim=-1).mean().item()):.2f}({float(hb_c.norm().item()/hb_t.norm().clamp_min(1e-6).item()):.2f}x)"

    h_fin = engine.final_mixer(hp)
    logits = F.linear(h_fin, engine.lm_head_weight).float()
    last_logits = torch.stack([logits[i, lp_list[i]] for i in range(Bp)], dim=0).cpu()
    res: Dict[str, Any] = {"probes": score_variant_logits(last_logits, probes, tok)["summary"], "traj": traj}

    if run_socratic and ops_40L is not None:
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
                    if L in zero_set:
                        co = torch.zeros_like(mf)
                    else:
                        p_x = router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), float(T_list[L]))
                        co = _apply_vec_post(eval_silu_voronoi_op(mf.float(), p_x, ops_40L[L])).to(engine.dtype)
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
        print("[zt_iter46a SMOKE PASS] Syntax & imports verified OK!")
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)
    G_sys = torch.load(str(GSYS_44A_CACHE), map_location="cpu", weights_only=False)["G_sys"]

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

    xray_Ls = (0, 3, 4, 15, 20)
    unseen_in: Dict[int, Dict[str, torch.Tensor]] = {}
    h_teacher_40: List[torch.Tensor] = []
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
            if L in xray_Ls:
                m_r = m_in[:18].float()
                unseen_in[L] = {
                    "sink": m_r[:, 0, :].cpu(),
                    "body": torch.cat([m_r[i, 1 : lp_list[i]] for i in range(18)], dim=0).cpu(),
                    "dec": torch.stack([m_r[i, lp_list[i]] for i in range(18)], dim=0).cpu(),
                }
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            h_teacher_40.append(hp[:18].cpu())
        del hp

    # Capture clean `S8` activations on `L00..24` (`5s`!) + precompute `Soft T=0.50 Cap128` scale `sc_50` on `L00..24`!
    core_ids = get_core_bpe_ascii_ids(tok, max_id=16384)
    ids_s8, dec_s8 = build_s8_uncond_wgraph(engine.embed_tokens.weight.data, engine.lm_head_weight.data, tok, core_ids, n_seqs=128, seq_len=44, seed=461)
    m_in_s8_25: List[torch.Tensor] = []
    sc_50_25: List[float] = []
    with torch.no_grad():
        ids_dev = ids_s8.to(dev)
        ht = engine.embed_tokens(ids_dev).repeat(1, 1, HC).contiguous()
        for L in range(25):
            layer = engine.layers[L]
            m_buf = torch.empty((128, 44, D), dtype=torch.bfloat16, device="cpu")
            for i0 in range(0, 128, 32):
                i1 = i0 + 32
                bi = ids_dev[i0:i1]
                ba = torch.ones((32, 44), dtype=torch.long, device=dev)
                pe, idx_m, conv_m = engine._make_pos_and_masks(bi, ba, cache=None)
                h_b = ht[i0:i1]
                if L == 1 and engine.ple_absorber is not None:
                    h_b = h_b + engine.ple_absorber(bi, h_b, engine.embed_tokens.weight).to(engine.dtype)
                a_t, ha_t, ai_t = layer.attn_hyper_connection(h_b)
                ao_t = layer.linear_attn(a_t, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_t, pe, attention_mask=idx_m, cache=None)[0]
                hpa_t = ha_t + (ao_t.unsqueeze(-2) * ai_t.unsqueeze(-1)).flatten(-2)
                m_t, hm_t, mi_t = layer.mlp_hyper_connection(hpa_t)
                m_buf[i0:i1] = m_t.cpu()
                mf_t = m_t.reshape(-1, D)
                sh_t = F.sigmoid(layer.mlp.shared_expert_gate(mf_t)) * layer.mlp.shared_expert(mf_t)
                co_t, _ = engine.moe_nf4[L](mf_t, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
                ht[i0:i1] = hm_t + ((co_t + sh_t).view(32, 44, D).unsqueeze(-2) * mi_t.unsqueeze(-1)).flatten(-2)
            m_in_s8_25.append(m_buf)
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            rw_f = layer.mlp.gate.weight.float().to(dev)
            X_sc = m_buf.float().reshape(-1, D)[::11][:512].to(dev)
            yn = eval_true_top8_chunks(chunks_L, X_sc, rw_f).norm(dim=-1)
            ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", 0.50, 1.28, 1.0)
            sc_50_25.append(min(10.0, max(0.5, float(torch.median(yn / ys.norm(dim=-1).clamp_min(1e-6)).item()))))
            del chunks_L, X_sc, yn, ys
        del ht, ids_dev

    # =========================================================================
    # PART 1: SPARSE-FLOOR & `L25–39 = 0.000B` + `Soft T=0.50` MID-CHOIR ORACLES!
    # =========================================================================
    print("\n=== [PART 1: `L25–39 = 0.000B` + `Soft T=0.50` MID-CHOIR & SPARSE-16 ORACLES] ===", flush=True)
    z_25_39 = set(range(25, 40))
    helpful_drop_mid = {4, 5, 6, 10, 12, 16, 17, 18, 22}
    z_sparse16 = z_25_39 | helpful_drop_mid  # 24 layers = 0.000B -> ONLY 16 ACTIVE LAYERS!

    oracle_specs = [
        ("VO1_ZeroL25_39_Top8", [-1.0]*R, [0.0]*R, [1.0]*R, z_25_39, 0.0, 1.0),
        ("VO2_ZeroL25_39_SoftT050_L10_24", [-1.0]*10 + [0.50]*15 + [-1.0]*15, [0.0]*10 + [1.28]*15 + [0.0]*15, [1.0]*10 + sc_50_25[10:25] + [1.0]*15, z_25_39, 0.0, 1.0),
        ("VO3_ZeroL25_39_SoftT050_L06_24", [-1.0]*6 + [0.50]*19 + [-1.0]*15, [0.0]*6 + [1.28]*19 + [0.0]*15, [1.0]*6 + sc_50_25[6:25] + [1.0]*15, z_25_39, 0.0, 1.0),
        ("VO4_ZeroL25_39_SoftT050_L10_24_Clamp1.5", [-1.0]*10 + [0.50]*15 + [-1.0]*15, [0.0]*10 + [1.28]*15 + [0.0]*15, [1.0]*10 + sc_50_25[10:25] + [1.0]*15, z_25_39, 1.5, 0.75),
        ("VO5_Sparse16_Top8 (24/40 ZERO!)", [-1.0]*R, [0.0]*R, [1.0]*R, z_sparse16, 0.0, 1.0),
        ("VO6_Sparse16_SoftMid (24/40 ZERO!)", [-1.0]*10 + [0.50]*15 + [-1.0]*15, [0.0]*10 + [1.28]*15 + [0.0]*15, [1.0]*10 + sc_50_25[10:25] + [1.0]*15, z_sparse16, 0.0, 1.0),
    ]
    vo_res: Dict[str, Any] = {}
    for vname, Tl, mcl, scl, zset, vcl, vsc in oracle_specs:
        r = eval_40L_46a(engine, None, Tl, mcl, scl, zset, vcl, vsc, probes, ids_p, am_p, lp_list, h_teacher_40, run_socratic=False)
        ov, tv = r["probes"]["overall_reasoning"], r["probes"]["trivia_trap"]
        de, cf, cs = r["probes"]["deduction"], r["probes"]["counterfactual"], r["probes"]["code_state"]
        print(
            f"  [{vname:40s}] REAS: ch={ov['choice_acc']:.3f} t1={ov['top1_acc']:.3f} p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} "
            f"(D={de['top1_acc']:.2f} C={cf['top1_acc']:.2f} S={cs['top1_acc']:.2f}) | TRIV={tv['top1_acc']:.3f}(p={tv['mean_prob']:.3f})",
            flush=True,
        )
        vo_res[vname] = r

    # =========================================================================
    # PART 2: `ep2` GIBBERISH-STARVATION AUTOPSY vs `0`-STARVATION BALANCED PER-EXPERT `Top-k`!
    # =========================================================================
    print("\n=== [PART 2: `ep2` STARVATION AUTOPSY vs ZERO-STARVATION PER-EXPERT `Top-24` (`6,144`/L) & `0`-TOKEN WEIGHT NORM!] ===", flush=True)
    ar_seq = torch.arange(128)
    dec_idx_cpu = torch.tensor(dec_s8, dtype=torch.long)
    starve_res: Dict[str, Any] = {}
    for L in xray_Ls:
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        m_L = m_in_s8_25[L].float()
        X_bal = torch.cat([m_L.reshape(-1, D), m_L[:, 0, :].repeat(4, 1), m_L[ar_seq, dec_idx_cpu, :].repeat(4, 1)], dim=0).to(dev)
        G_L = G_sys[L].to(dev)
        ux = {k: v.to(dev) for k, v in unseen_in[L].items()}
        starve_res[f"L{L:02d}"] = {}
        print(f"  -- Layer L{L:02d} (M=6,144 = 24/expert) --", flush=True)
        for tag, Tv, mc, sc, smode in (
            ("Top8_ep2_Starved", -1.0, 0.0, 1.0, "ep2_starved"),
            ("Top8_PerExp_GH_Bal", -1.0, 0.0, 1.0, "per_expert_gh"),
            ("Top8_PerExp_0TokWt", -1.0, 0.0, 1.0, "per_expert_0tok_wnorm"),
            ("Top8_UnifGlobal_GH", -1.0, 0.0, 1.0, "uniform_gh_global"),
            ("Soft50_PerExp_GH", 0.50, 1.28, sc_50_25[L], "per_expert_gh"),
            ("Soft50_PerExp_0TokWt", 0.50, 1.28, sc_50_25[L], "per_expert_0tok_wnorm"),
        ):
            op = build_balanced_silu_voronoi_op(chunks_L, X_bal, rw_f, Tv, mc, sc, k_per_expert=24, select_mode=smode, G_out=G_L)
            row: Dict[str, Any] = {"zero_exps": op["n_zero_exp"]}
            mc_opt = mc if mc > 0.0 else None
            for sp in ("body", "dec"):
                yt = eval_true_top8_chunks(chunks_L, ux[sp], rw_f) if (Tv < 0.0 and mc_opt is None) else eval_chunks_mode(chunks_L, ux[sp], rw_f, "soft", Tv, mc_opt, sc)
                px = router_probs_any(ux[sp], rw_f, Tv)
                yp = eval_silu_voronoi_op(ux[sp], px, op)
                row[f"euc_{sp}"] = _r2(yt, yp)
                row[f"sys_{sp}"] = round(float(eval_metric_r2(yt, yp, G_L)), 4)
            print(
                f"    [{tag:21s} zeroExp={row['zero_exps']:3d}/256] EUC[B={row['euc_body'][0]:+.3f}({row['euc_body'][1]:.2f}x) D={row['euc_dec'][0]:+.3f}({row['euc_dec'][1]:.2f}x)] "
                f"| Gsys[B={row['sys_body']:+.3f} D={row['sys_dec']:+.3f}]",
                flush=True,
            )
            starve_res[f"L{L:02d}"][tag] = row
            del op
        del chunks_L, X_bal, G_L, ux
        torch.cuda.empty_cache()

    # =========================================================================
    # PART 3: `< 2.78B` STANDALONE `Full_40L` CORES (`L25–39 = 0.000B` + BALANCED PER-EXPERT `SiLU` + `Soft T=0.50` MID!)
    # =========================================================================
    print("\n=== [PART 3: `< 2.78B` STANDALONE `Full_40L` CORES (`L25–39 = 0.000B` + `0`-STARVATION PER-EXPERT `SiLU` + `Soft` MID!)] ===", flush=True)

    def _build_core_25(
        T_list: List[float],
        mc_list: List[float],
        sc_list: List[float],
        k_list: List[int],
        zero_set: Set[int],
        select_mode: str,
        coupled: bool = True,
    ) -> List[Dict[str, Any]]:
        ops: List[Dict[str, Any]] = []
        ids_dev = ids_s8.to(dev)
        h_rcm = engine.embed_tokens(ids_dev).repeat(1, 1, HC).contiguous() if coupled else None
        max_act_L = max((L for L in range(R) if L not in zero_set), default=-1)
        for L in range(R):
            if L > max_act_L:
                ops.append(_make_zero_op(D, dev))
                continue
            layer = engine.layers[L]
            rw_f = layer.mlp.gate.weight.float().to(dev)
            Tv, mc, sc, k_e = float(T_list[L]), float(mc_list[L]), float(sc_list[L]), int(k_list[L])
            if coupled and h_rcm is not None:
                m_in_r = torch.empty((128, 44, D), dtype=torch.float32, device=dev)
                hm_r_all = torch.empty((128, 44, HC * D), dtype=engine.dtype, device=dev)
                mi_r_all = torch.empty((128, 44, HC), dtype=engine.dtype, device=dev)
                sh_r_all = torch.empty((128, 44, D), dtype=engine.dtype, device=dev)
                for i0 in range(0, 128, 32):
                    i1 = i0 + 32
                    bi = ids_dev[i0:i1]
                    ba = torch.ones((32, 44), dtype=torch.long, device=dev)
                    pe, idx_m, conv_m = engine._make_pos_and_masks(bi, ba, cache=None)
                    hr = h_rcm[i0:i1]
                    if L == 1 and engine.ple_absorber is not None:
                        hr = hr + engine.ple_absorber(bi, hr, engine.embed_tokens.weight).to(engine.dtype)
                    a_r, ha_r, ai_r = layer.attn_hyper_connection(hr)
                    ao_r = layer.linear_attn(a_r, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_r, pe, attention_mask=idx_m, cache=None)[0]
                    hpa_r = ha_r + (ao_r.unsqueeze(-2) * ai_r.unsqueeze(-1)).flatten(-2)
                    m_r, hm_r, mi_r = layer.mlp_hyper_connection(hpa_r)
                    mf_r = m_r.reshape(-1, D)
                    sh_r = F.sigmoid(layer.mlp.shared_expert_gate(mf_r)) * layer.mlp.shared_expert(mf_r)
                    m_in_r[i0:i1] = m_r.float()
                    hm_r_all[i0:i1] = hm_r
                    mi_r_all[i0:i1] = mi_r
                    sh_r_all[i0:i1] = sh_r.view(32, 44, D)
                if L in zero_set:
                    ops.append(_make_zero_op(D, dev))
                    h_rcm = hm_r_all + (sh_r_all.unsqueeze(-2) * mi_r_all.unsqueeze(-1)).flatten(-2)
                    del m_in_r, hm_r_all, mi_r_all, sh_r_all
                    continue
                X_bal = torch.cat([m_in_r.reshape(-1, D), m_in_r[:, 0, :].repeat(4, 1), m_in_r[ar_seq.to(dev), dec_idx_cpu.to(dev), :].repeat(4, 1)], dim=0)
            else:
                if L in zero_set:
                    ops.append(_make_zero_op(D, dev))
                    continue
                m_L = m_in_s8_25[L].float()
                X_bal = torch.cat([m_L.reshape(-1, D), m_L[:, 0, :].repeat(4, 1), m_L[ar_seq, dec_idx_cpu, :].repeat(4, 1)], dim=0).to(dev)
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            G_L = G_sys[L].to(dev)
            op = build_balanced_silu_voronoi_op(chunks_L, X_bal, rw_f, Tv, mc, sc, k_per_expert=k_e, select_mode=select_mode, G_out=G_L)
            ops.append(op)
            del chunks_L, X_bal, G_L
            if coupled and h_rcm is not None:
                xf = m_in_r.reshape(-1, D)
                pf = router_probs_any(xf, rw_f, Tv)
                y_op = eval_silu_voronoi_op(xf, pf, op)
                h_rcm = hm_r_all + ((y_op.to(engine.dtype).view(128, 44, D) + sh_r_all).unsqueeze(-2) * mi_r_all.unsqueeze(-1)).flatten(-2)
                del m_in_r, hm_r_all, mi_r_all, sh_r_all, xf, pf, y_op
        if h_rcm is not None:
            del h_rcm
        del ids_dev
        return ops

    T_t8 = [-1.0] * R
    mc_0 = [0.0] * R
    sc_1 = [1.0] * R

    T_soft10 = [-1.0]*10 + [0.50]*15 + [-1.0]*15
    mc_soft10 = [0.0]*10 + [1.28]*15 + [0.0]*15
    sc_soft10 = [1.0]*10 + sc_50_25[10:25] + [1.0]*15

    T_soft06 = [-1.0]*6 + [0.50]*19 + [-1.0]*15
    mc_soft06 = [0.0]*6 + [1.28]*19 + [0.0]*15
    sc_soft06 = [1.0]*6 + sc_50_25[6:25] + [1.0]*15

    k_unif24 = [24]*25 + [0]*15                   # 25 * 6,144 = 153,600 switches (`2.76B` total!)
    k_early40_mid18 = [40]*6 + [18]*19 + [0]*15   # 6*10,240 + 19*4,608 = 148,992 switches (`2.74B` total!)
    k_sparse38 = [38 if L not in z_sparse16 else 0 for L in range(R)]  # 16*9,728 = 155,648 switches (`2.73B` total!)

    core_specs = [
        ("S1_Zero25_39_Top8_PerExpGH24", T_t8, mc_0, sc_1, k_unif24, z_25_39, "per_expert_gh", 0.0, 1.0),
        ("S2_Zero25_39_Top8_0TokWt24", T_t8, mc_0, sc_1, k_unif24, z_25_39, "per_expert_0tok_wnorm", 0.0, 1.0),
        ("S3_Zero25_39_Soft10_PerExpGH24", T_soft10, mc_soft10, sc_soft10, k_unif24, z_25_39, "per_expert_gh", 0.0, 1.0),
        ("S4_Zero25_39_Soft06_Early40Mid18", T_soft06, mc_soft06, sc_soft06, k_early40_mid18, z_25_39, "per_expert_gh", 0.0, 1.0),
        ("S5_Zero25_39_Soft10_PerExpGH24_Clamp1.5", T_soft10, mc_soft10, sc_soft10, k_unif24, z_25_39, "per_expert_gh", 1.5, 0.75),
        ("S6_Sparse16_Soft10_PerExpGH38", T_soft10, mc_soft10, sc_soft10, k_sparse38, z_sparse16, "per_expert_gh", 0.0, 1.0),
    ]

    core_res: Dict[str, Any] = {}
    best_key = (-1.0, -1.0, -999.0)
    best_name = ""
    for cname, Tl, mcl, scl, kl, zset, smode, vcl, vsc in core_specs:
        tc0 = time.time()
        ops = _build_core_25(Tl, mcl, scl, kl, zset, smode, coupled=True)
        r = eval_40L_46a(engine, ops, Tl, mcl, scl, zset, vcl, vsc, probes, ids_p, am_p, lp_list, h_teacher_40, run_socratic=True, max_new_tokens=72)
        ov, tv = r["probes"]["overall_reasoning"], r["probes"]["trivia_trap"]
        de, cf, cs = r["probes"]["deduction"], r["probes"]["counterfactual"], r["probes"]["code_state"]
        n_sw = sum(kl) * 256
        n_act = R - len(zset)
        est_b = 1.69 + (n_act * 5.24e6 + n_sw * 3 * D) / 1e9
        print(
            f"  [{cname:41s} {est_b:.2f}B {time.time()-tc0:4.1f}s] REAS: ch={ov['choice_acc']:.3f} t1={ov['top1_acc']:.3f} p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} "
            f"(D={de['top1_acc']:.2f} C={cf['top1_acc']:.2f} S={cs['top1_acc']:.2f}) | TRIV={tv['top1_acc']:.3f}(p={tv['mean_prob']:.3f}) | traj={r['traj']}",
            flush=True,
        )
        for sname, sd in r["socratic"].items():
            print(f"    [{cname} | {sname:12s} rep4={sd['rep4']:.2f}] -> {sd['text'][:210]!r}", flush=True)
        core_res[cname] = {"est_B": round(est_b, 3), "Full_40L": r}
        key = (float(ov["top1_acc"]), float(ov["choice_acc"]), float(ov["mean_margin"]))
        if key > best_key:
            best_key = key
            best_name = cname
            torch.save(
                {
                    "name": cname, "T_list": Tl, "mc_list": mcl, "sc_list": scl, "zero_set": sorted(zset),
                    "vec_clamp_rms": vcl, "vec_scale": vsc, "est_B": est_b,
                    "ops_40L": [{k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in op.items()} for op in ops],
                },
                str(OPS_46A_CACHE),
            )
        del ops
        torch.cuda.empty_cache()

    out_p = out_dir / "zt_iter46a_zero_L25_39_and_balanced_0token_core_breakthrough.json"
    _atomic_json_save(
        {
            "phase": "zt_iter46a_zero_L25_39_and_balanced_0token_core_breakthrough",
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "sc_50_25": [round(x, 2) for x in sc_50_25],
            "vo_res": vo_res,
            "starve_res": starve_res,
            "core_res": core_res,
            "best_name": best_name,
        },
        out_p,
    )
    print(f"\n[zt_iter46a] COMPLETE in {(time.time()-t0)/60:.2f} min (best={best_name}: t1={best_key[0]:.3f}, ch={best_key[1]:.3f}) -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
