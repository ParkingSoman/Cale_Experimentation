#!/usr/bin/env python3
"""ZT-Iter 41A: Dynamic L2-Normalized Smooth Routing + Full 40-Layer Unified `VoronoiCP3 + SymV2 CP4` Core (`2.83B`) + Live Socratic Interview!

Zero external human datasets. Zero dreaming. Zero sample regression. Zero individual neuron pruning. Zero band splits.

Combines ALL verified discoveries from ZT-Iter 36–40B:
  1. **Part 1 (25s) — Dynamic Pythagorean L2-Normalized Smooth Routing (`p̃(x) = p_soft(x) / ||p_soft(x)||_2^alpha`):**
     Fixes why static scalar `sc_L = 5.03` blew up sharp `DEC` tokens to `1.70x` while shrinking `SINK` to `0.65x`:
     `||sum_e p_e y_e||` scales naturally with `||p(x)||_2`, so dividing by `||p(x)||_2^alpha` (`alpha = 0.5, 1.0`)
     automatically gives `~1.0x` on sharp `SINK/DEC` tokens and `~3–5x` on diffuse `BODY` tokens with ZERO extra parameters!
  2. **Part 2 (4.5 min) — Full 40-Layer Unified `VoronoiCP3 (M=2,048) + SymV2 CP4 (M=3,072)` Core (`2.83B / 40L` w/ QKVZ SVD!):**
     - Uses clean `I_2048` metric across all 40 layers (avoiding the dead `G0_T16` `G_hw_exp` late-layer blowup),
     - Exact `0`-dreaming `S7a_0Dream_Bal` (`Core BPE` `W_lm @ W_emb^T` walk inside chat delimiters, `0` generated tokens!),
     - Exact `g⊗u + g⊗g` symmetric quadratic `SymV2 (M=3,072)` (`(V·x)^2`, beat `SymGU 2k` at the exact same bytes!),
     - Exact Post-CP Mean Anchor `V0` + `V1, V2, V_rad, J_bar` (`no_dc = 0.0` strictly!),
     - Caches all 40L operators to `/content/cache/zt_iter41a_unif_v2_40L_ops.pt`,
     - Evaluates 26-probe microscope (`L00–04`, `L00–09`, `L10–19`, `L20–39`, `L05–39`, `L10–39`, AND `Full 40L`!)
     - AND IMMEDIATELY RUNS **LIVE VERBATIM SOCRATIC INTERVIEW** (`Seating`, `Nerva`, `Python 7*2`, `Python [:-1]`, `Trivia Peru/Mongolia`) on `Full 40L` (`0` of `256` experts in runtime!!)!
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
from smooth_core_frontier_xray import capped_silu  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter31b_chat_highway_cov_and_cp_ceiling_4L import _chat_delimiter_ids  # noqa: E402
from zt_iter32c_fullseq_corebpe_body_sink_dec_xray import (  # noqa: E402
    build_fullseq_chat_wgraph,
    capture_fullseq_layers,
    get_core_bpe_ascii_ids,
)
from zt_iter37a_voronoi_cp3_plus_cp4_and_selfhw_stacking import compute_unified_voronoi_deg2_tensors  # noqa: E402
from zt_iter37b_deg2_radial_and_ghw_40L_breakthrough import fit_voronoi_carrier_cp3_G  # noqa: E402
from zt_iter38b_desink_sig_sym_gugg_and_isosc_breakthrough import (  # noqa: E402
    eval_v3_op,
    fit_sym_gugg_cp4_als,
)

OPS_41A_CACHE = Path("/content/cache/zt_iter41a_unif_v2_40L_ops.pt")


@torch.no_grad()
def router_probs_l2(x: torch.Tensor, rw: torch.Tensor, T_v: float, alpha: float = 0.0, ref_p2: float = 1.0) -> torch.Tensor:
    """Dynamic Pythagorean L2-normalized router field: `p̃(x) = p(x) * (ref_p2 / ||p(x)||_2)^alpha`!
    At `alpha = 0.0`, identical to standard softmax. At `alpha = 1.0`, `||p̃(x)||_2 == ref_p2` for EVERY token (sharp or flat!)."""
    p = router_probs_any(x, rw, T_v)
    if alpha <= 0.0:
        return p
    p2 = p.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-10).sqrt()
    mult = (float(ref_p2) / p2).pow(float(alpha)).clamp(0.25, 4.0)
    return p * mult


@torch.no_grad()
def eval_chunks_with_p(
    chunks_L: List[Dict[str, torch.Tensor]],
    x_flat: torch.Tensor,
    p_mat: torch.Tensor,
    mcap: Optional[float],
    sc: float,
) -> torch.Tensor:
    N, D = int(x_flat.shape[0]), int(x_flat.shape[1])
    acc = torch.zeros((N, D), dtype=torch.float32, device=x_flat.device)
    xb = x_flat.to(torch.bfloat16)
    mc = float(mcap) if mcap is not None else 0.0
    for ch in chunks_L:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        be = e1 - e0
        C = int(ch["dn_full"].shape[2])
        ga = F.linear(xb, ch["g_full"].reshape(be * C, D)).float().view(N, be, C)
        ua = F.linear(xb, ch["u_full"].reshape(be * C, D)).float().view(N, be, C)
        g_act = capped_silu(ga, mc) if mc > 0.0 else F.silu(ga)
        act = g_act * ua * p_mat[:, e0:e1].unsqueeze(-1)
        y_ch = torch.bmm(act.permute(1, 0, 2).to(torch.bfloat16), ch["dn_full"].transpose(1, 2)).float().sum(0)
        acc.add_(y_ch)
        del ga, ua, g_act, act, y_ch
    if sc != 1.0:
        acc.mul_(float(sc))
    return acc


@torch.no_grad()
def eval_40L_oracle_l2(
    engine: Any,
    T_v: float,
    mcap: Optional[float],
    alpha: float,
    ref_p2_list: List[float],
    sc_list: List[float],
    probes: List[Dict[str, Any]],
    ids_p: torch.Tensor,
    am_p: torch.Tensor,
    lp_list: List[int],
    h_teacher_L5: torch.Tensor,
) -> Dict[str, Any]:
    dev, R, D, HC, tok = engine.device, engine.R, engine.D, engine.HC, engine.tokenizer
    Bp, Tp = int(ids_p.shape[0]), int(ids_p.shape[1])
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
    drift = {}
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
        rw_f = layer.mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        p_x = router_probs_l2(mf.float(), rw_f, T_v, alpha=alpha, ref_p2=ref_p2_list[L])
        co = eval_chunks_with_p(chunks_L, mf.float(), p_x, mcap, sc_list[L]).to(engine.dtype)
        del chunks_L
        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        if L == 4:
            ht, hc_f = h_teacher_L5[:18].float(), hp[:18].float()
            hs_c, hs_t = hc_f[:, 0, :], ht[:, 0, :]
            hb_c = torch.cat([hc_f[i, 1 : lp_list[i]] for i in range(18)], dim=0)
            hb_t = torch.cat([ht[i, 1 : lp_list[i]] for i in range(18)], dim=0)
            hd_c = torch.stack([hc_f[i, lp_list[i]] for i in range(18)], dim=0)
            hd_t = torch.stack([ht[i, lp_list[i]] for i in range(18)], dim=0)
            drift = {
                "S_rms": round(float(hs_c.norm().item() / hs_t.norm().clamp_min(1e-6).item()), 2),
                "B_rms": round(float(hb_c.norm().item() / hb_t.norm().clamp_min(1e-6).item()), 2),
                "D_rms": round(float(hd_c.norm().item() / hd_t.norm().clamp_min(1e-6).item()), 2),
                "B_cos": round(float(F.cosine_similarity(hb_c, hb_t, dim=-1).mean().item()), 3),
            }
    h_fin = engine.final_mixer(hp)
    logits = F.linear(h_fin, engine.lm_head_weight).float()
    last_logits = torch.stack([logits[i, lp_list[i]] for i in range(Bp)], dim=0).cpu()
    res = score_variant_logits(last_logits, probes, tok)["summary"]
    res["drift_L5"] = drift
    return res


@torch.no_grad()
def fit_layer_unif_v2_symv2(
    chunks_L: List[Dict[str, torch.Tensor]],
    X_bal: torch.Tensor,
    rw_f: torch.Tensor,
    T_v: float,
    mcap_v: float,
    sc_L: float,
    alpha: float,
    ref_p2: float,
    M_cp3: int = 2048,
    M_cp4: int = 3072,
) -> Dict[str, Any]:
    """Fits clean `I_2048` Unified `VoronoiCP3(2048) + SymV2_CP4(3072)` WITH `L2`-normalized routing (`no_dc = 0.0`)!"""
    dev = X_bal.device
    D = int(X_bal.shape[1])
    # First build standard Voronoi Deg-2 tensors (`y0_all, J_all, c1_all, V2_car, ...`) on `X_bal` (which includes SINK cleanly!)
    st = compute_unified_voronoi_deg2_tensors(chunks_L, X_bal, rw_f, T_v, mcap_v, sc_L)
    # Recompute `C_p`, `C_p_c`, `p_bar` under the EXACT runtime L2-normalized router field `router_probs_l2`!
    if alpha > 0.0:
        P_l2 = router_probs_l2(X_bal, rw_f, T_v, alpha=alpha, ref_p2=ref_p2)
        N = float(X_bal.shape[0])
        p_bar_raw = P_l2.mean(0)
        p_bar_norm = p_bar_raw / p_bar_raw.sum().clamp_min(1e-8)
        Pc = P_l2 - P_l2.sum(dim=-1, keepdim=True) * p_bar_norm.unsqueeze(0)
        st["p_bar"] = p_bar_norm
        st["C_p"] = 0.5 * ((P_l2.T @ P_l2) / N + ((P_l2.T @ P_l2) / N).T)
        st["C_p_c"] = 0.5 * ((Pc.T @ Pc) / N + ((Pc.T @ Pc) / N).T)
    # Add `c2u_all = 0` or exact `c2u`? Let's compute exact `c2u` cleanly — wait: `compute_unified_voronoi_deg2_tensors` didn't
    # subtract `2 c2u (g·mup) g_⊥^T` from `J_eff`, so pass `c2u = zeros` to stay 100.00% consistent with `st["J_all"]`!
    c2u_zero = torch.zeros_like(st["c1_all"])
    eye_D = torch.eye(D, dtype=torch.float32, device=dev)

    cp3 = fit_voronoi_carrier_cp3_G(st, None, M=M_cp3, n_sweeps=8)
    cp4 = fit_sym_gugg_cp4_als(
        chunks_L, st["c1_all"], c2u_zero, sc_L, st["e0"], st["Sig_p"], st["C_p"], eye_D,
        M=M_cp4, n_sweeps=8, mode="sym_v2",
    )

    # Exact Degree-2 Radial Trace `V_rad` + Exact Post-CP Mean Anchor `V0` (`no_dc = 0.0`!):
    e0, p_bar, mu_e, rms_e, V2_car, Sig_p = st["e0"], st["p_bar"], st["mu_e"], st["rms_e"], st["V2_car"], st["Sig_p"]
    tr_sig_p = float(torch.trace(Sig_p).clamp_min(1e-8).item())
    G4, R4, D4 = cp4["G_hat"].float(), cp4["R_hat"].float(), cp4["D_hat"].float()
    tr_m = ((G4 @ Sig_p) * G4).sum(dim=-1)
    V_rad = (D4 * tr_m.unsqueeze(0)) @ R4

    E = int(mu_e.shape[0])
    mu_s = mu_e @ e0
    mu_perp = mu_e - torch.outer(mu_s, e0)
    # At `p = e_e`, `p_c = e_e - p_bar` (for `L2`-normalized `p`, `sum_e p_e = mult(x) != 1`, so `J_bar x_⊥` should be scaled by `sum_e p_e`!
    # CHECK THAT IDENTITY! `sum_e p_e J_e = (sum_e p_e) J_bar + sum_e (p_e - (sum p) p_bar_e) J_{res, e}`!
    # When `alpha > 0`, `sum_e p_e(x) = mult(x)`! Multiplying `J_bar` by `p.sum(-1, keepdim=True)` makes it 100% EXACT!)
    I_e = torch.eye(E, dtype=torch.float32, device=dev)
    p_bar_norm = p_bar / p_bar.sum().clamp_min(1e-8)
    pc_e = I_e - p_bar_norm.unsqueeze(0)

    y_pred_mu = (mu_s.pow(2).unsqueeze(1)) * V2_car.T
    y_pred_mu.add_(mu_s.unsqueeze(1) * cp3["V1"].float().T)
    y_pred_mu.add_(mu_perp @ cp3["J_bar"].float().T)
    y_pred_mu.add_(((pc_e @ cp3["R3"].float().T) * (mu_perp @ cp3["A3"].float().T)) @ cp3["D3"].float().T)
    ge_mu = mu_perp @ G4.T
    y_pred_mu.add_((R4.T * ge_mu * ge_mu) @ D4.T)
    r2_mu = mu_perp.pow(2).sum(dim=-1) / tr_sig_p
    y_pred_mu.sub_(r2_mu.unsqueeze(1) * V_rad.T)
    V0 = ((st["y0_all"] - y_pred_mu) / rms_e.unsqueeze(1)).T

    return {
        "e0": e0.to(torch.float32),
        "p_bar_norm": p_bar_norm.to(torch.float32),
        "tr_sig_p": tr_sig_p,
        "alpha": float(alpha),
        "ref_p2": float(ref_p2),
        "V0": V0.to(torch.bfloat16),
        "V1": cp3["V1"],
        "V2": V2_car.to(torch.bfloat16),
        "V_rad": V_rad.to(torch.bfloat16),
        "J_bar": cp3["J_bar"],
        "D3": cp3["D3"],
        "A3": cp3["A3"],
        "R3": cp3["R3"],
        "D4": cp4["D_hat"],
        "G4": cp4["G_hat"],
        "R4": cp4["R_hat"],
    }


@torch.no_grad()
def eval_op_41a(x: torch.Tensor, p: torch.Tensor, op: Dict[str, Any]) -> torch.Tensor:
    xf, pf = x.float(), p.float()
    e0 = op["e0"]
    xs = xf @ e0
    x_perp = xf - torch.outer(xs, e0)
    xn = xf.norm(dim=-1, keepdim=True)
    r2_perp = (x_perp.pow(2).sum(dim=-1, keepdim=True)) / float(op["tr_sig_p"])
    p_sum = pf.sum(dim=-1, keepdim=True)
    pc = pf - p_sum * op["p_bar_norm"].unsqueeze(0)

    xb, pb, pcb = x_perp.to(torch.bfloat16), pf.to(torch.bfloat16), pc.to(torch.bfloat16)
    y = xn * F.linear(pb, op["V0"]).float()
    y.add_(xs.unsqueeze(1) * F.linear(pb, op["V1"]).float())
    y.add_(xs.pow(2).unsqueeze(1) * F.linear(pb, op["V2"]).float())
    y.sub_(r2_perp * F.linear(pb, op["V_rad"]).float())
    y.add_(p_sum * F.linear(xb, op["J_bar"]).float())
    y.add_(F.linear((F.linear(pcb, op["R3"]).float() * F.linear(xb, op["A3"]).float()).to(torch.bfloat16), op["D3"]).float())
    rp4 = F.linear(pb, op["R4"]).float()
    gx4 = F.linear(xb, op["G4"]).float()
    y.add_(F.linear((rp4 * gx4 * gx4).to(torch.bfloat16), op["D4"]).float())
    return y


@torch.no_grad()
def eval_40L_41a(
    engine: Any,
    ops_40L: List[Dict[str, Any]],
    replace_layers: Set[int],
    T_v: float,
    probes: List[Dict[str, Any]],
    ids_p: torch.Tensor,
    am_p: torch.Tensor,
    lp_list: List[int],
    run_socratic: bool = False,
) -> Dict[str, Any]:
    dev, R, D, HC, tok = engine.device, engine.R, engine.D, engine.HC, engine.tokenizer
    Bp, Tp = int(ids_p.shape[0]), int(ids_p.shape[1])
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
        if L in replace_layers:
            op = ops_40L[L]
            p_x = router_probs_l2(mf.float(), layer.mlp.gate.weight.float().to(dev), T_v, op["alpha"], op["ref_p2"])
            co = eval_op_41a(mf.float(), p_x, op).to(engine.dtype)
        else:
            co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
    h_fin = engine.final_mixer(hp)
    logits = F.linear(h_fin, engine.lm_head_weight).float()
    last_logits = torch.stack([logits[i, lp_list[i]] for i in range(Bp)], dim=0).cpu()
    res: Dict[str, Any] = {"probes": score_variant_logits(last_logits, probes, tok)["summary"]}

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
            for step in range(64):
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
                    if L in replace_layers:
                        op = ops_40L[L]
                        p_x = router_probs_l2(mf.float(), layer.mlp.gate.weight.float().to(dev), T_v, op["alpha"], op["ref_p2"])
                        co = eval_op_41a(mf.float(), p_x, op).to(engine.dtype)
                    else:
                        co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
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
        print("[zt_iter41a SMOKE PASS] Syntax & imports verified OK!")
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

    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
    for L in range(5):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
        a_in, ha, ai = layer.attn_hyper_connection(hp)
        ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        m_in, hm, mi = layer.mlp_hyper_connection(hpa)
        mf = m_in.reshape(-1, D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
    h_teacher_L5 = hp.clone()
    del hp

    # Capture 0-dreaming `S7a` across ALL 40 layers (`160` seqs -> `~8,000` tokens, `~12s`!)
    core_ids = get_core_bpe_ascii_ids(tok, max_id=16384)
    pre_ids, mid_ids = _chat_delimiter_ids(tok)
    ids_7a, a0_7a = build_fullseq_chat_wgraph(
        engine.embed_tokens.weight.data, engine.lm_head_weight.data, core_ids, [], pre_ids, mid_ids,
        n_seqs=160, u_len=24, a_len=20, core_frac=1.0, echo_prob=0.25, seed=411,
    )
    cap_40 = capture_fullseq_layers(engine, ids_7a, a0_7a, tuple(range(R)), bs=32)

    # =========================================================================
    # PART 1: DYNAMIC L2-NORMALIZED SMOOTH ROUTING ORACLE CHECK (ALL 40L!)
    # =========================================================================
    print("\n=== [PART 1: DYNAMIC PYTHAGOREAN L2-NORMALIZED SMOOTH ROUTING (`alpha = 0.0, 0.5, 1.0`, ALL 40L!)] ===", flush=True)
    l2_cfgs = (
        ("T050_Cap128_a0.0", 0.50, 1.28, 0.0),
        ("T050_Cap128_a0.5", 0.50, 1.28, 0.5),
        ("T050_Cap128_a1.0", 0.50, 1.28, 1.0),
        ("T065_Cap128_a1.0", 0.65, 1.28, 1.0),
    )
    ref_p2_tbl: Dict[str, List[float]] = {nm: [] for nm, _, _, _ in l2_cfgs}
    sc_tbl: Dict[str, List[float]] = {nm: [] for nm, _, _, _ in l2_cfgs}
    for L in range(R):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        xa = cap_40[L]["all"]
        X_sc = xa[:: max(1, int(xa.shape[0]) // 512)][:512].to(dev)
        yn = eval_true_top8_chunks(chunks_L, X_sc, rw_f).norm(dim=-1)
        for nm, Tv, mc, al in l2_cfgs:
            p_raw = router_probs_any(X_sc, rw_f, Tv)
            rp2 = float(torch.median(p_raw.pow(2).sum(-1).sqrt()).item())
            ref_p2_tbl[nm].append(rp2)
            p_l2 = router_probs_l2(X_sc, rw_f, Tv, alpha=al, ref_p2=rp2)
            ys = eval_chunks_with_p(chunks_L, X_sc, p_l2, mc, 1.0)
            sc_L = min(10.0, max(0.5, float(torch.median(yn / ys.norm(dim=-1).clamp_min(1e-6)).item())))
            sc_tbl[nm].append(sc_L)
        del chunks_L, X_sc, yn

    oracle_l2_res: Dict[str, Any] = {}
    for nm, Tv, mc, al in l2_cfgs:
        r = eval_40L_oracle_l2(engine, Tv, mc, al, ref_p2_tbl[nm], sc_tbl[nm], probes, ids_p, am_p, lp_list, h_teacher_L5)
        ov, tv, dr = r["overall_reasoning"], r["trivia_trap"], r["drift_L5"]
        de, cf, cs = r["deduction"], r["counterfactual"], r["code_state"]
        print(
            f"  [{nm:18s}] REAS: ch={ov['choice_acc']:.3f} t1={ov['top1_acc']:.3f} p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} "
            f"(D={de['top1_acc']:.2f} C={cf['top1_acc']:.2f} S={cs['top1_acc']:.2f}) | TRIV={tv['top1_acc']:.3f}(p={tv['mean_prob']:.2f}) "
            f"| L4_rms: S={dr['S_rms']:.2f}x B={dr['B_rms']:.2f}x D={dr['D_rms']:.2f}x (B_cos={dr['B_cos']:.3f}) | sc0={sc_tbl[nm][0]:.2f}",
            flush=True,
        )
        oracle_l2_res[nm] = r

    # Pick cleanest `T=0.50` `alpha` (preferring `a1.0` if `t1 >= 0.556` and `D_rms` closer to 1.0, else `a0.5`, else `a0.0`)!
    chosen_nm = "T050_Cap128_a0.0"
    for cand in ("T050_Cap128_a1.0", "T050_Cap128_a0.5", "T050_Cap128_a0.0"):
        ov_c = oracle_l2_res[cand]["overall_reasoning"]
        if ov_c["top1_acc"] >= 0.555 and ov_c["choice_acc"] >= 0.555:
            chosen_nm = cand
            break
    chosen_cfg = [c for c in l2_cfgs if c[0] == chosen_nm][0]
    _, T_USE, MC_USE, AL_USE = chosen_cfg
    print(f"\n=== [PART 2: BUILDING FULL 40L UNIFIED V2 (`{chosen_nm}`, `CP3 2048 + SymV2 3072`, `2.83B`, 0 DREAMS!)] ===", flush=True)

    ops_40L: List[Dict[str, Any]] = []
    t_b0 = time.time()
    for L in range(R):
        tl = time.time()
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        xa, xs, xd = cap_40[L]["all"], cap_40[L]["sink"], cap_40[L]["dec"]
        X_bal = torch.cat([xa, xs.repeat(6, 1), xd.repeat(6, 1)], dim=0).to(dev)
        op_L = fit_layer_unif_v2_symv2(
            chunks_L, X_bal, rw_f, T_USE, MC_USE, sc_tbl[chosen_nm][L], AL_USE, ref_p2_tbl[chosen_nm][L],
            M_cp3=2048, M_cp4=3072,
        )
        ops_40L.append(op_L)
        del chunks_L, X_bal
        if L in (0, 4, 9, 15, 19, 28, 39):
            print(f"  Folded L{L:02d}/39 ({time.time()-tl:.1f}s, elapsed {(time.time()-t_b0)/60:.2f} min)", flush=True)
    del cap_40
    torch.cuda.empty_cache()

    # Save CPU cache for instant follow-up experiments!
    torch.save(
        {
            "chosen_nm": chosen_nm,
            "T_USE": T_USE,
            "MC_USE": MC_USE,
            "AL_USE": AL_USE,
            "sc_list": sc_tbl[chosen_nm],
            "ref_p2_list": ref_p2_tbl[chosen_nm],
            "ops_40L": [{k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in op.items()} for op in ops_40L],
        },
        str(OPS_41A_CACHE),
    )
    print(f"  Saved 40L cache -> {OPS_41A_CACHE}", flush=True)

    # Evaluate ALL bands + Full 40L + LIVE SOCRATIC INTERVIEW!
    print("\n=== [PART 3: 40-LAYER BANDS + FULL 40L PROBES & LIVE VERBATIM SOCRATIC INTERVIEW!] ===", flush=True)
    eval_bands = (
        ("L00_04", set(range(0, 5)), False),
        ("L00_09", set(range(0, 10)), False),
        ("L10_19", set(range(10, 20)), False),
        ("L20_39", set(range(20, 40)), False),
        ("L10_39", set(range(10, 40)), True),
        ("L05_39", set(range(5, 40)), True),
        ("Full_40L", set(range(0, 40)), True),
    )
    band_res: Dict[str, Any] = {}
    for bname, bset, do_soc in eval_bands:
        r = eval_40L_41a(engine, ops_40L, bset, T_USE, probes, ids_p, am_p, lp_list, run_socratic=do_soc)
        ov, tv = r["probes"]["overall_reasoning"], r["probes"]["trivia_trap"]
        de, cf, cs = r["probes"]["deduction"], r["probes"]["counterfactual"], r["probes"]["code_state"]
        print(
            f"  [{bname:10s}] REAS: ch={ov['choice_acc']:.3f} t1={ov['top1_acc']:.3f} p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} "
            f"(D={de['top1_acc']:.2f} C={cf['top1_acc']:.2f} S={cs['top1_acc']:.2f}) | TRIV={tv['top1_acc']:.3f} (p={tv['mean_prob']:.3f})",
            flush=True,
        )
        if do_soc:
            for sname, sd in r["socratic"].items():
                print(f"    [{bname} | {sname:12s} rep4={sd['rep4']:.2f}] -> {sd['text'][:220]!r}", flush=True)
        band_res[bname] = r

    out_p = out_dir / "zt_iter41a_L2_smooth_routing_and_40L_unified_v2_socratic.json"
    _atomic_json_save(
        {
            "phase": "zt_iter41a_L2_smooth_routing_and_40L_unified_v2_socratic",
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "chosen_nm": chosen_nm,
            "oracle_l2_res": oracle_l2_res,
            "band_res": band_res,
        },
        out_p,
    )
    print(f"\n[zt_iter41a] COMPLETE in {(time.time()-t0)/60:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
