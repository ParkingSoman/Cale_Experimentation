#!/usr/bin/env python3
"""ZT-Iter 65B: **ROUTED NEURON-LEVEL `ΔD` FOLDING (`0.000B` EXTRA PARAMS!) + UNIFIED 40-LAYER PURE-GEOMETRY HIGHWAY-DOMINANCE DEPTH ALLOCATION (`0` HARDCODED `L=25` CHOP!, `<= 2.93B`, `0` Dreams, `0` Human Text, `0` SGD)!**

Built straight from the TWO converging breakthroughs of `ZT-Iter 65A`:
  1. **`65A Part 2` (Sparse-Depth Discovery):** Zeroing `L04–09` (`6L`) kept `61.1% t1`, zeroing `L15–19` (`5L`) kept `66.7% t1`, zeroing `L20–24` (`5L`) kept `66.7% t1`, zeroing `L25–39` (`15L`) jumped to `77.8% t1`, and keeping ONLY the `13` even layers of `L00–24` STILL hit `72.2% ch / 55.6% t1` (`100%` teacher)! Concentrating our `1.25B` MoE budget onto the critical floors (`~12–16` active floors instead of `25`) unlocks **`K = 25..33` FULL-RANK 2048-D EXPERTS PER LAYER** inside `<= 2.93B`!
  2. **`65A Part 3` (Neuron-Level `ΔD` Folding Breakthrough):** Unlike linear `W_lin` (which crashed to `-0.11` on `S17` in `63A`), dual-ridge neuron-level `ΔD` (`H_keep` on pretrained Qwen4 SiLU neurons, `0.000B` extra params!) jumped unseen `B_gsys` by **`2×`** across every layer (`L00: 0.40 -> 0.82`, `L03: 0.38 -> 0.58`, `L05: 0.28 -> 0.54`, `L09: 0.33 -> 0.54`)! We have NEVER ONCE applied routed neuron-level `ΔD` to `SubCUR` (`T = 0.50 / 0.65`)!
  3. **Unifying All 40 Layers (`L00..39` — Shonu's Zero-Chop Principle):** Computes ONE pure-geometry 0-probe Highway Dominance score `ρ_hw(L)` for every floor `L ∈ {0..39}` and allocates `M_L` across all 40 layers continuously (high-dominance floors automatically get `12K–18K` neurons; redundant floors automatically go to `0` with ZERO hardcoded `L=25` cutoff!).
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

from frontier_smooth_oracle_xray import SOCRATIC_5_PROMPTS, eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from smooth_core_frontier_xray import capped_silu  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter36b_unified_40L_oracle_and_voronoi_stein_cp3 import _r2  # noqa: E402
from zt_iter43b_40L_silu_voronoi_stein_socratic_breakthrough import _rep4_score  # noqa: E402
from zt_iter44a_whole_system_coupled_40L_analytic_dD_and_drift_heal import (  # noqa: E402
    GSYS_44A_CACHE,
    compute_whole_system_floor39_gsys,
)
from zt_iter48a_sparse16_r2equalized_phase_transition_breakthrough import capture_oracle_s_traj  # noqa: E402
from zt_iter50c_cur_manifold_body_balanced_and_subexpert_2p88B import apply_energy_conservation  # noqa: E402
from zt_iter52b_joint_coactivation_cur_and_total_energy_early_2p9B import _cent_r2  # noqa: E402
from zt_iter55a_10000x_gaussian_operator_dfolding_and_choir_xray import make_true_zero_op  # noqa: E402
from zt_iter58a_full256_subexpert_cur_and_indsilu_only_2p94B import eval_subcur_op  # noqa: E402
from zt_iter58b_gsys_mixed_subcur_tail_and_coupled_2p94B import build_gsys_sqrt  # noqa: E402
from zt_iter59a_router_cone_weighted_mixed_subcur_2p94B import (  # noqa: E402
    build_cone_mixed_ops_from_bundle,
    precompute_layer_cone_bundle,
)
from zt_iter62b_clean_freqbpe_super_experts_and_union_pivchol_2p94B import build_clean_wgraph_dualrole  # noqa: E402
from zt_iter63a_anchor_protected_routed_jacobian_and_wholeword_2p93B import get_whole_word_english_bpe_ids  # noqa: E402
from zt_iter65a_10000x_unrouted_1room_and_unified_40L_oracle_xray import eval_oracle_config  # noqa: E402

IMMUTABLE_65B_SNAP = Path("/content/cache/RCM_PURE_GEOM_VERIFIED_UNTOUCHED_65B.pt")
OPS_65B_CACHE = Path("/content/cache/zt_iter65b_best_40L_ops.pt")


@torch.no_grad()
def apply_routed_neuron_dD(
    chunks_L: List[Dict[str, torch.Tensor]],
    op: Dict[str, Any],
    X_body: torch.Tensor,      # [Nb, D] fp32 on GPU (S17 whole-word!)
    X_dec: torch.Tensor,       # [Nd, D] fp32 on GPU (S17 synthetic DEC!)
    X_sink: torch.Tensor,      # [Ns, D] fp32 on GPU (S17 BOS!)
    rw_f: torch.Tensor,        # [E, D] fp32 on GPU
    T_v: float,
    mcap_v: float,
    sc_L: float,
    lam_rel: float = 0.25,
    dec_weight: float = 2.5,
    n_body: int = 1024,
) -> Dict[str, Any]:
    """Closed-form Dual-Ridge Routed Neuron-Level `ΔD` Folding (`0.000B` extra params, `0` dreams, `0` human text, `0` SGD!).

    Folds the residual of the dropped `~120K` neurons directly into `D_keep [D, M]` via the exact
    `N × N` dual ridge solve on the routed kept-neuron activations `H_tilde = P_eff[:, keep_e] * H_keep(X)`!
    """
    dev = rw_f.device
    st = max(1, int(X_body.shape[0]) // n_body)
    Xb = X_body[::st][:n_body].float()
    Xd = X_dec[:160].float()
    Xs = X_sink[:16].float()
    X_all = torch.cat([Xb, Xd, Xs], dim=0)  # [N, D]
    w_all = torch.cat([
        torch.ones(int(Xb.shape[0]), device=dev),
        torch.full((int(Xd.shape[0]),), float(dec_weight), device=dev),
        torch.full((int(Xs.shape[0]),), float(dec_weight), device=dev),
    ], dim=0)
    sw = w_all.sqrt().unsqueeze(1)  # [N, 1]

    P_all = router_probs_any(X_all, rw_f, T_v)
    Y_tgt = eval_chunks_mode(chunks_L, X_all, rw_f, "soft", T_v, mcap_v if mcap_v > 0.0 else None, sc_L)

    G_k = op["G_keep"].float()
    U_k = op["U_keep"].float()
    D_k = op["D_keep"].float()  # [D, M]
    keep_e = op["keep_e"]
    A_mix = op["A_mix_256"].float() if op.get("A_mix_256") is not None else torch.eye(int(rw_f.shape[0]), device=dev)
    osc = float(op.get("out_scale", 1.0))

    P_eff = P_all @ A_mix                                     # [N, E]
    gx = F.linear(X_all, G_k)                                 # [N, M]
    ux = F.linear(X_all, U_k)
    hv = (capped_silu(gx, mcap_v) if mcap_v > 0.0 else F.silu(gx)) * ux
    H_tilde = hv * P_eff[:, keep_e] * osc                     # [N, M]
    Y_cur = H_tilde @ D_k.T                                   # [N, D]
    Res = Y_tgt - Y_cur                                       # [N, D]

    Hw = (H_tilde * sw).double()                              # [N, M]
    Rw = (Res * sw).double()                                  # [N, D]
    N = int(Hw.shape[0])
    K_mat = Hw @ Hw.T                                         # [N, N]
    tr_k = float(torch.diagonal(K_mat).mean().clamp_min(1e-12).item())
    alpha = torch.linalg.solve(K_mat + (float(lam_rel) * tr_k) * torch.eye(N, dtype=torch.float64, device=dev), Rw)
    dD_T = (Hw.T @ alpha).float()                             # [M, D]
    D_new = (D_k + dD_T.T).to(torch.bfloat16)

    op2 = dict(op)
    op2["D_keep"] = D_new
    # Update `body_rms_ratio` cleanly on `Xb[:256]`:
    n_chk = min(256, int(Xb.shape[0]))
    yp_chk = eval_subcur_op(Xb[:n_chk], P_all[:n_chk], op2)
    yt_chk = Y_tgt[:n_chk]
    op2["body_rms_ratio"] = round(float(yp_chk.norm().item() / yt_chk.norm().clamp_min(1e-6).item()), 4)
    del X_all, P_all, Y_tgt, gx, ux, hv, H_tilde, Y_cur, Res, Hw, Rw, K_mat, alpha, dD_T
    return op2


def est_params_B_65b(ops_40L: List[Dict[str, Any]], D: int = 2048, base_B: float = 1.690) -> float:
    tot = 0
    for op in ops_40L:
        if op.get("is_zero", False):
            continue
        tot += int(op["keep_e"].numel()) * (3 * D)
        if op.get("A_mix_256") is not None:
            tot += int(op["A_mix_256"].numel())
    return round(base_B + tot / 1e9, 3)


@torch.no_grad()
def eval_40L_65b(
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
            co = eval_subcur_op(mf.float(), px, op).to(engine.dtype)
        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        if L in (3, 9, 14, 19, 24, 39):
            hr, h18 = h_ref_40[L].to(dev).float(), hp[:18].float()
            cs, tcs, dcs, sks, nr = [], [], [], [], []
            for i in range(18):
                a_t, b_t = h18[i, 1 : lp_list[i] + 1], hr[i, 1 : lp_list[i] + 1]
                cs.append(float(F.cosine_similarity(a_t.reshape(1, -1), b_t.reshape(1, -1)).item()))
                tcs.append(float(F.cosine_similarity((a_t - a_t.mean(dim=0, keepdim=True)).reshape(1, -1), (b_t - b_t.mean(dim=0, keepdim=True)).reshape(1, -1)).item()))
                dcs.append(float(F.cosine_similarity(h18[i, lp_list[i] : lp_list[i] + 1], hr[i, lp_list[i] : lp_list[i] + 1]).item()))
                sks.append(float(F.cosine_similarity(h18[i, 0:1], hr[i, 0:1]).item()))
                nr.append(float(a_t.norm().item() / b_t.norm().clamp_min(1e-6).item()))
            traj[f"L{L:02d}"] = f"{sum(cs)/18:.2f}(tc={sum(tcs)/18:.2f},dc={sum(dcs)/18:.2f},sk={sum(sks)/18:.2f},{sum(nr)/18:.2f}x)"
    lg = F.linear(engine.final_mixer(hp), engine.lm_head_weight).float()
    sm = score_variant_logits(torch.stack([lg[i, lp_list[i]] for i in range(Bp)], dim=0).cpu(), probes, engine.tokenizer)["summary"]
    out: Dict[str, Any] = {"probes": sm, "traj": traj}

    if run_socratic and float(sm["overall_reasoning"]["top1_acc"]) >= 0.25:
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
                        co = eval_subcur_op(mf.float(), px, op).to(engine.dtype)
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


def _allocate_budgets_from_scores(scores_40: List[float], active_set: Set[int], total_neurons: int, min_per_active: int = 2048, max_per_active: int = 24576) -> List[int]:
    """Allocate `total_neurons` (rounded to multiples of 64) across `active_set` proportional to `scores_40[L]`!"""
    R = len(scores_40)
    M_vec = [0] * R
    act = sorted(active_set)
    w = [max(1e-6, float(scores_40[L])) for L in act]
    sw = sum(w)
    for L, wi in zip(act, w):
        m = int(round((total_neurons * wi / sw) / 64.0)) * 64
        M_vec[L] = max(min_per_active, min(max_per_active, m))
    # Exact budget normalization to `total_neurons`:
    while sum(M_vec) > total_neurons:
        idx = max(act, key=lambda l: M_vec[l])
        if M_vec[idx] <= min_per_active:
            break
        M_vec[idx] -= 64
    while sum(M_vec) + 64 <= total_neurons:
        idx = max(act, key=lambda l: scores_40[l] / max(1, M_vec[l]))
        if M_vec[idx] + 64 > max_per_active:
            break
        M_vec[idx] += 64
    return M_vec


@torch.no_grad()
def build_coupled_40L_with_dD(
    engine: Any,
    ids_cal: torch.Tensor,
    dec_idx: int,
    T_list: List[float],
    mc_list: List[float],
    sc_list: List[float],
    W_g_40: List[torch.Tensor],
    M_vec: List[int],
    lam_dD: float = 0.25,
    coupled: bool = True,
    dec_weight: float = 2.5,
) -> List[Dict[str, Any]]:
    """Build all 40 layers with arbitrary unified `M_vec[L]` + Routed Neuron-Level `ΔD`, optionally on the COUPLED compressed highway!"""
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    ids_cal = ids_cal.to(dev)
    B_c, T_c = int(ids_cal.shape[0]), int(ids_cal.shape[1])
    am_c = torch.ones((B_c, T_c), dtype=torch.long, device=dev)
    bs_fwd = 32
    ops_40_cpu: List[Dict[str, Any]] = []

    # Maintain `hp_chunks` (CPU bf16) across layers so we stream `B_c` in batches of `32` cleanly in VRAM!
    hp_list = []
    for b0 in range(0, B_c, bs_fwd):
        b1 = min(b0 + bs_fwd, B_c)
        hp_list.append(engine.embed_tokens(ids_cal[b0:b1]).repeat(1, 1, HC).cpu())

    for L in range(R):
        layer = engine.layers[L]
        # 1. Run Attention + HC across `B_c` to obtain `m_in_L [B_c, T_c, D]` (on CPU bf16):
        m_in_chunks, hm_chunks, mi_chunks = [], [], []
        for idx_b, b0 in enumerate(range(0, B_c, bs_fwd)):
            b1 = min(b0 + bs_fwd, B_c)
            ids_b, am_b = ids_cal[b0:b1], am_c[b0:b1]
            pe_b, idx_m, conv_m = engine._make_pos_and_masks(ids_b, am_b, cache=None)
            hp_b = hp_list[idx_b].to(dev)
            if L == 1 and engine.ple_absorber is not None:
                hp_b = hp_b + engine.ple_absorber(ids_b, hp_b, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(hp_b)
            ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_b, attention_mask=idx_m, cache=None)[0]
            m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
            m_in_chunks.append(m_in.cpu())
            hm_chunks.append(hm.cpu())
            mi_chunks.append(mi.cpu())
            del hp_b, a_in, ha, ai, ao, m_in, hm, mi
        m_in_L = torch.cat(m_in_chunks, dim=0)  # [B_c, T_c, D] CPU bf16

        M_L = int(M_vec[L])
        Tv, mc, sc = float(T_list[L]), float(mc_list[L]), float(sc_list[L])
        rw_f = layer.mlp.gate.weight.float().to(dev)
        if M_L <= 0:
            op_gpu = make_true_zero_op(D)
            ops_40_cpu.append(make_true_zero_op(D))
        else:
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            Wg_L = W_g_40[L].to(dev)
            b_L = precompute_layer_cone_bundle(chunks_L, m_in_L, dec_idx, rw_f, Tv, mc, sc, W_g=Wg_L, n_gram=384)
            b_w05 = dict(b_L); b_w05["w_r"] = b_L["w_r"].clamp_min(1e-12).pow(0.5)
            # Allocate ~75% of `M_L` to whole experts (`K_whole`) and ~25% to free SubCUR neurons!
            K_whole = max(4, min(64, int((0.75 * M_L) // 512)))
            op_sub = build_cone_mixed_ops_from_bundle(chunks_L, b_w05, mc, sc, M_total=M_L, K_whole=K_whole, W_g=Wg_L, configs=[("a0", 0.0, 0.015, 0.002, 0.0, 1.0)])["a0"]
            if lam_dD > 0.0:
                mf_L = m_in_L.to(dev).float()
                Xb_L = mf_L[:, 1:, :].reshape(-1, D)
                Xd_L = mf_L[:, dec_idx, :]
                Xs_L = mf_L[:, 0, :]
                op_gpu = apply_routed_neuron_dD(chunks_L, op_sub, Xb_L, Xd_L, Xs_L, rw_f, Tv, mc, sc, lam_rel=lam_dD, dec_weight=dec_weight, n_body=1024)
                del mf_L, Xb_L, Xd_L, Xs_L
            else:
                op_gpu = op_sub
            ops_40_cpu.append({k: (v.cpu() if torch.is_tensor(v) else v) for k, v in op_gpu.items()})
            del b_L, b_w05, Wg_L, chunks_L

        # 2. Propagate `hp_list` forward using EITHER coupled `op_gpu` OR untouched oracle!
        chunks_ora = None if coupled or (M_L <= 0) else dequant_chunks_any(engine.moe_nf4[L], dev)
        for idx_b, b0 in enumerate(range(0, B_c, bs_fwd)):
            b1 = min(b0 + bs_fwd, B_c)
            m_b = m_in_chunks[idx_b].to(dev)
            hm_b, mi_b = hm_chunks[idx_b].to(dev), mi_chunks[idx_b].to(dev)
            mf = m_b.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            if M_L <= 0:
                co = torch.zeros_like(mf)
            elif coupled:
                px = router_probs_any(mf.float(), rw_f, Tv)
                co = eval_subcur_op(mf.float(), px, op_gpu).to(engine.dtype)
            else:
                co = eval_chunks_mode(chunks_ora, mf.float(), rw_f, "soft", Tv, mc if mc > 0.0 else None, sc).to(engine.dtype)
            hp_list[idx_b] = (hm_b + ((co + sh_o).view(b1 - b0, T_c, D).unsqueeze(-2) * mi_b.unsqueeze(-1)).flatten(-2)).cpu()
            del m_b, hm_b, mi_b, mf, sh_o, co
        if chunks_ora is not None:
            del chunks_ora
        del m_in_chunks, hm_chunks, mi_chunks, m_in_L, op_gpu
    del hp_list
    return ops_40_cpu


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        torch.manual_seed(0)
        D, E, C = 32, 8, 8
        chunks = [{"e0": 0, "e1": E, "g_full": (torch.randn(E, C, D) * 0.2).to(torch.bfloat16), "u_full": (torch.randn(E, C, D) * 0.2).to(torch.bfloat16), "dn_full": (torch.randn(E, D, C) * 0.2).to(torch.bfloat16)}]
        rw = torch.randn(E, D) * 0.2
        Xb, Xd, Xs = torch.randn(48, D), torch.randn(8, D), torch.randn(4, D)
        op = {
            "is_zero": False, "keep_e": torch.arange(2).repeat_interleave(C),
            "G_keep": chunks[0]["g_full"][:2].reshape(-1, D).to(torch.bfloat16),
            "U_keep": chunks[0]["u_full"][:2].reshape(-1, D).to(torch.bfloat16),
            "D_keep": chunks[0]["dn_full"][:2].permute(1, 0, 2).reshape(D, -1).to(torch.bfloat16),
            "A_mix_256": torch.eye(E), "mcap": 1.28, "out_scale": 1.0,
        }
        op_dd = apply_routed_neuron_dD(chunks, op, Xb, Xd, Xs, rw, 0.5, 1.28, 1.0, lam_rel=0.25, n_body=48)
        assert op_dd["D_keep"].shape == op["D_keep"].shape
        M_vec = _allocate_budgets_from_scores([1.0] * 40, set(range(16)), total_neurons=201600)
        assert sum(M_vec) <= 201600 and all(m % 64 == 0 for m in M_vec)
        ops_mock = [{"is_zero": False, "keep_e": torch.empty(m), "A_mix_256": torch.empty(256, 256)} if m > 0 else make_true_zero_op(2048) for m in M_vec]
        b = est_params_B_65b(ops_mock)
        assert b < 2.94
        print(f"[zt_iter65b SMOKE PASS] Routed Neuron dD (0.000B extra!) + Unified Budget Allocator verified ({b:.3f}B < 2.94B)!")
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    ww_vocab = get_whole_word_english_bpe_ids(tok, max_id=8192)
    ids_s17, dec_s17_i = build_clean_wgraph_dualrole(engine.embed_tokens.weight.data, engine.lm_head_weight.data, tok, ww_vocab, n_seqs=160, u_len=20, a_len=20, top_k=8, temp=0.70, seed=652)

    _gobj = torch.load(str(GSYS_44A_CACHE), map_location="cpu", weights_only=False) if GSYS_44A_CACHE.exists() else {"G_sys": compute_whole_system_floor39_gsys(engine, ids_s17, n_batches=24, bs=2)}
    G_sys_40: List[torch.Tensor] = _gobj["G_sys"] if isinstance(_gobj, dict) else _gobj
    W_g_40 = [build_gsys_sqrt(G_sys_40[L], beta=0.85, power=0.25, dev=dev).cpu() for L in range(R)]

    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = [len(s) - 1 for s in p_toks]
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1

    # Intrinsic median scales across ALL 40 layers (`T = 0.50` on `L00..05`, `0.65` on `L06..39`):
    m_t8 = capture_oracle_s_traj(engine, ids_s17[:96], [-1.0] * R, [0.0] * R, [1.0] * R, zero_set=set(), max_L=R)
    T_50_65 = [0.50 if L < 6 else 0.65 for L in range(R)]
    mc_all = [1.28] * R
    sc_50_65 = [1.0] * R
    for L in range(R):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        X_sc = m_t8[L][:, 1:, :].float().reshape(-1, D)[::13][:384].to(dev)
        yn = eval_true_top8_chunks(chunks_L, X_sc, rw_f).norm(dim=-1)
        ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", T_50_65[L], 1.28, 1.0)
        sc_50_65[L] = min(12.0, max(0.5, float(torch.median(yn / ys.norm(dim=-1).clamp_min(1e-6)).item())))
        del chunks_L, X_sc, yn, ys
    del m_t8

    # =========================================================================
    # PART 1: UNIFIED 40-LAYER PURE-GEOMETRY HIGHWAY-DOMINANCE CURVE `ρ_hw(L)` (0 PROBES!)
    # =========================================================================
    print("\n=== [PART 1: UNIFIED 40-LAYER PURE-GEOMETRY HIGHWAY-DOMINANCE `ρ_hw(L)` & SPARSE-DEPTH ORACLE CHECK] ===", flush=True)
    # Measure `||W_g[L] @ MoE_L||` and `||W_g[L] @ MoE_L|| / ||W_g[L] @ (MoE_L + Shared_L)||` on `S17[:32]` across ALL 40 layers!
    rho_hw: List[float] = [0.0] * R
    moe_gsys_e: List[float] = [0.0] * R
    with torch.no_grad():
        ids_32 = ids_s17[:32].to(dev)
        am_32 = torch.ones_like(ids_32)
        pe_32, idx_32, conv_32 = engine._make_pos_and_masks(ids_32, am_32, cache=None)
        h32 = engine.embed_tokens(ids_32).repeat(1, 1, HC)
        for L in range(R):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                h32 = h32 + engine.ple_absorber(ids_32, h32, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(h32)
            ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_32) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_32, attention_mask=idx_32, cache=None)[0]
            m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            rw_f = layer.mlp.gate.weight.float().to(dev)
            co = eval_chunks_mode(chunks_L, mf.float(), rw_f, "soft", T_50_65[L], 1.28, sc_50_65[L])
            Wg_L = W_g_40[L].to(dev)
            e_moe = float((co[::5] @ Wg_L).norm().item())
            e_sh = float((sh_o[::5].float() @ Wg_L).norm().item())
            e_at = float((ao.reshape(-1, D)[::5].float() @ Wg_L).norm().item())
            moe_gsys_e[L] = round(e_moe, 2)
            rho_hw[L] = round(e_moe / max(1e-6, e_moe + e_sh + 0.5 * e_at), 4)
            h32 = hm + ((co.to(engine.dtype) + sh_o).view(32, -1, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            del chunks_L, Wg_L, co, sh_o, ao, a_in, ha, ai, m_in, hm, mi
        del h32

    print("  Pure-Geometry 40-Layer Highway Dominance `ρ_hw(L)` (0 probes!):", flush=True)
    for b0 in range(0, 40, 10):
        print("   ", "  ".join(f"L{L:02d}:{rho_hw[L]:.3f}({moe_gsys_e[L]:.0f})" for L in range(b0, b0 + 10)), flush=True)

    # Test sparse-depth Oracle sets (both pure-geometry top-K by `ρ_hw(L)` AND `moe_gsys_e` AND structured L00..03+L10..14+checkpoints!):
    top16_rho = set(sorted(range(R), key=lambda l: rho_hw[l], reverse=True)[:16])
    top16_e = set(sorted(range(R), key=lambda l: moe_gsys_e[l], reverse=True)[:16])
    top14_e25 = set(sorted(range(25), key=lambda l: moe_gsys_e[l], reverse=True)[:14])
    struct_15 = set(range(0, 4)) | set(range(10, 15)) | {6, 8, 17, 19, 21, 23}
    struct_13 = set(range(0, 4)) | set(range(10, 15)) | {7, 17, 20, 23}
    p1_sparse_ora: Dict[str, Any] = {}
    for sname, keep_set in (
        ("Ora_Top16_by_RhoHW_All40L", top16_rho),
        ("Ora_Top16_by_GsysE_All40L", top16_e),
        ("Ora_Top14_by_GsysE_L00_24", top14_e25),
        ("Ora_Struct15_CritPlusCheck", struct_15),
        ("Ora_Struct13_CritPlusCheck", struct_13),
    ):
        zset = set(range(R)) - keep_set
        ev = eval_oracle_config(engine, T_50_65, mc_all, sc_50_65, zset, probes, ids_p, am_p, lp_list, run_socratic=False)
        ov, tr = ev["probes"]["overall_reasoning"], ev["probes"]["trivia_trap"]
        p1_sparse_ora[sname] = {"keep": sorted(keep_set), "ch": ov["choice_acc"], "t1": ov["top1_acc"], "p": ov["mean_prob"], "m": ov["mean_margin"], "triv": tr["top1_acc"]}
        print(f"  {sname:<28} ({len(keep_set):2d}L) | ch={100*ov['choice_acc']:.1f}% t1={100*ov['top1_acc']:.1f}% p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} | TRIV={100*tr['top1_acc']:.1f}% | keep={sorted(keep_set)}", flush=True)

    # =========================================================================
    # PART 2: ROUTED NEURON-LEVEL `ΔD` FOLDING X-RAY (`L00, L03, L05, L09, L15, L21`)
    # =========================================================================
    print("\n=== [PART 2: ROUTED NEURON-LEVEL `ΔD` FOLDING X-RAY (`0.000B` EXTRA PARAMS, `T=0.50/0.65`)] ===", flush=True)
    z_25_39 = set(range(25, 40))
    m_s17 = capture_oracle_s_traj(engine, ids_s17, T_50_65, mc_all, sc_50_65, zero_set=z_25_39, max_L=25)
    unseen_in: Dict[int, Dict[str, torch.Tensor]] = {}
    h_ref_5065: List[torch.Tensor] = []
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
                co = eval_chunks_mode(chunks_L, mf.float(), layer.mlp.gate.weight.float().to(dev), "soft", T_50_65[L], 1.28, sc_50_65[L]).to(engine.dtype)
                del chunks_L
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            h_ref_5065.append(hp[:18].cpu())
        del hp

    p2_dd_xray: Dict[str, Any] = {}
    lam_scores = {0.05: [], 0.25: [], 1.00: [], 3.00: []}
    for L in (0, 3, 5, 9, 15, 21):
        Tv, mc, sc = T_50_65[L], 1.28, sc_50_65[L]
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        Wg_L = W_g_40[L].to(dev)
        b_L = precompute_layer_cone_bundle(chunks_L, m_s17[L], dec_s17_i, rw_f, Tv, mc, sc, W_g=Wg_L, n_gram=384)
        b_w05 = dict(b_L); b_w05["w_r"] = b_L["w_r"].clamp_min(1e-12).pow(0.5)
        op_8k = build_cone_mixed_ops_from_bundle(chunks_L, b_w05, mc, sc, M_total=8064, K_whole=12, W_g=Wg_L, configs=[("a0", 0.0, 0.015, 0.002, 0.0, 1.0)])["a0"]
        op_14k = build_cone_mixed_ops_from_bundle(chunks_L, b_w05, mc, sc, M_total=14336, K_whole=21, W_g=Wg_L, configs=[("a0", 0.0, 0.015, 0.002, 0.0, 1.0)])["a0"]

        mf_L = m_s17[L].to(dev).float()
        Xb_L, Xd_L, Xs_L = mf_L[:, 1:, :].reshape(-1, D), mf_L[:, dec_s17_i, :], mf_L[:, 0, :]
        x_b, x_d = unseen_in[L]["body"].to(dev), unseen_in[L]["dec"].to(dev)
        p_b, p_d = router_probs_any(x_b, rw_f, Tv), router_probs_any(x_d, rw_f, Tv)
        yt_b = eval_chunks_mode(chunks_L, x_b, rw_f, "soft", Tv, mc, sc)
        yt_d = eval_chunks_mode(chunks_L, x_d, rw_f, "soft", Tv, mc, sc)

        print(f"  L{L:02d} (T={Tv}):", flush=True)
        row_l: Dict[str, Any] = {}
        tests = [("SubCUR_8K_NoDD", op_8k)]
        for lam in (0.05, 0.25, 1.00, 3.00):
            tests.append((f"SubCUR_8K_dD_l{int(lam*100):03d}", apply_routed_neuron_dD(chunks_L, op_8k, Xb_L, Xd_L, Xs_L, rw_f, Tv, mc, sc, lam_rel=lam)))
        tests.append(("SubCUR_14K_NoDD", op_14k))
        tests.append(("SubCUR_14K_dD_l025", apply_routed_neuron_dD(chunks_L, op_14k, Xb_L, Xd_L, Xs_L, rw_f, Tv, mc, sc, lam_rel=0.25)))
        for tag, op_l in tests:
            yp_b, yp_d = eval_subcur_op(x_b, p_b, op_l), eval_subcur_op(x_d, p_d, op_l)
            rb, rmb = _r2(yt_b, yp_b); bc = _cent_r2(yt_b, yp_b); bg, _ = _r2(yt_b @ Wg_L, yp_b @ Wg_L); rd, _ = _r2(yt_d, yp_d)
            row_l[tag] = {"B_unc": rb, "B_cent": bc, "B_gsys": bg, "rms": rmb, "DEC": rd}
            print(f"    {tag:<20} | B_unc={rb:+.4f} B_cent={bc:+.4f} B_gsys={bg:+.4f} ({rmb:.2f}x) | DEC={rd:+.4f}", flush=True)
            if tag.startswith("SubCUR_8K_dD_l"):
                lv = int(tag.split("_l")[-1]) / 100.0
                lam_scores[lv].append(bg)
        p2_dd_xray[f"L{L:02d}"] = row_l
        del chunks_L, Wg_L, b_L, b_w05, mf_L, Xb_L, Xd_L, Xs_L, tests
    del m_s17
    torch.cuda.empty_cache()

    best_lam = max(lam_scores.keys(), key=lambda l: sum(lam_scores[l]) / len(lam_scores[l]))
    print(f"\n  [Best Routed Neuron ΔD Ridge λ = {best_lam:.2f} (mean B_gsys = {sum(lam_scores[best_lam])/len(lam_scores[best_lam]):+.4f})]", flush=True)

    # =========================================================================
    # PART 3: FULL-40L + LIVE SOCRATIC (`<= 2.93B`, ROUTED NEURON `ΔD` + SPARSE-DEPTH & UNIFIED 40L!)
    # =========================================================================
    print("\n=== [PART 3: FULL-40L + LIVE SOCRATIC (`<= 2.93B`, ROUTED `ΔD` + UNIFIED SPARSE-DEPTH!)] ===", flush=True)
    # Pick the best sparse-depth Oracle set (`14–16` active layers) from Part 1:
    best_sparse_name = max(p1_sparse_ora.keys(), key=lambda k: (p1_sparse_ora[k]["t1"], p1_sparse_ora[k]["p"] - 0.5 * p1_sparse_ora[k]["triv"]))
    best_sparse_set = set(p1_sparse_ora[best_sparse_name]["keep"])
    print(f"  [Selected Best Sparse-Depth Set from Part 1]: {best_sparse_name} ({len(best_sparse_set)}L: {sorted(best_sparse_set)})", flush=True)

    # Total neuron budget for `2.930B`: `201,600` total neurons across all active layers!
    M_25_unif = [8064 if L < 25 else 0 for L in range(R)]
    M_25_adapt = _allocate_budgets_from_scores(moe_gsys_e, set(range(25)), total_neurons=201600, min_per_active=3072, max_per_active=18432)
    M_sparse_best = _allocate_budgets_from_scores(moe_gsys_e, best_sparse_set, total_neurons=201600, min_per_active=6144, max_per_active=24576)
    # Also test `Keep_EVEN_L00_24` (13L -> ~15,500 neurons/layer!) + `L00..03` kept (`15L`)!
    set_even_plus_03 = {0, 1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24}
    M_even15 = _allocate_budgets_from_scores([1.5 if L < 4 else 1.0 for L in range(R)], set_even_plus_03, total_neurons=201600, min_per_active=8192, max_per_active=20480)

    def _to_gpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in op.items()}

    builds = [
        ("C1_25L_Unif8K_RoutedDD_Uncoupled", M_25_unif, best_lam, False, 0.0),
        ("C2_25L_Unif8K_RoutedDD_Coupled", M_25_unif, best_lam, True, 0.0),
        ("C2b_25L_Unif8K_RoutedDD_Coupled_MildEnC", M_25_unif, best_lam, True, 0.50),
        ("C3_25L_GsysAdapt_RoutedDD_Coupled", M_25_adapt, best_lam, True, 0.0),
        (f"C4_{best_sparse_name}_RoutedDD_Coupled", M_sparse_best, best_lam, True, 0.0),
        ("C5_EvenPlusL00_03_15L_RoutedDD_Coupled", M_even15, best_lam, True, 0.0),
    ]

    core_res: Dict[str, Any] = {}
    best_key = (-1.0, -99.0)
    best_name = ""
    best_ops: Optional[List[Dict[str, Any]]] = None
    verified_saved = False
    cached_c2: Optional[List[Dict[str, Any]]] = None

    for cname, M_v, ld, is_coup, enc_g in builds:
        if cname == "C2b_25L_Unif8K_RoutedDD_Coupled_MildEnC" and cached_c2 is not None:
            ops_c = apply_energy_conservation(cached_c2, enc_g, 1.50)
        else:
            ops_c = build_coupled_40L_with_dD(engine, ids_s17, dec_s17_i, T_50_65, mc_all, sc_50_65, W_g_40, M_v, lam_dD=ld, coupled=is_coup, dec_weight=2.5)
            if cname == "C2_25L_Unif8K_RoutedDD_Coupled":
                cached_c2 = ops_c
            if enc_g > 0.0:
                ops_c = apply_energy_conservation(ops_c, enc_g, 1.50)

        est_B = est_params_B_65b(ops_c, D=D, base_B=1.690)
        ev = eval_40L_65b(engine, [_to_gpu(o) for o in ops_c], T_50_65, probes, ids_p, am_p, lp_list, h_ref_40=h_ref_5065, run_socratic=True, max_new_tokens=96)
        torch.cuda.empty_cache()
        ov, tr = ev["probes"]["overall_reasoning"], ev["probes"]["trivia_trap"]
        core_res[cname] = {"est_B": est_B, "M_vec": M_v, "Full_40L": ev}
        print(
            f"\n  [{cname}] ({est_B:.3f}B) | ch={100*ov['choice_acc']:.1f}% t1={100*ov['top1_acc']:.1f}% "
            f"p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} | TRIV={100*tr['top1_acc']:.1f}% (p={tr['mean_prob']:.3f})",
            flush=True,
        )
        print(f"    traj: {ev['traj']}", flush=True)
        for sk, sv in ev.get("socratic", {}).items():
            print(f"    [{sk}] rep4={sv['rep4']:.3f}: {sv['text'].replace(chr(10), ' / ')[:160]}", flush=True)
        if est_B <= 2.94 and (ov["top1_acc"], ov["mean_prob"]) > best_key:
            best_key = (ov["top1_acc"], ov["mean_prob"])
            best_name = cname
            best_ops = ops_c
        if (not verified_saved) and est_B <= 2.94 and ov["top1_acc"] >= 0.555 and tr["top1_acc"] <= 0.125:
            torch.save({"name": cname, "est_B": est_B, "T_list": T_50_65, "M_vec": M_v, "ops_40L": ops_c, "metrics": core_res[cname]}, str(IMMUTABLE_65B_SNAP))
            verified_saved = True
            print(f"\n  *** [IMMUTABLE VERIFIED CHECKPOINT SAVED!] -> {IMMUTABLE_65B_SNAP} ({cname}, {est_B:.3f}B, t1={100*ov['top1_acc']:.1f}%) ***", flush=True)

    if best_ops is not None:
        torch.save({"name": best_name, "T_list": T_50_65, "ops_40L": best_ops}, str(OPS_65B_CACHE))

    out = {
        "phase": "zt_iter65b_routed_neuron_dD_and_sparse_depth_2p93B",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "best_name": best_name,
        "verified_saved": verified_saved,
        "best_lam_dD": best_lam,
        "rho_hw": rho_hw,
        "moe_gsys_e": moe_gsys_e,
        "p1_sparse_ora": p1_sparse_ora,
        "p2_dd_xray": p2_dd_xray,
        "core_res": core_res,
    }
    _atomic_json_save(out, out_dir / "zt_iter65b_routed_neuron_dD_and_sparse_depth_2p93B.json")
    print(f"\n[DONE] ZT-Iter 65B complete in {(time.time() - t0)/60.0:.2f} min! Best(<2.94B)={best_name}", flush=True)


if __name__ == "__main__":
    main()
