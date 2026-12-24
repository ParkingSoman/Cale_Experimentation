#!/usr/bin/env python3
"""ZT-Iter 71B: **CALM 90-SECOND GEOMETRIC MICROSCOPE — CONTRASTIVE STEERING (`Δh`), STATE-DEPENDENT SPHERICAL ROTATION `Q(h)` EXISTENCE PROOF, AND UN-SMEARED 0-WORD-SALAD FLOWS (`0` VOCAB WORDS, `0` DREAMS, `0` SGD)!**

Directly answers Shonu's core vector-geometry questions in ~90s (zero frantic sweeps):
  - **NEW METRIC EVERYWHERE — CONTRASTIVE STEERING (`Δh_cos`):**
    Measures `cos(h_i - mean_j h_j, h_ora_i - mean_j h_ora_j)` on `dec_pos` (`dc_con`) — stripping out the
    80% shared background compass so we measure PURE reasoning separation between prompts!
  - **PART 1 (30s) — HELD-OUT `Half-A -> Half-B` EXISTENCE PROOF:**
    1. `NoAlign` vs `Static Q_HalfA` (`both`, `body_only`, `dec_only`) -> measures BOTH total `dc` AND contrastive `dc_con`!
    2. **State-Dependent Spherical Turn `Q_L(h)`** (100.0% norm-preserving extrinsic spherical blend of `K=8`
       antipodal cone rotations shrunk toward `Q_{L,0}`):
       - `Q_h_RouterK8`: `K=8` poles from pure weight SVD of Qwen4's own router `R_L` (`0` tokens!).
       - `Q_h_StatePCK8`: `K=8` poles from top-4 contrastive axes of `H_c - mean(H_c)`.
       Tests whether state-dependent spherical turns break straight past static `Q_L`'s `33%–44%` ceiling on
       COMPLETELY HELD-OUT `Half-B`!
  - **PART 2 (60s) — UN-SMEARED 0-WORD-SALAD CONTINUOUS FLOWS (`F1_AR0` & `F2_WlmWemb_ContMap`, `0` VOCAB WORDS!):**
    Fixes `ar_rho = 0.75` stuttering smear and tests BOTH static `Q_L` and state-dependent `Q_L(h)` (`RouterK8`)
    on Full 40L, printing `dc_con`, `dec_delta_cos vs HalfA`, and `Q_cos vs HalfA`!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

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

from frontier_smooth_oracle_xray import eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter58a_full256_subexpert_cur_and_indsilu_only_2p94B import eval_subcur_op  # noqa: E402
from zt_iter68a_zero_word_salad_pure_geometry_perm_merge_and_embflow_2p93B import build_continuous_wemb_eigen_flows  # noqa: E402
from zt_iter69a_calm_highway_rigid_procrustes_at_6_attn_checkpoints import (  # noqa: E402
    CHECKPOINTS,
    apply_highway_align,
)


def _rep4(toks: List[int]) -> float:
    if len(toks) < 4:
        return 0.0
    grams = [tuple(toks[i : i + 4]) for i in range(len(toks) - 3)]
    return 1.0 - float(len(set(grams))) / float(len(grams))
from zt_iter69b_calm_identity_anchored_procrustes_and_existence_proof import (  # noqa: E402
    fit_identity_anchored_procrustes,
)
from zt_iter70b_continuous_ple_embflow_and_universal_rigid_Q_2p93B import (  # noqa: E402
    OPS_70B_CACHE,
    apply_ple_continuous,
    capture_cont_flow_with_ple,
)

IMMUTABLE_71B_SNAP = Path("/content/cache/RCM_PURE_GEOM_VERIFIED_UNTOUCHED_71B.pt")


@torch.no_grad()
def build_wlm_wemb_continuous_map_flow(
    W_emb: torch.Tensor,          # [V, D]
    W_lm: torch.Tensor,           # [V, D]
    n_seqs: int = 96,
    seq_len: int = 24,
    tau: float = 0.15,
    noise_mix: float = 0.20,
    seed: int = 712,
    prefix_vecs: Optional[torch.Tensor] = None,
    mid_vecs: Optional[torch.Tensor] = None,
    row_slice: int = 16384,
) -> Tuple[torch.Tensor, int]:
    """Pure 2-matrix continuous dynamical flow on Qwen4's embedding sphere (`0` discrete tokens, `0` vocab words!)."""
    dev = W_emb.device
    We = W_emb[:row_slice].float()
    Wl = W_lm[:row_slice].float()
    D = int(We.shape[1])
    med_norm = float(We.norm(dim=-1).median().item())
    mu = We.mean(dim=0, keepdim=True)
    Wc = We - mu
    cov = (Wc.T @ Wc) / float(We.shape[0])
    evals, evecs = torch.linalg.eigh(0.5 * (cov + cov.T).double())
    C_half = ((evecs * evals.clamp_min(1e-10).sqrt().unsqueeze(0)) @ evecs.T).float()

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    z0 = torch.randn((n_seqs, D), generator=gen, dtype=torch.float32).to(dev)
    cur = F.normalize(mu + z0 @ C_half, dim=-1) * med_norm
    steps = [cur]
    We_n = F.normalize(We, dim=-1)
    Wl_n = F.normalize(Wl, dim=-1)
    for _ in range(seq_len - 1):
        logits = (F.normalize(cur, dim=-1) @ Wl_n.T) / float(tau)
        probs = F.softmax(logits, dim=-1)
        nxt_clean = probs @ We_n
        zn = torch.randn((n_seqs, D), generator=gen, dtype=torch.float32).to(dev)
        nxt = (1.0 - noise_mix) * F.normalize(nxt_clean, dim=-1) + noise_mix * F.normalize(zn @ C_half, dim=-1)
        cur = F.normalize(nxt, dim=-1) * med_norm
        steps.append(cur)
    E = torch.stack(steps, dim=1)
    if prefix_vecs is not None and mid_vecs is not None:
        u_len = seq_len // 2
        pv = prefix_vecs.float().to(dev).unsqueeze(0).expand(n_seqs, -1, -1)
        mv = mid_vecs.float().to(dev).unsqueeze(0).expand(n_seqs, -1, -1)
        return torch.cat([pv, E[:, :u_len, :], mv, E[:, u_len:, :]], dim=1).to(W_emb.dtype), int(prefix_vecs.shape[0]) + u_len + int(mid_vecs.shape[0]) - 1
    return E.to(W_emb.dtype), seq_len - 1


@torch.no_grad()
def build_antipodal_poles(mat: torch.Tensor, k_pairs: int = 4) -> torch.Tensor:
    """Deterministic antipodal unit poles `{+v_1, -v_1, ..., +v_k, -v_k}` [2*k_pairs, D] from centered SVD."""
    M = mat.float()
    Mc = M - M.mean(dim=0, keepdim=True)
    _, _, Vh = torch.linalg.svd(Mc, full_matrices=False)
    V = F.normalize(Vh[:k_pairs], dim=-1)  # [k_pairs, D]
    return torch.cat([V, -V], dim=0).contiguous()  # [2*k_pairs, D]


@torch.no_grad()
def fit_state_dependent_spherical_Q(
    Hc: torch.Tensor,                 # [N, HC, D]
    Ho: torch.Tensor,                 # [N, HC, D]
    poles: torch.Tensor,              # [K, D] unit antipodal poles
    lam_global: float = 2.0,
    lam_cone: float = 2.0,
    tau_g: float = 0.05,
    weights: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Fit state-dependent spherical rotation `Q(h)` as `K` cone rotations shrunk toward global compass `Q_0`:
         `Q_0 = polar(H_c^T W H_o + λ_0 I)`
         `Q_k = polar(H_c^T (W g_k) H_o + λ_k Q_0)`   (each `Q_k ∈ O(D)` exactly!)
       Applied via exact norm-preserving spherical extrinsic mean:
         `h' = ||h|| * normalize( Σ_k g_k(h) (h Q_k) )`   (`||h'|| ≡ ||h||` ALWAYS!).
    """
    dev = Hc.device
    N, HC, D = Hc.shape
    K = int(poles.shape[0])
    poles_d = F.normalize(poles.float().to(dev), dim=-1)
    al0 = fit_identity_anchored_procrustes(Hc, Ho, lam_rel=lam_global, weights=weights, use_scale=False)
    Q0 = al0["Q"].float().to(dev)  # [D, D]

    # Gate using mean-lane unit direction centered around mean direction so antipodal poles split prompts!
    u_mean = Hc.float().mean(dim=1)  # [N, D]
    mu_gate = u_mean.mean(dim=0, keepdim=True)  # [1, D] (just 1 vector for pole centering — zero bias added to h!)
    u_dir = F.normalize(u_mean - mu_gate, dim=-1)  # [N, D]
    g = F.softmax((u_dir @ poles_d.T) / float(tau_g), dim=-1)  # [N, K]
    max_g = float(g.max(dim=-1).values.mean().item())

    Xc = Hc.reshape(N * HC, D).double()
    Xo = Ho.reshape(N * HC, D).double()
    w_base = torch.ones((N,), dtype=torch.float64, device=dev) if weights is None else weights.double().to(dev)
    Q0_d = Q0.double()

    Q_list = []
    cone_angles = []
    for k in range(K):
        wk = (w_base * g[:, k].double()).repeat_interleave(HC)  # [N*HC]
        M_k = (Xc * wk.unsqueeze(-1)).T @ Xo
        scale_k = float(torch.linalg.norm(M_k, ord="fro").item()) / (D ** 0.5)
        # Shrink toward `Q_0` (NOT toward `I`, so unvisited directions inherit the global compass `Q_0`!):
        U, _, Vh = torch.linalg.svd(M_k + (float(lam_cone) * max(scale_k, 1e-6)) * Q0_d, full_matrices=False)
        Qk = (U @ Vh).float()
        Q_list.append(Qk)
        # Measure how much cone `k` differs from global `Q_0`:
        cos_d = float((torch.trace((Qk.T @ Q0).double()) / float(D)).clamp(-1.0, 1.0).item())
        cone_angles.append(round(float(torch.acos(torch.tensor(cos_d)).item() * 180.0 / 3.14159265), 2))
    return {
        "mode": "state_dep_sphere",
        "Q0": Q0.to(torch.bfloat16),
        "Q_cones": torch.stack(Q_list, dim=0).to(torch.bfloat16),  # [K, D, D]
        "poles": poles_d.to(torch.bfloat16),                       # [K, D]
        "mu_gate": mu_gate.squeeze(0).to(torch.bfloat16),          # [D]
        "tau_g": float(tau_g),
        "max_g": round(max_g, 3),
        "cone_diff_deg_vs_Q0": cone_angles,
    }


@torch.no_grad()
def apply_align_any(h: torch.Tensor, al: Dict[str, Any], HC: int, D: int) -> torch.Tensor:
    """Applies either static rigid `Q_L` OR exact norm-preserving state-dependent spherical turn `Q_L(h)`."""
    if al.get("mode", "static") != "state_dep_sphere":
        return apply_highway_align(h, al, HC, D)
    orig_dtype = h.dtype
    B, T, _ = h.shape
    hv = h.view(B, T, HC, D).float()
    u_mean = hv.mean(dim=2)  # [B, T, D]
    mu_g = al["mu_gate"].float().to(h.device)
    poles = al["poles"].float().to(h.device)
    u_dir = F.normalize(u_mean - mu_g, dim=-1)  # [B, T, D]
    g = F.softmax((u_dir @ poles.T) / float(al["tau_g"]), dim=-1)  # [B, T, K]
    Q_cones = al["Q_cones"].float().to(h.device)  # [K, D, D]
    # Exact spherical extrinsic mean of `K` rigid rotations: `||h'|| == ||h||` to machine precision!
    # `h_blend[b, t, lane, d] = sum_k g[b, t, k] * (hv[b, t, lane] @ Q_cones[k])`
    h_rot = torch.einsum("btld,kde->btlke", hv, Q_cones)            # [B, T, HC, K, D]
    h_blend = torch.einsum("btk,btlke->btle", g, h_rot)            # [B, T, HC, D]
    norms = hv.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    out = F.normalize(h_blend, dim=-1) * norms
    return out.view(B, T, HC * D).to(orig_dtype)


@torch.no_grad()
def contrastive_cos(hc: torch.Tensor, ho: torch.Tensor) -> float:
    """Pure contrastive steering cosine: `cos(h_i - mean_j h_j, h_ora_i - mean_j h_ora_j)` across prompts `i`!"""
    if hc.shape[0] < 2:
        return 0.0
    dc_c = hc.float() - hc.float().mean(dim=0, keepdim=True)
    dc_o = ho.float() - ho.float().mean(dim=0, keepdim=True)
    return float(F.cosine_similarity(dc_c.reshape(hc.shape[0], -1), dc_o.reshape(ho.shape[0], -1), dim=-1).mean().item())


@torch.no_grad()
def eval_full_or_subset(
    engine: Any,
    ops_40_gpu: List[Dict[str, Any]],
    T_list: List[float],
    align_map: Dict[int, Dict[str, Any]],
    probes: List[Dict[str, Any]],
    ids_p: torch.Tensor,
    am_p: torch.Tensor,
    lp_list: List[int],
    h_ref_40: List[torch.Tensor],
    idx_sub: Optional[List[int]] = None,
    run_socratic: bool = False,
) -> Dict[str, Any]:
    """Evaluates Full 40L (or held-out Half-B subset) with BOTH raw cosine AND pure contrastive steering `dc_con`!"""
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    Bp, Tp = ids_p.shape
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
    idx_eval = list(range(18)) if idx_sub is None else list(idx_sub)
    traj: Dict[str, str] = {}
    L24_metrics: Dict[str, float] = {}
    for L in range(R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
        a_in, ha, ai = layer.attn_hyper_connection(hp)
        ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
        m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
        mf = m_in.reshape(-1, D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        op_L = ops_40_gpu[L]
        if op_L.get("is_zero", False):
            co = torch.zeros_like(mf)
        else:
            px = router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), T_list[L])
            co = eval_subcur_op(mf.float(), px, op_L).to(engine.dtype)
        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        if L in align_map:
            hp = apply_align_any(hp, align_map[L], HC, D)
        if L in (6, 14, 24, 39):
            hr = h_ref_40[L].to(dev)
            c_tot, c_dc = [], []
            hc_dec_list, ho_dec_list = [], []
            for i in idx_eval:
                lp = lp_list[i]
                c_tot.append(float(F.cosine_similarity(hp[i, : lp + 1].float(), hr[i, : lp + 1].float(), dim=-1).mean().item()))
                c_dc.append(float(F.cosine_similarity(hp[i, lp].float().unsqueeze(0), hr[i, lp].float().unsqueeze(0), dim=-1).item()))
                hc_dec_list.append(hp[i, lp].float())
                ho_dec_list.append(hr[i, lp].float())
            dc_con = contrastive_cos(torch.stack(hc_dec_list, dim=0), torch.stack(ho_dec_list, dim=0))
            t_m, d_m = sum(c_tot) / len(c_tot), sum(c_dc) / len(c_dc)
            traj[f"L{L:02d}"] = f"{t_m:.2f}(dc={d_m:.2f},con={dc_con:.2f})"
            if L == 24:
                L24_metrics = {"L24_tot": round(t_m, 3), "L24_dc": round(d_m, 3), "L24_dc_con": round(dc_con, 3)}
    logits_all = F.linear(engine.final_mixer(hp), engine.lm_head_weight).float()
    logits_dec = torch.stack([logits_all[i, lp_list[i]] for i in range(Bp)], dim=0).cpu()
    if idx_sub is not None:
        sub_pr = [probes[i] for i in idx_sub]
        sub_lg = logits_dec[idx_sub]
        sc = score_variant_logits(sub_lg, sub_pr, engine.tokenizer)["summary"]["overall_reasoning"]
        return {**L24_metrics, "L39": traj["L39"], "ch": round(100 * sc["choice_acc"], 1), "t1": round(100 * sc["top1_acc"], 1), "p": round(sc["mean_prob"], 3), "m": round(sc["mean_margin"], 2)}

    sc_full = score_variant_logits(logits_dec, probes, engine.tokenizer)["summary"]
    soc: Dict[str, Any] = {}
    if run_socratic:
        s_prompts = [
            ("Seating", "Three people (Aria, Bram, Ciro) sit in seats 1, 2, 3 from left to right. Rule 1: Ciro is NOT in seat 3. Rule 2: Aria sits immediately to the right of Bram. Who sits in seat 1?"),
            ("Nerva", "Imagine a fictional universe where gravity pushes objects UP instead of down. On planet Nerva, if you drop a heavy iron hammer from a balcony, what happens to it?"),
            ("Trivia", "What is the capital city of Peru?"),
        ]
        for s_name, s_text in s_prompts:
            cur_ids = torch.tensor([engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": s_text}]), add_special_tokens=False)], dtype=torch.long, device=dev)
            gen_toks: List[int] = []
            for _ in range(96):
                am_s = torch.ones_like(cur_ids)
                pe_s, idx_s, conv_s = engine._make_pos_and_masks(cur_ids, am_s, cache=None)
                hs = engine.embed_tokens(cur_ids).repeat(1, 1, HC)
                for L in range(R):
                    layer = engine.layers[L]
                    if L == 1 and engine.ple_absorber is not None:
                        hs = hs + engine.ple_absorber(cur_ids, hs, engine.embed_tokens.weight).to(engine.dtype)
                    a_in, ha, ai = layer.attn_hyper_connection(hs)
                    ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_s) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_s, attention_mask=idx_s, cache=None)[0]
                    m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
                    mf = m_in.reshape(-1, D)
                    sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                    op_L = ops_40_gpu[L]
                    co = torch.zeros_like(mf) if op_L.get("is_zero", False) else eval_subcur_op(mf.float(), router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), T_list[L]), op_L).to(engine.dtype)
                    hs = hm + ((co + sh_o).view(1, cur_ids.shape[1], D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
                    if L in align_map:
                        hs = apply_align_any(hs, align_map[L], HC, D)
                nxt = int(F.linear(engine.final_mixer(hs[:, -1:]), engine.lm_head_weight)[0, 0].argmax().item())
                if nxt in (engine.tokenizer.eos_token_id, 248044, 248046):
                    break
                gen_toks.append(nxt)
                cur_ids = torch.cat([cur_ids, torch.tensor([[nxt]], dtype=torch.long, device=dev)], dim=1)
            soc[s_name] = {"rep4": round(_rep4(gen_toks), 3), "text": engine.tokenizer.decode(gen_toks, skip_special_tokens=True)}
    return {"probes": sc_full, "traj": traj, "socratic": soc}


@torch.no_grad()
def fit_seq_align(
    engine: Any,
    ops_40_gpu: List[Dict[str, Any]],
    T_list: List[float],
    mc_list: List[float],
    sc_list: List[float],
    E_cal: torch.Tensor,
    dec_pos_vec: List[int],
    lam_rel: float,
    role_mode: str = "both",
    state_dep_mode: str = "static",   # "static", "router_k8", "state_pc_k8"
    lam_cone: float = 2.0,
    tau_g: float = 0.05,
    ids_cal_opt: Optional[torch.Tensor] = None,
    am_cal_opt: Optional[torch.Tensor] = None,
) -> Tuple[Dict[int, Dict[str, Any]], Dict[int, torch.Tensor]]:
    D, HC, dev = engine.D, engine.HC, engine.device
    B, T, _ = E_cal.shape
    bs = 32
    ids_d = torch.zeros((B, T), dtype=torch.long, device=dev) if ids_cal_opt is None else ids_cal_opt.to(dev)
    am_d = torch.ones((B, T), dtype=torch.long, device=dev) if am_cal_opt is None else am_cal_opt.to(dev)
    h_ora = [E_cal[b0 : b0 + bs].to(dev).repeat(1, 1, HC).cpu() for b0 in range(0, B, bs)]
    h_cor = [x.clone() for x in h_ora]
    align_map: Dict[int, Dict[str, Any]] = {}
    dec_deltas: Dict[int, torch.Tensor] = {}

    for L in range(max(CHECKPOINTS) + 1):
        layer = engine.layers[L]
        rw_f = layer.mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        op_L = ops_40_gpu[L]
        Tv, mc, sc = float(T_list[L]), float(mc_list[L]), float(sc_list[L])

        for idx_b, b0 in enumerate(range(0, B, bs)):
            b1 = min(b0 + bs, B)
            nb = b1 - b0
            pe_b, idx_m, conv_m = engine._make_pos_and_masks(ids_d[b0:b1], am_d[b0:b1], cache=None)
            Eb = E_cal[b0:b1].to(dev)
            for st_list, is_ora in ((h_ora, True), (h_cor, False)):
                hx = st_list[idx_b].to(dev)
                if L == 1 and engine.ple_absorber is not None:
                    hx = hx + (engine.ple_absorber(ids_d[b0:b1], hx, engine.embed_tokens.weight).to(engine.dtype) if ids_cal_opt is not None else apply_ple_continuous(engine.ple_absorber, Eb, hx))
                a_in, ha, ai = layer.attn_hyper_connection(hx)
                ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_b, attention_mask=idx_m, cache=None)[0]
                m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
                mf = m_in.reshape(-1, D)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                if is_ora:
                    co = eval_chunks_mode(chunks_L, mf.float(), rw_f, "soft", Tv, mc if mc > 0.0 else None, sc).to(engine.dtype)
                elif op_L.get("is_zero", False):
                    co = torch.zeros_like(mf)
                else:
                    co = eval_subcur_op(mf.float(), router_probs_any(mf.float(), rw_f, Tv), op_L).to(engine.dtype)
                st_list[idx_b] = (hm + ((co + sh_o).view(nb, T, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)).cpu()
                del hx, a_in, ha, ai, ao, m_in, hm, mi, mf, sh_o, co
        del chunks_L

        if L in CHECKPOINTS:
            Ho_all = torch.cat(h_ora, dim=0).view(B, T, HC, D)
            Hc_all = torch.cat(h_cor, dim=0).view(B, T, HC, D)
            dec_o = torch.stack([Ho_all[i, dec_pos_vec[i]] for i in range(B)], dim=0).float()
            dec_c = torch.stack([Hc_all[i, dec_pos_vec[i]] for i in range(B)], dim=0).float()
            dec_deltas[L] = (dec_o - dec_c).mean(dim=0).cpu()

            mask_v = am_d.cpu() > 0
            w_tok = torch.zeros((B, T), dtype=torch.float32)
            for i in range(B):
                dp = dec_pos_vec[i]
                if role_mode == "dec_only":
                    w_tok[i, dp] = 1.0
                elif role_mode == "body_only":
                    w_tok[i, :dp] = 1.0
                else:
                    w_tok[i, :] = 1.0
                    w_tok[i, 0] = 2.0
                    w_tok[i, dp] = 10.0
            sel = mask_v & (w_tok > 0)
            Hc_s, Ho_s, ws = Hc_all[sel].to(dev).float(), Ho_all[sel].to(dev).float(), w_tok[sel].to(dev)
            if state_dep_mode == "static":
                al = fit_identity_anchored_procrustes(Hc_s, Ho_s, lam_rel=lam_rel, weights=ws, use_scale=False)
            else:
                if state_dep_mode == "router_k8":
                    rw_next = engine.layers[min(L + 1, engine.R - 1)].mlp.gate.weight.float().to(dev)
                    poles = build_antipodal_poles(rw_next, k_pairs=4)  # 8 pure-weight router poles!
                else:
                    poles = build_antipodal_poles(Hc_s.mean(dim=1), k_pairs=4)  # 8 contrastive state-PC poles!
                al = fit_state_dependent_spherical_Q(Hc_s, Ho_s, poles, lam_global=lam_rel, lam_cone=lam_cone, tau_g=tau_g, weights=ws)
            align_map[L] = al
            for idx_b in range(len(h_cor)):
                h_cor[idx_b] = apply_align_any(h_cor[idx_b].to(dev), al, HC, D).cpu()
            del Ho_all, Hc_all
    del h_ora, h_cor
    return align_map, dec_deltas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        torch.manual_seed(0)
        D, HC = 32, 4
        We, Wl = torch.randn(64, D), torch.randn(64, D)
        E_f, dp = build_wlm_wemb_continuous_map_flow(We, Wl, n_seqs=4, seq_len=8, tau=0.15, row_slice=64)
        Hc = torch.randn(20, HC, D)
        Ho = Hc + 0.1 * torch.randn_like(Hc)
        poles = build_antipodal_poles(torch.randn(16, D), k_pairs=4)
        al = fit_state_dependent_spherical_Q(Hc, Ho, poles, lam_global=2.0, lam_cone=2.0, tau_g=0.05)
        h_in = Hc[:4].view(2, 2, HC * D)
        h_out = apply_align_any(h_in, al, HC, D)
        norm_err = float((h_out.view(2, 2, HC, D).norm(dim=-1) - h_in.view(2, 2, HC, D).norm(dim=-1)).abs().max().item())
        assert norm_err < 1e-4 and E_f.shape == (4, 8, D) and dp == 7
        print(f"[zt_iter71b SMOKE PASS] Pure Q(h) spherical norm err={norm_err:.2e}, max_g={al['max_g']}, cone_deg={al['cone_diff_deg_vs_Q0'][:4]}")
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt70 = torch.load(str(OPS_70B_CACHE), map_location="cpu", weights_only=False)
    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    ops_g4_gpu = [{k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in op.items()} for op in ckpt70["ops_40L"]]
    T_50_65 = list(ckpt70["T_list"])
    mc_25 = [1.28 if L < 25 else 0.0 for L in range(R)]

    W_emb = engine.embed_tokens.weight.data
    W_lm = engine.lm_head_weight.data
    sys_ids = tok.encode("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n", add_special_tokens=False)
    mid_ids = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    pv, mv = W_emb[torch.tensor(sys_ids, device=dev)], W_emb[torch.tensor(mid_ids, device=dev)]

    E_ar0, dec_ar0 = build_continuous_wemb_eigen_flows(W_emb[:16384], n_seqs=96, seq_len=24, ar_rho=0.0, seed=711, prefix_vecs=pv, mid_vecs=mv)
    E_wmap, dec_wmap = build_wlm_wemb_continuous_map_flow(W_emb, W_lm, n_seqs=96, seq_len=24, tau=0.15, noise_mix=0.20, seed=712, prefix_vecs=pv, mid_vecs=mv, row_slice=16384)
    c_ar0 = float(F.cosine_similarity(E_ar0[:, len(sys_ids)+1 : len(sys_ids)+10].float(), E_ar0[:, len(sys_ids) : len(sys_ids)+9].float(), dim=-1).mean().item())
    c_wmap = float(F.cosine_similarity(E_wmap[:, len(sys_ids)+1 : len(sys_ids)+10].float(), E_wmap[:, len(sys_ids) : len(sys_ids)+9].float(), dim=-1).mean().item())
    print(f"  [Adjacent-Step Cosine Check] E_ar0={c_ar0:.3f} | E_wmap={c_wmap:.3f} (vs old smeared ar_rho=0.75!)", flush=True)

    m_t8 = capture_cont_flow_with_ple(engine, E_ar0[:64], [-1.0] * R, [0.0] * R, [1.0] * R, max_L=25, bs=32)
    sc_50_65 = [1.0] * R
    for L in range(25):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        X_sc = m_t8[L][:, 1:, :].float().reshape(-1, D)[::7][:384].to(dev)
        yn = eval_true_top8_chunks(chunks_L, X_sc, rw_f).norm(dim=-1)
        ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", T_50_65[L], 1.28, 1.0)
        sc_50_65[L] = min(12.0, max(0.5, float(torch.median(yn / ys.norm(dim=-1).clamp_min(1e-6)).item())))
        del chunks_L, X_sc, yn, ys
    del m_t8

    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = [len(s) - 1 for s in p_toks]
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1

    z_25_39 = set(range(25, 40))
    h_ref_40: List[torch.Tensor] = []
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
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            if L in z_25_39:
                co = torch.zeros_like(mf)
            else:
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                co = eval_chunks_mode(chunks_L, mf.float(), layer.mlp.gate.weight.float().to(dev), "soft", T_50_65[L], 1.28, sc_50_65[L]).to(engine.dtype)
                del chunks_L
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            h_ref_40.append(hp[:18].cpu())
        del hp

    # =========================================================================
    # PART 1: CONTRASTIVE STEERING (`dc_con`) & `Q_L(h)` EXISTENCE PROOF ON HELD-OUT HALF-B!
    # =========================================================================
    print("\n=== [PART 1: CONTRASTIVE STEERING & STATE-DEPENDENT `Q_L(h)` EXISTENCE PROOF -> HELD-OUT HALF-B!] ===", flush=True)
    half_B = list(range(9, 18))
    E_A = engine.embed_tokens(ids_p[:9])
    p1_diag: Dict[str, Any] = {}
    p1_diag["NoAlign"] = eval_full_or_subset(engine, ops_g4_gpu, T_50_65, {}, probes, ids_p, am_p, lp_list, h_ref_40, idx_sub=half_B)
    print(f"  [NoAlign                ] HELD-OUT Half-B = {p1_diag['NoAlign']}", flush=True)

    amap_A_both, dec_del_A = None, None
    p1_specs = [
        ("Static_Both_lam2", "both", "static", 2.0, 2.0),
        ("Static_BodyOnly_lam2", "body_only", "static", 2.0, 2.0),
        ("Static_DecOnly_lam2", "dec_only", "static", 2.0, 2.0),
        ("Q_h_RouterK8_lc1", "both", "router_k8", 2.0, 1.0),
        ("Q_h_RouterK8_lc03", "both", "router_k8", 2.0, 0.3),
        ("Q_h_StatePCK8_lc1", "both", "state_pc_k8", 2.0, 1.0),
    ]
    for nm, rmode, smode, lam, lc in p1_specs:
        am, dd = fit_seq_align(engine, ops_g4_gpu, T_50_65, mc_25, sc_50_65, E_A, lp_list[:9], lam_rel=lam, role_mode=rmode, state_dep_mode=smode, lam_cone=lc, ids_cal_opt=ids_p[:9], am_cal_opt=am_p[:9])
        if nm == "Static_Both_lam2":
            amap_A_both, dec_del_A = am, dd
        evB = eval_full_or_subset(engine, ops_g4_gpu, T_50_65, am, probes, ids_p, am_p, lp_list, h_ref_40, idx_sub=half_B)
        if smode != "static":
            evB["L14_max_g"] = am[14]["max_g"]
            evB["L14_cone_deg"] = am[14]["cone_diff_deg_vs_Q0"][:4]
        p1_diag[nm] = evB
        print(f"  [Fit-HalfA {nm:<21}] HELD-OUT Half-B = {evB}", flush=True)

    # =========================================================================
    # PART 2: 0-WORD-SALAD UN-SMEARED `AR0` & `(W_emb, W_lm)` — STATIC `Q_L` & STATE-DEPENDENT `Q_L(h)`!
    # =========================================================================
    print("\n=== [PART 2: 0-WORD-SALAD UN-SMEARED `AR0` & `(W_emb, W_lm)` CONTINUOUS FLOWS (STATIC & `Q_L(h)`!)] ===", flush=True)
    I_D = torch.eye(D, device=dev)
    p2_res: Dict[str, Any] = {}
    verified_saved = False
    specs = [
        ("F1_AR0_Static_lam5", E_ar0, [dec_ar0] * int(E_ar0.shape[0]), 5.0, "both", "static", 2.0),
        ("F2_WlmWemb_Static_lam5", E_wmap, [dec_wmap] * int(E_wmap.shape[0]), 5.0, "both", "static", 2.0),
        ("F2b_WlmWemb_DECOnly_lam2", E_wmap, [dec_wmap] * int(E_wmap.shape[0]), 2.0, "dec_only", "static", 2.0),
        ("F2c_WlmWemb_Q_h_RouterK8", E_wmap, [dec_wmap] * int(E_wmap.shape[0]), 5.0, "both", "router_k8", 1.5),
    ]
    for name, Ec, dvec, lam, rmode, smode, lc in specs:
        am, dd = fit_seq_align(engine, ops_g4_gpu, T_50_65, mc_25, sc_50_65, Ec, dvec, lam_rel=lam, role_mode=rmode, state_dep_mode=smode, lam_cone=lc)
        dec_cos = {f"L{L:02d}": round(float(F.cosine_similarity(dd[L].reshape(1, -1), dec_del_A[L].reshape(1, -1)).item()), 3) for L in CHECKPOINTS}
        q_key = "Q" if smode == "static" else "Q0"
        q_cos = {f"L{L:02d}": round(float(F.cosine_similarity((am[L][q_key].float().to(dev) - I_D).reshape(1, -1), (amap_A_both[L]["Q"].float().to(dev) - I_D).reshape(1, -1)).item()), 3) for L in CHECKPOINTS}
        ev = eval_full_or_subset(engine, ops_g4_gpu, T_50_65, am, probes, ids_p, am_p, lp_list, h_ref_40, idx_sub=None, run_socratic=True)
        ov, tr = ev["probes"]["overall_reasoning"], ev["probes"]["trivia_trap"]
        p2_res[name] = {"dec_delta_cos_vs_HalfA": dec_cos, "q_cos_vs_HalfA": q_cos, "Full_40L": ev}
        print(f"\n  [{name}] ch={100*ov['choice_acc']:.1f}% t1={100*ov['top1_acc']:.1f}% p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} | TRIV={100*tr['top1_acc']:.1f}%", flush=True)
        print(f"    traj: {ev['traj']}", flush=True)
        print(f"    dec_delta_cos vs HalfA: {dec_cos}", flush=True)
        print(f"    Q_cos         vs HalfA: {q_cos}", flush=True)
        for sk, sv in ev.get("socratic", {}).items():
            print(f"    [{sk}] rep4={sv['rep4']:.3f}: {sv['text'].replace(chr(10), ' / ')[:155]}", flush=True)
        if (not verified_saved) and ov["top1_acc"] >= 0.555 and tr["top1_acc"] <= 0.125:
            am_cpu = {L: {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in d.items()} for L, d in am.items()}
            torch.save({"name": name, "est_B": 2.929, "T_list": T_50_65, "ops_40L": ckpt70["ops_40L"], "align_map": am_cpu}, str(IMMUTABLE_71B_SNAP))
            verified_saved = True
            print(f"\n  *** [IMMUTABLE VERIFIED CHECKPOINT SAVED!] -> {IMMUTABLE_71B_SNAP} ***", flush=True)

    out = {"phase": "zt_iter71b_calm_microscope_of_Q_HalfA_and_continuous_Wlm_Wemb_flow", "elapsed_min": round((time.time() - t0) / 60.0, 2), "verified_saved": verified_saved, "p1_diag": p1_diag, "p2_res": p2_res}
    _atomic_json_save(out, out_dir / "zt_iter71b_calm_microscope_of_Q_HalfA_and_continuous_Wlm_Wemb_flow.json")
    print(f"\n[DONE] ZT-Iter 71B complete in {(time.time() - t0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
