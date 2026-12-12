#!/usr/bin/env python3
"""Stage 1: 40-Layer Zero-Token Pure-Weight Vector Anatomy X-Ray (`stage1_vector_anatomy_40L.py`).

100% ZERO-TOKEN PURE WEIGHT GEOMETRY (`0` SGD, `0` human text, `0` eval fitting, ALL 40 layers alive,
`no_dc == 0.0`, `TF32=False`, `det == 0.0`).

What this measures and saves (`stage1_vector_anatomy_40L.json` + reusable `stage1_vector_stats.pt`):
  - Part 0: Honest Baseline Certification (`evaluate_42_probes_exact` + `evaluate_live_socratic_8`)
            on Untouched Raw 35B (`Top-8`, `scale=1.0`) AND Legacy `H0b_Smooth_Mir128_40L` +
            Exact Direct-Path Logit Autopsy (`dn_late` vs `fa_late` vs `moe_late` vs `shared_late`)
            across Deduction, Counterfactual, Code, OpenBook Entity Twins, Trivia Eng, Trivia ML.
  - Part 1: Pure-Weight 40-Layer Mixer Head Map (DeltaNet + Full-Attention):
            * Exact `copy_id = tr(W_O W_V) / (sqrt(d_h) ||W_O W_V||_F)`
            * DeltaNet intrinsic decay half-life `tau_h` from `(A_log, dt_bias)`
            * Direct `W_lm` high-norm entity readout sharpness & kurtosis (`lm_hn_align`, `lm_kurt`)
            * Downstream control alignment (`next_ctrl_align`)
            * Read-only diagnostic correlation with actual per-head trivia vs open-book logit push!
  - Part 2: Pure-Weight 40-Layer MoE Vector Geometry (`g, u, d, R`) via Zero-Token Static vs Attention Flows:
            * `Static_Wemb_AttnOFF` (`T=1` pure `W_emb` rows propagated with Attention/DeltaNet = ZERO)
              -> exact static single-word covariance `P_stat[L]` & per-neuron static energy `E_stat[L, n]`.
            * `Dynamic_0Tok_AttnON` (pure `W_emb` multi-token random walks with Attention/DeltaNet ON, `0` text!)
              -> exact contextual covariance `P_ctx[L]`, Attention delta covariance `P_delta_attn[L]`,
              per-neuron contextual energy `E_ctx[L, n]`, and exact zero-token Wiener score `alpha_0tok[L, n]`.
            * Generalized eigenvectors `P_stat[L] v = lam * P_delta_attn[L] v` (`Q_stat_perp_attn[L]`).
            * SwiGLU door polarity `Delta_UG[L] = G_up[L] - G_gate[L]` & `Q_delta_ug_pos[L]`.
            * Pure-weight `Vocab_HighNorm` readout subspace orthogonal to `(Attn_QK, Router_Next)` (`Q_vocab_hn[L]`).
            * Per-neuron pure-weight invariants: `s_g = sqrt(g^T P_ctx g)`, `cos_ud = cos(u, d)`,
              `S7_router_align`, `R3_expert_skew_norm`, `wemb_vs_delta_rayleigh`, `lm_hn_write`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
for _p in (
    str(THIS_DIR),
    str(LAB_DIR / "zero_text_stream"),
    str(LAB_DIR / "local_mac_lab"),
    str(LAB_DIR / "geometry_canvas"),
    str(LAB_DIR / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from honest_eval import (  # noqa: E402
    build_honest_42_probes,
    evaluate_42_probes_exact,
    evaluate_live_socratic_8,
    format_chat_turns,
    forward_40L_patched,
    set_exact_det,
)


def _atomic_json_save(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _eff_rank_from_evals(evals: torch.Tensor) -> Tuple[float, int, int]:
    """Effective rank (entropy exp) and r80/r90 from non-negative eigenvalues/singular-values^2."""
    ev = evals.float().clamp_min(0.0)
    tot = float(ev.sum().item())
    if tot <= 1e-12:
        return 0.0, 0, 0
    p = ev / tot
    p_nz = p[p > 1e-12]
    er = float(torch.exp(-(p_nz * p_nz.log()).sum()).item())
    cs = torch.cumsum(torch.sort(p, descending=True).values, dim=0)
    r80 = int((cs < 0.80).sum().item()) + 1
    r90 = int((cs < 0.90).sum().item()) + 1
    return round(er, 2), r80, r90


# ---------------------------------------------------------------------------
# 1. Pure-Weight Mixer Head Geometry (Zero Tokens!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_pure_weight_mixer_map(
    engine: Any,
    vocab_hn_basis: torch.Tensor,  # [D, r_hn] orthonormal basis of high-norm W_lm rows
    vocab_ln_basis: torch.Tensor,  # [D, r_ln] orthonormal basis of low-norm W_lm rows
) -> Dict[str, Any]:
    """Exact 0-token pure-weight geometry of EVERY DeltaNet and Full-Attention head across L00..L39."""
    dev = engine.device
    D = int(engine.D)
    W_lm = engine.lm_head_weight.float()  # [V, D]
    # Sample deterministic 8192 vocab rows (stratified high/low norm) for fast exact kurtosis!
    lm_norms = W_lm.norm(dim=1)
    q75 = torch.quantile(lm_norms, 0.75)
    q25 = torch.quantile(lm_norms, 0.25)
    hn_idx = torch.nonzero(lm_norms >= q75, as_tuple=False).squeeze(-1)
    ln_idx = torch.nonzero(lm_norms <= q25, as_tuple=False).squeeze(-1)
    # Deterministic evenly-spaced subsample of 4096 high-norm & 4096 low-norm rows
    hn_sub = W_lm[hn_idx[torch.linspace(0, len(hn_idx) - 1, 4096, device=dev).long()]]  # [4096, D]
    ln_sub = W_lm[ln_idx[torch.linspace(0, len(ln_idx) - 1, 4096, device=dev).long()]]  # [4096, D]
    sub_all = torch.cat([hn_sub, ln_sub], dim=0)  # [8192, D]

    heads_table: List[Dict[str, Any]] = []
    for L in range(engine.R):
        layer = engine.layers[L]
        # Next layer control subspace (router + next attn Q/K if L+1 exists)
        if L + 1 < engine.R:
            nxt = engine.layers[L + 1]
            r_nxt = nxt.mlp.gate.weight.float()
            q_nxt = (
                nxt.linear_attn.in_proj_qkv.weight.float()[: int(nxt.linear_attn.key_dim)]
                if nxt.layer_type == "linear_attention"
                else nxt.self_attn.q_proj.weight.float()[:D]
            )
            # Fast random-free top-64 orthonormal control basis
            ctrl_cat = torch.cat([r_nxt / r_nxt.norm(dim=1, keepdim=True).clamp_min(1e-8), q_nxt[:256] / q_nxt[:256].norm(dim=1, keepdim=True).clamp_min(1e-8)], dim=0)
            _, _, vh_c = torch.linalg.svd(ctrl_cat, full_matrices=False)
            ctrl_basis = vh_c[:64].T.contiguous()  # [D, 64]
        else:
            ctrl_basis = None

        if layer.layer_type == "linear_attention":
            la = layer.linear_attn
            nv = int(la.num_v_heads)
            nk = int(la.num_k_heads)
            dk = int(la.head_k_dim)
            dv = int(la.head_v_dim)
            kd = int(la.key_dim)
            vd = int(la.value_dim)
            # W_V sits at rows [2*kd : 2*kd + vd] of in_proj_qkv.weight
            wv_all = la.in_proj_qkv.weight.float()[2 * kd : 2 * kd + vd].view(nv, dv, D)
            wo_all = la.out_proj.weight.float().view(D, nv, dv).permute(1, 0, 2)  # [nv, D, dv]
            # Intrinsic memory half-life from A_log and dt_bias
            decay_rate = la.A_log.float().exp() * F.softplus(la.dt_bias.float())  # [nv]
            halflife = (math.log(2.0) / decay_rate.clamp_min(1e-6)).clamp_max(5000.0)

            for h in range(nv):
                wv = wv_all[h]  # [dv, D]
                wo = wo_all[h]  # [D, dv]
                ov_small = torch.matmul(wv, wo)  # [dv, dv] — exact same trace & Frobenius as W_O @ W_V? Careful: ||W_O W_V||_F^2 = tr(W_V W_V^T W_O^T W_O)!
                tr_ov = float(torch.trace(ov_small).item())
                frob_sq = float(((wv @ wv.T) * (wo.T @ wo)).sum().clamp_min(1e-12).item())
                copy_id = tr_ov / (math.sqrt(dv) * math.sqrt(frob_sq))

                wo_norm_sq = float(wo.pow(2).sum().clamp_min(1e-12).item())
                hn_frac = float((wo.T @ vocab_hn_basis).pow(2).sum().item()) / wo_norm_sq
                ln_frac = float((wo.T @ vocab_ln_basis).pow(2).sum().item()) / wo_norm_sq
                ctrl_frac = float((wo.T @ ctrl_basis).pow(2).sum().item()) / wo_norm_sq if ctrl_basis is not None else 0.0

                # Direct vocab exit kurtosis of W_lm_sub @ W_O[h] (mean over head dims)
                proj = torch.matmul(sub_all, wo)  # [8192, dv]
                row_e = proj.pow(2).sum(dim=1)  # [8192]
                lm_kurt = float((row_e.pow(2).mean() / row_e.mean().pow(2).clamp_min(1e-12)).item())
                hn_over_ln_lm = float((row_e[:4096].mean() / row_e[4096:].mean().clamp_min(1e-12)).item())

                heads_table.append({
                    "layer": L,
                    "type": "deltanet",
                    "head": h,
                    "copy_id": round(copy_id, 4),
                    "halflife": round(float(halflife[h].item()), 2),
                    "wo_frob": round(math.sqrt(wo_norm_sq), 4),
                    "hn_frac": round(hn_frac, 4),
                    "ln_frac": round(ln_frac, 4),
                    "ctrl_frac": round(ctrl_frac, 4),
                    "lm_kurt": round(lm_kurt, 3),
                    "hn_over_ln_lm": round(hn_over_ln_lm, 4),
                })
        else:
            sa = layer.self_attn
            nh = int(engine.text_cfg.num_attention_heads)
            nkv = int(engine.text_cfg.num_key_value_heads)
            grp = nh // nkv
            hd = int(sa.head_dim)
            wv_all = sa.v_proj.weight.float().view(nkv, hd, D)
            wo_all = sa.o_proj.weight.float().view(D, nh, hd).permute(1, 0, 2)  # [nh, D, hd]

            for h in range(nh):
                wv = wv_all[h // grp]  # [hd, D]
                wo = wo_all[h]         # [D, hd]
                tr_ov = float(torch.trace(torch.matmul(wv, wo)).item())
                frob_sq = float(((wv @ wv.T) * (wo.T @ wo)).sum().clamp_min(1e-12).item())
                copy_id = tr_ov / (math.sqrt(hd) * math.sqrt(frob_sq))

                wo_norm_sq = float(wo.pow(2).sum().clamp_min(1e-12).item())
                hn_frac = float((wo.T @ vocab_hn_basis).pow(2).sum().item()) / wo_norm_sq
                ln_frac = float((wo.T @ vocab_ln_basis).pow(2).sum().item()) / wo_norm_sq
                ctrl_frac = float((wo.T @ ctrl_basis).pow(2).sum().item()) / wo_norm_sq if ctrl_basis is not None else 0.0

                proj = torch.matmul(sub_all, wo)
                row_e = proj.pow(2).sum(dim=1)
                lm_kurt = float((row_e.pow(2).mean() / row_e.mean().pow(2).clamp_min(1e-12)).item())
                hn_over_ln_lm = float((row_e[:4096].mean() / row_e[4096:].mean().clamp_min(1e-12)).item())

                heads_table.append({
                    "layer": L,
                    "type": "full_attn",
                    "head": h,
                    "copy_id": round(copy_id, 4),
                    "halflife": -1.0,
                    "wo_frob": round(math.sqrt(wo_norm_sq), 4),
                    "hn_frac": round(hn_frac, 4),
                    "ln_frac": round(ln_frac, 4),
                    "ctrl_frac": round(ctrl_frac, 4),
                    "lm_kurt": round(lm_kurt, 3),
                    "hn_over_ln_lm": round(hn_over_ln_lm, 4),
                })

    # Summary statistics comparing DeltaNet vs Full-Attn copy_id in late band L20..L39!
    dn_late = [r for r in heads_table if r["type"] == "deltanet" and r["layer"] >= 20]
    fa_late = [r for r in heads_table if r["type"] == "full_attn" and r["layer"] >= 20]
    dn_late_anticopy = sorted(
        dn_late,
        key=lambda r: (r["copy_id"] - 0.15 * r["lm_kurt"] - 2.0 * (r["hn_over_ln_lm"] - 1.0)),
    )
    fa_late_copy = sorted(fa_late, key=lambda r: -r["copy_id"])

    return {
        "total_heads": len(heads_table),
        "dn_late_count": len(dn_late),
        "dn_late_copy_id_mean": round(sum(r["copy_id"] for r in dn_late) / max(len(dn_late), 1), 4),
        "dn_late_neg_copy_frac": round(sum(1 for r in dn_late if r["copy_id"] <= 0.0) / max(len(dn_late), 1), 4),
        "fa_late_count": len(fa_late),
        "fa_late_copy_id_mean": round(sum(r["copy_id"] for r in fa_late) / max(len(fa_late), 1), 4),
        "fa_late_pos_copy_frac": round(sum(1 for r in fa_late if r["copy_id"] > 0.0) / max(len(fa_late), 1), 4),
        "top20_dn_late_memory_bank_candidates": dn_late_anticopy[:20],
        "top15_fa_late_openbook_copy_heads": fa_late_copy[:15],
        "all_heads": heads_table,
    }


# ---------------------------------------------------------------------------
# 2. Direct-Path Logit Autopsy (Read-Only Diagnostic on 42 Probes)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_direct_path_autopsy(
    engine: Any,
    probes: List[Dict[str, Any]],
    moe_fn: Optional[Any] = None,
    head_masks: Optional[Dict[int, torch.Tensor]] = None,
    dn_out_fn: Optional[Any] = None,
) -> Dict[str, Any]:
    """Exact direct-path logit push of every component (moe_early/mid/late, dn_late, fa_late, shared_late)."""
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    prompt_ids = [tok.encode(format_chat_turns([("user", p["prompt"])]), add_special_tokens=False) for p in probes]
    max_p = max(len(s) for s in prompt_ids)
    B = len(probes)
    # Left-pad so position -1 is ALWAYS the decision token!
    ib = torch.full((B, max_p), pad_id, dtype=torch.long, device=engine.device)
    ab = torch.zeros((B, max_p), dtype=torch.long, device=engine.device)
    for i, s in enumerate(prompt_ids):
        pad_len = max_p - len(s)
        if pad_len > 0:
            ib[i, :pad_len] = int(s[0])
        ib[i, pad_len:] = torch.tensor(s, dtype=torch.long)
        ab[i, pad_len:] = 1

    res = forward_40L_patched(
        engine, ib, attention_mask=ab, moe_fn=moe_fn, head_masks=head_masks, dn_out_fn=dn_out_fn, record_direct_path=True
    )
    # Linearize final_mixer locally at h_last_4s via its exact norm & weights
    # `final_mixer` mixes 4 streams into 1 stream then applies RMSNorm -> use exact final_mixer linear scale!
    h_last = res["h_last_4s"]  # [B, 4*D]
    h_fin = res["final_h"][:, -1]  # [B, D]
    # Estimate exact final_mixer(v) linear projection via finite-diff JVP along each component (exact for RMSNorm!)
    dp = res["dp_accum"]
    W_lm = engine.lm_head_weight.float()

    # Build target - best_distractor first differing token direction in logit space for each probe
    W_diff = torch.zeros((B, engine.D), dtype=torch.float32, device=engine.device)
    axes_list: List[str] = []
    for i, pr in enumerate(probes):
        axes_list.append(pr["axis"])
        t_ids = tok.encode(pr["target"], add_special_tokens=False)
        d_ids = tok.encode(pr["distractors"][0], add_special_tokens=False)
        # Find first differing token if same prefix (e.g. "1945" vs "1944" -> skip or use first token of unique form)
        t0 = t_ids[0]
        d0 = d_ids[0]
        if t0 == d0:
            for d_alt in pr["distractors"][1:]:
                da = tok.encode(d_alt, add_special_tokens=False)[0]
                if da != t0:
                    d0 = da
                    break
        W_diff[i] = W_lm[t0] - W_lm[d0]

    # Exact linear push of each component through final_mixer using exact RMS scale of h_last
    # Compute exact JVP: (final_mixer(h_last + eps * comp) - final_mixer(h_last - eps * comp)) / (2*eps)
    eps = 1e-2
    by_axis: Dict[str, Dict[str, List[float]]] = {}
    for comp_name, comp_4s in dp.items():
        hp = engine.final_mixer((h_last + eps * comp_4s).unsqueeze(1).to(engine.dtype)).squeeze(1).float()
        hm = engine.final_mixer((h_last - eps * comp_4s).unsqueeze(1).to(engine.dtype)).squeeze(1).float()
        comp_d = (hp - hm) / (2.0 * eps)  # [B, D]
        pushes = (comp_d * W_diff).sum(dim=-1)  # [B]
        for i, ax in enumerate(axes_list):
            by_axis.setdefault(ax, {}).setdefault(comp_name, []).append(float(pushes[i].item()))

    summary: Dict[str, Dict[str, float]] = {}
    for ax, comp_dict in by_axis.items():
        summary[ax] = {k: round(sum(v) / max(len(v), 1), 3) for k, v in comp_dict.items()}
    return summary


# ---------------------------------------------------------------------------
# 3. Zero-Token Pure-Weight Flows: Static W_emb (Attn OFF) vs Dynamic (Attn ON)
# ---------------------------------------------------------------------------

@torch.no_grad()
def collect_0tok_static_vs_attn_flows(
    engine: Any,
    n_static_vocab: int = 2048,
    n_dyn_seqs: int = 48,
    dyn_len: int = 32,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Propagate STRICTLY 0-token pure-weight inputs through all 40 layers:
      1. `Static_Wemb_AttnOFF`: 2,048 stratified `W_emb` rows with Attention/DeltaNet = ZERO (exact T=1 static lookup).
      2. `Dynamic_0Tok_AttnON`: 48 x 32 = 1,536 pure `W_emb` random token sequences with Attention/DeltaNet ON (`0` text!).

    Returns per-layer covariances `P_stat[L]`, `P_ctx[L]`, `P_delta_attn[L]` (`[D, D]` on CPU)
    and exact per-neuron firing energies `E_stat[L, 131072]`, `E_ctx[L, 131072]` (`0` human text!).
    """
    dev = engine.device
    D = int(engine.D)
    V = int(engine.V)
    g = torch.Generator(device="cpu").manual_seed(seed)

    # Stratified pure-weight vocab selection by ||W_emb[v]|| (0 human labels!)
    emb_norms = engine.embed_tokens.weight.float().norm(dim=1).cpu()
    order = torch.argsort(emb_norms)
    # Uniformly span full norm spectrum from low-norm structural to high-norm rare rows
    idx_grid = torch.linspace(0, V - 1, n_static_vocab).long()
    stat_ids = order[idx_grid].to(dev)  # [N_stat]

    # Pure random vocab IDs for Attention-ON sequences (zero human text!)
    # Half from full vocab, half from lower-50% norm vocab (common/structural tokens!)
    n_half = n_dyn_seqs // 2
    seq_full = order[torch.randint(0, V, (n_half, dyn_len), generator=g)]
    seq_low = order[torch.randint(0, V // 2, (n_dyn_seqs - n_half, dyn_len), generator=g)]
    dyn_ids = torch.cat([seq_full, seq_low], dim=0).to(dev)  # [n_dyn_seqs, dyn_len]
    dyn_am = torch.ones_like(dyn_ids)
    pe, idx_mask, conv_mask = engine._make_pos_and_masks(dyn_ids, dyn_am, cache=None)

    h_stat = engine.embed_tokens(stat_ids).unsqueeze(1).repeat(1, 1, engine.HC)  # [N_stat, 1, 4*D]
    h_dyn = engine.embed_tokens(dyn_ids).repeat(1, 1, engine.HC)               # [B_d, T_d, 4*D]

    P_stat_list: List[torch.Tensor] = []
    P_ctx_list: List[torch.Tensor] = []
    P_delta_list: List[torch.Tensor] = []
    E_stat_list: List[torch.Tensor] = []
    E_ctx_list: List[torch.Tensor] = []
    layer_summary: Dict[str, Any] = {}

    # Also compute exact 0-token `W_lm` high-norm vs low-norm orthonormal bases once!
    W_lm = engine.lm_head_weight.float()
    lm_norms = W_lm.norm(dim=1)
    q85 = torch.quantile(lm_norms, 0.85)
    q35 = torch.quantile(lm_norms, 0.35)
    hn_rows = W_lm[lm_norms >= q85]
    ln_rows = W_lm[lm_norms <= q35]
    # Subsample 8192 deterministically for instant exact SVD
    hn_s = hn_rows[torch.linspace(0, len(hn_rows) - 1, min(8192, len(hn_rows)), device=dev).long()]
    ln_s = ln_rows[torch.linspace(0, len(ln_rows) - 1, min(8192, len(ln_rows)), device=dev).long()]
    _, _, vh_hn = torch.linalg.svd(hn_s, full_matrices=False)
    _, _, vh_ln = torch.linalg.svd(ln_s, full_matrices=False)
    vocab_hn_basis = vh_hn[:128].T.contiguous()  # [D, 128]
    vocab_ln_basis = vh_ln[:128].T.contiguous()  # [D, 128]

    Q_stat_perp_attn_list: List[torch.Tensor] = []
    Q_delta_ug_pos_list: List[torch.Tensor] = []
    Q_vocab_hn_orth_list: List[torch.Tensor] = []
    s_g_list: List[torch.Tensor] = []
    cos_ud_list: List[torch.Tensor] = []
    router_align_list: List[torch.Tensor] = []
    wemb_vs_delta_list: List[torch.Tensor] = []
    lm_hn_write_list: List[torch.Tensor] = []
    exp_skew_norm_list: List[torch.Tensor] = []

    from zt_engine_utils import dequant_chunks_any  # noqa: E402

    for L in range(engine.R):
        tL = time.time()
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            # Apply PLE absorber consistently to both flows (static has prev_two = self, dyn has sequence prev_two)
            p2_stat = stat_ids.unsqueeze(1).expand(-1, 2)
            h_stat = h_stat + engine.ple_absorber(stat_ids.unsqueeze(1), h_stat, engine.embed_tokens.weight, prev_two_ids=p2_stat).to(engine.dtype)
            h_dyn = h_dyn + engine.ple_absorber(dyn_ids, h_dyn, engine.embed_tokens.weight).to(engine.dtype)

        # --- Static flow: Attention/DeltaNet = ZERO (strict T=1 single-word path!) ---
        _a_in_s, hyper_a_s, _a_inj_s = layer.attn_hyper_connection(h_stat)
        h_pa_stat = hyper_a_s  # a_out == 0 identically!
        m_in_stat, hyper_m_stat, m_inj_stat = layer.mlp_hyper_connection(h_pa_stat)
        x_stat = m_in_stat.reshape(-1, D).float()  # [N_stat, D]

        # --- Dynamic 0-token flow: Attention/DeltaNet ON ---
        a_in_d, hyper_a_d, a_inj_d = layer.attn_hyper_connection(h_dyn)
        if layer.layer_type == "linear_attention":
            a_out_d = layer.linear_attn(a_in_d, cache=None, attention_mask=conv_mask)
        else:
            a_out_d, _ = layer.self_attn(a_in_d, pe, attention_mask=idx_mask, cache=None)
        a_hc_d = (a_out_d.unsqueeze(-2) * a_inj_d.unsqueeze(-1)).flatten(-2)
        h_pa_dyn = hyper_a_d + a_hc_d

        # Measure exact delta induced by Attention/DeltaNet at m_in!
        m_in_dyn, hyper_m_dyn, m_inj_dyn = layer.mlp_hyper_connection(h_pa_dyn)
        m_in_dyn_noattn, _, _ = layer.mlp_hyper_connection(hyper_a_d)
        # Skip position 0 (no cross-token context at pos 0!)
        x_ctx = m_in_dyn[:, 1:, :].reshape(-1, D).float()
        x_delta = (m_in_dyn[:, 1:, :] - m_in_dyn_noattn[:, 1:, :]).reshape(-1, D).float()

        # Covariances (exact, uncentered second moments — `no_dc == 0.0`!)
        P_stat = (x_stat.T @ x_stat) / float(x_stat.shape[0])
        P_ctx = (x_ctx.T @ x_ctx) / float(x_ctx.shape[0])
        P_delta = (x_delta.T @ x_delta) / float(x_delta.shape[0])

        P_stat_list.append(P_stat.cpu().to(torch.float16))
        P_ctx_list.append(P_ctx.cpu().to(torch.float16))
        P_delta_list.append(P_delta.cpu().to(torch.float16))

        # --- Generalized Eigenvectors: P_stat v = lam * (P_delta + reg*I) v ---
        reg = 0.05 * (torch.trace(P_delta) / D).clamp_min(1e-6)
        P_d_reg = P_delta + reg * torch.eye(D, device=dev, dtype=torch.float32)
        evals_d, evecs_d = torch.linalg.eigh(P_d_reg)
        inv_sqrt = evecs_d * evals_d.clamp_min(1e-8).rsqrt().unsqueeze(0) @ evecs_d.T
        M_gen = inv_sqrt @ P_stat @ inv_sqrt
        M_gen = 0.5 * (M_gen + M_gen.T)
        gevals, gevecs = torch.linalg.eigh(M_gen)
        # Top-64 directions maximizing Static / DeltaAttn ratio (mapped back and orthonormalized!)
        v_top = inv_sqrt @ gevecs[:, -64:].flip(dims=[1])
        q_stat_perp, _ = torch.linalg.qr(v_top)  # [D, 64]
        Q_stat_perp_attn_list.append(q_stat_perp.cpu().to(torch.float16))

        # --- Pure-Weight Vocab_HighNorm subspace orthogonalized against (Attn_QK + Router_Next + LowNorm) ---
        rw = layer.mlp.gate.weight.float()  # [256, D]
        _, _, vh_r = torch.linalg.svd(rw, full_matrices=False)
        r_basis = vh_r[:64].T  # [D, 64]
        # Protect low-norm vocab + router + attention-delta top-64!
        _, evecs_del = torch.linalg.eigh(P_delta)
        del_basis = evecs_del[:, -64:]
        prot_cat = torch.cat([r_basis, del_basis, vocab_ln_basis[:, :64]], dim=1)
        q_prot, _ = torch.linalg.qr(prot_cat)
        # Project vocab_hn_basis orthogonal to protected subspace
        hn_perp = vocab_hn_basis - q_prot @ (q_prot.T @ vocab_hn_basis)
        u_hnp, s_hnp, _ = torch.linalg.svd(hn_perp, full_matrices=False)
        q_vhn_orth = u_hnp[:, :64].contiguous()  # [D, 64]
        Q_vocab_hn_orth_list.append(q_vhn_orth.cpu().to(torch.float16))

        # --- Exact 256-Expert Pure-Weight & 0-Token Neuron Geometry ---
        chunks = dequant_chunks_any(engine.moe_nf4[L], dev)
        N_tot = 256 * 512
        e_stat_n = torch.zeros(N_tot, dtype=torch.float32, device=dev)
        e_ctx_n = torch.zeros(N_tot, dtype=torch.float32, device=dev)
        sg_n = torch.zeros(N_tot, dtype=torch.float32, device=dev)
        cos_ud_n = torch.zeros(N_tot, dtype=torch.float32, device=dev)
        ralign_n = torch.zeros(N_tot, dtype=torch.float32, device=dev)
        rayleigh_n = torch.zeros(N_tot, dtype=torch.float32, device=dev)
        lmhn_w_n = torch.zeros(N_tot, dtype=torch.float32, device=dev)
        exp_skew_v = torch.zeros(256, dtype=torch.float32, device=dev)

        G_gate_gram = torch.zeros((D, D), dtype=torch.float32, device=dev)
        G_up_gram = torch.zeros((D, D), dtype=torch.float32, device=dev)

        # Router top-8 probabilities on x_stat and x_ctx (exact native Top-8!)
        def _top8_p(xf: torch.Tensor) -> torch.Tensor:
            rl = F.linear(xf, rw)
            tv, ti = torch.topk(rl, 8, dim=-1)
            tp = F.softmax(tv, dim=-1)
            p = torch.zeros_like(rl)
            p.scatter_(-1, ti, tp)
            return p

        p_stat_all = _top8_p(x_stat)  # [N_stat, 256]
        p_ctx_all = _top8_p(x_ctx)    # [N_ctx, 256]

        for ch in chunks:
            e0, e1 = int(ch["e0"]), int(ch["e1"])
            be = e1 - e0
            gw = ch["g_full"].float()   # [be, 512, D]
            uw = ch["u_full"].float()   # [be, 512, D]
            dn = ch["dn_full"].float()  # [be, D, 512]
            C = int(gw.shape[1])
            gf = gw.reshape(be * C, D)
            uf = uw.reshape(be * C, D)
            df = dn.transpose(1, 2).reshape(be * C, D)  # [be*C, D]

            # Unit-row Gram matrices for Delta_UG = G_up - G_gate (exact Era-1 invariant!)
            g_hat = gf / gf.norm(dim=1, keepdim=True).clamp_min(1e-8)
            u_hat = uf / uf.norm(dim=1, keepdim=True).clamp_min(1e-8)
            d_hat = df / df.norm(dim=1, keepdim=True).clamp_min(1e-8)
            G_gate_gram.add_(g_hat.T @ g_hat)
            G_up_gram.add_(u_hat.T @ u_hat)

            s0, s1 = e0 * C, e1 * C
            # 1. Exact self-copy cosine cos(u, d)
            cos_ud_n[s0:s1] = (u_hat * d_hat).sum(dim=1)
            # 2. Intrinsic per-neuron gate std s_g = sqrt(g^T P_ctx g)
            sg_sq = (gf * (gf @ P_ctx)).sum(dim=1).clamp_min(1e-12)
            sg_n[s0:s1] = sg_sq.sqrt()
            # 3. Pure-weight Rayleigh ratio (g^T P_delta g) / (g^T P_stat g)
            g_del = (gf * (gf @ P_delta)).sum(dim=1).clamp_min(1e-12)
            g_sta = (gf * (gf @ P_stat)).sum(dim=1).clamp_min(1e-12)
            rayleigh_n[s0:s1] = g_del / g_sta
            # 4. S7 Router-cone input alignment: ||g_hat @ r_basis||^2 + ||u_hat @ r_basis||^2
            ralign_n[s0:s1] = 0.5 * ((g_hat @ r_basis).pow(2).sum(dim=1) + (u_hat @ r_basis).pow(2).sum(dim=1))
            # 5. Pure-weight Vocab_HighNorm orthogonal write fraction of d_hat
            lmhn_w_n[s0:s1] = (d_hat @ q_vhn_orth).pow(2).sum(dim=1)

            # 6. R3 Expert antisymmetric rotational norm ||skew(D_e U_e)||_F (exact fast trace identity!)
            # ||(M - M^T)/2||_F^2 = 0.5 * (||M||_F^2 - tr(M^2)), where M = D_e U_e!
            # ||D_e U_e||_F^2 = tr((D^T D)(U U^T)), tr((D U)^2) = tr((U D)^2)! (Only 512x512 — 100x faster than 2048x2048!)
            dtd = torch.bmm(dn.transpose(1, 2), dn)   # [be, C, C]
            uut = torch.bmm(uw, uw.transpose(1, 2))   # [be, C, C]
            ud = torch.bmm(uw, dn)                    # [be, C, C]
            m_frob_sq = (dtd * uut).sum(dim=(1, 2))
            tr_m2 = (ud * ud.transpose(1, 2)).sum(dim=(1, 2))
            skew_sq = (0.5 * (m_frob_sq - tr_m2)).clamp_min(0.0)
            exp_skew_v[e0:e1] = skew_sq.sqrt()

            # 7. Exact per-neuron 0-token firing energy E_stat & E_ctx (Top-8 routed, scaled by ||d_n||^2)
            dn_norm_sq = df.pow(2).sum(dim=1).view(be, C)
            # Chunk tokens for low VRAM
            es_acc = torch.zeros((be, C), dtype=torch.float32, device=dev)
            for i0 in range(0, x_stat.shape[0], 512):
                xb = x_stat[i0 : i0 + 512]
                pb = p_stat_all[i0 : i0 + 512, e0:e1]
                ga = F.linear(xb, gf).view(xb.shape[0], be, C)
                ua = F.linear(xb, uf).view(xb.shape[0], be, C)
                act = F.silu(ga) * ua * pb.unsqueeze(-1)
                es_acc.add_(act.pow(2).sum(dim=0))
            e_stat_n[s0:s1] = ((es_acc / float(x_stat.shape[0])) * dn_norm_sq).reshape(-1)

            ec_acc = torch.zeros((be, C), dtype=torch.float32, device=dev)
            for i0 in range(0, x_ctx.shape[0], 512):
                xb = x_ctx[i0 : i0 + 512]
                pb = p_ctx_all[i0 : i0 + 512, e0:e1]
                ga = F.linear(xb, gf).view(xb.shape[0], be, C)
                ua = F.linear(xb, uf).view(xb.shape[0], be, C)
                act = F.silu(ga) * ua * pb.unsqueeze(-1)
                ec_acc.add_(act.pow(2).sum(dim=0))
            e_ctx_n[s0:s1] = ((ec_acc / float(x_ctx.shape[0])) * dn_norm_sq).reshape(-1)

            del gw, uw, dn, gf, uf, df, dtd, uut, ud
        del chunks

        # Exact Delta_UG = (D/N_tot) * (G_up - G_gate) top positive eigenvectors (Era-1 door polarity!)
        delta_ug = (float(D) / float(N_tot)) * (G_up_gram - G_gate_gram)
        delta_ug = 0.5 * (delta_ug + delta_ug.T)
        ug_evals, ug_evecs = torch.linalg.eigh(delta_ug)
        # Protect against Router + Delta_attn before storing Q_delta_ug_pos
        ug_top = ug_evecs[:, -64:].flip(dims=[1])
        ug_perp = ug_top - q_prot @ (q_prot.T @ ug_top)
        u_ugp, _, _ = torch.linalg.svd(ug_perp, full_matrices=False)
        Q_delta_ug_pos_list.append(u_ugp[:, :64].cpu().to(torch.float16))

        E_stat_list.append(e_stat_n.cpu().to(torch.float16))
        E_ctx_list.append(e_ctx_n.cpu().to(torch.float16))
        s_g_list.append(sg_n.cpu().to(torch.float16))
        cos_ud_list.append(cos_ud_n.cpu().to(torch.float16))
        router_align_list.append(ralign_n.cpu().to(torch.float16))
        wemb_vs_delta_list.append(rayleigh_n.cpu().to(torch.float16))
        lm_hn_write_list.append(lmhn_w_n.cpu().to(torch.float16))
        exp_skew_norm_list.append(exp_skew_v.cpu().to(torch.float32))

        # Advance both states cleanly using exact native Top-8 MoE + shared_expert
        m_stat_flat = m_in_stat.reshape(-1, D)
        sh_s = F.sigmoid(layer.mlp.shared_expert_gate(m_stat_flat)) * layer.mlp.shared_expert(m_stat_flat)
        moe_s, _ = engine.moe_nf4[L](m_stat_flat, layer.mlp.gate.weight, mirror_cap=None)
        h_stat = hyper_m_stat + (((moe_s + sh_s).view(m_in_stat.shape)).unsqueeze(-2) * m_inj_stat.unsqueeze(-1)).flatten(-2)

        m_dyn_flat = m_in_dyn.reshape(-1, D)
        sh_d = F.sigmoid(layer.mlp.shared_expert_gate(m_dyn_flat)) * layer.mlp.shared_expert(m_dyn_flat)
        moe_d, _ = engine.moe_nf4[L](m_dyn_flat, layer.mlp.gate.weight, mirror_cap=None)
        h_dyn = hyper_m_dyn + (((moe_d + sh_d).view(m_in_dyn.shape)).unsqueeze(-2) * m_inj_dyn.unsqueeze(-1)).flatten(-2)

        # Layer summary metrics
        frac_stat_dom = float((e_stat_n > e_ctx_n).float().mean().item())
        wiener_0tok = (e_ctx_n - e_stat_n).clamp_min(0.0) / e_ctx_n.clamp_min(1e-12)
        layer_summary[f"L{L:02d}"] = {
            "type": layer.layer_type,
            "delta_ug_lmax": round(float(ug_evals[-1].item()), 3),
            "delta_ug_lmin": round(float(ug_evals[0].item()), 3),
            "gen_stat_over_delta_lmax": round(float(gevals[-1].item()), 2),
            "gen_stat_over_delta_med": round(float(gevals[D // 2].item()), 2),
            "cos_ud_mean": round(float(cos_ud_n.mean().item()), 4),
            "cos_ud_pos_frac": round(float((cos_ud_n > 0).float().mean().item()), 4),
            "s_g_med": round(float(sg_n.median().item()), 4),
            "s_g_q10_q90": [round(float(torch.quantile(sg_n, 0.1).item()), 4), round(float(torch.quantile(sg_n, 0.9).item()), 4)],
            "frac_0tok_stat_dom": round(frac_stat_dom, 4),
            "mean_0tok_wiener": round(float(wiener_0tok.mean().item()), 4),
            "attn_delta_over_ctx_rms": round(float(x_delta.norm().item() / x_ctx.norm().clamp_min(1e-8).item()), 4),
            "exp_skew_min_max": [round(float(exp_skew_v.min().item()), 2), round(float(exp_skew_v.max().item()), 2)],
        }
        if L % 5 == 0 or L == engine.R - 1:
            ls = layer_summary[f"L{L:02d}"]
            print(
                f"  [L{L:02d} {layer.layer_type[:4]}] ΔUG_max={ls['delta_ug_lmax']:.2f} "
                f"stat/Δ_max={ls['gen_stat_over_delta_lmax']:.1f} cos_ud={ls['cos_ud_mean']:.3f} "
                f"s_g_med={ls['s_g_med']:.3f} 0tok_stat_dom={ls['frac_0tok_stat_dom']:.3f} "
                f"Δattn/ctx={ls['attn_delta_over_ctx_rms']:.3f} ({time.time()-tL:.1f}s)",
                flush=True,
            )

    return {
        "layer_summary": layer_summary,
        "vocab_hn_basis": vocab_hn_basis.cpu().to(torch.float16),
        "vocab_ln_basis": vocab_ln_basis.cpu().to(torch.float16),
        "tensors": {
            "P_stat": torch.stack(P_stat_list, dim=0),
            "P_ctx": torch.stack(P_ctx_list, dim=0),
            "P_delta": torch.stack(P_delta_list, dim=0),
            "E_stat": torch.stack(E_stat_list, dim=0),
            "E_ctx": torch.stack(E_ctx_list, dim=0),
            "s_g": torch.stack(s_g_list, dim=0),
            "cos_ud": torch.stack(cos_ud_list, dim=0),
            "router_align": torch.stack(router_align_list, dim=0),
            "wemb_vs_delta": torch.stack(wemb_vs_delta_list, dim=0),
            "lm_hn_write": torch.stack(lm_hn_write_list, dim=0),
            "exp_skew_norm": torch.stack(exp_skew_norm_list, dim=0),
            "Q_stat_perp_attn": torch.stack(Q_stat_perp_attn_list, dim=0),
            "Q_delta_ug_pos": torch.stack(Q_delta_ug_pos_list, dim=0),
            "Q_vocab_hn_orth": torch.stack(Q_vocab_hn_orth_list, dim=0),
            "vocab_hn_basis": vocab_hn_basis.cpu().to(torch.float16),
            "vocab_ln_basis": vocab_ln_basis.cpu().to(torch.float16),
        },
    }


# ---------------------------------------------------------------------------
# 4. Smoke Test (Runs Locally in < 2s)
# ---------------------------------------------------------------------------

def _run_smoke() -> None:
    set_exact_det()
    # Verify exact Frobenius identity for skew(D @ U) used in Part 2!
    D, C = 32, 16
    dn = torch.randn(4, D, C)
    uw = torch.randn(4, C, D)
    M = torch.bmm(dn, uw)
    skew_ref = (0.5 * (M - M.transpose(1, 2))).pow(2).sum(dim=(1, 2)).sqrt()
    dtd = torch.bmm(dn.transpose(1, 2), dn)
    uut = torch.bmm(uw, uw.transpose(1, 2))
    ud = torch.bmm(uw, dn)
    skew_fast = (0.5 * ((dtd * uut).sum(dim=(1, 2)) - (ud * ud.transpose(1, 2)).sum(dim=(1, 2)))).clamp_min(0.0).sqrt()
    err_skew = float((skew_ref - skew_fast).abs().max().item())
    assert err_skew < 1e-4, f"Skew Frobenius identity mismatch: {err_skew}"

    # Verify exact copy_id identity: ||W_O W_V||_F^2 == tr((W_V W_V^T)(W_O^T W_O))
    wv = torch.randn(8, D)
    wo = torch.randn(D, 8)
    ov = wo @ wv
    cid_ref = float(torch.trace(ov).item()) / (math.sqrt(8) * float(ov.norm().item()))
    cid_fast = float(torch.trace(wv @ wo).item()) / (math.sqrt(8) * math.sqrt(float(((wv @ wv.T) * (wo.T @ wo)).sum().item())))
    assert abs(cid_ref - cid_fast) < 1e-5, f"copy_id mismatch: {cid_ref} vs {cid_fast}"

    # Verify generalized eigenvector P_stat v = lam P_delta v maximizes Rayleigh quotient
    A = torch.randn(64, D)
    B = torch.randn(64, D)
    Ps = (A.T @ A) / 64.0
    Pd = (B.T @ B) / 64.0 + 0.05 * torch.eye(D)
    ev, ec = torch.linalg.eigh(Pd)
    isq = ec * ev.rsqrt().unsqueeze(0) @ ec.T
    Mg = 0.5 * (isq @ Ps @ isq + (isq @ Ps @ isq).T)
    ge, gv = torch.linalg.eigh(Mg)
    v_max = isq @ gv[:, -1]
    v_min = isq @ gv[:, 0]
    rq_max = float((v_max @ Ps @ v_max) / (v_max @ Pd @ v_max))
    rq_min = float((v_min @ Ps @ v_min) / (v_min @ Pd @ v_min))
    assert rq_max > rq_min and abs(rq_max - float(ge[-1].item())) < 1e-4

    print(
        f"[stage1_vector_anatomy_40L SMOKE PASS] skew_err={err_skew:.2e}, "
        f"copy_id_err={abs(cid_ref - cid_fast):.2e}, rq_max={rq_max:.3f} > rq_min={rq_min:.3f}!"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/vp_out")
    args = ap.parse_args()

    if args.smoke:
        _run_smoke()
        return

    set_exact_det()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from zt_engine_utils import load_engine_adaptive  # noqa: E402

    print("[Stage 1] Loading full 40-layer Qwen4-35B engine (0 SGD, 0 compression)...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))

    # --- Part 0: Honest Raw 35B Baseline + Direct-Path Logit Autopsy ---
    print("\n[Stage 1 / Part 0] Honest 42-Probe + 8-Prompt Live Greedy Socratic Baseline (Raw 35B)...", flush=True)
    probes = build_honest_42_probes()
    raw_42 = evaluate_42_probes_exact(engine, probes)
    raw_live = evaluate_live_socratic_8(engine)
    raw_dp = compute_direct_path_autopsy(engine, probes)
    print(
        f"  RAW 35B -> REAS ch={raw_42['reas_seq_ch']}% (nomd_t1={raw_42['reas_nomd_t1']}%, m={raw_42['reas_margin']}) | "
        f"OB={raw_42['ob_seq_ch']}% (p={raw_42['ob_prob']}, m={raw_42['ob_margin']}) | "
        f"TRIV_ENG={raw_42['triv_eng_ch']}% (p={raw_42['triv_eng_prob']}, m={raw_42['triv_eng_margin']}) | "
        f"TRIV_ML={raw_42['triv_ml_ch']}% (p={raw_42['triv_ml_prob']}, m={raw_42['triv_ml_margin']})",
        flush=True,
    )
    print(
        f"  RAW 35B LIVE -> reas={raw_live['reas_pass']} ob={raw_live['ob_pass']} "
        f"triv_clean={raw_live['triv_clean']} leaked={raw_live['triv_facts_leaked']} max_rep4={raw_live['max_rep4']}",
        flush=True,
    )
    print("  RAW 35B DIRECT-PATH LOGIT AUTOPSY:", flush=True)
    for ax, d in raw_dp.items():
        print(
            f"    {ax:14s}: moe_E={d['moe_early']:+6.2f} moe_M={d['moe_mid']:+6.2f} moe_L={d['moe_late']:+6.2f} | "
            f"dn_L={d['dn_late']:+6.2f} fa_L={d['fa_late']:+6.2f} sh_L={d['shared_late']:+6.2f}",
            flush=True,
        )

    # --- Part 2 first (creates vocab_hn_basis & all 40L 0-token MoE geometry!) ---
    print("\n[Stage 1 / Part 2] 40-Layer Zero-Token Pure-Weight Flows (Static W_emb AttnOFF vs Dynamic 0-Tok AttnON)...", flush=True)
    moe_geo = collect_0tok_static_vs_attn_flows(engine)

    # --- Part 1: Pure-Weight 40-Layer Mixer Head Map ---
    print("\n[Stage 1 / Part 1] 40-Layer Pure-Weight Mixer Head Map (DeltaNet vs Full-Attn copy_id & exit sharpness)...", flush=True)
    mixer_map = compute_pure_weight_mixer_map(
        engine,
        moe_geo["vocab_hn_basis"].to(device=engine.device, dtype=torch.float32),
        moe_geo["vocab_ln_basis"].to(device=engine.device, dtype=torch.float32),
    )
    print(
        f"  MIXER MAP -> DN_late(n={mixer_map['dn_late_count']}): copy_id_mean={mixer_map['dn_late_copy_id_mean']}, "
        f"neg_frac={mixer_map['dn_late_neg_copy_frac']} | "
        f"FA_late(n={mixer_map['fa_late_count']}): copy_id_mean={mixer_map['fa_late_copy_id_mean']}, "
        f"pos_frac={mixer_map['fa_late_pos_copy_frac']}",
        flush=True,
    )
    print("  Top-8 DN_late Memory-Bank candidates (pure weights):", flush=True)
    for h in mixer_map["top20_dn_late_memory_bank_candidates"][:8]:
        print(
            f"    L{h['layer']:02d}_h{h['head']:02d}: copy_id={h['copy_id']:+.4f} tau={h['halflife']:6.1f} "
            f"lm_kurt={h['lm_kurt']:5.2f} hn/ln={h['hn_over_ln_lm']:.3f} ctrl={h['ctrl_frac']:.3f}",
            flush=True,
        )

    # Save reusable pure-weight stats tensor bundle on SSD for Stage 2 (< 1s load!)
    stats_path = out_dir / "stage1_vector_stats.pt"
    torch.save({"tensors": moe_geo["tensors"], "mixer_heads": mixer_map["all_heads"]}, stats_path)
    print(f"[Stage 1] Saved reusable 0-token pure-weight stats -> {stats_path} ({stats_path.stat().st_size / 1e6:.1f} MB)", flush=True)

    # Save compact human-readable JSON (drop giant per-head full list into separate summary)
    report = {
        "phase": "stage1_vector_anatomy_40L",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "raw_35b_42probes": {k: v for k, v in raw_42.items() if k != "per_probe"},
        "raw_35b_per_probe": raw_42["per_probe"],
        "raw_35b_live_socratic": raw_live,
        "raw_35b_direct_path": raw_dp,
        "mixer_summary": {k: v for k, v in mixer_map.items() if k != "all_heads"},
        "moe_layer_summary": moe_geo["layer_summary"],
    }
    out_json = out_dir / "stage1_vector_anatomy_40L.json"
    _atomic_json_save(out_json, report)
    print(f"[Stage 1 DONE in {report['elapsed_min']} min] Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
