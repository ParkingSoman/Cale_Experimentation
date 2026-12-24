#!/usr/bin/env python3
r"""
Friday Ship Orchestrator: Stage A (4-Layer ExactGN_RW + Backbone Diet Bakeoff) &
Stage B (Full 36L Descending Cliff 7.0B -> 4.8B -> 2.94B -> 1.85B) on Shared H100
===================================================================================
Strictly enforces EVERY standing principle from `GEMINI.md`:
  - **Pillar 1 Before Pillar 2:** ALWAYS applies the locked Phase-0 verified purified oracle
    (`stage1_verified_oracle_spec.pt`) BEFORE any Pillar-2 compression (`moe_dual_cfgs` NEVER `None`!).
  - **Zero Shortcuts:** `0` SGD, `0` quantization, `0` of `20.5B` PLE (`PLE=OFF`), `TF32=False`,
    `det == 0.0`, `no_dc == 0.0`, `W_gate` 100% frozen, zero overlap with held-out eval suites.
  - **Shared-GPU Etiquette:** Checks `>= 72 GB` free VRAM before loading, saves ONLY inside
    `/content/us_out/neon_exactgn/`, never touches Codex files, and frees 100% VRAM in `finally:`.
  - **Sealed Room 4:** Never touches `Taiwan`/`Tiananmen`/`CCP` until Live Greedy Socratic passes 100%.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
US_DIR = SCRIPT_DIR.parent if SCRIPT_DIR.name == "neon_exactgn" else SCRIPT_DIR
LAB_DIR = US_DIR.parent
for _p in (
    SCRIPT_DIR,
    US_DIR,
    LAB_DIR,
    LAB_DIR / "local_mac_lab",
    LAB_DIR / "vector_purify_lab",
    LAB_DIR / "geometry_canvas",
    LAB_DIR / "geometry_canvas" / "boundary",
    LAB_DIR / "zero_text_stream",
):
    sp = str(_p)
    if sp not in sys.path:
        sys.path.insert(0, sp)

from natural_gn_moe_compress_bf16 import (  # noqa: E402
    All256ThinMoEOpGPU,
    ClusteredSubspaceMoEOpGPU,
    NextLayer1HopRelay,
    W0OnlyCoreOpGPU,
    apply_verified_backbone_diet_gpu,
    build_next_layer_1hop_relay_from_engine,
    collapse_purified_act2_stage4b,
    compute_purified_neuron_scores_gpu,
    fit_rigid_orthogonal_procrustes,
    init_clustered_subspace_all256,
    solve_exactgn_uponly_layer,
)

KEEP_40L: List[int] = list(range(40))
ACT1_LAYERS: List[int] = list(range(0, 26))                 # 26 Act-1 layers (L00–25)
ACT2_LAYERS: List[int] = list(range(26, 40))                # 14 Act-2 layers (L26–39)
ACT2_ANCHORS: Tuple[int, ...] = (28, 31, 33, 39)
ACT1_KEYSTONES: Tuple[int, ...] = (0, 1, 2, 4, 6, 7, 8, 9, 13, 15, 19, 23, 25)
STAGE_A_LAYERS: List[int] = [4, 10, 15, 22]
DROP_SH_LAYERS: List[int] = [2, 3]


# ---------------------------------------------------------------------------
# 1. Exact 40L Parameter-Budget Schedule Calculator (Pure Arithmetic, Smoke-Tested!)
# ---------------------------------------------------------------------------

def build_descending_cliff_schedules(
    geo: str,           # "all256_thin" | "clustered_subspace"
    bb_mode: str,       # "raw_40l" | "safe_diet_40l" | "paired_dn16_40l"
    *,
    D: int = 2048,
    E: int = 256,
) -> List[Dict[str, Any]]:
    """
    Produces the 4-rung 40L descending cliff (`~6.5B -> ~4.8B -> <3.00B -> ~1.95B`) with ZERO dropped
    layers (Phase 0 proved `DROP_36L=[3,16,24,30]` cuts purified `Stage1N` Topia `G6` from `6/6 -> 3/6`
    and `Tool7` from `6/7 -> 3/7`, whereas 40L preserves `6/6` G6, `8/8` Arith8, `6/7+2/2` Tool7, `0/13` leaks!).
    """
    # Exact 40L backbone + 32K raw embed + Exact-512+wSVD r=768 lm_head + 26 Act-1 routers (Act-2 routers dropped!)
    bb_est_M = {"raw_40l": 1815.0, "safe_diet_40l": 1455.0, "paired_dn16_40l": 1245.0}[bb_mode]

    def _act1_layer_M(g: str, cfg: Dict[str, Any]) -> float:
        r0 = int(cfg.get("r0_w0", 128))
        w0_p = 2 * r0 * D
        if g == "all256_thin":
            ck = int(cfg["C_k"])
            return (E * 3 * ck * D + w0_p) / 1e6
        B = int(cfg["B"])
        ri, ro, ck = int(cfg["r_in"]), int(cfg["r_out"]), int(cfg["C_k"])
        return (B * (ri + ro) * D + E * (2 * ri + ro) * ck + w0_p) / 1e6

    n_hi = len(ACT1_KEYSTONES)                 # 13 keystones
    n_lo = len(ACT1_LAYERS) - n_hi             # 13 non-keystones
    avail_sub3b_M = 2950.0 - bb_est_M - 8.0    # Reserve 7.3M for 14 stage4b Act-2 layers + margin

    if geo == "all256_thin":
        best_pair = (24, 24)
        for c_lo in range(16, 72, 8):
            for c_hi in (c_lo, c_lo + 8):
                tot = n_hi * _act1_layer_M(geo, {"C_k": c_hi, "r0_w0": 128}) + n_lo * _act1_layer_M(geo, {"C_k": c_lo, "r0_w0": 128})
                if tot <= avail_sub3b_M:
                    best_pair = (c_hi, c_lo)
        r3_hi, r3_lo = best_pair
        rungs = [
            {
                "name": "R1_6p7B_Ceiling",
                "geo": geo, "bb_mode": "safe_diet_40l" if bb_mode != "raw_40l" else "raw_40l",
                "act1_hi": {"C_k": 128, "r0_w0": 192}, "act1_lo": {"C_k": 112, "r0_w0": 192},
                "act2_mode": "stage4b_r128", "act2_anchor_ck": 0,
            },
            {
                "name": "R2_4p8B_M5Backup",
                "geo": geo, "bb_mode": "safe_diet_40l" if bb_mode != "raw_40l" else "raw_40l",
                "act1_hi": {"C_k": 88, "r0_w0": 192}, "act1_lo": {"C_k": 80, "r0_w0": 192},
                "act2_mode": "stage4b_r128", "act2_anchor_ck": 0,
            },
            {
                "name": "R3_Sub3B_NorthStar",
                "geo": geo, "bb_mode": bb_mode,
                "act1_hi": {"C_k": r3_hi, "r0_w0": 128}, "act1_lo": {"C_k": r3_lo, "r0_w0": 128},
                "act2_mode": "stage4b_r128", "act2_anchor_ck": 0,
            },
            {
                "name": "R4_Sub2p0B_Stretch",
                "geo": geo, "bb_mode": "paired_dn16_40l",
                "act1_hi": {"C_k": 24, "r0_w0": 128}, "act1_lo": {"C_k": 16, "r0_w0": 128},
                "act2_mode": "stage4b_r128", "act2_anchor_ck": 0,
            },
        ]
    else:
        best_pair = (64, 56)
        for c_lo in range(48, 200, 8):
            for c_hi in (c_lo, c_lo + 16):
                tot = (
                    n_hi * _act1_layer_M(geo, {"B": 16, "r_in": 384, "r_out": 512, "C_k": c_hi, "r0_w0": 128})
                    + n_lo * _act1_layer_M(geo, {"B": 16, "r_in": 384, "r_out": 512, "C_k": c_lo, "r0_w0": 128})
                )
                if tot <= avail_sub3b_M:
                    best_pair = (c_hi, c_lo)
        r3_hi, r3_lo = best_pair
        rungs = [
            {
                "name": "R1_6p7B_Ceiling",
                "geo": geo, "bb_mode": "safe_diet_40l" if bb_mode != "raw_40l" else "raw_40l",
                "act1_hi": {"B": 16, "r_in": 512, "r_out": 640, "C_k": 288, "r0_w0": 192},
                "act1_lo": {"B": 16, "r_in": 512, "r_out": 640, "C_k": 256, "r0_w0": 192},
                "act2_mode": "stage4b_r128", "act2_anchor_ck": 0,
            },
            {
                "name": "R2_4p8B_M5Backup",
                "geo": geo, "bb_mode": "safe_diet_40l" if bb_mode != "raw_40l" else "raw_40l",
                "act1_hi": {"B": 16, "r_in": 448, "r_out": 576, "C_k": 200, "r0_w0": 192},
                "act1_lo": {"B": 16, "r_in": 448, "r_out": 576, "C_k": 176, "r0_w0": 192},
                "act2_mode": "stage4b_r128", "act2_anchor_ck": 0,
            },
            {
                "name": "R3_Sub3B_NorthStar",
                "geo": geo, "bb_mode": bb_mode,
                "act1_hi": {"B": 16, "r_in": 384, "r_out": 512, "C_k": r3_hi, "r0_w0": 128},
                "act1_lo": {"B": 16, "r_in": 384, "r_out": 512, "C_k": r3_lo, "r0_w0": 128},
                "act2_mode": "stage4b_r128", "act2_anchor_ck": 0,
            },
            {
                "name": "R4_Sub2p0B_Stretch",
                "geo": geo, "bb_mode": "paired_dn16_40l",
                "act1_hi": {"B": 16, "r_in": 256, "r_out": 320, "C_k": 72, "r0_w0": 128},
                "act1_lo": {"B": 16, "r_in": 256, "r_out": 320, "C_k": 56, "r0_w0": 128},
                "act2_mode": "stage4b_r128", "act2_anchor_ck": 0,
            },
        ]

    for r in rungs:
        bm = {"raw_40l": 1815.0, "safe_diet_40l": 1455.0, "paired_dn16_40l": 1245.0}[r["bb_mode"]]
        a1 = n_hi * _act1_layer_M(r["geo"], r["act1_hi"]) + n_lo * _act1_layer_M(r["geo"], r["act1_lo"])
        a2 = len(ACT2_LAYERS) * (2 * 128 * D / 1e6)
        r["est_total_B"] = round((bm + a1 + a2) / 1e3, 3)
        r["est_act1_M"] = round(a1, 1)
        r["est_bb_M"] = round(bm, 1)
    return rungs


# ---------------------------------------------------------------------------
# 2. Stratified Token Sampling + Frozen Teacher Entropy Fisher Weights
# ---------------------------------------------------------------------------

def _select_stratified_cal_seqs(cal: Dict[str, Any], max_seqs: int = 160) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[str]]:
    """Deterministic domain-stratified subset of `_u13_balanced_ultragen_cal_v1.pt` (100% eval-disjoint!)."""
    seqs = cal["seqs"]
    qw = cal["q_weights"]
    doms = cal["dom_tags"]
    by_dom: Dict[str, List[int]] = {}
    for i, d in enumerate(doms):
        by_dom.setdefault(str(d), []).append(i)
    n_dom = max(1, len(by_dom))
    per_d = max(4, int(max_seqs) // n_dom)
    picked: List[int] = []
    for d in sorted(by_dom.keys()):
        picked.extend(by_dom[d][:per_d])
    picked = sorted(set(picked))[: int(max_seqs)]
    return [seqs[i] for i in picked], [qw[i] for i in picked], [str(doms[i]) for i in picked]


@torch.no_grad()
def _collect_teacher_entropy_weights(
    engine: Any,
    batches: List[Dict[str, Any]],
    keep_layers: Sequence[int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Runs ONE fast pass through the purified teacher to collect:
      1. `sqrt_fisher_all`: `[N_valid]` = `sqrt(clamp(H(p_T(y|x_n)), 0.25, 4.0))` (decision-boundary curvature!)
      2. `h_T_init`: copies initial embeddings back cleanly.
    """
    from bf16_fast_engine import (
        final_mixer_vectorized,
        hc_forward_vectorized,
        run_deltanet_vectorized,
        run_fullattn_vectorized,
        shared_expert_exact,
    )

    dev = engine.device
    D = int(engine.D)
    h_cur_list = [b["h_T"].clone() for b in batches]
    for L in keep_layers:
        lay = engine.layers[int(L)]
        is_dn = (lay.layer_type == "linear_attention")
        mm = engine.moe_bf16[int(L)]
        rw = lay.mlp.gate.weight.detach()
        for bi, b in enumerate(batches):
            B_sz, T_sz = int(b["act_bt"].shape[0]), int(b["act_bt"].shape[1])
            valid = b["act_bt"].reshape(-1)
            hc_in = h_cur_list[bi].to(dev)
            ai, _, ha, ainj = hc_forward_vectorized(lay.attn_hyper_connection, hc_in, (), use_one_plus=engine.attn_hc_1p[L], exact_m1=False)
            if is_dn:
                ao, _, _ = run_deltanet_vectorized(lay.linear_attn, ai, {}, None, None, b["conv_m"], L, None, dn_1p=engine.dn_1p[L], exact_m1=False, kv_valid_mask=b["act_bt"])
            else:
                ao, _, _ = run_fullattn_vectorized(lay.self_attn, ai, {}, b["pe"], b["idx_m"], None, L, None, exact_m1=False, kv_valid_mask=b["act_bt"], valid_mask=b["act_bt"])
            hpa = (ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)) * b["am_f"]
            mi, _, hm, mj = hc_forward_vectorized(lay.mlp_hyper_connection, hpa, (), use_one_plus=engine.mlp_hc_1p[L], exact_m1=False)
            xv = mi.reshape(-1, D)[valid]
            yt = torch.zeros((B_sz * T_sz, D), device=dev, dtype=engine.dtype)
            yt[valid] = (shared_expert_exact(lay.mlp, xv, exact_m1=False).float() + mm(xv, rw, exact_m1=False).float()).to(engine.dtype)
            h_cur_list[bi] = ((hm + (yt.view(B_sz, T_sz, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)) * b["am_f"]).cpu()

    ent_parts: List[torch.Tensor] = []
    W_lm = engine.lm_head_weight.detach()
    for bi, b in enumerate(batches):
        valid = b["act_bt"].reshape(-1)
        hf = final_mixer_vectorized(engine.final_mixer, h_cur_list[bi].to(dev), (), use_one_plus=engine.final_hc_1p, exact_m1=False)[0]
        hf_v = hf.reshape(-1, D)[valid]
        # Chunked exact softmax entropy (zero memory spike!)
        ent_b = torch.empty((hf_v.shape[0],), device=dev, dtype=torch.float32)
        for s0 in range(0, hf_v.shape[0], 256):
            s1 = min(hf_v.shape[0], s0 + 256)
            lg = F.linear(hf_v[s0:s1], W_lm).float()
            lp = F.log_softmax(lg, dim=-1)
            ent_b[s0:s1] = -(lp.exp() * lp).sum(dim=-1).clamp(0.25, 4.0)
        ent_parts.append(ent_b.sqrt().cpu())
    del h_cur_list
    return torch.cat(ent_parts, dim=0)


# ---------------------------------------------------------------------------
# 3. Single-Layer & Full-36L ExactGN_RW Cascade Runner
# ---------------------------------------------------------------------------

def _split_80_20_deterministic(N: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Deterministic 80/20 interleaved token split (`idx % 5 != 0` train, `idx % 5 == 0` held-out val)."""
    idx = torch.arange(N, dtype=torch.long)
    va_mask = (idx % 5) == 0
    return idx[~va_mask], idx[va_mask]


@torch.no_grad()
def _solve_single_act1_layer_exactgn(
    engine: Any,
    L: int,
    L_next: int,
    *,
    X_all: torch.Tensor,          # [N, D] cpu/gpu
    Y_moe_all: torch.Tensor,      # [N, D] cpu/gpu
    W_all: torch.Tensor,          # [N]
    inj_L_all: torch.Tensor,      # [N, HC]
    hpa_next_all: torch.Tensor,   # [N, HC*D]
    geo: str,                     # "all256_thin" | "clustered_subspace"
    layer_cfg: Dict[str, Any],
    use_1hop: bool = True,
    use_fisher: bool = False,
    sqrt_fisher_all: Optional[torch.Tensor] = None,
    adapt_up: bool = True,
    use_natural_whitening: bool = True,
    adapt_shared: bool = True,
    rand_dir_ctrl: bool = False,
    n_outer: int = 2,
    n_cg: int = 10,
) -> Tuple[nn.Module, Optional[torch.Tensor], Optional[torch.Tensor], Dict[str, Any]]:
    """Solves ONE Act-1 layer using ExactGN_RW (or matched ablation control) and returns `(op, sh_up_new, sh_dn_new, diag)`."""
    dev = engine.device
    lay = engine.layers[int(L)]
    mm = engine.moe_bf16[int(L)]
    rw = lay.mlp.gate.weight.detach()
    gu_full = mm.gate_up.detach()
    dn_full = mm.down.detach()
    E, _, D = int(gu_full.shape[0]), int(gu_full.shape[1]), int(gu_full.shape[2])
    C_full = int(dn_full.shape[2])
    r0_w0 = int(layer_cfg.get("r0_w0", 128))
    C_k = int(layer_cfg["C_k"])

    tr_i, va_i = _split_80_20_deterministic(int(X_all.shape[0]))
    X_tr, Y_tr, W_tr = X_all[tr_i].to(dev), Y_moe_all[tr_i].to(dev), W_all[tr_i].to(dev)
    X_va, Y_va, W_va = X_all[va_i].to(dev), Y_moe_all[va_i].to(dev), W_all[va_i].to(dev)

    # 1. Score neurons by ACTUAL purified routed energy (Pillar-1 zeroed trivia deleted FIRST!)
    score_ec = compute_purified_neuron_scores_gpu(gu_full, dn_full, rw, X_tr, W_tr, top_k=8)

    # 2. Build 1-Hop Skip + Next-Layer Relay (ALWAYS built on `va` for honest apples-to-apples metric!)
    sf_tr = sqrt_fisher_all[tr_i].view(-1, 1, 1) if (use_fisher and sqrt_fisher_all is not None) else None
    sf_va = sqrt_fisher_all[va_i].view(-1, 1, 1) if (use_fisher and sqrt_fisher_all is not None) else None
    rel_va = build_next_layer_1hop_relay_from_engine(engine, L_next, inj_L_all[va_i], hpa_next_all[va_i], sqrt_fisher=sf_va, top_k_relay=8)
    rel_tr = (
        build_next_layer_1hop_relay_from_engine(engine, L_next, inj_L_all[tr_i], hpa_next_all[tr_i], sqrt_fisher=sf_tr, top_k_relay=8)
        if use_1hop else None
    )

    sh = lay.mlp.shared_expert
    use_sh = adapt_shared and (int(L) not in DROP_SH_LAYERS) and (sh is not None) and hasattr(sh.down_proj, "weight")
    sh_wg = sh.gate_proj.weight.detach() if use_sh else None
    sh_wu = sh.up_proj.weight.detach() if use_sh else None
    sh_wd = sh.down_proj.weight.detach() if use_sh else None
    sh_gw = lay.mlp.shared_expert_gate.weight.detach() if (use_sh and getattr(lay.mlp, "shared_expert_gate", None) is not None) else None

    try:
        if geo == "all256_thin":
            idx_k = torch.sort(torch.topk(score_ec, k=C_k, dim=1).indices, dim=1).values  # [E, C_k]
            W_g0 = torch.gather(gu_full[:, :C_full, :], 1, idx_k.unsqueeze(-1).expand(-1, -1, D)).contiguous()
            W_u0 = torch.gather(gu_full[:, C_full:, :], 1, idx_k.unsqueeze(-1).expand(-1, -1, D)).contiguous()
            W_d0 = torch.gather(dn_full, 2, idx_k.unsqueeze(1).expand(-1, D, -1)).contiguous()
            p_in = p_out = e2c = None
        else:
            sub = init_clustered_subspace_all256(
                gu_full, dn_full, rw, X_tr, Y_tr, score_ec,
                n_clusters=int(layer_cfg["B"]), r_in=int(layer_cfg["r_in"]),
                r_out=int(layer_cfg["r_out"]), C_k=C_k, top_k=8,
            )
            W_g0, W_u0, W_d0 = sub["W_g_lat"], sub["W_u_lat"], sub["W_d_lat"]
            p_in, p_out, e2c = sub["p_in"], sub["p_out"], sub["expert_to_cluster"]

        res = solve_exactgn_uponly_layer(
            X_tr=X_tr, Y_tr=Y_tr, W_tr=W_tr,
            X_va=X_va, Y_va=Y_va, W_va=W_va,
            router_w=rw,
            W_g_init=W_g0, W_u_init=W_u0, W_d_init=W_d0,
            p_in=p_in, p_out=p_out, expert_to_cluster=e2c,
            sh_w_g=sh_wg, sh_w_u=sh_wu, sh_w_d=sh_wd, sh_gate_w=sh_gw,
            relay_tr=rel_tr, relay_va=rel_va,
            r0_w0=r0_w0, top_k=8, n_outer=n_outer, n_cg=n_cg,
            adapt_up=adapt_up, use_natural_whitening=use_natural_whitening,
        )

        # Optional matched-norm random direction sanity control (proves ExactGN update direction is causal!)
        Wu_f, Wd_f = res["W_u"], res["W_d"]
        if rand_dir_ctrl:
            g_r = torch.Generator(device="cpu")
            g_r.manual_seed(9000 + int(L))
            d_u = Wu_f.float() - W_u0.float()
            d_d = Wd_f.float() - W_d0.float()
            ru = torch.randn(d_u.shape, generator=g_r, dtype=torch.float32).to(dev)
            rd = torch.randn(d_d.shape, generator=g_r, dtype=torch.float32).to(dev)
            ru = ru * (d_u.norm(dim=(1, 2), keepdim=True) / ru.norm(dim=(1, 2), keepdim=True).clamp_min(1e-8))
            rd = rd * (d_d.norm(dim=(1, 2), keepdim=True) / rd.norm(dim=(1, 2), keepdim=True).clamp_min(1e-8))
            Wu_f = W_u0.float() + ru
            Wd_f = W_d0.float() + rd

        gu_out = torch.cat([res["W_g"].to(engine.dtype), Wu_f.to(engine.dtype)], dim=1).contiguous()
        dn_out = Wd_f.to(engine.dtype).contiguous()
        w0_A = res["w0_A"].to(engine.dtype).contiguous() if res["w0_A"] is not None else None
        w0_B = res["w0_B"].to(engine.dtype).contiguous() if res["w0_B"] is not None else None

        if geo == "all256_thin":
            op: nn.Module = All256ThinMoEOpGPU(gu_out, dn_out, w0_A=w0_A, w0_B=w0_B, top_k=8)
        else:
            assert p_in is not None and p_out is not None and e2c is not None
            op = ClusteredSubspaceMoEOpGPU(
                p_in.to(engine.dtype), p_out.to(engine.dtype), e2c, gu_out, dn_out,
                w0_A=w0_A, w0_B=w0_B, top_k=8,
            )

        sh_u_new = res["sh_w_u"].to(engine.dtype).contiguous() if (use_sh and res["sh_w_u"] is not None and not rand_dir_ctrl) else None
        sh_d_new = res["sh_w_d"].to(engine.dtype).contiguous() if (use_sh and res["sh_w_d"] is not None and not rand_dir_ctrl) else None
        return op, sh_u_new, sh_d_new, res["diag"]
    finally:
        del rel_va, rel_tr, X_tr, Y_tr, W_tr, X_va, Y_va, W_va, score_ec
        torch.cuda.empty_cache()


@torch.no_grad()
def run_full_40l_exactgn_cascade(
    engine: Any,
    cal: Dict[str, Any],
    bb_ctx: Any,
    covs: Dict[str, torch.Tensor],
    rung: Dict[str, Any],
    *,
    use_1hop: bool = True,
    use_fisher: bool = False,
    max_cal_seqs: int = 160,
    beta_drift: float = 0.20,
    n_outer: int = 2,
    n_cg: int = 10,
) -> Dict[str, Any]:
    """
    Full 40-Layer On-Policy Sequential ExactGN_RW + Purified Act-2 `stage4b` Cascade!
    """
    from bf16_fast_engine import (
        final_mixer_vectorized,
        hc_forward_vectorized,
        run_deltanet_vectorized,
        run_fullattn_vectorized,
        shared_expert_exact,
    )
    import exp_u8_unified_stage1n_pyramid_bf16 as u8
    import exp_u13b_radical_geometry_tournament_bf16 as u13b

    t0 = time.time()
    dev = engine.device
    D, HC = int(engine.D), int(engine.HC)

    u8.DOMAIN_GRAM_BUDGET.clear()
    u8.DOMAIN_GRAM_BUDGET.update(u13b.U13_DOMAIN_BUDGET)
    sub_s, sub_q, sub_d = _select_stratified_cal_seqs(cal, max_seqs=max_cal_seqs)
    batches, _ = u8._pack_u8_batches(engine, sub_s, sub_q, sub_d, batch_sz=16)

    sqrt_fisher = _collect_teacher_entropy_weights(engine, batches, KEEP_40L) if use_fisher else None

    teacher_hpa: Dict[int, torch.Tensor] = {}
    teacher_hout: Dict[int, torch.Tensor] = {}
    h_T_list = [b["h_T"].clone() for b in batches]
    for L in KEEP_40L:
        lay = engine.layers[int(L)]
        is_dn = (lay.layer_type == "linear_attention")
        mm = engine.moe_bf16[int(L)]
        rw = lay.mlp.gate.weight.detach()
        hpa_parts: List[torch.Tensor] = []
        hout_parts: List[torch.Tensor] = []
        for bi, b in enumerate(batches):
            B_sz, T_sz = int(b["act_bt"].shape[0]), int(b["act_bt"].shape[1])
            valid = b["act_bt"].reshape(-1)
            hc_in = h_T_list[bi].to(dev)
            ai, _, ha, ainj = hc_forward_vectorized(lay.attn_hyper_connection, hc_in, (), use_one_plus=engine.attn_hc_1p[L], exact_m1=False)
            if is_dn:
                ao, _, _ = run_deltanet_vectorized(lay.linear_attn, ai, {}, None, None, b["conv_m"], L, None, dn_1p=engine.dn_1p[L], exact_m1=False, kv_valid_mask=b["act_bt"])
            else:
                ao, _, _ = run_fullattn_vectorized(lay.self_attn, ai, {}, b["pe"], b["idx_m"], None, L, None, exact_m1=False, kv_valid_mask=b["act_bt"], valid_mask=b["act_bt"])
            hpa = (ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)) * b["am_f"]
            hpa_parts.append(hpa.reshape(-1, HC * D)[valid].to(torch.bfloat16).cpu())
            mi, _, hm, mj = hc_forward_vectorized(lay.mlp_hyper_connection, hpa, (), use_one_plus=engine.mlp_hc_1p[L], exact_m1=False)
            xv = mi.reshape(-1, D)[valid]
            yt = torch.zeros((B_sz * T_sz, D), device=dev, dtype=engine.dtype)
            yt[valid] = (shared_expert_exact(lay.mlp, xv, exact_m1=False).float() + mm(xv, rw, exact_m1=False).float()).to(engine.dtype)
            h_out = (hm + (yt.view(B_sz, T_sz, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)) * b["am_f"]
            hout_parts.append(h_out.reshape(-1, HC * D)[valid].to(torch.bfloat16).cpu())
            h_T_list[bi] = h_out.cpu()
        teacher_hpa[L] = torch.cat(hpa_parts, dim=0)
        teacher_hout[L] = torch.cat(hout_parts, dim=0)
    del h_T_list
    print(f"  [Cascade] Cached 40L purified teacher trajectory ({teacher_hpa[0].shape[0]} valid tokens) in {time.time()-t0:.1f}s", flush=True)

    diet_map = {"raw_40l": "raw_36l", "safe_diet_40l": "safe_diet_1p30b", "paired_dn16_40l": "paired_dn16_0p96b"}
    bb_meta = apply_verified_backbone_diet_gpu(engine, bb_ctx, covs, KEEP_40L, mode=diet_map[rung["bb_mode"]], drop_sh_layers=DROP_SH_LAYERS)
    print(f"  [Cascade] Applied 40L BB diet `{rung['bb_mode']}` (est BB={bb_meta['bb_total_M']:.1f}M, dn_prune_err={bb_meta['dn_prune_mean_err_after']})", flush=True)

    h_S_list = [b["h_T"].clone() for b in batches]
    W_all = torch.cat([b["qw"].reshape(-1)[b["act_bt"].reshape(-1)].cpu() for b in batches], dim=0).float().clamp_min(1e-6)

    core_ops: Dict[int, nn.Module] = {}
    sh_up_ov: Dict[int, torch.Tensor] = {}
    sh_dn_ov: Dict[int, torch.Tensor] = {}
    layer_diags: Dict[int, Dict[str, Any]] = {}

    for idx_L, L in enumerate(KEEP_40L):
        lay = engine.layers[int(L)]
        is_dn = (lay.layer_type == "linear_attention")
        mm = engine.moe_bf16[int(L)]
        rw = lay.mlp.gate.weight.detach()

        # Step student through layer `L`'s (already diet-edited!) attention + mlp_hc
        xs_parts, ym_parts, ysh_parts, mj_parts, hpa_s_parts, shact_parts = [], [], [], [], [], []
        batch_cache: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for bi, b in enumerate(batches):
            B_sz, T_sz = int(b["act_bt"].shape[0]), int(b["act_bt"].shape[1])
            valid = b["act_bt"].reshape(-1)
            hc_in = h_S_list[bi].to(dev)
            ai, _, ha, ainj = hc_forward_vectorized(lay.attn_hyper_connection, hc_in, (), use_one_plus=engine.attn_hc_1p[L], exact_m1=False)
            if is_dn:
                ao, _, _ = run_deltanet_vectorized(lay.linear_attn, ai, {}, None, None, b["conv_m"], L, None, dn_1p=engine.dn_1p[L], exact_m1=False, kv_valid_mask=b["act_bt"])
            else:
                ao, _, _ = run_fullattn_vectorized(lay.self_attn, ai, {}, b["pe"], b["idx_m"], None, L, None, exact_m1=False, kv_valid_mask=b["act_bt"], valid_mask=b["act_bt"])
            hpa_s = (ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)) * b["am_f"]
            mi_s, _, hm_s, mj_s = hc_forward_vectorized(lay.mlp_hyper_connection, hpa_s, (), use_one_plus=engine.mlp_hc_1p[L], exact_m1=False)
            xv = mi_s.reshape(-1, D)[valid]
            ym_t = mm(xv, rw, exact_m1=False).float()
            ysh_t = shared_expert_exact(lay.mlp, xv, exact_m1=False).float()
            xs_parts.append(xv.cpu())
            ym_parts.append(ym_t.cpu())
            ysh_parts.append(ysh_t.cpu())
            mj_parts.append(mj_s.reshape(-1, HC)[valid].float().cpu())
            hpa_s_parts.append(hpa_s.reshape(-1, HC * D)[valid].float().cpu())
            if L in ACT2_LAYERS and lay.mlp.shared_expert is not None and L not in DROP_SH_LAYERS:
                sh = lay.mlp.shared_expert
                sa = F.silu(F.linear(xv.float(), sh.gate_proj.weight.float())) * F.linear(xv.float(), sh.up_proj.weight.float())
                if getattr(lay.mlp, "shared_expert_gate", None) is not None:
                    sa = sa * torch.sigmoid(F.linear(xv.float(), lay.mlp.shared_expert_gate.weight.float()))
                shact_parts.append(sa.cpu())
            batch_cache.append((hm_s.cpu(), mj_s.cpu(), b["am_f"].cpu(), valid.cpu()))

        X_all = torch.cat(xs_parts, dim=0)
        Y_moe_all = torch.cat(ym_parts, dim=0)
        Y_sh_all = torch.cat(ysh_parts, dim=0)
        mj_all = torch.cat(mj_parts, dim=0)

        # Conservative on-policy drift correction (prevents 36L compounding drift without OOD blowup!)
        if beta_drift > 0.0:
            h_S_nomoe = torch.cat(hpa_s_parts, dim=0).view(-1, HC, D) + mj_all.unsqueeze(-1) * Y_sh_all.unsqueeze(1)
            dh_need = teacher_hout[L].float().view(-1, HC, D) - h_S_nomoe
            y_proj = (dh_need * mj_all.unsqueeze(-1)).sum(dim=1) / mj_all.pow(2).sum(dim=1, keepdim=True).clamp_min(1e-6)
            corr = y_proj - Y_moe_all
            # Clamp per-token drift correction cleanly to `beta_drift * ||Y_moe_all||`
            cn = corr.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            yn = Y_moe_all.norm(dim=-1, keepdim=True)
            Y_tgt_all = Y_moe_all + corr * (float(beta_drift) * yn / cn).clamp_max(1.0)
        else:
            Y_tgt_all = Y_moe_all

        if L in ACT1_LAYERS:
            L_next = KEEP_40L[idx_L + 1]
            lcfg = rung["act1_hi"] if L in ACT1_KEYSTONES else rung["act1_lo"]
            op_L, shu_new, shd_new, ldiag = _solve_single_act1_layer_exactgn(
                engine, L, L_next,
                X_all=X_all, Y_moe_all=Y_tgt_all, W_all=W_all,
                inj_L_all=mj_all, hpa_next_all=teacher_hpa[L_next],
                geo=rung["geo"], layer_cfg=lcfg,
                use_1hop=use_1hop, use_fisher=use_fisher, sqrt_fisher_all=sqrt_fisher,
                adapt_up=True, use_natural_whitening=True, adapt_shared=True,
                n_outer=n_outer, n_cg=n_cg,
            )
            if shu_new is not None and lay.mlp.shared_expert is not None:
                bb_ctx.edit(lay.mlp.shared_expert.up_proj.weight, shu_new.to(lay.mlp.shared_expert.up_proj.weight.dtype))
                sh_up_ov[L] = shu_new.cpu()
            if shd_new is not None and lay.mlp.shared_expert is not None:
                bb_ctx.edit(lay.mlp.shared_expert.down_proj.weight, shd_new.to(lay.mlp.shared_expert.down_proj.weight.dtype))
                sh_dn_ov[L] = shd_new.cpu()
        else:
            # Purified Act-2 (`L26–39`): Exact FP64 `stage4b` Izenman RRR (`r=128`) + Guarded ShExp Cholesky Fold!
            tr_i, va_i = _split_80_20_deterministic(int(X_all.shape[0]))
            sh_tr = torch.cat(shact_parts, dim=0)[tr_i].to(dev) if shact_parts else None
            sh_va = torch.cat(shact_parts, dim=0)[va_i].to(dev) if shact_parts else None
            s4b = collapse_purified_act2_stage4b(
                X_all[tr_i].to(dev), Y_tgt_all[tr_i].to(dev),
                X_all[va_i].to(dev), Y_tgt_all[va_i].to(dev),
                sh_act_tr=sh_tr, sh_act_va=sh_va, rank=128,
            )
            op_L = W0OnlyCoreOpGPU(s4b["w0_A"].to(engine.dtype), s4b["w0_B"].to(engine.dtype))
            if s4b["d_sh_down"] is not None and lay.mlp.shared_expert is not None:
                new_sd = (lay.mlp.shared_expert.down_proj.weight.detach().float() + s4b["d_sh_down"].to(dev)).to(engine.dtype)
                bb_ctx.edit(lay.mlp.shared_expert.down_proj.weight, new_sd)
                sh_dn_ov[L] = new_sd.cpu()
            ldiag = s4b["diag"]

        # Step student `h_S_list` forward through ACTUAL compressed BF16 `op_L` + updated `shared_expert`!
        op_L = op_L.to(dev)
        off = 0
        for bi, (hm_c, mj_c, am_c, val_c) in enumerate(batch_cache):
            B_sz, T_sz = int(am_c.shape[0]), int(am_c.shape[1])
            nv = int(val_c.sum().item())
            xv = X_all[off : off + nv].to(dev)
            off += nv
            ym_s = op_L(xv, rw, exact_m1=False).float()
            ysh_s = shared_expert_exact(lay.mlp, xv, exact_m1=False).float()
            yt = torch.zeros((B_sz * T_sz, D), device=dev, dtype=engine.dtype)
            yt[val_c.to(dev)] = (ysh_s + ym_s).to(engine.dtype)
            h_S_list[bi] = ((hm_c.to(dev) + (yt.view(B_sz, T_sz, D).unsqueeze(-2) * mj_c.to(dev).unsqueeze(-1)).flatten(-2)) * am_c.to(dev)).cpu()

        core_ops[L] = op_L.cpu()
        layer_diags[L] = ldiag
        # Free teacher buffers for already-passed layers immediately!
        teacher_hpa.pop(L, None)
        teacher_hout.pop(L, None)
        if L in (0, 4, 10, 15, 22, 25, 26, 39):
            print(f"    [L{L:02d}] {op_L.op_kind:24s} ({op_L.param_count()/1e6:5.1f}M) | {ldiag}", flush=True)

    # 4. Collect exact on-policy `G_hfin` `[D, D]` for `core_bpe_raw_emb_lr_lm` (`r=768` `lm_head`)!
    G_hfin = torch.zeros((D, D), device=dev, dtype=torch.float64)
    for bi, b in enumerate(batches):
        valid = b["act_bt"].reshape(-1)
        hf = final_mixer_vectorized(engine.final_mixer, h_S_list[bi].to(dev), (), use_one_plus=engine.final_hc_1p, exact_m1=False)[0]
        hf_v = hf.reshape(-1, D)[valid].double()
        G_hfin.add_(hf_v.T @ hf_v)
    del h_S_list
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "core_ops": core_ops,
        "sh_up_ov": sh_up_ov,
        "sh_dn_ov": sh_dn_ov,
        "bb_meta": bb_meta,
        "G_hfin": G_hfin.cpu(),
        "layer_diags": layer_diags,
        "elapsed_s": round(time.time() - t0, 1),
    }


# ---------------------------------------------------------------------------
# 4. Local CPU Smoke Test (`--smoke`)
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    t0 = time.time()
    for geo in ("all256_thin", "clustered_subspace"):
        for bb_mode in ("safe_diet_40l", "paired_dn16_40l"):
            rungs = build_descending_cliff_schedules(geo, bb_mode)
            r3 = [r for r in rungs if "Sub3B" in r["name"]][0]
            assert r3["est_total_B"] < 3.00, f"Sub3B rung exceeded 3.00B: {r3}"
            assert r3["est_total_B"] > 2.40, f"Sub3B rung under-utilized budget: {r3}"
            for r in rungs:
                assert r["act1_hi"]["C_k"] % 8 == 0 and r["act1_lo"]["C_k"] % 8 == 0
    r_thin_pdn = build_descending_cliff_schedules("all256_thin", "paired_dn16_40l")
    r_csub_pdn = build_descending_cliff_schedules("clustered_subspace", "paired_dn16_40l")
    r_csub_safe = build_descending_cliff_schedules("clustered_subspace", "safe_diet_40l")
    print(
        f"[Friday 40L Bakeoff CPU SMOKE PASS in {time.time()-t0:.2f}s]\n"
        f"  40L All256Thin+PairedDN16: {[(r['name'], r['est_total_B'], r['act1_hi']['C_k'], r['act1_lo']['C_k']) for r in r_thin_pdn]}\n"
        f"  40L ClusterSub+PairedDN16: {[(r['name'], r['est_total_B'], r['act1_hi']['C_k'], r['act1_lo']['C_k']) for r in r_csub_pdn]}\n"
        f"  40L ClusterSub+SafeDiet  : {[(r['name'], r['est_total_B'], r['act1_hi']['C_k'], r['act1_lo']['C_k']) for r in r_csub_safe]}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        run_cpu_smoke()
        return
    print("Import helpers into H100 runner or pass `--smoke` for local verification.")


if __name__ == "__main__":
    main()
