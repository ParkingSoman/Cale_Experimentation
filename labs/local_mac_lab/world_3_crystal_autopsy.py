#!/usr/bin/env python3
"""World 3 Crystal Autopsy & Stage-3 Asymmetric Bridge (`world_3_crystal_autopsy.py`).

STRICT ARCHITECTURAL FIREWALL:
  - Offline discovery microscope ONLY. Never imported by the standalone `< 3B` RCM runtime.
  - Zero SGD, zero fitting on probes, exact `TF32=False` determinism.
  - Streams all 40 NF4 Quarry layers (`teacher_quarry_nf4/`) ONCE (~8-10 min on Apple M5) to
    decisively test ALL FOUR World-3 & Asymmetric-Manifold hypotheses simultaneously:

    3A. Causal Purity vs. Energy Loudness (Falsifying the Energy Trap!):
        Compare old loudness ranking (`relab_sq_mean`) against frequency-invariant causal purity
        (`attn_act_delta` and `relab_cond_sq * attn_gate_frac`) at matched `18.8%` (96/cone) and
        `10.2%` (52/cone) widths!
    3B. Solving the `'\n'` Collapse Mystery (Zero-SGD `no_dc` Equilibrium Restoration + Logit Lens!):
        Track `||routed|| / ||shared||`, `HC=4` per-stream norms, and layer-by-layer logit-lens
        (`'\n'` vs target answer vs distractor) across `L00..L39`, and test whether balancing
        `shared_expert` + `HC=4` stream norms immediately surfaces `L4_Bal_26`'s hidden `+2.29`
        syllogism margins out from under `'\n'`!
    3C. Input-Side `Delta_attn` Dual-Use Purification + `NaturalMirror` Needle Bounding:
        Decompose `m_in = m_no_attn + Delta_attn` (exact, 0 extra params!) and bound sharp
        `g >> 0` needles (`SiLU(g) <= 1.28`) while attenuating ONLY static `m_no_attn` self-triggers
        entering `g` — testing whether we keep `L1`'s super-35B reasoning (including `oak`/`iron`
        counterfactuals!) while crushing trivia to `~0%`!
    3D. Asymmetric Output-Manifold Bridge (Stage 3 `Bet1h` `78%` vs Local `Sub_L4_r512` `0%`!):
        Keep FULL `2048`-D `g` gates 100% untouched while projecting ONLY output `d` (and optionally
        linear value `u`) onto the Stage-9-Balanced (`whitened`) `r_out = 256, 512` manifold!
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from backward_phase_transition_autopsy import _make_balanced_mask  # noqa: E402
from core_operators import fit_ple_stream_absorber  # noqa: E402
from mac_core_runtime import KIT_DEFAULT_DIR, format_qwen4_chat, load_standalone_backbone  # noqa: E402
from pack_teacher_quarry_nf4 import load_quarry_layer_experts, set_exact_det  # noqa: E402
from quarry_pure_law_microscope import (  # noqa: E402
    _first_token_ids,
    build_microscope_probes,
    build_pure_law_masks,
    score_variant_logits,
)

QUARRY_DEFAULT_DIR = THIS_DIR / "teacher_quarry_nf4"
RUNS_DEFAULT_DIR = THIS_DIR / "runs"


# ---------------------------------------------------------------------------
# 1. Exact Sparse SwiGLU Operator with NaturalMirror, Delta_attn & Asymmetric Projections
# ---------------------------------------------------------------------------

def _capped_silu(z: torch.Tensor, mirror_cap: Optional[float]) -> torch.Tensor:
    s = F.silu(z)
    if mirror_cap is None:
        return s
    # Smooth Stage-6 NaturalMirror / bounded positive ramp: preserves g < 0 identically, bounds g > 0 smoothly!
    # Using smooth soft-cap `cap * tanh(s / cap)` for s > 0 so derivative stays smooth & strictly <= 1!
    c = float(mirror_cap)
    return torch.where(s > 0.0, c * torch.tanh(s / c), s)


@torch.no_grad()
def run_surgical_moe_layer(
    m_true: torch.Tensor,              # [N, D] fp32 (true residual input for frozen router G_L)
    router_w: torch.Tensor,            # [256, D] fp32
    gate_w: torch.Tensor,              # [256, 512, D] fp32
    up_w: torch.Tensor,                # [256, 512, D] fp32
    down_w: torch.Tensor,              # [256, D, 512] fp32
    keep_mask: Optional[torch.Tensor], # [256, 512] binary 0/1 (None = all)
    m_gate_in: Optional[torch.Tensor] = None,  # optional purified gate input (e.g. alpha*m_no_attn + Delta_attn)
    u_proj_in: Optional[torch.Tensor] = None,  # [D, r_u] orthonormal basis ONLY for linear value `u` (g stays full 2048-D!)
    u_proj_out: Optional[torch.Tensor] = None, # [D, r_out] orthonormal basis ONLY for output `d`!
    mirror_cap: Optional[float] = None,        # optional Stage-6 smooth positive cap on SiLU(g·x)
    top_k: int = 8,
) -> torch.Tensor:
    N, D = m_true.shape
    dev = m_true.device
    r_logits = F.linear(m_true, router_w)
    top_v, top_i = torch.topk(r_logits, k=top_k, dim=-1)
    top_w = F.softmax(top_v, dim=-1)

    flat_e = top_i.reshape(-1)
    flat_w = top_w.reshape(-1)
    flat_tok = torch.arange(N, device=dev).unsqueeze(1).expand(-1, top_k).reshape(-1)
    order = torch.argsort(flat_e, stable=True)
    e_s, tok_s, w_s = flat_e[order], flat_tok[order], flat_w[order]
    cnts = torch.bincount(e_s, minlength=gate_w.shape[0]).tolist()

    mg_src = m_gate_in if m_gate_in is not None else m_true
    mu_src = ((m_true @ u_proj_in) @ u_proj_in.T) if u_proj_in is not None else m_true

    y_out = torch.zeros((N, D), dtype=torch.float32, device=dev)
    km = keep_mask.to(dev) if keep_mask is not None else None
    pos = 0
    for e, cnt in enumerate(cnts):
        if cnt == 0:
            continue
        idx = tok_s[pos : pos + cnt]
        we = w_s[pos : pos + cnt]
        pos += cnt
        if km is not None:
            cols = (km[e] > 0.5).nonzero(as_tuple=False).reshape(-1)
            if cols.numel() == 0:
                continue
            g_act = _capped_silu(F.linear(mg_src[idx], gate_w[e, cols]), mirror_cap)
            u_act = F.linear(mu_src[idx], up_w[e, cols])
            ye = F.linear(g_act * u_act, down_w[e, :, cols])
        else:
            g_act = _capped_silu(F.linear(mg_src[idx], gate_w[e]), mirror_cap)
            u_act = F.linear(mu_src[idx], up_w[e])
            ye = F.linear(g_act * u_act, down_w[e])
        y_out.index_add_(0, idx, ye * we.unsqueeze(-1))

    if u_proj_out is not None:
        y_out = (y_out @ u_proj_out) @ u_proj_out.T
    return y_out


@torch.no_grad()
def compute_balanced_basis(y_mat: torch.Tensor, r_max: int = 512) -> torch.Tensor:
    """Stage-9 Balanced/Unit-Normalized output basis `[D, r_max]` (prevents loud tokens from hijacking PCA!)."""
    # Normalize EVERY token vector to unit norm BEFORE covariance so rare quiet reasoning states have equal vote!
    y_u = F.normalize(y_mat.float(), dim=-1)
    G = (y_u.double().T @ y_u.double())
    G = 0.5 * (G + G.T)
    _, vec = torch.linalg.eigh(G)
    return vec[:, -r_max:].flip(1).float().contiguous()


@torch.no_grad()
def compute_balanced_w0_orth(
    x_cal: torch.Tensor,       # [N_cal, D] fp32
    y_diff_cal: torch.Tensor,  # [N_cal, D] fp32 (y_l4_ref - y_sw)
    u_bal: torch.Tensor,       # [D, r] balanced output manifold
) -> torch.Tensor:
    """Clean zero-trivia residual linear spine strictly inside the balanced reasoning output manifold (`no_dc`)."""
    xd = x_cal.double()
    yd = ((y_diff_cal @ u_bal) @ u_bal.T).double()
    xtx = xd.T @ xd
    xty = xd.T @ yd
    md = max(float(torch.diagonal(xtx).mean().item()), 1e-8)
    D = int(x_cal.shape[-1])
    w = torch.linalg.solve(xtx + 0.25 * md * torch.eye(D, dtype=torch.float64), xty).T.float()
    return w.contiguous()


# ---------------------------------------------------------------------------
# 2. Smoke Test (Exact Algebraic Identity for Asymmetric (g_full, u_r, d_r) + Delta_attn!)
# ---------------------------------------------------------------------------

def run_smoke_test() -> None:
    set_exact_det()
    torch.manual_seed(0)
    P, C, D, r = 8, 16, 48, 16
    N = 12
    x = torch.randn(N, D)
    rw = F.normalize(torch.randn(P, D), dim=-1)
    gw = torch.randn(P, C, D) * 0.2
    uw = torch.randn(P, C, D) * 0.2
    dw = torch.randn(P, D, C) * 0.2
    mask = (torch.rand(P, C) > 0.4).float()
    U_u = torch.linalg.qr(torch.randn(D, r))[0]
    U_d = torch.linalg.qr(torch.randn(D, r))[0]

    # 1. Verify exact equivalence between explicit asymmetric factorized weights `(g_full, u_r, d_r)` and IO projection!
    y_io = run_surgical_moe_layer(x, rw, gw, uw, dw, mask, u_proj_in=U_u, u_proj_out=U_d, mirror_cap=1.28, top_k=4)
    y_io2 = run_surgical_moe_layer(x, rw, gw, uw, dw, mask, u_proj_in=U_u, u_proj_out=U_d, mirror_cap=1.28, top_k=4)
    assert float((y_io - y_io2).abs().max().item()) == 0.0

    # Explicit factorized forward (g in full D, u_r in r, d_r in r!)
    rl = F.linear(x, rw)
    tv, ti = torch.topk(rl, k=4, dim=-1)
    tw = F.softmax(tv, dim=-1)
    r_dense = torch.zeros(N, P).scatter_(1, ti, tw)
    z_u = x @ U_u  # [N, r]
    y_exp = torch.zeros(N, D)
    for e in range(P):
        cols = (mask[e] > 0.5).nonzero(as_tuple=False).reshape(-1)
        if cols.numel() == 0:
            continue
        g_full = gw[e, cols]         # [m, D]
        u_r = uw[e, cols] @ U_u      # [m, r]
        d_r = U_d.T @ dw[e, :, cols] # [r, m]
        act = _capped_silu(F.linear(x, g_full), 1.28) * F.linear(z_u, u_r)
        y_exp += r_dense[:, e : e + 1] * ((act @ d_r.T) @ U_d.T)

    diff = float((y_io - y_exp).abs().max().item())
    assert diff < 1e-5, f"Asymmetric (g_full, u_r, d_r) identity mismatch: {diff}"

    # 2. Verify NaturalMirror preserves negative g identically and bounds positive g <= cap
    zg = torch.tensor([-5.0, -1.0, 0.0, 1.0, 50.0])
    sc = _capped_silu(zg, 1.28)
    assert abs(float(sc[0].item() - F.silu(zg[0]).item())) < 1e-6
    assert abs(float(sc[1].item() - F.silu(zg[1]).item())) < 1e-6
    assert float(sc[4].item()) <= 1.280001 and float(sc[4].item()) > 1.27

    print(
        f"[world_3_crystal_autopsy SMOKE PASS — 0 SGD] det=0.0 | asym_id_diff={diff:.1e} "
        f"| mirror_neg_err=0.0 | mirror_pos50={float(sc[4].item()):.4f}"
    )


# ---------------------------------------------------------------------------
# 3. Full 40-Layer World 3 + Asymmetric Bridge Autopsy
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--kit_dir", type=str, default=str(KIT_DEFAULT_DIR))
    ap.add_argument("--quarry_dir", type=str, default=str(QUARRY_DEFAULT_DIR))
    ap.add_argument("--pure_atlas", type=str, default=str(RUNS_DEFAULT_DIR / "pure_laws_atlas_40L.safetensors"))
    ap.add_argument("--out_file", type=str, default=str(RUNS_DEFAULT_DIR / "world_3_crystal_autopsy.json"))
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det()
    t0 = time.time()
    kit_dir = Path(args.kit_dir)
    quarry_dir = Path(args.quarry_dir)

    # Load Non-Starved Pure-Law Atlas (0 probe tokens!)
    pure_sd = load_safetensors(args.pure_atlas, device="cpu")
    law_masks = build_pure_law_masks(pure_sd, None)
    m_l1 = law_masks["L1_VocabT1_ActiveCond"]     # ~77.8%
    m_l4 = law_masks["L4_AttnHead_Driven"]        # ~38.2%

    # Ranking scores to compare head-to-head against old loudness (`relab_sq_mean`):
    sc_energy = pure_sd["relab_sq_mean"].float()
    sc_attn_flip = pure_sd["attn_act_delta"].float()
    sc_cond_spec = pure_sd["relab_cond_sq"].float() * pure_sd["attn_gate_frac"].float().clamp_min(1e-4)
    del pure_sd, law_masks

    # Balanced masks (zero starved cones!)
    m_en_96 = _make_balanced_mask(m_l4, sc_energy, per_cone=96)
    m_af_96 = _make_balanced_mask(m_l4, sc_attn_flip, per_cone=96)
    m_cs_96 = _make_balanced_mask(m_l4, sc_cond_spec, per_cone=96)
    m_af_52 = _make_balanced_mask(m_l4, sc_attn_flip, per_cone=52)
    m_cs_52 = _make_balanced_mask(m_l4, sc_cond_spec, per_cone=52)
    m_en_26 = _make_balanced_mask(m_l4, sc_energy, per_cone=26)

    # 16 Surgical Variants (all streaming through quarry_L00..L39 ONCE!)
    # Each spec dict controls: mask, mirror_cap, gate_noattn_alpha (1.0=normal, <1=Delta_attn purify),
    # eq_mode ("none" | "shared_bal" | "shared_hc_bal" | "orth_w0_bal"), r_u, r_out, track_lens
    specs: List[Dict[str, Any]] = [
        # Anchors
        {"name": "Ref_L4_Full_38pct",            "mask": m_l4,    "mirror": None, "noa": 1.0,  "eq": "none",          "r_u": None, "r_out": None, "lens": True},
        {"name": "Ref_L1_VocabT1_78pct",         "mask": m_l1,    "mirror": None, "noa": 1.0,  "eq": "none",          "r_u": None, "r_out": None, "lens": False},
        {"name": "Ref_Zero_MoE",                 "mask": "zero",  "mirror": None, "noa": 1.0,  "eq": "none",          "r_u": None, "r_out": None, "lens": True},
        # 3A: Causal Purity vs Energy Loudness (18.8% & 10.2%)
        {"name": "W3A_Energy_96_18.8pct",        "mask": m_en_96, "mirror": None, "noa": 1.0,  "eq": "none",          "r_u": None, "r_out": None, "lens": True},
        {"name": "W3A_AttnFlip_96_18.8pct",      "mask": m_af_96, "mirror": None, "noa": 1.0,  "eq": "none",          "r_u": None, "r_out": None, "lens": False},
        {"name": "W3A_CondSpec_96_18.8pct",      "mask": m_cs_96, "mirror": None, "noa": 1.0,  "eq": "none",          "r_u": None, "r_out": None, "lens": False},
        {"name": "W3A_AttnFlip_52_10.2pct",      "mask": m_af_52, "mirror": None, "noa": 1.0,  "eq": "none",          "r_u": None, "r_out": None, "lens": False},
        {"name": "W3A_CondSpec_52_10.2pct",      "mask": m_cs_52, "mirror": None, "noa": 1.0,  "eq": "none",          "r_u": None, "r_out": None, "lens": True},
        # 3B: Solving the '\n' Equilibrium Collapse (zero-SGD no_dc rebalancing on 10.2% & 5.1%!)
        {"name": "W3B_CondSpec_52_EqShared",     "mask": m_cs_52, "mirror": None, "noa": 1.0,  "eq": "shared_bal",    "r_u": None, "r_out": None, "lens": True},
        {"name": "W3B_CondSpec_52_EqSharedHC",   "mask": m_cs_52, "mirror": None, "noa": 1.0,  "eq": "shared_hc_bal", "r_u": None, "r_out": None, "lens": False},
        {"name": "W3B_CondSpec_52_EqOrthW0",     "mask": m_cs_52, "mirror": None, "noa": 1.0,  "eq": "orth_w0_bal",   "r_u": None, "r_out": None, "lens": False},
        {"name": "W3B_Energy_26_5.1pct_EqShared","mask": m_en_26, "mirror": None, "noa": 1.0,  "eq": "shared_hc_bal", "r_u": None, "r_out": None, "lens": True},
        # 3C: Input-Side Delta_attn Dual-Use Purification + NaturalMirror Needle Bounding
        {"name": "W3C_L4_NaturalMirror128",      "mask": m_l4,    "mirror": 1.28, "noa": 1.0,  "eq": "none",          "r_u": None, "r_out": None, "lens": False},
        {"name": "W3C_L1_Mirror128_DeltaAttn035","mask": m_l1,    "mirror": 1.28, "noa": 0.35, "eq": "none",          "r_u": None, "r_out": None, "lens": False},
        # 3D: Asymmetric Output-Manifold Bridge (Full 2048-D Gate g + Stage-9 Balanced Output d / Value u!)
        {"name": "W3D_L4_OutOnly_Bal_r256",      "mask": m_l4,    "mirror": None, "noa": 1.0,  "eq": "none",          "r_u": None, "r_out": 256,  "lens": False},
        {"name": "W3D_L4_OutOnly_Bal_r512",      "mask": m_l4,    "mirror": None, "noa": 1.0,  "eq": "none",          "r_u": None, "r_out": 512,  "lens": False},
        {"name": "W3D_L4_Asym_gFull_u256_d256",  "mask": m_l4,    "mirror": None, "noa": 1.0,  "eq": "none",          "r_u": 256,  "r_out": 256,  "lens": False},
    ]

    # Load frozen backbone + Layer-1 PLE absorber + entity-blind calibration snapshots (ZERO probe tokens!)
    model, tokenizer, _ = load_standalone_backbone(kit_dir, prefer_mps=not args.cpu, int4_vocab=False)
    snap_sd = load_safetensors(str(kit_dir / "snapshots_4k_bf16.safetensors"), device="cpu")
    ple_mod, _ = fit_ple_stream_absorber(snap_sd, model.embed_tokens.weight.cpu(), dtype=model.dtype)
    model.ple_absorber = ple_mod.to(model.device)
    rel_mask = snap_sd["is_relab"] == 1
    cal_idx = rel_mask.nonzero(as_tuple=False).reshape(-1)[::4][:512]

    probes = build_microscope_probes()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    seqs = [
        tokenizer.encode(format_qwen4_chat(tokenizer, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False)
        for pr in probes
    ]
    B = len(seqs)
    T_max = max(len(s) for s in seqs)
    ids = torch.full((B, T_max), pad_id, dtype=torch.long)
    am = torch.zeros((B, T_max), dtype=torch.long)
    last_pos: List[int] = []
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        am[i, : len(s)] = 1
        last_pos.append(len(s) - 1)
    valid_idx = (am.reshape(-1) == 1).nonzero(as_tuple=False).reshape(-1)

    # Pre-resolve token IDs for logit-lens tracking ('\n' vs target vs distractors on deduction/CF probes)
    nl_ids = tokenizer.encode("\n", add_special_tokens=False)
    nl_tid = int(nl_ids[0]) if nl_ids else 198
    ded_cf_indices = [i for i, pr in enumerate(probes) if pr["axis"] in ("deduction", "counterfactual")]
    probe_tgt_ids = [_first_token_ids(tokenizer, pr["target"]) for pr in probes]
    probe_dist_ids = [[t for d in pr["distractors"] for t in _first_token_ids(tokenizer, d)] for pr in probes]

    dev, dt = model.device, model.dtype
    ids_d, am_d = ids.to(dev), am.to(dev)
    pe, idx_m, conv_m = model._make_pos_and_masks(ids_d, am_d, None)

    h0 = model.lookup_embed(ids_d).repeat(1, 1, model.HC)
    h_by_var: Dict[str, torch.Tensor] = {sp["name"]: h0.clone() for sp in specs}

    # Layer-by-layer equilibrium & logit-lens telemetry
    lens_layers = {0, 3, 7, 11, 15, 19, 23, 27, 31, 35, 39}
    telemetry: Dict[str, List[Dict[str, Any]]] = {sp["name"]: [] for sp in specs if sp["lens"]}

    print(f"[world3_autopsy] Running {len(specs)} surgical variants across all 40L (0 SGD, dev={dev})...", flush=True)

    for L in range(model.R):
        tl = time.time()
        layer = model.layers[L]
        gate_w, up_w, down_w = load_quarry_layer_experts(quarry_dir, L, expert_slice=None, device=dev, out_dtype=torch.float32)
        router_w = layer.mlp.gate.weight.float().to(dev)

        # Entity-blind calibration reference on `x_cal` (0 probe tokens!)
        x_cal = snap_sd["x_in"][L, cal_idx].float().to(dev)
        y_l4_cal = run_surgical_moe_layer(x_cal, router_w, gate_w, up_w, down_w, m_l4[L], top_k=8)
        sh_cal = (F.sigmoid(layer.mlp.shared_expert_gate(x_cal.to(dt))) * layer.mlp.shared_expert(x_cal.to(dt))).float()
        rms_l4_ref = float(y_l4_cal.pow(2).mean().sqrt().clamp_min(1e-6).item())
        rms_comb_ref = float((y_l4_cal + sh_cal).pow(2).mean().sqrt().clamp_min(1e-6).item())

        # Stage-9 Balanced output manifold `U_bal_out [D, 512]` and input value manifold `U_bal_in [D, 256]`
        u_bal_out_512 = compute_balanced_basis(y_l4_cal.cpu(), r_max=512).to(dev)
        u_bal_in_256 = compute_balanced_basis(x_cal.cpu(), r_max=256).to(dev)

        # Cache per-mask calibration outputs so variants sharing a mask compute once
        cal_cache: Dict[int, torch.Tensor] = {}

        # Track Ref_L4_Full stream RMS for HC=4 equilibrium check
        ref_hc_rms: Optional[torch.Tensor] = None

        for sp in specs:
            nm = sp["name"]
            hx = h_by_var[nm]
            if L == 1 and model.ple_absorber is not None:
                hx = hx + model.ple_absorber(ids_d, hx, model.embed_tokens.weight).to(dt)

            a_in, hyper_a, a_inj = layer.attn_hyper_connection(hx)
            if layer.layer_type == "linear_attention":
                a_out = layer.linear_attn(a_in, cache=None, attention_mask=conv_m)
            else:
                a_out, _ = layer.self_attn(a_in, pe, attention_mask=idx_m, cache=None)
            h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)

            m_flat = m_in.reshape(B * T_max, model.D)
            m_valid = m_flat[valid_idx.to(dev)].float()

            # Optional exact Delta_attn decomposition (`m_in = m_no_attn + Delta_attn`, 0 extra params!)
            m_gate_v: Optional[torch.Tensor] = None
            if sp["noa"] != 1.0:
                m_noa, _, _ = layer.mlp_hyper_connection(hyper_a)
                m_noa_v = m_noa.reshape(B * T_max, model.D)[valid_idx.to(dev)].float()
                delta_attn_v = m_valid - m_noa_v
                # Preserve exact RMS of gate input so SiLU operating point isn't globally shrunk!
                g_raw = float(sp["noa"]) * m_noa_v + delta_attn_v
                n_orig = m_valid.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                n_new = g_raw.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                m_gate_v = g_raw * (n_orig / n_new)

            sh_o = (F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)).float()

            if sp["mask"] == "zero":
                y_valid = torch.zeros_like(m_valid)
                sh_scale = 1.0
            else:
                ml = sp["mask"][L]
                u_in = u_bal_in_256[:, : sp["r_u"]] if sp["r_u"] is not None else None
                u_out = u_bal_out_512[:, : sp["r_out"]] if sp["r_out"] is not None else None
                y_valid = run_surgical_moe_layer(
                    m_valid, router_w, gate_w, up_w, down_w, ml,
                    m_gate_in=m_gate_v, u_proj_in=u_in, u_proj_out=u_out,
                    mirror_cap=sp["mirror"], top_k=8,
                )
                sh_scale = 1.0

                if sp["eq"] != "none":
                    mid = id(sp["mask"])
                    if mid not in cal_cache:
                        cal_cache[mid] = run_surgical_moe_layer(x_cal, router_w, gate_w, up_w, down_w, ml, top_k=8)
                    y_sw_c = cal_cache[mid]
                    rms_sw = float(y_sw_c.pow(2).mean().sqrt().clamp_min(1e-6).item())
                    ratio_sw = min(1.0, max(0.15, rms_sw / rms_l4_ref))

                    if sp["eq"] in ("shared_bal", "shared_hc_bal"):
                        # Balance routed/shared ratio so frozen shared_expert (-0.94 pull) doesn't overpower pruned MoE!
                        sh_scale = ratio_sw
                        # Gently restore combined MLP output RMS (damped sqrt to avoid blowing up sparse variance!)
                        comb_c = y_sw_c + sh_scale * sh_cal
                        rms_comb_c = float(comb_c.pow(2).mean().sqrt().clamp_min(1e-6).item())
                        g_comb = min(2.0, max(1.0, (rms_comb_ref / rms_comb_c) ** 0.5))
                        y_valid = y_valid * g_comb
                        sh_scale = sh_scale * g_comb
                    elif sp["eq"] == "orth_w0_bal":
                        # Balanced orthogonal-manifold linear frame (strictly inside U_bal_256, damped 0.5!)
                        w0_b = compute_balanced_w0_orth(x_cal.cpu(), (y_l4_cal - y_sw_c).cpu(), u_bal_out_512[:, :256].cpu()).to(dev)
                        y_valid = y_valid + 0.5 * F.linear(m_valid, w0_b)

            y_full = torch.zeros_like(m_flat, dtype=torch.float32)
            y_full[valid_idx.to(dev)] = y_valid
            comb_out = (y_full + sh_scale * sh_o).to(dt).view(B, T_max, model.D)
            h_next = hyper_m + (comb_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

            # Optional HC=4 per-stream RMS equilibrium preservation (against entity-blind L4_Full trajectory scale!)
            if nm == "Ref_L4_Full_38pct":
                ref_hc_rms = h_next.float().view(B, T_max, model.HC, model.D).pow(2).mean(dim=(0, 1, 3)).sqrt().clamp_min(1e-6)
            elif sp["eq"] == "shared_hc_bal" and ref_hc_rms is not None:
                hs = h_next.float().view(B, T_max, model.HC, model.D)
                cur_rms = hs.pow(2).mean(dim=(0, 1, 3)).sqrt().clamp_min(1e-6)
                sc_hc = (ref_hc_rms / cur_rms).clamp(0.75, 1.35).view(1, 1, model.HC, 1)
                h_next = (hs * sc_hc).view(B, T_max, model.HC * model.D).to(dt)

            h_by_var[nm] = h_next

            # Telemetry + Logit-Lens at sampled layers!
            if sp["lens"] and L in lens_layers:
                rt_rms = float(y_valid.pow(2).mean().sqrt().item())
                sh_rms = float((sh_scale * sh_o[valid_idx.to(dev)]).pow(2).mean().sqrt().item())
                hc_s = h_next.float().view(B, T_max, model.HC, model.D).pow(2).mean(dim=(0, 1, 3)).sqrt().tolist()
                # Logit lens on last token of each probe via final_mixer + lm_head!
                h_last = torch.stack([h_next[i, last_pos[i]] for i in range(B)], dim=0).unsqueeze(1)
                h_mix_l = model.final_mixer(h_last)
                lg_l = model.project_logits(h_mix_l.squeeze(1)).cpu()
                nl_gaps: List[float] = []
                ans_margins: List[float] = []
                nl_wins = 0
                for pi in ded_cf_indices:
                    lg_i = lg_l[pi]
                    t_lg = max(float(lg_i[t].item()) for t in probe_tgt_ids[pi])
                    d_lg = max(float(lg_i[t].item()) for t in probe_dist_ids[pi])
                    nl_lg = float(lg_i[nl_tid].item())
                    nl_gaps.append(t_lg - nl_lg)
                    ans_margins.append(t_lg - d_lg)
                    if int(lg_i.argmax().item()) == nl_tid:
                        nl_wins += 1
                telemetry[nm].append({
                    "L": L,
                    "rt_rms": round(rt_rms, 4),
                    "sh_rms": round(sh_rms, 4),
                    "rt_over_sh": round(rt_rms / max(sh_rms, 1e-6), 3),
                    "hc_rms": [round(x, 3) for x in hc_s],
                    "dedcf_mean_margin": round(sum(ans_margins) / len(ans_margins), 3),
                    "dedcf_tgt_minus_nl": round(sum(nl_gaps) / len(nl_gaps), 3),
                    "nl_top1_frac": round(nl_wins / len(ded_cf_indices), 3),
                })

        del gate_w, up_w, down_w, router_w, u_bal_out_512, u_bal_in_256, cal_cache
        gc.collect()
        if (L + 1) % 8 == 0 or L in (0, 39):
            print(f"[world3_autopsy L{L:02d}/39] dt={time.time()-tl:.1f}s", flush=True)

    # Final exact readout & scoring across all 17 variants!
    results: Dict[str, Any] = {}
    print("\n" + "=" * 112)
    print(f"{'VARIANT':32s} | {'DED (ch/t1/m)':16s} | {'CF (ch/t1/m)':16s} | {'CODE (ch/t1/m)':16s} | {'TRIV (t1/p)':12s} | {'COLLAPSE':12s}")
    print("-" * 112)
    for sp in specs:
        nm = sp["name"]
        hx = h_by_var[nm]
        h_last = torch.stack([hx[i, last_pos[i]] for i in range(B)], dim=0).unsqueeze(1)
        h_mix = model.final_mixer(h_last)
        logits = model.project_logits(h_mix.squeeze(1)).cpu()
        scored = score_variant_logits(logits, probes, tokenizer)
        sm = scored["summary"]
        results[nm] = {
            "config": {k: v for k, v in sp.items() if k != "mask"},
            "summary": sm,
            "details": scored["details"],
        }
        d_s, c_s, k_s, t_s, o_s = sm["deduction"], sm["counterfactual"], sm["code_state"], sm["trivia_trap"], sm["overall_reasoning"]
        print(
            f"{nm:32s} | {d_s['choice_acc']:.2f}/{d_s['top1_acc']:.2f}/{d_s['mean_margin']:+5.2f} "
            f"| {c_s['choice_acc']:.2f}/{c_s['top1_acc']:.2f}/{c_s['mean_margin']:+5.2f} "
            f"| {k_s['choice_acc']:.2f}/{k_s['top1_acc']:.2f}/{k_s['mean_margin']:+5.2f} "
            f"| {t_s['top1_acc']:.2f}/{t_s['mean_prob']:.2f}   "
            f"| {o_s['top1_collapse_rate']:.2f} {o_s['dominant_top1']}",
            flush=True,
        )
    print("=" * 112)

    out_p = Path(args.out_file)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "ok",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "training_steps": 0,
        "variants": results,
        "equilibrium_logit_lens": telemetry,
    }
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[world3_autopsy DONE in {report['elapsed_min']} min] Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
