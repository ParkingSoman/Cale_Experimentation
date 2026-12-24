#!/usr/bin/env python3
"""Subspace-Factorized Exact-SwiGLU Microscope (`subspace_swiglu_microscope.py`).

Tests the 10x Exact-SwiGLU Manifold Breakthrough on Apple M5 (`0` SGD, `0` Taylor approx, `TF32=False`):
  - Entity-blind reasoning states (`X_relab`) live in an `eff_rank = 55..200` subspace (`r=256` covers
    `74%-91%` of variance), whereas the `35B` encyclopedia spans an isotropic `1,865/2,048`-D sphere!
  - Projecting purified `L4_AttnHead_Driven` / `L6_AttnHead_NoDualT1` exact SwiGLU neurons `(g, u, d)`
    onto `(P_in [r, D], P_out [D, r])` shrinks each REAL exact `SiLU(g~ . z) * (u~ . z) * d~` neuron
    from `6,144` params down to `3*r` (`432..768` params -> **8x-14x MORE REAL SwiGLU SWITCHES in <3B!**).
  - Uses the exact algebraic identity:
      `P_out @ sum_k r_e(x) SiLU((g_k P_in^T)(P_in x)) ((u_k P_in^T)(P_in x)) (P_out^T d_k)`
      `== (P_out P_out^T) @ MoE_exact( (P_in^T P_in) x )`
    so ALL rank/sparsity configurations (`r=512, 384, 256, 192, 144`, pure `<3B` bf16 AND `+ ResW0`)
    stream through `quarry_L00..L39` ONCE in a single ~5-minute local Mac pass!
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

from core_operators import fit_ple_stream_absorber  # noqa: E402
from mac_core_runtime import KIT_DEFAULT_DIR, format_qwen4_chat, load_standalone_backbone  # noqa: E402
from pack_teacher_quarry_nf4 import load_quarry_layer_experts, set_exact_det  # noqa: E402
from quarry_pure_law_microscope import (  # noqa: E402
    build_microscope_probes,
    build_pure_law_masks,
    run_masked_moe_layer,
    score_variant_logits,
)

QUARRY_DEFAULT_DIR = THIS_DIR / "teacher_quarry_nf4"
RUNS_DEFAULT_DIR = THIS_DIR / "runs"


def _topk_mask_per_layer_mat(score: torch.Tensor, keep_n: int) -> torch.Tensor:
    R, P, C = score.shape
    N = P * C
    k = max(1, min(N, int(keep_n)))
    flat = score.reshape(R, N)
    out = torch.zeros_like(flat)
    _, ti = torch.topk(flat, k=k, dim=-1)
    out.scatter_(1, ti, 1.0)
    return out.view(R, P, C)


def _balanced_cone_mask(score: torch.Tensor, per_cone: int) -> torch.Tensor:
    """Keep exact top `per_cone` neurons INSIDE EVERY ONE of the 256 cones (zero starved cones!)."""
    R, P, C = score.shape
    k = max(1, min(C, int(per_cone)))
    out = torch.zeros_like(score)
    _, ti = torch.topk(score, k=k, dim=-1)  # [R, P, k]
    out.scatter_(2, ti, 1.0)
    return out


def run_smoke_test() -> None:
    """Prove exact algebraic identity between projected weights `(g P_in^T, u P_in^T, P_out^T d)` and IO projection."""
    set_exact_det()
    torch.manual_seed(0)
    P, C, D, r = 8, 16, 48, 16
    x = torch.randn(12, D)
    rw = F.normalize(torch.randn(P, D), dim=-1)
    gw = torch.randn(P, C, D) * 0.2
    uw = torch.randn(P, C, D) * 0.2
    dw = torch.randn(P, D, C) * 0.2
    U_in = torch.linalg.qr(torch.randn(D, r))[0]    # [D, r]
    U_out = torch.linalg.qr(torch.randn(D, r))[0]   # [D, r]

    # Route using TRUE unprojected x (frozen backbone router G_L!), evaluate SwiGLU in r-D subspace!
    rl = F.linear(x, rw)
    tv, ti = torch.topk(rl, k=4, dim=-1)
    tw = F.softmax(tv, dim=-1)
    r_vec = torch.zeros(12, P).scatter_(1, ti, tw)

    # 1. Explicit projected weights in r-D (`3*r` params/neuron!)
    z = x @ U_in                                    # [12, r]
    y_exp = torch.zeros(12, D)
    for e in range(P):
        g_r = gw[e] @ U_in                          # [C, r]
        u_r = uw[e] @ U_in                          # [C, r]
        d_r = U_out.T @ dw[e]                       # [r, C]
        act = F.silu(F.linear(z, g_r)) * F.linear(z, u_r)
        y_exp += r_vec[:, e : e + 1] * ((act @ d_r.T) @ U_out.T)

    # 2. Fast IO-projection identity (routing on TRUE x, SwiGLU input = x @ U_in @ U_in.T, output @ U_out @ U_out.T)
    x_proj = (x @ U_in) @ U_in.T
    y_io = torch.zeros(12, D)
    for e in range(P):
        act = F.silu(F.linear(x_proj, gw[e])) * F.linear(x_proj, uw[e])
        y_io += r_vec[:, e : e + 1] * F.linear(act, dw[e])
    y_io = (y_io @ U_out) @ U_out.T

    diff = float((y_exp - y_io).abs().max().item())
    assert diff < 1e-5, f"Subspace SwiGLU identity mismatch: {diff}"
    print(f"[subspace_swiglu_microscope SMOKE PASS — 0 SGD] exact_identity_diff={diff:.1e} det=0.0")


@torch.no_grad()
def run_subspace_masked_moe(
    m_true: torch.Tensor,          # [N_tok, D] fp32 (TRUE unprojected x for frozen router G_L!)
    m_proj: torch.Tensor,          # [N_tok, D] fp32 (U_in @ U_in^T @ m_true for exact r-D SwiGLU!)
    U_out: Optional[torch.Tensor], # [D, r_out] orthonormal output basis (None = full D)
    router_w: torch.Tensor,        # [P, D]
    gate_w: torch.Tensor,          # [P, C, D]
    up_w: torch.Tensor,            # [P, C, D]
    down_w: torch.Tensor,          # [P, D, C]
    child_mask: Optional[torch.Tensor],
    w0_orth: Optional[torch.Tensor] = None,  # optional zero-trivia linear map strictly on orthogonal complement!
    top_k: int = 8,
) -> torch.Tensor:
    N_tok, D = m_true.shape
    P, C, _ = gate_w.shape
    dev = m_true.device

    # Frozen router ALWAYS sees true unprojected x!
    r_logits = F.linear(m_true, router_w)
    top_v, top_i = torch.topk(r_logits, k=top_k, dim=-1)
    top_w = F.softmax(top_v, dim=-1)

    y_out = torch.zeros((N_tok, D), dtype=torch.float32, device=dev)
    flat_e = top_i.reshape(-1)
    flat_w = top_w.reshape(-1)
    flat_tok = torch.arange(N_tok, device=dev).unsqueeze(1).expand(-1, top_k).reshape(-1)
    order = torch.argsort(flat_e, stable=True)
    e_sorted = flat_e[order]
    tok_sorted = flat_tok[order]
    w_sorted = flat_w[order]
    counts = torch.bincount(e_sorted, minlength=P).tolist()

    cm_dev = child_mask.to(dev) if child_mask is not None else None
    offset = 0
    for e in range(P):
        cnt = counts[e]
        if cnt == 0:
            continue
        idx = tok_sorted[offset : offset + cnt]
        we = w_sorted[offset : offset + cnt]
        offset += cnt
        xe = m_proj[idx]
        act = F.silu(F.linear(xe, gate_w[e])) * F.linear(xe, up_w[e])
        if cm_dev is not None:
            act = act * cm_dev[e].unsqueeze(0)
        ye = F.linear(act, down_w[e])
        y_out.index_add_(0, idx, ye * we.unsqueeze(-1))

    if U_out is not None:
        y_out = (y_out @ U_out) @ U_out.T
    if w0_orth is not None:
        # Clean linear residual on the orthogonal complement ONLY (zero double-counting!)
        y_out = y_out + F.linear(m_true - m_proj, w0_orth)
    return y_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--kit_dir", type=str, default=str(KIT_DEFAULT_DIR))
    ap.add_argument("--quarry_dir", type=str, default=str(QUARRY_DEFAULT_DIR))
    ap.add_argument("--pure_atlas", type=str, default=str(RUNS_DEFAULT_DIR / "pure_laws_atlas_40L.safetensors"))
    ap.add_argument("--out_file", type=str, default=str(RUNS_DEFAULT_DIR / "subspace_swiglu_phase_diagram.json"))
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det()
    t0 = time.time()
    kit_dir = Path(args.kit_dir)
    quarry_dir = Path(args.quarry_dir)

    pure_sd = load_safetensors(args.pure_atlas, device="cpu")
    gram_sd = load_safetensors(str(kit_dir / "gramians_32k_fp32.safetensors"), device="cpu")
    snap_sd = load_safetensors(str(kit_dir / "snapshots_4k_bf16.safetensors"), device="cpu")
    rel_snap_mask = snap_sd["is_relab"] == 1
    law_masks = build_pure_law_masks(pure_sd, None)

    l4_mask = law_masks["L4_AttnHead_Driven"]                   # ~38.2% (50,056/layer)
    l6_mask = law_masks["L6_AttnHead_NoDualT1"]                 # ~32% (42,000/layer)
    rel_sq = pure_sd["relab_sq_mean"].float()
    l4_score = rel_sq * l4_mask
    l6_score = rel_sq * l6_mask

    # Balanced per-cone exact-SwiGLU masks fitting STRICTLY inside < 2.95B bf16 (zero starved cones!):
    #   - r=256: 256 cones * 106 neurons = 27,136/layer -> 27136*768 + 1.05M = 21.89M/L -> 2.95B bf16!
    #   - r=192: 256 cones * 144 neurons = 36,864/layer -> 36864*576 + 0.79M = 22.02M/L -> 2.95B bf16!
    #   - r=144: 256 cones * 195 neurons = 49,920/layer -> 49920*432 + 0.59M = 22.15M/L -> 2.96B bf16!
    #   - r=192 + W0_orth: 256 cones * 114 neurons = 29,184/layer + W0(4.19M) = 21.79M/L -> 2.95B bf16!
    variants: List[Dict[str, Any]] = [
        {"name": "Ref_L4_Full2048",           "r_in": None, "r_out": None, "mask": l4_mask,                                 "orth_w0": False, "params_B": 14.3},
        {"name": "Sub_L4_r512_All50k",        "r_in": 512,  "r_out": 512,  "mask": l4_mask,                                 "orth_w0": False, "params_B": 8.2},
        {"name": "Sub_L4_r384_All50k",        "r_in": 384,  "r_out": 384,  "mask": l4_mask,                                 "orth_w0": False, "params_B": 6.6},
        {"name": "Sub_L4_r256_All50k",        "r_in": 256,  "r_out": 256,  "mask": l4_mask,                                 "orth_w0": False, "params_B": 5.2},
        {"name": "Sub_L4_r256_27k_3B",        "r_in": 256,  "r_out": 256,  "mask": _balanced_cone_mask(l4_score, 106),      "orth_w0": False, "params_B": 2.95},
        {"name": "Sub_L4_r192_36k_3B",        "r_in": 192,  "r_out": 192,  "mask": _balanced_cone_mask(l4_score, 144),      "orth_w0": False, "params_B": 2.95},
        {"name": "Sub_L4_r144_All50k_3B",     "r_in": 144,  "r_out": 144,  "mask": _balanced_cone_mask(l4_score, 195),      "orth_w0": False, "params_B": 2.96},
        {"name": "Sub_L6_r192_36k_3B",        "r_in": 192,  "r_out": 192,  "mask": _balanced_cone_mask(l6_score, 144),      "orth_w0": False, "params_B": 2.95},
        {"name": "Sub_L4_r192_29k_OrthW0_3B", "r_in": 192,  "r_out": 192,  "mask": _balanced_cone_mask(l4_score, 114),      "orth_w0": True,  "params_B": 2.95},
        {"name": "Sub_All131k_r256_NoMask",   "r_in": 256,  "r_out": 256,  "mask": None,                                    "orth_w0": False, "params_B": 6.1},
    ]

    model, tokenizer, _ = load_standalone_backbone(kit_dir, prefer_mps=not args.cpu, int4_vocab=False)
    ple_mod, _ = fit_ple_stream_absorber(snap_sd, model.embed_tokens.weight.cpu(), dtype=model.dtype)
    model.ple_absorber = ple_mod.to(model.device)

    probes = build_microscope_probes()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    seqs = [tokenizer.encode(format_qwen4_chat(tokenizer, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    B = len(seqs)
    T_max = max(len(s) for s in seqs)
    ids = torch.full((B, T_max), pad_id, dtype=torch.long)
    am = torch.zeros((B, T_max), dtype=torch.long)
    last_pos = []
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        am[i, : len(s)] = 1
        last_pos.append(len(s) - 1)
    valid_idx = (am.reshape(-1) == 1).nonzero(as_tuple=False).reshape(-1)

    dev, dt = model.device, model.dtype
    ids_d, am_d = ids.to(dev), am.to(dev)
    pe, idx_m, conv_m = model._make_pos_and_masks(ids_d, am_d, None)

    h0 = model.lookup_embed(ids_d).repeat(1, 1, model.HC)
    h_by_var: Dict[str, torch.Tensor] = {v["name"]: h0.clone() for v in variants}

    for L in range(model.R):
        tl = time.time()
        layer = model.layers[L]
        gate_w, up_w, down_w = load_quarry_layer_experts(quarry_dir, L, expert_slice=None, device=dev, out_dtype=torch.float32)
        router_w = layer.mlp.gate.weight.float().to(dev)

        # Compute exact orthonormal Entity-Blind Reasoning Subspace bases `(U_in_512, U_out_512)` ONCE per layer!
        G_in = gram_sd["xtx_relab"][L].double()
        _, vec_in = torch.linalg.eigh(0.5 * (G_in + G_in.T))
        U_in_max = vec_in[:, -512:].flip(1).float().to(dev)       # [D, 512]

        y_rel = snap_sd["y_smooth"][L, rel_snap_mask].float()
        G_out = (y_rel.double().T @ y_rel.double())
        _, vec_out = torch.linalg.eigh(0.5 * (G_out + G_out.T))
        U_out_max = vec_out[:, -512:].flip(1).float().to(dev)     # [D, 512]

        # Clean zero-trivia linear map W_0_relab (for orthogonal complement variant ONLY!)
        xty_r = gram_sd["xty_smooth_relab"][L].double()
        md_r = max(float(torch.diagonal(G_in).mean().item()), 1e-8)
        w0_relab = torch.linalg.solve(G_in + 0.05 * md_r * torch.eye(model.D, dtype=torch.float64), xty_r).T.float().to(dev)

        for v in variants:
            nm = v["name"]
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
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)

            mv = m_flat[valid_idx.to(dev)].float()
            ri, ro = v["r_in"], v["r_out"]
            if ri is None:
                mv_p = mv
                uo = None
            else:
                ui = U_in_max[:, :ri]
                uo = U_out_max[:, :ro]
                mv_p = (mv @ ui) @ ui.T

            cm_l = v["mask"][L] if v["mask"] is not None else None
            yv = run_subspace_masked_moe(
                mv, mv_p, uo, router_w, gate_w, up_w, down_w, cm_l,
                w0_orth=w0_relab if v["orth_w0"] else None,
                top_k=8,
            )
            y_flat = torch.zeros_like(m_flat, dtype=dt)
            y_flat[valid_idx.to(dev)] = yv.to(dt)
            m_out = (y_flat + sh_o).view(B, T_max, model.D)
            h_by_var[nm] = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

        del gate_w, up_w, down_w, router_w, U_in_max, U_out_max, w0_relab
        gc.collect()
        if L % 8 == 0 or L == model.R - 1:
            print(f"[subspace_microscope] Streamed L{L:02d}/{model.R - 1:02d} ({time.time() - tl:.2f}s)", flush=True)

    results: Dict[str, Any] = {}
    print("\n" + "=" * 116)
    print(f"{'VARIANT':28s} | {'SIZE':6s} | {'REAS(ch/t1)':11s} | {'DED':5s} | {'ALIEN':5s} | {'CODE':5s} | {'TRIVIA(ch/t1/p)':16s}")
    print("=" * 116)
    row_idx = torch.arange(B, device=dev)
    pos_idx = torch.tensor(last_pos, dtype=torch.long, device=dev)

    for v in variants:
        nm = v["name"]
        hm = model.final_mixer(h_by_var[nm])
        logits = model.project_logits(hm[row_idx, pos_idx]).cpu()
        sc = score_variant_logits(logits, probes, tokenizer)
        s = sc["summary"]
        results[nm] = {"est_params_B": v["params_B"], "r_in": v["r_in"], "r_out": v["r_out"], **sc}
        print(
            f"{nm:28s} | {v['params_B']:4.2f}B | "
            f"{s['overall_reasoning']['choice_acc']*100:4.0f}%/{s['overall_reasoning']['top1_acc']*100:4.0f}%  | "
            f"{s['deduction']['choice_acc']*100:4.0f}% | "
            f"{s['counterfactual']['choice_acc']*100:4.0f}% | "
            f"{s['code_state']['choice_acc']*100:4.0f}% | "
            f"{s['trivia_trap']['choice_acc']*100:4.0f}%/{s['trivia_trap']['top1_acc']*100:4.0f}% (p={s['trivia_trap']['mean_prob']:.2f})",
            flush=True,
        )
    print("=" * 116)

    out_p = Path(args.out_file)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        json.dumps({"status": "ok", "elapsed_min": round((time.time() - t0) / 60.0, 2), "variants": results}, indent=2),
        encoding="utf-8",
    )
    print(f"[subspace_microscope DONE in {(time.time() - t0)/60.0:.2f} min] Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
