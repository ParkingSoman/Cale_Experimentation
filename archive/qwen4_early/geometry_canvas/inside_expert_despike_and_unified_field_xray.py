#!/usr/bin/env python3
"""Iteration 12: Inside-Expert Spectral De-Spiking + Depth-2 & Unified-Basis Full-2048-D Continuous Field X-Ray (`0` SGD!).

Directly tests the user's 1,000x breakthroughs + Iteration 11's `L00..L19` discovery (~5 min on A100!):

PART 1 (~45s — Single-Pass Layer-Major 40-Layer Inside-Expert Spectral De-Spiking Curve!):
  Computes exact top-64 SVD `(U_64, V_64)` inside ALL 256 experts x 40 layers ONCE, then evaluates 9 live
  40-layer models in ONE layer-major pass (`~45s` total instead of 25 min!):
    - `SoftT0.75_ExpSVD_All_r64 / r32 / r16 / r8 / r4`  (inside-expert rank `64..4` out of `512` + `Soft_T0.75`)
    - `SoftT0.75_ExpSVD_Down_r32 / GU_r32`              (which matrices inside experts hold trivia spikes?)
    - `Top8_ExpSVD_All_r32 / r16`                       (pure inside-expert de-spiking with raw `Top-8` router!)

PART 2 (~3.5 min — 8-Way 1,000x Pillar-2 Bake-Off on `L04, L12, L20, L28` — BOTH Raw `Soft_T0.75` AND Winning `ExpSVD` Target!):
  Logs BOTH Euclidean `OOD R^2` AND `J_mlp[L]`-causal `OOD R^2_J` (with safe key guard):
    - `A0_Poly128`              (`0.36B` core): Iteration-10 champion (`W_0 + Poly2(r=128)`)
    - `A1_Poly128_Jmlp`         (`0.36B` core): Same budget, `J_mlp`-causal output basis `U_out_J`!
    - `A2_AttnCross_Poly`       (`0.62B` core): `W_0 m_in + W_a a_out + Poly2(m_in[:96]) + Cross(a_out[:64] x m_in[:64])`!
    - `A3_Expanded_Poly256`     (`0.64B` core): 2-stage algebraic polynomial spanning top `256` dims (`0..127` + `0..63 x 128..255`)!
    - `A4_Poly128_Plus_GB16`    (`0.68B` core): `Poly2(128)` + `GatedBilinear(Q=16, r_in=512)` (degree-2 + GN SiLU + smooth router)!
    - `A5_Depth2_Deg4_Field`    (`0.64B` core): **DEPTH-2 `0`-SGD CONTINUOUS FIELD** (`y1 = Poly128(x)` -> `y2 = Poly2([x_64, y1_64])` -> degree-4!)
    - `A6_WeightHessian_0Tok`   (zero-token analytical weight-space quadratic tensor!)
    - `A7_UnifiedExpBasis_P128` (`0.36B` core): **UNIFIED 256-EXPERT WEIGHT-GRAM INPUT BASIS** (`G_in = sum_e (W_g^T W_g + W_u^T W_u)`)!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
MAC_DIR = LAB_DIR / "local_mac_lab"
BOUNDARY_DIR = THIS_DIR / "boundary"
for _p in (str(THIS_DIR), str(MAC_DIR), str(BOUNDARY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gated_bilinear_foundry import fit_gated_bilinear_layer_zero_sgd  # noqa: E402
from hybrid_kernel_poly_foundry import build_clean_rich_3split_corpus  # noqa: E402
from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from smooth_core_frontier_xray import capped_silu, eval_field_metrics, solve_ridge_eigen_cv  # noqa: E402
from smooth_core_oracle_curve import eval_nf4_moe_smooth  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from surgical_autopsy_and_jspace_attn_poly_xray import (  # noqa: E402
    eval_analytical_weight_hessian_quadratic,
    eval_j_r2,
    solve_feat_ridge_clean,
)


# ---------------------------------------------------------------------------
# 1. Exact Fast Factorized Inside-Expert Rank-`r_e` Spectral De-Spiking (`0` SGD!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _top_r_factors(W: torch.Tensor, r_max: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact top-`r_max` SVD factors `(U [B, C, r], V [B, r, D])` of `W [B, C, D]` (`C <= D`), ordered ASCENDING so `[:, :, -r:]` / `[:, -r:, :]` is exact rank-`r`!"""
    B, C, D = int(W.shape[0]), int(W.shape[1]), int(W.shape[2])
    r = min(int(r_max), C, D)
    wf = W.float()
    G = torch.bmm(wf, wf.transpose(1, 2))
    G = 0.5 * (G + G.transpose(1, 2))
    _, evecs = torch.linalg.eigh(G)  # ascending
    U = evecs[:, :, -r:].contiguous()       # [B, C, r]
    V = torch.bmm(U.transpose(1, 2), wf).contiguous()  # [B, r, D]
    return U.to(torch.bfloat16), V.to(torch.bfloat16)


@torch.no_grad()
def _build_layer_svd_chunks(
    moe: Any,
    r_max: int = 64,
    expert_chunk: int = 64,
) -> List[Dict[str, torch.Tensor]]:
    """Dequantize all 256 experts of one layer ONCE and compute exact top-`r_max` SVD factors for `(W_g, W_u, W_d)`."""
    E = int(moe.num_experts)
    dev = moe.gu_packed.device
    chunks: List[Dict[str, torch.Tensor]] = []
    for e0 in range(0, E, expert_chunk):
        e1 = min(e0 + expert_chunk, E)
        e_ids = torch.arange(e0, e1, device=dev)
        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, e_ids, torch.bfloat16)
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, e_ids, torch.bfloat16)  # [be, D, C]
        g_w, u_w = gu.chunk(2, dim=1)  # each [be, C, D]
        Ug, Vg = _top_r_factors(g_w, r_max)
        Uu, Vu = _top_r_factors(u_w, r_max)
        Ud, Vd = _top_r_factors(dn.transpose(1, 2), r_max)  # dn^T is [be, C, D]
        chunks.append({
            "e0": e0, "e1": e1,
            "g_full": g_w.contiguous(), "u_full": u_w.contiguous(), "dn_full": dn.contiguous(),
            "Ug": Ug, "Vg": Vg, "Uu": Uu, "Vu": Vu, "Ud": Ud, "Vd": Vd,
        })
        del gu
    return chunks


@torch.no_grad()
def _eval_moe_from_svd_chunks(
    chunks: List[Dict[str, torch.Tensor]],
    x_flat: torch.Tensor,          # [N, D]
    router_w: torch.Tensor,        # [E, D]
    rank_e: int,
    svd_target: str,               # "all" | "down" | "gu"
    routing_mode: str = "soft",    # "soft" | "top8"
    temp: float = 0.75,
    mirror_cap: float = 1.28,
) -> torch.Tensor:
    """Fast exact evaluation of any inside-expert SVD rank `r <= r_max` from precomputed layer chunks!"""
    out_dtype = x_flat.dtype
    N, D = int(x_flat.shape[0]), int(x_flat.shape[1])
    if N > 2048:
        out = torch.empty((N, D), dtype=out_dtype, device=x_flat.device)
        for i0 in range(0, N, 2048):
            i1 = min(i0 + 2048, N)
            out[i0:i1] = _eval_moe_from_svd_chunks(
                chunks, x_flat[i0:i1], router_w, rank_e=rank_e, svd_target=svd_target,
                routing_mode=routing_mode, temp=temp, mirror_cap=mirror_cap,
            )
        return out

    dev = x_flat.device
    logits = F.linear(x_flat.float(), router_w.float())  # [N, E]
    if routing_mode == "top8":
        top_v, top_i = torch.topk(logits, 8, dim=-1)
        top_p = F.softmax(top_v, dim=-1)
        p_mat = torch.zeros_like(logits)
        p_mat.scatter_(1, top_i, top_p)
    else:
        p_mat = F.softmax(logits / max(float(temp), 1e-4), dim=-1)

    acc = torch.zeros((N, D), dtype=torch.float32, device=dev)
    xb = x_flat.to(torch.bfloat16)
    use_gu_svd = svd_target in ("all", "gu")
    use_dn_svd = svd_target in ("all", "down")

    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        be = e1 - e0
        C = int(ch["dn_full"].shape[2])
        if use_gu_svd:
            r = min(int(rank_e), int(ch["Vg"].shape[1]))
            Vg = ch["Vg"][:, -r:, :].contiguous()  # [be, r, D]
            Ug = ch["Ug"][:, :, -r:].contiguous()  # [be, C, r]
            Vu = ch["Vu"][:, -r:, :].contiguous()
            Uu = ch["Uu"][:, :, -r:].contiguous()
            tg = F.linear(xb, Vg.reshape(be * r, D)).view(N, be, r).permute(1, 0, 2)  # [be, N, r]
            g_all = torch.bmm(tg, Ug.transpose(1, 2)).permute(1, 0, 2).float()       # [N, be, C]
            tu = F.linear(xb, Vu.reshape(be * r, D)).view(N, be, r).permute(1, 0, 2)
            u_all = torch.bmm(tu, Uu.transpose(1, 2)).permute(1, 0, 2).float()
        else:
            g_all = F.linear(xb, ch["g_full"].reshape(be * C, D)).float().view(N, be, C)
            u_all = F.linear(xb, ch["u_full"].reshape(be * C, D)).float().view(N, be, C)

        act = capped_silu(g_all, mirror_cap) * u_all * p_mat[:, e0:e1].unsqueeze(-1)  # [N, be, C]
        act_b = act.permute(1, 0, 2).to(torch.bfloat16)  # [be, N, C]
        if use_dn_svd:
            r = min(int(rank_e), int(ch["Vd"].shape[1]))
            Ud = ch["Ud"][:, :, -r:].contiguous()  # [be, C, r]
            Vd = ch["Vd"][:, -r:, :].contiguous()  # [be, r, D]
            s = torch.bmm(act_b, Ud)               # [be, N, r]
            y_ch = torch.bmm(s, Vd).float().sum(dim=0)  # [N, D]
        else:
            y_ch = torch.bmm(act_b, ch["dn_full"].transpose(1, 2)).float().sum(dim=0)
        acc.add_(y_ch)
        del g_all, u_all, act, act_b, y_ch

    return acc.to(out_dtype)


@torch.no_grad()
def compute_unified_expert_input_basis(
    chunks: List[Dict[str, torch.Tensor]],
    x_tr: torch.Tensor,
    rank: int = 128,
) -> torch.Tensor:
    """Compute the permutation-invariant Unified 256-Expert Weight-Energy Input Basis `[rank, D]` (`0` SGD!).

    Pools `G_in = mean_e (W_{g,e}^T W_{g,e} + W_{u,e}^T W_{u,e})` across ALL 256 experts as ONE unified operator,
    then extracts the top-`rank` directions of `G_in^{1/2} Cov(x) G_in^{1/2}` mapped back and orthonormalized in input space!
    """
    D = int(x_tr.shape[1])
    dev = x_tr.device
    G_in = torch.zeros((D, D), dtype=torch.float64, device=dev)
    n_exp = 0
    for ch in chunks:
        gw = ch["g_full"].float().reshape(-1, D).double()  # [be*C, D]
        uw = ch["u_full"].float().reshape(-1, D).double()
        G_in.addmm_(gw.T, gw)
        G_in.addmm_(uw.T, uw)
        n_exp += int(ch["e1"]) - int(ch["e0"])
        del gw, uw
    G_in.div_(max(float(n_exp), 1.0))
    ev_g, vc_g = torch.linalg.eigh(0.5 * (G_in + G_in.T))
    G_half = (vc_g * ev_g.clamp_min(1e-12).sqrt().unsqueeze(0)) @ vc_g.T  # [D, D]

    cov_x = (x_tr.double().T @ x_tr.double()) / float(int(x_tr.shape[0]))
    M = G_half @ cov_x @ G_half
    _, vc_m = torch.linalg.eigh(0.5 * (M + M.T))
    # Map top-rank joint-energy modes back to input space and orthonormalize
    V_raw = G_half @ vc_m[:, -rank:].flip(1)  # [D, rank]
    Q, _ = torch.linalg.qr(V_raw)
    return Q[:, :rank].T.float().contiguous()  # [rank, D]


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(61)
    B, C, D, N = 4, 16, 32, 10
    g_w = torch.randn(B, C, D, dtype=torch.bfloat16)
    u_w = torch.randn(B, C, D, dtype=torch.bfloat16)
    dn = torch.randn(B, D, C, dtype=torch.bfloat16)
    Ug, Vg = _top_r_factors(g_w, 8)
    Uu, Vu = _top_r_factors(u_w, 8)
    Ud, Vd = _top_r_factors(dn.transpose(1, 2), 8)
    chunks = [{"e0": 0, "e1": B, "g_full": g_w, "u_full": u_w, "dn_full": dn, "Ug": Ug, "Vg": Vg, "Uu": Uu, "Vu": Vu, "Ud": Ud, "Vd": Vd}]

    # Verify exact factorized SVD application matches explicit dense SVD truncation for rank=4!
    x = torch.randn(N, D)
    rw = torch.randn(B, D)
    y_fac = _eval_moe_from_svd_chunks(chunks, x, rw, rank_e=4, svd_target="all", routing_mode="soft", temp=0.75, mirror_cap=1.28)
    # Explicit reference
    def _trunc(W, r):
        out = []
        for b in range(W.shape[0]):
            U, S, Vh = torch.linalg.svd(W[b].float(), full_matrices=False)
            out.append(((U[:, :r] * S[:r].unsqueeze(0)) @ Vh[:r, :]).to(torch.bfloat16))
        return torch.stack(out, dim=0)
    gr = _trunc(g_w, 4)
    ur = _trunc(u_w, 4)
    dr = _trunc(dn.transpose(1, 2), 4).transpose(1, 2).contiguous()
    p = F.softmax(F.linear(x.float(), rw.float()) / 0.75, dim=-1)
    ga = F.linear(x.bfloat16(), gr.reshape(B * C, D)).float().view(N, B, C)
    ua = F.linear(x.bfloat16(), ur.reshape(B * C, D)).float().view(N, B, C)
    act = capped_silu(ga, 1.28) * ua * p.unsqueeze(-1)
    y_ref = torch.bmm(act.permute(1, 0, 2).bfloat16(), dr.transpose(1, 2)).float().sum(dim=0)
    rel_err = float((y_fac - y_ref).norm() / y_ref.norm().clamp_min(1e-6))
    # Verify exact no_dc (`F(0) == 0`) & unified basis orthonormality
    y_zero = _eval_moe_from_svd_chunks(chunks, torch.zeros(2, D), rw, rank_e=4, svd_target="all")
    V_u = compute_unified_expert_input_basis(chunks, x, rank=8)
    orth_err = float((V_u @ V_u.T - torch.eye(8)).abs().max().item())
    assert rel_err < 2e-2, f"Factorized SVD mismatch: {rel_err}"
    assert float(y_zero.abs().max()) == 0.0
    assert orth_err < 1e-5
    print(f"[iter12 SMOKE PASS — 0 SGD] Factorized SVD rel_err={rel_err:.4f} | no_dc=0.0 | unified_basis_orth={orth_err:.1e}!")


# ---------------------------------------------------------------------------
# 2. Main A100 Iteration-12 Experiment
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="/content/out/smooth_core")
    ap.add_argument("--j_lens_path", type=str, default="/content/out/jspace/j_lens_40L.safetensors")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = Qwen4JSpaceEngine(cache_dir=Path(args.cache_dir))
    R, D, dev = engine.R, engine.D, engine.device
    pad_id = engine.tokenizer.pad_token_id if engine.tokenizer.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    j_lens_p = Path(args.j_lens_path)
    j_sd = load_safetensors(str(j_lens_p), device="cpu") if j_lens_p.exists() else None
    print(f"[iter12] J-Space lens keys: {list(j_sd.keys()) if j_sd is not None else None}", flush=True)

    # Collect clean diverse corpus + m_in & a_out on L04, L12, L20, L28 + 40L RMS anchors!
    tr_seqs, va_seqs, ood_seqs, c_meta = build_clean_rich_3split_corpus(engine.tokenizer, engine.V, n_chat=240, n_py=240, n_prose=140, max_len=160)
    all_seqs = tr_seqs + va_seqs + ood_seqs
    n_tr_d, n_va_d = len(tr_seqs), len(va_seqs)
    B = len(all_seqs)
    T_max = max(len(s) for s in all_seqs)
    ids_all = torch.full((B, T_max), pad_id, dtype=torch.long)
    am_all = torch.zeros((B, T_max), dtype=torch.long)
    for i, s in enumerate(all_seqs):
        ids_all[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        am_all[i, : len(s)] = 1

    probe_L = [4, 12, 20, 28]
    skip_sink = 4
    p_x_tr: Dict[int, List[torch.Tensor]] = {L: [] for L in probe_L}
    p_a_tr: Dict[int, List[torch.Tensor]] = {L: [] for L in probe_L}
    p_x_va: Dict[int, List[torch.Tensor]] = {L: [] for L in probe_L}
    p_a_va: Dict[int, List[torch.Tensor]] = {L: [] for L in probe_L}
    p_x_od: Dict[int, List[torch.Tensor]] = {L: [] for L in probe_L}
    p_a_od: Dict[int, List[torch.Tensor]] = {L: [] for L in probe_L}

    cal_x_L: List[List[torch.Tensor]] = [[] for _ in range(R)]
    raw_sq = [0.0] * R
    tcnt = [0] * R

    for i0 in range(0, B, 16):
        i1 = min(i0 + 16, B)
        ids_b = ids_all[i0:i1].to(dev)
        am_b = am_all[i0:i1].to(dev)
        rec = list(range(R)) if i0 < 32 else probe_L
        out = engine.forward_with_editor(ids_b, attention_mask=am_b, record_layers=rec)
        for bi in range(i1 - i0):
            di = i0 + bi
            sl = int(am_all[di].sum().item())
            if sl <= skip_sink:
                continue
            for L in probe_L:
                xm = out["m_in"][L][bi, skip_sink:sl].float()
                ao = out["a_out"][L][bi, skip_sink:sl].float()
                if di < n_tr_d:
                    p_x_tr[L].append(xm)
                    p_a_tr[L].append(ao)
                elif di < n_tr_d + n_va_d:
                    p_x_va[L].append(xm)
                    p_a_va[L].append(ao)
                else:
                    p_x_od[L].append(xm)
                    p_a_od[L].append(ao)
        if i0 < 32:
            mm = am_all[i0:i1].clone()
            mm[:, :skip_sink] = 0
            vi = (mm.reshape(-1) == 1).nonzero(as_tuple=False).reshape(-1)
            if vi.numel() > 0:
                for L in range(R):
                    ym = out["moe_out"][L].reshape(-1, D)[vi].float()
                    raw_sq[L] += float(ym.pow(2).sum().item())
                    tcnt[L] += int(ym.numel())
                    cal_x_L[L].append(out["m_in"][L].reshape(-1, D)[vi].to(torch.bfloat16).cpu())
        del out, ids_b, am_b
    print(f"[iter12] Collected clean corpus & calibration anchors in {time.time()-t0:.1f}s!", flush=True)

    # -------------------------------------------------------------------------
    # PART 1: SINGLE-PASS LAYER-MAJOR 40-LAYER INSIDE-EXPERT SPECTRAL DE-SPIKING CURVE!
    # -------------------------------------------------------------------------
    print("\n=== PART 1: SINGLE-PASS 40-LAYER INSIDE-EXPERT SPECTRAL DE-SPIKING CURVE (9 Variants!) ===", flush=True)
    tp1 = time.time()
    probes = build_microscope_probes()
    p_toks = [engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp = len(p_toks)
    Tp = max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    last_pos = []
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        last_pos.append(len(s) - 1)
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)

    # (name, rank_e, svd_target, routing_mode)
    svd_specs = [
        ("SoftT0.75_ExpSVD_All_r64",  64, "all",  "soft"),
        ("SoftT0.75_ExpSVD_All_r32",  32, "all",  "soft"),
        ("SoftT0.75_ExpSVD_All_r16",  16, "all",  "soft"),
        ("SoftT0.75_ExpSVD_All_r8",    8, "all",  "soft"),
        ("SoftT0.75_ExpSVD_All_r4",    4, "all",  "soft"),
        ("SoftT0.75_ExpSVD_Down_r32", 32, "down", "soft"),
        ("SoftT0.75_ExpSVD_GU_r32",   32, "gu",   "soft"),
        ("Top8_ExpSVD_All_r32",       32, "all",  "top8"),
        ("Top8_ExpSVD_All_r16",       16, "all",  "top8"),
    ]
    h_init = engine.embed_tokens(ids_p).repeat(1, 1, engine.HC)
    h_vars: Dict[str, torch.Tensor] = {s[0]: h_init.clone() for s in svd_specs}
    scs_vars: Dict[str, List[float]] = {s[0]: [] for s in svd_specs}

    for L in range(R):
        layer = engine.layers[L]
        rw = layer.mlp.gate.weight
        chunks = _build_layer_svd_chunks(engine.moe_nf4[L], r_max=64, expert_chunk=64)
        xc = torch.cat(cal_x_L[L], dim=0)[:1024].to(dev)
        r_raw = math.sqrt(max(raw_sq[L] / max(tcnt[L], 1), 1e-12))

        for sname, re_k, stgt, rmode in svd_specs:
            # 1) Calibrate exact per-layer RMS scale on cached SVD chunks
            ys = _eval_moe_from_svd_chunks(chunks, xc, rw, rank_e=re_k, svd_target=stgt, routing_mode=rmode, temp=0.75, mirror_cap=1.28).float()
            r_sv = float(ys.pow(2).mean().sqrt().clamp_min(1e-6).item())
            sc_L = min(7.0, max(0.5, r_raw / r_sv))
            scs_vars[sname].append(sc_L)
            del ys

            # 2) Advance all 26 probes through layer L in ONE batch!
            h = h_vars[sname]
            if L == 1 and engine.ple_absorber is not None:
                h = h + engine.ple_absorber(ids_p, h, engine.embed_tokens.weight).to(engine.dtype)
            a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
            a_out = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
            m_flat = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)
            y_m = _eval_moe_from_svd_chunks(chunks, m_flat, rw, rank_e=re_k, svd_target=stgt, routing_mode=rmode, temp=0.75, mirror_cap=1.28).float() * sc_L
            m_out = (y_m + sh_o.float()).to(engine.dtype).view(Bp, Tp, D)
            h_vars[sname] = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

        del chunks, xc
        if (L + 1) % 10 == 0 or L == R - 1:
            print(f"  [Part 1 layer-major] L{L:02d}/39 done ({time.time()-tp1:.1f}s)", flush=True)

    p1_svd: Dict[str, Any] = {}
    best_svd_rank = 32
    best_svd_target = "all"
    best_svd_rmode = "soft"
    best_svd_comp = -999.0
    idx_ar = torch.arange(Bp, device=dev)
    lp_t = torch.tensor(last_pos, dtype=torch.long, device=dev)

    for sname, re_k, stgt, rmode in svd_specs:
        h_fin = engine.final_mixer(h_vars[sname])
        logits_last = F.linear(h_fin[idx_ar, lp_t], engine.lm_head_weight).float().cpu()
        ev = score_variant_logits(logits_last, probes, engine.tokenizer)
        ax = ev["summary"]
        reas_v = float(ax["overall_reasoning"]["top1_acc"])
        triv_v = float(ax["trivia_trap"]["top1_acc"])
        comp_v = reas_v + 0.3 * float(ax["overall_reasoning"]["mean_prob"]) - 0.6 * triv_v
        if rmode == "soft" and comp_v > best_svd_comp:
            best_svd_comp = comp_v
            best_svd_rank = re_k
            best_svd_target = stgt
            best_svd_rmode = rmode
        msc = sum(scs_vars[sname]) / R
        print(
            f"  [{sname:<26} (sc={msc:.2f})] "
            f"Ded={ax['deduction']['top1_acc']*100:3.0f}% CF={ax['counterfactual']['top1_acc']*100:3.0f}% "
            f"Code={ax['code_state']['top1_acc']*100:3.0f}% | REAS={reas_v*100:3.0f}% (p={ax['overall_reasoning']['mean_prob']:.2f}) | "
            f"Triv={triv_v*100:3.0f}% (p={ax['trivia_trap']['mean_prob']:.2f}, m={ax['trivia_trap']['mean_margin']:+.2f}) | "
            f"col={ax['overall_reasoning']['top1_collapse_rate']*100:2.0f}%",
            flush=True,
        )
        p1_svd[sname] = {"rank_e": re_k, "svd_target": stgt, "routing_mode": rmode, "mean_sc": round(msc, 2), "four_axis": ev}

    del h_vars, h_init, ids_p, am_p, pe_p, idx_p, conv_p, cal_x_L
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # PART 2: 8-WAY 1,000x PILLAR-2 BAKE-OFF ON L04, L12, L20, L28!
    # -------------------------------------------------------------------------
    print(f"\n=== PART 2: 8-WAY 1,000x PILLAR-2 BAKE-OFF ON L04, L12, L20, L28 (Raw T0.75 + Winning Inside-SVD {best_svd_target} r={best_svd_rank}!) ===", flush=True)
    p2_res: Dict[str, Any] = {}
    for L in probe_L:
        xtr = torch.cat(p_x_tr[L], dim=0).to(dev)
        atr = torch.cat(p_a_tr[L], dim=0).to(dev)
        xva = torch.cat(p_x_va[L], dim=0).to(dev)
        ava = torch.cat(p_a_va[L], dim=0).to(dev)
        xod = torch.cat(p_x_od[L], dim=0).to(dev)
        aod = torch.cat(p_a_od[L], dim=0).to(dev)
        rw = engine.layers[L].mlp.gate.weight.float().to(dev)
        moe = engine.moe_nf4[L]

        J_mlp_half = None
        if j_sd is not None and "J_mlp" in j_sd:
            Jm = j_sd["J_mlp"][L].double().to(dev)
            ev_jm, vc_jm = torch.linalg.eigh(0.5 * (Jm + Jm.T))
            J_mlp_half = (vc_jm * ev_jm.clamp_min(0.0).sqrt().unsqueeze(0) @ vc_jm.T).float()
            del Jm, ev_jm, vc_jm

        # Compute exact SVD chunks ONCE for this layer (used for both ExpSVD target + Unified 256-Expert Basis!)
        chunks_L = _build_layer_svd_chunks(moe, r_max=max(64, best_svd_rank), expert_chunk=64)
        V_unified128 = compute_unified_expert_input_basis(chunks_L, xtr, rank=128)
        zsc_uni128 = 1.0 / F.linear(xtr, V_unified128).pow(2).mean(dim=0).sqrt().clamp_min(1e-5)

        ytr_raw = eval_nf4_moe_smooth(moe, xtr.bfloat16(), rw, routing_mode="soft", temp=0.75, mirror_cap=1.28).float()
        yva_raw = eval_nf4_moe_smooth(moe, xva.bfloat16(), rw, routing_mode="soft", temp=0.75, mirror_cap=1.28).float()
        yod_raw = eval_nf4_moe_smooth(moe, xod.bfloat16(), rw, routing_mode="soft", temp=0.75, mirror_cap=1.28).float()

        ytr_sv = _eval_moe_from_svd_chunks(chunks_L, xtr.bfloat16(), rw, rank_e=best_svd_rank, svd_target=best_svd_target, routing_mode=best_svd_rmode, temp=0.75, mirror_cap=1.28).float()
        yva_sv = _eval_moe_from_svd_chunks(chunks_L, xva.bfloat16(), rw, rank_e=best_svd_rank, svd_target=best_svd_target, routing_mode=best_svd_rmode, temp=0.75, mirror_cap=1.28).float()
        yod_sv = _eval_moe_from_svd_chunks(chunks_L, xod.bfloat16(), rw, rank_e=best_svd_rank, svd_target=best_svd_target, routing_mode=best_svd_rmode, temp=0.75, mirror_cap=1.28).float()
        del chunks_L
        torch.cuda.empty_cache()

        K = 512
        c_x = (xtr.double().T @ xtr.double()) / float(int(xtr.shape[0]))
        _, vx = torch.linalg.eigh(0.5 * (c_x + c_x.T))
        V_x256 = vx[:, -256:].flip(1).T.float().contiguous()
        V_x128 = V_x256[:128].contiguous()
        del c_x, vx
        c_a = (atr.double().T @ atr.double()) / float(int(atr.shape[0]))
        _, va_e = torch.linalg.eigh(0.5 * (c_a + c_a.T))
        V_a64 = va_e[:, -64:].flip(1).T.float().contiguous()
        del c_a, va_e

        ti128, tj128 = torch.triu_indices(128, 128, device=dev)
        zsc128 = 1.0 / F.linear(xtr, V_x128).pow(2).mean(dim=0).sqrt().clamp_min(1e-5)
        zsc256 = 1.0 / F.linear(xtr, V_x256).pow(2).mean(dim=0).sqrt().clamp_min(1e-5)
        asc64 = 1.0 / F.linear(atr, V_a64).pow(2).mean(dim=0).sqrt().clamp_min(1e-5)

        l_rec: Dict[str, Any] = {}
        print(f"\n  ==================== LAYER L{L:02d} (N_tr={xtr.shape[0]:,}, N_ood={xod.shape[0]:,}) ====================", flush=True)

        for ttag, ytr, yva, yod in [
            ("Raw_SoftT0.75", ytr_raw, yva_raw, yod_raw),
            (f"ExpSVD_{best_svd_target}_r{best_svd_rank}", ytr_sv, yva_sv, yod_sv),
        ]:
            t_rec: Dict[str, Any] = {}
            w0_init, _ = solve_ridge_eigen_cv(xtr, ytr, xva, yva)
            rtr = ytr - F.linear(xtr, w0_init)
            rva = yva - F.linear(xva, w0_init)
            w0_o = F.linear(xod, w0_init)
            print(f"    [{ttag:<18} | W0_Linear (0.17B)] Euc_OOD={eval_field_metrics(yod, w0_o)['r2']:.4f} | J_OOD={eval_j_r2(yod, w0_o, J_mlp_half):.4f}", flush=True)

            c_r = (rtr.double().T @ rtr.double()) / float(int(xtr.shape[0]))
            _, vr = torch.linalg.eigh(0.5 * (c_r + c_r.T))
            u_euc = vr[:, -K:].flip(1).float().contiguous()
            del c_r, vr

            if J_mlp_half is not None:
                rtr_j = rtr @ J_mlp_half
                c_rj = (rtr_j.double().T @ rtr_j.double()) / float(int(xtr.shape[0]))
                _, vrj = torch.linalg.eigh(0.5 * (c_rj + c_rj.T))
                u_j, _ = torch.linalg.qr((J_mlp_half @ vrj[:, -K:].flip(1).float()).double())
                u_j = u_j[:, :K].float().contiguous()
                del rtr_j, c_rj, vrj
            else:
                u_j = u_euc

            def _run_op(oname: str, cb: str, fn, P: int, u_b: torch.Tensor, add_wa: bool = False):
                ta = time.time()
                if add_wa:
                    xa_tr, xa_va, xa_od = torch.cat([xtr, atr], -1), torch.cat([xva, ava], -1), torch.cat([xod, aod], -1)
                    wxa, _ = solve_ridge_eigen_cv(xa_tr, ytr, xa_va, yva)
                    rtr_l, rva_l = (ytr - F.linear(xa_tr, wxa)) @ u_b, (yva - F.linear(xa_va, wxa)) @ u_b
                else:
                    rtr_l, rva_l = rtr @ u_b, rva @ u_b
                p_tr, p_va, p_od, df = solve_feat_ridge_clean(fn, P, xtr, atr, rtr_l, xva, ava, rva_l, xod, aod)
                nl_tr, nl_va, nl_od = p_tr @ u_b.T, p_va @ u_b.T, p_od @ u_b.T
                if add_wa:
                    wxa_s, _ = solve_ridge_eigen_cv(xa_tr, ytr - nl_tr, xa_va, yva - nl_va)
                    pva_f, pod_f = F.linear(xa_va, wxa_s) + nl_va, F.linear(xa_od, wxa_s) + nl_od
                    del xa_tr, xa_va, xa_od
                else:
                    w0_s, _ = solve_ridge_eigen_cv(xtr, ytr - nl_tr, xva, yva - nl_va)
                    pva_f, pod_f = F.linear(xva, w0_s) + nl_va, F.linear(xod, w0_s) + nl_od
                e_o = eval_field_metrics(yod, pod_f)["r2"]
                s_o = eval_field_metrics(yod @ u_b, pod_f @ u_b)["r2"]
                j_o = eval_j_r2(yod, pod_f, J_mlp_half)
                t_rec[oname] = {"core_B": cb, "df": df, "euc_ood": e_o, "sub_ood": s_o, "j_ood": j_o}
                print(f"    [{ttag:<18} | {oname:<24} ({cb}, {time.time()-ta:4.1f}s)] Euc={e_o:.4f} (sub={s_o:.4f}) | J_OOD={j_o:.4f}", flush=True)
                return nl_tr, nl_va, nl_od, pva_f, pod_f

            def _f_a0(xb, ab):
                z = F.linear(xb, V_x128) * zsc128.unsqueeze(0)
                return z[:, ti128] * z[:, tj128]
            nl0_tr, nl0_va, nl0_od, _, _ = _run_op("A0_Poly128", "0.36B", _f_a0, int(ti128.numel()), u_euc)

            if ttag == "Raw_SoftT0.75":
                _run_op("A1_Poly128_Jmlp", "0.36B", _f_a0, int(ti128.numel()), u_j)

                def _f_a7(xb, ab):
                    z = F.linear(xb, V_unified128) * zsc_uni128.unsqueeze(0)
                    return z[:, ti128] * z[:, tj128]
                _run_op("A7_UnifiedExpBasis_P128", "0.36B", _f_a7, int(ti128.numel()), u_euc)

                ti96, tj96 = torch.triu_indices(96, 96, device=dev)
                V_x96, zsc96 = V_x128[:96], zsc128[:96]
                def _f_a2(xb, ab):
                    zx = F.linear(xb, V_x96) * zsc96.unsqueeze(0)
                    za = F.linear(ab, V_a64) * asc64.unsqueeze(0)
                    return torch.cat([zx[:, ti96] * zx[:, tj96], (za.unsqueeze(2) * zx[:, :64].unsqueeze(1)).reshape(int(xb.shape[0]), 4096)], dim=-1)
                _run_op("A2_AttnCross_Poly", "0.62B", _f_a2, int(ti96.numel()) + 4096, u_euc, add_wa=True)

            # A3: 2-Stage Expanded Poly256 (0..127 + 0..63 x 128..255 = 16,448 monomials!)
            ta = time.time()
            def _f_s2(xb, ab):
                z = F.linear(xb, V_x256) * zsc256.unsqueeze(0)
                return (z[:, :64].unsqueeze(2) * z[:, 128:256].unsqueeze(1)).reshape(int(xb.shape[0]), 8192)
            p2_tr, p2_va, p2_od, _ = solve_feat_ridge_clean(_f_s2, 8192, xtr, atr, (rtr - nl0_tr) @ u_euc, xva, ava, (rva - nl0_va) @ u_euc, xod, aod)
            nl256_tr, nl256_va, nl256_od = nl0_tr + p2_tr @ u_euc.T, nl0_va + p2_va @ u_euc.T, nl0_od + p2_od @ u_euc.T
            w0_256, _ = solve_ridge_eigen_cv(xtr, ytr - nl256_tr, xva, yva - nl256_va)
            pod_256 = F.linear(xod, w0_256) + nl256_od
            t_rec["A3_Expanded_Poly256"] = {"core_B": "0.64B", "euc_ood": eval_field_metrics(yod, pod_256)["r2"], "sub_ood": eval_field_metrics(yod @ u_euc, pod_256 @ u_euc)["r2"], "j_ood": eval_j_r2(yod, pod_256, J_mlp_half)}
            print(f"    [{ttag:<18} | {'A3_Expanded_Poly256':<24} (0.64B, {time.time()-ta:4.1f}s)] Euc={t_rec['A3_Expanded_Poly256']['euc_ood']:.4f} (sub={t_rec['A3_Expanded_Poly256']['sub_ood']:.4f}) | J_OOD={t_rec['A3_Expanded_Poly256']['j_ood']:.4f}", flush=True)

            # A5: DEPTH-2 COMPOSED SMOOTH FIELD (`y1 = Poly128(x)` -> `y2 = Poly2([x_64, y1_u_64])` -> DEGREE-4 `0` SGD!)
            ta = time.time()
            u64 = u_euc[:, :64]
            y1_tr_64 = nl0_tr @ u64
            y1_va_64 = nl0_va @ u64
            y1_od_64 = nl0_od @ u64
            y1_sc = 1.0 / y1_tr_64.pow(2).mean(dim=0).sqrt().clamp_min(1e-5)
            ti_d2, tj_d2 = torch.triu_indices(128, 128, device=dev)
            z1_tr = torch.cat([F.linear(xtr, V_x128[:64]) * zsc128[:64].unsqueeze(0), y1_tr_64 * y1_sc.unsqueeze(0)], dim=-1)
            z1_va = torch.cat([F.linear(xva, V_x128[:64]) * zsc128[:64].unsqueeze(0), y1_va_64 * y1_sc.unsqueeze(0)], dim=-1)
            z1_od = torch.cat([F.linear(xod, V_x128[:64]) * zsc128[:64].unsqueeze(0), y1_od_64 * y1_sc.unsqueeze(0)], dim=-1)
            def _f_d2(xb, zb):
                return zb[:, ti_d2] * zb[:, tj_d2]
            pd2_tr, pd2_va, pd2_od, _ = solve_feat_ridge_clean(_f_d2, int(ti_d2.numel()), xtr, z1_tr, (rtr - nl0_tr) @ u_euc, xva, z1_va, (rva - nl0_va) @ u_euc, xod, z1_od)
            nld2_tr, nld2_va, nld2_od = nl0_tr + pd2_tr @ u_euc.T, nl0_va + pd2_va @ u_euc.T, nl0_od + pd2_od @ u_euc.T
            w0_d2, _ = solve_ridge_eigen_cv(xtr, ytr - nld2_tr, xva, yva - nld2_va)
            pod_d2 = F.linear(xod, w0_d2) + nld2_od
            t_rec["A5_Depth2_Deg4_Field"] = {"core_B": "0.64B", "euc_ood": eval_field_metrics(yod, pod_d2)["r2"], "sub_ood": eval_field_metrics(yod @ u_euc, pod_d2 @ u_euc)["r2"], "j_ood": eval_j_r2(yod, pod_d2, J_mlp_half)}
            print(f"    [{ttag:<18} | {'A5_Depth2_Deg4_Field':<24} (0.64B, {time.time()-ta:4.1f}s)] Euc={t_rec['A5_Depth2_Deg4_Field']['euc_ood']:.4f} (sub={t_rec['A5_Depth2_Deg4_Field']['sub_ood']:.4f}) | J_OOD={t_rec['A5_Depth2_Deg4_Field']['j_ood']:.4f}", flush=True)
            del nl256_tr, nl256_va, nl256_od, p2_tr, p2_va, p2_od, nld2_tr, nld2_va, nld2_od, pd2_tr, pd2_va, pd2_od, z1_tr, z1_va, z1_od

            if ttag == "Raw_SoftT0.75":
                # A4: Algebraic Hybrid `Poly128 + GatedBilinear(Q=16, r_in=512)` (`0.68B`)
                ta = time.time()
                op_gb, _ = fit_gated_bilinear_layer_zero_sgd(
                    xtr, ytr - nl0_tr, xva, yva - nl0_va, rw,
                    q_silu_per_stage=4, c_route_per_stage=4, n_stages=2, r_in=512, k_out=K,
                    mirror_cap=1.28, chart_temp=0.75, n_gn_steps=2, n_backfit_passes=1, seed=1200 + L,
                )
                pod_a4 = nl0_od + op_gb(xod.bfloat16(), xod.bfloat16(), F.linear(xod, rw).bfloat16()).float()
                del op_gb
                t_rec["A4_Poly128_Plus_GB16"] = {"core_B": "0.68B", "euc_ood": eval_field_metrics(yod, pod_a4)["r2"], "sub_ood": eval_field_metrics(yod @ u_euc, pod_a4 @ u_euc)["r2"], "j_ood": eval_j_r2(yod, pod_a4, J_mlp_half)}
                print(f"    [{ttag:<18} | {'A4_Poly128_Plus_GB16':<24} (0.68B, {time.time()-ta:4.1f}s)] Euc={t_rec['A4_Poly128_Plus_GB16']['euc_ood']:.4f} (sub={t_rec['A4_Poly128_Plus_GB16']['sub_ood']:.4f}) | J_OOD={t_rec['A4_Poly128_Plus_GB16']['j_ood']:.4f}", flush=True)

                # A6: Zero-Token Analytical Weight-Hessian Quadratic (`0` token overfit!)
                ta = time.time()
                pm = F.softmax(F.linear(xtr[:4096], rw) / 0.75, dim=-1).mean(dim=0)
                _, pod_a6, st_a6 = eval_analytical_weight_hessian_quadratic(moe, pm, u_euc, xtr, ytr, xva, yva, xod)
                t_rec["A6_WeightHessian_0Tok"] = {**st_a6, "euc_ood": eval_field_metrics(yod, pod_a6)["r2"], "j_ood": eval_j_r2(yod, pod_a6, J_mlp_half)}
                print(f"    [{ttag:<18} | {'A6_WeightHessian_0Tok':<24} (0-tok, {time.time()-ta:4.1f}s, a={st_a6['alpha_hessian']})] Euc={t_rec['A6_WeightHessian_0Tok']['euc_ood']:.4f} | J_OOD={t_rec['A6_WeightHessian_0Tok']['j_ood']:.4f}", flush=True)

            l_rec[ttag] = t_rec
            del rtr, rva, nl0_tr, nl0_va, nl0_od
            torch.cuda.empty_cache()

        p2_res[f"L{L:02d}"] = l_rec
        del xtr, atr, xva, ava, xod, aod, ytr_raw, yva_raw, yod_raw, ytr_sv, yva_sv, yod_sv, J_mlp_half
        p_x_tr[L] = p_a_tr[L] = p_x_va[L] = p_a_va[L] = p_x_od[L] = p_a_od[L] = []
        torch.cuda.empty_cache()

    out_json = out_dir / "iter12_inside_expert_despike_and_depth2.json"
    _atomic_json_save(
        {
            "phase": "iter12_inside_expert_despike_and_depth2_unified_field",
            "training_steps": 0,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "corpus_meta": c_meta,
            "part1_inside_expert_svd_40L": p1_svd,
            "best_svd_rank": best_svd_rank,
            "best_svd_target": best_svd_target,
            "part2_algebraic_and_depth2": p2_res,
        },
        out_json,
    )
    print(f"\n[iter12] COMPLETE in {(time.time()-t0)/60.0:.2f} min -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
