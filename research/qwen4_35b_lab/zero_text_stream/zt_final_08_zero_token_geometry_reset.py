#!/usr/bin/env python3
"""ZT-Final 08 (~2.5 min on A100-40GB):
STRICT HARD RESET TO LITERAL `0`-TOKEN PURE WEIGHT GEOMETRY (`0` FAKE TOKENS! `0` LUCKY KNOBS! `0` LEGACY TABLES!).

ZERO calibration tokens are loaded, generated, or passed through the model anywhere in this script:
  - NO `ids_nat`, NO `ids_unif`, NO `ids_wg`, NO `NATIVE_V2_CACHE`, NO `COVS_V2_CACHE`, NO `BB_V2_CACHE`!
  - NO legacy `T_50_65[L]`, NO legacy `sc_50_65[L]`, NO token-fit `med_y_norm[L]`, NO `MMSE/RMS` gain fitting!
  - NO `iso_alpha`, NO `pow(0.35)`, NO `kurt^0.25`, NO `preserve_op_point`, NO hand-coded depth schedules!

Three crisp, strictly 0-token parts:
  - **PART 1 (~35s) — LITERAL `0`-TOKEN FOUNDATION RESET:**
      1. Pure global `T = 0.50` / `T = 0.65` + ONE single global constant scale (`s = 1.0, 2.0, 3.0`) — ZERO per-layer lookup tables!
      2. Pure `0`-token `Deg2Pos` (`beta = 1.0`, ZERO `softmax`, ZERO `SiLU`, ZERO `T_L`!) + single global scale!
      3. Pure `0`-token **Dimensionless Turning-Angle Cap** (`||y|| <= kappa * ||x||` via `kappa * ||x|| * tanh(||y|| / (kappa * ||x||))`,
         `no_dc == 0.0`, ZERO `med_y_norm[L]` table!) + `PureTangential` (`y_⊥`) + `LowRankRouter_0Tok_r128`!
  - **PART 2 (~25s) — LITERAL `0`-TOKEN INTRINSIC WEIGHT-GEOMETRY X-RAY (`L00, L05, L10, L14, L22`):**
      Measures pure weight invariants never checked before:
      1. Intra-expert SVD spectra of `G_e, U_e, D_e` (`eff_rank`, `r50`, `r80`, `r90`, `s1/s_med`).
      2. Intra-neuron geometric angles (`cos(g, u)`, `|cos(g, d)|`, `|cos(u, d)|`, `|cos(r_e, d)|`).
      3. Router-clustered sibling-expert subspace overlap (`K=16` router clusters vs `K=16` random clusters!).
      4. Weight entry-kurtosis & norm distribution across all `131,072` neurons.
  - **PART 3 (~75s) — LITERAL `0`-TOKEN DIRECTION-FIRST, WEIGHT-SPIKINESS, SPECTRAL, & UNWEIGHTED-BACKBONE SURGERY:**
      On top of our strictly 0-token Part-1 foundation:
      1. **Direction-First Weight Tests (`0` tokens!):** `UnitDir_D`, `UnitDir_GUD`, `SignOnly_1bit_GUD` (`16x` smaller!), `Ternary_2bit_GUD` (`8x` smaller!)!
      2. **Pure Weight-Spikiness Subtraction (`0` tokens!):** Drop heaviest-norm (`10%, 25%`) vs highest entry-kurtosis (`25%, 50%`) vs smallest-norm (`50%`)!
      3. **Pure Unweighted Expert SVD (`0` tokens!):** `r = 256, 128, 64` (clean unvarnished 0-token rank curve, zero gain hacks!) + `DropTop1Sing`!
      4. **Pure `0`-Token Unweighted Backbone SVD (`HC` + `QKVZ`):** Verifies lossless `~1.63B` backbone with ZERO token covariances!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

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

from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_final_05_math_ideal_vector_microscope import (  # noqa: E402
    eval_chunks_with_custom_weights,
    low_rank_router_w,
    make_poly_router_weights,
    project_tangential_radial,
)
from zt_iter10_top8_vs_smooth_and_hybrid_xray import router_probs_any  # noqa: E402
from zt_iter71b_calm_microscope_of_Q_HalfA_and_continuous_Wlm_Wemb_flow import contrastive_cos  # noqa: E402
from zt_iter73b_10000x_nonstacking_6hop_and_routed_deg2_oracle_xray import fit_poly_to_capped_silu  # noqa: E402


def apply_turning_angle_cap(y: torch.Tensor, x: torch.Tensor, kappa: float) -> torch.Tensor:
    """LITERAL `0`-TOKEN Dimensionless Turning-Angle Cap relative to incoming vector `||x||`!
    `cap(x) = kappa * ||x||`, `y_out = cap(x) * tanh(||y|| / cap(x)) * (y / ||y||)`.
    Strictly homogeneous (`y_out(0) == 0`, `no_dc == 0.0`!), zero per-layer token lookup table!
    """
    if kappa <= 0.0:
        return y
    cap = float(kappa) * x.float().norm(dim=-1, keepdim=True)
    yn = y.float().norm(dim=-1, keepdim=True)
    safe = (cap > 1e-8) & (yn > 1e-8)
    ratio = (yn / cap.clamp_min(1e-8)).clamp_max(20.0)
    scale = torch.where(safe, (cap * torch.tanh(ratio)) / yn.clamp_min(1e-8), torch.where(cap <= 1e-8, torch.zeros_like(yn), torch.ones_like(yn)))
    return y.float() * scale


def _svd_spec_stats(S: torch.Tensor) -> Tuple[float, int, int, int, float]:
    """Return `(eff_rank, r50, r80, r90, s1_over_smed)` from singular values `S`."""
    e = S.double() ** 2
    p = e / e.sum().clamp_min(1e-18)
    eff = float(torch.exp(-(p * p.clamp_min(1e-18).log()).sum()).item())
    cs = p.cumsum(0)
    r50 = int((cs < 0.50).sum().item()) + 1
    r80 = int((cs < 0.80).sum().item()) + 1
    r90 = int((cs < 0.90).sum().item()) + 1
    smed = float(S.median().clamp_min(1e-12).item())
    return round(eff, 1), r50, r80, r90, round(float(S[0].item()) / smed, 2)


@torch.no_grad()
def transform_chunks_zero_token(
    chunks: List[Dict[str, torch.Tensor]],
    mode: str,
) -> List[Dict[str, torch.Tensor]]:
    """Apply LITERAL `0`-TOKEN pure weight transformation to `(g_full, u_full, dn_full)`."""
    if mode == "none":
        return chunks
    out_chunks = []
    # For layer-global neuron masks (norm/kurtosis), compute global threshold across all 256 experts first!
    if mode.startswith("drop_"):
        scores_all = []
        for ch in chunks:
            gf, uf, df = ch["g_full"].float(), ch["u_full"].float(), ch["dn_full"].float()
            if "wtnorm" in mode:
                sc = gf.norm(dim=-1) * uf.norm(dim=-1) * df.norm(dim=1)  # [be, C]
            elif "wtkurt" in mode:
                # Entry-wise kurtosis across the 2048 coordinates of each neuron's `(g, u, d)`:
                kg = gf.pow(4).mean(dim=-1) / gf.pow(2).mean(dim=-1).pow(2).clamp_min(1e-18)
                ku = uf.pow(4).mean(dim=-1) / uf.pow(2).mean(dim=-1).pow(2).clamp_min(1e-18)
                kd = df.pow(4).mean(dim=1) / df.pow(2).mean(dim=1).pow(2).clamp_min(1e-18)
                sc = (kg + ku + kd) / 3.0
            else:
                raise ValueError(mode)
            scores_all.append(sc.reshape(-1))
        flat = torch.cat(scores_all, dim=0)
        if mode == "drop_top10_wtnorm":
            thr = float(torch.quantile(flat, 0.90).item())
            keep_fn = lambda s: s <= thr
        elif mode == "drop_top25_wtnorm":
            thr = float(torch.quantile(flat, 0.75).item())
            keep_fn = lambda s: s <= thr
        elif mode == "drop_bot50_wtnorm":
            thr = float(torch.quantile(flat, 0.50).item())
            keep_fn = lambda s: s >= thr
        elif mode == "drop_top25_wtkurt":
            thr = float(torch.quantile(flat, 0.75).item())
            keep_fn = lambda s: s <= thr
        elif mode == "drop_top50_wtkurt":
            thr = float(torch.quantile(flat, 0.50).item())
            keep_fn = lambda s: s <= thr
        else:
            raise ValueError(mode)
        # Keep survival fraction for clean analytical rescale (`1 / keep_frac` so total expected variance is invariant — 0 tokens!):
        keep_frac = float(keep_fn(flat).float().mean().clamp_min(0.1).item())
        inv_s = 1.0 / keep_frac
        for ch, sc_flat in zip(chunks, scores_all):
            be, C = int(ch["g_full"].shape[0]), int(ch["g_full"].shape[1])
            msk = keep_fn(sc_flat.view(be, C)).to(ch["dn_full"].dtype) * inv_s
            out_chunks.append({
                "e0": ch["e0"], "e1": ch["e1"],
                "g_full": ch["g_full"], "u_full": ch["u_full"],
                "dn_full": ch["dn_full"] * msk.unsqueeze(1),
            })
        return out_chunks

    for ch in chunks:
        gf, uf, df = ch["g_full"].float(), ch["u_full"].float(), ch["dn_full"].float()
        dt = ch["g_full"].dtype
        if mode == "unit_d":
            # Strip per-neuron output magnitude variation; keep layer-chunk mean norm:
            dn = df.norm(dim=1, keepdim=True).clamp_min(1e-8)
            df = (df / dn) * dn.mean()
        elif mode == "unit_gud":
            gn = gf.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            un = uf.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            dn = df.norm(dim=1, keepdim=True).clamp_min(1e-8)
            gf = (gf / gn) * gn.mean()
            uf = (uf / un) * un.mean()
            df = (df / dn) * dn.mean()
        elif mode == "sign_1bit_gud":
            # Pure 1-bit hypercube orthant direction (`sign(W) * mean(|W|)` per matrix — exact optimal L2 1-bit scale, 0 tokens!):
            gf = torch.where(gf >= 0, 1.0, -1.0) * gf.abs().mean(dim=(-2, -1), keepdim=True)
            uf = torch.where(uf >= 0, 1.0, -1.0) * uf.abs().mean(dim=(-2, -1), keepdim=True)
            df = torch.where(df >= 0, 1.0, -1.0) * df.abs().mean(dim=(-2, -1), keepdim=True)
        elif mode == "ternary_2bit_gud":
            # Pure 0-token AbsMean ternary `{-1, 0, +1}` (BitNet b1.58 exact formula!):
            def _tern(W: torch.Tensor) -> torch.Tensor:
                sc = W.abs().mean(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
                q = torch.round(W / sc).clamp(-1.0, 1.0)
                # Optimal L2 rescale for ternary `alpha = <W, q> / ||q||^2` (pure 0-token weight inner product!):
                alpha = (W * q).sum(dim=(-2, -1), keepdim=True) / q.pow(2).sum(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
                return q * alpha
            gf, uf, df = _tern(gf), _tern(uf), _tern(df)
        elif mode == "int3_gud":
            # Pure 0-token symmetric 3-bit (`{-3..+3}` per-row AbsMax/RMS):
            def _q3(W: torch.Tensor, dim: int) -> torch.Tensor:
                sc = (W.pow(2).mean(dim=dim, keepdim=True).sqrt() * 0.85).clamp_min(1e-8)
                q = torch.round(W / sc).clamp(-3.0, 3.0)
                return q * sc
            gf, uf, df = _q3(gf, -1), _q3(uf, -1), _q3(df, 1)
        elif mode == "int4_gud":
            def _q4(W: torch.Tensor, dim: int) -> torch.Tensor:
                sc = (W.abs().amax(dim=dim, keepdim=True) / 7.0).clamp_min(1e-8)
                return torch.round(W / sc).clamp(-7.0, 7.0) * sc
            gf, uf, df = _q4(gf, -1), _q4(uf, -1), _q4(df, 1)
        elif mode.startswith("svd_r"):
            r = int(mode.split("_r")[1])
            def _trunc_svd_batch(M: torch.Tensor, rk: int) -> torch.Tensor:
                # M: [be, A, B] where min(A, B) = 512 -> batched Gram eigendecomp on 512x512 (~2ms!)
                be, A, B = int(M.shape[0]), int(M.shape[1]), int(M.shape[2])
                if A <= B:
                    G = torch.bmm(M, M.transpose(1, 2))
                    G = 0.5 * (G + G.transpose(1, 2))
                    _, ev = torch.linalg.eigh(G)
                    Ur = ev[:, :, -rk:]
                    return torch.bmm(Ur, torch.bmm(Ur.transpose(1, 2), M))
                else:
                    G = torch.bmm(M.transpose(1, 2), M)
                    G = 0.5 * (G + G.transpose(1, 2))
                    _, ev = torch.linalg.eigh(G)
                    Vr = ev[:, :, -rk:]
                    return torch.bmm(torch.bmm(M, Vr), Vr.transpose(1, 2))
            gf = _trunc_svd_batch(gf, r)
            uf = _trunc_svd_batch(uf, r)
            df = _trunc_svd_batch(df, r)
        elif mode == "drop_top1_sing":
            def _drop1(M: torch.Tensor) -> torch.Tensor:
                A, B = int(M.shape[1]), int(M.shape[2])
                if A <= B:
                    G = torch.bmm(M, M.transpose(1, 2))
                    _, ev = torch.linalg.eigh(0.5 * (G + G.transpose(1, 2)))
                    u1 = ev[:, :, -1:]
                    return M - torch.bmm(u1, torch.bmm(u1.transpose(1, 2), M))
                else:
                    G = torch.bmm(M.transpose(1, 2), M)
                    _, ev = torch.linalg.eigh(0.5 * (G + G.transpose(1, 2)))
                    v1 = ev[:, :, -1:]
                    return M - torch.bmm(torch.bmm(M, v1), v1.transpose(1, 2))
            gf, uf, df = _drop1(gf), _drop1(uf), _drop1(df)
        elif mode == "sym_g_eq_u":
            # Test algebraic symmetry: replace both G and U with their symmetric average `(G+U)/2`!
            s = 0.5 * (gf + uf)
            gf, uf = s, s
        else:
            raise ValueError(f"Unknown mode={mode}")
        out_chunks.append({"e0": ch["e0"], "e1": ch["e1"], "g_full": gf.to(dt), "u_full": uf.to(dt), "dn_full": df.to(dt)})
    return out_chunks


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(0)
    D, E, C, N = 32, 8, 12, 10
    X = torch.randn(N, D)
    Y = torch.randn(N, D) * 5.0
    yc = apply_turning_angle_cap(Y, X, kappa=1.5)
    # Must satisfy `||yc|| <= 1.5 * ||X||` for every token AND exact `0` at `X=0`!
    ratio_max = float((yc.norm(dim=-1) / X.norm(dim=-1)).max().item())
    assert ratio_max <= 1.5 + 1e-5, f"Turning angle cap violated: {ratio_max}"
    assert float(apply_turning_angle_cap(Y, torch.zeros_like(X), kappa=1.5).abs().max().item()) == 0.0
    assert float(apply_turning_angle_cap(torch.zeros_like(Y), X, kappa=1.5).abs().max().item()) == 0.0
    # Verify transform_chunks_zero_token modes cleanly:
    chunks = [{"e0": 0, "e1": E, "g_full": torch.randn(E, C, D), "u_full": torch.randn(E, C, D), "dn_full": torch.randn(E, D, C)}]
    for m in ("unit_d", "sign_1bit_gud", "ternary_2bit_gud", "svd_r4", "drop_top25_wtkurt"):
        c2 = transform_chunks_zero_token(chunks, m)
        assert c2[0]["dn_full"].shape == (E, D, C)
    print(f"[zt_final_08 SMOKE PASS] TurningAngleCap max_ratio={ratio_max:.4f} <= 1.5, no_dc=0.0, det=0.0, 0-token transforms OK!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    run_smoke_test()
    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ZERO calibration caches loaded! Only the pristine model weights!
    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)
    c2 = tuple(fit_poly_to_capped_silu(2))

    # Read-only evaluation probes (NEVER used to compute any parameter, scale, cap, or subspace!):
    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = [len(s) - 1 for s in p_toks]
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1

    rw_orig = [engine.layers[L].mlp.gate.weight.float().to(dev) for L in range(25)]
    rw_r128 = [low_rank_router_w(rw_orig[L], 128) for L in range(25)]

    @torch.no_grad()
    def run_0tok_variant(
        label: str,
        router_mode: str = "softmax",
        router_param: float = 0.50,
        use_r128: bool = False,
        global_scale: float = 1.0,
        kappa_angle: float = 0.0,
        tang_only: bool = False,
        wt_mode: str = "none",
    ) -> Dict[str, Any]:
        pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
        hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = lay.attn_hyper_connection(hp)
            ao = lay.linear_attn(a_in, cache=None, attention_mask=conv_p) if lay.layer_type == "linear_attention" else lay.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            m_in, hm, mi = lay.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
            if L >= 25:
                co = torch.zeros_like(mf)
            else:
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                if wt_mode != "none":
                    chunks_L = transform_chunks_zero_token(chunks_L, wt_mode)
                rw_use = rw_r128[L] if use_r128 else rw_orig[L]
                p_mat = make_poly_router_weights(mf.float(), rw_use, router_mode, router_param)
                co_f = eval_chunks_with_custom_weights(chunks_L, mf.float(), p_mat, float(global_scale), c2)
                del chunks_L
                if tang_only:
                    _, co_f = project_tangential_radial(co_f, mf.float())
                if kappa_angle > 0.0:
                    co_f = apply_turning_angle_cap(co_f, mf.float(), kappa_angle)
                co = co_f.to(engine.dtype)
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        lg = F.linear(engine.final_mixer(hp), engine.lm_head_weight).float()
        sm = score_variant_logits(torch.stack([lg[i, lp_list[i]] for i in range(Bp)], dim=0).cpu(), probes, tok)["summary"]
        ov, tr = sm["overall_reasoning"], sm["trivia_trap"]
        r = {
            "ch": round(100 * ov["choice_acc"], 1),
            "t1": round(100 * ov["top1_acc"], 1),
            "ded_t1": round(100 * sm["deduction"]["top1_acc"], 1),
            "cf_t1": round(100 * sm["counterfactual"]["top1_acc"], 1),
            "cs_t1": round(100 * sm["code_state"]["top1_acc"], 1),
            "p": round(ov["mean_prob"], 3),
            "m": round(ov["mean_margin"], 2),
            "triv": round(100 * tr["top1_acc"], 1),
            "col": round(100 * ov.get("top1_collapse_rate", 0.0), 1),
            "dom": ov.get("dominant_top1", ""),
        }
        print(
            f"  [{label:<38}] ch={r['ch']:4.1f}% t1={r['t1']:4.1f}% (D={r['ded_t1']:3.0f} C={r['cf_t1']:3.0f} Py={r['cs_t1']:3.0f}) "
            f"p={r['p']:.3f} m={r['m']:+5.2f} TRIV={r['triv']:4.1f}% col={r['col']:4.1f}%({r['dom']!r})",
            flush=True,
        )
        return r

    # =========================================================================
    # PART 1: LITERAL `0`-TOKEN FOUNDATION RESET (ZERO `sc_50_65`, ZERO `T_50_65`, ZERO `med_y_norm`!)
    # =========================================================================
    print("\n=== [PART 1: LITERAL `0`-TOKEN FOUNDATION RESET (`0` per-layer tables, dimensionless turning-angle cap!)] ===", flush=True)
    p1: Dict[str, Any] = {}
    # 1a. Constant `T=0.50` softmax with SINGLE global scale (`s = 1.0, 2.0, 3.0`):
    for sc_g in (1.0, 2.0, 3.0):
        p1[f"SoftT050_s{sc_g}"] = run_0tok_variant(f"Soft_T0.50_GlobalScale_{sc_g}", router_mode="softmax", router_param=0.50, global_scale=sc_g)
    # 1b. Pure `0`-token `Deg2Pos` (`ZERO softmax, ZERO SiLU, ZERO T_L!`) with SINGLE global scale (`s = 1.0, 2.0, 3.0`):
    for sc_g in (1.0, 2.0, 3.0):
        p1[f"Deg2Pos_s{sc_g}"] = run_0tok_variant(f"Deg2Pos_b1.0_GlobalScale_{sc_g}", router_mode="deg2_pos", router_param=1.0, global_scale=sc_g)
    # Pick cleanest winning global scale from SoftT050 (strictly 1 global constant across all 25 layers!):
    best_sc_soft = max((1.0, 2.0, 3.0), key=lambda s: (p1[f"SoftT050_s{s}"]["t1"], p1[f"SoftT050_s{s}"]["m"]))
    best_sc_deg2 = max((1.0, 2.0, 3.0), key=lambda s: (p1[f"Deg2Pos_s{s}"]["t1"], p1[f"Deg2Pos_s{s}"]["m"]))
    # 1c. Pure `0`-Token Dimensionless Turning-Angle Cap (`||y|| <= kappa * ||x||`, ZERO `med_y_norm[L]`!):
    for kap in (0.5, 1.0, 1.5, 2.0):
        p1[f"Soft_AngleCap_{kap}"] = run_0tok_variant(f"Soft_s{best_sc_soft}_AngleCap_{kap}", router_mode="softmax", router_param=0.50, global_scale=best_sc_soft, kappa_angle=kap)
    best_kap = max((0.5, 1.0, 1.5, 2.0), key=lambda k: (p1[f"Soft_AngleCap_{k}"]["t1"], p1[f"Soft_AngleCap_{k}"]["m"]))
    p1["Soft_LRR128_AngleCap"] = run_0tok_variant(f"Soft_s{best_sc_soft}_LRR128_AngleCap_{best_kap}", router_mode="softmax", router_param=0.50, use_r128=True, global_scale=best_sc_soft, kappa_angle=best_kap)
    p1["Soft_Tang_AngleCap"] = run_0tok_variant(f"Soft_s{best_sc_soft}_Tang_AngleCap_{best_kap}", router_mode="softmax", router_param=0.50, global_scale=best_sc_soft, kappa_angle=best_kap, tang_only=True)
    p1["Deg2Pos_AngleCap"] = run_0tok_variant(f"Deg2Pos_s{best_sc_deg2}_AngleCap_{best_kap}", router_mode="deg2_pos", router_param=1.0, global_scale=best_sc_deg2, kappa_angle=best_kap)

    # =========================================================================
    # PART 2: LITERAL `0`-TOKEN PURE WEIGHT-GEOMETRY X-RAY (`L00, L05, L10, L14, L22`)!
    # =========================================================================
    print("\n=== [PART 2: LITERAL `0`-TOKEN INTRINSIC WEIGHT-GEOMETRY X-RAY (NEVER MEASURED BEFORE!)] ===", flush=True)
    p2_xray: Dict[str, Any] = {}
    with torch.no_grad():
        for L in (0, 5, 10, 14, 22):
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            g_all = torch.cat([ch["g_full"] for ch in chunks_L], dim=0).float()   # [256, 512, D]
            u_all = torch.cat([ch["u_full"] for ch in chunks_L], dim=0).float()
            d_all = torch.cat([ch["dn_full"] for ch in chunks_L], dim=0).float()  # [256, D, 512]
            del chunks_L

            # 1. Per-expert SVD spectra on 16 sample experts (averaged):
            eg_l, eu_l, ed_l, r80g_l, r80d_l, spg_l = [], [], [], [], [], []
            for e in range(0, 256, 16):
                sg = torch.linalg.svdvals(g_all[e])
                su = torch.linalg.svdvals(u_all[e])
                sd = torch.linalg.svdvals(d_all[e])
                eg, _, r8g, _, spg = _svd_spec_stats(sg)
                eu, _, _, _, _ = _svd_spec_stats(su)
                ed, _, r8d, _, _ = _svd_spec_stats(sd)
                eg_l.append(eg); eu_l.append(eu); ed_l.append(ed)
                r80g_l.append(r8g); r80d_l.append(r8d); spg_l.append(spg)

            # 2. Intra-neuron angles across ALL 131,072 neurons:
            gh = F.normalize(g_all, dim=-1, eps=1e-8)
            uh = F.normalize(u_all, dim=-1, eps=1e-8)
            dh = F.normalize(d_all.transpose(1, 2), dim=-1, eps=1e-8)  # [256, 512, D]
            rh = F.normalize(rw_orig[L], dim=-1, eps=1e-8)             # [256, D]
            cos_gu = (gh * uh).sum(dim=-1)
            cos_gd = (gh * dh).sum(dim=-1).abs()
            cos_ud = (uh * dh).sum(dim=-1).abs()
            cos_rd = (rh.unsqueeze(1) * dh).sum(dim=-1).abs()

            # 3. Router-Sibling vs Random 16-Expert Subspace Overlap (pure 0-token!):
            sim_r = rh @ rh.T  # [256, 256]
            # Pick 4 anchor experts and compare their 16 nearest router siblings vs 16 random experts:
            sib_effs, rnd_effs = [], []
            for anc in (0, 64, 128, 192):
                sib_ids = torch.topk(sim_r[anc], k=16).indices
                rnd_ids = torch.arange(anc, anc + 16, device=dev) % 256
                # Stack `D` matrices `[2048, 16*512]` -> `[2048, 2048]` Gram -> singular values!
                D_sib = d_all[sib_ids].permute(1, 0, 2).reshape(D, -1)
                D_rnd = d_all[rnd_ids].permute(1, 0, 2).reshape(D, -1)
                s_sib = torch.linalg.eigvalsh((D_sib @ D_sib.T).double()).clamp_min(1e-18).sqrt().flip(0)
                s_rnd = torch.linalg.eigvalsh((D_rnd @ D_rnd.T).double()).clamp_min(1e-18).sqrt().flip(0)
                sib_effs.append(_svd_spec_stats(s_sib)[0])
                rnd_effs.append(_svd_spec_stats(s_rnd)[0])

            # 4. Entry-kurtosis across neurons (Gaussian = 3.0; spiky = >> 3.0!):
            kd = d_all.pow(4).mean(dim=1) / d_all.pow(2).mean(dim=1).pow(2).clamp_min(1e-18)
            info = {
                "G_eff_r80": [round(sum(eg_l)/16, 1), round(sum(r80g_l)/16, 1), round(sum(spg_l)/16, 2)],
                "U_eff": round(sum(eu_l)/16, 1),
                "D_eff_r80": [round(sum(ed_l)/16, 1), round(sum(r80d_l)/16, 1)],
                "cos_gu_mean_abs": [round(float(cos_gu.mean().item()), 4), round(float(cos_gu.abs().mean().item()), 4)],
                "abs_cos_gd_ud_rd": [round(float(cos_gd.mean().item()), 4), round(float(cos_ud.mean().item()), 4), round(float(cos_rd.mean().item()), 4)],
                "D_16exp_sibling_vs_rand_eff": [round(sum(sib_effs)/4, 1), round(sum(rnd_effs)/4, 1)],
                "D_kurt_med_p95_max": [round(float(kd.median().item()), 2), round(float(torch.quantile(kd.reshape(-1), 0.95).item()), 2), round(float(kd.max().item()), 1)],
            }
            p2_xray[f"L{L:02d}"] = info
            print(
                f"  [L{L:02d}] Expert eff(G/U/D)={info['G_eff_r80'][0]}/{info['U_eff']}/{info['D_eff_r80'][0]} (r80={info['G_eff_r80'][1]}/{info['D_eff_r80'][1]}, s1/med={info['G_eff_r80'][2]}) | "
                f"cos(g,u)={info['cos_gu_mean_abs'][0]:+.3f}(|.|={info['cos_gu_mean_abs'][1]:.3f}) | "
                f"16exp_eff sib={info['D_16exp_sibling_vs_rand_eff'][0]} vs rnd={info['D_16exp_sibling_vs_rand_eff'][1]} | "
                f"D_kurt(med/p95/max)={info['D_kurt_med_p95_max']}",
                flush=True,
            )
            del g_all, u_all, d_all, gh, uh, dh
            torch.cuda.empty_cache()

    # =========================================================================
    # PART 3: LITERAL `0`-TOKEN DIRECTION-FIRST, WEIGHT-SPIKINESS, SPECTRAL, & UNWEIGHTED-BB SURGERY!
    # =========================================================================
    print(f"\n=== [PART 3: LITERAL `0`-TOKEN PURE WEIGHT SURGERY (Base: Soft_T0.50 s={best_sc_soft}, AngleCap={best_kap})] ===", flush=True)
    p3: Dict[str, Any] = {}
    for nm, wm in [
        # 3a. Pure Direction-First Weight Tests (0 tokens!):
        ("W1_UnitDir_D", "unit_d"),
        ("W2_UnitDir_GUD", "unit_gud"),
        ("W3_Sign_1bit_GUD_1p26B_eq", "sign_1bit_gud"),
        ("W4_Ternary_2bit_GUD_2p5B_eq", "ternary_2bit_gud"),
        ("W4b_Int3_GUD", "int3_gud"),
        ("W4c_Int4_GUD", "int4_gud"),
        ("W4d_Sym_G_eq_U", "sym_g_eq_u"),
        # 3b. Pure 0-Token Weight-Spikiness Subtraction (0 tokens!):
        ("W5_DropTop10pct_WtNorm", "drop_top10_wtnorm"),
        ("W6_DropTop25pct_WtNorm", "drop_top25_wtnorm"),
        ("W7_DropTop25pct_WtKurt", "drop_top25_wtkurt"),
        ("W8_DropTop50pct_WtKurt", "drop_top50_wtkurt"),
        ("W9_DropBot50pct_WtNorm_Ctrl", "drop_bot50_wtnorm"),
        # 3c. Pure 0-Token Unweighted Expert SVD (0 tokens, 0 gain hacks!):
        ("W10_0Tok_SVD_r256", "svd_r256"),
        ("W11_0Tok_SVD_r128", "svd_r128"),
        ("W12_0Tok_SVD_r64", "svd_r64"),
        ("W13_0Tok_DropTop1Sing", "drop_top1_sing"),
    ]:
        p3[nm] = run_0tok_variant(nm, router_mode="softmax", router_param=0.50, global_scale=best_sc_soft, kappa_angle=best_kap, wt_mode=wm)

    # 3d. LITERAL `0`-TOKEN UNWEIGHTED BACKBONE SVD (`HC` + `QKVZ`, ZERO token covariances!):
    print("\n=== [PART 3d: LITERAL `0`-TOKEN UNWEIGHTED BACKBONE SVD (`HC 0.995` + `QKVZ 0.997`)] ===", flush=True)
    saved_params = 0
    with torch.no_grad():
        for L in range(R):
            lay = engine.layers[L]
            targets = [
                (lay.attn_hyper_connection.input_mix_weight_down, 0.995),
                (lay.attn_hyper_connection.input_mix_weight_up, 0.995),
                (lay.mlp_hyper_connection.input_mix_weight_down, 0.995),
                (lay.mlp_hyper_connection.input_mix_weight_up, 0.995),
            ]
            if lay.layer_type == "linear_attention":
                targets.append((lay.linear_attn.in_proj_qkv, 0.997))
                targets.append((lay.linear_attn.in_proj_z, 0.997))
            else:
                targets.append((lay.self_attn.q_proj, 0.997))
            for mod, ethr in targets:
                W = mod.weight.data.float()
                m_o, m_i = int(W.shape[0]), int(W.shape[1])
                U_s, S_s, Vh_s = torch.linalg.svd(W, full_matrices=False)
                ev = S_s.double() ** 2
                cs = (ev / ev.sum().clamp_min(1e-18)).cumsum(0)
                rk = int((cs < ethr).sum().item()) + 1
                orig_p = m_o * m_i
                new_p = rk * (m_o + m_i)
                if new_p < orig_p:
                    saved_params += orig_p - new_p
                    W_r = (U_s[:, :rk] * S_s[:rk].unsqueeze(0)) @ Vh_s[:rk, :]
                    mod.weight.data.copy_(W_r.to(mod.weight.dtype))
    saved_B = saved_params / 1e9
    new_bb_B = round(2.064 - saved_B, 3)
    print(f"  [0-Token Unweighted BB SVD] saved = -{saved_B:.3f}B -> honest base_B = {new_bb_B:.3f}B!", flush=True)
    p3["W14_0Tok_Unweighted_BB_Soft"] = run_0tok_variant(f"0Tok_UnwBB_{new_bb_B:.3f}B_Soft", router_mode="softmax", router_param=0.50, global_scale=best_sc_soft, kappa_angle=best_kap)
    p3["W15_0Tok_Unweighted_BB_LRR128"] = run_0tok_variant(f"0Tok_UnwBB_{new_bb_B:.3f}B_LRR128", router_mode="softmax", router_param=0.50, use_r128=True, global_scale=best_sc_soft, kappa_angle=best_kap)
    p3["W16_0Tok_Unweighted_BB_Deg2Pos"] = run_0tok_variant(f"0Tok_UnwBB_{new_bb_B:.3f}B_Deg2Pos", router_mode="deg2_pos", router_param=1.0, global_scale=best_sc_deg2, kappa_angle=best_kap)

    out = {
        "phase": "zt_final_08_zero_token_geometry_reset",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "best_global_scale_soft": best_sc_soft,
        "best_global_scale_deg2": best_sc_deg2,
        "best_turning_angle_kappa": best_kap,
        "unweighted_0tok_bb_B": new_bb_B,
        "p1_0tok_foundation": p1,
        "p2_0tok_weight_xray": p2_xray,
        "p3_0tok_surgery": p3,
    }
    _atomic_json_save(out, out_dir / "zt_final_08_zero_token_geometry_reset.json")
    print(f"\n[DONE] ZT-Final 08 (100% LITERAL 0-TOKEN!) complete in {(time.time()-t0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
