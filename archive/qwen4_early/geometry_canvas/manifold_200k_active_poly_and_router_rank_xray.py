#!/usr/bin/env python3
"""Iteration 9: 180k-Manifold Sample-Starvation Fix + Active/Router-Aligned Poly2 + Router-Rank X-Ray (`0` SGD!).

Tests the two decisive hypotheses uncovered by Iterations 5–8 in `< 5 minutes` on A100:

  PART 1 (L12, L20, L28 — Continuous-Field Pillar-2 Breakthrough):
    1. Does enlarging the geometric integration cloud from `N = 36k` real tokens -> `N = 180k` continuous
       manifold points (`36k` real + `144k` geodesic mixup + covariance-tangent draws, ZERO extra text docs!)
       crush the `+0.20..0.25` sample-starvation overfit gap and jump OOD `R^2` on `L12, L20, L28`?
    2. Does aligning `ExactPoly2(r=128)` (`0.35B` core!) with the **Router + Nonlinear-Residual Active Subspace**
       (instead of blind input PCA of `x`, which is dominated by static linear stream `W_0 x`!) beat blind
       `ExactPoly2(r=128)` at the EXACT same `0.35B` parameter count?
    3. Does combining `ActivePoly2(r=112)` + `MoE Router x SphRBF(M=2,048)` (`0.68B` core, `8,376` features) or
       `ActivePoly2(r=96)` + `GatedBilinear(Q=16)` (`0.78B` core) break cleanly past `0.75+` on `L12` and `0.60+` on `L28`?

  PART 2 (Live 40-Layer Pillar-1 Structural X-Ray — 26-Probe Microscope + Live Socratic Check):
    - `P0_Soft_T0.75_FullRouter`: Reference (`72%` REAS, `100%` Code).
    - `P1_Soft_T0.75_RouterRank32`: Replaces `W_G [256, 2048]` by rank-`32` SVD `W_G^{(32)}` across all 40 layers!
    - `P2_Soft_T0.75_RouterRank64`: Replaces `W_G` by rank-`64` SVD `W_G^{(64)}` across all 40 layers!
    - `P3_Soft_T0.75_RouterRank96`: Replaces `W_G` by rank-`96` SVD `W_G^{(96)}` across all 40 layers!
    - `P4_CleanLinear_W0_RMS1.0`: Pure `0.17B` clean-manifold linear `W_0` with exact per-layer RMS equilibrium!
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
LAB_DIR = THIS_DIR.parent
MAC_DIR = LAB_DIR / "local_mac_lab"
BOUNDARY_DIR = THIS_DIR / "boundary"
for _p in (str(THIS_DIR), str(MAC_DIR), str(BOUNDARY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eigen_smoothness_and_100pct_core_xray import (  # noqa: E402
    _poly2_features,
    build_tagged_3split_corpus,
    compute_eigen_smoothness_spectrum,
)
from full2048_kernel_and_softrouter_xray import (  # noqa: E402
    select_nystrom_anchors,
    solve_streaming_feature_ridge,
)
from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from smooth_core_frontier_xray import (  # noqa: E402
    eval_field_metrics,
    solve_ridge_eigen_cv,
)
from smooth_core_oracle_curve import eval_nf4_moe_smooth  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Continuous Geodesic-Mixup + Tangent-Ellipsoid Manifold Sampler (`0` extra text!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def sample_continuous_manifold_points(
    x_real: torch.Tensor,        # [N_real, D] fp32 GPU
    n_synth: int = 120000,
    seed: int = 2026,
) -> torch.Tensor:
    """Generate `n_synth` diverse continuous points on the exact tangent/geodesic manifold of `x_real`.

    Half are spherical-norm-preserving geodesic interpolations between random pairs `(x_a, x_b)`
    (spanning between Chat, Python, and Prose continuously!), and half are local tangent-covariance
    perturbations `x_a + sigma * Sigma_x^{1/2} eps` (`sigma = 0.25`) preserving exact second-order geometry!
    Strictly `no_dc`, zero extra text documents, zero evaluation leakage.
    """
    dev = x_real.device
    N, D = int(x_real.shape[0]), int(x_real.shape[1])
    if n_synth <= 0:
        return torch.empty((0, D), dtype=torch.float32, device=dev)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    n_geo = n_synth // 2
    n_tan = n_synth - n_geo

    # 1. Geodesic convex interpolations (norm-preserving blend between distinct real points)
    ia = torch.randint(0, N, (n_geo,), generator=gen).to(dev)
    ib = torch.randint(0, N, (n_geo,), generator=gen).to(dev)
    # Beta-like weights concentrated in [0.15, 0.85]
    u = torch.rand((n_geo, 1), generator=gen).to(dev) * 0.70 + 0.15
    xa = x_real[ia]
    xb = x_real[ib]
    x_mix = u * xa + (1.0 - u) * xb
    # Match interpolated norm smoothly to linear blend of norms (prevents inner-shell shrinkage!)
    target_n = u * xa.norm(dim=-1, keepdim=True) + (1.0 - u) * xb.norm(dim=-1, keepdim=True)
    x_geo = x_mix * (target_n / x_mix.norm(dim=-1, keepdim=True).clamp_min(1e-5))
    del xa, xb, x_mix, target_n

    # 2. Local covariance-matched tangent ellipsoid perturbations around real points
    c_x = (x_real.double().T @ x_real.double()) / float(max(N, 1))
    ev, vec = torch.linalg.eigh(0.5 * (c_x + c_x.T))
    # Covariance square root `L_cov = vec * sqrt(ev)`
    L_cov = (vec * ev.clamp_min(0.0).sqrt().unsqueeze(0)).float()  # [D, D]
    ic = torch.randint(0, N, (n_tan,), generator=gen).to(dev)
    x_tan = torch.empty((n_tan, D), dtype=torch.float32, device=dev)
    # Generate in chunks so temp noise never spikes VRAM
    for i0 in range(0, n_tan, 16384):
        i1 = min(i0 + 16384, n_tan)
        nb = i1 - i0
        eps = torch.randn((nb, D), generator=gen).to(dev)
        # Scale eps by 1/sqrt(D) so ||L_cov @ eps|| ~ ||x||, then perturb by sigma=0.22
        dx = (eps @ L_cov.T) * (0.22 / math.sqrt(float(D)))
        xb = x_real[ic[i0:i1]]
        xp = xb + dx
        # Keep norm matched to local shell
        x_tan[i0:i1] = xp * (xb.norm(dim=-1, keepdim=True) / xp.norm(dim=-1, keepdim=True).clamp_min(1e-5))
    del c_x, ev, vec, L_cov

    return torch.cat([x_geo, x_tan], dim=0).contiguous()


# ---------------------------------------------------------------------------
# 2. Router + Nonlinear-Residual Active-Subspace Input Basis `V_act [r, D]` (`0` SGD!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_active_router_input_basis(
    x_tr: torch.Tensor,          # [N_tr, D] fp32
    r_tr: torch.Tensor,          # [N_tr, D] fp32 (nonlinear residual Y - W_0 x)
    router_w: torch.Tensor,      # [E, D] fp32
    r_tot: int = 128,
    n_router: int = 64,
    n_pca: int = 32,
) -> torch.Tensor:
    """Build orthonormal `[r_tot, D]` input basis combining:
      1. Top `n_router` right singular directions of the router `W_G` weighted by active `x_tr` covariance
         (so `Poly2` sees the EXACT directions that drive `softmax(W_G x / T)`!),
      2. Top `n_pca` high-variance input directions of `x_tr`,
      3. Remaining `r_tot - n_router - n_pca` directions maximizing **nonlinear-residual energy correlation**
         (`E[ ||R(x)||^2 * (x x^T) ]` vs `E[ x x^T ]` — Sliced Second-Moment / Principal Hessian Directions!!).
    """
    N_tr, D = int(x_tr.shape[0]), int(x_tr.shape[1])
    r_eff = min(int(r_tot), D)

    # 1. Data-weighted router row space: SVD of (W_G @ Sigma_x^{1/2}) mapped cleanly back to input directions
    c_x = (x_tr[:16384].double().T @ x_tr[:16384].double()) / float(min(N_tr, 16384))
    ev_x, vec_x = torch.linalg.eigh(0.5 * (c_x + c_x.T))
    sig_half = (vec_x * ev_x.clamp_min(0.0).sqrt().unsqueeze(0)).float()  # [D, D]

    rw_c = router_w.float() - router_w.float().mean(dim=0, keepdim=True)
    # Right singular vectors of `rw_c @ sig_half`, mapped back via `sig_half` or directly from `rw_c`
    # Better: top right singular vectors of `(p_std * rw_c)` or `rw_c` projected onto data support!
    _, _, vh_rw = torch.linalg.svd(rw_c @ sig_half, full_matrices=False)
    # Direction in x-space that maximizes Var(W_G x) is `u_x = sig_half @ v` -> QR orthonormalize!
    nr = min(int(n_router), int(vh_rw.shape[0]), r_eff)
    v_rt = (sig_half @ vh_rw[:nr].T).T  # [nr, D]

    # 2. Top `n_pca` raw input PCA directions
    np_take = min(int(n_pca), max(0, r_eff - nr))
    v_pca = vec_x[:, -np_take:].flip(1).T.float() if np_take > 0 else torch.empty((0, D), device=x_tr.device)

    # 3. Principal Hessian / Residual-Weighted Second-Moment Directions:
    #    Directions of `x` where `||R(x)||^2` is anomalously large (captures within-expert SwiGLU curvature!)
    n_res = max(0, r_eff - nr - np_take)
    if n_res > 0:
        ns = min(N_tr, 24576)
        r_e = r_tr[:ns].pow(2).sum(dim=1)  # [ns]
        r_w = (r_e / r_e.mean().clamp_min(1e-8)).double()
        xw = x_tr[:ns].double() * r_w.sqrt().unsqueeze(1)
        c_rw = (xw.T @ xw) / float(ns)
        c_diff = 0.5 * ((c_rw - c_x) + (c_rw - c_x).T)
        _, v_ph = torch.linalg.eigh(c_diff)
        v_phd = v_ph[:, -n_res:].flip(1).T.float()
        del xw, c_rw, c_diff, v_ph
    else:
        v_phd = torch.empty((0, D), device=x_tr.device)

    # Concatenate in priority order and QR-orthonormalize (rows of V are orthonormal!)
    V_raw = torch.cat([v_rt, v_pca, v_phd], dim=0)  # [r_eff, D]
    Q_orth, _ = torch.linalg.qr(V_raw.double().T)   # [D, r_eff]
    return Q_orth[:, :r_eff].T.float().contiguous()


# ---------------------------------------------------------------------------
# 3. Live 40-Layer Router-Rank & Clean-Linear Evaluator
# ---------------------------------------------------------------------------

@torch.no_grad()
def forward_40L_router_rank(
    engine: Qwen4JSpaceEngine,
    input_ids: torch.Tensor,
    router_mats: List[torch.Tensor],
    scs: List[float],
    temp: float = 0.75,
    mirror_cap: float = 1.28,
) -> torch.Tensor:
    ids = input_ids.to(engine.device)
    am = torch.ones_like(ids)
    B, T = ids.shape
    pe, idx_m, conv_m = engine._make_pos_and_masks(ids, am, cache=None)
    h = engine.embed_tokens(ids).repeat(1, 1, engine.HC)
    for L in range(engine.R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            h = h + engine.ple_absorber(ids, h, engine.embed_tokens.weight).to(engine.dtype)
        a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
        a_out = layer.linear_attn(a_in, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe, attention_mask=idx_m, cache=None)[0]
        h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
        m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
        m_flat = m_in.reshape(-1, engine.D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)
        y_m = eval_nf4_moe_smooth(
            engine.moe_nf4[L], m_flat, router_mats[L], routing_mode="soft", temp=temp, mirror_cap=mirror_cap
        ).float() * scs[L]
        m_out = (y_m + sh_o.float()).to(engine.dtype).view(B, T, engine.D)
        h = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
    return F.linear(engine.final_mixer(h), engine.lm_head_weight).float()


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(31)
    N, D, E = 800, 32, 16
    x = torch.randn(N, D) * 0.5
    rw = F.normalize(torch.randn(E, D), dim=-1)
    xs = sample_continuous_manifold_points(x, n_synth=600, seed=1)
    assert xs.shape == (600, D)
    # Check norm preservation
    assert abs(xs.norm(dim=-1).mean().item() - x.norm(dim=-1).mean().item()) < 0.15
    r = torch.randn(N, D) * 0.2
    V = build_active_router_input_basis(x, r, rw, r_tot=16, n_router=8, n_pca=4)
    assert V.shape == (16, D)
    orth_err = float((V @ V.T - torch.eye(16)).abs().max().item())
    assert orth_err < 1e-4, f"V not orthonormal: {orth_err}"
    print(f"[iter9 SMOKE PASS — 0 SGD] synth_shape={tuple(xs.shape)} | orth_err={orth_err:.1e}!")


# ---------------------------------------------------------------------------
# 4. Main A100 Iteration-9 Experiment
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="/content/out/smooth_core")
    ap.add_argument("--n_synth", type=int, default=140000)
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

    tr_s, va_s, ood_s, c_meta = build_tagged_3split_corpus(engine.tokenizer, engine.V, n_chat=220, n_py=120, n_prose=100, max_len=144)
    all_tagged = tr_s + va_s + ood_s
    n_tr_d, n_va_d = len(tr_s), len(va_s)
    B = len(all_tagged)
    T_max = max(len(s) for _, s in all_tagged)
    ids_all = torch.full((B, T_max), pad_id, dtype=torch.long)
    am_all = torch.zeros((B, T_max), dtype=torch.long)
    for i, (_, s) in enumerate(all_tagged):
        ids_all[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        am_all[i, : len(s)] = 1

    probe_L = [12, 20, 28]
    skip_sink = 4
    p_x_tr: Dict[int, List[torch.Tensor]] = {L: [] for L in probe_L}
    p_x_va: Dict[int, List[torch.Tensor]] = {L: [] for L in probe_L}
    p_x_od: Dict[int, List[torch.Tensor]] = {L: [] for L in probe_L}
    od_tags: List[str] = []

    raw_sq = [0.0] * R
    s75_sq = [0.0] * R
    tcnt = [0] * R

    print(f"[iter9] Collecting hidden states on {probe_L} + calibrating 40L scales...", flush=True)
    for i0 in range(0, B, 16):
        i1 = min(i0 + 16, B)
        ids_b = ids_all[i0:i1].to(dev)
        am_b = am_all[i0:i1].to(dev)
        rec = list(range(R)) if i0 < 48 else probe_L
        out = engine.forward_with_editor(ids_b, attention_mask=am_b, record_layers=rec)
        for bi in range(i1 - i0):
            di = i0 + bi
            tag = all_tagged[di][0]
            sl = int(am_all[di].sum().item())
            if sl <= skip_sink:
                continue
            for L in probe_L:
                xm = out["m_in"][L][bi, skip_sink:sl].float()
                if di < n_tr_d:
                    p_x_tr[L].append(xm)
                elif di < n_tr_d + n_va_d:
                    p_x_va[L].append(xm)
                else:
                    p_x_od[L].append(xm)
                    if L == probe_L[0]:
                        od_tags.extend([tag] * (sl - skip_sink))
        if i0 < 48:
            mm = am_all[i0:i1].clone()
            mm[:, :skip_sink] = 0
            vi = (mm.reshape(-1) == 1).nonzero(as_tuple=False).reshape(-1)
            if vi.numel() > 0:
                for L in range(R):
                    ym = out["moe_out"][L].reshape(-1, D)[vi].float()
                    raw_sq[L] += float(ym.pow(2).sum().item())
                    tcnt[L] += int(ym.numel())
                    xg = out["m_in"][L].reshape(-1, D)[vi].to(dev, dtype=engine.dtype)
                    ys = eval_nf4_moe_smooth(engine.moe_nf4[L], xg, engine.layers[L].mlp.gate.weight, routing_mode="soft", temp=0.75, mirror_cap=1.28).float()
                    s75_sq[L] += float(ys.pow(2).sum().item())
        del out, ids_b, am_b

    scs_75 = [min(5.5, max(0.5, math.sqrt(max(raw_sq[L] / max(tcnt[L], 1), 1e-12)) / max(math.sqrt(max(s75_sq[L] / max(tcnt[L], 1), 1e-12)), 1e-6))) for L in range(R)]
    print(f"[iter9] Ready in {time.time()-t0:.1f}s! mean_sc={sum(scs_75)/R:.2f}", flush=True)

    dom_masks = {dom: torch.tensor([t == dom for t in od_tags], dtype=torch.bool, device=dev) for dom in ("chat", "python", "prose_clean", "prose_relab")}

    def _dom_r2(y_o: torch.Tensor, p_o: torch.Tensor) -> Dict[str, float]:
        out_d = {"ALL": eval_field_metrics(y_o, p_o)["r2"]}
        for dn, dm in dom_masks.items():
            if int(dm.sum().item()) > 10:
                out_d[dn] = eval_field_metrics(y_o[dm], p_o[dm])["r2"]
        return out_d

    # -------------------------------------------------------------------------
    # PART 1: 36k vs 176k Continuous Manifold + Blind PCA vs Active-Router Poly2 + Unified Hybrid!
    # -------------------------------------------------------------------------
    print("\n=== PART 1: 36k vs 176k MANIFOLD CLOUD + ACTIVE/ROUTER POLY2 + HYBRID (L12, L20, L28) ===", flush=True)
    p1_res: Dict[str, Any] = {}
    for L in probe_L:
        tl = time.time()
        xtr_real = torch.cat(p_x_tr[L], dim=0).to(dev)
        xva = torch.cat(p_x_va[L], dim=0).to(dev)
        xod = torch.cat(p_x_od[L], dim=0).to(dev)
        rw = engine.layers[L].mlp.gate.weight.float().to(dev)
        moe = engine.moe_nf4[L]

        # Generate `n_synth` continuous geodesic+tangent manifold points (`0` extra text docs!)
        x_synth = sample_continuous_manifold_points(xtr_real, n_synth=args.n_synth, seed=900 + L)
        xtr_big = torch.cat([xtr_real, x_synth], dim=0)
        del x_synth

        # Evaluate exact smooth oracle on real + synth (chunked internally at 2048 -> ~10s for 176k pts!)
        ytr_big = eval_nf4_moe_smooth(moe, xtr_big.bfloat16(), rw, routing_mode="soft", temp=0.75, mirror_cap=1.28).float()
        ytr_real = ytr_big[: int(xtr_real.shape[0])]
        yva = eval_nf4_moe_smooth(moe, xva.bfloat16(), rw, routing_mode="soft", temp=0.75, mirror_cap=1.28).float()
        yod = eval_nf4_moe_smooth(moe, xod.bfloat16(), rw, routing_mode="soft", temp=0.75, mirror_cap=1.28).float()

        ptr_big = F.softmax(F.linear(xtr_big, rw) / 0.75, dim=-1)
        ptr_real = ptr_big[: int(xtr_real.shape[0])]
        pva = F.softmax(F.linear(xva, rw) / 0.75, dim=-1)
        pod = F.softmax(F.linear(xod, rw) / 0.75, dim=-1)

        print(f"\n  --- L{L:02d} (N_real={xtr_real.shape[0]:,}, N_big={xtr_big.shape[0]:,} | eval {time.time()-tl:.1f}s) ---", flush=True)
        w0_real, _ = solve_ridge_eigen_cv(xtr_real, ytr_real, xva, yva)
        w0_big, _ = solve_ridge_eigen_cv(xtr_big, ytr_big, xva, yva)
        print(f"    [W0_36k]  {_dom_r2(yod, F.linear(xod, w0_real))}", flush=True)
        print(f"    [W0_176k] {_dom_r2(yod, F.linear(xod, w0_big))}", flush=True)

        # Build Blind PCA basis vs Active-Router-PHD basis (`r = 128` -> 8,256 monomials, `0.35B@K512`!)
        c_x = (xtr_real.double().T @ xtr_real.double()) / float(int(xtr_real.shape[0]))
        _, vx = torch.linalg.eigh(0.5 * (c_x + c_x.T))
        V_pca128 = vx[:, -128:].flip(1).T.float().contiguous()
        del c_x, vx
        V_act128 = build_active_router_input_basis(xtr_real, ytr_real - F.linear(xtr_real, w0_real), rw, r_tot=128, n_router=64, n_pca=32)

        tri_i, tri_j = torch.triu_indices(128, 128, device=dev)
        P_p2 = int(tri_i.numel())  # 8256
        z_sc_pca = 1.0 / F.linear(xtr_real, V_pca128).pow(2).mean(dim=0).sqrt().clamp_min(1e-5)
        z_sc_act = 1.0 / F.linear(xtr_real, V_act128).pow(2).mean(dim=0).sqrt().clamp_min(1e-5)

        def _f_pca(xb, pb):
            return _poly2_features(F.linear(xb, V_pca128) * z_sc_pca.unsqueeze(0), tri_i, tri_j)

        def _f_act(xb, pb):
            return _poly2_features(F.linear(xb, V_act128) * z_sc_act.unsqueeze(0), tri_i, tri_j)

        # Nystrom Router x SphRBF (M = 6,144) & Hybrid (ActivePoly2 r=96 [4,656] + Router x SphRBF 3,072 = 7,728!)
        C6k, P6k = select_nystrom_anchors(xtr_real, ptr_real, M=6144, seed=2026 + L)
        x_rms = float(xtr_real.norm(dim=-1).pow(2).mean().sqrt().clamp_min(1e-5).item())

        def _f_k3b(xb, pb):
            xn = xb.norm(dim=-1, keepdim=True)
            xh = xb / xn.clamp_min(1e-6)
            rad = xn * torch.tanh(xn / x_rms)
            pdot = pb @ P6k.T
            d0 = (1.0 - xh @ C6k[:2048].T).clamp_min(0.0)
            d1 = (1.0 - xh @ C6k[2048:4096].T).clamp_min(0.0)
            d2 = (1.0 - xh @ C6k[4096:6144].T).clamp_min(0.0)
            return rad * pdot * torch.cat([torch.exp(-d0 / 0.2025), torch.exp(-d1 / 0.7225), torch.exp(-d2 / 2.25)], dim=-1)

        V_act96 = V_act128[:96].contiguous()
        z_sc_a96 = z_sc_act[:96]
        ti96, tj96 = torch.triu_indices(96, 96, device=dev)
        C3k, P3k = C6k[:3072], P6k[:3072]

        def _f_hyb(xb, pb):
            p2 = _poly2_features(F.linear(xb, V_act96) * z_sc_a96.unsqueeze(0), ti96, tj96)
            xn = xb.norm(dim=-1, keepdim=True)
            xh = xb / xn.clamp_min(1e-6)
            rad = xn * torch.tanh(xn / x_rms)
            pdot = pb @ P3k.T
            dist = (1.0 - xh @ C3k.T).clamp_min(0.0)
            rbf = rad * pdot * torch.exp(-dist / 0.64)
            return torch.cat([p2, rbf], dim=-1)

        l_rows: Dict[str, Any] = {}
        tests = [
            ("BlindPoly2_128_36k",   _f_pca, P_p2, xtr_real, ptr_real, ytr_real, w0_real),
            ("BlindPoly2_128_176k",  _f_pca, P_p2, xtr_big,  ptr_big,  ytr_big,  w0_big),
            ("ActivePoly2_128_36k",  _f_act, P_p2, xtr_real, ptr_real, ytr_real, w0_real),
            ("ActivePoly2_128_176k", _f_act, P_p2, xtr_big,  ptr_big,  ytr_big,  w0_big),
            ("RouterSphRBF_6k_36k",  _f_k3b, 6144, xtr_real, ptr_real, ytr_real, w0_real),
            ("RouterSphRBF_6k_176k", _f_k3b, 6144, xtr_big,  ptr_big,  ytr_big,  w0_big),
            ("Hyb_ActP96_RBF3k_176k", _f_hyb, int(ti96.numel()) + 3072, xtr_big, ptr_big, ytr_big, w0_big),
        ]
        for tname, tfn, tP, xt_u, pt_u, yt_u, w0_u in tests:
            ptr_s, pva_s, pod_s, meta_s = solve_streaming_feature_ridge(
                tfn, tP, xt_u, pt_u, yt_u, xva, pva, yva, xod, pod, w0_u, k_out=D
            )
            tr_r2 = eval_field_metrics(yt_u[:4096], ptr_s)["r2"]
            va_r2 = eval_field_metrics(yva, pva_s)["r2"]
            dom_o = _dom_r2(yod, pod_s)
            l_rows[tname] = {**meta_s, "tr_r2": tr_r2, "va_r2": va_r2, "ood_dom": dom_o, "gap": round(tr_r2 - dom_o["ALL"], 4)}
            print(
                f"    [{tname:<23} {meta_s['elapsed_s']:4.1f}s df={meta_s['eff_df']:6.1f}] "
                f"tr={tr_r2:.4f} va={va_r2:.4f} | OOD={dom_o['ALL']:.4f} "
                f"(chat={dom_o['chat']:.4f} py={dom_o['python']:.4f} clean={dom_o['prose_clean']:.4f} relab={dom_o['prose_relab']:.4f}) "
                f"gap={tr_r2 - dom_o['ALL']:+.4f}",
                flush=True,
            )
            del ptr_s, pva_s, pod_s
            torch.cuda.empty_cache()

        p1_res[f"L{L:02d}"] = l_rows
        del xtr_real, xtr_big, ytr_big, ytr_real, xva, yva, xod, yod, ptr_big, ptr_real, pva, pod, C6k, P6k
        p_x_tr[L] = p_x_va[L] = p_x_od[L] = []
        torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # PART 2: Live 40-Layer Router-Rank Structural X-Ray (Rank 32 / 64 / 96 / 256!)
    # -------------------------------------------------------------------------
    print("\n=== PART 2: LIVE 40-LAYER ROUTER-RANK X-RAY (Soft_T0.75_Mir128: Rank 32 / 64 / 96 / Full 256) ===", flush=True)
    probes = build_microscope_probes()
    p2_res: Dict[str, Any] = {}
    for r_rank in (256, 96, 64, 32):
        r_mats: List[torch.Tensor] = []
        for L in range(R):
            rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
            if r_rank >= int(rw_f.shape[0]):
                r_mats.append(rw_f)
            else:
                U, S, Vh = torch.linalg.svd(rw_f, full_matrices=False)
                r_mats.append((U[:, :r_rank] * S[:r_rank].unsqueeze(0)) @ Vh[:r_rank, :])
        logits_l = []
        for pr in probes:
            fmt = format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": pr["prompt"]}])
            t = torch.tensor([engine.tokenizer.encode(fmt, add_special_tokens=False)], dtype=torch.long, device=dev)
            logits_l.append(forward_40L_router_rank(engine, t, r_mats, scs_75, temp=0.75, mirror_cap=1.28)[0, -1].cpu())
        ev = score_variant_logits(torch.stack(logits_l, dim=0), probes, engine.tokenizer)
        ax = ev["summary"]
        tag = f"Soft_T0.75_RouterRank{r_rank}"
        p2_res[tag] = ev
        print(
            f"  [{tag:<26}] Ded={ax['deduction']['top1_acc']*100:3.0f}% CF={ax['counterfactual']['top1_acc']*100:3.0f}% "
            f"Code={ax['code_state']['top1_acc']*100:3.0f}% | REAS={ax['overall_reasoning']['top1_acc']*100:3.0f}% (p={ax['overall_reasoning']['mean_prob']:.2f}) | "
            f"Triv={ax['trivia_trap']['top1_acc']*100:3.0f}% (p={ax['trivia_trap']['mean_prob']:.2f}, m={ax['trivia_trap']['mean_margin']:+.2f}) | "
            f"col={ax['overall_reasoning']['top1_collapse_rate']*100:2.0f}%",
            flush=True,
        )
        del r_mats
        torch.cuda.empty_cache()

    out_json = out_dir / "iter9_manifold_and_router_rank_xray.json"
    _atomic_json_save(
        {
            "phase": "iter9_176k_manifold_active_poly_and_router_rank_xray",
            "training_steps": 0,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "corpus_meta": c_meta,
            "part1_manifold_and_active_poly": p1_res,
            "part2_router_rank_40L": p2_res,
        },
        out_json,
    )
    print(f"\n[iter9] COMPLETE in {(time.time()-t0)/60.0:.2f} min -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
