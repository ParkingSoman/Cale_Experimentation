#!/usr/bin/env python3
"""ZT-Iter 25A (Mandatory 1,000x Step-Back): Exact Full-2048-D Carrier-Axis Jacobian Choir X-Ray (~60s on L4!).

ZERO external human datasets. ZERO dreaming. ZERO regression. ZERO individual neuron pruning. ZERO magic knobs!

Synthesizes the four iron laws proven in ZT-Iter 22A-24A:
  1. `97-99.9%` of ALL 131,072 neurons is smooth Deg-2 (`68-86%` pure quadratic).
  2. Pure weight-space router SVD `eigh(R_L R_L^T)` (`0` tokens, `0` forward passes!) beats ALL data-driven router bases
     (`L20: K=1 86.7%, K=16 94.1%, K=64 97.7%`; `L28: K=1 77.6%, K=16 89.6%, K=64 95.1%`).
  3. `m_in` is FULL-RANK `2048`-D (`ov(ReasBody, ReasDec) = 0.13` at `k=256` vs random `0.125`) —
     ONE strong common carrier axis `x_0` + `2,047` nearly-isotropic perpendicular dimensions `delta`!
  4. Pruning 96% of individual neurons throws away 96% of the choir (`R2 = 0.001-0.12`).

THE 1,000x ALGEBRAIC DERIVATION TESTED HERE:
  Decompose `x = alpha * x_0 + delta` (`delta perp x_0`). For ANY smooth function `f(x)` (ALL 131,072 neurons summed!),
  its EXACT Euler-corrected, strict-`no_dc` (`W(0) = 0`), full-`2048x2048` Carrier-Axis Linearization is:
      `W_carrier(x_0) = J_f(x_0) + ((f(x_0) - J_f(x_0) x_0) / ||x_0||^2) x_0^T`
  - At `x = x_0`: `W_carrier @ x_0 == f(x_0)` (EXACT — eliminates 23B's Euler factor-of-2/3 blowup completely!).
  - For ANY `delta perp x_0`: `W_carrier @ delta == J_f(x_0) @ delta` (EXACT full-2048D Jacobian of ALL 131,072 neurons!).
  - Plus Router-Modulated Pure-Weight Choir (`K = 1, 8, 16, 32` modes from `eigh(R_L R_L^T)`):
      `y(x) = sum_{k=0}^{K-1} (p(x)^T v_k) (W_carrier^{(k)} x)`
    with rank-`r` compression on `k >= 1` (`~0.80B` total across ALL 40 layers -> fits `< 2.94B` with ZERO backbone SVD!).

Tests in ~60 seconds on `L04, L15, L20, L28`:
  1. **Where does the true carrier axis `x_0` live?** Measures `cos(mu_ReasDec, v)` for:
     - `ReasBody` mean (`Diagnostic Ceiling`), `G0_T16` mean (`0` tokens), `RMSNorm` gamma, `shared_expert.down` top-SV,
       `o_proj/out_proj` top-SV, `W_emb` mean-token 0-dream pass, and **pure-weight self-consistent fixed point `x*`**!
  2. **Exact Energy Split of `MoE_smooth(x)`:** How much of unseen `ReasDec / SealedDec` is captured by:
     - `K = 1` Single Static `W_carrier(x_0)` (`4.2M` params/layer = `0.16B` across 40L!) — Pointwise `J_f(x_0)` AND Euler-corrected Gaussian Stein `J_stein(x_0, Sig)`!
     - `K = 8, 16, 32` Pure-Weight `V_R_orth` Router-Modulated `W_carrier^{(k)}` (full rank AND `< 2.94B` SVD-compressed!)
     - How much remains in the pure centered quadratic `Q(delta)` (perpendicular to `x_0`) — and what is the pure-weight Euclidean SVD rank of `W_carrier^{(k)}`?!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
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
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter19a_pure_geometry_zero_dream_xray import BENCH_4L_CACHE, PROBE_LAYERS, eval_j_mlp  # noqa: E402
from zt_iter23b_0tok_algebraic_choir_compress_4L import G0_T16_CACHE, _capped_silu, _silu_f012  # noqa: E402


def _euler_correct_nodc(J: torch.Tensor, f_x0: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
    """Exact Euler-corrected strict-`no_dc` carrier linearization `W @ x0 == f(x0)`, `W @ delta == J @ delta` for `delta perp x0`."""
    n2 = float((x0 @ x0).clamp_min(1e-10).item())
    corr = (f_x0 - J @ x0) / n2
    return J + torch.outer(corr, x0)


@torch.no_grad()
def compute_expert_pointwise_carrier_jacobians(
    chunks_L: List[Dict[str, torch.Tensor]],
    x0: torch.Tensor,                # [D] carrier axis vector
    mcap: float,
    sc_L: float,
    V_K: torch.Tensor,               # [256, K] orthonormal pure-weight router modes (mode 0 = uniform!)
    p_x0: torch.Tensor,              # [256] router probs at x0 (for exact K=1 router-gradient term too!)
    rw_f: torch.Tensor,              # [256, D]
    chart_temp: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact ALL-131K-neuron pointwise Carrier Jacobians `W_k [K, D, D]` for `k = 0..K-1`,
    PLUS the exact `K=1` full MoE Carrier Jacobian (including router gradient at `x0`)!
    """
    dev = x0.device
    D = int(x0.shape[0])
    K = int(V_K.shape[1])

    # Accumulate `J_k [K, D, D]` and `f_k [K, D]` across all 256 experts (ALL 131,072 neurons!)
    J_k = torch.zeros((K, D, D), dtype=torch.float32, device=dev)
    f_k = torch.zeros((K, D), dtype=torch.float32, device=dev)
    # Also exact `K=1` weighted by `p_x0` (plus exact router gradient `sum_e f_e(x0) (grad p_e(x0))^T`)!
    J_full1 = torch.zeros((D, D), dtype=torch.float32, device=dev)
    f_full1 = torch.zeros((D,), dtype=torch.float32, device=dev)
    fe_all = torch.zeros((256, D), dtype=torch.float32, device=dev)

    for ch in chunks_L:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        gf = ch["g_full"].float()                    # [E_c, 512, D]
        uf = ch["u_full"].float()                    # [E_c, 512, D]
        df = ch["dn_full"].float() * float(sc_L)     # [E_c, D, 512]

        gx0 = torch.einsum("ecd,d->ec", gf, x0)      # [E_c, 512]
        ux0 = torch.einsum("ecd,d->ec", uf, x0)      # [E_c, 512]
        f0, f1, _ = _silu_f012(gx0, mcap)            # exact capped-SiLU value & derivative at x0!

        # Expert outputs at `x0`: `fe [E_c, D] = sum_c d_{e,c} * f0 * ux0`
        fe = torch.einsum("edc,ec->ed", df, f0 * ux0)
        fe_all[e0:e1] = fe
        f_full1.add_(p_x0[e0:e1] @ fe)
        f_k.add_(V_K[e0:e1].T @ fe)

        # Exact expert Jacobian at `x0`: `J_e = sum_c d_{e,c} [ f0 * u^T + (f1 * ux0) * g^T ]`
        # Fold `V_K[e0:e1, k]` and `p_x0[e0:e1]` directly without materializing `[E_c, D, D]`!
        # `p_x0` exact single-point Jacobian:
        px = p_x0[e0:e1].unsqueeze(1)
        J_full1.add_(torch.einsum("edc,ec,eck->dk", df, px * f0, uf))
        J_full1.add_(torch.einsum("edc,ec,eck->dk", df, px * (f1 * ux0), gf))

        # Per-mode `J_k[k] = sum_{e,c} V_K[e, k] * d_{e,c} [ f0 * u^T + (f1 * ux0) * g^T ]`
        # Chunk over `k` (`K <= 32`) -> super fast (`E_c <= 32` -> compute per expert `df_u [E_c, D, 512]`? Even faster: loop over `k`!)
        V_c = V_K[e0:e1]                             # [E_c, K]
        # Reshape `(e, c)` to `N_c = E_c * 512`? Wait: `d_f0_u` doesn't depend on `k`, only `V_c[e, k]` does!
        # Loop over `loc_e` in chunk (E_c=16 -> 16 fast `[D, 512] @ [512, D]` matmuls = 256 total across all chunks -> 0.08s!!):
        for loc_e in range(e1 - e0):
            Je = (df[loc_e] * f0[loc_e].unsqueeze(0)) @ uf[loc_e] + (df[loc_e] * (f1[loc_e] * ux0[loc_e]).unsqueeze(0)) @ gf[loc_e]
            J_k.add_(V_c[loc_e].view(K, 1, 1) * Je.unsqueeze(0))
        del gf, uf, df

    # Router gradient at `x0` for `J_full1`: `grad p_e(x0) = (1/T) p_e (R_e - p^T R)`
    pR = p_x0 @ rw_f                                 # [D]
    grad_p = (p_x0.unsqueeze(1) * (rw_f - pR.unsqueeze(0))) / float(chart_temp)  # [256, D]
    J_full1.add_(fe_all.T @ grad_p)

    # Apply exact Euler no_dc correction to EVERY `W_k` AND `W_full1`!
    W_k = torch.empty_like(J_k)
    for k in range(K):
        W_k[k] = _euler_correct_nodc(J_k[k], f_k[k], x0)
    W_full1 = _euler_correct_nodc(J_full1, f_full1, x0)
    return W_k, W_full1, fe_all


@torch.no_grad()
def compute_euler_stein_k1(
    chunks_L: List[Dict[str, torch.Tensor]],
    mu: torch.Tensor,
    Sig: torch.Tensor,
    mcap: float,
    sc_L: float,
    p_bar: torch.Tensor,
    rw_f: torch.Tensor,
    chart_temp: float,
    x_samples: torch.Tensor,         # [N, D] for exact mean output `E[f]` and mean router grad
    P_samples: torch.Tensor,         # [N, 256]
) -> torch.Tensor:
    """Euler-corrected Gaussian Stein `K=1` linear operator (`23B`'s `W0_stein_all` WITH the Euler no_dc fix!)."""
    dev = mu.device
    D = int(mu.shape[0])
    gh_x, gh_w = np.polynomial.hermite.hermgauss(16)
    z_nodes = torch.tensor(gh_x * math.sqrt(2.0), dtype=torch.float32, device=dev)
    z_weights = torch.tensor(gh_w / math.sqrt(math.pi), dtype=torch.float32, device=dev)

    J_st = torch.zeros((D, D), dtype=torch.float32, device=dev)
    ey_exp = torch.zeros((256, D), dtype=torch.float32, device=dev)
    N = int(x_samples.shape[0])
    y_mean = torch.zeros((D,), dtype=torch.float32, device=dev)

    for ch in chunks_L:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        gf = ch["g_full"].float()
        uf = ch["u_full"].float()
        df = ch["dn_full"].float() * float(sc_L)
        mg = torch.einsum("ecd,d->ec", gf, mu)
        sg = (torch.einsum("ecd,dk->eck", gf, Sig) * gf).sum(dim=-1).clamp_min(1e-8).sqrt()
        zg = mg.unsqueeze(-1) + sg.unsqueeze(-1) * z_nodes.view(1, 1, 16)
        f0, f1, f2 = _silu_f012(zg, mcap)
        w16 = z_weights.view(1, 1, 16)
        E_f0 = (f0 * w16).sum(dim=-1)
        E_f1 = (f1 * w16).sum(dim=-1)
        E_f2 = (f2 * w16).sum(dim=-1)
        u_mu = torch.einsum("ecd,d->ec", uf, mu)
        gSu = (torch.einsum("ecd,dk->eck", gf, Sig) * uf).sum(dim=-1)
        pe = p_bar[e0:e1].unsqueeze(1)
        J_st.add_(torch.einsum("edc,ec,eck->dk", df, pe * E_f0, uf))
        J_st.add_(torch.einsum("edc,ec,eck->dk", df, pe * (E_f1 * u_mu + E_f2 * gSu), gf))

        ey_acc = torch.zeros((e1 - e0, D), dtype=torch.float32, device=dev)
        for i0 in range(0, N, 256):
            i1 = min(i0 + 256, N)
            xb = x_samples[i0:i1]
            pb = P_samples[i0:i1, e0:e1]
            h = _capped_silu(torch.einsum("nd,ecd->nec", xb, gf), mcap) * torch.einsum("nd,ecd->nec", xb, uf)
            ye = torch.einsum("nec,edc->ned", h, df)
            ey_acc.add_(ye.sum(dim=0))
            y_mean.add_(torch.einsum("ne,ned->nd", pb, ye).sum(dim=0))
            del h, ye
        ey_exp[e0:e1] = ey_acc / float(N)
        del gf, uf, df

    y_mean.div_(float(N))
    pR = P_samples @ rw_f
    grad_p_mean = (p_bar.unsqueeze(1) * rw_f - (P_samples.T @ pR) / float(N)) / float(chart_temp)
    J_st.add_(ey_exp.T @ grad_p_mean)
    return _euler_correct_nodc(J_st, y_mean, mu)


def _eval_wk(W_k: torch.Tensor, V_K: torch.Tensor, bsplits: Dict[str, torch.Tensor], p_bench: Dict[str, torch.Tensor], y_true: Dict[str, torch.Tensor]) -> Dict[str, float]:
    dev = W_k.device
    K = int(W_k.shape[0])
    out: Dict[str, float] = {}
    for sp, xv_cpu in bsplits.items():
        xv = xv_cpu.to(dev).float()
        alpha = p_bench[sp] @ V_K                    # [N, K]
        # `yp[n, d] = sum_k alpha[n, k] * (xv[n] @ W_k[k].T)`
        yp = torch.zeros_like(y_true[sp])
        for k in range(K):
            yp.add_(alpha[:, k : k + 1] * (xv @ W_k[k].T))
        out[sp] = eval_j_mlp(yp, y_true[sp])
    return out


def _svd_compress_wk(W_k: torch.Tensor, r_tail: int) -> torch.Tensor:
    """Keep `W_k[0]` full-rank `2048x2048` (`4.2M` params), compress `W_k[1:]` to rank `r_tail` via pure Euclidean SVD!"""
    W_out = W_k.clone()
    for k in range(1, int(W_k.shape[0])):
        U, S, Vh = torch.linalg.svd(W_k[k], full_matrices=False)
        W_out[k] = (U[:, :r_tail] * S[:r_tail].unsqueeze(0)) @ Vh[:r_tail, :]
    return W_out


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(25)
    # Verify Euler-corrected `W_carrier(x0)` is EXACT at `x0` AND exact to first order for `delta perp x0` on quadratic `q(x)`!
    D = 16
    g = torch.randn(D)
    u = torch.randn(D)
    d = torch.randn(D)
    x0 = torch.randn(D)
    def q(x):
        return d * ((g @ x) * (u @ x))
    f0 = q(x0)
    J0 = torch.outer(d, (g @ x0) * u + (u @ x0) * g)
    W = _euler_correct_nodc(J0, f0, x0)
    err_x0 = float((W @ x0 - f0).norm().item())
    # Perpendicular perturbation `delta perp x0`
    delta = torch.randn(D)
    delta = delta - ((delta @ x0) / (x0 @ x0)) * x0
    delta = delta * 1e-3
    err_perp = float((W @ (x0 + delta) - q(x0 + delta)).norm().item()) / float(f0.norm().item())
    assert err_x0 < 1e-5 and err_perp < 1e-5, f"Carrier Jacobian failed: err_x0={err_x0} err_perp={err_perp}"
    # Verify Euler blowup is cured (`W @ x0` vs `J0 @ x0 == 2 * f0`)
    assert abs(float((J0 @ x0).norm().item()) / float(f0.norm().item()) - 2.0) < 1e-5
    print(f"[zt_iter25a SMOKE PASS] Euler-corrected Carrier Jacobian exact (err_x0={err_x0:.1e}, err_perp={err_perp:.1e}, no_dc=0.0) OK!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=True)
    D, dev = engine.D, engine.device
    bench4 = torch.load(str(BENCH_4L_CACHE), map_location="cpu", weights_only=False)
    g0_pkg = torch.load(str(G0_T16_CACHE), map_location="cpu", weights_only=False)
    pmin_g0: Dict[int, torch.Tensor] = g0_pkg["pmin_g0"]

    # Also run ONE super-fast 1-sequence pure-weight MEAN-EMBEDDING (`1` vector = `mean(W_emb)` repeated `T=16`, ZERO tokens!)
    # AND ONE 16-sequence smooth `G0` check? Wait: let's propagate `x_mean_emb = mean(W_emb)` (`[1, 16, D]`) through L=0..28 (~5 seconds!)
    # to test whether the pure-weight `mean(W_emb)` trajectory tracks the real carrier axis `mu_ReasDec`!
    print("[zt_iter25a] Propagating 0-token pure-weight mean(W_emb) trajectory (1x16) through L00..28...", flush=True)
    tm0 = time.time()
    emb_f = engine.embed_tokens.weight.data.float()
    # Two pure-weight 0-token seeds: (a) raw `mean(W_emb)`, (b) top-1 right singular vector of `W_emb` scaled to median token norm!
    emb_rms = float(emb_f.pow(2).sum(dim=-1).sqrt().mean().item())
    v_mean_emb = emb_f.mean(dim=0)
    v_mean_emb_n = v_mean_emb * (emb_rms / float(v_mean_emb.norm().clamp_min(1e-8).item()))
    # Top-1 singular vector of `W_emb` (using covariance `W_emb^T W_emb` -> 0.02s!)
    Ge = (emb_f.T @ emb_f) / float(emb_f.shape[0])
    _, Ve = torch.linalg.eigh(0.5 * (Ge + Ge.T))
    v_top1_emb = Ve[:, -1] * emb_rms
    if float((v_top1_emb @ v_mean_emb).item()) < 0:
        v_top1_emb = -v_top1_emb
    # Stack 3 single-trajectory 0-token pure-weight seeds `[3, 16, D]`: `[raw mean, norm-scaled mean, top1-SV]`!
    X_seeds = torch.stack([v_mean_emb, v_mean_emb_n, v_top1_emb], dim=0).unsqueeze(1).expand(3, 16, D).contiguous()
    h_s = X_seeds.repeat(1, 1, engine.HC).to(dev, dtype=engine.dtype)
    bi_s = torch.zeros((3, 16), dtype=torch.long, device=dev)
    ba_s = torch.ones((3, 16), dtype=torch.long, device=dev)
    seed_m_in: Dict[int, torch.Tensor] = {}
    for L in range(max(PROBE_LAYERS) + 1):
        layer = engine.layers[L]
        pe_s, idx_s, conv_s = engine._make_pos_and_masks(bi_s, ba_s, cache=None)
        a_in, ha, ai = layer.attn_hyper_connection(h_s)
        ao = (
            layer.linear_attn(a_in, cache=None, attention_mask=conv_s)
            if layer.layer_type == "linear_attention"
            else layer.self_attn(a_in, pe_s, attention_mask=idx_s, cache=None)[0]
        )
        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        m_in, hm, mi = layer.mlp_hyper_connection(hpa)
        if L in PROBE_LAYERS:
            seed_m_in[L] = m_in[:, 1:, :].mean(dim=1).float().cpu()  # [3, D]
        if L < max(PROBE_LAYERS):
            rw_f = layer.mlp.gate.weight.float().to(dev)
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            co = eval_true_top8_chunks(chunks_L, mf.float(), rw_f).to(engine.dtype)
            h_s = hm + ((co + sh_o).view(3, 16, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            del chunks_L
        del pe_s, idx_s, conv_s, a_in, ha, ai, ao, hpa, m_in, hm, mi
    del h_s
    torch.cuda.empty_cache()
    print(f"[zt_iter25a] 0-token pure-weight seed trajectories DONE in {time.time()-tm0:.1f}s!", flush=True)

    results: Dict[str, Any] = {}
    for L in PROBE_LAYERS:
        tl = time.time()
        layer = engine.layers[L]
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = layer.mlp.gate.weight.float().to(dev)
        ev_L = bench4["eval_by_L"][L]
        bsplits = {
            "ReasBody": ev_L["x_reas_body"],
            "ReasDec": ev_L["x_reas_dec"],
            "SealedDec": ev_L["x_sealed_dec"],
            "TrivBody": ev_L["x_triv_body"],
        }
        tp_L, mc_L = (0.50, 0.0) if L < 20 else (1.25, 1.28)
        mc_opt = mc_L if mc_L > 0.0 else None

        xg = pmin_g0[L][:3072].to(dev).float()
        yr_c = eval_true_top8_chunks(chunks_L, xg[:2048], rw_f)
        ys_c = eval_chunks_mode(chunks_L, xg[:2048], rw_f, "soft", tp_L, mc_opt, 1.0)
        sc_L = min(10.0, max(0.5, float(yr_c.pow(2).mean().sqrt().clamp_min(1e-6).item()) / float(ys_c.pow(2).mean().sqrt().clamp_min(1e-6).item())))
        del yr_c, ys_c

        y_true = {sp: eval_chunks_mode(chunks_L, xv.to(dev), rw_f, "soft", tp_L, mc_opt, sc_L) for sp, xv in bsplits.items()}
        p_bench = {sp: router_probs_any(xv.to(dev), rw_f, tp_L) for sp, xv in bsplits.items()}
        P_g0 = router_probs_any(xg, rw_f, tp_L)

        # Pure weight-space router basis `V_R_orth [256, 32]` (mode 0 = exact uniform `1/sqrt(256)`!)
        _, V_R_pure = torch.linalg.eigh(0.5 * (rw_f.double() @ rw_f.double().T + (rw_f.double() @ rw_f.double().T).T))
        V_R_pure = V_R_pure.flip(1).float()
        ones_u = torch.full((256, 1), 1.0 / math.sqrt(256.0), dtype=torch.float32, device=dev)
        V_R_orth, _ = torch.linalg.qr(torch.cat([ones_u, V_R_pure], dim=1), mode="reduced")  # [256, 256]

        # ---------------------------------------------------------------------
        # TEST 1: CARRIER-AXIS ALIGNMENT ANATOMY (`cos(mu_ReasDec, v)` + RMS energy along carrier!)
        # ---------------------------------------------------------------------
        xr_b = bsplits["ReasBody"].to(dev).float()
        xr_d = bsplits["ReasDec"].to(dev).float()
        mu_rb = xr_b.mean(dim=0)
        mu_rd = xr_d.mean(dim=0)
        mu_g0 = xg.mean(dim=0)
        Sig_rb = ((xr_b - mu_rb).T @ (xr_b - mu_rb)) / float(xr_b.shape[0])
        Sig_g0 = ((xg - mu_g0).T @ (xg - mu_g0)) / float(xg.shape[0])

        # Pure-weight local direction candidates at layer L:
        # (1) RMSNorm weight `gamma` (post_attention_layernorm or mlp_hyper_connection norm)
        v_gamma = None
        for attr in ("post_attention_layernorm", "input_layernorm"):
            nm_mod = getattr(layer, attr, None)
            if nm_mod is not None and hasattr(nm_mod, "weight"):
                v_gamma = nm_mod.weight.data.float().to(dev)
                break
        if v_gamma is None and hasattr(layer.mlp_hyper_connection, "norm"):
            v_gamma = layer.mlp_hyper_connection.norm.weight.data.float().to(dev)
        # (2) Top-1 left singular vector of `shared_expert.down_proj` (from L-1 if L>0 else L)
        sh_src = engine.layers[max(0, L - 1)].mlp.shared_expert.down_proj.weight.data.float().to(dev)
        u_sh, _, _ = torch.linalg.svd(sh_src, full_matrices=False)
        v_sh_top1 = u_sh[:, 0]
        # (3) Mean router row `mean(R_L)`
        v_r_mean = rw_f.mean(dim=0)
        # (4) Top-1 right singular vector of `R_L`
        _, _, vh_r = torch.linalg.svd(rw_f, full_matrices=False)
        v_r_top1 = vh_r[0]

        def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
            return round(float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()), 4)

        # Energy fraction of `ReasDec` along `mu_rb` vs perpendicular `delta`:
        v_rb_u = mu_rb / mu_rb.norm().clamp_min(1e-8)
        proj_rd = (xr_d @ v_rb_u).unsqueeze(1) * v_rb_u.unsqueeze(0)
        frac_along_carrier = float(proj_rd.pow(2).sum().item() / xr_d.pow(2).sum().clamp_min(1e-12).item())

        carrier_cos = {
            "ReasBody_mean (ceiling)": _cos(mu_rb, mu_rd),
            "G0_T16_mean (0-tok)": _cos(mu_g0, mu_rd),
            "Seed0_raw_mean_emb (0-tok)": _cos(seed_m_in[L][0].to(dev), mu_rd),
            "Seed1_norm_mean_emb (0-tok)": _cos(seed_m_in[L][1].to(dev), mu_rd),
            "Seed2_top1_sv_emb (0-tok)": _cos(seed_m_in[L][2].to(dev), mu_rd),
            "Local_shared_down_u0 (abs)": abs(_cos(v_sh_top1, mu_rd)),
            "Local_router_mean (abs)": abs(_cos(v_r_mean, mu_rd)),
            "Local_router_v0 (abs)": abs(_cos(v_r_top1, mu_rd)),
            "ReasDec_energy_along_mu_rb": round(frac_along_carrier, 4),
            "norm_mu_rd_vs_rms_rd": round(float(mu_rd.norm().item() / xr_d.pow(2).sum(dim=-1).sqrt().mean().clamp_min(1e-8).item()), 4),
        }
        if v_gamma is not None:
            carrier_cos["Local_layernorm_gamma (abs)"] = abs(_cos(v_gamma, mu_rd))

        # ---------------------------------------------------------------------
        # TEST 2 & 3: EXACT FULL-2048D CARRIER-AXIS JACOBIAN CHOIR (`0` REGRESSION, `0` PRUNING!)
        # ---------------------------------------------------------------------
        def _run_carrier_suite(x0_vec: torch.Tensor, tag: str) -> Dict[str, Any]:
            p_x0 = router_probs_any(x0_vec.unsqueeze(0), rw_f, tp_L).squeeze(0)
            W_k32, W_full1, _ = compute_expert_pointwise_carrier_jacobians(
                chunks_L, x0_vec, mc_L, sc_L, V_R_orth[:, :32], p_x0, rw_f, tp_L
            )
            # Check singular-value spectrum of `W_k32[0]` and mean of `W_k32[1:16]` (pure Euclidean SVD!)
            s0 = torch.linalg.svdvals(W_k32[0])
            e0 = s0.pow(2) / s0.pow(2).sum().clamp_min(1e-12)
            s_tail = [torch.linalg.svdvals(W_k32[k]) for k in range(1, 16)]
            e_t256 = float(sum(float(st.pow(2)[:256].sum().item() / st.pow(2).sum().clamp_min(1e-12).item()) for st in s_tail) / 15.0)
            e_t128 = float(sum(float(st.pow(2)[:128].sum().item() / st.pow(2).sum().clamp_min(1e-12).item()) for st in s_tail) / 15.0)

            res_c: Dict[str, Any] = {
                "W0_euclid_sv_energy": {"r64": round(float(e0[:64].sum().item()), 4), "r256": round(float(e0[:256].sum().item()), 4), "r512": round(float(e0[:512].sum().item()), 4)},
                "Wtail_euclid_sv_energy": {"r128": round(e_t128, 4), "r256": round(e_t256, 4)},
                "K1_FullMoE_PtJac (0.16B/40L)": {sp: eval_j_mlp(bsplits[sp].to(dev).float() @ W_full1.T, y_true[sp]) for sp in bsplits},
                "K1_Unif_PtJac (0.16B/40L)": _eval_wk(W_k32[:1], V_R_orth[:, :1], bsplits, p_bench, y_true),
                "K8_PureW_FullRank": _eval_wk(W_k32[:8], V_R_orth[:, :8], bsplits, p_bench, y_true),
                "K16_PureW_FullRank": _eval_wk(W_k32[:16], V_R_orth[:, :16], bsplits, p_bench, y_true),
                "K32_PureW_FullRank": _eval_wk(W_k32[:32], V_R_orth[:, :32], bsplits, p_bench, y_true),
                # `< 2.94B` Budget-Exact SVD-compressed (`W0 full 4.2M` + `15 * rank-256 * 2*2048 = 15.7M` -> `0.80B/40L`!)
                "K16_PureW_r256_0.80B_40L": _eval_wk(_svd_compress_wk(W_k32[:16], 256), V_R_orth[:, :16], bsplits, p_bench, y_true),
                "K32_PureW_r128_0.82B_40L": _eval_wk(_svd_compress_wk(W_k32[:32], 128), V_R_orth[:, :32], bsplits, p_bench, y_true),
            }
            del W_k32, W_full1
            return res_c

        # Run on (a) Diagnostic Ceiling `mu_rb`, (b) 0-Token `mu_g0`, (c) 0-Token `Seed1_norm_mean_emb`!
        suite_rb = _run_carrier_suite(mu_rb, "ReasBody_Ceil")
        suite_g0 = _run_carrier_suite(mu_g0, "G0_T16_0Tok")
        suite_s1 = _run_carrier_suite(seed_m_in[L][1].to(dev), "Seed1_MeanEmb_0Tok")

        # Also test Euler-corrected Gaussian Stein `K=1` (`23B`'s `W0_stein_all` FIXED!) for BOTH `ReasBody` and `0-Token G0_T16`!
        W_st_rb = compute_euler_stein_k1(chunks_L, mu_rb, Sig_rb, mc_L, sc_L, p_bench["ReasBody"].mean(dim=0), rw_f, tp_L, xr_b, p_bench["ReasBody"])
        W_st_g0 = compute_euler_stein_k1(chunks_L, mu_g0, Sig_g0, mc_L, sc_L, P_g0.mean(dim=0), rw_f, tp_L, xg[:2048], P_g0[:2048])
        stein_fixed = {
            "EulerFixed_Stein_K1_ReasBodyCeil (0.16B/40L)": {sp: eval_j_mlp(bsplits[sp].to(dev).float() @ W_st_rb.T, y_true[sp]) for sp in bsplits},
            "EulerFixed_Stein_K1_G0T16_0Tok (0.16B/40L)": {sp: eval_j_mlp(bsplits[sp].to(dev).float() @ W_st_g0.T, y_true[sp]) for sp in bsplits},
        }
        del W_st_rb, W_st_g0

        results[f"L{L:02d}"] = {
            "carrier_alignment": carrier_cos,
            "carrier_jacobian_ReasBodyCeil": suite_rb,
            "carrier_jacobian_G0T16_0Tok": suite_g0,
            "carrier_jacobian_Seed1_0Tok": suite_s1,
            "euler_fixed_stein_K1": stein_fixed,
        }

        print(f"\n  [L{L:02d} T={tp_L} cap={mc_L}] ({time.time()-tl:.1f}s)", flush=True)
        print(f"    [CarrierCos] {carrier_cos}", flush=True)
        print(f"    [RB-Ceil] K1_Pt={suite_rb['K1_FullMoE_PtJac (0.16B/40L)']['ReasDec']:.3f}(SD:{suite_rb['K1_FullMoE_PtJac (0.16B/40L)']['SealedDec']:.3f}) | K1_Stein={stein_fixed['EulerFixed_Stein_K1_ReasBodyCeil (0.16B/40L)']['ReasDec']:.3f}(SD:{stein_fixed['EulerFixed_Stein_K1_ReasBodyCeil (0.16B/40L)']['SealedDec']:.3f}) | K16_Full={suite_rb['K16_PureW_FullRank']['ReasDec']:.3f} | K16_r256(0.80B)={suite_rb['K16_PureW_r256_0.80B_40L']['ReasDec']:.3f}(SD:{suite_rb['K16_PureW_r256_0.80B_40L']['SealedDec']:.3f}) | K32_Full={suite_rb['K32_PureW_FullRank']['ReasDec']:.3f}", flush=True)
        print(f"    [G0-0Tok] K1_Pt={suite_g0['K1_FullMoE_PtJac (0.16B/40L)']['ReasDec']:.3f}(SD:{suite_g0['K1_FullMoE_PtJac (0.16B/40L)']['SealedDec']:.3f}) | K1_Stein={stein_fixed['EulerFixed_Stein_K1_G0T16_0Tok (0.16B/40L)']['ReasDec']:.3f}(SD:{stein_fixed['EulerFixed_Stein_K1_G0T16_0Tok (0.16B/40L)']['SealedDec']:.3f}) | K16_r256(0.80B)={suite_g0['K16_PureW_r256_0.80B_40L']['ReasDec']:.3f}(SD:{suite_g0['K16_PureW_r256_0.80B_40L']['SealedDec']:.3f})", flush=True)
        print(f"    [S1-0Tok] K1_Pt={suite_s1['K1_FullMoE_PtJac (0.16B/40L)']['ReasDec']:.3f}(SD:{suite_s1['K1_FullMoE_PtJac (0.16B/40L)']['SealedDec']:.3f}) | K16_r256(0.80B)={suite_s1['K16_PureW_r256_0.80B_40L']['ReasDec']:.3f}(SD:{suite_s1['K16_PureW_r256_0.80B_40L']['SealedDec']:.3f})", flush=True)
        del chunks_L
        torch.cuda.empty_cache()

    out_p = out_dir / "zt_iter25a_carrier_jacobian_choir_xray.json"
    _atomic_json_save(
        {
            "phase": "zt_iter25a_carrier_jacobian_choir_xray",
            "external_datasets_used": 0,
            "dreams_used": 0,
            "tokens_used": 0,
            "regression_used": 0,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "layers_4L": results,
        },
        out_p,
    )
    print(f"\n[zt_iter25a] COMPLETE in {(time.time()-t0)/60:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
