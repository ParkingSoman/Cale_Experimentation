#!/usr/bin/env python3
"""ZT-Iter 23A: Exact Algebraic Compression of the `99.94%` Smooth Degree-2 Choir + Disjoint `QKVZ + HCOnly` Zero-Dreaming Backbone SVD (`0` Human Data, `0` Dreams, `0` SGD, ~4 Min!).

Builds directly on our `ZT-Iter 22A` breakthrough (`S3_Deg2 = 0.996–0.9994` across ALL 4 layers with 0 regression!)
and the exact compression bridge:
  1. **TEST 1 — Disjoint Zero-Dreaming Backbone SVD (`G1_FullVocab_WGraph` on `QKVZ_995` + `HCOnly_995`, `pos >= 0`):**
     Verifies whether stacking `HCOnly_995` (`ahc_down, ahc_up, mhc_down, mhc_up` — sink-inclusive `pos >= 0`!)
     on top of our proven `G1_QKVZ_995` (`-0.317B`) frees **`~0.48B+` honest parameters** (`2.07B -> ~1.58B`!)
     with **ZERO dreams, ZERO human data, and ZERO accuracy drop** on Teacher & `L10–39` RCM!

  2. **TEST 2 — Exact Parity & Router-Rank Anatomy of the `99.94%` `S3_Deg2` Smooth Choir (`L04, L15, L20, L28`):**
     Splits `S3_Deg2(x) = sum_e p_e(x) [ L_e(x) + Q_e(x) + C_e(x) ]` algebraically into:
       - `L` (Degree-1 Odd Linear), `Q` (Degree-2 Even Quadratic `a1 * (g·x)(u·x)`), `C` (Degree-3 Odd Cubic `a2 * (g·x)^2(u·x)`),
       - `L + Q` (Pure Degree-1 + Degree-2 — ZERO Cubic, ZERO SiLU!),
       - **Router-Weighted Functional Compression (`K = 1, 8, 16, 32, 64` expert modes from `G1_FullVocab_WGraph` `p_e(x)`!)**:
         How much of the `99.94%` choir survives when all `256` experts collapse to `K = 1, 8, 16, 32, 64` router-weighted functional modes?!

  3. **TEST 3 — Exact Algebraic Eigendecomposition of the 131,072-Neuron Summed Quadratic Tensor `S_k` (`0` Regression!):**
     For the summed quadratic form `Q_bar(L z) = sum_{e,c} w_{e,c} d_{e,c} (g_tilde·z)(u_tilde·z)` (ALL 131,072 neurons summed algebraically!),
     measures the exact eigenvalue spectrum & `< 3B` compression R² of:
       - `Q_bar` (static mean-router quadratic tensor summed over all 131,072 neurons -> rank-`m` eigendecomp per output mode!)
       - **`Pristine Top-M + W_0` vs `Pristine Top-M + W_0 + Algebraic Q_dropped` (summing ALL 95% dropped neurons' even-parity quadratic choir algebraically — ZERO regression patching!)**!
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

from core_operators import LowRankLinear, load_rcm_core_file  # noqa: E402
from frontier_smooth_oracle_xray import eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter18a_backbone_svd_xray import eval_probes_fast, factorize_weight_svd, get_bb_linear_map  # noqa: E402
from zt_iter19a_pure_geometry_zero_dream_xray import (  # noqa: E402
    BENCH_4L_CACHE,
    PROBE_LAYERS,
    build_analytic_vocab_sigma_points,
    build_zero_dream_weight_graph_tokens,
    eval_j_mlp,
)


@torch.no_grad()
def build_zero_token_continuous_t16_flows(
    emb_w: torch.Tensor,     # [V, D]
    n_seqs: int = 192,
    seq_len: int = 16,
    rho: float = 0.5,        # gentle temporal correlation across T=16 so DeltaNet conv1d & Attention mix smoothly!
    seed: int = 230,
) -> torch.Tensor:
    """Literally 0 discrete tokens! Generates `[n_seqs, seq_len, D]` continuous flows strictly from `(mu_0, Sigma_0)` of `W_emb`."""
    Ef = emb_w.float()
    mu0 = Ef.mean(dim=0, keepdim=True)
    Ec = Ef - mu0
    cov0 = (Ec.T @ Ec) / float(Ef.shape[0])
    ev, V = torch.linalg.eigh(0.5 * (cov0 + cov0.T))
    L_half = ((V * ev.clamp_min(1e-8).sqrt().unsqueeze(0)) @ V.T).cpu()
    mu0_c = mu0.cpu()
    D = int(Ef.shape[1])
    gen = torch.Generator(device="cpu").manual_seed(seed)
    Z = torch.randn((n_seqs, seq_len, D), generator=gen, dtype=torch.float32)
    # Continuous AR(1) flow in unit sphere: `U_t = rho * U_{t-1} + sqrt(1-rho^2) * Z_t` -> EXACT marginal `N(mu_0, Sigma_0)` at every t!
    U = torch.empty_like(Z)
    U[:, 0, :] = Z[:, 0, :]
    s_in = math.sqrt(max(1.0 - rho * rho, 1e-6))
    for t in range(1, seq_len):
        U[:, t, :] = rho * U[:, t - 1, :] + s_in * Z[:, t, :]
    return (mu0_c.unsqueeze(0) + torch.matmul(U, L_half)).contiguous()


@torch.no_grad()
def eval_deg2_parity_and_router_rank(
    chunks_L: List[Dict[str, torch.Tensor]],
    rw_f: torch.Tensor,
    x_g1: torch.Tensor,         # [N_g1, D] zero-dreaming G1 Full-Vocab activations at layer L!
    bench_splits: Dict[str, torch.Tensor],
    chart_temp: float,
    mcap: float,
    sc_L: float,
) -> Dict[str, Any]:
    """Exact Parity Split (`L` vs `Q` vs `C`), Router-Weighted Functional Rank (`K=1,8,16,32,64`), AND Summed Quadratic Tensor Spectrum!"""
    dev = rw_f.device
    D = int(rw_f.shape[1])
    mc_opt = float(mcap) if mcap > 0.0 else None

    gh_x, gh_w = np.polynomial.hermite.hermgauss(16)
    z_nodes = torch.tensor(gh_x * math.sqrt(2.0), dtype=torch.float32, device=dev)
    z_weights = torch.tensor(gh_w / math.sqrt(math.pi), dtype=torch.float32, device=dev)

    def _silu_derivs(z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sig = torch.sigmoid(z)
        f0 = z * sig
        f1 = sig * (1.0 + z * (1.0 - sig))
        f2 = sig * (1.0 - sig) * (2.0 + z * (1.0 - 2.0 * sig))
        if mcap > 0.0:
            c = float(mcap)
            pos = f0 > 0.0
            th = torch.tanh(f0 / c)
            sech2 = 1.0 - th * th
            return torch.where(pos, c * th, f0), torch.where(pos, sech2 * f1, f1), torch.where(pos, sech2 * f2 - (2.0 / c) * th * sech2 * (f1 * f1), f2)
        return f0, f1, f2

    # Compute exact G1 zero-dreaming `(mu_g1, Sigma_g1)` + exact router functional SVD `P_g1 = U_p S_p V_p^T`!
    xg = x_g1.to(dev).float()
    mu_g = xg.mean(dim=0)
    xc = xg - mu_g.unsqueeze(0)
    Sig_g = ((xc.T @ xc) / float(xg.shape[0])).float()

    P_g1 = router_probs_any(xg, rw_f, chart_temp)  # [N_g1, 256]
    p_bar = P_g1.mean(dim=0)                        # [256]
    # Exact router functional basis `V_p [256, 256]` (columns = top right singular vectors of `P_g1`!)
    Gp = (P_g1.double().T @ P_g1.double()) / float(P_g1.shape[0])
    ev_p, V_p = torch.linalg.eigh(0.5 * (Gp + Gp.T))
    ev_p = ev_p.clamp_min(0.0).flip(0)
    V_p = V_p.flip(1).float()                       # [256, 256] orthonormal router functional modes!
    p_en = ev_p / ev_p.sum().clamp_min(1e-12)
    router_energy = {f"top{k}": round(float(p_en[:k].sum().item()), 4) for k in (1, 8, 16, 32, 64)}

    # Ground-truth exact smooth targets on UNSEEN reasoning & trivia splits
    y_true = {k: eval_chunks_mode(chunks_L, xv.to(dev), rw_f, "soft", chart_temp, mc_opt, sc_L) for k, xv in bench_splits.items()}
    p_bench = {k: router_probs_any(xv.to(dev), rw_f, chart_temp) for k, xv in bench_splits.items()}

    # Pre-project router probs onto top-K functional modes: `p_proj_K(x) = p(x) @ V_p[:, :K] @ V_p[:, :K].T`
    Ks = (1, 8, 16, 32, 64)
    p_bench_K = {K: {sp: (p_bench[sp] @ V_p[:, :K]) @ V_p[:, :K].T for sp in bench_splits} for K in Ks}

    # Accumulators across all 131,072 neurons!
    y_lin = {sp: torch.zeros_like(y_true[sp]) for sp in bench_splits}
    y_quad = {sp: torch.zeros_like(y_true[sp]) for sp in bench_splits}
    y_cub = {sp: torch.zeros_like(y_true[sp]) for sp in bench_splits}
    y_lq_K = {K: {sp: torch.zeros_like(y_true[sp]) for sp in bench_splits} for K in Ks}
    y_s3_K = {K: {sp: torch.zeros_like(y_true[sp]) for sp in bench_splits} for K in Ks}

    # Also compute the exact summed static-router quadratic tensor `Q_bar(x) = sum_{e,c} p_bar_e * a1 * d (g·x)(u·x)`
    # projected onto top-64 output directions `U_out` to measure its EXACT symmetric-matrix eigenvalue rank!
    # First get top-64 output modes of `y_true["ReasBody"]` (diagnostic only!) -> OR pure `G1` output covariance!
    y_g1_sm = eval_chunks_mode(chunks_L, xg[:4096], rw_f, "soft", chart_temp, mc_opt, sc_L)
    Gy_g1 = (y_g1_sm.double().T @ y_g1_sm.double()) / float(y_g1_sm.shape[0])
    _, Vy_g1 = torch.linalg.eigh(0.5 * (Gy_g1 + Gy_g1.T))
    U_out64 = Vy_g1[:, -64:].float()                # [D, 64] top-64 ZERO-DREAMING output modes!
    del y_g1_sm, Gy_g1

    # Whitening factor `L_in = Sig_g^{1/2}` (`[D, D]`) for exact input-whitened quadratic matrices `S_k [64, D, D]`!
    ei_g, Vi_g = torch.linalg.eigh(0.5 * (Sig_g.double() + Sig_g.double().T))
    L_in = ((Vi_g * ei_g.clamp_min(1e-8).sqrt().unsqueeze(0)) @ Vi_g.T).float()
    S_quad64 = torch.zeros((64, D, D), dtype=torch.float32, device=dev)

    for ch in chunks_L:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        gf = ch["g_full"].float()                    # [E_c, 512, D]
        uf = ch["u_full"].float()                    # [E_c, 512, D]
        df = ch["dn_full"].float() * float(sc_L)     # [E_c, D, 512]

        # Exact Gauss-Hermite expansion of `SiLU(z) = c0 + c1 * z + c2 * z^2` on `z ~ N(mg, sg^2)`!
        mg = torch.einsum("ecd,d->ec", gf, mu_g)
        sg = (torch.einsum("ecd,dk->eck", gf, Sig_g) * gf).sum(dim=-1).clamp_min(1e-8).sqrt()
        zg = mg.unsqueeze(-1) + sg.unsqueeze(-1) * z_nodes.view(1, 1, 16)
        f0, f1, f2 = _silu_derivs(zg)
        w16 = z_weights.view(1, 1, 16)
        E_f0 = (f0 * w16).sum(dim=-1)
        E_f1 = (f1 * w16).sum(dim=-1)
        E_f2 = (f2 * w16).sum(dim=-1)
        # Convert orthogonal Hermite `{1, (z-m)/s, ((z-m)/s)^2 - 1}` into monomials `{1, z, z^2}`:
        # `SiLU_deg2(z) = c0 + c1 * z + c2 * z^2` (exact identity!)
        c2 = 0.5 * E_f2
        c1 = E_f1 - mg * E_f2
        c0 = E_f0 - mg * E_f1 + 0.5 * (mg * mg - sg * sg) * E_f2

        # Accumulate summed input-whitened quadratic matrices `S_quad64[k] = sum_{e,c} p_bar_e * c1 * (U_out[:,k]^T d) * sym(L^T g (L^T u)^T)`!
        # Shape: `d_proj = einsum("edc,dk->ekc", df, U_out64)` -> `[E_c, 64, 512]`
        d_proj = torch.einsum("edc,dk->ekc", df, U_out64) * (p_bar[e0:e1].view(-1, 1, 1) * c1.unsqueeze(1))
        # Reshape across `(E_c * 512)` neurons!
        W_k = d_proj.permute(1, 0, 2).reshape(64, -1)           # [64, N_c]
        gt = (gf.reshape(-1, D) @ L_in)                         # [N_c, D]
        ut = (uf.reshape(-1, D) @ L_in)                         # [N_c, D]
        # `S_quad64[k] += sum_n W_k[k, n] * 0.5 * (gt[n] ut[n]^T + ut[n] gt[n]^T)`
        # Chunk over k=64 in 8-groups for low VRAM!
        for k0 in range(0, 64, 16):
            k1 = min(k0 + 16, 64)
            M_gu = torch.einsum("kn,nd,nj->kdj", W_k[k0:k1], gt, ut)
            S_quad64[k0:k1].add_(0.5 * (M_gu + M_gu.transpose(-1, -2)))
        del d_proj, W_k, gt, ut

        # Accumulate exact parity splits & Top-K router-projected predictions on all unseen splits!
        for sp, xv_cpu in bench_splits.items():
            xv = xv_cpu.to(dev).float()
            gx = torch.einsum("nd,ecd->nec", xv, gf)
            ux = torch.einsum("nd,ecd->nec", xv, uf)
            h_l = c0.unsqueeze(0) * ux
            h_q = c1.unsqueeze(0) * (gx * ux)
            h_c = c2.unsqueeze(0) * (gx * gx * ux)
            # Per-expert outputs `[N, E_c, D]` via bmm/einsum
            ye_l = torch.einsum("nec,edc->ned", h_l, df)
            ye_q = torch.einsum("nec,edc->ned", h_q, df)
            ye_c = torch.einsum("nec,edc->ned", h_c, df)
            ye_lq = ye_l + ye_q
            ye_s3 = ye_lq + ye_c

            pv = p_bench[sp][:, e0:e1]
            y_lin[sp].add_(torch.einsum("ne,ned->nd", pv, ye_l))
            y_quad[sp].add_(torch.einsum("ne,ned->nd", pv, ye_q))
            y_cub[sp].add_(torch.einsum("ne,ned->nd", pv, ye_c))
            for K in Ks:
                pvk = p_bench_K[K][sp][:, e0:e1]
                y_lq_K[K][sp].add_(torch.einsum("ne,ned->nd", pvk, ye_lq))
                y_s3_K[K][sp].add_(torch.einsum("ne,ned->nd", pvk, ye_s3))
            del gx, ux, h_l, h_q, h_c, ye_l, ye_q, ye_c, ye_lq, ye_s3
        del gf, uf, df

    # Measure exact eigenvalue compressibility of the summed 131,072-neuron quadratic matrices `S_quad64 [64, D, D]`!
    eig_en_8, eig_en_16, eig_en_32, eig_en_64 = [], [], [], []
    eff_ranks_q = []
    for k in range(64):
        sv = torch.linalg.eigvalsh(S_quad64[k]).abs().sort(descending=True).values
        s2 = sv.pow(2)
        tot = float(s2.sum().clamp_min(1e-12).item())
        eig_en_8.append(float(s2[:8].sum().item()) / tot)
        eig_en_16.append(float(s2[:16].sum().item()) / tot)
        eig_en_32.append(float(s2[:32].sum().item()) / tot)
        eig_en_64.append(float(s2[:64].sum().item()) / tot)
        p_s = s2 / tot
        eff_ranks_q.append(float(torch.exp(-(p_s * p_s.clamp_min(1e-12).log()).sum()).item()))
    del S_quad64

    return {
        "router_functional_energy_G1": router_energy,
        "summed_131k_quad_S64_spectrum": {
            "mean_eff_rank": round(sum(eff_ranks_q) / 64.0, 2),
            "top8_energy": round(sum(eig_en_8) / 64.0, 4),
            "top16_energy": round(sum(eig_en_16) / 64.0, 4),
            "top32_energy": round(sum(eig_en_32) / 64.0, 4),
            "top64_energy": round(sum(eig_en_64) / 64.0, 4),
        },
        "parity_split": {
            "Lin_Only": {sp: eval_j_mlp(y_lin[sp], y_true[sp]) for sp in bench_splits},
            "Quad_Only": {sp: eval_j_mlp(y_quad[sp], y_true[sp]) for sp in bench_splits},
            "Cubic_Only": {sp: eval_j_mlp(y_cub[sp], y_true[sp]) for sp in bench_splits},
            "Lin_Plus_Quad_NoCubic": {sp: eval_j_mlp(y_lin[sp] + y_quad[sp], y_true[sp]) for sp in bench_splits},
            "Full_S3_Deg2": {sp: eval_j_mlp(y_lin[sp] + y_quad[sp] + y_cub[sp], y_true[sp]) for sp in bench_splits},
        },
        "router_rank_K_LinPlusQuad": {f"K{K}": {sp: eval_j_mlp(y_lq_K[K][sp], y_true[sp]) for sp in bench_splits} for K in Ks},
        "router_rank_K_Full_S3": {f"K{K}": {sp: eval_j_mlp(y_s3_K[K][sp], y_true[sp]) for sp in bench_splits} for K in Ks},
    }


def run_smoke_test() -> None:
    set_exact_det_autograd()
    # Verify exact algebraic identity `SiLU(z) - SiLU(-z) == z` (for packing pure quadratic `(a·x)(b·x)` into `UniSwiGLUCoreOp`!)
    z = torch.linspace(-6.0, 6.0, 1001)
    err = float(((F.silu(z) - F.silu(-z)) - z).abs().max().item())
    assert err < 1e-6, f"Identity failed: {err}"
    # Verify Hermite-to-monomial conversion `c0 + c1*z + c2*z^2` matches orthogonal Hermite form identically!
    mg, sg, e0, e1, e2 = 0.3, 1.2, 0.5, 0.6, 0.2
    h1 = (z - mg) / sg
    h2 = h1 * h1 - 1.0
    p_orth = e0 + (sg * e1) * h1 + 0.5 * (sg * sg * e2) * h2
    c2 = 0.5 * e2
    c1 = e1 - mg * e2
    c0 = e0 - mg * e1 + 0.5 * (mg * mg - sg * sg) * e2
    p_mono = c0 + c1 * z + c2 * z * z
    err2 = float((p_orth - p_mono).abs().max().item())
    assert err2 < 1e-5, f"Monomial conversion mismatch: {err2}"
    print(f"[zt_iter23a SMOKE PASS] SiLU(z)-SiLU(-z)==z err={err:.1e} | Hermite-to-monomial err={err2:.1e} OK!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    ap.add_argument("--base_ckpt", type=str, default="/content/zt_out/rcm_zt_iter15b_ep_superteacher_240seq_40L_40L.safetensors")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=True)
    R, D, dev = engine.R, engine.D, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    bench4 = torch.load(str(BENCH_4L_CACHE), map_location="cpu", weights_only=False)
    base_ops_cpu, _ = load_rcm_core_file(Path(args.base_ckpt), dtype=engine.dtype)
    base_ops_gpu = [op.to(dev).eval() for op in base_ops_cpu]
    orig_linears = [get_bb_linear_map(engine.layers[L]) for L in range(R)]

    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = []
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        lp_list.append(len(s) - 1)

    # =========================================================================
    # PHASE 1A: LITERALLY 0-TOKEN `G0_T16` CONTINUOUS `(mu_0, Sigma_0)` FLOW (~45s!)
    # =========================================================================
    print("\n=== [PHASE 1A: LITERALLY 0-TOKEN G0_T16 CONTINUOUS SIGMA_0 FLOW (0 TOKENS, 0 DREAMS!)] ===", flush=True)
    t0c = time.time()
    X_t16 = build_zero_token_continuous_t16_flows(engine.embed_tokens.weight.data, n_seqs=192, seq_len=16, rho=0.5, seed=230)
    bs_c = 32
    hc0_buf = [X_t16[i0 : min(i0 + bs_c, 192)].repeat(1, 1, engine.HC).to(torch.float16).cpu() for i0 in range(0, 192, bs_c)]
    grams_ain_g0: List[torch.Tensor] = []
    grams_hc_g0: List[Dict[str, torch.Tensor]] = [{} for _ in range(R)]
    pmin_g0: Dict[int, torch.Tensor] = {}

    for L in range(R):
        layer = engine.layers[L]
        rw_f = layer.mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev) if L < R - 1 else None
        mp = orig_linears[L]
        G_a = torch.zeros((D, D), dtype=torch.float64, device=dev)
        hc_names = [nm for nm in ("ahc_down", "ahc_up", "mhc_down", "mhc_up") if nm in mp]
        G_hc_loc = {nm: torch.zeros((int(mp[nm][2].in_features), int(mp[nm][2].in_features)), dtype=torch.float64, device=dev) for nm in hc_names}
        hooks = []
        for nm in hc_names:
            def _mk_hk0(k_nm: str):
                def _hk(_m, inp):
                    x_in = inp[0].detach().reshape(-1, int(inp[0].shape[-1])).double()
                    G_hc_loc[k_nm].addmm_(x_in.T, x_in)
                return _hk
            hooks.append(mp[nm][2].register_forward_pre_hook(_mk_hk0(nm)))
        m_cap = []
        try:
            for k, i0 in enumerate(range(0, 192, bs_c)):
                i1 = min(i0 + bs_c, 192)
                bs_k = i1 - i0
                bi = torch.zeros((bs_k, 16), dtype=torch.long, device=dev)
                ba = torch.ones((bs_k, 16), dtype=torch.long, device=dev)
                pe_b, idx_b, conv_b = engine._make_pos_and_masks(bi, ba, cache=None)
                h = hc0_buf[k].to(dev, dtype=engine.dtype)
                a_in, ha, ai = layer.attn_hyper_connection(h)
                av = a_in[:, 1:, :].reshape(-1, D).double()
                G_a.addmm_(av.T, av)
                ao = (
                    layer.linear_attn(a_in, cache=None, attention_mask=conv_b)
                    if layer.layer_type == "linear_attention"
                    else layer.self_attn(a_in, pe_b, attention_mask=idx_b, cache=None)[0]
                )
                hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
                m_in, hm, mi = layer.mlp_hyper_connection(hpa)
                if L in PROBE_LAYERS:
                    m_cap.append(m_in[:, 1:, :].reshape(-1, D).float().cpu())
                if L < R - 1:
                    assert chunks_L is not None
                    mf = m_in.reshape(-1, D)
                    sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                    co = eval_true_top8_chunks(chunks_L, mf.float(), rw_f).to(engine.dtype)
                    hc0_buf[k] = (hm + ((co + sh_o).view(bs_k, 16, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)).to(torch.float16).cpu()
                del bi, ba, pe_b, idx_b, conv_b, h, a_in, ha, ai, ao, hpa, m_in, hm, mi
        finally:
            for hk in hooks:
                hk.remove()
        grams_ain_g0.append(G_a.float().cpu())
        for nm in hc_names:
            grams_hc_g0[L][nm] = G_hc_loc[nm].float().cpu()
        if L in PROBE_LAYERS:
            pmin_g0[L] = torch.cat(m_cap, dim=0)
        del G_a, G_hc_loc, chunks_L
        torch.cuda.empty_cache()
    del hc0_buf, X_t16
    print(f"[zt_iter23a] LITERALLY 0-TOKEN G0_T16 propagation DONE in {time.time()-t0c:.1f}s!", flush=True)

    # =========================================================================
    # PHASE 1B: PROPAGATE `G1_FullVocab_WGraph` (`0` DREAMS!) — COLLECT `QKVZ`, `HC (pos>=0!)`, AND `m_in` ON 4 PROBE LAYERS!
    # =========================================================================
    print("\n=== [PHASE 1: ZERO-DREAMING G1_FullVocab_WGraph PROPAGATION FOR QKVZ + HCOnly (pos>=0) + 4L CHOIR!] ===", flush=True)
    tp0 = time.time()
    ids_g1, am_g1, lens_g1, skips_g1 = build_zero_dream_weight_graph_tokens(
        engine.embed_tokens.weight.data, engine.lm_head_weight.data, tok, engine.V, n_seqs=192, seq_len=64, chat_frame=False, seed=19
    )
    bs_c = 32
    hc_buf = [
        engine.embed_tokens(ids_g1[i0 : min(i0 + bs_c, 192)].to(dev)).repeat(1, 1, engine.HC).to(torch.float16).cpu()
        for i0 in range(0, 192, bs_c)
    ]
    grams_ain: List[torch.Tensor] = []
    grams_hc: List[Dict[str, torch.Tensor]] = [{} for _ in range(R)]
    pmin_g1: Dict[int, torch.Tensor] = {}

    for L in range(R):
        layer = engine.layers[L]
        rw_f = layer.mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev) if L < R - 1 else None
        mp = orig_linears[L]

        G_a = torch.zeros((D, D), dtype=torch.float64, device=dev)
        hc_names = [nm for nm in ("ahc_down", "ahc_up", "mhc_down", "mhc_up") if nm in mp]
        G_hc_loc = {nm: torch.zeros((int(mp[nm][2].in_features), int(mp[nm][2].in_features)), dtype=torch.float64, device=dev) for nm in hc_names}
        hooks = []
        for nm in hc_names:
            def _mk_hk(k_nm: str):
                def _hk(_m, inp):
                    # Sink-inclusive `pos >= 0` (ALL tokens!) — critical for lossless `HCOnly 0.995`!
                    x_in = inp[0].detach().reshape(-1, int(inp[0].shape[-1])).double()
                    G_hc_loc[k_nm].addmm_(x_in.T, x_in)
                return _hk
            hooks.append(mp[nm][2].register_forward_pre_hook(_mk_hk(nm)))

        m_cap = []
        try:
            for k, i0 in enumerate(range(0, 192, bs_c)):
                i1 = min(i0 + bs_c, 192)
                bs_k = i1 - i0
                bi, ba = ids_g1[i0:i1].to(dev), am_g1[i0:i1].to(dev)
                pe_b, idx_b, conv_b = engine._make_pos_and_masks(bi, ba, cache=None)
                h = hc_buf[k].to(dev, dtype=engine.dtype)
                if L == 1 and engine.ple_absorber is not None:
                    h = h + engine.ple_absorber(bi, h, engine.embed_tokens.weight).to(engine.dtype)
                a_in, ha, ai = layer.attn_hyper_connection(h)
                for j in range(bs_k):
                    lp, sk = lens_g1[i0 + j], skips_g1[i0 + j]
                    if lp > sk:
                        av = a_in[j, sk:lp].double()
                        G_a.addmm_(av.T, av)
                ao = (
                    layer.linear_attn(a_in, cache=None, attention_mask=conv_b)
                    if layer.layer_type == "linear_attention"
                    else layer.self_attn(a_in, pe_b, attention_mask=idx_b, cache=None)[0]
                )
                hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
                m_in, hm, mi = layer.mlp_hyper_connection(hpa)
                if L in PROBE_LAYERS:
                    for j in range(bs_k):
                        lp, sk = lens_g1[i0 + j], skips_g1[i0 + j]
                        if lp > sk:
                            m_cap.append(m_in[j, sk:lp].float().cpu())
                if L < R - 1:
                    assert chunks_L is not None
                    mf = m_in.reshape(-1, D)
                    sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                    co = eval_true_top8_chunks(chunks_L, mf.float(), rw_f).to(engine.dtype)
                    hc_buf[k] = (hm + ((co + sh_o).view(bs_k, 64, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)).to(torch.float16).cpu()
                del bi, ba, pe_b, idx_b, conv_b, h, a_in, ha, ai, ao, hpa, m_in, hm, mi
        finally:
            for hk in hooks:
                hk.remove()
        grams_ain.append(G_a.float().cpu())
        for nm in hc_names:
            grams_hc[L][nm] = G_hc_loc[nm].float().cpu()
        if L in PROBE_LAYERS:
            pmin_g1[L] = torch.cat(m_cap, dim=0)
        del G_a, G_hc_loc, chunks_L
        torch.cuda.empty_cache()
    del hc_buf
    print(f"[zt_iter23a] G1 propagation + QKVZ/HC Grams DONE in {time.time()-tp0:.1f}s!", flush=True)

    # =========================================================================
    # TEST 1: DISJOINT 0-TOKEN (`G0_T16`) vs 0-DREAM (`G1`) `QKVZ_995 + HCOnly_995` BACKBONE SVD!
    # =========================================================================
    print("\n=== [TEST 1: 0-TOKEN (G0_T16) vs 0-DREAM (G1) DISJOINT QKVZ_995 + HCOnly_995 BACKBONE SVD!] ===", flush=True)
    svd_tab: Dict[str, Any] = {}
    for cname, g_a_src, g_h_src, mod_set, e_keep in (
        ("G0_T16_0Tok_QKVZ_995", grams_ain_g0, grams_hc_g0, {"in_proj_qkv", "in_proj_z", "q_proj"}, 0.995),
        ("G0_T16_0Tok_QKVZ995_HC995", grams_ain_g0, grams_hc_g0, {"in_proj_qkv", "in_proj_z", "q_proj", "ahc_down", "ahc_up", "mhc_down", "mhc_up"}, 0.995),
        ("G1_HCOnly_995", grams_ain, grams_hc, {"ahc_down", "ahc_up", "mhc_down", "mhc_up"}, 0.995),
        ("G1_QKVZ995_Plus_HC995", grams_ain, grams_hc, {"in_proj_qkv", "in_proj_z", "q_proj", "ahc_down", "ahc_up", "mhc_down", "mhc_up"}, 0.995),
        ("G1_QKVZ995_Plus_HC990", grams_ain, grams_hc, {"in_proj_qkv", "in_proj_z", "q_proj", "ahc_down", "ahc_up", "mhc_down", "mhc_up"}, 0.990),
    ):
        tc = time.time()
        for L in range(R):
            for nm, (parent, attr, lin) in orig_linears[L].items():
                setattr(parent, attr, lin)
        saved_tot, repl_cnt = 0, 0
        for L in range(R):
            for nm, (parent, attr, lin) in orig_linears[L].items():
                if nm not in mod_set:
                    continue
                Gx = g_h_src[L][nm].to(dev) if nm in g_h_src[L] else g_a_src[L].to(dev)
                e_use = 0.995 if (nm in ("in_proj_qkv", "in_proj_z", "q_proj") and "QKVZ995" in cname) else e_keep
                fac = factorize_weight_svd(lin.weight.data, energy_keep=e_use, G_x=Gx)
                if fac is not None:
                    Bf, Af, _, sv = fac
                    setattr(parent, attr, LowRankLinear(Bf.to(dev, dtype=engine.dtype), Af.to(dev, dtype=engine.dtype)))
                    saved_tot += sv
                    repl_cnt += 1
        s_t = eval_probes_fast(engine, None, set(), probes, ids_p, am_p, lp_list)
        s_r = eval_probes_fast(engine, base_ops_gpu, set(range(10, 40)), probes, ids_p, am_p, lp_list)
        ot, or30 = s_t["overall_reasoning"], s_r["overall_reasoning"]
        print(
            f"  [{cname:26s}] saved={saved_tot/1e9:.4f}B repl={repl_cnt:3d} "
            f"| Teach: ch={ot['choice_acc']:.3f} t1={ot['top1_acc']:.3f} p={ot['mean_prob']:.3f} m={ot['mean_margin']:+.2f} "
            f"| L10-39: ch={or30['choice_acc']:.3f} t1={or30['top1_acc']:.3f} p={or30['mean_prob']:.3f} ({time.time()-tc:.1f}s)",
            flush=True,
        )
        svd_tab[cname] = {"saved_B": round(saved_tot / 1e9, 4), "repl_cnt": repl_cnt, "teacher": s_t, "rcm_L10_39": s_r}

    # Restore pristine backbone
    for L in range(R):
        for nm, (parent, attr, lin) in orig_linears[L].items():
            setattr(parent, attr, lin)

    # =========================================================================
    # TEST 2 & 3: EXACT PARITY ANATOMY, ROUTER-WEIGHTED RANK, AND 131K SUMMED QUADRATIC SPECTRUM!
    # =========================================================================
    print("\n=== [TEST 2 & 3: EXACT PARITY ANATOMY + ROUTER-WEIGHTED RANK + 131K QUADRATIC SPECTRUM (L04,15,20,28)] ===", flush=True)
    choir_res: Dict[str, Any] = {}
    for L in PROBE_LAYERS:
        tl = time.time()
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        ev_L = bench4["eval_by_L"][L]
        bsplits = {
            "ReasBody": ev_L["x_reas_body"],
            "ReasDec": ev_L["x_reas_dec"],
            "SealedDec": ev_L["x_sealed_dec"],
            "TrivBody": ev_L["x_triv_body"],
        }
        tp_L, mc_L = (0.50, 0.0) if L < 20 else (1.25, 1.28)
        mc_opt = mc_L if mc_L > 0.0 else None
        xg_ref = pmin_g1[L][:2048].to(dev).float()
        yr_c = eval_true_top8_chunks(chunks_L, xg_ref, rw_f)
        ys_c = eval_chunks_mode(chunks_L, xg_ref, rw_f, "soft", tp_L, mc_opt, 1.0)
        sc_L = min(10.0, max(0.5, float(yr_c.pow(2).mean().sqrt().clamp_min(1e-6).item()) / float(ys_c.pow(2).mean().sqrt().clamp_min(1e-6).item())))
        del yr_c, ys_c

        r_L_g0 = eval_deg2_parity_and_router_rank(chunks_L, rw_f, pmin_g0[L], bsplits, tp_L, mc_L, sc_L)
        r_L = eval_deg2_parity_and_router_rank(chunks_L, rw_f, pmin_g1[L], bsplits, tp_L, mc_L, sc_L)
        choir_res[f"L{L:02d}"] = {"G0_T16_0Tok": r_L_g0, "G1_WGraph_0Dream": r_L}
        print(f"\n  [L{L:02d} T={tp_L} cap={mc_L}] ({time.time()-tl:.1f}s)", flush=True)
        print(f"    [0-TOK G0_T16] Router Energy: {r_L_g0['router_functional_energy_G1']} | 131K Quad S64: {r_L_g0['summed_131k_quad_S64_spectrum']}", flush=True)
        print(f"    [0-TOK G0_T16] Full_S3={r_L_g0['parity_split']['Full_S3_Deg2']} | Lin+Quad={r_L_g0['parity_split']['Lin_Plus_Quad_NoCubic']} | K32_LQ={r_L_g0['router_rank_K_LinPlusQuad']['K32']}", flush=True)
        print(f"    [0-DRM G1_WG ] Router Energy: {r_L['router_functional_energy_G1']} | 131K Quad S64: {r_L['summed_131k_quad_S64_spectrum']}", flush=True)
        for pn, pv in r_L["parity_split"].items():
            print(f"    [G1 Parity] {pn:22s}: {pv}", flush=True)
        for K_s in ("K1", "K8", "K16", "K32", "K64"):
            print(f"    [G1 Router-{K_s:3s} Lin+Quad]  : {r_L['router_rank_K_LinPlusQuad'][K_s]}", flush=True)
        del chunks_L
        torch.cuda.empty_cache()

    out_p = out_dir / "zt_iter23a_algebraic_deg2_choir_compression_xray.json"
    _atomic_json_save(
        {
            "phase": "zt_iter23a_algebraic_deg2_choir_compression_xray",
            "external_datasets_used": 0,
            "dreams_used": 0,
            "regression_used": 0,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "zero_dream_backbone_svd_disjoint": svd_tab,
            "algebraic_deg2_choir_4L": choir_res,
        },
        out_p,
    )
    print(f"\n[zt_iter23a] COMPLETE in {(time.time()-t0)/60:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
