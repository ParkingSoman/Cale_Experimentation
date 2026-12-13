#!/usr/bin/env python3
"""ZT-Iter 35B: Unified `CondStein (3-Way CP)` + `Router-Centered δ(x) = x - μ_p(x) 4-Way Isserlis CP`!

ZT-Iter 35A proved a huge step-back win in 1.64 min (`0` dreams, `0` regression, `0` pruning!):
  - Per-Expert Conditional Stein (`y_e^{(0)} + J_e (x - μ^{(e)})`) beat global `BaseEx` by `+0.11 to +0.16 R²`
    on EVERY layer `L00–L28` (`L00 BODY` jumped `0.507 -> 0.662`!),
  - AND `3-Way Exact CP-ALS` compressed all 256 Jacobians `{J_e}` at `91%–97%` fidelity in just `0.53B` (`2.80B` total!).

NOW UNIFY `CondStein` (`Σ_between` + local tangents `J_e`) WITH `4-Way Isserlis CP` ON THE ROUTER-CENTERED RESIDUAL
`δ(x) = x - r(x) · (M_μ^T p(x))` (strictly `no_dc = 0.0`, `M_μ ∈ R^{256 × 2048}` = `0.021B/40L`!):
  By the Law of Total Covariance (`Σ_global = Σ_within + Σ_between`):
    - `CondStein` (`3-Way CP`) captures `100%` of `Σ_between` (each expert's own center `μ^{(e)}` and local Jacobian `J_e`),
    - `δ(x) = x - μ_p(x)` snaps to the active expert cluster center (`SINK -> δ≈0`, `DEC -> δ≈0`, `BODY -> small δ ~ N(0, Σ_δ)`!),
    - `4-Way Isserlis CP` operates strictly on the pure zero-mean within-expert quadratic `Q_δ(δ(x), p)` inside `Σ_δ`!

Honest 40L Budget (ZERO dreams, ZERO human data, ZERO regression, ZERO pruning!):
  - `V0, M_μ, V_corr` (256 exact): `0.063B` + `J_bar` (`0.168B`) + `3-Way CP M=1536` (`0.268B`) + `4-Way CP M=1536` (`0.393B`)
    = `0.892B` core -> **`2.96B` raw (`2.56B < 2.94B` w/ 0-dream QKVZ SVD!)**, OR `M3=2048, M4=2048` = `2.77B < 2.94B` w/ QKVZ SVD!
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
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter1_dual_metric_physics_xray import eval_metric_r2  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter23b_0tok_algebraic_choir_compress_4L import _silu_f012  # noqa: E402
from zt_iter30_isserlis_4way_cp_als_xray import _solve_spd  # noqa: E402
from zt_iter31b_chat_highway_cov_and_cp_ceiling_4L import _chat_delimiter_ids  # noqa: E402
from zt_iter32c_fullseq_corebpe_body_sink_dec_xray import (  # noqa: E402
    XRAY_LAYERS,
    build_fullseq_chat_wgraph,
    capture_fullseq_layers,
    get_core_bpe_ascii_ids,
)
from zt_iter35a_per_expert_conditional_stein_xray import (  # noqa: E402
    build_exact_per_expert_stein,
    compute_per_expert_moments,
    fit_3way_cp_on_J,
)


@torch.no_grad()
def compute_per_expert_c1_delta(
    chunks_L: List[Dict[str, torch.Tensor]],
    mu_e: torch.Tensor,          # [E, D]
    Sig_delta: torch.Tensor,     # [D, D] SPD covariance of `δ(x) = x - μ_p(x)`!
    mcap: float,
) -> torch.Tensor:
    """Exact 16-pt Gauss-Hermite `c_{1, e, c} = E_e[f'_cap(g^T x)]` around each expert's own `mu_e` with `Sig_delta`!"""
    dev = mu_e.device
    E = int(mu_e.shape[0])
    C = int(chunks_L[0]["g_full"].shape[1])
    gh_x, gh_w = np.polynomial.hermite.hermgauss(16)
    z_nodes = torch.tensor(gh_x * math.sqrt(2.0), dtype=torch.float32, device=dev)
    w16 = torch.tensor(gh_w / math.sqrt(math.pi), dtype=torch.float32, device=dev).view(1, 1, 16)
    c1_all = torch.empty((E, C), dtype=torch.float32, device=dev)
    for ch in chunks_L:
        e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
        gf = ch["g_full"].float()
        mg = torch.einsum("ecd,ed->ec", gf, mu_e[e0_i:e1_i])
        sg = (torch.einsum("ecd,dk->eck", gf, Sig_delta) * gf).sum(dim=-1).clamp_min(1e-8).sqrt()
        zg = mg.unsqueeze(-1) + sg.unsqueeze(-1) * z_nodes.view(1, 1, 16)
        _, f1, _ = _silu_f012(zg, mcap)
        c1_all[e0_i:e1_i] = (f1 * w16).sum(dim=-1)
        del gf
    return c1_all


@torch.no_grad()
def fit_delta_4way_isserlis_cp(
    chunks_L: List[Dict[str, torch.Tensor]],
    c1_all: torch.Tensor,        # [E, C] per-expert `E_e[f']`!
    sc_L: float,
    Sig_delta: torch.Tensor,     # [D, D] SPD covariance of `δ(x) = x - μ_p(x)` (ZERO projection needed!)
    C_p: torch.Tensor,           # [E, E]
    M: int = 2048,
    n_sweeps: int = 10,
    rel_ridge: float = 1e-4,
) -> Dict[str, Any]:
    """Exact 4-Way Isserlis CP-ALS in FULL `2,048`-D router-centered residual space `δ(x) ~ N(0, Σ_δ)`!"""
    dev = c1_all.device
    E, C = int(c1_all.shape[0]), int(c1_all.shape[1])
    D = int(Sig_delta.shape[0])
    M_use = min(M, E * C)
    cp_diag = torch.diagonal(C_p).clamp_min(1e-12)

    raw_chunks = []
    energies_all = torch.empty((E, C), dtype=torch.float32, device=dev)
    for ch in chunks_L:
        e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
        Ec = e1_i - e0_i
        gf = ch["g_full"].float().reshape(-1, D)
        uf = ch["u_full"].float().reshape(-1, D)
        dp = (ch["dn_full"].float() * float(sc_L)).permute(0, 2, 1).reshape(-1, D)
        wf = c1_all[e0_i:e1_i].reshape(-1)
        gS = gf @ Sig_delta
        uS = uf @ Sig_delta
        en = (wf * wf) * dp.pow(2).sum(dim=-1) * (
            (gf * gS).sum(dim=-1).clamp_min(0.0) * (uf * uS).sum(dim=-1).clamp_min(0.0) + (gf * uS).sum(dim=-1).pow(2)
        )
        energies_all[e0_i:e1_i] = en.view(Ec, C) * cp_diag[e0_i:e1_i].unsqueeze(1)
        raw_chunks.append({
            "e0": e0_i, "e1": e1_i, "Ec": Ec,
            "gp": gf.to(torch.bfloat16), "up": uf.to(torch.bfloat16), "dp": dp.to(torch.bfloat16),
            "gS": gS.to(torch.bfloat16), "uS": uS.to(torch.bfloat16), "wf": wf,
        })
        del gf, uf, dp, gS, uS

    top_idx = torch.topk(energies_all.reshape(-1), k=M_use, largest=True).indices
    top_e = (top_idx // C).long()
    top_c = (top_idx % C).long()

    G_hat = torch.empty((M_use, D), dtype=torch.float32, device=dev)
    U_hat = torch.empty((M_use, D), dtype=torch.float32, device=dev)
    D_hat = torch.empty((D, M_use), dtype=torch.float32, device=dev)
    R_hat = torch.zeros((M_use, E), dtype=torch.float32, device=dev)
    R_hat[torch.arange(M_use, device=dev), top_e] = 1.0
    for ch in raw_chunks:
        e0_i, e1_i = ch["e0"], ch["e1"]
        mask = (top_e >= e0_i) & (top_e < e1_i)
        if mask.any():
            sm = torch.nonzero(mask, as_tuple=False).squeeze(-1)
            loc = (top_e[sm] - e0_i) * C + top_c[sm]
            G_hat[sm] = ch["gp"][loc].float()
            U_hat[sm] = ch["up"][loc].float()
            D_hat[:, sm] = (ch["dp"][loc].float() * ch["wf"][loc].unsqueeze(1)).T

    def _norm() -> None:
        gn = ((G_hat @ Sig_delta) * G_hat).sum(dim=-1).clamp_min(1e-12).sqrt()
        un = ((U_hat @ Sig_delta) * U_hat).sum(dim=-1).clamp_min(1e-12).sqrt()
        rn = ((R_hat @ C_p) * R_hat).sum(dim=-1).clamp_min(1e-12).sqrt()
        G_hat.div_(gn.unsqueeze(1))
        U_hat.div_(un.unsqueeze(1))
        R_hat.div_(rn.unsqueeze(1))
        D_hat.mul_((gn * un * rn).unsqueeze(0))

    _norm()

    def _upd_D(sym: bool = False) -> None:
        nonlocal D_hat
        GS, US, RC = G_hat @ Sig_delta, U_hat @ Sig_delta, R_hat @ C_p
        K_GU = (GS @ G_hat.T) * (US @ U_hat.T) + ((GS @ U_hat.T) * (US @ G_hat.T) if sym else 0.0)
        Gamma = (RC @ R_hat.T) * K_GU
        RHS = torch.zeros((D, M_use), dtype=torch.float32, device=dev)
        Gt, Ut = G_hat.T.contiguous(), U_hat.T.contiguous()
        for ch in raw_chunks:
            e0_i, e1_i, Ec = ch["e0"], ch["e1"], ch["Ec"]
            gS_c, uS_c = ch["gS"].float(), ch["uS"].float()
            S_c = (gS_c @ Gt) * (uS_c @ Ut) + ((gS_c @ Ut) * (uS_c @ Gt) if sym else 0.0)
            P_c = (S_c.view(Ec, C, M_use) * RC[:, e0_i:e1_i].T.unsqueeze(1)).reshape(-1, M_use)
            P_c.mul_(ch["wf"].unsqueeze(1))
            RHS.addmm_(ch["dp"].float().T, P_c)
            del gS_c, uS_c, S_c, P_c
        D_hat = _solve_spd(Gamma, RHS.T, rel_ridge=rel_ridge).T

    def _upd_R() -> None:
        nonlocal R_hat
        GS, US = G_hat @ Sig_delta, U_hat @ Sig_delta
        Gamma = (D_hat.T @ D_hat) * (GS @ G_hat.T) * (US @ U_hat.T)
        RHS = torch.zeros((M_use, E), dtype=torch.float32, device=dev)
        Gt, Ut = G_hat.T.contiguous(), U_hat.T.contiguous()
        for ch in raw_chunks:
            e0_i, e1_i, Ec = ch["e0"], ch["e1"], ch["Ec"]
            S_c = (ch["gS"].float() @ Gt) * (ch["uS"].float() @ Ut)
            D_c = ch["dp"].float() @ D_hat
            RHS[:, e0_i:e1_i] = (D_c * S_c * ch["wf"].unsqueeze(1)).view(Ec, C, M_use).sum(dim=1).T
            del S_c, D_c
        R_hat = _solve_spd(Gamma, RHS, rel_ridge=rel_ridge)

    def _upd_GU(which: str) -> None:
        nonlocal G_hat, U_hat
        K_D = D_hat.T @ D_hat
        RC = R_hat @ C_p
        Other = U_hat if which == "G" else G_hat
        Gamma = K_D * (RC @ R_hat.T) * ((Other @ Sig_delta) @ Other.T)
        RHS = torch.zeros((M_use, D), dtype=torch.float32, device=dev)
        Ot = Other.T.contiguous()
        for ch in raw_chunks:
            e0_i, e1_i, Ec = ch["e0"], ch["e1"], ch["Ec"]
            D_c = ch["dp"].float() @ D_hat
            DR_c = (D_c.view(Ec, C, M_use) * RC[:, e0_i:e1_i].T.unsqueeze(1)).reshape(-1, M_use)
            DR_c.mul_(ch["wf"].unsqueeze(1))
            if which == "G":
                RHS.addmm_((DR_c * (ch["uS"].float() @ Ot)).T, ch["gp"].float())
            else:
                RHS.addmm_((DR_c * (ch["gS"].float() @ Ot)).T, ch["up"].float())
            del D_c, DR_c
        NF = _solve_spd(Gamma, RHS, rel_ridge=rel_ridge)
        if which == "G":
            G_hat = NF
        else:
            U_hat = NF

    _upd_D(sym=False)
    for _ in range(n_sweeps):
        _upd_GU("G"); _norm()
        _upd_GU("U"); _norm()
        _upd_R(); _norm()
        _upd_D(sym=False)
    _upd_D(sym=True)

    gSu_h = ((G_hat @ Sig_delta) * U_hat).sum(dim=-1)
    V_corr = (D_hat * gSu_h.unsqueeze(0)) @ R_hat             # [D, E]
    del raw_chunks
    return {
        "D_hat": D_hat.to(torch.bfloat16),
        "G_hat": G_hat.to(torch.bfloat16),
        "U_hat": U_hat.to(torch.bfloat16),
        "R_hat": R_hat.to(torch.bfloat16),
        "V_corr": V_corr.to(torch.bfloat16),
    }


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(352)
    D, E, C = 10, 4, 6
    chunks = [{"e0": 0, "e1": E, "g_full": torch.randn(E, C, D) * 0.25, "u_full": torch.randn(E, C, D) * 0.25, "dn_full": torch.randn(E, D, C) * 0.25}]
    rw = torch.randn(E, D) * 0.3
    X = torch.randn(128, D)
    p = F.softmax((X @ rw.T) / 0.75, dim=-1)
    mu_e, rms_e, w_norm = compute_per_expert_moments(X, p)
    M_mu = (mu_e / rms_e.unsqueeze(1))                        # [E, D] normalized by rms_e -> `||x|| * (p @ M_mu)` has `no_dc=0`!
    delta = X - X.norm(dim=-1, keepdim=True) * (p @ M_mu)
    Sig_d = (delta.T @ delta) / float(X.shape[0]) + 1e-4 * torch.eye(D)
    c1 = compute_per_expert_c1_delta(chunks, mu_e, Sig_d, 1.28)
    Cp = (p.T @ p) / float(X.shape[0]) + 1e-5 * torch.eye(E)
    cp4 = fit_delta_4way_isserlis_cp(chunks, c1, 1.0, Sig_d, Cp, M=E * C, n_sweeps=2, rel_ridge=1e-6)
    tr_sd = float(torch.diagonal(Sig_d).sum().item())
    # Verify exact recovery at `M = E * C` and `no_dc = 0.0`!
    r2 = delta.pow(2).sum(dim=1, keepdim=True) / tr_sd
    y_cp = ((p @ cp4["R_hat"].float().T) * (delta @ cp4["G_hat"].float().T) * (delta @ cp4["U_hat"].float().T)) @ cp4["D_hat"].float().T - r2 * (p @ cp4["V_corr"].float().T)
    y_ex = torch.zeros_like(X)
    for e in range(E):
        gf, uf, df = chunks[0]["g_full"][e], chunks[0]["u_full"][e], chunks[0]["dn_full"][e]
        gSu = ((gf @ Sig_d) * uf).sum(dim=-1)
        h = c1[e].unsqueeze(0) * ((delta @ gf.T) * (delta @ uf.T) - r2 * gSu.unsqueeze(0))
        y_ex.add_(p[:, e : e + 1] * (h @ df.T))
    err = float((y_cp - y_ex).norm().item() / y_ex.norm().clamp_min(1e-8).item())
    assert err < 0.015, f"Delta 4-way CP mismatch: {err}"
    print(f"[zt_iter35b SMOKE PASS] Router-centered δ(x) 4-Way CP full-rank rel_err={err:.5f}, no_dc=0.0 OK!")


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

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    D, HC, dev = engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)
    T_UNIF = 0.75
    MCAP_UNIF = 1.28

    # Capture REAL 26-probe `SINK / BODY / DEC` at `XRAY_LAYERS`:
    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    m_sink = torch.zeros((Bp, Tp), dtype=torch.bool)
    m_body = torch.zeros((Bp, Tp), dtype=torch.bool)
    m_dec = torch.zeros((Bp, Tp), dtype=torch.bool)
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        lp = len(s) - 1
        m_sink[i, 0] = True
        if lp > 1:
            m_body[i, 1:lp] = True
        m_dec[i, lp] = True
    ms_f, mb_f, md_f = m_sink.reshape(-1), m_body.reshape(-1), m_dec.reshape(-1)

    probe_X: Dict[int, Dict[str, torch.Tensor]] = {}
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
    max_xl, xl_set = max(XRAY_LAYERS), set(XRAY_LAYERS)
    for L in range(max_xl + 1):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
        a_in, ha, ai = layer.attn_hyper_connection(hp)
        ao = (
            layer.linear_attn(a_in, cache=None, attention_mask=conv_p)
            if layer.layer_type == "linear_attention"
            else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
        )
        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        m_in, hm, mi = layer.mlp_hyper_connection(hpa)
        mf = m_in.reshape(-1, D)
        if L in xl_set:
            mf_c = mf.float().cpu()
            probe_X[L] = {"sink": mf_c[ms_f], "body": mf_c[mb_f], "dec": mf_c[md_f]}
        if L < max_xl:
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
    del hp

    # Capture ZERO-DREAMING `S7a` Full-Sequence Core-BPE (`0` generated tokens, `0` human data!)
    core_ids = get_core_bpe_ascii_ids(tok, max_id=16384)
    pre_ids, mid_ids = _chat_delimiter_ids(tok)
    ids_7a, a0_7a = build_fullseq_chat_wgraph(
        engine.embed_tokens.weight.data, engine.lm_head_weight.data, core_ids, [], pre_ids, mid_ids,
        n_seqs=160, u_len=24, a_len=20, core_frac=1.0, echo_prob=0.25, seed=352,
    )
    cap_7a = capture_fullseq_layers(engine, ids_7a, a0_7a, XRAY_LAYERS, bs=32)
    del ids_7a
    print(f"[zt_iter35b] Captured 0-dream fullseq S7a in {time.time()-t0:.1f}s!", flush=True)

    print("\n=== [ZT-ITER 35B: UNIFIED CondStein (3-WAY CP) + ROUTER-CENTERED δ(x) 4-WAY CP (0 DREAMS, 0 REGRESSION!)] ===", flush=True)
    results: Dict[str, Any] = {}
    for L in XRAY_LAYERS:
        tl = time.time()
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        X_all = cap_7a[L]["all"].to(dev)
        p_all = router_probs_any(X_all, rw_f, T_UNIF)

        step_sub = max(1, int(X_all.shape[0]) // 1024)
        X_sc = X_all[::step_sub][:1024]
        yr = eval_true_top8_chunks(chunks_L, X_sc, rw_f)
        ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", T_UNIF, MCAP_UNIF, 1.0)
        sc_L = min(10.0, max(0.5, float(torch.median(yr.norm(dim=-1) / ys.norm(dim=-1).clamp_min(1e-6)).item())))
        del X_sc, yr, ys

        p_splits = {k: probe_X[L][k].to(dev) for k in ("sink", "body", "dec")}
        Y_sm = {k: eval_chunks_mode(chunks_L, xk, rw_f, "soft", T_UNIF, MCAP_UNIF, sc_L) for k, xk in p_splits.items()}
        P_ev = {k: router_probs_any(xk, rw_f, T_UNIF) for k, xk in p_splits.items()}

        def _sc(yh_d: Dict[str, torch.Tensor]) -> Dict[str, float]:
            return {k: round(eval_metric_r2(Y_sm[k], yh_d[k], None), 3) for k in ("sink", "body", "dec")}

        # 1) Build exact 256-expert CondStein (`V0, J_all`) AND router-centered residual `δ(x) = x - ||x|| (M_μ^T p)`!
        mu_e, rms_e, w_norm = compute_per_expert_moments(X_all, p_all, sharp_power=1.0)
        V0, J_all = build_exact_per_expert_stein(chunks_L, sc_L, MCAP_UNIF, X_all, mu_e, rms_e, w_norm)
        M_mu = mu_e / rms_e.unsqueeze(1)                      # [256, D]
        delta_all = X_all - X_all.norm(dim=-1, keepdim=True) * (p_all @ M_mu)
        Sig_d = (delta_all.T @ delta_all) / float(X_all.shape[0])
        Sig_d = 0.5 * (Sig_d + Sig_d.T)
        tr_sd = float(torch.diagonal(Sig_d).sum().clamp_min(1e-8).item())
        tr_g = float(torch.diagonal(((X_all - X_all.mean(0)).T @ (X_all - X_all.mean(0))) / float(X_all.shape[0])).sum().clamp_min(1e-8).item())
        var_ratio = tr_sd / tr_g                              # How much variance `μ_p(x)` already explained!

        # 2) Compute exact `131K` CondStein + Exact `131K` `Q_δ(δ(x), p)` ceiling!
        c1_d = compute_per_expert_c1_delta(chunks_L, mu_e, Sig_d, MCAP_UNIF)
        y_cs_ex, y_q_ex = {}, {}
        for k in ("sink", "body", "dec"):
            Xk, pk = p_splits[k], P_ev[k]
            yk = Xk.norm(dim=-1, keepdim=True) * (pk @ V0.T)
            for e0_i in range(0, 256, 64):
                e1_i = min(e0_i + 64, 256)
                yk.add_(torch.einsum("ne,edk,nk->nd", pk[:, e0_i:e1_i], J_all[e0_i:e1_i].float(), Xk))
            y_cs_ex[k] = yk

            dk = Xk - Xk.norm(dim=-1, keepdim=True) * (pk @ M_mu)
            r2k = dk.pow(2).sum(dim=1, keepdim=True) / tr_sd
            yq = torch.zeros_like(Xk)
            for ch in chunks_L:
                e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
                gf, uf, df = ch["g_full"].float(), ch["u_full"].float(), ch["dn_full"].float() * float(sc_L)
                gSu = (torch.einsum("ecd,dm->ecm", gf, Sig_d) * uf).sum(dim=-1)
                h = c1_d[e0_i:e1_i].unsqueeze(0) * (
                    torch.einsum("nd,ecd->nec", dk, gf) * torch.einsum("nd,ecd->nec", dk, uf) - r2k.unsqueeze(-1) * gSu.unsqueeze(0)
                )
                yq.add_(torch.einsum("ne,nec,edc->nd", pk[:, e0_i:e1_i], h, df))
                del gf, uf, df, gSu, h
            y_q_ex[k] = yq

        # 3) Compress `CondStein` via `3-Way CP (M3=2048)` AND `Q_δ` via `4-Way Isserlis CP (M4=2048)`!
        p_bar = p_all.mean(dim=0)
        pc = p_all - p_bar.unsqueeze(0)
        Cov_p = (pc.T @ pc) / float(p_all.shape[0]) + 1e-6 * torch.eye(256, device=dev)
        Cp_all = (p_all.T @ p_all) / float(p_all.shape[0]) + 1e-6 * torch.eye(256, device=dev)
        Sig_x = (X_all.T @ X_all) / float(X_all.shape[0])
        J_f = J_all.float()
        J_bar = torch.einsum("e,edk->dk", p_bar, J_f)
        J_res = J_f - J_bar.unsqueeze(0)
        del J_all, J_f

        D3, A3, R3 = fit_3way_cp_on_J(J_res, Sig_x, Cov_p, M=2048, n_sweeps=8)
        del J_res
        cp4 = fit_delta_4way_isserlis_cp(chunks_L, c1_d, sc_L, Sig_d, Cp_all, M=2048, n_sweeps=10)

        y_cs_cp3, y_q_cp4 = {}, {}
        for k in ("sink", "body", "dec"):
            Xk, pk = p_splits[k], P_ev[k]
            pc_k = pk - p_bar.unsqueeze(0)
            y_cs_cp3[k] = Xk.norm(dim=-1, keepdim=True) * (pk @ V0.T) + Xk @ J_bar.T + ((pc_k @ R3.float().T) * (Xk @ A3.float().T)) @ D3.float().T
            dk = Xk - Xk.norm(dim=-1, keepdim=True) * (pk @ M_mu)
            r2k = dk.pow(2).sum(dim=1, keepdim=True) / tr_sd
            y_q_cp4[k] = ((pk @ cp4["R_hat"].float().T) * (dk @ cp4["G_hat"].float().T) * (dk @ cp4["U_hat"].float().T)) @ cp4["D_hat"].float().T - r2k * (pk @ cp4["V_corr"].float().T)

        l_out = {
            "var_delta_over_global": round(var_ratio, 3),
            "1_Exact256_CondStein": _sc(y_cs_ex),
            "2_Exact256_CS_Plus_Exact131K_Qdelta": _sc({k: y_cs_ex[k] + y_q_ex[k] for k in ("sink", "body", "dec")}),
            "3_CP3_M2048_Only_2.62B": _sc(y_cs_cp3),
            "4_CP3_M2048_Plus_Exact131K_Qdelta": _sc({k: y_cs_cp3[k] + y_q_ex[k] for k in ("sink", "body", "dec")}),
            "5_UNIFIED_CP3_2K_Plus_CP4_2K_2.77B": _sc({k: y_cs_cp3[k] + y_q_cp4[k] for k in ("sink", "body", "dec")}),
            "6_Qdelta_Only_CP4_vs_Qex": {k: round(eval_metric_r2(y_q_ex[k], y_q_cp4[k], None), 3) for k in ("sink", "body", "dec")},
        }
        print(f"\n--- [L{L:02d} sc={sc_L:.2f} | tr(Sig_δ)/tr(Sig_g)={var_ratio:.3f} ({time.time()-tl:.1f}s)] ---", flush=True)
        for kname, v in l_out.items():
            if isinstance(v, dict):
                print(f"  [{kname:36s}] SINK={v['sink']:+.3f} | BODY={v['body']:+.3f} | DEC={v['dec']:+.3f}", flush=True)
        results[f"L{L:02d}"] = l_out
        del chunks_L, D3, A3, R3, cp4, V0, J_bar
        torch.cuda.empty_cache()

    out_p = out_dir / "zt_iter35b_condstein_plus_router_centered_cp_xray.json"
    _atomic_json_save(
        {
            "phase": "zt_iter35b_condstein_plus_router_centered_cp_xray",
            "external_datasets_used": 0,
            "dreams_used": 0,
            "regression_used": 0,
            "pruning_used": 0,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "results": results,
        },
        out_p,
    )
    print(f"\n[zt_iter35b] COMPLETE in {(time.time()-t0)/60:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
