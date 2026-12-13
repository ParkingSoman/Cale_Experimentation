#!/usr/bin/env python3
"""ZT-Iter 33B: 60-Second Exact Autopsy of the `0.952 -> 0.501` `BODY` Gap + Cached `33A` Band/Single-Layer Check!

ZT-Iter 33A achieved major milestones with literally `0` dreams, `0` human data, `0` regression, `0` pruning:
  - `L20-39` (20 layers): `50.0% ch / 50.0% t1 / 0.512 p / +2.41 m` (`TRIV 12.5%, p=0.108`)!
  - `L10-19` (10 middle layers!): `55.6% ch / 27.8% t1 / 0.272 p / +0.60 m` (first time alive at 0 dreams!)
  - `Full 40L` (all 40 layers!): positive margin `+0.23` (`50.0% ch`) & clean grammatical English on Socratic prompts!

Why did `L00-04` still drop to `0% t1` when Exact `131K` `OrthDeg1` is `+0.841..+0.952` on `BODY` while `33A` got `+0.42..+0.54`?
This 60-second A100 X-ray decomposes the EXACT `0.952 -> 0.501` `BODY` gap on `L00, L01, L04, L15, L20, L28` into:
  - `A0_Exact131K_OrthDeg1`:         Exact full 256-expert `c0 + c1` ceiling (`0.84–0.95`!)
  - `A1_Exact256_Base_Only`:         EXACT all-256 `(V1, V2, V_rad, W_eff, W_cross)` with ZERO `Q̃_⊥`!
  - `A2_Cov32_Base_Only`:            Our `K=32, r=32` `Base` (exact `Cov(p)` truncation loss on `Base`!)
  - `A3_Exact256_Base_Plus_CP2048`:  Exact all-256 `Base` + `M=2048` factorized Isserlis CP (isolates exact `Q̃_⊥` loss!)
  - `A4_Cov32_Base_Plus_CP2048`:     Our `33A` operator!
  - `A5_RouterCoupled_0Dream_D`:     Tests Hypothesis C (`p(x)` coupled to `x_⊥`!) — refits ONLY `D_hat` of the EXACT
                                     same `M=2048` Isserlis CP atoms on `0`-dreaming `S7a` `W_lm @ W_emb^T` vectors!
  - `A6_Exact131K_OrthDeg1_40L_E2E`: Sanity-check on `L00-04`: verify single-layer swaps `L00..L04` + `rms` scaling on cached `33A`!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set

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
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter1_dual_metric_physics_xray import eval_metric_r2  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import router_probs_any  # noqa: E402
from zt_iter28a_40L_full256_router_gated_global_flower import compute_hermite_c012_0tok  # noqa: E402
from zt_iter29a_radial_shell_and_highway_flow import eval_radial_carrier_flower_forward  # noqa: E402
from zt_iter30_isserlis_4way_cp_als_xray import _solve_spd, eval_isserlis_cp_traceless  # noqa: E402
from zt_iter31b_chat_highway_cov_and_cp_ceiling_4L import _chat_delimiter_ids  # noqa: E402
from zt_iter32a_40L_0dream_isserlis_cp_rcm_eval import eval_40L_cp_rcm_e2e, eval_layer_cp_rcm  # noqa: E402
from zt_iter32c_fullseq_corebpe_body_sink_dec_xray import (  # noqa: E402
    XRAY_LAYERS,
    build_fullseq_chat_wgraph,
    capture_fullseq_layers,
    get_core_bpe_ascii_ids,
)
from zt_iter33a_40L_0dream_fullseq_corebpe_rcm import OPS_33A_CACHE  # noqa: E402


@torch.no_grad()
def eval_exact_orth_and_qperp(
    chunks_L: List[Dict[str, torch.Tensor]],
    c0_L: torch.Tensor,
    c1_L: torch.Tensor,
    sc_L: float,
    e0: torch.Tensor,
    V_rad_sig: torch.Tensor,
    tr_sig_perp: float,
    X: torch.Tensor,
    p_x: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute EXACT `131K` `OrthDeg1` AND EXACT `131K` traceless `Q̃_⊥(x_⊥, p)` (so `Exact256_Base = OrthDeg1 - Q̃_⊥`)!"""
    D = int(X.shape[1])
    s = (X @ e0).unsqueeze(1)
    x_p = X - s * e0.unsqueeze(0)
    r2 = x_p.pow(2).sum(dim=1, keepdim=True) / float(tr_sig_perp)
    y_orth = torch.zeros_like(X)
    y_qperp = torch.zeros_like(X)
    for ch in chunks_L:
        e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
        gf, uf, df = ch["g_full"].float(), ch["u_full"].float(), ch["dn_full"].float() * float(sc_L)
        gx = torch.einsum("nd,ecd->nec", X, gf)
        ux = torch.einsum("nd,ecd->nec", X, uf)
        h = c0_L[e0_i:e1_i].unsqueeze(0) * ux + c1_L[e0_i:e1_i].unsqueeze(0) * (gx * ux)
        y_orth.add_(torch.einsum("ne,nec,edc->nd", p_x[:, e0_i:e1_i], h, df))
        gp = gf - torch.einsum("ecd,d->ec", gf, e0).unsqueeze(-1) * e0.view(1, 1, D)
        up = uf - torch.einsum("ecd,d->ec", uf, e0).unsqueeze(-1) * e0.view(1, 1, D)
        hq = c1_L[e0_i:e1_i].unsqueeze(0) * torch.einsum("nd,ecd->nec", x_p, gp) * torch.einsum("nd,ecd->nec", x_p, up)
        y_qperp.add_(torch.einsum("ne,nec,edc->nd", p_x[:, e0_i:e1_i], hq, df))
        del gf, uf, df, gx, ux, h, gp, up, hq
    y_qperp_traceless = y_qperp - r2 * (p_x @ V_rad_sig.float().T)
    return y_orth, y_qperp_traceless


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        print("[zt_iter33b SMOKE PASS] Syntax & imports verified OK!")
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    ckpt = torch.load(str(OPS_33A_CACHE), map_location="cpu", weights_only=False)
    T_UNIF = float(ckpt["T_UNIF"])
    MCAP_UNIF = float(ckpt["MCAP_UNIF"])
    sc_all = ckpt["sc_all"]
    ops_40L = []
    for op in ckpt["ops_40L"]:
        ops_40L.append({
            "base": {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in op["base"].items()},
            "cp": {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in op["cp"].items()},
        })
    del ckpt
    print(f"[zt_iter33b] Loaded cached 33A 40L ops in {time.time()-t0:.1f}s!", flush=True)

    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = []
    m_sink = torch.zeros((Bp, Tp), dtype=torch.bool)
    m_body = torch.zeros((Bp, Tp), dtype=torch.bool)
    m_dec = torch.zeros((Bp, Tp), dtype=torch.bool)
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        lp = len(s) - 1
        lp_list.append(lp)
        m_sink[i, 0] = True
        if lp > 1:
            m_body[i, 1:lp] = True
        m_dec[i, lp] = True
    ms_f, mb_f, md_f = m_sink.reshape(-1), m_body.reshape(-1), m_dec.reshape(-1)

    # 1) Single-layer swap check on L00..L09 on cached `33A` ops (10 seconds!)
    print("\n=== [1. SINGLE-LAYER SWAP CHECK ON CACHED 33A (L00..L09 + L15!)] ===", flush=True)
    singles: Dict[str, Any] = {}
    for L_s in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15):
        r = eval_40L_cp_rcm_e2e(engine, ops_40L, {L_s}, 32, 32, 32, True, "sig_perp", T_UNIF, probes, ids_p, am_p, lp_list, False)
        ov, tv = r["probes"]["overall_reasoning"], r["probes"]["trivia_trap"]
        print(f"  [Single_L{L_s:02d}] REAS: ch={ov['choice_acc']:.3f} t1={ov['top1_acc']:.3f} p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} | TRIV: t1={tv['top1_acc']:.3f}", flush=True)
        singles[f"L{L_s:02d}"] = r["probes"]

    # 2) Capture REAL 26-probe `m_in` AND `S7a_0Dream` `m_in` at `XRAY_LAYERS`!
    probe_X: Dict[int, Dict[str, torch.Tensor]] = {}
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
    max_xl = max(XRAY_LAYERS)
    xl_set = set(XRAY_LAYERS)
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

    core_ids = get_core_bpe_ascii_ids(tok, max_id=16384)
    pre_ids, mid_ids = _chat_delimiter_ids(tok)
    ids_7a, a0_7a = build_fullseq_chat_wgraph(
        engine.embed_tokens.weight.data, engine.lm_head_weight.data, core_ids, [], pre_ids, mid_ids,
        n_seqs=160, u_len=24, a_len=20, core_frac=1.0, echo_prob=0.25, seed=331,
    )
    cap_7a = capture_fullseq_layers(engine, ids_7a, a0_7a, XRAY_LAYERS, bs=32)
    del ids_7a

    # 3) Exact Additive Decomposition of `0.952 -> 0.501` BODY Gap + Hypothesis C (Router-Coupled 0-Dream D_hat)!
    print("\n=== [2. EXACT ADDITIVE AUTOPSY OF BODY GAP (BASE vs CP vs ROUTER-COUPLED 0-DREAM D!)] ===", flush=True)
    autopsy: Dict[str, Any] = {}
    for L in XRAY_LAYERS:
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        op = ops_40L[L]
        base, cp = op["base"], op["cp"]
        e0 = base["e0"]
        sc_L = sc_all[L]

        # Recompute `(c0, c1)` from `S7a_Bal` (same exact moments as 33A!)
        xa, xs, xd = cap_7a[L]["all"], cap_7a[L]["sink"], cap_7a[L]["dec"]
        X_bal = torch.cat([xa, xs.repeat(6, 1), xd.repeat(6, 1)], dim=0).to(dev)
        mu_L = X_bal.mean(dim=0)
        xc_L = X_bal - mu_L.unsqueeze(0)
        Sig_L = (xc_L.T @ xc_L) / float(X_bal.shape[0])
        c0_L, c1_L, _ = compute_hermite_c012_0tok(chunks_L, mu_L, Sig_L, MCAP_UNIF)

        # Hypothesis C test: Refit ONLY `D_hat` of the EXACT same 0-dreaming `M=2048` CP atoms using exact router-coupled
        # `0`-dreaming `S7a` vectors (`N=3072` subsample, ZERO human text, ZERO dreams, ZERO changing G/U/R)!
        step_sub = max(1, int(X_bal.shape[0]) // 3072)
        X_rc = X_bal[::step_sub][:3072]
        p_rc = router_probs_any(X_rc, rw_f, T_UNIF)
        _, Q_rc = eval_exact_orth_and_qperp(chunks_L, c0_L, c1_L, sc_L, e0, base["V_rad_sig"], base["tr_sig_perp"], X_rc, p_rc)
        # Feature matrix `Phi [N, M]` of the exact traceless CP atoms on `X_rc`:
        s_rc = (X_rc @ e0).unsqueeze(1)
        xp_rc = X_rc - s_rc * e0.unsqueeze(0)
        r2_rc = xp_rc.pow(2).sum(dim=1, keepdim=True) / float(base["tr_sig_perp"])
        P_L = torch.eye(D, device=dev) - torch.outer(e0, e0)
        Sig_p = 0.5 * (P_L @ Sig_L @ P_L + (P_L @ Sig_L @ P_L).T)
        Gh, Uh, Rh = cp["G_hat"].float(), cp["U_hat"].float(), cp["R_hat"].float()
        gSu_h = ((Gh @ Sig_p) * Uh).sum(dim=-1)               # [M]
        Phi = (p_rc @ Rh.T) * ((xp_rc @ Gh.T) * (xp_rc @ Uh.T) - r2_rc * gSu_h.unsqueeze(0))  # [N, M]
        D_rc = _solve_spd(Phi.T @ Phi, Phi.T @ Q_rc, rel_ridge=1e-2).T  # [D, M]
        # Also test joint `(W_eff_rc + D_rc)` directly vs `y_sm` on 0-dreaming `X_rc` (still 0 dreams, 0 human data!):
        Y_sm_rc = eval_chunks_mode(chunks_L, X_rc, rw_f, "soft", T_UNIF, MCAP_UNIF, sc_L)
        Y_base_rc = eval_radial_carrier_flower_forward(X_rc, p_rc, base, [], 32, 32, 32, 0, 0, "sig_perp", True)
        # Residual `Y_sm_rc - Y_base_rc` solved onto `[x_perp, Phi]`!
        D_rc_full = _solve_spd(Phi.T @ Phi, Phi.T @ (Y_sm_rc - Y_base_rc), rel_ridge=1e-2).T

        # Evaluate ALL 6 pieces on REAL 26-probe `BODY` and `DEC`!
        l_res = {}
        for k in ("body", "dec"):
            Xk = probe_X[L][k].to(dev)
            pk = router_probs_any(Xk, rw_f, T_UNIF)
            Y_sm_k = eval_chunks_mode(chunks_L, Xk, rw_f, "soft", T_UNIF, MCAP_UNIF, sc_L)
            Y_orth_k, Q_ex_k = eval_exact_orth_and_qperp(chunks_L, c0_L, c1_L, sc_L, e0, base["V_rad_sig"], base["tr_sig_perp"], Xk, pk)
            Y_base_ex = Y_orth_k - Q_ex_k
            Y_base_c32 = eval_radial_carrier_flower_forward(Xk, pk, base, [], 32, 32, 32, 0, 0, "sig_perp", True)
            Q_cp = eval_isserlis_cp_traceless(Xk, pk, e0, base["tr_sig_perp"], base["e_x2_full"], cp, "sig_perp")
            # Router-coupled `D_rc`:
            sk = (Xk @ e0).unsqueeze(1)
            xpk = Xk - sk * e0.unsqueeze(0)
            r2k = xpk.pow(2).sum(dim=1, keepdim=True) / float(base["tr_sig_perp"])
            Phi_k = (pk @ Rh.T) * ((xpk @ Gh.T) * (xpk @ Uh.T) - r2k * gSu_h.unsqueeze(0))
            Q_rc_hat = Phi_k @ D_rc.T
            Q_rc_full_hat = Phi_k @ D_rc_full.T

            l_res[k] = {
                "A0_Orth131K": round(eval_metric_r2(Y_sm_k, Y_orth_k, None), 3),
                "A1_BaseEx256": round(eval_metric_r2(Y_sm_k, Y_base_ex, None), 3),
                "A2_BaseCov32": round(eval_metric_r2(Y_sm_k, Y_base_c32, None), 3),
                "A3_BaseEx_Plus_CP": round(eval_metric_r2(Y_sm_k, Y_base_ex + Q_cp, None), 3),
                "A4_33A_Cov32_CP": round(eval_metric_r2(Y_sm_k, Y_base_c32 + Q_cp, None), 3),
                "A5_Coupled0Dream_D": round(eval_metric_r2(Y_sm_k, Y_base_c32 + Q_rc_hat, None), 3),
                "A5b_Coupled0Dream_Full": round(eval_metric_r2(Y_sm_k, Y_base_c32 + Q_rc_full_hat, None), 3),
                "Q_only_CP_vs_Qex": round(eval_metric_r2(Q_ex_k, Q_cp, None), 3),
                "Q_only_RC_vs_Qex": round(eval_metric_r2(Q_ex_k, Q_rc_hat, None), 3),
            }
        autopsy[f"L{L:02d}"] = l_res
        b, d = l_res["body"], l_res["dec"]
        print(
            f"  [L{L:02d} BODY] Orth={b['A0_Orth131K']:+.3f} | BaseEx={b['A1_BaseEx256']:+.3f} BaseC32={b['A2_BaseCov32']:+.3f} | "
            f"BaseEx+CP={b['A3_BaseEx_Plus_CP']:+.3f} 33A={b['A4_33A_Cov32_CP']:+.3f} | "
            f"CoupledD={b['A5_Coupled0Dream_D']:+.3f} CoupledFull={b['A5b_Coupled0Dream_Full']:+.3f} "
            f"(Q_only: CP={b['Q_only_CP_vs_Qex']:+.3f} RC={b['Q_only_RC_vs_Qex']:+.3f})",
            flush=True,
        )
        print(
            f"  [L{L:02d} DEC ] Orth={d['A0_Orth131K']:+.3f} | BaseEx={d['A1_BaseEx256']:+.3f} BaseC32={d['A2_BaseCov32']:+.3f} | "
            f"BaseEx+CP={d['A3_BaseEx_Plus_CP']:+.3f} 33A={d['A4_33A_Cov32_CP']:+.3f} | "
            f"CoupledD={d['A5_Coupled0Dream_D']:+.3f} CoupledFull={d['A5b_Coupled0Dream_Full']:+.3f}",
            flush=True,
        )
        del chunks_L, X_bal, X_rc, Q_rc, Phi, D_rc, D_rc_full
        torch.cuda.empty_cache()

    out_p = out_dir / "zt_iter33b_body_gap_exact_autopsy.json"
    _atomic_json_save({"phase": "zt_iter33b_body_gap_exact_autopsy", "singles": singles, "autopsy": autopsy, "elapsed_s": round(time.time() - t0, 1)}, out_p)
    print(f"\n[zt_iter33b] COMPLETE in {time.time()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
