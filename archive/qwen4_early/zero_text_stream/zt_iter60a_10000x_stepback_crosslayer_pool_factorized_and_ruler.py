#!/usr/bin/env python3
"""ZT-Iter 60A: **MANDATORY 50,000-FOOT `10,000×` PURE-GEOMETRY STEP-BACK X-RAY** (`0` Dreams, `0` `W_lin`, `0` `Y_t` Regression, `0` SGD)!

Why we step back to 50,000 feet at `ZT-Iter 60`:
  - Over `56A -> 58A -> 58B -> 59A`, single-layer `8,064`-neuron `SubCUR`/`Mixed-SubCUR` pushed `< 2.94B` pure geometry to
    `55.6% ch / 38.9% t1 / p = 0.198 / m = +0.31 / TRIV = 0.0%`, YET `L24` stayed pinned at `0.59–0.61` (`0.08` below the `0.69` phase transition!).
  - Instead of tweaking `lam` or `K=12 vs 14`, `ZT-Iter 60A` tests **THREE GENUINELY `10,000×` STRUCTURAL MECHANISMS** in one fast `~6 min` A100 run:
    1. **PART 1 (45s) — CROSS-LAYER POOLED HIGHWAY BANK (Shonu's Horizontal Unification!):**
       Our `2.93B` model ALREADY stores `25 × 16 = 400` real Qwen4 experts on the SAME 2,048-D residual highway!
       Can Layer `L` project its 256 experts onto the POOLED experts of `L-w..L+w` (`48, 80, 144, 400` experts = `3×–25×` more experts for `+0.0005B–0.0025B`!!)?
    2. **PART 2 (60s) — ISO-BUDGET `50M/LAYER` (`2.93B`) FACTORIZED `(Σ_x, G_sys)` NONLINEAR BANK (`2×–4.2×` MORE REAL EXPERTS INSIDE `2.93B`!):**
       `53B` only compressed `16` experts WITHOUT reinvesting saved params! Here we test `K = 21..64` real nonlinear experts (`10.6K..34K` neurons/layer!)
       at the **EXACT SAME `50.0M` DENSE PARAMS/LAYER (`2.930B` TOTAL)** by projecting `(G, U)` onto top-`r_in` `Σ_x` eigenvectors and `D` onto top-`r_out` `G_sys[L]` eigenvectors!
    3. **PART 3 (2.5m) — EXACT `K` PHASE-TRANSITION RULER (`K = 16, 24, 32, 48` FULL-40L) + `0`-DREAMING `lm_head / embed / shared / o_proj` HONEST BACKBONE BUDGET AUDIT + LIVE FULL-40L TEST OF PART 1/2 WINNERS!**
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
from smooth_core_frontier_xray import capped_silu  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter32c_fullseq_corebpe_body_sink_dec_xray import get_core_bpe_ascii_ids  # noqa: E402
from zt_iter36b_unified_40L_oracle_and_voronoi_stein_cp3 import _r2  # noqa: E402
from zt_iter44a_whole_system_coupled_40L_analytic_dD_and_drift_heal import (  # noqa: E402
    GSYS_44A_CACHE,
    compute_whole_system_floor39_gsys,
)
from zt_iter48a_sparse16_r2equalized_phase_transition_breakthrough import capture_oracle_s_traj  # noqa: E402
from zt_iter50b_cur_expert_manifold_folding_0dream_0reg import _pivoted_cholesky_select  # noqa: E402
from zt_iter50c_cur_manifold_body_balanced_and_subexpert_2p88B import apply_energy_conservation  # noqa: E402
from zt_iter52b_joint_coactivation_cur_and_total_energy_early_2p9B import _cent_r2  # noqa: E402
from zt_iter55a_10000x_gaussian_operator_dfolding_and_choir_xray import make_true_zero_op  # noqa: E402
from zt_iter56a_exact_analytic_jacobian_and_nouser_wlin_2p9B import build_s11_uncond_asst_wgraph  # noqa: E402
from zt_iter58a_full256_subexpert_cur_and_indsilu_only_2p94B import eval_40L_58a, eval_subcur_op  # noqa: E402
from zt_iter58b_gsys_mixed_subcur_tail_and_coupled_2p94B import build_gsys_sqrt  # noqa: E402
from zt_iter59a_router_cone_weighted_mixed_subcur_2p94B import (  # noqa: E402
    build_cone_mixed_ops_from_bundle,
    precompute_layer_cone_bundle,
)

IMMUTABLE_60A_SNAP = Path("/content/cache/RCM_PURE_GEOM_VERIFIED_UNTOUCHED_60A.pt")


@torch.no_grad()
def top_eigvecs_sym(M: torch.Tensor, r: int, dev: torch.device) -> torch.Tensor:
    """Return exact top-`r` orthonormal eigenvectors `[D, r]` of symmetric PSD `M [D, D]`."""
    D = int(M.shape[0])
    if r >= D:
        return torch.eye(D, dtype=torch.float32, device=dev)
    Mm = 0.5 * (M.to(dev).double() + M.to(dev).double().T)
    _, V = torch.linalg.eigh(Mm)
    return V[:, -r:].float().contiguous()


@torch.no_grad()
def eval_fact_cur_op(x: torch.Tensor, p: torch.Tensor, op: Dict[str, Any]) -> torch.Tensor:
    """Exact runtime forward for Iso-Budget Factorized `(U_in, U_out)` Nonlinear CUR/SubCUR (`0` extra tricks, `no_dc = 0.0`)!"""
    if op.get("is_zero", False):
        return torch.zeros_like(x, dtype=torch.float32)
    if not op.get("is_fact_cur", False):
        return eval_subcur_op(x, p, op)
    xf, pf = x.float(), p.float()
    U_in = op.get("U_in")
    U_out = op.get("U_out")
    x_in = torch.matmul(xf, U_in.float()) if U_in is not None else xf
    xb = x_in.to(torch.bfloat16)
    p_eff = torch.matmul(pf, op["A_mix"].float()) if op.get("A_mix") is not None else pf
    gk = F.linear(xb, op["G_c"]).float()
    uk = F.linear(xb, op["U_c"]).float()
    mc = float(op.get("mcap", 0.0))
    ga = capped_silu(gk, mc) if mc > 0.0 else F.silu(gk)
    pk = p_eff[:, op["keep_e"]]
    y_c = F.linear((pk * ga * uk).to(torch.bfloat16), op["D_c"]).float()
    y = torch.matmul(y_c, U_out.float().T) if U_out is not None else y_c
    osc = float(op.get("out_scale", 1.0))
    if osc != 1.0:
        y.mul_(osc)
    return y


def est_params_B_60a(ops_40L: List[Dict[str, Any]], D: int = 2048, base_B: float = 1.690) -> float:
    """Exact 100% honest dense tensor parameter count for `FactCUR` / `SubCUR` / `Zero`!"""
    tot = 0
    for op in ops_40L:
        if op.get("is_zero", False):
            continue
        if op.get("is_fact_cur", False):
            tot += int(op["G_c"].numel()) + int(op["U_c"].numel()) + int(op["D_c"].numel())
            if op.get("U_in") is not None:
                tot += int(op["U_in"].numel())
            if op.get("U_out") is not None:
                tot += int(op["U_out"].numel())
            if op.get("A_mix") is not None:
                tot += int(op["A_mix"].numel())
        else:
            M_ex = int(op["keep_e"].numel())
            tot += M_ex * (3 * D)
            if op.get("A_mix_256") is not None:
                tot += int(op["A_mix_256"].numel())
    return round(base_B + tot / 1e9, 3)


@torch.no_grad()
def build_factorized_cur_op(
    chunks_L: List[Dict[str, torch.Tensor]],
    bundle: Dict[str, Any],
    mcap_v: float,
    sc_L: float,
    K_whole: int,
    M_free: int,
    r_in: int,
    r_out: int,
    U_in: Optional[torch.Tensor],      # [D, r_in] or None
    U_out: Optional[torch.Tensor],     # [D, r_out] or None
    W_g: Optional[torch.Tensor],       # [D, D] for Gram metric
    lam_rel: float = 0.015,
) -> Dict[str, Any]:
    """Build exact `(U_in, U_out)`-factorized `Mixed-SubCUR` where `A_mix` is solved USING THE ACTUAL FACTORIZED BASIS outputs!"""
    F_full_g = bundle["F_full_g"]
    P_g, w_r, tot_sc, K_ff = bundle["P_g"], bundle["w_r"], bundle["tot_sc"], bundle["K_ff"]
    X_g = bundle["X_g"]
    dev = P_g.device
    E, Ng, D = int(F_full_g.shape[0]), int(F_full_g.shape[1]), int(F_full_g.shape[2])

    keep_mask = torch.zeros((E, 512), dtype=torch.bool, device=dev)
    whole_bool = torch.zeros((E,), dtype=torch.bool, device=dev)
    if K_whole > 0:
        K_wmat = (w_r.unsqueeze(1) * K_ff) * w_r.unsqueeze(0)
        w_idx = torch.tensor(_pivoted_cholesky_select(K_wmat, min(K_whole, E)), dtype=torch.long, device=dev)
        whole_bool[w_idx] = True
        keep_mask[w_idx, :] = True
    if M_free > 0:
        sc_rem = tot_sc.masked_fill(keep_mask, -1.0)
        top_g = torch.topk(sc_rem.reshape(-1), k=min(M_free, int((~keep_mask).sum().item())), largest=True).indices
        keep_mask[top_g // 512, top_g % 512] = True

    nz = torch.nonzero(keep_mask, as_tuple=False)
    keep_e, keep_c = nz[:, 0].long(), nz[:, 1].long()
    M_act = int(keep_e.numel())
    act_bool = keep_mask.any(dim=1)
    act_idx = torch.nonzero(act_bool, as_tuple=False).squeeze(-1)
    n_act = int(act_idx.numel())

    r_in_eff = D if U_in is None else int(U_in.shape[1])
    r_out_eff = D if U_out is None else int(U_out.shape[1])
    G_c = torch.empty((M_act, r_in_eff), dtype=torch.bfloat16, device=dev)
    U_c = torch.empty((M_act, r_in_eff), dtype=torch.bfloat16, device=dev)
    D_c = torch.empty((r_out_eff, M_act), dtype=torch.bfloat16, device=dev)

    X_in_g = torch.matmul(X_g, U_in) if U_in is not None else X_g  # [Ng, r_in_eff]
    # Pre-multiply `U_out` by `W_g` once (`W_g_Uout = W_g @ U_out`, `[D, r_out_eff]`) for fast exact `F_fact_g`!
    U_out_g = (torch.matmul(W_g, U_out) if W_g is not None else U_out) if U_out is not None else W_g

    F_fact_g = torch.zeros((n_act, Ng, D), dtype=torch.bfloat16, device=dev)
    e_to_pos = torch.full((E,), -1, dtype=torch.long, device=dev)
    e_to_pos[act_idx] = torch.arange(n_act, device=dev)

    for ch in chunks_L:
        e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
        m_sub = (keep_e >= e0_i) & (keep_e < e1_i)
        if not m_sub.any():
            continue
        gf, uf = ch["g_full"].float(), ch["u_full"].float()
        df = ch["dn_full"].float() * float(sc_L)
        sm = torch.nonzero(m_sub, as_tuple=False).squeeze(-1)
        le, lc = keep_e[sm] - e0_i, keep_c[sm]
        g_sel = gf[le, lc]
        u_sel = uf[le, lc]
        d_sel = df[le, :, lc].T  # [D, n_sm]
        G_c[sm] = (torch.matmul(g_sel, U_in) if U_in is not None else g_sel).to(torch.bfloat16)
        U_c[sm] = (torch.matmul(u_sel, U_in) if U_in is not None else u_sel).to(torch.bfloat16)
        D_c[:, sm] = (torch.matmul(U_out.T, d_sel) if U_out is not None else d_sel).to(torch.bfloat16)

        # Compute ACTUAL factorized expert outputs `F_fact_g` for every active expert in this chunk!
        for e_abs in range(e0_i, e1_i):
            pos = int(e_to_pos[e_abs].item())
            if pos < 0:
                continue
            m_e = (keep_e == e_abs)
            gk = torch.matmul(X_in_g, G_c[m_e].float().T)  # [Ng, k_e]
            uk = torch.matmul(X_in_g, U_c[m_e].float().T)
            ga = capped_silu(gk, mcap_v) if mcap_v > 0.0 else F.silu(gk)
            yc = torch.matmul(ga * uk, D_c[:, m_e].float().T)  # [Ng, r_out_eff]
            if U_out is not None:
                yg = torch.matmul(yc, U_out_g.T)
            elif W_g is not None:
                yg = torch.matmul(yc, W_g.T)
            else:
                yg = yc
            F_fact_g[pos] = yg.to(torch.bfloat16)
            del gk, uk, ga, yc, yg
        del gf, uf, df

    # Solve exact `K_ss [n_act, n_act]` & `K_sf [n_act, E]` so `A_mix` projects ALL `256` experts onto the factorized basis!
    Fs_flat = F_fact_g.view(n_act, Ng * D)
    Ff_flat = F_full_g.view(E, Ng * D)
    K_ss = torch.zeros((n_act, n_act), dtype=torch.float64, device=dev)
    K_sf = torch.zeros((n_act, E), dtype=torch.float64, device=dev)
    for c0 in range(0, Ng * D, 131072):
        c1 = min(c0 + 131072, Ng * D)
        fs_c = Fs_flat[:, c0:c1].float().double()
        ff_c = Ff_flat[:, c0:c1].float().double()
        K_ss.addmm_(fs_c, fs_c.T)
        K_sf.addmm_(fs_c, ff_c.T)
        del fs_c, ff_c
    K_ss.div_(float(Ng))
    K_sf.div_(float(Ng))
    K_ss = 0.5 * (K_ss + K_ss.T)
    del F_fact_g

    d_aa = torch.diagonal(K_ss).clamp_min(0.0)
    tr_ss = float(d_aa.mean().clamp_min(1e-12).item())
    fr_eff = 1e-4 if M_free == 0 else 0.002
    lam_vec = float(lam_rel) * d_aa + fr_eff * tr_ss
    K_reg = K_ss.clone()
    K_reg[torch.arange(n_act, device=dev), torch.arange(n_act, device=dev)] += lam_vec
    L_ch, info = torch.linalg.cholesky_ex(K_reg)
    X_sol = torch.cholesky_solve(K_sf, L_ch) if int(info.item()) == 0 else torch.linalg.lstsq(K_reg, K_sf).solution
    # Compact `A_mix [E, n_act]` (`keep_e` remapped to `0..n_act-1`!)
    A_mix = X_sol.T.float().contiguous()
    # Pin whole experts cleanly ONLY when unfactorized (`U_in is None and U_out is None`); when factorized, optimal `A_mix` lets other experts heal the factorization residual!
    if U_in is None and U_out is None and whole_bool.any():
        w_pos = e_to_pos[whole_bool]
        w_abs = torch.nonzero(whole_bool, as_tuple=False).squeeze(-1)
        A_mix[w_abs, :] = 0.0
        A_mix[w_abs, w_pos] = 1.0

    keep_e_compact = e_to_pos[keep_e]
    op: Dict[str, Any] = {
        "is_zero": False,
        "is_fact_cur": True,
        "mcap": float(mcap_v),
        "n_alive": n_act,
        "M_act": M_act,
        "r_in": r_in_eff,
        "r_out": r_out_eff,
        "U_in": U_in.to(torch.bfloat16) if U_in is not None else None,
        "U_out": U_out.to(torch.bfloat16) if U_out is not None else None,
        "G_c": G_c,
        "U_c": U_c,
        "D_c": D_c,
        "keep_e": keep_e_compact,
        "A_mix": A_mix.to(torch.bfloat16),
        "out_scale": 1.0,
    }
    yp_chk = eval_fact_cur_op(bundle["xb_chk"], bundle["pb_chk"], op)
    op["body_rms_ratio"] = round(float(yp_chk.norm().item() / bundle["yt_chk_norm"]), 4)
    return op


@torch.no_grad()
def eval_40L_60a(
    engine: Any,
    ops_40L: List[Dict[str, Any]],
    T_list: List[float],
    probes: List[Dict[str, Any]],
    ids_p: torch.Tensor,
    am_p: torch.Tensor,
    lp_list: List[int],
    h_ref_40: List[torch.Tensor],
    run_socratic: bool = True,
    max_new_tokens: int = 96,
) -> Dict[str, Any]:
    """Supports both `FactCUR` (`is_fact_cur`) and `SubCUR` (`is_subcur`) ops seamlessly!"""
    from transformers import DynamicCache
    from frontier_smooth_oracle_xray import SOCRATIC_5_PROMPTS
    from zt_iter43b_40L_silu_voronoi_stein_socratic_breakthrough import _rep4_score

    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    Bp, Tp = int(ids_p.shape[0]), int(ids_p.shape[1])
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
    traj: Dict[str, str] = {}
    for L in range(R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
        a_in, ha, ai = layer.attn_hyper_connection(hp)
        ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
        m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
        mf = m_in.reshape(-1, D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        op = ops_40L[L]
        if op.get("is_zero", False):
            co = torch.zeros_like(mf)
        else:
            px = router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), float(T_list[L]))
            co = eval_fact_cur_op(mf.float(), px, op).to(engine.dtype)
        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        if L in (5, 9, 14, 19, 24, 39):
            hr, h18 = h_ref_40[L].to(dev).float(), hp[:18].float()
            cs, tcs, dcs, sks, nr = [], [], [], [], []
            for i in range(18):
                a_t, b_t = h18[i, 1 : lp_list[i] + 1], hr[i, 1 : lp_list[i] + 1]
                cs.append(float(F.cosine_similarity(a_t.reshape(1, -1), b_t.reshape(1, -1)).item()))
                tcs.append(float(F.cosine_similarity((a_t - a_t.mean(dim=0, keepdim=True)).reshape(1, -1), (b_t - b_t.mean(dim=0, keepdim=True)).reshape(1, -1)).item()))
                dcs.append(float(F.cosine_similarity(h18[i, lp_list[i] : lp_list[i] + 1], hr[i, lp_list[i] : lp_list[i] + 1]).item()))
                sks.append(float(F.cosine_similarity(h18[i, 0:1], hr[i, 0:1]).item()))
                nr.append(float(a_t.norm().item() / b_t.norm().clamp_min(1e-6).item()))
            traj[f"L{L:02d}"] = f"{sum(cs)/18:.2f}(tc={sum(tcs)/18:.2f},dc={sum(dcs)/18:.2f},sk={sum(sks)/18:.2f},{sum(nr)/18:.2f}x)"
    lg = F.linear(engine.final_mixer(hp), engine.lm_head_weight).float()
    sm = score_variant_logits(torch.stack([lg[i, lp_list[i]] for i in range(Bp)], dim=0).cpu(), probes, engine.tokenizer)["summary"]
    out: Dict[str, Any] = {"probes": sm, "traj": traj}

    if run_socratic:
        tok = engine.tokenizer
        eos_ids = {int(engine.text_cfg.eos_token_id)}
        if tok.eos_token_id is not None:
            eos_ids.add(int(tok.eos_token_id))
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            eos_ids.add(im_end)
        soc_out: Dict[str, Any] = {}
        for sk, sprompt in SOCRATIC_5_PROMPTS:
            prompt_ids = tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": sprompt}]), add_special_tokens=False)
            hist = list(prompt_ids)
            cache = DynamicCache(config=engine.text_cfg)
            cur = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
            gen_ids: List[int] = []
            for step in range(max_new_tokens):
                am_s = torch.ones((1, len(hist)), dtype=torch.long, device=dev)
                pe_s, idx_s, conv_s = engine._make_pos_and_masks(cur, am_s, cache=cache)
                hs = engine.embed_tokens(cur).repeat(1, 1, HC)
                for L in range(R):
                    layer = engine.layers[L]
                    if L == 1 and engine.ple_absorber is not None:
                        if step == 0:
                            hs = hs + engine.ple_absorber(cur, hs, engine.embed_tokens.weight).to(engine.dtype)
                        else:
                            p2 = torch.tensor([[hist[-3] if len(hist) >= 3 else -1, hist[-2] if len(hist) >= 2 else -1]], dtype=torch.long, device=dev)
                            hs = hs + engine.ple_absorber(cur, hs, engine.embed_tokens.weight, prev_two_ids=p2).to(engine.dtype)
                    a_in, ha, ai = layer.attn_hyper_connection(hs)
                    ao = layer.linear_attn(a_in, cache=cache, attention_mask=conv_s) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_s, attention_mask=idx_s, cache=cache)[0]
                    m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
                    mf = m_in.reshape(-1, D)
                    sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                    op = ops_40L[L]
                    if op.get("is_zero", False):
                        co = torch.zeros_like(mf)
                    else:
                        px = router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), float(T_list[L]))
                        co = eval_fact_cur_op(mf.float(), px, op).to(engine.dtype)
                    hs = hm + ((co + sh_o).view(1, int(cur.shape[1]), D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
                lg_s = F.linear(engine.final_mixer(hs[:, -1:, :]), engine.lm_head_weight).float()
                nxt = int(lg_s[0, 0].argmax().item())
                if nxt in eos_ids:
                    break
                gen_ids.append(nxt)
                hist.append(nxt)
                cur = torch.tensor([[nxt]], dtype=torch.long, device=dev)
            txt = tok.decode(gen_ids, skip_special_tokens=True).strip()
            soc_out[sk] = {"text": txt, "rep4": _rep4_score(txt), "n_tok": len(gen_ids)}
        out["socratic"] = soc_out
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        torch.manual_seed(0)
        D, r_in, r_out, M, K = 32, 16, 12, 64, 4
        U_in = top_eigvecs_sym(torch.eye(D), r_in, torch.device("cpu"))
        U_out = top_eigvecs_sym(torch.eye(D), r_out, torch.device("cpu"))
        op = {
            "is_zero": False, "is_fact_cur": True, "mcap": 1.28, "out_scale": 1.0,
            "U_in": U_in.to(torch.bfloat16), "U_out": U_out.to(torch.bfloat16),
            "G_c": torch.randn(M, r_in).to(torch.bfloat16),
            "U_c": torch.randn(M, r_in).to(torch.bfloat16),
            "D_c": torch.randn(r_out, M).to(torch.bfloat16),
            "keep_e": torch.randint(0, K, (M,)),
            "A_mix": torch.randn(8, K).to(torch.bfloat16),
        }
        y = eval_fact_cur_op(torch.randn(5, D), F.softmax(torch.randn(5, 8), dim=-1), op)
        assert y.shape == (5, D)
        # Verify honest 25L param count for `r_in=768, r_out=512, K=44` (`22,528` neurons/layer -> `48.8M/layer` -> `2.91B < 2.94B`!):
        ops_25 = [{
            "is_zero": False, "is_fact_cur": True,
            "U_in": torch.empty(2048, 768), "U_out": torch.empty(2048, 512),
            "G_c": torch.empty(22528, 768), "U_c": torch.empty(22528, 768), "D_c": torch.empty(512, 22528),
            "A_mix": torch.empty(256, 44),
        } for _ in range(25)] + [make_true_zero_op(2048)] * 15
        b = est_params_B_60a(ops_25, D=2048, base_B=1.690)
        assert b < 2.94, f"Over budget: {b}"
        print(f"[zt_iter60a SMOKE PASS] FactCUR forward OK & K=44 (r_in=768, r_out=512) honest dense budget = {b:.3f}B < 2.94B!")
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    core_ids = get_core_bpe_ascii_ids(tok, max_id=16384)
    ids_s11, dec_s11_i = build_s11_uncond_asst_wgraph(engine.embed_tokens.weight.data, engine.lm_head_weight.data, tok, core_ids, n_seqs=160, a_len=40, seed=561)

    _gobj = torch.load(str(GSYS_44A_CACHE), map_location="cpu", weights_only=False) if GSYS_44A_CACHE.exists() else {"G_sys": compute_whole_system_floor39_gsys(engine, ids_s11, n_batches=24, bs=2)}
    G_sys_40: List[torch.Tensor] = _gobj["G_sys"] if isinstance(_gobj, dict) else _gobj
    W_g_25 = [build_gsys_sqrt(G_sys_40[L], beta=0.85, power=0.25, dev=dev).cpu() for L in range(25)]

    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = [len(s) - 1 for s in p_toks]
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1

    # Intrinsic median scales `sc_50_65` (~12s):
    m_t8 = capture_oracle_s_traj(engine, ids_s11, [-1.0] * R, [0.0] * R, [1.0] * R, zero_set=set(), max_L=25)
    T_50_65 = [0.50 if L < 6 else 0.65 for L in range(R)]
    mc_25 = [1.28 if L < 25 else 0.0 for L in range(R)]
    sc_50_65 = [1.0] * R
    for L in range(25):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        X_sc = m_t8[L][:, 1:, :].float().reshape(-1, D)[::13][:512].to(dev)
        yn = eval_true_top8_chunks(chunks_L, X_sc, rw_f).norm(dim=-1)
        ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", T_50_65[L], 1.28, 1.0)
        sc_50_65[L] = min(12.0, max(0.5, float(torch.median(yn / ys.norm(dim=-1).clamp_min(1e-6)).item())))
        del chunks_L, X_sc, yn, ys
    del m_t8
    z_25_39 = set(range(25, 40))

    m_s11_5065 = capture_oracle_s_traj(engine, ids_s11, T_50_65, mc_25, sc_50_65, zero_set=z_25_39, max_L=25)

    # Capture Oracle `h_ref_5065`, `h_fin_ref` (for `lm_head` SVD audit!), and unseen inputs on `L03, L05, L09, L15, L21`:
    unseen_in: Dict[int, Dict[str, torch.Tensor]] = {}
    h_ref_5065: List[torch.Tensor] = []
    h_fin_oracle_p: Optional[torch.Tensor] = None
    with torch.no_grad():
        pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
        hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
        for L in range(R):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(hp)
            ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
            if L in (3, 5, 9, 15, 21):
                m_r = m_in[:18].float()
                unseen_in[L] = {
                    "body": torch.cat([m_r[i, 1 : lp_list[i]] for i in range(18)], dim=0).cpu(),
                    "dec": torch.stack([m_r[i, lp_list[i]] for i in range(18)], dim=0).cpu(),
                }
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            if L in z_25_39:
                co = torch.zeros_like(mf)
            else:
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                co = eval_chunks_mode(chunks_L, mf.float(), layer.mlp.gate.weight.float().to(dev), "soft", T_50_65[L], mc_25[L], sc_50_65[L]).to(engine.dtype)
                del chunks_L
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            h_ref_5065.append(hp[:18].cpu())
        h_fin_oracle_p = engine.final_mixer(hp).float().cpu()
        del hp

    # =========================================================================
    # PART 1 (45s): 10,000× MECHANISM #1 — CROSS-LAYER POOLED HIGHWAY BANK (`16 -> 48 -> 80 -> 144 -> 400` EXPERTS AT `2.93B`!)
    # =========================================================================
    print("\n=== [PART 1: 10,000× MECHANISM #1 — CROSS-LAYER POOLED HIGHWAY BANK (`L-w..L+w` & ALL-25L `400` EXPERTS!)] ===", flush=True)
    # First select 16 `PivChol` whole experts per layer `L = 0..24` (`400` real Qwen4 experts = `2.93B`!) and store their CPU weights!
    pool_experts: List[Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = []  # (L, G[16,512,D], U[16,512,D], D[16,D,512])
    for L in range(25):
        Tv, mc, sc = T_50_65[L], mc_25[L], sc_50_65[L]
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        Wg_L = W_g_25[L].to(dev)
        bL = precompute_layer_cone_bundle(chunks_L, m_s11_5065[L], dec_s11_i, rw_f, Tv, mc, sc, W_g=Wg_L, n_gram=256)
        K_wmat = (bL["w_r"].unsqueeze(1) * bL["K_ff"]) * bL["w_r"].unsqueeze(0)
        sel16 = _pivoted_cholesky_select(K_wmat, 16)
        Gs, Us, Ds = [], [], []
        sel_set = {e: idx for idx, e in enumerate(sel16)}
        g_arr = [None] * 16; u_arr = [None] * 16; d_arr = [None] * 16
        for ch in chunks_L:
            e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
            for e_abs in range(e0_i, e1_i):
                if e_abs in sel_set:
                    k = sel_set[e_abs]
                    g_arr[k] = ch["g_full"][e_abs - e0_i].to(torch.bfloat16).cpu()
                    u_arr[k] = ch["u_full"][e_abs - e0_i].to(torch.bfloat16).cpu()
                    d_arr[k] = (ch["dn_full"][e_abs - e0_i].float() * float(sc)).to(torch.bfloat16).cpu()
        pool_experts.append((L, torch.stack(g_arr, dim=0), torch.stack(u_arr, dim=0), torch.stack(d_arr, dim=0)))
        del chunks_L, Wg_L, bL
    torch.cuda.empty_cache()

    p1_pool_res: Dict[str, Any] = {}
    for L in (3, 5, 9, 15, 21):
        Tv, mc, sc = T_50_65[L], mc_25[L], sc_50_65[L]
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        Wg_L = W_g_25[L].to(dev)
        bundle = precompute_layer_cone_bundle(chunks_L, m_s11_5065[L], dec_s11_i, rw_f, Tv, mc, sc, W_g=Wg_L, n_gram=320)
        X_g, F_full_g = bundle["X_g"], bundle["F_full_g"]
        Ng = int(X_g.shape[0])
        x_b, x_d = unseen_in[L]["body"].to(dev), unseen_in[L]["dec"].to(dev)
        p_b, p_d = router_probs_any(x_b, rw_f, Tv), router_probs_any(x_d, rw_f, Tv)
        yt_b = eval_chunks_mode(chunks_L, x_b, rw_f, "soft", Tv, mc, sc)
        yt_d = eval_chunks_mode(chunks_L, x_d, rw_f, "soft", Tv, mc, sc)

        # Evaluate ALL 400 pooled experts ONCE on `X_g`, `x_b`, `x_d`!
        F_pool_g = torch.empty((400, Ng, D), dtype=torch.bfloat16, device=dev)
        F_pool_b = torch.empty((400, int(x_b.shape[0]), D), dtype=torch.bfloat16, device=dev)
        F_pool_d = torch.empty((400, int(x_d.shape[0]), D), dtype=torch.bfloat16, device=dev)
        for Lp, Gp, Up, Dp in pool_experts:
            gf, uf, df = Gp.to(dev).float(), Up.to(dev).float(), Dp.to(dev).float()
            df_g = torch.einsum("dk,ekc->edc", Wg_L, df)
            for src_x, dst_t, use_g in ((X_g, F_pool_g, True), (x_b, F_pool_b, False), (x_d, F_pool_d, False)):
                gx = torch.einsum("ecd,nd->enc", gf, src_x)
                ux = torch.einsum("ecd,nd->enc", uf, src_x)
                ga = capped_silu(gx, mc)
                dst_t[Lp * 16 : (Lp + 1) * 16] = torch.einsum("edc,enc->end", df_g if use_g else df, ga * ux).to(torch.bfloat16)
                del gx, ux, ga
            del gf, uf, df, df_g

        # Precompute `K_pp [400, 400]` & `K_pf [400, 256]` ONCE!
        Fp_flat = F_pool_g.view(400, Ng * D)
        Ff_flat = F_full_g.view(256, Ng * D)
        K_pp = torch.zeros((400, 400), dtype=torch.float64, device=dev)
        K_pf = torch.zeros((400, 256), dtype=torch.float64, device=dev)
        for c0 in range(0, Ng * D, 131072):
            c1 = min(c0 + 131072, Ng * D)
            fp_c = Fp_flat[:, c0:c1].float().double()
            ff_c = Ff_flat[:, c0:c1].float().double()
            K_pp.addmm_(fp_c, fp_c.T)
            K_pf.addmm_(fp_c, ff_c.T)
            del fp_c, ff_c
        K_pp.div_(float(Ng)); K_pf.div_(float(Ng))
        K_pp = 0.5 * (K_pp + K_pp.T)

        row_p: Dict[str, Any] = {}
        print(f"  L{L:02d} Cross-Layer Pool (T={Tv}):", flush=True)
        for wname, L_lo, L_hi in (
            ("Self_16", L, L),
            ("Win1_48", max(0, L - 1), min(24, L + 1)),
            ("Win2_80", max(0, L - 2), min(24, L + 2)),
            ("Win4_144", max(0, L - 4), min(24, L + 4)),
            ("All25L_400", 0, 24),
        ):
            idx_p_e = torch.arange(L_lo * 16, (L_hi + 1) * 16, device=dev)
            K_sub = K_pp[idx_p_e][:, idx_p_e].clone()
            tr_s = float(torch.diagonal(K_sub).mean().clamp_min(1e-12).item())
            K_sub[torch.arange(len(idx_p_e), device=dev), torch.arange(len(idx_p_e), device=dev)] += 0.02 * tr_s
            A_w = torch.linalg.solve(K_sub, K_pf[idx_p_e, :]).T.float()  # [256, n_pool]
            pb_eff = torch.matmul(p_b, A_w)  # [Nb, n_pool]
            pd_eff = torch.matmul(p_d, A_w)
            yp_b = torch.einsum("nk,knd->nd", pb_eff, F_pool_b[idx_p_e].float())
            yp_d = torch.einsum("nk,knd->nd", pd_eff, F_pool_d[idx_p_e].float())
            rb, rmb = _r2(yt_b, yp_b)
            rd, _ = _r2(yt_d, yp_d)
            bg, _ = _r2(yt_b @ Wg_L, yp_b @ Wg_L)
            bc = _cent_r2(yt_b, yp_b)
            row_p[wname] = {"n_exp": int(len(idx_p_e)), "B_cent": bc, "B_gsys": bg, "B_rms": rmb, "DEC": rd}
            print(f"    {wname:<12} ({len(idx_p_e):3d} exp) | B_cent={bc:+.4f} B_gsys={bg:+.4f} ({rmb:.2f}x) | DEC={rd:+.4f}", flush=True)
        p1_pool_res[f"L{L:02d}"] = row_p
        del chunks_L, bundle, Wg_L, F_pool_g, F_pool_b, F_pool_d, K_pp, K_pf
    del pool_experts
    torch.cuda.empty_cache()

    # =========================================================================
    # PART 2 (60s): 10,000× MECHANISM #2 — ISO-BUDGET `50M/LAYER` (`2.93B`) FACTORIZED `(Σ_x, G_sys)` NONLINEAR BANK!
    # =========================================================================
    print("\n=== [PART 2: 10,000× MECHANISM #2 — ISO-BUDGET `50M/LAYER` (`2.93B`) FACTORIZED `(Σ_x, G_sys)` BANK (`K = 16 -> 64`!)] ===", flush=True)
    p2_fact_res: Dict[str, Any] = {}
    fact_specs = [
        # (name, K_whole, M_free, r_in, r_out) — EVERY ONE STRICTLY ~50M/layer (<= 2.93B across 25L!)
        ("F0_Base_K16_2048_2048", 16, 0, 2048, 2048),
        ("F1_D512_K21_2048_512", 21, 0, 2048, 512),
        ("F2_D256_K22_2048_256", 22, 0, 2048, 256),
        ("F3_In1024_D512_K35", 35, 0, 1024, 512),
        ("F4_In768_D512_K44", 44, 0, 768, 512),
        ("F5_In768_D256_K50", 50, 0, 768, 256),
        ("F6_In512_D384_K64", 64, 0, 512, 384),
        ("F7_In768_D512_Sub22K", 0, 22528, 768, 512),
        ("F8_In512_D384_Sub33K", 0, 33000, 512, 384),
        ("F9_D512_Sub10K", 0, 10500, 2048, 512),
    ]
    for L in (3, 5, 9, 15, 21):
        Tv, mc, sc = T_50_65[L], mc_25[L], sc_50_65[L]
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        Wg_L = W_g_25[L].to(dev)
        x_b, x_d = unseen_in[L]["body"].to(dev), unseen_in[L]["dec"].to(dev)
        p_b, p_d = router_probs_any(x_b, rw_f, Tv), router_probs_any(x_d, rw_f, Tv)
        yt_b = eval_chunks_mode(chunks_L, x_b, rw_f, "soft", Tv, mc, sc)
        yt_d = eval_chunks_mode(chunks_L, x_d, rw_f, "soft", Tv, mc, sc)

        # Compute exact `Σ_x = E[x x^T]` on `S11` (BODY + DEC + SINK) and `G_sys[L]` eigenvectors ONCE!
        mf_L = m_s11_5065[L].to(dev).float()
        X_cov = mf_L.reshape(-1, D)
        Sigma_x = (X_cov.double().T @ X_cov.double()) / float(X_cov.shape[0])
        # Print intrinsic effective rank of `Σ_x` and `G_sys[L]` on `L`!
        ev_x = torch.linalg.eigvalsh(0.5 * (Sigma_x + Sigma_x.T)).clamp_min(0.0).flip(0)
        ev_g = torch.linalg.eigvalsh(0.5 * (G_sys_40[L].to(dev).double() + G_sys_40[L].to(dev).double().T)).clamp_min(0.0).flip(0)
        cum_x = (ev_x.cumsum(0) / ev_x.sum().clamp_min(1e-12))
        cum_g = (ev_g.cumsum(0) / ev_g.sum().clamp_min(1e-12))
        print(f"  L{L:02d} Spectrum: Σ_x(r512={100*cum_x[511]:.1f}%, r768={100*cum_x[767]:.1f}%, r1024={100*cum_x[1023]:.1f}%) | G_sys(r256={100*cum_g[255]:.1f}%, r384={100*cum_g[383]:.1f}%, r512={100*cum_g[511]:.1f}%)", flush=True)

        u_in_map = {r: (None if r >= D else top_eigvecs_sym(Sigma_x, r, dev)) for r in (512, 768, 1024, 2048)}
        u_out_map = {r: (None if r >= D else top_eigvecs_sym(G_sys_40[L], r, dev)) for r in (256, 384, 512, 2048)}
        bundle = precompute_layer_cone_bundle(chunks_L, m_s11_5065[L], dec_s11_i, rw_f, Tv, mc, sc, W_g=Wg_L, n_gram=384)

        row_f: Dict[str, Any] = {}
        for fn, kw, mf_n, ri, ro in fact_specs:
            op_f = build_factorized_cur_op(chunks_L, bundle, mc, sc, kw, mf_n, ri, ro, u_in_map[ri], u_out_map[ro], Wg_L)
            p_m = (est_params_B_60a([op_f] * 25 + [make_true_zero_op(D)] * 15, D=D, base_B=1.690))
            yp_b, yp_d = eval_fact_cur_op(x_b, p_b, op_f), eval_fact_cur_op(x_d, p_d, op_f)
            rb, rmb = _r2(yt_b, yp_b)
            rd, _ = _r2(yt_d, yp_d)
            bg, _ = _r2(yt_b @ Wg_L, yp_b @ Wg_L)
            bc = _cent_r2(yt_b, yp_b)
            row_f[fn] = {"est_B_25L": p_m, "B_cent": bc, "B_gsys": bg, "B_rms": rmb, "DEC": rd}
            print(f"    {fn:<23} ({p_m:.3f}B) | B_cent={bc:+.4f} B_gsys={bg:+.4f} ({rmb:.2f}x) | DEC={rd:+.4f}", flush=True)
            del op_f
        p2_fact_res[f"L{L:02d}"] = row_f
        del chunks_L, bundle, Wg_L, Sigma_x, u_in_map, u_out_map
    torch.cuda.empty_cache()

    # =========================================================================
    # PART 3 (2.5m): EXACT `K` PHASE-TRANSITION RULER (`K = 16, 24, 32, 48`) + `lm_head` `0`-DREAMING SVD AUDIT + BEST PART 2 FULL-40L!
    # =========================================================================
    print("\n=== [PART 3A: `lm_head` `0`-DREAMING `S11` COVARIANCE SVD AUDIT (`0.509B` POTENTIAL SAVINGS!)] ===", flush=True)
    # Run `S11` forward through Oracle (25L + 15L ZERO) to capture exact `h_fin_s11` covariance for `0`-dreaming `lm_head` SVD!
    N_s11, T_s11 = int(ids_s11.shape[0]), int(ids_s11.shape[1])
    C_hfin = torch.zeros((D, D), dtype=torch.float64, device=dev)
    n_hf = 0
    with torch.no_grad():
        for b0 in range(0, min(64, N_s11), 16):
            b1 = min(b0 + 16, min(64, N_s11))
            ib = ids_s11[b0:b1].to(dev)
            ab = torch.ones((b1 - b0, T_s11), dtype=torch.long, device=dev)
            pe_b, idx_b, conv_b = engine._make_pos_and_masks(ib, ab, cache=None)
            h = engine.embed_tokens(ib).repeat(1, 1, HC)
            for L in range(R):
                layer = engine.layers[L]
                if L == 1 and engine.ple_absorber is not None:
                    h = h + engine.ple_absorber(ib, h, engine.embed_tokens.weight).to(engine.dtype)
                a_in, ha, ai = layer.attn_hyper_connection(h)
                ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_b) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_b, attention_mask=idx_b, cache=None)[0]
                m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
                mf = m_in.reshape(-1, D)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                if L in z_25_39:
                    co = torch.zeros_like(mf)
                else:
                    chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                    co = eval_chunks_mode(chunks_L, mf.float(), layer.mlp.gate.weight.float().to(dev), "soft", T_50_65[L], mc_25[L], sc_50_65[L]).to(engine.dtype)
                    del chunks_L
                h = hm + ((co + sh_o).view(b1 - b0, T_s11, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            hf = engine.final_mixer(h).float().reshape(-1, D)
            C_hfin.add_(hf.double().T @ hf.double())
            n_hf += int(hf.shape[0])
            del h, hf
    C_hfin.div_(float(max(1, n_hf)))
    lm_svd_res: Dict[str, Any] = {}
    hfp_g = h_fin_oracle_p.to(dev)
    for r_lm in (2048, 1280, 1024, 768, 512):
        if r_lm >= D:
            lg = F.linear(hfp_g, engine.lm_head_weight).float()
        else:
            U_lm = top_eigvecs_sym(C_hfin, r_lm, dev)
            lg = F.linear(torch.matmul(torch.matmul(hfp_g, U_lm), U_lm.T).to(engine.dtype), engine.lm_head_weight).float()
        sm = score_variant_logits(torch.stack([lg[i, lp_list[i]] for i in range(Bp)], dim=0).cpu(), probes, tok)["summary"]
        ov, tr = sm["overall_reasoning"], sm["trivia_trap"]
        save_B = round((1.0 - r_lm / 2048.0) * 0.509, 3)
        lm_svd_res[f"r{r_lm}"] = {"save_B": save_B, "ch": ov["choice_acc"], "t1": ov["top1_acc"], "p": ov["mean_prob"], "m": ov["mean_margin"]}
        print(f"  [lm_head S11-SVD r={r_lm:4d} (saves +{save_B:.3f}B!)] | ch={100*ov['choice_acc']:4.1f}% t1={100*ov['top1_acc']:4.1f}% p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} TRIV={100*tr['top1_acc']:4.1f}%", flush=True)
    del C_hfin, hfp_g

    print("\n=== [PART 3B: EXACT `K` PHASE-TRANSITION RULER (`K = 16, 24, 32, 48` FULL-40L) + BEST `<= 2.93B` FACTORIZED WINNER] ===", flush=True)
    def _to_cpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in op.items()}

    def _to_gpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in op.items()}

    zero_15_cpu = [make_true_zero_op(D) for _ in range(15)]

    # Auto-pick best `<= 2.935B` factorized spec from Part 2!
    def _score_f(fn: str) -> float:
        return sum(p2_fact_res[f"L{L:02d}"][fn]["B_gsys"] + 0.5 * p2_fact_res[f"L{L:02d}"][fn]["B_cent"] for L in (3, 5, 9, 15, 21))

    best_fn = max((s[0] for s in fact_specs[1:]), key=_score_f)
    best_fspec = [s for s in fact_specs if s[0] == best_fn][0]
    print(f"  [Auto-Selected Part 2 Factorized Winner] {best_fn} -> {best_fspec}", flush=True)

    # Build `K=24, 32, 48` Ruler + `Best Factorized (<= 2.93B)` in ONE single pass over `L00..24` (~65s)!
    ops_k24: List[Dict[str, Any]] = []
    ops_k32: List[Dict[str, Any]] = []
    ops_k48: List[Dict[str, Any]] = []
    ops_fwin: List[Dict[str, Any]] = []
    for L in range(25):
        Tv, mc, sc = T_50_65[L], mc_25[L], sc_50_65[L]
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        Wg_L = W_g_25[L].to(dev)
        bundle = precompute_layer_cone_bundle(chunks_L, m_s11_5065[L], dec_s11_i, rw_f, Tv, mc, sc, W_g=Wg_L, n_gram=384)
        for K_r, lst in ((24, ops_k24), (32, ops_k32), (48, ops_k48)):
            op_r = build_cone_mixed_ops_from_bundle(chunks_L, bundle, mc, sc, M_total=K_r * 512, K_whole=K_r, W_g=Wg_L, configs=[("a0", 0.0, 0.015, 1e-4, 0.0, 1.0)])["a0"]
            lst.append(_to_cpu(op_r))
        # Build `best_fspec` (`<= 2.93B`):
        _, kw_f, mf_f, ri_f, ro_f = best_fspec
        X_cov = m_s11_5065[L].to(dev).float().reshape(-1, D)
        U_in_f = None if ri_f >= D else top_eigvecs_sym((X_cov.double().T @ X_cov.double()) / float(X_cov.shape[0]), ri_f, dev)
        U_out_f = None if ro_f >= D else top_eigvecs_sym(G_sys_40[L], ro_f, dev)
        op_fw = build_factorized_cur_op(chunks_L, bundle, mc, sc, kw_f, mf_f, ri_f, ro_f, U_in_f, U_out_f, Wg_L)
        ops_fwin.append(_to_cpu(op_fw))
        del chunks_L, bundle, Wg_L, U_in_f, U_out_f, X_cov
    del m_s11_5065
    torch.cuda.empty_cache()

    ruler_res: Dict[str, Any] = {}
    verified_saved = False
    for cname, ops_raw, run_soc in (
        ("Ruler_K24_Gsys_EnC100", apply_energy_conservation(ops_k24, 1.00, 2.20) + zero_15_cpu, True),
        ("Ruler_K32_Gsys_EnC100", apply_energy_conservation(ops_k32, 1.00, 2.20) + zero_15_cpu, True),
        ("Ruler_K48_Gsys_EnC100", apply_energy_conservation(ops_k48, 1.00, 2.20) + zero_15_cpu, True),
        (f"FactWin_{best_fn}_EnC100", apply_energy_conservation(ops_fwin, 1.00, 2.20) + zero_15_cpu, True),
    ):
        est_B = est_params_B_60a(ops_raw, D=D, base_B=1.690)
        ev = eval_40L_60a(engine, [_to_gpu(o) for o in ops_raw], T_50_65, probes, ids_p, am_p, lp_list, h_ref_5065, run_socratic=run_soc, max_new_tokens=96)
        torch.cuda.empty_cache()
        ov, tr = ev["probes"]["overall_reasoning"], ev["probes"]["trivia_trap"]
        ruler_res[cname] = {"est_B": est_B, "Full_40L": ev}
        print(
            f"\n  [{cname}] ({est_B:.3f}B) | ch={100*ov['choice_acc']:.1f}% t1={100*ov['top1_acc']:.1f}% "
            f"p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} | TRIV={100*tr['top1_acc']:.1f}% (p={tr['mean_prob']:.3f})",
            flush=True,
        )
        print(f"    traj: {ev['traj']}", flush=True)
        for sk, sv in ev.get("socratic", {}).items():
            print(f"    [{sk}] rep4={sv['rep4']:.3f}: {sv['text'].replace(chr(10), ' / ')[:160]}", flush=True)
        if (not verified_saved) and est_B <= 2.94 and ov["top1_acc"] >= 0.555 and tr["top1_acc"] <= 0.125:
            torch.save({"name": cname, "est_B": est_B, "T_list": T_50_65, "ops_40L": ops_raw, "metrics": ruler_res[cname]}, str(IMMUTABLE_60A_SNAP))
            verified_saved = True
            print(f"\n  *** [IMMUTABLE VERIFIED CHECKPOINT SAVED!] -> {IMMUTABLE_60A_SNAP} ({cname}, {est_B:.3f}B, t1={100*ov['top1_acc']:.1f}%) ***", flush=True)

    out = {
        "phase": "zt_iter60a_10000x_stepback_crosslayer_pool_factorized_and_ruler",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "best_fact": best_fn,
        "verified_saved": verified_saved,
        "p1_pool_res": p1_pool_res,
        "p2_fact_res": p2_fact_res,
        "lm_svd_res": lm_svd_res,
        "ruler_res": ruler_res,
    }
    _atomic_json_save(out, out_dir / "zt_iter60a_10000x_stepback_crosslayer_pool_factorized_and_ruler.json")
    print(f"\n[DONE] ZT-Iter 60A complete in {(time.time() - t0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
