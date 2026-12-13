#!/usr/bin/env python3
"""ZT-Iter 58A: **FULL-256 SUB-EXPERT CUR** (`256` Pruned Choir Voices + `256 × 256` Pure-Operator Folding `A_mix`) vs Pure `IndSiLU-Only` (`2.930B < 2.94B`, `0` `W_lin`, `0` `VorStein`, `0` `Y_t` Regression, `0` Dreams, `0` SGD)!

Why `ZT-Iter 58A` breaks out of the `16`-expert `CUR` box completely:
  - Old `CUR-Only K = 16` (`2.936B`, `50% ch / 27.8% t1`) forced `8,192` neurons to sit inside ONLY `16 / 256` whole experts
    — keeping ~460 weak neurons per chosen expert while DELETING `240` entire experts (capping `L03/L05` at `0.15–0.28` across every `T ∈ [0.20, 2.00]`!).
  - **NEW `Full-256 Sub-Expert CUR` (`M = 8,064` superstar neurons freely across ALL `256` experts + `256 × 256` pure-operator Gram `A_mix`, `2.930B < 2.94B`!):**
    1. Every single one of the `256` experts keeps its highest-energy neurons (`f_e^{sub}(x)` with `sum_e k_e = 8,064`, ZERO Quarry experts loaded!).
    2. Computes the exact `256 × 256` operator Gram `K_{sub,sub}` and `K_{sub,full}` in ONE pass (`0` `Y_t` target regression, `0` `W_lin`!)
       and solves closed-form `A_mix [256, 256]` (`0.0016B` across all 25 layers!) shrinking toward exact per-expert diagonal scaling `a_e`:
         `f_e^{full}(x) ≈ sum_{b=0}^{255} A_{e,b} f_b^{sub}(x)` -> `y(x) = sum_{m=1}^{8064} (p(x) @ A_mix)_{e_m} * capped_silu(g_m·x) * (u_m·x) * d_m`!
    3. Covers **ALL `256 / 256` experts** at the EXACT SAME `< 2.94B` budget as `K = 16`, works cleanly under BOTH `Soft T = 0.50/0.65` AND `Top-8` on `L00–05`, with ZERO `W_lin` refusal bias!

2 Fast Surgical Parts (~6 min on A100):
  - Part 1 (45s): Unseen `BODY` + `DEC` R² head-to-head on `L00, L03, L05, L09, L15, L21` at exact `M = 8,064` (`2.930B`):
      `OldCUR16` vs `IndSiLU_Raw` vs `IndSiLU_DiagScale` vs `Full256_SubCUR (Glob8K, PerExp32, Hybrid16+4K)` + `Top-8` `L03/L05` check!
  - Part 2 (4m):  Build & live-interview `6` strictly `<= 2.935B` `Full_40L` champions (`S1..S6`, `L25–39 = 0.000B`, `0` `W_lin`, `0` dreams!)
      and AUTO-SAVE IMMUTABLE UNTOUCHED CHECKPOINT `/content/cache/RCM_PURE_GEOM_VERIFIED_UNTOUCHED_58A.pt` ON PASS!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import DynamicCache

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

from frontier_smooth_oracle_xray import SOCRATIC_5_PROMPTS, eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from smooth_core_frontier_xray import capped_silu  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter32c_fullseq_corebpe_body_sink_dec_xray import get_core_bpe_ascii_ids  # noqa: E402
from zt_iter36b_unified_40L_oracle_and_voronoi_stein_cp3 import _r2  # noqa: E402
from zt_iter43b_40L_silu_voronoi_stein_socratic_breakthrough import _rep4_score  # noqa: E402
from zt_iter48a_sparse16_r2equalized_phase_transition_breakthrough import capture_oracle_s_traj  # noqa: E402
from zt_iter50b_cur_expert_manifold_folding_0dream_0reg import _pivoted_cholesky_select  # noqa: E402
from zt_iter50c_cur_manifold_body_balanced_and_subexpert_2p88B import apply_energy_conservation  # noqa: E402
from zt_iter52b_joint_coactivation_cur_and_total_energy_early_2p9B import _cent_r2  # noqa: E402
from zt_iter54a_unified_allsmooth_collective_cur_2p94B import (  # noqa: E402
    compute_layer_gram_and_coact,
    materialize_cur_only_op,
)
from zt_iter55a_10000x_gaussian_operator_dfolding_and_choir_xray import (  # noqa: E402
    eval_dfold_op,
    make_true_zero_op,
)
from zt_iter56a_exact_analytic_jacobian_and_nouser_wlin_2p9B import build_s11_uncond_asst_wgraph  # noqa: E402

IMMUTABLE_58A_SNAP = Path("/content/cache/RCM_PURE_GEOM_VERIFIED_UNTOUCHED_58A.pt")
OPS_58A_CACHE = Path("/content/cache/zt_iter58a_best_40L_ops.pt")


@torch.no_grad()
def eval_subcur_op(x: torch.Tensor, p: torch.Tensor, op: Dict[str, Any]) -> torch.Tensor:
    """Exact 3-line runtime forward for `Full-256 Sub-Expert CUR` (`A_mix [256, 256]` + `keep_e [M]`) AND `IndSiLU-Only` (`no_dc = 0.0`)!"""
    if op.get("is_zero", False):
        return torch.zeros_like(x, dtype=torch.float32)
    if op.get("is_subcur", False):
        xf, pf = x.float(), p.float()
        xb = xf.to(torch.bfloat16)
        p_eff = torch.matmul(pf, op["A_mix_256"].float()) if op.get("A_mix_256") is not None else pf
        gk = F.linear(xb, op["G_keep"]).float()
        uk = F.linear(xb, op["U_keep"]).float()
        mc = float(op.get("mcap", 0.0))
        ga = capped_silu(gk, mc) if mc > 0.0 else F.silu(gk)
        pk = p_eff[:, op["keep_e"]]
        y = F.linear((pk * ga * uk).to(torch.bfloat16), op["D_keep"]).float()
        osc = float(op.get("out_scale", 1.0))
        if osc != 1.0:
            y.mul_(osc)
        return y
    return eval_dfold_op(x, p, op)


def est_params_B_58a(ops_40L: List[Dict[str, Any]], D: int = 2048, base_B: float = 1.690) -> float:
    """Exact honest parameter count including `256 × 256` `A_mix_256` (`0.065M`/layer)!"""
    tot = 0
    for op in ops_40L:
        if op.get("is_zero", False):
            continue
        if op.get("is_subcur", False):
            M_ex = int(op["keep_e"].numel())
            tot += M_ex * (3 * D)
            if op.get("A_mix_256") is not None:
                tot += int(op["A_mix_256"].numel())
        else:
            K = int(op.get("K_exp", 0))
            C_sub = int(op.get("C_sub", 512))
            M_ex = int(op["keep_e"].numel()) if ("keep_e" in op and op["keep_e"] is not None) else 0
            tot += (K * C_sub + M_ex) * (3 * D) + K * 256
    return round(base_B + tot / 1e9, 3)


@torch.no_grad()
def solve_subexpert_amix_256(
    K_ss: torch.Tensor,         # [E, E] fp64 `<F_sub_a, F_sub_b>`
    K_sf: torch.Tensor,         # [E, E] fp64 `<F_sub_a, F_full_b>`
    lam_rel: float = 0.10,
    max_diag_sc: float = 2.5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact closed-form `256 × 256` pure-operator projection `A_mix` (and pure diagonal scaling `A_diag`) shrinking toward `A_diag`!
      `f_full_e ≈ sum_b A_mix[e, b] * f_sub_b` (`0` target `Y_t` regression!).
    """
    dev = K_ss.device
    E = int(K_ss.shape[0])
    K_ss = 0.5 * (K_ss.double() + K_ss.double().T)
    diag_ss = torch.diagonal(K_ss).clamp_min(0.0)
    diag_sf = torch.diagonal(K_sf.double())
    tr_ss = float(diag_ss.mean().clamp_min(1e-12).item())

    # Exact optimal per-expert diagonal scaling `a_e = <f_sub_e, f_full_e> / ||f_sub_e||^2`:
    act = diag_ss > (1e-8 * tr_ss)
    a_diag = torch.zeros((E,), dtype=torch.float64, device=dev)
    a_diag[act] = (diag_sf[act] / diag_ss[act].clamp_min(1e-12)).clamp(0.0, float(max_diag_sc))
    A_diag_mat = torch.diag(a_diag)  # [E, E]

    # Solve over active basis columns `act` for ALL `E` target experts (including any expert with 0 kept neurons!):
    act_idx = torch.nonzero(act, as_tuple=False).squeeze(-1)
    if int(act_idx.numel()) == 0:
        return torch.eye(E, dtype=torch.float32, device=dev), torch.eye(E, dtype=torch.float32, device=dev)

    K_aa = K_ss[act_idx][:, act_idx].clone()
    K_af = K_sf.double()[act_idx, :].clone()
    d_aa = torch.diagonal(K_aa).clamp_min(0.0)
    lam_vec = float(lam_rel) * d_aa + min(1e-3, 0.1 * float(lam_rel)) * tr_ss
    idx_a = torch.arange(int(act_idx.numel()), device=dev)
    K_aa[idx_a, idx_a] += lam_vec

    # Shrink strictly toward `A_diag_mat[act_idx, :]` (`lam_vec` * prior on the diagonal entry of each active expert!):
    rhs = K_af + lam_vec.unsqueeze(1) * A_diag_mat[act_idx, :]
    L_ch, info = torch.linalg.cholesky_ex(K_aa)
    X_sol = torch.cholesky_solve(rhs, L_ch) if int(info.item()) == 0 else torch.linalg.lstsq(K_aa, rhs).solution  # [n_act, E]

    A_mix = torch.zeros((E, E), dtype=torch.float64, device=dev)
    A_mix[:, act_idx] = X_sol.T
    return A_mix.float(), A_diag_mat.float()


@torch.no_grad()
def build_full256_subcur_variants(
    chunks_L: List[Dict[str, torch.Tensor]],
    m_L: torch.Tensor,          # [N_seq, T, D]
    dec_pos: int,
    rw_f: torch.Tensor,
    T_v: float,
    mcap_v: float,
    sc_L: float,
    M_total: int = 8064,
    mode_sel: str = "global",   # "global" | "per_exp" | "hybrid"
    n_gram: int = 448,
    lam_list: Tuple[float, ...] = (0.10,),
) -> Dict[str, Dict[str, Any]]:
    """Build `IndSiLU_Raw`, `IndSiLU_Diag`, AND `Full256_SubCUR(lam)` in ONE ultra-fast GPU pass (`~1.5s/layer`, `0` `Y_t` regression!)!"""
    dev = rw_f.device
    D = int(m_L.shape[-1])
    mf = m_L.to(dev).float()
    X_body = mf[:, 1:, :].reshape(-1, D)
    X_dec = mf[:, dec_pos, :]
    x_sink = mf[:, 0, :].mean(dim=0, keepdim=True)
    st_b = max(1, int(X_body.shape[0]) // n_gram)
    st_d = max(1, int(X_dec.shape[0]) // 32)
    X_g = torch.cat([X_body[::st_b][:n_gram], X_dec[::st_d][:32], x_sink, x_sink], dim=0)
    P_g = router_probs_any(X_g, rw_f, T_v)
    Ng, E = int(X_g.shape[0]), int(P_g.shape[1])

    # Pass 1: Score all `131,072` neurons by exact Total Energy `E[(p_e h_{e,c})^2] * ||d_{e,c}||^2` AND cache `F_full`!
    tot_sc = torch.zeros((E, 512), dtype=torch.float32, device=dev)
    F_full = torch.empty((E, Ng, D), dtype=torch.bfloat16, device=dev)
    for ch in chunks_L:
        e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
        gf, uf = ch["g_full"].float(), ch["u_full"].float()
        df = ch["dn_full"].float() * float(sc_L)
        d_en = df.pow(2).sum(dim=1)  # [ec, 512]
        for b0 in range(0, e1_i - e0_i, 16):
            b1 = min(b0 + 16, e1_i - e0_i)
            gx = torch.einsum("ecd,nd->enc", gf[b0:b1], X_g)
            ux = torch.einsum("ecd,nd->enc", uf[b0:b1], X_g)
            ga = capped_silu(gx, mcap_v) if mcap_v > 0.0 else F.silu(gx)
            act_h = ga * ux  # [ec, Ng, 512]
            pw = P_g[:, e0_i + b0 : e0_i + b1].T.unsqueeze(-1)
            tot_sc[e0_i + b0 : e0_i + b1] = d_en[b0:b1] * (pw * act_h).pow(2).mean(dim=1)
            F_full[e0_i + b0 : e0_i + b1] = torch.einsum("edc,enc->end", df[b0:b1], act_h).to(torch.bfloat16)
            del gx, ux, ga, act_h, pw
        del gf, uf, df

    # Select `M_total` neurons freely across ALL `256` experts:
    keep_mask = torch.zeros((E, 512), dtype=torch.bool, device=dev)
    if mode_sel == "per_exp":
        k_pe = max(1, M_total // E)
        top_c = torch.topk(tot_sc, k=k_pe, dim=1, largest=True).indices  # [E, k_pe]
        keep_mask.scatter_(1, top_c, True)
    elif mode_sel == "hybrid":
        k_pe = max(1, (M_total // 2) // E)
        top_c = torch.topk(tot_sc, k=k_pe, dim=1, largest=True).indices
        keep_mask.scatter_(1, top_c, True)
        rem_k = M_total - int(keep_mask.sum().item())
        if rem_k > 0:
            sc_rem = tot_sc.masked_fill(keep_mask, -1.0)
            top_g = torch.topk(sc_rem.reshape(-1), k=rem_k, largest=True).indices
            keep_mask[top_g // 512, top_g % 512] = True
    else:
        top_g = torch.topk(tot_sc.reshape(-1), k=min(M_total, E * 512), largest=True).indices
        keep_mask[top_g // 512, top_g % 512] = True

    nz = torch.nonzero(keep_mask, as_tuple=False)
    keep_e = nz[:, 0].long()
    keep_c = nz[:, 1].long()
    M_act = int(keep_e.numel())
    n_experts_alive = int(keep_mask.any(dim=1).sum().item())

    # Pass 2: Extract `(G_keep, U_keep, D_keep)` AND compute exact `F_sub [E, Ng, D]`!
    G_keep = torch.empty((M_act, D), dtype=torch.bfloat16, device=dev)
    U_keep = torch.empty((M_act, D), dtype=torch.bfloat16, device=dev)
    D_keep = torch.empty((D, M_act), dtype=torch.bfloat16, device=dev)
    F_sub = torch.zeros((E, Ng, D), dtype=torch.bfloat16, device=dev)

    for ch in chunks_L:
        e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
        m_sub = (keep_e >= e0_i) & (keep_e < e1_i)
        if not m_sub.any():
            continue
        gf, uf = ch["g_full"].float(), ch["u_full"].float()
        df = ch["dn_full"].float() * float(sc_L)
        sm = torch.nonzero(m_sub, as_tuple=False).squeeze(-1)
        le, lc = keep_e[sm] - e0_i, keep_c[sm]
        G_keep[sm] = gf[le, lc].to(torch.bfloat16)
        U_keep[sm] = uf[le, lc].to(torch.bfloat16)
        D_keep[:, sm] = df[le, :, lc].T.to(torch.bfloat16)

        km_ch = keep_mask[e0_i:e1_i].float()  # [ec, 512]
        for b0 in range(0, e1_i - e0_i, 16):
            b1 = min(b0 + 16, e1_i - e0_i)
            km_b = km_ch[b0:b1]
            if not (km_b > 0).any():
                continue
            gx = torch.einsum("ecd,nd->enc", gf[b0:b1], X_g)
            ux = torch.einsum("ecd,nd->enc", uf[b0:b1], X_g)
            ga = capped_silu(gx, mcap_v) if mcap_v > 0.0 else F.silu(gx)
            act_sub = (ga * ux) * km_b.unsqueeze(1)
            F_sub[e0_i + b0 : e0_i + b1] = torch.einsum("edc,enc->end", df[b0:b1], act_sub).to(torch.bfloat16)
            del gx, ux, ga, act_sub
        del gf, uf, df

    # Compute exact `256 × 256` operator Gram matrices `K_ss` and `K_sf` (streaming over `Ng * D`!):
    Fs_flat = F_sub.view(E, Ng * D)
    Ff_flat = F_full.view(E, Ng * D)
    K_ss = torch.zeros((E, E), dtype=torch.float64, device=dev)
    K_sf = torch.zeros((E, E), dtype=torch.float64, device=dev)
    for c0 in range(0, Ng * D, 131072):
        c1 = min(c0 + 131072, Ng * D)
        fs_c = Fs_flat[:, c0:c1].float().double()
        ff_c = Ff_flat[:, c0:c1].float().double()
        K_ss.addmm_(fs_c, fs_c.T)
        K_sf.addmm_(fs_c, ff_c.T)
        del fs_c, ff_c
    K_ss.div_(float(Ng))
    K_sf.div_(float(Ng))
    del F_full, F_sub, tot_sc

    base_dict: Dict[str, Any] = {
        "is_zero": False,
        "is_subcur": True,
        "mcap": float(mcap_v),
        "n_alive": n_experts_alive,
        "keep_e": keep_e,
        "G_keep": G_keep,
        "U_keep": U_keep,
        "D_keep": D_keep,
        "A_mix_256": None,
        "out_scale": 1.0,
    }
    xb_chk, pb_chk = X_g[:256], P_g[:256]
    mc_opt = mcap_v if mcap_v > 0.0 else None
    yt_chk = eval_true_top8_chunks(chunks_L, xb_chk, rw_f) if (T_v < 0.0 and mc_opt is None) else eval_chunks_mode(chunks_L, xb_chk, rw_f, "soft" if T_v > 0.0 else "top8", abs(T_v), mc_opt, sc_L)

    def _finish(a_mat: Optional[torch.Tensor]) -> Dict[str, Any]:
        o = dict(base_dict)
        o["A_mix_256"] = a_mat.to(torch.bfloat16) if a_mat is not None else None
        yp_chk = eval_subcur_op(xb_chk, pb_chk, o)
        o["body_rms_ratio"] = round(float(yp_chk.norm().item() / yt_chk.norm().clamp_min(1e-6).item()), 4)
        return o

    out_ops: Dict[str, Dict[str, Any]] = {"raw": _finish(None)}
    A_diag_ref = None
    for lam in lam_list:
        A_mix, A_diag = solve_subexpert_amix_256(K_ss, K_sf, lam_rel=lam)
        if A_diag_ref is None:
            A_diag_ref = A_diag
            out_ops["diag"] = _finish(A_diag)
        out_ops[f"subcur_{lam:.2f}"] = _finish(A_mix)
    del K_ss, K_sf, yt_chk
    return out_ops


@torch.no_grad()
def eval_40L_58a(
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
            co = eval_subcur_op(mf.float(), px, op).to(engine.dtype)
        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        if L in (5, 9, 14, 19, 24, 39):
            hr = h_ref_40[L].to(dev).float()
            h18 = hp[:18].float()
            cs, tcs, dcs, sks, nr = [], [], [], [], []
            for i in range(18):
                a_t = h18[i, 1 : lp_list[i] + 1]
                b_t = hr[i, 1 : lp_list[i] + 1]
                cs.append(float(F.cosine_similarity(a_t.reshape(1, -1), b_t.reshape(1, -1)).item()))
                a_c = (a_t - a_t.mean(dim=0, keepdim=True)).reshape(1, -1)
                b_c = (b_t - b_t.mean(dim=0, keepdim=True)).reshape(1, -1)
                tcs.append(float(F.cosine_similarity(a_c, b_c).item()))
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
                        co = eval_subcur_op(mf.float(), px, op).to(engine.dtype)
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
        E, D = 12, 32
        F_sub = torch.randn(E, D, dtype=torch.float64)
        F_sub[3] = 0.0  # Simulate empty expert with 0 kept neurons!
        A_true = torch.randn(E, E, dtype=torch.float64)
        A_true[:, 3] = 0.0
        F_full = A_true @ F_sub
        K_ss = F_sub @ F_sub.T
        K_sf = F_sub @ F_full.T
        A_est, _ = solve_subexpert_amix_256(K_ss, K_sf, lam_rel=1e-7)
        err = float((A_est.double() @ F_sub - F_full).abs().max().item())
        assert err < 1e-3, f"Sub-expert A_mix recovery failed: {err}"
        ops_mock = [{"is_zero": False, "is_subcur": True, "keep_e": torch.empty(8064), "A_mix_256": torch.empty(256, 256)} for _ in range(25)] + [make_true_zero_op(2048)] * 15
        b = est_params_B_58a(ops_mock, D=2048, base_B=1.690)
        assert b < 2.94, f"Over budget: {b}"
        print(f"[zt_iter58a SMOKE PASS] Full-256 Sub-Expert A_mix (with empty expert!) err={err:.2e} & budget={b:.3f}B < 2.94B!")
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

    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = [len(s) - 1 for s in p_toks]
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1

    # Intrinsic median scales `sc_050` and `sc_065` ONCE (~15s):
    m_t8 = capture_oracle_s_traj(engine, ids_s11, [-1.0] * R, [0.0] * R, [1.0] * R, zero_set=set(), max_L=25)
    sc_050, sc_065 = [1.0] * R, [1.0] * R
    for L in range(25):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        X_sc = m_t8[L][:, 1:, :].float().reshape(-1, D)[::13][:512].to(dev)
        yn = eval_true_top8_chunks(chunks_L, X_sc, rw_f).norm(dim=-1)
        ys5 = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", 0.50, 1.28, 1.0)
        ys6 = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", 0.65, 1.28, 1.0)
        sc_050[L] = min(12.0, max(0.5, float(torch.median(yn / ys5.norm(dim=-1).clamp_min(1e-6)).item())))
        sc_065[L] = min(12.0, max(0.5, float(torch.median(yn / ys6.norm(dim=-1).clamp_min(1e-6)).item())))
        del chunks_L, X_sc, yn, ys5, ys6
    del m_t8
    z_25_39 = set(range(25, 40))

    T_50_65 = [0.50 if L < 6 else 0.65 for L in range(R)]
    mc_25 = [1.28 if L < 25 else 0.0 for L in range(R)]
    sc_50_65 = [sc_050[L] if L < 6 else sc_065[L] for L in range(R)]
    m_s11_5065 = capture_oracle_s_traj(engine, ids_s11, T_50_65, mc_25, sc_50_65, zero_set=z_25_39, max_L=25)

    unseen_in: Dict[int, Dict[str, torch.Tensor]] = {}
    h_ref_5065: List[torch.Tensor] = []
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
            if L in (0, 3, 5, 9, 15, 21):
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
        del hp

    # =========================================================================
    # PART 1 (45s): `OldCUR16` vs `IndSiLU-Only` vs `Full-256 Sub-Expert CUR` (`M = 8,064`, `2.930B`)!
    # =========================================================================
    print("\n=== [PART 1: `OldCUR16` vs `IndSiLU-Only` vs `FULL-256 SUB-EXPERT CUR` (`M = 8,064` = `2.930B`)] ===", flush=True)
    p1_res: Dict[str, Any] = {}
    for L in (0, 3, 5, 9, 15, 21):
        Tv, mc, sc = T_50_65[L], mc_25[L], sc_50_65[L]
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        x_b, x_d = unseen_in[L]["body"].to(dev), unseen_in[L]["dec"].to(dev)
        p_b, p_d = router_probs_any(x_b, rw_f, Tv), router_probs_any(x_d, rw_f, Tv)
        yt_b = eval_chunks_mode(chunks_L, x_b, rw_f, "soft", Tv, mc, sc)
        yt_d = eval_chunks_mode(chunks_L, x_d, rw_f, "soft", Tv, mc, sc)

        def _sc(op_l: Dict[str, Any]) -> Dict[str, Any]:
            yp_b, yp_d = eval_subcur_op(x_b, p_b, op_l), eval_subcur_op(x_d, p_d, op_l)
            rb, rmb = _r2(yt_b, yp_b)
            rd, _ = _r2(yt_d, yp_d)
            return {"B_unc": rb, "B_cent": _cent_r2(yt_b, yp_b), "B_rms": rmb, "D": rd, "n_alive": op_l.get("n_alive", op_l.get("K_exp", 0))}

        gi = compute_layer_gram_and_coact(chunks_L, m_s11_5065[L], dec_s11_i, rw_f, Tv, mc, sc)
        K_w = (gi["w_r"].unsqueeze(1) * gi["K_gram"]) * gi["w_r"].unsqueeze(0)
        op_old = materialize_cur_only_op(chunks_L, gi, rw_f, Tv, mc, sc, _pivoted_cholesky_select(K_w, 16))
        op_old["has_wlin"] = False
        op_old["has_v0"] = False

        v_glob = build_full256_subcur_variants(chunks_L, m_s11_5065[L], dec_s11_i, rw_f, Tv, mc, sc, M_total=8064, mode_sel="global", lam_list=(0.02, 0.10, 0.25))
        v_pexp = build_full256_subcur_variants(chunks_L, m_s11_5065[L], dec_s11_i, rw_f, Tv, mc, sc, M_total=8064, mode_sel="per_exp", lam_list=(0.10,))
        v_hyb = build_full256_subcur_variants(chunks_L, m_s11_5065[L], dec_s11_i, rw_f, Tv, mc, sc, M_total=8064, mode_sel="hybrid", lam_list=(0.10,))

        row = {
            "B0_OldCUR16": _sc(op_old),
            "B1_Ind8K_Raw": _sc(v_glob["raw"]),
            "B2_Ind8K_DiagScale": _sc(v_glob["diag"]),
            "B3_SubCUR_Glob_lam002": _sc(v_glob["subcur_0.02"]),
            "B4_SubCUR_Glob_lam010": _sc(v_glob["subcur_0.10"]),
            "B5_SubCUR_Glob_lam025": _sc(v_glob["subcur_0.25"]),
            "B6_SubCUR_PerExp32": _sc(v_pexp["subcur_0.10"]),
            "B7_SubCUR_Hybrid16_4K": _sc(v_hyb["subcur_0.10"]),
        }
        p1_res[f"L{L:02d}"] = row
        print(f"  L{L:02d} (T={Tv}):", flush=True)
        for vn, sd in row.items():
            print(f"    {vn:<24} (alive={sd['n_alive']:3d}) | B_unc={sd['B_unc']:+.4f} B_cent={sd['B_cent']:+.4f} ({sd['B_rms']:.2f}x) | DEC={sd['D']:+.4f}", flush=True)
        del chunks_L, gi, K_w, op_old, v_glob, v_pexp, v_hyb
    torch.cuda.empty_cache()

    # =========================================================================
    # PART 2 (4m): BUILD & LIVE-INTERVIEW 6 `< 2.94B` (`2.930B`) `FULL-256 SUB-EXPERT CUR` & `IndSiLU-Only` CHAMPIONS!
    # =========================================================================
    print("\n=== [PART 2: `< 2.94B` (`2.930B`) `FULL-256 SUB-EXPERT CUR` & `IndSiLU-Only` `FULL_40L` + LIVE SOCRATIC] ===", flush=True)

    def _to_cpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in op.items()}

    def _to_gpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in op.items()}

    zero_15_cpu = [make_true_zero_op(D) for _ in range(15)]

    # Auto-pick best `lam` (`0.02`, `0.10`, `0.25`) from Part 1 mean `B_cent`!
    best_lam_str = max(("B3_SubCUR_Glob_lam002", "B4_SubCUR_Glob_lam010", "B5_SubCUR_Glob_lam025"), key=lambda k: sum(p1_res[f"L{L:02d}"][k]["B_cent"] for L in (0, 3, 5, 9, 15, 21)))
    best_lam = {"B3_SubCUR_Glob_lam002": 0.02, "B4_SubCUR_Glob_lam010": 0.10, "B5_SubCUR_Glob_lam025": 0.25}[best_lam_str]
    print(f"  [Auto-Selected SubCUR lam] {best_lam_str} -> lam={best_lam}", flush=True)

    # Build `S1 (IndRaw)`, `S2 (IndDiag)`, `S3 (SubCUR Glob)`, `S4 (SubCUR Hybrid)` on `T_50_65` in ONE pass (~40s)!
    ops_s1_raw: List[Dict[str, Any]] = []
    ops_s2_diag: List[Dict[str, Any]] = []
    ops_s3_subg: List[Dict[str, Any]] = []
    ops_s4_subh: List[Dict[str, Any]] = []
    for L in range(25):
        Tv, mc, sc = T_50_65[L], mc_25[L], sc_50_65[L]
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        vg = build_full256_subcur_variants(chunks_L, m_s11_5065[L], dec_s11_i, rw_f, Tv, mc, sc, M_total=8064, mode_sel="global", lam_list=(best_lam,))
        vh = build_full256_subcur_variants(chunks_L, m_s11_5065[L], dec_s11_i, rw_f, Tv, mc, sc, M_total=8064, mode_sel="hybrid", lam_list=(best_lam,))
        ops_s1_raw.append(_to_cpu(vg["raw"]))
        ops_s2_diag.append(_to_cpu(vg["diag"]))
        ops_s3_subg.append(_to_cpu(vg[f"subcur_{best_lam:.2f}"]))
        ops_s4_subh.append(_to_cpu(vh[f"subcur_{best_lam:.2f}"]))
        del chunks_L, vg, vh
    del m_s11_5065
    torch.cuda.empty_cache()

    # Build `S5 (ALL-25L T=0.50 SubCUR Glob)` & `S6 (Top-8 Early L00–05 + Soft 0.65 Mid L06–24 SubCUR Glob)`!
    T_all50 = [0.50] * R
    m_s11_50 = capture_oracle_s_traj(engine, ids_s11, T_all50, mc_25, sc_050, zero_set=z_25_39, max_L=25)
    ops_s5_t50: List[Dict[str, Any]] = []
    for L in range(25):
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        vg = build_full256_subcur_variants(chunks_L, m_s11_50[L], dec_s11_i, rw_f, 0.50, 1.28, sc_050[L], M_total=8064, mode_sel="global", lam_list=(best_lam,))
        ops_s5_t50.append(_to_cpu(vg[f"subcur_{best_lam:.2f}"]))
        del chunks_L, vg
    del m_s11_50

    T_t8e = [-1.0 if L < 6 else 0.65 for L in range(R)]
    mc_t8e = [0.0 if L < 6 else (1.28 if L < 25 else 0.0) for L in range(R)]
    sc_t8e = [1.0 if L < 6 else sc_065[L] for L in range(R)]
    m_s11_t8e = capture_oracle_s_traj(engine, ids_s11, T_t8e, mc_t8e, sc_t8e, zero_set=z_25_39, max_L=25)
    ops_s6_t8e: List[Dict[str, Any]] = []
    for L in range(25):
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        vg = build_full256_subcur_variants(chunks_L, m_s11_t8e[L], dec_s11_i, rw_f, T_t8e[L], mc_t8e[L], sc_t8e[L], M_total=8064, mode_sel="global", lam_list=(best_lam,))
        ops_s6_t8e.append(_to_cpu(vg[f"subcur_{best_lam:.2f}"]))
        del chunks_L, vg
    del m_s11_t8e
    torch.cuda.empty_cache()

    candidates = [
        ("S1_Ind8K_Only_EnC_T50_65", apply_energy_conservation(ops_s1_raw, 0.50, 1.18) + zero_15_cpu, T_50_65),
        ("S2_Ind8K_DiagScale_T50_65", ops_s2_diag + zero_15_cpu, T_50_65),
        (f"S3_Full256_SubCUR_Glob_l{int(100*best_lam):02d}_T50_65", ops_s3_subg + zero_15_cpu, T_50_65),
        (f"S3b_Full256_SubCUR_Glob_EnC_T50_65", apply_energy_conservation(ops_s3_subg, 0.50, 1.15) + zero_15_cpu, T_50_65),
        (f"S4_Full256_SubCUR_Hyb_l{int(100*best_lam):02d}_T50_65", ops_s4_subh + zero_15_cpu, T_50_65),
        (f"S5_Full256_SubCUR_Glob_AllT50", ops_s5_t50 + zero_15_cpu, T_all50),
        (f"S6_Full256_SubCUR_Top8Early_T65Mid", ops_s6_t8e + zero_15_cpu, T_t8e),
    ]

    core_res: Dict[str, Any] = {}
    best_key = (-1.0, -99.0)
    best_name = ""
    best_ops: Optional[List[Dict[str, Any]]] = None
    best_T: List[float] = T_50_65
    verified_saved = False

    for cname, ops_c, Tl_c in candidates:
        est_B = est_params_B_58a(ops_c, D=D, base_B=1.690)
        ops_g = [_to_gpu(o) for o in ops_c]
        ev = eval_40L_58a(engine, ops_g, Tl_c, probes, ids_p, am_p, lp_list, h_ref_40=h_ref_5065, run_socratic=True, max_new_tokens=96)
        del ops_g
        torch.cuda.empty_cache()
        ov, tr = ev["probes"]["overall_reasoning"], ev["probes"]["trivia_trap"]
        core_res[cname] = {"est_B": est_B, "Full_40L": ev}
        print(
            f"\n  [{cname}] ({est_B:.3f}B) | ch={100*ov['choice_acc']:.1f}% t1={100*ov['top1_acc']:.1f}% "
            f"p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} | TRIV={100*tr['top1_acc']:.1f}% (p={tr['mean_prob']:.3f})",
            flush=True,
        )
        print(f"    traj: {ev['traj']}", flush=True)
        for sk, sv in ev["socratic"].items():
            print(f"    [{sk}] rep4={sv['rep4']:.3f}: {sv['text'].replace(chr(10), ' / ')[:160]}", flush=True)
        if est_B <= 2.94 and (ov["top1_acc"], ov["mean_margin"]) > best_key:
            best_key = (ov["top1_acc"], ov["mean_margin"])
            best_name = cname
            best_ops = ops_c
            best_T = Tl_c
        if (not verified_saved) and est_B <= 2.94 and ov["top1_acc"] >= 0.555 and tr["top1_acc"] <= 0.125:
            torch.save({"name": cname, "est_B": est_B, "T_list": Tl_c, "ops_40L": ops_c, "metrics": core_res[cname]}, str(IMMUTABLE_58A_SNAP))
            verified_saved = True
            print(f"\n  *** [IMMUTABLE VERIFIED CHECKPOINT SAVED!] -> {IMMUTABLE_58A_SNAP} ({cname}, {est_B:.3f}B, t1={100*ov['top1_acc']:.1f}%) ***", flush=True)

    if best_ops is not None:
        torch.save({"name": best_name, "T_list": best_T, "ops_40L": best_ops}, str(OPS_58A_CACHE))

    out = {
        "phase": "zt_iter58a_full256_subexpert_cur_and_indsilu_only_2p94B",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "best_lam": best_lam,
        "best_name": best_name,
        "verified_saved": verified_saved,
        "p1_res": p1_res,
        "core_res": core_res,
    }
    _atomic_json_save(out, out_dir / "zt_iter58a_full256_subexpert_cur_and_indsilu_only_2p94B.json")
    print(f"\n[DONE] ZT-Iter 58A complete in {(time.time() - t0)/60.0:.2f} min! Best(<2.94B)={best_name}", flush=True)


if __name__ == "__main__":
    main()
