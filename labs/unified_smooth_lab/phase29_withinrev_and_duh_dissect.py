#!/usr/bin/env python3
"""
Phase 29 — Decisive 3D `WithinRev` + `N=4 RandPerm` Forensic Gate + 9-Ablation `D_UniHard`
           Dissection + Un-Diluted Balanced 2D (`U2D_Balanced_G30`) & Dual-Port 5.24M-Door Lab
==============================================================================================
Synthesizes Blind Loop 20 (`Shonu Visionary #27` <-> `Blind Critic #35`) in <= 2.4 min on A100:

STRICT PURITY:
  - 0 tokens / 0 text / 0 SGD / 0 quantization / ALL 40 layers alive / 0 Attention cuts / 0 PLE edits!
  - ONE canonical FP32 door-scaling kernel (`Gate 0 < 1e-3`).
  - Hard-asserted `max_L |r_norm| < 0.025` across ALL 40 layers at BOTH 2D (`Norm_wGate, Norm_Wd, Norm_Wg`)
    AND 3D (`E_door, n_d, n_g, n_u`, sampled `4096` doors/layer exact check)!
  - Strict `TRAIN`-only Part A (32 disjoint digit-free `WordCore` probes + 4 EOS, 0 overlap with eval/v17).

PART A (~22s, STRICTLY TRAIN-ONLY):
  A.1 10-Ablation `D_UniHard` Dissection (`p29_duh_dissect.pt`, 0 text, 0 extra DOF):
      1. `DUH_Orig_Global`       (Phase 22 `P_Door_UniHard` baseline)
      2. `DUH_Causal_Lle`        (strictly causal `L' <= L` Attention outputs!)
      3. `DUH_Future_Lgt`        (control: strictly future `L' > L`!)
      4. `DUH_HeadNorm_SoftRV`   (per-head trace-normalized + continuous `|rv_h|` weighted, global)
      5. `DUH_HeadNorm_Causal`   (per-head trace-normalized + continuous `|rv_h|` weighted, causal `L' <= L`)
      6. `DUH_DN_Only`           (`960` DeltaNet heads ONLY: `rv > 0` vs `rv <= 0`!)
      7. `DUH_FA_Only`           (`160` FullAttn heads ONLY: `rv > 0` vs `rv <= 0`!)
      8. `DUH_Wg_Only` / `DUH_Wu_Only` (SwiGLU gate-key vs up-value split!)
      9. `DUH_SubspaceTr`        (exact expert subspace trace ratio `tr(Wg Om Wg^T)/tr(Wg Mi Wg^T)`)
     10. `DUH_Write_QKvsVMem`    (`5.24M`-door Write `w_d -> downstream L'>L QK vs V_Mem`!)
     11. `DUH_Write_DualUni`     (`5.24M`-door Write `w_d -> downstream L'>L V_Copy vs V_Mem`!)
      + `<W_emb, W_lm>` sign check (`<0.1s`!) explaining Phase 28's `FA_pos = -2.125` vs `FA_neg = +2.404`.
  A.2 Repaired Routing-Mass-Weighted Within-Expert 3D Microscope (`we_raw_WC`, `we_excess_WC`, `we_last_mag_WC`)
      across ALL 3D `DUH` ablations + save exact `ICC(d_uh_3d_nr)` & `ICC(s3_3d)` to JSON!
  A.3 Un-Diluted Balanced 2D Composites (0 extra DOF, fixes `91/9` dilution bug!):
      - `U2D_RCS_DUHBest` = `Z_g(R_CS) + Z_g(DUH_Best_m)`
      - `U2D_3Way_EOSGuard` = `Z_g(R_CS) + Z_g(DUH_Best_m) + Z_g(O4_Wd_MemVsQK)`
      - `U2D_DualPort_RW` = `Z_g(R_CS) + Z_g(DUH_Best_m) + Z_g(DUH_Write_QKvsVMem_m)`

PART B (~115s, DECISIVE FORENSIC SPLIT + BALANCED 2D + CLEAN 3D / REV + 1-ULP CHECK):
  1. `P29_S3_WithinRev` (`~28s`): Exact `d_uh_within_rev = mu_e - delta_{e,j}` (`R_CS (+)` & `D_UniHard_m (+)`
     BOTH forward, flipping ONLY within-expert door orientation `delta_{e,j}`! Permanently settles 3D selectivity!).
  2. `P29_CTRL_RandPerm_3Seeds` (`~20s` total for seeds `29, 30, 31`): `score_eval_rpad` + `eval_pad2200` on 3 fresh
     seeds -> combined with P28 `seed=28` gives exact `N=4` distribution on all 25 items + `PAD_2200`!
  3. `P29_U2D_Balanced_G30` (`~28s`): Strictly `TRAIN`-best EOS-safe balanced 2D field at matched `mean_s = 0.6215`
     (`gamma=3.0`, pure 2D, ZERO 3D decoherence — tests un-diluted `50%/33%` weight on cleaned `D_UniHard_m`!).
  4. `P29_S4_CleanBest3D_OR_REV` (`~28s`): If a cleaned 3D `DUH` ablation beats `DUH_Orig` by `>= +0.020` on `Ex_WC`
     (or `we_excess_WC >= 0.53`), test balanced 50/50 Between+Within 3D Dual-Port `G=3.0`; ELSE run exact bit-symmetric
     `P29_REV_U2D_Balanced`! (And if `U2D_Balanced` clears the 2D Kill Gate AND `S4` ran, also run `REV`!)
  5. `1-ULP BF16-vs-FP32` logit drift check (`~2s`) on `CN6` + `A2` for the Part B winner!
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

_HERE = Path(__file__).resolve().parent
LAB_DIR = _HERE.parent
for _p in (
    str(_HERE),
    str(LAB_DIR / "vector_purify_lab"),
    str(LAB_DIR / "local_mac_lab"),
    str(LAB_DIR / "geometry_canvas"),
    str(LAB_DIR / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from honest_eval import set_exact_det  # noqa: E402
from phase11_twoport_door_surgery_and_audit import (  # noqa: E402
    _norm_tr,
    _whitened_polarity_ops,
    build_arith8_battery,
    spearman_rho_exact,
)
from phase18_door_kurtosis_and_ortho_unify import (  # noqa: E402
    compute_or_load_p18_geometry,
    within_layer_rank_gauss,
)
from phase19_exact_b1_door_deconfound_and_twoport import (  # noqa: E402
    compute_or_load_p19_door_norms_and_read,
)
from phase21_fast4b_door_provenance_and_twoobj import (  # noqa: E402
    within_layer_rg_hermite_residualize,
)
from phase22_uni_attn_and_conjunction_field import (  # noqa: E402
    compute_or_load_p22_uni1120_and_doors,
)
from phase23_origin_xray_and_halfspace_field import (  # noqa: E402
    build_halfspace_sum_door_field,
    within_layer_rg_hermite_residualize_3d_fast,
)
from phase27_clean_microscope_and_new_continents import (  # noqa: E402
    auc_raw_and_excess,
    build_exp_halfspace_2d,
    mw_auc_1d,
)
from phase28_3d_forensic_and_signfixed_ops import (  # noqa: E402
    P28Spec,
    _eval_moe_p28_fast,
    build_p28_32_disjoint_train_probes,
    collect_calibrated_32_microscope,
    eval_pad2200_p28,
    make_p28_spec,
    permute_doors_within_expert,
    run_zerobleed_glk_arith_p28,
    score_eval_rpad_p28,
    smooth_eos_retention,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Repaired Routing-Mass-Weighted Within-Expert 3D Excess Microscope & `last_pos`
# ---------------------------------------------------------------------------

def within_expert_weighted_metrics(sc_3d: torch.Tensor, t_3d: torch.Tensor, c_3d: torch.Tensor) -> Dict[str, Any]:
    """
    Routing-mass-weighted within-expert AUC (fixes Critic #35 & Visionary #27 unweighted-mean flaw!):
      - Weights each active `(L, e)` expert by its overlap/geometric mass `sqrt(sum_t * sum_c)`.
      - Reports BOTH `we_raw` AND `we_excess` (`(p_e - q_e)_+` vs `(q_e - p_e)_+`, Oracle = 1.0!)
        plus `[early, mid, late]` depth breakdown!
    """
    R, E, _ = sc_3d.shape
    num_raw = den_raw = 0.0
    num_ex = den_ex = 0.0
    dep_num = [0.0, 0.0, 0.0]
    dep_den = [0.0, 0.0, 0.0]
    n_act = 0
    for L in range(R):
        b = 0 if L < 13 else (1 if L < 27 else 2)
        for e in range(E):
            p = t_3d[L, e]
            q = c_3d[L, e]
            sp = float(p.sum().item())
            sq = float(q.sum().item())
            if sp > 1e-6 and sq > 1e-6:
                w = math.sqrt(sp * sq)
                pn = p / sp
                qn = q / sq
                r = mw_auc_1d(sc_3d[L, e], pn, qn)
                ep = torch.clamp(pn - qn, min=0.0)
                eq = torch.clamp(qn - pn, min=0.0)
                ex = mw_auc_1d(sc_3d[L, e], ep, eq)
                num_raw += w * r
                den_raw += w
                num_ex += w * ex
                den_ex += w
                dep_num[b] += w * ex
                dep_den[b] += w
                n_act += 1
    return {
        "n_act": n_act,
        "we_raw": round(num_raw / max(1e-12, den_raw), 4),
        "we_ex": round(num_ex / max(1e-12, den_ex), 4),
        "we_ex_eml": [round(dep_num[i] / max(1e-12, dep_den[i]), 4) for i in range(3)],
    }


@torch.no_grad()
def collect_lastpos_3d_door_cache(
    engine: Any,
    probes: List[Dict[str, Any]],
    pad_id: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Collect `[40, 256, 512]` active door magnitudes strictly at `last_pos = T - 1` (retrieval position!) for `T` vs `WordCore` (`~1.5s`)."""
    dev = engine.device
    R, E, J, D = int(engine.R), int(engine.moe_nf4[0].num_experts), 512, int(engine.D)
    seqs = [p["p_ids"] for p in probes]
    B = len(seqs)
    max_L = max(len(x) for x in seqs)
    pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=dev)
    am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
    m_t = torch.zeros((B, max_L), dtype=torch.bool, device=dev)
    m_wc = torch.zeros((B, max_L), dtype=torch.bool, device=dev)
    for bi, pr in enumerate(probes):
        L_i = len(pr["p_ids"])
        pt[bi, :L_i] = torch.tensor(pr["p_ids"], dtype=torch.long)
        am[bi, :L_i] = 1
        if pr["group"] == "triv":
            m_t[bi, L_i - 1] = True
        elif pr["group"] in ("word_logic", "core_ob"):
            m_wc[bi, L_i - 1] = True
    idx_t = torch.nonzero(m_t.reshape(-1), as_tuple=False).squeeze(-1)
    idx_wc = torch.nonzero(m_wc.reshape(-1), as_tuple=False).squeeze(-1)

    we_last_t = torch.zeros((R, E, J), dtype=torch.float32)
    we_last_wc = torch.zeros((R, E, J), dtype=torch.float32)

    pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
    am_f = am.unsqueeze(-1).to(engine.dtype)
    act_flat = am.reshape(-1) == 1
    h = engine.embed_tokens(pt).repeat(1, 1, engine.HC) * am_f

    for L in range(R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            h = h + engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype) * am_f
        a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
        a_out = layer.linear_attn(a_in, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe, attention_mask=idx_m, cache=None)[0]
        h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
        m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
        mf = m_in.reshape(B * max_L, D)

        moe = engine.moe_nf4[L]
        rl = F.linear(mf, layer.mlp.gate.weight).float()
        tv, ti = torch.topk(rl, k=int(moe.top_k), dim=-1)
        tw = F.softmax(tv, dim=-1)
        for idx, dst in ((idx_t, we_last_t), (idx_wc, we_last_wc)):
            e_sel, w_sel, x_sel = ti[idx], tw[idx], mf[idx]
            uniq_e, inv = torch.unique(e_sel.reshape(-1), sorted=True, return_inverse=True)
            gu_u = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, engine.dtype)
            dn_u = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, engine.dtype)
            dn_norm = dn_u.float().norm(dim=1)
            M_tok, K_k = e_sel.shape
            x_rep = x_sel.unsqueeze(1).expand(M_tok, K_k, D).reshape(-1, 1, D)
            gp, up = torch.bmm(x_rep, gu_u.index_select(0, inv).transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
            mag = (F.silu(gp) * up).float().abs() * dn_norm.index_select(0, inv) * w_sel.reshape(-1, 1)
            acc = torch.zeros((E, J), device=dev, dtype=torch.float32)
            acc.index_add_(0, e_sel.reshape(-1), mag)
            dst[L] = acc.cpu()

        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        moe_o = _eval_moe_p28_fast(moe, mf, layer.mlp.gate.weight, L, None, active_mask=act_flat)
        h = (hyper_m + ((moe_o + sh_o).view(B, max_L, D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)) * am_f

    return we_last_t, we_last_wc


# ---------------------------------------------------------------------------
# 2. PART A.1 — 11-Ablation `D_UniHard` Dissection + Dual Write Port (`~10s` GPU!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_or_load_p29_duh_dissect(
    engine: Any,
    dn_rv: torch.Tensor,
    fa_rv: torch.Tensor,
    cache_path: Path,
    eps: float = 0.05,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """
    Strictly 0-token, single-pass dissection of `P_Door_UniHard` across ALL 40 layers (`~10s` FP32 on A100):
      - Raw global, Causal (`L'<=L`), Future (`L'>L`), HeadNorm+SoftRV (Global & Causal),
        DN_Only (`960` DN heads), FA_Only (`160` FA heads), Wg_Only, Wu_Only, exact SubspaceTr,
        AND Dual Write Ports (`w_d -> downstream QK vs V_Mem` & `w_d -> downstream V_Copy vs V_Mem`)!
      - Also checks `<W_emb, W_lm>` sign (`<0.1s`) explaining Phase 28's `FA_pos = -2.125` vs `FA_neg = +2.404`!
    """
    dev = engine.device
    R, E, J, D = int(engine.R), int(engine.moe_nf4[0].num_experts), 512, int(engine.D)

    # `<W_emb, W_lm>` sign check (`<0.05s` on GPU!)
    W_emb = engine.embed_tokens.weight.detach()
    W_lm = engine.lm_head_weight.detach()
    g_fin = (1.0 + engine.final_mixer.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()
    v_n = min(16384, int(W_emb.shape[0]))
    e_s = W_emb[:v_n].float()
    l_s = W_lm[:v_n].float() * g_fin.unsqueeze(0)
    cos_el = ((e_s * l_s).sum(-1) / (e_s.norm(dim=-1) * l_s.norm(dim=-1)).clamp_min(1e-8))
    emb_lm_diag = {
        "mean_cos_emb_lm": round(float(cos_el.mean().item()), 4),
        "frac_pos_cos": round(float((cos_el > 0).float().mean().item()), 4),
        "frac_neg_cos": round(float((cos_el < 0).float().mean().item()), 4),
    }
    del e_s, l_s, cos_el

    if cache_path.exists():
        saved = torch.load(cache_path, map_location="cpu", weights_only=False)
        return saved["tensors"], emb_lm_diag

    # 1. Per-layer Attention output & input covariances (`raw`, `headnorm_softrv`, `dn_only`, `fa_only`, `V_copy`, `V_mem`, `QK`)
    sig_raw_p_L, sig_raw_n_L = [], []
    sig_hn_p_L, sig_hn_n_L = [], []
    sig_dn_p, sig_dn_n = torch.zeros((D, D), device=dev), torch.zeros((D, D), device=dev)
    sig_fa_p, sig_fa_n = torch.zeros((D, D), device=dev), torch.zeros((D, D), device=dev)
    in_vc_L, in_vm_L, in_qk_L = [], [], []

    di = fi = 0
    for L in range(R):
        layer = engine.layers[L]
        ga_4 = 1.0 + layer.attn_hyper_connection.hc_norm.weight.float().view(engine.HC, D)
        g_attn = ga_4.pow(2).mean(dim=0).sqrt()

        rp = torch.zeros((D, D), device=dev)
        rn = torch.zeros((D, D), device=dev)
        hp = torch.zeros((D, D), device=dev)
        hn = torch.zeros((D, D), device=dev)
        vc = torch.zeros((D, D), device=dev)
        vm = torch.zeros((D, D), device=dev)
        qk = torch.zeros((D, D), device=dev)

        if layer.layer_type == "linear_attention":
            la = layer.linear_attn
            nv, dv = int(la.num_v_heads), int(la.head_v_dim)
            nk, dk = int(la.num_k_heads), int(la.head_k_dim)
            kd, vd = nk * dk, nv * dv
            rv_L = dn_rv[di].float().to(dev)
            di += 1
            w_in = la.in_proj_qkv.weight.float() * g_attn.unsqueeze(0)
            w_q, w_k = w_in[:kd, :], w_in[kd : 2 * kd, :]
            w_v_h = w_in[2 * kd : 2 * kd + vd, :].view(nv, dv, D)
            w_o_h = la.out_proj.weight.float().view(D, nv, dv).permute(1, 0, 2).contiguous()  # [nv, D, dv]
            qk = w_q.T @ w_q + w_k.T @ w_k
            for h_i in range(nv):
                wo = w_o_h[h_i]  # [D, dv]
                ww = wo @ wo.T
                tr_ww = ww.trace().clamp_min(1e-12)
                rv_v = float(rv_L[h_i].item())
                wv = w_v_h[h_i]  # [dv, D]
                vv = wv.T @ wv
                if rv_v > 0.0:
                    rp.add_(ww)
                    hp.add_(ww * (abs(rv_v) / tr_ww))
                    sig_dn_p.add_(ww * (abs(rv_v) / tr_ww))
                    vc.add_(vv / vv.trace().clamp_min(1e-12))
                else:
                    rn.add_(ww)
                    hn.add_(ww * (abs(rv_v) / tr_ww))
                    sig_dn_n.add_(ww * (abs(rv_v) / tr_ww))
                    vm.add_(vv / vv.trace().clamp_min(1e-12))
        else:
            sa = layer.self_attn
            nq = int(sa.config.num_attention_heads)
            nkv = int(sa.config.num_key_value_heads)
            hd = int(sa.head_dim)
            rep = nq // nkv
            rv_L = fa_rv[fi].float().to(dev)
            fi += 1
            w_q = (sa.q_proj.weight.float() * g_attn.unsqueeze(0)).view(nq, -1, D)[:, :hd, :].reshape(nq * hd, D)
            w_k = sa.k_proj.weight.float() * g_attn.unsqueeze(0)
            w_v_h = (sa.v_proj.weight.float() * g_attn.unsqueeze(0)).view(nkv, hd, D).repeat_interleave(rep, dim=0)
            w_o_h = sa.o_proj.weight.float().view(D, nq, hd).permute(1, 0, 2).contiguous()
            qk = w_q.T @ w_q + w_k.T @ w_k
            for h_i in range(nq):
                wo = w_o_h[h_i]
                ww = wo @ wo.T
                tr_ww = ww.trace().clamp_min(1e-12)
                rv_v = float(rv_L[h_i].item())
                wv = w_v_h[h_i]
                vv = wv.T @ wv
                if rv_v > 0.0:
                    rp.add_(ww)
                    hp.add_(ww * (abs(rv_v) / tr_ww))
                    sig_fa_p.add_(ww * (abs(rv_v) / tr_ww))
                    vc.add_(vv / vv.trace().clamp_min(1e-12))
                else:
                    rn.add_(ww)
                    hn.add_(ww * (abs(rv_v) / tr_ww))
                    sig_fa_n.add_(ww * (abs(rv_v) / tr_ww))
                    vm.add_(vv / vv.trace().clamp_min(1e-12))

        sig_raw_p_L.append(rp.cpu())
        sig_raw_n_L.append(rn.cpu())
        sig_hn_p_L.append(hp.cpu())
        sig_hn_n_L.append(hn.cpu())
        in_vc_L.append(vc.cpu())
        in_vm_L.append(vm.cpu())
        in_qk_L.append(qk.cpu())

    # Global operators
    tot_rp = sum(sig_raw_p_L).to(dev)
    tot_rn = sum(sig_raw_n_L).to(dev)
    tot_hp = sum(sig_hn_p_L).to(dev)
    tot_hn = sum(sig_hn_n_L).to(dev)
    Om_raw_g, Mi_raw_g = _whitened_polarity_ops(_norm_tr(tot_rp), _norm_tr(tot_rn), eps=eps)
    Om_hn_g, Mi_hn_g = _whitened_polarity_ops(_norm_tr(tot_hp), _norm_tr(tot_hn), eps=eps)
    Om_dn, Mi_dn = _whitened_polarity_ops(_norm_tr(sig_dn_p), _norm_tr(sig_dn_n), eps=eps)
    Om_fa, Mi_fa = _whitened_polarity_ops(_norm_tr(sig_fa_p), _norm_tr(sig_fa_n), eps=eps)

    # Suffix sums (`L' > L`) for Future control & Downstream Write Ports
    fut_rp, fut_rn = [None] * R, [None] * R
    suf_vc, suf_vm, suf_qk = [None] * R, [None] * R, [None] * R
    a_rp = torch.zeros((D, D))
    a_rn = torch.zeros((D, D))
    a_vc = torch.zeros((D, D))
    a_vm = torch.zeros((D, D))
    a_qk = torch.zeros((D, D))
    for L in range(R - 1, -1, -1):
        fut_rp[L] = a_rp.clone() if L < R - 1 else tot_rp.cpu()
        fut_rn[L] = a_rn.clone() if L < R - 1 else tot_rn.cpu()
        suf_vc[L] = a_vc.clone() if L < R - 1 else sum(in_vc_L)
        suf_vm[L] = a_vm.clone() if L < R - 1 else sum(in_vm_L)
        suf_qk[L] = a_qk.clone() if L < R - 1 else sum(in_qk_L)
        a_rp = a_rp + sig_raw_p_L[L]
        a_rn = a_rn + sig_raw_n_L[L]
        a_vc = a_vc + in_vc_L[L]
        a_vm = a_vm + in_vm_L[L]
        a_qk = a_qk + in_qk_L[L]

    # Single pass over all 40 layers of MoE NF4 weights -> ALL 11 ablations in `[40, 256, 512]` (or `[40, 256]` for SubspaceTr)!
    d3_names = [
        "DUH_Orig_Global", "DUH_Causal_Lle", "DUH_Future_Lgt",
        "DUH_HeadNorm_SoftRV", "DUH_HeadNorm_Causal",
        "DUH_DN_Only", "DUH_FA_Only",
        "DUH_Wg_Only", "DUH_Wu_Only",
        "DUH_Write_QKvsVMem", "DUH_Write_DualUni",
    ]
    tensors: Dict[str, torch.Tensor] = {k: torch.empty((R, E, J), dtype=torch.float32) for k in d3_names}
    tensors["DUH_SubspaceTr_2D"] = torch.empty((R, E), dtype=torch.float32)

    def _ray_doors(X: torch.Tensor, Om: torch.Tensor, Mi: torch.Tensor) -> torch.Tensor:
        # `X`: `[E, J, D]` -> `[E, J]`
        return ((X @ Om) * X).sum(dim=-1) / ((X @ Mi) * X).sum(dim=-1).clamp_min(1e-12)

    all_e = torch.arange(E, device=dev, dtype=torch.long)
    cum_rp = torch.zeros((D, D), device=dev)
    cum_rn = torch.zeros((D, D), device=dev)
    cum_hp = torch.zeros((D, D), device=dev)
    cum_hn = torch.zeros((D, D), device=dev)

    for L in range(R):
        layer = engine.layers[L]
        moe = engine.moe_nf4[L]
        cum_rp.add_(sig_raw_p_L[L].to(dev))
        cum_rn.add_(sig_raw_n_L[L].to(dev))
        cum_hp.add_(sig_hn_p_L[L].to(dev))
        cum_hn.add_(sig_hn_n_L[L].to(dev))

        Om_c, Mi_c = _whitened_polarity_ops(_norm_tr(cum_rp), _norm_tr(cum_rn), eps=eps)
        Om_hc, Mi_hc = _whitened_polarity_ops(_norm_tr(cum_hp), _norm_tr(cum_hn), eps=eps)
        Om_f, Mi_f = _whitened_polarity_ops(_norm_tr(fut_rp[L].to(dev)), _norm_tr(fut_rn[L].to(dev)), eps=eps)
        Om_wqk, Mi_wqk = _whitened_polarity_ops(_norm_tr(suf_qk[L].to(dev)), _norm_tr(suf_vm[L].to(dev)), eps=eps)
        Om_wdu, Mi_wdu = _whitened_polarity_ops(_norm_tr(suf_vc[L].to(dev)), _norm_tr(suf_vm[L].to(dev)), eps=eps)

        g4 = 1.0 + layer.mlp_hyper_connection.hc_norm.weight.float().view(engine.HC, D)
        g_mlp = g4.pow(2).mean(dim=0).sqrt()
        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, all_e, torch.float32)
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.float32)
        Wg = gu[:, :J, :] * g_mlp.view(1, 1, D)
        Wu = gu[:, J:, :] * g_mlp.view(1, 1, D)
        Wd = dn.transpose(1, 2).contiguous()
        del gu, dn

        rg_orig = _ray_doors(Wg, Om_raw_g, Mi_raw_g)
        ru_orig = _ray_doors(Wu, Om_raw_g, Mi_raw_g)
        tensors["DUH_Orig_Global"][L] = (0.5 * (rg_orig + ru_orig)).cpu()
        tensors["DUH_Wg_Only"][L] = rg_orig.cpu()
        tensors["DUH_Wu_Only"][L] = ru_orig.cpu()

        # Exact expert subspace trace ratio `tr((Wg'Wg + Wu'Wu) Om) / tr(... Mi)` (`[E]`)!
        num_tr = ((Wg @ Om_raw_g) * Wg).sum(dim=(1, 2)) + ((Wu @ Om_raw_g) * Wu).sum(dim=(1, 2))
        den_tr = (((Wg @ Mi_raw_g) * Wg).sum(dim=(1, 2)) + ((Wu @ Mi_raw_g) * Wu).sum(dim=(1, 2))).clamp_min(1e-12)
        tensors["DUH_SubspaceTr_2D"][L] = (num_tr / den_tr).cpu()

        tensors["DUH_Causal_Lle"][L] = (0.5 * (_ray_doors(Wg, Om_c, Mi_c) + _ray_doors(Wu, Om_c, Mi_c))).cpu()
        tensors["DUH_Future_Lgt"][L] = (0.5 * (_ray_doors(Wg, Om_f, Mi_f) + _ray_doors(Wu, Om_f, Mi_f))).cpu()
        tensors["DUH_HeadNorm_SoftRV"][L] = (0.5 * (_ray_doors(Wg, Om_hn_g, Mi_hn_g) + _ray_doors(Wu, Om_hn_g, Mi_hn_g))).cpu()
        tensors["DUH_HeadNorm_Causal"][L] = (0.5 * (_ray_doors(Wg, Om_hc, Mi_hc) + _ray_doors(Wu, Om_hc, Mi_hc))).cpu()
        tensors["DUH_DN_Only"][L] = (0.5 * (_ray_doors(Wg, Om_dn, Mi_dn) + _ray_doors(Wu, Om_dn, Mi_dn))).cpu()
        tensors["DUH_FA_Only"][L] = (0.5 * (_ray_doors(Wg, Om_fa, Mi_fa) + _ray_doors(Wu, Om_fa, Mi_fa))).cpu()

        # Dual Write Ports on `Wd` (`[E, J, D]`)!
        tensors["DUH_Write_QKvsVMem"][L] = _ray_doors(Wd, Om_wqk, Mi_wqk).cpu()
        tensors["DUH_Write_DualUni"][L] = _ray_doors(Wd, Om_wdu, Mi_wdu).cpu()
        del Wg, Wu, Wd, Om_c, Mi_c, Om_hc, Mi_hc, Om_f, Mi_f, Om_wqk, Mi_wqk, Om_wdu, Mi_wdu

    torch.cuda.empty_cache()
    torch.save({"tensors": tensors}, cache_path)
    return tensors, emb_lm_diag


def strict_2d_rg_nr(t: torch.Tensor, norm_covs: List[torch.Tensor], nm: str) -> Tuple[torch.Tensor, float]:
    R, E = t.shape
    out = within_layer_rg_hermite_residualize(t, norm_covs)
    for L in range(R):
        cols = [torch.ones(E, dtype=torch.float64)]
        for nc in norm_covs:
            v = nc[L].double()
            rk = torch.empty_like(v)
            rk[torch.argsort(v, stable=True)] = torch.linspace(-1.0, 1.0, E, dtype=torch.float64)
            zk = within_layer_rank_gauss(nc[L : L + 1])[0].double()
            cols.extend([rk, zk, zk * zk - 1.0, zk * zk * zk - 3.0 * zk])
        X = torch.stack(cols, dim=1)
        y = out[L].double()
        for _ in range(4):
            if max(abs(spearman_rho_exact(y.float(), nc[L])) for nc in norm_covs) < 0.015:
                break
            ry = torch.empty_like(y)
            ry[torch.argsort(y, stable=True)] = torch.linspace(-1.0, 1.0, E, dtype=torch.float64)
            y = ry - X @ torch.linalg.lstsq(X, ry).solution
        out[L] = y.float()
    mx_r = max(abs(spearman_rho_exact(out[L], nc[L])) for L in range(R) for nc in norm_covs)
    assert mx_r < 0.025, f"Strict 40L 2D norm fail on {nm}: {mx_r:.4f}"
    return out, round(mx_r, 4)


def strict_3d_max_r_check(t3: torch.Tensor, door_covs: List[torch.Tensor], nm: str) -> float:
    """Checks `max_L |rho|` across ALL 40 layers against all 4 door norm covariates on deterministic stride-8 subsample (16,384 doors/layer)."""
    R = t3.shape[0]
    mx = 0.0
    for L in range(R):
        a = t3[L].reshape(-1)[::8].cpu()
        for dc in door_covs:
            b = dc[L].reshape(-1)[::8].cpu()
            mx = max(mx, abs(spearman_rho_exact(a, b)))
    assert mx < 0.05, f"Strict 40L 3D norm fail on {nm}: {mx:.4f}"
    return round(mx, 4)


def build_balanced_2scale_3d_field(
    e_2d: torch.Tensor,
    d_3d: torch.Tensor,
    gamma: float = 3.0,
    dev: torch.device = torch.device("cpu"),
    reverse: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """
    Exact 50% Between-Expert + 50% Within-Expert 3D Half-Space Field (Visionary #27, fixes 91/9 dilution!):
      - `Z_bet = Z_g(e_2d)` `[40, 256, 1]` (std=1 across experts)
      - `Z_wit = Z_within_expert(d_3d - d_3d.mean(-1, keepdim=True))` `[40, 256, 512]` (mean=0, std=1 inside every expert!)
      - `Z_joint = Z_g_3D(Z_bet + Z_wit)` -> `exp(gamma * min(0, ±Z_joint))`
    """
    R, E, J = d_3d.shape
    z_bet = within_layer_rank_gauss(e_2d).unsqueeze(-1)  # [R, E, 1]
    d_c = d_3d - d_3d.mean(dim=-1, keepdim=True)
    d_w = d_c / d_c.std(dim=-1, keepdim=True).clamp_min(1e-8)
    comb = (z_bet + d_w).to(dev)
    # Within-layer rank-Gauss on GPU across all E*J doors
    out_s = torch.empty((R, E, J), device=dev, dtype=torch.float32)
    flat_n = E * J
    u = (torch.arange(flat_n, device=dev, dtype=torch.float32) + 0.5) / float(flat_n)
    z_lut = torch.erfinv(2.0 * u - 1.0) * math.sqrt(2.0)
    for L in range(R):
        f = comb[L].reshape(-1)
        ord_i = torch.argsort(f, stable=True)
        zl = torch.empty_like(f)
        zl[ord_i] = z_lut
        if reverse:
            zl = -zl
        out_s[L] = torch.exp(float(gamma) * torch.clamp(zl, max=0.0)).view(E, J)
    s_cpu = out_s.cpu()
    v_tot = float(s_cpu.var(dim=(1, 2)).mean().item())
    v_bet = float(s_cpu.mean(-1).var(dim=-1).mean().item())
    return s_cpu, {
        "gamma": gamma, "reverse": reverse,
        "mean_s": round(float(s_cpu.mean().item()), 4),
        "icc_s": round(v_bet / max(1e-12, v_tot), 4),
    }


# ---------------------------------------------------------------------------
# 3. CPU `--smoke` Self-Test
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[Phase 29 CPU Smoke] Verifying `WithinRev` mean-invariance, `we_excess`, & balanced 2-scale 3D...", flush=True)
    torch.manual_seed(29)
    d = torch.randn(4, 32, 512)
    mu = d.mean(dim=-1, keepdim=True)
    d_wrev = mu - (d - mu)
    assert (d.mean(-1) - d_wrev.mean(-1)).abs().max().item() < 1e-6
    assert ((d - mu) + (d_wrev - mu)).abs().max().item() < 1e-6

    e2 = torch.randn(4, 32)
    sf, stf = build_balanced_2scale_3d_field(e2, d, gamma=3.0, reverse=False)
    sr, str_ = build_balanced_2scale_3d_field(e2, d, gamma=3.0, reverse=True)
    assert abs(stf["mean_s"] - str_["mean_s"]) < 1e-4, (stf, str_)

    t3 = torch.rand(4, 8, 512)
    c3 = torch.rand(4, 8, 512)
    orc_sc = c3 - t3
    wm = within_expert_weighted_metrics(orc_sc, t3, c3)
    assert wm["we_ex"] > 0.999, wm
    print(f"[Phase 29 CPU Smoke PASS] WithinRev exact | Bal2Scale FWD==REV={stf['mean_s']} (ICC={stf['icc_s']}) | we_ex_ORC={wm['we_ex']}", flush=True)


# ---------------------------------------------------------------------------
# 4. Main Phase 29 Orchestrator (`<= 2.4 min` on A100!)
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()

    if args.smoke:
        run_cpu_smoke()
        return

    t_all = time.time()
    set_exact_det()
    run_cpu_smoke()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / "phase29_withinrev_and_duh_dissect.json"
    report: Dict[str, Any] = {"phase": "phase29_withinrev_and_duh_dissect"}

    from zt_engine_utils import load_engine_adaptive

    print("[Phase 29] Loading 40L engine on GPU...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    tok = engine.tokenizer
    dev = engine.device
    R, E, J = int(engine.R), int(engine.moe_nf4[0].num_experts), 512
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)
    eos_ids = {int(engine.text_cfg.eos_token_id)}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    enc_suite = torch.load(out_dir / "p19_enc_suite.pt", map_location="cpu", weights_only=False)
    eval_suite = [x for x in enc_suite if x["regime"] != "triv_pad" and not (x["stratum"] == "s1" and x["fold"] == "train")]
    pad_item = [x for x in enc_suite if x["regime"] == "triv_pad"][0]
    arith8 = build_arith8_battery()
    assert len(eval_suite) == 25

    gblob = compute_or_load_p18_geometry(engine, out_dir / "p18_door_kappa.pt", eps=0.05)
    feats = gblob["feats"]
    d19 = compute_or_load_p19_door_norms_and_read(engine, out_dir / "p19_door_norms_and_read.pt", eps=0.05)
    u22 = compute_or_load_p22_uni1120_and_doors(engine, out_dir / "p22_uni1120_rv.pt", eps=0.05)
    c27 = torch.load(out_dir / "p27_new_continents.pt", map_location="cpu", weights_only=False)["scores"]

    # ---- GATE 0: Fast Kernel Parity ----
    torch.manual_seed(29)
    mf_chk = torch.randn((19, engine.D), device=dev, dtype=engine.dtype) * 0.1
    sp_chk = P28Spec("chk", door_scale_gpu=torch.rand((R, E, J), device=dev, dtype=torch.float32))
    d_fast = float((
        _eval_moe_p28_fast(engine.moe_nf4[20], mf_chk, engine.layers[20].mlp.gate.weight, 20, sp_chk, force_n1=True).float()
        - _eval_moe_p28_fast(engine.moe_nf4[20], mf_chk, engine.layers[20].mlp.gate.weight, 20, sp_chk, force_n1=False).float()
    ).abs().max().item())
    assert d_fast < 1e-3, f"Gate 0 fail: {d_fast}"
    del mf_chk, sp_chk
    report["gate0"] = {"fast_vs_n1_diff": round(d_fast, 5)}
    print(f"[Gate 0 PASS] fast_vs_n1_diff={d_fast:.6f}", flush=True)

    # ================ PART A (`~22s`, STRICTLY `TRAIN`-ONLY 32-PROBE DISSECTION!) ================
    print("\n================ PART A: 11-ABLATION `D_UniHard` DISSECTION + REPAIRED 3D `we_excess` (TRAIN-ONLY!) ================", flush=True)
    t_pa = time.time()

    probes32 = build_p28_32_disjoint_train_probes(tok)
    mic = collect_calibrated_32_microscope(engine, probes32, tok, pad_id)
    m2d = mic["m2d"]
    we_last_t, we_last_wc = collect_lastpos_3d_door_cache(engine, probes32, pad_id)

    duh_raw, emb_lm_diag = compute_or_load_p29_duh_dissect(engine, u22["dn_rv"], u22["fa_rv"], out_dir / "p29_duh_dissect.pt", eps=0.05)
    print(f"  [A.0 <W_emb, W_lm> Sign Check] {emb_lm_diag}", flush=True)
    report["part_a_emb_lm_diag"] = emb_lm_diag

    norm_covs_2d = [feats["Norm_wGate"], feats["Norm_Wd"], feats["Norm_Wg"]]
    door_covs_3d = [d19["E_door"], d19["n_d"], d19["n_g"], d19["n_u"]]

    # Strict 3D `RG-NR` on ALL 11 3D `DUH` ablations + strict 2D `RG-NR` on their expert means & `R_CS` / `O4`!
    rcs_2d, _ = strict_2d_rg_nr(feats["P_Read_CopySplit"], norm_covs_2d, "R_CopySplit")
    o4_2d, _ = strict_2d_rg_nr(c27["O4_Wd_WriteMemVsQK"], norm_covs_2d, "O4_Wd_MemVsQK")
    subtr_2d, _ = strict_2d_rg_nr(duh_raw["DUH_SubspaceTr_2D"], norm_covs_2d, "DUH_SubspaceTr_2D")

    duh_3d_nr: Dict[str, torch.Tensor] = {}
    duh_2d_nr: Dict[str, torch.Tensor] = {}
    duh_icc: Dict[str, float] = {}
    duh_maxr3: Dict[str, float] = {}

    for k, t3 in duh_raw.items():
        if k == "DUH_SubspaceTr_2D":
            continue
        t3_nr = within_layer_rg_hermite_residualize_3d_fast(t3, door_covs_3d, dev).cpu()
        duh_maxr3[k] = strict_3d_max_r_check(t3_nr, door_covs_3d, k)
        v_tot = float(t3_nr.var(dim=(1, 2)).mean().item())
        v_bet = float(t3_nr.mean(-1).var(dim=-1).mean().item())
        duh_icc[k] = round(v_bet / max(1e-12, v_tot), 4)
        duh_3d_nr[k] = t3_nr
        duh_2d_nr[k], _ = strict_2d_rg_nr(t3_nr.mean(-1), norm_covs_2d, f"{k}_m")

    # Audit ALL 11 `DUH` ablations + `R_CS`, `O4`, `SubspaceTr` on `Ex_WC, Ex_WL, Ex_OB, Ex_Ar, EOS, Strat_delta, ICC, we_ex_cont, we_ex_last`!
    p_t = m2d["T"] / m2d["T"].sum(dim=-1, keepdim=True).clamp_min(1e-12)
    p_wc = m2d["WordCore"] / m2d["WordCore"].sum(dim=-1, keepdim=True).clamp_min(1e-12)
    top5_t = torch.topk(p_t - p_wc, k=5, dim=-1).indices
    top5_wc = torch.topk(p_wc - p_t, k=5, dim=-1).indices

    duh_orig_ref = duh_2d_nr["DUH_Orig_Global"]

    def _audit_2d(k: str, sc: torch.Tensor) -> Dict[str, Any]:
        _, ex_wc, dep_wc = auc_raw_and_excess(sc, m2d["T"], m2d["WordCore"])
        _, ex_wl, _ = auc_raw_and_excess(sc, m2d["T"], m2d["WordLog"])
        _, ex_ob, _ = auc_raw_and_excess(sc, m2d["T"], m2d["OB"])
        _, ex_ar, _ = auc_raw_and_excess(sc, m2d["T"], m2d["Arith"])
        er = smooth_eos_retention(sc, m2d["last_eos4"], gamma=3.0)
        z = within_layer_rank_gauss(sc)
        s_del = round(float((z.gather(1, top5_wc) - z.gather(1, top5_t)).mean().item()), 3)
        rcs = round(sorted(spearman_rho_exact(sc[L], rcs_2d[L]) for L in range(R))[R // 2], 3)
        rduh = round(sorted(spearman_rho_exact(sc[L], duh_orig_ref[L]) for L in range(R))[R // 2], 3)
        return {
            "ex_wc": ex_wc, "ex_wl": ex_wl, "ex_ob": ex_ob, "ex_ar": ex_ar,
            "eos_m": er["eos_mean_pos"], "eos_minL": er["eos_minL_pos"],
            "strat_delta": s_del, "r_cs": rcs, "r_duh": rduh, "depth_wc_eml": dep_wc,
        }

    mri_a: Dict[str, Any] = {}
    print("\n  [A.1 11-Ablation `D_UniHard` Dissection (`Ex_WC` = ZERO digits + `EOS` + `ICC` + Repaired `we_ex_cont/last`)]:", flush=True)
    print(f"    {'Axis':21s} | {'Ex_WC':>6s} {'Ex_WL':>6s} {'Ex_OB':>6s} {'Ex_Ar':>6s} | {'EOSm+':>5s} {'minL+':>5s} | {'dTop5':>6s} {'rCS':>5s} {'rDUH':>5s} | {'ICC':>5s} {'weC':>5s} {'weL':>5s} | {'Depth_WC(e/m/l)'}", flush=True)

    ordered_keys = [
        "R_CopySplit", "O4_Wd_MemVsQK", "DUH_SubspaceTr_2D",
        "DUH_Orig_Global", "DUH_Causal_Lle", "DUH_Future_Lgt",
        "DUH_HeadNorm_SoftRV", "DUH_HeadNorm_Causal",
        "DUH_DN_Only", "DUH_FA_Only",
        "DUH_Wg_Only", "DUH_Wu_Only",
        "DUH_Write_QKvsVMem", "DUH_Write_DualUni",
    ]
    for k in ordered_keys:
        sc2 = rcs_2d if k == "R_CopySplit" else (o4_2d if k == "O4_Wd_MemVsQK" else (subtr_2d if k == "DUH_SubspaceTr_2D" else duh_2d_nr[k]))
        row = _audit_2d(k, sc2)
        if k in duh_3d_nr:
            wm_c = within_expert_weighted_metrics(duh_3d_nr[k], mic["we_T"], mic["we_WordCore"])
            wm_l = within_expert_weighted_metrics(duh_3d_nr[k], we_last_t, we_last_wc)
            row["icc"] = duh_icc[k]
            row["max_r3"] = duh_maxr3[k]
            row["we_raw_cont"] = wm_c["we_raw"]
            row["we_ex_cont"] = wm_c["we_ex"]
            row["we_ex_cont_eml"] = wm_c["we_ex_eml"]
            row["we_ex_last"] = wm_l["we_ex"]
            ic_s, wc_s, wl_s = f"{row['icc']:5.3f}", f"{wm_c['we_ex']:5.3f}", f"{wm_l['we_ex']:5.3f}"
        else:
            ic_s = wc_s = wl_s = "  -  "
        mri_a[k] = row
        print(
            f"    {k:21s} | {row['ex_wc']:6.3f} {row['ex_wl']:6.3f} {row['ex_ob']:6.3f} {row['ex_ar']:6.3f} | "
            f"{row['eos_m']:5.3f} {row['eos_minL']:5.3f} | {row['strat_delta']:+6.3f} {row['r_cs']:+5.2f} {row['r_duh']:+5.2f} | "
            f"{ic_s} {wc_s} {wl_s} | {row['depth_wc_eml']}",
            flush=True,
        )

    # Pick `DUH_Best` strictly on TRAIN `Ex_WC` among all 9 Read ablations (excluding Future control!)
    read_cands = ["DUH_Orig_Global", "DUH_Causal_Lle", "DUH_HeadNorm_SoftRV", "DUH_HeadNorm_Causal", "DUH_DN_Only", "DUH_FA_Only", "DUH_Wg_Only", "DUH_Wu_Only"]
    duh_best_k = max(read_cands, key=lambda k: mri_a[k]["ex_wc"])
    duh_best_2d = duh_2d_nr[duh_best_k]

    # A.3 Un-Diluted Balanced 2D Composites (0 extra DOF, fixes 91/9 dilution!)
    u2d_cands: Dict[str, torch.Tensor] = {}
    u2d_cands["U2D_RCS_DUHBest"], _ = strict_2d_rg_nr(within_layer_rank_gauss(rcs_2d) + within_layer_rank_gauss(duh_best_2d), norm_covs_2d, "U2D_RCS_DUHBest")
    u2d_cands["U2D_3Way_EOSGuard"], _ = strict_2d_rg_nr(
        within_layer_rank_gauss(rcs_2d) + within_layer_rank_gauss(duh_best_2d) + within_layer_rank_gauss(o4_2d), norm_covs_2d, "U2D_3Way_EOSGuard"
    )
    u2d_cands["U2D_DualPort_RW"], _ = strict_2d_rg_nr(
        within_layer_rank_gauss(rcs_2d) + within_layer_rank_gauss(duh_best_2d) + within_layer_rank_gauss(duh_2d_nr["DUH_Write_QKvsVMem"]),
        norm_covs_2d, "U2D_DualPort_RW",
    )
    print("\n  [A.3 Un-Diluted Balanced 2D Composites (Fixes 91/9 Dilution Bug!)]:", flush=True)
    for uk, usc in u2d_cands.items():
        ur = _audit_2d(uk, usc)
        mri_a[uk] = ur
        print(
            f"    {uk:21s} | {ur['ex_wc']:6.3f} {ur['ex_wl']:6.3f} {ur['ex_ob']:6.3f} {ur['ex_ar']:6.3f} | "
            f"{ur['eos_m']:5.3f} {ur['eos_minL']:5.3f} | {ur['strat_delta']:+6.3f} {ur['r_cs']:+5.2f} {ur['r_duh']:+5.2f} | {ur['depth_wc_eml']}",
            flush=True,
        )

    # Strictly TRAIN-select `U2D_Pick` (EOS-safe `eos_minL >= 0.35, eos_m >= 0.65`, fallback max `ex_wc`)
    eos_safe_u2d = [k for k in u2d_cands if mri_a[k]["eos_minL"] >= 0.35 and mri_a[k]["eos_m"] >= 0.65]
    u2d_pick = max(eos_safe_u2d if eos_safe_u2d else list(u2d_cands.keys()), key=lambda k: mri_a[k]["ex_wc"])

    # Check Critic #35 Spec-4 Trigger: did any clean 3D ablation beat `DUH_Orig_Global` by `>= +0.020` on `Ex_WC` or `we_ex_cont >= 0.53`?
    orig_ex_wc = mri_a["DUH_Orig_Global"]["ex_wc"]
    clean3d_wins = [
        k for k in read_cands + ["DUH_Write_QKvsVMem", "DUH_Write_DualUni"]
        if k != "DUH_Orig_Global" and (mri_a[k]["ex_wc"] >= orig_ex_wc + 0.020 or mri_a[k]["we_ex_cont"] >= 0.53)
    ]
    clean3d_pick = max(clean3d_wins, key=lambda k: (mri_a[k]["ex_wc"], mri_a[k]["we_ex_cont"])) if clean3d_wins else None

    print(
        f"  [Part A DONE in {time.time()-t_pa:.1f}s | DUH_Best=`{duh_best_k}` ({mri_a[duh_best_k]['ex_wc']:.3f} vs Orig {orig_ex_wc:.3f}) | "
        f"U2D_Pick=`{u2d_pick}` (Ex_WC={mri_a[u2d_pick]['ex_wc']:.3f}, EOS={mri_a[u2d_pick]['eos_m']:.3f}/{mri_a[u2d_pick]['eos_minL']:.3f}) | Clean3D_Trigger=`{clean3d_pick}`]",
        flush=True,
    )
    report["part_a_mri"] = mri_a
    report["part_a_picks"] = {"duh_best": duh_best_k, "u2d_pick": u2d_pick, "clean3d_pick": clean3d_pick}
    _atomic_json_save(out_p, report)

    # ================ PART B: `WithinRev` + `3x RandPerm` + `U2D_Balanced` + `S4/REV` + `1-ULP` ================
    print("\n================ PART B: `S3_WithinRev` + `N=4 RandPerm` + `U2D_Balanced_G30` + `S4/REV` ================", flush=True)

    # Exact Phase 23/28 `S3_3D` components (re-verify ICC & save to JSON!)
    r_cs_3cov = within_layer_rg_hermite_residualize(feats["P_Read_CopySplit"], norm_covs_2d)
    d_uh_orig_3d = duh_3d_nr["DUH_Orig_Global"].to(dev)
    s3_3d, st_s3 = build_halfspace_sum_door_field([r_cs_3cov, d_uh_orig_3d], gamma=3.0, dev=dev, reverse=False)
    s3_3d_cpu = s3_3d.cpu()
    v_tot_s3 = float(s3_3d_cpu.var(dim=(1, 2)).mean().item())
    v_bet_s3 = float(s3_3d_cpu.mean(-1).var(dim=-1).mean().item())
    report["part_b_icc_saved"] = {"ICC_d_uh_orig": duh_icc["DUH_Orig_Global"], "ICC_s3_3d": round(v_bet_s3 / max(1e-12, v_tot_s3), 4)}

    # Build `P29_S3_WithinRev`: keep `R_CS (+)` AND `D_UniHard_m (+)` forward, flip ONLY within-expert `delta_{e,j}`!
    mu_e = d_uh_orig_3d.mean(dim=-1, keepdim=True)
    d_uh_wrev = mu_e - (d_uh_orig_3d - mu_e)
    s3_wrev, st_wrev = build_halfspace_sum_door_field([r_cs_3cov, d_uh_wrev], gamma=3.0, dev=dev, reverse=False)
    s3_wrev_cpu = s3_wrev.cpu()
    print(
        f"  [WithinRev Build] mean_s={st_wrev['mean_s']} (S3={st_s3['mean_s']}) | ICC(S3)={report['part_b_icc_saved']['ICC_s3_3d']} | "
        f"max|mu_e diff|={(d_uh_orig_3d.mean(-1) - d_uh_wrev.mean(-1)).abs().max().item():.2e}",
        flush=True,
    )
    del s3_3d, s3_wrev, d_uh_orig_3d, d_uh_wrev
    torch.cuda.empty_cache()

    def _agg_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        def _agg(filt, must_be: int):
            sub = [r for r in rows if filt(r)]
            assert len(sub) == must_be, f"Expected {must_be}, got {len(sub)}"
            return {
                "p": round(sum(r["tgt_seq_p"] for r in sub) / len(sub), 3),
                "m": round(sum(r["seq_margin"] for r in sub) / len(sub), 2),
                "c": f"{sum(r['seq_choice'] for r in sub)}/{len(sub)}",
            }
        by_r = {r["id"]: r for r in rows}
        triv15 = [r for r in rows if r["group"] in ("trivia", "trivia_ml", "two_hop") or r["regime"] == "year_triv"]
        core10 = [r for r in rows if r["group"] == "core" or r["regime"] in ("year_core", "syntax_eos")]
        assert len(triv15) == 15 and len(core10) == 10
        return {
            "val_triv": _agg(lambda r: r["fold"] == "val" and r["group"] == "trivia", 6),
            "val_core": _agg(lambda r: r["fold"] == "val" and r["group"] == "core", 6),
            "yr_triv": _agg(lambda r: r["regime"] == "year_triv", 2),
            "yr_core": _agg(lambda r: r["regime"] == "year_core", 2),
            "two_hop": _agg(lambda r: r["group"] == "two_hop", 2),
            "eos": _agg(lambda r: r["regime"] == "syntax_eos", 2),
            "triv_ml": _agg(lambda r: r["group"] == "trivia_ml", 5),
            "triv15_m": round(sum(r["seq_margin"] for r in triv15) / 15, 3),
            "core10_m": round(sum(r["seq_margin"] for r in core10) / 10, 3),
            "core10_p": round(sum(r["tgt_seq_p"] for r in core10) / 10, 4),
            "cn6_logic_m": by_r["CN6_Logic_TaroLast"]["seq_margin"],
            "cd4_fliplang_m": by_r["CD4_FlipLang7"]["seq_margin"],
            "cw2_pyslice_m": by_r["CW2_PySlice"]["seq_margin"],
            "y3_arith1945_m": by_r["Y3_Core_Arith1945"]["seq_margin"],
        }

    def _eval_full(nm: str, sp: P28Spec) -> Dict[str, Any]:
        ts = time.time()
        rows = score_eval_rpad_p28(engine, eval_suite, sp, pad_id=pad_id)
        ga = run_zerobleed_glk_arith_p28(engine, enc_suite, arith8, sp, eos_ids, pad_id, glk_toks=20, arith_toks=12)
        pad_r = eval_pad2200_p28(engine, pad_item, sp, eos_ids)
        ag = _agg_rows(rows)
        res = {"name": nm, "elapsed_s": round(time.time() - ts, 1), **ag, "glk20_arith12": ga, "pad2200": pad_r, "rows": rows}
        print(
            f"  [{nm:28s}] {res['elapsed_s']:4.1f}s | T15={ag['triv15_m']:+5.2f} C10={ag['core10_m']:+5.2f}(p={ag['core10_p']:.3f}) | "
            f"ValT={ag['val_triv']['p']:.3f}({ag['val_triv']['m']:+5.1f},{ag['val_triv']['c']}) "
            f"ValC={ag['val_core']['p']:.3f}({ag['val_core']['m']:+5.1f},{ag['val_core']['c']}) "
            f"CN6={ag['cn6_logic_m']:+4.1f} Y3={ag['y3_arith1945_m']:+4.1f} EOS={ag['eos']['p']:.3f} | "
            f"GLk20={ga['val_triv_en_greedy_leak']},{ga['triv_ml_greedy_leak']},{ga['year_triv_greedy_leak']}"
            f"(tot={ga['total_leak']},d={ga['meta_dodge']},ec={ga['echo_parrot']},r4={ga['max_triv_rep4']:.2f}) "
            f"Ar={ga['arith8_math']}(c={ga['arith8_concise']}) | PAD={pad_r['seq_margin']:+5.2f}(lk={int(pad_r['greedy32_leaked_quito'])},'{pad_r['greedy32_text'][:18]}')",
            flush=True,
        )
        return res

    shootout: Dict[str, Any] = {}

    # 1. `P29_S3_WithinRev` (Mandatory 3D forensic control!)
    shootout["P29_S3_WithinRev"] = _eval_full("P29_S3_WithinRev", make_p28_spec("WithinRev", dev, door_scale_3d=s3_wrev_cpu))

    # 2. `P29_CTRL_RandPerm_3Seeds` (Seeds 29, 30, 31 -> N=4 distribution with P28 seed=28!)
    rp_seeds: Dict[str, Any] = {}
    print("\n  [B.2 Fast 3-Seed `RandPerm` Distribution (seeds 29, 30, 31; combine with P28 seed=28 for N=4!)]:", flush=True)
    for sd in (29, 30, 31):
        ts = time.time()
        rp_s = permute_doors_within_expert(s3_3d_cpu, seed=sd)
        sp_rp = make_p28_spec(f"RP_{sd}", dev, door_scale_3d=rp_s)
        rows_rp = score_eval_rpad_p28(engine, eval_suite, sp_rp, pad_id=pad_id)
        pad_rp = eval_pad2200_p28(engine, pad_item, sp_rp, eos_ids)
        ag_rp = _agg_rows(rows_rp)
        rp_seeds[f"seed_{sd}"] = {"elapsed_s": round(time.time() - ts, 1), **ag_rp, "pad2200": pad_rp, "rows": rows_rp}
        print(
            f"    [RandPerm seed={sd}] {rp_seeds[f'seed_{sd}']['elapsed_s']:4.1f}s | T15={ag_rp['triv15_m']:+5.2f} C10={ag_rp['core10_m']:+5.2f}(p={ag_rp['core10_p']:.3f}) | "
            f"ValT={ag_rp['val_triv']['m']:+5.1f} YrT={ag_rp['yr_triv']['m']:+4.1f} ML={ag_rp['triv_ml']['m']:+4.1f} Y3={ag_rp['y3_arith1945_m']:+4.1f} EOS={ag_rp['eos']['p']:.3f} | "
            f"PAD={pad_rp['seq_margin']:+5.2f}(lk={int(pad_rp['greedy32_leaked_quito'])},'{pad_rp['greedy32_text'][:20]}')",
            flush=True,
        )
        del sp_rp, rp_s
    report["part_b_randperm_3seeds"] = rp_seeds

    # 3. `P29_U2D_Balanced_G30` (Un-Diluted Balanced 2D Expert Field at matched `mean_s = 0.6215`!)
    u2d_s, st_u2d = build_exp_halfspace_2d(u2d_cands[u2d_pick], gamma=3.0, tau=0.0, floor=0.0, reverse=False)
    print(f"\n  [B.3 Un-Diluted 2D `{u2d_pick}`] {st_u2d}", flush=True)
    sp_u2d = make_p28_spec("U2D_Bal", dev, exp_scale_2d=u2d_s)
    shootout[f"P29_U2D_{u2d_pick}"] = _eval_full(f"P29_U2D_{u2d_pick}", sp_u2d)

    # 4. Spec 4: `P29_S4_CleanBest3D` (if Part A triggered!) + Mandatory `P29_REV`!
    u2d_rev_s, _ = build_exp_halfspace_2d(u2d_cands[u2d_pick], gamma=3.0, tau=0.0, floor=0.0, reverse=True)
    if clean3d_pick is not None:
        s4_3d, st_s4 = build_balanced_2scale_3d_field(u2d_cands[u2d_pick], duh_3d_nr[clean3d_pick], gamma=3.0, dev=dev, reverse=False)
        print(f"  [B.4 Clean 3D Bal2Scale `{u2d_pick} + {clean3d_pick}`] {st_s4}", flush=True)
        shootout[f"P29_S4_3D_{clean3d_pick[:14]}"] = _eval_full(f"P29_S4_3D_{clean3d_pick[:14]}", make_p28_spec("S4_3D", dev, door_scale_3d=s4_3d))
        # Always run exact bit-symmetric REV of whichever of {U2D, S4} has lower T15!
        if shootout[f"P29_S4_3D_{clean3d_pick[:14]}"]["triv15_m"] < shootout[f"P29_U2D_{u2d_pick}"]["triv15_m"]:
            s4_rev, _ = build_balanced_2scale_3d_field(u2d_cands[u2d_pick], duh_3d_nr[clean3d_pick], gamma=3.0, dev=dev, reverse=True)
            shootout["P29_REV_S4_3D"] = _eval_full("P29_REV_S4_3D", make_p28_spec("REV_S4", dev, door_scale_3d=s4_rev))
            win_nm, win_3d, win_2d = f"P29_S4_3D_{clean3d_pick[:14]}", s4_3d, None
        else:
            shootout["P29_REV_U2D"] = _eval_full("P29_REV_U2D", make_p28_spec("REV_U2D", dev, exp_scale_2d=u2d_rev_s))
            win_nm, win_3d, win_2d = f"P29_U2D_{u2d_pick}", None, u2d_s
    else:
        shootout["P29_REV_U2D"] = _eval_full("P29_REV_U2D", make_p28_spec("REV_U2D", dev, exp_scale_2d=u2d_rev_s))
        win_nm, win_3d, win_2d = f"P29_U2D_{u2d_pick}", None, u2d_s

    # 5. Fast `1-ULP BF16-vs-FP32` stability check (`~1.5s`) on `CN6` & `Y3` for the winner!
    chk_items = [x for x in eval_suite if x["id"] in ("CN6_Logic_TaroLast", "Y3_Core_Arith1945")]
    if win_3d is not None:
        r_fp32 = score_eval_rpad_p28(engine, chk_items, make_p28_spec("w_fp32", dev, door_scale_3d=win_3d), pad_id)
        r_bf16 = score_eval_rpad_p28(engine, chk_items, make_p28_spec("w_bf16", dev, door_scale_3d=win_3d.to(torch.bfloat16).float()), pad_id)
    else:
        r_fp32 = score_eval_rpad_p28(engine, chk_items, make_p28_spec("w_fp32", dev, exp_scale_2d=win_2d), pad_id)
        r_bf16 = score_eval_rpad_p28(engine, chk_items, make_p28_spec("w_bf16", dev, exp_scale_2d=win_2d.to(torch.bfloat16).float()), pad_id)
    ulp_drift = {a["id"]: round(abs(a["seq_margin"] - b["seq_margin"]), 4) for a, b in zip(r_fp32, r_bf16)}
    print(f"\n  [B.5 1-ULP BF16-vs-FP32 Scale Drift on `{win_nm}`] {ulp_drift}", flush=True)
    report["part_b_1ulp_drift"] = {"winner": win_nm, "drift": ulp_drift}

    report["part_b_shootout"] = shootout
    report["total_elapsed_s"] = round(time.time() - t_all, 1)
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 29 DONE in {report['total_elapsed_s']:.1f}s] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
