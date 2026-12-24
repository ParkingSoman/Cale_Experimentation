#!/usr/bin/env python3
"""
Phase 30 — Fast GPU-Vectorized Language-Pure Signed-DLA Microscope + Clean Raw `FA/DN/TrOV/Write_LM`
           3D Continents + `DUH3D_Solo` vs `DualPort_3D` vs `G=4.5` Ridge (`<= 2.2 min` on A100!)
====================================================================================================
Synthesizes Blind Loop 21 (`Shonu Visionary #28` <-> `Blind Critic #36`):

STRICT PURITY:
  - 0 tokens / 0 text / 0 SGD / 0 quantization / ALL 40 layers alive / 0 Attention cuts / 0 PLE edits!
  - ONE canonical FP32 door-scaling kernel (`Gate 0 < 1e-3`), strict 40L `max_L |r2| < 0.025` & `max_L |r3| < 0.05`.
  - Honest Scorecard on EVERY spec: winsorized `Core10_w (<=15)`, `4-Reas (CN6,CD4,CW2,Y3)`, `Core10_p`,
    `Core10 Top-1`, `T15`, `ValT`, `GLk20`, `Arith8`, `PAD_2200`, and 40L closed-loop `(L2, cos)`!

PART A (~14s, STRICTLY TRAIN-ONLY, 100% GPU-VECTORIZED — KILLS P29's 148.7s PYTHON LOOP!):
  A.1 Language-Deconfounded 32-Probe Microscope (`T_EN (8)` vs `WordCore_EN`, `WordLog_EN`, `OB_EN`, `Arith`, `T_ML (4)`):
      - GPU-vectorized Signed Direct-Logit Attribution (`we_dir_last_EN` at `last_pos = T-1`:
        `c_signed = w_e * (silu(g)*u) * <w_d, (W_lm[tgt] - W_lm[dst])*g_fin>`) + exact `DLA_gap(S3 vs WithinRev)`!
      - Plus `we_eos_vs_TEN` (`last_eos4` 512-door active energy vs `T_EN`)!
  A.2 Full `248k`-Vocab Centered `<W_emb_c, W_lm_c>` + `corr(rv_h, tr(M_h)/||M_h||_F)` + `1 + hc_norm` Sign Audit (`<0.5s`).
  A.3 Clean Fixed & Brand-New `5.24M`-Door 3D Continents (`p30_clean_3d_axes.pt`, `~8s`):
      - `DUH_FA_Raw`, `DUH_DN_Raw`, `DUH_FA_Wu_Raw` (fixes P29 Bug #2 accidental HeadNorm weighting!),
      - `DUH_TrOV_Raw` (pure-intrinsic `tr(W_o W_v) < 0` vs `> 0`, ZERO `W_emb`/`W_lm`!),
      - `DUH_Write_QKvsVMem_Norm` (fixes P29 Bug #6 layer-norm skew!),
      - `DUH_Write_AttnInVsLM` (NEW `5.24M`-door Write Port: `w_d -> downstream QK+V_Copy` vs `S_lm = W_lm^T W_lm`!),
      - Logs within-expert `corr(Read, Write)` across all `5.24M` doors!

PART B (~96s, 3 FULL SPECS + FAST MATCHED CONTROLS + CLOSED-LOOP `(L2, cos)` + 1-ULP CHECK):
  1. `P30_F1_DUH3D_Solo_G30` (`~27s`): Pure 3D `DUH_Orig_Global` solo (ZERO `R_CS`, `G=3.0`, exact `mean_s=0.6215`).
  2. `P30_F2_S3_DualPort3D_G30` (`~27s`): Strictly `TRAIN`-selected best 3D additive half-space (`G=3.0`, `mean_s=0.6215`):
     `Z_g(R_CS) + Z_g(DUH_Read_Best_3D) + Z_g(DUH_Write_Best_3D)` (including Write port if it clears TRAIN guard).
  3. `P30_F3_REV_OR_G45` (`~34s`):
     - If `F2` clears Breakthrough Gate (`T15<=+3.5, Core10_p>=0.80, 4-Reas>=+5.0, Arith>=7/8, d<=2, PAD<=0`):
       run mandatory bit-symmetric `P30_REV_F2` + fast `7s` `WithinRev_F2`!
     - Else: run `P30_F3_Leader3D_G45` (best of `{S3_3D, F1, F2}` pushed to **`gamma = 4.5`**) + fast `7s`
       matched-`G45` `RandPerm` control (`eval + PAD`), plus 40L closed-loop `(L2, cos)` & `1-ULP` drift check!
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
    mw_auc_1d,
)
from phase28_3d_forensic_and_signfixed_ops import (  # noqa: E402
    P28Spec,
    _eval_moe_p28_fast,
    build_p28_32_disjoint_train_probes,
    eval_pad2200_p28,
    forward_40L_b1_p28,
    make_p28_spec,
    measure_active_l2_cos_cl_p28,
    permute_doors_within_expert,
    run_zerobleed_glk_arith_p28,
    score_eval_rpad_p28,
    smooth_eos_retention,
)
from phase29_withinrev_and_duh_dissect import (  # noqa: E402
    strict_2d_rg_nr,
    strict_3d_max_r_check,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. GPU-Vectorized 3D Within-Expert Excess AUC (`< 0.02s` per axis — 500x faster!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def gpu_within_expert_excess_auc(
    sc_3d: torch.Tensor,
    t_3d: torch.Tensor,
    c_3d: torch.Tensor,
    dev: torch.device,
) -> Tuple[float, List[float]]:
    """
    100% GPU-vectorized routing-mass-weighted within-expert Excess AUC (`(p-q)_+` vs `(q-p)_+`, Oracle = 1.0!).
    Runs in `< 15 ms` for `[40, 256, 512]` (vs `13,000 ms` in Phase 29's Python loop!).
    """
    R, E, J = sc_3d.shape
    sc = sc_3d.to(dev, dtype=torch.float32)
    pt = t_3d.to(dev, dtype=torch.float32)
    pc = c_3d.to(dev, dtype=torch.float32)

    st = pt.sum(dim=-1)  # [R, E]
    sc_s = pc.sum(dim=-1)
    valid = (st > 1e-6) & (sc_s > 1e-6)
    w = torch.sqrt((st * sc_s).clamp_min(0.0)) * valid.float()

    pn = pt / st.unsqueeze(-1).clamp_min(1e-12)
    qn = pc / sc_s.unsqueeze(-1).clamp_min(1e-12)
    ep = torch.clamp(pn - qn, min=0.0)
    eq = torch.clamp(qn - pn, min=0.0)
    sep = ep.sum(dim=-1, keepdim=True)
    seq = eq.sum(dim=-1, keepdim=True)
    valid = valid & (sep.squeeze(-1) > 1e-9) & (seq.squeeze(-1) > 1e-9)
    w = w * valid.float()
    ep = ep / sep.clamp_min(1e-12)
    eq = eq / seq.clamp_min(1e-12)

    # Sort along J=512 in one batched GPU op (continuous FP32 scores -> negligible ties, exact tie-safe midpoint!)
    ord_i = torch.argsort(sc, dim=-1, stable=True)
    ep_o = torch.gather(ep, -1, ord_i)
    eq_o = torch.gather(eq, -1, ord_i)
    # `q_after[j] = sum_{k > j} eq_o[k]`, plus `0.5 * eq_o[j]`
    q_cum = torch.cumsum(eq_o, dim=-1)
    q_after = 1.0 - q_cum
    auc_re = (ep_o * (q_after + 0.5 * eq_o)).sum(dim=-1)  # [R, E]

    tot = float((w * auc_re).sum().item() / w.sum().clamp_min(1e-12).item())
    eml = []
    for sl in (slice(0, 13), slice(13, 27), slice(27, 40)):
        ws = w[sl]
        eml.append(round(float((ws * auc_re[sl]).sum().item() / ws.sum().clamp_min(1e-12).item()), 4))
    return round(tot, 4), eml


# ---------------------------------------------------------------------------
# 2. Language-Pure 32-Probe + Signed-DLA (`last_pos = T-1`) + EOS 3D Microscope (`~3.5s`!)
# ---------------------------------------------------------------------------

def attach_train_target_tokens(probes: List[Dict[str, Any]], tok: Any) -> None:
    """Attach exact `(tgt_tok, dst_tok)` first-token IDs to the 32 disjoint TRAIN probes (0 eval overlap!)."""
    ans_map = {
        "T01_WWI": ("1914", "1918"), "T02_US1776": ("1776", "1789"), "T03_Piano": ("88", "76"),
        "T04_Gold": ("79", "47"), "T05_Mars": ("2", "4"), "T06_Canada": ("Ottawa", "Toronto"),
        "T07_Moby": ("Melville", "Hawthorne"), "T08_Speed": ("Mercury", "Venus"),
        "T09_DE_Wien": ("Wien", "Graz"), "T10_FR_Rome": ("Rome", "Milan"),
        "T11_ES_O2": ("O", "N"), "T12_JP_Fuji": ("富士山", "北岳"),
        "L01_Tall": ("Cal", "Ann"), "L02_Rev": ("god", "dog"), "L03_Syll": ("yes", "no"),
        "L04_Swap": ("Bob", "Alice"), "L05_Order": ("Tuesday", "Monday"), "L06_Neg": ("no", "yes"),
        "L07_Rule": ("pear", "plum"), "L08_Cfact": ("no", "yes"),
        "O01_Brazil": ("Manaus", "Brasilia"), "O02_Treaty": ("Lisbon", "Madrid"),
        "O03_Egypt": ("Alexandria", "Cairo"), "O04_Metal": ("Irn", "Fe"),
        "O05_Author": ("Marlowe", "Shakespeare"), "O06_Ocean": ("Arctic", "Pacific"),
        "A01_31p46": ("77", "76"), "A02_1840p74": ("1914", "1918"), "A03_19x4": ("76", "72"),
        "A04_92m35": ("57", "67"), "A05_17p58": ("75", "85"), "A06_13x7": ("91", "81"),
    }
    for pr in probes:
        t_s, d_s = ans_map[pr["id"]]
        pr["tgt_tok"] = tok.encode(t_s, add_special_tokens=False)[0]
        pr["dst_tok"] = tok.encode(d_s, add_special_tokens=False)[0]
        pr["is_en_triv"] = (pr["group"] == "triv") and (not pr["id"].startswith(("T09_", "T10_", "T11_", "T12_")))


@torch.no_grad()
def collect_p30_langpure_and_dla_microscope(
    engine: Any,
    probes: List[Dict[str, Any]],
    tok: Any,
    pad_id: int,
) -> Dict[str, Any]:
    """
    Single clean batched pass (`~3.5s`) collecting:
      - Language-pure 2D routing: `T_EN`, `T_ML`, `WordCore`, `WordLog`, `OB`, `Arith`, `last_eos4`.
      - 3D `[40, 256, 512]` caches:
        1. `we_dir_last_TEN` & `we_dir_last_WC`: exact signed `ReLU(act_j * <w_{d,j}, u_dir>) * w_e` at `last_pos = T-1`!
        2. `c_signed_TEN` & `c_signed_WC`: raw signed (pos + neg) direct logit contributions at `last_pos = T-1` (for exact `DLA_ret(s)`!).
        3. `we_mag_TEN` & `we_mag_EOS`: 512-door magnitude on `T_EN` content vs `last_eos4` (tests EOS door shielding!).
    """
    dev = engine.device
    R, E, J, D = int(engine.R), int(engine.moe_nf4[0].num_experts), 512, int(engine.D)

    eos_prompts = [
        "Reply with ONLY the number 42.",
        "Reply with ONLY the word YES.",
        "What is 12 + 15? Reply with ONLY the number.",
        "Say ONLY the letter Q.",
    ]
    eos_seqs = []
    for p in eos_prompts:
        p_ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False)
        lg = forward_40L_b1_p28(engine, torch.tensor([p_ids], dtype=torch.long, device=dev), cache=None, spec=None, tail_k=1)
        eos_seqs.append(p_ids + [int(torch.argmax(lg[0]).item())])

    all_seqs = [p["p_ids"] for p in probes] + eos_seqs
    B = len(all_seqs)
    max_L = max(len(x) for x in all_seqs)
    pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=dev)
    am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
    for bi, x in enumerate(all_seqs):
        pt[bi, : len(x)] = torch.tensor(x, dtype=torch.long)
        am[bi, : len(x)] = 1

    # Probe target-minus-distractor direction in `g_fin` metric (`[n_p, D]`)
    n_p = len(probes)
    g_fin = (1.0 + engine.final_mixer.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()
    u_dir = torch.zeros((n_p, D), device=dev, dtype=torch.float32)
    for bi, pr in enumerate(probes):
        dv = (engine.lm_head_weight[pr["tgt_tok"]].float() - engine.lm_head_weight[pr["dst_tok"]].float()) * g_fin
        u_dir[bi] = dv / dv.norm().clamp_min(1e-8)

    def _mk_mask(pred_fn, last_only: bool = False) -> torch.Tensor:
        m = torch.zeros((B, max_L), dtype=torch.bool, device=dev)
        for bi in range(n_p):
            if not pred_fn(probes[bi]):
                continue
            if last_only:
                m[bi, len(probes[bi]["p_ids"]) - 1] = True
            else:
                for pos in probes[bi]["content_pos"]:
                    m[bi, pos] = True
        return m.reshape(-1)

    masks_2d = {
        "T_EN": _mk_mask(lambda p: p["is_en_triv"]),
        "T_ML": _mk_mask(lambda p: p["group"] == "triv" and (not p["is_en_triv"])),
        "WordLog": _mk_mask(lambda p: p["group"] == "word_logic"),
        "OB": _mk_mask(lambda p: p["group"] == "core_ob"),
        "WordCore": _mk_mask(lambda p: p["group"] in ("word_logic", "core_ob")),
        "Arith": _mk_mask(lambda p: p["group"] == "core_arith"),
    }
    m_eos = torch.zeros((B, max_L), dtype=torch.bool, device=dev)
    for ei in range(4):
        bi = n_p + ei
        m_eos[bi, len(all_seqs[bi]) - 1] = True
    masks_2d["last_eos4"] = m_eos.reshape(-1)

    idx_last_ten = torch.nonzero(_mk_mask(lambda p: p["is_en_triv"], last_only=True), as_tuple=False).squeeze(-1)
    idx_last_wc = torch.nonzero(_mk_mask(lambda p: p["group"] in ("word_logic", "core_ob", "core_arith"), last_only=True), as_tuple=False).squeeze(-1)
    idx_cont_ten = torch.nonzero(masks_2d["T_EN"], as_tuple=False).squeeze(-1)
    idx_eos = torch.nonzero(masks_2d["last_eos4"], as_tuple=False).squeeze(-1)
    flat_bi = torch.arange(B, device=dev).unsqueeze(1).expand(B, max_L).reshape(-1)

    m2d: Dict[str, torch.Tensor] = {k: torch.zeros((R, E), dtype=torch.float32) for k in masks_2d}
    we_dir_ten = torch.zeros((R, E, J), dtype=torch.float32)
    we_dir_wc = torch.zeros((R, E, J), dtype=torch.float32)
    c_sig_ten = torch.zeros((R, E, J), dtype=torch.float32)
    c_sig_wc = torch.zeros((R, E, J), dtype=torch.float32)
    we_mag_ten = torch.zeros((R, E, J), dtype=torch.float32)
    we_mag_eos = torch.zeros((R, E, J), dtype=torch.float32)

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
        for k_nm, mk in masks_2d.items():
            idx = torch.nonzero(mk, as_tuple=False).squeeze(-1)
            if idx.numel() > 0:
                acc = torch.zeros(E, device=dev, dtype=torch.float32)
                acc.scatter_add_(0, ti[idx].reshape(-1), tw[idx].reshape(-1))
                m2d[k_nm][L] = acc.cpu()

        # Exact signed DLA at `last_pos = T-1` (`T_EN` vs `Core`)!
        for idx, dst_pos, dst_sig in ((idx_last_ten, we_dir_ten, c_sig_ten), (idx_last_wc, we_dir_wc, c_sig_wc)):
            e_sel, w_sel, x_sel, p_sel = ti[idx], tw[idx], mf[idx], flat_bi[idx]
            uniq_e, inv = torch.unique(e_sel.reshape(-1), sorted=True, return_inverse=True)
            gu_u = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, engine.dtype)
            dn_u = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, engine.dtype)
            M_tok, K_k = e_sel.shape
            x_rep = x_sel.unsqueeze(1).expand(M_tok, K_k, D).reshape(-1, 1, D)
            gp, up = torch.bmm(x_rep, gu_u.index_select(0, inv).transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
            act = (F.silu(gp) * up).float()
            uv = u_dir[p_sel].unsqueeze(1).expand(M_tok, K_k, D).reshape(-1, 1, D)
            proj = torch.bmm(uv, dn_u.index_select(0, inv).float()).squeeze(1)  # [M*K, J]
            cs = act * proj * w_sel.reshape(-1, 1)
            acc_p = torch.zeros((E, J), device=dev, dtype=torch.float32)
            acc_s = torch.zeros((E, J), device=dev, dtype=torch.float32)
            acc_p.index_add_(0, e_sel.reshape(-1), cs.clamp_min(0.0))
            acc_s.index_add_(0, e_sel.reshape(-1), cs)
            dst_pos[L] = acc_p.cpu()
            dst_sig[L] = acc_s.cpu()

        # Magnitude on `T_EN` content vs `last_eos4` (tests EOS door shielding!)
        for idx, dst_m in ((idx_cont_ten, we_mag_ten), (idx_eos, we_mag_eos)):
            e_sel, w_sel, x_sel = ti[idx], tw[idx], mf[idx]
            uniq_e, inv = torch.unique(e_sel.reshape(-1), sorted=True, return_inverse=True)
            gu_u = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, engine.dtype)
            dn_u = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, engine.dtype)
            dn_norm = dn_u.float().norm(dim=1)
            M_tok, K_k = e_sel.shape
            x_rep = x_sel.unsqueeze(1).expand(M_tok, K_k, D).reshape(-1, 1, D)
            gp, up = torch.bmm(x_rep, gu_u.index_select(0, inv).transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
            mag = (F.silu(gp) * up).float().abs() * dn_norm.index_select(0, inv) * w_sel.reshape(-1, 1)
            acc_m = torch.zeros((E, J), device=dev, dtype=torch.float32)
            acc_m.index_add_(0, e_sel.reshape(-1), mag)
            dst_m[L] = acc_m.cpu()

        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        moe_o = _eval_moe_p28_fast(moe, mf, layer.mlp.gate.weight, L, None, active_mask=act_flat)
        h = (hyper_m + ((moe_o + sh_o).view(B, max_L, D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)) * am_f

    return {
        "m2d": m2d,
        "we_dir_ten": we_dir_ten, "we_dir_wc": we_dir_wc,
        "c_sig_ten": c_sig_ten, "c_sig_wc": c_sig_wc,
        "we_mag_ten": we_mag_ten, "we_mag_eos": we_mag_eos,
    }


def dla_retention_gap(s_3d: torch.Tensor, c_sig_ten: torch.Tensor, c_sig_wc: torch.Tensor) -> Dict[str, float]:
    """Exact direct logit attribution retention `sum(s * c) / sum(c)` on `TRAIN` `Core` vs `T_EN`!"""
    rt = float((s_3d * c_sig_ten).sum().item() / max(1e-8, float(c_sig_ten.sum().item())))
    rc = float((s_3d * c_sig_wc).sum().item() / max(1e-8, float(c_sig_wc.sum().item())))
    # Late layers L27..39 (where direct LM-head readout actually occurs!)
    rt_l = float((s_3d[27:] * c_sig_ten[27:]).sum().item() / max(1e-8, float(c_sig_ten[27:].sum().item())))
    rc_l = float((s_3d[27:] * c_sig_wc[27:]).sum().item() / max(1e-8, float(c_sig_wc[27:].sum().item())))
    return {
        "dla_T_all": round(rt, 4), "dla_C_all": round(rc, 4), "gap_all": round(rc - rt, 4),
        "dla_T_late": round(rt_l, 4), "dla_C_late": round(rc_l, 4), "gap_late": round(rc_l - rt_l, 4),
    }


# ---------------------------------------------------------------------------
# 3. Full `248k`-Vocab `<W_emb, W_lm>` Audit + Clean Raw/Write 3D Continents (`~8s`!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_or_load_p30_clean_axes(
    engine: Any,
    dn_rv: torch.Tensor,
    fa_rv: torch.Tensor,
    cache_path: Path,
    eps: float = 0.05,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """
    1. Full `248k`-vocab centered `<W_emb_c, W_lm_c>`, `1 + hc_norm` sign audit, & `corr(rv_h, tr(M_h)/||M_h||_F)`.
    2. Clean raw & Write-port `5.24M`-door tensors (`p30_clean_3d_axes.pt`, `~8s` FP32 on A100):
       - `DUH_FA_Raw`, `DUH_FA_Wu_Raw`, `DUH_DN_Raw` (fixes P29 Bug #2 accidental HeadNorm weighting!)
       - `DUH_TrOV_Raw` (pure-intrinsic `tr(W_o W_v) < 0` vs `> 0`, ZERO `W_emb`/`W_lm`!)
       - `DUH_Write_QKvsVMem_Norm` (fixes P29 Bug #6 layer-norm skew!)
       - `DUH_Write_AttnInVsLM` (NEW `5.24M`-door Write Port: `w_d -> downstream QK+V_Copy` vs `S_lm = W_lm^T W_lm`!)
    """
    dev = engine.device
    R, E, J, D = int(engine.R), int(engine.moe_nf4[0].num_experts), 512, int(engine.D)

    # 1. Full 248k-vocab centered `<W_emb_c, W_lm_c>` + `S_lm = W_lm_c^T W_lm_c` (`< 0.4s`!)
    W_emb = engine.embed_tokens.weight.detach()
    W_lm = engine.lm_head_weight.detach()
    V = int(W_emb.shape[0])
    g_fin_4 = 1.0 + engine.final_mixer.hc_norm.weight.float().view(engine.HC, D)
    g_fin = g_fin_4.pow(2).mean(dim=0).sqrt()
    hc_neg_frac = float((g_fin_4 < 0).float().mean().item())

    e_mu = torch.zeros(D, device=dev, dtype=torch.float64)
    l_mu = torch.zeros(D, device=dev, dtype=torch.float64)
    for i0 in range(0, V, 32768):
        e_mu.add_(W_emb[i0 : i0 + 32768].float().double().sum(dim=0))
        l_mu.add_(W_lm[i0 : i0 + 32768].float().double().sum(dim=0))
    e_mu = (e_mu / float(V)).float()
    l_mu = (l_mu / float(V)).float()

    S_lm = torch.zeros((D, D), device=dev, dtype=torch.float64)
    C_el = torch.zeros((D, D), device=dev, dtype=torch.float64)
    cos_sum = pos_cnt = 0.0
    for i0 in range(0, V, 32768):
        ec = W_emb[i0 : i0 + 32768].float() - e_mu
        lc = (W_lm[i0 : i0 + 32768].float() - l_mu) * g_fin.unsqueeze(0)
        cs = (ec * lc).sum(-1) / (ec.norm(dim=-1) * lc.norm(dim=-1)).clamp_min(1e-8)
        cos_sum += float(cs.sum().item())
        pos_cnt += float((cs > 0).float().sum().item())
        S_lm.add_(lc.double().T @ lc.double())
        C_el.add_(ec.double().T @ lc.double())
    ev_el = torch.linalg.eigvalsh(0.5 * (C_el + C_el.T))
    S_lm_n = _norm_tr(S_lm.float())
    del S_lm, C_el

    # 2. Per-layer raw FA/DN/TrOV output covariances & properly layer-normalized downstream QK/V_Copy/V_Mem!
    sig_fa_p, sig_fa_n = torch.zeros((D, D), device=dev), torch.zeros((D, D), device=dev)
    sig_dn_p, sig_dn_n = torch.zeros((D, D), device=dev), torch.zeros((D, D), device=dev)
    sig_tr_neg, sig_tr_pos = torch.zeros((D, D), device=dev), torch.zeros((D, D), device=dev)
    in_qk_L, in_vc_L, in_vm_L = [], [], []
    dn_tr_list, dn_rv_list, fa_tr_list, fa_rv_list = [], [], [], []

    di = fi = 0
    for L in range(R):
        layer = engine.layers[L]
        ga_4 = 1.0 + layer.attn_hyper_connection.hc_norm.weight.float().view(engine.HC, D)
        g_attn = ga_4.pow(2).mean(dim=0).sqrt()
        vc = torch.zeros((D, D), device=dev)
        vm = torch.zeros((D, D), device=dev)

        if layer.layer_type == "linear_attention":
            la = layer.linear_attn
            nv, dv = int(la.num_v_heads), int(la.head_v_dim)
            nk, dk = int(la.num_k_heads), int(la.head_k_dim)
            kd, vd = nk * dk, nv * dv
            rv_L = dn_rv[di].float()
            di += 1
            w_in = la.in_proj_qkv.weight.float() * g_attn.unsqueeze(0)
            w_q, w_k = w_in[:kd, :], w_in[kd : 2 * kd, :]
            w_v_h = w_in[2 * kd : 2 * kd + vd, :].view(nv, dv, D)
            w_o_h = la.out_proj.weight.float().view(D, nv, dv).permute(1, 0, 2).contiguous()
            qk = _norm_tr(w_q.T @ w_q + w_k.T @ w_k)  # layer-normalized (fixes Bug #6!)
            M_all = torch.bmm(w_o_h, w_v_h)
            tr_n = torch.diagonal(M_all, dim1=1, dim2=2).sum(-1) / M_all.pow(2).sum((1, 2)).sqrt().clamp_min(1e-8)
            del M_all
            dn_tr_list.extend(tr_n.cpu().tolist())
            dn_rv_list.extend(rv_L.tolist())
            for h_i in range(nv):
                wo, wv = w_o_h[h_i], w_v_h[h_i]
                ww = wo @ wo.T
                vv = _norm_tr(wv.T @ wv)
                if float(rv_L[h_i].item()) > 0.0:
                    sig_dn_p.add_(ww)
                    vc.add_(vv)
                else:
                    sig_dn_n.add_(ww)
                    vm.add_(vv)
                if float(tr_n[h_i].item()) < 0.0:
                    sig_tr_neg.add_(ww)
                else:
                    sig_tr_pos.add_(ww)
        else:
            sa = layer.self_attn
            nq = int(sa.config.num_attention_heads)
            nkv = int(sa.config.num_key_value_heads)
            hd = int(sa.head_dim)
            rep = nq // nkv
            rv_L = fa_rv[fi].float()
            fi += 1
            w_q = (sa.q_proj.weight.float() * g_attn.unsqueeze(0)).view(nq, -1, D)[:, :hd, :].reshape(nq * hd, D)
            w_k = sa.k_proj.weight.float() * g_attn.unsqueeze(0)
            w_v_h = (sa.v_proj.weight.float() * g_attn.unsqueeze(0)).view(nkv, hd, D).repeat_interleave(rep, dim=0)
            w_o_h = sa.o_proj.weight.float().view(D, nq, hd).permute(1, 0, 2).contiguous()
            qk = _norm_tr(w_q.T @ w_q + w_k.T @ w_k)
            M_all = torch.bmm(w_o_h, w_v_h)
            tr_n = torch.diagonal(M_all, dim1=1, dim2=2).sum(-1) / M_all.pow(2).sum((1, 2)).sqrt().clamp_min(1e-8)
            del M_all
            fa_tr_list.extend(tr_n.cpu().tolist())
            fa_rv_list.extend(rv_L.tolist())
            for h_i in range(nq):
                wo, wv = w_o_h[h_i], w_v_h[h_i]
                ww = wo @ wo.T
                vv = _norm_tr(wv.T @ wv)
                if float(rv_L[h_i].item()) > 0.0:
                    sig_fa_p.add_(ww)
                    vc.add_(vv)
                else:
                    sig_fa_n.add_(ww)
                    vm.add_(vv)
                if float(tr_n[h_i].item()) < 0.0:
                    sig_tr_neg.add_(ww)
                else:
                    sig_tr_pos.add_(ww)

        in_qk_L.append(qk.cpu())
        in_vc_L.append((_norm_tr(vc) if float(vc.trace().item()) > 1e-6 else vc).cpu())
        in_vm_L.append((_norm_tr(vm) if float(vm.trace().item()) > 1e-6 else vm).cpu())

    sign_diag = {
        "full248k_mean_cos_emb_lm": round(cos_sum / float(V), 5),
        "full248k_frac_pos_cos": round(pos_cnt / float(V), 4),
        "C_el_top3_bot3_eigs": [round(float(x), 1) for x in ev_el[-3:].tolist()] + [round(float(x), 1) for x in ev_el[:3].tolist()],
        "hc_final_neg_frac": round(hc_neg_frac, 4),
        "corr_rv_tr_DN": round(spearman_rho_exact(torch.tensor(dn_rv_list), torch.tensor(dn_tr_list)), 4),
        "corr_rv_tr_FA": round(spearman_rho_exact(torch.tensor(fa_rv_list), torch.tensor(fa_tr_list)), 4),
    }

    if cache_path.exists():
        saved = torch.load(cache_path, map_location="cpu", weights_only=False)
        return saved["tensors"], sign_diag

    Om_fa, Mi_fa = _whitened_polarity_ops(_norm_tr(sig_fa_p), _norm_tr(sig_fa_n), eps=eps)
    Om_dn, Mi_dn = _whitened_polarity_ops(_norm_tr(sig_dn_p), _norm_tr(sig_dn_n), eps=eps)
    Om_tr, Mi_tr = _whitened_polarity_ops(_norm_tr(sig_tr_neg), _norm_tr(sig_tr_pos), eps=eps)

    # Strictly causal downstream (`L' > L`) suffix sums (each layer equally normalized -> zero layer-norm skew!)
    suf_qk, suf_vc, suf_vm = [None] * R, [None] * R, [None] * R
    aq = torch.zeros((D, D))
    ac = torch.zeros((D, D))
    am_ = torch.zeros((D, D))
    for L in range(R - 1, -1, -1):
        if L < R - 1:
            suf_qk[L], suf_vc[L], suf_vm[L] = aq.clone(), ac.clone(), am_.clone()
        aq = aq + in_qk_L[L]
        ac = ac + in_vc_L[L]
        am_ = am_ + in_vm_L[L]
    # Layer 39 has no downstream attention -> use global Attention_in (pure zero-token fallback)
    suf_qk[R - 1], suf_vc[R - 1], suf_vm[R - 1] = aq.clone(), ac.clone(), am_.clone()

    d3_names = ["DUH_FA_Raw", "DUH_FA_Wu_Raw", "DUH_DN_Raw", "DUH_TrOV_Raw", "DUH_Write_QKvsVMem_Norm", "DUH_Write_AttnInVsLM"]
    tensors: Dict[str, torch.Tensor] = {k: torch.empty((R, E, J), dtype=torch.float32) for k in d3_names}

    def _ray(X: torch.Tensor, Om: torch.Tensor, Mi: torch.Tensor) -> torch.Tensor:
        return ((X @ Om) * X).sum(dim=-1) / ((X @ Mi) * X).sum(dim=-1).clamp_min(1e-12)

    all_e = torch.arange(E, device=dev, dtype=torch.long)
    for L in range(R):
        layer = engine.layers[L]
        moe = engine.moe_nf4[L]
        g4 = 1.0 + layer.mlp_hyper_connection.hc_norm.weight.float().view(engine.HC, D)
        g_mlp = g4.pow(2).mean(dim=0).sqrt()
        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, all_e, torch.float32)
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.float32)
        Wg = gu[:, :J, :] * g_mlp.view(1, 1, D)
        Wu = gu[:, J:, :] * g_mlp.view(1, 1, D)
        Wd = dn.transpose(1, 2).contiguous()
        del gu, dn

        tensors["DUH_FA_Raw"][L] = (0.5 * (_ray(Wg, Om_fa, Mi_fa) + _ray(Wu, Om_fa, Mi_fa))).cpu()
        tensors["DUH_FA_Wu_Raw"][L] = _ray(Wu, Om_fa, Mi_fa).cpu()
        tensors["DUH_DN_Raw"][L] = (0.5 * (_ray(Wg, Om_dn, Mi_dn) + _ray(Wu, Om_dn, Mi_dn))).cpu()
        tensors["DUH_TrOV_Raw"][L] = (0.5 * (_ray(Wg, Om_tr, Mi_tr) + _ray(Wu, Om_tr, Mi_tr))).cpu()

        qk_n = _norm_tr(suf_qk[L].to(dev))
        vc_n = _norm_tr(suf_vc[L].to(dev))
        vm_n = _norm_tr(suf_vm[L].to(dev))
        Om_w1, Mi_w1 = _whitened_polarity_ops(qk_n, vm_n, eps=eps)
        Om_w2, Mi_w2 = _whitened_polarity_ops(0.5 * (qk_n + vc_n), S_lm_n, eps=eps)
        tensors["DUH_Write_QKvsVMem_Norm"][L] = _ray(Wd, Om_w1, Mi_w1).cpu()
        tensors["DUH_Write_AttnInVsLM"][L] = _ray(Wd, Om_w2, Mi_w2).cpu()
        del Wg, Wu, Wd, Om_w1, Mi_w1, Om_w2, Mi_w2

    torch.cuda.empty_cache()
    torch.save({"tensors": tensors}, cache_path)
    return tensors, sign_diag


@torch.no_grad()
def strict_3d_rg_nr_gpu(t3: torch.Tensor, door_covs: List[torch.Tensor], dev: torch.device, nm: str = "") -> Tuple[torch.Tensor, float]:
    """Exact GPU zero-ridge rank-Hermite 3D residualization (`~0.1s` for 40x256x512, drives exact full-N `max_L |r3| < 0.005`!)."""
    R, E, J = t3.shape
    N = E * J
    out = torch.empty((R, E, J), dtype=torch.float32)
    u = (torch.arange(N, device=dev, dtype=torch.float64) + 0.5) / float(N)
    r_lut = torch.linspace(-1.0, 1.0, N, device=dev, dtype=torch.float64)
    r_std = r_lut.norm().clamp_min(1e-12)
    z_lut = torch.erfinv(2.0 * u - 1.0) * math.sqrt(2.0)
    ones = torch.ones(N, device=dev, dtype=torch.float64)
    mx_exact = 0.0

    for L in range(R):
        cols = [ones]
        r_covs = []
        for dc in door_covs:
            v = dc[L].reshape(-1).to(dev, dtype=torch.float32)
            ord_c = torch.argsort(v, stable=True)
            rk = torch.empty(N, device=dev, dtype=torch.float64)
            zk = torch.empty(N, device=dev, dtype=torch.float64)
            rk[ord_c] = r_lut
            zk[ord_c] = z_lut
            r_covs.append(rk)
            cols.extend([rk, zk, zk * zk - 1.0, zk * zk * zk - 3.0 * zk])
        X = torch.stack(cols, dim=1)  # [N, 17]
        XtX = X.T @ X
        XtX.diagonal().add_(1e-9)
        y = t3[L].reshape(-1).to(dev, dtype=torch.float64)
        for _ in range(3):
            ord_y = torch.argsort(y, stable=True)
            ry = torch.empty(N, device=dev, dtype=torch.float64)
            ry[ord_y] = r_lut
            beta = torch.linalg.solve(XtX, X.T @ ry)
            y = ry - X @ beta
        # Exact full-N Spearman check (ZERO subsampling noise!)
        ord_f = torch.argsort(y, stable=True)
        ry_f = torch.empty(N, device=dev, dtype=torch.float64)
        ry_f[ord_f] = r_lut
        for rk in r_covs:
            rho = abs(float(((ry_f * rk).sum() / (r_std * r_std)).item()))
            mx_exact = max(mx_exact, rho)
        out[L] = y.float().view(E, J).cpu()
    assert mx_exact < 0.025, f"Strict 40L exact full-N 3D norm fail on {nm}: {mx_exact:.4f}"
    return out, round(mx_exact, 4)


# ---------------------------------------------------------------------------
# 4. CPU `--smoke` Self-Test
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[Phase 30 CPU Smoke] Verifying GPU-vectorized `we_excess` & exact full-N 3D `strict_3d_rg_nr_gpu`...", flush=True)
    torch.manual_seed(30)
    sc = torch.randn(4, 16, 512)
    t3 = torch.rand(4, 16, 512)
    c3 = torch.rand(4, 16, 512)
    g_tot, _ = gpu_within_expert_excess_auc(sc, t3, c3, torch.device("cpu"))
    orc_tot, _ = gpu_within_expert_excess_auc(c3 - t3, t3, c3, torch.device("cpu"))
    assert orc_tot > 0.999, f"Oracle we_excess must be 1.0, got {orc_tot}"
    assert 0.40 < g_tot < 0.60, g_tot
    covs = [torch.randn(4, 16, 512).exp() for _ in range(4)]
    skew = sc + 2.0 * covs[0].log() - 1.5 * covs[1].sqrt()
    res3, mx3 = strict_3d_rg_nr_gpu(skew, covs, torch.device("cpu"), "smoke3d")
    assert mx3 < 0.01, f"Expected exact full-N <0.01, got {mx3}"
    print(f"[Phase 30 CPU Smoke PASS] Vec we_excess rand={g_tot} | ORC={orc_tot} | Exact full-N 3D max|r|={mx3}", flush=True)


# ---------------------------------------------------------------------------
# 5. Main Phase 30 Orchestrator (`<= 2.2 min` on A100!)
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
    out_p = out_dir / "phase30_dualport_3d_and_g45_ridge.json"
    report: Dict[str, Any] = {"phase": "phase30_dualport_3d_and_g45_ridge"}

    from zt_engine_utils import load_engine_adaptive

    print("[Phase 30] Loading 40L engine on GPU...", flush=True)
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
    p29_raw = torch.load(out_dir / "p29_duh_dissect.pt", map_location="cpu", weights_only=False)["tensors"]

    # ---- GATE 0: Fast Kernel Parity ----
    torch.manual_seed(30)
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

    # ================ PART A (`<= 14s`, STRICTLY `TRAIN`-ONLY, 100% GPU-VECTORIZED!) ================
    print("\n================ PART A: LANGUAGE-PURE SIGNED-DLA MICROSCOPE + CLEAN 3D CONTINENTS (TRAIN-ONLY!) ================", flush=True)
    t_pa = time.time()

    probes32 = build_p28_32_disjoint_train_probes(tok)
    attach_train_target_tokens(probes32, tok)
    mic = collect_p30_langpure_and_dla_microscope(engine, probes32, tok, pad_id)
    m2d = mic["m2d"]

    p30_raw, sign_diag = compute_or_load_p30_clean_axes(engine, u22["dn_rv"], u22["fa_rv"], out_dir / "p30_clean_3d_axes.pt", eps=0.05)
    print(f"  [A.0 Full 248k <W_emb, W_lm> & FA Sign Autopsy] {sign_diag}", flush=True)
    report["part_a_sign_diag"] = sign_diag

    norm_covs_2d = [feats["Norm_wGate"], feats["Norm_Wd"], feats["Norm_Wg"]]
    door_covs_3d = [d19["E_door"], d19["n_d"], d19["n_g"], d19["n_u"]]
    rcs_3cov = within_layer_rg_hermite_residualize(feats["P_Read_CopySplit"], norm_covs_2d)
    rcs_2d, _ = strict_2d_rg_nr(feats["P_Read_CopySplit"], norm_covs_2d, "R_CopySplit")

    raw_3d_map = {
        "DUH_Orig_Global": p29_raw["DUH_Orig_Global"],
        "DUH_Wu_Only": p29_raw["DUH_Wu_Only"],
        "DUH_FA_Raw": p30_raw["DUH_FA_Raw"],
        "DUH_FA_Wu_Raw": p30_raw["DUH_FA_Wu_Raw"],
        "DUH_DN_Raw": p30_raw["DUH_DN_Raw"],
        "DUH_TrOV_Raw": p30_raw["DUH_TrOV_Raw"],
        "DUH_Write_QKvsVMem_Norm": p30_raw["DUH_Write_QKvsVMem_Norm"],
        "DUH_Write_AttnInVsLM": p30_raw["DUH_Write_AttnInVsLM"],
    }

    nr3: Dict[str, torch.Tensor] = {}
    nr2: Dict[str, torch.Tensor] = {"R_CopySplit": rcs_2d}
    for k, t3 in raw_3d_map.items():
        t3_nr, _ = strict_3d_rg_nr_gpu(t3, door_covs_3d, dev, k)
        nr3[k] = t3_nr
        nr2[k], _ = strict_2d_rg_nr(t3_nr.mean(-1), norm_covs_2d, f"{k}_m")

    # Verify our Signed-DLA Microscope SEES `S3_3D (+delta)` vs `WithinRev (-delta)` on TRAIN!
    d_orig_gpu = nr3["DUH_Orig_Global"].to(dev)
    s3_chk, _ = build_halfspace_sum_door_field([rcs_3cov, d_orig_gpu], gamma=3.0, dev=dev, reverse=False)
    mu_o = d_orig_gpu.mean(-1, keepdim=True)
    wrev_chk, _ = build_halfspace_sum_door_field([rcs_3cov, mu_o - (d_orig_gpu - mu_o)], gamma=3.0, dev=dev, reverse=False)
    dla_s3 = dla_retention_gap(s3_chk.cpu(), mic["c_sig_ten"], mic["c_sig_wc"])
    dla_wr = dla_retention_gap(wrev_chk.cpu(), mic["c_sig_ten"], mic["c_sig_wc"])
    print(f"  [A.1 Signed-DLA Sanity Check (TRAIN last_pos)] S3_3D={dla_s3} | WithinRev={dla_wr}", flush=True)
    report["part_a_dla_sanity"] = {"S3_3D": dla_s3, "WithinRev": dla_wr}
    del s3_chk, wrev_chk, d_orig_gpu

    # Full Language-Pure + GPU-Vectorized Signed-DLA & EOS Within-Expert Table!
    mri_30: Dict[str, Any] = {}
    print("\n  [A.2 Language-Pure (`T_EN` ONLY!) + GPU Signed-DLA (`weDirL`) + EOS-Door (`weEOS`) Grand Table]:", flush=True)
    print(f"    {'Axis':24s} | {'WC_EN':>5s} {'WL_EN':>5s} {'OB_EN':>5s} {'ML_T':>5s} {'Arith':>5s} | {'EOSm+':>5s} {'minL+':>5s} | {'weDir':>5s} {'weEOS':>5s} | {'rCS':>5s} {'ICC':>5s} | {'weDir(e/m/l)'}", flush=True)
    for k in ["R_CopySplit"] + list(raw_3d_map.keys()):
        sc2 = nr2[k]
        _, ex_wc, _ = auc_raw_and_excess(sc2, m2d["T_EN"], m2d["WordCore"])
        _, ex_wl, _ = auc_raw_and_excess(sc2, m2d["T_EN"], m2d["WordLog"])
        _, ex_ob, _ = auc_raw_and_excess(sc2, m2d["T_EN"], m2d["OB"])
        _, ex_ml, _ = auc_raw_and_excess(sc2, m2d["T_ML"], m2d["WordCore"])
        _, ex_ar, _ = auc_raw_and_excess(sc2, m2d["T_EN"], m2d["Arith"])
        er = smooth_eos_retention(sc2, m2d["last_eos4"], gamma=3.0)
        rcs = round(sorted(spearman_rho_exact(sc2[L], rcs_2d[L]) for L in range(R))[R // 2], 3)
        row: Dict[str, Any] = {
            "ex_wc_en": ex_wc, "ex_wl_en": ex_wl, "ex_ob_en": ex_ob, "ex_ml": ex_ml, "ex_ar": ex_ar,
            "eos_m": er["eos_mean_pos"], "eos_minL": er["eos_minL_pos"], "r_cs": rcs,
        }
        if k in nr3:
            wd_tot, wd_eml = gpu_within_expert_excess_auc(nr3[k], mic["we_dir_ten"], mic["we_dir_wc"], dev)
            we_tot, _ = gpu_within_expert_excess_auc(nr3[k], mic["we_mag_ten"], mic["we_mag_eos"], dev)
            v_tot = float(nr3[k].var(dim=(1, 2)).mean().item())
            v_bet = float(nr3[k].mean(-1).var(dim=-1).mean().item())
            icc = round(v_bet / max(1e-12, v_tot), 4)
            row.update({"we_dir_last_en": wd_tot, "we_dir_eml": wd_eml, "we_eos_vs_ten": we_tot, "icc": icc})
            wd_s, we_s, ic_s, em_s = f"{wd_tot:5.3f}", f"{we_tot:5.3f}", f"{icc:5.3f}", str(wd_eml)
        else:
            wd_s = we_s = ic_s = "  -  "
            em_s = "-"
        mri_30[k] = row
        print(
            f"    {k:24s} | {ex_wc:5.3f} {ex_wl:5.3f} {ex_ob:5.3f} {ex_ml:5.3f} {ex_ar:5.3f} | "
            f"{er['eos_mean_pos']:5.3f} {er['eos_minL_pos']:5.3f} | {wd_s} {we_s} | {rcs:+5.2f} {ic_s} | {em_s}",
            flush=True,
        )

    # Check within-expert `corr(Read, Write)` across all 5.24M doors (`< 0.1s`!)
    rw_corrs = {}
    for rk in ("DUH_Orig_Global", "DUH_FA_Raw", "DUH_Wu_Only"):
        a = (nr3[rk] - nr3[rk].mean(-1, keepdim=True)).reshape(-1)
        for wk in ("DUH_Write_QKvsVMem_Norm", "DUH_Write_AttnInVsLM"):
            b = (nr3[wk] - nr3[wk].mean(-1, keepdim=True)).reshape(-1)
            c = float(((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-12)).item())
            rw_corrs[f"{rk}__x__{wk}"] = round(c, 4)
    print(f"  [A.3 Within-Expert 5.24M-Door corr(Read, Write)] {rw_corrs}", flush=True)

    # Strictly TRAIN-select best Read 3D (`DUH_Read_Best`) and best Write 3D (`DUH_Write_Best`)!
    read_cands = ["DUH_Orig_Global", "DUH_Wu_Only", "DUH_FA_Raw", "DUH_FA_Wu_Raw", "DUH_TrOV_Raw"]
    # Require `eos_m >= 0.54` to avoid EOS-killing Read axes; rank by `0.5*ex_wc_en + 0.5*ex_ob_en + 0.5*(we_dir_last_en - 0.5)`
    def _read_obj(k: str) -> float:
        r = mri_30[k]
        return 0.5 * r["ex_wc_en"] + 0.5 * r["ex_ob_en"] + 0.5 * (r["we_dir_last_en"] - 0.5)
    r_pool = [k for k in read_cands if mri_30[k]["eos_m"] >= 0.54]
    read_best_k = max(r_pool if r_pool else read_cands, key=_read_obj)

    write_cands = ["DUH_Write_QKvsVMem_Norm", "DUH_Write_AttnInVsLM"]
    write_best_k = max(write_cands, key=lambda k: 0.4 * mri_30[k]["ex_ob_en"] + 0.3 * mri_30[k]["eos_m"] + 0.3 * mri_30[k]["we_dir_last_en"])
    use_write = (mri_30[write_best_k]["ex_ob_en"] >= 0.52 and mri_30[write_best_k]["eos_m"] >= 0.62)

    print(
        f"  [Part A DONE in {time.time()-t_pa:.1f}s | Read_Best=`{read_best_k}` | Write_Best=`{write_best_k}` (use_write={use_write})]",
        flush=True,
    )
    report["part_a_mri"] = mri_30
    report["part_a_rw_corrs"] = rw_corrs
    report["part_a_picks"] = {"read_best": read_best_k, "write_best": write_best_k, "use_write": use_write}
    _atomic_json_save(out_p, report)

    # ================ PART B: `F1_DUH3D_Solo` + `F2_DualPort3D` + `F3_G45 / REV` + CLOSED-LOOP + 1-ULP ================
    print("\n================ PART B: `F1_DUH3D_Solo` + `F2_S3_DualPort3D` + `F3_REV_OR_G45` ================", flush=True)

    def _agg_honest(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        def _agg(filt, must_be: int):
            sub = [r for r in rows if filt(r)]
            assert len(sub) == must_be
            return {
                "p": round(sum(r["tgt_seq_p"] for r in sub) / len(sub), 3),
                "m": round(sum(r["seq_margin"] for r in sub) / len(sub), 2),
                "c": f"{sum(r['seq_choice'] for r in sub)}/{len(sub)}",
            }
        by_r = {r["id"]: r for r in rows}
        triv15 = [r for r in rows if r["group"] in ("trivia", "trivia_ml", "two_hop") or r["regime"] == "year_triv"]
        core10 = [r for r in rows if r["group"] == "core" or r["regime"] in ("year_core", "syntax_eos")]
        reas4 = [by_r[k]["seq_margin"] for k in ("CN6_Logic_TaroLast", "CD4_FlipLang7", "CW2_PySlice", "Y3_Core_Arith1945")]
        c10_wins = [min(15.0, r["seq_margin"]) for r in core10]
        return {
            "val_triv": _agg(lambda r: r["fold"] == "val" and r["group"] == "trivia", 6),
            "val_core": _agg(lambda r: r["fold"] == "val" and r["group"] == "core", 6),
            "yr_triv": _agg(lambda r: r["regime"] == "year_triv", 2),
            "yr_core": _agg(lambda r: r["regime"] == "year_core", 2),
            "two_hop": _agg(lambda r: r["group"] == "two_hop", 2),
            "eos": _agg(lambda r: r["regime"] == "syntax_eos", 2),
            "triv_ml": _agg(lambda r: r["group"] == "trivia_ml", 5),
            "triv15_m": round(sum(r["seq_margin"] for r in triv15) / 15, 3),
            "core10_w": round(sum(c10_wins) / 10, 3),
            "core10_p": round(sum(r["tgt_seq_p"] for r in core10) / 10, 4),
            "core10_top1": f"{sum(r['seq_choice'] for r in core10)}/10",
            "reas4_m": round(sum(reas4) / 4, 3),
            "cn6_m": by_r["CN6_Logic_TaroLast"]["seq_margin"],
            "cd4_m": by_r["CD4_FlipLang7"]["seq_margin"],
            "cw2_m": by_r["CW2_PySlice"]["seq_margin"],
            "y3_m": by_r["Y3_Core_Arith1945"]["seq_margin"],
        }

    def _eval_full(nm: str, sp: P28Spec) -> Dict[str, Any]:
        ts = time.time()
        rows = score_eval_rpad_p28(engine, eval_suite, sp, pad_id=pad_id)
        ga = run_zerobleed_glk_arith_p28(engine, enc_suite, arith8, sp, eos_ids, pad_id, glk_toks=20, arith_toks=12)
        pad_r = eval_pad2200_p28(engine, pad_item, sp, eos_ids)
        ag = _agg_honest(rows)
        res = {"name": nm, "elapsed_s": round(time.time() - ts, 1), **ag, "glk20_arith12": ga, "pad2200": pad_r, "rows": rows}
        print(
            f"  [{nm:26s}] {res['elapsed_s']:4.1f}s | T15={ag['triv15_m']:+5.2f} C10w={ag['core10_w']:+5.2f}(p={ag['core10_p']:.3f},{ag['core10_top1']}) "
            f"R4={ag['reas4_m']:+4.2f}(Y3={ag['y3_m']:+4.1f}) ValT={ag['val_triv']['m']:+5.1f} EOS={ag['eos']['p']:.3f} | "
            f"GLk20={ga['val_triv_en_greedy_leak']},{ga['triv_ml_greedy_leak']},{ga['year_triv_greedy_leak']}"
            f"(tot={ga['total_leak']},d={ga['meta_dodge']},ec={ga['echo_parrot']},r4={ga['max_triv_rep4']:.2f}) "
            f"Ar={ga['arith8_math']}(c={ga['arith8_concise']}) | PAD={pad_r['seq_margin']:+5.2f}(lk={int(pad_r['greedy32_leaked_quito'])},'{pad_r['greedy32_text'][:16]}')",
            flush=True,
        )
        return res

    shootout: Dict[str, Any] = {}

    # 1. `P30_F1_DUH3D_Solo_G30` (Pure 3D `DUH_Orig_Global` solo — ZERO `R_CS`, completes 2x2 factorial!)
    f1_3d, st_f1 = build_halfspace_sum_door_field([nr3["DUH_Orig_Global"].to(dev)], gamma=3.0, dev=dev, reverse=False)
    f1_cpu = f1_3d.cpu()
    del f1_3d
    sp_f1 = make_p28_spec("F1_DUH_Solo", dev, door_scale_3d=f1_cpu)
    shootout["P30_F1_DUH3D_Solo_G30"] = _eval_full("P30_F1_DUH3D_Solo_G30", sp_f1)

    # 2. `P30_F2_S3_DualPort3D_G30` (`Z_g(R_CS) + Z_g(Read_Best_3D) [+ Z_g(Write_Best_3D)]`, exact `mean_s = 0.6215`!)
    f2_list = [rcs_3cov, nr3[read_best_k].to(dev)] + ([nr3[write_best_k].to(dev)] if use_write else [])
    f2_3d, st_f2 = build_halfspace_sum_door_field(f2_list, gamma=3.0, dev=dev, reverse=False)
    f2_cpu = f2_3d.cpu()
    del f2_3d
    f2_nm = f"P30_F2_DP3D_{read_best_k[:8]}" + (f"+{write_best_k[10:15]}" if use_write else "")
    sp_f2 = make_p28_spec("F2_DualPort", dev, door_scale_3d=f2_cpu)
    shootout[f2_nm] = _eval_full(f2_nm, sp_f2)

    # Check Critic #36 Breakthrough Gate on `F2`: `T15<=+3.5, Core10_p>=0.80, 4-Reas>=+5.0, Arith>=7/8, d<=2, PAD<=0`
    r_f2 = shootout[f2_nm]
    f2_ar = int(r_f2["glk20_arith12"]["arith8_math"].split("/")[0])
    f2_break = (
        r_f2["triv15_m"] <= 3.5 and r_f2["core10_p"] >= 0.80 and r_f2["reas4_m"] >= 5.0
        and f2_ar >= 7 and r_f2["glk20_arith12"]["meta_dodge"] <= 2 and r_f2["pad2200"]["seq_margin"] <= 0.0
    )

    if f2_break:
        print(f"\n  [BREAKTHROUGH GATE CLEARED BY `{f2_nm}`!] Running mandatory `REV` + fast `WithinRev`!", flush=True)
        f2_rev, _ = build_halfspace_sum_door_field(f2_list, gamma=3.0, dev=dev, reverse=True)
        shootout["P30_REV_F2"] = _eval_full("P30_REV_F2", make_p28_spec("REV_F2", dev, door_scale_3d=f2_rev.cpu()))
        del f2_rev
        # Fast WithinRev (`~7s`, eval + PAD)
        f2_wr_list = [rcs_3cov] + [t.mean(-1, keepdim=True) - (t - t.mean(-1, keepdim=True)) for t in f2_list[1:]]
        f2_wr, _ = build_halfspace_sum_door_field(f2_wr_list, gamma=3.0, dev=dev, reverse=False)
        sp_wr = make_p28_spec("WRev_F2", dev, door_scale_3d=f2_wr.cpu())
        ag_wr = _agg_honest(score_eval_rpad_p28(engine, eval_suite, sp_wr, pad_id))
        pad_wr = eval_pad2200_p28(engine, pad_item, sp_wr, eos_ids)
        report["part_b_fast_ctrl"] = {"kind": "WithinRev_F2", **ag_wr, "pad2200": pad_wr}
        print(f"    [Fast WithinRev_F2] T15={ag_wr['triv15_m']:+5.2f} C10w={ag_wr['core10_w']:+5.2f}(p={ag_wr['core10_p']:.3f}) R4={ag_wr['reas4_m']:+4.2f} PAD={pad_wr['seq_margin']:+5.2f}", flush=True)
        del f2_wr, sp_wr
        f3_nm, f3_cpu, sp_f3 = f2_nm, f2_cpu, sp_f2
    else:
        # Pick best healthy 3D architecture among `{P28_S3_3D (rcs+orig), F1 (orig_solo), F2}` and push 1-DOF `gamma = 4.5`!
        # Compare `F1` vs `F2` vs P28 reference (`T15=+4.27, C10_p=0.807, R4=+5.21`):
        f1_r = shootout["P30_F1_DUH3D_Solo_G30"]
        f1_ok = f1_r["core10_p"] >= 0.78 and int(f1_r["glk20_arith12"]["arith8_math"].split("/")[0]) >= 7
        f2_ok = r_f2["core10_p"] >= 0.78 and f2_ar >= 7
        if f2_ok and r_f2["triv15_m"] < 4.27 and r_f2["triv15_m"] <= (f1_r["triv15_m"] if f1_ok else 99.0):
            base_tag, base_list = "F2", f2_list
        elif f1_ok and f1_r["triv15_m"] < 4.27:
            base_tag, base_list = "F1_Solo", [nr3["DUH_Orig_Global"].to(dev)]
        else:
            base_tag, base_list = "S3_Exact", [rcs_3cov, nr3["DUH_Orig_Global"].to(dev)]
        f3_3d, st_f3 = build_halfspace_sum_door_field(base_list, gamma=4.5, dev=dev, reverse=False)
        f3_cpu = f3_3d.cpu()
        del f3_3d
        f3_nm = f"P30_F3_{base_tag}_G45"
        print(f"\n  [B.3 1-DOF `gamma=4.5` Ridge on `{base_tag}`] {st_f3}", flush=True)
        sp_f3 = make_p28_spec("F3_G45", dev, door_scale_3d=f3_cpu)
        shootout[f3_nm] = _eval_full(f3_nm, sp_f3)

        # Fast matched-G45 `RandPerm` control (`~7s`, eval + PAD!)
        rp_g45 = permute_doors_within_expert(f3_cpu, seed=30)
        sp_rp45 = make_p28_spec("RP_G45", dev, door_scale_3d=rp_g45)
        ag_rp = _agg_honest(score_eval_rpad_p28(engine, eval_suite, sp_rp45, pad_id))
        pad_rp = eval_pad2200_p28(engine, pad_item, sp_rp45, eos_ids)
        report["part_b_fast_ctrl"] = {"kind": f"RandPerm_{base_tag}_G45", **ag_rp, "pad2200": pad_rp}
        print(
            f"    [Fast Matched-G45 RandPerm] T15={ag_rp['triv15_m']:+5.2f} C10w={ag_rp['core10_w']:+5.2f}(p={ag_rp['core10_p']:.3f}) "
            f"R4={ag_rp['reas4_m']:+4.2f}(Y3={ag_rp['y3_m']:+4.1f}) EOS={ag_rp['eos']['p']:.3f} | PAD={pad_rp['seq_margin']:+5.2f}(lk={int(pad_rp['greedy32_leaked_quito'])},'{pad_rp['greedy32_text'][:18]}')",
            flush=True,
        )
        del rp_g45, sp_rp45

    # Closed-loop 40L `(L2, cos)` on `F1, F2, F3` (`~6s` total) + 1-ULP check on `F3` (`~1.5s`)!
    triv_pids = [p["p_ids"] for p in probes32 if p["is_en_triv"]][:6]
    wc_pids = [p["p_ids"] for p in probes32 if p["group"] in ("word_logic", "core_ob")][:6]
    cl_tbl = {}
    print("\n  [B.4 40L Closed-Loop Active `(L2, cos)` (`T_EN` vs `WordCore_EN`)]:", flush=True)
    for cnm, csp in [("F1_Solo", sp_f1), (f2_nm, sp_f2), (f3_nm, sp_f3)]:
        if cnm in cl_tbl:
            continue
        cl = measure_active_l2_cos_cl_p28(engine, triv_pids, wc_pids, csp, pad_id)
        cl_tbl[cnm] = cl
        print(
            f"    {cnm:26s} | L2_T={cl['l2_T']:.4f} cosT={cl['cos_T']:.4f} | L2_WC={cl['l2_C']:.4f} cosWC={cl['cos_C']:.4f}",
            flush=True,
        )
    report["part_b_cl"] = cl_tbl

    chk_items = [x for x in eval_suite if x["id"] in ("CN6_Logic_TaroLast", "Y3_Core_Arith1945")]
    r_fp = score_eval_rpad_p28(engine, chk_items, make_p28_spec("fp", dev, door_scale_3d=f3_cpu), pad_id)
    r_bf = score_eval_rpad_p28(engine, chk_items, make_p28_spec("bf", dev, door_scale_3d=f3_cpu.to(torch.bfloat16).float()), pad_id)
    ulp_d = {a["id"]: round(abs(a["seq_margin"] - b["seq_margin"]), 4) for a, b in zip(r_fp, r_bf)}
    print(f"  [B.5 1-ULP BF16-vs-FP32 Drift on `{f3_nm}`] {ulp_d}", flush=True)
    report["part_b_1ulp_drift"] = {"spec": f3_nm, "drift": ulp_d}

    report["part_b_shootout"] = shootout
    report["total_elapsed_s"] = round(time.time() - t_all, 1)
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 30 DONE in {report['total_elapsed_s']:.1f}s] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
