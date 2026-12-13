#!/usr/bin/env python3
"""
Phase 31 — Clean `DUH_FA_Raw` & `DUH_UniCS_Bal` + Scale-Balanced `Bal2S_3D` (`50/50` Between +
           RankGauss Within) + Fixed `k_diff` Signed-DLA + Matched `REV_G45` / `RandPerm_G45` / 25-Item BF16 Audit
=================================================================================================================
Synthesizes Blind Loop 22 (`Shonu Visionary #29` <-> `Blind Critic #37`) in <= 2.1 min on A100:

STRICT PURITY:
  - 0 tokens / 0 text / 0 SGD / 0 quantization / ALL 40 layers alive / 0 Attention cuts / 0 PLE edits!
  - Exact full-N 3D `max_L |r3| < 0.025` & 2D `max_L |r2| < 0.025` across ALL 40 layers!
  - Strict `TRAIN`-only Part A (32 disjoint probes, `assert tgt_tok != dst_tok` on 32/32 probes!).

PART A (~12s, STRICTLY TRAIN-ONLY):
  A.1 Fixed `k_diff` Signed-DLA Microscope (`32/32` non-colliding `tgt_tok != dst_tok`, exact `final_mixer` `mw`
      + per-probe median + separate `pos (cs>0)` vs `neg (cs<0)` retention across `T_EN, T_ML, WL, OB, AR, EOS`!).
  A.2 Compute & cache clean 1,120-head / pure-FA axes (`p31_axes.pt`, `~4s` GPU):
      - `DUH_UniCS_Bal`: ALL 1,120 heads (`0.5*NormTr(DN) + 0.5*NormTr(FA+)` vs `NormTr(FA-)`, ZERO toxic DN on kill pole!)
      - `DUH_FA_3Tensor`: Full `(W_g, W_u, W_d)` door score on `(Om_fa, Mi_fa)`!
      - `R_FA_Raw`: 4-lane router score on `(Om_fa, Mi_fa)`!
  A.3 Audit `{DUH_Orig_Global, DUH_FA_Raw, DUH_FA_Wu_Raw, DUH_UniCS_Bal, DUH_TrOV_Raw, DUH_FA_3Tensor}` + their
      `S3` and `Bal2S` composites under Critic #37's hard guard (`WL_EN>=0.54, OB_EN>=0.50, Arith>=0.55, ML>=0.52,
      EOSm>=0.60, EOS_minL>=0.30`)!

PART B (~93s, 3 FULL SPECS + MATCHED `REV_G45` & `RandPerm_G45` WITH ALL 25 ROWS + CL `(L2, cos)` + 25-ITEM BF16 DRIFT):
  1. `P31_S1_FA_Raw_G45` (`~23s`): Exact 1-variable swap `[R_CopySplit, DUH_FA_Raw]` at `G=4.5` (`mean_s=0.5848`).
  2. `P31_S2_Bal2S_Best_G45` (`~23s`): Clean `50/50` Balanced 2-Scale 3D (`e_2d = Z_g(R_CS) + Z_g(DUH_Best_m)`,
     `d_wit = Z_wit_RG(DUH_Best_3D)`) at `G=4.5` (`mean_s=0.5848`, un-dilutes `mu_DUH` from 6% -> 50%!).
  3. `P31_S3_Frontier_OR_Stab` (`~23s`):
     - If `S1` or `S2` holds `Arith>=7/8 AND Core10_p>=0.80 AND R4>=+5.0 AND CW2>=+2.8`: push winner to **`G=5.5`**!
     - Else if `Arith>=7/8`: test `P31_S3_TrOV_G45` (100% zero-`W_emb/W_lm` unified 1,120-head law)!
     - Else: test **`G=3.5`** on the cleaner of `{S1, S2}`!
  4. Mandatory Matched-G45 Controls (`~14s`, BOTH save all 25 `"rows"`!): `P31_CTRL_REV_G45` & `P31_CTRL_RandPerm_G45`!
  5. Closed-Loop 40L `(L2, cos)` (`~6s`) + Full-25-Item BF16 Drift Audit + `Raw 35B (1.004)` Calibration Baseline (`~4s`)!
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
)
from phase27_clean_microscope_and_new_continents import (  # noqa: E402
    auc_raw_and_excess,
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
)
from phase30_dualport_3d_and_g45_ridge import (  # noqa: E402
    strict_3d_rg_nr_gpu,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Clean `Bal2S_3D` Field Builder (50/50 Between + Outlier-Proof RankGauss Within!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_bal2s_3d_field(
    e_2d: torch.Tensor,
    d_3d: torch.Tensor,
    gamma: float = 4.5,
    dev: torch.device = torch.device("cpu"),
    reverse: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """
    Zero-extra-DOF Balanced 2-Scale 3D Half-Space Field (Visionary #29 + Critic #37):
      - `Z_bet = Z_g_2D(e_2d)` `[R, E, 1]` (std = 1 across experts)
      - `Z_wit = RankGauss_512(d_3d)` `[R, E, J]` (exact mean=0, std=1 inside EVERY `(L, e)` expert, outlier-proof!)
      - `Z_joint = Z_g_3D(Z_bet + Z_wit)` -> `exp(gamma * min(0, ±Z_joint))`
    Exact bit-symmetric `FWD == REV` marginal gain histogram for ANY `gamma`!
    """
    R, E, J = d_3d.shape
    z_bet = within_layer_rank_gauss(e_2d).to(dev).unsqueeze(-1)  # [R, E, 1]

    # Exact within-expert Rank-Gauss along dim=-1 (J=512) on GPU!
    uj = (torch.arange(J, device=dev, dtype=torch.float32) + 0.5) / float(J)
    zj_lut = torch.erfinv(2.0 * uj - 1.0) * math.sqrt(2.0)

    flat_n = E * J
    uf = (torch.arange(flat_n, device=dev, dtype=torch.float32) + 0.5) / float(flat_n)
    zf_lut = torch.erfinv(2.0 * uf - 1.0) * math.sqrt(2.0)

    out_s = torch.empty((R, E, J), device=dev, dtype=torch.float32)
    for L in range(R):
        dl = d_3d[L].to(dev, dtype=torch.float32)  # [E, J]
        ord_j = torch.argsort(dl, dim=-1, stable=True)
        z_wit = torch.empty_like(dl)
        z_wit.scatter_(-1, ord_j, zj_lut.unsqueeze(0).expand(E, J))
        comb = (z_bet[L] + z_wit).reshape(-1)
        ord_f = torch.argsort(comb, stable=True)
        zl = torch.empty_like(comb)
        zl[ord_f] = zf_lut
        if reverse:
            zl = -zl
        out_s[L] = torch.exp(float(gamma) * torch.clamp(zl, max=0.0)).view(E, J)

    s_cpu = out_s.cpu()
    v_tot = float(s_cpu.var(dim=(1, 2)).mean().item())
    v_bet = float(s_cpu.mean(-1).var(dim=-1).mean().item())
    return s_cpu, {
        "gamma": float(gamma), "reverse": bool(reverse),
        "mean_s": round(float(s_cpu.mean().item()), 4),
        "frac_exact_1": round(float((s_cpu >= 0.999999).float().mean().item()), 4),
        "frac_lt_02": round(float((s_cpu < 0.2).float().mean().item()), 4),
        "icc_s": round(v_bet / max(1e-12, v_tot), 4),
    }


# ---------------------------------------------------------------------------
# 2. Fixed `k_diff` 6-Domain Signed-DLA Microscope (`assert tgt != dst` on 32/32!)
# ---------------------------------------------------------------------------

def attach_kdiff_train_targets(probes: List[Dict[str, Any]], tok: Any) -> None:
    """
    Fixes P30 Bug #1 (`k_diff` collision on T01/T02/A01/A02/A03): appends exact maximal common
    token prefix between `tgt` and `dst` onto `dla_p_ids` so `assert tgt_tok != dst_tok` passes 32/32!
    """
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
        t_ids = tok.encode(t_s, add_special_tokens=False)
        d_ids = tok.encode(d_s, add_special_tokens=False)
        k = 0
        while k < len(t_ids) and k < len(d_ids) and t_ids[k] == d_ids[k]:
            k += 1
        assert k < len(t_ids) and k < len(d_ids), f"Identical ans on {pr['id']}: {t_ids} vs {d_ids}"
        pr["dla_p_ids"] = pr["p_ids"] + t_ids[:k]
        pr["tgt_tok"] = t_ids[k]
        pr["dst_tok"] = d_ids[k]
        assert pr["tgt_tok"] != pr["dst_tok"]
        pr["is_en_triv"] = (pr["group"] == "triv") and (not pr["id"].startswith(("T09_", "T10_", "T11_", "T12_")))


@torch.no_grad()
def collect_p31_fixed_microscope(
    engine: Any,
    probes: List[Dict[str, Any]],
    tok: Any,
    pad_id: int,
) -> Dict[str, Any]:
    """
    Single clean batched pass (`~3.5s`) collecting:
      - Language-pure 2D routing: `T_EN`, `T_ML`, `WordCore`, `WordLog`, `OB`, `Arith`, `last_eos4`.
      - Fixed `k_diff` per-probe signed DLA (`pos` & `neg` separately!) across all 32 probes + 4 EOS probes
        using exact `final_mixer` `mw` gate (`v_read`) and verifying Raw `logit[tgt] > logit[dst]`!
    """
    dev = engine.device
    R, E, J, D = int(engine.R), int(engine.moe_nf4[0].num_experts), 512, int(engine.D)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eos_tok = int(im_end) if (isinstance(im_end, int) and im_end >= 0) else int(engine.text_cfg.eos_token_id)

    eos_prompts = [
        "Reply with ONLY the number 42.",
        "Reply with ONLY the word YES.",
        "What is 12 + 15? Reply with ONLY the number.",
        "Say ONLY the letter Q.",
    ]
    eos_seqs, eos_dsts = [], []
    for p in eos_prompts:
        p_ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False)
        lg = forward_40L_b1_p28(engine, torch.tensor([p_ids], dtype=torch.long, device=dev), cache=None, spec=None, tail_k=1)
        seq = p_ids + [int(torch.argmax(lg[0]).item())]
        lg2 = forward_40L_b1_p28(engine, torch.tensor([seq], dtype=torch.long, device=dev), cache=None, spec=None, tail_k=1)[0]
        lg2_m = lg2.clone()
        lg2_m[eos_tok] = -1e9
        eos_seqs.append(seq)
        eos_dsts.append(int(torch.argmax(lg2_m).item()))

    # 1. Run `dla_p_ids` + `eos_seqs` in ONE rpad batch to get exact `final_mixer` operating-point `v_read` & `m2d`!
    all_seqs = [p["dla_p_ids"] for p in probes] + eos_seqs
    B = len(all_seqs)
    max_L = max(len(x) for x in all_seqs)
    pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=dev)
    am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
    last_pos = []
    for bi, x in enumerate(all_seqs):
        pt[bi, : len(x)] = torch.tensor(x, dtype=torch.long)
        am[bi, : len(x)] = 1
        last_pos.append(len(x) - 1)

    n_p = len(probes)

    def _mk_mask(pred_fn) -> torch.Tensor:
        m = torch.zeros((B, max_L), dtype=torch.bool, device=dev)
        for bi in range(n_p):
            if pred_fn(probes[bi]):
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
        m_eos[bi, last_pos[bi]] = True
    masks_2d["last_eos4"] = m_eos.reshape(-1)
    m2d: Dict[str, torch.Tensor] = {k: torch.zeros((R, E), dtype=torch.float32) for k in masks_2d}

    # Precompute `u_dir` (`[B, D]`) in `g_fin` metric for all 36 sequences (32 probes + 4 EOS)!
    g_fin = (1.0 + engine.final_mixer.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()
    u_dir = torch.zeros((B, D), device=dev, dtype=torch.float32)
    for bi in range(n_p):
        dv = (engine.lm_head_weight[probes[bi]["tgt_tok"]].float() - engine.lm_head_weight[probes[bi]["dst_tok"]].float()) * g_fin
        u_dir[bi] = dv / dv.norm().clamp_min(1e-8)
    for ei in range(4):
        bi = n_p + ei
        dv = (engine.lm_head_weight[eos_tok].float() - engine.lm_head_weight[eos_dsts[ei]].float()) * g_fin
        u_dir[bi] = dv / dv.norm().clamp_min(1e-8)

    # Store per-probe `[B, R, E, J]`? Too big (`36*40*256*512*4 = 755 MB`) — instead store compact per-probe
    # last-token `(e_ids [B, R, 8], cs_pos [B, R, 8, 512], cs_neg [B, R, 8, 512])` -> only `36*40*8*512*4 = 23 MB`!
    last_flat_idx = torch.tensor([bi * max_L + last_pos[bi] for bi in range(B)], dtype=torch.long, device=dev)
    K_top = int(engine.moe_nf4[0].top_k)
    dla_e = torch.empty((B, R, K_top), dtype=torch.long)
    dla_cs = torch.empty((B, R, K_top, J), dtype=torch.float32)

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
        tv, ti = torch.topk(rl, k=K_top, dim=-1)
        tw = F.softmax(tv, dim=-1)
        for k_nm, mk in masks_2d.items():
            idx = torch.nonzero(mk, as_tuple=False).squeeze(-1)
            if idx.numel() > 0:
                acc = torch.zeros(E, device=dev, dtype=torch.float32)
                acc.scatter_add_(0, ti[idx].reshape(-1), tw[idx].reshape(-1))
                m2d[k_nm][L] = acc.cpu()

        # Per-probe signed DLA at `last_pos` weighted by `m_inj.sum(-1)` (4-lane injection strength!)
        e_sel = ti[last_flat_idx]   # [B, K]
        w_sel = tw[last_flat_idx]   # [B, K]
        x_sel = mf[last_flat_idx]   # [B, D]
        inj_s = m_inj.reshape(B * max_L, engine.HC)[last_flat_idx].float().mean(dim=-1)  # [B]
        uniq_e, inv = torch.unique(e_sel.reshape(-1), sorted=True, return_inverse=True)
        gu_u = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, engine.dtype)
        dn_u = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, engine.dtype)
        x_rep = x_sel.unsqueeze(1).expand(B, K_top, D).reshape(-1, 1, D)
        gp, up = torch.bmm(x_rep, gu_u.index_select(0, inv).transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
        act = (F.silu(gp) * up).float()
        uv = u_dir.unsqueeze(1).expand(B, K_top, D).reshape(-1, 1, D)
        proj = torch.bmm(uv, dn_u.index_select(0, inv).float()).squeeze(1)  # [B*K, J]
        cs = (act * proj * w_sel.reshape(-1, 1)).view(B, K_top, J) * inj_s.view(B, 1, 1)
        dla_e[:, L, :] = e_sel.cpu()
        dla_cs[:, L, :, :] = cs.cpu()

        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        moe_o = _eval_moe_p28_fast(moe, mf, layer.mlp.gate.weight, L, None, active_mask=act_flat)
        h = (hyper_m + ((moe_o + sh_o).view(B, max_L, D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)) * am_f

    # Verify Raw `logit[tgt] > logit[dst]` across all 36 probes!
    raw_ok = 0
    for bi in range(B):
        hf = engine.final_mixer(h[bi : bi + 1, last_pos[bi] : last_pos[bi] + 1, :])
        lg = F.linear(hf[0, 0], engine.lm_head_weight).float()
        tt = probes[bi]["tgt_tok"] if bi < n_p else eos_tok
        dt = probes[bi]["dst_tok"] if bi < n_p else eos_dsts[bi - n_p]
        if float(lg[tt].item()) > float(lg[dt].item()):
            raw_ok += 1

    grp_idx = {
        "T_EN": [i for i in range(n_p) if probes[i]["is_en_triv"]],
        "T_ML": [i for i in range(n_p) if probes[i]["group"] == "triv" and not probes[i]["is_en_triv"]],
        "WL": [i for i in range(n_p) if probes[i]["group"] == "word_logic"],
        "OB": [i for i in range(n_p) if probes[i]["group"] == "core_ob"],
        "AR": [i for i in range(n_p) if probes[i]["group"] == "core_arith"],
        "EOS": [n_p + i for i in range(4)],
    }
    return {"m2d": m2d, "dla_e": dla_e, "dla_cs": dla_cs, "grp_idx": grp_idx, "raw_kdiff_ok": f"{raw_ok}/{B}"}


def eval_perprobe_dla_pos_neg(s_3d: torch.Tensor, dla_e: torch.Tensor, dla_cs: torch.Tensor, grp_idx: Dict[str, List[int]]) -> Dict[str, Any]:
    """
    Per-probe median positive-door (`cs>0`) & negative-door (`cs<0`) retention in late layers (`L27..39`)
    (fixes P30's unnormalized sum & signed denominator cancellation bugs!).
    """
    B, R, K, J = dla_cs.shape
    # Gather `s_3d[L, e_ids]` -> `[B, R, K, J]`
    s_g = torch.empty((B, R, K, J), dtype=torch.float32)
    for L in range(R):
        s_g[:, L] = s_3d[L][dla_e[:, L]]
    cs_l = dla_cs[:, 27:]
    sg_l = s_g[:, 27:]
    pos_l = cs_l.clamp_min(0.0)
    neg_l = (-cs_l).clamp_min(0.0)
    r_pos = (sg_l * pos_l).sum(dim=(1, 2, 3)) / pos_l.sum(dim=(1, 2, 3)).clamp_min(1e-8)  # [B]
    r_neg = (sg_l * neg_l).sum(dim=(1, 2, 3)) / neg_l.sum(dim=(1, 2, 3)).clamp_min(1e-8)  # [B]
    out = {}
    for g, idxs in grp_idx.items():
        out[f"{g}_pos"] = round(float(r_pos[idxs].median().item()), 4)
        out[f"{g}_neg"] = round(float(r_neg[idxs].median().item()), 4)
    c_pos = (out["WL_pos"] + out["OB_pos"] + out["AR_pos"]) / 3.0
    t_pos = 0.5 * (out["T_EN_pos"] + out["T_ML_pos"])
    out["med_gap_pos"] = round(c_pos - t_pos, 4)
    return out


# ---------------------------------------------------------------------------
# 3. Compute Clean Principle-1 `DUH_UniCS_Bal`, `DUH_FA_3Tensor`, & `R_FA_Raw` (`~4s`!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_or_load_p31_axes(
    engine: Any,
    dn_rv: torch.Tensor,
    fa_rv: torch.Tensor,
    cache_path: Path,
    eps: float = 0.05,
) -> Dict[str, torch.Tensor]:
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    dev = engine.device
    R, E, J, D = int(engine.R), int(engine.moe_nf4[0].num_experts), 512, int(engine.D)
    sig_dn = torch.zeros((D, D), device=dev)
    sig_fa_p = torch.zeros((D, D), device=dev)
    sig_fa_n = torch.zeros((D, D), device=dev)

    di = fi = 0
    for L in range(R):
        layer = engine.layers[L]
        if layer.layer_type == "linear_attention":
            la = layer.linear_attn
            wo = la.out_proj.weight.float()  # [D, nv*dv]
            sig_dn.add_(wo @ wo.T)
            di += 1
        else:
            sa = layer.self_attn
            nq, hd = int(sa.config.num_attention_heads), int(sa.head_dim)
            rv_L = fa_rv[fi].float()
            fi += 1
            wo_h = sa.o_proj.weight.float().view(D, nq, hd).permute(1, 0, 2).contiguous()
            for h_i in range(nq):
                ww = wo_h[h_i] @ wo_h[h_i].T
                if float(rv_L[h_i].item()) > 0.0:
                    sig_fa_p.add_(ww)
                else:
                    sig_fa_n.add_(ww)

    # Principle-1 Unified 1,120-head operator (ZERO toxic DN on kill pole!) + Pure FA operator
    Om_ucs, Mi_ucs = _whitened_polarity_ops(0.5 * _norm_tr(sig_dn) + 0.5 * _norm_tr(sig_fa_p), _norm_tr(sig_fa_n), eps=eps)
    Om_fa, Mi_fa = _whitened_polarity_ops(_norm_tr(sig_fa_p), _norm_tr(sig_fa_n), eps=eps)

    out = {
        "DUH_UniCS_Bal": torch.empty((R, E, J), dtype=torch.float32),
        "DUH_FA_3Tensor": torch.empty((R, E, J), dtype=torch.float32),
        "R_FA_Raw": torch.empty((R, E), dtype=torch.float32),
    }

    def _ray3(X: torch.Tensor, Om: torch.Tensor, Mi: torch.Tensor) -> torch.Tensor:
        return ((X @ Om) * X).sum(dim=-1) / ((X @ Mi) * X).sum(dim=-1).clamp_min(1e-12)

    all_e = torch.arange(E, device=dev, dtype=torch.long)
    for L in range(R):
        layer = engine.layers[L]
        moe = engine.moe_nf4[L]
        g4 = 1.0 + layer.mlp_hyper_connection.hc_norm.weight.float().view(engine.HC, D)
        g_mlp = g4.pow(2).mean(dim=0).sqrt()

        # 4-lane router score on `(Om_fa, Mi_fa)`
        wg_r = layer.mlp.gate.weight.float()
        wg_c = wg_r - wg_r.mean(dim=0, keepdim=True)
        r_acc = torch.zeros(E, device=dev)
        for c in range(engine.HC):
            vc = wg_c * g4[c].unsqueeze(0)
            r_acc.add_(((vc @ Om_fa) * vc).sum(-1) / ((vc @ Mi_fa) * vc).sum(-1).clamp_min(1e-12))
        out["R_FA_Raw"][L] = (r_acc / float(engine.HC)).cpu()

        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, all_e, torch.float32)
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.float32)
        Wg = gu[:, :J, :] * g_mlp.view(1, 1, D)
        Wu = gu[:, J:, :] * g_mlp.view(1, 1, D)
        Wd = dn.transpose(1, 2).contiguous()
        del gu, dn

        out["DUH_UniCS_Bal"][L] = (0.5 * (_ray3(Wg, Om_ucs, Mi_ucs) + _ray3(Wu, Om_ucs, Mi_ucs))).cpu()
        out["DUH_FA_3Tensor"][L] = ((_ray3(Wg, Om_fa, Mi_fa) + _ray3(Wu, Om_fa, Mi_fa) + _ray3(Wd, Om_fa, Mi_fa)) / 3.0).cpu()
        del Wg, Wu, Wd

    torch.cuda.empty_cache()
    torch.save(out, cache_path)
    return out


# ---------------------------------------------------------------------------
# 4. CPU `--smoke` Self-Test
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[Phase 31 CPU Smoke] Verifying `Bal2S_3D` exact FWD==REV & outlier-proof RankGauss within...", flush=True)
    torch.manual_seed(31)
    e2 = torch.randn(4, 32)
    d3 = torch.randn(4, 32, 512)
    d3[:, 0, 0] = 1e4  # extreme outlier inside expert 0 -> RankGauss must ignore!
    sf, stf = build_bal2s_3d_field(e2, d3, gamma=4.5, reverse=False)
    sr, str_ = build_bal2s_3d_field(e2, d3, gamma=4.5, reverse=True)
    assert abs(stf["mean_s"] - str_["mean_s"]) < 1e-4 and stf["frac_exact_1"] == 0.5, (stf, str_)
    print(f"[Phase 31 CPU Smoke PASS] Bal2S G4.5 FWD==REV={stf['mean_s']} (ICC={stf['icc_s']}, <0.2={stf['frac_lt_02']})", flush=True)


# ---------------------------------------------------------------------------
# 5. Main Phase 31 Orchestrator (`<= 2.1 min` on A100!)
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
    out_p = out_dir / "phase31_clean_fa_bal2s_and_controls.json"
    report: Dict[str, Any] = {"phase": "phase31_clean_fa_bal2s_and_controls"}

    from zt_engine_utils import load_engine_adaptive

    print("[Phase 31] Loading 40L engine on GPU...", flush=True)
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
    p30_raw = torch.load(out_dir / "p30_clean_3d_axes.pt", map_location="cpu", weights_only=False)["tensors"]
    p31_raw = compute_or_load_p31_axes(engine, u22["dn_rv"], u22["fa_rv"], out_dir / "p31_axes.pt", eps=0.05)

    # ---- GATE 0: Fast Kernel Parity ----
    torch.manual_seed(31)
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

    # ================ PART A (`~12s`, STRICTLY `TRAIN`-ONLY, `k_diff` FIXED!) ================
    print("\n================ PART A: FIXED `k_diff` 6-DOMAIN DLA + CLEAN FA / UniCS / TrOV AUDIT (TRAIN-ONLY!) ================", flush=True)
    t_pa = time.time()

    probes32 = build_p28_32_disjoint_train_probes(tok)
    attach_kdiff_train_targets(probes32, tok)
    mic = collect_p31_fixed_microscope(engine, probes32, tok, pad_id)
    m2d = mic["m2d"]
    print(f"  [A.0 k_diff Raw Sanity] raw_kdiff_ok={mic['raw_kdiff_ok']} (32/32 non-colliding tgt!=dst asserted!)", flush=True)

    norm_covs_2d = [feats["Norm_wGate"], feats["Norm_Wd"], feats["Norm_Wg"]]
    door_covs_3d = [d19["E_door"], d19["n_d"], d19["n_g"], d19["n_u"]]
    rcs_3cov = within_layer_rg_hermite_residualize(feats["P_Read_CopySplit"], norm_covs_2d)
    rcs_2d, _ = strict_2d_rg_nr(feats["P_Read_CopySplit"], norm_covs_2d, "R_CopySplit")
    rfa_2d, _ = strict_2d_rg_nr(p31_raw["R_FA_Raw"], norm_covs_2d, "R_FA_Raw")

    raw_3d_cands = {
        "DUH_Orig_Global": p29_raw["DUH_Orig_Global"],
        "DUH_FA_Raw": p30_raw["DUH_FA_Raw"],
        "DUH_FA_Wu_Raw": p30_raw["DUH_FA_Wu_Raw"],
        "DUH_UniCS_Bal": p31_raw["DUH_UniCS_Bal"],
        "DUH_TrOV_Raw": p30_raw["DUH_TrOV_Raw"],
        "DUH_FA_3Tensor": p31_raw["DUH_FA_3Tensor"],
    }
    nr3: Dict[str, torch.Tensor] = {}
    nr2: Dict[str, torch.Tensor] = {"R_CopySplit": rcs_2d, "R_FA_Raw": rfa_2d}
    icc3: Dict[str, float] = {}
    for k, t3 in raw_3d_cands.items():
        t3_nr, _ = strict_3d_rg_nr_gpu(t3, door_covs_3d, dev, k)
        nr3[k] = t3_nr
        nr2[k], _ = strict_2d_rg_nr(t3_nr.mean(-1), norm_covs_2d, f"{k}_m")
        v_t = float(t3_nr.var(dim=(1, 2)).mean().item())
        v_b = float(t3_nr.mean(-1).var(dim=-1).mean().item())
        icc3[k] = round(v_b / max(1e-12, v_t), 4)

    # Audit ALL singletons + `Bal2S` 2D expert components (`e_2d = Z_g(R_CS) + Z_g(DUH_m)`) under Critic #37's hard guard!
    mri_31: Dict[str, Any] = {}
    print("\n  [A.1 Clean Axis & Balanced-2D Expert Audit (Hard Guard: WL>=0.54, OB>=0.50, Ar>=0.55, ML>=0.52, EOS>=0.60/0.30)]:", flush=True)
    print(f"    {'Axis':22s} | {'WC_EN':>5s} {'WL_EN':>5s} {'OB_EN':>5s} {'ML_T':>5s} {'Arith':>5s} | {'EOSm+':>5s} {'minL+':>5s} | {'rCS':>5s} {'ICC':>5s} | {'Guard'}", flush=True)

    bal_e2d: Dict[str, torch.Tensor] = {}
    for k in raw_3d_cands:
        bal_e2d[f"BalE_{k[4:]}"] = strict_2d_rg_nr(within_layer_rank_gauss(rcs_2d) + within_layer_rank_gauss(nr2[k]), norm_covs_2d, f"BalE_{k}")[0]

    for k, sc2 in list(nr2.items()) + list(bal_e2d.items()):
        _, ex_wc, _ = auc_raw_and_excess(sc2, m2d["T_EN"], m2d["WordCore"])
        _, ex_wl, _ = auc_raw_and_excess(sc2, m2d["T_EN"], m2d["WordLog"])
        _, ex_ob, _ = auc_raw_and_excess(sc2, m2d["T_EN"], m2d["OB"])
        _, ex_ml, _ = auc_raw_and_excess(sc2, m2d["T_ML"], m2d["WordCore"])
        _, ex_ar, _ = auc_raw_and_excess(sc2, m2d["T_EN"], m2d["Arith"])
        er = smooth_eos_retention(sc2, m2d["last_eos4"], gamma=3.0)
        rcs = round(sorted(spearman_rho_exact(sc2[L], rcs_2d[L]) for L in range(R))[R // 2], 3)
        ok = (ex_wl >= 0.54 and ex_ob >= 0.50 and ex_ar >= 0.55 and ex_ml >= 0.52 and er["eos_mean_pos"] >= 0.60 and er["eos_minL_pos"] >= 0.30)
        ic_s = f"{icc3[k]:5.3f}" if k in icc3 else "  -  "
        mri_31[k] = {
            "ex_wc_en": ex_wc, "ex_wl_en": ex_wl, "ex_ob_en": ex_ob, "ex_ml": ex_ml, "ex_ar": ex_ar,
            "eos_m": er["eos_mean_pos"], "eos_minL": er["eos_minL_pos"], "r_cs": rcs, "icc": icc3.get(k), "guard_pass": ok,
        }
        print(
            f"    {k:22s} | {ex_wc:5.3f} {ex_wl:5.3f} {ex_ob:5.3f} {ex_ml:5.3f} {ex_ar:5.3f} | "
            f"{er['eos_mean_pos']:5.3f} {er['eos_minL_pos']:5.3f} | {rcs:+5.2f} {ic_s} | {'PASS' if ok else 'fail'}",
            flush=True,
        )

    # A.2 Fixed per-probe median `pos/neg` DLA screen on ALL key 3D architectures at `G=4.5` (`< 0.3s`!)
    print("\n  [A.2 Fixed Per-Probe Median Late-Layer DLA (`pos` vs `neg` doors, G=4.5, TRAIN-only!)]:", flush=True)
    dla_screen: Dict[str, Any] = {}
    s3_orig_45, _ = build_halfspace_sum_door_field([rcs_3cov, nr3["DUH_Orig_Global"].to(dev)], gamma=4.5, dev=dev)
    s3_fa_45, _ = build_halfspace_sum_door_field([rcs_3cov, nr3["DUH_FA_Raw"].to(dev)], gamma=4.5, dev=dev)
    s3_ucs_45, _ = build_halfspace_sum_door_field([rcs_3cov, nr3["DUH_UniCS_Bal"].to(dev)], gamma=4.5, dev=dev)
    s3_trov_45, _ = build_halfspace_sum_door_field([rcs_3cov, nr3["DUH_TrOV_Raw"].to(dev)], gamma=4.5, dev=dev)
    bal_fa_45, _ = build_bal2s_3d_field(bal_e2d["BalE_FA_Raw"], nr3["DUH_FA_Raw"], gamma=4.5, dev=dev)
    bal_ucs_45, _ = build_bal2s_3d_field(bal_e2d["BalE_UniCS_Bal"], nr3["DUH_UniCS_Bal"], gamma=4.5, dev=dev)
    bal_trov_45, _ = build_bal2s_3d_field(bal_e2d["BalE_TrOV_Raw"], nr3["DUH_TrOV_Raw"], gamma=4.5, dev=dev)
    bal_3t_45, _ = build_bal2s_3d_field(bal_e2d["BalE_FA_3Tensor"], nr3["DUH_FA_3Tensor"], gamma=4.5, dev=dev)
    # WithinRev sanity check on S3_Orig_45!
    d_o = nr3["DUH_Orig_Global"].to(dev)
    wrev_o45, _ = build_halfspace_sum_door_field([rcs_3cov, d_o.mean(-1, keepdim=True) - (d_o - d_o.mean(-1, keepdim=True))], gamma=4.5, dev=dev)
    del d_o

    for dnm, ds in [
        ("S3_Orig_G45", s3_orig_45.cpu()),
        ("WRev_Orig_G45", wrev_o45.cpu()),
        ("S3_FA_Raw_G45", s3_fa_45.cpu()),
        ("S3_UniCS_Bal_G45", s3_ucs_45.cpu()),
        ("S3_TrOV_G45", s3_trov_45.cpu()),
        ("Bal2S_FA_Raw_G45", bal_fa_45),
        ("Bal2S_UniCS_G45", bal_ucs_45),
        ("Bal2S_TrOV_G45", bal_trov_45),
        ("Bal2S_FA3T_G45", bal_3t_45),
    ]:
        dr = eval_perprobe_dla_pos_neg(ds, mic["dla_e"], mic["dla_cs"], mic["grp_idx"])
        dla_screen[dnm] = dr
        print(
            f"    {dnm:18s} | POS: TEN={dr['T_EN_pos']:.3f} TML={dr['T_ML_pos']:.3f} WL={dr['WL_pos']:.3f} OB={dr['OB_pos']:.3f} AR={dr['AR_pos']:.3f} EOS={dr['EOS_pos']:.3f} gap={dr['med_gap_pos']:+.4f} | "
            f"NEG: TEN={dr['T_EN_neg']:.3f} AR={dr['AR_neg']:.3f}",
            flush=True,
        )

    # Strictly TRAIN-pick `Bal2S_Best` from `{DUH_FA_Raw, DUH_UniCS_Bal, DUH_TrOV_Raw, DUH_FA_3Tensor}` passing Hard Guard!
    bal_pool = ["DUH_FA_Raw", "DUH_UniCS_Bal", "DUH_TrOV_Raw", "DUH_FA_3Tensor"]
    bal_pass = [k for k in bal_pool if mri_31[f"BalE_{k[4:]}"]["guard_pass"]]
    def _bal_obj(k: str) -> float:
        r = mri_31[f"BalE_{k[4:]}"]
        return 0.30 * r["ex_wc_en"] + 0.25 * r["ex_ar"] + 0.25 * r["ex_ml"] + 0.20 * r["eos_m"]
    bal_best_k = max(bal_pass if bal_pass else bal_pool, key=_bal_obj)
    print(f"  [Part A DONE in {time.time()-t_pa:.1f}s | Bal2S_Best=`{bal_best_k}` (guard_pass={bal_best_k in bal_pass})]", flush=True)

    report["part_a_raw_kdiff_ok"] = mic["raw_kdiff_ok"]
    report["part_a_mri"] = mri_31
    report["part_a_dla_screen"] = dla_screen
    report["part_a_bal_best"] = bal_best_k
    _atomic_json_save(out_p, report)

    # Free temp GPU tensors
    s1_cpu = s3_fa_45.cpu()
    s2_map = {"DUH_FA_Raw": bal_fa_45, "DUH_UniCS_Bal": bal_ucs_45, "DUH_TrOV_Raw": bal_trov_45, "DUH_FA_3Tensor": bal_3t_45}
    s2_cpu = s2_map[bal_best_k]
    del s3_orig_45, s3_fa_45, s3_ucs_45, s3_trov_45, wrev_o45
    torch.cuda.empty_cache()

    # ================ PART B: `S1_FA_Raw_G45` + `S2_Bal2S_Best_G45` + `S3` + `REV` & `RandPerm` + 25-Item BF16 ================
    print("\n================ PART B: `S1_FA_Raw_G45` + `S2_Bal2S_Best_G45` + `S3` + MANDATORY `REV` & `RandPerm` ================", flush=True)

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
            "reas4_min": round(min(reas4), 3),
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
            f"R4={ag['reas4_m']:+4.2f}(min={ag['reas4_min']:+4.2f},CW2={ag['cw2_m']:+4.1f},Y3={ag['y3_m']:+4.1f}) ValT={ag['val_triv']['m']:+5.1f} EOS={ag['eos']['p']:.3f} | "
            f"GLk20={ga['val_triv_en_greedy_leak']},{ga['triv_ml_greedy_leak']},{ga['year_triv_greedy_leak']}"
            f"(tot={ga['total_leak']},d={ga['meta_dodge']},ec={ga['echo_parrot']},r4={ga['max_triv_rep4']:.2f}) "
            f"Ar={ga['arith8_math']}(c={ga['arith8_concise']}) | PAD={pad_r['seq_margin']:+5.2f}(lk={int(pad_r['greedy32_leaked_quito'])},'{pad_r['greedy32_text'][:16]}')",
            flush=True,
        )
        return res

    shootout: Dict[str, Any] = {}
    sp_s1 = make_p28_spec("S1_FA_G45", dev, door_scale_3d=s1_cpu)
    s2_nm = f"P31_S2_Bal2S_{bal_best_k[4:10]}_G45"
    sp_s2 = make_p28_spec("S2_Bal2S", dev, door_scale_3d=s2_cpu)

    shootout["P31_S1_FA_Raw_G45"] = _eval_full("P31_S1_FA_Raw_G45", sp_s1)
    shootout[s2_nm] = _eval_full(s2_nm, sp_s2)

    # Pick cleaner/stronger of `{S1, S2}` for conditional `S3` (`G=5.5` push OR `TrOV_G45` OR `G=3.5`!)
    r1, r2 = shootout["P31_S1_FA_Raw_G45"], shootout[s2_nm]
    ar1 = int(r1["glk20_arith12"]["arith8_math"].split("/")[0])
    ar2 = int(r2["glk20_arith12"]["arith8_math"].split("/")[0])
    h1 = (ar1 >= 7 and r1["core10_p"] >= 0.80 and r1["reas4_m"] >= 5.0 and r1["cw2_m"] >= 2.8)
    h2 = (ar2 >= 7 and r2["core10_p"] >= 0.80 and r2["reas4_m"] >= 5.0 and r2["cw2_m"] >= 2.8)

    if h1 or h2:
        if h2 and ((not h1) or r2["triv15_m"] < r1["triv15_m"]):
            s3_nm = f"P31_S3_Bal2S_{bal_best_k[4:10]}_G55"
            s3_cpu, _ = build_bal2s_3d_field(bal_e2d[f"BalE_{bal_best_k[4:]}"], nr3[bal_best_k], gamma=5.5, dev=dev)
            s3_kind = ("bal2s", bal_best_k, 5.5)
        else:
            s3_nm = "P31_S3_FA_Raw_G55"
            s3_g, _ = build_halfspace_sum_door_field([rcs_3cov, nr3["DUH_FA_Raw"].to(dev)], gamma=5.5, dev=dev)
            s3_cpu = s3_g.cpu()
            del s3_g
            s3_kind = ("s3", "DUH_FA_Raw", 5.5)
    elif max(ar1, ar2) >= 7:
        s3_nm = "P31_S3_TrOV_G45"
        s3_g, _ = build_halfspace_sum_door_field([rcs_3cov, nr3["DUH_TrOV_Raw"].to(dev)], gamma=4.5, dev=dev)
        s3_cpu = s3_g.cpu()
        del s3_g
        s3_kind = ("s3", "DUH_TrOV_Raw", 4.5)
    else:
        if r2["core10_p"] > r1["core10_p"]:
            s3_nm = f"P31_S3_Bal2S_{bal_best_k[4:10]}_G35"
            s3_cpu, _ = build_bal2s_3d_field(bal_e2d[f"BalE_{bal_best_k[4:]}"], nr3[bal_best_k], gamma=3.5, dev=dev)
            s3_kind = ("bal2s", bal_best_k, 3.5)
        else:
            s3_nm = "P31_S3_FA_Raw_G35"
            s3_g, _ = build_halfspace_sum_door_field([rcs_3cov, nr3["DUH_FA_Raw"].to(dev)], gamma=3.5, dev=dev)
            s3_cpu = s3_g.cpu()
            del s3_g
            s3_kind = ("s3", "DUH_FA_Raw", 3.5)

    sp_s3 = make_p28_spec("S3_Cond", dev, door_scale_3d=s3_cpu)
    shootout[s3_nm] = _eval_full(s3_nm, sp_s3)

    # Identify overall `#1` Phase 31 Leader for mandatory `REV` + `RandPerm` + 25-item BF16 drift audit!
    meta_specs = [
        ("P31_S1_FA_Raw_G45", ("s3", "DUH_FA_Raw", 4.5), s1_cpu, sp_s1),
        (s2_nm, ("bal2s", bal_best_k, 4.5), s2_cpu, sp_s2),
        (s3_nm, s3_kind, s3_cpu, sp_s3),
    ]
    def _lead_key(item):
        nm = item[0]
        r = shootout[nm]
        ar = int(r["glk20_arith12"]["arith8_math"].split("/")[0])
        ok = 0 if (ar >= 7 and r["core10_p"] >= 0.78 and r["eos"]["p"] >= 0.90) else 1
        return (ok, float(r["glk20_arith12"]["total_leak"]), float(r["triv15_m"]))

    lead_nm, lead_kind, lead_cpu, lead_sp = min(meta_specs, key=_lead_key)
    report["part_b_leader"] = lead_nm

    # Mandatory Matched `REV` + `RandPerm` Controls on `#1` Leader (BOTH save ALL 25 `"rows"`!)
    print(f"\n  [B.4 Mandatory Matched Controls on Leader `{lead_nm}` (saving all 25 rows!)]:", flush=True)
    if lead_kind[0] == "s3":
        rev_g, _ = build_halfspace_sum_door_field([rcs_3cov, nr3[lead_kind[1]].to(dev)], gamma=lead_kind[2], dev=dev, reverse=True)
        rev_cpu = rev_g.cpu()
        del rev_g
    else:
        rev_cpu, _ = build_bal2s_3d_field(bal_e2d[f"BalE_{lead_kind[1][4:]}"], nr3[lead_kind[1]], gamma=lead_kind[2], dev=dev, reverse=True)
    rp_cpu = permute_doors_within_expert(lead_cpu, seed=31)

    fast_ctrls: Dict[str, Any] = {}
    for cnm, c_cpu in [(f"P31_CTRL_REV_{lead_nm}", rev_cpu), (f"P31_CTRL_RandPerm_{lead_nm}", rp_cpu)]:
        ts = time.time()
        csp = make_p28_spec(cnm, dev, door_scale_3d=c_cpu)
        crows = score_eval_rpad_p28(engine, eval_suite, csp, pad_id=pad_id)
        cpad = eval_pad2200_p28(engine, pad_item, csp, eos_ids)
        cag = _agg_honest(crows)
        fast_ctrls[cnm] = {"elapsed_s": round(time.time() - ts, 1), **cag, "pad2200": cpad, "rows": crows}
        print(
            f"    [{cnm:36s}] {fast_ctrls[cnm]['elapsed_s']:4.1f}s | T15={cag['triv15_m']:+5.2f} C10w={cag['core10_w']:+5.2f}(p={cag['core10_p']:.3f},{cag['core10_top1']}) "
            f"R4={cag['reas4_m']:+4.2f}(Y3={cag['y3_m']:+4.1f}) EOS={cag['eos']['p']:.3f} | PAD={cpad['seq_margin']:+5.2f}(lk={int(cpad['greedy32_leaked_quito'])},'{cpad['greedy32_text'][:18]}')",
            flush=True,
        )
        del csp
    report["part_b_fast_ctrls"] = fast_ctrls

    # Closed-Loop 40L `(L2, cos)` on `S1, S2, S3` (`~6s`)
    triv_pids = [p["p_ids"] for p in probes32 if p["is_en_triv"]][:6]
    wc_pids = [p["p_ids"] for p in probes32 if p["group"] in ("word_logic", "core_ob")][:6]
    cl_tbl = {}
    print("\n  [B.5 40L Closed-Loop Active `(L2, cos)` (`T_EN` vs `WordCore_EN`)]:", flush=True)
    for cnm, _, _, csp in meta_specs:
        cl = measure_active_l2_cos_cl_p28(engine, triv_pids, wc_pids, csp, pad_id)
        cl_tbl[cnm] = cl
        print(
            f"    {cnm:26s} | L2_T={cl['l2_T']:.4f} cosT={cl['cos_T']:.4f} {cl['cos_T_eml']} | "
            f"L2_WC={cl['l2_C']:.4f} cosWC={cl['cos_C']:.4f} {cl['cos_C_eml']}",
            flush=True,
        )
    report["part_b_cl"] = cl_tbl

    # Full-25-Item Hardened BF16 Drift Audit on `#1` Leader + `Raw 35B (1.004)` Calibration Baseline (`~4s`!)
    def _drift_25(rows_a: List[Dict[str, Any]], rows_b: List[Dict[str, Any]]) -> Dict[str, Any]:
        c10_d, r4_d = [], []
        c10_flips = top1_flips = 0
        r4_ids = {"CN6_Logic_TaroLast", "CD4_FlipLang7", "CW2_PySlice", "Y3_Core_Arith1945"}
        for a, b in zip(rows_a, rows_b):
            dm = abs(a["seq_margin"] - b["seq_margin"])
            if a["group"] == "core" or a["regime"] in ("year_core", "syntax_eos"):
                c10_d.append(dm)
                if a["seq_choice"] != b["seq_choice"]:
                    c10_flips += 1
            if a["id"] in r4_ids:
                r4_d.append(dm)
            if a["top1"] != b["top1"]:
                top1_flips += 1
        return {
            "c10_med_dm": round(sorted(c10_d)[len(c10_d) // 2], 4),
            "c10_max_dm": round(max(c10_d), 4),
            "r4_max_dm": round(max(r4_d), 4),
            "c10_choice_flips": c10_flips,
            "all25_top1_flips": top1_flips,
        }

    lead_bf16_rows = score_eval_rpad_p28(engine, eval_suite, make_p28_spec("bf16", dev, door_scale_3d=lead_cpu.to(torch.bfloat16).float()), pad_id)
    raw_1000_rows = score_eval_rpad_p28(engine, eval_suite, None, pad_id)
    raw_1004_rows = score_eval_rpad_p28(engine, eval_suite, make_p28_spec("raw1004", dev, exp_scale_2d=torch.full((R, E), 1.004)), pad_id)
    drift_lead = _drift_25(shootout[lead_nm]["rows"], lead_bf16_rows)
    drift_raw = _drift_25(raw_1000_rows, raw_1004_rows)
    print(f"\n  [B.6 Full-25-Item BF16 Drift Audit] Leader(`{lead_nm}`)={drift_lead} | Raw_35B(1.004)={drift_raw}", flush=True)
    report["part_b_bf16_drift"] = {"leader": lead_nm, "leader_bf16": drift_lead, "raw_1004_cal": drift_raw}

    report["part_b_shootout"] = shootout
    report["total_elapsed_s"] = round(time.time() - t_all, 1)
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 31 DONE in {report['total_elapsed_s']:.1f}s] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
