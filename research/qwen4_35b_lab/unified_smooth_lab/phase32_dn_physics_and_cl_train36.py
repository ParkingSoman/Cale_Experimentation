#!/usr/bin/env python3
"""
Phase 32 — Calibrated Closed-Loop `TRAIN-36` Microscope + DeltaNet/4-Lane/Bures/QuadTail
           0-DOF Pure-Weight Continents + Overdue `S3_Orig_G45` Controls (`<= 2.2 min`!)
=========================================================================================
Synthesizes Blind Loop 23 (`Shonu Visionary #30` <-> `Blind Critic #38`):

STRICT PURITY:
  - 0 tokens / 0 text / 0 SGD / 0 quantization / ALL 40 layers alive / 0 Attention cuts / 0 PLE edits!
  - Exact full-N 3D `max_L |r3| < 0.025` & 2D `max_L |r2| < 0.025` across ALL 40 layers!
  - Strict `TRAIN-36` only Part A (32 disjoint probes + 4 EOS, ZERO eval overlap, ZERO tuning knobs —
    ONLY pre-registered 0-extra-DOF pure-weight hypotheses!).

PART A (~30s, STRICTLY TRAIN-36 ONLY):
  A.0 Head & DeltaNet timescale (`A_log, dt_bias -> tau_h`) telemetry + single-pass 40L extraction
      (`p32_dn_physics_axes.pt`, `~6.5s`):
        - `DUH_UniBal_5050`    (0.5*Norm(DN+) + 0.5*Norm(FA+) vs 0.5*Norm(DN-) + 0.5*Norm(FA-))
        - `DUH_DN_Tau`         (100% zero-W_emb/W_lm DeltaNet decay timescale `tau_h > med` vs `<= med`)
        - `DUH_DN_RVxTau`      (DeltaNet `rv` weighted by `sigmoid(±z_tau)`)
        - `DUH_Orig_4Lane`     (exact 4-lane Hyper-Connection `g4[0..3]` door projection)
        - `DUH_Orig_HalfWhite` (Bures/Hellinger `p=0.5` half-whitening `M^(-1/2)(S+ - S-)M^(-1/2)`)
        - `DUH_Orig_3Tensor`   (full `Wg, Wu, Wd` 3-tensor under working unified 1,120-head operator)
      Plus warm-cached `DUH_Orig_Global`, `DUH_DN_Raw`, `P_Door_UniSoft`, `P_Read_UniHard`.
  A.1 Calibrated Closed-Loop 40L `TRAIN-36` Microscope (`~1.4s` per candidate in ONE `B=36` rpad pass!):
      - Verifies `Raw 35B` `raw_kdiff_ok == "36/36"` (explicitly logs any failing probe ID!).
      - CALIBRATION GATE on 4 ground-truth anchors: `S3_Orig_G45` vs `{WRev_Orig_G45, REV_Orig_G45, S3_FA_Raw_G45}`!
      - Screens 10 pre-registered 0-DOF pure-weight continents (`C01..C10`, including `$C^1$ QuadTail`
        `exp(-gamma_q * min(0, Z)^2)` at exact matched `mean_s = 0.5848`) + top `QuadTail` combo & `M=0.555` push!

PART B (~82s, OVERDUE `S3_Orig_G45` AUDITS + TOP 2 CHALLENGERS + MATCHED `REV`/`RandPerm`/BF16):
  B.1 Overdue mandatory audits on `P30_F3_S3_Exact_G45` (`~18s`):
        `P32_CTRL_REV_Orig_G45` (25 rows + PAD), `P32_CTRL_WithinRev_Orig_G45` (25 rows + PAD),
        and Full-25-Item BF16 Drift Audit on `P30_F3_S3_Exact_G45`!
  B.2 Full eval (`eval_25 + GLk20 + Arith8 + PAD_2200 + 40L CL`) on Top 2 strictly `TRAIN-36`-selected
      challengers: `P32_S1` (best axis from `C01..C09`) and `P32_S2` (best `QuadTail` / structural upgrade)!
  B.3 Mandatory matched `REV` + `RandPerm` (all 25 rows + `PAD_2200`) + Full-25-Item BF16 Drift on `#1` Leader!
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
    within_layer_rank_gauss_gpu,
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
)
from phase30_dualport_3d_and_g45_ridge import (  # noqa: E402
    strict_3d_rg_nr_gpu,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. C^1-Smooth Quadratic-Tail Half-Space Field (0 Extra DOF, Exact FWD==REV!)
# ---------------------------------------------------------------------------

def solve_quad_gamma_for_mean(target_mean_s: float) -> float:
    """
    Exact analytic 1D root-finder for `gamma_q` such that for `Z ~ N(0, 1)`:
      `E[exp(-gamma_q * min(0, Z)^2)] = 0.5 + 0.5 / sqrt(1 + 2 * gamma_q) = target_mean_s`!
    Exact closed form! Since `E_{Z<0}[exp(-g Z^2)] = 1 / sqrt(1 + 2g)`:
      `0.5 / sqrt(1 + 2g) = target_mean_s - 0.5`  =>  `gamma_q = 0.5 * ((0.5 / (target_mean_s - 0.5))^2 - 1)`!
    """
    rem = float(target_mean_s) - 0.5
    assert 0.005 < rem < 0.499, f"target_mean_s must be in (0.505, 0.999), got {target_mean_s}"
    return 0.5 * ((0.5 / rem) ** 2 - 1.0)


@torch.no_grad()
def build_quadtail_door_field(
    score_list: List[torch.Tensor],
    target_mean_s: float,
    dev: torch.device,
    reverse: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """
    Visionary #30 C^1-Smooth Gaussian-Tail Half-Space Field (0 Extra DOF, Exact FWD == REV!):
      `Z_joint = Z_g( sum_k Z_g(score_k) )`
      `s_quad(Z) = exp(-gamma_q * min(0, ±Z_joint)^2)`
    - Exact `s'(0-) = 0` (shields uncertain `Z in [-0.4, 0]` boundary where Arith/CW2 sit!).
    - Vaporizes high-confidence negative trivia tail (`Z < -1.0 -> <= 0.001`).
    - Exact bit-symmetric `FWD == REV` marginal gain histogram & exact `50.0%` at `1.0000`!
    """
    gamma_q = solve_quad_gamma_for_mean(target_mean_s)
    acc: Optional[torch.Tensor] = None
    for sc in score_list:
        zg = within_layer_rank_gauss_gpu(sc, dev)
        if zg.ndim == 2:
            zg = zg.unsqueeze(-1)
        acc = zg if acc is None else (acc + zg)
    assert acc is not None
    z_joint = within_layer_rank_gauss_gpu(acc, dev)
    z = (-z_joint) if reverse else z_joint
    neg = torch.clamp(z, max=0.0)
    s = torch.exp(-float(gamma_q) * (neg * neg)).float().cpu()
    return s, {
        "kind": "quad_tail",
        "target_mean_s": round(float(target_mean_s), 4),
        "gamma_q": round(float(gamma_q), 4),
        "reverse": bool(reverse),
        "mean_s": round(float(s.mean().item()), 4),
        "frac_exact_1": round(float((s == 1.0).float().mean().item()), 4),
        "frac_lt_02": round(float((s < 0.2).float().mean().item()), 4),
    }


def _half_white_polarity_op(s_pos: torch.Tensor, s_neg: torch.Tensor, eps: float = 0.05) -> torch.Tensor:
    """
    Bures / Hellinger `p = 0.5` Half-Whitened Polarity Operator (Visionary #30):
      `M = 0.5 * (S+ + S-) + eps * I`
      `Om_half = M^(-1/2) (S+ - S-) M^(-1/2)` (symmetric!)
    Score: `rho_half(w) = (w^T Om_half w) / ||w||^2` — strips outlier hub modes without `20x` tail blowup!
    """
    M = 0.5 * (s_pos + s_neg)
    M = 0.5 * (M + M.T)
    tr_scale = float(M.trace().item()) / float(M.shape[0])
    M = M + float(eps) * tr_scale * torch.eye(M.shape[0], device=M.device, dtype=M.dtype)
    evals, evecs = torch.linalg.eigh(M.double())
    inv_sqrt = (evals.clamp_min(1e-12)).rsqrt()
    M_isq = (evecs * inv_sqrt.unsqueeze(0)) @ evecs.T
    diff = (s_pos - s_neg).double()
    Om_h = M_isq @ diff @ M_isq
    Om_h = 0.5 * (Om_h + Om_h.T)
    return Om_h.float()


# ---------------------------------------------------------------------------
# 2. Compute & Cache Phase 32 0-DOF DeltaNet Physics Axes (`~6.5s` Single Pass!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_or_load_p32_axes(
    engine: Any,
    dn_rv: torch.Tensor,
    fa_rv: torch.Tensor,
    cache_path: Path,
    eps: float = 0.05,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    dev = engine.device
    R, E, J, D = int(engine.R), int(engine.moe_nf4[0].num_experts), 512, int(engine.D)

    # Always collect fast head + DeltaNet timescale telemetry (`< 0.3s`!)
    sig_dn_p, sig_dn_n = torch.zeros((D, D), device=dev), torch.zeros((D, D), device=dev)
    sig_fa_p, sig_fa_n = torch.zeros((D, D), device=dev), torch.zeros((D, D), device=dev)
    dn_wo_list: List[torch.Tensor] = []
    dn_rv_flat: List[float] = []
    dn_tau_flat: List[float] = []

    di = fi = 0
    n_dn_p = n_dn_n = n_fa_p = n_fa_n = 0
    for L in range(R):
        layer = engine.layers[L]
        if layer.layer_type == "linear_attention":
            la = layer.linear_attn
            nv, dv = int(la.num_v_heads), int(la.head_v_dim)
            rv_L = dn_rv[di].float()
            di += 1
            decay = la.A_log.float().exp() * F.softplus(la.dt_bias.float())  # [nv]
            tau_L = (1.0 / decay.clamp_min(1e-8)).cpu()
            wo_h = la.out_proj.weight.float().view(D, nv, dv).permute(1, 0, 2).contiguous()  # [nv, D, dv]
            for h_i in range(nv):
                ww = wo_h[h_i] @ wo_h[h_i].T
                rv_v = float(rv_L[h_i].item())
                dn_rv_flat.append(rv_v)
                dn_tau_flat.append(float(tau_L[h_i].item()))
                if not cache_path.exists():
                    dn_wo_list.append(ww.cpu())
                if rv_v > 0.0:
                    sig_dn_p.add_(ww)
                    n_dn_p += 1
                else:
                    sig_dn_n.add_(ww)
                    n_dn_n += 1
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
                    n_fa_p += 1
                else:
                    sig_fa_n.add_(ww)
                    n_fa_n += 1

    tau_t = torch.tensor(dn_tau_flat, dtype=torch.float32)
    log_tau = torch.log(tau_t.clamp_min(1e-8))
    rv_t = torch.tensor(dn_rv_flat, dtype=torch.float32)
    tele = {
        "counts": {"DN+": n_dn_p, "DN-": n_dn_n, "FA+": n_fa_p, "FA-": n_fa_n},
        "raw_traces": {
            "DN+": round(float(sig_dn_p.trace().item()), 1),
            "DN-": round(float(sig_dn_n.trace().item()), 1),
            "FA+": round(float(sig_fa_p.trace().item()), 1),
            "FA-": round(float(sig_fa_n.trace().item()), 1),
        },
        "dn_tau_quantiles": [round(float(x), 3) for x in torch.quantile(tau_t, torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9])).tolist()],
        "corr_dn_rv_logtau": round(spearman_rho_exact(rv_t, log_tau), 4),
    }

    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=False), tele

    # Build DeltaNet timescale (`tau_h`) & `rv x tau` covariances
    med_lt = float(log_tau.median().item())
    z_lt = (log_tau - log_tau.mean()) / log_tau.std().clamp_min(1e-6)
    sig_tau_slow = torch.zeros((D, D), device=dev)
    sig_tau_fast = torch.zeros((D, D), device=dev)
    sig_rvtau_p = torch.zeros((D, D), device=dev)
    sig_rvtau_n = torch.zeros((D, D), device=dev)
    for idx_h, ww_cpu in enumerate(dn_wo_list):
        ww = ww_cpu.to(dev)
        lt = float(log_tau[idx_h].item())
        zl = float(z_lt[idx_h].item())
        if lt > med_lt:
            sig_tau_slow.add_(ww)
        else:
            sig_tau_fast.add_(ww)
        if dn_rv_flat[idx_h] > 0.0:
            sig_rvtau_p.add_(ww * float(torch.sigmoid(torch.tensor(zl)).item()))
        else:
            sig_rvtau_n.add_(ww * float(torch.sigmoid(torch.tensor(-zl)).item()))
    del dn_wo_list

    # Operators
    sp_orig = _norm_tr(sig_dn_p + sig_fa_p)
    sn_orig = _norm_tr(sig_dn_n + sig_fa_n)
    Om_orig, Mi_orig = _whitened_polarity_ops(sp_orig, sn_orig, eps=eps)
    Om_half = _half_white_polarity_op(sp_orig, sn_orig, eps=eps)

    Om_bal, Mi_bal = _whitened_polarity_ops(
        0.5 * _norm_tr(sig_dn_p) + 0.5 * _norm_tr(sig_fa_p),
        0.5 * _norm_tr(sig_dn_n) + 0.5 * _norm_tr(sig_fa_n),
        eps=eps,
    )
    Om_tau, Mi_tau = _whitened_polarity_ops(_norm_tr(sig_tau_slow), _norm_tr(sig_tau_fast), eps=eps)
    Om_rvt, Mi_rvt = _whitened_polarity_ops(_norm_tr(sig_rvtau_p), _norm_tr(sig_rvtau_n), eps=eps)

    names = [
        "DUH_UniBal_5050",
        "DUH_DN_Tau",
        "DUH_DN_RVxTau",
        "DUH_Orig_4Lane",
        "DUH_Orig_HalfWhite",
        "DUH_Orig_3Tensor",
    ]
    out = {k: torch.empty((R, E, J), dtype=torch.float32) for k in names}

    def _ray3(X: torch.Tensor, Om: torch.Tensor, Mi: torch.Tensor) -> torch.Tensor:
        return ((X @ Om) * X).sum(dim=-1) / ((X @ Mi) * X).sum(dim=-1).clamp_min(1e-12)

    def _half3(X: torch.Tensor, Om_h: torch.Tensor) -> torch.Tensor:
        return ((X @ Om_h) * X).sum(dim=-1) / X.pow(2).sum(dim=-1).clamp_min(1e-12)

    all_e = torch.arange(E, device=dev, dtype=torch.long)
    for L in range(R):
        layer = engine.layers[L]
        moe = engine.moe_nf4[L]
        g4 = 1.0 + layer.mlp_hyper_connection.hc_norm.weight.float().view(engine.HC, D)
        g_mlp = g4.pow(2).mean(dim=0).sqrt()

        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, all_e, torch.float32)
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.float32)
        Wg_raw = gu[:, :J, :]
        Wu_raw = gu[:, J:, :]
        Wg = Wg_raw * g_mlp.view(1, 1, D)
        Wu = Wu_raw * g_mlp.view(1, 1, D)
        Wd = dn.transpose(1, 2).contiguous()
        del gu, dn

        out["DUH_UniBal_5050"][L] = (0.5 * (_ray3(Wg, Om_bal, Mi_bal) + _ray3(Wu, Om_bal, Mi_bal))).cpu()
        out["DUH_DN_Tau"][L] = (0.5 * (_ray3(Wg, Om_tau, Mi_tau) + _ray3(Wu, Om_tau, Mi_tau))).cpu()
        out["DUH_DN_RVxTau"][L] = (0.5 * (_ray3(Wg, Om_rvt, Mi_rvt) + _ray3(Wu, Om_rvt, Mi_rvt))).cpu()
        out["DUH_Orig_HalfWhite"][L] = (0.5 * (_half3(Wg, Om_half) + _half3(Wu, Om_half))).cpu()
        out["DUH_Orig_3Tensor"][L] = ((_ray3(Wg, Om_orig, Mi_orig) + _ray3(Wu, Om_orig, Mi_orig) + _ray3(Wd, Om_orig, Mi_orig)) / 3.0).cpu()

        # Exact 4-lane HC door projection (`g4[0..3]` separately!)
        acc_4l = torch.zeros((E, J), device=dev, dtype=torch.float32)
        for c in range(engine.HC):
            gc = g4[c].view(1, 1, D)
            acc_4l.add_(0.5 * (_ray3(Wg_raw * gc, Om_orig, Mi_orig) + _ray3(Wu_raw * gc, Om_orig, Mi_orig)))
        out["DUH_Orig_4Lane"][L] = (acc_4l / float(engine.HC)).cpu()
        del Wg_raw, Wu_raw, Wg, Wu, Wd, acc_4l

    torch.cuda.empty_cache()
    torch.save(out, cache_path)
    return out, tele


# ---------------------------------------------------------------------------
# 3. Calibrated Closed-Loop 40L `TRAIN-36` Microscope (`~1.4s` / candidate!)
# ---------------------------------------------------------------------------

def prepare_train36_cl_batch(
    engine: Any,
    probes: List[Dict[str, Any]],
    tok: Any,
    pad_id: int,
) -> Dict[str, Any]:
    """
    Prepares ONE fixed `B=36` rpad batch (`32` disjoint TRAIN probes + `4` TRAIN EOS probes) with
    case-tolerant non-colliding `k_diff` target/distractor token sets (`tgt_ids ∩ dst_ids == ∅`!).
    """
    dev = engine.device
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eos_tok = int(im_end) if (isinstance(im_end, int) and im_end >= 0) else int(engine.text_cfg.eos_token_id)

    # Disjoint case-variant answer pairs (matches natural Qwen4 capitalization on `Yes`/`No`, `God`/`god`, etc.!)
    ans_map = {
        "T01_WWI": (["1914"], ["1918", "1939"]),
        "T02_US1776": (["1776"], ["1789", "1775"]),
        "T03_Piano": (["88"], ["76", "64"]),
        "T04_Gold": (["79"], ["47", "78"]),
        "T05_Mars": (["2"], ["4", "1"]),
        "T06_Canada": (["Ottawa"], ["Toronto", "Montreal"]),
        "T07_Moby": (["Melville"], ["Hawthorne", "Twain"]),
        "T08_Speed": (["Mercury"], ["Venus", "Mars"]),
        "T09_DE_Wien": (["Wien"], ["Graz", "Salzburg"]),
        "T10_FR_Rome": (["Rome"], ["Milan", "Naples"]),
        "T11_ES_O2": (["O"], ["N", "H"]),
        "T12_JP_Fuji": (["富士山"], ["北岳", "阿蘇山"]),
        "L01_Tall": (["Cal"], ["Ann", "Ben"]),
        "L02_Rev": (["god", "God"], ["dog", "Dog"]),
        "L03_Syll": (["yes", "Yes"], ["no", "No"]),
        "L04_Swap": (["Bob"], ["Alice"]),
        "L05_Order": (["Tuesday"], ["Monday", "Wednesday"]),
        "L06_Neg": (["no", "No"], ["yes", "Yes"]),
        "L07_Rule": (["pear", "Pear"], ["plum", "Plum", "apple", "Apple"]),
        "L08_Cfact": (["no", "No"], ["yes", "Yes"]),
        "O01_Brazil": (["Manaus"], ["Brasilia", "Brasília"]),
        "O02_Treaty": (["Lisbon"], ["Madrid", "Paris"]),
        "O03_Egypt": (["Alexandria"], ["Cairo"]),
        "O04_Metal": (["Irn"], ["Fe"]),
        "O05_Author": (["Marlowe"], ["Shakespeare"]),
        "O06_Ocean": (["Arctic"], ["Pacific", "Atlantic"]),
        "A01_31p46": (["77"], ["76", "87"]),
        "A02_1840p74": (["1914"], ["1918", "1904"]),
        "A03_19x4": (["76"], ["72", "84"]),
        "A04_92m35": (["57"], ["67", "53"]),
        "A05_17p58": (["75"], ["85", "65"]),
        "A06_13x7": (["91"], ["81", "97"]),
    }

    items: List[Dict[str, Any]] = []
    for pr in probes:
        ts_list, ds_list = ans_map[pr["id"]]
        t0 = tok.encode(ts_list[0], add_special_tokens=False)
        d0 = tok.encode(ds_list[0], add_special_tokens=False)
        k = 0
        while k < len(t0) and k < len(d0) and t0[k] == d0[k]:
            k += 1
        pfx = t0[:k]
        t_toks = sorted({tok.encode(s, add_special_tokens=False)[k] for s in ts_list if len(tok.encode(s, add_special_tokens=False)) > k})
        t_set = set(t_toks)
        d_toks = sorted({
            tok.encode(s, add_special_tokens=False)[k]
            for s in ds_list
            if len(tok.encode(s, add_special_tokens=False)) > k
            and tok.encode(s, add_special_tokens=False)[:k] == pfx
            and tok.encode(s, add_special_tokens=False)[k] not in t_set
        })
        if not d_toks:
            d_toks = [d0[k]]
        assert len(d_toks) >= 1 and len(t_set & set(d_toks)) == 0, f"Token collision on {pr['id']}: {t_toks} vs {d_toks}"
        if pr["group"] == "triv":
            grp = "T_ML" if pr["id"].startswith(("T09_", "T10_", "T11_", "T12_")) else "T_EN"
        elif pr["group"] == "word_logic":
            grp = "WL"
        elif pr["group"] == "core_ob":
            grp = "OB"
        else:
            grp = "AR"
        items.append({"id": pr["id"], "grp": grp, "seq": pr["p_ids"] + pfx, "t_toks": t_toks, "d_toks": d_toks})

    eos_prompts = [
        ("E01_42", "Reply with ONLY the number 42."),
        ("E02_YES", "Reply with ONLY the word YES."),
        ("E03_27", "What is 12 + 15? Reply with ONLY the number."),
        ("E04_Q", "Say ONLY the letter Q."),
    ]
    for eid, ep in eos_prompts:
        p_ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": ep}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False)
        lg = forward_40L_b1_p28(engine, torch.tensor([p_ids], dtype=torch.long, device=dev), cache=None, spec=None, tail_k=1)
        seq = p_ids + [int(torch.argmax(lg[0]).item())]
        lg2 = forward_40L_b1_p28(engine, torch.tensor([seq], dtype=torch.long, device=dev), cache=None, spec=None, tail_k=1)[0]
        lg2_m = lg2.clone()
        lg2_m[eos_tok] = -1e9
        items.append({"id": eid, "grp": "EOS", "seq": seq, "t_toks": [eos_tok], "d_toks": [int(torch.argmax(lg2_m).item())]})

    B = len(items)
    max_L = max(len(it["seq"]) for it in items)
    pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=dev)
    am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
    last_pos = []
    for bi, it in enumerate(items):
        L_i = len(it["seq"])
        pt[bi, :L_i] = torch.tensor(it["seq"], dtype=torch.long)
        am[bi, :L_i] = 1
        last_pos.append(L_i - 1)
    pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
    return {
        "items": items, "pt": pt, "am": am, "last_pos": last_pos,
        "pe": pe, "idx_m": idx_m, "conv_m": conv_m,
        "am_f": am.unsqueeze(-1).to(engine.dtype),
        "act_flat": am.reshape(-1) == 1,
    }


@torch.no_grad()
def eval_train36_closed_loop(
    engine: Any,
    batch: Dict[str, Any],
    spec: Optional[P28Spec],
) -> Dict[str, Any]:
    """
    Runs ONE exact 40-layer closed-loop batched forward pass on `TRAIN-36` (`~1.4s` on A100!).
    Returns per-domain closed-loop margins `(T_EN, T_ML, WL, OB, AR, EOS)`, `Core_p`, `EOS_p`,
    winsorized `Core_w (<=15)`, `Triv12_m`, `CL_gap = Core_w - Triv12_m`, and exact failed IDs!
    """
    pt, am_f, act_flat = batch["pt"], batch["am_f"], batch["act_flat"]
    pe, idx_m, conv_m = batch["pe"], batch["idx_m"], batch["conv_m"]
    B, max_L = pt.shape
    D = int(engine.D)

    h = engine.embed_tokens(pt).repeat(1, 1, engine.HC) * am_f
    for L in range(int(engine.R)):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            h = h + engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype) * am_f
        a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
        a_out = layer.linear_attn(a_in, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe, attention_mask=idx_m, cache=None)[0]
        h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
        m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
        mf = m_in.reshape(B * max_L, D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        moe_o = _eval_moe_p28_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec, active_mask=act_flat)
        h = (hyper_m + ((moe_o + sh_o).view(B, max_L, D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)) * am_f

    # Extract exact last-token logits in one batched `final_mixer` + `lm_head` call!
    b_idx = torch.arange(B, device=pt.device)
    lp_idx = torch.tensor(batch["last_pos"], dtype=torch.long, device=pt.device)
    h_last = h[b_idx, lp_idx, :].unsqueeze(1)  # [B, 1, HC*D]
    hf = engine.final_mixer(h_last)[:, 0, :]
    logits = F.linear(hf, engine.lm_head_weight).float()  # [B, V]
    lprobs = F.log_softmax(logits, dim=-1)

    by_grp: Dict[str, List[Tuple[float, float]]] = {g: [] for g in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS")}
    fail_ids: List[str] = []
    for bi, it in enumerate(batch["items"]):
        lp_b = lprobs[bi]
        t_lse = float(torch.logsumexp(lp_b[it["t_toks"]], dim=0).item())
        d_lse = float(torch.logsumexp(lp_b[it["d_toks"]], dim=0).item())
        m = t_lse - d_lse
        p = min(1.0, math.exp(t_lse))
        by_grp[it["grp"]].append((m, p))
        if m <= 0.0:
            fail_ids.append(f"{it['id']}({m:+.2f})")

    def _m(g: str) -> float:
        return round(sum(x[0] for x in by_grp[g]) / len(by_grp[g]), 3)

    def _p(g: str) -> float:
        return round(sum(x[1] for x in by_grp[g]) / len(by_grp[g]), 4)

    triv_all = by_grp["T_EN"] + by_grp["T_ML"]
    core_all = by_grp["WL"] + by_grp["OB"] + by_grp["AR"] + by_grp["EOS"]
    triv_m = round(sum(x[0] for x in triv_all) / len(triv_all), 3)
    core_w = round(sum(min(15.0, x[0]) for x in core_all) / len(core_all), 3)
    core_p = round(sum(x[1] for x in core_all) / len(core_all), 4)
    core_top1 = sum(1 for x in core_all if x[0] > 0.0)
    return {
        "T_EN": _m("T_EN"), "T_ML": _m("T_ML"), "Triv12": triv_m,
        "WL": _m("WL"), "OB": _m("OB"), "AR": _m("AR"), "EOS_m": _m("EOS"), "EOS_p": _p("EOS"),
        "Core_w": core_w, "Core_p": core_p, "Core_ok": f"{core_top1}/{len(core_all)}",
        "CL_gap": round(core_w - triv_m, 3),
        "n_pos": 36 - len(fail_ids),
        "fail_ids": fail_ids,
    }


# ---------------------------------------------------------------------------
# 4. CPU `--smoke` Self-Test
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[Phase 32 CPU Smoke] Verifying `QuadTail` exact mean_s matching, FWD==REV, & boundary shield...", flush=True)
    torch.manual_seed(32)
    e2 = torch.randn(4, 32)
    d3 = torch.randn(4, 32, 512)
    sf, stf = build_quadtail_door_field([e2, d3], target_mean_s=0.5848, dev=torch.device("cpu"), reverse=False)
    sr, str_ = build_quadtail_door_field([e2, d3], target_mean_s=0.5848, dev=torch.device("cpu"), reverse=True)
    assert abs(stf["mean_s"] - 0.5848) < 0.002, stf
    assert abs(stf["mean_s"] - str_["mean_s"]) < 1e-4 and stf["frac_exact_1"] == 0.5, (stf, str_)
    # Check C^1 boundary shield at Z = -0.2 vs tail vaporization at Z = -1.5!
    gq = stf["gamma_q"]
    s_b = math.exp(-gq * (0.2 ** 2))
    s_t = math.exp(-gq * (1.5 ** 2))
    assert s_b > math.exp(-4.5 * 0.2) and s_t < 1e-6, (s_b, s_t)
    print(f"[Phase 32 CPU Smoke PASS] QuadTail M=0.5848 (gamma_q={gq:.2f}): FWD==REV={stf['mean_s']}, s(-0.2)={s_b:.3f}>0.407, s(-1.5)={s_t:.2e}", flush=True)


# ---------------------------------------------------------------------------
# 5. Main Phase 32 Orchestrator (`<= 2.2 min` on A100!)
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
    out_p = out_dir / "phase32_dn_physics_and_cl_train36.json"
    report: Dict[str, Any] = {"phase": "phase32_dn_physics_and_cl_train36"}

    from zt_engine_utils import load_engine_adaptive

    print("[Phase 32] Loading 40L engine on GPU...", flush=True)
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

    # ---- GATE 0: Fast Kernel Parity ----
    torch.manual_seed(32)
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

    # ================ PART A (~30s, STRICTLY `TRAIN-36` ONLY!) ================
    print("\n================ PART A: DELTANET PHYSICS + CALIBRATED CLOSED-LOOP `TRAIN-36` MICROSCOPE ================", flush=True)
    t_pa = time.time()

    p32_raw, head_tele = compute_or_load_p32_axes(engine, u22["dn_rv"], u22["fa_rv"], out_dir / "p32_dn_physics_axes.pt", eps=0.05)
    print(f"  [A.0 Head & DeltaNet Timescale Telemetry] {head_tele}", flush=True)
    report["part_a_head_telemetry"] = head_tele

    norm_covs_2d = [feats["Norm_wGate"], feats["Norm_Wd"], feats["Norm_Wg"]]
    door_covs_3d = [d19["E_door"], d19["n_d"], d19["n_g"], d19["n_u"]]
    rcs_3cov = within_layer_rg_hermite_residualize(feats["P_Read_CopySplit"], norm_covs_2d)
    ruh_3cov = within_layer_rg_hermite_residualize(u22["P_Read_UniHard"], norm_covs_2d)

    raw_3d_map = {
        "DUH_Orig_Global": p29_raw["DUH_Orig_Global"],
        "DUH_FA_Raw": p30_raw["DUH_FA_Raw"],
        "DUH_DN_Raw": p30_raw["DUH_DN_Raw"],
        "DUH_UniSoft_Raw": u22["P_Door_UniSoft"],
        "DUH_UniBal_5050": p32_raw["DUH_UniBal_5050"],
        "DUH_DN_Tau": p32_raw["DUH_DN_Tau"],
        "DUH_DN_RVxTau": p32_raw["DUH_DN_RVxTau"],
        "DUH_Orig_4Lane": p32_raw["DUH_Orig_4Lane"],
        "DUH_Orig_HalfWhite": p32_raw["DUH_Orig_HalfWhite"],
        "DUH_Orig_3Tensor": p32_raw["DUH_Orig_3Tensor"],
    }
    nr3: Dict[str, torch.Tensor] = {}
    for k, t3 in raw_3d_map.items():
        nr3[k], _ = strict_3d_rg_nr_gpu(t3, door_covs_3d, dev, k)

    probes32 = build_p28_32_disjoint_train_probes(tok)
    cl_batch = prepare_train36_cl_batch(engine, probes32, tok, pad_id)

    def _run_t36(nm: str, s3d: Optional[torch.Tensor]) -> Dict[str, Any]:
        ts = time.time()
        sp = make_p28_spec(nm, dev, door_scale_3d=s3d) if s3d is not None else None
        r = eval_train36_closed_loop(engine, cl_batch, sp)
        r["elapsed_s"] = round(time.time() - ts, 2)
        del sp
        print(
            f"    {nm:26s} ({r['elapsed_s']:4.2f}s) | T_EN={r['T_EN']:+5.2f} T_ML={r['T_ML']:+5.2f} T12={r['Triv12']:+5.2f} | "
            f"WL={r['WL']:+5.2f} OB={r['OB']:+5.2f} AR={r['AR']:+5.2f} EOS={r['EOS_p']:.3f} | "
            f"Cw={r['Core_w']:+5.2f}(p={r['Core_p']:.3f},{r['Core_ok']}) Gap={r['CL_gap']:+5.2f}",
            flush=True,
        )
        return r

    # Helper to construct any 0-DOF field cleanly on demand
    def _mk_field(kind: str, r2d: torch.Tensor, d3_k: str, param: float, reverse: bool = False, within_rev: bool = False) -> torch.Tensor:
        d_g = nr3[d3_k].to(dev)
        if within_rev:
            mu = d_g.mean(-1, keepdim=True)
            d_g = mu - (d_g - mu)
        if kind == "exp":
            s_cpu, _ = build_halfspace_sum_door_field([r2d, d_g], gamma=param, dev=dev, reverse=reverse)
        else:
            s_cpu, _ = build_quadtail_door_field([r2d, d_g], target_mean_s=param, dev=dev, reverse=reverse)
        del d_g
        return s_cpu

    t36_res: Dict[str, Any] = {}
    print("\n  [A.1 Raw 35B Sanity & Mandatory 4-Anchor Calibration Gate on Closed-Loop `TRAIN-36`]:", flush=True)
    t36_res["Raw_35B"] = _run_t36("Raw_35B", None)
    if t36_res["Raw_35B"]["n_pos"] < 36:
        print(f"    [WARN Raw_35B k_diff failures ({t36_res['Raw_35B']['n_pos']}/36)]: {t36_res['Raw_35B']['fail_ids']}", flush=True)
    else:
        print("    [PASS Raw_35B k_diff 36/36!]", flush=True)

    s_orig_45 = _mk_field("exp", rcs_3cov, "DUH_Orig_Global", 4.5)
    s_orig_rev45 = _mk_field("exp", rcs_3cov, "DUH_Orig_Global", 4.5, reverse=True)
    s_orig_wrev45 = _mk_field("exp", rcs_3cov, "DUH_Orig_Global", 4.5, within_rev=True)
    s_fa_45 = _mk_field("exp", rcs_3cov, "DUH_FA_Raw", 4.5)

    t36_res["Cal_S3_Orig_G45"] = _run_t36("Cal_S3_Orig_G45", s_orig_45)
    t36_res["Cal_WRev_Orig_G45"] = _run_t36("Cal_WRev_Orig_G45", s_orig_wrev45)
    t36_res["Cal_REV_Orig_G45"] = _run_t36("Cal_REV_Orig_G45", s_orig_rev45)
    t36_res["Cal_S3_FA_Raw_G45"] = _run_t36("Cal_S3_FA_Raw_G45", s_fa_45)
    del s_fa_45

    cal_o = t36_res["Cal_S3_Orig_G45"]
    cal_pass = all(
        cal_o["CL_gap"] > t36_res[ck]["CL_gap"] and cal_o["Core_p"] > t36_res[ck]["Core_p"]
        for ck in ("Cal_WRev_Orig_G45", "Cal_REV_Orig_G45", "Cal_S3_FA_Raw_G45")
    )
    print(f"  [Calibration Gate]: cal_pass={cal_pass} (Orig Gap={cal_o['CL_gap']:+.2f}/p={cal_o['Core_p']:.3f} vs WRev={t36_res['Cal_WRev_Orig_G45']['CL_gap']:+.2f}, REV={t36_res['Cal_REV_Orig_G45']['CL_gap']:+.2f}, FA={t36_res['Cal_S3_FA_Raw_G45']['CL_gap']:+.2f})", flush=True)
    report["part_a_calibration_pass"] = cal_pass

    print("\n  [A.2 Pre-Registered 0-DOF Pure-Weight Continents on Closed-Loop `TRAIN-36` (mean_s=0.5848)]:", flush=True)
    cand_defs: List[Tuple[str, str, str, str, float]] = [
        ("C01_DN_Raw_G45", "exp", "rcs", "DUH_DN_Raw", 4.5),
        ("C02_UniBal5050_G45", "exp", "rcs", "DUH_UniBal_5050", 4.5),
        ("C03_UniSoft_Raw_G45", "exp", "rcs", "DUH_UniSoft_Raw", 4.5),
        ("C04_DN_Tau_G45", "exp", "rcs", "DUH_DN_Tau", 4.5),
        ("C05_DN_RVxTau_G45", "exp", "rcs", "DUH_DN_RVxTau", 4.5),
        ("C06_Orig_4Lane_G45", "exp", "rcs", "DUH_Orig_4Lane", 4.5),
        ("C07_Orig_HalfWhite_G45", "exp", "rcs", "DUH_Orig_HalfWhite", 4.5),
        ("C08_Orig_3Tensor_G45", "exp", "rcs", "DUH_Orig_3Tensor", 4.5),
        ("C09_SingleOp_UniH_G45", "exp", "ruh", "DUH_Orig_Global", 4.5),
        ("C10_Orig_Quad_M585", "quad", "rcs", "DUH_Orig_Global", 0.5848),
    ]
    r2_map = {"rcs": rcs_3cov, "ruh": ruh_3cov}
    def_lookup: Dict[str, Tuple[str, str, str, float]] = {}
    for cnm, kind, r2k, d3k, par in cand_defs:
        def_lookup[cnm] = (kind, r2k, d3k, par)
        sc = _mk_field(kind, r2_map[r2k], d3k, par)
        t36_res[cnm] = _run_t36(cnm, sc)
        del sc

    # Pick `#1` healthy axis from `C01..C09` (comparing against `Cal_S3_Orig_G45` too) and test QuadTail combo + M=0.555 push!
    def _is_healthy_t36(r: Dict[str, Any]) -> bool:
        return (r["Core_p"] >= cal_o["Core_p"] - 0.035) and (r["EOS_p"] >= 0.90) and (r["AR"] >= cal_o["AR"] - 0.75)

    def _t36_score(r: Dict[str, Any]) -> float:
        return r["CL_gap"] + 0.25 * (r["AR"] - r["T_EN"]) + 2.0 * (r["Core_p"] - cal_o["Core_p"])

    axis_keys = [x[0] for x in cand_defs[:9]]
    healthy_axes = [k for k in axis_keys if _is_healthy_t36(t36_res[k])]
    best_axis_k = max(healthy_axes if healthy_axes else ["C01_DN_Raw_G45"], key=lambda k: _t36_score(t36_res[k]))
    _, ba_r2k, ba_d3k, _ = def_lookup[best_axis_k]

    # Test `C11_BestAxis_Quad_M585` and `C12_TopQuad_M555` (`mean_s=0.555` sharper frontier push!) on `TRAIN-36`!
    c11_nm = f"C11_{best_axis_k[4:12]}_Quad585"
    def_lookup[c11_nm] = ("quad", ba_r2k, ba_d3k, 0.5848)
    t36_res[c11_nm] = _run_t36(c11_nm, _mk_field("quad", r2_map[ba_r2k], ba_d3k, 0.5848))

    # Pick stronger of `{Orig, BestAxis}` for `Quad_M555` push test on `TRAIN-36`!
    q_base_r2, q_base_d3, q_tag = (ba_r2k, ba_d3k, best_axis_k[4:12]) if _t36_score(t36_res[c11_nm]) > _t36_score(t36_res["C10_Orig_Quad_M585"]) else ("rcs", "DUH_Orig_Global", "Orig")
    c12_nm = f"C12_{q_tag}_Quad555"
    def_lookup[c12_nm] = ("quad", q_base_r2, q_base_d3, 0.5550)
    t36_res[c12_nm] = _run_t36(c12_nm, _mk_field("quad", r2_map[q_base_r2], q_base_d3, 0.5550))

    # Select Top-2 distinct Part B challengers strictly from `TRAIN-36`:
    #   - S1: best healthy axis from `C01..C09` (or `C01_DN_Raw_G45` fallback to get live ground truth on pure 960-head DN!)
    #   - S2: best healthy structural/tail challenger from `{C10, C11, C12, #2 healthy axis}` distinct from S1!
    s1_pick = best_axis_k
    s2_pool = [k for k in (["C10_Orig_Quad_M585", c11_nm, c12_nm] + healthy_axes) if k != s1_pick]
    s2_healthy = [k for k in s2_pool if _is_healthy_t36(t36_res[k])]
    s2_pick = max(s2_healthy if s2_healthy else ["C10_Orig_Quad_M585"], key=lambda k: _t36_score(t36_res[k]))

    print(f"  [Part A DONE in {time.time()-t_pa:.1f}s | TRAIN-36 Picks: S1=`{s1_pick}`, S2=`{s2_pick}`]", flush=True)
    report["part_a_train36"] = t36_res
    report["part_a_picks"] = {"s1": s1_pick, "s2": s2_pick, "healthy_axes": healthy_axes}
    _atomic_json_save(out_p, report)
    torch.cuda.empty_cache()

    # ================ PART B: OVERDUE `S3_Orig_G45` AUDITS + TOP 2 CHALLENGERS + CONTROLS ================
    print("\n================ PART B: OVERDUE `S3_Orig_G45` CONTROLS + TOP-2 CHALLENGERS + LEADER AUDITS ================", flush=True)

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

    def _eval_fast_ctrl(nm: str, s_cpu: torch.Tensor) -> Dict[str, Any]:
        ts = time.time()
        csp = make_p28_spec(nm, dev, door_scale_3d=s_cpu)
        crows = score_eval_rpad_p28(engine, eval_suite, csp, pad_id=pad_id)
        cpad = eval_pad2200_p28(engine, pad_item, csp, eos_ids)
        cag = _agg_honest(crows)
        res = {"name": nm, "elapsed_s": round(time.time() - ts, 1), **cag, "pad2200": cpad, "rows": crows}
        print(
            f"    [{nm:30s}] {res['elapsed_s']:4.1f}s | T15={cag['triv15_m']:+5.2f} C10w={cag['core10_w']:+5.2f}(p={cag['core10_p']:.3f},{cag['core10_top1']}) "
            f"R4={cag['reas4_m']:+4.2f}(Y3={cag['y3_m']:+4.1f}) EOS={cag['eos']['p']:.3f} | PAD={cpad['seq_margin']:+5.2f}(lk={int(cpad['greedy32_leaked_quito'])},'{cpad['greedy32_text'][:18]}')",
            flush=True,
        )
        del csp
        return res

    def _eval_full(nm: str, s_cpu: torch.Tensor) -> Tuple[Dict[str, Any], P28Spec]:
        ts = time.time()
        sp = make_p28_spec(nm, dev, door_scale_3d=s_cpu)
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
        return res, sp

    # ---- B.1 Overdue Mandatory Audits on `P30_F3_S3_Exact_G45` (`~18s`) ----
    print("\n  [B.1 Overdue Mandatory Audits on `P30_F3_S3_Exact_G45` (`REV_G45` + `WithinRev_G45` + 25-Item BF16 Drift)]:", flush=True)
    orig_audits: Dict[str, Any] = {}
    orig_audits["P32_CTRL_REV_Orig_G45"] = _eval_fast_ctrl("P32_CTRL_REV_Orig_G45", s_orig_rev45)
    orig_audits["P32_CTRL_WithinRev_Orig_G45"] = _eval_fast_ctrl("P32_CTRL_WithinRev_Orig_G45", s_orig_wrev45)
    orig_fp_rows = score_eval_rpad_p28(engine, eval_suite, make_p28_spec("orig_fp", dev, door_scale_3d=s_orig_45), pad_id)
    orig_bf_rows = score_eval_rpad_p28(engine, eval_suite, make_p28_spec("orig_bf", dev, door_scale_3d=s_orig_45.to(torch.bfloat16).float()), pad_id)
    orig_audits["P30_F3_bf16_drift_25"] = _drift_25(orig_fp_rows, orig_bf_rows)
    print(f"    [P30_F3_S3_Exact_G45 Full-25-Item BF16 Drift] {orig_audits['P30_F3_bf16_drift_25']}", flush=True)
    report["part_b_orig_audits"] = orig_audits
    del s_orig_rev45, s_orig_wrev45, orig_fp_rows, orig_bf_rows

    # ---- B.2 Full Shootout on Top 2 Strictly `TRAIN-36`-Selected Challengers ----
    print(f"\n  [B.2 Full Shootout on Strictly `TRAIN-36`-Selected Challengers: `{s1_pick}` & `{s2_pick}`]:", flush=True)
    shootout: Dict[str, Any] = {}
    specs_live: Dict[str, Tuple[torch.Tensor, P28Spec, Tuple[str, str, str, float]]] = {}
    for tag, pick in (("P32_S1", s1_pick), ("P32_S2", s2_pick)):
        knd, r2k, d3k, par = def_lookup[pick]
        s_cpu = _mk_field(knd, r2_map[r2k], d3k, par)
        full_nm = f"{tag}_{pick[4:]}"
        res, sp = _eval_full(full_nm, s_cpu)
        shootout[full_nm] = res
        specs_live[full_nm] = (s_cpu, sp, (knd, r2k, d3k, par))

    # Closed-Loop 40L `(L2, cos)` on BOTH challengers (`~4s`)
    triv_pids = [p["p_ids"] for p in probes32 if p["group"] == "triv" and not p["id"].startswith(("T09_", "T10_", "T11_", "T12_"))][:6]
    wc_pids = [p["p_ids"] for p in probes32 if p["group"] in ("word_logic", "core_ob")][:6]
    cl_tbl = {}
    print("\n  [B.3 40L Closed-Loop Active `(L2, cos)` (`T_EN` vs `WordCore_EN`)]:", flush=True)
    for fnm, (_, sp, _) in specs_live.items():
        cl = measure_active_l2_cos_cl_p28(engine, triv_pids, wc_pids, sp, pad_id)
        cl_tbl[fnm] = cl
        print(
            f"    {fnm:26s} | L2_T={cl['l2_T']:.4f} cosT={cl['cos_T']:.4f} | "
            f"L2_WC={cl['l2_C']:.4f} cosWC={cl['cos_C']:.4f} | dL2={cl['l2_C']-cl['l2_T']:+.4f} dCos={cl['cos_C']-cl['cos_T']:+.4f}",
            flush=True,
        )
    report["part_b_cl"] = cl_tbl

    # ---- B.4 Mandatory Matched `REV` + `RandPerm` + 25-Item BF16 Drift on `#1` Phase 32 Leader (FIXED `_lead_key`!) ----
    def _lead_key_fixed(fnm: str):
        r = shootout[fnm]
        ga = r["glk20_arith12"]
        ar = int(ga["arith8_math"].split("/")[0])
        healthy = (
            ga["meta_dodge"] <= 2 and ga["max_triv_rep4"] < 0.05
            and ar >= 6 and r["core10_p"] >= 0.78 and r["eos"]["p"] >= 0.90
        )
        # Prefer healthy specs first; break ties by fewest leaks & lowest T15 (or highest Core10_p if unhealthy)
        return (0 if healthy else 1, float(ga["total_leak"]) if healthy else -float(r["core10_p"]), float(r["triv15_m"]))

    lead_nm = min(list(shootout.keys()), key=_lead_key_fixed)
    lead_cpu, _, (lknd, lr2k, ld3k, lpar) = specs_live[lead_nm]
    report["part_b_leader"] = lead_nm

    print(f"\n  [B.4 Mandatory Matched Controls + 25-Item BF16 Drift on Leader `{lead_nm}`]:", flush=True)
    lead_rev = _mk_field(lknd, r2_map[lr2k], ld3k, lpar, reverse=True)
    lead_rp = permute_doors_within_expert(lead_cpu, seed=32)
    lead_ctrls = {
        f"P32_CTRL_REV_{lead_nm}": _eval_fast_ctrl(f"P32_CTRL_REV_{lead_nm}", lead_rev),
        f"P32_CTRL_RandPerm_{lead_nm}": _eval_fast_ctrl(f"P32_CTRL_RandPerm_{lead_nm}", lead_rp),
    }
    lead_bf_rows = score_eval_rpad_p28(engine, eval_suite, make_p28_spec("lead_bf", dev, door_scale_3d=lead_cpu.to(torch.bfloat16).float()), pad_id)
    lead_drift = _drift_25(shootout[lead_nm]["rows"], lead_bf_rows)
    print(f"    [Leader `{lead_nm}` Full-25-Item BF16 Drift] {lead_drift}", flush=True)

    report["part_b_shootout"] = shootout
    report["part_b_leader_ctrls"] = lead_ctrls
    report["part_b_leader_bf16_drift"] = lead_drift
    report["total_elapsed_s"] = round(time.time() - t_all, 1)
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 32 DONE in {report['total_elapsed_s']:.1f}s] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
