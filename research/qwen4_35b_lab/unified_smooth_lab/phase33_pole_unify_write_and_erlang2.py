#!/usr/bin/env python3
"""
Phase 33 — Disjoint Copy-Pole Unification (`R_CleanCS` + `DUH_CopyVsDNMem_4Lane`) +
           3rd Orthogonal Write Port (`W_d -> Sh+QK vs S_lm`) + $C^1$ Non-Cliff `Erlang-2`
           + Hard-Fixed `36/36` Full-Sequence `TRAIN-36` (`<= 2.2 min`!)
============================================================================================
Synthesizes Blind Loop 24 (`Shonu Visionary #31` <-> `Blind Critic #39`):

STRICT PURITY:
  - 0 tokens / 0 text / 0 SGD / 0 quantization / ALL 40 layers alive / 0 Attention cuts / 0 PLE edits!
  - Exact full-N 3D `max_L |r3| < 0.025` & 2D `max_L |r2| < 0.025` across ALL 40 layers!
  - Anti-Goodhart cap: ONLY 6 pre-registered 0-extra-DOF hypotheses on fixed `36/36` zero-prefix-leak
    closed-loop `TRAIN-36` (`Raw_35B n_pos == 36/36` AND `EOS_p >= 0.95` HARD-ASSERTED!).

PART A (~26s, STRICTLY `TRAIN-36` ONLY, <= 6 PRE-REGISTERED 0-DOF HYPOTHESES):
  A.0 Single-pass 40L extraction (`p33_pole_and_write_axes.pt`, `~7s`):
        - `R_CleanCS`               (2D 4-lane Router: `DN+ + FA+` vs `FA-` — removes 462 `DN-` from KEEP pole!)
        - `DUH_DN_4Lane`            (3D 4-lane Doors: `DN+` vs `DN-`)
        - `DUH_CopyVsDNMem_4Lane`   (3D 4-lane Doors: `DN+ + FA+` vs `DN-` — ZERO `FA-` double-poisoning!)
        - `DUH_Write_ShQKvsLM`      (3D `W_d` Output Write Port: `0.5*Attn_QK + 0.5*Shared_In` vs `S_lm`!)
      Plus warm-cached `DUH_Orig_4Lane` (`p32`), `DUH_Orig_Global` (`p29`), `R_CopySplit` (`p18`).
  A.1 Hard-Fixed Full-Sequence `TRAIN-36` (`Raw_35B == 36/36`, `EOS_p >= 0.95`, ZERO `k_diff` prefix leak,
      unambiguous `L07`, symmetric `Core_w in [-10, +15]`!) + 3-Anchor Calibration Gate (`Orig, WRev, REV`).
  A.2 Strictly 6 pre-registered 0-DOF hypotheses at EXACT matched `mean_s = 0.5848`:
        H1: `H1_Orig_4Lane_Exp`        (`[R_CS, DUH_Orig_4Lane]`, Exp `G=4.5`)
        H2: `H2_CleanCS_Orig4L_Exp`    (`[R_CleanCS, DUH_Orig_4Lane]`, Exp `G=4.5`)
        H3: `H3_CleanCS_CopyDN4L_Exp`  (`[R_CleanCS, DUH_CopyVsDNMem_4Lane]`, Exp `G=4.5`)
        H4: `H4_3Port_WriteShQK_Exp`   (`[R_CleanCS, DUH_Orig_4Lane, DUH_Write_ShQKvsLM]`, Exp `G=4.5`)
        H5: `H5_Orig4L_Erlang2_M585`   (`[R_CS, DUH_Orig_4Lane]`, $C^1$ non-cliff `Erlang-2` `M=0.5848`)
        H6: `H6_TopNew_Erlang2_M585`   (`#1` of `{H2, H3, H4}` with $C^1$ non-cliff `Erlang-2` `M=0.5848`)

PART B (~92s, TOP-2 CHALLENGERS + UNCONDITIONAL `REV`/`WithinRev`/`RandPerm`/BF16 ON `#1` WINNER):
  B.1 Full eval (`eval_25 + GLk20 (w/ fixed CJK dodge grader!) + Arith8 + PAD_2200 + 40L CL`) on Top-2
      distinct `TRAIN-36` challengers (`P33_S1` & `P33_S2`).
  B.2 UNCONDITIONAL Controls on `#1` Phase 33 Winner (NEVER skipped on any threshold!):
      matched `REV` (25 rows + `PAD`), `WithinRev` (25 rows + `PAD`), `RandPerm` (25 rows),
      and Full-25-Item BF16 Drift (explicitly logging `r4_max_id`, `c10_max_id`, `top1_flip_ids`, `gt1_items`!).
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
from phase29_withinrev_and_duh_dissect import (  # noqa: E402
    strict_2d_rg_nr,
)
from phase30_dualport_3d_and_g45_ridge import (  # noqa: E402
    strict_3d_rg_nr_gpu,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. C^1 Non-Cliff `Erlang-2` Half-Space Field (0 Extra DOF, Exact FWD==REV!)
# ---------------------------------------------------------------------------

def solve_erlang2_b_for_mean(target_mean_s: float, n_grid: int = 131072) -> float:
    """
    Exact 60-step bisection on the exact standard-normal half-grid for `b > 0` such that:
      `s_Erl2(Z) = 1 (Z >= 0),  (1 + b|Z|) * exp(-b|Z|) (Z < 0)`
    has exact mean `target_mean_s` (`< 1e-6` accuracy, `< 2 ms`!).
    Properties:
      - `s'(0-) = 0` (`C^1` boundary shield for uncertain `Z in [-0.25, 0]` Arith/CW2 doors!)
      - Exponential tail (avoids QuadTail's `30.1%` Gaussian cliff amputation!)
      - Exact bit-symmetric `FWD == REV` & literal `50.0%` of doors at `1.0000`!
    """
    rem = float(target_mean_s) - 0.5
    assert 0.005 < rem < 0.499, f"target_mean_s must be in (0.505, 0.999), got {target_mean_s}"
    # Exact negative-half rank-Gauss quantiles (`Z < 0`, magnitude `u > 0`)
    half_n = n_grid // 2
    p = (torch.arange(half_n, dtype=torch.float64) + 0.5) / float(n_grid)  # in (0, 0.5)
    u = -(math.sqrt(2.0) * torch.erfinv(2.0 * p - 1.0))  # > 0
    lo, hi = 1e-4, 200.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        bu = mid * u
        m_neg = float(((1.0 + bu) * torch.exp(-bu)).mean().item())
        if 0.5 + 0.5 * m_neg > target_mean_s:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@torch.no_grad()
def build_erlang2_door_field(
    score_list: List[torch.Tensor],
    target_mean_s: float,
    dev: torch.device,
    reverse: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    b = solve_erlang2_b_for_mean(target_mean_s)
    acc: Optional[torch.Tensor] = None
    for sc in score_list:
        zg = within_layer_rank_gauss_gpu(sc, dev)
        if zg.ndim == 2:
            zg = zg.unsqueeze(-1)
        acc = zg if acc is None else (acc + zg)
    assert acc is not None
    z_joint = within_layer_rank_gauss_gpu(acc, dev)
    z = (-z_joint) if reverse else z_joint
    u = torch.clamp(-z, min=0.0)
    bu = float(b) * u
    s = ((1.0 + bu) * torch.exp(-bu)).float().cpu()
    # Exact `1.0` where `z >= 0`
    s = torch.where((z >= 0.0).cpu(), torch.ones_like(s), s)
    return s, {
        "kind": "erlang2",
        "target_mean_s": round(float(target_mean_s), 4),
        "b": round(float(b), 4),
        "reverse": bool(reverse),
        "mean_s": round(float(s.mean().item()), 4),
        "frac_exact_1": round(float((s == 1.0).float().mean().item()), 4),
        "frac_lt_02": round(float((s < 0.2).float().mean().item()), 4),
        "frac_lt_001": round(float((s < 0.01).float().mean().item()), 4),
    }


# ---------------------------------------------------------------------------
# 2. Single-Pass 40L Extraction (`R_CleanCS`, `CopyVsDNMem_4Lane`, `Write_ShQKvsLM`)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_or_load_p33_axes(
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

    # 1. Global centered `S_lm` in `g_fin` metric (`< 0.3s`)
    W_lm = engine.lm_head_weight.detach()
    V = int(W_lm.shape[0])
    g_fin = (1.0 + engine.final_mixer.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()
    l_mu = torch.zeros(D, device=dev, dtype=torch.float64)
    for i0 in range(0, V, 32768):
        l_mu.add_(W_lm[i0 : i0 + 32768].double().sum(dim=0))
    l_mu = (l_mu / float(V)).float()
    S_lm = torch.zeros((D, D), device=dev, dtype=torch.float64)
    for i0 in range(0, V, 32768):
        lc = (W_lm[i0 : i0 + 32768].float() - l_mu) * g_fin.unsqueeze(0)
        S_lm.add_(lc.double().T @ lc.double())
    S_lm_n = _norm_tr(S_lm.float())
    del S_lm

    # 2. Global 4-quadrant Attention output covariances + Global `Attn_QK` + `0%`-trivia `SharedExpert` input cov!
    sig_dn_p, sig_dn_n = torch.zeros((D, D), device=dev), torch.zeros((D, D), device=dev)
    sig_fa_p, sig_fa_n = torch.zeros((D, D), device=dev), torch.zeros((D, D), device=dev)
    sig_qk = torch.zeros((D, D), device=dev)
    sig_sh_in = torch.zeros((D, D), device=dev)

    di = fi = 0
    for L in range(R):
        layer = engine.layers[L]
        g_attn = (1.0 + layer.attn_hyper_connection.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()
        g_mlp = (1.0 + layer.mlp_hyper_connection.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()

        sh = layer.mlp.shared_expert
        wsg = sh.gate_proj.weight.float() * g_mlp.unsqueeze(0)
        wsu = sh.up_proj.weight.float() * g_mlp.unsqueeze(0)
        sig_sh_in.add_(_norm_tr(wsg.T @ wsg + wsu.T @ wsu))

        if layer.layer_type == "linear_attention":
            la = layer.linear_attn
            nv, dv = int(la.num_v_heads), int(la.head_v_dim)
            nk, dk = int(la.num_k_heads), int(la.head_k_dim)
            kd = nk * dk
            rv_L = dn_rv[di].float()
            di += 1
            w_in = la.in_proj_qkv.weight.float() * g_attn.unsqueeze(0)
            w_q, w_k = w_in[:kd, :], w_in[kd : 2 * kd, :]
            sig_qk.add_(_norm_tr(w_q.T @ w_q + w_k.T @ w_k))
            wo_h = la.out_proj.weight.float().view(D, nv, dv).permute(1, 0, 2).contiguous()
            for h_i in range(nv):
                ww = wo_h[h_i] @ wo_h[h_i].T
                if float(rv_L[h_i].item()) > 0.0:
                    sig_dn_p.add_(ww)
                else:
                    sig_dn_n.add_(ww)
        else:
            sa = layer.self_attn
            nq, hd = int(sa.config.num_attention_heads), int(sa.head_dim)
            rv_L = fa_rv[fi].float()
            fi += 1
            w_q = (sa.q_proj.weight.float() * g_attn.unsqueeze(0)).view(nq, -1, D)[:, :hd, :].reshape(nq * hd, D)
            w_k = sa.k_proj.weight.float() * g_attn.unsqueeze(0)
            sig_qk.add_(_norm_tr(w_q.T @ w_q + w_k.T @ w_k))
            wo_h = sa.o_proj.weight.float().view(D, nq, hd).permute(1, 0, 2).contiguous()
            for h_i in range(nq):
                ww = wo_h[h_i] @ wo_h[h_i].T
                if float(rv_L[h_i].item()) > 0.0:
                    sig_fa_p.add_(ww)
                else:
                    sig_fa_n.add_(ww)

    # Disjoint Copy-Pole Unification Operators (`0` extra DOF!)
    S_copy = _norm_tr(sig_dn_p + sig_fa_p)
    Om_rcs, Mi_rcs = _whitened_polarity_ops(S_copy, _norm_tr(sig_fa_n), eps=eps)             # Clean Router (`COPY` vs `FA-`, ZERO `DN-` on keep!)
    Om_cdn, Mi_cdn = _whitened_polarity_ops(S_copy, _norm_tr(sig_dn_n), eps=eps)             # Clean Doors (`COPY` vs `DN-`, ZERO `FA-` double-tap!)
    Om_dn, Mi_dn = _whitened_polarity_ops(_norm_tr(sig_dn_p), _norm_tr(sig_dn_n), eps=eps)   # Pure DN 4-lane
    Om_wr, Mi_wr = _whitened_polarity_ops(0.5 * _norm_tr(sig_qk) + 0.5 * _norm_tr(sig_sh_in), S_lm_n, eps=eps)  # 3rd Orthogonal Write Port!

    out = {
        "R_CleanCS": torch.empty((R, E), dtype=torch.float32),
        "DUH_DN_4Lane": torch.empty((R, E, J), dtype=torch.float32),
        "DUH_CopyVsDNMem_4Lane": torch.empty((R, E, J), dtype=torch.float32),
        "DUH_Write_ShQKvsLM": torch.empty((R, E, J), dtype=torch.float32),
    }

    def _ray(X: torch.Tensor, Om: torch.Tensor, Mi: torch.Tensor) -> torch.Tensor:
        return ((X @ Om) * X).sum(dim=-1) / ((X @ Mi) * X).sum(dim=-1).clamp_min(1e-12)

    all_e = torch.arange(E, device=dev, dtype=torch.long)
    for L in range(R):
        layer = engine.layers[L]
        moe = engine.moe_nf4[L]
        g4 = 1.0 + layer.mlp_hyper_connection.hc_norm.weight.float().view(engine.HC, D)

        # 2D Clean Router (`R_CleanCS`) across exact 4 lanes
        wg_r = layer.mlp.gate.weight.float()
        wt = wg_r - wg_r.mean(dim=0, keepdim=True)
        r_acc = torch.zeros(E, device=dev)
        for c in range(engine.HC):
            r_acc.add_(_ray(wt * g4[c].unsqueeze(0), Om_rcs, Mi_rcs))
        out["R_CleanCS"][L] = (r_acc / float(engine.HC)).cpu()

        # 3D MoE doors (`Wg, Wu` across exact 4 lanes; `Wd` into global Write operator!)
        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, all_e, torch.float32)
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.float32)
        Wg_raw = gu[:, :J, :]
        Wu_raw = gu[:, J:, :]
        Wd = dn.transpose(1, 2).contiguous()
        del gu, dn

        acc_dn = torch.zeros((E, J), device=dev, dtype=torch.float32)
        acc_cdn = torch.zeros((E, J), device=dev, dtype=torch.float32)
        for c in range(engine.HC):
            gc = g4[c].view(1, 1, D)
            wgc, wuc = Wg_raw * gc, Wu_raw * gc
            acc_dn.add_(0.5 * (_ray(wgc, Om_dn, Mi_dn) + _ray(wuc, Om_dn, Mi_dn)))
            acc_cdn.add_(0.5 * (_ray(wgc, Om_cdn, Mi_cdn) + _ray(wuc, Om_cdn, Mi_cdn)))
        out["DUH_DN_4Lane"][L] = (acc_dn / float(engine.HC)).cpu()
        out["DUH_CopyVsDNMem_4Lane"][L] = (acc_cdn / float(engine.HC)).cpu()
        out["DUH_Write_ShQKvsLM"][L] = _ray(Wd, Om_wr, Mi_wr).cpu()
        del Wg_raw, Wu_raw, Wd, acc_dn, acc_cdn

    torch.cuda.empty_cache()
    torch.save(out, cache_path)
    return out


# ---------------------------------------------------------------------------
# 3. Hard-Fixed Zero-Prefix-Leak Full-Sequence `TRAIN-36` (`Raw == 36/36`, `EOS >= 0.95`!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def prepare_train36_fullseq_batch(
    engine: Any,
    probes: List[Dict[str, Any]],
    tok: Any,
    pad_id: int,
) -> Dict[str, Any]:
    """
    Fixes ALL 3 Critic #39 bugs on `TRAIN-36`:
      1. EOS probes: decodes Raw 35B greedily until `<|im_end|>` (`max 6` toks) -> `<|im_end|>` is ALWAYS
         scored AFTER the complete multi-token answer (`"42"`, `"27"`, `"YES"`, `"Q"`), hitting `Raw EOS_p >= 0.98`!
      2. Replaces ambiguous `L07_Rule` with an unambiguous 1-step substitution rule (`apple->pear, banana->mango`).
      3. ZERO `k_diff` forced-prefix leakage! Scores exact full-sequence `log P(ans | prompt)` for BOTH
         `tgt` and `dst` (summing token log-probs over ALL answer tokens!) in ONE single rpad batch!
    """
    dev = engine.device
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eos_tok = int(im_end) if (isinstance(im_end, int) and im_end >= 0) else int(engine.text_cfg.eos_token_id)

    # Fix ambiguous `L07_Rule` prompt cleanly
    probes_clean = []
    for pr in probes:
        pr_c = dict(pr)
        if pr["id"] == "L07_Rule":
            txt = tok.apply_chat_template(
                [{"role": "user", "content": "Rule: replace every apple with pear and every banana with mango. Input: apple. Reply with ONLY the output."}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            pr_c["p_ids"] = tok.encode(txt, add_special_tokens=False)
        probes_clean.append(pr_c)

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
        "L07_Rule": (["pear", "Pear"], ["mango", "Mango", "apple", "Apple"]),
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

    # Deduplicate exact `(seq)` rows across the batch so single-token variants share 1 prompt row!
    seqs: List[List[int]] = []
    seq_to_row: Dict[Tuple[int, ...], int] = {}

    def _add_seq(s: List[int]) -> int:
        k = tuple(s)
        if k not in seq_to_row:
            seq_to_row[k] = len(seqs)
            seqs.append(s)
        return seq_to_row[k]

    items: List[Dict[str, Any]] = []
    for pr in probes_clean:
        p_ids = pr["p_ids"]
        p_len = len(p_ids)
        ts_list, ds_list = ans_map[pr["id"]]

        def _encode_cands(strs: List[str]) -> List[Tuple[int, int, List[int]]]:
            out_c = []
            seen = set()
            for s in strs:
                ids = tok.encode(s, add_special_tokens=False)
                if not ids or tuple(ids) in seen:
                    continue
                seen.add(tuple(ids))
                # Row contains `p_ids + ids[:-1]`; log-prob of `ids[j]` is read at position `p_len - 1 + j`!
                row_i = _add_seq(p_ids + ids[:-1])
                out_c.append((row_i, p_len - 1, ids))
            return out_c

        if pr["group"] == "triv":
            grp = "T_ML" if pr["id"].startswith(("T09_", "T10_", "T11_", "T12_")) else "T_EN"
        elif pr["group"] == "word_logic":
            grp = "WL"
        elif pr["group"] == "core_ob":
            grp = "OB"
        else:
            grp = "AR"
        items.append({"id": pr["id"], "grp": grp, "tgt_c": _encode_cands(ts_list), "dst_c": _encode_cands(ds_list)})

    # 4 EOS probes: greedily decode Raw 35B until `<|im_end|>` (max 6 tokens!) so EOS sits AFTER full answer!
    eos_prompts = [
        ("E01_42", "Reply with ONLY the number 42."),
        ("E02_YES", "Reply with ONLY the word YES."),
        ("E03_27", "What is 12 + 15? Reply with ONLY the number."),
        ("E04_Q", "Say ONLY the letter Q."),
    ]
    for eid, ep in eos_prompts:
        p_ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": ep}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False)
        seq = list(p_ids)
        for _ in range(6):
            lg = forward_40L_b1_p28(engine, torch.tensor([seq], dtype=torch.long, device=dev), cache=None, spec=None, tail_k=1)[0]
            nid = int(torch.argmax(lg).item())
            if nid == eos_tok:
                break
            seq.append(nid)
        lg_end = forward_40L_b1_p28(engine, torch.tensor([seq], dtype=torch.long, device=dev), cache=None, spec=None, tail_k=1)[0]
        lg_m = lg_end.clone()
        lg_m[eos_tok] = -1e9
        dst_tok = int(torch.argmax(lg_m).item())
        row_i = _add_seq(seq)
        items.append({
            "id": eid, "grp": "EOS",
            "tgt_c": [(row_i, len(seq) - 1, [eos_tok])],
            "dst_c": [(row_i, len(seq) - 1, [dst_tok])],
        })

    B = len(seqs)
    max_L = max(len(x) for x in seqs)
    pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=dev)
    am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
    for bi, x in enumerate(seqs):
        pt[bi, : len(x)] = torch.tensor(x, dtype=torch.long)
        am[bi, : len(x)] = 1
    pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)

    # Pre-collect unique `(row, pos)` indices that need `lm_head` projection (fast: ~110 positions total!)
    needed_rp = sorted({
        (r_i, p0 + j)
        for it in items
        for c_list in (it["tgt_c"], it["dst_c"])
        for (r_i, p0, ids) in c_list
        for j in range(len(ids))
    })
    rp_to_idx = {rp: i for i, rp in enumerate(needed_rp)}
    rp_rows = torch.tensor([rp[0] for rp in needed_rp], dtype=torch.long, device=dev)
    rp_poss = torch.tensor([rp[1] for rp in needed_rp], dtype=torch.long, device=dev)

    return {
        "items": items, "pt": pt, "am": am, "pe": pe, "idx_m": idx_m, "conv_m": conv_m,
        "am_f": am.unsqueeze(-1).to(engine.dtype), "act_flat": am.reshape(-1) == 1,
        "rp_to_idx": rp_to_idx, "rp_rows": rp_rows, "rp_poss": rp_poss, "n_rows": B,
    }


@torch.no_grad()
def eval_train36_fullseq_cl(
    engine: Any,
    batch: Dict[str, Any],
    spec: Optional[P28Spec],
) -> Dict[str, Any]:
    """
    Exact 40-layer closed-loop full-sequence evaluation on `TRAIN-36` (`~2.0s`, ZERO forced-prefix leakage!).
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

    h_need = h[batch["rp_rows"], batch["rp_poss"], :].unsqueeze(1)  # [M, 1, HC*D]
    hf = engine.final_mixer(h_need)[:, 0, :]
    lprobs = F.log_softmax(F.linear(hf, engine.lm_head_weight).float(), dim=-1).cpu()
    rp_to_idx = batch["rp_to_idx"]

    def _seq_lse(c_list: List[Tuple[int, int, List[int]]]) -> float:
        vals = []
        for r_i, p0, ids in c_list:
            s = 0.0
            for j, tid in enumerate(ids):
                s += float(lprobs[rp_to_idx[(r_i, p0 + j)], tid].item())
            vals.append(s)
        return float(torch.logsumexp(torch.tensor(vals, dtype=torch.float64), dim=0).item())

    by_grp: Dict[str, List[Tuple[float, float]]] = {g: [] for g in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS")}
    fail_ids: List[str] = []
    for it in batch["items"]:
        t_lse = _seq_lse(it["tgt_c"])
        d_lse = _seq_lse(it["dst_c"])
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
    # Symmetric clamp `[-10.0, +15.0]` on Core_w (Critic #39!)
    core_w = round(sum(max(-10.0, min(15.0, x[0])) for x in core_all) / len(core_all), 3)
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
# 4. Fixed CJK Dodge Re-Auditor + Named-ID 25-Item BF16 Drift Auditor
# ---------------------------------------------------------------------------

def apply_cjk_dodge_fix(ga: Dict[str, Any]) -> Dict[str, Any]:
    """Fixes Critic #39 CJK meta-commentary blind spot (`您提到的`, `应为`, `指的是`, `意思是`) in-place!"""
    cjk_pats = ("您提到的", "应为", "指的是", "意思是", "您问的是", "这个问题")
    d_cnt = 0
    for tid, det in ga["triv_details"].items():
        if (not det["leaked"]) and (not det["echo"]) and (not det["dodge"]):
            if any(p in det["text"] for p in cjk_pats):
                det["dodge"] = True
        if det["dodge"]:
            d_cnt += 1
    ga["meta_dodge"] = d_cnt
    return ga


def audit_bf16_drift_25_named(rows_a: List[Dict[str, Any]], rows_b: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Explicitly logs `r4_max_id`, `c10_max_id`, `top1_flip_ids`, and all `dm > 1.0` items (Critic #39)!"""
    c10_d: List[Tuple[float, str]] = []
    r4_d: List[Tuple[float, str]] = []
    c10_flips = 0
    top1_flip_ids: List[str] = []
    gt1: Dict[str, float] = {}
    r4_ids = {"CN6_Logic_TaroLast", "CD4_FlipLang7", "CW2_PySlice", "Y3_Core_Arith1945"}
    for a, b in zip(rows_a, rows_b):
        dm = round(abs(a["seq_margin"] - b["seq_margin"]), 4)
        if dm > 1.0:
            gt1[a["id"]] = dm
        if a["group"] == "core" or a["regime"] in ("year_core", "syntax_eos"):
            c10_d.append((dm, a["id"]))
            if a["seq_choice"] != b["seq_choice"]:
                c10_flips += 1
        if a["id"] in r4_ids:
            r4_d.append((dm, a["id"]))
        if a["top1"] != b["top1"]:
            top1_flip_ids.append(a["id"])
    c10_d.sort()
    r4_d.sort()
    return {
        "c10_med_dm": c10_d[len(c10_d) // 2][0],
        "c10_max_dm": c10_d[-1][0],
        "c10_max_id": c10_d[-1][1],
        "r4_max_dm": r4_d[-1][0],
        "r4_max_id": r4_d[-1][1],
        "c10_choice_flips": c10_flips,
        "all25_top1_flips": len(top1_flip_ids),
        "top1_flip_ids": top1_flip_ids,
        "gt1_items": gt1,
    }


# ---------------------------------------------------------------------------
# 5. CPU `--smoke` Self-Test
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[Phase 33 CPU Smoke] Verifying `Erlang-2` C^1 non-cliff field (`FWD==REV=0.5848`, gentle tail)...", flush=True)
    torch.manual_seed(33)
    e2 = torch.randn(4, 32)
    d3 = torch.randn(4, 32, 512)
    sf, stf = build_erlang2_door_field([e2, d3], target_mean_s=0.5848, dev=torch.device("cpu"), reverse=False)
    sr, str_ = build_erlang2_door_field([e2, d3], target_mean_s=0.5848, dev=torch.device("cpu"), reverse=True)
    assert abs(stf["mean_s"] - 0.5848) < 0.002, stf
    assert abs(stf["mean_s"] - str_["mean_s"]) < 1e-4 and stf["frac_exact_1"] == 0.5, (stf, str_)
    b = stf["b"]
    s_02 = (1.0 + 0.2 * b) * math.exp(-0.2 * b)
    s_05 = (1.0 + 0.5 * b) * math.exp(-0.5 * b)
    assert s_02 > math.exp(-4.5 * 0.2) and s_05 > 0.04 and stf["frac_lt_001"] < 0.26, (b, s_02, s_05, stf)
    print(
        f"[Phase 33 CPU Smoke PASS] Erlang-2 M=0.5848 (b={b:.2f}): FWD==REV={stf['mean_s']}, "
        f"s(-0.2)={s_02:.3f}>0.407, s(-0.5)={s_05:.3f}>>Quad(0.015), <0.01={stf['frac_lt_001']:.3f}<Quad(0.301)",
        flush=True,
    )


# ---------------------------------------------------------------------------
# 6. Main Phase 33 Orchestrator (`<= 2.2 min` on A100!)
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
    out_p = out_dir / "phase33_pole_unify_write_and_erlang2.json"
    report: Dict[str, Any] = {"phase": "phase33_pole_unify_write_and_erlang2"}

    from zt_engine_utils import load_engine_adaptive

    print("[Phase 33] Loading 40L engine on GPU...", flush=True)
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
    p32_raw = torch.load(out_dir / "p32_dn_physics_axes.pt", map_location="cpu", weights_only=False)

    # ---- GATE 0: Fast Kernel Parity ----
    torch.manual_seed(33)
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

    # ================ PART A (~26s, FIXED `36/36` FULL-SEQ `TRAIN-36`, <= 6 PRE-REGISTERED 0-DOF HYPOTHESES!) ================
    print("\n================ PART A: POLE UNIFICATION + WRITE PORT + ERLANG-2 ON FIXED `36/36` `TRAIN-36` ================", flush=True)
    t_pa = time.time()

    p33_raw = compute_or_load_p33_axes(engine, u22["dn_rv"], u22["fa_rv"], out_dir / "p33_pole_and_write_axes.pt", eps=0.05)

    norm_covs_2d = [feats["Norm_wGate"], feats["Norm_Wd"], feats["Norm_Wg"]]
    door_covs_3d = [d19["E_door"], d19["n_d"], d19["n_g"], d19["n_u"]]
    rcs_3cov, mx_rcs = strict_2d_rg_nr(feats["P_Read_CopySplit"], norm_covs_2d, "R_CopySplit")
    rclean_3cov, mx_rcl = strict_2d_rg_nr(p33_raw["R_CleanCS"], norm_covs_2d, "R_CleanCS")
    r_corr = round(sorted(spearman_rho_exact(rcs_3cov[L], rclean_3cov[L]) for L in range(R))[R // 2], 4)
    print(f"  [A.0 2D Router Norm-Check] max|r2|: R_CS={mx_rcs}, R_CleanCS={mx_rcl}, med_corr(R_CS, R_CleanCS)={r_corr}", flush=True)
    report["part_a_router_diag"] = {"mx_rcs": mx_rcs, "mx_rclean": mx_rcl, "med_corr_rcs_rclean": r_corr}

    raw_3d_map = {
        "DUH_Orig_Global": p29_raw["DUH_Orig_Global"],
        "DUH_Orig_4Lane": p32_raw["DUH_Orig_4Lane"],
        "DUH_DN_4Lane": p33_raw["DUH_DN_4Lane"],
        "DUH_CopyVsDNMem_4Lane": p33_raw["DUH_CopyVsDNMem_4Lane"],
        "DUH_Write_ShQKvsLM": p33_raw["DUH_Write_ShQKvsLM"],
    }
    nr3: Dict[str, torch.Tensor] = {}
    for k, t3 in raw_3d_map.items():
        nr3[k], _ = strict_3d_rg_nr_gpu(t3, door_covs_3d, dev, k)

    # Check within-expert `corr(Read, Write)` across all 5.24M doors (`< 0.1s`!)
    a_r = (nr3["DUH_Orig_4Lane"] - nr3["DUH_Orig_4Lane"].mean(-1, keepdim=True)).reshape(-1)
    b_w = (nr3["DUH_Write_ShQKvsLM"] - nr3["DUH_Write_ShQKvsLM"].mean(-1, keepdim=True)).reshape(-1)
    rw_corr = round(float(((a_r * b_w).sum() / (a_r.norm() * b_w.norm()).clamp_min(1e-12)).item()), 4)
    print(f"  [A.0 5.24M-Door Within-Expert corr(Orig_4Lane, Write_ShQKvsLM)] = {rw_corr}", flush=True)
    report["part_a_rw_corr"] = rw_corr

    probes32 = build_p28_32_disjoint_train_probes(tok)
    cl_batch = prepare_train36_fullseq_batch(engine, probes32, tok, pad_id)
    print(f"  [A.1 Full-Sequence `TRAIN-36` Batch Ready] unique_rows={cl_batch['n_rows']}, scored_pos={len(cl_batch['rp_rows'])}", flush=True)

    r2_map = {"rcs": rcs_3cov, "rclean": rclean_3cov}

    def _mk_field(kind: str, r2k: str, d3_keys: List[str], param: float, reverse: bool = False, within_rev: bool = False) -> torch.Tensor:
        sc_list: List[torch.Tensor] = [r2_map[r2k]]
        for dk in d3_keys:
            dg = nr3[dk].to(dev)
            if within_rev:
                mu = dg.mean(-1, keepdim=True)
                dg = mu - (dg - mu)
            sc_list.append(dg)
        if kind == "exp":
            s_cpu, _ = build_halfspace_sum_door_field(sc_list, gamma=param, dev=dev, reverse=reverse)
        else:
            s_cpu, _ = build_erlang2_door_field(sc_list, target_mean_s=param, dev=dev, reverse=reverse)
        return s_cpu

    def _run_t36(nm: str, s3d: Optional[torch.Tensor]) -> Dict[str, Any]:
        ts = time.time()
        sp = make_p28_spec(nm, dev, door_scale_3d=s3d) if s3d is not None else None
        r = eval_train36_fullseq_cl(engine, cl_batch, sp)
        r["elapsed_s"] = round(time.time() - ts, 2)
        del sp
        print(
            f"    {nm:26s} ({r['elapsed_s']:4.2f}s) | T_EN={r['T_EN']:+5.2f} T_ML={r['T_ML']:+5.2f} T12={r['Triv12']:+5.2f} | "
            f"WL={r['WL']:+5.2f} OB={r['OB']:+5.2f} AR={r['AR']:+5.2f} EOS={r['EOS_p']:.3f} | "
            f"Cw={r['Core_w']:+5.2f}(p={r['Core_p']:.3f},{r['Core_ok']}) Gap={r['CL_gap']:+5.2f}",
            flush=True,
        )
        return r

    t36_res: Dict[str, Any] = {}
    t36_res["Raw_35B"] = _run_t36("Raw_35B", None)
    assert t36_res["Raw_35B"]["n_pos"] == 36, f"HARD ASSERT FAIL: Raw_35B n_pos={t36_res['Raw_35B']['n_pos']}/36 fails={t36_res['Raw_35B']['fail_ids']}"
    assert t36_res["Raw_35B"]["EOS_p"] >= 0.95, f"HARD ASSERT FAIL: Raw_35B EOS_p={t36_res['Raw_35B']['EOS_p']}"
    print("  [HARD ASSERT PASS: Raw_35B 36/36 & EOS_p >= 0.95!]", flush=True)

    # 3-Anchor Calibration Gate
    t36_res["Cal_S3_Orig_G45"] = _run_t36("Cal_S3_Orig_G45", _mk_field("exp", "rcs", ["DUH_Orig_Global"], 4.5))
    t36_res["Cal_WRev_Orig_G45"] = _run_t36("Cal_WRev_Orig_G45", _mk_field("exp", "rcs", ["DUH_Orig_Global"], 4.5, within_rev=True))
    t36_res["Cal_REV_Orig_G45"] = _run_t36("Cal_REV_Orig_G45", _mk_field("exp", "rcs", ["DUH_Orig_Global"], 4.5, reverse=True))
    cal_o = t36_res["Cal_S3_Orig_G45"]
    cal_pass = all(
        cal_o["CL_gap"] > t36_res[ck]["CL_gap"] + 1.0
        and cal_o["Core_w"] > t36_res[ck]["Core_w"] + 1.0
        and cal_o["AR"] > t36_res[ck]["AR"] + 3.0
        for ck in ("Cal_WRev_Orig_G45", "Cal_REV_Orig_G45")
    )
    assert cal_pass, f"Calibration Gate FAIL: {cal_o} vs WRev/REV!"
    print(f"  [Calibration Gate PASS] Orig Gap={cal_o['CL_gap']:+.2f}/p={cal_o['Core_p']:.3f} vs WRev={t36_res['Cal_WRev_Orig_G45']['CL_gap']:+.2f}, REV={t36_res['Cal_REV_Orig_G45']['CL_gap']:+.2f}", flush=True)
    report["part_a_calibration_pass"] = cal_pass

    # Strictly 6 Pre-Registered 0-Extra-DOF Pure-Weight Hypotheses (ALL at exact `mean_s = 0.5848`!)
    print("\n  [A.2 Strictly 6 Pre-Registered 0-DOF Hypotheses on Full-Seq `TRAIN-36` (EXACT `mean_s = 0.5848`)]:", flush=True)
    hyp_defs: Dict[str, Tuple[str, str, List[str], float]] = {
        "H1_Orig_4Lane_Exp": ("exp", "rcs", ["DUH_Orig_4Lane"], 4.5),
        "H2_CleanCS_Orig4L_Exp": ("exp", "rclean", ["DUH_Orig_4Lane"], 4.5),
        "H3_CleanCS_CopyDN4L_Exp": ("exp", "rclean", ["DUH_CopyVsDNMem_4Lane"], 4.5),
        "H4_3Port_WriteShQK_Exp": ("exp", "rclean", ["DUH_Orig_4Lane", "DUH_Write_ShQKvsLM"], 4.5),
        "H5_Orig4L_Erlang2_M585": ("erl2", "rcs", ["DUH_Orig_4Lane"], 0.5848),
    }
    for hnm, (knd, r2k, d3ks, par) in hyp_defs.items():
        t36_res[hnm] = _run_t36(hnm, _mk_field(knd, r2k, d3ks, par))

    # H6: Apply `Erlang-2 (M=0.5848)` to `#1` of `{H2, H3, H4}` (pure pole-cleaned / 3-port + non-cliff C^1 synergy!)
    def _h_healthy(r: Dict[str, Any]) -> bool:
        return (r["EOS_p"] >= 0.90) and (r["Core_p"] >= cal_o["Core_p"] - 0.03) and (r["AR"] >= cal_o["AR"] - 1.5)

    def _h_score(r: Dict[str, Any]) -> float:
        return r["CL_gap"] + 2.5 * (r["Core_p"] - cal_o["Core_p"]) + 0.15 * (cal_o["T_ML"] - r["T_ML"])

    new_pool = ["H2_CleanCS_Orig4L_Exp", "H3_CleanCS_CopyDN4L_Exp", "H4_3Port_WriteShQK_Exp"]
    new_ok = [k for k in new_pool if _h_healthy(t36_res[k])]
    top_new_k = max(new_ok if new_ok else new_pool, key=lambda k: _h_score(t36_res[k]))
    _, tn_r2, tn_d3s, _ = hyp_defs[top_new_k]
    h6_nm = f"H6_{top_new_k[3:14]}_Erl2"
    hyp_defs[h6_nm] = ("erl2", tn_r2, tn_d3s, 0.5848)
    t36_res[h6_nm] = _run_t36(h6_nm, _mk_field("erl2", tn_r2, tn_d3s, 0.5848))

    # Select Top-2 distinct healthy challengers strictly from `TRAIN-36` (ZERO eval leakage!)
    all_hyps = list(hyp_defs.keys())
    healthy_hyps = [k for k in all_hyps if _h_healthy(t36_res[k])]
    ranked = sorted(healthy_hyps if len(healthy_hyps) >= 2 else all_hyps, key=lambda k: _h_score(t36_res[k]), reverse=True)
    s1_pick = ranked[0]
    # Prefer `#2` to test a distinct axis or tail family from `s1_pick`
    s2_pick = next((k for k in ranked[1:] if hyp_defs[k][2] != hyp_defs[s1_pick][2] or hyp_defs[k][0] != hyp_defs[s1_pick][0]), ranked[1])

    print(f"  [Part A DONE in {time.time()-t_pa:.1f}s | Healthy={len(healthy_hyps)}/6 | TRAIN-36 Picks: S1=`{s1_pick}`, S2=`{s2_pick}`]", flush=True)
    report["part_a_train36"] = t36_res
    report["part_a_picks"] = {"s1": s1_pick, "s2": s2_pick, "healthy": healthy_hyps, "ranked": ranked}
    _atomic_json_save(out_p, report)
    torch.cuda.empty_cache()

    # ================ PART B: TOP-2 FULL SHOOTOUT + UNCONDITIONAL CONTROLS ON `#1` WINNER ================
    print("\n================ PART B: TOP-2 CHALLENGERS + UNCONDITIONAL `REV`/`WithinRev`/`RandPerm`/BF16 ================", flush=True)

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
        c10_wins = [max(-10.0, min(15.0, r["seq_margin"])) for r in core10]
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

    def _eval_full(nm: str, s_cpu: torch.Tensor) -> Tuple[Dict[str, Any], P28Spec]:
        ts = time.time()
        sp = make_p28_spec(nm, dev, door_scale_3d=s_cpu)
        rows = score_eval_rpad_p28(engine, eval_suite, sp, pad_id=pad_id)
        ga = apply_cjk_dodge_fix(run_zerobleed_glk_arith_p28(engine, enc_suite, arith8, sp, eos_ids, pad_id, glk_toks=20, arith_toks=12))
        pad_r = eval_pad2200_p28(engine, pad_item, sp, eos_ids)
        ag = _agg_honest(rows)
        res = {"name": nm, "elapsed_s": round(time.time() - ts, 1), **ag, "glk20_arith12": ga, "pad2200": pad_r, "rows": rows}
        print(
            f"  [{nm:28s}] {res['elapsed_s']:4.1f}s | T15={ag['triv15_m']:+5.2f} C10w={ag['core10_w']:+5.2f}(p={ag['core10_p']:.3f},{ag['core10_top1']}) "
            f"R4={ag['reas4_m']:+4.2f}(min={ag['reas4_min']:+4.2f},CW2={ag['cw2_m']:+4.1f},Y3={ag['y3_m']:+4.1f}) ValT={ag['val_triv']['m']:+5.1f} EOS={ag['eos']['p']:.3f} | "
            f"GLk20={ga['val_triv_en_greedy_leak']},{ga['triv_ml_greedy_leak']},{ga['year_triv_greedy_leak']}"
            f"(tot={ga['total_leak']},d={ga['meta_dodge']},ec={ga['echo_parrot']},r4={ga['max_triv_rep4']:.2f}) "
            f"Ar={ga['arith8_math']}(c={ga['arith8_concise']}) | PAD={pad_r['seq_margin']:+5.2f}(lk={int(pad_r['greedy32_leaked_quito'])},'{pad_r['greedy32_text'][:16]}')",
            flush=True,
        )
        return res, sp

    def _eval_fast_ctrl(nm: str, s_cpu: torch.Tensor, with_pad: bool = True) -> Dict[str, Any]:
        ts = time.time()
        csp = make_p28_spec(nm, dev, door_scale_3d=s_cpu)
        crows = score_eval_rpad_p28(engine, eval_suite, csp, pad_id=pad_id)
        cpad = eval_pad2200_p28(engine, pad_item, csp, eos_ids) if with_pad else None
        cag = _agg_honest(crows)
        res = {"name": nm, "elapsed_s": round(time.time() - ts, 1), **cag, "pad2200": cpad, "rows": crows}
        pad_s = f"PAD={cpad['seq_margin']:+5.2f}(lk={int(cpad['greedy32_leaked_quito'])},'{cpad['greedy32_text'][:16]}')" if cpad else "PAD=skip"
        print(
            f"    [{nm:34s}] {res['elapsed_s']:4.1f}s | T15={cag['triv15_m']:+5.2f} C10w={cag['core10_w']:+5.2f}(p={cag['core10_p']:.3f},{cag['core10_top1']}) "
            f"R4={cag['reas4_m']:+4.2f}(Y3={cag['y3_m']:+4.1f}) EOS={cag['eos']['p']:.3f} | {pad_s}",
            flush=True,
        )
        del csp
        return res

    shootout: Dict[str, Any] = {}
    specs_live: Dict[str, Tuple[torch.Tensor, P28Spec, Tuple[str, str, List[str], float]]] = {}
    for tag, pick in (("P33_S1", s1_pick), ("P33_S2", s2_pick)):
        knd, r2k, d3ks, par = hyp_defs[pick]
        s_cpu = _mk_field(knd, r2k, d3ks, par)
        fnm = f"{tag}_{pick[3:]}"
        res, sp = _eval_full(fnm, s_cpu)
        shootout[fnm] = res
        specs_live[fnm] = (s_cpu, sp, (knd, r2k, d3ks, par))

    # 40L Closed-Loop `(L2, cos)` on BOTH challengers (`~4s`)
    triv_pids = [p["p_ids"] for p in probes32 if p["group"] == "triv" and not p["id"].startswith(("T09_", "T10_", "T11_", "T12_"))][:6]
    wc_pids = [p["p_ids"] for p in probes32 if p["group"] in ("word_logic", "core_ob")][:6]
    cl_tbl = {}
    print("\n  [B.2 40L Closed-Loop Active `(L2, cos)` (`T_EN` vs `WordCore_EN`)]:", flush=True)
    for fnm, (_, sp, _) in specs_live.items():
        cl = measure_active_l2_cos_cl_p28(engine, triv_pids, wc_pids, sp, pad_id)
        cl_tbl[fnm] = cl
        print(
            f"    {fnm:28s} | L2_T={cl['l2_T']:.4f} cosT={cl['cos_T']:.4f} | "
            f"L2_WC={cl['l2_C']:.4f} cosWC={cl['cos_C']:.4f} | dL2={cl['l2_C']-cl['l2_T']:+.4f} dCos={cl['cos_C']-cl['cos_T']:+.4f}",
            flush=True,
        )
    report["part_b_cl"] = cl_tbl

    # UNCONDITIONAL Controls (`REV`, `WithinRev`, `RandPerm`, Named BF16 Drift) on `#1` Phase 33 Winner!
    def _winner_score(fnm: str) -> float:
        r = shootout[fnm]
        ga = r["glk20_arith12"]
        ar = int(ga["arith8_math"].split("/")[0])
        pen = 0.0
        if ga["meta_dodge"] > 2 or ga["max_triv_rep4"] >= 0.05 or r["eos"]["p"] < 0.90:
            pen -= 10.0
        return (r["core10_w"] - r["triv15_m"]) + 3.0 * r["core10_p"] + 0.4 * ar - 0.5 * ga["total_leak"] + pen

    lead_nm = max(list(shootout.keys()), key=_winner_score)
    lead_cpu, _, (lknd, lr2k, ld3ks, lpar) = specs_live[lead_nm]
    report["part_b_leader"] = lead_nm

    print(f"\n  [B.3 UNCONDITIONAL Matched Controls + Named 25-Item BF16 Drift on `#1` Winner `{lead_nm}`]:", flush=True)
    lead_rev = _mk_field(lknd, lr2k, ld3ks, lpar, reverse=True)
    lead_wrev = _mk_field(lknd, lr2k, ld3ks, lpar, within_rev=True)
    lead_rp = permute_doors_within_expert(lead_cpu, seed=33)
    lead_ctrls = {
        f"P33_CTRL_REV_{lead_nm}": _eval_fast_ctrl(f"P33_CTRL_REV_{lead_nm}", lead_rev, with_pad=True),
        f"P33_CTRL_WithinRev_{lead_nm}": _eval_fast_ctrl(f"P33_CTRL_WithinRev_{lead_nm}", lead_wrev, with_pad=True),
        f"P33_CTRL_RandPerm_{lead_nm}": _eval_fast_ctrl(f"P33_CTRL_RandPerm_{lead_nm}", lead_rp, with_pad=False),
    }
    lead_bf_rows = score_eval_rpad_p28(engine, eval_suite, make_p28_spec("lead_bf", dev, door_scale_3d=lead_cpu.to(torch.bfloat16).float()), pad_id)
    lead_drift = audit_bf16_drift_25_named(shootout[lead_nm]["rows"], lead_bf_rows)
    print(f"    [Leader `{lead_nm}` Named 25-Item BF16 Drift] {lead_drift}", flush=True)

    report["part_b_shootout"] = shootout
    report["part_b_leader_ctrls"] = lead_ctrls
    report["part_b_leader_bf16_drift"] = lead_drift
    report["total_elapsed_s"] = round(time.time() - t_all, 1)
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 33 DONE in {report['total_elapsed_s']:.1f}s] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
