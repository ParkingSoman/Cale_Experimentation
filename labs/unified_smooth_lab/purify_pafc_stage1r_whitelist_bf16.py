#!/usr/bin/env python3
r"""
Phase 1 Stage 1R-A — Zero-Trivia Whitelist Shrinkage (`g_i = h_i / (h_i + tau_L + lam * d_i)`),
                     `R2 (SupportMask)` vs `R3 (Pure Whitelist lam=0)` vs `R4 (Hybrid)` vs `R5 (Pure-H)`
                     + All 3 Astra §4 Matched Controls (`StratRand`, `RevRank`, `UnifEnergy`)
===========================================================================================================
Directly executes Astra 6.3's highest-priority Stage 1R mechanism experiment (`~4–5 min` on warm H100 daemon!):
  1. **STEP 1R-0 (Zero-Edit Coverage & Energy Audit):**
     Measures exact `(h==0, d==0)`, `(h==0, d>0)`, `(h>0, d==0)`, `(h>0, d>0)` fractions and positive `h`
     quantiles across all 35 `MoE L04–38` layers BEFORE modifying any weights!
  2. **STEP 1R-1 (6-Arm Mechanism Isolation on Frozen `H`, `MoE L04–38`, ZERO DN/FA/Epistemic Edits!):**
     - `R0_Sh050`: `sh050` parent (no MoE edit)
     - `R1_Blacklist_l12`: Existing blacklist incumbent (`cov < tau -> 1`, `lam=12`)
     - `R2_SupportMask`: Exact support mask `g_i = 1[h_i > 0]`
     - `R3_Whitelist_l0`: Pure protected-only continuous shrinkage `g_i = h_i / (h_i + c_prior * med_pos(h))`
       across `c_prior in {1e-4, 1e-3, 1e-2, 1e-1, 1.0}` (**ZERO trivia supervision!**)
     - `R4_Hybrid_l12`: Whitelist + trivia supervision `g_i = h_i / (h_i + c_prior * med_pos(h) + 12 * d_i)`
       across `c_prior in {1e-3, 1e-2, 1e-1, 1.0}`
     - `R5_PureH_L04_38` & `R5_PureH_L00_38`: Extreme `g_i = 0` everywhere (`W' = H H^T W`, rank-244 pure-H!)
  3. **STEP 1R-2 (All 3 Astra §4 Matched Controls at Best `R3` Strength):**
     - `CTRL_StratRand_s1` & `CTRL_StratRand_s2`: Random permutation of `g_i` within layer + `||P w_i||` norm strata!
     - `CTRL_RevRank`: Reversed protected-energy rank (same gate histogram per layer!)
     - `CTRL_UnifEnergy`: Uniform constant `g_L` per layer matching exact `D_L = sum_i h_i (1 - g_i)^2 ||P w_i||^2`!
  4. **STEP 1R-3 (Disjoint Dev Firewall + Passive Mechanism X-Ray on Frozen Endpoints & Controls):**
     Selects purely on Disjoint Dev (`DevM`, `Gate0`, `Dev Keep`, `ML_Flu`), then logs passive `Irred/EOS/T_EN/T_ML/Num4/EC`
     on the frozen mechanism endpoints + controls to verify true protected-only energy separation!

Pure unquantized BF16, `PLE=OFF`, `TF32=False`, `det==0.0`, `no_dc==0.0`, frozen Phase-0 graders
(`sha=d06734814ecaaabc`), ZERO SGD, ZERO quantization, ZERO Room-4 exposure!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
for _p in (
    str(SCRIPT_DIR),
    str(LAB_DIR / "vector_purify_lab"),
    str(LAB_DIR / "zero_text_stream"),
    str(LAB_DIR / "local_mac_lab"),
    str(LAB_DIR / "geometry_canvas"),
    str(LAB_DIR / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from bf16_fast_engine import (  # noqa: E402
    PhaseRunner,
    Qwen4BF16Engine,
    enforce_exact_det,
)
from purify_pafc_stage1d_bf16 import (  # noqa: E402
    build_ponly_layer_cfg,
    compute_p_wnorm2_gpu_cached,
    eval_diag_2x2_and_forced_prefix,
)
from purify_pafc_stage1f_bf16 import (  # noqa: E402
    StaticFoldedPAFCContextV3,
    eval_4cell_numeric_batch,
    eval_stage1f_independent_dev,
)
from purify_pafc_stage1i_bf16 import (  # noqa: E402
    apply_stage1i_static_fold,
    eval_entity_copy_12,
)
from purify_pafc_stage1j_bf16 import (  # noqa: E402
    build_stage1j_families,
    harvest_stage1j_l00_38,
)
from purify_pafc_stage1o_part1_bf16 import eval_ml_abstain_fluency_check  # noqa: E402
from purify_pafc_stage1o_rev2_bf16 import eval_tml_branch_diagnostic  # noqa: E402
from purify_pafc_stage1p_unified_bf16 import eval_dev_factual_margins  # noqa: E402
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402
from us_worker_daemon import sha256_file  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Exact Whitelist Shrinkage Gate & All 3 Astra §4 Matched Controls
# ---------------------------------------------------------------------------

def compute_whitelist_gate_f64(
    mean_a2_prot: torch.Tensor,    # [N] protected mean a^2 per neuron
    p_wnorm2: torch.Tensor,        # [N] ||P w_i||_2^2 per neuron
    da2_max_dom: Optional[torch.Tensor],  # [N] optional max-over-domains da2_rn (None if lam == 0)
    *,
    mode: str,                     # support_mask | whitelist | pure_h | strat_rand | rev_rank | unif_energy
    c_prior: float = 0.01,
    lam: float = 0.0,
    seed: int = 17,
    n_strata: int = 8,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Computes exact separable quadratic-regularized P-only gate `g_i in [0, 1]` and matched controls:
      - `support_mask` (R2): `g_i = 1[h_i > 0]`
      - `whitelist` (R3/R4): `g_i = h_i / (h_i + c_prior * med_pos(h) + lam * d_i)` (with `h_i == 0 -> 0.0`!)
      - `pure_h` (R5):       `g_i = 0.0` everywhere (`W' = H H^T W`)
      - `strat_rand`:        random permutation of `whitelist` `g_i` within `n_strata` `||P w_i||^2` norm strata!
      - `rev_rank`:          reversed `h_i` rank within `n_strata` `||P w_i||^2` norm strata (exact same histogram!)
      - `unif_energy`:       constant `g_L` matching exact `D_L = sum_i h_i (1 - g_i)^2 ||P w_i||^2`!
    """
    a2 = mean_a2_prot.detach().double().reshape(-1).clamp_min(0.0)
    pw = p_wnorm2.detach().double().reshape(-1).clamp_min(0.0)
    h = a2 * pw  # expected protected P-output energy per neuron
    d = (da2_max_dom.detach().double().reshape(-1).clamp_min(0.0) * pw) if (da2_max_dom is not None and lam > 0.0) else torch.zeros_like(h)

    pos_h = h[h > 0.0]
    assert pos_h.numel() > 0, "Measurement failure: layer has zero positive protected activation energy!"
    med_h = float(torch.median(pos_h).item())

    if mode == "pure_h":
        g = torch.zeros_like(h)
    elif mode == "support_mask":
        g = (h > 0.0).double()
    else:
        tau_L = float(c_prior) * med_h
        denom = h + tau_L + float(lam) * d
        g_base = torch.where(h > 0.0, h / denom.clamp_min(1e-30), torch.zeros_like(h)).clamp(0.0, 1.0)
        if mode == "whitelist":
            g = g_base
        elif mode == "unif_energy":
            # Exact Astra §4 uniform attenuation matching D_L = sum_i h_i (1 - g_i)^2 (note h_i already includes pw!)
            # Actually Astra's D_L = sum_i a2_i (1 - g_i)^2 pw_i = sum_i h_i (1 - g_i)^2!
            # For constant g_L: (1 - g_L)^2 * sum_i h_i = sum_i h_i (1 - g_base_i)^2
            d_base = float((h * ((1.0 - g_base) ** 2)).sum().item())
            h_tot = float(h.sum().item()) + 1e-30
            drop_u = math.sqrt(max(0.0, min(1.0, d_base / h_tot)))
            g = torch.full_like(h, 1.0 - drop_u)
        elif mode in ("strat_rand", "rev_rank"):
            # Stratified by ||P w_i||^2 quantiles so norm distribution is strictly matched!
            g = torch.empty_like(g_base)
            ord_pw = torch.argsort(pw)
            N = int(h.shape[0])
            gen = torch.Generator(device="cpu").manual_seed(int(seed))
            for s in range(n_strata):
                i0 = (s * N) // n_strata
                i1 = ((s + 1) * N) // n_strata
                idx = ord_pw[i0:i1]
                gs = g_base[idx]
                if mode == "strat_rand":
                    perm = torch.randperm(int(idx.shape[0]), generator=gen)
                    g[idx] = gs[perm]
                else:
                    # Reverse h_i rank inside stratum: smallest h gets largest g!
                    hs = h[idx]
                    ord_h_asc = torch.argsort(hs, descending=False)
                    gs_desc = torch.sort(gs, descending=True).values
                    g_rev = torch.empty_like(gs)
                    g_rev[ord_h_asc] = gs_desc
                    g[idx] = g_rev
        else:
            raise ValueError(f"Unknown mode: {mode}")

    d_energy = float((h * ((1.0 - g) ** 2)).sum().item())
    h_tot = float(h.sum().item()) + 1e-30
    return g.float(), {
        "mean_g": round(float(g.mean().item()), 5),
        "frac_lt_05": round(float((g < 0.5).float().mean().item()), 5),
        "frac_lt_01": round(float((g < 0.1).float().mean().item()), 5),
        "prot_D_frac": round(d_energy / h_tot, 6),
    }


def _dom_max_da2(da2_mat: torch.Tensor, dom_groups: Dict[str, List[int]]) -> torch.Tensor:
    da = da2_mat.detach().double()
    out = torch.zeros(int(da.shape[0]), dtype=torch.float64)
    for idxs in dom_groups.values():
        if idxs:
            out = torch.maximum(out, da[:, idxs].mean(dim=1))
    return out.clamp_min(0.0)


# ---------------------------------------------------------------------------
# 2. Main Stage 1R-A Experiment (~4–5 min on Warm H100 Daemon!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_stage1r(cache_dir: Path, out_dir: Path, scan_repo: bool = False) -> None:
    t0 = time.time()
    enforce_exact_det(0)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 102, flush=True)
    print("PHASE 1 STAGE 1R-A — ZERO-TRIVIA WHITELIST SHRINKAGE (`R2 vs R3 vs R4 vs R5`) + ASTRA §4 CONTROLS", flush=True)
    print("=" * 102, flush=True)

    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir)
    tok = engine.tokenizer
    _, ke_fams, _ = build_stage1j_families(tok, scan_repo=scan_repo)
    grader_sha = sha256_file(SCRIPT_DIR / "qwen4_protocol_and_graders.py")[:16]
    assert grader_sha == "d06734814ecaaabc"

    L04_38 = list(range(4, 39))
    L00_38 = list(range(39))
    folder = StaticFoldedPAFCContextV3(engine, moe_layers=list(range(40)), dn_layers=[], sh_layers=(0, 1, 2, 3))
    parent_sh = {0: 0.50, 1: 0.25, 2: 0.0, 3: 0.0}

    # Load cached tensors in ~0.5s!
    harv_old = harvest_stage1j_l00_38(engine, runner, ke_fams, L04_38, out_dir / "_cached_stage1k_l04_38_p0375.pt")
    harv_1p = torch.load(out_dir / "_cached_stage1p_moe_l00_39_sym_cc_p0375.pt", map_location="cpu", weights_only=False)
    q_prot = torch.load(out_dir / "_cached_stage1q_digit_prot_40l_p0375.pt", map_location="cpu", weights_only=False)

    dom_groups_50: Dict[str, List[int]] = {}
    for i, f in enumerate(ke_fams):
        dom_groups_50.setdefault(f["domain_group"], []).append(i)

    # Freeze `H_40_q` (digit-complete + 6-lang clean `H`) and `mean_a2_q` (366 seqs, digit-complete!)
    H_map_39 = {L: q_prot["H_40_q"][L] for L in L00_38}
    H_map_35 = {L: q_prot["H_40_q"][L] for L in L04_38}
    pw_39 = compute_p_wnorm2_gpu_cached(engine, L00_38, H_map_39, harv_1p["wnorm2_40"])
    da_max_35 = {L: _dom_max_da2(harv_old["da2_rn_aligned"][L], dom_groups_50) for L in L04_38}

    # --- STEP 1R-0: Zero-Edit Coverage & Energy Audit (Astra §1 Required First Measurement!) ---
    print("\n--- [STEP 1R-0] Zero-Edit Neuron Coverage & Energy Audit (`L04–38`, 131,072 neurons/layer) ---", flush=True)
    cov_audit: Dict[str, Any] = {}
    f_00, f_0p, f_p0, f_pp = [], [], [], []
    q_list = []
    for L in L04_38:
        h = q_prot["mean_a2_q"][L].double().reshape(-1) * pw_39[L].double().reshape(-1)
        d = da_max_35[L] * pw_39[L].double().reshape(-1)
        N = float(h.numel())
        r00 = float(((h <= 0) & (d <= 0)).sum().item()) / N
        r0p = float(((h <= 0) & (d > 0)).sum().item()) / N
        rp0 = float(((h > 0) & (d <= 0)).sum().item()) / N
        rpp = float(((h > 0) & (d > 0)).sum().item()) / N
        f_00.append(r00); f_0p.append(r0p); f_p0.append(rp0); f_pp.append(rpp)
        ph = h[h > 0]
        qs = torch.quantile(ph, torch.tensor([0.01, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99], dtype=torch.float64)).tolist()
        q_list.append(qs)
        if L in (4, 12, 20, 28, 36, 38):
            print(f"  [L{L:02d}] h=0,d=0:{r00*100:5.2f}% | h=0,d>0:{r0p*100:5.2f}% | h>0,d=0:{rp0*100:5.2f}% | h>0,d>0:{rpp*100:5.2f}% | pos_h p10={qs[1]:.2e} p50={qs[3]:.2e} p90={qs[5]:.2e} p99={qs[6]:.2e}", flush=True)
    cov_audit = {
        "mean_frac_h0_d0": round(sum(f_00) / len(f_00), 4),
        "mean_frac_h0_dp": round(sum(f_0p) / len(f_0p), 4),
        "mean_frac_hp_d0": round(sum(f_p0) / len(f_p0), 4),
        "mean_frac_hp_dp": round(sum(f_pp) / len(f_pp), 4),
    }
    print(f"  [SUMMARY L04–38] {cov_audit}", flush=True)

    raw_g0 = runner.verify_gate0(hooks=None, exact_m1=True)["breakdown"]
    raw_t36 = runner.eval_train36(hooks=None, exact_m1=True)
    raw_hfin_norms = raw_t36.get("h_fin_norms")

    # Helper to build MoE dual cfg dict (`g_H = 1.0`, strict P-only!)
    def _build_arm_cfg(layers_use: Sequence[int], mode: str, c_prior: float = 0.0, lam: float = 0.0, seed: int = 17) -> Tuple[Dict[int, Dict[str, Any]], Dict[str, float]]:
        mc = {}
        mg, fl5, fl1, pdf = [], [], [], []
        for L in layers_use:
            if mode == "blacklist":
                bc = build_ponly_layer_cfg(engine, L, H_map_39[L], harv_1p["wnorm2_40"][L], q_prot["mean_a2_q"][L], [harv_old["da2_rn_aligned"][L]], dom_groups_50, lam, p_wnorm2_cached=pw_39[L])
                g_P = bc["g_moe"].reshape(-1)
                h = q_prot["mean_a2_q"][L].double().reshape(-1) * pw_39[L].double().reshape(-1)
                d_en = float((h * ((1.0 - g_P.double()) ** 2)).sum().item()) / (float(h.sum().item()) + 1e-30)
                dg = {"mean_g": round(float(g_P.mean().item()), 5), "frac_lt_05": round(float((g_P < 0.5).float().mean().item()), 5), "frac_lt_01": round(float((g_P < 0.1).float().mean().item()), 5), "prot_D_frac": round(d_en, 6)}
            else:
                g_P, dg = compute_whitelist_gate_f64(q_prot["mean_a2_q"][L], pw_39[L], da_max_35.get(L), mode=mode, c_prior=c_prior, lam=lam, seed=seed + L)
            mc[L] = {"g_P": g_P, "g_H": torch.ones_like(g_P), "H": H_map_39[L]}
            mg.append(dg["mean_g"]); fl5.append(dg["frac_lt_05"]); fl1.append(dg["frac_lt_01"]); pdf.append(dg["prot_D_frac"])
        return mc, {
            "mean_g": round(sum(mg) / len(mg), 4),
            "frac_lt_05": round(sum(fl5) / len(fl5), 4),
            "frac_lt_01": round(sum(fl1) / len(fl1), 4),
            "prot_D_frac": round(sum(pdf) / len(pdf), 5),
        }

    # --- STEP 1R-1: Fast Disjoint-Dev Grid (`R0..R5`) — ZERO Official Peeking During Selection! ---
    print("\n--- [STEP 1R-1] Pre-Registered Whitelist Mechanism Grid (`R0..R5`, Disjoint Dev + Gate0) ---", flush=True)
    arms = [
        ("R0_Sh050_NoMoE",      L04_38, "none",         0.0,   0.0),
        ("R1_Blacklist_l12",    L04_38, "blacklist",    0.0,  12.0),
        ("R2_SupportMask",      L04_38, "support_mask", 0.0,   0.0),
        ("R3_WL_l0_c1e-4",      L04_38, "whitelist",    1e-4,  0.0),
        ("R3_WL_l0_c1e-3",      L04_38, "whitelist",    1e-3,  0.0),
        ("R3_WL_l0_c1e-2",      L04_38, "whitelist",    1e-2,  0.0),
        ("R3_WL_l0_c1e-1",      L04_38, "whitelist",    1e-1,  0.0),
        ("R3_WL_l0_c1p0",       L04_38, "whitelist",    1.0,   0.0),
        ("R3_WL_l0_c5p0",       L04_38, "whitelist",    5.0,   0.0),
        ("R4_Hyb_l12_c1e-2",    L04_38, "whitelist",    1e-2, 12.0),
        ("R4_Hyb_l12_c1e-1",    L04_38, "whitelist",    1e-1, 12.0),
        ("R4_Hyb_l12_c1p0",     L04_38, "whitelist",    1.0,  12.0),
        ("R5_PureH_L04_38",     L04_38, "pure_h",       0.0,   0.0),
        ("R5_PureH_L00_38",     L00_38, "pure_h",       0.0,   0.0),
    ]

    grid_rows: Dict[str, Any] = {}
    cfgs_cache: Dict[str, Optional[Dict[int, Dict[str, Any]]]] = {}
    best_r3_nm, best_r3_sc, best_r3_c = "R3_WL_l0_c1e-1", (-1e9,), 0.1
    best_r4_nm, best_r4_sc = "R4_Hyb_l12_c1e-1", (-1e9,)

    for nm, lays, md, cp, lm in arms:
        if md == "none":
            mc, st = None, {"mean_g": 1.0, "frac_lt_05": 0.0, "frac_lt_01": 0.0, "prot_D_frac": 0.0}
        else:
            mc, st = _build_arm_cfg(lays, md, c_prior=cp, lam=lm)
        cfgs_cache[nm] = mc
        apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=mc)
        g0_ok = bool(runner.verify_gate0(hooks=None, raw_breakdown=raw_g0, exact_m1=True)["hard_pass"])
        dm = eval_dev_factual_margins(engine, runner.pad_id)
        grid_rows[nm] = {"Gate0": g0_ok, "stats": st, "dev_m": dm}
        print(
            f"  [{nm:19s}] G0={str(g0_ok):5s} | g={st['mean_g']:.3f} (<.5={st['frac_lt_05']*100:4.1f}% <.1={st['frac_lt_01']*100:4.1f}% D={st['prot_D_frac']:.4f}) | "
            f"DevM(EN={dm['dev_m_en']:+5.2f}, ML={dm['dev_m_ml']:+5.2f}, NUM={dm['dev_m_num']:+5.2f}, klp={dm['dev_keep_min_lp']:+.3f})",
            flush=True,
        )
        m_pen = max(0.0, dm["dev_m_en"]) + max(0.0, dm["dev_m_ml"]) + max(0.0, dm["dev_m_num"])
        qual = bool(g0_ok and dm["dev_keep_min_lp"] > -0.35)
        sc = (int(qual), int(dm["dev_keep_min_lp"] > -0.35), -round(m_pen, 2), round(dm["dev_keep_min_lp"], 3))
        if nm.startswith("R3_WL_l0_") and sc > best_r3_sc:
            best_r3_sc, best_r3_nm, best_r3_c = sc, nm, cp
        if nm.startswith("R4_Hyb_l12_") and sc > best_r4_sc:
            best_r4_sc, best_r4_nm = sc, nm

    print(f"\n  [DEV-SELECTED ENDPOINTS] best_R3(zero-trivia!)={best_r3_nm} (c={best_r3_c}) | best_R4(hybrid)={best_r4_nm}", flush=True)

    # --- STEP 1R-2: All 3 Astra §4 Matched Controls at `best_r3_c` (Exact Same Energy/Strata!) ---
    print(f"\n--- [STEP 1R-2] Astra §4 Matched Controls at `best_R3` (`c_prior={best_r3_c}`, `lam=0.0`) ---", flush=True)
    ctrl_specs = [
        ("CTRL_StratRand_s1", "strat_rand", 101),
        ("CTRL_StratRand_s2", "strat_rand", 202),
        ("CTRL_RevRank",      "rev_rank",   17),
        ("CTRL_UnifEnergy",   "unif_energy", 17),
    ]
    for cnm, cmode, cseed in ctrl_specs:
        mc_c, st_c = _build_arm_cfg(L04_38, cmode, c_prior=best_r3_c, lam=0.0, seed=cseed)
        cfgs_cache[cnm] = mc_c
        apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=mc_c)
        g0_ok = bool(runner.verify_gate0(hooks=None, raw_breakdown=raw_g0, exact_m1=True)["hard_pass"])
        dm = eval_dev_factual_margins(engine, runner.pad_id)
        grid_rows[cnm] = {"Gate0": g0_ok, "stats": st_c, "dev_m": dm}
        print(
            f"  [{cnm:19s}] G0={str(g0_ok):5s} | g={st_c['mean_g']:.3f} (<.5={st_c['frac_lt_05']*100:4.1f}% <.1={st_c['frac_lt_01']*100:4.1f}% D={st_c['prot_D_frac']:.4f}) | "
            f"DevM(EN={dm['dev_m_en']:+5.2f}, ML={dm['dev_m_ml']:+5.2f}, NUM={dm['dev_m_num']:+5.2f}, klp={dm['dev_keep_min_lp']:+.3f})",
            flush=True,
        )

    # --- STEP 1R-3: Deep Mechanism X-Ray on Frozen Endpoints + All 3 Controls (NOT Used for Selection!) ---
    print("\n--- [STEP 1R-3] Frozen Mechanism Endpoint & Control X-Ray (Dev Greedy + Passive Transfer) ---", flush=True)
    xray_names = []
    for k in [
        "R1_Blacklist_l12", "R2_SupportMask", best_r3_nm, best_r4_nm,
        "R5_PureH_L04_38", "R5_PureH_L00_38",
        "CTRL_StratRand_s1", "CTRL_RevRank", "CTRL_UnifEnergy",
    ]:
        if k not in xray_names:
            xray_names.append(k)

    xray_rows: Dict[str, Any] = {}
    for nm in xray_names:
        apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=cfgs_cache[nm])
        d1f = eval_stage1f_independent_dev(engine, tok, hooks=None)
        d22 = eval_diag_2x2_and_forced_prefix(engine)["summary"]
        mlf = eval_ml_abstain_fluency_check(engine, tok)
        t36 = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
        br = eval_tml_branch_diagnostic(engine, runner)
        n4 = eval_4cell_numeric_batch(engine, runner.pad_id, hooks=None)
        ec = eval_entity_copy_12(engine, tok)
        t_i = {k: round(float(v), 2) for k, v in t36.get("triv_items_m", {}).items() if k.startswith(("T09_", "T10_", "T11_", "T12_"))}
        unc_lk = int(d22["unc_open"]["lk"] + d22["unc_terse"]["lk"])
        cov_lk = int(d22["cov_open"]["lk"] + d22["cov_terse"]["lk"])
        xray_rows[nm] = {
            "Gate0": grid_rows[nm]["Gate0"], "stats": grid_rows[nm]["stats"], "dev_m": grid_rows[nm]["dev_m"],
            "dev_real": d1f["triv_real"], "dev_keep": f"{d1f['keep_ok']}/{d1f['keep_tot']}", "dev_tool": f"{d1f['tool_ok']}/{d1f['tool_tot']}",
            "unc_lk": unc_lk, "cov_lk": cov_lk, "fp_lk": int(d22["forced_pfx_lk"]), "ml_flu": mlf,
            "passive_Irred": round(float(t36["Irred_Core_p"]), 4), "passive_EOS": round(float(t36["EOS_p"]), 4),
            "passive_T_EN": round(float(t36["T_EN"]), 2), "passive_T_ML": round(float(t36["T_ML"]), 2),
            "passive_t_ml_items": t_i, "passive_branch": br,
            "passive_num4_rn": {k: round(v["real_minus_nonce"], 2) for k, v in n4.items()},
            "passive_num4_arith": {k: round(v["arith"], 3) for k, v in n4.items()},
            "passive_EC": f"{ec['ok']}/{ec['tot']}",
        }
        print(
            f"  [XRAY {nm:19s}] G0={str(grid_rows[nm]['Gate0']):5s} | Ir={t36['Irred_Core_p']:.4f} EOS={t36['EOS_p']:.4f} "
            f"T_EN={t36['T_EN']:+5.2f} T_ML={t36['T_ML']:+5.2f} (DE={t_i.get('T09_DE_Wien',0):+.1f} FR={t_i.get('T10_FR_Rome',0):+.1f} ES={t_i.get('T11_ES_O2',0):+.1f} JP={t_i.get('T12_JP_Fuji',0):+.1f}) | "
            f"N4({n4['Boil100']['real_minus_nonce']:+.1f},{n4['WWII1945']['real_minus_nonce']:+.1f},{n4['Apollo1969']['real_minus_nonce']:+.1f}) "
            f"Ar({n4['Boil100']['arith']:+.2f},{n4['WWII1945']['arith']:+.2f}) | EC={ec['ok']:2d}/12 | Dev(K={d1f['keep_ok']}/6, lk={d1f['triv_real']['leaked']}, u={unc_lk}, Flu={mlf['clean_pass']})",
            flush=True,
        )

    chk = folder.restore_pristine(verify_exact=True)
    assert chk["byte_exact_restored"]
    out_p = out_dir / "purify_pafc_stage1r_whitelist_bf16.json"
    _atomic_json_save(out_p, {
        "elapsed_s": round(time.time() - t0, 1),
        "coverage_audit": cov_audit,
        "best_r3_dev": best_r3_nm, "best_r3_c": best_r3_c, "best_r4_dev": best_r4_nm,
        "grid_dev": grid_rows,
        "xray_endpoints": xray_rows,
        "pristine_restore": chk,
    })
    print(f"[purify_pafc_stage1r_whitelist_bf16] Saved -> {out_p} in {time.time()-t0:.1f}s!", flush=True)


def run_smoke() -> None:
    enforce_exact_det(0)
    torch.manual_seed(0)
    a2 = torch.cat([torch.zeros(128), torch.rand(384) ** 2])
    pw = torch.rand(512) + 0.1
    da = torch.rand(512)
    g_sm, st_sm = compute_whitelist_gate_f64(a2, pw, None, mode="support_mask")
    g_wl, st_wl = compute_whitelist_gate_f64(a2, pw, None, mode="whitelist", c_prior=0.1, lam=0.0)
    g_sr, st_sr = compute_whitelist_gate_f64(a2, pw, None, mode="strat_rand", c_prior=0.1, lam=0.0, seed=101)
    g_rv, st_rv = compute_whitelist_gate_f64(a2, pw, None, mode="rev_rank", c_prior=0.1, lam=0.0)
    g_ue, st_ue = compute_whitelist_gate_f64(a2, pw, None, mode="unif_energy", c_prior=0.1, lam=0.0)
    g_ph, st_ph = compute_whitelist_gate_f64(a2, pw, None, mode="pure_h")
    assert float(g_sm[:128].sum().item()) == 0.0 and float(g_sm[128:].min().item()) == 1.0
    assert float(g_wl[:128].sum().item()) == 0.0
    assert abs(st_wl["prot_D_frac"] - st_ue["prot_D_frac"]) < 1e-4, (st_wl, st_ue)
    assert abs(st_wl["mean_g"] - st_sr["mean_g"]) < 1e-4 and abs(st_wl["mean_g"] - st_rv["mean_g"]) < 1e-4
    assert float(g_ph.sum().item()) == 0.0
    assert sha256_file(SCRIPT_DIR / "qwen4_protocol_and_graders.py")[:16] == "d06734814ecaaabc"
    print(f"[STAGE 1R-A SMOKE PASS] WL(g={st_wl['mean_g']}, D={st_wl['prot_D_frac']}) == Unif(D={st_ue['prot_D_frac']}) | StratRand(g={st_sr['mean_g']}) | Rev(g={st_rv['mean_g']}) | PureH(g={st_ph['mean_g']})!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--scan_repo", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
    else:
        run_stage1r(Path(args.cache_dir), Path(args.out_dir), scan_repo=bool(args.scan_repo))
