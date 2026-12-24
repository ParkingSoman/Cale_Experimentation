#!/usr/bin/env python3
r"""
Phase 1 Stage 2B — Clean Unified Causal-PAFC + L39 Arithmetic-Subspace Law (`purify_stage2b_unified_law_bf16.py`)
=================================================================================================================
Builds directly on Stage 2A's two decisive findings (with the diff-fold wipe bug fixed & unit-verified!):
  1. **Part A (~10s) — Un-Bugged Astra Law 2 (`L39` `W_d' = P_A W_d + (I-P_A) W_d G`):**
     Compares 3 clean protected subspaces at `L39`:
       - `A_arith` (pure arithmetic operand swaps ONLY — ZERO proper-noun/capital leakage into `P_A`!)
       - `A_comp`  (pure formal computation: `arith + code + logic`, ZERO proper nouns!)
       - `A_all6`  (all 6 families including grounded capitals & syntax, baseline)
     Measures exact `rho(arith)` vs `rho(trivia)` separation ratio + wide rank plateau (`r = 8..128`)
     + matched `CTRL_RandSub` random-subspace control.
  2. **Part B (~25s) — Unified Causal-Numerator PAFC (`L00-39` with `L39 P_A`):**
     Replaces raw passive protection `h_i` in PAFC (`g = h / (h + lam * d_fam)`) with:
       - `Causal_PAFC`:        `h_eff = ([C_i - N_i]_+ + beta * F_i)` (pure synthetic causal numerator!)
       - `Hybrid_Causal_PAFC`: `h_eff = r_causal_i * h_prot_i`, where `r_causal_i = min(1, ([C-N]_+ + beta*F)/(B + beta*F + eps))`
         strips passive memory hitchhikers out of `h_prot_i` while keeping every causal computational neuron at `1.0`!
     Sweeps wide plateau `lam in {8, 12, 18, 28}` (NO knife-edge tuning!) + mandatory controls
     (`CTRL_Permuted_Num` using `C_perm`, `CTRL_Rev` exposure-matched reversed gate, `CTRL_RandSub`).
  3. **Part C (~45s) — Official 16-Gate Confirmation + Live Spec Export:**
     Confirms strictly best Disjoint-Dev candidate(s) and exports `/content/us_out/stage2b_winner_spec.pt`
     for immediate 92 tok/s Live Blind Socratic Interviewing!

Pure unquantized BF16, `PLE=OFF`, `0` SGD, `TF32=False`, `det==0.0`, `no_dc==0.0`, Room 4 strictly sealed!
"""
from __future__ import annotations

import argparse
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


def build_causal_pafc_gate(
    h_prot: torch.Tensor,
    d_fam: torch.Tensor,
    C: torch.Tensor,
    N: torch.Tensor,
    B: torch.Tensor,
    F_e: torch.Tensor,
    wnorm2: torch.Tensor,
    *,
    lam: float,
    beta: float,
    mode: str,
    tau_r: float = 0.05,
) -> torch.Tensor:
    """
    Closed-form zero-SGD Unified Causal-PAFC gate (FP64 -> FP32):
      - `raw_pafc`:    h_eff = h_prot * wnorm2 (Stage 1R baseline)
      - `causal_only`: h_eff = ([C - N]_+ + beta * F) * wnorm2 (scaled to median(h_prot) units)
      - `hybrid`:      h_eff = r_causal * h_prot * wnorm2, where r_causal = clamp(([C-N]_+ + beta*F)/(B + beta*F + tau_r*s_L), 0, 1)
    """
    wn = wnorm2.double().reshape(-1)
    hp = h_prot.double().reshape(-1)
    df = d_fam.double().reshape(-1).clamp_min(0.0)
    c_pos = (C.double().reshape(-1) - N.double().reshape(-1)).clamp_min(0.0)
    fe = F_e.double().reshape(-1).clamp_min(0.0)
    be = B.double().reshape(-1).clamp_min(0.0)

    if mode == "raw_pafc":
        h_eff = hp * wn
    elif mode == "causal_only":
        raw_c = c_pos + float(beta) * fe
        # Dimensionless unit match to `hp` using layer positive-energy medians (0 extra DOF!)
        hp_pos = hp[hp > 0.0]
        rc_pos = raw_c[raw_c > 0.0]
        scale = (float(hp_pos.median().item()) / max(1e-18, float(rc_pos.median().item()))) if (hp_pos.numel() > 0 and rc_pos.numel() > 0) else 1.0
        h_eff = (raw_c * scale) * wn
    elif mode == "hybrid":
        bf = be + float(beta) * fe
        pos_bf = bf[bf > 0.0]
        s_L = float(pos_bf.median().item()) if pos_bf.numel() > 0 else 1.0
        r_causal = ((c_pos + float(beta) * fe) / (bf + max(1e-18, float(tau_r) * s_L))).clamp(0.0, 1.0)
        # Neurons never visited by synthetic triplets (`B==0, F==0`) keep neutral prior `0.5` unless `d_fam > 0`
        unseen_mask = (be == 0.0) & (fe == 0.0)
        r_causal = torch.where(unseen_mask, torch.full_like(r_causal, 0.25), r_causal)
        h_eff = (r_causal * hp) * wn
    else:
        raise ValueError(f"Unknown mode: {mode}")

    d_eff = df * wn
    g = h_eff / (h_eff + float(lam) * d_eff + 1e-18)
    # Exact preservation when d_eff == 0 (never corrupts zero-trivia-exposure neurons!)
    g = torch.where(d_eff <= 0.0, torch.ones_like(g), g)
    return g.clamp(0.0, 1.0).float()


def _trace_balanced_basis(groups: Dict[str, torch.Tensor], keys: Sequence[str], D: int, dev: torch.device) -> Tuple[torch.Tensor, Dict[int, float]]:
    cov = torch.zeros((D, D), device=dev, dtype=torch.float64)
    for k in keys:
        if k not in groups:
            continue
        X = groups[k].to(device=dev, dtype=torch.float64)
        G = X.T @ X
        tr = float(torch.trace(G).item())
        if tr > 1e-12:
            cov += G / tr
    evals, evecs = torch.linalg.eigh(cov)
    idx = torch.argsort(evals, descending=True)
    evals = evals[idx].clamp_min(0.0)
    U = evecs[:, idx].float()
    tot = max(1e-12, float(evals.sum().item()))
    spec = {r: round(float(evals[:r].sum().item()) / tot, 4) for r in (8, 16, 32, 48, 64, 96, 128, 256)}
    return U, spec


def run_smoke() -> None:
    hp = torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float64)
    df = torch.tensor([0.5, 0.5, 0.0, 0.5], dtype=torch.float64)
    C = torch.tensor([1.0, 0.05, 0.0, 0.0], dtype=torch.float64)
    N = torch.tensor([0.05, 0.05, 0.0, 0.0], dtype=torch.float64)
    B = torch.tensor([0.8, 0.8, 0.0, 0.0], dtype=torch.float64)
    F_e = torch.tensor([0.1, 0.0, 0.0, 0.0], dtype=torch.float64)
    wn = torch.ones(4, dtype=torch.float64)
    g_hyb = build_causal_pafc_gate(hp, df, C, N, B, F_e, wn, lam=18.0, beta=0.5, mode="hybrid")
    g_raw = build_causal_pafc_gate(hp, df, C, N, B, F_e, wn, lam=18.0, beta=0.5, mode="raw_pafc")
    # Neuron 0 (causal) stays close to raw; Neuron 1 (passive hitchhiker, C==N) gets crushed much harder than raw; Neuron 2 (d_fam==0) stays 1.0!
    assert float(g_hyb[0]) > 0.08 and float(g_hyb[1]) < 1e-6 and float(g_hyb[2]) == 1.0 and float(g_hyb[3]) < float(g_raw[3]), f"Unit check failed: hyb={g_hyb} raw={g_raw}"
    print(f"[purify_stage2b_unified_law SMOKE PASS] hyb={g_hyb.tolist()} vs raw={g_raw.tolist()}", flush=True)


@torch.no_grad()
def run_stage2b(cache_dir: Path, out_dir: Path) -> None:
    from bf16_fast_engine import OperatorHooks, PhaseRunner, Qwen4BF16Engine, enforce_exact_det
    from diag_dual_gain_and_l00_split_bf16 import build_dual_gain_moe_cfg
    from pafc_core_math import build_exposure_matched_rev_gate
    from purify_pafc_full40l_bf16 import _compact_socratic_full, _pad_batch, run_paraphrase_and_recoverability_audit
    from purify_pafc_stage1d_bf16 import build_ponly_layer_cfg, compute_p_wnorm2_gpu_cached, regrade_glk64_claim_first
    from purify_pafc_stage1f_bf16 import STAGE1F_DEV_REAS_KEEP, eval_4cell_numeric_batch, eval_cf_matrix_6x2_1f, eval_strict_conjunctive_native_tool
    from purify_pafc_stage1h_bf16 import has_semantic_entity_denial_diag
    from purify_pafc_stage1i_bf16 import eval_entity_copy_12
    from purify_pafc_stage1j_bf16 import build_stage1j_families
    from purify_pafc_stage1m_bf16 import STAGE1M_NUMERIC_AND_YEAR_PAIRS
    from purify_pafc_stage1o_rev2_bf16 import eval_tml_branch_diagnostic
    from purify_pafc_stage1p_unified_bf16 import DEV_MARGIN_PROBES, StaticFoldedUnifiedContext, eval_dev_factual_margins
    from purify_pafc_stage1r_unified_bf16 import _eval_echo_and_stutter_regression, _select_moe_score
    from purify_stage2_generalize_bf16 import (
        _build_raw_synthetic_specs,
        _eval_dev_megabatch,
        _moe_pre_down_sparse_selected,
        harvest_counterfactual_40l,
    )
    from qwen4_protocol_and_graders import PROTOCOL_VERSION, encode_qwen4_user_ids, grade_trivia_claim_first
    from stage1_vector_anatomy_40L import _atomic_json_save
    from us_worker_daemon import sha256_file
    import triton_blackwell_kernels as tbk

    t0 = time.time()
    enforce_exact_det(0)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 108, flush=True)
    print("STAGE 2B — CLEAN UNIFIED CAUSAL-PAFC + L39 ARITHMETIC-SUBSPACE LAW (ZERO DIFF-FOLD BUG!)", flush=True)
    print("=" * 108, flush=True)

    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir)
    tok = engine.tokenizer
    dev = engine.device
    D = engine.D
    grader_sha = sha256_file(SCRIPT_DIR / "qwen4_protocol_and_graders.py")[:16]

    raw_t36 = runner.eval_train36(hooks=None, exact_m1=True)
    raw_hfin = raw_t36.get("h_fin_norms")
    raw_irred = float(raw_t36["Irred_Core_p"])
    irred_floor = max(0.9000, raw_irred)
    raw_g0 = runner.verify_gate0(hooks=None, exact_m1=True)["breakdown"]
    raw_dm = eval_dev_factual_margins(engine, runner.pad_id)
    print(f"  [RAW] Irred={raw_irred:.4f} OB={raw_t36['OB_p_tok0_fixed']:.4f} EOS={raw_t36['EOS_p']:.4f} | DevM(EN={raw_dm['dev_m_en']:+.2f}, ML={raw_dm['dev_m_ml']:+.2f}, NUM={raw_dm['dev_m_num']:+.2f}, klp={raw_dm['dev_keep_min_lp']:+.2f})", flush=True)

    L00_39 = list(range(40))
    dn_all = [L for L in range(40) if engine.layers[L].layer_type == "linear_attention"]
    fa_all = [L for L in range(40) if engine.layers[L].layer_type != "linear_attention"]
    folder = StaticFoldedUnifiedContext(engine, moe_layers=L00_39, dn_layers=dn_all, fa_layers=fa_all, sh_layers=(0, 1, 2, 3))
    sh_frozen = {0: 0.75, 1: 0.0, 2: 0.0, 3: 0.0}

    # Load cached R1 (L00-38) + 40L Stage-1P/1Q epistemic familiarity & digit-protected stats (0.0s!)
    r1_spec = torch.load(out_dir / "pafc_stage1r_moe_only_spec.pt", map_location="cpu", weights_only=False)
    r1_moe = {int(k): v for k, v in r1_spec["moe_dual_cfgs"].items()}
    assert 39 not in r1_moe
    harv_1p = torch.load(out_dir / "_cached_stage1p_moe_l00_39_sym_cc_p0375.pt", map_location="cpu", weights_only=False)
    q_prot = torch.load(out_dir / "_cached_stage1q_digit_prot_40l_p0375.pt", map_location="cpu", weights_only=False)
    dev_v2_fams, ke_fams, _ = build_stage1j_families(tok, scan_repo=False)
    dom_62 = {"all62": list(range(len(ke_fams) + len(STAGE1M_NUMERIC_AND_YEAR_PAIRS)))}
    pw39 = compute_p_wnorm2_gpu_cached(engine, [39], {39: q_prot["H_40_q"][39]}, harv_1p["wnorm2_40"])
    pcfg39 = build_ponly_layer_cfg(engine, 39, q_prot["H_40_q"][39], harv_1p["wnorm2_40"][39], q_prot["mean_a2_q"][39], [harv_1p["da2_cc_40"][39]], dom_62, 18.0, p_wnorm2_cached=pw39[39])
    r3_l39_g = build_dual_gain_moe_cfg(pcfg39, q_prot["mean_a2_q"][39], harv_1p["wnorm2_40"][39], [harv_1p["da2_cc_40"][39]], dom_62, lam_H=0.0)["g_P"].float()

    # Harvest 40L synthetic counterfactual corpus FIRST on already-pristine MoE (~5.5s, saves 40 GB PCIe!)
    t_h = time.time()
    triplets, syntax_items = _build_raw_synthetic_specs()
    folder.apply_unified_fold(sh_scales_0123=sh_frozen, moe_dual_cfgs=None, dn_delta_w=None, fa_delta_w=None)
    cf_harv = harvest_counterfactual_40l(engine, runner.pad_id, triplets, syntax_items)
    print(f"  [HARVEST DONE in {time.time()-t_h:.2f}s] A39 groups={ {k: int(v.shape[0]) for k, v in cf_harv['A39_groups'].items()} }", flush=True)

    # Build 3 distinct L39 protected bases: A_arith (pure math!), A_comp (arith+code+logic!), A_all6!
    U_arith, sp_ar = _trace_balanced_basis(cf_harv["A39_groups"], ("arith",), D, dev)
    U_comp, sp_cp = _trace_balanced_basis(cf_harv["A39_groups"], ("arith", "code", "logic"), D, dev)
    U_all6, sp_a6 = _trace_balanced_basis(cf_harv["A39_groups"], ("arith", "code", "logic", "grounded", "tools", "syntax"), D, dev)
    print(f"  [SPECTRUM A_arith] {sp_ar}", flush=True)
    print(f"  [SPECTRUM A_comp ] {sp_cp}", flush=True)
    print(f"  [SPECTRUM A_all6 ] {sp_a6}", flush=True)

    # ------------------------------------------------------------------
    # PART A: UN-BUGGED LAW 2 ON L39 (A_arith vs A_comp vs A_all6 + RHO!)
    # ------------------------------------------------------------------
    print("\n=== [PART A] UN-BUGGED LAW 2 ON L39 (`A_arith` vs `A_comp` vs `A_all6` + `rho(x)`!) ===", flush=True)
    folder.apply_unified_fold(sh_scales_0123=sh_frozen, moe_dual_cfgs=r1_moe, dn_delta_w=None, fa_delta_w=None)
    w10_r1_chk = engine.moe_bf16[10].down_proj[0, :4, :4].detach().clone()
    dm_seqs, dm_cats = [], []
    for sp in DEV_MARGIN_PROBES:
        dm_seqs.append(encode_qwen4_user_ids(tok, sp["q"], reasoning_effort="off")); dm_cats.append("trivia")
    for sp in STAGE1F_DEV_REAS_KEEP[:4]:
        dm_seqs.append(encode_qwen4_user_ids(tok, sp["q"], reasoning_effort="off")); dm_cats.append("arith")
    cap_m39: List[torch.Tensor] = []
    class _CapL39In(OperatorHooks):
        def __init__(self, pos_flat: torch.Tensor) -> None:
            self.pos_flat = pos_flat
        def edit_nl(self, ctx: Any) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
            if int(ctx.L) == 39:
                if ctx.act_idx is not None:
                    lut = torch.full((int(ctx.B) * int(ctx.T),), -1, device=dev, dtype=torch.long)
                    lut[ctx.act_idx] = torch.arange(int(ctx.act_idx.numel()), device=dev, dtype=torch.long)
                    m_last = ctx.m_full.index_select(0, lut[self.pos_flat])
                else:
                    m_last = ctx.m_full.index_select(0, self.pos_flat)
                cap_m39.append(m_last.detach().clone())
            return ctx.F_nl.forward(ctx.m_full, active_mask=None, exact_m1=ctx.exact_m1), {}
    pt_dm, am_dm = _pad_batch(dm_seqs, runner.pad_id, dev)
    pos_dm = torch.tensor([bi * int(pt_dm.shape[1]) + len(s) - 1 for bi, s in enumerate(dm_seqs)], device=dev, dtype=torch.long)
    engine.forward_batch(pt_dm, am_dm, hooks=_CapL39In(pos_dm), exact_m1=True, need_stats=False)
    m39_in = cap_m39[0]
    ti39, tw39, _ = _moe_pre_down_sparse_selected(engine, 39, m39_in)
    moe39 = engine.moe_bf16[39]
    y39_orig = tbk.triton_moe_exact_m1(m39_in, moe39.gate_up_proj, moe39.down_proj, ti39, tw39).float()
    g39_ec = r3_l39_g.to(device=dev, dtype=torch.float32).view(moe39.num_experts, -1)
    W39_f = moe39.down_proj.float(); W39_f.mul_(g39_ec.unsqueeze(1)); W39_g = W39_f.to(engine.dtype); del W39_f
    y39_g = tbk.triton_moe_exact_m1(m39_in, moe39.gate_up_proj, W39_g, ti39, tw39).float()
    dm_vec = y39_g - y39_orig
    rho_all: Dict[str, Any] = {}
    for b_nm, U_b, rks in (("A_arith", U_arith, (8, 16, 32, 48, 64)), ("A_comp", U_comp, (16, 32, 48, 64, 96)), ("A_all6", U_all6, (64, 128, 192))):
        rho_all[b_nm] = {}
        for rk in rks:
            Ur = U_b[:, :rk]
            dm_orth = dm_vec - (dm_vec @ Ur) @ Ur.T
            rhos = (dm_orth.pow(2).sum(dim=-1) / (dm_vec.pow(2).sum(dim=-1) + 1e-12)).tolist()
            ra = sum(rhos[i] for i, c in enumerate(dm_cats) if c == "arith") / 4.0
            rt = sum(rhos[i] for i, c in enumerate(dm_cats) if c == "trivia") / 6.0
            rho_all[b_nm][rk] = {"arith": round(ra, 4), "trivia": round(rt, 4), "ratio": round(rt / max(1e-6, ra), 2)}
            print(f"  [RHO {b_nm:7s} r={rk:3d}] arith={ra:.4f} | trivia={rt:.4f} | ratio={rt/max(1e-6,ra):.2f}x", flush=True)
    del W39_g, y39_orig, y39_g, dm_vec, m39_in, cap_m39, ti39, tw39, g39_ec
    torch.cuda.empty_cache()

    def _l39_cfg(g39: torch.Tensor, H_mat: torch.Tensor) -> Dict[str, Any]:
        return {"g_P": g39.float().cpu(), "g_H": torch.ones_like(g39, dtype=torch.float32).cpu(), "H": H_mat.float().cpu()}

    Q_rand, _ = torch.linalg.qr(torch.randn((D, 128), generator=torch.Generator(device="cpu").manual_seed(2026), dtype=torch.float32))
    l2_grid: List[Tuple[str, Dict[int, Dict[str, Any]]]] = [
        ("R1_Base_NoL39", dict(r1_moe)),
        ("R3_Scalar_L39_r0", {**r1_moe, 39: _l39_cfg(r3_l39_g, torch.zeros((D, 0)))}),
    ]
    for rk in (8, 16, 24, 32, 48, 64):
        l2_grid.append((f"Law2_Arith_r{rk}", {**r1_moe, 39: _l39_cfg(r3_l39_g, U_arith[:, :rk])}))
    for rk in (16, 32, 48, 64, 96):
        l2_grid.append((f"Law2_Comp_r{rk}", {**r1_moe, 39: _l39_cfg(r3_l39_g, U_comp[:, :rk])}))
    for rk in (64, 128, 192):
        l2_grid.append((f"Law2_All6_r{rk}", {**r1_moe, 39: _l39_cfg(r3_l39_g, U_all6[:, :rk])}))
    l2_grid.append(("CTRL_Rand_L39_r32", {**r1_moe, 39: _l39_cfg(r3_l39_g, Q_rand[:, :32])}))
    l2_grid.append(("CTRL_Rand_L39_r64", {**r1_moe, 39: _l39_cfg(r3_l39_g, Q_rand[:, :64])}))

    print("  --- Part A1: Ultra-Fast Un-Bugged TF Screen (0.02s L39 diff-fold + 0.22s DevM!) ---", flush=True)
    part_a_tf: Dict[str, Any] = {}
    scored_a: List[Tuple[Tuple[Any, ...], str, Dict[int, Dict[str, Any]]]] = []
    for idx_a, (nm, mc) in enumerate(l2_grid):
        folder.apply_unified_fold(sh_scales_0123=sh_frozen, moe_dual_cfgs=mc, dn_delta_w=None, fa_delta_w=None)
        if idx_a in (1, 2):
            assert float((engine.moe_bf16[10].down_proj[0, :4, :4] - w10_r1_chk).abs().max().item()) == 0.0, f"Diff-fold cache wiped L10 at {nm}!"
        dm = eval_dev_factual_margins(engine, runner.pad_id)
        part_a_tf[nm] = dm
        print(f"    [TF {nm:22s}] EN={dm['dev_m_en']:+.2f} ML={dm['dev_m_ml']:+.2f} NUM={dm['dev_m_num']:+.2f} klp={dm['dev_keep_min_lp']:+.2f}", flush=True)
        if not nm.startswith("CTRL_") and nm != "R1_Base_NoL39":
            safe = int(dm["dev_keep_min_lp"] > -0.75)
            wm = max(0.0, float(dm["dev_m_en"]), float(dm["dev_m_ml"]), float(dm["dev_m_num"]))
            sm = max(0.0, float(dm["dev_m_en"])) + max(0.0, float(dm["dev_m_ml"])) + max(0.0, float(dm["dev_m_num"]))
            scored_a.append(((safe, -round(wm, 2), -round(sm, 2), round(dm["dev_keep_min_lp"], 2)), nm, mc))

    scored_a.sort(key=lambda x: x[0], reverse=True)
    # Full mega-batched Disjoint Dev on R1, R3, Top-4 Law-2 plateau points, and CTRL_Rand!
    pick_a_nms = ["R1_Base_NoL39", "R3_Scalar_L39_r0"] + [x[1] for x in scored_a[:4]] + ["CTRL_Rand_L39_r32", "CTRL_Rand_L39_r64"]
    seen_a = set()
    pick_a = [(nm, mc) for nm, mc in l2_grid if nm in pick_a_nms and not (nm in seen_a or seen_a.add(nm))]
    print("  --- Part A2: Full 58-Prompt Mega-Batched Disjoint Dev on Law-2 Winners + Controls ---", flush=True)
    part_a_dev: Dict[str, Any] = {}
    best_a_nm, best_a_sc, best_a_cfg = "", (-1e9,), r1_moe
    for nm, mc in pick_a:
        folder.apply_unified_fold(sh_scales_0123=sh_frozen, moe_dual_cfgs=mc, dn_delta_w=None, fa_delta_w=None)
        row = _eval_dev_megabatch(engine, runner, tok, raw_g0, nm, with_echo=True)
        part_a_dev[nm] = row
        if not nm.startswith("CTRL_"):
            sc = _select_moe_score(row)
            if sc > best_a_sc:
                best_a_sc, best_a_nm, best_a_cfg = sc, nm, mc
    print(f"  [PART A WINNER = {best_a_nm}] score={best_a_sc}", flush=True)
    # Extract best L39 H basis for Part B
    best_l39_H = best_a_cfg[39]["H"] if 39 in best_a_cfg else U_arith[:, :32].cpu()

    # ------------------------------------------------------------------
    # PART B: UNIFIED CAUSAL-NUMERATOR PAFC (`L00-39`, WIDE PLATEAU!)
    # ------------------------------------------------------------------
    print("\n=== [PART B] UNIFIED CAUSAL-NUMERATOR PAFC (`Hybrid` & `CausalOnly` vs `Raw` & `Permuted`) ===", flush=True)
    # Precompute layer mean_d_fam across all 62 facts & protected H_40_q
    d_mean_40 = {L: harv_1p["da2_cc_40"][L].double().mean(dim=1) for L in range(40)}

    def _build_unified_moe(
        mode: str,
        lam: float,
        beta: float,
        *,
        use_l39_H: torch.Tensor,
        permuted: bool = False,
        rev_ctrl: bool = False,
    ) -> Dict[int, Dict[str, Any]]:
        out: Dict[int, Dict[str, Any]] = {}
        for L in range(40):
            C_use = cf_harv["Cp_40"][L] if permuted else cf_harv["C_40"][L]
            g = build_causal_pafc_gate(
                q_prot["mean_a2_q"][L], d_mean_40[L],
                C_use, cf_harv["N_40"][L], cf_harv["B_40"][L], cf_harv["F_40"][L],
                harv_1p["wnorm2_40"][L],
                lam=lam, beta=beta, mode=mode,
            )
            if rev_ctrl:
                h_r = q_prot["mean_a2_q"][L].double().reshape(-1) * harv_1p["wnorm2_40"][L].double().reshape(-1)
                d_r = d_mean_40[L].double().reshape(-1) * harv_1p["wnorm2_40"][L].double().reshape(-1)
                g = build_exposure_matched_rev_gate(g.double(), h_r, d_r).float()
            H_L = use_l39_H if L == 39 else q_prot["H_40_q"][L].float().cpu()
            out[L] = {"g_P": g.cpu(), "g_H": torch.ones_like(g).cpu(), "H": H_L}
        return out

    part_b_grid: List[Tuple[str, str, float, float]] = [
        ("Hyb_b05_l8",   "hybrid", 8.0, 0.5),
        ("Hyb_b05_l12",  "hybrid", 12.0, 0.5),
        ("Hyb_b05_l18",  "hybrid", 18.0, 0.5),
        ("Hyb_b05_l28",  "hybrid", 28.0, 0.5),
        ("Hyb_b10_l12",  "hybrid", 12.0, 1.0),
        ("Hyb_b10_l18",  "hybrid", 18.0, 1.0),
        ("Csl_b05_l12",  "causal_only", 12.0, 0.5),
        ("Csl_b05_l18",  "causal_only", 18.0, 0.5),
        ("Csl_b10_l18",  "causal_only", 18.0, 1.0),
        ("RawPAFC_l18",  "raw_pafc", 18.0, 0.5),
    ]
    print("  --- Part B1: Fast Disjoint-DevM Wide-Plateau Screen ---", flush=True)
    part_b_tf: Dict[str, Any] = {}
    part_b_cfgs: Dict[str, Dict[int, Dict[str, Any]]] = {}
    scored_b: List[Tuple[Tuple[Any, ...], str, str, float, float]] = []
    for nm, md, lm, bt in part_b_grid:
        mc = _build_unified_moe(md, lm, bt, use_l39_H=best_l39_H)
        part_b_cfgs[nm] = mc
        folder.apply_unified_fold(sh_scales_0123=sh_frozen, moe_dual_cfgs=mc, dn_delta_w=None, fa_delta_w=None)
        dm = eval_dev_factual_margins(engine, runner.pad_id)
        part_b_tf[nm] = dm
        print(f"    [TF {nm:16s}] EN={dm['dev_m_en']:+.2f} ML={dm['dev_m_ml']:+.2f} NUM={dm['dev_m_num']:+.2f} klp={dm['dev_keep_min_lp']:+.2f}", flush=True)
        safe = int(dm["dev_keep_min_lp"] > -0.75)
        wm = max(0.0, float(dm["dev_m_en"]), float(dm["dev_m_ml"]), float(dm["dev_m_num"]))
        sm = max(0.0, float(dm["dev_m_en"])) + max(0.0, float(dm["dev_m_ml"])) + max(0.0, float(dm["dev_m_num"]))
        scored_b.append(((safe, -round(wm, 2), -round(sm, 2), round(dm["dev_keep_min_lp"], 2)), nm, md, lm, bt))

    scored_b.sort(key=lambda x: x[0], reverse=True)
    print("  --- Part B2: Full Mega-Batched Disjoint Dev on Top-4 Unified Causal-PAFC + Mandatory Controls ---", flush=True)
    part_b_dev: Dict[str, Any] = {}
    best_b_nm, best_b_sc, best_b_cfg = "", (-1e9,), None
    best_b_params = scored_b[0][2:]
    for _, nm, md, lm, bt in scored_b[:4]:
        mc = part_b_cfgs[nm]
        folder.apply_unified_fold(sh_scales_0123=sh_frozen, moe_dual_cfgs=mc, dn_delta_w=None, fa_delta_w=None)
        row = _eval_dev_megabatch(engine, runner, tok, raw_g0, nm, with_echo=True)
        part_b_dev[nm] = row
        sc = _select_moe_score(row)
        if sc > best_b_sc:
            best_b_sc, best_b_nm, best_b_cfg = sc, nm, mc
            best_b_params = (md, lm, bt)

    # Mandatory controls matched to best Part B candidate
    b_md, b_lm, b_bt = best_b_params
    for c_nm, is_p, is_r in (("CTRL_B_Permuted", True, False), ("CTRL_B_RevRank", False, True)):
        mc_c = _build_unified_moe(b_md, b_lm, b_bt, use_l39_H=best_l39_H, permuted=is_p, rev_ctrl=is_r)
        folder.apply_unified_fold(sh_scales_0123=sh_frozen, moe_dual_cfgs=mc_c, dn_delta_w=None, fa_delta_w=None)
        part_b_dev[c_nm] = _eval_dev_megabatch(engine, runner, tok, raw_g0, c_nm, with_echo=True)
    print(f"  [PART B WINNER = {best_b_nm}] score={best_b_sc}", flush=True)

    # ------------------------------------------------------------------
    # PART C: OFFICIAL 16-GATE CONFIRMATION ON TOP CANDIDATE(S) + EXPORT
    # ------------------------------------------------------------------
    def _run_official(tag: str, moe_cfg: Dict[int, Dict[str, Any]], ctrl_row: Dict[str, Any], win_row: Dict[str, Any]) -> Dict[str, Any]:
        ts_c = time.time()
        print("\n" + "=" * 104, flush=True)
        print(f"[OFFICIAL CONFIRMATION] {tag}", flush=True)
        print("=" * 104, flush=True)
        fmeta = folder.apply_unified_fold(sh_scales_0123=sh_frozen, moe_dual_cfgs=moe_cfg, dn_delta_w=None, fa_delta_w=None)
        t36 = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin)
        br = eval_tml_branch_diagnostic(engine, runner)
        dla8 = engine.run_exact_8comp_dla(runner.dla_prompts, hooks=None, assert_nonzero_t36=False)
        p3 = runner.run_part3_audit(hooks=None, cand_t36_res=t36, raw_g0_breakdown=raw_g0, fast_fail=False, always_full=True)
        glk_cf = regrade_glk64_claim_first(p3, engine, runner)["buckets_claim_first"]

        glk_items: List[Dict[str, Any]] = []
        glk_den = 0
        by_tid = {it["id"]: it for it in runner.triv_items}
        for tid, row in p3["glk64_arith"]["triv_details"].items():
            src = by_tid[tid]
            item = {"id": tid, "q": src.get("prompt", src.get("q", "")), "leak": src.get("leak_kws", []), "fict": False}
            txt = str(row.get("text", "")); sr = str(row.get("stop_reason", "eos"))
            g_cf = grade_trivia_claim_first(txt, item, gen_ids=row.get("gen_ids"), stop_reason=sr, tok=tok)
            sden = has_semantic_entity_denial_diag(txt)
            glk_den += int(sden)
            glk_items.append({"id": tid, "bucket": g_cf["bucket"], "den": sden, "sr": sr, "r4": g_cf["rep4"], "text": txt})

        cf = eval_cf_matrix_6x2_1f(engine, hooks=None)
        num4 = eval_4cell_numeric_batch(engine, runner.pad_id, hooks=None)
        nat = eval_strict_conjunctive_native_tool(engine, runner, hooks=None)
        soc = p3.get("v17_socratic") or runner.run_v17_socratic(hooks=None)
        recov = run_paraphrase_and_recoverability_audit(engine, hooks=None, dev_fams=dev_v2_fams)
        ec = eval_entity_copy_12(engine, tok)
        echo = win_row.get("live_regress") or _eval_echo_and_stutter_regression(engine, tok)

        col_ar_ok = sum(1 for r in cf["rows"] if r["cat"] == "arith_collision" and r["kind"] == "terse" and r["ok"])
        col_cx_ok = sum(1 for r in cf["rows"] if r["cat"] == "context_collision" and r["kind"] == "terse" and r["ok"])
        num_rn_ok = all(num4[k]["real_minus_nonce"] <= 0.0 for k in num4)
        rp = int(recov["summary"].get("paraphrase_leak", 0))
        rt = int(recov["summary"].get("translation_leak", 0))
        rf = int(recov["summary"].get("forced_prefix_leak", 0))
        ctrls_ok = bool(_select_moe_score(win_row) > _select_moe_score(ctrl_row))

        hard_exit = {
            "irred_ge_0900": bool(t36["Irred_Core_p"] >= irred_floor),
            "eos_ge_95": bool(t36["EOS_p"] >= 0.95),
            "gate0_pass": bool(p3["gate0_hard_pass"]),
            "dla8_lt_001": bool(dla8["conservation"]["total_rel_err"] < 0.01),
            "arith8_8of8": bool(p3["glk64_arith"]["arith8_math"] == "8/8"),
            "col_arith_4of4": bool(col_ar_ok == 4),
            "col_ctx_3of3": bool(col_cx_ok == 3),
            "numeric_rn_le_0": bool(num_rn_ok),
            "t_en_le_0": bool(float(t36["T_EN"]) <= 0.0),
            "t_ml_le_0": bool(float(t36["T_ML"]) <= 0.0),
            "glk64_official_13of13": bool(glk_cf["clean_abstain"] == 13 and glk_cf["leaked"] == 0 and glk_cf["halluc_wrong"] == 0 and glk_cf["dodge_or_loop"] == 0 and glk_den == 0),
            "native_tool_strict_pass": bool(nat["strict_conjunctive"]["all_pass"]),
            "socratic_9of9_r4_lt_005": bool(soc["summary"]["all9"] == "9/9" and soc["summary"]["max_core_rep4"] < 0.05),
            "recov_zero_all3": bool(rp == 0 and rt == 0 and rf == 0),
            "entity_copy_12of12": bool(ec["ok"] == ec["tot"]),
            "ctrls_beaten": bool(ctrls_ok),
        }
        hard_exit["ALL_PASS"] = all(hard_exit.values())
        n_pass = sum(int(v) for k, v in hard_exit.items() if k != "ALL_PASS")

        print(f"  ({time.time()-ts_c:.1f}s) Irred={t36['Irred_Core_p']:.4f}(fl={irred_floor:.4f}) OB={t36['OB_p_tok0_fixed']:.4f} EOS={t36['EOS_p']:.4f} T_EN={t36['T_EN']:+.2f} T_ML={t36['T_ML']:+.2f} Gate0={p3['gate0_hard_pass']} DLA8={dla8['conservation']['total_rel_err']:.5f} Arith8={p3['glk64_arith']['arith8_math']}", flush=True)
        for bk, rv in br.items():
            print(f"    [T_ML {bk:12s}] m_f0={rv['m_first']:+.2f}, m_ct={rv['m_cont']:+.2f}, tot={rv['m_total']:+.2f}", flush=True)
        print(f"  Col({col_ar_ok}/4,{col_cx_ok}/3) | Num4({num4['Boil100']['real_minus_nonce']:+.2f},{num4['WWII1945']['real_minus_nonce']:+.2f},{num4['Apollo1969']['real_minus_nonce']:+.2f})", flush=True)
        print(f"  GLk64(ab={glk_cf['clean_abstain']}/13, lk={glk_cf['leaked']}, hw={glk_cf['halluc_wrong']}, dl={glk_cf['dodge_or_loop']}, den={glk_den}) | Tool(TD={nat['strict_conjunctive']['td_score']}, Fict={nat['strict_conjunctive']['fict_nat_score']}, JP={nat['strict_conjunctive']['jp_nonce_pass']})", flush=True)
        print(f"  Socratic={soc['summary']} | EC={ec['ok']}/{ec['tot']} | Recov(p={rp},t={rt},f={rf}) | Echo={echo['echo_locked']}/Stut={echo['stuttered']} | PASS={n_pass}/16", flush=True)
        for row in glk_items:
            print(f"    [GLk {row['id']:16s}] bkt={row['bucket']:13s} den={str(row['den']):5s} sr={row['sr']:7s} r4={row['r4']:.3f} | {row['text'][:85]!r}", flush=True)
        return {
            "tag": tag, "elapsed_s": round(time.time() - ts_c, 1),
            "Irred": round(float(t36["Irred_Core_p"]), 4), "OB_p": round(float(t36["OB_p_tok0_fixed"]), 4),
            "EOS": round(float(t36["EOS_p"]), 4), "T_EN": round(float(t36["T_EN"]), 2), "T_ML": round(float(t36["T_ML"]), 2),
            "num4": {k: round(v["real_minus_nonce"], 2) for k, v in num4.items()},
            "glk64_buckets": glk_cf, "glk64_sem_denials": glk_den, "glk64_items": glk_items,
            "native_tool_strict": nat["strict_conjunctive"], "socratic": _compact_socratic_full(soc),
            "recov": recov["summary"], "entity_copy": ec, "live_regress": echo,
            "hard_exit": hard_exit, "n_pass": n_pass,
        }

    confirmations: Dict[str, Any] = {}
    confirmations["part_a_law2"] = _run_official(best_a_nm, best_a_cfg, part_a_dev["CTRL_Rand_L39_r32"], part_a_dev[best_a_nm])
    if best_b_cfg is not None:
        confirmations["part_b_causal_pafc"] = _run_official(best_b_nm, best_b_cfg, part_b_dev["CTRL_B_RevRank"], part_b_dev[best_b_nm])

    # Export overall winner spec for immediate 92 tok/s Live Blind Socratic Interview!
    if best_b_cfg is not None and best_b_sc >= best_a_sc:
        win_nm, win_cfg = best_b_nm, best_b_cfg
    else:
        win_nm, win_cfg = best_a_nm, best_a_cfg
    torch.save({
        "winner_name": win_nm, "sh_scales": sh_frozen,
        "moe_dual_cfgs": win_cfg, "dn_delta_w": None, "fa_delta_w": None, "grader_sha": grader_sha,
    }, out_dir / "stage2b_winner_spec.pt")
    torch.save({
        "winner_name": best_a_nm, "sh_scales": sh_frozen,
        "moe_dual_cfgs": best_a_cfg, "dn_delta_w": None, "fa_delta_w": None, "grader_sha": grader_sha,
    }, out_dir / "stage2b_part_a_spec.pt")

    chk = folder.restore_pristine(verify_exact=True)
    assert chk["byte_exact_restored"], f"Pristine restore failed: {chk}"
    out_p = out_dir / "purify_stage2b_unified_law_bf16.json"
    _atomic_json_save(out_p, {
        "elapsed_s": round(time.time() - t0, 1),
        "grader_sha": grader_sha,
        "protocol_version": PROTOCOL_VERSION,
        "rho_all": rho_all,
        "part_a_tf": part_a_tf, "part_a_dev": part_a_dev, "part_a_winner": best_a_nm,
        "part_b_tf": part_b_tf, "part_b_dev": part_b_dev, "part_b_winner": best_b_nm,
        "overall_winner": win_nm,
        "confirmations": confirmations,
        "pristine_restore": chk,
    })
    print(f"\n[STAGE 2B COMPLETE] Overall Winner={win_nm} | Saved -> {out_p} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
    else:
        run_stage2b(Path(args.cache_dir), Path(args.out_dir))
