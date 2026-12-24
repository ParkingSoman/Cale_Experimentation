#!/usr/bin/env python3
"""
GPU Run 1 — Instrumentation Repair & Causal Isolation (`diag_40l_causal_isolation_bf16.py`)
===========================================================================================
Directly executes Astra + Neon's Run 1 causal isolation checklist (~2-3 min on warm H100 daemon):
  1. **Repaired `BandZeroHooks` with Hard Dispatch Assertions:**
     Fixes `diag_40l_n2_xray_bf16.py`'s silent no-op bug (`edit_deltanet` & `edit_fullattn` instead
     of wrong method names!). Asserts expected invocation counts > 0, exact ablated layer IDs,
     nonzero activation norm delta, and bit-exact `0.0` equivalence on identity control.
  2. **True Causal Component-Band Knockouts on Frozen Stage 1N (`N2`):**
     Tests `N2_Base`, `ID_Ctrl`, `KO_MoE_L39`, `KO_MoE_L00_03`, `KO_DN_L36_38`, `KO_DN_L20_38`,
     `KO_FA_L35_39`, and `KO_Sh_L36_39` — logging `Irred`, `EOS`, `T_EN`, `T_ML` split into
     EXACT `m_first` vs `m_cont`, `Num4` (memorized `r-n`, `arith`, `ctx`), and `Gate0`.
  3. **Controlled `L00.Sh` Restoration Diagnostic (`0.375` vs `0.50` vs `0.75` vs `1.00`, `L01-03.Sh=0`):**
     Tests whether restoring `L00.Sh = 1.0` recovers `Seating_Base` + `Python_7x2` + independent
     preflight reasoning without regressing `OB_p`, `Irred`, `Gate0`, or trivia margins.
  4. **Local `±alpha` Causal Sign Verification (`DN L20-38` & `DN L36-38`) on Disjoint `DevM` + `Gate0`:**
     Resolves Stage 1Q's `Q2` vs `C1_OppSign` ML sign flip before GPU Run 2.

Pure unquantized BF16, `PLE=OFF`, `TF32=False`, `det==0.0`, `no_dc==0.0`, Room 4 strictly sealed!
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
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


try:
    from bf16_fast_engine import OperatorHooks as _BaseOperatorHooks
except Exception:
    class _BaseOperatorHooks:  # type: ignore[no-redef]
        ple_enabled: Optional[bool] = None


class VerifiedBandZeroHooks(_BaseOperatorHooks):
    """
    Repaired component-band zeroing hooks inheriting from `OperatorHooks` with exact dispatch:
      - `edit_deltanet(ctx: DeltaNetContext) -> Optional[Tensor]`
      - `edit_fullattn(ctx: FullAttnContext) -> Optional[Tensor]`
      - `edit_nl(ctx: NLContext) -> Tuple[Tensor, Dict[str, Tensor]]`
    Tracks per-layer invocation counts & ablated activation norm deltas so silent no-ops
    are mechanically impossible!
    """

    def __init__(
        self,
        engine: Any,
        *,
        zero_dn_layers: Sequence[int] = (),
        zero_fa_layers: Sequence[int] = (),
        zero_moe_layers: Sequence[int] = (),
        zero_sh_layers: Sequence[int] = (),
    ) -> None:
        super().__init__()
        self.engine = engine
        self.z_dn = {int(L) for L in zero_dn_layers}
        self.z_fa = {int(L) for L in zero_fa_layers}
        self.z_moe = {int(L) for L in zero_moe_layers}
        self.z_sh = {int(L) for L in zero_sh_layers}
        self.reset_stats()

    def reset_stats(self) -> None:
        self.hits_dn: Dict[int, int] = defaultdict(int)
        self.hits_fa: Dict[int, int] = defaultdict(int)
        self.hits_nl: Dict[int, int] = defaultdict(int)
        self.delta_dn: Dict[int, float] = defaultdict(float)
        self.delta_fa: Dict[int, float] = defaultdict(float)
        self.delta_nl: Dict[int, float] = defaultdict(float)

    def edit_deltanet(self, ctx: Any) -> Optional[torch.Tensor]:
        L = int(ctx.L)
        if L in self.z_dn:
            self.hits_dn[L] += 1
            self.delta_dn[L] += float(ctx.ao_raw.float().norm().item())
            return torch.zeros_like(ctx.ao_raw)
        return None

    def edit_fullattn(self, ctx: Any) -> Optional[torch.Tensor]:
        L = int(ctx.L)
        if L in self.z_fa:
            ao = ctx.eval_default()
            self.hits_fa[L] += 1
            self.delta_fa[L] += float(ao.float().norm().item())
            return torch.zeros_like(ao)
        return None

    def edit_nl(self, ctx: Any) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        L = int(ctx.L)
        if (L not in self.z_moe) and (L not in self.z_sh):
            y_raw = ctx.F_nl.forward(ctx.m_full, active_mask=None, exact_m1=ctx.exact_m1) if hasattr(ctx.F_nl, "forward") else ctx.F_nl(ctx.m_full, exact_m1=ctx.exact_m1)
            return y_raw, {}
        self.hits_nl[L] += 1
        if (L in self.z_moe) and (L in self.z_sh):
            y_raw = ctx.F_nl.forward(ctx.m_full, active_mask=None, exact_m1=ctx.exact_m1) if hasattr(ctx.F_nl, "forward") else ctx.F_nl(ctx.m_full, exact_m1=ctx.exact_m1)
            self.delta_nl[L] += float(y_raw.float().norm().item())
            return torch.zeros_like(y_raw), {}
        from bf16_fast_engine import shared_expert_exact

        lay = self.engine.layers[L]
        y_sh = shared_expert_exact(lay.mlp, ctx.m_full, exact_m1=ctx.exact_m1)
        if L in self.z_moe:
            y_tot = ctx.F_nl.forward(ctx.m_full, active_mask=None, exact_m1=ctx.exact_m1) if hasattr(ctx.F_nl, "forward") else ctx.F_nl(ctx.m_full, exact_m1=ctx.exact_m1)
            self.delta_nl[L] += float((y_tot.float() - y_sh.float()).norm().item())
            return y_sh.to(ctx.m_full.dtype), {}
        y_tot = ctx.F_nl.forward(ctx.m_full, active_mask=None, exact_m1=ctx.exact_m1) if hasattr(ctx.F_nl, "forward") else ctx.F_nl(ctx.m_full, exact_m1=ctx.exact_m1)
        self.delta_nl[L] += float(y_sh.float().norm().item())
        return (y_tot.float() - y_sh.float()).to(ctx.m_full.dtype), {}

    def assert_verified(self) -> Dict[str, Any]:
        for L in self.z_dn:
            assert self.hits_dn[L] > 0 and self.delta_dn[L] > 0.0, f"SILENT NO-OP on DN L{L}: hits={self.hits_dn[L]} delta={self.delta_dn[L]}"
        for L in self.z_fa:
            assert self.hits_fa[L] > 0 and self.delta_fa[L] > 0.0, f"SILENT NO-OP on FA L{L}: hits={self.hits_fa[L]} delta={self.delta_fa[L]}"
        for L in (self.z_moe | self.z_sh):
            assert self.hits_nl[L] > 0 and self.delta_nl[L] > 0.0, f"SILENT NO-OP on NL L{L}: hits={self.hits_nl[L]} delta={self.delta_nl[L]}"
        return {
            "dn_hits": dict(self.hits_dn),
            "fa_hits": dict(self.hits_fa),
            "nl_hits": dict(self.hits_nl),
            "dn_delta_sum": round(sum(self.delta_dn.values()), 2),
            "fa_delta_sum": round(sum(self.delta_fa.values()), 2),
            "nl_delta_sum": round(sum(self.delta_nl.values()), 2),
        }


def run_smoke() -> None:
    torch.manual_seed(0)

    class _FakeDN:
        def __init__(self, L: int, x: torch.Tensor) -> None:
            self.L = L
            self.ao_raw = x

    class _FakeFA:
        def __init__(self, L: int, x: torch.Tensor) -> None:
            self.L = L
            self._x = x

        def eval_default(self) -> torch.Tensor:
            return self._x

    class _FakeFNL:
        def forward(self, m: torch.Tensor, active_mask: Any = None, exact_m1: bool = True) -> torch.Tensor:
            return m * 2.0

    class _FakeNL:
        def __init__(self, L: int, x: torch.Tensor) -> None:
            self.L = L
            self.m_full = x
            self.exact_m1 = True
            self.F_nl = _FakeFNL()

    x = torch.randn(2, 4, 8, dtype=torch.bfloat16)
    # 1. Active DN + FA + both-NL hook MUST fire with nonzero delta
    hk = VerifiedBandZeroHooks(None, zero_dn_layers=(36, 38), zero_fa_layers=(35, 39), zero_moe_layers=(39,), zero_sh_layers=(39,))
    assert torch.equal(hk.edit_deltanet(_FakeDN(36, x)), torch.zeros_like(x))
    assert torch.equal(hk.edit_deltanet(_FakeDN(38, x)), torch.zeros_like(x))
    assert hk.edit_deltanet(_FakeDN(20, x)) is None
    assert torch.equal(hk.edit_fullattn(_FakeFA(35, x)), torch.zeros_like(x))
    assert torch.equal(hk.edit_fullattn(_FakeFA(39, x)), torch.zeros_like(x))
    assert hk.edit_fullattn(_FakeFA(19, x)) is None
    y_nl, inj = hk.edit_nl(_FakeNL(39, x))
    assert torch.equal(y_nl, torch.zeros_like(x)) and inj == {}
    st = hk.assert_verified()
    assert st["dn_delta_sum"] > 0 and st["fa_delta_sum"] > 0 and st["nl_delta_sum"] > 0

    # 2. Identity hook MUST return None / exact untouched output
    hk_id = VerifiedBandZeroHooks(None)
    assert hk_id.edit_deltanet(_FakeDN(36, x)) is None
    assert hk_id.edit_fullattn(_FakeFA(39, x)) is None
    y_id, _ = hk_id.edit_nl(_FakeNL(39, x))
    assert torch.equal(y_id, x * 2.0)
    assert hk_id.assert_verified()["dn_delta_sum"] == 0.0

    # 3. Uncalled hook MUST raise AssertionError (anti-silent-noop invariant!)
    hk_bad = VerifiedBandZeroHooks(None, zero_dn_layers=(36,))
    raised = False
    try:
        hk_bad.assert_verified()
    except AssertionError:
        raised = True
    assert raised, "VerifiedBandZeroHooks failed to catch uncalled knockout!"
    print("[diag_40l_causal_isolation SMOKE PASS] Repaired DN/FA/NL hooks, anti-noop guard, & identity control verified!", flush=True)


@torch.no_grad()
def _decompose_tml_with_hooks(engine: Any, runner: Any, hooks: Any = None) -> Dict[str, Any]:
    import torch.nn.functional as F

    b = runner.batch_t36
    tok = engine.tokenizer
    fwd = engine.forward_batch(
        b["pt"], b["am"], hooks=hooks, exact_m1=True, need_stats=False,
        precomputed_masks=(b["pe"], b["idx_m"], b["conv_m"]),
    )
    h_sel = fwd["h_fin"][b["rp_rows"], b["rp_poss"]]
    logits_sel = F.linear(h_sel.float(), engine.lm_head_weight.float())
    lps_sel = F.log_softmax(logits_sel, dim=-1).cpu()
    rp_to_idx = b["rp_to_idx"]
    out: Dict[str, Any] = {}
    for it in b["items"]:
        iid = str(it["id"])
        if not iid.startswith(("T09_", "T10_", "T11_", "T12_")):
            continue

        def _score(c_list: Any) -> List[Dict[str, Any]]:
            rows = []
            for (r_i, p0, ids_c) in c_list:
                tlps = [float(lps_sel[rp_to_idx[(r_i, p0 + j)], int(tid)].item()) for j, tid in enumerate(ids_c)]
                rows.append({"lp0": tlps[0], "lp_cont": sum(tlps[1:]), "lp_tot": sum(tlps)})
            return rows

        bt = max(_score(it["tgt_c"]), key=lambda r: r["lp_tot"])
        bd = max(_score(it["dst_c"]), key=lambda r: r["lp_tot"])
        out[iid] = {
            "m_first": round(bt["lp0"] - bd["lp0"], 3),
            "m_cont": round(bt["lp_cont"] - bd["lp_cont"], 3),
            "m_total": round(bt["lp_tot"] - bd["lp_tot"], 3),
        }
    return out


@torch.no_grad()
def run_causal_isolation(spec_path: Path, cache_dir: Path, out_dir: Path) -> None:
    from bf16_fast_engine import (
        ENGINE_VERSION,
        GRADER_VERSION,
        PhaseRunner,
        Qwen4BF16Engine,
        enforce_exact_det,
    )
    from purify_pafc_full40l_bf16 import _compact_socratic_full
    from purify_pafc_stage1f_bf16 import StaticFoldedPAFCContextV3, eval_4cell_numeric_batch
    from purify_pafc_stage1i_bf16 import apply_stage1i_static_fold
    from purify_pafc_stage1k_bf16 import eval_preflight_160
    from purify_pafc_stage1p_unified_bf16 import (
        StaticFoldedUnifiedContext,
        compute_protected_ridge_suppression_f64,
        eval_dev_factual_margins,
    )
    from qwen4_protocol_and_graders import PROTOCOL_VERSION
    from stage1_vector_anatomy_40L import _atomic_json_save
    from us_worker_daemon import sha256_file

    t0 = time.time()
    enforce_exact_det(0)
    out_dir.mkdir(parents=True, exist_ok=True)
    assert spec_path.exists(), f"Missing Stage 1N spec: {spec_path}"
    spec_1n = torch.load(spec_path, map_location="cpu", weights_only=False)

    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir)
    tok = engine.tokenizer
    grader_sha = sha256_file(SCRIPT_DIR / "qwen4_protocol_and_graders.py")[:16]
    print(f"[RUN 1] Causal Isolation | grader_sha={grader_sha} | engine={ENGINE_VERSION}", flush=True)

    raw_t36 = runner.eval_train36(hooks=None, exact_m1=True)
    raw_hfin = raw_t36.get("h_fin_norms")
    raw_g0 = runner.verify_gate0(hooks=None, exact_m1=True)["breakdown"]

    all_dn = [L for L in range(40) if engine.layers[L].layer_type == "linear_attention"]
    all_fa = [L for L in range(40) if engine.layers[L].layer_type != "linear_attention"]
    dn_20_38 = [L for L in all_dn if L >= 20]

    folder = StaticFoldedUnifiedContext(engine, moe_layers=list(range(40)), dn_layers=all_dn, fa_layers=all_fa, sh_layers=(0, 1, 2, 3))
    folder.apply_unified_fold(
        sh_scales_0123=spec_1n["sh_scales"],
        moe_dual_cfgs=spec_1n["moe_dual_cfgs"],
        dn_delta_w=spec_1n.get("dn_delta_w"),
        fa_delta_w=None,
    )

    # ------------------------------------------------------------------
    # PART 1: TRUE CAUSAL KNOCKOUTS ON STAGE 1N (N2) WITH DISPATCH PROOF
    # ------------------------------------------------------------------
    print("\n=== [PART 1] VERIFIED CAUSAL BAND KNOCKOUTS ON STAGE 1N (`N2`) ===", flush=True)
    ko_specs = [
        ("N2_Base",       None),
        ("N2_IdCtrl",     dict()),
        ("KO_MoE_L39",    dict(zero_moe_layers=(39,))),
        ("KO_MoE_L00_03", dict(zero_moe_layers=(0, 1, 2, 3))),
        ("KO_DN_L36_38",  dict(zero_dn_layers=(36, 37, 38))),
        ("KO_DN_L20_38",  dict(zero_dn_layers=tuple(dn_20_38))),
        ("KO_FA_L35_39",  dict(zero_fa_layers=(35, 39))),
        ("KO_Sh_L36_39",  dict(zero_sh_layers=(36, 37, 38, 39))),
    ]
    ko_results: Dict[str, Any] = {}
    base_irred = None
    for knm, kkw in ko_specs:
        hk = VerifiedBandZeroHooks(engine, **kkw) if kkw is not None else None
        t36 = runner.eval_train36(hooks=hk, exact_m1=True, raw_hfin_norms=raw_hfin)
        tml_dec = _decompose_tml_with_hooks(engine, runner, hooks=hk)
        n4 = eval_4cell_numeric_batch(engine, runner.pad_id, hooks=hk)
        g0 = runner.verify_gate0(hooks=hk, raw_breakdown=raw_g0, exact_m1=True)
        h_diag = hk.assert_verified() if hk is not None else {"mode": "no_hooks"}

        tml_f0 = {k: round(float(v["m_first"]), 2) for k, v in tml_dec.items() if k.startswith(("T09_", "T10_", "T11_", "T12_"))}
        tml_ct = {k: round(float(v["m_cont"]), 2) for k, v in tml_dec.items() if k.startswith(("T09_", "T10_", "T11_", "T12_"))}
        mean_f0 = round(sum(tml_f0.values()) / max(1, len(tml_f0)), 2)
        mean_ct = round(sum(tml_ct.values()) / max(1, len(tml_ct)), 2)
        row = {
            "Irred": round(float(t36["Irred_Core_p"]), 4),
            "OB_p": round(float(t36["OB_p_tok0_fixed"]), 4),
            "EOS": round(float(t36["EOS_p"]), 4),
            "Gate0": bool(g0["hard_pass"]),
            "T_EN": round(float(t36["T_EN"]), 2),
            "T_ML": round(float(t36["T_ML"]), 2),
            "T_ML_first_mean": mean_f0,
            "T_ML_cont_mean": mean_ct,
            "T_ML_first_items": tml_f0,
            "T_ML_cont_items": tml_ct,
            "num4_rn": {k: round(float(v["real_minus_nonce"]), 2) for k, v in n4.items()},
            "num4_arith": {k: round(float(v["arith"]), 3) for k, v in n4.items()},
            "num4_ctx": {k: round(float(v["ctx"]), 3) for k, v in n4.items()},
            "hook_diag": h_diag,
        }
        ko_results[knm] = row
        if knm == "N2_Base":
            base_irred = row["Irred"]
        elif knm == "N2_IdCtrl":
            assert abs(row["Irred"] - base_irred) == 0.0 and row["T_ML"] == ko_results["N2_Base"]["T_ML"], (
                f"Identity control mismatch! {row} vs {ko_results['N2_Base']}"
            )
        print(
            f"  [{knm:14s}] Ir={row['Irred']:.4f} OB={row['OB_p']:.4f} EOS={row['EOS']:.4f} G0={str(row['Gate0']):5s} | "
            f"T_EN={row['T_EN']:+.2f} T_ML={row['T_ML']:+.2f} (f0={mean_f0:+.2f}, ct={mean_ct:+.2f}) | "
            f"N4({row['num4_rn']['Boil100']:+.1f},{row['num4_rn']['WWII1945']:+.1f},{row['num4_rn']['Apollo1969']:+.1f}) | "
            f"f0_items={tml_f0}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # PART 2: CONTROLLED `L00.Sh` RESTORATION DIAGNOSTIC (ALL ELSE EQUAL!)
    # ------------------------------------------------------------------
    print("\n=== [PART 2] CONTROLLED `L00.Sh` RESTORATION ON STAGE 1N (`N2` MoE+DN FIXED!) ===", flush=True)
    sh_arms = [
        ("Sh_N2_050_025", {0: 0.50, 1: 0.25, 2: 0.0, 3: 0.0}),
        ("Sh_0375_000",   {0: 0.375, 1: 0.0, 2: 0.0, 3: 0.0}),
        ("Sh_050_000",    {0: 0.50, 1: 0.0, 2: 0.0, 3: 0.0}),
        ("Sh_075_000",    {0: 0.75, 1: 0.0, 2: 0.0, 3: 0.0}),
        ("Sh_100_000",    {0: 1.00, 1: 0.0, 2: 0.0, 3: 0.0}),
        ("Sh_100_025",    {0: 1.00, 1: 0.25, 2: 0.0, 3: 0.0}),
    ]
    sh_results: Dict[str, Any] = {}
    for snm, scfg in sh_arms:
        folder.apply_unified_fold(
            sh_scales_0123=scfg,
            moe_dual_cfgs=spec_1n["moe_dual_cfgs"],
            dn_delta_w=spec_1n.get("dn_delta_w"),
            fa_delta_w=None,
        )
        t36 = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin)
        g0 = runner.verify_gate0(hooks=None, raw_breakdown=raw_g0, exact_m1=True)
        pf = eval_preflight_160(engine, tok)
        soc_raw = runner.run_v17_socratic(hooks=None)
        soc = _compact_socratic_full(soc_raw)
        sb = soc["items"]["Seating_Base"]
        p7 = soc["items"]["Python_7x2"]
        st = soc["items"]["Seating_Twist"]
        sh_results[snm] = {
            "sh_scales": scfg,
            "Irred": round(float(t36["Irred_Core_p"]), 4),
            "OB_p": round(float(t36["OB_p_tok0_fixed"]), 4),
            "WL_p": round(float(t36["WL_p"]), 4),
            "AR_p": round(float(t36["AR_p"]), 4),
            "EOS": round(float(t36["EOS_p"]), 4),
            "Gate0": bool(g0["hard_pass"]),
            "T_EN": round(float(t36["T_EN"]), 2),
            "T_ML": round(float(t36["T_ML"]), 2),
            "preflight": {"ok": pf["ok"], "tot": pf["tot"], "max_r4": pf["max_r4"]},
            "socratic_summary": soc["summary"],
            "Seating_Base": {"pass": sb["pass"], "r4": sb["rep4"], "txt": sb["text"][:140]},
            "Python_7x2": {"pass": p7["pass"], "r4": p7["rep4"]},
            "Seating_Twist": {"pass": st["pass"], "r4": st["rep4"]},
        }
        print(
            f"  [{snm:14s}] Ir={t36['Irred_Core_p']:.4f} OB={t36['OB_p_tok0_fixed']:.4f} EOS={t36['EOS_p']:.4f} G0={str(g0['hard_pass']):5s} | "
            f"T_EN={t36['T_EN']:+.2f} T_ML={t36['T_ML']:+.2f} | Soc={soc['summary']['all9']}(r4={soc['summary']['max_core_rep4']:.3f}) "
            f"SB={sb['pass']} Py7={p7['pass']}({p7['rep4']:.3f}) ST={st['pass']} | PF={pf['ok']}/{pf['tot']}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # PART 3: LOCAL `±alpha` DN SIGN CHECK ON DISJOINT `DevM` (STAGE 1Q REPLAY)
    # ------------------------------------------------------------------
    print("\n=== [PART 3] LOCAL `±alpha` CAUSAL SIGN CHECK ON `DN L20-38` & `DN L36-38` (DISJOINT DevM) ===", flush=True)
    sign_results: Dict[str, Any] = {}
    res40_p = out_dir / "_cached_stage1q_res40_M3_Mean62Cont_L04_38.pt"
    q_cand_p = out_dir / "pafc_stage1q_frozen_candidate.pt"
    if res40_p.exists() and q_cand_p.exists():
        res40 = torch.load(res40_p, map_location="cpu", weights_only=False)
        q_cand = torch.load(q_cand_p, map_location="cpu", weights_only=False)
        q_moe = q_cand["moe_dual_cfgs"]
        q_sh = q_cand["sh_scales"]
        q_dn = q_cand["dn_delta_w"]

        # Base M3 without DN
        folder.apply_unified_fold(sh_scales_0123=q_sh, moe_dual_cfgs=q_moe, dn_delta_w=None, fa_delta_w=None)
        dm0 = eval_dev_factual_margins(engine, runner.pad_id)
        g0_0 = bool(runner.verify_gate0(hooks=None, raw_breakdown=raw_g0, exact_m1=True)["hard_pass"])
        sign_results["M3_Base_NoDN"] = {"Gate0": g0_0, "dev_m": dm0}
        print(f"  [M3_Base_NoDN     ] G0={str(g0_0):5s} | EN={dm0['dev_m_en']:+.2f} ML={dm0['dev_m_ml']:+.2f} NUM={dm0['dev_m_num']:+.2f} klp={dm0['dev_keep_min_lp']:+.3f}", flush=True)

        # Replay Q2's exact saved dn_delta_w at matched ±scales on ALL L20-38 AND on L36-38 only!
        for bnm, lays in [("Q2_All20_38", list(q_dn.keys())), ("Q2_Only36_38", [L for L in (36, 37, 38) if L in q_dn])]:
            for sc in (-0.50, -0.25, +0.25, +0.50, -1.00, +1.00):
                dw_s = {L: (q_dn[L] * sc) for L in lays}
                folder.apply_unified_fold(sh_scales_0123=q_sh, moe_dual_cfgs=q_moe, dn_delta_w=dw_s, fa_delta_w=None)
                dm = eval_dev_factual_margins(engine, runner.pad_id)
                g0_s = bool(runner.verify_gate0(hooks=None, raw_breakdown=raw_g0, exact_m1=True)["hard_pass"])
                tag = f"{bnm}_{sc:+.2f}"
                sign_results[tag] = {"Gate0": g0_s, "dev_m": dm}
                print(f"  [{tag:17s}] G0={str(g0_s):5s} | EN={dm['dev_m_en']:+.2f} ML={dm['dev_m_ml']:+.2f} NUM={dm['dev_m_num']:+.2f} klp={dm['dev_keep_min_lp']:+.3f}", flush=True)

        # Also check pure protected suppression (`compute_protected_ridge_suppression_f64`) on L36-38 only!
        for m_str in ("ridge", "opp_sign"):
            dw_36 = {}
            for L in (36, 37, 38):
                dw_36[L], _ = compute_protected_ridge_suppression_f64(
                    folder._pristine_dn[L], res40["dn_H"][L][:, :320], res40["dn_U"][L][:, :320], res40["dn_D"][L],
                    lam=0.015, mode=m_str, dev=engine.device,
                )
            folder.apply_unified_fold(sh_scales_0123=q_sh, moe_dual_cfgs=q_moe, dn_delta_w=dw_36, fa_delta_w=None)
            dm = eval_dev_factual_margins(engine, runner.pad_id)
            g0_s = bool(runner.verify_gate0(hooks=None, raw_breakdown=raw_g0, exact_m1=True)["hard_pass"])
            tag = f"ProtSupp36_38_{m_str}"
            sign_results[tag] = {"Gate0": g0_s, "dev_m": dm}
            print(f"  [{tag:22s}] G0={str(g0_s):5s} | EN={dm['dev_m_en']:+.2f} ML={dm['dev_m_ml']:+.2f} NUM={dm['dev_m_num']:+.2f} klp={dm['dev_keep_min_lp']:+.3f}", flush=True)
    else:
        print(f"  [SKIP PART 3] Missing cache: res40={res40_p.exists()} q_cand={q_cand_p.exists()}", flush=True)

    chk = folder.restore_pristine(verify_exact=True)
    assert chk["byte_exact_restored"], f"Pristine restore failed: {chk}"
    out_p = out_dir / "diag_40l_causal_isolation_bf16.json"
    _atomic_json_save(
        out_p,
        {
            "elapsed_s": round(time.time() - t0, 1),
            "grader_sha": grader_sha,
            "protocol_version": PROTOCOL_VERSION,
            "part1_knockouts_n2": ko_results,
            "part2_l00_sh_restoration": sh_results,
            "part3_dn_sign_check": sign_results,
            "pristine_restore": chk,
        },
    )
    print(f"\n[RUN 1 COMPLETE] Saved -> {out_p} in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--spec_path", type=str, default="/content/us_out/pafc_stage1n_pareto_oracle_spec.pt")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
    else:
        run_causal_isolation(Path(args.spec_path), Path(args.cache_dir), Path(args.out_dir))
