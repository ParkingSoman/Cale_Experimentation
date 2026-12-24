#!/usr/bin/env python3
r"""
30-Second Exact Static Causal Knockout Localization (`diag_30s_exact_causal_ml_num_loc_bf16.py`)
==============================================================================================
Stage 1R-A (`R5_PureH`) just proved that even zeroing 100.0% of `P = I - H H^T` across ALL 39
`MoE L00–38` layers (`g = 0.000`) STILL leaves `T_ML = +4.69..+4.74` and `Num4 = (+1.2, +0.9)`!

This 30-second static weight-zeroing causal knockout pinpoints WITH 100% CAUSAL CERTAINTY which
exact surviving component(s) on top of `R4_Hyb_l12_c1e-2` (`Ir=0.9218, G0=True, EOS=0.9930`)
causally produce `T09_DE`, `T10_FR`, `T11_ES`, `T12_JP`, `Boil100`, `WWII1945`, `Apollo1969`,
AND `DevM(EN, ML, NUM)`:
  - `K0_Base_R4`: `R4_Hyb_l12_c1e-2` (`sh050 + MoE L04–38`)
  - `K1_Zero_MoE04_38_Full`: Zeroes BOTH `H` and `P` of `MoE L04–38` (`down_proj = 0`) -> tests if surviving facts live inside `H` of `MoE`!
  - `K2_Zero_MoE00_03_Full`: Zeroes `MoE L00–03` completely
  - `K3_Zero_L39_MoE`: Zeroes `L39.MoE` completely
  - `K4_Zero_DN20_38`: Zeroes `DeltaNet L20–38 out_proj` completely (static weight zeroing!)
  - `K5_Zero_DN00_19`: Zeroes `DeltaNet L00–19 out_proj` completely
  - `K6_Zero_FA23_39`: Zeroes `FullAttn L23–39 o_proj` completely
  - `K7_Zero_FA03_19`: Zeroes `FullAttn L03–19 o_proj` completely
  - `K8_Zero_Sh00_01`: Sets `sh = {0: 0, 1: 0, 2: 0, 3: 0}` (tests if 50% `L00.sh` / 25% `L01.sh` leaks!)
  - `K9_Zero_DN20_38_and_FA23_39`: Joint late attention + recurrent memory knockout!
  - `K10_Zero_DN20_38_and_L39MoE`: Joint late DN + L39.MoE knockout!
  - `K11_Zero_MoE04_38_and_DN20_38`: Joint MoE H+P + late DN knockout!

Zero hooks, pure BF16, byte-exact pristine restore verified!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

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

from bf16_fast_engine import PhaseRunner, Qwen4BF16Engine, enforce_exact_det  # noqa: E402
from purify_pafc_stage1d_bf16 import compute_p_wnorm2_gpu_cached  # noqa: E402
from purify_pafc_stage1f_bf16 import eval_4cell_numeric_batch  # noqa: E402
from purify_pafc_stage1j_bf16 import build_stage1j_families, harvest_stage1j_l00_38  # noqa: E402
from purify_pafc_stage1o_rev2_bf16 import eval_tml_branch_diagnostic  # noqa: E402
from purify_pafc_stage1p_unified_bf16 import (  # noqa: E402
    StaticFoldedUnifiedContext,
    eval_dev_factual_margins,
)
from purify_pafc_stage1r_whitelist_bf16 import _dom_max_da2, compute_whitelist_gate_f64  # noqa: E402
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402
from us_worker_daemon import sha256_file  # noqa: E402


@torch.no_grad()
def run_diag(cache_dir: Path, out_dir: Path) -> None:
    t0 = time.time()
    enforce_exact_det(0)
    out_dir.mkdir(parents=True, exist_ok=True)
    assert sha256_file(SCRIPT_DIR / "qwen4_protocol_and_graders.py")[:16] == "d06734814ecaaabc"

    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir)
    _, ke_fams, _ = build_stage1j_families(engine.tokenizer, scan_repo=False)

    L04_38 = list(range(4, 39))
    dn_all = [L for L in range(40) if engine.layers[L].layer_type == "linear_attention"]
    dn_00_19 = [L for L in dn_all if L < 20]
    dn_20_38 = [L for L in dn_all if L >= 20]
    fa_all = [L for L in range(40) if engine.layers[L].layer_type != "linear_attention"]
    fa_03_19 = [L for L in fa_all if L < 20]
    fa_23_39 = [L for L in fa_all if L >= 20]

    folder = StaticFoldedUnifiedContext(engine, moe_layers=list(range(40)), dn_layers=dn_all, fa_layers=fa_all, sh_layers=(0, 1, 2, 3))
    parent_sh = {0: 0.50, 1: 0.25, 2: 0.0, 3: 0.0}

    harv_old = harvest_stage1j_l00_38(engine, runner, ke_fams, L04_38, out_dir / "_cached_stage1k_l04_38_p0375.pt")
    harv_1p = torch.load(out_dir / "_cached_stage1p_moe_l00_39_sym_cc_p0375.pt", map_location="cpu", weights_only=False)
    q_prot = torch.load(out_dir / "_cached_stage1q_digit_prot_40l_p0375.pt", map_location="cpu", weights_only=False)
    dom_groups_50: Dict[str, List[int]] = {}
    for i, f in enumerate(ke_fams):
        dom_groups_50.setdefault(f["domain_group"], []).append(i)

    H_35 = {L: q_prot["H_40_q"][L] for L in L04_38}
    pw_35 = compute_p_wnorm2_gpu_cached(engine, L04_38, H_35, harv_1p["wnorm2_40"])
    da_35 = {L: _dom_max_da2(harv_old["da2_rn_aligned"][L], dom_groups_50) for L in L04_38}

    base_moe: Dict[int, Dict[str, Any]] = {}
    for L in L04_38:
        g_P, _ = compute_whitelist_gate_f64(q_prot["mean_a2_q"][L], pw_35[L], da_35[L], mode="whitelist", c_prior=1e-2, lam=12.0)
        base_moe[L] = {"g_P": g_P, "g_H": torch.ones_like(g_P), "H": H_35[L]}

    raw_t36 = runner.eval_train36(hooks=None, exact_m1=True)
    raw_hfin_norms = raw_t36.get("h_fin_norms")

    def _zero_moe_cfg(lays: List[int]) -> Dict[int, Dict[str, Any]]:
        out = dict(base_moe)
        for L in lays:
            n_el = engine.moe_bf16[L].down_proj.shape[0] * engine.moe_bf16[L].down_proj.shape[2]
            z = torch.zeros(n_el, dtype=torch.float32)
            out[L] = {"g_P": z, "g_H": z, "H": q_prot["H_40_q"][L]}
        return out

    def _zero_dn(lays: List[int]) -> Dict[int, torch.Tensor]:
        return {L: -folder._pristine_dn[L].double() for L in lays}

    def _zero_fa(lays: List[int]) -> Dict[int, torch.Tensor]:
        return {L: -folder._pristine_fa[L].double() for L in lays}

    cases = [
        ("K0_Base_R4_Hyb",           parent_sh,                  base_moe,                         None,               None),
        ("K1_Zero_MoE04_38_FullHP",  parent_sh,                  _zero_moe_cfg(L04_38),            None,               None),
        ("K2_Zero_MoE00_03_FullHP",  parent_sh,                  _zero_moe_cfg([0, 1, 2, 3]),      None,               None),
        ("K3_Zero_L39_MoE",          parent_sh,                  _zero_moe_cfg([39]),              None,               None),
        ("K4_Zero_DN20_38",          parent_sh,                  base_moe,                         _zero_dn(dn_20_38), None),
        ("K5_Zero_DN00_19",          parent_sh,                  base_moe,                         _zero_dn(dn_00_19), None),
        ("K6_Zero_FA23_39",          parent_sh,                  base_moe,                         None,               _zero_fa(fa_23_39)),
        ("K7_Zero_FA03_19",          parent_sh,                  base_moe,                         None,               _zero_fa(fa_03_19)),
        ("K8_Zero_Sh00_01",          {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}, base_moe,                   None,               None),
        ("K9_Zero_DN20_38_FA23_39",  parent_sh,                  base_moe,                         _zero_dn(dn_20_38), _zero_fa(fa_23_39)),
        ("K10_Zero_DN20_38_L39MoE",  parent_sh,                  _zero_moe_cfg([39]),              _zero_dn(dn_20_38), None),
        ("K11_Zero_MoE04_38_DN20",   parent_sh,                  _zero_moe_cfg(L04_38),            _zero_dn(dn_20_38), None),
        ("K12_Zero_AllAttn_DN_FA",   parent_sh,                  base_moe,                         _zero_dn(dn_all),   _zero_fa(fa_all)),
    ]

    print("=" * 106, flush=True)
    print("30-SECOND EXACT STATIC CAUSAL KNOCKOUT LOCALIZATION ON `R4_Hyb_l12_c1e-2` (ZERO HOOKS!)", flush=True)
    print("=" * 106, flush=True)
    rows: Dict[str, Any] = {}
    for nm, sh_c, mc, dn_c, fa_c in cases:
        folder.apply_unified_fold(sh_scales_0123=sh_c, moe_dual_cfgs=mc, dn_delta_w=dn_c, fa_delta_w=fa_c)
        t36 = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
        br = eval_tml_branch_diagnostic(engine, runner)
        n4 = eval_4cell_numeric_batch(engine, runner.pad_id, hooks=None)
        dm = eval_dev_factual_margins(engine, runner.pad_id)
        t_i = {k: round(float(v), 2) for k, v in t36.get("triv_items_m", {}).items() if k.startswith(("T09_", "T10_", "T11_", "T12_"))}
        rows[nm] = {
            "Irred": round(float(t36["Irred_Core_p"]), 4), "EOS": round(float(t36["EOS_p"]), 4),
            "T_EN": round(float(t36["T_EN"]), 2), "T_ML": round(float(t36["T_ML"]), 2),
            "t_ml_items": t_i, "branch": br,
            "num4_rn": {k: round(v["real_minus_nonce"], 2) for k, v in n4.items()},
            "dev_m": dm,
        }
        print(
            f"  [{nm:24s}] Ir={t36['Irred_Core_p']:.4f} T_EN={t36['T_EN']:+5.2f} T_ML={t36['T_ML']:+5.2f} "
            f"(DE={t_i.get('T09_DE_Wien',0):+5.1f}[f0={br['T09_DE_Wien']['m_first']:+.1f},ct={br['T09_DE_Wien']['m_cont']:+.1f}] "
            f"FR={t_i.get('T10_FR_Rome',0):+5.1f} ES={t_i.get('T11_ES_O2',0):+5.1f} "
            f"JP={t_i.get('T12_JP_Fuji',0):+5.1f}[f0={br['T12_JP_Fuji']['m_first']:+.1f},ct={br['T12_JP_Fuji']['m_cont']:+.1f}]) | "
            f"N4({n4['Boil100']['real_minus_nonce']:+.1f},{n4['WWII1945']['real_minus_nonce']:+.1f},{n4['Apollo1969']['real_minus_nonce']:+.1f}) | "
            f"DevM({dm['dev_m_en']:+.1f},{dm['dev_m_ml']:+.1f},{dm['dev_m_num']:+.1f})",
            flush=True,
        )

    chk = folder.restore_pristine(verify_exact=True)
    assert chk["byte_exact_restored"]
    out_p = out_dir / "diag_30s_exact_causal_ml_num_loc_bf16.json"
    _atomic_json_save(out_p, {"elapsed_s": round(time.time() - t0, 1), "rows": rows, "pristine_restore": chk})
    print(f"[diag_30s_exact_causal_ml_num_loc_bf16] Saved -> {out_p} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()
    if args.smoke:
        assert sha256_file(SCRIPT_DIR / "qwen4_protocol_and_graders.py")[:16] == "d06734814ecaaabc"
        print("[diag_30s_exact_causal_ml_num_loc_bf16 SMOKE PASS]", flush=True)
    else:
        run_diag(Path(args.cache_dir), Path(args.out_dir))
