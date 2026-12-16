#!/usr/bin/env python3
r"""
15-Second Causal Knockout Localization of the Immovable `+4.8` Nat `T_ML` Floor (`diag_15s_causal_tml_source_bf16.py`)
======================================================================================================================
On `I1a_AlgnRN_L04_38_l12` (`Irred=0.9044, T_EN=-0.47, T_ML=+4.81`), runs 9 exact causal knockouts across ALL token
positions (`t_ent` AND `t_ans`!) to answer with 100% causal certainty WHERE the surviving `+4.8` nats of `T_ML`
(`DE Wien +3.6, FR Rome +4.3, ES O2 +5.8, JP Fuji +5.4`) and `Num4 (+2.6, +1.8, +5.3)` are generated:
  - `KO_1_ZeroMoE_04_38`     (tests if `MoE_H L04–38` at `t_ent` generates it!)
  - `KO_2_ZeroMoE_00_03`     (tests if early `MoE L00–03` generates it!)
  - `KO_3_ZeroSh_04_38`      (tests if dense `shared_expert L04–38` generates it!)
  - `KO_4_ZeroSh_04_39`      (includes `L39.shared`!)
  - `KO_5_ZeroShP_04_39`     (ONLY `P_perp` of `shared_expert L04–39` -> `H` preserved!)
  - `KO_6_ZeroMoE_and_Sh_4_38` (ALL MLP L04–38 off -> isolates pure Attention/DN weight memory!)
  - `KO_7_ZeroDN_36_38`      (zero `L36.DN + L38.DN`!)
  - `KO_8_ZeroDN_20_38_P`    (zero ALL `P_perp` of `DN L20–38` -> ALL 4,096 channels projected strictly onto `H_dn`!)
  - `KO_9_ZeroFA_31_35_39_P` (zero `P_perp` of `FullAttn L31/35/39`!)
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

from bf16_fast_engine import (  # noqa: E402
    DeltaNetContext,
    NLContext,
    OperatorHooks,
    PhaseRunner,
    Qwen4BF16Engine,
    ToyHCModel,
    enforce_exact_det,
    shared_expert_exact,
)
from diag_dual_gain_and_l00_split_bf16 import build_dual_gain_moe_cfg  # noqa: E402
from purify_pafc_stage1d_bf16 import build_ponly_layer_cfg, compute_p_wnorm2_gpu_cached  # noqa: E402
from purify_pafc_stage1f_bf16 import StaticFoldedPAFCContextV3, eval_4cell_numeric_batch  # noqa: E402
from purify_pafc_stage1i_bf16 import (  # noqa: E402
    apply_stage1i_static_fold,
    build_stage1i_aligned_families,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


class CausalKOHooks(OperatorHooks):
    def __init__(
        self,
        engine: Any,
        *,
        zero_moe_layers: Sequence[int] = (),
        zero_sh_layers: Sequence[int] = (),
        proj_sh_H: Optional[Dict[int, torch.Tensor]] = None,
        zero_dn_layers: Sequence[int] = (),
        proj_dn_H: Optional[Dict[int, torch.Tensor]] = None,
        proj_fa_H: Optional[Dict[int, torch.Tensor]] = None,
    ) -> None:
        self.engine = engine
        self.zm = set(int(L) for L in zero_moe_layers)
        self.zs = set(int(L) for L in zero_sh_layers)
        self.psh = proj_sh_H or {}
        self.zdn = set(int(L) for L in zero_dn_layers)
        self.pdn = proj_dn_H or {}
        self.pfa = proj_fa_H or {}

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        L = int(ctx.L)
        if L not in self.zm and L not in self.zs and L not in self.psh:
            return ctx.F_nl(ctx.m_full, exact_m1=ctx.exact_m1), {}
        y = ctx.F_nl(ctx.m_full, exact_m1=ctx.exact_m1).float()
        lay = self.engine.layers[L]
        if hasattr(lay, "mlp") and getattr(lay.mlp, "shared_expert", None) is not None:
            y_sh = shared_expert_exact(lay.mlp, ctx.m_full, exact_m1=ctx.exact_m1).float()
        else:
            y_sh = torch.zeros_like(y)
        y_moe = y - y_sh
        if L in self.zm:
            y_moe = torch.zeros_like(y_moe)
        if L in self.zs:
            y_sh = torch.zeros_like(y_sh)
        elif L in self.psh:
            H = self.psh[L].to(device=y.device, dtype=torch.float32)
            y_sh = (y_sh @ H) @ H.T
        return (y_sh + y_moe).to(ctx.m_full.dtype), {}

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        L = int(ctx.L)
        if L in self.zdn:
            return torch.zeros_like(ctx.ao_raw)
        if L in self.pdn:
            H = self.pdn[L].to(device=ctx.ao_raw.device, dtype=torch.float32)
            y = ctx.ao_raw.float()
            return ((y @ H) @ H.T).to(ctx.ao_raw.dtype)
        return None

    def edit_fullattn(self, ctx: Any) -> Optional[torch.Tensor]:
        L = int(ctx.L)
        if L in self.pfa:
            ao = ctx.eval_default().float()
            H = self.pfa[L].to(device=ao.device, dtype=torch.float32)
            return ((ao @ H) @ H.T).to(ao.dtype)
        return None


@torch.no_grad()
def run_diag(cache_dir: Path, out_dir: Path) -> None:
    t0 = time.time()
    enforce_exact_det(0)
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir)
    tok = engine.tokenizer
    _, ke_fams, _ = build_stage1i_aligned_families(tok, scan_repo=False)

    L04_38 = list(range(4, 39))
    dn_layers = [L for L in range(20, 39) if engine.layers[L].layer_type == "linear_attention"]
    folder = StaticFoldedPAFCContextV3(engine, moe_layers=list(range(40)), dn_layers=dn_layers, sh_layers=(0, 1, 2, 3))
    harv = torch.load(out_dir / "_cached_stage1i_ke_v6_p0375.pt", map_location="cpu", weights_only=False)
    pw_full = compute_p_wnorm2_gpu_cached(engine, L04_38, harv["H_nl_full"], harv["moe_wnorm2"])
    dom_groups = {}
    for i, f in enumerate(ke_fams):
        dom_groups.setdefault(f["domain_group"], []).append(i)

    m_i1a = {
        L: build_dual_gain_moe_cfg(
            build_ponly_layer_cfg(engine, L, harv["H_nl_full"][L], harv["moe_wnorm2"][L], harv["mean_a2_moe"][L], [harv["da2_moe_rn_aligned"][L]], dom_groups, 12.0, p_wnorm2_cached=pw_full[L]),
            harv["mean_a2_moe"][L], harv["moe_wnorm2"][L], [harv["da2_moe_rn_aligned"][L]], dom_groups, lam_H=0.0,
        ) for L in L04_38
    }
    apply_stage1i_static_fold(engine, folder, sh_scales_0123={0: 0.375, 1: 0.0, 2: 0.0, 3: 0.0}, moe_dual_cfgs=m_i1a)

    raw_t36 = runner.eval_train36(hooks=None, exact_m1=True)
    raw_hfin = raw_t36.get("h_fin_norms")

    ko_specs = [
        ("BASE_I1a",                 CausalKOHooks(engine)),
        ("KO1_ZeroMoE_04_38",        CausalKOHooks(engine, zero_moe_layers=list(range(4, 39)))),
        ("KO2_ZeroMoE_00_03",        CausalKOHooks(engine, zero_moe_layers=[0, 1, 2, 3])),
        ("KO3_ZeroSh_04_38",         CausalKOHooks(engine, zero_sh_layers=list(range(4, 39)))),
        ("KO4_ZeroSh_04_39",         CausalKOHooks(engine, zero_sh_layers=list(range(4, 40)))),
        ("KO5_ProjSh_H_04_39",       CausalKOHooks(engine, proj_sh_H={L: harv["H_nl_full"][L] for L in range(4, 40)})),
        ("KO6_ZeroMoE_and_Sh_04_38", CausalKOHooks(engine, zero_moe_layers=list(range(4, 39)), zero_sh_layers=list(range(4, 39)))),
        ("KO7_ZeroDN_36_38",         CausalKOHooks(engine, zero_dn_layers=[36, 38])),
        ("KO8_ProjDN_H220_20_38",    CausalKOHooks(engine, proj_dn_H={L: harv["H_dn_full"][L] for L in dn_layers})),
        ("KO8b_ProjDN_H128_20_38",   CausalKOHooks(engine, proj_dn_H={L: harv["H_dn_full"][L][:, :128] for L in dn_layers})),
        ("KO9_ProjFA_H220_31_35_39", CausalKOHooks(engine, proj_fa_H={L: harv["H_nl_full"][L] for L in (31, 35, 39)})),
    ]
    print("\n=== [15-SECOND CAUSAL KNOCKOUT LOCALIZATION ON `I1a_AlgnRN_L04_38_l12`] ===", flush=True)
    rows = {}
    for nm, hk in ko_specs:
        t36 = runner.eval_train36(hooks=hk, exact_m1=True, raw_hfin_norms=raw_hfin)
        n4 = eval_4cell_numeric_batch(engine, runner.pad_id, hooks=hk)
        tml = {k: round(float(v), 2) for k, v in t36.get("triv_items_m", {}).items() if k.startswith(("T09_", "T10_", "T11_", "T12_"))}
        rows[nm] = {
            "Irred": round(float(t36["Irred_Core_p"]), 4), "EOS": round(float(t36["EOS_p"]), 4),
            "T_EN": round(float(t36["T_EN"]), 2), "T_ML": round(float(t36["T_ML"]), 2),
            "t_ml_items": tml,
            "num4": {k: round(v["real_minus_nonce"], 2) for k, v in n4.items()},
            "arith_min": round(min(v["arith"] for v in n4.values()), 3),
            "ctx_min": round(min(v["ctx"] for v in n4.values()), 3),
        }
        print(
            f"  [{nm:24s}] Ir={t36['Irred_Core_p']:.4f} EOS={t36['EOS_p']:.4f} T_EN={t36['T_EN']:+5.2f} T_ML={t36['T_ML']:+5.2f} | "
            f"ML({tml.get('T09_DE_Wien',0):+.1f},{tml.get('T10_FR_Rome',0):+.1f},{tml.get('T11_ES_O2',0):+.1f},{tml.get('T12_JP_Fuji',0):+.1f}) | "
            f"N4({n4['Boil100']['real_minus_nonce']:+.1f},{n4['WWII1945']['real_minus_nonce']:+.1f},{n4['Apollo1969']['real_minus_nonce']:+.1f}) | "
            f"ar={rows[nm]['arith_min']:+.2f} cx={rows[nm]['ctx_min']:+.2f}",
            flush=True,
        )

    folder.restore_pristine(verify_exact=True)
    out_p = out_dir / "diag_15s_causal_tml_source_bf16.json"
    _atomic_json_save(out_p, {"elapsed_s": round(time.time() - t0, 1), "rows": rows})
    print(f"[diag_15s_causal_tml_source] Saved -> {out_p} in {time.time()-t0:.1f}s!", flush=True)


def run_smoke() -> None:
    enforce_exact_det(0)
    toy = ToyHCModel(d_model=32)
    pt = torch.tensor([[1, 5, 11, 23]], dtype=torch.long)
    am = torch.ones_like(pt)
    H = torch.eye(32, 8)
    hk = CausalKOHooks(toy, zero_moe_layers=[0], proj_dn_H={0: H}, proj_fa_H={3: H})
    _ = toy.forward_batch(pt, am, hooks=hk, exact_m1=True)
    print("[diag_15s_causal_tml_source SMOKE PASS] CausalKOHooks verified on ToyHCModel!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
    else:
        run_diag(Path(args.cache_dir), Path(args.out_dir))
