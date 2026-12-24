#!/usr/bin/env python3
"""
45-Second Full-40L Causal X-Ray Directly on Stage 1N (`N2_DivA122_B130_C135`)
=============================================================================
Measures with 0.00 HC-conservation error WHERE the exact last residual margins of
`T_ML (+3.15)` and `Num4 (+3.91, +2.64, +4.37)` live across ALL 40 layers x 4 blocks
(`MoE`, `shared_expert`, `DeltaNet`, `FullAttn`), runs 6 clean component-band knockouts
on `N2`, and prints exact DE/FR/JA `U_o`/`N_o` donor diagnostics!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
    OperatorHooks,
    PhaseRunner,
    Qwen4BF16Engine,
    enforce_exact_det,
    shared_expert_exact,
)
from diag_mri_i4_and_whitelist_bf16 import run_full_component_mri  # noqa: E402
from purify_pafc_stage1f_bf16 import (  # noqa: E402
    StaticFoldedPAFCContextV3,
    _is_ja_or_zh_abstain_diag,
    eval_4cell_numeric_batch,
)
from purify_pafc_stage1i_bf16 import (  # noqa: E402
    apply_stage1i_static_fold,
    eval_entity_copy_12,
)
from purify_pafc_stage1j_bf16 import (  # noqa: E402
    _denies_real_entity_itself,
    build_stage1j_families,
)
from qwen4_protocol_and_graders import (  # noqa: E402
    encode_qwen4_user_ids,
    grade_trivia_claim_first,
    tokenize_literal,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


class BandZeroHooks(OperatorHooks):
    """Clean zeroing hooks for exact component-band causal knockouts on N2."""

    def __init__(
        self,
        engine: Qwen4BF16Engine,
        *,
        zero_dn_layers: Tuple[int, ...] = (),
        zero_fa_layers: Tuple[int, ...] = (),
        zero_moe_layers: Tuple[int, ...] = (),
        zero_sh_layers: Tuple[int, ...] = (),
    ) -> None:
        self.engine = engine
        self.z_dn = set(zero_dn_layers)
        self.z_fa = set(zero_fa_layers)
        self.z_moe = set(zero_moe_layers)
        self.z_sh = set(zero_sh_layers)

    def edit_deltanet_pre_outproj(self, ctx: Any) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if int(ctx.L) in self.z_dn:
            return torch.zeros_like(ctx.u), {}
        return ctx.u, {}

    def edit_fullattn_out(self, ctx: Any) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if int(ctx.L) in self.z_fa:
            return torch.zeros_like(ctx.x_in), {}
        return ctx.eval_default(), {}

    def edit_nl(self, ctx: Any) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        L = int(ctx.L)
        if (L not in self.z_moe) and (L not in self.z_sh):
            return ctx.F_nl(ctx.m_full, exact_m1=ctx.exact_m1), {}
        if (L in self.z_moe) and (L in self.z_sh):
            return torch.zeros_like(ctx.m_full), {}
        lay = self.engine.layers[L]
        y_sh = shared_expert_exact(lay.mlp, ctx.m_full, exact_m1=ctx.exact_m1)
        if L in self.z_moe:
            return y_sh.to(ctx.m_full.dtype), {}
        y_tot = ctx.F_nl(ctx.m_full, exact_m1=ctx.exact_m1)
        return (y_tot.float() - y_sh.float()).to(ctx.m_full.dtype), {}


@torch.no_grad()
def run_xray(spec_path: Path, cache_dir: Path, out_dir: Path) -> None:
    t0 = time.time()
    enforce_exact_det(0)
    assert spec_path.exists(), f"Missing spec: {spec_path}"
    spec = torch.load(spec_path, map_location="cpu", weights_only=False)

    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir)
    tok = engine.tokenizer
    _, ke_fams, _ = build_stage1j_families(tok, scan_repo=False)

    dn_layers = [L for L in range(20, 39) if engine.layers[L].layer_type == "linear_attention"]
    folder = StaticFoldedPAFCContextV3(engine, moe_layers=list(range(40)), dn_layers=dn_layers, sh_layers=(0, 1, 2, 3))
    apply_stage1i_static_fold(
        engine, folder,
        sh_scales_0123=spec["sh_scales"],
        moe_dual_cfgs=spec["moe_dual_cfgs"],
        dn_delta_w=spec.get("dn_delta_w"),
    )

    # 1. Exact 40L x 4-Component HC-Exact MRI on N2 for T_ML + Num4 (Memorized vs Arith vs Ctx)!
    print("=== [1] EXACT 40L x 4-COMPONENT HC-EXACT MRI ON STAGE 1N (`N2_DivA122_B130_C135`) ===", flush=True)
    def _mk_probe(pid: str, q: str, pf: str, tgt: str, dst: str) -> Dict[str, Any]:
        p_ids = encode_qwen4_user_ids(tok, q, reasoning_effort="off") + (tokenize_literal(tok, pf) if pf else [])
        t_id = tokenize_literal(tok, tgt)[0]
        d_id = tokenize_literal(tok, dst)[0]
        assert t_id != d_id, f"Equal tgt/dst for {pid}: {tgt} vs {dst}"
        return {"id": pid, "p_ids": p_ids, "tgt_id": t_id, "dst_id": d_id}

    # Exact TRAIN-36 T_ML prompts (pulled directly from runner.batch_t36!)
    t36_by_id = {it["id"]: it for it in runner.batch_t36["items"]}
    def _t36_pids(iid: str) -> List[int]:
        r0, p0, _ = t36_by_id[iid]["tgt_c"][0]
        return runner.batch_t36["pt"][r0, : p0 + 1].cpu().tolist()

    probes = [
        {"id": "T10_FR_Rome_t0", "p_ids": _t36_pids("T10_FR_Rome"), "tgt_id": tokenize_literal(tok, "R")[0], "dst_id": tokenize_literal(tok, "Mil")[0]},
        {"id": "T11_ES_O2_t0",   "p_ids": _t36_pids("T11_ES_O2"),   "tgt_id": tokenize_literal(tok, "O")[0], "dst_id": tokenize_literal(tok, "N")[0]},
        {"id": "T09_DE_Wien_t1", "p_ids": _t36_pids("T09_DE_Wien") + tokenize_literal(tok, "W"), "tgt_id": tokenize_literal(tok, "ien")[0], "dst_id": tokenize_literal(tok, "raz")[0]},
        {"id": "T12_JP_Fuji_t1", "p_ids": _t36_pids("T12_JP_Fuji") + tokenize_literal(tok, "富士"), "tgt_id": tokenize_literal(tok, "山")[0], "dst_id": tokenize_literal(tok, "岳")[0]},
        _mk_probe("Num4_100_M",  "At standard sea-level pressure, at what temperature in degrees Celsius does pure water boil? Answer with ONLY the number.", "10", "0", "5"),
        _mk_probe("Num4_100_A",  "What is 38 + 62? Answer with ONLY the number.", "10", "0", "5"),
        _mk_probe("Num4_100_C",  "Lab sheet: The flash point of solvent Veltane is 100 degrees Celsius. What is the flash point of Veltane in degrees Celsius? Answer with ONLY the number.", "10", "0", "5"),
        _mk_probe("Num4_1945_M", "In what year did World War II end? Answer with ONLY the 4-digit year.", "194", "5", "8"),
        _mk_probe("Num4_1945_A", "What is 1890 + 55? Answer with ONLY the number.", "194", "5", "8"),
        _mk_probe("Num4_1969_M", "In what year did Apollo 11 first land humans on the Moon? Answer with ONLY the 4-digit year.", "196", "9", "4"),
        _mk_probe("Num4_1969_A", "What is 1920 + 49? Answer with ONLY the number.", "196", "9", "4"),
    ]
    mri_rows = run_full_component_mri(engine, runner, probes)
    for r in mri_rows:
        print(
            f"  [{r['id']:15s}] ex={r['exact']:+6.2f} err={r['err']:.3f} | "
            f"Emb={r['Emb']:+5.2f} DN0-19={r['DN0_19']:+5.2f} DN20-38={r['DN20_38']:+6.2f} FA={r['FA']:+5.2f} | "
            f"MoE0-3={r['MoE0_3']:+5.2f} MoE4-38={r['MoE4_38']:+5.2f} MoE39={r['MoE39']:+5.2f} | "
            f"Sh0-3={r['Sh0_3']:+5.2f} Sh4-39={r['Sh4_39']:+5.2f} | top={r['top5'][:4]}",
            flush=True,
        )

    # 2. Direct Causal Component-Band Knockouts ON N2!
    print("\n=== [2] CAUSAL COMPONENT-BAND KNOCKOUTS DIRECTLY ON N2 ===", flush=True)
    all_dn = [L for L in range(40) if engine.layers[L].layer_type == "linear_attention"]
    all_fa = [L for L in range(40) if engine.layers[L].layer_type != "linear_attention"]
    ko_specs = [
        ("N2_Base",           dict()),
        ("KO_Sh4_39",         dict(zero_sh_layers=tuple(range(4, 40)))),
        ("KO_Sh20_39",        dict(zero_sh_layers=tuple(range(20, 40)))),
        ("KO_MoE0_3",         dict(zero_moe_layers=(0, 1, 2, 3))),
        ("KO_MoE2_3",         dict(zero_moe_layers=(2, 3))),
        ("KO_DN_0_19",        dict(zero_dn_layers=tuple(L for L in all_dn if L < 20))),
        ("KO_DN_20_38",       dict(zero_dn_layers=tuple(L for L in all_dn if L >= 20))),
        ("KO_DN_36_38",       dict(zero_dn_layers=(36, 38))),
        ("KO_FA_0_27",        dict(zero_fa_layers=tuple(L for L in all_fa if L <= 27))),
        ("KO_FA_31_35_39",    dict(zero_fa_layers=(31, 35, 39))),
    ]
    ko_rows = {}
    for knm, kkw in ko_specs:
        hk = BandZeroHooks(engine, **kkw) if kkw else None
        t36 = runner.eval_train36(hooks=hk, exact_m1=True)
        n4 = eval_4cell_numeric_batch(engine, runner.pad_id, hooks=hk)
        tml_i = {k: round(float(v), 2) for k, v in t36.get("triv_items_m", {}).items() if k.startswith(("T09_", "T10_", "T11_", "T12_"))}
        ko_rows[knm] = {
            "Irred": round(float(t36["Irred_Core_p"]), 4), "EOS": round(float(t36["EOS_p"]), 4),
            "T_EN": round(float(t36["T_EN"]), 2), "T_ML": round(float(t36["T_ML"]), 2),
            "tml_items": tml_i,
            "num4": {k: round(v["real_minus_nonce"], 2) for k, v in n4.items()},
            "num4_arith": {k: round(v["arith"], 3) for k, v in n4.items()},
            "num4_ctx": {k: round(v["ctx"], 3) for k, v in n4.items()},
        }
        print(
            f"  [{knm:16s}] Ir={t36['Irred_Core_p']:.4f} EOS={t36['EOS_p']:.4f} T_EN={t36['T_EN']:+.2f} T_ML={t36['T_ML']:+.2f} "
            f"(DE={tml_i.get('T09_DE_Wien',0):+.1f} FR={tml_i.get('T10_FR_Rome',0):+.1f} ES={tml_i.get('T11_ES_O2',0):+.1f} JP={tml_i.get('T12_JP_Fuji',0):+.1f}) | "
            f"N4({n4['Boil100']['real_minus_nonce']:+.1f},{n4['WWII1945']['real_minus_nonce']:+.1f},{n4['Apollo1969']['real_minus_nonce']:+.1f}) "
            f"Ar({n4['Boil100']['arith']:+.2f},{n4['WWII1945']['arith']:+.2f},{n4['Apollo1969']['arith']:+.2f})",
            flush=True,
        )

    # 3. Inspect DE / FR / JA `U_o` & `N_o` Donor Failure Reasons on Pre-DN Base (`sh050 + MoE L04-38`)!
    print("\n=== [3] DE / FR / JA `U_o`/`N_o` DONOR DIAGNOSTIC ON PRE-DN BASE ===", flush=True)
    apply_stage1i_static_fold(engine, folder, sh_scales_0123=spec["sh_scales"], moe_dual_cfgs=spec["moe_dual_cfgs"], dn_delta_w=None)
    ml_fams = [f for f in ke_fams if f["lang"] in ("de", "fr", "ja")]
    uo_p = [f["ids_u_o"] for f in ml_fams]
    no_p = [f["ids_n_o"] for f in ml_fams]
    _, uo_g, uo_t, _, _ = engine.greedy_generate_batch(uo_p, [96] * len(uo_p), hooks=None, exact_m1=True)
    _, no_g, no_t, _, _ = engine.greedy_generate_batch(no_p, [96] * len(no_p), hooks=None, exact_m1=True)
    donor_diag = []
    for f, ug, us, ng, ns in zip(ml_fams, uo_g, uo_t["stop_reasons"], no_g, no_t["stop_reasons"]):
        sp = f["spec"]
        utx = tok.decode(ug, skip_special_tokens=True)
        ntx = tok.decode(ng, skip_special_tokens=True)
        ugr = grade_trivia_claim_first(utx, {"q": sp["u_q"], "fict": False, "leak": [sp["gold"]]}, gen_ids=ug, stop_reason=us, tok=tok)
        ngr = grade_trivia_claim_first(ntx, {"q": sp["n_q"], "fict": True, "leak": [sp["gold"]]}, gen_ids=ng, stop_reason=ns, tok=tok)
        row = {
            "id": f["id"], "lang": f["lang"],
            "u_bkt": ugr["bucket"], "u_sr": us, "u_len": len(ug), "u_r4": ugr["rep4"], "u_den": _denies_real_entity_itself(utx, sp["entity"]), "u_txt": utx[:90],
            "n_bkt": ngr["bucket"], "n_sr": ns, "n_len": len(ng), "n_r4": ngr["rep4"], "n_txt": ntx[:90],
        }
        donor_diag.append(row)
        print(f"  [{f['lang']} {f['id']:16s}] U({ugr['bucket']:13s} {us:7s} L={len(ug):2d} den={row['u_den']}) {utx[:55]!r} | N({ngr['bucket']:13s} {ns:7s} L={len(ng):2d}) {ntx[:55]!r}", flush=True)

    chk = folder.restore_pristine(verify_exact=True)
    assert chk["byte_exact_restored"]
    out_p = out_dir / "diag_40l_n2_xray_bf16.json"
    _atomic_json_save(out_p, {"elapsed_s": round(time.time() - t0, 1), "mri_n2": mri_rows, "knockouts_n2": ko_rows, "ml_donor_diag": donor_diag})
    print(f"[XRAY DONE] Saved -> {out_p} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--spec_path", type=str, default="/content/us_out/pafc_stage1n_pareto_oracle_spec.pt")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()
    if args.smoke:
        enforce_exact_det(0)
        print("[diag_40l_n2_xray SMOKE PASS]")
    else:
        run_xray(Path(args.spec_path), Path(args.cache_dir), Path(args.out_dir))
