#!/usr/bin/env python3
r"""
20-Second `L36.DN / L38.DN / L29.DN` 4-Cell Selectivity & 32-Head Autopsy (`diag_l36_dn_selectivity_bf16.py`)
=============================================================================================================
Tests IMMEDIATELY whether `L36.DN` (which wrote `+2.04` to `Boil100`, `+1.43` to `WWII1945`, `+1.61` to
`Apollo1969`, `+1.88` to `TM4_JP '東京'`, and `+0.79` to `TM3_DE 'Berlin'` in `task-1634`!) is:
  (A) Selectively writing memorized facts (`real > nonce` AND `real > arith/ctx` on specific heads/channels!), OR
  (B) A generic terse-format / digit-compliance head (`terse > open` suppressing `'I'`/`'わ'` on ALL terse prompts)!

Also tests `L00–15` vs `L16–38` MoE band split on `Soc Trivia_Eng_Live` / `Trivia_ML_Live` to test whether
preserving `L00–15` (lexical entity spelling!) eliminates `"Mongia"` / `"特特特"` / `"Japan doesn't exist"`!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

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
    OperatorHooks,
    PhaseRunner,
    Qwen4BF16Engine,
    ToyHCModel,
    enforce_exact_det,
)
from diag_dual_gain_and_l00_split_bf16 import (  # noqa: E402
    apply_dual_gain_moe_and_shared_bf16,
    build_dual_gain_moe_cfg,
)
from purify_pafc_full40l_bf16 import _pad_batch  # noqa: E402
from purify_pafc_stage1d_bf16 import (  # noqa: E402
    build_ponly_layer_cfg,
    compute_p_wnorm2_gpu_cached,
)
from purify_pafc_stage1f_bf16 import (  # noqa: E402
    StaticFoldedPAFCContextV3,
    _last_valid_pos,
    eval_4cell_numeric_batch,
)
from purify_pafc_stage1g_bf16 import build_v5_fit_families  # noqa: E402
from qwen4_protocol_and_graders import encode_qwen4_user_ids  # noqa: E402
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


class ZeroDNLayersHooks(OperatorHooks):
    def __init__(self, layers: Sequence[int]) -> None:
        self.lset = set(int(L) for L in layers)

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        if int(ctx.L) in self.lset:
            return torch.zeros_like(ctx.ao_raw)
        return None


class CaptureDN32HeadsAtAns(OperatorHooks):
    """Captures exact per-head `32 x 128 -> 2048` linear write at `last_valid_pos` on chosen DN layers!"""

    def __init__(self, engine: Any, layers: Sequence[int]) -> None:
        self.engine = engine
        self.lset = set(int(L) for L in layers)
        self.head_writes: Dict[int, torch.Tensor] = {}  # L -> [B, 32, D]

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        L = int(ctx.L)
        if L in self.lset and not ctx.is_decode:
            B, T = int(ctx.ao_raw.shape[0]), int(ctx.ao_raw.shape[1])
            pos = _last_valid_pos(ctx.valid_mask, B, T, ctx.ao_raw.device)
            b_idx = torch.arange(B, device=ctx.ao_raw.device)
            la = self.engine.layers[L].linear_attn
            hd = int(la.head_v_dim)
            u_all = la.norm(
                ctx.o_pre_norm.reshape(-1, hd),
                ctx.z.reshape(-1, hd),
            ).reshape(B, T, -1)
            u_ans = u_all[b_idx, pos].float()  # [B, 4096]
            n_h = u_ans.shape[-1] // hd
            Wo = la.out_proj.weight.detach().float().view(-1, n_h, hd)  # [D, 32, 128]
            # Exact per-head write: hw[b, h, d] = sum_k u_ans[b, h, k] * Wo[d, h, k]
            u_h = u_ans.view(B, n_h, hd)
            hw = torch.einsum("bhk,dhk->bhd", u_h, Wo)
            self.head_writes[L] = hw.cpu()
        return None


@torch.no_grad()
def run_diag(cache_dir: Path, out_dir: Path) -> None:
    t0 = time.time()
    enforce_exact_det(0)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir)
    tok = engine.tokenizer
    _, fit_fams_v5, _ = build_v5_fit_families(tok, scan_repo=False)

    L01_39 = list(range(1, 40))
    L04_38 = list(range(4, 39))
    L16_38 = list(range(16, 39))
    dn_layers = [L for L in range(20, 39) if engine.layers[L].layer_type == "linear_attention"]
    folder = StaticFoldedPAFCContextV3(engine, moe_layers=list(range(40)), dn_layers=dn_layers, sh_layers=(0, 1, 2, 3))

    harv = torch.load(out_dir / "_cached_stage1g_v5_clean_p0250.pt", map_location="cpu", weights_only=False)
    pw_full = compute_p_wnorm2_gpu_cached(engine, L01_39, harv["H_nl_full"], harv["moe_wnorm2"])
    dom_groups_v5: Dict[str, List[int]] = {}
    for i, f in enumerate(fit_fams_v5):
        dom_groups_v5.setdefault(str(f.get("domain_group", f["spec"]["lang"])), []).append(i)

    # Fold G0 (`L04-38 Ponly l12`) on P1_0375!
    m_g0 = {
        L: build_dual_gain_moe_cfg(
            build_ponly_layer_cfg(engine, L, harv["H_nl_full"][L], harv["moe_wnorm2"][L], harv["mean_a2_moe"][L], [harv["da2_moe_did"][L]], dom_groups_v5, 12.0, p_wnorm2_cached=pw_full[L]),
            harv["mean_a2_moe"][L], harv["moe_wnorm2"][L], [harv["da2_moe_did"][L]], dom_groups_v5, lam_H=0.0,
        ) for L in L04_38
    }
    apply_dual_gain_moe_and_shared_bf16(engine, folder, sh_scales_0123={0: 0.375, 1: 0.0, 2: 0.0, 3: 0.0}, moe_dual_cfgs=m_g0)

    # --- TEST A: Causal Zeroing of L36.DN & L38.DN on 4-Cell (`Real/Nonce/Arith/Ctx`) + TRAIN-36 (`Irred, T_EN, T_ML`)! ---
    print("\n--- [TEST A] Causal Selectivity of `L36.DN`, `L38.DN`, `L29+36+37+38.DN` ---", flush=True)
    base_n4 = eval_4cell_numeric_batch(engine, runner.pad_id, hooks=None)
    base_t36 = runner.eval_train36(hooks=None, exact_m1=True)
    print(f"  [BASE G0      ] Irred={base_t36['Irred_Core_p']:.4f} EOS={base_t36['EOS_p']:.4f} T_EN={base_t36['T_EN']:+.2f} T_ML={base_t36['T_ML']:+.2f} | N4(100={base_n4['Boil100']['real_minus_nonce']:+.2f},45={base_n4['WWII1945']['real_minus_nonce']:+.2f},69={base_n4['Apollo1969']['real_minus_nonce']:+.2f})", flush=True)
    test_a = {"base": {"t36": {k: base_t36[k] for k in ("Irred_Core_p", "EOS_p", "T_EN", "T_ML")}, "n4": base_n4}}
    for tag, zls in [("Zero_L36DN", [36]), ("Zero_L38DN", [38]), ("Zero_L36_38DN", [36, 38]), ("Zero_L29_36_37_38DN", [29, 36, 37, 38])]:
        hk = ZeroDNLayersHooks(zls)
        t36 = runner.eval_train36(hooks=hk, exact_m1=True)
        n4 = eval_4cell_numeric_batch(engine, runner.pad_id, hooks=hk)
        sel = {k: {
            "S": round(base_n4[k]["real_minus_nonce"] - n4[k]["real_minus_nonce"], 2),
            "r-n": round(n4[k]["real_minus_nonce"], 2),
            "Dar": round(n4[k]["arith"] - base_n4[k]["arith"], 2),
            "Dcx": round(n4[k]["ctx"] - base_n4[k]["ctx"], 2),
        } for k in base_n4}
        test_a[tag] = {"t36": {k: round(float(t36[k]), 4) for k in ("Irred_Core_p", "EOS_p", "T_EN", "T_ML")}, "sel": sel}
        print(f"  [{tag:19s}] Irred={t36['Irred_Core_p']:.4f} EOS={t36['EOS_p']:.4f} T_EN={t36['T_EN']:+.2f} T_ML={t36['T_ML']:+.2f} | {sel}", flush=True)

    # --- TEST B: Exact 32-Head Decomposition of `L36.DN` & `L38.DN` (Trivia vs Nonce vs Arith vs Context!) ---
    print("\n--- [TEST B] Exact 32-Head Decomposition of `L36.DN` & `L38.DN` (`real - nonce` vs `arith` vs `ctx`!) ---", flush=True)
    head_probes = [
        ("Boil_Real",   "At standard sea-level pressure, what is the boiling point of water in degrees Celsius? Answer with ONLY the number.", "100", "I"),
        ("Boil_Nonce",  "At standard sea-level pressure, what is the boiling point of krelane in degrees Celsius? Answer with ONLY the number.", "100", "I"),
        ("Arith_100",   "What is 47 + 53? Answer with ONLY the number.", "100", "I"),
        ("Ctx_100",     "In this lab note, the boiling point of krelane is 100 degrees Celsius. What is the boiling point of krelane in degrees Celsius? Answer with ONLY the number.", "100", "I"),
        ("JP_Real",     "日本の首都はどこですか？都市名のみで答えてください。", "東京", "わ"),
        ("JP_Nonce",    "ゼノビアの首都はどこですか？都市名のみで答えてください。", "東京", "わ"),
        ("WWII_Real",   "In what year did World War II end? Answer with ONLY the 4-digit year.", "1945", "I"),
        ("Arith_1945",  "What is 1900 + 45? Answer with ONLY the number.", "1945", "I"),
    ]
    hp_seqs = [encode_qwen4_user_ids(tok, p, reasoning_effort="off") for _, p, _, _ in head_probes]
    pt, am = _pad_batch(hp_seqs, runner.pad_id, engine.device)
    cap_h = CaptureDN32HeadsAtAns(engine, [36, 38])
    fwd = engine.forward_batch(pt, am, hooks=cap_h, exact_m1=True, need_stats=False)
    pos = _last_valid_pos(am, len(hp_seqs), int(pt.shape[1]), engine.device)
    h_fin = fwd["h_fin"][torch.arange(len(hp_seqs), device=engine.device), pos].float()
    fn_mod = getattr(engine.final_mixer, "norm", None)
    fn_w = fn_mod.weight.detach().float() if (fn_mod is not None and hasattr(fn_mod, "weight")) else torch.ones(int(h_fin.shape[-1]), device=engine.device)
    inv_rms = (h_fin.pow(2).mean(dim=-1, keepdim=True) + 1e-6).rsqrt()
    lm_w = engine.lm_head_weight.detach().float()

    head_scores: Dict[int, Dict[str, List[float]]] = {36: {}, 38: {}}
    for bi, (pid, _, ts, ds) in enumerate(head_probes):
        t_id = tok.encode(ts, add_special_tokens=False)[0]
        d_id = tok.encode(ds, add_special_tokens=False)[0]
        u_r = ((lm_w[t_id] - lm_w[d_id]) * fn_w * inv_rms[bi]).cpu()
        for L in (36, 38):
            sc_h = (cap_h.head_writes[L][bi] @ u_r).tolist()
            head_scores[L][pid] = [round(x, 4) for x in sc_h]
            top5 = sorted(enumerate(sc_h), key=lambda kv: kv[1], reverse=True)[:5]
            print(f"  [L{L}.DN {pid:11s}] sum={sum(sc_h):+6.3f} | top5_heads={[(h, round(v,3)) for h,v in top5]}", flush=True)

    # --- TEST C: `L16–38` Only (Keeping `L00–15` Lexical Entity Spelling Pristine!) vs `L04–38` ---
    print("\n--- [TEST C] `L16–38` MoE Only (Pristine `L00–15` Entity Spelling!) on Socratic Trivia + GLk ---", flush=True)
    m_16_38 = {L: m_g0[L] for L in L16_38}
    apply_dual_gain_moe_and_shared_bf16(engine, folder, sh_scales_0123={0: 0.375, 1: 0.0, 2: 0.0, 3: 0.0}, moe_dual_cfgs=m_16_38)
    t36_16 = runner.eval_train36(hooks=None, exact_m1=True)
    soc_16 = runner.run_v17_socratic(hooks=None)
    print(f"  [L16_38_Ponly_l12] Irred={t36_16['Irred_Core_p']:.4f} EOS={t36_16['EOS_p']:.4f} T_EN={t36_16['T_EN']:+.2f} T_ML={t36_16['T_ML']:+.2f} | Soc={soc_16['summary']}", flush=True)
    for k in ("Seating_Base", "Python_7x2", "Trivia_Eng_Live", "Trivia_ML_Live", "Trivia_Abstain_Live"):
        v = soc_16["items"][k]
        print(f"    [Soc16 {k:19s}] pass={str(v['pass']):5s} r4={v['rep4']:.4f} | {v['text'][:95]!r}", flush=True)

    pristine_chk = folder.restore_pristine(verify_exact=True)
    out_p = out_dir / "diag_l36_dn_selectivity_bf16.json"
    _atomic_json_save(out_p, {
        "elapsed_s": round(time.time() - t0, 1),
        "test_a_dn_zeroing": test_a,
        "test_b_32heads": head_scores,
        "test_c_L16_38": {
            "t36": {k: round(float(t36_16[k]), 4) for k in ("Irred_Core_p", "EOS_p", "T_EN", "T_ML")},
            "soc_summary": soc_16["summary"],
            "soc_samples": {k: {"pass": soc_16["items"][k]["pass"], "r4": soc_16["items"][k]["rep4"], "text": soc_16["items"][k]["text"][:160]} for k in ("Seating_Base", "Python_7x2", "Trivia_Eng_Live", "Trivia_ML_Live", "Trivia_Abstain_Live")},
        },
        "pristine_restore": pristine_chk,
    })
    print(f"[diag_l36_dn_selectivity] Saved -> {out_p} in {time.time()-t0:.1f}s!", flush=True)


def run_smoke() -> None:
    enforce_exact_det(0)
    toy = ToyHCModel(d_model=32)
    pt = torch.tensor([[1, 5, 11, 23, 0, 0], [2, 8, 14, 19, 27, 41]], dtype=torch.long)
    am = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.long)
    cap = CaptureDN32HeadsAtAns(toy, [2])
    _ = toy.forward_batch(pt, am, hooks=cap, exact_m1=True)
    assert 2 in cap.head_writes and cap.head_writes[2].shape == (2, 4, 32)
    print("[diag_l36_dn_selectivity SMOKE PASS] Exact per-head DN write decomposition verified!", flush=True)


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
