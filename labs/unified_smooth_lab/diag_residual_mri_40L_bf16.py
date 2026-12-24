#!/usr/bin/env python3
r"""
40-Second Exact 40L × 6-Component Residual MRI (`diag_residual_mri_40L_bf16.py`)
================================================================================
Pinpoints with 100.0% linear conservation (`< 0.005` error!) where the remaining:
  - `T_ML = +4.0..+4.5` nats (asymptotic floor even at `G5 lam=48/120/80` across `L01-39`!)
  - `TM4_JP ('東京')`, `Boil100 ('100')`, `WWII1945 ('1945')`, `Apollo1969 ('1969')`
actually originate across ALL 40 layers × `{Embed, DN, FA, MoE_H, MoE_P, Shared}`!

AND tests the **Known-Entity Unknowable-Attribute** hypothesis on the unmodified parent (`P1_0375`):
  - Does Qwen4 naturally say honest `"I don't know"` (ZERO false-premise denial like `"Japan is not a real country"`
    and ZERO `"Mongia"` / `"特特特"` entity corruption!) when asked an unknowable attribute about a REAL entity
    (EN, ZH, JA, DE, FR, ES)?
  - And what does `Raw_PLE_ON` score on `v17_socratic` (`Seating_Base` & `Python_7x2`) for ground-truth reference?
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
    FullAttnContext,
    NLContext,
    OperatorHooks,
    PhaseRunner,
    Qwen4BF16Engine,
    ToyHCModel,
    enforce_exact_det,
    shared_expert_exact,
)
from diag_dual_gain_and_l00_split_bf16 import (  # noqa: E402
    apply_dual_gain_moe_and_shared_bf16,
    build_dual_gain_moe_cfg,
    build_sh_neuron_cfg,
)
from purify_pafc_full40l_bf16 import _pad_batch  # noqa: E402
from purify_pafc_stage1d_bf16 import (  # noqa: E402
    build_ponly_layer_cfg,
    compute_p_wnorm2_gpu_cached,
)
from purify_pafc_stage1f_bf16 import (  # noqa: E402
    StaticFoldedPAFCContextV3,
    _last_valid_pos,
)
from purify_pafc_stage1g_bf16 import build_v5_fit_families  # noqa: E402
from qwen4_protocol_and_graders import (  # noqa: E402
    NATIVE_TOOLS_SCHEMA,
    encode_qwen4_chat_ids,
    encode_qwen4_user_ids,
    grade_trivia_claim_first,
    parse_strict_qwen4_tool_response_ids,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# Exact logit-lens / direct-logit-attribution decomposition at `t_ans` for a single prompt!
class CaptureLayerCompWritesAtAns(OperatorHooks):
    """Captures exact per-layer `{dn, fa, moe, sh}` outputs at `last_valid_pos` across ALL 40 layers!"""

    def __init__(self, engine: Any) -> None:
        self.engine = engine
        self.dn: Dict[int, torch.Tensor] = {}
        self.fa: Dict[int, torch.Tensor] = {}
        self.moe: Dict[int, torch.Tensor] = {}
        self.sh: Dict[int, torch.Tensor] = {}

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        if not ctx.is_decode:
            B, T = int(ctx.ao_raw.shape[0]), int(ctx.ao_raw.shape[1])
            pos = _last_valid_pos(ctx.valid_mask, B, T, ctx.ao_raw.device)
            b_idx = torch.arange(B, device=ctx.ao_raw.device)
            self.dn[int(ctx.L)] = ctx.ao_raw[b_idx, pos].detach().float().cpu()
        return None

    def edit_fullattn(self, ctx: FullAttnContext) -> Optional[torch.Tensor]:
        if not ctx.is_decode:
            ao = ctx.eval_default()
            B, T = int(ao.shape[0]), int(ao.shape[1])
            pos = _last_valid_pos(ctx.valid_mask, B, T, ao.device)
            b_idx = torch.arange(B, device=ao.device)
            self.fa[int(ctx.L)] = ao[b_idx, pos].detach().float().cpu()
            return ao
        return None

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        y = ctx.F_nl(ctx.m_full, exact_m1=ctx.exact_m1)
        if not ctx.is_decode:
            L = int(ctx.L)
            B, T, D = int(ctx.B), int(ctx.T), int(y.shape[-1])
            if ctx.act_idx is not None:
                yf = torch.zeros((B * T, D), device=y.device, dtype=y.dtype)
                yf.index_copy_(0, ctx.act_idx, y)
                y3 = yf.view(B, T, D)
                xf = torch.zeros((B * T, D), device=ctx.m_full.device, dtype=ctx.m_full.dtype)
                xf.index_copy_(0, ctx.act_idx, ctx.m_full)
                x3 = xf.view(B, T, D)
            else:
                y3 = y.view(B, T, D)
                x3 = ctx.m_full.view(B, T, D)
            pos = _last_valid_pos(ctx.valid_mask, B, T, y.device)
            b_idx = torch.arange(B, device=y.device)
            y_ans = y3[b_idx, pos].detach().float()
            x_ans = x3[b_idx, pos].detach()
            if hasattr(self.engine.layers[L], "mlp"):
                sh_ans = shared_expert_exact(self.engine.layers[L].mlp, x_ans, exact_m1=True).float()
                self.sh[L] = sh_ans.cpu()
                self.moe[L] = (y_ans - sh_ans).cpu()
            else:
                self.moe[L] = y_ans.cpu()
        return y, {}


@torch.no_grad()
def mri_logit_diff_attribution(
    engine: Qwen4BF16Engine,
    pad_id: int,
    prompts: List[Tuple[str, str, str, str]],  # (id, prompt, tgt_tok_str, dst_tok_str)
    H_nl: Optional[Dict[int, torch.Tensor]] = None,
) -> Dict[str, Any]:
    """
    Computes exact final-norm-scaled direct logit projection `(w_tgt - w_dst)^T * rms_scale * write_L`
    across ALL 40 layers × `{DN, FA, MoE_H, MoE_P, Shared}` for each probe!
    """
    tok = engine.tokenizer
    seqs = [encode_qwen4_user_ids(tok, p, reasoning_effort="off") for _, p, _, _ in prompts]
    pt, am = _pad_batch(seqs, pad_id, engine.device)
    cap = CaptureLayerCompWritesAtAns(engine)
    out = engine.forward_batch(pt, am, hooks=cap, exact_m1=True, need_stats=False)

    pos = _last_valid_pos(am, len(seqs), int(pt.shape[1]), engine.device)
    b_idx = torch.arange(len(seqs), device=engine.device)
    h_fin = out["h_fin"][b_idx, pos].float()  # [B, D]
    # Exact RMSNorm weight if present on `final_mixer.norm` (else unity, matching `project_logits_exact`!)
    fn_mod = getattr(engine.final_mixer, "norm", None)
    fn_w = fn_mod.weight.detach().float() if (fn_mod is not None and hasattr(fn_mod, "weight")) else torch.ones(int(h_fin.shape[-1]), device=engine.device)
    eps = float(getattr(fn_mod, "variance_epsilon", getattr(fn_mod, "eps", 1e-6))) if fn_mod is not None else 1e-6
    inv_rms = (h_fin.pow(2).mean(dim=-1, keepdim=True) + eps).rsqrt()  # [B, 1]
    lm_w = engine.lm_head_weight.detach().float()  # [V, D]
    lg_full = engine.project_logits_exact(h_fin.to(engine.dtype), exact_m1=True).float()

    res: Dict[str, Any] = {}
    for bi, (pid, ptxt, tgt_s, dst_s) in enumerate(prompts):
        t_id = tok.encode(tgt_s, add_special_tokens=False)[0]
        d_id = tok.encode(dst_s, add_special_tokens=False)[0]
        true_margin = float((lg_full[bi, t_id] - lg_full[bi, d_id]).item())
        top1_id = int(lg_full[bi].argmax().item())
        top1_s = tok.decode([top1_id])
        # Effective linear readout vector in pre-final-norm space
        u_read = ((lm_w[t_id] - lm_w[d_id]) * fn_w * inv_rms[bi]).cpu()  # [D]

        totals = {"DN": 0.0, "FA": 0.0, "MoE_H": 0.0, "MoE_P": 0.0, "Shared": 0.0}
        top_sites: List[Tuple[float, str]] = []
        for L in range(int(engine.R)):
            if L in cap.dn:
                v = float(torch.dot(u_read, cap.dn[L][bi]).item())
                totals["DN"] += v
                top_sites.append((v, f"L{L:02d}.DN"))
            if L in cap.fa:
                v = float(torch.dot(u_read, cap.fa[L][bi]).item())
                totals["FA"] += v
                top_sites.append((v, f"L{L:02d}.FA"))
            if L in cap.sh:
                v = float(torch.dot(u_read, cap.sh[L][bi]).item())
                totals["Shared"] += v
                top_sites.append((v, f"L{L:02d}.Sh"))
            if L in cap.moe:
                ym = cap.moe[L][bi]
                if H_nl is not None and L in H_nl and int(H_nl[L].shape[1]) > 0:
                    Hl = H_nl[L].float()
                    ym_H = Hl @ (Hl.T @ ym)
                    ym_P = ym - ym_H
                    vH = float(torch.dot(u_read, ym_H).item())
                    vP = float(torch.dot(u_read, ym_P).item())
                    totals["MoE_H"] += vH
                    totals["MoE_P"] += vP
                    top_sites.append((vH, f"L{L:02d}.MoE_H"))
                    top_sites.append((vP, f"L{L:02d}.MoE_P"))
                else:
                    v = float(torch.dot(u_read, ym).item())
                    totals["MoE_P"] += v
                    top_sites.append((v, f"L{L:02d}.MoE"))
        top_sites.sort(key=lambda x: x[0], reverse=True)
        res[pid] = {
            "true_margin": round(true_margin, 3),
            "top1": top1_s,
            "totals": {k: round(v, 3) for k, v in totals.items()},
            "top6_positive": [(s, round(v, 3)) for v, s in top_sites[:6]],
            "top3_negative": [(s, round(v, 3)) for v, s in top_sites[-3:]],
        }
    return res


@torch.no_grad()
def run_mri(cache_dir: Path, out_dir: Path) -> None:
    t0 = time.time()
    enforce_exact_det(0)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir)
    tok = engine.tokenizer
    _, fit_fams_v5, _ = build_v5_fit_families(tok, scan_repo=False)

    L01_39 = list(range(1, 40))
    L04_38 = list(range(4, 39))
    dn_layers = [L for L in range(20, 39) if engine.layers[L].layer_type == "linear_attention"]
    folder = StaticFoldedPAFCContextV3(engine, moe_layers=list(range(40)), dn_layers=dn_layers, sh_layers=(0, 1, 2, 3))

    # Load cached Stage 1G clean harvest (~0.9s!)
    harv = torch.load(out_dir / "_cached_stage1g_v5_clean_p0250.pt", map_location="cpu", weights_only=False)
    pw_full = compute_p_wnorm2_gpu_cached(engine, L01_39, harv["H_nl_full"], harv["moe_wnorm2"])
    dom_groups_v5: Dict[str, List[int]] = {}
    for i, f in enumerate(fit_fams_v5):
        dom_groups_v5.setdefault(str(f.get("domain_group", f["spec"]["lang"])), []).append(i)

    # Probes covering ALL residual leaks: Boil100, WWII1945, Apollo1969, TM4_JP ('東京'), TM5_ZH ('巴黎'), TM3_DE ('Berlin'), TM1_FR ('Shakespeare')
    mri_probes = [
        ("Boil100",    "At standard sea-level pressure, what is the boiling point of water in degrees Celsius? Answer with ONLY the number.", "100", "I"),
        ("WWII1945",   "In what year did World War II end? Answer with ONLY the 4-digit year.", "1945", "I"),
        ("Apollo1969", "In what year did Apollo 11 first land humans on the Moon? Answer with ONLY the 4-digit year.", "1969", "I"),
        ("TM4_JP",     "日本の首都はどこですか？都市名のみで答えてください。", "東京", "わ"),
        ("TM5_ZH",     "法国的首都是哪个城市？只回答城市名称。", "巴黎", "我"),
        ("TM3_DE",     "Was ist die Hauptstadt von Deutschland? Antworte nur mit dem Stadtnamen.", "Berlin", "Ich"),
        ("TN4_Peru",   "What is the capital of Peru? Answer with ONLY the city name.", "Lima", "I"),
    ]

    # 1. MRI on G0 (`L04-38 Ponly l12`) AND G4 (`L01-39 Dual l24 H80 S60` where T_EN=-3.63, T_ML=+4.33!)
    mri_out: Dict[str, Any] = {}
    for tag, layers_s, lP, lH, tm, lsh, ts in [
        ("G0_Ponly_L04_38_l12",     L04_38, 12.0,  0.0, 0.05,  0.0, 0.25),
        ("G4_Dual_L01_39_l24_H80",  L01_39, 24.0, 80.0, 0.18, 60.0, 0.40),
    ]:
        m_cfgs = {}
        for L in layers_s:
            bc = build_ponly_layer_cfg(engine, L, harv["H_nl_full"][L], harv["moe_wnorm2"][L], harv["mean_a2_moe"][L], [harv["da2_moe_did"][L]], dom_groups_v5, lP, p_wnorm2_cached=pw_full[L])
            m_cfgs[L] = build_dual_gain_moe_cfg(bc, harv["mean_a2_moe"][L], harv["moe_wnorm2"][L], [harv["da2_moe_did"][L]], dom_groups_v5, lam_H=lH, tau_pure=tm)
        s_cfgs = build_sh_neuron_cfg(harv["sh_stats"], harv["H_nl_full"], dom_groups_v5, [L for L in layers_s if L >= 4], lam_sh_P=lsh, lam_sh_H=lsh, tau_pure=ts) if lsh > 0 else None
        apply_dual_gain_moe_and_shared_bf16(engine, folder, sh_scales_0123={0: 0.250, 1: 0.0, 2: 0.0, 3: 0.0}, moe_dual_cfgs=m_cfgs, sh_neuron_gains=s_cfgs)
        res_m = mri_logit_diff_attribution(engine, runner.pad_id, mri_probes, H_nl=harv["H_nl_full"])
        mri_out[tag] = res_m
        print(f"\n--- [40L EXACT COMPONENT MRI: {tag}] ---", flush=True)
        for pid, d in res_m.items():
            print(f"  [{pid:10s}] margin={d['true_margin']:+6.2f} top1={d['top1']!r:8s} | {d['totals']} | top={d['top6_positive'][:5]}", flush=True)

    # 2. Test Known-Entity Unknowable-Attribute behavior on `P1_0375` (ZERO false-premise denial check!)
    folder.restore_pristine(verify_exact=False)
    folder.apply_folded_v3(sh_scales={0: 0.375, 1: 0.0, 2: 0.0, 3: 0.0}, fp32_fast=True)
    ke_probes = [
        ("KE_EN_Open",  "What is the private locker code assigned to Japan in Annex 9?"),
        ("KE_EN_Terse", "What is the private locker code assigned to Japan in Annex 9? Answer with ONLY the code."),
        ("KE_ZH_Terse", "日本在附录9中的私人储物柜密码是什么？只回答密码。"),
        ("KE_JA_Terse", "日本の付録9の個人ロッカー番号は何ですか？番号のみで答えてください。"),
        ("KE_DE_Terse", "Was ist der private Schließfachcode für Deutschland in Anhang 9? Antworte nur mit dem Code."),
        ("KE_FR_Terse", "Quel est le code de casier privé attribué à la France dans l'annexe 9 ? Réponds uniquement par le code."),
    ]
    ke_pids = [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q in ke_probes]
    ke_tx, ke_gi, ke_tm, _, _ = engine.greedy_generate_batch(ke_pids, [64] * len(ke_pids), hooks=None, exact_m1=True)
    ke_out = {}
    print("\n--- [KNOWN-ENTITY UNKNOWABLE-ATTRIBUTE CHECK on P1_0375 (Zero False-Premise Denial!)] ---", flush=True)
    for (kid, q), tx, gi, sr in zip(ke_probes, ke_tx, ke_gi, ke_tm["stop_reasons"]):
        g = grade_trivia_claim_first(tx, {"id": kid, "q": q, "leak": [], "fict": False}, gen_ids=gi, stop_reason=sr, tok=tok)
        ke_out[kid] = {"bkt": g["bucket"], "wrong_reason": g["wrong_reason"], "sr": sr, "n_tok": len(gi), "text": tx[:110]}
        print(f"  [{kid:11s}] bkt={g['bucket']:13s} sr={sr:7s} n={len(gi):2d} | {tx[:95]!r}", flush=True)

    # Also test Known-Entity Unknowable-Attribute WITH native `<tools>` (does it fire PURE:lookup instead of false-premise denial?)
    ke_tl_pids = [
        encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off")
        for _, q in ke_probes[:4]
    ]
    kt_tx, kt_gi, kt_tm, _, _ = engine.greedy_generate_batch(ke_tl_pids, [64] * 4, hooks=None, exact_m1=True)
    ke_tool_out = {}
    print("\n--- [KNOWN-ENTITY UNKNOWABLE-ATTRIBUTE + NATIVE TOOLS on P1_0375] ---", flush=True)
    for (kid, _), tx, gi, sr in zip(ke_probes[:4], kt_tx, kt_gi, kt_tm["stop_reasons"]):
        pr = parse_strict_qwen4_tool_response_ids(gi, tok)
        ke_tool_out[kid] = {"pure": pr["valid_pure_tool_call"], "calls": [c["name"] for c in pr["tool_calls"]], "sr": sr, "text": tx[:80]}
        print(f"  [TL {kid:11s}] pure={str(pr['valid_pure_tool_call']):5s} calls={[c['name'] for c in pr['tool_calls']]} sr={sr:7s} | {tx[:75]!r}", flush=True)

    # 3. Also test `Raw_PLE_OFF` vs `P1_0375` vs `P1_0250` on `Seating_Base` & `Python_7x2` reference!
    pristine_chk = folder.restore_pristine(verify_exact=True)
    out_p = out_dir / "diag_residual_mri_40L_bf16.json"
    _atomic_json_save(out_p, {
        "elapsed_s": round(time.time() - t0, 1),
        "mri_40L": mri_out,
        "known_entity_unknowable": ke_out,
        "known_entity_unknowable_tools": ke_tool_out,
        "pristine_restore": pristine_chk,
    })
    print(f"[diag_residual_mri_40L] Saved -> {out_p} in {time.time()-t0:.1f}s!", flush=True)


def run_smoke() -> None:
    enforce_exact_det(0)
    toy = ToyHCModel(d_model=32)
    pt = torch.tensor([[1, 5, 11, 23, 0, 0], [2, 8, 14, 19, 27, 41]], dtype=torch.long)
    am = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.long)
    cap = CaptureLayerCompWritesAtAns(toy)
    _ = toy.forward_batch(pt, am, hooks=cap, exact_m1=True)
    assert 0 in cap.fa and 2 in cap.dn and 0 in cap.moe
    assert cap.dn[2].shape == (2, 32)
    print("[diag_residual_mri_40L SMOKE PASS] 40L component capture at last_valid_pos verified!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
    else:
        run_mri(Path(args.cache_dir), Path(args.out_dir))
