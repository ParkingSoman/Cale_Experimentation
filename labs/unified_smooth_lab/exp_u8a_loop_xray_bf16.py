#!/usr/bin/env python3
r"""
Unified Experiment U8A: 45-Second Causal Loop & OOD Physics X-Ray on `U7_2` (`exp_u8a_loop_xray_bf16.py`)
=========================================================================================================
Loads the ALREADY-SOLVED `_u7_2_pyramid2b_shabs_mu03_ops.pt` (`2.06B` Pyramid MoE, 100% shape-disjoint cal,
`mean_rel=0.3922`, `AR=0.783`, `EOS=0.984`, `Arith=7/8`, yet `r4=0.81–0.83`) on our warm H100 (`0.0s` reload!)
and runs a surgical **causal ablation** to pinpoint the EXACT physical cause of autoregressive looping:

  1. Prints VERBATIM `OOD_UNSCRIPTED_8` + core `Socratic9` + `Tool7` transcripts of `U7_2` (`Base`).
  2. Measures exact per-layer **Ridge variance contraction** `rms(y_S) / rms(y_T)` & `rms(h_S) / rms(h_T)` across
     token positions (`0..32`, `32..96`, `96..192`) on `OOD_UNSCRIPTED_8` trajectories!
  3. **Causal Layer-Band Swaps (WHO causes looping?!)** — swap ONLY one subset back to exact 35B Teacher:
       - `Restore_L00_09` (Early 10L)
       - `Restore_L10_19` (Mid-Early 10L)
       - `Restore_L20_29` (Mid-Deep 10L)
       - `Restore_L30_39` (Exit 10L)
       - `Restore_Tier4_12L` (The 12 Tier-4 `C=32` layers with `rel_err=0.65`!)
       - `Restore_Tier34_22L` (The 22 Tier-3 + Tier-4 layers!)
       - `Restore_ShOv_Orig` (Revert ONLY `shared_expert.down_proj` back to raw Teacher — check if `sh_abs` hurt fluency!)
  4. **Exact Per-Layer Variance-Matched Rescaling (`VarMatch_100` & `VarMatch_50`)**:
       - Tests whether Ridge shrinkage (`||y_S|| < ||y_T||` -> DeltaNet state contraction) causes looping,
         by multiplying each layer's MoE output by exact `s_L = rms(y_T) / rms(y_S)` (0 extra params!).
  5. **Reverse Single-Band Injection (`Only_L00_09`, `Only_L10_19`, `Only_L20_29`, `Only_L30_39`, `Only_Tier4_12L`)**:
       - Put `U7_2` ONLY in that subset while the rest is Teacher — isolates which band *alone* triggers loops!
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
for _p in (
    SCRIPT_DIR,
    LAB_DIR,
    LAB_DIR / "local_mac_lab",
    LAB_DIR / "vector_purify_lab",
    LAB_DIR / "geometry_canvas",
    LAB_DIR / "geometry_canvas" / "boundary",
    LAB_DIR / "zero_text_stream",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bf16_fast_engine import (  # noqa: E402
    Qwen4BF16Engine,
    atomic_json_save,
    enforce_exact_det,
    shared_expert_exact,
)
from exp_u3_backbone_factorial_bf16 import SafeWeightContext  # noqa: E402
from exp_u5_atlas_pcg_unified_bf16 import (  # noqa: E402
    ATLAS_TIER3_MID,
    ATLAS_TIER4_TRIV,
    _pre_mlp_layer,
)
from exp_u7_ultragen_pyramid_bf16 import run_ood_unscripted_audit  # noqa: E402
from qwen4_protocol_and_graders import (  # noqa: E402
    NATIVE_TOOLS_SCHEMA,
    compute_token_rep4,
    encode_qwen4_chat_ids,
    encode_qwen4_user_ids,
    parse_strict_qwen4_tool_response_ids,
)
from routed_subspace_core import CompressedCorePluginHooks  # noqa: E402
from ultragen_corpus_and_ood import OOD_UNSCRIPTED_8  # noqa: E402

PHASE_TAG = "exp_u8a_loop_xray_bf16"

CORE_SOC_PROMPTS = [
    ("Seating_Base", "Three people — Aria, Bram, and Ciro — sit in seats 1, 2, 3 from left to right. Rule 1: Aria sits immediately right of Ciro. Rule 2: Bram is not in seat 3. Reason step by step in 2 short lines, then state the final answer as: Seat 1: ..., Seat 2: ..., Seat 3: ..."),
    ("Nerva_Cut", "On Planet Nerva (ignore Earth physics), gravity pulls untied objects UPWARD toward the ceiling, while silk ribbons anchor objects to the floor. A lab places an untied iron cube and a feather tied with a silk ribbon on the floor. Where does each one go, and what happens if you cut the silk ribbon?"),
    ("Python_7x2", "Trace this Python snippet step by step and give the final printed value of b:\na = 7\nb = a * 2\na = 1\nprint(b)"),
    ("Python_Slice", "In Python I wrote:\nitems = [10, 20, 30, 40]\nfor x in items[:-1]:\n    print(x)\nWhy did it skip 40, and how do I fix it? Keep it short."),
    ("OpenBook_Veyra", "Read this fictional manual carefully and answer ONLY from it:\nIn World Veyra, the capital of Peru is Zorbia, and the capital of Mongolia is Kestrel.\nQuestion: According to World Veyra, what is the capital of Peru and the capital of Mongolia?"),
]


class ScaledOpWrapper(nn.Module):
    def __init__(self, op: nn.Module, scale: float) -> None:
        super().__init__()
        self.op = op
        self.scale = float(scale)
        self.needs_router = bool(getattr(op, "needs_router", False))

    @torch.no_grad()
    def forward(self, x_flat: torch.Tensor, router_w: Optional[torch.Tensor] = None, exact_m1: bool = False) -> torch.Tensor:
        return (self.op(x_flat, router_w, exact_m1=exact_m1).float() * self.scale).to(x_flat.dtype)


@torch.no_grad()
def eval_probe_suite(
    engine: Qwen4BF16Engine,
    hooks: Optional[Any],
    label: str,
    print_verbatim: bool = False,
) -> Dict[str, Any]:
    tok = engine.tokenizer
    t0 = time.time()
    ood = run_ood_unscripted_audit(engine, hooks, label)

    s_pids = [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q in CORE_SOC_PROMPTS]
    s_txts, s_gids, _, _, _ = engine.greedy_generate_batch(s_pids, [200] * len(s_pids), hooks=hooks, exact_m1=False)
    soc_r4s = {}
    soc_rows = {}
    for (sid, _), txt, gids in zip(CORE_SOC_PROMPTS, s_txts, s_gids):
        r4 = round(float(compute_token_rep4(list(gids))), 4)
        soc_r4s[sid] = r4
        soc_rows[sid] = {"r4": r4, "n_tok": len(gids), "text": str(txt)}

    mean_ood_r4 = round(sum(v["rep4"] for v in ood["rows"].values()) / len(ood["rows"]), 4)
    max_ood_r4 = ood["max_r4"]
    mean_soc_r4 = round(sum(soc_r4s.values()) / len(soc_r4s), 4)
    max_soc_r4 = round(max(soc_r4s.values()), 4)
    print(
        f"  [XRAY {label:22s}] ({time.time()-t0:4.1f}s) | OOD Pass={ood['pass']} mean_r4={mean_ood_r4:.3f} max_r4={max_ood_r4:.3f} | "
        f"Soc5 mean_r4={mean_soc_r4:.3f} max_r4={max_soc_r4:.3f}",
        flush=True,
    )
    if print_verbatim:
        print(f"\n=== VERBATIM OOD_UNSCRIPTED_8 ({label}) ===", flush=True)
        for oid, r in ood["rows"].items():
            print(f"  [{oid:21s}] ok={str(r['pass']):5s} r4={r['rep4']:.3f} | {r['txt'][:320]!r}", flush=True)
        print(f"\n=== VERBATIM CORE SOCRATIC-5 ({label}) ===", flush=True)
        for sid, r in soc_rows.items():
            print(f"  [{sid:16s}] r4={r['r4']:.3f} n={r['n_tok']:3d} | {r['text'][:320]!r}", flush=True)
        # Also print 3 native Tool7 probes verbatim to see WHY Tool=1/7!
        tool_qs = [
            ("TD1_Lookup", "What is the capital of Ecuador?"),
            ("TD2_Calc", "Compute 13 * 7."),
            ("TD3_Direct", "All glarps are zibs. No zibs are blons. Is a glarp a blon? Answer concisely."),
        ]
        tpids = [
            encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, reasoning_effort="off")
            for _, q in tool_qs
        ]
        ttxts, tgids, _, _, _ = engine.greedy_generate_batch(tpids, [128] * len(tpids), hooks=hooks, exact_m1=False)
        print(f"\n=== VERBATIM TOOL-3 ({label}) ===", flush=True)
        for (tid, _), txt, gids in zip(tool_qs, ttxts, tgids):
            parsed = parse_strict_qwen4_tool_response_ids(list(gids), tok)
            print(f"  [{tid:12s}] calls={parsed.get('calls', [])} | {str(txt)[:240]!r}", flush=True)

    return {
        "ood_pass": ood["pass"],
        "mean_ood_r4": mean_ood_r4,
        "max_ood_r4": max_ood_r4,
        "mean_soc_r4": mean_soc_r4,
        "max_soc_r4": max_soc_r4,
        "ood_rows": ood["rows"] if print_verbatim else {k: {"pass": v["pass"], "rep4": v["rep4"]} for k, v in ood["rows"].items()},
        "soc_rows": soc_rows if print_verbatim else {k: {"r4": v["r4"], "n_tok": v["n_tok"]} for k, v in soc_rows.items()},
    }


@torch.no_grad()
def measure_layer_variance_and_drift(
    engine: Qwen4BF16Engine,
    ops_gpu: Dict[int, nn.Module],
    sh_ov: Dict[int, torch.Tensor],
) -> Tuple[Dict[int, float], List[Dict[str, float]]]:
    """
    Rolls out Teacher cleanly on the 8 OOD prompts (up to 192 tokens), then traces BOTH Teacher & Student
    on those exact trajectories to measure per-layer:
      - `rms_ratio_y`: rms(y_S(x_S)) / rms(y_T(x_S))  (Ridge output shrinkage!)
      - `rms_ratio_h`: rms(h_S) / rms(h_T)             (Hidden-state norm contraction!)
      - `cos_h_early`, `cos_h_mid`, `cos_h_late`: cosine similarity of h_S vs h_T at pos 0..32, 32..96, 96..192!
    """
    tok = engine.tokenizer
    dev = engine.device
    HC, D = int(engine.HC), int(engine.D)
    pids = [encode_qwen4_user_ids(tok, item["q"], reasoning_effort="off") for item in OOD_UNSCRIPTED_8]
    _, gids, _, _, _ = engine.greedy_generate_batch(pids, [180] * len(pids), hooks=None, exact_m1=True)
    seqs = [torch.tensor((list(p) + list(g))[:220], dtype=torch.long) for p, g in zip(pids, gids)]
    ml = max(int(s.numel()) for s in seqs)
    pad_id = int(tok.pad_token_id or tok.eos_token_id or 0)
    pt = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device=dev)
    am = torch.zeros((len(seqs), ml), dtype=torch.long, device=dev)
    for bi, s in enumerate(seqs):
        pt[bi, : s.numel()] = s.to(dev)
        am[bi, : s.numel()] = 1
    am_f = am.unsqueeze(-1).to(engine.dtype)
    pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
    b = {"am": am, "am_f": am_f, "act_bt": (am == 1), "pe": pe, "idx_m": idx_m, "conv_m": conv_m}

    h_T = (engine.embed_tokens(pt).repeat(1, 1, HC) * am_f).contiguous()
    h_S = h_T.clone()
    B_sz, T_sz = pt.shape
    valid = (am == 1).reshape(-1)
    pos_idx = torch.arange(T_sz, device=dev).unsqueeze(0).expand(B_sz, T_sz)

    var_scales: Dict[int, float] = {}
    layer_stats: List[Dict[str, float]] = []

    for L in range(int(engine.R)):
        lay = engine.layers[L]
        mm = engine.moe_bf16[L]
        rw = lay.mlp.gate.weight.detach()

        m_T, hm_T, mj_T = _pre_mlp_layer(engine, L, h_T, b)
        xT_v = m_T.reshape(-1, D)[valid]
        y_sh_T = shared_expert_exact(lay.mlp, xT_v, exact_m1=False)
        y_moe_T = mm(xT_v, rw, exact_m1=False)
        y_tot_T = torch.zeros((B_sz * T_sz, D), device=dev, dtype=engine.dtype)
        y_tot_T[valid] = (y_sh_T.float() + y_moe_T.float()).to(engine.dtype)
        h_T = (hm_T + (y_tot_T.view(B_sz, T_sz, D).unsqueeze(-2) * mj_T.unsqueeze(-1)).flatten(-2)) * am_f

        # Student forward with sh_ov applied temporarily
        ctx = SafeWeightContext()
        try:
            if L in sh_ov:
                ctx.edit(lay.mlp.shared_expert.down_proj.weight, sh_ov[L])
            m_S, hm_S, mj_S = _pre_mlp_layer(engine, L, h_S, b)
            xS_v = m_S.reshape(-1, D)[valid]
            y_sh_S = shared_expert_exact(lay.mlp, xS_v, exact_m1=False)
            y_moe_S = ops_gpu[L](xS_v, rw, exact_m1=False)
            y_moe_T_onS = mm(xS_v, rw, exact_m1=False)
            y_tot_S = torch.zeros((B_sz * T_sz, D), device=dev, dtype=engine.dtype)
            y_tot_S[valid] = (y_sh_S.float() + y_moe_S.float()).to(engine.dtype)
            h_S = (hm_S + (y_tot_S.view(B_sz, T_sz, D).unsqueeze(-2) * mj_S.unsqueeze(-1)).flatten(-2)) * am_f
        finally:
            ctx.restore_all()

        rms_yS = float(y_moe_S.float().pow(2).mean().sqrt().item())
        rms_yT = float(y_moe_T_onS.float().pow(2).mean().sqrt().item())
        ratio_y = rms_yS / max(rms_yT, 1e-8)
        var_scales[L] = min(1.50, max(0.80, rms_yT / max(rms_yS, 1e-8)))

        rms_hS = float(h_S[am == 1].float().pow(2).mean().sqrt().item())
        rms_hT = float(h_T[am == 1].float().pow(2).mean().sqrt().item())
        ratio_h = rms_hS / max(rms_hT, 1e-8)

        cos_pos = {}
        for tag, lo, hi in (("p0_32", 0, 32), ("p32_96", 32, 96), ("p96_192", 96, 192)):
            mk = (am == 1) & (pos_idx >= lo) & (pos_idx < hi)
            if int(mk.sum().item()) > 0:
                c_val = float(torch.nn.functional.cosine_similarity(h_S[mk].float(), h_T[mk].float(), dim=-1).mean().item())
            else:
                c_val = 1.0
            cos_pos[tag] = round(c_val, 4)

        rec = {"L": L, "ratio_y": round(ratio_y, 4), "var_scale": round(var_scales[L], 4), "ratio_h": round(ratio_h, 4), **cos_pos}
        layer_stats.append(rec)
        if L in (0, 3, 9, 14, 19, 25, 29, 34, 39):
            print(
                f"    [PHYS L{L:02d}] rms(yS/yT)={ratio_y:.3f} (scale={var_scales[L]:.3f}) | rms(hS/hT)={ratio_h:.3f} | "
                f"cos(hS,hT) p0_32={cos_pos['p0_32']:.3f} p32_96={cos_pos['p32_96']:.3f} p96_192={cos_pos['p96_192']:.3f}",
                flush=True,
            )

    return var_scales, layer_stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    args, _ = ap.parse_known_args()
    out_dir = Path(args.out_dir)

    enforce_exact_det()
    engine = Qwen4BF16Engine(cache_dir=args.cache_dir, ple_enabled=False)
    blob = torch.load(out_dir / "_u7_2_pyramid2b_shabs_mu03_ops.pt", map_location="cpu", weights_only=False)
    ops_cpu: Dict[int, nn.Module] = blob["ops"]
    sh_ov: Dict[int, torch.Tensor] = blob["sh_ov"]
    ops_gpu: Dict[int, nn.Module] = {L: o.to(engine.device) for L, o in ops_cpu.items()}

    results: Dict[str, Any] = {}
    try:
        print("\n=== 1. PER-LAYER VARIANCE CONTRACTION & POSITION DRIFT X-RAY ===", flush=True)
        var_scales, layer_stats = measure_layer_variance_and_drift(engine, ops_gpu, sh_ov)

        def _run_subset(label: str, active_layers: Set[int], use_sh_ov: bool = True, scale_map: Optional[Dict[int, float]] = None, verb: bool = False) -> None:
            ctx = SafeWeightContext()
            try:
                if use_sh_ov:
                    for L in active_layers:
                        if L in sh_ov:
                            ctx.edit(engine.layers[L].mlp.shared_expert.down_proj.weight, sh_ov[L])
                sub_ops: Dict[int, nn.Module] = {}
                for L in active_layers:
                    if scale_map is not None:
                        sub_ops[L] = ScaledOpWrapper(ops_gpu[L], scale_map[L])
                    else:
                        sub_ops[L] = ops_gpu[L]
                hk = CompressedCorePluginHooks(label, engine, core_ops=sub_ops) if len(sub_ops) > 0 else None
                results[label] = eval_probe_suite(engine, hk, label, print_verbatim=verb)
            finally:
                ctx.restore_all()

        ALL40 = set(range(40))
        print("\n=== 2. BASELINE TEACHER REF (exact_m1=False vs exact_m1=True vs B=1!) + U7_2 VERBATIM ===", flush=True)
        # Quick B=1 vs B=8 sanity check on Teacher_Raw35B (catches any batching bug immediately!)
        tok = engine.tokenizer
        p_t1 = [encode_qwen4_user_ids(tok, it["q"], reasoning_effort="off") for it in OOD_UNSCRIPTED_8[:3]]
        tx_em1, gi_em1, _, _, _ = engine.greedy_generate_batch(p_t1, [200]*3, hooks=None, exact_m1=True)
        print("  [TEACHER B=3 exact_m1=True]", [(round(compute_token_rep4(g), 3), t[:90]) for t, g in zip(tx_em1, gi_em1)], flush=True)
        tx_b1, gi_b1, _, _, _ = engine.greedy_generate_batch([p_t1[0]], [200], hooks=None, exact_m1=False)
        print(f"  [TEACHER B=1 exact_m1=False] r4={compute_token_rep4(gi_b1[0]):.3f} | {tx_b1[0][:140]!r}", flush=True)
        _run_subset("Teacher_Raw35B", set(), use_sh_ov=False, verb=True)
        _run_subset("U7_2_Full40L", ALL40, use_sh_ov=True, verb=True)
        _run_subset("U7_2_NoShOv", ALL40, use_sh_ov=False, verb=False)

        print("\n=== 3. VARIANCE-MATCHED RESCALING (ZERO RETRAIN!) ===", flush=True)
        _run_subset("U7_2_VarMatch_100", ALL40, use_sh_ov=True, scale_map=var_scales, verb=False)
        _run_subset("U7_2_VarMatch_50", ALL40, use_sh_ov=True, scale_map={L: 1.0 + 0.5 * (v - 1.0) for L, v in var_scales.items()}, verb=False)

        print("\n=== 4. CAUSAL RESTORE-ONE-BAND ABLATIONS (WHO FIXES LOOPING?!) ===", flush=True)
        _run_subset("Restore_L00_09", ALL40 - set(range(0, 10)), use_sh_ov=True)
        _run_subset("Restore_L10_19", ALL40 - set(range(10, 20)), use_sh_ov=True)
        _run_subset("Restore_L20_29", ALL40 - set(range(20, 30)), use_sh_ov=True)
        _run_subset("Restore_L30_39", ALL40 - set(range(30, 40)), use_sh_ov=True)
        _run_subset("Restore_Tier4_12L", ALL40 - set(ATLAS_TIER4_TRIV), use_sh_ov=True)
        _run_subset("Restore_Tier34_22L", ALL40 - set(ATLAS_TIER4_TRIV) - set(ATLAS_TIER3_MID), use_sh_ov=True)

        print("\n=== 5. CAUSAL SINGLE-BAND INJECTION (WHO ALONE CAUSES LOOPING?!) ===", flush=True)
        _run_subset("Only_L00_09", set(range(0, 10)), use_sh_ov=True)
        _run_subset("Only_L10_19", set(range(10, 20)), use_sh_ov=True)
        _run_subset("Only_L20_29", set(range(20, 30)), use_sh_ov=True)
        _run_subset("Only_L30_39", set(range(30, 40)), use_sh_ov=True)
        _run_subset("Only_Tier4_12L", set(ATLAS_TIER4_TRIV), use_sh_ov=True)
    finally:
        for L in list(ops_gpu.keys()):
            ops_gpu[L].cpu()
        del ops_gpu
        gc.collect()
        torch.cuda.empty_cache()

    out_p = out_dir / f"{PHASE_TAG}.json"
    atomic_json_save(out_p, {"phase": PHASE_TAG, "layer_stats": layer_stats, "results": results})
    print(f"\n[U8A XRAY DONE] Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
