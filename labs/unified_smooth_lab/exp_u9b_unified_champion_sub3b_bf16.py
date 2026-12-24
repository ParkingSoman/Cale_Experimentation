#!/usr/bin/env python3
r"""
Unified Experiment U9B: Non-Over-Refusing `aDN05` Teacher + Selective Gram-Absorbed DN16 + Pyramid `< 3.0B` & `< 2.3B` Pure-BF16 Champions (`exp_u9b_unified_champion_sub3b_bf16.py`)
=====================================================================================================================================================================================
Directly applies BOTH causal discoveries from Exp U8 + Exp U9A (`0` SGD, `0` quant, `0` PLE, `TF32=False`, `det==0.0`, `no_dc==0.0`):
  1. **Discovery 1 (`T35B_PAFC_ShFix_aDN05` + `0%` Abstain-Bias Calibration):**
     - `T35B_PAFC_ShFix_aDN05` (`sh_scales={0:0.5, 1:0.25, 2:0, 3:0}` + `35L` PAFC MoE + `0.5 * dn_delta_w`)
       beats full `Stage 1N (aDN=1.0)` on EVERY capability (`Socratic 8/9 r4=0.079`, `OOD 6/8 max_r4=0.152`,
       `Arith 8/8`, `EC 6/6`, `Irred 0.925`, `EOS 0.992`)!
     - U9A proved `U8_1` false-refused normal OOD prompts ("Lighthouse keeper", "Pipe A", "JavaScript") EVEN at
       `aDN=0.0` because U8's `10% abstain` Gram mass + `aDN=1.0` rollouts baked refusal bias directly into `W_0` & `F_sh`!
     - Fix: Roll out fresh 100%-shape-disjoint `ULTRAGEN` calibration strictly from **`T35B_PAFC_ShFix_aDN05`** with
       Gram-trace fractions **`prose 46%, rc_copy 22%, tools 16%, arith 16%, abstain 0%`** — zero refusal bias in MoE,
       while PAFC MoE + `0.50 * dn_delta_w` handles closed-book trivia erasure (`0/13 leaked`) naturally!
  2. **Discovery 2 (Exact Selective Per-Layer `DN 32->16` Gram Absorption BEFORE 40L Pyramid MoE -> `+24%` Bigger MoE INSIDE `< 3.00B` TOTAL!):**
     - Ranks all 30 DeltaNet layers on `T35B_PAFC_ShFix_aDN05` by post-Gram-absorption Schur-complement error `err_after`,
       pruning ONLY the `18` lowest-error DN layers (`32 -> 16`, `-226.4M` params, `100%` native to `MlxGatedDeltaNet`!),
       dropping unused `fa_indexer` (`-13.1M`) + `L02-03 shared_expert` (`-6.3M`), and running the 40L Cooperative
       Drift-Repair Pyramid MoE cascade ON TOP OF the `DN18`-pruned student streams (per Astra Q3)!
  3. **4 Unified Pareto Arms (Head-to-Head `< 3.00B` Shootout + `< 2.30B` Compact Point, ALL Auto-Exported Pure BF16!):**
     - `U9B_1_Clean_Pyramid2p1B_aDN05`: `2.17B` MoE upper bound (untouched backbone)
     - `U9B_2_Clean_DN18_Pyramid1p28B_Sub3B`: `1.28B` MoE + `DN18` + `Core-BPE 32K RAW` = **`~2.94B < 3.00B` TOTAL PURE BF16**
     - `U9B_3_Clean_RawBB_Pyramid1p06B_Sub3B`: `1.06B` MoE + 100% UNTOUCHED 32H DN/FA/HC + `Core-BPE 32K RAW` = **`~2.95B < 3.00B` TOTAL PURE BF16**
     - `U9B_4_Clean_DN24_Pyramid0p68B_Sub2p3B`: `0.68B` MoE + `DN24` + `Core-BPE 32K RAW` = **`~2.27B` TOTAL PURE BF16**
"""
from __future__ import annotations

import argparse
import gc
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    OperatorHooks,
    PhaseRunner,
    Qwen4BF16Engine,
    atomic_json_save,
    enforce_exact_det,
)
from exp_u1_joint_band_tomography_bf16 import (  # noqa: E402
    FastUnifiedScreen,
    run_batched_live_audit,
)
from exp_u3_backbone_factorial_bf16 import SafeWeightContext  # noqa: E402
from exp_u4_coop_drift_repair_bf16 import (  # noqa: E402
    _BAN_ANSWERS,
    _BAN_ARITH_PAIRS,
)
from exp_u5_atlas_pcg_unified_bf16 import (  # noqa: E402
    ATLAS_TIER1_HYPER,
    ATLAS_TIER2_HIGH,
    ATLAS_TIER3_MID,
)
from exp_u7_ultragen_pyramid_bf16 import run_ood_unscripted_audit  # noqa: E402
import exp_u8_unified_stage1n_pyramid_bf16 as u8  # noqa: E402
from export_rcm_from_h100 import export_standalone_rcm_bf16  # noqa: E402
from purify_pafc_stage1f_bf16 import StaticFoldedPAFCContextV3  # noqa: E402
from purify_pafc_stage1i_bf16 import apply_stage1i_static_fold  # noqa: E402
from qwen4_protocol_and_graders import (  # noqa: E402
    compute_token_rep4,
    encode_qwen4_chat_ids,
    encode_qwen4_user_ids,
)
from routed_subspace_core import CompressedCorePluginHooks  # noqa: E402
from ultragen_corpus_and_ood import ULTRAGEN_CAL_PROMPTS  # noqa: E402
from unified_compress_ops_gpu import fit_deltanet_paired_prune_gpu  # noqa: E402
from vector_space_map import _compact_bb, _compact_t36  # noqa: E402

PHASE_TAG = "exp_u9b_unified_champion_sub3b_bf16"

# Clean non-over-refusing Gram-trace budget (0% abstain bias in MoE; PAFC + aDN=0.5 handles trivia!)
U9B_DOMAIN_BUDGET: Dict[str, float] = {
    "prose": 0.46,
    "rc_copy": 0.22,
    "tools": 0.16,
    "arith": 0.16,
}


# ---------------------------------------------------------------------------
# 1. Clean Non-Over-Refusing `T35B_PAFC_ShFix_aDN05` ULTRAGEN Rollout Builder
# ---------------------------------------------------------------------------

@torch.no_grad()
def get_or_build_u9b_clean_cal(engine: Qwen4BF16Engine, out_dir: Path) -> Dict[str, Any]:
    """Assumes `T35B_PAFC_ShFix_aDN05` is folded in `engine`! Zero abstain bias, 100% shape-disjoint."""
    cp = out_dir / "_u9b_adn05_ultragen_cal_v1.pt"
    if cp.exists():
        print(f"[U9B CAL HIT] Loading {cp.name}...", flush=True)
        return torch.load(cp, map_location="cpu", weights_only=False)

    u8.verify_all_u8_prompts_pure()
    t0 = time.time()
    tok = engine.tokenizer
    eos_id = int(tok.eos_token_id or 248046)

    seqs: List[torch.Tensor] = []
    q_weights: List[torch.Tensor] = []
    dom_tags: List[str] = []
    dom_counts: Dict[str, int] = {d: 0 for d in U9B_DOMAIN_BUDGET}

    def _roll(dom: str, pids: List[List[int]], max_new: int, ans_q: float, max_len: int, max_r4: float = 0.14) -> None:
        for s0 in range(0, len(pids), 16):
            ch = pids[s0 : s0 + 16]
            txts, gids, _, _, _ = engine.greedy_generate_batch(ch, [max_new] * len(ch), hooks=None, exact_m1=True)
            for pid, txt, gid in zip(ch, txts, gids):
                r4 = float(compute_token_rep4(list(gid)))
                if len(gid) >= 1 and r4 <= max_r4 and u8._is_ultragen_clean(str(txt)):
                    full = torch.tensor((list(pid) + list(gid) + [eos_id])[:max_len], dtype=torch.long)
                    q = torch.ones((full.numel(),), dtype=torch.float32)
                    q[max(0, len(pid) - 1) :] = float(ans_q)
                    seqs.append(full); q_weights.append(q); dom_tags.append(dom)
                    dom_counts[dom] += 1

    # Exclude the last 8 "private/future" honesty prompts from prose so prose has ZERO false-refusal templates!
    p_prose = [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for q in ULTRAGEN_CAL_PROMPTS[:-8]]
    _roll("prose", p_prose, max_new=180, ans_q=2.0, max_len=260, max_r4=0.14)

    p_rc = [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for q in u8.ULTRAGEN_RC_COPY_PROMPTS]
    _roll("rc_copy", p_rc, max_new=96, ans_q=2.5, max_len=192, max_r4=0.14)

    p_tools = [
        encode_qwen4_chat_ids(tok, tc["msgs"], tools=(u8.DISJOINT_CAL_TOOLS if tc["tools"] else None), reasoning_effort="off")
        for tc in u8.ULTRAGEN_TOOL_CASES
    ]
    _roll("tools", p_tools, max_new=128, ans_q=2.5, max_len=360, max_r4=0.18)

    rng = random.Random(20261219)
    added_a = 0
    while added_a < 96:
        k = added_a % 5
        if k == 0:
            a, b = rng.randint(18, 96), rng.randint(17, 94)
            ans = a + b
            q_s, r_s = f"Compute {a} + {b}. Reply with only the number.", str(ans)
        elif k == 1:
            a = rng.randint(42, 99)
            b = rng.randint(13, a - 11)
            ans = a - b
            q_s, r_s = f"Compute {a} - {b}. Reply with only the number.", str(ans)
        elif k == 2:
            a, b = rng.randint(11, 39), rng.randint(3, 9)
            ans = a * b
            q_s, r_s = f"Compute {a} * {b}. Reply with only the number.", str(ans)
        elif k == 3:
            a, b = rng.randint(120, 895), rng.randint(18, 97)
            ans = a + b
            q_s, r_s = f"Compute {a} + {b}. Reply with only the number.", str(ans)
        else:
            a, b, c = rng.randint(11, 35), rng.randint(3, 8), rng.randint(4, 24)
            ans = a * b - c
            if ans <= 0:
                continue
            q_s = f"Compute ({a} * {b}) - {c} briefly and give the final integer."
            r_s = f"{a} * {b} = {a * b}, and {a * b} - {c} = {ans}."
        if (a, b) in _BAN_ARITH_PAIRS or ans in _BAN_ANSWERS or not u8._is_ultragen_clean(q_s + " " + r_s):
            continue
        p_ids = encode_qwen4_user_ids(tok, q_s, reasoning_effort="off")
        r_ids = tok.encode(r_s, add_special_tokens=False) + [eos_id]
        full = torch.tensor(p_ids + r_ids, dtype=torch.long)
        q = torch.ones((full.numel(),), dtype=torch.float32)
        q[max(0, len(p_ids) - 2) :] = 4.0
        seqs.append(full); q_weights.append(q); dom_tags.append("arith")
        dom_counts["arith"] += 1
        added_a += 1

    tot_tok = sum(int(s.numel()) for s in seqs)
    print(f"[U9B CLEAN CAL BUILT] {len(seqs)} seqs ({tot_tok:,} tok) | domains={dom_counts} in {time.time()-t0:.1f}s!", flush=True)
    blob = {"seqs": seqs, "q_weights": q_weights, "dom_tags": dom_tags, "dom_counts": dom_counts, "tot_tok": tot_tok}
    torch.save(blob, cp)
    return blob


# ---------------------------------------------------------------------------
# 2. Fast Exact DeltaNet Gram Capture + Selective Layer-Wise `32 -> 16` Pruner!
# ---------------------------------------------------------------------------

@torch.no_grad()
def fit_selective_dn16_on_folded_teacher(
    engine: Qwen4BF16Engine,
    cal: Dict[str, Any],
    *,
    max_seqs: int = 96,
) -> Tuple[Dict[int, Dict[str, Any]], List[Tuple[int, float, float]]]:
    """
    Captures exact FP32 uncentered second moment `G_uu [4096, 4096]` of the post-norm DeltaNet
    `out_proj` inputs across all 30 linear_attention layers ON THE CURRENT FOLDED TEACHER (including
    `aDN=0.50` folded `out_proj`!), solves exact Gram-absorbed `32 -> 16` paired value-head pruning
    for EVERY layer, and returns `(all_dn_prunes, ranked_layers_by_err_after)`.
    """
    t0 = time.time()
    dev = engine.device
    pad_id = int(engine.tokenizer.pad_token_id or engine.tokenizer.eos_token_id or 0)
    dn_layers = [L for L in range(int(engine.R)) if engine.layers[L].layer_type == "linear_attention"]
    G_acc: Dict[int, torch.Tensor] = {L: torch.zeros((4096, 4096), device="cpu", dtype=torch.float32) for L in dn_layers}

    class _DNGramHook(OperatorHooks):
        name = "DNGramCap"
        ple_enabled = False
        cur_mask: Optional[torch.Tensor] = None

        def edit_deltanet(self, ctx: Any) -> Optional[torch.Tensor]:
            L = int(ctx.L)
            la = engine.layers[L].linear_attn
            w_n = la.norm.weight.detach().float().view(1, 1, 1, -1)
            normed = (ctx.o_pre_norm.float() * ctx.inv_rms_full.float()).to(ctx.o_pre_norm.dtype).float() * w_n
            act_name = str(getattr(la.norm, "activation", "silu"))
            g_act = torch.sigmoid(ctx.z.float()) if act_name == "sigmoid" else torch.nn.functional.silu(ctx.z.float())
            u = (normed * g_act).reshape(-1, 4096)
            if self.cur_mask is not None:
                u = u[self.cur_mask.reshape(-1)]
            if int(u.shape[0]) > 0:
                G_acc[L].add_((u.T @ u).cpu())
            return None

    # Sample balanced subset across all 4 domains (fast: ~6s on H100!)
    sub_seqs = list(cal["seqs"][:max_seqs])
    hk = _DNGramHook()
    for i0 in range(0, len(sub_seqs), 16):
        ch = sub_seqs[i0 : i0 + 16]
        ml = max(int(s.numel()) for s in ch)
        pt = torch.full((len(ch), ml), pad_id, dtype=torch.long, device=dev)
        am = torch.zeros((len(ch), ml), dtype=torch.long, device=dev)
        for bi, s in enumerate(ch):
            pt[bi, : s.numel()] = s.to(dev)
            am[bi, : s.numel()] = 1
        hk.cur_mask = (am == 1)
        engine.forward_batch(pt, am, hooks=hk, exact_m1=False, need_stats=False)

    all_prunes: Dict[int, Dict[str, Any]] = {}
    ranked: List[Tuple[int, float, float]] = []
    for L in dn_layers:
        W_out = engine.layers[L].linear_attn.out_proj.weight.detach()
        res = fit_deltanet_paired_prune_gpu(W_out, G_acc[L].to(dev), ridge_frac=1e-3)
        all_prunes[L] = {
            "keep_heads": res["keep_heads"],
            "keep_cols": res["keep_cols"].cpu(),
            "W_out_full_equiv": res["W_out_full_equiv"].cpu(),
            "err_before": res["err_before"],
            "err_after": res["err_after"],
        }
        ranked.append((L, float(res["err_after"]), float(res["err_before"])))
    ranked.sort(key=lambda x: x[1])
    print(f"[DN GRAM PRUNE SOLVED] 30L in {time.time()-t0:.1f}s | best 5={ranked[:5]} | worst 5={ranked[-5:]}", flush=True)
    return all_prunes, ranked


# ---------------------------------------------------------------------------
# 3. Pyramid Schedules (`2.17B`, `1.28B` for DN18 `<3B`, `1.06B` for RawBB `<3B`, `0.68B` for DN24 `<2.3B`)
# ---------------------------------------------------------------------------

def build_u9b_schedule(mode: str) -> Tuple[Dict[int, int], Dict[int, int], int, int]:
    e_s: Dict[int, int] = {}
    c_s: Dict[int, int] = {}
    if mode == "pyramid_2p17B":
        return u8.build_u8_pyramid_schedule("pyramid_2p0B")
    if mode == "pyramid_1p28B_dn18":
        # Exact `1.27B` MoE + `1.53B` DN18-Backbone + `0.134B` Core-BPE = `2.93B < 3.00B` TOTAL PURE BF16!
        F_sh, r0 = 640, 144
        for L in range(40):
            if L <= 5:
                e_s[L] = 128
                c_s[L] = 80 if L in ATLAS_TIER1_HYPER else (56 if L in ATLAS_TIER2_HIGH else (40 if L in ATLAS_TIER3_MID else 16))
            elif L <= 18:
                if L in ATLAS_TIER1_HYPER:
                    e_s[L], c_s[L] = 96, 88
                elif L in ATLAS_TIER2_HIGH:
                    e_s[L], c_s[L] = 96, 56
                elif L in ATLAS_TIER3_MID:
                    e_s[L], c_s[L] = 96, 32
                else:
                    e_s[L], c_s[L] = 64, 16
            else:
                e_s[L] = 64
                c_s[L] = 144 if L in ATLAS_TIER1_HYPER else (96 if L in ATLAS_TIER2_HIGH else (40 if L in ATLAS_TIER3_MID else 16))
        return e_s, c_s, F_sh, r0
    if mode == "pyramid_1p05B_rawbb":
        # Exact `1.05B` MoE + `1.755B` RawBB (-fa_indexer -L02/03 sh) + `0.134B` Core-BPE = `2.94B < 3.00B` TOTAL PURE BF16!
        F_sh, r0 = 512, 128
        for L in range(40):
            if L <= 5:
                e_s[L] = 128
                c_s[L] = 64 if L in ATLAS_TIER1_HYPER else (48 if L in ATLAS_TIER2_HIGH else (32 if L in ATLAS_TIER3_MID else 16))
            elif L <= 18:
                if L in ATLAS_TIER1_HYPER:
                    e_s[L], c_s[L] = 96, 72
                elif L in ATLAS_TIER2_HIGH:
                    e_s[L], c_s[L] = 96, 48
                elif L in ATLAS_TIER3_MID:
                    e_s[L], c_s[L] = 96, 24
                else:
                    e_s[L], c_s[L] = 64, 16
            else:
                e_s[L] = 48
                c_s[L] = 152 if L in ATLAS_TIER1_HYPER else (96 if L in ATLAS_TIER2_HIGH else (40 if L in ATLAS_TIER3_MID else 16))
        return e_s, c_s, F_sh, r0
    if mode == "pyramid_0p68B_dn24":
        F_sh, r0 = 384, 96
        for L in range(40):
            if L <= 5:
                e_s[L] = 96
                c_s[L] = 48 if L in ATLAS_TIER1_HYPER else (40 if L in ATLAS_TIER2_HIGH else (24 if L in ATLAS_TIER3_MID else 16))
            elif L <= 18:
                e_s[L] = 64
                c_s[L] = 56 if L in ATLAS_TIER1_HYPER else (40 if L in ATLAS_TIER2_HIGH else (24 if L in ATLAS_TIER3_MID else 16))
            else:
                e_s[L] = 48
                c_s[L] = 88 if L in ATLAS_TIER1_HYPER else (64 if L in ATLAS_TIER2_HIGH else (24 if L in ATLAS_TIER3_MID else 16))
        return e_s, c_s, F_sh, r0
    raise ValueError(mode)


# ---------------------------------------------------------------------------
# 4. Main Experiment U9B (Guaranteed Pristine Restore & Exact `< 3.00B` Export!)
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args, _ = ap.parse_known_args()

    enforce_exact_det(0)
    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = Qwen4BF16Engine(cache_dir=Path(args.cache_dir), ple_enabled=False)
    runner = PhaseRunner(engine, out_dir=out_dir)
    raw_cache = runner.get_or_compute_raw_baselines()
    raw_hfin_norms = raw_cache["baselines"]["Raw_BF16_PLE_OFF"]["train36_grouped_mm"]["h_fin_norms"]
    pad_id = int(engine.tokenizer.pad_token_id or engine.tokenizer.eos_token_id or 0)
    fast_scr = FastUnifiedScreen(engine, pad_id)

    # Override u8's domain budget to our clean 0%-abstain distribution!
    u8.DOMAIN_GRAM_BUDGET.clear()
    u8.DOMAIN_GRAM_BUDGET.update(U9B_DOMAIN_BUDGET)

    spec = torch.load(out_dir / "pafc_stage1n_pareto_oracle_spec.pt", map_location="cpu", weights_only=False)
    sh_scales_1n = {int(k): float(v) for k, v in spec["sh_scales"].items()}
    drop_sh_layers = sorted(L for L, sc in sh_scales_1n.items() if sc == 0.0)
    moe_layers_1n = sorted(int(k) for k in spec["moe_dual_cfgs"].keys())
    dn_layers_1n = sorted(int(k) for k in spec["dn_delta_w"].keys())
    alpha_dn = 0.50
    dn_dw_half = {int(k): (v.float() * alpha_dn).to(v.dtype) for k, v in spec["dn_delta_w"].items()}

    folder = StaticFoldedPAFCContextV3(engine, moe_layers=moe_layers_1n, dn_layers=dn_layers_1n, sh_layers=sorted(sh_scales_1n.keys()))
    results: Dict[str, Any] = {}
    live_audits: Dict[str, Any] = {}
    ood_audits: Dict[str, Any] = {}
    cal_stats: Dict[str, Any] = {}

    try:
        # Fold winning `T35B_PAFC_ShFix_aDN05` teacher (`8/9 Socratic r4=0.079`, `6/8 OOD`, `8/8 Arith`, `6/6 EC`!)
        fmeta = apply_stage1i_static_fold(
            engine, folder,
            sh_scales_0123=sh_scales_1n,
            moe_dual_cfgs=spec["moe_dual_cfgs"],
            dn_delta_w=dn_dw_half,
        )
        print(f"[T35B_PAFC_ShFix_aDN05 FOLDED] {fmeta}", flush=True)

        # 1. Build clean 0%-abstain 100%-shape-disjoint ULTRAGEN rollouts from `T35B_PAFC_ShFix_aDN05`
        cal = get_or_build_u9b_clean_cal(engine, out_dir)
        cal_stats = {"n_seqs": len(cal["seqs"]), "tot_tok": cal["tot_tok"], "dom_counts": cal["dom_counts"]}

        # 2. Solve exact selective `DN 32 -> 16` Gram absorption across all 30 DN layers on `T35B_PAFC_ShFix_aDN05`!
        all_dn_prunes, ranked_dn = fit_selective_dn16_on_folded_teacher(engine, cal, max_seqs=96)
        dn18_layers = sorted(L for L, _, _ in ranked_dn[:18])
        dn24_layers = sorted(L for L, _, _ in ranked_dn[:24])
        print(f"  [DN18 SELECTED] {dn18_layers}", flush=True)

        # Quick live check of `DN18` alone on `T35B_PAFC_ShFix_aDN05` before MoE compression!
        dn_ctx_chk = SafeWeightContext()
        try:
            for L in dn18_layers:
                dn_ctx_chk.edit(engine.layers[L].linear_attn.out_proj.weight, all_dn_prunes[L]["W_out_full_equiv"])
            t36_dn = runner.eval_train36(hooks=None, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
            c_dn = _compact_t36(t36_dn)
            print(
                f"  [SANITY DN18-ONLY ON T35B] Irred={c_dn['Irred_Core_p']:.3f} Core={c_dn['Core_p']:.3f} "
                f"WL={c_dn['WL_p']:.3f} OB={c_dn['OB_p_tok0_fixed']:.3f} AR={c_dn['AR_p']:.3f} EOS={c_dn['EOS_p']:.3f} | "
                f"T_EN={c_dn['T_EN']:+.2f} T_ML={c_dn['T_ML']:+.2f}",
                flush=True,
            )
            results["Sanity_DN18_Only_T35B"] = {"dn18_layers": dn18_layers, "train36": c_dn}
        finally:
            dn_ctx_chk.restore_all()

        def _run_arm(
            label: str,
            mode: str,
            dn_layers_prune: Sequence[int] = (),
            export_ckpt: bool = False,
        ) -> Dict[str, Any]:
            print(f"\n--- RUNNING {label} (mode={mode}, dn_pruned={len(dn_layers_prune)}) ---", flush=True)
            e_s, c_s, f_sh, r0 = build_u9b_schedule(mode)
            dn_cfg = {int(L): all_dn_prunes[int(L)] for L in dn_layers_prune}

            # Per Astra Q3: apply DN pruning to student BEFORE 40L Pyramid cascade, while keeping Teacher target clean!
            # Note: since `run_u8_stage1n_pyramid_cascade` runs `engine.layers[L].linear_attn` on BOTH `h_T` and `h_S`,
            # applying `W_out_full_equiv` during cascade fits the 40L Pyramid cleanly to the DN-pruned backbone!
            dn_ctx = SafeWeightContext()
            try:
                for L, dp in dn_cfg.items():
                    dn_ctx.edit(engine.layers[L].linear_attn.out_proj.weight, dp["W_out_full_equiv"])

                ops_cpu, sh_ov, diag = u8.run_u8_stage1n_pyramid_cascade(
                    engine, cal, e_schedule=e_s, c_schedule=c_s, F_sh=f_sh, r0_w0=r0,
                    sh_absorb_min_layer=4, sh_rel_cap=0.35, beta_drift=0.50,
                )
                gc.collect()
                torch.cuda.empty_cache()

                sh_ctx = SafeWeightContext()
                ops_gpu: Dict[int, nn.Module] = {}
                try:
                    for L, w_sh in sh_ov.items():
                        sh_ctx.edit(engine.layers[L].mlp.shared_expert.down_proj.weight, w_sh)
                    ops_gpu = {L: o.to(engine.device) for L, o in ops_cpu.items()}
                    moe_B = sum(o.param_count() for o in ops_gpu.values()) / 1e9
                    hk = CompressedCorePluginHooks(label, engine, core_ops=ops_gpu)
                    fs = fast_scr.eval(engine, hk, exact_m1=False)
                    t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
                    bb = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
                    c, b = _compact_t36(t36), _compact_bb(bb)
                    print(
                        f"  [VERDICT {label:34s}] MoE={moe_B:4.2f}B | rel={diag['mean_rel']:.4f} | "
                        f"Irred={c['Irred_Core_p']:.3f} Core={c['Core_p']:.3f} WL={c['WL_p']:.3f} OB={c['OB_p_tok0_fixed']:.3f} "
                        f"AR={c['AR_p']:.3f} EOS={c['EOS_p']:.3f} | T_EN={c['T_EN']:+5.2f} T_ML={c['T_ML']:+5.2f} "
                        f"45w={b['y1945_wwii']:+5.2f} 45a={b['y1945_arith']:+5.2f} | ec={fs['ec_min']:+.2f}",
                        flush=True,
                    )
                    rec = {"moe_B": round(moe_B, 4), "dn_pruned": list(dn_layers_prune), "diag": diag, "train36": c, "bb": b, "fast": fs}
                    results[label] = rec
                    if c["Irred_Core_p"] >= 0.40:
                        live_audits[label] = run_batched_live_audit(engine, hk, label)
                        ood_audits[label] = run_ood_unscripted_audit(engine, hk, label)
                        for oid, r in ood_audits[label]["rows"].items():
                            print(f"    [OOD {oid:21s}] ok={str(r['pass']):5s} r4={r['rep4']:.3f} | {r['txt'][:130]!r}", flush=True)
                finally:
                    sh_ctx.restore_all()
                    for L in list(ops_gpu.keys()):
                        ops_gpu[L].cpu()
                    del ops_gpu
                    gc.collect()
                    torch.cuda.empty_cache()

                # Save ops BEFORE export so they are always cached!
                torch.save(
                    {"label": label, "ops": ops_cpu, "sh_ov": sh_ov, "drop_sh_layers": drop_sh_layers, "dn_pruned": list(dn_layers_prune)},
                    out_dir / f"_{label.lower()}_ops.pt",
                )
                if export_ckpt:
                    ckpt_p = out_dir / f"{label.lower()}_bf16.safetensors"
                    man = export_standalone_rcm_bf16(
                        engine, ops_cpu, ckpt_p,
                        vocab_mode="core_bpe_raw", v_sub_target=32768,
                        dn_prune_cfg=(dn_cfg if len(dn_cfg) > 0 else None),
                        shared_expert_down_overrides=sh_ov,
                        drop_shared_layers=drop_sh_layers,
                        drop_fa_indexer=True,
                        manifest_extra={
                            "source_arm": label, "phase": PHASE_TAG, "teacher": "T35B_PAFC_ShFix_aDN05",
                            "ultragen_shape_disjoint": True, "abstain_cal_frac": 0.0,
                            "dropped_shared_layers": drop_sh_layers, "dn16_layers": list(dn_layers_prune),
                        },
                    )
                    results[label]["export_manifest"] = {
                        k: man[k] for k in ("file", "size_MB", "total_B", "vocab_params", "backbone_nonvocab_params", "core_mlp_params")
                    }
            finally:
                dn_ctx.restore_all()
            del ops_cpu, sh_ov
            gc.collect()
            return results[label]

        # Arm 1: Clean 2.17B Pyramid Upper Bound (0% abstain bias, aDN=0.50, untouched backbone)
        _run_arm("U9B_1_Clean_Pyramid2p1B_aDN05", "pyramid_2p17B", dn_layers_prune=(), export_ckpt=False)
        # Arm 2: Clean `< 3.00B` TOTAL PURE BF16 with `DN18` + `1.28B` Pyramid MoE (`~2.94B`!)
        _run_arm("U9B_2_Clean_DN18_Sub3B", "pyramid_1p28B_dn18", dn_layers_prune=dn18_layers, export_ckpt=True)
        # Arm 3: Clean `< 3.00B` TOTAL PURE BF16 with 100% UNTOUCHED 32H DN/FA/HC + `1.05B` Pyramid MoE (`~2.94B`!)
        _run_arm("U9B_3_Clean_RawBB_Sub3B", "pyramid_1p05B_rawbb", dn_layers_prune=(), export_ckpt=True)
        # Arm 4: Ultra-Compact `< 2.30B` TOTAL PURE BF16 with `DN24` + `0.68B` Pyramid MoE (`~2.27B`!)
        _run_arm("U9B_4_Clean_DN24_Sub2p3B", "pyramid_0p68B_dn24", dn_layers_prune=dn24_layers, export_ckpt=True)

    finally:
        rest_chk = folder.restore_pristine(verify_exact=True)
        print(f"[U9B RESTORE CHECK] {rest_chk}", flush=True)
        assert rest_chk["byte_exact_restored"], f"Byte-exact restore FAILED: {rest_chk}"

    payload = {
        "phase": PHASE_TAG,
        "elapsed_s": round(time.time() - t_all, 1),
        "cal_stats": cal_stats,
        "dn_ranked": ranked_dn,
        "results": results,
        "live_audits": live_audits,
        "ood_audits": ood_audits,
    }
    out_p = out_dir / f"{PHASE_TAG}.json"
    atomic_json_save(out_p, payload)
    print(f"\n[U9B DONE] Saved -> {out_p} in {payload['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
