#!/usr/bin/env python3
r"""
Unified Experiment U13A: 90-Second Causal X-Ray — Astra Full-256 Router (`A0/A1/A2`) + 6-Band Causal Swap + Late-Band Collapse Test!
===================================================================================================================================
Zero retraining! Loads cached `_u12_2_80k_sub3b_ops.pt` & `_u12_1_80k_2p17b_ops.pt` directly on the warm H100 (`0.0s` reload) to answer
with 100% causal certainty:
  1. **Astra U13-A Frozen Router Diagnostic (`A0` sliced vs `A1` full-256 renorm vs `A2` full-256 unrenorm original weights):**
     Isolates forced wrong-expert substitution (`A0 -> A1`) and surviving-weight amplification (`A1 -> A2`) on BOTH `U12_2` (`2.97B`)
     and `U12_1` (`2.17B` MoE), plus logs exact per-layer dropped mass `m_drop` across `TRAIN-36` & `OOD`!
  2. **Exact 6-Band Causal Isolation on `U12_2` (`2.97B`):**
     Swaps each band (`L00–05`, `L06–13`, `L14–19`, `L20–25`, `L26–39`) individually back to uncompressed `T35B_ShFix_Only`, AND tests
     removing `sh_absorb`, to locate the EXACT physical layers killing `WL_p` (`0.984 -> 0.212`), `AR_p`, and `OOD`!
  3. **Pillar-1 × Pillar-2 `L26–L38` Late-MoE Collapse Test on `T35B_ShFix_Only`:**
     Tests replacing `L26–L38` MoE on `T35B_ShFix_Only` with ONLY `W0 + F_sh` (zero routed experts!) to measure exact causal impact on
     `WL_p`, `OB_p`, `AR_p`, `OOD`, `Socratic`, AND `GLk64` trivia!
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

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
from exp_u7_ultragen_pyramid_bf16 import run_ood_unscripted_audit  # noqa: E402
from purify_pafc_stage1f_bf16 import StaticFoldedPAFCContextV3  # noqa: E402
from purify_pafc_stage1i_bf16 import apply_stage1i_static_fold  # noqa: E402
from routed_subspace_core import CompressedCorePluginHooks  # noqa: E402
from vector_space_map import _compact_bb, _compact_t36  # noqa: E402

PHASE_TAG = "exp_u13a_router_and_band_xray_bf16"
SH_SCALES_STAB: Dict[int, float] = {0: 0.5, 1: 0.25, 2: 0.0, 3: 0.0}


class FullRouterModeWrapperGPU(nn.Module):
    """
    Wraps a `FlexibleCoopPrunedMoEOpGPU` to evaluate Astra's exact 3-way router diagnostic WITHOUT refitting:
      - `mode == "A0"`: original sliced router `rw[kept_experts]`
      - `mode == "A1"`: full 256-expert router `S = Top8(x @ rw_256.T)`, keep `K = S ∩ E_keep`, RENORMALIZE surviving weights
      - `mode == "A2"`: full 256-expert router `S = Top8(x @ rw_256.T)`, keep `K = S ∩ E_keep`, ORIGINAL unrenormalized `w_e`!
      - `mode == "W0_SH_ONLY"`: ZERO routed experts (`y = W0(x) + F_sh(x)` only!)
    Also accumulates `(m_drop_sum, k_surv_sum, n_tok)` telemetry cleanly!
    """

    needs_router = True
    replaces_total_nl = False

    def __init__(self, base_op: nn.Module, mode: str, n_full_experts: int = 256) -> None:
        super().__init__()
        self.base = base_op
        self.mode = str(mode)
        self.n_full = int(n_full_experts)
        dev = base_op.down.device
        # Lookup table: orig_e [0..255] -> local kept index [0..E_keep-1] or -1 if dropped!
        lut = torch.full((self.n_full,), -1, dtype=torch.long, device=dev)
        ke = base_op.kept_experts.to(dev)
        lut[ke] = torch.arange(ke.numel(), device=dev, dtype=torch.long)
        self.register_buffer("orig_to_local", lut, persistent=False)
        self.m_drop_sum = 0.0
        self.k_surv_sum = 0.0
        self.n_tok = 0

    def reset_stats(self) -> None:
        self.m_drop_sum = 0.0
        self.k_surv_sum = 0.0
        self.n_tok = 0

    @torch.no_grad()
    def forward(self, x_flat: torch.Tensor, router_w: Optional[torch.Tensor] = None, exact_m1: bool = False) -> torch.Tensor:
        if self.mode == "A0":
            return self.base(x_flat, router_w, exact_m1=exact_m1)
        N, D = int(x_flat.shape[0]), int(x_flat.shape[1])
        if N == 0:
            return x_flat
        op = self.base
        acc = torch.zeros((N, D), device=x_flat.device, dtype=torch.float32)

        if self.mode != "W0_SH_ONLY":
            assert router_w is not None
            rl = F.linear(x_flat.float(), router_w.float())  # [N, 256] FULL router!
            rp = F.softmax(rl, dim=-1)
            tv, ti = torch.topk(rp, k=op.top_k, dim=-1)  # [N, 8]
            tw_orig = tv / (tv.sum(dim=-1, keepdim=True) + 1e-12)  # [N, 8] exact teacher top-8 weights!

            loc = self.orig_to_local[ti]  # [N, 8] in [-1, E_keep-1]
            surv_mask = loc >= 0
            w_surv_sum = (tw_orig * surv_mask.float()).sum(dim=-1, keepdim=True)
            self.m_drop_sum += float((1.0 - w_surv_sum).sum().item())
            self.k_surv_sum += float(surv_mask.float().sum().item())
            self.n_tok += N

            if self.mode == "A1":
                tw_use = torch.where(surv_mask, tw_orig / w_surv_sum.clamp_min(1e-12), torch.zeros_like(tw_orig))
            elif self.mode == "A2":
                tw_use = torch.where(surv_mask, tw_orig, torch.zeros_like(tw_orig))
            else:
                raise ValueError(self.mode)

            valid_flat = surv_mask.reshape(-1)
            if bool(valid_flat.any().item()):
                fe = loc.reshape(-1)[valid_flat]
                ft = torch.arange(N, device=x_flat.device, dtype=torch.long).unsqueeze(1).expand(N, op.top_k).reshape(-1)[valid_flat]
                fw = tw_use.reshape(-1)[valid_flat]
                ord_i = torch.argsort(fe, stable=True)
                tok_s = ft.index_select(0, ord_i)
                w_s = fw.index_select(0, ord_i)
                cnts = torch.bincount(fe, minlength=op.E_eff)
                offs = torch.cumsum(cnts, dim=0, dtype=torch.int32)
                gu_h = F.grouped_mm(x_flat.index_select(0, tok_s).contiguous(), op.gate_up.transpose(1, 2), offs=offs)
                gp, up = gu_h.chunk(2, dim=-1)
                act = (F.silu(gp.float()) * up.float()).to(op.down.dtype).contiguous()
                ye = F.grouped_mm(act, op.down.transpose(1, 2), offs=offs)
                acc.index_add_(0, tok_s, ye.float() * w_s.unsqueeze(-1))

        # Shared universal bank (`F_sh`) + linear residual (`W_0`) evaluated ONCE (no double-counting!)
        if getattr(op, "has_dense", False) and op.sh_gate is not None:
            sh_a = (F.silu(F.linear(x_flat, op.sh_gate).float()) * F.linear(x_flat, op.sh_up).float()).to(op.sh_down.dtype)
            acc = acc + F.linear(sh_a, op.sh_down).float()
        if getattr(op, "has_w0", False) and op.w0_A is not None:
            acc = acc + F.linear(F.linear(x_flat, op.w0_A), op.w0_B).float()
        return acc.to(x_flat.dtype)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args, _ = ap.parse_known_args()

    enforce_exact_det(0)
    t_all = time.time()
    out_dir = Path(args.out_dir)
    engine = Qwen4BF16Engine(cache_dir=Path(args.cache_dir), ple_enabled=False)
    runner = PhaseRunner(engine, out_dir=out_dir)
    raw_cache = runner.get_or_compute_raw_baselines()
    raw_hfin_norms = raw_cache["baselines"]["Raw_BF16_PLE_OFF"]["train36_grouped_mm"]["h_fin_norms"]
    pad_id = int(engine.tokenizer.pad_token_id or engine.tokenizer.eos_token_id or 0)
    fast_scr = FastUnifiedScreen(engine, pad_id)

    b2 = torch.load(out_dir / "_u12_2_80k_sub3b_ops.pt", map_location="cpu", weights_only=False)
    b1 = torch.load(out_dir / "_u12_1_80k_2p17b_ops.pt", map_location="cpu", weights_only=False)
    s8 = torch.load(out_dir / "_u12_2_student_rank8_deltas.pt", map_location="cpu", weights_only=False)

    folder = StaticFoldedPAFCContextV3(engine, moe_layers=[], dn_layers=[], sh_layers=[0, 1, 2, 3])
    results: Dict[str, Any] = {}
    ood_audits: Dict[str, Any] = {}
    live_audits: Dict[str, Any] = {}

    def _quick_eval(label: str, hk: Optional[CompressedCorePluginHooks], do_ood: bool = False, do_live: bool = False) -> Dict[str, Any]:
        fs = fast_scr.eval(engine, hk, exact_m1=False)
        t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
        bb = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
        c, b = _compact_t36(t36), _compact_bb(bb)
        print(
            f"  [XRAY {label:32s}] Irred={c['Irred_Core_p']:.3f} Core={c['Core_p']:.3f} WL={c['WL_p']:.3f} "
            f"OB={c['OB_p_tok0_fixed']:.3f} AR={c['AR_p']:.3f} EOS={c['EOS_p']:.3f} | "
            f"T_EN={c['T_EN']:+5.2f} T_ML={c['T_ML']:+5.2f} 45w={b['y1945_wwii']:+5.2f} 45a={b['y1945_arith']:+5.2f} | ec={fs['ec_min']:+.2f}",
            flush=True,
        )
        results[label] = {"train36": c, "bb": b, "fast": fs}
        if do_ood:
            oo = run_ood_unscripted_audit(engine, hk, label)
            ood_audits[label] = oo
            for oid in ("OOD2_Contrapositive", "OOD4_Constrained_Story", "OOD6_Bicycle_Fluency", "OOD8_Epistemic_Honesty"):
                r = oo["rows"][oid]
                print(f"    [{oid:22s}] ok={str(r['pass']):5s} r4={r['rep4']:.3f} | {r['txt'][:110]!r}", flush=True)
        if do_live:
            live_audits[label] = run_batched_live_audit(engine, hk, label)
        return results[label]

    try:
        apply_stage1i_static_fold(engine, folder, sh_scales_0123=SH_SCALES_STAB, moe_dual_cfgs=None, dn_delta_w=None)

        # ---- PART 1: Astra U13-A Frozen Router Diagnostic on U12_2 (2.97B) ----
        print("\n=== PART 1: ASTRA U13-A FROZEN ROUTER DIAGNOSTIC ON U12_2 (2.97B) ===", flush=True)
        ops2_g = {int(L): o.to(engine.device) for L, o in b2["ops"].items()}
        sh2 = b2["sh_ov"]
        sh_ctx2 = SafeWeightContext()
        try:
            for L, w in sh2.items():
                sh_ctx2.edit(engine.layers[int(L)].mlp.shared_expert.down_proj.weight, w)

            for mode in ("A0", "A1", "A2"):
                wrapped = {L: FullRouterModeWrapperGPU(o, mode=mode) for L, o in ops2_g.items()}
                hk = CompressedCorePluginHooks(f"U12_2_{mode}", engine, core_ops=wrapped)
                _quick_eval(f"U12_2_Router_{mode}", hk, do_ood=(mode in ("A1", "A2")), do_live=(mode == "A2"))
                if mode == "A2":
                    m_stats = {
                        f"L{L:02d}": {
                            "m_drop": round(w.m_drop_sum / max(1, w.n_tok), 3),
                            "k_surv": round(w.k_surv_sum / max(1, w.n_tok), 2),
                        }
                        for L, w in sorted(wrapped.items())
                    }
                    results["U12_2_Router_A2"]["drop_stats"] = m_stats
                    avg_md = sum(v["m_drop"] for v in m_stats.values()) / len(m_stats)
                    print(f"    [A2 DROPPED MASS] mean_m_drop={avg_md:.3f} | " + " ".join(f"L{L:02d}:{m_stats[f'L{L:02d}']['m_drop']:.2f}" for L in (0, 3, 5, 8, 14, 20, 25, 28, 34, 39)), flush=True)
        finally:
            sh_ctx2.restore_all()

        # ---- PART 2: 6-Band Causal Swap on U12_2 (Restore 1 band at a time to pure Teacher, incl. shared_expert!) ----
        print("\n=== PART 2: 6-BAND CAUSAL SWAP ON U12_2 (WHICH BAND KILLS WL_p & OOD?) ===", flush=True)
        bands = [
            ("Restore_L00_05", set(range(0, 6))),
            ("Restore_L06_13", set(range(6, 14))),
            ("Restore_L14_19", set(range(14, 20))),
            ("Restore_L20_25", set(range(20, 26))),
            ("Restore_L26_39", set(range(26, 40))),
        ]
        for bname, rest_set in bands:
            sub_ops = {L: o for L, o in ops2_g.items() if L not in rest_set}
            sh_ctx_b = SafeWeightContext()
            try:
                for L, w in sh2.items():
                    if int(L) not in rest_set:
                        sh_ctx_b.edit(engine.layers[int(L)].mlp.shared_expert.down_proj.weight, w)
                hk_b = CompressedCorePluginHooks(f"U12_2_{bname}", engine, core_ops=sub_ops)
                _quick_eval(f"U12_2_{bname}", hk_b, do_ood=(bname in ("Restore_L00_05", "Restore_L26_39")))
            finally:
                sh_ctx_b.restore_all()

        # ---- PART 3: Check `StudentRank8` at `scale=2.0` (4x stronger) on U12_2 ----
        print("\n=== PART 3: STUDENT RANK-8 SCALE=2.0 CHECK ON U12_2 ===", flush=True)
        sh_ctx3 = SafeWeightContext()
        try:
            for L, w in sh2.items():
                sh_ctx3.edit(engine.layers[int(L)].mlp.shared_expert.down_proj.weight, w)
            for L, dw in s8["stud_deltas"].items():
                w_cur = engine.layers[int(L)].linear_attn.out_proj.weight.detach()
                sh_ctx3.edit(engine.layers[int(L)].linear_attn.out_proj.weight, (w_cur.float() + 4.0 * dw.to(w_cur.device).float()).to(w_cur.dtype))
            hk_s = CompressedCorePluginHooks("U12_2_Rank8_s2", engine, core_ops=ops2_g)
            _quick_eval("U12_2_Rank8_s2", hk_s, do_ood=True, do_live=True)
        finally:
            sh_ctx3.restore_all()

        # Check `U12_2` WITHOUT `sh_absorb` (tests whether `sh_absorb` hurt `WL_p`!)
        print("\n=== PART 4: ABLATE `sh_absorb` ON U12_2 + TEST `L26–L38 = W0_SH_ONLY` ON TEACHER! ===", flush=True)
        hk_nosh = CompressedCorePluginHooks("U12_2_NoShAbs", engine, core_ops=ops2_g)
        _quick_eval("U12_2_NoShAbs", hk_nosh, do_ood=False)

        # Pillar 1 x Pillar 2 test: on pure `T35B_ShFix_Only`, collapse `L26..L38` MoE to ZERO routed experts (`W0 + F_sh` only)!
        late_w0sh = {L: FullRouterModeWrapperGPU(ops2_g[L], mode="W0_SH_ONLY") for L in range(26, 39)}
        hk_late = CompressedCorePluginHooks("T35B_L26_38_W0ShOnly", engine, core_ops=late_w0sh)
        _quick_eval("T35B_L26_38_W0ShOnly", hk_late, do_ood=True, do_live=True)

        # Also check `L26..L39` (including L39!) = W0_SH_ONLY
        late_all = {L: FullRouterModeWrapperGPU(ops2_g[L], mode="W0_SH_ONLY") for L in range(26, 40)}
        hk_late_all = CompressedCorePluginHooks("T35B_L26_39_W0ShOnly", engine, core_ops=late_all)
        _quick_eval("T35B_L26_39_W0ShOnly", hk_late_all, do_ood=False)

        for L in list(ops2_g.keys()):
            ops2_g[L].cpu()
        del ops2_g; gc.collect(); torch.cuda.empty_cache()

        # ---- PART 5: Astra U13-A Frozen `A2` Check on `U12_1` (`2.17B` MoE) ----
        print("\n=== PART 5: ASTRA U13-A FROZEN `A2` CHECK ON U12_1 (2.17B MoE) ===", flush=True)
        ops1_g = {int(L): o.to(engine.device) for L, o in b1["ops"].items()}
        sh1 = b1["sh_ov"]
        sh_ctx1 = SafeWeightContext()
        try:
            for L, w in sh1.items():
                sh_ctx1.edit(engine.layers[int(L)].mlp.shared_expert.down_proj.weight, w)
            wrapped1 = {L: FullRouterModeWrapperGPU(o, mode="A2") for L, o in ops1_g.items()}
            hk1_a2 = CompressedCorePluginHooks("U12_1_Router_A2", engine, core_ops=wrapped1)
            _quick_eval("U12_1_Router_A2", hk1_a2, do_ood=True, do_live=True)
        finally:
            sh_ctx1.restore_all()
            for L in list(ops1_g.keys()):
                ops1_g[L].cpu()
            del ops1_g; gc.collect(); torch.cuda.empty_cache()

    finally:
        rest_chk = folder.restore_pristine(verify_exact=True)
        print(f"[U13A RESTORE CHECK] {rest_chk}", flush=True)
        assert rest_chk["byte_exact_restored"], f"Byte-exact restore FAILED: {rest_chk}"

    payload = {
        "phase": PHASE_TAG,
        "elapsed_s": round(time.time() - t_all, 1),
        "results": results,
        "live_audits": live_audits,
        "ood_audits": ood_audits,
    }
    out_p = out_dir / f"{PHASE_TAG}.json"
    atomic_json_save(out_p, payload)
    print(f"\n[U13A DONE] Saved -> {out_p} in {payload['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
