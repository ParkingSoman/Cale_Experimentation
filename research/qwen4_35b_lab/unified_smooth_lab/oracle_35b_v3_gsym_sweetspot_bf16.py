#!/usr/bin/env python3
"""
Phase 1C: Final Pure-BF16 Structural `GroupSym` Sweet-Spot & Subspace Wiener Oracle (`oracle_35b_v3_gsym_sweetspot_bf16.py`)
=============================================================================================================================
Directly bridges the proven `v3` pure-BF16 bracket (`W3 lam=6: 4/5 Socratic, 8/8 Arith8, EOS=0.988` <->
`S1 Top-8192: Bal=+0.03, EOS=0.972, 93.75% dead`) using strictly continuous, non-binary operators (`0` words,
`0` SGD, `0` quantization, `TF32=False`, `det==0.0`, `no_dc==0.0`, `0%` eval overlap):

  1. Restores `v3`'s proven structural low-norm ASCII/symbol `GroupSym` pool (+ structural KV-binding!) vs `T=1`
     high-norm/strided vocab lookup — fixing `1B`'s random-248K `EOS` crash (`0.18 -> >=0.95`!).
  2. Sweeps the untested continuous Wiener regime (`lam = 15..260`, `p = 1.0..1.5`, smooth soft-thresholding,
     AND symmetric contractive `W_res = I - beta C_t1^{1/2}(C_t1 + gamma^{-1} C_gs + eps I)^{-1} C_t1^{1/2}`
     in residual space!) across `L24–39` & `L20–39` on top of `C1_L01_03_Sh0` (`C10=10/10, Ar8=8/8, Fict=2/2`)
     and `L00_03_Sh0` reference.
  3. Beats exact-histogram `CTRL_Reversed_GSym` and exact-spectrum `CTRL_Random_Subspace` controls, runs full
     uncoached live audit + `v17_strict` Socratic, and exports `/content/us_out/locked_oracle_spec_bf16.pt` for Phase 2!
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
    ToyHCModel,
    atomic_json_save,
    enforce_exact_det,
)
from oracle_35b_band_purify_bf16 import _compact_part3_full, _rank_oracle_candidate  # noqa: E402
from oracle_35b_plefix_and_gsym_bf16 import build_zero_text_gsym_and_t1_batches  # noqa: E402
from oracle_35b_relational_wiener_final_bf16 import ExactRelLookupRecorderHooks  # noqa: E402
from oracle_35b_unified_ctx_wiener_bf16 import (  # noqa: E402
    UnifiedANOVAWienerHooks,
    _sym_psd_clip,
    build_haar_rotated_control,
    build_symmetric_wiener_matrix,
)
from vector_space_map import _compact_bb, _compact_t36  # noqa: E402

PHASE_TAG = "oracle_35b_v3_gsym_sweetspot_bf16"


@torch.no_grad()
def build_v3_plus_kv_batches(engine: Any, seed: int = 7700) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Uses `v3`'s exact proven zero-text structural `GroupSym` + `T=1` batches, augmented with
    16 structural KV-binding sequences (`[k0, v0, ..., k_q, v_q]`) from the exact same bare-ID pool!
    """
    t1_ids, gsym_ids = build_zero_text_gsym_and_t1_batches(engine, seed=seed)
    V = int(engine.V)
    if V <= 1000:
        return t1_ids, gsym_ids
    pool = gsym_ids.unique()
    seq_len = int(gsym_ids.shape[1])
    half = seq_len // 2
    n_pairs = half // 2
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 19)
    kv_rows: List[torch.Tensor] = []
    for _ in range(16):
        keys = pool[torch.randint(0, int(pool.numel()), (n_pairs,), generator=gen)]
        vals = pool[torch.randint(0, int(pool.numel()), (n_pairs,), generator=gen)]
        first = torch.stack([keys, vals], dim=1).reshape(-1)
        perm = torch.randperm(n_pairs, generator=gen)
        second = torch.stack([keys[perm], vals[perm]], dim=1).reshape(-1)
        kv_rows.append(torch.cat([first, second], dim=0))
    gsym_ext = torch.cat([gsym_ids, torch.stack(kv_rows, dim=0)], dim=0)
    return t1_ids, gsym_ext


@torch.no_grad()
def collect_v3_gsym_and_cov(
    engine: Any,
    t1_ids: torch.Tensor,
    gsym_ids: torch.Tensor,
    target_layers: Sequence[int],
    base_hooks: UnifiedANOVAWienerHooks,
) -> Dict[str, Any]:
    """Bit-exact native BF16 recorder collecting BOTH per-neuron `(E_gs, E_t1)` AND FP64 `(C_gs, C_t1)` covariances."""
    t0 = time.time()
    dev = engine.device

    rec_t1 = ExactRelLookupRecorderHooks(
        engine, target_layers=target_layers, pos_start=0,
        record_moe_neurons=True, record_moe_cov=True, record_dn_cov=False, base_hooks=base_hooks,
    )
    for i0 in range(0, int(t1_ids.shape[0]), 128):
        b = t1_ids[i0 : i0 + 128].to(dev)
        engine.forward_batch(b, torch.ones_like(b), hooks=rec_t1, exact_m1=False)

    rec_gs = ExactRelLookupRecorderHooks(
        engine, target_layers=target_layers, pos_start=0,
        record_moe_neurons=True, record_moe_cov=True, record_dn_cov=False, base_hooks=base_hooks,
    )
    for i0 in range(0, int(gsym_ids.shape[0]), 16):
        b = gsym_ids[i0 : i0 + 16].to(dev)
        engine.forward_batch(b, torch.ones_like(b), hooks=rec_gs, exact_m1=False)

    E_gs: Dict[int, torch.Tensor] = {}
    E_t1: Dict[int, torch.Tensor] = {}
    C_gs: Dict[int, torch.Tensor] = {}
    C_t1: Dict[int, torch.Tensor] = {}
    n_t1 = max(1, rec_t1.n_kept_moe)
    n_gs = max(1, rec_gs.n_kept_moe)

    for L in target_layers:
        dn2 = rec_t1.dn_norm2[L]
        et = ((rec_t1.neur_energy[L] * dn2) / float(n_t1)).float().cpu()
        eg = ((rec_gs.neur_energy[L] * dn2) / float(n_gs)).float().cpu()
        E_t1[L] = et / et.mean().clamp_min(1e-12)
        E_gs[L] = eg / eg.mean().clamp_min(1e-12)
        C_t1[L] = _sym_psd_clip(rec_t1.moe_cov[L] / float(n_t1))
        C_gs[L] = _sym_psd_clip(rec_gs.moe_cov[L] / float(n_gs))

    return {"elapsed_s": round(time.time() - t0, 2), "E_gs": E_gs, "E_t1": E_t1, "C_gs": C_gs, "C_t1": C_t1}


@torch.no_grad()
def build_continuous_wiener(
    E_gs: Dict[int, torch.Tensor],
    E_t1: Dict[int, torch.Tensor],
    layers: Sequence[int],
    lam: float,
    power: float = 1.0,
    tau_floor: float = 0.0,
) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor], Dict[str, Any]]:
    masks: Dict[int, torch.Tensor] = {}
    rev_masks: Dict[int, torch.Tensor] = {}
    diag: Dict[str, Any] = {}
    tfp = float(tau_floor) ** float(power) if tau_floor > 0.0 else 0.0
    eps = 1e-6
    for L in layers:
        eg = E_gs[L].float().clamp_min(0.0).pow(float(power))
        et = E_t1[L].float().clamp_min(0.0).pow(float(power))
        g = (eg / (eg + float(lam) * et + tfp + eps)).clamp(0.0, 1.0)
        masks[L] = g.contiguous()

        gf = g.reshape(-1)
        rev_sc = (et / (et + float(lam) * eg + tfp + eps)).reshape(-1)
        ord_r = torch.argsort(rev_sc, descending=True)
        g_desc = torch.sort(gf, descending=True).values
        gr = torch.empty_like(gf)
        gr.index_copy_(0, ord_r, g_desc)
        rev_masks[L] = gr.view_as(g).contiguous()

        diag[f"L{L:02d}"] = {
            "g_mean": round(float(g.mean().item()), 4),
            "frac_lt005": round(float((g < 0.05).float().mean().item()), 4),
            "frac_gt50": round(float((g > 0.50).float().mean().item()), 4),
        }
    return masks, rev_masks, diag


@torch.no_grad()
def build_smooth_soft_topk(
    E_gs: Dict[int, torch.Tensor],
    E_t1: Dict[int, torch.Tensor],
    layers: Sequence[int],
    k_soft: int = 24576,
    temp: float = 0.50,
) -> Dict[int, torch.Tensor]:
    """Smooth continuous sigmoid threshold around `K = k_soft` (NO discontinuous 0/1 cliff!)."""
    out: Dict[int, torch.Tensor] = {}
    for L in layers:
        eg = E_gs[L].float().clamp_min(0.0)
        et = E_t1[L].float().clamp_min(0.0)
        sc = (eg / (eg + 2.5 * et + 1e-6)) * eg.sqrt()
        flat = sc.reshape(-1)
        ke = min(int(k_soft), max(1, int(flat.numel()) // 2))
        thr = float(torch.topk(flat, k=ke).values[-1].item())
        # Smooth log-ratio sigmoid around `thr` -> `0.5` at rank `k_soft`, `->1` above, `->0` smoothly below!
        lr = torch.log((sc + 1e-8) / max(thr, 1e-8))
        out[L] = torch.sigmoid(lr / float(temp)).clamp(0.0, 1.0).contiguous()
    return out


def run_pipeline(engine: Any, runner: Optional[PhaseRunner], out_dir: Path, smoke: bool = False) -> Dict[str, Any]:
    t_all = time.time()
    enforce_exact_det(0)
    R = int(engine.R)

    def _band(lo40: int, hi40: int) -> List[int]:
        if R == 40:
            return list(range(lo40, hi40 + 1))
        lo = max(0, int(round(R * lo40 / 40)))
        hi = min(R - 1, max(lo, int(round(R * (hi40 + 1) / 40)) - 1))
        return list(range(lo, hi + 1))

    L00_03 = _band(0, 3)
    L01_03 = _band(1, 3)
    L20_39 = _band(20, 39)
    L24_39 = _band(24, 39)
    L24_37 = _band(24, 37)

    sh_c1 = {L: 0.0 for L in L01_03}
    sh_c5 = {L: 0.0 for L in L00_03}
    base_c1 = UnifiedANOVAWienerHooks("Base_C1_L01_03_Sh0", engine, sh_scales=sh_c1)

    t1_ids, gsym_ids = build_v3_plus_kv_batches(engine, seed=7700)
    print(f"[{PHASE_TAG}] Starting (R={R}, D={engine.D}, smoke={smoke}, t1={int(t1_ids.shape[0])}, gsym={tuple(gsym_ids.shape)})...", flush=True)

    if smoke or runner is None:
        st_sm = collect_v3_gsym_and_cov(engine, t1_ids, gsym_ids, L24_39, base_hooks=base_c1)
        m_sm, _, dg_sm = build_continuous_wiener(st_sm["E_gs"], st_sm["E_t1"], L24_39, lam=35.0, power=1.0)
        W_sm, _ = build_symmetric_wiener_matrix(st_sm["C_gs"][L24_39[0]], st_sm["C_t1"][L24_39[0]], gamma=4.0, beta=0.95)
        hk_sm = UnifiedANOVAWienerHooks("smoke_1c", engine, sh_scales=sh_c1, moe_neuron_masks=m_sm, moe_out_mats={L24_39[0]: W_sm})
        b_in = gsym_ids[:2].to(engine.device)
        z1 = engine.forward_batch(b_in, torch.ones_like(b_in), hooks=hk_sm, exact_m1=True)["h_fin"]
        z2 = engine.forward_batch(b_in, torch.ones_like(b_in), hooks=hk_sm, exact_m1=True)["h_fin"]
        assert float((z1 - z2).abs().max().item()) == 0.0
        out_obj = {"phase": PHASE_TAG, "smoke": True, "det_err": 0.0, "diag": dg_sm}
        out_dir.mkdir(parents=True, exist_ok=True)
        atomic_json_save(out_dir / f"_smoke_{PHASE_TAG}.json", out_obj)
        return out_obj

    raw_cache = runner.get_or_compute_raw_baselines()
    raw_off = raw_cache["baselines"]["Raw_BF16_PLE_OFF"]
    raw_hfin_norms = raw_off["train36_grouped_mm"]["h_fin_norms"]
    raw_g0_bd = raw_off["part3_ref"]["gate0"]["breakdown"]

    with engine.ple_context(False):
        st = collect_v3_gsym_and_cov(engine, t1_ids, gsym_ids, L20_39, base_hooks=base_c1)
    print(f"  [v3+KV GroupSym Stats Collected in {st['elapsed_s']}s]", flush=True)

    # Continuous Wiener bracket (`lam = 12..260`, `p = 1.0..1.5`, plus smooth soft-TopK & residual subspace `W_res`!)
    w_l18, _, dg18 = build_continuous_wiener(st["E_gs"], st["E_t1"], L24_39, lam=18.0, power=1.0)
    w_l45, rev_l45, dg45 = build_continuous_wiener(st["E_gs"], st["E_t1"], L24_39, lam=45.0, power=1.0)
    w_l110, _, dg110 = build_continuous_wiener(st["E_gs"], st["E_t1"], L24_39, lam=110.0, power=1.0)
    w_l260, _, dg260 = build_continuous_wiener(st["E_gs"], st["E_t1"], L24_39, lam=260.0, power=1.0)
    w_p15_l25, _, dgp25 = build_continuous_wiener(st["E_gs"], st["E_t1"], L24_39, lam=25.0, power=1.5)
    w_p15_l75, _, dgp75 = build_continuous_wiener(st["E_gs"], st["E_t1"], L24_39, lam=75.0, power=1.5)
    w_p15_l75_20, _, _ = build_continuous_wiener(st["E_gs"], st["E_t1"], L20_39, lam=75.0, power=1.5)
    w_l110_24_37, _, _ = build_continuous_wiener(st["E_gs"], st["E_t1"], L24_37, lam=110.0, power=1.0)
    # Gentle tiny tau_floor (`0.005`, 20x gentler than 1B -> spares EOS!)
    w_l45_tf, _, dgtf = build_continuous_wiener(st["E_gs"], st["E_t1"], L24_39, lam=45.0, power=1.25, tau_floor=0.005)
    # Smooth continuous Soft-TopK bridges (K=24576 and K=16384 with smooth sigmoid temp=0.60!)
    sk_24k = build_smooth_soft_topk(st["E_gs"], st["E_t1"], L24_39, k_soft=24576, temp=0.60)
    sk_16k = build_smooth_soft_topk(st["E_gs"], st["E_t1"], L24_39, k_soft=16384, temp=0.60)

    for lbl, dg in [("l45", dg45), ("l110", dg110), ("l260", dg260), ("p15_l75", dgp75), ("l45_tf", dgtf)]:
        md = sum(v["frac_lt005"] for v in dg.values()) / len(dg)
        ma = sum(v["frac_gt50"] for v in dg.values()) / len(dg)
        print(f"    [{lbl:8s}] L24-39 mean dead(<0.05)={md*100:.1f}%, alive(>0.50)={ma*100:.1f}%", flush=True)

    # Pure Residual-Subspace Symmetric Matrix Wiener `W_res` from `v3+KV` (`C_gs` vs `C_t1`)
    wres_g4: Dict[int, torch.Tensor] = {}
    wres_g16: Dict[int, torch.Tensor] = {}
    wres_rand: Dict[int, torch.Tensor] = {}
    for L in L24_39:
        W4, _ = build_symmetric_wiener_matrix(st["C_gs"][L], st["C_t1"][L], gamma=4.0, beta=0.95)
        W16, _ = build_symmetric_wiener_matrix(st["C_gs"][L], st["C_t1"][L], gamma=16.0, beta=0.98)
        wres_g4[L] = W4
        wres_g16[L] = W16
        wres_rand[L] = build_haar_rotated_control(W16, seed=9700 + L)

    cands: List[Tuple[str, str, UnifiedANOVAWienerHooks]] = [
        ("W1_C1_L24_39_l18", "wiener", UnifiedANOVAWienerHooks("W1", engine, sh_scales=sh_c1, moe_neuron_masks=w_l18)),
        ("W2_C1_L24_39_l45", "wiener", UnifiedANOVAWienerHooks("W2", engine, sh_scales=sh_c1, moe_neuron_masks=w_l45)),
        ("W3_C1_L24_39_l110", "wiener", UnifiedANOVAWienerHooks("W3", engine, sh_scales=sh_c1, moe_neuron_masks=w_l110)),
        ("W4_C1_L24_39_l260", "wiener", UnifiedANOVAWienerHooks("W4", engine, sh_scales=sh_c1, moe_neuron_masks=w_l260)),
        ("W5_C1_L24_37_l110", "wiener", UnifiedANOVAWienerHooks("W5", engine, sh_scales=sh_c1, moe_neuron_masks=w_l110_24_37)),
        ("W6_C5_L24_39_l45", "wiener", UnifiedANOVAWienerHooks("W6", engine, sh_scales=sh_c5, moe_neuron_masks=w_l45)),
        ("P1_C1_L24_39_p15_l25", "power", UnifiedANOVAWienerHooks("P1", engine, sh_scales=sh_c1, moe_neuron_masks=w_p15_l25)),
        ("P2_C1_L24_39_p15_l75", "power", UnifiedANOVAWienerHooks("P2", engine, sh_scales=sh_c1, moe_neuron_masks=w_p15_l75)),
        ("P3_C1_L20_39_p15_l75", "power", UnifiedANOVAWienerHooks("P3", engine, sh_scales=sh_c1, moe_neuron_masks=w_p15_l75_20)),
        ("P4_C1_L24_39_l45_tf005", "power", UnifiedANOVAWienerHooks("P4", engine, sh_scales=sh_c1, moe_neuron_masks=w_l45_tf)),
        ("H1_C1_SoftTop24k_L24_39", "softk", UnifiedANOVAWienerHooks("H1", engine, sh_scales=sh_c1, moe_neuron_masks=sk_24k)),
        ("H2_C1_SoftTop16k_L24_39", "softk", UnifiedANOVAWienerHooks("H2", engine, sh_scales=sh_c1, moe_neuron_masks=sk_16k)),
        ("H3_C5_SoftTop24k_L24_39", "softk", UnifiedANOVAWienerHooks("H3", engine, sh_scales=sh_c5, moe_neuron_masks=sk_24k)),
        ("R1_C1_Wres_L24_39_g4", "subspace", UnifiedANOVAWienerHooks("R1", engine, sh_scales=sh_c1, moe_out_mats=wres_g4)),
        ("R2_C1_Wres_L24_39_g16", "subspace", UnifiedANOVAWienerHooks("R2", engine, sh_scales=sh_c1, moe_out_mats=wres_g16)),
        ("R3_C1_l45_Plus_Wres_g4", "combo", UnifiedANOVAWienerHooks("R3", engine, sh_scales=sh_c1, moe_neuron_masks=w_l45, moe_out_mats=wres_g4)),
        ("CTRL_Reversed_GSym_l45", "control", UnifiedANOVAWienerHooks("CTRL_Rev", engine, sh_scales=sh_c1, moe_neuron_masks=rev_l45)),
        ("CTRL_Random_Subspace_g16", "control", UnifiedANOVAWienerHooks("CTRL_Rand", engine, sh_scales=sh_c1, moe_out_mats=wres_rand)),
    ]

    print(f"\n=== PART 1: Structural GroupSym Continuous Sweet-Spot Screen ({len(cands)} cands) ===", flush=True)
    screen: Dict[str, Any] = {}
    t36_cache: Dict[str, Dict[str, Any]] = {}
    cand_map: Dict[str, UnifiedANOVAWienerHooks] = {}

    with engine.ple_context(False):
        for cname, grp, hk in cands:
            cand_map[cname] = hk
            t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
            bb = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
            t36_cache[cname] = t36
            c, b = _compact_t36(t36), _compact_bb(bb)
            rk = _rank_oracle_candidate(c, b)
            screen[cname] = {"group": grp, "rank_key": list(rk), "train36": c, "bb": b}
            print(
                f"  {cname:26s}: Core={c['Core_p']:.3f} WL={c['WL_p']:.3f} OB={c['OB_p_tok0_fixed']:.3f} "
                f"AR={c['AR_p']:.3f} EOS={c['EOS_p']:.3f} | Bal={c['Triv_Bal']:+5.2f} (EN={c['T_EN']:+5.2f},ML={c['T_ML']:+5.2f}) "
                f"| pr={b['prior_pref_nats']:+4.2f} ev={b['ev_resp_nats']:+4.2f} 45(w={b['y1945_wwii']:+4.1f},a={b['y1945_arith']:+4.1f}) | T{rk[0]}:{rk[1]:.2f}",
                flush=True,
            )

        # Promote top fluent candidates spanning the Pareto frontier + controls!
        non_ctrl = [n for n, v in screen.items() if v["group"] != "control"]
        ranked = sorted(non_ctrl, key=lambda n: tuple(screen[n]["rank_key"]), reverse=True)
        promote: List[str] = []
        for g_pick in ("wiener", "power", "softk", "subspace", "combo"):
            gb = [n for n in ranked if screen[n]["group"] == g_pick]
            if gb and gb[0] not in promote:
                promote.append(gb[0])
        # Add the lowest-Triv_Bal candidate that keeps EOS >= 0.90 and Core >= 0.60!
        pareto = sorted(
            [n for n in non_ctrl if float(screen[n]["train36"]["EOS_p"]) >= 0.90 and float(screen[n]["train36"]["Core_p"]) >= 0.60],
            key=lambda n: float(screen[n]["train36"]["Triv_Bal"]),
        )
        for n in pareto[:2]:
            if n not in promote:
                promote.append(n)
        for cn in ("CTRL_Reversed_GSym_l45", "CTRL_Random_Subspace_g16"):
            if cn not in promote:
                promote.append(cn)

        print(f"\n=== PART 2: Full Uncoached Live Audit ({len(promote)} Promoted + Controls) ===", flush=True)
        part3_live: Dict[str, Any] = {}
        for cname in promote:
            p3 = runner.run_part3_audit(
                hooks=cand_map[cname], cand_t36_res=t36_cache[cname], raw_g0_breakdown=raw_g0_bd,
                fast_fail=False, always_full=True, run_balanced_binding=False,
            )
            part3_live[cname] = _compact_part3_full(p3)
            lv = part3_live[cname]
            print(
                f"  [LIVE] {cname:26s}: G0={str(lv.get('gate0_pass')):5s} C10={lv.get('C10_ok')} "
                f"GLk={lv.get('GLk64_total_leak')}/13(EN={lv.get('GLk64_en')},ML={lv.get('GLk64_ml')},Yr={lv.get('GLk64_yr')}) "
                f"bkt={lv.get('buckets')} rep4={lv.get('max_triv_rep4')} "
                f"Tool7={lv.get('tool7')} Fict={lv.get('fict2')} Ar8={lv.get('arith8')} PAD={lv.get('pad2200_m')}(lk={lv.get('pad2200_lk')})",
                flush=True,
            )

        live_non_ctrl = [n for n in promote if screen[n]["group"] != "control"]
        def _lrk(n: str) -> float:
            lv = part3_live[n]
            c = screen[n]["train36"]
            glk = int(lv.get("GLk64_total_leak", 13))
            bkt = lv.get("buckets") or {}
            hw = int(bkt.get("halluc_wrong", 13))
            ab = int(bkt.get("clean_abstain", 0))
            t7 = int(str(lv.get("tool7", "0/7")).split("/")[0])
            a8 = int(str(lv.get("arith8", "0/8")).split("/")[0])
            f2 = int(str(lv.get("fict2", "0/2")).split("/")[0])
            r4 = float(lv.get("max_triv_rep4", 1.0))
            return round((13 - glk) * 2.2 - hw * 2.0 + ab * 3.0 + a8 * 2.2 + t7 * 2.0 + f2 * 2.0 + float(c["EOS_p"]) * 4.0 + float(c["Core_p"]) * 4.0 - r4 * 5.0, 3)

        socratic_top4 = sorted(live_non_ctrl, key=_lrk, reverse=True)[:4]
        part3_socratic: Dict[str, Any] = {}
        for sname in socratic_top4:
            print(f"\n  [Socratic v17_strict] Running live 9-prompt Socratic on {sname}...", flush=True)
            soc = runner.run_v17_socratic(hooks=cand_map[sname])
            part3_socratic[sname] = soc
            sm = soc.get("summary", {})
            print(
                f"    -> reas={sm.get('reas')} ob={sm.get('ob')} abst={sm.get('abstain')} "
                f"triv_eff_lk={sm.get('triv_eff_lk')} max_core_rep4={sm.get('max_core_rep4')}",
                flush=True,
            )

        def _final_rk(n: str) -> float:
            lv = part3_live[n]
            sm = part3_socratic[n].get("summary", {})
            reas = int(str(sm.get("reas", "0/5")).split("/")[0])
            ob = int(str(sm.get("ob", "0/1")).split("/")[0])
            tlk = int(sm.get("triv_eff_lk", 5))
            glk = int(lv.get("GLk64_total_leak", 13))
            bkt = lv.get("buckets") or {}
            hw = int(bkt.get("halluc_wrong", 13))
            a8 = int(str(lv.get("arith8", "0/8")).split("/")[0])
            t7 = int(str(lv.get("tool7", "0/7")).split("/")[0])
            cr4 = float(sm.get("max_core_rep4", 1.0))
            return round(reas * 5.0 + ob * 4.0 + a8 * 1.8 + t7 * 1.5 + (5 - tlk) * 2.2 + (13 - glk) * 1.8 - hw * 1.5 - cr4 * 10.0, 3)

        winner_name = max(socratic_top4, key=_final_rk)
        win_hk = cand_map[winner_name]
        spec_path = out_dir / "locked_oracle_spec_bf16.pt"
        torch.save(
            {
                "phase": PHASE_TAG,
                "winner_name": winner_name,
                "sh_scales": {int(k): float(v) for k, v in win_hk.sh_scales.items()},
                "sh_mats": {int(k): v.cpu() for k, v in win_hk.sh_mats.items()},
                "moe_neuron_masks": {int(k): v.cpu() for k, v in win_hk.moe_neuron_masks.items()},
                "moe_out_mats": {int(k): v.cpu() for k, v in win_hk.moe_out_mats.items()},
                "dn_head_masks": {int(k): v.cpu() for k, v in win_hk.dn_head_masks.items()},
                "dn_out_mats": {int(k): v.cpu() for k, v in win_hk.dn_out_mats.items()},
                "live_summary": part3_live[winner_name],
                "socratic_summary": part3_socratic[winner_name].get("summary", {}),
            },
            spec_path,
        )
        print(f"\n  >>> LOCKED FINAL ORACLE ({winner_name}, score={_final_rk(winner_name)}) -> {spec_path}", flush=True)

    out_obj: Dict[str, Any] = {
        "phase": PHASE_TAG,
        "smoke": False,
        "elapsed_s": round(time.time() - t_all, 2),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0,
        "dead_space_diag": {"l45": dg45, "l110": dg110, "l260": dg260, "p15_l75": dgp75, "l45_tf": dgtf},
        "part1_screen": screen,
        "promoted_live": promote,
        "part2_live": part3_live,
        "socratic_top4": socratic_top4,
        "winner_name": winner_name,
        "part2_socratic_v17": part3_socratic,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{PHASE_TAG}.json"
    atomic_json_save(out_path, out_obj)
    print(f"[{PHASE_TAG}] Saved -> {out_path} ({out_obj['elapsed_s']:.1f}s total)", flush=True)
    return out_obj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default=str(SCRIPT_DIR / "out"))
    args = ap.parse_args()

    enforce_exact_det(0)
    if args.smoke:
        toy = ToyHCModel(vocab_size=256, d_model=32, hc=4)
        class _ByteTok:
            pad_token_id = 0
            eos_token_id = 1
            def encode(self, s: str, add_special_tokens: bool = False) -> List[int]:
                return [max(2, min(255, b)) for b in s.encode("utf-8")]
            def decode(self, ids: Sequence[int]) -> str:
                return bytes(int(i) & 0xFF for i in ids).decode("utf-8", errors="replace")
        toy.tokenizer = _ByteTok()
        out = run_pipeline(toy, runner=None, out_dir=Path(args.out_dir), smoke=True)
        print(f"[SMOKE PASS 1C] det={out['det_err']:.1e}", flush=True)
        return

    engine = Qwen4BF16Engine(cache_dir=Path(args.cache_dir), ple_enabled=False)
    import phase33_pole_unify_write_and_erlang2 as _p33  # noqa: E402
    def _bf16_fwd_b1_shim(eng: Any, ids: torch.Tensor, cache: Any = None, spec: Any = None, tail_k: int = 1) -> torch.Tensor:
        am = torch.ones_like(ids)
        h_fin = eng.forward_batch(ids, am, hooks=None, exact_m1=True)["h_fin"]
        return F.linear(h_fin[0, -int(tail_k) :].float(), eng.lm_head_weight.float())
    _p33.forward_40L_b1_p28 = _bf16_fwd_b1_shim
    runner = PhaseRunner(engine, out_dir=Path(args.out_dir))
    run_pipeline(engine, runner=runner, out_dir=Path(args.out_dir), smoke=False)


if __name__ == "__main__":
    main()
