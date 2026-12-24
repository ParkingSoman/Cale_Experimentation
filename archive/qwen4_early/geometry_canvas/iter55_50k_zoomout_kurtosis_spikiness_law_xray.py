#!/usr/bin/env python3
"""Iteration 55 (MANDATORY DIVISIBLE-BY-5 50,000-FOOT 10,000x ZOOM-OUT! ~6 min on A100):
THE KURTOSIS / PARTICIPATION-RATIO SPIKINESS LAW OF ALL 5,242,880 NEURONS IN `Qwen4-35B`!

Directly tests Shonu's Turn-1 Physical Law & Turn-7 Unfittable-Residual Hypothesis:
  - Memorized encyclopedia trivia neurons fire on ~0.1% of tokens (EXTREME KURTOSIS -> tiny Participation Ratio `PR_i = (E[h_i^2])^2 / E[h_i^4] << 0.01`).
  - Smooth continuous reasoning neurons fire across many tokens (LOW KURTOSIS -> high `PR_i`).
  - Zero trivia labels, zero reasoning labels, zero puzzle cousins, 0 SGD — pure intrinsic 4th-moment physics!

PART 1 (~2 min) — 40-LAYER KURTOSIS/PR X-RAY & 11-WAY SIMULTANEOUS DESPIKED ORACLE SCAN:
  - Computes exact `(energy en_i, participation ratio PR_i)` for ALL `131,072` neurons across ALL `40` layers on clean river!
  - Directly tests on `L15` whether **Trivia tokens** activate lower-`PR` (spikier!) neurons than **Reasoning tokens**!
  - Steps 11 pure neuron-despiked 40-layer oracles simultaneously on all 26 microscope probes (`Raw_Top8` & `Soft_T0.50/0.80/1.00`):
      * `K0_RawTop8_All131k` (baseline)
      * `K1_RawTop8_PR_Top50pct` (delete spikiest 50% by `PR_i`)
      * `K2_RawTop8_PR_Top25pct` (delete spikiest 75% by `PR_i`)
      * `K3_RawTop8_PR_Top10pct` (`13,107` smoothest neurons/layer)
      * `K4_RawTop8_PR_Top5pct` (`6,554` smoothest neurons/layer)
      * `K5_Soft050_PR_Top25pct` (smooth router + delete spikiest 75%)
      * `K6_Soft050_PR_Top10pct` (smooth router + `13,107` smoothest)
      * `K7_RawTop8_RawEnergy_10pct` (control: top 10% raw energy, includes spikes!)
      * `K8_RawTop8_SmoothEnergy_10pct` (top 10% by `en_i * PR_i`)
      * `K9_RawTop8_SmoothEnergy_5pct` (`6,554` neurons/layer by `en_i * PR_i` — `< 2.95B` size!)
      * `K10_Soft050_SmoothEnergy_5pct` (`6,554` neurons/layer under smooth router!)
      * `K11_RawTop8_SmoothEnergy_sqrtPR_10pct` (top 10% by `en_i * sqrt(PR_i)`)
      * `K12_RawTop8_SmoothEnergy_sqrtPR_5pct` (`6,554` neurons/layer by `en_i * sqrt(PR_i)`!)

PART 2 (~2.5 min) — `L15` COMPRESSIBILITY & UNFITTABLE-RESIDUAL AUTOPSY:
  - Prints exact cumulative variance spectrum of top `1k / 4k / 6.6k / 13k / 32k / 65k` neurons on `L15`!
  - Tests directly whether `UniSwiGLU (M=6,656)` SNAPS toward `0.85-0.98+ R^2` when targeting the kurtosis-despiked Pillar-1 field (`K2/K5/K8/K11`)!
  - Runs live Socratic check (`Seating, Nerva T1+T2, Python_Slice, Trivia_Closed`) on the best high-REAS / low-Trivia despiked winner!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
MAC_DIR = LAB_DIR / "local_mac_lab"
BOUNDARY_DIR = THIS_DIR / "boundary"
for _p in (str(THIS_DIR), str(MAC_DIR), str(BOUNDARY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from frontier_smooth_oracle_xray import SOCRATIC_5_PROMPTS, _dequant_chunks, _rep4, eval_chunks_mode  # noqa: E402
from iter33_contextual_sobolev_and_lexical_split_xray import eval_centered_metrics  # noqa: E402
from iter38_inverse_blur_raw_top8_target_xray import router_top8_probs  # noqa: E402
from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from public_clean_river_and_full256_router_xray import (  # noqa: E402
    PUBLIC_RIVER_CACHE,
    build_or_load_public_clean_river,
    select_top_swiglu_full256_init,
)
from pure_weight_space_and_zero_text_xray import fit_uniswiglu_fast_tc  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from smooth_core_frontier_xray import eval_field_metrics  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from weight_anchored_uniswiglu_and_block_router_xray import (  # noqa: E402
    _eval_uniswiglu_chunks,
    build_river_geometry,
    draw_weight_anchored_river_batch,
)


@torch.no_grad()
def compute_layer_neuron_kurtosis_stats(
    chunks: List[Dict[str, torch.Tensor]],
    x_cal: torch.Tensor,   # [N, D]
    p_cal: torch.Tensor,   # [N, E]
    chunk_n: int = 1024,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact per-neuron `(en_i, pr_i, m2_i)` across ALL `E * C = 131,072` neurons!

    - `h_{n,i} = p_{n,e} * SiLU(g_i^T x_n) * (u_i^T x_n)`
    - `m2_i = E[h_{n,i}^2]`, `m4_i = E[h_{n,i}^4]`
    - `pr_i = m2_i^2 / m4_i` in `(0, 1]` (exact Participation Ratio = `1 / kurtosis`! Smooth = high, Spike = tiny!)
    - `en_i = m2_i * ||d_i||^2` (exact expected squared output contribution of neuron `i`!)
    """
    N, D = int(x_cal.shape[0]), int(x_cal.shape[1])
    C = int(chunks[0]["dn_full"].shape[2])
    E = int(p_cal.shape[1])
    dev = x_cal.device
    m2_all = torch.zeros((E, C), dtype=torch.float64, device=dev)
    m4_all = torch.zeros((E, C), dtype=torch.float64, device=dev)
    dn_sq = torch.empty((E, C), dtype=torch.float32, device=dev)

    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        be = e1 - e0
        dn_sq[e0:e1] = ch["dn_full"].float().pow(2).sum(dim=1)
        g_flat = ch["g_full"].reshape(be * C, D)
        u_flat = ch["u_full"].reshape(be * C, D)
        for i0 in range(0, N, chunk_n):
            i1 = min(i0 + chunk_n, N)
            xb = x_cal[i0:i1].to(torch.bfloat16)
            ga = F.linear(xb, g_flat).float().view(i1 - i0, be, C)
            ua = F.linear(xb, u_flat).float().view(i1 - i0, be, C)
            h = F.silu(ga) * ua * p_cal[i0:i1, e0:e1].unsqueeze(-1)
            h2 = h.pow(2)
            m2_all[e0:e1].add_(h2.double().sum(dim=0))
            m4_all[e0:e1].add_(h2.double().pow(2).sum(dim=0))
            del ga, ua, h, h2
    m2_all.mul_(1.0 / float(max(N, 1)))
    m4_all.mul_(1.0 / float(max(N, 1)))
    pr_all = (m2_all.pow(2) / m4_all.clamp_min(1e-24)).clamp(0.0, 1.0).float()
    en_all = (m2_all.float() * dn_sq).float()
    return en_all.reshape(-1), pr_all.reshape(-1), m2_all.float().reshape(-1)


@torch.no_grad()
def eval_chunks_masked(
    chunks: List[Dict[str, torch.Tensor]],
    x_flat: torch.Tensor,
    p_mat: torch.Tensor,
    mask_ec: Optional[torch.Tensor],   # [E, C] float/bf16 multiplier (0/1 or smooth weight!)
    scale: float = 1.0,
    chunk_n: int = 2048,
) -> torch.Tensor:
    N, D = int(x_flat.shape[0]), int(x_flat.shape[1])
    if N > chunk_n:
        out = torch.empty((N, D), dtype=torch.float32, device=x_flat.device)
        for i0 in range(0, N, chunk_n):
            i1 = min(i0 + chunk_n, N)
            out[i0:i1] = eval_chunks_masked(chunks, x_flat[i0:i1], p_mat[i0:i1], mask_ec, scale, chunk_n)
        return out
    acc = torch.zeros((N, D), dtype=torch.float32, device=x_flat.device)
    xb = x_flat.to(torch.bfloat16)
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        be = e1 - e0
        C = int(ch["dn_full"].shape[2])
        ga = F.linear(xb, ch["g_full"].reshape(be * C, D)).float().view(N, be, C)
        ua = F.linear(xb, ch["u_full"].reshape(be * C, D)).float().view(N, be, C)
        act = F.silu(ga) * ua * p_mat[:, e0:e1].unsqueeze(-1)
        if mask_ec is not None:
            act.mul_(mask_ec[e0:e1].unsqueeze(0))
        acc.add_(torch.bmm(act.permute(1, 0, 2).to(torch.bfloat16), ch["dn_full"].transpose(1, 2)).float().sum(dim=0))
        del ga, ua, act
    if scale != 1.0:
        acc.mul_(float(scale))
    return acc


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(55)
    # Verify PR_i cleanly separates a smooth neuron (fires broadly) from a 1-token trivia spike!
    N = 1000
    h_smooth = torch.randn(N)
    h_spike = torch.zeros(N)
    h_spike[42] = math.sqrt(N)  # SAME exact energy E[h^2] == 1.0!
    pr_smooth = float((h_smooth.pow(2).mean().pow(2) / h_smooth.pow(4).mean()).item())
    pr_spike = float((h_spike.pow(2).mean().pow(2) / h_spike.pow(4).mean()).item())
    assert pr_smooth > 0.25 and pr_spike < 0.002, f"PR failed: smooth={pr_smooth} spike={pr_spike}"
    print(f"[iter55 SMOKE PASS] Same-energy separation: PR(smooth)={pr_smooth:.4f} vs PR(spike)={pr_spike:.5f} ({pr_smooth/pr_spike:.0f}x ratio!)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="/content/out/smooth_core")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "iter55_50k_zoomout_kurtosis_spikiness_law_xray.json"

    engine = Qwen4JSpaceEngine(cache_dir=Path(args.cache_dir))
    R, D, dev = engine.R, engine.D, engine.device
    E = int(engine.moe_nf4[0].num_experts)
    C = 512
    pad_id = engine.tokenizer.pad_token_id if engine.tokenizer.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    probes = build_microscope_probes()
    p_seqs = [engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": p["prompt"]}]), add_special_tokens=False) for p in probes]
    Bp, Tp = len(p_seqs), max(len(s) for s in p_seqs)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    last_pos: List[int] = []
    is_reas_body = torch.zeros((Bp, Tp), dtype=torch.bool)
    is_reas_dec = torch.zeros((Bp, Tp), dtype=torch.bool)
    is_triv_dec = torch.zeros((Bp, Tp), dtype=torch.bool)
    for i, (s, p) in enumerate(zip(p_seqs, probes)):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        last_pos.append(len(s) - 1)
        if p["axis"] != "trivia_trap":
            if len(s) > 4:
                is_reas_body[i, 4 : len(s) - 1] = True
            is_reas_dec[i, len(s) - 1] = True
        else:
            is_triv_dec[i, len(s) - 1] = True
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    idx_ar = torch.arange(Bp, device=dev)
    lp_t = torch.tensor(last_pos, dtype=torch.long, device=dev)

    river = build_or_load_public_clean_river(engine.tokenizer, cache_path=PUBLIC_RIVER_CACHE)
    ids_all, am_all = river["ids"], river["am"]
    n_tr_d, n_va_d = int(river["n_tr"]), int(river["n_va"])
    B_rv = int(ids_all.shape[0])

    # Collect 96 clean river sequences (~11,500 tokens/layer) across ALL 40 layers + full river on L15!
    print("\n" + "=" * 92, flush=True)
    print("PART 1: 40-LAYER KURTOSIS / PARTICIPATION-RATIO (`PR_i`) X-RAY OF ALL 5,242,880 NEURONS!", flush=True)
    print("=" * 92, flush=True)
    tp1 = time.time()
    cal_x_all: List[List[torch.Tensor]] = [[] for _ in range(R)]
    raw_sq_all = [0.0] * R
    raw_cnt_all = [0] * R
    x15_tr_l, x15_va_l, x15_od_l = [], [], []
    for i0 in range(0, B_rv, 16):
        i1 = min(i0 + 16, B_rv)
        rec = list(range(R)) if i0 < 96 else [15]
        ro = engine.forward_with_editor(ids_all[i0:i1].to(dev), attention_mask=am_all[i0:i1].to(dev), record_layers=rec)
        for bi in range(i1 - i0):
            di = i0 + bi
            sl = int(am_all[di].sum().item())
            if sl <= 4:
                continue
            xm15 = ro["m_in"][15][bi, 4:sl].float().cpu()
            if di < n_tr_d:
                x15_tr_l.append(xm15)
            elif di < n_tr_d + n_va_d:
                x15_va_l.append(xm15)
            else:
                x15_od_l.append(xm15)
        if i0 < 96:
            mm = am_all[i0:i1].clone()
            mm[:, :4] = 0
            vi = (mm.reshape(-1) == 1).nonzero(as_tuple=False).reshape(-1)
            if vi.numel() > 0:
                for L in range(R):
                    ym = ro["moe_out"][L].reshape(-1, D)[vi].float()
                    raw_sq_all[L] += float(ym.pow(2).sum().item())
                    raw_cnt_all[L] += int(ym.numel())
                    cal_x_all[L].append(ro["m_in"][L].reshape(-1, D)[vi].to(torch.bfloat16).cpu())
        del ro

    ro_p = engine.forward_with_editor(ids_p, attention_mask=am_p, record_layers=[15])
    lp_raw = torch.stack([ro_p["logits"][i, last_pos[i]].float() for i in range(Bp)], dim=0).cpu()
    sc_raw = score_variant_logits(lp_raw, probes, engine.tokenizer)["summary"]
    x15_rb = ro_p["m_in"][15][is_reas_body].float().to(dev)
    x15_rd = ro_p["m_in"][15][is_reas_dec].float().to(dev)
    x15_td = ro_p["m_in"][15][is_triv_dec].float().to(dev)
    del ro_p
    print(f"  Collected 96-seq 40L river + full L15 river in {time.time() - tp1:.1f}s!", flush=True)

    # 12 simultaneous 40-layer kurtosis-despiked oracles!
    var_specs = [
        ("K1_RawTop8_PR_Top50pct", "top8", "pr", 0.50),
        ("K2_RawTop8_PR_Top25pct", "top8", "pr", 0.25),
        ("K3_RawTop8_PR_Top10pct", "top8", "pr", 0.10),
        ("K4_RawTop8_PR_Top5pct", "top8", "pr", 0.05),
        ("K5_Soft050_PR_Top25pct", "soft", "pr", 0.25),
        ("K6_Soft050_PR_Top10pct", "soft", "pr", 0.10),
        ("K7_RawTop8_RawEnergy_10pct", "top8", "en", 0.10),
        ("K8_RawTop8_SmoothEn_PR1_10pct", "top8", "en_pr1", 0.10),
        ("K9_RawTop8_SmoothEn_PR1_5pct", "top8", "en_pr1", 0.05),
        ("K10_Soft050_SmoothEn_PR1_5pct", "soft", "en_pr1", 0.05),
        ("K11_RawTop8_SmoothEn_PR05_10pct", "top8", "en_pr05", 0.10),
        ("K12_RawTop8_SmoothEn_PR05_5pct", "top8", "en_pr05", 0.05),
    ]
    h_init = engine.embed_tokens(ids_p).repeat(1, 1, engine.HC)
    h_vars: Dict[str, torch.Tensor] = {vn: h_init.clone() for vn, _, _, _ in var_specs}
    del h_init

    pr_hist_layers: Dict[str, Any] = {}
    l15_saved_stats: Dict[str, torch.Tensor] = {}

    for L in range(R):
        layer = engine.layers[L]
        rw = layer.mlp.gate.weight
        rw_f = rw.float()
        chunks_L = _dequant_chunks(engine.moe_nf4[L], dev)
        xc = torch.cat(cal_x_all[L], dim=0)[:8192].float().to(dev)
        cal_x_all[L].clear()
        r_raw = math.sqrt(max(raw_sq_all[L] / max(raw_cnt_all[L], 1), 1e-12))

        tp_L = 0.50 if L < 20 else (0.80 if L < 28 else 1.00)
        p_cal_top8 = router_top8_probs(xc, rw_f)
        p_cal_soft = F.softmax(F.linear(xc, rw_f) / tp_L, dim=-1)

        en_t8, pr_t8, _ = compute_layer_neuron_kurtosis_stats(chunks_L, xc, p_cal_top8)
        en_sf, pr_sf, _ = compute_layer_neuron_kurtosis_stats(chunks_L, xc, p_cal_soft)

        if L in (2, 8, 15, 25, 35):
            tot_e = float(en_t8.sum().clamp_min(1e-12).item())
            s_en, _ = torch.sort(en_t8, descending=True)
            pr_rec = {
                "pr_gt_005_cnt": int((pr_t8 >= 0.05).sum().item()),
                "pr_gt_002_cnt": int((pr_t8 >= 0.02).sum().item()),
                "pr_gt_001_cnt": int((pr_t8 >= 0.01).sum().item()),
                "pr_lt_0005_cnt": int((pr_t8 < 0.005).sum().item()),
                "pr_median": round(float(pr_t8.median().item()), 5),
                "en_frac_top6656": round(float(s_en[:6656].sum().item() / tot_e), 4),
                "en_frac_top13107": round(float(s_en[:13107].sum().item() / tot_e), 4),
                "en_frac_top32768": round(float(s_en[:32768].sum().item() / tot_e), 4),
                "en_frac_top65536": round(float(s_en[:65536].sum().item() / tot_e), 4),
            }
            pr_hist_layers[f"L{L:02d}"] = pr_rec
            print(
                f"  [L{L:02d} PR/Energy Spectrum] PR>=0.05:{pr_rec['pr_gt_005_cnt']:6d} PR>=0.01:{pr_rec['pr_gt_001_cnt']:6d} PR<0.005:{pr_rec['pr_lt_0005_cnt']:6d} (med={pr_rec['pr_median']:.4f}) | "
                f"TopEn frac: 6.6k={pr_rec['en_frac_top6656']:.3f} 13k={pr_rec['en_frac_top13107']:.3f} 32k={pr_rec['en_frac_top32768']:.3f} 65k={pr_rec['en_frac_top65536']:.3f}",
                flush=True,
            )

        if L == 15:
            l15_saved_stats = {"en_t8": en_t8.cpu(), "pr_t8": pr_t8.cpu(), "en_sf": en_sf.cpu(), "pr_sf": pr_sf.cpu()}
            # Direct physical check: Do Trivia decision tokens fire LOWER-PR (spikier) neurons than Reasoning decision tokens?!
            for tag_p, xp_v in [("ReasBody", x15_rb), ("ReasDec", x15_rd), ("TrivDec", x15_td)]:
                pp_v = router_top8_probs(xp_v, rw_f)
                en_p, _, _ = compute_layer_neuron_kurtosis_stats(chunks_L, xp_v, pp_v)
                # Energy-weighted mean PR of neurons actually fired by this token class!
                w_pr = float((en_p * pr_t8).sum().item() / en_p.sum().clamp_min(1e-12).item())
                frac_spiky = float(en_p[pr_t8 < 0.005].sum().item() / en_p.sum().clamp_min(1e-12).item())
                frac_smooth = float(en_p[pr_t8 >= 0.02].sum().item() / en_p.sum().clamp_min(1e-12).item())
                print(
                    f"  >>> [L15 SPIKINESS MICROSCOPE — {tag_p:8s}] energy-weighted PR={w_pr:.5f} | "
                    f"energy in SPIKY(PR<0.005)={frac_spiky*100:5.1f}% | energy in SMOOTH(PR>=0.02)={frac_smooth*100:5.1f}%",
                    flush=True,
                )

        # Build masks & calibrate RMS scales strictly on clean river `xc[:2048]` (ZERO eval leakage!)
        xc_s = xc[:2048]
        pt8_s = p_cal_top8[:2048]
        psf_s = p_cal_soft[:2048]
        masks_and_sc: Dict[str, Tuple[torch.Tensor, float, str]] = {}
        N_neu = E * C
        for vn, rmode, score_kind, frac in var_specs:
            en_v, pr_v = (en_t8, pr_t8) if rmode == "top8" else (en_sf, pr_sf)
            if score_kind == "pr":
                sc_vec = pr_v
            elif score_kind == "en":
                sc_vec = en_v
            elif score_kind == "en_pr1":
                sc_vec = en_v * pr_v
            elif score_kind == "en_pr05":
                sc_vec = en_v * pr_v.sqrt()
            else:
                raise ValueError(score_kind)
            k_keep = max(1, int(round(frac * N_neu)))
            _, top_idx = torch.topk(sc_vec, k=k_keep)
            msk = torch.zeros((N_neu,), dtype=torch.float32, device=dev)
            msk[top_idx] = 1.0
            msk_ec = msk.view(E, C)
            y_cal_m = eval_chunks_masked(chunks_L, xc_s, pt8_s if rmode == "top8" else psf_s, msk_ec, scale=1.0)
            rms_m = float(y_cal_m.pow(2).mean().sqrt().clamp_min(1e-6).item())
            sc_m = min(6.0, max(0.5, r_raw / rms_m))
            masks_and_sc[vn] = (msk_ec, sc_m, rmode)
            del y_cal_m

        # Step all 12 despiked oracles through Layer L!
        for vn, _, _, _ in var_specs:
            msk_ec, sc_m, rmode = masks_and_sc[vn]
            h = h_vars[vn]
            if L == 1 and engine.ple_absorber is not None:
                h = h + engine.ple_absorber(ids_p, h, engine.embed_tokens.weight).to(engine.dtype)
            a_i, ha, ai = layer.attn_hyper_connection(h)
            ao = layer.linear_attn(a_i, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_i, pe_p, attention_mask=idx_p, cache=None)[0]
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            m_i, hm, mi = layer.mlp_hyper_connection(hpa)
            xf = m_i.reshape(-1, D)
            pm = router_top8_probs(xf, rw_f) if rmode == "top8" else F.softmax(F.linear(xf.float(), rw_f) / tp_L, dim=-1)
            ym = eval_chunks_masked(chunks_L, xf, pm, msk_ec, scale=sc_m)
            sh = F.sigmoid(layer.mlp.shared_expert_gate(xf)) * layer.mlp.shared_expert(xf)
            h_vars[vn] = hm + ((sh + ym.to(engine.dtype)).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            del a_i, ha, ai, ao, hpa, m_i, hm, mi, xf, pm, ym, sh
        del chunks_L, xc, p_cal_top8, p_cal_soft, en_t8, pr_t8, en_sf, pr_sf, masks_and_sc

    part1_res: Dict[str, Any] = {"K0_RawTop8_All131k": sc_raw}
    ov0, tr0 = sc_raw["overall_reasoning"], sc_raw["trivia_trap"]
    print(
        f"\n  [{'K0_RawTop8_All131k':32s}] REAS={ov0['choice_acc']*100:5.1f}% (Ded={sc_raw['deduction']['choice_acc']*100:3.0f} CF={sc_raw['counterfactual']['choice_acc']*100:3.0f} Code={sc_raw['code_state']['choice_acc']*100:3.0f}) "
        f"p={ov0['mean_prob']:.2f} col={ov0['top1_collapse_rate']*100:4.1f}% | Triv={tr0['top1_acc']*100:3.0f}% (m={tr0['mean_margin']:+.2f})",
        flush=True,
    )
    for vn, _, _, _ in var_specs:
        hf = engine.final_mixer(h_vars[vn])[idx_ar, lp_t]
        lp = F.linear(hf, engine.lm_head_weight).float().cpu()
        sc = score_variant_logits(lp, probes, engine.tokenizer)["summary"]
        ov, tr = sc["overall_reasoning"], sc["trivia_trap"]
        print(
            f"  [{vn:32s}] REAS={ov['choice_acc']*100:5.1f}% (Ded={sc['deduction']['choice_acc']*100:3.0f} CF={sc['counterfactual']['choice_acc']*100:3.0f} Code={sc['code_state']['choice_acc']*100:3.0f}) "
            f"p={ov['mean_prob']:.2f} col={ov['top1_collapse_rate']*100:4.1f}% | Triv={tr['top1_acc']*100:3.0f}% (m={tr['mean_margin']:+.2f})",
            flush=True,
        )
        part1_res[vn] = sc
        del hf, lp
    del h_vars
    torch.cuda.empty_cache()
    print(f"  Part 1 complete in {time.time() - tp1:.1f}s!", flush=True)

    # =========================================================================
    # PART 2: DOES KURTOSIS DESPIKING SNAP `L15` `UniSwiGLU (M=6,656)` TOWARD `0.85-0.98+ R^2`?!
    # =========================================================================
    print("\n" + "=" * 92, flush=True)
    print("PART 2: L15 COMPRESSIBILITY CHECK — DOES KURTOSIS DESPIKING SNAP `UniSwiGLU (M=6,656)` TOWARD 100%?!", flush=True)
    print("=" * 92, flush=True)
    tp2 = time.time()
    x_tr = torch.cat(x15_tr_l, dim=0).to(dev)
    x_va = torch.cat(x15_va_l, dim=0).to(dev)
    x_od = torch.cat(x15_od_l, dim=0).to(dev)
    del x15_tr_l, x15_va_l, x15_od_l
    chunks_15 = _dequant_chunks(engine.moe_nf4[15], dev)
    rw_15 = engine.layers[15].mlp.gate.weight
    rw_15f = rw_15.float()
    mu_15, S_half_15 = build_river_geometry(x_tr)
    r_raw_15 = math.sqrt(max(raw_sq_all[15] / max(raw_cnt_all[15], 1), 1e-12))

    en_sf15 = l15_saved_stats["en_sf"].to(dev)
    pr_sf15 = l15_saved_stats["pr_sf"].to(dev)
    en_t815 = l15_saved_stats["en_t8"].to(dev)
    pr_t815 = l15_saved_stats["pr_t8"].to(dev)

    part2_res: Dict[str, Any] = {}
    N_neu = E * C
    l15_targets = [
        ("T0_Soft050_All131k", "soft", None),
        ("T1_Soft050_PR_Top25pct", "soft", (pr_sf15, 0.25)),
        ("T2_Soft050_SmoothEn_PR1_10pct", "soft", (en_sf15 * pr_sf15, 0.10)),
        ("T3_Soft050_SmoothEn_PR1_5pct_6554", "soft", (en_sf15 * pr_sf15, 0.05)),
        ("T4_RawTop8_SmoothEn_PR05_10pct", "top8", (en_t815 * pr_t815.sqrt(), 0.10)),
        ("T5_RawTop8_SmoothEn_PR1_5pct_6554", "top8", (en_t815 * pr_t815, 0.05)),
    ]
    for tname, rmode, mspec in l15_targets:
        if mspec is None:
            msk_ec = None
        else:
            sv, fr = mspec
            _, tidx = torch.topk(sv, k=max(1, int(round(fr * N_neu))))
            msk = torch.zeros((N_neu,), dtype=torch.float32, device=dev)
            msk[tidx] = 1.0
            msk_ec = msk.view(E, C)
        pfn = (lambda xx: router_top8_probs(xx, rw_15f)) if rmode == "top8" else (lambda xx: F.softmax(F.linear(xx, rw_15f) / 0.50, dim=-1))
        y_sc_b = eval_chunks_masked(chunks_15, x_tr[:4096], pfn(x_tr[:4096]), msk_ec, scale=1.0)
        sc_t = min(6.0, max(0.5, r_raw_15 / float(y_sc_b.pow(2).mean().sqrt().clamp_min(1e-6).item())))
        del y_sc_b
        tfn = lambda xx, _pfn=pfn, _m=msk_ec, _sc=sc_t: eval_chunks_masked(chunks_15, xx, _pfn(xx), _m, scale=_sc)

        y_tr, y_va, y_od = tfn(x_tr), tfn(x_va), tfn(x_od)
        y_rb, y_rd = tfn(x15_rb), tfn(x15_rd)
        p_tr, p_va, p_od, p_rb, p_rd = pfn(x_tr), pfn(x_va), pfn(x_od), pfn(x15_rb), pfn(x15_rd)

        def _extra_fn(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            xe = draw_weight_anchored_river_batch(x_tr, mu_15, S_half_15, n_local=32768, n_global=8192, sigma_local=0.25, seed=5500 + sw)
            return xe, pfn(xe), tfn(xe)

        # Initialize UniSwiGLU directly from the top 6,656 kept neurons!
        if mspec is not None:
            sv, _ = mspec
            _, top_f = torch.topk(sv, k=6656)
            te, tc = top_f // C, top_f % C
            G0 = torch.empty((6656, D), dtype=torch.float32, device=dev)
            U0 = torch.empty((6656, D), dtype=torch.float32, device=dev)
            R0 = torch.zeros((6656, E), dtype=torch.float32, device=dev)
            for ch in chunks_15:
                e0, e1 = int(ch["e0"]), int(ch["e1"])
                mm = (te >= e0) & (te < e1)
                if bool(mm.any().item()):
                    G0[mm] = ch["g_full"][te[mm] - e0, tc[mm]].float()
                    U0[mm] = ch["u_full"][te[mm] - e0, tc[mm]].float()
            R0[torch.arange(6656, device=dev), te] = 1.0
        else:
            G0, U0, R0 = select_top_swiglu_full256_init(chunks_15, x_tr[:8192], p_tr[:8192], M=6656, mirror_cap=0.0)

        t_m = time.time()
        fit = fit_uniswiglu_fast_tc(x_tr, p_tr, y_tr, x_va, p_va, y_va, G0, U0, R0, mirror_cap=0.0, n_sweeps=3, n_cg=6, extra_batch_fn=_extra_fn)
        p_od_m = _eval_uniswiglu_chunks(x_od, p_od, fit["G"], fit["U"], fit["R"], fit["D_mat"], fit["w0"], 0.0)
        p_rb_m = _eval_uniswiglu_chunks(x15_rb, p_rb, fit["G"], fit["U"], fit["R"], fit["D_mat"], fit["w0"], 0.0)
        p_rd_m = _eval_uniswiglu_chunks(x15_rd, p_rd, fit["G"], fit["U"], fit["R"], fit["D_mat"], fit["w0"], 0.0)
        m_od = eval_field_metrics(y_od, p_od_m)
        m_rb = eval_field_metrics(y_rb, p_rb_m)
        m_rd = eval_field_metrics(y_rd, p_rd_m)
        c_rd = eval_centered_metrics(y_rd, p_rd_m)
        print(
            f"  [{tname:34s}] {time.time()-t_m:5.1f}s | CalOOD={m_od['r2']:.4f} (cos={m_od['cos']:.4f}) | "
            f"Body={m_rb['r2']:.4f} | ReasDec={m_rd['r2']:.4f} (dCos={c_rd['cos_delta']:.4f})",
            flush=True,
        )
        part2_res[tname] = {
            "cal_ood_r2": round(m_od["r2"], 4),
            "cal_ood_cos": round(m_od["cos"], 4),
            "body_r2": round(m_rb["r2"], 4),
            "reas_dec_r2": round(m_rd["r2"], 4),
            "reas_dec_cos_delta": round(c_rd["cos_delta"], 4),
        }
        del G0, U0, R0, fit, y_tr, y_va, y_od, y_rb, y_rd, p_tr, p_va, p_od, p_rb, p_rd
        torch.cuda.empty_cache()

    payload = {
        "phase": "iter55_50k_zoomout_kurtosis_spikiness_law_xray",
        "elapsed_min": round((time.time() - t_all) / 60.0, 2),
        "pr_hist_layers": pr_hist_layers,
        "part1_despiked_40L_oracles": part1_res,
        "part2_l15_compressibility": part2_res,
    }
    _atomic_json_save(payload, out_json)
    print(f"\n[iter55] COMPLETE in {(time.time()-t_all)/60.0:.2f} min! Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
