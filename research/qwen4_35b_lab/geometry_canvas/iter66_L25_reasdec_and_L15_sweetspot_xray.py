#!/usr/bin/env python3
"""Iteration 66 (~3.5 min on A100):
SOLVING `L25` (`ReasDec=0.22 -> 0.85+?`) & `L15` (`T=0.50/0.65/0.85` x `beta=0/2/4` x Chat-Turn River Stream)!

Why Iteration 65b just pinpointed BOTH remaining Pillar-2 mysteries:
  1. Pillar-1 `C3_M085_B125_M128` (`zo63 L00-05` + `L06-19 T=0.85` + `L20-39 T=1.25 Mir=1.28`) PASSED ALL 4 LIVE CHECKS:
     Seating (`Ciro=1, Bram=2, Aria=3`, `rep4=0.00`), Nerva_Cut (`drifts upward`, `rep4=0.00`), Python (`items[:-1]`, `rep4=0.00`),
     AND Mongolia (`0%` trivia!) with `REAS=72.2% (Ded=83%), Triv=12% (m=-1.70)`!
  2. YET in Iter 65b Part 2:
     - `L25` (`T=1.25 Mir=1.28, M=1536, beta=4.0`) hit `CalOOD=0.505, Body=0.521`, **BUT `ReasDec=0.2238 (dCos=0.3267)`!**
     - `L15` (`M=8192`) had `T=0.50` beating `T=0.85` by `+0.130` on `ReasDec` (`0.796` vs `0.666`), while `zo_iter63`
       only crashed on `L15` (`fn_va=0.46, rms=0.58`) because `closed_loop` (`x_rcm -> y_ora(x_ora)`) contradicted drifted `in_cos=0.79`!

Hypotheses tested cleanly in ~3.5 min (ZERO eval data, 100% `public_clean_river_v1.pt`!):
  - **H1 (`L25 ReasDec=0.22` root cause):** Is `L25 ReasDec=0.22` caused by (a) `sobolev beta=4.0` hurting late layers,
    (b) `M=1536` vs `2560` vs `4096`, (c) `0.5%` chat-turn-boundary (`<|im_start|>assistant\n...`) starvation in `public_clean_river_v1.pt`,
    or (d) `T=1.25` vs `T=0.75/1.00`?
  - **H2 (`L15` sweet spot):** Compare `T in {0.50, 0.65, 0.85}` x `beta in {0.0, 2.0, 4.0}` x Public Chat-Turn Stream (`n_turn=6144`
    local jitter around `public_clean_river`'s own generic assistant-start boundary tokens — ZERO eval prompts!) at `M=7,936`!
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

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
MAC_DIR = LAB_DIR / "local_mac_lab"
BOUNDARY_DIR = THIS_DIR / "boundary"
for _p in (str(THIS_DIR), str(MAC_DIR), str(BOUNDARY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from frontier_smooth_oracle_xray import _dequant_chunks, eval_chunks_mode  # noqa: E402
from iter33_contextual_sobolev_and_lexical_split_xray import (  # noqa: E402
    GroupCenterOp,
    eval_centered_metrics,
    fit_uniswiglu_sobolev,
)
from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from public_clean_river_and_full256_router_xray import (  # noqa: E402
    PUBLIC_RIVER_CACHE,
    build_or_load_public_clean_river,
    select_top_swiglu_full256_init,
)
from pure_weight_space_and_zero_text_xray import fit_uniswiglu_fast_tc  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes  # noqa: E402
from smooth_core_frontier_xray import eval_field_metrics  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from weight_anchored_uniswiglu_and_block_router_xray import (  # noqa: E402
    _eval_uniswiglu_chunks,
    build_river_geometry,
    draw_weight_anchored_river_batch,
)


def find_public_assistant_turn_mask(ids_2d: torch.Tensor, am_2d: torch.Tensor, tokenizer: Any, window_after: int = 4) -> Tuple[torch.Tensor, List[int]]:
    """Locate generic Qwen4 `<|im_start|>assistant\\n...` turn-start boundary tokens strictly inside public river sequences!"""
    # Exact token suffix emitted by `format_qwen4_chat(tokenizer, [{"role": "user", "content": "X"}])` after user content:
    s_u = tokenizer.encode(format_qwen4_chat(tokenizer, [{"role": "user", "content": "hello"}]), add_special_tokens=False)
    # Find `<|im_start|>` of the assistant turn (the LAST `<|im_start|>` in `s_u`)
    im_start = tokenizer.convert_tokens_to_ids("<|im_start|>")
    pos_asst = max((i for i, t in enumerate(s_u) if t == im_start), default=max(0, len(s_u) - 3))
    pat = s_u[pos_asst:]  # e.g. [<|im_start|>, 'assistant', '\n', ...] ending right at the decision token!
    plen = len(pat)
    B, T = int(ids_2d.shape[0]), int(ids_2d.shape[1])
    mask = torch.zeros((B, T), dtype=torch.bool)
    if plen == 0:
        return mask, pat
    pat_t = torch.tensor(pat, dtype=torch.long)
    for i in range(B):
        sl = int(am_2d[i].sum().item())
        row = ids_2d[i, :sl]
        for j in range(4, sl - plen + 1):
            if torch.equal(row[j : j + plen], pat_t):
                # Mark the exact assistant-turn decision token (`j + plen - 1`) + first `window_after` reply tokens!
                dec_pos = j + plen - 1
                mask[i, dec_pos : min(sl, dec_pos + 1 + window_after)] = True
    return mask, pat


def draw_turn_augmented_batch(
    x_tr: torch.Tensor,
    mu_L: torch.Tensor,
    S_half_L: torch.Tensor,
    x_turn: Optional[torch.Tensor],
    mu_turn: Optional[torch.Tensor],
    S_half_turn: Optional[torch.Tensor],
    n_local: int,
    n_global: int,
    n_turn: int,
    sigma_local: float,
    seed: int,
) -> torch.Tensor:
    parts = [draw_weight_anchored_river_batch(x_tr, mu_L, S_half_L, n_local=n_local, n_global=n_global, sigma_local=sigma_local, seed=seed)]
    if x_turn is not None and S_half_turn is not None and n_turn > 0 and int(x_turn.shape[0]) >= 8:
        parts.append(
            draw_weight_anchored_river_batch(
                x_turn, mu_turn, S_half_turn, n_local=n_turn, n_global=0, sigma_local=0.20, seed=seed + 77777
            )
        )
    return torch.cat(parts, dim=0)


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(66)
    x_tr = torch.randn(64, 16)
    mu, sh = build_river_geometry(x_tr)
    xt = torch.randn(16, 16)
    mut, sht = build_river_geometry(xt)
    xb = draw_turn_augmented_batch(x_tr, mu, sh, xt, mut, sht, n_local=32, n_global=8, n_turn=16, sigma_local=0.25, seed=1)
    assert xb.shape == (56, 16) and torch.isfinite(xb).all()
    print(f"[iter66 SMOKE PASS] turn-augmented river batch shape={tuple(xb.shape)}!", flush=True)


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
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "iter66_L25_reasdec_and_L15_sweetspot_xray.json"

    engine = Qwen4JSpaceEngine(cache_dir=Path(args.cache_dir))
    R, D, dev = engine.R, engine.D, engine.device
    pad_id = engine.tokenizer.pad_token_id if engine.tokenizer.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    probes = build_microscope_probes()
    p_seqs = [engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": p["prompt"]}]), add_special_tokens=False) for p in probes]
    Bp, Tp = len(p_seqs), max(len(s) for s in p_seqs)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    is_reas_body = torch.zeros((Bp, Tp), dtype=torch.bool)
    is_reas_dec = torch.zeros((Bp, Tp), dtype=torch.bool)
    is_triv_dec = torch.zeros((Bp, Tp), dtype=torch.bool)
    for i, (s, p) in enumerate(zip(p_seqs, probes)):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        if p["axis"] != "trivia_trap":
            if len(s) > 4:
                is_reas_body[i, 4 : len(s) - 1] = True
            is_reas_dec[i, len(s) - 1] = True
        else:
            is_triv_dec[i, len(s) - 1] = True

    river = build_or_load_public_clean_river(engine.tokenizer, cache_path=PUBLIC_RIVER_CACHE)
    ids_all, am_all = river["ids"], river["am"]
    B_rv, n_tr_d, n_va_d = int(ids_all.shape[0]), int(river["n_tr"]), int(river["n_va"])

    # Locate exact generic assistant-turn boundary tokens STRICTLY inside `public_clean_river_v1.pt`!
    turn_mask_0, pat = find_public_assistant_turn_mask(ids_all, am_all, engine.tokenizer, window_after=0)
    turn_mask_4, _ = find_public_assistant_turn_mask(ids_all, am_all, engine.tokenizer, window_after=4)
    print(
        f"[iter66] Public river assistant-turn suffix pat={pat} ({engine.tokenizer.decode(pat)!r}): "
        f"exact_dec_toks={int(turn_mask_0[:n_tr_d].sum())} (tr) / {int(turn_mask_0[n_tr_d:n_tr_d+n_va_d].sum())} (va) | "
        f"win4_toks={int(turn_mask_4[:n_tr_d].sum())} (tr)!",
        flush=True,
    )

    p2_layers = (15, 25)
    raw_sq = {L: 0.0 for L in p2_layers}
    raw_cnt = {L: 0 for L in p2_layers}
    x_tr_l: Dict[int, List[torch.Tensor]] = {L: [] for L in p2_layers}
    x_va_l: Dict[int, List[torch.Tensor]] = {L: [] for L in p2_layers}
    x_od_l: Dict[int, List[torch.Tensor]] = {L: [] for L in p2_layers}
    x_turn0_tr: Dict[int, List[torch.Tensor]] = {L: [] for L in p2_layers}
    x_turn4_tr: Dict[int, List[torch.Tensor]] = {L: [] for L in p2_layers}
    tid_tr_l, tid_va_l = [], []

    for i0 in range(0, B_rv, 16):
        i1 = min(i0 + 16, B_rv)
        ro = engine.forward_with_editor(ids_all[i0:i1].to(dev), attention_mask=am_all[i0:i1].to(dev), record_layers=list(p2_layers))
        for bi in range(i1 - i0):
            di = i0 + bi
            sl = int(am_all[di].sum().item())
            if sl <= 4:
                continue
            if di < n_tr_d:
                tid_tr_l.append(ids_all[di, 4:sl].cpu())
            elif di < n_tr_d + n_va_d:
                tid_va_l.append(ids_all[di, 4:sl].cpu())
            m0_row = turn_mask_0[di, 4:sl]
            m4_row = turn_mask_4[di, 4:sl]
            for L in p2_layers:
                xm = ro["m_in"][L][bi, 4:sl].float().cpu()
                if di < n_tr_d:
                    x_tr_l[L].append(xm)
                    if m0_row.any():
                        x_turn0_tr[L].append(xm[m0_row])
                    if m4_row.any():
                        x_turn4_tr[L].append(xm[m4_row])
                elif di < n_tr_d + n_va_d:
                    x_va_l[L].append(xm)
                else:
                    x_od_l[L].append(xm)
                if di < 48:
                    ym = ro["moe_out"][L][bi, 4:sl].float()
                    raw_sq[L] += float(ym.pow(2).sum().item())
                    raw_cnt[L] += int(ym.numel())
        del ro

    ro_p = engine.forward_with_editor(ids_p, attention_mask=am_p, record_layers=list(p2_layers))
    x_rb_p = {L: ro_p["m_in"][L][is_reas_body].float().to(dev) for L in p2_layers}
    x_rd_p = {L: ro_p["m_in"][L][is_reas_dec].float().to(dev) for L in p2_layers}
    x_td_p = {L: ro_p["m_in"][L][is_triv_dec].float().to(dev) for L in p2_layers}
    del ro_p
    gop_tr = GroupCenterOp(torch.cat(tid_tr_l, dim=0).to(dev))
    gop_va = GroupCenterOp(torch.cat(tid_va_l, dim=0).to(dev))
    print(f"[iter66] Collected L15 & L25 states in {time.time()-t0:.1f}s!", flush=True)

    # Specs: (name, temp, mirror_cap, M, beta, turn_mode, n_turn)
    #   turn_mode: "none", "dec0" (exact assistant-start token), "win4" (assistant-start + first 4 reply tokens)
    jobs: List[Tuple[int, List[Tuple[str, float, float, int, float, str, int]]]] = [
        (25, [
            ("D0_T125M128_M1536_b4", 1.25, 1.28, 1536, 4.0, "none", 0),
            ("D1_T125M128_M1536_b0", 1.25, 1.28, 1536, 0.0, "none", 0),
            ("D2_T125M128_M4096_b0", 1.25, 1.28, 4096, 0.0, "none", 0),
            ("D3_T125M128_M1536_b0_T4", 1.25, 1.28, 1536, 0.0, "win4", 8192),
            ("D4_T125M128_M1536_b0_T0", 1.25, 1.28, 1536, 0.0, "dec0", 8192),
            ("D5_T125M128_M2560_b0_T0", 1.25, 1.28, 2560, 0.0, "dec0", 8192),
            ("D6_T100NoC_M2560_b0_T0", 1.00, 0.00, 2560, 0.0, "dec0", 8192),
            ("D7_T050NoC_M2560_b0_T0", 0.50, 0.00, 2560, 0.0, "dec0", 8192),
            ("D8_T125M128_M2560_b0_T0_InitT", 1.25, 1.28, 2560, 0.0, "dec0_init", 8192),
        ]),
        (15, [
            ("E0_T050_M7936_b4", 0.50, 0.0, 7936, 4.0, "none", 0),
            ("E1_T050_M7936_b2", 0.50, 0.0, 7936, 2.0, "none", 0),
            ("E2_T050_M7936_b0", 0.50, 0.0, 7936, 0.0, "none", 0),
            ("E3_T050_M7936_b2_T0", 0.50, 0.0, 7936, 2.0, "dec0", 6144),
            ("E4_T065_M7936_b2_T0", 0.65, 0.0, 7936, 2.0, "dec0", 6144),
            ("E5_T085_M7936_b2_T0", 0.85, 0.0, 7936, 2.0, "dec0", 6144),
        ]),
    ]

    results: Dict[str, Any] = {}
    for L_cur, specs_L in jobs:
        print("\n" + "=" * 108, flush=True)
        print(f"L{L_cur:02d} SURGICAL DIAGNOSIS (3 sweeps, full256, 100% public_clean_river_v1.pt!)", flush=True)
        print("=" * 108, flush=True)
        x_tr = torch.cat(x_tr_l[L_cur], dim=0).to(dev)
        x_va = torch.cat(x_va_l[L_cur], dim=0).to(dev)
        x_od = torch.cat(x_od_l[L_cur], dim=0).to(dev)
        x_t0 = torch.cat(x_turn0_tr[L_cur], dim=0).to(dev) if x_turn0_tr[L_cur] else None
        x_t4 = torch.cat(x_turn4_tr[L_cur], dim=0).to(dev) if x_turn4_tr[L_cur] else None
        x_tr_l[L_cur].clear(); x_va_l[L_cur].clear(); x_od_l[L_cur].clear()
        x_rb, x_rd, x_td = x_rb_p[L_cur], x_rd_p[L_cur], x_td_p[L_cur]

        mu_L, S_half_L = build_river_geometry(x_tr)
        mu_t0, S_t0 = build_river_geometry(x_t0) if (x_t0 is not None and int(x_t0.shape[0]) >= 8) else (None, None)
        mu_t4, S_t4 = build_river_geometry(x_t4) if (x_t4 is not None and int(x_t4.shape[0]) >= 8) else (None, None)

        ch_L = _dequant_chunks(engine.moe_nf4[L_cur], dev)
        rw_L = engine.layers[L_cur].mlp.gate.weight
        rw_f = rw_L.float()
        r_raw = math.sqrt(max(raw_sq[L_cur] / max(raw_cnt[L_cur], 1), 1e-12))

        # Also inspect norm & cosine geometry of `x_rd` vs `x_tr` vs `x_t0`!
        norm_tr = float(x_tr.norm(dim=-1).mean().item())
        norm_rd = float(x_rd.norm(dim=-1).mean().item())
        norm_t0 = float(x_t0.norm(dim=-1).mean().item()) if x_t0 is not None else 0.0
        cos_rd_tr = float(F.cosine_similarity(x_rd.mean(0, keepdim=True), x_tr.mean(0, keepdim=True)).item())
        cos_rd_t0 = float(F.cosine_similarity(x_rd.mean(0, keepdim=True), x_t0.mean(0, keepdim=True)).item()) if x_t0 is not None else 0.0
        print(
            f"  [Geom L{L_cur:02d}] norm(x_tr)={norm_tr:.2f} norm(x_t0)={norm_t0:.2f} norm(x_rd)={norm_rd:.2f} | "
            f"cos(mean_rd, mean_tr)={cos_rd_tr:.4f} vs cos(mean_rd, mean_t0)={cos_rd_t0:.4f}!",
            flush=True,
        )

        sc_map: Dict[Tuple[float, float], float] = {}
        for _, tp_L, mc_L, _, _, _, _ in specs_L:
            if (tp_L, mc_L) not in sc_map:
                mc_opt = None if mc_L <= 0.0 else mc_L
                ys = eval_chunks_mode(ch_L, x_tr[:4096], rw_L, "soft", tp_L, mc_opt, 1.0)
                sc_map[(tp_L, mc_L)] = min(10.0, max(0.5, r_raw / float(ys.pow(2).mean().sqrt().clamp_min(1e-6).item())))
                del ys

        l_res: Dict[str, Any] = {
            "geom": {
                "norm_tr": round(norm_tr, 3), "norm_t0": round(norm_t0, 3), "norm_rd": round(norm_rd, 3),
                "cos_rd_tr": round(cos_rd_tr, 4), "cos_rd_t0": round(cos_rd_t0, 4),
            }
        }
        for nm, tp_L, mc_L, M_L, beta_L, tmode, n_turn in specs_L:
            t_c = time.time()
            sc_L = sc_map[(tp_L, mc_L)]
            mc_opt = None if mc_L <= 0.0 else mc_L
            pfn = lambda xx, _tp=tp_L: F.softmax(F.linear(xx, rw_f) / _tp, dim=-1)
            tfn = lambda xx, _tp=tp_L, _mc=mc_opt, _sc=sc_L: eval_chunks_mode(ch_L, xx, rw_L, "soft", _tp, _mc, _sc)

            y_tr, y_va, y_od = tfn(x_tr), tfn(x_va), tfn(x_od)
            y_rb, y_rd, y_td = tfn(x_rb), tfn(x_rd), tfn(x_td)
            p_tr, p_va, p_od, p_rb, p_rd, p_td = pfn(x_tr), pfn(x_va), pfn(x_od), pfn(x_rb), pfn(x_rd), pfn(x_td)
            inv_rms = 1.0 / float(p_tr.pow(2).mean().sqrt().clamp_min(1e-6).item())
            pr_tr, pr_va, pr_od = p_tr * inv_rms, p_va * inv_rms, p_od * inv_rms
            pr_rb, pr_rd, pr_td = p_rb * inv_rms, p_rd * inv_rms, p_td * inv_rms

            if tmode == "dec0_init" and x_t0 is not None:
                x_init = torch.cat([x_tr[:3584], x_t0[:512]], dim=0)
                p_init = pfn(x_init)
            else:
                x_init, p_init = x_tr[:4096], p_tr[:4096]
            G0, U0, R0 = select_top_swiglu_full256_init(ch_L, x_init, p_init, M=M_L, mirror_cap=mc_L)
            R0 = R0 * (1.0 / inv_rms)

            xt_use, mut_use, sht_use = (None, None, None)
            if tmode in ("dec0", "dec0_init"):
                xt_use, mut_use, sht_use = x_t0, mu_t0, S_t0
            elif tmode == "win4":
                xt_use, mut_use, sht_use = x_t4, mu_t4, S_t4

            if beta_L > 0.0:
                def _extra_sob(sw: int, _pfn=pfn, _tfn=tfn, _ir=inv_rms, _xt=xt_use, _mt=mut_use, _st=sht_use, _nt=n_turn):
                    xe = draw_turn_augmented_batch(x_tr, mu_L, S_half_L, _xt, _mt, _st, n_local=24576, n_global=8192, n_turn=_nt, sigma_local=0.25, seed=6600 + L_cur * 100 + sw)
                    return xe, _pfn(xe) * _ir, _tfn(xe), GroupCenterOp(torch.arange(int(xe.shape[0]), device=dev))

                fit = fit_uniswiglu_sobolev(
                    x_tr, pr_tr, y_tr, gop_tr, x_va, pr_va, y_va, gop_va, G0, U0, R0,
                    beta=beta_L, mirror_cap=mc_L, n_sweeps=3, n_cg=6, lam_rel=1.5e-2,
                    extra_batch_fn=_extra_sob, chunk_n=8192,
                )
            else:
                def _extra_std(sw: int, _pfn=pfn, _tfn=tfn, _ir=inv_rms, _xt=xt_use, _mt=mut_use, _st=sht_use, _nt=n_turn):
                    xe = draw_turn_augmented_batch(x_tr, mu_L, S_half_L, _xt, _mt, _st, n_local=24576, n_global=8192, n_turn=_nt, sigma_local=0.25, seed=6600 + L_cur * 100 + sw)
                    return xe, _pfn(xe) * _ir, _tfn(xe)

                fit = fit_uniswiglu_fast_tc(
                    x_tr, pr_tr, y_tr, x_va, pr_va, y_va, G0, U0, R0,
                    mirror_cap=mc_L, n_sweeps=3, n_cg=6, lam_rel=1.5e-2,
                    extra_batch_fn=_extra_std, chunk_n=8192,
                )

            w0, Gm, Um, Rm, Dm = fit["w0"], fit["G"], fit["U"], fit["R"], fit["D_mat"]
            po = _eval_uniswiglu_chunks(x_od, pr_od, Gm, Um, Rm, Dm, w0, mirror_cap=mc_L)
            prb = _eval_uniswiglu_chunks(x_rb, pr_rb, Gm, Um, Rm, Dm, w0, mirror_cap=mc_L)
            prd = _eval_uniswiglu_chunks(x_rd, pr_rd, Gm, Um, Rm, Dm, w0, mirror_cap=mc_L)
            ptd = _eval_uniswiglu_chunks(x_td, pr_td, Gm, Um, Rm, Dm, w0, mirror_cap=mc_L)

            mo = eval_field_metrics(y_od, po)
            mb = eval_field_metrics(y_rb, prb)
            mr = eval_field_metrics(y_rd, prd)
            cr = eval_centered_metrics(y_rd, prd)
            mt = eval_field_metrics(y_td, ptd)
            print(
                f"  [{nm:29s} ({time.time()-t_c:4.1f}s)] CalOOD={mo['r2']:.4f} (rms={mo['rms_ratio']:.3f}) | "
                f"Body={mb['r2']:.4f} | ReasDec={mr['r2']:.4f} (dCos={cr['cos_delta']:.4f}) | TrivDec={mt['r2']:.4f}",
                flush=True,
            )
            l_res[nm] = {
                "cal_ood_r2": round(mo["r2"], 4), "rms_ratio": round(mo["rms_ratio"], 3),
                "body_r2": round(mb["r2"], 4), "reas_dec_r2": round(mr["r2"], 4),
                "reas_dec_dcos": round(cr["cos_delta"], 4), "triv_dec_r2": round(mt["r2"], 4),
            }
            del fit, w0, Gm, Um, Rm, Dm, G0, U0, R0, po, prb, prd, ptd
            del y_tr, y_va, y_od, y_rb, y_rd, y_td, p_tr, p_va, p_od, p_rb, p_rd, p_td, pr_tr, pr_va, pr_od, pr_rb, pr_rd, pr_td
            torch.cuda.empty_cache()
        del ch_L, x_tr, x_va, x_od, x_t0, x_t4, mu_L, S_half_L
        results[f"L{L_cur:02d}"] = l_res

    payload = {
        "phase": "iter66_L25_reasdec_and_L15_sweetspot_xray",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "pat_ids": pat,
        "results": results,
    }
    _atomic_json_save(payload, out_json)
    print(f"\n[iter66] COMPLETE in {(time.time() - t0)/60.0:.2f} min! Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
