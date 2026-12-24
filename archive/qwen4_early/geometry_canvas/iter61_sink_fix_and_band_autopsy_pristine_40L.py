#!/usr/bin/env python3
"""Iteration 61 (~6 min on A100):
THE SINK-SPIKE HIJACK FIX + ITER 60 BAND AUTOPSY + SCALE-INVARIANT & `sh_down` PRISTINE 40L `< 2.95B` TEST!

Why Iteration 60 Part 2 crashed `L15 P1_od` from `0.5843 -> 0.4800` (`rms=0.61`, `Ded=0%`) despite Part 1 hitting `ReasDec=0.9674`:
  - `keep_sink_stride = 16` injected ~64 gigantic `pos < 4` attention-sink spikes (`100x-500x` norm = `10,000x-250,000x`
    squared energy!) into UNWEIGHTED `solve_ridge_eigen_cv` (`W_0`) and `Delta_D` (and into `va_v` CV!), hijacking `90%+`
    of `W_0` & shrinking normal-token MLP outputs to `rms=0.61`!

PART 1 (~40s) — Exact Band Autopsy of Iter 60's Saved Checkpoint (`P3`, `2.95B`):
  - Isolates `Full40` vs `Front20` vs `Back20` vs `L00-09` vs `L10-19` to pinpoint the exact layer band of `Ded=0%`.

PART 2 (~4.5 min) — Clean 4-Way `< 2.95B` Pristine `CtxSobolev + OpenLoopDD` 40L Ablation (`0` of 256 rooms, `0` SGD, `o_proj=OFF`!):
  - `F1_Pos4_OpenLoop_PureD0_W0`: Strict `pos >= 4` (`0` sink hijack!), Pristine `D_0` + `W_0` (`rms_power=0.35, max=1.12`)
  - `F2_Pos4_OpenLoop_OpenLoopDD_W0`: Strict `pos >= 4` (`0` sink hijack!), `CtxSobolev + OpenLoop Anchored Delta_D + W_0`
  - `F3_ScaleInv_AllPos_OpenLoopDD_W0`: ALL positions (`pos >= 0`, sinks included!) with **exact scale-invariant weighting**
    `w_i = min(1, median_norm / ||x_i||)` so sink tokens get `1x` vote (never `10,000x` hijack!) and remain calibrated!
  - `F4_Pos4_Rollout_ShDown_SD_W0`: Strict `pos >= 4` + `CtxSobolev + OpenLoopDD` + **In-Loop `shared_expert.down_proj`
    co-adaptation (`o_proj = OFF`!!)** + **Sigma-Delta (`gamma = 0.35`)** + **`L20` branch re-anchor** (`0.000B` extra params!)
  Evaluates all 4 on 26-probe microscope (`det=0.0`, `no_dc=0.0`, `mult=1.00` FIXED!) + Live 4-Room Multi-Turn Socratic
  on the top 2 winners + automatic Strictly Sealed Blind Verification if clean!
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
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
MAC_DIR = LAB_DIR / "local_mac_lab"
BOUNDARY_DIR = THIS_DIR / "boundary"
for _p in (str(THIS_DIR), str(MAC_DIR), str(BOUNDARY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fast_socratic_gpu_eval import run_full_4room_socratic_gpu  # noqa: E402
from frontier_smooth_oracle_xray import _dequant_chunks, eval_chunks_mode  # noqa: E402
from iter33_contextual_sobolev_and_lexical_split_xray import GroupCenterOp  # noqa: E402
from iter41_backbone_svd_and_m7_sobolev_xray import (  # noqa: E402
    factorize_weighted_from_input_cov,
    factorize_weighted_from_output_cov,
    sqrt_psd_fp64,
)
from iter58_loop_cure_and_exactprune_40L import fit_anchored_exact_prune_layer  # noqa: E402
from iter60_50k_zoomout_pristine_topm_w0_xray import (  # noqa: E402
    PristineTopMCoreOp,
    eval_pristine_chunked,
    gather_pristine_neurons,
    score_all_neurons_4laws,
)
from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from public_clean_river_and_full256_router_xray import (  # noqa: E402
    PUBLIC_RIVER_CACHE,
    build_or_load_public_clean_river,
)
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from sealed_unseen_socratic_eval import run_sealed_blind_socratic_gpu  # noqa: E402
from smooth_core_frontier_xray import eval_field_metrics, solve_ridge_eigen_cv  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from whole_system_coadapt_foundry import solve_joint_backbone_coadapt_ridge  # noqa: E402


@torch.no_grad()
def scale_inv_weights(x: torch.Tensor, power: float = 1.0) -> torch.Tensor:
    """Exact norm-clipped scale-invariant row weights `w_i = min(1, med / ||x_i||)^power` so sink spikes get `1x` vote!"""
    xn = x.float().norm(dim=-1).clamp_min(1e-6)
    med = float(xn.median().item())
    return torch.clamp(med / xn, max=1.0).pow(float(power)).unsqueeze(1)


@torch.no_grad()
def solve_weighted_ridge_cv(
    x_tr: torch.Tensor, y_tr: torch.Tensor, w_tr: torch.Tensor,
    x_va: torch.Tensor, y_va: torch.Tensor, w_va: torch.Tensor,
) -> torch.Tensor:
    """Exact scale-invariant weighted ridge `min || diag(w) (X W^T - Y) ||_F^2` via `solve_ridge_eigen_cv`."""
    w0, _ = solve_ridge_eigen_cv(x_tr * w_tr, y_tr * w_tr, x_va * w_va, y_va * w_va)
    return w0


def load_iter60_pristine_ckpt(path: Path, R: int = 40) -> Tuple[List[PristineTopMCoreOp], Dict[str, torch.Tensor]]:
    sd = load_safetensors(str(path))
    ops: List[PristineTopMCoreOp] = []
    bb_sd = {k: v for k, v in sd.items() if ".bb_" in k}
    for L in range(R):
        pfx = f"L{L:02d}."
        ops.append(
            PristineTopMCoreOp(
                w0=sd[pfx + "pr_w0"],
                g_mat=sd[pfx + "pr_g_mat"],
                u_mat=sd[pfx + "pr_u_mat"],
                d_mat=sd[pfx + "pr_d_mat"],
                e_idx=sd[pfx + "pr_e_idx"].to(torch.long),
                chart_temp=float(sd[pfx + "pr_chart_temp"].item()),
                mirror_cap=float(sd[pfx + "pr_mirror_cap"].item()),
                out_scale=float(sd[pfx + "pr_out_scale"].item()),
                use_top8=False,
            )
        )
    return ops, bb_sd


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(61)
    N, D = 400, 16
    x = torch.randn(N, D)
    W_true = torch.randn(D, D) * 0.3
    y = F.linear(x, W_true)
    # Inject 4 massive 500x corrupted sink spikes into train!
    x[:4] *= 500.0
    y[:4] = torch.randn(4, D) * 500.0
    w_unw, _ = solve_ridge_eigen_cv(x[:320], y[:320], x[320:], y[320:])
    r2_unw = eval_field_metrics(y[320:], F.linear(x[320:], w_unw))["r2"]
    wt = scale_inv_weights(x[:320], 1.0)
    wv = scale_inv_weights(x[320:], 1.0)
    w_si = solve_weighted_ridge_cv(x[:320], y[:320], wt, x[320:], y[320:], wv)
    r2_si = eval_field_metrics(y[320:], F.linear(x[320:], w_si))["r2"]
    assert r2_si > 0.99 and r2_si > r2_unw + 0.5, f"ScaleInv smoke failed: r2_unw={r2_unw} r2_si={r2_si}"
    print(f"[iter61 SMOKE PASS] Unweighted sink-hijacked r2={r2_unw:.4f} -> ScaleInv r2={r2_si:.5f}!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="/content/out/smooth_core")
    ap.add_argument("--ckpt60", type=str, default="/content/out/smooth_core/rcm_iter60_P3_Rollout_CtxSob_OpenLoopDD_CLW0_2.95B_40L.safetensors")
    ap.add_argument("--n_river", type=int, default=420, help="Clean river sequences (~58k tokens)")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "iter61_sink_fix_and_band_autopsy_pristine_40L.json"

    engine = Qwen4JSpaceEngine(cache_dir=Path(args.cache_dir))
    R, D, dev = engine.R, engine.D, engine.device
    pad_id = engine.tokenizer.pad_token_id if engine.tokenizer.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    probes = build_microscope_probes()
    p_seqs = [engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": p["prompt"]}]), add_special_tokens=False) for p in probes]
    Bp, Tp = len(p_seqs), max(len(s) for s in p_seqs)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    last_pos: List[int] = []
    for i, s in enumerate(p_seqs):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        last_pos.append(len(s) - 1)
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    idx_ar = torch.arange(Bp, device=dev)
    lp_t = torch.tensor(last_pos, dtype=torch.long, device=dev)

    river = build_or_load_public_clean_river(engine.tokenizer, cache_path=PUBLIC_RIVER_CACHE)
    ids_all, am_all = river["ids"], river["am"]
    B_rv = int(ids_all.shape[0])
    T_max = int(ids_all.shape[1])

    # Apply lossless HCOnly 0.995 ONCE cleanly (same for Part 1 & Part 2!)
    cov_ahc_down = [torch.zeros((256, 256), dtype=torch.float64, device=dev) for _ in range(R)]
    cov_ahc_up = [torch.zeros((256, 256), dtype=torch.float64, device=dev) for _ in range(R)]
    cov_mhc_down = [torch.zeros((256, 256), dtype=torch.float64, device=dev) for _ in range(R)]
    cov_mhc_up = [torch.zeros((256, 256), dtype=torch.float64, device=dev) for _ in range(R)]
    cur_m: List[Any] = [None]
    n_tok_hc = 0
    hks = []

    def _mk_ih(lst, li):
        def _h(_m, inp, _o):
            mm = cur_m[0]
            if mm is not None:
                x = inp[0].reshape(-1, int(inp[0].shape[-1]))[mm].double()
                lst[li].addmm_(x.T, x)
        return _h

    def _mk_oh(lst, li):
        def _h(_m, _i, out):
            mm = cur_m[0]
            if mm is not None:
                y = out.reshape(-1, int(out.shape[-1]))[mm].double()
                lst[li].addmm_(y.T, y)
        return _h

    for L in range(R):
        lay = engine.layers[L]
        hks.append(lay.attn_hyper_connection.input_mix_weight_down.register_forward_hook(_mk_oh(cov_ahc_down, L)))
        hks.append(lay.attn_hyper_connection.input_mix_weight_up.register_forward_hook(_mk_ih(cov_ahc_up, L)))
        hks.append(lay.mlp_hyper_connection.input_mix_weight_down.register_forward_hook(_mk_oh(cov_mhc_down, L)))
        hks.append(lay.mlp_hyper_connection.input_mix_weight_up.register_forward_hook(_mk_ih(cov_mhc_up, L)))

    raw_sq40 = [0.0] * R
    raw_cnt40 = [0] * R
    cal_x40: List[List[torch.Tensor]] = [[] for _ in range(R)]
    for i0 in range(0, 96, 16):
        i1 = min(i0 + 16, 96)
        bi, ba = ids_all[i0:i1].to(dev), am_all[i0:i1].to(dev)
        cur_m[0] = (ba > 0).reshape(-1)
        n_tok_hc += int(cur_m[0].sum().item())
        ro = engine.forward_with_editor(bi, attention_mask=ba, record_layers=list(range(R)))
        cur_m[0] = None
        bm = ba.clone()
        bm[:, :4] = 0
        bm_b = bm.bool().cpu()
        for L in range(R):
            ym = ro["moe_out"][L][bm_b].float()
            raw_sq40[L] += float(ym.pow(2).sum().item())
            raw_cnt40[L] += int(ym.numel())
            cal_x40[L].append(ro["m_in"][L][bm_b].to(torch.bfloat16).cpu())
        del ro
    for hk in hks:
        hk.remove()
    inv_nh = 1.0 / float(max(n_tok_hc, 1))
    bb_export_sd: Dict[str, torch.Tensor] = {}
    bb_saved = 0
    for L in range(R):
        lay = engine.layers[L]
        for nm, mod, kind, cv in [
            ("ahc_down", lay.attn_hyper_connection.input_mix_weight_down, "out", cov_ahc_down[L] * inv_nh),
            ("ahc_up", lay.attn_hyper_connection.input_mix_weight_up, "in", sqrt_psd_fp64(cov_ahc_up[L] * inv_nh)),
            ("mhc_down", lay.mlp_hyper_connection.input_mix_weight_down, "out", cov_mhc_down[L] * inv_nh),
            ("mhc_up", lay.mlp_hyper_connection.input_mix_weight_up, "in", sqrt_psd_fp64(cov_mhc_up[L] * inv_nh)),
        ]:
            Bf, Af, st = factorize_weighted_from_input_cov(mod.weight.data, cv, 0.995) if kind == "in" else factorize_weighted_from_output_cov(mod.weight.data, cv, 0.995)
            if Bf is not None and Af is not None:
                mod.weight.data.copy_((Bf @ Af).to(dev, dtype=engine.dtype))
                bb_export_sd[f"L{L:02d}.bb_{nm}_B"] = Bf.to(torch.bfloat16).cpu().contiguous()
                bb_export_sd[f"L{L:02d}.bb_{nm}_A"] = Af.to(torch.bfloat16).cpu().contiguous()
            bb_saved += int(st["raw_p"] - st["kept_p"])
    del cov_ahc_down, cov_ahc_up, cov_mhc_down, cov_mhc_up
    bb_B = (1_787_200_000 - bb_saved) / 1e9

    t_sched = [(0.50, 0.0) if L <= 19 else (1.25, 1.28) for L in range(R)]
    scs40 = []
    for L in range(R):
        tp_L, mc_L = t_sched[L]
        mc_opt = None if mc_L <= 0.0 else mc_L
        xc = torch.cat(cal_x40[L], dim=0)[:4096].float().to(dev)
        cal_x40[L].clear()
        r_raw = math.sqrt(max(raw_sq40[L] / max(raw_cnt40[L], 1), 1e-12))
        ch_L = _dequant_chunks(engine.moe_nf4[L], dev)
        ys = eval_chunks_mode(ch_L, xc, engine.layers[L].mlp.gate.weight, "soft", tp_L, mc_opt, 1.0)
        scs40.append(min(10.0, max(0.5, r_raw / float(ys.pow(2).mean().sqrt().clamp_min(1e-6).item()))))
        del ch_L, xc, ys
    del cal_x40
    torch.cuda.empty_cache()

    # =========================================================================
    # PART 1: EXACT BAND AUTOPSY OF ITER 60 P3 (WHICH BAND KILLED `Ded` -> 0%?)
    # =========================================================================
    part1_res: Dict[str, Any] = {}
    if Path(args.ckpt60).exists():
        print("\n" + "=" * 100, flush=True)
        print("PART 1: EXACT BAND AUTOPSY OF ITER 60 P3 (PINPOINTING `Ded = 0%` TO THE EXACT LAYER BAND!)", flush=True)
        print("=" * 100, flush=True)
        tp1 = time.time()
        ops60, _ = load_iter60_pristine_ckpt(Path(args.ckpt60), R=R)
        bands = [
            ("B0_Full40_L00_39", set(range(0, 40))),
            ("B1_Front20_L00_19", set(range(0, 20))),
            ("B2_Back20_L20_39", set(range(20, 40))),
            ("B3_L00_09_ONLY", set(range(0, 10))),
            ("B4_L10_19_ONLY", set(range(10, 20))),
            ("B5_Back34_L06_39", set(range(6, 40))),
        ]
        h_init = engine.embed_tokens(ids_p).repeat(1, 1, engine.HC)
        h_b = {bn: h_init.clone() for bn, _ in bands}
        del h_init
        for L in range(R):
            lay = engine.layers[L]
            rw = lay.mlp.gate.weight
            tp_L, mc_L = t_sched[L]
            mc_opt = None if mc_L <= 0.0 else mc_L
            sc_L = scs40[L]
            chunks_L = _dequant_chunks(engine.moe_nf4[L], dev)
            op_g = ops60[L].to(dev)
            for bn, rcm_set in bands:
                h = h_b[bn]
                if L == 1 and engine.ple_absorber is not None:
                    h = h + engine.ple_absorber(ids_p, h, engine.embed_tokens.weight).to(engine.dtype)
                a_i, ha, ai = lay.attn_hyper_connection(h)
                ao = lay.linear_attn(a_i, cache=None, attention_mask=conv_p) if lay.layer_type == "linear_attention" else lay.self_attn(a_i, pe_p, attention_mask=idx_p, cache=None)[0]
                hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
                m_i, hm, mi = lay.mlp_hyper_connection(hpa)
                mf = m_i.reshape(-1, D)
                sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
                if L in rcm_set:
                    co = op_g(mf, mf, F.linear(mf, rw))
                else:
                    co = eval_chunks_mode(chunks_L, mf, rw, "soft", tp_L, mc_opt, sc_L).to(engine.dtype)
                h_b[bn] = hm + ((sh + co).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            op_g.cpu()
            del chunks_L
        for bn, _ in bands:
            lp = F.linear(engine.final_mixer(h_b[bn])[idx_ar, lp_t], engine.lm_head_weight).float().cpu()
            sc = score_variant_logits(lp, probes, engine.tokenizer)["summary"]
            ov, tr = sc["overall_reasoning"], sc["trivia_trap"]
            print(
                f"  [{bn:20s}] REAS={ov['choice_acc']*100:5.1f}% (Ded={sc['deduction']['choice_acc']*100:3.0f} CF={sc['counterfactual']['choice_acc']*100:3.0f} Code={sc['code_state']['choice_acc']*100:3.0f}) "
                f"p={ov['mean_prob']:.2f} col={ov['top1_collapse_rate']*100:4.1f}% | Triv={tr['top1_acc']*100:3.0f}% (m={tr['mean_margin']:+.2f})",
                flush=True,
            )
            part1_res[bn] = sc
        del h_b, ops60
        torch.cuda.empty_cache()
        print(f"  Part 1 Band Autopsy complete in {time.time()-tp1:.1f}s!", flush=True)

    # =========================================================================
    # PART 2: SINK-FIX (`pos >= 4` + `ScaleInv pos >= 0`) + `sh_down` (`o_proj=OFF`) 40L `< 2.95B` FORGE!
    # =========================================================================
    print("\n" + "=" * 100, flush=True)
    print("PART 2: SINK-HIJACK-FREE (`pos>=4` & `ScaleInv`) + `sh_down` (`o_proj=OFF`) 40L `< 2.95B` PRISTINE FORGE!", flush=True)
    print("=" * 100, flush=True)
    tp2 = time.time()

    B2 = min(int(args.n_river), B_rv)
    n_tr2 = int(0.80 * B2)
    n_va2 = int(0.10 * B2)
    m_sched = [3072 if L == 0 else (5632 if L <= 5 else (6400 if L <= 19 else (1536 if L <= 29 else 768))) for L in range(R)]

    mb = 32
    n_mb = (B2 + mb - 1) // mb
    # Build BOTH strict `pos >= 4` masks (`0` sink spikes!) AND full `pos >= 0` masks (for `ScaleInv` weighting!)
    tr_p4, va_p4, ood_p4 = [], [], []
    tr_all, va_all = [], []
    tid_v_list = []
    off = 0
    for k in range(n_mb):
        i0, i1 = k * mb, min((k + 1) * mb, B2)
        bi, ba = ids_all[i0:i1], am_all[i0:i1]
        v_loc = ba.reshape(-1).bool()
        nv = int(v_loc.sum().item())
        tid_v_list.append(bi.reshape(-1)[v_loc].cpu())
        doc_g = torch.arange(i0, i1).unsqueeze(1).expand(i1 - i0, T_max).reshape(-1)[v_loc]
        pos_g = torch.arange(T_max).unsqueeze(0).expand(i1 - i0, T_max).reshape(-1)[v_loc]
        tr_p4.append(off + torch.nonzero((pos_g >= 4) & (doc_g < n_tr2), as_tuple=False).squeeze(-1))
        va_p4.append(off + torch.nonzero((pos_g >= 4) & (doc_g >= n_tr2) & (doc_g < n_tr2 + n_va2), as_tuple=False).squeeze(-1))
        ood_p4.append(off + torch.nonzero((pos_g >= 4) & (doc_g >= n_tr2 + n_va2), as_tuple=False).squeeze(-1))
        tr_all.append(off + torch.nonzero(doc_g < n_tr2, as_tuple=False).squeeze(-1))
        va_all.append(off + torch.nonzero((doc_g >= n_tr2) & (doc_g < n_tr2 + n_va2), as_tuple=False).squeeze(-1))
        off += nv
    N_tot = off
    tid_all2 = torch.cat(tid_v_list, dim=0)
    tr_v, va_v, ood_v = torch.cat(tr_p4), torch.cat(va_p4), torch.cat(ood_p4)
    tr_a, va_a = torch.cat(tr_all), torch.cat(va_all)
    print(f"  Clean River ({B2} seqs): pos>=4 N_tr={tr_v.numel():,} N_va={va_v.numel():,} N_ood={ood_v.numel():,} | all_pos N_tr={tr_a.numel():,}", flush=True)

    # Streams: `h_ora` (Oracle) and `h_f4` (F4 Rollout with `sh_down` + Sigma-Delta `gamma=0.35`, `L20` branch re-anchor!)
    h_ora_mb, h_f4_mb, h_ora_f4_mb = [], [], []
    for k in range(n_mb):
        i0, i1 = k * mb, min((k + 1) * mb, B2)
        h0 = engine.embed_tokens(ids_all[i0:i1].to(dev)).repeat(1, 1, engine.HC).to(torch.float16).cpu()
        h_ora_mb.append(h0)
        h_f4_mb.append(h0.clone())
        h_ora_f4_mb.append(h0.clone())

    ops_map: Dict[str, List[PristineTopMCoreOp]] = {
        "F1_Pos4_OpenLoop_PureD0_W0": [],
        "F2_Pos4_OpenLoop_OpenLoopDD_W0": [],
        "F3_ScaleInv_AllPos_OpenLoopDD_W0": [],
        "F4_Pos4_Rollout_ShDown_SD_W0": [],
    }
    dW_sh_f4: List[Optional[torch.Tensor]] = [None] * R
    layer_logs: List[Dict[str, Any]] = []

    for L in range(R):
        t_L = time.time()
        lay = engine.layers[L]
        rw_L = lay.mlp.gate.weight
        rw_f = rw_L.float()
        se = lay.mlp.shared_expert
        tp_L, mc_L = t_sched[L]
        mc_opt = None if mc_L <= 0.0 else mc_L
        sc_L = scs40[L]
        M_L = m_sched[L]

        if L == 20:
            h_ora_f4_mb = [t.clone() for t in h_f4_mb]
            print("  [F4 BRANCH-ORACLE RE-ANCHOR @ L20] Synced h_ora_f4 := h_f4!", flush=True)

        chunks_L = _dequant_chunks(engine.moe_nf4[L], dev)
        tfn = lambda xi, _tp=tp_L, _mc=mc_opt, _sc=sc_L: eval_chunks_mode(chunks_L, xi, rw_L, "soft", _tp, _mc, _sc)
        pfn = lambda xi, _tp=tp_L: F.softmax(F.linear(xi.float(), rw_f) / float(_tp), dim=-1)

        # Roll pure Oracle (`h_ora_mb` for F1/F2/F3) + F4 Branch Oracle (`h_ora_f4_mb` for L>=20) + F4 RCM (`h_f4_mb`)!
        x_ora_v = torch.empty((N_tot, D), dtype=torch.float32)
        y_ora_v = torch.empty((N_tot, D), dtype=torch.float32)
        sh_ora_v = torch.empty((N_tot, D), dtype=torch.float32)

        y_of4_v = torch.empty((N_tot, D), dtype=torch.float32) if L >= 20 else y_ora_v
        sh_of4_v = torch.empty((N_tot, D), dtype=torch.float32) if L >= 20 else sh_ora_v

        x_f4_v = torch.empty((N_tot, D), dtype=torch.float32)
        sh_act_f4_v = torch.empty((N_tot, int(se.down_proj.in_features)), dtype=torch.float32)
        sh_f4_v = torch.empty((N_tot, D), dtype=torch.float32)
        dy_sd_v = torch.empty((N_tot, D), dtype=torch.float32)
        f4_hm, f4_mi, f4_min = [], [], []

        vc = 0
        for k in range(n_mb):
            i0, i1 = k * mb, min((k + 1) * mb, B2)
            bi, ba = ids_all[i0:i1].to(dev), am_all[i0:i1].to(dev)
            pe_b, idx_b, conv_b = engine._make_pos_and_masks(bi, ba, cache=None)
            v_loc = ba.reshape(-1).bool()
            nv = int(v_loc.sum().item())

            # Pure Oracle (`h_ora_mb`)
            ho = h_ora_mb[k].to(dev, dtype=engine.dtype)
            if L == 1 and engine.ple_absorber is not None:
                ho = ho + engine.ple_absorber(bi, ho, engine.embed_tokens.weight).to(engine.dtype)
            ao_i, ha_o, ai_o = lay.attn_hyper_connection(ho)
            ao = lay.linear_attn(ao_i, cache=None, attention_mask=conv_b) if lay.layer_type == "linear_attention" else lay.self_attn(ao_i, pe_b, attention_mask=idx_b, cache=None)[0]
            hpa_o = ha_o + (ao.unsqueeze(-2) * ai_o.unsqueeze(-1)).flatten(-2)
            mo_i, hm_o, mi_o = lay.mlp_hyper_connection(hpa_o)
            mo_f = mo_i.reshape(-1, D)
            sh_o = (F.sigmoid(lay.mlp.shared_expert_gate(mo_f)) * se(mo_f)).float()
            yo_all = tfn(mo_f)
            h_ora_mb[k] = (hm_o + ((yo_all + sh_o).to(engine.dtype).view(i1 - i0, T_max, D).unsqueeze(-2) * mi_o.unsqueeze(-1)).flatten(-2)).to(torch.float16).cpu()
            x_ora_v[vc : vc + nv] = mo_f[v_loc].float().cpu()
            y_ora_v[vc : vc + nv] = yo_all[v_loc].cpu()
            sh_ora_v[vc : vc + nv] = sh_o[v_loc].cpu()

            if L < 20:
                hm_of4_4 = hm_o.reshape(-1, engine.HC, D)[v_loc]
                yo_f4_loc = yo_all[v_loc]
            else:
                hof = h_ora_f4_mb[k].to(dev, dtype=engine.dtype)
                aof_i, ha_of, ai_of = lay.attn_hyper_connection(hof)
                aof = lay.linear_attn(aof_i, cache=None, attention_mask=conv_b) if lay.layer_type == "linear_attention" else lay.self_attn(aof_i, pe_b, attention_mask=idx_b, cache=None)[0]
                hpa_of = ha_of + (aof.unsqueeze(-2) * ai_of.unsqueeze(-1)).flatten(-2)
                mof_i, hm_of, mi_of = lay.mlp_hyper_connection(hpa_of)
                mof_f = mof_i.reshape(-1, D)
                sh_of = (F.sigmoid(lay.mlp.shared_expert_gate(mof_f)) * se(mof_f)).float()
                yof_all = tfn(mof_f)
                h_ora_f4_mb[k] = (hm_of + ((yof_all + sh_of).to(engine.dtype).view(i1 - i0, T_max, D).unsqueeze(-2) * mi_of.unsqueeze(-1)).flatten(-2)).to(torch.float16).cpu()
                y_of4_v[vc : vc + nv] = yof_all[v_loc].cpu()
                sh_of4_v[vc : vc + nv] = sh_of[v_loc].cpu()
                hm_of4_4 = hm_of.reshape(-1, engine.HC, D)[v_loc]
                yo_f4_loc = yof_all[v_loc]

            # F4 RCM stream
            h4 = h_f4_mb[k].to(dev, dtype=engine.dtype)
            if L == 1 and engine.ple_absorber is not None:
                h4 = h4 + engine.ple_absorber(bi, h4, engine.embed_tokens.weight).to(engine.dtype)
            a4_i, ha_4, ai_4 = lay.attn_hyper_connection(h4)
            a4 = lay.linear_attn(a4_i, cache=None, attention_mask=conv_b) if lay.layer_type == "linear_attention" else lay.self_attn(a4_i, pe_b, attention_mask=idx_b, cache=None)[0]
            hpa_4 = ha_4 + (a4.unsqueeze(-2) * ai_4.unsqueeze(-1)).flatten(-2)
            m4_i, hm_4, mi_4 = lay.mlp_hyper_connection(hpa_4)
            m4_f = m4_i.reshape(-1, D)
            g_sh = F.sigmoid(lay.mlp.shared_expert_gate(m4_f))
            h_sh = g_sh * (F.silu(se.gate_proj(m4_f)) * se.up_proj(m4_f))
            sh_4 = se.down_proj(h_sh).float()
            x_f4_v[vc : vc + nv] = m4_f[v_loc].float().cpu()
            sh_act_f4_v[vc : vc + nv] = h_sh[v_loc].float().cpu()
            sh_f4_v[vc : vc + nv] = sh_4[v_loc].cpu()

            hm_4_4 = hm_4.reshape(-1, engine.HC, D)[v_loc]
            mi_4_4 = mi_4.reshape(-1, engine.HC)[v_loc].float()
            d_hm = hm_of4_4.float() - hm_4_4.float()
            dy = (d_hm * mi_4_4.unsqueeze(-1)).sum(dim=1) / mi_4_4.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-4)
            y_n = yo_f4_loc.norm(dim=-1, keepdim=True).clamp_min(1e-4)
            dy = dy * torch.clamp((1.25 * y_n) / dy.norm(dim=-1, keepdim=True).clamp_min(1e-6), max=1.0)
            dy_sd_v[vc : vc + nv] = dy.cpu()
            f4_hm.append(hm_4.to(torch.float16).cpu())
            f4_mi.append(mi_4.to(torch.float16).cpu())
            f4_min.append(m4_f.to(torch.float16).cpu())
            vc += nv

        in4_cos = eval_field_metrics(x_ora_v[ood_v], x_f4_v[ood_v])["cos"]

        # Strictly `pos >= 4` tensors (ZERO sink spikes!)
        xo_tr, xo_va, xo_od = x_ora_v[tr_v].to(dev), x_ora_v[va_v].to(dev), x_ora_v[ood_v].to(dev)
        yo_tr, yo_va, yo_od = y_ora_v[tr_v].to(dev), y_ora_v[va_v].to(dev), y_ora_v[ood_v].to(dev)
        po_tr, po_va, po_od = pfn(xo_tr), pfn(xo_va), pfn(xo_od)

        n_sub = min(8192, int(xo_tr.shape[0]))
        sel_L = "ctx" if L >= 4 else "raw"
        gop_sub = GroupCenterOp(tid_all2[tr_v[:n_sub]].to(dev)) if sel_L == "ctx" else None
        sc4_L = score_all_neurons_4laws(chunks_L, xo_tr[:n_sub], po_tr[:n_sub], gop_sub, None, mc_L)
        del gop_sub
        G_bst, U_bst, D_bst, e_bst = gather_pristine_neurons(chunks_L, sc4_L[sel_L], M_L, sc_L)
        del chunks_L, sc4_L

        # --- F1: Strict `pos >= 4` OpenLoop Pure D_0 + W_0 (`rms_power=0.35, max=1.12`) ---
        yp1_tr = eval_pristine_chunked(xo_tr, po_tr, G_bst, U_bst, D_bst, e_bst, mc_L)
        yp1_va = eval_pristine_chunked(xo_va, po_va, G_bst, U_bst, D_bst, e_bst, mc_L)
        w0_f1, _ = solve_ridge_eigen_cv(xo_tr, yo_tr - yp1_tr, xo_va, yo_va - yp1_va)
        va1_m = eval_field_metrics(yo_va, yp1_va + F.linear(xo_va, w0_f1))
        od1_r2 = eval_field_metrics(yo_od, eval_pristine_chunked(xo_od, po_od, G_bst, U_bst, D_bst, e_bst, mc_L) + F.linear(xo_od, w0_f1))["r2"]
        sc_f1 = min(1.12, max(1.0, (1.0 / va1_m["rms_ratio"]) ** 0.35)) if va1_m["rms_ratio"] > 0.35 else 1.0
        ops_map["F1_Pos4_OpenLoop_PureD0_W0"].append(
            PristineTopMCoreOp(w0_f1.bfloat16().cpu(), G_bst.cpu(), U_bst.cpu(), D_bst.cpu(), e_bst.cpu(), tp_L, mc_L, sc_f1, False)
        )
        del yp1_tr, yp1_va, w0_f1

        # --- F2: Strict `pos >= 4` OpenLoop CtxSobolev + OpenLoop Anchored Delta_D + W_0 ---
        fit_dd = fit_anchored_exact_prune_layer(xo_tr, po_tr, yo_tr, xo_va, po_va, yo_va, G_bst, U_bst, D_bst, e_bst, mirror_cap=mc_L)
        D_dd = fit_dd["D_mat"].to(torch.bfloat16).contiguous()
        w0_f2 = fit_dd["w0"]
        va2_m = eval_field_metrics(yo_va, eval_pristine_chunked(xo_va, po_va, G_bst, U_bst, D_dd, e_bst, mc_L) + F.linear(xo_va, w0_f2))
        od2_r2 = eval_field_metrics(yo_od, eval_pristine_chunked(xo_od, po_od, G_bst, U_bst, D_dd, e_bst, mc_L) + F.linear(xo_od, w0_f2))["r2"]
        sc_f2 = min(1.12, max(1.0, (1.0 / va2_m["rms_ratio"]) ** 0.35)) if va2_m["rms_ratio"] > 0.35 else 1.0
        ops_map["F2_Pos4_OpenLoop_OpenLoopDD_W0"].append(
            PristineTopMCoreOp(w0_f2.bfloat16().cpu(), G_bst.cpu(), U_bst.cpu(), D_dd.cpu(), e_bst.cpu(), tp_L, mc_L, sc_f2, False)
        )
        del fit_dd

        # --- F3: Scale-Invariant ALL-POS (`pos >= 0`, sinks calibrated at 1x vote!) `W_0` on `D_dd` ---
        xa_tr, xa_va = x_ora_v[tr_a].to(dev), x_ora_v[va_a].to(dev)
        ya_tr, ya_va = y_ora_v[tr_a].to(dev), y_ora_v[va_a].to(dev)
        pa_tr, pa_va = pfn(xa_tr), pfn(xa_va)
        ypa_tr = eval_pristine_chunked(xa_tr, pa_tr, G_bst, U_bst, D_dd, e_bst, mc_L)
        ypa_va = eval_pristine_chunked(xa_va, pa_va, G_bst, U_bst, D_dd, e_bst, mc_L)
        wt_a = scale_inv_weights(xa_tr, power=1.0)
        wv_a = scale_inv_weights(xa_va, power=1.0)
        w0_f3 = solve_weighted_ridge_cv(xa_tr, ya_tr - ypa_tr, wt_a, xa_va, ya_va - ypa_va, wv_a)
        od3_r2 = eval_field_metrics(yo_od, eval_pristine_chunked(xo_od, po_od, G_bst, U_bst, D_dd, e_bst, mc_L) + F.linear(xo_od, w0_f3))["r2"]
        ops_map["F3_ScaleInv_AllPos_OpenLoopDD_W0"].append(
            PristineTopMCoreOp(w0_f3.bfloat16().cpu(), G_bst.cpu(), U_bst.cpu(), D_dd.cpu(), e_bst.cpu(), tp_L, mc_L, sc_f2, False)
        )
        del xa_tr, xa_va, ya_tr, ya_va, pa_tr, pa_va, ypa_tr, ypa_va, wt_a, wv_a, w0_f3

        # --- F4: Strict `pos >= 4` Rollout + `shared_expert.down_proj` Co-Adaptation (`o_proj = OFF`!) + Sigma-Delta (`gamma=0.35`)! ---
        gamma_sd = 0.35 if L < 20 else 0.15
        x4_tr, x4_va, x4_od = x_f4_v[tr_v].to(dev), x_f4_v[va_v].to(dev), x_f4_v[ood_v].to(dev)
        p4_tr, p4_va, p4_od = pfn(x4_tr), pfn(x4_va), pfn(x4_od)
        yof_tr, yof_va, yof_od = y_of4_v[tr_v].to(dev), y_of4_v[va_v].to(dev), y_of4_v[ood_v].to(dev)
        shof_tr, shof_va, shof_od = sh_of4_v[tr_v].to(dev), sh_of4_v[va_v].to(dev), sh_of4_v[ood_v].to(dev)

        yp4_tr = eval_pristine_chunked(x4_tr, p4_tr, G_bst, U_bst, D_dd, e_bst, mc_L) + F.linear(x4_tr, w0_f2)
        yp4_va = eval_pristine_chunked(x4_va, p4_va, G_bst, U_bst, D_dd, e_bst, mc_L) + F.linear(x4_va, w0_f2)
        yp4_od = eval_pristine_chunked(x4_od, p4_od, G_bst, U_bst, D_dd, e_bst, mc_L) + F.linear(x4_od, w0_f2)
        yp4_tr.mul_(sc_f2); yp4_va.mul_(sc_f2); yp4_od.mul_(sc_f2)

        err4_tr = (yof_tr + shof_tr + gamma_sd * dy_sd_v[tr_v].to(dev)) - (yp4_tr + sh_f4_v[tr_v].to(dev))
        err4_va = (yof_va + shof_va + gamma_sd * dy_sd_v[va_v].to(dev)) - (yp4_va + sh_f4_v[va_v].to(dev))
        dW_x4, dW_s4, _, st_co = solve_joint_backbone_coadapt_ridge(
            x4_tr, sh_act_f4_v[tr_v].to(dev), x4_tr, err4_tr,
            x4_va, sh_act_f4_v[va_v].to(dev), x4_va, err4_va,
            include_attn=False,
        )
        dW_s4_bf = dW_s4.to(engine.dtype)
        dW_sh_f4[L] = dW_s4_bf.cpu().contiguous()
        w0_f4 = (w0_f2 + dW_x4 / sc_f2).contiguous()
        op4 = PristineTopMCoreOp(w0_f4.bfloat16(), G_bst, U_bst, D_dd, e_bst, tp_L, mc_L, sc_f2, False).to(dev)
        od4_pre = eval_field_metrics(yof_od + shof_od, yp4_od + sh_f4_v[ood_v].to(dev))["r2"]
        od4_post = eval_field_metrics(
            yof_od + shof_od,
            eval_pristine_chunked(x4_od, p4_od, G_bst, U_bst, D_dd, e_bst, mc_L) * sc_f2
            + F.linear(x4_od, w0_f4) * sc_f2
            + sh_f4_v[ood_v].to(dev)
            + F.linear(sh_act_f4_v[ood_v].to(dev, dtype=engine.dtype), dW_s4_bf).float(),
        )["r2"]

        for k in range(n_mb):
            i0, i1 = k * mb, min((k + 1) * mb, B2)
            mf = f4_min[k].to(dev, dtype=engine.dtype)
            cf = op4(mf, mf, F.linear(mf, rw_L)).float()
            g_sh = F.sigmoid(lay.mlp.shared_expert_gate(mf))
            h_sh = g_sh * (F.silu(se.gate_proj(mf)) * se.up_proj(mf))
            shf = (se.down_proj(h_sh) + F.linear(h_sh, dW_s4_bf)).float()
            mt = (cf + shf).to(engine.dtype).view(i1 - i0, T_max, D)
            h_f4_mb[k] = (f4_hm[k].to(dev, dtype=engine.dtype) + (mt.unsqueeze(-2) * f4_mi[k].to(dev, dtype=engine.dtype).unsqueeze(-1)).flatten(-2)).to(torch.float16).cpu()
        ops_map["F4_Pos4_Rollout_ShDown_SD_W0"].append(op4.cpu())

        dt_L = time.time() - t_L
        rep = {
            "L": L, "M": M_L, "T": tp_L, "od1_r2": round(od1_r2, 4), "rms1": round(va1_m["rms_ratio"], 3),
            "od2_r2": round(od2_r2, 4), "rms2": round(va2_m["rms_ratio"], 3),
            "od3_r2": round(od3_r2, 4),
            "in4_cos": round(in4_cos, 4), "od4_pre": round(od4_pre, 4), "od4_post": round(od4_post, 4), "s": round(dt_L, 1),
        }
        layer_logs.append(rep)
        if L in (0, 2, 5, 8, 12, 15, 19, 20, 25, 30, 35, 39):
            print(
                f"  [L{L:02d}/39 M={M_L:<4d} T={tp_L:.2f} ({dt_L:4.1f}s)] "
                f"F1={od1_r2:.4f}(r={va1_m['rms_ratio']:.2f}) F2(DD)={od2_r2:.4f}(r={va2_m['rms_ratio']:.2f}) F3(SI)={od3_r2:.4f} | "
                f"F4(Sh+SD) in={in4_cos:.4f} tot:{od4_pre:.4f}->{od4_post:.4f}",
                flush=True,
            )
        del G_bst, U_bst, D_bst, e_bst, D_dd, w0_f2, w0_f4, dW_x4, dW_s4, dW_s4_bf
        del x_ora_v, y_ora_v, sh_ora_v, x_f4_v, sh_act_f4_v, sh_f4_v, dy_sd_v, f4_hm, f4_mi, f4_min
        if L >= 20:
            del y_of4_v, sh_of4_v
        del xo_tr, xo_va, xo_od, yo_tr, yo_va, yo_od, po_tr, po_va, po_od
        del x4_tr, x4_va, x4_od, p4_tr, p4_va, p4_od, yof_tr, yof_va, yof_od, shof_tr, shof_va, shof_od
        del yp4_tr, yp4_va, yp4_od, err4_tr, err4_va
        torch.cuda.empty_cache()

    del h_ora_mb, h_f4_mb, h_ora_f4_mb
    torch.cuda.empty_cache()

    # 2C. Evaluate all 4 standalone `< 2.95B` models on 26-probe microscope (`det=0.0, no_dc=0.0, mult=1.00` FIXED!)
    print("\n" + "=" * 100, flush=True)
    print("PART 2 RESULTS: 26-PROBE MICROSCOPE (`0` of 256 rooms, `0` SGD, `mult=1.00` FIXED, `o_proj=OFF`!)", flush=True)
    print("=" * 100, flush=True)
    core_B = sum(op.param_count() for op in ops_map["F1_Pos4_OpenLoop_PureD0_W0"]) / 1e9
    total_B = round(bb_B + 0.2826 + core_B, 4)

    def _eval_40L(ops_cpu: List[PristineTopMCoreOp], sh_deltas: Optional[List[Optional[torch.Tensor]]] = None) -> Dict[str, Any]:
        orig_sh: List[torch.Tensor] = []
        if sh_deltas is not None:
            for L in range(R):
                orig_sh.append(engine.layers[L].mlp.shared_expert.down_proj.weight.data.detach().cpu().clone())
                if sh_deltas[L] is not None:
                    engine.layers[L].mlp.shared_expert.down_proj.weight.data.add_(sh_deltas[L].to(dev, dtype=engine.dtype))
        try:
            def _fwd() -> torch.Tensor:
                h = engine.embed_tokens(ids_p).repeat(1, 1, engine.HC)
                for L in range(R):
                    lay = engine.layers[L]
                    if L == 1 and engine.ple_absorber is not None:
                        h = h + engine.ple_absorber(ids_p, h, engine.embed_tokens.weight).to(engine.dtype)
                    a_i, ha, ai = lay.attn_hyper_connection(h)
                    ao = lay.linear_attn(a_i, cache=None, attention_mask=conv_p) if lay.layer_type == "linear_attention" else lay.self_attn(a_i, pe_p, attention_mask=idx_p, cache=None)[0]
                    hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
                    m_i, hm, mi = lay.mlp_hyper_connection(hpa)
                    mf = m_i.reshape(-1, D)
                    sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
                    op_g = ops_cpu[L].to(dev)
                    if L == 0:
                        z0 = torch.zeros((2, D), dtype=engine.dtype, device=dev)
                        assert float(op_g(z0, z0, F.linear(z0, lay.mlp.gate.weight)).abs().max().item()) == 0.0
                    co = op_g(mf, mf, F.linear(mf, lay.mlp.gate.weight))
                    op_g.cpu()
                    h = hm + ((sh + co).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
                return F.linear(engine.final_mixer(h)[idx_ar, lp_t], engine.lm_head_weight).float().cpu()
            l1 = _fwd()
            l2 = _fwd()
            assert float((l1 - l2).abs().max().item()) == 0.0
            return score_variant_logits(l1, probes, engine.tokenizer)["summary"]
        finally:
            if sh_deltas is not None:
                for L in range(R):
                    engine.layers[L].mlp.shared_expert.down_proj.weight.data.copy_(orig_sh[L].to(dev, dtype=engine.dtype))

    p2_summaries: Dict[str, Any] = {}
    ranked: List[Tuple[float, str]] = []
    for mname, ops_cpu in ops_map.items():
        sh_d = dW_sh_f4 if "ShDown" in mname else None
        sc = _eval_40L(ops_cpu, sh_deltas=sh_d)
        ov, tr = sc["overall_reasoning"], sc["trivia_trap"]
        print(
            f"  [{mname:34s}] {total_B:5.3f}B | REAS={ov['choice_acc']*100:5.1f}% (Ded={sc['deduction']['choice_acc']*100:3.0f} CF={sc['counterfactual']['choice_acc']*100:3.0f} Code={sc['code_state']['choice_acc']*100:3.0f}) "
            f"p={ov['mean_prob']:.2f} col={ov['top1_collapse_rate']*100:4.1f}% | Triv={tr['top1_acc']*100:3.0f}% (m={tr['mean_margin']:+.2f})",
            flush=True,
        )
        p2_summaries[mname] = sc
        ranked.append((ov["choice_acc"] + 0.6 * ov["mean_prob"] - 0.5 * ov["top1_collapse_rate"], mname))

    ranked.sort(reverse=True)
    # Run Live 4-Room Socratic on TOP 2 winners (including F4 if it's in top 2, or top 1 + F4)!
    top_names = [ranked[0][1]]
    if "F4_Pos4_Rollout_ShDown_SD_W0" not in top_names:
        top_names.append("F4_Pos4_Rollout_ShDown_SD_W0")
    elif len(ranked) > 1:
        top_names.append(ranked[1][1])

    interviews: Dict[str, Any] = {}
    sealed_res: Optional[Dict[str, Any]] = None
    best_ckpt: Optional[str] = None

    for idx_t, tname in enumerate(top_names):
        sh_d = dW_sh_f4 if "ShDown" in tname else None
        orig_sh: List[torch.Tensor] = []
        if sh_d is not None:
            for L in range(R):
                orig_sh.append(engine.layers[L].mlp.shared_expert.down_proj.weight.data.detach().cpu().clone())
                if sh_d[L] is not None:
                    engine.layers[L].mlp.shared_expert.down_proj.weight.data.add_(sh_d[L].to(dev, dtype=engine.dtype))
        try:
            ops_g = [op.to(dev) for op in ops_map[tname]]
            print(f"\n  >>> LIVE 4-ROOM SOCRATIC INTERVIEW: {tname} ({total_B:.4f}B, 0 rooms, 0 SGD, o_proj=OFF) <<<", flush=True)
            iv = run_full_4room_socratic_gpu(engine, ops_g, label=f"{tname} ({total_B:.4f}B)", core_mult=1.0, max_new_tokens=96)
            interviews[tname] = iv

            if idx_t == 0:
                sd_out: Dict[str, torch.Tensor] = {"num_layers": torch.tensor(R, dtype=torch.int32)}
                sd_out.update(bb_export_sd)
                for L, op in enumerate(ops_g):
                    pfx = f"L{L:02d}."
                    sd_out[pfx + "pr_w0"] = op.w0.cpu().contiguous()
                    sd_out[pfx + "pr_g_mat"] = op.g_mat.cpu().contiguous()
                    sd_out[pfx + "pr_u_mat"] = op.u_mat.cpu().contiguous()
                    sd_out[pfx + "pr_d_mat"] = op.d_mat.cpu().contiguous()
                    sd_out[pfx + "pr_e_idx"] = op.e_idx.to(torch.uint8).cpu().contiguous()
                    sd_out[pfx + "pr_chart_temp"] = torch.tensor(float(op.chart_temp), dtype=torch.float32)
                    sd_out[pfx + "pr_mirror_cap"] = torch.tensor(float(op.mirror_cap), dtype=torch.float32)
                    sd_out[pfx + "pr_out_scale"] = torch.tensor(float(op.out_scale), dtype=torch.float32)
                    if sh_d is not None and sh_d[L] is not None:
                        sd_out[pfx + "pr_dW_sh_down"] = sh_d[L].cpu().contiguous()
                ck_p = out_dir / f"rcm_iter61_{tname}_{total_B:.2f}B_40L.safetensors"
                save_safetensors(sd_out, str(ck_p))
                best_ckpt = str(ck_p)
                print(f"  Saved top checkpoint -> {ck_p}", flush=True)

            if sealed_res is None and iv["mean_rep4"] < 0.15 and (not iv["trivia_leaked"]):
                print(f"\n  >>> {tname} PASSED FLUENCY & 0%-TRIVIA GATE (rep4={iv['mean_rep4']:.3f}) -> STRICTLY SEALED BLIND VERIFICATION! <<<", flush=True)
                sealed_res = run_sealed_blind_socratic_gpu(engine, ops_g, label=f"{tname} ({total_B:.4f}B)", max_new_tokens=112)

            for op in ops_g:
                op.cpu()
            torch.cuda.empty_cache()
        finally:
            if sh_d is not None:
                for L in range(R):
                    engine.layers[L].mlp.shared_expert.down_proj.weight.data.copy_(orig_sh[L].to(dev, dtype=engine.dtype))

    payload = {
        "phase": "iter61_sink_fix_and_band_autopsy_pristine_40L",
        "elapsed_min": round((time.time() - t_all) / 60.0, 2),
        "part1_iter60_band_autopsy": part1_res,
        "part2_total_params_B": total_B,
        "part2_core_params_B": round(core_B, 4),
        "part2_backbone_B": round(bb_B, 4),
        "part2_probe_summaries": p2_summaries,
        "part2_layers": layer_logs,
        "part2_interviews_4room": interviews,
        "part2_sealed_blind": sealed_res,
        "best_ckpt_path": best_ckpt,
    }
    _atomic_json_save(payload, out_json)
    print(f"\n[iter61] COMPLETE in {(time.time() - t_all)/60.0:.2f} min! Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
