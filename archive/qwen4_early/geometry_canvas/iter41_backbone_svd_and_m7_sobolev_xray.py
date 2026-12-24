#!/usr/bin/env python3
"""Iteration 41: Exact Zero-SGD 40-Layer Backbone Spectral Compression (`1.79B -> ~0.85B-1.20B`, LIVE End-to-End Verification!)
+ `M7 + Sobolev (beta=0/2/4) + M=8,192` Surgical X-Ray on `L04` & `L15` (`0` SGD, Public Clean River `skip_sink=4`!).

Iteration 40 (50,000-ft zoom-out) unlocked TWO massive 10,000x discoveries:
  1. The frozen `1.787B` non-vocab backbone is SHOCKINGLY low-rank under real `Sigma_in` (`eff_r = 3.4` on `L15 q_proj`,
     `28-41` on `GatedDeltaNet in_proj_qkv`!), with `1.594B` (`89.2%`!) sitting inside just 7 linear projection groups:
     `in_proj_qkv` (503M), `in_proj_z` (252M), `out_proj` (252M), `q_proj` (168M), `o_proj` (84M),
     and `attn/mlp_hyper_connection.input_mix_weight_{down,up}` (336M).
  2. Pure full-2048 `M7` (`Raw 35B Top-8` direct target, `p_top8` Full256 router) scales STEEPLY with width `M`
     (`M=4608 -> 9216` adds `+0.066/+0.075` CalOOD and `+0.065/+0.095` ReasDec!), AND `zo_iter39`'s autopsy revealed
     `sobolev_beta_front=0` let `L00-L09` lose Planet Nerva (`Z1_L00_09`) while `M=3584` starved `L10-L19`!

In ~5.5 minutes on our locked A100, Iteration 41 answers BOTH make-or-break questions cleanly before forging:
  PART 1 (~3 min) — Live 40-Layer Zero-SGD `Sigma_in`-Weighted Eckart-Young SVD Across ALL 40 Layers (`Raw 35B Top-8` MoE intact):
    - Collects exact `Sigma_in` / `S_out` on `96` sequences of `public_clean_river_v1.pt` (`skip_sink=4`, `0` puzzle cousins!).
    - Computes exact per-matrix rank-`r` factors `W_hat = B @ A` (`0` matrix inverse, exact global `E[||(W - BA)x||^2]` optimum,
      strictly net-saving `r*(Dout+Din) < 0.95*Dout*Din`).
    - Tests LIVE on ALL 26 probes + ALL 5 live Socratic prompts (`Seating, Nerva, Python_7x2, Python_Slice, Trivia_Check`):
      `B0_Raw_1.787B`, `B1_E995_AttnOnly`, `B2_E990_AttnOnly`, `B3_E990_AttnHC995`, `B4_E975_AttnHC990`, `B5_E960_AttnHC985`, `B6_E950_AttnOnly`.
  PART 2 (~2.5 min) — `M7` Width + Sobolev Contextual Jacobian Bake-Off on `L04` (`Z1` Nerva!) & `L15` (`Z2` Collapse!):
    - `A0_M7_M3584_STD` (Iter 39 recipe), `A1_M7_M3584_SOB4`, `A2_M7_M8192_STD`, `A3_M7_M8192_SOB4`, `A4_M7_M8192_SOB2_Sw8`.
"""
from __future__ import annotations

import argparse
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

from frontier_smooth_oracle_xray import SOCRATIC_5_PROMPTS, _dequant_chunks, _rep4, eval_chunks_mode  # noqa: E402
from iter33_contextual_sobolev_and_lexical_split_xray import GroupCenterOp, eval_centered_metrics, fit_uniswiglu_sobolev  # noqa: E402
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
from smooth_core_frontier_xray import eval_field_metrics, spectrum_summary_from_evals  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from weight_anchored_uniswiglu_and_block_router_xray import (  # noqa: E402
    _eval_uniswiglu_chunks,
    build_river_geometry,
    draw_weight_anchored_river_batch,
)


# ---------------------------------------------------------------------------
# 1. Exact Zero-SGD Eckart-Young Weighted Low-Rank Factorization (`0` Inverse!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def factorize_weighted_from_output_cov(
    W: torch.Tensor,          # [Dout, Din]
    S_y: torch.Tensor,        # [Dout, Dout] = (1/N) Y^T Y = W Sigma_x W^T (fp64)
    energy_thresh: float,
    max_ratio: float = 0.95,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Dict[str, Any]]:
    """Exact optimal rank-`r` factorization `W ≈ B @ A` minimizing `E[||(W - BA)x||^2]` when `Dout <= Din`."""
    Dout, Din = int(W.shape[0]), int(W.shape[1])
    S_sym = 0.5 * (S_y.double() + S_y.double().T)
    ev, U = torch.linalg.eigh(S_sym)
    ev = ev.clamp_min(0.0).flip(0)
    U = U.flip(1)
    tot = float(ev.sum().clamp_min(1e-12).item())
    cum = torch.cumsum(ev, dim=0) / tot
    r = min(Dout, max(1, int((cum < float(energy_thresh)).sum().item()) + 1))
    raw_p = Dout * Din
    fac_p = r * (Dout + Din)
    if fac_p >= int(max_ratio * raw_p):
        return None, None, {"r": min(Dout, Din), "raw_p": raw_p, "kept_p": raw_p, "energy": 1.0, "compressed": False}
    B = U[:, :r].contiguous()  # [Dout, r], exact orthonormal columns
    A = (B.T @ W.double()).contiguous()  # [r, Din]
    return B.float(), A.float(), {
        "r": r, "raw_p": raw_p, "kept_p": fac_p,
        "energy": round(float(cum[r - 1].item()), 6), "compressed": True,
    }


@torch.no_grad()
def factorize_weighted_from_input_cov(
    W: torch.Tensor,          # [Dout, Din]
    C_half: torch.Tensor,     # [Din, Din] = Sigma_x^{1/2} (fp64)
    energy_thresh: float,
    max_ratio: float = 0.95,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Dict[str, Any]]:
    """Exact optimal rank-`r` factorization `W ≈ B @ A` minimizing `E[||(W - BA)x||^2]` when `Din < Dout`."""
    Dout, Din = int(W.shape[0]), int(W.shape[1])
    Wd = W.double()
    Ch = C_half.double()
    M = Ch @ (Wd.T @ Wd) @ Ch
    ev, V = torch.linalg.eigh(0.5 * (M + M.T))
    ev = ev.clamp_min(0.0).flip(0)
    V = V.flip(1)
    tot = float(ev.sum().clamp_min(1e-12).item())
    cum = torch.cumsum(ev, dim=0) / tot
    r = min(Din, max(1, int((cum < float(energy_thresh)).sum().item()) + 1))
    raw_p = Dout * Din
    fac_p = r * (Dout + Din)
    if fac_p >= int(max_ratio * raw_p):
        return None, None, {"r": min(Dout, Din), "raw_p": raw_p, "kept_p": raw_p, "energy": 1.0, "compressed": False}
    s_r = ev[:r].clamp_min(1e-12).sqrt()
    B_raw = (Wd @ (Ch @ V[:, :r])) / s_r.unsqueeze(0)
    B, _ = torch.linalg.qr(B_raw, mode="reduced")  # [Dout, r], exact orthonormal columns
    A = (B.T @ Wd).contiguous()  # [r, Din]
    return B.float(), A.float(), {
        "r": r, "raw_p": raw_p, "kept_p": fac_p,
        "energy": round(float(cum[r - 1].item()), 6), "compressed": True,
    }


@torch.no_grad()
def sqrt_psd_fp64(C: torch.Tensor) -> torch.Tensor:
    Cs = 0.5 * (C.double() + C.double().T)
    ev, Q = torch.linalg.eigh(Cs)
    return ((Q * ev.clamp_min(0.0).sqrt().unsqueeze(0)) @ Q.T).contiguous()


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(41)
    # 1. Verify BOTH exact Eckart-Young weighted SVD routines match exact expected error `1 - energy` to <1e-5!
    N = 1024
    # Tall matrix (Din < Dout): [128, 32]
    decay_in = torch.exp(-torch.linspace(0, 4.5, 32))
    X_tall = torch.randn(N, 32) * decay_in.unsqueeze(0)
    W_tall = torch.randn(128, 32)
    Y_tall = F.linear(X_tall, W_tall)
    Cx = (X_tall.double().T @ X_tall.double()) / float(N)
    Ch = sqrt_psd_fp64(Cx)
    Bt, At, st_t = factorize_weighted_from_input_cov(W_tall, Ch, energy_thresh=0.98)
    assert Bt is not None and At is not None and st_t["compressed"]
    Yt_hat = F.linear(X_tall, Bt @ At)
    emp_r2_t = 1.0 - float((Y_tall - Yt_hat).pow(2).sum().item() / Y_tall.pow(2).sum().item())
    assert abs(emp_r2_t - st_t["energy"]) < 1e-4, f"Tall SVD mismatch: {emp_r2_t} vs {st_t}"

    # Wide matrix (Dout <= Din): [32, 128] with decaying output spectrum
    X_wide = torch.randn(N, 128)
    W_wide = torch.exp(-torch.linspace(0, 3.5, 32)).unsqueeze(1) * torch.randn(32, 128)
    Y_wide = F.linear(X_wide, W_wide)
    Sy = (Y_wide.double().T @ Y_wide.double()) / float(N)
    Bw, Aw, st_w = factorize_weighted_from_output_cov(W_wide, Sy, energy_thresh=0.98)
    assert Bw is not None and Aw is not None and st_w["compressed"]
    Yw_hat = F.linear(X_wide, Bw @ Aw)
    emp_r2_w = 1.0 - float((Y_wide - Yw_hat).pow(2).sum().item() / Y_wide.pow(2).sum().item())
    assert abs(emp_r2_w - st_w["energy"]) < 1e-4, f"Wide SVD mismatch: {emp_r2_w} vs {st_w}"

    print(
        f"[iter41 SMOKE PASS — 0 SGD] Tall r={st_t['r']} emp_R2={emp_r2_t:.5f} (pred={st_t['energy']:.5f}) | "
        f"Wide r={st_w['r']} emp_R2={emp_r2_w:.5f} (pred={st_w['energy']:.5f})"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="/content/out/smooth_core")
    ap.add_argument("--river_cache", type=str, default=str(PUBLIC_RIVER_CACHE))
    ap.add_argument("--skip_sink", type=int, default=4)
    ap.add_argument("--n_cal_seqs", type=int, default=96)
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = Qwen4JSpaceEngine(cache_dir=Path(args.cache_dir))
    R, D, dev = engine.R, engine.D, engine.device
    pad_id = engine.tokenizer.pad_token_id if engine.tokenizer.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    river = build_or_load_public_clean_river(engine.tokenizer, cache_path=Path(args.river_cache))
    ids_all, am_all = river["ids"], river["am"]
    B, T_max = int(ids_all.shape[0]), int(ids_all.shape[1])
    n_tr_d = int(river.get("n_tr", int(0.78 * B)))
    n_va_d = int(river.get("n_va", int(0.11 * B)))

    # Probe & Socratic setup
    probes = build_microscope_probes()
    p_toks = [
        engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False)
        for pr in probes
    ]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    last_pos = []
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        last_pos.append(len(s) - 1)
    idx_ar = torch.arange(Bp, device=dev)
    lp_t = torch.tensor(last_pos, dtype=torch.long, device=dev)

    # =====================================================================
    # PART 1: EXACT ZERO-SGD 40-LAYER BACKBONE SPECTRAL COMPRESSION AUDIT!
    # =====================================================================
    print("\n=== PART 1: EXACT ZERO-SGD 40-LAYER BACKBONE SVD COMPRESSION (`1.787B -> ?`) — LIVE END-TO-END CHECK! ===", flush=True)
    t_cov = time.time()

    # Exact fp64 covariance accumulators per layer (ZERO 8192x8192 matrices!)
    cov_a_in: List[torch.Tensor] = [torch.zeros((D, D), dtype=torch.float64, device=dev) for _ in range(R)]
    cov_o_out: List[torch.Tensor] = [torch.zeros((D, D), dtype=torch.float64, device=dev) for _ in range(R)]
    cov_ahc_down_y: List[torch.Tensor] = [torch.zeros((256, 256), dtype=torch.float64, device=dev) for _ in range(R)]
    cov_ahc_up_x: List[torch.Tensor] = [torch.zeros((256, 256), dtype=torch.float64, device=dev) for _ in range(R)]
    cov_mhc_down_y: List[torch.Tensor] = [torch.zeros((256, 256), dtype=torch.float64, device=dev) for _ in range(R)]
    cov_mhc_up_x: List[torch.Tensor] = [torch.zeros((256, 256), dtype=torch.float64, device=dev) for _ in range(R)]
    n_tok_cov = 0
    cur_mask_flat: List[Optional[torch.Tensor]] = [None]

    hooks = []

    def _mk_in_hook(store: List[torch.Tensor], L_i: int):
        def _hk(_m, inp, _out):
            m = cur_mask_flat[0]
            if m is None:
                return
            x = inp[0].reshape(-1, int(inp[0].shape[-1]))[m].double()
            store[L_i].addmm_(x.T, x)
        return _hk

    def _mk_out_hook(store: List[torch.Tensor], L_i: int):
        def _hk(_m, _inp, out):
            m = cur_mask_flat[0]
            if m is None:
                return
            y = out.reshape(-1, int(out.shape[-1]))[m].double()
            store[L_i].addmm_(y.T, y)
        return _hk

    for L in range(R):
        layer = engine.layers[L]
        if layer.layer_type == "linear_attention":
            hooks.append(layer.linear_attn.in_proj_qkv.register_forward_hook(_mk_in_hook(cov_a_in, L)))
            hooks.append(layer.linear_attn.out_proj.register_forward_hook(_mk_out_hook(cov_o_out, L)))
        else:
            hooks.append(layer.self_attn.q_proj.register_forward_hook(_mk_in_hook(cov_a_in, L)))
            hooks.append(layer.self_attn.o_proj.register_forward_hook(_mk_out_hook(cov_o_out, L)))
        hooks.append(layer.attn_hyper_connection.input_mix_weight_down.register_forward_hook(_mk_out_hook(cov_ahc_down_y, L)))
        hooks.append(layer.attn_hyper_connection.input_mix_weight_up.register_forward_hook(_mk_in_hook(cov_ahc_up_x, L)))
        hooks.append(layer.mlp_hyper_connection.input_mix_weight_down.register_forward_hook(_mk_out_hook(cov_mhc_down_y, L)))
        hooks.append(layer.mlp_hyper_connection.input_mix_weight_up.register_forward_hook(_mk_in_hook(cov_mhc_up_x, L)))

    # Collect covariances on the first `n_cal_seqs` sequences of the Public Clean River (`skip_sink=4`)!
    n_cal = min(int(args.n_cal_seqs), n_tr_d)
    for i0 in range(0, n_cal, 16):
        i1 = min(i0 + 16, n_cal)
        ib, ab = ids_all[i0:i1].to(dev), am_all[i0:i1].to(dev)
        b_sz, t_sz = int(ib.shape[0]), int(ib.shape[1])
        pos = torch.arange(t_sz, device=dev).unsqueeze(0).expand(b_sz, t_sz)
        mb_mask = ((ab > 0) & (pos >= int(args.skip_sink))).reshape(-1)
        cur_mask_flat[0] = mb_mask
        n_tok_cov += int(mb_mask.sum().item())
        _ = engine.forward_with_editor(ib, attention_mask=ab, record_layers=())
        cur_mask_flat[0] = None
    for hk in hooks:
        hk.remove()
    hooks.clear()

    inv_n = 1.0 / float(max(n_tok_cov, 1))
    for L in range(R):
        cov_a_in[L].mul_(inv_n)
        cov_o_out[L].mul_(inv_n)
        cov_ahc_down_y[L].mul_(inv_n)
        cov_ahc_up_x[L].mul_(inv_n)
        cov_mhc_down_y[L].mul_(inv_n)
        cov_mhc_up_x[L].mul_(inv_n)
    print(f"  [Part 1] Collected exact 40-layer covariances on {n_tok_cov:,} clean non-sink tokens in {time.time()-t_cov:.1f}s.", flush=True)

    # Precompute C_half matrices on GPU (40 x [2048,2048] + 80 x [256,256] -> takes ~2s!)
    C_a_half = [sqrt_psd_fp64(cov_a_in[L]) for L in range(R)]
    C_ahc_up_half = [sqrt_psd_fp64(cov_ahc_up_x[L]) for L in range(R)]
    C_mhc_up_half = [sqrt_psd_fp64(cov_mhc_up_x[L]) for L in range(R)]

    # Save pristine original backbone weights on CPU for exact restoration after each config!
    orig_weights: Dict[Tuple[int, str], torch.Tensor] = {}

    def _get_mod(L: int, name: str):
        layer = engine.layers[L]
        if name == "in_proj_qkv":
            return layer.linear_attn.in_proj_qkv
        if name == "in_proj_z":
            return layer.linear_attn.in_proj_z
        if name == "out_proj":
            return layer.linear_attn.out_proj
        if name == "q_proj":
            return layer.self_attn.q_proj
        if name == "o_proj":
            return layer.self_attn.o_proj
        if name == "ahc_down":
            return layer.attn_hyper_connection.input_mix_weight_down
        if name == "ahc_up":
            return layer.attn_hyper_connection.input_mix_weight_up
        if name == "mhc_down":
            return layer.mlp_hyper_connection.input_mix_weight_down
        if name == "mhc_up":
            return layer.mlp_hyper_connection.input_mix_weight_up
        raise KeyError(name)

    all_targets: List[Tuple[int, str]] = []
    for L in range(R):
        layer = engine.layers[L]
        if layer.layer_type == "linear_attention":
            names = ("in_proj_qkv", "in_proj_z", "out_proj", "ahc_down", "ahc_up", "mhc_down", "mhc_up")
        else:
            names = ("q_proj", "o_proj", "ahc_down", "ahc_up", "mhc_down", "mhc_up")
        for nm in names:
            all_targets.append((L, nm))
            orig_weights[(L, nm)] = _get_mod(L, nm).weight.data.detach().cpu().clone()

    def _restore_backbone() -> None:
        for (L, nm), w_cpu in orig_weights.items():
            _get_mod(L, nm).weight.data.copy_(w_cpu.to(dev, dtype=engine.dtype))

    @torch.no_grad()
    def _eval_live_backbone(label: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        ro = engine.forward_with_editor(ids_p, attention_mask=am_p, record_layers=())
        lg = ro["logits"][idx_ar, lp_t].float().cpu()
        s = score_variant_logits(lg, probes, engine.tokenizer)["summary"]
        replies: Dict[str, Any] = {}
        for pname, prompt in SOCRATIC_5_PROMPTS:
            pids = engine.tokenizer.encode(
                format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": prompt}]),
                add_special_tokens=False,
            )
            txt = engine.generate_greedy(pids, max_new_tokens=72)["text"]
            replies[pname] = {"text": txt, "rep4": round(_rep4(txt), 3)}
        return s, replies

    # Baseline non-vocab backbone params (`1.7872B`)
    base_bb_params = 1_787_200_000

    # Test 7 clean energy configurations across ALL 40 layers!
    # Tuple: (label, e_qkv_q, e_z, e_out, e_hc) where None = untouched full rank!
    bb_configs = [
        ("B0_Raw_1.787B", None, None, None, None),
        ("B1_E995_AttnOnly", 0.995, 0.995, 0.995, None),
        ("B2_E990_AttnOnly", 0.990, 0.990, 0.990, None),
        ("B3_E990_AttnHC995", 0.990, 0.990, 0.990, 0.995),
        ("B4_E975_AttnOnly", 0.975, 0.975, 0.975, None),
        ("B5_E975_AttnHC990", 0.975, 0.975, 0.975, 0.990),
        ("B6_E950_AttnOnly", 0.950, 0.950, 0.950, None),
        ("B7_E950_AttnHC980", 0.950, 0.950, 0.950, 0.980),
    ]

    bb_results: Dict[str, Any] = {}
    for cfg_name, e_qkv, e_z, e_out, e_hc in bb_configs:
        t_c = time.time()
        _restore_backbone()
        saved_by_grp: Dict[str, int] = {}
        ranks_by_grp: Dict[str, List[int]] = {}
        tot_saved = 0

        if e_qkv is not None:
            for L, nm in all_targets:
                eth = None
                if nm in ("in_proj_qkv", "q_proj"):
                    eth = e_qkv
                elif nm == "in_proj_z":
                    eth = e_z
                elif nm in ("out_proj", "o_proj"):
                    eth = e_out
                elif nm in ("ahc_down", "ahc_up", "mhc_down", "mhc_up"):
                    eth = e_hc
                if eth is None:
                    continue
                mod = _get_mod(L, nm)
                W = mod.weight.data
                if nm in ("in_proj_qkv", "in_proj_z", "q_proj"):
                    B_f, A_f, st = factorize_weighted_from_input_cov(W, C_a_half[L], eth)
                elif nm in ("out_proj", "o_proj"):
                    B_f, A_f, st = factorize_weighted_from_output_cov(W, cov_o_out[L], eth)
                elif nm == "ahc_down":
                    B_f, A_f, st = factorize_weighted_from_output_cov(W, cov_ahc_down_y[L], eth)
                elif nm == "ahc_up":
                    B_f, A_f, st = factorize_weighted_from_input_cov(W, C_ahc_up_half[L], eth)
                elif nm == "mhc_down":
                    B_f, A_f, st = factorize_weighted_from_output_cov(W, cov_mhc_down_y[L], eth)
                else:
                    B_f, A_f, st = factorize_weighted_from_input_cov(W, C_mhc_up_half[L], eth)
                if B_f is not None and A_f is not None:
                    mod.weight.data.copy_((B_f @ A_f).to(dev, dtype=engine.dtype))
                sv = int(st["raw_p"] - st["kept_p"])
                tot_saved += sv
                saved_by_grp[nm] = saved_by_grp.get(nm, 0) + sv
                ranks_by_grp.setdefault(nm, []).append(int(st["r"]))

        new_bb_B = round((base_bb_params - tot_saved) / 1e9, 4)
        saved_B = round(tot_saved / 1e9, 4)
        s, reps = _eval_live_backbone(cfg_name)
        mean_r4 = round(sum(v["rep4"] for v in reps.values()) / max(len(reps), 1), 3)
        grp_summary = {
            k: {
                "saved_M": round(v / 1e6, 1),
                "mean_r": round(sum(ranks_by_grp[k]) / len(ranks_by_grp[k]), 1),
                "min_r": min(ranks_by_grp[k]),
                "max_r": max(ranks_by_grp[k]),
            }
            for k, v in saved_by_grp.items()
        }
        bb_results[cfg_name] = {
            "backbone_B": new_bb_B,
            "saved_B": saved_B,
            "time_s": round(time.time() - t_c, 1),
            "mean_rep4": mean_r4,
            "probe_summary": s,
            "socratic_replies": reps,
            "group_savings": grp_summary,
        }
        print(
            f"  [{cfg_name:18s} | bb={new_bb_B:.3f}B (-{saved_B:.3f}B!) | {time.time()-t_c:4.1f}s] "
            f"Ded={s['deduction']['choice_acc']*100:3.0f}% CF={s['counterfactual']['choice_acc']*100:3.0f}% "
            f"Code={s['code_state']['choice_acc']*100:3.0f}% | REAS={s['overall_reasoning']['choice_acc']*100:3.0f}% "
            f"(p={s['overall_reasoning']['mean_prob']:.2f}, col={s['overall_reasoning']['top1_collapse_rate']*100:2.0f}%) "
            f"| rep4={mean_r4:.3f}",
            flush=True,
        )
        if grp_summary:
            g_str = " | ".join(f"{k}:-{v['saved_M']:.0f}M(r={v['mean_r']:.0f})" for k, v in grp_summary.items())
            print(f"      savings: {g_str}", flush=True)
        for pn in ("Seating", "Nerva", "Python_7x2", "Python_Slice"):
            snip = reps[pn]["text"].replace("\n", " / ")[:125]
            print(f"      [{pn:12s}] {snip}", flush=True)

    # Restore pristine backbone and free Part 1 covariances cleanly!
    _restore_backbone()
    del orig_weights, cov_a_in, cov_o_out, cov_ahc_down_y, cov_ahc_up_x, cov_mhc_down_y, cov_mhc_up_x
    del C_a_half, C_ahc_up_half, C_mhc_up_half
    torch.cuda.empty_cache()

    # =====================================================================
    # PART 2: `M7` WIDTH (`M=3584 -> 8192`) + SOBOLEV (`beta=0/2/4`) ON L04 & L15!
    # =====================================================================
    print("\n=== PART 2: `M7` (`Raw Top-8`, `p_top8`) WIDTH x SOBOLEV (`beta=0/2/4`) x SWEEPS ON L04 & L15 ===", flush=True)
    target_Ls = (4, 15)
    x_tr_L: Dict[int, List[torch.Tensor]] = {L: [] for L in target_Ls}
    x_va_L: Dict[int, List[torch.Tensor]] = {L: [] for L in target_Ls}
    x_od_L: Dict[int, List[torch.Tensor]] = {L: [] for L in target_Ls}
    y_od_L: Dict[int, List[torch.Tensor]] = {L: [] for L in target_Ls}
    tid_tr_list: List[torch.Tensor] = []
    tid_va_list: List[torch.Tensor] = []

    for i0 in range(0, B, 32):
        i1 = min(i0 + 32, B)
        ib, ab = ids_all[i0:i1].to(dev), am_all[i0:i1].to(dev)
        ro = engine.forward_with_editor(ib, attention_mask=ab, record_layers=target_Ls)
        for k in range(i1 - i0):
            gi = i0 + k
            nv = int(am_all[gi].sum().item())
            st = min(int(args.skip_sink), nv)
            if nv <= st:
                continue
            if gi < n_tr_d:
                tid_tr_list.append(ids_all[gi, st:nv])
                for L in target_Ls:
                    x_tr_L[L].append(ro["m_in"][L][k, st:nv].float().cpu())
            elif gi < n_tr_d + n_va_d:
                tid_va_list.append(ids_all[gi, st:nv])
                for L in target_Ls:
                    x_va_L[L].append(ro["m_in"][L][k, st:nv].float().cpu())
            else:
                for L in target_Ls:
                    x_od_L[L].append(ro["m_in"][L][k, st:nv].float().cpu())
                    y_od_L[L].append(ro["moe_out"][L][k, st:nv].float().cpu())
        del ro
    torch.cuda.empty_cache()

    gop_tr = GroupCenterOp(torch.cat(tid_tr_list, dim=0).to(dev))
    gop_va = GroupCenterOp(torch.cat(tid_va_list, dim=0).to(dev))

    # Unseen reasoning body & decision token states on L04 & L15
    is_rb = torch.zeros((Bp, Tp), dtype=torch.bool)
    is_rd = torch.zeros((Bp, Tp), dtype=torch.bool)
    for i, (s, pr) in enumerate(zip(p_toks, probes)):
        if pr["axis"] != "trivia_trap":
            if len(s) > 5:
                is_rb[i, 4 : len(s) - 1] = True
            is_rd[i, len(s) - 1] = True
    ro_p = engine.forward_with_editor(ids_p, attention_mask=am_p, record_layers=target_Ls)
    x_rb_L = {L: ro_p["m_in"][L][is_rb].float().to(dev) for L in target_Ls}
    x_rd_L = {L: ro_p["m_in"][L][is_rd].float().to(dev) for L in target_Ls}
    y_rb_L = {L: ro_p["moe_out"][L][is_rb].float().to(dev) for L in target_Ls}
    y_rd_L = {L: ro_p["moe_out"][L][is_rd].float().to(dev) for L in target_Ls}
    del ro_p
    torch.cuda.empty_cache()

    m7_res: Dict[str, Any] = {}
    for L in target_Ls:
        x_tr = torch.cat(x_tr_L[L], dim=0).to(dev)
        x_va = torch.cat(x_va_L[L], dim=0).to(dev)
        x_od = torch.cat(x_od_L[L], dim=0).to(dev)
        y_od = torch.cat(y_od_L[L], dim=0).to(dev)
        x_rb, x_rd, y_rb, y_rd = x_rb_L[L], x_rd_L[L], y_rb_L[L], y_rd_L[L]
        del x_tr_L[L], x_va_L[L], x_od_L[L], y_od_L[L]

        chunks_L = _dequant_chunks(engine.moe_nf4[L], dev)
        rw_L = engine.layers[L].mlp.gate.weight
        rw_f = rw_L.float()
        tfn = lambda xi: eval_chunks_mode(chunks_L, xi, rw_L, "top8", 1.0, None, 1.0)
        y_tr, y_va = tfn(x_tr), tfn(x_va)
        mu_L, S_half_L = build_river_geometry(x_tr)

        p_tr = router_top8_probs(x_tr, rw_f)
        inv_r = 1.0 / float(p_tr.pow(2).mean().sqrt().clamp_min(1e-6).item())
        pr_tr = p_tr * inv_r
        pr_va = router_top8_probs(x_va, rw_f) * inv_r
        pr_od = router_top8_probs(x_od, rw_f) * inv_r
        pr_rb = router_top8_probs(x_rb, rw_f) * inv_r
        pr_rd = router_top8_probs(x_rd, rw_f) * inv_r

        def _mk_p(xi: torch.Tensor) -> torch.Tensor:
            return router_top8_probs(xi, rw_f) * inv_r

        def _st_std(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            xe = draw_weight_anchored_river_batch(x_tr, mu_L, S_half_L, n_local=32768, n_global=8192, sigma_local=0.25, seed=41000 + L * 100 + sw)
            return xe, _mk_p(xe), tfn(xe)

        def _st_sob(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, GroupCenterOp]:
            xe = draw_weight_anchored_river_batch(x_tr, mu_L, S_half_L, n_local=32768, n_global=8192, sigma_local=0.25, seed=41000 + L * 100 + sw)
            return xe, _mk_p(xe), tfn(xe), GroupCenterOp(torch.arange(int(xe.shape[0]), device=dev))

        G_big, U_big, R_big = select_top_swiglu_full256_init(chunks_L, x_tr[:4096], p_tr[:4096], M=8192, mirror_cap=0.0)
        R_big = R_big * (1.0 / inv_r)
        del p_tr

        print(f"\n  --- LAYER L{L:02d} (Raw 35B Top-8 Target, `p_top8` Full256 Router) ---", flush=True)
        configs_m7 = [
            ("A0_M7_M3584_STD_Sw5", 3584, 0.0, 5),
            ("A1_M7_M3584_SOB4_Sw5", 3584, 4.0, 5),
            ("A2_M7_M8192_STD_Sw5", 8192, 0.0, 5),
            ("A3_M7_M8192_SOB4_Sw5", 8192, 4.0, 5),
            ("A4_M7_M8192_SOB2_Sw8", 8192, 2.0, 8),
        ]
        for nm, M_c, beta, n_sw in configs_m7:
            tc = time.time()
            if beta > 0.0:
                fit = fit_uniswiglu_sobolev(
                    x_tr, pr_tr, y_tr, gop_tr, x_va, pr_va, y_va, gop_va,
                    G_big[:M_c].clone(), U_big[:M_c].clone(), R_big[:M_c].clone(),
                    beta=beta, mirror_cap=0.0, n_sweeps=n_sw, n_cg=6, extra_batch_fn=_st_sob, chunk_n=8192,
                )
            else:
                fit = fit_uniswiglu_fast_tc(
                    x_tr, pr_tr, y_tr, x_va, pr_va, y_va,
                    G_big[:M_c].clone(), U_big[:M_c].clone(), R_big[:M_c].clone(),
                    mirror_cap=0.0, n_sweeps=n_sw, n_cg=6, extra_batch_fn=_st_std, chunk_n=8192,
                )
            po = _eval_uniswiglu_chunks(x_od, pr_od, fit["G"], fit["U"], fit["R"], fit["D_mat"], fit["w0"], mirror_cap=0.0)
            prb = _eval_uniswiglu_chunks(x_rb, pr_rb, fit["G"], fit["U"], fit["R"], fit["D_mat"], fit["w0"], mirror_cap=0.0)
            prd = _eval_uniswiglu_chunks(x_rd, pr_rd, fit["G"], fit["U"], fit["R"], fit["D_mat"], fit["w0"], mirror_cap=0.0)
            mo = eval_field_metrics(y_od, po)
            mrb = eval_field_metrics(y_rb, prb)
            mrd = eval_centered_metrics(y_rd, prd)
            dt_s = time.time() - tc
            m7_res[f"L{L:02d}_{nm}"] = {
                "M": M_c, "beta": beta, "n_sweeps": n_sw, "time_s": round(dt_s, 1),
                "cal_ood_r2": round(float(mo["r2"]), 4), "cal_ood_cos": round(float(mo["cos"]), 4),
                "cal_ood_rms": round(float(mo["rms_ratio"]), 3),
                "reas_body_r2": round(float(mrb["r2"]), 4),
                "reas_dec_r2": mrd["r2"], "reas_dec_dCos": mrd["cos_delta"],
            }
            print(
                f"    [{nm:22s} ({dt_s:4.1f}s)] CalOOD={mo['r2']:.4f} (rms={mo['rms_ratio']:.3f}) | "
                f"Body={mrb['r2']:.4f} | ReasDec(R2={mrd['r2']:.4f}, dCos={mrd['cos_delta']:.4f})",
                flush=True,
            )
            del fit, po, prb, prd
            torch.cuda.empty_cache()

        del chunks_L, G_big, U_big, R_big, x_tr, x_va, x_od, y_tr, y_va, y_od
        torch.cuda.empty_cache()

    payload = {
        "phase": "iter41_backbone_svd_and_m7_sobolev_xray",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "part1_backbone_compression": bb_results,
        "part2_m7_sobolev_scaling": m7_res,
    }
    out_p = out_dir / "iter41_backbone_svd_and_m7_sobolev_xray.json"
    _atomic_json_save(payload, out_p)
    print(f"\n[iter41] COMPLETE in {(time.time()-t0)/60.0:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
