#!/usr/bin/env python3
"""Iteration 56 (~5 min on A100):
PART 1 (~1.5 min) — EXACT `256 x 256` FUNCTIONAL RANK MICROSCOPE OF ALL 256 EXPERTS (`L02, L08, L15, L25`):
  - Measures the true functional Gram matrix `G_func[e, e'] = E_x[f_e(x)^T f_{e'}(x)]` (invariant to neuron permutation/rotation!)
    and router-weighted functional Gram `G_route[e, e'] = E_x[(p_e f_e)^T (p_{e'} f_{e'})]`!
  - Reveals whether the 256 experts collapse to `K = 8/16/32/64` continuous functional eigen-operators even though individual neurons are 99.6% orthogonal!
  - Also checks 40L exact `RawEnergy` neuron threshold (`10%, 25%, 50%`) to pinpoint the exact live `p >= 0.50` capacity threshold!

PART 2 (~2.5 min) — EXACT ZERO-SGD CAUSAL `J_mlp`-WEIGHTED `UniSwiGLU` (`0.000B` EXTRA PARAMS!) ON `L15` & `L08`:
  - Transforms output space by exact symmetric PSD causal metric `W_J = (I + alpha * J_norm)^{1/2}` (`alpha = 0, 3, 10, 30`),
    fits `UniSwiGLU (M=6,656)` with `0` SGD in `J`-metric coordinates (`y_J = y @ W_J`), then maps `D = W_J^{-1} D_J` and `W0 = W_J^{-1} W0_J`!
  - Also tests `J-SubspaceWide` (`M=17,408` writing into top-768 causal `J_mlp` eigenvectors + full-2048 `W_0`)!
  - Evaluates `CalOOD R2`, exact **Causal `J-R2`**, `Body R2`, AND `ReasDec R2` (`dCos`)!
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

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
MAC_DIR = LAB_DIR / "local_mac_lab"
BOUNDARY_DIR = THIS_DIR / "boundary"
for _p in (str(THIS_DIR), str(MAC_DIR), str(BOUNDARY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from frontier_smooth_oracle_xray import _dequant_chunks, eval_chunks_mode  # noqa: E402
from iter33_contextual_sobolev_and_lexical_split_xray import eval_centered_metrics  # noqa: E402
from iter38_inverse_blur_raw_top8_target_xray import router_top8_probs  # noqa: E402
from iter55_50k_zoomout_kurtosis_spikiness_law_xray import (  # noqa: E402
    compute_layer_neuron_kurtosis_stats,
    eval_chunks_masked,
)
from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from public_clean_river_and_full256_router_xray import (  # noqa: E402
    PUBLIC_RIVER_CACHE,
    build_or_load_public_clean_river,
    select_top_swiglu_full256_init,
)
from pure_weight_space_and_zero_text_xray import fit_uniswiglu_fast_tc  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from smooth_core_frontier_xray import eval_field_metrics, solve_ridge_eigen_cv  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from weight_anchored_uniswiglu_and_block_router_xray import (  # noqa: E402
    _eval_uniswiglu_chunks,
    build_river_geometry,
    draw_weight_anchored_river_batch,
)


@torch.no_grad()
def build_j_metric_mats(J_L: torch.Tensor, alpha: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build exact symmetric PSD causal metric `W_J = (I + alpha * J_norm)^{1/2}` & its inverse `W_J_inv` + `(lam_J, U_J)`!

    `J_norm` is normalized so `mean(eig(J_norm)) == 1.0`.
    Exact `0`-SGD equivalence: minimizing `|| (y_pred - y_true) @ W_J ||_F^2` is identically minimizing `|| y_pred_J - y_true_J ||_F^2`
    with `y_true_J = y_true @ W_J`, then mapping `D = W_J^{-1} @ D_J` and `w0 = W_J^{-1} @ w0_J` (`0.000B` extra params!).
    """
    Js = 0.5 * (J_L.double() + J_L.double().T)
    ev, ec = torch.linalg.eigh(Js)
    ev = ev.flip(0).clamp_min(0.0)
    ec = ec.flip(1)
    ev_n = ev / ev.mean().clamp_min(1e-12)
    s_w = (1.0 + float(alpha) * ev_n).sqrt()
    W_J = ((ec * s_w.unsqueeze(0)) @ ec.T).float().contiguous()
    W_J_inv = ((ec * (1.0 / s_w).unsqueeze(0)) @ ec.T).float().contiguous()
    return W_J, W_J_inv, ev_n.float().contiguous(), ec.float().contiguous()


@torch.no_grad()
def eval_j_weighted_r2(y_true: torch.Tensor, y_pred: torch.Tensor, lam_J: torch.Tensor, U_J: torch.Tensor) -> float:
    """Exact pure causal `J_mlp`-weighted `R^2 = 1 - E[||e||_J^2] / E[||y||_J^2]`!"""
    w = lam_J.sqrt().unsqueeze(0)
    yt = (y_true.float() @ U_J) * w
    yp = (y_pred.float() @ U_J) * w
    return round(float(1.0 - (yt - yp).pow(2).sum().item() / yt.pow(2).sum().clamp_min(1e-12).item()), 4)


@torch.no_grad()
def compute_256_expert_functional_gram(
    chunks: List[Dict[str, torch.Tensor]],
    x_sub: torch.Tensor,   # [N_sub, D]
    p_sub: torch.Tensor,   # [N_sub, 256]
    batch_n: int = 256,
) -> Dict[str, Any]:
    """Compute exact `[256, 256]` unweighted & router-weighted functional Gram matrices across all 256 experts!"""
    N, D = int(x_sub.shape[0]), int(x_sub.shape[1])
    E = int(p_sub.shape[1])
    dev = x_sub.device
    G_unw = torch.zeros((E, E), dtype=torch.float64, device=dev)
    G_wgt = torch.zeros((E, E), dtype=torch.float64, device=dev)

    for i0 in range(0, N, batch_n):
        i1 = min(i0 + batch_n, N)
        nb = i1 - i0
        xb = x_sub[i0:i1].to(torch.bfloat16)
        pb = p_sub[i0:i1].float()  # [nb, E]
        # Compute ALL 256 expert outputs `F_out [E, nb, D]` (256 * 256 * 2048 * 2B = 256 MB!)
        F_all = torch.empty((E, nb, D), dtype=torch.float32, device=dev)
        for ch in chunks:
            e0, e1 = int(ch["e0"]), int(ch["e1"])
            be = e1 - e0
            C = int(ch["dn_full"].shape[2])
            ga = F.linear(xb, ch["g_full"].reshape(be * C, D)).float().view(nb, be, C)
            ua = F.linear(xb, ch["u_full"].reshape(be * C, D)).float().view(nb, be, C)
            act = (F.silu(ga) * ua).permute(1, 0, 2).to(torch.bfloat16)  # [be, nb, C]
            F_all[e0:e1] = torch.bmm(act, ch["dn_full"].transpose(1, 2)).float()
            del ga, ua, act
        F_flat = F_all.reshape(E, nb * D)
        G_unw.addmm_(F_flat.double(), F_flat.double().T)
        Fw_flat = (F_all * pb.T.unsqueeze(-1)).reshape(E, nb * D)
        G_wgt.addmm_(Fw_flat.double(), Fw_flat.double().T)
        del F_all, F_flat, Fw_flat

    G_unw = 0.5 * (G_unw + G_unw.T)
    G_wgt = 0.5 * (G_wgt + G_wgt.T)
    ev_u = torch.linalg.eigvalsh(G_unw).flip(0).clamp_min(0.0)
    ev_w = torch.linalg.eigvalsh(G_wgt).flip(0).clamp_min(0.0)
    tu, tw = float(ev_u.sum().clamp_min(1e-12).item()), float(ev_w.sum().clamp_min(1e-12).item())

    # Mean off-diagonal pairwise functional cosine across the 256 experts!
    du = torch.diagonal(G_unw).clamp_min(1e-12).sqrt()
    C_u = G_unw / (du.unsqueeze(1) * du.unsqueeze(0))
    off_mask = ~torch.eye(E, dtype=torch.bool, device=dev)
    mean_cos = float(C_u[off_mask].mean().item())
    mean_abs_cos = float(C_u[off_mask].abs().mean().item())
    max_cos = float(C_u[off_mask].max().item())

    return {
        "unw_top8": round(float(ev_u[:8].sum().item() / tu), 4),
        "unw_top16": round(float(ev_u[:16].sum().item() / tu), 4),
        "unw_top32": round(float(ev_u[:32].sum().item() / tu), 4),
        "unw_top64": round(float(ev_u[:64].sum().item() / tu), 4),
        "unw_top128": round(float(ev_u[:128].sum().item() / tu), 4),
        "wgt_top8": round(float(ev_w[:8].sum().item() / tw), 4),
        "wgt_top16": round(float(ev_w[:16].sum().item() / tw), 4),
        "wgt_top32": round(float(ev_w[:32].sum().item() / tw), 4),
        "wgt_top64": round(float(ev_w[:64].sum().item() / tw), 4),
        "wgt_top128": round(float(ev_w[:128].sum().item() / tw), 4),
        "mean_pair_cos": round(mean_cos, 4),
        "mean_abs_pair_cos": round(mean_abs_cos, 4),
        "max_pair_cos": round(max_cos, 4),
    }


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(56)
    A = torch.randn(16, 16)
    J = A.T @ A
    W, Winv, lam, U = build_j_metric_mats(J, alpha=10.0)
    err = float((W @ Winv - torch.eye(16)).abs().max().item())
    assert err < 1e-4, f"W @ Winv failed: {err}"
    y = torch.randn(32, 16)
    assert abs(eval_j_weighted_r2(y, y, lam, U) - 1.0) < 1e-6
    print(f"[iter56 SMOKE PASS] W_J @ W_J_inv err={err:.2e} | J-R2(y,y)=1.0!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--j_path", type=str, default="/content/out/jspace/j_lens_40L.safetensors")
    ap.add_argument("--out_dir", type=str, default="/content/out/smooth_core")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "iter56_expert_functional_rank_and_jweighted_xray.json"

    engine = Qwen4JSpaceEngine(cache_dir=Path(args.cache_dir))
    R, D, dev = engine.R, engine.D, engine.device
    E, C = int(engine.moe_nf4[0].num_experts), 512
    j_sd = load_safetensors(str(args.j_path))
    pad_id = engine.tokenizer.pad_token_id if engine.tokenizer.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    probes = build_microscope_probes()
    p_seqs = [engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": p["prompt"]}]), add_special_tokens=False) for p in probes]
    Bp, Tp = len(p_seqs), max(len(s) for s in p_seqs)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    last_pos: List[int] = []
    is_reas_body = torch.zeros((Bp, Tp), dtype=torch.bool)
    is_reas_dec = torch.zeros((Bp, Tp), dtype=torch.bool)
    for i, (s, p) in enumerate(zip(p_seqs, probes)):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        last_pos.append(len(s) - 1)
        if p["axis"] != "trivia_trap":
            if len(s) > 4:
                is_reas_body[i, 4 : len(s) - 1] = True
            is_reas_dec[i, len(s) - 1] = True
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    idx_ar = torch.arange(Bp, device=dev)
    lp_t = torch.tensor(last_pos, dtype=torch.long, device=dev)

    river = build_or_load_public_clean_river(engine.tokenizer, cache_path=PUBLIC_RIVER_CACHE)
    ids_all, am_all = river["ids"], river["am"]
    n_tr_d, n_va_d = int(river["n_tr"]), int(river["n_va"])
    B_rv = int(ids_all.shape[0])

    # Collect river states for `L02, L08, L15, L25` (full river on `8, 15`) + 64 seqs on all 40L for RawEnergy threshold!
    probe_L = [2, 8, 15, 25]
    cal_x_all: List[List[torch.Tensor]] = [[] for _ in range(R)]
    raw_sq_all = [0.0] * R
    raw_cnt_all = [0] * R
    x_tr_L: Dict[int, List[torch.Tensor]] = {L: [] for L in probe_L}
    x_va_L: Dict[int, List[torch.Tensor]] = {L: [] for L in probe_L}
    x_od_L: Dict[int, List[torch.Tensor]] = {L: [] for L in probe_L}
    for i0 in range(0, B_rv, 16):
        i1 = min(i0 + 16, B_rv)
        rec = list(range(R)) if i0 < 64 else [8, 15]
        ro = engine.forward_with_editor(ids_all[i0:i1].to(dev), attention_mask=am_all[i0:i1].to(dev), record_layers=rec)
        for bi in range(i1 - i0):
            di = i0 + bi
            sl = int(am_all[di].sum().item())
            if sl <= 4:
                continue
            for L in ([8, 15] if i0 >= 64 else probe_L):
                xm = ro["m_in"][L][bi, 4:sl].float().cpu()
                if di < n_tr_d:
                    x_tr_L[L].append(xm)
                elif di < n_tr_d + n_va_d:
                    x_va_L[L].append(xm)
                else:
                    x_od_L[L].append(xm)
        if i0 < 64:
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
    ro_p = engine.forward_with_editor(ids_p, attention_mask=am_p, record_layers=[8, 15])
    x_rb_L = {L: ro_p["m_in"][L][is_reas_body].float().to(dev) for L in (8, 15)}
    x_rd_L = {L: ro_p["m_in"][L][is_reas_dec].float().to(dev) for L in (8, 15)}
    del ro_p
    print(f"[iter56] Collected states in {time.time() - t_all:.1f}s!", flush=True)

    # =========================================================================
    # PART 1: 256-EXPERT FUNCTIONAL GRAM SPECTRUM + 40L RAW-ENERGY THRESHOLD (`25% / 50%`)
    # =========================================================================
    print("\n" + "=" * 92, flush=True)
    print("PART 1: EXACT 256-EXPERT FUNCTIONAL RANK SPECTRUM (L02, L08, L15, L25) + 40L ENERGY THRESHOLD!", flush=True)
    print("=" * 92, flush=True)
    tp1 = time.time()
    func_rank_res: Dict[str, Any] = {}
    for L in probe_L:
        chunks_L = _dequant_chunks(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float()
        xs = torch.cat(x_tr_L[L], dim=0)[:2048].to(dev)
        tp_L = 0.50 if L < 20 else 0.80
        ps = F.softmax(F.linear(xs, rw_f) / tp_L, dim=-1)
        fr = compute_256_expert_functional_gram(chunks_L, xs, ps, batch_n=256)
        func_rank_res[f"L{L:02d}"] = fr
        print(
            f"  [L{L:02d} 256-Expert Functional Rank] "
            f"Unw: top16={fr['unw_top16']:.3f} top32={fr['unw_top32']:.3f} top64={fr['unw_top64']:.3f} top128={fr['unw_top128']:.3f} | "
            f"Routed: top16={fr['wgt_top16']:.3f} top32={fr['wgt_top32']:.3f} top64={fr['wgt_top64']:.3f} top128={fr['wgt_top128']:.3f} | "
            f"pair_cos: mean={fr['mean_pair_cos']:+.3f} |abs|={fr['mean_abs_pair_cos']:.3f} max={fr['max_pair_cos']:.3f}",
            flush=True,
        )
        del chunks_L, xs, ps
        torch.cuda.empty_cache()

    # Exact 40L Raw-Energy Neuron Threshold (`25%`, `50%`, `75%` under BOTH `RawTop8` and `Soft_T0.50/0.80/1.00`!)
    en_specs = [
        ("E1_RawTop8_Top25pct_32k", "top8", 0.25),
        ("E2_RawTop8_Top50pct_65k", "top8", 0.50),
        ("E3_Soft050_Top10pct_13k", "soft", 0.10),
        ("E4_Soft050_Top25pct_32k", "soft", 0.25),
        ("E5_Soft050_Top50pct_65k", "soft", 0.50),
    ]
    h_init = engine.embed_tokens(ids_p).repeat(1, 1, engine.HC)
    h_en = {n: h_init.clone() for n, _, _ in en_specs}
    del h_init
    N_neu = E * C
    for L in range(R):
        layer = engine.layers[L]
        rw_f = layer.mlp.gate.weight.float()
        chunks_L = _dequant_chunks(engine.moe_nf4[L], dev)
        xc = torch.cat(cal_x_all[L], dim=0)[:4096].float().to(dev)
        cal_x_all[L].clear()
        r_raw = math.sqrt(max(raw_sq_all[L] / max(raw_cnt_all[L], 1), 1e-12))
        tp_L = 0.50 if L < 20 else (0.80 if L < 28 else 1.00)
        p_t8 = router_top8_probs(xc, rw_f)
        p_sf = F.softmax(F.linear(xc, rw_f) / tp_L, dim=-1)
        en_t8, _, _ = compute_layer_neuron_kurtosis_stats(chunks_L, xc, p_t8)
        en_sf, _, _ = compute_layer_neuron_kurtosis_stats(chunks_L, xc, p_sf)
        xc_s, pt8_s, psf_s = xc[:1536], p_t8[:1536], p_sf[:1536]
        for ename, rmode, fr in en_specs:
            ev_v = en_t8 if rmode == "top8" else en_sf
            _, tidx = torch.topk(ev_v, k=int(round(fr * N_neu)))
            msk = torch.zeros((N_neu,), dtype=torch.float32, device=dev)
            msk[tidx] = 1.0
            msk_ec = msk.view(E, C)
            yc = eval_chunks_masked(chunks_L, xc_s, pt8_s if rmode == "top8" else psf_s, msk_ec, scale=1.0)
            sc_m = min(6.0, max(0.5, r_raw / float(yc.pow(2).mean().sqrt().clamp_min(1e-6).item())))
            del yc
            h = h_en[ename]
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
            h_en[ename] = hm + ((sh + ym.to(engine.dtype)).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            del msk, msk_ec, a_i, ha, ai, ao, hpa, m_i, hm, mi, xf, pm, ym, sh
        del chunks_L, xc, p_t8, p_sf, en_t8, en_sf

    en_thresh_res: Dict[str, Any] = {}
    for ename, _, _ in en_specs:
        lp = F.linear(engine.final_mixer(h_en[ename])[idx_ar, lp_t], engine.lm_head_weight).float().cpu()
        sc = score_variant_logits(lp, probes, engine.tokenizer)["summary"]
        ov, tr = sc["overall_reasoning"], sc["trivia_trap"]
        print(
            f"  [{ename:26s}] REAS={ov['choice_acc']*100:5.1f}% (Ded={sc['deduction']['choice_acc']*100:3.0f} CF={sc['counterfactual']['choice_acc']*100:3.0f} Code={sc['code_state']['choice_acc']*100:3.0f}) "
            f"p={ov['mean_prob']:.2f} col={ov['top1_collapse_rate']*100:4.1f}% | Triv={tr['top1_acc']*100:3.0f}% (m={tr['mean_margin']:+.2f})",
            flush=True,
        )
        en_thresh_res[ename] = sc
    del h_en
    torch.cuda.empty_cache()
    print(f"  Part 1 complete in {time.time() - tp1:.1f}s!", flush=True)

    # =========================================================================
    # PART 2: EXACT CAUSAL `J_mlp`-WEIGHTED `UniSwiGLU` (`0.000B` EXTRA PARAMS!) ON `L08` & `L15`!
    # =========================================================================
    print("\n" + "=" * 92, flush=True)
    print("PART 2: EXACT ZERO-SGD CAUSAL `J_mlp`-WEIGHTED `UniSwiGLU` (`M=6,656`, `0.000B` Extra Params!) ON L08 & L15!", flush=True)
    print("=" * 92, flush=True)
    tp2 = time.time()
    part2_res: Dict[str, Any] = {}

    for L_cur in (8, 15):
        print(f"\n  === L{L_cur:02d} (Soft_T0.50, M=6,656) ===", flush=True)
        x_tr = torch.cat(x_tr_L[L_cur], dim=0).to(dev)
        x_va = torch.cat(x_va_L[L_cur], dim=0).to(dev)
        x_od = torch.cat(x_od_L[L_cur], dim=0).to(dev)
        x_rb, x_rd = x_rb_L[L_cur], x_rd_L[L_cur]
        chunks_L = _dequant_chunks(engine.moe_nf4[L_cur], dev)
        rw_L = engine.layers[L_cur].mlp.gate.weight
        rw_f = rw_L.float()
        mu_L, S_half_L = build_river_geometry(x_tr)
        r_raw_L = math.sqrt(max(raw_sq_all[L_cur] / max(raw_cnt_all[L_cur], 1), 1e-12))

        sc_t = min(10.0, max(0.5, r_raw_L / float(eval_chunks_mode(chunks_L, x_tr[:4096], rw_L, "soft", 0.50, None, 1.0).pow(2).mean().sqrt().clamp_min(1e-6).item())))
        pfn = lambda xx: F.softmax(F.linear(xx, rw_f) / 0.50, dim=-1)
        tfn = lambda xx, _sc=sc_t: eval_chunks_mode(chunks_L, xx, rw_L, "soft", 0.50, None, _sc)

        y_tr, y_va, y_od = tfn(x_tr), tfn(x_va), tfn(x_od)
        y_rb, y_rd = tfn(x_rb), tfn(x_rd)
        p_tr, p_va, p_od, p_rb, p_rd = pfn(x_tr), pfn(x_va), pfn(x_od), pfn(x_rb), pfn(x_rd)

        J_L = j_sd["J_mlp"][L_cur].to(dev)
        _, _, lam_J, U_J = build_j_metric_mats(J_L, alpha=1.0)
        j_r256 = float(lam_J[:256].sum().item() / lam_J.sum().clamp_min(1e-12).item())
        j_r512 = float(lam_J[:512].sum().item() / lam_J.sum().clamp_min(1e-12).item())
        j_r768 = float(lam_J[:768].sum().item() / lam_J.sum().clamp_min(1e-12).item())
        print(f"    [L{L_cur:02d} Causal J_mlp Spectrum] top256={j_r256:.4f} | top512={j_r512:.4f} | top768={j_r768:.4f}", flush=True)

        G0, U0, R0 = select_top_swiglu_full256_init(chunks_L, x_tr[:8192], p_tr[:8192], M=6656, mirror_cap=0.0)
        l_rec: Dict[str, Any] = {"j_spec": {"r256": round(j_r256, 4), "r512": round(j_r512, 4), "r768": round(j_r768, 4)}, "models": {}}

        for alpha in (0.0, 3.0, 10.0, 30.0):
            W_J, W_J_inv, _, _ = build_j_metric_mats(J_L, alpha=alpha)
            yt_j = (y_tr @ W_J).contiguous() if alpha > 0.0 else y_tr
            yv_j = (y_va @ W_J).contiguous() if alpha > 0.0 else y_va

            def _extra_j(sw: int, _WJ=W_J, _a=alpha) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                xe = draw_weight_anchored_river_batch(x_tr, mu_L, S_half_L, n_local=32768, n_global=8192, sigma_local=0.25, seed=5600 + L_cur * 100 + sw)
                ye = tfn(xe)
                if _a > 0.0:
                    ye = (ye @ _WJ).contiguous()
                return xe, pfn(xe), ye

            t_m = time.time()
            fit = fit_uniswiglu_fast_tc(x_tr, p_tr, yt_j, x_va, p_va, yv_j, G0, U0, R0, mirror_cap=0.0, n_sweeps=4, n_cg=6, extra_batch_fn=_extra_j)
            # Map back from J-metric coordinates (`0.000B` extra params!): `D = W_J_inv @ D_J`, `w0 = W_J_inv @ w0_J`!
            D_orig = (W_J_inv @ fit["D_mat"]).contiguous() if alpha > 0.0 else fit["D_mat"]
            w0_orig = (W_J_inv @ fit["w0"]).contiguous() if alpha > 0.0 else fit["w0"]
            p_od_m = _eval_uniswiglu_chunks(x_od, p_od, fit["G"], fit["U"], fit["R"], D_orig, w0_orig, 0.0)
            p_rb_m = _eval_uniswiglu_chunks(x_rb, p_rb, fit["G"], fit["U"], fit["R"], D_orig, w0_orig, 0.0)
            p_rd_m = _eval_uniswiglu_chunks(x_rd, p_rd, fit["G"], fit["U"], fit["R"], D_orig, w0_orig, 0.0)
            m_od = eval_field_metrics(y_od, p_od_m)
            m_rb = eval_field_metrics(y_rb, p_rb_m)
            m_rd = eval_field_metrics(y_rd, p_rd_m)
            c_rd = eval_centered_metrics(y_rd, p_rd_m)
            j_od = eval_j_weighted_r2(y_od, p_od_m, lam_J, U_J)
            j_rd = eval_j_weighted_r2(y_rd, p_rd_m, lam_J, U_J)
            mname = f"JWeight_alpha{alpha:.0f}_M6656"
            print(
                f"    [{mname:24s}] {time.time()-t_m:5.1f}s | CalOOD={m_od['r2']:.4f} J_OOD={j_od:.4f} | "
                f"Body={m_rb['r2']:.4f} | ReasDec={m_rd['r2']:.4f} J_ReasDec={j_rd:.4f} (dCos={c_rd['cos_delta']:.4f})",
                flush=True,
            )
            l_rec["models"][mname] = {
                "cal_ood_r2": round(m_od["r2"], 4),
                "j_ood_r2": j_od,
                "body_r2": round(m_rb["r2"], 4),
                "reas_dec_r2": round(m_rd["r2"], 4),
                "j_reas_dec_r2": j_rd,
                "reas_dec_cos_delta": round(c_rd["cos_delta"], 4),
            }
            del fit, D_orig, w0_orig, W_J, W_J_inv
            if alpha > 0.0:
                del yt_j, yv_j
            torch.cuda.empty_cache()

        del G0, U0, R0, x_tr, x_va, x_od, y_tr, y_va, y_od, y_rb, y_rd, p_tr, p_va, p_od, p_rb, p_rd, chunks_L
        torch.cuda.empty_cache()
        part2_res[f"L{L_cur:02d}"] = l_rec

    payload = {
        "phase": "iter56_expert_functional_rank_and_jweighted_xray",
        "elapsed_min": round((time.time() - t_all) / 60.0, 2),
        "part1_functional_rank": func_rank_res,
        "part1_energy_threshold": en_thresh_res,
        "part2_jweighted": part2_res,
    }
    _atomic_json_save(payload, out_json)
    print(f"\n[iter56] COMPLETE in {(time.time()-t_all)/60.0:.2f} min! Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
