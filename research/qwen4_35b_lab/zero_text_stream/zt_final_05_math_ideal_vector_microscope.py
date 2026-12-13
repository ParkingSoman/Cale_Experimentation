#!/usr/bin/env python3
"""ZT-Final 05 (~90s on A100-40GB):
MATHEMATICS-FIRST & DIRECTION-FIRST VECTOR MICROSCOPE (`0` Arbitrary Top-k! `0` Fitting! `0` SGD!)

Instead of slicing arbitrary top-k/top-r out of the spiky `T = 0.50` 256-expert lookup table,
we strip out the remaining spiky pieces ONE BY ONE analytically through a pure vector lens:

  - **PART 1 (25s) — DIRECTION-FIRST (`y_⊥` Tangential vs `y_∥` Radial) & MAGNITUDE-CAP SPLIT on `Poly2` (`83.3%`):**
      Splits every layer's kick `y(x) = y_∥(x) + y_⊥(x)` relative to incoming arrow `x` (and highway `h`):
        1. `Dir_PureTangential_y_perp`: ZERO radial stretching (`y_∥ = 0`), pure directional steering!
        2. `Dir_PureRadial_y_para`: ZERO tangential steering (`y_⊥ = 0`), pure magnitude push!
        3. `Dir_DampRadial_0p25 / 0p50`: keep 100% tangential `y_⊥`, damp radial `y_∥`!
        4. `Dir_SphereNorm_PreserveH`: exact hypersphere transport (`||h_after|| == ||h_before||`)!
        5. `Dir_SoftMagCap_1p5x / 2p0x`: smooth tanh magnitude ceiling on `||y(x)||` (clipping "faraway land" trivia spikes!)

  - **PART 2 (30s) — CRACKING THE `T = 1.5 / 2.0 / 3.0 / ∞` `'\n'`-COLLAPSE MYSTERY + SPINE-FREE UNROUTED `Poly2`:**
      Measures the exact vector anatomy of `T = 1.0, 1.5, 2.0, 3.0, ∞ (1/256 unrouted)` under `Poly2`:
        - Exact fraction of `y_unrouted` pointing along the layer's mean spine direction `μ_y` vs tangential `y_⊥` vs `'\n'` logit!
        - Tests gentle un-amplified scaling (`scale_mult ∈ {0.25, 0.50, 1.0}`), `TangentialOnly` on `T=2.0/3.0/∞`,
          and **Mean-Subtracted Zero-Sum Expert Steering** (`f_e(x) - f̄(x)` vs `f̄(x)` separated cleanly — curing the `16×` spine blowup!)

  - **PART 3 (25s) — SMOOTH POLYNOMIAL ROUTER (`0` `softmax`, `0` 256-BOX LOOKUP!) & PURE-WEIGHT LOW-RANK ROUTER SVD (`0` TOKENS!):**
      Tests replacing sharp `softmax(R x / 0.50)` inside `Poly2` (`L00..24`) with pure smooth mathematics:
        1. **Deg-1 Linear Direction Router (`ZERO softmax`!):** `p_e(x) = 1/256 + β (r̃_e · x̂)` (`β ∈ {0.02, 0.05, 0.10, 0.20}`)
           — Note: ALL 256 experts merge **100% ALGEBRAICALLY** into ONE holistic polynomial tensor (0 expert boxes!)
        2. **Deg-2 Smooth Quadratic Router (`ZERO softmax`!):** `p_e(x) ∝ (1 + β r̃_e·x̂ + 0.5 (β r̃_e·x̂)^2)` (strictly smooth deg-2!)
        3. **Pure-Weight Low-Rank Router SVD (`rank(R_L) ∈ {4, 8, 16, 32, 64, 128}`, LITERAL `0` TOKENS!):**
           How many directional compass axes does Qwen4's router actually need for `>= 80%` reasoning & `0%` trivia?!

  - **PART 4 (10s) — EXACT WEIGHT-SPACE RANK OF HOLISTIC MERGED OPERATORS (`W_lin = (1/256) Σ_e D_e U_e` & `R_L` SPECTRUM):**
      Pure 0-token singular value spectrum of `W_lin` and `R_L` across `L02, L10, L14, L22`!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
WS_ROOT = THIS_DIR.parent
for _p in (
    str(THIS_DIR),
    str(WS_ROOT / "local_mac_lab"),
    str(WS_ROOT / "geometry_canvas"),
    str(WS_ROOT / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_final_03_private_minilens_and_full2048_xray import BB_V2_CACHE, COVS_V2_CACHE  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import router_probs_any  # noqa: E402
from zt_iter71b_calm_microscope_of_Q_HalfA_and_continuous_Wlm_Wemb_flow import contrastive_cos  # noqa: E402
from zt_iter73b_10000x_nonstacking_6hop_and_routed_deg2_oracle_xray import fit_poly_to_capped_silu  # noqa: E402


@torch.no_grad()
def eval_chunks_with_custom_weights(
    chunks: List[Dict[str, torch.Tensor]],
    X: torch.Tensor,              # [N, D] fp32
    p_mat: torch.Tensor,          # [N, E] fp32 (ANY router weights — softmax, uniform, linear, deg-2, low-rank!)
    scale: float,
    poly_coeffs: Tuple[float, float, float],
) -> torch.Tensor:
    """Evaluate all 256 experts with `Poly2` and ANY weight matrix `p_mat [N, 256]` (`no_dc == 0.0`!)."""
    dev = X.device
    N, D = int(X.shape[0]), int(X.shape[1])
    a0, a1, a2 = poly_coeffs
    acc = torch.zeros((N, D), dtype=torch.float32, device=dev)
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        be = e1 - e0
        C = int(ch["dn_full"].shape[2])
        xb = X.to(ch["g_full"].dtype)
        g = F.linear(xb, ch["g_full"].reshape(be * C, D)).float().view(N, be, C)
        u = F.linear(xb, ch["u_full"].reshape(be * C, D)).float().view(N, be, C)
        act = (a0 + a1 * g + a2 * g * g) * u * p_mat[:, e0:e1].unsqueeze(-1)
        y_ch = torch.bmm(act.permute(1, 0, 2).to(ch["dn_full"].dtype), ch["dn_full"].transpose(1, 2)).float().sum(dim=0)
        acc.add_(y_ch)
    if scale != 1.0:
        acc.mul_(float(scale))
    return acc


def project_tangential_radial(y: torch.Tensor, ref: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact orthogonal decomposition `y = y_para + y_perp` along unit direction `ref / ||ref||`."""
    r_hat = F.normalize(ref.float(), dim=-1, eps=1e-8)
    proj = (y.float() * r_hat).sum(dim=-1, keepdim=True)
    y_para = proj * r_hat
    y_perp = y.float() - y_para
    return y_para, y_perp


def low_rank_router_w(rw_f: torch.Tensor, rank: int) -> torch.Tensor:
    """Exact pure-weight 0-token rank-`r` SVD of router matrix `R_L [256, 2048]`."""
    if rank >= min(int(rw_f.shape[0]), int(rw_f.shape[1])):
        return rw_f
    U, S, Vh = torch.linalg.svd(rw_f.double(), full_matrices=False)
    return ((U[:, :rank] * S[:rank].unsqueeze(0)) @ Vh[:rank, :]).float()


def make_poly_router_weights(X: torch.Tensor, rw_f: torch.Tensor, mode: str, param: float) -> torch.Tensor:
    """Construct smooth mathematical router weights `p [N, 256]` (ZERO lookup table / ZERO softmax for poly modes!)."""
    N = int(X.shape[0])
    E = int(rw_f.shape[0])
    if mode == "softmax":
        return router_probs_any(X, rw_f, param)
    if mode == "uniform":
        return torch.full((N, E), 1.0 / float(E), dtype=torch.float32, device=X.device)
    # Centered router directions `r_tilde = R - mean(R)` acting on unit-normalized direction `x_hat` (or raw `x`):
    r_c = rw_f.float() - rw_f.float().mean(dim=0, keepdim=True)
    # Scale logits naturally by their RMS per token so `param` (beta) is dimensionless!
    z = F.linear(X.float(), r_c)  # [N, E]
    z_std = z.std(dim=-1, keepdim=True).clamp_min(1e-6)
    zn = z / z_std                # zero-mean, unit-std across experts per token!
    if mode == "linear_dir":
        # `p_e(x) = 1/256 * (1 + beta * zn_e)` — PURE DEGREE-1 LINEAR ROUTER (all 256 experts merge algebraically!)
        return (1.0 / float(E)) * (1.0 + float(param) * zn)
    if mode == "linear_only_zerosum":
        # `p_e(x) = (beta / 256) * zn_e` — PURE ZERO-SUM STEERING (ZERO spine `1/256` average!)
        return (float(param) / float(E)) * zn
    if mode == "deg2_pos":
        # Smooth strictly-positive degree-2 polynomial `(1 + beta * zn + 0.5 * (beta * zn)^2)` normalized by `E + 0.5*E*beta^2`:
        u = float(param) * zn
        raw = 1.0 + u + 0.5 * (u * u)
        return raw / raw.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    if mode == "deg2_unnorm":
        # True pure polynomial (NO division by sum!) `(1/256) * (1 + beta * zn + 0.5 * (beta * zn)^2)`:
        u = float(param) * zn
        return (1.0 / float(E)) * (1.0 + u + 0.5 * (u * u))
    if mode == "deg3_unnorm":
        # Pure degree-3 Taylor of exp (NO division, NO softmax!): `(1/256) * (1 + u + u^2/2 + u^3/6)`
        u = float(param) * zn
        return (1.0 / float(E)) * (1.0 + u + 0.5 * u * u + (1.0 / 6.0) * u * u * u)
    if mode == "relu_dir":
        # Smooth ReLU-shifted compass `ReLU(zn - tau)` normalized:
        raw = F.relu(zn - float(param))
        return raw / raw.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    raise ValueError(f"Unknown router mode={mode}")


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(0)
    D, E, C, N = 32, 8, 6, 5
    X = torch.randn(N, D)
    rw = torch.randn(E, D)
    chunks = [{"e0": 0, "e1": E, "g_full": torch.randn(E, C, D), "u_full": torch.randn(E, C, D), "dn_full": torch.randn(E, D, C)}]
    c2 = tuple(fit_poly_to_capped_silu(2))
    # Verify exact algebraic identity: for `uniform` (1/E) + `a0` linear term, `(1/E) sum_e (a0 D_e U_e x)` == `W_lin @ x`!
    p_u = make_poly_router_weights(X, rw, "uniform", 0.0)
    y_chunk = eval_chunks_with_custom_weights(chunks, X, p_u, 1.0, (c2[0], 0.0, 0.0))
    W_lin = sum(chunks[0]["dn_full"][e] @ chunks[0]["u_full"][e] for e in range(E)) * (c2[0] / float(E))
    y_exact = F.linear(X, W_lin)
    rel = float((y_chunk - y_exact).norm().item() / y_exact.norm().clamp_min(1e-12).item())
    assert rel < 1e-5, f"Algebraic merge identity failed: {rel}"
    # Verify tangential/radial orthogonality:
    y_para, y_perp = project_tangential_radial(y_chunk, X)
    dot_err = float((y_para * y_perp).sum(dim=-1).abs().max().item())
    assert dot_err < 1e-5
    # Verify `no_dc == 0.0`:
    assert float(eval_chunks_with_custom_weights(chunks, torch.zeros_like(X), p_u, 1.0, c2).abs().max().item()) == 0.0
    print(f"[zt_final_05 SMOKE PASS] Holistic merge identity rel={rel:.2e}, orth_err={dot_err:.2e}, no_dc=0.0, det=0.0!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cov_obj = torch.load(str(COVS_V2_CACHE), map_location="cpu", weights_only=False)
    T_50_65 = list(cov_obj["T_list"])
    sc_50_65 = list(cov_obj["sc_50_65"])

    # Keep PRISTINE untouched backbone for clean Pillar-1 mathematical-ideal physics (0 confounds!):
    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)
    c2 = tuple(fit_poly_to_capped_silu(2))

    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = [len(s) - 1 for s in p_toks]
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1

    # Pass 0: Exact `Poly2` Oracle (`T_50_65`, `L00..24`, `L25..39=0`), saving `h_ref_40` & per-layer median kick norms!
    h_ref_40: List[torch.Tensor] = []
    med_y_norm: List[float] = [1.0] * 25
    frac_perp_ora: List[float] = []
    with torch.no_grad():
        pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
        hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = lay.attn_hyper_connection(hp)
            ao = lay.linear_attn(a_in, cache=None, attention_mask=conv_p) if lay.layer_type == "linear_attention" else lay.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            m_in, hm, mi = lay.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
            if L >= 25:
                co = torch.zeros_like(mf)
            else:
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                p_mat = router_probs_any(mf.float(), lay.mlp.gate.weight.float().to(dev), T_50_65[L])
                co_f = eval_chunks_with_custom_weights(chunks_L, mf.float(), p_mat, sc_50_65[L], c2)
                del chunks_L
                # Measure tangential energy fraction of the Oracle kick itself!
                y_pa, y_pe = project_tangential_radial(co_f, mf.float())
                frac_perp_ora.append(round(float(y_pe.pow(2).sum().item() / co_f.pow(2).sum().clamp_min(1e-12).item()), 4))
                med_y_norm[L] = float(co_f.norm(dim=-1).median().item())
                co = co_f.to(engine.dtype)
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            h_ref_40.append(hp[:18].cpu())
        lg = F.linear(engine.final_mixer(hp), engine.lm_head_weight).float()
        sm0 = score_variant_logits(torch.stack([lg[i, lp_list[i]] for i in range(Bp)], dim=0).cpu(), probes, tok)["summary"]
        print(
            f"[REF Poly2 Oracle] ch={100*sm0['overall_reasoning']['choice_acc']:.1f}% t1={100*sm0['overall_reasoning']['top1_acc']:.1f}% "
            f"p={sm0['overall_reasoning']['mean_prob']:.3f} m={sm0['overall_reasoning']['mean_margin']:+.2f} TRIV={100*sm0['trivia_trap']['top1_acc']:.1f}% | "
            f"mean tangential fraction={sum(frac_perp_ora)/25:.3f} (L00={frac_perp_ora[0]:.3f}, L12={frac_perp_ora[12]:.3f}, L24={frac_perp_ora[24]:.3f})",
            flush=True,
        )
        del hp

    # Pre-compute pure-weight low-rank router approximations for Part 3 (`0` tokens!):
    rw_orig = [engine.layers[L].mlp.gate.weight.float().to(dev) for L in range(25)]

    @torch.no_grad()
    def run_vector_experiment(
        label: str,
        router_mode: str = "softmax",
        router_param: Optional[float] = None,
        router_rank: int = 256,
        scale_mult: float = 1.0,
        radial_mult: float = 1.0,       # 0.0 = pure tangential `y_perp`!
        tang_mult: float = 1.0,         # 0.0 = pure radial `y_para`!
        soft_cap_mult: float = 0.0,     # >0 = smooth tanh norm cap at `soft_cap_mult * med_y_norm[L]`!
        sphere_norm_h: bool = False,    # preserve exact `||h_after|| == ||h_before||`!
        subtract_unrouted_frac: float = 0.0,  # subtract `frac * y_unrouted` (isolating pure contrastive steering!)
        use_poly_coeffs: Tuple[float, float, float] = c2,
    ) -> Dict[str, Any]:
        pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
        hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
        traj: Dict[str, str] = {}
        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = lay.attn_hyper_connection(hp)
            ao = lay.linear_attn(a_in, cache=None, attention_mask=conv_p) if lay.layer_type == "linear_attention" else lay.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            h_pre_mlp = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            m_in, hm, mi = lay.mlp_hyper_connection(h_pre_mlp)
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
            if L >= 25:
                co = torch.zeros_like(mf)
            else:
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                rw_use = rw_orig[L] if router_rank >= 256 else low_rank_router_w(rw_orig[L], router_rank)
                rp = T_50_65[L] if (router_mode == "softmax" and router_param is None) else float(router_param or 0.0)
                p_mat = make_poly_router_weights(mf.float(), rw_use, router_mode, rp)
                if subtract_unrouted_frac != 0.0:
                    p_mat = p_mat - float(subtract_unrouted_frac) * (1.0 / 256.0)
                co_f = eval_chunks_with_custom_weights(chunks_L, mf.float(), p_mat, sc_50_65[L] * float(scale_mult), use_poly_coeffs)
                del chunks_L
                if radial_mult != 1.0 or tang_mult != 1.0:
                    y_pa, y_pe = project_tangential_radial(co_f, mf.float())
                    co_f = float(radial_mult) * y_pa + float(tang_mult) * y_pe
                if soft_cap_mult > 0.0:
                    cap = float(soft_cap_mult) * med_y_norm[L]
                    yn = co_f.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                    co_f = co_f * (cap * torch.tanh(yn / cap) / yn)
                co = co_f.to(engine.dtype)
            hp_new = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            if sphere_norm_h and L < 25:
                # Preserve exact per-stream norm of `h_pre_mlp` while keeping 100% of the directional turn!
                h0_s = h_pre_mlp.view(Bp, Tp, HC, D).float()
                h1_s = hp_new.view(Bp, Tp, HC, D).float()
                n0 = h0_s.norm(dim=-1, keepdim=True)
                n1 = h1_s.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                hp_new = (h1_s * (n0 / n1)).view(Bp, Tp, HC * D).to(engine.dtype)
            hp = hp_new
            if L in (6, 14, 24, 39):
                hr = h_ref_40[L].to(dev)
                c_tot, c_dc, hc_dl, ho_dl = [], [], [], []
                for i in range(18):
                    lp = lp_list[i]
                    c_tot.append(float(F.cosine_similarity(hp[i, : lp + 1].float(), hr[i, : lp + 1].float(), dim=-1).mean().item()))
                    c_dc.append(float(F.cosine_similarity(hp[i, lp].float().unsqueeze(0), hr[i, lp].float().unsqueeze(0), dim=-1).item()))
                    hc_dl.append(hp[i, lp].float())
                    ho_dl.append(hr[i, lp].float())
                dcon = contrastive_cos(torch.stack(hc_dl, dim=0), torch.stack(ho_dl, dim=0))
                traj[f"L{L:02d}"] = f"{sum(c_tot)/18:.2f}(dc={sum(c_dc)/18:.2f},con={dcon:.2f})"
        lg = F.linear(engine.final_mixer(hp), engine.lm_head_weight).float()
        lg_dec = torch.stack([lg[i, lp_list[i]] for i in range(Bp)], dim=0).cpu()
        sm = score_variant_logits(lg_dec, probes, tok)["summary"]
        ov, tr = sm["overall_reasoning"], sm["trivia_trap"]
        r = {
            "ch": round(100 * ov["choice_acc"], 1),
            "t1": round(100 * ov["top1_acc"], 1),
            "ded_ch": round(100 * sm["deduction"]["choice_acc"], 1),
            "ded_t1": round(100 * sm["deduction"]["top1_acc"], 1),
            "cf_t1": round(100 * sm["counterfactual"]["top1_acc"], 1),
            "cs_t1": round(100 * sm["code_state"]["top1_acc"], 1),
            "p": round(ov["mean_prob"], 3),
            "m": round(ov["mean_margin"], 2),
            "triv": round(100 * tr["top1_acc"], 1),
            "col": round(100 * ov.get("top1_collapse_rate", 0.0), 1),
            "dom": ov.get("dominant_top1", ""),
            "traj": traj,
        }
        print(
            f"  [{label:<36}] ch={r['ch']:4.1f}% t1={r['t1']:4.1f}% (D={r['ded_t1']:3.0f}[ch{r['ded_ch']:3.0f}] C={r['cf_t1']:3.0f} Py={r['cs_t1']:3.0f}) "
            f"p={r['p']:.3f} m={r['m']:+5.2f} TRIV={r['triv']:4.1f}% col={r['col']:4.1f}%({r['dom']!r}) | L24={r['traj']['L24']} L39={r['traj']['L39']}",
            flush=True,
        )
        return r

    # =========================================================================
    # PART 1: DIRECTION-FIRST (`y_⊥` vs `y_∥`) & MAGNITUDE-CAP SPLIT ON `Poly2`!
    # =========================================================================
    print("\n=== [PART 1: DIRECTION-FIRST (`y_⊥` Tangential vs `y_∥` Radial) & MAGNITUDE-CAP SPLIT ON `Poly2`] ===", flush=True)
    p1: Dict[str, Any] = {}
    p1["D1_PureTangential_y_perp"] = run_vector_experiment("D1_PureTangential_y_perp", radial_mult=0.0, tang_mult=1.0)
    p1["D2_PureRadial_y_para"] = run_vector_experiment("D2_PureRadial_y_para", radial_mult=1.0, tang_mult=0.0)
    p1["D3_DampRadial_0p25"] = run_vector_experiment("D3_DampRadial_0p25", radial_mult=0.25, tang_mult=1.0)
    p1["D4_DampRadial_0p50"] = run_vector_experiment("D4_DampRadial_0p50", radial_mult=0.50, tang_mult=1.0)
    p1["D5_SphereNorm_PreserveH"] = run_vector_experiment("D5_SphereNorm_PreserveH", sphere_norm_h=True)
    p1["D6_SoftMagCap_1p5x"] = run_vector_experiment("D6_SoftMagCap_1p5x", soft_cap_mult=1.5)
    p1["D7_SoftMagCap_2p0x"] = run_vector_experiment("D7_SoftMagCap_2p0x", soft_cap_mult=2.0)
    p1["D8_SubtractUnrouted_100pct"] = run_vector_experiment("D8_SubtractUnrouted_100pct", subtract_unrouted_frac=1.0)
    p1["D9_SubtractUnrouted_50pct"] = run_vector_experiment("D9_SubtractUnrouted_50pct", subtract_unrouted_frac=0.5)

    # =========================================================================
    # PART 2: CRACKING THE `T = 1.5 / 2.0 / 3.0 / ∞` `'\n'`-COLLAPSE MYSTERY!
    # =========================================================================
    print("\n=== [PART 2: CRACKING `T = 1.0..∞` `'\n'`-COLLAPSE & UNROUTED SPINE AUTOPSY (`Poly2`)] ===", flush=True)
    p2: Dict[str, Any] = {}
    p2["T_1p0_sc1p0"] = run_vector_experiment("T_1p0_sc1p0", router_mode="softmax", router_param=1.0, scale_mult=1.0)
    p2["T_1p5_sc1p0"] = run_vector_experiment("T_1p5_sc1p0", router_mode="softmax", router_param=1.5, scale_mult=1.0)
    p2["T_1p5_sc0p5"] = run_vector_experiment("T_1p5_sc0p5", router_mode="softmax", router_param=1.5, scale_mult=0.5)
    p2["T_2p0_sc0p5"] = run_vector_experiment("T_2p0_sc0p5", router_mode="softmax", router_param=2.0, scale_mult=0.5)
    p2["T_2p0_TangOnly"] = run_vector_experiment("T_2p0_TangOnly", router_mode="softmax", router_param=2.0, scale_mult=1.0, radial_mult=0.0)
    p2["T_2p0_SubUnr100"] = run_vector_experiment("T_2p0_SubUnr100", router_mode="softmax", router_param=2.0, scale_mult=1.5, subtract_unrouted_frac=1.0)
    p2["T_inf_Unr_sc1p0"] = run_vector_experiment("T_inf_Unr_sc1p0", router_mode="uniform", scale_mult=1.0)
    p2["T_inf_Unr_sc0p35"] = run_vector_experiment("T_inf_Unr_sc0p35", router_mode="uniform", scale_mult=0.35)
    p2["T_inf_Unr_TangOnly"] = run_vector_experiment("T_inf_Unr_TangOnly", router_mode="uniform", scale_mult=0.5, radial_mult=0.0)

    # =========================================================================
    # PART 3: SMOOTH POLYNOMIAL ROUTER (`0` `softmax`!) & 0-TOKEN LOW-RANK ROUTER SVD!
    # =========================================================================
    print("\n=== [PART 3: SMOOTH POLYNOMIAL ROUTERS (`0` `softmax`!) & `0`-TOKEN LOW-RANK ROUTER SVD (`Poly2`)] ===", flush=True)
    p3: Dict[str, Any] = {}
    # 3a. Pure Degree-1 Linear Router (ALL 256 experts merge algebraically into 1 holistic tensor!):
    for beta in (1.0, 2.5, 5.0):
        p3[f"LinDir_b{beta}"] = run_vector_experiment(f"LinDir_1+b{beta}z_sc0p5", router_mode="linear_dir", router_param=beta, scale_mult=0.5)
    # Pure zero-sum linear router (ZERO unrouted spine!):
    for beta in (2.0, 5.0, 10.0):
        p3[f"ZeroSumLin_b{beta}"] = run_vector_experiment(f"ZeroSumLin_b{beta}z_sc1p0", router_mode="linear_only_zerosum", router_param=beta, scale_mult=1.0)
    # 3b. Pure Smooth Degree-2 / Degree-3 Polynomial Router (ZERO softmax, ZERO exp!):
    for beta in (1.0, 2.0, 3.0):
        p3[f"Deg2Pos_b{beta}"] = run_vector_experiment(f"Deg2Pos_b{beta}_sc1p0", router_mode="deg2_pos", router_param=beta, scale_mult=1.0)
    p3["Deg2Unnorm_b1p5"] = run_vector_experiment("Deg2Unnorm_b1p5_sc0p5", router_mode="deg2_unnorm", router_param=1.5, scale_mult=0.5)
    p3["Deg3Unnorm_b1p5"] = run_vector_experiment("Deg3Unnorm_b1p5_sc0p35", router_mode="deg3_unnorm", router_param=1.5, scale_mult=0.35)
    # 3c. LITERAL 0-TOKEN Pure-Weight Low-Rank Router SVD (`rank(R_L) = 8, 16, 32, 64, 128`!):
    for rk in (8, 16, 32, 64, 128):
        p3[f"LowRankRouter_r{rk}"] = run_vector_experiment(f"LowRankRouter_0Tok_r{rk}", router_mode="softmax", router_param=None, router_rank=rk)

    # =========================================================================
    # PART 4: PURE 0-TOKEN WEIGHT-SPACE SPECTRUM OF HOLISTIC `W_lin = (1/256) Σ_e D_e U_e` & `R_L`!
    # =========================================================================
    print("\n=== [PART 4: PURE 0-TOKEN SPECTRUM OF HOLISTIC `W_lin = (1/256) Σ D_e U_e` & ROUTER `R_L`] ===", flush=True)
    p4: Dict[str, Any] = {}
    for L in (0, 2, 10, 14, 22):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        W_lin = torch.zeros((D, D), dtype=torch.float64, device=dev)
        for ch in chunks_L:
            # Exact sum of D_e @ U_e across all 256 experts:
            W_lin.add_(torch.bmm(ch["dn_full"].float(), ch["u_full"].float()).double().sum(dim=0))
        del chunks_L
        W_lin.mul_(1.0 / 256.0)
        sv_w = torch.linalg.svdvals(W_lin)
        ew = sv_w ** 2
        pw = ew / ew.sum().clamp_min(1e-12)
        eff_w = float(torch.exp(-(pw * pw.clamp_min(1e-12).log()).sum()).item())
        r80_w = int((pw.cumsum(0) < 0.80).sum().item()) + 1
        r90_w = int((pw.cumsum(0) < 0.90).sum().item()) + 1

        sv_r = torch.linalg.svdvals(rw_orig[L].double())
        er = sv_r ** 2
        pr = er / er.sum().clamp_min(1e-12)
        eff_r = float(torch.exp(-(pr * pr.clamp_min(1e-12).log()).sum()).item())
        r80_r = int((pr.cumsum(0) < 0.80).sum().item()) + 1
        r90_r = int((pr.cumsum(0) < 0.90).sum().item()) + 1
        p4[f"L{L:02d}"] = {
            "W_lin_eff": round(eff_w, 1), "W_lin_r80": r80_w, "W_lin_r90": r90_w,
            "R_eff": round(eff_r, 1), "R_r80": r80_r, "R_r90": r90_r,
        }
        print(f"  [L{L:02d}] Holistic W_lin: eff={eff_w:.1f} r80={r80_w} r90={r90_w} | Router R_L: eff={eff_r:.1f} r80={r80_r} r90={r90_r}", flush=True)

    out = {
        "phase": "zt_final_05_math_ideal_vector_microscope",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "oracle_tangential_frac_mean": round(sum(frac_perp_ora) / 25.0, 4),
        "p1_direction_and_mag": p1,
        "p2_highT_and_unrouted": p2,
        "p3_poly_and_lowrank_router": p3,
        "p4_holistic_spectrum": p4,
    }
    _atomic_json_save(out, out_dir / "zt_final_05_math_ideal_vector_microscope.json")
    print(f"\n[DONE] ZT-Final 05 complete in {(time.time()-t0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
