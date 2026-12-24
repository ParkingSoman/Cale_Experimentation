#!/usr/bin/env python3
"""ZT-Final 10 (~3 min on A100-40GB):
CRACKING ALL 4 CAGES — BULLYING THE WHOLE COUPLED NETWORK (`0` TOKENS! `0` SGD! `0` FROZEN STATUE!).

No longer treating Attention, HC=4, SharedExpert, final_mixer, or W_lm as untouchable museum glass,
and no longer measuring isolated matrices in random white noise:

  - **PART 1 (~55s) — CRACK OPEN ALL 25 MoE FLOORS (`L00..24`): SINGLE-FLOOR KNOCKOUT & `SharedExpert` AMPLIFICATION:**
      1. Zero `MoE_L = 0` one floor at a time across ALL `L = 0..24` on our `94.4%` `0`-token foundation
         (`Soft_s2.0_Tang_AngleCap_1.0`, `L25..39 = 0`) -> exact 25-floor reasoning criticality map!
      2. Test `MoE = 0` EVERYWHERE (`2.06B` pure backbone + `SharedExpert`!) with `SharedExpert` boosted `× {1.0, 1.5, 2.0, 2.5, 3.0}`
         and ungated (`shared_expert_gate` boosted / bypassed)!
      3. Test keeping ONLY the top `K ∈ {4, 6, 8, 12}` critical floors (auto-selected from knockout drop!) and every-2nd/3rd floor,
         with `SharedExpert` amplified on zeroed floors!

  - **PART 2 (~45s) — BULLY THE `'\n'` / SPINE TANTRUM OUT OF `W_lm`, `final_mixer`, & `HC=4` ON ULTRA-SIMPLE / UNROUTED / `< 2.2B` FIELDS:**
      Tests pure `0`-token backbone/readout gauge surgery:
        - Projecting `h_final` orthogonal to `W_lm`'s exact `0`-token mean spine `μ_lm`, top-`k` singular modes of `W_lm`,
          and the exact formatting/whitespace rows of `W_lm` (`'\n'`, `'\n\n'`, `' '`, `'The'`, `'**'` — pure weight rows, `0` tokens!),
        - Re-balancing `HC=4` parallel stream norms (`stream_renorm`),
        - Boosting `SharedExpert` (`× 1.5..2.5`) + folding `0`-token holistic `W_lin,L = (1/256) Σ D_e U_e` (`0.105B` core -> **`2.16B` TOTAL!**)
      Applied directly to:
        (a) **`2.06B` `MoE = 0` + Boosted `SharedExpert`**,
        (b) **`2.16B` `SharedExpert` + Holistic `W_lin,L`**,
        (c) **`T = ∞` UNROUTED `Poly2` (`1` smooth function, `0` routing!)**,
        (d) **`T = 3.0` Ultra-Smooth `Poly2` (`83.3%` Ded choice earlier!)**,
        (e) **`Deg2Pos + LowRankRouter r16 / r32`**!
      Reports BOTH `choice_acc` AND `top1_acc` AND sample top-3 predicted tokens so a caveman genius is NEVER missed!

  - **PART 3 (~35s) — WHOLE-SYSTEM `0`-TOKEN WEIGHT-TO-WEIGHT COMPOSITION X-RAY (SMASHING CAGE 1!):**
      Measures the EXACT singular spectra of **COMPOSED ADJACENT OPERATORS** (NOT isolated matrices in white noise!):
        - `O_proj^{(L)}` (Attention/DeltaNet write) & `SharedExpert_down^{(L)}`
        - `R_L @ O_proj^{(L)}` (Attention -> Router)
        - `G_e @ O_proj^{(L)}` & `U_e @ O_proj^{(L)}` (Attention -> MoE input!)
        - `QKV^{(L+1)} @ D_e` & `R_{L+1} @ D_e` (MoE output -> Next Attention & Next Router!)
        - `W_lm @ D_e` (Direct MoE -> Vocab Logit-Lens coupling!)
        - `HC=4` stream mixing matrices across depth!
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
from zt_final_05_math_ideal_vector_microscope import (  # noqa: E402
    eval_chunks_with_custom_weights,
    low_rank_router_w,
    make_poly_router_weights,
    project_tangential_radial,
)
from zt_final_08_zero_token_geometry_reset import (  # noqa: E402
    _svd_spec_stats,
    apply_turning_angle_cap,
)
from zt_iter73b_10000x_nonstacking_6hop_and_routed_deg2_oracle_xray import fit_poly_to_capped_silu  # noqa: E402


def project_out_orthonormal(h: torch.Tensor, Q: torch.Tensor) -> torch.Tensor:
    """Exact orthogonal projection `h - (h @ Q) @ Q.T` where `Q [D, k]` has orthonormal columns (`no_dc == 0.0`!)."""
    return h - (h @ Q) @ Q.T


def build_wlm_gauge_projectors(W_lm: torch.Tensor, tok: Any) -> Dict[str, torch.Tensor]:
    """Build strictly `0`-token pure weight-space gauge projectors from `W_lm [V, D]` (`0` calibration tokens!)."""
    Wf = W_lm.float()
    dev = Wf.device
    # 1. Exact mean row direction `mu_lm` of `W_lm` (1-D spine):
    mu = F.normalize(Wf.mean(dim=0, keepdim=True), dim=-1, eps=1e-8).T  # [D, 1]
    # 2. Exact top-4 right singular vectors of `W_lm` (via `Wf^T @ Wf [D, D]` in fp64, ~0.2s!):
    G = (Wf.T @ Wf).double()
    _, ev = torch.linalg.eigh(0.5 * (G + G.T))
    V_top1 = ev[:, -1:].float().contiguous()
    V_top4 = ev[:, -4:].flip(-1).float().contiguous()
    # 3. Exact `0`-token whitespace/newline/formatting rows of `W_lm`:
    ws_ids = []
    for s in ("\n", "\n\n", "\n\n\n", " ", "  ", "\t", "**", "The", "Here", "<|im_end|>"):
        ids = tok.encode(s, add_special_tokens=False)
        if len(ids) == 1:
            ws_ids.append(ids[0])
    ws_ids = sorted(set(ws_ids))
    # Just the pure newline row (`'\n'`):
    nl_id = tok.encode("\n", add_special_tokens=False)[0]
    Q_nl = F.normalize(Wf[nl_id : nl_id + 1], dim=-1, eps=1e-8).T  # [D, 1]
    # Pure whitespace/newline rows (`\n`, `\n\n`, ` `, `\t`):
    nl_only_ids = [tok.encode(s, add_special_tokens=False)[0] for s in ("\n", "\n\n", " ", "\t") if len(tok.encode(s, add_special_tokens=False)) == 1]
    Q_ws, _ = torch.linalg.qr(Wf[sorted(set(nl_only_ids))].T, mode="reduced")
    # All common filler/formatting rows:
    Q_fill, _ = torch.linalg.qr(Wf[ws_ids].T, mode="reduced")
    return {
        "mu_lm": mu,
        "wlm_top1": V_top1,
        "wlm_top4": V_top4,
        "nl_row": Q_nl,
        "ws_rows": Q_ws,
        "filler_rows": Q_fill,
        "ws_ids": torch.tensor(ws_ids, dtype=torch.long),
        "nl_id": torch.tensor([nl_id], dtype=torch.long),
    }


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(0)
    D, N = 32, 6
    h = torch.randn(N, D)
    Q, _ = torch.linalg.qr(torch.randn(D, 3), mode="reduced")
    hp = project_out_orthonormal(h, Q)
    orth_err = float((hp @ Q).abs().max().item())
    assert orth_err < 1e-5
    assert float(project_out_orthonormal(torch.zeros_like(h), Q).abs().max().item()) == 0.0
    print(f"[zt_final_10 SMOKE PASS] Orthonormal gauge projector orth_err={orth_err:.2e}, no_dc=0.0, det=0.0!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    run_smoke_test()
    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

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

    rw_orig = [engine.layers[L].mlp.gate.weight.float().to(dev) for L in range(25)]
    rw_r32 = [low_rank_router_w(rw_orig[L], 32) for L in range(25)]
    rw_r16 = [low_rank_router_w(rw_orig[L], 16) for L in range(25)]
    wlm_proj = build_wlm_gauge_projectors(engine.lm_head_weight, tok)

    # Precompute `0`-token holistic linear operator `W_lin[L] = (1/256) * sum_e D_e U_e` (`4.2M`/layer = `0.105B` across 25L!)
    print("\n=== [PRECOMPUTE: `0`-TOKEN HOLISTIC `W_lin[L] = (1/256) Σ D_e U_e` (`0.105B` across 25L!)] ===", flush=True)
    W_lin_25: List[torch.Tensor] = []
    with torch.no_grad():
        for L in range(25):
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            Wl = torch.zeros((D, D), dtype=torch.float32, device=dev)
            for ch in chunks_L:
                Wl.add_(torch.bmm(ch["dn_full"].float(), ch["u_full"].float()).sum(dim=0))
            del chunks_L
            W_lin_25.append((Wl * (1.0 / 256.0)).to(torch.bfloat16).cpu())
    print("  [W_lin_25 ready (`0.105B` total)]", flush=True)

    @torch.no_grad()
    def eval_whole_system(
        label: str,
        active_layers: Optional[set] = None,     # None = {0..24}
        moe_mode: str = "poly2_soft",            # "poly2_soft" | "zero" | "unrouted_poly2" | "soft_t3" | "wlin" | "deg2_r32" | "deg2_r16"
        moe_scale: float = 2.0,
        sh_scale_active: float = 1.0,
        sh_scale_zeroed: float = 1.0,
        sh_ungate: bool = False,                 # bypass sigmoid(shared_expert_gate) -> 1.0!
        tang_only: bool = True,
        kappa_angle: float = 1.0,
        hc_stream_renorm: bool = False,          # re-balance HC=4 parallel stream norms!
        gauge_modes: Optional[List[str]] = None, # evaluate multiple W_lm gauge projections on the SAME forward pass (FREE!)
        print_top3: bool = False,
    ) -> Dict[str, Any]:
        if active_layers is None:
            active_layers = set(range(25))
        pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
        hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = lay.attn_hyper_connection(hp)
            ao = lay.linear_attn(a_in, cache=None, attention_mask=conv_p) if lay.layer_type == "linear_attention" else lay.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            h_mid = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            m_in, hm, mi = lay.mlp_hyper_connection(h_mid)
            mf = m_in.reshape(-1, D)

            sh_raw = lay.mlp.shared_expert(mf)
            sh_g = 1.0 if sh_ungate else F.sigmoid(lay.mlp.shared_expert_gate(mf))
            sh_o = sh_g * sh_raw

            is_act = (L in active_layers) and (L < 25) and (moe_mode != "zero")
            sh_mult = sh_scale_active if is_act else (sh_scale_zeroed if L < 25 else 1.0)
            if sh_mult != 1.0:
                sh_o = sh_o * float(sh_mult)

            if not is_act:
                co = torch.zeros_like(mf)
            elif moe_mode == "wlin":
                Wl = W_lin_25[L].to(dev)
                co_f = F.linear(mf.to(Wl.dtype), Wl).float() * float(moe_scale)
                if tang_only:
                    _, co_f = project_tangential_radial(co_f, mf.float())
                if kappa_angle > 0.0:
                    co_f = apply_turning_angle_cap(co_f, mf.float(), kappa_angle)
                co = co_f.to(engine.dtype)
            else:
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                if moe_mode == "poly2_soft":
                    p_mat = make_poly_router_weights(mf.float(), rw_orig[L], "softmax", 0.50)
                elif moe_mode == "soft_t3":
                    p_mat = make_poly_router_weights(mf.float(), rw_orig[L], "softmax", 3.0)
                elif moe_mode == "unrouted_poly2":
                    p_mat = make_poly_router_weights(mf.float(), rw_orig[L], "uniform", 0.0)
                elif moe_mode == "deg2_r32":
                    p_mat = make_poly_router_weights(mf.float(), rw_r32[L], "deg2_pos", 1.0)
                elif moe_mode == "deg2_r16":
                    p_mat = make_poly_router_weights(mf.float(), rw_r16[L], "deg2_pos", 1.0)
                else:
                    raise ValueError(moe_mode)
                co_f = eval_chunks_with_custom_weights(chunks_L, mf.float(), p_mat, float(moe_scale), c2)
                del chunks_L
                if tang_only:
                    _, co_f = project_tangential_radial(co_f, mf.float())
                if kappa_angle > 0.0:
                    co_f = apply_turning_angle_cap(co_f, mf.float(), kappa_angle)
                co = co_f.to(engine.dtype)

            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            if hc_stream_renorm and L < 25:
                # Re-balance the 4 parallel HC streams so no single stream explodes when MoE changes!
                hs = hp.view(Bp, Tp, HC, D).float()
                sn = hs.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                mean_n = sn.mean(dim=-2, keepdim=True)
                hp = (hs * (mean_n / sn)).view(Bp, Tp, HC * D).to(engine.dtype)

        h_fin = engine.final_mixer(hp).float()  # [Bp, Tp, D]
        h_dec = torch.stack([h_fin[i, lp_list[i]] for i in range(Bp)], dim=0)  # [Bp, D]

        def _score_h(h_in: torch.Tensor, tag: str, show_t3: bool = False) -> Dict[str, Any]:
            lg_dec = F.linear(h_in.to(engine.lm_head_weight.dtype), engine.lm_head_weight).float().cpu()
            sm = score_variant_logits(lg_dec, probes, tok)["summary"]
            ov, tr = sm["overall_reasoning"], sm["trivia_trap"]
            r = {
                "ch": round(100 * ov["choice_acc"], 1),
                "t1": round(100 * ov["top1_acc"], 1),
                "ded_ch": round(100 * sm["deduction"]["choice_acc"], 1),
                "ded_t1": round(100 * sm["deduction"]["top1_acc"], 1),
                "cf_ch": round(100 * sm["counterfactual"]["choice_acc"], 1),
                "cf_t1": round(100 * sm["counterfactual"]["top1_acc"], 1),
                "cs_ch": round(100 * sm["code_state"]["choice_acc"], 1),
                "cs_t1": round(100 * sm["code_state"]["top1_acc"], 1),
                "p": round(ov["mean_prob"], 3),
                "m": round(ov["mean_margin"], 2),
                "triv": round(100 * tr["top1_acc"], 1),
                "col": round(100 * ov.get("top1_collapse_rate", 0.0), 1),
                "dom": ov.get("dominant_top1", ""),
            }
            extra = ""
            if show_t3:
                t3_samples = []
                for pi in (0, 6, 12):  # 1 Ded, 1 CF, 1 Code probe
                    vals, idxs = torch.topk(lg_dec[pi], k=3)
                    t3_samples.append([tok.decode([int(x)]) for x in idxs.tolist()])
                r["top3_D_C_Py"] = t3_samples
                extra = f" | top3={t3_samples}"
            print(
                f"  [{tag:<40}] ch={r['ch']:4.1f}%(D{r['ded_ch']:3.0f}/C{r['cf_ch']:3.0f}/P{r['cs_ch']:3.0f}) "
                f"t1={r['t1']:4.1f}%(D{r['ded_t1']:3.0f}/C{r['cf_t1']:3.0f}/P{r['cs_t1']:3.0f}) "
                f"p={r['p']:.3f} m={r['m']:+5.2f} TRIV={r['triv']:4.1f}% col={r['col']:4.1f}%({r['dom']!r}){extra}",
                flush=True,
            )
            return r

        res_raw = _score_h(h_dec, label, show_t3=print_top3)
        if not gauge_modes:
            return res_raw

        out_multi: Dict[str, Any] = {"raw": res_raw}
        for gm in gauge_modes:
            if gm == "proj_nl":
                h_g = project_out_orthonormal(h_dec, wlm_proj["nl_row"])
            elif gm == "proj_ws":
                h_g = project_out_orthonormal(h_dec, wlm_proj["ws_rows"])
            elif gm == "proj_filler":
                h_g = project_out_orthonormal(h_dec, wlm_proj["filler_rows"])
            elif gm == "proj_mu_lm":
                h_g = project_out_orthonormal(h_dec, wlm_proj["mu_lm"])
            elif gm == "proj_wlm_top4":
                h_g = project_out_orthonormal(h_dec, wlm_proj["wlm_top4"])
            elif gm == "proj_ws_and_mu":
                Q_comb, _ = torch.linalg.qr(torch.cat([wlm_proj["ws_rows"], wlm_proj["mu_lm"], wlm_proj["wlm_top1"]], dim=1), mode="reduced")
                h_g = project_out_orthonormal(h_dec, Q_comb)
            else:
                raise ValueError(gm)
            out_multi[gm] = _score_h(h_g, f"{label} + {gm}", show_t3=print_top3)
        return out_multi

    # =========================================================================
    # PART 1: CRACK OPEN ALL 25 MoE FLOORS (`L00..24`) & `SharedExpert` AMPLIFICATION!
    # =========================================================================
    print("\n=== [PART 1A: SINGLE-FLOOR KNOCKOUT ACROSS ALL 25 FLOORS (`MoE_L = 0`, `0`-Token Base = `94.4%`!)] ===", flush=True)
    p1_ko: Dict[str, Any] = {}
    base_all25 = eval_whole_system("BASE_All25_0Tok_Tang_AngleCap")
    p1_ko["BASE_All25"] = base_all25
    floor_importance: List[Tuple[float, int]] = []
    for L_off in range(25):
        act = set(range(25)) - {L_off}
        r_l = eval_whole_system(f"KO_L{L_off:02d}_Zero", active_layers=act)
        p1_ko[f"KO_L{L_off:02d}"] = r_l
        # Importance = drop in (top1 + 0.5*choice + 5*margin) when L_off is removed!
        drop = (base_all25["t1"] - r_l["t1"]) + 0.5 * (base_all25["ch"] - r_l["ch"]) + 5.0 * (base_all25["m"] - r_l["m"])
        floor_importance.append((round(drop, 2), L_off))
    floor_importance.sort(reverse=True)
    print(f"\n  [FLOOR CRITICALITY RANKING (most critical first)]: {[(L, d) for d, L in floor_importance]}", flush=True)

    print("\n=== [PART 1B: SPARSE CRITICAL-FLOOR MoE + `SharedExpert` BOOST ON ZEROED FLOORS!] ===", flush=True)
    p1_sparse: Dict[str, Any] = {}
    for K_fl in (16, 12, 8, 6, 4):
        top_set = {L for _, L in floor_importance[:K_fl]}
        p1_sparse[f"Top{K_fl}_Sh1p0"] = eval_whole_system(f"KeepTop{K_fl}_Floors_Sh1p0", active_layers=top_set, sh_scale_zeroed=1.0)
        p1_sparse[f"Top{K_fl}_Sh1p5"] = eval_whole_system(f"KeepTop{K_fl}_Floors_Sh1p5", active_layers=top_set, sh_scale_zeroed=1.5)
    # Regular strided floors (0-info geometry!):
    p1_sparse["Even13_Sh1p0"] = eval_whole_system("KeepEven13_Floors_Sh1p0", active_layers=set(range(0, 25, 2)), sh_scale_zeroed=1.0)
    p1_sparse["Even13_Sh1p5"] = eval_whole_system("KeepEven13_Floors_Sh1p5", active_layers=set(range(0, 25, 2)), sh_scale_zeroed=1.5)
    p1_sparse["Every3rd9_Sh1p5"] = eval_whole_system("KeepEvery3rd9_Floors_Sh1p5", active_layers=set(range(0, 25, 3)), sh_scale_zeroed=1.5)

    # =========================================================================
    # PART 2: BULLY THE `'\n'` / SPINE TANTRUM ON `0`-EXPERT (`2.06B`), `W_lin` (`2.16B`), & UNROUTED (`T=∞`, `T=3.0`)!
    # =========================================================================
    print("\n=== [PART 2: BULLY THE BACKBONE & `W_lm` GAUGE ON `2.06B` `0`-EXPERT, `2.16B` `W_lin`, `T=∞`, `T=3.0`, `Deg2_r32`!] ===", flush=True)
    p2_bully: Dict[str, Any] = {}
    g_list = ["proj_nl", "proj_ws", "proj_filler", "proj_mu_lm", "proj_wlm_top4", "proj_ws_and_mu"]

    # 2a. ZERO MoE (`2.06B` pure backbone + `SharedExpert`!) with `SharedExpert` boosted & ungated + `HC` stream renorm!
    for sh_m in (1.0, 1.5, 2.0, 2.5, 3.0):
        p2_bully[f"ZeroMoE_2p06B_Sh{sh_m}"] = eval_whole_system(
            f"ZeroMoE_2p06B_Sh{sh_m}", moe_mode="zero", sh_scale_zeroed=sh_m, gauge_modes=g_list, print_top3=(sh_m in (1.0, 2.0)),
        )
    p2_bully["ZeroMoE_2p06B_Sh1p5_Ungated"] = eval_whole_system(
        "ZeroMoE_2p06B_Sh1p5_Ungated", moe_mode="zero", sh_scale_zeroed=1.5, sh_ungate=True, gauge_modes=g_list, print_top3=True,
    )
    p2_bully["ZeroMoE_2p06B_Sh2p0_HCRenorm"] = eval_whole_system(
        "ZeroMoE_2p06B_Sh2p0_HCRenorm", moe_mode="zero", sh_scale_zeroed=2.0, hc_stream_renorm=True, gauge_modes=g_list,
    )

    # 2b. `2.16B` HOLISTIC `W_lin` (`0.105B` core!) + Boosted `SharedExpert` + `W_lm` Gauge Surgery!
    for ms, sh_m in [(0.25, 1.5), (0.50, 1.5), (1.0, 1.0), (1.0, 2.0)]:
        p2_bully[f"Wlin_2p16B_ms{ms}_sh{sh_m}"] = eval_whole_system(
            f"Wlin_2p16B_ms{ms}_sh{sh_m}", moe_mode="wlin", moe_scale=ms, sh_scale_active=sh_m, gauge_modes=g_list, print_top3=(ms == 0.50),
        )

    # 2c. `T = ∞` UNROUTED `Poly2` (`1` single smooth function!) + `T = 3.0` + `Deg2_r32` + `W_lm` Gauge Surgery!
    p2_bully["Unrouted_Tinf_s1p0"] = eval_whole_system(
        "Unrouted_Tinf_Poly2_s1p0", moe_mode="unrouted_poly2", moe_scale=1.0, gauge_modes=g_list, print_top3=True,
    )
    p2_bully["Unrouted_Tinf_s1p0_Sh1p5"] = eval_whole_system(
        "Unrouted_Tinf_Poly2_s1p0_Sh1p5", moe_mode="unrouted_poly2", moe_scale=1.0, sh_scale_active=1.5, gauge_modes=g_list,
    )
    p2_bully["UltraSmooth_T3p0_s2p0"] = eval_whole_system(
        "UltraSmooth_T3p0_Poly2_s2p0", moe_mode="soft_t3", moe_scale=2.0, gauge_modes=g_list, print_top3=True,
    )
    p2_bully["Deg2Pos_LRR32_s3p0"] = eval_whole_system(
        "Deg2Pos_LRR32_s3p0", moe_mode="deg2_r32", moe_scale=3.0, gauge_modes=g_list, print_top3=True,
    )
    p2_bully["Deg2Pos_LRR16_s3p0"] = eval_whole_system(
        "Deg2Pos_LRR16_s3p0", moe_mode="deg2_r16", moe_scale=3.0, gauge_modes=g_list,
    )

    # =========================================================================
    # PART 3: WHOLE-SYSTEM `0`-TOKEN WEIGHT-TO-WEIGHT COMPOSITION X-RAY (SMASHING CAGE 1!)
    # =========================================================================
    print("\n=== [PART 3: WHOLE-SYSTEM `0`-TOKEN WEIGHT-TO-WEIGHT COMPOSITION X-RAY (`O_proj -> MoE -> Next QKV / R_{L+1} / W_lm`)] ===", flush=True)
    p3_comp: Dict[str, Any] = {}
    W_lm_f = engine.lm_head_weight.float()
    # Compute `W_lm^T @ W_lm` square root `S_lm [D, D]` once (`0` tokens!) so `||W_lm @ M||_F` & singular values are exact in `[D, D]`!
    G_lm = (W_lm_f.T @ W_lm_f).double()
    evals_lm, evecs_lm = torch.linalg.eigh(0.5 * (G_lm + G_lm.T))
    S_lm = (evecs_lm * evals_lm.clamp_min(0.0).sqrt().unsqueeze(0)) @ evecs_lm.T  # [D, D] exact symmetric sqrt(W_lm^T W_lm)!
    S_lm_f = S_lm.float()

    with torch.no_grad():
        for L in (0, 5, 10, 14, 22):
            lay = engine.layers[L]
            lay_nxt = engine.layers[L + 1]
            # Exact write matrix `O_L [D, d_att]` entering the residual stream right before MoE_L:
            W_o = lay.linear_attn.out_proj.weight.float().to(dev) if lay.layer_type == "linear_attention" else lay.self_attn.o_proj.weight.float().to(dev)
            W_sh_d = lay.mlp.shared_expert.down_proj.weight.float().to(dev)
            # Exact read matrix `QKV_{L+1} [d_read, D]` reading out of the residual stream right after MoE_L:
            W_qkv_nxt = lay_nxt.linear_attn.in_proj_qkv.weight.float().to(dev) if lay_nxt.layer_type == "linear_attention" else lay_nxt.self_attn.q_proj.weight.float().to(dev)
            W_r_nxt = rw_orig[L + 1] if (L + 1) < 25 else engine.layers[L + 1].mlp.gate.weight.float().to(dev)

            # Raw backbone operator ranks:
            eo, _, r8o, _, _ = _svd_spec_stats(torch.linalg.svdvals(W_o))
            esh, _, r8sh, _, _ = _svd_spec_stats(torch.linalg.svdvals(W_sh_d))
            eqkv, _, r8q, _, _ = _svd_spec_stats(torch.linalg.svdvals(W_qkv_nxt))
            # Composed `R_L @ O_proj^{(L)}` (Attention write -> Router read!):
            ero, _, r8ro, _, _ = _svd_spec_stats(torch.linalg.svdvals(rw_orig[L] @ W_o))
            # HC mixing weights `input_mix_weight_down [D, 4*D]` / `up`:
            W_hc = lay.mlp_hyper_connection.input_mix_weight_down.weight.float().to(dev)
            ehc, _, r8hc, _, _ = _svd_spec_stats(torch.linalg.svdvals(W_hc))

            # Sample 16 experts and measure RAW vs COMPOSED singular spectra (`0` tokens!):
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            g_all = torch.cat([ch["g_full"] for ch in chunks_L], dim=0).float()
            d_all = torch.cat([ch["dn_full"] for ch in chunks_L], dim=0).float()
            del chunks_L
            eg_raw, eg_o, ed_raw, ed_qkv, ed_rnxt, ed_lm = [], [], [], [], [], []
            for e in range(0, 256, 16):
                eg_raw.append(_svd_spec_stats(torch.linalg.svdvals(g_all[e]))[0])
                eg_o.append(_svd_spec_stats(torch.linalg.svdvals(g_all[e] @ W_o))[0])
                ed_raw.append(_svd_spec_stats(torch.linalg.svdvals(d_all[e]))[0])
                ed_qkv.append(_svd_spec_stats(torch.linalg.svdvals(W_qkv_nxt @ d_all[e]))[0])
                ed_rnxt.append(_svd_spec_stats(torch.linalg.svdvals(W_r_nxt @ d_all[e]))[0])
                ed_lm.append(_svd_spec_stats(torch.linalg.svdvals(S_lm_f @ d_all[e]))[0])

            info_c = {
                "O_proj_eff_r80": [eo, r8o],
                "SharedDown_eff_r80": [esh, r8sh],
                "NextQKV_eff_r80": [eqkv, r8q],
                "HC_down_eff_r80": [ehc, r8hc],
                "R_comp_O_eff_r80": [ero, r8ro],
                "G_raw_vs_G_O_eff": [round(sum(eg_raw)/16, 1), round(sum(eg_o)/16, 1)],
                "D_raw_vs_QKV_D_vs_Rnxt_D_vs_Wlm_D": [
                    round(sum(ed_raw)/16, 1),
                    round(sum(ed_qkv)/16, 1),
                    round(sum(ed_rnxt)/16, 1),
                    round(sum(ed_lm)/16, 1),
                ],
            }
            p3_comp[f"L{L:02d}"] = info_c
            print(
                f"  [L{L:02d}] O_eff={eo}(r80={r8o}) ShD={esh} NextQKV={eqkv} HC={ehc} R@O={ero}(r80={r8ro}) | "
                f"G_raw={info_c['G_raw_vs_G_O_eff'][0]} -> G@O={info_c['G_raw_vs_G_O_eff'][1]} | "
                f"D_raw={info_c['D_raw_vs_QKV_D_vs_Rnxt_D_vs_Wlm_D'][0]} -> QKV@D={info_c['D_raw_vs_QKV_D_vs_Rnxt_D_vs_Wlm_D'][1]} "
                f"Rnxt@D={info_c['D_raw_vs_QKV_D_vs_Rnxt_D_vs_Wlm_D'][2]} Wlm@D={info_c['D_raw_vs_QKV_D_vs_Rnxt_D_vs_Wlm_D'][3]}",
                flush=True,
            )
            del g_all, d_all, W_o, W_sh_d, W_qkv_nxt, W_hc
            torch.cuda.empty_cache()

    out = {
        "phase": "zt_final_10_bully_the_network_whole_system_xray",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "floor_criticality_ranking": [(L, d) for d, L in floor_importance],
        "p1_single_floor_knockout": p1_ko,
        "p1_sparse_floors": p1_sparse,
        "p2_bully_backbone_and_wlm": p2_bully,
        "p3_composed_weight_xray": p3_comp,
    }
    _atomic_json_save(out, out_dir / "zt_final_10_bully_the_network_whole_system_xray.json")
    print(f"\n[DONE] ZT-Final 10 complete in {(time.time()-t0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
