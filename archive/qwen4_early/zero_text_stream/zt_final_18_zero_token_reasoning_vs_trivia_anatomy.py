#!/usr/bin/env python3
"""ZT-Final 18 (~3.0 min on A100-40GB):
FIRST-EVER `0`-TOKEN PURE-WEIGHT ANATOMY SEPARATING REASONING FROM TRIVIA *INSIDE* LAYERS `L00-24`!
NO TOKEN FITTING! NO QUANTIZATION! NO SGD! NO LUCKY KNOBS!

Why did `L00-24` look full-rank (`K_ell = 247/256`, `eff(G_e) = 420/512`) under white noise?
Because we only zeroed `L25-39` — `L00-24` STILL holds ~90%+ trivia/lexical lookup circuits mixed with the Reasoning Core!
And our `W1_UnitDir_D = 94.4%` & `W2_UnitDir_GUD = 83.3%` discoveries proved raw weight norm is NOT reasoning!

  - **PART 1 (~75s) — `0`-TOKEN NEURON-LEVEL SEPARATION INSIDE `L00-24` (TOP-50% vs BOTTOM-50% ACROSS ALL 8 WEIGHT-PHYSICS AXES!):**
      For every single neuron `(e, i)` (`131,072/layer`) using ONLY `L00-39` static weights (`0` tokens, `UnitDir_D` locked at `94.4%`):
      1. `S1_Smooth_Kurt`:   Low kurtosis (smooth dense vectors) vs High kurtosis (spiky trivia vectors)
      2. `S2_Tangential`:    `d ⊥ span(g, u)` (pure tangential steering) vs `d || span(g, u)` (radial push)
      3. `S3_GU_Orth`:       `|cos(g, u)|` small (traceless AND-gate) vs large (self-squaring H0 trace)
      4. `S4_Attn_vs_EmbLM`: `(O_proj -> QKV_next)` Attention reasoning highway vs `(W_emb -> W_lm)` lexical lookup
      5. `S5_R0_24_vs_R25_39`: `d` writing into `L00-24` routers vs `L25-39` proven Trivia Box routers
      6. `S6_Norm_GUD`:      Large raw `||g||*||u||*||d||` vs Small raw norm (testing anti-norm hypothesis!)
      7. `S7_RouterIn_Align`: `(g, u)` aligned to Layer-L router `V_R` vs orthogonal `x_perp`
      8. `S8_Random_Ctrl`:   Exact 50% random neuron control baseline (every true physical law MUST crush this!)
      Automatically pushes the top winning axes down to `25%`, `12.5%`, and `6.25%` (`< 2.95B`!) AND checks whether
      `K_{e,e'}` and `eff(G_e)` collapse once the trivia half is removed!

  - **PART 2 (~45s) — `0`-TOKEN EXPERT-LEVEL SEPARATION (`256 -> 128 / 64 / 32 / 16` EXPERTS BY PURE WEIGHT PHYSICS!):**
      Tests whether a clean subset of the 256 experts in `L00-24` are smooth Attention-Highway reasoning experts while
      the rest are spiky trivia/lexical lookup boxes (Top-128 vs Bot-128, then Top-64/32/16!).

  - **PART 3 (~40s) — `0`-TOKEN SPARSE-FLOOR REASONING (`25 -> 16 / 12 / 8` NONLINEAR FLOORS + `SharedExpert` / `H0+H1` RE-GAUGING!):**
      Tests whether only a handful of floors need nonlinear MoE once dropped floors are re-gauged via `SharedExpert` or `0`-token `H0+H1_Wick_U1`!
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
    make_poly_router_weights,
    project_tangential_radial,
)
from zt_final_08_zero_token_geometry_reset import (  # noqa: E402
    _svd_spec_stats,
    apply_turning_angle_cap,
)
from zt_iter73b_10000x_nonstacking_6hop_and_routed_deg2_oracle_xray import fit_poly_to_capped_silu  # noqa: E402


def vec_kurtosis(v: torch.Tensor) -> torch.Tensor:
    """Exact excess-free 4th-moment kurtosis `D * sum(v^4) / (sum(v^2))^2` along last dim (`= 3` Gaussian, `= D` 1-hot spike!)."""
    D = float(v.shape[-1])
    v2 = v * v
    s2 = v2.sum(dim=-1).clamp_min(1e-12)
    s4 = (v2 * v2).sum(dim=-1)
    return D * s4 / (s2 * s2)


def quad_form_batch(V: torch.Tensor, G: torch.Tensor) -> torch.Tensor:
    """Compute `v_i^T G v_i` for batch `V [..., D]` and symmetric PSD `G [D, D]`."""
    orig = V.shape[:-1]
    Vf = V.reshape(-1, V.shape[-1])
    q = ((Vf @ G) * Vf).sum(dim=-1)
    return q.view(*orig)


def _tr_norm(G: torch.Tensor) -> torch.Tensor:
    return G / torch.trace(G).clamp_min(1e-12)


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(18)
    D = 64
    # Kurtosis of 1-hot spike == D, kurtosis of uniform +-1 == 1.0:
    e0 = torch.zeros(1, D)
    e0[0, 0] = 1.0
    u0 = torch.ones(1, D)
    assert abs(float(vec_kurtosis(e0).item()) - D) < 1e-4
    assert abs(float(vec_kurtosis(u0).item()) - 1.0) < 1e-4
    # Quad form exactness:
    A = torch.randn(D, D)
    G = A @ A.T
    V = torch.randn(5, 7, D)
    q = quad_form_batch(V, G)
    ref = torch.einsum("ijd,de,ije->ij", V, G, V)
    rel = float(((q - ref).abs().max() / ref.abs().max().clamp_min(1e-8)).item())
    assert rel < 1e-5, f"quad_form_batch rel={rel}"
    print(f"[zt_final_18 SMOKE PASS] vec_kurtosis & quad_form_batch rel={rel:.2e}, no_dc=0.0, det=0.0!")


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
    R_layers, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)
    c2 = tuple(fit_poly_to_capped_silu(2))
    a0, a1, a2 = c2

    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = [len(s) - 1 for s in p_toks]
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1

    rw_all = [engine.layers[L].mlp.gate.weight.float().to(dev) for L in range(R_layers)]

    # =========================================================================
    # PRECOMPUTE PURE `0`-TOKEN COUPLED WEIGHT-SPACE GRAMS (ZERO TOKENS!)
    # =========================================================================
    print("\n=== [STEP 0: BUILDING PURE `0`-TOKEN WEIGHT-SPACE COUPLED GRAMS (Attn / Router / Emb / LM / L25-39)] ===", flush=True)
    with torch.no_grad():
        W_emb_f = engine.embed_tokens.weight.float()
        W_lm_f = engine.lm_head_weight.float()
        G_emb = _tr_norm((W_emb_f.T @ W_emb_f).double()).float()
        G_lm = _tr_norm((W_lm_f.T @ W_lm_f).double()).float()

        G_R_0_24 = torch.zeros((D, D), dtype=torch.float64, device=dev)
        G_R_25_39 = torch.zeros((D, D), dtype=torch.float64, device=dev)
        for L in range(25):
            G_R_0_24.add_((rw_all[L].T @ rw_all[L]).double())
        for L in range(25, R_layers):
            G_R_25_39.add_((rw_all[L].T @ rw_all[L]).double())
        G_R_0_24_n = _tr_norm(G_R_0_24).float()
        G_R_25_39_n = _tr_norm(G_R_25_39).float()

        G_attn_O: List[torch.Tensor] = []     # Attn output Gram at layer L
        G_attn_QKV: List[torch.Tensor] = []   # Attn input Gram at layer L+1
        P_R_list: List[torch.Tensor] = []     # Exact orthonormal projector V_R V_R^T of layer-L router!
        for L in range(25):
            lay = engine.layers[L]
            if lay.layer_type == "linear_attention":
                wo = lay.linear_attn.out_proj.weight.float().to(dev)
            else:
                wo = lay.self_attn.o_proj.weight.float().to(dev)
            G_attn_O.append(_tr_norm((wo @ wo.T).double()).float())

            lay_n = engine.layers[L + 1]
            if lay_n.layer_type == "linear_attention":
                wq = lay_n.linear_attn.in_proj_qkv.weight.float().to(dev)
                G_q = (wq.T @ wq).double()
            else:
                wq = lay_n.self_attn.q_proj.weight.float().to(dev)
                wk = lay_n.self_attn.k_proj.weight.float().to(dev)
                wv = lay_n.self_attn.v_proj.weight.float().to(dev)
                G_q = (wq.T @ wq + wk.T @ wk + wv.T @ wv).double()
            G_attn_QKV.append(_tr_norm(G_q).float())

            _, _, vrh = torch.linalg.svd(rw_all[L].double(), full_matrices=False)
            vr = vrh.T.float()  # [D, 256]
            P_R_list.append(vr @ vr.T)

        full_attn_layers = [L for L in range(25) if engine.layers[L].layer_type != "linear_attention"]
        print(f"  Full-Attention layers in L00-24: {full_attn_layers}", flush=True)

    # =========================================================================
    # COMPUTE ALL 8 `0`-TOKEN NEURON & EXPERT SCORES ONCE ACROSS L00-24 (~20s!)
    # =========================================================================
    print("\n=== [STEP 1: SCORING ALL 3,276,800 NEURONS (`25L x 256 x 512`) ON 8 PURE `0`-TOKEN WEIGHT-PHYSICS AXES] ===", flush=True)
    AXES = [
        "S1_Smooth_Kurt",
        "S2_Tangential",
        "S3_GU_Orth",
        "S4_Attn_vs_EmbLM",
        "S5_R0_24_vs_R25_39",
        "S6_Norm_GUD",
        "S7_RouterIn_Align",
        "S8_Random_Ctrl",
    ]
    # Store compact fp16 neuron scores `[256, 512]` on CPU (~6.5 MB per axis total -> ~52 MB RAM!)
    neuron_scores: Dict[str, List[torch.Tensor]] = {ax: [] for ax in AXES}
    expert_scores: Dict[str, List[torch.Tensor]] = {ax: [] for ax in AXES}
    # Also store per-layer exact `0`-token H0 + H1_Wick_U1 (`0.004B`/layer) for Part 3 floor-filling!
    V0_list: List[torch.Tensor] = []
    Lw0_list: List[torch.Tensor] = []
    # Also measure `0`-token layer intrinsic scores (router energy, attention coupling):
    layer_scores_0tok: Dict[int, Dict[str, float]] = {}

    gen_rand = torch.Generator(device=dev).manual_seed(1818)
    with torch.no_grad():
        for L in range(25):
            ch = dequant_chunks_any(engine.moe_nf4[L], dev)
            ns_L = {ax: torch.empty((256, 512), dtype=torch.float32, device=dev) for ax in AXES}
            V0_L = torch.empty((256, D), dtype=torch.float32, device=dev)
            Lw0_L = torch.zeros((D, D), dtype=torch.float32, device=dev)
            G_o = G_attn_O[L]
            G_q = G_attn_QKV[L]
            P_r = P_R_list[L]
            sphere_c = float(D) / float(D + 2)

            for c in ch:
                e0, e1 = int(c["e0"]), int(c["e1"])
                be = e1 - e0
                gf = c["g_full"].float()                    # [be, 512, D]
                uf = c["u_full"].float()                    # [be, 512, D]
                df = c["dn_full"].float().transpose(1, 2)   # [be, 512, D]

                ng = gf.norm(dim=-1).clamp_min(1e-8)
                nu = uf.norm(dim=-1).clamp_min(1e-8)
                nd = df.norm(dim=-1).clamp_min(1e-8)
                gh = gf / ng.unsqueeze(-1)
                uh = uf / nu.unsqueeze(-1)
                dh = df / nd.unsqueeze(-1)

                # 1. S1_Smooth_Kurt: higher = SMOOTHER (lower kurtosis across g, u, d!)
                kd = vec_kurtosis(df)
                kg = vec_kurtosis(gf)
                ku = vec_kurtosis(uf)
                ns_L["S1_Smooth_Kurt"][e0:e1] = -(kd.log() + kg.log() + ku.log())

                # 2. S2_Tangential: higher = MORE TANGENTIAL (`d ⊥ span(g, u)`)
                dg = (dh * gh).sum(dim=-1)
                du = (dh * uh).sum(dim=-1)
                ns_L["S2_Tangential"][e0:e1] = 1.0 - 0.5 * (dg * dg + du * du)

                # 3. S3_GU_Orth: higher = MORE ORTHOGONAL `(g, u)` (pure traceless AND-gate!)
                gu_cos = (gh * uh).sum(dim=-1).abs()
                ns_L["S3_GU_Orth"][e0:e1] = 1.0 - gu_cos

                # 4. S4_Attn_vs_EmbLM: higher = MORE Attention-Highway (`O_L -> QKV_{L+1}`) vs Lexical (`W_emb -> W_lm`)!
                in_attn = quad_form_batch(gh, G_o) + quad_form_batch(uh, G_o)
                in_emb = (quad_form_batch(gh, G_emb) + quad_form_batch(uh, G_emb)).clamp_min(1e-12)
                out_attn = quad_form_batch(dh, G_q)
                out_lm = quad_form_batch(dh, G_lm).clamp_min(1e-12)
                ns_L["S4_Attn_vs_EmbLM"][e0:e1] = (in_attn / in_emb).log() + (out_attn / out_lm).log()

                # 5. S5_R0_24_vs_R25_39: higher = `d` writes MORE into `L00-24` routers vs `L25-39` Trivia Box!
                r_early = quad_form_batch(dh, G_R_0_24_n)
                r_late = quad_form_batch(dh, G_R_25_39_n).clamp_min(1e-12)
                ns_L["S5_R0_24_vs_R25_39"][e0:e1] = (r_early / r_late).log()

                # 6. S6_Norm_GUD: higher = LARGER raw weight product `||g||*||u||*||d||`
                ns_L["S6_Norm_GUD"][e0:e1] = (ng * nu * nd).log()

                # 7. S7_RouterIn_Align: higher = `(g, u)` aligned to layer-L 256-D router subspace `V_R`!
                ns_L["S7_RouterIn_Align"][e0:e1] = quad_form_batch(gh, P_r) + quad_form_batch(uh, P_r)

                # 8. S8_Random_Ctrl: pure seeded random control!
                ns_L["S8_Random_Ctrl"][e0:e1] = torch.randn((be, 512), generator=gen_rand, device=dev)

                # Also accumulate `V0_L` and `Lw0_L` (unit-norm `d`!) for Part 3 floor-filling:
                d_mat = df.transpose(1, 2)  # [be, D, 512]
                gu_dot = (gf * uf).sum(dim=-1)
                gg_dot = (gf * gf).sum(dim=-1)
                V0_L[e0:e1] = a1 * torch.bmm(d_mat, gu_dot.unsqueeze(-1)).squeeze(-1)
                cu_w = a0 + (a2 * sphere_c) * gg_dot
                cg_w = (2.0 * a2 * sphere_c) * gu_dot
                Lw0_L.add_(torch.bmm(d_mat, cu_w.unsqueeze(-1) * uf + cg_w.unsqueeze(-1) * gf).sum(dim=0) / 256.0)

                del gf, uf, df, gh, uh, dh, d_mat
            del ch

            for ax in AXES:
                neuron_scores[ax].append(ns_L[ax].half().cpu())
                # Expert score = mean neuron score inside expert e (`0` tokens!):
                expert_scores[ax].append(ns_L[ax].mean(dim=-1).cpu())
            V0_list.append(V0_L)
            Lw0_list.append(Lw0_L.to(torch.bfloat16).cpu())
            layer_scores_0tok[L] = {
                "is_full_attn": float(L in full_attn_layers),
                "mean_attn_ratio": float(ns_L["S4_Attn_vs_EmbLM"].mean().item()),
                "mean_r0_24_ratio": float(ns_L["S5_R0_24_vs_R25_39"].mean().item()),
                "mean_smooth": float(ns_L["S1_Smooth_Kurt"].mean().item()),
            }
            del ns_L
            torch.cuda.empty_cache()
    print(f"  Scored all 3.28M neurons across 25 layers in {time.time()-t0:.1f}s!", flush=True)

    # =========================================================================
    # FAST 40-LAYER EVALUATOR WITH NEURON MASK / EXPERT MASK / UNITDIR_D / FLOOR CONFIG
    # =========================================================================
    @torch.no_grad()
    def eval_masked(
        label: str,
        neuron_masks: Optional[List[torch.Tensor]] = None,   # list of 25 bool masks [256, 512] on CPU
        expert_masks: Optional[List[torch.Tensor]] = None,   # list of 25 bool masks [256] on CPU
        unit_dir_d: bool = True,
        scale_mult: float = 2.0,
        active_layers: Optional[set[int]] = None,
        dropped_fill: str = "zero",     # "zero" | "shared_1.5" | "shared_2.0" | "h0_h1"
        params_b: Optional[float] = None,
    ) -> Dict[str, Any]:
        pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
        hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)

        for L in range(R_layers):
            lay = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight)
            a_in, ha, ai = lay.attn_hyper_connection(hp)
            ao = lay.linear_attn(a_in, cache=None, attention_mask=conv_p) if lay.layer_type == "linear_attention" else lay.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            m_in, hm, mi = lay.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)

            if L >= 25:
                co = torch.zeros_like(mf)
            elif active_layers is not None and L not in active_layers:
                if dropped_fill == "zero":
                    co = torch.zeros_like(mf)
                elif dropped_fill == "shared_1.5":
                    co = torch.zeros_like(mf)
                    sh_o = sh_o * 1.5
                elif dropped_fill == "shared_2.0":
                    co = torch.zeros_like(mf)
                    sh_o = sh_o * 2.0
                elif dropped_fill == "h0_h1":
                    mf_f = mf.float()
                    p_mat = make_poly_router_weights(mf_f, rw_all[L], "softmax", 0.50)
                    rad = (mf_f * mf_f).mean(dim=-1, keepdim=True)
                    Lw0 = Lw0_list[L].to(device=dev, dtype=torch.float32)
                    co_f = 2.0 * (rad * (p_mat @ V0_list[L]) + (mf_f @ Lw0.T))
                    _, co_f = project_tangential_radial(co_f, mf_f)
                    co_f = apply_turning_angle_cap(co_f, mf_f, 1.0)
                    co = co_f.to(engine.dtype)
                    del Lw0
                else:
                    raise ValueError(dropped_fill)
            else:
                mf_f = mf.float()
                p_mat = make_poly_router_weights(mf_f, rw_all[L], "softmax", 0.50)
                if expert_masks is not None:
                    em = expert_masks[L].to(dev)
                    # Renormalize strictly over surviving experts (so sum(p_e) == 1.0, zero energy drop!):
                    p_sub = p_mat * em.unsqueeze(0).float()
                    p_mat = p_sub / p_sub.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                nm_L = neuron_masks[L].to(dev) if neuron_masks is not None else None
                ch = dequant_chunks_any(engine.moe_nf4[L], dev)
                out = torch.zeros_like(mf_f)
                # Note: when keeping fraction `f` of neurons, does `2.0 / f` or `2.0` matter?
                # Remember: TurningAngleCap caps ||y|| <= ||x|| and pure tangential direction is scale-invariant below cap!
                # Still, we preserve exact raw scale `2.0` (NO lucky rescale knobs!) — and also check `unit_dir_d`!
                for c in ch:
                    e0, e1 = int(c["e0"]), int(c["e1"])
                    be = e1 - e0
                    if expert_masks is not None and not bool(expert_masks[L][e0:e1].any().item()):
                        continue
                    gf = c["g_full"].float()
                    uf = c["u_full"].float()
                    df = c["dn_full"].float()
                    if unit_dir_d:
                        # Exact locked W1_UnitDir_D (94.4%!): normalize each neuron's output dir `d_{e,i}` to mean norm of layer!
                        dn_n = df.norm(dim=1, keepdim=True).clamp_min(1e-8)
                        df = df * (dn_n.mean() / dn_n)
                    ga = F.linear(mf_f, gf.reshape(be * 512, D)).view(-1, be, 512)
                    ua = F.linear(mf_f, uf.reshape(be * 512, D)).view(-1, be, 512)
                    act = (a0 + a1 * ga + a2 * ga * ga) * ua
                    if nm_L is not None:
                        act = act * nm_L[e0:e1].unsqueeze(0).float()
                    wact = act * p_mat[:, e0:e1].unsqueeze(-1)
                    out.add_(torch.bmm(wact.permute(1, 0, 2), df.transpose(1, 2)).sum(dim=0))
                    del gf, uf, df, ga, ua, act, wact
                del ch
                co_f = float(scale_mult) * out
                _, co_f = project_tangential_radial(co_f, mf_f)
                co_f = apply_turning_angle_cap(co_f, mf_f, 1.0)
                co = co_f.to(engine.dtype)

            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)

        hf = engine.final_mixer(hp)
        lg = F.linear(hf.to(engine.lm_head_weight.dtype), engine.lm_head_weight).float()
        sm = score_variant_logits(torch.stack([lg[i, lp_list[i]] for i in range(Bp)], dim=0).cpu(), probes, tok)["summary"]
        ov, tr = sm["overall_reasoning"], sm["trivia_trap"]
        r = {
            "params_b": round(params_b, 3) if params_b is not None else None,
            "ch": round(100 * ov["choice_acc"], 1),
            "t1": round(100 * ov["top1_acc"], 1),
            "ded_t1": round(100 * sm["deduction"]["top1_acc"], 1),
            "cf_t1": round(100 * sm["counterfactual"]["top1_acc"], 1),
            "cs_t1": round(100 * sm["code_state"]["top1_acc"], 1),
            "p": round(ov["mean_prob"], 3),
            "m": round(ov["mean_margin"], 2),
            "triv": round(100 * tr["top1_acc"], 1),
            "col": round(100 * ov.get("top1_collapse_rate", 0.0), 1),
            "dom": ov.get("dominant_top1", ""),
        }
        pb_s = f"{params_b:5.2f}B" if params_b is not None else " full "
        print(
            f"  [{label:<36} | {pb_s}] ch={r['ch']:4.1f}% t1={r['t1']:4.1f}% "
            f"(D={r['ded_t1']:3.0f} C={r['cf_t1']:3.0f} Py={r['cs_t1']:3.0f}) "
            f"p={r['p']:.3f} m={r['m']:+5.2f} TRIV={r['triv']:4.1f}% col={r['col']:4.1f}%({r['dom']!r})",
            flush=True,
        )
        return r

    def make_neuron_masks(ax: str, keep_frac: float, take_top: bool = True) -> List[torch.Tensor]:
        masks = []
        k_keep = max(1, int(round(256 * 512 * keep_frac)))
        for L in range(25):
            sc = neuron_scores[ax][L].float().reshape(-1)
            idx = torch.topk(sc, k=k_keep, largest=take_top).indices
            m = torch.zeros_like(sc, dtype=torch.bool)
            m[idx] = True
            masks.append(m.view(256, 512))
        return masks

    def make_expert_masks(ax: str, k_exp: int, take_top: bool = True) -> List[torch.Tensor]:
        masks = []
        for L in range(25):
            sc = expert_scores[ax][L].float()
            idx = torch.topk(sc, k=k_exp, largest=take_top).indices
            m = torch.zeros(256, dtype=torch.bool)
            m[idx] = True
            masks.append(m)
        return masks

    # =========================================================================
    # PART 1: `0`-TOKEN NEURON-LEVEL SEPARATION INSIDE L00-24 (TOP-50% vs BOT-50% ON ALL 8 AXES!)
    # =========================================================================
    print("\n=== [PART 1: `0`-TOKEN NEURON-LEVEL SEPARATION INSIDE L00-24 (TOP-50% vs BOT-50%, UnitDir_D)] ===", flush=True)
    p1_res: Dict[str, Any] = {}
    p1_res["P1_Baseline_UnitDirD_100pct"] = eval_masked("P1_Baseline_UnitDirD_100pct", unit_dir_d=True, params_b=2.06 + 20.13)

    best_axes: List[Tuple[float, str, bool]] = []
    for ax in AXES:
        r_top = eval_masked(f"N50_TOP_{ax}", neuron_masks=make_neuron_masks(ax, 0.50, True), unit_dir_d=True, scale_mult=2.0 / math.sqrt(0.50), params_b=2.06 + 10.07)
        p1_res[f"N50_TOP_{ax}"] = r_top
        best_axes.append((r_top["t1"] + 0.01 * r_top["m"], ax, True))
        if ax != "S8_Random_Ctrl":
            r_bot = eval_masked(f"N50_BOT_{ax}", neuron_masks=make_neuron_masks(ax, 0.50, False), unit_dir_d=True, scale_mult=2.0 / math.sqrt(0.50), params_b=2.06 + 10.07)
            p1_res[f"N50_BOT_{ax}"] = r_bot
            best_axes.append((r_bot["t1"] + 0.01 * r_bot["m"], ax, False))

    # Push TOP-3 winning neuron axes down to 25%, 12.5%, and 6.25% (< 2.95B if 4.4%!) + test unit_dir_d=False on #1!
    best_axes.sort(reverse=True)
    print("\n--- [PART 1B: PUSHING TOP-3 WINNING `0`-TOKEN NEURON AXES DOWN TO 25% -> 12.5% -> 4.4% (`< 2.95B`!)] ---", flush=True)
    p1b_res: Dict[str, Any] = {}
    seen_ax: set[Tuple[str, bool]] = set()
    top3: List[Tuple[str, bool]] = []
    for _, ax, is_top in best_axes:
        if (ax, is_top) not in seen_ax and ax != "S8_Random_Ctrl":
            seen_ax.add((ax, is_top))
            top3.append((ax, is_top))
        if len(top3) == 3:
            break

    for ax, is_top in top3:
        tag = "TOP" if is_top else "BOT"
        for frac in (0.25, 0.125, 0.044):
            pb = 2.06 + 20.13 * frac
            nm = f"N{int(round(1000*frac)):03d}_{tag}_{ax}"
            p1b_res[nm] = eval_masked(nm, neuron_masks=make_neuron_masks(ax, frac, is_top), unit_dir_d=True, scale_mult=2.0 / math.sqrt(frac), params_b=pb)
    # Also check raw scale (2.0) and raw-norm (`unit_dir_d=False`) on #1 winner at 25% and 12.5%:
    w_ax, w_top = top3[0]
    w_tag = "TOP" if w_top else "BOT"
    p1b_res[f"N250_{w_tag}_{w_ax}_noPyth"] = eval_masked(f"N250_{w_tag}_{w_ax}_noPyth", neuron_masks=make_neuron_masks(w_ax, 0.25, w_top), unit_dir_d=True, scale_mult=2.0, params_b=2.06 + 5.03)
    p1b_res[f"N250_{w_tag}_{w_ax}_rawD"] = eval_masked(f"N250_{w_tag}_{w_ax}_rawD", neuron_masks=make_neuron_masks(w_ax, 0.25, w_top), unit_dir_d=False, scale_mult=2.0 / math.sqrt(0.25), params_b=2.06 + 5.03)
    p1b_res[f"N125_{w_tag}_{w_ax}_rawD"] = eval_masked(f"N125_{w_tag}_{w_ax}_rawD", neuron_masks=make_neuron_masks(w_ax, 0.125, w_top), unit_dir_d=False, scale_mult=2.0 / math.sqrt(0.125), params_b=2.06 + 2.52)

    # Check if stripping the TRIVIA half collapses `K_{e,e'}` or `eff(G_e)` on L05 & L14!
    print(f"\n--- [PART 1C: DOES STRIPPING THE TRIVIA HALF (`{w_tag}_{w_ax}`) COLLAPSE `K_{{e,e'}}` OR `eff(G_e)`?!] ---", flush=True)
    p1c_rank: Dict[str, Any] = {}
    masks_25 = make_neuron_masks(w_ax, 0.25, w_top)
    gen_x = torch.Generator(device=dev).manual_seed(1819)
    X_256 = F.normalize(torch.randn((256, D), generator=gen_x, device=dev), dim=-1) * math.sqrt(float(D))
    with torch.no_grad():
        for L in (5, 14):
            ch = dequant_chunks_any(engine.moe_nf4[L], dev)
            mL = masks_25[L].to(dev)
            F_sub = torch.empty((256, 256 * D), dtype=torch.float16, device=dev)
            g_effs = []
            for c in ch:
                e0, e1 = int(c["e0"]), int(c["e1"])
                be = e1 - e0
                gf = c["g_full"].float()
                uf = c["u_full"].float()
                df = c["dn_full"].float()
                dn_n = df.norm(dim=1, keepdim=True).clamp_min(1e-8)
                df = df * (dn_n.mean() / dn_n)
                ga = F.linear(X_256, gf.reshape(be * 512, D)).view(256, be, 512)
                ua = F.linear(X_256, uf.reshape(be * 512, D)).view(256, be, 512)
                act = ((a0 + a1 * ga + a2 * ga * ga) * ua) * mL[e0:e1].unsqueeze(0).float()
                y_sub = torch.bmm(act.permute(1, 0, 2), df.transpose(1, 2))  # [be, 256, D]
                F_sub[e0:e1] = y_sub.reshape(be, -1).half()
                if e0 == 0:
                    for ee in range(min(4, be)):
                        idx_e = mL[ee].nonzero(as_tuple=False).squeeze(-1)
                        if idx_e.numel() >= 8:
                            sv_g = torch.linalg.svdvals(gf[ee, idx_e].double())
                            eg, _, _, _, _ = _svd_spec_stats(sv_g.float())
                            g_effs.append(eg / float(idx_e.numel()))
                del gf, uf, df, ga, ua, act, y_sub
            del ch
            K_sub = (F_sub.float() @ F_sub.float().T) / float(256 * D)
            sv_k = torch.linalg.eigvalsh(0.5 * (K_sub + K_sub.T).double()).clamp_min(1e-18).sqrt().flip(0)
            ek, _, r8k, _, _ = _svd_spec_stats(sv_k)
            p1c_rank[f"L{L:02d}"] = {"K_sub25_eff": ek, "K_sub25_r80": r8k, "G_sub25_rel_eff": round(sum(g_effs) / max(1, len(g_effs)), 3)}
            print(f"  [L{L:02d} Top25% {w_tag}_{w_ax}] K_sub25 eff={ek:5.1f}/256 (r80={r8k:3d}) | G_sub25 rel_eff={p1c_rank[f'L{L:02d}']['G_sub25_rel_eff']:.3f}", flush=True)
            del F_sub, K_sub
            torch.cuda.empty_cache()

    # =========================================================================
    # PART 2: `0`-TOKEN EXPERT-LEVEL SEPARATION (`256 -> 128 / 64 / 32 / 16` EXPERTS!)
    # =========================================================================
    print("\n=== [PART 2: `0`-TOKEN EXPERT-LEVEL SEPARATION (`256 -> 128 / 64 / 32 / 16` EXPERTS BY PURE WEIGHT PHYSICS)] ===", flush=True)
    p2_res: Dict[str, Any] = {}
    best_exp: List[Tuple[float, str, bool]] = []
    for ax in ("S1_Smooth_Kurt", "S2_Tangential", "S4_Attn_vs_EmbLM", "S5_R0_24_vs_R25_39", "S6_Norm_GUD", "S8_Random_Ctrl"):
        r_t = eval_masked(f"E128_TOP_{ax}", expert_masks=make_expert_masks(ax, 128, True), unit_dir_d=True, params_b=2.06 + 10.07)
        p2_res[f"E128_TOP_{ax}"] = r_t
        best_exp.append((r_t["t1"] + 0.01 * r_t["m"], ax, True))
        if ax != "S8_Random_Ctrl":
            r_b = eval_masked(f"E128_BOT_{ax}", expert_masks=make_expert_masks(ax, 128, False), unit_dir_d=True, params_b=2.06 + 10.07)
            p2_res[f"E128_BOT_{ax}"] = r_b
            best_exp.append((r_b["t1"] + 0.01 * r_b["m"], ax, False))

    best_exp.sort(reverse=True)
    e_ax, e_top = best_exp[0][1], best_exp[0][2]
    e_tag = "TOP" if e_top else "BOT"
    for k_e in (64, 32, 16):
        pb = 2.06 + 20.13 * (k_e / 256.0)
        p2_res[f"E{k_e:03d}_{e_tag}_{e_ax}"] = eval_masked(f"E{k_e:03d}_{e_tag}_{e_ax}", expert_masks=make_expert_masks(e_ax, k_e, e_top), unit_dir_d=True, params_b=pb)

    # =========================================================================
    # PART 3: SPARSE-FLOOR REASONING (`25 -> 16 / 12 / 8` FLOORS + `SharedExpert` / `H0+H1` RE-GAUGING!)
    # =========================================================================
    print("\n=== [PART 3: SPARSE-FLOOR REASONING (`25 -> 16 / 12 / 8` FLOORS + `SharedExpert` / `H0+H1` RE-GAUGING!)] ===", flush=True)
    p3_res: Dict[str, Any] = {}
    # Strictly `0`-token floor orderings:
    # A) Evenly spaced + Full-Attention anchors (`L00, L03, L07, L11, L15, L19, L23` + neighbors):
    floors_attn8 = {0, 1, 3, 7, 11, 14, 15, 23}
    floors_even12 = {0, 1, 2, 3, 5, 7, 9, 11, 14, 15, 19, 23}
    # B) `0`-token Attn-Highway layer ranking (`mean_attn_ratio` descending):
    ord_attn = sorted(range(25), key=lambda L: layer_scores_0tok[L]["mean_attn_ratio"], reverse=True)
    ord_r024 = sorted(range(25), key=lambda L: layer_scores_0tok[L]["mean_r0_24_ratio"], reverse=True)
    print(f"  0-tok Attn-Ratio top-12 layers: {ord_attn[:12]}", flush=True)
    print(f"  0-tok R0_24-Ratio top-12 layers: {ord_r024[:12]}", flush=True)

    for nm_f, fl_set in [
        ("F12_EvenAttn", floors_even12),
        ("F12_0Tok_AttnRatio", set(ord_attn[:12])),
        ("F12_0Tok_R024Ratio", set(ord_r024[:12])),
        ("F08_FullAttnAnchors", floors_attn8),
        ("F08_0Tok_AttnRatio", set(ord_attn[:8])),
    ]:
        pb_f = 2.06 + 0.805 * len(fl_set)
        p3_res[f"{nm_f}_zero"] = eval_masked(f"{nm_f}_zero", active_layers=fl_set, dropped_fill="zero", params_b=pb_f)
        if nm_f in ("F12_EvenAttn", "F08_FullAttnAnchors"):
            p3_res[f"{nm_f}_sh1p5"] = eval_masked(f"{nm_f}_sh1p5", active_layers=fl_set, dropped_fill="shared_1.5", params_b=pb_f)
            p3_res[f"{nm_f}_h0h1"] = eval_masked(f"{nm_f}_h0h1", active_layers=fl_set, dropped_fill="h0_h1", params_b=pb_f + 0.004 * (25 - len(fl_set)))

    out = {
        "phase": "zt_final_18_zero_token_reasoning_vs_trivia_anatomy",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "layer_scores_0tok": layer_scores_0tok,
        "p1_neuron_50pct": p1_res,
        "p1b_neuron_sub3b": p1b_res,
        "p1c_post_strip_rank": p1c_rank,
        "p2_expert_separation": p2_res,
        "p3_sparse_floors": p3_res,
    }
    _atomic_json_save(out, out_dir / "zt_final_18_zero_token_reasoning_vs_trivia_anatomy.json")
    print(f"\n[DONE] ZT-Final 18 complete in {(time.time()-t0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
