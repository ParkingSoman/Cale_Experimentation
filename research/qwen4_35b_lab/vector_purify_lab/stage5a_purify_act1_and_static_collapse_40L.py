#!/usr/bin/env python3
"""Stage 5A: Pure-Geometry Act-1 (`L00-L25`) Purification + Zero-Fitting Direct Static Weight Collapse (`L00-L39`).

STRICT ZERO-FITTING DISCIPLINE:
  - ZERO token walks!
  - ZERO self-generated rollouts!
  - ZERO Cholesky ridge regression / trajectory fitting!
  - ZERO human text, ZERO SGD, ZERO quantization, ALL 40 layers alive, `no_dc == 0.0`, `det == 0.0`!

Uses ONLY Qwen4's own static weights + bare-ID `[A, A]` / `[A, rev(A)]` / `[A, shift(A)]` vs. `T=1` impulse pings:
  - **Part 1 — Complete 40-Layer Act-1 (`L00-L25`) Pure-Geometry X-Ray (Never Done Before!):**
      1. Computes exact bare-ID GroupSym `[A, A]`/`rev`/`shift` vs. isolated `T=1` (Attn-OFF) impulse energy
         `E_gsym[L]` & `E_t1[L]` across ALL 40 layers `L00..L39` (previously only `L24..L39` was measured!).
      2. Computes exact **100% static-weight Input Key Laser Alignment** (`W_emb @ g_hat` across all 248,320 rows:
         `in_peak_z`, `in_peak_norm_ratio`) for every neuron in `L00..L25` — the exact Act-1 dual of Act-2's
         `W_lm @ d_hat`! (0 forward passes!)
      3. Computes static `Q_ctrl_ext` alignment for `L00..L25` too.
      Caches `/content/vp_out/stage5a_act1_0tok_stats.pt` so future pure-geometry experiments load in 0.2s!

  - **Part 2 — Act-2 (`L26-L39`, `11.27B`) Direct Zero-Fitting Static Weight Survival:**
      No walks, no rollouts, no ridge regression! Simply keeps ONLY the top `K` surviving neurons per layer
      (`K = 2048, 1024, 512, 256` out of `131,072` — deleting `98.4%–99.8%` of Act-2 weights directly!)
      using their exact original untouched `(g, u, d)` weights scaled strictly by `N1_CleanDN285`'s continuous
      geometry, and verifies LIVE on `42p` + `9` Socratic + `8` Natural Chats!

  - **Part 3 — Act-1 (`L00-L25`, `20.9B`) Pure-Geometry Purification + Static Weight-Space Collapse Audit:**
      Tests 4 pure-geometry Act-1 purifiers (on top of `N1_CleanDN285`, ZERO fitting!):
        * `A1_GSymWiener_L10_25`: Continuous Bayesian GroupSym-vs-T1 Wiener on `L10..L25` (`Q_ctrl` protected!)
        * `A2_GSymWiener_L06_25`: Continuous Bayesian GroupSym-vs-T1 Wiener on `L06..L25`
        * `A3_GSymWiener_All_L00_25`: Continuous Bayesian GroupSym-vs-T1 Wiener across ALL `L00..L25`
        * `A4_StaticWembLaser_L00_25`: 100% static-weight `W_emb` input laser-key damping (`0` forward passes!)
        * `A5_QStatPerpAttn_Proj_L06_25`: Pure static/impulse `Q_stat_perp_attn` input projection (`W_up (I - beta Q Q^T)`)
        * `A6_GSym_Plus_StaticWemb_L00_25`: Joint Act-1 continuous GroupSym Wiener + static `W_emb` key damping
        * `A7_GSym_Plus_PreSiLU_L10_25`: Act-1 GroupSym Wiener + pre-SiLU `z`-mirror on `L10..L25`
      Measures BOTH live Socratic fluency AND the **TRUE post-purification static weight-space collapse**
      (how many neurons survive, how much `256`-expert static Gram rank `K_eff` drops, and how much of
      `L00..L25` survives direct zero-fitting neuron pruning (`K = 4096 / 8192 / 16384` out of `131,072`!)!).
"""
from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
for _p in (
    str(THIS_DIR),
    str(LAB_DIR / "zero_text_stream"),
    str(LAB_DIR / "local_mac_lab"),
    str(LAB_DIR / "geometry_canvas"),
    str(LAB_DIR / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from honest_eval import (  # noqa: E402
    build_honest_42_probes,
    evaluate_42_probes_exact,
    evaluate_live_socratic_8,
    set_exact_det,
)
from stage1_vector_anatomy_40L import _atomic_json_save, _eff_rank_from_evals  # noqa: E402
from stage2b_vector_purify_iter2 import compute_0tok_groupsym_wiener_and_wlm_stats  # noqa: E402
from stage2d_eos_pure_0tok import compute_moe_ctrl_alignment  # noqa: E402
from stage3_final_audit_and_natural_socratic import run_natural_socratic_for_model  # noqa: E402
from stage4a_e2plus_bugfix_0tok import (  # noqa: E402
    build_continuous_bayesian_moe_wiener,
    build_continuous_static_dn_masks,
)
from zero_token_ops import (  # noqa: E402
    MoEPurifySpec,
    apply_gate_fn,
    fold_ctrl_protected_dn_out_proj,
    make_purified_moe_fn,
)


# ---------------------------------------------------------------------------
# 1. 100% Static-Weight `W_emb` Input-Key Laser Scan for Act 1 (`0` Forward Passes!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_static_wemb_input_laser_stats(
    engine: Any,
    lmin: int = 0,
    lmax: int = 25,
) -> Dict[str, Any]:
    """100% static weight algebra (`0` forward passes!): scan every Act-1 neuron's `g_hat` against all 248K `W_emb` rows.

    Measures:
      - `in_peak_z[L]` (`[256, 512]`): `max_v (W_emb[v] . g_hat) / rms_v` — sharp key detector for 1 token!
      - `in_peak_norm_ratio[L]` (`[256, 512]`): `||W_emb[argmax]|| / median(||W_emb||)` — rare entity vs structural!
      - `d_norm[L]` (`[256, 512]`): exact static `||w_down||_2` per neuron!
    """
    from zt_engine_utils import dequant_chunks_any  # noqa: E402

    t0 = time.time()
    dev = engine.device
    D = int(engine.D)
    W_emb_bf16 = engine.embed_tokens.weight.to(device=dev, dtype=torch.bfloat16)
    emb_norms = engine.embed_tokens.weight.float().norm(dim=1)
    emb_norm_med = float(emb_norms.median().item())

    in_pz: Dict[int, torch.Tensor] = {}
    in_pnr: Dict[int, torch.Tensor] = {}
    d_norm: Dict[int, torch.Tensor] = {}
    diag: Dict[str, Any] = {}

    n_chunk = 2048
    for L in range(lmin, lmax + 1):
        chunks = dequant_chunks_any(engine.moe_nf4[L], dev)
        pz_all = torch.zeros(256 * 512, dtype=torch.float32, device=dev)
        pnr_all = torch.zeros(256 * 512, dtype=torch.float32, device=dev)
        dn_all = torch.zeros(256 * 512, dtype=torch.float32, device=dev)
        for ch in chunks:
            e0, e1 = int(ch["e0"]), int(ch["e1"])
            be = e1 - e0
            gf = ch["g_full"].float().reshape(be * 512, D)
            g_hat = (gf / gf.norm(dim=1, keepdim=True).clamp_min(1e-8)).to(torch.bfloat16)
            dn_all[e0 * 512 : e1 * 512] = ch["dn_full"].float().norm(dim=1).reshape(-1)
            m_tot = g_hat.shape[0]
            for s0 in range(0, m_tot, n_chunk):
                s1 = min(s0 + n_chunk, m_tot)
                gh = g_hat[s0:s1]
                dots = torch.matmul(gh, W_emb_bf16.T)  # [c, V] bf16
                max_v, max_i = dots.max(dim=1)
                rms_v = dots.float().pow(2).mean(dim=1).sqrt().clamp_min(1e-6)
                base = e0 * 512
                pz_all[base + s0 : base + s1] = max_v.float() / rms_v
                pnr_all[base + s0 : base + s1] = emb_norms[max_i] / max(emb_norm_med, 1e-6)
                del dots
            del gf, g_hat
        del chunks
        in_pz[L] = pz_all.view(256, 512).cpu().to(torch.float16).contiguous()
        in_pnr[L] = pnr_all.view(256, 512).cpu().to(torch.float16).contiguous()
        d_norm[L] = dn_all.view(256, 512).cpu().to(torch.float16).contiguous()
        diag[f"L{L:02d}"] = {
            "in_pz_med": round(float(pz_all.median().item()), 2),
            "in_pz_q90": round(float(torch.quantile(pz_all, 0.90).item()), 2),
            "frac_rare_in": round(float((pnr_all > 1.05).float().mean().item()), 3),
        }
    torch.cuda.empty_cache()
    print(f"  [Static W_emb Laser Scan L{lmin:02d}-L{lmax:02d}] Done in {time.time() - t0:.1f}s (0 forward passes!)", flush=True)
    return {"in_peak_z": in_pz, "in_peak_norm_ratio": in_pnr, "d_norm": d_norm, "diag": diag}


# ---------------------------------------------------------------------------
# 2. Pure Zero-Fitting Direct Static-Weight Survival Operator (`0` Ridge, `0` Walks!)
# ---------------------------------------------------------------------------

def build_direct_static_survival_mask(
    score_2d: torch.Tensor,   # [256, 512] pure static/impulse survival score
    keep_k: int,              # exact number of neurons to keep (out of 131,072!)
) -> torch.Tensor:
    """Binary survival mask (`[256, 512]` fp32) keeping ONLY the top `keep_k` original neurons (`0` fitting!)."""
    flat = score_2d.float().reshape(-1)
    k = min(int(keep_k), int(flat.numel()))
    mask = torch.zeros_like(flat)
    top_i = torch.topk(flat, k=k).indices
    mask[top_i] = 1.0
    return mask.view(256, 512).contiguous()


def build_continuous_static_wemb_attenuator(
    in_peak_z: Dict[int, torch.Tensor],
    in_peak_norm_ratio: Dict[int, torch.Tensor],
    ctrl_align: Dict[int, torch.Tensor],
    lmin: int = 0,
    lmax: int = 25,
    pz_center: float = 5.5,
    pz_temp: float = 1.0,
    pnr_center: float = 1.02,
    pnr_temp: float = 0.06,
    floor_val: float = 0.05,
) -> Dict[int, torch.Tensor]:
    """100% static-weight (`0` forward passes!) smooth rare-entity input-key attenuator for Act 1 (`L00-L25`).

    Damps ONLY neurons whose `g_hat` is BOTH a sharp single-token laser (`in_peak_z > pz_center`) AND
    targets a high-norm rare entity row of `W_emb` (`in_peak_norm_ratio > pnr_center`), while keeping
    `Q_ctrl_ext` & broad/structural reasoning gates smoothly at `1.0`!
    """
    out: Dict[int, torch.Tensor] = {}
    for L in range(lmin, lmax + 1):
        pz = in_peak_z[L].float()
        pnr = in_peak_norm_ratio[L].float()
        ca = ctrl_align[L].float()
        ca_med, ca_std = ca.median(), ca.std().clamp_min(1e-4)
        p_ctrl = torch.sigmoid((ca - (ca_med + 1.8 * ca_std)) / (0.40 * ca_std).clamp_min(1e-6))
        p_laser = torch.sigmoid((pz - float(pz_center)) / float(pz_temp))
        p_rare = torch.sigmoid((pnr - float(pnr_center)) / float(pnr_temp))
        p_key_trivia = (p_laser * p_rare * (1.0 - p_ctrl)).clamp(0.0, 1.0)
        out[L] = (1.0 - (1.0 - float(floor_val)) * p_key_trivia).clamp(float(floor_val), 1.0).contiguous()
    return out


@torch.no_grad()
def measure_static_weight_expert_collapse(
    engine: Any,
    neuron_scales: Dict[int, torch.Tensor],  # L -> [256, 512]
    sample_layers: Tuple[int, ...] = (0, 5, 10, 15, 20, 24, 28, 36, 39),
) -> Dict[str, Any]:
    """Measure pure static weight-space survival & expert collapse (`0` walks, `0` rollouts, `0` text!).

    For each layer `L`:
      - Fraction of neurons with `scale < 0.10` / `< 0.25`
      - Neurons needed for `90%` & `95%` of total weighted Frobenius norm `sum_n scale_n * ||g_n|| * ||u_n|| * ||d_n||`
      - Exact `256 x 256` static expert output Gram effective rank (`K_eff` from `W_down_e diag(s_e) W_up_e`!)
    """
    from zt_engine_utils import dequant_chunks_any  # noqa: E402

    dev = engine.device
    D = int(engine.D)
    out: Dict[str, Any] = {}
    for L in sample_layers:
        sc = neuron_scales.get(L, torch.ones(256, 512)).to(dev).float()
        chunks = dequant_chunks_any(engine.moe_nf4[L], dev)
        mass_all = torch.zeros(256 * 512, dtype=torch.float32, device=dev)
        # Compact static signature of each expert: sum_j s_{e,j} (u_{e,j} . g_{e,j}) d_{e,j} -> [256, D] + random-free W_d diag(s) W_u^T probe!
        exp_sig = torch.zeros((256, D), dtype=torch.float32, device=dev)
        exp_frob = torch.zeros(256, dtype=torch.float32, device=dev)
        for ch in chunks:
            e0, e1 = int(ch["e0"]), int(ch["e1"])
            gw = ch["g_full"].float()
            uw = ch["u_full"].float()
            dn = ch["dn_full"].float()  # [be, D, 512]
            s_ch = sc[e0:e1]            # [be, 512]
            nm = s_ch * gw.norm(dim=2) * uw.norm(dim=2) * dn.norm(dim=1)  # [be, 512]
            mass_all[e0 * 512 : e1 * 512] = nm.reshape(-1)
            exp_frob[e0:e1] = nm.pow(2).sum(dim=1).sqrt()
            # Static degree-1+2 expert mean output vector (exact Wick expectation E_{x~N(0,I)}[y_e(x)] = 0.5 * sum_j s_j (g_j . u_j) d_j!)
            ug = (gw * uw).sum(dim=2) * s_ch  # [be, 512]
            exp_sig[e0:e1] = torch.einsum("edk,ek->ed", dn, ug)
            del gw, uw, dn
        del chunks

        tot_m = float(mass_all.sum().clamp_min(1e-12).item())
        ms, _ = torch.sort(mass_all, descending=True)
        cs = torch.cumsum(ms, dim=0) / tot_m
        n90 = int((cs < 0.90).sum().item()) + 1
        n95 = int((cs < 0.95).sum().item()) + 1
        gram_e = exp_sig @ exp_sig.T
        keff, kr80, kr90 = _eff_rank_from_evals(torch.linalg.eigvalsh(0.5 * (gram_e + gram_e.T)))
        out[f"L{L:02d}"] = {
            "mean_scale": round(float(sc.mean().item()), 4),
            "frac_lt_010": round(float((sc < 0.10).float().mean().item()), 4),
            "frac_lt_025": round(float((sc < 0.25).float().mean().item()), 4),
            "n_for_90pct_mass": n90,
            "frac_90pct": round(n90 / float(256 * 512), 4),
            "n_for_95pct_mass": n95,
            "wick_exp_gram_er_r80": [keff, kr80],
        }
    return out


def make_composed_40L_moe_fn(
    engine: Any,
    spec_act1: Optional[MoEPurifySpec],
    spec_act2: MoEPurifySpec,
) -> Callable[[int, torch.Tensor, Any], torch.Tensor]:
    """Compose an Act-1 (`L00-25`) pure-geometry spec with an Act-2 (`L26-39`) pure-geometry spec seamlessly."""
    fn_a1 = make_purified_moe_fn(engine, spec_act1) if spec_act1 is not None else None
    fn_a2 = make_purified_moe_fn(engine, spec_act2)

    @torch.no_grad()
    def _fn(L: int, x_flat: torch.Tensor, layer: Any) -> torch.Tensor:
        if L >= 26:
            return fn_a2(L, x_flat, layer)
        if fn_a1 is not None:
            return fn_a1(L, x_flat, layer)
        y_raw, _ = engine.moe_nf4[L](x_flat, layer.mlp.gate.weight, mirror_cap=None)
        return y_raw

    return _fn


def _run_smoke() -> None:
    set_exact_det()
    sc = torch.rand(256, 512)
    m = build_direct_static_survival_mask(sc, keep_k=512)
    assert int(m.sum().item()) == 512
    pz = {0: torch.tensor([[2.0, 9.0, 9.0]])}
    pnr = {0: torch.tensor([[0.85, 0.85, 1.25]])}
    ca = {0: torch.tensor([[0.10, 0.10, 0.10]])}
    att = build_continuous_static_wemb_attenuator(pz, pnr, ca, lmin=0, lmax=0)
    assert float(att[0][0, 0].item()) > 0.95 and float(att[0][0, 2].item()) < 0.15
    print("[stage5a_purify_act1_and_static_collapse_40L SMOKE PASS] Direct static survival mask & static W_emb attenuator verified!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/vp_out")
    args = ap.parse_args()

    if args.smoke:
        _run_smoke()
        return

    set_exact_det()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    ob = torch.load(out_dir / "stage4a_e2plus_oracle.pt", map_location="cpu", weights_only=False)
    st1 = torch.load(out_dir / "stage1_vector_stats.pt", map_location="cpu", weights_only=False)
    T = st1["tensors"]

    from zt_engine_utils import load_engine_adaptive  # noqa: E402

    print("[Stage 5A] Loading 40L engine + folding CleanDN285 algebraically (0 walks, 0 rollouts, 0 fitting!)...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    probes = build_honest_42_probes()

    # Permanently fold CleanDN285 continuous DeltaNet attenuation into out_proj.weight (0 runtime hooks!)
    Q_ctrl = ob["Q_ctrl"].float()
    dn_clean_cont, i_dn_clean = build_continuous_static_dn_masks(
        st1["mixer_heads"], Q_ctrl, lmin=30, lmax=38, tau_mid=25.0, score_center=2.85, score_temp=0.25, s_min=0.06
    )
    for L_k, (hm_t, _qc) in dn_clean_cont.items():
        L_int = int(L_k)
        la = engine.layers[L_int].linear_attn
        la.out_proj.weight.data.copy_(fold_ctrl_protected_dn_out_proj(la.out_proj.weight.data, hm_t.float(), int(la.head_v_dim), Q_ctrl))

    # -----------------------------------------------------------------------
    # PART 1: Complete 40-Layer Pure-Geometry Stats (`L00-L39` GroupSym + Static W_emb Laser + Q_ctrl!)
    # -----------------------------------------------------------------------
    cache_5a = out_dir / "stage5a_act1_0tok_stats.pt"
    if cache_5a.exists():
        s5a = torch.load(cache_5a, map_location="cpu", weights_only=False)
        print(f"  [Part 1] Loaded cached 40L pure-geometry stats from {cache_5a}", flush=True)
    else:
        print("\n=== Part 1: Computing 40-Layer Pure-Geometry Stats (Bare-ID [A,A]/T=1 + Static W_emb Laser!) ===", flush=True)
        gs40 = compute_0tok_groupsym_wiener_and_wlm_stats(engine, lmin=0, lmax=39, n_seqs=48, half_len=16, seed=2026)
        wemb_laser = compute_static_wemb_input_laser_stats(engine, lmin=0, lmax=25)
        ctrl_align_40 = compute_moe_ctrl_alignment(engine, Q_ctrl, lmin=0, lmax=39)
        s5a = {
            "E_gsym": gs40["E_gsym"],
            "E_t1": gs40["E_t1"],
            "gsym_diag": gs40["layer_diag"],
            "in_peak_z": wemb_laser["in_peak_z"],
            "in_peak_norm_ratio": wemb_laser["in_peak_norm_ratio"],
            "d_norm_0_25": wemb_laser["d_norm"],
            "wemb_diag": wemb_laser["diag"],
            "ctrl_align": ctrl_align_40,
        }
        torch.save(s5a, cache_5a)
        print(f"  [Part 1] Saved 40L pure-geometry cache -> {cache_5a}", flush=True)

    # Print Act-1 GroupSym vs T=1 static dominance across L00..L25!
    print("\n--- Act-1 (`L00-L25`) Bare-ID GroupSym vs T=1 & Static W_emb Key Summary ---", flush=True)
    for L in (0, 2, 4, 6, 8, 10, 12, 15, 18, 20, 22, 24, 25):
        eg = s5a["E_gsym"][L].float()
        e1 = s5a["E_t1"][L].float()
        w_ratio = (eg / (eg + e1).clamp_min(1e-12))
        wd = s5a["wemb_diag"][f"L{L:02d}"]
        print(
            f"  [L{L:02d}] mean(Eg/(Eg+E1))={w_ratio.mean():.3f} | frac(E1>2*Eg)={(e1 > 2.0 * eg).float().mean():.3f} | "
            f"frac(E1>5*Eg)={(e1 > 5.0 * eg).float().mean():.3f} | in_pz_q90={wd['in_pz_q90']:.2f} rare_in={wd['frac_rare_in']:.3f}",
            flush=True,
        )

    # Reconstruct certified Act-2 N1_CleanDN285 spec
    sg_40 = {L: T["s_g"][L].float().view(256, 512).contiguous() for L in range(40)}
    sg_26 = {L: sg_40[L] for L in range(26, 40)}
    gb_26 = {int(k): v.float() for k, v in ob["gate_blend_by_layer"].items()}
    ns_26 = {int(k): v.float() for k, v in ob["neuron_scale_by_layer"].items()}
    spec_act2_base = MoEPurifySpec(
        "Act2_N1_Base", 26, 39, gate_mode=str(ob["gate_mode"]), gate_c=float(ob["gate_c"]),
        s_g_by_layer=sg_26, gate_blend_by_layer=gb_26, top_k=int(ob["top_k"]),
        router_temp=float(ob["router_temp"]), neuron_scale_by_layer=ns_26,
    )

    # -----------------------------------------------------------------------
    # PART 2: Act-2 (`L26-L39`, `11.27B`) Direct Zero-Fitting Static Weight Survival!
    # -----------------------------------------------------------------------
    print("\n=== Part 2: Act-2 (`L26-L39`, 11.27B) Direct ZERO-FITTING Static Weight Survival (`0` Walks, `0` Ridge!) ===", flush=True)
    # Compute static/impulse survival score for every neuron in L26..L39: scale * sqrt(E_gsym) * (1 + 2*ctrl_align_z)!
    act2_surv_score: Dict[int, torch.Tensor] = {}
    for L in range(26, 40):
        eg = s5a["E_gsym"][L].float().clamp_min(0.0)
        ca = s5a["ctrl_align"][L].float()
        ca_z = ((ca - ca.median()) / ca.std().clamp_min(1e-4)).clamp_min(0.0)
        # Pure untouched survival score: surviving scale * contextual energy + explicit static ctrl boost!
        act2_surv_score[L] = ns_26[L] * eg.sqrt() * (1.0 + 0.5 * ca_z)

    part2_res: Dict[str, Any] = {}
    for keep_k in (4096, 2048, 1024, 512, 256):
        ns_k = {L: ns_26[L] * build_direct_static_survival_mask(act2_surv_score[L], keep_k=keep_k) for L in range(26, 40)}
        sp_k = MoEPurifySpec(
            f"Act2_DirectStatic_K{keep_k}", 26, 39, gate_mode=spec_act2_base.gate_mode, gate_c=spec_act2_base.gate_c,
            s_g_by_layer=sg_26, gate_blend_by_layer=gb_26, top_k=spec_act2_base.top_k,
            router_temp=spec_act2_base.router_temp, neuron_scale_by_layer=ns_k,
        )
        mfn = make_purified_moe_fn(engine, sp_k)
        r42 = evaluate_42_probes_exact(engine, probes, moe_fn=mfn, head_masks=None)
        params_M = round((14 * keep_k * 3 * 2048) / 1e6, 1)
        rec = {"keep_k": keep_k, "act2_params_M": params_M, "42p": {k: v for k, v in r42.items() if k != "per_probe"}}
        print(
            f"  [Act2 DirectStatic K={keep_k:4d}/131k ({params_M:5.1f}M, 0 fit!)] REAS={r42['reas_seq_ch']:5.1f}% (m={r42['reas_margin']:+5.2f}) | "
            f"OB={r42['ob_seq_ch']:5.1f}% (m={r42['ob_margin']:+5.2f}) | ENGp={r42['triv_eng_prob']:.3f} MLp={r42['triv_ml_prob']:.3f} H={r42['triv_all_ent']:.2f}",
            flush=True,
        )
        if keep_k in (2048, 512):
            lv = evaluate_live_socratic_8(engine, moe_fn=mfn, head_masks=None, max_new_tokens=128, batched=True)
            rec["live"] = lv
            print(
                f"     -> LIVE B=9: reas={lv['reas_pass']} ob={lv['ob_pass']} abs={lv['abstain_pass']} "
                f"leak={lv['triv_facts_leaked']} max_reas_r4={lv['max_reas_rep4']:.3f}",
                flush=True,
            )
            if keep_k == 2048:
                rec["natural"] = run_natural_socratic_for_model(engine, f"Act2_DirectStatic_K{keep_k}", mfn, None)
        part2_res[f"K{keep_k}"] = rec
        del mfn
        torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # PART 3: Act-1 (`L00-L25`, `20.9B`) Pure-Geometry Purification + Static Collapse Census!
    # -----------------------------------------------------------------------
    print("\n=== Part 3: Act-1 (`L00-L25`, 20.9B) Pure-Geometry Purification (`0` Walks, `0` Rollouts, `0` Fitting!) ===", flush=True)
    # Build smooth Q_ctrl_ext protection for L00..L25
    p_non_ctrl_0_25: Dict[int, torch.Tensor] = {}
    for L in range(26):
        ca = s5a["ctrl_align"][L].float()
        ca_med, ca_std = ca.median(), ca.std().clamp_min(1e-4)
        p_ctrl = torch.sigmoid((ca - (ca_med + 1.8 * ca_std)) / (0.40 * ca_std).clamp_min(1e-6))
        p_non_ctrl_0_25[L] = (1.0 - p_ctrl).clamp(0.0, 1.0).contiguous()

    # Continuous Bayesian GroupSym-vs-T1 Wiener on Act-1 (ZERO hard cutoffs!)
    w_act1_lam15 = build_continuous_bayesian_moe_wiener(s5a["E_gsym"], s5a["E_t1"], p_non_ctrl_0_25, lam=1.5, lmin=0, lmax=25, floor_val=0.05)
    w_act1_lam30 = build_continuous_bayesian_moe_wiener(s5a["E_gsym"], s5a["E_t1"], p_non_ctrl_0_25, lam=3.0, lmin=0, lmax=25, floor_val=0.02)
    # 100% static-weight W_emb input laser-key attenuator (`0` forward passes!)
    w_wemb_static = build_continuous_static_wemb_attenuator(s5a["in_peak_z"], s5a["in_peak_norm_ratio"], s5a["ctrl_align"], lmin=0, lmax=25, floor_val=0.05)
    # Combined Act-1 static + GroupSym
    w_act1_comb = {L: (w_act1_lam15[L] * w_wemb_static[L]).clamp(0.02, 1.0) for L in range(26)}
    # Static Q_stat_perp_attn from Stage 1 (already cached!)
    q_stat_0_25 = {L: T["Q_stat_perp_attn"][L].float() for L in range(26)}

    act1_cands: List[Tuple[str, MoEPurifySpec, Dict[int, torch.Tensor]]] = [
        ("A1_GSymLam15_L10_25",
         MoEPurifySpec("A1", 10, 25, gate_mode="raw", top_k=8, router_temp=1.0, neuron_scale_by_layer={L: w_act1_lam15[L] for L in range(10, 26)}),
         {**{L: w_act1_lam15[L] for L in range(10, 26)}, **ns_26}),
        ("A2_GSymLam30_L10_25",
         MoEPurifySpec("A2", 10, 25, gate_mode="raw", top_k=8, router_temp=1.0, neuron_scale_by_layer={L: w_act1_lam30[L] for L in range(10, 26)}),
         {**{L: w_act1_lam30[L] for L in range(10, 26)}, **ns_26}),
        ("A3_GSymLam15_L06_25",
         MoEPurifySpec("A3", 6, 25, gate_mode="raw", top_k=8, router_temp=1.0, neuron_scale_by_layer={L: w_act1_lam15[L] for L in range(6, 26)}),
         {**{L: w_act1_lam15[L] for L in range(6, 26)}, **ns_26}),
        ("A4_GSymLam15_ALL_L00_25",
         MoEPurifySpec("A4", 0, 25, gate_mode="raw", top_k=8, router_temp=1.0, neuron_scale_by_layer=w_act1_lam15),
         {**w_act1_lam15, **ns_26}),
        ("A5_StaticWembLaser_ALL_L00_25",
         MoEPurifySpec("A5", 0, 25, gate_mode="raw", top_k=8, router_temp=1.0, neuron_scale_by_layer=w_wemb_static),
         {**w_wemb_static, **ns_26}),
        ("A6_GSymLam15_Plus_WembLaser_ALL_L00_25",
         MoEPurifySpec("A6", 0, 25, gate_mode="raw", top_k=8, router_temp=1.0, neuron_scale_by_layer=w_act1_comb),
         {**w_act1_comb, **ns_26}),
        ("A7_GSymLam15_Plus_PreSiLU085_L10_25",
         MoEPurifySpec("A7", 10, 25, gate_mode="presilu_z_pos", gate_c=0.85, s_g_by_layer=sg_40, gate_blend_by_layer=p_non_ctrl_0_25, top_k=8, router_temp=1.0, neuron_scale_by_layer={L: w_act1_lam15[L] for L in range(10, 26)}),
         {**{L: w_act1_lam15[L] for L in range(10, 26)}, **ns_26}),
        ("A8_QStatPerpAttn_Beta08_L06_25",
         MoEPurifySpec("A8", 6, 25, gate_mode="raw", top_k=8, router_temp=1.0, q_up=q_stat_0_25, beta_up=0.80),
         {**ns_26}),
    ]

    part3_res: Dict[str, Any] = {}
    for nm, sp_a1, ns_full in act1_cands:
        mfn = make_composed_40L_moe_fn(engine, sp_a1, spec_act2_base)
        r42 = evaluate_42_probes_exact(engine, probes, moe_fn=mfn, head_masks=None)
        part3_res[nm] = {"42p": {k: v for k, v in r42.items() if k != "per_probe"}}
        print(
            f"  [{nm:40s}] REAS={r42['reas_seq_ch']:5.1f}% (m={r42['reas_margin']:+5.2f}) | "
            f"OB={r42['ob_seq_ch']:5.1f}% (m={r42['ob_margin']:+5.2f}) | "
            f"ENGp={r42['triv_eng_prob']:.3f} MLp={r42['triv_ml_prob']:.3f} H={r42['triv_all_ent']:.2f}",
            flush=True,
        )
        del mfn
        torch.cuda.empty_cache()

    # Live-test the Top 3 full-Act1 candidates (`A4`, `A6`, `A2` or best viable!) + measure exact post-purification static weight collapse!
    cand_dict = {c[0]: c for c in act1_cands}
    live_picks = ["A4_GSymLam15_ALL_L00_25", "A6_GSymLam15_Plus_WembLaser_ALL_L00_25", "A2_GSymLam30_L10_25"]
    for nm in live_picks:
        _, sp_a1, ns_full = cand_dict[nm]
        mfn = make_composed_40L_moe_fn(engine, sp_a1, spec_act2_base)
        lv = evaluate_live_socratic_8(engine, moe_fn=mfn, head_masks=None, max_new_tokens=128, batched=True)
        part3_res[nm]["live"] = lv
        print(
            f"  [LIVE {nm:36s}] reas={lv['reas_pass']} ob={lv['ob_pass']} abs={lv['abstain_pass']} "
            f"leak={lv['triv_facts_leaked']} max_reas_r4={lv['max_reas_rep4']:.3f}",
            flush=True,
        )
        del mfn
        torch.cuda.empty_cache()

    # Measure static weight-space collapse BEFORE vs AFTER Act-1+Act-2 purification (`0` walks, `0` rollouts!)
    print("\n=== Part 4: Static Weight-Space Collapse Audit (Raw 35B vs. Full-40L Purified A6!) ===", flush=True)
    collapse_raw = measure_static_weight_expert_collapse(engine, {})
    collapse_a6 = measure_static_weight_expert_collapse(engine, {**w_act1_comb, **ns_26})
    for lk in sorted(collapse_a6.keys()):
        r0, r1 = collapse_raw[lk], collapse_a6[lk]
        print(
            f"  [{lk}] mean_sc: 1.00->{r1['mean_scale']:.3f} | lt025={100*r1['frac_lt_025']:4.1f}% | "
            f"90%mass: {r0['n_for_90pct_mass']:6d} -> {r1['n_for_90pct_mass']:6d} ({100*r1['frac_90pct']:4.1f}%) | "
            f"Wick_K_eff: {r0['wick_exp_gram_er_r80'][0]:5.1f} -> {r1['wick_exp_gram_er_r80'][0]:5.1f}",
            flush=True,
        )

    # Also test DIRECT ZERO-FITTING neuron survival across ALL 40 LAYERS (`K_act1 = 16384, 8192` + `K_act2 = 2048` -> ~3.3B..1.7B MoE, 0 fitting!)
    print("\n=== Part 5: Full-40L Direct ZERO-FITTING Static Weight Survival Test (`0` Walks, `0` Ridge!) ===", flush=True)
    part5_res: Dict[str, Any] = {}
    act1_surv_score = {
        L: w_act1_comb[L] * s5a["E_gsym"][L].float().clamp_min(0.0).sqrt() * s5a["d_norm_0_25"][L].float()
        for L in range(26)
    }
    ns_a2_k2048 = {L: ns_26[L] * build_direct_static_survival_mask(act2_surv_score[L], keep_k=2048) for L in range(26, 40)}
    sp_a2_k2048 = MoEPurifySpec(
        "Act2_K2048", 26, 39, gate_mode=spec_act2_base.gate_mode, gate_c=spec_act2_base.gate_c,
        s_g_by_layer=sg_26, gate_blend_by_layer=gb_26, top_k=spec_act2_base.top_k,
        router_temp=spec_act2_base.router_temp, neuron_scale_by_layer=ns_a2_k2048,
    )
    for k_a1 in (32768, 16384, 8192):
        ns_a1_k = {L: w_act1_comb[L] * build_direct_static_survival_mask(act1_surv_score[L], keep_k=k_a1) for L in range(26)}
        sp_a1_k = MoEPurifySpec(f"Act1_K{k_a1}", 0, 25, gate_mode="raw", top_k=8, router_temp=1.0, neuron_scale_by_layer=ns_a1_k)
        mfn = make_composed_40L_moe_fn(engine, sp_a1_k, sp_a2_k2048)
        r42 = evaluate_42_probes_exact(engine, probes, moe_fn=mfn, head_masks=None)
        lv = evaluate_live_socratic_8(engine, moe_fn=mfn, head_masks=None, max_new_tokens=128, batched=True)
        moe_B = round(((26 * k_a1 + 14 * 2048) * 3 * 2048) / 1e9, 3)
        part5_res[f"Act1_K{k_a1}__Act2_K2048"] = {
            "k_act1": k_a1, "k_act2": 2048, "surviving_moe_B": moe_B,
            "42p": {k: v for k, v in r42.items() if k != "per_probe"},
            "live": lv,
        }
        print(
            f"  [DirectStatic 40L K1={k_a1:5d} K2=2048 (MoE={moe_B:.2f}B, 0 fit!)] "
            f"42p REAS={r42['reas_seq_ch']:5.1f}% OB={r42['ob_seq_ch']:5.1f}% ENGp={r42['triv_eng_prob']:.3f} MLp={r42['triv_ml_prob']:.3f} | "
            f"LIVE reas={lv['reas_pass']} ob={lv['ob_pass']} abs={lv['abstain_pass']} leak={lv['triv_facts_leaked']} r4={lv['max_reas_rep4']:.3f}",
            flush=True,
        )
        del mfn
        torch.cuda.empty_cache()

    report = {
        "phase": "stage5a_purify_act1_and_static_collapse_40L",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "dn_clean_info": i_dn_clean,
        "wemb_diag": s5a["wemb_diag"],
        "part2_act2_direct_static": part2_res,
        "part3_act1_purify": part3_res,
        "part4_static_collapse": {"raw": collapse_raw, "a6_purified": collapse_a6},
        "part5_full40L_direct_static": part5_res,
    }
    out_json = out_dir / "stage5a_purify_act1_and_static_collapse_40L.json"
    _atomic_json_save(out_json, report)
    print(f"\n[Stage 5A DONE in {report['elapsed_min']} min] Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
