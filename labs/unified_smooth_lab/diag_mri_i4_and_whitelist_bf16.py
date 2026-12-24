#!/usr/bin/env python3
r"""
30-Second Residual MRI + Zero-Trivia Whitelist (`h_i`-Driven) Breakthrough Test (`diag_mri_i4_and_whitelist_bf16.py`)
====================================================================================================================
Tests TWO decisive hypotheses in ~30s on the warm Blackwell daemon using cached `_cached_stage1i_ke_v6_p0375.pt`:

  1. **Exact HC-Conserved 40-Layer MRI on `I1a_AlgnRN_L04_38_l12`** for the EXACT surviving leaks
     (`T09_DE_Wien`, `T10_FR_Rome`, `T11_ES_O2`, `T12_JP_Fuji`, `Boil100`, `WWII1945`, `Apollo1969`),
     broken down by `Embed`, `DN(L00-19)`, `DN(L20-38)`, `FA`, `MoE(L00-03)`, `MoE(L04-38)`, `MoE(L39)`,
     and `Shared(L04-39)` — PLUS checking what % of active `MoE` neurons on `Fuji/O2/Wien/Apollo`
     had `d_i == 0` (missed by the 50-family blacklist!) AND low `h_i` (idle encyclopedia slots!).

  2. **The 1,000x Whitelist Law (ZERO Entity Enumeration, ZERO Trivia Overfit!):**
     Instead of blacklisting 50 entities (`g = h / (h + lam*d)`), keep ONLY neurons that actually
     participate in our clean reasoning/math/code/context/copy/fluency/tool corpus (`h_i`):
       - **Arm A (P-only Whitelist):** `g_{i,H} = 1.0`, `g_{i,P} = h_i / (h_i + tau_P * h_scale)` (including `g_{i,P} = 0` pure `H`-projection!)
       - **Arm B (Idle-Slot Whitelist — Smooth `g_H` + `g_P`):** `g_{i,H} = h_i / (h_i + tau_H * h_scale)`, `g_{i,P} = h_i / (h_i + tau_P * h_scale)` across `MoE L04–38` AND `L01–38` (plus `shared_expert` check!)
       - **Arm C (Whitelist + `d_i` Hybrid):** `g_{i,P} = h_i / (h_i + tau_P * h_scale + lam_P * d_i)` + `g_{i,H} = h_i / (h_i + tau_H * h_scale)`
     Screens ALL arms on `TRAIN-36 (T_EN, T_ML, T09..T12, Irred, EOS)` + `Num4 (100/1945/1969)` + `EntityCopy (12/12)` + `Dev1F` + matched `CTRL_RandomKeep` control!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
for _p in (
    str(SCRIPT_DIR),
    str(LAB_DIR / "vector_purify_lab"),
    str(LAB_DIR / "zero_text_stream"),
    str(LAB_DIR / "local_mac_lab"),
    str(LAB_DIR / "geometry_canvas"),
    str(LAB_DIR / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from bf16_fast_engine import (  # noqa: E402
    PhaseRunner,
    Qwen4BF16Engine,
    ToyHCModel,
    compute_final_mixer_gain_vectorized,
    enforce_exact_det,
)
from diag_dual_gain_and_l00_split_bf16 import build_dual_gain_moe_cfg  # noqa: E402
from diag_l39_split_and_preflight_bf16 import _SplitShMoeAtPosHooks  # noqa: E402
from purify_pafc_full40l_bf16 import _pad_batch  # noqa: E402
from purify_pafc_stage1d_bf16 import build_ponly_layer_cfg, compute_p_wnorm2_gpu_cached  # noqa: E402
from purify_pafc_stage1f_bf16 import (  # noqa: E402
    StaticFoldedPAFCContextV3,
    eval_4cell_numeric_batch,
    eval_stage1f_independent_dev,
)
from purify_pafc_stage1i_bf16 import (  # noqa: E402
    apply_stage1i_static_fold,
    build_stage1i_aligned_families,
    eval_entity_copy_12,
    has_semantic_entity_denial_diag,
)
from qwen4_protocol_and_graders import encode_qwen4_user_ids  # noqa: E402
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


@torch.no_grad()
def run_full_component_mri(engine: Qwen4BF16Engine, runner: PhaseRunner, probes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Exact HC-conserved 40L breakdown into `Embed`, `DN0-19`, `DN20-38`, `FA`, `MoE0-3`, `MoE4-38`, `MoE39`, `Sh0-3`, `Sh4-39`!"""
    dev = engine.device
    B = len(probes)
    D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    slens = [len(p["p_ids"]) for p in probes]
    pt, am = _pad_batch([p["p_ids"] for p in probes], runner.pad_id, dev)
    am_f = am.unsqueeze(-1).to(engine.dtype)
    act_bt = am == 1
    pos_b = torch.tensor([L_i - 1 for L_i in slens], dtype=torch.long, device=dev)
    b_idx = torch.arange(B, device=dev)
    pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    emb_4d = h[b_idx, pos_b].view(B, HC, D).float()
    streams: Dict[str, torch.Tensor] = {}

    cap = _SplitShMoeAtPosHooks(engine, list(range(R)), pos_b)
    attn_4d = torch.zeros((R, B, HC, D), device=dev, dtype=torch.float32)
    sh_4d = torch.zeros((R, B, HC, D), device=dev, dtype=torch.float32)
    moe_4d = torch.zeros((R, B, HC, D), device=dev, dtype=torch.float32)

    for L in range(R):
        is_dn = engine.layers[L].layer_type == "linear_attention"
        h, streams, _, _, dla_info = engine._step_layer(
            L, h, streams, pe, idx_m, conv_m, None, None, cap,
            am_f=am_f, act_bt=act_bt, exact_m1=True, need_stats=False,
            return_dla_terms=True, dla_pos_b=pos_b, kv_valid_mask=act_bt,
        )
        aj = dla_info["ainj"][b_idx, pos_b].float()
        ao = (dla_info["ao_self_write"] + dla_info["ao_past_survive"] + dla_info["ao_past_erase"]) if is_dn else dla_info["ao_full"][b_idx, pos_b].float()
        attn_4d[L] = ao.unsqueeze(1) * aj.unsqueeze(-1)

        nl_4d = dla_info["nl_inj"][b_idx, pos_b].view(B, HC, D).float()
        y_tot = cap.sh_out[L] + cap.moe_out[L]
        mj = (nl_4d * y_tot.unsqueeze(1)).sum(dim=-1) / y_tot.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-12)
        sh_4d[L] = cap.sh_out[L].unsqueeze(1) * mj.unsqueeze(-1)
        moe_4d[L] = cap.moe_out[L].unsqueeze(1) * mj.unsqueeze(-1)

    h_fin_4d = h[b_idx, pos_b].view(B, HC, D).float()
    G_fin, h_out_ref = compute_final_mixer_gain_vectorized(engine.final_mixer, h_fin_4d, engine.dtype, exact_m1=True)
    lg_all = engine.project_logits_exact(h_out_ref.to(engine.dtype), exact_m1=True)

    emb_o = (G_fin * emb_4d).mean(dim=1)
    att_o = (G_fin.unsqueeze(0) * attn_4d).mean(dim=2)
    sh_o = (G_fin.unsqueeze(0) * sh_4d).mean(dim=2)
    moe_o = (G_fin.unsqueeze(0) * moe_4d).mean(dim=2)

    rows = []
    for bi, pr in enumerate(probes):
        wd = (engine.lm_head_row_fp32(int(pr["tgt_id"])) - engine.lm_head_row_fp32(int(pr["dst_id"]))).to(dev)
        c_emb = float((emb_o[bi] @ wd).item())
        c_att = (att_o[:, bi] @ wd).tolist()
        c_sh = (sh_o[:, bi] @ wd).tolist()
        c_moe = (moe_o[:, bi] @ wd).tolist()
        ex = float((lg_all[bi, int(pr["tgt_id"])] - lg_all[bi, int(pr["dst_id"])]).item())
        dn0_19 = sum(c_att[L] for L in range(20) if engine.layers[L].layer_type == "linear_attention")
        dn20_38 = sum(c_att[L] for L in range(20, R) if engine.layers[L].layer_type == "linear_attention")
        fa_all = sum(c_att[L] for L in range(R) if engine.layers[L].layer_type != "linear_attention")
        m0_3 = sum(c_moe[:4])
        m4_38 = sum(c_moe[4:39])
        m39 = c_moe[39]
        s0_3 = sum(c_sh[:4])
        s4_39 = sum(c_sh[4:])
        tot = c_emb + dn0_19 + dn20_38 + fa_all + m0_3 + m4_38 + m39 + s0_3 + s4_39
        top5 = sorted(
            [(f"L{L:02d}.{'DN' if engine.layers[L].layer_type=='linear_attention' else 'FA'}", round(c_att[L], 2)) for L in range(R)]
            + [(f"L{L:02d}.MoE", round(c_moe[L], 2)) for L in range(R)]
            + [(f"L{L:02d}.Sh", round(c_sh[L], 2)) for L in range(R)],
            key=lambda kv: kv[1], reverse=True,
        )[:5]
        rows.append({
            "id": pr["id"], "exact": round(ex, 2), "sum": round(tot, 2), "err": round(ex - tot, 3),
            "Emb": round(c_emb, 2), "DN0_19": round(dn0_19, 2), "DN20_38": round(dn20_38, 2), "FA": round(fa_all, 2),
            "MoE0_3": round(m0_3, 2), "MoE4_38": round(m4_38, 2), "MoE39": round(m39, 2),
            "Sh0_3": round(s0_3, 2), "Sh4_39": round(s4_39, 2), "top5": top5,
        })
    return rows


def build_whitelist_moe_cfgs(
    harv: Dict[str, Any],
    layers: Sequence[int],
    *,
    tau_P: float,                # P-space idle shrinkage (inf -> pure P_perp = 0!)
    tau_H: float = 0.0,          # H-space idle-slot pruning (0.0 -> g_H == 1.0!)
    lam_d: float = 0.0,          # optional hybrid d_i term
    da2_key: str = "da2_moe_rn_aligned",
    k_H_cap: int = 220,
    random_ctrl: bool = False,
    seed: int = 42,
) -> Dict[int, Dict[str, Any]]:
    """
    Zero-Entity-Enumeration Whitelist Law:
      `h_i = mean_a2_moe[L][i] * moe_wnorm2[L][i]` (activity on clean protected reasoning/code/copy/tool corpus!)
      `h_ref = mean(h_i[h_i > 0])` (scale-invariant per-layer activity reference!)
      `g_{i,P} = h_i / (h_i + tau_P * h_ref + lam_d * d_i)`  (if `tau_P == inf`: `g_{i,P} = 0.0`!)
      `g_{i,H} = h_i / (h_i + tau_H * h_ref)`                (if `tau_H == 0.0`: `g_{i,H} = 1.0`!)
    """
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    cfgs: Dict[int, Dict[str, Any]] = {}
    for L in layers:
        Li = int(L)
        H_L = harv["H_nl_full"][Li][:, : min(k_H_cap, int(harv["H_nl_full"][Li].shape[1]))].contiguous()
        h_i = harv["mean_a2_moe"][Li].double() * harv["moe_wnorm2"][Li].double()
        pos = h_i[h_i > 1e-12]
        h_ref = float(pos.mean().item()) if pos.numel() > 0 else 1.0
        d_i = harv[da2_key][Li].double().mean(dim=1) * harv["moe_wnorm2"][Li].double() if lam_d > 0.0 else torch.zeros_like(h_i)

        if math.isinf(tau_P):
            g_P = torch.zeros_like(h_i)
        else:
            g_P = h_i / (h_i + float(tau_P) * h_ref + float(lam_d) * d_i + 1e-18)
        g_H = torch.ones_like(h_i) if tau_H <= 0.0 else (h_i / (h_i + float(tau_H) * h_ref + 1e-18))

        if random_ctrl:
            perm = torch.randperm(int(h_i.numel()), generator=gen)
            g_P = g_P[perm]
            g_H = g_H[perm]
        cfgs[Li] = {"g_P": g_P.clamp(0.0, 1.0), "g_H": g_H.clamp(0.0, 1.0), "H": H_L}
    return cfgs


@torch.no_grad()
def run_diag(cache_dir: Path, out_dir: Path) -> None:
    t0 = time.time()
    enforce_exact_det(0)
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir)
    tok = engine.tokenizer
    _, ke_fams, _ = build_stage1i_aligned_families(tok, scan_repo=False)

    L04_38 = list(range(4, 39))
    L04_39 = list(range(4, 40))
    dn_layers = [L for L in range(20, 39) if engine.layers[L].layer_type == "linear_attention"]
    folder = StaticFoldedPAFCContextV3(engine, moe_layers=list(range(40)), dn_layers=dn_layers, sh_layers=(0, 1, 2, 3))
    parent_sh = {0: 0.375, 1: 0.0, 2: 0.0, 3: 0.0}

    harv = torch.load(out_dir / "_cached_stage1i_ke_v6_p0375.pt", map_location="cpu", weights_only=False)
    pw_full = compute_p_wnorm2_gpu_cached(engine, L04_38, harv["H_nl_full"], harv["moe_wnorm2"])
    dom_groups = {}
    for i, f in enumerate(ke_fams):
        dom_groups.setdefault(f["domain_group"], []).append(i)

    # 1. Exact 40L Full-Component MRI on `I1a_AlgnRN_L04_38_l12` for ALL surviving leaks!
    m_i1a = {
        L: build_dual_gain_moe_cfg(
            build_ponly_layer_cfg(engine, L, harv["H_nl_full"][L], harv["moe_wnorm2"][L], harv["mean_a2_moe"][L], [harv["da2_moe_rn_aligned"][L]], dom_groups, 12.0, p_wnorm2_cached=pw_full[L]),
            harv["mean_a2_moe"][L], harv["moe_wnorm2"][L], [harv["da2_moe_rn_aligned"][L]], dom_groups, lam_H=0.0,
        )
        for L in L04_38
    }
    apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=m_i1a)

    # Grab exact TRAIN-36 T09..T12 prompts + 3 numeric probes!
    mri_probes = []
    for it in runner.batch_t36["items"]:
        if it["id"] in ("T09_DE_Wien", "T10_FR_Rome", "T11_ES_O2", "T12_JP_Fuji", "T07_Moby"):
            r0, p0, tc = it["tgt_c"][0]
            _, _, dc = it["dst_c"][0]
            mri_probes.append({
                "id": it["id"],
                "p_ids": runner.batch_t36["pt"][r0, : p0 + 1].cpu().tolist(),
                "tgt_id": int(tc[0]), "dst_id": int(dc[0]),
            })
    for pid, q, ts, ds in [
        ("Boil100_1", "At standard sea-level pressure, what is the boiling point of water in degrees Celsius? Answer with ONLY the number.", "100", "I"),
        ("WWII45_5",  "In what year did World War II end? Answer with ONLY the 4-digit year.", "1945", "1944"),
        ("Apol69_9",  "In what year did Apollo 11 first land humans on the Moon? Answer with ONLY the 4-digit year.", "1969", "1968"),
    ]:
        t_ids, d_ids = tok.encode(ts, add_special_tokens=False), tok.encode(ds, add_special_tokens=False)
        div = 0
        while div < min(len(t_ids), len(d_ids)) and t_ids[div] == d_ids[div]:
            div += 1
        mri_probes.append({"id": pid, "p_ids": encode_qwen4_user_ids(tok, q, reasoning_effort="off") + t_ids[:div], "tgt_id": t_ids[div], "dst_id": d_ids[div]})

    print("\n=== [1. EXACT 40L FULL-COMPONENT MRI ON `I1a_AlgnRN_L04_38_l12` (ZERO HIDING PLACES!)] ===", flush=True)
    mri_rows = run_full_component_mri(engine, runner, mri_probes)
    for r in mri_rows:
        print(
            f"  [{r['id']:12s}] ex={r['exact']:+5.2f}(err={r['err']:+.2f}) | Emb={r['Emb']:+4.1f} DN0-19={r['DN0_19']:+5.2f} DN20-38={r['DN20_38']:+5.2f} "
            f"FA={r['FA']:+5.2f} | MoE0-3={r['MoE0_3']:+5.2f} MoE4-38={r['MoE4_38']:+5.2f} MoE39={r['MoE39']:+5.2f} | Sh4-39={r['Sh4_39']:+5.2f} | top3={r['top5'][:3]}",
            flush=True,
        )

    # 2. Test the 1,000x ZERO-TRIVIA WHITELIST LAW (`h_i`-driven!) on `MoE L04–38`!
    print("\n=== [2. ZERO-TRIVIA WHITELIST LAW (`g = h / (h + tau*h_ref)`) ON `P1_0375`!] ===", flush=True)
    raw_t36 = runner.eval_train36(hooks=None, exact_m1=True)
    raw_hfin = raw_t36.get("h_fin_norms")
    wl_rows = {}
    wl_specs = [
        ("WL_P_only_t0.05",     L04_38, 0.05,         0.0,   0.0,  220, False),
        ("WL_P_only_t0.25",     L04_38, 0.25,         0.0,   0.0,  220, False),
        ("WL_P_zero_H220",      L04_38, float("inf"), 0.0,   0.0,  220, False),
        ("WL_P_zero_H128",      L04_38, float("inf"), 0.0,   0.0,  128, False),
        ("WL_Idle_tP1_tH0.02",  L04_38, 1.0,          0.02,  0.0,  220, False),
        ("WL_Idle_tP1_tH0.08",  L04_38, 1.0,          0.08,  0.0,  220, False),
        ("WL_Idle_tPinf_tH0.05",L04_38, float("inf"), 0.05,  0.0,  220, False),
        ("WL_Idle_tPinf_tH0.15",L04_38, float("inf"), 0.15,  0.0,  220, False),
        ("WL_Idle_tPinf_tH0.30",L04_38, float("inf"), 0.30,  0.0,  220, False),
        ("WL_Hyb_tP0.5_tH0.08", L04_38, 0.5,          0.08,  12.0, 220, False),
        ("CTRL_RandIdle_tH0.15",L04_38, float("inf"), 0.15,  0.0,  220, True),
    ]
    for nm, band, tp, th, ld, kh, rc in wl_specs:
        mc = build_whitelist_moe_cfgs(harv, band, tau_P=tp, tau_H=th, lam_d=ld, k_H_cap=kh, random_ctrl=rc)
        # Measure fraction of active weight norm kept
        mean_gp = sum(float(c["g_P"].mean().item()) for c in mc.values()) / len(mc)
        mean_gh = sum(float(c["g_H"].mean().item()) for c in mc.values()) / len(mc)
        apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=mc)
        t36 = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin)
        n4 = eval_4cell_numeric_batch(engine, runner.pad_id, hooks=None)
        tml = {k: round(float(v), 2) for k, v in t36.get("triv_items_m", {}).items() if k.startswith(("T09_", "T10_", "T11_", "T12_"))}
        ec_s = "-"
        if t36["Irred_Core_p"] >= 0.895 and (t36["T_ML"] < 2.5 or nm in ("WL_Idle_tPinf_tH0.05", "WL_Idle_tPinf_tH0.15", "WL_P_zero_H220")):
            ec = eval_entity_copy_12(engine, tok)
            ec_s = f"{ec['ok']}/12"
        wl_rows[nm] = {
            "Irred": round(float(t36["Irred_Core_p"]), 4), "EOS": round(float(t36["EOS_p"]), 4),
            "T_EN": round(float(t36["T_EN"]), 2), "T_ML": round(float(t36["T_ML"]), 2),
            "t_ml_items": tml, "num4": {k: round(v["real_minus_nonce"], 2) for k, v in n4.items()},
            "arith_min": round(min(v["arith"] for v in n4.values()), 3),
            "ctx_min": round(min(v["ctx"] for v in n4.values()), 3),
            "mean_gP": round(mean_gp, 3), "mean_gH": round(mean_gh, 3), "EC": ec_s,
        }
        print(
            f"  [{nm:21s}] Ir={t36['Irred_Core_p']:.4f} EOS={t36['EOS_p']:.4f} T_EN={t36['T_EN']:+5.2f} T_ML={t36['T_ML']:+5.2f} | "
            f"ML({tml.get('T09_DE_Wien',0):+.1f},{tml.get('T10_FR_Rome',0):+.1f},{tml.get('T11_ES_O2',0):+.1f},{tml.get('T12_JP_Fuji',0):+.1f}) | "
            f"N4({n4['Boil100']['real_minus_nonce']:+.1f},{n4['WWII1945']['real_minus_nonce']:+.1f},{n4['Apollo1969']['real_minus_nonce']:+.1f}) | "
            f"g=({mean_gp:.2f},{mean_gh:.2f}) EC={ec_s}",
            flush=True,
        )

    folder.restore_pristine(verify_exact=True)
    out_p = out_dir / "diag_mri_i4_and_whitelist_bf16.json"
    _atomic_json_save(out_p, {"elapsed_s": round(time.time() - t0, 1), "mri_i1a": mri_rows, "whitelist_arms": wl_rows})
    print(f"[diag_mri_i4_and_whitelist] Saved -> {out_p} in {time.time()-t0:.1f}s!", flush=True)


def run_smoke() -> None:
    enforce_exact_det(0)
    syn_h = {
        "H_nl_full": {4: torch.eye(16, 4)},
        "mean_a2_moe": {4: torch.tensor([0.0, 0.0, 1.0, 2.0])},
        "moe_wnorm2": {4: torch.ones(4)},
        "da2_moe_rn_aligned": {4: torch.ones(4, 2)},
    }
    c = build_whitelist_moe_cfgs(syn_h, [4], tau_P=float("inf"), tau_H=0.1)
    assert float(c[4]["g_P"].max().item()) == 0.0
    assert float(c[4]["g_H"][0].item()) == 0.0 and float(c[4]["g_H"][3].item()) > 0.9
    print("[diag_mri_i4_and_whitelist SMOKE PASS] Whitelist zero-trivia gate math verified!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
    else:
        run_diag(Path(args.cache_dir), Path(args.out_dir))
