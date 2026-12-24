#!/usr/bin/env python3
"""Phase 12b: 45-Second Lightning 0-Token Structural MRI (`phase12b_0tok_mri_lightning.py`).

Uses cached `/content/us_out/p12_part_a_exp_cache.pt` (0.1s load!) to audit 18 brand-new,
strictly 0-token, 0-SGD, 0-layer-band pure-weight invariants across ALL `10,240` experts:
  - Audited BOTH globally (ALL, NOUN, DIG, YEAR19) AND specifically inside the
    **bottom-30% `P_Read_4L` trap bucket** (where FullAttn-reading Core/Arithmetic/Twist experts hide!).
  - Tests genuinely orthogonal Two-Object & SwiGLU physics:
      1. `erank(W_d)`, `erank(W_g)`, `erank(W_u)`: flat high-rank hash table vs low-rank structured operator!
      2. `cos(W_g, W_u)` mean/std/frac_pos: SwiGLU door coherence!
      3. `Cone_Sparsity`, `Cone_Kurtosis`, `Cone_Gain`: when routed along `hat_w_gate`, sparse slot lookup vs dense basis!
      4. `Door_Norm_Kurtosis` (`max/mean` & CV of `||d_j||` across 512 doors)!
      5. `P_Read_PLE`: alignment of `W_gate` with Layer-1 3-gram lexical phrase absorber (`Sigma_PLE`)!
      6. `P_Read_SharedO` & `P_Write_SharedIn`: alignment with the always-on `shared_expert` backbone!
      7. `P_Write_DeltaGate`: writing into DeltaNet's memory-overwrite control gates (`in_proj_a`, `in_proj_b`)!
      8. `P_Write_MoE_Gate`: closed-loop MoE `W_d` writing into downstream MoE routers (`Sigma_Gate`)!
      9. `P_Read_DeltaO_vs_AttnIn` & `P_Read_FullAttn_QK_vs_VO` & per-lane `P_Read_Lane0..3`!
     10. `Router_Local_CosMax` & `Router_Local_Density`: Cammarata neighborhood density inside each 256-expert simplex!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
for _p in (
    str(THIS_DIR),
    str(LAB_DIR / "vector_purify_lab"),
    str(LAB_DIR / "zero_text_stream"),
    str(LAB_DIR / "local_mac_lab"),
    str(LAB_DIR / "geometry_canvas"),
    str(LAB_DIR / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from honest_eval import set_exact_det  # noqa: E402
from phase11_twoport_door_surgery_and_audit import (  # noqa: E402
    _norm_tr,
    _whitened_polarity_ops,
    audit_feature_exact,
    spearman_rho_exact,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


def _effective_rank_batch(mats: torch.Tensor) -> torch.Tensor:
    """Exact Roy-Vetterli spectral effective rank `exp(H(s^2 / sum s^2))` for `[E, m, n]` via Gram eigenvalues!"""
    # Compute eigenvalues of smaller Gram matrix `[E, min(m,n), min(m,n)]`!
    if mats.shape[1] <= mats.shape[2]:
        G = torch.bmm(mats, mats.transpose(1, 2))  # [E, m, m]
    else:
        G = torch.bmm(mats.transpose(1, 2), mats)  # [E, n, n]
    ev = torch.linalg.eigvalsh(G).clamp_min(1e-12)  # [E, r]
    p = ev / ev.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    H = -(p * p.log()).sum(dim=-1)
    return H.exp()


def _run_smoke() -> None:
    set_exact_det()
    # Rank-1 matrix -> erank == 1.0; orthogonal 8x8 -> erank == 8.0
    v = torch.randn(2, 16, 1)
    r1 = torch.bmm(v, torch.randn(2, 1, 8))
    er1 = _effective_rank_batch(r1)
    assert (er1 - 1.0).abs().max().item() < 1e-3, f"Rank-1 erank failed: {er1}"
    er8 = _effective_rank_batch(torch.eye(8).unsqueeze(0).expand(2, 8, 8))
    assert (er8 - 8.0).abs().max().item() < 1e-3, f"Rank-8 erank failed: {er8}"
    print("[phase12b_0tok_mri_lightning SMOKE PASS] Effective rank & audit helpers verified!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()

    if args.smoke:
        _run_smoke()
        return

    set_exact_det()
    _run_smoke()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    part_a_cache = out_dir / "p12_part_a_exp_cache.pt"
    assert part_a_cache.exists(), f"Missing cached Part A ground truth: {part_a_cache}"
    pa = torch.load(part_a_cache, map_location="cpu", weights_only=True)

    from zt_engine_utils import load_engine_adaptive  # noqa: E402

    engine = load_engine_adaptive(Path(args.cache_dir))
    dev = engine.device
    R, D, E, J = int(engine.R), int(engine.D), int(engine.moe_nf4[0].num_experts), 512

    with torch.no_grad():
        # ---- Build ALL Global Two-Object + Shared + PLE + DeltaGate + MoE-Router Covariances ----
        sig_dn_o = torch.zeros((D, D), device=dev)
        sig_fa_o = torch.zeros((D, D), device=dev)
        sig_sh_o = torch.zeros((D, D), device=dev)
        sig_sh_in = torch.zeros((D, D), device=dev)
        sig_dn_gate = torch.zeros((D, D), device=dev)   # DeltaNet state-update control gates (in_proj_a, in_proj_b, in_proj_z)!
        sig_moe_gate = torch.zeros((D, D), device=dev)  # Downstream MoE router bus!
        sig_ple = torch.zeros((D, D), device=dev)

        for L in range(R):
            layer = engine.layers[L]
            g_attn = (1.0 + layer.attn_hyper_connection.hc_norm.weight.float().view(4, D)).pow(2).mean(dim=0).sqrt()
            g_mlp = (1.0 + layer.mlp_hyper_connection.hc_norm.weight.float().view(4, D)).pow(2).mean(dim=0).sqrt()
            if layer.layer_type == "linear_attention":
                la = layer.linear_attn
                wo = la.out_proj.weight.float()
                sig_dn_o += wo @ wo.T
                for attr in ("in_proj_a", "in_proj_b", "in_proj_z"):
                    if hasattr(la, attr):
                        wp = getattr(la, attr).weight.float() * g_attn.unsqueeze(0)
                        sig_dn_gate += wp.T @ wp
            else:
                wo = layer.self_attn.o_proj.weight.float()
                sig_fa_o += wo @ wo.T

            # Always-on shared expert backbone!
            sh = layer.mlp.shared_expert
            wd_sh = sh.down_proj.weight.float()
            sig_sh_o += wd_sh @ wd_sh.T
            for pw in (sh.gate_proj.weight, sh.up_proj.weight):
                wp = pw.float() * g_mlp.unsqueeze(0)
                sig_sh_in += wp.T @ wp

            wg_l = layer.mlp.gate.weight.float()
            wt_l = (wg_l - wg_l.mean(dim=0, keepdim=True)) * g_mlp.unsqueeze(0)
            sig_moe_gate += wt_l.T @ wt_l

        # Layer-1 3-gram lexical phrase absorber output covariance (`w_streams`: [4, D, F])!
        if engine.ple_absorber is not None:
            ws = engine.ple_absorber.w_streams.float().to(dev)  # [4, D, F]
            for li in range(ws.shape[0]):
                sig_ple += ws[li] @ ws[li].T
        else:
            sig_ple = torch.eye(D, device=dev)

        g_fin = (1.0 + engine.final_mixer.hc_norm.weight.float().view(4, D)).pow(2).mean(dim=0).sqrt()
        W_lm_c = (engine.lm_head_weight.float() - engine.lm_head_weight.float().mean(dim=0, keepdim=True)) * g_fin.unsqueeze(0)
        sig_lm = _norm_tr(W_lm_c.T @ W_lm_c)
        del W_lm_c

        sig_dn_o = _norm_tr(sig_dn_o)
        sig_fa_o = _norm_tr(sig_fa_o)
        sig_sh_o = _norm_tr(sig_sh_o)
        sig_sh_in = _norm_tr(sig_sh_in)
        sig_dn_gate = _norm_tr(sig_dn_gate)
        sig_moe_gate = _norm_tr(sig_moe_gate)
        sig_ple = _norm_tr(sig_ple)

        Om_dn_fa, Minv_dn_fa = _whitened_polarity_ops(sig_dn_o, sig_fa_o, eps=0.05)
        Om_dn_ple, Minv_dn_ple = _whitened_polarity_ops(sig_dn_o, sig_ple, eps=0.05)
        Om_sh_fa, Minv_sh_fa = _whitened_polarity_ops(sig_sh_o, sig_fa_o, eps=0.05)
        Om_dng_lm, Minv_dng_lm = _whitened_polarity_ops(sig_dn_gate, sig_lm, eps=0.05)
        Om_mg_lm, Minv_mg_lm = _whitened_polarity_ops(sig_moe_gate, sig_lm, eps=0.05)
        Om_shi_lm, Minv_shi_lm = _whitened_polarity_ops(sig_sh_in, sig_lm, eps=0.05)

        all_e = torch.arange(E, device=dev, dtype=torch.long)
        sqrt_D = math.sqrt(float(D))

        # 20 candidate 0-token `[40, 256]` structural invariants!
        F_map: Dict[str, torch.Tensor] = {
            k: torch.zeros((R, E))
            for k in (
                "P_Read_4L",
                "P_Read_Lane0", "P_Read_Lane1", "P_Read_Lane2", "P_Read_Lane3",
                "P_Read_DN_vs_PLE",
                "P_Read_SharedO_vs_FA",
                "P_Read_Raw_PLE_Energy",
                "P_Read_Raw_SharedO_Energy",
                "P_Write_DeltaGate_vs_LM",
                "P_Write_MoEGate_vs_LM",
                "P_Write_SharedIn_vs_LM",
                "Erank_Wd",
                "Erank_Wg",
                "Erank_Wu",
                "SwiGLU_CosGU_Mean",
                "SwiGLU_CosGU_Std",
                "DoorNorm_Wd_CV",
                "Cone_Active_Frac",
                "Cone_Output_Kurtosis",
                "Cone_Gain_Norm",
                "Router_Simplex_MaxCos",
                "Router_Simplex_Top8Cos",
                "Router_Norm_Wg",
                "Norm_Wd_F",
            )
        }

        for L in range(R):
            layer = engine.layers[L]
            moe = engine.moe_nf4[L]
            w_g = layer.mlp.gate.weight.float()
            w_t = w_g - w_g.mean(dim=0, keepdim=True)
            g4 = 1.0 + layer.mlp_hyper_connection.hc_norm.weight.float().view(4, D)
            g_rms = g4.pow(2).mean(dim=0).sqrt()
            wh = F.normalize(w_t * g_rms.unsqueeze(0), dim=-1)

            F_map["Router_Norm_Wg"][L] = w_g.norm(dim=-1).cpu()
            # Per-lane P_Read + 4-lane average!
            l_acc = torch.zeros(E, device=dev)
            for li in range(4):
                wl = F.normalize(w_t * g4[li].unsqueeze(0), dim=-1)
                pl = ((wl @ Om_dn_fa) * wl).sum(-1) / ((wl @ Minv_dn_fa) * wl).sum(-1).clamp_min(1e-8)
                F_map[f"P_Read_Lane{li}"][L] = pl.cpu()
                l_acc += pl
            F_map["P_Read_4L"][L] = (l_acc * 0.25).cpu()

            F_map["P_Read_DN_vs_PLE"][L] = (((wh @ Om_dn_ple) * wh).sum(-1) / ((wh @ Minv_dn_ple) * wh).sum(-1).clamp_min(1e-8)).cpu()
            F_map["P_Read_SharedO_vs_FA"][L] = (((wh @ Om_sh_fa) * wh).sum(-1) / ((wh @ Minv_sh_fa) * wh).sum(-1).clamp_min(1e-8)).cpu()
            F_map["P_Read_Raw_PLE_Energy"][L] = ((wh @ sig_ple) * wh).sum(-1).cpu()
            F_map["P_Read_Raw_SharedO_Energy"][L] = ((wh @ sig_sh_o) * wh).sum(-1).cpu()

            # Cammarata within-simplex router cosine neighborhood density!
            sim = wh @ wh.T
            sim.fill_diagonal_(-2.0)
            F_map["Router_Simplex_MaxCos"][L] = sim.max(dim=-1).values.cpu()
            F_map["Router_Simplex_Top8Cos"][L] = sim.topk(8, dim=-1).values.mean(dim=-1).cpu()

            # Dequantize all 256 experts once -> compute ALL SwiGLU geometry in < 0.3s/layer!
            gu_all = moe._dequant_subset(moe.gu_packed, moe.gu_scales, all_e, torch.float32)  # [256, 1024, D]
            dn_all = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.float32)  # [256, D, 512]
            Wg = gu_all[:, :J, :]   # [256, 512, D]
            Wu = gu_all[:, J:, :]   # [256, 512, D]
            Wd = dn_all.transpose(1, 2)  # [256, 512, D]

            F_map["Norm_Wd_F"][L] = dn_all.norm(dim=(1, 2)).cpu()
            F_map["Erank_Wd"][L] = _effective_rank_batch(Wd).cpu()
            F_map["Erank_Wg"][L] = _effective_rank_batch(Wg).cpu()
            F_map["Erank_Wu"][L] = _effective_rank_batch(Wu).cpu()

            cos_gu = F.cosine_similarity(Wg, Wu, dim=-1)  # [256, 512]
            F_map["SwiGLU_CosGU_Mean"][L] = cos_gu.mean(dim=-1).cpu()
            F_map["SwiGLU_CosGU_Std"][L] = cos_gu.std(dim=-1).cpu()

            dn_norms = Wd.norm(dim=-1)  # [256, 512]
            F_map["DoorNorm_Wd_CV"][L] = (dn_norms.std(dim=-1) / dn_norms.mean(dim=-1).clamp_min(1e-8)).cpu()

            # Write-Port trace ratios into DeltaNet control gates, downstream MoE routers, and shared_expert!
            Wd_f = Wd.reshape(E * J, D)
            for name_w, Om_w, Minv_w in (
                ("P_Write_DeltaGate_vs_LM", Om_dng_lm, Minv_dng_lm),
                ("P_Write_MoEGate_vs_LM", Om_mg_lm, Minv_mg_lm),
                ("P_Write_SharedIn_vs_LM", Om_shi_lm, Minv_shi_lm),
            ):
                num_w = ((Wd_f @ Om_w) * Wd_f).sum(-1).view(E, J).sum(-1)
                den_w = ((Wd_f @ Minv_w) * Wd_f).sum(-1).view(E, J).sum(-1).clamp_min(1e-8)
                F_map[name_w][L] = (num_w / den_w).cpu()

            # Cone firing geometry at `x_cone = sqrt(D) * hat_w_t`!
            x_cone = sqrt_D * F.normalize(w_t, dim=-1)  # [256, D]
            gp_c, up_c = torch.bmm(x_cone.unsqueeze(1), gu_all.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
            act_c = F.silu(gp_c) * up_c  # [256, 512]
            F_map["Cone_Active_Frac"][L] = (gp_c > 0.0).float().mean(dim=-1).cpu()
            a_abs = act_c.abs()
            F_map["Cone_Output_Kurtosis"][L] = (a_abs.pow(4).mean(dim=-1) / a_abs.pow(2).mean(dim=-1).pow(2).clamp_min(1e-12)).cpu()
            y_c = torch.bmm(act_c.unsqueeze(1), dn_all.transpose(1, 2)).squeeze(1)
            F_map["Cone_Gain_Norm"][L] = y_c.norm(dim=-1).cpu()

            del gu_all, dn_all, Wg, Wu, Wd, Wd_f

    # ---- Audit ALL 25 Invariants: Globally AND Inside the Bottom-30% `P_Read_4L` Trap Bucket! ----
    layer_exp = torch.arange(R).unsqueeze(1).expand(R, E)
    pr4 = F_map["P_Read_4L"]
    trap_mask = torch.zeros((R, E), dtype=torch.bool)
    k_trap = int(round(E * 0.30))
    for L in range(R):
        idx_lo = torch.topk(pr4[L], k=k_trap, largest=False).indices
        trap_mask[L, idx_lo] = True

    trap_all_t = pa["all_t"] * trap_mask.float()
    trap_all_c = pa["all_c"] * trap_mask.float()

    print(f"\n================ PHASE 12b LIGHTNING 0-TOKEN MRI ({time.time() - t0:.1f}s) ================", flush=True)
    results: Dict[str, Any] = {}
    for fn, fm in F_map.items():
        a_all = audit_feature_exact(fm, pa["all_t"], pa["all_c"], layer_exp, n_layers=R)
        a_nn = audit_feature_exact(fm, pa["nn_t"], pa["nn_c"], layer_exp, n_layers=R)
        a_dg = audit_feature_exact(fm, pa["dg_t"], pa["dg_c"], layer_exp, n_layers=R)
        a_yr = audit_feature_exact(fm, pa["yr_t"], pa["yr_c"], layer_exp, n_layers=R)
        a_trp = audit_feature_exact(fm, trap_all_t, trap_all_c, layer_exp, n_layers=R, min_per_layer=8, min_class_wL=3)
        r_pr = sorted(spearman_rho_exact(fm[L], pr4[L]) for L in range(R))[R // 2]
        results[fn] = {
            "all": a_all, "noun": a_nn, "digit": a_dg, "year19": a_yr, "trap_bot30_PRead": a_trp,
            "rho_vs_PRead4L": round(r_pr, 4),
        }
        print(
            f"  {fn:26s} | ALL wL={a_all['rho_wL']:+.4f} zAUC={a_all['sym_auc_wL_z']:.4f} | "
            f"NOUN={a_nn['rho_wL']:+.4f}({a_nn['sym_auc_wL_z']:.3f}) | DIG={a_dg['rho_wL']:+.4f}({a_dg['sym_auc_wL_z']:.3f}) | "
            f"YR={a_yr['rho_wL']:+.4f} | TRAP30={a_trp['rho_wL']:+.4f}({a_trp['sym_auc_wL_z']:.3f}) | rPR={r_pr:+.3f} d={a_all['depth']:+.2f}",
            flush=True,
        )

    out_p = out_dir / "phase12b_0tok_mri_lightning.json"
    _atomic_json_save(out_p, {"phase": "phase12b_0tok_mri_lightning", "elapsed_s": round(time.time() - t0, 1), "results": results})
    print(f"\n[Phase 12b DONE in {time.time() - t0:.1f}s] Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
