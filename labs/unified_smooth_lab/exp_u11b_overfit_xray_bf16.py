#!/usr/bin/env python3
r"""
Unified Experiment U11B: 45-Second Overfitting & Regularization / `E=256` / Data-Scaling X-Ray (`exp_u11b_overfit_xray_bf16.py`)
================================================================================================================================
U11A revealed a MASSIVE **2x generalization gap** (`train_rel = 0.27–0.38` vs `HELD_OUT_VAL_REL = 0.61–0.88`!)
because fitting `15M–25M` `d_dn` parameters with tiny ridge `alpha_e = 0.08` on only `19K` tokens (`~150–600` tokens/expert)
wildly overfits the calibration set and destroys pretrained `W_down` generalization!

This 45-second diagnostic tests 4 clean zero-SGD hypotheses on the exact same strict 80/20 held-out split (`[0, 3, 25, 28, 34, 39]`):
  1. **Held-Out Optimal Ridge Sweep (`alpha_e in {0.08, 0.5, 2.0, 8.0, 32.0, 1e6}` + matched `alpha_0/alpha_sh`)**
     on `Ctrl_U10 (E=128/48)` AND `E=256, C=16 Full-2048-D` (`0%` router deletion, `0` subspace blur!) AND `A2_384_768_E256`!
  2. **Per-Expert Scalar Compensation (`dn_new[e] = g_e * dn_init[e]`, ONLY `256` DOF -> 0% overfitting!)** + `W_0` + `F_sh`!
  3. **Capacity Scaling Curve (Zero-Overfit Held-Out Val Error at `E=256` for `C = 16, 32, 64, 128` -> `1.0B / 2.0B / 4.0B / 8.0B` MoE!)**
  4. **Data-Size Learning Curve (`N_train = 5K vs 10K vs 19K` at `alpha_e=0.08` vs `alpha_e=8.0`)** -> tells us immediately
     how much scaling calibration from `19K -> 150K+` diverse tokens reduces `HELD_OUT_VAL_REL`!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
for _p in (
    SCRIPT_DIR,
    LAB_DIR,
    LAB_DIR / "local_mac_lab",
    LAB_DIR / "vector_purify_lab",
    LAB_DIR / "geometry_canvas",
    LAB_DIR / "geometry_canvas" / "boundary",
    LAB_DIR / "zero_text_stream",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bf16_fast_engine import (  # noqa: E402
    Qwen4BF16Engine,
    atomic_json_save,
    enforce_exact_det,
    shared_expert_exact,
)
from exp_u5_atlas_pcg_unified_bf16 import _pre_mlp_layer  # noqa: E402
import exp_u8_unified_stage1n_pyramid_bf16 as u8  # noqa: E402
import exp_u9b_unified_champion_sub3b_bf16 as u9b  # noqa: E402
from exp_u11a_geometry_tournament_bf16 import (  # noqa: E402
    SH_SCALES_STAB,
    TARGET_LAYERS,
    _bf16,
    _compute_pca_basis,
    _eval_model_bf16,
    _solve_joint_down_pcg,
    _topk_route,
)
from purify_pafc_stage1f_bf16 import StaticFoldedPAFCContextV3  # noqa: E402
from purify_pafc_stage1i_bf16 import apply_stage1i_static_fold  # noqa: E402

PHASE_TAG = "exp_u11b_overfit_xray_bf16"


@torch.no_grad()
def _solve_scalar_only_gpu(
    X_tr: torch.Tensor, Y_tr: torch.Tensor, W_tr: torch.Tensor,
    rw_eff: torch.Tensor, gu_k: torch.Tensor, dn_init: torch.Tensor,
    sh_gate: torch.Tensor, sh_up: torch.Tensor,
    alpha_0: float = 2.0, alpha_sh: float = 1.0, alpha_g: float = 1.0,
) -> Dict[str, Any]:
    """Ultra-low-DOF (`256` scalars `g_e` + `W_0` + `F_sh`) closed-form compensation — ZERO `d_dn` overfitting!"""
    dev = X_tr.device
    N, D = int(X_tr.shape[0]), int(X_tr.shape[1])
    E_eff = int(dn_init.shape[0])
    K = min(8, E_eff)
    sw = W_tr.sqrt().unsqueeze(1)

    ti, tw = _topk_route(X_tr, rw_eff, K)
    fe = ti.reshape(-1)
    ft = torch.arange(N, device=dev).unsqueeze(1).expand(N, K).reshape(-1)
    fw = tw.reshape(-1)
    ord_i = torch.argsort(fe, stable=True)
    tok_s = ft.index_select(0, ord_i)
    w_s = fw.index_select(0, ord_i)
    cnts = torch.bincount(fe, minlength=E_eff)
    offs = torch.cumsum(cnts, dim=0, dtype=torch.int32)
    offs_cpu = [0] + cnts.cumsum(0).cpu().tolist()

    gu_h = F.grouped_mm(X_tr.index_select(0, tok_s).contiguous(), gu_k.transpose(1, 2), offs=offs)
    gp, up = gu_h.chunk(2, dim=-1)
    act = _bf16(F.silu(gp.float()) * up.float()).contiguous()
    ye_s = F.grouped_mm(act, dn_init.transpose(1, 2), offs=offs).float() * w_s.unsqueeze(-1)

    # First compute per-expert scalar gain `g_e = (sum w_t <y_e, y_T> + lam) / (sum w_t ||y_e||^2 + lam)` around 1.0!
    y_slots = torch.empty((N * K, D), device=dev, dtype=torch.float32)
    y_slots.index_copy_(0, ord_i, ye_s)
    y_init = y_slots.view(N, K, D).sum(dim=1)
    R_rem = Y_tr.float() - y_init

    g_vec = torch.ones((E_eff,), device=dev, dtype=torch.float32)
    for e in range(E_eff):
        s0, s1 = offs_cpu[e], offs_cpu[e + 1]
        if s1 <= s0:
            continue
        ye = ye_s[s0:s1]
        wt = W_tr.index_select(0, tok_s[s0:s1])
        re = R_rem.index_select(0, tok_s[s0:s1])
        den = float((wt * ye.pow(2).sum(dim=-1)).sum().item())
        num = float((wt * (ye * re).sum(dim=-1)).sum().item())
        dg = num / (den + alpha_g * max(den, 1e-3) + 1e-6)
        g_vec[e] = max(0.5, min(2.0, 1.0 + dg))

    dn_scaled = _bf16(dn_init.float() * g_vec.view(E_eff, 1, 1)).contiguous()
    ye_s2 = F.grouped_mm(act, dn_scaled.transpose(1, 2), offs=offs).float() * w_s.unsqueeze(-1)
    y_slots.index_copy_(0, ord_i, ye_s2)
    y_routed = y_slots.view(N, K, D).sum(dim=1)

    # Now solve `(W_0, W_sh)` on the clean residual with strong regularization!
    phi_sh = F.silu(F.linear(X_tr, sh_gate).float()) * F.linear(X_tr, sh_up).float()
    X0w = torch.cat([X_tr.float() * sw, phi_sh * sw], dim=1)
    G0 = X0w.T @ X0w; G0 = 0.5 * (G0 + G0.T)
    d0 = G0.diagonal().clone().clamp_min(0.0)
    lam0 = torch.zeros_like(d0)
    for s0_b, s1_b, a_b in ((0, D, alpha_0), (D, int(X0w.shape[1]), alpha_sh)):
        db = d0[s0_b:s1_b]
        pb = db[db > 1e-12]
        tb = max(1e-6, 0.20 * (float(pb.median().item()) if pb.numel() > 0 else 1.0))
        lam0[s0_b:s1_b] = a_b * torch.maximum(db, torch.full_like(db, tb)) + 1e-5
    G0.diagonal().add_(lam0)
    x0 = torch.linalg.solve(G0, X0w.T @ ((Y_tr.float() - y_routed) * sw))
    W0 = x0[:D, :].T
    W_sh = _bf16(x0[D:, :].T)
    u0, s0, vh0 = torch.linalg.svd(W0, full_matrices=False)
    w0_B = _bf16(u0[:, :128] * s0[:128].sqrt().unsqueeze(0))
    w0_A = _bf16(s0[:128].sqrt().unsqueeze(1) * vh0[:128, :])

    n_p = int(w0_A.numel() + w0_B.numel() + sh_gate.numel() + sh_up.numel() + W_sh.numel() + gu_k.numel() + dn_scaled.numel())
    return {
        "P_in": None, "P_out": None, "gu": gu_k, "dn": dn_scaled,
        "sh_gate": sh_gate, "sh_up": sh_up, "sh_down": W_sh,
        "w0_A": w0_A, "w0_B": w0_B, "rw_eff": rw_eff, "params": n_p,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args, _ = ap.parse_known_args()

    enforce_exact_det(0)
    t_all = time.time()
    out_dir = Path(args.out_dir)
    engine = Qwen4BF16Engine(cache_dir=Path(args.cache_dir), ple_enabled=False)

    u8.DOMAIN_GRAM_BUDGET.clear()
    u8.DOMAIN_GRAM_BUDGET.update(u9b.U9B_DOMAIN_BUDGET)
    cal = torch.load(out_dir / "_u10_shfixonly_ultragen_cal_v1.pt", map_location="cpu", weights_only=False)

    tr_idx, va_idx = [], []
    dom_seen: Dict[str, int] = {}
    for i, d in enumerate(cal["dom_tags"]):
        c = dom_seen.get(d, 0)
        dom_seen[d] = c + 1
        (va_idx if c % 5 == 4 else tr_idx).append(i)

    folder = StaticFoldedPAFCContextV3(engine, moe_layers=[], dn_layers=[], sh_layers=[0, 1, 2, 3])
    report: Dict[str, Any] = {}
    try:
        apply_stage1i_static_fold(engine, folder, sh_scales_0123=SH_SCALES_STAB, moe_dual_cfgs=None, dn_delta_w=None)
        dev, D, HC = engine.device, int(engine.D), int(engine.HC)

        def _cap(indices: List[int]) -> Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
            batches, dom_names = u8._pack_u8_batches(
                engine, [cal["seqs"][i] for i in indices], [cal["q_weights"][i] for i in indices], [cal["dom_tags"][i] for i in indices], batch_sz=16
            )
            caps = {L: ([], [], [], []) for L in TARGET_LAYERS}
            for L in range(int(engine.R)):
                lay = engine.layers[L]
                mm = engine.moe_bf16[L]
                rw = lay.mlp.gate.weight.detach()
                for b in batches:
                    B_sz, T_sz = int(b["act_bt"].shape[0]), int(b["act_bt"].shape[1])
                    valid = b["act_bt"].reshape(-1)
                    m_T, hm_T, mj_T = _pre_mlp_layer(engine, L, b["h_T"], b)
                    xT_v = m_T.reshape(-1, D)[valid]
                    y_sh = shared_expert_exact(lay.mlp, xT_v, exact_m1=False)
                    y_moe = mm(xT_v, rw, exact_m1=False)
                    if L in caps:
                        caps[L][0].append(xT_v.cpu()); caps[L][1].append(y_moe.cpu())
                        caps[L][2].append(b["qt"].reshape(-1)[valid].cpu()); caps[L][3].append(b["dt"].reshape(-1)[valid].cpu())
                    yt = torch.zeros((B_sz * T_sz, D), device=dev, dtype=engine.dtype)
                    yt[valid] = (y_sh.float() + y_moe.float()).to(engine.dtype)
                    b["h_T"] = (hm_T + (yt.view(B_sz, T_sz, D).unsqueeze(-2) * mj_T.unsqueeze(-1)).flatten(-2)).mul_(b["am_f"]).cpu()
            return {
                L: (torch.cat(caps[L][0]), torch.cat(caps[L][1]), u8.compute_gram_balanced_weights(torch.cat(caps[L][0]), torch.cat(caps[L][2]), torch.cat(caps[L][3]), dom_names))
                for L in TARGET_LAYERS
            }

        tr_d, va_d = _cap(tr_idx), _cap(va_idx)

        summary_acc: Dict[str, List[Tuple[float, float, float]]] = {}
        for L in TARGET_LAYERS:
            mm = engine.moe_bf16[L]
            rw = engine.layers[L].mlp.gate.weight.detach()
            E, C = int(mm.down_proj.shape[0]), int(mm.down_proj.shape[2])
            X_tr, Y_tr, W_tr = tr_d[L][0].to(dev), tr_d[L][1].to(dev), tr_d[L][2].to(dev)
            X_va, Y_va = va_d[L][0].to(dev), va_d[L][1].to(dev)

            act_sq = torch.zeros((E, C), device=dev, dtype=torch.float32)
            for c0 in range(0, int(X_tr.shape[0]), 2048):
                xc, wc = X_tr[c0 : c0 + 2048], W_tr[c0 : c0 + 2048]
                ti, tw = _topk_route(xc, rw, 8)
                fe = ti.reshape(-1)
                ft = torch.arange(xc.shape[0], device=dev).unsqueeze(1).expand(-1, 8).reshape(-1)
                fw = tw.reshape(-1)
                ord_i = torch.argsort(fe, stable=True)
                cnts = torch.bincount(fe, minlength=E)
                offs = torch.cumsum(cnts, dim=0, dtype=torch.int32)
                gu_h = F.grouped_mm(xc.index_select(0, ft.index_select(0, ord_i)).contiguous(), mm.gate_up_proj.transpose(1, 2), offs=offs)
                gp, up = gu_h.chunk(2, dim=-1)
                act = F.silu(gp.float()) * up.float()
                act_sq.index_add_(0, fe.index_select(0, ord_i), act.pow(2) * (fw.index_select(0, ord_i).pow(2) * wc.index_select(0, ft.index_select(0, ord_i))).unsqueeze(-1))
            score_ec = act_sq.sqrt() * mm.down_proj.float().norm(dim=1)
            # Also compute pure WEIGHT-NORM score (0% cal overfit!)
            w_score_ec = mm.down_proj.float().norm(dim=1) * (mm.gate_up_proj[:, :C, :].float().norm(dim=2) * mm.gate_up_proj[:, C:, :].float().norm(dim=2)).sqrt()

            flat_512 = torch.topk(score_ec.reshape(-1), k=512, dim=0).indices
            sh_gate = mm.gate_up_proj[flat_512 // C, flat_512 % C, :].contiguous()
            sh_up = mm.gate_up_proj[flat_512 // C, C + (flat_512 % C), :].contiguous()
            P_in_384 = _compute_pca_basis(X_tr, W_tr, 384)

            def _sel(E_k: int, C_k: int, sc_mat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                kept = torch.sort(torch.topk(torch.topk(sc_mat, k=C_k, dim=1).values.sum(dim=1), k=E_k, dim=0).indices).values
                idx_c = torch.sort(torch.topk(sc_mat.index_select(0, kept), k=C_k, dim=1).indices, dim=1).values
                idx_gu = torch.cat([idx_c, idx_c + C], dim=1)
                gu_k = mm.gate_up_proj.index_select(0, kept).gather(1, idx_gu.unsqueeze(-1).expand(E_k, 2 * C_k, D)).contiguous()
                dn_k = mm.down_proj.index_select(0, kept).gather(2, idx_c.unsqueeze(1).expand(E_k, D, C_k)).contiguous()
                return rw.index_select(0, kept), gu_k, dn_k

            l_rows: Dict[str, Any] = {}
            E_ctrl, C_ctrl = (128, 32) if L <= 5 else (48, 80)

            def _rec(name: str, mod: Dict[str, Any]) -> None:
                tr_e = _eval_model_bf16(mod, X_tr, Y_tr)
                va_e = _eval_model_bf16(mod, X_va, Y_va)
                pm = mod["params"] / 1e6
                l_rows[name] = {"params_M": round(pm, 2), "tr_rel": round(tr_e, 4), "val_rel": round(va_e, 4)}
                summary_acc.setdefault(name, []).append((pm, tr_e, va_e))

            # 1. Ridge sweep on Ctrl_U10 (E=128/48)
            rw_c, gu_c, dn_c = _sel(E_ctrl, C_ctrl, score_ec)
            for ae, ash, a0 in ((0.08, 0.10, 0.25), (1.0, 0.5, 1.0), (4.0, 1.0, 2.0), (16.0, 2.0, 4.0), (1e6, 1.0, 2.0)):
                tag = f"Ctrl_ae{int(ae) if ae>=1 else '008'}" if ae < 1e5 else "Ctrl_NoDdn_OnlyW0Sh"
                _rec(tag, _solve_joint_down_pcg(X_tr, Y_tr, W_tr, rw_c, None, gu_c, dn_c, sh_gate, sh_up, r_out=2048, alpha_0=a0, alpha_sh=ash, alpha_e=ae, n_pcg=10))
            _rec("Ctrl_ScalarOnly256", _solve_scalar_only_gpu(X_tr, Y_tr, W_tr, rw_c, gu_c, dn_c, sh_gate, sh_up))

            # 2. ALL E=256 Full-2048-D (`C=16` = 28.8M, ZERO router deletion, ZERO subspace blur!) across ridge!
            rw_256, gu_16, dn_16 = _sel(256, 16, score_ec)
            for ae, ash, a0 in ((0.08, 0.10, 0.25), (4.0, 1.0, 2.0), (16.0, 2.0, 4.0), (1e6, 1.0, 2.0)):
                tag = f"E256_C16_ae{int(ae) if ae>=1 else '008'}" if ae < 1e5 else "E256_C16_NoDdn"
                _rec(tag, _solve_joint_down_pcg(X_tr, Y_tr, W_tr, rw_256, None, gu_16, dn_16, sh_gate, sh_up, r_out=2048, alpha_0=a0, alpha_sh=ash, alpha_e=ae, n_pcg=10))
            _rec("E256_C16_ScalarOnly", _solve_scalar_only_gpu(X_tr, Y_tr, W_tr, rw_256, gu_16, dn_16, sh_gate, sh_up))

            # Pure weight-norm selection (`0%` cal selection overfit!) vs activation-weighted selection at E=256, C=16!
            rw_w, gu_w16, dn_w16 = _sel(256, 16, w_score_ec)
            _rec("E256_C16_WNorm_ae4", _solve_joint_down_pcg(X_tr, Y_tr, W_tr, rw_w, None, gu_w16, dn_w16, sh_gate, sh_up, r_out=2048, alpha_0=2.0, alpha_sh=1.0, alpha_e=4.0, n_pcg=10))

            # 3. Astra Bilateral 384/768 E=256 C=56 with STRONG ridge (`ae=4, 16`!)
            rw_56, gu_56, dn_56 = _sel(256, 56, score_ec)
            gu_56_lat = _bf16(torch.einsum("ecd,rd->ecr", gu_56.float(), P_in_384)).contiguous()
            for ae in (4.0, 16.0):
                _rec(f"A2_384_768_ae{int(ae)}", _solve_joint_down_pcg(X_tr, Y_tr, W_tr, rw_56, P_in_384, gu_56_lat, dn_56, sh_gate, sh_up, r_out=768, alpha_0=2.0, alpha_sh=1.0, alpha_e=ae, n_pcg=10))

            # 4. Capacity Scaling Curve at E=256 (`C = 32, 64, 128` at `ae=4.0` — shows true physical floor vs size!)
            for C_cap in (32, 64, 128):
                rw_x, gu_x, dn_x = _sel(256, C_cap, score_ec)
                _rec(f"Cap_E256_C{C_cap:03d}_ae4", _solve_joint_down_pcg(X_tr, Y_tr, W_tr, rw_x, None, gu_x, dn_x, sh_gate, sh_up, r_out=2048, alpha_0=2.0, alpha_sh=1.0, alpha_e=4.0, n_pcg=8))

            # 5. Data-Size Learning Curve on `E256_C16_ae4` (`N = 5K vs 10K vs 19K`)
            for n_sub in (5000, 10000):
                _rec(f"Data_N{n_sub//1000:02d}K_E256_ae4", _solve_joint_down_pcg(X_tr[:n_sub], Y_tr[:n_sub], W_tr[:n_sub], rw_256, None, gu_16, dn_16, sh_gate, sh_up, r_out=2048, alpha_0=2.0, alpha_sh=1.0, alpha_e=4.0, n_pcg=8))

            report[f"L{L:02d}"] = l_rows
            print(f"[L{L:02d}] Ctrl_ae008={l_rows['Ctrl_ae008']['val_rel']:.4f} -> Ctrl_ae16={l_rows['Ctrl_ae16']['val_rel']:.4f} | E256_C16_ae4={l_rows['E256_C16_ae4']['val_rel']:.4f} | E256_C16_Sc={l_rows['E256_C16_ScalarOnly']['val_rel']:.4f} | A2_ae4={l_rows['A2_384_768_ae4']['val_rel']:.4f} | C128={l_rows['Cap_E256_C128_ae4']['val_rel']:.4f}", flush=True)

        print("\n================ [U11B 6-LAYER MEAN HELD-OUT VAL RELATIVE ERROR] ================", flush=True)
        for nm, vals in summary_acc.items():
            mp = sum(x[0] for x in vals) / len(vals)
            mt = sum(x[1] for x in vals) / len(vals)
            mv = sum(x[2] for x in vals) / len(vals)
            print(f"  {nm:24s} | avg_params={mp:6.2f}M | mean_tr={mt:.4f} | MEAN_HELD_OUT_VAL={mv:.4f} | gap={mv-mt:+.4f}", flush=True)

    finally:
        rest_chk = folder.restore_pristine(verify_exact=True)
        print(f"[U11B RESTORE CHECK] {rest_chk}", flush=True)
        assert rest_chk["byte_exact_restored"], f"Byte-exact restore FAILED: {rest_chk}"

    out_p = out_dir / f"{PHASE_TAG}.json"
    atomic_json_save(out_p, {"phase": PHASE_TAG, "elapsed_s": round(time.time() - t_all, 1), "layers": report})
    print(f"\n[U11B DONE] Saved -> {out_p} in {time.time()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
