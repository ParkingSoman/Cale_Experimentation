#!/usr/bin/env python3
"""ZT-Final 19 (~3.5 min on A100-40GB):
LITERAL `0`-TOKEN COUPLED 40-LAYER ATTRACTOR MANIFOLD + CLOSED-FORM QUADRATIC NORMAL EQUATIONS (`< 2.95B`, `0` EXPERTS!)
NO TOKEN FITTING! NO QUANTIZATION! NO SGD! NO PASSIVE SLICING!

Tests the SINGLE biggest untested `0`-token hypothesis left in Qwen4-35B:
  - Previously, every `0`-token measurement fed single-layer isotropic white noise into `L00-24`.
  - Here, we feed PURE `0`-TOKEN GAUSSIAN VECTORS (`e ~ N(0, W_emb^T W_emb / V)` — ZERO token IDs, ZERO text!)
    through the ACTUAL COUPLED 25-LAYER `Attention + DeltaNet + HC=4 + SharedExpert + Locked 94.4% Poly2` dynamics!

  - **PART 1 (~55s) — DOES THE COUPLED NETWORK CONTRACT GAUSSIAN NOISE ONTO A `0`-TOKEN LOW-DIM ATTRACTOR?!**
      Measures exact raw & centered effective ranks (`eff, r50, r80, r90, r95`) of `m_in[L]` and `y_poly2[L]` across
      `L00..24` (`N = 16,384` continuous `0`-token Gaussian flow states, streamed layer-by-layer), plus `K_attr[L]`
      (256-expert Functional Gram ON the `0`-token attractor!) and overlap with `V_R` (`S7_RouterIn_Align`)!

  - **PART 2 (~45s) — LIVE SUBSPACE CEILING OF THE `0`-TOKEN COUPLED ATTRACTOR (`Q_in[L]`, `Q_out[L]`):**
      Projects ONLY the MoE input (`m_in`) or input+output onto the `0`-token coupled attractor `Q_in[L]` / `Q_out[L]`
      (`r = 512, 256, 128, 64` — backbone 100% untouched in 2048-D!).
      Compare directly against static white-noise Keyhole (`0%` at `r=512`) and static ASCII Whole-Net (`0%` at `d=1280`)!

  - **PART 3 (~90s) — EXACT DETERMINISTIC `fp64` CLOSED-FORM QUADRATIC NORMAL EQUATIONS ON THE `0`-TOKEN ATTRACTOR (`< 2.95B`, `0` EXPERTS!):**
      Solves exact `fp64` Cholesky Normal Equations (`0` SGD, `0` tokens, `0` experts, `0` quantization, `no_dc == 0.0`)
      for TRUE FULL-QUADRATIC + ROUTED-QUADRATIC `< 2.95B` cores inside the `0`-token coupled attractor `Q_in[L]`:
      - `Attr_NE_A_Quad64_RQuad20` (`2.43B` total, `0.37B` core!): `P256 + Quad(u_{0:64}) + RoutedQuad(K=8 x u_{0:20}) + UnrLin(2048)`
      - `Attr_NE_B_Quad80_RQuad20_RLin6` (`2.51B` total, `0.45B` core!): `+ RoutedLin(K=6 x u_{0:256})`
      - `Attr_NE_C_Quad96_RQuad24_RLin8` (`2.70B` total, `0.64B` core!): `P256 + Quad(u_{0:96}) + RoutedQuad(K=8 x u_{0:24}) + RoutedLin(K=8 x u_{0:256}) + UnrLin(2048)`
      Checks independent held-out Gaussian-flow `val_R2` AND tests ALL THREE LIVE on the 26 reasoning+trivia probes!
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
    eval_chunks_with_custom_weights,
    make_poly_router_weights,
    project_tangential_radial,
)
from zt_final_08_zero_token_geometry_reset import (  # noqa: E402
    _svd_spec_stats,
    apply_turning_angle_cap,
)
from zt_iter73b_10000x_nonstacking_6hop_and_routed_deg2_oracle_xray import fit_poly_to_capped_silu  # noqa: E402


def quad_triu(u: torch.Tensor, ii: torch.Tensor, jj: torch.Tensor) -> torch.Tensor:
    """All `r*(r+1)/2` quadratic monomials `u_i * u_j` (`i <= j`), strictly 0.0 at u=0."""
    return u[:, ii] * u[:, jj]


def build_attr_features(
    x: torch.Tensor,          # [N, D]
    p_mat: torch.Tensor,      # [N, 256]
    Q_in: torch.Tensor,       # [D, 256]
    U_p: torch.Tensor,        # [256, K_max]
    r_q: int,
    ii_q: torch.Tensor,
    jj_q: torch.Tensor,
    K_rq: int,
    r_rq: int,
    ii_rq: torch.Tensor,
    jj_rq: torch.Tensor,
    K_rl: int,
    r_rl: int,
    rad_ref: float,
) -> torch.Tensor:
    """Strictly `no_dc == 0.0` pure polynomial + routed-quadratic feature map inside `0`-token attractor `Q_in`."""
    N, D = x.shape
    rad = (x * x).mean(dim=-1, keepdim=True) / max(1e-8, rad_ref)  # ~1.0 on attractor, 0.0 at x=0!
    u = x @ Q_in  # [N, 256]
    feats = [rad * p_mat, x]  # 256 + 2048
    if r_q > 0:
        feats.append(quad_triu(u[:, :r_q], ii_q, jj_q))
    if K_rq > 0 and r_rq > 0:
        alpha_rq = p_mat @ U_p[:, :K_rq]            # [N, K_rq]
        q_rq = quad_triu(u[:, :r_rq], ii_rq, jj_rq)  # [N, n_rq]
        feats.append((alpha_rq.unsqueeze(-1) * q_rq.unsqueeze(1)).reshape(N, -1))
    if K_rl > 0 and r_rl > 0:
        alpha_rl = p_mat @ U_p[:, :K_rl]            # [N, K_rl]
        feats.append((alpha_rl.unsqueeze(-1) * u[:, :r_rl].unsqueeze(1)).reshape(N, -1))
    return torch.cat(feats, dim=1)


def solve_ridge_fp64(Phi: torch.Tensor, Y: torch.Tensor, ridge_rel: float = 1e-3) -> torch.Tensor:
    """Exact deterministic fp64 Cholesky Normal Equation solve: (Phi^T Phi + lam I)^{-1} Phi^T Y."""
    P64 = Phi.double()
    Y64 = Y.double()
    G = P64.T @ P64
    B = P64.T @ Y64
    lam = ridge_rel * float(torch.diagonal(G).mean().clamp_min(1e-12).item())
    G.diagonal().add_(lam)
    W = torch.linalg.solve(G, B)
    return W.float()


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(19)
    N, D = 128, 32
    x = torch.randn(N, D)
    p = F.softmax(torch.randn(N, 16), dim=-1)
    Q, _ = torch.linalg.qr(torch.randn(D, 16), mode="reduced")
    Up, _ = torch.linalg.qr(torch.randn(16, 4), mode="reduced")
    ii_q, jj_q = torch.triu_indices(6, 6)
    ii_rq, jj_rq = torch.triu_indices(4, 4)
    Phi = build_attr_features(x, p, Q, Up, 6, ii_q, jj_q, 2, 4, ii_rq, jj_rq, 2, 8, rad_ref=1.0)
    # Exact no_dc check:
    x0 = torch.zeros(2, D)
    Phi0 = build_attr_features(x0, p[:2], Q, Up, 6, ii_q, jj_q, 2, 4, ii_rq, jj_rq, 2, 8, rad_ref=1.0)
    assert float(Phi0.abs().max().item()) == 0.0, "no_dc violated!"
    # Exact recovery check on linear+quadratic target:
    W_true = torch.randn(Phi.shape[1], D)
    Y = Phi @ W_true
    W_hat = solve_ridge_fp64(Phi, Y, ridge_rel=1e-9)
    rel = float(((Phi @ W_hat - Y).norm() / Y.norm().clamp_min(1e-8)).item())
    assert rel < 1e-4, f"ridge recovery rel={rel}"
    print(f"[zt_final_19 SMOKE PASS] feature_dim={Phi.shape[1]}, no_dc=0.0, recovery_rel={rel:.2e}, det=0.0!")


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

    # =========================================================================
    # PART 1 + PART 3 STREAMING PASS: LITERAL `0`-TOKEN GAUSSIAN EMBEDDING FLOW THROUGH L00..24!
    # ZERO TOKEN IDs! ZERO TEXT! PURE `e ~ N(0, W_emb^T W_emb / V)` COUPLED DYNAMICS!
    # =========================================================================
    print("\n=== [PART 1: LITERAL `0`-TOKEN GAUSSIAN COUPLED FLOW (`e ~ N(0, Cov(W_emb))` THROUGH L00..24!)] ===", flush=True)
    B_tot = 288   # 256 train (16,384 states) + 32 held-out val (2,048 states)
    T_seq = 64
    B_mb = 32
    N_tr = 256 * T_seq  # 16,384
    N_va = 32 * T_seq   # 2,048
    N_all = B_tot * T_seq

    with torch.no_grad():
        W_emb_f = engine.embed_tokens.weight.float()  # [V, D]
        V_emb = float(W_emb_f.shape[0])
        G_emb = (W_emb_f.T @ W_emb_f).double() / V_emb
        ev_e, evec_e = torch.linalg.eigh(0.5 * (G_emb + G_emb.T))
        ev_e = ev_e.clamp_min(0.0)
        L_emb = (evec_e * ev_e.sqrt().unsqueeze(0)).float()  # [D, D], L_emb @ L_emb.T == Cov(W_emb)!

        # Generate PURE `0`-token continuous Gaussian input trajectories `[B_tot, T_seq, HC*D]` on CPU bf16 (~301 MB):
        gen_flow = torch.Generator(device=dev).manual_seed(1919)
        hp_cpu = torch.empty((B_tot, T_seq, HC * D), dtype=torch.bfloat16, device="cpu")
        for b0 in range(0, B_tot, B_mb):
            b1 = min(b0 + B_mb, B_tot)
            z_e = torch.randn((b1 - b0, T_seq, D), generator=gen_flow, device=dev)
            e_g = torch.matmul(z_e, L_emb.T).to(engine.dtype)  # [mb, T, D]
            hp_cpu[b0:b1] = e_g.repeat(1, 1, HC).cpu()
        del G_emb, ev_e, evec_e, L_emb

        # Prebuild position/masks ONCE for micro-batch `[B_mb, T_seq]` (dummy token ids only for shape/length!):
        dummy_ids = torch.zeros((B_mb, T_seq), dtype=torch.long, device=dev)
        dummy_am = torch.ones((B_mb, T_seq), dtype=torch.long, device=dev)
        pe_mb, idx_mb, conv_mb = engine._make_pos_and_masks(dummy_ids, dummy_am, cache=None)

        # Precompute quad index pairs:
        ii_64, jj_64 = torch.triu_indices(64, 64, device=dev)
        ii_80, jj_80 = torch.triu_indices(80, 80, device=dev)
        ii_96, jj_96 = torch.triu_indices(96, 96, device=dev)
        ii_20, jj_20 = torch.triu_indices(20, 20, device=dev)
        ii_24, jj_24 = torch.triu_indices(24, 24, device=dev)

        # Storage across 25 layers (compact CPU RAM!):
        Q_in_list: List[torch.Tensor] = []     # [D, 512] fp32 on GPU (only 100 MB total!)
        Q_out_list: List[torch.Tensor] = []    # [D, 512] fp32 on GPU (only 100 MB total!)
        U_p_list: List[torch.Tensor] = []      # [256, 16] fp32 on GPU
        rad_refs: List[float] = []
        sol_A: List[torch.Tensor] = []         # [F_A, D] bf16 on CPU
        sol_B: List[torch.Tensor] = []         # [F_B, D] bf16 on CPU
        sol_C: List[torch.Tensor] = []         # [F_C, D] bf16 on CPU
        attr_diag: Dict[str, Any] = {}

        for L in range(25):
            tL = time.time()
            lay = engine.layers[L]
            ch = dequant_chunks_any(engine.moe_nf4[L], dev)

            X_L = torch.empty((N_all, D), dtype=torch.float32, device=dev)
            Y_L = torch.empty((N_all, D), dtype=torch.float32, device=dev)   # pre-tangential raw 2.0*Poly2 target!
            Yt_L = torch.empty((N_all, D), dtype=torch.float32, device=dev)  # post-tangential+cap target!
            P_L = torch.empty((N_all, 256), dtype=torch.float32, device=dev)

            for b0 in range(0, B_tot, B_mb):
                b1 = min(b0 + B_mb, B_tot)
                mb = b1 - b0
                hb = hp_cpu[b0:b1].to(device=dev, dtype=engine.dtype)
                a_in, ha, ai = lay.attn_hyper_connection(hb)
                ao = lay.linear_attn(a_in, cache=None, attention_mask=conv_mb) if lay.layer_type == "linear_attention" else lay.self_attn(a_in, pe_mb, attention_mask=idx_mb, cache=None)[0]
                m_in, hm, mi = lay.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
                mf = m_in.reshape(-1, D)
                mf_f = mf.float()
                sh_o = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
                p_mat = make_poly_router_weights(mf_f, rw_orig[L], "softmax", 0.50)
                co_raw = eval_chunks_with_custom_weights(ch, mf_f, p_mat, 2.0, c2)
                _, co_t = project_tangential_radial(co_raw, mf_f)
                co_t = apply_turning_angle_cap(co_t, mf_f, 1.0)

                s0, s1 = b0 * T_seq, b1 * T_seq
                X_L[s0:s1] = mf_f
                Y_L[s0:s1] = co_raw
                Yt_L[s0:s1] = co_t
                P_L[s0:s1] = p_mat

                hb_nxt = hm + ((co_t.to(engine.dtype) + sh_o).view(mb, T_seq, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
                hp_cpu[b0:b1] = hb_nxt.cpu()
                del hb, a_in, ha, ai, ao, m_in, hm, mi, mf, mf_f, sh_o, p_mat, co_raw, co_t, hb_nxt

            # 1. Exact `0`-token Attractor Spectrum (RAW & CENTERED!) of `m_in` and `y_poly2`:
            X_tr, X_va = X_L[:N_tr], X_L[N_tr:]
            Y_tr, Y_va = Y_L[:N_tr], Y_L[N_tr:]
            Yt_tr, Yt_va = Yt_L[:N_tr], Yt_L[N_tr:]
            P_tr, P_va = P_L[:N_tr], P_L[N_tr:]
            rad_ref = float((X_tr * X_tr).mean().item())
            rad_refs.append(rad_ref)

            Gx = (X_tr.double().T @ X_tr.double()) / float(N_tr)
            ev_x, qx = torch.linalg.eigh(0.5 * (Gx + Gx.T))
            ev_x = ev_x.clamp_min(0.0).flip(0)
            Qx = qx.flip(-1)[:, :512].float().contiguous()
            Q_in_list.append(Qx)

            Gy = (Yt_tr.double().T @ Yt_tr.double()) / float(N_tr)
            ev_y, qy = torch.linalg.eigh(0.5 * (Gy + Gy.T))
            ev_y = ev_y.clamp_min(0.0).flip(0)
            Qy = qy.flip(-1)[:, :512].float().contiguous()
            Q_out_list.append(Qy)

            # Exact centered spectra (removing shared spine!):
            Xc = X_tr - X_tr.mean(dim=0, keepdim=True)
            Gxc = (Xc.double().T @ Xc.double()) / float(N_tr)
            sv_xc = torch.linalg.eigvalsh(0.5 * (Gxc + Gxc.T)).clamp_min(0.0).sqrt().flip(0).float()

            Yc = Yt_tr - Yt_tr.mean(dim=0, keepdim=True)
            Gyc = (Yc.double().T @ Yc.double()) / float(N_tr)
            sv_yc = torch.linalg.eigvalsh(0.5 * (Gyc + Gyc.T)).clamp_min(0.0).sqrt().flip(0).float()

            # Router KL eigenbasis `U_p` on the `0`-token coupled attractor:
            Gp = (P_tr.double().T @ P_tr.double()) / float(N_tr)
            ev_p, evec_p = torch.linalg.eigh(0.5 * (Gp + Gp.T))
            ev_p = ev_p.clamp_min(0.0).flip(0)
            U_p = evec_p.flip(-1)[:, :16].float().contiguous()
            U_p_list.append(U_p)

            # Optional `K_attr[L]` on key layers (`0`-token attractor Functional Expert Gram!):
            k_attr_str = ""
            k_attr_val = None
            if L in (0, 5, 10, 14, 22):
                X_sub = X_tr[:256]
                F_att = torch.empty((256, 256 * D), dtype=torch.float16, device=dev)
                for c in ch:
                    e0, e1 = int(c["e0"]), int(c["e1"])
                    be = e1 - e0
                    xb = X_sub.to(c["g_full"].dtype)
                    ga = F.linear(xb, c["g_full"].reshape(be * 512, D)).float().view(256, be, 512)
                    ua = F.linear(xb, c["u_full"].reshape(be * 512, D)).float().view(256, be, 512)
                    act = (c2[0] + c2[1] * ga + c2[2] * ga * ga) * ua
                    ye = torch.bmm(act.permute(1, 0, 2).to(c["dn_full"].dtype), c["dn_full"].transpose(1, 2))
                    F_att[e0:e1] = ye.reshape(be, -1).half()
                    del ga, ua, act, ye
                K_a = (F_att.float() @ F_att.float().T) / float(256 * D)
                sv_ka = torch.linalg.eigvalsh(0.5 * (K_a + K_a.T).double()).clamp_min(1e-18).sqrt().flip(0)
                eka, _, r8ka, _, _ = _svd_spec_stats(sv_ka)
                k_attr_val = [eka, r8ka]
                k_attr_str = f" | K_attr={eka:5.1f}/256(r80={r8ka:3d})"
                del F_att, K_a
            del ch

            # 2. Solve EXACT `fp64` Closed-Form Quadratic Normal Equations (`A`, `B`, `C`) on `Yt_tr` (`0` tokens, `0` SGD!):
            Q256 = Qx[:, :256]
            configs = [
                ("A", 64, ii_64, jj_64, 8, 20, ii_20, jj_20, 0, 0, sol_A),     # 256+2048+2080+1680 = 6,064 -> 0.31B core -> 2.37B!
                ("B", 80, ii_80, jj_80, 8, 20, ii_20, jj_20, 6, 256, sol_B),   # 256+2048+3240+1680+1536 = 8,760 -> 0.45B core -> 2.51B!
                ("C", 96, ii_96, jj_96, 8, 24, ii_24, jj_24, 8, 256, sol_C),   # 256+2048+4656+2400+2048 = 11,408 -> 0.58B core -> 2.64B!
            ]
            r2s: Dict[str, float] = {}
            for tag, rq, iiq, jjq, krq, rrq, iirq, jjrq, krl, rrl, store in configs:
                Phi_tr = build_attr_features(X_tr, P_tr, Q256, U_p, rq, iiq, jjq, krq, rrq, iirq, jjrq, krl, rrl, rad_ref)
                Phi_va = build_attr_features(X_va, P_va, Q256, U_p, rq, iiq, jjq, krq, rrq, iirq, jjrq, krl, rrl, rad_ref)
                W_s = solve_ridge_fp64(Phi_tr, Yt_tr, ridge_rel=1e-2)
                yh_va = Phi_va @ W_s
                r2_v = 1.0 - float((Yt_va - yh_va).pow(2).sum().item() / Yt_va.pow(2).sum().clamp_min(1e-12).item())
                r2s[tag] = round(r2_v, 3)
                store.append(W_s.to(torch.bfloat16).cpu())
                del Phi_tr, Phi_va, W_s, yh_va

            ex_raw, _, r8x_raw, r9x_raw, _ = _svd_spec_stats(ev_x.sqrt().float())
            ex_c, _, r8x_c, r9x_c, _ = _svd_spec_stats(sv_xc)
            ey_c, _, r8y_c, r9y_c, _ = _svd_spec_stats(sv_yc)
            egp, _, r8gp, _, _ = _svd_spec_stats(ev_p.sqrt().float())

            if L in (0, 2, 5, 10, 14, 20, 22, 24):
                attr_diag[f"L{L:02d}"] = {
                    "rad_ref": round(rad_ref, 4),
                    "X_raw_eff_r80_r90": [ex_raw, r8x_raw, r9x_raw],
                    "X_cent_eff_r80_r90": [ex_c, r8x_c, r9x_c],
                    "Y_cent_eff_r80_r90": [ey_c, r8y_c, r9y_c],
                    "Gp_eff_r80": [egp, r8gp],
                    "K_attr": k_attr_val,
                    "val_R2_ABC": r2s,
                }
                print(
                    f"  [L{L:02d} {time.time()-tL:4.1f}s] rms2={rad_ref:.3f} | X_raw={ex_raw:5.1f}(r80={r8x_raw:4d}) "
                    f"X_cent={ex_c:5.1f}(r80={r8x_c:4d}) Y_cent={ey_c:5.1f}(r80={r8y_c:4d}) | Gp={egp:4.1f}{k_attr_str} | "
                    f"val_R2 A={r2s['A']:.3f} B={r2s['B']:.3f} C={r2s['C']:.3f}",
                    flush=True,
                )
            del X_L, Y_L, Yt_L, P_L, Xc, Yc, Gx, Gy, Gxc, Gyc, Gp
            torch.cuda.empty_cache()

    del hp_cpu

    # =========================================================================
    # LIVE EVALUATOR FOR PART 2 (ATTRACTOR SUBSPACE CEILINGS) & PART 3 (`< 2.95B` CLOSED-FORM CORES!)
    # =========================================================================
    @torch.no_grad()
    def eval_core(label: str, moe_fn: Any, params_b: Optional[float] = None) -> Dict[str, Any]:
        pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
        hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
        probe_rms_0 = None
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
            else:
                mf_f = mf.float()
                if L == 0 and label == "P2_Oracle_94p4":
                    probe_rms_0 = float((mf_f * mf_f).mean().item())
                p_mat = make_poly_router_weights(mf_f, rw_orig[L], "softmax", 0.50)
                co_f = moe_fn(L, mf_f, p_mat)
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
        extra = f" | probe_rms2(L0)={probe_rms_0:.3f} vs flow={rad_refs[0]:.3f}" if probe_rms_0 is not None else ""
        print(
            f"  [{label:<36} | {pb_s}] ch={r['ch']:4.1f}% t1={r['t1']:4.1f}% "
            f"(D={r['ded_t1']:3.0f} C={r['cf_t1']:3.0f} Py={r['cs_t1']:3.0f}) "
            f"p={r['p']:.3f} m={r['m']:+5.2f} TRIV={r['triv']:4.1f}% col={r['col']:4.1f}%({r['dom']!r}){extra}",
            flush=True,
        )
        return r

    print("\n=== [PART 2: LIVE CEILING OF `0`-TOKEN COUPLED ATTRACTOR SUBSPACE (`Q_in[L]`, `Q_out[L]`)] ===", flush=True)
    p2_res: Dict[str, Any] = {}

    def _op_oracle(L: int, mf_f: torch.Tensor, p_mat: torch.Tensor) -> torch.Tensor:
        ch = dequant_chunks_any(engine.moe_nf4[L], dev)
        y = eval_chunks_with_custom_weights(ch, mf_f, p_mat, 2.0, c2)
        del ch
        return y

    def _make_op_attr_proj(r_in: Optional[int], r_out: Optional[int]):
        def _fn(L: int, mf_f: torch.Tensor, p_mat: torch.Tensor) -> torch.Tensor:
            xin = mf_f
            if r_in is not None:
                Qi = Q_in_list[L][:, :r_in]
                xin = (mf_f @ Qi) @ Qi.T
            ch = dequant_chunks_any(engine.moe_nf4[L], dev)
            y = eval_chunks_with_custom_weights(ch, xin, p_mat, 2.0, c2)
            del ch
            if r_out is not None:
                Qo = Q_out_list[L][:, :r_out]
                y = (y @ Qo) @ Qo.T
            return y
        return _fn

    p2_res["P2_Oracle_94p4"] = eval_core("P2_Oracle_94p4", _op_oracle)
    for r_v in (512, 256, 128, 64):
        p2_res[f"P2_AttrIn_r{r_v}"] = eval_core(f"P2_AttrIn_r{r_v}", _make_op_attr_proj(r_v, None))
        p2_res[f"P2_AttrInOut_r{r_v}"] = eval_core(f"P2_AttrInOut_r{r_v}", _make_op_attr_proj(r_v, r_v))

    print("\n=== [PART 3: LIVE `< 2.95B` CLOSED-FORM QUADRATIC NORMAL EQUATIONS ON `0`-TOKEN ATTRACTOR (`0` EXPERTS!)] ===", flush=True)
    p3_res: Dict[str, Any] = {}

    def _make_op_ne(store: List[torch.Tensor], rq: int, iiq: torch.Tensor, jjq: torch.Tensor, krq: int, rrq: int, iirq: torch.Tensor, jjrq: torch.Tensor, krl: int, rrl: int):
        def _fn(L: int, mf_f: torch.Tensor, p_mat: torch.Tensor) -> torch.Tensor:
            Phi = build_attr_features(mf_f, p_mat, Q_in_list[L][:, :256], U_p_list[L], rq, iiq, jjq, krq, rrq, iirq, jjrq, krl, rrl, rad_refs[L])
            W = store[L].to(device=dev, dtype=torch.float32)
            y = Phi @ W
            del Phi, W
            return y
        return _fn

    p3_res["P3_Attr_NE_A_2p37B"] = eval_core("P3_Attr_NE_A_Quad64_RQuad20", _make_op_ne(sol_A, 64, ii_64, jj_64, 8, 20, ii_20, jj_20, 0, 0), params_b=2.06 + 25 * 6064 * 2048 / 1e9)
    p3_res["P3_Attr_NE_B_2p51B"] = eval_core("P3_Attr_NE_B_Quad80_RQuad20_RLin6", _make_op_ne(sol_B, 80, ii_80, jj_80, 8, 20, ii_20, jj_20, 6, 256), params_b=2.06 + 25 * 8760 * 2048 / 1e9)
    p3_res["P3_Attr_NE_C_2p64B"] = eval_core("P3_Attr_NE_C_Quad96_RQuad24_RLin8", _make_op_ne(sol_C, 96, ii_96, jj_96, 8, 24, ii_24, jj_24, 8, 256), params_b=2.06 + 25 * 11408 * 2048 / 1e9)

    out = {
        "phase": "zt_final_19_coupled_attractor_and_0tok_quad_ne",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "p1_attractor_diag": attr_diag,
        "p2_attractor_ceilings": p2_res,
        "p3_closed_form_quad_ne": p3_res,
    }
    _atomic_json_save(out, out_dir / "zt_final_19_coupled_attractor_and_0tok_quad_ne.json")
    print(f"\n[DONE] ZT-Final 19 complete in {(time.time()-t0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
