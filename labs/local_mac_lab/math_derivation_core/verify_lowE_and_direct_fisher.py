#!/usr/bin/env python3
r"""
Loophole-Closing Audit (`verify_lowE_and_direct_fisher.py`)
===========================================================
Closes the 3 remaining mathematical loopholes left after `spectral_theorem_40l.json`:
  1. **Low-`E` / High-`C` Grid Under Strict `< 2.98B` (`E*C <= 7,000` per layer):**
     Tests `(E, C)` shapes `{(16, 384), (24, 256), (32, 192), (48, 128), (64, 96), (96, 64),
     (128, 48), (256, 24)}` (all `~1.36B–1.47B` MoE across 36L -> strictly `< 2.90B` total
     even with `B1 = 1.400B` backbone!) on BOTH held-out `val_in_dist` AND completely
     independent OOD corpus (`snapshots_4k` `is_relab==1`)!
  2. **Direct Terminal Skip Fisher (`H_40` un-collapsed) vs Pulled-Back `H_L`:**
     Tests whether `L12/L16`'s low `y_H r90` was real or Jacobian power-iteration drift,
     by evaluating `y_H r90` and pruning errors directly under un-collapsed `H_40`!
  3. **Asymmetric Fisher Output Projection (`W_d -> r_out=128` + `1.5x` more `(W_g, W_u)`):**
     Checks whether projecting `W_d` into top-128 Fisher output modes buys enough parameter
     headroom to drop `< 3B` Fisher error below the `0.30` threshold!
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import metric_pullback_audit as mpa


def main() -> None:
    t0 = time.time()
    bb = mpa.SafetensorsReader(mpa.BB_PATH)
    covs = mpa.SafetensorsReader(mpa.COVS_PATH)
    snaps = mpa.SafetensorsReader(mpa.SNAPS_PATH)

    # 1. Exact un-collapsed terminal Fisher H_40 + H_crit
    X39 = covs.read("nl.L39.X")
    Y39 = covs.read("nl.L39.Y_tot")
    H_fin_raw = (X39 + Y39)[:256].astype(np.float32)
    C_hfin = covs.read("cov.h_fin").astype(np.float64)
    rms_ref = math.sqrt(float(np.trace(C_hfin) / 2048.0))
    rms_cur = math.sqrt(float(np.mean(H_fin_raw.astype(np.float64) ** 2)))
    H_fin_states = H_fin_raw * float(rms_ref / max(rms_cur, 1e-8))
    crit_ids = mpa.load_critical_vocab_ids()
    term = mpa.exact_terminal_logit_fisher(H_fin_states, bb, top_m=64, chunk_v=32768, crit_ids=crit_ids)
    H_40 = term["F_full"]
    H_40_crit = term["F_crit"]
    H_40_w0 = term["F_w0"]
    print(f"[H_40 ready in {time.time()-t0:.1f}s] H_40 eff_r={mpa.spectrum_stats(np.linalg.eigvalsh(H_40))['eff_r']}", flush=True)

    # Strict sub-3B iso-parameter MoE grid (~1.36B - 1.47B across 36L -> total ~2.76B - 2.87B with B1=1.40B!)
    # PLUS asymmetric W_d(r_out=128) allows 1.45x more E*C (~9,600) at the SAME 1.42B MoE budget!
    sub3b_shapes: List[Tuple[int, int]] = [
        (16, 384),   # E*C = 6,144 -> 1.36B MoE (2.76B total)
        (24, 256),   # E*C = 6,144 -> 1.36B MoE (2.76B total)
        (32, 192),   # E*C = 6,144 -> 1.36B MoE (2.76B total)
        (48, 128),   # E*C = 6,144 -> 1.36B MoE (2.76B total)
        (64, 96),    # E*C = 6,144 -> 1.36B MoE (2.76B total)
        (96, 64),    # E*C = 6,144 -> 1.36B MoE (2.76B total)
        (128, 48),   # E*C = 6,144 -> 1.36B MoE (2.76B total)
        (256, 24),   # E*C = 6,144 -> 1.36B MoE (2.76B total)
        # Asymmetric W_d(r_out=128) budget-matched equivalent (E*C = 9,216 at 1.41B MoE!):
        (48, 192),
        (64, 144),
        (96, 96),
        (128, 72),
    ]

    is_relab = snaps.read("is_relab") == 1
    relab_idx_va = np.flatnonzero(is_relab)[:256]
    # Also check OOD expert concentration on 1,024 completely independent relab tokens!
    relab_idx_big = np.flatnonzero(is_relab)[:1024]

    layers = [4, 12, 20, 28, 35]
    results: Dict[str, Any] = {}

    for L in layers:
        tL = time.time()
        X_all = covs.read(f"nl.L{L:02d}.X")
        Y_all = covs.read(f"nl.L{L:02d}.Y_moe")
        X_tr = X_all[:1024]          # 1,024 train reasoning tokens
        X_va_id = X_all[1536:1792]   # 256 held-out in-dist reasoning tokens
        X_va_ood = snaps.read("x_in", row_slice=(L, L + 1))[0][relab_idx_va]  # 256 OOD relab tokens
        X_ood_big = snaps.read("x_in", row_slice=(L, L + 1))[0][relab_idx_big]

        # 1) Direct un-collapsed H_40 spectrum of Y_moe (NO Jacobian power-iteration!)
        Y_sp = Y_all[:1024].astype(np.float64)
        ev_l2 = np.linalg.eigvalsh(0.5 * ((Y_sp @ Y_sp.T) + (Y_sp @ Y_sp.T).T) / 1024.0)
        ev_h40 = np.linalg.eigvalsh(0.5 * (((Y_sp @ H_40) @ Y_sp.T) + ((Y_sp @ H_40) @ Y_sp.T).T) / 1024.0)
        ev_h40c = np.linalg.eigvalsh(0.5 * (((Y_sp @ H_40_crit) @ Y_sp.T) + ((Y_sp @ H_40_crit) @ Y_sp.T).T) / 1024.0)
        Y_ood_sp = snaps.read("y_smooth", row_slice=(L, L + 1))[0][relab_idx_big[:512]].astype(np.float64)
        ev_ood_h40 = np.linalg.eigvalsh(0.5 * (((Y_ood_sp @ H_40) @ Y_ood_sp.T) + ((Y_ood_sp @ H_40) @ Y_ood_sp.T).T) / 512.0)

        s_l2_sp = mpa.spectrum_stats(ev_l2)
        s_h40_sp = mpa.spectrum_stats(ev_h40)
        s_h40c_sp = mpa.spectrum_stats(ev_h40c)
        s_ood_sp = mpa.spectrum_stats(ev_ood_h40)

        R_L = bb.read(f"model.language_model.layers.{L}.mlp.gate.weight")
        W_g, W_u, W_d = mpa.dequantize_nf4_layer_np(mpa.QUARRY_DIR / f"quarry_L{L:02d}.safetensors")

        # Check TRUE router expert concentration on ID (1,024 reasoning tokens) vs OOD (1,024 relab tokens)
        def _route(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            lg = X @ R_L.T
            idx = np.argpartition(-lg, 8, axis=1)[:, :8]
            val = np.take_along_axis(lg, idx, axis=1).astype(np.float64)
            val -= val.max(axis=1, keepdims=True)
            p = np.exp(val)
            p /= p.sum(axis=1, keepdims=True)
            return idx.astype(np.int32), p.astype(np.float32)

        def _rtr_conc(X: np.ndarray) -> Dict[str, float]:
            idx, p = _route(X)
            m = np.zeros(256, dtype=np.float64)
            np.add.at(m, idx.ravel(), p.ravel())
            m /= m.sum()
            s = np.sort(m)[::-1]
            cs = np.cumsum(s)
            ent = -float(np.sum(m[m > 0] * np.log(m[m > 0])))
            return {
                "eff_E": round(math.exp(ent), 1),
                "E80": int(np.searchsorted(cs, 0.80) + 1),
                "E90": int(np.searchsorted(cs, 0.90) + 1),
                "E95": int(np.searchsorted(cs, 0.95) + 1),
            }

        conc_id = _rtr_conc(X_tr)
        conc_ood = _rtr_conc(X_ood_big)

        # Evaluate ALL sub-3B shapes on BOTH held-out ID and OOD under direct H_40!
        # Plus test asymmetric Fisher output projection U_128 U_128^T (shrinks W_d 16x!)
        # Build top-128 H_40-weighted output projector from Y_all[:1024]
        H40_s, _, _ = mpa.psd_sqrt(H_40, eps=1e-10)
        # Right singular vectors of Y_sp @ H40_s give exact H_40-optimal output basis in transformed coords;
        # Projector in ambient space: P_H = H^{-1/2} V_r V_r^T H^{1/2} (approx via regularized H_40_s!)
        ev_h, V_h = np.linalg.eigh(0.5 * (H_40 + H_40.T))
        lam_h = 1e-4 * float(np.trace(H_40) / 2048.0)
        H_sq = (V_h * np.sqrt(np.maximum(ev_h, 0.0) + lam_h)[None, :]) @ V_h.T
        H_isq = (V_h * (1.0 / np.sqrt(np.maximum(ev_h, 0.0) + lam_h))[None, :]) @ V_h.T
        _, _, Vt_yH = np.linalg.svd(Y_sp @ H_sq, full_matrices=False)
        V128 = Vt_yH[:128].T  # [2048, 128]
        # Asymmetric output projection operator P_128 = H^{-1/2} V128 V128^T H^{1/2} (rank 128!)
        A_out = (H_sq @ V128).astype(np.float64)    # [2048, 128]
        B_out = (H_isq @ V128).astype(np.float64)   # [2048, 128] -> y_proj = (y @ A_out) @ B_out.T

        # Precompute Fisher scores on X_tr using H_40
        idx_tr, p_tr = _route(X_tr)
        Wd_flat = np.transpose(W_d, (0, 2, 1)).reshape(-1, 2048)
        d_H40 = np.maximum(np.sum(Wd_flat * (Wd_flat @ H_40.astype(np.float32)), axis=1), 0.0).reshape(256, 512)
        del Wd_flat

        act_tr = np.zeros((256, 512), dtype=np.float64)
        tr_toks: List[List[int]] = [[] for _ in range(256)]
        tr_ws: List[List[float]] = [[] for _ in range(256)]
        for t in range(len(X_tr)):
            for j in range(8):
                e = int(idx_tr[t, j])
                tr_toks[e].append(t)
                tr_ws[e].append(float(p_tr[t, j]))
        for e in range(256):
            if not tr_toks[e]:
                continue
            ts = np.asarray(tr_toks[e], dtype=np.int32)
            ws = np.asarray(tr_ws[e], dtype=np.float32)
            Xe = X_tr[ts]
            g = Xe @ W_g[e].T
            u = Xe @ W_u[e].T
            sg, _ = mpa.silu_and_deriv(g)
            h = (sg * u).astype(np.float64)
            act_tr[e] = np.sum((h * ws[:, None]) ** 2, axis=0) / float(len(X_tr))

        s_fish = act_tr * d_H40.astype(np.float64)

        def _prep_val(X_v: np.ndarray) -> Tuple[np.ndarray, List[Any]]:
            idx_v, p_v = _route(X_v)
            Y_true = np.zeros((len(X_v), 2048), dtype=np.float64)
            va_toks: List[List[int]] = [[] for _ in range(256)]
            va_ws: List[List[float]] = [[] for _ in range(256)]
            for t in range(len(X_v)):
                for j in range(8):
                    e = int(idx_v[t, j])
                    va_toks[e].append(t)
                    va_ws[e].append(float(p_v[t, j]))
            recs: List[Any] = [None] * 256
            for e in range(256):
                if not va_toks[e]:
                    continue
                ts = np.asarray(va_toks[e], dtype=np.int32)
                ws = np.asarray(va_ws[e], dtype=np.float32)
                Xe = X_v[ts]
                g = Xe @ W_g[e].T
                u = Xe @ W_u[e].T
                sg, _ = mpa.silu_and_deriv(g)
                h = (sg * u).astype(np.float32)
                recs[e] = (ts, ws, h)
                np.add.at(Y_true, ts, ((h * ws[:, None]) @ W_d[e].T).astype(np.float64))
            return Y_true, recs

        Y_id_true, recs_id = _prep_val(X_va_id)
        Y_ood_true, recs_ood = _prep_val(X_va_ood)

        def _rel_H(Y_hat: np.ndarray, Y_true: np.ndarray, M: np.ndarray) -> float:
            dY = Y_hat - Y_true
            num = float(np.mean(np.sum(dY * (dY @ M), axis=1)))
            den = float(np.mean(np.sum(Y_true * (Y_true @ M), axis=1))) + 1e-18
            return round(math.sqrt(max(0.0, num) / den), 4)

        # Also check pure r_out=128 output projection on FULL exact MoE (ceiling of asymmetric W_d!)
        Y_id_p128 = (Y_id_true @ A_out) @ B_out.T
        Y_ood_p128 = (Y_ood_true @ A_out) @ B_out.T
        asym_ceil = {
            "id_rel_H40": _rel_H(Y_id_p128, Y_id_true, H_40),
            "ood_rel_H40": _rel_H(Y_ood_p128, Y_ood_true, H_40),
        }

        shape_rows = {}
        for e_k, c_k in sub3b_shapes:
            best_c = np.argsort(-s_fish, axis=1, kind="stable")[:, :c_k]
            e_sc = np.take_along_axis(s_fish, best_c, axis=1).sum(axis=1)
            keep_e = set(np.argsort(-e_sc, kind="stable")[:e_k].tolist())
            is_asym = (e_k * c_k > 7000)

            def _eval_on(recs: List[Any], Y_true: np.ndarray) -> Tuple[float, float]:
                Y_hat = np.zeros_like(Y_true)
                for e in keep_e:
                    r = recs[e]
                    if r is None:
                        continue
                    ts, ws, h = r
                    cols = np.sort(best_c[e])
                    ye = (h[:, cols].astype(np.float64) * ws[:, None]) @ W_d[e][:, cols].astype(np.float64).T
                    np.add.at(Y_hat, ts, ye)
                if is_asym:
                    Y_hat = (Y_hat @ A_out) @ B_out.T
                return _rel_H(Y_hat, Y_true, H_40), _rel_H(Y_hat, Y_true, H_40_crit)

            id_h, id_hc = _eval_on(recs_id, Y_id_true)
            ood_h, ood_hc = _eval_on(recs_ood, Y_ood_true)
            # Exact 36L MoE params
            if is_asym:
                # 2*E*C*2048 (W_g, W_u) + E*C*128 (W_d projected) + 2*2048*128 (frames)
                moe_B = 36 * (e_k * c_k * (2 * 2048 + 128) + 2 * 2048 * 128) / 1e9
            else:
                moe_B = 36 * (3 * e_k * c_k * 2048) / 1e9
            tag = f"E{e_k}_C{c_k}" + ("_asym128" if is_asym else "")
            shape_rows[tag] = {
                "moe_36L_B": round(moe_B, 3),
                "total_B1_B": round(1.400 + moe_B, 3),
                "id_rel_H40": id_h,
                "id_rel_H40crit": id_hc,
                "ood_rel_H40": ood_h,
                "ood_rel_H40crit": ood_hc,
            }

        best_id = min(shape_rows.items(), key=lambda kv: kv[1]["id_rel_H40"])
        best_ood = min(shape_rows.items(), key=lambda kv: kv[1]["ood_rel_H40"])
        print(
            f"L{L:02d} | direct H_40 y_r90: L2={s_l2_sp['r90']:3d} -> H40={s_h40_sp['r90']:3d} "
            f"(OOD={s_ood_sp['r90']:3d}, Crit={s_h40c_sp['r90']:2d}) | rtr_E90: ID={conc_id['E90']:3d} OOD={conc_ood['E90']:3d} | "
            f"asym128_ceil: ID={asym_ceil['id_rel_H40']:.3f} OOD={asym_ceil['ood_rel_H40']:.3f} | "
            f"BEST<2.9B ID={best_id[0]}({best_id[1]['id_rel_H40']:.3f}) OOD={best_ood[0]}({best_ood[1]['ood_rel_H40']:.3f}) [{time.time()-tL:.1f}s]",
            flush=True,
        )
        results[f"L{L:02d}"] = {
            "direct_H40_spec": {"y_L2_r90": s_l2_sp["r90"], "y_H40_r90": s_h40_sp["r90"], "y_OOD_H40_r90": s_ood_sp["r90"], "y_Crit_r90": s_h40c_sp["r90"]},
            "router_conc_ID": conc_id,
            "router_conc_OOD": conc_ood,
            "asym128_full_moe_ceil": asym_ceil,
            "shapes_under_2p9B": shape_rows,
        }
        del W_g, W_u, W_d

    out_p = mpa.OUT_DIR / "loophole_audit_lowE_directH40.json"
    out_p.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
