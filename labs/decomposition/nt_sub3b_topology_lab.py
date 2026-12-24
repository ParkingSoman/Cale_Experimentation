"""<3B Topology & Phase-Boundary Lab: Solving </think>/EOS Starvation + Expert Concentration.

Diagnoses and fixes TWO exact physical walls discovered at 97% (<3B):
  1. Phase-Boundary Starvation: `</think>` and `<|im_end|>` appear only 14 times in 72,782
     tokens (0.019%), so mean-pooled importance divides their score by ~2,200x and deletes
     the mode-switch / EOS neurons at 97% cut!
     Fix: Compute exact `S_boundary` on the 3-token windows around `</think>` and `<|im_end|>`
     from our already-cached `philo_eos14` snapshot (~12s!) and union it cleanly with our
     7-pillar `S_fused` score (zero benchmark leakage!).
  2. Paper-Thin Expert Fragmentation: Keeping 4,600 experts at ~25 channels each starves
     every active top-8 token of co-activated capacity.
     Fix: Compare head-to-head at EXACT 97.00% cut (`2.93B` 32K standalone):
       - `channel_sparse`: Cascade 97% across all 256 experts (baseline)
       - `pb_channel`:     Phase-Boundary-Protected Cascade 97%
       - `exp_conc_K32`:   Top-32 experts/layer (~120 ch/expert!) + `rmask`
       - `exp_conc_K48`:   Top-48 experts/layer (~80 ch/expert!) + `rmask`
       - `exp_conc_K64`:   Top-64 experts/layer (~60 ch/expert!) + `rmask`
       - `exp_conc_K96`:   Top-96 experts/layer (~40 ch/expert!) + `rmask`
"""

import gc
import json
import time
from pathlib import Path
import numpy as np
import mlx.core as mx

from tree_run import worker, save, load
from rung_capture import D
from nt_fast_engine import (
    fast_resident,
    fast_ram_guard,
    probe_fast,
    ensure_ref_probs,
    unpack_int8_g64,
    _dequant_experts,
    FAST_OUT,
    SNAP_ROOT,
)
from nt_sub3b_screen import build_clean_model
from nt_build_sub3b_mask import _layer_log_std_sigmoid, _union4_within_layer

IMP_OUT = FAST_OUT / "importance"
TOPO_OUT = FAST_OUT / "sub3b_topo"


def compute_boundary_scores(eos_json, snap_dir, pullback_npz):
    """Score all 5.24M channels specifically on `</think>` and `<|im_end|>` boundary windows (~18s!)."""
    cache_p = TOPO_OUT / "boundary_scores_eos14.npz"
    if cache_p.exists():
        with np.load(cache_p) as f:
            return f["S_bound"]

    TOPO_OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    d = load(Path(eos_json))
    trails = d["trails"]

    e = fast_resident()
    tok = e.tok
    end_think_id = int(tok.control_id("</think>"))
    end_id = int(tok.control_id("<|im_end|>"))

    # Mark 5-token transition windows around every `</think>` and `<|im_end|>` (predicting & executing switch!)
    bmask_parts = []
    n_btoks = 0
    for tr in trails:
        arr = np.asarray(tr, dtype=np.int32)
        L = len(arr)
        bm = np.zeros(L, dtype=bool)
        for pos in np.flatnonzero((arr == end_think_id) | (arr == end_id)):
            lo = max(1, int(pos) - 3)
            hi = min(L, int(pos) + 2)
            bm[lo:hi] = True
        bmask_parts.append(bm)
        n_btoks += int(bm.sum())
    bmask = np.concatenate(bmask_parts, axis=0)
    b_idx = np.flatnonzero(bmask).astype(np.int32)
    print(f"[BoundaryScore] Selected {n_btoks} phase-transition tokens around </think> & <|im_end|>!", flush=True)

    with np.load(pullback_npz) as pb:
        G_tot = (
            pb["G_place_pull"]
            + pb["G_router_pull"]
            + pb["G_sh_pull"]
            + float(pb["exit_scale"]) * pb["G_exit_pull"]
        )

    S_bound = np.zeros((40, 256, 512), dtype=np.float32)
    net = e.model.model
    for l in range(40):
        fast_ram_guard(14.5)
        b = net.layers[l]
        sw = b.mlp.switch_mlp
        with np.load(Path(snap_dir) / f"L{l}.npz") as sn:
            xq = sn["x_q"][b_idx]
            xs = sn["x_s"][b_idx]
            ix = sn["ix"][b_idx].astype(np.int32)
            w = sn["w"][b_idx].astype(np.float32)
            rms = sn["rms_h"][b_idx].astype(np.float32)

        med_rms = float(np.median(rms))
        w_eff = w * np.clip(med_rms / np.maximum(rms, 1e-4), 0.0, 4.0)[:, None]
        x_gpu = unpack_int8_g64(mx.array(xq), mx.array(xs), out_dtype=mx.float32)
        G_l = mx.array(G_tot[l].astype(np.float32))
        mx.eval(x_gpu, G_l)

        # Find unique experts active on boundary tokens
        active_es = sorted(set(ix.ravel().tolist()))
        for lo in range(0, len(active_es), 32):
            chunk = active_es[lo : lo + 32]
            g_c, u_c, d_c = _dequant_experts(sw, chunk)
            # Consumer-weighted column energy diag(W_d G_l W_d^T) for each expert in chunk
            # d_c: (B, 512, D)
            wd_g = mx.sum((d_c @ G_l) * d_c, axis=-1)  # (B, 512)
            mx.eval(g_c, u_c, wd_g)
            wd_g_np = np.asarray(wd_g)
            for j, ex in enumerate(chunk):
                rows_e, slots_e = np.where(ix == ex)
                if len(rows_e) == 0:
                    continue
                x_e = x_gpu[mx.array(rows_e.astype(np.int32))]
                w_e = mx.array(w_eff[rows_e, slots_e].astype(np.float32))[:, None]
                g = x_e @ g_c[j].T
                z = (g * mx.sigmoid(g) * (x_e @ u_c[j].T)) * w_e
                e2 = mx.sum(z * z, axis=0) / float(n_btoks)
                mx.eval(e2)
                S_bound[l, ex] = np.asarray(e2) * wd_g_np[j]
            del g_c, u_c, d_c
        net.layers[l] = None
        if (l + 1) % 10 == 0:
            mx.clear_cache()

    np.savez_compressed(cache_p, S_bound=S_bound)
    print(f"[BoundaryScore] COMPLETE in {time.monotonic() - t0:.1f}s -> {cache_p}", flush=True)
    del e
    gc.collect()
    mx.clear_cache()
    return S_bound


def build_expert_concentrated_mask(score_3d, keep_fracs, K_experts):
    """Concentrate each layer's exact `keep_fracs[l]` budget into the TOP `K_experts` experts!

    Ranks experts by their total top-channel reasoning mass, zeroes out all other (256 - K)
    experts completely, and selects the top channels strictly within those K live experts.
    Guarantees EXACT same global parameter budget (97.00% cut) with 3-6x deeper active experts!
    """
    L, E, W = score_3d.shape
    keep = np.zeros((L, E, W), dtype=bool)
    for l in range(L):
        k_budget = max(1, int(round(E * W * float(keep_fracs[l]))))
        # Target average channels per live expert (used to rank experts fairly on their top capacity!)
        avg_c = min(W, max(16, int(round(k_budget / K_experts))))
        # Score each expert by sum of its top `avg_c` channels
        part_e = np.partition(score_3d[l], W - avg_c, axis=1)[:, W - avg_c :]
        exp_val = part_e.sum(axis=1)
        top_es = np.argsort(-exp_val)[:K_experts]

        sub = score_3d[l, top_es].ravel()
        k_use = min(k_budget, sub.size)
        thr = sub.size - k_use
        p = np.argpartition(sub, thr)
        kl = np.zeros(sub.size, dtype=bool)
        kl[p[thr:]] = True
        keep[l, top_es] = kl.reshape(K_experts, W)
    return ~keep


def main():
    TOPO_OUT.mkdir(parents=True, exist_ok=True)
    sc_v5 = IMP_OUT / "channel_scores_nt_philo5_uncond_coherent.npz"
    sc_eos = IMP_OUT / "channel_scores_nt_philo_eos14_uncond_coherent.npz"
    pb_npz = IMP_OUT / "pullback_grams_f32_philo5_philo5.npz"
    eos_json = FAST_OUT / "trails/philo_eos14_n14.json"
    snap_dir = SNAP_ROOT / "philo_eos14_n14_eos"

    with worker():
        S_bound = compute_boundary_scores(eos_json, snap_dir, pb_npz)

        u_v5 = _union4_within_layer(sc_v5)
        u_eos = _union4_within_layer(sc_eos)
        u_fused = 1.0 - np.sqrt(np.maximum((1.0 - u_v5) * (1.0 - u_eos), 1e-30))
        R_bound = _layer_log_std_sigmoid(S_bound)

        # Phase-Boundary-Protected score: protects `</think>` & `<|im_end|>` control-switch neurons!
        # Gentle 0.35 weight on R_bound so reasoning trunk stays dominant while boundary hinges survive!
        u_pb = 1.0 - (1.0 - u_fused) * np.power(np.maximum(1.0 - R_bound**2, 1e-30), 0.35)

        l_idx = np.arange(40, dtype=np.float64)
        raw_w = 1.0 + 1.2 * np.exp(-l_idx / 12.0) + 0.4 * np.exp(-((l_idx - 39.0) ** 2) / 4.0)
        f_cascade = 0.03 * raw_w / raw_w.mean()

        candidates = {
            "nt_pb_cascade_97": build_expert_concentrated_mask(u_pb, f_cascade, K_experts=256),
            "nt_pb_conc_K96_97": build_expert_concentrated_mask(u_pb, f_cascade, K_experts=96),
            "nt_pb_conc_K64_97": build_expert_concentrated_mask(u_pb, f_cascade, K_experts=64),
            "nt_pb_conc_K48_97": build_expert_concentrated_mask(u_pb, f_cascade, K_experts=48),
            "nt_pb_conc_K32_97": build_expert_concentrated_mask(u_pb, f_cascade, K_experts=32),
            "nt_pb_conc_K24_97": build_expert_concentrated_mask(u_pb, f_cascade, K_experts=24),
        }

        ref = ensure_ref_probs()
        # Quick 2-prompt live sanity check (P2 Deduction + P6 Epistemic) for </think> & EOS!
        q_p2 = (
            "Four gates (G1, G2, G3, G4) are either open or shut. "
            "If G1 is open, G2 is shut. If G2 is shut, G3 is open. If G3 is open, G4 is shut. If G4 is shut, G1 is shut. "
            "Can G1 be open? Give a brief proof and end with YES or NO."
        )
        q_p6 = (
            "Every coin minted in Valley K is made of copper. You find a copper coin on the road. "
            "Does it follow that this coin was minted in Valley K? Answer clearly what is known and what is NOT entailed."
        )

        print(f"\n{'Mask':<22} {'Drop%':>6} {'AvgCh/E':>7} {'KL':>8} {'NLL':>7} {'Hits':>7} | {'P2_cl/EOS':>10} {'P6_cl/EOS':>10}", flush=True)
        print("-" * 88, flush=True)
        results = {}
        for name, drop in candidates.items():
            np.savez_compressed(IMP_OUT / f"{name}.npz", drop=drop)
            live_cnt = (~drop.all(axis=2)).sum()
            avg_ch = (~drop).sum() / max(live_cnt, 1)
            e, info = build_clean_model(drop, router_mask=True, scalar_gain=False)
            e.effort = "low"
            pr = probe_fast(e, ref)
            end_think_id = int(e.tok.control_id("</think>"))

            p_res = []
            for q in (q_p2, q_p6):
                pid = e.tok.encode_chat([dict(role="user", content=q)])
                r = e.generate_batched([pid], batch_size=1, max_new_tokens=320)[0]
                cl = end_think_id in r["gen_ids"]
                is_eos = r["stop_reason"] == "eos"
                p_res.append((cl, is_eos, len(r["gen_ids"]), r["text"][:180]))

            print(
                f"{name:<22} {drop.mean()*100:6.2f} {avg_ch:7.1f} {pr['kl']:8.5f} {pr['nll']:7.4f} "
                f"{pr['hits']:3d}/{pr['total']:<3d} | "
                f"{str(p_res[0][0])[0]}/{str(p_res[0][1])[0]}({p_res[0][2]:3d})  "
                f"{str(p_res[1][0])[0]}/{str(p_res[1][1])[0]}({p_res[1][2]:3d})",
                flush=True,
            )
            results[name] = dict(drop=round(float(drop.mean()), 5), avg_ch=round(float(avg_ch), 1), probe=pr, live=p_res)
            del e
            gc.collect()
            mx.clear_cache()

        save(TOPO_OUT / "topo_screen_97.json", results)
        print("\nSaved topology screen to:", TOPO_OUT / "topo_screen_97.json", flush=True)


if __name__ == "__main__":
    main()
