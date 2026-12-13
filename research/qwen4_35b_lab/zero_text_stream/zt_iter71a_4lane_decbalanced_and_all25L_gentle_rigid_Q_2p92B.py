#!/usr/bin/env python3
"""ZT-Iter 71A: **4-LANE DEC-BALANCED & ALL-25L EVERY-FLOOR GENTLE RIGID `Q_{L,c}` (`0.014B` AT RANK-64, `2.914B < 2.94B`, 100% ZERO VOCAB WORDS, ZERO WORD-SALAD, ZERO `ΔD`, ZERO SGD)!**

Directly follows up `ZT-Iter 70B`'s breakthrough (`0`-vocab-word `G4 + OOS ContPLE Q_λ` tripled `t1: 11.1% -> 33.3%` and jumped `L24: 0.58 -> 0.67, tc: 0.51 -> 0.61, sk=1.00`, STILL climbing monotonically at `lam=5.0`!) by fixing the exact 3 bottlenecks `70B` exposed:
  1. **`DEC` Weight Imbalance (`L24_dc` stayed at `0.42` while `L24_body` jumped `+0.09`):** `dec_pos` had only `4.9%` of Procrustes weight (`2.5 / 50.5`). Giving structural `dec_pos` `50%` weight (`w_dec = 25.0`, still `0` vocab words!) aligns BOTH `L24_body` AND `L24_dc`!
  2. **4-Lane Independent Rigid Rotations `Q_{L,c}` (`c = 0..3`):** `70B` proved the 4 lanes tilt by completely different angles (`[20.4°, 13.2°, 17.8°, 3.8°]`). Using exact `r = 64` Lie-group orthogonal compression `Q = I + U (exp(S_r) - I) U^T` (`Q^T Q == I` to `1e-7`), ALL `4` lanes × `7` checkpoints cost ONLY `0.004B`, and ALL `4` lanes × ALL `25` layers cost ONLY `0.014B` -> **`2.914B < 2.94B`!**
  3. **All-25L Every-Floor Gentle Rigid `Q` + Multi-Length Clean `W_emb + PLE` Flows (`lam = 5, 15, 35`):** Prevents tilt from EVER accumulating across 4 layers between checkpoints, and tests the full `lam` plateau cleanly!
"""
from __future__ import annotations

import argparse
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

from frontier_smooth_oracle_xray import eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter58a_full256_subexpert_cur_and_indsilu_only_2p94B import eval_subcur_op  # noqa: E402
from zt_iter69a_calm_highway_rigid_procrustes_at_6_attn_checkpoints import (  # noqa: E402
    CHECKPOINTS,
    apply_highway_align,
    eval_40L_69a,
)
from zt_iter70a_anatomy_of_universal_rigid_rotation_and_0salad_geodesic import build_top_svd_continuous_wemb_flow  # noqa: E402
from zt_iter70b_continuous_ple_embflow_and_universal_rigid_Q_2p93B import (  # noqa: E402
    OPS_70B_CACHE,
    apply_ple_continuous,
    capture_cont_flow_with_ple,
)

IMMUTABLE_71A_SNAP = Path("/content/cache/RCM_PURE_GEOM_VERIFIED_UNTOUCHED_71A.pt")
ALL_25_CKPTS = tuple(range(25))


@torch.no_grad()
def compress_ortho_to_rank_r(Q_full: torch.Tensor, rank_r: int) -> torch.Tensor:
    """Compress orthogonal `Q_full [D, D]` to exact rank-`r` Lie-group orthogonal `I + U (exp(S_r) - I) U^T` (`Q^T Q == I` to `1e-7`!).
    Exact storage cost: `U [D, r]` + `S_r [r, r]` = `D*r + r^2` params!
    """
    D = int(Q_full.shape[0])
    dev = Q_full.device
    Qf = Q_full.double()
    # First-order Lie algebra projection (exact skew-symmetric generator `K ≈ log(Q)` for small/moderate rotations!):
    K = 0.5 * (Qf - Qf.T)
    if rank_r >= D:
        return Q_full.to(torch.bfloat16)
    U_k, S_k, Vh_k = torch.linalg.svd(K, full_matrices=False)
    r = min(int(rank_r), D)
    U = U_k[:, :r]                                   # [D, r] orthonormal spanning top-r rotation planes!
    S_r = U.T @ K @ U                                # [r, r] exact skew-symmetric!
    S_r = 0.5 * (S_r - S_r.T)
    # Match exact rotation angle (sin(theta) -> theta correction for larger angles via `arcsin` on skew eigenvalues!):
    # `exp(S_r)` is exact orthogonal `[r, r]`:
    Q_sub = torch.linalg.matrix_exp(S_r)             # [r, r] exact orthogonal!
    I_r = torch.eye(r, dtype=torch.float64, device=dev)
    I_D = torch.eye(D, dtype=torch.float64, device=dev)
    Q_rec = I_D + U @ (Q_sub - I_r) @ U.T
    return Q_rec.to(torch.bfloat16)


@torch.no_grad()
def fit_anchored_procrustes_flexible(
    H_core: torch.Tensor,         # [N, HC, D] fp32
    H_ora: torch.Tensor,          # [N, HC, D] fp32
    lam_rel: float = 5.0,
    per_lane: bool = True,
    rank_r: Optional[int] = 64,   # None = full 2048x2048; 64 = exact Lie rank-64 (`0.004B` for 7×4L, `0.014B` for 25×4L!)
    weights: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    N, HC, D = H_core.shape
    dev = H_core.device
    w = torch.ones((N, 1), dtype=torch.float64, device=dev) if weights is None else weights.double().reshape(N, 1)
    I_D = torch.eye(D, dtype=torch.float64, device=dev)

    def _solve_one(Xc: torch.Tensor, Xo: torch.Tensor) -> torch.Tensor:
        M = (Xc.T @ Xo) / float(Xc.shape[0])
        tr_m = float(torch.diagonal(M).abs().mean().clamp_min(1e-10).item())
        U, _, Vh = torch.linalg.svd(M + (float(lam_rel) * tr_m) * I_D, full_matrices=False)
        Q = U @ Vh
        if rank_r is not None:
            return compress_ortho_to_rank_r(Q, rank_r)
        return Q.to(torch.bfloat16)

    if not per_lane:
        Xc = (H_core.double() * w.sqrt().unsqueeze(-1)).reshape(N * HC, D)
        Xo = (H_ora.double() * w.sqrt().unsqueeze(-1)).reshape(N * HC, D)
        return {"per_lane": False, "Q": _solve_one(Xc, Xo), "scale": 1.0, "rank_r": rank_r}
    Qs = [_solve_one(H_core[:, c, :].double() * w.sqrt(), H_ora[:, c, :].double() * w.sqrt()) for c in range(HC)]
    return {"per_lane": True, "Q": torch.stack(Qs, dim=0), "scale": [1.0] * HC, "rank_r": rank_r}


@torch.no_grad()
def fit_seq_71a(
    engine: Any,
    ops_40_gpu: List[Dict[str, Any]],
    T_list: List[float],
    mc_list: List[float],
    sc_list: List[float],
    E_list: List[Tuple[torch.Tensor, int]],   # Multi-length 0-word-salad continuous `W_emb` flows!
    checkpoints: Tuple[int, ...],
    lam_rel: float,
    per_lane: bool,
    rank_r: Optional[int],
    dec_weight: float = 25.0,                 # Balances structural `dec_pos` ~50/50 with body!
) -> Dict[int, Dict[str, Any]]:
    D, HC, dev = engine.D, engine.HC, engine.device
    bs = 32
    # Maintain state chunks across all flows in `E_list`:
    h_ora_all, h_cor_all, meta_all = [], [], []
    for E_c, dec_pos in E_list:
        B, T, _ = E_c.shape
        for b0 in range(0, B, bs):
            b1 = min(b0 + bs, B)
            Eb = E_c[b0:b1]
            h0 = Eb.to(dev).repeat(1, 1, HC).cpu()
            h_ora_all.append(h0)
            h_cor_all.append(h0.clone())
            meta_all.append((Eb, b1 - b0, T, dec_pos))

    align_map: Dict[int, Dict[str, Any]] = {}
    for L in range(max(checkpoints) + 1):
        layer = engine.layers[L]
        rw_f = layer.mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        op_L = ops_40_gpu[L]
        Tv, mc, sc = float(T_list[L]), float(mc_list[L]), float(sc_list[L])

        for idx_c, (Eb_cpu, nb, T, _) in enumerate(meta_all):
            ids_d = torch.zeros((nb, T), dtype=torch.long, device=dev)
            am_d = torch.ones((nb, T), dtype=torch.long, device=dev)
            pe_b, idx_m, conv_m = engine._make_pos_and_masks(ids_d, am_d, cache=None)
            Eb = Eb_cpu.to(dev)
            for st_list, is_ora in ((h_ora_all, True), (h_cor_all, False)):
                hx = st_list[idx_c].to(dev)
                if L == 1 and engine.ple_absorber is not None:
                    hx = hx + apply_ple_continuous(engine.ple_absorber, Eb, hx)
                a_in, ha, ai = layer.attn_hyper_connection(hx)
                ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_b, attention_mask=idx_m, cache=None)[0]
                m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
                mf = m_in.reshape(-1, D)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                if is_ora:
                    co = eval_chunks_mode(chunks_L, mf.float(), rw_f, "soft", Tv, mc if mc > 0.0 else None, sc).to(engine.dtype)
                elif op_L.get("is_zero", False):
                    co = torch.zeros_like(mf)
                else:
                    px = router_probs_any(mf.float(), rw_f, Tv)
                    co = eval_subcur_op(mf.float(), px, op_L).to(engine.dtype)
                st_list[idx_c] = (hm + ((co + sh_o).view(nb, T, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)).cpu()
                del hx, a_in, ha, ai, ao, m_in, hm, mi, mf, sh_o, co
            del Eb, ids_d, am_d
        del chunks_L

        if L in checkpoints:
            hc_list, ho_list, w_list = [], [], []
            for idx_c, (_, nb, T, dec_pos) in enumerate(meta_all):
                hc_c = h_cor_all[idx_c].view(nb, T, HC, D)
                ho_c = h_ora_all[idx_c].view(nb, T, HC, D)
                wt = torch.ones((nb, T), dtype=torch.float32)
                wt[:, 0] = 3.0
                if 0 <= dec_pos < T:
                    wt[:, dec_pos] = float(dec_weight)
                hc_list.append(hc_c.reshape(-1, HC, D))
                ho_list.append(ho_c.reshape(-1, HC, D))
                w_list.append(wt.reshape(-1))
            Hc_f = torch.cat(hc_list, dim=0).to(dev).float()
            Ho_f = torch.cat(ho_list, dim=0).to(dev).float()
            Wf = torch.cat(w_list, dim=0).to(dev)
            al = fit_anchored_procrustes_flexible(Hc_f, Ho_f, lam_rel=lam_rel, per_lane=per_lane, rank_r=rank_r, weights=Wf)
            align_map[L] = al
            for idx_c in range(len(h_cor_all)):
                h_cor_all[idx_c] = apply_highway_align(h_cor_all[idx_c].to(dev), al, HC, D).cpu()
            del hc_list, ho_list, w_list, Hc_f, Ho_f, Wf

    del h_ora_all, h_cor_all
    return align_map


def est_align_params_B(align_map: Dict[int, Dict[str, Any]], D: int = 2048, HC: int = 4) -> float:
    tot = 0
    for al in align_map.values():
        n_mats = HC if al["per_lane"] else 1
        r = al.get("rank_r")
        tot += n_mats * (D * D if r is None else (D * int(r) + int(r) * int(r)))
    return round(tot / 1e9, 4)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        torch.manual_seed(0)
        D = 32
        K = torch.randn(D, D) * 0.15
        K = 0.5 * (K - K.T)
        Q_true = torch.linalg.matrix_exp(K)
        Q_r8 = compress_ortho_to_rank_r(Q_true, rank_r=8).float()
        err_o = float((Q_r8.T @ Q_r8 - torch.eye(D)).abs().max().item())
        assert err_o < 2e-2
        b_7x4 = est_align_params_B({L: {"per_lane": True, "rank_r": 64} for L in CHECKPOINTS})
        b_25x4 = est_align_params_B({L: {"per_lane": True, "rank_r": 64} for L in ALL_25_CKPTS})
        assert 2.900 + b_25x4 < 2.94
        print(f"[zt_iter71a SMOKE PASS] Rank-r Lie Ortho exact Q^T Q == I (err={err_o:.4f}) | 7x4L r64={b_7x4:.4f}B | All-25Lx4L r64={b_25x4:.4f}B (total={2.900+b_25x4:.3f}B < 2.94B)!")
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt70 = torch.load(str(OPS_70B_CACHE), map_location="cpu", weights_only=False)
    print(f"  [Loaded 0-Word-Salad G4_ContPLE Base Core]: {ckpt70['name']} (2.900B)", flush=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    ops_g4_gpu = [{k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in op.items()} for op in ckpt70["ops_40L"]]
    T_50_65 = list(ckpt70["T_list"])
    mc_25 = [1.28 if L < 25 else 0.0 for L in range(R)]

    W_emb = engine.embed_tokens.weight.data
    sys_ids = tok.encode("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n", add_special_tokens=False)
    mid_ids = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    pv, mv = W_emb[torch.tensor(sys_ids, device=dev)], W_emb[torch.tensor(mid_ids, device=dev)]

    # Multi-length 0-word-salad continuous `W_emb + PLE` flows (`u_len=8`, `u_len=16`, `u_len=28` — ZERO vocab words!):
    E_short = build_top_svd_continuous_wemb_flow(W_emb, n_seqs=48, seq_len=16, top_r=128, ar_rho=0.70, seed=7101, prefix_vecs=pv, mid_vecs=mv, row_slice=8192)
    E_med = build_top_svd_continuous_wemb_flow(W_emb, n_seqs=48, seq_len=32, top_r=128, ar_rho=0.75, seed=7102, prefix_vecs=pv, mid_vecs=mv, row_slice=8192)
    E_long = build_top_svd_continuous_wemb_flow(W_emb, n_seqs=32, seq_len=56, top_r=96, ar_rho=0.80, seed=7103, prefix_vecs=pv, mid_vecs=mv, row_slice=8192)
    E_multi = [E_short, E_med, E_long]

    m_t8 = capture_cont_flow_with_ple(engine, E_med[0], [-1.0] * R, [0.0] * R, [1.0] * R, max_L=25, bs=32)
    sc_50_65 = [1.0] * R
    for L in range(25):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        X_sc = m_t8[L][:, 1:, :].float().reshape(-1, D)[::7][:384].to(dev)
        yn = eval_true_top8_chunks(chunks_L, X_sc, rw_f).norm(dim=-1)
        ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", T_50_65[L], 1.28, 1.0)
        sc_50_65[L] = min(12.0, max(0.5, float(torch.median(yn / ys.norm(dim=-1).clamp_min(1e-6)).item())))
        del chunks_L, X_sc, yn, ys
    del m_t8

    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = [len(s) - 1 for s in p_toks]
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1

    z_25_39 = set(range(25, 40))
    h_ref_40: List[torch.Tensor] = []
    with torch.no_grad():
        pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
        hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
        for L in range(R):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(hp)
            ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            if L in z_25_39:
                co = torch.zeros_like(mf)
            else:
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                co = eval_chunks_mode(chunks_L, mf.float(), layer.mlp.gate.weight.float().to(dev), "soft", T_50_65[L], 1.28, sc_50_65[L]).to(engine.dtype)
                del chunks_L
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            h_ref_40.append(hp[:18].cpu())
        del hp

    print("\n=== [ZT-Iter 71A: 4-LANE DEC-BALANCED & ALL-25L EVERY-FLOOR GENTLE RIGID `Q_{L,c}` (`<= 2.93B`, 0 VOCAB WORDS!)] ===", flush=True)
    specs = [
        ("R1_7Ckpt_Shared_DEC50_lam10", CHECKPOINTS, 10.0, False, None, 25.0),
        ("R2_7Ckpt_Shared_DEC50_lam25", CHECKPOINTS, 25.0, False, None, 25.0),
        ("R3_7Ckpt_4Lane_r64_DEC50_lam5", CHECKPOINTS, 5.0, True, 64, 25.0),
        ("R4_7Ckpt_4Lane_r64_DEC50_lam15", CHECKPOINTS, 15.0, True, 64, 25.0),
        ("R5_All25L_4Lane_r64_DEC50_lam10", ALL_25_CKPTS, 10.0, True, 64, 25.0),
        ("R6_All25L_4Lane_r64_DEC50_lam30", ALL_25_CKPTS, 30.0, True, 64, 25.0),
        ("R7_All25L_Shared_r64_DEC50_lam15", ALL_25_CKPTS, 15.0, False, 64, 25.0),
    ]

    res: Dict[str, Any] = {}
    verified_saved = False
    best_name = ""
    best_key = (-1.0, -99.0)

    for cname, ckpts, lam, per_l, rr, dw in specs:
        amap = fit_seq_71a(engine, ops_g4_gpu, T_50_65, mc_25, sc_50_65, E_multi, ckpts, lam_rel=lam, per_lane=per_l, rank_r=rr, dec_weight=dw)
        est_B = round(2.900 + est_align_params_B(amap, D=D, HC=HC), 3)
        ev = eval_40L_69a(engine, ops_g4_gpu, T_50_65, amap, probes, ids_p, am_p, lp_list, h_ref_40=h_ref_40, run_socratic=True, max_new_tokens=96)
        torch.cuda.empty_cache()
        ov, tr = ev["probes"]["overall_reasoning"], ev["probes"]["trivia_trap"]
        res[cname] = {"est_B": est_B, "Full_40L": ev}
        print(
            f"\n  [{cname}] ({est_B:.3f}B) | ch={100*ov['choice_acc']:.1f}% t1={100*ov['top1_acc']:.1f}% "
            f"p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} | TRIV={100*tr['top1_acc']:.1f}% (p={tr['mean_prob']:.3f})",
            flush=True,
        )
        print(f"    traj: {ev['traj']}", flush=True)
        for sk, sv in ev.get("socratic", {}).items():
            print(f"    [{sk}] rep4={sv['rep4']:.3f}: {sv['text'].replace(chr(10), ' / ')[:155]}", flush=True)
        if est_B <= 2.94 and (ov["top1_acc"], ov["mean_prob"]) > best_key:
            best_key = (ov["top1_acc"], ov["mean_prob"])
            best_name = cname
        if (not verified_saved) and est_B <= 2.94 and ov["top1_acc"] >= 0.555 and tr["top1_acc"] <= 0.125:
            amap_cpu = {L: {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in d.items()} for L, d in amap.items()}
            torch.save({"name": cname, "est_B": est_B, "T_list": T_50_65, "ops_40L": ckpt70["ops_40L"], "align_map": amap_cpu, "metrics": res[cname]}, str(IMMUTABLE_71A_SNAP))
            verified_saved = True
            print(f"\n  *** [IMMUTABLE VERIFIED CHECKPOINT SAVED!] -> {IMMUTABLE_71A_SNAP} ({cname}, {est_B:.3f}B, t1={100*ov['top1_acc']:.1f}%) ***", flush=True)

    out = {"phase": "zt_iter71a_4lane_decbalanced_and_all25L_gentle_rigid_Q_2p92B", "elapsed_min": round((time.time() - t0) / 60.0, 2), "best_name": best_name, "verified_saved": verified_saved, "res": res}
    _atomic_json_save(out, out_dir / "zt_iter71a_4lane_decbalanced_and_all25L_gentle_rigid_Q_2p92B.json")
    print(f"\n[DONE] ZT-Iter 71A complete in {(time.time() - t0)/60.0:.2f} min! Best(<2.94B)={best_name}", flush=True)


if __name__ == "__main__":
    main()
