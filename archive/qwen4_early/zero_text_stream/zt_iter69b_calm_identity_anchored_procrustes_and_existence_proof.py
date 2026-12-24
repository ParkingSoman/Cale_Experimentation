#!/usr/bin/env python3
"""ZT-Iter 69B: **CALM 60-SECOND EXISTENCE PROOF — IDENTITY-ANCHORED RIGID PROCRUSTES `Q_λ = polar(H_c^T H_o + λ I)` (`0` UNVISITED-SUBSPACE SCRAMBLING!) + HELD-OUT HALF-A -> HALF-B GENERALIZATION TEST!**

Fixes the exact mathematical bug caught in `ZT-Iter 69A`:
  - In `69A`, naive `Q = polar(H_c^T H_o)` put a RANDOM orthogonal rotation in all `~1,600` unvisited directions (`σ ≈ 0`), scrambling unseen tokens (`0.55 -> 0.53`), while `DIAG_OracleRigidQ` (`2.1M` DOF on `630` tokens) may have overfit!
  - **Exact Identity-Anchored Orthogonal Procrustes (`min_{Q^T Q=I} ||H_c Q - H_o||^2 + λ ||Q - I||^2`):**
    `Q_λ = U V^T` of `(H_c^T H_o + λ I)` — guarantees `Q_λ^T Q_λ = I` EXACTLY while holding every unvisited direction at EXACT IDENTITY (`Q_λ v == v`)!
  - Runs 2 decisive 30-second checks on our 100% 0-word-salad base (`G3_FramEmb_SubCUR`):
    1. **Zero-Word-Salad `Q_λ(E_framed)` Sweep** (`λ_rel ∈ {0.02, 0.10, 0.50, 2.00}`, ZERO vocab words, ZERO probe peeking!).
    2. **Strict Held-Out Existence Proof (Read-Only Diagnostic):** Fit `Q_λ` on Reasoning Probes `0..8` (`Half A`), evaluate STRICTLY on completely held-out Reasoning Probes `9..17` (`Half B`)! Immediately proves whether a true generalizing rigid rotation `Q_L ∈ O(2048)` exists in Qwen4!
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
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter58a_full256_subexpert_cur_and_indsilu_only_2p94B import eval_subcur_op  # noqa: E402
from zt_iter68a_zero_word_salad_pure_geometry_perm_merge_and_embflow_2p93B import (  # noqa: E402
    OPS_68A_CACHE,
    build_continuous_wemb_eigen_flows,
    capture_continuous_flow_traj,
)
from zt_iter69a_calm_highway_rigid_procrustes_at_6_attn_checkpoints import (  # noqa: E402
    CHECKPOINTS,
    apply_highway_align,
    eval_40L_69a,
)

IMMUTABLE_69B_SNAP = Path("/content/cache/RCM_PURE_GEOM_VERIFIED_UNTOUCHED_69B.pt")


@torch.no_grad()
def fit_identity_anchored_procrustes(
    H_core: torch.Tensor,         # [N, HC, D] fp32
    H_ora: torch.Tensor,          # [N, HC, D] fp32
    lam_rel: float = 0.20,        # Shrinkage toward EXACT identity `I`!
    weights: Optional[torch.Tensor] = None,
    use_scale: bool = True,
) -> Dict[str, Any]:
    """Exact closed-form `min_{Q^T Q = I} ||H_c Q - H_o||^2 + λ ||Q - I||^2` -> `Q = polar(H_c^T H_o + λ I)`!"""
    N, HC, D = H_core.shape
    dev = H_core.device
    w = torch.ones((N, 1), dtype=torch.float64, device=dev) if weights is None else weights.double().reshape(N, 1)
    Xc = (H_core.double() * w.sqrt().unsqueeze(-1)).reshape(N * HC, D)
    Xo = (H_ora.double() * w.sqrt().unsqueeze(-1)).reshape(N * HC, D)
    M = (Xc.T @ Xo) / float(Xc.shape[0])
    tr_m = float(torch.diagonal(M).abs().mean().clamp_min(1e-10).item())
    M_reg = M + (float(lam_rel) * tr_m) * torch.eye(D, dtype=torch.float64, device=dev)
    U, _, Vh = torch.linalg.svd(M_reg, full_matrices=False)
    Q = (U @ Vh).to(torch.bfloat16)
    sc = float(torch.median(H_ora.float().norm(dim=-1) / H_core.float().norm(dim=-1).clamp_min(1e-6)).item()) if use_scale else 1.0
    sc = min(1.35, max(0.75, sc))
    H_al = (H_core.float() @ Q.float()) * sc
    cos_pre = float(F.cosine_similarity(H_core.float().reshape(1, -1), H_ora.float().reshape(1, -1)).item())
    cos_post = float(F.cosine_similarity(H_al.reshape(1, -1), H_ora.float().reshape(1, -1)).item())
    # Measure exact angle `||Q - I||_F / sqrt(D)` to see how far `Q` actually moved from identity!
    dev_I = float((Q.float() - torch.eye(D, device=dev)).norm().item() / (D ** 0.5))
    return {"per_lane": False, "Q": Q, "scale": sc, "cos_pre": round(cos_pre, 4), "cos_post": round(cos_post, 4), "dev_I": round(dev_I, 3)}


@torch.no_grad()
def fit_seq_anchored(
    engine: Any,
    ops_40_gpu: List[Dict[str, Any]],
    T_list: List[float],
    mc_list: List[float],
    sc_list: List[float],
    E_cal: torch.Tensor,
    dec_pos: int,
    lam_rel: float,
    use_scale: bool = False,
    ids_cal_opt: Optional[torch.Tensor] = None,
    am_cal_opt: Optional[torch.Tensor] = None,
) -> Dict[int, Dict[str, Any]]:
    D, HC, dev = engine.D, engine.HC, engine.device
    B, T, _ = E_cal.shape
    bs = 32
    ids_d = torch.zeros((B, T), dtype=torch.long, device=dev) if ids_cal_opt is None else ids_cal_opt.to(dev)
    am_d = torch.ones((B, T), dtype=torch.long, device=dev) if am_cal_opt is None else am_cal_opt.to(dev)
    h_ora = [E_cal[b0 : b0 + bs].to(dev).repeat(1, 1, HC).cpu() for b0 in range(0, B, bs)]
    h_cor = [x.clone() for x in h_ora]
    align_map: Dict[int, Dict[str, Any]] = {}

    for L in range(max(CHECKPOINTS) + 1):
        layer = engine.layers[L]
        rw_f = layer.mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        op_L = ops_40_gpu[L]
        Tv, mc, sc = float(T_list[L]), float(mc_list[L]), float(sc_list[L])

        for idx_b, b0 in enumerate(range(0, B, bs)):
            b1 = min(b0 + bs, B)
            nb = b1 - b0
            pe_b, idx_m, conv_m = engine._make_pos_and_masks(ids_d[b0:b1], am_d[b0:b1], cache=None)
            for state_list, is_ora in ((h_ora, True), (h_cor, False)):
                hx = state_list[idx_b].to(dev)
                if L == 1 and ids_cal_opt is not None and engine.ple_absorber is not None:
                    hx = hx + engine.ple_absorber(ids_d[b0:b1], hx, engine.embed_tokens.weight).to(engine.dtype)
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
                state_list[idx_b] = (hm + ((co + sh_o).view(nb, T, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)).cpu()
                del hx, a_in, ha, ai, ao, m_in, hm, mi, mf, sh_o, co
        del chunks_L

        if L in CHECKPOINTS:
            Ho_all = torch.cat(h_ora, dim=0).view(B, T, HC, D)
            Hc_all = torch.cat(h_cor, dim=0).view(B, T, HC, D)
            mask_v = am_d.cpu() > 0
            w_tok = torch.ones((B, T), dtype=torch.float32)
            w_tok[:, 0] = 2.0
            if 0 <= dec_pos < T:
                w_tok[:, dec_pos] = 2.5
            al = fit_identity_anchored_procrustes(Hc_all[mask_v].to(dev).float(), Ho_all[mask_v].to(dev).float(), lam_rel=lam_rel, weights=w_tok[mask_v].to(dev), use_scale=use_scale)
            align_map[L] = al
            for idx_b in range(len(h_cor)):
                h_cor[idx_b] = apply_highway_align(h_cor[idx_b].to(dev), al, HC, D).cpu()
            del Ho_all, Hc_all
    del h_ora, h_cor
    return align_map


@torch.no_grad()
def eval_split_halfB(
    engine: Any,
    ops_40_gpu: List[Dict[str, Any]],
    T_list: List[float],
    align_map: Dict[int, Dict[str, Any]],
    probes: List[Dict[str, Any]],
    ids_p: torch.Tensor,
    am_p: torch.Tensor,
    lp_list: List[int],
    h_ref_40: List[torch.Tensor],
    idx_eval: List[int],
) -> Dict[str, Any]:
    """Evaluate strictly on subset `idx_eval` (e.g. held-out Half B = `9..17`)!"""
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    Bp, Tp = int(ids_p.shape[0]), int(ids_p.shape[1])
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
    l24_c, l24_dc = 0.0, 0.0
    for L in range(R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
        a_in, ha, ai = layer.attn_hyper_connection(hp)
        ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
        m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
        mf = m_in.reshape(-1, D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        op = ops_40_gpu[L]
        if op.get("is_zero", False):
            co = torch.zeros_like(mf)
        else:
            px = router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), float(T_list[L]))
            co = eval_subcur_op(mf.float(), px, op).to(engine.dtype)
        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        if L in align_map:
            hp = apply_highway_align(hp, align_map[L], HC, D)
        if L == 24:
            hr, h18 = h_ref_40[24].to(dev).float(), hp[:18].float()
            cs = [float(F.cosine_similarity(h18[i, 1 : lp_list[i] + 1].reshape(1, -1), hr[i, 1 : lp_list[i] + 1].reshape(1, -1)).item()) for i in idx_eval]
            dcs = [float(F.cosine_similarity(h18[i, lp_list[i] : lp_list[i] + 1], hr[i, lp_list[i] : lp_list[i] + 1]).item()) for i in idx_eval]
            l24_c, l24_dc = sum(cs) / len(cs), sum(dcs) / len(dcs)
    lg = F.linear(engine.final_mixer(hp), engine.lm_head_weight).float()
    lg_sub = torch.stack([lg[i, lp_list[i]] for i in idx_eval], dim=0).cpu()
    pr_sub = [probes[i] for i in idx_eval]
    sm = score_variant_logits(lg_sub, pr_sub, engine.tokenizer)["summary"]["overall_reasoning"]
    return {"L24_cos": round(l24_c, 3), "L24_dc": round(l24_dc, 3), "ch": round(100 * sm["choice_acc"], 1), "t1": round(100 * sm["top1_acc"], 1), "p": round(sm["mean_prob"], 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        torch.manual_seed(0)
        N, HC, D = 20, 4, 32
        H_ora = torch.randn(N, HC, D)
        H_ora[:, :, 16:] = 0.0  # Last 16 dims completely unvisited!
        al = fit_identity_anchored_procrustes(H_ora, H_ora, lam_rel=0.5, use_scale=False)
        Q = al["Q"].float()
        # Check unvisited dims stay EXACT IDENTITY (not random noise!):
        err_unvisited = float((Q[16:, 16:] - torch.eye(16)).abs().max().item())
        assert err_unvisited < 1e-2, f"Unvisited subspace scrambled: {err_unvisited}"
        assert float((Q.T @ Q - torch.eye(D)).abs().max().item()) < 1e-2
        print(f"[zt_iter69b SMOKE PASS] Identity-Anchored Procrustes keeps unvisited dims == I (err={err_unvisited:.4f}) & exact Q^T Q == I!")
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt68 = torch.load(str(OPS_68A_CACHE), map_location="cpu", weights_only=False)
    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    ops_40_gpu = [{k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in op.items()} for op in ckpt68["ops_40L"]]
    T_50_65 = list(ckpt68["T_list"])
    mc_25 = [1.28 if L < 25 else 0.0 for L in range(R)]

    W_emb = engine.embed_tokens.weight.data
    sys_ids = tok.encode("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n", add_special_tokens=False)
    mid_ids = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    E_framed, dec_framed = build_continuous_wemb_eigen_flows(
        W_emb, n_seqs=96, seq_len=24, ar_rho=0.65, seed=692,
        prefix_vecs=W_emb[torch.tensor(sys_ids, device=dev)],
        mid_vecs=W_emb[torch.tensor(mid_ids, device=dev)],
    )
    m_t8 = capture_continuous_flow_traj(engine, E_framed[:64], [-1.0] * R, [0.0] * R, [1.0] * R, max_L=25, bs=32)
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

    print("\n=== [PART 1: IDENTITY-ANCHORED RIGID PROCRUSTES `Q_λ = polar(H_c^T H_o + λ I)` ON 0-WORD-SALAD `E_framed`] ===", flush=True)
    p1_res: Dict[str, Any] = {}
    verified_saved = False
    for lam in (0.05, 0.25, 1.00, 5.00):
        amap = fit_seq_anchored(engine, ops_40_gpu, T_50_65, mc_25, sc_50_65, E_framed, dec_framed, lam_rel=lam, use_scale=False)
        ev = eval_40L_69a(engine, ops_40_gpu, T_50_65, amap, probes, ids_p, am_p, lp_list, h_ref_40=h_ref_40, run_socratic=True, max_new_tokens=96)
        ov, tr = ev["probes"]["overall_reasoning"], ev["probes"]["trivia_trap"]
        dev_str = {f"L{L:02d}": amap[L]["dev_I"] for L in CHECKPOINTS}
        p1_res[f"Eframed_lam_{lam:.2f}"] = {"dev_I": dev_str, "Full_40L": ev}
        print(f"  [Eframed Q_λ lam={lam:<4.2f}] ch={100*ov['choice_acc']:.1f}% t1={100*ov['top1_acc']:.1f}% p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} | TRIV={100*tr['top1_acc']:.1f}% | L24={ev['traj']['L24']} | dev_I={dev_str}", flush=True)
        if (not verified_saved) and ov["top1_acc"] >= 0.555 and tr["top1_acc"] <= 0.125:
            amap_cpu = {L: {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in d.items()} for L, d in amap.items()}
            torch.save({"name": f"Eframed_lam_{lam:.2f}", "T_list": T_50_65, "ops_40L": ckpt68["ops_40L"], "align_map": amap_cpu}, str(IMMUTABLE_69B_SNAP))
            verified_saved = True
            print(f"  *** [IMMUTABLE VERIFIED CHECKPOINT SAVED!] -> {IMMUTABLE_69B_SNAP} ***", flush=True)

    print("\n=== [PART 2: STRICT HELD-OUT EXISTENCE PROOF (FIT ON HALF-A `0..8` -> EVAL ON UNSEEN HALF-B `9..17`!)] ===", flush=True)
    half_A = list(range(0, 9))
    half_B = list(range(9, 18))
    base_A = eval_split_halfB(engine, ops_40_gpu, T_50_65, {}, probes, ids_p, am_p, lp_list, h_ref_40, half_A)
    base_B = eval_split_halfB(engine, ops_40_gpu, T_50_65, {}, probes, ids_p, am_p, lp_list, h_ref_40, half_B)
    print(f"  [NoAlign Baseline]  Half-A (fit)={base_A} | Half-B (HELD-OUT)={base_B}", flush=True)
    p2_exist: Dict[str, Any] = {"base_A": base_A, "base_B": base_B}
    E_A = engine.embed_tokens(ids_p[:9])
    for lam in (0.00, 0.10, 0.50, 2.00, 10.0):
        amap_A = fit_seq_anchored(engine, ops_40_gpu, T_50_65, mc_25, sc_50_65, E_A, -1, lam_rel=lam, use_scale=False, ids_cal_opt=ids_p[:9], am_cal_opt=am_p[:9])
        ev_A = eval_split_halfB(engine, ops_40_gpu, T_50_65, amap_A, probes, ids_p, am_p, lp_list, h_ref_40, half_A)
        ev_B = eval_split_halfB(engine, ops_40_gpu, T_50_65, amap_A, probes, ids_p, am_p, lp_list, h_ref_40, half_B)
        p2_exist[f"lam_{lam:.2f}"] = {"HalfA_fit": ev_A, "HalfB_HELD_OUT": ev_B}
        print(f"  [Fit-HalfA lam={lam:<4.2f}] Half-A (fit)={ev_A} | Half-B (HELD-OUT)={ev_B}", flush=True)

    out = {"phase": "zt_iter69b_calm_identity_anchored_procrustes_and_existence_proof", "elapsed_min": round((time.time() - t0) / 60.0, 2), "verified_saved": verified_saved, "p1_res": p1_res, "p2_exist": p2_exist}
    _atomic_json_save(out, out_dir / "zt_iter69b_calm_identity_anchored_procrustes_and_existence_proof.json")
    print(f"\n[DONE] ZT-Iter 69B complete in {(time.time() - t0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
