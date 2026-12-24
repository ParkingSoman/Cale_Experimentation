#!/usr/bin/env python3
"""ZT-Iter 73B: **10,000× NON-STACKING DEPTH COLLAPSE (`N = 25 -> 6–10` HOPS) + ROUTED DEGREE-2 BILINEAR ORACLE (EMPTY 2×2 CORNER!) + CROSS-LAYER UNIFIED BANK X-RAY (`0` VOCAB WORDS, `0` FITTING, `0` SGD)!**

Directly tests Shonu's 10,000× non-stacking & nonlinearization hypotheses in ~60s on A100:
  - **PART 1 (25s) — NON-STACKING DEPTH COLLAPSE (`N = 25 -> 6, 7, 8, 9, 10` Full-Attention Hops in Smooth Oracle):**
    Tests whether keeping MoE ONLY at `6–10` Full-Attention checkpoints (`4×` budget per hop!) preserves `>= 65%–78% t1`
    and high contrastive steering `L24_con`, BOTH via direct hop-only AND via **exact 4-layer block-summed kick folding**
    onto the `7` Full-Attention checkpoints!
  - **PART 2 (20s) — ROUTED DEGREE-2 BILINEAR / POLYNOMIAL ORACLE (FILLING THE EMPTY 2×2 CORNER!):**
    Replaces `capped_silu(g, 1.28)` inside ALL 256 routed experts (`L00..24`) with exact smooth polynomials:
      1. `Deg2_PureBilinear` (`φ(g) = 0.5 g` -> PURE `(G_e x) ⊙ (U_e x)`!)
      2. `Deg2_Poly1_AffineBilinear` (`φ(g) = a_0 + a_1 g` -> exact Degree-1+2 `a_0 U_e x + a_1 (G_e x) ⊙ (U_e x)`!)
      3. `Deg2_Poly2_QuadraticGate` (`φ(g) = a_0 + a_1 g + a_2 g^2` -> exact smooth polynomial, 0 sharp SiLU!)
      4. `Deg2_TanhLinear` (`φ(g) = 1.28 tanh(0.5 g / 1.28)` -> pure odd smooth saturating bilinear!)
    Compare directly against `72A`'s Degree-1 crash (`5.6% t1`) and `C0` Oracle (`77.8% t1`)!
  - **PART 3 (15s) — CROSS-LAYER DEPTH-SHARING GEOMETRY (CAN ALL 25 LAYERS SHARE ONE UNIFIED 1.25B BANK?):**
    Measures exact cross-layer subspace overlap (top-64 principal angles & shared-bank effective rank of MoE outputs `y_L`
    AND pure-weight `D_L` write subspaces across `L = 0..24`!) — tells us immediately whether depth-sharing beats 25 isolated boxes!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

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
from smooth_core_frontier_xray import capped_silu  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter68a_zero_word_salad_pure_geometry_perm_merge_and_embflow_2p93B import build_continuous_wemb_eigen_flows  # noqa: E402
from zt_iter70b_continuous_ple_embflow_and_universal_rigid_Q_2p93B import (  # noqa: E402
    OPS_70B_CACHE,
    capture_cont_flow_with_ple,
)
from zt_iter71b_calm_microscope_of_Q_HalfA_and_continuous_Wlm_Wemb_flow import contrastive_cos  # noqa: E402


def fit_poly_to_capped_silu(deg: int, lo: float = -2.5, hi: float = 2.5, mcap: float = 1.28) -> List[float]:
    """Exact least-squares polynomial coefficients `[a_0, a_1, ..., a_deg]` matching `capped_silu(g, mcap)` on `[lo, hi]` (0 tokens!)."""
    g = torch.linspace(lo, hi, 4001, dtype=torch.float64)
    y = capped_silu(g.float(), mcap).double()
    # Gaussian-weighted around `0` (`σ = 1.2`) matching typical pre-activation scale!
    w = torch.exp(-0.5 * (g / 1.2) ** 2).sqrt()
    V = torch.stack([g ** k for k in range(deg + 1)], dim=1)
    sol = torch.linalg.lstsq(V * w.unsqueeze(1), y * w).solution
    return [float(c.item()) for c in sol]


@torch.no_grad()
def eval_chunks_custom_gate(
    chunks: List[Dict[str, torch.Tensor]],
    X: torch.Tensor,
    rw_f: torch.Tensor,
    T: float,
    scale: float,
    gate_fn: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Exact 256-expert routed evaluation with ANY smooth algebraic gate `φ(g)` (e.g. `0.5*g`, `a0+a1*g`, `a0+a1*g+a2*g^2`)!"""
    dev = X.device
    N, D = int(X.shape[0]), int(X.shape[1])
    p = router_probs_any(X, rw_f, T)
    out = torch.zeros((N, D), dtype=torch.float32, device=dev)
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        be = e1 - e0
        C = int(ch["dn_full"].shape[2])
        g_w, u_w, dn_w = ch["g_full"], ch["u_full"], ch["dn_full"]
        bs = 256
        for i0 in range(0, N, bs):
            xb = X[i0 : i0 + bs].to(g_w.dtype)
            b = int(xb.shape[0])
            pb = p[i0 : i0 + bs, e0:e1]
            g = F.linear(xb, g_w.reshape(be * C, D)).float().view(b, be, C)
            u = F.linear(xb, u_w.reshape(be * C, D)).float().view(b, be, C)
            act = gate_fn(g) * u * pb.unsqueeze(-1)
            y_ch = torch.bmm(act.permute(1, 0, 2).to(dn_w.dtype), dn_w.transpose(1, 2)).float().sum(dim=0)
            out[i0 : i0 + bs] += float(scale) * y_ch
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        c1 = fit_poly_to_capped_silu(1)
        c2 = fit_poly_to_capped_silu(2)
        g = torch.linspace(-2.0, 2.0, 41)
        r2_p1 = 1.0 - float(((capped_silu(g, 1.28) - (c1[0] + c1[1] * g)) ** 2).sum() / (capped_silu(g, 1.28) ** 2).sum())
        r2_p2 = 1.0 - float(((capped_silu(g, 1.28) - (c2[0] + c2[1] * g + c2[2] * g * g)) ** 2).sum() / (capped_silu(g, 1.28) ** 2).sum())
        print(f"[zt_iter73b SMOKE PASS] Poly1={c1} (R2={r2_p1:.4f}) | Poly2={c2} (R2={r2_p2:.4f})")
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt70 = torch.load(str(OPS_70B_CACHE), map_location="cpu", weights_only=False)
    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    T_50_65 = list(ckpt70["T_list"])
    W_emb = engine.embed_tokens.weight.data
    sys_ids = tok.encode("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n", add_special_tokens=False)
    mid_ids = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    pv, mv = W_emb[torch.tensor(sys_ids, device=dev)], W_emb[torch.tensor(mid_ids, device=dev)]

    E_sc, _ = build_continuous_wemb_eigen_flows(W_emb[:16384], n_seqs=64, seq_len=24, ar_rho=0.0, seed=721, prefix_vecs=pv, mid_vecs=mv)
    m_t8 = capture_cont_flow_with_ple(engine, E_sc, [-1.0] * R, [0.0] * R, [1.0] * R, max_L=25, bs=32)
    sc_50_65 = [1.0] * R
    for L in range(25):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        X_sc = m_t8[L][:, 1:, :].float().reshape(-1, D)[::7][:384].to(dev)
        yn = eval_true_top8_chunks(chunks_L, X_sc, rw_f).norm(dim=-1)
        ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", T_50_65[L], 1.28, 1.0)
        sc_50_65[L] = min(12.0, max(0.5, float(torch.median(yn / ys.norm(dim=-1).clamp_min(1e-6)).item())))
        del chunks_L, X_sc, yn, ys
    del m_t8, E_sc

    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = [len(s) - 1 for s in p_toks]
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1

    # Pass 0: Exact Smooth Oracle (`L00..24`, `L25..39=0`), saving `h_ref_40` AND per-layer MoE highway kicks `y_ora_25`!
    h_ref_40: List[torch.Tensor] = []
    y_ora_25: List[torch.Tensor] = []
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
            if L >= 25:
                co = torch.zeros_like(mf)
            else:
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                co = eval_chunks_mode(chunks_L, mf.float(), layer.mlp.gate.weight.float().to(dev), "soft", T_50_65[L], 1.28, sc_50_65[L]).to(engine.dtype)
                y_ora_25.append(((co.view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)).cpu())
                del chunks_L
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            h_ref_40.append(hp[:18].cpu())
        del hp

    @torch.no_grad()
    def eval_variant(
        active_layers: Set[int],
        scale_boost: float = 1.0,
        gate_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        fold_blocks: Optional[Dict[int, List[int]]] = None,  # checkpoint L -> list of block layers whose exact highway kicks are folded onto L!
    ) -> Dict[str, Any]:
        pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
        hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
        traj: Dict[str, str] = {}
        for L in range(R):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(hp)
            ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            if fold_blocks is not None:
                hp = hm + (sh_o.view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
                if L in fold_blocks:
                    for bL in fold_blocks[L]:
                        hp = hp + y_ora_25[bL].to(dev)
            else:
                if L in active_layers:
                    chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                    rw_f = layer.mlp.gate.weight.float().to(dev)
                    if gate_fn is None:
                        co = eval_chunks_mode(chunks_L, mf.float(), rw_f, "soft", T_50_65[L], 1.28, sc_50_65[L] * scale_boost).to(engine.dtype)
                    else:
                        co = eval_chunks_custom_gate(chunks_L, mf.float(), rw_f, T_50_65[L], sc_50_65[L] * scale_boost, gate_fn).to(engine.dtype)
                    del chunks_L
                else:
                    co = torch.zeros_like(mf)
                hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            if L in (6, 14, 24, 39):
                hr = h_ref_40[L].to(dev)
                c_tot, c_dc, hc_dl, ho_dl = [], [], [], []
                for i in range(18):
                    lp = lp_list[i]
                    c_tot.append(float(F.cosine_similarity(hp[i, : lp + 1].float(), hr[i, : lp + 1].float(), dim=-1).mean().item()))
                    c_dc.append(float(F.cosine_similarity(hp[i, lp].float().unsqueeze(0), hr[i, lp].float().unsqueeze(0), dim=-1).item()))
                    hc_dl.append(hp[i, lp].float())
                    ho_dl.append(hr[i, lp].float())
                dcon = contrastive_cos(torch.stack(hc_dl, dim=0), torch.stack(ho_dl, dim=0))
                traj[f"L{L:02d}"] = f"{sum(c_tot)/18:.2f}(dc={sum(c_dc)/18:.2f},con={dcon:.2f})"
        lg = F.linear(engine.final_mixer(hp), engine.lm_head_weight).float()
        lg_dec = torch.stack([lg[i, lp_list[i]] for i in range(Bp)], dim=0).cpu()
        sm = score_variant_logits(lg_dec, probes, tok)["summary"]
        ov, tr = sm["overall_reasoning"], sm["trivia_trap"]
        return {"ch": round(100 * ov["choice_acc"], 1), "t1": round(100 * ov["top1_acc"], 1), "p": round(ov["mean_prob"], 3), "m": round(ov["mean_margin"], 2), "triv": round(100 * tr["top1_acc"], 1), "traj": traj}

    # =========================================================================
    # PART 1: NON-STACKING DEPTH COLLAPSE (`N = 25 -> 6..10` HOPS!)
    # =========================================================================
    print("\n=== [PART 1: 10,000x NON-STACKING DEPTH COLLAPSE (`N = 25 -> 6..10` FULL-ATTN HOPS!)] ===", flush=True)
    p1_res: Dict[str, Any] = {}
    hop_specs = [
        ("N6_PreAttn_1x", {2, 6, 10, 14, 18, 22}, 1.0, None),
        ("N6_PreAttn_1p8x", {2, 6, 10, 14, 18, 22}, 1.8, None),
        ("N7_L00_Plus_6PreAttn_1x", {0, 2, 6, 10, 14, 18, 22}, 1.0, None),
        ("N8_Early3_Plus_5Attn_1x", {0, 1, 2, 6, 10, 14, 18, 22}, 1.0, None),
        ("N10_CoreBands_L00_03_10_14_22", {0, 1, 2, 3, 10, 11, 12, 13, 14, 22}, 1.0, None),
        ("N7_Folded4LBlockKicks_Oracle", set(), 1.0, {2: [0, 1, 2], 6: [3, 4, 5, 6], 10: [7, 8, 9, 10], 14: [11, 12, 13, 14], 18: [15, 16, 17, 18], 22: [19, 20, 21, 22], 24: [23, 24]}),
        ("N9_Early3Exact_FoldRest5Hops", set(), 1.0, {0: [0], 1: [1], 2: [2], 6: [3, 4, 5, 6], 10: [7, 8, 9, 10], 14: [11, 12, 13, 14], 18: [15, 16, 17, 18], 22: [19, 20, 21, 22, 23, 24]}),
    ]
    for nm, act_s, sb, fb in hop_specs:
        r = eval_variant(act_s, scale_boost=sb, fold_blocks=fb)
        p1_res[nm] = r
        print(f"  [{nm:<32}] ch={r['ch']:4.1f}% t1={r['t1']:4.1f}% p={r['p']:.3f} m={r['m']:+5.2f} TRIV={r['triv']:4.1f}% | L06={r['traj']['L06']} L14={r['traj']['L14']} L24={r['traj']['L24']} L39={r['traj']['L39']}", flush=True)

    # =========================================================================
    # PART 2: ROUTED DEGREE-2 BILINEAR / POLYNOMIAL ORACLE (EMPTY 2×2 CORNER!)
    # =========================================================================
    print("\n=== [PART 2: ROUTED DEGREE-2 BILINEAR & SMOOTH POLYNOMIAL ORACLE (ALL 256 EXPERTS, L00..24!)] ===", flush=True)
    c1 = fit_poly_to_capped_silu(1)
    c2 = fit_poly_to_capped_silu(2)
    print(f"  [Poly Fits to capped_silu(1.28)] Poly1={c1} | Poly2={c2}", flush=True)
    all25 = set(range(25))
    p2_res: Dict[str, Any] = {}
    deg2_specs = [
        ("Deg2_PureBilinear_0p5g", lambda g: 0.5 * g),
        ("Deg2_Poly1_a0_plus_a1g", lambda g: c1[0] + c1[1] * g),
        ("Deg2_Poly2_a0_a1g_a2g2", lambda g: c2[0] + c2[1] * g + c2[2] * g * g),
        ("Deg2_SmoothOdd_Tanh0p5g", lambda g: 1.28 * torch.tanh(0.5 * g / 1.28)),
    ]
    for nm, gfn in deg2_specs:
        r = eval_variant(all25, scale_boost=1.0, gate_fn=gfn)
        p2_res[nm] = r
        print(f"  [{nm:<26}] ch={r['ch']:4.1f}% t1={r['t1']:4.1f}% p={r['p']:.3f} m={r['m']:+5.2f} TRIV={r['triv']:4.1f}% | L06={r['traj']['L06']} L14={r['traj']['L14']} L24={r['traj']['L24']} L39={r['traj']['L39']}", flush=True)

    # =========================================================================
    # PART 3: CROSS-LAYER DEPTH-SHARING GEOMETRY (SHARED 1.25B BANK FEASIBILITY!)
    # =========================================================================
    print("\n=== [PART 3: CROSS-LAYER DEPTH-SHARING GEOMETRY (SUBSPACE OVERLAP ACROSS L00..24!)] ===", flush=True)
    mask18 = (am_p[:18].cpu() > 0)
    # Extract top-64 left/right singular bases of each layer's highway MoE kick `y_ora_25[L]` (on real reasoning states):
    bases_64 = []
    per_layer_eff = []
    Y_concat_list = []
    for L in range(25):
        YL = y_ora_25[L][:18][mask18].float().view(-1, HC, D).mean(dim=1)  # [N_tok, D]
        YL_c = YL - YL.mean(dim=0, keepdim=True)
        _, S, Vh = torch.linalg.svd(YL_c.to(dev), full_matrices=False)
        en = S ** 2
        p_en = en / en.sum().clamp_min(1e-12)
        per_layer_eff.append(round(float(torch.exp(-(p_en * p_en.clamp_min(1e-12).log()).sum()).item()), 1))
        bases_64.append(Vh[:64].cpu())
        # Normalize each layer's RMS to 1 before concatenating to measure GLOBAL effective rank across ALL 25 layers!
        Y_concat_list.append((YL_c / YL_c.norm().clamp_min(1e-6))[::4].cpu())
    Y_all = torch.cat(Y_concat_list, dim=0).to(dev)  # [~25*N/4, D]
    S_all = torch.linalg.svdvals(Y_all)
    en_all = S_all ** 2
    p_all = en_all / en_all.sum().clamp_min(1e-12)
    global_eff = round(float(torch.exp(-(p_all * p_all.clamp_min(1e-12).log()).sum()).item()), 1)
    # Adjacent-layer top-64 subspace overlap `||U_L^T U_{L+1}||_F^2 / 64`:
    adj_ov = [round(float((bases_64[L] @ bases_64[L + 1].T).pow(2).sum().item() / 64.0), 3) for L in range(24)]
    far_ov = round(float((bases_64[2] @ bases_64[20].T).pow(2).sum().item() / 64.0), 3)
    p3_res = {
        "per_layer_eff_rank_mean": round(sum(per_layer_eff) / len(per_layer_eff), 1),
        "global_25L_pooled_eff_rank": global_eff,
        "adj_top64_subspace_overlap_mean": round(sum(adj_ov) / len(adj_ov), 3),
        "adj_top64_subspace_overlap_sample": {f"L{L:02d}_L{L+1:02d}": adj_ov[L] for L in (0, 2, 6, 10, 14, 18, 22)},
        "far_L02_vs_L20_top64_overlap": far_ov,
        "random_baseline_64_in_2048": round(64.0 / 2048.0, 3),
    }
    print(f"  [Depth-Sharing X-Ray] per_layer_eff={p3_res['per_layer_eff_rank_mean']} | GLOBAL_25L_pooled_eff={global_eff} (random=3.1%, adj_top64_overlap={p3_res['adj_top64_subspace_overlap_mean']}, L02_vs_L20={far_ov})", flush=True)
    print(f"    sample adj overlaps: {p3_res['adj_top64_subspace_overlap_sample']}", flush=True)

    out = {"phase": "zt_iter73b_10000x_nonstacking_6hop_and_routed_deg2_oracle_xray", "elapsed_min": round((time.time() - t0) / 60.0, 2), "p1_nonstacking_hops": p1_res, "p2_routed_deg2": p2_res, "p3_depth_sharing": p3_res}
    _atomic_json_save(out, out_dir / "zt_iter73b_10000x_nonstacking_6hop_and_routed_deg2_oracle_xray.json")
    print(f"\n[DONE] ZT-Iter 73B complete in {(time.time() - t0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
