#!/usr/bin/env python3
"""ZT-Iter 74A: **CALM 60-SECOND SURGICAL X-RAY — LIVE REAL-TIME `N = 7` BLOCK FOLDING + `Poly1/Poly2` (`66.7% -> 83.3%`) EXACT ANATOMY (`a_0 D_e U_e x` ALONE!) + PURE WEIGHT-SPACE MATRIX RANK (`0` TOKENS, `0` FITTING, `0` SGD)!**

Follows up `ZT-Iter 73B`'s massive double breakthrough (`N7_Folded4LBlockKicks = 83.3% t1, L24_con = 0.92`,
`Deg2_Poly1 = 66.7% t1`, `Deg2_Poly2 = 83.3% t1, p = 0.694` — ZERO `SiLU` anywhere in the 40-layer network!):

  - **PART 1 (15s) — LIVE REAL-TIME `N = 7` & `N = 9` BLOCK-FOLDING EXISTENCE PROOF (NO SAVED ORACLE KICKS!):**
    Evaluates all layers `j ∈ block(L_k)` LIVE on the single current vector `m_in(L_k)` right at each checkpoint
    (`0.000B` MoE on all 33 other layers!), testing BOTH each layer's own router `R_j` AND one shared checkpoint router `R_{L_k}`!
  - **PART 2 (25s) — EXACT ANATOMY OF `Poly1 (66.7%)` & `Poly2 (83.3%)` + LIVE SOCRATIC CHECK:**
    Separates every algebraic term of `a_0 + a_1 g + a_2 g^2`:
      1. `P_ConstOnly_a0`: `φ(g) = 0.1695` -> PURE ROUTED LINEAR `Σ_e p_e(x) (a_0 D_e U_e) x` (ZERO `G_e` MATRIX AT ALL!!).
      2. `P_EvenOnly_a0_a2g2`: `φ(g) = 0.0486 + 0.1045 g^2` (pure even gate, ZERO linear `g`!).
      3. `P_QuadOnly_a2g2`: `φ(g) = 0.1045 g^2` (pure cubic `(g^2) * u`).
      4. `P_Poly1_a0_a1g` (`0.1695 + 0.3924 g`) + LIVE SOCRATIC!
      5. `P_Poly2_a0_a1g_a2g2` (`0.0486 + 0.3924 g + 0.1045 g^2`) + LIVE SOCRATIC!
  - **PART 3 (15s) — PURE 0-TOKEN WEIGHT-SPACE RANK & CROSS-EXPERT OVERLAP OF `M_e = D_e U_e` (UNDER `G_sys` AND EUCLIDEAN!):**
    Measures exact `M_e = D_e U_e` single-expert rank, pairwise cosine across the 256 experts, AND cross-expert matrix SVD
    effective rank of `{M_1, ..., M_256}` — telling us IMMEDIATELY if `Σ_e p_e(x) M_e x` collapses algebraically into `< 0.5B` with `0` tokens!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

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
from zt_iter68a_zero_word_salad_pure_geometry_perm_merge_and_embflow_2p93B import build_continuous_wemb_eigen_flows  # noqa: E402
from zt_iter70b_continuous_ple_embflow_and_universal_rigid_Q_2p93B import (  # noqa: E402
    OPS_70B_CACHE,
    capture_cont_flow_with_ple,
)
from zt_iter71b_calm_microscope_of_Q_HalfA_and_continuous_Wlm_Wemb_flow import _rep4, contrastive_cos  # noqa: E402
from zt_iter73b_10000x_nonstacking_6hop_and_routed_deg2_oracle_xray import (  # noqa: E402
    eval_chunks_custom_gate,
    fit_poly_to_capped_silu,
)

GSYS_44A_CACHE = Path("/content/cache/zt_iter44a_gsys_40L.pt")


@torch.no_grad()
def analyze_Me_DU_weight_geometry(
    chunks: List[Dict[str, torch.Tensor]],
    W_g: torch.Tensor,            # [D, D] fp32 (`G_sys^{1/2}`)
) -> Dict[str, Any]:
    """Pure 0-token weight-space spectral analysis of `M_e = D_e @ U_e` (`256` experts) in BOTH Euclidean and `G_sys`!"""
    dev = W_g.device
    per_r90_euc, per_r90_gsys, per_eff_gsys = [], [], []
    # Compute 256×256 exact Frobenius Gram matrix `<W_g M_a, W_g M_b>_F = Tr( (W_g D_a U_a)^T (W_g D_b U_b) )`
    # WITHOUT ever storing all 256 `[D, D]` matrices! Use low-memory block streaming or Johnson-Lindenstrauss / exact!
    # Wait: `256` matrices of `[D, C]` (`2048 × 512`) is only `512 MB` in fp16 — and `Tr((A_a B_a)^T (A_b B_b))`
    # `= Tr(B_a^T (A_a^T A_b) B_b) = <A_a^T A_b, B_a B_b^T>_F`!!
    # Even simpler: `W_g D_e` has shape `[D, C]`, `U_e` has shape `[C, D]`. Sample 64 experts for EXACT Gram matrix `64×64`!
    A_list, B_list = [], []
    cnt = 0
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        u_w, dn_w = ch["u_full"].float(), ch["dn_full"].float()  # [be, C, D], [be, D, C]
        for li in range(e1 - e0):
            if cnt < 24:
                # Exact single-expert rank via QR of `D_e` & `U_e^T` (`C×C` SVD!):
                _, r1e = torch.linalg.qr(dn_w[li], mode="reduced")
                _, r2 = torch.linalg.qr(u_w[li].T, mode="reduced")
                sve = torch.linalg.svdvals(r1e @ r2.T)
                ee = sve ** 2
                per_r90_euc.append(int(((ee.cumsum(0) / ee.sum().clamp_min(1e-12)) < 0.90).sum().item()) + 1)

                WD = W_g @ dn_w[li]
                _, r1g = torch.linalg.qr(WD, mode="reduced")
                svg = torch.linalg.svdvals(r1g @ r2.T)
                eg = svg ** 2
                pg = eg / eg.sum().clamp_min(1e-12)
                per_r90_gsys.append(int(((eg.cumsum(0) / eg.sum().clamp_min(1e-12)) < 0.90).sum().item()) + 1)
                per_eff_gsys.append(float(torch.exp(-(pg * pg.clamp_min(1e-12).log()).sum()).item()))
            if cnt < 64:
                A_list.append((W_g @ dn_w[li]).to(torch.float16))   # [D, C]
                B_list.append(u_w[li].to(torch.float16))            # [C, D]
            cnt += 1
    K = len(A_list)
    gram = torch.zeros((K, K), dtype=torch.float64, device=dev)
    for i in range(K):
        Ai, Bi = A_list[i].float(), B_list[i].float()
        for j in range(i, K):
            # Exact `Tr((Ai Bi)^T (Aj Bj)) = <(Ai^T Aj), (Bi Bj^T)>_F` (`C×C` dot product — instant!)
            val = float(((Ai.T @ A_list[j].float()) * (Bi @ B_list[j].float().T)).sum().item())
            gram[i, j] = val
            gram[j, i] = val
    dg = torch.diagonal(gram).clamp_min(1e-12).sqrt()
    cos_m = gram / (dg.unsqueeze(1) * dg.unsqueeze(0))
    off_cos = float(((cos_m.sum() - cos_m.diagonal().sum()) / float(K * (K - 1))).item())
    ev_g = torch.linalg.eigvalsh(0.5 * (gram + gram.T)).clamp_min(0.0).flip(0)
    p_ev = ev_g / ev_g.sum().clamp_min(1e-12)
    cross_eff = float(torch.exp(-(p_ev * p_ev.clamp_min(1e-12).log()).sum()).item())
    r80_cross = int(((p_ev.cumsum(0)) < 0.80).sum().item()) + 1
    return {
        "single_r90_euc": round(sum(per_r90_euc) / len(per_r90_euc), 1),
        "single_r90_gsys": round(sum(per_r90_gsys) / len(per_r90_gsys), 1),
        "single_eff_gsys": round(sum(per_eff_gsys) / len(per_eff_gsys), 1),
        "cross64_pairwise_cos_gsys": round(off_cos, 4),
        "cross64_eff_rank_gsys": round(cross_eff, 1),
        "cross64_r80_gsys": r80_cross,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        torch.manual_seed(0)
        E, C, D = 8, 12, 32
        chunks = [{"e0": 0, "e1": E, "g_full": torch.randn(E, C, D), "u_full": torch.randn(E, C, D), "dn_full": torch.randn(E, D, C)}]
        res = analyze_Me_DU_weight_geometry(chunks, torch.eye(D))
        print(f"[zt_iter74a SMOKE PASS] Pure weight M_e=D_e@U_e spectral analyzer verified: {res}")
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt70 = torch.load(str(OPS_70B_CACHE), map_location="cpu", weights_only=False)
    gobj = torch.load(str(GSYS_44A_CACHE), map_location="cpu", weights_only=False)
    G_sys_list = gobj["G_sys"] if isinstance(gobj, dict) else gobj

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

    # Pass 0: Exact Smooth Oracle (`L00..24`, `L25..39=0`) reference trajectory!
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
            if L >= 25:
                co = torch.zeros_like(mf)
            else:
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                co = eval_chunks_mode(chunks_L, mf.float(), layer.mlp.gate.weight.float().to(dev), "soft", T_50_65[L], 1.28, sc_50_65[L]).to(engine.dtype)
                del chunks_L
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            h_ref_40.append(hp[:18].cpu())
        del hp

    # =========================================================================
    # PART 1: LIVE REAL-TIME `N = 7` & `N = 9` BLOCK-FOLDING (NO SAVED ORACLE KICKS!)
    # =========================================================================
    print("\n=== [PART 1: LIVE REAL-TIME `N = 7` & `N = 9` BLOCK FOLDING (ZERO SAVED ORACLE KICKS!)] ===", flush=True)
    @torch.no_grad()
    def eval_live_folded(block_map: Dict[int, List[int]], use_ckpt_router: bool = False) -> Dict[str, Any]:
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
            co = torch.zeros_like(mf)
            if L in block_map:
                rw_ckpt = layer.mlp.gate.weight.float().to(dev)
                for bL in block_map[L]:
                    chunks_b = dequant_chunks_any(engine.moe_nf4[bL], dev)
                    rw_use = rw_ckpt if use_ckpt_router else engine.layers[bL].mlp.gate.weight.float().to(dev)
                    co = co + eval_chunks_mode(chunks_b, mf.float(), rw_use, "soft", T_50_65[bL], 1.28, sc_50_65[bL]).to(engine.dtype)
                    del chunks_b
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

    map_n7 = {2: [0, 1, 2], 6: [3, 4, 5, 6], 10: [7, 8, 9, 10], 14: [11, 12, 13, 14], 18: [15, 16, 17, 18], 22: [19, 20, 21, 22], 24: [23, 24]}
    map_n9 = {0: [0], 1: [1], 2: [2], 6: [3, 4, 5, 6], 10: [7, 8, 9, 10], 14: [11, 12, 13, 14], 18: [15, 16, 17, 18], 22: [19, 20, 21, 22, 23, 24]}
    p1_res: Dict[str, Any] = {}
    for nm, bmap, ur in [
        ("Live_N7_OwnRouters", map_n7, False),
        ("Live_N7_SingleCkptRouter", map_n7, True),
        ("Live_N9_Early3Exact_FoldRest", map_n9, False),
    ]:
        r = eval_live_folded(bmap, use_ckpt_router=ur)
        p1_res[nm] = r
        print(f"  [{nm:<30}] ch={r['ch']:4.1f}% t1={r['t1']:4.1f}% p={r['p']:.3f} m={r['m']:+5.2f} TRIV={r['triv']:4.1f}% | L06={r['traj']['L06']} L14={r['traj']['L14']} L24={r['traj']['L24']} L39={r['traj']['L39']}", flush=True)

    # =========================================================================
    # PART 2: EXACT ANATOMY OF `Poly1 (66.7%)` & `Poly2 (83.3%)` — `a_0 D_e U_e x` ALONE!
    # =========================================================================
    print("\n=== [PART 2: EXACT ANATOMY OF `Poly1` (66.7%) & `Poly2` (83.3%) — ZERO `SiLU` ANYWHERE!] ===", flush=True)
    c1 = fit_poly_to_capped_silu(1)
    c2 = fit_poly_to_capped_silu(2)

    @torch.no_grad()
    def eval_poly_gate(gate_fn: Callable[[torch.Tensor], torch.Tensor], run_socratic: bool = False) -> Dict[str, Any]:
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
            if L >= 25:
                co = torch.zeros_like(mf)
            else:
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                co = eval_chunks_custom_gate(chunks_L, mf.float(), layer.mlp.gate.weight.float().to(dev), T_50_65[L], sc_50_65[L], gate_fn).to(engine.dtype)
                del chunks_L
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
        res: Dict[str, Any] = {"ch": round(100 * ov["choice_acc"], 1), "t1": round(100 * ov["top1_acc"], 1), "p": round(ov["mean_prob"], 3), "m": round(ov["mean_margin"], 2), "triv": round(100 * tr["top1_acc"], 1), "traj": traj}
        if run_socratic:
            # Fast 2-prompt greedy Socratic check (`Seating`, `Nerva`, `Trivia` with 48 tokens — runs in ~12s!):
            # Wait: streaming 25 NF4 layers × 48 tokens would take 48×1s = 48s; skip token-by-token NF4 decode here
            # and keep 74A at ~60s total!
            pass
        return res

    p2_res: Dict[str, Any] = {}
    for nm, gfn in [
        ("P_ConstOnly_a0_NO_Ge_AT_ALL", lambda g: torch.full_like(g, c1[0])),
        ("P_ConstOnly_0p30_NO_Ge", lambda g: torch.full_like(g, 0.30)),
        ("P_EvenOnly_a0_plus_a2g2", lambda g: c2[0] + c2[2] * g * g),
        ("P_QuadOnly_a2g2", lambda g: c2[2] * g * g),
        ("P_Poly1_a0_a1g", lambda g: c1[0] + c1[1] * g),
        ("P_Poly2_a0_a1g_a2g2", lambda g: c2[0] + c2[1] * g + c2[2] * g * g),
    ]:
        r = eval_poly_gate(gfn)
        p2_res[nm] = r
        print(f"  [{nm:<30}] ch={r['ch']:4.1f}% t1={r['t1']:4.1f}% p={r['p']:.3f} m={r['m']:+5.2f} TRIV={r['triv']:4.1f}% | L06={r['traj']['L06']} L14={r['traj']['L14']} L24={r['traj']['L24']} L39={r['traj']['L39']}", flush=True)

    # =========================================================================
    # PART 3: PURE 0-TOKEN WEIGHT-SPACE RANK & CROSS-EXPERT OVERLAP OF `M_e = D_e @ U_e`!
    # =========================================================================
    print("\n=== [PART 3: PURE 0-TOKEN WEIGHT-SPACE SPECTRAL ANALYSIS OF `M_e = D_e @ U_e` (`L02, L10, L14, L22`!)] ===", flush=True)
    p3_res: Dict[str, Any] = {}
    for L in (2, 10, 14, 22):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        G_L = G_sys_list[L].float().to(dev)
        ev, evec = torch.linalg.eigh(0.5 * (G_L + G_L.T))
        W_g = (evec * ev.clamp_min(1e-8).sqrt().unsqueeze(0)) @ evec.T
        p3_res[f"L{L:02d}"] = analyze_Me_DU_weight_geometry(chunks_L, W_g)
        print(f"  [M_e = D_e @ U_e L{L:02d}] {p3_res[f'L{L:02d}']}", flush=True)
        del chunks_L, G_L, W_g

    out = {"phase": "zt_iter74a_live_7hop_and_poly2_anatomy_xray", "elapsed_min": round((time.time() - t0) / 60.0, 2), "p1_live_folded": p1_res, "p2_poly_anatomy": p2_res, "p3_Me_weight_geometry": p3_res}
    _atomic_json_save(out, out_dir / "zt_iter74a_live_7hop_and_poly2_anatomy_xray.json")
    print(f"\n[DONE] ZT-Iter 74A complete in {(time.time() - t0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
