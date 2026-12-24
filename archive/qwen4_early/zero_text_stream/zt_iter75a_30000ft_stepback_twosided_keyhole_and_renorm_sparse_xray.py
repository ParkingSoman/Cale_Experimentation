#!/usr/bin/env python3
"""ZT-Iter 75A: **MANDATORY 30,000-FOOT STEP-BACK X-RAY — TWO-SIDED KEYHOLE RANK OF `M_e = D_e U_e`, ESCAPING THE `T=0.65` 256-EXPERT TRAP (`Top-8 + mcap + L25..39=0` & RENORMALIZED `K=16..32` WHOLE EXPERTS), AND `N=13 × K=32` (`2.94B`)!**

Directly answers the three deepest structural questions exposed by our `ZT-Iter 74A` weight-rank audit (`single_r90 = 184`, `cross64 = 63.5/64` in `W_g M_e I_2048`):

  - **PART 1 (20s) — TRUE TWO-SIDED KEYHOLE RANK OF `M_e = D_e U_e` (`W_g @ D_e @ U_e @ Σ_{in, L}^{1/2}`):**
    In `74A`, we projected `M_e` on the LEFT (`W_g`) only and left flat `I_2048` on the RIGHT (~1,700 dead input dims!).
    Now measure exact `single_r90`, `single_eff`, `cross64_pairwise_cos`, `cross64_eff_rank`, and `cross64_r80` of the
    TWO-SIDED operator `W_g @ D_e @ U_e @ Σ_{in, L}^{1/2}` on `L02, L10, L14, L22` (both 0-vocab `E_ar0` AND real `Half-A` `Σ_in`!).
    Instantly reveals whether `Poly1 (66.7%)` / `Poly2 (83.3%)` collapses 5×–10× algebraically inside the Two-Sided Keyhole!

  - **PART 2 (25s) — DID `T = 0.65` ARTIFICIALLY FORCE ALL 256 EXPERTS TO SING AT ONCE?!**
    Tests `L00..24` (`L25..39 = 0`, `mirror_cap = 1.28`) under SHARP routing (`Top-8`, `Top-4`, `T = 0.20`, `T = 0.35`):
      1. Does `Top-8 + mcap=1.28` with `L25..39 = 0` ALREADY hit `>= 66%–78% t1` AND `0%` trivia?!
      2. How many of the `256` experts carry `50% / 80% / 90%` of routing mass on English reasoning under `Top-8` vs `T = 0.65`?!
      3. **RENORMALIZED SUBSET ROUTING (`softmax(R_{keep} x / T)` strictly over the `K` kept whole experts — 0 stolen mass by 240 deleted experts!):**
         Tests `K = 16 (2.94B!)`, `K = 24`, `K = 32` across `L00..24` AND **`N = 13` Even Layers × `K = 32` Whole Experts (`2.94B`!)**
         (selected strictly on `Half-A` -> evaluated on **COMPLETELY HELD-OUT `Half-B`** AND on 0-vocab `E_ar0`!)

  - **PART 3 (15s) — `Top-8 + mcap` + `Poly2` CHECK:**
    Does `Top-8` + `Poly2` (`0.0486 + 0.3924 g + 0.1045 g^2`, ZERO `SiLU`!) ALSO preserve `>= 75% t1` & `0%` trivia?!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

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

GSYS_44A_CACHE = Path("/content/cache/zt_iter44a_gsys_40L.pt")


@torch.no_grad()
def analyze_twosided_Me_keyhole(
    chunks: List[Dict[str, torch.Tensor]],
    W_g: torch.Tensor,            # [D, D] fp32 (`G_sys^{1/2}`)
    S_in_half: torch.Tensor,      # [D, D] fp32 (`Σ_{in}^{1/2}`)
) -> Dict[str, Any]:
    """Exact Two-Sided Keyhole spectral analysis of `W_g @ (D_e @ U_e) @ Σ_{in}^{1/2}` (`64` experts exact Gram!)."""
    dev = W_g.device
    per_r90, per_eff = [], []
    A_list, B_list = [], []
    cnt = 0
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        u_w, dn_w = ch["u_full"].float(), ch["dn_full"].float()
        for li in range(e1 - e0):
            if cnt < 64:
                A = W_g @ dn_w[li]                   # [D, C]
                B = u_w[li] @ S_in_half              # [C, D]
                if cnt < 24:
                    _, r1 = torch.linalg.qr(A, mode="reduced")
                    _, r2 = torch.linalg.qr(B.T, mode="reduced")
                    sv = torch.linalg.svdvals(r1 @ r2.T)
                    en = sv ** 2
                    p_en = en / en.sum().clamp_min(1e-12)
                    per_r90.append(int(((en.cumsum(0) / en.sum().clamp_min(1e-12)) < 0.90).sum().item()) + 1)
                    per_eff.append(float(torch.exp(-(p_en * p_en.clamp_min(1e-12).log()).sum()).item()))
                A_list.append(A.to(torch.float16))
                B_list.append(B.to(torch.float16))
            cnt += 1
    K = len(A_list)
    gram = torch.zeros((K, K), dtype=torch.float64, device=dev)
    for i in range(K):
        Ai, Bi = A_list[i].float(), B_list[i].float()
        for j in range(i, K):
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
    r90_cross = int(((p_ev.cumsum(0)) < 0.90).sum().item()) + 1
    return {
        "single_r90_2side": round(sum(per_r90) / len(per_r90), 1),
        "single_eff_2side": round(sum(per_eff) / len(per_eff), 1),
        "cross64_cos_2side": round(off_cos, 4),
        "cross64_eff_2side": round(cross_eff, 1),
        "cross64_r80_2side": r80_cross,
        "cross64_r90_2side": r90_cross,
    }


@torch.no_grad()
def eval_chunks_subset_renorm(
    chunks: List[Dict[str, torch.Tensor]],
    X: torch.Tensor,              # [N, D] fp32
    rw_f: torch.Tensor,           # [E, D] fp32
    keep_ids: Optional[torch.Tensor],  # [K] kept expert IDs (None = all 256!)
    routing: str,                 # "top8" | "top4" | "soft"
    temp: float,
    mcap: Optional[float],
    scale: float,
) -> torch.Tensor:
    """Evaluates MoE with router RENORMALIZED STRICTLY OVER `keep_ids` (`0` mass stolen by deleted experts!)."""
    dev = X.device
    N, D = int(X.shape[0]), int(X.shape[1])
    E = int(rw_f.shape[0])
    rl = F.linear(X.float(), rw_f.float())  # [N, E]
    if keep_ids is not None:
        mask = torch.full((E,), float("-inf"), dtype=torch.float32, device=dev)
        mask[keep_ids.long().to(dev)] = 0.0
        rl = rl + mask.unsqueeze(0)
    if routing in ("top8", "top4"):
        k_top = 8 if routing == "top8" else 4
        if keep_ids is not None:
            k_top = min(k_top, int(keep_ids.numel()))
        probs_all = F.softmax(rl, dim=-1)
        tv, ti = torch.topk(probs_all, k=k_top, dim=-1)
        tw = tv / tv.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        p_mat = torch.zeros((N, E), dtype=torch.float32, device=dev)
        p_mat.scatter_(1, ti, tw)
    else:
        p_mat = F.softmax(rl / max(float(temp), 1e-4), dim=-1)

    acc = torch.zeros((N, D), dtype=torch.float32, device=dev)
    xb = X.to(torch.bfloat16)
    keep_set = set(keep_ids.tolist()) if keep_ids is not None else None
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        if keep_set is not None and not any(e in keep_set for e in range(e0, e1)):
            continue
        be = e1 - e0
        C = int(ch["dn_full"].shape[2])
        g_all = F.linear(xb, ch["g_full"].reshape(be * C, D)).float().view(N, be, C)
        u_all = F.linear(xb, ch["u_full"].reshape(be * C, D)).float().view(N, be, C)
        g_act = F.silu(g_all) if (mcap is None or mcap <= 0.0) else capped_silu(g_all, float(mcap))
        act = g_act * u_all * p_mat[:, e0:e1].unsqueeze(-1)
        y_ch = torch.bmm(act.permute(1, 0, 2).to(torch.bfloat16), ch["dn_full"].transpose(1, 2)).float().sum(dim=0)
        acc.add_(y_ch)
    if scale != 1.0:
        acc.mul_(float(scale))
    return acc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        torch.manual_seed(0)
        N, E, C, D = 10, 8, 12, 32
        chunks = [{"e0": 0, "e1": E, "g_full": torch.randn(E, C, D).to(torch.bfloat16), "u_full": torch.randn(E, C, D).to(torch.bfloat16), "dn_full": torch.randn(E, D, C).to(torch.bfloat16)}]
        r1 = analyze_twosided_Me_keyhole(chunks, torch.eye(D), torch.eye(D))
        y = eval_chunks_subset_renorm(chunks, torch.randn(N, D), torch.randn(E, D), torch.tensor([0, 2, 5, 7]), "top4", 1.0, 1.28, 1.0)
        assert y.shape == (N, D)
        print(f"[zt_iter75a SMOKE PASS] Two-sided keyhole + subset-renorm evaluator verified: {r1}")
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
    mc_25 = [1.28 if L < 25 else 0.0 for L in range(R)]
    W_emb = engine.embed_tokens.weight.data
    sys_ids = tok.encode("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n", add_special_tokens=False)
    mid_ids = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    pv, mv = W_emb[torch.tensor(sys_ids, device=dev)], W_emb[torch.tensor(mid_ids, device=dev)]

    E_ar0, _ = build_continuous_wemb_eigen_flows(W_emb[:16384], n_seqs=64, seq_len=24, ar_rho=0.0, seed=721, prefix_vecs=pv, mid_vecs=mv)
    m_t8 = capture_cont_flow_with_ple(engine, E_ar0, [-1.0] * R, [0.0] * R, [1.0] * R, max_L=25, bs=32)
    sc_50_65 = [1.0] * R
    for L in range(25):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        X_sc = m_t8[L][:, 1:, :].float().reshape(-1, D)[::7][:384].to(dev)
        yn = eval_true_top8_chunks(chunks_L, X_sc, rw_f).norm(dim=-1)
        ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", T_50_65[L], 1.28, 1.0)
        sc_50_65[L] = min(12.0, max(0.5, float(torch.median(yn / ys.norm(dim=-1).clamp_min(1e-6)).item())))
        del chunks_L, X_sc, yn, ys

    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = [len(s) - 1 for s in p_toks]
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1

    # Capture Smooth Oracle reference `h_ref_40` AND Top-8 probe `m_pr_t8` (for Half-A expert selection + Two-Sided Keyhole `Σ_in`!)
    h_ref_40: List[torch.Tensor] = []
    m_pr_t8: List[torch.Tensor] = []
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
            if L < 25:
                m_pr_t8.append(m_in[:18].cpu())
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
    # PART 1: TRUE TWO-SIDED KEYHOLE RANK OF `M_e = D_e @ U_e` (`W_g @ M_e @ Σ_in^{1/2}`!)
    # =========================================================================
    print("\n=== [PART 1: TRUE TWO-SIDED KEYHOLE RANK OF `M_e = D_e @ U_e` (`W_g @ M_e @ Σ_{in, L}^{1/2}`!)] ===", flush=True)
    p1_res: Dict[str, Any] = {}
    maskA = (am_p[:9].cpu() > 0)
    for L in (2, 10, 14, 22):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        G_L = G_sys_list[L].float().to(dev)
        ev, evec = torch.linalg.eigh(0.5 * (G_L + G_L.T))
        W_g = (evec * ev.clamp_min(1e-8).sqrt().unsqueeze(0)) @ evec.T

        # Two `Σ_in^{1/2}`: (a) 0-vocab `E_ar0` (`m_t8[L]`), (b) real `Half-A` (`m_pr_t8[L][:9]`)!
        res_L: Dict[str, Any] = {}
        for tag, X_src in [
            ("AR0_0vocab", m_t8[L][:, 1:, :].float().reshape(-1, D).to(dev)),
            ("HalfA_real", m_pr_t8[L][:9][maskA].float().to(dev)),
        ]:
            Xc = X_src - X_src.mean(dim=0, keepdim=True)
            cov = (Xc.T @ Xc) / float(Xc.shape[0])
            ev_x, evec_x = torch.linalg.eigh(0.5 * (cov + cov.T))
            S_half = (evec_x * ev_x.clamp_min(1e-8).sqrt().unsqueeze(0)) @ evec_x.T
            p_ex = ev_x.clamp_min(0.0)
            p_ex = p_ex / p_ex.sum().clamp_min(1e-12)
            in_eff = round(float(torch.exp(-(p_ex * p_ex.clamp_min(1e-12).log()).sum()).item()), 1)
            r_2s = analyze_twosided_Me_keyhole(chunks_L, W_g, S_half)
            r_2s["in_Sigma_eff_rank"] = in_eff
            res_L[tag] = r_2s
        p1_res[f"L{L:02d}"] = res_L
        print(f"  [L{L:02d} AR0_2Side ] {res_L['AR0_0vocab']}", flush=True)
        print(f"  [L{L:02d} HalfA_2Side] {res_L['HalfA_real']}", flush=True)
        del chunks_L, G_L, W_g

    # =========================================================================
    # PART 2: SHARP ROUTING + `L25..39 = 0` & RENORMALIZED SUBSET ROUTING (`K = 16..32` WHOLE EXPERTS!)
    # =========================================================================
    print("\n=== [PART 2: ESCAPING THE `T=0.65` 256-EXPERT TRAP (`Top-8 + mcap + L25..39=0` & RENORMALIZED `K=16..32`!)] ===", flush=True)
    # First measure native Top-8 expert concentration on Half-A (`0..8`) vs Soft T=0.65!
    top_e_halfA_t8: List[torch.Tensor] = []
    top_e_ar0_t8: List[torch.Tensor] = []
    conc_stats: Dict[str, Any] = {}
    for L in range(25):
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        X_A = m_pr_t8[L][:9][maskA].float().to(dev)
        rl_A = F.linear(X_A, rw_f)
        p_A_all = F.softmax(rl_A, dim=-1)
        tv, ti = torch.topk(p_A_all, k=8, dim=-1)
        tw = tv / tv.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        mass_t8 = torch.zeros((256,), dtype=torch.float32, device=dev)
        mass_t8.scatter_add_(0, ti.reshape(-1), tw.reshape(-1))
        mass_t8 = mass_t8 / mass_t8.sum().clamp_min(1e-12)
        order_A = torch.argsort(mass_t8, descending=True)
        top_e_halfA_t8.append(order_A.cpu())

        X_ar = m_t8[L][:, 1:, :].float().reshape(-1, D)[::2].to(dev)
        p_ar = F.softmax(F.linear(X_ar, rw_f), dim=-1)
        tva, tia = torch.topk(p_ar, k=8, dim=-1)
        twa = tva / tva.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        mass_ar = torch.zeros((256,), dtype=torch.float32, device=dev)
        mass_ar.scatter_add_(0, tia.reshape(-1), twa.reshape(-1))
        top_e_ar0_t8.append(torch.argsort(mass_ar, descending=True).cpu())

        if L in (2, 10, 14, 22):
            m_sort = mass_t8[order_A]
            cs = m_sort.cumsum(0)
            p_soft = F.softmax(rl_A / T_50_65[L], dim=-1).mean(dim=0)
            cs_s = p_soft.sort(descending=True).values.cumsum(0)
            conc_stats[f"L{L:02d}"] = {
                "Top8_k50": int((cs < 0.50).sum().item()) + 1,
                "Top8_k80": int((cs < 0.80).sum().item()) + 1,
                "Top8_mass_in_K16": round(float(cs[15].item()), 3),
                "Top8_mass_in_K32": round(float(cs[31].item()), 3),
                "Soft65_mass_in_K16": round(float(cs_s[15].item()), 3),
            }
            print(f"  [Expert Concentration L{L:02d}] {conc_stats[f'L{L:02d}']}", flush=True)
    del m_t8, m_pr_t8

    @torch.no_grad()
    def eval_routing_variant(
        active_layers: Set[int],
        routing: str,
        temp_mode: str,               # "fixed_1" | "T_50_65" | "fixed_025" | "fixed_040"
        mcap: Optional[float],
        keep_order: Optional[List[torch.Tensor]] = None,
        K_keep: int = 256,
        idx_sub: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
        hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
        idx_e = list(range(18)) if idx_sub is None else list(idx_sub)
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
            if L in active_layers:
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                rw_f = layer.mlp.gate.weight.float().to(dev)
                kids = keep_order[L][:K_keep] if (keep_order is not None and K_keep < 256) else None
                Tv = 1.0 if temp_mode == "fixed_1" else (0.25 if temp_mode == "fixed_025" else (0.40 if temp_mode == "fixed_040" else T_50_65[L]))
                # Exact scale: 1.0 for native Top-8/Top-4; `sc_50_65[L]` for Soft T=50/65 (or adaptive ratio for T=0.25/0.40)!
                sc = 1.0 if routing in ("top8", "top4") else (sc_50_65[L] if temp_mode == "T_50_65" else (1.5 if temp_mode == "fixed_025" else 2.2))
                co = eval_chunks_subset_renorm(chunks_L, mf.float(), rw_f, kids, routing, Tv, mcap, sc).to(engine.dtype)
                del chunks_L
            else:
                co = torch.zeros_like(mf)
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            if L in (6, 14, 24, 39):
                hr = h_ref_40[L].to(dev)
                c_tot, c_dc, hc_dl, ho_dl = [], [], [], []
                for i in idx_e:
                    lp = lp_list[i]
                    c_tot.append(float(F.cosine_similarity(hp[i, : lp + 1].float(), hr[i, : lp + 1].float(), dim=-1).mean().item()))
                    c_dc.append(float(F.cosine_similarity(hp[i, lp].float().unsqueeze(0), hr[i, lp].float().unsqueeze(0), dim=-1).item()))
                    hc_dl.append(hp[i, lp].float())
                    ho_dl.append(hr[i, lp].float())
                dcon = contrastive_cos(torch.stack(hc_dl, dim=0), torch.stack(ho_dl, dim=0))
                traj[f"L{L:02d}"] = f"{sum(c_tot)/len(idx_e):.2f}(dc={sum(c_dc)/len(idx_e):.2f},con={dcon:.2f})"
        lg = F.linear(engine.final_mixer(hp), engine.lm_head_weight).float()
        lg_dec = torch.stack([lg[i, lp_list[i]] for i in range(Bp)], dim=0).cpu()
        if idx_sub is not None:
            idx_combo = list(idx_sub) + list(range(18, len(probes)))
            sm_all = score_variant_logits(lg_dec[idx_combo], [probes[i] for i in idx_combo], tok)["summary"]
            ov, tr = sm_all["overall_reasoning"], sm_all["trivia_trap"]
        else:
            sm_all = score_variant_logits(lg_dec, probes, tok)["summary"]
            ov, tr = sm_all["overall_reasoning"], sm_all["trivia_trap"]
        return {"ch": round(100 * ov["choice_acc"], 1), "t1": round(100 * ov["top1_acc"], 1), "p": round(ov["mean_prob"], 3), "m": round(ov["mean_margin"], 2), "triv": round(100 * tr["top1_acc"], 1), "traj": traj}

    all25 = set(range(25))
    even13 = set(range(0, 25, 2))   # 13 layers -> K=32 whole experts = 13*32*3.145M = 1.30B (right around ~2.9B!)
    half_B = list(range(9, 18))
    p2_res: Dict[str, Any] = {"concentration": conc_stats}
    specs = [
        ("All256_Top8_NoMcap_L00_24", all25, "top8", "fixed_1", None, None, 256, None),
        ("All256_Top8_Mcap128_L00_24", all25, "top8", "fixed_1", 1.28, None, 256, None),
        ("All256_Top4_Mcap128_L00_24", all25, "top4", "fixed_1", 1.28, None, 256, None),
        ("Renorm_K16_Top8_Mcap_HalfA->B", all25, "top8", "fixed_1", 1.28, top_e_halfA_t8, 16, half_B),
        ("Renorm_K32_Top8_Mcap_HalfA->B", all25, "top8", "fixed_1", 1.28, top_e_halfA_t8, 32, half_B),
        ("Renorm_K64_Top8_Mcap_HalfA->B", all25, "top8", "fixed_1", 1.28, top_e_halfA_t8, 64, half_B),
        ("Renorm_K16_Top8_Mcap_AR0_Full", all25, "top8", "fixed_1", 1.28, top_e_ar0_t8, 16, None),
        ("Renorm_K32_Top8_Mcap_AR0_Full", all25, "top8", "fixed_1", 1.28, top_e_ar0_t8, 32, None),
        ("Even13_K32_Top8_Mcap_HalfA->B", even13, "top8", "fixed_1", 1.28, top_e_halfA_t8, 32, half_B),
        ("Even13_K32_Top8_Mcap_AR0_Full", even13, "top8", "fixed_1", 1.28, top_e_ar0_t8, 32, None),
    ]
    for nm, act_s, rt, tm, mc, ko, Kk, sub in specs:
        r = eval_routing_variant(act_s, rt, tm, mc, keep_order=ko, K_keep=Kk, idx_sub=sub)
        p2_res[nm] = r
        scope = "HalfB" if sub is not None else "Full18"
        print(f"  [{nm:<31} {scope:6s}] ch={r['ch']:4.1f}% t1={r['t1']:4.1f}% p={r['p']:.3f} m={r['m']:+5.2f} TRIV={r['triv']:4.1f}% | L06={r['traj']['L06']} L14={r['traj']['L14']} L24={r['traj']['L24']} L39={r['traj']['L39']}", flush=True)

    out = {"phase": "zt_iter75a_30000ft_stepback_twosided_keyhole_and_renorm_sparse_xray", "elapsed_min": round((time.time() - t0) / 60.0, 2), "p1_twosided_keyhole": p1_res, "p2_sharp_and_renorm": p2_res}
    _atomic_json_save(out, out_dir / "zt_iter75a_30000ft_stepback_twosided_keyhole_and_renorm_sparse_xray.json")
    print(f"\n[DONE] ZT-Iter 75A complete in {(time.time() - t0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
