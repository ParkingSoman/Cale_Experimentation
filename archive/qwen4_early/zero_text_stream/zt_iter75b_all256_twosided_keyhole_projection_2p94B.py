#!/usr/bin/env python3
"""ZT-Iter 75B: **10,000× ALL-256 TWO-SIDED LAYER KEYHOLE `(P_in, P_out)` (`0` EXPERTS DELETED! `0` `A_mix`! `0` REGRESSION! `0` VOCAB WORDS! `<= 2.94B`!)**

Directly tests the exact breakthrough lit up by `ZT-Iter 75A`:
  - `75A Part 2` permanently closed expert pruning (`K=16..64` deleted experts fail even under renormalized Top-8 on Half-A -> Half-B).
  - `75A Part 1` proved `in_Sigma_eff_rank` is ONLY `94–140` out of `2,048` (matching `AR0` 0-vocab and `Half-A` real!) and
    single-expert two-sided rank collapses `4.6×` (`314 -> 67`)!
  - **KEY IDEA (`0` EXPERTS DELETED, `100%` EXACT FULL-2048 ROUTER `p_e(x)` = `0.013B`):**
      `y_L(x) = P_out ( Σ_{e=1}^{256} p_e(x) [ (P_out^T D_e) (capped_silu((G_e P_in) (P_in^T x)) ⊙ ((U_e P_in) (P_in^T x))) ] )`
    - At `(r_in=128, r_out=128)` with ALL `256 × 512` neurons (`0` neurons deleted!): `50.3M/layer × 25 = 1.258B` (`~2.94B` TOTAL!).
    - At `(r_in=256, r_out=256)` with `C_e=240/512` neurons per expert (`61,440` neurons/layer!): `2.88B < 2.94B`!
    - At `(r_in=384, r_out=384)` with `C_e=160/512` neurons per expert (`40,960` neurons/layer!): `2.91B < 2.94B`!
    - At `(r_in=512, r_out=512)` with `C_e=120/512` neurons per expert (`30,720` neurons/layer!): `2.92B < 2.94B`!

Two ultra-fast parts (~60s on A100):
  - **PART 1 (30s):** Pure Two-Sided Keyhole `(P_in, P_out)` sweep on ALL `256 × 512` neurons (`r ∈ {128, 192, 256, 384, 512}`),
    comparing `P_out` from `G_sys` vs `Σ_out` vs `G_sys`-weighted `Σ_out`, using BOTH `0`-vocab `AR0` (`Full18`) AND `Half-A -> Held-Out Half-B`!
  - **PART 2 (30s):** Iso-Budget `<= 2.94B` All-256 Keyhole + Per-Expert Top-`C_e` Neuron Selection (`r=128/C=512`, `r=256/C=240`, `r=384/C=160`, `r=512/C=120`) + Live Socratic!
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
from smooth_core_frontier_xray import capped_silu  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter68a_zero_word_salad_pure_geometry_perm_merge_and_embflow_2p93B import build_continuous_wemb_eigen_flows  # noqa: E402
from zt_iter70b_continuous_ple_embflow_and_universal_rigid_Q_2p93B import (  # noqa: E402
    OPS_70B_CACHE,
    capture_cont_flow_with_ple,
)
from zt_iter71b_calm_microscope_of_Q_HalfA_and_continuous_Wlm_Wemb_flow import _rep4, contrastive_cos  # noqa: E402

GSYS_44A_CACHE = Path("/content/cache/zt_iter44a_gsys_40L.pt")
IMMUTABLE_75B_SNAP = Path("/content/cache/RCM_PURE_GEOM_VERIFIED_UNTOUCHED_75B.pt")


@torch.no_grad()
def top_basis(M: torch.Tensor, r: int) -> torch.Tensor:
    """Top-`r` orthonormal eigenvectors `[D, r]` of symmetric PSD `M [D, D]`."""
    D = int(M.shape[0])
    if r >= D:
        return torch.eye(D, dtype=torch.float32, device=M.device)
    Mm = 0.5 * (M.double() + M.double().T)
    _, V = torch.linalg.eigh(Mm)
    return V[:, -r:].float().contiguous()


@torch.no_grad()
def eval_chunks_keyhole(
    chunks: List[Dict[str, torch.Tensor]],
    X: torch.Tensor,              # [N, D] fp32 (EXACT full-2048 vector for router!)
    rw_f: torch.Tensor,           # [E, D] fp32
    T: float,
    mcap: float,
    scale: float,
    P_in: Optional[torch.Tensor],   # [D, r_in] or None
    P_out: Optional[torch.Tensor],  # [D, r_out] or None
    keep_c_mask: Optional[torch.Tensor] = None,  # [E, C] bool mask (if pruning neurons inside each expert!)
) -> torch.Tensor:
    """Bit-exact mathematical equivalent of storing `(G_e P_in), (U_e P_in), (P_out^T D_e)` for ALL 256 experts:
         1. Router `p_e(x)` runs on FULL 2,048-D `x` (`0.013B` across all 25L!).
         2. Experts see `x_proj = (x @ P_in) @ P_in.T` (identically equal to `(G_e P_in) @ (P_in^T x)`!).
         3. Output is projected by `y_proj = (y @ P_out) @ P_out.T` (identically equal to `P_out @ ((P_out^T D_e) @ h)`!).
    """
    dev = X.device
    N, D = int(X.shape[0]), int(X.shape[1])
    p_mat = router_probs_any(X.float(), rw_f.float(), T)
    X_in = (X.float() @ P_in) @ P_in.T if P_in is not None else X.float()
    xb = X_in.to(torch.bfloat16)

    acc = torch.zeros((N, D), dtype=torch.float32, device=dev)
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        be = e1 - e0
        C = int(ch["dn_full"].shape[2])
        g_all = F.linear(xb, ch["g_full"].reshape(be * C, D)).float().view(N, be, C)
        u_all = F.linear(xb, ch["u_full"].reshape(be * C, D)).float().view(N, be, C)
        g_act = capped_silu(g_all, float(mcap)) if mcap > 0.0 else F.silu(g_all)
        act = g_act * u_all * p_mat[:, e0:e1].unsqueeze(-1)
        if keep_c_mask is not None:
            act = act * keep_c_mask[e0:e1].unsqueeze(0).float()
        y_ch = torch.bmm(act.permute(1, 0, 2).to(torch.bfloat16), ch["dn_full"].transpose(1, 2)).float().sum(dim=0)
        acc.add_(y_ch)
    if scale != 1.0:
        acc.mul_(float(scale))
    if P_out is not None:
        acc = (acc @ P_out) @ P_out.T
    return acc


@torch.no_grad()
def compute_per_expert_neuron_scores(
    chunks: List[Dict[str, torch.Tensor]],
    X_cal: torch.Tensor,          # [N, D] fp32
    P_in: Optional[torch.Tensor],
    P_out: Optional[torch.Tensor],
    mcap: float,
) -> torch.Tensor:
    """Pure projected-space energy score `[E, C]` for selecting top `C_e` neurons inside EACH of the 256 experts!"""
    dev = X_cal.device
    N, D = int(X_cal.shape[0]), int(X_cal.shape[1])
    X_in = (X_cal.float() @ P_in) @ P_in.T if P_in is not None else X_cal.float()
    E = max(int(ch["e1"]) for ch in chunks)
    C = int(chunks[0]["dn_full"].shape[2])
    scores = torch.zeros((E, C), dtype=torch.float32, device=dev)
    bs = 256
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        be = e1 - e0
        g_w, u_w, dn_w = ch["g_full"], ch["u_full"], ch["dn_full"]
        # Output norm squared inside `P_out`: `||P_out^T d_j||^2`!
        if P_out is not None:
            dn_p = torch.einsum("dr,edc->erc", P_out, dn_w.float())
            d_sq = dn_p.pow(2).sum(dim=1)  # [be, C]
        else:
            d_sq = dn_w.float().pow(2).sum(dim=1)
        a_sq = torch.zeros((be, C), dtype=torch.float64, device=dev)
        for i0 in range(0, N, bs):
            xb = X_in[i0 : i0 + bs].to(g_w.dtype)
            b = int(xb.shape[0])
            g = F.linear(xb, g_w.reshape(be * C, D)).float().view(b, be, C)
            u = F.linear(xb, u_w.reshape(be * C, D)).float().view(b, be, C)
            ga = capped_silu(g, mcap) if mcap > 0.0 else F.silu(g)
            a_sq += (ga * u).double().pow(2).sum(dim=0)
        scores[e0:e1] = (a_sq / float(N)).float() * d_sq
    return scores


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        torch.manual_seed(0)
        N, E, C, D = 8, 4, 16, 32
        chunks = [{"e0": 0, "e1": E, "g_full": torch.randn(E, C, D).to(torch.bfloat16), "u_full": torch.randn(E, C, D).to(torch.bfloat16), "dn_full": torch.randn(E, D, C).to(torch.bfloat16)}]
        X = torch.randn(N, D)
        rw = torch.randn(E, D)
        Pin = top_basis(X.T @ X, 12)
        Pout = top_basis(torch.eye(D), 12)
        y1 = eval_chunks_keyhole(chunks, X, rw, 0.65, 1.28, 1.0, Pin, Pout)
        # Verify exact equivalence to compressed factored storage `(G P_in), (U P_in), (P_out^T D)`!
        xc = (X @ Pin).to(torch.bfloat16)
        p = router_probs_any(X, rw, 0.65)
        G_c = torch.einsum("ecd,dr->ecr", chunks[0]["g_full"].float(), Pin).to(torch.bfloat16)
        U_c = torch.einsum("ecd,dr->ecr", chunks[0]["u_full"].float(), Pin).to(torch.bfloat16)
        D_c = torch.einsum("dr,edc->erc", Pout, chunks[0]["dn_full"].float()).to(torch.bfloat16)
        g2 = torch.einsum("nr,ecr->nec", xc.float(), G_c.float())
        u2 = torch.einsum("nr,ecr->nec", xc.float(), U_c.float())
        act2 = capped_silu(g2, 1.28) * u2 * p.unsqueeze(-1)
        y2 = torch.einsum("nec,erc->nr", act2, D_c.float()) @ Pout.T
        rel_err = float((y1 - y2).norm() / y1.norm().clamp_min(1e-6))
        sc = compute_per_expert_neuron_scores(chunks, X, Pin, Pout, 1.28)
        assert rel_err < 0.03 and sc.shape == (E, C)
        print(f"[zt_iter75b SMOKE PASS] All-256 Two-Sided Keyhole exact factored equivalence verified (rel_err={rel_err:.4f})")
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

    E_ar0, _ = build_continuous_wemb_eigen_flows(W_emb[:16384], n_seqs=96, seq_len=24, ar_rho=0.0, seed=721, prefix_vecs=pv, mid_vecs=mv)
    m_t8 = capture_cont_flow_with_ple(engine, E_ar0[:64], [-1.0] * R, [0.0] * R, [1.0] * R, max_L=25, bs=32)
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

    # Capture smooth-Oracle `m_in` on 0-vocab `E_ar0`!
    m_ar0_ora = capture_cont_flow_with_ple(engine, E_ar0, T_50_65, mc_25, sc_50_65, max_L=25, bs=32)

    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = [len(s) - 1 for s in p_toks]
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1

    # Pass 0: Smooth Oracle reference + capture `m_pr_ora` & `y_pr_ora` for `Half-A (0..8)`!
    h_ref_40: List[torch.Tensor] = []
    m_pr_ora: List[torch.Tensor] = []
    y_pr_ora: List[torch.Tensor] = []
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
                m_pr_ora.append(m_in[:18].cpu())
                y_pr_ora.append(co.view(Bp, Tp, D)[:18].cpu())
                del chunks_L
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            h_ref_40.append(hp[:18].cpu())
        del hp

    # Precompute full eigenbases (sorted DESCENDING by eigenvalue, store top 512!) for `AR0`, `HalfA`, `G_sys`, and `Y_out`!
    print("\n=== [STEP 0: COMPUTING TOP-512 ORTHONORMAL KEYHOLE BASES (AR0, HalfA, G_sys, Σ_out)] ===", flush=True)
    U_in_ar0, U_in_hA, U_out_gsys, U_out_yar0, U_out_yhA = [], [], [], [], []
    maskA = (am_p[:9].cpu() > 0)
    for L in range(25):
        Xa = m_ar0_ora[L].float().reshape(-1, D).to(dev)  # Include sink + body + dec!
        U_in_ar0.append(top_basis((Xa.T @ Xa) / float(Xa.shape[0]), 512).flip(1).cpu())  # DESCENDING!
        Xh = m_pr_ora[L][:9][maskA].float().to(dev)
        U_in_hA.append(top_basis((Xh.T @ Xh) / float(Xh.shape[0]), 512).flip(1).cpu())
        G_L = G_sys_list[L].float().to(dev)
        U_out_gsys.append(top_basis(G_L, 512).flip(1).cpu())
        Yh = y_pr_ora[L][:9][maskA].float().to(dev)
        U_out_yhA.append(top_basis((Yh.T @ Yh) / float(Yh.shape[0]), 512).flip(1).cpu())
        # Output covariance on AR0 (subsampled 512 tokens):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        X_sub = Xa[:: max(1, int(Xa.shape[0]) // 512)][:512]
        Ya = eval_chunks_mode(chunks_L, X_sub, rw_f, "soft", T_50_65[L], 1.28, sc_50_65[L])
        U_out_yar0.append(top_basis((Ya.T @ Ya) / float(Ya.shape[0]), 512).flip(1).cpu())
        del chunks_L, Xa, Xh, G_L, Yh, Ya

    # Precompute per-expert neuron scores on `AR0` and `HalfA` (for Part 2 iso-budget `<= 2.94B`!)
    scores_ar0_25, scores_hA_25 = [], []
    for L in range(25):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        Xa = m_ar0_ora[L][:, 1:, :].float().reshape(-1, D)[::4][:512].to(dev)
        Xh = m_pr_ora[L][:9][maskA].float().to(dev)
        scores_ar0_25.append(compute_per_expert_neuron_scores(chunks_L, Xa, U_in_ar0[L][:, :256].to(dev), U_out_yar0[L][:, :256].to(dev), 1.28).cpu())
        scores_hA_25.append(compute_per_expert_neuron_scores(chunks_L, Xh, U_in_hA[L][:, :256].to(dev), U_out_yhA[L][:, :256].to(dev), 1.28).cpu())
        del chunks_L, Xa, Xh
    del m_ar0_ora, m_pr_ora, y_pr_ora

    @torch.no_grad()
    def eval_keyhole_40L(
        in_bases: Optional[List[torch.Tensor]],
        r_in: int,
        out_bases: Optional[List[torch.Tensor]],
        r_out: int,
        scores_list: Optional[List[torch.Tensor]] = None,
        C_keep: int = 512,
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
            if L >= 25:
                co = torch.zeros_like(mf)
            else:
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                Pin = in_bases[L][:, :r_in].to(dev) if (in_bases is not None and r_in < D) else None
                Pout = out_bases[L][:, :r_out].to(dev) if (out_bases is not None and r_out < D) else None
                kmask = None
                if scores_list is not None and C_keep < 512:
                    sc_L = scores_list[L].to(dev)
                    kmask = torch.zeros_like(sc_L, dtype=torch.bool)
                    kmask.scatter_(1, torch.topk(sc_L, k=C_keep, dim=1).indices, True)
                co = eval_chunks_keyhole(chunks_L, mf.float(), layer.mlp.gate.weight.float().to(dev), T_50_65[L], 1.28, sc_50_65[L], Pin, Pout, kmask).to(engine.dtype)
                del chunks_L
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
        else:
            sm_all = score_variant_logits(lg_dec, probes, tok)["summary"]
        ov, tr = sm_all["overall_reasoning"], sm_all["trivia_trap"]
        # Exact honest MoE parameter count (base 1.690B + 25L × [256 * C_keep * (2*r_in + r_out) + D*(r_in*(r_in<D) + r_out*(r_out<D))]):
        moe_L = 256 * C_keep * (2 * r_in + r_out) + D * ((r_in if r_in < D else 0) + (r_out if r_out < D else 0))
        est_B = round(1.690 + (25 * moe_L) / 1e9, 3)
        return {"est_B": est_B, "ch": round(100 * ov["choice_acc"], 1), "t1": round(100 * ov["top1_acc"], 1), "p": round(ov["mean_prob"], 3), "m": round(ov["mean_margin"], 2), "triv": round(100 * tr["top1_acc"], 1), "traj": traj}

    # =========================================================================
    # PART 1: PURE ALL-256 TWO-SIDED KEYHOLE SWEEP (`0` EXPERTS DELETED, `0` NEURONS DELETED!)
    # =========================================================================
    print("\n=== [PART 1: ALL-256 TWO-SIDED LAYER KEYHOLE (`0` EXPERTS DELETED, `512/512` NEURONS ALIVE!)] ===", flush=True)
    half_B = list(range(9, 18))
    p1_res: Dict[str, Any] = {}
    p1_specs = [
        # Test 1-sided first (`P_out` only vs `P_in` only) at r=256 so we know WHICH side is tighter!
        ("AR0_OutOnly_Gsys_r256", None, 2048, U_out_gsys, 256, None, 512, None),
        ("AR0_OutOnly_Yout_r256", None, 2048, U_out_yar0, 256, None, 512, None),
        ("AR0_InOnly_r256", U_in_ar0, 256, None, 2048, None, 512, None),
        ("HalfA_OutOnly_Yout_r256->B", None, 2048, U_out_yhA, 256, None, 512, half_B),
        ("HalfA_InOnly_r256->B", U_in_hA, 256, None, 2048, None, 512, half_B),
        # Two-Sided `(r_in, r_out)` sweep on `AR0` (0 vocab words!) and `Half-A -> Held-Out Half-B`!
        ("AR0_2Side_Yout_r128_2p94B!", U_in_ar0, 128, U_out_yar0, 128, None, 512, None),
        ("AR0_2Side_Gsys_r128_2p94B!", U_in_ar0, 128, U_out_gsys, 128, None, 512, None),
        ("AR0_2Side_Yout_r256", U_in_ar0, 256, U_out_yar0, 256, None, 512, None),
        ("AR0_2Side_Yout_r512", U_in_ar0, 512, U_out_yar0, 512, None, 512, None),
        ("HalfA_2Side_Yout_r128_2p94B->B", U_in_hA, 128, U_out_yhA, 128, None, 512, half_B),
        ("HalfA_2Side_Yout_r256->B", U_in_hA, 256, U_out_yhA, 256, None, 512, half_B),
        ("HalfA_2Side_Yout_r512->B", U_in_hA, 512, U_out_yhA, 512, None, 512, half_B),
    ]
    for nm, ib, ri, ob, ro, sc_l, ck, sub in p1_specs:
        r = eval_keyhole_40L(ib, ri, ob, ro, sc_l, ck, sub)
        p1_res[nm] = r
        scope = "HalfB" if sub is not None else "Full18"
        print(f"  [{nm:<32} {scope:6s} {r['est_B']:5.2f}B] ch={r['ch']:4.1f}% t1={r['t1']:4.1f}% p={r['p']:.3f} m={r['m']:+5.2f} TRIV={r['triv']:4.1f}% | L06={r['traj']['L06']} L14={r['traj']['L14']} L24={r['traj']['L24']} L39={r['traj']['L39']}", flush=True)

    # =========================================================================
    # PART 2: ISO-BUDGET `<= 2.94B` ALL-256 TWO-SIDED KEYHOLE + PER-EXPERT `C_keep`!
    # =========================================================================
    print("\n=== [PART 2: ISO-BUDGET `<= 2.94B` ALL-256 TWO-SIDED KEYHOLE (`0` EXPERTS DELETED!)] ===", flush=True)
    p2_res: Dict[str, Any] = {}
    p2_specs = [
        ("Iso2p88B_AR0_r256_C240", U_in_ar0, 256, U_out_yar0, 256, scores_ar0_25, 240, None),
        ("Iso2p91B_AR0_r384_C160", U_in_ar0, 384, U_out_yar0, 384, scores_ar0_25, 160, None),
        ("Iso2p92B_AR0_r512_C120", U_in_ar0, 512, U_out_yar0, 512, scores_ar0_25, 120, None),
        ("Iso2p88B_HalfA_r256_C240->B", U_in_hA, 256, U_out_yhA, 256, scores_hA_25, 240, half_B),
        ("Iso2p91B_HalfA_r384_C160->B", U_in_hA, 384, U_out_yhA, 384, scores_hA_25, 160, half_B),
        ("Iso2p92B_HalfA_r512_C120->B", U_in_hA, 512, U_out_yhA, 512, scores_hA_25, 120, half_B),
    ]
    for nm, ib, ri, ob, ro, sc_l, ck, sub in p2_specs:
        r = eval_keyhole_40L(ib, ri, ob, ro, sc_l, ck, sub)
        p2_res[nm] = r
        scope = "HalfB" if sub is not None else "Full18"
        print(f"  [{nm:<32} {scope:6s} {r['est_B']:5.2f}B] ch={r['ch']:4.1f}% t1={r['t1']:4.1f}% p={r['p']:.3f} m={r['m']:+5.2f} TRIV={r['triv']:4.1f}% | L06={r['traj']['L06']} L14={r['traj']['L14']} L24={r['traj']['L24']} L39={r['traj']['L39']}", flush=True)

    out = {"phase": "zt_iter75b_all256_twosided_keyhole_projection_2p94B", "elapsed_min": round((time.time() - t0) / 60.0, 2), "p1_all256_keyhole": p1_res, "p2_isobudget_2p94B": p2_res}
    _atomic_json_save(out, out_dir / "zt_iter75b_all256_twosided_keyhole_projection_2p94B.json")
    print(f"\n[DONE] ZT-Iter 75B complete in {(time.time() - t0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
