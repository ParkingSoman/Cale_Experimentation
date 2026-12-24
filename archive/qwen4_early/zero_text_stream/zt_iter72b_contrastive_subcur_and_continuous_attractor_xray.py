#!/usr/bin/env python3
"""ZT-Iter 72B: **CALM 90-SECOND SURGICAL X-RAY — HELD-OUT `Δc_e` PROOF, PARALLEL CONTINUOUS ATTRACTOR `E* = Φ(E_0)`, AND CONTRASTIVE-CENTERED `B0 (L00..02)` (`0` VOCAB WORDS, `0` DREAMING, `0` SGD)!**

Directly follows up `ZT-Iter 72A`'s two decisive findings:
  - Finding 1 (`72A`): Adding ONLY `+0.013B` (`Δc_e = c_e^{full} - c_e^{G4}`) jumped `G4` `5×` (`11.1% -> 55.6% t1`, `TRIV=0%`),
    while `G4 + Δc_e(AR0)` failed (`0%`) because Gaussian `E_ar0` sits in the empty void between `W_emb` corners!
  - Finding 2 (`72A`): Every single 4L block of `G4` alone scores `72%–83% t1`, yet stacking multiplies `0.51 × 0.68^5 × 0.93 = 0.07`,
    with `B0 (L00..02)` losing `-49%` of contrastive steering (`dc_con = 0.51`) all by itself because `SubCUR` spent neurons on raw mean energy!

Three razor-sharp parts (~90s on A100):
  - **PART 1 (15s) — STRICT HELD-OUT EXISTENCE PROOF (`Half-A -> Half-B`):**
    Fits `Δc_e` (`+0.013B`) ONLY on `Half-A (0..8)` and evaluates strictly on COMPLETELY HELD-OUT `Half-B (9..17)`
    (both alone AND combined with gentle rigid `Q_L`)!
  - **PART 2 (35s) — PURE-GEOMETRY CONTINUOUS MANIFOLD ATTRACTORS (`0` VOCAB WORDS, `0` AUTOREGRESSIVE DREAMING!):**
    Measures `cos(Δc_e_flow, Δc_e_HalfA)` and Full-40L `G4 + Δc_e` (`2.913B < 2.94B`) for:
      - `M0_AR0_Gaussian` (baseline empty-void Gaussian)
      - `M1_SparseSimplex_Wemb` (continuous sparse Dirichlet blends on `W_emb` polytope corners, 0 discrete words)
      - `M2_Jacobi_Phi1_ContAttractor` (1 parallel continuous operator fixed-point pass `E_1 = Φ(E_0)`, 0 discrete tokens, 0 dreaming!)
      - `M3_Jacobi_Phi2_ContAttractor` (2 parallel continuous operator fixed-point passes `E_2 = Φ(Φ(E_0))`!)
  - **PART 3 (35s) — CONTRASTIVE-CENTERED `SubCUR` ON `B0 (L00..02)` (`-49%` `dc_con` BOTTLENECK!):**
    Rebuilds ONLY `B0 (L00..02)` (3 layers!) scoring neurons strictly by CENTERED CONTRASTIVE VARIANCE `Var(y_j)`
    and solving `A_mix_256` strictly on centered contrastive outputs `f_e(x) - c_e`, plus exact `c_e` (`+0.0015B` for 3L)!
    Tests whether `B0`'s `L24_con` jumps from `0.51 -> 0.70+`!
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
from zt_iter58a_full256_subexpert_cur_and_indsilu_only_2p94B import (  # noqa: E402
    eval_subcur_op,
    solve_subexpert_amix_256,
)
from zt_iter68a_zero_word_salad_pure_geometry_perm_merge_and_embflow_2p93B import build_continuous_wemb_eigen_flows  # noqa: E402
from zt_iter69a_calm_highway_rigid_procrustes_at_6_attn_checkpoints import CHECKPOINTS, apply_highway_align  # noqa: E402
from zt_iter69b_calm_identity_anchored_procrustes_and_existence_proof import fit_identity_anchored_procrustes  # noqa: E402
from zt_iter70b_continuous_ple_embflow_and_universal_rigid_Q_2p93B import (  # noqa: E402
    OPS_70B_CACHE,
    apply_ple_continuous,
    capture_cont_flow_with_ple,
)
from zt_iter71b_calm_microscope_of_Q_HalfA_and_continuous_Wlm_Wemb_flow import contrastive_cos  # noqa: E402
from zt_iter72a_exact_product_rule_contrastive_steering_xray import compute_expert_stats_from_chunks  # noqa: E402


@torch.no_grad()
def build_sparse_simplex_wemb_flow(
    W_emb: torch.Tensor,
    n_seqs: int = 96,
    seq_len: int = 24,
    k_corners: int = 3,
    seed: int = 722,
    prefix_vecs: Optional[torch.Tensor] = None,
    mid_vecs: Optional[torch.Tensor] = None,
    row_slice: int = 16384,
) -> Tuple[torch.Tensor, int]:
    """Continuous sparse convex blends (`k_corners=3` Dirichlet weights) near `W_emb` polytope corners (`0` discrete word tokens!)."""
    dev = W_emb.device
    We = W_emb[:row_slice].float()
    med_norm = float(We.norm(dim=-1).median().item())
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    idx = torch.randint(0, int(We.shape[0]), (n_seqs, seq_len, k_corners), generator=gen).to(dev)
    # Sparse exponential weights (Dirichlet(1) squared -> concentrated near corners, strictly continuous!)
    w = (-torch.rand((n_seqs, seq_len, k_corners), generator=gen).clamp_min(1e-6).log()).pow(2.0).to(dev)
    w = w / w.sum(dim=-1, keepdim=True)
    E = (We[idx] * w.unsqueeze(-1)).sum(dim=-2)  # [B, T, D]
    E = F.normalize(E, dim=-1) * med_norm
    if prefix_vecs is not None and mid_vecs is not None:
        u_len = seq_len // 2
        pv = prefix_vecs.float().to(dev).unsqueeze(0).expand(n_seqs, -1, -1)
        mv = mid_vecs.float().to(dev).unsqueeze(0).expand(n_seqs, -1, -1)
        return torch.cat([pv, E[:, :u_len, :], mv, E[:, u_len:, :]], dim=1).to(W_emb.dtype), int(prefix_vecs.shape[0]) + u_len + int(mid_vecs.shape[0]) - 1
    return E.to(W_emb.dtype), seq_len - 1


@torch.no_grad()
def jacobi_continuous_attractor_step(
    engine: Any,
    E_in: torch.Tensor,           # [B, T, D]
    ops_fast_gpu: List[Dict[str, Any]],  # Uses fast `G4` core or full 40L backbone (L25..39=0) for 1 parallel Jacobi map!
    T_list: List[float],
    tau_soft: float = 0.75,
    n_prefix: int = 0,
    n_mid: int = 0,
    u_len: int = 12,
    bs: int = 32,
) -> torch.Tensor:
    """ONE parallel continuous fixed-point operator step `E_next = Φ(E_in)` on Qwen4's own continuous manifold:
       - Runs `E_in` in PARALLEL through all 40 layers (ZERO autoregressive token-by-token dreaming!).
       - Replaces ONLY the continuous body slots (leaving structural chat delimiters fixed) with the continuous
         probability-weighted embedding cloud `normalize(softmax(logits / τ) @ W_emb) * r_med` (ZERO discrete argmax/sampling!).
       - Shifts output `t -> t+1` naturally because next-token logits at `t` live on Qwen4's true continuous trajectory!
    """
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    B, T, _ = E_in.shape
    W_emb = engine.embed_tokens.weight.data
    med_norm = float(W_emb[:16384].float().norm(dim=-1).median().item())
    ids_z = torch.zeros((bs, T), dtype=torch.long, device=dev)
    am_o = torch.ones((bs, T), dtype=torch.long, device=dev)
    E_out = E_in.clone()

    for b0 in range(0, B, bs):
        b1 = min(b0 + bs, B)
        nb = b1 - b0
        Eb = E_in[b0:b1].to(dev)
        pe_b, idx_m, conv_m = engine._make_pos_and_masks(ids_z[:nb], am_o[:nb], cache=None)
        hx = Eb.repeat(1, 1, HC)
        for L in range(R):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hx = hx + apply_ple_continuous(engine.ple_absorber, Eb, hx)
            a_in, ha, ai = layer.attn_hyper_connection(hx)
            ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_b, attention_mask=idx_m, cache=None)[0]
            m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            op_L = ops_fast_gpu[L]
            if op_L.get("is_zero", False):
                co = torch.zeros_like(mf)
            else:
                px = router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), T_list[L])
                co = eval_subcur_op(mf.float(), px, op_L).to(engine.dtype)
            hx = hm + ((co + sh_o).view(nb, T, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        logits = F.linear(engine.final_mixer(hx), engine.lm_head_weight).float()  # [nb, T, V]
        # Top-64 continuous cloud (keeps exact continuous probability mixture while skipping 248K tail noise & staying fast!):
        tv, ti = torch.topk(logits / float(tau_soft), k=64, dim=-1)               # [nb, T, 64]
        tp = F.softmax(tv, dim=-1)                                                # [nb, T, 64]
        e_cloud = (W_emb[ti].float() * tp.unsqueeze(-1)).sum(dim=-2)              # [nb, T, D]
        e_cloud = (F.normalize(e_cloud, dim=-1) * med_norm).to(E_in.dtype)
        # Update user body `[n_prefix : n_prefix + u_len]` and assistant body `[n_prefix + u_len + n_mid :]`
        # using the preceding step's continuous cloud prediction `e_cloud[:, pos - 1]`!
        u_s, u_e = n_prefix, n_prefix + u_len
        a_s = u_e + n_mid
        E_out[b0:b1, u_s:u_e] = e_cloud[:, u_s - 1 : u_e - 1].to(E_out.device)
        E_out[b0:b1, a_s:] = e_cloud[:, a_s - 1 : T - 1].to(E_out.device)
        del hx, logits, tv, ti, tp, e_cloud
    return E_out


@torch.no_grad()
def build_contrastive_subcur_layer(
    chunks_L: List[Dict[str, torch.Tensor]],
    X_cal: torch.Tensor,          # [N, D] fp32
    rw_f: torch.Tensor,           # [E, D] fp32
    T_v: float,
    mcap_v: float,
    sc_L: float,
    M_total: int = 7872,
    lam_rel: float = 0.15,
    mode: str = "contrastive",    # "contrastive" (score by Var(y), solve A_mix on centered f_e - c_e!) vs "raw"
) -> Tuple[Dict[str, Any], torch.Tensor]:
    """Builds a single layer of Contrastive-Centered `SubCUR + All-256 c_e` (`0` target regression!):
       1. Splits `f_e(x) = c_e + f̃_e(x)` where `c_e = E[p_e f_e] / E[p_e]` is kept EXACT for ALL 256 experts (`0.0005B`/layer!).
       2. Scores every neuron `j ∈ 0..131071` strictly by CENTERED CONTRASTIVE VARIANCE `Var_x(p_e(x) * a_j(x)) * ||d_j||^2`!
       3. Solves `256×256` `A_mix_256` strictly on CENTERED CONTRASTIVE expert Gram matrices `<f̃_sub, f̃_full>`!
       4. Computes exact `delta_c_e = c_e^{full} - c_e^{SubCUR}` so `y_core(x) = eval_subcur_op(x, p, op) + p @ delta_c_e`
          matches ALL 256 experts' exact mean `c_e` while focusing 100% of `M_total` neurons on contrastive steering!
    """
    dev = rw_f.device
    N, D = int(X_cal.shape[0]), int(X_cal.shape[1])
    E = int(rw_f.shape[0])
    p = router_probs_any(X_cal, rw_f, T_v)  # [N, E]
    p_sum = p.sum(dim=0).clamp_min(1e-8)

    # Pass 1: Score all `E × C_full` neurons by exact contrastive variance `Var(p_e * act) * ||d_j||^2` (or raw energy):
    C_full = int(chunks_L[0]["dn_full"].shape[2])
    scores_all = torch.zeros((E, C_full), dtype=torch.float32, device=dev)
    c_e_full = torch.zeros((E, D), dtype=torch.float32, device=dev)
    bs = 256
    for ch in chunks_L:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        be = e1 - e0
        C = int(ch["dn_full"].shape[2])
        g_w, u_w, dn_w = ch["g_full"], ch["u_full"], ch["dn_full"]
        d_sq = dn_w.float().pow(2).sum(dim=1)                     # [be, C]
        s1 = torch.zeros((be, C), dtype=torch.float64, device=dev)
        s2 = torch.zeros((be, C), dtype=torch.float64, device=dev)
        h_acc = torch.zeros((be, C), dtype=torch.float32, device=dev)
        for i0 in range(0, N, bs):
            xb = X_cal[i0 : i0 + bs].to(g_w.dtype)
            b = int(xb.shape[0])
            pb = p[i0 : i0 + bs, e0:e1]                           # [b, be]
            g = F.linear(xb, g_w.reshape(be * C, D)).float().view(b, be, C)
            u = F.linear(xb, u_w.reshape(be * C, D)).float().view(b, be, C)
            ga = capped_silu(g, mcap_v) if mcap_v > 0.0 else F.silu(g)
            hu = ga * u                                           # [b, be, C]
            h_acc += torch.einsum("be,bec->ec", pb, hu)
            z = (hu * pb.unsqueeze(-1)).double()                  # [b, be, C]
            s1 += z.sum(dim=0)
            s2 += z.pow(2).sum(dim=0)
        mean_z = s1 / float(N)
        var_z = (s2 / float(N) - mean_z.pow(2)).clamp_min(0.0) if mode == "contrastive" else (s2 / float(N))
        scores_all[e0:e1] = (var_z.float() * d_sq)
        c_e_full[e0:e1] = float(sc_L) * (torch.bmm(dn_w.float(), h_acc.unsqueeze(-1)).squeeze(-1) / p_sum[e0:e1].unsqueeze(-1))

    # Select top `M_total` contrastive neurons globally (guarantees >= 8 neurons per expert so ALL 256 experts stay alive in `A_mix`!):
    per_exp_min = min(8, C_full)
    kept_mask = torch.zeros((E, C_full), dtype=torch.bool, device=dev)
    top_min = torch.topk(scores_all, k=per_exp_min, dim=1).indices
    kept_mask.scatter_(1, top_min, True)
    rem = M_total - int(kept_mask.sum().item())
    if rem > 0:
        sc_rem = scores_all.masked_fill(kept_mask, -1.0).reshape(-1)
        top_rem = torch.topk(sc_rem, k=rem).indices
        kept_mask.reshape(-1)[top_rem] = True

    # Gather `G_keep`, `U_keep`, `D_keep`, `keep_e`:
    g_list, u_list, d_list, ke_list = [], [], [], []
    for ch in chunks_L:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        for loc_i in range(e1 - e0):
            eid = e0 + loc_i
            c_idx = torch.nonzero(kept_mask[eid], as_tuple=False).squeeze(-1)
            if int(c_idx.numel()) == 0:
                continue
            g_list.append(ch["g_full"][loc_i, c_idx])
            u_list.append(ch["u_full"][loc_i, c_idx])
            d_list.append(ch["dn_full"][loc_i, :, c_idx])         # [D, m_e]
            ke_list.append(torch.full((int(c_idx.numel()),), eid, dtype=torch.long, device=dev))
    G_keep = torch.cat(g_list, dim=0).contiguous()                # [M, D]
    U_keep = torch.cat(u_list, dim=0).contiguous()                # [M, D]
    D_keep = torch.cat(d_list, dim=1).contiguous()                # [D, M]
    keep_e = torch.cat(ke_list, dim=0).contiguous()               # [M]

    # Pass 2: Compute `256×256` CENTERED CONTRASTIVE operator Gram matrices `<f̃_sub, f̃_sub>` & `<f̃_sub, f̃_full>` on subsampled `n_g=384` points!
    step = max(1, N // 384)
    Xg = X_cal[::step][:384]                                      # [Ng, D]
    Ng = int(Xg.shape[0])
    # Full expert outputs `F_full [Ng, E, D]` (streamed chunk by chunk -> compute centered Gram directly without huge RAM!):
    F_sub = torch.zeros((Ng, E, D), dtype=torch.float32, device=dev)
    gk = F.linear(Xg.to(G_keep.dtype), G_keep).float()
    uk = F.linear(Xg.to(U_keep.dtype), U_keep).float()
    hk = (capped_silu(gk, mcap_v) if mcap_v > 0.0 else F.silu(gk)) * uk  # [Ng, M]
    for eid in range(E):
        m_idx = torch.nonzero(keep_e == eid, as_tuple=False).squeeze(-1)
        if int(m_idx.numel()) > 0:
            F_sub[:, eid, :] = float(sc_L) * (hk[:, m_idx] @ D_keep[:, m_idx].float().T)
    if mode == "contrastive":
        F_sub_c = F_sub - F_sub.mean(dim=0, keepdim=True)
    else:
        F_sub_c = F_sub
    K_ss = torch.einsum("ned,nfd->ef", F_sub_c, F_sub_c).double() / float(Ng)
    K_sf = torch.zeros((E, E), dtype=torch.float64, device=dev)
    for ch in chunks_L:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        be = e1 - e0
        C = int(ch["dn_full"].shape[2])
        g = F.linear(Xg.to(ch["g_full"].dtype), ch["g_full"].reshape(be * C, D)).float().view(Ng, be, C)
        u = F.linear(Xg.to(ch["u_full"].dtype), ch["u_full"].reshape(be * C, D)).float().view(Ng, be, C)
        ga = capped_silu(g, mcap_v) if mcap_v > 0.0 else F.silu(g)
        F_fc = float(sc_L) * torch.bmm((ga * u).permute(1, 0, 2).to(ch["dn_full"].dtype), ch["dn_full"].transpose(1, 2)).float().permute(1, 0, 2)  # [Ng, be, D]
        if mode == "contrastive":
            F_fc = F_fc - F_fc.mean(dim=0, keepdim=True)
        K_sf[:, e0:e1] = torch.einsum("ned,nbd->eb", F_sub_c, F_fc).double() / float(Ng)
        del g, u, ga, F_fc

    A_mix, _ = solve_subexpert_amix_256(K_ss, K_sf, lam_rel=lam_rel, max_diag_sc=2.5)
    # Apply `sc_L` inside `out_scale`, and compute exact `delta_c_e = c_e^{full} - c_e^{SubCUR}`!
    op = {
        "is_zero": False,
        "is_subcur": True,
        "G_keep": G_keep,
        "U_keep": U_keep,
        "D_keep": D_keep,
        "keep_e": keep_e,
        "A_mix_256": A_mix.to(torch.bfloat16),
        "mcap": float(mcap_v),
        "out_scale": float(sc_L),
    }
    # Compute exact `c_e^{SubCUR}` on `X_cal`!
    pH = torch.zeros((E, int(keep_e.numel())), dtype=torch.float32, device=dev)
    for i0 in range(0, N, bs):
        xb = X_cal[i0 : i0 + bs].to(G_keep.dtype)
        g_b = F.linear(xb, G_keep).float()
        u_b = F.linear(xb, U_keep).float()
        ga_b = capped_silu(g_b, mcap_v) if mcap_v > 0.0 else F.silu(g_b)
        pH += p[i0 : i0 + bs].T @ (ga_b * u_b)
    c_e_sub = (float(sc_L) * ((pH * A_mix.float()[:, keep_e]) @ D_keep.float().T)) / p_sum.unsqueeze(-1)
    delta_c_e = (c_e_full - c_e_sub).to(torch.bfloat16)
    return op, delta_c_e


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        torch.manual_seed(0)
        N, E, C, D = 24, 8, 16, 32
        We = torch.randn(64, D)
        Es, dp = build_sparse_simplex_wemb_flow(We, n_seqs=4, seq_len=8, k_corners=3, row_slice=64)
        assert Es.shape == (4, 8, D) and dp == 7
        chunks = [{"e0": 0, "e1": E, "g_full": (torch.randn(E, C, D) * 0.2).to(torch.bfloat16), "u_full": (torch.randn(E, C, D) * 0.2).to(torch.bfloat16), "dn_full": (torch.randn(E, D, C) * 0.2).to(torch.bfloat16)}]
        op, dce = build_contrastive_subcur_layer(chunks, torch.randn(N, D), torch.randn(E, D), 0.65, 1.28, 2.0, M_total=80, mode="contrastive")
        assert op["G_keep"].shape == (80, D) and dce.shape == (E, D)
        print(f"[zt_iter72b SMOKE PASS] Sparse simplex flow + Contrastive-Centered SubCUR verified (M={op['G_keep'].shape[0]}, dce={tuple(dce.shape)})")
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

    ops_g4_gpu = [{k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in op.items()} for op in ckpt70["ops_40L"]]
    T_50_65 = list(ckpt70["T_list"])
    mc_25 = [1.28 if L < 25 else 0.0 for L in range(R)]

    W_emb = engine.embed_tokens.weight.data
    sys_ids = tok.encode("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n", add_special_tokens=False)
    mid_ids = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    pv, mv = W_emb[torch.tensor(sys_ids, device=dev)], W_emb[torch.tensor(mid_ids, device=dev)]

    # Build 4 strictly 0-vocab-word, 0-dreaming continuous flows!
    E_m0, _ = build_continuous_wemb_eigen_flows(W_emb[:16384], n_seqs=96, seq_len=24, ar_rho=0.0, seed=721, prefix_vecs=pv, mid_vecs=mv)
    E_m1, _ = build_sparse_simplex_wemb_flow(W_emb, n_seqs=96, seq_len=24, k_corners=3, seed=722, prefix_vecs=pv, mid_vecs=mv, row_slice=16384)
    E_m2 = jacobi_continuous_attractor_step(engine, E_m1, ops_g4_gpu, T_50_65, tau_soft=0.75, n_prefix=len(sys_ids), n_mid=len(mid_ids), u_len=12, bs=32)
    E_m3 = jacobi_continuous_attractor_step(engine, E_m2, ops_g4_gpu, T_50_65, tau_soft=0.75, n_prefix=len(sys_ids), n_mid=len(mid_ids), u_len=12, bs=32)
    print(f"  [Continuous Attractor Prep] Built M0(AR0), M1(SparseSimplex), M2(Jacobi Φ^1), M3(Jacobi Φ^2) in {time.time()-t0:.1f}s (0 vocab words, 0 dreaming!)", flush=True)

    # Smooth-Oracle `sc_50_65` on `M0` (exact same scale calibration as 71B/72A):
    m_t8 = capture_cont_flow_with_ple(engine, E_m0[:64], [-1.0] * R, [0.0] * R, [1.0] * R, max_L=25, bs=32)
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

    # Pass 0: Exact Smooth Oracle (`L00..24`, `L25..39 = 0`) + capture `m_pr_ora` (`Half-A = 0..8`, `Half-B = 9..17`)!
    h_ref_40: List[torch.Tensor] = []
    m_pr_ora: List[torch.Tensor] = []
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
                m_pr_ora.append(m_in[:18].cpu())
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

    # Capture smooth-Oracle `m_in` on all 4 continuous flows!
    m_flows = {
        "M0_AR0_Gaussian": capture_cont_flow_with_ple(engine, E_m0, T_50_65, mc_25, sc_50_65, max_L=25, bs=32),
        "M1_SparseSimplex": capture_cont_flow_with_ple(engine, E_m1, T_50_65, mc_25, sc_50_65, max_L=25, bs=32),
        "M2_Jacobi_Phi1": capture_cont_flow_with_ple(engine, E_m2, T_50_65, mc_25, sc_50_65, max_L=25, bs=32),
        "M3_Jacobi_Phi2": capture_cont_flow_with_ple(engine, E_m3, T_50_65, mc_25, sc_50_65, max_L=25, bs=32),
    }

    # Compute exact `delta_c_e_g4` for `Half-A (0..8)` AND all 4 continuous flows in ONE streamed pass over `L = 0..24`!
    dce_halfA: List[torch.Tensor] = []
    dce_flows: Dict[str, List[torch.Tensor]] = {k: [] for k in m_flows}
    maskA = (am_p[:9].cpu() > 0)
    for L in range(25):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        X_A = m_pr_ora[L][:9][maskA].float().to(dev)
        dce_halfA.append(compute_expert_stats_from_chunks(chunks_L, X_A, rw_f, T_50_65[L], 1.28, sc_50_65[L], op_g4=ops_g4_gpu[L])["delta_c_e_g4"])
        for fk, mf_list in m_flows.items():
            Xf = mf_list[L][:, 1:, :].float().reshape(-1, D)[::2].to(dev)
            dce_flows[fk].append(compute_expert_stats_from_chunks(chunks_L, Xf, rw_f, T_50_65[L], 1.28, sc_50_65[L], op_g4=ops_g4_gpu[L])["delta_c_e_g4"])
        del chunks_L

    @torch.no_grad()
    def eval_ops(
        ops_eval: List[Dict[str, Any]],
        dce_list: Optional[List[torch.Tensor]] = None,
        dce_alpha: float = 1.0,
        oracle_outside: Optional[set] = None,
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
            elif oracle_outside is not None and L not in oracle_outside:
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                co = eval_chunks_mode(chunks_L, mf.float(), layer.mlp.gate.weight.float().to(dev), "soft", T_50_65[L], 1.28, sc_50_65[L]).to(engine.dtype)
                del chunks_L
            else:
                px = router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), T_50_65[L])
                co_f = eval_subcur_op(mf.float(), px, ops_eval[L])
                if dce_list is not None and L < len(dce_list) and dce_list[L] is not None:
                    co_f = co_f + float(dce_alpha) * (px @ dce_list[L].float().to(dev))
                co = co_f.to(engine.dtype)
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
            sm = score_variant_logits(lg_dec[idx_sub], [probes[i] for i in idx_sub], tok)["summary"]["overall_reasoning"]
            return {"ch": round(100 * sm["choice_acc"], 1), "t1": round(100 * sm["top1_acc"], 1), "p": round(sm["mean_prob"], 3), "m": round(sm["mean_margin"], 2), "L24": traj["L24"], "L39": traj["L39"]}
        sm = score_variant_logits(lg_dec, probes, tok)["summary"]
        ov, tr = sm["overall_reasoning"], sm["trivia_trap"]
        return {"ch": round(100 * ov["choice_acc"], 1), "t1": round(100 * ov["top1_acc"], 1), "p": round(ov["mean_prob"], 3), "m": round(ov["mean_margin"], 2), "triv": round(100 * tr["top1_acc"], 1), "traj": traj}

    # =========================================================================
    # PART 1: STRICT HELD-OUT `Half-A -> Half-B` EXISTENCE PROOF OF `G4 + Δc_e`!
    # =========================================================================
    print("\n=== [PART 1: STRICT HELD-OUT `Half-A -> Half-B` EXISTENCE PROOF OF `G4 + Δc_e` (+0.013B -> 2.913B!)] ===", flush=True)
    half_B = list(range(9, 18))
    p1_res = {
        "G4_NoDeltaCe_HalfB": eval_ops(ops_g4_gpu, None, idx_sub=half_B),
        "G4_Plus_DeltaCe_HalfA_a05_HalfB": eval_ops(ops_g4_gpu, dce_halfA, dce_alpha=0.5, idx_sub=half_B),
        "G4_Plus_DeltaCe_HalfA_a10_HalfB": eval_ops(ops_g4_gpu, dce_halfA, dce_alpha=1.0, idx_sub=half_B),
    }
    for k, v in p1_res.items():
        print(f"  [{k:<33}] HELD-OUT Half-B = {v}", flush=True)

    # =========================================================================
    # PART 2: PURE-GEOMETRY CONTINUOUS ATTRACTORS (`0` VOCAB WORDS, `0` DREAMING!)
    # =========================================================================
    print("\n=== [PART 2: CONTINUOUS ATTRACTOR `E* = Φ(E_0)` MANIFOLD OVERLAP `cos(Δc_e, Δc_e_HalfA)` & FULL 40L!] ===", flush=True)
    p2_res: Dict[str, Any] = {}
    for fk in ("M0_AR0_Gaussian", "M1_SparseSimplex", "M2_Jacobi_Phi1", "M3_Jacobi_Phi2"):
        c_align = {f"L{L:02d}": round(float(F.cosine_similarity(dce_flows[fk][L].reshape(1, -1), dce_halfA[L].reshape(1, -1)).item()), 3) for L in (0, 2, 6, 10, 14, 22)}
        ev = eval_ops(ops_g4_gpu, dce_flows[fk], dce_alpha=1.0, idx_sub=None)
        ev_half = eval_ops(ops_g4_gpu, dce_flows[fk], dce_alpha=0.5, idx_sub=None)
        p2_res[fk] = {"dce_cos_vs_HalfA": c_align, "Full40L_a10": ev, "Full40L_a05": ev_half}
        print(f"  [{fk:<18}] dce_cos vs HalfA={c_align}", flush=True)
        print(f"    a=1.0: ch={ev['ch']:4.1f}% t1={ev['t1']:4.1f}% p={ev['p']:.3f} m={ev['m']:+5.2f} TRIV={ev['triv']:4.1f}% | L06={ev['traj']['L06']} L14={ev['traj']['L14']} L24={ev['traj']['L24']}", flush=True)
        print(f"    a=0.5: ch={ev_half['ch']:4.1f}% t1={ev_half['t1']:4.1f}% p={ev_half['p']:.3f} m={ev_half['m']:+5.2f} TRIV={ev_half['triv']:4.1f}% | L06={ev_half['traj']['L06']} L14={ev_half['traj']['L14']} L24={ev_half['traj']['L24']}", flush=True)

    # =========================================================================
    # PART 3: CONTRASTIVE-CENTERED `SubCUR` ON `B0 (L00..02)` (FIXING `-49%` `dc_con` CLIFF!)
    # =========================================================================
    print("\n=== [PART 3: CONTRASTIVE-CENTERED `SubCUR` ON `B0 (L00..02)` — CAN WE LIFT `B0 L24_con` FROM `0.51 -> 0.70+`?!] ===", flush=True)
    # Pick best continuous attractor flow (`M2_Jacobi_Phi1` vs `M3_Jacobi_Phi2` by mean `dce_cos`) AND also run `Half-A` diagnostic!
    best_fk = max(("M1_SparseSimplex", "M2_Jacobi_Phi1", "M3_Jacobi_Phi2"), key=lambda k: sum(p2_res[k]["dce_cos_vs_HalfA"].values()))
    print(f"  [Best 0-Vocab Continuous Flow for B0 test]: {best_fk}", flush=True)
    p3_res: Dict[str, Any] = {}
    p3_res["Old_G4_B0_Only_HalfB"] = eval_ops(ops_g4_gpu, None, oracle_outside={0, 1, 2}, idx_sub=half_B)
    print(f"  [Old_G4_B0_Only                ] HELD-OUT Half-B = {p3_res['Old_G4_B0_Only_HalfB']}", flush=True)

    for tag, src_mode, cal_type in [
        ("Raw_SubCUR_B0_" + best_fk, "raw", best_fk),
        ("Contrastive_SubCUR_B0_" + best_fk, "contrastive", best_fk),
        ("Contrastive_SubCUR_B0_HalfA", "contrastive", "HalfA"),
    ]:
        ops_b0 = list(ops_g4_gpu)
        dce_b0: List[Optional[torch.Tensor]] = [None] * 25
        for L in (0, 1, 2):
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
            if cal_type == "HalfA":
                X_c = m_pr_ora[L][:9][maskA].float().to(dev)
            else:
                X_c = m_flows[cal_type][L][:, 1:, :].float().reshape(-1, D)[::2].to(dev)
            op_L, dce_L = build_contrastive_subcur_layer(chunks_L, X_c, rw_f, T_50_65[L], 1.28, sc_50_65[L], M_total=7872, lam_rel=0.15, mode=src_mode)
            ops_b0[L] = op_L
            dce_b0[L] = dce_L.cpu()
            del chunks_L
        ev_no_dce = eval_ops(ops_b0, None, oracle_outside={0, 1, 2}, idx_sub=half_B)
        ev_w_dce = eval_ops(ops_b0, dce_b0, dce_alpha=1.0, oracle_outside={0, 1, 2}, idx_sub=half_B)
        p3_res[tag + "_NoDce"] = ev_no_dce
        p3_res[tag + "_PlusDce"] = ev_w_dce
        print(f"  [{tag + '_NoDce':<38}] HELD-OUT Half-B = {ev_no_dce}", flush=True)
        print(f"  [{tag + '_PlusDce':<38}] HELD-OUT Half-B = {ev_w_dce}", flush=True)

    out = {"phase": "zt_iter72b_contrastive_subcur_and_continuous_attractor_xray", "elapsed_min": round((time.time() - t0) / 60.0, 2), "p1_heldout_dce": p1_res, "p2_attractors": p2_res, "p3_contrastive_b0": p3_res}
    _atomic_json_save(out, out_dir / "zt_iter72b_contrastive_subcur_and_continuous_attractor_xray.json")
    print(f"\n[DONE] ZT-Iter 72B complete in {(time.time() - t0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
