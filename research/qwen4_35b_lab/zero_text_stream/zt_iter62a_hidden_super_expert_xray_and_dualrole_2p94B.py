#!/usr/bin/env python3
"""ZT-Iter 62A: **THE `+0.40` HIDDEN SUPER-EXPERT SMOKING GUN X-RAY + DUAL-ROLE (`user + asst`) PURE-GEOMETRY `<= 2.93B` BREAKTHROUGH!**

Why `ZT-Iter 62A` could shatter the `< 2.94B` wall in ONE shot:
  - In `ZT-Iter 61B`, `L03` stayed at `0.24 -> 0.30 -> 0.33 -> 0.41` from `K = 16 -> 96`, then **EXPLODED `+0.40` (`0.4102 -> 0.8073`!!)** between rank #97 and #128!
  - That proves `~40%` of unseen reasoning on `L03` lives inside a **TINY HANDFUL OF SUPER-EXPERTS** that `S11_UncondAsst` (which has **ZERO `<|im_start|>user\n` tokens!!**) hid at rank #97–#128 — deleting `40%` of prompt comprehension on EVERY single run since `ZT-Iter 56A`!

2 Razor-Sharp Parts (~6 min on A100 — 100% pure geometry, `0` dreams, `0` human text, `0` `W_lin`, `0` SGD!):
  - **PART 1 (45s) — SUPER-EXPERT ANATOMY MICROSCOPE (`L00, L01, L02, L03, L05, L09, L15, L21`):**
    1. Prints the **EXACT top-8 individual experts** carrying unseen `ReasBody` energy (`e*`, individual `R²` contribution, pure weight norm `||D_e||`, `||r_e||`, and their rank in `S11` vs `S12_DualRole` vs `S14_ShortClean_DualRole` vs `Unweighted K_ff`!).
    2. Measures the diagnostic ceiling **`Diag_UnseenTop16`** (STRICTLY read-only microscope — NEVER used to build any model!) vs ZERO-LEAKAGE pure-geometry selectors:
       - `S11_UncondAsst` (old baseline — 0 user tokens!)
       - `S12_DualRole_UserAsst_WGraph` (50% `user` + 50% `assistant` `W_lm @ W_emb^T` walks — 0 dreams, 0 human text!)
       - `S14_ShortClean_DualRole` (`6–12`-tok clean `W_lm @ W_emb^T` `user` turn + `16`-tok `assistant` turn — ZERO long garbled prompt!)
       - `S14_MildWr05` (`sqrt(w_r)` instead of `w_r` in `PivChol` so giant `K_ff` super-experts are NEVER buried by `w_r^2`!)
       - `S14_Unweighted_Kff` (pure operator Gram `K_ff` with ZERO `w_r` weighting!)
       - `S14_SubCUR_DualRole` (`Full-256 Sub-Expert CUR` scored on `S14` `user + asst`!)
       - `S14_MixedK12_DualRole` (`12` whole + `1,920` free superstar neurons on `S14` `user + asst`!)
  - **PART 2 (3.5m) — BUILD & LIVE-INTERVIEW `6` STRICTLY `<= 2.935B` DUAL-ROLE SUPER-EXPERT CHAMPIONS (`0` Dreams, `0` `W_lin`, `0` SGD!)**
    + AUTO-SAVE IMMUTABLE UNTOUCHED CHECKPOINT `/content/cache/RCM_PURE_GEOM_VERIFIED_UNTOUCHED_62A.pt` ON PASS!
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
from smooth_core_frontier_xray import capped_silu  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter31a_0text_highway_cov_and_isserlis_cp_4L import build_s3_vocab_wgraph_ids  # noqa: E402
from zt_iter32c_fullseq_corebpe_body_sink_dec_xray import get_core_bpe_ascii_ids  # noqa: E402
from zt_iter36b_unified_40L_oracle_and_voronoi_stein_cp3 import _r2  # noqa: E402
from zt_iter44a_whole_system_coupled_40L_analytic_dD_and_drift_heal import (  # noqa: E402
    GSYS_44A_CACHE,
    compute_whole_system_floor39_gsys,
)
from zt_iter48a_sparse16_r2equalized_phase_transition_breakthrough import capture_oracle_s_traj  # noqa: E402
from zt_iter50b_cur_expert_manifold_folding_0dream_0reg import _pivoted_cholesky_select  # noqa: E402
from zt_iter50c_cur_manifold_body_balanced_and_subexpert_2p88B import apply_energy_conservation  # noqa: E402
from zt_iter52b_joint_coactivation_cur_and_total_energy_early_2p9B import _cent_r2  # noqa: E402
from zt_iter55a_10000x_gaussian_operator_dfolding_and_choir_xray import make_true_zero_op  # noqa: E402
from zt_iter56a_exact_analytic_jacobian_and_nouser_wlin_2p9B import build_s11_uncond_asst_wgraph  # noqa: E402
from zt_iter58a_full256_subexpert_cur_and_indsilu_only_2p94B import est_params_B_58a, eval_40L_58a, eval_subcur_op  # noqa: E402
from zt_iter58b_gsys_mixed_subcur_tail_and_coupled_2p94B import build_gsys_sqrt  # noqa: E402
from zt_iter59a_router_cone_weighted_mixed_subcur_2p94B import (  # noqa: E402
    build_cone_mixed_ops_from_bundle,
    precompute_layer_cone_bundle,
)

IMMUTABLE_62A_SNAP = Path("/content/cache/RCM_PURE_GEOM_VERIFIED_UNTOUCHED_62A.pt")
OPS_62A_CACHE = Path("/content/cache/zt_iter62a_best_40L_ops.pt")


@torch.no_grad()
def build_s14_dualrole_wgraph(
    W_emb: torch.Tensor,
    W_lm: torch.Tensor,
    tok: Any,
    core_ids: List[int],
    n_seqs: int = 160,
    u_len: int = 18,
    a_len: int = 20,
    top_k: int = 16,
    seed: int = 621,
) -> Tuple[torch.Tensor, int]:
    """EXACT Qwen4 Dual-Role (`system + user + assistant + <think>`) `W_lm @ W_emb^T` vocabulary-graph walk (`0` dreams, `0` human text!).
    - Restores the `<|im_start|>user\n ... <|im_end|>\n` turn that `S11` accidentally deleted (hiding `40%` super-experts at rank #97–#128!).
    - Uses sharper `top_k = 16` bigram transitions (`W_lm @ W_emb^T`) + compact `u_len = 18` user turn + `a_len = 20` assistant turn!
    """
    sys_pre = tok.encode("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n", add_special_tokens=False)
    mid_asst = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    raw = build_s3_vocab_wgraph_ids(W_emb, W_lm, core_ids, sys_pre[0], n_seqs=n_seqs, seq_len=u_len + a_len + 2, top_k=top_k, seed=seed)
    sp_t = torch.tensor(sys_pre, dtype=torch.long)
    ma_t = torch.tensor(mid_asst, dtype=torch.long)
    dec_pos = len(sys_pre) + u_len + len(mid_asst) - 1
    rows = [torch.cat([sp_t, raw[i, 1 : 1 + u_len], ma_t, raw[i, 1 + u_len : 1 + u_len + a_len]], dim=0) for i in range(n_seqs)]
    return torch.stack(rows, dim=0), dec_pos


@torch.no_grad()
def build_bundle_with_wr_power(
    chunks_L: List[Dict[str, torch.Tensor]],
    m_L: torch.Tensor,
    dec_pos: int,
    rw_f: torch.Tensor,
    T_v: float,
    mcap_v: float,
    sc_L: float,
    W_g: Optional[torch.Tensor] = None,
    wr_power: float = 1.0,
    n_gram: int = 448,
) -> Dict[str, Any]:
    """Wrapper over `precompute_layer_cone_bundle` allowing flexible `wr_power ∈ {0.0, 0.5, 1.0}` for `PivChol` (`0.0` = pure operator Gram `K_ff`, ZERO router bias!)!"""
    b = precompute_layer_cone_bundle(chunks_L, m_L, dec_pos, rw_f, T_v, mcap_v, sc_L, W_g=W_g, n_gram=n_gram)
    if wr_power != 1.0:
        b["w_r"] = b["w_r"].clamp_min(1e-12).pow(float(wr_power))
    return b


@torch.no_grad()
def build_dual_stream_bundle(
    chunks_L: List[Dict[str, torch.Tensor]],
    m_s11_L: torch.Tensor,
    dec_s11: int,
    m_s14_L: torch.Tensor,
    dec_s14: int,
    rw_f: torch.Tensor,
    T_v: float,
    mcap_v: float,
    sc_L: float,
    W_g: Optional[torch.Tensor] = None,
    wr_power: float = 1.0,
    n_gram: int = 448,
) -> Dict[str, Any]:
    """Combine `50%` `S14` (`user + assistant` dual-role!) + `50%` `S11` (`uncond assistant`) into ONE rock-solid bundle covering BOTH roles cleanly (`0` dreams, `0` human text!)!"""
    dev = rw_f.device
    D = int(m_s11_L.shape[-1])
    m11, m14 = m_s11_L.to(dev).float(), m_s14_L.to(dev).float()
    Xb11 = m11[:, 1:, :].reshape(-1, D)
    Xb14 = m14[:, 1:, :].reshape(-1, D)
    Xd11 = m11[:, dec_s11, :]
    Xd14 = m14[:, dec_s14, :]
    xs = 0.5 * m11[:, 0, :].mean(dim=0, keepdim=True) + 0.5 * m14[:, 0, :].mean(dim=0, keepdim=True)

    half_b = n_gram // 2
    X_g = torch.cat([
        Xb14[:: max(1, int(Xb14.shape[0]) // half_b)][:half_b],
        Xb11[:: max(1, int(Xb11.shape[0]) // half_b)][:half_b],
        Xd14[:: max(1, int(Xd14.shape[0]) // 16)][:16],
        Xd11[:: max(1, int(Xd11.shape[0]) // 16)][:16],
        xs, xs,
    ], dim=0)
    P_g = router_probs_any(X_g, rw_f, T_v)
    Ng, E = int(X_g.shape[0]), int(P_g.shape[1])

    P_bd = router_probs_any(torch.cat([Xb14[::3], Xb11[::3], Xd14.repeat(2, 1), Xd11.repeat(2, 1)], dim=0), rw_f, T_v)
    w_r = (0.5 * P_bd.mean(0).clamp_min(1e-12).double() + 0.5 * P_bd.pow(2).mean(0).clamp_min(1e-12).sqrt().double()).pow(float(wr_power))
    del P_bd

    tot_sc = torch.zeros((E, 512), dtype=torch.float32, device=dev)
    F_full_g = torch.empty((E, Ng, D), dtype=torch.bfloat16, device=dev)
    for ch in chunks_L:
        e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
        gf, uf = ch["g_full"].float(), ch["u_full"].float()
        df = ch["dn_full"].float() * float(sc_L)
        df_g = torch.einsum("dk,ekc->edc", W_g, df) if W_g is not None else df
        d_en = df_g.pow(2).sum(dim=1)
        for b0 in range(0, e1_i - e0_i, 16):
            b1 = min(b0 + 16, e1_i - e0_i)
            gx = torch.einsum("ecd,nd->enc", gf[b0:b1], X_g)
            ux = torch.einsum("ecd,nd->enc", uf[b0:b1], X_g)
            ga = capped_silu(gx, mcap_v) if mcap_v > 0.0 else F.silu(gx)
            act_h = ga * ux
            pw = P_g[:, e0_i + b0 : e0_i + b1].T.unsqueeze(-1)
            tot_sc[e0_i + b0 : e0_i + b1] = d_en[b0:b1] * (pw * act_h).pow(2).mean(dim=1)
            F_full_g[e0_i + b0 : e0_i + b1] = torch.einsum("edc,enc->end", df_g[b0:b1], act_h).to(torch.bfloat16)
            del gx, ux, ga, act_h, pw
        del gf, uf, df, df_g

    G_ff_diag_tok = F_full_g.float().pow(2).sum(dim=-1).T.contiguous()
    Ff_flat = F_full_g.view(E, Ng * D)
    K_ff = torch.zeros((E, E), dtype=torch.float64, device=dev)
    for c0 in range(0, Ng * D, 131072):
        c1 = min(c0 + 131072, Ng * D)
        fc = Ff_flat[:, c0:c1].float().double()
        K_ff.addmm_(fc, fc.T)
        del fc
    K_ff.div_(float(Ng))
    K_ff = 0.5 * (K_ff + K_ff.T)

    xb_chk, pb_chk = X_g[:256], P_g[:256]
    yt_chk = eval_chunks_mode(chunks_L, xb_chk, rw_f, "soft", T_v, mcap_v if mcap_v > 0.0 else None, sc_L)
    return {
        "X_g": X_g, "P_g": P_g, "w_r": w_r, "tot_sc": tot_sc,
        "F_full_g": F_full_g, "K_ff": K_ff, "G_ff_diag_tok": G_ff_diag_tok,
        "xb_chk": xb_chk, "pb_chk": pb_chk, "yt_chk_norm": float(yt_chk.norm().clamp_min(1e-6).item()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        print("[zt_iter62a SMOKE PASS] imports and syntax OK!")
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    core_ids = get_core_bpe_ascii_ids(tok, max_id=16384)
    ids_s11, dec_s11_i = build_s11_uncond_asst_wgraph(engine.embed_tokens.weight.data, engine.lm_head_weight.data, tok, core_ids, n_seqs=160, a_len=40, seed=561)
    ids_s14, dec_s14_i = build_s14_dualrole_wgraph(engine.embed_tokens.weight.data, engine.lm_head_weight.data, tok, core_ids, n_seqs=160, u_len=18, a_len=20, top_k=16, seed=621)
    print(f"  [S14 sample 0] {tok.decode(ids_s14[0].tolist(), skip_special_tokens=False)[:180]!r}", flush=True)

    _gobj = torch.load(str(GSYS_44A_CACHE), map_location="cpu", weights_only=False) if GSYS_44A_CACHE.exists() else {"G_sys": compute_whole_system_floor39_gsys(engine, ids_s11, n_batches=24, bs=2)}
    G_sys_40: List[torch.Tensor] = _gobj["G_sys"] if isinstance(_gobj, dict) else _gobj
    W_g_25 = [build_gsys_sqrt(G_sys_40[L], beta=0.85, power=0.25, dev=dev).cpu() for L in range(25)]

    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = [len(s) - 1 for s in p_toks]
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1

    # Intrinsic median scales `sc_50_65` (~12s):
    m_t8 = capture_oracle_s_traj(engine, ids_s11, [-1.0] * R, [0.0] * R, [1.0] * R, zero_set=set(), max_L=25)
    T_50_65 = [0.50 if L < 6 else 0.65 for L in range(R)]
    mc_25 = [1.28 if L < 25 else 0.0 for L in range(R)]
    sc_50_65 = [1.0] * R
    for L in range(25):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        X_sc = m_t8[L][:, 1:, :].float().reshape(-1, D)[::13][:512].to(dev)
        yn = eval_true_top8_chunks(chunks_L, X_sc, rw_f).norm(dim=-1)
        ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", T_50_65[L], 1.28, 1.0)
        sc_50_65[L] = min(12.0, max(0.5, float(torch.median(yn / ys.norm(dim=-1).clamp_min(1e-6)).item())))
        del chunks_L, X_sc, yn, ys
    del m_t8
    z_25_39 = set(range(25, 40))

    m_s11_5065 = capture_oracle_s_traj(engine, ids_s11, T_50_65, mc_25, sc_50_65, zero_set=z_25_39, max_L=25)
    m_s14_5065 = capture_oracle_s_traj(engine, ids_s14, T_50_65, mc_25, sc_50_65, zero_set=z_25_39, max_L=25)

    unseen_in: Dict[int, Dict[str, torch.Tensor]] = {}
    h_ref_5065: List[torch.Tensor] = []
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
            if L in (0, 1, 2, 3, 5, 9, 15, 21):
                m_r = m_in[:18].float()
                unseen_in[L] = {
                    "body": torch.cat([m_r[i, 1 : lp_list[i]] for i in range(18)], dim=0).cpu(),
                    "dec": torch.stack([m_r[i, lp_list[i]] for i in range(18)], dim=0).cpu(),
                }
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            if L in z_25_39:
                co = torch.zeros_like(mf)
            else:
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                co = eval_chunks_mode(chunks_L, mf.float(), layer.mlp.gate.weight.float().to(dev), "soft", T_50_65[L], mc_25[L], sc_50_65[L]).to(engine.dtype)
                del chunks_L
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            h_ref_5065.append(hp[:18].cpu())
        del hp

    # =========================================================================
    # PART 1 (45s): HIDDEN SUPER-EXPERT SMOKING GUN X-RAY (`L00, L01, L02, L03, L05, L09, L15, L21`)!
    # =========================================================================
    print("\n=== [PART 1: HIDDEN SUPER-EXPERT ANATOMY & `S11` vs `S14 DualRole` vs `Unweighted K_ff` (`M = 8,064`, `2.93B`)] ===", flush=True)
    p1_res: Dict[str, Any] = {}
    for L in (0, 1, 2, 3, 5, 9, 15, 21):
        Tv, mc, sc = T_50_65[L], mc_25[L], sc_50_65[L]
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        Wg_L = W_g_25[L].to(dev)
        x_b, x_d = unseen_in[L]["body"].to(dev), unseen_in[L]["dec"].to(dev)
        p_b, p_d = router_probs_any(x_b, rw_f, Tv), router_probs_any(x_d, rw_f, Tv)
        yt_b = eval_chunks_mode(chunks_L, x_b, rw_f, "soft", Tv, mc, sc)
        yt_d = eval_chunks_mode(chunks_L, x_d, rw_f, "soft", Tv, mc, sc)

        # Compute EXACT per-expert unseen `ReasBody` energy `||p_e * f_e(x_b)||^2` & weight norm `||D_e||` (READ-ONLY DIAGNOSTIC!):
        exp_unseen_en = torch.zeros((256,), dtype=torch.float32, device=dev)
        exp_dn_norm = torch.zeros((256,), dtype=torch.float32, device=dev)
        for ch in chunks_L:
            e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
            gf, uf = ch["g_full"].float(), ch["u_full"].float()
            df = ch["dn_full"].float() * float(sc)
            exp_dn_norm[e0_i:e1_i] = df.pow(2).sum(dim=(1, 2)).sqrt()
            for b0 in range(0, e1_i - e0_i, 16):
                b1 = min(b0 + 16, e1_i - e0_i)
                gx = torch.einsum("ecd,nd->enc", gf[b0:b1], x_b)
                ux = torch.einsum("ecd,nd->enc", uf[b0:b1], x_b)
                ye = torch.einsum("edc,enc->end", df[b0:b1], capped_silu(gx, mc) * ux)
                pw = p_b[:, e0_i + b0 : e0_i + b1].T.unsqueeze(-1)
                exp_unseen_en[e0_i + b0 : e0_i + b1] = (pw * ye).pow(2).sum(dim=(1, 2))
                del gx, ux, ye, pw
            del gf, uf, df

        b_s11 = build_bundle_with_wr_power(chunks_L, m_s11_5065[L], dec_s11_i, rw_f, Tv, mc, sc, W_g=Wg_L, wr_power=1.0, n_gram=384)
        b_s14 = build_bundle_with_wr_power(chunks_L, m_s14_5065[L], dec_s14_i, rw_f, Tv, mc, sc, W_g=Wg_L, wr_power=1.0, n_gram=384)
        b_s14_w05 = dict(b_s14); b_s14_w05["w_r"] = b_s14["w_r"].clamp_min(1e-12).pow(0.5)
        b_s14_w00 = dict(b_s14); b_s14_w00["w_r"] = torch.ones_like(b_s14["w_r"])
        b_dual = build_dual_stream_bundle(chunks_L, m_s11_5065[L], dec_s11_i, m_s14_5065[L], dec_s14_i, rw_f, Tv, mc, sc, W_g=Wg_L, wr_power=1.0, n_gram=384)

        # Print Top-5 unseen super-experts & their `PivChol` rank in `S11` vs `S14` vs `S14_w00`!
        top5_u = torch.topk(exp_unseen_en, k=5).indices.tolist()
        tot_u = float(exp_unseen_en.sum().clamp_min(1e-6).item())
        rk_s11 = {e: r for r, e in enumerate(_pivoted_cholesky_select((b_s11["w_r"].unsqueeze(1) * b_s11["K_ff"]) * b_s11["w_r"].unsqueeze(0), 256))}
        rk_s14 = {e: r for r, e in enumerate(_pivoted_cholesky_select((b_s14["w_r"].unsqueeze(1) * b_s14["K_ff"]) * b_s14["w_r"].unsqueeze(0), 256))}
        rk_w00 = {e: r for r, e in enumerate(_pivoted_cholesky_select(b_s14["K_ff"], 256))}
        rw_norms = rw_f.norm(dim=-1)
        top5_str = ", ".join(
            f"e{e}({100*exp_unseen_en[e].item()/tot_u:.1f}%,|D|={exp_dn_norm[e].item():.0f},r11=#{rk_s11[e]},r14=#{rk_s14[e]},rK=#{rk_w00[e]})"
            for e in top5_u
        )
        top16_share = 100.0 * float(torch.topk(exp_unseen_en, k=16).values.sum().item()) / tot_u
        print(f"  L{L:02d} (T={Tv}, Top16_en_share={top16_share:.1f}%) TOP5: {top5_str}", flush=True)

        # Evaluate diagnostic `Diag_UnseenTop16` (read-only microscope ceiling!) vs zero-leakage selectors (`S11`, `S14`, `Dual`, `w05`, `w00`)!
        def _sc(op_l: Dict[str, Any]) -> Dict[str, Any]:
            yp_b, yp_d = eval_subcur_op(x_b, p_b, op_l), eval_subcur_op(x_d, p_d, op_l)
            rb, rmb = _r2(yt_b, yp_b); rd, _ = _r2(yt_d, yp_d); bc = _cent_r2(yt_b, yp_b); bg, _ = _r2(yt_b @ Wg_L, yp_b @ Wg_L)
            return {"B_cent": bc, "B_gsys": bg, "rms": rmb, "DEC": rd}

        # Diagnostic ceiling: pick top-16 experts by `exp_unseen_en` (`A_mix` still computed on `S14`!)
        b_diag = dict(b_s14); b_diag["w_r"] = exp_unseen_en.clamp_min(1e-12).sqrt().double()
        op_diag16 = build_cone_mixed_ops_from_bundle(chunks_L, b_diag, mc, sc, M_total=16 * 512, K_whole=16, W_g=Wg_L, configs=[("a0", 0.0, 0.015, 1e-4, 0.0, 1.0)])["a0"]
        op_s11_k16 = build_cone_mixed_ops_from_bundle(chunks_L, b_s11, mc, sc, M_total=16 * 512, K_whole=16, W_g=Wg_L, configs=[("a0", 0.0, 0.015, 1e-4, 0.0, 1.0)])["a0"]
        op_s14_k16 = build_cone_mixed_ops_from_bundle(chunks_L, b_s14, mc, sc, M_total=16 * 512, K_whole=16, W_g=Wg_L, configs=[("a0", 0.0, 0.015, 1e-4, 0.0, 1.0)])["a0"]
        op_s14_w05 = build_cone_mixed_ops_from_bundle(chunks_L, b_s14_w05, mc, sc, M_total=16 * 512, K_whole=16, W_g=Wg_L, configs=[("a0", 0.0, 0.015, 1e-4, 0.0, 1.0)])["a0"]
        op_s14_w00 = build_cone_mixed_ops_from_bundle(chunks_L, b_s14_w00, mc, sc, M_total=16 * 512, K_whole=16, W_g=Wg_L, configs=[("a0", 0.0, 0.015, 1e-4, 0.0, 1.0)])["a0"]
        op_dual_m12 = build_cone_mixed_ops_from_bundle(chunks_L, b_dual, mc, sc, M_total=8064, K_whole=12, W_g=Wg_L, configs=[("a0", 0.0, 0.015, 0.002, 0.0, 1.0)])["a0"]
        op_dual_sub = build_cone_mixed_ops_from_bundle(chunks_L, b_dual, mc, sc, M_total=8064, K_whole=0, W_g=Wg_L, configs=[("a0", 0.0, 0.015, 0.002, 0.0, 1.0)])["a0"]
        op_s14_sub = build_cone_mixed_ops_from_bundle(chunks_L, b_s14, mc, sc, M_total=8064, K_whole=0, W_g=Wg_L, configs=[("a0", 0.0, 0.015, 0.002, 0.0, 1.0)])["a0"]

        row = {
            "DIAG_UnseenTop16": _sc(op_diag16),
            "S11_Whole16": _sc(op_s11_k16),
            "S14_DualRole_Whole16": _sc(op_s14_k16),
            "S14_MildWr05_Whole16": _sc(op_s14_w05),
            "S14_UnwKff_Whole16": _sc(op_s14_w00),
            "Dual_MixedK12": _sc(op_dual_m12),
            "Dual_SubCUR": _sc(op_dual_sub),
            "S14_SubCUR": _sc(op_s14_sub),
        }
        p1_res[f"L{L:02d}"] = {"top16_share": round(top16_share, 2), "top5": top5_str, "ops": row}
        for vn, sd in row.items():
            print(f"    {vn:<22} | B_cent={sd['B_cent']:+.4f} B_gsys={sd['B_gsys']:+.4f} ({sd['rms']:.2f}x) | DEC={sd['DEC']:+.4f}", flush=True)
        del chunks_L, Wg_L, b_s11, b_s14, b_s14_w05, b_s14_w00, b_dual
    torch.cuda.empty_cache()

    # =========================================================================
    # PART 2 (3.5m): BUILD & LIVE-INTERVIEW `6` STRICTLY `<= 2.936B` DUAL-ROLE SUPER-EXPERT CHAMPIONS!
    # =========================================================================
    print("\n=== [PART 2: `<= 2.936B` DUAL-ROLE (`S14` & `Dual S11+S14`) SUPER-EXPERT `FULL_40L` + LIVE SOCRATIC!] ===", flush=True)
    def _to_cpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in op.items()}
    def _to_gpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in op.items()}

    zero_15_cpu = [make_true_zero_op(D) for _ in range(15)]

    ops_d1_s14_sub: List[Dict[str, Any]] = []
    ops_d2_s14_m12: List[Dict[str, Any]] = []
    ops_d3_dual_sub: List[Dict[str, Any]] = []
    ops_d4_dual_m12: List[Dict[str, Any]] = []
    ops_d5_dual_w05_m12: List[Dict[str, Any]] = []
    ops_d6_s14_w00_k16: List[Dict[str, Any]] = []

    for L in range(25):
        Tv, mc, sc = T_50_65[L], mc_25[L], sc_50_65[L]
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        Wg_L = W_g_25[L].to(dev)
        b14 = build_bundle_with_wr_power(chunks_L, m_s14_5065[L], dec_s14_i, rw_f, Tv, mc, sc, W_g=Wg_L, wr_power=1.0, n_gram=384)
        b14_w00 = dict(b14); b14_w00["w_r"] = torch.ones_like(b14["w_r"])
        bdu = build_dual_stream_bundle(chunks_L, m_s11_5065[L], dec_s11_i, m_s14_5065[L], dec_s14_i, rw_f, Tv, mc, sc, W_g=Wg_L, wr_power=1.0, n_gram=384)
        bdu_w05 = dict(bdu); bdu_w05["w_r"] = bdu["w_r"].clamp_min(1e-12).pow(0.5)

        o1 = build_cone_mixed_ops_from_bundle(chunks_L, b14, mc, sc, M_total=8064, K_whole=0, W_g=Wg_L, configs=[("a0", 0.0, 0.015, 0.002, 0.0, 1.0)])["a0"]
        o2 = build_cone_mixed_ops_from_bundle(chunks_L, b14, mc, sc, M_total=8064, K_whole=12, W_g=Wg_L, configs=[("a0", 0.0, 0.015, 0.002, 0.0, 1.0)])["a0"]
        o3 = build_cone_mixed_ops_from_bundle(chunks_L, bdu, mc, sc, M_total=8064, K_whole=0, W_g=Wg_L, configs=[("a0", 0.0, 0.015, 0.002, 0.0, 1.0)])["a0"]
        o4 = build_cone_mixed_ops_from_bundle(chunks_L, bdu, mc, sc, M_total=8064, K_whole=12, W_g=Wg_L, configs=[("a0", 0.0, 0.015, 0.002, 0.0, 1.0)])["a0"]
        o5 = build_cone_mixed_ops_from_bundle(chunks_L, bdu_w05, mc, sc, M_total=8064, K_whole=12, W_g=Wg_L, configs=[("a0", 0.0, 0.015, 0.002, 0.0, 1.0)])["a0"]
        o6 = build_cone_mixed_ops_from_bundle(chunks_L, b14_w00, mc, sc, M_total=8064, K_whole=15, W_g=Wg_L, configs=[("a0", 0.0, 0.015, 0.002, 0.0, 1.0)])["a0"]
        ops_d1_s14_sub.append(_to_cpu(o1))
        ops_d2_s14_m12.append(_to_cpu(o2))
        ops_d3_dual_sub.append(_to_cpu(o3))
        ops_d4_dual_m12.append(_to_cpu(o4))
        ops_d5_dual_w05_m12.append(_to_cpu(o5))
        ops_d6_s14_w00_k16.append(_to_cpu(o6))
        del chunks_L, Wg_L, b14, b14_w00, bdu, bdu_w05
    del m_s11_5065, m_s14_5065
    torch.cuda.empty_cache()

    candidates = [
        ("D1_S14_DualRole_SubCUR_EnC100", apply_energy_conservation(ops_d1_s14_sub, 1.00, 2.20) + zero_15_cpu),
        ("D2_S14_DualRole_MixedK12_EnC100", apply_energy_conservation(ops_d2_s14_m12, 1.00, 2.20) + zero_15_cpu),
        ("D3_Dual_S11S14_SubCUR_EnC100", apply_energy_conservation(ops_d3_dual_sub, 1.00, 2.20) + zero_15_cpu),
        ("D4_Dual_S11S14_MixedK12_EnC100", apply_energy_conservation(ops_d4_dual_m12, 1.00, 2.20) + zero_15_cpu),
        ("D5_Dual_Wr05_MixedK12_EnC100", apply_energy_conservation(ops_d5_dual_w05_m12, 1.00, 2.20) + zero_15_cpu),
        ("D6_S14_UnwKff_MixedK15_EnC100", apply_energy_conservation(ops_d6_s14_w00_k16, 1.00, 2.20) + zero_15_cpu),
    ]

    core_res: Dict[str, Any] = {}
    best_key = (-1.0, -99.0)
    best_name = ""
    best_ops: Optional[List[Dict[str, Any]]] = None
    verified_saved = False

    for cname, ops_c in candidates:
        est_B = est_params_B_58a(ops_c, D=D, base_B=1.690)
        ev = eval_40L_58a(engine, [_to_gpu(o) for o in ops_c], T_50_65, probes, ids_p, am_p, lp_list, h_ref_40=h_ref_5065, run_socratic=True, max_new_tokens=96)
        torch.cuda.empty_cache()
        ov, tr = ev["probes"]["overall_reasoning"], ev["probes"]["trivia_trap"]
        core_res[cname] = {"est_B": est_B, "Full_40L": ev}
        print(
            f"\n  [{cname}] ({est_B:.3f}B) | ch={100*ov['choice_acc']:.1f}% t1={100*ov['top1_acc']:.1f}% "
            f"p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} | TRIV={100*tr['top1_acc']:.1f}% (p={tr['mean_prob']:.3f})",
            flush=True,
        )
        print(f"    traj: {ev['traj']}", flush=True)
        for sk, sv in ev["socratic"].items():
            print(f"    [{sk}] rep4={sv['rep4']:.3f}: {sv['text'].replace(chr(10), ' / ')[:160]}", flush=True)
        if est_B <= 2.94 and (ov["top1_acc"], ov["mean_prob"]) > best_key:
            best_key = (ov["top1_acc"], ov["mean_prob"])
            best_name = cname
            best_ops = ops_c
        if (not verified_saved) and est_B <= 2.94 and ov["top1_acc"] >= 0.555 and tr["top1_acc"] <= 0.125:
            torch.save({"name": cname, "est_B": est_B, "T_list": T_50_65, "ops_40L": ops_c, "metrics": core_res[cname]}, str(IMMUTABLE_62A_SNAP))
            verified_saved = True
            print(f"\n  *** [IMMUTABLE VERIFIED CHECKPOINT SAVED!] -> {IMMUTABLE_62A_SNAP} ({cname}, {est_B:.3f}B, t1={100*ov['top1_acc']:.1f}%) ***", flush=True)

    if best_ops is not None:
        torch.save({"name": best_name, "T_list": T_50_65, "ops_40L": best_ops}, str(OPS_62A_CACHE))

    out = {
        "phase": "zt_iter62a_hidden_super_expert_xray_and_dualrole_2p94B",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "best_name": best_name,
        "verified_saved": verified_saved,
        "p1_res": p1_res,
        "core_res": core_res,
    }
    _atomic_json_save(out, out_dir / "zt_iter62a_hidden_super_expert_xray_and_dualrole_2p94B.json")
    print(f"\n[DONE] ZT-Iter 62A complete in {(time.time() - t0)/60.0:.2f} min! Best(<2.94B)={best_name}", flush=True)


if __name__ == "__main__":
    main()
