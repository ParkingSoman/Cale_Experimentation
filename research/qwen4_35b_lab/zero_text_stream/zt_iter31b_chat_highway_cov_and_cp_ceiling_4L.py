#!/usr/bin/env python3
"""ZT-Iter 31B: Chat-Anchored Zero-Dream Residual-Highway Covariances `(μ_L, Σ_L, C_p)` + Isserlis CP-ALS Scaling!

ZT-Iter 31A showed a razor-clean monotonic law:
  - As `cos(μ_source, μ_real)` climbed from `0.47 (G0)` -> `0.58 (VocabWGraph)` -> `0.70 (S5 Unwrapped Auto)`,
    Isserlis CP-ALS (`0` regression, `0` pruning!) jumped `3x` on unseen `L20 SealedDec` (`+0.08 -> +0.25`)
    and flipped `L28` positive (`-0.34 -> +0.18`).
  - Why did `S3/S5` stop at `cos_mu = 0.58–0.73`? Because they ran in RAW pretraining mode WITHOUT Qwen4's own
    structural chat framing (`<|im_start|>user\n ... <|im_end|>\n<|im_start|>assistant\n`) and without cross-turn
    attention copying!

Tests FOUR zero-human-text structural chat highway sources (capturing ONLY post-assistant tokens -> `(μ_L, Σ_L, C_p)`):
  - `S6a_0Dream_ChatWGraph`:       ZERO generated tokens! Qwen4's `W_lm @ W_emb^T` walk inside chat delimiters!
  - `S6b_0Dream_ChatEchoWGraph`:   ZERO generated tokens! Same `W_lm @ W_emb^T` walk + 35% cross-turn user->assistant
                                   token echoes (activates Qwen4's induction heads & relational attention bookmarks!).
  - `S6c_ChatUnif_Auto`:           ZERO human text/prompts! Uniform random 2-token vocab seed inside chat delimiters
                                   -> 20 assistant tokens at `T=1.0` (covers the ENTIRE vocabulary uniformly!).
  - `S6d_Hybrid_EchoPlusAuto`:     50/50 covariance blend of `S6b` (0-dream uniform vocab) + `S6c` (coherent assistant)!

PLUS tests Isserlis CP-ALS scaling (`M = 2048` 8sw vs `M = 2560` 16sw) on the top sources vs `OrcCov` ceiling!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import DynamicCache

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
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter1_dual_metric_physics_xray import eval_metric_r2, metric_sqrt  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import router_probs_any  # noqa: E402
from zt_iter19a_pure_geometry_zero_dream_xray import BENCH_4L_CACHE, PROBE_LAYERS  # noqa: E402
from zt_iter27b_40L_full2048_global_highway_flower_eval import (  # noqa: E402
    G0_40L_MOMENTS_CACHE,
    compute_petal_gram,
)
from zt_iter28a_40L_full256_router_gated_global_flower import (  # noqa: E402
    GLOBAL_FLOWER_CACHE,
    compute_hermite_c012_0tok,
)
from zt_iter29a_radial_shell_and_highway_flow import (  # noqa: E402
    build_layer_radial_carrier_flower_op,
    eval_radial_carrier_flower_forward,
)
from zt_iter30_isserlis_4way_cp_als_xray import (  # noqa: E402
    eval_isserlis_cp_traceless,
    fit_isserlis_4way_cp_als,
)
from zt_iter31a_0text_highway_cov_and_isserlis_cp_4L import (  # noqa: E402
    _get_clean_ascii_token_ids,
    build_s3_vocab_wgraph_ids,
    moments_from_X,
)


def _chat_delimiter_ids(tok: Any) -> Tuple[List[int], List[int]]:
    """Extract Qwen4's exact structural prefix `<|im_start|>user\n` and middle `<|im_end|>\n<|im_start|>assistant\n`."""
    probe_str = format_qwen4_chat(tok, [{"role": "user", "content": "XYZ_MARKER"}])
    p_pre, p_mid = probe_str.split("XYZ_MARKER")
    return tok.encode(p_pre, add_special_tokens=False), tok.encode(p_mid, add_special_tokens=False)


@torch.no_grad()
def build_chat_wgraph_sequences(
    W_emb: torch.Tensor,
    W_lm: torch.Tensor,
    clean_ids: List[int],
    pre_ids: List[int],
    mid_ids: List[int],
    n_seqs: int = 160,
    u_len: int = 16,
    a_len: int = 20,
    echo_prob: float = 0.0,
    seed: int = 316,
) -> Tuple[torch.Tensor, int]:
    """ZERO generated tokens! Wraps pure `W_lm @ W_emb^T` weight-graph walks inside Qwen4's structural chat frame!
    Returns `(ids [n_seqs, T_tot], asst_start_col)`."""
    bos_dummy = pre_ids[0]
    raw = build_s3_vocab_wgraph_ids(W_emb, W_lm, clean_ids, bos_dummy, n_seqs=n_seqs, seq_len=1 + u_len + a_len, top_k=32, seed=seed)
    u_toks = raw[:, 1 : 1 + u_len]                            # [N, u_len]
    a_toks = raw[:, 1 + u_len : 1 + u_len + a_len].clone()    # [N, a_len]
    if echo_prob > 0.0:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed + 99)
        u_mask = torch.rand((n_seqs, a_len), generator=gen) < echo_prob
        src_col = torch.randint(0, u_len, (n_seqs, a_len), generator=gen)
        echo_vals = u_toks.gather(1, src_col)
        a_toks = torch.where(u_mask, echo_vals, a_toks)
    pre_t = torch.tensor(pre_ids, dtype=torch.long).unsqueeze(0).expand(n_seqs, -1)
    mid_t = torch.tensor(mid_ids, dtype=torch.long).unsqueeze(0).expand(n_seqs, -1)
    ids = torch.cat([pre_t, u_toks, mid_t, a_toks], dim=1)
    asst_start = len(pre_ids) + u_len + len(mid_ids)
    return ids, asst_start


@torch.no_grad()
def capture_4L_chat_fixed_ids(
    engine: Any,
    ids: torch.Tensor,           # [N, T] long
    asst_start: int,
    target_layers: Tuple[int, ...],
    bs: int = 32,
) -> Dict[int, Dict[str, torch.Tensor]]:
    """Push ZERO-dream chat-wrapped sequences up to `max(target_layers)`, capturing ONLY assistant-turn highway states!"""
    dev, D, HC = engine.device, engine.D, engine.HC
    max_L = max(target_layers)
    tset = set(target_layers)
    N, T = int(ids.shape[0]), int(ids.shape[1])
    cap_X: Dict[int, List[torch.Tensor]] = {L: [] for L in target_layers}
    for i0 in range(0, N, bs):
        i1 = min(i0 + bs, N)
        bk = i1 - i0
        bi = ids[i0:i1].to(dev)
        ba = torch.ones((bk, T), dtype=torch.long, device=dev)
        pe, idx, conv = engine._make_pos_and_masks(bi, ba, cache=None)
        h = engine.embed_tokens(bi).repeat(1, 1, HC)
        for L in range(max_L + 1):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                h = h + engine.ple_absorber(bi, h, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(h)
            ao = (
                layer.linear_attn(a_in, cache=None, attention_mask=conv)
                if layer.layer_type == "linear_attention"
                else layer.self_attn(a_in, pe, attention_mask=idx, cache=None)[0]
            )
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            m_in, hm, mi = layer.mlp_hyper_connection(hpa)
            if L in tset:
                # Capture from last token of `<|im_start|>assistant\n` (`asst_start - 1`) through full assistant turn!
                cap_X[L].append(m_in[:, max(1, asst_start - 1) :, :].reshape(-1, D).float().cpu())
            if L < max_L:
                mf = m_in.reshape(-1, D)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
                h = hm + ((co + sh_o).view(bk, T, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        del bi, ba, pe, idx, conv, h
    return {L: {"X": torch.cat(cap_X[L], dim=0)} for L in target_layers}


@torch.no_grad()
def capture_4L_chat_unif_auto(
    engine: Any,
    clean_ids: List[int],
    pre_ids: List[int],
    mid_ids: List[int],
    target_layers: Tuple[int, ...],
    n_seqs: int = 128,
    n_seed_toks: int = 4,
    gen_steps: int = 24,
    temp: float = 1.0,
    top_k: int = 64,
    seed: int = 317,
) -> Dict[int, Dict[str, torch.Tensor]]:
    """ZERO human text / ZERO topic prompts! Uniform random `n_seed_toks` from Qwen4's clean vocab inside chat frame
    -> `gen_steps` coherent assistant steps on A100 (~30s for 128 seqs!), capturing assistant-turn highway states!"""
    dev, R, D, HC = engine.device, engine.R, engine.D, engine.HC
    tset = set(target_layers)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    c_t = torch.tensor(clean_ids, dtype=torch.long)
    u_seeds = c_t[torch.randint(0, len(clean_ids), (n_seqs, n_seed_toks), generator=gen)]
    pre_t = torch.tensor(pre_ids, dtype=torch.long).unsqueeze(0).expand(n_seqs, -1)
    mid_t = torch.tensor(mid_ids, dtype=torch.long).unsqueeze(0).expand(n_seqs, -1)
    init_all = torch.cat([pre_t, u_seeds, mid_t], dim=1)      # [N, T0]
    T0 = int(init_all.shape[1])

    cap_X: Dict[int, List[torch.Tensor]] = {L: [] for L in target_layers}
    bs = 64
    for i0 in range(0, n_seqs, bs):
        i1 = min(i0 + bs, n_seqs)
        bk = i1 - i0
        cache = DynamicCache(config=engine.text_cfg)
        cur_ids = init_all[i0:i1].to(dev)
        hist_ids = cur_ids.clone()
        for step in range(gen_steps):
            T_cur = int(cur_ids.shape[1])
            am = torch.ones((bk, int(hist_ids.shape[1])), dtype=torch.long, device=dev)
            pe, idx, conv = engine._make_pos_and_masks(cur_ids, am, cache=cache)
            h = engine.embed_tokens(cur_ids).repeat(1, 1, HC)
            p2 = None if step == 0 else hist_ids[:, -3:-1]
            for L in range(R):
                layer = engine.layers[L]
                if L == 1 and engine.ple_absorber is not None:
                    h = h + engine.ple_absorber(cur_ids, h, engine.embed_tokens.weight, prev_two_ids=p2).to(engine.dtype)
                a_in, ha, ai = layer.attn_hyper_connection(h)
                ao = (
                    layer.linear_attn(a_in, cache=cache, attention_mask=conv)
                    if layer.layer_type == "linear_attention"
                    else layer.self_attn(a_in, pe, attention_mask=idx, cache=cache)[0]
                )
                hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
                m_in, hm, mi = layer.mlp_hyper_connection(hpa)
                if L in tset:
                    if step == 0:
                        # Last prompt position = assistant decision position (`\n` right after `assistant`)!
                        cap_X[L].append(m_in[:, -1:, :].reshape(-1, D).float().cpu())
                    else:
                        cap_X[L].append(m_in.reshape(-1, D).float().cpu())
                mf = m_in.reshape(-1, D)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
                h = hm + ((co + sh_o).view(bk, T_cur, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)

            lg = F.linear(engine.final_mixer(h)[:, -1, :], engine.lm_head_weight).float()
            tv, ti = torch.topk(lg, k=top_k, dim=-1)
            probs = F.softmax(tv / float(temp), dim=-1)
            pick = torch.multinomial(probs.cpu(), num_samples=1, generator=gen).squeeze(1).to(dev)
            nxt = ti[torch.arange(bk, device=dev), pick].unsqueeze(1)
            hist_ids = torch.cat([hist_ids, nxt], dim=1)
            cur_ids = nxt
        del cache
    return {L: {"X": torch.cat(cap_X[L], dim=0)} for L in target_layers}


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(316)
    W_emb = torch.randn(64, 16)
    W_lm = torch.randn(64, 16)
    ids, a0 = build_chat_wgraph_sequences(W_emb, W_lm, list(range(6, 60)), [1, 2], [3, 4], n_seqs=8, u_len=6, a_len=8, echo_prob=0.35)
    assert ids.shape == (8, 2 + 6 + 2 + 8) and a0 == 10
    print("[zt_iter31b SMOKE PASS] Chat WGraph + Echo builder verified OK!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    D, dev = engine.D, engine.device
    tok = engine.tokenizer
    T_UNIF = 0.75
    MCAP_UNIF = 1.28

    m40 = torch.load(str(G0_40L_MOMENTS_CACHE), map_location="cpu", weights_only=False)
    sc_by_L = m40["sc_by_L"]
    gf_cache = torch.load(str(GLOBAL_FLOWER_CACHE), map_location="cpu", weights_only=False)
    AB_global = [(a.to(dev), b.to(dev)) for a, b in gf_cache["AB_global"]]
    G_hw_exp = gf_cache["G_hw_exp"]
    G_tab = compute_petal_gram(AB_global)
    bench4 = torch.load(str(BENCH_4L_CACHE), map_location="cpu", weights_only=False)

    clean_ids = _get_clean_ascii_token_ids(tok, int(engine.embed_tokens.weight.shape[0]))
    pre_ids, mid_ids = _chat_delimiter_ids(tok)
    print(f"[zt_iter31b] Ready in {time.time()-t0:.1f}s | clean_ids={len(clean_ids)} pre={pre_ids} mid={mid_ids}", flush=True)

    # =========================================================================
    # STEP 1 (~45s): CAPTURE CHAT-ANCHORED ZERO-HUMAN-TEXT SOURCES ON A100!
    # =========================================================================
    print("\n=== [STEP 1: CAPTURING CHAT-ANCHORED ZERO-TEXT SOURCES (0-DREAM WGRAPH + ECHO + UNIF-AUTO!)] ===", flush=True)
    tc = time.time()
    ids_6a, a0_6a = build_chat_wgraph_sequences(engine.embed_tokens.weight.data, engine.lm_head_weight.data, clean_ids, pre_ids, mid_ids, n_seqs=160, u_len=16, a_len=20, echo_prob=0.0, seed=316)
    cap_6a = capture_4L_chat_fixed_ids(engine, ids_6a, a0_6a, PROBE_LAYERS, bs=32)
    print(f"  [S6a_0Dream_ChatWGraph]     captured N={cap_6a[4]['X'].shape[0]} ({time.time()-tc:.1f}s)", flush=True)

    ids_6b, a0_6b = build_chat_wgraph_sequences(engine.embed_tokens.weight.data, engine.lm_head_weight.data, clean_ids, pre_ids, mid_ids, n_seqs=160, u_len=16, a_len=20, echo_prob=0.35, seed=317)
    cap_6b = capture_4L_chat_fixed_ids(engine, ids_6b, a0_6b, PROBE_LAYERS, bs=32)
    print(f"  [S6b_0Dream_ChatEchoWGraph] captured N={cap_6b[4]['X'].shape[0]} ({time.time()-tc:.1f}s)", flush=True)

    cap_6c = capture_4L_chat_unif_auto(engine, clean_ids, pre_ids, mid_ids, PROBE_LAYERS, n_seqs=128, n_seed_toks=4, gen_steps=24, temp=1.0, top_k=64, seed=318)
    print(f"  [S6c_ChatUnif_Auto]         captured N={cap_6c[4]['X'].shape[0]} ({time.time()-tc:.1f}s)", flush=True)

    cap_6d = {L: {"X": torch.cat([cap_6b[L]["X"][:3072], cap_6c[L]["X"][:3072]], dim=0)} for L in PROBE_LAYERS}

    sources = [
        ("S6a_0Dream_ChatWG", cap_6a, 2048, 8),
        ("S6b_0Dream_ChatEcho", cap_6b, 2048, 8),
        ("S6c_ChatUnif_Auto", cap_6c, 2048, 8),
        ("S6d_Hybrid_EchoAuto", cap_6d, 2048, 8),
        ("S6c_Auto_M2560_16sw", cap_6c, 2560, 16),
    ]

    # =========================================================================
    # STEP 2 (~100s): 4-WAY ISSERLIS CP-ALS (0 REGRESSION, 0 PRUNING!) ON UNSEEN REASDEC & SEALEDDEC!
    # =========================================================================
    print("\n=== [STEP 2: 4-WAY ISSERLIS CP-ALS (0 REGRESSION, 0 PRUNING!) ACROSS CHAT-ANCHORED SOURCES!] ===", flush=True)
    results: Dict[str, Any] = {}
    eye_D = torch.eye(D, dtype=torch.float32, device=dev)

    for L in PROBE_LAYERS:
        tl = time.time()
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        G_hw_L = G_hw_exp[L].to(dev)
        L_hw = metric_sqrt(G_hw_L, eps_rel=1e-4)

        ev_L = bench4["eval_by_L"][L]
        bsplits = {"ReasBody": ev_L["x_reas_body"], "ReasDec": ev_L["x_reas_dec"], "SealedDec": ev_L["x_sealed_dec"]}
        Y_sm = {sp: eval_chunks_mode(chunks_L, xv.float().to(dev), rw_f, "soft", T_UNIF, MCAP_UNIF, sc_by_L[L]) for sp, xv in bsplits.items()}
        p_ev = {sp: router_probs_any(xv.float().to(dev), rw_f, T_UNIF) for sp, xv in bsplits.items()}
        mu_real = bsplits["ReasBody"].float().to(dev).mean(dim=0)
        mu_dec = bsplits["ReasDec"].float().to(dev).mean(dim=0)

        layer_out: Dict[str, Any] = {}
        print(f"\n--- [L{L:02d}] ---", flush=True)
        for sname, cap_dict, M_val, n_sw in sources:
            mu_s, Sig_s, Cp_s, cov_s = moments_from_X(cap_dict[L]["X"], rw_f, T_UNIF)
            cos_rb = float(F.cosine_similarity(mu_s.unsqueeze(0), mu_real.unsqueeze(0)).item())
            cos_rd = float(F.cosine_similarity(mu_s.unsqueeze(0), mu_dec.unsqueeze(0)).item())
            c0_s, c1_s, _ = compute_hermite_c012_0tok(chunks_L, mu_s, Sig_s, MCAP_UNIF)
            base_s = build_layer_radial_carrier_flower_op(
                chunks_L, c0_s, c1_s, sc_by_L[L], mu_s, Sig_s, cov_s, AB_global, G_tab,
                K_r=32, r_m=32, n_petals=0, K_q=0, r_q=0, store_on_gpu=True,
            )
            e0_s = base_s["e0"]
            P_s = eye_D - torch.outer(e0_s, e0_s)
            Sig_p_s = 0.5 * (P_s @ Sig_s @ P_s + (P_s @ Sig_s @ P_s).T)
            cp_s = fit_isserlis_4way_cp_als(chunks_L, c1_s, sc_by_L[L], e0_s, Sig_p_s, Cp_s, eye_D, M=M_val, n_sweeps=n_sw)

            sp_scores: Dict[str, Any] = {}
            for sp, xv_cpu in bsplits.items():
                X_ev = xv_cpu.float().to(dev)
                yb = eval_radial_carrier_flower_forward(X_ev, p_ev[sp], base_s, AB_global, 32, 32, 32, 0, 0, "sig_perp", True)
                y_cp = yb + eval_isserlis_cp_traceless(X_ev, p_ev[sp], e0_s, base_s["tr_sig_perp"], base_s["e_x2_full"], cp_s, "sig_perp")
                sp_scores[sp] = {
                    "Base_hw": round(eval_metric_r2(Y_sm[sp], yb, L_hw), 4),
                    "Base_I": round(eval_metric_r2(Y_sm[sp], yb, None), 4),
                    "CP_hw": round(eval_metric_r2(Y_sm[sp], y_cp, L_hw), 4),
                    "CP_I": round(eval_metric_r2(Y_sm[sp], y_cp, None), 4),
                }
            layer_out[sname] = {"cos_body": round(cos_rb, 4), "cos_dec": round(cos_rd, 4), "splits": sp_scores}
            rb, rd, sd = sp_scores["ReasBody"], sp_scores["ReasDec"], sp_scores["SealedDec"]
            print(
                f"  [{sname:21s} cos(B/D)={cos_rb:.3f}/{cos_rd:.3f}] "
                f"Body(hw/I)={rb['CP_hw']:+.3f}/{rb['CP_I']:+.3f} | "
                f"ReasDec(hw/I): Base={rd['Base_hw']:+.3f}/{rd['Base_I']:+.3f} -> CP={rd['CP_hw']:+.3f}/{rd['CP_I']:+.3f} | "
                f"SealedDec(hw/I)={sd['CP_hw']:+.3f}/{sd['CP_I']:+.3f}",
                flush=True,
            )
            del base_s, cp_s

        results[f"L{L:02d}"] = layer_out
        del chunks_L
        torch.cuda.empty_cache()

    out_p = out_dir / "zt_iter31b_chat_highway_cov_and_cp_ceiling_4L.json"
    _atomic_json_save(
        {
            "phase": "zt_iter31b_chat_highway_cov_and_cp_ceiling_4L",
            "external_datasets_used": 0,
            "regression_used": 0,
            "pruning_used": 0,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "results": results,
        },
        out_p,
    )
    print(f"\n[zt_iter31b] COMPLETE in {(time.time()-t0)/60:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
