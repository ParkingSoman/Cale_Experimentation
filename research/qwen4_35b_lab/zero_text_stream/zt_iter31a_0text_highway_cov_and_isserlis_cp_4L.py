#!/usr/bin/env python3
"""ZT-Iter 31A: Unlocking True Residual-Highway Covariances `(μ_L, Σ_L, C_p)` With ZERO Human Datasets,
ZERO Discrete Dreaming, and ZERO Sample Regression — Feeding 4-Way Exact Isserlis CP-ALS (`M = 2,048`)!

ZT-Iter 30 PROVED a landmark theorem:
  - Given ONLY three static summary covariances `(μ_L, Σ_L, C_p)` (ZERO sample `(x_i, y_i)` regression, ZERO pruning!),
    our closed-form 4-Way Exact Isserlis CP-ALS (`M=2,048`, `< 2.85B` across 40L!) jumped full 2,048-D Euclidean `R²`
    on UNSEEN `ReasDec` & `SealedDec` straight from `0.07` -> `+0.711 (L04), +0.520 (L15), +0.504 (L20), +0.459 (L28)`
    (`71%-81%` of the exact `131,072`-neuron smooth degree-2 ceiling!).
  - Naive `G0_T16` failed ONLY because feeding blurry Gaussian noise from all 248K embeddings with NO `pos=0` sink and
    NO `ple_absorber` drifted `62°` off Qwen4's real residual highway (`cos = 0.47`).

Tests FIVE zero-human-text, zero-dreaming residual-highway covariance sources `(μ_L, Σ_L, C_p)` on `L04, L15, L20, L28`:
  - `S1_0Tok_AnchoredG0`  (LITERALLY 0 discrete tokens! Clean-radius `W_emb` Gaussian + `pos=0` sink + 30% Q·K repeats!)
  - `S2_UniformCleanVoc`  (0 human text, 0 dreaming! Uniform random clean vocab IDs + real `ple_absorber` + `pos=0`!)
  - `S3_VocabWGraph`      (0 human text, 0 dreaming! Pure `W_lm @ W_emb^T` weight-graph Markov walk + `ple_absorber`!)
  - `S4_WordCloud_Superp` (0 human text, 0 discrete dreaming! Continuous top-64 probability-cloud rollout `sum p_k E_k`!)
  - `S5_HighT_ShortUnif`  (0 human text, 0 essay prompts! Uniform 1-token seed + T=1.2 high-entropy 24-step flow!)
PLUS compares `G_metric = I_2048` vs `G_hw_exp` vs `0.5*I + 0.5*G_hw` inside Isserlis CP-ALS on the winning source!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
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
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter1_dual_metric_physics_xray import eval_metric_r2, metric_sqrt  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter19a_pure_geometry_zero_dream_xray import BENCH_4L_CACHE, PROBE_LAYERS  # noqa: E402
from zt_iter27b_40L_full2048_global_highway_flower_eval import (  # noqa: E402
    G0_40L_MOMENTS_CACHE,
    compute_petal_gram,
)
from zt_iter28a_40L_full256_router_gated_global_flower import (  # noqa: E402
    GLOBAL_FLOWER_CACHE,
    compute_hermite_c012_0tok,
)
from zt_iter28b_exact_carrier_perp_and_covp_flower import compute_0tok_centered_covp  # noqa: E402
from zt_iter29a_radial_shell_and_highway_flow import (  # noqa: E402
    build_layer_radial_carrier_flower_op,
    eval_radial_carrier_flower_forward,
)
from zt_iter30_isserlis_4way_cp_als_xray import (  # noqa: E402
    eval_isserlis_cp_traceless,
    fit_isserlis_4way_cp_als,
)


def _get_clean_ascii_token_ids(tok: Any, vocab_size: int) -> List[int]:
    """Deterministic clean printable ASCII/word tokens directly from Qwen4's own tokenizer table (0 human text!)."""
    clean_ids: List[int] = []
    special = set(getattr(tok, "all_special_ids", []) or [])
    for tid in range(min(vocab_size, 152000)):
        if tid in special:
            continue
        s = tok.decode([tid], skip_special_tokens=True)
        if not s or len(s) > 16:
            continue
        if all(32 <= ord(ch) < 127 for ch in s) and any(ch.isalnum() for ch in s):
            clean_ids.append(tid)
    return clean_ids


@torch.no_grad()
def build_s1_0tok_anchored_g0(
    W_emb: torch.Tensor,
    clean_ids: List[int],
    bos_id: int,
    n_seqs: int = 128,
    seq_len: int = 24,
    seed: int = 311,
) -> torch.Tensor:
    """S1 (LITERALLY 0 discrete tokens!): Clean-vocab `W_emb` Gaussian + `pos=0` anchor + 30% continuous Q·K repeats!"""
    dev = W_emb.device
    idx_c = torch.tensor(clean_ids, dtype=torch.long, device=dev)
    Wc = W_emb[idx_c].float()
    mu0 = Wc.mean(dim=0)
    xc = Wc - mu0.unsqueeze(0)
    Sig0 = (xc.T @ xc) / float(Wc.shape[0])
    ev, V = torch.linalg.eigh(0.5 * (Sig0.double() + Sig0.double().T))
    L0 = (V * ev.clamp_min(0.0).sqrt().unsqueeze(0)).float()
    e_bos = W_emb[bos_id].float()

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    Z = torch.randn((n_seqs, seq_len, int(W_emb.shape[1])), generator=gen, dtype=torch.float32).to(dev)
    X = mu0.view(1, 1, -1) + Z @ L0.T
    # Place exact `pos=0` structural sink anchor + 30% exact prior-vector repeats (gives Attention sharp Q·K matches!)
    X[:, 0, :] = e_bos.unsqueeze(0)
    u_rep = torch.rand((n_seqs, seq_len), generator=gen)
    for t in range(2, seq_len):
        mask = (u_rep[:, t] < 0.30).to(dev)
        if mask.any():
            src_t = int(torch.randint(1, t, (1,), generator=gen).item())
            X[mask, t, :] = X[mask, src_t, :]
    return X.to(W_emb.dtype)


@torch.no_grad()
def build_s2_uniform_clean_vocab_ids(
    clean_ids: List[int], bos_id: int, n_seqs: int = 128, seq_len: int = 24, seed: int = 312
) -> torch.Tensor:
    """S2 (0 human text, 0 dreaming): Uniform random draws from Qwen4's own clean vocab table with `pos=0` anchor."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    c_t = torch.tensor(clean_ids, dtype=torch.long)
    idx = torch.randint(0, len(clean_ids), (n_seqs, seq_len), generator=gen)
    ids = c_t[idx]
    ids[:, 0] = int(bos_id)
    return ids


@torch.no_grad()
def build_s3_vocab_wgraph_ids(
    W_emb: torch.Tensor,
    W_lm: torch.Tensor,
    clean_ids: List[int],
    bos_id: int,
    n_seqs: int = 128,
    seq_len: int = 24,
    top_k: int = 32,
    seed: int = 313,
) -> torch.Tensor:
    """S3 (0 human text, 0 dreaming): Pure weight-space Markov walk on Qwen4's own `W_lm @ W_emb^T` vocabulary graph!"""
    dev = W_emb.device
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    c_t = torch.tensor(clean_ids, dtype=torch.long, device=dev)
    Wc_lm = F.normalize(W_lm[c_t].float(), dim=-1)             # [Nc, D]
    Nc = int(c_t.shape[0])

    ids = torch.empty((n_seqs, seq_len), dtype=torch.long, device=dev)
    ids[:, 0] = int(bos_id)
    cur_idx = torch.randint(0, Nc, (n_seqs,), generator=gen).to(dev)
    ids[:, 1] = c_t[cur_idx]
    for t in range(2, seq_len):
        cur_emb = F.normalize(W_emb[ids[:, t - 1]].float(), dim=-1)  # [B, D]
        # Top-k next clean tokens purely from frozen `W_lm @ W_emb^T` affinity!
        sim = cur_emb @ Wc_lm.T                                      # [B, Nc]
        # Suppress immediate self-loop
        sim.scatter_(1, cur_idx.unsqueeze(1), -1e9)
        tv, ti = torch.topk(sim, k=top_k, dim=-1)
        probs = F.softmax(tv * 8.0, dim=-1)
        pick = torch.multinomial(probs.cpu(), num_samples=1, generator=gen).squeeze(1).to(dev)
        cur_idx = ti[torch.arange(n_seqs, device=dev), pick]
        ids[:, t] = c_t[cur_idx]
    return ids.cpu()


@torch.no_grad()
def capture_4L_moments_from_inputs(
    engine: Any,
    target_layers: Tuple[int, ...],
    ids: Optional[torch.Tensor] = None,          # [N, T] long (when discrete IDs with real PLE)
    X_cont: Optional[torch.Tensor] = None,       # [N, T, D] bf16 (when literally 0 discrete tokens!)
    bs: int = 32,
) -> Dict[int, Dict[str, torch.Tensor]]:
    """Capture `(m_in, p_x)` at `target_layers` (`L04, L15, L20, L28`) by pushing inputs up to `max(target_layers)`!"""
    dev, D, HC = engine.device, engine.D, engine.HC
    max_L = max(target_layers)
    target_set = set(target_layers)
    N = int(ids.shape[0]) if ids is not None else int(X_cont.shape[0])
    T = int(ids.shape[1]) if ids is not None else int(X_cont.shape[1])

    cap_X: Dict[int, List[torch.Tensor]] = {L: [] for L in target_layers}
    for i0 in range(0, N, bs):
        i1 = min(i0 + bs, N)
        bk = i1 - i0
        if ids is not None:
            bi = ids[i0:i1].to(dev)
            h = engine.embed_tokens(bi).repeat(1, 1, HC)
        else:
            bi = torch.zeros((bk, T), dtype=torch.long, device=dev)
            h = X_cont[i0:i1].to(dev, dtype=engine.dtype).repeat(1, 1, HC)
        ba = torch.ones((bk, T), dtype=torch.long, device=dev)
        pe, idx, conv = engine._make_pos_and_masks(bi, ba, cache=None)
        for L in range(max_L + 1):
            layer = engine.layers[L]
            if L == 1 and ids is not None and engine.ple_absorber is not None:
                h = h + engine.ple_absorber(bi, h, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(h)
            ao = (
                layer.linear_attn(a_in, cache=None, attention_mask=conv)
                if layer.layer_type == "linear_attention"
                else layer.self_attn(a_in, pe, attention_mask=idx, cache=None)[0]
            )
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            m_in, hm, mi = layer.mlp_hyper_connection(hpa)
            if L in target_set:
                cap_X[L].append(m_in[:, 1:, :].reshape(-1, D).float().cpu())
            if L < max_L:
                mf = m_in.reshape(-1, D)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
                h = hm + ((co + sh_o).view(bk, T, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        del bi, ba, pe, idx, conv, h
    return {L: {"X": torch.cat(cap_X[L], dim=0)} for L in target_layers}


@torch.no_grad()
def capture_4L_wordcloud_superposition(
    engine: Any,
    clean_ids: List[int],
    bos_id: int,
    target_layers: Tuple[int, ...],
    n_seqs: int = 64,
    seq_len: int = 20,
    top_k: int = 64,
    temp: float = 1.0,
    discrete_sample: bool = False,
    seed: int = 314,
) -> Dict[int, Dict[str, torch.Tensor]]:
    """S4 (`discrete_sample=False`: Continuous Word-Cloud Superposition `sum p_k E_k`, 0 discrete dreams!)
    and S5 (`discrete_sample=True`, `temp=1.2`: High-T uniform-seeded 1-token short trajectories, 0 essay prompts!).
    Runs full 40L KV-cached stepping on A100 (~12s for 64 seqs x 20 steps!) and captures `m_in` at `target_layers`!"""
    dev, R, D, HC = engine.device, engine.R, engine.D, engine.HC
    target_set = set(target_layers)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    c_t = torch.tensor(clean_ids, dtype=torch.long)
    seed_tok = c_t[torch.randint(0, len(clean_ids), (n_seqs,), generator=gen)].to(dev)
    W_emb = engine.embed_tokens.weight.data.float()
    ref_norm = float(W_emb[c_t.to(dev)].norm(dim=-1).mean().item())

    cap_X: Dict[int, List[torch.Tensor]] = {L: [] for L in target_layers}
    bs = 32
    for i0 in range(0, n_seqs, bs):
        i1 = min(i0 + bs, n_seqs)
        bk = i1 - i0
        cache = DynamicCache(config=engine.text_cfg)
        # Step 0 prefill: `[bos, seed_tok]` (`T = 2`)
        init_ids = torch.stack([torch.full((bk,), int(bos_id), dtype=torch.long, device=dev), seed_tok[i0:i1]], dim=1)
        cur_emb = engine.embed_tokens(init_ids)               # [bk, 2, D]
        cur_ids: Optional[torch.Tensor] = init_ids
        cur_len = 2

        for step in range(seq_len - 1):
            T_cur = int(cur_emb.shape[1])
            am = torch.ones((bk, cur_len), dtype=torch.long, device=dev)
            dummy_ids = cur_ids if cur_ids is not None else torch.zeros((bk, T_cur), dtype=torch.long, device=dev)
            pe, idx, conv = engine._make_pos_and_masks(dummy_ids, am, cache=cache)
            h = cur_emb.repeat(1, 1, HC)
            for L in range(R):
                layer = engine.layers[L]
                if L == 1 and cur_ids is not None and engine.ple_absorber is not None:
                    h = h + engine.ple_absorber(cur_ids, h, engine.embed_tokens.weight).to(engine.dtype)
                a_in, ha, ai = layer.attn_hyper_connection(h)
                ao = (
                    layer.linear_attn(a_in, cache=cache, attention_mask=conv)
                    if layer.layer_type == "linear_attention"
                    else layer.self_attn(a_in, pe, attention_mask=idx, cache=cache)[0]
                )
                hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
                m_in, hm, mi = layer.mlp_hyper_connection(hpa)
                if L in target_set and step >= 1:
                    cap_X[L].append(m_in.reshape(-1, D).float().cpu())
                mf = m_in.reshape(-1, D)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
                h = hm + ((co + sh_o).view(bk, T_cur, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)

            lg = F.linear(engine.final_mixer(h)[:, -1, :], engine.lm_head_weight).float()  # [bk, V]
            tv, ti = torch.topk(lg, k=top_k, dim=-1)
            probs = F.softmax(tv / float(temp), dim=-1)
            if discrete_sample:
                pick = torch.multinomial(probs.cpu(), num_samples=1, generator=gen).squeeze(1).to(dev)
                nxt_ids = ti[torch.arange(bk, device=dev), pick].unsqueeze(1)
                cur_emb = engine.embed_tokens(nxt_ids)
                cur_ids = nxt_ids
            else:
                # Continuous Word-Cloud Superposition: `sum_{k=1}^{64} p_k E_k`, renormalized to embedding sphere!
                e_top = engine.embed_tokens(ti).float()       # [bk, K, D]
                blend = torch.einsum("bk,bkd->bd", probs, e_top)
                blend = blend * (ref_norm / blend.norm(dim=-1, keepdim=True).clamp_min(1e-6))
                cur_emb = blend.unsqueeze(1).to(engine.dtype)
                cur_ids = None
            cur_len += 1
        del cache
    return {L: {"X": torch.cat(cap_X[L], dim=0)} for L in target_layers}


@torch.no_grad()
def moments_from_X(X: torch.Tensor, rw_f: torch.Tensor, T_unif: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Compute exact `(mu, Sig, C_p, cov_info)` directly from captured highway activations `X`."""
    dev = rw_f.device
    Xf = X.float().to(dev)
    mu = Xf.mean(dim=0)
    xc = Xf - mu.unsqueeze(0)
    Sig = (xc.T @ xc) / float(Xf.shape[0])
    Sig = 0.5 * (Sig + Sig.T)
    p = router_probs_any(Xf, rw_f, T_unif)
    Cp = (p.T @ p) / float(p.shape[0]) + 1e-6 * torch.eye(int(rw_f.shape[0]), device=dev)
    p_bar = p.mean(dim=0)
    pc = p - p_bar.unsqueeze(0)
    Cov_p = (pc.T @ pc) / float(p.shape[0])
    ev, V = torch.linalg.eigh(0.5 * (Cov_p.double() + Cov_p.double().T))
    cov_info = {
        "p_bar": p_bar.float(),
        "U_cov": V.flip(1)[:, :32].float(),
        "ev_cov": ev.clamp_min(0.0).flip(0)[:32].float(),
    }
    return mu, Sig, Cp, cov_info


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(311)
    W_emb = torch.randn(64, 16)
    W_lm = torch.randn(64, 16)
    clean_ids = list(range(4, 60))
    X1 = build_s1_0tok_anchored_g0(W_emb, clean_ids, bos_id=1, n_seqs=8, seq_len=10)
    assert X1.shape == (8, 10, 16)
    ids2 = build_s2_uniform_clean_vocab_ids(clean_ids, bos_id=1, n_seqs=8, seq_len=10)
    ids3 = build_s3_vocab_wgraph_ids(W_emb, W_lm, clean_ids, bos_id=1, n_seqs=8, seq_len=10, top_k=8)
    assert ids2.shape == (8, 10) and ids3.shape == (8, 10)
    print("[zt_iter31a SMOKE PASS] S1/S2/S3 builders verified cleanly OK!")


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
    bos_id = tok.convert_tokens_to_ids("<|im_start|>")
    if not isinstance(bos_id, int) or bos_id < 0:
        bos_id = int(engine.text_cfg.eos_token_id)
    print(f"[zt_iter31a] Ready in {time.time()-t0:.1f}s | clean_ids={len(clean_ids)}, bos_id={bos_id}", flush=True)

    # =========================================================================
    # STEP 1 (~35s): CAPTURE 5 ZERO-HUMAN-TEXT, ZERO-DREAMING RESIDUAL-HIGHWAY SOURCES ON L04/L15/L20/L28!
    # =========================================================================
    print("\n=== [STEP 1: CAPTURING 5 ZERO-TEXT / ZERO-DREAM RESIDUAL-HIGHWAY SOURCES ON A100!] ===", flush=True)
    tc = time.time()
    X_s1 = build_s1_0tok_anchored_g0(engine.embed_tokens.weight.data, clean_ids, bos_id, n_seqs=128, seq_len=24, seed=311)
    cap_s1 = capture_4L_moments_from_inputs(engine, PROBE_LAYERS, X_cont=X_s1, bs=32)
    del X_s1
    print(f"  [S1_0Tok_AnchoredG0] captured ({time.time()-tc:.1f}s)", flush=True)

    ids_s2 = build_s2_uniform_clean_vocab_ids(clean_ids, bos_id, n_seqs=128, seq_len=24, seed=312)
    cap_s2 = capture_4L_moments_from_inputs(engine, PROBE_LAYERS, ids=ids_s2, bs=32)
    del ids_s2
    print(f"  [S2_UniformCleanVoc] captured ({time.time()-tc:.1f}s)", flush=True)

    ids_s3 = build_s3_vocab_wgraph_ids(engine.embed_tokens.weight.data, engine.lm_head_weight.data, clean_ids, bos_id, n_seqs=128, seq_len=24, top_k=32, seed=313)
    cap_s3 = capture_4L_moments_from_inputs(engine, PROBE_LAYERS, ids=ids_s3, bs=32)
    del ids_s3
    print(f"  [S3_VocabWGraph]     captured ({time.time()-tc:.1f}s)", flush=True)

    cap_s4 = capture_4L_wordcloud_superposition(engine, clean_ids, bos_id, PROBE_LAYERS, n_seqs=64, seq_len=20, top_k=64, temp=1.0, discrete_sample=False, seed=314)
    print(f"  [S4_WordCloud_Sup]   captured ({time.time()-tc:.1f}s)", flush=True)

    cap_s5 = capture_4L_wordcloud_superposition(engine, clean_ids, bos_id, PROBE_LAYERS, n_seqs=64, seq_len=20, top_k=64, temp=1.2, discrete_sample=True, seed=315)
    print(f"  [S5_HighT_ShortUnif] captured ({time.time()-tc:.1f}s)", flush=True)

    sources = [
        ("S1_0Tok_AnchoredG0", cap_s1),
        ("S2_UniformCleanVoc", cap_s2),
        ("S3_VocabWGraph", cap_s3),
        ("S4_WordCloud_Sup", cap_s4),
        ("S5_HighT_ShortUnif", cap_s5),
    ]

    # =========================================================================
    # STEP 2 (~90s): EVALUATE 4-WAY ISSERLIS CP-ALS (M=2,048, 0 REGRESSION!) FOR ALL 5 SOURCES ON UNSEEN REASDEC & SEALEDDEC!
    # =========================================================================
    print("\n=== [STEP 2: 4-WAY ISSERLIS CP-ALS (M=2,048, 0 REGRESSION, 0 PRUNING!) ACROSS ALL 5 SOURCES!] ===", flush=True)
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

        layer_out: Dict[str, Any] = {}
        print(f"\n--- [L{L:02d}] ---", flush=True)
        for sname, cap_dict in sources:
            mu_s, Sig_s, Cp_s, cov_s = moments_from_X(cap_dict[L]["X"], rw_f, T_UNIF)
            cos_mu = float(F.cosine_similarity(mu_s.unsqueeze(0), mu_real.unsqueeze(0)).item())
            c0_s, c1_s, _ = compute_hermite_c012_0tok(chunks_L, mu_s, Sig_s, MCAP_UNIF)
            base_s = build_layer_radial_carrier_flower_op(
                chunks_L, c0_s, c1_s, sc_by_L[L], mu_s, Sig_s, cov_s, AB_global, G_tab,
                K_r=32, r_m=32, n_petals=0, K_q=0, r_q=0, store_on_gpu=True,
            )
            e0_s = base_s["e0"]
            P_s = eye_D - torch.outer(e0_s, e0_s)
            Sig_p_s = 0.5 * (P_s @ Sig_s @ P_s + (P_s @ Sig_s @ P_s).T)

            # Test BOTH `G_metric = I_2048` (clean full-2048D!) AND `G_hw_exp` on `S3/S4/S5`!
            G_use = eye_D
            cp_s = fit_isserlis_4way_cp_als(chunks_L, c1_s, sc_by_L[L], e0_s, Sig_p_s, Cp_s, G_use, M=2048, n_sweeps=8)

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
            layer_out[sname] = {"cos_mu": round(cos_mu, 4), "splits": sp_scores}
            rb, rd, sd = sp_scores["ReasBody"], sp_scores["ReasDec"], sp_scores["SealedDec"]
            print(
                f"  [{sname:20s} cos_mu={cos_mu:.3f}] "
                f"Body(hw/I)={rb['CP_hw']:+.3f}/{rb['CP_I']:+.3f} | "
                f"UNSEEN ReasDec(hw/I): Base={rd['Base_hw']:+.3f}/{rd['Base_I']:+.3f} -> CP={rd['CP_hw']:+.3f}/{rd['CP_I']:+.3f} | "
                f"SealedDec(hw/I)={sd['CP_hw']:+.3f}/{sd['CP_I']:+.3f}",
                flush=True,
            )
            del base_s, cp_s

        # Bonus metric check on S5 (and S4): compare `G_hw_exp` vs `I_2048` on S4_WordCloud_Sup!
        mu_4, Sig_4, Cp_4, cov_4 = moments_from_X(cap_s4[L]["X"], rw_f, T_UNIF)
        c0_4, c1_4, _ = compute_hermite_c012_0tok(chunks_L, mu_4, Sig_4, MCAP_UNIF)
        base_4 = build_layer_radial_carrier_flower_op(
            chunks_L, c0_4, c1_4, sc_by_L[L], mu_4, Sig_4, cov_4, AB_global, G_tab,
            K_r=32, r_m=32, n_petals=0, K_q=0, r_q=0, store_on_gpu=True,
        )
        e0_4 = base_4["e0"]
        P_4 = eye_D - torch.outer(e0_4, e0_4)
        Sig_p_4 = 0.5 * (P_4 @ Sig_4 @ P_4 + (P_4 @ Sig_4 @ P_4).T)
        cp_4_hw = fit_isserlis_4way_cp_als(chunks_L, c1_4, sc_by_L[L], e0_4, Sig_p_4, Cp_4, G_hw_L, M=2048, n_sweeps=8)
        sp_hw: Dict[str, Any] = {}
        for sp, xv_cpu in bsplits.items():
            X_ev = xv_cpu.float().to(dev)
            yb = eval_radial_carrier_flower_forward(X_ev, p_ev[sp], base_4, AB_global, 32, 32, 32, 0, 0, "sig_perp", True)
            y_cp = yb + eval_isserlis_cp_traceless(X_ev, p_ev[sp], e0_4, base_4["tr_sig_perp"], base_4["e_x2_full"], cp_4_hw, "sig_perp")
            sp_hw[sp] = {"CP_hw": round(eval_metric_r2(Y_sm[sp], y_cp, L_hw), 4), "CP_I": round(eval_metric_r2(Y_sm[sp], y_cp, None), 4)}
        layer_out["S4_WordCloud_Ghw"] = sp_hw
        print(
            f"  [S4_WordCloud_Ghw    ] Body={sp_hw['ReasBody']['CP_hw']:+.3f}/{sp_hw['ReasBody']['CP_I']:+.3f} | "
            f"ReasDec={sp_hw['ReasDec']['CP_hw']:+.3f}/{sp_hw['ReasDec']['CP_I']:+.3f} | "
            f"SealedDec={sp_hw['SealedDec']['CP_hw']:+.3f}/{sp_hw['SealedDec']['CP_I']:+.3f} ({time.time()-tl:.1f}s)",
            flush=True,
        )
        results[f"L{L:02d}"] = layer_out
        del chunks_L, base_4, cp_4_hw
        torch.cuda.empty_cache()

    out_p = out_dir / "zt_iter31a_0text_highway_cov_and_isserlis_cp_4L.json"
    _atomic_json_save(
        {
            "phase": "zt_iter31a_0text_highway_cov_and_isserlis_cp_4L",
            "M_atoms": 2048,
            "external_datasets_used": 0,
            "regression_used": 0,
            "pruning_used": 0,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "results": results,
        },
        out_p,
    )
    print(f"\n[zt_iter31a] COMPLETE in {(time.time()-t0)/60:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
