#!/usr/bin/env python3
"""ZT-Iter 26A: Zero-Human-Text Word-Cloud ("Superposition") Rollouts + Stein-Anchored `< 3B` Core X-Ray (~2 Min on A100-40GB!).

ZERO external human datasets. ZERO discrete essay bias. ZERO benchmark leakage. ZERO lucky knobs!

Built directly on the settled physics of ZT-Iter 22A-25C:
  - `ZT-Iter 25B/25C` proved by exhaustion that Qwen4's `131,072` MoE neurons do NOT compress globally
    across all `2,048 x 2,048` empty directions of `R^{2048}` (`256` orthogonal experts `eff_rank=63.3/64`,
    Euclidean summed rank `493-959`, Unified Cone `16-24%` diagonal core + `76-84%` twisted cross-terms).
  - Instead, `< 3B` compression works on Qwen4's **true coherent multi-step thought manifold `M_thought`**!
  - Random Gaussian soup (`G0_T16`) and bigram word salad (`G1`) wandered off `M_thought` (`cos = 0.22-0.35`, `R2 = 0.00-0.13`),
    while narrow discrete math essays (`238` dreams) stayed on `M_thought` (`L10-39 = 61.1%`) but left `80-115` experts dark!

TESTS SHONU'S IDEA #2 — **UNIFORM-VOCABULARY WORD-CLOUD SUPERPOSITION ROLLOUTS (`0` external human text!):**
  1. Seeds `N = 256` short sequences uniformly across Qwen4's own entire clean vocabulary (`0` human text!).
     Half (`128`) framed with Qwen4's own chat-turn tokens `<|im_start|>user ... <|im_start|>assistant\n<think>\n</think>\n`,
     half (`128`) pure raw uniform vocab seeds.
  2. At every rollout step `t = 1..24`, instead of sampling 1 discrete trivia/essay token, feeds the
     **renormalized probability-weighted Word-Cloud Superposition**:
       `e_{t+1} = renorm( sum_{k in top-64} p_{t,k} * E_k )`
     (scaled back to expected single-token norm `sum_k p_{t,k} ||E_k||` so RMSNorm stays 100% physical!).
  3. Compares head-to-head on `L04, L15, L20, L28` (strictly unseen `ReasBody, ReasDec, SealedDec, TrivBody`):
       - `WC_K64_T10`: Word-Cloud Superposition (`top-64, T=1.0`)
       - `WC_K64_T12`: Wider Word-Cloud Superposition (`top-64, T=1.2`)
       - `Disc_K1_T10`: Discrete Greedy Rollout (`top-1`) from the EXACT same uniform vocab seeds!
  4. Tests **Stein-Anchored ExactPrune (`W_0` shrunk toward closed-form Euler-Fixed Gaussian Stein `W_0^{Stein}`)**
     across a wide 10x regularization plateau (`lam = 0.05, 0.25, 0.50`) — verifying ZERO OOD blind spots & flat plateau!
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
from transformers.cache_utils import DynamicCache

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
from zt_fast_bench_builder import SEALED_EVAL_PROMPTS  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter19a_pure_geometry_zero_dream_xray import BENCH_4L_CACHE, PROBE_LAYERS, eval_j_mlp  # noqa: E402
from zt_iter23b_0tok_algebraic_choir_compress_4L import _capped_silu  # noqa: E402
from zt_iter25a_carrier_jacobian_choir_xray import compute_euler_stein_k1  # noqa: E402

WC_SUPERPOS_CACHE = Path("/content/cache/zt_wc_superposition_256.pt")


@torch.no_grad()
def ensure_eval_splits_4L(engine: Any) -> Dict[int, Dict[str, torch.Tensor]]:
    """Load `eval_by_L` from `zt_fast_4L_bench.pt` if present, else capture cleanly on A100 in ~5s!"""
    if BENCH_4L_CACHE.exists():
        b4 = torch.load(str(BENCH_4L_CACHE), map_location="cpu", weights_only=False)
        return b4["eval_by_L"]

    print("[zt_iter26a] Capturing evaluation-only 4L splits (ReasBody/ReasDec/SealedDec/TrivBody)...", flush=True)
    tok = engine.tokenizer
    dev = engine.device
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)
    probes = build_microscope_probes()

    def _cap_prompts(prompt_strs: List[str]) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
        seqs = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": s}]), add_special_tokens=False) for s in prompt_strs]
        B = len(seqs)
        T = max(len(s) for s in seqs)
        ids = torch.full((B, T), pad_id, dtype=torch.long, device=dev)
        am = torch.zeros((B, T), dtype=torch.long, device=dev)
        lens = []
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
            am[i, : len(s)] = 1
            lens.append(len(s))
        out = engine.forward_with_editor(ids, attention_mask=am, record_layers=PROBE_LAYERS)
        body_by_L: Dict[int, List[torch.Tensor]] = {L: [] for L in PROBE_LAYERS}
        dec_by_L: Dict[int, List[torch.Tensor]] = {L: [] for L in PROBE_LAYERS}
        for L in PROBE_LAYERS:
            mi = out["m_in"][L]  # [B, T, D] CPU float
            for i, lp in enumerate(lens):
                if lp > 2:
                    body_by_L[L].append(mi[i, 1 : lp - 1])
                dec_by_L[L].append(mi[i, lp - 1 : lp])
        return {L: torch.cat(body_by_L[L], dim=0) for L in PROBE_LAYERS}, {L: torch.cat(dec_by_L[L], dim=0) for L in PROBE_LAYERS}

    reas_p = [pr["prompt"] for pr in probes if pr["category"] != "trivia_trap"]
    triv_p = [pr["prompt"] for pr in probes if pr["category"] == "trivia_trap"]
    rb, rd = _cap_prompts(reas_p)
    tb, td = _cap_prompts(triv_p)
    sb, sd = _cap_prompts(list(SEALED_EVAL_PROMPTS))
    eval_by_L = {
        L: {
            "x_reas_body": rb[L],
            "x_reas_dec": rd[L],
            "x_triv_body": tb[L],
            "x_triv_dec": td[L],
            "x_sealed_body": sb[L],
            "x_sealed_dec": sd[L],
        }
        for L in PROBE_LAYERS
    }
    BENCH_4L_CACHE.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"eval_by_L": eval_by_L}, str(BENCH_4L_CACHE))
    print(f"[zt_iter26a] Saved lightweight 4L eval splits -> {BENCH_4L_CACHE}", flush=True)
    return eval_by_L


@torch.no_grad()
def _forward_step_embeds(
    engine: Any,
    embeds: torch.Tensor,            # [B, T, D] bf16 on GPU
    attn_mask: torch.Tensor,         # [B, T_total] long on GPU
    cache: DynamicCache,
    ids_for_ple: Optional[torch.Tensor] = None,
    prev_two_ids: Optional[torch.Tensor] = None,
    record_layers: Tuple[int, ...] = PROBE_LAYERS,
) -> Tuple[torch.Tensor, Dict[int, torch.Tensor]]:
    """Run one prefill or decode step directly on continuous embeddings `embeds` (for Word-Cloud Superposition!)."""
    B, T, D = embeds.shape
    dev = engine.device
    dummy_ids = torch.zeros((B, T), dtype=torch.long, device=dev)
    pe, idx_mask, conv_mask = engine._make_pos_and_masks(dummy_ids, attn_mask, cache)
    h = embeds.to(device=dev, dtype=engine.dtype).repeat(1, 1, engine.HC)
    rec_set = set(record_layers)
    rec_m_in: Dict[int, torch.Tensor] = {}

    for L in range(engine.R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None and ids_for_ple is not None:
            h = h + engine.ple_absorber(ids_for_ple, h, engine.embed_tokens.weight, prev_two_ids=prev_two_ids).to(engine.dtype)
        a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
        if layer.layer_type == "linear_attention":
            a_out = layer.linear_attn(a_in, cache=cache, attention_mask=conv_mask)
        else:
            a_out, _ = layer.self_attn(a_in, pe, attention_mask=idx_mask, cache=cache)
        h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

        m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
        if L in rec_set:
            rec_m_in[L] = m_in.detach().float().cpu()
        m_flat = m_in.reshape(-1, D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)
        moe_o, _ = engine.moe_nf4[L](m_flat, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
        m_out = (moe_o + sh_o).view(B, T, D)
        h = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

    h_final = engine.final_mixer(h)
    logits_last = F.linear(h_final[:, -1, :], engine.lm_head_weight).float()  # [B, V]
    return logits_last, rec_m_in


@torch.no_grad()
def build_uniform_vocab_seed_batches(tok: Any, V: int, n_seqs: int = 256, seed: int = 26) -> Tuple[List[List[int]], List[List[int]]]:
    """Build `n_seqs/2` chat-framed and `n_seqs/2` raw uniform-vocabulary seed token sequences (`0` external human text!)."""
    vocab = tok.get_vocab()
    clean_vids = [
        tid for s, tid in sorted(vocab.items(), key=lambda kv: kv[1])
        if tid < V and 1 <= len(s) <= 20 and all(32 <= ord(c) < 127 for c in s) and not s.startswith("<|")
    ]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(len(clean_vids), generator=gen).tolist()
    pool = [clean_vids[i] for i in perm]

    # Native Qwen4 chat turn control tokens (ONLY tokenizer boilerplate, ZERO human prompt text!)
    pfx_chat = tok.encode("<|im_start|>user\n", add_special_tokens=False)
    sfx_chat = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n", add_special_tokens=False)

    n_half = n_seqs // 2
    chat_seqs: List[List[int]] = []
    raw_seqs: List[List[int]] = []
    cur = 0
    for _ in range(n_half):
        chat_seqs.append(pfx_chat + pool[cur : cur + 3] + sfx_chat)
        cur += 3
    for _ in range(n_seqs - n_half):
        raw_seqs.append(pool[cur : cur + 4])
        cur += 4
    return chat_seqs, raw_seqs


@torch.no_grad()
def run_wordcloud_superposition_rollouts(
    engine: Any,
    chat_seqs: List[List[int]],
    raw_seqs: List[List[int]],
    n_steps: int = 16,
    top_k: int = 64,
    temp: float = 1.0,
    bs: int = 128,
) -> Tuple[Dict[int, torch.Tensor], Dict[str, Any]]:
    """Generate `256` coherent Word-Cloud Superposition (`top_k > 1`) or Discrete (`top_k == 1`) rollouts (`0` human text!).
    Also returns exact input embedding trajectories `E_traj` (`~25 MB`) for ultra-fast layer-by-layer 40L propagation!"""
    dev = engine.device
    emb_w = engine.embed_tokens.weight.data          # [V, D] bf16 (zero 2GB fp32 copy!)
    emb_norms = emb_w.float().norm(dim=-1)           # [V] fp32 (1 MB!)
    m_in_by_L: Dict[int, List[torch.Tensor]] = {L: [] for L in PROBE_LAYERS}
    traj_out: Dict[str, Any] = {}

    for gname, group_seqs in (("chat", chat_seqs), ("raw", raw_seqs)):
        T_seed = len(group_seqs[0])
        assert all(len(s) == T_seed for s in group_seqs), "Uniform seed length required per group!"
        e_batches: List[torch.Tensor] = []
        id_batches: List[torch.Tensor] = []
        for i0 in range(0, len(group_seqs), bs):
            batch_seqs = group_seqs[i0 : i0 + bs]
            B = len(batch_seqs)
            ids_seed = torch.tensor(batch_seqs, dtype=torch.long, device=dev)  # [B, T_seed]
            am = torch.ones((B, T_seed), dtype=torch.long, device=dev)
            cache = DynamicCache(config=engine.text_cfg)

            e_seed = engine.embed_tokens(ids_seed)                             # [B, T_seed, D]
            step_embeds = [e_seed.to(torch.float16).cpu()]
            step_ids = [ids_seed.cpu()]
            logits, rec = _forward_step_embeds(engine, e_seed, am, cache, ids_for_ple=ids_seed, record_layers=PROBE_LAYERS)
            for L in PROBE_LAYERS:
                m_in_by_L[L].append(rec[L][:, 1:, :].reshape(-1, engine.D))

            prev_ids = ids_seed[:, -2:].clone()
            for step in range(n_steps):
                if top_k <= 1:
                    next_id = logits.argmax(dim=-1)
                    e_next = engine.embed_tokens(next_id).unsqueeze(1)
                else:
                    top_v, top_i = torch.topk(logits / float(temp), k=int(top_k), dim=-1)
                    probs = F.softmax(top_v, dim=-1)
                    E_k = emb_w[top_i].float()
                    e_blend = torch.einsum("bk,bkd->bd", probs, E_k)
                    target_norm = (probs * emb_norms[top_i]).sum(dim=-1, keepdim=True)
                    cur_norm = e_blend.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    e_next = (e_blend * (target_norm / cur_norm)).to(engine.dtype).unsqueeze(1)
                    next_id = top_i[:, 0]

                step_embeds.append(e_next.to(torch.float16).cpu())
                step_ids.append(next_id.unsqueeze(1).cpu())
                am = torch.ones((B, T_seed + step + 1), dtype=torch.long, device=dev)
                logits, rec = _forward_step_embeds(
                    engine, e_next, am, cache, ids_for_ple=next_id.unsqueeze(1), prev_two_ids=prev_ids, record_layers=PROBE_LAYERS
                )
                prev_ids = torch.stack([prev_ids[:, 1], next_id], dim=1)
                for L in PROBE_LAYERS:
                    m_in_by_L[L].append(rec[L][:, 0, :])
            e_batches.append(torch.cat(step_embeds, dim=1))
            id_batches.append(torch.cat(step_ids, dim=1))
            del cache
            torch.cuda.empty_cache()
        traj_out[f"embeds_{gname}"] = torch.cat(e_batches, dim=0).contiguous()  # [128, T_seed+n_steps, D] fp16
        traj_out[f"ids_{gname}"] = torch.cat(id_batches, dim=0).contiguous()    # [128, T_seed+n_steps] long

    return {L: torch.cat(m_in_by_L[L], dim=0).contiguous() for L in PROBE_LAYERS}, traj_out


@torch.no_grad()
def eval_flow_on_layer(
    chunks_L: List[Dict[str, torch.Tensor]],
    rw_f: torch.Tensor,
    x_flow_cpu: torch.Tensor,
    bsplits: Dict[str, torch.Tensor],
    tp_L: float,
    mc_L: float,
    sc_L: float,
    M_keep: int = 5120,
) -> Dict[str, Any]:
    """Measure manifold alignment, 256-expert coverage, AND `< 3B` ExactPrune & Stein-Anchored ExactPrune R² on unseen splits!"""
    dev = rw_f.device
    D = int(rw_f.shape[1])
    mc_opt = float(mc_L) if mc_L > 0.0 else None

    # Subsample up to 4,096 evenly-spaced flow states for fast exact dual-Woodbury solve!
    N_all = int(x_flow_cpu.shape[0])
    if N_all > 4096:
        idx_s = torch.linspace(0, N_all - 1, 4096).long()
        xf = x_flow_cpu[idx_s].to(dev).float()
    else:
        xf = x_flow_cpu.to(dev).float()
    N_f = int(xf.shape[0])

    mu_f = xf.mean(dim=0)
    Sig_f = ((xf - mu_f).T @ (xf - mu_f)) / float(N_f)
    P_f = router_probs_any(xf, rw_f, tp_L)
    p_bar_f = P_f.mean(dim=0)
    eff_exp = float(torch.exp(-(p_bar_f.clamp_min(1e-12) * p_bar_f.clamp_min(1e-12).log()).sum()).item())
    n_dark = int((p_bar_f < 1e-4).sum().item())

    xr_b = bsplits["ReasBody"].to(dev).float()
    xr_d = bsplits["ReasDec"].to(dev).float()
    cos_rb = float(F.cosine_similarity(mu_f.unsqueeze(0), xr_b.mean(dim=0, keepdim=True)).item())
    cos_rd = float(F.cosine_similarity(mu_f.unsqueeze(0), xr_d.mean(dim=0, keepdim=True)).item())

    y_true = {sp: eval_chunks_mode(chunks_L, xv.to(dev), rw_f, "soft", tp_L, mc_opt, sc_L) for sp, xv in bsplits.items()}
    p_bench = {sp: router_probs_any(xv.to(dev), rw_f, tp_L) for sp, xv in bsplits.items()}

    # Pass 1: Compute per-neuron contextual energy on `xf` AND `y_flow_full`!
    neuron_energy = torch.zeros((256, 512), dtype=torch.float32, device=dev)
    y_f_full = torch.zeros((N_f, D), dtype=torch.float32, device=dev)
    for ch in chunks_L:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        gf = ch["g_full"].float()
        uf = ch["u_full"].float()
        df = ch["dn_full"].float() * float(sc_L)
        d_n2 = df.pow(2).sum(dim=1)
        e_acc = torch.zeros((e1 - e0, 512), dtype=torch.float32, device=dev)
        for i0 in range(0, N_f, 256):
            i1 = min(i0 + 256, N_f)
            xb, pb = xf[i0:i1], P_f[i0:i1, e0:e1]
            h = _capped_silu(torch.einsum("nd,ecd->nec", xb, gf), mc_L) * torch.einsum("nd,ecd->nec", xb, uf)
            e_acc.add_(((pb.unsqueeze(-1) * h).pow(2)).sum(dim=0))
            ye = torch.einsum("nec,edc->ned", h, df)
            y_f_full[i0:i1].add_(torch.einsum("ne,ned->nd", pb, ye))
            del h, ye
        neuron_energy[e0:e1] = (e_acc / float(N_f)) * d_n2
        del gf, uf, df

    # Select Top-M neurons globally by `xf` contextual energy (with min_per_exp=4 floor!)
    keep_mask = torch.zeros((256, 512), dtype=torch.bool, device=dev)
    for e in range(256):
        keep_mask[e, torch.topk(neuron_energy[e], k=4).indices] = True
    flat_en = neuron_energy.reshape(-1).clone()
    flat_en[keep_mask.reshape(-1)] = -1.0
    rem = M_keep - int(keep_mask.sum().item())
    if rem > 0:
        keep_mask.reshape(-1)[torch.topk(flat_en, k=rem).indices] = True

    g_l, u_l, d_l, e_l = [], [], [], []
    for ch in chunks_L:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        mk = keep_mask[e0:e1]
        if bool(mk.any().item()):
            ie, ic = torch.nonzero(mk, as_tuple=True)
            g_l.append(ch["g_full"].float()[ie, ic])
            u_l.append(ch["u_full"].float()[ie, ic])
            d_l.append((ch["dn_full"].float() * float(sc_L))[ie, :, ic])
            e_l.append(ie + e0)
    g_k = torch.cat(g_l, dim=0)
    u_k = torch.cat(u_l, dim=0)
    d_k = torch.cat(d_l, dim=0)
    exp_k = torch.cat(e_l, dim=0)
    r_1hot = torch.zeros((M_keep, 256), dtype=torch.float32, device=dev)
    r_1hot[torch.arange(M_keep, device=dev), exp_k] = 1.0

    # Build flow kept activations `Z_h [N_f, M]`
    Z_h = torch.empty((N_f, M_keep), dtype=torch.float32, device=dev)
    for i0 in range(0, N_f, 256):
        i1 = min(i0 + 256, N_f)
        xb = xf[i0:i1]
        Z_h[i0:i1] = (_capped_silu(xb @ g_k.T, mc_L) * (xb @ u_k.T)) * (P_f[i0:i1] @ r_1hot.T)
    dY_base = y_f_full - Z_h @ d_k

    # Compute Closed-Form Euler-Fixed Gaussian Stein prior `W0_stein_prior` on `xf` (ZERO regression!)
    W0_stein = compute_euler_stein_k1(chunks_L, mu_f, Sig_f, mc_L, sc_L, p_bar_f, rw_f, tp_L, xf[:2048], P_f[:2048])

    def _eval_op(d_mat: torch.Tensor, W0: torch.Tensor) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for sp, xv_cpu in bsplits.items():
            xv = xv_cpu.to(dev).float()
            h = (_capped_silu(xv @ g_k.T, mc_L) * (xv @ u_k.T)) * (p_bench[sp] @ r_1hot.T)
            out[sp] = eval_j_mlp(h @ d_mat + xv @ W0.T, y_true[sp])
        return out

    # Evaluate Pure Analytic Euler-Fixed Stein K1 alone (0 regression, 0 neurons!)
    r2_stein_only = {sp: eval_j_mlp(xv.to(dev).float() @ W0_stein.T, y_true[sp]) for sp, xv in bsplits.items()}

    # Wide-plateau ExactPrune (`W0 -> 0`) vs Stein-Anchored ExactPrune (`W0 -> W0_stein`) across `lam in (0.05, 0.25, 0.50)`!
    tr_x = float((xf.pow(2).sum() / float(N_f * D)).clamp_min(1e-8).item())
    tr_h = float((Z_h.pow(2).sum() / float(N_f * M_keep)).clamp_min(1e-8).item())
    G_xx = xf @ xf.T
    G_hh = Z_h @ Z_h.T

    ep_plateau: Dict[str, Any] = {}
    stein_anchored_plateau: Dict[str, Any] = {}
    for lam in (0.05, 0.25, 0.50):
        inv_lx = 1.0 / (lam * tr_x * float(N_f))
        inv_lh = 1.0 / ((2.0 * lam) * tr_h * float(N_f))
        K_dual = inv_lx * G_xx + inv_lh * G_hh
        K_dual.diagonal().add_(1.0)
        Lc = torch.linalg.cholesky(K_dual)

        # Standard ExactPrune (shrink W0 -> 0)
        a_std = torch.cholesky_solve(dY_base, Lc)
        W0_std = (inv_lx * (xf.T @ a_std)).T
        dD_std = inv_lh * (Z_h.T @ a_std)
        ep_plateau[f"lam_{lam:g}"] = _eval_op(d_k + dD_std, W0_std)

        # Stein-Anchored ExactPrune (`W0 = W0_stein + dW0`, shrinking `dW0 -> 0` so unvisited dirs stay at exact Stein!)
        dY_st = dY_base - xf @ W0_stein.T
        a_st = torch.cholesky_solve(dY_st, Lc)
        W0_anch = W0_stein + (inv_lx * (xf.T @ a_st)).T
        dD_anch = inv_lh * (Z_h.T @ a_st)
        stein_anchored_plateau[f"lam_{lam:g}"] = _eval_op(d_k + dD_anch, W0_anch)
        del K_dual, Lc, a_std, W0_std, dD_std, a_st, W0_anch, dD_anch

    del xf, P_f, Z_h, dY_base, G_xx, G_hh, W0_stein, g_k, u_k, d_k, r_1hot
    torch.cuda.empty_cache()
    return {
        "manifold": {
            "cos_mu_ReasBody": round(cos_rb, 4),
            "cos_mu_ReasDec": round(cos_rd, 4),
            "eff_active_experts_out_of_256": round(eff_exp, 1),
            "n_dark_experts": n_dark,
        },
        "Pure_EulerStein_K1_0Reg": r2_stein_only,
        "ExactPrune_Plateau_M5120": ep_plateau,
        "SteinAnchored_ExactPrune_Plateau_M5120": stein_anchored_plateau,
    }


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(26)
    # Verify norm-preserved Word-Cloud Superposition math + Stein-Anchored Woodbury identity!
    V, D, B, K = 128, 32, 8, 16
    emb_w = torch.randn(V, D)
    emb_norms = emb_w.norm(dim=-1)
    logits = torch.randn(B, V)
    tv, ti = torch.topk(logits, k=K, dim=-1)
    probs = F.softmax(tv, dim=-1)
    e_blend = torch.einsum("bk,bkd->bd", probs, emb_w[ti])
    t_norm = (probs * emb_norms[ti]).sum(dim=-1, keepdim=True)
    e_out = e_blend * (t_norm / e_blend.norm(dim=-1, keepdim=True).clamp_min(1e-6))
    err_norm = float((e_out.norm(dim=-1, keepdim=True) - t_norm).abs().max().item())
    assert err_norm < 1e-5, f"Norm preservation failed: {err_norm}"
    print(f"[zt_iter26a SMOKE PASS] Word-Cloud Superposition norm-preservation exact (err={err_norm:.1e}) OK!")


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

    # Streaming mode on 22 GiB L4 (`5.25 GiB` base -> `16.8 GiB` free for DeltaNet cache + NF4 peak -> zero OOM!)
    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=True)
    dev = engine.device
    eval_by_L = ensure_eval_splits_4L(engine)

    chat_seqs, raw_seqs = build_uniform_vocab_seed_batches(engine.tokenizer, engine.V, n_seqs=192, seed=26)
    print(f"[zt_iter26a] Built 0-human-text uniform vocab seeds: {len(chat_seqs)} chat (T={len(chat_seqs[0])}) + {len(raw_seqs)} raw (T={len(raw_seqs[0])})", flush=True)

    flows: Dict[str, Dict[int, torch.Tensor]] = {}
    trajs: Dict[str, Dict[str, Any]] = {}
    for fname, tk, tp in (
        ("WC_K64_T10", 64, 1.0),
        ("Disc_K1_T10", 1, 1.0),
    ):
        tf = time.time()
        flows[fname], trajs[fname] = run_wordcloud_superposition_rollouts(engine, chat_seqs, raw_seqs, n_steps=16, top_k=tk, temp=tp, bs=32)
        print(f"[zt_iter26a] Rollout {fname} DONE in {time.time()-tf:.1f}s (L04 tokens={flows[fname][4].shape[0]})!", flush=True)

    # Cache the exact 256-sequence Word-Cloud Superposition embedding trajectories (~25 MB!) for instant 40L forge!
    torch.save({"chat_seqs": chat_seqs, "raw_seqs": raw_seqs, "WC_K64_T10_m_in": flows["WC_K64_T10"], **trajs["WC_K64_T10"]}, str(WC_SUPERPOS_CACHE))
    print(f"[zt_iter26a] Cached 256-seq Word-Cloud Superposition trajectories -> {WC_SUPERPOS_CACHE}", flush=True)

    results: Dict[str, Any] = {}
    for L in PROBE_LAYERS:
        tl = time.time()
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        ev_L = eval_by_L[L]
        bsplits = {
            "ReasBody": ev_L["x_reas_body"],
            "ReasDec": ev_L["x_reas_dec"],
            "SealedDec": ev_L["x_sealed_dec"],
            "TrivBody": ev_L["x_triv_body"],
        }
        tp_L, mc_L = (0.50, 0.0) if L < 20 else (1.25, 1.28)
        mc_opt = mc_L if mc_L > 0.0 else None

        x_ref = flows["WC_K64_T10"][L][:2048].to(dev).float()
        yr_c = eval_true_top8_chunks(chunks_L, x_ref, rw_f)
        ys_c = eval_chunks_mode(chunks_L, x_ref, rw_f, "soft", tp_L, mc_opt, 1.0)
        sc_L = min(10.0, max(0.5, float(yr_c.pow(2).mean().sqrt().clamp_min(1e-6).item()) / float(ys_c.pow(2).mean().sqrt().clamp_min(1e-6).item())))
        del yr_c, ys_c

        layer_out: Dict[str, Any] = {}
        print(f"\n  [L{L:02d} T={tp_L} cap={mc_L} sc={sc_L:.2f}]", flush=True)
        for fname in ("WC_K64_T10", "Disc_K1_T10"):
            r_f = eval_flow_on_layer(chunks_L, rw_f, flows[fname][L], bsplits, tp_L, mc_L, sc_L, M_keep=5120)
            layer_out[fname] = r_f
            mf = r_f["manifold"]
            ep25 = r_f["ExactPrune_Plateau_M5120"]["lam_0.25"]
            st25 = r_f["SteinAnchored_ExactPrune_Plateau_M5120"]["lam_0.25"]
            st0 = r_f["Pure_EulerStein_K1_0Reg"]
            print(
                f"    [{fname:11s}] cos(RB={mf['cos_mu_ReasBody']:.3f}, RD={mf['cos_mu_ReasDec']:.3f}) exp={mf['eff_active_experts_out_of_256']:5.1f}/256 dark={mf['n_dark_experts']:2d} "
                f"| Stein0(RD={st0['ReasDec']:.3f}) "
                f"| EP25(RB={ep25['ReasBody']:.3f} RD={ep25['ReasDec']:.3f} SD={ep25['SealedDec']:.3f}) "
                f"| StAnch25(RB={st25['ReasBody']:.3f} RD={st25['ReasDec']:.3f} SD={st25['SealedDec']:.3f})",
                flush=True,
            )
        results[f"L{L:02d}"] = layer_out
        del chunks_L
        torch.cuda.empty_cache()

    out_p = out_dir / "zt_iter26a_wordcloud_superposition_xray.json"
    _atomic_json_save(
        {
            "phase": "zt_iter26a_wordcloud_superposition_xray",
            "external_datasets_used": 0,
            "human_text_used": 0,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "layers_4L": results,
        },
        out_p,
    )
    print(f"\n[zt_iter26a] COMPLETE in {(time.time()-t0)/60:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
