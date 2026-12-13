#!/usr/bin/env python3
"""ZT-Iter 32C: Fixing the `BODY`/`SINK` Gap Discovered in ZT-Iter 32B!

ZT-Iter 32B's 67-second surgical autopsy proved TWO landmark facts:
  1. On `DEC` (positions inside `S6a`'s window), our 0-dreaming, 0-regression Isserlis CP ALREADY hit
     `R² = +0.949 (L00), +0.900 (L01), +0.707 (L04), +0.751 (L07), +0.713 (L11), +0.671 (L15)` and
     `50.0% t1 / +2.27 m` across ALL 40 layers at once (`L00-09 DecOnly = 66.7% ch / 61.1% t1 / +3.43 m`!).
  2. `L00-19` broke end-to-end ONLY because `32A` sliced `m_in[:, asst_start - 1:, :]` (throwing away `pos=0`
     sink, system/user delimiters, and the entire user prompt!) AND filtered out all punctuation/newlines/digits
     while sampling 90% rare tail BPE tokens — crushing `BODY` to `R² = 0.12-0.25, rms = 0.31x-0.53x`!

Tests on `L00, L01, L04, L15, L20, L28` directly on REAL 26-probe `SINK (pos=0)`, `BODY (1..lp-1)`, and `DEC (lp)`:
  - Exact `131K` `OrthDeg1` ceiling on `SINK / BODY / DEC` (verifying `L00` & `L01` smoothness too!),
  - `S7a_0Dream_FullSeq_CoreBPE`:   ZERO generated tokens! Full sequence `pos = 0..T-1`, Core BPE (`IDs < 16384`,
                                    ALL printable ASCII including punctuation/newlines/digits!) `W_lm @ W_emb^T` walk!
  - `S7b_0Dream_FullSeq_MixBPE`:    ZERO generated tokens! Full sequence `pos = 0..T-1`, 70% Core BPE + 30% Full ASCII!
  - `S7c_FullSeq_CoreBPE_Auto`:     ZERO human text/prompts! Full sequence `pos = 0..T-1`, uniform Core-BPE user turn
                                    + 24 coherent assistant steps!
  - `S7d_FullSeq_CoreBPE_Balanced`: Same `S7c`, weighting `SINK / BODY / DEC` equally in `(μ_L, Σ_L, C_p)`!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
from quarry_pure_law_microscope import build_microscope_probes  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter1_dual_metric_physics_xray import eval_metric_r2  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter28a_40L_full256_router_gated_global_flower import compute_hermite_c012_0tok  # noqa: E402
from zt_iter29a_radial_shell_and_highway_flow import build_layer_radial_carrier_flower_op  # noqa: E402
from zt_iter30_isserlis_4way_cp_als_xray import fit_isserlis_4way_cp_als  # noqa: E402
from zt_iter31a_0text_highway_cov_and_isserlis_cp_4L import (  # noqa: E402
    _get_clean_ascii_token_ids,
    build_s3_vocab_wgraph_ids,
    moments_from_X,
)
from zt_iter31b_chat_highway_cov_and_cp_ceiling_4L import _chat_delimiter_ids  # noqa: E402
from zt_iter32a_40L_0dream_isserlis_cp_rcm_eval import eval_layer_cp_rcm  # noqa: E402

XRAY_LAYERS = (0, 1, 4, 15, 20, 28)


def get_core_bpe_ascii_ids(tok: Any, max_id: int = 16384) -> List[int]:
    """Qwen4's own core BPE vocabulary (`tid < max_id`): includes ALL printable ASCII + punctuation + newlines + digits!
    ZERO human data — purely Qwen4's own BPE merge-priority table!"""
    special = set(getattr(tok, "all_special_ids", []) or [])
    out: List[int] = []
    for tid in range(min(max_id, len(tok))):
        if tid in special:
            continue
        s = tok.decode([tid], skip_special_tokens=True)
        if not s or len(s) > 16:
            continue
        if all((32 <= ord(ch) < 127) or ch in ("\n", "\t") for ch in s):
            out.append(tid)
    return out


@torch.no_grad()
def build_fullseq_chat_wgraph(
    W_emb: torch.Tensor,
    W_lm: torch.Tensor,
    core_ids: List[int],
    tail_ids: List[int],
    pre_ids: List[int],
    mid_ids: List[int],
    n_seqs: int = 160,
    u_len: int = 24,
    a_len: int = 20,
    core_frac: float = 1.0,
    echo_prob: float = 0.25,
    seed: int = 325,
) -> Tuple[torch.Tensor, int]:
    """ZERO generated tokens! Full chat sequence using Core BPE (punctuation/newlines/digits/words) `W_lm @ W_emb^T` walk!"""
    if core_frac >= 0.999 or not tail_ids:
        pool = core_ids
    else:
        n_tail = int(len(core_ids) * (1.0 - core_frac) / max(core_frac, 1e-4))
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed + 7)
        perm = torch.randperm(len(tail_ids), generator=gen)[: min(n_tail, len(tail_ids))].tolist()
        pool = core_ids + [tail_ids[i] for i in perm]
    raw = build_s3_vocab_wgraph_ids(W_emb, W_lm, pool, pre_ids[0], n_seqs=n_seqs, seq_len=1 + u_len + a_len, top_k=32, seed=seed)
    u_toks = raw[:, 1 : 1 + u_len]
    a_toks = raw[:, 1 + u_len : 1 + u_len + a_len].clone()
    if echo_prob > 0.0:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed + 77)
        mask = torch.rand((n_seqs, a_len), generator=gen) < echo_prob
        src = torch.randint(0, u_len, (n_seqs, a_len), generator=gen)
        a_toks = torch.where(mask, u_toks.gather(1, src), a_toks)
    pre_t = torch.tensor(pre_ids, dtype=torch.long).unsqueeze(0).expand(n_seqs, -1)
    mid_t = torch.tensor(mid_ids, dtype=torch.long).unsqueeze(0).expand(n_seqs, -1)
    ids = torch.cat([pre_t, u_toks, mid_t, a_toks], dim=1)
    asst_start = len(pre_ids) + u_len + len(mid_ids)
    return ids, asst_start


@torch.no_grad()
def capture_fullseq_layers(
    engine: Any,
    ids: torch.Tensor,           # [N, T]
    asst_start: int,
    target_layers: Tuple[int, ...],
    bs: int = 32,
) -> Dict[int, Dict[str, torch.Tensor]]:
    """Capture ALL positions (`sink`, `body`, `dec`, `asst`, `all`) across `target_layers`!"""
    dev, D, HC = engine.device, engine.D, engine.HC
    max_L = max(target_layers)
    tset = set(target_layers)
    N, T = int(ids.shape[0]), int(ids.shape[1])
    out: Dict[int, Dict[str, List[torch.Tensor]]] = {L: {"all": [], "sink": [], "dec": []} for L in target_layers}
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
                out[L]["all"].append(m_in.reshape(-1, D).float().cpu())
                out[L]["sink"].append(m_in[:, 0, :].float().cpu())
                out[L]["dec"].append(m_in[:, asst_start - 1, :].float().cpu())
            if L < max_L:
                mf = m_in.reshape(-1, D)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
                h = hm + ((co + sh_o).view(bk, T, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        del bi, ba, pe, idx, conv, h
    return {L: {k: torch.cat(v, dim=0) for k, v in d.items()} for L, d in out.items()}


@torch.no_grad()
def capture_fullseq_corebpe_auto(
    engine: Any,
    core_ids: List[int],
    pre_ids: List[int],
    mid_ids: List[int],
    target_layers: Tuple[int, ...],
    n_seqs: int = 128,
    u_len: int = 12,
    gen_steps: int = 24,
    temp: float = 1.0,
    top_k: int = 64,
    seed: int = 327,
) -> Dict[int, Dict[str, torch.Tensor]]:
    """ZERO human text/prompts! Captures FULL sequence (`pos=0` sink + `pre` + `u_toks` + `mid` + `dec` + `24` asst steps)!"""
    dev, R, D, HC = engine.device, engine.R, engine.D, engine.HC
    tset = set(target_layers)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    c_t = torch.tensor(core_ids, dtype=torch.long)
    u_seeds = c_t[torch.randint(0, len(core_ids), (n_seqs, u_len), generator=gen)]
    pre_t = torch.tensor(pre_ids, dtype=torch.long).unsqueeze(0).expand(n_seqs, -1)
    mid_t = torch.tensor(mid_ids, dtype=torch.long).unsqueeze(0).expand(n_seqs, -1)
    init_all = torch.cat([pre_t, u_seeds, mid_t], dim=1)

    out: Dict[int, Dict[str, List[torch.Tensor]]] = {L: {"all": [], "sink": [], "dec": []} for L in target_layers}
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
                    out[L]["all"].append(m_in.reshape(-1, D).float().cpu())
                    if step == 0:
                        out[L]["sink"].append(m_in[:, 0, :].float().cpu())
                        out[L]["dec"].append(m_in[:, -1, :].float().cpu())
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
    return {L: {k: torch.cat(v, dim=0) for k, v in d.items()} for L, d in out.items()}


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(325)
    W_emb = torch.randn(64, 16)
    W_lm = torch.randn(64, 16)
    ids, a0 = build_fullseq_chat_wgraph(W_emb, W_lm, list(range(6, 40)), list(range(40, 60)), [1, 2], [3, 4], n_seqs=8, u_len=6, a_len=8, core_frac=0.7)
    assert ids.shape == (8, 18) and a0 == 10
    print("[zt_iter32c SMOKE PASS] Full-seq Core-BPE WGraph builder verified OK!")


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
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)
    T_UNIF = 0.75
    MCAP_UNIF = 1.28

    core_ids = get_core_bpe_ascii_ids(tok, max_id=16384)
    all_ascii = _get_clean_ascii_token_ids(tok, int(engine.embed_tokens.weight.shape[0]))
    core_set = set(core_ids)
    tail_ids = [tid for tid in all_ascii if tid not in core_set]
    pre_ids, mid_ids = _chat_delimiter_ids(tok)
    print(f"[zt_iter32c] Ready ({time.time()-t0:.1f}s) | core_bpe={len(core_ids)} tail={len(tail_ids)}", flush=True)

    # 1) Capture REAL 26-probe `m_in` at `XRAY_LAYERS` (`SINK`, `BODY`, `DEC`) once for exact apples-to-apples evaluation!
    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = []
    m_sink = torch.zeros((Bp, Tp), dtype=torch.bool)
    m_body = torch.zeros((Bp, Tp), dtype=torch.bool)
    m_dec = torch.zeros((Bp, Tp), dtype=torch.bool)
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        lp = len(s) - 1
        lp_list.append(lp)
        m_sink[i, 0] = True
        if lp > 1:
            m_body[i, 1:lp] = True
        m_dec[i, lp] = True
    ms_f, mb_f, md_f = m_sink.reshape(-1), m_body.reshape(-1), m_dec.reshape(-1)

    probe_X: Dict[int, Dict[str, torch.Tensor]] = {}
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
    max_xl = max(XRAY_LAYERS)
    xl_set = set(XRAY_LAYERS)
    for L in range(max_xl + 1):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
        a_in, ha, ai = layer.attn_hyper_connection(hp)
        ao = (
            layer.linear_attn(a_in, cache=None, attention_mask=conv_p)
            if layer.layer_type == "linear_attention"
            else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
        )
        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        m_in, hm, mi = layer.mlp_hyper_connection(hpa)
        mf = m_in.reshape(-1, D)
        if L in xl_set:
            mf_c = mf.float().cpu()
            probe_X[L] = {"sink": mf_c[ms_f], "body": mf_c[mb_f], "dec": mf_c[md_f]}
        if L < max_xl:
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
    del hp

    # 2) Capture 4 ZERO-HUMAN-TEXT full-sequence sources!
    tc = time.time()
    print("\n=== [STEP 1: CAPTURING FULL-SEQUENCE CORE-BPE ZERO-TEXT SOURCES (pos=0..T-1!)] ===", flush=True)
    ids_7a, a0_7a = build_fullseq_chat_wgraph(engine.embed_tokens.weight.data, engine.lm_head_weight.data, core_ids, tail_ids, pre_ids, mid_ids, n_seqs=160, u_len=24, a_len=20, core_frac=1.0, echo_prob=0.25, seed=325)
    cap_7a = capture_fullseq_layers(engine, ids_7a, a0_7a, XRAY_LAYERS, bs=32)
    print(f"  [S7a_0Dream_FullSeq_CoreBPE] N={cap_7a[0]['all'].shape[0]} ({time.time()-tc:.1f}s)", flush=True)

    ids_7b, a0_7b = build_fullseq_chat_wgraph(engine.embed_tokens.weight.data, engine.lm_head_weight.data, core_ids, tail_ids, pre_ids, mid_ids, n_seqs=160, u_len=24, a_len=20, core_frac=0.70, echo_prob=0.25, seed=326)
    cap_7b = capture_fullseq_layers(engine, ids_7b, a0_7b, XRAY_LAYERS, bs=32)
    print(f"  [S7b_0Dream_FullSeq_MixBPE]  N={cap_7b[0]['all'].shape[0]} ({time.time()-tc:.1f}s)", flush=True)

    cap_7c = capture_fullseq_corebpe_auto(engine, core_ids, pre_ids, mid_ids, XRAY_LAYERS, n_seqs=128, u_len=12, gen_steps=24, temp=1.0, top_k=64, seed=327)
    print(f"  [S7c_FullSeq_CoreBPE_Auto]   N={cap_7c[0]['all'].shape[0]} ({time.time()-tc:.1f}s)", flush=True)

    # Balanced S7d: upsample `sink` and `dec` cleanly inside `S7c` (`~15% sink + ~70% body/asst + ~15% dec`)!
    cap_7d = {}
    for L in XRAY_LAYERS:
        xa, xs, xd = cap_7c[L]["all"], cap_7c[L]["sink"], cap_7c[L]["dec"]
        cap_7d[L] = {"all": torch.cat([xa, xs.repeat(6, 1), xd.repeat(6, 1)], dim=0)}

    # Also build balanced 0-dream `S7a_Bal` (ZERO generated tokens, upsampling sink & dec)!
    cap_7a_bal = {}
    for L in XRAY_LAYERS:
        xa, xs, xd = cap_7a[L]["all"], cap_7a[L]["sink"], cap_7a[L]["dec"]
        cap_7a_bal[L] = {"all": torch.cat([xa, xs.repeat(6, 1), xd.repeat(6, 1)], dim=0)}

    sources = [
        ("S7a_0Dream_CoreBPE", cap_7a),
        ("S7a_0Dream_Bal", cap_7a_bal),
        ("S7b_0Dream_MixBPE", cap_7b),
        ("S7c_Auto_FullSeq", cap_7c),
        ("S7d_Auto_Bal", cap_7d),
    ]

    # 3) Measure Exact `131K` `OrthDeg1` ceiling + 4-Way Isserlis CP (`M=2048`) on REAL `SINK / BODY / DEC`!
    print("\n=== [STEP 2: EXACT 131K OrthDeg1 CEILING + FULL-SEQ ISSERLIS CP (M=2048) ON REAL SINK / BODY / DEC!] ===", flush=True)
    eye_D = torch.eye(D, dtype=torch.float32, device=dev)
    results: Dict[str, Any] = {}

    for L in XRAY_LAYERS:
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        # Recompute exact `sc_L` on full-seq `S7a`:
        X_ref = cap_7a[L]["all"][:1536].to(dev)
        yr = eval_true_top8_chunks(chunks_L, X_ref, rw_f)
        ys = eval_chunks_mode(chunks_L, X_ref, rw_f, "soft", T_UNIF, MCAP_UNIF, 1.0)
        sc_L = min(10.0, max(0.5, float(yr.pow(2).mean().sqrt().clamp_min(1e-6).item()) / float(ys.pow(2).mean().sqrt().clamp_min(1e-6).item())))
        del X_ref, yr, ys

        # Ground-truth smooth targets on REAL 26-probe `SINK`, `BODY`, `DEC`:
        p_splits = {k: probe_X[L][k].to(dev) for k in ("sink", "body", "dec")}
        Y_sm = {k: eval_chunks_mode(chunks_L, xk, rw_f, "soft", T_UNIF, MCAP_UNIF, sc_L) for k, xk in p_splits.items()}
        P_ev = {k: router_probs_any(xk, rw_f, T_UNIF) for k, xk in p_splits.items()}

        # Exact `131K` `OrthDeg1` ceiling using `S7a` `(mu, Sig)`:
        mu_7a, Sig_7a, _, _ = moments_from_X(cap_7a[L]["all"], rw_f, T_UNIF)
        c0_7a, c1_7a, _ = compute_hermite_c012_0tok(chunks_L, mu_7a, Sig_7a, MCAP_UNIF)
        orth_ceil = {}
        for k, xk in p_splits.items():
            yo = torch.zeros_like(Y_sm[k])
            for ch in chunks_L:
                e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
                gf, uf, df = ch["g_full"].float(), ch["u_full"].float(), ch["dn_full"].float() * float(sc_L)
                gx = torch.einsum("nd,ecd->nec", xk, gf)
                ux = torch.einsum("nd,ecd->nec", xk, uf)
                h = c0_7a[e0_i:e1_i].unsqueeze(0) * ux + c1_7a[e0_i:e1_i].unsqueeze(0) * (gx * ux)
                yo.add_(torch.einsum("ne,nec,edc->nd", P_ev[k][:, e0_i:e1_i], h, df))
                del gf, uf, df, gx, ux, h
            orth_ceil[k] = round(eval_metric_r2(Y_sm[k], yo, None), 3)

        print(f"\n--- [L{L:02d} sc={sc_L:.2f} | Exact 131K OrthDeg1 Ceiling (I_2048): SINK={orth_ceil['sink']:+.3f} BODY={orth_ceil['body']:+.3f} DEC={orth_ceil['dec']:+.3f}] ---", flush=True)
        layer_out: Dict[str, Any] = {"sc": round(sc_L, 3), "orth_131k_ceil": orth_ceil, "sources": {}}

        for sname, cap_dict in sources:
            mu_s, Sig_s, Cp_s, cov_s = moments_from_X(cap_dict[L]["all"], rw_f, T_UNIF)
            c0_s, c1_s, _ = compute_hermite_c012_0tok(chunks_L, mu_s, Sig_s, MCAP_UNIF)
            base_s = build_layer_radial_carrier_flower_op(
                chunks_L, c0_s, c1_s, sc_L, mu_s, Sig_s, cov_s, [], [],
                K_r=32, r_m=32, n_petals=0, K_q=0, r_q=0, store_on_gpu=True,
            )
            e0_s = base_s["e0"]
            P_s = eye_D - torch.outer(e0_s, e0_s)
            Sig_p_s = 0.5 * (P_s @ Sig_s @ P_s + (P_s @ Sig_s @ P_s).T)
            cp_s = fit_isserlis_4way_cp_als(chunks_L, c1_s, sc_L, e0_s, Sig_p_s, Cp_s, eye_D, M=2048, n_sweeps=8)
            op = {"base": base_s, "cp": cp_s}

            sc_d = {}
            for k, xk in p_splits.items():
                yh = eval_layer_cp_rcm(xk, P_ev[k], op, 32, 32, 32, True, "sig_perp")
                sc_d[k] = {
                    "r2": round(eval_metric_r2(Y_sm[k], yh, None), 3),
                    "rms": round(float(yh.norm().item() / Y_sm[k].norm().clamp_min(1e-6).item()), 2),
                }
            layer_out["sources"][sname] = sc_d
            print(
                f"  [{sname:20s}] SINK: R2={sc_d['sink']['r2']:+.3f} ({sc_d['sink']['rms']:.2f}x) | "
                f"BODY: R2={sc_d['body']['r2']:+.3f} ({sc_d['body']['rms']:.2f}x) | "
                f"DEC: R2={sc_d['dec']['r2']:+.3f} ({sc_d['dec']['rms']:.2f}x)",
                flush=True,
            )
            del base_s, cp_s, op

        results[f"L{L:02d}"] = layer_out
        del chunks_L
        torch.cuda.empty_cache()

    out_p = out_dir / "zt_iter32c_fullseq_corebpe_body_sink_dec_xray.json"
    _atomic_json_save(
        {
            "phase": "zt_iter32c_fullseq_corebpe_body_sink_dec_xray",
            "external_datasets_used": 0,
            "regression_used": 0,
            "pruning_used": 0,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "results": results,
        },
        out_p,
    )
    print(f"\n[zt_iter32c] COMPLETE in {(time.time()-t0)/60:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
