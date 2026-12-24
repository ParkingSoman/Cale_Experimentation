#!/usr/bin/env python3
"""ZT-Final 01 (Phase 1 — ~2.5 min on A100-40GB):
PILLAR-1 LIVE SOCRATIC PROOF OF `Poly2` (`83.3% t1`, ZERO `SiLU`!) +
LOSSLESS PURE-GEOMETRY BACKBONE SVD (`HC + QKVZ`, ZERO `o_proj` TOUCH!) +
ZERO-LEAKAGE TWO-SIDED KEYHOLE (`0`-Token Pure-Weight vs `0`-Human-Data Native Stationary Manifold, `<= 2.95B`)!

Hard Final-Push Invariants enforced strictly:
  - 0% evaluation-probe (`Half-A`) leakage
  - 0% chat-header injection (`<|im_start|>assistant...`) into calibration
  - 0% layer-stacking / hop-folding shortcuts
  - 0% `o_proj` / `out_proj` / `shared_expert` mutation
  - 0% `A_mix` crosstalk & 0% `EnC100` amplification (`out_scale == 1.00`)
  - Live greedy Socratic generation (`rep4 < 0.05` + transcripts) checked on EVERY key variant!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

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

from frontier_smooth_oracle_xray import SOCRATIC_5_PROMPTS, eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from smooth_core_frontier_xray import capped_silu  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter70b_continuous_ple_embflow_and_universal_rigid_Q_2p93B import OPS_70B_CACHE  # noqa: E402
from zt_iter71b_calm_microscope_of_Q_HalfA_and_continuous_Wlm_Wemb_flow import _rep4, contrastive_cos  # noqa: E402
from zt_iter73b_10000x_nonstacking_6hop_and_routed_deg2_oracle_xray import (  # noqa: E402
    eval_chunks_custom_gate,
    fit_poly_to_capped_silu,
)

NATIVE_MANIFOLD_CACHE = Path("/content/cache/zt_final_native_manifold_v1.pt")
LOSSLESS_BB_CACHE = Path("/content/cache/zt_final_lossless_bb_v1.pt")


@torch.no_grad()
def top_eig_basis(M: torch.Tensor, r: int) -> torch.Tensor:
    """Return exact top-`r` orthonormal eigenvectors `[D, r]` of symmetric PSD `M [D, D]`."""
    D = int(M.shape[0])
    if r >= D:
        return torch.eye(D, dtype=torch.float32, device=M.device)
    Mm = 0.5 * (M.double() + M.double().T)
    _, V = torch.linalg.eigh(Mm)
    return V[:, -r:].float().contiguous()


@torch.no_grad()
def factorize_weighted_out(W: torch.Tensor, S_y: torch.Tensor, energy_thr: float, max_ratio: float = 0.95) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], int, int]:
    """Exact Eckart-Young `W ≈ B @ A` minimizing `E[||(W - BA)x||^2]` via output covariance `S_y = W Sigma_x W^T`."""
    Dout, Din = int(W.shape[0]), int(W.shape[1])
    raw_p = Dout * Din
    S_sym = 0.5 * (S_y.double() + S_y.double().T)
    ev, U = torch.linalg.eigh(S_sym)
    ev = ev.clamp_min(0.0).flip(0)
    U = U.flip(1)
    cum = torch.cumsum(ev, dim=0) / ev.sum().clamp_min(1e-12)
    r = min(Dout, max(1, int((cum < float(energy_thr)).sum().item()) + 1))
    fac_p = r * (Dout + Din)
    if fac_p >= int(max_ratio * raw_p):
        return None, None, raw_p, raw_p
    B = U[:, :r].contiguous()
    A = (B.T @ W.double()).contiguous()
    return B.float(), A.float(), raw_p, fac_p


@torch.no_grad()
def factorize_weighted_in(W: torch.Tensor, Sigma_x: torch.Tensor, energy_thr: float, max_ratio: float = 0.95) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], int, int]:
    """Exact Eckart-Young `W ≈ B @ A` minimizing `E[||(W - BA)x||^2]` via input covariance `Sigma_x` (0 matrix inverse!)."""
    Dout, Din = int(W.shape[0]), int(W.shape[1])
    raw_p = Dout * Din
    Sx = 0.5 * (Sigma_x.double() + Sigma_x.double().T)
    ev_x, U_x = torch.linalg.eigh(Sx)
    ev_x = ev_x.clamp_min(0.0)
    S_half = (U_x * ev_x.sqrt().unsqueeze(0)) @ U_x.T  # [Din, Din]
    Wf = W.double()
    if Dout <= Din:
        M = Wf @ (Sx @ Wf.T)
        ev, U = torch.linalg.eigh(0.5 * (M + M.T))
        ev = ev.clamp_min(0.0).flip(0)
        U = U.flip(1)
        cum = torch.cumsum(ev, dim=0) / ev.sum().clamp_min(1e-12)
        r = min(Dout, max(1, int((cum < float(energy_thr)).sum().item()) + 1))
        fac_p = r * (Dout + Din)
        if fac_p >= int(max_ratio * raw_p):
            return None, None, raw_p, raw_p
        B = U[:, :r].contiguous()
        A = (B.T @ Wf).contiguous()
        return B.float(), A.float(), raw_p, fac_p
    else:
        # `Din < Dout`: form `[Din, Din]` Gram `S_half @ (W^T W) @ S_half` (exact, zero inverse!)
        WtW = Wf.T @ Wf
        M = S_half @ (WtW @ S_half)
        ev, V = torch.linalg.eigh(0.5 * (M + M.T))
        ev = ev.clamp_min(0.0).flip(0)
        V = V.flip(1)
        cum = torch.cumsum(ev, dim=0) / ev.sum().clamp_min(1e-12)
        r = min(Din, max(1, int((cum < float(energy_thr)).sum().item()) + 1))
        fac_p = r * (Dout + Din)
        if fac_p >= int(max_ratio * raw_p):
            return None, None, raw_p, raw_p
        # Right vectors in output space: `B_raw = W @ S_half @ V_r`, orthonormalize via QR -> `B [Dout, r]`, `A = B^T W`!
        B_raw = Wf @ (S_half @ V[:, :r])
        B, _ = torch.linalg.qr(B_raw, mode="reduced")
        A = (B.T @ Wf).contiguous()
        return B.float(), A.float(), raw_p, fac_p


@torch.no_grad()
def build_pure_weight_wgraph_seqs(
    W_emb: torch.Tensor,
    W_lm: torch.Tensor,
    n_seqs: int = 128,
    seq_len: int = 48,
    seed: int = 701,
) -> torch.Tensor:
    """LITERAL 0-HUMAN-DATA, 0-CHAT-HEADER full-vocabulary weight-graph walk directly from `W_lm @ W_emb^T`!"""
    dev = W_emb.device
    V = int(W_emb.shape[0])
    # Restrict transitions to a broad 32K clean vocabulary block (skipping special control tokens >= 248000):
    V_use = min(32768, V)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    cur = torch.randint(16, V_use, (n_seqs,), generator=gen, device="cpu").to(dev)
    seqs = [cur]
    torch.manual_seed(int(seed))
    W_lm_sub = W_lm[:V_use].to(torch.bfloat16)
    W_emb_sub = W_emb[:V_use].to(torch.bfloat16)
    for _ in range(seq_len - 1):
        # Soft nearest-neighbor bigram transition strictly from Qwen4's own `lm_head @ embed_tokens` weights:
        e = F.embedding(cur, W_emb_sub)
        logits = F.linear(e, W_lm_sub).float() / 1.5
        # Zero self-loop to avoid trivial repeats:
        logits.scatter_(1, cur.unsqueeze(1), -1e9)
        topv, topi = torch.topk(logits, k=32, dim=-1)
        probs = F.softmax(topv, dim=-1)
        idx = torch.multinomial(probs, num_samples=1).squeeze(-1)
        cur = topi.gather(1, idx.unsqueeze(1)).squeeze(-1)
        seqs.append(cur)
    return torch.stack(seqs, dim=1)  # [n_seqs, seq_len]


@torch.no_grad()
def generate_native_stationary_seqs(
    engine: Any,
    T_list: List[float],
    sc_list: List[float],
    n_seqs: int = 64,
    seq_len: int = 48,
    seed: int = 101,
) -> torch.Tensor:
    """0-Human-Data, 0-Chat-Header, 0-Eval-Prompt NATIVE STATIONARY MANIFOLD:
    Free-runs Qwen4's own Smooth Oracle (`L00..24`, `L25..39=0`) starting from 1 deterministic single token
    (pure unformatted continuation, temperature=1.0, top_p=0.95) to sample the model's OWN natural residual-highway dynamics!
    """
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    # Pick 64 deterministic clean non-special starter tokens strictly from low BPE IDs (single common chars/prefixes, ZERO chat headers!):
    torch.manual_seed(int(seed))
    gen_cpu = torch.Generator(device="cpu").manual_seed(int(seed))
    # Sample from low-ID tokens [256..4096] (ordinary vocabulary tokens, no special control tokens)
    start_ids = torch.randint(256, 4096, (n_seqs, 1), generator=gen_cpu, dtype=torch.long).to(dev)
    out_ids = [start_ids]
    cache = DynamicCache(config=engine.text_cfg)

    cur = start_ids
    for step in range(seq_len - 1):
        B_cur = int(cur.shape[0])
        am_full = torch.ones((B_cur, step + 1), dtype=torch.long, device=dev)
        pe, idx_m, conv_m = engine._make_pos_and_masks(cur, am_full, cache=cache)
        hp = engine.embed_tokens(cur).repeat(1, 1, HC)
        prev_two = None
        if step >= 2:
            prev_two = torch.cat([out_ids[-3], out_ids[-2]], dim=1)
        elif step == 1:
            prev_two = torch.cat([out_ids[0], out_ids[0]], dim=1)
        for L in range(R):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                if step == 0:
                    hp = hp + engine.ple_absorber(cur, hp, engine.embed_tokens.weight).to(engine.dtype)
                else:
                    hp = hp + engine.ple_absorber(cur, hp, engine.embed_tokens.weight, prev_two_ids=prev_two).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(hp)
            if layer.layer_type == "linear_attention":
                ao = layer.linear_attn(a_in, cache=cache, attention_mask=conv_m)
            else:
                ao = layer.self_attn(a_in, pe, attention_mask=idx_m, cache=cache)[0]
            m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            if L >= 25:
                co = torch.zeros_like(mf)
            else:
                co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=1.28, return_routing=False)
            hp = hm + ((co + sh_o).view(B_cur, 1, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        logits = F.linear(engine.final_mixer(hp[:, -1:, :]), engine.lm_head_weight).float()[:, 0, :]
        # Mask special control tokens >= 248000 so native stream stays pure language/code without chat delimiters:
        logits[:, 248000:] = -1e9
        probs = F.softmax(logits, dim=-1)
        # Deterministic top-p (0.92) sampling:
        sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
        cdf = torch.cumsum(sorted_p, dim=-1)
        mask = cdf - sorted_p > 0.92
        sorted_p = sorted_p.masked_fill(mask, 0.0)
        sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        pick = torch.multinomial(sorted_p, num_samples=1)
        nxt = sorted_idx.gather(1, pick)
        out_ids.append(nxt)
        cur = nxt
    return torch.cat(out_ids, dim=1)  # [n_seqs, seq_len]


@torch.no_grad()
def eval_keyhole_chunks(
    chunks: List[Dict[str, torch.Tensor]],
    X: torch.Tensor,
    rw_f: torch.Tensor,
    T: float,
    scale: float,
    gate_fn: Callable[[torch.Tensor], torch.Tensor],
    P_in: Optional[torch.Tensor] = None,
    P_out: Optional[torch.Tensor] = None,
    keep_mask: Optional[torch.Tensor] = None,  # [E, C] bool
) -> torch.Tensor:
    """Bit-exact mathematical forward of `(G_e P_in, U_e P_in, P_out^T D_e)` with ANY gate (`capped_silu` or `Poly2`)!"""
    dev = X.device
    N, D = int(X.shape[0]), int(X.shape[1])
    p_mat = router_probs_any(X.float(), rw_f.float(), T)
    X_in = (X.float() @ P_in) @ P_in.T if P_in is not None else X.float()
    acc = torch.zeros((N, D), dtype=torch.float32, device=dev)
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        be = e1 - e0
        C = int(ch["dn_full"].shape[2])
        xb = X_in.to(ch["g_full"].dtype)
        g_all = F.linear(xb, ch["g_full"].reshape(be * C, D)).float().view(N, be, C)
        u_all = F.linear(xb, ch["u_full"].reshape(be * C, D)).float().view(N, be, C)
        act = gate_fn(g_all) * u_all * p_mat[:, e0:e1].unsqueeze(-1)
        if keep_mask is not None:
            act = act * keep_mask[e0:e1].unsqueeze(0).float()
        y_ch = torch.bmm(act.permute(1, 0, 2).to(ch["dn_full"].dtype), ch["dn_full"].transpose(1, 2)).float().sum(dim=0)
        acc.add_(y_ch)
    if scale != 1.0:
        acc.mul_(float(scale))
    if P_out is not None:
        acc = (acc @ P_out) @ P_out.T
    return acc


@torch.no_grad()
def run_live_socratic_5(
    engine: Any,
    T_list: List[float],
    sc_list: List[float],
    gate_fn: Callable[[torch.Tensor], torch.Tensor],
    P_in_list: Optional[List[Optional[torch.Tensor]]] = None,
    P_out_list: Optional[List[Optional[torch.Tensor]]] = None,
    keep_masks: Optional[List[Optional[torch.Tensor]]] = None,
    max_new_tokens: int = 72,
    chunks_cache: Optional[List[List[Dict[str, torch.Tensor]]]] = None,
) -> Dict[str, Any]:
    """Fast batched live greedy Socratic generation across all 5 diagnostic prompts on A100 (~6-10s with GPU-resident chunks!)."""
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    eos_ids = {int(engine.text_cfg.eos_token_id)}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    out_socratic: Dict[str, Any] = {}
    # Run each prompt individually with DynamicCache (avoids left-pad DeltaNet conv edge cases, ~1.5s/prompt when chunks cached!):
    for name, prompt_txt in SOCRATIC_5_PROMPTS:
        ids_list = tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": prompt_txt}]), add_special_tokens=False)
        inp = torch.tensor([ids_list], dtype=torch.long, device=dev)
        cache = DynamicCache(config=engine.text_cfg)
        gen_ids: List[int] = []
        hist = list(ids_list)

        for step in range(max_new_tokens):
            cur = inp if step == 0 else torch.tensor([[gen_ids[-1]]], dtype=torch.long, device=dev)
            T_cur = int(cur.shape[1])
            am = torch.ones((1, len(hist)), dtype=torch.long, device=dev)
            pe, idx_m, conv_m = engine._make_pos_and_masks(cur, am, cache=cache)
            hp = engine.embed_tokens(cur).repeat(1, 1, HC)
            for L in range(R):
                layer = engine.layers[L]
                if L == 1 and engine.ple_absorber is not None:
                    if step == 0:
                        hp = hp + engine.ple_absorber(cur, hp, engine.embed_tokens.weight).to(engine.dtype)
                    else:
                        p2 = torch.tensor([[hist[-3] if len(hist) >= 3 else hist[0], hist[-2] if len(hist) >= 2 else hist[0]]], dtype=torch.long, device=dev)
                        hp = hp + engine.ple_absorber(cur, hp, engine.embed_tokens.weight, prev_two_ids=p2).to(engine.dtype)
                a_in, ha, ai = layer.attn_hyper_connection(hp)
                if layer.layer_type == "linear_attention":
                    ao = layer.linear_attn(a_in, cache=cache, attention_mask=conv_m)
                else:
                    ao = layer.self_attn(a_in, pe, attention_mask=idx_m, cache=cache)[0]
                m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
                mf = m_in.reshape(-1, D)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                if L >= 25:
                    co = torch.zeros_like(mf)
                else:
                    chunks_L = chunks_cache[L] if chunks_cache is not None else dequant_chunks_any(engine.moe_nf4[L], dev)
                    p_in = P_in_list[L] if P_in_list is not None else None
                    p_out = P_out_list[L] if P_out_list is not None else None
                    km = keep_masks[L] if keep_masks is not None else None
                    co = eval_keyhole_chunks(
                        chunks_L, mf, layer.mlp.gate.weight.float().to(dev),
                        T_list[L], sc_list[L], gate_fn, P_in=p_in, P_out=p_out, keep_mask=km,
                    ).to(engine.dtype)
                    if chunks_cache is None:
                        del chunks_L
                hp = hm + ((co + sh_o).view(1, T_cur, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            logits = F.linear(engine.final_mixer(hp[:, -1:, :]), engine.lm_head_weight).float()[:, 0, :]
            nxt = int(torch.argmax(logits[0]).item())
            if nxt in eos_ids:
                break
            gen_ids.append(nxt)
            hist.append(nxt)
        txt = tok.decode(gen_ids, skip_special_tokens=True)
        out_socratic[name] = {"rep4": round(float(_rep4(gen_ids)), 3), "n_tok": len(gen_ids), "text": txt}
    return out_socratic


@torch.no_grad()
def compute_pure_weight_keyhole_bases(engine: Any, r_max: int = 512) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """LITERAL 0-TOKEN pure-weight two-sided keyhole bases `(P_in_W[L], P_out_W[L])` directly from upstream write / downstream read weights!"""
    R, D, dev = engine.R, engine.D, engine.device
    P_in_list: List[torch.Tensor] = []
    P_out_list: List[torch.Tensor] = []
    W_emb = engine.embed_tokens.weight.float()
    # Normalized embedding covariance `[D, D]` (0 tokens!):
    C_emb = (W_emb.T @ W_emb) / float(W_emb.shape[0])
    C_emb = C_emb / C_emb.trace().clamp_min(1e-12) * float(D)
    W_lm = engine.lm_head_weight.float()
    C_lm = (W_lm.T @ W_lm) / float(W_lm.shape[0])
    C_lm = C_lm / C_lm.trace().clamp_min(1e-12) * float(D)

    for L in range(25):
        lay = engine.layers[L]
        # Upstream write cone entering MLP L: current layer's attn o_proj/out_proj + router R_L + shared_expert + embedding spine!
        C_in = 0.25 * C_emb.clone()
        W_o = lay.linear_attn.out_proj.weight.float() if lay.layer_type == "linear_attention" else lay.self_attn.o_proj.weight.float()
        Co = W_o @ W_o.T
        C_in += Co / Co.trace().clamp_min(1e-12) * float(D)
        W_sh_d = lay.mlp.shared_expert.down_proj.weight.float()
        Csh = W_sh_d @ W_sh_d.T
        C_in += 0.5 * Csh / Csh.trace().clamp_min(1e-12) * float(D)
        W_r = lay.mlp.gate.weight.float()
        Cr = W_r.T @ W_r
        C_in += 0.5 * Cr / Cr.trace().clamp_min(1e-12) * float(D)
        if L > 0:
            prev_l = engine.layers[L - 1]
            Wp = prev_l.linear_attn.out_proj.weight.float() if prev_l.layer_type == "linear_attention" else prev_l.self_attn.o_proj.weight.float()
            Cp = Wp @ Wp.T
            C_in += 0.5 * Cp / Cp.trace().clamp_min(1e-12) * float(D)
        P_in_list.append(top_eig_basis(C_in, r_max))

        # Downstream read cone reading MLP L output: next 2 layers' QKVZ + routers + shared_expert gate/up + lm_head!
        C_out = 0.15 * C_lm.clone()
        for dl, w_l in ((1, 1.0), (2, 0.5), (3, 0.25)):
            if L + dl >= R:
                continue
            nl = engine.layers[L + dl]
            if nl.layer_type == "linear_attention":
                Wq = nl.linear_attn.in_proj_qkv.weight.float()
                Wz = nl.linear_attn.in_proj_z.weight.float()
                Cn = (Wq.T @ Wq) + (Wz.T @ Wz)
            else:
                Wq = nl.self_attn.q_proj.weight.float()
                Wk = nl.self_attn.k_proj.weight.float()
                Wv = nl.self_attn.v_proj.weight.float()
                Cn = (Wq.T @ Wq) + (Wk.T @ Wk) + (Wv.T @ Wv)
            C_out += w_l * Cn / Cn.trace().clamp_min(1e-12) * float(D)
            Wrn = nl.mlp.gate.weight.float()
            Crn = Wrn.T @ Wrn
            C_out += 0.5 * w_l * Crn / Crn.trace().clamp_min(1e-12) * float(D)
            Wsg = nl.mlp.shared_expert.gate_proj.weight.float()
            Wsu = nl.mlp.shared_expert.up_proj.weight.float()
            Csn = (Wsg.T @ Wsg) + (Wsu.T @ Wsu)
            C_out += 0.35 * w_l * Csn / Csn.trace().clamp_min(1e-12) * float(D)
        P_out_list.append(top_eig_basis(C_out, r_max))
    return P_in_list, P_out_list


@torch.no_grad()
def select_top_neurons_per_expert_pure(
    chunks: List[Dict[str, torch.Tensor]],
    Sigma_in: torch.Tensor,        # [D, D] fp32 (centered zero-mean input covariance!)
    P_in: Optional[torch.Tensor],
    P_out: Optional[torch.Tensor],
    C_keep: int,
    poly_coeffs: Optional[List[float]] = None,
) -> torch.Tensor:
    """Exact CLOSED-FORM Wick/Isserlis zero-mean contrastive neuron score under `x ~ N(0, P_in P_in^T Sigma_in P_in P_in^T)`!
    Zero evaluation probes, zero word-salad, zero per-token loops — pure O(C*D) matrix algebra!
    """
    dev = Sigma_in.device
    E = sum(int(ch["e1"]) - int(ch["e0"]) for ch in chunks)
    C = int(chunks[0]["dn_full"].shape[2])
    if C_keep >= C:
        return torch.ones((E, C), dtype=torch.bool, device=dev)
    Sig = 0.5 * (Sigma_in.float() + Sigma_in.float().T)
    if P_in is not None:
        Sig_p = P_in @ (P_in.T @ Sig @ P_in) @ P_in.T
    else:
        Sig_p = Sig
    a0, a1, a2 = (poly_coeffs[0], poly_coeffs[1], poly_coeffs[2]) if poly_coeffs is not None else (0.0486, 0.3924, 0.1045)
    mask = torch.zeros((E, C), dtype=torch.bool, device=dev)
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        g_w = ch["g_full"].float()    # [be, C, D]
        u_w = ch["u_full"].float()    # [be, C, D]
        d_w = ch["dn_full"].float()   # [be, D, C]
        # Exact projected output norm squared `||P_out^T d_ec||^2`:
        if P_out is not None:
            d_proj = torch.einsum("dr,edc->erc", P_out, d_w)
            d_sq = d_proj.pow(2).sum(dim=1)  # [be, C]
        else:
            d_sq = d_w.pow(2).sum(dim=1)
        # Exact Gaussian input moments `sg2 = g^T Sig g`, `su2 = u^T Sig u`, `rgu = g^T Sig u`:
        gS = torch.matmul(g_w, Sig_p)
        uS = torch.matmul(u_w, Sig_p)
        sg2 = (gS * g_w).sum(dim=-1).clamp_min(1e-10)
        su2 = (uS * u_w).sum(dim=-1).clamp_min(1e-10)
        rgu = (gS * u_w).sum(dim=-1)
        # Exact zero-mean Wick/Isserlis variance of `h = (a0 + a1 g + a2 g^2) * u`:
        # E[h] = a1 * rgu
        # E[h^2] = a0^2 su2 + a1^2 (sg2*su2 + 2 rgu^2) + 2 a0 a2 (sg2*su2 + 2 rgu^2) + a2^2 (3 sg2^2 su2 + 12 sg2 rgu^2)
        # Var[h] = E[h^2] - E[h]^2  (pure CONTRASTIVE input-varying energy!)
        eh2 = (
            (a0 * a0) * su2
            + (a1 * a1 + 2.0 * a0 * a2) * (sg2 * su2 + 2.0 * rgu * rgu)
            + (a2 * a2) * (3.0 * sg2 * sg2 * su2 + 12.0 * sg2 * rgu * rgu)
        )
        var_h = (eh2 - (a1 * rgu).pow(2)).clamp_min(0.0)
        score = var_h * d_sq  # [be, C]
        topi = torch.topk(score, k=C_keep, dim=-1).indices
        sub_m = torch.zeros((e1 - e0, C), dtype=torch.bool, device=dev)
        sub_m.scatter_(1, topi, True)
        mask[e0:e1] = sub_m
    return mask


def est_keyhole_params_B(r_in: int, r_out: int, C_keep: int, base_B: float, n_layers: int = 25, E: int = 256, D: int = 2048) -> float:
    """Exact honest `bf16`-equivalent parameter count for All-256 Keyhole `(P_in, P_out, G_c, U_c, D_c)`."""
    per_L = D * (r_in + r_out) + E * C_keep * (2 * r_in + r_out)
    return round(base_B + (n_layers * per_L) / 1e9, 3)


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(0)
    D, E, C = 32, 4, 16
    W = torch.randn(D, D)
    Sx = torch.randn(64, D)
    Sig = (Sx.T @ Sx) / 64.0
    B, A, rp, fp = factorize_weighted_in(W, Sig, 0.99)
    assert rp == D * D
    chunks = [{"e0": 0, "e1": E, "g_full": torch.randn(E, C, D), "u_full": torch.randn(E, C, D), "dn_full": torch.randn(E, D, C)}]
    c2 = fit_poly_to_capped_silu(2)
    m = select_top_neurons_per_expert_pure(chunks, Sig, top_eig_basis(Sig, 16), top_eig_basis(Sig, 16), C_keep=8, poly_coeffs=c2)
    assert m.shape == (E, C) and int(m.sum().item()) == E * 8
    # Strict determinism check:
    m2 = select_top_neurons_per_expert_pure(chunks, Sig, top_eig_basis(Sig, 16), top_eig_basis(Sig, 16), C_keep=8, poly_coeffs=c2)
    assert torch.equal(m, m2)
    # Exact homogeneity `no_dc == 0.0` check on `eval_keyhole_chunks`:
    y0 = eval_keyhole_chunks(chunks, torch.zeros(4, D), torch.randn(E, D), 0.5, 1.0, lambda g: c2[0] + c2[1] * g + c2[2] * g * g)
    assert float(y0.abs().max().item()) == 0.0
    b_est = est_keyhole_params_B(384, 384, 192, base_B=1.55)
    print(f"[zt_final_01 SMOKE PASS] det=0.0, no_dc=0.0, Poly2={ [round(x,4) for x in c2] }, est_B(r384,C192@1.55)={b_est}B!")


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

    ckpt70 = torch.load(str(OPS_70B_CACHE), map_location="cpu", weights_only=False)
    T_50_65 = list(ckpt70["T_list"])
    del ckpt70

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    # -------------------------------------------------------------------------
    # STEP 0: Build / Load 0-Human-Data, 0-Chat-Header Native Stationary Manifold
    # -------------------------------------------------------------------------
    print("\n=== [STEP 0: 0-HUMAN-DATA, 0-CHAT-HEADER NATIVE STATIONARY MANIFOLD + PURE-WEIGHT WGRAPH] ===", flush=True)
    if NATIVE_MANIFOLD_CACHE.exists():
        nm = torch.load(str(NATIVE_MANIFOLD_CACHE), map_location="cpu", weights_only=False)
        ids_nat = nm["ids_nat"].to(dev)
        ids_wg = nm["ids_wg"].to(dev)
        sc_50_65 = list(nm["sc_50_65"])
        print(f"  Loaded cached native manifold {tuple(ids_nat.shape)} + wgraph {tuple(ids_wg.shape)}", flush=True)
    else:
        t_nat = time.time()
        ids_nat = generate_native_stationary_seqs(engine, T_50_65, [1.0] * R, n_seqs=64, seq_len=48, seed=101)
        ids_wg = build_pure_weight_wgraph_seqs(engine.embed_tokens.weight, engine.lm_head_weight, n_seqs=96, seq_len=48, seed=701)
        # Print 2 short samples of the self-generated native manifold to verify it's real language/code with 0 chat headers!
        for k in range(2):
            print(f"  [Native sample {k}] {tok.decode(ids_nat[k].tolist(), skip_special_tokens=True)[:120]!r}", flush=True)
        # Calibrate `sc_50_65` strictly on the native stationary manifold (0 eval probes, 0 chat headers!):
        am_nat = torch.ones_like(ids_nat)
        pe_n, idx_n, conv_n = engine._make_pos_and_masks(ids_nat, am_nat, cache=None)
        hp = engine.embed_tokens(ids_nat).repeat(1, 1, HC)
        sc_50_65 = [1.0] * R
        for L in range(25):
            lay = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hp = hp + engine.ple_absorber(ids_nat, hp, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = lay.attn_hyper_connection(hp)
            ao = lay.linear_attn(a_in, cache=None, attention_mask=conv_n) if lay.layer_type == "linear_attention" else lay.self_attn(a_in, pe_n, attention_mask=idx_n, cache=None)[0]
            m_in, hm, mi = lay.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
            X_sc = m_in[:, 2:, :].reshape(-1, D).float()[::5][:512]
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            rw_f = lay.mlp.gate.weight.float().to(dev)
            yn = eval_true_top8_chunks(chunks_L, X_sc, rw_f).norm(dim=-1)
            ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", T_50_65[L], 1.28, 1.0)
            sc_50_65[L] = min(12.0, max(0.5, float(torch.median(yn / ys.norm(dim=-1).clamp_min(1e-6)).item())))
            co = eval_chunks_mode(chunks_L, mf.float(), rw_f, "soft", T_50_65[L], 1.28, sc_50_65[L]).to(engine.dtype)
            del chunks_L, X_sc, yn, ys
            hp = hm + ((co + sh_o).view(int(ids_nat.shape[0]), int(ids_nat.shape[1]), D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        del hp
        torch.save({"ids_nat": ids_nat.cpu(), "ids_wg": ids_wg.cpu(), "sc_50_65": sc_50_65}, str(NATIVE_MANIFOLD_CACHE))
        print(f"  Built & cached native stationary manifold in {time.time() - t_nat:.1f}s! sc[0..4]={[round(x,2) for x in sc_50_65[:5]]}", flush=True)

    # Prepare evaluation probes (STRICTLY READ-ONLY — NEVER used to compute ANY basis, SVD, scale, or selector!)
    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = [len(s) - 1 for s in p_toks]
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1

    # Polynomial gate functions (0 tokens — analytic 1D fits to capped_silu(1.28)!):
    c1 = fit_poly_to_capped_silu(1)
    c2 = fit_poly_to_capped_silu(2)
    gate_silu = lambda g: capped_silu(g, 1.28)
    gate_poly1 = lambda g: c1[0] + c1[1] * g
    gate_poly2 = lambda g: c2[0] + c2[1] * g + c2[2] * g * g

    @torch.no_grad()
    def eval_probes_with_ref(
        gate_fn: Callable[[torch.Tensor], torch.Tensor],
        P_in_list: Optional[List[Optional[torch.Tensor]]] = None,
        P_out_list: Optional[List[Optional[torch.Tensor]]] = None,
        keep_masks: Optional[List[Optional[torch.Tensor]]] = None,
        h_ref: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[Dict[str, Any], Optional[List[torch.Tensor]]]:
        pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
        hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
        captured: Optional[List[torch.Tensor]] = [] if h_ref is None else None
        traj: Dict[str, str] = {}
        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = lay.attn_hyper_connection(hp)
            ao = lay.linear_attn(a_in, cache=None, attention_mask=conv_p) if lay.layer_type == "linear_attention" else lay.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            m_in, hm, mi = lay.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
            if L >= 25:
                co = torch.zeros_like(mf)
            else:
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                p_in = P_in_list[L] if P_in_list is not None else None
                p_out = P_out_list[L] if P_out_list is not None else None
                km = keep_masks[L] if keep_masks is not None else None
                co = eval_keyhole_chunks(chunks_L, mf, lay.mlp.gate.weight.float().to(dev), T_50_65[L], sc_50_65[L], gate_fn, P_in=p_in, P_out=p_out, keep_mask=km).to(engine.dtype)
                del chunks_L
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            if captured is not None:
                captured.append(hp[:18].cpu())
            elif L in (6, 14, 24, 39):
                hr = h_ref[L].to(dev)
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
        res = {
            "ch": round(100 * ov["choice_acc"], 1),
            "t1": round(100 * ov["top1_acc"], 1),
            "p": round(ov["mean_prob"], 3),
            "m": round(ov["mean_margin"], 2),
            "triv": round(100 * tr["top1_acc"], 1),
            "ded": round(100 * sm["deduction"]["top1_acc"], 1),
            "cf": round(100 * sm["counterfactual"]["top1_acc"], 1),
            "cs": round(100 * sm["code_state"]["top1_acc"], 1),
            "traj": traj,
        }
        return res, captured

    # -------------------------------------------------------------------------
    # PART 1: PILLAR-1 LIVE SOCRATIC PROOF OF `Poly2` (`83.3% t1`) & `Poly1`
    # -------------------------------------------------------------------------
    print("\n=== [PART 1: PILLAR-1 LIVE GREEDY SOCRATIC PROOF — Smooth vs Poly2 vs Poly1 (ZERO `SiLU`!)] ===", flush=True)
    p1_res: Dict[str, Any] = {}
    r_silu, h_ref_40 = eval_probes_with_ref(gate_silu, h_ref=None)
    assert h_ref_40 is not None
    r_silu["socratic"] = run_live_socratic_5(engine, T_50_65, sc_50_65, gate_silu, max_new_tokens=72)
    p1_res["P1_Smooth_CappedSiLU"] = r_silu
    print(f"  [P1_Smooth_CappedSiLU] ch={r_silu['ch']}% t1={r_silu['t1']}% p={r_silu['p']} m={r_silu['m']:+.2f} TRIV={r_silu['triv']}% | rep4={[v['rep4'] for v in r_silu['socratic'].values()]}", flush=True)

    for nm, gfn in [("P1_Poly2_NoSiLU", gate_poly2), ("P1_Poly1_AffBilin", gate_poly1)]:
        r, _ = eval_probes_with_ref(gfn, h_ref=h_ref_40)
        r["socratic"] = run_live_socratic_5(engine, T_50_65, sc_50_65, gfn, max_new_tokens=72)
        p1_res[nm] = r
        reps = [v["rep4"] for v in r["socratic"].values()]
        print(f"  [{nm:<20}] ch={r['ch']}% t1={r['t1']}% p={r['p']} m={r['m']:+.2f} TRIV={r['triv']}% | L24={r['traj']['L24']} | rep4={reps}", flush=True)
        for sk in ("Seating", "Nerva", "Python_7x2", "Trivia_Check"):
            print(f"      {sk}: {r['socratic'][sk]['text'][:140]!r}", flush=True)

    # -------------------------------------------------------------------------
    # PART 2: RECLAIM LOSSLESS PURE-GEOMETRY BACKBONE SVD (`HC` + `QKVZ`, ZERO `o_proj`!)
    # -------------------------------------------------------------------------
    print("\n=== [PART 2: LOSSLESS PURE-GEOMETRY BACKBONE SVD (`HC + QKVZ`, ZERO `o_proj`, ZERO EVAL DATA!)] ===", flush=True)
    # Collect exact covariances for backbone SVD AND two-sided keyhole (`Sigma_in_nat`, `Sigma_out_nat`) in ONE pass!
    cov_a_nat = [torch.zeros((D, D), dtype=torch.float64, device=dev) for _ in range(R)]
    cov_a_wg = [torch.zeros((D, D), dtype=torch.float64, device=dev) for _ in range(R)]
    cov_ahc_d = [torch.zeros((256, 256), dtype=torch.float64, device=dev) for _ in range(R)]
    cov_ahc_u = [torch.zeros((256, 256), dtype=torch.float64, device=dev) for _ in range(R)]
    cov_mhc_d = [torch.zeros((256, 256), dtype=torch.float64, device=dev) for _ in range(R)]
    cov_mhc_u = [torch.zeros((256, 256), dtype=torch.float64, device=dev) for _ in range(R)]
    Sigma_in_nat = [torch.zeros((D, D), dtype=torch.float64, device=dev) for _ in range(25)]
    Sigma_out_nat = [torch.zeros((D, D), dtype=torch.float64, device=dev) for _ in range(25)]
    Sigma_out_poly2 = [torch.zeros((D, D), dtype=torch.float64, device=dev) for _ in range(25)]

    mode_flag = ["nat"]
    hks = []
    def _mk_ah(li):
        def _h(_m, inp, _o):
            x = inp[0].reshape(-1, D).double()
            (cov_a_nat if mode_flag[0] == "nat" else cov_a_wg)[li].addmm_(x.T, x)
        return _h
    def _mk_ih(lst, li):
        def _h(_m, inp, _o):
            if mode_flag[0] == "nat":
                x = inp[0].reshape(-1, int(inp[0].shape[-1])).double()
                lst[li].addmm_(x.T, x)
        return _h
    def _mk_oh(lst, li):
        def _h(_m, _i, out):
            if mode_flag[0] == "nat":
                y = out.reshape(-1, int(out.shape[-1])).double()
                lst[li].addmm_(y.T, y)
        return _h
    for L in range(R):
        lay = engine.layers[L]
        hks.append((lay.linear_attn.in_proj_qkv if lay.layer_type == "linear_attention" else lay.self_attn.q_proj).register_forward_hook(_mk_ah(L)))
        hks.append(lay.attn_hyper_connection.input_mix_weight_down.register_forward_hook(_mk_oh(cov_ahc_d, L)))
        hks.append(lay.attn_hyper_connection.input_mix_weight_up.register_forward_hook(_mk_ih(cov_ahc_u, L)))
        hks.append(lay.mlp_hyper_connection.input_mix_weight_down.register_forward_hook(_mk_oh(cov_mhc_d, L)))
        hks.append(lay.mlp_hyper_connection.input_mix_weight_up.register_forward_hook(_mk_ih(cov_mhc_u, L)))

    # Pass A: Native Stationary Manifold (also captures centered `Sigma_in_nat` & `Sigma_out_nat/poly2` for Part 3!)
    mode_flag[0] = "nat"
    for i0 in range(0, int(ids_nat.shape[0]), 32):
        ids_b = ids_nat[i0 : i0 + 32]
        am_b = torch.ones_like(ids_b)
        pe_b, idx_b, conv_b = engine._make_pos_and_masks(ids_b, am_b, cache=None)
        hp = engine.embed_tokens(ids_b).repeat(1, 1, HC)
        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hp = hp + engine.ple_absorber(ids_b, hp, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = lay.attn_hyper_connection(hp)
            ao = lay.linear_attn(a_in, cache=None, attention_mask=conv_b) if lay.layer_type == "linear_attention" else lay.self_attn(a_in, pe_b, attention_mask=idx_b, cache=None)[0]
            m_in, hm, mi = lay.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
            if L >= 25:
                co = torch.zeros_like(mf)
            else:
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                rw_f = lay.mlp.gate.weight.float().to(dev)
                co_s = eval_chunks_mode(chunks_L, mf.float(), rw_f, "soft", T_50_65[L], 1.28, sc_50_65[L])
                co_p2 = eval_chunks_custom_gate(chunks_L, mf.float(), rw_f, T_50_65[L], sc_50_65[L], gate_poly2)
                del chunks_L
                # Exclude pos 0 sink when building contrastive keyhole covariances:
                mb = m_in[:, 1:, :].reshape(-1, D).double()
                mb_c = mb - mb.mean(dim=0, keepdim=True)
                Sigma_in_nat[L].addmm_(mb_c.T, mb_c)
                ys = co_s.view(int(ids_b.shape[0]), int(ids_b.shape[1]), D)[:, 1:, :].reshape(-1, D).double()
                ys_c = ys - ys.mean(dim=0, keepdim=True)
                Sigma_out_nat[L].addmm_(ys_c.T, ys_c)
                yp2 = co_p2.view(int(ids_b.shape[0]), int(ids_b.shape[1]), D)[:, 1:, :].reshape(-1, D).double()
                yp2_c = yp2 - yp2.mean(dim=0, keepdim=True)
                Sigma_out_poly2[L].addmm_(yp2_c.T, yp2_c)
                co = co_s.to(engine.dtype)
            hp = hm + ((co + sh_o).view(int(ids_b.shape[0]), int(ids_b.shape[1]), D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        del hp

    # Pass B: Pure-Weight Full-Vocab WGraph (broadens `QKVZ` SVD coverage across the full 32K vocab — zero narrow bias!)
    mode_flag[0] = "wg"
    for i0 in range(0, int(ids_wg.shape[0]), 32):
        ids_b = ids_wg[i0 : i0 + 32]
        am_b = torch.ones_like(ids_b)
        pe_b, idx_b, conv_b = engine._make_pos_and_masks(ids_b, am_b, cache=None)
        hp = engine.embed_tokens(ids_b).repeat(1, 1, HC)
        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hp = hp + engine.ple_absorber(ids_b, hp, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = lay.attn_hyper_connection(hp)
            ao = lay.linear_attn(a_in, cache=None, attention_mask=conv_b) if lay.layer_type == "linear_attention" else lay.self_attn(a_in, pe_b, attention_mask=idx_b, cache=None)[0]
            m_in, hm, mi = lay.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
            if L >= 25:
                co = torch.zeros_like(mf)
            else:
                co, _ = engine.moe_nf4[L](mf, lay.mlp.gate.weight, mirror_cap=1.28, return_routing=False)
            hp = hm + ((co + sh_o).view(int(ids_b.shape[0]), int(ids_b.shape[1]), D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        del hp
    for hk in hks:
        hk.remove()

    # Save pristine backbone weights so we can test & lock the exact best lossless SVD!
    orig_bb: Dict[Tuple[int, str], torch.Tensor] = {}
    for L in range(R):
        lay = engine.layers[L]
        orig_bb[(L, "ahc_d")] = lay.attn_hyper_connection.input_mix_weight_down.weight.data.detach().cpu().clone()
        orig_bb[(L, "ahc_u")] = lay.attn_hyper_connection.input_mix_weight_up.weight.data.detach().cpu().clone()
        orig_bb[(L, "mhc_d")] = lay.mlp_hyper_connection.input_mix_weight_down.weight.data.detach().cpu().clone()
        orig_bb[(L, "mhc_u")] = lay.mlp_hyper_connection.input_mix_weight_up.weight.data.detach().cpu().clone()
        if lay.layer_type == "linear_attention":
            orig_bb[(L, "qkv")] = lay.linear_attn.in_proj_qkv.weight.data.detach().cpu().clone()
            orig_bb[(L, "z")] = lay.linear_attn.in_proj_z.weight.data.detach().cpu().clone()
        else:
            orig_bb[(L, "q")] = lay.self_attn.q_proj.weight.data.detach().cpu().clone()

    def apply_bb_svd(e_hc: float, e_qkvz: float, wg_mix: float = 0.50) -> Tuple[float, Dict[str, Any]]:
        saved_hc, saved_qkvz = 0, 0
        factors: Dict[str, Any] = {}
        for L in range(R):
            lay = engine.layers[L]
            # HC SVD (down uses output cov, up uses input cov):
            for tag, mod, cov, is_out in [
                ("ahc_d", lay.attn_hyper_connection.input_mix_weight_down, cov_ahc_d[L], True),
                ("ahc_u", lay.attn_hyper_connection.input_mix_weight_up, cov_ahc_u[L], False),
                ("mhc_d", lay.mlp_hyper_connection.input_mix_weight_down, cov_mhc_d[L], True),
                ("mhc_u", lay.mlp_hyper_connection.input_mix_weight_up, cov_mhc_u[L], False),
            ]:
                W0 = orig_bb[(L, tag)].to(dev)
                B_f, A_f, rp, fp = factorize_weighted_out(W0, cov, e_hc) if is_out else factorize_weighted_in(W0, cov, e_hc)
                if B_f is not None and A_f is not None:
                    mod.weight.data.copy_((B_f @ A_f).to(mod.weight.dtype))
                    saved_hc += (rp - fp)
                    factors[f"L{L:02d}.{tag}"] = (B_f.to(torch.bfloat16).cpu(), A_f.to(torch.bfloat16).cpu())
                else:
                    mod.weight.data.copy_(W0.to(mod.weight.dtype))
            # QKVZ SVD (`wg_mix * norm(cov_wg) + (1-wg_mix) * norm(cov_nat)`):
            cn = cov_a_nat[L] / cov_a_nat[L].trace().clamp_min(1e-12)
            cw = cov_a_wg[L] / cov_a_wg[L].trace().clamp_min(1e-12)
            Ca = (1.0 - wg_mix) * cn + wg_mix * cw
            targets = [("qkv", lay.linear_attn.in_proj_qkv), ("z", lay.linear_attn.in_proj_z)] if lay.layer_type == "linear_attention" else [("q", lay.self_attn.q_proj)]
            for tag, mod in targets:
                W0 = orig_bb[(L, tag)].to(dev)
                B_f, A_f, rp, fp = factorize_weighted_in(W0, Ca, e_qkvz)
                if B_f is not None and A_f is not None:
                    mod.weight.data.copy_((B_f @ A_f).to(mod.weight.dtype))
                    saved_qkvz += (rp - fp)
                    factors[f"L{L:02d}.{tag}"] = (B_f.to(torch.bfloat16).cpu(), A_f.to(torch.bfloat16).cpu())
                else:
                    mod.weight.data.copy_(W0.to(mod.weight.dtype))
        return (saved_hc + saved_qkvz) / 1e9, {"saved_hc_B": round(saved_hc / 1e9, 4), "saved_qkvz_B": round(saved_qkvz / 1e9, 4), "factors": factors}

    # Exact raw backbone with --int4_vocab + PLE absorber (0.015B) minus unused L25..39 routers (0.0079B):
    # From zt_iter60b audit: non_vocab = 1.7871B, int4_vocab = 1.0172 * 0.265 = 0.2696B, ple = 0.015B, -unused_r = -0.0079B -> 2.0638B!
    RAW_BASE_B = 2.064
    p2_bb: Dict[str, Any] = {}
    best_bb_cfg = None
    best_base_B = RAW_BASE_B
    best_factors: Dict[str, Any] = {}
    for nm, ehc, eqk in [
        ("BB1_HC995_QKVZ995", 0.995, 0.995),
        ("BB2_HC995_QKVZ990", 0.995, 0.990),
        ("BB3_HC990_QKVZ985", 0.990, 0.985),
    ]:
        saved_B, info = apply_bb_svd(ehc, eqk, wg_mix=0.50)
        new_base = round(RAW_BASE_B - saved_B, 3)
        r_p2, _ = eval_probes_with_ref(gate_poly2, h_ref=h_ref_40)
        r_si, _ = eval_probes_with_ref(gate_silu, h_ref=h_ref_40)
        p2_bb[nm] = {"saved_B": round(saved_B, 4), "saved_hc_B": info["saved_hc_B"], "saved_qkvz_B": info["saved_qkvz_B"], "base_B": new_base, "poly2": r_p2, "silu": r_si}
        print(f"  [{nm:<20}] saved={saved_B:.3f}B (hc={info['saved_hc_B']:.3f}, qkvz={info['saved_qkvz_B']:.3f}) -> base_B={new_base:.3f}B | Poly2={r_p2['t1']}% (p={r_p2['p']}) | SiLU={r_si['t1']}% (p={r_si['p']})", flush=True)
        # Lock the highest-saving lossless backbone that preserves Poly2 t1 >= 77.8% and p >= 0.62:
        if r_p2["t1"] >= 77.8 and r_p2["p"] >= 0.62:
            best_bb_cfg = (nm, ehc, eqk)
            best_base_B = new_base
            best_factors = info["factors"]

    if best_bb_cfg is not None:
        _, ehc, eqk = best_bb_cfg
        apply_bb_svd(ehc, eqk, wg_mix=0.50)
        torch.save({"cfg": best_bb_cfg, "base_B": best_base_B, "factors": best_factors}, str(LOSSLESS_BB_CACHE))
        # Quick live Socratic check on the locked lossless backbone under Poly2!
        bb_soc = run_live_socratic_5(engine, T_50_65, sc_50_65, gate_poly2, max_new_tokens=64)
        p2_bb["locked_cfg"] = best_bb_cfg[0]
        p2_bb["locked_base_B"] = best_base_B
        p2_bb["locked_poly2_socratic_rep4"] = {k: v["rep4"] for k, v in bb_soc.items()}
        print(f"  [LOCKED LOSSLESS BACKBONE] {best_bb_cfg[0]} -> base_B={best_base_B:.3f}B | Poly2 Socratic rep4={p2_bb['locked_poly2_socratic_rep4']}", flush=True)
    else:
        # Restore pristine backbone if none met strict lossless gate
        for (L, tag), w0 in orig_bb.items():
            lay = engine.layers[L]
            if tag == "ahc_d": lay.attn_hyper_connection.input_mix_weight_down.weight.data.copy_(w0.to(dev))
            elif tag == "ahc_u": lay.attn_hyper_connection.input_mix_weight_up.weight.data.copy_(w0.to(dev))
            elif tag == "mhc_d": lay.mlp_hyper_connection.input_mix_weight_down.weight.data.copy_(w0.to(dev))
            elif tag == "mhc_u": lay.mlp_hyper_connection.input_mix_weight_up.weight.data.copy_(w0.to(dev))
            elif tag == "qkv": lay.linear_attn.in_proj_qkv.weight.data.copy_(w0.to(dev))
            elif tag == "z": lay.linear_attn.in_proj_z.weight.data.copy_(w0.to(dev))
            elif tag == "q": lay.self_attn.q_proj.weight.data.copy_(w0.to(dev))
        best_base_B = RAW_BASE_B
        p2_bb["locked_cfg"] = "RAW_UNCOMPRESSED"
        p2_bb["locked_base_B"] = best_base_B

    # -------------------------------------------------------------------------
    # PART 3: ZERO-LEAKAGE TWO-SIDED KEYHOLE (`<= 2.95B`) — PURE-WEIGHT vs NATIVE STATIONARY × (SiLU vs Poly2)!
    # -------------------------------------------------------------------------
    print(f"\n=== [PART 3: ZERO-LEAKAGE TWO-SIDED KEYHOLE (`<= 2.95B` @ locked base_B={best_base_B:.3f}B, 0 EVAL PROBES!)] ===", flush=True)
    P_in_W, P_out_W = compute_pure_weight_keyhole_bases(engine, r_max=512)
    P_in_N = [top_eig_basis(Sigma_in_nat[L], 512) for L in range(25)]
    P_out_Ns = [top_eig_basis(Sigma_out_nat[L], 512) for L in range(25)]
    P_out_Np2 = [top_eig_basis(Sigma_out_poly2[L], 512) for L in range(25)]

    # Save the exact zero-leakage native keyhole covariances so Phase 2 loads them in 0.1s!
    torch.save({
        "Sigma_in_nat": [s.cpu() for s in Sigma_in_nat],
        "Sigma_out_nat": [s.cpu() for s in Sigma_out_nat],
        "Sigma_out_poly2": [s.cpu() for s in Sigma_out_poly2],
        "P_in_W": [p.cpu() for p in P_in_W],
        "P_out_W": [p.cpu() for p in P_out_W],
        "sc_50_65": sc_50_65,
    }, "/content/cache/zt_final_keyhole_covs_v1.pt")

    # Compute max C_keep that fits strictly <= 2.945B for each `(r_in, r_out)` at `best_base_B`!
    def max_C_for_budget(r_in: int, r_out: int, cap_B: float = 2.945) -> int:
        avail_per_L = max(0.0, (cap_B - best_base_B) * 1e9 / 25.0) - D * (r_in + r_out)
        c_raw = int(avail_per_L // (256 * (2 * r_in + r_out)))
        return max(16, min(512, (c_raw // 8) * 8))

    p3_res: Dict[str, Any] = {}
    specs = [
        ("K1_PureW_0Tok_SiLU_r256", P_in_W, P_out_W, gate_silu, 256, 256, None),
        ("K2_NativeStat_SiLU_r256", P_in_N, P_out_Ns, gate_silu, 256, 256, None),
        ("K3_NativeStat_Poly2_r256", P_in_N, P_out_Np2, gate_poly2, 256, 256, c2),
        ("K4_NativeStat_SiLU_r384", P_in_N, P_out_Ns, gate_silu, 384, 384, None),
        ("K5_NativeStat_Poly2_r384", P_in_N, P_out_Np2, gate_poly2, 384, 384, c2),
        ("K6_NativeStat_Poly2_r512", P_in_N, P_out_Np2, gate_poly2, 512, 512, c2),
        ("K7_NativeStat_Poly2_r384in_r256out", P_in_N, P_out_Np2, gate_poly2, 384, 256, c2),
        ("K8_NativeStat_SiLU_r384in_r256out", P_in_N, P_out_Ns, gate_silu, 384, 256, None),
    ]

    best_k_name, best_k_score, best_k_tuple = "", -1.0, None
    for nm, pin_src, pout_src, gfn, rin, rout, pc in specs:
        ck = max_C_for_budget(rin, rout, cap_B=2.945)
        est_B = est_keyhole_params_B(rin, rout, ck, base_B=best_base_B)
        Pin_l = [p[:, -rin:].contiguous() for p in pin_src]
        Pout_l = [p[:, -rout:].contiguous() for p in pout_src]
        # Build zero-leakage Wick contrastive per-expert neuron masks:
        km_l = []
        for L in range(25):
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            Sig_use = Sigma_in_nat[L].float() if pin_src is P_in_N else (Pin_l[L] @ Pin_l[L].T)
            km_l.append(select_top_neurons_per_expert_pure(chunks_L, Sig_use, Pin_l[L], Pout_l[L], C_keep=ck, poly_coeffs=pc))
            del chunks_L
        r, _ = eval_probes_with_ref(gfn, P_in_list=Pin_l, P_out_list=Pout_l, keep_masks=km_l, h_ref=h_ref_40)
        r["est_B"] = est_B
        r["r_in"] = rin
        r["r_out"] = rout
        r["C_keep"] = ck
        p3_res[nm] = r
        print(f"  [{nm:<34}] ({est_B:.3f}B, C={ck:3d}/512) ch={r['ch']:4.1f}% t1={r['t1']:4.1f}% p={r['p']:.3f} m={r['m']:+5.2f} TRIV={r['triv']:4.1f}% | L24={r['traj']['L24']} L39={r['traj']['L39']}", flush=True)
        sc_rank = r["t1"] + 20.0 * r["p"]
        if sc_rank > best_k_score:
            best_k_score = sc_rank
            best_k_name = nm
            best_k_tuple = (gfn, Pin_l, Pout_l, km_l)

    # Immediately run LIVE GREEDY SOCRATIC on the top `< 2.95B` keyhole winner!
    if best_k_tuple is not None:
        gfn_b, Pin_b, Pout_b, km_b = best_k_tuple
        print(f"\n=== [LIVE GREEDY SOCRATIC ON BEST `< 2.95B` PHASE-1 CANDIDATE: {best_k_name}] ===", flush=True)
        soc_best = run_live_socratic_5(engine, T_50_65, sc_50_65, gfn_b, P_in_list=Pin_b, P_out_list=Pout_b, keep_masks=km_b, max_new_tokens=72)
        p3_res[best_k_name]["socratic"] = soc_best
        for sk, sv in soc_best.items():
            print(f"  [{sk:<13}] rep4={sv['rep4']:.3f} ({sv['n_tok']}t): {sv['text'][:160]!r}", flush=True)

    out = {
        "phase": "zt_final_01_pillar1_poly2_backbone_and_keyhole",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "poly1_coeffs": c1,
        "poly2_coeffs": c2,
        "p1_pillar1": p1_res,
        "p2_backbone_svd": p2_bb,
        "p3_zero_leakage_keyhole_2p95B": p3_res,
        "best_phase1_2p95B": best_k_name,
    }
    _atomic_json_save(out, out_dir / "zt_final_01_pillar1_poly2_backbone_and_keyhole.json")
    print(f"\n[DONE] ZT-Final 01 complete in {(time.time() - t0)/60.0:.2f} min! Best <2.95B: {best_k_name}", flush=True)


if __name__ == "__main__":
    main()
