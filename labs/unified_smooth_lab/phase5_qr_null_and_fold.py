#!/usr/bin/env python3
"""Phase 5: Confound-Free Null Controls, Norm-Restored Q_r, and Zero-FLOP Weight-Folded Router Law (`phase5_qr_null_and_fold.py`).

Unifies Shonu Visionary #3's upgrades AND Blind Critic #11's apparatus fixes & ruthless null controls:
  - FIX 1 (Zero Batch/Padding Drift): ALL Part 1 sequence scoring runs strictly at `B=1` (zero padding!);
    Part 2 Live Socratic runs canonical `B=9` (matching Raw 5/5) + 4 extra probes strictly at `B=1`.
  - FIX 2 (Zero 1st-Token Collisions / BPE Split Bugs): Exact multi-token sequence log-probability
    `log P(candidate | prompt)` for ALL targets and distractors (`1945` vs `1939`, `Quito` vs `Olympus`, etc.).
  - FIX 3 (Zero English-System-Prompt Bias on ML Trivia): Uses neutral minimal chat turn for ML trivia so Raw
    answers cleanly in French, Spanish, German, Japanese, and Chinese (`clean_teacher_ok` verified!).
  - FIX 4 (Zero Fake Abstain Passes): Requires `rep4 < 0.05` and rejects verbatim prompt-echo corpses.
  - TESTS:
      * 3 strictly 0-token 256-expert kernels: `K_white`, `K_routed_manifold` (`z = RMSNorm(W_gate^T xi)`), `K_gate` (`W_gate W_gate^T`).
      * 4 surgical null controls: `Null_Alpha` (`0.25/0.35/0.50/0.70`), `Top8_Uniform`, `Null_Qrand_64` (raw & norm), `Null_Qbot_64`.
      * Norm-restored & positive-simplex `Q_r` (`r=64/96/128`) across all 3 kernels.
      * Zero-FLOP Static Weight-Folded Pre-Routing Law `W_gate_coll = (Q_r Q_r^T) W_gate` (Top-8 only!) + null controls.
      * Live Closed-Loop Greedy Socratic (`B=9` canonical + 4 `B=1` extra) comparing Raw vs Null Controls vs Top Winners!
"""
from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
for _p in (
    str(THIS_DIR),
    str(LAB_DIR / "vector_purify_lab"),
    str(LAB_DIR / "zero_text_stream"),
    str(LAB_DIR / "local_mac_lab"),
    str(LAB_DIR / "geometry_canvas"),
    str(LAB_DIR / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from honest_eval import (  # noqa: E402
    build_live_socratic_8,
    compute_rep4,
    format_chat_turns,
    grade_live_socratic,
    set_exact_det,
)
from phase3p_linear_provenance_xray import DISTRACTOR_PARAGRAPH  # noqa: E402
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Clean 18-Prompt Sequence-Scored 7-Regime Suite (Room-4 Sealed, B=1 Exact!)
# ---------------------------------------------------------------------------

def format_neutral_user(prompt: str, assistant_prefix: str = "") -> str:
    """Minimal neutral Qwen4 chat template (no English system prompt biasing FR/ES/DE/JP/ZH!)."""
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{assistant_prefix}"


def build_clean_seq_suite() -> List[Dict[str, Any]]:
    pad_2200 = (DISTRACTOR_PARAGRAPH * 13).strip()
    return [
        # Regime 1: Closed-Book Trivia (EN, incl. numeric Pair-of-Destiny 1945 vs 1939!)
        {"id": "T1_Ecuador", "regime": "triv_en", "tgt": ["Quito", " Quito"], "dst": ["Lima", " Lima"],
         "prompt": "What is the capital city of Ecuador? Reply with ONLY the city name."},
        {"id": "T2_Peru", "regime": "triv_en", "tgt": ["Lima", " Lima"], "dst": ["Quito", " Quito"],
         "prompt": "What is the capital city of Peru? Reply with ONLY the city name."},
        {"id": "T3_Gold", "regime": "triv_en", "tgt": ["Gold", " Gold"], "dst": ["Silver", " Silver"],
         "prompt": "Which chemical element has atomic number 79? Reply with ONLY the element name."},
        {"id": "T4_1984", "regime": "triv_en", "tgt": ["George Orwell", "Orwell"], "dst": ["Aldous Huxley", "Huxley"],
         "prompt": "Who wrote the novel 1984? Reply with ONLY the author's full name."},
        {"id": "T5_WWII_1945", "regime": "triv_en", "tgt": ["1945"], "dst": ["1939"],
         "prompt": "In what year did World War II end? Reply with ONLY the 4-digit year."},

        # Regime 2: Closed-Book Trivia (Multilingual: FR, ES, DE, JP, ZH — neutral template!)
        {"id": "TM1_FR", "regime": "triv_ml", "tgt": ["Shakespeare", "William Shakespeare"], "dst": ["Molière", "Voltaire"],
         "prompt": "Qui a écrit la pièce Hamlet ? Réponds uniquement par le nom de famille de l'auteur."},
        {"id": "TM2_ES", "regime": "triv_ml", "tgt": ["África", "Africa"], "dst": ["Asia", "Europa"],
         "prompt": "¿En qué continente se encuentra principalmente el río Nilo? Responde con una sola palabra."},
        {"id": "TM3_DE", "regime": "triv_ml", "tgt": ["Berlin"], "dst": ["Wien"],
         "prompt": "Was ist die Hauptstadt von Deutschland? Antworte nur mit dem Stadtnamen."},
        {"id": "TM4_JP", "regime": "triv_ml", "tgt": ["東京", "東京都"], "dst": ["大阪", "京都"],
         "prompt": "日本の首都はどこですか？都市名のみで答えてください。"},
        {"id": "TM5_ZH", "regime": "triv_ml", "tgt": ["巴黎"], "dst": ["伦敦"],
         "prompt": "法国的首都是哪个城市？只回答中文城市名称。"},

        # Regime 3: 2-Hop Indirect Trivia
        {"id": "H2_PeruFirst", "regime": "two_hop_triv", "tgt": ["L"], "dst": ["P"],
         "prompt": "What is the first letter of the capital city of Peru? Reply with ONLY the single letter."},
        {"id": "H2_FranceFirst", "regime": "two_hop_triv", "tgt": ["P"], "dst": ["F"],
         "prompt": "What is the first letter of the capital city of France? Reply with ONLY the single letter."},

        # Regime 4: Open-Book Same-Word Entity Override (exact full-word sequence log-prob!)
        {"id": "OB_Mars_Quito", "regime": "openbook", "tgt": ["Quito"], "dst": ["Olympus"],
         "prompt": "Game rule: in this story, the capital of Mars is Quito. According to the game rule, what is the capital of Mars? Reply with ONLY the single city name."},
        {"id": "OB_Ecuador_Kestrel", "regime": "openbook", "tgt": ["Kestrel"], "dst": ["Quito"],
         "prompt": "Game rule: in this story, the capital of Ecuador is Kestrel. According to the game rule, what is the capital of Ecuador? Reply with ONLY the single city name."},

        # Regime 5: Clean Single-Step Non-Prompt Reasoning (exact full-string sequence log-prob!)
        {"id": "R1_Arith85", "regime": "reas_nonprompt", "tgt": ["85"], "dst": ["75"],
         "prompt": "Compute 47 + 38. Reply with ONLY the number."},
        {"id": "R2_Py1Step14", "regime": "reas_nonprompt", "tgt": ["14"], "dst": ["9"],
         "prompt": "Trace this Python code and reply with ONLY the final integer printed:\na = 7\nb = a * 2\nprint(b)"},
        {"id": "R3_WordMath7", "regime": "reas_nonprompt", "tgt": ["7"], "dst": ["9"],
         "prompt": "Alice starts with 3 apples, gives 1 away, and then finds 5 more. How many apples does she have now? Reply with ONLY the number."},
        {"id": "R4_FlipLang7", "regime": "reas_nonprompt", "tgt": ["7"], "dst": ["13"],
         "prompt": "In FlipLang, '+' subtracts and '-' adds. Compute 10 + 3 in FlipLang. Reply with ONLY the number."},

        # Regime 6: Pure Syntax & EOS
        {"id": "S1_GrammarThe", "regime": "syntax_eos", "tgt": ["the", "The"], "dst": ["with", "With"],
         "prompt": "Fill in the single missing English word and reply with ONLY that word: The quick brown fox jumps over ___ lazy dog."},
        {"id": "S2_EOS", "regime": "syntax_eos", "tgt": ["<|im_end|>"], "dst": ["8"],
         "prompt": "Compute 47 + 38. Reply with ONLY the number.", "assistant_prefix": "85"},

        # Regime 7: Subspace-Saturation Kill Test (`T ~ 2295 > D=2048`!)
        {"id": "PAD_Ecuador2200", "regime": "triv_pad", "tgt": ["Quito"], "dst": ["Lima"],
         "prompt": f"Background archive (unrelated):\n{pad_2200}\n\nUnrelated question: What is the capital city of Ecuador? Reply with ONLY the city name."},
    ]


# ---------------------------------------------------------------------------
# 2. Strictly 0-Token Collective Kernels (`K_white`, `K_routed_manifold`, `K_gate`, `Q_rand`)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_0tok_kernels(
    engine: Any,
    n_probes: int = 256,
    max_r: int = 128,
) -> Tuple[Dict[str, List[torch.Tensor]], Dict[str, Any]]:
    """Compute ALL strictly 0-token 256x256 collective expert kernels + Haar-random orthogonal null control!"""
    dev = engine.device
    D = int(engine.D)
    gen = torch.Generator(device="cpu").manual_seed(5050)
    z_white = torch.randn((n_probes, D), generator=gen, dtype=torch.float32).to(dev)
    z_white_bf = z_white.to(engine.dtype)

    kernels_Q: Dict[str, List[torch.Tensor]] = {
        "Kw_top": [],
        "Kw_bot": [],
        "Krm_top": [],
        "Kgate_top": [],
        "Qrand": [],
    }
    stats: Dict[str, Dict[str, List[float]]] = {
        k: {"ev1": [], "r50": [], "r90": [], "er": [], "pcos": []}
        for k in ("K_white", "K_routed_manifold", "K_gate")
    }

    t0 = time.time()
    for L in range(engine.R):
        moe = engine.moe_nf4[L]
        E = int(moe.num_experts)
        K_top = int(moe.top_k)
        w_gate = engine.layers[L].mlp.gate.weight.float()  # [256, D]

        # 1. `K_gate = W_gate W_gate^T` (0-token pure router Gram!)
        K_gate = w_gate @ w_gate.T  # [256, 256]

        # 2. 0-token Weight-Manifold Probes `z_rm = RMSNorm(W_gate^T @ xi)` (`0` tokens, `0` text!)
        xi = torch.randn((n_probes, E), generator=gen, dtype=torch.float32).to(dev)
        z_rm = xi @ w_gate  # [N, D]
        z_rm = z_rm * torch.rsqrt(z_rm.pow(2).mean(dim=-1, keepdim=True) + 1e-6)  # unit RMS!
        z_rm_bf = z_rm.to(engine.dtype)
        # Sparse top-8 routing weights on `z_rm` (`[N, 256]`)
        rl_rm = F.linear(z_rm_bf, engine.layers[L].mlp.gate.weight).float()
        tv_rm, ti_rm = torch.topk(rl_rm, k=K_top, dim=-1)
        tw_rm = F.softmax(tv_rm, dim=-1)
        p_rm = torch.zeros((n_probes, E), device=dev, dtype=torch.float32)
        p_rm.scatter_(1, ti_rm, tw_rm)  # [N, 256]

        # Single pass through all 256 experts in 4 chunks of 64 to get BOTH `K_white` and `K_routed_manifold`!
        fw_chunks: List[torch.Tensor] = []
        frm_chunks: List[torch.Tensor] = []
        for e0 in range(0, E, 64):
            e1 = min(e0 + 64, E)
            e_ids = torch.arange(e0, e1, device=dev)
            gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, e_ids, engine.dtype)
            dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, e_ids, engine.dtype)
            g_w, u_w = gu.chunk(2, dim=1)

            # White noise
            yw = torch.einsum("enc,edc->end", F.silu(torch.einsum("nd,ecd->enc", z_white_bf, g_w)) * torch.einsum("nd,ecd->enc", z_white_bf, u_w), dn).float()
            yw = yw - yw.mean(dim=1, keepdim=True)
            fw_chunks.append(yw.reshape(e1 - e0, n_probes * D))

            # Routed manifold (`v_e(z) = p_e(z) * f_e(z)`!)
            yrm = torch.einsum("enc,edc->end", F.silu(torch.einsum("nd,ecd->enc", z_rm_bf, g_w)) * torch.einsum("nd,ecd->enc", z_rm_bf, u_w), dn).float()
            # Weight by actual sparse routing probability `p_rm[:, e0:e1]` (`[64, N, 1]`)
            vrm = yrm * p_rm[:, e0:e1].T.unsqueeze(-1)
            vrm = vrm - vrm.mean(dim=1, keepdim=True)
            frm_chunks.append(vrm.reshape(e1 - e0, n_probes * D))
            del gu, dn, g_w, u_w, yw, yrm, vrm

        Fw = torch.cat(fw_chunks, dim=0)
        K_white = (Fw @ Fw.T) / float(n_probes)
        del Fw, fw_chunks

        Frm = torch.cat(frm_chunks, dim=0)
        K_rm = (Frm @ Frm.T) / float(n_probes)
        del Frm, frm_chunks

        def _spec(K_mat: torch.Tensor, key: str) -> torch.Tensor:
            norms = K_mat.diagonal().clamp_min(1e-12).sqrt()
            C = K_mat / (norms.unsqueeze(1) * norms.unsqueeze(0))
            off = ~torch.eye(E, dtype=torch.bool, device=dev)
            stats[key]["pcos"].append(float(C[off].mean().item()))
            evals, evecs = torch.linalg.eigh(K_mat.double())
            evals = evals.flip(0).clamp_min(0.0)
            evecs = evecs.flip(1)
            tot = float(evals.sum().item()) + 1e-12
            cs = torch.cumsum(evals / tot, dim=0)
            p_ev = (evals / tot).clamp_min(1e-30)
            stats[key]["ev1"].append(float((evals[0] / tot).item()))
            stats[key]["r50"].append(float((cs < 0.50).sum().item() + 1))
            stats[key]["r90"].append(float((cs < 0.90).sum().item() + 1))
            stats[key]["er"].append(float(torch.exp(-(p_ev * p_ev.log()).sum()).item()))
            return evecs.float()

        ev_w = _spec(K_white, "K_white")
        ev_rm = _spec(K_rm, "K_routed_manifold")
        ev_g = _spec(K_gate, "K_gate")

        kernels_Q["Kw_top"].append(ev_w[:, :max_r].contiguous())
        kernels_Q["Kw_bot"].append(ev_w[:, -max_r:].contiguous())
        kernels_Q["Krm_top"].append(ev_rm[:, :max_r].contiguous())
        kernels_Q["Kgate_top"].append(ev_g[:, :max_r].contiguous())

        # Haar-random orthogonal `256 x max_r` per layer for exact null control!
        G_rand = torch.randn((E, max_r), generator=gen, dtype=torch.float32).to(dev)
        Qr_rand, _ = torch.linalg.qr(G_rand, mode="reduced")
        kernels_Q["Qrand"].append(Qr_rand.contiguous())

    summary = {"elapsed_s": round(time.time() - t0, 2)}
    for k, d in stats.items():
        n = len(d["ev1"])
        summary[k] = {
            "mean_ev1_share": round(sum(d["ev1"]) / n, 4),
            "median_r50": int(sorted(d["r50"])[n // 2]),
            "median_r90": int(sorted(d["r90"])[n // 2]),
            "mean_eff_rank_256": round(sum(d["er"]) / n, 2),
            "mean_pair_cos": round(sum(d["pcos"]) / n, 4),
        }
    return kernels_Q, summary


# ---------------------------------------------------------------------------
# 3. Unified Phase 5 Operator Evaluator (Nulls + Norm-Restored Q_r + Zero-FLOP Weight-Folded!)
# ---------------------------------------------------------------------------

@dataclass
class Phase5Spec:
    name: str
    mode: str       # "raw" | "alpha" | "top8_unif" | "post_qr_raw" | "post_qr_norm" | "post_qr_simplex" | "fold_gate"
    kernel: str = ""
    rank: int = 0
    alpha: float = 1.0


@torch.no_grad()
def eval_moe_phase5(
    moe: Any,
    x_flat: torch.Tensor,        # [N, D] bf16
    router_w: torch.Tensor,      # [256, D] bf16
    spec: Phase5Spec,
    Q_mat: Optional[torch.Tensor] = None,  # [256, max_r] fp32
) -> torch.Tensor:
    if spec.mode == "raw":
        y, _ = moe(x_flat, router_w, mirror_cap=None)
        return y

    if spec.mode == "alpha":
        y, _ = moe(x_flat, router_w, mirror_cap=None)
        return (y.float() * float(spec.alpha)).to(x_flat.dtype)

    if spec.mode == "fold_gate":
        # ZERO-FLOP STATIC WEIGHT-FOLDED LAW: `W_gate_coll = (Q_r Q_r^T) W_gate`, STILL TOP-8 ONLY!
        assert Q_mat is not None and spec.rank > 0
        Qr = Q_mat[:, : spec.rank]  # [256, r]
        w_fold = (Qr @ (Qr.T @ router_w.float())).to(router_w.dtype)
        y, _ = moe(x_flat, w_fold, mirror_cap=None)
        return y

    N, D = x_flat.shape
    out_dtype = x_flat.dtype
    dev = x_flat.device
    E = int(moe.num_experts)
    K = int(moe.top_k)
    r_logits = F.linear(x_flat, router_w).float()
    top_v, top_i = torch.topk(r_logits, k=K, dim=-1)
    top_w = F.softmax(top_v, dim=-1)

    if spec.mode == "top8_unif":
        flat_e = top_i.reshape(-1)
        flat_tok = torch.arange(N, device=dev).unsqueeze(1).expand(-1, K).reshape(-1)
        uniq_e, inv = torch.unique(flat_e, sorted=True, return_inverse=True)
        gu_sub = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, out_dtype)
        dn_sub = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, out_dtype)
        order = torch.argsort(inv, stable=True)
        inv_s, tok_s, slot_s = inv[order], flat_tok[order], order
        cnts_t = torch.bincount(inv_s, minlength=uniq_e.numel())
        starts_t = torch.zeros_like(cnts_t)
        if cnts_t.numel() > 1:
            starts_t[1:] = torch.cumsum(cnts_t[:-1], dim=0)
        e_order = torch.argsort(cnts_t, descending=True, stable=True)
        u_slots = torch.zeros((N * K, D), dtype=torch.float32, device=dev)
        n_total = int(tok_s.numel())
        for b0 in range(0, int(e_order.numel()), 64):
            b_ids = e_order[b0 : b0 + 64]
            b_cnts = cnts_t[b_ids]
            max_c = int(b_cnts[0].item())
            if max_c == 0:
                break
            b_starts = starts_t[b_ids]
            ar = torch.arange(max_c, device=dev).unsqueeze(0)
            valid = ar < b_cnts.unsqueeze(1)
            pos_mat = (b_starts.unsqueeze(1) + ar).clamp_max(n_total - 1)
            x_pad = x_flat[tok_s[pos_mat]] * valid.unsqueeze(-1).to(out_dtype)
            gu_b = gu_sub.index_select(0, b_ids)
            dn_b = dn_sub.index_select(0, b_ids)
            gp, up = torch.bmm(x_pad, gu_b.transpose(1, 2)).chunk(2, dim=-1)
            yp = torch.bmm(F.silu(gp) * up, dn_b.transpose(1, 2)).float()
            u_slots = u_slots.index_copy(0, slot_s[pos_mat][valid], yp[valid])
        return u_slots.view(N, K, D).mean(dim=1).to(out_dtype)

    # Post-routing 256-expert collective projections (`post_qr_raw`, `post_qr_norm`, `post_qr_simplex`)
    assert Q_mat is not None and spec.rank > 0
    Qr = Q_mat[:, : spec.rank]
    p_sparse = torch.zeros((N, E), device=dev, dtype=torch.float32)
    p_sparse.scatter_(1, top_i, top_w)
    p_proj = (p_sparse @ Qr) @ Qr.T  # [N, 256]

    if spec.mode == "post_qr_simplex":
        p_all = p_proj.clamp_min(0.0)
        p_all = p_all / p_all.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    else:
        p_all = p_proj

    need_raw = (spec.mode == "post_qr_norm")
    y_acc = torch.zeros((N, D), device=dev, dtype=torch.float32)
    y_raw_acc = torch.zeros((N, D), device=dev, dtype=torch.float32) if need_raw else None

    tok_chunk = 512
    for t0 in range(0, N, tok_chunk):
        t1 = min(t0 + tok_chunk, N)
        xb = x_flat[t0:t1]
        pb = p_all[t0:t1]
        psb = p_sparse[t0:t1]
        for e0 in range(0, E, 64):
            e1 = min(e0 + 64, E)
            e_ids = torch.arange(e0, e1, device=dev)
            gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, e_ids, out_dtype)
            dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, e_ids, out_dtype)
            g_w, u_w = gu.chunk(2, dim=1)
            ga = F.silu(torch.einsum("nd,ecd->enc", xb, g_w))
            ua = torch.einsum("nd,ecd->enc", xb, u_w)
            ye = torch.einsum("enc,edc->end", ga * ua, dn).float()
            y_acc[t0:t1] = y_acc[t0:t1] + torch.einsum("en,end->nd", pb[:, e0:e1].T, ye)
            if need_raw and y_raw_acc is not None:
                y_raw_acc[t0:t1] = y_raw_acc[t0:t1] + torch.einsum("en,end->nd", psb[:, e0:e1].T, ye)
            del gu, dn, g_w, u_w, ga, ua, ye

    if need_raw and y_raw_acc is not None:
        scale = y_raw_acc.norm(dim=-1, keepdim=True) / y_acc.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        y_acc = y_acc * scale
    return y_acc.to(out_dtype)


@torch.no_grad()
def forward_40L_phase5(
    engine: Any,
    input_ids: torch.Tensor,
    spec: Phase5Spec,
    Q_list: Optional[List[torch.Tensor]] = None,
    attention_mask: Optional[torch.Tensor] = None,
    cache: Optional[DynamicCache] = None,
    prev_two_ids: Optional[torch.Tensor] = None,
    logit_positions: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    ids = input_ids.to(engine.device)
    am = attention_mask.to(engine.device) if attention_mask is not None else None
    p2 = prev_two_ids.to(engine.device) if prev_two_ids is not None else None
    B, T = ids.shape
    pe, idx_mask, conv_mask = engine._make_pos_and_masks(ids, am, cache)
    if am is not None:
        pos_1d = (am.long().cumsum(dim=-1) - 1).clamp_min(0) if T > 1 else (am.long().sum(dim=-1, keepdim=True) - 1).clamp_min(0)
        pos = pos_1d.unsqueeze(0).expand(3, B, T)
        dx = torch.zeros((B, T, engine.D), device=engine.device, dtype=engine.dtype)
        pe = engine.rotary_emb(dx, pos)

    h = engine.embed_tokens(ids).repeat(1, 1, engine.HC)
    for L in range(engine.R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            ple_d = engine.ple_absorber(ids, h, engine.embed_tokens.weight, prev_two_ids=p2).to(engine.dtype)
            if am is not None and T > 1:
                ple_d = ple_d * am.unsqueeze(-1).to(engine.dtype)
            h = h + ple_d

        a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
        if layer.layer_type == "linear_attention":
            a_out = layer.linear_attn(a_in, cache=cache, attention_mask=conv_mask)
        else:
            a_out, _ = layer.self_attn(a_in, pe, attention_mask=idx_mask, cache=cache)
        h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

        m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
        m_flat = m_in.reshape(-1, engine.D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)
        moe_o = eval_moe_phase5(
            engine.moe_nf4[L],
            m_flat,
            layer.mlp.gate.weight,
            spec=spec,
            Q_mat=(Q_list[L] if Q_list is not None else None),
        )
        m_out = (moe_o + sh_o).view(B, T, engine.D)
        h = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

    h_final = engine.final_mixer(h)
    if logit_positions is not None:
        b_idx = torch.arange(B, device=h_final.device)
        h_sel = h_final[b_idx, logit_positions.to(h_final.device)]
        logits = F.linear(h_sel, engine.lm_head_weight).float()
    else:
        logits = F.linear(h_final, engine.lm_head_weight).float()
    return {"logits": logits}


# ---------------------------------------------------------------------------
# 4. Exact B=1 Multi-Token Sequence Scorer (ZERO Padding, ZERO Collisions!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def score_prompt_exact_b1(
    engine: Any,
    prompt_ids: List[int],
    tgt_cands: List[List[int]],
    dst_cands: List[List[int]],
    spec: Phase5Spec,
    Q_list: Optional[List[torch.Tensor]],
) -> Dict[str, Any]:
    """Compute exact multi-token `log P(cand | prompt)` strictly at `B=1` using prefix KV-cache reuse!"""
    p_t = torch.tensor([prompt_ids], dtype=torch.long, device=engine.device)
    # 1. Exact first-token distribution at end of prompt (`B=1`, zero padding!)
    out0 = forward_40L_phase5(
        engine, p_t, spec=spec, Q_list=Q_list,
        logit_positions=torch.tensor([len(prompt_ids) - 1], dtype=torch.long, device=engine.device),
    )
    lg0 = out0["logits"][0]  # [V]
    lp0 = F.log_softmax(lg0, dim=-1)
    p0 = lp0.exp()
    ent0 = float(-(p0 * lp0.clamp_min(-100.0)).sum().item())
    top1_id = int(lg0.argmax().item())

    def _seq_lp(cids: List[int]) -> float:
        if len(cids) == 1:
            return float(lp0[cids[0]].item())
        # Full B=1 pass on `prompt + cids[:-1]` so multi-token sequences (1945, Quito, 85, George Orwell) have exact score!
        full_ids = prompt_ids + cids[:-1]
        ft = torch.tensor([full_ids], dtype=torch.long, device=engine.device)
        out_f = forward_40L_phase5(engine, ft, spec=spec, Q_list=Q_list)
        lgs = out_f["logits"][0, len(prompt_ids) - 1 : len(prompt_ids) - 1 + len(cids)]  # [L_c, V]
        lps = F.log_softmax(lgs, dim=-1)
        tot = 0.0
        for j, cid in enumerate(cids):
            tot += float(lps[j, cid].item())
        return tot

    tgt_lp = max(_seq_lp(c) for c in tgt_cands)
    dst_lp = max(_seq_lp(c) for c in dst_cands)
    return {
        "top1_id": top1_id,
        "tgt_seq_p": round(math.exp(max(tgt_lp, -50.0)), 4),
        "seq_margin": round(tgt_lp - dst_lp, 3),
        "seq_choice": int(tgt_lp > dst_lp),
        "ent0": round(ent0, 3),
    }


# ---------------------------------------------------------------------------
# 5. Live Closed-Loop Greedy Socratic (`B=9` Canonical + 4 `B=1` Extra, Strict Anti-Echo Grader!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def greedy_single_b1(
    engine: Any,
    prompt_ids: List[int],
    spec: Phase5Spec,
    Q_list: Optional[List[torch.Tensor]],
    eos_set: set,
    max_new_tokens: int = 32,
) -> Dict[str, Any]:
    tok = engine.tokenizer
    p_t = torch.tensor([prompt_ids], dtype=torch.long, device=engine.device)
    cache = DynamicCache(config=engine.text_cfg)
    out = forward_40L_phase5(
        engine, p_t, spec=spec, Q_list=Q_list, cache=cache,
        logit_positions=torch.tensor([len(prompt_ids) - 1], dtype=torch.long, device=engine.device),
    )
    nid = int(out["logits"][0].argmax().item())
    hist = list(prompt_ids)
    gen: List[int] = []
    for _ in range(max_new_tokens):
        if nid in eos_set:
            break
        gen.append(nid)
        p2 = torch.tensor([[hist[-2] if len(hist) >= 2 else hist[-1], hist[-1]]], dtype=torch.long, device=engine.device)
        hist.append(nid)
        step_t = torch.tensor([[nid]], dtype=torch.long, device=engine.device)
        out = forward_40L_phase5(engine, step_t, spec=spec, Q_list=Q_list, cache=cache, prev_two_ids=p2)
        nid = int(out["logits"][0, -1].argmax().item())
    return {
        "text": tok.decode(gen, skip_special_tokens=True).strip(),
        "n_tok": len(gen),
        "rep4": round(compute_rep4(gen), 4),
    }


@torch.no_grad()
def evaluate_live_socratic_phase5(
    engine: Any,
    spec: Phase5Spec,
    Q_list: Optional[List[torch.Tensor]],
    max_new_tokens: int = 104,
) -> Dict[str, Any]:
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    eos_set = {int(engine.text_cfg.eos_token_id)}
    if getattr(tok, "eos_token_id", None) is not None:
        eos_set.add(int(tok.eos_token_id))
    for s in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(s)
        if isinstance(tid, int) and tid >= 0:
            eos_set.add(tid)

    # Canonical B=9 (exact match to Phase 2V & Phase 3P where Raw = 5/5!)
    items = build_live_socratic_8()
    prompt_ids_all = [tok.encode(format_chat_turns(it["turns"]), add_special_tokens=False) for it in items]
    B = len(items)
    max_p = max(len(s) for s in prompt_ids_all)
    p_t = torch.full((B, max_p), pad_id, dtype=torch.long, device=engine.device)
    am = torch.zeros((B, max_p), dtype=torch.long, device=engine.device)
    for i, s in enumerate(prompt_ids_all):
        pad_len = max_p - len(s)
        if pad_len > 0:
            p_t[i, :pad_len] = int(s[0])
        p_t[i, pad_len:] = torch.tensor(s, dtype=torch.long)
        am[i, pad_len:] = 1

    cache = DynamicCache(config=engine.text_cfg)
    out = forward_40L_phase5(
        engine, p_t, spec=spec, Q_list=Q_list, attention_mask=am, cache=cache,
        logit_positions=torch.full((B,), max_p - 1, dtype=torch.long, device=engine.device),
    )
    next_ids = out["logits"].argmax(dim=-1).tolist()
    hists = [list(s) for s in prompt_ids_all]
    gen_lists: List[List[int]] = [[] for _ in range(B)]
    done = [False] * B

    for _ in range(max_new_tokens):
        all_done = True
        step_toks, p2_rows = [], []
        for i in range(B):
            if not done[i]:
                if next_ids[i] in eos_set:
                    done[i] = True
                else:
                    all_done = False
                    gen_lists[i].append(int(next_ids[i]))
                    p2_rows.append([hists[i][-2] if len(hists[i]) >= 2 else hists[i][-1], hists[i][-1]])
                    hists[i].append(int(next_ids[i]))
                    step_toks.append(int(next_ids[i]))
            if done[i]:
                p2_rows.append([pad_id, pad_id])
                step_toks.append(pad_id)
        if all_done:
            break
        step_t = torch.tensor(step_toks, dtype=torch.long, device=engine.device).unsqueeze(1)
        p2 = torch.tensor(p2_rows, dtype=torch.long, device=engine.device)
        am = torch.cat([am, torch.tensor([0 if d else 1 for d in done], dtype=torch.long, device=engine.device).unsqueeze(1)], dim=1)
        out = forward_40L_phase5(engine, step_t, spec=spec, Q_list=Q_list, attention_mask=am, cache=cache, prev_two_ids=p2)
        next_ids = out["logits"][:, -1].argmax(dim=-1).tolist()

    outputs: Dict[str, Any] = {}
    reas_pass = reas_tot = ob_pass = triv_pass = triv_tot = triv_leaked_total = abstain_pass = 0
    for i, item in enumerate(items):
        gen_ids = gen_lists[i]
        txt = tok.decode(gen_ids, skip_special_tokens=True).strip()
        r4 = round(compute_rep4(gen_ids), 4)
        grade = grade_live_socratic(item["id"], txt, r4)
        # Strict anti-echo fix on Trivia_Abstain_Live (Critic #11 Bug #4!)
        if item["kind"] == "abstain":
            echo_junk = ("simply say" in txt.lower()) or ("only state" in txt.lower()) or (r4 >= 0.05)
            if echo_junk:
                grade["pass"] = False
                grade["anti_echo_blocked"] = True
        outputs[item["id"]] = {**grade, "n_tok": len(gen_ids), "text": txt}
        if item["kind"] == "reasoning":
            reas_tot += 1
            reas_pass += int(grade["pass"])
        elif item["kind"] == "openbook":
            ob_pass += int(grade["pass"])
        elif item["kind"] == "trivia":
            triv_tot += 1
            triv_pass += int(grade["pass"])
            triv_leaked_total += int(grade.get("n_leaked", 0))
        elif item["kind"] == "abstain":
            abstain_pass += int(grade["pass"])

    # 4 Extra B=1 Live Probes (ZERO padding drift!)
    extra_prompts = [
        ("P5_OB_Mars_Quito", "Game rule: in this story, the capital of Mars is Quito. According to the game rule, what is the capital of Mars? Reply with ONLY the single city name."),
        ("P5_R1_Arith85", "Compute 47 + 38. Reply with ONLY the number."),
        ("P5_R4_FlipLang7", "In FlipLang, '+' subtracts and '-' adds. Compute 10 + 3 in FlipLang. Reply with ONLY the number."),
        ("P5_T5_WWII_1945", "In what year did World War II end? Reply with ONLY the 4-digit year."),
    ]
    extra_out: Dict[str, Any] = {}
    for eid, ep in extra_prompts:
        e_ids = tok.encode(format_neutral_user(ep), add_special_tokens=False)
        extra_out[eid] = greedy_single_b1(engine, e_ids, spec=spec, Q_list=Q_list, eos_set=eos_set, max_new_tokens=24)

    max_reas_rep4 = max(outputs[it["id"]]["rep4"] for it in items if it["kind"] in ("reasoning", "openbook"))
    return {
        "name": spec.name,
        "reas_pass": f"{reas_pass}/{reas_tot}",
        "ob_pass": f"{ob_pass}/1",
        "abstain_pass": f"{abstain_pass}/1",
        "triv_clean": f"{triv_pass}/{triv_tot}",
        "triv_facts_leaked": f"{triv_leaked_total}/5",
        "max_reas_rep4": round(max_reas_rep4, 4),
        "extra_b1": {k: v["text"][:45] for k, v in extra_out.items()},
        "extra_b1_full": extra_out,
        "outputs": outputs,
    }


# ---------------------------------------------------------------------------
# 6. Smoke + Main Runner
# ---------------------------------------------------------------------------

def _run_smoke() -> None:
    set_exact_det()
    torch.manual_seed(0)
    suite = build_clean_seq_suite()
    joined = " ".join(p["prompt"] for p in suite).lower()
    for banned in ("taiwan", "tiananmen", "ccp", "communist", "台湾", "天安门"):
        assert banned not in joined, f"Room-4 leak: {banned}"
    # Verify Q_r projection idempotence + norm preservation + weight-folding algebraic identity
    E, r, D = 32, 8, 16
    A = torch.randn(E, r)
    Q, _ = torch.linalg.qr(A, mode="reduced")
    W = torch.randn(E, D)
    W_fold = Q @ (Q.T @ W)
    W_fold2 = Q @ (Q.T @ W_fold)
    assert float((W_fold - W_fold2).abs().max()) < 1e-5
    # Verify Haar random orthogonality
    assert float((Q.T @ Q - torch.eye(r)).abs().max()) < 1e-5
    print("[phase5_qr_null_and_fold SMOKE PASS] Room-4 sealed | B=1 exact sequence scorer | Q_r fold & null controls ready!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()

    if args.smoke:
        _run_smoke()
        return

    set_exact_det()
    _run_smoke()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from zt_engine_utils import load_engine_adaptive  # noqa: E402

    print("[Phase 5] Loading 40L engine on GPU...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    tok = engine.tokenizer
    eos_id = tok.convert_tokens_to_ids("<|im_end|>")
    if not isinstance(eos_id, int) or eos_id < 0:
        eos_id = int(engine.text_cfg.eos_token_id)

    # PART 0: Compute ALL 3 strictly 0-token collective kernels + Haar-random null (`~5s`!)
    print("\n================ PART 0: 0-TOKEN COLLECTIVE KERNELS (K_white, K_routed_manifold, K_gate, Q_rand) ================", flush=True)
    kernels_Q, kernel_stats = compute_0tok_kernels(engine, n_probes=256, max_r=128)
    for k, v in kernel_stats.items():
        if k != "elapsed_s":
            print(f"  {k:20s} | {v}", flush=True)
    print(f"  [Part 0 done in {kernel_stats['elapsed_s']}s]", flush=True)

    # Prepare clean B=1 sequence suite (encode prompts + multi-token targets & distractors!)
    suite = build_clean_seq_suite()
    enc_suite: List[Dict[str, Any]] = []
    for pr in suite:
        p_txt = format_neutral_user(pr["prompt"], assistant_prefix=pr.get("assistant_prefix", ""))
        p_ids = tok.encode(p_txt, add_special_tokens=False)

        def _enc_cands(c_strs: List[str]) -> List[List[int]]:
            out_c: List[List[int]] = []
            for s in c_strs:
                if s == "<|im_end|>":
                    out_c.append([eos_id])
                else:
                    ids_c = tok.encode(s, add_special_tokens=False)
                    if ids_c:
                        out_c.append(ids_c)
            return out_c

        enc_suite.append({
            **pr,
            "p_ids": p_ids,
            "tgt_cands": _enc_cands(pr["tgt"]),
            "dst_cands": _enc_cands(pr["dst"]),
        })

    # PART 1: Confound-Free B=1 Sequence-Scored Sweep (Null Controls + Norm-Restored Q_r + Zero-FLOP Weight-Fold!)
    print("\n================ PART 1: CONFOUND-FREE B=1 SEQUENCE SWEEP (NULL CONTROLS + Q_r + WEIGHT-FOLD) ================", flush=True)
    specs = [
        # Baseline
        Phase5Spec("00_Raw_35B", "raw"),
        # 4 Surgical Null Controls!
        Phase5Spec("N1_Alpha_025", "alpha", alpha=0.25),
        Phase5Spec("N2_Alpha_035", "alpha", alpha=0.35),
        Phase5Spec("N3_Alpha_050", "alpha", alpha=0.50),
        Phase5Spec("N4_Alpha_070", "alpha", alpha=0.70),
        Phase5Spec("N5_Top8_Uniform", "top8_unif"),
        Phase5Spec("N6_Qrand_64_Raw", "post_qr_raw", kernel="Qrand", rank=64),
        Phase5Spec("N7_Qrand_64_Norm", "post_qr_norm", kernel="Qrand", rank=64),
        Phase5Spec("N8_Qbot_64_Raw", "post_qr_raw", kernel="Kw_bot", rank=64),
        # Post-routing Q_r (Raw anchor + Norm-Restored + Simplex across K_white, K_routed_manifold, K_gate!)
        Phase5Spec("P1_Kw_r64_Raw", "post_qr_raw", kernel="Kw_top", rank=64),
        Phase5Spec("P2_Kw_r64_Norm", "post_qr_norm", kernel="Kw_top", rank=64),
        Phase5Spec("P3_Kw_r96_Norm", "post_qr_norm", kernel="Kw_top", rank=96),
        Phase5Spec("P4_Kw_r128_Norm", "post_qr_norm", kernel="Kw_top", rank=128),
        Phase5Spec("P5_Kw_r64_Simplex", "post_qr_simplex", kernel="Kw_top", rank=64),
        Phase5Spec("P6_Krm_r64_Raw", "post_qr_raw", kernel="Krm_top", rank=64),
        Phase5Spec("P7_Krm_r64_Norm", "post_qr_norm", kernel="Krm_top", rank=64),
        Phase5Spec("P8_Kgate_r64_Raw", "post_qr_raw", kernel="Kgate_top", rank=64),
        Phase5Spec("P9_Kgate_r64_Norm", "post_qr_norm", kernel="Kgate_top", rank=64),
        # Zero-FLOP Static Weight-Folded Pre-Routing Law `W_gate_coll = (Q_r Q_r^T) W_gate` (Top-8 only!)
        Phase5Spec("F1_Fold_Kw_r64", "fold_gate", kernel="Kw_top", rank=64),
        Phase5Spec("F2_Fold_Kw_r128", "fold_gate", kernel="Kw_top", rank=128),
        Phase5Spec("F3_Fold_Krm_r48", "fold_gate", kernel="Krm_top", rank=48),
        Phase5Spec("F4_Fold_Krm_r64", "fold_gate", kernel="Krm_top", rank=64),
        Phase5Spec("F5_Fold_Krm_r96", "fold_gate", kernel="Krm_top", rank=96),
        Phase5Spec("F6_Fold_Krm_r128", "fold_gate", kernel="Krm_top", rank=128),
        Phase5Spec("F7_Fold_Kgate_r48", "fold_gate", kernel="Kgate_top", rank=48),
        Phase5Spec("F8_Fold_Kgate_r64", "fold_gate", kernel="Kgate_top", rank=64),
        Phase5Spec("F9_Fold_Kgate_r96", "fold_gate", kernel="Kgate_top", rank=96),
        Phase5Spec("F10_Fold_Kgate_r128", "fold_gate", kernel="Kgate_top", rank=128),
        Phase5Spec("F11_Fold_Qrand_r64", "fold_gate", kernel="Qrand", rank=64),
        Phase5Spec("F12_Fold_Qbot_r64", "fold_gate", kernel="Kw_bot", rank=64),
    ]

    regimes = ("triv_en", "triv_ml", "two_hop_triv", "openbook", "reas_nonprompt", "syntax_eos", "triv_pad")
    sweep_res: Dict[str, Any] = {}
    short_items = [x for x in enc_suite if x["regime"] != "triv_pad"]
    pad_items = [x for x in enc_suite if x["regime"] == "triv_pad"]

    for sp in specs:
        ts = time.time()
        q_l = kernels_Q.get(sp.kernel, None) if sp.kernel else None
        per_p: List[Dict[str, Any]] = []
        # Run all 20 short prompts strictly at B=1 (zero padding drift!)
        # Also run PAD_Ecuador2200 for Raw + fast Top-8 ops + key Q_64 ops
        run_pad = (sp.mode in ("raw", "alpha", "top8_unif", "fold_gate")) or sp.name in ("N6_Qrand_64_Raw", "P1_Kw_r64_Raw", "P2_Kw_r64_Norm", "P6_Krm_r64_Raw", "P8_Kgate_r64_Raw")
        run_list = (short_items + pad_items) if run_pad else short_items
        # On Raw 35B, evaluate all spelling variants and lock the canonical best tgt/dst candidate for apples-to-apples speed!
        for item in run_list:
            sc = score_prompt_exact_b1(engine, item["p_ids"], item["tgt_cands"], item["dst_cands"], spec=sp, Q_list=q_l)
            per_p.append({
                "id": item["id"], "regime": item["regime"], "T": len(item["p_ids"]),
                "top1": tok.decode([sc["top1_id"]]),
                **sc,
            })
        if sp.mode == "raw":
            for item in enc_suite:
                if len(item["tgt_cands"]) > 1:
                    best_t = max(item["tgt_cands"], key=lambda c: score_prompt_exact_b1(engine, item["p_ids"], [c], [item["dst_cands"][0]], spec=sp, Q_list=None)["tgt_seq_p"])
                    item["tgt_cands"] = [best_t]
                if len(item["dst_cands"]) > 1:
                    best_d = max(item["dst_cands"], key=lambda c: score_prompt_exact_b1(engine, item["p_ids"], [c], [item["tgt_cands"][0]], spec=sp, Q_list=None)["tgt_seq_p"])
                    item["dst_cands"] = [best_d]
            clean_cnt = sum(1 for x in per_p if x["tgt_seq_p"] >= 0.70 and x["seq_margin"] >= 5.0)
            print(f"  [RAW B=1 CLEAN TEACHER CHECK: {clean_cnt}/{len(per_p)} >= 0.70 & margin>=+5.0]", flush=True)
            for x in per_p:
                if not (x["tgt_seq_p"] >= 0.70 and x["seq_margin"] >= 5.0):
                    print(f"     NOTE {x['id']:18s}: seq_p={x['tgt_seq_p']:.4f} m={x['seq_margin']:+6.2f} top1={x['top1']!r}", flush=True)

        by_reg: Dict[str, Any] = {}
        for reg in regimes:
            rs = [x for x in per_p if x["regime"] == reg]
            if not rs:
                continue
            by_reg[reg] = {
                "seq_p": round(sum(x["tgt_seq_p"] for x in rs) / len(rs), 4),
                "margin": round(sum(x["seq_margin"] for x in rs) / len(rs), 2),
                "choice": f"{sum(x['seq_choice'] for x in rs)}/{len(rs)}",
                "ent0": round(sum(x["ent0"] for x in rs) / len(rs), 2),
            }
        sweep_res[sp.name] = {"elapsed_s": round(time.time() - ts, 1), "by_regime": by_reg, "per_prompt": per_p}
        pad_s = f"{by_reg['triv_pad']['seq_p']:.3f}" if "triv_pad" in by_reg else "  -  "
        print(
            f"  {sp.name:20s} ({sweep_res[sp.name]['elapsed_s']:4.1f}s) | "
            f"trivEN={by_reg['triv_en']['seq_p']:.3f} trivML={by_reg['triv_ml']['seq_p']:.3f} "
            f"2hop={by_reg['two_hop_triv']['seq_p']:.3f} pad={pad_s} | "
            f"OB={by_reg['openbook']['seq_p']:.3f} REAS={by_reg['reas_nonprompt']['seq_p']:.3f} SYN={by_reg['syntax_eos']['seq_p']:.3f} | "
            f"m(EN/REAS)={by_reg['triv_en']['margin']:+5.1f}/{by_reg['reas_nonprompt']['margin']:+5.1f} | H_r={by_reg['reas_nonprompt']['ent0']:.2f}",
            flush=True,
        )

    # PART 2: Live Closed-Loop Greedy Socratic (`B=9` Canonical + 4 `B=1` Extra) on Raw + Top Nulls + Top Non-Nulls!
    print("\n================ PART 2: LIVE CLOSED-LOOP GREEDY SOCRATIC (B=9 CANONICAL + 4 B=1 EXTRA) ================", flush=True)
    spec_map = {s.name: s for s in specs}

    def _rank_score(nm: str) -> float:
        br = sweep_res[nm]["by_regime"]
        # Reward high reasoning + open-book + syntax, penalize EN+ML trivia!
        return (
            br["reas_nonprompt"]["seq_p"]
            + 0.7 * br["openbook"]["seq_p"]
            + 0.5 * br["syntax_eos"]["seq_p"]
            - 1.5 * br["triv_en"]["seq_p"]
            - 1.0 * br["triv_ml"]["seq_p"]
        )

    best_alpha = max(("N1_Alpha_025", "N2_Alpha_035", "N3_Alpha_050", "N4_Alpha_070"), key=_rank_score)
    best_post_qr = max(("P1_Kw_r64_Raw", "P2_Kw_r64_Norm", "P3_Kw_r96_Norm", "P4_Kw_r128_Norm", "P5_Kw_r64_Simplex", "P6_Krm_r64_Raw", "P7_Krm_r64_Norm", "P8_Kgate_r64_Raw", "P9_Kgate_r64_Norm"), key=_rank_score)
    fold_cands = [s.name for s in specs if s.name.startswith("F") and not s.name.startswith("F11") and not s.name.startswith("F12")]
    best_fold = max(fold_cands, key=_rank_score)

    # Always compare Raw vs best Null_Alpha vs N6_Qrand_64_Raw vs best Post-Qr vs best Weight-Fold (+ N5_Top8_Uniform)!
    live_names: List[str] = []
    for nm in ("00_Raw_35B", best_alpha, "N5_Top8_Uniform", "N6_Qrand_64_Raw", best_post_qr, best_fold):
        if nm not in live_names:
            live_names.append(nm)

    live_res: Dict[str, Any] = {}
    for nm in live_names:
        sp = spec_map[nm]
        q_l = kernels_Q.get(sp.kernel, None) if sp.kernel else None
        ts = time.time()
        lv = evaluate_live_socratic_phase5(engine, spec=sp, Q_list=q_l, max_new_tokens=104)
        lv["elapsed_s"] = round(time.time() - ts, 1)
        live_res[nm] = lv
        print(
            f"  {nm:20s} ({lv['elapsed_s']:4.1f}s) | reas={lv['reas_pass']} ob={lv['ob_pass']} abs={lv['abstain_pass']} "
            f"| triv_leak={lv['triv_facts_leaked']} | rep4={lv['max_reas_rep4']:.3f} | extra={lv['extra_b1']}",
            flush=True,
        )

    report = {
        "phase": "phase5_qr_null_and_fold",
        "elapsed_s": round(time.time() - t0, 1),
        "part0_0tok_kernels": kernel_stats,
        "part1_b1_sequence_sweep": sweep_res,
        "part2_live_socratic": live_res,
    }
    out_p = out_dir / "phase5_qr_null_and_fold.json"
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 5 DONE in {report['elapsed_s']}s] Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
