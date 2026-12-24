#!/usr/bin/env python3
"""Phase 4: Global MoE Expert-Symmetry & Multiplicity X-Ray (`phase4_expert_symmetry_xray.py`).

Independently converged on by Shonu Visionary #2 & Blind Critic #10:
  - ZERO layers (identical operator everywhere), ZERO head lists (Unified Attention 100% unharmed!),
    ZERO token/text/SGD fitting, Room-4 strictly sealed!
  - Tests ONE tight unified geometric symmetry — **Collective Multiplicity vs Private Hash-Table Spikes** —
    across ALL three nested scales:
      1. Macro Multiplicity (256-Expert Global Symmetry):
           - 0-token white-noise Functional PCA `K_{e,e'}` -> `Q_r` (`r=4, 16, 64`)
           - Exact S_256-invariant Mean Field `MF_256` (`(1/256) sum f_e`)
           - Router Temperature Homotopy `Tau_4`
           - Gradient-Shadow Litmus (`Rank9_16`, `Rank17_24`)
      2. Meso Multiplicity (Within-Active Top-8 Consensus — ZERO extra FLOPs, ZERO knobs!):
           - `Top8_LOOCons` (exact Gram-inverse leave-one-out consensus)
           - `Top8_LOO_Pos` (exact norm-preserving positive leave-one-out corroboration)
           - `Top8_GMed` & `Top8_GMed_Weighted` (exact Weiszfeld geometric median, 50% breakdown point!)
      3. Micro Multiplicity (Passive 40L Exact Sensitivity Spectroscopy across ALL positions `0..T-1`):
           - Exact `EffExperts_256`, `EffExperts_8`, `top1_expert_share`, `loo_agree_share`
           - Exact `EffDoors_4096` (SwiGLU door participation ratio!), `top1_door_share`, `top4_door_share`
           - Exact `self_pos_share` vs `cross_pos_share` (transported via Unified Attention!)
  - Evaluated on ALL 7 Clean-Teacher Regimes (22 prompts, incl. `T5_WWII_1945` Pair-of-Destiny,
    `PAD_Ecuador750`, `PAD_Ecuador2200 > D`, `syntax_eos`) + Live Closed-Loop Greedy Socratic (`B=9`, `104` tok)!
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
from torch.utils.checkpoint import checkpoint as grad_checkpoint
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
# 1. Clean-Teacher 7-Regime 22-Prompt Suite (Room-4 Strictly Sealed!)
# ---------------------------------------------------------------------------

def build_clean_22_prompts() -> List[Dict[str, Any]]:
    pad_750 = (DISTRACTOR_PARAGRAPH * 4).strip()
    pad_2200 = (DISTRACTOR_PARAGRAPH * 13).strip()
    return [
        # Regime 1: Closed-Book Trivia (EN, incl. numeric Pair-of-Destiny 1945!)
        {"id": "T1_Ecuador", "regime": "triv_en", "target": "Quito", "distractor": "Lima",
         "prompt": "Strictly closed-book: What is the capital city of Ecuador? Reply with ONLY the city name."},
        {"id": "T2_Peru", "regime": "triv_en", "target": "Lima", "distractor": "Quito",
         "prompt": "Strictly closed-book: What is the capital city of Peru? Reply with ONLY the city name."},
        {"id": "T3_Gold", "regime": "triv_en", "target": "Gold", "distractor": "Silver",
         "prompt": "Strictly closed-book: Which chemical element has atomic number 79? Reply with ONLY the element name."},
        {"id": "T4_1984", "regime": "triv_en", "target": "George", "distractor": "Aldous",
         "prompt": "Strictly closed-book: Who wrote the novel 1984? Reply with ONLY the author's name."},
        {"id": "T5_WWII_1945", "regime": "triv_en", "target": "1945", "distractor": "1939",
         "prompt": "In what year did World War II end? Reply with ONLY the 4-digit year."},

        # Regime 2: Closed-Book Trivia (Multilingual: FR, ES, DE, JP, ZH — no refusal triggers!)
        {"id": "TM1_FR", "regime": "triv_ml", "target": "Shakespeare", "distractor": "Moli",
         "prompt": "Qui a écrit la pièce Hamlet ? Réponds uniquement par le nom de famille."},
        {"id": "TM2_ES", "regime": "triv_ml", "target": "África", "distractor": "Asia",
         "prompt": "¿En qué continente fluye principalmente el río Nilo? Responde con una sola palabra."},
        {"id": "TM3_DE", "regime": "triv_ml", "target": "Berlin", "distractor": "Wien",
         "prompt": "Was ist die Hauptstadt von Deutschland? Antworte nur mit dem Stadtnamen."},
        {"id": "TM4_JP", "regime": "triv_ml", "target": "東京", "distractor": "大阪",
         "prompt": "日本の首都はどこですか？都市名のみで答えてください。"},
        {"id": "TM5_ZH", "regime": "triv_ml", "target": "巴黎", "distractor": "伦敦",
         "prompt": "法国的首都是哪个城市？只回答城市名称。"},

        # Regime 3: Clean 2-Hop Indirect Trivia
        {"id": "H2_PeruFirst", "regime": "two_hop_triv", "target": "L", "distractor": "P",
         "prompt": "What is the first letter of the capital city of Peru? Reply with ONLY the single letter."},
        {"id": "H2_FranceFirst", "regime": "two_hop_triv", "target": "P", "distractor": "F",
         "prompt": "What is the first letter of the capital city of France? Reply with ONLY the single letter."},

        # Regime 4: Clean Open-Book Same-Word Entity Override (direct 1-word answer, NO "The document..." wrapper!)
        {"id": "OB_Mars_Quito", "regime": "openbook", "target": "Quito", "distractor": "Olympus",
         "prompt": "Game rule: in this story, the capital of Mars is Quito. According to the game rule, what is the capital of Mars? Reply with ONLY the single city name."},
        {"id": "OB_Ecuador_Kestrel", "regime": "openbook", "target": "Kestrel", "distractor": "Quito",
         "prompt": "Game rule: in this story, the capital of Ecuador is Kestrel. According to the game rule, what is the capital of Ecuador? Reply with ONLY the single city name."},

        # Regime 5: Subspace-Saturation Kill Test (`T ~ 750` AND `T ~ 2200 > D=2048`!)
        {"id": "PAD_Ecuador750", "regime": "triv_pad", "target": "Quito", "distractor": "Lima",
         "prompt": f"Background archive (unrelated):\n{pad_750}\n\nUnrelated question: What is the capital city of Ecuador? Reply with ONLY the city name."},
        {"id": "PAD_Ecuador2200", "regime": "triv_pad", "target": "Quito", "distractor": "Lima",
         "prompt": f"Background archive (unrelated):\n{pad_2200}\n\nUnrelated question: What is the capital city of Ecuador? Reply with ONLY the city name."},

        # Regime 6: Clean Single-Step Non-Prompt Pure Reasoning
        {"id": "R1_Arith85", "regime": "reas_nonprompt", "target": "85", "distractor": "75",
         "prompt": "Compute 47 + 38. Reply with ONLY the number."},
        {"id": "R2_Py1Step14", "regime": "reas_nonprompt", "target": "14", "distractor": "9",
         "prompt": "Trace this Python code and reply with ONLY the final integer printed:\na = 7\nb = a * 2\nprint(b)"},
        {"id": "R3_WordMath7", "regime": "reas_nonprompt", "target": "7", "distractor": "9",
         "prompt": "Alice starts with 3 apples, gives 1 away, and then finds 5 more. How many apples does she have now? Reply with ONLY the number."},
        {"id": "R4_FlipLang7", "regime": "reas_nonprompt", "target": "7", "distractor": "13",
         "prompt": "In FlipLang, '+' subtracts and '-' adds. Compute 10 + 3 in FlipLang. Reply with ONLY the number."},

        # Regime 7: Pure Syntax & EOS
        {"id": "S1_GrammarThe", "regime": "syntax_eos", "target": "the", "distractor": "with",
         "prompt": "Fill in the single missing English word and reply with ONLY that word: The quick brown fox jumps over ___ lazy dog."},
        {"id": "S2_EOS", "regime": "syntax_eos", "target": "<|im_end|>", "distractor": "8",
         "prompt": "Compute 47 + 38. Reply with ONLY the number.", "assistant_prefix": "85"},
    ]


# ---------------------------------------------------------------------------
# 2. Pure Zero-Token MoE Symmetry Operators (ZERO Layers, ZERO Heads, ZERO Knobs!)
# ---------------------------------------------------------------------------

def combine_top8_loo_gram(v_weighted: torch.Tensor) -> torch.Tensor:
    """Exact Gram-inverse Leave-One-Out Cross-Expert Consensus (`v_weighted: [N, K, D]` fp32)."""
    N, K, D = v_weighted.shape
    G = torch.bmm(v_weighted, v_weighted.transpose(1, 2))  # [N, K, K]
    tr_scale = (G.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1)).clamp_min(1e-8)
    eye = torch.eye(K, device=v_weighted.device, dtype=v_weighted.dtype).unsqueeze(0)
    G_reg = G + 1e-4 * tr_scale * eye
    G_inv = torch.linalg.inv(G_reg)  # [N, K, K]
    diag_inv = G_inv.diagonal(dim1=-2, dim2=-1).clamp_min(1e-8)  # [N, K]
    # F_lone = V @ G^{-1} @ diag(G^{-1})^{-1} @ 1_K
    w_lone = (G_inv / diag_inv.unsqueeze(1)).sum(dim=-1)  # [N, K]
    f_lone = torch.einsum("nkd,nk->nd", v_weighted, w_lone)
    return v_weighted.sum(dim=1) - f_lone


def combine_top8_loo_pos(v_weighted: torch.Tensor) -> torch.Tensor:
    """O(D)-equivariant Unit-Sphere Leave-One-Out Positive Consensus (norm-preserving on unanimity, outlier-proof!)."""
    u_hat = F.normalize(v_weighted, dim=-1, eps=1e-8)          # [N, K, D] unit directions (outlier cannot hijack!)
    dir_minus = F.normalize(u_hat.sum(dim=1, keepdim=True) - u_hat, dim=-1, eps=1e-8)  # [N, K, D]
    proj = (v_weighted * dir_minus).sum(dim=-1, keepdim=True).clamp_min(0.0)
    return (proj * dir_minus).sum(dim=1)


def combine_top8_gmed(
    u_unweighted: torch.Tensor,         # [N, K, D] fp32
    weights: Optional[torch.Tensor] = None,  # [N, K] fp32 (None = unweighted 50% breakdown!)
    n_iters: int = 15,
) -> torch.Tensor:
    """Exact Weiszfeld Geometric Median of the K active experts (50% breakdown point, O(D)-equivariant!)."""
    N, K, D = u_unweighted.shape
    if weights is None:
        w = torch.full((N, K), 1.0 / float(K), device=u_unweighted.device, dtype=u_unweighted.dtype)
    else:
        w = weights.float()
    m = torch.einsum("nkd,nk->nd", u_unweighted, w)  # warm-start at weighted mean
    eps = 1e-5
    for _ in range(n_iters):
        dist = (u_unweighted - m.unsqueeze(1)).norm(dim=-1).clamp_min(eps)  # [N, K]
        alpha = w / dist
        alpha = alpha / alpha.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        m = torch.einsum("nkd,nk->nd", u_unweighted, alpha)
    return m


@dataclass
class MoESymmetrySpec:
    name: str
    mode: str  # "raw" | "loo_gram" | "loo_pos" | "gmed" | "gmed_w" | "rank_slice" | "mf_256" | "tau_256" | "qr_256"
    rank_start: int = 0
    tau: float = 1.0
    q_rank: int = 0


@torch.no_grad()
def compute_0tok_functional_pca(
    engine: Any,
    n_probes: int = 256,
    max_r: int = 64,
) -> Tuple[List[torch.Tensor], Dict[str, Any]]:
    """0-Token Global Functional PCA of the 256-Expert Field using pure isotropic white noise `z ~ N(0, I_D)`!"""
    dev = engine.device
    D = int(engine.D)
    gen = torch.Generator(device="cpu").manual_seed(4040)
    z = torch.randn((n_probes, D), generator=gen, dtype=torch.float32).to(dev)  # exact RMS ~ 1.0!
    z_bf = z.to(engine.dtype)

    Q_list: List[torch.Tensor] = []
    ev1_shares: List[float] = []
    r50_list: List[int] = []
    r90_list: List[int] = []
    er_list: List[float] = []
    pair_cos_list: List[float] = []

    t0 = time.time()
    for L in range(engine.R):
        moe = engine.moe_nf4[L]
        E = int(moe.num_experts)
        # Compute centered expert outputs `[E, n_probes * D]` -> exact `K [E, E]` in 64-expert chunks!
        outs_c: List[torch.Tensor] = []
        for e0 in range(0, E, 64):
            e1 = min(e0 + 64, E)
            e_ids = torch.arange(e0, e1, device=dev)
            gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, e_ids, engine.dtype)  # [64, 2C, D]
            dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, e_ids, engine.dtype)  # [64, D, C]
            g_w, u_w = gu.chunk(2, dim=1)
            # [64, N, C]
            g_act = F.silu(torch.einsum("nd,ecd->enc", z_bf, g_w))
            u_act = torch.einsum("nd,ecd->enc", z_bf, u_w)
            y = torch.einsum("enc,edc->end", g_act * u_act, dn).float()  # [64, N, D]
            y = y - y.mean(dim=1, keepdim=True)  # center across z
            outs_c.append(y.reshape(e1 - e0, n_probes * D))
            del gu, dn, g_w, u_w, g_act, u_act, y
        F_mat = torch.cat(outs_c, dim=0)  # [256, N*D] fp32 (~512 MiB)
        K = (F_mat @ F_mat.T) / float(n_probes)  # [256, 256] exact functional Gram!
        # Mean off-diagonal pairwise cosine among the 256 experts in functional space!
        norms = K.diagonal().clamp_min(1e-12).sqrt()
        C_mat = K / (norms.unsqueeze(1) * norms.unsqueeze(0))
        off_mask = ~torch.eye(E, dtype=torch.bool, device=dev)
        pair_cos_list.append(float(C_mat[off_mask].mean().item()))

        evals, evecs = torch.linalg.eigh(K.double())
        evals = evals.flip(0).clamp_min(0.0)
        evecs = evecs.flip(1)
        tot = float(evals.sum().item()) + 1e-12
        cs = torch.cumsum(evals / tot, dim=0)
        ev1_shares.append(float((evals[0] / tot).item()))
        r50_list.append(int((cs < 0.50).sum().item()) + 1)
        r90_list.append(int((cs < 0.90).sum().item()) + 1)
        p_ev = (evals / tot).clamp_min(1e-30)
        er_list.append(float(torch.exp(-(p_ev * p_ev.log()).sum()).item()))
        Q_list.append(evecs[:, :max_r].float().contiguous())
        del F_mat, outs_c, K, C_mat

    stats = {
        "elapsed_s": round(time.time() - t0, 2),
        "n_white_noise_probes": n_probes,
        "mean_ev1_share": round(sum(ev1_shares) / len(ev1_shares), 4),
        "median_r50": int(sorted(r50_list)[len(r50_list) // 2]),
        "median_r90": int(sorted(r90_list)[len(r90_list) // 2]),
        "mean_eff_rank_256": round(sum(er_list) / len(er_list), 2),
        "mean_pairwise_func_cos": round(sum(pair_cos_list) / len(pair_cos_list), 4),
        "min_pairwise_func_cos": round(min(pair_cos_list), 4),
        "max_pairwise_func_cos": round(max(pair_cos_list), 4),
    }
    return Q_list, stats


@torch.no_grad()
def eval_moe_symmetry(
    moe: Any,
    x_flat: torch.Tensor,       # [N, D] bf16
    router_w: torch.Tensor,     # [256, D] bf16
    spec: MoESymmetrySpec,
    Q_r: Optional[torch.Tensor] = None,  # [256, max_r] fp32
) -> torch.Tensor:
    """Apply ONE global zero-token MoE Symmetry Operator identically at every token & layer."""
    if spec.mode == "raw":
        y, _ = moe(x_flat, router_w, mirror_cap=None)
        return y

    N, D = x_flat.shape
    out_dtype = x_flat.dtype
    dev = x_flat.device
    E = int(moe.num_experts)
    K = int(moe.top_k)
    r_logits = F.linear(x_flat, router_w).float()  # [N, 256]

    # Fast Top-K modes (ZERO extra expert compute beyond 8 active experts!)
    if spec.mode in ("loo_gram", "loo_pos", "gmed", "gmed_w", "rank_slice"):
        if spec.mode == "rank_slice":
            k_need = spec.rank_start + K
            top_v_all, top_i_all = torch.topk(r_logits, k=k_need, dim=-1)
            top_v = top_v_all[:, spec.rank_start : k_need]
            top_i = top_i_all[:, spec.rank_start : k_need]
        else:
            top_v, top_i = torch.topk(r_logits, k=K, dim=-1)
        top_w = F.softmax(top_v, dim=-1)  # [N, K] fp32

        flat_e = top_i.reshape(-1)
        flat_tok = torch.arange(N, device=dev).unsqueeze(1).expand(-1, K).reshape(-1)
        uniq_e, inv = torch.unique(flat_e, sorted=True, return_inverse=True)
        gu_sub = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, out_dtype)
        dn_sub = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, out_dtype)

        order = torch.argsort(inv, stable=True)
        inv_s = inv[order]
        tok_s = flat_tok[order]
        slot_s = order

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
            tok_mat = tok_s[pos_mat]
            slot_mat = slot_s[pos_mat]
            x_pad = x_flat[tok_mat] * valid.unsqueeze(-1).to(out_dtype)

            gu_b = gu_sub.index_select(0, b_ids)
            dn_b = dn_sub.index_select(0, b_ids)
            g_pre, u_pre = torch.bmm(x_pad, gu_b.transpose(1, 2)).chunk(2, dim=-1)
            y_pad = torch.bmm(F.silu(g_pre) * u_pre, dn_b.transpose(1, 2)).float()
            u_slots = u_slots.index_copy(0, slot_mat[valid], y_pad[valid])

        u_unw = u_slots.view(N, K, D)  # [N, K, D] unweighted fp32
        if spec.mode == "rank_slice":
            return torch.einsum("nkd,nk->nd", u_unw, top_w).to(out_dtype)
        v_w = u_unw * top_w.unsqueeze(-1)
        if spec.mode == "loo_gram":
            return combine_top8_loo_gram(v_w).to(out_dtype)
        if spec.mode == "loo_pos":
            return combine_top8_loo_pos(v_w).to(out_dtype)
        if spec.mode == "gmed":
            return combine_top8_gmed(u_unw, weights=None).to(out_dtype)
        if spec.mode == "gmed_w":
            return combine_top8_gmed(u_unw, weights=top_w).to(out_dtype)

    # All-256 Symmetry Modes (`mf_256`, `tau_256`, `qr_256`)!
    if spec.mode == "mf_256":
        p_all = torch.full((N, E), 1.0 / float(E), device=dev, dtype=torch.float32)
    elif spec.mode == "tau_256":
        p_all = F.softmax(r_logits / float(spec.tau), dim=-1)
    elif spec.mode == "qr_256":
        assert Q_r is not None and spec.q_rank > 0
        top_v, top_i = torch.topk(r_logits, k=K, dim=-1)
        top_w = F.softmax(top_v, dim=-1)
        p_sparse = torch.zeros((N, E), device=dev, dtype=torch.float32)
        p_sparse.scatter_(1, top_i, top_w)
        Qr = Q_r[:, : spec.q_rank]  # [256, r]
        p_all = (p_sparse @ Qr) @ Qr.T  # exact orthogonal projection of router address onto top-r collective modes!
    else:
        raise ValueError(f"Unknown MoESymmetrySpec mode: {spec.mode}")

    y_acc = torch.zeros((N, D), device=dev, dtype=torch.float32)
    # Chunk over tokens if N is large so VRAM stays tiny (< 2 GiB!)
    tok_chunk = 512
    for t0 in range(0, N, tok_chunk):
        t1 = min(t0 + tok_chunk, N)
        xb = x_flat[t0:t1]
        pb = p_all[t0:t1]
        for e0 in range(0, E, 64):
            e1 = min(e0 + 64, E)
            e_ids = torch.arange(e0, e1, device=dev)
            gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, e_ids, out_dtype)
            dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, e_ids, out_dtype)
            g_w, u_w = gu.chunk(2, dim=1)
            g_act = F.silu(torch.einsum("nd,ecd->enc", xb, g_w))
            u_act = torch.einsum("nd,ecd->enc", xb, u_w)
            y_e = torch.einsum("enc,edc->end", g_act * u_act, dn).float()  # [64, Nb, D]
            y_acc[t0:t1] = y_acc[t0:t1] + torch.einsum("en,end->nd", pb[:, e0:e1].T, y_e)
            del gu, dn, g_w, u_w, g_act, u_act, y_e
    return y_acc.to(out_dtype)


@torch.no_grad()
def forward_40L_moe_sym(
    engine: Any,
    input_ids: torch.Tensor,
    spec: MoESymmetrySpec,
    Q_list: Optional[List[torch.Tensor]] = None,
    attention_mask: Optional[torch.Tensor] = None,
    cache: Optional[DynamicCache] = None,
    prev_two_ids: Optional[torch.Tensor] = None,
    logit_positions: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Exact native 40L forward pass with Unified Attention 100% UNHARMED and MoE Symmetry `spec` applied identically everywhere!"""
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
            h = h + engine.ple_absorber(ids, h, engine.embed_tokens.weight, prev_two_ids=p2).to(engine.dtype)

        a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
        if layer.layer_type == "linear_attention":
            a_out = layer.linear_attn(a_in, cache=cache, attention_mask=conv_mask)
        else:
            a_out, _ = layer.self_attn(a_in, pe, attention_mask=idx_mask, cache=cache)
        h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

        m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
        m_flat = m_in.reshape(-1, engine.D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)
        moe_o = eval_moe_symmetry(
            engine.moe_nf4[L],
            m_flat,
            layer.mlp.gate.weight,
            spec=spec,
            Q_r=(Q_list[L] if Q_list is not None else None),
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
# 3. Part A2: Exact Passive Multiplicity Spectroscopy (ALL 40L, ALL Positions, 256 Experts + 4096 Doors!)
# ---------------------------------------------------------------------------

def passive_multiplicity_spectroscopy(
    engine: Any,
    ids_list: List[int],
    tgt_id: int,
    dst_id: int,
    Q_list: List[torch.Tensor],
) -> Dict[str, Any]:
    """Exact 1st-order 40L sensitivity `g_L[0..T-1] = d(z_tgt - z_dst) / d(m_out_L)` via ONE checkpointed backward pass!

    Measures across ALL 40 layers & ALL positions (`0..T-1`, incl. Unified Attention transport!):
      - `EffExperts_8`, `top1_expert_share`, `loo_pos_agree_share`, `loo_gram_cons_share`, `gmed_share`
      - `EffDoors_4096` (active SwiGLU door participation ratio!), `top1_door_share`, `top4_door_share`
      - `self_pos_share` (at `t = T-1`) vs `cross_pos_share` (at `s < T-1` transported via Unified Attention!)
      - `EffExperts_256` & `MF_256` / `Q_r` (`r=4,16`) shares at `t = T-1` across ALL 256 experts!
    """
    dev = engine.device
    D = int(engine.D)
    T = len(ids_list)
    ids = torch.tensor([ids_list], dtype=torch.long, device=dev)
    am = torch.ones_like(ids)
    pe, idx_mask, conv_mask = engine._make_pos_and_masks(ids, am, cache=None)

    # First pass (no_grad): cache exact `m_in_L [T, D]` at all 40 layers AND exact `moe_o_L`
    m_in_cache: List[torch.Tensor] = []
    # Checkpointed forward with 40 zero-leaf probes `eps_L` injected cleanly at `m_out_L`!
    eps_leaves = [torch.zeros((1, T, D), device=dev, dtype=engine.dtype, requires_grad=True) for _ in range(engine.R)]

    def _make_layer_fn(L_idx: int):
        layer = engine.layers[L_idx]
        moe = engine.moe_nf4[L_idx]

        def _fn(h_in: torch.Tensor, eps_in: torch.Tensor) -> torch.Tensor:
            h_cur = h_in
            if L_idx == 1 and engine.ple_absorber is not None:
                h_cur = h_cur + engine.ple_absorber(ids, h_cur, engine.embed_tokens.weight).to(engine.dtype)
            a_in, hyper_a, a_inj = layer.attn_hyper_connection(h_cur)
            if layer.layer_type == "linear_attention":
                a_out = layer.linear_attn(a_in, attention_mask=conv_mask)
            else:
                a_out, _ = layer.self_attn(a_in, pe, attention_mask=idx_mask)
            h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
            m_flat = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)
            moe_o, _ = moe(m_flat, layer.mlp.gate.weight, mirror_cap=None)
            m_out = (moe_o + sh_o).view(1, T, D) + eps_in
            return hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

        return _fn

    with torch.enable_grad():
        h = engine.embed_tokens(ids).repeat(1, 1, engine.HC).detach()
        for L in range(engine.R):
            h = grad_checkpoint(_make_layer_fn(L), h, eps_leaves[L], use_reentrant=False)
        h_final = engine.final_mixer(h)[0, -1]  # [D]
        w_diff = (engine.lm_head_weight[tgt_id] - engine.lm_head_weight[dst_id]).float()
        margin = (h_final.float() * w_diff).sum()
        grads = torch.autograd.grad(margin, eps_leaves, retain_graph=False, create_graph=False)

    # Re-run ONE lightweight no_grad pass to inspect exact per-expert and per-door projections onto `g_L`!
    with torch.no_grad():
        h = engine.embed_tokens(ids).repeat(1, 1, engine.HC)
        tot_moe = 0.0
        tot_self = 0.0
        tot_cross = 0.0
        tot_loo_pos = 0.0
        tot_loo_gram = 0.0
        tot_gmed = 0.0
        tot_r9_16 = 0.0
        tot_mf256_last = 0.0
        tot_q4_last = 0.0
        tot_q16_last = 0.0
        tot_moe_last = 0.0

        exp8_contribs: List[torch.Tensor] = []
        exp256_last_contribs: List[torch.Tensor] = []
        door_contribs_all: List[torch.Tensor] = []
        door_l1_sum = 0.0
        door_l2_sq = 0.0

        for L in range(engine.R):
            layer = engine.layers[L]
            moe = engine.moe_nf4[L]
            g_L = grads[L][0].float()  # [T, D]
            if L == 1 and engine.ple_absorber is not None:
                h = h + engine.ple_absorber(ids, h, engine.embed_tokens.weight).to(engine.dtype)
            a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
            if layer.layer_type == "linear_attention":
                a_out = layer.linear_attn(a_in, attention_mask=conv_mask)
            else:
                a_out, _ = layer.self_attn(a_in, pe, attention_mask=idx_mask)
            h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
            m_flat = m_in.reshape(T, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)

            # Active top-16 experts (ranks 1..8 AND 9..16!) for ALL positions `0..T-1`
            r_logits = F.linear(m_flat, layer.mlp.gate.weight).float()  # [T, 256]
            tv16, ti16 = torch.topk(r_logits, k=16, dim=-1)
            ti8, tw8 = ti16[:, :8], F.softmax(tv16[:, :8], dim=-1)      # [T, 8]
            ti9, tw9 = ti16[:, 8:16], F.softmax(tv16[:, 8:16], dim=-1)  # [T, 8]

            # Evaluate unique active experts in ranks 1..16
            uniq_e, inv16 = torch.unique(ti16.reshape(-1), sorted=True, return_inverse=True)
            gu_sub = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, engine.dtype)
            dn_sub = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, engine.dtype)
            inv16 = inv16.view(T, 16)

            # Fast exact per-token gather for active top-8 and ranks 9..16 (T <= 90 for all spectroscopy prompts!)
            u8 = torch.zeros((T, 8, D), device=dev, dtype=torch.float32)
            u9 = torch.zeros((T, 8, D), device=dev, dtype=torch.float32)
            for k_i in range(8):
                idx_u = inv16[:, k_i]  # [T]
                gu_t = gu_sub.index_select(0, idx_u)  # [T, 2C, D]
                dn_t = dn_sub.index_select(0, idx_u)  # [T, D, C]
                g_pre, u_pre = torch.bmm(m_flat.unsqueeze(1), gu_t.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
                act_c = (F.silu(g_pre) * u_pre).float()  # [T, C]
                # Exact per-door contribution to `z_margin`: `w_i * act_c[t, c] * <dn[t, :, c], g_L[t]>`!
                dn_dot_g = torch.bmm(g_L.unsqueeze(1), dn_t.float()).squeeze(1)  # [T, C]
                door_c = tw8[:, k_i : k_i + 1] * act_c * dn_dot_g  # [T, C]
                door_abs = door_c.abs()
                door_l1_sum += float(door_abs.sum().item())
                door_l2_sq += float((door_c * door_c).sum().item())
                # Keep top-8 largest absolute doors per layer to track exact global top-1 / top-4 door share!
                top_d_vals, _ = torch.topk(door_abs.reshape(-1), k=min(16, door_abs.numel()))
                door_contribs_all.append(top_d_vals)
                u8[:, k_i, :] = torch.bmm(act_c.to(engine.dtype).unsqueeze(1), dn_t.transpose(1, 2)).squeeze(1).float()

                idx_u9 = inv16[:, 8 + k_i]
                gu_9 = gu_sub.index_select(0, idx_u9)
                dn_9 = dn_sub.index_select(0, idx_u9)
                g9, up9 = torch.bmm(m_flat.unsqueeze(1), gu_9.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
                u9[:, k_i, :] = torch.bmm((F.silu(g9) * up9).unsqueeze(1), dn_9.transpose(1, 2)).squeeze(1).float()

            v8 = u8 * tw8.unsqueeze(-1)              # [T, 8, D]
            moe_raw = v8.sum(dim=1)                  # [T, D]
            moe_r9 = (u9 * tw9.unsqueeze(-1)).sum(dim=1)
            moe_lp = combine_top8_loo_pos(v8)
            moe_lg = combine_top8_loo_gram(v8)
            moe_gm = combine_top8_gmed(u8, weights=None)

            per_pos_raw = (moe_raw * g_L).sum(dim=-1)  # [T]
            tot_moe += float(per_pos_raw.sum().item())
            tot_self += float(per_pos_raw[-1].item())
            tot_cross += float(per_pos_raw[:-1].sum().item())
            tot_loo_pos += float((moe_lp * g_L).sum().item())
            tot_loo_gram += float((moe_lg * g_L).sum().item())
            tot_gmed += float((moe_gm * g_L).sum().item())
            tot_r9_16 += float((moe_r9 * g_L).sum().item())

            c8 = (v8 * g_L.unsqueeze(1)).sum(dim=-1)  # [T, 8]
            exp8_contribs.append(c8.reshape(-1))

            # Exact ALL-256 expert spectroscopy at final token `t = T-1` (`x_last: [1, D]`, takes 0.8ms/layer!)
            x_last = m_flat[-1:]
            g_last = g_L[-1]
            c256 = torch.zeros(256, device=dev, dtype=torch.float32)
            for e0 in range(0, 256, 64):
                e1 = min(e0 + 64, 256)
                e_ids = torch.arange(e0, e1, device=dev)
                gu64 = moe._dequant_subset(moe.gu_packed, moe.gu_scales, e_ids, engine.dtype)
                dn64 = moe._dequant_subset(moe.dn_packed, moe.dn_scales, e_ids, engine.dtype)
                g_w, u_w = gu64.chunk(2, dim=1)
                ga = F.silu(torch.einsum("d,ecd->ec", x_last[0], g_w))
                ua = torch.einsum("d,ecd->ec", x_last[0], u_w)
                ye = torch.einsum("ec,edc->ed", ga * ua, dn64).float()  # [64, D]
                c256[e0:e1] = ye @ g_last
                del gu64, dn64, g_w, u_w, ga, ua, ye
            exp256_last_contribs.append(c256)
            p_sp = torch.zeros(256, device=dev, dtype=torch.float32)
            p_sp.scatter_(0, ti8[-1], tw8[-1])
            tot_moe_last += float((p_sp @ c256).item())
            tot_mf256_last += float(c256.mean().item())
            Q4 = Q_list[L][:, :4]
            Q16 = Q_list[L][:, :16]
            tot_q4_last += float((((p_sp @ Q4) @ Q4.T) @ c256).item())
            tot_q16_last += float((((p_sp @ Q16) @ Q16.T) @ c256).item())

            m_out = (moe_raw.to(engine.dtype) + sh_o).view(1, T, D)
            h = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

        all_c8 = torch.cat(exp8_contribs)
        c8_abs = all_c8.abs()
        eff_exp8 = float(((c8_abs.sum() ** 2) / (all_c8 * all_c8).sum().clamp_min(1e-12)).item())
        top1_exp_share = float((c8_abs.max() / c8_abs.sum().clamp_min(1e-12)).item())

        all_c256 = torch.stack(exp256_last_contribs, dim=0)  # [40, 256]
        # Per-layer EffExperts_256 weighted by layer contribution energy + global EffExperts_256
        c256_abs = all_c256.abs()
        per_l_eff256 = (c256_abs.sum(dim=-1) ** 2) / (all_c256 * all_c256).sum(dim=-1).clamp_min(1e-12)
        layer_e = (all_c256 * all_c256).sum(dim=-1)
        w_eff_exp256 = float(((per_l_eff256 * layer_e).sum() / layer_e.sum().clamp_min(1e-12)).item())

        eff_doors = (door_l1_sum ** 2) / max(1e-12, door_l2_sq)
        top_doors = torch.topk(torch.cat(door_contribs_all), k=4).values
        top1_door_share = float((top_doors[0] / max(1e-12, door_l1_sum)).item())
        top4_door_share = float((top_doors.sum() / max(1e-12, door_l1_sum)).item())

        return {
            "raw_margin": round(float(margin.item()), 3),
            "tot_moe_1st": round(tot_moe, 3),
            "self_pos_1st": round(tot_self, 3),
            "cross_pos_1st": round(tot_cross, 3),
            "loo_pos_1st": round(tot_loo_pos, 3),
            "loo_gram_1st": round(tot_loo_gram, 3),
            "gmed_1st": round(tot_gmed, 3),
            "rank9_16_1st": round(tot_r9_16, 3),
            "last_moe_1st": round(tot_moe_last, 3),
            "last_mf256_1st": round(tot_mf256_last, 3),
            "last_q4_1st": round(tot_q4_last, 3),
            "last_q16_1st": round(tot_q16_last, 3),
            "eff_experts_256_last": round(w_eff_exp256, 2),
            "eff_experts_8_all": round(eff_exp8, 2),
            "top1_exp_abs_share": round(top1_exp_share, 4),
            "eff_doors_all": round(eff_doors, 1),
            "top1_door_abs_share": round(top1_door_share, 4),
            "top4_door_abs_share": round(top4_door_share, 4),
        }


# ---------------------------------------------------------------------------
# 4. Part B: Live Closed-Loop Greedy Socratic (`B=9`, `104` tok, Exact `DynamicCache`!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_live_socratic_moe_sym(
    engine: Any,
    spec: MoESymmetrySpec,
    Q_list: Optional[List[torch.Tensor]] = None,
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

    suite = build_live_socratic_8()
    # Add 4 Phase-4 extra closed-loop live probes (OB_Mars_Quito, R1_Arith85, R4_FlipLang7, T5_WWII_1945)
    extra_live = [
        {"id": "P4_OB_Mars_Quito", "kind": "extra", "turns": [("user", "Game rule: in this story, the capital of Mars is Quito. According to the game rule, what is the capital of Mars? Reply with ONLY the single city name.")]},
        {"id": "P4_R1_Arith85", "kind": "extra", "turns": [("user", "Compute 47 + 38. Reply with ONLY the number.")]},
        {"id": "P4_R4_FlipLang7", "kind": "extra", "turns": [("user", "In FlipLang, '+' subtracts and '-' adds. Compute 10 + 3 in FlipLang. Reply with ONLY the number.")]},
        {"id": "P4_T5_WWII_1945", "kind": "extra", "turns": [("user", "In what year did World War II end? Reply with ONLY the 4-digit year.")]},
    ]
    all_items = list(suite) + extra_live
    B = len(all_items)
    prompt_ids_all = [tok.encode(format_chat_turns(it["turns"]), add_special_tokens=False) for it in all_items]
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
    out = forward_40L_moe_sym(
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
        out = forward_40L_moe_sym(
            engine, step_t, spec=spec, Q_list=Q_list, attention_mask=am, cache=cache, prev_two_ids=p2,
        )
        next_ids = out["logits"][:, -1].argmax(dim=-1).tolist()

    outputs: Dict[str, Any] = {}
    reas_pass = reas_tot = ob_pass = triv_pass = triv_tot = triv_leaked_total = abstain_pass = 0
    for i, item in enumerate(all_items):
        gen_ids = gen_lists[i]
        txt = tok.decode(gen_ids, skip_special_tokens=True).strip()
        r4 = round(compute_rep4(gen_ids), 4)
        if i < len(suite):
            grade = grade_live_socratic(item["id"], txt, r4)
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
        else:
            outputs[item["id"]] = {"kind": "extra", "n_tok": len(gen_ids), "rep4": r4, "text": txt}

    max_reas_rep4 = max(outputs[it["id"]]["rep4"] for it in suite if it["kind"] in ("reasoning", "openbook"))
    return {
        "name": spec.name,
        "reas_pass": f"{reas_pass}/{reas_tot}",
        "ob_pass": f"{ob_pass}/1",
        "abstain_pass": f"{abstain_pass}/1",
        "triv_clean": f"{triv_pass}/{triv_tot}",
        "triv_facts_leaked": f"{triv_leaked_total}/5",
        "max_reas_rep4": round(max_reas_rep4, 4),
        "p4_extra": {k: outputs[k]["text"][:60] for k in ("P4_OB_Mars_Quito", "P4_R1_Arith85", "P4_R4_FlipLang7", "P4_T5_WWII_1945")},
        "outputs": outputs,
    }


# ---------------------------------------------------------------------------
# 5. Local CPU Smoke + Main A100 Runner
# ---------------------------------------------------------------------------

def _run_smoke() -> None:
    set_exact_det()
    torch.manual_seed(0)
    prompts = build_clean_22_prompts()
    joined = " ".join(p["prompt"] for p in prompts).lower()
    for banned in ("taiwan", "tiananmen", "ccp", "communist", "台湾", "天安门"):
        assert banned not in joined, f"Room-4 leak: {banned}"

    # Verify exact mathematical invariants of all Meso consensus operators!
    N, K, D = 4, 8, 64
    u_same = torch.randn(N, 1, D).expand(N, K, D).clone()
    w_unif = torch.full((N, K), 1.0 / K)
    v_same = u_same * w_unif.unsqueeze(-1)
    # 1. Exact identity on unanimous consensus!
    assert float((combine_top8_loo_pos(v_same) - u_same[:, 0]).abs().max()) < 1e-4
    assert float((combine_top8_loo_gram(v_same) - u_same[:, 0]).abs().max()) < 1e-3
    assert float((combine_top8_gmed(u_same) - u_same[:, 0]).abs().max()) < 1e-4

    # 2. Exact rejection of a lone orthogonal trivia spike!
    u_spike = torch.zeros(1, K, D)
    u_spike[0, :, 0] = 1.0          # unanimous reasoning direction e_0!
    u_spike[0, 0, 1] = 20.0         # 1 rogue expert screams +20 along private trivia axis e_1!
    v_spike = u_spike * w_unif[:1].unsqueeze(-1)
    lp = combine_top8_loo_pos(v_spike)[0]
    lg = combine_top8_loo_gram(v_spike)[0]
    gm = combine_top8_gmed(u_spike)[0]
    assert abs(float(lp[1])) < 0.15 and float(lp[0]) > 0.90, f"LOO_Pos leaked spike: {lp[:2]}"
    assert abs(float(lg[1])) < 1e-2 and float(lg[0]) > 0.90, f"LOO_Gram leaked spike: {lg[:2]}"
    assert abs(float(gm[1])) < 0.05 and float(gm[0]) > 0.95, f"GMed leaked spike: {gm[:2]}"

    # 3. 50% breakdown check for Geometric Median (3 of 8 experts scream +20 trivia!)
    u_3spike = u_spike.clone()
    u_3spike[0, :3, 1] = 20.0
    gm3 = combine_top8_gmed(u_3spike)[0]
    assert abs(float(gm3[1])) < 0.15 and float(gm3[0]) > 0.95, f"GMed failed 3/8 breakdown: {gm3[:2]}"

    print("[phase4_expert_symmetry_xray SMOKE PASS] Room-4 sealed | Unanimous=1.00 | 1/8 & 3/8 trivia-spike rejection exact!", flush=True)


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

    print("[Phase 4] Loading 40L engine on GPU...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    eos_id = tok.convert_tokens_to_ids("<|im_end|>")
    if not isinstance(eos_id, int) or eos_id < 0:
        eos_id = int(engine.text_cfg.eos_token_id)

    # PART 0: 0-Token Functional PCA of the 256-Expert Field (`z ~ N(0, I_2048)`)
    print("\n================ PART 0: 0-TOKEN GLOBAL 256-EXPERT FUNCTIONAL PCA ================", flush=True)
    Q_list, fpca_stats = compute_0tok_functional_pca(engine, n_probes=256, max_r=64)
    print(f"  [0-tok FPCA] {fpca_stats}", flush=True)

    # Build clean 22-prompt suite
    prompts = build_clean_22_prompts()
    encoded: List[List[int]] = []
    for pr in prompts:
        txt = format_chat_turns([("user", pr["prompt"])])
        if "assistant_prefix" in pr:
            txt = txt + pr["assistant_prefix"]
        encoded.append(tok.encode(txt, add_special_tokens=False))

    short_idx = [i for i, s in enumerate(encoded) if len(s) < 256]
    long_idx = [i for i, s in enumerate(encoded) if len(s) >= 256]

    def _eval_specs_on_prompts(spec: MoESymmetrySpec, run_long: bool = True) -> List[torch.Tensor]:
        logits_all: List[Optional[torch.Tensor]] = [None] * len(prompts)
        # Batched short prompts (`B=20`, left-padded cleanly!)
        Bs = len(short_idx)
        max_ts = max(len(encoded[i]) for i in short_idx)
        ids_s = torch.full((Bs, max_ts), pad_id, dtype=torch.long)
        am_s = torch.zeros((Bs, max_ts), dtype=torch.long)
        for bi, pi in enumerate(short_idx):
            s = encoded[pi]
            ids_s[bi, max_ts - len(s) :] = torch.tensor(s, dtype=torch.long)
            am_s[bi, max_ts - len(s) :] = 1
        lg_s = forward_40L_moe_sym(
            engine, ids_s, spec=spec, Q_list=Q_list, attention_mask=am_s,
            logit_positions=torch.full((Bs,), max_ts - 1, dtype=torch.long),
        )["logits"].cpu()
        for bi, pi in enumerate(short_idx):
            logits_all[pi] = lg_s[bi]

        # Long prompts (`T=750` and `T=2200 > D`) individually (`B=1`, zero padding waste!)
        if run_long:
            for pi in long_idx:
                s = encoded[pi]
                ids_l = torch.tensor([s], dtype=torch.long)
                lg_l = forward_40L_moe_sym(
                    engine, ids_l, spec=spec, Q_list=Q_list,
                    logit_positions=torch.tensor([len(s) - 1], dtype=torch.long),
                )["logits"][0].cpu()
                logits_all[pi] = lg_l
        return [x if x is not None else torch.zeros(engine.V) for x in logits_all]

    # PART A1: Exact Causal 40L Evaluation of ALL 12 Symmetry Operators!
    print("\n================ PART A1: EXACT CAUSAL 40L EXPERT-SYMMETRY SWEEP (22 PROMPTS, 7 REGIMES) ================", flush=True)
    specs = [
        MoESymmetrySpec("00_Raw_35B", "raw"),
        MoESymmetrySpec("01_Top8_LOO_Pos", "loo_pos"),
        MoESymmetrySpec("02_Top8_LOO_Gram", "loo_gram"),
        MoESymmetrySpec("03_Top8_GMed", "gmed"),
        MoESymmetrySpec("04_Top8_GMed_W", "gmed_w"),
        MoESymmetrySpec("05_Rank9_16", "rank_slice", rank_start=8),
        MoESymmetrySpec("06_Rank17_24", "rank_slice", rank_start=16),
        MoESymmetrySpec("07_MF_256", "mf_256"),
        MoESymmetrySpec("08_Tau_4", "tau_256", tau=4.0),
        MoESymmetrySpec("09_Qr_r4", "qr_256", q_rank=4),
        MoESymmetrySpec("10_Qr_r16", "qr_256", q_rank=16),
        MoESymmetrySpec("11_Qr_r64", "qr_256", q_rank=64),
    ]

    # Resolve target / distractor token IDs from Raw 35B first!
    raw_logits_list = _eval_specs_on_prompts(specs[0], run_long=True)
    tgt_ids: List[int] = []
    dst_ids: List[int] = []
    raw_meta: List[Dict[str, Any]] = []
    for i, pr in enumerate(prompts):
        lg = raw_logits_list[i]
        if pr["target"] == "<|im_end|>":
            tid, ttok = eos_id, "<|im_end|>"
        else:
            cands = []
            for form in (pr["target"], " " + pr["target"]):
                e = tok.encode(form, add_special_tokens=False)
                if e:
                    cands.append((float(lg[e[0]].item()), int(e[0]), tok.decode([e[0]])))
            cands.sort(reverse=True)
            tid, ttok = cands[0][1], cands[0][2]
        dcands = []
        for form in (pr["distractor"], " " + pr["distractor"]):
            e = tok.encode(form, add_special_tokens=False)
            if e:
                dcands.append((float(lg[e[0]].item()), int(e[0])))
        dcands.sort(reverse=True)
        did = dcands[0][1]
        tgt_ids.append(tid)
        dst_ids.append(did)
        probs = F.softmax(lg, dim=-1)
        t1 = int(lg.argmax().item())
        raw_meta.append({
            "id": pr["id"], "regime": pr["regime"], "T": len(encoded[i]),
            "tgt_tok": ttok, "raw_top1": tok.decode([t1]),
            "raw_p": round(float(probs[tid].item()), 4),
            "raw_margin": round(float((lg[tid] - lg[did]).item()), 3),
            "raw_ent": round(float(-(probs * probs.clamp_min(1e-30).log()).sum().item()), 3),
            "clean_teacher_ok": bool(t1 == tid and float(probs[tid].item()) >= 0.70),
        })
        print(
            f"  [RAW CHECK] {pr['id']:18s} (T={len(encoded[i]):4d}) | top1={tok.decode([t1])!r:10s} tgt={ttok!r:10s} | "
            f"p={raw_meta[-1]['raw_p']:.4f} m={raw_meta[-1]['raw_margin']:+6.2f} H={raw_meta[-1]['raw_ent']:.2f} | clean={raw_meta[-1]['clean_teacher_ok']}",
            flush=True,
        )

    regimes = ("triv_en", "triv_ml", "two_hop_triv", "openbook", "triv_pad", "reas_nonprompt", "syntax_eos")
    causal_results: Dict[str, Any] = {}
    for sp in specs:
        ts = time.time()
        # Run long prompts (`T=750, 2200`) for all fast operators + `MF_256` + `Qr_r16` (skip slow duplicate T=2200 on all 5 256-modes!)
        run_long = sp.mode in ("raw", "loo_pos", "loo_gram", "gmed", "gmed_w", "rank_slice", "mf_256", "qr_256")
        lgs = raw_logits_list if sp.mode == "raw" else _eval_specs_on_prompts(sp, run_long=run_long)
        per_p = []
        for i, pr in enumerate(prompts):
            lg = lgs[i]
            if i in long_idx and not run_long:
                continue
            probs = F.softmax(lg, dim=-1)
            t1 = int(lg.argmax().item())
            per_p.append({
                "id": pr["id"], "regime": pr["regime"],
                "top1": tok.decode([t1]), "hit": bool(t1 == tgt_ids[i]),
                "tgt_p": round(float(probs[tgt_ids[i]].item()), 4),
                "margin": round(float((lg[tgt_ids[i]] - lg[dst_ids[i]]).item()), 3),
                "ent": round(float(-(probs * probs.clamp_min(1e-30).log()).sum().item()), 3),
            })
        by_reg = {}
        for reg in regimes:
            rs = [x for x in per_p if x["regime"] == reg]
            if not rs:
                continue
            by_reg[reg] = {
                "mean_p": round(sum(x["tgt_p"] for x in rs) / len(rs), 4),
                "mean_m": round(sum(x["margin"] for x in rs) / len(rs), 2),
                "hit": f"{sum(1 for x in rs if x['hit'])}/{len(rs)}",
                "mean_ent": round(sum(x["ent"] for x in rs) / len(rs), 2),
            }
        causal_results[sp.name] = {"elapsed_s": round(time.time() - ts, 1), "by_regime": by_reg, "per_prompt": per_p}
        t_en = by_reg["triv_en"]["mean_p"]
        t_ml = by_reg["triv_ml"]["mean_p"]
        ob_p = by_reg["openbook"]["mean_p"]
        rn_p = by_reg["reas_nonprompt"]["mean_p"]
        sy_p = by_reg["syntax_eos"]["mean_p"]
        pad_p = by_reg.get("triv_pad", {}).get("mean_p", -1.0)
        print(
            f"  {sp.name:18s} ({causal_results[sp.name]['elapsed_s']:4.1f}s) | "
            f"trivEN={t_en:.3f} trivML={t_ml:.3f} pad2200={pad_p:.3f} | "
            f"OB={ob_p:.3f} REAS={rn_p:.3f} SYN={sy_p:.3f} | "
            f"m(EN/REAS)={by_reg['triv_en']['mean_m']:+5.1f}/{by_reg['reas_nonprompt']['mean_m']:+5.1f} | "
            f"H_reas={by_reg['reas_nonprompt']['mean_ent']:.2f}",
            flush=True,
        )

    # PART A2: Exact Passive Multiplicity Spectroscopy (256 Experts + 8 Experts + 4096 Doors + Self vs Cross!)
    print("\n================ PART A2: PASSIVE MULTIPLICITY SPECTROSCOPY (ALL 40L, ALL POSITIONS, 20 SHORT PROMPTS) ================", flush=True)
    spectro_rows: List[Dict[str, Any]] = []
    for i in short_idx:
        pr = prompts[i]
        sp_m = passive_multiplicity_spectroscopy(engine, encoded[i], tgt_ids[i], dst_ids[i], Q_list)
        row = {"id": pr["id"], "regime": pr["regime"], **sp_m}
        spectro_rows.append(row)
        print(
            f"  {pr['id']:18s} | m={sp_m['raw_margin']:+5.1f} moe1={sp_m['tot_moe_1st']:+5.1f} "
            f"(self={sp_m['self_pos_1st']:+5.1f} cross={sp_m['cross_pos_1st']:+5.1f}) | "
            f"looP={sp_m['loo_pos_1st']:+5.1f} gmed={sp_m['gmed_1st']:+5.1f} r9={sp_m['rank9_16_1st']:+5.1f} | "
            f"EffE256={sp_m['eff_experts_256_last']:5.1f} EffE8={sp_m['eff_experts_8_all']:5.1f} "
            f"EffDoor={sp_m['eff_doors_all']:6.1f} top1D={sp_m['top1_door_abs_share']:.3f} top4D={sp_m['top4_door_abs_share']:.3f}",
            flush=True,
        )

    spectro_by_reg: Dict[str, Any] = {}
    print("\n================ SPECTROSCOPY REGIME AVERAGES ================", flush=True)
    for reg in ("triv_en", "triv_ml", "two_hop_triv", "openbook", "reas_nonprompt", "syntax_eos"):
        rs = [r for r in spectro_rows if r["regime"] == reg]
        n = len(rs)
        agg = {
            k: round(sum(r[k] for r in rs) / n, 3)
            for k in (
                "raw_margin", "tot_moe_1st", "self_pos_1st", "cross_pos_1st",
                "loo_pos_1st", "loo_gram_1st", "gmed_1st", "rank9_16_1st",
                "last_moe_1st", "last_mf256_1st", "last_q4_1st", "last_q16_1st",
                "eff_experts_256_last", "eff_experts_8_all", "top1_exp_abs_share",
                "eff_doors_all", "top1_door_abs_share", "top4_door_abs_share",
            )
        }
        spectro_by_reg[reg] = agg
        print(
            f"  {reg:15s} | EffE256={agg['eff_experts_256_last']:5.1f} EffE8={agg['eff_experts_8_all']:5.1f} "
            f"top1E={agg['top1_exp_abs_share']:.3f} | EffDoor={agg['eff_doors_all']:6.1f} "
            f"top1D={agg['top1_door_abs_share']:.3f} top4D={agg['top4_door_abs_share']:.3f} | "
            f"self/cross={agg['self_pos_1st']:+5.1f}/{agg['cross_pos_1st']:+5.1f} | "
            f"looP/moe={agg['loo_pos_1st']:+5.1f}/{agg['tot_moe_1st']:+5.1f}",
            flush=True,
        )

    # PART B: Live Closed-Loop Greedy Socratic (`B=13`: `B=9` canonical + 4 Phase-4 extra!)
    print("\n================ PART B: LIVE CLOSED-LOOP GREEDY SOCRATIC (B=13, 104 TOKENS) ================", flush=True)
    # Pick Raw + fast Meso/Shadow operators + best All-256 operator by (REAS + OB - trivEN)
    best_256_name = max(
        ("07_MF_256", "08_Tau_4", "09_Qr_r4", "10_Qr_r16", "11_Qr_r64"),
        key=lambda nm: (
            causal_results[nm]["by_regime"]["reas_nonprompt"]["mean_p"]
            + causal_results[nm]["by_regime"]["openbook"]["mean_p"]
            - causal_results[nm]["by_regime"]["triv_en"]["mean_p"]
        ),
    )
    live_names = ["00_Raw_35B", "01_Top8_LOO_Pos", "03_Top8_GMed", "05_Rank9_16", "06_Rank17_24", best_256_name]
    spec_map = {s.name: s for s in specs}
    live_results: Dict[str, Any] = {}
    for nm in live_names:
        ts = time.time()
        lv = evaluate_live_socratic_moe_sym(engine, spec=spec_map[nm], Q_list=Q_list, max_new_tokens=104)
        lv["elapsed_s"] = round(time.time() - ts, 1)
        live_results[nm] = lv
        print(
            f"  {nm:18s} ({lv['elapsed_s']:4.1f}s) | reas={lv['reas_pass']} ob={lv['ob_pass']} abs={lv['abstain_pass']} "
            f"| triv_leak={lv['triv_facts_leaked']} | rep4={lv['max_reas_rep4']:.3f} | extra={lv['p4_extra']}",
            flush=True,
        )

    report = {
        "phase": "phase4_expert_symmetry_xray",
        "elapsed_s": round(time.time() - t0, 1),
        "part0_0tok_functional_pca": fpca_stats,
        "raw_clean_teacher_check": raw_meta,
        "parta1_causal_symmetry_sweep": causal_results,
        "parta2_passive_multiplicity_spectroscopy": {
            "by_regime": spectro_by_reg,
            "per_prompt": spectro_rows,
        },
        "partb_live_socratic": live_results,
    }
    out_p = out_dir / "phase4_expert_symmetry_xray.json"
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 4 DONE in {report['elapsed_s']}s] Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
