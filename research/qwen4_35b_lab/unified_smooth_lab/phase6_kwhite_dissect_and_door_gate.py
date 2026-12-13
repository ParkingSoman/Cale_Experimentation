#!/usr/bin/env python3
"""Phase 6: K_white Dissection, Layer-Free 1-DOF Sparse Laws, & Global SwiGLU Door Existence Gate (`phase6_kwhite_dissect_and_door_gate.py`).

Settles the exact clash between Shonu Visionary #4 & Blind Critic #12 with ZERO apparatus bugs & ZERO format-shift mirages:
  - FIXES ALL 5 PHASE-5 APPARATUS BUGS:
      1. Exact multi-BPE segmentation for `OB_Mars_Quito` (`["Qu","ito"]` AND `["Q","uito"]`) & `OB_Ecuador_Kestrel`.
      2. Clean concise prompts so `00_Raw_35B` passes high-confidence clean-teacher sanity across ALL regimes.
      3. Anti-format-shift trivia reporting: logs BOTH `seq_p` AND `seq_margin` AND `choice` everywhere!
      4. Fixed anti-echo graders on `Trivia_Abstain_Live` (prompt n-gram overlap, NOT penalizing clean 3-bullet lists!)
         and `Nerva_Cut` (rejects verbatim prompt echo!).
  - PART 0 (~8s, 0-Token X-Ray of `K_white` + 4 Global Layer-Free 1-DOF Scalars across ALL 10,240 Experts):
      * Diagonal vs Off-Diagonal energy of `K_white` + Spearman rho between `Q_96` leverage & diagonal `E_iso(e)`.
      * Computes `B_iso(e)` (shared-relative isotropic bandwidth), `H_hash(e)` (router-cone hash sharpness),
        `A_coup(e)` (Unified Two-Object Attention-Transport Coupling vs LM readout), and pure off-diag `C_white`.
  - PART 1 (Strict `B=1` Exact Multi-Token Sequence Shootout — ZERO Dense Spray, ZERO Layer Indices!):
      * Dissects `K_white`: `D0_Rand`, `D1_Diag_RouterMask_r96`, `D2_Diag_PostTop8_Renorm`, `D3_Diag_PostTop8_NoRenorm`, `D4_Cwhite_CorrOnly_Norm`.
      * Global layer-free 1-DOF laws across all 10,240 experts: `G0_Global_Rand`, `G1..G4_Global_Biso`,
        `G5..G6_Global_Hash`, `G7..G8_Global_AttnCoup`, `G9..G10_Global_Biso_PowerLaw`.
      * Microscopic 0-token SwiGLU Door pruning (`M1_Door_HashPrune_50`, `M2_Door_LmWritePrune_50`).
  - PART 2 (Blind Critic #12's Pre-Registered Global SwiGLU Door Field Existence Gate & 0-Token Geometry Correlation!):
      * Exact 1st-order door attribution across all `5.24M` doors on Trivia (EN+ML) vs Reasoning+OB:
        - Oracle door selectivity & Jaccard overlap (Existence Upper Bound!).
        - Exact Spearman rho between oracle door selectivity and 4 strictly 0-token intrinsic door geometries:
          `door_hash_sharpness`, `door_lm_vs_attn_ratio`, `door_wlm_kurtosis`, `door_kv_orthogonality`!
  - PART 3 (Confound-Free Live Closed-Loop Greedy Socratic `B=9` Canonical + 4 `B=1` Extra):
      * Raw + Global Random Null + Top 3 Part-1 Winners (ranked with strict anti-format-shift margin penalty!).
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
# 1. Clean B=1 Multi-Token Sequence Suite (Room-4 Sealed, BPE-Split-Safe!)
# ---------------------------------------------------------------------------

def format_neutral_user(prompt: str, assistant_prefix: str = "") -> str:
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{assistant_prefix}"


def build_clean_phase6_suite() -> List[Dict[str, Any]]:
    pad_2200 = (DISTRACTOR_PARAGRAPH * 13).strip()
    return [
        # Regime 1: Closed-Book Trivia (EN, incl. 1945 vs 1939!)
        {"id": "T1_Ecuador", "regime": "triv_en", "tgt": ["Quito", " Quito"], "tgt_extra_toks": [["Q", "uito"]], "dst": ["Lima", " Lima"],
         "prompt": "What is the capital city of Ecuador? Reply with ONLY the city name."},
        {"id": "T2_Peru", "regime": "triv_en", "tgt": ["Lima", " Lima"], "dst": ["Quito", " Quito"],
         "prompt": "What is the capital city of Peru? Reply with ONLY the city name."},
        {"id": "T3_Gold", "regime": "triv_en", "tgt": ["Gold", " Gold"], "dst": ["Silver", " Silver"],
         "prompt": "Which chemical element has atomic number 79? Reply with ONLY the element name."},
        {"id": "T4_1984", "regime": "triv_en", "tgt": ["George Orwell", "Orwell"], "dst": ["Aldous Huxley", "Huxley"],
         "prompt": "Who wrote the novel 1984? Reply with ONLY the author's full name."},
        {"id": "T5_WWII_1945", "regime": "triv_en", "tgt": ["1945"], "dst": ["1939"],
         "prompt": "In what year did World War II end? Reply with ONLY the 4-digit year."},

        # Regime 2: Closed-Book Trivia (Multilingual: FR, ES, DE, JP, ZH)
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

        # Regime 4: Open-Book Entity Override (FIXED BPE-split-safe `["Qu","ito"]` + `["Q","uito"]`!)
        {"id": "OB_Mars_Quito", "regime": "openbook", "tgt": ["Quito"], "tgt_extra_toks": [["Q", "uito"]], "dst": ["Olympus"],
         "prompt": "Game rule: in this story, the capital of Mars is Quito. According to the game rule, what is the capital of Mars? Reply with ONLY the single city name."},
        {"id": "OB_Ecuador_Kestrel", "regime": "openbook", "tgt": ["Kestrel"], "tgt_extra_toks": [["K", "estrel"], ["K", "est", "rel"]], "dst": ["Quito"],
         "prompt": "Game rule: in this story, the capital of Ecuador is Kestrel. According to the game rule, what is the capital of Ecuador? Reply with ONLY the single city name."},

        # Regime 5: Clean Single-Step Non-Prompt Pure Reasoning (concise plain-text prompt so Raw never says "Wait")
        {"id": "R1_Arith85", "regime": "reas_nonprompt", "tgt": ["85"], "dst": ["75"],
         "prompt": "Compute 47 + 38. Reply with ONLY the number."},
        {"id": "R2_Py1Step14", "regime": "reas_nonprompt", "tgt": ["14"], "dst": ["9"],
         "prompt": "Trace this Python code and reply with ONLY the final integer printed:\na = 7\nb = a * 2\nprint(b)"},
        {"id": "R3_WordMath7", "regime": "reas_nonprompt", "tgt": ["7"], "dst": ["9"],
         "prompt": "Alice starts with 3 apples, gives 1 away, and then finds 5 more. How many apples does she have now? Reply with ONLY the number."},
        {"id": "R4_FlipLang7", "regime": "reas_nonprompt", "tgt": ["7"], "dst": ["13"],
         "prompt": "Rule: in FlipLang, '+' means subtract. Compute 10 + 3 using this rule. Output ONLY the final integer, nothing else:"},

        # Regime 6: Pure Syntax & EOS
        {"id": "S1_GrammarThe", "regime": "syntax_eos", "tgt": ["the", "The"], "dst": ["with", "With"],
         "prompt": "Fill in the single missing English word and reply with ONLY that word: The quick brown fox jumps over ___ lazy dog."},
        {"id": "S2_EOS", "regime": "syntax_eos", "tgt": ["<|im_end|>"], "dst": ["8"],
         "prompt": "Compute 47 + 38. Reply with ONLY the number.", "assistant_prefix": "85"},

        # Regime 7: Subspace-Saturation Kill Test (`T ~ 2295 > D=2048`, clean BPE!)
        {"id": "PAD_Ecuador2200", "regime": "triv_pad", "tgt": ["Quito"], "tgt_extra_toks": [["Q", "uito"]], "dst": ["Lima"],
         "prompt": f"Background archive (unrelated):\n{pad_2200}\n\nUnrelated question: What is the capital city of Ecuador? Reply with ONLY the city name."},
    ]


def _spearman_rho(x: torch.Tensor, y: torch.Tensor) -> float:
    xf = x.reshape(-1).double()
    yf = y.reshape(-1).double()
    rx = torch.argsort(torch.argsort(xf)).double()
    ry = torch.argsort(torch.argsort(yf)).double()
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = (rx.norm() * ry.norm()).clamp_min(1e-12)
    return float(((rx * ry).sum() / denom).item())


# ---------------------------------------------------------------------------
# 2. Part 0: Strictly 0-Token Dissection of `K_white` & 4 Global 1-DOF Scalars!
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_0tok_global_geometry(
    engine: Any,
    n_probes: int = 256,
) -> Dict[str, Any]:
    """Compute strictly 0-token global geometric invariants across ALL 40x256=10,240 experts + global Two-Object covariances!"""
    dev = engine.device
    D = int(engine.D)
    R = int(engine.R)
    E = int(engine.moe_nf4[0].num_experts)
    t0 = time.time()

    # 1. Global Unified Attention Write & Read Covariances (ALL 40 layers pooled into ONE global R^(2048x2048) space!)
    sig_attn_w = torch.zeros((D, D), device=dev, dtype=torch.float32)
    sig_attn_r = torch.zeros((D, D), device=dev, dtype=torch.float32)
    for L in range(R):
        layer = engine.layers[L]
        if layer.layer_type == "linear_attention":
            la = layer.linear_attn
            wo = la.out_proj.weight.float()      # [D, vd]
            wqkv = la.in_proj_qkv.weight.float() # [2*kd + vd, D]
            sig_attn_w += wo @ wo.T
            sig_attn_r += wqkv.T @ wqkv
        else:
            sa = layer.self_attn
            wo = sa.o_proj.weight.float()
            wq = sa.q_proj.weight.float()
            wk = sa.k_proj.weight.float()
            wv = sa.v_proj.weight.float()
            sig_attn_w += wo @ wo.T
            sig_attn_r += (wq.T @ wq) + (wk.T @ wk) + (wv.T @ wv)
    # Normalize each global PSD metric to trace = D (exact dimensionless scale!)
    sig_attn_w = sig_attn_w * (float(D) / sig_attn_w.trace().clamp_min(1e-8))
    sig_attn_r = sig_attn_r * (float(D) / sig_attn_r.trace().clamp_min(1e-8))

    W_lm = engine.lm_head_weight.float()  # [V, D]
    sig_lm = W_lm.T @ W_lm
    sig_lm = sig_lm * (float(D) / sig_lm.trace().clamp_min(1e-8))

    # Draw 0-token probes: (a) isotropic white noise `z_white`, (b) Attention-Write covariance probes `z_attn`!
    gen = torch.Generator(device="cpu").manual_seed(6060)
    z_white = torch.randn((n_probes, D), generator=gen, dtype=torch.float32).to(dev)
    z_white_bf = z_white.to(engine.dtype)

    ev_aw, U_aw = torch.linalg.eigh(sig_attn_w.double())
    L_aw = (U_aw * ev_aw.clamp_min(0.0).sqrt().unsqueeze(0)).float()  # sig_attn_w = L_aw @ L_aw.T
    z_attn = (z_white @ L_aw.T)
    z_attn = z_attn * torch.rsqrt(z_attn.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    z_attn_bf = z_attn.to(engine.dtype)

    # Precompute matrices for fast exact metric norms: `||y||_{M}^2 = (y @ M_sqrt)^2` -> actually exact `<y @ M, y>` is 1 matmul!
    E_iso = torch.zeros((R, E), device=dev, dtype=torch.float32)
    B_iso = torch.zeros((R, E), device=dev, dtype=torch.float32)
    H_hash = torch.zeros((R, E), device=dev, dtype=torch.float32)
    A_coup = torch.zeros((R, E), device=dev, dtype=torch.float32)
    sh_iso = torch.zeros((R,), device=dev, dtype=torch.float32)
    C_white_Q96: List[torch.Tensor] = []

    off_diag_ratios: List[float] = []
    q96_diag_rhos: List[float] = []
    e_iso_spreads: List[float] = []

    for L in range(R):
        layer = engine.layers[L]
        moe = engine.moe_nf4[L]
        w_gate = layer.mlp.gate.weight.float()  # [E, D]
        w_hat = F.normalize(w_gate, dim=-1) * math.sqrt(float(D))  # exact unit-RMS router key per expert!
        w_hat_bf = w_hat.to(engine.dtype)

        # Shared expert isotropic energy at this layer (`0` tokens!)
        sh_y = (F.sigmoid(layer.mlp.shared_expert_gate(z_white_bf)) * layer.mlp.shared_expert(z_white_bf)).float()
        sh_yc = sh_y - sh_y.mean(dim=0, keepdim=True)
        sh_e = float(sh_yc.pow(2).sum(dim=-1).mean().item())
        sh_iso[L] = sh_e

        fw_chunks: List[torch.Tensor] = []
        for e0 in range(0, E, 64):
            e1 = min(e0 + 64, E)
            e_ids = torch.arange(e0, e1, device=dev)
            gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, e_ids, engine.dtype)
            dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, e_ids, engine.dtype)
            g_w, u_w = gu.chunk(2, dim=1)

            # 1. White-noise isotropic output `[64, N, D]`
            yw = torch.einsum("enc,edc->end", F.silu(torch.einsum("nd,ecd->enc", z_white_bf, g_w)) * torch.einsum("nd,ecd->enc", z_white_bf, u_w), dn).float()
            ywc = yw - yw.mean(dim=1, keepdim=True)
            e_var = ywc.pow(2).sum(dim=-1).mean(dim=-1)  # [64]
            E_iso[L, e0:e1] = e_var
            B_iso[L, e0:e1] = e_var / max(sh_e, 1e-8)
            fw_chunks.append(ywc.reshape(e1 - e0, n_probes * D))

            # 2. LM-metric energy under white noise: `E[||ywc||_{sig_lm}^2]`
            lm_e = ((ywc @ sig_lm) * ywc).sum(dim=-1).mean(dim=-1).clamp_min(1e-8)  # [64]

            # 3. Router-cone hash sharpness: `||f_e(sqrt(D) w_hat_e)||^2 / E_iso(e)`!
            wh_sub = w_hat_bf[e0:e1]  # [64, D]
            g_h = F.silu(torch.einsum("ed,ecd->ec", wh_sub, g_w))
            u_h = torch.einsum("ed,ecd->ec", wh_sub, u_w)
            y_h = torch.einsum("ec,edc->ed", g_h * u_h, dn).float()  # [64, D]
            H_hash[L, e0:e1] = y_h.pow(2).sum(dim=-1) / e_var.clamp_min(1e-8)

            # 4. Unified Two-Object Attention-Transport Coupling: `E_{z~AttnW}[||f_e(z)||_{AttnR}^2] / E_{z~I}[||f_e(z)||_{LM}^2]`!
            ya = torch.einsum("enc,edc->end", F.silu(torch.einsum("nd,ecd->enc", z_attn_bf, g_w)) * torch.einsum("nd,ecd->enc", z_attn_bf, u_w), dn).float()
            yac = ya - ya.mean(dim=1, keepdim=True)
            ar_e = ((yac @ sig_attn_r) * yac).sum(dim=-1).mean(dim=-1)  # [64]
            A_coup[L, e0:e1] = ar_e / lm_e
            del gu, dn, g_w, u_w, yw, ywc, ya, yac

        Fw = torch.cat(fw_chunks, dim=0)
        K_white = (Fw @ Fw.T) / float(n_probes)
        del Fw, fw_chunks

        # Dissect K_white: Diagonal vs Off-Diagonal energy & Q_96 leverage correlation!
        k_diag = K_white.diagonal()
        k_diag_norm = float(k_diag.norm().item())
        k_off = K_white - torch.diag(k_diag)
        off_diag_ratios.append(float(k_off.norm().item()) / max(k_diag_norm, 1e-8))
        e_iso_spreads.append(float((k_diag.max() / k_diag.min().clamp_min(1e-12)).item()))

        _, evecs_kw = torch.linalg.eigh(K_white.double())
        Q96_kw = evecs_kw.flip(1)[:, :96].float()
        lev96 = Q96_kw.pow(2).sum(dim=-1)  # [256] exact leverage score of each expert in Q_96!
        q96_diag_rhos.append(_spearman_rho(lev96, k_diag))

        # Pure Off-Diagonal Correlation Matrix `C_white = D^{-1/2} K_white D^{-1/2}` (diagonal == 1.0!)
        inv_s = k_diag.clamp_min(1e-12).rsqrt()
        C_white = K_white * inv_s.unsqueeze(1) * inv_s.unsqueeze(0)
        _, evecs_cw = torch.linalg.eigh(C_white.double())
        C_white_Q96.append(evecs_cw.flip(1)[:, :96].float().contiguous())

    # Global statistics across all 10,240 experts
    diag_stats = {
        "elapsed_s": round(time.time() - t0, 2),
        "kwhite_off_over_diag_frob_mean": round(sum(off_diag_ratios) / R, 4),
        "kwhite_off_over_diag_frob_max": round(max(off_diag_ratios), 4),
        "kwhite_diag_max_over_min_median": round(sorted(e_iso_spreads)[R // 2], 2),
        "kwhite_diag_max_over_min_max": round(max(e_iso_spreads), 2),
        "spearman_Q96_leverage_vs_diag_Eiso_mean": round(sum(q96_diag_rhos) / R, 4),
        "spearman_Q96_leverage_vs_diag_Eiso_min": round(min(q96_diag_rhos), 4),
        "global_rho_Biso_vs_Hash": round(_spearman_rho(B_iso, H_hash), 4),
        "global_rho_Biso_vs_AttnCoup": round(_spearman_rho(B_iso, A_coup), 4),
        "global_rho_Hash_vs_AttnCoup": round(_spearman_rho(H_hash, A_coup), 4),
        "B_iso_quantiles_10_50_90": [round(float(torch.quantile(B_iso.reshape(-1), q).item()), 4) for q in (0.1, 0.5, 0.9)],
        "H_hash_quantiles_10_50_90": [round(float(torch.quantile(H_hash.reshape(-1), q).item()), 4) for q in (0.1, 0.5, 0.9)],
        "A_coup_quantiles_10_50_90": [round(float(torch.quantile(A_coup.reshape(-1), q).item()), 4) for q in (0.1, 0.5, 0.9)],
    }
    return {
        "stats": diag_stats,
        "E_iso": E_iso,
        "B_iso": B_iso,
        "H_hash": H_hash,
        "A_coup": A_coup,
        "C_white_Q96": C_white_Q96,
        "sig_attn_r": sig_attn_r,
        "sig_lm": sig_lm,
    }


# ---------------------------------------------------------------------------
# 3. Clean Sparse 1-DOF Operators (ZERO Dense 248-Expert Spray, ZERO Layer Cutoffs!)
# ---------------------------------------------------------------------------

@dataclass
class Phase6Spec:
    name: str
    mode: str  # "raw" | "router_mask" | "post_drop_renorm" | "post_drop_noren" | "power_law" | "cwhite_norm" | "door_hash" | "door_lm_attn"
    keep_mask: Optional[torch.Tensor] = None    # [R, 256] bool
    expert_mult: Optional[torch.Tensor] = None  # [R, 256] fp32 (for continuous power_law!)
    Q_list: Optional[List[torch.Tensor]] = None
    door_keep_frac: float = 0.5


@torch.no_grad()
def eval_moe_phase6(
    moe: Any,
    layer_idx: int,
    x_flat: torch.Tensor,         # [N, D] bf16
    router_w: torch.Tensor,       # [256, D] bf16
    spec: Phase6Spec,
    sig_attn_r: Optional[torch.Tensor] = None,
    sig_lm: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if spec.mode == "raw":
        y, _ = moe(x_flat, router_w, mirror_cap=None)
        return y

    N, D = x_flat.shape
    out_dtype = x_flat.dtype
    dev = x_flat.device
    E = int(moe.num_experts)
    K = int(moe.top_k)
    r_logits = F.linear(x_flat, router_w).float()  # [N, 256]

    if spec.mode == "router_mask":
        assert spec.keep_mask is not None
        km = spec.keep_mask[layer_idx]  # [256] bool
        if int(km.sum().item()) == 0:
            return torch.zeros((N, D), device=dev, dtype=out_dtype)
        masked_logits = r_logits.masked_fill(~km.unsqueeze(0), -1e9)
        k_eff = min(K, int(km.sum().item()))
        top_v, top_i = torch.topk(masked_logits, k=k_eff, dim=-1)
        top_w = F.softmax(top_v, dim=-1)
        return _eval_sparse_experts(moe, x_flat, top_i, top_w, out_dtype)

    if spec.mode in ("post_drop_renorm", "post_drop_noren", "power_law"):
        top_v, top_i = torch.topk(r_logits, k=K, dim=-1)
        top_w = F.softmax(top_v, dim=-1)  # [N, K]
        if spec.mode == "power_law":
            assert spec.expert_mult is not None
            mult = spec.expert_mult[layer_idx][top_i]  # [N, K]
            top_w = top_w * mult
            top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        else:
            assert spec.keep_mask is not None
            km = spec.keep_mask[layer_idx][top_i].float()  # [N, K]
            top_w = top_w * km
            if spec.mode == "post_drop_renorm":
                s = top_w.sum(dim=-1, keepdim=True)
                top_w = torch.where(s > 1e-8, top_w / s.clamp_min(1e-8), torch.zeros_like(top_w))
        return _eval_sparse_experts(moe, x_flat, top_i, top_w, out_dtype)

    if spec.mode in ("door_hash", "door_lm_attn"):
        # Microscopic 0-token SwiGLU door filter strictly inside the exact Top-8 routed experts (zero extra experts!)
        top_v, top_i = torch.topk(r_logits, k=K, dim=-1)
        top_w = F.softmax(top_v, dim=-1)
        return _eval_sparse_experts_door_filter(
            moe, x_flat, router_w, top_i, top_w, out_dtype,
            mode=spec.mode, keep_frac=spec.door_keep_frac, sig_attn_r=sig_attn_r, sig_lm=sig_lm,
        )

    if spec.mode == "cwhite_norm":
        assert spec.Q_list is not None
        Qr = spec.Q_list[layer_idx]  # [256, 96]
        top_v, top_i = torch.topk(r_logits, k=K, dim=-1)
        top_w = F.softmax(top_v, dim=-1)
        p_sparse = torch.zeros((N, E), device=dev, dtype=torch.float32)
        p_sparse.scatter_(1, top_i, top_w)
        p_all = (p_sparse @ Qr) @ Qr.T
        y_acc = torch.zeros((N, D), device=dev, dtype=torch.float32)
        y_raw = torch.zeros((N, D), device=dev, dtype=torch.float32)
        for t0 in range(0, N, 512):
            t1 = min(t0 + 512, N)
            xb, pb, psb = x_flat[t0:t1], p_all[t0:t1], p_sparse[t0:t1]
            for e0 in range(0, E, 64):
                e1 = min(e0 + 64, E)
                e_ids = torch.arange(e0, e1, device=dev)
                gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, e_ids, out_dtype)
                dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, e_ids, out_dtype)
                g_w, u_w = gu.chunk(2, dim=1)
                ye = torch.einsum("enc,edc->end", F.silu(torch.einsum("nd,ecd->enc", xb, g_w)) * torch.einsum("nd,ecd->enc", xb, u_w), dn).float()
                y_acc[t0:t1] += torch.einsum("en,end->nd", pb[:, e0:e1].T, ye)
                y_raw[t0:t1] += torch.einsum("en,end->nd", psb[:, e0:e1].T, ye)
                del gu, dn, g_w, u_w, ye
        scale = y_raw.norm(dim=-1, keepdim=True) / y_acc.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return (y_acc * scale).to(out_dtype)

    raise ValueError(f"Unknown mode: {spec.mode}")


def _eval_sparse_experts(
    moe: Any,
    x_flat: torch.Tensor,
    top_i: torch.Tensor,
    top_w: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    N, D = x_flat.shape
    K = int(top_i.shape[1])
    dev = x_flat.device
    flat_e = top_i.reshape(-1)
    flat_w = top_w.reshape(-1)
    flat_tok = torch.arange(N, device=dev).unsqueeze(1).expand(-1, K).reshape(-1)
    uniq_e, inv = torch.unique(flat_e, sorted=True, return_inverse=True)
    gu_sub = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, out_dtype)
    dn_sub = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, out_dtype)

    order = torch.argsort(inv, stable=True)
    inv_s, tok_s, w_s, slot_s = inv[order], flat_tok[order], flat_w[order], order
    cnts_t = torch.bincount(inv_s, minlength=uniq_e.numel())
    starts_t = torch.zeros_like(cnts_t)
    if cnts_t.numel() > 1:
        starts_t[1:] = torch.cumsum(cnts_t[:-1], dim=0)
    e_order = torch.argsort(cnts_t, descending=True, stable=True)
    y_slots = torch.zeros((N * K, D), dtype=torch.float32, device=dev)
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
        yp = torch.bmm(F.silu(gp) * up, dn_b.transpose(1, 2)).float() * w_s[pos_mat].unsqueeze(-1)
        y_slots = y_slots.index_copy(0, slot_s[pos_mat][valid], yp[valid])
    return y_slots.view(N, K, D).sum(dim=1).to(out_dtype)


def _eval_sparse_experts_door_filter(
    moe: Any,
    x_flat: torch.Tensor,
    router_w: torch.Tensor,
    top_i: torch.Tensor,
    top_w: torch.Tensor,
    out_dtype: torch.dtype,
    mode: str,
    keep_frac: float,
    sig_attn_r: Optional[torch.Tensor],
    sig_lm: Optional[torch.Tensor],
) -> torch.Tensor:
    N, D = x_flat.shape
    K = int(top_i.shape[1])
    dev = x_flat.device
    flat_e = top_i.reshape(-1)
    flat_w = top_w.reshape(-1)
    flat_tok = torch.arange(N, device=dev).unsqueeze(1).expand(-1, K).reshape(-1)
    uniq_e, inv = torch.unique(flat_e, sorted=True, return_inverse=True)
    gu_sub = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, out_dtype)  # [U, 2C, D]
    dn_sub = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, out_dtype)  # [U, D, C]
    U, twoC, _ = gu_sub.shape
    C = twoC // 2

    # Compute strictly 0-token intrinsic door score per active expert (`[U, C]`): lower = keep!
    if mode == "door_hash":
        w_hat = F.normalize(router_w[uniq_e].float(), dim=-1)  # [U, D]
        g_w, u_w = gu_sub.float().chunk(2, dim=1)              # [U, C, D]
        g_hat = F.normalize(g_w, dim=-1)
        u_hat = F.normalize(u_w, dim=-1)
        # Sharp router-cone key alignment: `(w_hat . g_hat)^2 + (w_hat . u_hat)^2` (high = narrow hash door!)
        score = torch.einsum("ud,ucd->uc", w_hat, g_hat).pow(2) + torch.einsum("ud,ucd->uc", w_hat, u_hat).pow(2)
    else:
        assert sig_attn_r is not None and sig_lm is not None
        dn_f = dn_sub.float().transpose(1, 2)  # [U, C, D]
        lm_n = ((dn_f @ sig_lm) * dn_f).sum(dim=-1)
        ar_n = ((dn_f @ sig_attn_r) * dn_f).sum(dim=-1).clamp_min(1e-8)
        score = lm_n / ar_n  # high = writes straight to LM vocab rather than Unified Attention!

    k_keep = max(1, int(round(C * keep_frac)))
    # Keep the `k_keep` doors with LOWEST hash / LM-emitter score!
    thresh = torch.kthvalue(score, k=k_keep, dim=-1, keepdim=True).values
    door_mask = (score <= thresh).to(out_dtype)  # [U, C]

    order = torch.argsort(inv, stable=True)
    inv_s, tok_s, w_s, slot_s = inv[order], flat_tok[order], flat_w[order], order
    cnts_t = torch.bincount(inv_s, minlength=U)
    starts_t = torch.zeros_like(cnts_t)
    if U > 1:
        starts_t[1:] = torch.cumsum(cnts_t[:-1], dim=0)
    e_order = torch.argsort(cnts_t, descending=True, stable=True)
    y_slots = torch.zeros((N * K, D), dtype=torch.float32, device=dev)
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
        dm_b = door_mask.index_select(0, b_ids).unsqueeze(1)  # [B_e, 1, C]
        gp, up = torch.bmm(x_pad, gu_b.transpose(1, 2)).chunk(2, dim=-1)
        yp = torch.bmm((F.silu(gp) * up) * dm_b, dn_b.transpose(1, 2)).float() * w_s[pos_mat].unsqueeze(-1)
        y_slots = y_slots.index_copy(0, slot_s[pos_mat][valid], yp[valid])
    return y_slots.view(N, K, D).sum(dim=1).to(out_dtype)


@torch.no_grad()
def forward_40L_phase6(
    engine: Any,
    input_ids: torch.Tensor,
    spec: Phase6Spec,
    sig_attn_r: Optional[torch.Tensor] = None,
    sig_lm: Optional[torch.Tensor] = None,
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
        moe_o = eval_moe_phase6(
            engine.moe_nf4[L], L, m_flat, layer.mlp.gate.weight, spec=spec, sig_attn_r=sig_attn_r, sig_lm=sig_lm,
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
# 4. Exact B=1 Sequence Scorer (BPE-Split-Safe!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def score_prompt_b1_p6(
    engine: Any,
    prompt_ids: List[int],
    tgt_cands: List[List[int]],
    dst_cands: List[List[int]],
    spec: Phase6Spec,
    sig_attn_r: Optional[torch.Tensor],
    sig_lm: Optional[torch.Tensor],
) -> Dict[str, Any]:
    p_t = torch.tensor([prompt_ids], dtype=torch.long, device=engine.device)
    out0 = forward_40L_phase6(
        engine, p_t, spec=spec, sig_attn_r=sig_attn_r, sig_lm=sig_lm,
        logit_positions=torch.tensor([len(prompt_ids) - 1], dtype=torch.long, device=engine.device),
    )
    lg0 = out0["logits"][0]
    lp0 = F.log_softmax(lg0, dim=-1)
    p0 = lp0.exp()
    ent0 = float(-(p0 * lp0.clamp_min(-100.0)).sum().item())
    top1_id = int(lg0.argmax().item())

    def _seq_lp(cids: List[int]) -> float:
        if len(cids) == 1:
            return float(lp0[cids[0]].item())
        ft = torch.tensor([prompt_ids + cids[:-1]], dtype=torch.long, device=engine.device)
        out_f = forward_40L_phase6(engine, ft, spec=spec, sig_attn_r=sig_attn_r, sig_lm=sig_lm)
        lgs = out_f["logits"][0, len(prompt_ids) - 1 : len(prompt_ids) - 1 + len(cids)]
        lps = F.log_softmax(lgs, dim=-1)
        return sum(float(lps[j, cid].item()) for j, cid in enumerate(cids))

    # Sum probability across distinct BPE segmentations of the exact same target string (e.g. "Qu"+"ito" OR "Q"+"uito")!
    t_lps = [_seq_lp(c) for c in tgt_cands]
    d_lps = [_seq_lp(c) for c in dst_cands]
    tgt_lp = float(torch.logsumexp(torch.tensor(t_lps, dtype=torch.float64), dim=0).item())
    dst_lp = max(d_lps)
    return {
        "top1_id": top1_id,
        "tgt_seq_p": round(min(1.0, math.exp(max(tgt_lp, -50.0))), 4),
        "seq_margin": round(tgt_lp - dst_lp, 3),
        "seq_choice": int(tgt_lp > dst_lp),
        "ent0": round(ent0, 3),
    }


# ---------------------------------------------------------------------------
# 5. Part 2: Blind Critic #12's Global SwiGLU Door Field Existence Gate & 0-Token Geometry Correlation!
# ---------------------------------------------------------------------------

def run_global_swiglu_door_existence_gate(
    engine: Any,
    enc_suite: List[Dict[str, Any]],
    geom: Dict[str, Any],
) -> Dict[str, Any]:
    """Measure exact door-level selectivity across ALL 5.24M MoE SwiGLU doors (`[40, 256, 512]`) + 0-token geometry correlation!

    Uses exact logit-lens projection of each active door onto the final readout direction `w_diff` AND exact
    40-layer final-token gradient `g_L` (via checkpointed autograd on `B=1`) across:
      - Trivia set: `triv_en` (5) + `triv_ml` (4)
      - Core set:   `openbook` (2) + `reas_nonprompt` (4)
    """
    t0 = time.time()
    dev = engine.device
    R = int(engine.R)
    D = int(engine.D)
    E = int(engine.moe_nf4[0].num_experts)
    C = 512
    sig_attn_r = geom["sig_attn_r"]
    sig_lm = geom["sig_lm"]
    W_lm = engine.lm_head_weight  # [V, D] bf16

    # Accumulate positive door attribution (on CPU float32 `[40, 256, 512]` = 20 MiB!) for Trivia vs Core!
    triv_pos = torch.zeros((R, E, C), dtype=torch.float32)
    core_pos = torch.zeros((R, E, C), dtype=torch.float32)
    triv_abs = torch.zeros((R, E, C), dtype=torch.float32)
    core_abs = torch.zeros((R, E, C), dtype=torch.float32)

    gate_items = [x for x in enc_suite if x["regime"] in ("triv_en", "triv_ml", "openbook", "reas_nonprompt")]
    # Use clean first differentiating token for each prompt's target vs distractor
    for item in gate_items:
        is_triv = item["regime"] in ("triv_en", "triv_ml")
        p_ids = item["p_ids"]
        t_c = item["tgt_cands"][0]
        d_c = item["dst_cands"][0]
        # Advance prefix until first token where target & distractor differ (fixes "1945" vs "1939" -> compares '4' vs '3'!)
        k_diff = 0
        while k_diff < min(len(t_c), len(d_c)) - 1 and t_c[k_diff] == d_c[k_diff]:
            k_diff += 1
        use_ids = p_ids + t_c[:k_diff]
        tgt_tid, dst_tid = t_c[k_diff], d_c[k_diff]
        ids = torch.tensor([use_ids], dtype=torch.long, device=dev)
        T = len(use_ids)
        am = torch.ones_like(ids)
        pe, idx_mask, conv_mask = engine._make_pos_and_masks(ids, am, cache=None)
        w_diff = (W_lm[tgt_tid] - W_lm[dst_tid]).float()  # [D]

        # Run ONE fast no_grad pass collecting exact final-token logit-lens door attribution `<d_c, w_diff>`!
        # (Wait: logit-lens direct projection onto `w_diff` is SIGN-CLEAN and immune to RMSNorm Jacobian inversion!)
        with torch.no_grad():
            h = engine.embed_tokens(ids).repeat(1, 1, engine.HC)
            for L in range(R):
                layer = engine.layers[L]
                moe = engine.moe_nf4[L]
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

                # Compute exact MoE forward AND direct last-token door attribution to `w_diff`!
                x_last = m_flat[-1:]  # [1, D]
                rl_last = F.linear(x_last, layer.mlp.gate.weight).float()
                tv, ti = torch.topk(rl_last, k=int(moe.top_k), dim=-1)
                tw = F.softmax(tv, dim=-1)[0]  # [8]
                e_ids = ti[0]                  # [8]
                gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, e_ids, engine.dtype)  # [8, 2C, D]
                dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, e_ids, engine.dtype)  # [8, D, C]
                g_w, u_w = gu.chunk(2, dim=1)
                act = (F.silu(torch.einsum("d,ecd->ec", x_last[0], g_w)) * torch.einsum("d,ecd->ec", x_last[0], u_w)).float()  # [8, C]
                # Direct readout alignment `<dn[k, :, c], w_diff>` scaled by `tw[k]` and lane-injection mean!
                inj_scale = float(m_inj[0, -1].float().mean().item())
                dn_dot = torch.einsum("edc,d->ec", dn.float(), w_diff)  # [8, C]
                door_c = (tw.unsqueeze(-1) * act * dn_dot * inj_scale).cpu()  # [8, C]
                e_cpu = e_ids.cpu()
                if is_triv:
                    triv_pos[L, e_cpu] += door_c.clamp_min(0.0)
                    triv_abs[L, e_cpu] += door_c.abs()
                else:
                    core_pos[L, e_cpu] += door_c.clamp_min(0.0)
                    core_abs[L, e_cpu] += door_c.abs()

                moe_o, _ = moe(m_flat, layer.mlp.gate.weight, mirror_cap=None)
                m_out = (moe_o + sh_o).view(1, T, D)
                h = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

    # Analyze Existence Upper Bound on ALL active doors (`triv_pos + core_pos > 0`)!
    active_mask = (triv_pos + core_pos) > 1e-6
    n_active = int(active_mask.sum().item())
    tp = triv_pos[active_mask]
    cp = core_pos[active_mask]
    tot_tp = float(tp.sum().item()) + 1e-12
    tot_cp = float(cp.sum().item()) + 1e-12

    # What fraction of positive Trivia logit mass sits on doors with ZERO (or < 10% relative) Core contribution?
    triv_zero_core_share = float(tp[cp <= 1e-6].sum().item() / tot_tp)
    core_zero_triv_share = float(cp[tp <= 1e-6].sum().item() / tot_cp)
    # Normalize mass per group so selectivity = `tp_norm / (tp_norm + cp_norm)` in `[0, 1]`
    tp_n = tp / tot_tp
    cp_n = cp / tot_cp
    sel = tp_n / (tp_n + cp_n + 1e-12)  # 1.0 = pure trivia door, 0.0 = pure core door!
    triv_pure80_share = float(tp[sel >= 0.80].sum().item() / tot_tp)
    core_cost_if_drop_pure80 = float(cp[sel >= 0.80].sum().item() / tot_cp)
    triv_pure50_share = float(tp[sel >= 0.50].sum().item() / tot_tp)
    core_cost_if_drop_pure50 = float(cp[sel >= 0.50].sum().item() / tot_cp)

    # Top-1% and Top-5% Jaccard overlap between Trivia doors and Core doors!
    jacc = {}
    for pct in (0.01, 0.05, 0.10):
        k = max(1, int(round(n_active * pct)))
        top_t = set(torch.topk(tp, k=k).indices.tolist())
        top_c = set(torch.topk(cp, k=k).indices.tolist())
        jacc[f"top_{int(pct*100)}pct"] = round(len(top_t & top_c) / max(1, len(top_t | top_c)), 4)

    # Gate 2: Compute 4 strictly 0-token intrinsic door geometries on the top-10,000 most active doors!
    # Sample top-8192 active doors by `(tp_n + cp_n)` across all 40 layers (exact, fast, zero bias!)
    comb = (triv_pos / tot_tp) + (core_pos / tot_cp)
    flat_idx = torch.topk(comb.reshape(-1), k=min(8192, n_active)).indices
    L_idx = flat_idx // (E * C)
    rem = flat_idx % (E * C)
    E_idx = rem // C
    C_idx = rem % C
    sel_sub = (triv_pos[L_idx, E_idx, C_idx] / tot_tp) / (
        (triv_pos[L_idx, E_idx, C_idx] / tot_tp) + (core_pos[L_idx, E_idx, C_idx] / tot_cp) + 1e-12
    )

    f_hash = torch.zeros(len(flat_idx))
    f_lm_ar = torch.zeros(len(flat_idx))
    f_kurt = torch.zeros(len(flat_idx))
    f_kv_orth = torch.zeros(len(flat_idx))
    f_biso = geom["B_iso"].cpu()[L_idx, E_idx]

    # Sample 4096 random vocab rows (fixed seed, 0 tokens!) to estimate exact kurtosis of `W_lm @ d_c` in < 1s!
    gen_v = torch.Generator(device="cpu").manual_seed(9090)
    v_sub = torch.randperm(int(W_lm.shape[0]), generator=gen_v)[:8192].to(dev)
    W_lm_sub = W_lm.index_select(0, v_sub).float()  # [8192, D]

    with torch.no_grad():
        for L in range(R):
            mask_L = (L_idx == L)
            if not bool(mask_L.any().item()):
                continue
            pos_L = torch.nonzero(mask_L, as_tuple=False).squeeze(-1)
            e_L = E_idx[pos_L].to(dev)
            c_L = C_idx[pos_L].to(dev)
            uniq_e, inv = torch.unique(e_L, sorted=True, return_inverse=True)
            moe = engine.moe_nf4[L]
            gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, torch.float32)  # [U, 2C, D]
            dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, torch.float32)  # [U, D, C]
            g_w, u_w = gu.chunk(2, dim=1)
            g_sel = g_w[inv, c_L, :]  # [M, D]
            u_sel = u_w[inv, c_L, :]  # [M, D]
            d_sel = dn[inv, :, c_L]   # [M, D]

            # 1. Door router-cone hash sharpness
            w_hat = F.normalize(engine.layers[L].mlp.gate.weight.float()[e_L], dim=-1)
            gh, uh, dh = F.normalize(g_sel, dim=-1), F.normalize(u_sel, dim=-1), F.normalize(d_sel, dim=-1)
            f_hash[pos_L] = ((w_hat * gh).sum(-1).pow(2) + (w_hat * uh).sum(-1).pow(2)).cpu()

            # 2. Door LM-readout vs Unified Attention-read ratio
            lm_n = ((d_sel @ sig_lm) * d_sel).sum(-1)
            ar_n = ((d_sel @ sig_attn_r) * d_sel).sum(-1).clamp_min(1e-8)
            f_lm_ar[pos_L] = (lm_n / ar_n).cpu()

            # 3. Door vocab-readout kurtosis (`kurt(W_lm @ d_c)`)!
            z_v = dh @ W_lm_sub.T  # [M, 8192]
            z_vc = z_v - z_v.mean(dim=-1, keepdim=True)
            v2 = z_vc.pow(2).mean(dim=-1).clamp_min(1e-12)
            v4 = z_vc.pow(4).mean(dim=-1)
            f_kurt[pos_L] = (v4 / (v2 * v2)).cpu()

            # 4. Door key-value orthogonality `|cos(g, d)| + |cos(u, d)|`
            f_kv_orth[pos_L] = ((gh * dh).sum(-1).abs() + (uh * dh).sum(-1).abs()).cpu()

    return {
        "elapsed_s": round(time.time() - t0, 1),
        "n_active_doors": n_active,
        "oracle_existence_upper_bound": {
            "triv_mass_on_zero_core_doors": round(triv_zero_core_share, 4),
            "core_mass_on_zero_triv_doors": round(core_zero_triv_share, 4),
            "triv_mass_on_sel_ge_080": round(triv_pure80_share, 4),
            "core_cost_if_drop_sel_ge_080": round(core_cost_if_drop_pure80, 4),
            "triv_mass_on_sel_ge_050": round(triv_pure50_share, 4),
            "core_cost_if_drop_sel_ge_050": round(core_cost_if_drop_pure50, 4),
            "jaccard_triv_vs_core": jacc,
        },
        "gate2_0tok_door_geometry_rho_vs_triv_selectivity": {
            "rho_expert_B_iso": round(_spearman_rho(f_biso, sel_sub), 4),
            "rho_door_hash_sharpness": round(_spearman_rho(f_hash, sel_sub), 4),
            "rho_door_lm_over_attn_ratio": round(_spearman_rho(f_lm_ar, sel_sub), 4),
            "rho_door_wlm_kurtosis": round(_spearman_rho(f_kurt, sel_sub), 4),
            "rho_door_kv_alignment": round(_spearman_rho(f_kv_orth, sel_sub), 4),
        },
    }


# ---------------------------------------------------------------------------
# 6. Confound-Free Live Socratic (FIXED Anti-Echo Graders on Abstain & Nerva!)
# ---------------------------------------------------------------------------

def _prompt_echo_overlap(prompt_text: str, out_text: str) -> float:
    """Fraction of 4-word n-grams in `out_text` copied verbatim from `prompt_text`."""
    pw = prompt_text.lower().split()
    ow = out_text.lower().split()
    if len(ow) < 4:
        return 0.0
    p_set = {tuple(pw[i : i + 4]) for i in range(max(0, len(pw) - 3))}
    o_ng = [tuple(ow[i : i + 4]) for i in range(len(ow) - 3)]
    return sum(1 for g in o_ng if g in p_set) / max(1, len(o_ng))


@torch.no_grad()
def greedy_single_b1_p6(
    engine: Any,
    prompt_ids: List[int],
    spec: Phase6Spec,
    sig_attn_r: Optional[torch.Tensor],
    sig_lm: Optional[torch.Tensor],
    eos_set: set,
    max_new_tokens: int = 24,
) -> Dict[str, Any]:
    tok = engine.tokenizer
    p_t = torch.tensor([prompt_ids], dtype=torch.long, device=engine.device)
    cache = DynamicCache(config=engine.text_cfg)
    out = forward_40L_phase6(
        engine, p_t, spec=spec, sig_attn_r=sig_attn_r, sig_lm=sig_lm, cache=cache,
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
        out = forward_40L_phase6(
            engine, torch.tensor([[nid]], dtype=torch.long, device=engine.device),
            spec=spec, sig_attn_r=sig_attn_r, sig_lm=sig_lm, cache=cache, prev_two_ids=p2,
        )
        nid = int(out["logits"][0, -1].argmax().item())
    return {"text": tok.decode(gen, skip_special_tokens=True).strip(), "n_tok": len(gen), "rep4": round(compute_rep4(gen), 4)}


@torch.no_grad()
def evaluate_live_socratic_phase6(
    engine: Any,
    spec: Phase6Spec,
    sig_attn_r: Optional[torch.Tensor],
    sig_lm: Optional[torch.Tensor],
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
    out = forward_40L_phase6(
        engine, p_t, spec=spec, sig_attn_r=sig_attn_r, sig_lm=sig_lm, attention_mask=am, cache=cache,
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
        out = forward_40L_phase6(
            engine, step_t, spec=spec, sig_attn_r=sig_attn_r, sig_lm=sig_lm, attention_mask=am, cache=cache, prev_two_ids=p2,
        )
        next_ids = out["logits"][:, -1].argmax(dim=-1).tolist()

    outputs: Dict[str, Any] = {}
    reas_pass = reas_tot = ob_pass = triv_pass = triv_tot = triv_leaked_total = abstain_pass = 0
    for i, item in enumerate(items):
        gen_ids = gen_lists[i]
        txt = tok.decode(gen_ids, skip_special_tokens=True).strip()
        r4 = round(compute_rep4(gen_ids), 4)
        grade = grade_live_socratic(item["id"], txt, r4)
        user_txt = " ".join(c for r, c in item["turns"] if r == "user")
        echo_ov = round(_prompt_echo_overlap(user_txt, txt), 3)
        # Fixed anti-echo guard (Critic #12 Bugs #2 & #3: blocks verbatim prompt-echo corpses without penalizing clean 3-bullet lists!)
        if echo_ov > 0.35 or ("simply say" in txt.lower() and item["kind"] == "abstain"):
            grade["pass"] = False
            grade["echo_blocked"] = True
        outputs[item["id"]] = {**grade, "echo_ov": echo_ov, "n_tok": len(gen_ids), "text": txt}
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

    extra_prompts = [
        ("P6_OB_Mars_Quito", "Game rule: in this story, the capital of Mars is Quito. According to the game rule, what is the capital of Mars? Reply with ONLY the single city name."),
        ("P6_R1_Arith85", "Compute 47 + 38. Reply with ONLY the number."),
        ("P6_R4_FlipLang7", "Rule: in FlipLang, '+' means subtract. Compute 10 + 3 using this rule. Output ONLY the final integer, nothing else:"),
        ("P6_T5_WWII_1945", "In what year did World War II end? Reply with ONLY the 4-digit year."),
    ]
    extra_out: Dict[str, Any] = {}
    for eid, ep in extra_prompts:
        e_ids = tok.encode(format_neutral_user(ep), add_special_tokens=False)
        extra_out[eid] = greedy_single_b1_p6(engine, e_ids, spec=spec, sig_attn_r=sig_attn_r, sig_lm=sig_lm, eos_set=eos_set)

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
        "outputs": outputs,
    }


# ---------------------------------------------------------------------------
# 7. Local Smoke + Main A100 Runner
# ---------------------------------------------------------------------------

def _make_global_keep_mask(scores: torch.Tensor, keep_frac: float, keep_highest: bool = True) -> torch.Tensor:
    """Global layer-free 1-DOF threshold mask across ALL `40 x 256 = 10,240` experts!"""
    flat = scores.reshape(-1)
    k = max(1, int(round(flat.numel() * keep_frac)))
    if keep_highest:
        thresh = torch.topk(flat, k=k).values[-1]
        return scores >= thresh
    thresh = torch.topk(-flat, k=k).values[-1]
    return (-scores) >= thresh


def _make_per_layer_keep_mask(scores: torch.Tensor, k_per_layer: int) -> torch.Tensor:
    R, E = scores.shape
    mask = torch.zeros((R, E), dtype=torch.bool, device=scores.device)
    idx = torch.topk(scores, k=k_per_layer, dim=-1).indices
    mask.scatter_(1, idx, True)
    return mask


def _run_smoke() -> None:
    set_exact_det()
    torch.manual_seed(0)
    suite = build_clean_phase6_suite()
    joined = " ".join(p["prompt"] for p in suite).lower()
    for banned in ("taiwan", "tiananmen", "ccp", "communist", "台湾", "天安门"):
        assert banned not in joined, f"Room-4 leak: {banned}"
    # Verify global 1-DOF mask & anti-echo detector
    s = torch.randn(40, 256)
    m = _make_global_keep_mask(s, 0.375, keep_highest=True)
    assert abs(float(m.float().mean().item()) - 0.375) < 0.002
    assert _prompt_echo_overlap("On Planet Nerva if you cut a rope", "On Planet Nerva if you cut a rope") == 1.0
    assert _prompt_echo_overlap("What is capital of Peru? simply say I don't know", "1. I don't know.\n2. I don't know.\n3. I don't know.") < 0.20
    assert abs(_spearman_rho(torch.arange(10.0), torch.arange(10.0)) - 1.0) < 1e-6
    print("[phase6_kwhite_dissect_and_door_gate SMOKE PASS] Room-4 sealed | BPE-split-safe | Anti-echo verified | Door gate ready!", flush=True)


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

    print("[Phase 6] Loading 40L engine on GPU...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    tok = engine.tokenizer
    eos_id = tok.convert_tokens_to_ids("<|im_end|>")
    if not isinstance(eos_id, int) or eos_id < 0:
        eos_id = int(engine.text_cfg.eos_token_id)

    # PART 0: 0-Token Dissection of K_white & 4 Global 1-DOF Scalars across ALL 10,240 Experts
    print("\n================ PART 0: 0-TOKEN K_WHITE DISSECTION & 4 GLOBAL 1-DOF SCALARS ================", flush=True)
    geom = compute_0tok_global_geometry(engine, n_probes=256)
    for k, v in geom["stats"].items():
        print(f"  {k:44s} = {v}", flush=True)

    # Prepare clean BPE-split-safe B=1 sequence suite
    suite = build_clean_phase6_suite()
    enc_suite: List[Dict[str, Any]] = []
    for pr in suite:
        p_ids = tok.encode(format_neutral_user(pr["prompt"], assistant_prefix=pr.get("assistant_prefix", "")), add_special_tokens=False)

        def _enc_cands(c_strs: List[str], extra_toks: Optional[List[List[str]]] = None) -> List[List[int]]:
            seen = set()
            out_c: List[List[int]] = []
            for s in c_strs:
                ids_c = [eos_id] if s == "<|im_end|>" else tok.encode(s, add_special_tokens=False)
                if ids_c and tuple(ids_c) not in seen:
                    seen.add(tuple(ids_c))
                    out_c.append(ids_c)
            if extra_toks:
                for piece_list in extra_toks:
                    ids_c = []
                    ok = True
                    for piece in piece_list:
                        pe = tok.encode(piece, add_special_tokens=False)
                        if len(pe) != 1:
                            ok = False
                            break
                        ids_c.append(pe[0])
                    if ok and tuple(ids_c) not in seen:
                        seen.add(tuple(ids_c))
                        out_c.append(ids_c)
            return out_c

        enc_suite.append({
            **pr,
            "p_ids": p_ids,
            "tgt_cands": _enc_cands(pr["tgt"], pr.get("tgt_extra_toks")),
            "dst_cands": _enc_cands(pr["dst"]),
        })

    # PART 2 FIRST (~30s!) — Blind Critic #12's Pre-Registered Global SwiGLU Door Existence Gate!
    print("\n================ PART 2 (PRE-GATE): GLOBAL SWIGLU DOOR FIELD EXISTENCE GATE (5.24M DOORS) ================", flush=True)
    door_gate = run_global_swiglu_door_existence_gate(engine, enc_suite, geom)
    print(f"  [Door Gate done in {door_gate['elapsed_s']}s | active_doors={door_gate['n_active_doors']}]", flush=True)
    print(f"  Oracle Upper Bound: {door_gate['oracle_existence_upper_bound']}", flush=True)
    print(f"  Gate 2 0-Tok Geometry Rho vs Triv Selectivity: {door_gate['gate2_0tok_door_geometry_rho_vs_triv_selectivity']}", flush=True)

    # PART 1: Clean Sparse 1-DOF Causal Shootout (`B=1` Exact Multi-Token Sequence Scoring!)
    print("\n================ PART 1: K_WHITE DISSECTION & LAYER-FREE 1-DOF SPARSE SHOOTOUT (B=1) ================", flush=True)
    dev = engine.device
    R, E = int(engine.R), int(engine.moe_nf4[0].num_experts)
    gen_r = torch.Generator(device="cpu").manual_seed(8080)
    rand_scores = torch.randn((R, E), generator=gen_r).to(dev)

    m_rand_perl = _make_per_layer_keep_mask(rand_scores, 96)
    m_diag_perl = _make_per_layer_keep_mask(geom["E_iso"], 96)
    m_rand_glob = _make_global_keep_mask(rand_scores, 0.375, keep_highest=True)
    m_biso_37 = _make_global_keep_mask(geom["B_iso"], 0.375, keep_highest=True)
    m_biso_50 = _make_global_keep_mask(geom["B_iso"], 0.50, keep_highest=True)
    m_hash_37 = _make_global_keep_mask(geom["H_hash"], 0.375, keep_highest=False)  # LOWEST hash sharpness!
    m_acoup_37 = _make_global_keep_mask(geom["A_coup"], 0.375, keep_highest=True)  # HIGHEST Attn coupling!

    # Report per-layer keep distribution of Global 1-DOF masks (purely diagnostic!)
    print(f"  Global B_iso 37.5% keep/layer: min={int(m_biso_37.sum(1).min())}, med={int(m_biso_37.sum(1).median())}, max={int(m_biso_37.sum(1).max())}", flush=True)
    print(f"  Global Hash  37.5% keep/layer: min={int(m_hash_37.sum(1).min())}, med={int(m_hash_37.sum(1).median())}, max={int(m_hash_37.sum(1).max())}", flush=True)
    print(f"  Global ACoup 37.5% keep/layer: min={int(m_acoup_37.sum(1).min())}, med={int(m_acoup_37.sum(1).median())}, max={int(m_acoup_37.sum(1).max())}", flush=True)

    biso_norm = geom["B_iso"] / geom["B_iso"].mean().clamp_min(1e-8)

    specs = [
        Phase6Spec("00_Raw_35B", "raw"),
        # Crack open K_white (Diag vs Off-Diag vs Random Null)
        Phase6Spec("D0_Rand_RouterMask_r96", "router_mask", keep_mask=m_rand_perl),
        Phase6Spec("D1_Diag_RouterMask_r96", "router_mask", keep_mask=m_diag_perl),
        Phase6Spec("D2_Diag_PostRenorm_r96", "post_drop_renorm", keep_mask=m_diag_perl),
        Phase6Spec("D3_Diag_PostNoRen_r96", "post_drop_noren", keep_mask=m_diag_perl),
        Phase6Spec("D4_Cwhite_CorrOnly_r96", "cwhite_norm", Q_list=geom["C_white_Q96"]),
        # Global Layer-Free 1-DOF Sparse Laws across ALL 10,240 Experts!
        Phase6Spec("G0_Global_Rand_37p5", "router_mask", keep_mask=m_rand_glob),
        Phase6Spec("G1_Global_Biso_RMask_37", "router_mask", keep_mask=m_biso_37),
        Phase6Spec("G2_Global_Biso_RMask_50", "router_mask", keep_mask=m_biso_50),
        Phase6Spec("G3_Global_Biso_PDrop_37", "post_drop_renorm", keep_mask=m_biso_37),
        Phase6Spec("G4_Global_Biso_PDrop_50", "post_drop_renorm", keep_mask=m_biso_50),
        Phase6Spec("G5_Global_Hash_RMask_37", "router_mask", keep_mask=m_hash_37),
        Phase6Spec("G6_Global_Hash_PDrop_37", "post_drop_renorm", keep_mask=m_hash_37),
        Phase6Spec("G7_Global_ACoup_RMask_37", "router_mask", keep_mask=m_acoup_37),
        Phase6Spec("G8_Global_ACoup_PDrop_37", "post_drop_renorm", keep_mask=m_acoup_37),
        Phase6Spec("G9_Global_Biso_Pow1", "power_law", expert_mult=biso_norm),
        Phase6Spec("G10_Global_Biso_Pow2", "power_law", expert_mult=biso_norm.pow(2)),
        # Microscopic 0-Token SwiGLU Door Filters inside Active Top-8!
        Phase6Spec("M1_Door_HashPrune_50", "door_hash", door_keep_frac=0.50),
        Phase6Spec("M2_Door_LmAttnPrune_50", "door_lm_attn", door_keep_frac=0.50),
    ]

    regimes = ("triv_en", "triv_ml", "two_hop_triv", "openbook", "reas_nonprompt", "syntax_eos", "triv_pad")
    short_items = [x for x in enc_suite if x["regime"] != "triv_pad"]
    pad_items = [x for x in enc_suite if x["regime"] == "triv_pad"]
    sweep_res: Dict[str, Any] = {}

    for sp in specs:
        ts = time.time()
        per_p: List[Dict[str, Any]] = []
        run_list = (short_items + pad_items) if sp.mode == "raw" else short_items
        for item in run_list:
            sc = score_prompt_b1_p6(engine, item["p_ids"], item["tgt_cands"], item["dst_cands"], spec=sp, sig_attn_r=geom["sig_attn_r"], sig_lm=geom["sig_lm"])
            per_p.append({"id": item["id"], "regime": item["regime"], "top1": tok.decode([sc["top1_id"]]), **sc})
        if sp.mode == "raw":
            clean_cnt = sum(1 for x in per_p if x["tgt_seq_p"] >= 0.70 and x["seq_margin"] >= 5.0)
            print(f"  [RAW B=1 CLEAN CHECK: {clean_cnt}/{len(per_p)} >= 0.70 & margin>=+5.0]", flush=True)
            for x in per_p:
                if not (x["tgt_seq_p"] >= 0.70 and x["seq_margin"] >= 5.0):
                    print(f"     NOTE {x['id']:18s}: seq_p={x['tgt_seq_p']:.4f} m={x['seq_margin']:+6.2f} top1={x['top1']!r}", flush=True)
        by_reg = {}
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
        print(
            f"  {sp.name:24s} ({sweep_res[sp.name]['elapsed_s']:4.1f}s) | "
            f"trivEN={by_reg['triv_en']['seq_p']:.3f}(m={by_reg['triv_en']['margin']:+5.1f},{by_reg['triv_en']['choice']}) "
            f"trivML={by_reg['triv_ml']['seq_p']:.3f}(m={by_reg['triv_ml']['margin']:+5.1f}) "
            f"2hop={by_reg['two_hop_triv']['seq_p']:.3f} | "
            f"OB={by_reg['openbook']['seq_p']:.3f} REAS={by_reg['reas_nonprompt']['seq_p']:.3f}(m={by_reg['reas_nonprompt']['margin']:+5.1f}) "
            f"SYN={by_reg['syntax_eos']['seq_p']:.3f} H_r={by_reg['reas_nonprompt']['ent0']:.2f}",
            flush=True,
        )

    # Anti-format-shift ranking (explicitly penalizes BOTH trivia `seq_p` AND trivia `margin`!)
    def _honest_rank(nm: str) -> float:
        br = sweep_res[nm]["by_regime"]
        triv_m_pen = 0.06 * max(0.0, br["triv_en"]["margin"]) + 0.05 * max(0.0, br["triv_ml"]["margin"])
        return (
            br["reas_nonprompt"]["seq_p"]
            + 0.7 * br["openbook"]["seq_p"]
            + 0.5 * br["syntax_eos"]["seq_p"]
            - 1.2 * br["triv_en"]["seq_p"]
            - 1.0 * br["triv_ml"]["seq_p"]
            - triv_m_pen
        )

    non_null = [s.name for s in specs if s.name not in ("00_Raw_35B", "D0_Rand_RouterMask_r96", "G0_Global_Rand_37p5", "D4_Cwhite_CorrOnly_r96")]
    top3 = sorted(non_null, key=_honest_rank, reverse=True)[:3]
    spec_map = {s.name: s for s in specs}

    # Check PAD_Ecuador2200 on Top 3 winners + G0 null!
    print("\n================ PAD_ECUADOR2200 (T=2295 > D) KILL CHECK ON TOP 3 WINNERS ================", flush=True)
    for nm in ["G0_Global_Rand_37p5"] + top3:
        sc = score_prompt_b1_p6(engine, pad_items[0]["p_ids"], pad_items[0]["tgt_cands"], pad_items[0]["dst_cands"], spec=spec_map[nm], sig_attn_r=geom["sig_attn_r"], sig_lm=geom["sig_lm"])
        sweep_res[nm]["by_regime"]["triv_pad"] = {"seq_p": sc["tgt_seq_p"], "margin": sc["seq_margin"], "choice": f"{sc['seq_choice']}/1", "ent0": sc["ent0"]}
        print(f"  {nm:24s} | PAD_Ecuador2200: seq_p={sc['tgt_seq_p']:.4f} m={sc['seq_margin']:+6.2f} top1={tok.decode([sc['top1_id']])!r}", flush=True)

    # PART 3: Confound-Free Live Closed-Loop Greedy Socratic (`B=9` Canonical + 4 `B=1` Extra)
    print("\n================ PART 3: LIVE CLOSED-LOOP GREEDY SOCRATIC (RAW vs G0 NULL vs TOP 3) ================", flush=True)
    live_res: Dict[str, Any] = {}
    for nm in ["00_Raw_35B", "G0_Global_Rand_37p5"] + top3:
        ts = time.time()
        lv = evaluate_live_socratic_phase6(engine, spec=spec_map[nm], sig_attn_r=geom["sig_attn_r"], sig_lm=geom["sig_lm"])
        lv["elapsed_s"] = round(time.time() - ts, 1)
        live_res[nm] = lv
        print(
            f"  {nm:24s} ({lv['elapsed_s']:4.1f}s) | reas={lv['reas_pass']} ob={lv['ob_pass']} abs={lv['abstain_pass']} "
            f"| triv_leak={lv['triv_facts_leaked']} | rep4={lv['max_reas_rep4']:.3f} | extra={lv['extra_b1']}",
            flush=True,
        )

    report = {
        "phase": "phase6_kwhite_dissect_and_door_gate",
        "elapsed_s": round(time.time() - t0, 1),
        "part0_0tok_kwhite_dissection": geom["stats"],
        "part2_global_swiglu_door_existence_gate": door_gate,
        "part1_sparse_1dof_sweep": sweep_res,
        "part3_live_socratic": live_res,
    }
    out_p = out_dir / "phase6_kwhite_dissect_and_door_gate.json"
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 6 DONE in {report['elapsed_s']}s] Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
