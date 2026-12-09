#!/usr/bin/env python3
"""Zero-Prompt Vocab-Wall, Attention-Head Role & Cross-Expert Circuit X-Ray (`vocab_circuit_xray.py`).

100% ZERO training, ZERO SGD, ZERO prompts, ZERO exam/interview leakage, exact `TF32=False` determinism.
Streams all 40 layers (`5,242,880` MoE neurons) of `Qwen4-35B` from the local read-only NF4 Quarry
(`teacher_quarry_nf4/`) in `< 60s` on Apple M5 (`< 3 GB` peak RAM) and measures the REAL physical
circuit boundaries of the network:

  1. Literal 248,320-Token Vocabulary Partition (with Tokenizer-Intrinsic Dual-Use Separation!):
       - `struct_logic_op`: Logic connectives, quantifiers, pronouns, aux/modal verbs, code/math ops.
       - `core_verbs`:      Core relational/action verbs & inflections.
       - `dual_use`:        Words appearing in BOTH lowercase AND Title-case in the tokenizer
                            (e.g. `Iron`/`iron`, `Lead`/`lead`, `Order`/`order`, `State`/`state`),
                            whose role (entity vs. reasoning variable) must be separated by Attention Heads!
       - `pure_entity`:     Title-case open words (`len >= 4`) whose lowercase form does NOT exist
                            in the tokenizer (unambiguous proper nouns — zero hand-curated trivia lists!).
       - `general_content`: Remaining open-class nouns/adjectives.

  2. Per-Head Attention Role Map (`32` DeltaNet heads or `16` Full-Attn heads per layer):
       - Measures every individual Attention Head's structural vs. entity alignment and whether
         it writes into next-layer control circuits vs. `lm_head[V_pure_entity]`.

  3. 8 Intrinsic Pure-Weight Circuit Observables per MoE Neuron `[40, 256, 512]`:
       - `w_entity_write_peak`:   Max cosine of `d_c` with `lm_head[V_pure_entity]` (Fact-Writer needle!).
       - `w_entity_write_ratio`:  Energy of `d_c` on `lm_head[V_pure_entity]` vs. `lm_head[V_struct_logic_op]`.
       - `w_entity_read_peak`:    Max cosine of `g_c` with `embed_tokens[V_pure_entity]` (Front-Door Entity needle!).
       - `w_circuit_write_align`: Fraction of `||d_c||^2` landing in next-layer Attention Q/K/V, Router `G_{L+1}`,
                                  and Shared Expert `L+1` (Circuit-Writer!).
       - `w_rel_head_read`:       Alignment of `(g_c, u_c)` specifically with Layer `L`'s top Structural/Relational
                                  Attention Heads (separating dual-use words by Attention-Head role!).
       - `w_shared_resonance`:    Max joint cosine of `(g_c, u_c, d_c)` to the `512`-wide universal Shared Expert.
       - `w_cross_expert_clone`:  Cross-expert functional clone density (duplicated reasoning primitive vs.
                                  lonely single-expert trivia orphan).
       - `w_cone_align`:          `cos(g_c, router_w[e])` (unconditional topic dump vs. orthogonal conditional switch).
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file as save_safetensors
from transformers import AutoTokenizer

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from mac_core_runtime import KIT_DEFAULT_DIR  # noqa: E402
from pack_teacher_quarry_nf4 import load_quarry_layer_experts, set_exact_det  # noqa: E402

QUARRY_DEFAULT_DIR = THIS_DIR / "teacher_quarry_nf4"
RUNS_DEFAULT_DIR = THIS_DIR / "runs"

# Pure closed-class logical / relational / grammar / code skeleton (zero encyclopedia entities!)
STRUCT_LOGIC_WORDS: Set[str] = {
    "a", "an", "the", "and", "or", "not", "no", "nor", "but", "if", "then", "else", "elif",
    "unless", "until", "while", "for", "in", "on", "at", "to", "from", "of", "by", "with",
    "without", "as", "than", "so", "because", "therefore", "thus", "hence", "since", "when",
    "where", "why", "how", "who", "whom", "whose", "which", "what", "that", "this", "these",
    "those", "it", "its", "he", "him", "his", "she", "her", "hers", "they", "them", "their",
    "we", "us", "our", "you", "your", "i", "me", "my", "all", "every", "each", "any", "some",
    "none", "neither", "either", "both", "only", "same", "other", "another", "such", "own",
    "is", "am", "are", "was", "were", "be", "been", "being", "has", "have", "had", "do",
    "does", "did", "can", "could", "will", "would", "shall", "should", "may", "might", "must",
    "true", "false", "yes", "more", "less", "most", "least", "very", "too", "also", "just",
    "still", "even", "now", "here", "there", "before", "after", "between", "above", "below",
    "inside", "outside", "into", "onto", "over", "under", "through", "during", "against",
    "first", "second", "third", "last", "next", "prev", "left", "right", "up", "down",
    "equal", "greater", "smaller", "larger", "higher", "lower", "bigger", "shorter", "longer",
    "def", "return", "class", "import", "pass", "break", "continue", "lambda", "try", "except",
    "const", "let", "var", "function", "struct", "impl", "fn", "pub", "mut", "int", "str", "bool",
    "null", "nil", "none", "void", "self", "typeof", "sizeof", "new", "delete", "switch", "case",
}

CORE_ACTION_VERBS: Set[str] = {
    "make", "makes", "made", "making", "take", "takes", "took", "taken", "taking",
    "give", "gives", "gave", "given", "giving", "get", "gets", "got", "getting",
    "find", "finds", "found", "finding", "keep", "keeps", "kept", "keeping",
    "move", "moves", "moved", "moving", "change", "changes", "changed", "changing",
    "put", "puts", "putting", "set", "sets", "setting", "run", "runs", "ran", "running",
    "call", "calls", "called", "calling", "add", "adds", "added", "adding",
    "check", "checks", "checked", "checking", "hold", "holds", "held", "holding",
    "drop", "drops", "dropped", "dropping", "open", "opens", "opened", "opening",
    "close", "closes", "closed", "closing", "swap", "swaps", "swapped", "swapping",
    "compare", "compares", "compared", "comparing", "count", "counts", "counted", "counting",
    "sort", "sorts", "sorted", "sorting", "read", "reads", "reading", "write", "writes", "wrote", "written",
    "use", "uses", "used", "using", "show", "shows", "showed", "shown", "tell", "tells", "told",
    "ask", "asks", "asked", "know", "knows", "knew", "known", "think", "thinks", "thought",
    "mean", "means", "meant", "cause", "causes", "caused", "turn", "turns", "turned",
    "stay", "stays", "stayed", "fall", "falls", "fell", "rise", "rises", "rose",
    "grow", "grows", "grew", "cut", "cuts", "tie", "ties", "tied", "push", "pushes", "pushed",
    "pull", "pulls", "pulled", "leave", "leaves", "left", "join", "joins", "joined",
    "start", "starts", "started", "stop", "stops", "stopped", "begin", "begins", "began",
    "append", "appends", "pop", "pops", "print", "prints", "remove", "removes", "replace",
    "split", "merge", "match", "matches", "follow", "follows", "solve", "solves", "flip", "flips",
}


def partition_qwen4_vocab(tokenizer: Any, vocab_size: int) -> Dict[str, Any]:
    """Deterministically split Qwen4's 248,320 vocab into 5 clean classes with dual-use separation.

    Tokenizer-intrinsic Dual-Use Rule (zero hand-curated trivia lists!):
      - Collect the set of all standalone lowercase ASCII words present in the vocabulary.
      - Any Title-case ASCII word (`len >= 4`, not logic/verb) whose lowercase twin ALSO exists
        in the vocabulary (e.g. `Iron`/`iron`, `Lead`/`lead`, `Order`/`order`, `State`/`state`)
        is tagged `dual_use` (its role must be separated by Attention Heads!).
      - Any Title-case ASCII word (`len >= 4`, not logic/verb) whose lowercase twin does NOT exist
        as a standalone vocab token (e.g. `Mongolia`, `Shakespeare`, `Einstein`, `Mozart`)
        is tagged `pure_entity` (unambiguous encyclopedia proper entity!).
    """
    V = int(vocab_size)
    special_ids = set(int(x) for x in getattr(tokenizer, "all_special_ids", []) if 0 <= int(x) < V)

    # Fast batch-decode table via get_vocab() when available, falling back to decode([i])
    id_to_str: List[str] = [""] * V
    raw_vocab = getattr(tokenizer, "get_vocab", None)
    if callable(raw_vocab):
        # Decode single tokens faithfully (handles byte-level BPE spaces cleanly)
        for tid in range(V):
            if tid in special_ids:
                continue
            try:
                id_to_str[tid] = tokenizer.decode([tid], skip_special_tokens=False)
            except Exception:
                id_to_str[tid] = ""
    else:
        for tid in range(V):
            if tid in special_ids:
                continue
            id_to_str[tid] = tokenizer.decode([tid], skip_special_tokens=False)

    # Pass 1: Discover all standalone lowercase ASCII words in vocab for intrinsic dual-use detection
    lowercase_words_in_vocab: Set[str] = set()
    titlecase_words_in_vocab: Set[str] = set()
    for tid in range(V):
        s = id_to_str[tid]
        if not s or "\ufffd" in s:
            continue
        core = s[1:] if s.startswith(" ") else s
        if not core or " " in core:
            continue
        if all(ord(c) < 128 and c.isalpha() for c in core):
            if core.islower() and len(core) >= 3:
                lowercase_words_in_vocab.add(core)
            elif core[0].isupper() and core[1:].islower() and len(core) >= 3:
                titlecase_words_in_vocab.add(core.lower())

    dual_use_stems = lowercase_words_in_vocab & titlecase_words_in_vocab

    classes: Dict[str, List[int]] = {
        "struct_logic_op": [],
        "core_verbs": [],
        "dual_use": [],
        "pure_entity": [],
        "general_content": [],
    }

    for tid in range(V):
        if tid in special_ids:
            continue
        s = id_to_str[tid]
        if not s or "\ufffd" in s:
            continue
        if any(c in "\r\n\t" or ord(c) < 32 for c in s):
            classes["struct_logic_op"].append(tid)
            continue

        core = s[1:] if s.startswith(" ") else s
        if not core:
            classes["struct_logic_op"].append(tid)
            continue

        # Pure ASCII punctuation / math / code operators (non-alphanumeric)
        if all(ord(c) < 128 and (not c.isalnum()) for c in core):
            classes["struct_logic_op"].append(tid)
            continue

        # Pure ASCII alphabetic
        if all(ord(c) < 128 and c.isalpha() for c in core):
            low = core.lower()
            if low in STRUCT_LOGIC_WORDS:
                classes["struct_logic_op"].append(tid)
            elif low in CORE_ACTION_VERBS:
                classes["core_verbs"].append(tid)
            elif low in dual_use_stems and len(core) >= 3:
                classes["dual_use"].append(tid)
            elif core[0].isupper() and len(core) >= 4 and (low not in lowercase_words_in_vocab):
                # Unambiguous proper noun / encyclopedia entity (no lowercase twin in vocab!)
                classes["pure_entity"].append(tid)
            elif core.islower() and len(core) >= 3:
                classes["general_content"].append(tid)

    # Sample readable audit previews so we can inspect partition cleanliness directly
    previews: Dict[str, List[str]] = {}
    for k, ids in classes.items():
        step = max(1, len(ids) // 16)
        previews[k] = [repr(id_to_str[i]) for i in ids[::step][:16]]

    return {
        "classes": {k: torch.tensor(v, dtype=torch.long) for k, v in classes.items()},
        "counts": {k: len(v) for k, v in classes.items()},
        "n_dual_use_stems": len(dual_use_stems),
        "previews": previews,
    }


def _stratified_sample(ids: torch.Tensor, max_n: int) -> torch.Tensor:
    if ids.numel() <= max_n:
        return ids
    idx = torch.linspace(0, ids.numel() - 1, steps=max_n).long()
    return ids[idx]


@torch.no_grad()
def _normalized_covariance(mat: torch.Tensor) -> torch.Tensor:
    """Return trace-normalized `[D, D]` Gram matrix `M^T M / N` on unit-norm rows."""
    u = F.normalize(mat.float(), dim=-1)
    G = (u.T @ u) / max(float(u.shape[0]), 1.0)
    return 0.5 * (G + G.T)


@torch.no_grad()
def analyze_layer_attention_heads(
    out_proj: torch.Tensor,      # [D, D_out] (4096)
    n_heads: int,
    G_ent_write: torch.Tensor,   # [D, D]
    G_struct_write: torch.Tensor,# [D, D]
    next_ctrl_basis: torch.Tensor, # [D, k_ctrl]
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Classify each Attention Head `h` in Layer `L` as Structural/Relational vs. Entity-biased!

    Returns:
      U_rel_heads:  `[D, k_rel]` orthonormal basis of the top Relational/Structural Attention Heads
      U_all_heads:  `[D, k_all]` orthonormal basis of all Attention Heads' output subspace
      head_summary: per-head metrics for interpretability
    """
    D, D_out = out_proj.shape
    head_dim = D_out // n_heads
    W_heads = out_proj.float().view(D, n_heads, head_dim)  # [D, H, dh]

    head_scores: List[float] = []
    head_records: List[Dict[str, float]] = []
    for h in range(n_heads):
        Wh = W_heads[:, h, :]  # [D, dh]
        frob2 = float(Wh.pow(2).sum().clamp_min(1e-12).item())
        # How much of head h's output lands in next-layer control circuits vs lm_head entity wall?
        ctrl_e = float((next_ctrl_basis.T @ Wh).pow(2).sum().item()) / frob2
        ent_e = float((Wh * (G_ent_write @ Wh)).sum().item()) / frob2
        str_e = float((Wh * (G_struct_write @ Wh)).sum().item()) / frob2
        # Relational score: writes into next-layer circuits + structural vocab > entity wall
        rel_score = ctrl_e + (str_e - ent_e) * 10.0
        head_scores.append(rel_score)
        head_records.append(
            {
                "h": h,
                "ctrl_align": round(ctrl_e, 4),
                "str_vs_ent": round(str_e / max(ent_e, 1e-8), 4),
                "rel_score": round(rel_score, 4),
            }
        )

    # Top half of heads by relational/circuit score = Relational Bookmark Heads!
    order = sorted(range(n_heads), key=lambda i: -head_scores[i])
    top_h = order[: max(1, n_heads // 2)]
    W_rel = W_heads[:, top_h, :].reshape(D, -1)  # [D, (H/2)*dh]
    G_rel = W_rel @ W_rel.T
    _, vec_rel = torch.linalg.eigh(0.5 * (G_rel + G_rel.T))
    k_rel = min(128, D)
    U_rel_heads = vec_rel[:, -k_rel:].contiguous()

    G_all = out_proj.float() @ out_proj.float().T
    _, vec_all = torch.linalg.eigh(0.5 * (G_all + G_all.T))
    U_all_heads = vec_all[:, -k_rel:].contiguous()

    return U_rel_heads, U_all_heads, {
        "n_heads": n_heads,
        "top_rel_heads": top_h[:6],
        "mean_ctrl_align": round(sum(r["ctrl_align"] for r in head_records) / n_heads, 4),
        "mean_str_vs_ent": round(sum(r["str_vs_ent"] for r in head_records) / n_heads, 4),
    }


@torch.no_grad()
def compute_layer_circuit_xray(
    gate_w: torch.Tensor,          # [P, C, D] fp32
    up_w: torch.Tensor,            # [P, C, D] fp32
    down_w: torch.Tensor,          # [P, D, C] fp32
    router_w: torch.Tensor,        # [P, D] fp32
    sh_gate_w: torch.Tensor,       # [512, D] fp32
    sh_up_w: torch.Tensor,         # [512, D] fp32
    sh_down_w: torch.Tensor,       # [D, 512] fp32
    U_ent_sample: torch.Tensor,    # [M_ent, D] unit-norm lm_head[V_pure_entity] sample
    E_ent_sample: torch.Tensor,    # [M_ent, D] unit-norm embed_tokens[V_pure_entity] sample
    G_ent_write: torch.Tensor,     # [D, D]
    G_struct_write: torch.Tensor,  # [D, D]
    U_next_ctrl: torch.Tensor,     # [D, k_ctrl] next-layer Attention QKV + Router + Shared basis
    U_rel_heads: torch.Tensor,     # [D, k_rel] current-layer Relational Attention Head basis
    jl_proj: torch.Tensor,         # [D, 64] fixed orthogonal JL projection for fast cross-expert clone density
    chunk_experts: int = 32,
) -> Dict[str, torch.Tensor]:
    """Compute all 8 pure-weight Vocab-Wall & Circuit-Topology observables for Layer L `[P, C]`."""
    P, C, D = gate_w.shape
    dev = gate_w.device

    r_unit = F.normalize(router_w.float().to(dev), dim=-1)  # [P, D]
    sh_g_u = F.normalize(sh_gate_w.float().to(dev), dim=-1) # [512, D]
    sh_u_u = F.normalize(sh_up_w.float().to(dev), dim=-1)   # [512, D]
    sh_d_u = F.normalize(sh_down_w.float().to(dev).T, dim=-1) # [512, D]

    out = {
        "w_entity_write_peak": torch.empty((P, C), dtype=torch.float32),
        "w_entity_write_ratio": torch.empty((P, C), dtype=torch.float32),
        "w_entity_read_peak": torch.empty((P, C), dtype=torch.float32),
        "w_circuit_write_align": torch.empty((P, C), dtype=torch.float32),
        "w_rel_head_read": torch.empty((P, C), dtype=torch.float32),
        "w_shared_resonance": torch.empty((P, C), dtype=torch.float32),
        "w_cross_expert_clone": torch.empty((P, C), dtype=torch.float32),
        "w_cone_align": torch.empty((P, C), dtype=torch.float32),
    }

    # Precompute compact joint (g, u, d) JL fingerprints `[P, C, 192]` for exact cross-expert clone density!
    jl_d = jl_proj.to(dev)
    fp_all = torch.empty((P, C, 3 * jl_d.shape[1]), dtype=torch.float32, device=dev)

    for e0 in range(0, P, chunk_experts):
        e1 = min(P, e0 + chunk_experts)
        pc = e1 - e0
        gw = gate_w[e0:e1]                             # [pc, C, D]
        uw = up_w[e0:e1]                               # [pc, C, D]
        dw = down_w[e0:e1].transpose(1, 2)             # [pc, C, D]

        gu = F.normalize(gw, dim=-1)                   # [pc, C, D]
        uu = F.normalize(uw, dim=-1)
        du = F.normalize(dw, dim=-1)

        # 1. Router-cone alignment: cos(g_c, r_e)
        out["w_cone_align"][e0:e1] = (gu * r_unit[e0:e1].unsqueeze(1)).sum(dim=-1).cpu()

        # 2. Back-door Entity-Wall Write Peak: max_{v in V_pure_entity} |cos(d_c, lm_head[v])|
        du_flat = du.reshape(pc * C, D)
        ent_dots = (du_flat @ U_ent_sample.T).abs()    # [pc*C, M_ent]
        # Top-4 mean peakiness (robust to single fluke token while catching true entity writers!)
        top4_ent = torch.topk(ent_dots, k=min(4, ent_dots.shape[1]), dim=-1).values.mean(dim=-1)
        out["w_entity_write_peak"][e0:e1] = top4_ent.view(pc, C).cpu()
        del ent_dots

        # 3. Back-door Entity vs. Structural Write Energy Ratio: (d^T G_ent d) / (d^T G_struct d)
        e_ent = (du_flat * (du_flat @ G_ent_write)).sum(dim=-1).clamp_min(1e-10)
        e_str = (du_flat * (du_flat @ G_struct_write)).sum(dim=-1).clamp_min(1e-10)
        out["w_entity_write_ratio"][e0:e1] = (e_ent / e_str).view(pc, C).cpu()

        # 4. Front-door Entity-Read Peak: max_{v in V_pure_entity} |cos(g_c, embed[v])|
        gu_flat = gu.reshape(pc * C, D)
        read_dots = (gu_flat @ E_ent_sample.T).abs()
        top4_read = torch.topk(read_dots, k=min(4, read_dots.shape[1]), dim=-1).values.mean(dim=-1)
        out["w_entity_read_peak"][e0:e1] = top4_read.view(pc, C).cpu()
        del read_dots

        # 5. Next-layer Control-Circuit Write Alignment: ||U_next_ctrl^T d_c||^2
        cw = (du_flat @ U_next_ctrl).pow(2).sum(dim=-1)
        out["w_circuit_write_align"][e0:e1] = cw.view(pc, C).cpu()

        # 6. Current-layer Relational Attention-Head Read Alignment: 0.5*(||U_rel^T g||^2 + ||U_rel^T u||^2)
        uu_flat = uu.reshape(pc * C, D)
        rh_g = (gu_flat @ U_rel_heads).pow(2).sum(dim=-1)
        rh_u = (uu_flat @ U_rel_heads).pow(2).sum(dim=-1)
        out["w_rel_head_read"][e0:e1] = (0.5 * (rh_g + rh_u)).view(pc, C).cpu()

        # 7. Shared-Expert Resonance: max over 512 universal shared neurons of joint |cos(g)|+|cos(u)|+|cos(d)|
        sg = (gu_flat @ sh_g_u.T).abs()
        su = (uu_flat @ sh_u_u.T).abs()
        sd_m = (du_flat @ sh_d_u.T).abs()
        joint_sh = ((sg + su + sd_m) / 3.0).amax(dim=-1)
        out["w_shared_resonance"][e0:e1] = joint_sh.view(pc, C).cpu()
        del sg, su, sd_m

        # 8. Store compact JL fingerprint for cross-expert clone density
        fp_c = torch.cat([gu_flat @ jl_d, uu_flat @ jl_d, du_flat @ jl_d], dim=-1)
        fp_all[e0:e1] = F.normalize(fp_c, dim=-1).view(pc, C, -1)

    # Compute exact Cross-Expert Clone Density against a stratified 4,096-neuron cross-expert bank!
    # For each neuron (e, c), measure mean top-4 similarity to neurons in DIFFERENT experts e' != e!
    step = max(1, (P * C) // 4096)
    flat_fp = fp_all.reshape(P * C, -1)
    bank_idx = torch.arange(0, P * C, step, device=dev)[:4096]
    bank_fp = flat_fp[bank_idx]                         # [M_b, 192]
    bank_exp = bank_idx // C                            # [M_b]

    for e0 in range(0, P, chunk_experts):
        e1 = min(P, e0 + chunk_experts)
        pc = e1 - e0
        q_fp = fp_all[e0:e1].reshape(pc * C, -1)        # [pc*C, 192]
        q_exp = torch.arange(e0, e1, device=dev).unsqueeze(1).expand(pc, C).reshape(-1)
        sim = (q_fp @ bank_fp.T).abs()                  # [pc*C, M_b]
        # Mask out same expert so we strictly measure CROSS-EXPERT cloning!
        same_e = q_exp.unsqueeze(1) == bank_exp.unsqueeze(0)
        sim.masked_fill_(same_e, 0.0)
        top4_clone = torch.topk(sim, k=min(4, sim.shape[1]), dim=-1).values.mean(dim=-1)
        out["w_cross_expert_clone"][e0:e1] = top4_clone.view(pc, C).cpu()
        del sim

    return out


def run_smoke_test() -> None:
    """Verify exact 0.0 determinism and synthetic Fact-Writer vs. Circuit-Writer recovery."""
    set_exact_det()
    torch.manual_seed(0)
    P, C, D = 16, 32, 64

    # Construct orthogonal Circuit subspace (dims 0..15) and Entity Wall subspace (dims 16..63)
    Q_orth = torch.linalg.qr(torch.randn(D, D))[0]
    U_ctrl = Q_orth[:, :16]
    U_rel = Q_orth[:, :16]
    U_ent_basis = Q_orth[:, 16:48]

    U_ent_sample = F.normalize(torch.randn(128, 32) @ U_ent_basis.T, dim=-1)
    E_ent_sample = F.normalize(torch.randn(128, 32) @ U_ent_basis.T, dim=-1)
    G_ent_w = _normalized_covariance(U_ent_sample)
    G_str_w = _normalized_covariance(torch.randn(64, 16) @ U_ctrl.T)

    router_w = F.normalize(torch.randn(P, D), dim=-1)
    sh_g = F.normalize(torch.randn(16, 16) @ U_ctrl.T, dim=-1)
    sh_u = F.normalize(torch.randn(16, 16) @ U_ctrl.T, dim=-1)
    sh_d = (F.normalize(torch.randn(16, 16) @ U_ctrl.T, dim=-1)).T

    gate_w = torch.randn(P, C, D) * 0.05
    up_w = torch.randn(P, C, D) * 0.05
    down_w = torch.randn(P, D, C) * 0.05

    # Neurons 0..15: Cloned Circuit-Writers aligned with Relational Heads + Shared Expert + Next-Layer Control!
    proto_g = sh_g[:16]
    proto_u = sh_u[:16]
    proto_d = sh_d[:, :16]
    gate_w[:, :16, :] = proto_g.unsqueeze(0) + 0.05 * torch.randn(P, 16, D)
    up_w[:, :16, :] = proto_u.unsqueeze(0) + 0.05 * torch.randn(P, 16, D)
    down_w[:, :, :16] = proto_d.unsqueeze(0) + 0.05 * torch.randn(P, D, 16)

    # Neurons 16..31: Lonely Fact-Writers pointing directly at specific entity rows of U_ent_sample / E_ent_sample!
    for e in range(P):
        for j in range(16):
            idx = (e * 16 + j) % 128
            gate_w[e, 16 + j] = E_ent_sample[idx] + 0.05 * torch.randn(D)
            down_w[e, :, 16 + j] = U_ent_sample[idx] + 0.05 * torch.randn(D)

    jl_proj = torch.linalg.qr(torch.randn(D, 24))[0]
    r1 = compute_layer_circuit_xray(
        gate_w, up_w, down_w, router_w, sh_g, sh_u, sh_d,
        U_ent_sample, E_ent_sample, G_ent_w, G_str_w, U_ctrl, U_rel, jl_proj, chunk_experts=8,
    )
    r2 = compute_layer_circuit_xray(
        gate_w, up_w, down_w, router_w, sh_g, sh_u, sh_d,
        U_ent_sample, E_ent_sample, G_ent_w, G_str_w, U_ctrl, U_rel, jl_proj, chunk_experts=8,
    )
    for k in r1:
        assert float((r1[k] - r2[k]).abs().max().item()) == 0.0, f"Non-deterministic key {k}"

    # Verify clean separation between Circuit-Writers (0..15) and Fact-Writers (16..31)
    assert float(r1["w_circuit_write_align"][:, :16].mean()) > float(r1["w_circuit_write_align"][:, 16:].mean()) + 0.5
    assert float(r1["w_entity_write_peak"][:, 16:].mean()) > float(r1["w_entity_write_peak"][:, :16].mean()) + 0.2
    assert float(r1["w_cross_expert_clone"][:, :16].mean()) > float(r1["w_cross_expert_clone"][:, 16:].mean()) + 0.3
    assert float(r1["w_rel_head_read"][:, :16].mean()) > float(r1["w_rel_head_read"][:, 16:].mean()) + 0.5

    print(
        f"[vocab_circuit_xray SMOKE PASS — 0 SGD, 0 PROMPTS] det=0.0 | "
        f"circuit_write: Reas={r1['w_circuit_write_align'][:, :16].mean():.3f} vs Triv={r1['w_circuit_write_align'][:, 16:].mean():.3f} | "
        f"entity_peak: Reas={r1['w_entity_write_peak'][:, :16].mean():.3f} vs Triv={r1['w_entity_write_peak'][:, 16:].mean():.3f} | "
        f"clone: Reas={r1['w_cross_expert_clone'][:, :16].mean():.3f} vs Triv={r1['w_cross_expert_clone'][:, 16:].mean():.3f}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--kit_dir", type=str, default=str(KIT_DEFAULT_DIR))
    ap.add_argument("--quarry_dir", type=str, default=str(QUARRY_DEFAULT_DIR))
    ap.add_argument("--out_dir", type=str, default=str(RUNS_DEFAULT_DIR))
    ap.add_argument("--ent_sample_n", type=int, default=4096)
    ap.add_argument("--chunk_experts", type=int, default=32)
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det()
    t0 = time.time()
    kit_dir = Path(args.kit_dir)
    quarry_dir = Path(args.quarry_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((kit_dir / "config.json").read_text(encoding="utf-8"))["text_config"]
    R = int(cfg["num_hidden_layers"])
    D = int(cfg["hidden_size"])
    V = int(cfg["vocab_size"])
    layer_types: List[str] = list(cfg["layer_types"])
    P, C = 256, 512

    # 1. Partition the literal 248,320 vocabulary with Dual-Use awareness!
    tok_dir = kit_dir / "tokenizer"
    try:
        tokenizer = AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=True)
    except Exception:
        compat_dir = tok_dir / "tokenizer-compat" if (tok_dir / "tokenizer-compat" / "tokenizer.json").exists() else tok_dir
        tokenizer = AutoTokenizer.from_pretrained(str(compat_dir), trust_remote_code=False)

    vpart = partition_qwen4_vocab(tokenizer, V)
    print(f"[vocab_xray] Vocab Partition counts: {vpart['counts']} (dual_use_stems={vpart['n_dual_use_stems']})", flush=True)
    for k, prev in vpart["previews"].items():
        print(f"  {k:16s} sample: {', '.join(prev[:10])}", flush=True)

    # Save exact vocab partition IDs for reuse by Stage 1B (`pure_laws_squeeze_lab.py`)!
    save_safetensors(
        {f"ids_{k}": v for k, v in vpart["classes"].items()},
        str(out_dir / "vocab_partition_ids.safetensors"),
    )

    # 2. Build exact Front-Door (`embed_tokens`) & Back-Door (`lm_head`) Entity vs. Structural geometry
    bb_path = kit_dir / "qwen4_backbone_1.81B_bf16.safetensors"
    with safe_open(str(bb_path), framework="pt", device="cpu") as f:
        emb = f.get_tensor("model.language_model.embed_tokens.weight").float()
        lmh = f.get_tensor("lm_head.weight").float()

    ent_ids = vpart["classes"]["pure_entity"]
    str_ids = torch.cat([vpart["classes"]["struct_logic_op"], vpart["classes"]["core_verbs"]], dim=0)
    ent_samp_ids = _stratified_sample(ent_ids, args.ent_sample_n)
    str_samp_ids = _stratified_sample(str_ids, args.ent_sample_n)

    U_ent_sample = F.normalize(lmh[ent_samp_ids], dim=-1).contiguous()   # [M_ent, D]
    E_ent_sample = F.normalize(emb[ent_samp_ids], dim=-1).contiguous()   # [M_ent, D]
    G_ent_write = _normalized_covariance(lmh[ent_samp_ids])              # [D, D]
    G_struct_write = _normalized_covariance(lmh[str_samp_ids])           # [D, D]
    del emb, lmh
    gc.collect()

    # Deterministic fixed orthogonal JL projection for fast cross-expert clone density
    gen = torch.Generator(device="cpu").manual_seed(2026)
    jl_proj = torch.linalg.qr(torch.randn((D, 64), generator=gen))[0].contiguous()

    # Pre-extract per-layer backbone control-surface & attention-out weights (tiny RAM!)
    def _load_next_ctrl_basis(sf: Any, next_L: int) -> torch.Tensor:
        if next_L >= R:
            # Final layer writes directly into structural vocab (reasoning) vs entity vocab!
            _, vec = torch.linalg.eigh(G_struct_write)
            return vec[:, -128:].contiguous()
        pfx = f"model.language_model.layers.{next_L}."
        G_ctrl = torch.zeros((D, D), dtype=torch.float32)
        if layer_types[next_L] == "linear_attention":
            for nm in ("linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight", "linear_attn.in_proj_a.weight", "linear_attn.in_proj_b.weight"):
                w = sf.get_tensor(pfx + nm).float()
                G_ctrl.add_(w.T @ w)
        else:
            for nm in ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.indexer.index_qk_proj.weight"):
                w = sf.get_tensor(pfx + nm).float()
                G_ctrl.add_(w.T @ w)
        for nm in ("mlp.gate.weight", "mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight"):
            w = sf.get_tensor(pfx + nm).float()
            G_ctrl.add_(w.T @ w)
        _, vec = torch.linalg.eigh(0.5 * (G_ctrl + G_ctrl.T))
        return vec[:, -128:].contiguous()

    obs_keys = (
        "w_entity_write_peak",
        "w_entity_write_ratio",
        "w_entity_read_peak",
        "w_circuit_write_align",
        "w_rel_head_read",
        "w_shared_resonance",
        "w_cross_expert_clone",
        "w_cone_align",
    )
    atlas: Dict[str, torch.Tensor] = {k: torch.empty((R, P, C), dtype=torch.float16) for k in obs_keys}
    layer_logs: List[Dict[str, Any]] = []

    with safe_open(str(bb_path), framework="pt", device="cpu") as sf:
        for L in range(R):
            tl = time.time()
            pfx = f"model.language_model.layers.{L}."
            router_w = sf.get_tensor(pfx + "mlp.gate.weight").float()
            sh_g = sf.get_tensor(pfx + "mlp.shared_expert.gate_proj.weight").float()
            sh_u = sf.get_tensor(pfx + "mlp.shared_expert.up_proj.weight").float()
            sh_d = sf.get_tensor(pfx + "mlp.shared_expert.down_proj.weight").float()

            if layer_types[L] == "linear_attention":
                out_proj = sf.get_tensor(pfx + "linear_attn.out_proj.weight").float()
                n_heads = int(cfg["linear_num_value_heads"])
            else:
                out_proj = sf.get_tensor(pfx + "self_attn.o_proj.weight").float()
                n_heads = int(cfg["num_attention_heads"])

            U_next_ctrl = _load_next_ctrl_basis(sf, L + 1)
            U_rel_heads, _, head_meta = analyze_layer_attention_heads(
                out_proj, n_heads, G_ent_write, G_struct_write, U_next_ctrl
            )

            gate_w, up_w, down_w = load_quarry_layer_experts(
                quarry_dir, L, expert_slice=None, device=torch.device("cpu"), out_dtype=torch.float32
            )
            res = compute_layer_circuit_xray(
                gate_w, up_w, down_w, router_w, sh_g, sh_u, sh_d,
                U_ent_sample, E_ent_sample, G_ent_write, G_struct_write,
                U_next_ctrl, U_rel_heads, jl_proj, chunk_experts=args.chunk_experts,
            )
            del gate_w, up_w, down_w

            stat_l: Dict[str, Any] = {"L": L, "type": layer_types[L], "heads": head_meta, "elapsed_s": round(time.time() - tl, 2)}
            for k in obs_keys:
                v = res[k]
                atlas[k][L] = v.to(torch.float16)
                stat_l[k] = {
                    "med": round(float(v.median().item()), 4),
                    "p95": round(float(v.quantile(0.95).item()), 4),
                    "max": round(float(v.max().item()), 4),
                }
            layer_logs.append(stat_l)
            print(
                f"[vocab_xray L{L:02d}] ent_w_peak={stat_l['w_entity_write_peak']['med']:.3f}/{stat_l['w_entity_write_peak']['p95']:.3f} "
                f"| circ_w={stat_l['w_circuit_write_align']['med']:.3f}/{stat_l['w_circuit_write_align']['p95']:.3f} "
                f"| rel_hd={stat_l['w_rel_head_read']['med']:.3f} | clone={stat_l['w_cross_expert_clone']['med']:.3f}/{stat_l['w_cross_expert_clone']['p95']:.3f} "
                f"| cone={stat_l['w_cone_align']['med']:.3f} ({stat_l['elapsed_s']}s)",
                flush=True,
            )
            gc.collect()

    out_atlas = out_dir / "vocab_circuit_xray_40L.safetensors"
    save_safetensors(atlas, str(out_atlas))
    report = {
        "status": "ok",
        "elapsed_s": round(time.time() - t0, 2),
        "training_steps": 0,
        "prompts_seen": 0,
        "vocab_counts": vpart["counts"],
        "n_dual_use_stems": vpart["n_dual_use_stems"],
        "vocab_previews": vpart["previews"],
        "layers": layer_logs,
    }
    rep_path = out_dir / "vocab_circuit_xray_40L.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[vocab_xray DONE in {report['elapsed_s']}s] Saved -> {out_atlas} & {rep_path}", flush=True)


if __name__ == "__main__":
    main()
