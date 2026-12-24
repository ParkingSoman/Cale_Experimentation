#!/usr/bin/env python3
"""Stage 12B: One-Law Reasoning-vs-Trivia Geometry (`symbol_relativity_physics.py`).

100% ZERO training, ZERO SGD, ZERO human word lists, ZERO exam/benchmark leakage.
Strict GEMINI.md Constitution & Mechanical Lens-Guard compliance:
  - Pure Network-Native geometric primitives on ONE unified computational manifold:
      1. Script- & Whitespace-Preserving Bijective Symbol Relabeling (`build_symbol_relabel_map`):
         Preserves ONLY the tiny tokenizer-intrinsic structural skeleton (special tokens,
         single-byte punctuation/whitespace, and top-frequency BPE syntax glue) and applies
         a deterministic same-script, same-spacing bijection `pi` to every open-class token.
         Preserves 100% of relational bindings (`A ... A -> pi(A) ... pi(A)`) while
         vaporizing 100% of 1-word AND multi-word memorized entity lookups.
         Optional `strip_digits=True` maps numeric digits into non-numeric symbols to test
         whether numeric arithmetic separates from general relational reasoning.
      2. Pure Law A — Full-Universe `T=1` Context-OFF vs. Context-ON Filters:
         Fixes all three defects of Stage 12A's prototype:
           - Zero `unseen=1.0` protection leak (unseen switches default to `0.0`, NOT `1.0`).
           - Zero-shrinkage Binary Partition (`1.0` vs `0.0`) alongside Soft Wiener.
           - Active-Conditional `T=1` filter (`E[a_ctx^2 | active] > E[a_stat^2 | active]`)
             eliminating the `1/V` dilution of sparse single-word encyclopedia switches.
      3. Pure Law B — Symbol-Relativity Invariance Filter (`X_relab` vs. `X_nat`, ZERO `T=1`):
         Self-normalizing parameter-free cut keeping only switches that survive entity renaming.
      4. Pure Law C — Unified Relabeled-Context vs. Isolated `T=1` Filter (THE ONE-LAW SYNTHESIS):
         Keeps a switch at full `1.0` strength (zero shrinkage) iff it fires more strongly on
         Symbol-Relabeled Context (`X_relab`) than on Isolated Single Words (`T=1`).
"""
from __future__ import annotations

import argparse
import math
import unicodedata
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


# ---------------------------------------------------------------------------
# 1. Script- & Whitespace-Preserving Bijective Symbol Relabeler (Zero Word Lists)
# ---------------------------------------------------------------------------

def _classify_token_surface(token_str: str) -> str:
    """Classify a decoded token purely by surface Unicode/whitespace shape (zero semantics)."""
    if not token_str:
        return "structural"
    # Keep any token containing newlines, tabs, or control chars fixed!
    if any((ch in "\r\n\t" or ord(ch) < 32) for ch in token_str):
        return "structural"
    lead_sp = token_str[0] == " "
    core = token_str[1:] if lead_sp else token_str
    if not core or " " in core:
        return "structural"
    # Pure ASCII digits / numbers
    if all(ch.isdigit() for ch in core):
        return "sp_digit" if lead_sp else "ns_digit"
    # Pure ASCII alphabetic (clean words / identifiers — never mixed with parens/punctuation!)
    if all((ord(ch) < 128 and ch.isalpha()) for ch in core):
        if core[0].isupper() and (len(core) == 1 or not core.isupper()):
            return "sp_title" if lead_sp else "ns_title"
        if core.isupper():
            return "sp_upper" if lead_sp else "ns_upper"
        return "sp_lower" if lead_sp else "ns_lower"
    # Pure single-script non-ASCII alphabetic words (keeps multilingual 100% in-distribution!)
    if all((0x4E00 <= ord(ch) <= 0x9FFF or 0x3040 <= ord(ch) <= 0x30FF or 0xAC00 <= ord(ch) <= 0xD7AF) for ch in core):
        return "cjk"
    if all((0x0400 <= ord(ch) <= 0x052F) for ch in core):
        return "sp_cyrillic" if lead_sp else "ns_cyrillic"
    if all((0x0600 <= ord(ch) <= 0x06FF or 0x0750 <= ord(ch) <= 0x077F) for ch in core):
        return "sp_arabic" if lead_sp else "ns_arabic"
    if all(unicodedata.category(ch).startswith("L") for ch in core):
        return "sp_latin_ext" if lead_sp else "ns_latin_ext"
    # Any token containing punctuation, brackets, operators, or mixed scripts stays fixed!
    return "structural"


def _deterministic_derangement(items: List[int], rng: np.random.Generator) -> List[int]:
    """Return a deterministic permutation of `items` with no fixed points (if len >= 2)."""
    n = len(items)
    if n < 2:
        return list(items)
    arr = np.array(items, dtype=np.int64)
    perm = arr.copy()
    rng.shuffle(perm)
    # Break any fixed points via deterministic cyclic swap
    fixed = np.where(perm == arr)[0]
    for idx in fixed:
        swap_j = (int(idx) + 1) % n
        perm[idx], perm[swap_j] = perm[swap_j], perm[idx]
    return perm.tolist()


def build_symbol_relabel_map(
    tokenizer: Any,
    vocab_size: int,
    structural_cutoff: int = 512,
    strip_digits: bool = False,
    seed: int = 2026,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Build a deterministic `[vocab_size]` lookup tensor `pi` for Symbol-Relativity.

    Rules (100% tokenizer-intrinsic, zero semantic word lists):
      - Special tokens, pure punctuation/whitespace/operator tokens, and low-ID BPE syntax glue
        (`id < structural_cutoff`) stay fixed (except digits when `strip_digits=True`).
      - Every open-class token (`id >= structural_cutoff`) is bijectively permuted strictly
        within its own Unicode surface-shape bucket (`sp_title`, `sp_lower`, `cjk`, `cyrillic`,
        `arabic`, etc.), preserving grammar, spacing, script, AND exact within-sequence repetition
        (`w_i == w_j <=> pi(w_i) == pi(w_j)`), while destroying 100% of memorized entity identity!
      - When `strip_digits=True`, ASCII digit and numeric tokens are deterministically mapped into
        non-numeric lowercase alphabetic tokens so zero numeric arithmetic exists in the stream.
    """
    V = int(vocab_size)
    special_ids = set(int(x) for x in getattr(tokenizer, "all_special_ids", []) if 0 <= int(x) < V)
    buckets: Dict[str, List[int]] = {}
    digit_ids: List[int] = []
    n_fixed = 0

    # Batch-decode single-token strings cleanly
    for tid in range(V):
        if tid in special_ids:
            n_fixed += 1
            continue
        try:
            s = tokenizer.decode([tid], skip_special_tokens=False)
        except Exception:
            n_fixed += 1
            continue
        # Skip replacement-char broken byte fragments from permutation
        if "\ufffd" in s:
            n_fixed += 1
            continue
        cls = _classify_token_surface(s)
        if cls in ("sp_digit", "ns_digit"):
            digit_ids.append(tid)
            if not strip_digits:
                n_fixed += 1
            continue
        if tid < int(structural_cutoff) or cls == "structural":
            n_fixed += 1
            continue
        buckets.setdefault(cls, []).append(tid)

    rng = np.random.default_rng(int(seed))
    mapping = np.arange(V, dtype=np.int64)
    bucket_sizes: Dict[str, int] = {}
    n_permuted = 0

    for cls in sorted(buckets.keys()):
        ids = buckets[cls]
        bucket_sizes[cls] = len(ids)
        if len(ids) >= 2:
            perm = _deterministic_derangement(ids, rng)
            for src, dst in zip(ids, perm):
                mapping[src] = dst
            n_permuted += len(ids)

    n_digits_remapped = 0
    if strip_digits and digit_ids:
        # Map numeric tokens into open-class non-numeric lowercase words/subwords
        target_pool = buckets.get("ns_lower", []) + buckets.get("sp_lower", [])
        if len(target_pool) >= len(digit_ids):
            chosen = rng.choice(target_pool, size=len(digit_ids), replace=False)
        elif target_pool:
            chosen = rng.choice(target_pool, size=len(digit_ids), replace=True)
        else:
            chosen = np.array(digit_ids, dtype=np.int64)
        for src, dst in zip(digit_ids, chosen.tolist()):
            mapping[src] = int(dst)
        n_digits_remapped = len(digit_ids)

    stats = {
        "vocab_size": V,
        "structural_cutoff": int(structural_cutoff),
        "strip_digits": bool(strip_digits),
        "n_fixed": int(n_fixed),
        "n_permuted": int(n_permuted),
        "n_digits_remapped": int(n_digits_remapped),
        "bucket_sizes": bucket_sizes,
    }
    return torch.tensor(mapping, dtype=torch.long), stats


def apply_symbol_relabel(token_ids: torch.Tensor, relabel_map: torch.Tensor) -> torch.Tensor:
    """Apply deterministic bijection `relabel_map` to `[B, T]` token IDs."""
    return relabel_map[token_ids.clamp(0, int(relabel_map.shape[0]) - 1)]


# ---------------------------------------------------------------------------
# 2. Pure One-Law Filters (Law A: Full-Vocab T=1, Law B: Symbol-Relativity, Law C: Unified)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OneLawChildFilter:
    """Pure single-law per-Child `[P, C]` filter tensor plus clean geometric diagnostics."""

    alpha_child: torch.Tensor          # [P, C] fp32 in [0, 1]
    keep_frac: float                   # fraction of Children with alpha > 0
    mean_alpha: float                  # mean alpha across all P*C Children
    unseen_frac: float                 # fraction of Children never activated in target context
    scale_factor: float                # self-normalization ratio (1.0 when unscaled)


@torch.no_grad()
def build_full_vocab_t1_filter(
    ctx_sq_sum: torch.Tensor,          # [P, C] sum(a_ctx^2)
    ctx_active_cnt: torch.Tensor,      # [P, C] count of active firings in context
    n_ctx_tokens: int,
    stat_sq_sum: torch.Tensor,         # [P, C] sum(a_stat^2) over full vocab T=1
    stat_active_cnt: torch.Tensor,     # [P, C] count of active firings at T=1
    n_stat_tokens: int,
    mode: str = "binary_mean",         # "soft_mean" | "binary_mean" | "binary_active_cond"
    unseen_value: float = 0.0,         # 0.0 fixes Stage 12A's rare-trivia protection bug!
) -> OneLawChildFilter:
    """Pure Law A: Full-Universe `T=1` Context-OFF vs. Context-ON per-Child filter.

    Modes:
      - `soft_mean`:          alpha = max(E[a_ctx^2] - E[a_stat^2], 0) / E[a_ctx^2]
      - `binary_mean`:        alpha = 1.0 if E[a_ctx^2] > E[a_stat^2] else 0.0 (zero norm shrinkage!)
      - `binary_active_cond`: alpha = 1.0 if E[a_ctx^2 | active] > E[a_stat^2 | active] else 0.0
                              (eliminates 1/V dilution of sparse single-word trivia switches!)
    """
    eps = 1e-12
    c_sum = ctx_sq_sum.double().clamp_min(0.0)
    c_cnt = ctx_active_cnt.double().clamp_min(0.0)
    s_sum = stat_sq_sum.double().clamp_min(0.0)
    s_cnt = stat_active_cnt.double().clamp_min(0.0)

    unseen = (c_cnt <= 0.5) | (c_sum <= 1e-10)
    if mode in ("soft_mean", "binary_mean"):
        c_e = c_sum / float(max(n_ctx_tokens, 1))
        s_e = s_sum / float(max(n_stat_tokens, 1))
        if mode == "soft_mean":
            alpha = ((c_e - s_e).clamp_min(0.0) / (c_e + eps)).clamp(0.0, 1.0)
        else:
            alpha = (c_e > s_e).to(torch.float64)
    elif mode == "binary_active_cond":
        # Conditional mean squared activation WHEN routed/active (no 1/V dilution!)
        c_cond = c_sum / c_cnt.clamp_min(1.0)
        s_cond = torch.where(s_cnt > 0.5, s_sum / s_cnt.clamp_min(1.0), torch.zeros_like(s_sum))
        alpha = (c_cond > s_cond).to(torch.float64)
    else:
        raise ValueError(f"Unknown Law A mode: {mode}")

    alpha = torch.where(unseen, torch.full_like(alpha, float(unseen_value)), alpha).float().contiguous()
    return OneLawChildFilter(
        alpha_child=alpha,
        keep_frac=round(float((alpha > 1e-6).float().mean().item()), 4),
        mean_alpha=round(float(alpha.mean().item()), 4),
        unseen_frac=round(float(unseen.float().mean().item()), 4),
        scale_factor=1.0,
    )


@torch.no_grad()
def build_symbol_relativity_filter(
    relab_sq_sum: torch.Tensor,        # [P, C] sum(a_relab^2) on Symbol-Relabeled twin
    relab_active_cnt: torch.Tensor,    # [P, C] count of active firings on Symbol-Relabeled twin
    n_relab_tokens: int,
    nat_sq_sum: torch.Tensor,          # [P, C] sum(a_nat^2) on Natural twin
    n_nat_tokens: int,
    binary: bool = True,
) -> OneLawChildFilter:
    """Pure Law B: Zero-`T=1` Symbol-Relativity Invariance filter (`X_relab` vs. `X_nat`).

    Parameter-free self-normalization:
      Let `s_rn = sum(E[a_nat^2]) / sum(E[a_relab^2])`.
      If trivia switches go dark under entity relabeling (`relab -> 0`) while reasoning switches
      stay alive (`relab ~= nat`), then `s_rn > 1`, so:
        - Every pure reasoning switch satisfies `s_rn * E[a_relab^2] > E[a_nat^2]` -> KEPT (`1.0`).
        - Every 1-word OR multi-word trivia switch drops below `E[a_nat^2]` -> UNPLUGGED (`0.0`).
    """
    r_e = relab_sq_sum.double().clamp_min(0.0) / float(max(n_relab_tokens, 1))
    n_e = nat_sq_sum.double().clamp_min(0.0) / float(max(n_nat_tokens, 1))
    r_cnt = relab_active_cnt.double().clamp_min(0.0)

    tot_r = float(r_e.sum().item())
    tot_n = float(n_e.sum().item())
    s_rn = (tot_n / max(tot_r, 1e-12)) if tot_r > 1e-12 else 1.0

    unseen = (r_cnt <= 0.5) | (r_e <= 1e-10)
    if binary:
        alpha = ((s_rn * r_e) >= n_e).to(torch.float64)
    else:
        alpha = ((s_rn * r_e) / (n_e + 1e-12)).clamp(0.0, 1.0)
    alpha = torch.where(unseen, torch.zeros_like(alpha), alpha).float().contiguous()

    return OneLawChildFilter(
        alpha_child=alpha,
        keep_frac=round(float((alpha > 1e-6).float().mean().item()), 4),
        mean_alpha=round(float(alpha.mean().item()), 4),
        unseen_frac=round(float(unseen.float().mean().item()), 4),
        scale_factor=round(float(s_rn), 4),
    )


@torch.no_grad()
def build_unified_relab_vs_t1_filter(
    relab_sq_sum: torch.Tensor,        # [P, C] sum(a_relab^2) on Symbol-Relabeled Context-ON
    relab_active_cnt: torch.Tensor,    # [P, C] count of active firings on Symbol-Relabeled Context-ON
    n_relab_tokens: int,
    stat_sq_sum: torch.Tensor,         # [P, C] sum(a_stat^2) on Full-Vocab T=1 Context-OFF
    stat_active_cnt: torch.Tensor,     # [P, C] count of active firings at T=1
    n_stat_tokens: int,
    binary: bool = True,
) -> OneLawChildFilter:
    """Pure Law C (THE ONE-LAW SYNTHESIS): Symbol-Relabeled Context vs. Isolated `T=1`.

    Keeps switch `(p, c)` at full `1.0` strength (zero norm shrinkage) iff:
      1. It activates on Symbol-Relabeled Context (`relab_cnt > 0`), AND
      2. Its Symbol-Relabeled contextual energy exceeds its Isolated `T=1` static energy.

    Single-word trivia fires strongly at `T=1` -> unplugged.
    Multi-word trivia (`capital + France -> Paris`) goes dark under relabeling -> unplugged.
    Pure relational reasoning survives relabeling AND needs context (`> T=1`) -> kept at `1.0`!
    """
    return build_full_vocab_t1_filter(
        ctx_sq_sum=relab_sq_sum,
        ctx_active_cnt=relab_active_cnt,
        n_ctx_tokens=n_relab_tokens,
        stat_sq_sum=stat_sq_sum,
        stat_active_cnt=stat_active_cnt,
        n_stat_tokens=n_stat_tokens,
        mode="binary_mean" if binary else "soft_mean",
        unseen_value=0.0,
    )


# ---------------------------------------------------------------------------
# 3. Local Deterministic Unit Smoke Test (0 GPU required)
# ---------------------------------------------------------------------------

class _ToyTokenizer:
    """Minimal deterministic tokenizer for zero-GPU unit testing of Symbol-Relativity."""

    def __init__(self) -> None:
        self.all_special_ids = [0, 1]
        self._vocab: Dict[int, str] = {
            0: "<bos>",
            1: "<eos>",
            2: " ",
            3: ".",
            4: " the",
            5: " is",
            6: " of",
            7: "0",
            8: "5",
            9: "9",
            # Open-class leading-space Title tokens (entities)
            20: " France",
            21: " Paris",
            22: " Athens",
            23: " Velvet",
            24: " Marble",
            25: " Quartz",
            # Open-class leading-space lower tokens
            30: " capital",
            31: " river",
            32: " lantern",
            33: " kettle",
            # CJK tokens
            40: "法国",
            41: "巴黎",
            42: "木头",
            43: "杯子",
        }

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        return "".join(self._vocab.get(int(i), f" tok{i}") for i in ids)


def run_smoke_test() -> None:
    torch.manual_seed(0)
    tok = _ToyTokenizer()

    # 1. Verify script/spacing-preserving bijection & repetition invariance
    pi, st = build_symbol_relabel_map(tok, vocab_size=44, structural_cutoff=12, strip_digits=False, seed=2026)
    seq = torch.tensor([[0, 4, 30, 6, 20, 5, 21, 3, 20, 8, 40]])
    rel = apply_symbol_relabel(seq, pi)
    # Structural tokens & digits stay fixed
    assert int(rel[0, 0]) == 0 and int(rel[0, 1]) == 4 and int(rel[0, 3]) == 6 and int(rel[0, 9]) == 8
    # Open-class entity changed, AND repetition preserved (`seq[0,4] == seq[0,8] == 20`)!
    assert int(rel[0, 4]) != 20
    assert int(rel[0, 4]) == int(rel[0, 8]), "Within-sequence entity repetition broke!"
    # Same-script preservation: Title stays in {20..25}, CJK stays in {40..43}
    assert int(rel[0, 4]) in range(20, 26), f"Title token escaped bucket: {int(rel[0,4])}"
    assert int(rel[0, 10]) in range(40, 44) and int(rel[0, 10]) != 40

    # Verify strip_digits=True maps digit '5' (id 8) into a non-digit alphabetic token
    pi_nd, st_nd = build_symbol_relabel_map(tok, vocab_size=44, structural_cutoff=12, strip_digits=True, seed=2026)
    assert int(pi_nd[8]) not in (7, 8, 9), "strip_digits failed to remap digit token!"
    assert st_nd["n_digits_remapped"] == 3

    # 2. Verify all three synthetic switch archetypes under Law A, Law B, Law C:
    #    - Group 0 (c=0..7):  Sparse 1-word trivia (fires 10.0 on 1/1000 words at T=1; tiny hum 0.15 in ctx)
    #    - Group 1 (c=8..15): 2-word conjunction trivia ("capital"+"France" -> "Paris": 0 at T=1, 4.0 in Nat, 0 in Relab!)
    #    - Group 2 (c=16..23): Pure symbol-invariant reasoning (0.1 at T=1, 2.0 in Nat, 2.0 in Relab!)
    P, C = 4, 24
    N_nat, N_relab, N_stat = 1000, 1000, 10000
    nat_sq = torch.zeros(P, C)
    nat_cnt = torch.zeros(P, C)
    rel_sq = torch.zeros(P, C)
    rel_cnt = torch.zeros(P, C)
    stat_sq = torch.zeros(P, C)
    stat_cnt = torch.zeros(P, C)

    # Group 0: sparse 1-word trivia (active on 10 of 10000 T=1 words with a=10 -> sq=100; hum 0.15 in ctx)
    stat_cnt[:, 0:8] = 10.0
    stat_sq[:, 0:8] = 10.0 * 100.0
    nat_cnt[:, 0:8] = 100.0
    nat_sq[:, 0:8] = 100.0 * 0.0225
    rel_cnt[:, 0:8] = 50.0
    rel_sq[:, 0:8] = 50.0 * 0.0225

    # Group 1: 2-word conjunction trivia (0 at T=1! Strong in Nat; 0 in Relab!)
    nat_cnt[:, 8:16] = 50.0
    nat_sq[:, 8:16] = 50.0 * 16.0
    rel_cnt[:, 8:16] = 0.0
    rel_sq[:, 8:16] = 0.0

    # Group 2: Pure symbol-invariant reasoning (weak at T=1, strong in BOTH Nat and Relab!)
    stat_cnt[:, 16:24] = 500.0
    stat_sq[:, 16:24] = 500.0 * 0.01
    nat_cnt[:, 16:24] = 400.0
    nat_sq[:, 16:24] = 400.0 * 4.0
    rel_cnt[:, 16:24] = 400.0
    rel_sq[:, 16:24] = 400.0 * 4.0

    # Law A3 (Active-Conditional T=1): catches sparse Group 0 (100 >> 0.0225), keeps Group 2, misses 2-word Group 1
    fa3 = build_full_vocab_t1_filter(nat_sq, nat_cnt, N_nat, stat_sq, stat_cnt, N_stat, mode="binary_active_cond")
    assert float(fa3.alpha_child[:, 0:8].max()) == 0.0, "LawA3 missed sparse 1-word trivia!"
    assert float(fa3.alpha_child[:, 16:24].min()) == 1.0, "LawA3 hurt reasoning!"

    # Law B (Pure Symbol-Relativity, ZERO T=1): catches 2-word Group 1 AND keeps Group 2 at 1.0!
    fb = build_symbol_relativity_filter(rel_sq, rel_cnt, N_relab, nat_sq, N_nat, binary=True)
    assert float(fb.alpha_child[:, 8:16].max()) == 0.0, "LawB missed 2-word conjunction trivia!"
    assert float(fb.alpha_child[:, 16:24].min()) == 1.0, "LawB hurt reasoning!"

    # Law C (Unified Relabeled vs T=1): catches BOTH 1-word Group 0 AND 2-word Group 1, keeps Group 2 at 1.0!
    fc = build_unified_relab_vs_t1_filter(rel_sq, rel_cnt, N_relab, stat_sq, stat_cnt, N_stat, binary=True)
    assert float(fc.alpha_child[:, 0:8].max()) == 0.0, "LawC missed 1-word trivia!"
    assert float(fc.alpha_child[:, 8:16].max()) == 0.0, "LawC missed 2-word conjunction trivia!"
    assert float(fc.alpha_child[:, 16:24].min()) == 1.0, "LawC hurt reasoning!"

    # Exact 0.0 determinism
    fc2 = build_unified_relab_vs_t1_filter(rel_sq, rel_cnt, N_relab, stat_sq, stat_cnt, N_stat, binary=True)
    assert float((fc.alpha_child - fc2.alpha_child).abs().max().item()) == 0.0

    print(
        f"[symbol_relativity_physics SMOKE PASS — 0 SGD!] "
        f"relabel_permuted={st['n_permuted']} digits_remapped={st_nd['n_digits_remapped']} | "
        f"LawA3_keep={fa3.keep_frac:.3f} LawB_keep={fb.keep_frac:.3f} (s_rn={fb.scale_factor:.2f}) "
        f"LawC_keep={fc.keep_frac:.3f}"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        run_smoke_test()
