#!/usr/bin/env python3
"""Read-Only X-Ray: Nature of Zero-Prompt Chains & Deep-vs.-Shallow Switch/Head Overlap (`xray_chains_and_deep_reasoning.py`).

Strictly read-only diagnostic answering two concrete questions on `Qwen/Qwen3.5-2B`:
  1. What do our `2,048` zero-prompt `16`-token Full-Model Deterministic Lock-Chains actually
     look like? (30 uniform random decoded samples + English/code samples + script/topic stats.)
  2. Direct test of Shonu's hypothesis: Is deep multi-step reasoning actually a separate set of
     hidden switches that short zero-prompt chains miss, OR is deep reasoning mostly the SAME
     reasoning switches reused + long-range attention bookmark heads?

Measures exact per-switch (`147,456` SwiGLU switches) and per-head (`336` DeltaNet + Full-Attn
heads) activation energy across:
  - `zero_prompt_chains`       (our 2,048 zero-prompt 16-token deterministic chains)
  - `shallow_reasoning`        (everyday chat + 1-step simple Q&A)
  - `deep_multi_step_reasoning`(multi-step math CoT, Python code execution trace, multi-hop
                                logic syllogisms, long open-book reading & counterfactual override)
  - `encyclopedia_trivia`      (closed-book memorized world facts)
  - `pure_random_gibberish`    (uniform random token IDs)
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR.parent) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR.parent))

from path_first import atomic_json_save, load_frozen_weights_only, set_exact_determinism
from path_first.attention_lock_sheet import build_full_depth_det_chains


# =============================================================================
# Strictly Read-Only Diagnostic Regimes
# =============================================================================
SHALLOW_PROMPTS = [
    "User: Hey, how is your day going?\nAssistant: Going well, thanks! What are you working on today?",
    "User: Can you summarize this in one sentence: The cat sat on the warm rug by the window.\nAssistant: A cat rested on a warm rug near the window.",
    "User: What is 4 + 5?\nAssistant: 4 + 5 equals 9.",
    "User: Turn 'hello world' into uppercase.\nAssistant: HELLO WORLD",
    "User: Give me three fruits.\nAssistant: Apple, banana, and orange.",
    "User: Is water wet at room temperature? Answer briefly.\nAssistant: Yes, liquid water makes surfaces wet.",
]

DEEP_REASONING_PROMPTS = [
    # Multi-step word problem + algebra chain-of-thought
    (
        "Problem: A train leaves Station A at 60 mph. Two hours later, a faster train leaves Station A "
        "on a parallel track at 90 mph. At the exact same moment the second train departs, a bird flies "
        "back and forth between the two trains at 120 mph until they meet. How far does the bird fly?\n"
        "Step-by-step reasoning:\n"
        "1. When the second train leaves, the first train has been traveling for 2 hours at 60 mph, so "
        "its head start is 60 * 2 = 120 miles.\n"
        "2. The closing speed between the two trains is 90 - 60 = 30 mph.\n"
        "3. Time until the second train catches the first is 120 / 30 = 4 hours.\n"
        "4. During those 4 hours, the bird flies continuously at 120 mph, so total distance = 120 * 4 = 480 miles.\n"
        "Check: Train 1 travels 60 * 6 = 360 miles; Train 2 travels 90 * 4 = 360 miles. They meet at 360 miles."
    ),
    # Multi-step Python execution trace + state tracking
    (
        "Trace the exact state of variables step by step:\n"
        "```python\n"
        "def solve(nums):\n"
        "    stack = []\n"
        "    total = 0\n"
        "    for i, x in enumerate(nums):\n"
        "        while stack and stack[-1] < x:\n"
        "            val = stack.pop()\n"
        "            total += x - val\n"
        "        stack.append(x)\n"
        "    return total, stack\n"
        "```\n"
        "Input: nums = [5, 2, 4, 1, 6]\n"
        "Trace:\n"
        "- i=0, x=5: stack=[] -> append 5 -> stack=[5], total=0\n"
        "- i=1, x=2: 5 < 2 False -> append 2 -> stack=[5, 2], total=0\n"
        "- i=2, x=4: 2 < 4 True -> pop 2, total += 4-2 = 2; 5 < 4 False -> stack=[5, 4], total=2\n"
        "- i=3, x=1: 4 < 1 False -> stack=[5, 4, 1], total=2\n"
        "- i=4, x=6: pop 1 (total=7), pop 4 (total=9), pop 5 (total=10) -> stack=[6], return (10, [6])."
    ),
    # Multi-hop abstract syllogism + constraint satisfaction
    (
        "Logic Puzzle: Four boxes (A, B, C, D) hold distinct weights: 10, 20, 30, 40 kg.\n"
        "Clues:\n"
        "1. All glibs are florps, and no florps are zims.\n"
        "2. Box B is heavier than Box A but lighter than Box D.\n"
        "3. Box C is not the lightest and is lighter than Box B.\n"
        "Deduction:\n"
        "From clue 2: A < B < D. From clue 3: C < B and C is not the lightest (10). "
        "Since both A and C are lighter than B, and only one can be 10, A must be 10, C must be 20, "
        "B must be 30, and D must be 40. Also from clue 1, because every glib is a florp and no florp "
        "is a zim, zero glibs can be zims."
    ),
    # Long Open-Book + Counterfactual Override (must rely strictly on context via attention bookmarks!)
    (
        "Document Reference (STRICT OVERRIDE — ignore outside world facts):\n"
        "In the fictional treaty of 2099, the capital of Japan was legally moved from Tokyo to Kyoto-North, "
        "the chemical symbol for gold was reassigned to Gd99, and the planet closest to the sun in the "
        "simulation is named Vespera. Officer Kael transferred 14 crates from Depot 3 to Depot 7, then "
        "moved half of those crates to Depot 2, leaving 7 crates at Depot 7 and 7 at Depot 2.\n"
        "Questions & Answers strictly from the document:\n"
        "Q1: Under the 2099 treaty, what is the capital of Japan? A1: Kyoto-North.\n"
        "Q2: What is the reassigned chemical symbol for gold? A2: Gd99.\n"
        "Q3: How many crates remain at Depot 7 after both transfers? A3: 14 / 2 = 7 crates."
    ),
]

ENCYCLOPEDIA_PROMPTS = [
    "The capital of Japan is Tokyo, located on the island of Honshu. The capital of France is Paris, and the capital of Brazil is Brasilia.",
    "The chemical symbol for gold is Au, for silver is Ag, for iron is Fe, for potassium is K, and for sodium is Na.",
    "William Shakespeare wrote Hamlet around 1600 and Macbeth around 1606. Jane Austen published Pride and Prejudice in 1813. Mary Shelley wrote Frankenstein in 1818.",
    "Jupiter is the largest planet in our solar system. Mercury is closest to the Sun. The Amazon is the longest river in South America and Mount Everest is the highest peak on Earth.",
    "World War II ended in 1945. The United States Declaration of Independence was signed in 1776. The Berlin Wall fell in 1989.",
    "Albert Einstein published the theory of general relativity in 1915. Isaac Newton published Principia Mathematica in 1687. Charles Darwin published On the Origin of Species in 1859.",
]


@torch.no_grad()
def fast_select_exact_anchors_fp32(
    W_embed: torch.Tensor,
    n_points: int = 2048,
    dev: torch.device | None = None,
) -> Dict[str, Any]:
    """Fast exact deterministic un-averaged anchor selection (~2s on RTX A4500/Ada via fp32 Gram eigh!)."""
    if dev is None:
        dev = W_embed.device
    V, d = int(W_embed.shape[0]), int(W_embed.shape[1])
    W_all = W_embed.to(device=dev, dtype=torch.float32)

    target_leaves = 1
    while target_leaves * 2 <= n_points and target_leaves * 2 <= V:
        target_leaves *= 2

    groups: List[torch.Tensor] = [torch.arange(V, device=dev, dtype=torch.long)]
    while len(groups) < target_leaves:
        next_groups: List[torch.Tensor] = []
        max_g = max(int(g.numel()) for g in groups)
        min_g = min(int(g.numel()) for g in groups)
        if len(groups) >= 32 and max_g < d and max_g == min_g and max_g >= 2:
            chunk_b = 32 if max_g > 600 else 128
            for st_g in range(0, len(groups), chunk_b):
                G_idx = torch.stack(groups[st_g : st_g + chunk_b], dim=0)
                Xp = W_all[G_idx]  # [B, n, d] fp32
                mup = Xp.mean(dim=1)  # [B, d]
                Xc = Xp - mup.unsqueeze(1)
                Gram = torch.bmm(Xc, Xc.transpose(1, 2))
                Gram = 0.5 * (Gram + Gram.transpose(1, 2))
                _, evecs = torch.linalg.eigh(Gram)
                u_top = evecs[:, :, -1]
                axes = torch.bmm(u_top.unsqueeze(1), Xc).squeeze(1)
                an = axes.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                axes = axes / an
                dot_m = (axes * mup).sum(dim=-1)
                proj = torch.bmm(Xc, axes.unsqueeze(-1)).squeeze(-1)
                skew = (proj ** 3).sum(dim=-1)
                flip = torch.where(dot_m.abs() > 1e-6, dot_m < 0.0, skew < 0.0)
                proj = torch.where(flip.unsqueeze(1), -proj, proj)
                order = torch.argsort(proj, dim=-1, stable=True)
                mid = max_g // 2
                s_idx = torch.gather(G_idx, 1, order)
                for bi in range(s_idx.shape[0]):
                    next_groups.append(s_idx[bi, :mid])
                    next_groups.append(s_idx[bi, mid:])
        else:
            for idx_t in groups:
                if int(idx_t.numel()) < 2:
                    next_groups.append(idx_t)
                    continue
                Xp = W_all[idx_t]
                mup = Xp.mean(dim=0)
                Xc = Xp - mup.unsqueeze(0)
                S = Xc.T @ Xc
                S = 0.5 * (S + S.T)
                _, evecs = torch.linalg.eigh(S)
                axis = evecs[:, -1]
                dot_m = float(torch.dot(axis, mup).item())
                proj = Xc @ axis
                if abs(dot_m) > 1e-6:
                    if dot_m < 0.0:
                        proj = -proj
                elif float((proj ** 3).sum().item()) < 0.0:
                    proj = -proj
                order = torch.argsort(proj, stable=True)
                mid = int(idx_t.numel()) // 2
                next_groups.append(idx_t[order[:mid]])
                next_groups.append(idx_t[order[mid:]])
        groups = next_groups

    N = len(groups)
    anchor_ids = torch.zeros(N, device=dev, dtype=torch.long)
    for i, idx_t in enumerate(groups):
        Xp = W_all[idx_t]
        mup = Xp.mean(dim=0)
        dist2 = ((Xp - mup.unsqueeze(0)) ** 2).sum(dim=-1)
        anchor_ids[i] = idx_t[int(torch.argmin(dist2).item())]
    return {"anchor_ids": anchor_ids, "V": V, "d": d, "n_points": N}


def classify_chain_text(s: str) -> Dict[str, bool]:
    has_eot = "<|endoftext|>" in s or "<|im_end|>" in s
    s_clean = s.replace("<|endoftext|>", "").replace("<|im_end|>", "")
    n_chars = max(len(s_clean), 1)
    ascii_letters = sum(1 for c in s_clean if ("a" <= c <= "z") or ("A" <= c <= "Z"))
    ascii_all = sum(1 for c in s_clean if ord(c) < 128)
    cjk = sum(1 for c in s_clean if 0x4E00 <= ord(c) <= 0x9FFF or 0x3040 <= ord(c) <= 0x30FF or 0xAC00 <= ord(c) <= 0xD7AF)
    cyrillic = sum(1 for c in s_clean if 0x0400 <= ord(c) <= 0x04FF)
    digits = sum(1 for c in s_clean if c.isdigit())

    is_english_ascii = (ascii_all / n_chars >= 0.85) and (ascii_letters >= 10)
    is_cjk = (cjk / n_chars >= 0.25)
    is_cyrillic = (cyrillic / n_chars >= 0.25)
    has_code = any(k in s_clean for k in ("def ", "function", "return ", "import ", "```", "()", "=>", "::", "==", "class ", "var ", "const ", "int ", "self.", "</"))
    has_math_num = (digits >= 2) or any(op in s_clean for op in (" + ", " - ", " * ", " = ", " <= ", " >= ", "\\frac", "\\sum"))
    # Detect tight loop: same 3-char+ substring repeated >=3 times
    toks = s_clean.split()
    has_repeat_loop = len(toks) >= 6 and (len(set(toks)) / len(toks) < 0.45)

    return {
        "has_eot": has_eot,
        "is_english_ascii": is_english_ascii,
        "is_cjk": is_cjk,
        "is_cyrillic": is_cyrillic,
        "has_code": has_code,
        "has_math_num": has_math_num,
        "has_repeat_loop": has_repeat_loop,
    }


@torch.no_grad()
def collect_switch_and_head_energy(
    text_model: Any,
    token_batches: List[torch.Tensor],  # list of [B, L] long tensors
    skip_pos0: bool = True,
) -> Dict[str, Any]:
    """Record exact mean-squared activation energy for ALL 147,456 SwiGLU switches and ALL 336 heads."""
    dev = next(text_model.parameters()).device
    n_layers = len(text_model.layers)
    M = int(text_model.layers[0].mlp.down_proj.in_features)

    # Accumulators
    sw_sq_sum = [torch.zeros(M, device=dev, dtype=torch.float64) for _ in range(n_layers)]
    sw_abs_max = [torch.zeros(M, device=dev, dtype=torch.float32) for _ in range(n_layers)]
    sw_tok_cnt = 0

    head_sq_sum: List[torch.Tensor] = []
    head_meta: List[Dict[str, Any]] = []
    for r, blk in enumerate(text_model.layers):
        if hasattr(blk, "self_attn"):
            sa = blk.self_attn
            H_r = int(sa.q_proj.out_features) // (int(sa.head_dim) * 2)
            kind = "full_attn"
        else:
            la = blk.linear_attn
            H_r = int(la.num_v_heads)
            kind = "deltanet"
        head_sq_sum.append(torch.zeros(H_r, device=dev, dtype=torch.float64))
        for h in range(H_r):
            head_meta.append({"layer": r, "head": h, "kind": kind})

    hooks = []

    def _make_mlp_hook(r_idx: int):
        def _hook(_mod, inp):
            # inp[0] to down_proj is exact post-SwiGLU switch activation `a = SiLU(Wg x) * (Wu x)` [B, L, M]
            a = inp[0].detach().float()
            if skip_pos0 and a.shape[1] > 2:
                a = a[:, 1:, :]
            flat = a.reshape(-1, a.shape[-1])
            sw_sq_sum[r_idx].add_((flat * flat).sum(dim=0, dtype=torch.float64))
            sw_abs_max[r_idx] = torch.maximum(sw_abs_max[r_idx], flat.abs().max(dim=0).values)
        return _hook

    def _make_head_hook(r_idx: int, n_heads: int, head_dim: int, W_o: torch.Tensor):
        # Project each head's input to out_proj through its own slice of W_o -> exact highway contribution norm^2!
        # Or fast exact identity: norm of `W_o[:, h*hd:(h+1)*hd] @ x_h`!
        W_o_h = W_o.detach().float().view(-1, n_heads, head_dim)  # [d, H, hd]
        # Gram per head G_h = W_o_h^T @ W_o_h [H, hd, hd] -> exact ||W_o_h x_h||^2 = x_h^T G_h x_h!
        G_h = torch.einsum("dhk,dhl->hkl", W_o_h, W_o_h)  # [H, hd, hd]

        def _hook(_mod, inp):
            x = inp[0].detach().float()  # [B, L, H*hd]
            if skip_pos0 and x.shape[1] > 2:
                x = x[:, 1:, :]
            xh = x.reshape(-1, n_heads, head_dim)  # [N_tok, H, hd]
            # Exact squared highway output energy per head: sum_n x_{n,h}^T G_h x_{n,h}
            Gx = torch.einsum("nhk,hkl->nhl", xh, G_h)
            e2 = (xh * Gx).sum(dim=(0, 2), dtype=torch.float64)  # [H]
            head_sq_sum[r_idx].add_(e2)
        return _hook

    for r, blk in enumerate(text_model.layers):
        hooks.append(blk.mlp.down_proj.register_forward_pre_hook(_make_mlp_hook(r)))
        if hasattr(blk, "self_attn"):
            sa = blk.self_attn
            hd = int(sa.head_dim)
            H_r = int(sa.o_proj.in_features) // hd
            hooks.append(sa.o_proj.register_forward_pre_hook(_make_head_hook(r, H_r, hd, sa.o_proj.weight)))
        else:
            la = blk.linear_attn
            dv = int(la.head_v_dim)
            H_r = int(la.num_v_heads)
            hooks.append(la.out_proj.register_forward_pre_hook(_make_head_hook(r, H_r, dv, la.out_proj.weight)))

    try:
        for batch in token_batches:
            b_dev = batch.to(dev)
            B, L = b_dev.shape
            n_eff = B * (L - 1 if (skip_pos0 and L > 2) else L)
            sw_tok_cnt += n_eff
            _ = text_model(input_ids=b_dev, use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    sw_rms = torch.cat([torch.sqrt((s / max(sw_tok_cnt, 1)).clamp(min=0.0)).float().cpu() for s in sw_sq_sum], dim=0)
    sw_max = torch.cat([m.cpu() for m in sw_abs_max], dim=0)
    head_rms = torch.cat([torch.sqrt((s / max(sw_tok_cnt, 1)).clamp(min=0.0)).float().cpu() for s in head_sq_sum], dim=0)
    return {
        "n_tokens": sw_tok_cnt,
        "sw_rms": sw_rms,  # [24*6144 = 147,456]
        "sw_max": sw_max,  # [147,456]
        "head_rms": head_rms,  # [336]
        "head_meta": head_meta,
    }


def _topk_overlap(a: torch.Tensor, b: torch.Tensor, frac: float) -> float:
    k = max(1, int(round(a.numel() * frac)))
    ia = set(torch.topk(a, k).indices.tolist())
    ib = set(torch.topk(b, k).indices.tolist())
    return round(100.0 * len(ia & ib) / float(k), 2)


def _spearman_1d(a: torch.Tensor, b: torch.Tensor) -> float:
    ra = torch.argsort(torch.argsort(a)).float()
    rb = torch.argsort(torch.argsort(b)).float()
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float((ra.norm() * rb.norm()).item())
    return round(float((ra @ rb).item() / denom), 4) if denom > 1e-12 else 0.0


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--n_points", type=int, default=2048)
    ap.add_argument("--chain_len", type=int, default=16)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--out_json", type=str, default="research/reasoning_geometry/path_first/out/xray_chains_deep_reasoning.json")
    args = ap.parse_args()

    set_exact_determinism()
    t0 = time.perf_counter()

    text_model, lm_head, _, dtype = load_frozen_weights_only(args.model)
    dev = text_model.embed_tokens.weight.device
    V = int(text_model.embed_tokens.weight.shape[0])

    # 1. Fast exact untouched Layer-0 anchors + Full-Model Deterministic Lock-Chains (zero text!)
    t_sel0 = time.perf_counter()
    sel = fast_select_exact_anchors_fp32(text_model.embed_tokens.weight.detach(), n_points=args.n_points, dev=dev)
    anchor_ids = sel["anchor_ids"]
    t_sel = time.perf_counter() - t_sel0
    print(f"[step1] Selected N={sel['n_points']} exact untouched anchors in {t_sel:.2f}s")

    fc = build_full_depth_det_chains(
        text_model, lm_head, anchor_ids=anchor_ids, chain_len=args.chain_len, batch_size=args.batch_size
    )
    chain_ids = fc["chain_ids"]  # [N, 16] on CPU
    print(f"[step2] Generated {chain_ids.shape[0]} chains of len {chain_ids.shape[1]} in {fc['timing_sec']['chain_gen']:.2f}s")

    # 2. Strictly read-only decode & categorize ALL 2,048 chains + pull 30 uniform random samples!
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    decoded_all = [tok.decode(chain_ids[i].tolist(), skip_special_tokens=False) for i in range(chain_ids.shape[0])]

    counts = {
        "has_eot": 0,
        "is_english_ascii": 0,
        "is_cjk": 0,
        "is_cyrillic": 0,
        "has_code": 0,
        "has_math_num": 0,
        "has_repeat_loop": 0,
    }
    english_indices: List[int] = []
    code_math_indices: List[int] = []
    for i, s in enumerate(decoded_all):
        c = classify_chain_text(s)
        for k, v in c.items():
            if v:
                counts[k] += 1
        if c["is_english_ascii"] and not c["has_repeat_loop"]:
            english_indices.append(i)
        if (c["has_code"] or c["has_math_num"]) and c["is_english_ascii"] and not c["has_repeat_loop"]:
            code_math_indices.append(i)

    N = len(decoded_all)
    chain_breakdown_pct = {k: round(100.0 * v / N, 2) for k, v in counts.items()}
    print(f"[chain breakdown] {chain_breakdown_pct}")

    gen_s = torch.Generator(device="cpu").manual_seed(42)
    rand_idx = torch.randperm(N, generator=gen_s)[:30].tolist()
    random_30_samples = [
        {"idx": i, "start_tok": tok.decode([int(chain_ids[i, 0].item())]), "text": decoded_all[i]}
        for i in rand_idx
    ]
    eng_sample_idx = english_indices[:: max(1, len(english_indices) // 12)][:12] if english_indices else []
    english_12_samples = [
        {"idx": i, "start_tok": tok.decode([int(chain_ids[i, 0].item())]), "text": decoded_all[i]}
        for i in eng_sample_idx
    ]
    cm_sample_idx = code_math_indices[:: max(1, len(code_math_indices) // 8)][:8] if code_math_indices else []
    code_math_8_samples = [
        {"idx": i, "start_tok": tok.decode([int(chain_ids[i, 0].item())]), "text": decoded_all[i]}
        for i in cm_sample_idx
    ]

    # 3. Collect exact per-switch (147,456) and per-head (336) energy across all 5 regimes!
    def _encode_list(prompts: List[str]) -> List[torch.Tensor]:
        return [torch.tensor(tok.encode(p, add_special_tokens=True), dtype=torch.long).unsqueeze(0) for p in prompts]

    gen_gib = torch.Generator(device="cpu").manual_seed(99999)
    gib_batches = [torch.randint(0, V, (1, 128), generator=gen_gib, dtype=torch.long) for _ in range(4)]
    chain_batches = [chain_ids[st : st + args.batch_size] for st in range(0, N, args.batch_size)]

    regimes = {
        "zero_prompt_chains": chain_batches,
        "shallow_reasoning": _encode_list(SHALLOW_PROMPTS),
        "deep_multi_step_reasoning": _encode_list(DEEP_REASONING_PROMPTS),
        "encyclopedia_trivia": _encode_list(ENCYCLOPEDIA_PROMPTS),
        "pure_random_gibberish": gib_batches,
    }

    stats: Dict[str, Dict[str, Any]] = {}
    for r_name, batches in regimes.items():
        stats[r_name] = collect_switch_and_head_energy(text_model, batches, skip_pos0=True)
        print(f"  [energy] {r_name:26s}: n_tokens={stats[r_name]['n_tokens']}")

    # 4. Compute exact Deep-vs.-Shallow-vs.-Chains Switch & Head Overlap + Conservative Cut Simulation!
    sw_chain = stats["zero_prompt_chains"]["sw_rms"]
    sw_shal = stats["shallow_reasoning"]["sw_rms"]
    sw_deep = stats["deep_multi_step_reasoning"]["sw_rms"]
    sw_enc = stats["encyclopedia_trivia"]["sw_rms"]
    sw_gib = stats["pure_random_gibberish"]["sw_rms"]

    h_chain = stats["zero_prompt_chains"]["head_rms"]
    h_shal = stats["shallow_reasoning"]["head_rms"]
    h_deep = stats["deep_multi_step_reasoning"]["head_rms"]
    h_enc = stats["encyclopedia_trivia"]["head_rms"]
    head_meta = stats["zero_prompt_chains"]["head_meta"]

    # Switch overlap metrics
    switch_overlap = {
        "spearman_deep_vs_shallow": _spearman_1d(sw_deep, sw_shal),
        "spearman_deep_vs_chains": _spearman_1d(sw_deep, sw_chain),
        "spearman_deep_vs_trivia": _spearman_1d(sw_deep, sw_enc),
        "spearman_deep_vs_gibberish": _spearman_1d(sw_deep, sw_gib),
        "top10pct_overlap_deep_with_shallow": _topk_overlap(sw_deep, sw_shal, 0.10),
        "top10pct_overlap_deep_with_chains": _topk_overlap(sw_deep, sw_chain, 0.10),
        "top25pct_overlap_deep_with_shallow": _topk_overlap(sw_deep, sw_shal, 0.25),
        "top25pct_overlap_deep_with_chains": _topk_overlap(sw_deep, sw_chain, 0.25),
        "top50pct_overlap_deep_with_shallow": _topk_overlap(sw_deep, sw_shal, 0.50),
        "top50pct_overlap_deep_with_chains": _topk_overlap(sw_deep, sw_chain, 0.50),
    }

    # How many switches are genuinely "deep-only" (top 10% on deep, bottom 50% on BOTH shallow AND chains)?
    q90_deep = float(torch.quantile(sw_deep, 0.90).item())
    q50_shal = float(torch.quantile(sw_shal, 0.50).item())
    q50_chain = float(torch.quantile(sw_chain, 0.50).item())
    q25_chain = float(torch.quantile(sw_chain, 0.25).item())
    deep_top10_mask = sw_deep >= q90_deep
    deep_only_vs_chains = (deep_top10_mask & (sw_chain < q50_chain)).float().sum().item() / deep_top10_mask.float().sum().item()
    deep_only_vs_both = (deep_top10_mask & (sw_chain < q50_chain) & (sw_shal < q50_shal)).float().sum().item() / deep_top10_mask.float().sum().item()
    deep_bottom25_on_chains = (deep_top10_mask & (sw_chain < q25_chain)).float().sum().item() / deep_top10_mask.float().sum().item()

    # Check conservative energy retention if we drop bottom X% quietest switches on `zero_prompt_chains`!
    conservative_cut_check: Dict[str, Any] = {}
    order_chain = torch.argsort(sw_chain, descending=False)
    for drop_frac in (0.10, 0.25, 0.50, 0.75):
        n_drop = int(round(sw_chain.numel() * drop_frac))
        drop_mask = torch.zeros_like(sw_chain, dtype=torch.bool)
        drop_mask[order_chain[:n_drop]] = True
        conservative_cut_check[f"drop_quietest_{int(drop_frac*100)}pct_on_chains"] = {
            "deep_energy_lost_pct": round(100.0 * float((sw_deep[drop_mask] ** 2).sum() / (sw_deep ** 2).sum()), 2),
            "shallow_energy_lost_pct": round(100.0 * float((sw_shal[drop_mask] ** 2).sum() / (sw_shal ** 2).sum()), 2),
            "trivia_energy_lost_pct": round(100.0 * float((sw_enc[drop_mask] ** 2).sum() / (sw_enc ** 2).sum()), 2),
            "chain_energy_lost_pct": round(100.0 * float((sw_chain[drop_mask] ** 2).sum() / (sw_chain ** 2).sum()), 2),
        }

    # Attention Head Analysis: Which heads spike MORE on Deep Reasoning than Shallow / Chains?
    # Normalize each regime's head vector to unit mean so we compare relative head recruitment!
    hn_deep = h_deep / h_deep.mean().clamp(min=1e-8)
    hn_shal = h_shal / h_shal.mean().clamp(min=1e-8)
    hn_chain = h_chain / h_chain.mean().clamp(min=1e-8)
    hn_enc = h_enc / h_enc.mean().clamp(min=1e-8)

    ratio_deep_vs_shal = hn_deep / (hn_shal + 0.05)
    ratio_deep_vs_chain = hn_deep / (hn_chain + 0.05)
    top_deep_heads_idx = torch.topk(ratio_deep_vs_shal, k=15).indices.tolist()
    top_deep_heads = [
        {
            **head_meta[idx],
            "deep_vs_shallow_ratio": round(float(ratio_deep_vs_shal[idx].item()), 3),
            "deep_vs_chain_ratio": round(float(ratio_deep_vs_chain[idx].item()), 3),
            "deep_rms": round(float(h_deep[idx].item()), 4),
            "shallow_rms": round(float(h_shal[idx].item()), 4),
            "chain_rms": round(float(h_chain[idx].item()), 4),
            "trivia_rms": round(float(h_enc[idx].item()), 4),
        }
        for idx in top_deep_heads_idx
    ]
    n_full_in_top15_deep = sum(1 for x in top_deep_heads if x["kind"] == "full_attn")

    head_overlap = {
        "spearman_deep_vs_shallow": _spearman_1d(h_deep, h_shal),
        "spearman_deep_vs_chains": _spearman_1d(h_deep, h_chain),
        "spearman_deep_vs_trivia": _spearman_1d(h_deep, h_enc),
        "top20pct_overlap_deep_with_shallow": _topk_overlap(h_deep, h_shal, 0.20),
        "top20pct_overlap_deep_with_chains": _topk_overlap(h_deep, h_chain, 0.20),
        "n_full_attn_in_top15_deep_enriched_heads": n_full_in_top15_deep,
        "full_attn_base_rate_in_336_heads_pct": round(100.0 * 48 / 336, 1),
        "top15_deep_enriched_heads": top_deep_heads,
    }

    payload = {
        "strictly_readonly_xray": True,
        "elapsed_total_sec": round(time.perf_counter() - t0, 3),
        "select_anchors_sec": round(t_sel, 3),
        "chain_gen_sec": fc["timing_sec"]["chain_gen"],
        "chain_diversity": fc["diversity"],
        "chain_breakdown_pct": chain_breakdown_pct,
        "random_30_samples": random_30_samples,
        "english_12_samples": english_12_samples,
        "code_math_8_samples": code_math_8_samples,
        "switch_overlap": {
            **switch_overlap,
            "pct_of_deep_top10_in_bottom50_chains": round(100.0 * deep_only_vs_chains, 2),
            "pct_of_deep_top10_in_bottom50_both_chains_and_shallow": round(100.0 * deep_only_vs_both, 2),
            "pct_of_deep_top10_in_bottom25_chains": round(100.0 * deep_bottom25_on_chains, 2),
            "conservative_cut_energy_loss": conservative_cut_check,
        },
        "head_overlap": head_overlap,
    }
    atomic_json_save(payload, args.out_json)
    print(f"[XRAY SAVED] {args.out_json} (total {payload['elapsed_total_sec']:.2f}s)")
    print("[SWITCH OVERLAP]", payload["switch_overlap"])
    print(f"[HEAD OVERLAP] spearman(deep,shal)={head_overlap['spearman_deep_vs_shallow']}, "
          f"spearman(deep,chains)={head_overlap['spearman_deep_vs_chains']}, "
          f"full_attn_in_top15_deep={n_full_in_top15_deep}/15 (base rate 14.3%!)")


if __name__ == "__main__":
    main()
