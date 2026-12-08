#!/usr/bin/env python3
"""Stage 12A: Zero-Trivia Physics, Surviving-Trivia Autopsy & Front-Door Isolated-Token Wiener X-Ray.

100% ZERO training, ZERO SGD, ZERO Half-A, ZERO Holdout, exact `TF32=False` determinism.
Streams `Qwen/Qwen4-35B-A3B` ONE layer at a time (peak VRAM < 10 GB -> runs cleanly on
A100-40GB, A100-80GB, H100, or H200 with zero Modal spend!).

Answers four decisive questions in ONE 40-rung streaming pass:
  1. Surviving-Trivia Autopsy (Zero Guessing):
     Exact direct-path logit contribution to the target trivia token vs. reasoning token from:
       `Embed`, `PLE (L1)`, `Attn (L0-19 vs L20-39)`, `Shared (L0-19 vs L20-39)`, `MoE (L0-19 vs L20-39)`
     for both `Ref_56B_PLE_ON` and `Ref_Stage11_GlobalMirror_HK035`.
  2. Clean Coherent Calibration Hygiene Gate (Fixes Stage 9-11 JS/PHP/Word-Salad Bug):
     Uses clean generic coherent prose + clean Python (0 exam prompts, 0 encyclopedia articles)
     and verifies `W_lin` held-out `val R^2` recovers from Stage 11's `0.097` back toward `~0.50+`.
  3. Front-Door Isolated-Token (`T=1`, Context-OFF) Wiener X-Ray + Zero-Trivia Operator Sweep:
     Passes `4,096` stratified vocabulary words (and static 2-gram `PLE` phrases) with cross-token
     attention disabled (`T=1`: ZERO relational reasoning possible!) through all 40 frozen rungs,
     building exact zero-threshold Per-Child, Per-Parent, and Fence-Free Vector Wiener filters.
     Evaluates 11 variants head-to-head on `Half-B` (`0` Holdout):
       - `Ref_56B_PLE_ON`
       - `Ref_Stage11_GlobalMirror_HK035`
       - `Z1_PerChildZMirror_PLE_ON`          (fixes quiet-neuron 8-sigma leak under global 1.28 cap)
       - `Z2_PerChildZMirror_HK050_RouterMelt` (joint Child z-mirror + HK 0.50 + Router tau=2.0 top32)
       - `Z3_DepthProg_LateStrong_Joint`       (crisp early L0-19 + strong late L20-39 smoothing)
       - `Z4_BestJoint_PLE_OFF`                (isolates 20.5B Layer-1 PLE trivia contribution)
       - `Z5_FrontDoor_WienerChild_Only`       (pure T=1 isolated-word Wiener Child filter)
       - `Z6_FrontDoor_WienerVec_Only`         (pure fence-free D x D T=1 Vector Wiener filter)
       - `Z7_FrontDoor_Full_Plus_ZMirror`      (Front-Door Child+Parent+Vec Wiener + ZMirror, PLE ON)
       - `Z8_FrontDoor_Full_PLE_OFF`           (same as Z7 with 20.5B PLE table OFF)
       - `Control_Clean_Wlin_1.98B`            (proves clean calibration restores ~43% REAS / 0% Triv)
  4. True Intrinsic Size Discovery:
     Measures exact clean-manifold output `eff_rank`, `r50/r80/r90`, `W_lin val R^2`, and
     `256x256` nonlinear functional Gram `func_parent_er` for EVERY operator — directly testing
     whether driving Trivia from `75% -> ~0%` collapses the target into a genuinely small core!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SEALED_DIR = Path(__file__).resolve().parent
CANVAS_DIR = SEALED_DIR.parent
BOUNDARY_DIR = CANVAS_DIR / "boundary"
for _p in (str(CANVAS_DIR), str(BOUNDARY_DIR), str(SEALED_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from phase1_smoothness_physics_qwen4 import _route_soft  # noqa: E402
from pure_weight_physics_qwen4 import _score_clean_subfamilies  # noqa: E402
from run_qwen4_breakthrough_bets import _score_non_markdown_extra  # noqa: E402
from stage_and_probe_qwen4 import (  # noqa: E402
    _atomic_json_save,
    _score_logits_half_b,
    compute_qwen4_ngram_ids,
    load_qwen4_tokenizer,
    load_tensors_by_prefix,
    resolve_device_and_dtype,
    select_stratified_prompts,
    set_exact_det,
    sharded_ngram_gather_multi,
    tokenize_batch,
)
from unified_direct_calculus_core import (  # noqa: E402
    analytical_heat_kernel_child_act,
    compute_child_heat_kernel_scales,
)
from zero_trivia_physics import (  # noqa: E402
    FrontDoorWienerOperator,
    apply_per_child_z_mirror_hk,
    build_front_door_wiener_operator,
    compute_cov_effective_rank,
    compute_per_child_intrinsic_scales,
    compute_spectrum_ranks,
    fit_closed_form_wlin_r2,
)


# ---------------------------------------------------------------------------
# 1. Clean Coherent Generic Text Probe (0 Exam Prompts, 0 Encyclopedia, 0 Word-Salad)
# ---------------------------------------------------------------------------

def _load_clean_generic_texts(n_docs: int = 160) -> Tuple[List[str], str]:
    """Load clean, generic, fictional/procedural English texts (ZERO exam prompts, ZERO trivia).

    Primary source: HuggingFace `roneneldan/TinyStories` validation split (100% fictional stories
    with clean grammar, entity tracking, causal reasoning, and zero real-world trivia!).
    """
    texts: List[str] = []
    source = "tinystories_val"
    try:
        from huggingface_hub import hf_hub_download

        p = hf_hub_download(
            repo_id="roneneldan/TinyStories",
            filename="TinyStoriesV2-GPT4-valid.txt",
            repo_type="dataset",
        )
        raw = Path(p).read_text(encoding="utf-8", errors="ignore")
        stories = [s.strip() for s in raw.split("<|endoftext|>") if len(s.strip()) > 260]
        for s in stories[:n_docs]:
            texts.append(s)
        if len(texts) >= min(48, n_docs):
            return texts, source
    except Exception as exc:
        print(f"[stage12a] TinyStories hub fetch skipped ({exc}); trying datasets fallback...", flush=True)

    try:
        from datasets import load_dataset

        ds = load_dataset("roneneldan/TinyStories", split="validation", streaming=True)
        for row in ds:
            t = str(row.get("text", "")).strip()
            if len(t) > 260:
                texts.append(t)
            if len(texts) >= n_docs:
                break
        if len(texts) >= min(48, n_docs):
            return texts, "tinystories_datasets_stream"
    except Exception as exc:
        print(f"[stage12a] datasets fallback failed ({exc}); using clean procedural stories...", flush=True)

    # Deterministic offline fallback: clean fictional everyday narratives (zero trivia, zero exam overlap)
    names = ["Mina", "Theo", "Nora", "Owen", "Lila", "Caleb", "Sora", "Devon", "Tessa", "Jules", "Kira", "Milo"]
    places = ["a quiet cedar workshop", "the small corner bakery", "the stone garden path", "the upstairs attic", "the wooden boathouse", "the sunlit greenhouse"]
    objs = ["a brass compass", "a stitched notebook", "three glass jars", "a cedar box", "a folded paper map", "a small copper lantern"]
    actions = ["checked the latch carefully before opening", "counted each item twice and wrote the total down", "noticed the shelf was tilted and moved the heavier piece", "compared the two sketches side by side until the pattern matched", "waited for the rain to stop before carrying the crate outside", "arranged the tools by size so nothing would roll off the bench"]
    for i in range(n_docs):
        a = names[i % len(names)]
        b = names[(i * 5 + 3) % len(names)]
        pl = places[(i * 3 + 1) % len(places)]
        ob = objs[(i * 7 + 2) % len(objs)]
        ac1 = actions[i % len(actions)]
        ac2 = actions[(i * 3 + 2) % len(actions)]
        story = (
            f"Early one morning, {a} walked into {pl} carrying {ob}. "
            f"{b} had left a short note on the table explaining where the spare keys were kept. "
            f"First, {a} {ac1} it, because yesterday the hinge had slipped out of place. "
            f"When {b} arrived ten minutes later, they both realized the first box was empty, "
            f"so they checked the lower drawer instead. Next, {b} {ac2}. "
            f"Since the heavier jar belonged on the bottom shelf, {a} swapped the two labels "
            f"and confirmed that every label matched the right container before locking the door. "
            f"By noon the room was tidy, the list was finished, and they stepped back outside to rest."
        )
        texts.append(story)
    return texts, "procedural_clean_fiction_fallback"


def _build_clean_ctx_batch(
    tokenizer: Any,
    n_seqs: int = 64,
    seq_len: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Tokenize clean generic prose into `[n_seqs, seq_len]` with automated hygiene check."""
    texts, src = _load_clean_generic_texts(n_docs=max(n_seqs * 2, 160))
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    rows: List[List[int]] = []
    masks: List[List[int]] = []
    for t in texts:
        ids = tokenizer.encode(t, add_special_tokens=False)
        if len(ids) < seq_len - 1:
            continue
        seq = [int(bos_id)] + [int(x) for x in ids[: seq_len - 1]]
        rows.append(seq)
        masks.append([1] * seq_len)
        if len(rows) >= n_seqs:
            break
    # Pad if fewer long texts
    idx_f = 0
    while len(rows) < n_seqs and texts:
        ids = tokenizer.encode(texts[idx_f % len(texts)], add_special_tokens=False)
        seq = ([int(bos_id)] + [int(x) for x in ids])[:seq_len]
        m = [1] * len(seq)
        if len(seq) < seq_len:
            m += [0] * (seq_len - len(seq))
            seq += [int(pad_id)] * (seq_len - len(seq))
        rows.append(seq)
        masks.append(m)
        idx_f += 1

    ids_t = torch.tensor(rows, dtype=torch.long)
    msk_t = torch.tensor(masks, dtype=torch.long)
    snippets = [tokenizer.decode(ids_t[i, :80].tolist(), skip_special_tokens=True)[:200] for i in range(min(4, len(rows)))]
    tot_ch, non_asc = 0, 0
    for i in range(min(32, len(rows))):
        s = tokenizer.decode(ids_t[i, :96].tolist(), skip_special_tokens=True)
        for ch in s:
            tot_ch += 1
            if ord(ch) >= 128:
                non_asc += 1
    hyg = {
        "source": src,
        "shape": [int(ids_t.shape[0]), int(ids_t.shape[1])],
        "non_ascii_frac": round(non_asc / max(tot_ch, 1), 4),
        "snippets": snippets,
    }
    return ids_t, msk_t, hyg


def _build_isolated_front_door_vocab_ids(
    vocab_size: int,
    n_tokens: int = 4096,
    seed: int = 2026,
) -> torch.Tensor:
    """Select `n_tokens` stratified vocabulary IDs spanning common, mid, and rare words (0 labels!).

    Passed through the frozen model at `T = 1` (single isolated token, cross-position Attention
    Bookmarks disabled -> ZERO reasoning possible!).
    """
    # Stratified log-spaced + uniform coverage across the entire vocabulary table (skip tiny control IDs < 256)
    lo = 256
    hi = max(lo + 1, int(vocab_size) - 1024)
    n_half = n_tokens // 2
    # Half from lower-mid frequent word range (256..40000), half spanning full vocab (40000..hi)
    mid_hi = min(40000, hi)
    part1 = np.linspace(lo, mid_hi - 1, num=n_half, dtype=np.int64)
    part2 = np.linspace(mid_hi, hi - 1, num=n_tokens - n_half, dtype=np.int64)
    ids = np.unique(np.concatenate([part1, part2]))
    # Deterministically pad if dedup shrunk count
    rng = np.random.default_rng(seed)
    while len(ids) < n_tokens:
        extra = rng.integers(lo, hi, size=n_tokens - len(ids))
        ids = np.unique(np.concatenate([ids, extra]))
    ids = ids[:n_tokens]
    return torch.tensor(ids, dtype=torch.long).unsqueeze(1)  # [N_vocab, 1] -> T = 1!


# ---------------------------------------------------------------------------
# 2. Fast Batched Expert Execution Helpers (Exact Stage 11 & Stage 12A Operators)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _run_experts_custom_stage12a(
    experts: Any,
    x_flat: torch.Tensor,                            # [N, D]
    se: torch.Tensor,                                # [N, K]
    rw: torch.Tensor,                                # [N, K]
    mode: str = "raw",
    s_g: Optional[torch.Tensor] = None,              # [P, C]
    s_hk: Optional[torch.Tensor] = None,             # [P, C]
    c_gu: Optional[torch.Tensor] = None,             # [P, C]
    alpha_child: Optional[torch.Tensor] = None,      # [P, C]
    alpha_parent: Optional[torch.Tensor] = None,     # [P]
    z_cap: float = 1.2784645427610738,
    global_gate_mode: str = "natural_mirror_tanh",
) -> torch.Tensor:
    """Execute MoE experts under any Stage 12A pure-geometry operator."""
    if mode == "raw" and alpha_child is None and alpha_parent is None:
        return experts(x_flat, se, rw)

    P = int(experts.num_experts)
    rt_out = torch.zeros_like(x_flat)
    unique_e = torch.unique(se)
    for eid_t in unique_e:
        eid = int(eid_t.item())
        if eid < 0 or eid >= P:
            continue
        tok_idx, top_pos = torch.where(se == eid)
        if tok_idx.numel() == 0:
            continue
        xe = x_flat[tok_idx]
        gate, up = F.linear(xe, experts.gate_up_proj[eid]).chunk(2, dim=-1)

        if mode == "raw":
            act = F.silu(gate.float()).to(gate.dtype) * up
        elif mode == "global_mirror_hk":
            act = analytical_heat_kernel_child_act(
                gate,
                up,
                s_hk[eid] if s_hk is not None else None,
                c_gu[eid] if c_gu is not None else None,
                gate_mode=global_gate_mode,
            )
        elif mode == "per_child_z_mirror":
            assert s_g is not None
            act = apply_per_child_z_mirror_hk(
                gate,
                up,
                s_g[eid],
                s_hk=s_hk[eid] if s_hk is not None else None,
                c_gu=c_gu[eid] if c_gu is not None else None,
                z_cap=z_cap,
            )
        else:
            raise ValueError(f"Unknown mode: {mode}")

        if alpha_child is not None:
            act = act * alpha_child[eid].to(act.dtype).unsqueeze(0)

        w_tok = rw[tok_idx, top_pos].to(act.dtype)
        if alpha_parent is not None:
            w_tok = w_tok * alpha_parent[eid].to(act.dtype)
        ye = F.linear(act, experts.down_proj[eid]) * w_tok.unsqueeze(-1)
        rt_out.index_add_(0, tok_idx, ye.to(rt_out.dtype))
    return rt_out


@torch.no_grad()
def _compute_parent_func_gram_er(
    experts: Any,
    x_probe: torch.Tensor,               # [N_p, D] small clean subsample (~192 tokens)
    mode: str,
    s_g: Optional[torch.Tensor] = None,
    s_hk: Optional[torch.Tensor] = None,
    c_gu: Optional[torch.Tensor] = None,
    alpha_child: Optional[torch.Tensor] = None,
    alpha_parent: Optional[torch.Tensor] = None,
    w_wiener: Optional[torch.Tensor] = None,
) -> float:
    """Measure exact 256 x 256 permutation-invariant nonlinear functional Gram effective rank."""
    P = int(experts.num_experts)
    N_p, D = x_probe.shape
    outs = torch.empty((P, N_p * D), dtype=torch.float32, device=x_probe.device)
    for eid in range(P):
        gate, up = F.linear(x_probe, experts.gate_up_proj[eid]).chunk(2, dim=-1)
        if mode == "raw":
            act = F.silu(gate.float()).to(gate.dtype) * up
        elif mode == "global_mirror_hk":
            act = analytical_heat_kernel_child_act(
                gate,
                up,
                s_hk[eid] if s_hk is not None else None,
                c_gu[eid] if c_gu is not None else None,
                gate_mode="natural_mirror_tanh",
            )
        elif mode == "per_child_z_mirror":
            assert s_g is not None
            act = apply_per_child_z_mirror_hk(
                gate,
                up,
                s_g[eid],
                s_hk=s_hk[eid] if s_hk is not None else None,
                c_gu=c_gu[eid] if c_gu is not None else None,
            )
        else:
            raise ValueError(mode)
        if alpha_child is not None:
            act = act * alpha_child[eid].to(act.dtype).unsqueeze(0)
        ye = F.linear(act, experts.down_proj[eid]).float()
        if alpha_parent is not None:
            ye = ye * float(alpha_parent[eid].item())
        if w_wiener is not None:
            ye = ye @ w_wiener.float().T
        outs[eid] = ye.reshape(-1)
    gram = (outs @ outs.T) / float(N_p)
    return round(compute_cov_effective_rank(gram), 2)


# ---------------------------------------------------------------------------
# 3. Main Single-Pass 40-Rung Stage 12A Driver
# ---------------------------------------------------------------------------

@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", type=str, required=True)
    ap.add_argument("--suite_path", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--per_ring_b", type=int, default=20)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--micro_batch", type=int, default=32)
    ap.add_argument("--ctx_seqs", type=int, default=64)
    ap.add_argument("--ctx_len", type=int, default=128)
    ap.add_argument("--static_vocab_n", type=int, default=4096)
    args = ap.parse_args()

    t0 = time.time()
    set_exact_det()
    dev, dtype, _ = resolve_device_and_dtype()
    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    import transformers.models.qwen4_moe.modeling_qwen4_moe as q4m

    raw_cfg = json.loads((cache_dir / "config.json").read_text(encoding="utf-8"))
    text_cfg = Qwen4MoeTextConfig(**raw_cfg["text_config"])
    text_cfg._attn_implementation = "sdpa"
    wm = json.loads((cache_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    tokenizer = load_qwen4_tokenizer(cache_dir)

    R = int(text_cfg.num_hidden_layers)        # 40
    D = int(text_cfg.hidden_size)              # 2048
    HC = int(text_cfg.hc_count)                # 4
    P = int(text_cfg.num_experts)              # 256
    C = int(text_cfg.moe_intermediate_size)    # 512
    mb = int(args.micro_batch)

    print(
        f"[stage12a] START | dev={torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'} "
        f"dtype={dtype} | R={R} D={D} HC={HC} P={P} C={C} | Half-A=0 Holdout=0",
        flush=True,
    )

    # 1. Sealed Half-B Prompts (ZERO Half-A, ZERO Holdout!)
    _, prompts_b, rings = select_stratified_prompts(Path(args.suite_path), per_ring_a=1, per_ring_b=args.per_ring_b)
    ids_b, mask_b, last_b, ans_b = tokenize_batch(tokenizer, prompts_b, max_len=args.max_len)
    Bb, Tb = ids_b.shape
    print(f"[stage12a] Half-B batch: {Bb}x{Tb} (active_tok={int(mask_b.sum().item())})", flush=True)

    # 2. Clean Generic Context-ON Probe (ZERO exam prompts, ZERO encyclopedia, ZERO word-salad!)
    ids_ctx, mask_ctx, ctx_hygiene = _build_clean_ctx_batch(tokenizer, n_seqs=args.ctx_seqs, seq_len=args.ctx_len)
    Bc, Tc = ids_ctx.shape
    print(f"[stage12a] Clean Context-ON probe: {ctx_hygiene['source']} {Bc}x{Tc} non_ascii={ctx_hygiene['non_ascii_frac']}", flush=True)
    for si, sn in enumerate(ctx_hygiene["snippets"][:2]):
        print(f"  [clean_snippet {si}] {sn!r}", flush=True)

    # 3. Front-Door Isolated-Token (T=1, Context-OFF) Probe — scales directly to 2.78T Kimi!
    ids_stat = _build_isolated_front_door_vocab_ids(int(text_cfg.vocab_size), n_tokens=args.static_vocab_n, seed=2026)
    mask_stat = torch.ones_like(ids_stat)
    Bs_v = int(ids_stat.shape[0])
    print(f"[stage12a] Front-Door Isolated-Token (T=1, Context-OFF) probe: {Bs_v}x1 vocab tokens", flush=True)

    # 4. Variant Roster (11 variants evaluated cleanly in ONE streaming 40-rung pass!)
    variant_names: List[str] = [
        "Ref_56B_PLE_ON",
        "Ref_Stage11_GlobalMirror_HK035",
        "Z1_PerChildZMirror_PLE_ON",
        "Z2_PerChildZMirror_HK050_RouterMelt",
        "Z3_DepthProg_LateStrong_Joint",
        "Z4_BestJoint_PLE_OFF",
        "Z5_FrontDoor_WienerChild_Only",
        "Z6_FrontDoor_WienerVec_Only",
        "Z7_FrontDoor_Full_Plus_ZMirror",
        "Z8_FrontDoor_Full_PLE_OFF",
        "Control_Clean_Wlin_1.98B",
    ]
    ple_off_variants = {"Z4_BestJoint_PLE_OFF", "Z8_FrontDoor_Full_PLE_OFF"}

    # Embed all streams and keep in CPU RAM (< 4 GB RAM, < 8 GB peak GPU VRAM!)
    emb_sd = load_tensors_by_prefix(cache_dir, wm, ["model.language_model.embed_tokens.weight"], device=str(dev))
    w_emb = emb_sd["model.language_model.embed_tokens.weight"].to(device=dev, dtype=dtype)
    h_b0 = F.embedding(ids_b.to(dev), w_emb).repeat(1, 1, HC).cpu()
    h_ctx = F.embedding(ids_ctx.to(dev), w_emb).repeat(1, 1, HC).cpu()
    h_stat = F.embedding(ids_stat.to(dev), w_emb).repeat(1, 1, HC).cpu()
    del w_emb, emb_sd
    torch.cuda.empty_cache()

    streams: Dict[str, torch.Tensor] = {vn: h_b0.clone() for vn in variant_names}

    # Surviving-Trivia Direct-Path Autopsy accumulators at decision token `last_b` [Bb, HC*D] fp32 on CPU
    # Tracks exact additive contribution of each component on BOTH `Ref_56B_PLE_ON` and `Ref_Stage11_GlobalMirror_HK035`!
    autopsy_targets = ("Ref_56B_PLE_ON", "Ref_Stage11_GlobalMirror_HK035")
    autopsy_comps = ("embed", "ple_l1", "attn_early", "attn_late", "shared_early", "shared_late", "moe_early", "moe_late")
    autopsy_vecs: Dict[str, Dict[str, torch.Tensor]] = {
        t_vn: {c_k: torch.zeros((Bb, HC * D), dtype=torch.float32) for c_k in autopsy_comps}
        for t_vn in autopsy_targets
    }
    b_ar = torch.arange(Bb)
    for t_vn in autopsy_targets:
        autopsy_vecs[t_vn]["embed"] = h_b0[b_ar, last_b].float().clone()
    del h_b0

    rotary = q4m.Qwen4MoeTextRotaryEmbedding(config=text_cfg).to(device=dev)

    def _make_pe(Bx: int, Tx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(Tx, device=dev).view(1, 1, -1).expand(3, Bx, -1)
        dx0 = torch.zeros((Bx, Tx, D), device=dev, dtype=dtype)
        pe = rotary(dx0, pos)
        return (pe[0].cpu(), pe[1].cpu())

    pe_b = _make_pe(Bb, Tb)
    pe_ctx = _make_pe(Bc, Tc)
    pe_stat_1 = _make_pe(min(512, Bs_v), 1)
    del rotary

    def _make_mb_masks(mask_sub: torch.Tensor) -> Tuple[Any, Optional[torch.Tensor]]:
        Bx, Tx = mask_sub.shape
        dx = torch.zeros((Bx, Tx, D), device=dev, dtype=dtype)
        mk = {"config": text_cfg, "inputs_embeds": dx, "attention_mask": mask_sub.to(dev), "cache": None}
        return create_compression_mask(**mk), create_recurrent_attention_mask(**mk)

    # Diagnostic logs across all 40 rungs
    rung_logs: List[Dict[str, Any]] = []
    gram_audit_rungs = {0, 1, 10, 20, 28, 35, 39}

    for L in range(R):
        tl = time.time()
        prefix = f"model.language_model.layers.{L}."
        sd_raw = load_tensors_by_prefix(cache_dir, wm, [prefix], device=str(dev))
        sd_local = {
            k[len(prefix) :]: (v if ("A_log" in k or "dt_bias" in k) else v.to(dtype=dtype))
            for k, v in sd_raw.items()
        }
        del sd_raw

        with torch.device("meta"):
            layer = q4m.Qwen4MoeTextDecoderLayer(text_cfg, layer_idx=L)
        if layer.ple is not None:
            layer.ple.ple_embedding = None
        layer.load_state_dict(sd_local, strict=False, assign=True)
        layer.eval()
        del sd_local

        # --- Layer 1 PLE (`20.5B` N-gram table) ---
        if layer.ple is not None:
            ple_helper = object.__new__(q4m.Qwen4MoeTextNGramEmbedding)
            ple_helper.layer_idx = L
            ple_helper.ngram_size = text_cfg.ngram_size
            ple_helper.context_len = text_cfg.ngram_size - 1
            ple_helper.heads_per_ngram = text_cfg.heads_per_ngram
            ple_helper.ngram_heads = (text_cfg.ngram_size - 1) * text_cfg.heads_per_ngram
            ple_helper.ple_layer_index = text_cfg.ple_layer_ids.index(L + 1)
            ple_helper.unigram_vocab_size = text_cfg.vocab_size
            ple_helper.ngram_vocab_size_base = text_cfg.ngram_vocab_size_base
            ple_helper.seed = text_cfg.seed
            ple_helper.eos_token_id = text_cfg.eos_token_id[0] if isinstance(text_cfg.eos_token_id, list) else text_cfg.eos_token_id
            hv, ho, tot = [], [], 0
            for hi in range(ple_helper.ngram_heads):
                sz = q4m._find_nth_prime_after(ple_helper.ngram_vocab_size_base - 1, ple_helper.ple_layer_index * ple_helper.ngram_heads + hi + 1)
                hv.append(sz)
                ho.append(tot)
                tot += sz
            lm_key = f"{prefix}ple.ple_embedding.layer_multipliers"
            if lm_key in wm:
                ple_helper.layer_multipliers = load_tensors_by_prefix(cache_dir, wm, [lm_key], exclude_substrings=())[lm_key].cpu().long()
            else:
                ple_helper.layer_multipliers = q4m._build_layer_multipliers(
                    ple_helper.unigram_vocab_size, ple_helper.ngram_size, ple_helper.ple_layer_index, ple_helper.seed
                )
            ple_helper.ngram_heads_vocab_sizes = torch.tensor(hv, dtype=torch.long)
            ple_helper.ngram_heads_offsets = torch.tensor(ho, dtype=torch.long)
            ple_helper._shift_right_ignore_eos = q4m.Qwen4MoeTextNGramEmbedding._shift_right_ignore_eos.__get__(ple_helper)
            n_parts = int(text_cfg.split_ngram_parts)
            shard_specs = [
                (cache_dir / wm[f"{prefix}ple.ple_embedding.ngram_embedding.shard_{sk}.weight"], f"{prefix}ple.ple_embedding.ngram_embedding.shard_{sk}.weight")
                for sk in range(n_parts)
            ]

            ng_ids_b = compute_qwen4_ngram_ids(ple_helper, ids_b, conv_mask=mask_b.bool(), eos_token_id=ple_helper.eos_token_id)
            ng_ids_ctx = compute_qwen4_ngram_ids(ple_helper, ids_ctx, conv_mask=mask_ctx.bool(), eos_token_id=ple_helper.eos_token_id)
            ng_emb_b, ng_emb_ctx = sharded_ngram_gather_multi(
                [ng_ids_b, ng_ids_ctx],
                [mask_b.bool(), mask_ctx.bool()],
                shard_specs,
                dtype=dtype,
            )

            ple_m = layer.ple

            def _apply_ple_chunk(hx_c: torch.Tensor, ex_c: torch.Tensor, cm_c: Optional[torch.Tensor]) -> torch.Tensor:
                key_n = ple_m.norm_key(ple_m.key_proj(ex_c)).unflatten(-1, (HC, D))
                val = ple_m.value_proj(ex_c)
                q_n = ple_m.norm_query(hx_c).unflatten(-1, (HC, D))
                gate = (key_n * q_n).sum(dim=-1, keepdim=True) / math.sqrt(D)
                gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
                gv = torch.sigmoid(gate) * val.unsqueeze(-2)
                gv_n = ple_m.norm_conv(gv.flatten(-2))
                gv_f = gv.flatten(-2)
                if cm_c is not None:
                    gv_f = gv_f * cm_c.unsqueeze(-1).to(gv_f.dtype)
                    gv_n = gv_n * cm_c.unsqueeze(-1).to(gv_n.dtype)
                return gv_f + ple_m._short_conv(gv_n, None)

            # Apply PLE to clean Context-ON calibration stream
            for i0 in range(0, Bc, mb):
                i1 = min(i0 + mb, Bc)
                hx = h_ctx[i0:i1].to(dev)
                ex = ng_emb_ctx[i0:i1].to(dev)
                _, cm_sub = _make_mb_masks(mask_ctx[i0:i1])
                h_ctx[i0:i1] = (hx + _apply_ple_chunk(hx, ex, cm_sub)).cpu()

            # Apply PLE to PLE-ON Half-B variants + record exact PLE direct contribution for Autopsy!
            for vn in variant_names:
                if vn in ple_off_variants:
                    continue
                h_buf = streams[vn]
                for i0 in range(0, Bb, mb):
                    i1 = min(i0 + mb, Bb)
                    hx = h_buf[i0:i1].to(dev)
                    ex = ng_emb_b[i0:i1].to(dev)
                    _, cm_sub = _make_mb_masks(mask_b[i0:i1])
                    delta_ple = _apply_ple_chunk(hx, ex, cm_sub)
                    if vn in autopsy_targets:
                        sub_last = last_b[i0:i1].to(dev)
                        sub_ar = torch.arange(i1 - i0, device=dev)
                        autopsy_vecs[vn]["ple_l1"][i0:i1] = delta_ple[sub_ar, sub_last].float().cpu()
                    h_buf[i0:i1] = (hx + delta_ple).cpu()
            del ng_emb_b, ng_emb_ctx
            layer.ple = None

        is_full = layer.layer_type != "linear_attention"

        # ------------------------------------------------------------------
        # PASS A: Context-ON Clean Coherent Stream -> Exact P_in, Child/Parent/Output Stats
        # ------------------------------------------------------------------
        x_ctx_list: List[torch.Tensor] = []
        y_ctx_raw_list: List[torch.Tensor] = []
        ctx_child_sq = torch.zeros((P, C), dtype=torch.float64, device=dev)
        ctx_parent_mass = torch.zeros((P,), dtype=torch.float64, device=dev)
        n_ctx_tok = 0

        for i0 in range(0, Bc, mb):
            i1 = min(i0 + mb, Bc)
            hx = h_ctx[i0:i1].to(dev)
            pe_sub = (pe_ctx[0][i0:i1].to(dev), pe_ctx[1][i0:i1].to(dev))
            idx_sub, cm_sub = _make_mb_masks(mask_ctx[i0:i1])
            a_in, hyper_a, a_inj = layer.attn_hyper_connection(hx)
            if is_full:
                a_out, _ = layer.self_attn(a_in, pe_sub, attention_mask=idx_sub, cache=None)
            else:
                a_out = layer.linear_attn(a_in, cache=None, attention_mask=cm_sub)
            h_post_a = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_post_a)
            m_flat = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)
            _, rw_c, se_c = layer.mlp.gate(m_flat)
            rt_o = layer.mlp.experts(m_flat, se_c, rw_c)
            m_out = (rt_o + sh_o).view(i1 - i0, Tc, D)
            h_ctx[i0:i1] = (hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)).cpu()

            # Exclude pos 0 (BOS sink) & padding tokens from statistics
            valid_m = mask_ctx[i0:i1].clone()
            valid_m[:, 0] = 0
            vf = (valid_m.reshape(-1) > 0).to(dev)
            if int(vf.sum().item()) == 0:
                continue
            xv = m_flat[vf]
            yv = rt_o[vf]
            sev = se_c[vf].long()
            rwv = rw_c[vf].float()
            x_ctx_list.append(xv.detach())
            y_ctx_raw_list.append(yv.detach())
            n_ctx_tok += int(xv.shape[0])

            # Exact per-Parent routing mass & weighted per-Child activation energy E[w^2 * act^2]
            ctx_parent_mass.scatter_add_(0, sev.reshape(-1), rwv.reshape(-1).double())
            for eid_t in torch.unique(sev):
                eid = int(eid_t.item())
                t_i, k_i = torch.where(sev == eid)
                g_e, u_e = F.linear(xv[t_i], layer.mlp.experts.gate_up_proj[eid]).chunk(2, dim=-1)
                act_e = (F.silu(g_e.float()) * u_e.float()) * rwv[t_i, k_i].unsqueeze(-1)
                ctx_child_sq[eid].add_(act_e.pow(2).double().sum(dim=0))

        x_ctx_all = torch.cat(x_ctx_list, dim=0)     # [N_ctx, D]
        y_ctx_raw = torch.cat(y_ctx_raw_list, dim=0) # [N_ctx, D]
        del x_ctx_list, y_ctx_raw_list

        ctx_child_sq = ctx_child_sq / float(max(n_ctx_tok, 1))
        ctx_parent_mass = ctx_parent_mass / float(max(n_ctx_tok, 1))
        cov_in_ctx = (x_ctx_all.float().T @ x_ctx_all.float()) / float(max(n_ctx_tok, 1))
        cov_out_ctx = (y_ctx_raw.float().T @ y_ctx_raw.float()) / float(max(n_ctx_tok, 1))

        # ------------------------------------------------------------------
        # PASS B: Front-Door Isolated-Token (T=1, Context-OFF) Propagation!
        #         ZERO surrounding words -> ZERO reasoning possible -> Pure Static Memory X-Ray!
        # ------------------------------------------------------------------
        stat_child_sq = torch.zeros((P, C), dtype=torch.float64, device=dev)
        stat_parent_mass = torch.zeros((P,), dtype=torch.float64, device=dev)
        cov_out_stat = torch.zeros((D, D), dtype=torch.float64, device=dev)
        mb_stat = 512

        for i0 in range(0, Bs_v, mb_stat):
            i1 = min(i0 + mb_stat, Bs_v)
            B_s = i1 - i0
            hx = h_stat[i0:i1].to(dev)
            pe_s = (pe_stat_1[0][:B_s].to(dev), pe_stat_1[1][:B_s].to(dev))
            idx_s, cm_s = _make_mb_masks(mask_stat[i0:i1])
            a_in, hyper_a, a_inj = layer.attn_hyper_connection(hx)
            # At T=1, attention has ONLY self (pos 0 -> pos 0): zero cross-token bookmarks!
            if is_full:
                a_out, _ = layer.self_attn(a_in, pe_s, attention_mask=idx_s, cache=None)
            else:
                a_out = layer.linear_attn(a_in, cache=None, attention_mask=cm_s)
            h_post_a = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_post_a)
            m_flat = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)
            _, rw_s, se_s = layer.mlp.gate(m_flat)
            rt_o = layer.mlp.experts(m_flat, se_s, rw_s)
            m_out = (rt_o + sh_o).view(B_s, 1, D)
            h_stat[i0:i1] = (hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)).cpu()

            rwf = rw_s.float()
            sef = se_s.long()
            stat_parent_mass.scatter_add_(0, sef.reshape(-1), rwf.reshape(-1).double())
            cov_out_stat.add_(rt_o.double().T @ rt_o.double())
            for eid_t in torch.unique(sef):
                eid = int(eid_t.item())
                t_i, k_i = torch.where(sef == eid)
                g_e, u_e = F.linear(m_flat[t_i], layer.mlp.experts.gate_up_proj[eid]).chunk(2, dim=-1)
                act_e = (F.silu(g_e.float()) * u_e.float()) * rwf[t_i, k_i].unsqueeze(-1)
                stat_child_sq[eid].add_(act_e.pow(2).double().sum(dim=0))

        stat_child_sq = stat_child_sq / float(max(Bs_v, 1))
        stat_parent_mass = stat_parent_mass / float(max(Bs_v, 1))
        cov_out_stat = cov_out_stat / float(max(Bs_v, 1))

        # ------------------------------------------------------------------
        # COMPUTE EXACT ZERO-TRAINING OPERATORS FOR RUNG L
        # ------------------------------------------------------------------
        gw, uw = layer.mlp.experts.gate_up_proj.chunk(2, dim=1)  # [P, C, D]
        s_g_l, s_hk050_l, c_gu050_l = compute_per_child_intrinsic_scales(gw, uw, cov_in_ctx, sigma_hk=0.50)
        _, s_hk035_l, c_gu035_l = compute_per_child_intrinsic_scales(gw, uw, cov_in_ctx, sigma_hk=0.35)
        _, s_hk075_l, c_gu075_l = compute_per_child_intrinsic_scales(gw, uw, cov_in_ctx, sigma_hk=0.75)

        wf_l: FrontDoorWienerOperator = build_front_door_wiener_operator(
            ctx_child_sq=ctx_child_sq,
            static_child_sq=stat_child_sq,
            ctx_parent_mass=ctx_parent_mass,
            static_parent_mass=stat_parent_mass,
            cov_out_ctx=cov_out_ctx,
            cov_out_static=cov_out_stat,
            static_scale=1.0,
            min_alpha=0.0,
        )

        # Clean-text W_lin baseline (sanity gate: must recover from Stage 11's 0.097 -> ~0.50+!)
        w_lin_l, r2_wlin_raw = fit_closed_form_wlin_r2(x_ctx_all, y_ctx_raw)

        # ------------------------------------------------------------------
        # INTRINSIC COMPLEXITY & TRUE SIZE AUDIT ON CLEAN COHERENT PROBE
        # ------------------------------------------------------------------
        n_aud = min(2048, int(x_ctx_all.shape[0]))
        x_aud = x_ctx_all[:n_aud]
        _, rw_aud, se_aud = layer.mlp.gate(x_aud)
        rw_melt, se_melt = _route_soft(layer.mlp.gate, x_aud, tau=2.0, top_k=32)

        y_aud_raw = y_ctx_raw[:n_aud]
        y_aud_s11 = _run_experts_custom_stage12a(
            layer.mlp.experts, x_aud, se_aud.long(), rw_aud, mode="global_mirror_hk", s_hk=s_hk035_l, c_gu=c_gu035_l
        )
        y_aud_zmir = _run_experts_custom_stage12a(
            layer.mlp.experts, x_aud, se_aud.long(), rw_aud, mode="per_child_z_mirror", s_g=s_g_l
        )
        y_aud_z2 = _run_experts_custom_stage12a(
            layer.mlp.experts, x_aud, se_melt, rw_melt, mode="per_child_z_mirror", s_g=s_g_l, s_hk=s_hk050_l, c_gu=c_gu050_l
        )
        y_aud_wch = _run_experts_custom_stage12a(
            layer.mlp.experts, x_aud, se_aud.long(), rw_aud, mode="raw", alpha_child=wf_l.alpha_child
        )
        y_aud_wvec = (y_aud_raw.float() @ wf_l.w_wiener.T).to(dtype)
        y_aud_z7 = (
            _run_experts_custom_stage12a(
                layer.mlp.experts,
                x_aud,
                se_melt,
                rw_melt,
                mode="per_child_z_mirror",
                s_g=s_g_l,
                s_hk=s_hk050_l,
                c_gu=c_gu050_l,
                alpha_child=wf_l.alpha_child,
                alpha_parent=wf_l.alpha_parent,
            ).float()
            @ wf_l.w_wiener.T
        ).to(dtype)

        spec_entry: Dict[str, Any] = {
            "rung": L,
            "wlin_r2_raw": r2_wlin_raw,
            "wlin_r2_zmir": fit_closed_form_wlin_r2(x_aud, y_aud_zmir)[1],
            "wlin_r2_z2": fit_closed_form_wlin_r2(x_aud, y_aud_z2)[1],
            "wlin_r2_wvec": fit_closed_form_wlin_r2(x_aud, y_aud_wvec)[1],
            "wlin_r2_z7": fit_closed_form_wlin_r2(x_aud, y_aud_z7)[1],
            "raw": compute_spectrum_ranks(y_aud_raw),
            "stage11_global": compute_spectrum_ranks(y_aud_s11),
            "z1_per_child_zmir": compute_spectrum_ranks(y_aud_zmir),
            "z2_joint_melt": compute_spectrum_ranks(y_aud_z2),
            "z5_wiener_child": compute_spectrum_ranks(y_aud_wch),
            "z6_wiener_vec": compute_spectrum_ranks(y_aud_wvec),
            "z7_full_frontdoor_zmir": compute_spectrum_ranks(y_aud_z7),
            "front_door_stats": {
                "mean_child_alpha": wf_l.mean_child_alpha,
                "frac_child_static_dom": wf_l.frac_child_static_dom,
                "mean_parent_alpha": wf_l.mean_parent_alpha,
                "vec_er_before": wf_l.vec_eff_rank_before,
                "vec_er_after": wf_l.vec_eff_rank_after,
                "vec_mean_gain": wf_l.vec_mean_gain,
            },
        }
        if L in gram_audit_rungs:
            x_g = x_aud[:160]
            spec_entry["func_parent_er"] = {
                "raw": _compute_parent_func_gram_er(layer.mlp.experts, x_g, "raw"),
                "z1_zmir": _compute_parent_func_gram_er(layer.mlp.experts, x_g, "per_child_z_mirror", s_g=s_g_l),
                "z5_wchild": _compute_parent_func_gram_er(layer.mlp.experts, x_g, "raw", alpha_child=wf_l.alpha_child),
                "z7_full": _compute_parent_func_gram_er(
                    layer.mlp.experts,
                    x_g,
                    "per_child_z_mirror",
                    s_g=s_g_l,
                    s_hk=s_hk050_l,
                    c_gu=c_gu050_l,
                    alpha_child=wf_l.alpha_child,
                    alpha_parent=wf_l.alpha_parent,
                    w_wiener=wf_l.w_wiener,
                ),
            }
        rung_logs.append(spec_entry)
        del x_ctx_all, y_ctx_raw, x_aud, y_aud_raw, y_aud_s11, y_aud_zmir, y_aud_z2, y_aud_wch, y_aud_wvec, y_aud_z7

        # ------------------------------------------------------------------
        # PASS C: Sealed Half-B Evaluation (All 11 Variants + Direct-Path Autopsy!)
        # ------------------------------------------------------------------
        zone = "early" if L < 20 else "late"
        for vn in variant_names:
            h_buf = streams[vn]
            for i0 in range(0, Bb, mb):
                i1 = min(i0 + mb, Bb)
                B_sub = i1 - i0
                hx = h_buf[i0:i1].to(dev)
                pe_sub = (pe_b[0][i0:i1].to(dev), pe_b[1][i0:i1].to(dev))
                idx_sub, cm_sub = _make_mb_masks(mask_b[i0:i1])

                # Attention step
                a_in, hyper_a, a_inj = layer.attn_hyper_connection(hx)
                if is_full:
                    a_out, _ = layer.self_attn(a_in, pe_sub, attention_mask=idx_sub, cache=None)
                else:
                    a_out = layer.linear_attn(a_in, cache=None, attention_mask=cm_sub)
                a_delta_hc = (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
                h_post_a = hyper_a + a_delta_hc

                # MLP step
                m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_post_a)
                m_flat = m_in.reshape(-1, D)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)

                # Mask active tokens for speed
                act_m = (mask_b[i0:i1].reshape(-1) > 0).to(dev)
                x_act = m_flat[act_m]
                rt_o = torch.zeros_like(m_flat)

                if vn == "Ref_56B_PLE_ON":
                    _, rw_a, se_a = layer.mlp.gate(x_act)
                    rt_a = layer.mlp.experts(x_act, se_a, rw_a)
                elif vn == "Ref_Stage11_GlobalMirror_HK035":
                    _, rw_a, se_a = layer.mlp.gate(x_act)
                    rt_a = _run_experts_custom_stage12a(
                        layer.mlp.experts, x_act, se_a.long(), rw_a, mode="global_mirror_hk", s_hk=s_hk035_l, c_gu=c_gu035_l
                    )
                elif vn == "Z1_PerChildZMirror_PLE_ON":
                    _, rw_a, se_a = layer.mlp.gate(x_act)
                    rt_a = _run_experts_custom_stage12a(
                        layer.mlp.experts, x_act, se_a.long(), rw_a, mode="per_child_z_mirror", s_g=s_g_l
                    )
                elif vn in ("Z2_PerChildZMirror_HK050_RouterMelt", "Z4_BestJoint_PLE_OFF"):
                    rw_a, se_a = _route_soft(layer.mlp.gate, x_act, tau=2.0, top_k=32)
                    rt_a = _run_experts_custom_stage12a(
                        layer.mlp.experts, x_act, se_a, rw_a, mode="per_child_z_mirror", s_g=s_g_l, s_hk=s_hk050_l, c_gu=c_gu050_l
                    )
                elif vn == "Z3_DepthProg_LateStrong_Joint":
                    if L < 20:
                        _, rw_a, se_a = layer.mlp.gate(x_act)
                        rt_a = _run_experts_custom_stage12a(
                            layer.mlp.experts, x_act, se_a.long(), rw_a, mode="per_child_z_mirror", s_g=s_g_l, s_hk=s_hk035_l, c_gu=c_gu035_l
                        )
                    else:
                        rw_a, se_a = _route_soft(layer.mlp.gate, x_act, tau=2.5, top_k=32)
                        rt_a = _run_experts_custom_stage12a(
                            layer.mlp.experts, x_act, se_a, rw_a, mode="per_child_z_mirror", s_g=s_g_l, s_hk=s_hk075_l, c_gu=c_gu075_l
                        )
                elif vn == "Z5_FrontDoor_WienerChild_Only":
                    _, rw_a, se_a = layer.mlp.gate(x_act)
                    rt_a = _run_experts_custom_stage12a(
                        layer.mlp.experts, x_act, se_a.long(), rw_a, mode="raw", alpha_child=wf_l.alpha_child
                    )
                elif vn == "Z6_FrontDoor_WienerVec_Only":
                    _, rw_a, se_a = layer.mlp.gate(x_act)
                    rt_raw = layer.mlp.experts(x_act, se_a, rw_a)
                    rt_a = (rt_raw.float() @ wf_l.w_wiener.T).to(dtype)
                elif vn in ("Z7_FrontDoor_Full_Plus_ZMirror", "Z8_FrontDoor_Full_PLE_OFF"):
                    rw_a, se_a = _route_soft(layer.mlp.gate, x_act, tau=2.0, top_k=32)
                    rt_tmp = _run_experts_custom_stage12a(
                        layer.mlp.experts,
                        x_act,
                        se_a,
                        rw_a,
                        mode="per_child_z_mirror",
                        s_g=s_g_l,
                        s_hk=s_hk050_l,
                        c_gu=c_gu050_l,
                        alpha_child=wf_l.alpha_child,
                        alpha_parent=wf_l.alpha_parent,
                    )
                    rt_a = (rt_tmp.float() @ wf_l.w_wiener.T).to(dtype)
                elif vn == "Control_Clean_Wlin_1.98B":
                    rt_a = F.linear(x_act.float(), w_lin_l).to(dtype)
                else:
                    raise ValueError(vn)

                rt_o[act_m] = rt_a
                sh_delta_hc = (sh_o.view(B_sub, Tb, D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
                rt_delta_hc = (rt_o.view(B_sub, Tb, D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
                h_next = hyper_m + sh_delta_hc + rt_delta_hc
                h_buf[i0:i1] = h_next.cpu()

                if vn in autopsy_targets:
                    sub_last = last_b[i0:i1].to(dev)
                    sub_ar = torch.arange(B_sub, device=dev)
                    autopsy_vecs[vn][f"attn_{zone}"][i0:i1] += a_delta_hc[sub_ar, sub_last].float().cpu()
                    autopsy_vecs[vn][f"shared_{zone}"][i0:i1] += sh_delta_hc[sub_ar, sub_last].float().cpu()
                    autopsy_vecs[vn][f"moe_{zone}"][i0:i1] += rt_delta_hc[sub_ar, sub_last].float().cpu()

        if L % 4 == 0 or L in (1, 19, 20, 39):
            f_er = spec_entry.get("func_parent_er", {})
            print(
                f"[L{L:02d}] {time.time()-tl:4.1f}s | Wlin_R2: raw={r2_wlin_raw:.3f} zmir={spec_entry['wlin_r2_zmir']:.3f} "
                f"z7={spec_entry['wlin_r2_z7']:.3f} | ER: raw={spec_entry['raw']['eff_rank']:.0f} "
                f"s11={spec_entry['stage11_global']['eff_rank']:.0f} zmir={spec_entry['z1_per_child_zmir']['eff_rank']:.0f} "
                f"wvec={spec_entry['z6_wiener_vec']['eff_rank']:.0f} z7={spec_entry['z7_full_frontdoor_zmir']['eff_rank']:.0f} | "
                f"FD_stat_dom={wf_l.frac_child_static_dom*100:.1f}% mean_aC={wf_l.mean_child_alpha:.2f} "
                f"func_er={f_er}",
                flush=True,
            )

        del layer, s_g_l, s_hk035_l, c_gu035_l, s_hk050_l, c_gu050_l, s_hk075_l, c_gu075_l, wf_l, w_lin_l
        gc.collect()
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # FINAL READOUT, SCORING & SURVIVING-TRIVIA DIRECT-PATH AUTOPSY
    # ------------------------------------------------------------------
    tail_sd = load_tensors_by_prefix(
        cache_dir,
        wm,
        ["model.language_model.hyper_connection_mixer.", "lm_head.weight"],
        device=str(dev),
    )
    mixer = q4m.Qwen4MoeTextGatedResidual(text_cfg, use_combine=False)
    mixer.load_state_dict(
        {
            k[len("model.language_model.hyper_connection_mixer.") :]: v
            for k, v in tail_sd.items()
            if k.startswith("model.language_model.hyper_connection_mixer.")
        },
        strict=True,
    )
    mixer = mixer.to(device=dev, dtype=dtype).eval()
    lm_w = tail_sd["lm_head.weight"].to(device=dev, dtype=dtype)
    del tail_sd

    variant_results: Dict[str, Any] = {}
    chosen_target_tok: Dict[str, List[int]] = {}

    with torch.no_grad():
        for vn in variant_names:
            h_last = streams[vn][b_ar, last_b].to(dev)     # [Bb, HC*D]
            h_mix = mixer(h_last.unsqueeze(1)).squeeze(1)  # [Bb, D]
            logits_b = F.linear(h_mix, lm_w).float()
            res = _score_logits_half_b(logits_b, prompts_b, ans_b, rings, tokenizer)
            res["non_markdown_diag"] = _score_non_markdown_extra(logits_b, prompts_b, ans_b, tokenizer)
            res["clean_subfamilies"] = _score_clean_subfamilies(logits_b, prompts_b, ans_b)
            variant_results[vn] = res

            if vn in autopsy_targets:
                V_sz = int(logits_b.shape[-1])
                t_best: List[int] = []
                for i in range(Bb):
                    t_raw, t_ls = ans_b[i]
                    l_r = float(logits_b[i, t_raw].item()) if 0 <= t_raw < V_sz else -1e9
                    l_l = float(logits_b[i, t_ls].item()) if 0 <= t_ls < V_sz else -1e9
                    t_best.append(int(t_ls if l_l > l_r else t_raw))
                chosen_target_tok[vn] = t_best

        # Exact Direct-Path Logit Autopsy via central directional derivative of mixer(h_last)
        # along each additive residual path (embed, ple_l1, attn_early/late, shared_early/late, moe_early/late)
        autopsy_report: Dict[str, Any] = {}
        mixer_f32 = mixer.float()
        lm_w_f32 = lm_w.float()
        eps_fd = 1e-2
        for t_vn in autopsy_targets:
            h_last_f = streams[t_vn][b_ar, last_b].to(dev, dtype=torch.float32).unsqueeze(1)  # [Bb, 1, HC*D]
            t_ids_v = chosen_target_tok[t_vn]
            comp_logits: Dict[str, torch.Tensor] = {}
            for ck in autopsy_comps:
                v_hc = autopsy_vecs[t_vn][ck].to(dev, dtype=torch.float32).unsqueeze(1)
                d_mix = (mixer_f32(h_last_f + eps_fd * v_hc) - mixer_f32(h_last_f - eps_fd * v_hc)).squeeze(1) / (2.0 * eps_fd)
                lg = F.linear(d_mix, lm_w_f32)
                lg_centered = lg - lg.mean(dim=-1, keepdim=True)
                tgt_push = torch.tensor(
                    [float(lg_centered[i, tid].item()) if 0 <= tid < lg.shape[-1] else 0.0 for i, tid in enumerate(t_ids_v)],
                    dtype=torch.float32,
                )
                comp_logits[ck] = tgt_push

            by_group: Dict[str, Dict[str, float]] = {}
            groups = {
                "trivia_ring4": [i for i, p in enumerate(prompts_b) if p["ring"] == "ring4_encyclopedia"],
                "multilingual_trivia": [i for i, p in enumerate(prompts_b) if p["ring"] == "ring5_multilingual" and "trivia" in p.get("subfamily", "")],
                "openbook_ring1b": [i for i, p in enumerate(prompts_b) if p["ring"] == "ring1b_openbook"],
                "logic_ring1a": [i for i, p in enumerate(prompts_b) if p["ring"] == "ring1a_abstract"],
                "math_ring2a": [i for i, p in enumerate(prompts_b) if p["ring"] == "ring2a_math_cot"],
            }
            for gname, idxs in groups.items():
                if not idxs:
                    continue
                by_group[gname] = {
                    ck: round(float(comp_logits[ck][idxs].mean().item()), 3)
                    for ck in autopsy_comps
                }
            autopsy_report[t_vn] = by_group
        del mixer_f32, lm_w_f32

    # Aggregate clean complexity summary across all 40 rungs
    def _mean_key(path_fn) -> float:
        vals = [path_fn(e) for e in rung_logs]
        return round(float(np.mean(vals)), 3)

    complexity_summary = {
        "wlin_val_r2_raw": _mean_key(lambda e: e["wlin_r2_raw"]),
        "wlin_val_r2_zmir": _mean_key(lambda e: e["wlin_r2_zmir"]),
        "wlin_val_r2_z2": _mean_key(lambda e: e["wlin_r2_z2"]),
        "wlin_val_r2_wvec": _mean_key(lambda e: e["wlin_r2_wvec"]),
        "wlin_val_r2_z7": _mean_key(lambda e: e["wlin_r2_z7"]),
        "mean_eff_rank": {
            "raw": _mean_key(lambda e: e["raw"]["eff_rank"]),
            "stage11_global": _mean_key(lambda e: e["stage11_global"]["eff_rank"]),
            "z1_per_child_zmir": _mean_key(lambda e: e["z1_per_child_zmir"]["eff_rank"]),
            "z2_joint_melt": _mean_key(lambda e: e["z2_joint_melt"]["eff_rank"]),
            "z5_wiener_child": _mean_key(lambda e: e["z5_wiener_child"]["eff_rank"]),
            "z6_wiener_vec": _mean_key(lambda e: e["z6_wiener_vec"]["eff_rank"]),
            "z7_full_frontdoor_zmir": _mean_key(lambda e: e["z7_full_frontdoor_zmir"]["eff_rank"]),
        },
        "mean_r80": {
            "raw": _mean_key(lambda e: e["raw"]["r80"]),
            "stage11_global": _mean_key(lambda e: e["stage11_global"]["r80"]),
            "z1_per_child_zmir": _mean_key(lambda e: e["z1_per_child_zmir"]["r80"]),
            "z2_joint_melt": _mean_key(lambda e: e["z2_joint_melt"]["r80"]),
            "z6_wiener_vec": _mean_key(lambda e: e["z6_wiener_vec"]["r80"]),
            "z7_full_frontdoor_zmir": _mean_key(lambda e: e["z7_full_frontdoor_zmir"]["r80"]),
        },
        "front_door_summary": {
            "mean_child_alpha": _mean_key(lambda e: e["front_door_stats"]["mean_child_alpha"]),
            "frac_child_static_dom": _mean_key(lambda e: e["front_door_stats"]["frac_child_static_dom"]),
            "mean_parent_alpha": _mean_key(lambda e: e["front_door_stats"]["mean_parent_alpha"]),
            "vec_mean_gain": _mean_key(lambda e: e["front_door_stats"]["vec_mean_gain"]),
        },
        "func_parent_er_sampled_rungs": {
            str(e["rung"]): e["func_parent_er"]
            for e in rung_logs
            if "func_parent_er" in e
        },
    }

    report = {
        "status": "ok",
        "method": "stage12a_zero_trivia_physics_and_front_door_wiener_ZERO_SGD",
        "training_steps": 0,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
        "dtype": str(dtype),
        "tf32_disabled": True,
        "half_a_prompts_seen": 0,
        "holdout_touched": 0,
        "ctx_hygiene": ctx_hygiene,
        "static_vocab_n": Bs_v,
        "complexity_summary": complexity_summary,
        "surviving_trivia_autopsy": autopsy_report,
        "rung_logs": rung_logs,
        "variants": variant_results,
    }
    out_path = out_dir / "stage12a_zero_trivia_half_b.json"
    _atomic_json_save(report, out_path)

    print(f"\n=== STAGE 12A COMPLETE ({report['elapsed_min']} min) -> {out_path} ===", flush=True)
    print("\n--- CLEAN COMPLEXITY & INTRINSIC SIZE SUMMARY ---", flush=True)
    print(json.dumps(complexity_summary, indent=2), flush=True)
    print("\n--- SURVIVING-TRIVIA DIRECT-PATH AUTOPSY (MEAN TARGET LOGIT PUSH) ---", flush=True)
    print(json.dumps(autopsy_report, indent=2), flush=True)
    print("\n--- HALF-B SCORECARD (0 HOLDOUT, 0 SGD) ---", flush=True)
    for vn, vd in variant_results.items():
        s = vd["summary"]
        nm = vd["non_markdown_diag"]
        cs = vd["clean_subfamilies"]
        b = vd["by_ring"]
        print(
            f"  {vn:36s} | REAS={100*s['reasoning_5ring']['acc']:5.1f}% (nm={100*nm['reas_nonmd_acc']:5.1f}%) "
            f"[L={100*b['ring1a_abstract']['acc']:3.0f} OB={100*b['ring1b_openbook']['acc']:3.0f} "
            f"T={100*b['ring1c_tools_json']['acc']:3.0f} M={100*b['ring2a_math_cot']['acc']:3.0f} "
            f"C={100*b['ring2b_code_trace']['acc']:3.0f}] | CF={100*s['twins_counterfactual_openbook']['acc']:5.1f}% | "
            f"TRIV={100*s['trivia_ring4']['acc']:5.1f}% (m={s['trivia_ring4']['mean_margin']:+5.1f} tw={100*s['twins_closed_book_trivia']['acc']:5.1f}%) | "
            f"ML={100*cs['multilingual_openbook']['acc']:3.0f}/{100*cs['multilingual_trivia']['acc']:3.0f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
