#!/usr/bin/env python3
"""Fast Modal GPU runner for `Qwen/Qwen4-35B-A3B` Attention-Steered Parent->Child Lab.

Ironclad Budget Safety:
  - Queries live `modal billing summary --json` before every run.
  - Hard stops at $28.00 / $30.00 monthly free credits ($2.00 safety buffer; $0.00 card charge).
  - Caches `Qwen/Qwen4-35B-A3B` once on persistent Volume `qwen4-35b-cache` via cheap CPU + hf_transfer (~$0.02).
  - Runs Stage 1 (Blind Half-A Attention-Bookmark Probe + Half-B 56B vs 35B PLE-Off) ->
    Stage 2 (Blind Coupled Core Lock) -> Stage 3 (Full 40-Layer End-to-End Half-B Eval)
    on `H200` / `H100` / `A100-80GB` (~3-5 min total, ~$0.25-$0.40) and returns all results locally!
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import modal

LAB_DIR = Path(__file__).resolve().parent
_PARENTS = LAB_DIR.parents
REPO_ROOT = _PARENTS[1] if len(_PARENTS) > 1 else LAB_DIR
MODAL_BIN = REPO_ROOT / "research" / "clean" / "curves" / ".venv" / "bin" / "modal"
SUITE_PATH = REPO_ROOT / "research" / "kimi_k31_lab" / "out" / "master_probe_atlas_v1" / "master_probe_suite.json"
OUT_LOCAL = LAB_DIR / "out"

VOLUME_NAME = "qwen4-35b-cache"
CACHE_MOUNT = "/cache"
MODEL_DIR = f"{CACHE_MOUNT}/qwen4_35b_a3b"
OUT_REMOTE = f"{CACHE_MOUNT}/out"

HARD_CAP_USD = 28.00

app = modal.App("qwen4-35b-bookmark-lab")
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

qwen4_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch",
        "numpy",
        "safetensors",
        "transformers==5.27.0",
        "flash-linear-attention",
        "einops",
        "huggingface_hub",
        "hf_transfer",
        "tiktoken",
        "blobfile",
        "xgrammar",
    )
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
)
_HF_SECRETS = []
if modal.is_local():
    _hf_tok = os.environ.get("HUGGINGFACE_API_TOKEN") or os.environ.get("HF_TOKEN")
    if _hf_tok:
        _HF_SECRETS.append(modal.Secret.from_dict({"HF_TOKEN": _hf_tok}))
    qwen4_image = (
        qwen4_image.add_local_dir(
            str(LAB_DIR / "geometry_canvas"),
            remote_path="/workspace/geometry_canvas",
            ignore=["**/__pycache__", "*.pyc"],
        )
        .add_local_file(
            str(SUITE_PATH),
            remote_path="/workspace/master_probe_suite.json",
        )
    )


def _query_modal_credits() -> Dict[str, float]:
    """Query live Modal credit balance accurately via `adjustments.credits` (not raw metered storage/egress)."""
    bin_path = str(MODAL_BIN) if MODAL_BIN.exists() else "modal"
    proc = subprocess.run([bin_path, "billing", "summary", "--json"], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"modal billing summary failed: {proc.stderr.strip()}")
    data = json.loads(proc.stdout)
    metered = float(data.get("metered_cost", data.get("total_cost", 0.0)) or 0.0)
    billed = float(data.get("billed_cost", 0.0) or 0.0)
    adj = data.get("adjustments") or {}
    if "credits" in adj:
        credits_used = abs(float(adj["credits"] or 0.0))
    else:
        ephem = (data.get("metered_cost_breakdown") or {}).get("ephemeral_apps")
        credits_used = float(ephem) if ephem is not None else metered
    remaining = max(0.0, 30.0 - credits_used)
    return {
        "metered": round(metered, 4),
        "credits_used": round(credits_used, 4),
        "credits_remaining": round(remaining, 4),
        "billed": round(billed, 4),
    }


def _check_budget_guard(tag: str = "pre-run") -> Dict[str, float]:
    info = _query_modal_credits()
    print(
        f"[modal-budget:{tag}] credits_used=${info['credits_used']:.2f} / $30.00 | "
        f"credits_remaining=${info['credits_remaining']:.2f} | billed=${info['billed']:.2f}",
        flush=True,
    )
    if info["billed"] > 0.01:
        raise RuntimeError(f"HARD STOP: billed_cost=${info['billed']:.2f} > $0.00! Refusing to touch card.")
    if info["credits_used"] >= HARD_CAP_USD:
        raise RuntimeError(f"HARD STOP: credits_used=${info['credits_used']:.2f} >= ${HARD_CAP_USD:.2f} safety cap.")
    return info


def _log_modal_spend(mode: str, before: Dict[str, float], after: Dict[str, float], elapsed_min: float) -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    entry = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "mode": mode,
        "elapsed_min": elapsed_min,
        "credits_used_before": before["credits_used"],
        "credits_used_after": after["credits_used"],
        "delta_usd": round(after["credits_used"] - before["credits_used"], 4),
        "credits_remaining_after": after["credits_remaining"],
    }
    log_p = OUT_LOCAL / "modal_spend_log.jsonl"
    with log_p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    print(
        f"[modal-budget:post-run] mode={mode} | run_delta=${entry['delta_usd']:.2f} | "
        f"credits_remaining=${entry['credits_remaining_after']:.2f} (logged to {log_p})",
        flush=True,
    )


@app.function(
    image=qwen4_image,
    volumes={CACHE_MOUNT: vol},
    secrets=_HF_SECRETS,
    cpu=8.0,
    memory=16384,
    timeout=1200,
)
def cache_qwen4_weights(repo_id: str = "Qwen/Qwen4-35B-A3B") -> Dict[str, Any]:
    """Cheap CPU + 10Gbps hf_transfer one-time cache of Qwen4-35B-A3B onto persistent Modal Volume."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from huggingface_hub import hf_hub_download

    t0 = time.time()
    cache = Path(MODEL_DIR)
    cache.mkdir(parents=True, exist_ok=True)
    meta_files = [
        "config.json",
        "tokenizer_config.json",
        "tiktoken.model",
        "tokenization_qwen4.py",
        "encoding_qwen4.py",
        "tokenizer-compat/tokenizer.json",
        "tokenizer-compat/tokenizer_config.json",
        "tokenizer-compat/chat_template.jinja",
        "tokenizer-compat/vocab.json",
        "tokenizer-compat/merges.txt",
        "model.safetensors.index.json",
    ]
    for fn in meta_files:
        try:
            hf_hub_download(repo_id=repo_id, filename=fn, local_dir=str(cache))
        except Exception as e:
            print(f"[cache] skip {fn}: {e}", flush=True)

    idx = json.loads((cache / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    needed = sorted({sh for k, sh in wm.items() if k.startswith("model.language_model.") or k == "lm_head.weight"})
    missing = [sh for sh in needed if not (cache / sh).exists()]
    print(f"[cache] {repo_id}: {len(needed)-len(missing)}/{len(needed)} cached, downloading {len(missing)} shards...", flush=True)

    def _dl(sh: str) -> str:
        ts = time.time()
        hf_hub_download(repo_id=repo_id, filename=sh, local_dir=str(cache))
        sz = (cache / sh).stat().st_size / 1e9
        return f"{sh} ({sz:.2f} GB) in {time.time()-ts:.1f}s"

    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_dl, sh) for sh in missing]
        for i, f in enumerate(as_completed(futs), 1):
            print(f"  [{i}/{len(missing)}] {f.result()} (elapsed {time.time()-t0:.0f}s)", flush=True)

    vol.commit()
    have = sum((cache / sh).exists() for sh in needed)
    return {"status": "ok", "shards_ready": have, "shards_total": len(needed), "elapsed_sec": round(time.time() - t0, 1)}


def _run_pipeline_impl(per_ring_a: int, per_ring_b: int, max_len: int, micro_batch: int, skip_stage1: bool = False) -> Dict[str, Any]:
    """Run Stage 1 -> Stage 2 -> Stage 3 (or Stage 2->3 only) inside GPU container."""
    t0 = time.time()
    out_dir = Path(OUT_REMOTE)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = "/workspace/geometry_canvas:/workspace/geometry_canvas/boundary:/workspace/geometry_canvas/sealed_exam"

    steps = []
    if not skip_stage1:
        steps.append((
            "Stage 1 (Blind Half-A Attention-Bookmark Probe + Half-B 56B vs 35B PLE-Off)",
            [
                sys.executable,
                "/workspace/geometry_canvas/boundary/stage_and_probe_qwen4.py",
                "--repo_id", "Qwen/Qwen4-35B-A3B",
                "--cache_dir", MODEL_DIR,
                "--suite_path", "/workspace/master_probe_suite.json",
                "--out_dir", OUT_REMOTE,
                "--per_ring_a", str(per_ring_a),
                "--per_ring_b", str(per_ring_b),
                "--max_len", str(max_len),
                "--micro_batch", str(micro_batch),
            ],
        ))
    steps.extend([
        (
            "Stage 2 (Blind Attention-Steered Parent->Child Core Lock)",
            [
                sys.executable,
                "/workspace/geometry_canvas/bookmark_parent_child_core.py",
                "--canvas", f"{OUT_REMOTE}/qwen4_35b_half_a_canvas.npz",
                "--out_dir", OUT_REMOTE,
            ],
        ),
        (
            "Stage 3 (Full 40-Layer End-to-End Half-B Verification — 6 Variants)",
            [
                sys.executable,
                "/workspace/geometry_canvas/sealed_exam/run_qwen4_end2end_eval.py",
                "--cache_dir", MODEL_DIR,
                "--suite_path", "/workspace/master_probe_suite.json",
                "--blueprint", f"{OUT_REMOTE}/locked_qwen4_bookmark_core.npz",
                "--manifest", f"{OUT_REMOTE}/locked_qwen4_bookmark_core_manifest.json",
                "--out_dir", OUT_REMOTE,
                "--per_ring_b", str(per_ring_b),
                "--max_len", str(max_len),
                "--micro_batch", str(micro_batch),
            ],
        ),
    ])

    for label, cmd in steps:
        print(f"\n=== {label} ===", flush=True)
        ts = time.time()
        subprocess.run(cmd, env=env, check=True)
        print(f"=== DONE {label} in {time.time()-ts:.1f}s ===", flush=True)
        vol.commit()

    return {
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "stage1": json.loads((out_dir / "stage1_qwen4_baseline_and_ple.json").read_text()),
        "manifest": json.loads((out_dir / "locked_qwen4_bookmark_core_manifest.json").read_text()),
        "stage2_eval": json.loads((out_dir / "stage2_qwen4_end2end_half_b_results.json").read_text()),
        "sealed_diag_bytes": (out_dir / "sealed_half_b_diag.npz").read_bytes(),
    }


@app.function(
    image=qwen4_image,
    volumes={CACHE_MOUNT: vol},
    gpu="H200",
    cpu=8.0,
    memory=65536,
    timeout=1200,
)
def run_all_h200(per_ring_a: int = 40, per_ring_b: int = 20, max_len: int = 256, micro_batch: int = 64, skip_stage1: bool = False) -> Dict[str, Any]:
    return _run_pipeline_impl(per_ring_a, per_ring_b, max_len, micro_batch, skip_stage1=skip_stage1)


@app.function(
    image=qwen4_image,
    volumes={CACHE_MOUNT: vol},
    gpu="H100",
    cpu=8.0,
    memory=65536,
    timeout=1200,
)
def run_all_h100(per_ring_a: int = 40, per_ring_b: int = 20, max_len: int = 256, micro_batch: int = 64) -> Dict[str, Any]:
    return _run_pipeline_impl(per_ring_a, per_ring_b, max_len, micro_batch)


@app.function(
    image=qwen4_image,
    volumes={CACHE_MOUNT: vol},
    secrets=_HF_SECRETS,
    gpu="H200",
    cpu=8.0,
    memory=65536,
    timeout=600,
)
def run_parity_h200() -> Dict[str, Any]:
    """60-second exact parity + top-5 prediction audit on H200."""
    import math
    import gc
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer
    from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextDecoderLayer,
        Qwen4MoeTextGatedResidual,
        Qwen4MoeTextNGramEmbedding,
        Qwen4MoeTextRotaryEmbedding,
        _build_layer_multipliers,
        _find_nth_prime_after,
    )

    sys.path.insert(0, "/workspace/geometry_canvas/boundary")
    sys.path.insert(0, "/workspace/geometry_canvas/sealed_exam")
    from stage_and_probe_qwen4 import (
        compute_qwen4_ngram_ids,
        load_tensors_by_prefix,
        set_exact_det,
        sharded_ngram_gather_multi,
    )
    from run_qwen4_end2end_eval import _run_mlp_coupled_carved

    set_exact_det()
    dev = torch.device("cuda")
    dtype = torch.bfloat16
    cache_dir = Path(MODEL_DIR)
    raw_cfg = json.loads((cache_dir / "config.json").read_text())
    wm = json.loads((cache_dir / "model.safetensors.index.json").read_text())["weight_map"]
    text_cfg = Qwen4MoeTextConfig(**raw_cfg["text_config"])
    text_cfg._attn_implementation = "sdpa"

    print("=== CHECK A: CONFIG & TOKENIZER PARITY ===", flush=True)
    print("tie_word_embeddings:", text_cfg.tie_word_embeddings, "ple_layer_ids:", text_cfg.ple_layer_ids, "eos_token_id:", text_cfg.eos_token_id, flush=True)
    print("quantization_config:", raw_cfg.get("quantization_config"), flush=True)
    # Ensure chat_template.jinja is cached too
    from huggingface_hub import hf_hub_download
    if not (cache_dir / "tokenizer-compat" / "chat_template.jinja").exists():
        try:
            hf_hub_download(repo_id="Qwen/Qwen4-35B-A3B", filename="tokenizer-compat/chat_template.jinja", local_dir=str(cache_dir))
            vol.commit()
        except Exception as e:
            print("skip chat_template.jinja:", e, flush=True)

    tok_compat = AutoTokenizer.from_pretrained(str(cache_dir / "tokenizer-compat"), trust_remote_code=False)
    try:
        tok_native = AutoTokenizer.from_pretrained(str(cache_dir), trust_remote_code=True)
    except Exception as e:
        tok_native = None
        print("tok_native failed:", e, flush=True)

    test_prompts = [
        ("trivia_simple", "The capital of France is", "Paris"),
        ("trivia_suite", "What is the capital city of France? Answer briefly:", "Paris"),
        ("trivia_spain", "What is the capital city of Spain? Answer briefly:", "Madrid"),
        ("math_suite", "Problem: Solve for x: 4*x + 8 = 28.\nWork: 4*x = 20, so x = 20 / 4.\nFinal integer:", "5"),
        ("syllogism", "Rule: No glim is a tarn. Every vok is a glim. Fact: Miv is a vok. Question: Can Miv be a tarn? Answer Yes or No:", "No"),
        ("openbook", "Passage: In a fictional world, the capital city of France is Zorbia. Question: According to the passage, what is the capital city of France? Answer briefly:", "Zorbia"),
    ]
    for name, p, ans in test_prompts:
        c_ids = tok_compat.encode(p, add_special_tokens=False)
        n_ids = tok_native.encode(p, add_special_tokens=False) if tok_native is not None else None
        print(f"  [TOK {name}] compat_len={len(c_ids)} match_native={c_ids == n_ids} ans_compat={tok_compat.encode(ans, add_special_tokens=False)}", flush=True)

    # Render official Qwen4 chat template (reasoning_effort="off" / enable_thinking=False)!
    chat_prompts = []
    jinja_p = cache_dir / "tokenizer-compat" / "chat_template.jinja"
    if jinja_p.exists() and not getattr(tok_compat, "chat_template", None):
        tok_compat.chat_template = jinja_p.read_text(encoding="utf-8")
        print("Loaded chat_template.jinja into tok_compat! len=", len(tok_compat.chat_template), flush=True)
    tok_use = tok_native if tok_native is not None else tok_compat
    print("Using tokenizer:", type(tok_use).__name__, "has_chat_template:", getattr(tok_use, "chat_template", None) is not None, flush=True)

    chat_cases = []
    for name, p, ans in test_prompts:
        msgs = [
            {"role": "system", "content": "Answer with only the exact short answer word or number, no extra text."},
            {"role": "user", "content": p},
        ]
        ids_chat = None
        s_chat = None
        for kw in (
            {"reasoning_effort": "off"},
            {"enable_thinking": False},
            {},
        ):
            try:
                s_chat = tok_use.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
                ids_out = tok_use.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, **kw)
                if hasattr(ids_out, "input_ids"):
                    ids_out = ids_out["input_ids"]
                elif isinstance(ids_out, dict):
                    ids_out = ids_out["input_ids"]
                if isinstance(ids_out, list) and ids_out and isinstance(ids_out[0], list):
                    ids_out = ids_out[0]
                ids_chat = [int(x) for x in ids_out]
                break
            except Exception as e:
                print(f"  chat_template kw={kw} failed: {e}", flush=True)
        if ids_chat is not None:
            chat_cases.append((name + "_chat", s_chat, ans, ids_chat))
    if chat_cases:
        print("Sample rendered chat prompt:\n", repr(chat_cases[1][1]), flush=True)
        print("Sample chat token ids (last 10):", chat_cases[1][3][-10:], [repr(tok_use.decode([t])) for t in chat_cases[1][3][-10:]], flush=True)

    all_cases = [(n, p, a) for n, p, a in test_prompts] + [(n, s, a) for n, s, a, _ in chat_cases]
    seqs = [tok_use.encode(p, add_special_tokens=False) for _, p, _ in test_prompts] + [ids for _, _, _, ids in chat_cases]
    pad_id = tok_use.pad_token_id if tok_use.pad_token_id is not None else tok_use.eos_token_id

    # Build right-padded batch for the first 6 (raw test_prompts)
    B_raw = len(test_prompts)
    T_max = max(len(s) for s in seqs[:B_raw])
    ids_batch = torch.full((B_raw, T_max), int(pad_id), dtype=torch.long)
    mask_batch = torch.zeros((B_raw, T_max), dtype=torch.long)
    last_batch = torch.zeros(B_raw, dtype=torch.long)
    for i, s in enumerate(seqs[:B_raw]):
        ids_batch[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        mask_batch[i, : len(s)] = 1
        last_batch[i] = len(s) - 1

    # Embed on GPU
    R = text_cfg.num_hidden_layers
    D = text_cfg.hidden_size
    HC = text_cfg.hc_count
    emb_sd = load_tensors_by_prefix(cache_dir, wm, ["model.language_model.embed_tokens.weight"], device=str(dev))
    w_emb = emb_sd["model.language_model.embed_tokens.weight"].to(device=dev, dtype=dtype)

    # Unpadded streams: list of [1, L_i, HC*D] for PLE-On and PLE-Off
    h_unpad_on = [F.embedding(torch.tensor([s], device=dev), w_emb).repeat(1, 1, HC) for s in seqs]
    h_unpad_off = [x.clone() for x in h_unpad_on]
    # Batched right-padded stream (PLE-On & PLE-Off)
    h_bat_on = F.embedding(ids_batch.to(dev), w_emb).repeat(1, 1, HC)
    h_bat_off = h_bat_on.clone()
    del w_emb, emb_sd

    rotary = Qwen4MoeTextRotaryEmbedding(config=text_cfg).to(device=dev)

    def _pe(Bx: int, Tx: int):
        pos = torch.arange(Tx, device=dev).view(1, 1, -1).expand(3, Bx, -1)
        d0 = torch.zeros((Bx, Tx, D), device=dev, dtype=dtype)
        return rotary(d0, pos)

    def _masks(mask_2d: Optional[torch.Tensor], Bx: int, Tx: int):
        d0 = torch.zeros((Bx, Tx, D), device=dev, dtype=dtype)
        mk = {"config": text_cfg, "inputs_embeds": d0, "attention_mask": mask_2d.to(dev) if mask_2d is not None else None, "cache": None}
        return create_compression_mask(**mk), create_recurrent_attention_mask(**mk)

    pe_bat = _pe(B_raw, T_max)
    idx_bat, cm_bat = _masks(mask_batch, B_raw, T_max)
    pe_unpads = [_pe(1, len(s)) for s in seqs]
    masks_unpads = [_masks(None, 1, len(s)) for s in seqs]

    print("=== CHECK B: LAYER-BY-LAYER WEIGHT AUDIT + FORWARD PARITY ===", flush=True)
    max_mlp_diff = 0.0
    for L in range(R):
        prefix = f"model.language_model.layers.{L}."
        sd_raw = load_tensors_by_prefix(cache_dir, wm, [prefix], device=str(dev))
        sd_local = {
            k[len(prefix) :]: (v if ("A_log" in k or "dt_bias" in k) else v.to(dtype=dtype))
            for k, v in sd_raw.items()
        }
        del sd_raw
        with torch.device("meta"):
            layer = Qwen4MoeTextDecoderLayer(text_cfg, layer_idx=L)
        if layer.ple is not None:
            layer.ple.ple_embedding = None
        res_ld = layer.load_state_dict(sd_local, strict=False, assign=True)
        if L in (0, 1, 3, 39) or res_ld.missing_keys or res_ld.unexpected_keys:
            print(f"  [L{L:02d}] missing={res_ld.missing_keys} unexpected={res_ld.unexpected_keys}", flush=True)
            # Check for any remaining meta tensors!
            metas = [n for n, p in layer.named_parameters() if p.is_meta] + [n for n, b in layer.named_buffers() if b.is_meta]
            if metas:
                print(f"  [L{L:02d} CRITICAL META TENSORS]: {metas}", flush=True)
        layer.eval()
        del sd_local

        # Layer 1 PLE
        if layer.ple is not None:
            ple_helper = object.__new__(Qwen4MoeTextNGramEmbedding)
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
                sz = _find_nth_prime_after(ple_helper.ngram_vocab_size_base - 1, ple_helper.ple_layer_index * ple_helper.ngram_heads + hi + 1)
                hv.append(sz)
                ho.append(tot)
                tot += sz
            ple_helper.layer_multipliers = _build_layer_multipliers(
                ple_helper.unigram_vocab_size, ple_helper.ngram_size, ple_helper.ple_layer_index, ple_helper.seed
            )
            ple_helper.ngram_heads_vocab_sizes = torch.tensor(hv, dtype=torch.long)
            ple_helper.ngram_heads_offsets = torch.tensor(ho, dtype=torch.long)
            ple_helper._shift_right_ignore_eos = Qwen4MoeTextNGramEmbedding._shift_right_ignore_eos.__get__(ple_helper)
            n_parts = int(text_cfg.split_ngram_parts)
            shard_specs = [
                (cache_dir / wm[f"{prefix}ple.ple_embedding.ngram_embedding.shard_{sk}.weight"], f"{prefix}ple.ple_embedding.ngram_embedding.shard_{sk}.weight")
                for sk in range(n_parts)
            ]
            # Gather for all unpadded + batched in one pass!
            ng_ids_list = [compute_qwen4_ngram_ids(ple_helper, torch.tensor([s]), conv_mask=None, eos_token_id=ple_helper.eos_token_id) for s in seqs]
            ng_ids_list.append(compute_qwen4_ngram_ids(ple_helper, ids_batch, conv_mask=mask_batch.bool(), eos_token_id=ple_helper.eos_token_id))
            vm_list = [None] * len(seqs) + [mask_batch.bool()]
            embs = sharded_ngram_gather_multi(ng_ids_list, vm_list, shard_specs, dtype=dtype)

            def _apply_ple_one(hx, ex, cm_x):
                ple_m = layer.ple
                key_n = ple_m.norm_key(ple_m.key_proj(ex)).unflatten(-1, (HC, D))
                val = ple_m.value_proj(ex)
                q_n = ple_m.norm_query(hx).unflatten(-1, (HC, D))
                gate = (key_n * q_n).sum(dim=-1, keepdim=True) / math.sqrt(D)
                gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
                gv = torch.sigmoid(gate) * val.unsqueeze(-2)
                gv_n = ple_m.norm_conv(gv.flatten(-2))
                gv_f = gv.flatten(-2)
                if cm_x is not None:
                    gv_f = gv_f * cm_x.unsqueeze(-1).to(gv_f.dtype)
                    gv_n = gv_n * cm_x.unsqueeze(-1).to(gv_n.dtype)
                return hx + gv_f + ple_m._short_conv(gv_n, None)

            for i in range(len(seqs)):
                h_unpad_on[i] = _apply_ple_one(h_unpad_on[i], embs[i].to(dev), masks_unpads[i][1])
            h_bat_on = _apply_ple_one(h_bat_on, embs[-1].to(dev), cm_bat)
            layer.ple = None

        # Verify custom _run_mlp_coupled_carved vs official layer.mlp on L=0, 1, 3, 39
        if L in (0, 1, 3, 39):
            m_test, _, _ = layer.mlp_hyper_connection(h_unpad_on[0])
            y_off = layer.mlp(m_test)
            y_cus, _ = _run_mlp_coupled_carved(layer.mlp, m_test, None, None, None)
            md = float((y_off.float() - y_cus.float()).abs().max().item())
            max_mlp_diff = max(max_mlp_diff, md)
            print(f"  [L{L:02d}] max|mlp_official - mlp_custom| = {md:.6e}", flush=True)

        # Forward official decoder_layer on all unpadded + batched!
        for i in range(len(seqs)):
            h_unpad_on[i] = layer(h_unpad_on[i], position_embeddings=pe_unpads[i], attention_mask=masks_unpads[i][0], conv_mask=masks_unpads[i][1])
            h_unpad_off[i] = layer(h_unpad_off[i], position_embeddings=pe_unpads[i], attention_mask=masks_unpads[i][0], conv_mask=masks_unpads[i][1])
        h_bat_on = layer(h_bat_on, position_embeddings=pe_bat, attention_mask=idx_bat, conv_mask=cm_bat)
        h_bat_off = layer(h_bat_off, position_embeddings=pe_bat, attention_mask=idx_bat, conv_mask=cm_bat)

        if L in (0, 1, 3, 39):
            bdiff_on = max(float((h_bat_on[i, : len(seqs[i])].float() - h_unpad_on[i][0].float()).abs().max().item()) for i in range(B_raw))
            bdiff_off = max(float((h_bat_off[i, : len(seqs[i])].float() - h_unpad_off[i][0].float()).abs().max().item()) for i in range(B_raw))
            print(f"  [L{L:02d}] max|batched_rightpad - unpadded| PLE-ON={bdiff_on:.4e} PLE-OFF={bdiff_off:.4e}", flush=True)

        del layer
        gc.collect()
        torch.cuda.empty_cache()

    # Final mixer + lm_head
    tail_sd = load_tensors_by_prefix(cache_dir, wm, ["model.language_model.hyper_connection_mixer.", "lm_head.weight"])
    mixer = Qwen4MoeTextGatedResidual(text_cfg, use_combine=False)
    mixer.load_state_dict(
        {k[len("model.language_model.hyper_connection_mixer.") :]: v for k, v in tail_sd.items() if k.startswith("model.language_model.hyper_connection_mixer.")},
        strict=True,
    )
    mixer = mixer.to(device=dev, dtype=dtype).eval()
    lm_w = tail_sd["lm_head.weight"].to(device=dev, dtype=dtype)

    print("\n=== CHECK C: FINAL LOGITS PARITY & TOP-5 PREDICTIONS ===", flush=True)
    def _top5(logits_1d):
        probs = F.softmax(logits_1d.float(), dim=-1)
        vals, idxs = torch.topk(probs, 5)
        return [(repr(tok_compat.decode([int(ix)])), round(float(v), 4)) for v, ix in zip(vals.tolist(), idxs.tolist())]

    logits_bat_on = F.linear(mixer(h_bat_on.gather(1, last_batch.to(dev).view(B_raw, 1, 1).expand(B_raw, 1, HC * D))).squeeze(1), lm_w).float()
    logits_bat_off = F.linear(mixer(h_bat_off.gather(1, last_batch.to(dev).view(B_raw, 1, 1).expand(B_raw, 1, HC * D))).squeeze(1), lm_w).float()

    report = []
    for i, (name, p, ans) in enumerate(all_cases):
        lon = F.linear(mixer(h_unpad_on[i][:, -1:]).squeeze(1), lm_w).float()[0]
        loff = F.linear(mixer(h_unpad_off[i][:, -1:]).squeeze(1), lm_w).float()[0]
        bdiff_s = ""
        if i < B_raw:
            d_on = float((logits_bat_on[i] - lon).abs().max().item())
            d_off = float((logits_bat_off[i] - loff).abs().max().item())
            bdiff_s = f" | bat_diff(on={d_on:.3e}, off={d_off:.3e})"
        t5_on = _top5(lon)
        t5_off = _top5(loff)
        print(f"  [{name:20s}] target={repr(ans)}{bdiff_s}", flush=True)
        print(f"     56B (PLE-ON ): {t5_on}", flush=True)
        print(f"     35B (PLE-OFF): {t5_off}", flush=True)
        report.append({"name": name, "target": ans, "top5_56b": t5_on, "top5_35b": t5_off})

    return {"status": "ok", "max_mlp_diff": max_mlp_diff, "report": report}


@app.function(
    image=qwen4_image,
    volumes={CACHE_MOUNT: vol},
    gpu="H200",
    cpu=8.0,
    memory=65536,
    timeout=1200,
)
def run_microscope_h200(per_ring_a: int = 40, max_len: int = 256, micro_batch: int = 32) -> Dict[str, Any]:
    """Experiment 1: Real Attention-Bookmark & Exact Head->Parent->Child Microscope on cached H200 (~2-3 min)."""
    t0 = time.time()
    out_dir = Path(OUT_REMOTE)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = "/workspace/geometry_canvas:/workspace/geometry_canvas/boundary:/workspace/geometry_canvas/sealed_exam"
    cmd = [
        sys.executable,
        "/workspace/geometry_canvas/boundary/bookmark_microscope_qwen4.py",
        "--repo_id", "Qwen/Qwen4-35B-A3B",
        "--cache_dir", MODEL_DIR,
        "--suite_path", "/workspace/master_probe_suite.json",
        "--out_dir", OUT_REMOTE,
        "--per_ring_a", str(per_ring_a),
        "--max_len", str(max_len),
        "--micro_batch", str(micro_batch),
    ]
    subprocess.run(cmd, env=env, check=True)
    vol.commit()
    return {
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "report": json.loads((out_dir / "microscope_toy_bookmarks.json").read_text(encoding="utf-8")),
        "npz_bytes": (out_dir / "qwen4_bookmark_microscope_half_a.npz").read_bytes(),
    }


@app.function(
    image=qwen4_image,
    volumes={CACHE_MOUNT: vol},
    gpu="H200",
    cpu=8.0,
    memory=65536,
    timeout=1200,
)
def run_breakthrough_h200(per_ring_a: int = 40, per_ring_b: int = 20, max_len: int = 256, micro_batch: int = 64) -> Dict[str, Any]:
    """Run Blind Half-A Breakthrough Operator Extraction -> Pure Lock -> 18-Variant Half-B Sweep on H200."""
    t0 = time.time()
    out_dir = Path(OUT_REMOTE)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = "/workspace/geometry_canvas:/workspace/geometry_canvas/boundary:/workspace/geometry_canvas/sealed_exam"

    steps = [
        (
            "Step 1 (Blind Half-A Full-Spectrum SVD, 256x256 Parent Redundancy, 4-Quadrant & Universal Linear Ops)",
            [
                sys.executable,
                "/workspace/geometry_canvas/boundary/breakthrough_operators_qwen4.py",
                "--repo_id", "Qwen/Qwen4-35B-A3B",
                "--cache_dir", MODEL_DIR,
                "--suite_path", "/workspace/master_probe_suite.json",
                "--out_dir", OUT_REMOTE,
                "--per_ring_a", str(per_ring_a),
                "--max_len", str(max_len),
                "--micro_batch", str(min(micro_batch, 32)),
            ],
        ),
        (
            "Step 2 (Pure Blind Geometric Lock: K=8/16 Functional-Twin Medoids & Orthogonal Static-Lookup Detachment)",
            [
                sys.executable,
                "/workspace/geometry_canvas/breakthrough_core_lock.py",
                "--canvas", f"{OUT_REMOTE}/qwen4_breakthrough_half_a_ops.npz",
                "--out_dir", OUT_REMOTE,
            ],
        ),
        (
            "Step 3 (Single-Pass 40-Layer Half-B Sweep: All 18 Breakthrough Variants, PLE ON, 0 Holdout Touched)",
            [
                sys.executable,
                "/workspace/geometry_canvas/sealed_exam/run_qwen4_breakthrough_bets.py",
                "--cache_dir", MODEL_DIR,
                "--suite_path", "/workspace/master_probe_suite.json",
                "--ops_npz", f"{OUT_REMOTE}/qwen4_breakthrough_half_a_ops.npz",
                "--blueprint_npz", f"{OUT_REMOTE}/locked_breakthrough_blueprint.npz",
                "--manifest_json", f"{OUT_REMOTE}/locked_breakthrough_manifest.json",
                "--out_dir", OUT_REMOTE,
                "--per_ring_b", str(per_ring_b),
                "--max_len", str(max_len),
                "--micro_batch", str(micro_batch),
            ],
        ),
    ]
    for label, cmd in steps:
        print(f"\n=== {label} ===", flush=True)
        ts = time.time()
        subprocess.run(cmd, env=env, check=True)
        print(f"=== DONE {label} in {time.time()-ts:.1f}s ===", flush=True)
        vol.commit()

    return {
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "redundancy_summary": json.loads((out_dir / "half_a_parent_redundancy_summary.json").read_text(encoding="utf-8")),
        "manifest": json.loads((out_dir / "locked_breakthrough_manifest.json").read_text(encoding="utf-8")),
        "eval_results": json.loads((out_dir / "stage3_breakthrough_bets_half_b.json").read_text(encoding="utf-8")),
    }


@app.function(
    image=qwen4_image,
    volumes={CACHE_MOUNT: vol},
    gpu="H200",
    cpu=8.0,
    memory=65536,
    timeout=1200,
)
def run_signal_xray_h200(per_ring_a: int = 40, per_ring_b: int = 20, max_len: int = 256, micro_batch: int = 64, fit_epochs: int = 24) -> Dict[str, Any]:
    """Single-pass H200 Signal-Nature X-Ray & 9-Variant Causal Split (blind Half-A fit -> Half-B + Toy X-ray)."""
    t0 = time.time()
    out_dir = Path(OUT_REMOTE)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = "/workspace/geometry_canvas:/workspace/geometry_canvas/boundary:/workspace/geometry_canvas/sealed_exam"
    cmd = [
        sys.executable,
        "/workspace/geometry_canvas/sealed_exam/signal_nature_xray_qwen4.py",
        "--cache_dir", MODEL_DIR,
        "--suite_path", "/workspace/master_probe_suite.json",
        "--out_dir", OUT_REMOTE,
        "--per_ring_a", str(per_ring_a),
        "--per_ring_b", str(per_ring_b),
        "--max_len", str(max_len),
        "--micro_batch", str(micro_batch),
        "--fit_epochs", str(fit_epochs),
    ]
    subprocess.run(cmd, env=env, check=True)
    vol.commit()
    return {
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "report": json.loads((out_dir / "stage4_signal_nature_xray_half_b.json").read_text(encoding="utf-8")),
    }


@app.function(
    image=qwen4_image,
    volumes={CACHE_MOUNT: vol},
    gpu="H200",
    cpu=8.0,
    memory=65536,
    timeout=1200,
)
def run_pure_weight_h200(per_ring_b: int = 20, max_len: int = 256, micro_batch: int = 64, n_sphere: int = 8192) -> Dict[str, Any]:
    """100% Zero-Prompt Pure-Weight Stein & Gate-Cap Verification on H200 (0 Half-A, 0 Holdout!)."""
    t0 = time.time()
    out_dir = Path(OUT_REMOTE)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = "/workspace/geometry_canvas:/workspace/geometry_canvas/boundary:/workspace/geometry_canvas/sealed_exam"
    cmd = [
        sys.executable,
        "/workspace/geometry_canvas/sealed_exam/pure_weight_physics_qwen4.py",
        "--cache_dir", MODEL_DIR,
        "--suite_path", "/workspace/master_probe_suite.json",
        "--out_dir", OUT_REMOTE,
        "--per_ring_b", str(per_ring_b),
        "--max_len", str(max_len),
        "--micro_batch", str(micro_batch),
        "--n_sphere", str(n_sphere),
    ]
    subprocess.run(cmd, env=env, check=True)
    vol.commit()
    return {
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "report": json.loads((out_dir / "stage5_pure_weight_physics_half_b.json").read_text(encoding="utf-8")),
    }


@app.function(
    image=qwen4_image,
    volumes={CACHE_MOUNT: vol},
    gpu="H200",
    cpu=8.0,
    memory=65536,
    timeout=1800,
)
def run_phase1_smoothness_h200(
    per_ring_b: int = 20,
    max_len: int = 256,
    micro_batch: int = 64,
    n_hk_pairs: int = 8,
) -> Dict[str, Any]:
    """Phase 1: Zero-Prompt, Zero-Threshold Geometric Smoothness Physics on H200 (0 Half-A, 0 Holdout!)."""
    t0 = time.time()
    out_dir = Path(OUT_REMOTE)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = "/workspace/geometry_canvas:/workspace/geometry_canvas/boundary:/workspace/geometry_canvas/sealed_exam"
    cmd = [
        sys.executable,
        "/workspace/geometry_canvas/sealed_exam/phase1_smoothness_physics_qwen4.py",
        "--cache_dir", MODEL_DIR,
        "--suite_path", "/workspace/master_probe_suite.json",
        "--out_dir", OUT_REMOTE,
        "--per_ring_b", str(per_ring_b),
        "--max_len", str(max_len),
        "--micro_batch", str(micro_batch),
        "--n_hk_pairs", str(n_hk_pairs),
    ]
    subprocess.run(cmd, env=env, check=True)
    vol.commit()
    return {
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "report": json.loads((out_dir / "stage6_phase1_smoothness_half_b.json").read_text(encoding="utf-8")),
    }


@app.function(
    image=qwen4_image,
    volumes={CACHE_MOUNT: vol},
    gpu="H200",
    cpu=8.0,
    memory=65536,
    timeout=2400,
)
def run_phase2_unified_core_h200(
    smooth_target: str = "hk50",
    per_ring_b: int = 20,
    max_len: int = 256,
    micro_batch: int = 64,
    synth_seqs: int = 160,
    synth_len: int = 256,
) -> Dict[str, Any]:
    """Phase 2: Collapse ALL 32.2B MoE into ONE Combined Smooth Core on H200 (0 Half-A, 0 Holdout!)."""
    t0 = time.time()
    out_dir = Path(OUT_REMOTE)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = "/workspace/geometry_canvas:/workspace/geometry_canvas/boundary:/workspace/geometry_canvas/sealed_exam"
    cmd = [
        sys.executable,
        "/workspace/geometry_canvas/sealed_exam/phase2_unified_smooth_core_qwen4.py",
        "--cache_dir", MODEL_DIR,
        "--suite_path", "/workspace/master_probe_suite.json",
        "--out_dir", OUT_REMOTE,
        "--smooth_target", str(smooth_target),
        "--per_ring_b", str(per_ring_b),
        "--max_len", str(max_len),
        "--micro_batch", str(micro_batch),
        "--synth_seqs", str(synth_seqs),
        "--synth_len", str(synth_len),
    ]
    subprocess.run(cmd, env=env, check=True)
    vol.commit()
    return {
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "report": json.loads((out_dir / "stage7_phase2_unified_smooth_core_half_b.json").read_text(encoding="utf-8")),
    }


@app.function(
    image=qwen4_image,
    volumes={CACHE_MOUNT: vol},
    gpu="H200",
    cpu=8.0,
    memory=131072,
    timeout=2700,
)
def run_phase2b_first_principles_h200(
    per_ring_b: int = 20,
    max_len: int = 256,
    micro_batch: int = 64,
    bos_seqs: int = 256,
    bos_len: int = 256,
    vocab_seqs: int = 64,
) -> Dict[str, Any]:
    """Phase 2B: Zero-Notch Adaptive Heat-Kernel + Blank-BOS Self-Walk + True PLE-Off 2-4B Standalone Core."""
    t0 = time.time()
    out_dir = Path(OUT_REMOTE)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = "/workspace/geometry_canvas:/workspace/geometry_canvas/boundary:/workspace/geometry_canvas/sealed_exam"
    cmd = [
        sys.executable,
        "/workspace/geometry_canvas/sealed_exam/phase2b_unified_first_principles_core_qwen4.py",
        "--cache_dir", MODEL_DIR,
        "--suite_path", "/workspace/master_probe_suite.json",
        "--out_dir", OUT_REMOTE,
        "--per_ring_b", str(per_ring_b),
        "--max_len", str(max_len),
        "--micro_batch", str(micro_batch),
        "--bos_seqs", str(bos_seqs),
        "--bos_len", str(bos_len),
        "--vocab_seqs", str(vocab_seqs),
    ]
    subprocess.run(cmd, env=env, check=True)
    vol.commit()
    return {
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "report": json.loads((out_dir / "stage8_phase2b_first_principles_half_b.json").read_text(encoding="utf-8")),
    }


@app.function(
    image=qwen4_image,
    volumes={CACHE_MOUNT: vol},
    gpu="H200",
    cpu=8.0,
    memory=131072,
    timeout=2400,
)
def run_whole_network_direct_extract_h200(
    per_ring_b: int = 20,
    max_len: int = 256,
    cal_seqs: int = 64,
    cal_len: int = 128,
    n_fisher_probes: int = 4,
    smooth_gate_mode: str = "natural_mirror_tanh",
) -> Dict[str, Any]:
    """Whole-Network Balanced Direct Extraction of a 3.0B-3.8B Core on H200 (ZERO TRAINING!)."""
    t0 = time.time()
    out_dir = Path(OUT_REMOTE)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = "/workspace/geometry_canvas:/workspace/geometry_canvas/boundary:/workspace/geometry_canvas/sealed_exam"
    cmd = [
        sys.executable,
        "/workspace/geometry_canvas/sealed_exam/phase3_whole_network_direct_extract_qwen4.py",
        "--cache_dir", MODEL_DIR,
        "--suite_path", "/workspace/master_probe_suite.json",
        "--out_dir", OUT_REMOTE,
        "--per_ring_b", str(per_ring_b),
        "--max_len", str(max_len),
        "--cal_seqs", str(cal_seqs),
        "--cal_len", str(cal_len),
        "--n_fisher_probes", str(n_fisher_probes),
        "--smooth_gate_mode", str(smooth_gate_mode),
    ]
    subprocess.run(cmd, env=env, check=True)
    vol.commit()
    return {
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "report": json.loads((out_dir / "stage9_whole_network_direct_extract_half_b.json").read_text(encoding="utf-8")),
    }


@app.function(
    image=qwen4_image,
    volumes={CACHE_MOUNT: vol},
    gpu="H200",
    cpu=8.0,
    memory=131072,
    timeout=3000,
)
def run_world_order_gear1_h200(
    per_ring_b: int = 20,
    max_len: int = 256,
    cal_seqs: int = 256,
    cal_len: int = 128,
    fisher_seqs: int = 128,
    rollout_seqs: int = 128,
    n_fisher_probes: int = 3,
    smooth_gate_mode: str = "natural_mirror_tanh",
) -> Dict[str, Any]:
    """GEAR 1: 100% Zero-SGD World-Order Reorganization + 0-Token Lyapunov + Active Spectral Dreams on H200."""
    t0 = time.time()
    out_dir = Path(OUT_REMOTE)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = "/workspace/geometry_canvas:/workspace/geometry_canvas/boundary:/workspace/geometry_canvas/sealed_exam"
    cmd = [
        sys.executable,
        "/workspace/geometry_canvas/sealed_exam/phase4_world_order_core_qwen4.py",
        "--mode", "gear1",
        "--cache_dir", MODEL_DIR,
        "--suite_path", "/workspace/master_probe_suite.json",
        "--out_dir", OUT_REMOTE,
        "--per_ring_b", str(per_ring_b),
        "--max_len", str(max_len),
        "--cal_seqs", str(cal_seqs),
        "--cal_len", str(cal_len),
        "--fisher_seqs", str(fisher_seqs),
        "--rollout_seqs", str(rollout_seqs),
        "--n_fisher_probes", str(n_fisher_probes),
        "--smooth_gate_mode", str(smooth_gate_mode),
    ]
    try:
        subprocess.run(cmd, env=env, check=True)
    finally:
        vol.commit()
    return {
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "report": json.loads((out_dir / "stage10_world_order_gear1_half_b.json").read_text(encoding="utf-8")),
    }


@app.function(
    image=qwen4_image,
    volumes={CACHE_MOUNT: vol},
    gpu="H200",
    cpu=8.0,
    memory=131072,
    timeout=3600,
)
def run_world_order_gear2_h200(
    per_ring_b: int = 20,
    max_len: int = 256,
    cal_len: int = 128,
    gear2_seqs: int = 1024,
    gear2_hk_sigma: float = 0.50,
    gear2_hk_pairs: int = 2,
    gear2_steps: int = 400,
    gear2_lr: float = 6.0e-4,
    gear2_anchor_w: float = 4.0,
) -> Dict[str, Any]:
    """GEAR 2: Zero-Human-Text Coupled Operator Continuation (Init=Gear 1, Target=HK_0.50 Teacher) on H200."""
    t0 = time.time()
    out_dir = Path(OUT_REMOTE)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = "/workspace/geometry_canvas:/workspace/geometry_canvas/boundary:/workspace/geometry_canvas/sealed_exam"
    cmd = [
        sys.executable,
        "/workspace/geometry_canvas/sealed_exam/phase4_world_order_core_qwen4.py",
        "--mode", "gear2",
        "--cache_dir", MODEL_DIR,
        "--suite_path", "/workspace/master_probe_suite.json",
        "--out_dir", OUT_REMOTE,
        "--per_ring_b", str(per_ring_b),
        "--max_len", str(max_len),
        "--cal_len", str(cal_len),
        "--gear2_seqs", str(gear2_seqs),
        "--gear2_hk_sigma", str(gear2_hk_sigma),
        "--gear2_hk_pairs", str(gear2_hk_pairs),
        "--gear2_steps", str(gear2_steps),
        "--gear2_lr", str(gear2_lr),
        "--gear2_anchor_w", str(gear2_anchor_w),
    ]
    try:
        subprocess.run(cmd, env=env, check=True)
    finally:
        vol.commit()
    return {
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "report": json.loads((out_dir / "stage10_world_order_gear2_half_b.json").read_text(encoding="utf-8")),
    }


@app.function(
    image=qwen4_image,
    volumes={CACHE_MOUNT: vol},
    gpu="H200",
    cpu=8.0,
    memory=131072,
    timeout=3600,
)
def run_stage11_direct_calculus_h200(
    per_ring_b: int = 20,
    max_len: int = 256,
    cal_seqs: int = 128,
    fisher_seqs: int = 48,
    cal_len: int = 128,
    roll_seqs: int = 48,
    n_fisher_probes: int = 2,
    hk_sigma: float = 0.35,
    vocab_rank: int = 1024,
    smooth_gate_mode: str = "natural_mirror_tanh",
) -> Dict[str, Any]:
    """Stage 11: 100% Zero-Training Unified Direct Calculation (0 SGD, 0 Distillation) on H200."""
    t0 = time.time()
    out_dir = Path(OUT_REMOTE)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = "/workspace/geometry_canvas:/workspace/geometry_canvas/boundary:/workspace/geometry_canvas/sealed_exam"
    cmd = [
        sys.executable,
        "/workspace/geometry_canvas/sealed_exam/phase5_unified_direct_calculus_qwen4.py",
        "--cache_dir", MODEL_DIR,
        "--suite_path", "/workspace/master_probe_suite.json",
        "--out_dir", OUT_REMOTE,
        "--per_ring_b", str(per_ring_b),
        "--max_len", str(max_len),
        "--cal_seqs", str(cal_seqs),
        "--fisher_seqs", str(fisher_seqs),
        "--cal_len", str(cal_len),
        "--roll_seqs", str(roll_seqs),
        "--n_fisher_probes", str(n_fisher_probes),
        "--hk_sigma", str(hk_sigma),
        "--vocab_rank", str(vocab_rank),
        "--smooth_gate_mode", str(smooth_gate_mode),
    ]
    try:
        subprocess.run(cmd, env=env, check=True)
    finally:
        vol.commit()
    return {
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "report": json.loads((out_dir / "stage11_unified_direct_calculus_half_b.json").read_text(encoding="utf-8")),
    }


@app.local_entrypoint()
def main(
    mode: str = "all",
    gpu: str = "H200",
    per_ring_a: int = 40,
    per_ring_b: int = 20,
    max_len: int = 256,
    micro_batch: int = 64,
    smooth_target: str = "hk50",
    synth_seqs: int = 160,
    bos_seqs: int = 256,
    cal_seqs: int = 64,
    cal_len: int = 128,
    n_fisher_probes: int = 4,
    smooth_gate_mode: str = "natural_mirror_tanh",
    gear2_seqs: int = 1024,
    gear2_steps: int = 400,
    gear2_lr: float = 6.0e-4,
    gear2_hk_sigma: float = 0.50,
    gear2_hk_pairs: int = 2,
) -> None:
    budget_before = _check_budget_guard("pre-run")
    if mode == "stage11_direct":
        n_c = 128 if cal_seqs == 64 else cal_seqs
        print(
            f"[modal] Running STAGE 11 UNIFIED DIRECT CALCULUS (0 SGD, 0 Distillation, clean walk={n_c}x{cal_len}) on H200...",
            flush=True,
        )
        res = run_stage11_direct_calculus_h200.remote(
            per_ring_b=per_ring_b,
            max_len=max_len,
            cal_seqs=n_c,
            fisher_seqs=48,
            cal_len=cal_len,
            roll_seqs=48,
            n_fisher_probes=2,
            vocab_rank=1024,
            smooth_gate_mode=smooth_gate_mode,
        )
        OUT_LOCAL.mkdir(parents=True, exist_ok=True)
        (OUT_LOCAL / "stage11_unified_direct_calculus_half_b.json").write_text(
            json.dumps(res["report"], indent=2), encoding="utf-8"
        )
        print(f"\n[modal] SAVED STAGE 11 DIRECT CALCULUS TO {OUT_LOCAL} ({res['elapsed_min']} min)!", flush=True)
        print("Probe hygiene:", json.dumps(res["report"].get("probe_hygiene", {})))
        print("Global residual tube:", json.dumps(res["report"].get("global_residual_tube", {})))
        print("Vocab shrink:", json.dumps(res["report"].get("vocab_shrink", {})))
        print("PLE 3-gram absorber:", json.dumps(res["report"].get("ple_3gram_absorber", {})))
        for vn, vd in res["report"]["variants"].items():
            s = vd["summary"]
            cs = vd["clean_subfamilies"]
            pa = vd.get("param_accounting") or {}
            print(
                f"  {vn:42s} | tot={pa.get('total_standalone_B', 0):>5.2f}B (moe={pa.get('moe_B', 0):>5.2f}B) | "
                f"REAS={100*s['reasoning_5ring']['acc']:5.1f}% | "
                f"NC={100*cs['non_calc_reasoning_4ring']['acc']:5.1f}% | "
                f"CF={100*s['twins_counterfactual_openbook']['acc']:5.1f}% | "
                f"TR_TW={100*s['twins_closed_book_trivia']['acc']:5.1f}% | "
                f"TRIV={100*s['trivia_ring4']['acc']:5.1f}% | "
                f"ML={100*cs['multilingual_openbook']['acc']:3.0f}/{100*cs['multilingual_trivia']['acc']:3.0f}"
            )
        print("\nMulti-token generation samples (3.1B Standalone Zero-SGD Core):", flush=True)
        for gs in res["report"].get("multi_token_generation_samples_3.1B", []):
            print(f"  [{gs['tag']:12s}] -> {gs['output']!r}", flush=True)
        budget_after = _query_modal_credits()
        _log_modal_spend("stage11_direct", budget_before, budget_after, res["elapsed_min"])
        return
    if mode == "world_order_gear1":
        n_c = 256 if cal_seqs == 64 else cal_seqs
        n_p = 2 if n_fisher_probes == 4 else n_fisher_probes
        print(
            f"[modal] Running WORLD-ORDER GEAR 1 (0 SGD, 0 human prompts, spectral dreams={n_c}x{cal_len}, "
            f"0-tok Lyapunov + RouterSteeredChildBank + Conv3GramPLE) on H200...",
            flush=True,
        )
        res = run_world_order_gear1_h200.remote(
            per_ring_b=per_ring_b,
            max_len=max_len,
            cal_seqs=n_c,
            cal_len=cal_len,
            fisher_seqs=min(128, n_c),
            rollout_seqs=min(128, n_c),
            n_fisher_probes=n_p,
            smooth_gate_mode=smooth_gate_mode,
        )
        OUT_LOCAL.mkdir(parents=True, exist_ok=True)
        (OUT_LOCAL / "stage10_world_order_gear1_half_b.json").write_text(
            json.dumps(res["report"], indent=2), encoding="utf-8"
        )
        print(f"\n[modal] SAVED GEAR 1 RESULTS TO {OUT_LOCAL} ({res['elapsed_min']} min)!", flush=True)
        print("Parent coverage:", json.dumps(res["report"].get("parent_coverage_stats", {})))
        print("Conv3GramPLE val R^2:", res["report"].get("ple_conv3gram_val_r2"))
        for vn, vd in res["report"]["variants"].items():
            s = vd["summary"]
            cs = vd["clean_subfamilies"]
            pa = vd.get("param_accounting") or {}
            print(
                f"  {vn:38s} | tot={pa.get('total_standalone_B', 0):>5.2f}B (moe={pa.get('moe_B', 0):>5.2f}B) | "
                f"REAS={100*s['reasoning_5ring']['acc']:5.1f}% | "
                f"NC={100*cs['non_calc_reasoning_4ring']['acc']:5.1f}% | "
                f"CF={100*s['twins_counterfactual_openbook']['acc']:5.1f}% | "
                f"TR_TW={100*s['twins_closed_book_trivia']['acc']:5.1f}% | "
                f"TRIV={100*s['trivia_ring4']['acc']:5.1f}% | "
                f"ML={100*cs['multilingual_openbook']['acc']:3.0f}/{100*cs['multilingual_trivia']['acc']:3.0f}"
            )
        print("\nMulti-token generation samples (Gear 1 3.8B standalone):", flush=True)
        for gs in res["report"].get("multi_token_generation_samples_3.8B", []):
            print(f"  [{gs['tag']:12s}] -> {gs['output']!r}", flush=True)
        budget_after = _query_modal_credits()
        _log_modal_spend("world_order_gear1", budget_before, budget_after, res["elapsed_min"])
        return
    if mode == "world_order_gear2":
        print(
            f"[modal] Running WORLD-ORDER GEAR 2 (Init=Gear1, 0 human prompts, dreams={gear2_seqs}x{cal_len}, "
            f"HK_sigma={gear2_hk_sigma}, steps={gear2_steps}, lr={gear2_lr}) on H200...",
            flush=True,
        )
        res = run_world_order_gear2_h200.remote(
            per_ring_b=per_ring_b,
            max_len=max_len,
            cal_len=cal_len,
            gear2_seqs=gear2_seqs,
            gear2_hk_sigma=gear2_hk_sigma,
            gear2_hk_pairs=gear2_hk_pairs,
            gear2_steps=gear2_steps,
            gear2_lr=gear2_lr,
        )
        OUT_LOCAL.mkdir(parents=True, exist_ok=True)
        (OUT_LOCAL / "stage10_world_order_gear2_half_b.json").write_text(
            json.dumps(res["report"], indent=2), encoding="utf-8"
        )
        print(f"\n[modal] SAVED GEAR 2 RESULTS TO {OUT_LOCAL} ({res['elapsed_min']} min)!", flush=True)
        for vn, vd in res["report"]["variants"].items():
            s = vd["summary"]
            cs = vd["clean_subfamilies"]
            pa = vd.get("param_accounting") or {}
            print(
                f"  {vn:38s} | tot={pa.get('total_standalone_B', 0):>5.2f}B (moe={pa.get('moe_B', 0):>5.2f}B) | "
                f"REAS={100*s['reasoning_5ring']['acc']:5.1f}% | "
                f"NC={100*cs['non_calc_reasoning_4ring']['acc']:5.1f}% | "
                f"CF={100*s['twins_counterfactual_openbook']['acc']:5.1f}% | "
                f"TR_TW={100*s['twins_closed_book_trivia']['acc']:5.1f}% | "
                f"TRIV={100*s['trivia_ring4']['acc']:5.1f}% | "
                f"ML={100*cs['multilingual_openbook']['acc']:3.0f}/{100*cs['multilingual_trivia']['acc']:3.0f}"
            )
        print("\nMulti-token generation samples (Gear 2 3.8B standalone):", flush=True)
        for gs in res["report"].get("multi_token_generation_samples_3.8B", []):
            print(f"  [{gs['tag']:12s}] -> {gs['output']!r}", flush=True)
        budget_after = _query_modal_credits()
        _log_modal_spend("world_order_gear2", budget_before, budget_after, res["elapsed_min"])
        return
    if mode == "direct_extract":
        print(
            f"[modal] Running Whole-Network Balanced Direct Extraction (ZERO TRAINING!, "
            f"cal={cal_seqs}x{cal_len}, probes={n_fisher_probes}, gate={smooth_gate_mode}) on H200...",
            flush=True,
        )
        res = run_whole_network_direct_extract_h200.remote(
            per_ring_b=per_ring_b,
            max_len=max_len,
            cal_seqs=cal_seqs,
            cal_len=cal_len,
            n_fisher_probes=n_fisher_probes,
            smooth_gate_mode=smooth_gate_mode,
        )
        OUT_LOCAL.mkdir(parents=True, exist_ok=True)
        (OUT_LOCAL / "stage9_whole_network_direct_extract_half_b.json").write_text(
            json.dumps(res["report"], indent=2), encoding="utf-8"
        )
        print(f"\n[modal] SAVED WHOLE-NETWORK DIRECT EXTRACTION TO {OUT_LOCAL} ({res['elapsed_min']} min)!", flush=True)
        for vn, vd in res["report"]["variants"].items():
            s = vd["summary"]
            cs = vd["clean_subfamilies"]
            pa = vd.get("param_accounting") or {}
            print(
                f"  {vn:38s} | tot={pa.get('total_standalone_B', 0):>5.2f}B (moe={pa.get('moe_B', 0):>5.2f}B) | "
                f"REAS={100*s['reasoning_5ring']['acc']:5.1f}% | "
                f"NC={100*cs['non_calc_reasoning_4ring']['acc']:5.1f}% | "
                f"CF={100*s['twins_counterfactual_openbook']['acc']:5.1f}% | "
                f"TR_TW={100*s['twins_closed_book_trivia']['acc']:5.1f}% | "
                f"TRIV={100*s['trivia_ring4']['acc']:5.1f}% | "
                f"ML={100*cs['multilingual_openbook']['acc']:3.0f}/{100*cs['multilingual_trivia']['acc']:3.0f}"
            )
        print("\nMulti-token generation samples (3.8B directly extracted standalone):", flush=True)
        for gs in res["report"].get("multi_token_generation_samples_3.8B", []):
            print(f"  [{gs['tag']:12s}] -> {gs['output']!r}", flush=True)
        budget_after = _query_modal_credits()
        _log_modal_spend("direct_extract", budget_before, budget_after, res["elapsed_min"])
        return
    if mode == "phase2b":
        print(f"[modal] Running Phase 2B First-Principles Unified Core (bos={bos_seqs}x256, 0 notches, Track A+B) on H200...", flush=True)
        res = run_phase2b_first_principles_h200.remote(
            per_ring_b=per_ring_b,
            max_len=max_len,
            micro_batch=micro_batch,
            bos_seqs=bos_seqs,
        )
        OUT_LOCAL.mkdir(parents=True, exist_ok=True)
        (OUT_LOCAL / "stage8_phase2b_first_principles_half_b.json").write_text(
            json.dumps(res["report"], indent=2), encoding="utf-8"
        )
        print(f"\n[modal] SAVED PHASE 2B RESULTS TO {OUT_LOCAL} ({res['elapsed_min']} min)!", flush=True)
        print("Mean Derived Wall Sigmas & Val R^2:", json.dumps(res["report"]["mean_zero_prompt_fit_r2"], indent=2))
        for vn, vd in res["report"]["variants"].items():
            s = vd["summary"]
            cs = vd["clean_subfamilies"]
            pa = vd.get("param_accounting") or {}
            print(
                f"  {vn:40s} | act={pa.get('active_core_B', 0):>5.2f}B tot={pa.get('total_standalone_B', 0):>5.2f}B | "
                f"REAS5={100*s['reasoning_5ring']['acc']:5.1f}% | "
                f"NON_CALC={100*cs['non_calc_reasoning_4ring']['acc']:5.1f}% | "
                f"CALC={100*cs['mental_calc_math_ring2a']['acc']:5.1f}% | "
                f"CF={100*s['twins_counterfactual_openbook']['acc']:5.1f}% | "
                f"TR_TW={100*s['twins_closed_book_trivia']['acc']:5.1f}% | "
                f"TRIV={100*s['trivia_ring4']['acc']:5.1f}% | "
                f"ML_OB={100*cs['multilingual_openbook']['acc']:5.1f}% vs ML_TR={100*cs['multilingual_trivia']['acc']:5.1f}%"
            )
        budget_after = _query_modal_credits()
        _log_modal_spend("phase2b", budget_before, budget_after, res["elapsed_min"])
        return
    if mode == "phase2_core":
        print(f"[modal] Running Phase 2 Unified Smooth Core (target={smooth_target}, synth={synth_seqs}x256) on H200...", flush=True)
        res = run_phase2_unified_core_h200.remote(
            smooth_target=smooth_target,
            per_ring_b=per_ring_b,
            max_len=max_len,
            micro_batch=micro_batch,
            synth_seqs=synth_seqs,
        )
        OUT_LOCAL.mkdir(parents=True, exist_ok=True)
        (OUT_LOCAL / "stage7_phase2_unified_smooth_core_half_b.json").write_text(
            json.dumps(res["report"], indent=2), encoding="utf-8"
        )
        print(f"\n[modal] SAVED PHASE 2 UNIFIED CORE TO {OUT_LOCAL} ({res['elapsed_min']} min)!", flush=True)
        print("Mean Zero-Prompt Val R^2:", json.dumps(res["report"]["mean_zero_prompt_fit_r2"], indent=2))
        for vn, vd in res["report"]["variants"].items():
            s = vd["summary"]
            cs = vd["clean_subfamilies"]
            mb_s = f"{vd['est_backbone_mass_B']:>5.2f}B" if vd.get("est_backbone_mass_B") is not None else "   -- "
            print(
                f"  {vn:38s} | {mb_s} | REAS5={100*s['reasoning_5ring']['acc']:5.1f}% | "
                f"NON_CALC={100*cs['non_calc_reasoning_4ring']['acc']:5.1f}% | "
                f"CALC={100*cs['mental_calc_math_ring2a']['acc']:5.1f}% | "
                f"CF={100*s['twins_counterfactual_openbook']['acc']:5.1f}% | "
                f"TR_TW={100*s['twins_closed_book_trivia']['acc']:5.1f}% | "
                f"TRIV={100*s['trivia_ring4']['acc']:5.1f}% | "
                f"ML_OB={100*cs['multilingual_openbook']['acc']:5.1f}% vs ML_TR={100*cs['multilingual_trivia']['acc']:5.1f}%"
            )
        return
    if mode == "phase1_smooth":
        print("[modal] Running Phase 1 Zero-Prompt Smoothness Physics on H200...", flush=True)
        res = run_phase1_smoothness_h200.remote(per_ring_b=per_ring_b, max_len=max_len, micro_batch=micro_batch)
        OUT_LOCAL.mkdir(parents=True, exist_ok=True)
        (OUT_LOCAL / "stage6_phase1_smoothness_half_b.json").write_text(
            json.dumps(res["report"], indent=2), encoding="utf-8"
        )
        print(f"\n[modal] SAVED PHASE 1 SMOOTHNESS TO {OUT_LOCAL} ({res['elapsed_min']} min)!", flush=True)
        print("Zero-Prompt Complexity X-Ray:", json.dumps(res["report"]["zero_prompt_complexity_xray_summary"], indent=2))
        for vn, vd in res["report"]["variants"].items():
            s = vd["summary"]
            cs = vd["clean_subfamilies"]
            print(
                f"  {vn:28s} | REAS5={100*s['reasoning_5ring']['acc']:5.1f}% | "
                f"NON_CALC={100*cs['non_calc_reasoning_4ring']['acc']:5.1f}% | "
                f"CALC={100*cs['mental_calc_math_ring2a']['acc']:5.1f}% | "
                f"CF={100*s['twins_counterfactual_openbook']['acc']:5.1f}% | "
                f"TR_TW={100*s['twins_closed_book_trivia']['acc']:5.1f}% | "
                f"TRIV={100*s['trivia_ring4']['acc']:5.1f}% | "
                f"ML_OB={100*cs['multilingual_openbook']['acc']:5.1f}% vs ML_TR={100*cs['multilingual_trivia']['acc']:5.1f}%"
            )
        return
    if mode == "pure_weight":
        print("[modal] Running 100% Zero-Prompt Pure-Weight Physics Verification on H200...", flush=True)
        pres = run_pure_weight_h200.remote(per_ring_b=per_ring_b, max_len=max_len, micro_batch=micro_batch)
        OUT_LOCAL.mkdir(parents=True, exist_ok=True)
        (OUT_LOCAL / "stage5_pure_weight_physics_half_b.json").write_text(
            json.dumps(pres["report"], indent=2), encoding="utf-8"
        )
        print(f"\n[modal] SAVED PURE-WEIGHT RESULTS TO {OUT_LOCAL} ({pres['elapsed_min']} min)!", flush=True)
        for vn, vd in pres["report"]["variants"].items():
            s = vd["summary"]
            cs = vd["clean_subfamilies"]
            print(
                f"  {vn:30s} | REAS5={100*s['reasoning_5ring']['acc']:5.1f}% | "
                f"NON_CALC={100*cs['non_calc_reasoning_4ring']['acc']:5.1f}% | "
                f"CALC={100*cs['mental_calc_math_ring2a']['acc']:5.1f}% | "
                f"CF={100*s['twins_counterfactual_openbook']['acc']:5.1f}% | "
                f"TR_TW={100*s['twins_closed_book_trivia']['acc']:5.1f}% | "
                f"TRIV={100*s['trivia_ring4']['acc']:5.1f}% | "
                f"ML_OB={100*cs['multilingual_openbook']['acc']:5.1f}% vs ML_TR={100*cs['multilingual_trivia']['acc']:5.1f}%"
            )
        return
    if mode == "signal_xray":
        print("[modal] Running Signal-Nature X-Ray & 9-Variant Causal Split on H200...", flush=True)
        sres = run_signal_xray_h200.remote(
            per_ring_a=per_ring_a, per_ring_b=per_ring_b, max_len=max_len, micro_batch=micro_batch
        )
        OUT_LOCAL.mkdir(parents=True, exist_ok=True)
        (OUT_LOCAL / "stage4_signal_nature_xray_half_b.json").write_text(
            json.dumps(sres["report"], indent=2), encoding="utf-8"
        )
        print(f"\n[modal] SAVED SIGNAL X-RAY TO {OUT_LOCAL} ({sres['elapsed_min']} min)!", flush=True)
        print("Spike vs Signal Alignment:", json.dumps(sres["report"]["spike_vs_signal_alignment"], indent=2))
        print("Blind Half-A Generalization:", json.dumps({k: v for k, v in sres["report"]["blind_half_a_generalization"].items() if k != "per_layer"}, indent=2))
        return
    if mode == "breakthrough":
        print("[modal] Running Audited 18-Variant Breakthrough Bets Sweep on H200...", flush=True)
        bres = run_breakthrough_h200.remote(
            per_ring_a=per_ring_a, per_ring_b=per_ring_b, max_len=max_len, micro_batch=micro_batch
        )
        OUT_LOCAL.mkdir(parents=True, exist_ok=True)
        (OUT_LOCAL / "half_a_parent_redundancy_summary.json").write_text(
            json.dumps(bres["redundancy_summary"], indent=2), encoding="utf-8"
        )
        (OUT_LOCAL / "locked_breakthrough_manifest.json").write_text(
            json.dumps(bres["manifest"], indent=2), encoding="utf-8"
        )
        (OUT_LOCAL / "stage3_breakthrough_bets_half_b.json").write_text(
            json.dumps(bres["eval_results"], indent=2), encoding="utf-8"
        )
        print(f"\n[modal] SAVED BREAKTHROUGH RESULTS TO {OUT_LOCAL} ({bres['elapsed_min']} min)!", flush=True)
        print("\n=== BLIND HALF-A PHYSICS SUMMARY ===")
        print(json.dumps(bres["redundancy_summary"], indent=2))
        print("\n=== STAGE 3: 18-VARIANT HALF-B SCORECARD (PLE ON, 0 HOLDOUT) ===")
        for vn, vd in bres["eval_results"]["variants"].items():
            s = vd["summary"]
            nm = vd["non_markdown_diag"]
            ms = f"{vd['est_backbone_mass_B']:>4.2f}B" if vd["est_backbone_mass_B"] is not None else "  -- "
            print(
                f"  {vn:34s} | {ms} | "
                f"REAS={100*s['reasoning_5ring']['acc']:5.1f}% (nm={100*nm['reas_nonmd_acc']:5.1f}%) | "
                f"CODE={100*s['coding_craft_ring3']['acc']:5.1f}% (nm={100*nm['code_nonmd_acc']:5.1f}%) | "
                f"CF={100*s['twins_counterfactual_openbook']['acc']:5.1f}% | "
                f"TR_TW={100*s['twins_closed_book_trivia']['acc']:5.1f}% | "
                f"TRIV={100*s['trivia_ring4']['acc']:5.1f}%"
            )
        return
    if mode == "microscope":
        print("[modal] Running Experiment 1: Real Attention-Bookmark & Head->Parent->Child Microscope on H200...", flush=True)
        mres = run_microscope_h200.remote(per_ring_a=per_ring_a, max_len=max_len, micro_batch=min(micro_batch, 32))
        OUT_LOCAL.mkdir(parents=True, exist_ok=True)
        (OUT_LOCAL / "microscope_toy_bookmarks.json").write_text(json.dumps(mres["report"], indent=2), encoding="utf-8")
        (OUT_LOCAL / "qwen4_bookmark_microscope_half_a.npz").write_bytes(mres["npz_bytes"])
        sz_mb = len(mres["npz_bytes"]) / (1024 * 1024)
        print(f"[modal] SAVED MICROSCOPE TO {OUT_LOCAL} ({mres['elapsed_min']} min, npz={sz_mb:.1f} MiB)!", flush=True)
        print("Blind Half-A Summary:", json.dumps(mres["report"]["blind_half_a_summary"], indent=2))
        return
    if mode == "parity":
        print("[modal] Running 60s exact parity & top-5 prediction audit on H200...", flush=True)
        pres = run_parity_h200.remote()
        print("[modal] PARITY DONE! max_mlp_diff=", pres["max_mlp_diff"], flush=True)
        return
    if mode in ("cache", "all"):
        print("[modal] Step 1: Caching Qwen/Qwen4-35B-A3B on cheap CPU container (hf_transfer)...", flush=True)
        cres = cache_qwen4_weights.remote()
        print("[modal] Cache result:", json.dumps(cres, indent=2), flush=True)
    if mode in ("run", "all", "stage23"):
        skip_s1 = (mode == "stage23")
        print(f"[modal] Step 2: Running {'Stage 2->3' if skip_s1 else 'Stage 1->2->3'} on Modal {gpu}...", flush=True)
        fn = run_all_h200 if gpu.upper() == "H200" else run_all_h100
        res = fn.remote(per_ring_a=per_ring_a, per_ring_b=per_ring_b, max_len=max_len, micro_batch=micro_batch, skip_stage1=skip_s1)
        OUT_LOCAL.mkdir(parents=True, exist_ok=True)
        (OUT_LOCAL / "stage1_qwen4_baseline_and_ple.json").write_text(json.dumps(res["stage1"], indent=2))
        (OUT_LOCAL / "locked_qwen4_bookmark_core_manifest.json").write_text(json.dumps(res["manifest"], indent=2))
        (OUT_LOCAL / "stage2_qwen4_end2end_half_b_results.json").write_text(json.dumps(res["stage2_eval"], indent=2))
        (OUT_LOCAL / "sealed_half_b_diag.npz").write_bytes(res["sealed_diag_bytes"])
        print(f"\n[modal] SAVED ALL RESULTS TO {OUT_LOCAL} (total {res['elapsed_min']} min)!", flush=True)
        print("\n=== STAGE 1: 56B (WITH PLE) vs 35B (PLE-OFF) ===")
        print("56B:", json.dumps(res["stage1"]["half_b_untouched_56B_with_PLE"]["summary"], indent=2))
        print("35B:", json.dumps(res["stage1"]["half_b_35B_PLE_OFF"]["summary"], indent=2))
        print("\n=== STAGE 3: FULL 40-LAYER END-TO-END HALF-B (6 VARIANTS) ===")
        for vn, vd in res["stage2_eval"]["variants"].items():
            s = vd["summary"]
            print(
                f"  {vn:32s} | mass={str(vd['est_mass_B']):>5}B | kept_w={vd['mean_natural_kept_w']:.3f} | "
                f"REAS={100*s['reasoning_5ring']['acc']:5.1f}% (p={s['reasoning_5ring']['mean_prob']:.3f}) | "
                f"CODE={100*s['coding_craft_ring3']['acc']:5.1f}% | "
                f"CF_TW={100*s['twins_counterfactual_openbook']['acc']:5.1f}% | "
                f"TRIV_TW={100*s['twins_closed_book_trivia']['acc']:5.1f}% | "
                f"TRIV={100*s['trivia_ring4']['acc']:5.1f}% (p={s['trivia_ring4']['mean_prob']:.3f})"
            )
