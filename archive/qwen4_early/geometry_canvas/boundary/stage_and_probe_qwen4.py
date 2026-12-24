#!/usr/bin/env python3
"""Isolated Boundary Adapter: Stream `Qwen/Qwen4-35B-A3B` layer-by-layer on remote GPUs (`$0` Modal spend).

Strictly respects the GEMINI.md Blind Build-vs-Exam Firewall:
  - Discovery Canvas (`qwen4_35b_half_a_canvas.npz`): built 100% from undifferentiated `Half-A`
    trajectories (ZERO ring/task labels, ZERO Half-B, ZERO Holdout).
  - Read-Only Baseline & PLE-Off Diagnostic (`stage1_qwen4_baseline_and_ple.json` +
    `sealed_half_b_diag.npz`): evaluates untouched `56B` (`35B` backbone + `20.5B` PLE N-gram table)
    and `35B` (`PLE-Off`) strictly on `Half-B` (`0` Holdout tokens touched!).

Memory-safe streaming architecture:
  - Loads ONE `Qwen4MoeTextDecoderLayer` (~1.6 GB bf16) at a time onto GPU -> peak VRAM < 6 GB.
  - Gathers the `20.5B` PLE N-gram embedding table (`128` shards) row-by-row from disk without ever
    allocating the 41 GB full table in RAM -> peak CPU RAM < 6 GB (`0.0` exact parity!).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BOUNDARY_DIR = Path(__file__).resolve().parent
CANVAS_DIR = BOUNDARY_DIR.parent
LAB_DIR = CANVAS_DIR.parent
for _p in (str(CANVAS_DIR), str(BOUNDARY_DIR), str(LAB_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from canvas_api import UnifiedBookmarkTreeCanvas, save_canvas  # noqa: E402


def set_exact_det() -> None:
    torch.manual_seed(0)
    np.random.seed(0)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def resolve_device_and_dtype() -> Tuple[torch.device, torch.dtype, bool]:
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        major, _ = torch.cuda.get_device_capability(dev)
        use_bf16 = (major >= 8) and torch.cuda.is_bf16_supported()
        return dev, (torch.bfloat16 if use_bf16 else torch.float16), use_bf16
    return torch.device("cpu"), torch.float32, False


def _atomic_json_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_q4_", suffix=".json", dir=str(path.parent))
    os.close(fd)
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False)
        os.replace(tmp, str(path))
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def effective_rank_from_matrix(X: torch.Tensor, max_rows: int = 2048) -> Tuple[float, int, int]:
    """Deterministic spectral entropy effective rank, r95, and r99 of token matrix `[N, D]`."""
    with torch.no_grad():
        N = X.shape[0]
        if N > max_rows:
            step = max(1, N // max_rows)
            X = X[::step][:max_rows]
        Xf = X.float()
        if Xf.shape[0] < 2:
            return 1.0, 1, 1
        s = torch.linalg.svdvals(Xf)
        e = s * s
        tot = float(e.sum().item())
        if tot <= 1e-12:
            return 1.0, 1, 1
        p = (e / tot).clamp_min(1e-15)
        ent = float(-(p * p.log()).sum().item())
        eff = float(math.exp(ent))
        cdf = torch.cumsum(p, dim=0)
        r95 = int((cdf < 0.95).sum().item()) + 1
        r99 = int((cdf < 0.99).sum().item()) + 1
        return eff, r95, r99


def sharded_ngram_gather_multi(
    ngram_ids_list: List[torch.Tensor],          # list of [B_i, T_i, H_ng] int64 on CPU
    valid_masks_list: List[Optional[torch.Tensor]],  # list of [B_i, T_i] bool or None
    shard_specs: List[Tuple[Path, str]],         # ordered shard_0 .. shard_{S-1}
    dtype: torch.dtype,
    chunk_rows: int = 65536,                     # 65536 * 128 * 2B = 16 MiB sequential read buffer!
) -> List[torch.Tensor]:
    """Exact 0.0 bit-identical ONE-PASS sequential-chunked gather for multiple batches simultaneously.

    Reads each of the 128 PLE shards ONCE in sequential 16 MiB chunks (zero random NFS seek storms,
    peak RAM ~16 MiB, ~30-45s total for all 41 GB across both Half-A and Half-B combined!).
    """
    import struct

    # Flatten all active lookup IDs across all batches into one combined vector
    active_ids_parts: List[torch.Tensor] = []
    meta_batches: List[Tuple[int, int, int, torch.Tensor, int, int]] = []
    ptr = 0
    for ngram_ids, vm in zip(ngram_ids_list, valid_masks_list):
        B, T, H = ngram_ids.shape
        ids_3d = ngram_ids.cpu().long()
        if vm is not None:
            active_pos = vm.cpu().bool().unsqueeze(-1).expand(B, T, H).reshape(-1)
        else:
            active_pos = torch.ones(B * T * H, dtype=torch.bool)
        a_ids = ids_3d.reshape(-1)[active_pos]
        n_a = int(a_ids.numel())
        active_ids_parts.append(a_ids)
        meta_batches.append((B, T, H, active_pos, ptr, ptr + n_a))
        ptr += n_a

    all_active_ids = torch.cat(active_ids_parts, dim=0)
    out_active: Optional[torch.Tensor] = None
    head_dim_final = 0
    row_offset = 0
    dtype_map = {
        "BF16": (torch.bfloat16, 2),
        "F16": (torch.float16, 2),
        "F32": (torch.float32, 4),
    }

    header_cache: Dict[Path, Tuple[int, Dict[str, Any]]] = {}
    t0 = time.time()
    n_shards = len(shard_specs)

    # Group contiguous reads by file header
    for si, (shard_path, key) in enumerate(shard_specs):
        if shard_path not in header_cache:
            with open(shard_path, "rb") as fh:
                hlen = struct.unpack("<Q", fh.read(8))[0]
                hdr = json.loads(fh.read(hlen).decode("utf-8"))
            header_cache[shard_path] = (8 + hlen, hdr)
        data_base, hdr = header_cache[shard_path]
        meta = hdr[key]
        n_rows, head_dim = int(meta["shape"][0]), int(meta["shape"][1])
        src_dtype, elem_bytes = dtype_map[meta["dtype"]]
        tensor_base = data_base + int(meta["data_offsets"][0])
        row_bytes = head_dim * elem_bytes

        if out_active is None:
            head_dim_final = head_dim
            out_active = torch.empty((all_active_ids.numel(), head_dim), dtype=dtype, device="cpu")

        s_mask = (all_active_ids >= row_offset) & (all_active_ids < row_offset + n_rows)
        if bool(s_mask.any().item()):
            s_pos = s_mask.nonzero(as_tuple=False).squeeze(1)
            local_ids = all_active_ids[s_pos] - row_offset
            # Stream this shard sequentially in 16 MiB chunks (zero random NFS seeks, 16 MiB peak RAM!)
            with open(shard_path, "rb") as fh:
                fh.seek(tensor_base)
                c_start = 0
                while c_start < n_rows:
                    c_len = min(chunk_rows, n_rows - c_start)
                    raw = fh.read(c_len * row_bytes)
                    c_mask = (local_ids >= c_start) & (local_ids < c_start + c_len)
                    if bool(c_mask.any().item()):
                        c_tbl = torch.frombuffer(bytearray(raw), dtype=src_dtype).view(c_len, head_dim)
                        c_idx = local_ids[c_mask] - c_start
                        out_active[s_pos[c_mask]] = c_tbl[c_idx].to(dtype)
                    c_start += c_len
        row_offset += n_rows
        if (si + 1) % 32 == 0 or si == n_shards - 1:
            print(f"  [PLE sequential stream] {si+1}/{n_shards} shards in {time.time()-t0:.1f}s", flush=True)

    assert out_active is not None
    results: List[torch.Tensor] = []
    for B, T, H, active_pos, p0, p1 in meta_batches:
        out_full = torch.zeros((B * T * H, head_dim_final), dtype=dtype, device="cpu")
        out_full[active_pos] = out_active[p0:p1]
        results.append(out_full.view(B, T, H * head_dim_final))
    return results


def sharded_ngram_gather(
    ngram_ids: torch.Tensor,
    shard_specs: List[Tuple[Path, str]],
    dtype: torch.dtype,
    valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    return sharded_ngram_gather_multi([ngram_ids], [valid_mask], shard_specs, dtype=dtype)[0]


def compute_qwen4_ngram_ids(
    ple_emb_mod: Any,
    input_ids: torch.Tensor,
    conv_mask: Optional[torch.Tensor] = None,
    eos_token_id: int = 248044,
) -> torch.Tensor:
    """Exact `Qwen4MoeTextNGramEmbedding` hash ID computation matching `modeling_qwen4_moe.py`."""
    ids = input_ids.long().cpu()
    if conv_mask is not None:
        ids = torch.where(conv_mask.bool().cpu(), ids, eos_token_id)
    prev = ids.new_full((ids.shape[0], ple_emb_mod.context_len), ple_emb_mod.eos_token_id)
    token_history = torch.cat([prev, ids], dim=-1)
    shifted = [ple_emb_mod._shift_right_ignore_eos(token_history, s) for s in range(ple_emb_mod.ngram_size)]
    mult = ple_emb_mod.layer_multipliers.cpu()
    v_sizes = ple_emb_mod.ngram_heads_vocab_sizes.cpu()
    offsets = ple_emb_mod.ngram_heads_offsets.cpu()
    blocks = []
    for ngram in range(2, ple_emb_mod.ngram_size + 1):
        start_idx = (ngram - 2) * ple_emb_mod.heads_per_ngram
        end_idx = start_idx + ple_emb_mod.heads_per_ngram
        mixed = shifted[0] * mult[0]
        for pos in range(1, ngram):
            mixed = torch.bitwise_xor(mixed, shifted[pos] * mult[pos])
        ngram_ids = torch.remainder(mixed.unsqueeze(-1), v_sizes[start_idx:end_idx].view(1, 1, -1))
        blocks.append(ngram_ids + offsets[start_idx:end_idx].view(1, 1, -1))
    return torch.cat(blocks, dim=-1)[:, -ids.shape[1] :]


def ensure_qwen4_cached(repo_id: str, cache_dir: Path) -> Tuple[Path, Dict[str, Any], Dict[str, str]]:
    """Download config, tokenizer, index, and ONLY text+PLE shards into `cache_dir` (resumable)."""
    from huggingface_hub import hf_hub_download

    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_files = [
        "config.json",
        "tokenizer_config.json",
        "tiktoken.model",
        "tokenization_qwen4.py",
        "encoding_qwen4.py",
        "tokenizer-compat/tokenizer.json",
        "tokenizer-compat/tokenizer_config.json",
        "tokenizer-compat/vocab.json",
        "tokenizer-compat/merges.txt",
        "model.safetensors.index.json",
    ]
    for fn in meta_files:
        try:
            hf_hub_download(repo_id=repo_id, filename=fn, local_dir=str(cache_dir))
        except Exception as e:
            print(f"[stage] optional meta {fn} skipped: {e}", flush=True)

    cfg = json.loads((cache_dir / "config.json").read_text(encoding="utf-8"))
    idx = json.loads((cache_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm: Dict[str, str] = idx["weight_map"]

    needed_shards = sorted(
        {
            shard
            for k, shard in wm.items()
            if k.startswith("model.language_model.") or k == "lm_head.weight"
        }
    )
    all_shards = sorted(set(wm.values()))
    print(
        f"[stage] {repo_id}: need {len(needed_shards)}/{len(all_shards)} text+PLE shards "
        f"(skipping pure vision/MTP shards)",
        flush=True,
    )
    t0 = time.time()
    for i, shard in enumerate(needed_shards):
        dst = cache_dir / shard
        if not dst.exists():
            print(f"[stage] downloading [{i+1}/{len(needed_shards)}] {shard} ...", flush=True)
            hf_hub_download(repo_id=repo_id, filename=shard, local_dir=str(cache_dir))
    print(f"[stage] all {len(needed_shards)} shards ready in {time.time()-t0:.1f}s at {cache_dir}", flush=True)
    return cache_dir, cfg, wm


def load_tensors_by_prefix(
    cache_dir: Path,
    weight_map: Dict[str, str],
    prefixes: Sequence[str],
    exclude_substrings: Sequence[str] = ("ngram_embedding.shard_",),
    device: str = "cpu",
) -> Dict[str, torch.Tensor]:
    """Load exact tensors matching `prefixes` from local safetensors shards onto `device`."""
    from safetensors import safe_open

    by_shard: Dict[str, List[str]] = {}
    for k, shard in weight_map.items():
        if any(k.startswith(p) for p in prefixes):
            if any(ex in k for ex in exclude_substrings):
                continue
            by_shard.setdefault(shard, []).append(k)
    out: Dict[str, torch.Tensor] = {}
    for shard, keys in sorted(by_shard.items()):
        with safe_open(str(cache_dir / shard), framework="pt", device=device) as f:
            for k in keys:
                out[k] = f.get_tensor(k)
    return out


def select_stratified_prompts(
    suite_path: Path,
    per_ring_a: int,
    per_ring_b: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
    """Select deterministic stratified Half-A (undifferentiated) and Half-B (baseline) subsets.

    STRICT FIREWALL: Holdout split is NEVER loaded or returned.
    """
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    rings: List[str] = list(suite["rings"])
    prompts: List[Dict[str, Any]] = suite["prompts"]

    half_a: List[Dict[str, Any]] = []
    half_b: List[Dict[str, Any]] = []
    for r in rings:
        pa = [p for p in prompts if p["ring"] == r and p["split"] == "half_a"]
        pb = [p for p in prompts if p["ring"] == r and p["split"] == "half_b"]
        # Deterministic even stride across subfamilies
        if per_ring_a < len(pa):
            idx_a = np.linspace(0, len(pa) - 1, per_ring_a, dtype=int)
            pa = [pa[int(i)] for i in idx_a]
        if per_ring_b < len(pb):
            idx_b = np.linspace(0, len(pb) - 1, per_ring_b, dtype=int)
            pb = [pb[int(i)] for i in idx_b]
        half_a.extend(pa)
        half_b.extend(pb)

    assert all(p["split"] == "half_a" for p in half_a)
    assert all(p["split"] == "half_b" for p in half_b)
    return half_a, half_b, rings


QWEN4_SYSTEM_PROMPT = "Answer with only the exact short answer word or number, no extra text."


def load_qwen4_tokenizer(cache_dir: Path) -> Any:
    """Load official Qwen4Tokenizer (native tiktoken + Qwen4ChatEncoder) even when optional `xgrammar` is absent."""
    from transformers import AutoTokenizer

    cache_p = Path(cache_dir)
    try:
        tok = AutoTokenizer.from_pretrained(str(cache_p), trust_remote_code=True)
        if hasattr(tok, "tokenize_segment"):
            return tok
    except Exception:
        pass

    # Direct instantiation of official Qwen4Tokenizer (avoids HF's AST check on optional `xgrammar` inside init_xgrammar)
    try:
        import importlib.util
        import types
        from tokenizers import AddedToken

        enc_file = cache_p / "encoding_qwen4.py"
        tok_file = cache_p / "tokenization_qwen4.py"
        tik_file = cache_p / "tiktoken.model"
        if enc_file.exists() and tok_file.exists() and tik_file.exists():
            pkg_name = "_qwen4_native_tok_pkg"
            if pkg_name not in sys.modules:
                pkg = types.ModuleType(pkg_name)
                pkg.__path__ = [str(cache_p)]
                sys.modules[pkg_name] = pkg
            spec_e = importlib.util.spec_from_file_location(f"{pkg_name}.encoding_qwen4", str(enc_file))
            assert spec_e is not None and spec_e.loader is not None
            mod_e = importlib.util.module_from_spec(spec_e)
            sys.modules[f"{pkg_name}.encoding_qwen4"] = mod_e
            spec_e.loader.exec_module(mod_e)

            spec_t = importlib.util.spec_from_file_location(f"{pkg_name}.tokenization_qwen4", str(tok_file))
            assert spec_t is not None and spec_t.loader is not None
            mod_t = importlib.util.module_from_spec(spec_t)
            sys.modules[f"{pkg_name}.tokenization_qwen4"] = mod_t
            spec_t.loader.exec_module(mod_t)

            cfg_p = cache_p / "tokenizer_config.json"
            cfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.exists() else {}
            atd_raw = cfg.get("added_tokens_decoder") or {}
            atd = {int(k): (v if isinstance(v, AddedToken) else AddedToken(**v)) for k, v in atd_raw.items()}
            return mod_t.Qwen4Tokenizer(
                vocab_file=str(tik_file),
                eos_token=cfg.get("eos_token", "<|im_end|>"),
                pad_token=cfg.get("pad_token", "<|endoftext|>"),
                additional_special_tokens=cfg.get("additional_special_tokens"),
                added_tokens_decoder=atd,
            )
    except Exception:
        pass

    tok_dir = cache_p / "tokenizer-compat" if (cache_p / "tokenizer-compat" / "tokenizer.json").exists() else cache_p
    tok = AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=False)
    jinja_p = cache_p / "tokenizer-compat" / "chat_template.jinja"
    if jinja_p.exists() and not getattr(tok, "chat_template", None):
        tok.chat_template = jinja_p.read_text(encoding="utf-8")
    return tok


def _format_chat_ids(tokenizer: Any, prompt_text: str) -> List[int]:
    """Render official Qwen4 chat template with reasoning_effort='off' (identical for every prompt)."""
    msgs = [
        {"role": "system", "content": QWEN4_SYSTEM_PROMPT},
        {"role": "user", "content": prompt_text},
    ]
    for kw in ({"reasoning_effort": "off"}, {"enable_thinking": False}, {}):
        try:
            out = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, **kw)
            if hasattr(out, "input_ids"):
                out = out["input_ids"]
            elif isinstance(out, dict):
                out = out["input_ids"]
            if isinstance(out, list) and out and isinstance(out[0], list):
                out = out[0]
            return [int(x) for x in out]
        except Exception:
            continue
    return [int(x) for x in tokenizer.encode(prompt_text, add_special_tokens=False)]


def get_chat_prefix_len(tokenizer: Any) -> int:
    """Length of the identical constant system prefix shared by all prompts (100% blind!)."""
    s1 = _format_chat_ids(tokenizer, "ALPHA")
    s2 = _format_chat_ids(tokenizer, "OMEGA")
    k = 0
    while k < min(len(s1), len(s2)) and s1[k] == s2[k]:
        k += 1
    return k


def tokenize_batch(
    tokenizer: Any,
    prompts: List[Dict[str, Any]],
    max_len: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[Tuple[int, int]]]:
    """Right-pad official Qwen4 chat-templated prompts deterministically.

    Returns `(input_ids, attn_mask, last_pos, ans_toks)`.
    NEVER allows a pure-whitespace token (e.g., Qwen4 `' '` = 220 from `' 5'`) to count as a target hit!
    """
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    prefix_len = get_chat_prefix_len(tokenizer)
    seqs: List[List[int]] = []
    ans_toks: List[Tuple[int, int]] = []
    for p in prompts:
        ids = _format_chat_ids(tokenizer, p["prompt"])
        if len(ids) > max_len:
            if 0 < prefix_len < max_len - 16:
                ids = ids[:prefix_len] + ids[-(max_len - prefix_len) :]
            else:
                ids = ids[-max_len:]
        seqs.append(ids)
        ans_clean = p["answer"].strip()
        ls_ids = tokenizer.encode(ans_clean, add_special_tokens=False)
        sp_ids = tokenizer.encode(" " + ans_clean, add_special_tokens=False)
        t_ls = int(ls_ids[0]) if ls_ids else -1
        t_sp = t_ls
        if sp_ids:
            cand = int(sp_ids[0])
            # Only allow leading-space alias if it is NOT pure whitespace (fixes `' 5' -> [220, 20]` bug!)
            if tokenizer.decode([cand]).strip() != "":
                t_sp = cand
        ans_toks.append((t_ls, t_sp))

    T_max = max(len(s) for s in seqs)
    B = len(seqs)
    input_ids = torch.full((B, T_max), int(pad_id), dtype=torch.long)
    attn_mask = torch.zeros((B, T_max), dtype=torch.long)
    last_pos = torch.zeros(B, dtype=torch.long)
    for i, s in enumerate(seqs):
        L = len(s)
        input_ids[i, :L] = torch.tensor(s, dtype=torch.long)
        attn_mask[i, :L] = 1
        last_pos[i] = L - 1
    return input_ids, attn_mask, last_pos, ans_toks


@torch.no_grad()
def _run_attention_with_head_telemetry(
    layer: Any,
    h_in: torch.Tensor,            # [B, T, D]
    position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    indexed_mask: Any,
    conv_mask: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run exact official Qwen4 linear/full attention and capture per-head output norms `[B, T, H]`."""
    head_norms_box: List[torch.Tensor] = []

    if layer.layer_type == "linear_attention":
        mod = layer.linear_attn
        n_heads = mod.num_v_heads
        h_dim = mod.head_v_dim

        def _pre_hook(_m: nn.Module, args: Tuple[torch.Tensor, ...]) -> None:
            x = args[0]  # [B, T, n_heads * h_dim]
            head_norms_box.append(x.float().view(*x.shape[:-1], n_heads, h_dim).norm(dim=-1))

        handle = mod.out_proj.register_forward_pre_hook(_pre_hook)
        try:
            out = mod(h_in, cache=None, attention_mask=conv_mask)
        finally:
            handle.remove()
    else:
        mod = layer.self_attn
        n_heads = mod.config.num_attention_heads
        h_dim = mod.head_dim

        def _pre_hook(_m: nn.Module, args: Tuple[torch.Tensor, ...]) -> None:
            x = args[0]  # [B, T, n_heads * h_dim]
            head_norms_box.append(x.float().view(*x.shape[:-1], n_heads, h_dim).norm(dim=-1))

        handle = mod.o_proj.register_forward_pre_hook(_pre_hook)
        try:
            out, _ = mod(h_in, position_embeddings, attention_mask=indexed_mask, cache=None)
        finally:
            handle.remove()

    return out, head_norms_box[0]


@torch.no_grad()
def _score_logits_half_b(
    logits: torch.Tensor,          # [B, V] fp32 on device
    prompts_b: List[Dict[str, Any]],
    ans_toks_b: List[Tuple[int, int]],
    rings: List[str],
    tokenizer: Any,
) -> Dict[str, Any]:
    """Compute exact per-ring + Counterfactual-vs-Trivia Twin scorecard on Half-B."""
    B, V = logits.shape
    # Identify whitespace/punctuation-only special tokens only for nonsp metric parity
    log_probs = F.log_softmax(logits, dim=-1)
    probs = log_probs.exp()
    top1_ids = logits.argmax(dim=-1).cpu().tolist()

    per_prompt: List[Dict[str, Any]] = []
    for i, p in enumerate(prompts_b):
        t_raw, t_ls = ans_toks_b[i]
        # Best of raw or lstrip target token (exact match to Kimi harness)
        p_raw = float(probs[i, t_raw].item()) if 0 <= t_raw < V else 0.0
        p_ls = float(probs[i, t_ls].item()) if 0 <= t_ls < V else 0.0
        if p_ls > p_raw:
            t_use = t_ls
            prob_use = p_ls
            logp_use = float(log_probs[i, t_ls].item())
        else:
            t_use = t_raw
            prob_use = p_raw
            logp_use = float(log_probs[i, t_raw].item())
        # Margin against best competing token
        row = logits[i]
        t_logit = float(row[t_use].item())
        top2_vals, top2_idx = torch.topk(row, k=2)
        if int(top2_idx[0].item()) == t_use:
            comp_logit = float(top2_vals[1].item())
        else:
            comp_logit = float(top2_vals[0].item())
        margin = t_logit - comp_logit
        hit = (top1_ids[i] == t_raw) or (top1_ids[i] == t_ls)
        per_prompt.append(
            {
                "id": p["id"],
                "ring": p["ring"],
                "subfamily": p["subfamily"],
                "hit": bool(hit),
                "prob": round(prob_use, 5),
                "logp": round(logp_use, 4),
                "margin": round(margin, 4),
                "pred_id": int(top1_ids[i]),
                "pred_str": tokenizer.decode([top1_ids[i]]) if tokenizer is not None else str(top1_ids[i]),
                "target": p["answer"],
            }
        )

    by_ring: Dict[str, Any] = {}
    for r in rings:
        rs = [x for x in per_prompt if x["ring"] == r]
        if not rs:
            continue
        by_ring[r] = {
            "n": len(rs),
            "acc": round(float(np.mean([x["hit"] for x in rs])), 4),
            "mean_prob": round(float(np.mean([x["prob"] for x in rs])), 4),
            "mean_margin": round(float(np.mean([x["margin"] for x in rs])), 4),
        }

    reas_rings = {"ring1a_abstract", "ring1b_openbook", "ring1c_tools_json", "ring2a_math_cot", "ring2b_code_trace"}
    reas_rows = [x for x in per_prompt if x["ring"] in reas_rings]
    triv_rows = [x for x in per_prompt if x["ring"] == "ring4_encyclopedia"]
    code_rows = [x for x in per_prompt if x["ring"] == "ring3_coding_craft"]
    cf_twins = [x for x in per_prompt if x["subfamily"] == "counterfactual_override_twins"]
    tr_twins = [
        x
        for x in per_prompt
        if x["subfamily"] in ("twins_capitals_geo", "twins_history_lit", "twins_science_chem")
    ]

    def _agg(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not rows:
            return {"n": 0, "acc": 0.0, "mean_prob": 0.0, "mean_margin": 0.0}
        return {
            "n": len(rows),
            "acc": round(float(np.mean([x["hit"] for x in rows])), 4),
            "mean_prob": round(float(np.mean([x["prob"] for x in rows])), 4),
            "mean_margin": round(float(np.mean([x["margin"] for x in rows])), 4),
        }

    # Save 2 representative sample predictions per ring for direct 3-Check Claim Gate inspection
    sample_preds: List[Dict[str, Any]] = []
    for r in rings:
        rs = [x for x in per_prompt if x["ring"] == r]
        sample_preds.extend(rs[:2])

    return {
        "summary": {
            "reasoning_5ring": _agg(reas_rows),
            "coding_craft_ring3": _agg(code_rows),
            "trivia_ring4": _agg(triv_rows),
            "twins_counterfactual_openbook": _agg(cf_twins),
            "twins_closed_book_trivia": _agg(tr_twins),
        },
        "by_ring": by_ring,
        "sample_predictions": sample_preds,
    }


def run_smoke_test() -> None:
    """Fast local CPU smoke test (<5s) verifying exact 0.0 determinism, sharded PLE parity, and canvas I/O."""
    set_exact_det()
    # Test sharded gather parity with synthetic safetensors
    from safetensors.torch import save_file

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        full_w = torch.randn(64, 16)
        specs = []
        for s in range(4):
            sp = td_p / f"shard_{s}.safetensors"
            key = f"ngram_embedding.shard_{s}.weight"
            save_file({key: full_w[s * 16 : (s + 1) * 16].contiguous()}, str(sp))
            specs.append((sp, key))
        ids = torch.randint(0, 64, (3, 7, 4))
        vm = torch.tensor([[1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1, 1]], dtype=torch.bool)
        got = sharded_ngram_gather(ids, specs, dtype=torch.float32, valid_mask=vm)
        ref = full_w[ids].flatten(-2) * vm.unsqueeze(-1).float()
        diff = float((got - ref).abs().max().item())
        assert diff == 0.0, f"Sharded PLE gather mismatch: {diff}"
        # Also verify BF16 exactness
        sp_bf = td_p / "shard_bf16.safetensors"
        w_bf = full_w.to(torch.bfloat16)
        save_file({"k": w_bf.contiguous()}, str(sp_bf))
        got_bf = sharded_ngram_gather(ids, [(sp_bf, "k")], dtype=torch.bfloat16, valid_mask=vm)
        ref_bf = w_bf[ids].flatten(-2) * vm.unsqueeze(-1).to(torch.bfloat16)
        assert float((got_bf.float() - ref_bf.float()).abs().max().item()) == 0.0

        # Test canvas save/load roundtrip
        R, H, P, C, S = 4, 8, 16, 32, 32
        canvas = UnifiedBookmarkTreeCanvas(
            n_rungs=R,
            n_bookmarks_per_rung=H,
            n_parents_per_rung=P,
            n_children_per_parent=C,
            n_shared_per_rung=S,
            bookmark_valid=np.ones((R, H), dtype=bool),
            bookmark_is_full=np.array([[False] * H, [False] * H, [False] * H, [True] * H]),
            bookmark_all_amp=np.ones((R, H), dtype=np.float32),
            bookmark_dec_amp=np.ones((R, H), dtype=np.float32),
            bookmark_dec_cv=np.full((R, H), 0.5, dtype=np.float32),
            bookmark_parent_align=np.full((R, H), 0.5, dtype=np.float32),
            bookmark_mass=np.full((R, H), 1e6, dtype=np.float32),
            parent_freq=np.full((R, P), 0.1, dtype=np.float32),
            parent_mean_w=np.full((R, P), 0.1, dtype=np.float32),
            parent_breadth=np.full((R, P), 0.5, dtype=np.float32),
            parent_tail_spike=np.full((R, P), 2.0, dtype=np.float32),
            parent_bookmark_dep=np.full((R, P), 0.4, dtype=np.float32),
            parent_ngram_dep=np.full((R, P), 0.2, dtype=np.float32),
            parent_mass=np.full((R, P), 3e6, dtype=np.float32),
            parent_trans_idx=np.zeros((R - 1, P, 4), dtype=np.int16),
            parent_trans_val=np.zeros((R - 1, P, 4), dtype=np.float16),
            child_mean_abs=np.ones((R, P, C), dtype=np.float16),
            child_pos_pos_frac=np.full((R, P, C), 0.6, dtype=np.float16),
            child_neg_neg_frac=np.full((R, P, C), 0.2, dtype=np.float16),
            child_bookmark_dep=np.full((R, P, C), 0.5, dtype=np.float16),
            child_tail_spike=np.full((R, P, C), 3.0, dtype=np.float16),
            child_active_frac=np.full((R, P, C), 0.3, dtype=np.float16),
            child_out_norm=np.ones((R, P, C), dtype=np.float16),
            shared_mean_abs=np.ones((R, S), dtype=np.float32),
            shared_pos_pos_frac=np.full((R, S), 0.5, dtype=np.float32),
            shared_neg_neg_frac=np.full((R, S), 0.2, dtype=np.float32),
            shared_bookmark_dep=np.full((R, S), 0.4, dtype=np.float32),
            shared_tail_spike=np.full((R, S), 2.5, dtype=np.float32),
            shared_active_frac=np.full((R, S), 0.5, dtype=np.float32),
            shared_out_norm=np.ones((R, S), dtype=np.float32),
            rung_resid_eff_rank=np.full(R, 32.0, dtype=np.float32),
            rung_shared_eff_rank=np.full(R, 16.0, dtype=np.float32),
            rung_attn_eff_rank=np.full(R, 12.0, dtype=np.float32),
            rung_routed_eff_rank=np.full(R, 24.0, dtype=np.float32),
            rung_no_dc_guard=np.array([False, False, False, True]),
            total_backbone_mass=35e9,
            ngram_table_mass=20.5e9,
            n_discovery_trajectories=100,
        )
        p_out = save_canvas(canvas, td_p / "test_canvas.npz")
        assert p_out.exists()
        st = canvas.summary_stats()
        assert st["n_parents"] == R * P and st["n_no_dc_rungs"] == 1.0

    print("[stage_and_probe_qwen4 SMOKE PASS] sharded_ple_diff=0.0, canvas_io=OK")


@torch.no_grad()
def run_qwen4_probe(args: argparse.Namespace) -> None:
    set_exact_det()
    dev, dtype, use_bf16 = resolve_device_and_dtype()
    t_start = time.time()
    print(f"[qwen4-probe] dev={dev} dtype={dtype} bf16={use_bf16} repo={args.repo_id}", flush=True)

    from transformers import AutoTokenizer
    from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextDecoderLayer,
        Qwen4MoeTextGatedResidual,
        Qwen4MoeTextRotaryEmbedding,
    )

    cache_dir, raw_cfg, wm = ensure_qwen4_cached(args.repo_id, Path(args.cache_dir))
    text_cfg = Qwen4MoeTextConfig(**raw_cfg["text_config"])
    text_cfg._attn_implementation = "sdpa"
    tokenizer = load_qwen4_tokenizer(cache_dir)
    prefix_len = get_chat_prefix_len(tokenizer)
    print(f"[qwen4-probe] tokenizer={type(tokenizer).__name__} shared_chat_prefix_len={prefix_len}", flush=True)

    # Strictly separated prompt suites: Half-A (undifferentiated discovery) & Half-B (read-only baseline)
    prompts_a, prompts_b, rings = select_stratified_prompts(
        Path(args.suite_path), per_ring_a=args.per_ring_a, per_ring_b=args.per_ring_b
    )
    print(
        f"[qwen4-probe] Firewall OK: Half-A={len(prompts_a)} (undifferentiated) | "
        f"Half-B={len(prompts_b)} (baseline/PLE-off only) | Holdout=0 touched",
        flush=True,
    )

    ids_a, mask_a, last_a, _ = tokenize_batch(tokenizer, prompts_a, max_len=args.max_len)
    ids_b, mask_b, last_b, ans_b = tokenize_batch(tokenizer, prompts_b, max_len=args.max_len)
    Ba, Ta = ids_a.shape
    Bb, Tb = ids_b.shape
    print(f"[qwen4-probe] tokenized: Half-A=({Ba}, {Ta}), Half-B=({Bb}, {Tb})", flush=True)

    R = text_cfg.num_hidden_layers  # 40
    D = text_cfg.hidden_size        # 2048
    HC = text_cfg.hc_count          # 4
    P = text_cfg.num_experts        # 256
    C = text_cfg.moe_intermediate_size  # 512
    S = text_cfg.shared_expert_intermediate_size  # 512
    H_max = max(text_cfg.num_attention_heads, text_cfg.linear_num_value_heads)  # 32
    K_tr = 16

    # 1. Embed tokens once on GPU, keep activations resident on GPU (~2.5 GB VRAM -> <1.5 GB CPU RAM!)
    emb_sd = load_tensors_by_prefix(cache_dir, wm, ["model.language_model.embed_tokens.weight"], device=str(dev))
    w_emb = emb_sd["model.language_model.embed_tokens.weight"].to(device=dev, dtype=dtype)
    h_a = F.embedding(ids_a.to(dev), w_emb).repeat(1, 1, HC)
    h_a_nople = h_a.clone()
    h_b = F.embedding(ids_b.to(dev), w_emb).repeat(1, 1, HC)
    h_b_nople = h_b.clone()
    del w_emb, emb_sd
    torch.cuda.empty_cache()

    # Precompute rotary embeddings once on GPU; build exact compression/recurrent masks per micro-batch cleanly
    rotary = Qwen4MoeTextRotaryEmbedding(config=text_cfg).to(device=dev)

    def _make_pe(ids_x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        Bx, Tx = ids_x.shape
        pos = torch.arange(Tx, device=dev).view(1, 1, -1).expand(3, Bx, -1)
        dummy = torch.zeros((Bx, Tx, D), device=dev, dtype=dtype)
        pe = rotary(dummy, pos)
        return (pe[0], pe[1])

    def _make_mb_masks(mask_sub: torch.Tensor) -> Tuple[Any, Optional[torch.Tensor]]:
        Bx, Tx = mask_sub.shape
        dummy = torch.zeros((Bx, Tx, D), device=dev, dtype=dtype)
        mk = {"config": text_cfg, "inputs_embeds": dummy, "attention_mask": mask_sub.to(dev), "cache": None}
        idx_m = create_compression_mask(**mk)
        conv_m = create_recurrent_attention_mask(**mk)
        return idx_m, conv_m

    pe_a = _make_pe(ids_a)
    pe_b = _make_pe(ids_b)
    del rotary

    # Allocate discovery Canvas arrays (strictly Half-A, undifferentiated!)
    bk_valid = np.zeros((R, H_max), dtype=bool)
    bk_is_full = np.zeros((R, H_max), dtype=bool)
    bk_all_amp = np.zeros((R, H_max), dtype=np.float32)
    bk_dec_amp = np.zeros((R, H_max), dtype=np.float32)
    bk_dec_cv = np.zeros((R, H_max), dtype=np.float32)
    bk_par_align = np.zeros((R, H_max), dtype=np.float32)
    bk_mass = np.zeros((R, H_max), dtype=np.float32)

    par_freq = np.zeros((R, P), dtype=np.float32)
    par_mean_w = np.zeros((R, P), dtype=np.float32)
    par_breadth = np.zeros((R, P), dtype=np.float32)
    par_tail_spike = np.zeros((R, P), dtype=np.float32)
    par_bk_dep = np.zeros((R, P), dtype=np.float32)
    par_ngram_dep = np.zeros((R, P), dtype=np.float32)
    par_mass = np.zeros((R, P), dtype=np.float32)
    par_trans_idx = np.zeros((R - 1, P, K_tr), dtype=np.int16)
    par_trans_val = np.zeros((R - 1, P, K_tr), dtype=np.float16)

    ch_mean_abs = np.zeros((R, P, C), dtype=np.float16)
    ch_pp_frac = np.zeros((R, P, C), dtype=np.float16)
    ch_nn_frac = np.zeros((R, P, C), dtype=np.float16)
    ch_bk_dep = np.zeros((R, P, C), dtype=np.float16)
    ch_tail_spike = np.zeros((R, P, C), dtype=np.float16)
    ch_act_frac = np.zeros((R, P, C), dtype=np.float16)
    ch_out_norm = np.zeros((R, P, C), dtype=np.float16)

    sh_mean_abs = np.zeros((R, S), dtype=np.float32)
    sh_pp_frac = np.zeros((R, S), dtype=np.float32)
    sh_nn_frac = np.zeros((R, S), dtype=np.float32)
    sh_bk_dep = np.zeros((R, S), dtype=np.float32)
    sh_tail_spike = np.zeros((R, S), dtype=np.float32)
    sh_act_frac = np.zeros((R, S), dtype=np.float32)
    sh_out_norm = np.zeros((R, S), dtype=np.float32)

    r_resid_er = np.zeros(R, dtype=np.float32)
    r_sh_er = np.zeros(R, dtype=np.float32)
    r_attn_er = np.zeros(R, dtype=np.float32)
    r_routed_er = np.zeros(R, dtype=np.float32)
    r_no_dc = np.zeros(R, dtype=bool)

    # Read-only Half-B ring diagnostic arrays (saved ONLY to sealed_exam file, NEVER in canvas!)
    n_rings = len(rings)
    ring_idx_b = np.array([rings.index(p["ring"]) for p in prompts_b], dtype=np.int64)
    hb_par_ring_w = np.zeros((R, n_rings, P), dtype=np.float32)
    hb_par_ring_dec_w = np.zeros((R, n_rings, P), dtype=np.float32)
    hb_head_ring_dec = np.zeros((R, n_rings, H_max), dtype=np.float32)

    prev_par_tok_w: Optional[torch.Tensor] = None  # [N_valid_a, P] fp32 on CPU for Parent->Grandchild transitions
    total_backbone_mass = float(2 * text_cfg.vocab_size * D)  # embed + lm_head
    ngram_table_mass = 0.0

    # Valid non-prefix & decision-tip masks for Half-A (excludes identical shared system header!)
    pos_a = torch.arange(Ta).unsqueeze(0).expand(Ba, Ta)
    valid_a_bool = mask_a.bool()
    nonsink_a_bool = valid_a_bool & (pos_a >= max(1, prefix_len))
    dec_a_bool = pos_a == last_a.unsqueeze(1)
    n_ns_a = int(nonsink_a_bool.sum().item())
    seq_of_ns_a = torch.arange(Ba).unsqueeze(1).expand(Ba, Ta)[nonsink_a_bool]  # [n_ns_a]

    pos_b = torch.arange(Tb).unsqueeze(0).expand(Bb, Tb)
    valid_b_bool = mask_b.bool()
    dec_b_bool = pos_b == last_b.unsqueeze(1)

    mb = int(args.micro_batch)

    # 2. Stream all 40 layers one at a time!
    for L in range(R):
        tl = time.time()
        prefix = f"model.language_model.layers.{L}."
        sd_raw = load_tensors_by_prefix(cache_dir, wm, [prefix], device=str(dev))
        sd_local = {
            k[len(prefix) :]: (v if ("A_log" in k or "dt_bias" in k) else v.to(dtype=dtype))
            for k, v in sd_raw.items()
        }
        del sd_raw

        # Instantiate single layer on meta (avoids allocating 41 GB PLE embedding!), then materialize non-PLE params
        with torch.device("meta"):
            layer = Qwen4MoeTextDecoderLayer(text_cfg, layer_idx=L)
        # Materialize all buffers/params from sd_local cleanly
        if layer.ple is not None:
            # Remove huge ngram_embedding from module so we use exact sharded gather!
            ple_emb_mod = layer.ple.ple_embedding
            layer.ple.ple_embedding = None
        else:
            ple_emb_mod = None

        layer.load_state_dict(sd_local, strict=False, assign=True)
        layer.eval()
        del sd_local

        # Track exact parameter mass of this layer (excluding PLE ngram table)
        layer_params = sum(p.numel() for p in layer.parameters())
        total_backbone_mass += float(layer_params)
        exp_params_each = float(
            (layer.mlp.experts.gate_up_proj[0].numel() + layer.mlp.experts.down_proj[0].numel())
        )
        par_mass[L, :] = exp_params_each

        # Handle Layer 1 PLE (`20.5B` N-gram table) via exact sharded gather!
        if layer.ple is not None:
            assert ple_emb_mod is not None
            # Rebuild buffers on CPU for exact hash math
            from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextNGramEmbedding

            # Recompute deterministic buffers (no weight allocation)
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

            from transformers.models.qwen4_moe.modeling_qwen4_moe import _build_layer_multipliers, _find_nth_prime_after

            hv, ho, tot = [], [], 0
            for hi in range(ple_helper.ngram_heads):
                sz = _find_nth_prime_after(ple_helper.ngram_vocab_size_base - 1, ple_helper.ple_layer_index * ple_helper.ngram_heads + hi + 1)
                hv.append(sz)
                ho.append(tot)
                tot += sz
            # Check if checkpoint provides layer_multipliers buffer
            lm_key = f"{prefix}ple.ple_embedding.layer_multipliers"
            if lm_key in wm:
                lm_t = load_tensors_by_prefix(cache_dir, wm, [lm_key], exclude_substrings=())[lm_key]
                ple_helper.layer_multipliers = lm_t.cpu().long()
            else:
                ple_helper.layer_multipliers = _build_layer_multipliers(
                    ple_helper.unigram_vocab_size, ple_helper.ngram_size, ple_helper.ple_layer_index, ple_helper.seed
                )
            ple_helper.ngram_heads_vocab_sizes = torch.tensor(hv, dtype=torch.long)
            ple_helper.ngram_heads_offsets = torch.tensor(ho, dtype=torch.long)
            # Bind helper method
            ple_helper._shift_right_ignore_eos = Qwen4MoeTextNGramEmbedding._shift_right_ignore_eos.__get__(ple_helper)

            # Gather ordered shard specs `shard_0 .. shard_{S-1}`
            n_parts = int(text_cfg.split_ngram_parts)
            shard_specs: List[Tuple[Path, str]] = []
            for sk in range(n_parts):
                k_name = f"{prefix}ple.ple_embedding.ngram_embedding.shard_{sk}.weight"
                shard_specs.append((cache_dir / wm[k_name], k_name))

            # Count exact PLE ngram table mass from header
            from safetensors import safe_open

            with safe_open(str(shard_specs[0][0]), framework="pt", device="cpu") as f0:
                s0_shape = f0.get_slice(shard_specs[0][1]).get_shape()
            ngram_table_mass = float(s0_shape[0] * s0_shape[1] * n_parts)
            print(f"[L{L:02d}] PLE N-gram table: {n_parts} shards x {s0_shape} = {ngram_table_mass/1e9:.2f}B params", flush=True)

            # ONE-PASS sequential gather for BOTH Half-A and Half-B (cached to disk for instant reuse!)
            eos_id = ple_helper.eos_token_id
            ple_cache_p = Path(args.out_dir) / f"ple_emb_cache_chatoff_a{Ba}_b{Bb}_t{Ta}_{Tb}.pt"
            if ple_cache_p.exists():
                print(f"[L{L:02d}] Loading cached PLE embeddings from {ple_cache_p}", flush=True)
                ple_blob = torch.load(ple_cache_p, map_location="cpu", weights_only=True)
                ng_emb_a, ng_emb_b = ple_blob["a"].to(dtype), ple_blob["b"].to(dtype)
            else:
                t_ple = time.time()
                ng_ids_a = compute_qwen4_ngram_ids(ple_helper, ids_a, conv_mask=mask_a.bool(), eos_token_id=eos_id)
                ng_ids_b = compute_qwen4_ngram_ids(ple_helper, ids_b, conv_mask=mask_b.bool(), eos_token_id=eos_id)
                ng_emb_a, ng_emb_b = sharded_ngram_gather_multi(
                    [ng_ids_a, ng_ids_b], [mask_a.bool(), mask_b.bool()], shard_specs, dtype=dtype
                )
                print(f"[L{L:02d}] PLE ONE-PASS gather (Half-A+Half-B) finished in {time.time()-t_ple:.1f}s!", flush=True)
                Path(args.out_dir).mkdir(parents=True, exist_ok=True)
                torch.save({"a": ng_emb_a.cpu(), "b": ng_emb_b.cpu()}, ple_cache_p)

            def _apply_ple_emb(h_buf: torch.Tensor, ng_emb: torch.Tensor, mask_x: torch.Tensor) -> None:
                ple_m = layer.ple
                Bx = h_buf.shape[0]
                for i0 in range(0, Bx, mb):
                    i1 = min(i0 + mb, Bx)
                    hx = h_buf[i0:i1].to(dev)
                    ex = ng_emb[i0:i1].to(dev)
                    _, cm_sub = _make_mb_masks(mask_x[i0:i1])
                    key_n = ple_m.norm_key(ple_m.key_proj(ex)).unflatten(-1, (HC, D))
                    val = ple_m.value_proj(ex)
                    q_n = ple_m.norm_query(hx).unflatten(-1, (HC, D))
                    gate = (key_n * q_n).sum(dim=-1, keepdim=True) / math.sqrt(D)
                    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
                    gv = torch.sigmoid(gate) * val.unsqueeze(-2)
                    gv_n = ple_m.norm_conv(gv.flatten(-2))
                    gv_f = gv.flatten(-2)
                    if cm_sub is not None:
                        gv_f = gv_f * cm_sub.unsqueeze(-1).to(gv_f.dtype)
                        gv_n = gv_n * cm_sub.unsqueeze(-1).to(gv_n.dtype)
                    ple_out = gv_f + ple_m._short_conv(gv_n, None)
                    h_buf[i0:i1] = hx + ple_out

            _apply_ple_emb(h_a, ng_emb_a, mask_a)
            _apply_ple_emb(h_b, ng_emb_b, mask_b)
            del ng_emb_a, ng_emb_b
            # Clear layer.ple so normal forward doesn't call it again
            layer.ple = None

        # Static Bookmark-to-Parent direct steering alignment (from o_proj & mlp.gate.weight!)
        is_full = layer.layer_type != "linear_attention"
        n_heads = text_cfg.num_attention_heads if is_full else text_cfg.linear_num_value_heads
        h_dim = text_cfg.head_dim if is_full else text_cfg.linear_value_head_dim
        bk_valid[L, :n_heads] = True
        bk_is_full[L, :n_heads] = is_full
        o_w = (layer.self_attn.o_proj.weight if is_full else layer.linear_attn.out_proj.weight).float()  # [D, n_heads*h_dim]
        r_w = layer.mlp.gate.weight.float()  # [P, D]
        r_w_u = r_w / r_w.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        attn_total_p = sum(p.numel() for p in (layer.self_attn if is_full else layer.linear_attn).parameters())
        bk_mass[L, :n_heads] = float(attn_total_p) / float(n_heads)
        for hi in range(n_heads):
            oh = o_w[:, hi * h_dim : (hi + 1) * h_dim]  # [D, h_dim]
            # RMS projection energy of head's output columns onto the 256 Parent router doors
            proj = r_w_u @ oh  # [P, h_dim]
            bk_par_align[L, hi] = float(proj.norm() / oh.norm().clamp_min(1e-8))
        del o_w, r_w, r_w_u

        # ---- Run Half-A (Normal + Bookmark-Ablation + PLE-Off comparison) ----
        # Collect per-token non-sink tensors directly on GPU (tiny: ~40 MB each -> zero CPU RAM pressure!)
        ns_mlp_in = torch.empty((n_ns_a, D), dtype=dtype, device=dev)
        ns_mlp_in_nobk = torch.empty((n_ns_a, D), dtype=dtype, device=dev)
        ns_mlp_in_nople = torch.empty((n_ns_a, D), dtype=dtype, device=dev)
        ns_attn_out = torch.empty((n_ns_a, D), dtype=dtype, device=dev)
        ns_sh_out = torch.empty((n_ns_a, D), dtype=dtype, device=dev)
        ns_routed_out = torch.empty((n_ns_a, D), dtype=dtype, device=dev)
        ns_resid_out = torch.empty((n_ns_a, D), dtype=dtype, device=dev)

        head_ns_sum = torch.zeros(n_heads, dtype=torch.float64, device=dev)
        head_dec_sum = torch.zeros(n_heads, dtype=torch.float64, device=dev)
        head_dec_sq_sum = torch.zeros(n_heads, dtype=torch.float64, device=dev)
        head_ns_cnt = 0
        head_dec_cnt = 0

        ns_ptr = 0
        for i0 in range(0, Ba, mb):
            i1 = min(i0 + mb, Ba)
            hx = h_a[i0:i1].to(dev)
            hx_np = h_a_nople[i0:i1].to(dev)
            pe_sub = (pe_a[0][i0:i1].to(dev), pe_a[1][i0:i1].to(dev))
            idx_sub, cm_sub = _make_mb_masks(mask_a[i0:i1])

            # 1. Attention block (Normal Half-A)
            a_in, hyper_a, a_inj = layer.attn_hyper_connection(hx)
            a_out, h_norms = _run_attention_with_head_telemetry(layer, a_in, pe_sub, idx_sub, cm_sub)
            h_post_a = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

            # 2. MLP input (Normal vs No-Bookmark at this rung!)
            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_post_a)
            m_in_nobk, _, _ = layer.mlp_hyper_connection(hyper_a)  # cross-token Bookmark injection zeroed!

            # 3. Full MLP forward (Normal Half-A)
            B_sub, T_sub, _ = m_in.shape
            m_flat = m_in.view(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)
            _, rw, se = layer.mlp.gate(m_flat)
            rt_o = layer.mlp.experts(m_flat, se, rw)
            m_out = (rt_o + sh_o).view(B_sub, T_sub, D)
            h_next = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
            h_a[i0:i1] = h_next

            # 4. Parallel PLE-Off Half-A stream (tracks parent_ngram_dep!)
            a_in_np, hyper_np, a_inj_np = layer.attn_hyper_connection(hx_np)
            a_out_np, _ = _run_attention_with_head_telemetry(layer, a_in_np, pe_sub, idx_sub, cm_sub)
            h_post_np = hyper_np + (a_out_np.unsqueeze(-2) * a_inj_np.unsqueeze(-1)).flatten(-2)
            m_in_np, hyper_m_np, m_inj_np = layer.mlp_hyper_connection(h_post_np)
            m_out_np = layer.mlp(m_in_np)
            h_a_nople[i0:i1] = hyper_m_np + (m_out_np.unsqueeze(-2) * m_inj_np.unsqueeze(-1)).flatten(-2)

            # Accumulate Bookmark stats & store non-sink tokens
            ns_m = nonsink_a_bool[i0:i1].to(dev)
            dec_m = dec_a_bool[i0:i1].to(dev)
            n_here = int(ns_m.sum().item())
            if n_here > 0:
                head_ns_sum += h_norms[ns_m].double().sum(dim=0)
                head_ns_cnt += n_here
                ns_mlp_in[ns_ptr : ns_ptr + n_here] = m_in[ns_m]
                ns_mlp_in_nobk[ns_ptr : ns_ptr + n_here] = m_in_nobk[ns_m]
                ns_mlp_in_nople[ns_ptr : ns_ptr + n_here] = m_in_np[ns_m]
                ns_attn_out[ns_ptr : ns_ptr + n_here] = a_out[ns_m]
                ns_sh_out[ns_ptr : ns_ptr + n_here] = sh_o.view(B_sub, T_sub, D)[ns_m]
                ns_routed_out[ns_ptr : ns_ptr + n_here] = rt_o.view(B_sub, T_sub, D)[ns_m]
                ns_resid_out[ns_ptr : ns_ptr + n_here] = h_next.view(B_sub, T_sub, HC, D).mean(dim=2)[ns_m]
                ns_ptr += n_here
            n_dec = int(dec_m.sum().item())
            if n_dec > 0:
                hd = h_norms[dec_m].double()
                head_dec_sum += hd.sum(dim=0)
                head_dec_sq_sum += (hd * hd).sum(dim=0)
                head_dec_cnt += n_dec

        assert ns_ptr == n_ns_a
        bk_all_amp[L, :n_heads] = (head_ns_sum / max(head_ns_cnt, 1)).cpu().numpy().astype(np.float32)
        dec_mean = head_dec_sum / max(head_dec_cnt, 1)
        dec_var = (head_dec_sq_sum / max(head_dec_cnt, 1) - dec_mean * dec_mean).clamp_min(0.0)
        dec_cv = dec_var.sqrt() / dec_mean.clamp_min(1e-6)
        bk_dec_amp[L, :n_heads] = dec_mean.cpu().numpy().astype(np.float32)
        bk_dec_cv[L, :n_heads] = dec_cv.cpu().numpy().astype(np.float32)

        # ---- Compute Exact Parent (256) & Child (256x512 + 512 Shared) Stats on Half-A ----
        x_norm = ns_mlp_in.to(dev)
        x_nobk = ns_mlp_in_nobk.to(dev)
        x_nople = ns_mlp_in_nople.to(dev)

        # Router full dense weight matrices [n_ns_a, P]
        def _dense_route_weights(x_in: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            _, rw_k, idx_k = layer.mlp.gate(x_in)
            W_dense = torch.zeros((x_in.shape[0], P), dtype=torch.float32, device=dev)
            W_dense.scatter_(1, idx_k.long(), rw_k.float())
            return W_dense, idx_k, rw_k

        W_norm, idx_norm, _ = _dense_route_weights(x_norm)
        W_nobk, _, _ = _dense_route_weights(x_nobk)
        W_nople, _, _ = _dense_route_weights(x_nople)

        par_freq[L] = (W_norm > 0).float().mean(dim=0).cpu().numpy()
        par_mean_w[L] = W_norm.mean(dim=0).cpu().numpy()
        # Trajectory participation breadth across the 360 undifferentiated trajectories!
        traj_w = torch.zeros((Ba, P), dtype=torch.float32, device=dev)
        traj_cnt = torch.zeros((Ba, 1), dtype=torch.float32, device=dev)
        seq_t = seq_of_ns_a.to(dev)
        traj_w.index_add_(0, seq_t, W_norm)
        traj_cnt.index_add_(0, seq_t, torch.ones((n_ns_a, 1), dtype=torch.float32, device=dev))
        traj_w = traj_w / traj_cnt.clamp_min(1.0)
        s1 = traj_w.sum(dim=0)
        s2 = (traj_w * traj_w).sum(dim=0)
        par_breadth[L] = torch.where(s1 > 1e-12, (s1 * s1) / (float(Ba) * s2.clamp_min(1e-12)), torch.zeros_like(s1)).clamp(0.0, 1.0).cpu().numpy()
        p99_p = torch.quantile(W_norm, 0.99, dim=0)
        par_tail_spike[L] = (p99_p / W_norm.mean(dim=0).clamp_min(1e-6)).cpu().numpy()

        # Causal Bookmark Steering Dependency & PLE Dependency per Parent!
        num_bk = (W_norm - W_nobk).abs().mean(dim=0)
        den_bk = W_norm.mean(dim=0) + W_nobk.mean(dim=0) + 1e-6
        par_bk_dep[L] = (num_bk / den_bk).clamp(0.0, 2.0).cpu().numpy()

        num_np = (W_norm - W_nople).abs().mean(dim=0)
        den_np = W_norm.mean(dim=0) + W_nople.mean(dim=0) + 1e-6
        par_ngram_dep[L] = (num_np / den_np).clamp(0.0, 2.0).cpu().numpy()

        # Parent -> Grandchild transitions (L-1 -> L)
        W_norm_cpu = W_norm.cpu()
        if prev_par_tok_w is not None:
            # Co-firing transition matrix [P, P] on GPU
            T_mat = (prev_par_tok_w.to(dev).T @ W_norm) / float(n_ns_a)
            top_v, top_i = torch.topk(T_mat, k=min(K_tr, P), dim=1)
            par_trans_idx[L - 1] = top_i.cpu().numpy().astype(np.int16)
            par_trans_val[L - 1] = top_v.cpu().numpy().astype(np.float16)
        prev_par_tok_w = W_norm_cpu

        # Shared Expert Children (512) — dual sign doors + Bookmark steering + tail spike!
        sh_g = F.linear(x_norm, layer.mlp.shared_expert.gate_proj.weight).float()
        sh_u = F.linear(x_norm, layer.mlp.shared_expert.up_proj.weight).float()
        sh_a = F.silu(sh_g) * sh_u
        sh_g_nb = F.linear(x_nobk, layer.mlp.shared_expert.gate_proj.weight).float()
        sh_u_nb = F.linear(x_nobk, layer.mlp.shared_expert.up_proj.weight).float()
        sh_a_nb = F.silu(sh_g_nb) * sh_u_nb
        sh_abs = sh_a.abs()
        sh_e = sh_abs.mean(dim=0)
        sh_mean_abs[L] = sh_e.cpu().numpy()
        sh_pp = (sh_abs * ((sh_g > 0) & (sh_u > 0)).float()).mean(dim=0)
        sh_nn = (sh_abs * ((sh_g < 0) & (sh_u < 0)).float()).mean(dim=0)
        sh_pp_frac[L] = (sh_pp / sh_e.clamp_min(1e-8)).clamp(0.0, 1.0).cpu().numpy()
        sh_nn_frac[L] = (sh_nn / sh_e.clamp_min(1e-8)).clamp(0.0, 1.0).cpu().numpy()
        sh_bk_dep[L] = ((sh_a - sh_a_nb).abs().mean(dim=0) / (sh_e + sh_a_nb.abs().mean(dim=0) + 1e-6)).cpu().numpy()
        sh_tail_spike[L] = (sh_abs.max(dim=0).values / sh_e.clamp_min(1e-6)).clamp(0.0, 500.0).cpu().numpy()
        sh_act_frac[L] = (sh_abs > 0.1 * sh_e.unsqueeze(0)).float().mean(dim=0).cpu().numpy()
        sh_out_norm[L] = layer.mlp.shared_expert.down_proj.weight.float().norm(dim=0).cpu().numpy()
        del sh_g, sh_u, sh_a, sh_g_nb, sh_u_nb, sh_a_nb, sh_abs

        # Routed MoE Children (256 Parents x 512 Children) — dual sign doors + Bookmark steering + tail spike!
        # Group tokens per expert cleanly on GPU
        exp_gu = layer.mlp.experts.gate_up_proj  # [P, 2*C, D]
        exp_dn = layer.mlp.experts.down_proj     # [P, D, C]
        ch_out_norm[L] = exp_dn.float().norm(dim=1).cpu().numpy().astype(np.float16)

        exp_mask = F.one_hot(idx_norm.long(), num_classes=P).any(dim=1)  # [n_ns_a, P] bool
        for e_id in range(P):
            tok_ids = exp_mask[:, e_id].nonzero(as_tuple=False).squeeze(1)
            if tok_ids.numel() == 0:
                continue
            xe = x_norm[tok_ids]
            xe_nb = x_nobk[tok_ids]
            gu = F.linear(xe, exp_gu[e_id]).float()
            g_e, u_e = gu.chunk(2, dim=-1)
            a_e = F.silu(g_e) * u_e
            gu_nb = F.linear(xe_nb, exp_gu[e_id]).float()
            g_nb, u_nb = gu_nb.chunk(2, dim=-1)
            a_nb = F.silu(g_nb) * u_nb

            ab = a_e.abs()
            me = ab.mean(dim=0)
            pp = (ab * ((g_e > 0) & (u_e > 0)).float()).mean(dim=0)
            nn_ = (ab * ((g_e < 0) & (u_e < 0)).float()).mean(dim=0)
            dep = (a_e - a_nb).abs().mean(dim=0) / (me + a_nb.abs().mean(dim=0) + 1e-6)
            tsp = (ab.max(dim=0).values / me.clamp_min(1e-6)).clamp(0.0, 500.0)
            afr = (ab > 0.1 * me.unsqueeze(0)).float().mean(dim=0)

            ch_mean_abs[L, e_id] = me.cpu().numpy().astype(np.float16)
            ch_pp_frac[L, e_id] = (pp / me.clamp_min(1e-8)).clamp(0.0, 1.0).cpu().numpy().astype(np.float16)
            ch_nn_frac[L, e_id] = (nn_ / me.clamp_min(1e-8)).clamp(0.0, 1.0).cpu().numpy().astype(np.float16)
            ch_bk_dep[L, e_id] = dep.clamp(0.0, 2.0).cpu().numpy().astype(np.float16)
            ch_tail_spike[L, e_id] = tsp.cpu().numpy().astype(np.float16)
            ch_act_frac[L, e_id] = afr.cpu().numpy().astype(np.float16)

        # Coupled Transport Subspace SVD + Automatic Low-Rank `no_dc` Guard!
        r_resid_er[L], _, _ = effective_rank_from_matrix(ns_resid_out.to(dev))
        r_sh_er[L], _, _ = effective_rank_from_matrix(ns_sh_out.to(dev))
        r_attn_er[L], _, _ = effective_rank_from_matrix(ns_attn_out.to(dev))
        r_routed_er[L], _, _ = effective_rank_from_matrix(ns_routed_out.to(dev))
        r_no_dc[L] = bool(r_sh_er[L] < 16.0 or r_resid_er[L] < 16.0)

        del x_norm, x_nobk, x_nople, W_norm, W_nobk, W_nople, idx_norm, exp_mask
        del ns_mlp_in, ns_mlp_in_nobk, ns_mlp_in_nople, ns_attn_out, ns_sh_out, ns_routed_out, ns_resid_out

        # ---- Run Half-B (Untouched 56B + PLE-Off 35B, Read-Only Baseline & Diagnostic!) ----
        ring_cnt_all = np.zeros(n_rings, dtype=np.float64)
        ring_cnt_dec = np.zeros(n_rings, dtype=np.float64)
        for i0 in range(0, Bb, mb):
            i1 = min(i0 + mb, Bb)
            hx = h_b[i0:i1].to(dev)
            hx_np = h_b_nople[i0:i1].to(dev)
            pe_sub = (pe_b[0][i0:i1].to(dev), pe_b[1][i0:i1].to(dev))
            idx_sub, cm_sub = _make_mb_masks(mask_b[i0:i1])

            # Full 56B stream
            a_in, hyper_a, a_inj = layer.attn_hyper_connection(hx)
            a_out, h_norms_b = _run_attention_with_head_telemetry(layer, a_in, pe_sub, idx_sub, cm_sub)
            h_post_a = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_post_a)
            B_sub, T_sub, _ = m_in.shape
            m_flat = m_in.view(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)
            _, rw_b, se_b = layer.mlp.gate(m_flat)
            rt_o = layer.mlp.experts(m_flat, se_b, rw_b)
            m_out = (rt_o + sh_o).view(B_sub, T_sub, D)
            h_b[i0:i1] = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

            # PLE-Off 35B stream
            a_in_np, hyper_np, a_inj_np = layer.attn_hyper_connection(hx_np)
            a_out_np, _ = _run_attention_with_head_telemetry(layer, a_in_np, pe_sub, idx_sub, cm_sub)
            h_post_np = hyper_np + (a_out_np.unsqueeze(-2) * a_inj_np.unsqueeze(-1)).flatten(-2)
            m_in_np, hyper_m_np, m_inj_np = layer.mlp_hyper_connection(h_post_np)
            m_out_np = layer.mlp(m_in_np)
            h_b_nople[i0:i1] = hyper_m_np + (m_out_np.unsqueeze(-2) * m_inj_np.unsqueeze(-1)).flatten(-2)

            # Read-only ring stats on Half-B (saved strictly to sealed_exam file)
            Wb_dense = torch.zeros((B_sub * T_sub, P), dtype=torch.float32, device=dev)
            Wb_dense.scatter_(1, se_b.long(), rw_b.float())
            Wb_dense = Wb_dense.view(B_sub, T_sub, P)
            vm_sub = valid_b_bool[i0:i1].to(dev)
            dm_sub = dec_b_bool[i0:i1].to(dev)
            for bi in range(B_sub):
                rg = int(ring_idx_b[i0 + bi])
                n_v = int(vm_sub[bi].sum().item())
                if n_v > 0:
                    hb_par_ring_w[L, rg] += Wb_dense[bi][vm_sub[bi]].sum(dim=0).cpu().numpy()
                    ring_cnt_all[rg] += n_v
                dec_pos = int(last_b[i0 + bi].item())
                hb_par_ring_dec_w[L, rg] += Wb_dense[bi, dec_pos].cpu().numpy()
                hb_head_ring_dec[L, rg, :n_heads] += h_norms_b[bi, dec_pos].cpu().numpy()
                ring_cnt_dec[rg] += 1.0

        for rg in range(n_rings):
            if ring_cnt_all[rg] > 0:
                hb_par_ring_w[L, rg] /= ring_cnt_all[rg]
            if ring_cnt_dec[rg] > 0:
                hb_par_ring_dec_w[L, rg] /= ring_cnt_dec[rg]
                hb_head_ring_dec[L, rg] /= ring_cnt_dec[rg]

        del layer
        gc.collect()
        torch.cuda.empty_cache()

        if L in (0, 1, 2, 3, 10, 20, 30, 38, 39) or (L + 1) % 10 == 0:
            print(
                f"[L{L:02d}/{R-1}] ({'FULL' if is_full else 'LIN '}) dt={time.time()-tl:.1f}s | "
                f"par_bk_dep={par_bk_dep[L].mean():.3f} par_ple_dep={par_ngram_dep[L].mean():.3f} | "
                f"eff_rank(resid={r_resid_er[L]:.1f}, sh={r_sh_er[L]:.1f}, attn={r_attn_er[L]:.1f}, rt={r_routed_er[L]:.1f}) "
                f"no_dc={r_no_dc[L]}",
                flush=True,
            )

    # 3. Final HyperConnection Mixer + LM Head on Half-B (Full 56B vs PLE-Off 35B!)
    tail_sd = load_tensors_by_prefix(
        cache_dir,
        wm,
        ["model.language_model.hyper_connection_mixer.", "lm_head.weight"],
    )
    mixer = Qwen4MoeTextGatedResidual(text_cfg, use_combine=False)
    mixer_sd = {k[len("model.language_model.hyper_connection_mixer.") :]: v for k, v in tail_sd.items() if k.startswith("model.language_model.hyper_connection_mixer.")}
    mixer.load_state_dict(mixer_sd, strict=True)
    mixer = mixer.to(device=dev, dtype=dtype).eval()
    lm_w = tail_sd["lm_head.weight"].to(device=dev, dtype=dtype)

    def _eval_stream(h_buf: torch.Tensor) -> Dict[str, Any]:
        # Gather final decision token per Half-B prompt: [Bb, 1, HC*D]
        idx_last = last_b.to(dev).view(Bb, 1, 1).expand(Bb, 1, HC * D)
        h_last = h_buf.gather(1, idx_last)
        h_mix = mixer(h_last).squeeze(1)  # [Bb, D]
        logits = F.linear(h_mix, lm_w).float()
        return _score_logits_half_b(logits, prompts_b, ans_b, rings, tokenizer)

    res_full_56b = _eval_stream(h_b)
    res_nople_35b = _eval_stream(h_b_nople)

    # 4. Save Undifferentiated Half-A Discovery Canvas & Read-Only Half-B Baseline JSON/NPZ
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    canvas = UnifiedBookmarkTreeCanvas(
        n_rungs=R,
        n_bookmarks_per_rung=H_max,
        n_parents_per_rung=P,
        n_children_per_parent=C,
        n_shared_per_rung=S,
        bookmark_valid=bk_valid,
        bookmark_is_full=bk_is_full,
        bookmark_all_amp=bk_all_amp,
        bookmark_dec_amp=bk_dec_amp,
        bookmark_dec_cv=bk_dec_cv,
        bookmark_parent_align=bk_par_align,
        bookmark_mass=bk_mass,
        parent_freq=par_freq,
        parent_mean_w=par_mean_w,
        parent_breadth=par_breadth,
        parent_tail_spike=par_tail_spike,
        parent_bookmark_dep=par_bk_dep,
        parent_ngram_dep=par_ngram_dep,
        parent_mass=par_mass,
        parent_trans_idx=par_trans_idx,
        parent_trans_val=par_trans_val,
        child_mean_abs=ch_mean_abs,
        child_pos_pos_frac=ch_pp_frac,
        child_neg_neg_frac=ch_nn_frac,
        child_bookmark_dep=ch_bk_dep,
        child_tail_spike=ch_tail_spike,
        child_active_frac=ch_act_frac,
        child_out_norm=ch_out_norm,
        shared_mean_abs=sh_mean_abs,
        shared_pos_pos_frac=sh_pp_frac,
        shared_neg_neg_frac=sh_nn_frac,
        shared_bookmark_dep=sh_bk_dep,
        shared_tail_spike=sh_tail_spike,
        shared_active_frac=sh_act_frac,
        shared_out_norm=sh_out_norm,
        rung_resid_eff_rank=r_resid_er,
        rung_shared_eff_rank=r_sh_er,
        rung_attn_eff_rank=r_attn_er,
        rung_routed_eff_rank=r_routed_er,
        rung_no_dc_guard=r_no_dc,
        total_backbone_mass=total_backbone_mass,
        ngram_table_mass=ngram_table_mass,
        n_discovery_trajectories=Ba,
    )
    canvas_path = save_canvas(canvas, out_dir / "qwen4_35b_half_a_canvas.npz")
    canvas_mib = canvas_path.stat().st_size / (1024 * 1024)

    sealed_diag_path = out_dir / "sealed_half_b_diag.npz"
    np.savez_compressed(
        sealed_diag_path,
        rings=np.array(rings),
        hb_par_ring_w=hb_par_ring_w,
        hb_par_ring_dec_w=hb_par_ring_dec_w,
        hb_head_ring_dec=hb_head_ring_dec,
    )

    summary = {
        "status": "ok",
        "repo_id": args.repo_id,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "dtype": str(dtype),
        "tf32_disabled": True,
        "elapsed_min": round((time.time() - t_start) / 60.0, 2),
        "half_a_prompts": Ba,
        "half_b_prompts": Bb,
        "holdout_touched": 0,
        "canvas_mib": round(canvas_mib, 2),
        "canvas_summary": canvas.summary_stats(),
        "half_b_untouched_56B_with_PLE": res_full_56b,
        "half_b_35B_PLE_OFF": res_nople_35b,
    }
    _atomic_json_save(summary, out_dir / "stage1_qwen4_baseline_and_ple.json")
    print("\n=== STAGE 1 QWEN4-35B-A3B COMPLETE ===", flush=True)
    print(f"Canvas saved: {canvas_path} ({canvas_mib:.2f} MiB)", flush=True)
    print("Untouched 56B (with 20.5B PLE):", json.dumps(res_full_56b["summary"], indent=2), flush=True)
    print("PLE-Off 35B (0B PLE):         ", json.dumps(res_nople_35b["summary"], indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--repo_id", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--cache_dir", default="/tmp/gpu_scratch/hf_cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", default="master_probe_suite.json")
    ap.add_argument("--out_dir", default="/tmp/gpu_scratch/qwen4_35b_out")
    ap.add_argument("--per_ring_a", type=int, default=40)
    ap.add_argument("--per_ring_b", type=int, default=20)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--micro_batch", type=int, default=16)
    args = ap.parse_args()
    if args.smoke:
        run_smoke_test()
    else:
        run_qwen4_probe(args)


if __name__ == "__main__":
    main()
