#!/usr/bin/env python3
"""Zero-Text Canonical Union Natural Trails Collector for `Kimi K3.1 Pro` (`kimi_natural_trails.py`).

Pure weight-native state collection following `UNIFIED-TREE-THEORY.md` & `SCALING-PLAYBOOK.md`:
  - ZERO external prompts, ZERO task labels, ZERO chat templates, ZERO probing.
  - `temperature = 1.0`, `top_p = 1.0`, no repetition penalty (pure model transition distribution).
  - Canonical Union (`50/50`):
      * 50% Root Attractor (`"\n"`, 1-token raw completion opener).
      * 50% Uniform Dictionary Stride (single clean tokens strided evenly across Kimi's `tiktoken.model`).
  - Interleaved Half A / Half B (exact 50/50 split within both Root and Dict modes) so every
    downstream Tree/Mesh statistic gets a free built-in split-half self-convergence check!
  - Pure-Python `tiktoken.model` reader (zero `transformers`/`tiktoken` needed locally);
    optional `--tokenize` mode converts raw trails to exact Kimi token IDs on remote GPU.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def load_tiktoken_vocab_pure_python(meta_dir: Path) -> Dict[int, bytes]:
    """Read `tiktoken.model` (`<base64_bytes> <rank>`) directly with zero external deps."""
    model_path = meta_dir / "tiktoken.model"
    if not model_path.exists():
        raise FileNotFoundError(f"Missing {model_path}")
    id_to_bytes: Dict[int, bytes] = {}
    with open(model_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 2:
                continue
            b64, rank_s = parts
            id_to_bytes[int(rank_s)] = base64.b64decode(b64)
    return id_to_bytes


def select_uniform_vocab_openers_pure(id_to_bytes: Dict[int, bytes], n_openers: int) -> List[Tuple[int, str]]:
    """Deterministically stride `n_openers` clean single-token UTF-8 strings across Kimi's dictionary."""
    max_id = max(id_to_bytes.keys()) + 1
    # Keep strictly inside the regular mergeable token table
    picked: List[Tuple[int, str]] = []
    used = set()
    for i in range(n_openers):
        target = int(((i + 0.5) * max_id) / float(max(1, n_openers)))
        chosen: Optional[Tuple[int, str]] = None
        for offset in range(0, 1024):
            for sign in (1, -1):
                cand = target + sign * offset
                if cand < 32 or cand >= max_id or cand in used or cand not in id_to_bytes:
                    continue
                raw_b = id_to_bytes[cand]
                try:
                    s = raw_b.decode("utf-8", errors="strict")
                except UnicodeDecodeError:
                    continue
                if not s or not s.strip():
                    continue
                if any(ord(ch) < 32 for ch in s):
                    continue
                # Avoid strings containing special-token brackets
                if "<|" in s or "|>" in s:
                    continue
                chosen = (cand, s)
                break
            if chosen is not None:
                break
        if chosen is None:
            raise RuntimeError(f"Could not find clean UTF-8 vocab opener near {target}")
        used.add(chosen[0])
        picked.append(chosen)
    return picked


def _fetch_one_completion(
    idx: int,
    mode: str,
    half: int,
    opener_id: int,
    opener_text: str,
    *,
    api_key: str,
    model_id: str,
    max_tokens: int,
    timeout: float = 45.0,
    max_retries: int = 4,
) -> Dict[str, Any]:
    payload = {
        "model": model_id,
        "prompt": opener_text,
        "temperature": 1.0,
        "top_p": 1.0,
        "max_tokens": int(max_tokens),
        "provider": {
            "only": ["InferenceNet", "Parasail", "Nebius"],
            "allow_fallbacks": False,
        },
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://cale-research.local",
        "X-Title": "Kimi-Tree-Natural-Trails",
    }
    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        t0 = time.perf_counter()
        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            ch = body["choices"][0]
            text = ch.get("text") or ""
            usage = body.get("usage") or {}
            ptoks = int(usage.get("prompt_tokens", 0))
            if ptoks > 3 or len(text) == 0:
                raise RuntimeError(
                    f"Non-raw completion from provider={body.get('provider')} "
                    f"(prompt_tokens={ptoks}, len={len(text)})"
                )
            return {
                "idx": int(idx),
                "mode": mode,
                "half": int(half),
                "opener_id": int(opener_id),
                "opener_text": opener_text,
                "continuation": text,
                "full_text": opener_text + text,
                "prompt_tokens": ptoks,
                "completion_tokens": int(usage.get("completion_tokens", 0)),
                "cost": float(usage.get("cost", 0.0)),
                "finish_reason": ch.get("finish_reason"),
                "provider": body.get("provider"),
                "elapsed_s": round(time.perf_counter() - t0, 3),
            }
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError, RuntimeError) as e:
            last_err = e
            time.sleep(min(8.0, 1.0 * (2 ** attempt)))
    raise RuntimeError(f"Trail {idx} ({mode}) failed after {max_retries} retries: {last_err}")


def run_smoke(meta_dir: Path) -> Dict[str, Any]:
    """Fast local CPU smoke check (zero network calls, zero external packages)."""
    id_to_bytes = load_tiktoken_vocab_pure_python(meta_dir)
    nl_ids = [tid for tid, b in id_to_bytes.items() if b == b"\n"]
    assert len(nl_ids) == 1, f"Expected unique '\\n' token, got {nl_ids}"
    openers = select_uniform_vocab_openers_pure(id_to_bytes, 16)
    assert len(openers) == 16
    assert len({x[0] for x in openers}) == 16
    return {
        "status": "PASS",
        "n_regular_vocab": len(id_to_bytes),
        "newline_id": int(nl_ids[0]),
        "sample_openers": [(tid, s) for tid, s in openers[:6]],
    }


def collect_natural_trails(
    meta_dir: Path,
    out_raw_json: Path,
    out_summary_json: Path,
    *,
    n_root: int = 64,
    n_dict: int = 64,
    max_tokens: int = 64,
    model_id: str = "moonshotai/kimi-k3.1-pro",
    max_workers: int = 12,
) -> Dict[str, Any]:
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY not set in environment")

    t0 = time.perf_counter()
    id_to_bytes = load_tiktoken_vocab_pure_python(meta_dir)
    nl_id = next(tid for tid, b in id_to_bytes.items() if b == b"\n")
    dict_openers = select_uniform_vocab_openers_pure(id_to_bytes, n_dict)

    specs: List[Tuple[int, str, int, int, str]] = []
    for i in range(n_root):
        specs.append((i, "root_attractor", i % 2, nl_id, "\n"))
    for i, (tid, tstr) in enumerate(dict_openers):
        specs.append((n_root + i, "dict_uniform", i % 2, tid, tstr))

    results: List[Dict[str, Any]] = [None] * len(specs)  # type: ignore[list-item]
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {
            pool.submit(
                _fetch_one_completion,
                idx,
                mode,
                half,
                oid,
                ostr,
                api_key=api_key,
                model_id=model_id,
                max_tokens=max_tokens,
            ): idx
            for (idx, mode, half, oid, ostr) in specs
        }
        done_cnt = 0
        for fut in concurrent.futures.as_completed(futs):
            rec = fut.result()
            results[rec["idx"]] = rec
            done_cnt += 1
            if done_cnt % 16 == 0 or done_cnt == len(specs):
                print(
                    f"[trails] {done_cnt}/{len(specs)} collected ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

    tot_cost = sum(float(r["cost"]) for r in results)
    tot_comp_toks = sum(int(r["completion_tokens"]) for r in results)
    tot_prompt_toks = sum(int(r["prompt_tokens"]) for r in results)
    single_tok_prompts = sum(1 for r in results if int(r["prompt_tokens"]) == 1)
    non_empty = sum(1 for r in results if len(r["continuation"]) > 0)

    raw_payload = {
        "model_id": model_id,
        "temperature": 1.0,
        "top_p": 1.0,
        "zero_external_prompts": True,
        "n_trails": len(results),
        "n_root": int(n_root),
        "n_dict": int(n_dict),
        "max_tokens": int(max_tokens),
        "trails": results,
    }
    out_raw_json.parent.mkdir(parents=True, exist_ok=True)
    out_raw_json.write_text(json.dumps(raw_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = {
        "model_id": model_id,
        "temperature": 1.0,
        "top_p": 1.0,
        "zero_external_prompts": True,
        "n_trails": len(results),
        "n_root": int(n_root),
        "n_dict": int(n_dict),
        "single_tok_prompts": single_tok_prompts,
        "non_empty_continuations": non_empty,
        "total_prompt_tokens_api": tot_prompt_toks,
        "total_completion_tokens_api": tot_comp_toks,
        "total_cost_usd": round(tot_cost, 6),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "raw_json_path": str(out_raw_json),
        "raw_json_kib": round(out_raw_json.stat().st_size / 1024.0, 2),
        "sample_trails": [
            {
                "idx": r["idx"],
                "mode": r["mode"],
                "half": r["half"],
                "opener_text": r["opener_text"],
                "prompt_tokens": r["prompt_tokens"],
                "completion_tokens": r["completion_tokens"],
                "preview": r["full_text"][:140],
            }
            for r in (results[:4] + results[n_root : n_root + 4])
        ],
    }
    out_summary_json.parent.mkdir(parents=True, exist_ok=True)
    out_summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def tokenize_raw_trails_on_uva(
    raw_json: Path,
    meta_dir: Path,
    out_pt: Path,
    seq_len_cap: int = 64,
) -> Dict[str, Any]:
    """Tokenize `natural_trails_raw.json` with Kimi's official AutoTokenizer into compact `.pt`."""
    import torch
    from transformers import AutoTokenizer

    data = json.loads(raw_json.read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(str(meta_dir), trust_remote_code=True)
    flat_ids: List[int] = []
    flat_half: List[int] = []
    flat_mode: List[int] = []
    offsets: List[int] = [0]
    seq_modes: List[int] = []
    seq_halves: List[int] = []
    opener_ids: List[int] = []
    unique_toks = set()

    for r in data["trails"]:
        ids = tok.encode(r["full_text"], add_special_tokens=False)
        if not ids:
            ids = [int(r["opener_id"])]
        ids = ids[:seq_len_cap]
        m = 0 if r["mode"] == "root_attractor" else 1
        h = int(r["half"])
        flat_ids.extend(ids)
        flat_half.extend([h] * len(ids))
        flat_mode.extend([m] * len(ids))
        offsets.append(len(flat_ids))
        seq_modes.append(m)
        seq_halves.append(h)
        opener_ids.append(int(r["opener_id"]))
        unique_toks.update(ids)

    payload = {
        "model_id": data["model_id"],
        "temperature": 1.0,
        "top_p": 1.0,
        "n_trails": len(data["trails"]),
        "n_root": int(data["n_root"]),
        "n_dict": int(data["n_dict"]),
        "seq_len_cap": int(seq_len_cap),
        "total_tokens": len(flat_ids),
        "unique_tokens": len(unique_toks),
        "flat_token_ids": torch.tensor(flat_ids, dtype=torch.int32),
        "flat_half": torch.tensor(flat_half, dtype=torch.int8),
        "flat_mode": torch.tensor(flat_mode, dtype=torch.int8),
        "offsets": torch.tensor(offsets, dtype=torch.int64),
        "seq_modes": torch.tensor(seq_modes, dtype=torch.int8),
        "seq_halves": torch.tensor(seq_halves, dtype=torch.int8),
        "opener_ids": torch.tensor(opener_ids, dtype=torch.int32),
    }
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_pt)
    return {
        "status": "OK",
        "n_trails": len(data["trails"]),
        "total_tokens": len(flat_ids),
        "unique_tokens": len(unique_toks),
        "pt_kib": round(out_pt.stat().st_size / 1024.0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta_dir", type=str, default="/Users/shonusengupta/gpu-cluster/inbox/meta")
    ap.add_argument("--out_raw_json", type=str, default="research/kimi_tree_core/out/natural_trails_raw.json")
    ap.add_argument("--out_summary_json", type=str, default="research/kimi_tree_core/out/natural_trails_summary.json")
    ap.add_argument("--out_pt", type=str, default="research/kimi_tree_core/out/natural_trails_tokens.pt")
    ap.add_argument("--n_root", type=int, default=64)
    ap.add_argument("--n_dict", type=int, default=64)
    ap.add_argument("--max_tokens", type=int, default=64)
    ap.add_argument("--seq_len_cap", type=int, default=64)
    ap.add_argument("--max_workers", type=int, default=12)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tokenize", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        print(json.dumps(run_smoke(Path(args.meta_dir)), indent=2, ensure_ascii=False))
        return
    if args.tokenize:
        print(
            json.dumps(
                tokenize_raw_trails_on_uva(
                    Path(args.out_raw_json), Path(args.meta_dir), Path(args.out_pt), args.seq_len_cap
                ),
                indent=2,
            )
        )
        return

    res = collect_natural_trails(
        meta_dir=Path(args.meta_dir),
        out_raw_json=Path(args.out_raw_json),
        out_summary_json=Path(args.out_summary_json),
        n_root=args.n_root,
        n_dict=args.n_dict,
        max_tokens=args.max_tokens,
        max_workers=args.max_workers,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
