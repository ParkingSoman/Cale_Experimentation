#!/usr/bin/env python3
"""Standalone offline MLX runner for the Cale Qwen4 5.9B Reasoning Core.

No 35B parent files, no `omlx`, and no `Cale_Experimentation` checkout required.
Uses `mlx-vlm`'s native `qwen4_exp` backbone + SSD-mmap PLE (`ple-store.json`)
and attaches the pruned `PackedBucketed1Shot` MoE weights (`core_moe.py`).

Examples:
  python run.py "What is 17 * 29 - 43?" --max-tokens 512
  python run.py --system "Reply with only a Python arithmetic expression." \\
    "3 trucks carry 100 boxes each; 24 boxes are rejected from each truck. How many remain?"
  python run.py --interactive
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

QWEN4_PAT_STR = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


class StandaloneQwen4Tokenizer:
    """Self-contained Qwen4 tiktoken + segmented chat protocol wrapper."""

    def __init__(self, model_dir: Path) -> None:
        import tiktoken
        from tiktoken.load import load_tiktoken_bpe

        from encoding_qwen4 import IM_END, Qwen4ChatEncoder

        tok_cfg = json.loads((model_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
        vocab_file = str(model_dir / "tiktoken.model")
        mergeable_ranks = load_tiktoken_bpe(vocab_file)
        first_special = len(mergeable_ranks)

        known_specials: Dict[int, str] = {}
        for tid_str, entry in (tok_cfg.get("added_tokens_decoder") or {}).items():
            known_specials[int(tid_str)] = (
                entry["content"] if isinstance(entry, dict) else str(entry)
            )
        special_tokens = {
            known_specials.get(tid, f"<|reserved_token_{tid}|>"): tid
            for tid in range(first_special, first_special + 276)
        }
        self._enc = tiktoken.Encoding(
            name="tiktoken.model",
            pat_str=QWEN4_PAT_STR,
            mergeable_ranks=mergeable_ranks,
            special_tokens=special_tokens,
        )
        self.special_to_id = special_tokens
        self.stop_ids = {
            special_tokens.get(IM_END, 248046),
            special_tokens.get("<|endoftext|>", 248044),
        }
        self.chat_encoder = Qwen4ChatEncoder(self)

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> List[int]:
        if not text:
            return []
        if allow_special:
            return [int(x) for x in self._enc.encode(text, allowed_special="all")]
        return [int(x) for x in self._enc.encode(text, disallowed_special=())]

    def decode(self, token_ids: int | Sequence[int], **kwargs: Any) -> str:
        ids = [int(token_ids)] if isinstance(token_ids, int) else [int(x) for x in token_ids]
        return self._enc.decode(ids)

    def encode_chat(
        self,
        messages: List[Dict[str, Any]],
        *,
        reasoning_effort: Optional[str] = None,
    ) -> List[int]:
        opts: Dict[str, Any] = {"add_generation_prompt": True}
        if reasoning_effort is not None:
            opts["reasoning_effort"] = reasoning_effort
        return list(self.chat_encoder.render_tokens(messages, None, **opts))


def _peak_rss_gib() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return ru / (1024**3)
    return ru / (1024**2)


def load_standalone_core(model_dir: Path) -> Tuple[Any, StandaloneQwen4Tokenizer, Dict[str, Any]]:
    """Load standalone backbone + SSD-mmap PLE + pruned bucketed MoE with zero 35B parent files."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_vlm.models.qwen4_exp import Model, ModelConfig
    from mlx_vlm.models.qwen4_exp.language import LanguageModel
    from mlx_vlm.models.qwen4_exp.ple_storage import QuantizedMMapNGramEmbedding
    from mlx_vlm.utils import load_model_weights

    class _TextOnlyQwen4Model(Model):
        def __init__(self, model_cfg: ModelConfig):
            nn.Module.__init__(self)
            self.config = model_cfg
            if getattr(model_cfg, "tie_word_embeddings", None) is not None:
                model_cfg.text_config.tie_word_embeddings = model_cfg.tie_word_embeddings
            self.language_model = LanguageModel(model_cfg.text_config, model_cfg)

    try:
        from mlx_lm.utils import maybe_set_recommended_wired_limit

        maybe_set_recommended_wired_limit()
    except Exception:
        pass

    from core_moe import HyperSinkMLPBlock, PackedBucketed1Shot

    model_dir = model_dir.resolve()
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    # Resolve relative ple-store.json against model_dir so run.py works from any CWD.
    ple_cfg = cfg.get("text_config", {}).get("ple_storage")
    if isinstance(ple_cfg, dict) and ple_cfg.get("manifest"):
        mpath = Path(ple_cfg["manifest"])
        if not mpath.is_absolute():
            ple_cfg["manifest"] = str((model_dir / mpath).resolve())

    from types import SimpleNamespace

    config = ModelConfig.from_dict(cfg)
    config.vision_config = SimpleNamespace(spatial_merge_size=2)
    model = _TextOnlyQwen4Model(config)

    # Drop uninitialized 256-expert parent switch_mlp shells before backbone weight load
    # so `strict=True` verifies every single backbone tensor with zero 35B MoE RAM.
    net = model.language_model
    for layer in net.layers:
        layer.mlp["switch_mlp"] = nn.Identity()

    index = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap = index["weight_map"]
    backbone_weights: Dict[str, Any] = {}
    for shard_name in sorted(set(wmap.values())):
        loaded = mx.load(str(model_dir / shard_name))
        for k, v in loaded.items():
            if wmap.get(k) != shard_name:
                continue
            if ".ple.ple_embedding.ngram_embedding." in k:
                if k.endswith(".weight_scale") and abs(float(v.item()) - 1.0) > 1e-4:
                    raise RuntimeError(f"Non-unit PLE weight_scale unsupported by mmap store: {k}={v}")
                continue
            backbone_weights[k] = v

    load_model_weights(model, cfg, model.sanitize(backbone_weights), model_dir, strict=True)
    del backbone_weights

    # Sanity-check SSD-mmap PLE attachment
    ple = net.layers[1].ple.ple_embedding.ngram_embedding
    if not isinstance(ple, QuantizedMMapNGramEmbedding):
        raise RuntimeError(f"Expected SSD-mmap QuantizedMMapNGramEmbedding, got {type(ple)}")

    # Load sharded pruned MoE checkpoint & attach HyperSinkMLPBlock per layer
    core_meta = json.loads((model_dir / "core_meta.json").read_text(encoding="utf-8"))
    moe_shards = core_meta.get("moe_shards") or ["packed_moe.safetensors"]
    moe_tensors: Dict[str, Any] = {}
    for sname in moe_shards:
        moe_tensors.update(mx.load(str(model_dir / sname)))

    spec_d = core_meta.get("spec", {})
    routed_mode = str(spec_d.get("routed_mode", "nofallback"))
    top_k_live = int(spec_d.get("top_k_live", 8))
    d_model = int(cfg["text_config"]["hidden_size"])

    for pref, lmeta in core_meta["layers"].items():
        li = int(pref[1:])
        orig_mlp = net.layers[li].mlp
        sw_new = PackedBucketed1Shot.from_state_dict(moe_tensors, lmeta, prefix=pref, d_model=d_model)
        live_mask = moe_tensors[f"{pref}.live_r_mask"].astype(mx.bool_)
        dW_sh = moe_tensors.get(f"{pref}.dW_sh")
        net.layers[li]["mlp"] = HyperSinkMLPBlock(
            orig_mlp,
            sw_new,
            live_mask,
            mode=routed_mode,
            top_k_live=top_k_live,
            dW_sh=dW_sh,
            fuse_sh=True,
        )
    del moe_tensors
    model.eval()
    mx.clear_cache()

    tok = StandaloneQwen4Tokenizer(model_dir)
    return model, tok, core_meta


def _sample_next(logits: Any, *, temp: float, top_p: float) -> Any:
    import mlx.core as mx

    if temp <= 0.0:
        return mx.argmax(logits, axis=-1)
    scaled = logits.astype(mx.float32) / float(temp)
    if 0.0 < top_p < 1.0:
        probs = mx.softmax(scaled, axis=-1)
        sorted_idx = mx.argsort(-probs, axis=-1)
        sorted_probs = mx.take_along_axis(probs, sorted_idx, axis=-1)
        cum = mx.cumsum(sorted_probs, axis=-1)
        mask = (cum - sorted_probs) > float(top_p)
        filtered = mx.where(mask, 0.0, sorted_probs)
        filtered = filtered / mx.maximum(filtered.sum(axis=-1, keepdims=True), 1e-12)
        pick = mx.random.categorical(mx.log(mx.maximum(filtered, 1e-20)))
        return mx.take_along_axis(sorted_idx, pick[:, None], axis=-1).squeeze(-1)
    return mx.random.categorical(scaled)


def generate_reply(
    model: Any,
    tok: StandaloneQwen4Tokenizer,
    prompt_ids: List[int],
    *,
    max_tokens: int = 512,
    temp: float = 0.0,
    top_p: float = 0.95,
    stream: bool = True,
) -> Tuple[List[int], Dict[str, Any]]:
    import mlx.core as mx

    lm = model.language_model
    cache = lm.make_cache()

    t0 = time.perf_counter()
    inp = mx.array([prompt_ids], dtype=mx.int32)
    out = lm(inp, cache=cache)
    next_tok = _sample_next(out.logits[:, -1, :], temp=temp, top_p=top_p)
    mx.eval(next_tok)
    prefill_s = time.perf_counter() - t0

    gen_ids: List[int] = []
    printed_len = 0
    t_dec = time.perf_counter()
    stop_reason = "max_tokens"

    for step in range(max(int(max_tokens), 0)):
        tid = int(next_tok.item())
        if tid in tok.stop_ids:
            stop_reason = "eos"
            break
        gen_ids.append(tid)
        if stream:
            full_text = tok.decode(gen_ids)
            # Avoid flushing incomplete multi-byte UTF-8 replacement chars mid-character
            safe_end = len(full_text)
            while safe_end > printed_len and full_text[safe_end - 1] == "\ufffd":
                safe_end -= 1
            if safe_end > printed_len:
                sys.stdout.write(full_text[printed_len:safe_end])
                sys.stdout.flush()
                printed_len = safe_end
        if step + 1 >= max_tokens:
            break
        out = lm(mx.array([[tid]], dtype=mx.int32), cache=cache)
        next_tok = _sample_next(out.logits[:, -1, :], temp=temp, top_p=top_p)
        mx.eval(next_tok)

    decode_s = max(time.perf_counter() - t_dec, 1e-6)
    if stream:
        full_text = tok.decode(gen_ids)
        if len(full_text) > printed_len:
            sys.stdout.write(full_text[printed_len:])
        sys.stdout.write("\n")
        sys.stdout.flush()

    stats = {
        "prompt_tokens": len(prompt_ids),
        "generated_tokens": len(gen_ids),
        "stop_reason": stop_reason,
        "prefill_s": round(prefill_s, 3),
        "prefill_tok_s": round(len(prompt_ids) / max(prefill_s, 1e-6), 1),
        "decode_s": round(decode_s, 3),
        "decode_tok_s": round(max(len(gen_ids) - 1, 0) / decode_s, 1) if len(gen_ids) > 1 else 0.0,
        "mlx_active_gib": round(mx.get_active_memory() / (1024**3), 2),
        "mlx_peak_gib": round(mx.get_peak_memory() / (1024**3), 2),
        "peak_rss_gib": round(_peak_rss_gib(), 2),
    }
    return gen_ids, stats


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run the standalone Cale Qwen4 5.9B Reasoning Core offline on Apple Silicon (MLX)."
    )
    ap.add_argument("prompt", nargs="*", help="Prompt text (omit for --interactive mode)")
    ap.add_argument("--model-dir", type=Path, default=HERE, help="Checkpoint directory (default: script folder)")
    ap.add_argument("--system", type=str, default=None, help="Optional system prompt")
    ap.add_argument("--max-tokens", type=int, default=512, help="Max new tokens to generate (default: 512)")
    ap.add_argument("--temp", type=float, default=0.0, help="Sampling temperature (0.0 = greedy)")
    ap.add_argument("--top-p", type=float, default=0.95, help="Top-p nucleus sampling threshold")
    ap.add_argument(
        "--reasoning",
        choices=["default", "off", "low", "high"],
        default="default",
        help="Qwen4 reasoning effort setting (default: model default)",
    )
    ap.add_argument("--no-stream", action="store_true", help="Print output only after generation completes")
    ap.add_argument("--stats", action="store_true", help="Print timing and memory stats to stderr")
    ap.add_argument("--interactive", action="store_true", help="Multi-turn interactive chat in terminal")
    args = ap.parse_args()

    t_load = time.perf_counter()
    model, tok, _ = load_standalone_core(args.model_dir)
    load_s = time.perf_counter() - t_load
    if args.stats:
        print(f"[loaded standalone core in {load_s:.2f}s | peak_rss={_peak_rss_gib():.2f} GiB]", file=sys.stderr)

    effort = None if args.reasoning == "default" else args.reasoning

    if args.interactive or not args.prompt:
        history: List[Dict[str, Any]] = []
        if args.system:
            history.append({"role": "system", "content": args.system})
        print("Cale Qwen4 5.9B Reasoning Core (interactive mode, type 'exit' or Ctrl-D to quit)", file=sys.stderr)
        while True:
            try:
                user_text = input("\n> ").strip()
            except EOFError:
                break
            if not user_text or user_text.lower() in {"exit", "quit"}:
                break
            history.append({"role": "user", "content": user_text})
            pids = tok.encode_chat(history, reasoning_effort=effort)
            gids, stats = generate_reply(
                model, tok, pids,
                max_tokens=args.max_tokens, temp=args.temp, top_p=args.top_p,
                stream=(not args.no_stream),
            )
            reply_text = tok.decode(gids)
            if args.no_stream:
                print(reply_text)
            # Strip <think>...</think> from assistant history content cleanly
            clean = reply_text.split("</think>", 1)[-1].strip() if "</think>" in reply_text else reply_text
            history.append({"role": "assistant", "content": clean})
            if args.stats:
                print(f"[stats] {json.dumps(stats)}", file=sys.stderr)
        return

    prompt_text = " ".join(args.prompt)
    messages: List[Dict[str, Any]] = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    messages.append({"role": "user", "content": prompt_text})
    pids = tok.encode_chat(messages, reasoning_effort=effort)
    gids, stats = generate_reply(
        model, tok, pids,
        max_tokens=args.max_tokens, temp=args.temp, top_p=args.top_p,
        stream=(not args.no_stream),
    )
    if args.no_stream:
        print(tok.decode(gids))
    if args.stats:
        print(f"[stats] {json.dumps(stats)}", file=sys.stderr)


if __name__ == "__main__":
    main()
