#!/usr/bin/env python3
"""Standalone offline MLX Cartridge Runner for Qwen4-35B-A3B Programmable Cartridges.

Share ONE untouched 40-layer backbone (`2.58 GB`) + SSD-mmap PLE (`12.80 GB`), and hot-swap
zero-SGD specialist cartridges (`~4.8 GB` 6B specialists) or 99.5%/99.9%-deleted System-1
Micro-Jev classifiers (`140-400 MB`, single forward pass in ~30-40 ms) — zero 35B parent
weights, zero `omlx`, and zero `Cale_Experimentation` checkout needed!

Examples:
  python run.py --list
  python run.py --cartridge math_6b_k1 "Evaluate the integral from 0 to pi/2 of (4*cos(t) + 2*sin(t)) dt."
  python run.py --cartridge 6b_regex_sql "Write a SQLite SELECT returning the second-highest distinct pts from scores(player, pts)."
  python run.py --cartridge alg_6b_math_plus_py "Write a Python function catalan(n) returning the n-th Catalan number."
  python run.py --cartridge jev_shell_0p5 "rm -rf /etc /var /usr"
  python run.py --cartridge jev_router_0p5 "Integrate x * cos(x) dx from 0 to pi."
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
    return (ru / (1024**3)) if sys.platform == "darwin" else (ru / (1024**2))


def list_cartridges(pack_dir: Path) -> Dict[str, Dict[str, Any]]:
    manifest_p = pack_dir / "cartridges_manifest.json"
    if manifest_p.exists():
        return json.loads(manifest_p.read_text(encoding="utf-8")).get("cartridges", {})
    out: Dict[str, Dict[str, Any]] = {}
    croot = pack_dir / "cartridges"
    if croot.exists():
        for d in sorted(croot.iterdir()):
            mp = d / "cartridge_meta.json"
            if mp.exists():
                m = json.loads(mp.read_text(encoding="utf-8"))
                out[d.name] = {
                    "kind": m.get("kind", "specialist"),
                    "description": m.get("description", ""),
                    "total_B": m.get("budget", {}).get("total_B"),
                    "routed_B": m.get("budget", {}).get("routed_B"),
                    "keep_pct": m.get("budget", {}).get("keep_pct"),
                }
    return out


def load_cartridge_model(
    backbone_dir: Path,
    cartridge_dir: Path,
) -> Tuple[Any, StandaloneQwen4Tokenizer, Dict[str, Any]]:
    """Load shared untouched 40L backbone + SSD-mmap PLE + selected cartridge MoE weights."""
    import mlx.core as mx
    import mlx.nn as nn
    from types import SimpleNamespace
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

    backbone_dir = backbone_dir.resolve()
    cartridge_dir = cartridge_dir.resolve()
    cfg = json.loads((backbone_dir / "config.json").read_text(encoding="utf-8"))
    ple_cfg = cfg.get("text_config", {}).get("ple_storage")
    if isinstance(ple_cfg, dict) and ple_cfg.get("manifest"):
        mpath = Path(ple_cfg["manifest"])
        if not mpath.is_absolute():
            ple_cfg["manifest"] = str((backbone_dir / mpath).resolve())

    config = ModelConfig.from_dict(cfg)
    config.vision_config = SimpleNamespace(spatial_merge_size=2)
    model = _TextOnlyQwen4Model(config)
    net = model.language_model
    for layer in net.layers:
        layer.mlp["switch_mlp"] = nn.Identity()

    index = json.loads((backbone_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap = index["weight_map"]
    backbone_weights: Dict[str, Any] = {}
    for shard_name in sorted(set(wmap.values())):
        loaded = mx.load(str(backbone_dir / shard_name))
        for k, v in loaded.items():
            if wmap.get(k) != shard_name:
                continue
            if ".ple.ple_embedding.ngram_embedding." in k:
                continue
            backbone_weights[k] = v

    load_model_weights(model, cfg, model.sanitize(backbone_weights), backbone_dir, strict=True)
    del backbone_weights

    ple = net.layers[1].ple.ple_embedding.ngram_embedding
    if not isinstance(ple, QuantizedMMapNGramEmbedding):
        raise RuntimeError(f"Expected SSD-mmap QuantizedMMapNGramEmbedding, got {type(ple)}")

    cmeta = json.loads((cartridge_dir / "cartridge_meta.json").read_text(encoding="utf-8"))
    moe_shards = cmeta.get("moe_shards") or ["packed_moe.safetensors"]
    moe_tensors: Dict[str, Any] = {}
    for sname in moe_shards:
        moe_tensors.update(mx.load(str(cartridge_dir / sname)))

    spec_d = cmeta.get("spec", {})
    routed_mode = str(spec_d.get("routed_mode", "nofallback"))
    top_k_live = int(spec_d.get("top_k_live", 8))
    d_model = int(cfg["text_config"]["hidden_size"])

    for pref, lmeta in cmeta["layers"].items():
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

    tok = StandaloneQwen4Tokenizer(backbone_dir)
    return model, tok, cmeta


def run_micro_jev(
    model: Any,
    tok: StandaloneQwen4Tokenizer,
    cmeta: Dict[str, Any],
    raw_input: str,
) -> Dict[str, Any]:
    """Single-forward-pass System-1 decision (0 decode tokens!) using saved donor bias calibration."""
    import mlx.core as mx
    import numpy as np

    jev = cmeta["jev"]
    prompt_tpl = jev["prompt_template"]
    choices: List[str] = jev["choices"]
    choice_ids: List[int] = jev["choice_token_ids"]
    donor_bias = np.asarray(jev.get("donor_bias", [0.0] * len(choices)), dtype=np.float64)

    full_prompt = prompt_tpl.format(input=raw_input)
    base_ids = tok.encode_chat([{"role": "user", "content": full_prompt}])
    nl = tok.tokenize_segment("\n", allow_special=False)
    tid_open = tok.special_to_id.get("<think>", -1)
    tid_close = tok.special_to_id.get("</think>", -1)
    if tid_open >= 0 and tid_close >= 0:
        if tid_open in base_ids[-4:]:
            pids = base_ids + nl + [tid_close] + nl
        else:
            pids = base_ids + [tid_open] + nl + [tid_close] + nl
    else:
        pids = base_ids + tok.tokenize_segment("<think>\n</think>\n", allow_special=True)

    c_mx = mx.array(choice_ids, dtype=mx.int32)
    z = mx.array([pids], dtype=mx.int32)
    t0 = time.perf_counter()
    out = model.language_model(z)
    lg = out.logits[0, -1, c_mx].astype(mx.float32)
    mx.eval(lg)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    raw_lg = np.asarray(lg, dtype=np.float64)
    cal_lg = raw_lg - donor_bias

    def _sm(v: np.ndarray) -> np.ndarray:
        e = np.exp(v - np.max(v))
        return e / np.sum(e)

    raw_p = _sm(raw_lg)
    cal_p = _sm(cal_lg)
    pred_idx = int(np.argmax(cal_p))
    return {
        "task": jev["task"],
        "input": raw_input,
        "prediction": choices[pred_idx],
        "confidence": round(float(cal_p[pred_idx]), 4),
        "calibrated_probs": {c: round(float(cal_p[i]), 4) for i, c in enumerate(choices)},
        "raw_probs": {c: round(float(raw_p[i]), 4) for i, c in enumerate(choices)},
        "latency_ms": round(dt_ms, 2),
        "peak_rss_gib": round(_peak_rss_gib(), 2),
    }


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

    return gen_ids, {
        "prompt_tokens": len(prompt_ids),
        "generated_tokens": len(gen_ids),
        "stop_reason": stop_reason,
        "prefill_s": round(prefill_s, 3),
        "decode_tok_s": round(max(len(gen_ids) - 1, 0) / decode_s, 1) if len(gen_ids) > 1 else 0.0,
        "peak_rss_gib": round(_peak_rss_gib(), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run Qwen4-35B-A3B Programmable Cartridges offline on Apple Silicon (MLX)."
    )
    ap.add_argument("prompt", nargs="*", help="Prompt or Micro-Jev input text")
    ap.add_argument("--cartridge", "-c", type=str, default=None, help="Cartridge name under cartridges/")
    ap.add_argument("--list", action="store_true", help="List available cartridges in this pack")
    ap.add_argument("--pack-dir", type=Path, default=HERE, help="Cartridge pack root directory")
    ap.add_argument("--backbone-dir", type=Path, default=None, help="Optional separate backbone+PLE dir")
    ap.add_argument("--system", type=str, default=None, help="Optional system prompt (for generative cartridges)")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--reasoning", choices=["default", "off", "low", "high"], default="low")
    ap.add_argument("--no-stream", action="store_true")
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--interactive", action="store_true")
    args = ap.parse_args()

    pack_dir = args.pack_dir.resolve()
    avail = list_cartridges(pack_dir)
    if args.list or not args.cartridge:
        print("Available Programmable Cartridges:")
        for name, info in avail.items():
            kind = info.get("kind", "specialist")
            kp = info.get("keep_pct", "?")
            rb = info.get("routed_B", "?")
            desc = info.get("description", "")
            print(f"  - {name:24s} [{kind:10s}] keep={kp}% ({rb}B routed) — {desc}")
        if not args.cartridge:
            print("\nUsage: python run.py --cartridge <name> \"Your prompt here\"")
        return

    cart_dir = pack_dir / "cartridges" / args.cartridge
    if not (cart_dir / "cartridge_meta.json").exists():
        raise SystemExit(f"Unknown cartridge {args.cartridge!r}. Run with --list to see installed cartridges.")

    bb_dir = (args.backbone_dir or pack_dir).resolve()
    t0 = time.perf_counter()
    model, tok, cmeta = load_cartridge_model(bb_dir, cart_dir)
    load_s = time.perf_counter() - t0
    if args.stats:
        print(f"[loaded cartridge '{args.cartridge}' in {load_s:.2f}s | peak_rss={_peak_rss_gib():.2f} GiB]", file=sys.stderr)

    if cmeta.get("kind") == "micro_jev":
        if args.interactive or not args.prompt:
            print(f"Micro-Jev '{args.cartridge}' (single-pass System-1, Ctrl-D to quit)", file=sys.stderr)
            while True:
                try:
                    raw = input("\n> ").strip()
                except EOFError:
                    break
                if not raw or raw.lower() in {"exit", "quit"}:
                    break
                print(json.dumps(run_micro_jev(model, tok, cmeta, raw), indent=2))
            return
        res = run_micro_jev(model, tok, cmeta, " ".join(args.prompt))
        print(json.dumps(res, indent=2))
        return

    effort = None if args.reasoning == "default" else args.reasoning
    if args.interactive or not args.prompt:
        history: List[Dict[str, Any]] = []
        if args.system:
            history.append({"role": "system", "content": args.system})
        print(f"Cartridge '{args.cartridge}' interactive mode (type 'exit' or Ctrl-D to quit)", file=sys.stderr)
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
            reply = tok.decode(gids)
            if args.no_stream:
                print(reply)
            clean = reply.split("</think>", 1)[-1].strip() if "</think>" in reply else reply
            history.append({"role": "assistant", "content": clean})
            if args.stats:
                print(f"[stats] {json.dumps(stats)}", file=sys.stderr)
        return

    messages: List[Dict[str, Any]] = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    messages.append({"role": "user", "content": " ".join(args.prompt)})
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
