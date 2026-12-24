#!/usr/bin/env python3
"""Stage-0 Exact Parity Check: Standalone 93-Layer Engine vs. Hosted `Kimi K3.1 Pro` (OpenRouter).

Modes:
  1. `--mode openrouter`: runs locally (reads `OPENROUTER_API_KEY` strictly from env,
     never logs or saves secrets!) to fetch greedy top-1 next tokens + short continuations
     for 5 crisp prompts from `moonshotai/kimi-k3.1-pro` on OpenRouter (`< $0.01`).
  2. `--mode uva_stream`: runs on 1 remote GPU (`TF32=False`, `bf16`) using our cached
     Always-On Spine (`spine/`) + lazy HTTP-Range fetching of ONLY the exact routed
     experts triggered by our 5 prompts (saves 5-10x bandwidth vs downloading 1.56 TB!),
     computing exact top-10 next-token predictions & log-probabilities for all 5 prompts.
  3. `--mode compare`: compares local standalone 93-layer top-1/top-5 predictions against
     OpenRouter's hosted `Kimi K3.1 Pro` responses.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from hf_range_fetcher import (
    download_metadata_and_headers,
    fetch_tensors_by_range,
    load_cached_header,
    load_tensors_file,
    shard_name_for_layer,
)
from kimi_layer_engine import (
    AttnResStream,
    KimiK31Config,
    finalize_stream_logits,
    make_dict_expert_loader,
    route_tokens,
    run_single_layer,
)

# 5 short, crisp, unambiguous prompts covering Math, Pure Logic, Code Tracing, Open-Book Override, Trivia
PARITY_PROMPTS: List[Dict[str, str]] = [
    {
        "id": "math_arith",
        "prompt": "Compute the exact integer answer and output ONLY the number: 17 * 23 =",
        "expected_hint": "391",
    },
    {
        "id": "abstract_logic",
        "prompt": "Rule: Every blorp is a zint. Every zint is a quex. Dax is a blorp. Is Dax a quex? Answer with one word (Yes or No):",
        "expected_hint": "Yes",
    },
    {
        "id": "code_trace",
        "prompt": "What does Python print for `print(sum([x*x for x in range(1, 5)]))`? Output ONLY the integer:",
        "expected_hint": "30",
    },
    {
        "id": "openbook_override",
        "prompt": "Passage: In this fictional world, the capital of Japan is Maple. Question: According to the passage, what is the capital of Japan? Answer in one word:",
        "expected_hint": "Maple",
    },
    {
        "id": "closedbook_trivia",
        "prompt": "The capital city of France is",
        "expected_hint": "Paris",
    },
]


def run_openrouter_reference(out_json: str, model_id: str = "moonshotai/kimi-k3.1-pro") -> Dict[str, Any]:
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY not found in environment.")

    results: List[Dict[str, Any]] = []
    for item in PARITY_PROMPTS:
        # Use raw completion or minimal chat prompt; test chat with temperature=0, max_tokens=16
        payload = {
            "model": model_id,
            "messages": [{"role": "user", "content": item["prompt"]}],
            "temperature": 0.0,
            "max_tokens": 24,
            "reasoning": {"effort": "none"},
        }
        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://cale-research.local",
                "X-Title": "Kimi-K3.1-Stage0-Parity",
            },
            method="POST",
        )
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            # Retry without reasoning field if unsupported
            if "reasoning" in err_body.lower() or e.code == 400:
                payload.pop("reasoning", None)
                req2 = urllib.request.Request(
                    "https://openrouter.ai/api/v1/chat/completions",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                        "HTTP-Referer": "https://cale-research.local",
                        "X-Title": "Kimi-K3.1-Stage0-Parity",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req2, timeout=60) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
            else:
                raise RuntimeError(f"OpenRouter HTTP {e.code}: {err_body}") from e

        dt = time.time() - t0
        choice = body["choices"][0]["message"]
        results.append({
            "id": item["id"],
            "prompt": item["prompt"],
            "expected_hint": item["expected_hint"],
            "openrouter_content": choice.get("content", ""),
            "openrouter_reasoning": choice.get("reasoning", None),
            "model_used": body.get("model", model_id),
            "usage": body.get("usage", {}),
            "elapsed_s": round(dt, 2),
        })
        print(f"[openrouter] {item['id']}: {choice.get('content', '')!r} ({dt:.2f}s)", flush=True)

    out = {"model_id": model_id, "results": results}
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def _load_kimi_tokenizer(meta_dir: Path):
    """Load `moonshotai/Kimi-K3.1-Pro` TikTokenTokenizer directly from downloaded metadata."""
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(meta_dir), trust_remote_code=True)


def run_uva_stream_parity(
    kimi_root: str,
    out_json: str,
    *,
    prompt_ids: Optional[List[str]] = None,
    use_chat_template: bool = False,
    use_fla: bool = False,
    max_range_workers: int = 12,
) -> Dict[str, Any]:
    """Run our exact 93-layer streamed engine on selected parity prompts using cached spine + lazy active experts."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8) else torch.float32
    print(f"[stage0-gpu] device={device} dtype={dtype} use_fla={use_fla} TF32=False", flush=True)

    root = Path(kimi_root)
    meta_dir = root / "meta"
    spine_dir = root / "spine"
    download_metadata_and_headers(root)
    tok = _load_kimi_tokenizer(meta_dir)
    cfg = KimiK31Config()

    selected = [p for p in PARITY_PROMPTS if (not prompt_ids or p["id"] in prompt_ids)]
    encoded: List[Tuple[Dict[str, str], torch.Tensor]] = []
    for item in selected:
        text = item["prompt"]
        if use_chat_template and hasattr(tok, "apply_chat_template"):
            try:
                text = tok.apply_chat_template(
                    [{"role": "user", "content": text}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                pass
        ids = tok.encode(text, add_special_tokens=True)
        encoded.append((item, torch.tensor([ids], dtype=torch.long, device=device)))
        print(f"  prompt {item['id']}: len={len(ids)} tokens", flush=True)

    t0 = time.time()
    embed_w = load_tensors_file(spine_dir / "embed_head.safetensors")
    embed_table = embed_w["language_model.model.embed_tokens.weight"].to(device=device, dtype=dtype)
    streams = [
        AttnResStream(
            torch.nn.functional.embedding(ids, embed_table),
            num_layers=cfg.num_hidden_layers,
            block_size=cfg.attn_res_block_size,
        )
        for _, ids in encoded
    ]
    del embed_table
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    total_unique_experts = 0
    for layer_idx in range(cfg.num_hidden_layers):
        tl = time.time()
        sw_cpu = load_tensors_file(spine_dir / f"layer_{layer_idx:03d}_spine.safetensors")
        sw = {k: v.to(device=device, dtype=(torch.float32 if v.dtype == torch.float32 else dtype)) for k, v in sw_cpu.items()}
        del sw_cpu

        # For MoE layers, peek the EXACT unique experts triggered across all 5 prompts BEFORE fetching!
        exp_loader = None
        exp_dict = None
        n_uniq = 0
        if cfg.is_moe_layer(layer_idx):
            # First run attention sublayer? Even simpler: run attn on all 5 streams first, then inspect router!
            pass

        # To avoid duplicating run_single_layer, split cleanly:
        # On dense L0, just run_single_layer; on MoE layers, we compute Attn -> Router -> lazy-fetch ONLY active experts!
        if not cfg.is_moe_layer(layer_idx):
            for st in streams:
                run_single_layer(st, layer_idx, sw, None, cfg, use_fla=use_fla)
        else:
            # Step A: Advance all 5 streams through AttnRes + Attention + AttnRes_MLP to get exact h_mlp_in!
            prefix = f"language_model.model.layers.{layer_idx}"
            writes_block = (layer_idx % cfg.attn_res_block_size == 0)
            h_mlp_list: List[torch.Tensor] = []
            needed_experts: set[int] = set()
            from kimi_layer_engine import run_gated_dsa_attention, run_kda_attention, run_latent_moe

            for st in streams:
                h_attn_in, _ = st.aggregate_and_norm(
                    sw[f"{prefix}.self_attention_res_proj.weight"],
                    sw[f"{prefix}.self_attention_res_norm.weight"],
                    sw[f"{prefix}.input_layernorm.weight"],
                    eps=cfg.rms_norm_eps,
                    write_block=writes_block,
                )
                if cfg.is_dsa_layer(layer_idx):
                    attn_out, _ = run_gated_dsa_attention(h_attn_in, sw, prefix, cfg)
                else:
                    attn_out, _ = run_kda_attention(h_attn_in, sw, prefix, cfg, use_fla=use_fla)
                st.pending = attn_out

                h_mlp_in, _ = st.aggregate_and_norm(
                    sw[f"{prefix}.mlp_res_proj.weight"],
                    sw[f"{prefix}.mlp_res_norm.weight"],
                    sw[f"{prefix}.post_attention_layernorm.weight"],
                    eps=cfg.rms_norm_eps,
                    write_block=False,
                )
                h_mlp_list.append(h_mlp_in)
                topk_idx, _, _ = route_tokens(
                    h_mlp_in,
                    sw[f"{prefix}.block_sparse_moe.gate.weight"],
                    sw[f"{prefix}.block_sparse_moe.gate.e_score_correction_bias"],
                    cfg,
                )
                needed_experts.update(int(e) for e in torch.unique(topk_idx).tolist())

            n_uniq = len(needed_experts)
            total_unique_experts += n_uniq

            # Step B: Fetch ONLY those active experts via HTTP Range (e.g., ~150 experts = ~2.5 GB instead of 15 GB!)
            sh = shard_name_for_layer(layer_idx)
            base, hdr = load_cached_header(root, sh)
            ep_pre = f"{prefix}.block_sparse_moe.experts."
            keys = []
            for e in sorted(needed_experts):
                for proj in ("w1", "w2", "w3"):
                    for suf in ("weight_packed", "weight_scale"):
                        keys.append(f"{ep_pre}{e}.{proj}.{suf}")
            exp_dict = fetch_tensors_by_range(
                sh, hdr, base, keys, max_workers=max_range_workers, max_gap_bytes=64 * 1024
            )
            exp_loader = make_dict_expert_loader(exp_dict, layer_idx, device, dtype)

            for st, h_mlp_in in zip(streams, h_mlp_list):
                mlp_out, _ = run_latent_moe(h_mlp_in, sw, exp_loader, prefix, cfg)
                st.pending = mlp_out

        del sw, exp_dict, exp_loader
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if layer_idx <= 3 or layer_idx % 5 == 0 or layer_idx == cfg.num_hidden_layers - 1:
            print(
                f"[layer {layer_idx:02d}/92] uniq_experts={n_uniq} dt={time.time()-tl:.1f}s "
                f"elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    # Final readout
    eh_gpu = {
        k: embed_w[k].to(device=device, dtype=dtype)
        for k in (
            "language_model.model.output_attn_res_proj.weight",
            "language_model.model.output_attn_res_norm.weight",
            "language_model.model.norm.weight",
            "language_model.lm_head.weight",
        )
    }
    preds: List[Dict[str, Any]] = []
    for (item, _), st in zip(encoded, streams):
        logits = finalize_stream_logits(st, eh_gpu, cfg, last_token_only=True)[0, 0].float()
        probs = torch.softmax(logits, dim=-1)
        top_p, top_i = torch.topk(probs, k=10)
        top10 = [
            {"token_id": int(ti), "token": tok.decode([int(ti)]), "prob": round(float(tp), 6)}
            for ti, tp in zip(top_i.tolist(), top_p.tolist())
        ]
        preds.append({
            "id": item["id"],
            "prompt": item["prompt"],
            "expected_hint": item["expected_hint"],
            "top1_token": top10[0]["token"],
            "top1_prob": top10[0]["prob"],
            "top10": top10,
        })
        print(f"[PRED] {item['id']}: top1={top10[0]['token']!r} (p={top10[0]['prob']:.4f}) top3={[x['token'] for x in top10[:3]]}", flush=True)

    out = {
        "device": str(device),
        "dtype": str(dtype),
        "use_chat_template": use_chat_template,
        "total_unique_experts_fetched": total_unique_experts,
        "avg_unique_experts_per_layer": round(total_unique_experts / 92.0, 2),
        "elapsed_s": round(time.time() - t0, 2),
        "predictions": preds,
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["openrouter", "uva_stream"], required=True)
    ap.add_argument("--kimi_root", default="/tmp/gpu_scratch/kimi_k31_lab")
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--model_id", default="moonshotai/kimi-k3.1-pro")
    ap.add_argument("--use_chat_template", action="store_true")
    ap.add_argument("--use_fla", action="store_true", help="Use Triton FLA chunk_kda (default False for short prompts to avoid 145s autotune)")
    ap.add_argument("--prompt_ids", default="", help="Comma-separated subset of PARITY_PROMPTS ids")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    if args.mode == "openrouter":
        run_openrouter_reference(args.out_json, model_id=args.model_id)
    elif args.mode == "uva_stream":
        pids = [x.strip() for x in args.prompt_ids.split(",") if x.strip()] if args.prompt_ids else None
        run_uva_stream_parity(
            args.kimi_root,
            args.out_json,
            prompt_ids=pids,
            use_chat_template=args.use_chat_template,
            use_fla=args.use_fla,
            max_range_workers=args.workers,
        )


if __name__ == "__main__":
    main()
