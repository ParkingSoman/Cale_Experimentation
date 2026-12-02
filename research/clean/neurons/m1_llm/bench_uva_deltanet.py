"""UVA Fast DeltaNet Kernel Audit & Benchmark (Qwen3.5-2B Layers 0..21).

Tests 3 zero-compromise acceleration paths for Qwen3.5-2B's 18 Gated DeltaNet (`linear_attention`) layers
against the default `transformers` reference PyTorch fallback:
  1. Baseline: default `forward_to_layer_post_attn` (64 seqs x 128 tok, bs=8)
  2. `vllm` vendored Triton `fla` + `causal_conv1d` kernels (zero pip install if present in `/bigtemp/fkm5yp/vllm-env`!)
  3. `torch.compile` on `Qwen3_5GatedDeltaNet` (`mode="default"`)

Checks exact numerical parity (`max_abs_diff`, `mean_abs_diff`) against the baseline before reporting any speedup!
"""
import argparse
import importlib
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm_common as lc  # noqa: E402


def find_vllm_fla_ops():
    """Search installed `vllm` / `fla` modules for vendored Triton `chunk_gated_delta_rule` and `causal_conv1d`."""
    found = {"chunk_gated_delta_rule": None, "causal_conv1d_fn": None, "paths": []}
    candidates_gdr = [
        ("fla.ops.gated_delta_rule", "chunk_gated_delta_rule"),
        ("vllm.model_executor.layers.fla.ops", "chunk_gated_delta_rule"),
        ("vllm.model_executor.layers.fla.ops.gated_delta_rule", "chunk_gated_delta_rule"),
    ]
    candidates_conv = [
        ("causal_conv1d", "causal_conv1d_fn"),
        ("vllm.model_executor.layers.mamba.ops.causal_conv1d", "causal_conv1d_fn"),
    ]
    for mod_name, fn_name in candidates_gdr:
        try:
            m = importlib.import_module(mod_name)
            fn = getattr(m, fn_name, None)
            if fn is not None:
                found["chunk_gated_delta_rule"] = fn
                found["paths"].append(f"{mod_name}.{fn_name}")
                break
        except Exception:
            pass
    for mod_name, fn_name in candidates_conv:
        try:
            m = importlib.import_module(mod_name)
            fn = getattr(m, fn_name, None)
            if fn is not None:
                found["causal_conv1d_fn"] = fn
                found["paths"].append(f"{mod_name}.{fn_name}")
                break
        except Exception:
            pass
    return found


@torch.no_grad()
def bench_pass(text_model, ids, layer_idx=22, bs=8):
    # Warmup 1 batch
    _ = lc.forward_to_layer_post_attn(text_model, ids[:bs], layer_idx=layer_idx, bs=bs)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    h_pa, _ = lc.forward_to_layer_post_attn(text_model, ids, layer_idx=layer_idx, bs=bs)
    torch.cuda.synchronize()
    return round(time.perf_counter() - t0, 3), h_pa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="/bigtemp/fkm5yp/m1_llm/eval_bundle.pt")
    ap.add_argument("--out", default="/bigtemp/fkm5yp/m1_llm/l22_local_pack/bench_uva_deltanet.json")
    ap.add_argument("--n_seqs", type=int, default=64)
    ap.add_argument("--bs", type=int, default=8)
    args = ap.parse_args()

    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    ids = bundle["test_suites"]["prose"][: args.n_seqs]
    layer_idx = int(bundle["layer_idx"])

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    gpu_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 1) if torch.cuda.is_available() else 0.0
    print(f"=== UVA DeltaNet Kernel Benchmark | gpu={gpu_name} ({gpu_gb} GB) | N={args.n_seqs} bs={args.bs} ===", flush=True)

    text_model, _, _, _ = lc.load_qwen35_text_backbone(bundle["model_dir"], dtype=lc.DEFAULT_DTYPE, dev=lc.DEV)
    res = {"gpu": gpu_name, "gpu_gb": gpu_gb, "dtype": str(lc.DEFAULT_DTYPE), "n_seqs": args.n_seqs, "bs": args.bs}

    # 1. Baseline (transformers reference PyTorch fallback)
    sec_base, h_base = bench_pass(text_model, ids, layer_idx=layer_idx, bs=args.bs)
    res["baseline_sec"] = sec_base
    res["baseline_256seq_est_sec"] = round(sec_base * (256.0 / args.n_seqs), 2)
    print(f"  [1] Baseline fallback: {sec_base:.3f}s (256-seq est: {res['baseline_256seq_est_sec']:.1f}s)", flush=True)

    # 2. Check vendored vLLM / FLA Triton kernels
    ops = find_vllm_fla_ops()
    res["found_kernels"] = ops["paths"]
    print(f"  [2] Discovered kernels: {ops['paths']}", flush=True)

    if ops["chunk_gated_delta_rule"] is not None:
        try:
            import transformers.models.qwen3_5.modeling_qwen3_5 as qm
            orig_gdr = qm.torch_chunk_gated_delta_rule
            vllm_gdr = ops["chunk_gated_delta_rule"]

            def _wrapped_gdr(query, key, value, g, beta, chunk_size=64, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False, **kwargs):
                return vllm_gdr(
                    query, key, value, g=g, beta=beta,
                    initial_state=initial_state, output_final_state=output_final_state,
                    use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                )

            qm.torch_chunk_gated_delta_rule = _wrapped_gdr
            try:
                sec_triton, h_triton = bench_pass(text_model, ids, layer_idx=layer_idx, bs=args.bs)
                diff_max = float((h_base.float() - h_triton.float()).abs().max().item())
                diff_mean = float((h_base.float() - h_triton.float()).abs().mean().item())
                res["triton_gdr_sec"] = sec_triton
                res["triton_gdr_speedup"] = round(sec_base / max(sec_triton, 1e-6), 2)
                res["triton_gdr_max_diff"] = round(diff_max, 5)
                res["triton_gdr_mean_diff"] = round(diff_mean, 5)
                print(f"  [2] Triton GDR patched: {sec_triton:.3f}s ({res['triton_gdr_speedup']}x) | max_diff={diff_max:.2e} mean_diff={diff_mean:.2e}", flush=True)
            finally:
                qm.torch_chunk_gated_delta_rule = orig_gdr
        except Exception as e:
            res["triton_gdr_error"] = repr(e)
            print(f"  [2] Triton GDR patch failed: {e}", flush=True)

    # 3. torch.compile on each linear_attn module
    try:
        for li in range(layer_idx):
            blk = text_model.layers[li]
            if getattr(blk, "block_type", "") == "linear_attention":
                blk.linear_attn = torch.compile(blk.linear_attn, mode="default")
        t_c0 = time.perf_counter()
        # Warmup compiles the graph
        _ = lc.forward_to_layer_post_attn(text_model, ids[: args.bs], layer_idx=layer_idx, bs=args.bs)
        torch.cuda.synchronize()
        compile_warmup_sec = round(time.perf_counter() - t_c0, 2)
        t_c1 = time.perf_counter()
        h_comp, _ = lc.forward_to_layer_post_attn(text_model, ids, layer_idx=layer_idx, bs=args.bs)
        torch.cuda.synchronize()
        sec_comp = round(time.perf_counter() - t_c1, 3)
        diff_max = float((h_base.float() - h_comp.float()).abs().max().item())
        diff_mean = float((h_base.float() - h_comp.float()).abs().mean().item())
        res["compile_warmup_sec"] = compile_warmup_sec
        res["compile_sec"] = sec_comp
        res["compile_speedup"] = round(sec_base / max(sec_comp, 1e-6), 2)
        res["compile_max_diff"] = round(diff_max, 5)
        res["compile_mean_diff"] = round(diff_mean, 5)
        print(f"  [3] torch.compile: {sec_comp:.3f}s ({res['compile_speedup']}x, warmup={compile_warmup_sec}s) | max_diff={diff_max:.2e}", flush=True)
    except Exception as e:
        res["compile_error"] = repr(e)
        print(f"  [3] torch.compile failed: {e}", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=2)
    print(f"Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
