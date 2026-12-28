# llama.cpp / CUDA Runtime: Agent Reference

## Files
- `cartridge_to_gguf.py`: published MLX cartridge + parent GGUF -> GGUF with grouped expert widths.
- `patches/llama.cpp-b13171-grouped-experts.patch`: loader and graph support, for llama.cpp tag `b13171`.
- `patches/llama.cpp-pr35869-grouped-experts.patch`: the same change on top of llama.cpp PR #35869, for long windows.
- `cartridges.example.ini`: several cartridges behind one port, one loaded at a time.
- `test_gguf.py`: answers, speed, and next-token probabilities (GPU vs CPU).
- `tests/mlx_reference_*.py`: position-by-position comparison with the original MLX runtime.

## Setup
```bash
git clone --depth 1 --branch b13171 https://github.com/ggml-org/llama.cpp
cd llama.cpp && git apply /path/to/patches/llama.cpp-b13171-grouped-experts.patch
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON && cmake --build build --target llama-server -j

pip install gguf numpy
python cartridge_to_gguf.py PACK/cartridges/6b_regex_sql \
  Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf 6b_regex_sql-00001-of-00002.gguf

llama-server --models-preset cartridges.example.ini --models-max 1
```
The parent is a two-part `qwen4exp` GGUF of `Qwen4-35B-A3B` with the PLE table alone in part 2 (tested: Unsloth `UD-Q4_K_XL`). Part 2 is linked, not copied.

## Long windows (context in system RAM)
Only 10 of the 40 layers store a growing context, and each token reads about 2,050 positions of it. llama.cpp PRs #35384 and #35869 (drafts, CUDA on Linux) keep it in pinned RAM, with a small GPU cache of recent rows.
```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git fetch origin pull/35869/head && git checkout 1900381c268dbfc43c90d6e64febcb38d1b99949
git apply /path/to/patches/llama.cpp-pr35869-grouped-experts.patch   # then build as above
```

## Commands behind the README tables
Common flags: `-ngl 99 -np 1 -fa on -ctk q8_0 -ctv q8_0 -t 8`.
```bash
# cartridge, 64k (b13171)
llama-server -m 6b_regex_sql-00001-of-00002.gguf -c 65536 -ot token_embd=CPU -ub 1024 --n-cpu-moe 6
# dense 35B, 64k (b13171)
llama-server -m Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf -c 65536 -ot per_layer_token_embd=CPU -ub 2048 \
  --load-mode none --n-cpu-moe 40 --moe-cache-mib 2800
# 128k: PR build, -c 131072, --n-cpu-moe 2 (cartridge) or --moe-cache-mib 3150 (dense; 3000 for the 120k row), plus
LLAMA_KV_OFFLOAD_ROWS=8192 llama-server ... --kv-offload-dir /path/to/empty/dir
```
`test_gguf.py speed MODEL CTX [flags]` runs the cartridge rows on `b13171`.

## Format
- Per layer and group `g0..g7`: `blk.N.ffn_{gate,up,down}_exps.gI` and `blk.N.ffn_exps_map.gI`, an I32 `[1, n_expert]` table with the position of each expert in the group, or `-1`.
- `ggml_mul_mat_id` returns zero for an id of `-1`, so the group outputs are added up.
- MLX 4-bit affine (`scale*q + bias`, groups of 64) maps onto `Q4_1` (blocks of 32). Only scales and biases are rounded, from BF16 to FP16 (error below `1e-6`).
- Widths must be multiples of 32.

## Limits
- The MTP layer is dropped. The MoE expert cache (`--moe-cache-mib`) skips grouped layers. LoRA is not supported.
- Micro-Jev cartridges are not converted yet: some of their experts are fully deleted and their quantization groups are 32 wide.
