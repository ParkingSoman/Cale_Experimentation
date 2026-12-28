# llama.cpp / CUDA Runtime: Agent Reference

## Files
- `cartridge_to_gguf.py`: published MLX cartridge + parent GGUF -> GGUF with grouped expert widths.
- `patches/llama.cpp-b13171-grouped-experts.patch`: loader and graph support, for llama.cpp tag `b13171`.
- `patches/llama.cpp-pr35869-grouped-experts.patch`: the same change on top of llama.cpp PR #35869, for long windows.
- `cartridges.example.ini`: several cartridges behind one port, one loaded at a time.
- `bench_session.py`: the speed benchmark behind the README tables.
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
`bench_session.py` sets the common flags: `-np 1 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -t 8`. `LLAMACPP_REPO` is a llama.cpp clone that has the tag `b13171`.
```bash
export LLAMACPP_REPO=/path/to/llama.cpp LLAMA_SERVER=/path/to/llama-server
CUT="6b_regex_sql-00001-of-00002.gguf"; CUT_FLAGS="-ot token_embd=CPU -ub 1024"
FULL="Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"; FULL_FLAGS="-ot per_layer_token_embd=CPU -ub 2048 --load-mode none --n-cpu-moe 40"
# b13171 (patched for the cartridge)
python bench_session.py cut32    $CUT  32768  1000,8000,24000 $CUT_FLAGS                    # add --n-cpu-moe 40 for all experts on CPU
python bench_session.py cut64    $CUT  65536  1000,8000,50000 $CUT_FLAGS --n-cpu-moe 6
python bench_session.py dense64  $FULL 65536  1000,8000,50000 $FULL_FLAGS --moe-cache-mib 2800
# PR #35869 build
export LLAMA_KV_OFFLOAD_ROWS=8192
python bench_session.py cut128   $CUT  131072 1000,8000,50000,120000 $CUT_FLAGS --n-cpu-moe 2 --kv-offload-dir /path/to/empty/dir
python bench_session.py dense128 $FULL 131072 1000,8000,50000,120000 $FULL_FLAGS --moe-cache-mib 3150 --kv-offload-dir /path/to/empty/dir
```

## Format
- Per layer and group `g0..g7`: `blk.N.ffn_{gate,up,down}_exps.gI` and `blk.N.ffn_exps_map.gI`, an I32 `[1, n_expert]` table with the position of each expert in the group, or `-1`.
- `ggml_mul_mat_id` returns zero for an id of `-1`, so the group outputs are added up.
- MLX 4-bit affine (`scale*q + bias`, groups of 64) maps onto `Q4_1` (blocks of 32). Only scales and biases are rounded, from BF16 to FP16 (error below `1e-6`).
- Widths must be multiples of 32.

## Limits
- The MTP layer is dropped. The MoE expert cache (`--moe-cache-mib`) skips grouped layers. LoRA is not supported.
- Micro-Jev cartridges are not converted yet: some of their experts are fully deleted and their quantization groups are 32 wide.
