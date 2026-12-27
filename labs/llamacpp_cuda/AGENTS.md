# llama.cpp / CUDA Runtime: Agent Reference

## Files
- `cartridge_to_gguf.py`: published MLX cartridge + parent GGUF -> GGUF with grouped expert widths.
- `patches/llama.cpp-b13171-grouped-experts.patch`: loader and graph support, for llama.cpp tag `b13171`.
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

## Format
- Per layer and group `g0..g7`: `blk.N.ffn_{gate,up,down}_exps.gI` and `blk.N.ffn_exps_map.gI`, an I32 `[1, n_expert]` table with the position of each expert in the group, or `-1`.
- `ggml_mul_mat_id` returns zero for an id of `-1`, so the group outputs are added up.
- MLX 4-bit affine (`scale*q + bias`, groups of 64) maps onto `Q4_1` (blocks of 32). Only scales and biases are rounded, from BF16 to FP16 (error below `1e-6`).
- Widths must be multiples of 32.

## Limits
- The MTP layer is dropped. The MoE expert cache (`--moe-cache-mib`) skips grouped layers. LoRA is not supported.
- Micro-Jev cartridges are not converted yet: some of their experts are fully deleted and their quantization groups are 32 wide.
