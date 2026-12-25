# Reproducing the trace study

Run from `labs/decomposition`. Use the existing Studio MLX environment and local grading environment. Preserve the parent, vault and previous checkpoints. The Studio and laptop corpus orders differ. New vaults save token positions. The legacy loader checks the original A/B indices and control weights. The Studio build asserts the verified split for this study.

## Inputs and safeguards

- MLX uses `out/fast/env/bin/python -Bu -m hyperlab.trace_study.run STAGE NAME`. Each invocation is one process with a 295-second timer. Never start two GPU stages together.
- Recreate the grading environment with Python 3.12, EvalPlus 0.3.1 and z3-solver 5.5.0.0 under `.runtime/trace-audit-env` at the repository root. Run `freeze.py` there with HumanEval+ v0.1.10 available. Run `stretch.py` with NumPy. Both generators refuse changed manifests. An embedded hash guards each test set at inference.
- Baselines use `test parent`, `test 10b` and `test 6b`. Transfer both parent result files to the laptop before running the separate module `hyperlab.trace_study.standalone` with and without `--native`. The standalone run uses the U17D saved tokenizer mapping and decodes batches without left padding.
- Run `harvest` for control, python, deduction and falsification. Use the first 16 EOS-complete responses with closed reasoning and nonempty final text. These are completeness checks only. Mixed uses the first 6, 5 and 5 responses from the three specialists.
- Use `score`, `build`, `test`, `stretch` and `regress` for each arm. The base ablation omits harvest and score. Replica has an independent programming prompt bank. The py1, py4 and py8 arms reuse the first k programming responses with 512 positions per response and use `code` for the Python-only battery. Repeat with `code py0` and `code py16` to check the same batch of 24 on the base and Python checkpoints.
- A new output namespace is required for a clean rebuild. Repeating a test reuses matching saved prompts. Build refuses to replace an existing checkpoint. A failed or interrupted stage is unscored. Check metadata before retrying.

## Outputs

The study directory is `out/neuron_tree/nt_fast/hyperlab/trace_study_v1`. Keep full local JSON transcripts and masks. Studio checkpoints are in the sibling `ckpts/trace_v1_*` directories. Confirm that mask hashes, 32,768 channels per layer and six-bit packing match. Only donor scores enter selection. The fit caches use P0, with neither recovery nor donor rows.

Run the CPU module `hyperlab.trace_study.audit` before grading, and again after collecting replica demonstrations. It uses existing body-six, prompt-five and content-three word checks and additionally screens function names. Exclude all flagged tasks from all primary rows. Never use the test cases to choose a mask.

Use `bash hyperlab/trace_study/grade.sh self` followed by `bash hyperlab/trace_study/grade.sh NAME ...` on macOS. Redirect stdout to a fresh JSONL file. The wrapper applies Seatbelt restrictions before evaluating generated functions in EvalPlus child processes. Darwin rejects EvalPlus's address-space limit, so this wrapper uses a CPU limit, EvalPlus timeouts, an import allowlist and OS isolation. Review unsupported imports as failures. Run `HYPERLAB_CPU_ONLY=1 out/fast/env/bin/python -B -m hyperlab.trace_study.summarize FILE ...` with one result per model. Read `comparison.md` and `evidence.json` in the study directory. Run the CPU module `hyperlab.trace_study.viewer` to generate `compare.html`. Run `HYPERLAB_CPU_ONLY=1 out/fast/env/bin/python -B -m unittest hyperlab.trace_study.test_study` for CPU invariants.

## Reused components

[EvalPlus](https://github.com/evalplus/evalplus/blob/master/evalplus/evaluate.py) supplies executable base and extra tests under Apache-2.0. [Z3](https://github.com/Z3Prover/z3/blob/master/src/api/python/z3/z3.py) verifies the unique bit strings under MIT. The custom parts pair alternative problem presentations, capture the existing Qwen4 MLX router activity and compare the masks. [Wanda](https://github.com/locuslab/wanda/blob/main/lib/prune.py) uses PyTorch magnitude and activation pruning. Its linear-layer pruning routine cannot replace the existing ragged expert packing and coupled reconstruction. The [s1 training script](https://github.com/simplescaling/s1/blob/main/train/sft.py) requires supervised gradient updates, outside this extraction comparison.
