---
name: neuron-tree-theory
description: >-
  Use this skill when discussing, extending, or running experiments on the
  neuron-tree theory, zero-training coarsening, pruning/distillation,
  kept-neuron protection, selective per-capability coarsening, or neuron reading.
  Reads and maintains the single plain-English living theory document and loads
  modular checklists for experiment hygiene, neuron reading, and milestone gates.
---

# Neuron-Tree Theory Workflow

## 1. Start of Every Research Session
1. Read [COMPONENT-BARS.md](../../../research/clean/COMPONENT-BARS.md) (non-negotiable per-component 100% pass/fail bars), [DEFINITIONS.md](../../../research/clean/DEFINITIONS.md) (locked plain-English vocabulary: **Tree Mapping**, **Tree Rungs**), and [NEURON-TREE-THEORY.md](../../../research/clean/NEURON-TREE-THEORY.md) first — our single living source of truth for concepts, proven laws, open ideas, and dead ends.
2. Check `git log -n 3 --oneline` and the top status banner of the active milestone ledger and report ([MILESTONE-1-EVIDENCE.md](../../../research/clean/MILESTONE-1-EVIDENCE.md) and [MILESTONE-1-REPORT.md](../../../research/clean/MILESTONE-1-REPORT.md)) FIRST to read any already-catalogued adversarial audit P0/P1 bugs, claim scopes, retracted checks, and active falsification tests before manually scanning code.
3. **Python environment:** Run local experiment scripts with `research/clean/curves/.venv/bin/python` (PyTorch, torchvision, scipy, numpy; note MPS is unavailable inside the sandbox, so local runs execute on 4 CPU threads).

## 2. Modular Reference Playbooks (Load Only When Needed)
- **Designing & running experiments, training baselines, zero-photo solvers, or parallel sessions:** Read [references/experiment-hygiene.md](./references/experiment-hygiene.md).
- **Inspecting or describing individual neurons (crops, poles, feeders, verbs before nouns):** Read [references/neuron-reading-checklist.md](./references/neuron-reading-checklist.md).
- **Preparing or signing off a milestone report:** Read [references/milestone-gate.md](./references/milestone-gate.md) (and pair with the `adversarial-review` skill before closing any milestone).

## 3. Core Experiment Discipline
- **Autopsy before inventing:** Dissect saved trained checkpoints directly (subspace projections, component grafting, exact linear ceilings) to see what training actually changes before proposing new formulas.
- **Test ceilings & functional similarity first:** Run a 5-second oracle check before polishing an approximation, and always check functional output agreement on test inputs before assuming weight differences mean divergence.
- **Pure-weight & architecture-agnostic default:** Aim for formulas that apply across ResNets, ViTs, and LLMs alike. Include an identity check, a same-form random null, and kept-neuron activation drift measurements.
- **Enforce the Hard Jargon Gate (`GEMINI.md`):** Translate all math/tensor terms into everyday physical English in chat, plan summaries, and `NEURON-TREE-THEORY.md` (zero equations or raw variable names unless explicitly asked).

## 4. End of Session (Keep Living Theory Fresh)
Update [NEURON-TREE-THEORY.md](../../../research/clean/NEURON-TREE-THEORY.md) cleanly (always re-read fresh right before editing if a parallel session is active):
- Promote confirmed general principles into **Core Tenets** (short physical laws in plain English, no bulky tables).
- Keep **Current Gap & "Done" Bar** strictly accurate: celebrate real progress directly without hedging, but only mark a bar **Closed** once *every* clause has been tested apples-to-apples and passed adversarial review.
- **No ambiguous shorthand:** Never label a result `"ceiling"` or `"matches training"` without its exact qualifier right in the name (data source, cut subset, and metric).
- Move tested mechanisms into **Proven** (1-line key numbers) or **Dead Ends & Traps** (1-line reason why it failed), and log newly brainstormed ideas under **Cool Ideas to Test Next** immediately.
