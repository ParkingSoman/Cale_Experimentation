# Accordion Smorgasbord (`smorgasbord/`)

**One `Qwen4-35B-A3B` parent, programmable zero-gradient models — strictly audited (`stop_reason == "eos"` + closed `</think>`, zero eval overlap).**

We score the teacher's `5.24M` routed MoE neurons on small trace sets (1–16 traces), keep `0.1%` to `25%` of routed neurons via closed-form Coupled OBS (`zero SGD`), and expand or collapse the model like an accordion:

- **6B Specialist Cartridges (`5.97B`, `87.5%` routed neurons deleted, ~21s build):** 1-trace Math (`3^19 mod 7` → `16/24` strict EOS vs `5/24` base; all 4 tested single traces beat base), live-executed Regex/SQL (`17/24`), Rust Borrow-Checker (`10/16` strict / `14/16` incl. max-tok), strict zero-leak Socratic Tutor (`15/16`, `0` loops), Philosophy (`12/16`, `0` loops), Creative Writing (`5/16` vs `1/16` base), and super-additive **`Math + Python`** (`0/12` + `1/12` → `5/12` live SciCode!).
- **99.5% & 99.9%-Routed-Deleted Micro-Jev (`161M` / `32M` routed + `1.94B` untouched backbone):** Single-forward-pass System-1 decisions in `30–41 ms` — **ShellGuard** (`93.3%` cal / `0.993` AUROC at `0.5%`; `83.3%` / `0.917` AUROC at `0.1%`), **5-way Intent Router** (`90.0%` cal), and **Legal Risk Clauses** (`78.3%` at `0.5%`, `86.7%` at `1%`), while `0%` bare backbone and `0.5%` random neurons both sit at exact coin-flip (`0.43–0.56` AUROC). *(Audit note: `jev_chess` excluded due to English commentary cues; `jev_bug` & `jev_entail` fail at `0.5%` because multi-step reasoning needs `<think>`.)*
- **Backbone Looping Discovery:** Across 744 cross-domain 6B runs, out-of-domain prompts loop **`83.3%`** of the time inside `<think>` vs **`18.0%`** in-domain (`91.4%` trapped before `</think>`).

Downloadable weights & exact recipes live in [`prototypes/smorgasbord-6b-specialists/`](../../../../prototypes/smorgasbord-6b-specialists/README.md) and [`prototypes/micro-jev-99.5pct/`](../../../../prototypes/micro-jev-99.5pct/README.md).

## Quick Verification (Pure CPU)

```bash
cd labs/decomposition
HYPERLAB_CPU_ONLY=1 python3 -m unittest hyperlab.smorgasbord.test_smorgasbord -v
HYPERLAB_CPU_ONLY=1 python3 -m hyperlab.smorgasbord.run audit
```
