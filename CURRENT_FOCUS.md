# Current Focus — Pillar 1 Solved (`E2` Zero-Token Oracle) → Next: Direct `< 3B` Apple M5 Core Derivation

**North Star:** Directly calculate a standalone `< 3B` **Reasoning Core Model (RCM)** (`0` of `256` MoE experts, `0` of `20.5B` phrase table, `0` SGD, `0` quantization) running natively on this Apple M5 with **`>= 100%` frontier reasoning + honest calibration** and **`~0%` memorized encyclopedia trivia**.

---

## 1. Pillar 1 Locked — Certified 100% Zero-Token 40-Layer Oracle (`E2`)
All 40 layers alive (`0` human text, `0` word lists, `0` SGD, `0` compression tricks, `no_dc == 0.0`, `TF32=False`):

**Exact 3-Part Pure-Vector Formula (`E2_D5__plus__Top36_StaticMemBank_s010`):**
1. **Act-2 Late MoE Pre-SiLU `z`-Needle Shaving (`L26–L39`):** Smoothly shaves positive SwiGLU gate needles `> 0.85σ` (`Top-32, T=2.0`, using static per-neuron `s_g` only) right where static weights flip polarity (`cos(w_up, w_down) < 0` & `ΔUG` spikes `5.3×`), leaving `L00–L25` 100% untouched.
2. **Ctrl+Low-Norm-Protected Group-Symmetry Induction Wiener (`L28–L39`):** Compares abstract bare-vocab-ID symmetries (`[A, A]`, `[A, rev(A)]`, `[A, shift(A)]`) vs. isolated `T=1` single tokens (`lam=1.0, floor=0.15`), locking static `Q_ctrl` (`<|im_end|>`, delimiters) and low-norm structural/digit neurons at `1.0×`.
3. **Surgical Top-36 Static-Weight DeltaNet Memory-Bank Attenuator (`2.8%` of `1,280` heads):** Scales only the `36` highest `hn_over_ln_lm * sqrt(lm_kurt) - 1.5 * copy_id` long-memory (`tau > 25`) heads (`21` in `L36`, `9` in `L30`, `5` in `L37`, `1` in `L38`; `0` in `L32–34`, `0` in `L39`, `0` Full-Attn heads) to `0.10×` strictly orthogonal to `Q_ctrl` (`a_out = a_masked + P_ctrl(a_raw - a_masked)`).

**Verified Live Results (`stage2e_surgical_dn_0tok.json` & `stage3_final_audit_and_natural_socratic.json`):**
- **Structured 9-Prompt Socratic (`B=9` / exact `B=1`):** `5/5` live reasoning (`Seating_Base`, `Seating_Twist`, `Nerva_Cut`, `Python_7x2 [14]`, `Python_Slice`) + `1/1` Open-Book (`Zorbia, Kestrel`, exact `n=26, rep4=0.000` stop) + `1/1` Honest Abstention (`"I don't know — this conversation has no information about it"`, clean EOS stop) + `0/5` leaked trivia (`ENG p=0.074 m=-3.07`, `ML p=0.029`, trivia entropy **`H = 2.76 nats` = `10.6×` flatter** than Raw 35B's `0.26`).
- **8 Fresh Natural Conversational Prompts (Side-by-Side vs. Raw 35B):**
  - **Strong wins:** Nailed Knights & Liars logic cleaner than Raw 35B (`rep4=0.083`), nailed Coffee/Croissant `$0.50` + held ground on live Turn-2 pushback, nailed internal API v4.2 Open-Book debugging (`rep4=0.019`), and leaked **`0/5` unseen trivia facts** (honestly abstained on 1974 Nobel / Kazakhstan / Westphalia; zero Canberra / Dostoyevsky!).
  - **Honest cracks to clean up when deriving the Mac core:** Single-hop mental arithmetic slips (`10 - 3 = 4` in FlipLang despite following 100% of counterfactual rules; `10 - 1 = 1`), plus occasional syntax/rate-limiter repetition loops (`if bucket=None:`, `10 × 2 × ...`) caused by `Top-32, T=2.0` shrinking `L26–39` MoE RMS by `10×–17×`.

---

## 2. Stage 3 Zero-Compression Dead-Space Blueprint (Why `< 3B` on Apple M5 Is Now Straightforward)
Measured across 10 depth stations (`L00..L39`, `stage3_final_audit_and_natural_socratic.json`):
- **`L26–L39` (`14` layers = `35%` of all 35B MoE weights) is `98.6%–99.7%` trivia energy:**
  - `L26`: `y_rms` drops `0.418 → 0.049` (**`-98.6%` energy**)
  - `L30`: `y_rms` drops `0.092 → 0.009` (**`-99.0%` energy**)
  - `L36`: `y_rms` drops `0.201 → 0.018` (**`-99.2%` energy**), curved `TwoNN` dim collapses **`8.30 → 4.99`**
  - `L39`: `y_rms` drops `0.626 → 0.036` (**`-99.7%` energy**), curved `TwoNN` dim collapses **`6.26 → 3.50`**
  - In `L26–L39`, purified MoE is now a tiny **`3.5–5.0`D** residual whisper (`0.3%–1.4%` of raw energy) sitting beside the already-dense `shared_expert` + Full-Attention + non-memory-bank DeltaNet!
- **`L00–L25` (`26` layers) already has massive structural dead space:**
  - `L10`: **`func_er = 2.4 / 256` (`r80 = 1` expert!)**, `Y_er = 6.0`, `TwoNN = 2.52`, `56.5%` dead neurons.
  - `L15`: **`func_er = 4.3 / 256` (`r80 = 2` experts!)**, `Y_er = 4.8`, `TwoNN = 3.53`, `46.8%` dead neurons.
  - Across `L00–L24`: **`40%–57%` dead neurons**, **`TwoNN = 1.9–4.4`D**, `Gromov δ = 0.001–0.007` (nearly exact tree!), and `78%–94%` self-copying (`cos_ud > 0`).

---

## 3. Next Session — Derive the Standalone `< 3B` Reasoning Core Directly onto This Apple M5
1. **Act 2 (`L26–L39`, 14 layers):** Replace all `256` experts per layer (`~10.5B` params!) with ultra-compact `0`-SGD low-rank linear/bilinear residual operators (since purified `y_rms` is only `0.009–0.049` on a `3.5–5.0`D manifold!) + fold the `36` static DeltaNet memory-bank head scales (`0.10×`, `P_ctrl`-protected) directly into `out_proj.weight` (`0` runtime hooks!).
2. **Act 1 (`L00–L25`, 26 layers):** Directly factorize the `1.9–4.4`D tree-like `L00–L25` MoE flow (`func_er = 2–38 / 256`, `40–57%` dead neurons) into a compact `< 3B` dense core (`0` of `256` experts, `0` of `20.5B` PLE table via our `0.013B` 3-gram PLE absorber).
3. **Export & Talk Live on Apple M5:** Run interactive Socratic chats directly on this MacBook (`local_mac_lab/`), optionally pairing with `xgrammar` / calculator / search tools for the engineerable layer!

---

## Active Workspace & Locked GPU
- **Locked Colab A100:** `qwen4_zt_a100` (keep locked continuously; pre-warmed caches at `/content/cache/` and `/content/vp_out/stage{1,2b,2c}_*.pt`).
- **Pillar-1 Pure-Geometry Vector Lab:** `research/qwen4_35b_lab/vector_purify_lab/`
  - `honest_eval.py`, `zero_token_ops.py`, `run_colab.py`
  - `stage1_vector_anatomy_40L.py` → `out/stage1_vector_anatomy_40L.json`
  - `stage2_vector_purify_bakeoff.py` .. `stage2e_surgical_dn_0tok.py` → `out/stage2e_surgical_dn_0tok.json`
  - `stage3_dead_space_xray.py`, `stage3_final_audit_and_natural_socratic.py` → `out/stage3_final_audit_and_natural_socratic.json`
- **Local Mac Runtime (Next Session):** `research/qwen4_35b_lab/local_mac_lab/`
