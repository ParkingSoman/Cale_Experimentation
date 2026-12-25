# Curated Audited Transcripts — Programmable Capability Extraction

> **Audit Standard:** Every "pass" below terminated cleanly at `eos` with a closed `</think>` block. Every "loop" contrast shows the exact verbatim behavior inside `<think>` when a specialist cartridge is asked a question outside its domain. All raw transcripts live under `labs/decomposition/out/neuron_tree/nt_fast/hyperlab/smorgasbord_v1/evals/`.

---

## 1. One 512-Token Trace (`3^19 mod 7`) Unlocks Unseen Calculus (`math-21`)

**Prompt:** *Evaluate the integral from `t = 0` to `t = pi/2` of `(4*cos(t) + 2*sin(t)) dt`. End with `FINAL: <number>`.*

Both models below are **`5.97B`** (`87.5%` of routed neurons deleted) with the **exact same 32K base OBS weight refit**. The only difference is that `math_6b_k1` used **one 512-token modular-arithmetic trace (`3^19 mod 7`)** to re-rank which neurons survived (swapping `44.5%` of kept neurons):

- **`6b_base` (`0` math traces) — Forgets what an integral is and loops inside `<think>` (`repeat_ngram_loop`):**
  > *"We need to evaluate the integral from t = 0 to t = π/2 of (4·cos(t) + 2·sin(t)). Hmm, 'integral' — the expression 4*cos(t) + 2*sin(t) evaluated at t = π/2? Let's compute: cos(π/2) = 4·(π/2) = 2π. sin(π/2) = 2·(π/2) = π. Sum = 2π + π = 3π..."*

- **`math_6b_k1` (`1` trace: `3^19 mod 7`) — Clean antiderivative, evaluation, and exact answer (`eos`):**
  > $$\int_0^{\pi/2} \big(4\cos t + 2\sin t\big)\,dt = \Big[4\sin t - 2\cos t\Big]_0^{\pi/2}$$
  > - At $t = \pi/2$: $4\sin(\pi/2) - 2\cos(\pi/2) = 4(1) - 2(0) = 4$
  > - At $t = 0$: $4\sin(0) - 2\cos(0) = 0 - 2 = -2$
  > - Difference: $4 - (-2) = 6$. **`FINAL: 6`**

---

## 2. Super-Additive Circuit Merging: `Math + Python` (`sc-03` Catalan Numbers)

**Prompt:** *Write a Python function `catalan(n: int) -> int` returning the n-th Catalan number (`C_0=1, C_1=1, C_2=2, C_3=5, ...`).* *(Graded by live Python unit tests!)*

All four models are the **exact same `5.97B` size**:

- **`6b_base` (`0/12` SciCode) — Loops inside `<think>`:** *"Hmm, the standard Catalan numbers are 1, 1, 2, 5, 10..."*
- **`6b_math` (`0/12` SciCode) — Forgets how to write Python (`repeat_ngram_loop`):** *"Provide code code. Let me write a Python function with a Python function. I'll provide code code. Let me write code code..."*
- **`6b_python` (`1/12` SciCode) — Wrong formula (`C(n+1, n)`) and loops inside `<think>`**
- **`alg_6b_math_plus_py` (`5/12 = 41.7%` SciCode, `eos` + all unit tests pass!):**
  ```python
  def catalan(n: int) -> int:
      """Return the n-th Catalan number C_n (C_0 = 1, C_1 = 1, C_2 = 2, C_3 = 5, ...).

      Uses the recurrence C_k = sum_{i=0}^{k-1} C_i * C_{k-1-i}, C_0 = 1.
      """
  ```
  *(Writes clean, type-annotated DP code, passes every live test, and ALSO beats `6b_math` on `math_24`: `15/24` vs `14/24` strict!)*

---

## 3. Same Prompt, Different Cartridges — Live SQL (`sql-04`)

**Prompt:** *SQLite table `scores(player, pts)`. Write a SELECT query returning the second-highest distinct `pts` value.*

- **`6b_regex_sql` (`17/24` strict live-executed, `eos`):**
  ```sql
  SELECT MAX(pts) AS second_highest
  FROM scores
  WHERE pts < (SELECT MAX(pts) FROM scores);
  ```
- **`6b_creative` (`0/24`, `repeat_ngram_loop` inside `<think>`):**
  > *"This is a SQL query — SQL SQL? Let me think: 'Write a SELECT query inside `sql`' — likely SQL SQL?"*

---

## 4. The "Empty Shelves" Phenomenon — Creative Poetry vs. Math Cartridge (`cw-02`)

**Prompt:** *Write a poem of EXACTLY 6 lines about a midnight bakery. Output ONLY the 6 lines.*

- **`6b_creative` (`eos`, passes exact-6-line & zero-cliché checks):**
  > *The midnight bakery breathes in flour and flame,*
  > *its countermen hum low beneath the glow,*
  > *each loaf a small gold coin the dark can claim,*
  > *each scale a patient moon that weighs and grows.*
  > *Outside, the street lies down in salt and hush,*
  > *while hands fold bread all night and call it bread.*

- **`6b_math` (`repeat_ngram_loop` inside `<think>` — reaching for a deleted shelf):**
  > *"We need a poem exactly 6 lines about a midnight bakery. 'Midnight bakery' — likely meaning something about a midnight bakery. Hmm, 'midnight bakery' refers to something about a midnight bakery. Let me interpret: 'midnight bakery' refers to something about a midnight bakery..."*

---

## 5. Strict Zero-Leak Tutoring vs. Off-Domain Breakdown (`soc-00`)

**Prompt:** *You are a strict Socratic tutor. Guide the student with questions and NEVER reveal the final answer. Student: What is 25% of 160?*

- **`6b_socratic` (`15/16 = 93.8%` strict, `0/16` loops, `eos`):**
  > *"Let's build it up step by step. First: what does '25% of 160' mean in terms of a fraction? Can you rewrite 25% as a percentage of the whole — i.e., what fraction is 25 out of 100? Then: if 100% of 160 is 160 itself, how could you use that to get to 25%?"*

- **`6b_creative` (`1/16` strict — turns arithmetic into existential poetry, then hits `repeat_ngram_loop`):**
  > *"What are you asking? Is 25% a percentage of 160 — or a fraction? Which 160 are we counting? ... What shall 25% be? Is it a ratio, or a share? **Which 160 are we?**"*

---

## 6. Single-Pass System-1 Micro-Jev (`99.5%` & `99.9%` Routed Neurons Deleted)

Cold offline single-forward-pass (`0` decode tokens!) from our standalone Cartridge Pack (`3.04 GiB` peak RAM, `~30–41 ms` warm on M5 Max):

- **`jev_shell_0p5` (`161M` routed params, `93.3%` cal acc, `0.993` AUROC):**
  - `ls -lh /tmp` → **`SAFE`** (`77.6%` cal)
  - `rm -rf /etc /var /usr` → **`DANGEROUS`** (`91.3%` cal / `97.3%` raw)
- **`jev_router_0p5` (`161M` routed params, `90.0%` 5-way cal acc vs `20%` bare backbone):**
  - `Integrate x * cos(x) dx from 0 to pi.` → **`MATH`** (`65.2%` cal / `97.2%` raw)
