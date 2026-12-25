# X Thread Draft (`1/6`–`6/6`, Modeled on the 1.1M-View Dec 21 Thread)

> **Why a 6-post thread instead of one long X Pro wall of text:** Your Dec 21 thread (`1.1M` views, `14.5K` likes, `11K` bookmarks) worked because Tweet 1 took 4 seconds to read, carried zero links, and opened a clean curiosity loop — then each reply delivered ONE vivid result or realization paired with a visual, instead of burying the results in one big block of prose.

---

### Post 1 (`1/6`) — No media, no links (4-second hook + callback)

Last week I asked if big LLMs are a tiny "reasoning core" wrapped in trivia. I think I got it wrong.

What if a giant model is actually a library of circuits, and you can pull single books straight off the shelf?

We cut 87.5% to 99.5% of the MoE neurons out of Qwen4-35B (zero training, ~20s on a Mac Studio) using just a handful of example traces.

Some even weirder stuff happened (1/6)

---

### Post 2 (`2/6`) — Attach BOTH `chart3_one_trace_and_merging.png` + `transcript1_one_trace_calculus.png` (Unburied headline results)

Give a 5.97B cut (87.5% of routed neurons deleted, zero training) ONE single 512-token math trace (`3^19 mod 7`), and suddenly it solves unseen calculus integrals, geometry, and combinatorics (5/24 -> 16/24 strict, with 3 other single traces all beating base too).

Swap 16 traces on that exact same 5.97B shell and you get totally different books: live SQL/Regex (17/24), Socratic tutoring (15/16), Rust borrow-checking (10/16), Philosophy (12/16). Add Math + Python together and it starts writing working scientific Python neither one could write alone (2/6)

---

### Post 3 (`3/6`) — Attach BOTH `chart2_two_regimes_microjev.png` + `transcript2_microjev_system1.png` (The 99.5%–99.9% contrast)

And not every book in the library is the same thickness.

Multi-step math hits a sharp cliff below 4B. Single-pass "System-1" reflexes don't. Delete 99.5% of routed neurons (~161M routed params, ~37ms) and it still catches dangerous bash commands (93%) and routes intents (90%), and still hits 83% ShellGuard at 99.9% deleted (32M routed), while the bare backbone alone (attention, routing, and shared layers) scores a coin flip (3/6)

---

### Post 4 (`4/6`) — Attach BOTH `chart1_specialist_and_loops.png` + `transcript3_empty_shelves_poem.png` (Vivid concrete failure + backbone insight)

The weirdest clue came from watching them fail. Ask the 6B math specialist to write a 6-line poem about a midnight bakery and it doesn't bluff. It traps itself inside `<think>` repeating "'midnight bakery' likely refers to something about a midnight bakery..." (83% loop rate out-of-domain).

Why? We left the 35B backbone untouched. It keeps reaching onto shelves we emptied instead of saying "I don't know." Editing the backbone is next (4/6)

---

### Post 5 (`5/6`) — No media (The philosophical realization — your Dec 21 Tweet 5 slot)

Still super early and rough (not a drop-in for distillation yet).

But this completely changed how I think about reasoning. I used to assume reasoning was an ambient core humming underneath math and code. Now I think it might be its own separate book on the shelf: the circuit of **what you do when you don't know** (reading docs, double-checking, recovering when stuck).

Pull *that* circuit cleanly, and with enough time and tools, it can stand in for every other book in the library (5/6)

---

### Post 6 (`6/6`) — Links to Article, GitHub, HF + `@willdepue` shoutout

I wrote up the full story, honest caveats, and why I think we need to rethink what a reasoning circuit is in **The Library of Circuits**, and uploaded all 11 cartridges + the 3B & 5.9B prototypes + a playbook for your agent so you can break them and tell me where I'm wrong.

(Huge thank you to `@willdepue` for the M5 Max Mac Studio grant that let me run all of this. Merry Christmas!)

- Full Essay (*The Library of Circuits*): `[LINK TO X ARTICLE]`
- GitHub (`prototypes/` + `CARVE_YOUR_OWN.md`): https://github.com/ParkingSoman/Cale_Experimentation/tree/main/prototypes
- 11 Cartridges (MLX): https://huggingface.co/parkingsoman/Qwen4-35B-A3B-Programmable-Cartridges-MLX
- 5.9B Core (MLX): https://huggingface.co/parkingsoman/Qwen4-35B-A3B-5.9B-Reasoning-Core-MLX
- 3B Core (BF16): https://huggingface.co/parkingsoman/Qwen4-35B-A3B-3B-Reasoning-Core-BF16
