# The Library of Circuits

After sharing an X post about separating an ultra small "reasoning core" from an LLM (https://x.com/shonuudle/status/2135200646123209096), I found myself really struggling to glean understanding of what I actually created.

At the time, the story in my head felt simple enough. You take a giant 35B open-weight model (`Qwen4-35B-A3B`), you carve away the memorized trivia with zero gradient training, and whatever survives in the middle is a small, fast "reasoning core." And to be fair, we got enough early signal to make that picture feel pretty tempting. Our first two prototypes (a `2.96B` pure-BF16 build and a `5.90B` MLX build, both up on Hugging Face now) dropped trivia leaks to zero (`0/13` on the 3B, `0/6` held-out on the 5.9B) while still solving real multi-step problems and tool-use tasks (`8-9/12` on `V1-V12` and `3/6` on unseen cross-pillar holdout `X1-X6` for the 5.9B).

When you see numbers like that, your brain immediately jumps to a clean binary: there is a reasoning core inside the network, and everything else is just trivia packed around it.

Then I actually tried to push on those geometric ideas, day after day, to get a clean generalist reasoning core. And I hit a wall. Not the fun kind of wall where you tweak one hyperparameter and break through, either, but the frustrating kind where every fix you try forces you to question whether the picture in your head is even right. I won't drag you through every dead end we hit along the way, because the technical post-mortem of our failures isn't the point. The point is that struggling against that wall made me realize I was thinking about the model completely wrong.

A model isn't a reasoning core surrounded by trivia. It is a library of circuits.

## The Library of Circuits

Once you swap out "reasoning core plus trivia" for "a library of circuits," a lot of weird things suddenly start making sense.

Think about what normal distillation does. Distillation tries to approximate the entire library inside a smaller building. You run a teacher model on huge datasets, match its outputs or distributions with gradient descent, and hope the smaller network learns a compressed version of everything the teacher knew.

What we stumbled into is something different (and, to be honest, still pretty crude and not super sophisticated yet). Instead of approximating the whole library, we are trying to walk into the library and pull out one specific book.

That sounds simple until you actually try to do it. Pulling the right book off the shelf is surprisingly hard. If your selection is too loose, you accidentally drag ten unrelated books along with it, and your model blows right back up in size. If your selection is too tight, you end up walking out with a few loose chapters ripped out of the book you actually wanted, and the thing falls apart the moment you ask it a slightly unfamiliar question. You need a Dewey Decimal System. You need a reliable way of knowing which shelves hold the book you care about and where its edges stop.

In our current setup on `Qwen4-35B-A3B`, that crude Dewey Decimal System happens in two completely separate steps, with zero gradient training:

First, you pick which neurons survive using a tiny handful of example traces (anywhere from 1 to 16 traces) showing the capability you want, blended with a light general baseline (`0.35` weight) so the model keeps basic English grammar and chat formatting. The naive way to rank neurons is pure loudness: keep whichever neurons fire hardest on your traces. Inspired by Nick Cammarata's essay *"Neural Networks Are Already Clean"*, we also tested what we call downstream consumer pullback (`G_pull`). Instead of asking how loudly a neuron screams, you ask how much its output actually moves the downstream layers reading from it (later attention heads, router gates, the shared MLP, and the final logits).

One honest caveat before anyone treats pullback like magic: we went back and re-tested it head-to-head. At extreme sparsity (`99.5%` of routed neurons deleted), pullback beat loudness decisively (`71.7%` vs `53.3%` raw accuracy, with half the calibration error), and it beat loudness on `6B` Rust (`10/16` vs `7/16` strict). On 16-trace `6B` math, though, even after computing an exact math-matched pullback metric, plain activation loudness (`19/24`) still beat math pullback (`15/24`) and local L2 (`10/24`). We do not have the final Dewey Decimal System yet. Even knowing *where* downstream geometry matters most versus where raw activation loudness still wins is something we are actively figuring out.

Second, once `87.5%` of routed neurons in each layer are deleted, we run a fast closed-form linear-algebra rebalance (Coupled OBS, taking ~16 to 22 seconds across all 40 layers) using `32,768` tokens from the exact same general base vault. Zero specialist tokens ever enter this step. Every `5.97B` model we carved gets the exact same parameter count, the exact same untouched 40-layer backbone (attention, routing, and shared layers), and the exact same 32K base refit. The only thing which changes between them is which book we indexed on Step 1.

## Pulling Books Off the Shelf

A huge thank you to `@willdepue` for the grant which got me an Apple M5 Max Mac Studio (Merry Christmas!). Having that sitting on my desk meant we could actually test this library picture instead of just theorizing about it. Over two back-to-back sessions we carved 81 zero-gradient models out of the same `35B` parent across different sizes and domains (91 if you count the 10 controlled `10B` Python runs right before it).

Before trusting any of it, we audited the whole batch pretty ruthlessly. We verified zero n-gram overlap between every donor trace and every held-out evaluation prompt (`0` collisions across 18 donor banks / 468 docs vs 500 eval items). We enforced strict completion grading (`eos` plus a closed `</think>` block, throwing out anything that looped even if it stumbled onto the right answer inside its thoughts), and we threw out an early chess classifier because its prompts turned out to have English commentary hints baked in.

What survived that audit is the best evidence I have seen that these circuits really are sitting on separate shelves.

Start with the `5.97B` specialists. Same size, same untouched backbone, same 32K general weight rebalance. Swap only the 16 traces used to choose which neurons survive, and you walk away with completely different models:

- Give it Regex/SQL traces (`6b_regex_sql`) and it passes `17/24` (`70.8%`) live-executed Python regex and SQLite queries, while the math, creative writing, and Socratic builds all score `0/24`.
- Give it Socratic tutoring traces (`6b_socratic`) and it hits `15/16` (`93.8%`, zero loops) on strict zero-leak tutoring, while the math, SQL, and Python builds all collapse to `0/16`.
- Give it philosophy traces (`6b_philosophy`) and it hits `12/16` (`75.0%`, zero loops), actually matching the `35B` parent's `11/16` strict completions.
- Give it Rust borrow-checker traces (`6b_rust_borrow`) and it hits `10/16` strict (`14/16` raw) where base, math, and creative all score `0/16`.
- Give it constrained creative writing (`6b_creative`) and it jumps 5x over the base cut (`5/16` vs `1/16`) on things like lipograms and exact line-count poems.

*(Insert `chart1_specialist_and_loops.png` + `transcript3_empty_shelves_poem.png` here)*

The result which actually made me stop and double-check everything for a second time was what happened when we dropped all the way down to a single trace.

With zero math traces, `6b_base` gets `5/24` (`20.8%`) on unseen math. Ask it to integrate `(4*cos(t) + 2*sin(t))` from `0` to `pi/2`, and it literally forgets what an integral is (`cos(pi/2) = 4*(pi/2) = 2pi`) and loops. Then we gave Step 1 **one single 512-token trace**, literally `3^19 mod 7` (`math_6b_k1`, keeping the exact same `5.97B` shell and 32K base refit). Unseen math jumped from `5/24` to `16/24` (`66.7%`) strict clean completions (`20/24` raw). Suddenly it was solving unseen calculus integrals, derivatives, circle equations, binomial expansions, and Euler's totient.

My immediate assumption was that `3^19 mod 7` had just gotten absurdly lucky. So we tested three completely different single traces from other corners of math (around 465 to 512 tokens each): a combinatorics trace (`7/24`), a calculus trace (`8/24`), and a linear algebra trace (`10/24`). Every single one beat `6b_base` (`5/24`), and scaling up from `1` to `16` to `64` traces smoothly removed the variance (`16 -> 17 -> 19/24`) and cut loops in half (`8 -> 4`). We saw the same thing independently on `10B` Python (`HumanEval+`), where one 512-token trace about transposing a ragged spreadsheet jumped executable Python from `10/21` to `15/21` and recovered `55.9%` of the newly selected neurons from 16 completely different Python traces.

If you were training a skill from scratch, 512 tokens of modular arithmetic has no business teaching a model calculus. If a math circuit is already sitting intact on a shelf inside the parent model, and 512 tokens is just enough of a call number to locate the shelf, it makes total sense.

You can even put two books on the desk at once. When we added the Math and Python score maps together before cutting at the exact same `5.97B` budget (`alg_6b_math_plus_py`), live-executed scientific coding (`scicode_12`: Catalan DP, Euler's totient, matrix modular power) jumped from `0/12` (Math alone) and `1/12` (Python alone) to `5/12` (`41.7%`), while *also* beating the standalone Math build on `math_24` (`15/24` vs `14/24`).

*(Insert `chart3_one_trace_and_merging.png` + `transcript1_one_trace_calculus.png` here)*

And not every book in the library is the same thickness. When you keep shrinking the neuron budget, two totally different regimes show up. Multi-step generative math needs shelf space; it degrades gracefully from `35B` (`23/24`) to `10B` (`21/24`) to `6B` (`14-19/24`) to `4B` (`8/24`), and then falls straight off a cliff at `3B` (`0/24`).

Single-pass "System-1" decisions do not behave like that at all. Drop prose generation completely and take one single forward pass (about 30 to 41 ms on M5 Max) to read a typed decision logit, and circuits survive `99.5%` or even `99.9%` routed neuron deletion (`161M` or `32M` routed parameters sitting on top of the untouched `1.94B` backbone). The critical sanity check: the bare `1.94B` backbone with `0%` routed neurons, and a `0.5%` random-neuron cut, both score an exact coin flip (`50%` binary, `20%` 5-way) across every task. Yet keeping just the right `0.5%` routed cartridge (plus a zero-gradient mean logit bias measured strictly on the 20 donor prompts) gets `93.3%` (`0.993` AUROC) on raw bash safety (`ShellGuard`), `90.0%` on a 5-way intent router, and `78.3%` on legal contract risk (`86.7%` at `1%`). Even at `99.9%` deleted (`32M` routed params, `140 MB` on disk), `ShellGuard` still hits `83.3%` (`0.917` AUROC). Meanwhile, subtle Python bug detection (`0.46` AUC) and 5-point logical entailment (`31.7%`) completely fail at `0.5%`, which honestly makes the picture even cleaner: gut-reaction pamphlets fit in a tiny corner of the library, while multi-step verification needs room to think.

*(Insert `chart2_two_regimes_microjev.png` + `transcript2_microjev_system1.png` here)*

## Reaching Onto Empty Shelves

Something strange showed up when we started reading the cross-domain transcripts.

If you ask the `6B` math specialist (`6b_math`) to write a six-line poem about a midnight bakery, it does not write a bad, cheesy poem. It gets trapped inside `<think>`:

> *"We need a poem exactly 6 lines about a midnight bakery. 'Midnight bakery' — likely meaning something about a midnight bakery. Hmm, 'midnight bakery' refers to something about a midnight bakery..."*

Across all 744 cross-domain runs in our 6B matrix, in-domain prompts looped only `18.0%` of the time (`0%` on Philosophy and Socratic) and closed `</think>` `85.2%` of the time. Out-of-domain prompts looped `83.3%` of the time (`513/616`), and `91.4%` of all loops stayed trapped inside `<think>` without ever printing an answer.

Why does it do that instead of bluffing? Because we left the `35B` backbone (attention, hyper-connections, and router) completely untouched. We treated it like fine china. That backbone still expects the entire library to be standing around it. When a prompt asks for a poem, the router reaches onto the poetry shelf, finds nothing there, gets near-zero signal back, and just keeps reaching back onto the empty shelf over and over instead of stopping and saying *"I don't know how to do this."*

So on the engineering side, the next wall is pretty clear: we have to start editing the backbone itself, so a carved model actually knows when a shelf is empty and can cleanly abstain or reach for a tool.

## What Reasoning Might Actually Be

All of that brings me back to where I started. If a model is a library of circuits, why do I still care most about the reasoning circuit?

Because reasoning is the one circuit in the library which, theoretically, with enough time and tools, can do the job of any other circuit. If it doesn't know a piece of math, it can look it up. If it doesn't know a Python library, it can read the documentation. If it tries something and fails, it can recover. Extracting SQL or shell-safety cartridges is genuinely neat, sure, but if you figure out how to pull *that* circuit cleanly out of the library, you might have the world in the palm of your hand.

And this is where I think my original assumption broke down.

The whole time we were hunting for a "reasoning core," I was operating under an implicit theory: behind all of the mathematics, and behind all of the coding, there is one general reasoning circuit always quietly humming in the background, like a smaller version of a smarter model that is always switched on. So if we just take math traces and coding traces and intersect them carefully enough, we should be left holding that core.

Wait. What if that's just not how it works?

Think about what a large model is actually doing when you ask it to compute `1 + 1`, or write a standard Python function, or solve a familiar algebra template. It already *knows* those things. It is retrieving and executing a cached skill. Why would the "figure things out from scratch" muscle even be firing in the back of its mind when it already knows the answer?

What if reasoning is not an ambient core running underneath math and code at all, but a completely separate circuit on its own shelf: **the circuit of what you do when you don't know?**

Think about what happens when a model (or a person) stumbles onto information it does not have. How does it interact with what is in front of it? How does it read documentation, test a guess against reality, double-check its own work, notice that it made a mistake, and grind its way through an unfamiliar problem? That is a very specific operating mode. It is probably *not* being heavily exercised when a model cruises through routine math or routine code, which would explain why we kept struggling to isolate it from standard reasoning benchmarks.

If that hypothesis is right, then reasoning isn't special because it's always running underneath everything else in the parent model. It might be a particular circuit that isn't even active most of the time in the parent. What makes it unique is what happens *after* you extract it (and teach the backbone to hand control to it whenever a shelf is empty): it is the one circuit where, if you force it to be active all the time, it can work all the time.

I'm genuinely not sure if this framing is completely right yet. Maybe "what you do when you don't know" is itself three or four tangled circuits rather than one clean book. Maybe editing the backbone is half of that circuit by itself. That is the level I actually want to argue about, because if the mental model changes, the whole way we design our traces and experiments changes with it.

## Where This Goes

Even half-finished, picturing a model as a library of circuits shifts a few things that are worth thinking through right now:

On **distillation**, if 1 to 16 traces can pull a working `87.5%`-pruned specialist or a `99.5%`-pruned System-1 classifier out of open weights in 20 seconds with zero gradients, it raises an obvious question about how much work we are wasting by always re-approximating teachers from scratch when we already have the weights sitting right in front of us. (To be clear, this isn't a production drop-in for conventional distillation yet, especially with the backbone still unedited, so take it as a direction rather than a finished replacement.)

On **interpretability**, carving live, runnable sub-circuits lets you inspect the layout of the library directly. Even our first overlap map showed that `6b_creative` is the most orthogonal circuit we pulled (`18-21%` Jaccard overlap with Python, Math, and Rust), while Rust, RedTeam, and SQL cluster tightly together (`48-50%`). You don't just hypothesize that circuits are modular; you pull them off the shelf, run them alone, and see what happens when you add two together.

On **participation**, one person on consumer Apple Silicon carved 81 verifiable models in a single night. Once the backbone editing piece is solved, individuals and tiny teams don't need a cluster to stamp out local specialists or 30 ms safety and routing filters for their own workflows.

And on the **reasoning circuit** itself, that is the real project from here. If you think my "what you do when you don't know" framing is wrong, or you have a better idea for what traces would actually index that book, tell me where I'm off.

Everything from both phases of this work is packaged openly so you can download the models, break them, fact-check every number, or try carving your own circuits with your coding agent:

- **GitHub `prototypes/` Hub (frozen recipes, mask SHA256 hashes, reproduction scripts):** https://github.com/ParkingSoman/Cale_Experimentation/tree/main/prototypes
- **Carve Your Own Playbook (for humans and coding agents):** https://github.com/ParkingSoman/Cale_Experimentation/blob/main/prototypes/CARVE_YOUR_OWN.md
- **11 Programmable Cartridges Pack (MLX, 1 shared backbone, swap any 6B specialist or 140-400 MB System-1 classifier):** https://huggingface.co/parkingsoman/Qwen4-35B-A3B-Programmable-Cartridges-MLX
- **5.9B Reasoning Core Prototype (MLX):** https://huggingface.co/parkingsoman/Qwen4-35B-A3B-5.9B-Reasoning-Core-MLX
- **2.96B Reasoning Core Prototype (Pure BF16, zero PLE):** https://huggingface.co/parkingsoman/Qwen4-35B-A3B-3B-Reasoning-Core-BF16
