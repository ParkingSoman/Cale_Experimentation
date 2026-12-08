# Neuron Reading Checklist (Verbs, Not Nouns)

Use this checklist before reading, naming, or interpreting any individual neuron. Grounded in `research/clean/curves/map_agents/essay.md`.

## Step 0: Name the Object First
Before running any test, state the exact object and the selection rule in writing:
- **Parent:** Named first by an explicit pre-run rule.
- **Children:** Downstream neurons that read the parent's write most strongly in weights (never substitute co-firing units and call them "children" or "siblings").
- **Co-firing units:** Neurons sharing top inputs — call them "co-firing units", not tree relatives.
- **Live tokens (ViTs):** Verify which tokens downstream layers actually read (e.g., class token vs. patch tokens in the final block) and compare models only on matching live token types.

## Reading Steps (In Order — Do Not Write a Job Word Before Step 5)
1. **Max-centered crops:** Inspect crops centered on the strongest firing position (conv max cell or ViT max `16×16` patch) beside the full image with the patch marked. Never read whole photos alone.
2. **Intersection image first:** View the aligned color mean and edge mean across top crops *before* proposing any words.
3. **Negative pole (blind gate check):** Run the exact same tool on the minimum pre-activation pole, ideally via a separate blind subagent who hasn't seen the positive pole. Treat the negative pole as a **gate** (not a semantic opposite) and check quantitatively whether upstream up-voting feeders are still active on the negative crops.
4. **Activation bands:** Separate top, strong, and weak firings. Define the neuron's job on **top and strong** firings only; weak firings usually carry noise or spillover.
5. **Global upstream feeders:** Check *all* earlier MLP neurons and Attention heads driving the neuron on its top crops — not just the immediately preceding block.
6. **Write two distinct layers:**
   - **The Verb (no object nouns):** Describe the distinction (pattern A vs. pattern B) using shape, texture, color, layout, and scale words.
   - **Examples (nouns allowed separately):** List the upstream object groups only in a separate Examples column.
7. **Account for every strong crop:** Every strong crop should trace back to the main distinction or an upstream branch. An unexplained strong crop is a **microscope/tool gap** — name the gap rather than calling the neuron "messy" or "polysemantic".
8. **Noun-list stop sign:** If your examples read like unrelated objects ("camera + gun + knife"), stop and ask: *"If I couldn't use any object nouns, what visual or structural pattern do these share?"*
9. **Never group by class labels:** Never select or group neurons, inputs, or firings using dataset class labels.
10. **Blind judge verification:** Treat every reading as a hypothesis until a blind subagent judge passes it on held-out crops against a shuffled-words control (both poles tested separately).

## Standard Reading Table
| Neuron | Verb (pattern A vs. pattern B, no nouns) | Positive examples | Negative pole (gate) | Top feeders | Unexplained strong crops |
|---|---|---|---|---|---|
