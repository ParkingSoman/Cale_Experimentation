# Trace selection study

How much control do a few demonstrations give us over a smaller model? This study rebuilds the same 10B core with five different demonstration collections. Each one gets 16 completed teacher responses and 8,192 sampled response positions. They influence which channels survive. The solver uses the same 32,768 original calibration positions for every rebuild.

The main screen tests working Python functions, rule following and finding counterexamples. Half the questions change presentation. A second, harder screen measures ordering and finding inputs that break assertions. It was added after seeing the baseline scores. The original tool and abstention tasks remain regression checks.

Open the [side-by-side viewer](../../out/neuron_tree/nt_fast/hyperlab/trace_study_v1/compare.html) to compare replies by task. Read the [results](RESULTS.md) for the conclusions and limitations. The [run instructions](AGENTS.md) explain how to reproduce the comparisons, access model replies and verify the extracted channel masks. The packed checkpoint files require HyperLab’s shared backbone and tokenizer. Their disk sizes measure the saved expert weights.

A good score on a programming exercise tells us the function passed tests. It cannot establish which neurons were individually necessary.
