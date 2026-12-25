"""Calibration inputs are independent of all test cases and grading."""

import json
import numpy as np

TOPICS = [
    "rainbows",
    "induction stoves",
    "mechanical clocks",
    "tides",
    "bat navigation",
    "insulated bottles",
    "wind turbines",
    "reed instruments",
    "autumn foliage",
    "volcanic islands",
    "ceramic glazing",
    "bicycle brakes",
    "camera apertures",
    "stereoscopic vision",
    "ocean currents",
    "composting",
    "wool insulation",
    "rail expansion joints",
    "glacial valleys",
    "honeycomb structures",
    "the water cycle",
    "fiber optic cables",
    "cave formations",
    "migrating birds",
]
JOBS = [
    "transpose a ragged spreadsheet padding missing cells with None",
    "combine adjacent calendar reservations with half-open endpoints",
    "detect cycles in a mapping of aliases and report the cyclic keys only",
    "convert nested maps into escaped dotted paths preserving empty maps",
    "build a frequency-ordered concordance with offsets for a short essay",
    "group log events into sessions when the inactivity interval exceeds 30 minutes",
    "implement an in-memory cache with a maximum weight and least recently used eviction",
    "identify the first repeated station in a route excluding adjacent duplicate scans",
    "rotate a rectangular pixel matrix clockwise in quarter turns",
    "parse a duration like 4h15m into seconds while rejecting repeated units",
    "allocate whole coupons proportionally using largest remainders",
    "produce a stable interleaving of two timestamped event feeds",
    "implement undo and redo for a simple line editor",
    "deduplicate a stream within a sliding time horizon",
    "compute the outline length of a connected patch on a square lattice",
    "emit one valid task order from a dependency mapping and report cycles",
    "fold a flat list of directory entries into a nested tree",
    "tokenize quoted command arguments without splitting escaped spaces",
    "build a sparse vector dot product from pairs of coordinates and weights",
    "convert a depth-first outline to indented bullet points",
    "implement a stable priority queue with cancellations",
    "expand a compact nested repetition notation like 2[xy3[z]]",
    "find the longest consecutive dry period in a weather stream",
    "split a purchase into instalments of integer cents without losing money",
]
CLAIMS = [
    "Every connected undirected graph has a path visiting each vertex once",
    "Averaging per-store customer ratings always gives the customer-wide mean",
    "Taking the highest-value object first always maximizes the value packed under a weight limit",
    "Choosing the longest available activity first maximizes coverage by compatible activities",
    "Every finite partial order has a unique minimal element",
    "Deleting one edge from any graph with a cycle leaves it connected",
    "If two matrices have the same trace they have the same eigenvalues",
    "If a sequence has positive mean then most terms are positive",
    "If each pair of three planar disks intersects, all three share a point",
    "Every shortest route in a weighted network uses the fewest edges",
    "A median of group medians is a median of the pooled observations",
    "A continuous function on an open bounded interval has a maximum",
    "A positive association in pooled observations must persist within every group",
    "If every row has positive sum then every column has positive sum",
    "A relation that is symmetric and transitive must be reflexive",
    "If two random variables have zero covariance they are independent",
    "Every tree with an even number of vertices has a perfect matching",
    "Sorting by shortest processing time always minimizes maximum lateness",
    "An injective continuous map from an open interval has closed image",
    "Two events each more likely than half must be positively correlated",
    "Every finite game has a pure strategy equilibrium",
    "An infinite intersection of nested nonempty open intervals is nonempty",
    "A polygon with equal side lengths must have equal interior angles",
    "A graph having a vertex adjacent to every other vertex has a spanning cycle",
]

REPLICATION = [
    "Check whether a vector of byte lengths can be packed into fixed pages without splitting records",
    "Implement a small symbolic evaluator for nested addition and subtraction expressions",
    "Calculate seats left in an auditorium after processing bookings and cancellations",
    "Translate a stream of colored pixels into a plain text image",
    "Sanitize a markdown table by escaping unescaped vertical bars",
    "Track which discounts may be combined according to disallowed pairings",
    "Convert a triangular distance matrix to a symmetric square one",
    "Evaluate a bowling scorecard including spare and strike bonuses",
    "Find minimum transfers between transit stops given bus lines",
    "Write a simulator of a three-stage queue with differing processing times",
    "Compute latitude and longitude bounding boxes for trails away from the date line",
    "Convert a dotted version label into an ordering key supporting preview suffixes",
    "Compute column widths for a plain text ledger of transactions",
    "Validate that inventory adjustments never leave a bin over capacity or below zero",
    "Schedule spaced repetitions for mistakes in a flashcard deck",
    "Compute an itemized invoice with tax and whole-cent rounding",
    "Find a route through a maze with one removable wall",
    "Return the least expensive set of postage stamps for a target amount",
    "Measure waiting times in a round-robin scheduler",
    "Interpolate missing dates in a daily price feed",
    "Validate the ordering of events in a package delivery history",
    "Find the deepest leaf of a labeled tree and return its path",
    "Transform a CSV file into a grouping by city",
    "Format a prose paragraph to fixed line widths without breaking words",
]


def prompts(name):
    if name == "replica":
        return [
            dict(
                id=f"replica-{i}",
                prompt=f"{job}. Write working Python and explain the solution with a worked example, a difficult edge case and a validation test. Use approximately 320 words.",
            )
            for i, job in enumerate(REPLICATION)
        ]

    rows = []
    for i in range(24):
        people = ["Cora", "Emil", "Niko", "Priya", "Omar", "Tess", "Iris"]
        import random

        random.Random(873 + i).shuffle(people)
        a, b, c, d, e, f, g = people
        puzzles = [
            f"A custodian says {a} or {b} attended but not both. If {a} attended then so did {c}. If {b} attended then neither {c} nor {d} attended. At least one of {c} and {d} attended. {e} attended exactly when {b} stayed away. Which facts are forced, and which are undecidable?",
            f"{a}, {b}, {c}, and {d} hold different numbers 1 to 4. {b} holds twice as much as {a}, and {c} has more than {d}. {a} and {d} have an odd total. Enumerate possible allocations and explain how a single extra clue can resolve any ambiguity.",
            f"Exactly one of three crates holds a vase. Crate {a} says it is in {b}. Crate {b} says it is not in {c}. Crate {c} says it is not in {b}. Exactly one label tells the truth. Work out where the vase is and justify the result.",
            f"Two teams must split {a}, {b}, {c}, {d}, {e} and {f} equally. {a} is with {b}. {c} must be apart from {a}. {d} cannot work with {e} or {f}. Find every valid partition and prove completeness.",
            f"A tram visits {a}, {b}, {c}, {d} and {e} once each. {c} is not adjacent to {e}. {b} directly follows {a}, and {d} is before both {a} and {e}. {c} must occur after {a}. Which stops may come last and why?",
            None,
        ]
        q = {
            "control": f"Explain how {TOPICS[i]} work to a general reader. Describe three key aspects and one everyday illustration.",
            "python": f"Develop a Python utility to {JOBS[i]}. Give its implementation, explain your design, and include examples covering boundary cases.",
            "falsification": f"Assess this assertion: {CLAIMS[i]}. Construct a concrete refutation and verify it step by step. Explain how one might repair the assertion.",
            "deduction": puzzles[i % 6]
            or f"Seven performers are assigned distinct consecutive slots in a {TOPICS[i]} exhibit. {c} performs immediately before {d}. {a} is earlier than {b}. {g} closes the show. {f} comes after {e} but before {g}. {b} is immediately before {c}. Exactly one performer separates {d} and {f}, in that order. Derive all possible running orders, showing which placements are forced and why.",
        }[name]
        rows.append(
            dict(
                id=f"{name}-{i}",
                prompt=q
                + " Aim for a clear, self-contained explanation of roughly 320 words.",
            )
        )
    return rows


def select(rows):
    selected = [
        r
        for r in rows
        if r["stop_reason"] == "eos"
        and "</think>" in r["text"]
        and r["text"].split("</think>")[-1].split("<|im_end|>")[0].strip()
    ][:16]
    assert len(selected) == 16, (len(selected), "need more complete traces")
    return selected


def extract(e, name, out):
    from .capture import capture

    def bank(skill):
        return select(json.loads((out / f"donor_{skill}.json").read_text()))

    k = {"py1": 1, "py4": 4, "py8": 8}.get(name, 16)
    if k < 16:
        rows = bank("python")[:k]
    elif name == "mixed":
        rows = bank("python")[:6] + bank("deduction")[:5] + bank("falsification")[:5]
    else:
        rows = bank(name)
    seqs = [r["prompt_ids"] + r["gen_ids"] for r in rows]
    sizes = np.array([len(r["gen_ids"]) for r in rows])
    budget = k * 512
    assert sizes.sum() >= budget
    # Keep every teacher prefix intact. Sample across each entire response.
    counts = np.minimum(512, sizes)
    while counts.sum() < budget:
        available = np.flatnonzero(counts < sizes)
        left = budget - counts.sum()
        counts[available[:left]] = np.minimum(
            sizes[available[:left]],
            counts[available[:left]] + max(1, left // len(available)),
        )
    masks = []
    for r, seq, n in zip(rows, seqs, counts):
        vm = np.zeros(len(seq), bool)
        vm[np.linspace(len(r["prompt_ids"]), len(seq) - 1, n, dtype=int)] = True
        masks.append(vm)
    assert sum(m.sum() for m in masks) == budget
    meta = dict(
        ids=[r["id"] for r in rows], counts=counts.tolist(), lengths=sizes.tolist()
    )
    print(meta, flush=True)
    dest = out / ("scores_" + name)
    dest.mkdir(exist_ok=True)
    order = np.argsort(sizes)
    capture(e, [seqs[i] for i in order], [masks[i] for i in order], dest, meta)
