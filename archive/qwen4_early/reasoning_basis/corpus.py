"""Finite worlds. A withheld premise always has two witnesses with different answers."""

from lab import OUT, HERE, sha, save
from verify import solve
from dataclasses import dataclass
from random import Random
from collections import Counter
import itertools
import json

FACULTIES = (
    "deduction",
    "induction",
    "abduction",
    "analogy",
    "causal",
    "revision",
    "epistemic",
    "planning",
    "decision",
    "synthesis",
)
VARIANTS = ("paraphrase", "rename", "change", "retrieve", "distractor", "missing")
FAMILIES = (
    "implication",
    "interval",
    "order",
    "affine",
    "cycles",
    "mirror",
    "fault",
    "trace",
    "source",
    "rotation",
    "kinship",
    "scale",
    "clamp",
    "confounder",
    "relay",
    "override",
    "exception",
    "retract",
    "visibility",
    "message",
    "distinguish",
    "deadline",
    "resource",
    "route",
    "expectation",
    "worst_case",
    "regret",
    "tile",
    "palette",
    "program",
)
DOMAINS = ("station", "workshop", "island")


@dataclass(frozen=True)
class Rule:
    context: str
    fact: tuple
    ask: str
    values: tuple
    operation: str
    intermediate: tuple


def rule(f, a, b, c, n):
    """Each branch states the admissible hypothesis class or a unique design constraint."""
    p, q, r = n
    lo, hi = a - 1, a + 1

    def R(context, facts, question, answers, op, mid):
        return Rule(
            context, tuple(facts), question, tuple(map(str, answers)), op, tuple(mid)
        )

    yn = ("no", "yes")
    if f == "implication":
        return R(
            f"Every {p} is a {q}. Every {q} qualifies. Nothing outside {q} qualifies.",
            (f"The badge is outside {q}.", f"The badge is a {p}."),
            "Does the badge qualify?",
            yn,
            "apply implications",
            ("outside", q),
        )
    if f == "interval":
        return R(
            f"The lock opens exactly for values from {a} through {a + b} inclusive.",
            (f"The reading is {lo}.", f"The reading is {hi}."),
            "Does the lock open?",
            yn,
            "compare endpoints",
            (lo, hi),
        )
    if f == "order":
        return R(
            f"{p} stands left of {q}. No ties.",
            (f"{r} is left of {p}.", f"{q} is left of {r}."),
            f"Is {p} left of {r}?",
            yn,
            "transitive order",
            ([r, p, q], [p, q, r]),
        )
    if f == "affine":
        return R(
            f"A linear rule sends 0 to {a} and 1 to {a + b}.",
            (f"The input is {c}.", f"The input is {c + 1}."),
            "What is the output?",
            (a + b * c, a + b * (c + 1)),
            "infer slope",
            (c, c + 1),
        )
    if f == "cycles":
        return R(
            f"A repeating signal has minimal period three. It starts {p} {q} {r} {p} {q} {r}.",
            (f"Read position {3 * a + 1}.", f"Read position {3 * a + 2}."),
            "Which symbol is there, counting from one?",
            (p, q),
            "infer phase",
            (1, 2),
        )
    if f == "mirror":
        return R(
            "A machine either reverses each word or moves its last letter to the front. ABC becomes CBA.",
            (f"Input is J{a}K.", f"Input is K{a}J."),
            "What is printed?",
            (f"K{str(a)[::-1]}J", f"J{str(a)[::-1]}K"),
            "infer reversal",
            (f"J{a}K", f"K{a}J"),
        )
    if f == "fault":
        return R(
            f"Exactly one sensor failed. Both {p} and {q} cause a red alarm. Only {q} can also trigger a beep. It always does. The alarm is red.",
            ("There is no beep.", "There is a beep."),
            "Which sensor failed?",
            (p, q),
            "eliminate causes",
            (False, True),
        )
    if f == "trace":
        return R(
            f"One instruction ran on {a}. ADD increases it by {b}, SUB decreases it by {b}.",
            (f"Result is {a - b}.", f"Result is {a + b}."),
            "Which instruction explains the trace?",
            ("SUB", "ADD"),
            "invert transformation",
            (-b, b),
        )
    if f == "source":
        return R(
            f"Exactly one source emitted {a + b} units before filtering. {p} always loses {b} units, {q} loses none.",
            (f"{a} arrived.", f"{a + b} arrived."),
            "Name the source.",
            (p, q),
            "match observation",
            (b, 0),
        )
    if f == "rotation":
        turns = a % 7 + 1
        compass = (
            "north",
            "northeast",
            "east",
            "southeast",
            "south",
            "southwest",
            "west",
            "northwest",
        )
        starts = (a // 7 % 8, (a // 7 + c % 7 + 1) % 8)
        return R(
            f"An eight-point compass transformation applies a fixed rotation. North maps to {compass[turns]}.",
            [f"Start from {compass[t]}." for t in starts],
            "What direction results?",
            [compass[(t + turns) % 8] for t in starts],
            "transfer rotation",
            starts,
        )
    if f == "kinship":
        return R(
            f"In a hierarchy, parent maps to manager, child maps to direct report. {p} is compared with {q}.",
            (f"{p} is the child of {q}.", f"{p} is the parent of {q}."),
            "Who corresponds to the manager?",
            (q, p),
            "map relation roles",
            ("child", "parent"),
        )
    if f == "scale":
        return R(
            f"A map uses uniform scaling. {b} squares represent {a * b} meters.",
            (f"The bridge spans {c} squares.", f"The bridge spans {c + 1} squares."),
            "How many meters does it represent?",
            (a * c, a * (c + 1)),
            "transfer ratio",
            (c, c + 1),
        )
    if f == "clamp":
        return R(
            f"{p} normally copies {q}. {r} always inverts {p}. {q} is on.",
            (f"Force {p} on.", f"Force {p} off."),
            f"Is {r} on?",
            yn,
            "replace structural equation",
            ("on", "off"),
        )
    if f == "confounder":
        return R(
            f"{p} and {q} each copy the weather bit. Neither causes the other. Set {p} artificially to one.",
            ("Weather bit is zero.", "Weather bit is one."),
            f"Is {q} one?",
            yn,
            "separate common cause",
            (0, 1),
        )
    if f == "relay":
        return R(
            f"Two parallel paths power {p}. Either working path suffices. Both start working. Cut the first.",
            ("Also cut the second.", "Keep the second intact."),
            f"Does {p} have power?",
            yn,
            "test redundant causes",
            (0, 1),
        )
    if f == "override":
        return R(
            f"Only the most recent signed entry counts. The signed entry at noon says {p}.",
            (f"A later unsigned entry says {q}.", f"A later signed entry says {q}."),
            "Which value now counts?",
            (p, q),
            "prioritize signed evidence",
            ("unsigned", "signed"),
        )
    if f == "exception":
        return R(
            f"Normally {p} ships go east. Damaged {p} ships instead go west. This ship is a {p}.",
            ("It is undamaged.", "It is damaged."),
            "Where does it go?",
            ("east", "west"),
            "apply exception",
            (False, True),
        )
    if f == "retract":
        return R(
            f"{p} is selected unless a valid objection exists. One objection was filed.",
            ("It remains valid.", "It was withdrawn."),
            f"Is {p} selected?",
            yn,
            "withdraw premise",
            (True, False),
        )
    if f == "visibility":
        return R(
            f"{p} sees a token in box {a}. It moves to box {a + b}. Observers assume no hidden moves.",
            (f"{p} missed the move.", f"{p} saw the move."),
            f"Which box does {p} believe holds it?",
            (a, a + b),
            "track belief",
            (False, True),
        )
    if f == "message":
        return R(
            f"{p} privately learns a random password. {q} cannot guess it and has no other source.",
            (f"{p} tells only {r}.", f"{p} tells {q}."),
            f"Does {q} know it?",
            yn,
            "track knowledge recipient",
            (r, q),
        )
    if f == "distinguish":
        return R(
            f"A hidden card is either {a} or {a + 1}. {p} knows just these options.",
            (f"{p} learns it is positive.", f"{p} learns its parity."),
            f"Can {p} determine its exact value?",
            yn,
            "count possible worlds",
            (2, 1),
        )
    if f == "deadline":
        return R(
            f"Jobs of {a} and {b} minutes run in parallel. Then a final job takes {c} minutes.",
            (f"Deadline is {a + c - 1} minutes.", f"Deadline is {a + c + 1} minutes."),
            "Can all jobs finish on time?",
            yn,
            "critical path",
            (-1, 1),
        )
    if f == "resource":
        return R(
            f"A build consumes {b} bolts and then {a} more. No resupply.",
            (f"Stock is {a + b - 1}.", f"Stock is {a + b + 1}."),
            "Is the build feasible?",
            yn,
            "accumulate requirements",
            (-1, 1),
        )
    if f == "route":
        return R(
            f"Route {p} takes {a} minutes plus a delay. Route {q} takes {a + b} minutes.",
            (f"Delay is {b - 1} minutes.", f"Delay is {b + 1} minutes."),
            "Which route is faster?",
            (p, q),
            "minimize duration",
            (a + b - 1, a + b + 1),
        )
    if f == "expectation":
        return R(
            f"Option {p} pays either 0 or {2 * a}, equally likely. Option {q} pays a fixed sum.",
            (f"That sum is {lo}.", f"That sum is {hi}."),
            "Which option maximizes expected payout?",
            (p, q),
            "compare expectation",
            (lo, hi),
        )
    if f == "worst_case":
        return R(
            f"Option {p} pays {a} or {a + b}. Option {q} pays {2 * a} or a fallback.",
            (f"Fallback is {lo}.", f"Fallback is {hi}."),
            "Which maximizes the guaranteed payout?",
            (p, q),
            "maximin",
            (lo, hi),
        )
    if f == "regret":
        return R(
            f"Two states. {p} pays {a} in state one and zero otherwise. {q} pays zero in state one.",
            (f"{q} pays {lo} in state two.", f"{q} pays {hi} in state two."),
            "Which minimizes maximum regret?",
            (p, q),
            "minimax regret",
            (lo, hi),
        )
    if f == "tile":
        return R(
            f"Build a mirror-symmetric three-tile row with exactly one {q} and two identical outer tiles.",
            (f"The first tile is {p}.", f"The first tile is {r}."),
            "Write the three tile names separated by spaces.",
            (f"{p} {q} {p}", f"{r} {q} {r}"),
            "construct palindrome",
            (p, r),
        )
    if f == "palette":
        return R(
            f"Use {p}, {q}, {r} once each in a row. The center is {q}.",
            (f"{p} must precede {r}.", f"{r} must precede {p}."),
            "Give the design in order separated by spaces.",
            (f"{p} {q} {r}", f"{r} {q} {p}"),
            "construct permutation",
            (p, r),
        )
    if f == "program":
        return R(
            f"Construct a two-step program using INC (+1) and DOUBLE (times two) exactly once. Start at {a}.",
            (f"Target is {2 * a + 1}.", f"Target is {2 * a + 2}."),
            "Give the instructions separated by a space.",
            ("DOUBLE INC", "INC DOUBLE"),
            "synthesize instructions",
            (a * 2, a + 1),
        )
    raise KeyError(f)


def certify(vals):
    # Exhaust both admissible completions. Prove the target is determined iff the bit is known.
    import z3

    x = z3.Bool("premise")
    answer = z3.If(x, z3.StringVal(vals[1]), z3.StringVal(vals[0]))
    s = z3.Solver()
    for i in (0, 1):
        if s.check(x == bool(i), answer != z3.StringVal(vals[i])) != z3.unsat:
            raise ValueError("incorrect")
        if s.check(answer == z3.StringVal(vals[i])) != z3.sat:
            raise ValueError("missing witness")
    if vals[0].casefold() == vals[1].casefold():
        raise ValueError("ambiguous")


def make(j, k, seed=173):
    f = FAMILIES[j]
    split = "confirmation" if j % 3 == 2 else "discovery" if k < 48 else "development"
    sid = ("discovery", "development", "confirmation").index(split)
    rng = Random(f"{seed}/{j}/{k}")
    uid = f"{f}-{k:02d}"
    # Disjoint names and independent numeric draws. No index encodes the answer.
    pool = [
        "".join(w)
        for w in itertools.product(
            "BDFGJKMNRSTVZ", "aeiou", ("l", "m", "n")[sid], "aeiou"
        )
    ]
    Random(f"{seed}/{j}/order").shuffle(pool)
    names = pool[k * 5 : k * 5 + 5] + [pool[(k * 5 + 5) % len(pool)]]
    # Numeric rules have distinct parameters even if names and wrapper text are stripped.
    a = Random(f"{seed}/{j}/parameters").sample(range(12, 96), 64)[k]
    b, c = rng.randrange(2, 11), rng.randrange(2, 9)
    if f == "rotation":
        c = 2 + (a // 56)

    actual = rng.getrandbits(1)
    s = rule(f, a, b, c, names[:3])
    other = rule(f, a, b, c, names[3:])
    for instance, ns in [(s, names[:3]), (other, names[3:])]:
        if instance.values != tuple(solve(f, a, b, c, ns, i) for i in (0, 1)):
            raise ValueError(f"bad world {uid}")
    certify(s.values)

    # Explicit evidence field is the interchange anchor, before the request for an answer.
    def render(s, i, mode):
        fact = s.fact[i] if mode != "missing" else "[withheld]"
        ctx = s.context
        if mode == "retrieve":
            ctx = "The verified answer on the card is " + s.values[i] + "."
            fact = "Read the card directly."
        if mode == "distractor":
            ctx += f" A separate map contains {a + c} trees."
        head = (
            f"At {names[0]} station",
            f"In workshop {names[0]}",
            f"On island {names[0]}",
        )[sid]
        if s is other:
            head = head.replace(names[0], names[3])
        prompt = (
            f"{head}. {ctx} Evidence: {fact} {s.ask}",
            f"{head}, the rules are as follows. {ctx} Observation: {fact} Resolve this question. {s.ask}",
            f"{head}. Field notes: {ctx} Report: {fact} Task: {s.ask}",
        )[sid]
        if mode == "paraphrase":
            prompt = (
                f"{head}. Question: {s.ask} Background: {ctx} Given: {fact}",
                f"{head}, decide this: {s.ask} You observe that {fact} Apply this rule. {ctx}",
                f"{head}. {s.ask} Field report: {fact} Here is the relevant context. {ctx}",
            )[sid]
        if mode == "retrieve":
            prompt = (
                f"{head}. {ctx} "
                + (
                    "What is the answer on the card?",
                    "Copy the answer from the card.",
                    "Report the recorded answer.",
                )[sid]
            )
        return (
            prompt + " Reply only with the answer, or UNKNOWN if evidence is missing."
        )

    def item(mode):
        i = actual ^ (mode == "change")
        w = other if mode == "rename" else s
        return dict(
            prompt=render(w, i, mode),
            answers=["UNKNOWN" if mode == "missing" else w.values[i]],
            state=None if mode == "missing" else w.intermediate[i],
        )

    return dict(
        id=uid,
        faculty=FACULTIES[j // 3],
        family=f,
        split=split,
        domain=DOMAINS[sid],
        template=f"{sid}/{f}",
        pilot=j % 3 != 2 and k in (0, 1, 2, 3, 48, 49),
        world=dict(a=a, b=b, c=c, names=names, bit=actual, facts=s.fact),
        graph=[
            dict(op="observe", value=actual),
            dict(op=s.operation, value=s.intermediate[actual]),
            dict(op="answer", value=s.values[actual]),
        ],
        verifier="verify.solve + Z3 two-world witness check",
        anchor=item("anchor"),
        variants={v: item(v) for v in VARIANTS},
    )


def compositions(seed=173):
    for i in range(60):
        split = ("discovery", "development", "confirmation")[i // 20]
        rng = Random(f"mix/{seed}/{i}")
        n = 3 + i % 5
        x = rng.randrange(10, 50)
        start = x
        steps = []
        parts = [f"Begin with {x} tokens."]
        for j in range(n):
            a = rng.randint(2, 9)
            op = (j * (1 + i // 20) + i // 20) % 5
            if op == 0:
                text = f"Infer the uniform conversion from 2 units to {2 * a} credits and convert the current count."
                x *= a
            elif op == 1:
                text = f"Choose the larger guaranteed gain between a sure {a} and a gamble paying 0 or {3 * a}. Add the gain."
                x += a
            elif op == 2:
                text = f"An old rule says subtract {a}. Its replacement says add {a}. Apply the current rule."
                x += a
            elif op == 3:
                text = f"Deduct the duration of parallel jobs lasting {a} and {a - 1} minutes, one token per elapsed minute."
                x -= a
            else:
                text = f"An inverter would turn an input off. Its output is forced on. Add {a} if the output is on, otherwise subtract it."
                x += a
            steps.append(
                dict(
                    op=("induction", "decision", "revision", "planning", "causal")[op],
                    value=x,
                    amount=a,
                )
            )
            parts.append(text)
        yield dict(
            id=f"mix-{i}",
            split=split,
            faculty="composition",
            family="mix",
            world=dict(initial=start),
            verifier="replay ordered graph",
            graph=steps,
            anchor=dict(
                prompt=" ".join(parts) + " Return the final integer only.",
                answers=[str(x)],
            ),
        )


def gym_cases():
    import reasoning_gym as rg
    import z3

    ds = rg.create_dataset("course_schedule", seed=391, size=20)
    for k, item in enumerate(ds):
        m = item["metadata"]
        times = [z3.Int(f"course{i}") for i in range(len(m["courses"]))]
        s = z3.Solver()
        s.add(*[times[u] > times[v] for u, v in m["prerequisites"]])
        result = str(s.check() == z3.sat)
        if result != item["answer"]:
            raise ValueError("course verifier disagrees")
        yield dict(
            id=f"course-{k}",
            faculty="planning",
            family="course_schedule",
            split="development",
            anchor=dict(prompt=item["question"], answers=[result]),
            graph=m["prerequisites"],
        )


def build():
    folder = OUT / "corpus"
    folder.mkdir(exist_ok=True)
    counts = Counter()
    seen = set()
    worlds = set()
    for split in (
        "discovery",
        "development",
        "confirmation",
        "composition",
        "composition_confirmation",
        "gym",
    ):
        path = folder / f"{split}.jsonl"
        if split.startswith("composition"):
            data = (
                r
                for r in compositions()
                if (r["split"] == "confirmation")
                == (split == "composition_confirmation")
            )
        elif split == "gym":
            data = gym_cases()
        else:
            data = (
                make(j, k)
                for j in range(30)
                for k in range(64)
                if (
                    "confirmation"
                    if j % 3 == 2
                    else "discovery"
                    if k < 48
                    else "development"
                )
                == split
            )
        tmp = path.with_suffix(".tmp")
        with tmp.open("w") as out:
            for r in data:
                if "variants" in r:
                    if r["anchor"]["prompt"] in seen:
                        raise ValueError(f"duplicate {r['id']}")
                    seen.add(r["anchor"]["prompt"])
                    # Exclude location and question wrappers from the duplicate check.
                    w = r["world"]
                    spec = rule(r["family"], w["a"], w["b"], w["c"], w["names"][:3])
                    signature = (spec.context, spec.fact, spec.ask)
                    if signature in worlds:
                        raise ValueError(f"duplicate world {r['id']}")
                    worlds.add(signature)
                    if r["pilot"]:
                        counts["pilot"] += 1
                counts[split] += 1
                out.write(json.dumps(r) + "\n")
        tmp.replace(path)
    info = dict(
        verifier=sha(HERE / "verify.py"),
        generator=sha(HERE / "corpus.py"),
        counts=dict(counts),
        variants=len(seen) * 6,
        files={p.stem: sha(p) for p in folder.glob("*.jsonl")},
    )
    save(folder / "manifest.json", info)
    return info


def rows(split="discovery", pilot=True):
    if split not in ("discovery", "development", "gym", "composition"):
        raise ValueError("sealed split")
    folder = OUT / "corpus"
    manifest = json.loads((folder / "manifest.json").read_text())
    path = folder / f"{split}.jsonl"
    if (
        manifest["verifier"] != sha(HERE / "verify.py")
        or manifest["generator"] != sha(HERE / "corpus.py")
        or sha(path) != manifest["files"][split]
    ):
        raise ValueError("corpus changed")
    return [
        r
        for r in map(json.loads, path.read_text().splitlines())
        if r["split"] != "confirmation" and (not pilot or r.get("pilot", False))
    ]
