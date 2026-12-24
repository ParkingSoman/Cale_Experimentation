"""Second solutions to G4 and G6. Neither imports nor executes model-generated code."""

import json
import itertools
from tree_scores import OUT, load


def term(p, n):
    def mult(a, b):
        z = [0] * 5
        for i, x in enumerate(a):
            for j, y in enumerate(b):
                z[i + j] += x * y
        # Reduce modulo X^3 - a1 X^2 - a2 X - a3.
        for power in (4, 3):
            for j in (1, 2, 3):
                z[power - j] += z[power] * p["a" + str(j)]
        return [v % p["mod"] for v in z[:3]]

    v = [1, 0, 0]
    x = [0, 1, 0]
    while n:
        if n % 2:
            v = mult(v, x)
        x = mult(x, x)
        n //= 2
    return sum(v[j] * p["x" + str(j)] for j in range(3)) % p["mod"]


def math_check(root, part):
    spec = load(root / "original/problems.json")
    a = spec["problem_A_recurrence"]
    b = spec["problem_B_constrained_graph"]

    def walk(path, cost, fuel):
        if path[-1] == b["target"]:
            yield cost, fuel, path
            return
        for i, j, c, f in b["edges_u_v_cost_fuel"]:
            if i == path[-1] and j not in path and fuel + f <= b["max_fuel"]:
                yield from walk(path + [j], cost + c, fuel + f)

    ways = list(walk([b["start"]], 0, 0))
    best = min(ways)
    gold = dict(ans_A=term(a, a["N"]), ans_B=best[0])
    if part == "work":
        gold["amended_A"] = term(a, 12)
    out = load(root / part / "answers.json")
    return dict(
        gold=gold,
        best=best,
        count=len(ways),
        exact=all(type(out.get(k)) is int and out[k] == v for k, v in gold.items()),
    )


def summit(root, part):
    spec = load(root / "original/summit_constraints.json")
    plan = load(root / part / "plan.json")
    by = {r["id"]: r for r in spec["rooms"]}
    sessions = spec["sessions"]
    if part == "work":
        next(x for x in sessions if x["id"] == "S4_Safety_Panel")[
            "speaker_available_slots"
        ] = [4]
    options = [
        [
            (slot, room)
            for slot in s["speaker_available_slots"]
            for room in by
            if by[room]["capacity"] >= s["attendees"]
        ]
        for s in sessions
    ]
    submitted = {x["session"]: (x["slot"], x["room"]) for x in plan["schedule"]}
    costs = []
    ok = False
    for seq in itertools.product(*options):
        if len(set(seq)) != len(seq):
            continue
        schedule = {s["id"]: a for s, a in zip(sessions, seq)}
        if any(
            schedule[d][0] >= schedule[s["id"]][0]
            for s in sessions
            for d in s["requires"]
        ):
            continue
        used = {room for slot, room in seq}
        cost = spec["catering_per_person_usd"] * spec["peak_attendees"] + sum(
            by[k]["cost_per_day"] for k in used
        )
        if cost <= spec["budget_cap_usd"]:
            costs.append(cost)
            if (
                schedule == submitted
                and sorted(used) == sorted(plan["booked_rooms"])
                and cost == plan["total_cost_usd"]
                and len(plan["schedule"]) == 5
            ):
                ok = True
    return dict(
        exact=ok, count=len(costs), min_cost=min(costs), claimed=plan["total_cost_usd"]
    )


if __name__ == "__main__":
    result = {}
    from pathlib import Path

    for label in ("parent", "single256"):
        for kind, fn in (("G4", math_check), ("G6", summit)):
            for f in (OUT / label / "seed73").glob(kind + "*/result.json"):
                base = Path(load(f)["artifact"])
                for p in ("original", "work"):
                    try:
                        r = fn(base, p)
                    except (OSError, ValueError, KeyError, TypeError) as err:
                        r = dict(exact=False, error=str(err))
                    result[f"{label}/{kind}/{p}"] = r
    (OUT / "crosscheck.json").write_text(json.dumps(result, indent=1))
    print(result)
