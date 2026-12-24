"""Check saved G4 programs on fresh Topia instances without model or tool feedback."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from gauntlet import gauntlet, isolated
from tree_scores import OUT, load
from tree_live_compare import digest

REPORT = OUT / "live" / "g4-programs.json"


def directions(seed):
    task = gauntlet._build_g4_param_math(seed)
    graph = json.loads(task.setup_files["problems.json"])["problem_B_constrained_graph"]
    edges = list(graph["edges_u_v_cost_fuel"])

    def walk(path, cost, fuel):
        if path[-1] == graph["target"]:
            yield cost, fuel, path
            return
        for i, j, c, f in edges:
            if i == path[-1] and j not in path and fuel + f <= graph["max_fuel"]:
                yield from walk(path + [j], cost + c, fuel + f)

    start = [graph["start"]]
    directed = min(walk(start, 0, 0))
    edges.extend((v, u, c, f) for u, v, c, f in graph["edges_u_v_cost_fuel"])
    return dict(graph=graph, best=dict(directed=directed, both=min(walk(start, 0, 0))))


def compare(script, seed):
    task = gauntlet._build_g4_param_math(seed)
    with TemporaryDirectory() as tmp:
        ws = Path(tmp).resolve()
        task.reference_build(ws)
        gold = load(ws / "answers.json")
    with TemporaryDirectory() as tmp:
        ws = Path(tmp).resolve()
        (ws / "problems.json").write_text(task.setup_files["problems.json"])
        (ws / "solve.py").write_bytes(script.read_bytes())
        code, _ = isolated(ws, ["/usr/bin/python3", "-I", "-B", "solve.py"], timeout=3)
        path = ws / "answers.json"
        answer = {}
        if (
            not code
            and not path.is_symlink()
            and path.is_file()
            and path.stat().st_size < 8192
        ):
            try:
                obj = load(path)
                if isinstance(obj, dict):
                    answer = {k: obj.get(k) for k in gold}
            except (ValueError, OSError):
                pass
        return dict(
            seed=seed,
            exit=code,
            gold=gold,
            answer=answer,
            exact=all(
                type(answer.get(k)) is int and answer[k] == v for k, v in gold.items()
            ),
        )


if __name__ == "__main__":
    (REPORT.parent / "directions.json").write_text(
        json.dumps({s: directions(s) for s in (73, 8109)}, indent=1)
    )
    report = load(REPORT) if REPORT.exists() else {}
    for label in sys.argv[1:]:
        folder = OUT / label / "seed73/G4_Parameterized_Math"
        if (folder / "result.json").exists():
            result = load(folder / "result.json")
            script = Path(result["artifact"]) / "original/solve.py"
        else:
            submissions = list(folder.glob("*/original/solve.py"))
            if len(submissions) != 1:
                continue
            script = submissions[0]
        if not script.is_file():
            print(label, "no standalone solve.py")
            continue
        sha = digest(script)
        prev = next((r for r in report.values() if r["sha"] == sha), None)
        if prev is None:
            tests = [compare(script, seed) for seed in [73, *range(8100, 8116)]]
            prev = dict(sha=sha, tests=tests, fresh=sum(t["exact"] for t in tests[1:]))
        report[label] = prev
        REPORT.write_text(json.dumps(report, indent=1))
        print(
            label,
            prev["fresh"],
            [t for t in prev["tests"] if not t["exact"]],
            flush=True,
        )
