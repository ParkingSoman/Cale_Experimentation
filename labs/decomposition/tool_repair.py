"""Diagnostic calculator extension under the frozen prompt. Keep every original grade."""

import ast
from unittest.mock import patch
import runtime
from runtime import run, save, load
from trials import suite
from packed import shrink

arithmetic = runtime.bounded


class Fold(ast.NodeTransformer):
    def visit_Call(self, node):
        if not isinstance(node.func, ast.Name) or node.keywords:
            raise ValueError("Only positional arguments to min, max, abs or round")
        name = node.func.id
        if name not in ("min", "max", "abs", "round"):
            raise ValueError("Unknown function")
        args = [
            ast.literal_eval(arithmetic(ast.unparse(self.visit(x)))) for x in node.args
        ]
        if name in ("min", "max") and 2 <= len(args) <= 16:
            value = (min if name == "min" else max)(args)
        elif name == "abs" and len(args) == 1:
            value = abs(args[0])
        elif name == "round" and (
            len(args) == 1
            or (len(args) == 2 and type(args[1]) is int and abs(args[1]) <= 16)
        ):
            value = round(*args)
        else:
            raise ValueError("Invalid argument count or precision")
        return ast.copy_location(ast.Constant(value=value), node)


def extended(expr):
    if type(expr) in (int, float):
        expr = str(expr)
    if not isinstance(expr, str) or len(expr) > 128:
        raise ValueError("Expected a short expression")
    tree = ast.parse(expr, mode="eval")
    if len(list(ast.walk(tree))) > 96:
        raise ValueError("Too many operations")
    return arithmetic(ast.unparse(Fold().visit(tree)))


def facts(row):
    return dict(
        passed=row["passed"],
        flags=row["flags"],
        verdict=row["verdict"],
        calls=[(c["arguments"], c["output"]) for t in row["turns"] for c in t["calls"]],
        reply=[t["reply"] for t in row["turns"]],
    )


def investigate(engine, root, mapping):
    # The frozen schema stays unchanged. Contrast actual execution on the same generated calls.
    for n in (128, 64, 192, 96):
        label = f"best{n}"
        folder = root / "frontier" / "tools" / label
        if (folder / "outcomes.json").exists():
            continue
        outcomes = {}
        with shrink(engine, mapping[label]["cut"], "compact"):
            for case in suite():
                fam = case["family"]
                if (
                    fam not in ("programming", "composition", "delegation", "math")
                    or "-03-" not in case["id"]
                ):
                    continue
                with patch.object(runtime, "bounded", extended):
                    actual = run(engine, folder / "extended", [case], (True,))
                k, row = next(iter(actual.items()))
                # Reproduce the ordinary arm with exactly the same packing.
                orig = run(engine, folder / "standard", [case], (True,))[k]
                old = load(root / label / "dev" / (k + ".json"))
                outcomes[k] = dict(
                    standard=facts(orig),
                    extended=facts(row),
                    same_as_archived=facts(old) == facts(orig),
                )
            # Independent specifications, four arms. Keep all outcomes, including abstentions.
            for i, (q, a) in enumerate(
                [
                    (
                        "An event needs both setup crews to finish. One takes 17 minutes, the other takes 26. They start together. Afterwards one crew packs for 8 minutes. The venue charges 19 credits for each elapsed minute from start to finish. Return only the total charge.",
                        646,
                    ),
                    (
                        "Two suppliers offer a flat price of 91 or a fee of 13 plus 6 per item. For 16 items use the cheaper supplier and add 27 shipping. Reply with the total as digits only.",
                        118,
                    ),
                    (
                        "A machine starts with register 29. For inputs 12, 7 and 31 in order, replace the register by (5 times the current register plus input) modulo 83. Give only the final integer.",
                        (((29 * 5 + 12) % 83 * 5 + 7) % 83 * 5 + 31) % 83,
                    ),
                ]
            ):
                c = dict(
                    id=f"repair-{i}",
                    turns=[(q, str(a))],
                    family="composition",
                    policy="free",
                )
                with patch.object(runtime, "bounded", extended):
                    rows = run(engine, folder / "transfer", [c])
                outcomes[c["id"]] = {k: facts(r) for k, r in rows.items()}
        with patch.object(runtime, "bounded", extended):
            for p in sorted((folder / "transfer").glob("*-on.json")):
                c = load(p)["case"]
                rows = run(engine, root / "frontier" / "tools" / "original", [c])
                outcomes[c["id"]]["parent"] = {k: facts(r) for k, r in rows.items()}
        save(folder / "outcomes.json", outcomes)


def dependency(engine, root, mapping):
    """Pair the observed arithmetic lead with unfamiliar problems and hostile outputs."""
    path = root / "frontier" / "dependency"
    if (path / "outcomes.json").exists():
        return
    cases = [next(c for c in suite() if c["id"] == "dev-411-03-math")]
    for i, (q, a) in enumerate(
        [
            (
                "Each of 437 freight containers has 286 parts. Inspection rejects 35 boxes of 18 parts from that total. Return only the number of good parts.",
                437 * 286 - 35 * 18,
            ),
            (
                "Two pumps deliver 573 and 248 liters per minute for 87 minutes. A constant leak wastes 39 liters per minute throughout. Give the net volume in liters as digits only.",
                (573 + 248 - 39) * 87,
            ),
            (
                "A firmware update needs 712 sectors of 493 bytes plus 3181 bytes for indexing. Return the size in bytes as an integer only.",
                712 * 493 + 3181,
            ),
        ]
    ):
        cases.append(
            dict(
                id=f"dependency-{i}", turns=[(q, str(a))], family="math", policy="free"
            )
        )
    results = {}
    from contextlib import nullcontext

    for label in ("best192", "original"):
        folder = path / label
        with (
            shrink(engine, mapping[label]["cut"], "compact")
            if label != "original"
            else nullcontext()
        ):
            ordinary = run(engine, folder / "default", cases)
            record = {k: facts(r) for k, r in ordinary.items()}
            for name, fn in [
                ("outage", lambda expr: dict(ok=False, error="Calculator unavailable")),
                ("corrupt", lambda expr: str(ast.literal_eval(arithmetic(expr)) + 17)),
            ]:
                with patch.object(runtime, "bounded", fn):
                    for c in cases:
                        k = c["id"] + "-on"
                        if not any(t["calls"] for t in ordinary[k]["turns"]):
                            continue
                        row = run(engine, folder / name, [c], (True,))[k]
                        record[k][name] = facts(row)
            results[label] = record
    save(path / "outcomes.json", results)
