"""Local-only research entry point. No blind execution in this CLI."""

import argparse
from pathlib import Path
import json
from lab import load
from corpus import FACULTIES, build
from pack import WIDTHS, count
from steer import SKILLS


def positive(s):
    n = int(s)
    if n <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("corpus")
    sub.add_parser("sizes")
    sub.add_parser("provisional").add_argument(
        "--reference", choices=("raw", "stable"), default="stable"
    )
    b = sub.add_parser("baseline")
    b.add_argument("--precision", choices=("nf4", "bf16"), default="nf4")
    b.add_argument("--cap", type=positive, default=16)
    b.add_argument("--wait", action="store_true")
    cap = sub.add_parser("capture")
    cap.add_argument("parent", type=Path)
    cap.add_argument(
        "--split", default="discovery", choices=["discovery", "development"]
    )
    cap.add_argument("--count", type=positive, default=0)
    cap.add_argument("--batch", type=positive, default=10)
    cap.add_argument("--full", action="store_true")
    cap.add_argument("--wait", action="store_true")
    t = sub.add_parser("curves")
    t.add_argument("root", type=Path)
    t.add_argument("methods", nargs="*")
    t = sub.add_parser("sweep")
    t.add_argument("root", type=Path)
    t.add_argument("--methods", nargs="+")
    for setting, default in [
        ("width", 1984),
        ("cap", 12),
        ("batch", 10),
        ("count", 10),
    ]:
        t.add_argument("--" + setting, type=positive, default=default)
    d = sub.add_parser("discover")
    d.add_argument("folder", type=Path)
    d.add_argument("--rank", type=positive, default=16)
    d.add_argument("--layerwise", action="store_true")
    v = sub.add_parser("transfer")
    v.add_argument("root", type=Path)
    v.add_argument("development", type=Path)
    sub.add_parser("agreement").add_argument("paths", nargs="+", type=Path)
    an = sub.add_parser("review")
    an.add_argument("paths", nargs="+", type=Path)
    s = sub.add_parser("steer-fit")
    s.add_argument("parent", type=Path)
    s.add_argument("-n", type=positive, default=4)
    s = sub.add_parser("steer")
    s.add_argument("root", type=Path)
    s.add_argument("skill", choices=SKILLS)
    s.add_argument("-n", type=positive, default=4)
    s.add_argument("--cap", type=positive, default=16)
    s.add_argument("--epsilon", type=float, default=0.02)
    s.add_argument("--split", choices=["qualify", "transfer"], default="qualify")
    s = sub.add_parser("steer-basis")
    s.add_argument("root", type=Path)
    s.add_argument("reports", type=Path, nargs="*")
    for cmd in ("intervene", "compress", "compare", "chat"):
        a = sub.add_parser(cmd)
        a.add_argument("root", type=Path)
        if cmd != "intervene":
            a.add_argument("--method", default="shared")
            a.add_argument("--width", type=positive, default=1984)
        if cmd != "compress":
            a.add_argument("--cap", type=positive, default=32)
        if cmd in ("compare", "intervene"):
            a.add_argument("--precision", choices=("bf16", "nf4"), default="nf4")
        if cmd == "compare":
            a.add_argument(
                "--suite",
                choices=(
                    "pilot",
                    "development",
                    "composition",
                    "gym",
                    "open",
                    "safety",
                ),
                default="pilot",
            )
            a.add_argument("--count", type=positive, default=0)
            a.add_argument("--model", type=Path)
            a.add_argument("--batch", type=positive, default=8)
        if cmd == "intervene":
            a.add_argument("faculty", choices=FACULTIES)
            a.add_argument(
                "--control",
                choices=(
                    "faculty",
                    "pca",
                    "writer",
                    "reader",
                    "random",
                    "shuffled",
                    "reverse",
                ),
                default="faculty",
            )
            a.add_argument("--layer", type=int, choices=range(40), default=12)
            a.add_argument("--count", type=positive, default=1)
    return p


def provisional(reference):
    from lab import provenance, save, OUT
    from resources import guard

    guard()
    identity = provenance("nf4")
    path = OUT / f"exploratory-nf4-{reference}-{identity[:16]}.json"
    save(
        path,
        dict(
            provisional=True,
            identity=identity,
            precision="nf4",
            reference=reference,
            complete=False,
        ),
    )
    return path


def main():
    import steer
    import baseline
    import capture
    import geometry_lab
    import coordinates
    import sweep
    import evaluate_basis
    import pack

    args = vars(parser().parse_args())
    cmd = args.pop("cmd")
    commands = {
        "provisional": provisional,
        "corpus": build,
        "sizes": lambda: [count(w) for w in (*WIDTHS, 256, 192, 128, 64)],
        "baseline": baseline.baseline,
        "capture": capture.capture,
        "discover": geometry_lab.discover,
        "curves": coordinates.curves,
        "sweep": sweep.sweep,
        "transfer": geometry_lab.transfer,
        "steer-fit": steer.fit,
        "steer": steer.run,
        "steer-basis": steer.construct,
        "intervene": evaluate_basis.intervene,
        "compress": pack.export,
        "compare": evaluate_basis.compare,
        "agreement": evaluate_basis.agreement,
        "chat": evaluate_basis.chat,
        "review": review,
    }
    result = commands[cmd](**args)
    if result is not None:
        print(
            str(result)
            if isinstance(result, Path)
            else json.dumps(result, ensure_ascii=False, indent=2)
        )


def review(paths):
    """Recompute paired grades independently of the aggregate run summary."""
    from evaluate_basis import grade_case

    records = []
    for path in paths:
        data = load(path)
        if not data["complete"]:
            raise ValueError("incomplete run")
        losses = []
        gains = []
        unresolved = []
        for row in data["rows"]:
            if row.get("tool") or row.get("follow"):
                unresolved.append(row["id"])
                continue
            a, b = [grade_case(row, row[k]) for k in ("base", "candidate")]
            if a == "pass" and b != "pass":
                losses.append(row["id"])
            if a != "pass" and b == "pass":
                gains.append(row["id"])
        records.append(
            dict(
                file=str(path),
                lost=losses,
                gained=gains,
                protocol_review_needed=unresolved,
            )
        )
    return dict(records=records, review_due=len(records) >= 5, release=False)


if __name__ == "__main__":
    main()
