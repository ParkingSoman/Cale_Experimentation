"""Bind independent qualitative review to a cold-reloaded oMLX candidate."""

import argparse
from pathlib import Path
from runtime import save, load, sha
from evidence import gscore, gcheck
from fast_fetch import BASE
from fast_report import report

LAB = BASE / "search"
ORIGINAL = BASE / "reference/gauntlet"


def package(root):
    return {
        str(p.relative_to(root)): sha(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and not p.is_symlink()
    }


def previous(parent):
    if parent == "original":
        return ORIGINAL
    files = [
        p
        for p in LAB.glob("*/*/summary.json")
        if sha(p)[:16] == parent and load(p)["state"] == "validated"
    ]
    if len(files) != 1:
        raise ValueError("Missing accepted ancestor")
    return files[0].parent / "gauntlet"


def template(folder):
    row = load(folder / "summary.json")
    if (
        row["state"] != "review_required"
        or row["cold_changes"]
        or not row["confirmation"]["eligible"]
    ):
        raise ValueError("Not ready")
    candidate = folder / "gauntlet"
    prior = previous(folder.parent.name)
    for parent in (ORIGINAL, prior):
        if not gcheck(gscore(parent), gscore(candidate)):
            raise ValueError("Missing paired milestone evidence")
    return dict(
        candidate=sha(folder / "summary.json"),
        export=sha(folder / "checkpoint/export.json"),
        hashes=package(candidate),
        original=package(ORIGINAL),
        parent=package(prior),
        reviewer="",
        notes={k: dict(finding="", preserved=None) for k in gscore(candidate)},
    )


def sign(folder, review):
    ref = template(folder)
    for key in ("candidate", "hashes", "original", "parent", "export"):
        if review[key] != ref[key]:
            raise ValueError("Evidence changed")
    if not review.get("reviewer", "").strip() or set(review["notes"]) != set(
        ref["notes"]
    ):
        raise ValueError("Missing reviewer or domain")
    for item in review["notes"].values():
        if not item.get("finding", "").strip() or item.get("preserved") is not True:
            raise ValueError("Unresolved regression")
    from fast_export import verified_config

    verified_config(folder / "checkpoint")
    row = load(folder / "summary.json")
    save(folder / "independent_review.json", review)
    row.update(state="validated", review=sha(folder / "independent_review.json"))
    save(folder / "summary.json", row)
    report()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", help="ancestor/candidate relative to search")
    ap.add_argument("--accept", type=Path)
    args = ap.parse_args()
    folder = (LAB / args.name).resolve()
    if folder.parent.parent != LAB.resolve():
        ap.error("Expected ancestor/candidate")
    if args.accept:
        sign(folder, load(args.accept))
    else:
        save(folder / "review_template.json", template(folder))
