"""Generate a fully offline, read-only viewer. Render replies only as text."""

import json
from .summarize import OUT, ROOT, read


def render():
    evidence = read(OUT / "evidence.json")
    tasks = read(ROOT / "frozen.json") + read(ROOT / "stretch.json")
    results = {}
    for name, all_rows in evidence["all_cases"].items():
        scored = all_rows + evidence["stretch"].get(name, [])
        lookup = {s["id"]: s for s in scored}
        results[name] = {}
        for path in [
            OUT / f"test_{name}_0.json",
            OUT / f"test_{name}_1.json",
            OUT / f"code_{name}.json",
            OUT / f"stretch_{name}.json",
        ]:
            if not path.exists():
                continue
            for row in read(path):
                item = row["id"]
                if item not in lookup:
                    continue
                r = lookup[item]
                raw = row["text"]
                final = (
                    raw.split("</think>")[-1].split("<|im_end|>")[0].strip()
                    if ("</think>" in raw or name == "3bnative")
                    else ""
                )
                results[name][item] = dict(
                    ok=r["ok"],
                    status=r["stop"],
                    detail=r["detail"],
                    reply=final,
                    tokens=row["n_gen"],
                )
        assert results[name].keys() == lookup.keys()
    payload = json.dumps(
        dict(tasks=tasks, results=results, excluded=read(OUT / "overlap.json")),
        ensure_ascii=True,
    )
    html = (
        (ROOT / "viewer.html")
        .read_text()
        .replace("/*DATA*/", payload.replace("<", r"\u003c"))
    )
    (OUT / "compare.html").write_text(html)


if __name__ == "__main__":
    render()
