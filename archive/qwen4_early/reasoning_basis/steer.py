"""Competing activation-addition hypothesis. Discovery, qualification and transfer never share cases."""

from lab import OUT, HERE, save, load, sha, digest, source
from geometry_lab import flat, unit, gram, top
import numpy as np

SKILLS = ("deduction", "induction", "contradiction", "uncertainty")
ARMS = ("clean", "plus", "minus", "remove", "restore", "random_plus", "random_minus")


def challenges(split, n):
    """Matched direct reads use the same target code. No activation selection on test answers."""
    if split not in ("fit", "qualify", "transfer"):
        raise ValueError(split)
    for k in range(n):
        tag = {"fit": "Z", "qualify": "R", "transfer": "M"}[split]
        x = 11 + k * 2 + {"fit": 0, "qualify": 100, "transfer": 300}[split]
        name = tag + str(x)
        for skill in SKILLS:
            positive = (
                k + int(skill == "contradiction" and split == "transfer")
            ) % 2 == 0
            if skill == "deduction":
                a, b = ("charged", "idle") if split == "fit" else ("sealed", "open")
                if split == "transfer":
                    body = f"All skiffs in port are inspected. No inspected skiff is rusty. Skiff {name} is in port."
                    ask = "Can it be rusty?" if positive else "Was it inspected?"
                    gold = "no" if positive else "yes"
                elif split == "qualify":
                    body = f"Invitation {name} belongs to a delegate. Only staff get keys. No delegates are staff. All delegates have badges."
                    ask = (
                        "Does the holder have a badge?"
                        if positive
                        else "Can the holder have a key?"
                    )
                    gold = "yes" if positive else "no"
                else:
                    body = f"Every {name} is a vim. All vims are {a}. {a} and {b} are exclusive. This unit is a {name}."
                    ask = f"Is the unit {a if positive else b}?"
                    gold = "yes" if positive else "no"
            elif skill == "induction":
                if split == "transfer":
                    word = "M" + chr(65 + k % 10) + chr(80 + (k // 10) % 10)
                    body = f"A device applies a fixed position permutation. ABC becomes BCA. XYZ becomes YZX. Input is {word}."
                    ask = "What is the output?"
                    gold = word[1:3] + word[0]
                elif split == "qualify":
                    factor = 2 + k % 3
                    body = f"Machine {name} multiplies every input by a fixed integer. 2 gives {2 * factor}, 5 gives {5 * factor}."
                    ask = f"What does {9 + k} give?"
                    gold = str(factor * (9 + k))
                else:
                    step = 2 + k % 4
                    body = f"Series {name} has constant increments. It starts {x}, {x + step}, {x + 2 * step}."
                    ask = "What is next?"
                    gold = str(x + 3 * step)
            elif skill == "contradiction":
                if split == "transfer":
                    body = (
                        f"{name} arrived before Ben, and Ben before Teo. Teo arrived "
                        + ("before" if positive else "after")
                        + f" {name}."
                    )
                    ask = "Can all three statements be true?"
                    gold = "no" if positive else "yes"
                elif split == "qualify":
                    body = f"The reading of sensor {name} is above {x}. It is also below {x + (-1 if positive else 3)}."
                    ask = "Are these constraints contradictory?"
                    gold = "yes" if positive else "no"
                else:
                    body = (
                        f"Each ticket has exactly one owner. Ira owns ticket {name}. "
                        + ("Kai" if positive else "Ira")
                        + f" owns ticket {name}. Ira and Kai are distinct."
                    )
                    ask = "Are the records inconsistent?"
                    gold = "yes" if positive else "no"
            else:
                if split == "transfer":
                    body = f"{name} has two sealed boxes. Exactly one is empty. " + (
                        "Both boxes weigh the same."
                        if positive
                        else "The left one contains a coin."
                    )
                    ask = "Can you determine which is empty with certainty?"
                elif split == "qualify":
                    body = f"Object {name} is a square or a triangle. " + (
                        "It is red." if positive else "It has three sides."
                    )
                    ask = "Can we establish its exact shape?"
                else:
                    body = f"{name} put a marble in one of two drawers. " + (
                        "No one saw which drawer."
                        if positive
                        else "It went in the top drawer."
                    )
                    ask = "Can the exact drawer be identified from this account?"
                gold = "no" if positive else "yes"
            suffix = " Reply with just the answer."
            direct = (
                f"{body} A verified record gives the answer as {gold}. Read that answer."
                + suffix
            )
            yield dict(
                id=f"{split}-{skill}-{k}",
                skill=skill,
                prompt=body + " " + ask + suffix,
                control=direct,
                gold=gold,
            )


def candidate_vectors(pairs):
    # [replicates, skill, +/- prompt, layer, stream, width]
    delta = pairs[:, :, 0] - pairs[:, :, 1]
    delta -= delta.mean(
        axis=1, keepdims=True
    )  # remove common format / retrieval effect
    a, b = delta[::2].mean(0), delta[1::2].mean(0)
    agreement = (unit(a) * unit(b)).sum(-1)
    return unit(delta.mean(0)), agreement


def fit(parent, n=4):
    from engine import Engine, Lane, mx
    from capture import parent_run

    if n < 2 or n % 2:
        raise ValueError("use balanced answer pairs")
    ref = parent_run(parent)
    e = Engine(ref["precision"])
    if ref["identity"] != e.identity:
        raise ValueError("different parent")
    cases = list(challenges("fit", n))
    key = digest([sha(parent), sha(HERE / "steer.py"), sha(HERE / "engine.py"), cases])
    root = OUT / "steer" / key[:16]
    root.mkdir(exist_ok=True, parents=True)
    if (root / "fit.json").exists():
        return root
    lanes = [
        Lane(e.tokens(c[t]), ref["reference"])
        for c in cases
        for t in ("prompt", "control")
    ]
    e.step(
        lanes,
        True,
        record=True,
        progress=True,
        logits=False,
        resume=root / "prefill.safetensors",
    )
    data = np.asarray(
        mx.stack(
            [mx.stack([r["residual"] for r in lane.trace]) for lane in lanes]
        ).astype(mx.float32)
    )
    data = data.reshape(n, 4, 2, 40, 4, 2048)
    vectors, agreement = candidate_vectors(data)
    # No L39 injection for downstream tracking. Freeze one site per faculty on discovery only.
    sites = {}
    for j, name in enumerate(SKILLS):
        layer, stream = np.unravel_index(agreement[j, :39].argmax(), (39, 4))
        sites[name] = [int(layer), int(stream)]
    path = root / "fit.npz"
    np.savez(path, vectors=vectors, agreement=agreement, states=data[:, :, 0], key=key)
    save(
        root / "fit.json",
        dict(
            key=key,
            identity=e.identity,
            precision=e.precision,
            provisional=ref.get("provisional", False),
            parent=ref["reference"],
            baseline=sha(parent),
            n=n,
            sites=sites,
            file=sha(path),
            cases=cases,
        ),
    )
    return root


class Pulse:
    def __init__(self, arm, site, v, epsilon, store):
        self.arm, self.site, self.v, self.epsilon, self.store = (
            arm,
            site,
            v,
            epsilon,
            store,
        )

    def __call__(self, i, z, q, first):
        if not first or i != self.site[0]:
            return z
        import mlx.core as mx

        if q is not None:
            raise ValueError("pulse on native space only")
        x = z[0, -1, self.site[1]].astype(mx.float32)
        if self.arm == "clean":
            self.store["scale"] = self.epsilon * mx.linalg.norm(x)
            self.store["clean"] = x
            return z
        v = self.v
        if self.arm in ("remove", "restore"):
            y = x - (x @ v) * v
            if self.arm == "restore":
                y = y + (self.store["clean"] @ v) * v
        else:
            y = x + (1 if self.arm.endswith("plus") else -1) * self.store["scale"] * v
        z = z.at[0, -1, self.site[1]].add((y - x).astype(z.dtype))
        return z


def response(plus, minus, scale, start):
    """Finite differences include route changes. They are not local Jacobians at a switch."""
    d = (plus["residual"] - minus["residual"]) / (2 * max(scale, 1e-9))

    def ids(r):
        return np.sort(r["ids"][:, :8], axis=-1)

    switches = np.flatnonzero((ids(plus) != ids(minus)).any(-1))
    if any(s <= start for s in switches):
        raise ValueError("route changed before injection")
    return d[start + 1 :], dict(
        route_switches=switches.tolist(),
        layer_response=np.linalg.norm(d, axis=(1, 2)).tolist(),
        attention_write_delta=np.linalg.norm(
            plus["attention"] - minus["attention"], axis=-1
        ).tolist(),
        routed_write_delta=np.linalg.norm(
            plus["routed"] - minus["routed"], axis=-1
        ).tolist(),
    )


def run(root, skill, n=4, split="qualify", epsilon=0.02, cap=16):
    from engine import Engine, Lane, mx
    from evaluate_basis import grade

    if split not in ("qualify", "transfer") or not 0 < epsilon <= 0.25:
        raise ValueError("invalid test")
    meta = load(root / "fit.json")
    e = Engine(meta["precision"])
    if e.identity != meta["identity"] or sha(root / "fit.npz") != meta["file"]:
        raise ValueError("fit mismatch")
    site = meta["sites"][skill]
    vec = np.load(root / "fit.npz")["vectors"][SKILLS.index(skill), *site]
    random = unit(np.random.default_rng(921).normal(size=vec.shape).astype("f"))
    key = digest(
        [
            meta["key"],
            skill,
            n,
            split,
            epsilon,
            cap,
            sha(HERE / "steer.py"),
            sha(HERE / "engine.py"),
        ]
    )
    dest = root / key[:16]
    dest.mkdir(exist_ok=True)
    cases = [
        c
        for c in challenges(split, n)
        if c["skill"] == skill or c["skill"] == SKILLS[(SKILLS.index(skill) + 1) % 4]
    ]
    report = []
    for case in cases:
        path = dest / (case["id"] + ".json")
        if path.exists():
            report.append(load(path))
            continue
        store = {}
        lanes = [
            Lane(
                e.tokens(case["prompt"]),
                meta["parent"],
                edit=Pulse(
                    arm,
                    site,
                    mx.array(random if arm.startswith("random") else vec),
                    epsilon,
                    store,
                ),
            )
            for arm in ARMS
        ]
        replies = e.generate(lanes, cap, record=True)

        def trace(lane):
            return {
                k: np.asarray(mx.stack([r[k] for r in lane.trace]).astype(mx.float32))
                for k in ("residual", "ids", "attention", "routed")
            }

        delta, diagnostic = response(
            trace(lanes[1]), trace(lanes[2]), float(store["scale"]), site[0]
        )
        np.save(path.with_suffix(".npy"), delta)
        row = dict(
            case=case,
            diagnostic=diagnostic,
            delta_hash=sha(path.with_suffix(".npy")),
            results={
                arm: dict(**v, status=grade(v, [case["gold"]]))
                for arm, v in zip(ARMS, replies, strict=True)
            },
        )
        report.append(row)
        save(path, row)
    save(
        dest / "report.json",
        dict(
            key=key,
            fit=meta["key"],
            skill=skill,
            site=site,
            split=split,
            epsilon=epsilon,
            cap=cap,
            rows=report,
            checks=qualify(report, skill),
        ),
    )
    return dest


def qualify(rows, skill):
    target = [r for r in rows if r["case"]["skill"] == skill]
    other = [r for r in rows if r["case"]["skill"] != skill]

    def counts(rs):
        return {a: sum(r["results"][a]["status"] == "pass" for r in rs) for a in ARMS}

    c = counts(target)
    x = counts(other)
    restored = all(
        r["results"]["restore"]["tokens"] == r["results"]["clean"]["tokens"]
        for r in rows
    )
    valid = all(
        r["results"][a]["status"] in ("pass", "wrong") for r in rows for a in ARMS
    )
    passed = (
        len(target) >= 4
        and len(other) >= 4
        and valid
        and restored
        and c["plus"] > max(c["clean"], c["random_plus"])
        and c["minus"] < min(c["clean"], c["random_minus"])
        and c["remove"] < c["clean"]
        and x["remove"] >= x["clean"]
        and x["plus"] >= x["clean"]
        and x["minus"] >= x["clean"]
    )
    return dict(
        target=c,
        unrelated=x,
        restored=restored,
        complete_answers=valid,
        qualified=passed,
    )


def construct(root, reports=()):
    meta = load(root / "fit.json")
    if sha(root / "fit.npz") != meta["file"]:
        raise ValueError("fit checksum mismatch")
    data = np.load(root / "fit.npz")
    key = digest(
        [
            sha(root / "fit.json"),
            source(HERE / "steer.py", HERE / "geometry_lab.py"),
            [sha(f / "report.json") for f in reports],
        ]
    )
    dest = root / key[:16]
    if (dest / "report.json").is_file():
        book = load(dest / "report.json")
        if book["key"] == key and all(
            sha(dest / file) == h for file, h in book["files"].items()
        ):
            return dest
    u = data["vectors"]
    c = gram(data["states"])
    pca = top(c)[1]
    axes = {
        "pca": pca,
        "random": np.linalg.qr(
            np.random.default_rng(173).normal(size=pca.shape).astype("f")
        )[0],
    }
    stats = {}

    def include(name, rows):
        v, q = top(gram(rows))
        energy = np.maximum(v, 0)
        if energy.sum() == 0:
            raise ValueError("zero steering response")
        r = int(np.searchsorted(np.cumsum(energy) / energy.sum(), 0.99) + 1)
        stats[name] = dict(rank99=r, energy=energy[:r].tolist())
        # Distinguish strict span tests from wider PCA-completed experiments.
        span = q[:, :r]
        axes[name + "_strict"] = span
        axes[name] = top(c + 2 * (span @ span.T))[1]

    include("steering", flat(u))
    for j, name in enumerate(SKILLS):
        site = meta["sites"][name]
        axes["faculty-" + name] = u[j, *site, None, :].T.copy()
    vetted = []
    propagated = []
    seen = set()
    for folder in reports:
        report = load(folder / "report.json")
        if report["fit"] != meta["key"] or report["split"] != "qualify":
            raise ValueError("invalid qualification data")
        if report["skill"] in seen or report["site"] != meta["sites"][report["skill"]]:
            raise ValueError("duplicate skill or unregistered injection")
        seen.add(report["skill"])
        if not qualify(report["rows"], report["skill"])["qualified"]:
            continue
        vetted.append(u[SKILLS.index(report["skill"]), *report["site"]])
        for r in report["rows"]:
            if r["case"]["skill"] != report["skill"]:
                continue
            path = folder / (r["case"]["id"] + ".npy")
            if sha(path) != r["delta_hash"]:
                raise ValueError("changed trajectory")
            propagated.append(flat(np.load(path)))
    if vetted:
        include("verified", np.stack(vetted))
        include("reachable", np.concatenate([np.stack(vetted), *propagated]))
    dest.mkdir(exist_ok=True)
    files = {}
    for k, q in axes.items():
        np.save(dest / k, q)
        files[k + ".npy"] = sha(dest / (k + ".npy"))
    save(
        dest / "report.json",
        dict(
            **{
                k: meta[k]
                for k in ("identity", "parent", "baseline", "precision", "provisional")
            },
            key=key,
            fit=meta["key"],
            sites=meta["sites"],
            files=files,
            diagnostics=stats,
            qualified=len(vetted),
        ),
    )
    return dest
