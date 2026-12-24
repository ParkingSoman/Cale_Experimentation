"""Estimate candidate axes from paired differences, with non-causal diagnostic weights."""

from lab import OUT, MAC, HERE, save, load, sha, digest, source
from capture import traces, MODES
from corpus import FACULTIES
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
import itertools


def flat(a):
    return a.reshape(-1, a.shape[-1])


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-8)


def gram(a):
    u = unit(flat(a))
    return u.T @ u / max(1, len(u))


def top(c, k=None):
    n = len(c)
    k = min(k or n, n)
    v, q = eigh(
        c.astype(np.float64, copy=False),
        subset_by_index=[n - k, n - 1] if k < n else None,
        check_finite=True,
        driver="evr" if k < n else "evd",
    )
    return v[::-1].copy(), q[:, ::-1].astype(np.float32)


MICROSCOPE = MAC / "downstream_microscope" / "geometry.py"


def direct_paths(f, x):
    """Directional derivatives of the *direct* residual path with intervening writes frozen.

    For each later attention reader use the cotangent along its measured change.
    For each later MoE reader differentiate the clean eighth vs ninth router logit.
    These local FP32 derivatives are distinct from nonlinear counterfactual replays.
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location("microscope_geometry", MICROSCOPE)
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    h = f["residual"][:, 0]
    obs = f["read"]
    da = unit(obs[:, 3, :, 0] - obs[:, 0, :, 0])
    ao = f["attention"][:, 0]
    gate = f["gates"][:, 0, :, 0]
    ids = f["ids"][:, 0, :, 7:9].astype(int)
    gaps = f["margin"][:, 0]
    scale = np.median(gaps, axis=1, keepdims=True).clip(1e-6)
    gradients = np.zeros((len(h), 40, 2, 4, 2048), np.float32)
    for i in range(1, 40):
        previous = h[:, i - 1]
        gradients[:, i, 0] = g.reader(i, "attn", previous, da[:, i])
        m = previous + gate[:, i, :, None] * ao[:, i, None, :]
        w = g.weight(i, "mlp.gate", ids[:, i])
        gradients[:, i, 1] = g.reader(i, "mlp", m, w[:, 0] - w[:, 1])
    # [case, injection layer, reader layer, reader kind]. Keep signs for inspection.
    response = flat_response(x, gradients)
    continuous = np.abs(response[:, :, :, 0])
    router = np.abs(response[:, :, :, 1]) / (gaps[:, None, :] + scale[:, None, :])

    def weight(y):
        total = y.sum(axis=-1)
        return total / (total.mean(axis=1, keepdims=True) + total + 1e-8)

    return response, gradients, 1 + weight(continuous) + weight(router)


def flat_response(x, gradients):
    n, layers = x.shape[:2]
    if gradients.shape != (n, layers, 2, *x.shape[2:]):
        raise ValueError("incompatible gradients")
    dots = x.reshape(n, layers, -1) @ gradients.reshape(n, 2 * layers, -1).swapaxes(
        1, 2
    )
    return (
        dots.reshape(n, layers, layers, 2)
        * np.triu(np.ones((layers, layers), dtype=np.float32), 1)[None, :, :, None]
    )


def paired(f):
    # [world, variant, layer, stream, D]. Keep token labels out of this calculation.
    h = f["residual"]
    a, p, n, c, r, d, missing, cf = [h[:, j] for j in range(len(MODES))]
    contrast = (c - a) - (cf - r)
    nuisance = np.stack([p - a, n - a, d - a, cf - r], axis=1)
    # How far did actual downstream readers move on this pair? Include 8/9 routing gaps.
    read = f["read"]
    displacement = np.linalg.norm(unit(read[:, 3]) - unit(read[:, 0]), axis=-1).mean(-1)
    gaps = f["margin"][:, 0]
    near = 1 / (1 + gaps / np.maximum(np.median(gaps, axis=1, keepdims=True), 1e-6))
    response = displacement * (1 + near)
    tail = np.cumsum(response[:, ::-1], axis=1)[:, ::-1] - response
    w = 1 + tail / np.maximum(
        1, np.arange(response.shape[-1] - 1, -1, -1, dtype=np.float32)
    )
    return (
        unit(contrast) * np.sqrt(w[..., None, None]),
        nuisance,
        a,
        read[:, 0],
        f["routed"][:, 0],
        w,
    )


def orth(x):
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    return u[:, s > max(1e-6, s[0] * 1e-5)]


def span_energy(a, q):
    return float(np.sum((a @ q) ** 2) / max(1e-12, np.sum(a * a)))


def faculty_space(x, labels, rank):
    bases = {}
    covs = {}
    stats = {}
    for label in np.unique(labels):
        values = flat(x[labels == label])
        c = values.T @ values / max(1, len(values))
        v, q = top(c, rank)
        if v[0] < 1e-10:
            raise ValueError(f"No contrast for {label}")
        q = q[:, v > v[0] * 1e-5]
        bases[str(label)] = q
        covs[str(label)] = c
        stats[str(label)] = dict(
            participation=float(np.trace(c) ** 2 / np.sum(c * c)),
            energy=span_energy(values, q),
        )
    common = sum(q @ q.T for q in bases.values()) / len(bases)
    union = sum(covs.values()) / len(covs)
    return bases, common, union, stats


def analyze(x, noise, states, reads, writes, labels, rank=16, seed=173):
    """Protect a low-dimensional contrast span, complete its complement by state energy."""
    d = x.shape[-1]
    # For exclusion, learn each span on that faculty alone. The pooled nuisance
    # shrinkage used in the deployed representation must not see a held-out sample.
    raw_x = x
    independent = {}
    for label in np.unique(labels):
        values = flat(raw_x[labels == label])
        v, q = top(values.T @ values, rank)
        independent[str(label)] = q[:, v > max(1e-10, v[0] * 1e-5)]
    nuisance = top(noise, min(rank, d // 4))[1]
    # Ridge shrinkage of nuisance directions, avoiding irreversible deletion of overlapping skills.
    x = x - 0.9 * (x @ nuisance) @ nuisance.T
    spaces, common, union, stats = faculty_space(x, labels, rank)
    pca = top(states)[1]

    def complete(c, k):
        v, q = top(c, k)
        q = q[:, v > max(1e-10, v[0] * 1e-5)]
        # Diagonal regularizer stabilizes near-null directions in the pilot.
        return top(states + q @ q.T + np.diag(np.diag(states)) * 0.01)[1]

    rng = np.random.default_rng(seed)
    shuffled = faculty_space(x, rng.permutation(labels), rank)[1]
    bases = {
        "shared": complete(common, rank),
        "union": complete(union, rank * len(spaces)),
        "pca": pca,
        "reverse": pca[:, ::-1],
        "random": np.linalg.qr(rng.standard_normal((d, d), dtype=np.float32))[0],
        "shuffled": complete(shuffled, rank),
        "writer": top(writes)[1],
        "reader": top(reads)[1],
    }
    angles = {}
    for a, b in itertools.combinations(spaces, 2):
        s = np.linalg.svd(spaces[a].T @ spaces[b], compute_uv=False)
        angles[a + "/" + b] = np.degrees(np.arccos(s.clip(0, 1))).tolist()
    all_rank = orth(np.concatenate(list(spaces.values()), axis=1)).shape[1]
    for label, q in spaces.items():
        other = orth(
            np.concatenate([v for k, v in spaces.items() if k != label], axis=1)
        )
        excluded = orth(
            np.concatenate([v for k, v in independent.items() if k != label], axis=1)
        )
        points = flat(raw_x[labels == label])
        stats[label].update(
            incremental_rank=all_rank - other.shape[1],
            leave_out_energy=span_energy(points, excluded),
            leave_out_rank=excluded.shape[1],
            random_equal_rank=span_energy(
                points, bases["random"][:, : excluded.shape[1]]
            ),
        )
    return bases, spaces, dict(faculties=stats, union_rank=all_rank, angles_deg=angles)


def discover(folder, rank=16, layerwise=False):
    folder = Path(folder)
    meta = load(folder / "index.json")
    key = digest(
        [
            sha(folder / "index.json"),
            source(HERE / "geometry_lab.py", HERE / "capture.py", MICROSCOPE),
            rank,
            layerwise,
        ]
    )
    dest = OUT / "bases" / key[:16]
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "report.json").exists():
        report = load(dest / "report.json")
        if report["key"] != key or any(
            sha(dest / name) != h for name, h in report["files"].items()
        ):
            raise ValueError("corrupt decomposition")
        return dest
    labels = []
    for f in traces(folder):
        x, n, h, r, y, w = paired(f)
        if x.shape[-1] == 2048:
            response, r, factor = direct_paths(f, unit(x))
            np.save(dest / f"sensitivity-{len(labels)}.npy", response)
            w *= factor
            x *= np.sqrt(factor[..., None, None])
            y = np.stack([y, f["shared"][:, 0], f["attention"][:, 0]], axis=2)
        if not labels:
            d = x.shape[-1]
            covs = np.zeros((4, d, d), np.float32)
        for c, u in zip(covs, (n, h, r, y), strict=True):
            c += gram(u) * len(x)
        np.save(dest / f"contrast-{len(labels)}.npy", x)
        np.save(dest / f"weight-{len(labels)}.npy", w)
        labels.extend(f["labels"].tolist())
        del x, n, h, r, y
    if set(labels) != set(FACULTIES):
        raise ValueError("ten faculties required")
    labels = np.asarray(labels)
    covs /= len(labels)
    np.save(dest / "covariances.npy", covs)
    chunks = [
        np.load(p, mmap_mode="r")
        for p in sorted(
            dest.glob("contrast-*.npy"), key=lambda p: int(p.stem.split("-")[1])
        )
    ]
    x = np.concatenate(chunks)
    bases, spaces, stats = analyze(x, *covs, labels, rank)
    files = {}

    def store(name, arr):
        p = dest / (name + ".npy")
        np.save(p, arr)
        files[p.name] = sha(p)

    for name, q in bases.items():
        store(name, q)
    for name, q in spaces.items():
        store("faculty-" + name, q)
    if layerwise:
        # A common low-energy prior plus a separate faculty union for each layer.
        nuisance = top(covs[0], rank)[1]
        for i in range(40):
            xi = flat(x[:, i])
            xi = xi - 0.9 * (xi @ nuisance) @ nuisance.T
            store(f"layer-{i}", top(covs[1] + gram(xi))[1])
    save(
        dest / "report.json",
        dict(
            key=key,
            identity=meta["identity"],
            precision=meta.get("precision", "bf16"),
            provisional=meta.get("provisional", False),
            parent=meta["parent"],
            baseline=meta["baseline"],
            samples=len(x),
            rank=rank,
            files=files,
            diagnostics=stats,
            discovery=meta["key"],
            covariances=sha(dest / "covariances.npy"),
        ),
    )
    return dest


def matrix(root, name):
    root = Path(root)
    meta = load(root / "report.json")
    path = root / (name + ".npy")
    if meta["files"][path.name] != sha(path):
        raise ValueError("basis checksum mismatch")
    return np.load(path, mmap_mode="r")


def transfer(root, development):
    meta = load(Path(root) / "report.json")
    dev = load(Path(development) / "index.json")
    if any(meta[k] != dev[k] for k in ("identity", "baseline", "parent")):
        raise ValueError("unmatched development")
    result = {}
    for f in traces(development, "development"):
        contrasts = paired(f)[0]
        labels = f["labels"]
        for label in np.unique(labels):
            q = matrix(root, "faculty-" + label)
            value = span_energy(flat(contrasts[labels == label]), q)
            result.setdefault(str(label), []).append(value)
    return {label: float(np.mean(v)) for label, v in result.items()}
