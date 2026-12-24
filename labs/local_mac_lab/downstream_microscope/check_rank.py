"""Test sensitivity of the previous 1024-position L12 rank to outliers."""

from geometry import HERE, tensor, np, json


def analyze(y):
    scale = np.linalg.norm(y, axis=1)
    rows = {}
    uniq = np.unique(y, axis=0)
    for k, x in [
        ("raw", y),
        ("unit", y / np.maximum(scale[:, None], 1e-10)),
        ("unique", uniq),
        (
            "unique_unit",
            uniq / np.maximum(np.linalg.norm(uniq, axis=1, keepdims=True), 1e-10),
        ),
        ("trim_top_percent", y[scale < np.quantile(scale, 0.99)]),
    ]:
        vals = np.linalg.eigvalsh(x @ x.T)[::-1]
        frac = np.cumsum(np.maximum(vals, 0)) / np.maximum(vals, 0).sum()
        rows[k] = dict(
            n=len(x),
            r90=int(np.searchsorted(frac, 0.9) + 1),
            rank1=float(frac[0]),
            rank128=float(frac[127]),
        )
    rows["top10_energy"] = float(np.sort(scale**2)[-10:].sum() / (scale**2).sum())
    rows["top10_indices"] = scale.argsort()[-10:].tolist()
    rows["top10_unique"] = len(np.unique(y[scale.argsort()[-10:]], axis=0))
    return rows


if __name__ == "__main__":
    p = HERE.parent / "pillar2_lab/out/cache_raw_40l_covs.safetensors"
    y = tensor(p, "nl.L12.Y_moe").astype(np.float64)
    result = {
        k: analyze(x) for k, x in zip(("original", "second_half"), np.split(y, 2))
    }
    # A local rank is an in-sample ceiling. Test overlap on genuinely different
    # vectors without using the PCA directions as replacement weights.
    a, b = np.split(y, 2)
    _, ind = np.unique(y, axis=0, return_index=True)
    b = y[ind[ind >= len(a)]]
    eig, u = np.linalg.eigh(a @ a.T)
    q = a.T @ u[:, -128:] / np.sqrt(eig[-128:])
    c = np.load(HERE / "cache/coordinates12.npz")
    bases = dict(np.load(HERE / "cache/basis12.npz"))
    bases.update(writer=c["writer"], pca_reference=q)
    projections = {k: (v, v) for k, v in bases.items()}
    projections["translated"] = (c["encoder"], c["decoder"])
    agg = np.load(HERE / "cache/aggregate12.npz")
    for label in ("stories_code", "chat_multi"):
        e, d, p = [agg[label + "_" + k] for k in "EDP"]
        projections[label] = (e, d)
        projections[label + "_pca"] = (p, p)
    result["novel_rows"] = len(b)
    result["energy_retained"] = {
        k: float(1 - ((b - b @ e @ d.T) ** 2).sum() / (b * b).sum())
        for k, (e, d) in projections.items()
    }
    dest = HERE / "L12_rank.json"
    dest.write_text(json.dumps(result, indent=2))
    print(dest.read_text())
