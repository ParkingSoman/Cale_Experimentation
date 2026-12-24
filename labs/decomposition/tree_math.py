"""Continuous sibling geometry. Inputs are native per-branch firing tables, never labels."""

from dataclasses import dataclass
import numpy as np
from scipy.special import expit
from scipy.linalg import solve

EPS = 1e-20
WIDTHS = (448, 384, 256, 128)


def norm(x, axis=-1):
    return np.sqrt(np.maximum(np.sum(x * x, axis=axis), EPS))


def unit(x):
    return x / norm(x)[:, None]


def scaled(x):
    return x / norm(x, 0)


def act(g, u):
    return g * expit(g) * u


def spd(a, b, ridge=0.15):
    m = a.copy()
    m.flat[:: len(a) + 1] += ridge
    return solve(m, b, assume_a="pos", check_finite=False)


@dataclass
class Atlas:
    scale: np.ndarray
    corr: np.ndarray
    opening: np.ndarray
    veto: np.ndarray
    family: np.ndarray
    rivals: np.ndarray
    weak: np.ndarray
    quadrant: np.ndarray
    mass: np.ndarray


def relationships(g, u, routes, parents, drive):
    # Each column is a product of two doors times that expert's actual routing weight.
    # drive contains directed parent-write x child-gate overlaps, in the mixed stream.
    a = act(g, u) * routes[:, None]
    size = norm(a, 0)
    z = a / size
    corr = z.T @ z
    pos = (g > 0).astype("f")
    rp = routes[:, None] * parents
    # Only positive push on open side counts as ancestry. Negative votes when shut
    # form an independent veto fingerprint. Compare scale-free distributions.
    opening = np.maximum((pos.T @ rp) * drive, 0)
    veto = np.maximum(-((1 - pos).T @ rp) * drive, 0)
    shared = unit(opening)
    shared = shared @ shared.T
    neg = unit(veto)
    family = (shared + neg @ neg.T) * 0.5
    p = scaled(np.maximum(g, 0))
    m = scaled(np.maximum(-g, 0))
    opp = p.T @ m
    rivals = shared * (opp + opp.T) * 0.5
    # Q3 is recorded separately. Both closed quadrants are protected together
    # by 'weak' because negating up and down swaps Q3 and Q4 without changing y.
    q3 = z * ((g < 0) & (u < 0))
    q4 = z * ((g < 0) & (u >= 0))
    weak = q3.T @ q3 + q4.T @ q4
    mass = np.sum(z * z * pos, axis=0)
    return Atlas(size, corr, opening, veto, family, rivals, weak, q3.T @ q3, mass)


def kernel(atlas, kind):
    if kind in ("generic", "magnitude", "energy", "plain"):
        return atlas.corr
    f = atlas.family
    if kind == "shuffled":
        f = np.roll(f, 1, (0, 1))
    # Schur product is a Gram of 'firing times family'. Retains full connectivity.
    k = atlas.corr * (1 + f) * 0.5
    if kind == "weak":
        k = k + atlas.weak
    if kind == "q3":
        k = k + atlas.quadrant
    return k


def importance(atlas, ids, write, kind, readers=None):
    y = write * atlas.scale[ids, None]
    e = (y * y).sum(1)
    if kind == "energy":
        return e
    sub = np.ix_(ids, ids)
    c = atlas.corr[sub]
    fam = atlas.family[sub]
    if kind == "shuffled":
        fam = np.roll(atlas.family, 1, (0, 1))[sub]
    twins = (c * c) * fam
    np.fill_diagonal(twins, 0)
    # An opposed gate counts only if the same opening parent is available.
    rivals = atlas.rivals[sub]
    if kind == "shuffled":
        rivals = np.roll(atlas.rivals, 1, (0, 1))[sub]
    np.fill_diagonal(rivals, 0)
    redundancy = np.sum(twins + rivals**2, axis=1)
    if kind in ("weak", "q3"):
        e = e * (1 + np.diag(atlas.weak if kind == "weak" else atlas.quadrant)[ids])
    if readers is not None and kind in ("reader", "ancestry"):
        effect = np.sum((y @ readers.T) ** 2, 1)
        e = np.sqrt(e * effect)
    return e / (1 + redundancy)


def collapse(
    atlas,
    write,
    width,
    kind="family",
    readers=None,
    forced=None,
    mag=None,
    one=False,
    ridge=0.15,
):
    """A survivor inherits changes to its outgoing writes before the next eviction."""
    ids = np.arange(len(write))
    w = write
    history = []
    kernel0 = kernel(atlas, kind)
    ladder = [width] if one else [t for t in WIDTHS if width <= t < len(write)]
    if not ladder or ladder[-1] != width:
        ladder.append(width)
    for index, target in enumerate(ladder):
        if target == len(ids):
            continue
        if forced is not None:
            k = np.nonzero(np.isin(ids, forced[index]))[0]
        else:
            score = (
                mag[ids]
                if kind == "magnitude"
                else importance(atlas, ids, w, kind, readers)
            )
            k = np.sort(np.argsort(-score, kind="stable")[:target])
        if len(k) != target:
            raise ValueError("invalid nested keep list")
        d = np.setdiff1d(np.arange(len(w)), k)
        ki, di = ids[k], ids[d]
        if kind in ("delete", "magnitude", "energy"):
            w = w[k]
        else:
            b = spd(kernel0[np.ix_(ki, ki)], kernel0[np.ix_(ki, di)], ridge)
            b *= atlas.scale[di][None, :] / atlas.scale[ki, None]
            w = w[k] + b @ w[d]
        ids = ki
        history.append(ids.copy())
    return ids, w, history


def broadcast(atlas, keep, activations, parents, write, kind="broadcast", ridge=0.15):
    """Split positive support across actual upstream channels. Then solve only the remainder.
    Inputs include routing, shape N x C. Returns deltas on both sets of writes.
    """
    drop = np.setdiff1d(np.arange(len(write)), keep)
    a = activations / atlas.scale
    parent_scale = norm(parents, 0)
    p = parents / parent_scale
    votes = atlas.opening[drop].T
    shares = votes / np.maximum(votes.sum(0), EPS)
    # Conditional broadcast amplitude is measured, rather than copying a ReLU slope into SiLU.
    broad = p @ shares
    den = (broad * broad).sum(0)
    amp = (broad * a[:, drop]).sum(0) / (
        den + ridge * np.maximum((shares * shares).sum(0), EPS)
    )
    kk = atlas.corr[np.ix_(keep, keep)]
    kd = atlas.corr[np.ix_(keep, drop)]
    if kind == "split":
        coverage = np.sum(kd * spd(kk, kd, ridge), 0)
        amp *= 1 - np.clip(coverage, 0, 1)
    beta = shares * amp
    leftover = kd - (a[:, keep].T @ p) @ beta
    b = spd(kk, leftover, ridge)
    missing = write[drop] * atlas.scale[drop, None]
    dp = (beta @ missing) / parent_scale[:, None]
    dw = (b @ missing) / atlas.scale[keep, None]
    return write[keep] + dw, dp, b


def broaden(atlas, keep, g, u, w, gate, up, x, route, weight=0.15):
    """Single coupled read correction using the remaining error and both door derivatives."""
    a = act(g, u)
    pred = a[:, keep] @ w[0]
    err = a @ w[1] - pred
    wk = w[0]
    # Split residual responsibility via the Gram of surviving writes.
    scale = norm(wk)
    wn = wk / scale[:, None]
    demand = spd(wn @ wn.T, wn @ err.T, weight).T / scale
    s = expit(g[:, keep])
    du = g[:, keep] * s
    dg = u[:, keep] * s * (1 + g[:, keep] * (1 - s))

    # Diagonal per-unit preconditioner normalised in read coordinates.
    def shift(der, base):
        d = der * route[:, None]
        delta = ((d * demand * route[:, None]).T @ x) / np.maximum(
            (d * d).sum(0)[:, None], EPS
        )
        delta /= np.maximum((x * x).mean(), EPS)
        return base + delta / np.maximum(1, norm(delta) / (0.1 * norm(base)))[:, None]

    return shift(dg, gate[keep]), shift(du, up[keep])
