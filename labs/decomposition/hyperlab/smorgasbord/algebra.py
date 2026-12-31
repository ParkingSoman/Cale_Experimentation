"""Pure-CPU Programmable Neuron Algebra, Accordion Allocation & fMRI Overlap Atlas."""
from __future__ import annotations

import hashlib
from typing import Dict, List, Sequence, Tuple

import numpy as np


def normalize_scores(scores_40: np.ndarray, mode: str = "l1") -> np.ndarray:
    """Per-layer non-negative normalization of `(L, E, C)` neuron scores."""
    x = np.maximum(np.asarray(scores_40, dtype=np.float64), 0.0)
    assert x.ndim == 3, f"Expected (L, E, C), got {x.shape}"
    assert np.isfinite(x).all(), "Non-finite entries in neuron scores"
    if mode == "l1":
        denom = x.sum(axis=(1, 2), keepdims=True)
    elif mode == "rms":
        denom = np.sqrt(np.mean(x * x, axis=(1, 2), keepdims=True))
    else:
        raise ValueError(f"Unknown norm mode: {mode}")
    safe = np.where(denom > 1e-18, denom, 1.0)
    out = np.where(denom > 1e-18, x / safe, 0.0)
    return out.astype(np.float64)


def combine_scores(
    terms: Sequence[Tuple[np.ndarray, float]],
    *,
    norm_mode: str = "l1",
    clamp_zero: bool = True,
) -> np.ndarray:
    """Programmable linear + negative neuron algebra: `sum_i w_i * norm(S_i)`.

    Supports addition (`w_i > 0`), blending, and negative programming / subtraction (`w_i < 0`).
    """
    assert len(terms) > 0, "Need at least one score term"
    acc = np.zeros_like(terms[0][0], dtype=np.float64)
    for arr, weight in terms:
        acc += float(weight) * normalize_scores(arr, mode=norm_mode)
    if clamp_zero:
        acc = np.maximum(acc, 0.0)
    return acc.astype(np.float32)


def allocate_accordion_layers(
    scores_40: np.ndarray,
    total_channels: int,
    *,
    mode: str = "flat",
    power: float = 0.75,
    floor: int = 0,
    min_layer_ch: int = 0,
) -> np.ndarray:
    """Compute exact `(L,)` integer channel counts summing strictly to `total_channels`.

    Modes:
      - `flat`: uniform channels per layer (exact remainder spread evenly).
      - `adaptive_pow`: allocates channels proportionally to each layer's top-k pullback
        energy concentration `sum(score_l)^power`, stretching active layers and collapsing
        idle layers while respecting `[max(E*floor, min_layer_ch), E*C]`.
    """
    sc = np.maximum(np.asarray(scores_40, dtype=np.float64), 0.0)
    L, E, C = sc.shape
    max_per_l = E * C
    tot = int(total_channels)
    assert 0 <= tot <= L * max_per_l, f"total_channels={tot} out of [0, {L * max_per_l}]"
    if tot == 0:
        return np.zeros(L, dtype=np.int64)

    lo_l = max(E * int(floor), int(min_layer_ch))
    assert L * lo_l <= tot, f"Floor {L}*{lo_l}={L * lo_l} exceeds total_channels={tot}"

    if mode == "flat":
        base = np.full(L, tot // L, dtype=np.int64)
        rem = tot - int(base.sum())
        if rem > 0:
            # Spread remainder across middle layers symmetrically
            order = np.argsort(np.abs(np.arange(L) - (L - 1) / 2.0))
            base[order[:rem]] += 1
        assert int(base.sum()) == tot
        return base

    if mode == "adaptive_pow":
        # Measure each layer's concentration in its top 1% of channels (robust to layer scale)
        k_probe = max(1, min(max_per_l, max(tot // L, 256)))
        layer_mass = np.zeros(L, dtype=np.float64)
        for l in range(L):
            flat = sc[l].ravel()
            tot_l = float(flat.sum())
            if tot_l <= 1e-18:
                layer_mass[l] = 0.0
            else:
                # Use peak-to-mean concentration + total layer energy
                top_vals = np.partition(flat, -k_probe)[-k_probe:]
                top_share = float(top_vals.sum()) / tot_l
                # Blend normalized total energy with concentration so high-impact layers expand
                layer_mass[l] = (tot_l ** 0.5) * (0.25 + top_share)
        if layer_mass.sum() <= 1e-18:
            weights = np.ones(L, dtype=np.float64) / L
        else:
            w = np.power(np.maximum(layer_mass, 1e-12), float(power))
            weights = w / w.sum()

        alloc = np.full(L, lo_l, dtype=np.int64)
        rem = tot - int(alloc.sum())
        # Iterative capped proportional fill
        for _ in range(8):
            if rem <= 0:
                break
            cap = max_per_l - alloc
            active = cap > 0
            if not active.any():
                break
            w_act = np.where(active, weights, 0.0)
            if w_act.sum() <= 1e-18:
                w_act = active.astype(np.float64)
            w_act = w_act / w_act.sum()
            raw = rem * w_act
            add = np.minimum(np.floor(raw).astype(np.int64), cap)
            alloc += add
            rem = tot - int(alloc.sum())
            if add.sum() == 0:
                # Assign remaining unit channels by largest fractional remainder
                frac = np.where(cap > 0, raw - np.floor(raw), -1.0)
                top_l = np.argsort(-frac)[:rem]
                for l_idx in top_l:
                    if alloc[l_idx] < max_per_l and rem > 0:
                        alloc[l_idx] += 1
                        rem -= 1
                break
        assert int(alloc.sum()) == tot, (int(alloc.sum()), tot)
        assert (alloc >= lo_l).all() and (alloc <= max_per_l).all()
        return alloc

    raise ValueError(f"Unknown layer allocation mode: {mode}")


def select_accordion_mask(
    scores_40: np.ndarray,
    ch_per_layer: Sequence[int],
    *,
    floor: int = 0,
    rng_seed: int | None = None,
) -> np.ndarray:
    """Build exact `(L, E, C)` bool `drop_mask` (`True` = deleted) honoring `ch_per_layer` and `floor`.

    Supports `floor=0` (dead experts vanish), `ch_per_layer[l]=0` (empty layer), and optional
    `rng_seed` for matched-budget random controls!
    """
    sc = np.asarray(scores_40, dtype=np.float32)
    L, E, C = sc.shape
    ch_arr = np.asarray(ch_per_layer, dtype=np.int64)
    assert len(ch_arr) == L
    f = int(floor)
    drop = np.ones((L, E, C), dtype=bool)
    rows = np.arange(E)[:, None]
    rng = np.random.default_rng(rng_seed) if rng_seed is not None else None

    for l in range(L):
        k_l = int(ch_arr[l])
        if k_l == 0:
            continue
        assert E * f <= k_l <= E * C, f"Layer {l} budget {k_l} out of [{E * f}, {E * C}]"
        sl = rng.random((E, C), dtype=np.float32) if rng is not None else sc[l]
        if f > 0:
            top_f = np.argpartition(sl, -f, axis=1)[:, -f:]
            drop[l, rows, top_f] = False
        rem = k_l - E * f
        if rem > 0:
            avail = np.where(drop[l], sl, -np.inf).ravel()
            if rem >= avail.size:
                drop[l] = False
            else:
                pick = np.argpartition(avail, -rem)[-rem:]
                df = drop[l].ravel()
                df[pick] = False
                drop[l] = df.reshape(E, C)
    assert int((~drop).sum()) == int(ch_arr.sum())
    return drop


def mask_sha256(drop_mask: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(drop_mask, dtype=bool).tobytes()).hexdigest()


def compute_overlap_atlas(masks: Dict[str, np.ndarray]) -> Dict[str, object]:
    """Compute pairwise Jaccard overlap, conditional recall, live-expert counts, and 40L depth profiles."""
    names = sorted(masks.keys())
    packed: Dict[str, np.ndarray] = {}
    jaccard: Dict[str, Dict[str, float]] = {a: {} for a in names}
    shared_pct: Dict[str, Dict[str, float]] = {a: {} for a in names}
    layer_profiles: Dict[str, List[int]] = {}
    expert_stats: Dict[str, Dict[str, float]] = {}

    for i, a in enumerate(names):
        ka = ~np.asarray(masks[a], dtype=bool)
        bits = np.ascontiguousarray(np.packbits(ka, axis=2))
        if bits.shape[2] % 8 == 0:
            bits = bits.view(np.uint64)
        packed[a] = bits
        widths = np.bitwise_count(bits).sum(axis=2)
        tot_a = int(widths.sum())
        layer_profiles[a] = widths.sum(axis=1).tolist()
        live_per_l = np.count_nonzero(widths, axis=1)
        expert_stats[a] = dict(
            total_kept=tot_a,
            kept_pct=round(100.0 * tot_a / ka.size, 4),
            mean_live_experts=round(float(live_per_l.mean()), 2),
            min_live_experts=int(live_per_l.min()),
            max_live_experts=int(live_per_l.max()),
        )
        # The intersection is symmetric. The share of each model retained is directional.
        for b in names[:i + 1]:
            tot_b = int(expert_stats[b]["total_kept"])
            if a == b:
                inter = union = tot_a
            elif ka.shape == np.shape(masks[b]):
                inter = int(np.bitwise_count(bits & packed[b]).sum())
                union = tot_a + tot_b - inter
            else:
                # Keep NumPy broadcasting for masks with singleton dimensions.
                kb = ~np.asarray(masks[b], dtype=bool)
                inter = int(np.count_nonzero(ka & kb))
                union = int(np.count_nonzero(ka | kb))
            jaccard[a][b] = jaccard[b][a] = round(100.0 * inter / max(union, 1), 2)
            shared_pct[a][b] = round(100.0 * inter / max(tot_a, 1), 2)
            shared_pct[b][a] = round(100.0 * inter / max(tot_b, 1), 2)

    return dict(
        names=names,
        jaccard_pct=jaccard,
        shared_pct=shared_pct,
        layer_profiles=layer_profiles,
        expert_stats=expert_stats,
    )
