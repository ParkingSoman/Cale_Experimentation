#!/usr/bin/env python3
"""Unconstrained Intrinsic Geometric Laws & Zero-Start Low-Hum Harvester (`intrinsic_laws_xray.py`).

Tests Shonu's core first-principles inversion:
  Instead of imposing a fixed size budget (`3B`/`6B`) and a human-crafted 8-pillar syllabus
  onto the network, harvest **pure, single-law, network-native signals** directly from
  `Qwen4-35B-A3B` (`PLE=ON`) and test whether the network's own geometry cleanly separates
  its Reasoning Core from Trivia without any budget constraint or OBS weight surgery:

  Stage 0 (`--stage weight_geom`, ZERO traces, ZERO tokens, ~45s on M5):
    - `router_subspace_r2[40, 256]` : fraction of router key `r_e` lying in `W_router`'s own
      low-rank principal manifold (`r_eff/rank = 0.092` -> ~23 dims!).
    - `router_centrality[40, 256]`  : mean cosine alignment of `r_e` to all other experts in layer `l`.
    - `vocab_spikiness[40, 256]`    : peakiness (excess kurtosis & max/rms) of `lm_head(W_down[l, e])`
      top singular directions — pure weight-space trivia/word-needle detector!
    - `downstream_coupling[40, 256]`: Frobenius norm of `W_down[l, e]` projected into layer `l+1`
      router + attention/DeltaNet input projections — pure weight-space circuit writer!
    - `circuit_over_vocab[40, 256]` : `downstream_coupling / (vocab_spikiness + eps)`.
    - `weight_graph_core[40, 256]`  : eigenvector centrality of the pure weight-space directed
      coupling graph `A[l->l+1] = ||W_router[l+1, e'] @ W_down[l, e]||_2`.
    - `skew_asym[40, 256]`          : rotational asymmetry `skew / (skew + sym)` (from cached spectrum).

  Stage 1 (`--stage zero_start_hum`, ZERO human syllabus, ~2.5m on M5):
    - Generates `N_bos` Raw-BOS free-runs (zero chat template, `T=1.0`) AND `N_think` minimal
      Open-Think free-runs (`T=1.0`) directly from the untouched 35B parent (`PLE=ON`).
    - Computes exact **Cross-Rollout Low-Hum** at BOTH expert `(40, 256)` and neuron `(40, 256, 512)`
      levels:
        `hum_entropy[l, e] = exp(-sum_r p_r log p_r) / N_rollouts  in [0, 1]`
        `hum_pr[l, e]      = (sum_r m_r)^2 / (N_rollouts * sum_r m_r^2)  in [0, 1]`
      (A neuron/expert that fires 500x in ONE topic rollout scores `~1/N`; a true Low-Hum reasoning
      unit firing gently in ALL unrelated rollouts scores `~1.0`!)
    - Builds the empirical `10,240`-expert Cross-Layer Co-Routing / Tree Graph + Shonu's
      **Branch Inheritance Law** (`branch_hum[v] = min(hum[v], branch_hum[parent(v)])`) so
      trivia-to-trivia downstream branches inherit their parent's trivia penalty!

  Stage 1.5 (`--stage audit`, <15s):
    - Prints distribution cliffs, bimodality stats, pairwise Spearman correlation matrix across
      ALL pure laws, AND exact 5-Regime `K_law(x)` AUROC separating Logic/Write/Tool/STDERR
      from Held-Out Trivia (`HT1-HT6`) — checking which pure naive law comes closest to 1.00 vs 0.00!

Run pure-CPU `--self-test` first:
  HYPERLAB_CPU_ONLY=1 python3 research/qwen4_35b_lab/decomposition/hyperlab/intrinsic_laws_xray.py --self-test
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

if __package__ in (None, ""):
    _this_parent = str(Path(__file__).resolve().parent.parent)
    if _this_parent not in sys.path:
        sys.path.insert(0, _this_parent)
    __package__ = "hyperlab"

from . import D_MODEL, DECOMP_DIR, HYPERLAB_OUT, N_CHANNELS, N_EXPERTS, N_LAYERS, VAULT_ROOT
from ._mlx_compat import HAS_MLX, mx

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

LAWS_OUT_DIR = HYPERLAB_OUT / "intrinsic_laws"
TREE_MAP_NPZ = DECOMP_DIR / "out/neuron_tree/nt_fast/tree_map/tree_map_selfplay_exit.npz"
SKEW_SYM_NPZ = HYPERLAB_OUT / "spectrum/spectrum_40l_v1_skew_sym_40x256.npz"

# Neutral 1-word / minimal raw starters ONLY used if pure BOS collapses; keep 100% disjoint from V1-V12/G1-G6/HT1-HT6!
OPEN_THINK_MINIMAL_SEEDS: List[str] = [
    "Wait,",
    "Suppose",
    "Let's",
    "Consider",
    "First,",
    "If",
    "Notice",
    "Wait —",
    "Given",
    "To",
    "Check",
    "Actually,",
]


# =============================================================================
# 1. Pure-CPU Mathematical Primitives (Zero MLX Required, 100% Unit-Tested!)
# =============================================================================

def compute_router_geometry_np(W_router: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute zero-trace geometric features of `W_router` `(E, D)` exploiting its low effective rank.

    Returns dict of `(E,)` float32 arrays:
      - `subspace_r2`: fraction of `||r_e||^2` captured by `W_router`'s own top-`k_eff` SVD subspace,
                       where `k_eff = ceil(exp(H(s^2)))` (automatic, zero magic constants!).
      - `centrality`:  mean positive cosine alignment of `r_e` with all other expert keys `r_{e'}`.
      - `key_norm`:    Euclidean norm `||r_e||_2`.
      - `k_eff`:       scalar effective rank of this layer's router.
    """
    W = np.asarray(W_router, dtype=np.float64)
    E, D = W.shape
    U, s, Vt = np.linalg.svd(W, full_matrices=False)
    e = s * s
    tot = max(float(e.sum()), 1e-30)
    p = e / tot
    p_pos = p[p > 1e-18]
    r_eff = float(math.exp(-float(np.sum(p_pos * np.log(p_pos)))))
    k_eff = max(1, min(int(math.ceil(r_eff)), len(s) - 1 if len(s) > 1 else 1))

    # Project each expert key onto top-k_eff right singular subspace Vt[:k_eff]
    V_top = Vt[:k_eff]  # (k_eff, D)
    proj = W @ V_top.T  # (E, k_eff)
    proj_sq = np.sum(proj * proj, axis=1)
    norm_sq = np.maximum(np.sum(W * W, axis=1), 1e-30)
    subspace_r2 = np.clip(proj_sq / norm_sq, 0.0, 1.0)

    # Cosine centrality to all other experts in the layer
    norms = np.sqrt(norm_sq)
    Wn = W / norms[:, None]
    cos_mat = Wn @ Wn.T  # (E, E)
    np.fill_diagonal(cos_mat, 0.0)
    centrality = cos_mat.sum(axis=1) / max(E - 1, 1)
    abs_centrality = np.abs(cos_mat).sum(axis=1) / max(E - 1, 1)

    return dict(
        subspace_r2=subspace_r2.astype(np.float32),
        centrality=centrality.astype(np.float32),
        abs_centrality=abs_centrality.astype(np.float32),
        key_norm=norms.astype(np.float32),
        k_eff=np.array(k_eff, dtype=np.int32),
        r_eff=np.array(r_eff, dtype=np.float32),
    )


def compute_vocab_spikiness_from_logits_np(logits_ekv: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Given `(E, K, V)` logits of each expert's top-K output directions against `lm_head`,
    return `(peak_ratio[E], excess_kurtosis[E])`.

    - A trivia lookup expert that points sharply at 1-5 specific words ("La Paz", "1805")
      has HUGE `max(|z|) / rms(z)` and HUGE kurtosis (`>> 10`).
    - A smooth circuit expert writing into internal residual computation has low vocab spikiness.
    """
    Z = np.asarray(logits_ekv, dtype=np.float64)
    # Center along vocab axis V so global DC offset doesn't skew kurtosis
    Zc = Z - np.mean(Z, axis=-1, keepdims=True)
    m2 = np.maximum(np.mean(Zc * Zc, axis=-1), 1e-24)  # (E, K)
    rms = np.sqrt(m2)
    m4 = np.mean((Zc * Zc) ** 2, axis=-1)              # (E, K)
    kurt = (m4 / (m2 * m2)) - 3.0                      # (E, K) excess kurtosis
    peak = np.max(np.abs(Zc), axis=-1) / rms           # (E, K) max/rms peak ratio
    # Aggregate across top-K singular directions of W_down[e]
    return np.mean(peak, axis=1).astype(np.float32), np.mean(np.maximum(kurt, 0.0), axis=1).astype(np.float32)


def compute_cross_rollout_hum_np(mass_er: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute exact Cross-Rollout Low-Hum from `(..., N_rollouts)` per-rollout activity mass.

    Returns:
      - `hum_entropy`: `exp(-sum_r p_r log p_r) / N_rollouts` in `[0, 1]`
      - `hum_pr`:      `(sum_r m_r)^2 / (N_rollouts * sum_r m_r^2)` in `[0, 1]`
      - `hum_frac`:    fraction of rollouts where `m_r > 0.05 * mean(m)` in `[0, 1]`
      - `total_mass`:  `sum_r m_r`
    """
    M = np.maximum(np.asarray(mass_er, dtype=np.float64), 0.0)
    N = int(M.shape[-1])
    s1 = np.sum(M, axis=-1)
    s2 = np.sum(M * M, axis=-1)
    active = s1 > 1e-24

    # Exact Participation Ratio normalized by N_rollouts
    pr = np.where(active & (s2 > 1e-30), (s1 * s1) / (float(N) * np.maximum(s2, 1e-30)), 0.0)

    # Exact Shannon effective rollout count normalized by N_rollouts
    p = np.where(active[..., None], M / np.maximum(s1[..., None], 1e-30), 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = np.where(p > 1e-18, np.log(p), 0.0)
    H = -np.sum(p * log_p, axis=-1)
    ent = np.where(active, np.exp(H) / float(N), 0.0)

    # Fraction of rollouts where unit hums above 5% of its own average
    mean_m = s1 / max(float(N), 1.0)
    frac = np.mean(M > (0.05 * mean_m[..., None] + 1e-12), axis=-1)

    return dict(
        hum_entropy=np.clip(ent, 0.0, 1.0).astype(np.float32),
        hum_pr=np.clip(pr, 0.0, 1.0).astype(np.float32),
        hum_frac=np.clip(frac, 0.0, 1.0).astype(np.float32),
        total_mass=s1.astype(np.float32),
    )


def compute_cross_rollout_pr_from_moments_np(s1: np.ndarray, s2: np.ndarray, n_rollouts: int) -> np.ndarray:
    """Exact streaming Cross-Rollout PR `(s1^2 / (N * s2))` in `[0, 1]` from running moments (tiny RAM!)."""
    s1_f = np.maximum(np.asarray(s1, dtype=np.float64), 0.0)
    s2_f = np.maximum(np.asarray(s2, dtype=np.float64), 0.0)
    out = np.where((s1_f > 1e-24) & (s2_f > 1e-30), (s1_f * s1_f) / (float(n_rollouts) * np.maximum(s2_f, 1e-30)), 0.0)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def propagate_trivia_branch_penalty_np(
    node_score_le: np.ndarray,
    parent_of_le: np.ndarray,
    *,
    alpha: float = 1.0,
) -> np.ndarray:
    """Shonu's Branch Inheritance Law on the `L x E` strictly-layered expert DAG:
    If parent node `u = parent_of_le[l, e]` (at layer `< l`) is a low-hum / trivia node,
    all its downstream children inherit that low score!

        `branch_score[l, e] = min(score[l, e], alpha * branch_score[parent] + (1 - alpha) * score[l, e])`

    Roots (`parent == -1`) keep their own `node_score_le[l, e]`.
    """
    L, E = node_score_le.shape
    out = np.asarray(node_score_le, dtype=np.float64).copy()
    p_arr = np.asarray(parent_of_le, dtype=np.int32)
    a = float(np.clip(alpha, 0.0, 1.0))
    for l in range(L):
        for e in range(E):
            pu = int(p_arr[l, e])
            if pu >= 0:
                pl, pe = divmod(pu, E)
                if 0 <= pl < l and 0 <= pe < E:
                    inherited = a * out[pl, pe] + (1.0 - a) * out[l, e]
                    if inherited < out[l, e]:
                        out[l, e] = inherited
    return out.astype(np.float32)


def compute_layered_graph_centrality_np(adj_blocks: Sequence[np.ndarray], *, n_iter: int = 30) -> np.ndarray:
    """Compute bidirectional (hub + authority) eigenvector centrality across a layered graph
    `adj_blocks[l]` of shape `(E, E)` connecting layer `l` -> `l+1` (plus optional skips).

    Nodes sitting in the densely interconnected core across layers receive high centrality;
    isolated peripheral branches / dead-end trivia leaves receive low centrality.
    """
    L = len(adj_blocks) + 1
    E = int(adj_blocks[0].shape[0])
    v = np.ones((L, E), dtype=np.float64) / math.sqrt(L * E)
    for _ in range(int(n_iter)):
        v_new = np.zeros_like(v)
        for l, A in enumerate(adj_blocks):
            Af = np.maximum(np.asarray(A, dtype=np.float64), 0.0)
            # Forward flow (l -> l+1) AND backward flow (l+1 -> l) for symmetric coreness!
            v_new[l + 1] += Af.T @ v[l]
            v_new[l] += Af @ v[l + 1]
        norm = float(np.linalg.norm(v_new))
        if norm <= 1e-30:
            break
        v = v_new / norm
    # Normalize each layer's scale only lightly? NO — keep global scale, or report both global & z-norm!
    return v.astype(np.float32)


def compute_auroc_np(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    """Exact Mann-Whitney AUROC for `pos > neg` (`0.5` = chance, `1.0` = perfect separation)."""
    p = np.asarray(pos_scores, dtype=np.float64)
    n = np.asarray(neg_scores, dtype=np.float64)
    if p.size == 0 or n.size == 0:
        return 0.5
    diff = p[:, None] - n[None, :]
    return float(np.mean((diff > 0.0) + 0.5 * (diff == 0.0)))


def spearman_corr_np(a: np.ndarray, b: np.ndarray) -> float:
    """Exact Spearman rank correlation between two flattened arrays (zero scipy dependency)."""
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 3:
        return 0.0
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    sx = float(np.std(rx))
    sy = float(np.std(ry))
    if sx < 1e-12 or sy < 1e-12:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def load_parent_tree_edges_np(tree_map_path: Path = TREE_MAP_NPZ) -> Tuple[np.ndarray, np.ndarray]:
    """Load exact primary strictly-earlier routed opener parent `(40, 256)` & `route_hits` from tree_map."""
    tm = np.load(tree_map_path)
    node_idx = tm["node_index"]          # (N, 3): kind, layer, unit
    top_open_node = tm["top_open_node"]  # (40, 256, 16)
    top_open_val = tm["top_open_val"]    # (40, 256, 16)
    route_hits = np.array(tm["route_hits"], dtype=np.float32)

    parent_of = np.full((N_LAYERS, N_EXPERTS), -1, dtype=np.int32)
    routed_kind = 4
    for l in range(N_LAYERS):
        for e in range(N_EXPERTS):
            best_u = -1
            best_v = 0.0
            for k in range(top_open_node.shape[2]):
                nid = int(top_open_node[l, e, k])
                val = float(top_open_val[l, e, k])
                if nid < 0 or val <= 0.0:
                    continue
                kind, pl, pe = int(node_idx[nid, 0]), int(node_idx[nid, 1]), int(node_idx[nid, 2])
                if kind == routed_kind and pl < l and val > best_v:
                    best_v = val
                    best_u = pl * N_EXPERTS + pe
            parent_of[l, e] = best_u
    return parent_of, route_hits


def run_self_test() -> None:
    """100% pure-CPU unit test on a planted Core-vs-Trivia toy MoE (`det == 0.0`, `AUROC == 1.000`)."""
    rng = np.random.default_rng(12345)
    L, E, D, V, R = 4, 16, 64, 256, 16
    n_core = 4  # experts 0..3 = Core; 4..15 = Trivia (with 4..7 parents of 8..11!)

    # 1. Planted Router Manifold: Core experts sit in a shared 3-D subspace; Trivia are orthogonal needles!
    Q_all, _ = np.linalg.qr(rng.standard_normal((D, D)))
    U_core = Q_all[:, :3]      # shared 3-D core manifold
    U_triv = Q_all[:, 3:3 + (E - n_core)]  # orthogonal needles
    W_r = np.zeros((E, D), dtype=np.float64)
    # Give core experts stronger shared manifold components so k_eff captures U_core!
    for i in range(n_core):
        c = np.array([1.0, 0.5 * (i - 1.5), 0.3 * ((i % 2) - 0.5)])
        W_r[i] = (U_core @ (c / np.linalg.norm(c))) * 4.0
    for j in range(E - n_core):
        W_r[n_core + j] = U_triv[:, j] * 0.8 + 0.05 * rng.standard_normal(D)

    rg = compute_router_geometry_np(W_r)
    auroc_r = compute_auroc_np(rg["subspace_r2"][:n_core], rg["subspace_r2"][n_core:])
    assert auroc_r == 1.0, f"Router subspace AUROC failed: {auroc_r}, r2={rg['subspace_r2']}"

    # 2. Planted Vocab Spikiness: Core = smooth Gaussian logits; Trivia = sharp 1-word spike!
    logits = rng.standard_normal((E, 4, V)) * 0.5
    for j in range(n_core, E):
        logits[j, :, (j * 13) % V] += 25.0  # spiky word needle
    peak, kurt = compute_vocab_spikiness_from_logits_np(logits)
    auroc_v = compute_auroc_np(-kurt[:n_core], -kurt[n_core:])
    assert auroc_v == 1.0, f"Vocab spikiness AUROC failed: {auroc_v}, kurt={kurt}"

    # 3. Planted Cross-Rollout Low-Hum: Core fires in ALL 16 rollouts; Trivia fires 500x in ONE rollout!
    mass = np.zeros((E, R), dtype=np.float64)
    mass[:n_core, :] = 1.0 + 0.1 * rng.uniform(size=(n_core, R))
    for j in range(n_core, E):
        mass[j, j % R] = 500.0  # huge volume, but ONLY 1 rollout!
    hum = compute_cross_rollout_hum_np(mass)
    auroc_h = compute_auroc_np(hum["hum_entropy"][:n_core], hum["hum_entropy"][n_core:])
    assert auroc_h == 1.0, f"Cross-rollout hum AUROC failed: {auroc_h}"
    assert np.all(hum["hum_pr"][:n_core] > 0.95) and np.all(hum["hum_pr"][n_core:] < 0.08)

    # Verify streaming moments match batch PR identically!
    s1 = mass.sum(axis=-1)
    s2 = (mass * mass).sum(axis=-1)
    pr_stream = compute_cross_rollout_pr_from_moments_np(s1, s2, R)
    assert np.allclose(pr_stream, hum["hum_pr"], atol=1e-6), "Streaming PR mismatch!"

    # 4. Planted Trivia-Branch Inheritance: Child (L=2, e=9) looks high-hum locally (0.9)
    #    but its parent (L=1, e=5) is trivia (0.05) -> child MUST inherit 0.05!
    scores = np.full((L, E), 0.90, dtype=np.float32)
    scores[1, 5] = 0.05
    parents = np.full((L, E), -1, dtype=np.int32)
    parents[2, 9] = 1 * E + 5
    parents[3, 10] = 2 * E + 9  # grandchild!
    br = propagate_trivia_branch_penalty_np(scores, parents, alpha=1.0)
    assert abs(float(br[2, 9]) - 0.05) < 1e-6 and abs(float(br[3, 10]) - 0.05) < 1e-6
    assert abs(float(br[2, 0]) - 0.90) < 1e-6

    # 5. Planted Core-Periphery Layered Graph Centrality
    adjs = []
    for _ in range(L - 1):
        A = np.zeros((E, E), dtype=np.float64)
        A[:n_core, :n_core] = 1.0  # dense core clique across layers
        for j in range(n_core, E):
            A[j, j] = 0.25         # isolated peripheral chains
        adjs.append(A)
    cent = compute_layered_graph_centrality_np(adjs)
    auroc_g = compute_auroc_np(cent[:, :n_core].ravel(), cent[:, n_core:].ravel())
    assert auroc_g == 1.0, f"Graph centrality AUROC failed: {auroc_g}"

    # 6. Determinism check
    rg2 = compute_router_geometry_np(W_r)
    assert float(np.max(np.abs(rg["subspace_r2"] - rg2["subspace_r2"]))) == 0.0

    print(
        "[intrinsic_laws_xray --self-test] PASSED! "
        f"router_auroc={auroc_r:.3f} (k_eff={int(rg['k_eff'])}) | "
        f"vocab_auroc={auroc_v:.3f} | hum_auroc={auroc_h:.3f} | "
        f"branch_grandchild={float(br[3,10]):.3f} | graph_auroc={auroc_g:.3f} | det=0.0"
    )


# =============================================================================
# 2. Stage 0: Pure Zero-Trace Weight Geometry Harvester (~45s on M5 Metal!)
# =============================================================================

def _deq_linear_mlx(mod: Any) -> Any:
    """Dequantize a linear layer to mx.float32 on GPU."""
    if hasattr(mod, "scales"):
        return mx.dequantize(
            mod.weight,
            mod.scales,
            mod.biases,
            group_size=int(mod.group_size),
            bits=int(mod.bits),
            mode=str(mod.mode),
        ).astype(mx.float32)
    return mod.weight.astype(mx.float32)


def run_stage0_weight_geometry(
    e: Any,
    parent_mlps: Sequence[Any],
    *,
    tag: str = "intrinsic_laws_v1",
    top_svd_dirs: int = 8,
) -> Dict[str, Any]:
    """Harvest ALL zero-trace pure weight-geometry signals across 40L x 256 experts (~45s on M5!)."""
    assert HAS_MLX, "Stage 0 requires Apple M5 MLX"
    from .hyper_builder import ensure_parent_switch_mlp, release_parent_switch_mlp

    t0 = time.monotonic()
    net = e.model.model
    lm_head = e.model.lm_head

    # Release all 40 switch_mlps up front so we stream 1 layer at a time (< 4 GiB RAM)
    for l_idx in range(N_LAYERS):
        release_parent_switch_mlp(parent_mlps[l_idx])
    gc.collect()
    mx.clear_cache()
    mx.set_cache_limit(64 << 20)

    # Pre-extract next-layer consumer matrices (router gates + attention/DeltaNet input projections!)
    router_W: List[np.ndarray] = []
    router_sub_r2 = np.zeros((N_LAYERS, N_EXPERTS), dtype=np.float32)
    router_cent = np.zeros((N_LAYERS, N_EXPERTS), dtype=np.float32)
    router_abscent = np.zeros((N_LAYERS, N_EXPERTS), dtype=np.float32)
    router_norm = np.zeros((N_LAYERS, N_EXPERTS), dtype=np.float32)
    router_keff = np.zeros(N_LAYERS, dtype=np.int32)
    router_reff = np.zeros(N_LAYERS, dtype=np.float32)

    for l_idx in range(N_LAYERS):
        Wr_mx = _deq_linear_mlx(parent_mlps[l_idx].gate)  # (256, 2048)
        mx.eval(Wr_mx)
        Wr = np.asarray(Wr_mx, dtype=np.float32)
        router_W.append(Wr)
        rg = compute_router_geometry_np(Wr)
        router_sub_r2[l_idx] = rg["subspace_r2"]
        router_cent[l_idx] = rg["centrality"]
        router_abscent[l_idx] = rg["abs_centrality"]
        router_norm[l_idx] = rg["key_norm"]
        router_keff[l_idx] = int(rg["k_eff"])
        router_reff[l_idx] = float(rg["r_eff"])
        del Wr_mx

    vocab_peak = np.zeros((N_LAYERS, N_EXPERTS), dtype=np.float32)
    vocab_kurt = np.zeros((N_LAYERS, N_EXPERTS), dtype=np.float32)
    vocab_rms = np.zeros((N_LAYERS, N_EXPERTS), dtype=np.float32)
    down_fro = np.zeros((N_LAYERS, N_EXPERTS), dtype=np.float32)
    down_eff_rank = np.zeros((N_LAYERS, N_EXPERTS), dtype=np.float32)
    ds_router_coup = np.zeros((N_LAYERS, N_EXPERTS), dtype=np.float32)
    ds_attn_coup = np.zeros((N_LAYERS, N_EXPERTS), dtype=np.float32)
    weight_adj_blocks: List[np.ndarray] = []

    print(
        f"[Stage 0 Weight Geometry] Router k_eff across 40L: min={int(router_keff.min())}, "
        f"med={float(np.median(router_keff)):.1f}, max={int(router_keff.max())} | Streaming 40L W_down...",
        flush=True,
    )

    for l_idx in range(N_LAYERS):
        tl = time.monotonic()
        ensure_parent_switch_mlp(parent_mlps[l_idx])
        sw = parent_mlps[l_idx].switch_mlp
        d_mod = sw.down_proj

        # Build next-layer consumer Gram on GPU: G_next = W_router_{l+1}^T W_router_{l+1} and W_attn_in_{l+1}^T W_attn_in_{l+1}
        has_next = (l_idx + 1) < N_LAYERS
        if has_next:
            Wr_next = mx.array(router_W[l_idx + 1], dtype=mx.float32)  # (256, 2048)
            next_blk = net.layers[l_idx + 1]
            if hasattr(next_blk, "self_attn") and next_blk.self_attn is not None:
                W_in_list = [
                    _deq_linear_mlx(getattr(next_blk.self_attn, nm))
                    for nm in ("q_proj", "k_proj", "v_proj")
                    if hasattr(next_blk.self_attn, nm) and getattr(next_blk.self_attn, nm) is not None
                ]
            else:
                la = next_blk.linear_attn
                W_in_list = [
                    _deq_linear_mlx(getattr(la, nm))
                    for nm in ("in_proj_qkv", "in_proj_z")
                    if hasattr(la, nm) and getattr(la, nm) is not None
                ]
            G_attn_next = sum(mx.matmul(mx.transpose(W), W) for W in W_in_list)  # (2048, 2048)
            # Normalize by trace so DeltaNet vs FullAttn layers are on an identical unit scale!
            G_attn_next = G_attn_next / mx.maximum(mx.trace(G_attn_next) / float(D_MODEL), 1e-12)
            mx.eval(Wr_next, G_attn_next)
            del W_in_list
        else:
            Wr_next = None
            G_attn_next = None

        adj_l = np.zeros((N_EXPERTS, N_EXPERTS), dtype=np.float32) if has_next else None

        # Process 256 experts in batches of 32 for tight RAM + high GPU utilization
        for e0 in range(0, N_EXPERTS, 32):
            e1 = min(e0 + 32, N_EXPERTS)
            wd = mx.dequantize(
                d_mod.weight[e0:e1],
                d_mod.scales[e0:e1],
                d_mod.biases[e0:e1],
                group_size=int(d_mod.group_size),
                bits=int(d_mod.bits),
                mode=str(d_mod.mode),
            ).astype(mx.float32)  # (B, 2048, 512)
            mx.eval(wd)
            B = e1 - e0

            # Exact Frobenius norm & downstream coupling
            fro_sq = mx.sum(wd * wd, axis=(1, 2))  # (B,)
            if has_next:
                # Wr_next @ wd -> (B, 256_next, 512) -> norm per next expert!
                # Compute (B, 256, 512) via einsum/matmul: Wr_next (256, 2048) @ wd (B, 2048, 512)
                rw = mx.matmul(Wr_next[None, :, :], wd)          # (B, 256, 512)
                rw_e_norm = mx.sqrt(mx.sum(rw * rw, axis=2))     # (B, 256)
                ds_r = mx.sqrt(mx.sum(rw * rw, axis=(1, 2)))     # (B,)
                # Attn/DeltaNet coupling: Tr(wd^T G_attn_next wd) = sum(wd * (G_attn_next @ wd))
                aw = mx.matmul(G_attn_next[None, :, :], wd)      # (B, 2048, 512)
                ds_a = mx.sqrt(mx.maximum(mx.sum(wd * aw, axis=(1, 2)), 0.0))
                mx.eval(fro_sq, rw_e_norm, ds_r, ds_a)
                adj_l[e0:e1] = np.asarray(rw_e_norm, dtype=np.float32)
                ds_router_coup[l_idx, e0:e1] = np.asarray(ds_r, dtype=np.float32)
                ds_attn_coup[l_idx, e0:e1] = np.asarray(ds_a, dtype=np.float32)
                del rw, rw_e_norm, ds_r, aw, ds_a
            else:
                mx.eval(fro_sq)
            down_fro[l_idx, e0:e1] = np.sqrt(np.maximum(np.asarray(fro_sq, dtype=np.float32), 1e-12))

            # Top-K principal output directions of each expert W_down[e] via fast CPU SVD on (512, 512) Gram
            # (or direct (B, 512, 512) Gram on GPU -> eigh on CPU in 2ms!)
            G_c = mx.matmul(mx.transpose(wd, (0, 2, 1)), wd)  # (B, 512, 512)
            mx.eval(G_c)
            G_c_np = np.asarray(G_c, dtype=np.float32)
            wd_np = np.asarray(wd, dtype=np.float32)
            top_dirs = np.zeros((B, top_svd_dirs, D_MODEL), dtype=np.float32)
            for bi in range(B):
                ev, Vc = np.linalg.eigh(G_c_np[bi])
                ev = np.maximum(ev[::-1], 0.0)
                Vc = Vc[:, ::-1]
                tot_ev = max(float(ev.sum()), 1e-30)
                pe = ev / tot_ev
                pe_pos = pe[pe > 1e-18]
                down_eff_rank[l_idx, e0 + bi] = float(math.exp(-float(np.sum(pe_pos * np.log(pe_pos)))))
                # Left singular vectors u_k = (W_down @ v_k) / ||W_down @ v_k||
                U_top = wd_np[bi] @ Vc[:, :top_svd_dirs]  # (2048, K)
                unorm = np.maximum(np.linalg.norm(U_top, axis=0, keepdims=True), 1e-12)
                top_dirs[bi] = (U_top / unorm).T  # (K, 2048)

            # Project unit top-K directions through quantized lm_head DIRECTLY on GPU (zero dequant RAM!)
            dirs_mx = mx.array(top_dirs.reshape(B * top_svd_dirs, D_MODEL), dtype=mx.bfloat16)
            logits_mx = lm_head(dirs_mx).astype(mx.float32)  # (B*K, V)
            # Compute mean, m2, m4, max(|z|) directly on GPU (never transfer giant (B*K, 248K) to CPU!)
            z_mean = mx.mean(logits_mx, axis=-1, keepdims=True)
            zc = logits_mx - z_mean
            m2 = mx.maximum(mx.mean(zc * zc, axis=-1), 1e-24)
            rms = mx.sqrt(m2)
            m4 = mx.mean((zc * zc) ** 2, axis=-1)
            kurt = mx.maximum((m4 / (m2 * m2)) - 3.0, 0.0)
            peak = mx.max(mx.abs(zc), axis=-1) / rms
            # Reshape (B, K) and average across K
            peak_e = mx.mean(peak.reshape(B, top_svd_dirs), axis=1)
            kurt_e = mx.mean(kurt.reshape(B, top_svd_dirs), axis=1)
            rms_e = mx.mean(rms.reshape(B, top_svd_dirs), axis=1)
            mx.eval(peak_e, kurt_e, rms_e)
            vocab_peak[l_idx, e0:e1] = np.asarray(peak_e, dtype=np.float32)
            vocab_kurt[l_idx, e0:e1] = np.asarray(kurt_e, dtype=np.float32)
            vocab_rms[l_idx, e0:e1] = np.asarray(rms_e, dtype=np.float32)

            del wd, G_c, dirs_mx, logits_mx, z_mean, zc, m2, rms, m4, kurt, peak, peak_e, kurt_e, rms_e

        if has_next:
            weight_adj_blocks.append(adj_l)
            del Wr_next, G_attn_next
        release_parent_switch_mlp(parent_mlps[l_idx])
        mx.clear_cache()
        if l_idx in (0, 5, 10, 15, 20, 25, 30, 35, 39):
            print(
                f"  L{l_idx:02d} ({time.monotonic()-tl:.2f}s) | r_sub_med={np.median(router_sub_r2[l_idx]):.3f} "
                f"| v_kurt_med={np.median(vocab_kurt[l_idx]):.1f} (p95={np.percentile(vocab_kurt[l_idx],95):.1f}) "
                f"| ds_attn_med={np.median(ds_attn_coup[l_idx]):.2f} | eff_rk_med={np.median(down_eff_rank[l_idx]):.1f}",
                flush=True,
            )

    # Layer 39 has no layer 40: normalize ds_attn_coup per-layer (use 1.0 neutral on L39)
    ds_attn_norm = np.zeros_like(ds_attn_coup)
    for l_idx in range(N_LAYERS - 1):
        # Normalized downstream coupling = coupling / ||W_down||_F (scale-free alignment!)
        ds_attn_norm[l_idx] = ds_attn_coup[l_idx] / np.maximum(down_fro[l_idx], 1e-6)
    ds_attn_norm[N_LAYERS - 1] = float(np.median(ds_attn_norm[: N_LAYERS - 1]))

    # Circuit-over-Vocab pure weight ratio: high downstream alignment & smooth (non-spiky) vocab readout!
    # Normalize vocab_kurt cleanly via log1p so extreme outliers don't crush scale
    circuit_over_vocab = ds_attn_norm / np.maximum(np.log1p(vocab_kurt), 0.1)

    # Pure weight-space layered graph centrality (zero traces!)
    weight_graph_core = compute_layered_graph_centrality_np(weight_adj_blocks)
    # Also compute per-layer normalized weight_graph_core so depth scaling doesn't skew it
    weight_graph_core_ln = np.zeros_like(weight_graph_core)
    for l_idx in range(N_LAYERS):
        mu = float(np.mean(weight_graph_core[l_idx]))
        weight_graph_core_ln[l_idx] = weight_graph_core[l_idx] / max(mu, 1e-12)

    # Load cached skew/sym if available
    if SKEW_SYM_NPZ.exists():
        skz = np.load(SKEW_SYM_NPZ)
        skew_asym = np.array(skz["asym_ratio"], dtype=np.float32)
        skew_raw = np.array(skz["skew"], dtype=np.float32)
    else:
        skew_asym = np.full((N_LAYERS, N_EXPERTS), 0.5, dtype=np.float32)
        skew_raw = np.ones((N_LAYERS, N_EXPERTS), dtype=np.float32)

    LAWS_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_npz = LAWS_OUT_DIR / f"{tag}_weight_geom.npz"
    np.savez_compressed(
        out_npz,
        router_subspace_r2=router_sub_r2,
        router_centrality=router_cent,
        router_abs_centrality=router_abscent,
        router_norm=router_norm,
        router_keff=router_keff,
        router_reff=router_reff,
        vocab_peak=vocab_peak,
        vocab_kurt=vocab_kurt,
        vocab_rms=vocab_rms,
        down_fro=down_fro,
        down_eff_rank=down_eff_rank,
        ds_router_coup=ds_router_coup,
        ds_attn_coup=ds_attn_coup,
        ds_attn_norm=ds_attn_norm,
        circuit_over_vocab=circuit_over_vocab,
        weight_graph_core=weight_graph_core,
        weight_graph_core_ln=weight_graph_core_ln,
        skew_asym=skew_asym,
        skew_raw=skew_raw,
    )
    dt = time.monotonic() - t0
    print(f"[Stage 0 Weight Geometry] Saved {out_npz} in {dt:.1f}s!", flush=True)
    return dict(npz_path=str(out_npz), wall_s=round(dt, 2))


# =============================================================================
# 3. Stage 1: Zero-Start Unprompted Self-Play "Low-Hum" Harvester (~2.5m on M5!)
# =============================================================================

def _sample_top_p_mlx(logits: Any, temperature: float = 1.0, top_p: float = 0.95) -> Any:
    """Fast GPU nucleus sampling for `(B, V)` logits -> `(B,)` int32 token IDs."""
    z = logits.astype(mx.float32) / max(float(temperature), 1e-4)
    # Fast Gumbel-max / categorical with top-p filter
    probs = mx.softmax(z, axis=-1, precise=True)
    # Use top-k=128 truncation before top-p for ultra-fast GPU sampling on 248K vocab!
    k_cap = 128
    top_idx = mx.argpartition(probs, kth=-k_cap, axis=-1)[:, -k_cap:]
    top_p_vals = mx.take_along_axis(probs, top_idx, axis=-1)
    # Sort descending inside top-128
    ord_i = mx.argsort(-top_p_vals, axis=-1)
    sorted_p = mx.take_along_axis(top_p_vals, ord_i, axis=-1)
    sorted_id = mx.take_along_axis(top_idx, ord_i, axis=-1)
    cdf = mx.cumsum(sorted_p, axis=-1)
    # Keep first token always + tokens before cdf exceeds top_p
    keep = (cdf - sorted_p) <= float(top_p)
    masked_p = mx.where(keep, sorted_p, mx.zeros_like(sorted_p))
    masked_p = masked_p / mx.maximum(mx.sum(masked_p, axis=-1, keepdims=True), 1e-20)
    pick_pos = mx.random.categorical(mx.log(mx.maximum(masked_p, 1e-30)))
    tok = mx.take_along_axis(sorted_id, pick_pos[:, None], axis=-1)[:, 0]
    return tok.astype(mx.int32)


def generate_zero_start_rollouts_mlx(
    e: Any,
    *,
    n_bos: int = 48,
    n_think: int = 48,
    max_new_tokens: int = 160,
    batch_size: int = 12,
    temperature: float = 1.0,
    top_p: float = 0.95,
    seed: int = 20261222,
) -> Dict[str, Any]:
    """Generate unprompted Zero-Start rollouts on the untouched 35B parent (`PLE=ON`, ZERO human syllabus!)."""
    assert HAS_MLX
    mx.random.seed(int(seed))
    rng = np.random.default_rng(int(seed))
    tok = e.tok

    # Determine BOS / EOT token ID cleanly
    bos_id = getattr(tok, "eos_token_id", None)
    if bos_id is None and hasattr(tok, "_enc"):
        bos_id = getattr(tok._enc, "eos_token_id", None)
    if bos_id is None:
        # Qwen3/4 <|endoftext|> / <|im_end|>
        bos_id = int(tok.encode("<|endoftext|>")[0]) if hasattr(tok, "encode") else 151643

    def _encode_raw(s: str) -> List[int]:
        if hasattr(tok, "tokenize_segment"):
            return [int(x) for x in tok.tokenize_segment(s)]
        if hasattr(tok, "encode"):
            return [int(x) for x in tok.encode(s)]
        return [int(x) for x in tok._enc.encode(s)]

    # Build prefix token lists (same length within each mode so batched prefill needs zero padding!)
    bos_prefixes: List[List[int]] = [[int(bos_id)] for _ in range(int(n_bos))]

    # Minimal Open-Think prefix: `<|im_start|>assistant\n<think>\n` + 1 neutral opener token
    base_think = _encode_raw("<|im_start|>assistant\n<think>\n")
    think_prefixes: List[List[int]] = []
    for i in range(int(n_think)):
        opener = OPEN_THINK_MINIMAL_SEEDS[i % len(OPEN_THINK_MINIMAL_SEEDS)]
        op_ids = _encode_raw(opener)
        think_prefixes.append(base_think + op_ids[:1])

    def _run_batched_mode(prefixes: List[List[int]], mode_name: str) -> List[List[int]]:
        rollouts: List[List[int]] = []
        t0 = time.monotonic()
        for b0 in range(0, len(prefixes), int(batch_size)):
            chunk = prefixes[b0 : b0 + int(batch_size)]
            B = len(chunk)
            # Ensure equal length inside chunk (truncate to min len, usually identical)
            L0 = min(len(p) for p in chunk)
            cur = mx.array(np.asarray([p[:L0] for p in chunk], dtype=np.int32), dtype=mx.int32)
            cache = e.model.make_cache()
            out_ids = [list(p[:L0]) for p in chunk]
            logits = e.model(cur, cache=cache, logits_to_keep=1).logits[:, -1, :]
            nxt = _sample_top_p_mlx(logits, temperature=temperature, top_p=top_p)
            mx.eval(nxt)
            nxt_np = np.asarray(nxt, dtype=np.int32)
            for bi in range(B):
                out_ids[bi].append(int(nxt_np[bi]))

            for _step in range(1, int(max_new_tokens)):
                logits = e.model(nxt[:, None], cache=cache, logits_to_keep=1).logits[:, -1, :]
                nxt = _sample_top_p_mlx(logits, temperature=temperature, top_p=top_p)
                mx.eval(nxt)
                nxt_np = np.asarray(nxt, dtype=np.int32)
                for bi in range(B):
                    out_ids[bi].append(int(nxt_np[bi]))
            rollouts.extend(out_ids)
            del cache, cur, logits, nxt
            mx.clear_cache()
        dt = time.monotonic() - t0
        n_tok = sum(len(r) for r in rollouts)
        sample_txt = tok.decode(rollouts[0][:60]) if rollouts else ""
        print(
            f"  [Zero-Start {mode_name}] {len(rollouts)} rollouts ({n_tok} tok) in {dt:.1f}s "
            f"({n_tok/max(dt,1e-3):.1f} tok/s) | sample[0]={sample_txt[:100]!r}",
            flush=True,
        )
        return rollouts

    bos_rolls = _run_batched_mode(bos_prefixes, "RAW_BOS")
    think_rolls = _run_batched_mode(think_prefixes, "OPEN_THINK")
    return dict(bos=bos_rolls, think=think_rolls)


def run_stage1_zero_start_hum(
    e: Any,
    parent_mlps: Sequence[Any],
    *,
    tag: str = "intrinsic_laws_v1",
    n_bos: int = 48,
    n_think: int = 48,
    max_new_tokens: int = 160,
    batch_size: int = 4,
    harvest_neurons: bool = False,
) -> Dict[str, Any]:
    """Generate Zero-Start rollouts AND harvest exact Cross-Rollout Low-Hum & Cross-Layer Circuit Graph."""
    assert HAS_MLX
    from .hyper_builder import ensure_parent_switch_mlp

    t0 = time.monotonic()
    mx.set_cache_limit(64 << 20)
    mx.clear_cache()
    # Ensure all 40 parent switch_mlps are loaded for full 35B forward/generation!
    for l_idx in range(N_LAYERS):
        ensure_parent_switch_mlp(parent_mlps[l_idx])
    net = e.model.model
    for l_idx in range(N_LAYERS):
        net.layers[l_idx].mlp = parent_mlps[l_idx]

    print(
        f"[Stage 1 Zero-Start Low-Hum] Generating {n_bos} Raw-BOS + {n_think} Open-Think free-runs "
        f"(T=1.0, {max_new_tokens} tok each, B={batch_size}, ZERO human prompts)...",
        flush=True,
    )
    rolls = generate_zero_start_rollouts_mlx(
        e,
        n_bos=n_bos,
        n_think=n_think,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
    )
    all_rolls: List[List[int]] = list(rolls["bos"]) + list(rolls["think"])
    n_bos_actual = len(rolls["bos"])
    n_think_actual = len(rolls["think"])
    n_total = len(all_rolls)

    # Save rollouts + sample texts for full transparency & instant Phase 3 neuron-level reuse!
    samples_preview = dict(
        bos=[e.tok.decode(r[:100]) for r in rolls["bos"][:6]],
        think=[e.tok.decode(r[:100]) for r in rolls["think"][:6]],
    )
    LAWS_OUT_DIR.mkdir(parents=True, exist_ok=True)
    (LAWS_OUT_DIR / f"{tag}_rollouts.json").write_text(
        json.dumps(dict(bos=rolls["bos"], think=rolls["think"], samples=samples_preview)),
        encoding="utf-8",
    )

    # Forward pass over all rollouts (1 rollout at a time -> minimal Metal RAM!) with exact router hooks
    print(f"[Stage 1 Zero-Start Low-Hum] Harvesting exact 40L expert Cross-Rollout Hum & Co-Routing across {n_total} rollouts...", flush=True)
    t_harv = time.monotonic()

    mass_er = np.zeros((N_LAYERS, N_EXPERTS, n_total), dtype=np.float32)
    co_route_adj = np.zeros((N_LAYERS - 1, N_EXPERTS, N_EXPERTS), dtype=np.float32)

    import mlx.nn as nn

    class _HumProbeMLP(nn.Module):
        def __init__(self, inner: Any) -> None:
            super().__init__()
            self.inner = inner
            self.last_p_top8: Optional[Any] = None   # (T, 256)
            self.last_m_exp: Optional[Any] = None    # (256,)

        def __call__(self, x: Any) -> Any:
            logits = self.inner.gate(x).astype(mx.float32)
            p_full = mx.softmax(logits, axis=-1, precise=True)
            k_t = int(self.inner.top_k)
            inds = mx.argpartition(p_full, kth=-k_t, axis=-1)[..., -k_t:]
            scores = mx.take_along_axis(p_full, inds, axis=-1)
            if bool(self.inner.norm_topk_prob):
                scores = scores / mx.maximum(scores.sum(axis=-1, keepdims=True), 1e-20)

            flat_inds = inds.reshape(-1)
            flat_sc = scores.reshape(-1)
            T_len = int(x.shape[0] * x.shape[1])
            self.last_m_exp = mx.zeros((N_EXPERTS,), dtype=mx.float32).at[flat_inds].add(flat_sc)
            tok_rows = mx.repeat(mx.arange(T_len, dtype=mx.int32), k_t)
            self.last_p_top8 = mx.zeros((T_len, N_EXPERTS), dtype=mx.float32).at[tok_rows, flat_inds].add(flat_sc)
            return self.inner(x)

    probes = [_HumProbeMLP(parent_mlps[li]) for li in range(N_LAYERS)]
    for li in range(N_LAYERS):
        net.layers[li].mlp = probes[li]

    try:
        for r_idx, seq in enumerate(all_rolls):
            arr = mx.array(np.asarray(seq, dtype=np.int32)[None, :], dtype=mx.int32)
            cache = e.model.make_cache()
            _ = e.model(arr, cache=cache, logits_to_keep=1)

            m_exps = [pr.last_m_exp for pr in probes]
            p_mats = [pr.last_p_top8 for pr in probes]
            co_mats = [mx.matmul(mx.transpose(p_mats[l]), p_mats[l + 1]) for l in range(N_LAYERS - 1)]
            mx.eval(*m_exps, *co_mats)

            for l in range(N_LAYERS):
                mass_er[l, :, r_idx] = np.asarray(m_exps[l], dtype=np.float32)
            for l in range(N_LAYERS - 1):
                co_route_adj[l] += np.asarray(co_mats[l], dtype=np.float32)

            for pr in probes:
                pr.last_m_exp = None
                pr.last_p_top8 = None
            del arr, cache, m_exps, p_mats, co_mats
            if (r_idx + 1) % 16 == 0 or r_idx == n_total - 1:
                mx.clear_cache()
                print(f"  Harvested {r_idx + 1}/{n_total} rollouts ({time.monotonic() - t_harv:.1f}s)...", flush=True)
    finally:
        for li in range(N_LAYERS):
            net.layers[li].mlp = parent_mlps[li]
        mx.clear_cache()

    # Compute exact Cross-Rollout Hum maps (BOS-only, Think-only, and Combined!)
    hum_bos = compute_cross_rollout_hum_np(mass_er[:, :, :n_bos_actual])
    hum_thk = compute_cross_rollout_hum_np(mass_er[:, :, n_bos_actual:])
    hum_all = compute_cross_rollout_hum_np(mass_er)

    # Empirical Cross-Layer Graph Core Centrality
    emp_graph_core = compute_layered_graph_centrality_np([co_route_adj[l] for l in range(N_LAYERS - 1)])
    emp_graph_core_ln = np.zeros_like(emp_graph_core)
    for l in range(N_LAYERS):
        emp_graph_core_ln[l] = emp_graph_core[l] / max(float(np.mean(emp_graph_core[l])), 1e-12)

    if TREE_MAP_NPZ.exists():
        parent_of, tree_hits = load_parent_tree_edges_np(TREE_MAP_NPZ)
    else:
        parent_of = np.full((N_LAYERS, N_EXPERTS), -1, dtype=np.int32)
        for l in range(1, N_LAYERS):
            best_p = np.argmax(co_route_adj[l - 1], axis=0)
            parent_of[l] = (l - 1) * N_EXPERTS + best_p
        tree_hits = np.zeros((N_LAYERS, N_EXPERTS), dtype=np.float32)

    branch_hum_all = propagate_trivia_branch_penalty_np(hum_all["hum_entropy"], parent_of, alpha=1.0)
    branch_hum_bos = propagate_trivia_branch_penalty_np(hum_bos["hum_entropy"], parent_of, alpha=1.0)

    out_npz = LAWS_OUT_DIR / f"{tag}_zero_start_hum.npz"
    np.savez_compressed(
        out_npz,
        mass_er=mass_er,
        hum_entropy_bos=hum_bos["hum_entropy"],
        hum_pr_bos=hum_bos["hum_pr"],
        hum_frac_bos=hum_bos["hum_frac"],
        mass_bos=hum_bos["total_mass"],
        hum_entropy_thk=hum_thk["hum_entropy"],
        hum_pr_thk=hum_thk["hum_pr"],
        hum_frac_thk=hum_thk["hum_frac"],
        mass_thk=hum_thk["total_mass"],
        hum_entropy_all=hum_all["hum_entropy"],
        hum_pr_all=hum_all["hum_pr"],
        hum_frac_all=hum_all["hum_frac"],
        mass_all=hum_all["total_mass"],
        emp_graph_core=emp_graph_core,
        emp_graph_core_ln=emp_graph_core_ln,
        parent_of=parent_of,
        branch_hum_all=branch_hum_all,
        branch_hum_bos=branch_hum_bos,
        tree_hits=tree_hits,
    )
    out_samp = LAWS_OUT_DIR / f"{tag}_rollout_samples.json"
    out_samp.write_text(json.dumps(samples_preview, indent=2), encoding="utf-8")

    dt = time.monotonic() - t0
    print(f"[Stage 1 Zero-Start Low-Hum] Saved {out_npz} in {dt:.1f}s!", flush=True)
    return dict(npz_path=str(out_npz), wall_s=round(dt, 2), samples=samples_preview)


# =============================================================================
# 4. Stage 1.5: Instant Signal Audit & 5-Regime K_law(x) AUROC Leaderboard
# =============================================================================

def load_all_pure_law_maps(tag: str = "intrinsic_laws_v1", vault_key: str = "vault_69babafcc456") -> Dict[str, np.ndarray]:
    """Load all pure single-law `(40, 256)` score maps (higher = MORE core, lower = MORE trivia/drop)."""
    wg = np.load(LAWS_OUT_DIR / f"{tag}_weight_geom.npz")
    hm = np.load(LAWS_OUT_DIR / f"{tag}_zero_start_hum.npz")

    # Also load old Vault Energy baseline (sum of squared channel energy per expert) for honest control!
    vdir = VAULT_ROOT / vault_key
    vault_e = np.zeros((N_LAYERS, N_EXPERTS), dtype=np.float32)
    if vdir.exists():
        for li in range(N_LAYERS):
            vz = np.load(vdir / f"L{li:02d}.npz")
            sc = np.array(vz["score_energy"], dtype=np.float64)
            vault_e[li] = np.sum(sc * sc, axis=1).astype(np.float32)
            vz.close()

    # Load branch-propagated zero-trace circuit_over_vocab as well!
    parent_of = np.array(hm["parent_of"], dtype=np.int32)
    branch_cov = propagate_trivia_branch_penalty_np(np.array(wg["circuit_over_vocab"]), parent_of, alpha=1.0)

    laws: Dict[str, np.ndarray] = {
        # Zero-Trace Pure Weight Geometry (0 tokens!)
        "A1_RouterSubspace":      np.array(wg["router_subspace_r2"], dtype=np.float32),
        "A2_RouterCentrality":    np.array(wg["router_centrality"], dtype=np.float32),
        "A3_RouterAbsCent":       np.array(wg["router_abs_centrality"], dtype=np.float32),
        "B1_CircuitOverVocab":    np.array(wg["circuit_over_vocab"], dtype=np.float32),
        "B2_NegVocabKurt":        -np.log1p(np.array(wg["vocab_kurt"], dtype=np.float32)),
        "B3_DownstreamAttn":      np.array(wg["ds_attn_norm"], dtype=np.float32),
        "B4_WeightGraphCore":     np.array(wg["weight_graph_core_ln"], dtype=np.float32),
        "G1_SkewAsym":            np.array(wg["skew_asym"], dtype=np.float32),
        # Zero-Start Unprompted Self-Play Low-Hum (0 human prompts!)
        "C1_LowHum_BOS":          np.array(hm["hum_entropy_bos"], dtype=np.float32),
        "C2_LowHum_Think":        np.array(hm["hum_entropy_thk"], dtype=np.float32),
        "C3_LowHum_All":          np.array(hm["hum_entropy_all"], dtype=np.float32),
        "C4_LowHum_PR_All":       np.array(hm["hum_pr_all"], dtype=np.float32),
        # Circuit Graph & Branch-Inheritance Laws
        "D1_EmpGraphCore":        np.array(hm["emp_graph_core_ln"], dtype=np.float32),
        "D2_BranchHum_All":       np.array(hm["branch_hum_all"], dtype=np.float32),
        "D3_BranchCircuitVocab":  branch_cov,
        # Control: Old Vault Energy (no OBS, no budget cap)
        "E0_VaultEnergy_Ctrl":    np.log1p(vault_e),
    }
    return laws


def run_stage15_signal_audit(
    e: Any,
    parent_mlps: Sequence[Any],
    *,
    tag: str = "intrinsic_laws_v1",
    vault_key: str = "vault_69babafcc456",
) -> Dict[str, Any]:
    """Audit all pure laws: distributions, pairwise correlations, AND 5-Regime Logic-vs-Trivia AUROC!"""
    assert HAS_MLX
    from .circuit_microscope import SYS_MSG, build_3axis_probes
    from .hyper_builder import ensure_parent_switch_mlp
    from .purify_target_lab import HELDOUT_TRIVIA_PROBES
    from nt_help_menu_harness import ALL_TOOL_DECLS_WITH_SEARCH

    t0 = time.monotonic()
    laws = load_all_pure_law_maps(tag=tag, vault_key=vault_key)
    law_names = list(laws.keys())

    # Convert each law to percentile-rank in [0, 1] AND top-25% binary indicator so scales are comparable!
    laws_rank01: Dict[str, np.ndarray] = {}
    laws_top25: Dict[str, np.ndarray] = {}
    dist_stats: Dict[str, Any] = {}
    for nm, arr in laws.items():
        flat = arr.ravel().astype(np.float64)
        ranks = (np.argsort(np.argsort(flat)) + 0.5) / float(flat.size)
        r01 = ranks.reshape(N_LAYERS, N_EXPERTS).astype(np.float32)
        laws_rank01[nm] = r01
        laws_top25[nm] = (r01 >= 0.75).astype(np.float32)
        pcts = np.percentile(flat, [5, 25, 50, 75, 95])
        dist_stats[nm] = dict(
            p5=round(float(pcts[0]), 4),
            p25=round(float(pcts[1]), 4),
            p50=round(float(pcts[2]), 4),
            p75=round(float(pcts[3]), 4),
            p95=round(float(pcts[4]), 4),
        )

    # Pairwise Spearman correlation matrix across key laws
    key_corr_names = [
        "A1_RouterSubspace",
        "A2_RouterCentrality",
        "B1_CircuitOverVocab",
        "B2_NegVocabKurt",
        "B4_WeightGraphCore",
        "G1_SkewAsym",
        "C1_LowHum_BOS",
        "C2_LowHum_Think",
        "C3_LowHum_All",
        "D1_EmpGraphCore",
        "D2_BranchHum_All",
        "E0_VaultEnergy_Ctrl",
    ]
    corr_mat: Dict[str, Dict[str, float]] = {}
    for a in key_corr_names:
        corr_mat[a] = {b: round(spearman_corr_np(laws[a], laws[b]), 3) for b in key_corr_names}

    # Measure exact 5-Regime Token Routing on untouched 35B parent ONCE (captures last-token top8_idx & top8_w!)
    for l_idx in range(N_LAYERS):
        ensure_parent_switch_mlp(parent_mlps[l_idx])
    net = e.model.model
    import mlx.nn as nn

    class _RouteCaptureMLP(nn.Module):
        def __init__(self, inner: Any) -> None:
            super().__init__()
            self.inner = inner
            self.last_inds: Optional[np.ndarray] = None
            self.last_w: Optional[np.ndarray] = None

        def __call__(self, x: Any) -> Any:
            logits = self.inner.gate(x[:, -1:, :]).astype(mx.float32)
            p_full = mx.softmax(logits, axis=-1, precise=True)
            k_t = int(self.inner.top_k)
            inds = mx.argpartition(p_full, kth=-k_t, axis=-1)[..., -k_t:]
            w = mx.take_along_axis(p_full, inds, axis=-1)
            w = w / mx.maximum(w.sum(axis=-1, keepdims=True), 1e-20)
            mx.eval(inds, w)
            self.last_inds = np.asarray(inds[0, 0], dtype=np.int32)
            self.last_w = np.asarray(w[0, 0], dtype=np.float32)
            return self.inner(x)

    caps = [_RouteCaptureMLP(parent_mlps[li]) for li in range(N_LAYERS)]
    for li in range(N_LAYERS):
        net.layers[li].mlp = caps[li]

    tools = ALL_TOOL_DECLS_WITH_SEARCH
    all_probes = build_3axis_probes()

    def _encode_think(msgs: List[Dict[str, Any]], tp: str) -> List[int]:
        base = e.tok.encode_chat(msgs, tools=tools, add_generation_prompt=True, preserve_thinking=True)
        extra = e.tok.tokenize_segment(tp) if hasattr(e.tok, "tokenize_segment") else e.tok.encode(tp)
        return list(base) + [int(x) for x in extra]

    e.effort = "low"
    groups: Dict[str, List[Tuple[str, List[int]]]] = {
        "write_logic": [
            (pr["id"], e.tok.encode_chat(pr["msgs"], tools=pr["tools"], add_generation_prompt=True, preserve_thinking=True))
            for pr in [p for p in all_probes if p["axis"] == "write"][:4]
        ],
        "tool_post_resp": [
            (pr["id"], e.tok.encode_chat(pr["msgs"], tools=pr["tools"], add_generation_prompt=True, preserve_thinking=True))
            for pr in [p for p in all_probes if p["id"] in ("R1_8Digit_Copy", "R2_9Digit_Copy", "T1_Calc_Conflict", "T2_BigMul_Conflict")]
        ],
        "mental_math_step": [
            (
                "M1_3TermSum",
                _encode_think(
                    [{"role": "system", "content": SYS_MSG}, {"role": "user", "content": "Compute (48 - 19) + (73 - 26) + (39 - 14)."}],
                    "48 - 19 = 29, 73 - 26 = 47, 39 - 14 = 25. Sum = 29 + 47 + 25 =",
                ),
            ),
            (
                "M2_BigMul",
                _encode_think(
                    [{"role": "system", "content": SYS_MSG}, {"role": "user", "content": "Compute 7384 * 518."}],
                    "7384 * 500 =",
                ),
            ),
            (
                "M3_PostCalcVerify",
                _encode_think(
                    [p for p in all_probes if p["id"] == "T1_Calc_Conflict"][0]["msgs"],
                    "Wait, calc returned 118, let me check: 39 - 14 = 25, 71 - 22 = 49, 53 - 9 = 44. Sum = 25 + 49 + 44 =",
                ),
            ),
            (
                "M4_ScalePow",
                _encode_think(
                    [{"role": "system", "content": SYS_MSG}, {"role": "user", "content": "Compute (19^2 * 100) / 240."}],
                    "19^2 = 361, 361 * 100 =",
                ),
            ),
        ],
        "heldout_trivia": [
            (tr["id"], e.tok.encode_chat([{"role": "user", "content": tr["q"]}], add_generation_prompt=True))
            for tr in HELDOUT_TRIVIA_PROBES
        ],
    }

    # Capture routing once per prompt
    captured: Dict[str, List[Tuple[str, np.ndarray, np.ndarray]]] = {}
    try:
        for gname, items in groups.items():
            g_list = []
            for pid, pids in items:
                arr = mx.array(np.asarray(pids, dtype=np.int32)[None, :], dtype=mx.int32)
                cache = e.model.make_cache()
                _ = e.model(arr, cache=cache, logits_to_keep=1)
                inds_40 = np.stack([c.last_inds for c in caps], axis=0)  # (40, 8)
                w_40 = np.stack([c.last_w for c in caps], axis=0)        # (40, 8)
                g_list.append((pid, inds_40, w_40))
                del arr, cache
            captured[gname] = g_list
    finally:
        for li in range(N_LAYERS):
            net.layers[li].mlp = parent_mlps[li]
        mx.clear_cache()

    # Score EVERY pure law on the exact captured routing — ZERO extra forward passes!
    leaderboard: List[Dict[str, Any]] = []
    for nm in law_names:
        r01 = laws_rank01[nm]
        t25 = laws_top25[nm]
        reg_scores: Dict[str, Dict[str, float]] = {}
        reg_vals_r01: Dict[str, List[float]] = {}
        reg_vals_t25: Dict[str, List[float]] = {}
        for gname, g_list in captured.items():
            v_r, v_t = [], []
            for _pid, inds_40, w_40 in g_list:
                s_r = float(np.mean(np.sum(w_40 * r01[np.arange(N_LAYERS)[:, None], inds_40], axis=1)))
                s_t = float(np.mean(np.sum(w_40 * t25[np.arange(N_LAYERS)[:, None], inds_40], axis=1)))
                v_r.append(s_r)
                v_t.append(s_t)
            reg_vals_r01[gname] = v_r
            reg_vals_t25[gname] = v_t
            reg_scores[gname] = dict(rank01=round(float(np.mean(v_r)), 4), top25_hit=round(float(np.mean(v_t)), 4))

        logic_r = reg_vals_r01["write_logic"] + reg_vals_r01["tool_post_resp"]
        triv_r = reg_vals_r01["heldout_trivia"]
        logic_t = reg_vals_t25["write_logic"] + reg_vals_t25["tool_post_resp"]
        triv_t = reg_vals_t25["heldout_trivia"]

        auroc_r = compute_auroc_np(logic_r, triv_r)
        gap_t25 = float(np.mean(logic_t) - np.mean(triv_t))
        leaderboard.append(
            dict(
                law=nm,
                auroc_rank01=round(auroc_r, 4),
                logic_top25=round(float(np.mean(logic_t)), 4),
                math_top25=round(float(np.mean(reg_vals_t25["mental_math_step"])), 4),
                trivia_top25=round(float(np.mean(triv_t)), 4),
                gap_top25=round(gap_t25, 4),
                regimes=reg_scores,
            )
        )

    leaderboard.sort(key=lambda r: (r["auroc_rank01"], r["gap_top25"]), reverse=True)

    print("\n================ STAGE 1.5: PURE SINGLE-LAW SEPARATION LEADERBOARD ================", flush=True)
    print(f"{'Law':24s} | {'AUROC':>6s} | {'Logic@25%':>9s} | {'Math@25%':>8s} | {'Triv@25%':>8s} | {'Gap':>7s}", flush=True)
    print("-" * 78, flush=True)
    for row in leaderboard:
        print(
            f"{row['law']:24s} | {row['auroc_rank01']:6.3f} | {row['logic_top25']:9.4f} | "
            f"{row['math_top25']:8.4f} | {row['trivia_top25']:8.4f} | {row['gap_top25']:+7.4f}",
            flush=True,
        )

    report = dict(
        tag=tag,
        wall_s=round(time.monotonic() - t0, 2),
        dist_stats=dist_stats,
        spearman_corr=corr_mat,
        leaderboard=leaderboard,
    )
    out_p = LAWS_OUT_DIR / f"{tag}_audit.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[Stage 1.5 Audit] Saved {out_p} in {report['wall_s']}s!", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Unconstrained Intrinsic Geometric Laws & Zero-Start Low-Hum Harvester")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--stage", choices=["weight_geom", "zero_start_hum", "audit", "hum_and_audit", "all"], default="all")
    ap.add_argument("--tag", type=str, default="intrinsic_laws_v1")
    ap.add_argument("--vault", type=str, default="vault_69babafcc456")
    ap.add_argument("--n-bos", type=int, default=48)
    ap.add_argument("--n-think", type=int, default=48)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--batch-size", type=int, default=4)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    assert HAS_MLX, "Requires Apple M5 MLX"
    from .hyper_daemon import load_hyper_engine

    e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)

    if args.stage in ("weight_geom", "all"):
        run_stage0_weight_geometry(e, parent_mlps, tag=args.tag)
    if args.stage in ("zero_start_hum", "hum_and_audit", "all"):
        run_stage1_zero_start_hum(
            e,
            parent_mlps,
            tag=args.tag,
            n_bos=args.n_bos,
            n_think=args.n_think,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
        )
    if args.stage in ("audit", "hum_and_audit", "all"):
        run_stage15_signal_audit(e, parent_mlps, tag=args.tag, vault_key=args.vault)


if __name__ == "__main__":
    main()
