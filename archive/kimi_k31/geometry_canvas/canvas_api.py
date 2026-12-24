#!/usr/bin/env python3
"""Network-Native Geometry Canvas API (`canvas_api.py`).

The ONLY data interface imported by pure geometry discovery scripts under
`research/kimi_k31_lab/geometry_canvas/`.

Exposes ONE unified continuous computational manifold:
  - Continuous logical `tree_rung` depth (never discrete storage shelves)
  - Continuous intrinsic shape coordinates: `node_mass`, `bookmark_span`,
    `fold_smoothness`, `fold_alignment`, `gate_value_asymmetry`, `internal_purity`,
    `manifold_spread`, `local_traj_smoothness`, `carrier_projection`,
    `decision_vs_context_focus`, `exit_sharpness`, `root_pinning`,
    `flow_continuity`, `flow_amplitude`
  - Unified causal wiring graph (`edge_src`, `edge_dst`, `edge_flow`, `edge_kind`)
    connecting forward handoffs, within-rung co-firing patches, Bookmark coupling,
    and continuous-fold bridges
  - Unlabeled two-phase trajectory manifold (`traj_embed`, `traj_active_nodes/flow`
    at the decision tip, `traj_context_nodes/flow` across the full context sweep)

Contains ZERO human storage boxes, ZERO human task silos, and ZERO exam labels.
"""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np

DEFAULT_CANVAS_PATH = (
    Path(__file__).resolve().parents[1] / "out" / "geometry_canvas" / "unified_network_canvas.npz"
)


@dataclass(frozen=True)
class UnifiedNetworkCanvas:
    """Single unified continuous computational manifold of the neural network."""

    n_nodes: int
    n_edges: int
    n_trajectories: int
    # Per-node continuous intrinsic coordinates [N]
    tree_rung: np.ndarray
    node_mass: np.ndarray
    bookmark_span: np.ndarray
    fold_smoothness: np.ndarray
    fold_alignment: np.ndarray
    gate_value_asymmetry: np.ndarray
    internal_purity: np.ndarray
    manifold_spread: np.ndarray
    local_traj_smoothness: np.ndarray
    carrier_projection: np.ndarray
    decision_vs_context_focus: np.ndarray
    exit_sharpness: np.ndarray
    root_pinning: np.ndarray
    flow_continuity: np.ndarray
    flow_amplitude: np.ndarray
    decision_flow_amplitude: np.ndarray
    context_flow_amplitude: np.ndarray
    # Unified causal wiring graph [E]
    edge_src: np.ndarray
    edge_dst: np.ndarray
    edge_flow: np.ndarray
    edge_kind: np.ndarray
    # Unlabeled two-phase trajectory manifold [P, 64] & top-active node flows [P, K]
    traj_embed: np.ndarray
    traj_active_nodes: np.ndarray
    traj_active_flow: np.ndarray
    traj_context_nodes: np.ndarray
    traj_context_flow: np.ndarray

    def total_mass_billions(self, node_mask: np.ndarray | None = None) -> float:
        if node_mask is None:
            return float(self.node_mass.sum() / 1e9)
        return float(self.node_mass[node_mask].sum() / 1e9)

    def rung_slice(self, rung_lo: float, rung_hi: float) -> np.ndarray:
        """Boolean mask of nodes within continuous Tree Rung interval `[rung_lo, rung_hi]`."""
        return (self.tree_rung >= rung_lo) & (self.tree_rung <= rung_hi)

    def temporal_anchors(self, min_span: float = 0.05) -> np.ndarray:
        """Boolean mask of nodes acting as cross-position temporal bookmarks."""
        return self.bookmark_span >= min_span

    def outgoing_edges(
        self, node_mask: np.ndarray, kind: int | None = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(src, dst, flow)` edges leaving `node_mask`."""
        m = node_mask[self.edge_src]
        if kind is not None:
            m = m & (self.edge_kind == kind)
        return self.edge_src[m], self.edge_dst[m], self.edge_flow[m]

    def incoming_edges(
        self, node_mask: np.ndarray, kind: int | None = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(src, dst, flow)` edges arriving at `node_mask`."""
        m = node_mask[self.edge_dst]
        if kind is not None:
            m = m & (self.edge_kind == kind)
        return self.edge_src[m], self.edge_dst[m], self.edge_flow[m]

    def trajectory_knn_graph(self, k: int = 16) -> np.ndarray:
        """Deterministic symmetric row-normalized geodesic kNN kernel `[P, P]` over `traj_embed`."""
        E = self.traj_embed.astype(np.float64)
        En = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
        P = En.shape[0]
        sim = En @ En.T
        np.fill_diagonal(sim, -np.inf)
        idx = np.argsort(-sim, axis=1, kind="mergesort")[:, :k]
        W = np.zeros((P, P), dtype=np.float64)
        rows = np.arange(P)[:, None]
        W[rows, idx] = np.maximum(sim[rows, idx], 0.0)
        W = 0.5 * (W + W.T)
        return W / np.maximum(W.sum(axis=1, keepdims=True), 1e-12)


def load_canvas(path: Path = DEFAULT_CANVAS_PATH) -> UnifiedNetworkCanvas:
    """Load the pre-compiled Network-Native UnifiedNetworkCanvas."""
    d = np.load(path)
    return UnifiedNetworkCanvas(
        n_nodes=int(d["tree_rung"].shape[0]),
        n_edges=int(d["edge_src"].shape[0]),
        n_trajectories=int(d["traj_embed"].shape[0]),
        tree_rung=d["tree_rung"],
        node_mass=d["node_mass"],
        bookmark_span=d["bookmark_span"],
        fold_smoothness=d["fold_smoothness"],
        fold_alignment=d["fold_alignment"],
        gate_value_asymmetry=d["gate_value_asymmetry"],
        internal_purity=d["internal_purity"],
        manifold_spread=d["manifold_spread"],
        local_traj_smoothness=d["local_traj_smoothness"],
        carrier_projection=d["carrier_projection"],
        decision_vs_context_focus=d["decision_vs_context_focus"],
        exit_sharpness=d["exit_sharpness"],
        root_pinning=d["root_pinning"],
        flow_continuity=d["flow_continuity"],
        flow_amplitude=d["flow_amplitude"],
        decision_flow_amplitude=d["decision_flow_amplitude"] if "decision_flow_amplitude" in d.files else d["flow_amplitude"],
        context_flow_amplitude=d["context_flow_amplitude"] if "context_flow_amplitude" in d.files else d["flow_amplitude"],
        edge_src=d["edge_src"],
        edge_dst=d["edge_dst"],
        edge_flow=d["edge_flow"],
        edge_kind=d["edge_kind"],
        traj_embed=d["traj_embed"],
        traj_active_nodes=d["traj_active_nodes"],
        traj_active_flow=d["traj_active_flow"],
        traj_context_nodes=d["traj_context_nodes"],
        traj_context_flow=d["traj_context_flow"],
    )


def run_self_test() -> None:
    t0 = time.perf_counter()
    c = load_canvas()
    dt = time.perf_counter() - t0
    assert c.n_nodes == 690400
    assert c.n_trajectories == 720
    assert c.n_edges > 900000
    assert float(c.tree_rung.min()) >= 0.0
    assert float(c.tree_rung.max()) > 10.0
    anchors = c.temporal_anchors(0.05)
    assert anchors.sum() > 1000
    # Verify Bookmarks are genuinely wired into the causal graph (outgoing & incoming edges!)
    b_out_src, _, _ = c.outgoing_edges(anchors)
    b_in_src, _, _ = c.incoming_edges(anchors)
    assert b_out_src.size > 50000 and b_in_src.size > 50000
    # Verify trajectory kNN kernel builds deterministically
    K1 = c.trajectory_knn_graph(k=16)
    K2 = c.trajectory_knn_graph(k=16)
    assert float(np.max(np.abs(K1 - K2))) == 0.0
    print(
        f"[canvas_api SELF-TEST PASS] loaded in {dt:.3f}s | nodes={c.n_nodes:,} "
        f"| edges={c.n_edges:,} | bookmark_out={b_out_src.size:,} | bookmark_in={b_in_src.size:,} "
        f"| trajectories={c.n_trajectories} | tree_rung=[{c.tree_rung.min():.2f}, {c.tree_rung.max():.2f}] "
        f"| total_mass={c.total_mass_billions():.1f}B"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
