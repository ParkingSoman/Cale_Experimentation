#!/usr/bin/env python3
"""Network-Native Geometry Canvas API (`canvas_api.py`).

The ONLY data interface imported by pure geometry discovery scripts under
`research/kimi_k31_lab/geometry_canvas/`.

Exposes ONE unified continuous computational manifold:
  - Continuous logical `tree_rung` depth (never discrete storage shelves)
  - Continuous `fold_smoothness`, `fold_alignment`, `manifold_spread`, `exit_sharpness`,
    `root_pinning`, `flow_continuity`, `flow_amplitude`, and `node_mass`
  - Continuous `bookmark_span` (temporal reach across positions)
  - Directed causal wiring (`edge_src`, `edge_dst`, `edge_flow`)
  - Unlabeled trajectory embeddings & active flows (`traj_embed`, `traj_active_nodes`, `traj_active_flow`)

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
    manifold_spread: np.ndarray
    exit_sharpness: np.ndarray
    root_pinning: np.ndarray
    flow_continuity: np.ndarray
    flow_amplitude: np.ndarray
    # Directed causal wiring graph [E]
    edge_src: np.ndarray
    edge_dst: np.ndarray
    edge_flow: np.ndarray
    # Unlabeled trajectory manifold [P, 64] & top-active node flows [P, K]
    traj_embed: np.ndarray
    traj_active_nodes: np.ndarray
    traj_active_flow: np.ndarray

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

    def outgoing_edges(self, node_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(src, dst, flow)` edges leaving `node_mask`."""
        m = node_mask[self.edge_src]
        return self.edge_src[m], self.edge_dst[m], self.edge_flow[m]

    def incoming_edges(self, node_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(src, dst, flow)` edges arriving at `node_mask`."""
        m = node_mask[self.edge_dst]
        return self.edge_src[m], self.edge_dst[m], self.edge_flow[m]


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
        manifold_spread=d["manifold_spread"],
        exit_sharpness=d["exit_sharpness"],
        root_pinning=d["root_pinning"],
        flow_continuity=d["flow_continuity"],
        flow_amplitude=d["flow_amplitude"],
        edge_src=d["edge_src"],
        edge_dst=d["edge_dst"],
        edge_flow=d["edge_flow"],
        traj_embed=d["traj_embed"],
        traj_active_nodes=d["traj_active_nodes"],
        traj_active_flow=d["traj_active_flow"],
    )


def run_self_test() -> None:
    t0 = time.perf_counter()
    c = load_canvas()
    dt = time.perf_counter() - t0
    assert c.n_nodes == 690400
    assert c.n_trajectories == 720
    assert c.n_edges > 100000
    assert float(c.tree_rung.min()) >= 0.0
    assert float(c.tree_rung.max()) > 10.0
    assert c.temporal_anchors(0.05).sum() > 1000
    print(
        f"[canvas_api SELF-TEST PASS] loaded in {dt:.3f}s | nodes={c.n_nodes:,} "
        f"| edges={c.n_edges:,} | trajectories={c.n_trajectories} "
        f"| tree_rung=[{c.tree_rung.min():.2f}, {c.tree_rung.max():.2f}] "
        f"| total_mass={c.total_mass_billions():.1f}B"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
