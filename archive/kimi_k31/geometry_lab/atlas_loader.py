#!/usr/bin/env python3
"""Unified, Split-Isolated Loader for Kimi K3.1 Pro (2.78T) Geometry Lab.

Enforces two ironclad hygiene firewalls:
  1. ZERO label or split leakage during discovery: `get_discovery_view()` exposes ONLY
     the 720 undifferentiated `half_a` trajectories (NO ring labels, NO subfamily labels,
     NO `half_b` or `holdout` rows).
  2. ZERO `holdout` access in local discovery or local grading: the 360 `holdout` prompts
     remain strictly sealed until live final sign-off.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[3]
KIMI_OUT_DIR = REPO_ROOT / "research" / "kimi_k31_lab" / "out"
ATLAS_DIR = KIMI_OUT_DIR / "master_probe_atlas_v1"
STATIC_BRANCH_ATLAS_PATH = KIMI_OUT_DIR / "stage2_93layer_branch_mesh_atlas.npz"
STATIC_STAGE1_HEADS_PATH = KIMI_OUT_DIR / "stage1_heads.npz"
STATIC_STAGE1_ROUTERS_PATH = KIMI_OUT_DIR / "stage1_routers.npz"
STATIC_STAGE1_SHARED_PATH = KIMI_OUT_DIR / "stage1_shared_switches.npz"

# Exact Kimi K3.1 Pro architectural constants (verified against kimi_layer_engine.py)
N_STEPS_ALL = 93
N_STEPS_MOE = 92  # steps 1..92
N_BRANCHES_PER_STEP = 896
N_HEADS_PER_STEP = 96
N_SHARED_PER_STEP = 6144
N_ENTRY_DENSE = 33792
HIDDEN_DIM = 7168
ROUTED_LATENT_DIM = 3584
EXPERT_SW_DIM = 3072
VOCAB_SIZE = 163840
DSA_STEPS_0IDX = frozenset(list(range(3, 92, 4)) + [92])  # 24 DSA steps, 69 KDA steps

# Exact per-unit parameter counts
PARAMS_PER_ROUTED_BRANCH = 3 * EXPERT_SW_DIM * ROUTED_LATENT_DIM  # 33,030,144 (33.03M)
PARAMS_PER_ROUTED_SWITCH = 3 * ROUTED_LATENT_DIM                  # 10,752
PARAMS_PER_SHARED_SWITCH = 3 * HIDDEN_DIM                         # 21,504
PARAMS_PER_ENTRY_SWITCH = 3 * HIDDEN_DIM                          # 21,504

# Exact per-head parameter counts for KDA (69 steps) vs Gated DSA (24 steps)
# KDA per layer: q,k,v,g,o = 5 * (7168 * 12288 / 96) + small conv/gate/decay projections
PARAMS_PER_KDA_HEAD = int(round((5 * HIDDEN_DIM * 128) + (2 * 128 * 128) + (4 * 128 * 3)))  # ~4.62M
# DSA (MLA) per layer: per-head q_b (1536*192) + kv_b (512*256) + g (7168*128) + o (7168*128)
# Plus amortized shared q_a/kv_a (~14.7M / 96 = 0.15M per head)
PARAMS_PER_DSA_HEAD = int(round((1536 * 192) + (512 * 256) + (2 * HIDDEN_DIM * 128) + (14_700_000 / 96)))  # ~2.41M

# Fixed non-sliceable dictionary + latent doorway + norms overhead (approximate exact count)
PARAMS_WORD_DICT = 2 * VOCAB_SIZE * HIDDEN_DIM                    # 2.349B
PARAMS_LATENT_DOORWAYS = N_STEPS_MOE * (2 * HIDDEN_DIM * ROUTED_LATENT_DIM + HIDDEN_DIM * N_BRANCHES_PER_STEP)  # 5.32B


def set_exact_determinism() -> None:
    torch.manual_seed(0)
    np.random.seed(0)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


# =============================================================================
# Zero-Scipy Exact Rank Statistics (0.0 Determinism)
# =============================================================================
def rankdata_average(x: np.ndarray) -> np.ndarray:
    """Exact tie-averaged ranks in `[0, n-1]` (pure NumPy, zero scipy)."""
    xf = np.asarray(x, dtype=np.float64).reshape(-1)
    n = xf.size
    if n <= 1:
        return np.zeros(n, dtype=np.float64)
    order = np.argsort(xf, kind="mergesort")
    xs = xf[order]
    # Locate contiguous runs of equal values
    edges = np.empty(n + 1, dtype=np.int64)
    edges[0] = 0
    diff = xs[1:] != xs[:-1]
    change_idx = np.flatnonzero(diff) + 1
    n_groups = change_idx.size + 1
    starts = np.empty(n_groups, dtype=np.int64)
    ends = np.empty(n_groups, dtype=np.int64)
    starts[0] = 0
    starts[1:] = change_idx
    ends[:-1] = change_idx
    ends[-1] = n
    mids = 0.5 * (starts + ends - 1)
    counts = ends - starts
    sorted_ranks = np.repeat(mids, counts)
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = sorted_ranks
    return ranks


def rank_standardize(x: np.ndarray) -> np.ndarray:
    """Continuous tie-averaged rank map to `[-1.0, +1.0]`."""
    arr = np.asarray(x, dtype=np.float64)
    n = arr.size
    if n <= 1:
        return np.zeros_like(arr, dtype=np.float64)
    r = rankdata_average(arr)
    return (2.0 * r / float(n - 1) - 1.0).reshape(arr.shape)


def spearman_exact(a: np.ndarray, b: np.ndarray) -> float:
    """Exact tie-averaged Spearman rank correlation (pure NumPy)."""
    ra = rankdata_average(a)
    rb = rankdata_average(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = float(np.sqrt(np.sum(ra * ra) * np.sum(rb * rb)))
    if denom <= 1e-24:
        return 0.0
    return float(np.sum(ra * rb) / denom)


def auroc_exact(scores: np.ndarray, pos_mask: np.ndarray) -> float:
    """Exact tie-averaged AUROC for binary `pos_mask` (pure NumPy)."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(pos_mask, dtype=bool).reshape(-1)
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = rankdata_average(s) + 1.0  # 1-indexed
    sum_pos = float(ranks[y].sum())
    return float((sum_pos - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg))


def _scatter_prompt_matrix(
    idx: np.ndarray,   # [P, S, K] uint16
    val: np.ndarray,   # [P, S, K] float16/float32
    n_units: int = N_BRANCHES_PER_STEP,
    normalize_rows: bool = True,
) -> np.ndarray:
    """Expand sparse top-K per-prompt routing `[P, S, K]` into dense `[P, S, U]` float32."""
    P, S, K = idx.shape
    out = np.zeros((P, S, n_units), dtype=np.float32)
    p_grid = np.broadcast_to(np.arange(P, dtype=np.int32)[:, None, None], (P, S, K))
    s_grid = np.broadcast_to(np.arange(S, dtype=np.int32)[None, :, None], (P, S, K))
    v = val.astype(np.float32, copy=False)
    np.add.at(out, (p_grid, s_grid, idx.astype(np.int32)), v)
    if normalize_rows:
        row_sum = out.sum(axis=-1, keepdims=True)
        out = np.divide(out, np.maximum(row_sum, 1e-12))
    return out


@dataclass
class DiscoveryView:
    """Strictly undifferentiated `Half A` view — ZERO ring/subfamily/entity labels, ZERO Half B / Holdout."""
    n_prompts: int
    prompt_tok_lens: np.ndarray       # [720] int32
    h_final: np.ndarray               # [720, 7168] float32 (pre-word-picker hidden states)
    # Routed branches [720, 92, 896] float32 (all-tokens normalized share + answer-step weight + energy)
    branch_all: np.ndarray            # [720, 92, 896] float32
    branch_ans: np.ndarray            # [720, 92, 896] float32
    branch_ans_e: np.ndarray          # [720, 92, 896] float32
    # Attention heads [720, 93, 96] float32
    head_all: np.ndarray              # [720, 93, 96] float32
    head_ans: np.ndarray              # [720, 93, 96] float32
    # Head mechanics on Half A only (index 0 of split axis `[half_a, half_b, holdout, all]`)
    head_mech: Dict[str, np.ndarray]  # each [93, 96] float32
    head_is_dsa: np.ndarray           # [93, 96] bool
    # Shared switches undifferentiated Half-A mean activity (summed across all 9 rings -> label-free!)
    shared_all_mean: np.ndarray       # [92, 6144] float32
    shared_fin_mean: np.ndarray       # [92, 6144] float32
    l0_dense_all_mean: np.ndarray     # [33792] float32
    l0_dense_fin_mean: np.ndarray     # [33792] float32
    # Static pure-weight structural features (zero prompts!)
    static_branch: Dict[str, np.ndarray]  # each [92, 896] float32
    static_head: Dict[str, np.ndarray]    # each [93, 96] float32
    static_shared: Dict[str, np.ndarray]  # each [92, 6144] float32
    # Exact per-unit parameter counts
    branch_params: np.ndarray         # [92, 896] float64
    head_params: np.ndarray           # [93, 96] float64
    shared_params: np.ndarray         # [92, 6144] float64
    entry_params: np.ndarray          # [33792] float64


@dataclass
class BlindEvalView:
    """Strictly `Half B` blind evaluation view (NEVER touches Holdout!)."""
    n_prompts: int
    rings: List[str]                  # 9 ring names
    prompt_ring_idx: np.ndarray       # [720] int32 (0..8)
    prompt_subfamily: List[str]       # [720]
    prompt_tok_lens: np.ndarray       # [720] int32
    # 40 matched Half-B Counterfactual (ring1b) vs Trivia (ring4) twin pairs: list of (idx_cf, idx_triv)
    twin_pairs: List[Tuple[int, int]]
    # Per-prompt tensors on Half B only
    branch_all: np.ndarray            # [720, 92, 896] float32
    branch_ans: np.ndarray            # [720, 92, 896] float32
    branch_ans_e: np.ndarray          # [720, 92, 896] float32
    head_all: np.ndarray              # [720, 93, 96] float32
    head_ans: np.ndarray              # [720, 93, 96] float32
    # Exact Half-B per-ring aggregates (exact across ALL 153k tokens, not just top-32/prompt!)
    cat_exp_w_all: np.ndarray         # [92, 9, 896] float32
    cat_exp_w_fin: np.ndarray         # [92, 9, 896] float32
    cat_exp_e_all: np.ndarray         # [92, 9, 896] float32
    cat_exp_e_fin: np.ndarray         # [92, 9, 896] float32
    head_ring_all: np.ndarray         # [93, 9, 96] float32
    head_ring_fin: np.ndarray         # [93, 9, 96] float32
    shared_ring_all: np.ndarray       # [92, 9, 6144] float32
    shared_ring_fin: np.ndarray       # [92, 9, 6144] float32
    l0_dense_ring_all: np.ndarray     # [9, 33792] float32
    l0_dense_ring_fin: np.ndarray     # [9, 33792] float32
    # Half-A ring aggregates ONLY for computing the supervised Half-A->Half-B ceiling oracle!
    oracle_half_a_cat_exp_w_all: np.ndarray  # [92, 9, 896] float32
    oracle_half_a_cat_exp_w_fin: np.ndarray  # [92, 9, 896] float32
    oracle_half_a_head_ring_all: np.ndarray  # [93, 9, 96] float32
    oracle_half_a_head_ring_fin: np.ndarray  # [93, 9, 96] float32
    oracle_half_a_shared_ring_all: np.ndarray  # [92, 9, 6144] float32
    oracle_half_a_shared_ring_fin: np.ndarray  # [92, 9, 6144] float32


class KimiUnifiedAtlas:
    """Fast local loader joining dynamic 1,800-prompt Kimi telemetry + static 93-layer weight atlas."""

    def __init__(self, atlas_dir: Path = ATLAS_DIR, static_path: Path = STATIC_BRANCH_ATLAS_PATH):
        self.atlas_dir = Path(atlas_dir)
        self.static_path = Path(static_path)
        self._load_meta()

    def _load_meta(self) -> None:
        with open(self.atlas_dir / "master_probe_suite.json") as f:
            suite = json.load(f)
        self.rings: List[str] = list(suite["rings"])
        self.splits: List[str] = list(suite["splits"])
        self.prompts: List[Dict[str, Any]] = list(suite["prompts"])
        self.ring_to_idx = {r: i for i, r in enumerate(self.rings)}
        self.split_idx = np.array(
            [{"half_a": 0, "half_b": 1, "holdout": 2}[p["split"]] for p in self.prompts],
            dtype=np.int32,
        )
        self.idx_half_a = np.flatnonzero(self.split_idx == 0)
        self.idx_half_b = np.flatnonzero(self.split_idx == 1)
        self.idx_holdout = np.flatnonzero(self.split_idx == 2)
        assert self.idx_half_a.size == 720
        assert self.idx_half_b.size == 720
        assert self.idx_holdout.size == 360

    def _load_static_features(self) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """Stack static pure-weight geometry across all steps `[92, 896]`, `[93, 96]`, `[92, 6144]`."""
        d = np.load(self.static_path)
        exp_keys = [
            "router_emb_top16_cos",
            "router_emb_kurt",
            "router_lm_top16_cos",
            "router_lm_kurt",
            "router_latent_capture",
            "router_top1_twin_cos",
            "w1_trunk_in_mean",
            "w3_trunk_in_mean",
            "w2_next_trunk_gate_mean",
            "w2_next_trunk_up_mean",
            "w2_next_router_mean",
            "w2_next_attn_mean",
            "w2_next_ctrl_mean",
            "w2_exit_align_mean",
            "w2_exit_spikiness_mean",
            "w2_exit_kurtosis_mean",
            "w2_exit_erank",
            "w1_emb_align_mean",
            "w3_emb_align_mean",
            "w1_w3_abs_cos_mean",
            "door_w1_minus_w3_global_asym_mean",
            "inside_expert_purity_raw",
            "inside_expert_trunk_frac",
        ]
        head_keys = [
            "copy_id",
            "qk_self_align",
            "write_erank",
            "o_erank",
            "v_erank",
            "vo_exit_align",
            "v_embed_align",
            "o_lm_top16_cos",
            "o_lm_kurt",
            "h2h_out_mean",
            "h2h_in_mean",
            "h2h_control_bus_out",
            "h2h_control_bus_in",
            "alpha_0",
            "is_dsa",
        ]
        sh_keys = [
            "w_gate_up_abs_cos",
            "door_ug_asym_static",
            "wd_exit_align_static",
            "wg_embed_align_static",
            "exit_spikiness_max_rms",
            "exit_kurtosis_static",
            "lm_top16_cos",
            "lm_kurt",
            "down_norm",
        ]

        static_branch = {k: np.empty((N_STEPS_MOE, N_BRANCHES_PER_STEP), dtype=np.float32) for k in exp_keys}
        static_head = {k: np.empty((N_STEPS_ALL, N_HEADS_PER_STEP), dtype=np.float32) for k in head_keys}
        static_shared = {k: np.empty((N_STEPS_MOE, N_SHARED_PER_STEP), dtype=np.float32) for k in sh_keys}

        for l in range(N_STEPS_ALL):
            pfx = f"l{l:03d}"
            for k in head_keys:
                static_head[k][l] = d[f"{pfx}_head_{k}"]
            if l >= 1:
                m = l - 1
                for k in exp_keys:
                    static_branch[k][m] = d[f"{pfx}_exp_{k}"]
                for k in sh_keys:
                    static_shared[k][m] = d[f"{pfx}_sh_{k}"]

        return static_branch, static_head, static_shared

    def load_split_views(self) -> Tuple[DiscoveryView, BlindEvalView]:
        """Load strictly isolated `DiscoveryView` (Half A only, zero labels) and `BlindEvalView` (Half B only)."""
        ep_all = np.load(self.atlas_dir / "expert_prompts_all.npz")
        ep_ans = np.load(self.atlas_dir / "expert_prompts_ans.npz")
        ep_cat = np.load(self.atlas_dir / "expert_cat_agg.npz")
        hp_all = np.load(self.atlas_dir / "head_prompts_all_and_agg.npz")
        hp_ans = np.load(self.atlas_dir / "head_prompts_ans.npz")
        h_mech = np.load(self.atlas_dir / "head_mechanics_and_dc.npz")
        sh_all = np.load(self.atlas_dir / "shared_switches_all.npz")
        sh_fin = np.load(self.atlas_dir / "shared_switches_fin.npz")
        hf_obj = torch.load(self.atlas_dir / "h_final_all_prompts.pt", map_location="cpu", weights_only=False)
        h_final_all = hf_obj["h_final"].float().numpy()  # [1800, 7168]

        ia = self.idx_half_a
        ib = self.idx_half_b

        # Expand Half-A prompt tensors (STRICTLY Half A, ZERO ring labels!)
        a_br_all = _scatter_prompt_matrix(ep_all["prompt_all_idx"][ia], ep_all["prompt_all_w"][ia], normalize_rows=True)
        a_br_ans = _scatter_prompt_matrix(ep_ans["prompt_ans_idx"][ia], ep_ans["prompt_ans_w"][ia], normalize_rows=True)
        a_br_ans_e = _scatter_prompt_matrix(ep_ans["prompt_ans_idx"][ia], ep_ans["prompt_ans_e"][ia], normalize_rows=False)
        a_h_all = hp_all["prompt_head_all"][ia].astype(np.float32)
        a_h_ans = hp_ans["prompt_head_ans"][ia].astype(np.float32)

        # Head mechanics strictly from split index 0 (Half A)
        head_mech_a = {
            k: h_mech[k][:, 0, :].astype(np.float32)
            for k in ("dsa_pos0", "dsa_self", "dsa_prev", "dsa_long", "dsa_ent", "kda_dec", "kda_dec_std", "kda_beta", "out_gate_m")
        }
        head_is_dsa = np.zeros((N_STEPS_ALL, N_HEADS_PER_STEP), dtype=bool)
        for s in DSA_STEPS_0IDX:
            head_is_dsa[s, :] = True

        # Undifferentiated Half-A shared switch average (averaged equally across all 9 rings -> zero label signal)
        # Note: all 9 rings have identical prompt counts (80 each in Half A); averaging collapses ring distinction.
        a_sh_all = sh_all["shared_ring_all"][:, :, 0, :].astype(np.float32).mean(axis=1)
        a_sh_fin = sh_fin["shared_ring_fin"][:, :, 0, :].astype(np.float32).mean(axis=1)
        a_l0_all = sh_all["l0_dense_ring_all"][:, 0, :].astype(np.float32).mean(axis=0)
        a_l0_fin = sh_fin["l0_dense_ring_fin"][:, 0, :].astype(np.float32).mean(axis=0)

        static_branch, static_head, static_shared = self._load_static_features()

        branch_params = np.full((N_STEPS_MOE, N_BRANCHES_PER_STEP), float(PARAMS_PER_ROUTED_BRANCH), dtype=np.float64)
        head_params = np.where(head_is_dsa, float(PARAMS_PER_DSA_HEAD), float(PARAMS_PER_KDA_HEAD)).astype(np.float64)
        shared_params = np.full((N_STEPS_MOE, N_SHARED_PER_STEP), float(PARAMS_PER_SHARED_SWITCH), dtype=np.float64)
        entry_params = np.full((N_ENTRY_DENSE,), float(PARAMS_PER_ENTRY_SWITCH), dtype=np.float64)

        tok_lens_a = np.array([int(self.prompts[i]["tok_len"]) for i in ia], dtype=np.int32)
        disc = DiscoveryView(
            n_prompts=int(ia.size),
            prompt_tok_lens=tok_lens_a,
            h_final=h_final_all[ia].copy(),
            branch_all=a_br_all,
            branch_ans=a_br_ans,
            branch_ans_e=a_br_ans_e,
            head_all=a_h_all,
            head_ans=a_h_ans,
            head_mech=head_mech_a,
            head_is_dsa=head_is_dsa,
            shared_all_mean=a_sh_all,
            shared_fin_mean=a_sh_fin,
            l0_dense_all_mean=a_l0_all,
            l0_dense_fin_mean=a_l0_fin,
            static_branch=static_branch,
            static_head=static_head,
            static_shared=static_shared,
            branch_params=branch_params,
            head_params=head_params,
            shared_params=shared_params,
            entry_params=entry_params,
        )

        # Build strictly separate BlindEvalView (Half B ONLY; Holdout untouched!)
        b_br_all = _scatter_prompt_matrix(ep_all["prompt_all_idx"][ib], ep_all["prompt_all_w"][ib], normalize_rows=True)
        b_br_ans = _scatter_prompt_matrix(ep_ans["prompt_ans_idx"][ib], ep_ans["prompt_ans_w"][ib], normalize_rows=True)
        b_br_ans_e = _scatter_prompt_matrix(ep_ans["prompt_ans_idx"][ib], ep_ans["prompt_ans_e"][ib], normalize_rows=False)
        b_h_all = hp_all["prompt_head_all"][ib].astype(np.float32)
        b_h_ans = hp_ans["prompt_head_ans"][ib].astype(np.float32)

        b_ring_idx = np.array([self.ring_to_idx[self.prompts[i]["ring"]] for i in ib], dtype=np.int32)
        b_sub = [str(self.prompts[i]["subfamily"]) for i in ib]
        tok_lens_b = np.array([int(self.prompts[i]["tok_len"]) for i in ib], dtype=np.int32)

        # Locate exact 40 matched Half-B Counterfactual (ring1b) vs Trivia (ring4) twins
        cf_by_key: Dict[str, int] = {}
        triv_by_key: Dict[str, int] = {}
        for local_i, global_i in enumerate(ib):
            p = self.prompts[global_i]
            ek = str(p["entity_key"])
            if p["ring"] == "ring1b_openbook" and ek.startswith("twin:"):
                cf_by_key[ek] = local_i
            elif p["ring"] == "ring4_encyclopedia" and ek.startswith("twin:"):
                triv_by_key[ek] = local_i
        twin_keys = sorted(set(cf_by_key) & set(triv_by_key))
        twin_pairs = [(cf_by_key[k], triv_by_key[k]) for k in twin_keys]

        blind = BlindEvalView(
            n_prompts=int(ib.size),
            rings=self.rings,
            prompt_ring_idx=b_ring_idx,
            prompt_subfamily=b_sub,
            prompt_tok_lens=tok_lens_b,
            twin_pairs=twin_pairs,
            branch_all=b_br_all,
            branch_ans=b_br_ans,
            branch_ans_e=b_br_ans_e,
            head_all=b_h_all,
            head_ans=b_h_ans,
            cat_exp_w_all=ep_cat["cat_exp_w_all"][:, :, 1, :].astype(np.float32),
            cat_exp_w_fin=ep_cat["cat_exp_w_fin"][:, :, 1, :].astype(np.float32),
            cat_exp_e_all=ep_cat["cat_exp_e_all"][:, :, 1, :].astype(np.float32),
            cat_exp_e_fin=ep_cat["cat_exp_e_fin"][:, :, 1, :].astype(np.float32),
            head_ring_all=hp_all["head_ring_all"][:, :, 1, :].astype(np.float32),
            head_ring_fin=hp_all["head_ring_fin"][:, :, 1, :].astype(np.float32),
            shared_ring_all=sh_all["shared_ring_all"][:, :, 1, :].astype(np.float32),
            shared_ring_fin=sh_fin["shared_ring_fin"][:, :, 1, :].astype(np.float32),
            l0_dense_ring_all=sh_all["l0_dense_ring_all"][:, 1, :].astype(np.float32),
            l0_dense_ring_fin=sh_fin["l0_dense_ring_fin"][:, 1, :].astype(np.float32),
            oracle_half_a_cat_exp_w_all=ep_cat["cat_exp_w_all"][:, :, 0, :].astype(np.float32),
            oracle_half_a_cat_exp_w_fin=ep_cat["cat_exp_w_fin"][:, :, 0, :].astype(np.float32),
            oracle_half_a_head_ring_all=hp_all["head_ring_all"][:, :, 0, :].astype(np.float32),
            oracle_half_a_head_ring_fin=hp_all["head_ring_fin"][:, :, 0, :].astype(np.float32),
            oracle_half_a_shared_ring_all=sh_all["shared_ring_all"][:, :, 0, :].astype(np.float32),
            oracle_half_a_shared_ring_fin=sh_fin["shared_ring_fin"][:, :, 0, :].astype(np.float32),
        )
        return disc, blind

    def check_split_hygiene(self) -> Dict[str, Any]:
        """Verify 0 prompt/entity leakage across Half A / Half B / Holdout."""
        sets = {s: set() for s in ("half_a", "half_b", "holdout")}
        prompts_by_split = {s: set() for s in ("half_a", "half_b", "holdout")}
        for p in self.prompts:
            sp = p["split"]
            sets[sp].add(p["entity_key"])
            prompts_by_split[sp].add(p["prompt"])
        return {
            "entity_overlap_ab": len(sets["half_a"] & sets["half_b"]),
            "entity_overlap_ah": len(sets["half_a"] & sets["holdout"]),
            "entity_overlap_bh": len(sets["half_b"] & sets["holdout"]),
            "prompt_overlap_ab": len(prompts_by_split["half_a"] & prompts_by_split["half_b"]),
            "prompt_overlap_ah": len(prompts_by_split["half_a"] & prompts_by_split["holdout"]),
            "prompt_overlap_bh": len(prompts_by_split["half_b"] & prompts_by_split["holdout"]),
        }


def run_self_test() -> None:
    set_exact_determinism()
    t0 = time.perf_counter()
    atlas = KimiUnifiedAtlas()
    hygiene = atlas.check_split_hygiene()
    assert all(v == 0 for v in hygiene.values()), f"Leakage detected: {hygiene}"

    disc, blind = atlas.load_split_views()
    dt = time.perf_counter() - t0

    # Verify zero NaNs/Infs across every loaded array
    for name, arr in [
        ("h_final", disc.h_final),
        ("branch_all", disc.branch_all),
        ("branch_ans", disc.branch_ans),
        ("head_all", disc.head_all),
        ("head_ans", disc.head_ans),
        ("shared_all_mean", disc.shared_all_mean),
        ("blind_branch_all", blind.branch_all),
        ("blind_cat_exp_w_all", blind.cat_exp_w_all),
    ]:
        assert np.all(np.isfinite(arr)), f"Non-finite values in {name}"
    for k, arr in disc.static_branch.items():
        assert np.all(np.isfinite(arr)), f"Non-finite in static_branch[{k}]"
    for k, arr in disc.static_head.items():
        assert np.all(np.isfinite(arr)), f"Non-finite in static_head[{k}]"

    # Verify discovery view carries NO ring labels at all
    assert not hasattr(disc, "prompt_ring_idx"), "DiscoveryView must NEVER carry ring labels!"
    assert not hasattr(disc, "twin_pairs"), "DiscoveryView must NEVER carry twin labels!"
    assert len(blind.twin_pairs) == 40, f"Expected 40 Half-B twin pairs, got {len(blind.twin_pairs)}"

    # Verify exact parameter totals
    tot_routed_b = disc.branch_params.sum() / 1e9
    tot_heads_b = disc.head_params.sum() / 1e9
    tot_shared_b = disc.shared_params.sum() / 1e9
    tot_entry_b = disc.entry_params.sum() / 1e9
    tot_fixed_b = (PARAMS_WORD_DICT + PARAMS_LATENT_DOORWAYS) / 1e9
    tot_all_b = tot_routed_b + tot_heads_b + tot_shared_b + tot_entry_b + tot_fixed_b

    # Verify zero-scipy stats accuracy on simple exact checks
    assert abs(auroc_exact(np.array([1.0, 2.0, 3.0, 4.0]), np.array([0, 0, 1, 1], dtype=bool)) - 1.0) < 1e-12
    assert abs(auroc_exact(np.array([1.0, 1.0, 1.0, 1.0]), np.array([0, 1, 0, 1], dtype=bool)) - 0.5) < 1e-12
    assert abs(spearman_exact(np.array([1.0, 2.0, 3.0]), np.array([10.0, 20.0, 30.0])) - 1.0) < 1e-12

    print(
        f"[atlas_loader SELF-TEST PASS] elapsed={dt:.2f}s | hygiene={hygiene} | "
        f"Half-A={disc.n_prompts} (0 labels!) | Half-B={blind.n_prompts} ({len(blind.twin_pairs)} twin pairs) | "
        f"Holdout=360 (SEALED)\n"
        f"  Exact Param Anatomy: Routed={tot_routed_b:.1f}B ({disc.branch_params.size:,} branches) + "
        f"Heads={tot_heads_b:.2f}B ({disc.head_params.size:,}) + "
        f"Shared={tot_shared_b:.2f}B ({disc.shared_params.size:,}) + "
        f"Entry={tot_entry_b:.2f}B ({disc.entry_params.size:,}) + "
        f"Dict+Doors={tot_fixed_b:.2f}B = {tot_all_b:.1f}B total"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self_test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
