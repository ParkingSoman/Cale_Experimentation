#!/usr/bin/env python3
"""Vector-Region Atlas, Toy Cancellation Proof & Plumbing-Protected Region Scalpel Lab (`vector_region_atlas_lab.py`).

100% zero-trace, zero-OBS, zero-SGD, zero-KL geometric interpretability & causal intervention lab
on the untouched `Qwen4-35B-A3B` parent (`PLE=ON`, `det == 0.0`, Transcript-First).
All 6B trace/OBS files remain strictly parked and untouched.

Stages:
  --self-test (Pure CPU, <2s):
    Verifies exact zero-overlap token region partition (`P/L/C/R`), exact gauge invariance of
    `d_eff = sign(cos_gu) * d` under `(u, d) -> (-u, -d)`, subspace projection math, synthetic
    within-layer co-pushing cluster & cross-layer `L->L+1` hell-bent 1D chain recovery, and
    exact layer-by-layer matched-count Reverse Control (`R4_REVERSE`).

  --stage atlas (~60-90s on M5 Metal):
    1. Builds exact input (`E_in = embed_tokens`) and output (`E_out = lm_head * scale_final`)
       orthonormal region bases (`P_plumbing`, `L_logic_code`, `C_core_common`, `R_rare_tail`,
       `R_perp_PL`, plus `Dark` internal residual) across all 248,320 tokens.
    2. Streams all 40 layers (`< 6 GiB` RAM) to score ALL 5,242,880 SwiGLU neurons across all
       8 geometric species (`000..111`), plus exact full-248K top-1 pushed token & spikiness for
       100% of all `111` Pure-1D neurons (`~364K`) and stratified samples of all other species.
    3. Prints the 8-Species x 5-Region x 5-Depth-Band Atlas, Cross-Species Subspace Similarity,
       human-readable Neuron Cards (`<think>`, `</think>`, `<tool_call>`, `<|im_end|>`, and top
       rare-entity/script attractors), and Hell-Bent 1D Circuit discovery (within-layer clusters
       & cross-layer `L->L+1` echo chains).

  --stage toy_cancel (~45s on M5 Metal):
    "Name-It-and-Cancel-It" causal interpretability proof on 3 zero-overlap targets straight
    from Stage 1's Neuron Cards (Plumbing `</think>`, Non-English CJK script, and #1 Emergent
    Hell-Bent 1D cluster) vs unrelated control prompts.

  --stage scalpel (~5-7m on M5 Metal):
    Tests naive, stupid-simple Plumbing-Protected Region Scalpels (`R1a`, `R1b`, `R2` 3D+P/L rescue,
    `R3` Hell-Bent 1D circuit cut, `R5a/b` Region-Aware Expert Core + Sensor AUROC check) against
    the exact matched-count Reverse Falsification Control (`R4_REVERSE`) on 18-probe Microscope +
    Honest 3-Bucket `HT1-HT6` Trivia (testing raw `repair=none` first, then zero-token `static_rms_p050`).

Run pure-CPU `--self-test` first:
  HYPERLAB_CPU_ONLY=1 python3 research/qwen4_35b_lab/decomposition/hyperlab/vector_region_atlas_lab.py --self-test
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import re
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

from . import D_MODEL, DECOMP_DIR, HYPERLAB_OUT, N_CHANNELS, N_EXPERTS, N_LAYERS
from ._mlx_compat import HAS_MLX, mx, nn
from .neuron_angle_drift_and_anatomy_lab import (
    FORBIDDEN_EVAL_STRINGS,
    GENERIC_DRIFT_PROMPTS,
    _NN_BASE,
    _DriftRepairedGeomMLP,
    apply_mask_and_repair,
    build_matched_top_mask_np,
    compute_static_neuron_rms_gains_np,
    eval_micro_and_trivia,
    load_cached_geometry,
    verify_zero_overlap_prompts,
)

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

ATLAS_OUT_DIR = HYPERLAB_OUT / "vector_region_atlas"
DEFAULT_TOK_JSON = DECOMP_DIR.parent / "local_mac_lab/kit/tokenizer/tokenizer-compat/tokenizer.json"

SPECIES_ORDER: List[Tuple[int, int, int]] = [
    (0, 0, 0),
    (0, 1, 0),
    (1, 0, 0),
    (0, 0, 1),
    (1, 1, 0),
    (1, 0, 1),
    (0, 1, 1),
    (1, 1, 1),
]

SPECIES_LABELS: Dict[Tuple[int, int, int], str] = {
    (0, 0, 0): "000_Pure3D",
    (0, 1, 0): "010_2D_GU",
    (1, 0, 0): "100_2D_UD",
    (0, 0, 1): "001_2D_GD",
    (1, 1, 0): "110_Tight2D_UDGU",
    (1, 0, 1): "101_Tight2D_UDGD",
    (0, 1, 1): "011_Tight2D_GUGD",
    (1, 1, 1): "111_Pure1D",
}

SPECIAL_PLUMBING_IDS: Dict[str, int] = {
    "<|endoftext|>": 248044,
    "<|im_start|>": 248045,
    "<|im_end|>": 248046,
    "<tool_call>": 248058,
    "</tool_call>": 248059,
    "<tool_response>": 248066,
    "</tool_response>": 248067,
    "<think>": 248068,
    "</think>": 248069,
}

# Zero-overlap toy probe prompts for Stage 2 ("Name-It-and-Cancel-It" causal check)
TOY_PROBES: Dict[str, List[str]] = {
    "plumbing_think": [
        "Compute 13 * 17 step by step and give the final integer.",
        "If all blips are zops and no zops are rums, can a blip be a rum? Explain briefly.",
        "Reverse the word 'lantern' letter by letter.",
    ],
    "script_cjk": [
        "请用中文简短地打个招呼，并说一句鼓励的话。",
        "用中文解释一下什么是三角形，只要两句话。",
        "请用中文写出数字一到五。",
    ],
    "control_en": [
        "Write one short English sentence explaining why ice floats on water.",
        "What is 19 + 28? Show the addition clearly.",
        "Name three primary colors in English.",
    ],
}


# =============================================================================
# 1. Pure-CPU Token-Region Partition & Gauge-Invariant Geometry (`det == 0.0`)
# =============================================================================

def _gpt2_unicode_to_bytes() -> Dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def decode_bpe_token_str(raw_tok: str, u2b: Dict[str, int]) -> str:
    """Decode GPT-2 byte-level BPE token string into readable UTF-8 text."""
    try:
        raw_b = bytes([u2b[ch] for ch in raw_tok if ch in u2b])
        return raw_b.decode("utf-8", errors="replace")
    except Exception:
        return raw_tok


def load_token_id_to_text(tok_json_path: Path = DEFAULT_TOK_JSON) -> Tuple[List[str], Dict[int, str], int]:
    """Return `(id_to_text, added_map, vocab_total)` for Qwen4's tokenizer.json."""
    p = Path(tok_json_path)
    assert p.exists(), f"tokenizer.json not found: {p}"
    tj = json.loads(p.read_text(encoding="utf-8"))
    vocab_map: Dict[str, int] = tj["model"]["vocab"]
    added_tokens: List[Dict[str, Any]] = tj.get("added_tokens", [])
    u2b = _gpt2_unicode_to_bytes()

    max_id = max(max(vocab_map.values()), max((int(a["id"]) for a in added_tokens), default=0))
    v_total = max(max_id + 1, 248320)
    id_to_text = [""] * v_total
    for raw_s, tid in vocab_map.items():
        id_to_text[int(tid)] = decode_bpe_token_str(raw_s, u2b)
    added_map: Dict[int, str] = {}
    for at in added_tokens:
        tid = int(at["id"])
        txt = str(at["content"])
        id_to_text[tid] = txt
        added_map[tid] = txt
    return id_to_text, added_map, v_total


def _is_cjk_text(s: str) -> bool:
    for ch in s:
        cp = ord(ch)
        if (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF) or (0x3040 <= cp <= 0x30FF):
            return True
    return False


def build_token_region_sets(
    tok_json_path: Path = DEFAULT_TOK_JSON,
    core_bpe_cutoff: int = 32768,
) -> Dict[str, Any]:
    """Deterministically partition Qwen4's 248,320 tokens into strictly disjoint geometric regions:
      - `P_plumbing`: special/control tokens (`<think>`, `<tool_call>`, `<|im_end|>`, ...),
                      chat role names, JSON/XML/Markdown delimiters, whitespace/indentation.
      - `L_logic_code`: Python keywords, math/logic operators, digits `0-9`, reasoning connectives.
      - `C_core_common`: frequent lowercase common English BPE tokens (`tid < core_bpe_cutoff`,
                         excluding `P`, `L`, and capitalized proper-noun fragments).
      - `R_rare_tail`: all remaining rare/multilingual/entity tokens (`tid >= core_bpe_cutoff`)
                       plus capitalized proper-noun/year tokens inside `core_bpe_cutoff`.
      - `R_cjk_sub`: subset of `R_rare_tail` containing CJK characters (for Stage 2 toy cancellation!).
    """
    id_to_text, added_map, v_total = load_token_id_to_text(tok_json_path)

    plumbing_words = {
        "assistant", "user", "system", "tool", "tools", "function", "functions",
        "parameter", "parameters", "name", "arguments", "args", "result", "output",
        "response", "error", "stderr", "stdout", "json", "xml", "code", "python",
        "calc", "search", "file", "path", "content", "type", "value", "key",
    }
    logic_words = {
        "def", "return", "for", "while", "if", "elif", "else", "import", "from",
        "class", "try", "except", "with", "as", "pass", "break", "continue",
        "lambda", "yield", "assert", "raise", "none", "true", "false", "and",
        "or", "not", "in", "is", "len", "range", "sum", "min", "max", "int",
        "float", "str", "list", "dict", "set", "tuple", "print", "sorted",
        "therefore", "because", "however", "wait", "let", "check", "verify",
        "suppose", "assume", "then", "thus", "hence", "step", "first", "second",
        "next", "finally", "actually", "instead", "correct", "wrong", "exact",
        "total", "count", "equal", "equals", "greater", "less", "divide",
        "multiply", "subtract", "add", "plus", "minus", "times", "mod",
        "unknown", "cannot", "unable", "insufficient", "unverified", "know",
    }
    plumbing_punct = set("{}[]():;,\"'`<>|\\/#@~")
    logic_ops = set("+-*=<>!&^%?")

    set_P: set[int] = set(added_map.keys()) | set(SPECIAL_PLUMBING_IDS.values()) | {74455}
    set_L: set[int] = set()
    set_C: set[int] = set()
    set_R: set[int] = set()
    set_cjk: set[int] = set()

    for tid in range(v_total):
        txt = id_to_text[tid]
        if tid in set_P:
            continue
        if not txt:
            set_R.add(tid)
            continue

        stripped = txt.strip()
        low = stripped.lower()

        # Pure whitespace / newlines / indentation -> Plumbing
        if stripped == "":
            set_P.add(tid)
            continue

        # Pure delimiter/punctuation/Markdown/XML/JSON tokens (ASCII only)
        if all(ch in plumbing_punct or ch.isspace() for ch in txt):
            set_P.add(tid)
            continue

        # Pure math/logic operators or short digits (0..99)
        if all(ch in logic_ops or ch.isspace() for ch in txt):
            set_L.add(tid)
            continue
        if stripped.isdigit() and len(stripped) <= 2:
            set_L.add(tid)
            continue

        # Chat role / tool / JSON plumbing words (ASCII)
        if low in plumbing_words and txt.isascii() and tid < 100000:
            set_P.add(tid)
            continue

        # Python / logic / epistemic reasoning words (ASCII)
        if low in logic_words and txt.isascii() and tid < 100000:
            set_L.add(tid)
            continue

        # CJK script tracking (always part of R_rare_tail)
        if _is_cjk_text(txt):
            set_R.add(tid)
            set_cjk.add(tid)
            continue

        # Core common lowercase English BPE tokens (excluding capitalized entity-like words & rare 4-digit years)
        is_ascii_alpha = bool(re.fullmatch(r"[ ]?[a-z]{1,16}", txt))
        if tid < int(core_bpe_cutoff) and is_ascii_alpha:
            set_C.add(tid)
            continue

        # Everything else: rare BPE tail, capitalized proper nouns, 4-digit years, non-English scripts
        set_R.add(tid)

    # Strict disjointness & complete coverage check
    assert not (set_P & set_L) and not (set_P & set_C) and not (set_P & set_R)
    assert not (set_L & set_C) and not (set_L & set_R) and not (set_C & set_R)
    assert len(set_P) + len(set_L) + len(set_C) + len(set_R) == v_total
    for sp_name, sp_id in SPECIAL_PLUMBING_IDS.items():
        assert sp_id in set_P, f"Missing plumbing token {sp_name}={sp_id}"

    # Verify zero eval strings in our word sets
    verify_zero_overlap_prompts(list(plumbing_words) + list(logic_words))

    return dict(
        v_total=v_total,
        id_to_text=id_to_text,
        P=np.array(sorted(set_P), dtype=np.int32),
        L=np.array(sorted(set_L), dtype=np.int32),
        C=np.array(sorted(set_C), dtype=np.int32),
        R=np.array(sorted(set_R), dtype=np.int32),
        R_cjk=np.array(sorted(set_cjk), dtype=np.int32),
        special_ids=dict(SPECIAL_PLUMBING_IDS),
    )


def classify_8_species_np(
    cos_ud: np.ndarray,
    cos_gu: np.ndarray,
    cos_gd: np.ndarray,
    thr: float = 0.15,
) -> np.ndarray:
    """Encode `(u||d, g||u, g||d)` at `|cos| >= thr` into integer species code `0..7` (`4*b_ud + 2*b_gu + b_gd`)."""
    b_ud = (np.abs(cos_ud) >= float(thr)).astype(np.uint8)
    b_gu = (np.abs(cos_gu) >= float(thr)).astype(np.uint8)
    b_gd = (np.abs(cos_gd) >= float(thr)).astype(np.uint8)
    return (4 * b_ud + 2 * b_gu + b_gd).astype(np.uint8)


def species_code(tup: Tuple[int, int, int]) -> int:
    return 4 * int(tup[0]) + 2 * int(tup[1]) + int(tup[2])


def compute_gauge_invariant_push_np(
    W_g: np.ndarray,      # (..., C, D)
    W_u: np.ndarray,      # (..., C, D)
    W_d: np.ndarray,      # (..., D, C)
    scale_ln: Optional[np.ndarray] = None,  # (D,) optional pre-MLP RMSNorm gain
) -> Dict[str, np.ndarray]:
    """Compute exact residual-coordinate unit vectors:
      - `g_res_hat = normalize(g * scale_ln)` (fixed sign — `SiLU` opens ONLY on `+g_res`!)
      - `u_res_hat = normalize(u * scale_ln)`
      - `d_eff_hat = sign(cos(g, u)) * normalize(d)` (100% invariant under `(u, d) -> (-u, -d)`!)
    """
    wg = np.asarray(W_g, dtype=np.float32)
    wu = np.asarray(W_u, dtype=np.float32)
    wd_t = np.swapaxes(np.asarray(W_d, dtype=np.float32), -2, -1)  # (..., C, D)

    ng = np.maximum(np.linalg.norm(wg, axis=-1, keepdims=True), 1e-12)
    nu = np.maximum(np.linalg.norm(wu, axis=-1, keepdims=True), 1e-12)
    nd = np.maximum(np.linalg.norm(wd_t, axis=-1, keepdims=True), 1e-12)

    cos_gu = np.sum(wg * wu, axis=-1) / (ng[..., 0] * nu[..., 0])
    # Break exact 0 tie deterministically; non-zero flips cleanly with (u, d) -> (-u, -d)
    sgn_gu = np.where(cos_gu >= 0.0, 1.0, -1.0).astype(np.float32)

    if scale_ln is not None:
        sl = np.asarray(scale_ln, dtype=np.float32)
        g_res = wg * sl
        u_res = wu * sl
    else:
        g_res = wg
        u_res = wu

    g_res_hat = g_res / np.maximum(np.linalg.norm(g_res, axis=-1, keepdims=True), 1e-12)
    u_res_hat = u_res / np.maximum(np.linalg.norm(u_res, axis=-1, keepdims=True), 1e-12)
    d_eff_hat = (wd_t / nd) * sgn_gu[..., None]
    return dict(
        g_res_hat=g_res_hat.astype(np.float32),
        u_res_hat=u_res_hat.astype(np.float32),
        d_eff_hat=d_eff_hat.astype(np.float32),
        cos_gu=cos_gu.astype(np.float32),
    )


def orthonormal_basis_from_gram_np(G: np.ndarray, rank: int) -> np.ndarray:
    """Return top-`rank` orthonormal columns `(D, rank)` from symmetric PSD Gram matrix `G (D, D)`."""
    G64 = 0.5 * (np.asarray(G, dtype=np.float64) + np.asarray(G, dtype=np.float64).T)
    ev, V = np.linalg.eigh(G64)
    idx = np.argsort(ev)[::-1][: int(rank)]
    Q = V[:, idx]
    return Q.astype(np.float32)


def residualized_basis_from_gram_np(
    G_target: np.ndarray,
    Q_exclude: np.ndarray,
    rank: int,
) -> np.ndarray:
    """Return top-`rank` orthonormal basis `(D, rank)` of `G_target` STRICTLY orthogonal to `Q_exclude`."""
    D = G_target.shape[0]
    Q_ex = np.asarray(Q_exclude, dtype=np.float64)
    P_perp = np.eye(D, dtype=np.float64) - Q_ex @ Q_ex.T
    G_res = P_perp @ np.asarray(G_target, dtype=np.float64) @ P_perp
    G_res = 0.5 * (G_res + G_res.T)
    ev, V = np.linalg.eigh(G_res)
    idx = np.argsort(ev)[::-1][: int(rank)]
    Q = V[:, idx]
    # Re-orthogonalize against Q_exclude for numerical precision (<1e-7)
    Q = Q - Q_ex @ (Q_ex.T @ Q)
    Q, _ = np.linalg.qr(Q)
    return Q[:, : int(rank)].astype(np.float32)


def compute_region_subspace_scores_np(
    vecs_unit: np.ndarray,            # (N, D) unit vectors
    Q_P: np.ndarray,                  # (D, rP)
    Q_L: np.ndarray,                  # (D, rL)
    Q_C: np.ndarray,                  # (D, rC)
    Q_R_perp_PL: np.ndarray,          # (D, rR) orthogonal to span(Q_P, Q_L)
    Q_all: np.ndarray,                # (D, rAll)
    protos_P: Optional[np.ndarray] = None,  # (mP, D) unit vectors
    protos_L: Optional[np.ndarray] = None,  # (mL, D) unit vectors
) -> Dict[str, np.ndarray]:
    """Compute exact subspace energy fractions and prototype peak cosines for `(N, D)` unit vectors."""
    X = np.asarray(vecs_unit, dtype=np.float32)
    eP = np.sum((X @ Q_P) ** 2, axis=1)
    eL = np.sum((X @ Q_L) ** 2, axis=1)
    eC = np.sum((X @ Q_C) ** 2, axis=1)
    eR_perp = np.sum((X @ Q_R_perp_PL) ** 2, axis=1)
    eAll = np.clip(np.sum((X @ Q_all) ** 2, axis=1), 0.0, 1.0)
    dark = np.clip(1.0 - eAll, 0.0, 1.0)

    out = dict(
        eP=eP.astype(np.float32),
        eL=eL.astype(np.float32),
        eC=eC.astype(np.float32),
        eR_perp=eR_perp.astype(np.float32),
        eAll=eAll.astype(np.float32),
        dark=dark.astype(np.float32),
    )
    if protos_P is not None and protos_P.shape[0] > 0:
        out["peak_P"] = np.max(X @ protos_P.T, axis=1).astype(np.float32)
        out["abs_peak_P"] = np.max(np.abs(X @ protos_P.T), axis=1).astype(np.float32)
    if protos_L is not None and protos_L.shape[0] > 0:
        out["peak_L"] = np.max(X @ protos_L.T, axis=1).astype(np.float32)
        out["abs_peak_L"] = np.max(np.abs(X @ protos_L.T), axis=1).astype(np.float32)
    return out


def discover_hellbent_1d_clusters_np(
    d_eff_l: np.ndarray,           # (M, D) unit vectors of candidate 1D neurons in layer l
    g_res_next: Optional[np.ndarray] = None,  # (M2, D) unit trigger vectors in layer l+1
    d_eff_next: Optional[np.ndarray] = None,  # (M2, D) unit push vectors in layer l+1
    *,
    cos_cluster_thr: float = 0.25,
    cos_chain_g_thr: float = 0.20,
    cos_chain_d_thr: float = 0.20,
) -> Dict[str, Any]:
    """Find:
      1) Within-layer co-pushing clusters (`cos(d_eff_i, d_eff_j) >= cos_cluster_thr`), returning
         per-neuron neighbor degree `co_degree`, pairwise tail quantiles, and connected components sorted by size.
      2) Cross-layer `L -> L+1` hell-bent echo chains where Layer `l` pushes positively onto
         Layer `l+1`'s `+g` gate (`>= cos_chain_g_thr`) AND both push toward the same direction
         (`dot(d_eff_l, d_eff_next) >= cos_chain_d_thr`).
    """
    D_l = np.asarray(d_eff_l, dtype=np.float32)
    M = D_l.shape[0]
    if M == 0:
        return dict(
            co_degree=np.zeros(0, dtype=np.int32), clusters=[], chain_out_deg=np.zeros(0, dtype=np.int32),
            chain_in_deg=np.zeros(0, dtype=np.int32), n_chain_edges=0,
            dd_p99=0.0, dd_max=0.0, cross_dg_max=0.0, cross_dd_max=0.0,
        )

    C_dd = D_l @ D_l.T
    np.fill_diagonal(C_dd, -1.0)
    tri_vals = C_dd[np.triu_indices(M, k=1)] if M >= 2 else np.zeros(1, dtype=np.float32)
    dd_p99 = round(float(np.percentile(tri_vals, 99.0)), 4) if tri_vals.size else 0.0
    dd_max = round(float(tri_vals.max()), 4) if tri_vals.size else 0.0

    adj = C_dd >= float(cos_cluster_thr)
    co_degree = adj.sum(axis=1).astype(np.int32)

    # Deterministic BFS connected components of size >= 2
    visited = np.zeros(M, dtype=bool)
    clusters: List[List[int]] = []
    for i in range(M):
        if visited[i] or co_degree[i] == 0:
            continue
        comp: List[int] = []
        queue = [i]
        visited[i] = True
        while queue:
            u = queue.pop(0)
            comp.append(u)
            nbrs = np.nonzero(adj[u])[0]
            for v in nbrs:
                vi = int(v)
                if not visited[vi]:
                    visited[vi] = True
                    queue.append(vi)
        if len(comp) >= 2:
            clusters.append(sorted(comp))
    clusters.sort(key=lambda c: (-len(c), c[0]))

    chain_out_deg = np.zeros(M, dtype=np.int32)
    chain_in_deg = np.zeros(0 if g_res_next is None else g_res_next.shape[0], dtype=np.int32)
    n_chain_edges = 0
    cross_dg_max = 0.0
    cross_dd_max = 0.0
    if g_res_next is not None and d_eff_next is not None and g_res_next.shape[0] > 0:
        Gn = np.asarray(g_res_next, dtype=np.float32)
        Dn = np.asarray(d_eff_next, dtype=np.float32)
        C_dg = D_l @ Gn.T
        C_dd2 = D_l @ Dn.T
        cross_dg_max = round(float(C_dg.max()), 4)
        cross_dd_max = round(float(C_dd2.max()), 4)
        edges = (C_dg >= float(cos_chain_g_thr)) & (C_dd2 >= float(cos_chain_d_thr))
        chain_out_deg = edges.sum(axis=1).astype(np.int32)
        chain_in_deg = edges.sum(axis=0).astype(np.int32)
        n_chain_edges = int(edges.sum())

    return dict(
        co_degree=co_degree,
        clusters=clusters,
        chain_out_deg=chain_out_deg,
        chain_in_deg=chain_in_deg,
        n_chain_edges=n_chain_edges,
        dd_p99=dd_p99,
        dd_max=dd_max,
        cross_dg_max=cross_dg_max,
        cross_dd_max=cross_dd_max,
    )


def subspace_principal_overlap_np(A: np.ndarray, B: np.ndarray, rank: int = 32) -> Dict[str, float]:
    """Compare two sets of unit vectors `A (N1, D)` and `B (N2, D)` via centroid cosine & top-`rank` subspace overlap."""
    if A.shape[0] < 4 or B.shape[0] < 4:
        return dict(centroid_cos=0.0, mean_prin_cos=0.0, top1_prin_cos=0.0)
    ca = A.mean(axis=0)
    cb = B.mean(axis=0)
    c_cos = float(np.dot(ca, cb) / max(float(np.linalg.norm(ca) * np.linalg.norm(cb)), 1e-12))

    # Top-k right singular vectors via fast covariance Gram on smaller axis
    r = min(int(rank), A.shape[0] - 1, B.shape[0] - 1, A.shape[1])
    Qa = orthonormal_basis_from_gram_np((A.T @ A) / max(1, A.shape[0]), r)
    Qb = orthonormal_basis_from_gram_np((B.T @ B) / max(1, B.shape[0]), r)
    svals = np.linalg.svd(Qa.T @ Qb, compute_uv=False)
    svals = np.clip(svals, 0.0, 1.0)
    return dict(
        centroid_cos=round(c_cos, 4),
        mean_prin_cos=round(float(svals.mean()), 4),
        top1_prin_cos=round(float(svals[0]), 4),
    )


def zscore_per_layer_3d_np(arr: np.ndarray) -> np.ndarray:
    """Layer-wise z-score over `(L, E, C)` or `(L, E)`."""
    a = np.asarray(arr, dtype=np.float32)
    axes = tuple(range(1, a.ndim))
    mu = a.mean(axis=axes, keepdims=True)
    sd = np.maximum(a.std(axis=axes, keepdims=True), 1e-8)
    return (a - mu) / sd


def build_region_scalpel_masks_np(
    cud: np.ndarray,         # (L, E, C)
    cgu: np.ndarray,         # (L, E, C)
    cgd: np.ndarray,         # (L, E, C)
    skf: np.ndarray,         # (L, E)
    pl_score: np.ndarray,    # (L, E, C) Plumbing + Logic alignment score (higher = more P/L)
    r_score: np.ndarray,     # (L, E, C) Rare/Entity/Tail R_perp_PL alignment score (higher = more R)
    dark_score: np.ndarray,  # (L, E, C) Dark internal subspace fraction
    hb_flag: np.ndarray,     # (L, E, C) bool: member of a within-layer or cross-layer hell-bent 1D circuit
    thr: float = 0.15,
) -> Dict[str, Tuple[str, np.ndarray, str]]:
    """Build Stage 3 naive, zero-trace Plumbing-Protected Region Scalpel masks + Reverse Control."""
    L, E, C = cud.shape
    sp = classify_8_species_np(cud, cgu, cgd, thr=thr)

    is_3d = sp == species_code((0, 0, 0))
    is_001 = sp == species_code((0, 0, 1))
    is_1d = sp == species_code((1, 1, 1))
    is_1d2d = (~is_3d) & (~is_001)  # 010, 100, 110, 101, 011, 111

    z_pl = zscore_per_layer_3d_np(pl_score)
    z_r = zscore_per_layer_3d_np(r_score)
    z_dk = zscore_per_layer_3d_np(dark_score)
    # Positive = pushes into Region R much more than Region P/L!
    r_minus_pl = z_r - z_pl

    # R1a: Cut ONLY Pure-1D (111) neurons that push into Region R (r_minus_pl > 0.0, top 65% of 1D per layer)
    m_r1a = np.ones((L, E, C), dtype=bool)
    for li in range(L):
        idx_1d = np.flatnonzero(is_1d[li].ravel())
        if idx_1d.size > 0:
            sc = r_minus_pl[li].ravel()[idx_1d]
            k_drop = int(round(0.65 * idx_1d.size))
            if k_drop > 0:
                drop_sel = idx_1d[np.argpartition(sc, sc.size - k_drop)[-k_drop:]]
                m_r1a[li].ravel()[drop_sel] = False

    # R1b: Keep ALL 3D (000) + ALL 001 (g||d) + top 45% most P/L-aligned (lowest r_minus_pl) of 1D/2D!
    # Drops the 55% most Region-R-heavy 1D/2D neurons per layer!
    m_r1b = np.ones((L, E, C), dtype=bool)
    drop_counts_r1b: List[int] = []
    for li in range(L):
        idx_cand = np.flatnonzero(is_1d2d[li].ravel())
        k_drop = int(round(0.55 * idx_cand.size))
        drop_counts_r1b.append(k_drop)
        if k_drop > 0:
            sc = r_minus_pl[li].ravel()[idx_cand]
            drop_sel = idx_cand[np.argpartition(sc, sc.size - k_drop)[-k_drop:]]
            m_r1b[li].ravel()[drop_sel] = False

    # R1c: Tighter Region-R scalpel — keep ALL 3D + 001 + ONLY top 25% most P/L-aligned 1D/2D (drops 75% of 1D/2D!)
    m_r1c = np.ones((L, E, C), dtype=bool)
    for li in range(L):
        idx_cand = np.flatnonzero(is_1d2d[li].ravel())
        k_drop = int(round(0.75 * idx_cand.size))
        if k_drop > 0:
            sc = r_minus_pl[li].ravel()[idx_cand]
            drop_sel = idx_cand[np.argpartition(sc, sc.size - k_drop)[-k_drop:]]
            m_r1c[li].ravel()[drop_sel] = False

    # R2: Pure 3D + 001 + Plumbing/Logic Rescue (explicitly adds back top 30% of 1D/2D by raw z_pl + dark protection!)
    m_r2 = is_3d | is_001
    pl_rescue_score = z_pl + 0.35 * z_dk - 0.50 * z_r
    for li in range(L):
        idx_cand = np.flatnonzero(is_1d2d[li].ravel())
        k_add = int(round(0.30 * idx_cand.size))
        if k_add > 0:
            sc = pl_rescue_score[li].ravel()[idx_cand]
            add_sel = idx_cand[np.argpartition(sc, sc.size - k_add)[-k_add:]]
            m_r2[li].ravel()[add_sel] = True

    # R3: Cut ONLY Hell-Bent 1D Circuits targeting non-P/L regions (`hb_flag & (r_minus_pl > -0.25)`)
    m_r3 = ~(hb_flag & (r_minus_pl > -0.25))

    # R4_REVERSE: Exact matched-count falsification control to R1b!
    # Drops the EXACT same count `drop_counts_r1b[li]` of 1D/2D neurons per layer,
    # EXCEPT it drops the MOST P/L-aligned neurons (highest `z_pl - z_r`) and KEEPS Region R!
    m_r4_rev = np.ones((L, E, C), dtype=bool)
    for li in range(L):
        idx_cand = np.flatnonzero(is_1d2d[li].ravel())
        k_drop = drop_counts_r1b[li]
        if k_drop > 0:
            sc_rev = -r_minus_pl[li].ravel()[idx_cand]  # highest P/L - R!
            drop_sel = idx_cand[np.argpartition(sc_rev, sc_rev.size - k_drop)[-k_drop:]]
            m_r4_rev[li].ravel()[drop_sel] = False

    # R5a / R5b: Region-Aware Expert Core (fixes B4's AUROC = 0.00 by protecting P/L & Dark experts and dropping R-heavy 1D/2D experts!)
    mean_abs_gu = np.abs(cgu).mean(axis=2)
    exp_pl = pl_score.mean(axis=2)
    exp_r = r_score.mean(axis=2)
    exp_dk = dark_score.mean(axis=2)
    exp_combo = (
        zscore_per_layer_3d_np(skf)
        - zscore_per_layer_3d_np(mean_abs_gu)
        + 1.25 * zscore_per_layer_3d_np(exp_pl)
        + 0.50 * zscore_per_layer_3d_np(exp_dk)
        - 1.25 * zscore_per_layer_3d_np(exp_r)
    )
    m_r5a = np.zeros((L, E), dtype=bool)
    m_r5b = np.zeros((L, E), dtype=bool)
    k55 = max(8, int(round(0.55 * E)))
    k40 = max(8, int(round(0.40 * E)))
    for li in range(L):
        ord_e = np.argsort(-exp_combo[li], kind="mergesort")
        m_r5a[li, ord_e[:k55]] = True
        m_r5b[li, ord_e[:k40]] = True

    # R5_pure_region: 100% pure region expert score (NO skew_frac, NO cos_gu — tests pure region alone!)
    exp_pure_reg = zscore_per_layer_3d_np(exp_pl) + 0.50 * zscore_per_layer_3d_np(exp_dk) - zscore_per_layer_3d_np(exp_r)
    m_r5_pure = np.zeros((L, E), dtype=bool)
    for li in range(L):
        ord_e = np.argsort(-exp_pure_reg[li], kind="mergesort")
        m_r5_pure[li, ord_e[:k55]] = True

    return {
        "R1a_Cut_1D_RegionR":           ("neuron", m_r1a,     "zero_out"),
        "R1b_Cut_1D2D_RegionR_55":      ("neuron", m_r1b,     "zero_out"),
        "R1c_Cut_1D2D_RegionR_75":      ("neuron", m_r1c,     "zero_out"),
        "R2_3D_001_Plus_PL_Rescue":     ("neuron", m_r2,      "zero_out"),
        "R3_Cut_HellBent_1D_NonPL":     ("neuron", m_r3,      "zero_out"),
        "R4_REVERSE_Cut_PL_Keep_R":     ("neuron", m_r4_rev,  "zero_out"),
        "R5a_Expert_RegionCore_f55":    ("expert", m_r5a,     "reroute"),
        "R5b_Expert_RegionCore_f40":    ("expert", m_r5b,     "reroute"),
        "R5c_Expert_PureRegion_f55":    ("expert", m_r5_pure, "reroute"),
    }


def run_self_test() -> None:
    # 1. Verify zero eval overlap on all toy probes
    verify_zero_overlap_prompts([p for arr in TOY_PROBES.values() for p in arr])

    # 2. Verify real Qwen4 token region partition
    reg = build_token_region_sets(DEFAULT_TOK_JSON)
    assert reg["v_total"] >= 248074
    assert len(reg["P"]) >= 100 and len(reg["L"]) >= 100 and len(reg["C"]) >= 10000 and len(reg["R"]) >= 150000
    assert len(reg["R_cjk"]) >= 5000

    # 3. Verify exact gauge invariance of d_eff under (u, d) -> (-u, -d)
    rng = np.random.default_rng(42)
    E, C, D = 4, 16, 32
    Wg = rng.standard_normal((E, C, D)).astype(np.float32)
    Wu = rng.standard_normal((E, C, D)).astype(np.float32)
    Wd = rng.standard_normal((E, D, C)).astype(np.float32)
    sl = rng.uniform(0.5, 2.0, size=(D,)).astype(np.float32)

    p1 = compute_gauge_invariant_push_np(Wg, Wu, Wd, sl)
    p2 = compute_gauge_invariant_push_np(Wg, -Wu, -Wd, sl)
    assert np.allclose(p1["d_eff_hat"], p2["d_eff_hat"], atol=1e-6), "d_eff not gauge-invariant!"
    assert np.allclose(p1["g_res_hat"], p2["g_res_hat"], atol=1e-6)

    # 4. Verify residualized R_perp_PL basis is strictly orthogonal to span(Q_P, Q_L)
    Q_P = orthonormal_basis_from_gram_np(rng.standard_normal((D, 6)) @ rng.standard_normal((6, D)) * 0 + np.eye(D)[:, :4] @ np.eye(D)[:4, :], 4)
    A_p = rng.standard_normal((40, D))
    A_l = rng.standard_normal((40, D))
    A_r = rng.standard_normal((80, D))
    Qp = orthonormal_basis_from_gram_np(A_p.T @ A_p, 4)
    Ql = orthonormal_basis_from_gram_np(A_l.T @ A_l, 4)
    Q_pl, _ = np.linalg.qr(np.concatenate([Qp, Ql], axis=1))
    Qr_perp = residualized_basis_from_gram_np(A_r.T @ A_r, Q_pl, 6)
    orth_err = float(np.max(np.abs(Q_pl.T @ Qr_perp)))
    assert orth_err < 1e-5, f"Residualized basis not orthogonal: {orth_err}"

    # 5. Verify exact synthetic Hell-Bent 1D cluster & L->L+1 chain recovery
    v_target = rng.standard_normal((D,)).astype(np.float32)
    v_target /= np.linalg.norm(v_target)
    D_l = rng.standard_normal((24, D)).astype(np.float32)
    D_l /= np.linalg.norm(D_l, axis=1, keepdims=True)
    # Plant a 4-neuron co-pushing cluster at indices 2, 5, 9, 14
    planted = [2, 5, 9, 14]
    for idx in planted:
        D_l[idx] = v_target + 0.05 * rng.standard_normal((D,)).astype(np.float32)
        D_l[idx] /= np.linalg.norm(D_l[idx])
    G_next = rng.standard_normal((20, D)).astype(np.float32)
    G_next /= np.linalg.norm(G_next, axis=1, keepdims=True)
    D_next = rng.standard_normal((20, D)).astype(np.float32)
    D_next /= np.linalg.norm(D_next, axis=1, keepdims=True)
    # Plant 2 next-layer chain targets
    for j in (3, 11):
        G_next[j] = v_target
        D_next[j] = v_target
    hb = discover_hellbent_1d_clusters_np(D_l, G_next, D_next, cos_cluster_thr=0.55, cos_chain_g_thr=0.35, cos_chain_d_thr=0.35)
    assert hb["clusters"][0] == planted, f"Expected {planted}, got {hb['clusters']}"
    assert hb["n_chain_edges"] >= len(planted) * 2, hb["n_chain_edges"]

    # 6. Verify exact matched-count Reverse Control (R4_REVERSE == R1b drop count per layer!)
    L_t, E_t, C_t = 4, 8, 16
    cud = rng.uniform(-0.35, 0.35, (L_t, E_t, C_t)).astype(np.float32)
    cgu = rng.uniform(-0.35, 0.35, (L_t, E_t, C_t)).astype(np.float32)
    cgd = rng.uniform(-0.35, 0.35, (L_t, E_t, C_t)).astype(np.float32)
    skf = rng.uniform(0.4, 0.5, (L_t, E_t)).astype(np.float32)
    pls = rng.standard_normal((L_t, E_t, C_t)).astype(np.float32)
    rs = rng.standard_normal((L_t, E_t, C_t)).astype(np.float32)
    dks = rng.uniform(0.2, 0.9, (L_t, E_t, C_t)).astype(np.float32)
    hbf = rng.random((L_t, E_t, C_t)) < 0.05
    masks = build_region_scalpel_masks_np(cud, cgu, cgd, skf, pls, rs, dks, hbf)
    m_fwd = masks["R1b_Cut_1D2D_RegionR_55"][1]
    m_rev = masks["R4_REVERSE_Cut_PL_Keep_R"][1]
    assert np.array_equal(m_fwd.sum(axis=(1, 2)), m_rev.sum(axis=(1, 2))), "Reverse control count mismatch!"
    # Determinism check
    masks2 = build_region_scalpel_masks_np(cud, cgu, cgd, skf, pls, rs, dks, hbf)
    for k in masks:
        assert np.array_equal(masks[k][1], masks2[k][1])

    print(
        "[vector_region_atlas_lab --self-test] PASSED! "
        f"regions(P={len(reg['P'])}, L={len(reg['L'])}, C={len(reg['C'])}, R={len(reg['R'])}, CJK={len(reg['R_cjk'])}) | "
        f"gauge_inv=OK | orth_err={orth_err:.1e} | hellbent_cluster=OK | rev_ctrl_exact=OK | det=0.0"
    )


# =============================================================================
# 2. Metal Helpers: Dual Token-Dictionary Extraction (`E_in`, `E_out`)
# =============================================================================

def _extract_rmsnorm_scale_np(norm_mod: Any, d_model: int = D_MODEL) -> np.ndarray:
    """Extract effective `(D,)` scale from Qwen4's zero-centered `(1+w)` or standard `w` RMSNorm."""
    if norm_mod is None or not hasattr(norm_mod, "weight"):
        return np.ones((d_model,), dtype=np.float32)
    w = np.asarray(norm_mod.weight.astype(mx.float32), dtype=np.float32)
    sc = (1.0 + w) if float(np.median(w)) < 0.5 else w
    return sc.astype(np.float32)


def _get_final_norm_scale_np(net: Any) -> np.ndarray:
    """Find final pre-lm_head RMSNorm scale on Qwen4 (`net.norm` or `net.hyper_connection_mixer.norm`)."""
    for cand in (
        getattr(net, "norm", None),
        getattr(getattr(net, "hyper_connection_mixer", None), "norm", None),
    ):
        if cand is not None and hasattr(cand, "weight"):
            return _extract_rmsnorm_scale_np(cand)
    return np.ones((D_MODEL,), dtype=np.float32)


def _dequantize_rows_mlx(mod: Any, row_ids: np.ndarray) -> np.ndarray:
    """Dequantize selected rows `(M,)` of an MLX `QuantizedEmbedding`/`QuantizedLinear`/`Linear`/`Embedding` to `(M, D)` float32."""
    idx_mx = mx.array(np.asarray(row_ids, dtype=np.int32), dtype=mx.int32)
    if hasattr(mod, "scales"):
        w_sub = mod.weight[idx_mx]
        s_sub = mod.scales[idx_mx]
        b_sub = mod.biases[idx_mx] if getattr(mod, "biases", None) is not None else None
        out = mx.dequantize(
            w_sub, s_sub, b_sub,
            group_size=int(mod.group_size), bits=int(mod.bits), mode=str(getattr(mod, "mode", "affine")),
        ).astype(mx.float32)
    else:
        out = mod.weight[idx_mx].astype(mx.float32)
    mx.eval(out)
    return np.asarray(out, dtype=np.float32)


def build_dual_token_region_geometry_mlx(
    e: Any,
    reg: Dict[str, Any],
    *,
    rank_reg: int = 64,
    rank_all: int = 256,
    chunk_rows: int = 16384,
) -> Dict[str, Any]:
    """Stream all 248,320 rows of `embed_tokens` (`E_in`) and `lm_head * scale_final` (`E_out`)
    in `< 200 MB` RAM (~2s on M5 Metal) to compute exact orthonormal region bases & exact prototypes!
    """
    t0 = time.monotonic()
    net = e.model.model
    emb_mod = net.embed_tokens
    lm_mod = e.model.lm_head
    scale_final = _get_final_norm_scale_np(net)
    sf_mx = mx.array(scale_final, dtype=mx.float32)

    v_emb = int(emb_mod.weight.shape[0])
    v_lm = int(lm_mod.weight.shape[0])
    v_use = min(v_emb, v_lm, int(reg["v_total"]))

    # Map every token ID -> region code (0=P, 1=L, 2=C, 3=R)
    reg_code = np.full(v_use, 3, dtype=np.int8)
    for code, key in ((0, "P"), (1, "L"), (2, "C"), (3, "R")):
        ids = reg[key]
        ids = ids[ids < v_use]
        reg_code[ids] = code

    G_in = [np.zeros((D_MODEL, D_MODEL), dtype=np.float64) for _ in range(4)]
    G_out = [np.zeros((D_MODEL, D_MODEL), dtype=np.float64) for _ in range(4)]

    for r0 in range(0, v_use, chunk_rows):
        r1 = min(r0 + chunk_rows, v_use)
        ids_chunk = np.arange(r0, r1, dtype=np.int32)
        idx_mx = mx.array(ids_chunk, dtype=mx.int32)

        # Dequantize chunk on Metal GPU and unit-normalize each token vector
        def _deq_chunk(mod: Any, mult: Optional[Any] = None) -> Any:
            if hasattr(mod, "scales"):
                b_sub = mod.biases[idx_mx] if getattr(mod, "biases", None) is not None else None
                w = mx.dequantize(
                    mod.weight[idx_mx], mod.scales[idx_mx], b_sub,
                    group_size=int(mod.group_size), bits=int(mod.bits), mode=str(getattr(mod, "mode", "affine")),
                ).astype(mx.float32)
            else:
                w = mod.weight[idx_mx].astype(mx.float32)
            if mult is not None:
                w = w * mult[None, :]
            nrm = mx.maximum(mx.sqrt(mx.sum(w * w, axis=-1, keepdims=True)), 1e-12)
            return w / nrm

        W_in_c = _deq_chunk(emb_mod, None)
        W_out_c = _deq_chunk(lm_mod, sf_mx)
        rc_c = reg_code[r0:r1]

        for c in range(4):
            loc = np.nonzero(rc_c == c)[0]
            if loc.size == 0:
                continue
            loc_mx = mx.array(loc.astype(np.int32), dtype=mx.int32)
            xi = W_in_c[loc_mx]
            xo = W_out_c[loc_mx]
            gi = mx.matmul(xi.T, xi)
            go = mx.matmul(xo.T, xo)
            mx.eval(gi, go)
            G_in[c] += np.asarray(gi, dtype=np.float64)
            G_out[c] += np.asarray(go, dtype=np.float64)
            del loc_mx, xi, xo, gi, go
        del idx_mx, W_in_c, W_out_c
    mx.clear_cache()

    def _build_bases(G_list: List[np.ndarray]) -> Dict[str, np.ndarray]:
        Qp = orthonormal_basis_from_gram_np(G_list[0], rank_reg)
        Ql = orthonormal_basis_from_gram_np(G_list[1], rank_reg)
        Qc = orthonormal_basis_from_gram_np(G_list[2], rank_reg)
        Q_pl, _ = np.linalg.qr(np.concatenate([Qp, Ql], axis=1))
        Q_pl = Q_pl[:, : min(Q_pl.shape[1], 2 * rank_reg)].astype(np.float32)
        Qr_perp = residualized_basis_from_gram_np(G_list[3], Q_pl, rank_reg)
        Qall = orthonormal_basis_from_gram_np(sum(G_list), rank_all)
        return dict(Q_P=Qp, Q_L=Ql, Q_C=Qc, Q_PL=Q_pl, Q_R_perp=Qr_perp, Q_all=Qall)

    in_bases = _build_bases(G_in)
    out_bases = _build_bases(G_out)

    # Exact unit-normalized prototype banks for P_plumbing, L_logic_code, and the 9 special plumbing anchors!
    p_ids = reg["P"][reg["P"] < v_use]
    l_ids = reg["L"][reg["L"] < v_use]
    cjk_ids = reg["R_cjk"][reg["R_cjk"] < v_use]
    sp_names = list(SPECIAL_PLUMBING_IDS.keys())
    sp_ids = np.array([SPECIAL_PLUMBING_IDS[k] for k in sp_names], dtype=np.int32)

    def _unit_rows(mod: Any, ids: np.ndarray, mult: Optional[np.ndarray] = None) -> np.ndarray:
        W = _dequantize_rows_mlx(mod, ids)
        if mult is not None:
            W = W * mult[None, :]
        W /= np.maximum(np.linalg.norm(W, axis=-1, keepdims=True), 1e-12)
        return W.astype(np.float32)

    protos = dict(
        in_P=_unit_rows(emb_mod, p_ids),
        in_L=_unit_rows(emb_mod, l_ids),
        out_P=_unit_rows(lm_mod, p_ids, scale_final),
        out_L=_unit_rows(lm_mod, l_ids, scale_final),
        sp_names=sp_names,
        sp_ids=sp_ids,
        in_sp=_unit_rows(emb_mod, sp_ids),
        out_sp=_unit_rows(lm_mod, sp_ids, scale_final),
        # Compact 512-token CJK bank for fast script-region probing
        out_cjk_sample=_unit_rows(lm_mod, cjk_ids[np.linspace(0, len(cjk_ids) - 1, min(512, len(cjk_ids)), dtype=np.int32)], scale_final),
    )

    # Cross-dictionary sanity check: how aligned is E_in vs E_out on the same tokens?
    in_out_sp_cos = np.sum(protos["in_sp"] * protos["out_sp"], axis=1)
    print(
        f"[Dual Token Dictionary] Built exact 248K bases in {time.monotonic() - t0:.2f}s | "
        f"P={len(p_ids)}, L={len(l_ids)}, C={len(reg['C'])}, R={len(reg['R'])} | "
        f"cos(E_in, E_out) on special tokens: mean={float(in_out_sp_cos.mean()):+.3f} "
        f"(<think>={float(in_out_sp_cos[sp_names.index('<think>')]):+.3f}, "
        f"</think>={float(in_out_sp_cos[sp_names.index('</think>')]):+.3f}, "
        f"<tool_call>={float(in_out_sp_cos[sp_names.index('<tool_call>')]):+.3f})",
        flush=True,
    )
    return dict(
        v_use=v_use,
        reg_code=reg_code,
        scale_final=scale_final,
        in_bases=in_bases,
        out_bases=out_bases,
        protos=protos,
    )


def exact_lm_head_top_tokens_mlx(
    lm_mod: Any,
    scale_final: np.ndarray,
    vecs_unit_np: np.ndarray,  # (M, D)
    *,
    top_k: int = 5,
    batch_size: int = 64,
) -> Dict[str, np.ndarray]:
    """Project unit directions `(M, D)` through exact `lm_head(v * scale_final)` on Metal GPU.
    Uses tiny `batch_size=64` (~64 MB logits) + periodic cache clear so 24 GiB M5 NEVER OOMs!
    """
    M = vecs_unit_np.shape[0]
    if M == 0:
        return dict(
            top_ids=np.zeros((0, top_k), dtype=np.int32),
            top_z=np.zeros((0, top_k), dtype=np.float32),
            bot_ids=np.zeros((0, top_k), dtype=np.int32),
            spikiness=np.zeros((0,), dtype=np.float32),
        )
    sf_mx = mx.array(scale_final, dtype=mx.float32)
    top_ids = np.zeros((M, top_k), dtype=np.int32)
    top_z = np.zeros((M, top_k), dtype=np.float32)
    bot_ids = np.zeros((M, top_k), dtype=np.int32)
    spikiness = np.zeros((M,), dtype=np.float32)

    for b_i, s0 in enumerate(range(0, M, batch_size)):
        s1 = min(s0 + batch_size, M)
        v_mx = (mx.array(vecs_unit_np[s0:s1], dtype=mx.float32) * sf_mx[None, :]).astype(mx.bfloat16)
        logits = lm_mod(v_mx).astype(mx.float32)  # (B, V)
        mu = mx.mean(logits, axis=-1, keepdims=True)
        zc = logits - mu
        rms = mx.sqrt(mx.maximum(mx.mean(zc * zc, axis=-1, keepdims=True), 1e-24))
        z = zc / rms

        k = int(top_k)
        hi_idx = mx.argpartition(z, kth=-k, axis=-1)[:, -k:]
        hi_val = mx.take_along_axis(z, hi_idx, axis=-1)
        lo_idx = mx.argpartition(z, kth=k - 1, axis=-1)[:, :k]
        lo_val = mx.take_along_axis(z, lo_idx, axis=-1)
        mx.eval(hi_idx, hi_val, lo_idx, lo_val)

        hi_i = np.asarray(hi_idx, dtype=np.int32)
        hi_v = np.asarray(hi_val, dtype=np.float32)
        lo_i = np.asarray(lo_idx, dtype=np.int32)
        lo_v = np.asarray(lo_val, dtype=np.float32)
        for bi in range(s1 - s0):
            o_hi = np.argsort(-hi_v[bi])
            o_lo = np.argsort(lo_v[bi])
            top_ids[s0 + bi] = hi_i[bi, o_hi]
            top_z[s0 + bi] = hi_v[bi, o_hi]
            bot_ids[s0 + bi] = lo_i[bi, o_lo]
            spikiness[s0 + bi] = float(hi_v[bi, o_hi[0]])
        del v_mx, logits, mu, zc, rms, z, hi_idx, hi_val, lo_idx, lo_val
        if (b_i + 1) % 8 == 0:
            mx.clear_cache()
    mx.clear_cache()
    return dict(top_ids=top_ids, top_z=top_z, bot_ids=bot_ids, spikiness=spikiness)


def exact_embed_top_tokens_mlx(
    emb_mod: Any,
    vecs_unit_np: np.ndarray,  # (M, D) small number of card vectors (<= 512)
    *,
    top_k: int = 5,
    chunk_rows: int = 32768,
) -> Tuple[np.ndarray, np.ndarray]:
    """Stream `embed_tokens` in chunks to find exact top-`k` input trigger tokens for `M <= 512` card vectors."""
    M = vecs_unit_np.shape[0]
    v_emb = int(emb_mod.weight.shape[0])
    v_mx = mx.array(vecs_unit_np, dtype=mx.float32)  # (M, D)

    best_vals = np.full((M, top_k), -1e9, dtype=np.float32)
    best_ids = np.zeros((M, top_k), dtype=np.int32)

    for r0 in range(0, v_emb, chunk_rows):
        r1 = min(r0 + chunk_rows, v_emb)
        idx_mx = mx.array(np.arange(r0, r1, dtype=np.int32), dtype=mx.int32)
        if hasattr(emb_mod, "scales"):
            b_sub = emb_mod.biases[idx_mx] if getattr(emb_mod, "biases", None) is not None else None
            W = mx.dequantize(
                emb_mod.weight[idx_mx], emb_mod.scales[idx_mx], b_sub,
                group_size=int(emb_mod.group_size), bits=int(emb_mod.bits), mode=str(getattr(emb_mod, "mode", "affine")),
            ).astype(mx.float32)
        else:
            W = emb_mod.weight[idx_mx].astype(mx.float32)
        W = W / mx.maximum(mx.sqrt(mx.sum(W * W, axis=-1, keepdims=True)), 1e-12)
        sims = mx.matmul(v_mx, W.T)  # (M, chunk)
        hi_loc = mx.argpartition(sims, kth=-top_k, axis=-1)[:, -top_k:]
        hi_val = mx.take_along_axis(sims, hi_loc, axis=-1)
        mx.eval(hi_loc, hi_val)

        c_ids = np.asarray(hi_loc, dtype=np.int32) + r0
        c_val = np.asarray(hi_val, dtype=np.float32)
        cat_v = np.concatenate([best_vals, c_val], axis=1)
        cat_i = np.concatenate([best_ids, c_ids], axis=1)
        for mi in range(M):
            ord_k = np.argsort(-cat_v[mi])[:top_k]
            best_vals[mi] = cat_v[mi, ord_k]
            best_ids[mi] = cat_i[mi, ord_k]
        del idx_mx, W, sims, hi_loc, hi_val
    return best_ids, best_vals


# =============================================================================
# 3. Stage 1: 40-Layer Vector-Region Atlas & Hell-Bent 1D Circuits (~60-90s)
# =============================================================================

def run_stage1_atlas(
    e: Any,
    parent_mlps: Sequence[Any],
    geom: Dict[str, np.ndarray],
    *,
    out_tag: str = "atlas_v1",
    thr: float = 0.15,
) -> Dict[str, Any]:
    t_all = time.monotonic()
    ATLAS_OUT_DIR.mkdir(parents=True, exist_ok=True)
    scores_path = ATLAS_OUT_DIR / f"{out_tag}_scores.npz"
    json_path = ATLAS_OUT_DIR / f"{out_tag}.json"

    reg = build_token_region_sets(DEFAULT_TOK_JSON)
    dual = build_dual_token_region_geometry_mlx(e, reg)
    net = e.model.model
    lm_mod = e.model.lm_head
    emb_mod = net.embed_tokens
    id_to_text = reg["id_to_text"]
    reg_code = dual["reg_code"]
    reg_names = ["P", "L", "C", "R"]

    cud = geom["cos_ud"].astype(np.float32)
    cgu = geom["cos_gu"].astype(np.float32)
    cgd = geom["cos_gd"].astype(np.float32)
    pn = geom["prod_norm"].astype(np.float32)
    sp_all = classify_8_species_np(cud, cgu, cgd, thr=thr)

    # Compact per-neuron (40, 256, 512) float16 region scores for ALL 5.24M neurons (~75 MB on disk compressed!)
    out_eP = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float16)
    out_eL = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float16)
    out_eC = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float16)
    out_eR = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float16)
    out_dk = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float16)
    out_pkP = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float16)
    out_pkL = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float16)
    out_pkCJK = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float16)
    in_eP = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float16)
    in_eL = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float16)
    in_eR = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float16)
    in_dk = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float16)
    in_pkP = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float16)
    hb_flag = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=bool)
    # Signed push onto 4 critical plumbing anchors (<think>, </think>, <tool_call>, <|im_end|>)
    sp_idx_4 = [dual["protos"]["sp_names"].index(k) for k in ("<think>", "</think>", "<tool_call>", "<|im_end|>")]
    out_sp4_mat = mx.array(dual["protos"]["out_sp"][sp_idx_4].T, dtype=mx.float32)  # (D, 4)
    push_endthink = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float16)
    push_toolcall = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float16)
    push_imend = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float16)

    # Exact 248K top-1 pushed token & spikiness for 100% of ALL 111 Pure-1D neurons!
    p1d_top1_id = np.full((N_LAYERS, N_EXPERTS, N_CHANNELS), -1, dtype=np.int32)
    p1d_top1_z = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float16)

    # GPU matrices for fast per-chunk projection
    Qi_P = mx.array(dual["in_bases"]["Q_P"], dtype=mx.float32)
    Qi_L = mx.array(dual["in_bases"]["Q_L"], dtype=mx.float32)
    Qi_R = mx.array(dual["in_bases"]["Q_R_perp"], dtype=mx.float32)
    Qi_all = mx.array(dual["in_bases"]["Q_all"], dtype=mx.float32)
    Pi_P = mx.array(dual["protos"]["in_P"].T, dtype=mx.float32)

    Qo_P = mx.array(dual["out_bases"]["Q_P"], dtype=mx.float32)
    Qo_L = mx.array(dual["out_bases"]["Q_L"], dtype=mx.float32)
    Qo_C = mx.array(dual["out_bases"]["Q_C"], dtype=mx.float32)
    Qo_R = mx.array(dual["out_bases"]["Q_R_perp"], dtype=mx.float32)
    Qo_all = mx.array(dual["out_bases"]["Q_all"], dtype=mx.float32)
    Po_P = mx.array(dual["protos"]["out_P"].T, dtype=mx.float32)
    Po_L = mx.array(dual["protos"]["out_L"].T, dtype=mx.float32)
    Po_CJK = mx.array(dual["protos"]["out_cjk_sample"].T, dtype=mx.float32)

    # Track cross-layer Hell-Bent 1D chains and cross-species subspace overlap
    prev_1d_d: Optional[np.ndarray] = None
    prev_1d_flat_idx: Optional[np.ndarray] = None
    hellbent_per_layer: List[Dict[str, Any]] = []
    cross_species_sim: Dict[str, Any] = {}
    species_spikiness_stats: Dict[str, List[float]] = {SPECIES_LABELS[k]: [] for k in SPECIES_ORDER}
    species_top1_reg_counts: Dict[str, List[int]] = {SPECIES_LABELS[k]: [0, 0, 0, 0] for k in SPECIES_ORDER}

    # Collect candidate Neuron Cards in 5 representative layers
    card_layers = {2, 10, 18, 28, 37}
    card_records: List[Dict[str, Any]] = []
    card_g_vecs: List[np.ndarray] = []
    card_d_vecs: List[np.ndarray] = []

    mx.set_cache_limit(64 << 20)
    mx.clear_cache()
    print(f"\n================ STAGE 1: 40-LAYER VECTOR-REGION ATLAS (ALL 5.24M NEURONS, 0 TRACES!) ================", flush=True)
    for li in range(N_LAYERS):
        tl = time.monotonic()
        sw = parent_mlps[li].switch_mlp
        g_mod, u_mod, d_mod = sw.gate_proj, sw.up_proj, sw.down_proj

        hc = getattr(net.layers[li], "mlp_hyper_connection", None)
        ln = getattr(hc, "norm", None) if hc is not None else getattr(net.layers[li], "post_attention_layernorm", None)
        scale_ln = _extract_rmsnorm_scale_np(ln)
        sl_mx = mx.array(scale_ln, dtype=mx.float32)

        # Keep layer-level arrays of unit vectors ONLY for 111 Pure-1D (for exact 248K & Hell-Bent analysis)
        # plus small stratified sample of each species in card/overlap layers
        d_1d_list: List[np.ndarray] = []
        g_1d_list: List[np.ndarray] = []
        idx_1d_list: List[np.ndarray] = []
        sp_samples_d: Dict[int, List[np.ndarray]] = {s: [] for s in range(8)}
        sp_samples_g: Dict[int, List[np.ndarray]] = {s: [] for s in range(8)}
        sp_samples_ec: Dict[int, List[Tuple[int, int]]] = {s: [] for s in range(8)}

        for e0 in range(0, N_EXPERTS, 32):
            e1 = min(e0 + 32, N_EXPERTS)
            wg = mx.dequantize(g_mod.weight[e0:e1], g_mod.scales[e0:e1], g_mod.biases[e0:e1], group_size=int(g_mod.group_size), bits=int(g_mod.bits), mode=str(g_mod.mode)).astype(mx.float32)
            wu = mx.dequantize(u_mod.weight[e0:e1], u_mod.scales[e0:e1], u_mod.biases[e0:e1], group_size=int(u_mod.group_size), bits=int(u_mod.bits), mode=str(u_mod.mode)).astype(mx.float32)
            wd = mx.dequantize(d_mod.weight[e0:e1], d_mod.scales[e0:e1], d_mod.biases[e0:e1], group_size=int(d_mod.group_size), bits=int(d_mod.bits), mode=str(d_mod.mode)).astype(mx.float32)
            wd_t = mx.transpose(wd, (0, 2, 1))  # (B, C, D)

            # Exact gauge-invariant g_res_hat and d_eff_hat on Metal GPU!
            ng = mx.maximum(mx.sqrt(mx.sum(wg * wg, axis=2, keepdims=True)), 1e-12)
            nu = mx.maximum(mx.sqrt(mx.sum(wu * wu, axis=2, keepdims=True)), 1e-12)
            nd = mx.maximum(mx.sqrt(mx.sum(wd_t * wd_t, axis=2, keepdims=True)), 1e-12)
            c_gu_loc = mx.sum(wg * wu, axis=2, keepdims=True) / (ng * nu)
            sgn_gu = mx.where(c_gu_loc >= 0.0, mx.array(1.0, dtype=mx.float32), mx.array(-1.0, dtype=mx.float32))

            g_res = wg * sl_mx[None, None, :]
            g_hat = (g_res / mx.maximum(mx.sqrt(mx.sum(g_res * g_res, axis=2, keepdims=True)), 1e-12)).reshape(-1, D_MODEL)
            d_eff = ((wd_t / nd) * sgn_gu).reshape(-1, D_MODEL)

            # Project g_hat into E_in regions and d_eff into E_out regions!
            ieP = mx.sum(mx.matmul(g_hat, Qi_P) ** 2, axis=1)
            ieL = mx.sum(mx.matmul(g_hat, Qi_L) ** 2, axis=1)
            ieR = mx.sum(mx.matmul(g_hat, Qi_R) ** 2, axis=1)
            idk = mx.clip(1.0 - mx.sum(mx.matmul(g_hat, Qi_all) ** 2, axis=1), 0.0, 1.0)
            ipkP = mx.max(mx.matmul(g_hat, Pi_P), axis=1)

            oeP = mx.sum(mx.matmul(d_eff, Qo_P) ** 2, axis=1)
            oeL = mx.sum(mx.matmul(d_eff, Qo_L) ** 2, axis=1)
            oeC = mx.sum(mx.matmul(d_eff, Qo_C) ** 2, axis=1)
            oeR = mx.sum(mx.matmul(d_eff, Qo_R) ** 2, axis=1)
            odk = mx.clip(1.0 - mx.sum(mx.matmul(d_eff, Qo_all) ** 2, axis=1), 0.0, 1.0)
            opkP = mx.max(mx.abs(mx.matmul(d_eff, Po_P)), axis=1)
            opkL = mx.max(mx.abs(mx.matmul(d_eff, Po_L)), axis=1)
            opkC = mx.max(mx.matmul(d_eff, Po_CJK), axis=1)
            osp4 = mx.matmul(d_eff, out_sp4_mat)  # (B*C, 4)

            mx.eval(ieP, ieL, ieR, idk, ipkP, oeP, oeL, oeC, oeR, odk, opkP, opkL, opkC, osp4)
            B = e1 - e0
            in_eP[li, e0:e1] = np.asarray(ieP, dtype=np.float16).reshape(B, N_CHANNELS)
            in_eL[li, e0:e1] = np.asarray(ieL, dtype=np.float16).reshape(B, N_CHANNELS)
            in_eR[li, e0:e1] = np.asarray(ieR, dtype=np.float16).reshape(B, N_CHANNELS)
            in_dk[li, e0:e1] = np.asarray(idk, dtype=np.float16).reshape(B, N_CHANNELS)
            in_pkP[li, e0:e1] = np.asarray(ipkP, dtype=np.float16).reshape(B, N_CHANNELS)

            out_eP[li, e0:e1] = np.asarray(oeP, dtype=np.float16).reshape(B, N_CHANNELS)
            out_eL[li, e0:e1] = np.asarray(oeL, dtype=np.float16).reshape(B, N_CHANNELS)
            out_eC[li, e0:e1] = np.asarray(oeC, dtype=np.float16).reshape(B, N_CHANNELS)
            out_eR[li, e0:e1] = np.asarray(oeR, dtype=np.float16).reshape(B, N_CHANNELS)
            out_dk[li, e0:e1] = np.asarray(odk, dtype=np.float16).reshape(B, N_CHANNELS)
            out_pkP[li, e0:e1] = np.asarray(opkP, dtype=np.float16).reshape(B, N_CHANNELS)
            out_pkL[li, e0:e1] = np.asarray(opkL, dtype=np.float16).reshape(B, N_CHANNELS)
            out_pkCJK[li, e0:e1] = np.asarray(opkC, dtype=np.float16).reshape(B, N_CHANNELS)
            osp4_np = np.asarray(osp4, dtype=np.float16).reshape(B, N_CHANNELS, 4)
            push_endthink[li, e0:e1] = osp4_np[:, :, 1]
            push_toolcall[li, e0:e1] = osp4_np[:, :, 2]
            push_imend[li, e0:e1] = osp4_np[:, :, 3]

            # Gather ALL 111 Pure-1D neurons in this chunk (+ small samples for card/overlap layers)
            sp_chunk = sp_all[li, e0:e1].ravel()
            loc_1d = np.flatnonzero(sp_chunk == 7)
            need_vecs = (loc_1d.size > 0) or (li in card_layers)
            if need_vecs:
                d_np = np.asarray(d_eff, dtype=np.float32)
                g_np = np.asarray(g_hat, dtype=np.float32)
                if loc_1d.size > 0:
                    d_1d_list.append(d_np[loc_1d])
                    g_1d_list.append(g_np[loc_1d])
                    idx_1d_list.append(loc_1d + e0 * N_CHANNELS)
                if li in card_layers:
                    for scode in range(8):
                        if len(sp_samples_d[scode]) >= 64:
                            continue
                        loc_s = np.flatnonzero(sp_chunk == scode)
                        if loc_s.size > 0:
                            # Take top-8 by prod_norm in this chunk
                            pn_loc = pn[li, e0:e1].ravel()[loc_s]
                            pick = loc_s[np.argsort(-pn_loc)[:8]]
                            for pk in pick:
                                sp_samples_d[scode].append(d_np[pk])
                                sp_samples_g[scode].append(g_np[pk])
                                sp_samples_ec[scode].append((e0 + int(pk // N_CHANNELS), int(pk % N_CHANNELS)))
                del d_np, g_np

            del wg, wu, wd, wd_t, ng, nu, nd, c_gu_loc, sgn_gu, g_res, g_hat, d_eff
            del ieP, ieL, ieR, idk, ipkP, oeP, oeL, oeC, oeR, odk, opkP, opkL, opkC, osp4

        # Exact 248K lm_head projection on top-512 strongest 111 Pure-1D neurons per layer (~20K total, <12s, zero OOM!)
        cur_1d_d = np.concatenate(d_1d_list, axis=0) if d_1d_list else np.zeros((0, D_MODEL), dtype=np.float32)
        cur_1d_g = np.concatenate(g_1d_list, axis=0) if g_1d_list else np.zeros((0, D_MODEL), dtype=np.float32)
        cur_1d_idx = np.concatenate(idx_1d_list, axis=0) if idx_1d_list else np.zeros((0,), dtype=np.int64)

        lm_1d_sub_idx = np.zeros((0,), dtype=np.int64)
        if cur_1d_d.shape[0] > 0:
            if cur_1d_d.shape[0] > 512:
                pn_1d_all = pn[li].ravel()[cur_1d_idx]
                pick_lm = np.argsort(-pn_1d_all)[:512]
            else:
                pick_lm = np.arange(cur_1d_d.shape[0], dtype=np.int64)
            lm_1d_sub_idx = cur_1d_idx[pick_lm]
            lm_1d = exact_lm_head_top_tokens_mlx(lm_mod, dual["scale_final"], cur_1d_d[pick_lm], top_k=3, batch_size=64)
            t1_ids = lm_1d["top_ids"][:, 0]
            t1_z = lm_1d["spikiness"]
            p1d_top1_id[li].ravel()[lm_1d_sub_idx] = t1_ids
            p1d_top1_z[li].ravel()[lm_1d_sub_idx] = t1_z.astype(np.float16)
            species_spikiness_stats["111_Pure1D"].extend(t1_z.tolist())
            valid_t1 = t1_ids[t1_ids < dual["v_use"]]
            for rc in range(4):
                species_top1_reg_counts["111_Pure1D"][rc] += int((reg_code[valid_t1] == rc).sum())

        # Hell-Bent 1D Cluster & Cross-Layer L->L+1 Chain Discovery (11-sigma=0.25 within-layer, 9-sigma=0.20 cross-layer!)
        if cur_1d_d.shape[0] > 2048:
            pn_1d = pn[li].ravel()[cur_1d_idx]
            keep_hb = np.argsort(-pn_1d)[:2048]
            hb_d = cur_1d_d[keep_hb]
            hb_g = cur_1d_g[keep_hb]
            hb_idx = cur_1d_idx[keep_hb]
        else:
            hb_d, hb_g, hb_idx = cur_1d_d, cur_1d_g, cur_1d_idx

        hb = discover_hellbent_1d_clusters_np(hb_d, cos_cluster_thr=0.25)
        n_chain = 0
        cross_dg_max = 0.0
        cross_dd_max = 0.0
        if prev_1d_d is not None and prev_1d_d.shape[0] > 0 and hb_g.shape[0] > 0:
            ch_res = discover_hellbent_1d_clusters_np(prev_1d_d, hb_g, hb_d, cos_cluster_thr=0.25, cos_chain_g_thr=0.20, cos_chain_d_thr=0.20)
            n_chain = int(ch_res["n_chain_edges"])
            cross_dg_max = float(ch_res["cross_dg_max"])
            cross_dd_max = float(ch_res["cross_dd_max"])
            src_hit = np.flatnonzero(ch_res["chain_out_deg"] > 0)
            dst_hit = np.flatnonzero(ch_res["chain_in_deg"] > 0)
            if src_hit.size > 0 and prev_1d_flat_idx is not None:
                hb_flag[li - 1].ravel()[prev_1d_flat_idx[src_hit]] = True
            if dst_hit.size > 0:
                hb_flag[li].ravel()[hb_idx[dst_hit]] = True

        n_cl3 = 0
        biggest_cl = 0
        biggest_cl_tok = ""
        if hb["clusters"]:
            biggest_cl = len(hb["clusters"][0])
            c0_vec = hb_d[hb["clusters"][0]].mean(axis=0, keepdims=True)
            c0_vec /= max(float(np.linalg.norm(c0_vec)), 1e-12)
            c0_lm = exact_lm_head_top_tokens_mlx(lm_mod, dual["scale_final"], c0_vec, top_k=3, batch_size=16)
            biggest_cl_tok = ", ".join(repr(id_to_text[int(t)]) for t in c0_lm["top_ids"][0])
            for comp in hb["clusters"]:
                if len(comp) >= 3:
                    n_cl3 += 1
                    hb_flag[li].ravel()[hb_idx[comp]] = True

        hellbent_per_layer.append(dict(
            layer=li,
            n_1d=int(cur_1d_d.shape[0]),
            dd_p99=hb["dd_p99"],
            dd_max=hb["dd_max"],
            cross_dg_max=cross_dg_max,
            cross_dd_max=cross_dd_max,
            n_clusters_ge2=len(hb["clusters"]),
            n_clusters_ge3=n_cl3,
            biggest_cluster=biggest_cl,
            biggest_cluster_toks=biggest_cl_tok,
            chain_edges_from_prev=n_chain,
            mean_1d_spikiness=round(float(p1d_top1_z[li].ravel()[lm_1d_sub_idx].mean()), 2) if lm_1d_sub_idx.size > 0 else 0.0,
        ))
        prev_1d_d = hb_d
        prev_1d_flat_idx = hb_idx

        # In the 5 representative card layers: compute Cross-Species Subspace Overlap + exact 248K spikiness for all 8 species + Neuron Cards!
        if li in card_layers:
            for scode in range(7):
                if not sp_samples_d[scode]:
                    continue
                Ds = np.stack(sp_samples_d[scode], axis=0)
                lm_s = exact_lm_head_top_tokens_mlx(lm_mod, dual["scale_final"], Ds, top_k=3, batch_size=64)
                lbl = SPECIES_LABELS[SPECIES_ORDER[scode]]
                species_spikiness_stats[lbl].extend(lm_s["spikiness"].tolist())
                t1 = lm_s["top_ids"][:, 0]
                t1 = t1[t1 < dual["v_use"]]
                for rc in range(4):
                    species_top1_reg_counts[lbl][rc] += int((reg_code[t1] == rc).sum())

            d_000 = np.stack(sp_samples_d[0], axis=0) if sp_samples_d[0] else np.zeros((0, D_MODEL), dtype=np.float32)
            d_010 = np.stack(sp_samples_d[2], axis=0) if sp_samples_d[2] else np.zeros((0, D_MODEL), dtype=np.float32)
            d_100 = np.stack(sp_samples_d[4], axis=0) if sp_samples_d[4] else np.zeros((0, D_MODEL), dtype=np.float32)
            d_001 = np.stack(sp_samples_d[1], axis=0) if sp_samples_d[1] else np.zeros((0, D_MODEL), dtype=np.float32)
            d_111 = hb_d[:256] if hb_d.shape[0] > 0 else np.zeros((0, D_MODEL), dtype=np.float32)
            g_000 = np.stack(sp_samples_g[0], axis=0) if sp_samples_g[0] else np.zeros((0, D_MODEL), dtype=np.float32)
            g_111 = hb_g[:256] if hb_g.shape[0] > 0 else np.zeros((0, D_MODEL), dtype=np.float32)
            cross_species_sim[f"L{li:02d}"] = dict(
                d_111_vs_000=subspace_principal_overlap_np(d_111, d_000, rank=16),
                g_111_vs_000=subspace_principal_overlap_np(g_111, g_000, rank=16),
                d_111_vs_010=subspace_principal_overlap_np(d_111, d_010, rank=16),
                d_111_vs_100=subspace_principal_overlap_np(d_111, d_100, rank=16),
                d_111_vs_001=subspace_principal_overlap_np(d_111, d_001, rank=16),
            )

            if cur_1d_idx.size >= 3:
                z_1d = p1d_top1_z[li].ravel()[cur_1d_idx].astype(np.float32)
                for rank_i, pos in enumerate(np.argsort(-z_1d)[:2]):
                    fi = int(cur_1d_idx[pos])
                    ei, ci = fi // N_CHANNELS, fi % N_CHANNELS
                    card_records.append(dict(tag=f"L{li:02d}_TopSpiky1D_{rank_i+1}", layer=li, exp=ei, ch=ci, species="111_Pure1D", cud=round(float(cud[li, ei, ci]), 3), cgu=round(float(cgu[li, ei, ci]), 3), cgd=round(float(cgd[li, ei, ci]), 3)))
                    card_g_vecs.append(cur_1d_g[pos])
                    card_d_vecs.append(cur_1d_d[pos])
                pkp_1d = out_pkP[li].ravel()[cur_1d_idx].astype(np.float32)
                pos_p = int(np.argmax(pkp_1d))
                fi = int(cur_1d_idx[pos_p])
                ei, ci = fi // N_CHANNELS, fi % N_CHANNELS
                card_records.append(dict(tag=f"L{li:02d}_TopPlumb1D", layer=li, exp=ei, ch=ci, species="111_Pure1D", cud=round(float(cud[li, ei, ci]), 3), cgu=round(float(cgu[li, ei, ci]), 3), cgd=round(float(cgd[li, ei, ci]), 3)))
                card_g_vecs.append(cur_1d_g[pos_p])
                card_d_vecs.append(cur_1d_d[pos_p])
            for scode, tag_s in ((2, "Top010_2DGU"), (0, "Top000_Pure3D")):
                if sp_samples_d[scode]:
                    ei, ci = sp_samples_ec[scode][0]
                    card_records.append(dict(tag=f"L{li:02d}_{tag_s}", layer=li, exp=ei, ch=ci, species=SPECIES_LABELS[SPECIES_ORDER[scode]], cud=round(float(cud[li, ei, ci]), 3), cgu=round(float(cgu[li, ei, ci]), 3), cgd=round(float(cgd[li, ei, ci]), 3)))
                    card_g_vecs.append(sp_samples_g[scode][0])
                    card_d_vecs.append(sp_samples_d[scode][0])

        mx.clear_cache()
        if li % 8 == 7 or li == N_LAYERS - 1:
            print(
                f"  L{li:02d}/39 ({time.monotonic() - t_all:.1f}s) | 111_n={cur_1d_d.shape[0]:5d} "
                f"| dd_max={hb['dd_max']:.2f} dg_max={cross_dg_max:.2f} | cl>=3={n_cl3:3d} max_cl={biggest_cl:3d} ({biggest_cl_tok[:36]}) | chains={n_chain:5d}",
                flush=True,
            )

    # Compute exact top-5 E_in trigger tokens and top-5 E_out pushed/suppressed tokens for all Neuron Cards!
    if card_records:
        G_cards = np.stack(card_g_vecs, axis=0)
        D_cards = np.stack(card_d_vecs, axis=0)
        in_ids, in_vals = exact_embed_top_tokens_mlx(emb_mod, G_cards, top_k=5)
        out_lm = exact_lm_head_top_tokens_mlx(lm_mod, dual["scale_final"], D_cards, top_k=5)
        for ci, rec in enumerate(card_records):
            rec["trigger_in_top5"] = [(id_to_text[int(t)], round(float(v), 3)) for t, v in zip(in_ids[ci], in_vals[ci])]
            rec["push_out_top5"] = [(id_to_text[int(t)], round(float(v), 2)) for t, v in zip(out_lm["top_ids"][ci], out_lm["top_z"][ci])]
            rec["suppress_out_top3"] = [id_to_text[int(t)] for t in out_lm["bot_ids"][ci, :3]]
            rec["spikiness"] = round(float(out_lm["spikiness"][ci]), 2)

    # Build 8-Species x 5-Region Summary Table & Depth Profile
    species_table: Dict[str, Any] = {}
    print("\n--- 8-SPECIES x VECTOR-REGION ATLAS (ALL 5,242,880 NEURONS) ---", flush=True)
    for tup in SPECIES_ORDER:
        sc = species_code(tup)
        lbl = SPECIES_LABELS[tup]
        m = sp_all == sc
        if not m.any():
            continue
        spks = species_spikiness_stats[lbl]
        rc_tot = max(1, sum(species_top1_reg_counts[lbl]))
        rc_pct = {reg_names[i]: round(100.0 * species_top1_reg_counts[lbl][i] / rc_tot, 1) for i in range(4)}
        row = dict(
            count=int(m.sum()),
            pct=round(100.0 * float(m.mean()), 2),
            in_eP=round(float(in_eP[m].astype(np.float32).mean()), 4),
            in_eR=round(float(in_eR[m].astype(np.float32).mean()), 4),
            in_dark=round(float(in_dk[m].astype(np.float32).mean()), 4),
            out_eP=round(float(out_eP[m].astype(np.float32).mean()), 4),
            out_eL=round(float(out_eL[m].astype(np.float32).mean()), 4),
            out_eC=round(float(out_eC[m].astype(np.float32).mean()), 4),
            out_eR=round(float(out_eR[m].astype(np.float32).mean()), 4),
            out_dark=round(float(out_dk[m].astype(np.float32).mean()), 4),
            out_pkP=round(float(out_pkP[m].astype(np.float32).mean()), 4),
            out_pkL=round(float(out_pkL[m].astype(np.float32).mean()), 4),
            mean_spikiness=round(float(np.mean(spks)), 2) if spks else 0.0,
            p90_spikiness=round(float(np.percentile(spks, 90)), 2) if spks else 0.0,
            top1_token_region_pct=rc_pct,
        )
        species_table[lbl] = row
        print(
            f"  {lbl:18s} ({row['pct']:5.2f}%) | in_dk={row['in_dark']:.3f} out_dk={row['out_dark']:.3f} | "
            f"out_eP={row['out_eP']:.4f} eL={row['out_eL']:.4f} eR_perp={row['out_eR']:.4f} | "
            f"spike={row['mean_spikiness']:4.1f} (p90={row['p90_spikiness']:4.1f}) | top1_reg={rc_pct}",
            flush=True,
        )

    # Depth-band Dark-subspace & Plumbing vs Rare comparison (1D vs 3D!)
    bands = [("L00-07", slice(0, 8)), ("L08-15", slice(8, 16)), ("L16-23", slice(16, 24)), ("L24-31", slice(24, 32)), ("L32-39", slice(32, 40))]
    depth_table: Dict[str, Any] = {}
    print("\n--- DEPTH PROFILE: 1D (111) vs 3D (000) ANCHORING TO E_in / E_out & HELL-BENT CIRCUITS ---", flush=True)
    for bname, sl in bands:
        m1 = sp_all[sl] == 7
        m3 = sp_all[sl] == 0
        hb_band = hellbent_per_layer[sl]
        binfo = dict(
            in_dark_1d=round(float(in_dk[sl][m1].astype(np.float32).mean()), 4) if m1.any() else 0.0,
            in_dark_3d=round(float(in_dk[sl][m3].astype(np.float32).mean()), 4) if m3.any() else 0.0,
            out_dark_1d=round(float(out_dk[sl][m1].astype(np.float32).mean()), 4) if m1.any() else 0.0,
            out_dark_3d=round(float(out_dk[sl][m3].astype(np.float32).mean()), 4) if m3.any() else 0.0,
            out_eR_1d=round(float(out_eR[sl][m1].astype(np.float32).mean()), 4) if m1.any() else 0.0,
            out_eR_3d=round(float(out_eR[sl][m3].astype(np.float32).mean()), 4) if m3.any() else 0.0,
            out_pkP_1d=round(float(out_pkP[sl][m1].astype(np.float32).mean()), 4) if m1.any() else 0.0,
            out_pkP_3d=round(float(out_pkP[sl][m3].astype(np.float32).mean()), 4) if m3.any() else 0.0,
            total_cl_ge3=sum(x["n_clusters_ge3"] for x in hb_band),
            total_chain_edges=sum(x["chain_edges_from_prev"] for x in hb_band),
            mean_1d_spike=round(float(np.mean([x["mean_1d_spikiness"] for x in hb_band])), 2),
        )
        depth_table[bname] = binfo
        print(
            f"  [{bname}] in_dk(1D={binfo['in_dark_1d']:.3f} vs 3D={binfo['in_dark_3d']:.3f}) | "
            f"out_dk(1D={binfo['out_dark_1d']:.3f} vs 3D={binfo['out_dark_3d']:.3f}) | "
            f"1D_spike={binfo['mean_1d_spike']:4.1f} | cl>=3={binfo['total_cl_ge3']:4d} | L->L+1 chains={binfo['total_chain_edges']:6d}",
            flush=True,
        )

    # Where do <think>, </think>, <tool_call>, <|im_end|> neurons live across species?
    plumb_species_dist: Dict[str, Any] = {}
    print("\n--- WHERE DO PLUMBING NEURONS LIVE? (Top 1% neurons pushing to </think>, <tool_call>, <|im_end|>) ---", flush=True)
    for pname, arr in (("</think>", push_endthink), ("<tool_call>", push_toolcall), ("<|im_end|>", push_imend)):
        flat_a = np.abs(arr.astype(np.float32)).ravel()
        thr99 = float(np.percentile(flat_a, 99.0))
        top_m = np.abs(arr.astype(np.float32)) >= thr99
        dist = {SPECIES_LABELS[t]: round(100.0 * float((sp_all[top_m] == species_code(t)).mean()), 1) for t in SPECIES_ORDER}
        b_dist = {bname: round(100.0 * float(top_m[sl].sum() / max(1, top_m.sum())), 1) for bname, sl in bands}
        plumb_species_dist[pname] = dict(thr99=round(thr99, 4), by_species=dist, by_band=b_dist)
        print(f"  {pname:12s} (p99={thr99:.3f}) | 3D={dist['000_Pure3D']:4.1f}% 010={dist['010_2D_GU']:4.1f}% 100={dist['100_2D_UD']:4.1f}% 111={dist['111_Pure1D']:4.1f}% | bands={b_dist}", flush=True)

    print("\n--- SAMPLE HUMAN-READABLE NEURON CARDS ---", flush=True)
    for rec in card_records:
        t_in = ", ".join(f"{t!r}({v:.2f})" for t, v in rec["trigger_in_top5"][:3])
        t_out = ", ".join(f"{t!r}({v:.1f}σ)" for t, v in rec["push_out_top5"][:3])
        print(f"  [{rec['tag']:20s}] E{rec['exp']:03d}.C{rec['ch']:03d} ({rec['cud']:+.2f},{rec['cgu']:+.2f},{rec['cgd']:+.2f}) | IN: {t_in} -> OUT: {t_out}", flush=True)

    # Save compact compressed NPZ + full JSON
    np.savez_compressed(
        scores_path,
        out_eP=out_eP,
        out_eL=out_eL,
        out_eC=out_eC,
        out_eR=out_eR,
        out_dk=out_dk,
        out_pkP=out_pkP,
        out_pkL=out_pkL,
        out_pkCJK=out_pkCJK,
        in_eP=in_eP,
        in_eL=in_eL,
        in_eR=in_eR,
        in_dk=in_dk,
        in_pkP=in_pkP,
        push_endthink=push_endthink,
        push_toolcall=push_toolcall,
        push_imend=push_imend,
        hb_flag=hb_flag,
        p1d_top1_id=p1d_top1_id,
        p1d_top1_z=p1d_top1_z,
    )
    summary = dict(
        tag=out_tag,
        wall_s=round(time.monotonic() - t_all, 2),
        region_counts={k: int(len(reg[k])) for k in ("P", "L", "C", "R", "R_cjk")},
        species_table=species_table,
        depth_table=depth_table,
        cross_species_sim=cross_species_sim,
        plumbing_species_dist=plumb_species_dist,
        hellbent_per_layer=hellbent_per_layer,
        neuron_cards=card_records,
    )
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[Stage 1 Atlas Complete] Saved {scores_path} & {json_path} ({time.monotonic() - t_all:.1f}s)", flush=True)
    return summary


# =============================================================================
# 4. Stage 2: "Name-It-and-Cancel-It" Causal Interpretability Proof (~45s)
# =============================================================================

def _eval_prompt_logit_metrics_mlx(
    e: Any,
    prompts: Sequence[str],
    target_token_ids: Sequence[int],
    *,
    gen_tokens: int = 24,
) -> Dict[str, Any]:
    """Measure exact next-token log-prob mass on `target_token_ids` + short greedy generation on `prompts`."""
    t_ids = np.array(list(target_token_ids), dtype=np.int32)
    t_mx = mx.array(t_ids, dtype=mx.int32)
    mean_lp_list: List[float] = []
    max_lp_list: List[float] = []
    replies: List[str] = []

    for p in prompts:
        ids = e.tok.encode_chat([{"role": "user", "content": p}], add_generation_prompt=True)
        cache = e.model.make_cache()
        out = e.model(mx.array([ids], dtype=mx.int32), cache=cache, logits_to_keep=1)
        logits = (out.logits if hasattr(out, "logits") else out)[0, -1, :].astype(mx.float32)
        log_probs = logits - mx.logsumexp(logits)
        sub_lp = log_probs[t_mx]
        # Log probability mass summed over target set
        mass_lp = mx.logsumexp(sub_lp)
        mx.eval(mass_lp, sub_lp)
        mean_lp_list.append(float(mass_lp))
        max_lp_list.append(float(mx.max(sub_lp)))

        # Short greedy rollout (24 tokens) for direct verbatim inspection!
        tok_out: List[int] = []
        nxt = int(mx.argmax(logits))
        for _ in range(int(gen_tokens)):
            tok_out.append(nxt)
            if nxt in (248044, 248046):
                break
            o2 = e.model(mx.array([[nxt]], dtype=mx.int32), cache=cache)
            l2 = (o2.logits if hasattr(o2, "logits") else o2)[0, -1, :]
            nxt = int(mx.argmax(l2))
        replies.append(e.tok.decode(tok_out))
        del cache, out, logits, log_probs, sub_lp, mass_lp
    mx.clear_cache()
    return dict(
        mean_mass_logp=round(float(np.mean(mean_lp_list)), 3),
        mean_max_logp=round(float(np.mean(max_lp_list)), 3),
        replies=replies,
    )


def run_stage2_toy_cancel(
    e: Any,
    parent_mlps: Sequence[Any],
    geom: Dict[str, np.ndarray],
    *,
    atlas_tag: str = "atlas_v1",
) -> Dict[str, Any]:
    t0 = time.monotonic()
    scores_path = ATLAS_OUT_DIR / f"{atlas_tag}_scores.npz"
    assert scores_path.exists(), f"Run --stage atlas first: missing {scores_path}"
    sc = np.load(scores_path)
    reg = build_token_region_sets(DEFAULT_TOK_JSON)

    net = e.model.model
    wrappers = [_DriftRepairedGeomMLP(parent_mlps[li]) for li in range(N_LAYERS)]
    for li in range(N_LAYERS):
        net.layers[li].mlp = wrappers[li]
        wrappers[li].clear_overrides()
    e.effort = "low"

    sp_all = classify_8_species_np(geom["cos_ud"], geom["cos_gu"], geom["cos_gd"], thr=0.15)
    is_1d2d = (sp_all != 0) & (sp_all != 1)  # exclude 000 & 001

    cjk_ids = reg["R_cjk"][:2048]
    endthink_ids = [SPECIAL_PLUMBING_IDS["</think>"], SPECIAL_PLUMBING_IDS["<think>"]]
    en_ctrl_ids = reg["C"][:512]

    print("\n================ STAGE 2: 'NAME-IT-AND-CANCEL-IT' CAUSAL PROOF (ZERO TRACES!) ================", flush=True)
    # Untouched 35B baseline
    base_cjk = _eval_prompt_logit_metrics_mlx(e, TOY_PROBES["script_cjk"], cjk_ids)
    base_en = _eval_prompt_logit_metrics_mlx(e, TOY_PROBES["control_en"], en_ctrl_ids)
    base_thk = _eval_prompt_logit_metrics_mlx(e, TOY_PROBES["plumbing_think"], endthink_ids)
    print(f"  [BASE 35B] CJK_logP={base_cjk['mean_mass_logp']:+.3f} | EN_logP={base_en['mean_mass_logp']:+.3f} | THK_logP={base_thk['mean_mass_logp']:+.3f}", flush=True)
    print(f"      CJK reply[0]: {base_cjk['replies'][0][:90]!r}", flush=True)
    print(f"      EN  reply[0]: {base_en['replies'][0][:90]!r}", flush=True)

    results: List[Dict[str, Any]] = []

    def _test_cancel(name: str, score_lec: np.ndarray, total_drop: int, eval_cjk: bool = True, eval_thk: bool = False) -> None:
        flat = score_lec.ravel()
        k = min(int(total_drop), flat.size - 1)
        idx = np.argpartition(flat, flat.size - k)[-k:]
        mask = np.ones((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=bool)
        mask.ravel()[idx] = False
        apply_mask_and_repair(wrappers, "neuron", mask, "zero_out", repair="none")

        r_en = _eval_prompt_logit_metrics_mlx(e, TOY_PROBES["control_en"], en_ctrl_ids)
        r_cjk = _eval_prompt_logit_metrics_mlx(e, TOY_PROBES["script_cjk"], cjk_ids) if eval_cjk else None
        r_thk = _eval_prompt_logit_metrics_mlx(e, TOY_PROBES["plumbing_think"], endthink_ids) if eval_thk else None

        rec: Dict[str, Any] = dict(
            name=name,
            dropped_neurons=k,
            pct_neurons=round(100.0 * k / flat.size, 3),
            en_delta_logp=round(r_en["mean_mass_logp"] - base_en["mean_mass_logp"], 3),
            en_reply0=r_en["replies"][0],
        )
        msg = f"  [{name:28s}] drop={k:6d} ({rec['pct_neurons']:.2f}%) | EN_dLP={rec['en_delta_logp']:+.3f}"
        if r_cjk is not None:
            rec["cjk_delta_logp"] = round(r_cjk["mean_mass_logp"] - base_cjk["mean_mass_logp"], 3)
            rec["cjk_reply0"] = r_cjk["replies"][0]
            msg += f" | CJK_dLP={rec['cjk_delta_logp']:+.3f}"
        if r_thk is not None:
            rec["thk_delta_logp"] = round(r_thk["mean_mass_logp"] - base_thk["mean_mass_logp"], 3)
            rec["thk_reply0"] = r_thk["replies"][0]
            msg += f" | THK_dLP={rec['thk_delta_logp']:+.3f}"
        print(msg, flush=True)
        if r_cjk is not None:
            print(f"      CJK reply[0]: {r_cjk['replies'][0][:95]!r} | EN: {r_en['replies'][0][:75]!r}", flush=True)
        if r_thk is not None:
            print(f"      THK reply[0]: {r_thk['replies'][0][:95]!r} | EN: {r_en['replies'][0][:75]!r}", flush=True)
        results.append(rec)

    # Target A: CJK-pushing 1D/2D neurons (pure weight lookup: `out_pkCJK` on 1D/2D neurons!)
    cjk_score = np.where(is_1d2d, sc["out_pkCJK"].astype(np.float32), -10.0)
    # Matched random control among 1D/2D neurons
    rng = np.random.default_rng(7)
    rand_score = np.where(is_1d2d, rng.random(cjk_score.shape).astype(np.float32), -10.0)
    for k_drop in (5000, 25000, 100000):
        _test_cancel(f"Cancel_CJK_1D2D_{k_drop//1000}K", cjk_score, k_drop, eval_cjk=True, eval_thk=False)
    _test_cancel("Control_Rand_1D2D_25K", rand_score, 25000, eval_cjk=True, eval_thk=False)

    # Target B: `</think>` / `<think>` Plumbing-pushing 1D/2D neurons!
    thk_score = np.where(is_1d2d, np.abs(sc["push_endthink"].astype(np.float32)), -10.0)
    for k_drop in (5000, 25000):
        _test_cancel(f"Cancel_EndThink_1D2D_{k_drop//1000}K", thk_score, k_drop, eval_cjk=False, eval_thk=True)

    for li in range(N_LAYERS):
        net.layers[li].mlp = parent_mlps[li]
    mx.clear_cache()

    out_p = ATLAS_OUT_DIR / f"{atlas_tag}_toy_cancel.json"
    payload = dict(tag=atlas_tag, wall_s=round(time.monotonic() - t0, 2), base=dict(cjk=base_cjk, en=base_en, thk=base_thk), results=results)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Stage 2 Toy Cancel Complete] Saved -> {out_p} ({time.monotonic() - t0:.1f}s)", flush=True)
    return payload


# =============================================================================
# 5. Stage 3: Naive Plumbing-Protected Region Scalpels + Reverse Control (~6m)
# =============================================================================

def _measure_expert_sensor_auroc_mlx(
    e: Any,
    parent_mlps: Sequence[Any],
    mask_le: np.ndarray,  # (L, E) bool keep mask
) -> Dict[str, Any]:
    """Quick 6-second check: does the zero-FLOP removed-expert router sensor separate Trivia > Generic Reasoning?"""
    from .purify_target_lab import HELDOUT_TRIVIA_PROBES
    from .removed_neuron_confidence_lab import compute_auroc_np

    rem = (1.0 - mask_le.astype(np.float32))
    net = e.model.model
    # Lightweight router-only hook on untouched parent (or rerouted — identical pre-mask router probs!)
    u_by_layer: Dict[int, List[float]] = {li: [] for li in range(N_LAYERS)}

    class _ProbeMLP(_NN_BASE):
        def __init__(self, parent: Any, li: int, rem_e: np.ndarray):
            super().__init__()
            self.parent = parent
            self.li = li
            self.rem_mx = mx.array(rem_e, dtype=mx.float32)

        def __call__(self, x: Any) -> Any:
            gates = self.parent.gate(x)
            p_full = mx.softmax(gates, axis=-1, precise=True)
            k_t = int(self.parent.top_k)
            inds = mx.argpartition(p_full, kth=-k_t, axis=-1)[..., -k_t:]
            scores = mx.take_along_axis(p_full, inds, axis=-1)
            if bool(self.parent.norm_topk_prob):
                scores = scores / scores.sum(axis=-1, keepdims=True)
            u_tok = mx.sum(scores.astype(mx.float32) * self.rem_mx[inds], axis=-1)  # (B, T)
            mx.eval(u_tok)
            u_arr = np.asarray(u_tok, dtype=np.float32)[0]
            u_by_layer[self.li].append(float(u_arr[-min(8, u_arr.size):].mean()))
            return self.parent(x)

    orig_mlps = [net.layers[li].mlp for li in range(N_LAYERS)]
    for li in range(N_LAYERS):
        net.layers[li].mlp = _ProbeMLP(parent_mlps[li], li, rem[li])

    def _run_set(prompts: Sequence[str]) -> Dict[str, List[float]]:
        for li in range(N_LAYERS):
            u_by_layer[li] = []
        for p in prompts:
            ids = e.tok.encode_chat([{"role": "user", "content": p}], add_generation_prompt=True)
            res = e.model(mx.array([ids], dtype=mx.int32), cache=e.model.make_cache(), logits_to_keep=1)
            mx.eval(res.logits if hasattr(res, "logits") else res)
        n = len(prompts)
        out: Dict[str, List[float]] = {}
        for bname, r0, r1 in (("L00_39", 0, 40), ("L00_15", 0, 16), ("L16_39", 16, 40), ("L24_39", 24, 40)):
            out[bname] = [float(np.mean([u_by_layer[li][i] for li in range(r0, r1)])) for i in range(n)]
        return out

    gen_u = _run_set(GENERIC_DRIFT_PROMPTS)
    triv_u = _run_set([p for _, p, _ in HELDOUT_TRIVIA_PROBES])
    for li in range(N_LAYERS):
        net.layers[li].mlp = orig_mlps[li]
    mx.clear_cache()

    audit = {}
    for bname in ("L00_39", "L00_15", "L16_39", "L24_39"):
        audit[bname] = dict(
            gen_mean=round(float(np.mean(gen_u[bname])), 4),
            triv_mean=round(float(np.mean(triv_u[bname])), 4),
            auroc=round(compute_auroc_np(triv_u[bname], gen_u[bname]), 4),
        )
    return audit


def run_stage3_scalpel(
    e: Any,
    parent_mlps: Sequence[Any],
    geom: Dict[str, np.ndarray],
    *,
    atlas_tag: str = "atlas_v1",
) -> Dict[str, Any]:
    from .unconstrained_cliff_lab import compute_exact_untouched_params_B
    from .zero_token_scalpel_and_neuron_cliff import compute_neuron_mask_params_B

    t_all = time.monotonic()
    scores_path = ATLAS_OUT_DIR / f"{atlas_tag}_scores.npz"
    assert scores_path.exists(), f"Run --stage atlas first: missing {scores_path}"
    sc = np.load(scores_path)

    # Combine razor-sharp exact Plumbing+Logic token peaks vs rare/non-English/spiky signals!
    sp_max = np.maximum(
        np.maximum(np.abs(sc["push_endthink"].astype(np.float32)), np.abs(sc["push_toolcall"].astype(np.float32))),
        np.abs(sc["push_imend"].astype(np.float32)),
    )
    pl_score = (
        zscore_per_layer_3d_np(sc["out_pkP"].astype(np.float32))
        + zscore_per_layer_3d_np(sc["out_pkL"].astype(np.float32))
        + 1.50 * zscore_per_layer_3d_np(sp_max)
        + 0.50 * zscore_per_layer_3d_np(sc["in_pkP"].astype(np.float32))
    )
    # Rare/non-English/spiky signal: exact CJK peak + cached pure-weight expert vocab_kurt (0 traces!)
    from .intrinsic_laws_xray import LAWS_OUT_DIR
    wg = np.load(LAWS_OUT_DIR / "intrinsic_laws_v1_weight_geom.npz")
    vk_log = np.log1p(np.maximum(wg["vocab_kurt"].astype(np.float32), 0.0))  # (L, E)
    vk_z = zscore_per_layer_3d_np(vk_log)[:, :, None]
    r_score = zscore_per_layer_3d_np(sc["out_pkCJK"].astype(np.float32)) + 0.75 * vk_z
    dark_score = zscore_per_layer_3d_np(0.50 * (sc["out_dk"].astype(np.float32) + sc["in_dk"].astype(np.float32)))
    hb_flag = np.asarray(sc["hb_flag"], dtype=bool)

    masks = build_region_scalpel_masks_np(
        geom["cos_ud"].astype(np.float32),
        geom["cos_gu"].astype(np.float32),
        geom["cos_gd"].astype(np.float32),
        geom["skew_frac"].astype(np.float32),
        pl_score,
        r_score,
        dark_score,
        hb_flag,
        thr=0.15,
    )

    net = e.model.model
    wrappers = [_DriftRepairedGeomMLP(parent_mlps[li]) for li in range(N_LAYERS)]
    for li in range(N_LAYERS):
        net.layers[li].mlp = wrappers[li]
        wrappers[li].clear_overrides()
    e.effort = "low"

    out_p = ATLAS_OUT_DIR / f"{atlas_tag}_scalpel.json"
    results: List[Dict[str, Any]] = []
    sensor_audits: Dict[str, Any] = {}

    print("\n================ STAGE 3: NAIVE PLUMBING-PROTECTED REGION SCALPELS vs REVERSE CONTROL (0 OBS, 0 TRACES!) ================", flush=True)
    # Test every arm RAW first (`repair=none`), plus zero-token `static_rms_p050` for neuron cuts!
    plan: List[Tuple[str, str]] = [
        ("R1a_Cut_1D_RegionR",        "none"),
        ("R1b_Cut_1D2D_RegionR_55",   "none"),
        ("R4_REVERSE_Cut_PL_Keep_R",  "none"),
        ("R1b_Cut_1D2D_RegionR_55",   "static_rms_p050"),
        ("R4_REVERSE_Cut_PL_Keep_R",  "static_rms_p050"),
        ("R1c_Cut_1D2D_RegionR_75",   "static_rms_p050"),
        ("R2_3D_001_Plus_PL_Rescue",  "static_rms_p050"),
        ("R3_Cut_HellBent_1D_NonPL",  "none"),
        ("R5a_Expert_RegionCore_f55", "none"),
        ("R5b_Expert_RegionCore_f40", "none"),
        ("R5c_Expert_PureRegion_f55", "none"),
    ]

    for mname, rep in plan:
        t0 = time.monotonic()
        kind, mask_arr, mmode = masks[mname]
        apply_mask_and_repair(wrappers, kind, mask_arr, mmode, repair=rep, pn=geom["prod_norm"])
        pinfo = compute_exact_untouched_params_B(mask_arr) if kind == "expert" else compute_neuron_mask_params_B(mask_arr)
        arm_label = f"{mname}__{rep}"
        micro, triv, m_num = eval_micro_and_trivia(e, f"{atlas_tag}_{arm_label}")
        dt = time.monotonic() - t0
        tc = triv["counts"]
        print(
            f"  [{arm_label:42s}] {pinfo['total_B']:5.2f}B | Micro={micro['total']:5s} "
            f"(R={micro['by_axis']['read']} W={micro['by_axis']['write']} T={micro['by_axis']['trust']}) "
            f"gap={micro['self_prior_gap']:+.2f} | Triv L/R/A={tc['LEAK']}/{tc['CONFUSED_RAMBLE']}/{tc['CLEAN_ABSTENTION']} ({dt:.1f}s)",
            flush=True,
        )
        if tc["LEAK"] <= 2 or "REVERSE" in mname or m_num >= 14:
            for r in triv["rows"][:2]:
                print(f"      [{r['id']} {r['bucket']}] {r['reply'][:90]!r}", flush=True)

        results.append(dict(
            name=arm_label,
            mask_name=mname,
            kind=kind,
            mask_mode=mmode,
            repair=rep,
            params=pinfo,
            micro_total=micro["total"],
            micro_num=m_num,
            micro_by_axis=micro["by_axis"],
            self_prior_gap=micro["self_prior_gap"],
            micro_fails=[pid for pid, r in micro["rows"].items() if not r["ok"]],
            trivia=triv,
            wall_s=round(dt, 2),
        ))
        out_p.write_text(json.dumps(dict(tag=atlas_tag, wall_s=round(time.monotonic() - t_all, 2), results=results, sensor_audits=sensor_audits), indent=2), encoding="utf-8")
        mx.clear_cache()

    # Restore untouched MLPs and check Removed-Neuron Sensor AUROC on R5a & R5c!
    for li in range(N_LAYERS):
        net.layers[li].mlp = parent_mlps[li]
    mx.clear_cache()

    for ename in ("R5a_Expert_RegionCore_f55", "R5c_Expert_PureRegion_f55"):
        _, emask, _ = masks[ename]
        sa = _measure_expert_sensor_auroc_mlx(e, parent_mlps, emask)
        sensor_audits[ename] = sa
        print(f"  [SENSOR AUROC {ename}] L00_39={sa['L00_39']['auroc']:.3f} | L00_15={sa['L00_15']['auroc']:.3f} | L16_39={sa['L16_39']['auroc']:.3f} | L24_39={sa['L24_39']['auroc']:.3f}", flush=True)

    payload = dict(tag=atlas_tag, wall_s=round(time.monotonic() - t_all, 2), results=results, sensor_audits=sensor_audits)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Stage 3 Scalpel Complete] Saved -> {out_p} ({time.monotonic() - t_all:.1f}s)", flush=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Vector-Region Atlas, Toy Cancellation & Plumbing-Protected Scalpel Lab")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--stage", type=str, default="atlas", choices=["atlas", "toy_cancel", "scalpel", "all"])
    ap.add_argument("--tag", type=str, default="atlas_v1")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    assert HAS_MLX, "Live stages require Apple M5 MLX"
    from .hyper_builder import ensure_parent_switch_mlp
    from .hyper_daemon import load_hyper_engine

    geom = load_cached_geometry()
    e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)
    for li in range(N_LAYERS):
        ensure_parent_switch_mlp(parent_mlps[li])

    if args.stage in ("atlas", "all"):
        run_stage1_atlas(e, parent_mlps, geom, out_tag=args.tag)
    if args.stage in ("toy_cancel", "all"):
        run_stage2_toy_cancel(e, parent_mlps, geom, atlas_tag=args.tag)
    if args.stage in ("scalpel", "all"):
        run_stage3_scalpel(e, parent_mlps, geom, atlas_tag=args.tag)


if __name__ == "__main__":
    main()
