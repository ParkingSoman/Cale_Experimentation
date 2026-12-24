#!/usr/bin/env python3
r"""
Unified Experiment U4: Closed-Form Cooperative Residual-Shrinkage + Drift-Repair Cascade (`exp_u4_coop_drift_repair_bf16.py`)
==============================================================================================================================
Tests our & Astra's unified zero-SGD breakthrough on warm H100 (`0.0s` reload, `0` SGD, `0` quant, `PLE=OFF`,
`TF32=False`, `det==0.0`, `no_dc==0.0`) to shatter the static-compression cliff (`Irred = 0.002` in U2!):

  1. **Expanded `N ~ 16,000`-Token Strictly Zero-Overlap Reasoning+Arith+Code+Copy Corpus (`_u4_cal16k_v1.pt`):**
     - ~35% programmatically generated diverse multi-digit arithmetic / carry / borrow / multiply / year-diff
       trajectories (100% disjoint from `ARITH8` & `1945`!) with exact `is_arith_tok` mask for `D_t = 16x` weighting!
     - ~35% logic / constraint / Python / open-book trajectories, ~30% neutral + non-eval entity copy trajectories.
  2. **Sequential On-Policy Drift-Repair Cascade (`L = 0 -> 39`) with Astra's Exact Interpolated Target:**
       `Y_star[L] = Y_T_moe(x_S) + beta * [ (x_T + Y_T_tot(x_T)) - (x_S + Y_S_sh(x_S) + Y_T_moe(x_S)) ]`
     with `beta in {0.0, 0.5}` + Support-Floored Scale-Normalized Ridge (`Lambda = alpha * max(G_ii, tau)`)!
  3. **3-Way Closed-Form Cooperative Architecture Shootout (`~1.2B -> 1.0B -> 0.72B -> 0.50B` ALL-40L MoE!):**
     - **U4-A (`Coop_DenseSwiGLU_F4096`, `1.01B` MoE, `0` experts, `0` routers!):**
       Top-4096 reasoning-energy `(gate, up)` SwiGLU neurons/layer + exact `6144x6144` FP32 Cholesky solve for `[W_0, W_down]`!
     - **U4-B (`Coop_DenseSwiGLU_F2048`, `0.50B` MoE, `0` experts, `0` routers!):**
       Ultra-compact `0.50B` ALL-40L dense SwiGLU -> `< 1.15B` TOTAL pure BF16 (`100+ tok/s` on Apple M5)!
     - **U4-C (`Coop_PerExpertSVD_r24_16`, `1.19B` MoE, ALL 256 experts routed!):**
       Residual-shrinkage cooperative `Delta_dn_B` + `W_0` solve (`6144x6144` FP32 Cholesky, shrinking rare experts to `dn_B_svd`!).
     - **U4-D (`Coop_ClusterDirect_B16_r32_24`, `0.72B` MoE, ALL 256 experts routed!):**
       Astra's direct cluster-shared latent core `P_b^out C_e^dn [SiLU(C_e^g P_b^in x) * C_e^u P_b^in x] + W_0 x`
       with closed-form cooperative `P_out + W_0` (`2432x2432` Cholesky, 13x overdetermined!)!
"""
from __future__ import annotations

import argparse
import gc
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
for _p in (
    SCRIPT_DIR,
    LAB_DIR,
    LAB_DIR / "local_mac_lab",
    LAB_DIR / "vector_purify_lab",
    LAB_DIR / "geometry_canvas",
    LAB_DIR / "geometry_canvas" / "boundary",
    LAB_DIR / "zero_text_stream",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bf16_fast_engine import (  # noqa: E402
    OperatorHooks,
    PhaseRunner,
    Qwen4BF16Engine,
    atomic_json_save,
    enforce_exact_det,
    hc_forward_vectorized,
    linear_m1_exact,
    run_deltanet_vectorized,
    run_fullattn_vectorized,
    shared_expert_exact,
)
from exp_u1_joint_band_tomography_bf16 import (  # noqa: E402
    FastUnifiedScreen,
    get_or_build_raw40l_cache,
    run_batched_live_audit,
)
from forge_3b_rcm_prototype_bf16 import _BAN_RE  # noqa: E402
from forge_3b_weightgeom_v2_bf16 import _batched_krylov_svd_gpu  # noqa: E402
from qwen4_protocol_and_graders import encode_qwen4_user_ids  # noqa: E402
from routed_subspace_core import CompressedCorePluginHooks  # noqa: E402
from unified_compress_ops_gpu import (  # noqa: E402
    PerExpertSVDMoEOpGPU,
    _det_spherical_kmeans_gpu,
)
from vector_space_map import _compact_bb, _compact_t36  # noqa: E402

PHASE_TAG = "exp_u4_coop_drift_repair_bf16"

# Explicit eval-number ban so synthetic arithmetic is 100% disjoint from ARITH8 & 1945!
_BAN_ARITH_PAIRS = {
    (47, 38), (38, 47), (1917, 28), (63, 29), (14, 6), (6, 14),
    (100, 37), (15, 27), (27, 15), (2025, 1998), (7, 3), (3, 7),
    (29, 71), (1815, 33), (13, 7), (7, 13),
}
_BAN_ANSWERS = {85, 1945, 34, 84, 63, 42, 27, 21, 100, 1848, 91, 79, 14}


# ---------------------------------------------------------------------------
# 1. Expanded ~16K-Token Strictly Zero-Overlap Calibration Corpus
# ---------------------------------------------------------------------------

def _build_synthetic_zero_overlap_prompts() -> List[Tuple[str, str, bool]]:
    """Returns list of `(prompt, gold_short_reply_or_empty, is_arith)` strictly disjoint from ALL evals!"""
    rng = random.Random(20261216)
    items: List[Tuple[str, str, bool]] = []

    # 64 diverse multi-digit arithmetic problems (carries, borrows, products, 4-digit years, multi-step)
    ops_made = 0
    while ops_made < 64:
        kind = ops_made % 5
        if kind == 0:  # 2-digit carry addition
            a, b = rng.randint(18, 89), rng.randint(18, 89)
            ans = a + b
            if (a, b) in _BAN_ARITH_PAIRS or ans in _BAN_ANSWERS or (a % 10 + b % 10 < 10):
                continue
            q = f"Compute {a} + {b}. Reply with only the number."
            r = str(ans)
        elif kind == 1:  # 2-digit borrow subtraction
            a = rng.randint(41, 98)
            b = rng.randint(12, a - 11)
            ans = a - b
            if (a, b) in _BAN_ARITH_PAIRS or ans in _BAN_ANSWERS or (a % 10 >= b % 10):
                continue
            q = f"Compute {a} - {b}. Reply with only the number."
            r = str(ans)
        elif kind == 2:  # 2-digit x 1-digit multiplication
            a, b = rng.randint(11, 29), rng.randint(3, 9)
            ans = a * b
            if (a, b) in _BAN_ARITH_PAIRS or ans in _BAN_ANSWERS:
                continue
            q = f"Compute {a} * {b}. Reply with only the number."
            r = str(ans)
        elif kind == 3:  # 4-digit addition / year-style carry (never 1945/1969!)
            a = rng.randint(1610, 2080)
            b = rng.randint(14, 79)
            ans = a + b
            if (a, b) in _BAN_ARITH_PAIRS or ans in _BAN_ANSWERS or ans in (1945, 1969, 1776, 1914, 1939):
                continue
            q = f"Compute {a} + {b}. Reply with only the number."
            r = str(ans)
        else:  # Step-by-step arithmetic reasoning
            a, b, c = rng.randint(12, 45), rng.randint(3, 8), rng.randint(5, 25)
            ans = a * b - c
            if ans in _BAN_ANSWERS or ans <= 0:
                continue
            q = f"Compute ({a} * {b}) - {c} step by step briefly, then give the final integer."
            r = f"First, {a} * {b} = {a * b}. Next, {a * b} - {c} = {ans}. Final answer: {ans}."
        items.append((q, r, True))
        ops_made += 1

    # 24 synthetic logic, Python tracing, and fictional open-book copy prompts (0 eval overlap!)
    fict_places = [
        ("Drelnor", "Velmark", "Parnak"), ("Ostrin", "Kaldor", "Sivren"),
        ("Mireth", "Tolvir", "Breska"), ("Haldun", "Zelvik", "Corbin"),
        ("Nuvira", "Kestin", "Faldor"), ("Rovik", "Talmor", "Gresha"),
    ]
    for c1, c2, c3 in fict_places:
        items.append((
            f"Read carefully and answer ONLY from this note: On island {c1}, the main port is {c2} and the northern town is {c3}. What is the main port of {c1}?",
            f"According to the note, the main port of {c1} is {c2}.",
            False,
        ))
        items.append((
            f"Copy ONLY the exact invented place name from this sentence: Travelers arrived at {c2} before dusk.",
            c2,
            False,
        ))
    py_vars = [(5, 3, 2), (9, 4, 1), (6, 5, 3), (8, 2, 4), (12, 3, 5), (11, 4, 2)]
    for v1, v2, v3 in py_vars:
        res = v1 * v2 + v3
        items.append((
            f"Trace this Python snippet and give the final printed value:\nx = {v1}\ny = x * {v2} + {v3}\nx = 0\nprint(y)",
            f"x starts at {v1}, y becomes {v1} * {v2} + {v3} = {res}. Changing x to 0 does not alter y. Output: {res}.",
            True,
        ))
    # 6 synthetic constraint/order puzzles (distinct names & 3 slots)
    trios = [("Devon", "Esha", "Finn"), ("Gale", "Hana", "Ivan"), ("Jude", "Kira", "Liam"), ("Mina", "Noah", "Olga"), ("Pia", "Quin", "Rafi"), ("Sora", "Tate", "Uma")]
    for n1, n2, n3 in trios:
        items.append((
            f"Three runners — {n1}, {n2}, and {n3} — finish 1st, 2nd, and 3rd. Rule 1: {n1} finishes immediately after {n3}. Rule 2: {n2} is not 3rd. Who finishes 1st, 2nd, 3rd?",
            f"Rule 1 puts ({n3}, {n1}) in slots (1,2) or (2,3). Since {n2} is not 3rd, ({n3}, {n1}) must be (2,3), leaving {n2} in 1st. 1st: {n2}, 2nd: {n3}, 3rd: {n1}.",
            False,
        ))

    # Strict zero-overlap guard against ALL eval terms!
    clean: List[Tuple[str, str, bool]] = []
    for q, r, is_a in items:
        if _BAN_RE.search(q) is None and _BAN_RE.search(r) is None:
            clean.append((q, r, is_a))
    return clean


@torch.no_grad()
def get_or_build_cal16k(engine: Qwen4BF16Engine, out_dir: Path) -> Dict[str, Any]:
    cp = out_dir / "_u4_cal16k_seqs_v1.pt"
    if cp.exists():
        print(f"[CAL16K HIT] Loading {cp.name}...", flush=True)
        return torch.load(cp, map_location="cpu", weights_only=False)

    t0 = time.time()
    tok = engine.tokenizer
    raw_blob = get_or_build_raw40l_cache(engine, out_dir)
    base_seqs: List[torch.Tensor] = list(raw_blob["cal_seqs"])

    seqs: List[torch.Tensor] = []
    weights: List[torch.Tensor] = []  # per-token weight (1.0 normal, >1.0 on arith answer/carry tokens!)
    for s in base_seqs:
        seqs.append(s.to(torch.long))
        weights.append(torch.ones_like(s, dtype=torch.float32))

    synth = _build_synthetic_zero_overlap_prompts()
    eos_id = int(tok.eos_token_id or 151645)
    for q, r, is_a in synth:
        p_ids = encode_qwen4_user_ids(tok, q, reasoning_effort="off")
        r_ids = tok.encode(r, add_special_tokens=False) + [eos_id]
        full = torch.tensor(p_ids + r_ids, dtype=torch.long)
        w = torch.ones((full.numel(),), dtype=torch.float32)
        if is_a:
            # Mark prompt end + ALL answer tokens with 16.0 indicator (scaled dynamically during solve!)
            w[max(0, len(p_ids) - 2) :] = 16.0
        else:
            w[max(0, len(p_ids) - 1) :] = 2.0
        seqs.append(full)
        weights.append(w)

    # Also roll out 48 general neutral reasoning prompts from Raw BF16 to reach ~15-18K total tokens!
    extra_general = [
        "Explain in three short sentences why ice floats on liquid water.",
        "Compare a stack and a queue in computer science in two short bullet points.",
        "Write a 4-line Python function to reverse a list without using `.reverse()`.",
        "If every blicket is a dax, and some dax are red, does every blicket have to be red? Explain briefly.",
        "Summarize the difference between HTTP GET and POST requests in two sentences.",
        "Given a sorted array of integers, explain how binary search halves the search space each step.",
        "Explain why dividing by zero is undefined in arithmetic using multiplication.",
        "In a tree with 12 nodes, how many edges must it have? Explain in one sentence.",
        "Describe what a hash collision is and one simple way to handle it.",
        "Why does increasing sample size reduce the standard error of the mean? Answer concisely.",
        "Translate this logical rule into plain English: if not Q, then not P.",
        "Write a short Python expression using list comprehension to keep only even numbers from `nums`.",
        "Explain what recursion base case means and what happens if it is missing.",
        "If a rectangle doubles both its width and height, by what factor does its area grow?",
        "Explain the difference between mutable and immutable objects in Python with one example each.",
        "Suppose task A must finish before B, and B before C. Can C start before A finishes? Explain briefly.",
    ]
    g_pids = [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for q in extra_general if _BAN_RE.search(q) is None]
    g_txts, g_gids, _, _, _ = engine.greedy_generate_batch(g_pids, [96] * len(g_pids), hooks=None, exact_m1=True)
    for pid, txt, gid in zip(g_pids, g_txts, g_gids):
        if _BAN_RE.search(str(txt)) is None:
            full = torch.tensor((list(pid) + list(gid))[:220], dtype=torch.long)
            seqs.append(full)
            weights.append(torch.ones((full.numel(),), dtype=torch.float32))

    tot_tok = sum(int(s.numel()) for s in seqs)
    arith_tok = sum(int((w >= 8.0).sum().item()) for w in weights)
    print(f"[CAL16K BUILT] {len(seqs)} seqs, {tot_tok:,} total tokens ({arith_tok:,} high-weight arith tokens) in {time.time()-t0:.1f}s!", flush=True)
    blob = {"seqs": seqs, "weights": weights, "tot_tok": tot_tok, "arith_tok": arith_tok}
    torch.save(blob, cp)
    return blob


# ---------------------------------------------------------------------------
# 2. Exact Closed-Form Cooperative Solvers (DenseSwiGLU, PerExpertSVD, ClusterDirect!)
# ---------------------------------------------------------------------------

class DenseSwiGLUBankOpGPU(nn.Module):
    """
    100% Opaque Pure-BF16 Dense SwiGLU + Low-Rank `W_0` (ZERO Experts, ZERO Routers -> `100+ tok/s` on M5!).
    `y(x) = W_down (SiLU(W_gate x) * (W_up x)) + W0_B (W0_A x)`
    """

    op_kind = "dense_swiglu_bank"
    needs_router = False

    def __init__(
        self,
        w_gate: torch.Tensor,   # [F, D]
        w_up: torch.Tensor,     # [F, D]
        w_down: torch.Tensor,   # [D, F]
        w0_A: Optional[torch.Tensor] = None,
        w0_B: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.register_buffer("w_gate", w_gate.contiguous())
        self.register_buffer("w_up", w_up.contiguous())
        self.register_buffer("w_down", w_down.contiguous())
        self.has_w0 = (w0_A is not None and w0_B is not None)
        self.register_buffer("w0_A", w0_A.contiguous() if self.has_w0 else None)
        self.register_buffer("w0_B", w0_B.contiguous() if self.has_w0 else None)

    @torch.no_grad()
    def forward(self, x_flat: torch.Tensor, router_w: Optional[torch.Tensor] = None, exact_m1: bool = False) -> torch.Tensor:
        xb = x_flat.to(self.w_gate.dtype)
        if exact_m1:
            gp = linear_m1_exact(xb, self.w_gate).float()
            up = linear_m1_exact(xb, self.w_up).float()
            act = (F.silu(gp) * up).to(self.w_down.dtype)
            y = linear_m1_exact(act, self.w_down).float()
            if self.has_w0:
                y = y + linear_m1_exact(linear_m1_exact(xb, self.w0_A), self.w0_B).float()
            return y.to(x_flat.dtype)
        act = (F.silu(F.linear(xb, self.w_gate).float()) * F.linear(xb, self.w_up).float()).to(self.w_down.dtype)
        y = F.linear(act, self.w_down).float()
        if self.has_w0:
            y = y + F.linear(F.linear(xb, self.w0_A), self.w0_B).float()
        return y.to(x_flat.dtype)

    def param_count(self) -> int:
        n = int(self.w_gate.numel() + self.w_up.numel() + self.w_down.numel())
        if self.has_w0:
            n += int(self.w0_A.numel() + self.w0_B.numel())
        return n


class CoopPrunedMoEOpGPU(nn.Module):
    """
    Native Routed Top-C Reasoning-Energy SwiGLU MoE + Low-Rank `W_0` (`grouped_mm` fast!):
    Preserves 100% sharp native `(W_gate, W_up)` nonlinear doors per expert while cooperatively
    refitting `W_down = W_down_orig + Delta_W_down` + `W_0` via support-floored Cholesky!
    """

    op_kind = "coop_pruned_moe"
    needs_router = True

    def __init__(
        self,
        gate_up: torch.Tensor,    # [E, 2*C_k, D]
        down: torch.Tensor,       # [E, D, C_k]
        top_k: int = 8,
        w0_A: Optional[torch.Tensor] = None,
        w0_B: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.register_buffer("gate_up", gate_up.contiguous())
        self.register_buffer("down", down.contiguous())
        self.E = int(gate_up.shape[0])
        self.C_k = int(down.shape[2])
        self.top_k = int(top_k)
        self.has_w0 = (w0_A is not None and w0_B is not None)
        self.register_buffer("w0_A", w0_A.contiguous() if self.has_w0 else None)
        self.register_buffer("w0_B", w0_B.contiguous() if self.has_w0 else None)

    @torch.no_grad()
    def forward(self, x_flat: torch.Tensor, router_w: torch.Tensor, exact_m1: bool = False) -> torch.Tensor:
        N, D = int(x_flat.shape[0]), int(x_flat.shape[1])
        out_dtype = x_flat.dtype
        if N == 0:
            return torch.empty((0, D), device=x_flat.device, dtype=out_dtype)
        rl = F.linear(x_flat.float(), router_w.float())
        rp = F.softmax(rl, dim=-1)
        tv, ti = torch.topk(rp, k=self.top_k, dim=-1)
        tw = tv / (tv.sum(dim=-1, keepdim=True) + 1e-12)
        K = self.top_k
        fe = ti.reshape(-1)
        ft = torch.arange(N, device=x_flat.device, dtype=torch.long).unsqueeze(1).expand(N, K).reshape(-1)
        fw = tw.reshape(-1)
        order = torch.argsort(fe, stable=True)
        tok_s = ft.index_select(0, order)
        w_s = fw.index_select(0, order)
        cnts = torch.bincount(fe, minlength=self.E)
        offs = torch.cumsum(cnts, dim=0, dtype=torch.int32)
        x_s = x_flat.to(self.gate_up.dtype).index_select(0, tok_s).contiguous()
        gu = F.grouped_mm(x_s, self.gate_up.transpose(1, 2), offs=offs)
        gp, up = gu.chunk(2, dim=-1)
        act = (F.silu(gp.float()) * up.float()).to(self.down.dtype).contiguous()
        y_s = F.grouped_mm(act, self.down.transpose(1, 2), offs=offs)
        y_slots = torch.empty((N * K, D), device=x_flat.device, dtype=torch.float32)
        y_slots.index_copy_(0, order, y_s.float() * w_s.unsqueeze(-1))
        acc = y_slots.view(N, K, D).sum(dim=1)
        if self.has_w0:
            xb0 = x_flat.to(self.w0_A.dtype)
            acc = acc + F.linear(F.linear(xb0, self.w0_A), self.w0_B).float()
        return acc.to(out_dtype)

    def param_count(self) -> int:
        n = int(self.gate_up.numel() + self.down.numel())
        if self.has_w0:
            n += int(self.w0_A.numel() + self.w0_B.numel())
        return n


class DirectClusterCoreMoEOpGPU(nn.Module):
    """
    Astra's Direct Cluster-Shared Latent Core (`724M -> 577M -> 456M` ALL 40L MoE!):
      `f_e(x) = P_out[b(e)] @ C_dn[e] @ (SiLU(C_g[e] @ P_in[b(e)] x) * (C_u[e] @ P_in[b(e)] x)) + W0_B (W0_A x)`
    """

    op_kind = "direct_cluster_core_moe"
    needs_router = True

    def __init__(
        self,
        p_in: torch.Tensor,          # [B, rg, D]
        p_out: torch.Tensor,         # [B, D, rd]
        expert_cluster: torch.Tensor,# [E] long
        c_gu: torch.Tensor,          # [E, 2C, rg]
        c_dn: torch.Tensor,          # [E, rd, C]
        top_k: int = 8,
        w0_A: Optional[torch.Tensor] = None,
        w0_B: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.register_buffer("p_in", p_in.contiguous())
        self.register_buffer("p_out", p_out.contiguous())
        self.register_buffer("expert_cluster", expert_cluster.to(torch.long).contiguous())
        self.register_buffer("c_gu", c_gu.contiguous())
        self.register_buffer("c_dn", c_dn.contiguous())
        self.B, self.rg, self.D = int(p_in.shape[0]), int(p_in.shape[1]), int(p_in.shape[2])
        self.rd = int(p_out.shape[2])
        self.E = int(c_gu.shape[0])
        self.C = int(c_dn.shape[2])
        self.top_k = int(top_k)
        self.has_w0 = (w0_A is not None and w0_B is not None)
        self.register_buffer("w0_A", w0_A.contiguous() if self.has_w0 else None)
        self.register_buffer("w0_B", w0_B.contiguous() if self.has_w0 else None)

    @torch.no_grad()
    def forward(self, x_flat: torch.Tensor, router_w: torch.Tensor, exact_m1: bool = False) -> torch.Tensor:
        N, D = int(x_flat.shape[0]), int(x_flat.shape[1])
        out_dtype = x_flat.dtype
        if N == 0:
            return torch.empty((0, D), device=x_flat.device, dtype=out_dtype)
        rl = F.linear(x_flat.float(), router_w.float())
        rp = F.softmax(rl, dim=-1)
        tv, ti = torch.topk(rp, k=self.top_k, dim=-1)
        tw = tv / (tv.sum(dim=-1, keepdim=True) + 1e-12)

        xb = x_flat.to(self.p_in.dtype)
        z_all = F.linear(xb, self.p_in.reshape(self.B * self.rg, D)).view(N, self.B, self.rg)
        K = self.top_k
        flat_e = ti.reshape(-1)
        flat_b = self.expert_cluster.index_select(0, flat_e)
        flat_tok = torch.arange(N, device=x_flat.device, dtype=torch.long).unsqueeze(1).expand(N, K).reshape(-1)
        flat_w = tw.reshape(-1)
        order = torch.argsort(flat_e, stable=True)
        tok_s = flat_tok.index_select(0, order)
        b_s = flat_b.index_select(0, order)
        w_s = flat_w.index_select(0, order)
        z_s = z_all[tok_s, b_s].contiguous()  # [NK, rg]

        counts = torch.bincount(flat_e, minlength=self.E)
        offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
        gu = F.grouped_mm(z_s, self.c_gu.transpose(1, 2), offs=offs)
        gp, up = gu.chunk(2, dim=-1)
        act = (F.silu(gp.float()) * up.float()).to(self.c_dn.dtype).contiguous()
        y_lat = F.grouped_mm(act, self.c_dn.transpose(1, 2), offs=offs)  # [NK, rd]
        y_lat_w = (y_lat.float() * w_s.unsqueeze(-1)).to(self.p_out.dtype)
        b_ord = torch.argsort(b_s, stable=True)
        b_counts = torch.bincount(b_s, minlength=self.B)
        b_offs = torch.cumsum(b_counts, dim=0, dtype=torch.int32)
        y_full_b = F.grouped_mm(y_lat_w.index_select(0, b_ord).contiguous(), self.p_out.transpose(1, 2), offs=b_offs)
        orig_slot = order.index_select(0, b_ord)
        y_slots = torch.empty((N * K, D), device=x_flat.device, dtype=torch.float32)
        y_slots.index_copy_(0, orig_slot, y_full_b.float())
        acc = y_slots.view(N, K, D).sum(dim=1)
        if self.has_w0:
            xb0 = x_flat.to(self.w0_A.dtype)
            acc = acc + F.linear(F.linear(xb0, self.w0_A), self.w0_B).float()
        return acc.to(out_dtype)

    def param_count(self) -> int:
        n = int(self.p_in.numel() + self.p_out.numel() + self.c_gu.numel() + self.c_dn.numel())
        if self.has_w0:
            n += int(self.w0_A.numel() + self.w0_B.numel())
        return n


@torch.no_grad()
def _solve_support_floored_ridge_gpu(
    G: torch.Tensor,      # [F, F] fp32 on GPU (mutated in-place cleanly!)
    B: torch.Tensor,      # [F, D] fp32 on GPU
    alpha_blocks: List[Tuple[int, int, float, float]],  # (s0, s1, alpha, tau_frac_of_median)
) -> torch.Tensor:
    """
    Astra's Support-Floored Scale-Normalized Ridge (`Lambda_j = alpha * max(G_jj, tau)`):
    Solves `(G + diag(Lambda)) X = B` in FP32 via Cholesky (fallback to `linalg.solve`).
    Rare features (`G_jj << tau`) shrink strictly toward 0 so OOD factors are preserved!
    """
    G = G + G.T
    G.mul_(0.5)
    diag = G.diagonal().clone().clamp_min(0.0)
    lam = torch.zeros_like(diag)
    for s0, s1, alpha, tau_frac in alpha_blocks:
        d_blk = diag[s0:s1]
        pos = d_blk[d_blk > 1e-12]
        med = float(pos.median().item()) if pos.numel() > 0 else 1.0
        tau = max(1e-6, tau_frac * med)
        lam[s0:s1] = alpha * torch.maximum(d_blk, torch.full_like(d_blk, tau))
    G.diagonal().add_(lam + 1e-6)
    try:
        L = torch.linalg.cholesky(G)
        X = torch.cholesky_solve(B, L)
    except RuntimeError:
        G.diagonal().add_(1e-3 * float(diag.mean().item()) + 1e-4)
        X = torch.linalg.solve(G, B)
    return X  # [F, D]


# ---------------------------------------------------------------------------
# 3. Unified Sequential On-Policy Drift-Repair Cascade Engine (`L = 0 -> 39`)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_onpolicy_coop_cascade(
    engine: Qwen4BF16Engine,
    cal_seqs: Sequence[torch.Tensor],
    cal_weights: Sequence[torch.Tensor],
    *,
    arch: str,                # "coop_prune" | "dense_swiglu" | "coop_svd" | "cluster_direct"
    beta_drift: float = 0.5,
    arith_boost: float = 8.0,
    # Architecture hyperparams
    C_keep: int = 32,
    F_dense: int = 4096,
    r_gu: int = 24,
    r_dn: int = 16,
    B_clust: int = 16,
    r0_w0: int = 128,
    alpha_e: float = 0.15,
    alpha_0: float = 0.30,
    rel_cap: float = 0.50,
) -> Tuple[Dict[int, nn.Module], Dict[str, Any]]:
    """
    Runs true **Streaming Single-Pass Sequential On-Policy Drift-Repair Cascade** (`L = 0 -> 39`)!
    Propagates exact 4-stream `[B, T, HC*D]` Teacher `h_T` and Student `h_S` LAYER BY LAYER (`O(R)`!)
    using exact 4-stream Hyper-Connection Least-Squares Drift-Repair Target (`y_exact_align^*`)!
    """
    t0 = time.time()
    dev = engine.device
    R = int(engine.R)
    D = int(engine.D)
    HC = int(engine.HC)
    pad_id = int(engine.tokenizer.pad_token_id or engine.tokenizer.eos_token_id or 0)

    # Pack sequences into mini-batches of 16, precomputing masks & initial `[B, T, HC*D]` state!
    batches: List[Dict[str, Any]] = []
    for i0 in range(0, len(cal_seqs), 16):
        ch_s = cal_seqs[i0 : i0 + 16]
        ch_w = cal_weights[i0 : i0 + 16]
        ml = max(int(s.numel()) for s in ch_s)
        pt = torch.full((len(ch_s), ml), pad_id, dtype=torch.long, device=dev)
        am = torch.zeros((len(ch_s), ml), dtype=torch.long, device=dev)
        wt = torch.zeros((len(ch_s), ml), dtype=torch.float32, device=dev)
        for bi, (s, w) in enumerate(zip(ch_s, ch_w)):
            L_s = int(s.numel())
            pt[bi, :L_s] = s.to(dev)
            am[bi, :L_s] = 1
            w_eff = torch.where(w >= 8.0, torch.full_like(w, float(arith_boost)), w)
            wt[bi, :L_s] = w_eff.to(dev)
        am_f = am.unsqueeze(-1).to(engine.dtype)
        h0 = (engine.embed_tokens(pt).repeat(1, 1, HC) * am_f).contiguous().cpu()
        pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
        batches.append({
            "am": am, "am_f": am_f, "act_bt": (am == 1), "wt": wt,
            "pe": pe, "idx_m": idx_m, "conv_m": conv_m,
            "h_T": h0.clone(), "h_S": h0.clone(),
        })

    ops_out: Dict[int, nn.Module] = {}
    layer_errs: List[Dict[str, float]] = []

    for L in range(R):
        t_l = time.time()
        lay = engine.layers[L]
        is_dn = (lay.layer_type == "linear_attention")
        mm = engine.moe_bf16[L]
        rw = lay.mlp.gate.weight.detach()
        E, twoC, _ = int(mm.gate_up_proj.shape[0]), int(mm.gate_up_proj.shape[1]), int(mm.gate_up_proj.shape[2])
        C = int(mm.down_proj.shape[2])

        # Step 1: Advance BOTH Teacher `h_T` and Student `h_S` through Layer `L`'s Attn/DeltaNet + HC!
        xS_list, yStar_list, wt_list = [], [], []
        step_cache = []
        rho_num, rho_den = 0.0, 0.0

        for b in batches:
            am_f = b["am_f"]
            act_bt = b["act_bt"]
            pe_b, idx_m, conv_m = b["pe"], b["idx_m"], b["conv_m"]
            B_sz, T_sz = int(act_bt.shape[0]), int(act_bt.shape[1])

            def _pre_mlp(h_cpu: torch.Tensor):
                h_cur = h_cpu.to(dev)  # [B, T, HC*D]
                ai, _, ha, ainj = hc_forward_vectorized(
                    lay.attn_hyper_connection, h_cur, (),
                    use_one_plus=engine.attn_hc_1p[L], exact_m1=False,
                )
                if is_dn:
                    ao, _, _ = run_deltanet_vectorized(
                        lay.linear_attn, ai, {}, None, None, conv_m, L, None,
                        dn_1p=engine.dn_1p[L], exact_m1=False, kv_valid_mask=act_bt,
                    )
                else:
                    ao, _, _ = run_fullattn_vectorized(
                        lay.self_attn, ai, {}, pe_b, idx_m, None, L, None,
                        exact_m1=False, kv_valid_mask=act_bt, valid_mask=act_bt,
                    )
                hpa = (ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)) * am_f
                mi, _, hm, mj = hc_forward_vectorized(
                    lay.mlp_hyper_connection, hpa, (),
                    use_one_plus=engine.mlp_hc_1p[L], exact_m1=False,
                )
                return mi, hm, mj

            m_T, hm_T, mj_T = _pre_mlp(b["h_T"])
            m_S, hm_S, mj_S = _pre_mlp(b["h_S"])

            valid = act_bt.reshape(-1)
            xT_v = m_T.reshape(-1, D)[valid]
            xS_v = m_S.reshape(-1, D)[valid]
            w_v = b["wt"].reshape(-1)[valid]

            y_sh_T = shared_expert_exact(lay.mlp, xT_v, exact_m1=False)
            y_moe_T_onT = mm(xT_v, rw, exact_m1=False)
            y_tot_T = (y_sh_T.float() + y_moe_T_onT.float()).to(engine.dtype)

            # Advance Teacher `h_T` FIRST so we have exact `H_T_out` in 4-stream HC space!
            y_tot_T_full = torch.zeros((B_sz * T_sz, D), device=dev, dtype=engine.dtype)
            y_tot_T_full[valid] = y_tot_T
            h_T_out = (hm_T + (y_tot_T_full.view(B_sz, T_sz, D).unsqueeze(-2) * mj_T.unsqueeze(-1)).flatten(-2)) * am_f
            b["h_T"] = h_T_out.cpu()

            y_sh_S = shared_expert_exact(lay.mlp, xS_v, exact_m1=False)
            if L == 0 or beta_drift == 0.0:
                y_moe_T_onS = mm(xS_v, rw, exact_m1=False) if L > 0 else y_moe_T_onT
                y_star = y_moe_T_onS
            else:
                y_moe_T_onS = mm(xS_v, rw, exact_m1=False)
                # Exact 4-Stream Hyper-Connection Least-Squares Drift-Repair Target!
                # Minimizes `|| (hm_S + (y_sh_S + y) * mj_S) - h_T_out ||_F^2` over `y in R^D`:
                dH_v = (h_T_out.view(B_sz * T_sz, HC, D)[valid].float() - hm_S.view(B_sz * T_sz, HC, D)[valid].float())
                mj_v = mj_S.view(B_sz * T_sz, HC)[valid].float()  # [N_v, HC]
                mj_sq = mj_v.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-8)  # [N_v, 1]
                # Astra's recoverable drift fraction `rho = ||P_m E_0||_F^2 / (||E_0||_F^2 + eps)`
                E0 = dH_v - (y_sh_S.float() + y_moe_T_onS.float()).unsqueeze(1) * mj_v.unsqueeze(-1)
                drift_corr = (E0 * mj_v.unsqueeze(-1)).sum(dim=1) / mj_sq  # exact `y_align - y_moe_T_onS`!
                pm_e0_sq = float((drift_corr.pow(2).sum(dim=-1) * mj_sq.squeeze(-1)).sum().item())
                e0_sq = float(E0.pow(2).sum().item())
                rho_num += pm_e0_sq
                rho_den += e0_sq
                # Norm safety guard with absolute floor (Astra: prevents freeze when ||y_T(x_S)|| ~ 0)
                y_ref_n = y_moe_T_onS.float().norm(dim=-1, keepdim=True).clamp_min(0.1)
                dc_n = drift_corr.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                drift_corr = drift_corr * (1.5 * y_ref_n / dc_n).clamp_max(1.0)
                y_star = (y_moe_T_onS.float() + float(beta_drift) * drift_corr).to(engine.dtype)

            xS_list.append(xS_v.cpu())
            yStar_list.append(y_star.cpu())
            wt_list.append(w_v.cpu())
            step_cache.append((hm_S.cpu(), mj_S.cpu(), valid.cpu(), y_sh_S.cpu(), xS_v.cpu()))

        X_S = torch.cat(xS_list, dim=0)        # [N_all, D] bf16 CPU
        Y_star = torch.cat(yStar_list, dim=0)  # [N_all, D] bf16 CPU
        W_tok = torch.cat(wt_list, dim=0)      # [N_all] fp32 CPU
        N_all = int(X_S.shape[0])

        # Step 2: Fit chosen Closed-Form Cooperative Operator on `(X_S, Y_star, W_tok)`!
        if arch == "coop_prune":
            # 2a. Keep top-C_keep reasoning-energy SwiGLU neurons PER EXPERT (`gate_up` 100% exact native!)
            # Hybrid fallback score: `(1e-4 * weight_energy + routed_act_energy)` guarantees active + OOD coverage!
            sum_sq = torch.zeros((E, C), device=dev, dtype=torch.float32)
            for c0 in range(0, N_all, 2048):
                xc = X_S[c0 : c0 + 2048].to(dev)
                wc = W_tok[c0 : c0 + 2048].to(dev)
                rp = F.softmax(F.linear(xc.float(), rw.float()), dim=-1)
                tv, ti = torch.topk(rp, k=8, dim=-1)
                tw = tv / (tv.sum(dim=-1, keepdim=True) + 1e-12)
                fe = ti.reshape(-1)
                ft = torch.arange(xc.shape[0], device=dev).unsqueeze(1).expand(-1, 8).reshape(-1)
                fw = (tw * wc.sqrt().unsqueeze(1)).reshape(-1)
                ord_i = torch.argsort(fe, stable=True)
                es = fe.index_select(0, ord_i)
                cnts = torch.bincount(fe, minlength=E)
                offs = torch.cumsum(cnts, dim=0, dtype=torch.int32)
                gu_s = F.grouped_mm(xc.index_select(0, ft.index_select(0, ord_i)).contiguous(), mm.gate_up_proj.transpose(1, 2), offs=offs)
                gp, up = gu_s.chunk(2, dim=-1)
                act_sq = ((F.silu(gp.float()) * up.float()) * fw.index_select(0, ord_i).unsqueeze(-1)).pow(2)
                sum_sq.index_add_(0, es, act_sq)
            wd_sq = mm.down_proj.float().norm(dim=1).pow(2)  # [E, C]
            wg_sq = mm.gate_up_proj[:, :C, :].float().norm(dim=2).pow(2)
            wu_sq = mm.gate_up_proj[:, C:, :].float().norm(dim=2).pow(2)
            w_prior = (wg_sq * wu_sq).sqrt() * wd_sq
            w_prior = w_prior / w_prior.mean(dim=1, keepdim=True).clamp_min(1e-12)
            act_sc = sum_sq * wd_sq
            act_sc = act_sc / act_sc.mean(dim=1, keepdim=True).clamp_min(1e-12)
            sc = act_sc + 0.02 * w_prior
            C_k = min(int(C_keep), C)
            keep_idx = torch.topk(sc, k=C_k, dim=1, sorted=True).indices  # [E, C_k]
            e_ar = torch.arange(E, device=dev).unsqueeze(1).expand(E, C_k)
            gu_keep = torch.cat([
                mm.gate_up_proj[e_ar, keep_idx, :],
                mm.gate_up_proj[e_ar, C + keep_idx, :],
            ], dim=1).contiguous()  # [E, 2*C_k, D]
            dn_init = mm.down_proj.transpose(1, 2)[e_ar, keep_idx, :].transpose(1, 2).contiguous()  # [E, D, C_k]

            # 2b. Stream exact FP32 Cooperative Residual-Shrinkage Solve for `[W_0, Delta_W_down]`!
            P_dim = D + E * C_k
            G_mat = torch.zeros((P_dim, P_dim), device=dev, dtype=torch.float32)
            B_mat = torch.zeros((P_dim, D), device=dev, dtype=torch.float32)
            for c0 in range(0, N_all, 1024):
                xc = X_S[c0 : c0 + 1024].to(dev)
                yc = Y_star[c0 : c0 + 1024].to(dev).float()
                wc = W_tok[c0 : c0 + 1024].to(dev)
                nc = int(xc.shape[0])
                sw = wc.sqrt().unsqueeze(1)
                rp = F.softmax(F.linear(xc.float(), rw.float()), dim=-1)
                tv, ti = torch.topk(rp, k=8, dim=-1)
                tw = tv / (tv.sum(dim=-1, keepdim=True) + 1e-12)
                fe = ti.reshape(-1)
                ft = torch.arange(nc, device=dev).unsqueeze(1).expand(-1, 8).reshape(-1)
                fw = tw.reshape(-1)
                ord_i = torch.argsort(fe, stable=True)
                tok_s = ft.index_select(0, ord_i)
                e_s = fe.index_select(0, ord_i)
                w_s = fw.index_select(0, ord_i)
                cnts = torch.bincount(fe, minlength=E)
                offs = torch.cumsum(cnts, dim=0, dtype=torch.int32)
                gu_h = F.grouped_mm(xc.index_select(0, tok_s).contiguous(), gu_keep.transpose(1, 2), offs=offs)
                gp, up = gu_h.chunk(2, dim=-1)
                act = (F.silu(gp.float()) * up.float()).to(dn_init.dtype).contiguous()  # [8*nc, C_k]
                y_init_s = F.grouped_mm(act, dn_init.transpose(1, 2), offs=offs)
                y_slots = torch.empty((nc * 8, D), device=dev, dtype=torch.float32)
                y_slots.index_copy_(0, ord_i, y_init_s.float() * w_s.unsqueeze(-1))
                y_init = y_slots.view(nc, 8, D).sum(dim=1)
                res_w = (yc - y_init) * sw

                phi = torch.zeros((nc, P_dim), device=dev, dtype=torch.float32)
                phi[:, :D] = xc.float()
                act_w = act.float() * w_s.unsqueeze(-1)
                col_idx = (D + e_s * C_k).unsqueeze(1) + torch.arange(C_k, device=dev).unsqueeze(0)
                phi.view(-1).index_add_(0, (tok_s.unsqueeze(1) * P_dim + col_idx).reshape(-1), act_w.reshape(-1))
                phi.mul_(sw)
                G_mat.add_(phi.T @ phi)
                B_mat.add_(phi.T @ res_w)

            Delta_Theta = _solve_support_floored_ridge_gpu(G_mat, B_mat, [
                (0, D, alpha_0, 0.20),
                (D, P_dim, alpha_e, 0.20),
            ])
            W0_full = Delta_Theta[:D, :].T
            d_dn = Delta_Theta[D:, :].view(E, C_k, D).transpose(1, 2)  # [E, D, C_k]
            orig_n = dn_init.float().norm(dim=(1, 2)).clamp_min(1e-8)
            del_n = d_dn.norm(dim=(1, 2)).clamp_min(1e-8)
            scale_cap = (float(rel_cap) * orig_n / del_n).clamp_max(1.0).view(E, 1, 1)
            dn_new = (dn_init.float() + d_dn * scale_cap).to(engine.dtype).contiguous()
            U0, S0, V0h = torch.linalg.svd(W0_full, full_matrices=False)
            r0 = min(int(r0_w0), int(S0.numel()))
            sq0 = S0[:r0].clamp_max(2.0).sqrt()
            w0_B = (U0[:, :r0] * sq0.unsqueeze(0)).to(engine.dtype).contiguous()
            w0_A = (sq0.unsqueeze(1) * V0h[:r0, :]).to(engine.dtype).contiguous()
            op: nn.Module = CoopPrunedMoEOpGPU(gu_keep, dn_new, top_k=8, w0_A=w0_A, w0_B=w0_B).eval()
            del G_mat, B_mat, Delta_Theta
            torch.cuda.empty_cache()

        elif arch == "dense_swiglu":
            # 2a. Score all 256*512 = 131,072 SwiGLU neurons on GPU via weighted routed output energy!
            sum_sq = torch.zeros((E, C), device=dev, dtype=torch.float32)
            for c0 in range(0, N_all, 2048):
                xc = X_S[c0 : c0 + 2048].to(dev)
                wc = W_tok[c0 : c0 + 2048].to(dev)
                rp = F.softmax(F.linear(xc.float(), rw.float()), dim=-1)
                tv, ti = torch.topk(rp, k=8, dim=-1)
                tw = tv / (tv.sum(dim=-1, keepdim=True) + 1e-12)
                fe = ti.reshape(-1)
                ft = torch.arange(xc.shape[0], device=dev).unsqueeze(1).expand(-1, 8).reshape(-1)
                fw = (tw * wc.sqrt().unsqueeze(1)).reshape(-1)
                ord_i = torch.argsort(fe, stable=True)
                es = fe.index_select(0, ord_i)
                cnts = torch.bincount(fe, minlength=E)
                offs = torch.cumsum(cnts, dim=0, dtype=torch.int32)
                gu_s = F.grouped_mm(xc.index_select(0, ft.index_select(0, ord_i)).contiguous(), mm.gate_up_proj.transpose(1, 2), offs=offs)
                gp, up = gu_s.chunk(2, dim=-1)
                act_sq = ((F.silu(gp.float()) * up.float()) * fw.index_select(0, ord_i).unsqueeze(-1)).pow(2)
                sum_sq.index_add_(0, es, act_sq)
            wd_sq = mm.down_proj.float().norm(dim=1).pow(2)  # [E, C]
            neur_sc = (sum_sq * wd_sq).reshape(-1)           # [E*C]
            top_flat = torch.topk(neur_sc, k=min(int(F_dense), E * C), sorted=True).indices
            top_e = top_flat // C
            top_c = top_flat % C
            W_gate = mm.gate_up_proj[top_e, top_c, :].contiguous()        # [F, D]
            W_up = mm.gate_up_proj[top_e, C + top_c, :].contiguous()      # [F, D]
            F_cur = int(W_gate.shape[0])

            # 2b. Stream exact FP32 Gram `(D + F_cur) x (D + F_cur)` and RHS for `[W_0, W_down]`!
            P_dim = D + F_cur
            G_mat = torch.zeros((P_dim, P_dim), device=dev, dtype=torch.float32)
            B_mat = torch.zeros((P_dim, D), device=dev, dtype=torch.float32)
            norm_y2 = 0.0
            for c0 in range(0, N_all, 2048):
                xc = X_S[c0 : c0 + 2048].to(dev)
                yc = Y_star[c0 : c0 + 2048].to(dev).float()
                wc = W_tok[c0 : c0 + 2048].to(dev)
                sw = wc.sqrt().unsqueeze(1)
                act = F.silu(F.linear(xc, W_gate).float()) * F.linear(xc, W_up).float()  # [nc, F]
                phi = torch.cat([xc.float(), act], dim=1) * sw                           # [nc, D+F]
                yw = yc * sw
                G_mat.add_(phi.T @ phi)
                B_mat.add_(phi.T @ yw)
                norm_y2 += float((yw * yw).sum().item())

            Theta = _solve_support_floored_ridge_gpu(G_mat, B_mat, [
                (0, D, alpha_0, 0.20),
                (D, P_dim, alpha_e, 0.15),
            ])  # [D+F, D]
            W0_full = Theta[:D, :].T  # [D, D]
            W_down = Theta[D:, :].T.to(engine.dtype).contiguous()  # [D, F]
            # Factor W0 to rank `r0_w0` cleanly with spectral guard <= 2.0
            U0, S0, V0h = torch.linalg.svd(W0_full, full_matrices=False)
            r0 = min(int(r0_w0), int(S0.numel()))
            S0_c = S0[:r0].clamp_max(2.0)
            sq0 = S0_c.sqrt()
            w0_B = (U0[:, :r0] * sq0.unsqueeze(0)).to(engine.dtype).contiguous()
            w0_A = (sq0.unsqueeze(1) * V0h[:r0, :]).to(engine.dtype).contiguous()
            op: nn.Module = DenseSwiGLUBankOpGPU(W_gate, W_up, W_down, w0_A=w0_A, w0_B=w0_B).eval()
            del G_mat, B_mat, Theta

        elif arch == "coop_svd":
            # 2a. Fast Block-Krylov weighted Left-Projector SVD initialization (50x faster than batched eigh!)
            Cx = torch.zeros((D, D), device=dev, dtype=torch.float32)
            w_sum = 0.0
            for c0 in range(0, N_all, 2048):
                xc = X_S[c0 : c0 + 2048].to(dev).float()
                wc = W_tok[c0 : c0 + 2048].to(dev)
                xsw = xc * wc.sqrt().unsqueeze(1)
                Cx.add_(xsw.T @ xsw)
                w_sum += float(wc.sum().item())
            Cx = 0.5 * (Cx + Cx.T) / max(1.0, w_sum)
            tr_c = float(torch.trace(Cx).item()) / float(D)
            ev_c, Q_c = torch.linalg.eigh(Cx / max(1e-12, tr_c) + 1e-4 * torch.eye(D, device=dev, dtype=torch.float32))
            S_half = (Q_c * ev_c.clamp_min(1e-12).sqrt().unsqueeze(0)) @ Q_c.T

            gu_A = torch.empty((E, r_gu, D), device=dev, dtype=engine.dtype)
            gu_B = torch.empty((E, twoC, r_gu), device=dev, dtype=engine.dtype)
            dn_A = torch.empty((E, r_dn, C), device=dev, dtype=engine.dtype)
            dn_B = torch.empty((E, D, r_dn), device=dev, dtype=engine.dtype)
            for e0 in range(0, E, 32):
                e1 = min(E, e0 + 32)
                Wg = mm.gate_up_proj[e0:e1].float()
                Ug, _, _ = _batched_krylov_svd_gpu(torch.matmul(Wg, S_half.unsqueeze(0)), r_gu, seed=L * 100 + e0, n_iter=3, oversample=16)
                Agr = torch.bmm(Ug.transpose(1, 2), Wg)
                scg = Agr.norm(dim=2).clamp_min(1e-12).sqrt()
                gu_B[e0:e1] = (Ug * scg.unsqueeze(1)).to(engine.dtype)
                gu_A[e0:e1] = (Agr / scg.unsqueeze(2)).to(engine.dtype)

                Wd = mm.down_proj[e0:e1].float()
                _, _, Vhd = _batched_krylov_svd_gpu(Wd, r_dn, seed=L * 100 + e0 + 1, n_iter=3, oversample=16)
                dn_A[e0:e1] = Vhd.to(engine.dtype)
                dn_B[e0:e1] = torch.bmm(Wd, Vhd.transpose(1, 2)).to(engine.dtype)

            op_init = PerExpertSVDMoEOpGPU(gu_A, gu_B, dn_A, dn_B, top_k=8).eval()

            # 2b. Stream exact FP32 Cooperative Residual-Shrinkage Solve for `[W_0, Delta_dn_B]`!
            P_dim = D + E * r_dn
            G_mat = torch.zeros((P_dim, P_dim), device=dev, dtype=torch.float32)
            B_mat = torch.zeros((P_dim, D), device=dev, dtype=torch.float32)
            for c0 in range(0, N_all, 1024):
                xc = X_S[c0 : c0 + 1024].to(dev)
                yc = Y_star[c0 : c0 + 1024].to(dev).float()
                wc = W_tok[c0 : c0 + 1024].to(dev)
                nc = int(xc.shape[0])
                sw = wc.sqrt().unsqueeze(1)

                rp = F.softmax(F.linear(xc.float(), rw.float()), dim=-1)
                tv, ti = torch.topk(rp, k=8, dim=-1)
                tw = tv / (tv.sum(dim=-1, keepdim=True) + 1e-12)
                fe = ti.reshape(-1)
                ft = torch.arange(nc, device=dev).unsqueeze(1).expand(-1, 8).reshape(-1)
                fw = tw.reshape(-1)
                ord_i = torch.argsort(fe, stable=True)
                tok_s = ft.index_select(0, ord_i)
                e_s = fe.index_select(0, ord_i)
                w_s = fw.index_select(0, ord_i)
                cnts = torch.bincount(fe, minlength=E)
                offs = torch.cumsum(cnts, dim=0, dtype=torch.int32)
                z1 = F.grouped_mm(xc.index_select(0, tok_s).contiguous(), gu_A.transpose(1, 2), offs=offs)
                gu_h = F.grouped_mm(z1, gu_B.transpose(1, 2), offs=offs)
                gp, up = gu_h.chunk(2, dim=-1)
                act = (F.silu(gp.float()) * up.float()).to(dn_A.dtype).contiguous()
                z2 = F.grouped_mm(act, dn_A.transpose(1, 2), offs=offs)  # [8*nc, r_dn]
                y_svd_s = F.grouped_mm(z2, dn_B.transpose(1, 2), offs=offs)
                y_slots = torch.empty((nc * 8, D), device=dev, dtype=torch.float32)
                y_slots.index_copy_(0, ord_i, y_svd_s.float() * w_s.unsqueeze(-1))
                y_svd = y_slots.view(nc, 8, D).sum(dim=1)
                res_w = (yc - y_svd) * sw  # [nc, D]

                # Build dense feature chunk `[nc, D + E*r_dn]` cleanly (only ~24 MB for nc=1024!)
                phi = torch.zeros((nc, P_dim), device=dev, dtype=torch.float32)
                phi[:, :D] = xc.float()
                z2_w = z2.float() * w_s.unsqueeze(-1)  # [8*nc, r_dn]
                col_base = D + e_s * r_dn
                col_idx = col_base.unsqueeze(1) + torch.arange(r_dn, device=dev).unsqueeze(0)  # [8*nc, r_dn]
                phi.view(-1).index_add_(0, (tok_s.unsqueeze(1) * P_dim + col_idx).reshape(-1), z2_w.reshape(-1))
                phi.mul_(sw)
                G_mat.add_(phi.T @ phi)
                B_mat.add_(phi.T @ res_w)

            Delta_Theta = _solve_support_floored_ridge_gpu(G_mat, B_mat, [
                (0, D, alpha_0, 0.20),
                (D, P_dim, alpha_e, 0.20),
            ])  # [P_dim, D]
            W0_full = Delta_Theta[:D, :].T
            d_dn_B = Delta_Theta[D:, :].view(E, r_dn, D).transpose(1, 2)  # [E, D, r_dn]
            # Per-expert relative factor norm cap (protects OOD strictly!)
            orig_n = dn_B.float().norm(dim=(1, 2)).clamp_min(1e-8)
            del_n = d_dn_B.norm(dim=(1, 2)).clamp_min(1e-8)
            scale_cap = (float(rel_cap) * orig_n / del_n).clamp_max(1.0).view(E, 1, 1)
            dn_B_new = (dn_B.float() + d_dn_B * scale_cap).to(engine.dtype).contiguous()

            U0, S0, V0h = torch.linalg.svd(W0_full, full_matrices=False)
            r0 = min(int(r0_w0), int(S0.numel()))
            sq0 = S0[:r0].clamp_max(2.0).sqrt()
            w0_B = (U0[:, :r0] * sq0.unsqueeze(0)).to(engine.dtype).contiguous()
            w0_A = (sq0.unsqueeze(1) * V0h[:r0, :]).to(engine.dtype).contiguous()
            op = PerExpertSVDMoEOpGPU(gu_A, gu_B, dn_A, dn_B_new, top_k=8, w0_A=w0_A, w0_B=w0_B).eval()
            del G_mat, B_mat, Delta_Theta, op_init

        elif arch == "cluster_direct":
            # Astra's 724M Direct Cluster-Shared Latent Core + Cooperative `P_out + W_0` (`2432x2432` Cholesky!)
            Cx = torch.zeros((D, D), device=dev, dtype=torch.float32)
            w_sum = 0.0
            for c0 in range(0, N_all, 2048):
                xc = X_S[c0 : c0 + 2048].to(dev).float()
                wc = W_tok[c0 : c0 + 2048].to(dev)
                xsw = xc * wc.sqrt().unsqueeze(1)
                Cx.add_(xsw.T @ xsw); w_sum += float(wc.sum().item())
            Cx = 0.5 * (Cx + Cx.T) / max(1.0, w_sum)
            ev_c, Q_c = torch.linalg.eigh(Cx + 1e-4 * float(torch.trace(Cx).item() / D) * torch.eye(D, device=dev))
            S_half = (Q_c * ev_c.clamp_min(1e-12).sqrt().unsqueeze(0)) @ Q_c.T
            assign = _det_spherical_kmeans_gpu(rw.float() @ S_half, B_clust, iters=20)

            p_in = torch.zeros((B_clust, r_gu, D), device=dev, dtype=engine.dtype)
            p_out_init = torch.zeros((B_clust, D, r_dn), device=dev, dtype=engine.dtype)
            c_gu = torch.zeros((E, twoC, r_gu), device=dev, dtype=engine.dtype)
            c_dn = torch.zeros((E, r_dn, C), device=dev, dtype=engine.dtype)
            for b_id in range(B_clust):
                e_idx = torch.nonzero(assign == b_id, as_tuple=False).squeeze(-1)
                if e_idx.numel() == 0:
                    p_in[b_id] = torch.eye(r_gu, D, device=dev, dtype=engine.dtype)
                    p_out_init[b_id] = torch.eye(D, r_dn, device=dev, dtype=engine.dtype)
                    continue
                Wg_b = mm.gate_up_proj.index_select(0, e_idx).float()
                Wd_b = mm.down_proj.index_select(0, e_idx).float()
                # Fast 16 MB GEMM instead of 2.4 GB bmm!
                Wg_2d = Wg_b.reshape(-1, D)
                Wd_2d = Wd_b.transpose(1, 2).reshape(-1, D)
                Gin = Wg_2d.T @ Wg_2d
                Gout = Wd_2d.T @ Wd_2d
                Gin_w = S_half @ (Gin / max(1e-12, float(torch.trace(Gin).item()) / D)) @ S_half
                _, vin = torch.linalg.eigh(0.5 * (Gin_w + Gin_w.T))
                # Unwhiten properly back into input space via QR(S_half @ V_top)!
                Q_in, _ = torch.linalg.qr(S_half @ vin[:, -r_gu:].flip(dims=[1]), mode="reduced")
                Pin = Q_in.T.contiguous()
                _, vout = torch.linalg.eigh(0.5 * (Gout + Gout.T))
                Pout = vout[:, -r_dn:].flip(dims=[1]).contiguous()
                p_in[b_id] = Pin.to(engine.dtype)
                p_out_init[b_id] = Pout.to(engine.dtype)
                c_gu.index_copy_(0, e_idx, torch.matmul(Wg_b, Pin.T.unsqueeze(0)).to(engine.dtype))
                c_dn.index_copy_(0, e_idx, torch.matmul(Pout.T.unsqueeze(0), Wd_b).to(engine.dtype))

            # Exact Closed-Form Cooperative Solve for `[W_0, P_out[0..B-1]]` (`2048 + B*r_dn = 2432` columns!)
            P_dim = D + B_clust * r_dn
            G_mat = torch.zeros((P_dim, P_dim), device=dev, dtype=torch.float32)
            B_mat = torch.zeros((P_dim, D), device=dev, dtype=torch.float32)
            for c0 in range(0, N_all, 2048):
                xc = X_S[c0 : c0 + 2048].to(dev)
                yc = Y_star[c0 : c0 + 2048].to(dev).float()
                wc = W_tok[c0 : c0 + 2048].to(dev)
                nc = int(xc.shape[0])
                sw = wc.sqrt().unsqueeze(1)

                rp = F.softmax(F.linear(xc.float(), rw.float()), dim=-1)
                tv, ti = torch.topk(rp, k=8, dim=-1)
                tw = tv / (tv.sum(dim=-1, keepdim=True) + 1e-12)
                z_all = F.linear(xc, p_in.reshape(B_clust * r_gu, D)).view(nc, B_clust, r_gu)
                fe = ti.reshape(-1)
                fb = assign.index_select(0, fe)
                ft = torch.arange(nc, device=dev).unsqueeze(1).expand(-1, 8).reshape(-1)
                fw = tw.reshape(-1)
                ord_i = torch.argsort(fe, stable=True)
                tok_s = ft.index_select(0, ord_i)
                b_s = fb.index_select(0, ord_i)
                w_s = fw.index_select(0, ord_i)
                cnts = torch.bincount(fe, minlength=E)
                offs = torch.cumsum(cnts, dim=0, dtype=torch.int32)
                gu_h = F.grouped_mm(z_all[tok_s, b_s].contiguous(), c_gu.transpose(1, 2), offs=offs)
                gp, up = gu_h.chunk(2, dim=-1)
                act = (F.silu(gp.float()) * up.float()).to(c_dn.dtype).contiguous()
                yl = F.grouped_mm(act, c_dn.transpose(1, 2), offs=offs).float() * w_s.unsqueeze(-1)  # [8*nc, r_dn]

                phi = torch.zeros((nc, P_dim), device=dev, dtype=torch.float32)
                phi[:, :D] = xc.float()
                col_idx = (D + b_s * r_dn).unsqueeze(1) + torch.arange(r_dn, device=dev).unsqueeze(0)
                phi.view(-1).index_add_(0, (tok_s.unsqueeze(1) * P_dim + col_idx).reshape(-1), yl.reshape(-1))
                phi.mul_(sw)
                G_mat.add_(phi.T @ phi)
                B_mat.add_(phi.T @ (yc * sw))

            Theta = _solve_support_floored_ridge_gpu(G_mat, B_mat, [
                (0, D, alpha_0, 0.20),
                (D, P_dim, alpha_e, 0.10),
            ])
            W0_full = Theta[:D, :].T
            p_out_new = Theta[D:, :].view(B_clust, r_dn, D).transpose(1, 2).to(engine.dtype).contiguous()
            U0, S0, V0h = torch.linalg.svd(W0_full, full_matrices=False)
            r0 = min(int(r0_w0), int(S0.numel()))
            sq0 = S0[:r0].clamp_max(2.0).sqrt()
            w0_B = (U0[:, :r0] * sq0.unsqueeze(0)).to(engine.dtype).contiguous()
            w0_A = (sq0.unsqueeze(1) * V0h[:r0, :]).to(engine.dtype).contiguous()
            op = DirectClusterCoreMoEOpGPU(p_in, p_out_new, assign, c_gu, c_dn, top_k=8, w0_A=w0_A, w0_B=w0_B).eval()
            del G_mat, B_mat, Theta
        else:
            raise ValueError(arch)

        # Step 3: Advance Student `h_S` on-policy in exact `[B, T, HC*D]` 4-stream HC space!
        for b, (hm_S_c, mj_S_c, valid_c, y_sh_S_c, xS_v_c) in zip(batches, step_cache):
            B_sz, T_sz = int(b["act_bt"].shape[0]), int(b["act_bt"].shape[1])
            valid = valid_c.to(dev)
            xS_v = xS_v_c.to(dev)
            y_pred = op(xS_v, rw, exact_m1=False)
            y_tot_S = (y_sh_S_c.to(dev).float() + y_pred.float()).to(engine.dtype)
            y_full = torch.zeros((B_sz * T_sz, D), device=dev, dtype=engine.dtype)
            y_full[valid] = y_tot_S
            h_S_out = (hm_S_c.to(dev) + (y_full.view(B_sz, T_sz, D).unsqueeze(-2) * mj_S_c.to(dev).unsqueeze(-1)).flatten(-2)) * b["am_f"]
            b["h_S"] = h_S_out.cpu()

        # Fast error check on 2048 tokens
        x_chk = X_S[:2048].to(dev)
        y_chk = Y_star[:2048].to(dev).float()
        yp_chk = op(x_chk, rw, exact_m1=False).float()
        rel = float((y_chk - yp_chk).norm().item() / (y_chk.norm().item() + 1e-12))
        rho_L = (rho_num / (rho_den + 1e-12)) if rho_den > 1e-12 else 1.0
        layer_errs.append({"L": L, "rel": round(rel, 4), "rho": round(rho_L, 4), "s": round(time.time() - t_l, 2)})
        ops_out[L] = op.cpu()
        del op
        if L in (0, 4, 9, 14, 19, 24, 29, 34, 39):
            print(f"    [{arch:14s} L{L:02d}] rel_err={rel:.4f} rho={rho_L:.3f} ({time.time()-t_l:.2f}s)", flush=True)

    mean_rel = sum(x["rel"] for x in layer_errs) / len(layer_errs)
    print(f"  [CASCADE {arch} beta={beta_drift} DONE] 40L mean_rel={mean_rel:.4f} in {time.time()-t0:.1f}s!", flush=True)
    return ops_out, {"mean_rel": round(mean_rel, 4), "elapsed_s": round(time.time() - t0, 1), "layers": layer_errs}


# ---------------------------------------------------------------------------
# 4. Main Unified Experiment U4
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", type=str, default="cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="us_out")
    args = ap.parse_args()

    enforce_exact_det(0)
    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = Qwen4BF16Engine(cache_dir=Path(args.cache_dir), ple_enabled=False)
    runner = PhaseRunner(engine, out_dir=out_dir)
    raw_cache = runner.get_or_compute_raw_baselines()
    raw_hfin_norms = raw_cache["baselines"]["Raw_BF16_PLE_OFF"]["train36_grouped_mm"]["h_fin_norms"]
    pad_id = int(engine.tokenizer.pad_token_id or engine.tokenizer.eos_token_id or 0)

    cal = get_or_build_cal16k(engine, out_dir)
    fast_scr = FastUnifiedScreen(engine, pad_id)

    results: Dict[str, Any] = {}
    live_audits: Dict[str, Any] = {}

    def _run_arm(label: str, **kw: Any) -> Dict[str, Any]:
        print(f"\n--- RUNNING {label} ---", flush=True)
        ops_cpu, diag = run_onpolicy_coop_cascade(engine, cal["seqs"], cal["weights"], **kw)
        gc.collect()
        torch.cuda.empty_cache()
        ops_gpu = {L: o.to(engine.device) for L, o in ops_cpu.items()}
        moe_B = sum(o.param_count() for o in ops_gpu.values()) / 1e9
        hk = CompressedCorePluginHooks(label, engine, core_ops=ops_gpu)
        fs = fast_scr.eval(engine, hk, exact_m1=False)
        t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
        bb = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
        c, b = _compact_t36(t36), _compact_bb(bb)
        print(
            f"  [VERDICT {label:28s}] MoE={moe_B:4.2f}B (+T3={moe_B+0.65:4.2f}B) rel={diag['mean_rel']:.4f} | "
            f"Irred={c['Irred_Core_p']:.3f} Core={c['Core_p']:.3f} WL={c['WL_p']:.3f} OB={c['OB_p_tok0_fixed']:.3f} "
            f"AR={c['AR_p']:.3f} EOS={c['EOS_p']:.3f} | T_EN={c['T_EN']:+5.2f} T_ML={c['T_ML']:+5.2f} "
            f"45w={b['y1945_wwii']:+5.2f} 45a={b['y1945_arith']:+5.2f} | ec={fs['ec_min']:+.2f}",
            flush=True,
        )
        rec = {"moe_B": round(moe_B, 4), "tot_t3_B": round(moe_B + 0.65, 4), "diag": diag, "train36": c, "bb": b, "fast": fs}
        results[label] = rec
        if c["Irred_Core_p"] >= 0.45:
            live_audits[label] = run_batched_live_audit(engine, hk, label)
        del ops_gpu, ops_cpu
        gc.collect()
        torch.cuda.empty_cache()
        return rec

    # 1. Cooperative Native-Door Pruned MoE (`2.03B` -> `2.60B` total `< 3B`, AND `1.03B` -> `1.60B` total!)
    _run_arm("U4_CoopPrune_c32_b05", arch="coop_prune", C_keep=32, beta_drift=0.5, arith_boost=8.0, alpha_e=0.15, alpha_0=0.30, rel_cap=0.75)
    _run_arm("U4_CoopPrune_c16_b05", arch="coop_prune", C_keep=16, beta_drift=0.5, arith_boost=8.0, alpha_e=0.15, alpha_0=0.30, rel_cap=0.75)

    # 2. Cooperative Residual-Shrinkage PerExpertSVD (`1.39B` MoE, mod-16 safe!): Test `beta=0.0` vs Exact HC `beta=0.5`!
    _run_arm("U4_CoopSVD_r32_16_b0", arch="coop_svd", r_gu=32, r_dn=16, beta_drift=0.0, arith_boost=8.0, alpha_e=0.15, alpha_0=0.30, rel_cap=0.50)
    _run_arm("U4_CoopSVD_r32_16_b05", arch="coop_svd", r_gu=32, r_dn=16, beta_drift=0.5, arith_boost=8.0, alpha_e=0.15, alpha_0=0.30, rel_cap=0.50)

    # 3. Cooperative Dense SwiGLU Bank (`1.01B` and `0.50B` MoE — ZERO Experts, ZERO Routers!)
    _run_arm("U4_DenseSwi_F4096_b05", arch="dense_swiglu", F_dense=4096, beta_drift=0.5, arith_boost=8.0, alpha_e=0.10, alpha_0=0.30)
    _run_arm("U4_DenseSwi_F2048_b05", arch="dense_swiglu", F_dense=2048, beta_drift=0.5, arith_boost=8.0, alpha_e=0.10, alpha_0=0.30)

    # 4. Astra's Direct Cluster-Shared Latent Core (`0.62B` MoE, mod-16 safe!)
    _run_arm("U4_ClustDirect_B16_r32_16_b05", arch="cluster_direct", B_clust=16, r_gu=32, r_dn=16, beta_drift=0.5, arith_boost=8.0, alpha_e=0.10, alpha_0=0.30)

    payload = {
        "phase": PHASE_TAG,
        "elapsed_s": round(time.time() - t_all, 1),
        "cal_stats": {"n_seqs": len(cal["seqs"]), "tot_tok": cal["tot_tok"], "arith_tok": cal["arith_tok"]},
        "results": results,
        "live_audits": live_audits,
    }
    out_p = out_dir / f"{PHASE_TAG}.json"
    atomic_json_save(out_p, payload)
    print(f"\n[U4 DONE] Saved -> {out_p} in {payload['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
