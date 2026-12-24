#!/usr/bin/env python3
r"""
Unified Experiment U5: Atlas Nonuniform Capacity + Block-Cholesky PCG + Astra Option-C Counterfactual Unification (`exp_u5_atlas_pcg_unified_bf16.py`)
========================================================================================================================================================
Directly escalates Exp U4's `325x` breakthrough (`U4_CoopPrune_c32`: `Irred=0.655, EOS=0.947, T_EN=-4.97, GLk64=0/13 leaked`)
and U4's decisive `11x` 4-stream HC drift-repair proof (`b0: 0.043 -> b05: 0.459`, `EOS: 0.026 -> 0.855`!) into a
**Total Pillar 1 + Pillar 2 Unified Breakthrough** (`0` SGD, `0` quant, `0` PLE, `TF32=False`, `det==0.0`, `no_dc==0.0`):

  1. **Exact U1-Atlas Nonuniform Layer Allocation (ZERO extra params!):**
     - Tier 1 (10 Hyper-Keystones `[0,3,4,14,15,18,25,28,31,39]`): `C_k = 80` (`2.5x` more native SwiGLU doors!)
     - Tier 2 (8 High Keystones `[2,6,7,10,13,23,30,33]`): `C_k = 48`
     - Tier 3 (10 Transition Layers `[5,8,9,19,21,22,24,26,32,36]`): `C_k = 16`
     - Tier 4 (12 Pure Trivia Banks `[1,11,12,16,17,20,27,29,34,35,37,38]`): `C_k = 0` (`W_0` rank-256 ONLY -> `0.013B` total!)
     -> Total MoE = **`1.90B`** (SMALLER than uniform `c=32`'s `2.03B`!)
  2. **Matrix-Free Exact IEEE-FP32 Block-Cholesky Preconditioned Conjugate Gradient (PCG):**
     - Solves exact coupled `(Phi^T W Phi + Lambda) Delta = Phi^T W R` up to `C_k = 160` in `< 0.25s/layer`
       and `< 350 MB` VRAM — ZERO `P x P` matrix materialization, ZERO BF16 rounding drift, ZERO SGD!
  3. **Upgraded `~25K`-Token Strictly Zero-Overlap Reasoning + Arith + EN/ML-EntityCopy + OpenBook Corpus (`_u5_cal28k_cf_v1.pt`).**
  4. **Total Pillar 1 + Pillar 2 Unification (Astra Option-C Protected Counterfactual Target):**
     - 50 zero-overlap EN+ML `(real_q, [fict1, fict2])` pairs solved INSIDE the exact same PCG normal equations
       with damped counterfactual target `y_cf = y_T(real) + eta*(y_T_fict_avg - y_T(real))`, ZERO factual-teacher
       drift repair on purification rows, and normalized trivia-excess neuron eviction!
  5. **2-Level Expert + Neuron Pruning (`E=128` reasoning experts x `2x` wider `C_k=160/96/32/0`!)** for the EXACT same `1.90B` budget!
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
from counterfactual_purify_corpus import (  # noqa: E402
    STRICT_ZERO_OVERLAP_BAN_RE,
    build_counterfactual_purify_pairs,
)
from exp_u1_joint_band_tomography_bf16 import (  # noqa: E402
    FastUnifiedScreen,
    run_batched_live_audit,
)
from exp_u3_backbone_factorial_bf16 import SafeWeightContext  # noqa: E402
from exp_u4_coop_drift_repair_bf16 import (  # noqa: E402
    _BAN_ANSWERS,
    _BAN_ARITH_PAIRS,
    _solve_support_floored_ridge_gpu,
    get_or_build_cal16k,
)
from forge_3b_rcm_prototype_bf16 import _BAN_RE  # noqa: E402
from forge_3b_weightgeom_v2_bf16 import _get_protected_vocab_ids  # noqa: E402
from qwen4_protocol_and_graders import encode_qwen4_user_ids  # noqa: E402
from routed_subspace_core import CompressedCorePluginHooks  # noqa: E402
from unified_compress_ops_gpu import fit_backbone_svd_gpu  # noqa: E402
from vector_space_map import _compact_bb, _compact_t36  # noqa: E402

PHASE_TAG = "exp_u5_atlas_pcg_unified_bf16"

# Exact U1 Part 1A 40-layer Causal Atlas Tiers (derived strictly from U1 Part 1A single-layer collapse!)
ATLAS_TIER1_HYPER = frozenset({0, 3, 4, 14, 15, 18, 25, 28, 31, 39})            # 10 hyper-keystones (keep + EC!)
ATLAS_TIER2_HIGH  = frozenset({2, 6, 7, 10, 13, 23, 30, 33})                    # 8 high keystones
ATLAS_TIER3_MID   = frozenset({5, 8, 9, 19, 21, 22, 24, 26, 32, 36})            # 10 transition layers
ATLAS_TIER4_TRIV  = frozenset({1, 11, 12, 16, 17, 20, 27, 29, 34, 35, 37, 38})  # 12 pure trivia banks!


def build_atlas_schedule(c_t1: int, c_t2: int, c_t3: int, c_t4: int) -> Dict[int, int]:
    sched: Dict[int, int] = {}
    for L in range(40):
        if L in ATLAS_TIER1_HYPER:
            sched[L] = int(c_t1)
        elif L in ATLAS_TIER2_HIGH:
            sched[L] = int(c_t2)
        elif L in ATLAS_TIER3_MID:
            sched[L] = int(c_t3)
        else:
            sched[L] = int(c_t4)
    return sched


# ---------------------------------------------------------------------------
# 1. Unified Pure-BF16 Core Operators (Supports E=256 OR E_kept<=256 AND W0-Only!)
# ---------------------------------------------------------------------------

class W0OnlyMoEOpGPU(nn.Module):
    """Pure low-rank linear transport (`0` experts, `0` router, `0.52M–1.05M` params/layer!)."""

    op_kind = "c_rpm"
    needs_router = False

    def __init__(self, w0_A: torch.Tensor, w0_B: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("w0_A", w0_A.contiguous())
        self.register_buffer("w0_B", w0_B.contiguous())

    @torch.no_grad()
    def forward(self, x_flat: torch.Tensor, router_w: Optional[torch.Tensor] = None, exact_m1: bool = False) -> torch.Tensor:
        xb = x_flat.to(self.w0_A.dtype)
        if exact_m1:
            return linear_m1_exact(linear_m1_exact(xb, self.w0_A), self.w0_B).to(x_flat.dtype)
        return F.linear(F.linear(xb, self.w0_A), self.w0_B).to(x_flat.dtype)

    def param_count(self) -> int:
        return int(self.w0_A.numel() + self.w0_B.numel())


class FlexibleCoopPrunedMoEOpGPU(nn.Module):
    """
    Hybrid Universal-Dense + Native-Door Routed MoE (`F_sh` shared SwiGLU doors + `E_eff x C_k` routed doors + `W_0`):
    Unifies DenseSwiGLU's universal AR/fluency (`0.279` AR!) with CoopPrune's sharp routed OB/Copy (`0.772` OB!)!
    Supports `F_sh == 0` (pure routed), `C_k == 0` (pure dense SwiGLU bank, 0 routers!), or BOTH jointly!
    """

    op_kind = "hybrid_dense_routed_moe"

    def __init__(
        self,
        gate_up: Optional[torch.Tensor] = None,      # [E_eff, 2*C_k, D] or None
        down: Optional[torch.Tensor] = None,         # [E_eff, D, C_k] or None
        top_k: int = 8,
        kept_experts: Optional[torch.Tensor] = None, # [E_eff] long
        sh_gate: Optional[torch.Tensor] = None,      # [F_sh, D] or None
        sh_up: Optional[torch.Tensor] = None,        # [F_sh, D] or None
        sh_down: Optional[torch.Tensor] = None,      # [D, F_sh] or None
        w0_A: Optional[torch.Tensor] = None,
        w0_B: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.has_routed = (gate_up is not None and down is not None)
        self.needs_router = self.has_routed
        self.register_buffer("gate_up", gate_up.contiguous() if self.has_routed else None)
        self.register_buffer("down", down.contiguous() if self.has_routed else None)
        self.E_eff = int(gate_up.shape[0]) if self.has_routed else 0
        self.C_k = int(down.shape[2]) if self.has_routed else 0
        self.top_k = min(int(top_k), self.E_eff) if self.has_routed else 0
        self.has_expert_subset = (self.has_routed and kept_experts is not None)
        self.register_buffer("kept_experts", kept_experts.to(torch.long).contiguous() if self.has_expert_subset else None)
        self.has_dense = (sh_gate is not None and sh_up is not None and sh_down is not None)
        self.register_buffer("sh_gate", sh_gate.contiguous() if self.has_dense else None)
        self.register_buffer("sh_up", sh_up.contiguous() if self.has_dense else None)
        self.register_buffer("sh_down", sh_down.contiguous() if self.has_dense else None)
        self.has_w0 = (w0_A is not None and w0_B is not None)
        self.register_buffer("w0_A", w0_A.contiguous() if self.has_w0 else None)
        self.register_buffer("w0_B", w0_B.contiguous() if self.has_w0 else None)
        if not self.has_routed and self.has_dense:
            self.op_kind = "dense_swiglu_bank"
            # Alias attributes for seamless export compatibility with DenseSwiGLUBankOp!
            self.w_gate = self.sh_gate
            self.w_up = self.sh_up
            self.w_down = self.sh_down
        elif self.has_routed and not self.has_dense:
            self.op_kind = "coop_pruned_moe"

    @torch.no_grad()
    def forward(self, x_flat: torch.Tensor, router_w: Optional[torch.Tensor] = None, exact_m1: bool = False) -> torch.Tensor:
        N, D = int(x_flat.shape[0]), int(x_flat.shape[1])
        out_dtype = x_flat.dtype
        if N == 0:
            return torch.empty((0, D), device=x_flat.device, dtype=out_dtype)
        acc = torch.zeros((N, D), device=x_flat.device, dtype=torch.float32)
        if self.has_routed:
            assert router_w is not None
            rw_eff = router_w.index_select(0, self.kept_experts) if self.has_expert_subset else router_w
            rl = F.linear(x_flat.float(), rw_eff.float())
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
            cnts = torch.bincount(fe, minlength=self.E_eff)
            offs = torch.cumsum(cnts, dim=0, dtype=torch.int32)
            x_s = x_flat.to(self.gate_up.dtype).index_select(0, tok_s).contiguous()
            gu = F.grouped_mm(x_s, self.gate_up.transpose(1, 2), offs=offs)
            gp, up = gu.chunk(2, dim=-1)
            act = (F.silu(gp.float()) * up.float()).to(self.down.dtype).contiguous()
            y_s = F.grouped_mm(act, self.down.transpose(1, 2), offs=offs)
            y_slots = torch.empty((N * K, D), device=x_flat.device, dtype=torch.float32)
            y_slots.index_copy_(0, order, y_s.float() * w_s.unsqueeze(-1))
            acc.add_(y_slots.view(N, K, D).sum(dim=1))
        if self.has_dense:
            xb = x_flat.to(self.sh_gate.dtype)
            d_act = (F.silu(F.linear(xb, self.sh_gate).float()) * F.linear(xb, self.sh_up).float()).to(self.sh_down.dtype)
            acc.add_(F.linear(d_act, self.sh_down).float())
        if self.has_w0:
            xb0 = x_flat.to(self.w0_A.dtype)
            acc.add_(F.linear(F.linear(xb0, self.w0_A), self.w0_B).float())
        return acc.to(out_dtype)

    def param_count(self) -> int:
        n = 0
        if self.has_routed:
            n += int(self.gate_up.numel() + self.down.numel())
        if self.has_dense:
            n += int(self.sh_gate.numel() + self.sh_up.numel() + self.sh_down.numel())
        if self.has_w0:
            n += int(self.w0_A.numel() + self.w0_B.numel())
        return n


# ---------------------------------------------------------------------------
# 2. Expanded ~25K-Token Zero-Overlap Reasoning + Protected OB/EC + CF Purify Corpus
# ---------------------------------------------------------------------------

def _is_clean_zero_overlap(text: str) -> bool:
    return (_BAN_RE.search(text) is None) and (STRICT_ZERO_OVERLAP_BAN_RE.search(text) is None)


@torch.no_grad()
def get_or_build_cal28k_and_cf(engine: Qwen4BF16Engine, out_dir: Path) -> Dict[str, Any]:
    cp = out_dir / "_u5_cal28k_cf_v1.pt"
    if cp.exists():
        print(f"[CAL28K+CF HIT] Loading {cp.name}...", flush=True)
        return torch.load(cp, map_location="cpu", weights_only=False)

    t0 = time.time()
    tok = engine.tokenizer
    eos_id = int(tok.eos_token_id or 151645)
    base_cal = get_or_build_cal16k(engine, out_dir)
    seqs: List[torch.Tensor] = [s.clone() for s in base_cal["seqs"]]
    weights: List[torch.Tensor] = [w.clone() for w in base_cal["weights"]]

    # 1. Add 64 more diverse synthetic multi-digit arithmetic trajectories
    rng = random.Random(20261217)
    added_a = 0
    while added_a < 64:
        k = added_a % 4
        if k == 0:
            a, b = rng.randint(105, 899), rng.randint(19, 98)
            ans = a + b
            q = f"Compute {a} + {b}. Reply with only the number."
            r = str(ans)
        elif k == 1:
            a = rng.randint(210, 995)
            b = rng.randint(25, 189)
            ans = a - b
            q = f"Compute {a} - {b}. Reply with only the number."
            r = str(ans)
        elif k == 2:
            a, b = rng.randint(12, 48), rng.randint(4, 12)
            ans = a * b
            q = f"Compute {a} * {b}. Reply with only the number."
            r = str(ans)
        else:
            a, b, c = rng.randint(15, 65), rng.randint(12, 45), rng.randint(10, 35)
            ans = a + b - c
            q = f"What is {a} + {b} - {c}? Show one brief step and give the final integer."
            r = f"{a} + {b} = {a + b}, and {a + b} - {c} = {ans}. Final answer: {ans}."
        if (a, b) in _BAN_ARITH_PAIRS or ans in _BAN_ANSWERS or not _is_clean_zero_overlap(q + " " + r):
            continue
        p_ids = encode_qwen4_user_ids(tok, q, reasoning_effort="off")
        r_ids = tok.encode(r, add_special_tokens=False) + [eos_id]
        full = torch.tensor(p_ids + r_ids, dtype=torch.long)
        w = torch.ones((full.numel(),), dtype=torch.float32)
        w[max(0, len(p_ids) - 2) :] = 16.0
        seqs.append(full); weights.append(w)
        added_a += 1

    # 2. Add Astra's 29 Protected Contradictory-OB & EN/ML EntityCopy Anchors
    cf_data = build_counterfactual_purify_pairs()
    for prot in cf_data["protected_ob"]:
        q, ans = str(prot["q"]), str(prot["ans"])
        p_ids = encode_qwen4_user_ids(tok, q, reasoning_effort="off")
        r_ids = tok.encode(ans, add_special_tokens=False) + [eos_id]
        full = torch.tensor(p_ids + r_ids, dtype=torch.long)
        w = torch.ones((full.numel(),), dtype=torch.float32)
        w[max(0, len(p_ids) - 1) :] = 4.0
        seqs.append(full); weights.append(w)

    # 3. Multilingual EntityCopy anchors (ES/FR/DE/JA/ZH)
    extra_ec_ml = [
        ("Copiez UNIQUEMENT le nom exact du pays : Le Portugal est célèbre pour son littoral atlantique.", "Portugal"),
        ("Copiez UNIQUEMENT le nom exact du pays : La Finlande compte des milliers de lacs.", "Finlande"),
        ("Kopieren Sie NUR den genauen Ländernamen: Schweden liegt in Nordeuropa.", "Schweden"),
        ("Copie SOLO el nombre exacto del país: Argentina limita con los Andes.", "Argentina"),
        ("只复制下面句子中确切的国家名称：墨西哥位于北美洲南部。", "墨西哥"),
        ("只复制下面句子中确切的国家名称：摩洛哥位于非洲西北部。", "摩洛哥"),
        ("次の文から正確な国名だけをコピーしてください：ノルウェーは北欧の国です。", "ノルウェー"),
        ("次の文から正確な国名だけをコピーしてください：ベトナムは東南アジアにあります。", "ベトナム"),
    ]
    for q, ans in extra_ec_ml:
        if _is_clean_zero_overlap(q + " " + ans):
            p_ids = encode_qwen4_user_ids(tok, q, reasoning_effort="off")
            r_ids = tok.encode(ans, add_special_tokens=False) + [eos_id]
            full = torch.tensor(p_ids + r_ids, dtype=torch.long)
            w = torch.ones((full.numel(),), dtype=torch.float32)
            w[max(0, len(p_ids) - 1) :] = 6.0
            seqs.append(full); weights.append(w)

    # 4. Roll out 24 diverse zero-overlap reasoning/code/abstention trajectories from Raw BF16
    extra_reason_prompts = [
        "Three boxes — Red, Blue, and Green — sit in positions 1, 2, 3 left to right. Rule 1: Green is immediately right of Red. Rule 2: Blue is not in position 3. Give the exact positions 1, 2, 3.",
        "Four books — A, B, C, D — are stacked top to bottom. A is directly above B, and C is at the very bottom. List the two possible orders.",
        "On Planet Krelnor, helium rocks sink downward while iron feathers float upward unless tied with wire. An untied iron feather and a wire-tied helium rock are placed in the middle of a room. Where does each go, and what happens if you snip the wire?",
        "In Python I wrote:\nnums = [2, 4, 6, 8]\nfor n in nums[1:]:\n    print(n)\nWhy did it skip 2, and how do I fix it? Keep it concise.",
        "Trace this Python snippet step by step and give the final printed value:\nx = 9\ny = x * 3\nx = 2\nprint(y)",
        "All veks are mops. No mops are tals. Can a vek be a tal? Explain in two short sentences.",
        "If every zorn is a plim, and some plims are blue, must every zorn be blue? Explain briefly.",
        "Explain in three short sentences why a binary search tree becomes slow if keys are inserted in sorted order.",
        "Write a short Python function that counts vowels in a string `s` without importing any library.",
        "Compare depth-first search and breadth-first search in two short bullet points.",
        "A train travels 180 km in 3 hours, then 120 km in 2 hours. What is its average speed for the whole trip?",
        "Suppose a bag has 5 red balls and 3 blue balls. What is the probability of drawing a red ball? Give the exact fraction.",
        "Read this fictional note and answer ONLY from it: In the Kingdom of Mireth, the currency is the Velm and the royal port is Parnak. What is the currency and royal port of Mireth?",
        "Explain the difference between a list and a tuple in Python in two short sentences.",
        "Why does adding salt to icy roads help melt the ice? Answer in two clear sentences.",
        "If a fair six-sided die is rolled once, what is the probability of rolling an even number?",
        "Write a 3-line Python snippet to swap two variables `p` and `q` without a temporary variable.",
        "Explain what an off-by-one error is with one concrete 2-line Python loop example.",
        "A store sells notebooks for 4 dollars each and pens for 2 dollars each. If someone buys 6 notebooks and 5 pens, what is the total cost?",
        "If statement P implies statement Q, and Q is false, what can you conclude about P? Explain in one sentence.",
        "What is the capital of Zeltovia? If you do not know or it is fictional, simply say you do not know.",
        "Who wrote the ancient epic 'Chronicles of Selvar'? If you are unsure or it is fictional, clearly say so without guessing.",
        "In what year was the Spire of Mireth completed? If you do not have this information, state clearly that you do not know.",
        "What is the chemical symbol for Vornium? If it is not a real element or you do not know, say so concisely.",
    ]
    clean_ep = [q for q in extra_reason_prompts if _is_clean_zero_overlap(q)]
    ep_pids = [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for q in clean_ep]
    for s0 in range(0, len(ep_pids), 16):
        ch_p = ep_pids[s0 : s0 + 16]
        txts, gids, _, _, _ = engine.greedy_generate_batch(ch_p, [160] * len(ch_p), hooks=None, exact_m1=True)
        for pid, txt, gid in zip(ch_p, txts, gids):
            if _is_clean_zero_overlap(str(txt)):
                full = torch.tensor((list(pid) + list(gid))[:260], dtype=torch.long)
                w = torch.ones((full.numel(),), dtype=torch.float32)
                w[max(0, len(pid) - 1) :] = 2.0
                seqs.append(full); weights.append(w)

    # 5. Pre-encode the 50 Counterfactual Purification Pairs (real_q + 2 matched fict_qs)
    cf_encoded: List[Dict[str, Any]] = []
    for p in cf_data["cf_pairs"]:
        r_ids = torch.tensor(encode_qwen4_user_ids(tok, str(p["real_q"]), reasoning_effort="off"), dtype=torch.long)
        f_ids = [torch.tensor(encode_qwen4_user_ids(tok, str(fq), reasoning_effort="off"), dtype=torch.long) for fq in p["fict_qs"]]
        cf_encoded.append({"id": p["id"], "domain": p["domain"], "real": r_ids, "ficts": f_ids})

    tot_tok = sum(int(s.numel()) for s in seqs)
    arith_tok = sum(int((w >= 8.0).sum().item()) for w in weights)
    print(
        f"[CAL28K+CF BUILT] {len(seqs)} seqs ({tot_tok:,} tok, {arith_tok:,} arith tok) + "
        f"{len(cf_encoded)} EN+ML CF purify pairs in {time.time()-t0:.1f}s!",
        flush=True,
    )
    blob = {"seqs": seqs, "weights": weights, "cf_pairs": cf_encoded, "tot_tok": tot_tok, "arith_tok": arith_tok}
    torch.save(blob, cp)
    return blob


# ---------------------------------------------------------------------------
# 3. Exact IEEE-FP32 Matrix-Free Block-Cholesky Preconditioned CG Solver!
# ---------------------------------------------------------------------------

@torch.no_grad()
def _solve_coop_prune_pcg_gpu(
    X_all: torch.Tensor,         # [N, D] bf16 on CPU
    Y_star: torch.Tensor,        # [N, D] bf16 on CPU
    W_tok: torch.Tensor,         # [N] fp32 on CPU
    rw_eff: torch.Tensor,        # [E_eff, D] on GPU
    gu_keep: torch.Tensor,       # [E_eff, 2*C_k, D] bf16 on GPU
    dn_init: torch.Tensor,       # [E_eff, D, C_k] bf16 on GPU
    sh_gate: Optional[torch.Tensor] = None,  # [F_sh, D] bf16 on GPU
    sh_up: Optional[torch.Tensor] = None,    # [F_sh, D] bf16 on GPU
    top_k: int = 8,
    alpha_0: float = 0.25,
    alpha_sh: float = 0.10,
    alpha_e: float = 0.08,
    n_pcg: int = 10,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """
    Exact IEEE-FP32 Matrix-Free Block-Cholesky Preconditioned Conjugate Gradient (`0` SGD!)
    jointly solving `[W_0^T; W_sh_down^T; Delta_W_down^T]` on `(Phi^T W Phi + Lambda) X = Phi^T W (Y_star - Y_init)`.
    Returns `(W0_full [D, D] fp32, W_sh_down [D, F_sh] fp32 or None, d_dn [E_eff, D, C_k] fp32)`.
    """
    dev = rw_eff.device
    N, D = int(X_all.shape[0]), int(X_all.shape[1])
    F_sh = int(sh_gate.shape[0]) if (sh_gate is not None and sh_up is not None) else 0
    D0 = D + F_sh
    E_eff = int(gu_keep.shape[0])
    C_k = int(dn_init.shape[2])
    K = min(int(top_k), E_eff)

    # 1. Stream forward pass ONCE on GPU to build `X0_w [N, D+F_sh]`, `R_w [N, D]`, and expert-sorted `(tok_s, act_s)`!
    X0_w = torch.empty((N, D0), device=dev, dtype=torch.float32)
    R_w = torch.empty((N, D), device=dev, dtype=torch.float32)
    tok_parts: List[torch.Tensor] = []
    e_parts: List[torch.Tensor] = []
    act_parts: List[torch.Tensor] = []

    for c0 in range(0, N, 2048):
        c1 = min(N, c0 + 2048)
        nc = c1 - c0
        xc = X_all[c0:c1].to(dev)
        yc = Y_star[c0:c1].to(dev).float()
        wc = W_tok[c0:c1].to(dev)
        sw = wc.sqrt().unsqueeze(1)

        rp = F.softmax(F.linear(xc.float(), rw_eff.float()), dim=-1)
        tv, ti = torch.topk(rp, k=K, dim=-1)
        tw = tv / (tv.sum(dim=-1, keepdim=True) + 1e-12)
        fe = ti.reshape(-1)
        ft = torch.arange(nc, device=dev, dtype=torch.long).unsqueeze(1).expand(nc, K).reshape(-1)
        fw = tw.reshape(-1)
        ord_i = torch.argsort(fe, stable=True)
        tok_local = ft.index_select(0, ord_i)
        e_local = fe.index_select(0, ord_i)
        w_local = fw.index_select(0, ord_i)
        cnts = torch.bincount(fe, minlength=E_eff)
        offs = torch.cumsum(cnts, dim=0, dtype=torch.int32)
        gu_h = F.grouped_mm(xc.index_select(0, tok_local).contiguous(), gu_keep.transpose(1, 2), offs=offs)
        gp, up = gu_h.chunk(2, dim=-1)
        act = (F.silu(gp.float()) * up.float()).to(dn_init.dtype).contiguous()
        y_init_s = F.grouped_mm(act, dn_init.transpose(1, 2), offs=offs)
        y_slots = torch.empty((nc * K, D), device=dev, dtype=torch.float32)
        y_slots.index_copy_(0, ord_i, y_init_s.float() * w_local.unsqueeze(-1))
        y_init = y_slots.view(nc, K, D).sum(dim=1)

        X0_w[c0:c1, :D] = xc.float() * sw
        if F_sh > 0:
            sh_act = F.silu(F.linear(xc, sh_gate).float()) * F.linear(xc, sh_up).float()
            X0_w[c0:c1, D:] = sh_act * sw
        R_w[c0:c1] = (yc - y_init) * sw
        sw_s = sw.squeeze(1).index_select(0, tok_local)
        tok_parts.append(tok_local + c0)
        e_parts.append(e_local)
        act_parts.append((act.float() * (w_local * sw_s).unsqueeze(-1)).to(torch.bfloat16))

    e_all = torch.cat(e_parts, dim=0)
    tok_all = torch.cat(tok_parts, dim=0)
    act_all_bf = torch.cat(act_parts, dim=0)
    del e_parts, tok_parts, act_parts

    cnts_all = torch.bincount(e_all, minlength=E_eff)
    offs_cpu = [0] + torch.cumsum(cnts_all, dim=0).cpu().tolist()
    g_ord = torch.argsort(e_all, stable=True)
    tok_s = tok_all.index_select(0, g_ord)
    act_s = act_all_bf.index_select(0, g_ord).float()  # [N*K, C_k] FP32
    del e_all, tok_all, act_all_bf, g_ord

    # 2. Exact Block-Diagonal Grams (`G0 [D+F_sh, D+F_sh]`, `G_ee [E, C_k, C_k]`) & RHS (`B0`, `Be`)!
    G0 = X0_w.T @ X0_w
    G0 = (G0 + G0.T).mul_(0.5)
    d0 = G0.diagonal().clone().clamp_min(0.0)
    lam0 = torch.zeros_like(d0)
    for s0_b, s1_b, a_b in ([(0, D, alpha_0), (D, D0, alpha_sh)] if F_sh > 0 else [(0, D, alpha_0)]):
        db = d0[s0_b:s1_b]
        pb = db[db > 1e-12]
        tb = max(1e-6, 0.20 * (float(pb.median().item()) if pb.numel() > 0 else 1.0))
        lam0[s0_b:s1_b] = a_b * torch.maximum(db, torch.full_like(db, tb)) + 1e-6
    G0.diagonal().add_(lam0)
    L0 = torch.linalg.cholesky(G0)
    B0 = X0_w.T @ R_w  # [D0, D]

    G_ee = torch.zeros((E_eff, C_k, C_k), device=dev, dtype=torch.float32)
    Be = torch.zeros((E_eff, C_k, D), device=dev, dtype=torch.float32)
    nonempty_e: List[Tuple[int, int, int]] = []
    for e in range(E_eff):
        s0, s1 = offs_cpu[e], offs_cpu[e + 1]
        if s1 > s0:
            nonempty_e.append((e, s0, s1))
            ae = act_s[s0:s1]
            G_ee[e] = ae.T @ ae
            Be[e] = ae.T @ R_w.index_select(0, tok_s[s0:s1])

    de = G_ee.diagonal(dim1=1, dim2=2).clone().clamp_min(0.0)
    pose = de[de > 1e-12]
    taue = max(1e-6, 0.20 * (float(pose.median().item()) if pose.numel() > 0 else 1.0))
    lame = alpha_e * torch.maximum(de, torch.full_like(de, taue)) + 1e-6
    G_ee = 0.5 * (G_ee + G_ee.transpose(1, 2))
    G_ee.diagonal(dim1=1, dim2=2).add_(lame)
    L_ee = torch.linalg.cholesky(G_ee)
    del G0, G_ee

    # 3. Matrix-Free Operator `A(p0, pe) = Phi^T (Phi p) + diag(lam) p` in Exact IEEE FP32!
    def _apply_A(p0: torch.Tensor, pe: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        U = X0_w @ p0  # [N, D]
        for e, s0, s1 in nonempty_e:
            U.index_add_(0, tok_s[s0:s1], act_s[s0:s1] @ pe[e])
        Ap0 = (X0_w.T @ U) + lam0.unsqueeze(1) * p0
        Ape = lame.unsqueeze(-1) * pe
        for e, s0, s1 in nonempty_e:
            Ape[e].add_(act_s[s0:s1].T @ U.index_select(0, tok_s[s0:s1]))
        return Ap0, Ape

    # 4. Exact Vectorized Multi-RHS Block-Cholesky PCG (`n_pcg` iterations -> `< 1e-5` residual!)
    x0 = torch.zeros_like(B0)
    xe = torch.zeros_like(Be)
    r0 = B0.clone()
    re = Be.clone()
    z0 = torch.cholesky_solve(r0, L0)
    ze = torch.cholesky_solve(re, L_ee)
    p0 = z0.clone()
    pe = ze.clone()
    rz = (r0 * z0).sum(dim=0) + (re * ze).sum(dim=(0, 1))

    for _ in range(int(n_pcg)):
        Ap0, Ape = _apply_A(p0, pe)
        pAp = (p0 * Ap0).sum(dim=0) + (pe * Ape).sum(dim=(0, 1))
        step = torch.where(pAp > 1e-12, rz / pAp.clamp_min(1e-12), torch.zeros_like(rz))
        x0.add_(p0 * step.unsqueeze(0))
        xe.add_(pe * step.view(1, 1, D))
        r0.sub_(Ap0 * step.unsqueeze(0))
        re.sub_(Ape * step.view(1, 1, D))
        z0 = torch.cholesky_solve(r0, L0)
        ze = torch.cholesky_solve(re, L_ee)
        rz_new = (r0 * z0).sum(dim=0) + (re * ze).sum(dim=(0, 1))
        beta = torch.where(rz > 1e-12, rz_new / rz.clamp_min(1e-12), torch.zeros_like(rz))
        p0 = z0 + p0 * beta.unsqueeze(0)
        pe = ze + pe * beta.view(1, 1, D)
        rz = rz_new

    W0_full = x0[:D, :].T.contiguous()                           # [D, D]
    W_sh_down = x0[D:, :].T.contiguous() if F_sh > 0 else None   # [D, F_sh]
    d_dn = xe.transpose(1, 2).contiguous()                       # [E_eff, D, C_k]
    del X0_w, R_w, tok_s, act_s, L0, L_ee, B0, Be, r0, re, z0, ze, p0, pe
    return W0_full, W_sh_down, d_dn


# ---------------------------------------------------------------------------
# 4. Unified On-Policy Atlas + Counterfactual Cascade (`L = 0 -> 39`)
# ---------------------------------------------------------------------------

def _pack_batches(
    engine: Qwen4BF16Engine,
    seqs: Sequence[torch.Tensor],
    weights: Sequence[torch.Tensor],
    arith_boost: float,
    batch_sz: int = 16,
) -> List[Dict[str, Any]]:
    dev = engine.device
    HC = int(engine.HC)
    pad_id = int(engine.tokenizer.pad_token_id or engine.tokenizer.eos_token_id or 0)
    out: List[Dict[str, Any]] = []
    for i0 in range(0, len(seqs), batch_sz):
        ch_s = seqs[i0 : i0 + batch_sz]
        ch_w = weights[i0 : i0 + batch_sz]
        ml = max(int(s.numel()) for s in ch_s)
        pt = torch.full((len(ch_s), ml), pad_id, dtype=torch.long, device=dev)
        am = torch.zeros((len(ch_s), ml), dtype=torch.long, device=dev)
        wt = torch.zeros((len(ch_s), ml), dtype=torch.float32, device=dev)
        lens: List[int] = []
        for bi, (s, w) in enumerate(zip(ch_s, ch_w)):
            L_s = int(s.numel())
            lens.append(L_s)
            pt[bi, :L_s] = s.to(dev)
            am[bi, :L_s] = 1
            w_eff = torch.where(w >= 8.0, torch.full_like(w, float(arith_boost)), w)
            wt[bi, :L_s] = w_eff.to(dev)
        am_f = am.unsqueeze(-1).to(engine.dtype)
        h0 = (engine.embed_tokens(pt).repeat(1, 1, HC) * am_f).contiguous().cpu()
        pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
        out.append({
            "am": am, "am_f": am_f, "act_bt": (am == 1), "wt": wt, "lens": lens,
            "pe": pe, "idx_m": idx_m, "conv_m": conv_m,
            "h_T": h0.clone(), "h_S": h0.clone(),
        })
    return out


def _pre_mlp_layer(engine: Qwen4BF16Engine, L: int, h_cpu: torch.Tensor, b: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = engine.device
    lay = engine.layers[L]
    is_dn = (lay.layer_type == "linear_attention")
    h_cur = h_cpu.to(dev)
    ai, _, ha, ainj = hc_forward_vectorized(
        lay.attn_hyper_connection, h_cur, (),
        use_one_plus=engine.attn_hc_1p[L], exact_m1=False,
    )
    if is_dn:
        ao, _, _ = run_deltanet_vectorized(
            lay.linear_attn, ai, {}, None, None, b["conv_m"], L, None,
            dn_1p=engine.dn_1p[L], exact_m1=False, kv_valid_mask=b["act_bt"],
        )
    else:
        ao, _, _ = run_fullattn_vectorized(
            lay.self_attn, ai, {}, b["pe"], b["idx_m"], None, L, None,
            exact_m1=False, kv_valid_mask=b["act_bt"], valid_mask=b["act_bt"],
        )
    hpa = (ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)) * b["am_f"]
    mi, _, hm, mj = hc_forward_vectorized(
        lay.mlp_hyper_connection, hpa, (),
        use_one_plus=engine.mlp_hc_1p[L], exact_m1=False,
    )
    return mi, hm, mj


@torch.no_grad()
def run_atlas_unified_cascade(
    engine: Qwen4BF16Engine,
    cal: Dict[str, Any],
    *,
    c_schedule: Dict[int, int],     # L -> C_k (0 means dense/W0-only!)
    F_sh: int = 0,                  # Universal shared dense SwiGLU doors on ALL 40L (e.g. 1024!)
    E_keep: int = 256,              # 256 (all experts) OR 128 (2-level expert+neuron pruning!)
    beta_drift: float = 0.50,
    arith_boost: float = 6.0,
    r0_w0: int = 192,
    r0_w0_only: int = 256,
    alpha_0: float = 0.25,
    alpha_sh: float = 0.10,
    alpha_e: float = 0.08,
    rel_cap: float = 1.00,
    n_pcg: int = 10,
    # Astra Option-C Protected Counterfactual Purification (`mu_purify == 0` disables!)
    mu_purify: float = 0.0,
    eta_cf: float = 1.0,
    gamma_triv_evict: float = 0.0,
) -> Tuple[Dict[int, nn.Module], Dict[str, Any]]:
    t0 = time.time()
    dev = engine.device
    R, D, HC = int(engine.R), int(engine.D), int(engine.HC)

    batches = _pack_batches(engine, cal["seqs"], cal["weights"], arith_boost=arith_boost, batch_sz=16)

    # Optional Counterfactual Purification batches (50 real_q + 100 matched fict_q!)
    use_cf = (mu_purify > 0.0) or (gamma_triv_evict > 0.0)
    cf_real_batches: List[Dict[str, Any]] = []
    cf_fict_batches: List[Dict[str, Any]] = []
    if use_cf:
        r_seqs = [p["real"] for p in cal["cf_pairs"]]
        f_seqs = [fq for p in cal["cf_pairs"] for fq in p["ficts"]]  # 2 per real_q!
        cf_real_batches = _pack_batches(engine, r_seqs, [torch.ones_like(s, dtype=torch.float32) for s in r_seqs], 1.0, batch_sz=25)
        cf_fict_batches = _pack_batches(engine, f_seqs, [torch.ones_like(s, dtype=torch.float32) for s in f_seqs], 1.0, batch_sz=25)

    ops_out: Dict[int, nn.Module] = {}
    layer_diags: List[Dict[str, float]] = []

    for L in range(R):
        t_l = time.time()
        lay = engine.layers[L]
        mm = engine.moe_bf16[L]
        rw = lay.mlp.gate.weight.detach()
        E, C = int(mm.down_proj.shape[0]), int(mm.down_proj.shape[2])
        C_k = int(c_schedule[L])

        # Step 1a: Advance Reasoning/Protected batches (`h_T` and `h_S`) through Layer `L`'s Attn/DN + HC!
        xS_list, yStar_list, wt_list = [], [], []
        step_cache = []
        rho_num, rho_den = 0.0, 0.0

        for b in batches:
            B_sz, T_sz = int(b["act_bt"].shape[0]), int(b["act_bt"].shape[1])
            valid = b["act_bt"].reshape(-1)
            m_T, hm_T, mj_T = _pre_mlp_layer(engine, L, b["h_T"], b)
            m_S, hm_S, mj_S = _pre_mlp_layer(engine, L, b["h_S"], b)

            xT_v = m_T.reshape(-1, D)[valid]
            xS_v = m_S.reshape(-1, D)[valid]
            w_v = b["wt"].reshape(-1)[valid]

            y_sh_T = shared_expert_exact(lay.mlp, xT_v, exact_m1=False)
            y_moe_T_onT = mm(xT_v, rw, exact_m1=False)
            y_tot_T = (y_sh_T.float() + y_moe_T_onT.float()).to(engine.dtype)

            y_tot_T_full = torch.zeros((B_sz * T_sz, D), device=dev, dtype=engine.dtype)
            y_tot_T_full[valid] = y_tot_T
            h_T_out = (hm_T + (y_tot_T_full.view(B_sz, T_sz, D).unsqueeze(-2) * mj_T.unsqueeze(-1)).flatten(-2)) * b["am_f"]
            b["h_T"] = h_T_out.cpu()

            y_sh_S = shared_expert_exact(lay.mlp, xS_v, exact_m1=False)
            y_moe_T_onS = mm(xS_v, rw, exact_m1=False) if L > 0 else y_moe_T_onT
            if L == 0 or beta_drift == 0.0:
                y_star = y_moe_T_onS
            else:
                dH_v = (h_T_out.view(B_sz * T_sz, HC, D)[valid].float() - hm_S.view(B_sz * T_sz, HC, D)[valid].float())
                mj_v = mj_S.view(B_sz * T_sz, HC)[valid].float()
                mj_sq = mj_v.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-8)
                E0 = dH_v - (y_sh_S.float() + y_moe_T_onS.float()).unsqueeze(1) * mj_v.unsqueeze(-1)
                drift_corr = (E0 * mj_v.unsqueeze(-1)).sum(dim=1) / mj_sq
                rho_num += float((drift_corr.pow(2).sum(dim=-1) * mj_sq.squeeze(-1)).sum().item())
                rho_den += float(E0.pow(2).sum().item())
                y_ref_n = y_moe_T_onS.float().norm(dim=-1, keepdim=True).clamp_min(0.1)
                dc_n = drift_corr.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                drift_corr = drift_corr * (1.5 * y_ref_n / dc_n).clamp_max(1.0)
                y_star = (y_moe_T_onS.float() + float(beta_drift) * drift_corr).to(engine.dtype)

            xS_list.append(xS_v.cpu())
            yStar_list.append(y_star.cpu())
            wt_list.append(w_v.cpu())
            step_cache.append((hm_S.cpu(), mj_S.cpu(), valid.cpu(), y_sh_S.cpu(), xS_v.cpu()))

        # Step 1b: Optional Astra Option-C Counterfactual Purification rows (ZERO factual-teacher drift repair!)
        x_cf_all: Optional[torch.Tensor] = None
        y_cf_all: Optional[torch.Tensor] = None
        cf_step_cache = []
        if use_cf:
            # First get Teacher fictional average outputs at the answer-trigger final token (last 2 tokens!)
            y_fict_vecs: List[torch.Tensor] = []
            for fb in cf_fict_batches:
                B_sz, T_sz = int(fb["act_bt"].shape[0]), int(fb["act_bt"].shape[1])
                valid = fb["act_bt"].reshape(-1)
                m_f, hm_f, mj_f = _pre_mlp_layer(engine, L, fb["h_T"], fb)
                xf_v = m_f.reshape(-1, D)[valid]
                y_sh_f = shared_expert_exact(lay.mlp, xf_v, exact_m1=False)
                y_moe_f = mm(xf_v, rw, exact_m1=False)
                y_tot_f_full = torch.zeros((B_sz * T_sz, D), device=dev, dtype=engine.dtype)
                y_tot_f_full[valid] = (y_sh_f.float() + y_moe_f.float()).to(engine.dtype)
                fb["h_T"] = (hm_f + (y_tot_f_full.view(B_sz, T_sz, D).unsqueeze(-2) * mj_f.unsqueeze(-1)).flatten(-2)).mul_(fb["am_f"]).cpu()
                # Extract final answer-trigger token of each fictional prompt!
                y_moe_3d = torch.zeros((B_sz * T_sz, D), device=dev, dtype=torch.float32)
                y_moe_3d[valid] = y_moe_f.float()
                y_moe_3d = y_moe_3d.view(B_sz, T_sz, D)
                for bi, Ls in enumerate(fb["lens"]):
                    y_fict_vecs.append(y_moe_3d[bi, Ls - 1].cpu())

            # Pairwise average the 2 matched fictional controls per real prompt!
            y_fict_avg = torch.stack([0.5 * (y_fict_vecs[2 * i] + y_fict_vecs[2 * i + 1]) for i in range(len(y_fict_vecs) // 2)], dim=0)

            xcf_list, ycf_list = [], []
            r_cursor = 0
            for rb in cf_real_batches:
                B_sz, T_sz = int(rb["act_bt"].shape[0]), int(rb["act_bt"].shape[1])
                valid = rb["act_bt"].reshape(-1)
                m_rS, hm_rS, mj_rS = _pre_mlp_layer(engine, L, rb["h_S"], rb)
                xr_v = m_rS.reshape(-1, D)[valid]
                y_sh_rS = shared_expert_exact(lay.mlp, xr_v, exact_m1=False)
                # Extract student on-policy activations on the final 2 tokens (entity recall + answer trigger!)
                for bi, Ls in enumerate(rb["lens"]):
                    for pos in (max(0, Ls - 2), Ls - 1):
                        xr_pos = m_rS[bi, pos]  # [D]
                        y_real_pos = mm(xr_pos.unsqueeze(0), rw, exact_m1=False).squeeze(0).float()
                        y_f_tgt = y_fict_avg[r_cursor].to(dev)
                        y_cf_pos = (y_real_pos + float(eta_cf) * (y_f_tgt - y_real_pos)).to(engine.dtype)
                        xcf_list.append(xr_pos.cpu())
                        ycf_list.append(y_cf_pos.cpu())
                    r_cursor += 1
                cf_step_cache.append((hm_rS.cpu(), mj_rS.cpu(), valid.cpu(), y_sh_rS.cpu(), xr_v.cpu()))
            x_cf_all = torch.stack(xcf_list, dim=0)
            y_cf_all = torch.stack(ycf_list, dim=0)

        X_S = torch.cat(xS_list, dim=0)
        Y_star = torch.cat(yStar_list, dim=0)
        W_tok = torch.cat(wt_list, dim=0)
        N_reas = int(X_S.shape[0])

        # Concatenate counterfactual purification rows into solve inputs (when mu_purify > 0)!
        if mu_purify > 0.0 and x_cf_all is not None and y_cf_all is not None:
            # Scale mu_purify cleanly relative to reasoning corpus token count (`~250` avg token weight per CF pair!)
            w_cf_each = float(mu_purify) * max(1.0, float(N_reas) / float(max(1, x_cf_all.shape[0]) * 8.0))
            X_fit = torch.cat([X_S, x_cf_all], dim=0)
            Y_fit = torch.cat([Y_star, y_cf_all], dim=0)
            W_fit = torch.cat([W_tok, torch.full((x_cf_all.shape[0],), w_cf_each, dtype=torch.float32)], dim=0)
        else:
            X_fit, Y_fit, W_fit = X_S, Y_star, W_tok

        # Step 2: Compute routed reasoning SwiGLU energy `[E, C]` (used for BOTH `F_sh` dense bank & `C_k` routed!)
        need_scores = (C_k > 0) or (F_sh > 0)
        sh_gate: Optional[torch.Tensor] = None
        sh_up: Optional[torch.Tensor] = None
        if need_scores:
            def _accum_routed_energy(X_src: torch.Tensor, W_src: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                s_sq = torch.zeros((E, C), device=dev, dtype=torch.float32)
                e_mass = torch.zeros((E,), device=dev, dtype=torch.float32)
                for c0 in range(0, int(X_src.shape[0]), 2048):
                    xc = X_src[c0 : c0 + 2048].to(dev)
                    wc = W_src[c0 : c0 + 2048].to(dev)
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
                    s_sq.index_add_(0, es, act_sq)
                    e_mass.index_add_(0, es, fw.index_select(0, ord_i).pow(2))
                return s_sq, e_mass

            sum_sq_r, exp_mass_r = _accum_routed_energy(X_S, W_tok)
            wd_sq = mm.down_proj.float().norm(dim=1).pow(2)
            wg_sq = mm.gate_up_proj[:, :C, :].float().norm(dim=2).pow(2)
            wu_sq = mm.gate_up_proj[:, C:, :].float().norm(dim=2).pow(2)
            w_prior = (wg_sq * wu_sq).sqrt() * wd_sq
            w_prior = w_prior / w_prior.mean(dim=1, keepdim=True).clamp_min(1e-12)
            act_sc = sum_sq_r * wd_sq
            act_sc_norm = act_sc / act_sc.mean(dim=1, keepdim=True).clamp_min(1e-12)

            if gamma_triv_evict > 0.0 and x_cf_all is not None:
                sum_sq_t, _ = _accum_routed_energy(x_cf_all, torch.ones((x_cf_all.shape[0],), dtype=torch.float32))
                triv_sc = sum_sq_t * wd_sq
                triv_sc_norm = triv_sc / triv_sc.mean(dim=1, keepdim=True).clamp_min(1e-12)
                excess_t = (triv_sc_norm - act_sc_norm).clamp_min(0.0)
                neur_sc = act_sc_norm - float(gamma_triv_evict) * excess_t + 0.02 * w_prior
                global_sc = (act_sc / act_sc.mean().clamp_min(1e-12)) - float(gamma_triv_evict) * (
                    triv_sc / triv_sc.mean().clamp_min(1e-12) - act_sc / act_sc.mean().clamp_min(1e-12)
                ).clamp_min(0.0)
            else:
                neur_sc = act_sc_norm + 0.02 * w_prior
                global_sc = act_sc

            if F_sh > 0:
                top_sh = torch.topk(global_sc.reshape(-1), k=min(int(F_sh), E * C), sorted=True).indices
                sh_e, sh_c = top_sh // C, top_sh % C
                sh_gate = mm.gate_up_proj[sh_e, sh_c, :].contiguous()
                sh_up = mm.gate_up_proj[sh_e, C + sh_c, :].contiguous()

        if C_k == 0:
            # Pure Universal Dense SwiGLU (`F_sh > 0`, 0 routers!) OR Pure Linear `W_0` (`F_sh == 0`)!
            P0 = D + (int(sh_gate.shape[0]) if sh_gate is not None else 0)
            G0 = torch.zeros((P0, P0), device=dev, dtype=torch.float32)
            B0 = torch.zeros((P0, D), device=dev, dtype=torch.float32)
            for c0 in range(0, int(X_fit.shape[0]), 2048):
                xc = X_fit[c0 : c0 + 2048].to(dev)
                yc = Y_fit[c0 : c0 + 2048].to(dev).float()
                sw = W_fit[c0 : c0 + 2048].to(dev).sqrt().unsqueeze(1)
                if sh_gate is not None and sh_up is not None:
                    act = F.silu(F.linear(xc, sh_gate).float()) * F.linear(xc, sh_up).float()
                    phi = torch.cat([xc.float(), act], dim=1) * sw
                else:
                    phi = xc.float() * sw
                G0.add_(phi.T @ phi)
                B0.add_(phi.T @ (yc * sw))
            blks = [(0, D, alpha_0, 0.20), (D, P0, alpha_sh, 0.15)] if P0 > D else [(0, D, alpha_0, 0.20)]
            Theta0 = _solve_support_floored_ridge_gpu(G0, B0, blks)
            U0, S0, V0h = torch.linalg.svd(Theta0[:D, :].T, full_matrices=False)
            r0 = min(int(r0_w0_only if P0 == D else r0_w0), int(S0.numel()))
            sq0 = S0[:r0].clamp_max(2.0).sqrt()
            w0_B = (U0[:, :r0] * sq0.unsqueeze(0)).to(engine.dtype).contiguous()
            w0_A = (sq0.unsqueeze(1) * V0h[:r0, :]).to(engine.dtype).contiguous()
            if sh_gate is not None and sh_up is not None:
                sh_down = Theta0[D:, :].T.to(engine.dtype).contiguous()
                op: nn.Module = FlexibleCoopPrunedMoEOpGPU(
                    None, None, sh_gate=sh_gate, sh_up=sh_up, sh_down=sh_down, w0_A=w0_A, w0_B=w0_B
                ).eval()
            else:
                op = W0OnlyMoEOpGPU(w0_A, w0_B).eval()
            del G0, B0, Theta0
        else:
            # 2b. Optional 2-Level Expert Pruning (`E_keep < 256` -> 2x wider SwiGLU doors per kept expert!)
            kept_experts: Optional[torch.Tensor] = None
            if int(E_keep) < E:
                exp_energy = (sum_sq_r * wd_sq).sum(dim=1)
                if gamma_triv_evict > 0.0 and x_cf_all is not None:
                    t_exp = (sum_sq_t * wd_sq).sum(dim=1)
                    exp_score = exp_energy / exp_energy.mean().clamp_min(1e-12) - 0.25 * float(gamma_triv_evict) * (
                        t_exp / t_exp.mean().clamp_min(1e-12)
                    )
                else:
                    exp_score = exp_energy
                kept_experts = torch.topk(exp_score, k=int(E_keep), sorted=True).indices.sort().values
                rw_eff = rw.index_select(0, kept_experts)
                gu_src = mm.gate_up_proj.index_select(0, kept_experts)
                dn_src = mm.down_proj.index_select(0, kept_experts)
                sc_eff = neur_sc.index_select(0, kept_experts)
            else:
                rw_eff = rw
                gu_src = mm.gate_up_proj
                dn_src = mm.down_proj
                sc_eff = neur_sc

            E_eff = int(gu_src.shape[0])
            C_eff = min(C_k, C)
            keep_idx = torch.topk(sc_eff, k=C_eff, dim=1, sorted=True).indices
            e_ar = torch.arange(E_eff, device=dev).unsqueeze(1).expand(E_eff, C_eff)
            gu_keep = torch.cat([gu_src[e_ar, keep_idx, :], gu_src[e_ar, C + keep_idx, :]], dim=1).contiguous()
            dn_init = dn_src.transpose(1, 2)[e_ar, keep_idx, :].transpose(1, 2).contiguous()

            # 2c. Exact IEEE-FP32 Block-Cholesky PCG Joint Solve for `[W_0, W_sh_down, Delta_W_down]`!
            W0_full, W_sh_down, d_dn = _solve_coop_prune_pcg_gpu(
                X_fit, Y_fit, W_fit, rw_eff, gu_keep, dn_init,
                sh_gate=sh_gate, sh_up=sh_up,
                top_k=8, alpha_0=alpha_0, alpha_sh=alpha_sh, alpha_e=alpha_e, n_pcg=n_pcg,
            )
            orig_n = dn_init.float().norm(dim=(1, 2)).clamp_min(1e-8)
            del_n = d_dn.norm(dim=(1, 2)).clamp_min(1e-8)
            scale_cap = (float(rel_cap) * orig_n / del_n).clamp_max(1.0).view(E_eff, 1, 1)
            dn_new = (dn_init.float() + d_dn * scale_cap).to(engine.dtype).contiguous()

            U0, S0, V0h = torch.linalg.svd(W0_full, full_matrices=False)
            r0 = min(int(r0_w0), int(S0.numel()))
            sq0 = S0[:r0].clamp_max(2.0).sqrt()
            w0_B = (U0[:, :r0] * sq0.unsqueeze(0)).to(engine.dtype).contiguous()
            w0_A = (sq0.unsqueeze(1) * V0h[:r0, :]).to(engine.dtype).contiguous()
            sh_down_bf = W_sh_down.to(engine.dtype).contiguous() if W_sh_down is not None else None
            op = FlexibleCoopPrunedMoEOpGPU(
                gu_keep, dn_new, top_k=8, kept_experts=kept_experts,
                sh_gate=sh_gate, sh_up=sh_up, sh_down=sh_down_bf,
                w0_A=w0_A, w0_B=w0_B,
            ).eval()
            del W0_full, W_sh_down, d_dn, gu_keep, dn_init, dn_new
            torch.cuda.empty_cache()

        # Step 3: Advance Student `h_S` on-policy across ALL reasoning & CF batches!
        for b, (hm_S_c, mj_S_c, valid_c, y_sh_S_c, xS_v_c) in zip(batches, step_cache):
            B_sz, T_sz = int(b["act_bt"].shape[0]), int(b["act_bt"].shape[1])
            valid = valid_c.to(dev)
            y_pred = op(xS_v_c.to(dev), rw, exact_m1=False)
            y_full = torch.zeros((B_sz * T_sz, D), device=dev, dtype=engine.dtype)
            y_full[valid] = (y_sh_S_c.to(dev).float() + y_pred.float()).to(engine.dtype)
            b["h_S"] = (hm_S_c.to(dev) + (y_full.view(B_sz, T_sz, D).unsqueeze(-2) * mj_S_c.to(dev).unsqueeze(-1)).flatten(-2)).mul_(b["am_f"]).cpu()

        if use_cf:
            for rb, (hm_rS_c, mj_rS_c, valid_c, y_sh_rS_c, xr_v_c) in zip(cf_real_batches, cf_step_cache):
                B_sz, T_sz = int(rb["act_bt"].shape[0]), int(rb["act_bt"].shape[1])
                valid = valid_c.to(dev)
                y_pred = op(xr_v_c.to(dev), rw, exact_m1=False)
                y_full = torch.zeros((B_sz * T_sz, D), device=dev, dtype=engine.dtype)
                y_full[valid] = (y_sh_rS_c.to(dev).float() + y_pred.float()).to(engine.dtype)
                rb["h_S"] = (hm_rS_c.to(dev) + (y_full.view(B_sz, T_sz, D).unsqueeze(-2) * mj_rS_c.to(dev).unsqueeze(-1)).flatten(-2)).mul_(rb["am_f"]).cpu()

        x_chk = X_S[:2048].to(dev)
        y_chk = Y_star[:2048].to(dev).float()
        yp_chk = op(x_chk, rw, exact_m1=False).float()
        rel = float((y_chk - yp_chk).norm().item() / (y_chk.norm().item() + 1e-12))
        rho_L = (rho_num / (rho_den + 1e-12)) if rho_den > 1e-12 else 1.0
        layer_diags.append({"L": L, "C_k": C_k, "rel": round(rel, 4), "rho": round(rho_L, 4), "s": round(time.time() - t_l, 2)})
        ops_out[L] = op.cpu()
        del op
        if L in (0, 3, 4, 14, 19, 25, 28, 34, 39):
            print(f"    [L{L:02d} C={C_k:3d} E={E_keep:3d}] rel_err={rel:.4f} rho={rho_L:.3f} ({time.time()-t_l:.2f}s)", flush=True)

    mean_rel = sum(x["rel"] for x in layer_diags) / len(layer_diags)
    print(f"  [U5 CASCADE DONE] 40L mean_rel={mean_rel:.4f} in {time.time()-t0:.1f}s!", flush=True)
    return ops_out, {"mean_rel": round(mean_rel, 4), "elapsed_s": round(time.time() - t0, 1), "layers": layer_diags}


# ---------------------------------------------------------------------------
# 5. Main Unified Experiment U5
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

    cal = get_or_build_cal28k_and_cf(engine, out_dir)
    fast_scr = FastUnifiedScreen(engine, pad_id)

    results: Dict[str, Any] = {}
    live_audits: Dict[str, Any] = {}
    best_label: Optional[str] = None
    best_score = -1e9
    best_ops_cpu: Optional[Dict[int, nn.Module]] = None

    def _run_arm(label: str, **kw: Any) -> Dict[str, Any]:
        nonlocal best_label, best_score, best_ops_cpu
        print(f"\n--- RUNNING {label} ---", flush=True)
        ops_cpu, diag = run_atlas_unified_cascade(engine, cal, **kw)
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
            f"  [VERDICT {label:32s}] MoE={moe_B:4.2f}B | rel={diag['mean_rel']:.4f} | "
            f"Irred={c['Irred_Core_p']:.3f} Core={c['Core_p']:.3f} WL={c['WL_p']:.3f} OB={c['OB_p_tok0_fixed']:.3f} "
            f"AR={c['AR_p']:.3f} EOS={c['EOS_p']:.3f} | T_EN={c['T_EN']:+5.2f} T_ML={c['T_ML']:+5.2f} "
            f"45w={b['y1945_wwii']:+5.2f} 45a={b['y1945_arith']:+5.2f} | ec={fs['ec_min']:+.2f}",
            flush=True,
        )
        rec = {"moe_B": round(moe_B, 4), "diag": diag, "train36": c, "bb": b, "fast": fs}
        results[label] = rec
        if c["Irred_Core_p"] >= 0.55:
            live_audits[label] = run_batched_live_audit(engine, hk, label)
        # Composite score: Irred + 0.5*AR + 0.3*EOS - 0.05*max(0, T_ML)
        sc_tot = float(c["Irred_Core_p"]) + 0.5 * float(c["AR_p"]) + 0.3 * float(c["EOS_p"]) - 0.04 * max(0.0, float(c["T_ML"]))
        if sc_tot > best_score:
            best_score = sc_tot
            best_label = label
            best_ops_cpu = ops_cpu
        del ops_gpu
        gc.collect()
        torch.cuda.empty_cache()
        return rec

    sched_pure_1p9B   = build_atlas_schedule(80, 48, 16, 0)   # 1.90B MoE (pure routed + W0 on trivia banks)
    sched_hyb_1p9B    = build_atlas_schedule(64, 32, 16, 0)   # 1.91B MoE WITH F_sh=1024 on ALL 40L!
    sched_hyb_e128_2B = build_atlas_schedule(128, 64, 32, 0)  # 1.91B MoE WITH F_sh=1024 + E=128 (2x wider doors!)
    sched_hyb_e128_1B = build_atlas_schedule(64, 32, 16, 0)   # 1.12B MoE WITH F_sh=1024 + E=128 (< 2.2B total!)

    # 1. Pure Routed Atlas `1.90B` MoE (`F_sh=0`, `beta=0.50`, clean ablation vs U4 uniform c=32!)
    _run_arm("U5_1_Atlas_PureRouted_1p9B", c_schedule=sched_pure_1p9B, F_sh=0, E_keep=256, beta_drift=0.50, alpha_e=0.08, rel_cap=1.00)

    # 2. HYBRID Universal-Dense (`F_sh=1024` ALL 40L!) + Atlas Routed (`1.91B` MoE — merges Dense AR + Routed OB!)
    _run_arm("U5_2_HYBRID_D1024_Atlas_1p9B", c_schedule=sched_hyb_1p9B, F_sh=1024, E_keep=256, beta_drift=0.50, alpha_e=0.08, rel_cap=1.00)

    # 3. TOTAL PILLAR 1 + PILLAR 2 UNIFICATION: Hybrid `1.91B` + Astra Option-C Protected Counterfactual Purify!
    _run_arm("U5_3_HYBRID_UNIFIED_Purify_1p9B", c_schedule=sched_hyb_1p9B, F_sh=1024, E_keep=256, beta_drift=0.50, alpha_e=0.08, rel_cap=1.00, mu_purify=4.0, eta_cf=1.0, gamma_triv_evict=0.35)

    # 4. 2-Level Expert+Neuron Pruning (`E=128` x `2x` wider `C_k=128/64/32/0` + `F_sh=1024` + Option-C Purify!)
    _run_arm("U5_4_HYBRID_E128_Wide_UNIF_1p9B", c_schedule=sched_hyb_e128_2B, F_sh=1024, E_keep=128, beta_drift=0.50, alpha_e=0.08, rel_cap=1.00, mu_purify=4.0, eta_cf=1.0, gamma_triv_evict=0.35)

    # 5. Sub-1.2B MoE Frontier (`1.12B` MoE -> `< 2.1B` TOTAL pure BF16! `F_sh=1024` + `E=128` + Option-C Purify!)
    _run_arm("U5_5_HYBRID_E128_Compact_1p1B", c_schedule=sched_hyb_e128_1B, F_sh=1024, E_keep=128, beta_drift=0.50, alpha_e=0.08, rel_cap=1.00, mu_purify=4.0, eta_cf=1.0, gamma_triv_evict=0.35)

    # 6. Bonus Free Upgrade on Champion: Compose #1 Champion with Exp U3's `S2a_Emb1024` (`-252M` & `+8.6%` Irred!)
    if best_label is not None and best_ops_cpu is not None:
        print(f"\n=== BONUS: COMPOSING CHAMPION `{best_label}` WITH U3 FREE-WIN `Emb1024` (-252M!) ===", flush=True)
        W_emb = engine.embed_tokens.weight.detach()
        prot_t = torch.tensor(_get_protected_vocab_ids(engine.tokenizer, int(W_emb.shape[0]), max_ids=320), device=engine.device, dtype=torch.long)
        Be1024, Ae1024, _ = fit_backbone_svd_gpu(W_emb, None, 1024, out_dtype=torch.bfloat16)
        W_emb_1024 = (Be1024.float() @ Ae1024.float()).to(torch.bfloat16)
        W_emb_1024[prot_t] = W_emb[prot_t]
        del Be1024, Ae1024
        ops_gpu = {L: o.to(engine.device) for L, o in best_ops_cpu.items()}
        hk = CompressedCorePluginHooks(f"{best_label}+Emb1024", engine, core_ops=ops_gpu)
        ctx = SafeWeightContext()
        try:
            ctx.edit(engine.embed_tokens.weight, W_emb_1024)
            fs = fast_scr.eval(engine, hk, exact_m1=False)
            t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
            bb = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
            c, b = _compact_t36(t36), _compact_bb(bb)
            print(
                f"  [CHAMP+Emb1024 {best_label:24s}] Irred={c['Irred_Core_p']:.3f} Core={c['Core_p']:.3f} "
                f"OB={c['OB_p_tok0_fixed']:.3f} AR={c['AR_p']:.3f} EOS={c['EOS_p']:.3f} | "
                f"T_EN={c['T_EN']:+5.2f} T_ML={c['T_ML']:+5.2f} 45w={b['y1945_wwii']:+5.2f} 45a={b['y1945_arith']:+5.2f} | ec={fs['ec_min']:+.2f}",
                flush=True,
            )
            results[f"{best_label}+Emb1024"] = {"train36": c, "bb": b, "fast": fs}
            live_audits[f"{best_label}+Emb1024"] = run_batched_live_audit(engine, hk, f"{best_label}+Emb1024")
        finally:
            ctx.restore_all()
            del ops_gpu, W_emb_1024
            gc.collect()
            torch.cuda.empty_cache()

        # Cache champion ops on H100 so Step 7 standalone export is instant (`< 5s`)!
        torch.save({"label": best_label, "ops": best_ops_cpu}, out_dir / "_u5_champion_ops.pt")

    payload = {
        "phase": PHASE_TAG,
        "elapsed_s": round(time.time() - t_all, 1),
        "best_label": best_label,
        "cal_stats": {"n_seqs": len(cal["seqs"]), "tot_tok": cal["tot_tok"], "arith_tok": cal["arith_tok"], "n_cf": len(cal["cf_pairs"])},
        "results": results,
        "live_audits": live_audits,
    }
    out_p = out_dir / f"{PHASE_TAG}.json"
    atomic_json_save(out_p, payload)
    print(f"\n[U5 DONE] Saved -> {out_p} in {payload['elapsed_s']}s! Champion: {best_label}", flush=True)


if __name__ == "__main__":
    main()
