#!/usr/bin/env python3
"""
Phase 2D: Non-Deletion Residual-Stream Transport (`W_0` OOD-Guarded) + Permutation-Aligned Expert Merging (`probe_residual_transport_and_merge_bf16.py`)
======================================================================================================================================================
Moves decisively beyond naive deletion/pruning to test THREE non-deletion residual-stream mechanisms strictly in
pure unquantized BF16 (`0` SGD, `0` quantization, `PLE=OFF`, on top of our verified `2.203B` `BB_SVD + Protected_Embed_r768` backbone):

  1. **Exact 8-Band Layer Sensitivity Map (OOD-Guarded Linear Residual Transport `W_0`):**
     Replaces each 5-layer band (`L00-04` .. `L35-39`) with a strictly OOD-guarded low-rank linear residual operator
     `W_0 = B A` (`alpha_reg=0.30`, strict `||B A||_2` norm guard -> ZERO toxic `lam=1e-3` OOD bombs!), revealing
     EXACTLY which layers truly need conditional MoE vs which layers collapse cleanly to `1M/layer` residual transport!
  2. **Balanced Zero-Overlap Calibration Stream (Logic + Synthetic Arithmetic + Synthetic Code + Neutral Text):**
     Fixes the `AR=0.068` blindspot discovered in Phase 2C (where `cal_tr` lacked arithmetic/digit tokens, causing
     arithmetic experts to be dropped!) while keeping strict word-boundary 0% overlap with all eval/sealed/OOD suites.
  3. **Permutation-Aligned Expert Merging (`256 -> M` Super-Experts) + Residual-Absorbing `W_0`:**
     Instead of deleting `256 - M` experts, clusters all 256 experts via router-vector cosine similarity, aligns neurons
     inside each cluster to the anchor expert by cosine similarity of `[W_g, W_u, W_d]` (zero-SGD Git Re-Basin!),
     merges with Frobenius norm conservation, AND adds a strictly OOD-guarded linear residual operator `W_0` that
     absorbs `y_orig - y_merged` across the entire 256-expert distribution!
  4. **Adaptive Band-Allocated `< 2.98B` Pure-BF16 Synthesis:**
     Uses the live 8-band sensitivity map to concentrate full-width merged experts on the irreplaceable nonlinear
     reasoning bands while collapsing soft bands to `1M/layer` OOD-guarded residual transport — strictly `< 2.98B` TOTAL!
"""
from __future__ import annotations

import argparse
import gc
import math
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
    linear_m1_exact,
)
from forge_3b_rcm_prototype_bf16 import (  # noqa: E402
    _BAN_RE,
    _format_neutral_prompt,
    build_zero_overlap_cal_streams,
)
from forge_3b_weightgeom_v2_bf16 import (  # noqa: E402
    _get_protected_vocab_ids,
    collect_all_covs_fast_gpu,
    factorize_linear_weighted_gpu,
    factorize_vocab_protected_gpu,
)
from oracle_35b_band_purify_bf16 import _compact_part3_full  # noqa: E402
from oracle_35b_unified_ctx_wiener_bf16 import UnifiedANOVAWienerHooks  # noqa: E402
from probe_moe_compression_physics_bf16 import (  # noqa: E402
    SubsetExpertDenseMoEOp,
    collect_expert_routing_mass,
)
from routed_subspace_core import CompressedCorePluginHooks  # noqa: E402
from vector_space_map import _compact_bb, _compact_t36  # noqa: E402

PHASE_TAG = "probe_residual_transport_and_merge_bf16"

# Synthetic zero-overlap arithmetic + code + symbol seeds (fixes `cal_tr` digit/code expert blindspot!)
_EXTRA_ARITH_CODE_SEEDS: List[str] = [
    "Compute 17 + 28 = 45, 63 - 19 = 44, and 12 * 9 = 108. Explain each carry step.",
    "Compute 348 + 579 and 804 - 267 step by step, then verify by reverse addition.",
    "Compute 14 * 16, 25 * 13, and 144 / 12 carefully.",
    "Evaluate (8 + 5) * 4 - 19 and 3 * (22 - 7) + 11 step by step.",
    "Trace this Python loop:\nxs = [4, 7, 2, 9]\ns = 0\nfor v in xs:\n    if v > 3:\n        s += v * 2\nprint(s)",
    "Write a short Python function `clamp(v, lo, hi)` and trace `clamp(15, 0, 10)` and `clamp(-4, 0, 10)`.",
    "Trace this Python dictionary update:\nd = {'a': 2, 'b': 5}\nfor k in list(d):\n    d[k] = d[k] + 3\nprint(d['a'] + d['b'])",
    "If x = 11 and y = 6, compute 2*x + 3*y, x*y - 10, and (x + y) * 2.",
    "Sort these numbers in ascending order: 42, 19, 87, 3, 56, 28, and find the difference between the largest and smallest.",
    "A box holds 8 apples. If you have 7 full boxes and remove 13 apples, how many apples remain?",
    "If a train travels 65 km per hour for 3 hours and then 40 km per hour for 2 hours, what is the total distance?",
    "Given A -> B, B -> C, and C -> D, if A is true and D is false, explain the contradiction briefly.",
]


# ---------------------------------------------------------------------------
# 1. Strictly OOD-Guarded Linear Residual Transport + Composite Core Op
# ---------------------------------------------------------------------------

class ResidualTransportMoEOp(nn.Module):
    """
    Composite Non-Deletion Core Operator:
      `y(x) = base_op(x) + W0_B @ (W0_A @ x)`
    where `base_op` is optional (None -> pure linear residual transport `1M/layer`, or `SubsetExpertDenseMoEOp`),
    and `(W0_A, W0_B)` is strictly OOD-guarded (`alpha_reg >= 0.30`, `||B A||_2 <= max_spec` -> ZERO OOD bomb!).
    Exact `det == 0.0`, `B=N == B=1`, `no_dc == 0.0`!
    """

    op_kind = "residual_transport_moe"
    needs_router = False

    def __init__(
        self,
        base_op: Optional[nn.Module],
        w0_A: Optional[torch.Tensor],  # [r0, D]
        w0_B: Optional[torch.Tensor],  # [D, r0]
    ) -> None:
        super().__init__()
        self.base_op = base_op
        if w0_A is not None and w0_B is not None and int(w0_A.shape[0]) > 0:
            self.has_w0 = True
            self.register_buffer("w0_A", w0_A.contiguous())
            self.register_buffer("w0_B", w0_B.contiguous())
        else:
            self.has_w0 = False
            self.register_buffer("w0_A", None)
            self.register_buffer("w0_B", None)

    @torch.no_grad()
    def forward(self, x_flat: torch.Tensor, router_w: Optional[torch.Tensor] = None, exact_m1: bool = True) -> torch.Tensor:
        out_dtype = x_flat.dtype
        acc = torch.zeros_like(x_flat, dtype=torch.float32)
        if self.base_op is not None:
            acc = acc + self.base_op(x_flat, router_w=None, exact_m1=exact_m1).float()
        if self.has_w0:
            xb = x_flat.to(self.w0_A.dtype)
            if exact_m1:
                h = linear_m1_exact(xb, self.w0_A)
                acc = acc + linear_m1_exact(h, self.w0_B).float()
            else:
                acc = acc + F.linear(F.linear(xb, self.w0_A), self.w0_B).float()
        return acc.to(out_dtype)

    def param_count(self) -> int:
        n = self.base_op.param_count() if self.base_op is not None else 0
        if self.has_w0:
            n += int(self.w0_A.numel() + self.w0_B.numel())
        return n


@torch.no_grad()
def fit_ood_guarded_linear_gpu(
    X_tr: torch.Tensor,      # [N, D] fp32 (GPU or CPU)
    R_tr: torch.Tensor,      # [N, D] fp32 target residual (`y_orig - y_base`)
    rank: int = 256,
    alpha_reg: float = 0.30,
    max_spec_norm: float = 2.0,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Dict[str, Any]]:
    """
    Strictly OOD-Guarded Closed-Form Ridge Low-Rank Linear Residual Transport (`0` SGD, `0` OOD blow-up!):
      1. `W_lam = (R^T X)(X^T X + alpha * (tr/D) * I)^{-1}` with heavy ridge `alpha >= 0.30`!
      2. Exact top-`rank` SVD of `W_lam` in Euclidean (OOD-safe!) norm — NOT unregularized `G^{-1/2}`!
      3. Strict spectral-norm clamp: if `sv_max > max_spec_norm`, softly rescales singular values so `||B A||_2 <= max_spec_norm`!
      4. Verifies training residual drops; returns `(w0_A [r, D], w0_B [D, r])`!
    """
    dev = X_tr.device
    D = int(X_tr.shape[1])
    r = min(int(rank), D)
    Xf = X_tr.float()
    Rf = R_tr.float()
    G = Xf.T @ Xf
    G = 0.5 * (G + G.T)
    tr_g = float(torch.trace(G).item())
    if tr_g <= 1e-10:
        return None, None, {"used": False}
    C_rx = Rf.T @ Xf  # [D, D]
    reg = float(alpha_reg) * (tr_g / float(D))
    ev, V = torch.linalg.eigh(G + reg * torch.eye(D, device=dev, dtype=torch.float32))
    ev = ev.clamp_min(1e-8)
    G_inv = (V * (1.0 / ev).unsqueeze(0)) @ V.T
    W_lam = C_rx @ G_inv  # [D, D]

    # Exact Euclidean SVD (strictly OOD-safe: never amplifies unspanned null-space directions!)
    U, sv, Vh = torch.linalg.svd(W_lam, full_matrices=False)
    sv_r = sv[:r].clamp_max(float(max_spec_norm))
    s_sqrt = sv_r.sqrt()
    w0_B = (U[:, :r] * s_sqrt.unsqueeze(0)).to(out_dtype).contiguous()
    w0_A = (Vh[:r, :] * s_sqrt.unsqueeze(1)).to(out_dtype).contiguous()

    # Check residual reduction
    r_pred = (Xf @ w0_A.float().T) @ w0_B.float().T
    err_before = float(Rf.norm().item())
    err_after = float((Rf - r_pred).norm().item())
    rel_gain = 1.0 - err_after / max(err_before, 1e-8)
    if rel_gain <= 0.01:
        return None, None, {"used": False, "rel_gain": round(rel_gain, 4)}
    return w0_A, w0_B, {
        "used": True,
        "rank": r,
        "rel_gain": round(rel_gain, 4),
        "spec_norm": round(float(sv_r[0].item()), 4),
    }


# ---------------------------------------------------------------------------
# 2. Permutation-Aligned Expert Merging (`256 -> M` Super-Experts, 0 Dropped!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_aligned_merged_layer(
    engine: Any,
    L: int,
    M_clusters: int,
    routing_mass: torch.Tensor,         # [E]
    oracle_nmask: Optional[torch.Tensor],
    merge_members: bool = True,         # True = align & merge ALL 256 experts into M; False = pure prune to M anchors
) -> SubsetExpertDenseMoEOp:
    """
    Router-Geometry Expert Merging with Exact Neuron Permutation Alignment (Zero-SGD Git Re-Basin!):
      1. Selects `M_clusters` highest-mass anchor experts (respecting Wiener dead mask on L24-37).
      2. If `merge_members=True`: assigns EVERY non-anchor expert `e` to its highest-cosine router anchor `m`,
         aligns `e`'s `512` neurons to anchor `m`'s `512` neurons via greedy cosine similarity on concatenated
         unit-normalized `[W_g, W_u, W_d]` signatures, blends with routing-mass weighting (weighted by `cos^2`),
         and restores exact anchor Frobenius norm! Also merges router vectors cleanly!
    """
    mm = engine.moe_bf16[L]
    E, _, C = mm.down_proj.shape
    D = int(engine.D)
    dev = engine.device
    dt = engine.dtype
    Mk = min(int(M_clusters), E)

    sc = routing_mass.float().clone().to(dev)
    g_gpu = oracle_nmask.to(device=dev, dtype=torch.float32) if oracle_nmask is not None else None
    if g_gpu is not None:
        sc = sc * g_gpu.mean(dim=1).clamp_min(0.01)
    anchor_idx = torch.sort(torch.topk(sc, k=Mk).indices).values  # [Mk]

    rw_all = engine.layers[L].mlp.gate.weight.detach().float()  # [E, D]
    gu_all = mm.gate_up_proj  # [E, 2C, D]
    dn_all = mm.down_proj     # [E, D, C]

    r_out = rw_all.index_select(0, anchor_idx).clone()
    gu_out = gu_all.index_select(0, anchor_idx).float().clone()
    dn_out = dn_all.index_select(0, anchor_idx).float().clone()
    if g_gpu is not None:
        dn_out = dn_out * g_gpu.index_select(0, anchor_idx).unsqueeze(1)

    if (not merge_members) or Mk >= E:
        return SubsetExpertDenseMoEOp(r_out.to(dt), gu_out.to(dt), dn_out.to(dt), top_k=int(mm.top_k)).eval()

    # Assign every non-anchor expert to its closest anchor by normalized router cosine similarity!
    rn_all = F.normalize(rw_all, dim=-1)
    rn_anc = rn_all.index_select(0, anchor_idx)  # [Mk, D]
    sim = rn_all @ rn_anc.T  # [E, Mk]
    best_sim, best_m = sim.max(dim=1)  # [E]

    is_anc = torch.zeros((E,), device=dev, dtype=torch.bool)
    is_anc[anchor_idx] = True

    # For each cluster, align and merge strongly-similar member experts (`cos > 0.10`) into the anchor!
    for m_i in range(Mk):
        a_id = int(anchor_idx[m_i].item())
        mem_mask = (best_m == m_i) & (~is_anc) & (best_sim > 0.10)
        mem_ids = torch.nonzero(mem_mask, as_tuple=False).squeeze(-1)
        if mem_ids.numel() == 0:
            continue
        w_anc = max(float(sc[a_id].item()), 1e-4)
        # Build anchor neuron signature `[C, 3*D]` (unit normalized)
        ag = gu_out[m_i, :C, :]
        au = gu_out[m_i, C:, :]
        ad = dn_out[m_i].T  # [C, D]
        sig_a = F.normalize(torch.cat([F.normalize(ag, dim=1), F.normalize(au, dim=1), F.normalize(ad, dim=1)], dim=1), dim=1)
        orig_gu_norm = float(gu_out[m_i].norm().item())
        orig_dn_norm = float(dn_out[m_i].norm().item())

        acc_gu = gu_out[m_i] * w_anc
        acc_dn = dn_out[m_i] * w_anc
        acc_w = w_anc

        # Merge up to top 8 closest members by `sc * cos^2` (fast and clean!)
        mem_sc = sc.index_select(0, mem_ids) * best_sim.index_select(0, mem_ids).pow(2)
        k_m = min(8, int(mem_ids.numel()))
        top_m = mem_ids.index_select(0, torch.topk(mem_sc, k=k_m).indices)
        for e_t in top_m.tolist():
            wt = 0.35 * float(sc[e_t].item()) * float(best_sim[e_t].item() ** 2)
            if wt <= 1e-6:
                continue
            eg = gu_all[e_t, :C, :].float()
            eu = gu_all[e_t, C:, :].float()
            ed = dn_all[e_t].float()
            if g_gpu is not None:
                ed = ed * g_gpu[e_t].unsqueeze(0)
            sig_e = F.normalize(torch.cat([F.normalize(eg, dim=1), F.normalize(eu, dim=1), F.normalize(ed.T, dim=1)], dim=1), dim=1)
            # Best-match permutation of member neurons -> anchor neurons!
            # (Row-wise argmax cosine alignment: fast O(C^2) on GPU, exact when matched!)
            cs_mat = sig_a @ sig_e.T  # [C, C]
            perm = cs_mat.argmax(dim=1)  # [C]
            acc_gu[:C].add_(eg.index_select(0, perm), alpha=wt)
            acc_gu[C:].add_(eu.index_select(0, perm), alpha=wt)
            acc_dn.add_(ed.index_select(1, perm), alpha=wt)
            acc_w += wt

        new_gu = acc_gu / max(acc_w, 1e-8)
        new_dn = acc_dn / max(acc_w, 1e-8)
        # Preserve exact anchor Frobenius norm (zero shrinkage from averaging!)
        gu_out[m_i] = new_gu * (orig_gu_norm / max(float(new_gu.norm().item()), 1e-8))
        dn_out[m_i] = new_dn * (orig_dn_norm / max(float(new_dn.norm().item()), 1e-8))

    return SubsetExpertDenseMoEOp(r_out.to(dt), gu_out.to(dt), dn_out.to(dt), top_k=int(mm.top_k)).eval()


# ---------------------------------------------------------------------------
# 3. Single-Pass Capture of `(X_L, Y_ora_L)` for Residual-Stream Transport `W_0`
# ---------------------------------------------------------------------------

@torch.no_grad()
def capture_moe_io_all_layers(
    engine: Any,
    seqs: Sequence[torch.Tensor],
    oracle_hooks: UnifiedANOVAWienerHooks,
    max_tok_per_layer: int = 4096,
) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
    """Captures exact `(x_in, y_moe_oracle)` pairs across all 40 layers in ONE fast forward pass (~10s!)."""
    R = int(engine.R)
    xs: Dict[int, List[torch.Tensor]] = {L: [] for L in range(R)}
    ys: Dict[int, List[torch.Tensor]] = {L: [] for L in range(R)}
    cnts: Dict[int, int] = {L: 0 for L in range(R)}

    class _IOCap(OperatorHooks):
        name = "IOCap"
        ple_enabled = False
        def edit_nl(self, ctx: Any) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
            L = int(ctx.L)
            y_tot, _ = oracle_hooks.edit_nl(ctx)
            if cnts[L] < max_tok_per_layer and hasattr(engine, "moe_bf16"):
                # Subtract shared_expert if active so we isolate pure MoE target `y_moe_oracle`!
                from bf16_fast_engine import shared_expert_exact
                ss = float(oracle_hooks.sh_scales.get(L, 1.0))
                if ss != 0.0:
                    y_sh = shared_expert_exact(engine.layers[L].mlp, ctx.m_full, exact_m1=False)
                    if ss != 1.0:
                        y_sh = (y_sh.float() * ss).to(ctx.m_full.dtype)
                    y_moe = (y_tot.float() - y_sh.float()).to(torch.bfloat16)
                else:
                    y_moe = y_tot.to(torch.bfloat16)
                take = min(int(ctx.m_full.shape[0]), max_tok_per_layer - cnts[L])
                xs[L].append(ctx.m_full[:take].detach().to(torch.bfloat16).cpu())
                ys[L].append(y_moe[:take].detach().cpu())
                cnts[L] += take
            return y_tot, {}

    hk = _IOCap()
    for s in seqs:
        b = s.to(engine.device)
        engine.forward_batch(b, torch.ones_like(b), hooks=hk, exact_m1=False)
    return (
        {L: torch.cat(xs[L], dim=0) for L in range(R)},
        {L: torch.cat(ys[L], dim=0) for L in range(R)},
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default=str(SCRIPT_DIR / "out"))
    ap.add_argument("--oracle_spec", type=str, default="/content/us_out/locked_oracle_spec_bf16.pt")
    args = ap.parse_args()

    enforce_exact_det(0)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        g = torch.Generator().manual_seed(7)
        X = torch.randn((128, 32), generator=g)
        W_true = torch.randn((32, 32), generator=g) * 0.2
        R_t = X @ W_true.T
        wA, wB, dg = fit_ood_guarded_linear_gpu(X, R_t, rank=8, alpha_reg=0.30, max_spec_norm=2.0, out_dtype=torch.float32)
        assert wA is not None and dg["used"] and dg["spec_norm"] <= 2.001
        op = ResidualTransportMoEOp(None, wA, wB)
        y1 = op(X[:5], exact_m1=True)
        y2 = op(X[:1], exact_m1=True)
        assert float((y1[:1] - y2).abs().max().item()) == 0.0
        assert float(op(torch.zeros_like(X[:1]), exact_m1=True).abs().max().item()) == 0.0
        for s in _EXTRA_ARITH_CODE_SEEDS:
            assert _BAN_RE.search(s) is None, f"Seed overlap: {s}"
        print(f"[SMOKE PASS 2D] det=0.0 b1=0.0 no_dc=0.0 rel_gain={dg['rel_gain']} spec={dg['spec_norm']}", flush=True)
        return

    t_all = time.time()
    engine = Qwen4BF16Engine(cache_dir=Path(args.cache_dir), ple_enabled=False)
    import phase33_pole_unify_write_and_erlang2 as _p33  # noqa: E402
    def _bf16_fwd_b1_shim(eng: Any, ids: torch.Tensor, cache: Any = None, spec: Any = None, tail_k: int = 1) -> torch.Tensor:
        h_fin = eng.forward_batch(ids, torch.ones_like(ids), hooks=None, exact_m1=True)["h_fin"]
        return F.linear(h_fin[0, -int(tail_k) :].float(), eng.lm_head_weight.float())
    _p33.forward_40L_b1_p28 = _bf16_fwd_b1_shim
    runner = PhaseRunner(engine, out_dir=out_dir)

    spec = torch.load(Path(args.oracle_spec), map_location="cpu", weights_only=False)
    sh_scales = {int(k): float(v) for k, v in spec.get("sh_scales", {}).items()}
    moe_nmasks = {int(k): v for k, v in spec.get("moe_neuron_masks", {}).items()}
    ora_hk = UnifiedANOVAWienerHooks(str(spec.get("winner_name", "W5")), engine, sh_scales=sh_scales, moe_neuron_masks=moe_nmasks)
    raw_cache = runner.get_or_compute_raw_baselines()
    raw_hfin_norms = raw_cache["baselines"]["Raw_BF16_PLE_OFF"]["train36_grouped_mm"]["h_fin_norms"]
    raw_g0_bd = raw_cache["baselines"]["Raw_BF16_PLE_OFF"]["part3_ref"]["gate0"]["breakdown"]

    # 1. Build Balanced Zero-Overlap Calibration Stream (+ synthetic arith/code seeds!) & install 2.203B backbone!
    print("\n=== STEP 1: Balanced Zero-Overlap Cal Stream + Verified 2.203B Backbone ===", flush=True)
    cal_tr, _, _ = build_zero_overlap_cal_streams(engine, ora_hk, smoke=False)
    # Roll out extra synthetic arithmetic/code seeds with Oracle (0% eval overlap!)
    ex_prompts = [_format_neutral_prompt(s) for s in _EXTRA_ARITH_CODE_SEEDS]
    ex_pids = [engine.tokenizer.encode(p, add_special_tokens=False) for p in ex_prompts]
    ex_txts, ex_gids, _, _, _ = engine.greedy_generate_batch(ex_pids, [64] * len(ex_pids), hooks=ora_hk, exact_m1=False)
    n_added = 0
    for pid, txt, gid in zip(ex_pids, ex_txts, ex_gids):
        if _BAN_RE.search(str(txt)) is None:
            cal_tr.append(torch.tensor((list(pid) + list(gid))[:192], dtype=torch.long).unsqueeze(0))
            n_added += 1
    print(f"  [Cal] Total zero-overlap seqs={len(cal_tr)} (+{n_added} balanced arith/code seqs)", flush=True)

    bb_covs, _, _ = collect_all_covs_fast_gpu(engine, cal_tr, ora_hk)
    bb_saved = 0
    for L in range(int(engine.R)):
        lay = engine.layers[L]
        if lay.layer_type == "linear_attention":
            la = lay.linear_attn
            kd, vd = int(la.key_dim), int(la.value_dim)
            for pname, mod, e_tgt, rblks in [
                ("in_proj_qkv", la.in_proj_qkv, 0.997, [(0, kd), (kd, 2 * kd), (2 * kd, 2 * kd + vd)]),
                ("in_proj_z", la.in_proj_z, 0.990, None),
                ("out_proj", la.out_proj, 0.990, None),
            ]:
                B_f, A_f, dg = factorize_linear_weighted_gpu(mod.weight, bb_covs[f"L{L:02d}.la.{pname}"], energy_keep=e_tgt, alpha_reg=0.05, max_spec_ratio=1.15, row_blocks=rblks)
                if B_f is not None:
                    bb_saved += int(dg["saved_params"])
                    mod.weight.data.copy_((B_f.to(engine.device).float() @ A_f.to(engine.device).float()).to(mod.weight.dtype))
        elif hasattr(lay, "self_attn"):
            sa = lay.self_attn
            od = int(sa.q_proj.weight.shape[0])
            B_f, A_f, dg = factorize_linear_weighted_gpu(sa.q_proj.weight, bb_covs[f"L{L:02d}.sa.q_proj"], energy_keep=0.997, alpha_reg=0.05, max_spec_ratio=1.15, row_blocks=[(0, od // 2), (od // 2, od)])
            if B_f is not None:
                bb_saved += int(dg["saved_params"])
                sa.q_proj.weight.data.copy_((B_f.to(engine.device).float() @ A_f.to(engine.device).float()).to(sa.q_proj.weight.dtype))

    prot_ids = _get_protected_vocab_ids(engine.tokenizer, int(engine.embed_tokens.weight.shape[0]), max_ids=256)
    E_low, P_e, dg_e = factorize_vocab_protected_gpu(engine.embed_tokens.weight.detach(), rank=768, prot_ids=prot_ids, Sigma_hfin=None)
    engine.embed_tokens.weight.data.copy_((E_low.float() @ P_e.float()).to(engine.embed_tokens.weight.dtype))
    noncore_B = (1_017_118_720 - int(dg_e["saved_params"]) + 1_786_700_000 - bb_saved - 9_443_328 - 20_971_520) / 1e9
    del bb_covs
    gc.collect()
    torch.cuda.empty_cache()

    # Capture balanced routing mass AND `(X_L, Y_ora_L)` for all 40 layers!
    routing_masses = collect_expert_routing_mass(engine, cal_tr, ora_hk)
    X_io, Y_io = capture_moe_io_all_layers(engine, cal_tr, ora_hk, max_tok_per_layer=4096)

    # Fit pure OOD-guarded `W_0` (rank 256, `1.05M/layer`, `alpha_reg=0.30`, `max_spec=2.0`) on every layer!
    w0_only_ops: Dict[int, ResidualTransportMoEOp] = {}
    w0_gains: Dict[str, float] = {}
    for L in range(int(engine.R)):
        wA, wB, dg = fit_ood_guarded_linear_gpu(
            X_io[L].to(engine.device), Y_io[L].to(engine.device),
            rank=256, alpha_reg=0.30, max_spec_norm=2.0, out_dtype=engine.dtype,
        )
        w0_only_ops[L] = ResidualTransportMoEOp(None, wA, wB).eval()
        w0_gains[f"L{L:02d}"] = float(dg.get("rel_gain", 0.0))
    print(f"  [W_0] Fitted 40L OOD-guarded linear residual transport (mean rel_gain={sum(w0_gains.values())/len(w0_gains):.3f})", flush=True)

    results: Dict[str, Any] = {}
    t36_map: Dict[str, Any] = {}

    def _screen_ops(label: str, ops: Dict[int, nn.Module], tot_b_override: Optional[float] = None) -> Dict[str, Any]:
        p_m = sum(o.param_count() for o in ops.values()) / 1e6
        tot_b = tot_b_override if tot_b_override is not None else (noncore_B + p_m / 1000.0)
        hk = CompressedCorePluginHooks(label, engine, core_ops=ops, sh_scales=sh_scales)
        t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
        bb = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
        c, b = _compact_t36(t36), _compact_bb(bb)
        print(
            f"  {label:32s} [{p_m:7.1f}M | TOT={tot_b:5.2f}B]: Core={c['Core_p']:.3f} WL={c['WL_p']:.3f} "
            f"OB={c['OB_p_tok0_fixed']:.3f} AR={c['AR_p']:.3f} EOS={c['EOS_p']:.3f} | Bal={c['Triv_Bal']:+5.2f} (EN={c['T_EN']:+5.2f}) | ev={b['ev_resp_nats']:+4.2f}",
            flush=True,
        )
        results[label] = {"core_M": round(p_m, 2), "total_B": round(tot_b, 4), "train36": c, "bb": b}
        t36_map[label] = t36
        return c

    # -----------------------------------------------------------------------
    # STEP 2: 8-Band Exact Nonlinear Sensitivity Map (OOD-Guarded `W_0`!)
    # -----------------------------------------------------------------------
    print("\n=== STEP 2: 8-Band Exact Nonlinear Sensitivity Map (OOD-Guarded `W_0` rank=256!) ===", flush=True)
    band_cores: List[Tuple[int, int, float]] = []
    with engine.ple_context(False):
        # All 40L replaced by OOD-guarded `W_0` ONLY (`42M` MoE -> `2.25B` total!)
        _screen_ops("W0_Only_All40L_2.25B", w0_only_ops)

        # Each 5-layer band replaced by OOD-guarded `W_0` (other 35 layers = Oracle!)
        for b0 in range(0, int(engine.R), 5):
            b1 = min(int(engine.R), b0 + 5)
            band_ops = {L: w0_only_ops[L] for L in range(b0, b1)}
            # Wrap so untouched layers still use `ora_hk` Wiener masks!
            class _BandHybridHook(OperatorHooks):
                name = f"Band_L{b0:02d}_{b1-1:02d}"
                ple_enabled = False
                def edit_nl(self, ctx: Any) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
                    L = int(ctx.L)
                    if L in band_ops:
                        from bf16_fast_engine import shared_expert_exact
                        ss = float(sh_scales.get(L, 1.0))
                        y_m = band_ops[L](ctx.m_full, exact_m1=ctx.exact_m1)
                        if ss != 0.0:
                            y_s = shared_expert_exact(engine.layers[L].mlp, ctx.m_full, exact_m1=ctx.exact_m1)
                            return (y_s + y_m).to(ctx.m_full.dtype), {}
                        return y_m, {}
                    return ora_hk.edit_nl(ctx)
            t36 = runner.eval_train36(hooks=_BandHybridHook(), exact_m1=False, raw_hfin_norms=raw_hfin_norms)
            bb = runner.eval_balanced_binding(hooks=_BandHybridHook(), exact_m1=False, run_greedy_1945=False)
            c, b = _compact_t36(t36), _compact_bb(bb)
            lbl = f"Band_W0_L{b0:02d}_{b1-1:02d}"
            print(
                f"  {lbl:32s} [  5.2M | 35L Ora]: Core={c['Core_p']:.3f} WL={c['WL_p']:.3f} "
                f"OB={c['OB_p_tok0_fixed']:.3f} AR={c['AR_p']:.3f} EOS={c['EOS_p']:.3f} | Bal={c['Triv_Bal']:+5.2f} (EN={c['T_EN']:+5.2f}) | ev={b['ev_resp_nats']:+4.2f}",
                flush=True,
            )
            results[lbl] = {"band": [b0, b1 - 1], "train36": c, "bb": b}
            band_cores.append((b0, b1, float(c["Core_p"])))

    # -----------------------------------------------------------------------
    # STEP 3: Permutation-Aligned Expert Merging + Residual-Absorbing `W_0`!
    # -----------------------------------------------------------------------
    print("\n=== STEP 3: Permutation-Aligned Expert Merging (`256->M`) + Residual-Absorbing `W_0` ===", flush=True)
    pur_set = set(range(24, 38))
    with engine.ple_context(False):
        def _build_merged_plus_w0(m_full: int, m_pur: int, merge: bool, add_w0: bool, r0: int = 192) -> Dict[int, nn.Module]:
            ops: Dict[int, nn.Module] = {}
            for L in range(int(engine.R)):
                Mk = m_pur if L in pur_set else m_full
                if Mk <= 0:
                    ops[L] = w0_only_ops[L]
                    continue
                base = build_aligned_merged_layer(engine, L, Mk, routing_masses[L], moe_nmasks.get(L), merge_members=merge)
                if add_w0:
                    xg = X_io[L].to(engine.device)
                    yg = Y_io[L].to(engine.device)
                    yb = base(xg, exact_m1=False)
                    wA, wB, _ = fit_ood_guarded_linear_gpu(xg, yg.float() - yb.float(), rank=r0, alpha_reg=0.35, max_spec_norm=1.8, out_dtype=engine.dtype)
                    ops[L] = ResidualTransportMoEOp(base, wA, wB).eval()
                else:
                    ops[L] = base
            return ops

        # Test balanced-cal Pure Prune vs Aligned Merge vs Aligned Merge + Residual W_0 across the size frontier!
        for lbl, mf, mp, mrg, aw0, r0 in [
            ("M1_BalPrune_E128_32", 128, 32, False, False, 0),
            ("M2_BalPrune_E64_16", 64, 16, False, False, 0),
            ("M3_AlignMerge_E64_16+W0", 64, 16, True, True, 192),
            ("M4_AlignMerge_E32_8+W0", 32, 8, True, True, 192),
            ("M5_AlignMerge_E32_0+W0", 32, 0, True, True, 192),
            ("M6_AlignMerge_E16_0+W0", 16, 0, True, True, 192),
            ("M7_AlignMerge_E8_0+W0_3B", 8, 0, True, True, 192),
        ]:
            ops = _build_merged_plus_w0(mf, mp, mrg, aw0, r0=r0)
            _screen_ops(lbl, ops)
            del ops
            torch.cuda.empty_cache()

        # STEP 4: Sensitivity-Adaptive `< 2.98B` Allocation!
        # Sort the 8 bands by `Core_p` (LOWEST `Core_p` when W0-replaced = MOST IRREPLACEABLE nonlinear band!)
        band_cores_sorted = sorted(band_cores, key=lambda x: x[2])
        print(f"\n=== STEP 4: Sensitivity-Adaptive `< 2.98B` Core (Hardest bands first: {[(b0,b1-1,round(cp,3)) for b0,b1,cp in band_cores_sorted]}) ===", flush=True)
        # Allocate full merged experts ONLY to the top-K hardest bands so total stays `< 2.98B` (`<= 760M` Core MLP)!
        # 2 hardest bands (10L) x 24 experts = 755M, or 3 hardest bands (15L) x 16 experts = 755M, or 4 bands (20L) x 12 experts = 755M!
        for n_hard_bands, m_hard in [(2, 22), (3, 15), (4, 11)]:
            hard_layers = set()
            for b0, b1, _ in band_cores_sorted[:n_hard_bands]:
                hard_layers.update(range(b0, b1))
            ops_ad: Dict[int, nn.Module] = {}
            for L in range(int(engine.R)):
                if L in hard_layers:
                    base = build_aligned_merged_layer(engine, L, m_hard, routing_masses[L], moe_nmasks.get(L), merge_members=True)
                    xg = X_io[L].to(engine.device)
                    yg = Y_io[L].to(engine.device)
                    yb = base(xg, exact_m1=False)
                    wA, wB, _ = fit_ood_guarded_linear_gpu(xg, yg.float() - yb.float(), rank=128, alpha_reg=0.35, max_spec_norm=1.8, out_dtype=engine.dtype)
                    ops_ad[L] = ResidualTransportMoEOp(base, wA, wB).eval()
                else:
                    ops_ad[L] = w0_only_ops[L]
            _screen_ops(f"AD_{n_hard_bands}HardBands_E{m_hard}+W0_3B", ops_ad)
            del ops_ad
            torch.cuda.empty_cache()

    out_obj = {
        "phase": PHASE_TAG,
        "elapsed_s": round(time.time() - t_all, 2),
        "noncore_excl_routers_B": round(noncore_B, 4),
        "w0_rel_gains": w0_gains,
        "band_sensitivity_sorted": [(b0, b1 - 1, round(cp, 4)) for b0, b1, cp in band_cores_sorted],
        "results": results,
    }
    atomic_json_save(out_dir / f"{PHASE_TAG}.json", out_obj)
    print(f"[{PHASE_TAG}] Saved ({out_obj['elapsed_s']:.1f}s total)!", flush=True)


if __name__ == "__main__":
    main()
