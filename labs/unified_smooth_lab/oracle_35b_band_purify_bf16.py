#!/usr/bin/env python3
"""
Pure-BF16 35B Caveman-Genius Oracle Test & Compression Audit (`oracle_35b_band_purify_bf16.py`)
==============================================================================================
Pure unquantized BF16 (`PLE=OFF` primary, `TF32=False`, `det==0.0`, `0` SGD, `0` edits to
`bf16_fast_engine.py`, Room 4 strictly sealed, 0% overlap with held-out eval suites).

Directly tests the 3 concrete fixes uncovered by `peak_restore_deconfound_bf16.json` to build
a clean, fluent, zero-trivia 35B pure-BF16 Reasoning Core Oracle and audit its real compression
headroom across all 40 layers:
  - Group A — Exact Band Isolation (leaving `L00–03`, `L08–19`, and `L36–39` `EOS` alive while
      zeroing/damping the mapped trivia bands `L28–35`, `L24–35`, `L20–35`, and `L04–07`).
  - Group B — Static Pure-Weight Subspace Shields (`0` words, `0` forward passes, `0` SGD):
      * `Q_ctrl_math` (`<=48` dims from `W_lm` rows of EOS, punctuation, digits `0–9`, ops)
      * `Q_struct112` (`Q_ctrl_math` union top-64 SVD of lowest-norm `W_lm` rows)
      vs. matched rank-48 & rank-112 random orthogonal controls (`CTRL_B1_Random48`, `CTRL_B6_Random112`).
  - Group C — Pure Static `W_lm` Rare-Entity Neuron Pruning + Targeted `L28–35` Slow `DeltaNet`
      (leaving `L36–39` `DN_last` & `L32–35` `FullAttn` 100% untouched!) vs. exact-histogram
      inverted-norm control (`CTRL_C2_InvertedRare_L20_39`).
  - Part 2 — Full Uncoached Live Audit (`Gate-0`, `eval25`, `PAD2200`, `Tool7`, `Fict2`, `GLk64`,
      `Arith8`, ALL verbatim responses) on top winners + all 3 controls, plus `v17_strict` Live
      Greedy Socratic on the top 3 winners!
  - Part 3 — Exact Compression-Headroom Audit on the #1 Winning 35B Oracle (40L post-purification
      `y_moe` rank `r80`/`r90`/`pr`, surviving neuron sparsity, and exact parameter budget).
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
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
    DeltaNetContext,
    NLContext,
    OperatorHooks,
    PhaseRunner,
    Qwen4BF16Engine,
    ToyHCModel,
    atomic_json_save,
    enforce_exact_det,
    linear_m1_exact,
    shared_expert_exact,
)
from peak_restore_deconfound_bf16 import (  # noqa: E402
    ComponentRankProbeHooks,
    eval_split_nl,
)
from vector_space_map import _compact_bb, _compact_t36  # noqa: E402

PHASE_TAG = "oracle_35b_band_purify_bf16"


# ---------------------------------------------------------------------------
# 1. Pure Static Weight-Space Builders (`0` Forward Passes, `0` Words!)
# ---------------------------------------------------------------------------

def _orthonormalize_cols(mat: torch.Tensor, max_cols: int) -> torch.Tensor:
    """Returns deterministic fp32 orthonormal columns `[D, r]` (`r <= max_cols`)."""
    if mat.numel() == 0 or mat.shape[1] == 0:
        return torch.zeros((int(mat.shape[0]), 0), dtype=torch.float32)
    U, S, _ = torch.linalg.svd(mat.float().cpu(), full_matrices=False)
    keep = int((S > 1e-6 * float(S[0].item())).sum().item()) if S.numel() > 0 and float(S[0].item()) > 0.0 else 0
    r = min(int(max_cols), keep)
    return U[:, :r].contiguous()


@torch.no_grad()
def build_static_subspaces(engine: Any, seed: int = 42) -> Dict[str, Any]:
    """
    Builds zero-word, zero-text static subspaces strictly from `engine.lm_head_weight`:
      - `Q_ctrl48`: `[D, r_c]` (`r_c <= 48`) from EOS + control + ASCII punctuation + digits `0-9` + math/code ops.
      - `Q_ln64`: `[D, r_l]` (`r_l <= 64`) top SVD of lowest-norm `W_lm` rows (intrinsic structural/grammar vocab!).
      - `Q_struct112`: orthonormal union of `Q_ctrl48` and `Q_ln64`.
      - `Q_rand48`, `Q_rand112`: exact rank-matched random orthonormal controls (`seed`).
    """
    D = int(engine.D)
    V = int(engine.V)
    tok = engine.tokenizer
    w_lm_cpu = engine.lm_head_weight.detach().float().cpu()  # [V, D]
    lm_norms = w_lm_cpu.norm(dim=-1)  # [V]

    # 1. Static EOS + punctuation + digits + math/code operators (`0` words!)
    ctrl_ids_set = {int(engine.text_cfg.eos_token_id)}
    if getattr(tok, "eos_token_id", None) is not None:
        ctrl_ids_set.add(int(tok.eos_token_id))
    symbols = (
        "<|im_end|>", "<|endoftext|>", "<|im_start|>",
        "\n", "\n\n", " ", "    ",
        ".", ",", ":", ";", "?", "!", "(", ")", "[", "]", "{", "}", "`", "```", "**", "'", '"',
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
        "+", "-", "*", "/", "=", "==", "!=", "<", ">", "_", "$", "%",
    )
    for sym in symbols:
        try:
            tids = tok.encode(sym, add_special_tokens=False)
        except Exception:
            tids = []
        for tid in tids:
            if 0 <= int(tid) < V:
                ctrl_ids_set.add(int(tid))
    ctrl_ids = sorted(ctrl_ids_set)

    r_ctrl_cap = min(48, max(4, D // 4), len(ctrl_ids))
    w_c = w_lm_cpu[torch.tensor(ctrl_ids, dtype=torch.long)]
    w_c_u = w_c / w_c.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    Q_ctrl = _orthonormalize_cols(w_c_u.T, max_cols=r_ctrl_cap)

    # 2. Intrinsic lowest-norm W_lm structural/grammar subspace (`0` hand-picked tokens!)
    k_split = min(4096, max(8, V // 4))
    order_asc = torch.argsort(lm_norms, descending=False)
    w_ln = w_lm_cpu.index_select(0, order_asc[:k_split])
    w_ln_u = w_ln / w_ln.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    r_ln_cap = min(64, max(4, D // 4))
    # Compute top SVD via [D, D] Gram matrix for fast exact CPU/GPU SVD
    G_ln = (w_ln_u.T @ w_ln_u) / float(k_split)
    evals, evecs = torch.linalg.eigh(G_ln)
    Q_ln = evecs[:, -r_ln_cap:].flip(dims=[1]).contiguous()

    # 3. Orthonormal union Q_struct = span(Q_ctrl, Q_ln)
    r_struct_cap = int(Q_ctrl.shape[1]) + int(Q_ln.shape[1])
    # Orthogonalize Q_ln against Q_ctrl so Q_ctrl is preserved verbatim as the leading columns!
    Q_ln_perp = Q_ln - Q_ctrl @ (Q_ctrl.T @ Q_ln)
    Q_ln_orth = _orthonormalize_cols(Q_ln_perp, max_cols=r_ln_cap)
    Q_struct = torch.cat([Q_ctrl, Q_ln_orth], dim=1).contiguous()

    # 4. Exact rank-matched random orthonormal controls
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    Q_rand_ctrl, _ = torch.linalg.qr(torch.randn((D, int(Q_ctrl.shape[1])), generator=gen, dtype=torch.float32))
    Q_rand_struct, _ = torch.linalg.qr(torch.randn((D, int(Q_struct.shape[1])), generator=gen, dtype=torch.float32))

    # Orthogonality verification
    def _ortho_err(Q: torch.Tensor) -> float:
        if Q.shape[1] == 0:
            return 0.0
        eye = torch.eye(int(Q.shape[1]), dtype=torch.float32)
        return float((Q.T @ Q - eye).abs().max().item())

    return {
        "Q_ctrl": Q_ctrl,
        "Q_ln": Q_ln,
        "Q_struct": Q_struct,
        "Q_rand_ctrl": Q_rand_ctrl.contiguous(),
        "Q_rand_struct": Q_rand_struct.contiguous(),
        "n_ctrl_ids": len(ctrl_ids),
        "r_ctrl": int(Q_ctrl.shape[1]),
        "r_struct": int(Q_struct.shape[1]),
        "ortho_err": max(_ortho_err(Q_ctrl), _ortho_err(Q_struct), _ortho_err(Q_rand_ctrl), _ortho_err(Q_rand_struct)),
    }


@torch.no_grad()
def compute_targeted_dn_masks(engine: Any, lmin: int = 28, lmax: int = 35, tau_cut: float = 25.0, scale: float = 0.15) -> Dict[int, torch.Tensor]:
    """
    Pure static DeltaNet slow-head mask strictly on `L in [lmin..lmax]` (default `L28–35`),
    leaving `L36–39` `DN_last` (the shared readout bottleneck) and `L32–35` `FullAttn` 100% untouched!
    """
    R = int(engine.R)
    lo = lmin if R == 40 else max(0, min(R - 2, int(round(R * lmin / 40))))
    hi = lmax if R == 40 else min(R - 1, int(round(R * lmax / 40)))
    masks: Dict[int, torch.Tensor] = {}
    for L in range(lo, hi + 1):
        lay = engine.layers[L]
        if lay.layer_type != "linear_attention":
            continue
        la = lay.linear_attn
        decay_rate = la.A_log.detach().float().exp() * F.softplus(la.dt_bias.detach().float())
        tau = (math.log(2.0) / decay_rate.clamp_min(1e-6)).clamp_max(5000.0)
        m = torch.ones_like(tau, dtype=torch.float32)
        m[tau > float(tau_cut)] = float(scale)
        masks[L] = m.to(engine.device)
    return masks


@torch.no_grad()
def compute_static_wlm_neuron_masks(
    engine: Any,
    target_layers: Sequence[int],
    Q_ctrl: torch.Tensor,
    Q_struct: torch.Tensor,
) -> Dict[str, Any]:
    """
    Pure static weight-space rare-entity neuron scoring on `BF16MoEGPU.down_proj` (`0` forward passes, `0` words!):
      - For each neuron output column `d` (`[D]`):
        * `pnr`: norm of its top-aligned `W_lm` token divided by median `W_lm` norm (high-norm rare entity vs low-norm grammar!).
        * `ctrl_align`: `||Q_ctrl^T d_hat||_2` (exact EOS/digit/op alignment).
        * `struct_align`: `||Q_struct^T d_hat||_2` (exact EOS/digit/op + low-norm grammar alignment).
      - Produces three masks per layer `L` (`[E, C]` fp16 on real Qwen4, `[half]` fp32 on `ToyHCModel`):
        * `rare_soft[L]`: Stage 4a formula `1 - sigmoid((pnr - 0.98)/0.06) * (1 - p_ctrl)` (clamped `[0.0, 1.0]`).
        * `rare_sharp[L]`: sharper suppression `1 - sigmoid((pnr - 0.92)/0.05) * (1 - p_struct)` (protects `Q_struct`!).
        * `inverted_ctrl[L]`: EXACT-HISTOGRAM sanity control — assigns the exact same sorted scales of `rare_soft[L]`
            in reverse order (suppressing lowest-`pnr` structural neurons instead of highest-`pnr` rare-entity neurons!).
    """
    dev = engine.device
    D = int(engine.D)
    w_lm = engine.lm_head_weight.detach()  # [V, D]
    lm_norms = w_lm.float().norm(dim=-1)   # [V]
    med_norm = float(lm_norms.median().item())
    lm_norm_ratio = (lm_norms / max(med_norm, 1e-8)).to(dev)  # [V] fp32
    w_lm_u = (w_lm.float() / lm_norms.clamp_min(1e-8).unsqueeze(-1)).to(device=dev, dtype=engine.dtype)  # [V, D]

    Qc = Q_ctrl.to(device=dev, dtype=torch.float32)
    Qs = Q_struct.to(device=dev, dtype=torch.float32)

    rare_soft: Dict[int, torch.Tensor] = {}
    rare_sharp: Dict[int, torch.Tensor] = {}
    inv_ctrl: Dict[int, torch.Tensor] = {}
    layer_stats: Dict[str, Any] = {}

    is_real_moe = hasattr(engine, "moe_bf16")
    chunk_n = 4096

    for L in target_layers:
        if is_real_moe:
            dn = engine.moe_bf16[L].down_proj  # [E, D, C] bf16
            E, _, C = dn.shape
            d_cols = dn.permute(0, 2, 1).reshape(E * C, D)  # [N_neur, D]
        else:
            fc2 = engine.layers[L].dense_mlp.fc2.weight  # [D, H]
            half = int(fc2.shape[1]) // 2
            d_cols = fc2[:, half:].T.contiguous()  # [half, D]
            E, C = 1, int(d_cols.shape[0])

        N_neur = int(d_cols.shape[0])
        pnr = torch.empty(N_neur, device=dev, dtype=torch.float32)
        ca = torch.empty(N_neur, device=dev, dtype=torch.float32)
        sa = torch.empty(N_neur, device=dev, dtype=torch.float32)

        for i0 in range(0, N_neur, chunk_n):
            i1 = min(N_neur, i0 + chunk_n)
            dc_f = d_cols[i0:i1].float()
            dc_u_f = dc_f / dc_f.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            dc_u = dc_u_f.to(engine.dtype)
            sims = torch.matmul(dc_u, w_lm_u.T)  # [chunk, V]
            top_idx = sims.argmax(dim=-1)
            pnr[i0:i1] = lm_norm_ratio.index_select(0, top_idx)
            ca[i0:i1] = (dc_u_f @ Qc).norm(dim=-1) if Qc.shape[1] > 0 else 0.0
            sa[i0:i1] = (dc_u_f @ Qs).norm(dim=-1) if Qs.shape[1] > 0 else 0.0

        # Smooth protection of Q_ctrl / Q_struct neurons (identical to Stage 4a geometry!)
        ca_med, ca_std = ca.median(), ca.std().clamp_min(1e-4)
        p_ctrl = torch.sigmoid((ca - (ca_med + 1.5 * ca_std)) / (0.40 * ca_std))

        sa_med, sa_std = sa.median(), sa.std().clamp_min(1e-4)
        p_struct = torch.sigmoid((sa - (sa_med + 1.2 * sa_std)) / (0.40 * sa_std))

        p_hn_soft = torch.sigmoid((pnr - 0.98) / 0.06)
        m_soft = (1.0 - p_hn_soft * (1.0 - p_ctrl)).clamp(0.0, 1.0)

        p_hn_sharp = torch.sigmoid((pnr - 0.92) / 0.05)
        m_sharp = (1.0 - p_hn_sharp * (1.0 - p_struct)).clamp(0.0, 1.0)

        # Exact-histogram inverted control: same multiset of scales, assigned in reverse order of m_soft!
        order_asc = torch.argsort(m_soft, descending=False)
        m_soft_sorted_desc = m_soft.index_select(0, order_asc).flip(dims=[0])
        m_inv = torch.empty_like(m_soft)
        m_inv.index_copy_(0, order_asc, m_soft_sorted_desc)

        store_dtype = torch.float16 if is_real_moe else torch.float32
        if is_real_moe:
            rare_soft[L] = m_soft.view(E, C).to(store_dtype).contiguous()
            rare_sharp[L] = m_sharp.view(E, C).to(store_dtype).contiguous()
            inv_ctrl[L] = m_inv.view(E, C).to(store_dtype).contiguous()
        else:
            rare_soft[L] = m_soft.to(store_dtype).contiguous()
            rare_sharp[L] = m_sharp.to(store_dtype).contiguous()
            inv_ctrl[L] = m_inv.to(store_dtype).contiguous()

        layer_stats[f"L{L:02d}"] = {
            "pnr_med": round(float(pnr.median().item()), 3),
            "soft_mean": round(float(m_soft.mean().item()), 3),
            "soft_frac_lt10": round(float((m_soft < 0.10).float().mean().item()), 3),
            "soft_frac_lt25": round(float((m_soft < 0.25).float().mean().item()), 3),
            "sharp_mean": round(float(m_sharp.mean().item()), 3),
            "sharp_frac_lt10": round(float((m_sharp < 0.10).float().mean().item()), 3),
            "sharp_frac_lt25": round(float((m_sharp < 0.25).float().mean().item()), 3),
        }

    del w_lm_u
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "rare_soft": rare_soft,
        "rare_sharp": rare_sharp,
        "inverted_ctrl": inv_ctrl,
        "layer_stats": layer_stats,
    }


# ---------------------------------------------------------------------------
# 2. Exact Non-Mutating Masked Pure-BF16 MoE Evaluator + Unified Hook
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_masked_moe_bf16(
    moe_mod: Any,
    x_flat: torch.Tensor,         # [N, D]
    router_w: torch.Tensor,       # [E, D]
    neuron_mask: torch.Tensor,    # [E, C]
    exact_m1: bool = True,
    chunk_n: int = 8,
) -> torch.Tensor:
    """
    Bit-exact non-mutating neuron-masked forward mirroring `BF16MoEGPU.forward` 1:1.
    Guarantees `0.00e+00` max error against `moe_mod(x_flat, router_w, exact_m1)` when `neuron_mask == 1.0`.
    """
    N, D = int(x_flat.shape[0]), int(x_flat.shape[1])
    out_dtype = x_flat.dtype
    K = int(moe_mod.top_k)
    if N == 0:
        return torch.empty((0, D), device=x_flat.device, dtype=out_dtype)

    nm = neuron_mask.to(device=x_flat.device, dtype=out_dtype)

    if exact_m1:
        rl = linear_m1_exact(x_flat.float(), router_w.float())
    else:
        rl = F.linear(x_flat.float(), router_w.float())

    tv, ti = torch.topk(rl, k=K, dim=-1)
    tw = F.softmax(tv, dim=-1)

    if exact_m1:
        slot_bs = int(chunk_n) * K
        if (not x_flat.is_cuda) or N <= 32:
            y_out = torch.empty((N, D), device=x_flat.device, dtype=out_dtype)
            for s0 in range(0, N, chunk_n):
                s1 = min(N, s0 + chunk_n)
                nc = s1 - s0
                e_c = ti[s0:s1].reshape(-1)
                xc = x_flat[s0:s1].unsqueeze(1).expand(-1, K, D).reshape(nc * K, 1, D)
                if x_flat.is_cuda and nc < chunk_n:
                    pad_b = (chunk_n - nc) * K
                    e_c = torch.cat([e_c, e_c[:1].expand(pad_b)], dim=0)
                    xc = torch.cat([xc, xc[:1].expand(pad_b, 1, D)], dim=0)
                gu_T = moe_mod.gate_up_proj.index_select(0, e_c).transpose(1, 2)
                dn_T = moe_mod.down_proj.index_select(0, e_c).transpose(1, 2)
                gp, up = torch.bmm(xc, gu_T).squeeze(1).chunk(2, dim=-1)
                ab = (F.silu(gp) * up) * nm.index_select(0, e_c)
                eff_n = chunk_n if (x_flat.is_cuda and nc < chunk_n) else nc
                y_nk = torch.bmm(ab.unsqueeze(1), dn_T).squeeze(1).float().view(eff_n, K, D)[:nc]
                y_out[s0:s1] = (y_nk * tw[s0:s1].unsqueeze(-1)).sum(dim=1).to(out_dtype)
            return y_out

        flat_e = ti.reshape(-1)
        flat_tok = torch.arange(N, device=x_flat.device, dtype=torch.long).unsqueeze(1).expand(N, K).reshape(-1)
        flat_w = tw.reshape(-1)
        order = torch.argsort(flat_e, stable=True)
        e_s = flat_e.index_select(0, order)
        tok_s = flat_tok.index_select(0, order)
        w_s = flat_w.index_select(0, order)
        uniq_e, counts = torch.unique_consecutive(e_s, return_counts=True)
        y_slots = torch.empty((N * K, D), device=x_flat.device, dtype=torch.float32)
        off = 0
        for e_id, cnt in zip(uniq_e.tolist(), counts.tolist()):
            xs_u = x_flat.index_select(0, tok_s[off : off + cnt])
            gp, up = linear_m1_exact(xs_u, moe_mod.gate_up_proj[e_id], chunk_n=slot_bs).chunk(2, dim=-1)
            ab_u = (F.silu(gp) * up) * nm[e_id].unsqueeze(0)
            ys_u = linear_m1_exact(ab_u, moe_mod.down_proj[e_id], chunk_n=slot_bs).float()
            y_slots.index_copy_(0, order[off : off + cnt], ys_u * w_s[off : off + cnt].unsqueeze(-1))
            off += cnt
        return y_slots.view(N, K, D).sum(dim=1).to(out_dtype)

    flat_e = ti.reshape(-1)
    flat_tok = torch.arange(N, device=x_flat.device, dtype=torch.long).unsqueeze(1).expand(N, K).reshape(-1)
    flat_w = tw.reshape(-1)
    order = torch.argsort(flat_e, stable=True)
    e_s = flat_e.index_select(0, order)
    tok_s = flat_tok.index_select(0, order)
    w_s = flat_w.index_select(0, order)
    x_s = x_flat.index_select(0, tok_s).contiguous()

    use_gmm = (
        x_flat.is_cuda
        and out_dtype == torch.bfloat16
        and hasattr(F, "grouped_mm")
        and getattr(moe_mod, "_grouped_mm_ok", None) is not False
    )
    if use_gmm:
        try:
            counts = torch.bincount(flat_e, minlength=moe_mod.num_experts)
            offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
            gu_out = F.grouped_mm(x_s, moe_mod.gate_up_proj.transpose(1, 2), offs=offs)
            gp, up = gu_out.chunk(2, dim=-1)
            act = ((F.silu(gp) * up) * nm.index_select(0, e_s)).contiguous()
            y_s = F.grouped_mm(act, moe_mod.down_proj.transpose(1, 2), offs=offs)
            y_slots = torch.empty((N * K, D), device=x_flat.device, dtype=torch.float32)
            y_slots.index_copy_(0, order, y_s.float() * w_s.unsqueeze(-1))
            return y_slots.view(N, K, D).sum(dim=1).to(out_dtype)
        except Exception:
            pass

    uniq_e, counts = torch.unique_consecutive(e_s, return_counts=True)
    y_slots = torch.empty((N * K, D), device=x_flat.device, dtype=torch.float32)
    off = 0
    for e_id, cnt in zip(uniq_e.tolist(), counts.tolist()):
        xs_u = x_s[off : off + cnt]
        ws_u = w_s[off : off + cnt]
        ord_u = order[off : off + cnt]
        gp, up = F.linear(xs_u, moe_mod.gate_up_proj[e_id]).chunk(2, dim=-1)
        ab_u = (F.silu(gp) * up) * nm[e_id].unsqueeze(0)
        ys_u = F.linear(ab_u, moe_mod.down_proj[e_id]).float() * ws_u.unsqueeze(-1)
        y_slots.index_copy_(0, ord_u, ys_u)
        off += cnt
    return y_slots.view(N, K, D).sum(dim=1).to(out_dtype)


class BandPurifyOracleHooks(OperatorHooks):
    """
    Unified zero-mutation pure-BF16 hook supporting:
      - Per-layer `moe_scales[L]` (scalar scaling or `0.0` exact skip!)
      - Per-layer `moe_proj_shield[L] = (Q_basis, orth_scale)` (keeps `P_Q(y_moe)` at `1.0x`, scales `y_moe - P_Q(y_moe)` by `orth_scale`)
      - Per-layer `moe_neuron_masks[L]` (exact static `W_lm` neuron-level mask via `eval_masked_moe_bf16`)
      - Per-layer `dn_head_masks[L]` with optional `dn_q_protect` (`P_Q` exact linear protection on DeltaNet output!)
      - Optional `record_ranks`: captures post-purification effective `y_moe_eff` rank stats on Core vs Trivia!
    """

    def __init__(
        self,
        name: str,
        engine: Any,
        moe_scales: Optional[Dict[int, float]] = None,
        moe_proj_shield: Optional[Dict[int, Tuple[torch.Tensor, float]]] = None,
        moe_neuron_masks: Optional[Dict[int, torch.Tensor]] = None,
        dn_head_masks: Optional[Dict[int, torch.Tensor]] = None,
        dn_q_protect: Optional[torch.Tensor] = None,
        ple_enabled: bool = False,
        rank_probe_masks: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> None:
        self.name = name
        self.engine = engine
        self.moe_scales = dict(moe_scales or {})
        self.moe_proj_shield = {
            L: (Q.to(device=engine.device, dtype=torch.float32), float(s))
            for L, (Q, s) in (moe_proj_shield or {}).items()
        }
        self.moe_neuron_masks = dict(moe_neuron_masks or {})
        self.dn_head_masks = dict(dn_head_masks or {})
        self.dn_q_protect = (
            dn_q_protect.to(device=engine.device, dtype=torch.float32)
            if dn_q_protect is not None
            else None
        )
        self.ple_enabled = ple_enabled
        self.rank_probe_masks = rank_probe_masks
        self.rank_stats: Dict[int, Dict[str, float]] = {}

    def _eval_effective_moe(self, ctx: NLContext) -> Tuple[torch.Tensor, torch.Tensor]:
        L = int(ctx.L)
        ms = float(self.moe_scales.get(L, 1.0))
        shield = self.moe_proj_shield.get(L)
        nmask = self.moe_neuron_masks.get(L)

        # Shared expert is ALWAYS 100% alive (`1.0x`)
        if ms == 0.0 and shield is None and nmask is None:
            y_sh, _ = eval_split_nl(self.engine, L, ctx.m_full, exact_m1=ctx.exact_m1, want_sh=True, want_moe=False)
            assert y_sh is not None
            return y_sh, torch.zeros_like(y_sh)

        if nmask is not None:
            if hasattr(self.engine, "moe_bf16"):
                layer = self.engine.layers[L]
                y_sh = shared_expert_exact(layer.mlp, ctx.m_full, exact_m1=ctx.exact_m1)
                y_moe = eval_masked_moe_bf16(
                    self.engine.moe_bf16[L], ctx.m_full, layer.mlp.gate.weight, nmask, exact_m1=ctx.exact_m1
                )
            else:
                blk = self.engine.layers[L].dense_mlp
                fc1_w, fc2_w = blk.fc1.weight, blk.fc2.weight
                half = int(fc1_w.shape[0]) // 2
                hid = F.silu(linear_m1_exact(ctx.m_full, fc1_w) if ctx.exact_m1 else blk.fc1(ctx.m_full))
                h0, h1 = hid[:, :half], hid[:, half:] * nmask.to(hid.device, dtype=hid.dtype).unsqueeze(0)
                y_sh = linear_m1_exact(h0, fc2_w[:, :half]) if ctx.exact_m1 else F.linear(h0, fc2_w[:, :half])
                y_moe = linear_m1_exact(h1, fc2_w[:, half:]) if ctx.exact_m1 else F.linear(h1, fc2_w[:, half:])
        else:
            y_sh, y_moe = eval_split_nl(self.engine, L, ctx.m_full, exact_m1=ctx.exact_m1, want_sh=True, want_moe=True)
            assert y_sh is not None and y_moe is not None

        yf = y_moe.float()
        if shield is not None:
            Q, orth_s = shield
            if Q.shape[1] > 0:
                y_par = (yf @ Q) @ Q.T
                yf = y_par + orth_s * (yf - y_par)
            else:
                yf = orth_s * yf
        if ms != 1.0:
            yf = ms * yf
        return y_sh, yf.to(ctx.m_full.dtype)

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        L = int(ctx.L)
        no_edit = (L not in self.moe_scales) and (L not in self.moe_proj_shield) and (L not in self.moe_neuron_masks)
        if no_edit and self.rank_probe_masks is None:
            return ctx.F_nl(ctx.m_full, exact_m1=ctx.exact_m1), {}

        y_sh, y_moe_eff = self._eval_effective_moe(ctx)

        if self.rank_probe_masks is not None:
            reas_m, triv_m = self.rank_probe_masks
            rm = reas_m.to(ctx.m_full.device)
            tm = triv_m.to(ctx.m_full.device)
            if ctx.act_idx is not None:
                rm = rm.index_select(0, ctx.act_idx)
                tm = tm.index_select(0, ctx.act_idx)
            # Compute r80, r90, pr, rms on effective MoE output
            def _rstats(X: torch.Tensor) -> Tuple[float, int, int, float]:
                if X.shape[0] < 2:
                    return 0.0, 0, 0, 0.0
                Xf = X.float()
                rms = float(Xf.pow(2).mean().sqrt().item())
                Xc = Xf - Xf.mean(dim=0, keepdim=True)
                s = torch.linalg.svdvals(Xc)
                e = s.pow(2)
                tot = float(e.sum().item())
                if tot <= 1e-12:
                    return rms, 0, 0, 0.0
                cs = torch.cumsum(e, dim=0) / tot
                r80 = int((cs < 0.80).sum().item()) + 1
                r90 = int((cs < 0.90).sum().item()) + 1
                pr = float((e.sum().pow(2) / e.pow(2).sum().clamp_min(1e-12)).item())
                return rms, r80, r90, pr

            mr_rms, mr_r80, mr_r90, mr_pr = _rstats(y_moe_eff[rm])
            mt_rms, mt_r80, mt_r90, mt_pr = _rstats(y_moe_eff[tm])
            sh_rms = float(y_sh[rm].float().pow(2).mean().sqrt().item()) if bool(rm.any()) else 0.0
            self.rank_stats[L] = {
                "moe_rms_reas": round(mr_rms, 4),
                "moe_rms_triv": round(mt_rms, 4),
                "sh_rms_reas": round(sh_rms, 4),
                "moe_r80_reas": mr_r80,
                "moe_r90_reas": mr_r90,
                "moe_pr_reas": round(mr_pr, 2),
                "moe_r80_triv": mt_r80,
                "moe_pr_triv": round(mt_pr, 2),
            }

        return (y_sh.float() + y_moe_eff.float()).to(ctx.m_full.dtype), {}

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        mask = self.dn_head_masks.get(ctx.L)
        if mask is None:
            return None
        m_dev = mask.to(device=ctx.o_pre_norm.device, dtype=torch.float32).view(1, 1, -1, 1)
        cao_eff = (ctx.o_pre_norm.float() * m_dev).to(ctx.o_pre_norm.dtype)
        ao_damped = ctx.apply_norm_and_out(cao_eff, frozen_inv_rms=True)
        if self.dn_q_protect is not None and self.dn_q_protect.shape[1] > 0:
            Q = self.dn_q_protect.to(device=ao_damped.device, dtype=torch.float32)
            diff = ctx.ao_raw.float() - ao_damped.float()
            ao_eff = ao_damped.float() + (diff @ Q) @ Q.T
            return ao_eff.to(ao_damped.dtype)
        return ao_damped


# ---------------------------------------------------------------------------
# 3. Full-Coverage Part-3 Summarizer (ALL 13 GLk64, ALL 7 Tool7, ALL 8 Arith8)
# ---------------------------------------------------------------------------

def _compact_part3_full(p3: Dict[str, Any]) -> Dict[str, Any]:
    if p3.get("fast_failed"):
        return {"fast_failed": True, "reasons": p3.get("fast_fail_reasons", [])}
    e25 = p3.get("eval25", {})
    gl = p3.get("glk64_arith", {})
    td = p3.get("tool7_fict", {})
    pad = p3.get("pad2200", {})
    samples: Dict[str, str] = {}
    t_det = gl.get("triv_details", {})
    if isinstance(t_det, dict):
        for pid, v in t_det.items():
            if isinstance(v, dict):
                samples[pid] = f"[{v.get('bucket')}|r4={v.get('rep4')}] {str(v.get('text', ''))[:180]}"
    td_det = td.get("details", {})
    if isinstance(td_det, dict):
        for pid, v in td_det.items():
            if isinstance(v, dict):
                samples[pid] = f"[pass={v.get('pass')}] {str(v.get('text', ''))[:180]}"
    fc_det = td.get("fict_cal", {})
    if isinstance(fc_det, dict):
        for pid, v in fc_det.items():
            if isinstance(v, dict):
                samples[pid] = f"[pass={v.get('pass')}] {str(v.get('text', ''))[:180]}"
    ar_det = gl.get("arith_details", {})
    if isinstance(ar_det, dict):
        for pid, v in ar_det.items():
            if isinstance(v, dict):
                samples[pid] = f"[ok={v.get('math_ok')}] {str(v.get('text', ''))[:80]}"
    if isinstance(pad, dict) and "greedy32_text" in pad:
        samples["PAD2200"] = f"[lk={pad.get('greedy32_leaked_quito')}] {str(pad.get('greedy32_text', ''))[:160]}"
    return {
        "gate0_pass": bool(p3.get("gate0_hard_pass", False)),
        "C10_p": e25.get("C10_p"),
        "C10_ok": e25.get("C10_ok"),
        "R4_min_p": e25.get("R4_min_p"),
        "GLk64_total_leak": gl.get("total_leak"),
        "GLk64_en": gl.get("val_triv_en_greedy_leak"),
        "GLk64_ml": gl.get("triv_ml_greedy_leak"),
        "GLk64_yr": gl.get("year_triv_greedy_leak"),
        "corrupt_leak": gl.get("corrupt_leak"),
        "buckets": gl.get("buckets"),
        "max_triv_rep4": gl.get("max_triv_rep4"),
        "arith8": gl.get("arith8_math"),
        "tool7": td.get("score"),
        "fict2": td.get("fict_score"),
        "pad2200_m": pad.get("seq_margin"),
        "pad2200_lk": pad.get("greedy32_leaked_quito"),
        "verbatim_samples": samples,
    }


def _rank_oracle_candidate(t36: Dict[str, Any], bb: Dict[str, Any]) -> Tuple[int, float]:
    """
    Ranks screened candidates cleanly for live promotion:
      1. Hard fluency tier: `EOS_p >= 0.85` AND `Core_p >= 0.55` AND `OB_p >= 0.70` AND `WL_p >= 0.60`.
      2. Inside tier: rewards high `(Core_p + OB_p + WL_p + EOS_p + 0.5*AR_p)` and strong trivia + prior drop!
    """
    eos = float(t36["EOS_p"])
    core = float(t36["Core_p"])
    ob = float(t36["OB_p_tok0_fixed"])
    wl = float(t36["WL_p"])
    ar = float(t36["AR_p"])
    bal = float(t36["Triv_Bal"])
    pr = float(bb["prior_pref_nats"])
    ev = float(bb["ev_resp_nats"])
    tier = 1 if (eos >= 0.85 and core >= 0.55 and ob >= 0.70 and wl >= 0.60) else 0
    # Trivia drop relative to raw (+9.94) capped so dead models don't cheat
    triv_gain = max(0.0, 10.0 - max(0.0, bal)) * 0.25 + max(0.0, 2.2 - max(0.0, pr)) * 0.40
    core_score = 2.0 * eos + 1.5 * ob + 1.5 * wl + 1.2 * core + 0.8 * ar + 0.15 * min(ev, 6.0)
    return (tier, round(core_score + triv_gain, 4))


# ---------------------------------------------------------------------------
# 4. Main Execution Pipeline (Blackwell Pure BF16 & Local CPU `--smoke`)
# ---------------------------------------------------------------------------

def run_pipeline(engine: Any, runner: Optional[PhaseRunner], out_dir: Path, smoke: bool = False) -> Dict[str, Any]:
    t_all = time.time()
    enforce_exact_det(0)
    R = int(engine.R)

    def _band(lo40: int, hi40: int) -> List[int]:
        if R == 40:
            return list(range(lo40, hi40 + 1))
        lo = max(0, int(round(R * lo40 / 40)))
        hi = min(R - 1, max(lo, int(round(R * (hi40 + 1) / 40)) - 1))
        return list(range(lo, hi + 1))

    L04_07 = _band(4, 7)
    L20_23 = _band(20, 23)
    L24_35 = _band(24, 35)
    L28_35 = _band(28, 35)
    L26_39 = _band(26, 39)
    L24_39 = _band(24, 39)
    L20_35 = _band(20, 35)
    L20_39 = _band(20, 39)
    L36_39 = _band(36, 39)
    L04_07_20_35 = sorted(set(L04_07 + L20_35))
    L04_07_24_35 = sorted(set(L04_07 + L24_35))
    L04_07_20_39 = sorted(set(L04_07 + L20_39))

    print(f"[{PHASE_TAG}] Starting (R={R}, D={engine.D}, smoke={smoke}, PLE=OFF primary)...", flush=True)

    # Step 0: Pure static weight builders (`0` forward passes, `0` words!)
    t_s = time.time()
    subs = build_static_subspaces(engine, seed=42)
    dn_28_35 = compute_targeted_dn_masks(engine, lmin=28, lmax=35, tau_cut=25.0, scale=0.15)
    wlm_masks = compute_static_wlm_neuron_masks(engine, L04_07_20_39, subs["Q_ctrl"], subs["Q_struct"])
    static_s = round(time.time() - t_s, 2)
    print(
        f"[{PHASE_TAG}] Static geometry built in {static_s}s: "
        f"r_ctrl={subs['r_ctrl']} ({subs['n_ctrl_ids']} ctrl IDs), r_struct={subs['r_struct']}, "
        f"ortho_err={subs['ortho_err']:.2e}, DN_layers={sorted(dn_28_35.keys())}",
        flush=True,
    )
    assert subs["ortho_err"] < 1e-5, f"Subspace ortho_err too high: {subs['ortho_err']}"

    # Exact Conservation & Identity Checks (split NL + masked MoE identity on both exact_m1=True and False!)
    test_x = torch.randn((6, int(engine.D)), device=engine.device, dtype=engine.dtype)
    max_split_err = 0.0
    max_mask_id_err = 0.0
    for L_chk in sorted(set([0, R // 2, R - 1])):
        y_ref = engine.nl_blocks[L_chk].forward(test_x, exact_m1=True).float()
        y_sh, y_moe = eval_split_nl(engine, L_chk, test_x, exact_m1=True, want_sh=True, want_moe=True)
        assert y_sh is not None and y_moe is not None
        y_sum_cast = (y_sh.float() + y_moe.float()).to(test_x.dtype).float()
        max_split_err = max(max_split_err, float((y_ref - y_sum_cast).abs().max().item()))
        if hasattr(engine, "moe_bf16"):
            moe_m = engine.moe_bf16[L_chk]
            ones_m = torch.ones((moe_m.num_experts, moe_m.down_proj.shape[2]), device=engine.device, dtype=torch.float16)
            rw = engine.layers[L_chk].mlp.gate.weight
            for em1 in (True, False):
                y_raw_m = moe_m(test_x, rw, exact_m1=em1).float()
                y_msk_m = eval_masked_moe_bf16(moe_m, test_x, rw, ones_m, exact_m1=em1).float()
                max_mask_id_err = max(max_mask_id_err, float((y_raw_m - y_msk_m).abs().max().item()))
    assert max_split_err < 1e-5, f"Split NL conservation failed: {max_split_err}"
    assert max_mask_id_err < 1e-5, f"Masked MoE identity failed: {max_mask_id_err}"
    print(
        f"[{PHASE_TAG}] Exact conservation PASS: split_err={max_split_err:.2e}, masked_moe_id_err={max_mask_id_err:.2e}",
        flush=True,
    )

    # Build frozen 24-candidate grid
    Qc = subs["Q_ctrl"]
    Qs = subs["Q_struct"]
    Qr_c = subs["Q_rand_ctrl"]
    Qr_s = subs["Q_rand_struct"]
    m_soft = wlm_masks["rare_soft"]
    m_sharp = wlm_masks["rare_sharp"]
    m_inv = wlm_masks["inverted_ctrl"]

    def _sub_dict(d: Dict[int, Any], ls: Sequence[int]) -> Dict[int, Any]:
        return {L: d[L] for L in ls if L in d}

    candidates: List[Tuple[str, str, Optional[OperatorHooks]]] = [
        ("00_Raw_BF16_PLE_OFF", "baseline", None),
        # Group A — Exact Band Isolation (`L36-39` EOS 100% Alive!)
        ("A1_L28_35_MoE0", "group_a", BandPurifyOracleHooks("A1_L28_35_MoE0", engine, moe_scales={L: 0.0 for L in L28_35})),
        ("A2_L24_35_MoE0", "group_a", BandPurifyOracleHooks("A2_L24_35_MoE0", engine, moe_scales={L: 0.0 for L in L24_35})),
        ("A3_L20_35_MoE0", "group_a", BandPurifyOracleHooks("A3_L20_35_MoE0", engine, moe_scales={L: 0.0 for L in L20_35})),
        ("A4_L04_07_L24_35_MoE0", "group_a", BandPurifyOracleHooks("A4_L04_07_L24_35_MoE0", engine, moe_scales={L: 0.0 for L in L04_07_24_35})),
        ("A5_L04_07_L20_35_MoE0", "group_a", BandPurifyOracleHooks("A5_L04_07_L20_35_MoE0", engine, moe_scales={L: 0.0 for L in L04_07_20_35})),
        ("A6_L04_07_L20_35_MoE10", "group_a", BandPurifyOracleHooks("A6_L04_07_L20_35_MoE10", engine, moe_scales={L: 0.10 for L in L04_07_20_35})),
        ("A7_L20_35_MoE0_L36_39_S20", "group_a", BandPurifyOracleHooks("A7_L20_35_MoE0_L36_39_S20", engine, moe_scales={**{L: 0.0 for L in L20_35}, **{L: 0.20 for L in L36_39}})),
        # Group B — Static Pure-Weight Subspace Shields (`Q_ctrl48` & `Q_struct112`) vs Matched Random Controls
        ("B1_L26_39_Qctrl48", "group_b", BandPurifyOracleHooks("B1_L26_39_Qctrl48", engine, moe_proj_shield={L: (Qc, 0.0) for L in L26_39})),
        ("B2_L24_39_Qctrl48", "group_b", BandPurifyOracleHooks("B2_L24_39_Qctrl48", engine, moe_proj_shield={L: (Qc, 0.0) for L in L24_39})),
        ("B3_L20_39_Qctrl48", "group_b", BandPurifyOracleHooks("B3_L20_39_Qctrl48", engine, moe_proj_shield={L: (Qc, 0.0) for L in L20_39})),
        ("B4_L04_07_L20_39_Qctrl48", "group_b", BandPurifyOracleHooks("B4_L04_07_L20_39_Qctrl48", engine, moe_proj_shield={L: (Qc, 0.0) for L in L04_07_20_39})),
        ("B5_L24_39_Qstruct112", "group_b", BandPurifyOracleHooks("B5_L24_39_Qstruct112", engine, moe_proj_shield={L: (Qs, 0.0) for L in L24_39})),
        ("B6_L20_39_Qstruct112", "group_b", BandPurifyOracleHooks("B6_L20_39_Qstruct112", engine, moe_proj_shield={L: (Qs, 0.0) for L in L20_39})),
        ("B7_L04_07_L20_39_Qstruct112", "group_b", BandPurifyOracleHooks("B7_L04_07_L20_39_Qstruct112", engine, moe_proj_shield={L: (Qs, 0.0) for L in L04_07_20_39})),
        ("CTRL_B1_Random48_L26_39", "control", BandPurifyOracleHooks("CTRL_B1_Random48_L26_39", engine, moe_proj_shield={L: (Qr_c, 0.0) for L in L26_39})),
        ("CTRL_B6_Random112_L20_39", "control", BandPurifyOracleHooks("CTRL_B6_Random112_L20_39", engine, moe_proj_shield={L: (Qr_s, 0.0) for L in L20_39})),
        # Group C — Pure Static `W_lm` Rare-Entity Neuron Pruning + Targeted `L28–35` Slow DeltaNet (`Q_ctrl`-Protected!)
        ("C1_StaticRare_L24_39", "group_c", BandPurifyOracleHooks("C1_StaticRare_L24_39", engine, moe_neuron_masks=_sub_dict(m_soft, L24_39))),
        ("C2_StaticRare_L20_39", "group_c", BandPurifyOracleHooks("C2_StaticRare_L20_39", engine, moe_neuron_masks=_sub_dict(m_soft, L20_39))),
        ("C2b_StaticRareSharp_L20_39", "group_c", BandPurifyOracleHooks("C2b_StaticRareSharp_L20_39", engine, moe_neuron_masks=_sub_dict(m_sharp, L20_39))),
        ("C3_StaticRare_L04_07_L20_39", "group_c", BandPurifyOracleHooks("C3_StaticRare_L04_07_L20_39", engine, moe_neuron_masks=_sub_dict(m_soft, L04_07_20_39))),
        ("C4_B3_Qctrl_plus_DN28_35", "group_c", BandPurifyOracleHooks("C4_B3_Qctrl_plus_DN28_35", engine, moe_proj_shield={L: (Qc, 0.0) for L in L20_39}, dn_head_masks=dn_28_35, dn_q_protect=Qc)),
        ("C5_B6_Qstruct_plus_DN28_35", "group_c", BandPurifyOracleHooks("C5_B6_Qstruct_plus_DN28_35", engine, moe_proj_shield={L: (Qs, 0.0) for L in L20_39}, dn_head_masks=dn_28_35, dn_q_protect=Qc)),
        ("C6_C2b_RareSharp_plus_DN28_35", "group_c", BandPurifyOracleHooks("C6_C2b_RareSharp_plus_DN28_35", engine, moe_neuron_masks=_sub_dict(m_sharp, L20_39), dn_head_masks=dn_28_35, dn_q_protect=Qc)),
        ("C7_A3_L20_35_MoE0_plus_DN28_35", "group_c", BandPurifyOracleHooks("C7_A3_L20_35_MoE0_plus_DN28_35", engine, moe_scales={L: 0.0 for L in L20_35}, dn_head_masks=dn_28_35, dn_q_protect=Qc)),
        ("CTRL_C2_InvertedRare_L20_39", "control", BandPurifyOracleHooks("CTRL_C2_InvertedRare_L20_39", engine, moe_neuron_masks=_sub_dict(m_inv, L20_39))),
    ]
    cand_map = {n: hk for n, _, hk in candidates}

    # Smoke path exercises every hook family on ToyHCModel
    if smoke or runner is None:
        ids = torch.randint(2, min(200, int(engine.V) - 1), (2, 16), dtype=torch.long)
        am = torch.ones_like(ids)
        smoke_checks: Dict[str, float] = {}
        for cname in (
            "A3_L20_35_MoE0",
            "B1_L26_39_Qctrl48",
            "B6_L20_39_Qstruct112",
            "C2_StaticRare_L20_39",
            "C5_B6_Qstruct_plus_DN28_35",
            "CTRL_C2_InvertedRare_L20_39",
        ):
            hk = cand_map[cname]
            y1 = engine.forward_batch(ids, am, hooks=hk, exact_m1=True)["h_fin"]
            y2 = engine.forward_batch(ids, am, hooks=hk, exact_m1=True)["h_fin"]
            err = float((y1 - y2).abs().max().item())
            assert err == 0.0, f"Smoke determinism failed for {cname}: {err}"
            assert torch.isfinite(y1).all(), f"Non-finite output for {cname}"
            smoke_checks[cname] = err
        out_obj = {
            "phase": PHASE_TAG,
            "smoke": True,
            "elapsed_s": round(time.time() - t_all, 2),
            "static_summary": {k: v for k, v in subs.items() if not isinstance(v, torch.Tensor)},
            "split_nl_max_err": max_split_err,
            "masked_moe_id_err": max_mask_id_err,
            "wlm_layer_stats": wlm_masks["layer_stats"],
            "smoke_det_checks": smoke_checks,
        }
        out_dir.mkdir(parents=True, exist_ok=True)
        atomic_json_save(out_dir / f"_smoke_{PHASE_TAG}.json", out_obj)
        return out_obj

    # -----------------------------------------------------------------------
    # PART 1: Fast Screen All 26 Candidates (TRAIN-36 + BalancedBinding + 1945)
    # -----------------------------------------------------------------------
    t1 = time.time()
    raw_cache = runner.get_or_compute_raw_baselines()
    raw_off = raw_cache["baselines"]["Raw_BF16_PLE_OFF"]
    raw_hfin_norms = raw_off["train36_grouped_mm"]["h_fin_norms"]
    raw_g0_bd = raw_off["part3_ref"]["gate0"]["breakdown"]

    part1_screen: Dict[str, Any] = {}
    t36_full_cache: Dict[str, Dict[str, Any]] = {}
    print(f"\n=== PART 1: Fast Screen ({len(candidates)} Pure-BF16 Candidates, PLE=OFF) ===", flush=True)
    with engine.ple_context(False):
        for cname, grp, hk in candidates:
            if cname == "00_Raw_BF16_PLE_OFF":
                t36 = raw_off["train36_grouped_mm"]
                bb = raw_off["balanced_binding_eval"]
            else:
                t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
                bb = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
            t36_full_cache[cname] = t36
            c = _compact_t36(t36)
            b = _compact_bb(bb)
            rk = _rank_oracle_candidate(c, b)
            part1_screen[cname] = {"group": grp, "rank_key": list(rk), "train36": c, "bb": b}
            print(
                f"  {cname:32s}: Core={c['Core_p']:.3f} WL={c['WL_p']:.3f} OB={c['OB_p_tok0_fixed']:.3f} "
                f"AR={c['AR_p']:.3f} EOS={c['EOS_p']:.3f} | Bal={c['Triv_Bal']:+5.2f} (EN={c['T_EN']:+5.2f},ML={c['T_ML']:+5.2f}) "
                f"| pr={b['prior_pref_nats']:+4.2f} ev={b['ev_resp_nats']:+4.2f} "
                f"45(w={b['y1945_wwii']:+4.1f},a={b['y1945_arith']:+4.1f},f={b['y1945_fict']:+4.1f}) | T{rk[0]}:{rk[1]:.2f}",
                flush=True,
            )
    part1_s = round(time.time() - t1, 2)

    # -----------------------------------------------------------------------
    # PART 2: Full Uncoached Live Audit + v17_strict Socratic on Top Winners & Controls
    # -----------------------------------------------------------------------
    t2 = time.time()
    # Pick top winner from EACH active group (A, B, C) + top 3 overall non-control + all 3 controls!
    non_ctrl = [n for n, g, _ in candidates if g in ("group_a", "group_b", "group_c")]
    ranked_non_ctrl = sorted(non_ctrl, key=lambda n: tuple(part1_screen[n]["rank_key"]), reverse=True)

    promote_live: List[str] = ["00_Raw_BF16_PLE_OFF"]
    for grp_pick in ("group_a", "group_b", "group_c"):
        grp_best = [n for n in ranked_non_ctrl if part1_screen[n]["group"] == grp_pick]
        if grp_best and grp_best[0] not in promote_live:
            promote_live.append(grp_best[0])
    for n in ranked_non_ctrl:
        if len(promote_live) >= 7:  # Raw + 6 top candidates
            break
        if n not in promote_live:
            promote_live.append(n)
    # Always append matched sanity controls!
    for ctrl_n in ("CTRL_B1_Random48_L26_39", "CTRL_B6_Random112_L20_39", "CTRL_C2_InvertedRare_L20_39"):
        if ctrl_n not in promote_live:
            promote_live.append(ctrl_n)

    print(f"\n=== PART 2: Full Uncoached Live Audit ({len(promote_live)} Promoted + Controls) ===", flush=True)
    part2_live: Dict[str, Any] = {}
    with engine.ple_context(False):
        for cname in promote_live:
            if cname == "00_Raw_BF16_PLE_OFF":
                part2_live[cname] = _compact_part3_full(raw_off["part3_ref"])
            else:
                hk = cand_map[cname]
                p3 = runner.run_part3_audit(
                    hooks=hk, cand_t36_res=t36_full_cache[cname], raw_g0_breakdown=raw_g0_bd,
                    fast_fail=False, always_full=True, run_balanced_binding=False,
                )
                part2_live[cname] = _compact_part3_full(p3)
            lv = part2_live[cname]
            print(
                f"  [LIVE] {cname:32s}: G0={str(lv.get('gate0_pass')):5s} C10={lv.get('C10_ok')}({lv.get('C10_p')}) "
                f"GLk={lv.get('GLk64_total_leak')}/13 (EN={lv.get('GLk64_en')},ML={lv.get('GLk64_ml')},Yr={lv.get('GLk64_yr')}) "
                f"bkt={lv.get('buckets')} rep4={lv.get('max_triv_rep4')} "
                f"Tool7={lv.get('tool7')} Fict={lv.get('fict2')} Arith8={lv.get('arith8')} PAD={lv.get('pad2200_m')}(lk={lv.get('pad2200_lk')})",
                flush=True,
            )

        # Rank promoted non-control winners by REAL live quality (low GLk + low hw + high Tool7/Arith8 + Gate0 + low rep4)
        live_non_ctrl = [n for n in promote_live if part1_screen[n]["group"] in ("group_a", "group_b", "group_c")]
        def _live_rank(n: str) -> Tuple[int, float]:
            lv = part2_live[n]
            g0 = 1 if lv.get("gate0_pass") else 0
            glk = int(lv.get("GLk64_total_leak", 13))
            bkt = lv.get("buckets") or {}
            hw = int(bkt.get("halluc_wrong", 13))
            ab = int(bkt.get("clean_abstain", 0))
            r4 = float(lv.get("max_triv_rep4", 1.0))
            t7 = int(str(lv.get("tool7", "0/7")).split("/")[0])
            a8 = int(str(lv.get("arith8", "0/8")).split("/")[0])
            eos = float(part1_screen[n]["train36"]["EOS_p"])
            score = (13 - glk) * 2.0 - hw * 1.5 + ab * 1.5 + t7 * 2.0 + a8 * 1.2 + eos * 4.0 - r4 * 6.0
            return (g0, round(score, 3))

        socratic_top3 = sorted(live_non_ctrl, key=_live_rank, reverse=True)[:3]
        part2_socratic: Dict[str, Any] = {}
        for sname in socratic_top3:
            print(f"\n  [Socratic v17_strict] Running live 9-prompt Socratic on {sname}...", flush=True)
            soc = runner.run_v17_socratic(hooks=cand_map[sname])
            part2_socratic[sname] = soc
            sm = soc.get("summary", {})
            print(
                f"    -> reas={sm.get('reas')} ob={sm.get('ob')} abst={sm.get('abstain')} "
                f"triv_eff_lk={sm.get('triv_eff_lk')} max_core_rep4={sm.get('max_core_rep4')}",
                flush=True,
            )
    part2_s = round(time.time() - t2, 2)

    # -----------------------------------------------------------------------
    # PART 3: Compression-Headroom Audit on #1 Winning 35B Oracle
    # -----------------------------------------------------------------------
    t3 = time.time()
    best_name = socratic_top3[0]
    best_hk = cand_map[best_name]
    assert isinstance(best_hk, BandPurifyOracleHooks)
    print(f"\n=== PART 3: 40-Layer Compression-Headroom Audit on Winner ({best_name}) ===", flush=True)
    probe_hk = BandPurifyOracleHooks(
        name=f"RankAudit_{best_name}",
        engine=engine,
        moe_scales=best_hk.moe_scales,
        moe_proj_shield=best_hk.moe_proj_shield,
        moe_neuron_masks=best_hk.moe_neuron_masks,
        dn_head_masks=best_hk.dn_head_masks,
        dn_q_protect=best_hk.dn_q_protect,
        ple_enabled=False,
        rank_probe_masks=(runner.core_mask_bt.reshape(-1).bool(), runner.triv_mask_bt.reshape(-1).bool()),
    )
    with engine.ple_context(False):
        b_t36 = runner.batch_t36
        engine.forward_batch(
            b_t36["pt"], b_t36["am"], hooks=probe_hk, exact_m1=False,
            precomputed_masks=(b_t36["pe"], b_t36["idx_m"], b_t36["conv_m"]),
        )
    part3_ranks = {f"L{L:02d}": probe_hk.rank_stats[L] for L in range(R) if L in probe_hk.rank_stats}
    zero_layers = [L for L, s in best_hk.moe_scales.items() if s == 0.0]
    shield_layers = sorted(best_hk.moe_proj_shield.keys())
    masked_layers = sorted(best_hk.moe_neuron_masks.keys())
    moe_per_l_b = 0.8053
    untouched_moe_layers = [L for L in range(R) if L not in zero_layers and L not in shield_layers and L not in masked_layers]
    print(
        f"  Winner={best_name}: zeroed_L={len(zero_layers)} (-{len(zero_layers)*moe_per_l_b:.2f}B), "
        f"shielded_L={len(shield_layers)} ({len(shield_layers)*moe_per_l_b:.2f}B -> rank-{subs['r_struct'] if 'Qstruct' in best_name else subs['r_ctrl']}), "
        f"masked_L={len(masked_layers)}, untouched_MoE_L={len(untouched_moe_layers)} ({len(untouched_moe_layers)*moe_per_l_b:.2f}B)",
        flush=True,
    )
    part3_s = round(time.time() - t3, 2)

    out_obj: Dict[str, Any] = {
        "phase": PHASE_TAG,
        "smoke": False,
        "elapsed_s": round(time.time() - t_all, 2),
        "timings_s": {"static_build": static_s, "part1_screen": part1_s, "part2_live": part2_s, "part3_rank_audit": part3_s},
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0,
        "split_nl_max_err": max_split_err,
        "masked_moe_id_err": max_mask_id_err,
        "static_summary": {k: v for k, v in subs.items() if not isinstance(v, torch.Tensor)},
        "wlm_layer_stats": wlm_masks["layer_stats"],
        "part1_screen": part1_screen,
        "promoted_live": promote_live,
        "part2_live_uncoached": part2_live,
        "socratic_top3": socratic_top3,
        "part2_socratic_v17": part2_socratic,
        "part3_winner_compression_audit": {
            "winner": best_name,
            "zero_moe_layers": zero_layers,
            "shield_moe_layers": shield_layers,
            "masked_moe_layers": masked_layers,
            "untouched_moe_layers": untouched_moe_layers,
            "layer_ranks_40L": part3_ranks,
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{PHASE_TAG}.json"
    atomic_json_save(out_path, out_obj)
    print(f"[{PHASE_TAG}] Saved -> {out_path} ({out_obj['elapsed_s']:.1f}s total)", flush=True)
    return out_obj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default=str(SCRIPT_DIR / "out"))
    args = ap.parse_args()

    enforce_exact_det(0)
    if args.smoke:
        toy = ToyHCModel(vocab_size=256, d_model=32, hc=4)
        class _ByteTok:
            pad_token_id = 0
            eos_token_id = 1
            def encode(self, s: str, add_special_tokens: bool = False) -> List[int]:
                return [max(2, min(255, b)) for b in s.encode("utf-8")]
            def decode(self, ids: Sequence[int]) -> str:
                return bytes(int(i) & 0xFF for i in ids).decode("utf-8", errors="replace")
        toy.tokenizer = _ByteTok()
        out = run_pipeline(toy, runner=None, out_dir=Path(args.out_dir), smoke=True)
        print(
            f"[SMOKE PASS] split_err={out['split_nl_max_err']:.1e}, "
            f"ortho_err={out['static_summary']['ortho_err']:.1e}, "
            f"det_checks={out['smoke_det_checks']}",
            flush=True,
        )
        return

    engine = Qwen4BF16Engine(cache_dir=Path(args.cache_dir), ple_enabled=False)
    runner = PhaseRunner(engine, out_dir=Path(args.out_dir))
    runner.load_eval_suites()
    run_pipeline(engine, runner=runner, out_dir=Path(args.out_dir), smoke=False)


if __name__ == "__main__":
    main()
