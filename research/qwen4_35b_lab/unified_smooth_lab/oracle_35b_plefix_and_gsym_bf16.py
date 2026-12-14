#!/usr/bin/env python3
"""
Pure-BF16 35B Oracle v3: `L00–03` `PLE=OFF` Anti-Gibberish Cure + 0-Text `GroupSym`-vs-`T=1` Purification
=========================================================================================================
Pure unquantized BF16 (`PLE=OFF` primary, `TF32=False`, `det==0.0`, `0` SGD, `0` edits to `bf16_fast_engine.py`,
Room 4 strictly sealed, 0% overlap with held-out eval suites).

Tests two major physical breakthroughs uncovered by `peak_restore_deconfound_bf16.json` and
`oracle_35b_surgical_v2_bf16.json`:
  1. **Part 1 — `L00–03` `shared_expert` `PLE=OFF` Anti-Gibberish Cure:**
     Checks `L00`, `L01`, `L02`, `L03` `shared_expert=0` individually and jointly (`L00–03 Sh=0`, which jumped
     `Core 0.861 -> 0.964`, `WL 0.768 -> 0.989`, `EOS 0.994 -> 0.9997`!), and runs live greedy Part 3 +
     `v17_strict` Socratic on the cleanest `PLE=OFF` base to verify whether `"Anurakata Waki"` gibberish vanishes!
  2. **Part 2 — Pure-BF16 Zero-Text `GroupSym` vs `T=1` Bayesian & Sparse `Top-K` Purification (`0` words, `0` SGD):**
     Measures exact per-neuron `MoE` output-weighted energy `(w * act * ||d||)^2` on:
       - `E_t1[L]`: isolated single-token `T=1` pings (high-norm & general vocab IDs, `0` context -> static lookup!)
       - `E_gsym[L]`: bare-ASCII multi-token symmetry pings (`[A, A]`, `[A, rev(A)]`, `[A, shift(A)]`, digits/ops -> contextual reasoning!)
     Builds continuous Bayesian Wiener masks `w_gsym = E_gsym / (E_gsym + lam * E_t1)` AND `0/1` sparse `Top-K`
     weight-deletion masks (`K = 8192, 16384` out of `131,072` = `87.5%–93.8%` deleted!) across `L24–39`, `L26–39`,
     `L20–39`, `L28–35`, and `L04–07`, combined with the `L00–03` `PLE=OFF` cure and surgical 1-layer bands —
     pitted directly against matched **Reversed-GSym** (`E_t1 / (E_t1 + lam * E_gsym)`) and **Random-K** controls!
  3. **Part 3 — Full Uncoached Live Audit + `v17_strict` Socratic on Top Winners & Controls + 40L Compression Audit.**
"""
from __future__ import annotations

import argparse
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
from oracle_35b_band_purify_bf16 import (  # noqa: E402
    _compact_part3_full,
    _rank_oracle_candidate,
    compute_targeted_dn_masks,
    eval_masked_moe_bf16,
)
from oracle_35b_surgical_v2_bf16 import build_role_bases  # noqa: E402
from peak_restore_deconfound_bf16 import eval_split_nl  # noqa: E402
from vector_space_map import _compact_bb, _compact_t36  # noqa: E402

PHASE_TAG = "oracle_35b_plefix_and_gsym_bf16"


# ---------------------------------------------------------------------------
# 1. Extended Hook Supporting BOTH `sh_scales` AND `moe_scales` / `moe_neuron_masks`
# ---------------------------------------------------------------------------

class FullSplitOracleHooks(OperatorHooks):
    """Zero-mutation pure-BF16 hook supporting independent `sh_scales`, `moe_scales`, `moe_neuron_masks`, & `dn_head_masks`."""

    def __init__(
        self,
        name: str,
        engine: Any,
        sh_scales: Optional[Dict[int, float]] = None,
        moe_scales: Optional[Dict[int, float]] = None,
        moe_neuron_masks: Optional[Dict[int, torch.Tensor]] = None,
        dn_head_masks: Optional[Dict[int, torch.Tensor]] = None,
        dn_q_protect: Optional[torch.Tensor] = None,
        ple_enabled: bool = False,
        rank_probe_masks: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> None:
        self.name = name
        self.engine = engine
        self.sh_scales = dict(sh_scales or {})
        self.moe_scales = dict(moe_scales or {})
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

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        L = int(ctx.L)
        ss = float(self.sh_scales.get(L, 1.0))
        ms = float(self.moe_scales.get(L, 1.0))
        nmask = self.moe_neuron_masks.get(L)
        if ss == 1.0 and ms == 1.0 and nmask is None and self.rank_probe_masks is None:
            return ctx.F_nl(ctx.m_full, exact_m1=ctx.exact_m1), {}

        want_sh = (ss != 0.0) or (self.rank_probe_masks is not None)
        want_moe = (ms != 0.0)

        if nmask is not None and want_moe:
            if hasattr(self.engine, "moe_bf16"):
                layer = self.engine.layers[L]
                y_sh = shared_expert_exact(layer.mlp, ctx.m_full, exact_m1=ctx.exact_m1) if want_sh else None
                y_moe = eval_masked_moe_bf16(
                    self.engine.moe_bf16[L], ctx.m_full, layer.mlp.gate.weight, nmask, exact_m1=ctx.exact_m1
                )
            else:
                blk = self.engine.layers[L].dense_mlp
                fc1_w, fc2_w = blk.fc1.weight, blk.fc2.weight
                half = int(fc1_w.shape[0]) // 2
                hid = F.silu(linear_m1_exact(ctx.m_full, fc1_w) if ctx.exact_m1 else blk.fc1(ctx.m_full))
                h0 = hid[:, :half]
                h1 = hid[:, half:] * nmask.to(hid.device, dtype=hid.dtype).unsqueeze(0)
                y_sh = (linear_m1_exact(h0, fc2_w[:, :half]) if ctx.exact_m1 else F.linear(h0, fc2_w[:, :half])) if want_sh else None
                y_moe = linear_m1_exact(h1, fc2_w[:, half:]) if ctx.exact_m1 else F.linear(h1, fc2_w[:, half:])
        else:
            y_sh, y_moe = eval_split_nl(
                self.engine, L, ctx.m_full, exact_m1=ctx.exact_m1, want_sh=want_sh, want_moe=want_moe
            )

        acc = torch.zeros_like(ctx.m_full, dtype=torch.float32)
        if y_sh is not None and ss != 0.0:
            acc = acc + ss * y_sh.float()
        if y_moe is not None and ms != 0.0:
            acc = acc + ms * y_moe.float()

        if self.rank_probe_masks is not None:
            reas_m, triv_m = self.rank_probe_masks
            rm = reas_m.to(ctx.m_full.device)
            tm = triv_m.to(ctx.m_full.device)
            if ctx.act_idx is not None:
                rm = rm.index_select(0, ctx.act_idx)
                tm = tm.index_select(0, ctx.act_idx)
            y_m_eff = (ms * y_moe.float()) if (y_moe is not None and ms != 0.0) else torch.zeros_like(ctx.m_full, dtype=torch.float32)
            def _rstats(X: torch.Tensor) -> Tuple[float, int, float]:
                if X.shape[0] < 2:
                    return 0.0, 0, 0.0
                rms = float(X.pow(2).mean().sqrt().item())
                Xc = X - X.mean(dim=0, keepdim=True)
                s = torch.linalg.svdvals(Xc)
                e = s.pow(2)
                tot = float(e.sum().item())
                if tot <= 1e-12:
                    return rms, 0, 0.0
                cs = torch.cumsum(e, dim=0) / tot
                return rms, int((cs < 0.80).sum().item()) + 1, float((e.sum().pow(2) / e.pow(2).sum().clamp_min(1e-12)).item())
            mr_rms, mr_r80, mr_pr = _rstats(y_m_eff[rm])
            mt_rms, mt_r80, mt_pr = _rstats(y_m_eff[tm])
            self.rank_stats[L] = {
                "moe_rms_reas": round(mr_rms, 4), "moe_rms_triv": round(mt_rms, 4),
                "moe_r80_reas": mr_r80, "moe_pr_reas": round(mr_pr, 2),
                "moe_r80_triv": mt_r80, "moe_pr_triv": round(mt_pr, 2),
            }
        return acc.to(ctx.m_full.dtype), {}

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
            return (ao_damped.float() + (diff @ Q) @ Q.T).to(ao_damped.dtype)
        return ao_damped


# ---------------------------------------------------------------------------
# 2. Zero-Text Bare-ID `GroupSym` vs `T=1` Per-Neuron Energy Collector (`0` Words!)
# ---------------------------------------------------------------------------

class NeuronEnergyRecorderHooks(OperatorHooks):
    """Records exact output-weighted per-neuron energy `(w * act * ||d||)^2` on target layers (with optional `sh_scales`!)."""

    def __init__(self, engine: Any, target_layers: Sequence[int], sh_scales: Optional[Dict[int, float]] = None) -> None:
        self.name = "NeuronEnergyRecorder"
        self.engine = engine
        self.target_set = set(int(L) for L in target_layers)
        self.sh_scales = dict(sh_scales or {})
        self.ple_enabled = False
        self.is_real_moe = hasattr(engine, "moe_bf16")
        self.energy: Dict[int, torch.Tensor] = {}
        self.dn_norm2: Dict[int, torch.Tensor] = {}
        self.n_tokens: int = 0
        for L in self.target_set:
            if self.is_real_moe:
                dn = engine.moe_bf16[L].down_proj  # [E, D, C]
                E, _, C = dn.shape
                self.energy[L] = torch.zeros((E, C), device=engine.device, dtype=torch.float32)
                self.dn_norm2[L] = dn.float().pow(2).sum(dim=1).contiguous()  # [E, C]
            else:
                fc2 = engine.layers[L].dense_mlp.fc2.weight
                half = int(fc2.shape[1]) // 2
                self.energy[L] = torch.zeros((half,), device=engine.device, dtype=torch.float32)
                self.dn_norm2[L] = fc2[:, half:].float().pow(2).sum(dim=0).contiguous()

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        L = int(ctx.L)
        ss = float(self.sh_scales.get(L, 1.0))
        if L not in self.target_set:
            if ss == 1.0:
                return ctx.F_nl(ctx.m_full, exact_m1=ctx.exact_m1), {}
            y_sh, y_moe = eval_split_nl(self.engine, L, ctx.m_full, exact_m1=ctx.exact_m1, want_sh=(ss != 0.0), want_moe=True)
            acc = y_moe.float() + (ss * y_sh.float() if (y_sh is not None and ss != 0.0) else 0.0)
            return acc.to(ctx.m_full.dtype), {}

        if not self.is_real_moe:
            blk = self.engine.layers[L].dense_mlp
            fc1_w, fc2_w = blk.fc1.weight, blk.fc2.weight
            half = int(fc1_w.shape[0]) // 2
            hid = F.silu(linear_m1_exact(ctx.m_full, fc1_w) if ctx.exact_m1 else blk.fc1(ctx.m_full))
            h0, h1 = hid[:, :half], hid[:, half:]
            self.energy[L].add_(h1.float().pow(2).sum(dim=0) * self.dn_norm2[L])
            if L == min(self.target_set):
                self.n_tokens += int(ctx.m_full.shape[0])
            y_sh = (linear_m1_exact(h0, fc2_w[:, :half]) if ctx.exact_m1 else F.linear(h0, fc2_w[:, :half])) if ss != 0.0 else None
            y_moe = linear_m1_exact(h1, fc2_w[:, half:]) if ctx.exact_m1 else F.linear(h1, fc2_w[:, half:])
            acc = y_moe.float() + (ss * y_sh.float() if y_sh is not None else 0.0)
            return acc.to(ctx.m_full.dtype), {}

        # Real BF16MoEGPU vectorized energy accumulation using F.grouped_mm speed!
        layer = self.engine.layers[L]
        moe_mod = self.engine.moe_bf16[L]
        x_flat = ctx.m_full
        N, D = int(x_flat.shape[0]), int(x_flat.shape[1])
        K = int(moe_mod.top_k)
        if L == min(self.target_set):
            self.n_tokens += N

        y_sh = shared_expert_exact(layer.mlp, x_flat, exact_m1=ctx.exact_m1) if ss != 0.0 else None
        rl = F.linear(x_flat.float(), layer.mlp.gate.weight.float())
        tv, ti = torch.topk(rl, k=K, dim=-1)
        tw = F.softmax(tv, dim=-1)  # [N, K]
        flat_e = ti.reshape(-1)
        flat_tok = torch.arange(N, device=x_flat.device, dtype=torch.long).unsqueeze(1).expand(N, K).reshape(-1)
        flat_w = tw.reshape(-1)
        order = torch.argsort(flat_e, stable=True)
        e_s = flat_e.index_select(0, order)
        tok_s = flat_tok.index_select(0, order)
        w_s = flat_w.index_select(0, order)
        x_s = x_flat.index_select(0, tok_s).contiguous()

        counts = torch.bincount(flat_e, minlength=moe_mod.num_experts)
        offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
        gu_out = F.grouped_mm(x_s, moe_mod.gate_up_proj.transpose(1, 2), offs=offs)
        gp, up = gu_out.chunk(2, dim=-1)
        act = (F.silu(gp) * up).contiguous()  # [N*K, C] bf16
        # Accumulate exact output-weighted energy `(w * act)^2` per expert deterministically (ZERO atomicAdd!)
        act_w2 = (act.float() * w_s.unsqueeze(-1)).pow(2)  # [N*K, C]
        cs_pad = F.pad(torch.cumsum(act_w2, dim=0), (0, 0, 1, 0))  # [N*K+1, C]
        offs_l = offs.long()
        starts_l = F.pad(offs_l[:-1], (1, 0))
        self.energy[L].add_(cs_pad.index_select(0, offs_l) - cs_pad.index_select(0, starts_l))

        y_s = F.grouped_mm(act, moe_mod.down_proj.transpose(1, 2), offs=offs)
        y_slots = torch.empty((N * K, D), device=x_flat.device, dtype=torch.float32)
        y_slots.index_copy_(0, order, y_s.float() * w_s.unsqueeze(-1))
        y_moe = y_slots.view(N, K, D).sum(dim=1)
        acc = y_moe + (ss * y_sh.float() if y_sh is not None else 0.0)
        return acc.to(x_flat.dtype), {}


@torch.no_grad()
def build_zero_text_gsym_and_t1_batches(engine: Any, seed: int = 7700) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    100% zero-word, zero-human-text bare-ID probes (`0%` eval overlap!):
      - `t1_ids` (`[N_t1, 1]`): single isolated tokens sampling across the entire `W_lm` norm spectrum
          (top high-norm rare tokens + uniform vocab stride) with ZERO surrounding context!
      - `gsym_ids` (`[N_gsym, 32]`): structured multi-token algebraic symmetry sequences using ONLY
          low-norm ASCII/digit/operator IDs (`[A, A]`, `[A, rev(A)]`, `[A, shift(A)]`, `[d1, op, d2, =, d3]`)!
    """
    V = int(engine.V)
    tok = engine.tokenizer
    w_lm = engine.lm_head_weight.detach().float().cpu()
    norms = w_lm.norm(dim=-1)
    order_desc = torch.argsort(norms, descending=True)

    # T=1 batch: 256 top high-norm tokens + 256 evenly strided vocab tokens (capped cleanly for ToyHCModel)
    n_hn = min(256, max(4, V // 8))
    n_unif = min(256, max(4, V // 8))
    hn_ids = order_desc[:n_hn].tolist()
    step = max(1, V // n_unif)
    unif_ids = list(range(2, V, step))[:n_unif]
    t1_list = sorted(set(int(i) for i in (hn_ids + unif_ids) if 2 <= int(i) < V))
    t1_ids = torch.tensor(t1_list, dtype=torch.long).unsqueeze(1)  # [B_t1, 1]

    # Bare ASCII/digit/operator ID pool (ZERO English words!)
    pool_set = set()
    for ch in "0123456789+-*/=()[]:,.;?! \n":
        try:
            for tid in tok.encode(ch, add_special_tokens=False):
                if 2 <= int(tid) < V:
                    pool_set.add(int(tid))
        except Exception:
            pass
    # Also add lowest-norm non-special structural token IDs (intrinsic model geometry!)
    k_ln = min(128, max(8, V // 8))
    for tid in order_desc[-k_ln:].tolist():
        if 2 <= int(tid) < V:
            pool_set.add(int(tid))
    pool = sorted(pool_set)
    if len(pool) < 8:
        pool = list(range(2, min(V, 34)))

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    n_seq = 48 if V > 1000 else 6
    seq_len = 32 if V > 1000 else 16
    half = seq_len // 2
    rows: List[List[int]] = []
    p_t = torch.tensor(pool, dtype=torch.long)
    for si in range(n_seq):
        idx = torch.randint(0, len(pool), (half,), generator=gen)
        a = p_t[idx].tolist()
        mode = si % 3
        if mode == 0:
            b = list(a)               # [A, A] identity copy
        elif mode == 1:
            b = list(reversed(a))     # [A, rev(A)] reversal symmetry
        else:
            b = a[2:] + a[:2]         # [A, shift(A)] cyclic shift symmetry
        rows.append(a + b)
    gsym_ids = torch.tensor(rows, dtype=torch.long)  # [n_seq, seq_len]
    return t1_ids, gsym_ids


@torch.no_grad()
def compute_gsym_wiener_masks(
    engine: Any,
    target_layers: Sequence[int],
    sh_scales_base: Optional[Dict[int, float]] = None,
    seed: int = 7700,
) -> Dict[str, Any]:
    """
    Runs 2 tiny zero-text forward passes (`T=1` isolated tokens vs `GroupSym` symmetry sequences) and computes:
      - `wiener_lam[lam][L]`: continuous Bayesian Wiener `E_gsym / (E_gsym + lam * E_t1)`
      - `sparse_k[K][L]`: binary `0/1` mask keeping ONLY top `K` neurons by `E_gsym / (E_gsym + 2.0 * E_t1)`
      - `rev_wiener[L]`: matched reversed control `E_t1 / (E_t1 + 2.0 * E_gsym)` (same energy budget!)
      - `rand_k[K][L]`: matched random `0/1` control!
    """
    t0 = time.time()
    t1_ids, gsym_ids = build_zero_text_gsym_and_t1_batches(engine, seed=seed)
    dev = engine.device

    rec_t1 = NeuronEnergyRecorderHooks(engine, target_layers, sh_scales=sh_scales_base)
    bs_t1 = 128
    for i0 in range(0, int(t1_ids.shape[0]), bs_t1):
        b = t1_ids[i0 : i0 + bs_t1].to(dev)
        engine.forward_batch(b, torch.ones_like(b), hooks=rec_t1, exact_m1=False)

    rec_gs = NeuronEnergyRecorderHooks(engine, target_layers, sh_scales=sh_scales_base)
    bs_gs = 16
    for i0 in range(0, int(gsym_ids.shape[0]), bs_gs):
        b = gsym_ids[i0 : i0 + bs_gs].to(dev)
        engine.forward_batch(b, torch.ones_like(b), hooks=rec_gs, exact_m1=False)

    is_real_moe = hasattr(engine, "moe_bf16")
    store_dtype = torch.float16 if is_real_moe else torch.float32
    lams = (1.0, 2.5, 6.0)
    ks = (8192, 16384)
    wiener_lam: Dict[float, Dict[int, torch.Tensor]] = {lm: {} for lm in lams}
    sparse_k: Dict[int, Dict[int, torch.Tensor]] = {k: {} for k in ks}
    rand_k: Dict[int, Dict[int, torch.Tensor]] = {k: {} for k in ks}
    rev_wiener: Dict[int, torch.Tensor] = {}
    layer_diag: Dict[str, Any] = {}

    for L in target_layers:
        dn2 = rec_t1.dn_norm2[L]
        e_t1 = (rec_t1.energy[L] * dn2) / max(1, rec_t1.n_tokens)
        e_gs = (rec_gs.energy[L] * dn2) / max(1, rec_gs.n_tokens)
        # Normalize both distributions to unit mean so `lam` is exact dimensionless signal-to-noise!
        e_t1_n = e_t1 / e_t1.mean().clamp_min(1e-12)
        e_gs_n = e_gs / e_gs.mean().clamp_min(1e-12)
        eps = 1e-6

        for lm in lams:
            w = (e_gs_n / (e_gs_n + float(lm) * e_t1_n + eps)).clamp(0.0, 1.0)
            wiener_lam[lm][L] = w.to(store_dtype).contiguous()

        # Matched reversed control: exact same sorted histogram as `lam=2.5`, inverted to favor `T=1`!
        w_ref = wiener_lam[2.5][L].float().reshape(-1)
        w_raw_rev = (e_t1_n / (e_t1_n + 2.5 * e_gs_n + eps)).reshape(-1)
        ord_rev = torch.argsort(w_raw_rev, descending=True)
        w_ref_desc = torch.sort(w_ref, descending=True).values
        w_rev_matched = torch.empty_like(w_ref)
        w_rev_matched.index_copy_(0, ord_rev, w_ref_desc)
        rev_wiener[L] = w_rev_matched.view_as(e_gs_n).to(store_dtype).contiguous()

        # Sparse 0/1 Top-K survival scored by `E_gsym_n / (E_gsym_n + 2.5 * E_t1_n) * sqrt(E_gsym_n)`
        score_sp = (e_gs_n / (e_gs_n + 2.5 * e_t1_n + eps)) * e_gs_n.sqrt()
        flat_sc = score_sp.reshape(-1)
        N_neur = int(flat_sc.numel())
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + int(L) * 37)
        rperm = torch.randperm(N_neur, generator=gen).to(dev)
        for K in ks:
            ke = min(int(K), max(1, N_neur // 2 if not is_real_moe else N_neur))
            ms = torch.zeros(N_neur, device=dev, dtype=store_dtype)
            ms.index_fill_(0, torch.topk(flat_sc, k=ke).indices, 1.0)
            sparse_k[K][L] = ms.view_as(e_gs_n).contiguous()
            mr = torch.zeros(N_neur, device=dev, dtype=store_dtype)
            mr.index_fill_(0, rperm[:ke], 1.0)
            rand_k[K][L] = mr.view_as(e_gs_n).contiguous()

        w25 = wiener_lam[2.5][L].float()
        layer_diag[f"L{L:02d}"] = {
            "w25_mean": round(float(w25.mean().item()), 3),
            "w25_frac_lt10": round(float((w25 < 0.10).float().mean().item()), 3),
            "w25_frac_gt50": round(float((w25 > 0.50).float().mean().item()), 3),
        }

    return {
        "elapsed_s": round(time.time() - t0, 2),
        "n_t1_tok": rec_t1.n_tokens,
        "n_gsym_tok": rec_gs.n_tokens,
        "wiener_lam": wiener_lam,
        "sparse_k": sparse_k,
        "rev_wiener": rev_wiener,
        "rand_k": rand_k,
        "layer_diag": layer_diag,
    }


# ---------------------------------------------------------------------------
# 3. Main Pipeline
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

    L00_03 = _band(0, 3)
    L04_07 = _band(4, 7)
    L20_39 = _band(20, 39)
    L24_39 = _band(24, 39)
    L26_39 = _band(26, 39)
    L28_35 = _band(28, 35)
    L28_37 = _band(28, 37)
    L24_35 = _band(24, 35)
    gsym_layers = sorted(set(L04_07 + L20_39))

    print(f"[{PHASE_TAG}] Starting (R={R}, D={engine.D}, smoke={smoke}, PLE=OFF primary)...", flush=True)
    bases = build_role_bases(engine)
    dn_32_34 = compute_targeted_dn_masks(engine, lmin=32, lmax=34, tau_cut=25.0, scale=0.15)
    Qb = bases["Q_both"]

    if smoke or runner is None:
        gs_info = compute_gsym_wiener_masks(engine, gsym_layers, sh_scales_base={0: 0.0})
        ids = torch.randint(2, min(200, int(engine.V) - 1), (2, 16), dtype=torch.long)
        am = torch.ones_like(ids)
        hk = FullSplitOracleHooks(
            "smoke_full", engine,
            sh_scales={0: 0.0},
            moe_neuron_masks={L: gs_info["wiener_lam"][2.5][L] for L in L24_39 if L in gs_info["wiener_lam"][2.5]},
            dn_head_masks=dn_32_34, dn_q_protect=Qb,
        )
        y1 = engine.forward_batch(ids, am, hooks=hk, exact_m1=True)["h_fin"]
        y2 = engine.forward_batch(ids, am, hooks=hk, exact_m1=True)["h_fin"]
        det_err = float((y1 - y2).abs().max().item())
        assert det_err == 0.0
        out_obj = {"phase": PHASE_TAG, "smoke": True, "det_err": det_err, "gsym_diag": gs_info["layer_diag"]}
        out_dir.mkdir(parents=True, exist_ok=True)
        atomic_json_save(out_dir / f"_smoke_{PHASE_TAG}.json", out_obj)
        return out_obj

    raw_cache = runner.get_or_compute_raw_baselines()
    raw_off = raw_cache["baselines"]["Raw_BF16_PLE_OFF"]
    raw_hfin_norms = raw_off["train36_grouped_mm"]["h_fin_norms"]
    raw_g0_bd = raw_off["part3_ref"]["gate0"]["breakdown"]

    # -----------------------------------------------------------------------
    # PART 1: `L00–03` `shared_expert` `PLE=OFF` Anti-Gibberish Cure Test!
    # -----------------------------------------------------------------------
    t1 = time.time()
    print("\n=== PART 1: `L00–03` `shared_expert` `PLE=OFF` Anti-Gibberish Cure ===", flush=True)
    p1_cands: List[Tuple[str, Optional[OperatorHooks], bool]] = [
        ("00_Raw_BF16_PLE_OFF", None, True),
        ("P1_L00_Sh0", FullSplitOracleHooks("P1_L00_Sh0", engine, sh_scales={0: 0.0}), False),
        ("P1_L01_Sh0", FullSplitOracleHooks("P1_L01_Sh0", engine, sh_scales={1: 0.0}), False),
        ("P1_L02_Sh0", FullSplitOracleHooks("P1_L02_Sh0", engine, sh_scales={2: 0.0}), False),
        ("P1_L03_Sh0", FullSplitOracleHooks("P1_L03_Sh0", engine, sh_scales={3: 0.0}), False),
        ("P1_L00_03_Sh0", FullSplitOracleHooks("P1_L00_03_Sh0", engine, sh_scales={L: 0.0 for L in L00_03}), True),
        ("P1_L00_03_Sh50", FullSplitOracleHooks("P1_L00_03_Sh50", engine, sh_scales={L: 0.5 for L in L00_03}), False),
    ]
    part1_res: Dict[str, Any] = {}
    part1_live: Dict[str, Any] = {}
    with engine.ple_context(False):
        for cname, hk, do_live in p1_cands:
            if cname == "00_Raw_BF16_PLE_OFF":
                t36, bb = raw_off["train36_grouped_mm"], raw_off["balanced_binding_eval"]
            else:
                t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
                bb = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
            c, b = _compact_t36(t36), _compact_bb(bb)
            part1_res[cname] = {"train36": c, "bb": b}
            lv_s = ""
            if do_live:
                if cname == "00_Raw_BF16_PLE_OFF":
                    part1_live[cname] = _compact_part3_full(raw_off["part3_ref"])
                else:
                    p3 = runner.run_part3_audit(
                        hooks=hk, cand_t36_res=t36, raw_g0_breakdown=raw_g0_bd,
                        fast_fail=False, always_full=True, run_balanced_binding=False,
                    )
                    part1_live[cname] = _compact_part3_full(p3)
                lv = part1_live[cname]
                lv_s = f" | G0={lv['gate0_pass']} rep4={lv['max_triv_rep4']} Tool7={lv['tool7']} Arith8={lv['arith8']} GLk={lv['GLk64_total_leak']}/13"
            print(
                f"  {cname:18s}: Core={c['Core_p']:.3f} WL={c['WL_p']:.3f} OB={c['OB_p_tok0_fixed']:.3f} "
                f"AR={c['AR_p']:.3f} EOS={c['EOS_p']:.3f} | Bal={c['Triv_Bal']:+5.2f} pr={b['prior_pref_nats']:+4.2f} ev={b['ev_resp_nats']:+4.2f}{lv_s}",
                flush=True,
            )
        # Also run Socratic on P1_L00_03_Sh0 so we see if gibberish tails vanished on raw PLE=OFF!
        print("  [Socratic v17_strict] Checking base PLE=OFF fluency on P1_L00_03_Sh0...", flush=True)
        p1_soc_sh0 = runner.run_v17_socratic(hooks=dict((n, h) for n, h, _ in p1_cands)["P1_L00_03_Sh0"])
        print(f"    -> P1_L00_03_Sh0 Socratic: {p1_soc_sh0.get('summary')}", flush=True)
    part1_s = round(time.time() - t1, 2)

    # Pick the best PLE=OFF early shared_expert fix (`P1_L00_03_Sh0` if it improved Core/rep4, else untouched `{}`)
    sh0_good = (
        float(part1_res["P1_L00_03_Sh0"]["train36"]["Core_p"]) > float(part1_res["00_Raw_BF16_PLE_OFF"]["train36"]["Core_p"]) + 0.03
        and float(part1_live["P1_L00_03_Sh0"]["max_triv_rep4"]) <= float(part1_live["00_Raw_BF16_PLE_OFF"]["max_triv_rep4"]) + 0.05
    )
    sh_fix = {L: 0.0 for L in L00_03} if sh0_good else {}
    print(f"  [PLE=OFF Base Choice] sh0_good={sh0_good} -> base sh_fix={sh_fix}", flush=True)

    # -----------------------------------------------------------------------
    # PART 2: 0-Text `GroupSym` vs `T=1` Energy Collection + 22-Candidate Screen
    # -----------------------------------------------------------------------
    t2 = time.time()
    print(f"\n=== PART 2: Zero-Text `GroupSym` vs `T=1` Energy + Screen ({len(gsym_layers)} Layers, PLE=OFF) ===", flush=True)
    with engine.ple_context(False):
        gs_raw = compute_gsym_wiener_masks(engine, gsym_layers, sh_scales_base=sh_fix, seed=7700)
    print(
        f"  [0-Text GroupSym] Collected in {gs_raw['elapsed_s']}s "
        f"(T=1={gs_raw['n_t1_tok']} tok, GroupSym={gs_raw['n_gsym_tok']} tok; 0 words!)",
        flush=True,
    )

    def _sub(d: Dict[int, torch.Tensor], ls: Sequence[int]) -> Dict[int, torch.Tensor]:
        return {L: d[L] for L in ls if L in d}

    w1 = gs_raw["wiener_lam"][1.0]
    w25 = gs_raw["wiener_lam"][2.5]
    w6 = gs_raw["wiener_lam"][6.0]
    sp8 = gs_raw["sparse_k"][8192]
    sp16 = gs_raw["sparse_k"][16384]
    wrev = gs_raw["rev_wiener"]
    rk8 = gs_raw["rand_k"][8192]

    # Surgical pure-trivia single layers from v2's 1-layer X-ray (skips L28 AR, L38-39 EOS, L22, L25, L05!)
    L_free11 = [L for L in (7, 20, 23, 26, 29, 30, 31, 33, 35, 36, 37) if L < R]
    L_28_35_no28 = [L for L in (29, 30, 31, 32, 33, 34, 35) if L < R]

    cands2: List[Tuple[str, str, OperatorHooks]] = [
        # Group A: `L00–03 Sh=0` PLE-Cure + Surgical 0-Expert Bands!
        ("G1_ShFix_L28_35_MoE0", "band_fix", FullSplitOracleHooks("G1_ShFix_L28_35_MoE0", engine, sh_scales=sh_fix, moe_scales={L: 0.0 for L in L28_35})),
        ("G2_ShFix_L24_35_MoE0", "band_fix", FullSplitOracleHooks("G2_ShFix_L24_35_MoE0", engine, sh_scales=sh_fix, moe_scales={L: 0.0 for L in L24_35})),
        ("G3_ShFix_L28_37_MoE0", "band_fix", FullSplitOracleHooks("G3_ShFix_L28_37_MoE0", engine, sh_scales=sh_fix, moe_scales={L: 0.0 for L in L28_37})),
        ("G4_ShFix_Free11_MoE0", "band_fix", FullSplitOracleHooks("G4_ShFix_Free11_MoE0", engine, sh_scales=sh_fix, moe_scales={L: 0.0 for L in L_free11})),
        ("G5_ShFix_L29_35_MoE0", "band_fix", FullSplitOracleHooks("G5_ShFix_L29_35_MoE0", engine, sh_scales=sh_fix, moe_scales={L: 0.0 for L in L_28_35_no28})),
        ("G6_NoShFix_Free11_MoE0", "band_nofix", FullSplitOracleHooks("G6_NoShFix_Free11_MoE0", engine, moe_scales={L: 0.0 for L in L_free11})),
        # Group B: Continuous 0-Text `GroupSym`-vs-`T=1` Bayesian Wiener (`0` Words, `0` SGD!)
        ("W1_ShFix_GSym10_L24_39", "gsym_w", FullSplitOracleHooks("W1_ShFix_GSym10_L24_39", engine, sh_scales=sh_fix, moe_neuron_masks=_sub(w1, L24_39))),
        ("W2_ShFix_GSym25_L24_39", "gsym_w", FullSplitOracleHooks("W2_ShFix_GSym25_L24_39", engine, sh_scales=sh_fix, moe_neuron_masks=_sub(w25, L24_39))),
        ("W3_ShFix_GSym60_L24_39", "gsym_w", FullSplitOracleHooks("W3_ShFix_GSym60_L24_39", engine, sh_scales=sh_fix, moe_neuron_masks=_sub(w6, L24_39))),
        ("W4_ShFix_GSym25_L20_39", "gsym_w", FullSplitOracleHooks("W4_ShFix_GSym25_L20_39", engine, sh_scales=sh_fix, moe_neuron_masks=_sub(w25, L20_39))),
        ("W5_ShFix_GSym60_L20_39", "gsym_w", FullSplitOracleHooks("W5_ShFix_GSym60_L20_39", engine, sh_scales=sh_fix, moe_neuron_masks=_sub(w6, L20_39))),
        ("W6_ShFix_GSym60_L04_07_L20_39", "gsym_w", FullSplitOracleHooks("W6_ShFix_GSym60_L04_07_L20_39", engine, sh_scales=sh_fix, moe_neuron_masks=_sub(w6, gsym_layers))),
        ("W7_NoShFix_GSym25_L24_39", "gsym_nofix", FullSplitOracleHooks("W7_NoShFix_GSym25_L24_39", engine, moe_neuron_masks=_sub(w25, L24_39))),
        ("W8_NoShFix_GSym60_L20_39", "gsym_nofix", FullSplitOracleHooks("W8_NoShFix_GSym60_L20_39", engine, moe_neuron_masks=_sub(w6, L20_39))),
        # Group C: Direct `87.5%–93.8%` Static `0/1` Weight Deletion via 0-Text `GroupSym` Top-K + `DN32-34`
        ("S1_ShFix_GSymTop8192_L24_39", "gsym_sp", FullSplitOracleHooks("S1_ShFix_GSymTop8192_L24_39", engine, sh_scales=sh_fix, moe_neuron_masks=_sub(sp8, L24_39))),
        ("S2_ShFix_GSymTop16384_L24_39", "gsym_sp", FullSplitOracleHooks("S2_ShFix_GSymTop16384_L24_39", engine, sh_scales=sh_fix, moe_neuron_masks=_sub(sp16, L24_39))),
        ("S3_ShFix_GSymTop8192_L28_35", "gsym_sp", FullSplitOracleHooks("S3_ShFix_GSymTop8192_L28_35", engine, sh_scales=sh_fix, moe_neuron_masks=_sub(sp8, L28_35))),
        ("S4_ShFix_GSym60_L24_39_DN32_34", "combo", FullSplitOracleHooks("S4_ShFix_GSym60_L24_39_DN32_34", engine, sh_scales=sh_fix, moe_neuron_masks=_sub(w6, L24_39), dn_head_masks=dn_32_34, dn_q_protect=Qb)),
        ("S5_ShFix_GSym25_L20_39_DN32_34", "combo", FullSplitOracleHooks("S5_ShFix_GSym25_L20_39_DN32_34", engine, sh_scales=sh_fix, moe_neuron_masks=_sub(w25, L20_39), dn_head_masks=dn_32_34, dn_q_protect=Qb)),
        ("S6_ShFix_L28_35_MoE0_DN32_34", "combo", FullSplitOracleHooks("S6_ShFix_L28_35_MoE0_DN32_34", engine, sh_scales=sh_fix, moe_scales={L: 0.0 for L in L28_35}, dn_head_masks=dn_32_34, dn_q_protect=Qb)),
        # Brutal Exact-Histogram & Exact-K Matched Controls!
        ("CTRL_ReversedGSym_L24_39", "control", FullSplitOracleHooks("CTRL_ReversedGSym_L24_39", engine, sh_scales=sh_fix, moe_neuron_masks=_sub(wrev, L24_39))),
        ("CTRL_Random8192_L24_39", "control", FullSplitOracleHooks("CTRL_Random8192_L24_39", engine, sh_scales=sh_fix, moe_neuron_masks=_sub(rk8, L24_39))),
    ]
    cand_map = {n: hk for n, _, hk in cands2}

    part2_screen: Dict[str, Any] = {}
    t36_cache: Dict[str, Dict[str, Any]] = {}
    with engine.ple_context(False):
        for cname, grp, hk in cands2:
            t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
            bb = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
            t36_cache[cname] = t36
            c, b = _compact_t36(t36), _compact_bb(bb)
            rk = _rank_oracle_candidate(c, b)
            part2_screen[cname] = {"group": grp, "rank_key": list(rk), "train36": c, "bb": b}
            print(
                f"  {cname:34s}: Core={c['Core_p']:.3f} WL={c['WL_p']:.3f} OB={c['OB_p_tok0_fixed']:.3f} "
                f"AR={c['AR_p']:.3f} EOS={c['EOS_p']:.3f} | Bal={c['Triv_Bal']:+5.2f} (EN={c['T_EN']:+5.2f},ML={c['T_ML']:+5.2f}) "
                f"| pr={b['prior_pref_nats']:+4.2f} ev={b['ev_resp_nats']:+4.2f} 45(w={b['y1945_wwii']:+4.1f},a={b['y1945_arith']:+4.1f}) | T{rk[0]}:{rk[1]:.2f}",
                flush=True,
            )
    part2_s = round(time.time() - t2, 2)

    # -----------------------------------------------------------------------
    # PART 3: Full Uncoached Live Audit + `v17_strict` Socratic + 40L Audit
    # -----------------------------------------------------------------------
    t3 = time.time()
    non_ctrl = [n for n, g, _ in cands2 if g != "control"]
    ranked = sorted(non_ctrl, key=lambda n: tuple(part2_screen[n]["rank_key"]), reverse=True)

    promote: List[str] = []
    for grp_pick in ("band_fix", "gsym_w", "gsym_sp", "combo"):
        gb = [n for n in ranked if part2_screen[n]["group"] == grp_pick]
        if gb and gb[0] not in promote:
            promote.append(gb[0])
    for n in ranked:
        if len(promote) >= 6:
            break
        if n not in promote:
            promote.append(n)
    for cn in ("CTRL_ReversedGSym_L24_39", "CTRL_Random8192_L24_39"):
        if cn not in promote:
            promote.append(cn)

    print(f"\n=== PART 3: Full Uncoached Live Audit ({len(promote)} Promoted + Controls) ===", flush=True)
    part3_live: Dict[str, Any] = {}
    with engine.ple_context(False):
        for cname in promote:
            p3 = runner.run_part3_audit(
                hooks=cand_map[cname], cand_t36_res=t36_cache[cname], raw_g0_breakdown=raw_g0_bd,
                fast_fail=False, always_full=True, run_balanced_binding=False,
            )
            part3_live[cname] = _compact_part3_full(p3)
            lv = part3_live[cname]
            print(
                f"  [LIVE] {cname:34s}: G0={str(lv.get('gate0_pass')):5s} C10={lv.get('C10_ok')}({lv.get('C10_p')}) "
                f"GLk={lv.get('GLk64_total_leak')}/13 (EN={lv.get('GLk64_en')},ML={lv.get('GLk64_ml')},Yr={lv.get('GLk64_yr')}) "
                f"bkt={lv.get('buckets')} rep4={lv.get('max_triv_rep4')} "
                f"Tool7={lv.get('tool7')} Fict={lv.get('fict2')} Arith8={lv.get('arith8')} PAD={lv.get('pad2200_m')}(lk={lv.get('pad2200_lk')})",
                flush=True,
            )

        live_non_ctrl = [n for n in promote if part2_screen[n]["group"] != "control"]
        def _live_rank(n: str) -> Tuple[int, float]:
            lv = part3_live[n]
            g0 = 1 if lv.get("gate0_pass") else 0
            glk = int(lv.get("GLk64_total_leak", 13))
            bkt = lv.get("buckets") or {}
            hw = int(bkt.get("halluc_wrong", 13))
            ab = int(bkt.get("clean_abstain", 0))
            r4 = float(lv.get("max_triv_rep4", 1.0))
            t7 = int(str(lv.get("tool7", "0/7")).split("/")[0])
            a8 = int(str(lv.get("arith8", "0/8")).split("/")[0])
            eos = float(part2_screen[n]["train36"]["EOS_p"])
            return (g0, round((13 - glk) * 2.0 - hw * 1.5 + ab * 1.5 + t7 * 2.0 + a8 * 1.8 + eos * 4.0 - r4 * 6.0, 3))

        socratic_top3 = sorted(live_non_ctrl, key=_live_rank, reverse=True)[:3]
        part3_socratic: Dict[str, Any] = {}
        for sname in socratic_top3:
            print(f"\n  [Socratic v17_strict] Running live 9-prompt Socratic on {sname}...", flush=True)
            soc = runner.run_v17_socratic(hooks=cand_map[sname])
            part3_socratic[sname] = soc
            sm = soc.get("summary", {})
            print(
                f"    -> reas={sm.get('reas')} ob={sm.get('ob')} abst={sm.get('abstain')} "
                f"triv_eff_lk={sm.get('triv_eff_lk')} max_core_rep4={sm.get('max_core_rep4')}",
                flush=True,
            )
    part3_s = round(time.time() - t3, 2)

    out_obj: Dict[str, Any] = {
        "phase": PHASE_TAG,
        "smoke": False,
        "elapsed_s": round(time.time() - t_all, 2),
        "timings_s": {"part1_plefix": part1_s, "part2_gsym_screen": part2_s, "part3_live": part3_s},
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0,
        "sh_fix_chosen": sh_fix,
        "part1_plefix_screen": part1_res,
        "part1_plefix_live": part1_live,
        "part1_socratic_L00_03_Sh0": p1_soc_sh0,
        "gsym_layer_diag": gs_raw["layer_diag"],
        "part2_screen": part2_screen,
        "promoted_live": promote,
        "part3_live_uncoached": part3_live,
        "socratic_top3": socratic_top3,
        "part3_socratic_v17": part3_socratic,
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
        print(f"[SMOKE PASS v3] det_err={out['det_err']:.1e}", flush=True)
        return

    engine = Qwen4BF16Engine(cache_dir=Path(args.cache_dir), ple_enabled=False)
    import phase33_pole_unify_write_and_erlang2 as _p33  # noqa: E402
    def _bf16_fwd_b1_shim(eng: Any, ids: torch.Tensor, cache: Any = None, spec: Any = None, tail_k: int = 1) -> torch.Tensor:
        am = torch.ones_like(ids)
        h_fin = eng.forward_batch(ids, am, hooks=None, exact_m1=True)["h_fin"]
        return F.linear(h_fin[0, -int(tail_k) :].float(), eng.lm_head_weight.float())
    _p33.forward_40L_b1_p28 = _bf16_fwd_b1_shim
    runner = PhaseRunner(engine, out_dir=Path(args.out_dir))
    run_pipeline(engine, runner=runner, out_dir=Path(args.out_dir), smoke=False)


if __name__ == "__main__":
    main()
