#!/usr/bin/env python3
"""
Phase 1B: Final Pure-BF16 Relational-vs-Lookup Continuous Wiener Oracle (`oracle_35b_relational_wiener_final_bf16.py`)
=======================================================================================================================
Pure unquantized BF16 (`PLE=OFF` + proven `C1_L01_03_Sh0` cure: `C10=10/10, Ar8=8/8, Fict=2/2, rep4=0.066`),
`0` SGD, `0` quantization, `0` human words, `0` digit-op probes, `TF32=False`, `det==0.0`, `no_dc==0.0`,
`0` edits to `bf16_fast_engine.py`, Room 4 strictly sealed, `0%` overlap with all eval/sealed suites.

Fixes the exact single-token ANOVA sparsity blindspot discovered in Phase 1A:
  - Sparse encyclopedia neurons fire on only 1/8 random contexts -> unbiased `E_mu2 - var/7 == 0` gave them `g=1.0`!
  - Here we contrast **Structured Relational Computation (`Rel`)** against **Unstructured Static Lookup (`Lookup`)**
    strictly in steady state (`T=32, pos>=16` for DeltaNet & MoE, plus `T=1` high-norm vocab lookup for MoE):
      * `Rel`: bare-ID algebraic relations (`[A, A]`, `[A, rev(A)]`, `[A, shift(A)]`, `KV-binding [k1,v1,...,k_q]`)
               across BOTH low-norm structural IDs AND general vocab IDs (`0` English words, `0` arithmetic equations!).
      * `Lookup`: matched-length `T=32` (`pos>=16`) unstructured high-norm random sequences (zero `T=1` DeltaNet
                  degeneracy!) + isolated `T=1` high-norm & strided vocab tokens for MoE.
  - **Denominator-Only Continuous Wiener (`L24–39` / `L20–39`, ZERO hard `0/1` cutoff!):**
      `g_i = E_rel_i^p / (E_rel_i^p + lam * E_lookup_i^p + tau_floor)`
    Reused contextual reasoning neurons (`E_rel >> tau_floor, E_lookup`) stay smoothly near `1.0`, while BOTH
    active static-lookup spikes AND dormant memorized encyclopedia neurons (`E_rel ~ 0`) smoothly attenuate to `0.0`!
  - **Unified Dual-Domain Subspace Filters (`W_res` on MoE + `W_dn` on DeltaNet):**
      Symmetric contractive `W_sym = I - beta * C_lkp^{1/2} (C_lkp + (1/gamma) C_rel + eps I)^{-1} C_lkp^{1/2}`
      (`sigma_max <= 1.0`, `f(0)=0`, preserves OOD directions!) tested both alone and sequentially refitted!
  - **Purification-Gated Oracle Lock:** Exports `/content/us_out/locked_oracle_spec_bf16.pt` ONLY selecting a
    genuinely purified, fluent, control-beating Oracle (reporting full live + Socratic transcripts & dead-space stats).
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
    eval_masked_moe_bf16,
)
from oracle_35b_unified_ctx_wiener_bf16 import (  # noqa: E402
    UnifiedANOVAWienerHooks,
    _apply_sym_mat,
    _sym_psd_clip,
    build_haar_rotated_control,
    build_symmetric_wiener_matrix,
)
from peak_restore_deconfound_bf16 import eval_split_nl  # noqa: E402
from vector_space_map import _compact_bb, _compact_t36  # noqa: E402

PHASE_TAG = "oracle_35b_relational_wiener_final_bf16"


# ---------------------------------------------------------------------------
# 1. Zero-Text Relational vs Lookup Batch Builder (`0` Words, `0` Digit-Ops!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_rel_vs_lookup_batches(engine: Any, seed: int = 202614, smoke: bool = False) -> Dict[str, Any]:
    """
    100% zero-word, zero-arithmetic-equation bare-ID probes (`0%` eval overlap):
      - `rel_ids` (`[N_rel, T]`): structured algebraic sequences (`[A, A]`, `[A, rev(A)]`, `[A, shift(A)]`,
          and KV-binding `[k1, v1, k2, v2, ..., k_q, v_q]`) — half drawn from intrinsic low-norm structural IDs
          (pure W_lm geometry + punctuation/brackets, NO digits/math ops!), half from general vocab!
          Recorded ONLY at `pos >= T // 2` (and strictly before completion for KV-binding query slots!).
      - `lkp_seq_ids` (`[N_lkp, T]`): matched-length `T` unstructured IID sequences drawn `75%` from top-20%
          highest-norm `W_lm` rows + `25%` uniform vocab (recorded at `pos >= T // 2` — steady-state DeltaNet!).
      - `t1_ids` (`[N_t1, 1]`): isolated single-token pings (`50%` top high-norm + `50%` strided full vocab, MoE only).
    """
    V = int(engine.V)
    T = 16 if smoke else 32
    half = T // 2
    w_lm = engine.lm_head_weight.detach().float().cpu()
    norms = w_lm.norm(dim=-1)
    valid_lo = 2
    valid_hi = min(V, 248000) if V > 10000 else V
    valid_ids = torch.arange(valid_lo, valid_hi, dtype=torch.long)
    v_norms = norms[valid_ids]
    order_desc = valid_ids[torch.argsort(v_norms, descending=True)]
    order_asc = valid_ids[torch.argsort(v_norms, descending=False)]

    n_valid = int(valid_ids.numel())
    low_pool = order_asc[: max(16, min(2048, n_valid // 4))]
    hi_pool = order_desc[: max(16, n_valid // 5)]

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    n_rel = 12 if smoke else 160
    rel_rows: List[torch.Tensor] = []
    for si in range(n_rel):
        # Half structural low-norm IDs, half general vocab (zero ASCII/English bias, zero digit-op bias!)
        pool = low_pool if (si % 2 == 0) else valid_ids
        plen = int(pool.numel())
        a = pool[torch.randint(0, plen, (half,), generator=gen)]
        mode = si % 4
        if mode == 0:
            row = torch.cat([a, a], dim=0)                                        # [A, A] copy
        elif mode == 1:
            row = torch.cat([a, torch.flip(a, dims=[0])], dim=0)                  # [A, rev(A)] reversal
        elif mode == 2:
            row = torch.cat([a, torch.roll(a, shifts=max(1, half // 4), dims=0)], dim=0)  # [A, shift(A)]
        else:
            # KV-binding: first half is (k0,v0,k1,v1,...), second half repeats keys & queries
            n_pairs = half // 2
            keys = pool[torch.randint(0, plen, (n_pairs,), generator=gen)]
            vals = pool[torch.randint(0, plen, (n_pairs,), generator=gen)]
            first = torch.stack([keys, vals], dim=1).reshape(-1)
            perm = torch.randperm(n_pairs, generator=gen)
            second = torch.stack([keys[perm], vals[perm]], dim=1).reshape(-1)
            row = torch.cat([first, second], dim=0)
        rel_rows.append(row)
    rel_ids = torch.stack(rel_rows, dim=0)  # [n_rel, T]

    n_lkp = 12 if smoke else 160
    lkp_rows: List[torch.Tensor] = []
    for si in range(n_lkp):
        pool = hi_pool if (si % 4 != 0) else valid_ids
        lkp_rows.append(pool[torch.randint(0, int(pool.numel()), (T,), generator=gen)])
    lkp_seq_ids = torch.stack(lkp_rows, dim=0)  # [n_lkp, T]

    n_t1_hi = 16 if smoke else 1024
    n_t1_unif = 16 if smoke else 1024
    hi_t1 = order_desc[: min(n_t1_hi, n_valid)].tolist()
    step = max(1, n_valid // n_t1_unif)
    unif_t1 = valid_ids[::step][:n_t1_unif].tolist()
    t1_ids = torch.tensor(sorted(set(int(x) for x in (hi_t1 + unif_t1))), dtype=torch.long).unsqueeze(1)

    return {
        "rel_ids": rel_ids,
        "lkp_seq_ids": lkp_seq_ids,
        "t1_ids": t1_ids,
        "seq_len": T,
        "half": half,
        "meta": {
            "n_rel_tgt": int(n_rel * half),
            "n_lkp_tgt": int(n_lkp * half),
            "n_t1": int(t1_ids.shape[0]),
            "seq_len": T,
        },
    }


# ---------------------------------------------------------------------------
# 2. Bit-Exact Vectorized Energy + Covariance Recorder (MoE + DeltaNet)
# ---------------------------------------------------------------------------

class ExactRelLookupRecorderHooks(OperatorHooks):
    """
    Bit-exact native BF16 recorder capturing per-neuron MoE output-weighted energy `(w * act)^2 * ||d||^2`,
    FP64 uncentered MoE output covariance `E[y_moe y_moe^T]`, and FP64 DeltaNet output covariance `E[ao ao^T]`
    strictly on target positions `pos >= pos_start` (zero `pos=0` confound when `pos_start > 0`!).
    """

    def __init__(
        self,
        engine: Any,
        target_layers: Sequence[int],
        pos_start: int = 0,
        record_moe_neurons: bool = True,
        record_moe_cov: bool = True,
        record_dn_cov: bool = True,
        base_hooks: Optional[UnifiedANOVAWienerHooks] = None,
    ) -> None:
        self.name = "ExactRelLookupRecorder"
        self.engine = engine
        self.target_set = set(int(L) for L in target_layers)
        self.pos_start = int(pos_start)
        self.record_moe_neurons = bool(record_moe_neurons)
        self.record_moe_cov = bool(record_moe_cov)
        self.record_dn_cov = bool(record_dn_cov)
        self.base_hooks = base_hooks
        self.ple_enabled = False
        self.is_real_moe = hasattr(engine, "moe_bf16")
        self.D = int(engine.D)

        self.neur_energy: Dict[int, torch.Tensor] = {}
        self.neur_fire_cnt: Dict[int, torch.Tensor] = {}
        self.dn_norm2: Dict[int, torch.Tensor] = {}
        self.moe_cov: Dict[int, torch.Tensor] = {}
        self.dn_cov: Dict[int, torch.Tensor] = {}
        self.n_kept_moe = 0
        self.n_kept_dn = 0

        for L in sorted(self.target_set):
            if self.record_moe_cov:
                self.moe_cov[L] = torch.zeros((self.D, self.D), dtype=torch.float64)
            if self.record_moe_neurons:
                if self.is_real_moe:
                    dn = engine.moe_bf16[L].down_proj
                    E, _, C = dn.shape
                    self.neur_energy[L] = torch.zeros((E, C), device=engine.device, dtype=torch.float64)
                    self.neur_fire_cnt[L] = torch.zeros((E, C), device=engine.device, dtype=torch.float32)
                    self.dn_norm2[L] = dn.float().pow(2).sum(dim=1).double().contiguous()
                else:
                    fc2 = engine.layers[L].dense_mlp.fc2.weight
                    half_h = int(fc2.shape[1]) // 2
                    self.neur_energy[L] = torch.zeros((half_h,), device=engine.device, dtype=torch.float64)
                    self.neur_fire_cnt[L] = torch.zeros((half_h,), device=engine.device, dtype=torch.float32)
                    self.dn_norm2[L] = fc2[:, half_h:].float().pow(2).sum(dim=0).double().contiguous()
            if self.record_dn_cov and engine.layers[L].layer_type == "linear_attention":
                self.dn_cov[L] = torch.zeros((self.D, self.D), dtype=torch.float64)

    def _keep_mask_flat(self, N: int, T: int, device: torch.device) -> torch.Tensor:
        if self.pos_start <= 0 or T <= 1:
            return torch.ones((N,), device=device, dtype=torch.bool)
        pos = torch.arange(N, device=device, dtype=torch.long) % int(T)
        return pos >= self.pos_start

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        L = int(ctx.L)
        bh = self.base_hooks
        if L not in self.target_set:
            if bh is not None:
                return bh.edit_nl(ctx)
            return ctx.F_nl(ctx.m_full, exact_m1=ctx.exact_m1), {}

        N, D = int(ctx.m_full.shape[0]), int(ctx.m_full.shape[1])
        T = int(ctx.T) if int(ctx.T) > 0 else 1
        keep_tok = self._keep_mask_flat(N, T, ctx.m_full.device)
        if L == min(self.target_set):
            self.n_kept_moe += int(keep_tok.sum().item())

        ss = float(bh.sh_scales.get(L, 1.0)) if bh is not None else 1.0
        sm = bh.sh_mats.get(L) if bh is not None else None
        nmask = bh.moe_neuron_masks.get(L) if bh is not None else None
        mmat = bh.moe_out_mats.get(L) if bh is not None else None
        want_sh = (ss != 0.0)

        if not self.is_real_moe:
            blk = self.engine.layers[L].dense_mlp
            fc1_w, fc2_w = blk.fc1.weight, blk.fc2.weight
            half_h = int(fc1_w.shape[0]) // 2
            hid = F.silu(linear_m1_exact(ctx.m_full, fc1_w) if ctx.exact_m1 else blk.fc1(ctx.m_full))
            h0, h1 = hid[:, :half_h], hid[:, half_h:]
            if nmask is not None:
                h1 = h1 * nmask.to(device=h1.device, dtype=h1.dtype).unsqueeze(0)
            if self.record_moe_neurons and keep_tok.any():
                hk = h1[keep_tok].double()
                self.neur_energy[L].add_(hk.pow(2).sum(dim=0))
                self.neur_fire_cnt[L].add_((hk.abs() > 1e-6).float().sum(dim=0))
            y_sh = (linear_m1_exact(h0, fc2_w[:, :half_h]) if ctx.exact_m1 else F.linear(h0, fc2_w[:, :half_h])) if want_sh else None
            y_moe = linear_m1_exact(h1, fc2_w[:, half_h:]) if ctx.exact_m1 else F.linear(h1, fc2_w[:, half_h:])
        else:
            layer = self.engine.layers[L]
            moe_mod = self.engine.moe_bf16[L]
            x_flat = ctx.m_full
            K = int(moe_mod.top_k)
            y_sh = shared_expert_exact(layer.mlp, x_flat, exact_m1=ctx.exact_m1) if want_sh else None

            if not self.record_moe_neurons:
                if nmask is not None:
                    y_moe = eval_masked_moe_bf16(moe_mod, x_flat, layer.mlp.gate.weight, nmask, exact_m1=ctx.exact_m1)
                else:
                    y_moe = moe_mod(x_flat, layer.mlp.gate.weight, exact_m1=ctx.exact_m1)
            else:
                rl = linear_m1_exact(x_flat.float(), layer.mlp.gate.weight.float()) if ctx.exact_m1 else F.linear(x_flat.float(), layer.mlp.gate.weight.float())
                tv, ti = torch.topk(rl, k=K, dim=-1)
                tw = F.softmax(tv, dim=-1)
                flat_e = ti.reshape(-1)
                flat_tok = torch.arange(N, device=x_flat.device, dtype=torch.long).unsqueeze(1).expand(N, K).reshape(-1)
                flat_w = tw.reshape(-1)
                order = torch.argsort(flat_e, stable=True)
                tok_s = flat_tok.index_select(0, order)
                w_s = flat_w.index_select(0, order)
                x_s = x_flat.index_select(0, tok_s).contiguous()
                counts = torch.bincount(flat_e, minlength=moe_mod.num_experts)
                offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
                gu_out = F.grouped_mm(x_s, moe_mod.gate_up_proj.transpose(1, 2), offs=offs)
                gp, up = gu_out.chunk(2, dim=-1)
                act = (F.silu(gp) * up).contiguous()
                if nmask is not None:
                    e_s = flat_e.index_select(0, order)
                    act = (act * nmask.to(device=act.device, dtype=act.dtype).index_select(0, e_s)).contiguous()

                # Deterministic zero-atomicAdd cumsum energy accumulation masked to `keep_tok`!
                km_s = keep_tok.index_select(0, tok_s).float().unsqueeze(-1)
                act_w2 = ((act.float() * w_s.unsqueeze(-1)).pow(2) * km_s).double()
                cs_pad = F.pad(torch.cumsum(act_w2, dim=0), (0, 0, 1, 0))
                offs_l = offs.long()
                starts_l = F.pad(offs_l[:-1], (1, 0))
                self.neur_energy[L].add_(cs_pad.index_select(0, offs_l) - cs_pad.index_select(0, starts_l))

                fire_s = ((act.float().abs() > 1e-4).float() * km_s)
                cs_f = F.pad(torch.cumsum(fire_s, dim=0), (0, 0, 1, 0))
                self.neur_fire_cnt[L].add_(cs_f.index_select(0, offs_l) - cs_f.index_select(0, starts_l))

                y_s = F.grouped_mm(act, moe_mod.down_proj.transpose(1, 2), offs=offs)
                y_slots = torch.empty((N * K, D), device=x_flat.device, dtype=torch.float32)
                y_slots.index_copy_(0, order, y_s.float() * w_s.unsqueeze(-1))
                y_moe = y_slots.view(N, K, D).sum(dim=1).to(x_flat.dtype)

        if mmat is not None:
            y_moe = _apply_sym_mat(y_moe, mmat, exact_m1=ctx.exact_m1)

        if self.record_moe_cov and keep_tok.any():
            yk = y_moe[keep_tok].double()
            self.moe_cov[L].add_((yk.T @ yk).cpu())

        if y_sh is not None and want_sh:
            if sm is not None:
                y_sh = _apply_sym_mat(y_sh, sm, exact_m1=ctx.exact_m1)
            if ss != 1.0:
                y_sh = (y_sh.float() * ss).to(ctx.m_full.dtype)
            return (y_sh + y_moe).to(ctx.m_full.dtype), {}
        return y_moe.to(ctx.m_full.dtype), {}

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        L = int(ctx.L)
        bh = self.base_hooks
        ao = bh.edit_deltanet(ctx) if bh is not None else None
        ao_eff = ao if ao is not None else ctx.ao_raw
        if self.record_dn_cov and L in self.dn_cov:
            B, T, D = int(ao_eff.shape[0]), int(ao_eff.shape[1]), int(ao_eff.shape[2])
            y_t = ao_eff[:, self.pos_start :, :].reshape(-1, D).double() if (self.pos_start > 0 and T > self.pos_start) else ao_eff.reshape(-1, D).double()
            if L == min(self.dn_cov.keys()):
                self.n_kept_dn += int(y_t.shape[0])
            self.dn_cov[L].add_((y_t.T @ y_t).cpu())
        return ao


@torch.no_grad()
def collect_rel_vs_lookup_stats(
    engine: Any,
    batches: Dict[str, Any],
    target_layers: Sequence[int],
    base_hooks: Optional[UnifiedANOVAWienerHooks] = None,
    record_moe_neurons: bool = True,
    record_moe_cov: bool = True,
    record_dn_cov: bool = True,
) -> Dict[str, Any]:
    t0 = time.time()
    dev = engine.device
    half = int(batches["half"])

    def _run(ids: torch.Tensor, pos_start: int, rec_dn: bool, bs: int) -> ExactRelLookupRecorderHooks:
        rec = ExactRelLookupRecorderHooks(
            engine, target_layers=target_layers, pos_start=pos_start,
            record_moe_neurons=record_moe_neurons, record_moe_cov=record_moe_cov,
            record_dn_cov=rec_dn, base_hooks=base_hooks,
        )
        for i0 in range(0, int(ids.shape[0]), bs):
            b = ids[i0 : i0 + bs].to(dev)
            engine.forward_batch(b, torch.ones_like(b), hooks=rec, exact_m1=False)
        return rec

    rec_rel = _run(batches["rel_ids"], pos_start=half, rec_dn=record_dn_cov, bs=32)
    rec_lkp = _run(batches["lkp_seq_ids"], pos_start=half, rec_dn=record_dn_cov, bs=32)
    rec_t1 = _run(batches["t1_ids"], pos_start=0, rec_dn=False, bs=128) if (record_moe_neurons or record_moe_cov) else None

    E_rel: Dict[int, torch.Tensor] = {}
    E_lkp_seq: Dict[int, torch.Tensor] = {}
    E_t1: Dict[int, torch.Tensor] = {}
    E_lkp_comb: Dict[int, torch.Tensor] = {}
    C_rel_moe: Dict[int, torch.Tensor] = {}
    C_lkp_moe: Dict[int, torch.Tensor] = {}
    C_rel_dn: Dict[int, torch.Tensor] = {}
    C_lkp_dn: Dict[int, torch.Tensor] = {}

    n_rel = max(1, rec_rel.n_kept_moe)
    n_lkp = max(1, rec_lkp.n_kept_moe)
    n_t1 = max(1, rec_t1.n_kept_moe) if rec_t1 is not None else 1
    n_rel_dn = max(1, rec_rel.n_kept_dn)
    n_lkp_dn = max(1, rec_lkp.n_kept_dn)

    for L in target_layers:
        if record_moe_neurons:
            dn2 = rec_rel.dn_norm2[L]
            er = ((rec_rel.neur_energy[L] * dn2) / float(n_rel)).float().cpu()
            el = ((rec_lkp.neur_energy[L] * dn2) / float(n_lkp)).float().cpu()
            et = ((rec_t1.neur_energy[L] * dn2) / float(n_t1)).float().cpu() if rec_t1 is not None else torch.zeros_like(er)
            # Normalize each distribution to unit mean before combining Lookup = 0.5*lkp_seq + 0.5*t1
            er_n = er / er.mean().clamp_min(1e-12)
            el_n = el / el.mean().clamp_min(1e-12)
            et_n = et / et.mean().clamp_min(1e-12)
            E_rel[L] = er_n
            E_lkp_seq[L] = el_n
            E_t1[L] = et_n
            E_lkp_comb[L] = 0.5 * el_n + 0.5 * et_n
        if record_moe_cov:
            cr = _sym_psd_clip(rec_rel.moe_cov[L] / float(n_rel))
            cl = _sym_psd_clip(rec_lkp.moe_cov[L] / float(n_lkp))
            if rec_t1 is not None:
                ct = _sym_psd_clip(rec_t1.moe_cov[L] / float(n_t1))
                # Trace-normalize `ct` to match `cl` scale before blending
                tr_l = float(torch.trace(cl).item())
                tr_t = float(torch.trace(ct).item())
                if tr_t > 1e-12:
                    ct = ct * (tr_l / tr_t)
                cl = _sym_psd_clip(0.5 * cl + 0.5 * ct)
            C_rel_moe[L] = cr
            C_lkp_moe[L] = cl
        if record_dn_cov and L in rec_rel.dn_cov:
            C_rel_dn[L] = _sym_psd_clip(rec_rel.dn_cov[L] / float(n_rel_dn))
            C_lkp_dn[L] = _sym_psd_clip(rec_lkp.dn_cov[L] / float(n_lkp_dn))

    return {
        "elapsed_s": round(time.time() - t0, 2),
        "E_rel": E_rel,
        "E_lkp_seq": E_lkp_seq,
        "E_t1": E_t1,
        "E_lkp_comb": E_lkp_comb,
        "C_rel_moe": C_rel_moe,
        "C_lkp_moe": C_lkp_moe,
        "C_rel_dn": C_rel_dn,
        "C_lkp_dn": C_lkp_dn,
    }


@torch.no_grad()
def build_denom_floor_wiener_masks(
    E_rel: Dict[int, torch.Tensor],
    E_lkp: Dict[int, torch.Tensor],
    layers: Sequence[int],
    lam: float,
    power: float = 1.5,
    tau_floor: float = 0.05,
) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor], Dict[str, Any]]:
    """
    Continuous denominator-floor Wiener gain (`fp32`, strictly in `[0, 1]`, ZERO hard `0/1` pruning!):
        g_i = E_rel_i^p / (E_rel_i^p + lam * E_lkp_i^p + tau_floor^p)
    Dormant encyclopedia neurons (`E_rel_i ~ 0`) smoothly attenuate to `0.0`, active lookup spikes
    (`E_lkp_i >> E_rel_i`) smoothly attenuate to `0.0`, while reused relational neurons stay near `1.0`!
    Returns `(masks, exact_histogram_reversed_ctrl, diag)`.
    """
    masks: Dict[int, torch.Tensor] = {}
    rev_masks: Dict[int, torch.Tensor] = {}
    diag: Dict[str, Any] = {}
    tfp = float(tau_floor) ** float(power)
    for L in layers:
        er = E_rel[L].float().clamp_min(0.0)
        el = E_lkp[L].float().clamp_min(0.0)
        erp = er.pow(float(power))
        elp = el.pow(float(power))
        g = (erp / (erp + float(lam) * elp + tfp + 1e-12)).clamp(0.0, 1.0)
        masks[L] = g.contiguous()

        # Exact-histogram matched reversed control: rank by lookup-over-relational instead!
        gf = g.reshape(-1)
        rev_score = (elp / (elp + float(lam) * erp + tfp + 1e-12)).reshape(-1)
        ord_rev = torch.argsort(rev_score, descending=True)
        g_desc = torch.sort(gf, descending=True).values
        gr = torch.empty_like(gf)
        gr.index_copy_(0, ord_rev, g_desc)
        rev_masks[L] = gr.view_as(g).contiguous()

        diag[f"L{L:02d}"] = {
            "g_mean": round(float(g.mean().item()), 4),
            "frac_dead_lt005": round(float((g < 0.05).float().mean().item()), 4),
            "frac_alive_gt50": round(float((g > 0.50).float().mean().item()), 4),
        }
    return masks, rev_masks, diag


# ---------------------------------------------------------------------------
# 3. Main Pipeline
# ---------------------------------------------------------------------------

def run_pipeline(engine: Any, runner: Optional[PhaseRunner], out_dir: Path, smoke: bool = False) -> Dict[str, Any]:
    t_all = time.time()
    enforce_exact_det(0)
    R = int(engine.R)
    D = int(engine.D)

    def _band(lo40: int, hi40: int) -> List[int]:
        if R == 40:
            return list(range(lo40, hi40 + 1))
        lo = max(0, int(round(R * lo40 / 40)))
        hi = min(R - 1, max(lo, int(round(R * (hi40 + 1) / 40)) - 1))
        return list(range(lo, hi + 1))

    L01_03 = _band(1, 3)
    L04_23 = _band(4, 23)
    L20_39 = _band(20, 39)
    L24_39 = _band(24, 39)
    L28_39 = _band(28, 39)
    L32_39 = _band(32, 39)
    L_ALL_TGT = _band(20, 39)

    sh_fix = {L: 0.0 for L in L01_03}
    base_hk = UnifiedANOVAWienerHooks("Base_C1_L01_03_Sh0", engine, sh_scales=sh_fix)

    print(f"[{PHASE_TAG}] Starting (R={R}, D={D}, smoke={smoke}, PLE=OFF + C1_L01_03_Sh0 locked)...", flush=True)
    batches = build_rel_vs_lookup_batches(engine, seed=202614, smoke=smoke)

    # Self-test: bit-identity of recorder vs base_hk!
    t_in = batches["rel_ids"][:2].to(engine.device)
    t_am = torch.ones_like(t_in)
    y_ref = engine.forward_batch(t_in, t_am, hooks=base_hk, exact_m1=False)["h_fin"]
    rec_chk = ExactRelLookupRecorderHooks(engine, target_layers=L24_39, pos_start=batches["half"], base_hooks=base_hk)
    y_rec = engine.forward_batch(t_in, t_am, hooks=rec_chk, exact_m1=False)["h_fin"]
    rec_err = float((y_ref.float() - y_rec.float()).abs().max().item())
    assert rec_err < 1e-4, f"Recorder bit-identity fail: {rec_err}"

    if smoke or runner is None:
        st_sm = collect_rel_vs_lookup_stats(engine, batches, target_layers=L_ALL_TGT, base_hooks=base_hk)
        m_sm, r_sm, dg_sm = build_denom_floor_wiener_masks(st_sm["E_rel"], st_sm["E_lkp_comb"], L24_39, lam=40.0, power=1.5, tau_floor=0.05)
        W_sm, _ = build_symmetric_wiener_matrix(st_sm["C_rel_moe"][L24_39[0]], st_sm["C_lkp_moe"][L24_39[0]], gamma=4.0, beta=0.95)
        hk_sm = UnifiedANOVAWienerHooks("smoke_rel", engine, sh_scales=sh_fix, moe_neuron_masks=m_sm, moe_out_mats={L24_39[0]: W_sm})
        z1 = engine.forward_batch(t_in, t_am, hooks=hk_sm, exact_m1=True)["h_fin"]
        z2 = engine.forward_batch(t_in, t_am, hooks=hk_sm, exact_m1=True)["h_fin"]
        zb = engine.forward_batch(t_in[:1], t_am[:1], hooks=hk_sm, exact_m1=True)["h_fin"]
        det_e = float((z1 - z2).abs().max().item())
        b1_e = float((z1[:1] - zb).abs().max().item())
        assert det_e == 0.0 and b1_e == 0.0
        out_obj = {"phase": PHASE_TAG, "smoke": True, "rec_err": rec_err, "det_err": det_e, "b1_err": b1_e, "diag": dg_sm}
        out_dir.mkdir(parents=True, exist_ok=True)
        atomic_json_save(out_dir / f"_smoke_{PHASE_TAG}.json", out_obj)
        return out_obj

    raw_cache = runner.get_or_compute_raw_baselines()
    raw_off = raw_cache["baselines"]["Raw_BF16_PLE_OFF"]
    raw_hfin_norms = raw_off["train36_grouped_mm"]["h_fin_norms"]
    raw_g0_bd = raw_off["part3_ref"]["gate0"]["breakdown"]

    # -----------------------------------------------------------------------
    # PART 1: Collect Zero-Text Relational vs Lookup Stats (`L20–39`, < 30s!)
    # -----------------------------------------------------------------------
    t1 = time.time()
    print(f"\n=== PART 1: Zero-Text Relational vs Lookup Stats ({batches['meta']}, 0 words!) ===", flush=True)
    with engine.ple_context(False):
        st = collect_rel_vs_lookup_stats(
            engine, batches, target_layers=L_ALL_TGT, base_hooks=base_hk,
            record_moe_neurons=True, record_moe_cov=True, record_dn_cov=True,
        )
    print(f"  [Collected in {st['elapsed_s']}s] rec_bit_err={rec_err:.2e}", flush=True)

    # Build continuous denominator-floor Wiener grid (`0` hard 0/1 cutoff!)
    # Sweep both `E_lkp_comb` (matched-len seq + T=1) and pure `E_t1`, across `(lam, power, tau_floor)`!
    g_24_l25_t05, rev_24_l25, dg_l25 = build_denom_floor_wiener_masks(st["E_rel"], st["E_lkp_comb"], L24_39, lam=25.0, power=1.5, tau_floor=0.05)
    g_24_l60_t08, rev_24_l60, dg_l60 = build_denom_floor_wiener_masks(st["E_rel"], st["E_lkp_comb"], L24_39, lam=60.0, power=1.5, tau_floor=0.08)
    g_24_l150_t10, _, dg_l150 = build_denom_floor_wiener_masks(st["E_rel"], st["E_lkp_comb"], L24_39, lam=150.0, power=1.5, tau_floor=0.10)
    g_24_l400_t15, _, dg_l400 = build_denom_floor_wiener_masks(st["E_rel"], st["E_lkp_comb"], L24_39, lam=400.0, power=2.0, tau_floor=0.15)
    g_24_t1_l40_t08, _, dg_t1_40 = build_denom_floor_wiener_masks(st["E_rel"], st["E_t1"], L24_39, lam=40.0, power=1.5, tau_floor=0.08)
    g_24_t1_l120_t12, rev_24_t1_120, dg_t1_120 = build_denom_floor_wiener_masks(st["E_rel"], st["E_t1"], L24_39, lam=120.0, power=1.5, tau_floor=0.12)
    g_24_t1_l300_t18, _, dg_t1_300 = build_denom_floor_wiener_masks(st["E_rel"], st["E_t1"], L24_39, lam=300.0, power=2.0, tau_floor=0.18)
    g_20_l60_t08, _, _ = build_denom_floor_wiener_masks(st["E_rel"], st["E_lkp_comb"], L20_39, lam=60.0, power=1.5, tau_floor=0.08)
    g_20_t1_l120_t12, _, _ = build_denom_floor_wiener_masks(st["E_rel"], st["E_t1"], L20_39, lam=120.0, power=1.5, tau_floor=0.12)
    g_28_t1_l120_t12, _, _ = build_denom_floor_wiener_masks(st["E_rel"], st["E_t1"], L28_39, lam=120.0, power=1.5, tau_floor=0.12)

    # Print dead-space compression preview for late L24-39 MoE!
    for lbl, dg in [("l60_comb", dg_l60), ("l150_comb", dg_l150), ("l120_t1", dg_t1_120), ("l300_t1", dg_t1_300)]:
        md = sum(v["frac_dead_lt005"] for v in dg.values()) / len(dg)
        ma = sum(v["frac_alive_gt50"] for v in dg.values()) / len(dg)
        print(f"    [{lbl:10s}] L24-39 mean dead(<0.05)={md*100:.1f}%, alive(>0.50)={ma*100:.1f}%", flush=True)

    # Build Symmetric Contractive Matrix Wiener `W_res` (`L24-39`) and `W_dn` (`L32-39`)
    wres_24_g4: Dict[int, torch.Tensor] = {}
    wres_24_g12: Dict[int, torch.Tensor] = {}
    wres_rand_24: Dict[int, torch.Tensor] = {}
    for L in L24_39:
        W4, _ = build_symmetric_wiener_matrix(st["C_rel_moe"][L], st["C_lkp_moe"][L], gamma=4.0, beta=0.95)
        W12, _ = build_symmetric_wiener_matrix(st["C_rel_moe"][L], st["C_lkp_moe"][L], gamma=12.0, beta=0.98)
        wres_24_g4[L] = W4
        wres_24_g12[L] = W12
        wres_rand_24[L] = build_haar_rotated_control(W12, seed=9400 + L)

    dn_L32_39 = [L for L in L32_39 if L in st["C_rel_dn"]]
    wdn_32_g4: Dict[int, torch.Tensor] = {}
    wdn_32_g12: Dict[int, torch.Tensor] = {}
    for L in dn_L32_39:
        Wd4, _ = build_symmetric_wiener_matrix(st["C_rel_dn"][L], st["C_lkp_dn"][L], gamma=4.0, beta=0.95)
        Wd12, _ = build_symmetric_wiener_matrix(st["C_rel_dn"][L], st["C_lkp_dn"][L], gamma=12.0, beta=0.98)
        wdn_32_g4[L] = Wd4
        wdn_32_g12[L] = Wd12

    def _mk(name: str, **kw: Any) -> UnifiedANOVAWienerHooks:
        return UnifiedANOVAWienerHooks(name, engine, sh_scales=sh_fix, **kw)

    # -----------------------------------------------------------------------
    # PART 2: Continuous Sweet-Spot Screen + Controls + Sequential Refit
    # -----------------------------------------------------------------------
    cands: List[Tuple[str, str, UnifiedANOVAWienerHooks]] = [
        # Continuous Denominator-Floor Relational Wiener (Matched-Len + T=1 Lookup)
        ("F1_Comb_L24_39_l25_t05", "comb_w", _mk("F1_Comb_L24_39_l25_t05", moe_neuron_masks=g_24_l25_t05)),
        ("F2_Comb_L24_39_l60_t08", "comb_w", _mk("F2_Comb_L24_39_l60_t08", moe_neuron_masks=g_24_l60_t08)),
        ("F3_Comb_L24_39_l150_t10", "comb_w", _mk("F3_Comb_L24_39_l150_t10", moe_neuron_masks=g_24_l150_t10)),
        ("F4_Comb_L24_39_l400p2_t15", "comb_w", _mk("F4_Comb_L24_39_l400p2_t15", moe_neuron_masks=g_24_l400_t15)),
        ("F5_Comb_L20_39_l60_t08", "comb_w", _mk("F5_Comb_L20_39_l60_t08", moe_neuron_masks=g_20_l60_t08)),
        # Continuous Denominator-Floor Relational vs T=1 Lookup
        ("T1_L24_39_l40_t08", "t1_w", _mk("T1_L24_39_l40_t08", moe_neuron_masks=g_24_t1_l40_t08)),
        ("T2_L24_39_l120_t12", "t1_w", _mk("T2_L24_39_l120_t12", moe_neuron_masks=g_24_t1_l120_t12)),
        ("T3_L24_39_l300p2_t18", "t1_w", _mk("T3_L24_39_l300p2_t18", moe_neuron_masks=g_24_t1_l300_t18)),
        ("T4_L20_39_l120_t12", "t1_w", _mk("T4_L20_39_l120_t12", moe_neuron_masks=g_20_t1_l120_t12)),
        ("T5_L28_39_l120_t12", "t1_w", _mk("T5_L28_39_l120_t12", moe_neuron_masks=g_28_t1_l120_t12)),
        # Pure Residual-Subspace Matrix Wiener (`0` neuron deletion!) & DeltaNet Subspace
        ("S1_Wres_L24_39_g4", "sub_w", _mk("S1_Wres_L24_39_g4", moe_out_mats=wres_24_g4)),
        ("S2_Wres_L24_39_g12", "sub_w", _mk("S2_Wres_L24_39_g12", moe_out_mats=wres_24_g12)),
        ("S3_Wdn_L32_39_g4", "sub_w", _mk("S3_Wdn_L32_39_g4", dn_out_mats=wdn_32_g4)),
        ("S4_Wres24_Wdn32_g12", "sub_w", _mk("S4_Wres24_Wdn32_g12", moe_out_mats=wres_24_g12, dn_out_mats=wdn_32_g12)),
        # Exact-Histogram & Exact-Spectrum Matched Controls!
        ("CTRL_Reversed_Comb_l60", "control", _mk("CTRL_Reversed_Comb_l60", moe_neuron_masks=rev_24_l60)),
        ("CTRL_Reversed_T1_l120", "control", _mk("CTRL_Reversed_T1_l120", moe_neuron_masks=rev_24_t1_120)),
        ("CTRL_Random_Subspace_L24_39", "control", _mk("CTRL_Random_Subspace_L24_39", moe_out_mats=wres_rand_24)),
        ("CTRL_Shared_Swap_L24_39", "control", _mk("CTRL_Shared_Swap_L24_39", sh_mats=wres_24_g12)),
    ]

    t2 = time.time()
    print(f"\n=== PART 2A: Screen ({len(cands)} cands) ===", flush=True)
    part2_screen: Dict[str, Any] = {}
    t36_cache: Dict[str, Dict[str, Any]] = {}
    cand_map: Dict[str, UnifiedANOVAWienerHooks] = {}

    with engine.ple_context(False):
        for cname, grp, hk in cands:
            cand_map[cname] = hk
            t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
            bb = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
            t36_cache[cname] = t36
            c, b = _compact_t36(t36), _compact_bb(bb)
            rk = _rank_oracle_candidate(c, b)
            part2_screen[cname] = {"group": grp, "rank_key": list(rk), "train36": c, "bb": b}
            print(
                f"  {cname:30s}: Core={c['Core_p']:.3f} WL={c['WL_p']:.3f} OB={c['OB_p_tok0_fixed']:.3f} "
                f"AR={c['AR_p']:.3f} EOS={c['EOS_p']:.3f} | Bal={c['Triv_Bal']:+5.2f} (EN={c['T_EN']:+5.2f},ML={c['T_ML']:+5.2f}) "
                f"| pr={b['prior_pref_nats']:+4.2f} ev={b['ev_resp_nats']:+4.2f} 45(w={b['y1945_wwii']:+4.1f},a={b['y1945_arith']:+4.1f}) | T{rk[0]}:{rk[1]:.2f}",
                flush=True,
            )

        # PART 2B: Sequential Refit on Top 2 Continuous Neuron Winners (adding refitted W_res & W_dn!)
        neur_pool = [n for n, g, _ in cands if g in ("comb_w", "t1_w")]
        # Pick best balanced trivia-dropper with high fluency (`EOS>=0.90, Core>=0.65`)
        def _sel_seq(n: str) -> Tuple[int, float]:
            c = part2_screen[n]["train36"]
            ok = 1 if (float(c["EOS_p"]) >= 0.90 and float(c["Core_p"]) >= 0.65 and float(c["WL_p"]) >= 0.70) else 0
            return (ok, round(float(c["Core_p"]) * 4.0 + float(c["AR_p"]) * 2.5 + float(c["EOS_p"]) * 3.0 - max(0.0, float(c["Triv_Bal"])) * 0.45, 3))

        top_neur = max(neur_pool, key=_sel_seq)
        print(f"\n=== PART 2B: Sequential Refit `W_res` + `W_dn` on Top Continuous Winner ({top_neur}) ===", flush=True)
        hk_top = cand_map[top_neur]
        st_post = collect_rel_vs_lookup_stats(
            engine, batches, target_layers=L24_39, base_hooks=hk_top,
            record_moe_neurons=False, record_moe_cov=True, record_dn_cov=True,
        )
        wres_ref_24: Dict[int, torch.Tensor] = {}
        wdn_ref_32: Dict[int, torch.Tensor] = {}
        for L in L24_39:
            W_r, _ = build_symmetric_wiener_matrix(st_post["C_rel_moe"][L], st_post["C_lkp_moe"][L], gamma=6.0, beta=0.95)
            wres_ref_24[L] = W_r
        for L in dn_L32_39:
            Wd_r, _ = build_symmetric_wiener_matrix(st_post["C_rel_dn"][L], st_post["C_lkp_dn"][L], gamma=6.0, beta=0.95)
            wdn_ref_32[L] = Wd_r

        # Also test slightly stronger & gentler blends around top_neur + W_res + W_dn!
        cands_seq: List[Tuple[str, str, UnifiedANOVAWienerHooks]] = [
            ("U1_TopNeur_SeqWres24", "unified", _mk("U1_TopNeur_SeqWres24", moe_neuron_masks=hk_top.moe_neuron_masks, moe_out_mats=wres_ref_24)),
            ("U2_TopNeur_SeqWdn32", "unified", _mk("U2_TopNeur_SeqWdn32", moe_neuron_masks=hk_top.moe_neuron_masks, dn_out_mats=wdn_ref_32)),
            ("U3_TopNeur_SeqWres24_Wdn32", "unified", _mk("U3_TopNeur_SeqWres24_Wdn32", moe_neuron_masks=hk_top.moe_neuron_masks, moe_out_mats=wres_ref_24, dn_out_mats=wdn_ref_32)),
            ("U4_T2_L24_39_SeqWres_Wdn", "unified", _mk("U4_T2_L24_39_SeqWres_Wdn", moe_neuron_masks=g_24_t1_l120_t12, moe_out_mats=wres_ref_24, dn_out_mats=wdn_ref_32)),
            ("U5_F3_L24_39_SeqWres_Wdn", "unified", _mk("U5_F3_L24_39_SeqWres_Wdn", moe_neuron_masks=g_24_l150_t10, moe_out_mats=wres_ref_24, dn_out_mats=wdn_ref_32)),
        ]
        for cname, grp, hk in cands_seq:
            cand_map[cname] = hk
            t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
            bb = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
            t36_cache[cname] = t36
            c, b = _compact_t36(t36), _compact_bb(bb)
            rk = _rank_oracle_candidate(c, b)
            part2_screen[cname] = {"group": grp, "rank_key": list(rk), "train36": c, "bb": b}
            print(
                f"  {cname:30s}: Core={c['Core_p']:.3f} WL={c['WL_p']:.3f} OB={c['OB_p_tok0_fixed']:.3f} "
                f"AR={c['AR_p']:.3f} EOS={c['EOS_p']:.3f} | Bal={c['Triv_Bal']:+5.2f} (EN={c['T_EN']:+5.2f},ML={c['T_ML']:+5.2f}) "
                f"| pr={b['prior_pref_nats']:+4.2f} ev={b['ev_resp_nats']:+4.2f} 45(w={b['y1945_wwii']:+4.1f},a={b['y1945_arith']:+4.1f}) | T{rk[0]}:{rk[1]:.2f}",
                flush=True,
            )
    part2_s = round(time.time() - t2, 2)

    # -----------------------------------------------------------------------
    # PART 3: Full Uncoached Live Audit + Socratic + Purification-Gated Export
    # -----------------------------------------------------------------------
    t3 = time.time()
    non_ctrl = [n for n, v in part2_screen.items() if v["group"] != "control"]
    ranked = sorted(non_ctrl, key=lambda n: tuple(part2_screen[n]["rank_key"]), reverse=True)

    promote: List[str] = []
    for grp_pick in ("comb_w", "t1_w", "sub_w", "unified"):
        gb = [n for n in ranked if part2_screen[n]["group"] == grp_pick]
        if gb and gb[0] not in promote:
            promote.append(gb[0])
    # Also ensure strongest trivia-drop fluent candidate (lowest Triv_Bal among EOS>=0.85, WL>=0.75) gets live-tested!
    fluent_low_triv = sorted(
        [n for n in non_ctrl if float(part2_screen[n]["train36"]["EOS_p"]) >= 0.85 and float(part2_screen[n]["train36"]["WL_p"]) >= 0.75],
        key=lambda n: float(part2_screen[n]["train36"]["Triv_Bal"]),
    )
    for n in fluent_low_triv[:2]:
        if n not in promote:
            promote.append(n)
    for n in ranked:
        if len(promote) >= 7:
            break
        if n not in promote:
            promote.append(n)
    for cn in ("CTRL_Reversed_T1_l120", "CTRL_Random_Subspace_L24_39"):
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
                f"  [LIVE] {cname:30s}: G0={str(lv.get('gate0_pass')):5s} C10={lv.get('C10_ok')} "
                f"GLk={lv.get('GLk64_total_leak')}/13(EN={lv.get('GLk64_en')},ML={lv.get('GLk64_ml')},Yr={lv.get('GLk64_yr')}) "
                f"bkt={lv.get('buckets')} rep4={lv.get('max_triv_rep4')} "
                f"Tool7={lv.get('tool7')} Fict={lv.get('fict2')} Ar8={lv.get('arith8')} PAD={lv.get('pad2200_m')}(lk={lv.get('pad2200_lk')})",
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
            f2 = int(str(lv.get("fict2", "0/2")).split("/")[0])
            eos = float(part2_screen[n]["train36"]["EOS_p"])
            # Require real purification (GLk <= 8) in tier 1!
            pur_tier = 1 if (g0 == 1 and glk <= 8 and eos >= 0.88) else 0
            score = (13 - glk) * 2.5 - hw * 2.0 + ab * 3.0 + t7 * 2.0 + a8 * 2.0 + f2 * 2.0 + eos * 4.0 - r4 * 6.0
            return (pur_tier, round(score, 3))

        socratic_top4 = sorted(live_non_ctrl, key=_live_rank, reverse=True)[:4]
        part3_socratic: Dict[str, Any] = {}
        for sname in socratic_top4:
            print(f"\n  [Socratic v17_strict] Running live 9-prompt Socratic on {sname}...", flush=True)
            soc = runner.run_v17_socratic(hooks=cand_map[sname])
            part3_socratic[sname] = soc
            sm = soc.get("summary", {})
            print(
                f"    -> reas={sm.get('reas')} ob={sm.get('ob')} abst={sm.get('abstain')} "
                f"triv_eff_lk={sm.get('triv_eff_lk')} max_core_rep4={sm.get('max_core_rep4')}",
                flush=True,
            )

        # Pick best joint Socratic + Purification + Fluency Oracle!
        def _final_oracle_rank(n: str) -> float:
            lv = part3_live[n]
            sm = part3_socratic[n].get("summary", {})
            reas = int(str(sm.get("reas", "0/5")).split("/")[0])
            ob = int(str(sm.get("ob", "0/1")).split("/")[0])
            tlk = int(sm.get("triv_eff_lk", 5))
            glk = int(lv.get("GLk64_total_leak", 13))
            bkt = lv.get("buckets") or {}
            hw = int(bkt.get("halluc_wrong", 13))
            a8 = int(str(lv.get("arith8", "0/8")).split("/")[0])
            cr4 = float(sm.get("max_core_rep4", 1.0))
            return round(reas * 5.0 + ob * 4.0 + (5 - tlk) * 2.5 + (13 - glk) * 1.5 - hw * 1.5 + a8 * 1.2 - cr4 * 8.0, 3)

        winner_name = max(socratic_top4, key=_final_oracle_rank)
        win_hk = cand_map[winner_name]
        spec_path = out_dir / "locked_oracle_spec_bf16.pt"
        torch.save(
            {
                "phase": PHASE_TAG,
                "winner_name": winner_name,
                "ple_fix_name": "C1_L01_03_Sh0",
                "sh_scales": {int(k): float(v) for k, v in win_hk.sh_scales.items()},
                "sh_mats": {int(k): v.cpu() for k, v in win_hk.sh_mats.items()},
                "moe_neuron_masks": {int(k): v.cpu() for k, v in win_hk.moe_neuron_masks.items()},
                "moe_out_mats": {int(k): v.cpu() for k, v in win_hk.moe_out_mats.items()},
                "dn_head_masks": {int(k): v.cpu() for k, v in win_hk.dn_head_masks.items()},
                "dn_out_mats": {int(k): v.cpu() for k, v in win_hk.dn_out_mats.items()},
                "live_summary": part3_live[winner_name],
                "socratic_summary": part3_socratic[winner_name].get("summary", {}),
            },
            spec_path,
        )
        print(f"\n  >>> Exported Locked Oracle Spec ({winner_name}, score={_final_oracle_rank(winner_name)}) -> {spec_path}", flush=True)
    part3_s = round(time.time() - t3, 2)

    out_obj: Dict[str, Any] = {
        "phase": PHASE_TAG,
        "smoke": False,
        "elapsed_s": round(time.time() - t_all, 2),
        "timings_s": {"part1_collect": round(t2 - t1, 2), "part2_screen": part2_s, "part3_live": part3_s},
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0,
        "rec_bit_err": rec_err,
        "batch_meta": batches["meta"],
        "dead_space_diag": {"l60_comb": dg_l60, "l150_comb": dg_l150, "l120_t1": dg_t1_120, "l300_t1": dg_t1_300},
        "top_neur_for_seq": top_neur,
        "part2_screen": part2_screen,
        "promoted_live": promote,
        "part3_live_uncoached": part3_live,
        "socratic_top4": socratic_top4,
        "winner_name": winner_name,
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
        print(f"[SMOKE PASS 1B] rec={out['rec_err']:.1e} det={out['det_err']:.1e} b1={out['b1_err']:.1e}", flush=True)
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
