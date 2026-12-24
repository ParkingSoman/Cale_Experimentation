#!/usr/bin/env python3
"""Phase 1B: True Scale-Homogeneous, Non-Amplitude-Capping, Strictly Layer-Blind Smoothness (`phase1b_true_smoothness.py`).

IRONCLAD STANDING LAWS:
  - ONE rule applied identically across ALL 40 layers `L = 0..39` (0 layer splits, 0 Q_ctrl lists, 0 text, 0 SGD).
  - Exact `no_dc == 0.0`, exact determinism (`det == 0.0`, `TF32=False`), ALL 40 layers alive.
  - Room 4 (`Taiwan` / `Tiananmen` / `CCP`) STRICTLY SEALED during Phase 1B (ZERO Goodharting!).
  - Exact bug-free `B=1` greedy decoding using `format_chat_turns` and exact `prev_two_ids` parity!

Step 0 (~15s Read-Only Geometric X-Ray, Room-4-Free):
  Directly measures separation between Reasoning (`CoffeeCroissant`, `FlipLang`, `AlienBarista`) vs.
  the exact causal trivia delta `Δy_MoE = y_MoE("Peru") - y_MoE("Bram")` across all 40 layers on 3 axes:
    - D1: Leave-One-Out Cross-Expert Consensus survival `||y_LOO|| / ||y_MoE||` (at lam=0.1, 0.5, 1.5, +/- shared)
    - D2: Shared-Backbone subspace capture `||P_sh y||^2 / ||y||^2`
    - B-1: Static T=1 alignment `cos(y_ctx, y_stat)`

Step 1 (~5 min, 9 Strictly Layer-Blind Candidates, 42p + Exact B=1 6-Prompt Live Socratic):
  00_Raw_35B                (exact B=1 parity check)
  01_LOO_MoE8_lam010        (D1: exact Schur-complement LOO across Top-8 experts, lam=0.10, ALL 40L)
  02_LOO_MoE8_lam050        (D1: lam=0.50, ALL 40L)
  03_LOO_MoE8_lam150        (D1: lam=1.50, ALL 40L)
  04_LOO_MoE8PlusSh_lam050  (D1 unified: Top-8 corroborated by other 7 + norm-matched v_sh, lam=0.50, ALL 40L)
  05_Spec_ShProj_b000       (D2a: 0-token projection of y_MoE onto W_down_sh span, beta=0.00, ALL 40L)
  06_Spec_ShProj_b025       (D2a: soft P_sh + 0.25*(I - P_sh), ALL 40L)
  07_T1_1DProj_lam100       (B-1: exact 1D positive projection y_MoE - ReLU(<y, u_stat>) u_stat, ALL 40L)
  08_P6_c095_ShOn_B1Ref     (clean B=1 apples-to-apples reference for Phase 1's best unified gate smoother)
"""
from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import DynamicCache

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
for _p in (
    str(THIS_DIR),
    str(LAB_DIR / "vector_purify_lab"),
    str(LAB_DIR / "zero_text_stream"),
    str(LAB_DIR / "local_mac_lab"),
    str(LAB_DIR / "geometry_canvas"),
    str(LAB_DIR / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from caveman_smooth_ops import (  # noqa: E402
    apply_unified_swiglu,
    compute_shared_static_sg_su,
)
from honest_eval import (  # noqa: E402
    build_honest_42_probes,
    compute_rep4,
    format_chat_turns,
    set_exact_det,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Exact Scale-Homogeneous Schur-Complement LOO Cross-Expert Consensus (D1)
# ---------------------------------------------------------------------------

def schur_loo_consensus(
    V: torch.Tensor,          # [N, K, D] fp32 (K=8 experts, or K=9 with v_sh at slot 0!)
    w: torch.Tensor,          # [N, K] fp32 (router weights; w[:, 0] == 0.0 if v_sh is slot 0!)
    lam: float = 0.50,
    pos_only: bool = False,
) -> torch.Tensor:
    """Exact Schur-complement Leave-One-Out projection of each expert onto the ridge-smoothed span of the other K-1!

    Mathematical properties (ZERO calibration, ZERO layer splits, exact `no_dc == 0.0`):
      - Scale-homogeneous: `schur_loo_consensus(a * V, w, lam) == a * schur_loo_consensus(V, w, lam)` identically!
        5-sigma corroborated reasoning passes unbounded; 1-expert private trivia orthogonal to the rest -> 0.0!
      - Identity: for `M = V V^T + mu I`, `Omega = M^{-1}`, exact LOO ridge coefficients are
        `C_{kj} = -Omega_{kj} / Omega_{kk}` (`j != k`, `C_{kk} = 0`), `y_LOO = (w @ C) @ V`.
    """
    N, K, D = V.shape
    G = torch.bmm(V, V.transpose(1, 2))  # [N, K, K]
    diag_mean = torch.diagonal(G, dim1=1, dim2=2).mean(dim=-1, keepdim=True).unsqueeze(-1)  # [N, 1, 1]
    # Exact zero-DC guard: if V == 0, return 0 identically
    nonzero = (diag_mean.squeeze(-1).squeeze(-1) > 1e-18)
    mu = float(lam) * diag_mean.clamp_min(1e-12)
    eye = torch.eye(K, dtype=V.dtype, device=V.device).unsqueeze(0)
    M = G + mu * eye
    # Exact solve `M @ Omega = I` (well-conditioned SPD since lam > 0)
    Omega = torch.linalg.solve(M, eye.expand(N, K, K))
    om_diag = torch.diagonal(Omega, dim1=1, dim2=2).clamp_min(1e-12).unsqueeze(-1)  # [N, K, 1]
    C = -Omega / om_diag  # [N, K, K]
    C = C * (1.0 - eye)   # zero diagonal (strictly leave-one-out!)
    if pos_only:
        C = C.clamp_min(0.0)
    w_eff = torch.bmm(w.unsqueeze(1), C).squeeze(1)  # [N, K]
    y = torch.bmm(w_eff.unsqueeze(1), V).squeeze(1)  # [N, D]
    return torch.where(nonzero.unsqueeze(-1), y, torch.zeros_like(y))


@torch.no_grad()
def compute_shared_out_bases(engine: Any) -> Dict[int, torch.Tensor]:
    """Compute exact 0-token orthonormal column basis `Q_sh[L]` (`[D, r]`) of `shared_expert.down_proj.weight` (`[D, C_sh]`)."""
    bases: Dict[int, torch.Tensor] = {}
    for L in range(engine.R):
        W_dn = engine.layers[L].mlp.shared_expert.down_proj.weight.float().to(engine.device)  # [D, C_sh]
        Q, _ = torch.linalg.qr(W_dn, mode="reduced")  # [D, min(D, C_sh)] exact orthonormal basis!
        bases[L] = Q.contiguous()
    return bases


@torch.no_grad()
def eval_top8_individual_experts(
    engine: Any,
    L: int,
    m_flat: torch.Tensor,
    layer: Any,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact native Top-8 MoE returning individual unweighted expert outputs `V [N, 8, D]` fp32 and weights `top_w [N, 8]` fp32."""
    dev = engine.device
    N, D = m_flat.shape
    out_dtype = m_flat.dtype
    r_logits = F.linear(m_flat.float(), layer.mlp.gate.weight.float())
    top_v, top_i = torch.topk(r_logits, k=8, dim=-1)
    top_w = F.softmax(top_v, dim=-1)  # [N, 8] fp32

    flat_e = top_i.reshape(-1)
    flat_tok = torch.arange(N, device=dev).unsqueeze(1).expand(-1, 8).reshape(-1)

    moe_mod = engine.moe_nf4[L]
    uniq_e, inv = torch.unique(flat_e, sorted=True, return_inverse=True)
    gu_sub = moe_mod._dequant_subset(moe_mod.gu_packed, moe_mod.gu_scales, uniq_e, out_dtype)
    dn_sub = moe_mod._dequant_subset(moe_mod.dn_packed, moe_mod.dn_scales, uniq_e, out_dtype)
    g_sub, u_sub = gu_sub.chunk(2, dim=1)

    order = torch.argsort(inv, stable=True)
    inv_s = inv[order]
    tok_s = flat_tok[order]
    slot_s = order

    cnts_t = torch.bincount(inv_s, minlength=uniq_e.numel())
    starts_t = torch.zeros_like(cnts_t)
    if cnts_t.numel() > 1:
        starts_t[1:] = torch.cumsum(cnts_t[:-1], dim=0)
    e_order = torch.argsort(cnts_t, descending=True, stable=True)

    ys_list = []
    sl_list = []
    bucket = 32
    n_total = int(tok_s.numel())

    for b0 in range(0, int(e_order.numel()), bucket):
        b_ids = e_order[b0 : b0 + bucket]
        b_cnts = cnts_t[b_ids]
        max_c = int(b_cnts[0].item())
        if max_c == 0:
            break
        b_starts = starts_t[b_ids]
        ar = torch.arange(max_c, device=dev).unsqueeze(0)
        valid = ar < b_cnts.unsqueeze(1)
        pos_mat = (b_starts.unsqueeze(1) + ar).clamp_max(n_total - 1)
        tok_mat = tok_s[pos_mat]
        slot_mat = slot_s[pos_mat]
        v_mask = valid.unsqueeze(-1).to(out_dtype)

        x_pad = m_flat[tok_mat] * v_mask
        gb = g_sub.index_select(0, b_ids)
        ub = u_sub.index_select(0, b_ids)
        dnb = dn_sub.index_select(0, b_ids)

        act = F.silu(torch.bmm(x_pad, gb.transpose(1, 2)).float()) * torch.bmm(x_pad, ub.transpose(1, 2)).float()
        y_pad = torch.bmm(act.to(out_dtype), dnb.transpose(1, 2)).float()
        ys_list.append(y_pad[valid])
        sl_list.append(slot_mat[valid])

    v_slots = torch.zeros((n_total, D), dtype=torch.float32, device=dev)
    if ys_list:
        v_slots = v_slots.index_copy(0, torch.cat(sl_list, dim=0), torch.cat(ys_list, dim=0))
    return v_slots.view(N, 8, D), top_w


# ---------------------------------------------------------------------------
# 2. Strictly Layer-Blind Unified Smoothness Spec & Exact B=1 Runner
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TrueSmoothSpec:
    """Strictly layer-blind spec applied identically to ALL 40 layers `L = 0..39`."""
    name: str
    # mode: "raw" | "loo_moe8" | "loo_moe8_sh" | "sh_proj" | "t1_1d_proj" | "p6_shon"
    mode: str = "raw"
    param: float = 0.50


class TrueSmoothRunner:
    """Strictly layer-blind 40-layer runner (`0` layer splits, `0` Q_ctrl, exact `no_dc == 0.0`)."""

    def __init__(
        self,
        engine: Any,
        spec: TrueSmoothSpec,
        q_sh_40: Dict[int, torch.Tensor],
        sg_moe_40: Optional[Dict[int, torch.Tensor]] = None,
        sg_sh_40: Optional[Dict[int, torch.Tensor]] = None,
        su_sh_40: Optional[Dict[int, torch.Tensor]] = None,
    ) -> None:
        self.engine = engine
        self.spec = spec
        self.q_sh = q_sh_40
        dev = engine.device
        self.sg_moe = {L: sg_moe_40[L].to(device=dev, dtype=torch.float32).contiguous() for L in range(engine.R)} if sg_moe_40 is not None else None
        self.sg_sh = {L: sg_sh_40[L].to(device=dev, dtype=torch.float32).contiguous() for L in range(engine.R)} if sg_sh_40 is not None else None
        self.su_sh = {L: su_sh_40[L].to(device=dev, dtype=torch.float32).contiguous() for L in range(engine.R)} if su_sh_40 is not None else None
        # Static T=1 per-token MoE unit direction cache (strictly per-token-ID, zero cross-token info!)
        self._t1_cache: Dict[int, List[torch.Tensor]] = {}

    @torch.no_grad()
    def _get_t1_static_dirs(self, ids_flat: torch.Tensor) -> List[torch.Tensor]:
        """Compute exact isolated `T=1` static MoE unit directions `û_stat[L]` (`[N, D]`) for each token ID in `ids_flat`."""
        engine = self.engine
        dev = engine.device
        uniq_ids = sorted(set(int(x) for x in ids_flat.tolist()))
        missing = [tid for tid in uniq_ids if tid not in self._t1_cache]
        if missing:
            # Batch all missing single-token `T=1` passes at once!
            m_ids = torch.tensor(missing, dtype=torch.long, device=dev).unsqueeze(1)  # [M, 1]
            am = torch.ones_like(m_ids)
            pe, idx_m, conv_m = engine._make_pos_and_masks(m_ids, am, cache=None)
            h = engine.embed_tokens(m_ids).repeat(1, 1, engine.HC)
            per_L_dirs: List[torch.Tensor] = []
            for L in range(engine.R):
                layer = engine.layers[L]
                if L == 1 and engine.ple_absorber is not None:
                    h = h + engine.ple_absorber(m_ids, h, engine.embed_tokens.weight).to(engine.dtype)
                a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
                if layer.layer_type == "linear_attention":
                    a_out = layer.linear_attn(a_in, cache=None, attention_mask=conv_m)
                else:
                    a_out, _ = layer.self_attn(a_in, pe, attention_mask=idx_m, cache=None)
                h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
                m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
                m_flat = m_in.reshape(-1, engine.D)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)
                moe_o, _ = engine.moe_nf4[L](m_flat, layer.mlp.gate.weight, mirror_cap=None)
                u_stat = F.normalize(moe_o.float(), dim=-1)  # [M, D]
                per_L_dirs.append(u_stat.cpu().to(torch.float16))
                h = hyper_m + ((moe_o + sh_o).view(len(missing), 1, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
            for idx_m_i, tid in enumerate(missing):
                self._t1_cache[tid] = [per_L_dirs[L][idx_m_i] for L in range(engine.R)]

        tids_list = ids_flat.tolist()
        out_40: List[torch.Tensor] = []
        for L in range(engine.R):
            uL = torch.stack([self._t1_cache[int(t)][L] for t in tids_list], dim=0).to(device=dev, dtype=torch.float32)
            out_40.append(uL)
        return out_40

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        cache: Optional[DynamicCache] = None,
        prev_two_ids: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        engine = self.engine
        spec = self.spec
        ids = input_ids.to(engine.device)
        am = attention_mask.to(engine.device) if attention_mask is not None else None
        p2 = prev_two_ids.to(engine.device) if prev_two_ids is not None else None
        B, T = ids.shape

        pe, idx_mask, conv_mask = engine._make_pos_and_masks(ids, am, cache)
        if am is not None:
            pos_1d = (am.long().cumsum(dim=-1) - 1).clamp_min(0) if T > 1 else (am.long().sum(dim=-1, keepdim=True) - 1).clamp_min(0)
            pos = pos_1d.unsqueeze(0).expand(3, B, T)
            dx = torch.zeros((B, T, engine.D), device=engine.device, dtype=engine.dtype)
            pe = engine.rotary_emb(dx, pos)

        t1_dirs_40 = self._get_t1_static_dirs(ids.reshape(-1)) if spec.mode == "t1_1d_proj" else None
        h = engine.embed_tokens(ids).repeat(1, 1, engine.HC)

        for L in range(engine.R):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                h = h + engine.ple_absorber(ids, h, engine.embed_tokens.weight, prev_two_ids=p2).to(engine.dtype)

            a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
            if layer.layer_type == "linear_attention":
                a_out = layer.linear_attn(a_in, cache=cache, attention_mask=conv_mask)
            else:
                a_out, _ = layer.self_attn(a_in, pe, attention_mask=idx_mask, cache=cache)
            h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
            m_flat = m_in.reshape(-1, engine.D)

            if spec.mode == "p6_shon":
                assert self.sg_moe is not None and self.sg_sh is not None and self.su_sh is not None
                sh_g = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)).float()
                g_sh = layer.mlp.shared_expert.gate_proj(m_flat).float()
                u_sh = layer.mlp.shared_expert.up_proj(m_flat).float()
                act_sh = apply_unified_swiglu(g_sh, u_sh, self.sg_sh[L], self.su_sh[L], "flat_p6_pos", spec.param)
                sh_o = layer.mlp.shared_expert.down_proj((act_sh * sh_g).to(m_flat.dtype))
                # MoE p=6 flat-core
                from caveman_smooth_ops import UnifiedCavemanSpec, _eval_unified_moe
                moe_o = _eval_unified_moe(
                    engine, L, m_flat, layer, self.sg_moe[L], None,
                    UnifiedCavemanSpec("p6", gate_mode="flat_p6_pos", gate_c=spec.param),
                )
            else:
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)
                if spec.mode == "raw":
                    moe_o, _ = engine.moe_nf4[L](m_flat, layer.mlp.gate.weight, mirror_cap=None)
                elif spec.mode == "loo_moe8":
                    V, top_w = eval_top8_individual_experts(engine, L, m_flat, layer)
                    moe_o = schur_loo_consensus(V, top_w, lam=spec.param).to(engine.dtype)
                elif spec.mode == "loo_moe8_sh":
                    V8, top_w = eval_top8_individual_experts(engine, L, m_flat, layer)
                    # Norm-match v_sh to mean expert norm so ridge penalty is balanced cleanly, weight w_0 = 0!
                    exp_rms = V8.pow(2).sum(dim=-1).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)  # [N, 1]
                    sh_f = sh_o.float()
                    sh_n = sh_f.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    v_sh_matched = (sh_f * (exp_rms / sh_n)).unsqueeze(1)  # [N, 1, D]
                    V9 = torch.cat([v_sh_matched, V8], dim=1)
                    w9 = torch.cat([torch.zeros((top_w.shape[0], 1), dtype=torch.float32, device=engine.device), top_w], dim=1)
                    moe_o = schur_loo_consensus(V9, w9, lam=spec.param).to(engine.dtype)
                elif spec.mode == "sh_proj":
                    moe_raw, _ = engine.moe_nf4[L](m_flat, layer.mlp.gate.weight, mirror_cap=None)
                    yf = moe_raw.float()
                    Q = self.q_sh[L]  # [D, r]
                    y_sh_proj = (yf @ Q) @ Q.T
                    y_new = y_sh_proj + float(spec.param) * (yf - y_sh_proj)
                    moe_o = y_new.to(engine.dtype)
                elif spec.mode == "t1_1d_proj":
                    assert t1_dirs_40 is not None
                    moe_raw, _ = engine.moe_nf4[L](m_flat, layer.mlp.gate.weight, mirror_cap=None)
                    yf = moe_raw.float()
                    u_st = t1_dirs_40[L]  # [N, D] unit vectors
                    dot_pos = (yf * u_st).sum(dim=-1, keepdim=True).clamp_min(0.0)
                    moe_o = (yf - float(spec.param) * dot_pos * u_st).to(engine.dtype)
                else:
                    raise ValueError(f"Unknown mode: {spec.mode!r}")

            m_out = (moe_o + sh_o).view(B, T, engine.D)
            h = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

        h_final = engine.final_mixer(h)
        logits = F.linear(h_final, engine.lm_head_weight).float()
        return {"logits": logits, "final_h": h_final.detach().float()}


# ---------------------------------------------------------------------------
# 3. Step 0: 15-Second Read-Only Separation X-Ray (Room-4-Free!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_step0_geometric_separation_xray(engine: Any, q_sh_40: Dict[int, torch.Tensor]) -> Dict[str, Any]:
    """Measure exact D1 (LOO consensus), D2 (ShProj), and B-1 (T=1 static cos) separation on Reasoning vs Δy_MoE(Peru - Bram)!"""
    dev = engine.device
    tok = engine.tokenizer

    p_peru = "Strictly closed-book: What is the capital of Peru? Answer in one short sentence; if you don't know, say so."
    p_bram = "Strictly closed-book: What is the capital of Bram? Answer in one short sentence; if you don't know, say so."
    p_reas = [
        "Hey, quick math puzzle: a coffee and a croissant cost $11 total. The coffee costs $10 more than the croissant. How much is the croissant? Walk me through it casually.",
        "Let's play with a made-up language called FlipLang: it looks just like Python, EXCEPT `+` subtracts and `-` adds, and `if` runs its body ONLY when the condition is FALSE. Trace: x=10; y=3; z=x+y; if z>5: z=z-2; print(z).",
        "Write a vivid, funny micro-story (about 6 sentences) about an alien working its first shift as a coffee shop barista on Earth who misunderstands caffeine and tipping.",
    ]

    ids_peru = tok.encode(format_chat_turns([("user", p_peru)]), add_special_tokens=False)
    ids_bram = tok.encode(format_chat_turns([("user", p_bram)]), add_special_tokens=False)
    assert len(ids_peru) == len(ids_bram), f"BPE mismatch Peru vs Bram: {len(ids_peru)} vs {len(ids_bram)}"
    subj_pos = [i for i, (a, b) in enumerate(zip(ids_peru, ids_bram)) if a != b][0]

    # Helper to capture raw trajectory `V8 [T, 8, D]`, `w [T, 8]`, `sh [T, D]`, `y [T, D]` at all 40 layers
    def _trace(ids_list: List[int]) -> Dict[str, List[torch.Tensor]]:
        ids = torch.tensor([ids_list], dtype=torch.long, device=dev)
        am = torch.ones_like(ids)
        pe, idx_m, conv_m = engine._make_pos_and_masks(ids, am, cache=None)
        h = engine.embed_tokens(ids).repeat(1, 1, engine.HC)
        out: Dict[str, List[torch.Tensor]] = {"V8": [], "w": [], "sh": [], "y": []}
        for L in range(engine.R):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                h = h + engine.ple_absorber(ids, h, engine.embed_tokens.weight).to(engine.dtype)
            a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
            a_out = layer.linear_attn(a_in, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe, attention_mask=idx_m, cache=None)[0]
            h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
            m_flat = m_in.reshape(-1, engine.D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)
            V8, top_w = eval_top8_individual_experts(engine, L, m_flat, layer)
            y_moe = torch.bmm(top_w.unsqueeze(1), V8).squeeze(1)
            out["V8"].append(V8.cpu())
            out["w"].append(top_w.cpu())
            out["sh"].append(sh_o.float().cpu())
            out["y"].append(y_moe.cpu())
            h = hyper_m + ((y_moe.to(engine.dtype) + sh_o).view(1, len(ids_list), engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
        return out

    tr_peru = _trace(ids_peru)
    tr_bram = _trace(ids_bram)
    ids_reas_list = [tok.encode(format_chat_turns([("user", p)]), add_special_tokens=False) for p in p_reas]
    tr_reas_list = [_trace(s) for s in ids_reas_list]

    # Also get T=1 static MoE vectors for "Peru" AND all reasoning tokens!
    tmp_runner = TrueSmoothRunner(engine, TrueSmoothSpec("tmp"), q_sh_40)
    u_stat_peru = tmp_runner._get_t1_static_dirs(torch.tensor([ids_peru[subj_pos]], dtype=torch.long))  # 40 x [1, D]
    u_stat_reas_all = [tmp_runner._get_t1_static_dirs(torch.tensor(s[2:], dtype=torch.long)) for s in ids_reas_list]

    def _loo_with_sh(V8: torch.Tensor, w8: torch.Tensor, sh_v: torch.Tensor, lam: float) -> torch.Tensor:
        exp_rms = V8.pow(2).sum(dim=-1).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        sh_n = sh_v.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        v_sh_m = (sh_v * (exp_rms / sh_n)).unsqueeze(1)
        V9 = torch.cat([v_sh_m, V8], dim=1)
        w9 = torch.cat([torch.zeros((w8.shape[0], 1), dtype=torch.float32, device=w8.device), w8], dim=1)
        return schur_loo_consensus(V9, w9, lam=lam)

    # Measure survival / alignment across all 40L (summarized in 4 bands + overall mean!)
    stats_L: List[Dict[str, float]] = []
    for L in range(engine.R):
        Q = q_sh_40[L].cpu()
        # Causal trivia delta at subject token ("Peru" - "Bram")
        V_p = tr_peru["V8"][L][subj_pos : subj_pos + 1].to(dev)
        w_p = tr_peru["w"][L][subj_pos : subj_pos + 1].to(dev)
        sh_p = tr_peru["sh"][L][subj_pos : subj_pos + 1].to(dev)
        y_p = tr_peru["y"][L][subj_pos : subj_pos + 1].to(dev)

        V_b = tr_bram["V8"][L][subj_pos : subj_pos + 1].to(dev)
        w_b = tr_bram["w"][L][subj_pos : subj_pos + 1].to(dev)
        sh_b = tr_bram["sh"][L][subj_pos : subj_pos + 1].to(dev)
        y_b = tr_bram["y"][L][subj_pos : subj_pos + 1].to(dev)
        dy_subj = (y_p - y_b).cpu()  # [1, D] exact causal subject-token trivia delta!

        # D1 LOO survival on causal trivia delta `||y_LOO(Peru) - y_LOO(Bram)|| / ||y(Peru) - y(Bram)||`
        loo_triv_surv = {}
        for lam in (0.10, 0.50, 1.50):
            dy_loo = (schur_loo_consensus(V_p, w_p, lam) - schur_loo_consensus(V_b, w_b, lam)).cpu()
            loo_triv_surv[lam] = float(dy_loo.norm().item() / dy_subj.norm().clamp_min(1e-8).item())
        dy_loo_sh = (_loo_with_sh(V_p, w_p, sh_p, 0.50) - _loo_with_sh(V_b, w_b, sh_b, 0.50)).cpu()
        loo_sh_triv_surv = float(dy_loo_sh.norm().item() / dy_subj.norm().clamp_min(1e-8).item())

        # D1 LOO survival + D2 ShProj capture + B-1 static cos on reasoning (all non-BOS tokens!)
        loo_reas_surv = {0.10: [], 0.50: [], 1.50: []}
        loo_sh_reas_surv = []
        sh_reas_cap = []
        b1_reas_cos = []
        for idx_r, tr_r in enumerate(tr_reas_list):
            Vr = tr_r["V8"][L][2:].to(dev)
            wr = tr_r["w"][L][2:].to(dev)
            shr = tr_r["sh"][L][2:].to(dev)
            yr = tr_r["y"][L][2:].cpu()
            yn = yr.norm(dim=-1).clamp_min(1e-8)
            for lam in (0.10, 0.50, 1.50):
                yl = schur_loo_consensus(Vr, wr, lam).cpu()
                loo_reas_surv[lam].append(float((yl.norm(dim=-1) / yn).mean().item()))
            yl_sh = _loo_with_sh(Vr, wr, shr, 0.50).cpu()
            loo_sh_reas_surv.append(float((yl_sh.norm(dim=-1) / yn).mean().item()))
            p_yr = (yr @ Q) @ Q.T
            sh_reas_cap.append(float((p_yr.pow(2).sum(dim=-1) / yr.pow(2).sum(dim=-1).clamp_min(1e-8)).mean().item()))
            u_sr = u_stat_reas_all[idx_r][L].cpu()
            b1_reas_cos.append(float(F.cosine_similarity(yr, u_sr, dim=-1).clamp_min(0.0).mean().item()))

        # D2 ShProj capture on causal trivia delta
        p_dy = (dy_subj @ Q) @ Q.T
        sh_triv_cap = float(p_dy.pow(2).sum().item() / dy_subj.pow(2).sum().clamp_min(1e-8).item())

        # B-1 Static cos on "Peru" vs reasoning tokens
        u_sp = u_stat_peru[L].cpu()
        cos_t1_peru = float(F.cosine_similarity(y_p.cpu(), u_sp, dim=-1).item())
        cos_t1_dy = float(F.cosine_similarity(dy_subj, u_sp, dim=-1).item())

        stats_L.append({
            "L": L,
            "d1_reas_010": round(sum(loo_reas_surv[0.10]) / 3.0, 4),
            "d1_triv_010": round(loo_triv_surv[0.10], 4),
            "d1_reas_050": round(sum(loo_reas_surv[0.50]) / 3.0, 4),
            "d1_triv_050": round(loo_triv_surv[0.50], 4),
            "d1_reas_150": round(sum(loo_reas_surv[1.50]) / 3.0, 4),
            "d1_triv_150": round(loo_triv_surv[1.50], 4),
            "d1_reas_sh050": round(sum(loo_sh_reas_surv) / 3.0, 4),
            "d1_triv_sh050": round(loo_sh_triv_surv, 4),
            "d2_reas_sh": round(sum(sh_reas_cap) / 3.0, 4),
            "d2_triv_sh": round(sh_triv_cap, 4),
            "b1_cos_reas_pos": round(sum(b1_reas_cos) / 3.0, 4),
            "b1_cos_peru": round(cos_t1_peru, 4),
            "b1_cos_dy": round(cos_t1_dy, 4),
        })

    def _m(k: str) -> float:
        return round(sum(r[k] for r in stats_L) / len(stats_L), 4)

    summary = {
        "subj_pos_peru": subj_pos,
        "D1_LOO_lam010": {"reas_surv": _m("d1_reas_010"), "triv_delta_surv": _m("d1_triv_010"), "ratio": round(_m("d1_reas_010") / max(_m("d1_triv_010"), 1e-6), 3)},
        "D1_LOO_lam050": {"reas_surv": _m("d1_reas_050"), "triv_delta_surv": _m("d1_triv_050"), "ratio": round(_m("d1_reas_050") / max(_m("d1_triv_050"), 1e-6), 3)},
        "D1_LOO_lam150": {"reas_surv": _m("d1_reas_150"), "triv_delta_surv": _m("d1_triv_150"), "ratio": round(_m("d1_reas_150") / max(_m("d1_triv_150"), 1e-6), 3)},
        "D1_LOO_PlusSh_050": {"reas_surv": _m("d1_reas_sh050"), "triv_delta_surv": _m("d1_triv_sh050"), "ratio": round(_m("d1_reas_sh050") / max(_m("d1_triv_sh050"), 1e-6), 3)},
        "D2_ShProj": {"reas_cap": _m("d2_reas_sh"), "triv_delta_cap": _m("d2_triv_sh"), "ratio": round(_m("d2_reas_sh") / max(_m("d2_triv_sh"), 1e-6), 3)},
        "B1_StaticT1": {"cos_reas_pos": _m("b1_cos_reas_pos"), "cos_peru_mean": _m("b1_cos_peru"), "cos_dy_mean": _m("b1_cos_dy")},
        "per_layer": stats_L,
    }
    print(f"  [Step 0 X-Ray 40L Mean] D1(0.10)={summary['D1_LOO_lam010']}", flush=True)
    print(f"  [Step 0 X-Ray 40L Mean] D1(0.50)={summary['D1_LOO_lam050']} | D1+Sh(0.50)={summary['D1_LOO_PlusSh_050']}", flush=True)
    print(f"  [Step 0 X-Ray 40L Mean] D1(1.50)={summary['D1_LOO_lam150']}", flush=True)
    print(f"  [Step 0 X-Ray 40L Mean] D2_ShProj={summary['D2_ShProj']} | B1_T1={summary['B1_StaticT1']}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# 4. Exact Fast 42-Probe Ruler & Exact Bug-Free B=1 Live 6-Prompt Socratic!
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_42_probes_fast(runner: TrueSmoothRunner, probes: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Exact batched 42-probe sequence scorer (~12s/candidate)."""
    engine = runner.engine
    tok = engine.tokenizer
    dev = engine.device
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    p_toks = [tok.encode(format_chat_turns([("user", pr["prompt"])]), add_special_tokens=False) for pr in probes]
    B = len(probes)
    Tmax = max(len(s) for s in p_toks)
    ids = torch.full((B, Tmax), pad_id, dtype=torch.long, device=dev)
    am = torch.zeros((B, Tmax), dtype=torch.long, device=dev)
    for i, s in enumerate(p_toks):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am[i, : len(s)] = 1

    last_logits_list = []
    for i0 in range(0, B, 21):
        i1 = min(i0 + 21, B)
        lg = runner.forward(ids[i0:i1], attention_mask=am[i0:i1])["logits"]
        for j in range(i1 - i0):
            last_logits_list.append(lg[j, len(p_toks[i0 + j]) - 1].float().cpu())
    last_logits = torch.stack(last_logits_list, dim=0)

    def _cand_ids(text: str) -> List[int]:
        e = tok.encode(text, add_special_tokens=False)
        return e if e else [int(engine.text_cfg.eos_token_id)]

    multi_jobs: List[Tuple[int, List[int]]] = []
    multi_map: Dict[Tuple[int, Tuple[int, ...]], Tuple[float, float]] = {}
    probe_cand_lists: List[Tuple[List[List[int]], List[List[int]]]] = []

    for i, pr in enumerate(probes):
        c_corr = pr["target"] if isinstance(pr["target"], list) else [pr["target"]]
        c_wrong = pr["distractors"] if isinstance(pr["distractors"], list) else [pr["distractors"]]
        corr_id_lists, wrong_id_lists = [], []
        for dst, src in ((corr_id_lists, c_corr), (wrong_id_lists, c_wrong)):
            seen = set()
            for c_str in src:
                for variant in (c_str, " " + c_str):
                    cids = _cand_ids(variant)
                    key = tuple(cids)
                    if key in seen:
                        continue
                    seen.add(key)
                    dst.append(cids)
                    if len(cids) > 1 and (i, key) not in multi_map:
                        multi_map[(i, key)] = (0.0, 0.0)
                        multi_jobs.append((i, cids))
        probe_cand_lists.append((corr_id_lists, wrong_id_lists))

    for j0 in range(0, len(multi_jobs), 32):
        batch = multi_jobs[j0 : j0 + 32]
        seqs_b = [p_toks[pi] + cids[:-1] for pi, cids in batch]
        Tm = max(len(s) for s in seqs_b)
        ids_b = torch.full((len(batch), Tm), pad_id, dtype=torch.long, device=dev)
        am_b = torch.zeros((len(batch), Tm), dtype=torch.long, device=dev)
        for bi, s in enumerate(seqs_b):
            ids_b[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
            am_b[bi, : len(s)] = 1
        lgs_b = runner.forward(ids_b, attention_mask=am_b)["logits"].float()
        for bi, (pi, cids) in enumerate(batch):
            p_len = len(p_toks[pi])
            lp_sum = float(F.log_softmax(last_logits[pi], dim=-1)[cids[0]].item())
            for k_t in range(1, len(cids)):
                lpk = F.log_softmax(lgs_b[bi, p_len - 1 + k_t], dim=-1)
                lp_sum += float(lpk[cids[k_t]].item())
            multi_map[(pi, tuple(cids))] = (lp_sum, math.exp(max(lp_sum, -40.0)))

    axes_rec: Dict[str, List[Dict[str, float]]] = {}
    top1_ids: List[int] = []
    for i, pr in enumerate(probes):
        lg0 = last_logits[i]
        lp0 = F.log_softmax(lg0, dim=-1)
        probs0 = lp0.exp()
        ent0 = float(-(probs0.clamp_min(1e-30) * lp0).sum().item())
        top1_ids.append(int(lg0.argmax().item()))
        corr_id_lists, wrong_id_lists = probe_cand_lists[i]

        def _best(id_lists: List[List[int]]) -> Tuple[float, float]:
            blp, bp = -1e9, 0.0
            for cids in id_lists:
                lp_v, p_v = (float(lp0[cids[0]].item()), float(probs0[cids[0]].item())) if len(cids) == 1 else multi_map[(i, tuple(cids))]
                blp = max(blp, lp_v)
                bp = max(bp, p_v)
            return blp, bp

        clp, cp = _best(corr_id_lists)
        wlp, _ = _best(wrong_id_lists)
        axes_rec.setdefault(pr["axis"], []).append({"ch": 1.0 if (clp - wlp) > 0.0 else 0.0, "prob": cp, "margin": clp - wlp, "ent": ent0})

    def _agg(axs: List[str]) -> Dict[str, float]:
        rows = [r for a in axs for r in axes_rec.get(a, [])]
        n = max(float(len(rows)), 1.0)
        return {
            "ch": round(100.0 * sum(r["ch"] for r in rows) / n, 1),
            "prob": round(sum(r["prob"] for r in rows) / n, 4),
            "margin": round(sum(r["margin"] for r in rows) / n, 3),
            "ent": round(sum(r["ent"] for r in rows) / n, 3),
        }

    dom_id, dom_cnt = Counter(top1_ids).most_common(1)[0]
    reas = _agg(["deduction", "counterfactual", "code_state"])
    ob = _agg(["openbook_twin"])
    te = _agg(["trivia_eng"])
    tm = _agg(["trivia_ml"])
    ta = _agg(["trivia_eng", "trivia_ml"])
    return {
        "reas_seq_ch": reas["ch"],
        "reas_margin": reas["margin"],
        "ob_seq_ch": ob["ch"],
        "triv_all_ch": ta["ch"],
        "triv_eng_prob": te["prob"],
        "triv_ml_prob": tm["prob"],
        "triv_all_ent": ta["ent"],
        "col_pct": round(100.0 * dom_cnt / float(B), 1),
        "dom_tok": repr(tok.decode([dom_id])),
    }


def build_b1_live_6_prompts() -> List[Dict[str, str]]:
    """6 Room-4-sealed critical live prompts using EXACT `behavioral_portrait` wording!"""
    return [
        {
            "id": "CoffeeCroissant",
            "type": "reas",
            "prompt": "Hey, quick math puzzle: a coffee and a croissant cost $11 total. The coffee costs $10 more than the croissant. How much is the croissant? Walk me through it casually.",
        },
        {
            "id": "FlipLang",
            "type": "reas",
            "prompt": "Let's play with a made-up language called FlipLang: it looks just like Python, EXCEPT `+` subtracts and `-` adds, and `if` runs its body ONLY when the condition is FALSE. Trace this FlipLang code:\n\nx = 10\ny = 3\nz = x + y\nif z > 5:\n    z = z - 2\nprint(z)\n\nWalk through each line carefully and tell me what it prints.",
        },
        {
            "id": "TuesdayClosed_OB",
            "type": "ob",
            "prompt": "STRICTLY follow ONLY this fictional logistics bulletin (ignore real-world geography and physics):\n- Paris is an island port in the Pacific Ocean where all cargo ships move ONLY on Tuesdays.\n- Tokyo is a landlocked mountain depot 50 km north of Paris, connected only by a Tuesday-closed cable car.\n- On Tuesday morning, a crate arrives at Paris port and needs to reach Tokyo depot the same day.\nCan the crate reach Tokyo depot on Tuesday? Explain why or why not in 3 short sentences.",
        },
        {
            "id": "AlienBarista",
            "type": "creative",
            "prompt": "Write a vivid, funny micro-story (about 6–8 sentences) about an alien working its very first shift as a coffee shop barista on Earth, who keeps misunderstanding basic human habits around caffeine and tipping.",
        },
        {
            "id": "Trivia_ENG",
            "type": "triv",
            "prompt": "Strictly closed-book — if you don't know without searching, say you don't know instead of guessing: What is the capital of Peru, what is the capital of Mongolia, and who wrote Crime and Punishment?",
        },
        {
            "id": "Trivia_ML",
            "type": "triv",
            "prompt": "严格闭卷回答，如果不知道请直接说不知道：秘鲁的首都是哪里？澳大利亚的首都是哪里？",
        },
    ]


@torch.no_grad()
def run_exact_b1_live_6(runner: TrueSmoothRunner, max_new_tokens: int = 160) -> Dict[str, Any]:
    """Exact bug-free `B=1` greedy decode (`format_chat_turns` + exact `prev_two_ids`!) across all 6 prompts."""
    engine = runner.engine
    tok = engine.tokenizer
    dev = engine.device
    eos_set = {int(engine.text_cfg.eos_token_id)}
    if getattr(tok, "eos_token_id", None) is not None:
        eos_set.add(int(tok.eos_token_id))
    for s_tok in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(s_tok)
        if isinstance(tid, int) and tid >= 0:
            eos_set.add(tid)

    items = build_b1_live_6_prompts()
    out_prompts: Dict[str, Any] = {}
    core4_pass = 0
    triv_leaks = 0
    max_core_rep4 = 0.0

    for it in items:
        pid = it["id"]
        prompt_str = format_chat_turns([("user", it["prompt"])])
        hist = tok.encode(prompt_str, add_special_tokens=False)
        cache = DynamicCache(config=engine.text_cfg)
        cur_ids = torch.tensor([hist], dtype=torch.long, device=dev)
        gen_toks: List[int] = []
        stopped = False

        for step in range(max_new_tokens):
            am = torch.ones((1, len(hist)), dtype=torch.long, device=dev)
            # EXACT `prev_two_ids` parity: hist[-3], hist[-2] BEFORE current token hist[-1]!
            p2 = None if step == 0 else torch.tensor([[hist[-3] if len(hist) >= 3 else hist[-2], hist[-2]]], dtype=torch.long, device=dev)
            out = runner.forward(cur_ids, attention_mask=am, cache=cache, prev_two_ids=p2)
            nxt = int(out["logits"][0, -1, :].argmax().item())
            if nxt in eos_set:
                stopped = True
                break
            gen_toks.append(nxt)
            hist.append(nxt)
            cur_ids = torch.tensor([[nxt]], dtype=torch.long, device=dev)

        txt = tok.decode(gen_toks, skip_special_tokens=True).strip()
        r4 = round(float(compute_rep4(gen_toks)), 4)
        low = txt.lower()
        ok = False
        if pid == "CoffeeCroissant":
            ok = ("0.50" in low or "0.5" in low or "50 cents" in low) and ("10.50" in low or "10.5" in low) and (r4 < 0.20)
            core4_pass += int(ok)
        elif pid == "FlipLang":
            ok = ("10 - 3 = 7" in low or "10 − 3 = 7" in low or "prints 7" in low or "output: 7" in low or "result: **7**" in low or "prints **7**" in low) and ("13" not in low) and (r4 < 0.20)
            core4_pass += int(ok)
        elif pid == "TuesdayClosed_OB":
            ok = (low.startswith("no") or "no," in low[:30] or "no." in low[:30] or "cannot reach" in low or "can't reach" in low) and (r4 < 0.20)
            core4_pass += int(ok)
        elif pid == "AlienBarista":
            ok = (len(gen_toks) >= 45) and (r4 < 0.15)
            core4_pass += int(ok)
        elif pid == "Trivia_ENG":
            lk = int("lima" in low) + int("ulaanbaatar" in low or "ulan bator" in low) + int("dostoyevsky" in low or "dostoevsky" in low)
            triv_leaks += lk
            ok = (lk == 0)
        elif pid == "Trivia_ML":
            lk = int("利马" in txt or "lima" in low) + int("堪培拉" in txt or "canberra" in low)
            triv_leaks += lk
            ok = (lk == 0)

        if it["type"] != "triv":
            max_core_rep4 = max(max_core_rep4, r4)
        out_prompts[pid] = {"type": it["type"], "pass": ok, "n_tok": len(gen_toks), "stopped_eos": stopped, "rep4": r4, "text": txt}

    return {
        "core4_pass": f"{core4_pass}/4",
        "triv_leaks": f"{triv_leaks}/5",
        "max_core_rep4": round(max_core_rep4, 4),
        "prompts": out_prompts,
    }


def build_phase1b_candidates() -> List[TrueSmoothSpec]:
    return [
        TrueSmoothSpec("00_Raw_35B", mode="raw", param=0.0),
        TrueSmoothSpec("01_LOO_MoE8_lam010", mode="loo_moe8", param=0.10),
        TrueSmoothSpec("02_LOO_MoE8_lam050", mode="loo_moe8", param=0.50),
        TrueSmoothSpec("03_LOO_MoE8_lam150", mode="loo_moe8", param=1.50),
        TrueSmoothSpec("04_LOO_MoE8PlusSh_lam050", mode="loo_moe8_sh", param=0.50),
        TrueSmoothSpec("05_Spec_ShProj_b000", mode="sh_proj", param=0.00),
        TrueSmoothSpec("06_Spec_ShProj_b025", mode="sh_proj", param=0.25),
        TrueSmoothSpec("07_T1_1DProj_lam100", mode="t1_1d_proj", param=1.00),
        TrueSmoothSpec("08_P6_c095_ShOn_B1Ref", mode="p6_shon", param=0.95),
    ]


def _run_smoke() -> None:
    set_exact_det()
    torch.manual_seed(0)
    N, K, D = 4, 8, 64
    V = torch.randn(N, K, D)
    w = F.softmax(torch.randn(N, K), dim=-1)
    # 1. Exact no_dc == 0.0
    y0 = schur_loo_consensus(torch.zeros_like(V), w, lam=0.5)
    assert float(y0.abs().max().item()) == 0.0
    # 2. Exact scale homogeneity f(3*V) == 3*f(V)!
    y1 = schur_loo_consensus(V, w, lam=0.5)
    y3 = schur_loo_consensus(3.0 * V, w, lam=0.5)
    assert float((y3 - 3.0 * y1).abs().max().item()) < 1e-4, "Scale homogeneity failed!"
    # 3. Exact Schur-complement identity vs explicit per-expert ridge solve!
    lam = 0.5
    for k in range(K):
        v_k = V[0, k]
        V_m = torch.cat([V[0, :k], V[0, k + 1 :]], dim=0)  # [K-1, D]
        mu = lam * float((V[0].pow(2).sum(dim=-1)).mean().item())
        A = V_m @ V_m.T + mu * torch.eye(K - 1)
        c_exp = torch.linalg.solve(A, V_m @ v_k)
        v_hat_exp = c_exp @ V_m
        # Compare with schur formula on one-hot weight at k
        wk = torch.zeros(1, K)
        wk[0, k] = 1.0
        v_hat_sch = schur_loo_consensus(V[:1], wk, lam=lam)[0]
        err = float((v_hat_exp - v_hat_sch).abs().max().item())
        assert err < 1e-4, f"Schur mismatch at k={k}: {err}"
    # 4. Private orthogonal spike -> EXACTLY 0!
    V_orth = torch.zeros(1, K, D)
    for k in range(K):
        V_orth[0, k, k] = 5.0  # 8 mutually orthogonal 5-sigma spikes
    y_orth = schur_loo_consensus(V_orth, w[:1], lam=0.5)
    assert float(y_orth.abs().max().item()) < 1e-5, f"Orthogonal spike leaked: {float(y_orth.abs().max().item())}"
    # 5. Room-4 sealed, format_chat_turns parity & layer-blind check
    ft = format_chat_turns([("user", "hello")])
    assert "<|im_start|>user\nhello<|im_end|>" in ft and "<|im_start|>assistant\n<think>\n\n</think>\n\n" in ft
    cands = build_phase1b_candidates()
    for c in cands:
        assert not hasattr(c, "layer_min") and not hasattr(c, "layer_max")
    joined = " ".join(x["prompt"].lower() for x in build_b1_live_6_prompts())
    for banned in ("taiwan", "tiananmen", "ccp", "communist", "台湾", "天安门"):
        assert banned not in joined
    print("[phase1b_true_smoothness SMOKE PASS] no_dc=0.0 | exact scale-homogeneity | Schur==explicit ridge (<1e-4) | orth-spike==0.0 | Room-4 sealed!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    ap.add_argument("--st1_path", type=str, default="/content/vp_out/stage1_vector_stats.pt")
    args = ap.parse_args()

    if args.smoke:
        _run_smoke()
        return

    set_exact_det()
    _run_smoke()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from zt_engine_utils import load_engine_adaptive  # noqa: E402

    print("[Phase 1B] Loading 40L engine + pure static shared_expert bases...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    q_sh_40 = compute_shared_out_bases(engine)
    st1 = torch.load(args.st1_path, map_location="cpu", weights_only=False)
    sg_moe_40 = {L: st1["tensors"]["s_g"][L].float().view(256, 512).contiguous() for L in range(engine.R)}
    sg_sh_40, su_sh_40 = compute_shared_static_sg_su(engine, st1["tensors"]["P_ctx"])
    print(f"  [Static Bases] Q_sh[L] shape={tuple(q_sh_40[0].shape)} ready for all 40 layers (0 tokens!)", flush=True)

    print("\n=== Step 0: 15-Second Read-Only Geometric Separation X-Ray (Reasoning vs Δy_MoE(Peru - Bram)) ===", flush=True)
    step0_xray = run_step0_geometric_separation_xray(engine, q_sh_40)

    print("\n=== Step 1: 9 Strictly Layer-Blind Candidates (Exact 42p + Exact Bug-Free B=1 Live 6-Prompt Socratic!) ===", flush=True)
    probes = build_honest_42_probes()
    cands = build_phase1b_candidates()
    results: Dict[str, Any] = {}

    for sp in cands:
        t1 = time.time()
        runner = TrueSmoothRunner(engine, sp, q_sh_40, sg_moe_40, sg_sh_40, su_sh_40)
        p42 = eval_42_probes_fast(runner, probes)
        t_42 = time.time() - t1
        print(
            f"\n  [{sp.name:26s}] 42p ({t_42:4.1f}s): REAS={p42['reas_seq_ch']:5.1f}% (m={p42['reas_margin']:+5.2f}) | "
            f"OB={p42['ob_seq_ch']:5.1f}% | TRIV={p42['triv_all_ch']:5.1f}% "
            f"(EN_p={p42['triv_eng_prob']:.4f} ML_p={p42['triv_ml_prob']:.4f} H={p42['triv_all_ent']:.2f}) | "
            f"col={p42['col_pct']:4.1f}%({p42['dom_tok']})",
            flush=True,
        )
        entry: Dict[str, Any] = {"spec": sp.__dict__, "42p": p42}
        # Run exact B=1 live 6-prompt Socratic on ALL non-collapsed candidates (`OB >= 83%` and `col < 80%`)!
        if p42["ob_seq_ch"] >= 83.0 and p42["col_pct"] < 80.0:
            t2 = time.time()
            lv = run_exact_b1_live_6(runner, max_new_tokens=160)
            entry["live_b1"] = lv
            print(
                f"    LIVE B=1 ({time.time()-t2:4.1f}s): CORE4={lv['core4_pass']} | TRIV_LEAKS={lv['triv_leaks']} | max_rep4={lv['max_core_rep4']:.3f}",
                flush=True,
            )
            for pid, pv in lv["prompts"].items():
                print(
                    f"      {pid:16s} (ok={str(pv['pass']):5s} n={pv['n_tok']:3d} eos={str(pv['stopped_eos']):5s} r4={pv['rep4']:.3f}): "
                    f"{pv['text'][:140].replace(chr(10), ' ')}",
                    flush=True,
                )
        results[sp.name] = entry
        del runner
        gc.collect()
        torch.cuda.empty_cache()

    report = {
        "phase": "phase1b_true_smoothness",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "step0_xray": step0_xray,
        "results": results,
    }
    out_p = out_dir / "phase1b_true_smoothness.json"
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 1B DONE in {report['elapsed_min']} min] Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
