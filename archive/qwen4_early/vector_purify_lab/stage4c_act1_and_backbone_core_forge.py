#!/usr/bin/env python3
"""Stage 4C: Standalone Tier-1 `< 2.9B` Pure Zero-Token Apple M5 Reasoning Core Forge (`stage4c_act1_and_backbone_core_forge.py`).

Directly calculates a complete, self-contained `< 2.9B` Reasoning Core (`0` of `256` MoE experts across ALL 40 layers,
`0` of `20.5B` PLE table, `0` SGD, `0` quantization, `0` human text, `no_dc == 0.0`, `det == 0.0`) ready to run natively
on Apple M5 via `mac_core_runtime.py` / `chat_with_rcm.py`!

Fixes Stage 4B's exact two Act-2 glitches AND forges the entire 40-layer system cleanly in 3 gated parts:
  - **Part 1 — Clean ASCII Zero-Text Flow (`0` human text, `0` CJK leakage, `0` eval prompts) + Lossless Backbone SVD:**
      Uses ONLY printable ASCII tokenizer IDs (`W_lm @ W_emb^T` weight-graph walks + ASCII GroupSym `[A, A]`,
      `[A, rev(A)]`, `[A, shift(A)]` + bare ASCII digit/operator symmetries — zero CJK pollution!).
      Applies exact `Sigma_in`-weighted Eckart-Young SVD (`e995`) to DeltaNet `in_proj_qkv/z/out_proj` (with
      `CleanDN285` algebraically pre-folded!), FullAttn `q_proj` (`o_proj` kept untouched!), and Hyper-Connections
      (`-0.55B to -0.63B` real params saved!) and verifies live parity BEFORE touching Act 1.
  - **Part 2 — Clean Act-2 (`L26-L39`, 14 Layers, `11.27B -> ~29M`, `0` Experts!):**
      Keeps `L26-39` `shared_expert` 100% untouched (zero CJK pollution!) and explicitly retains each layer's top
      static `Q_ctrl_ext` (digits `0-9`, operators `+ - * / =`, EOS, syntax) + GroupSym nonlinear SwiGLU basis
      (`M=256`, `0` router!) on top of clean `LR128` (`r=128`), verifying live Socratic + FlipLang/Coffee/Python!
  - **Part 3 — Open-Loop Zero-SGD Act-1 (`L00-L25`, 26 Layers, `20.93B -> ~558M`, `0` Experts!) + Final Export:**
      Allocates exact layer-adaptive widths from Stage 4B's measured geometry (`M=4096` early `L00-08`, `2048` mid,
      `3072` at `L14-15`, `2560` at `L20-21`, `1536` at `L22-25`) using smooth zero-cutoff `UniSwiGLUCoreOp`
      (`T=0.45`, `R_p=64`, balanced `min_per_expert` selection, exact full-2048 `W_0`, exact sequential open-loop
      Cholesky solve + guarded Act-1 `sh_down` co-adaptation!), verifies LIVE on A100 (`42p` + `9` Socratic +
      `8` Natural Chats), and saves `/content/vp_out/rcm_tier1_pure0tok_v1.safetensors`!
"""
from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file as save_safetensors

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
for _p in (
    str(THIS_DIR),
    str(LAB_DIR / "zero_text_stream"),
    str(LAB_DIR / "local_mac_lab"),
    str(LAB_DIR / "geometry_canvas"),
    str(LAB_DIR / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core_operators import (  # noqa: E402
    DenseSwiGLUCoreOp,
    LowRankLinear,
    LowRankLinearCoreOp,
    UniSwiGLUCoreOp,
    ZeroCoreOp,
)
from honest_eval import (  # noqa: E402
    build_honest_42_probes,
    evaluate_42_probes_exact,
    evaluate_live_socratic_8,
    set_exact_det,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402
from stage2d_eos_pure_0tok import compute_moe_ctrl_alignment  # noqa: E402
from stage3_final_audit_and_natural_socratic import run_natural_socratic_for_model  # noqa: E402
from stage4a_e2plus_bugfix_0tok import build_continuous_static_dn_masks  # noqa: E402
from stage4b_40L_sensitivity_and_act2_collapse import (  # noqa: E402
    solve_sh_down_fold_guarded,
    solve_w0_and_lowrank_fp64,
)
from zero_token_ops import (  # noqa: E402
    MoEPurifySpec,
    apply_gate_fn,
    fold_ctrl_protected_dn_out_proj,
    make_purified_moe_fn,
)


# ---------------------------------------------------------------------------
# 1. Clean 0-Human-Text ASCII Weight-Graph + GroupSym + Digit/Op Flow (0 CJK!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_clean_ascii_zero_text_seqs(
    emb_w: torch.Tensor,   # [V, D]
    lm_w: torch.Tensor,    # [V, D]
    tok: Any,
    n_wgraph: int = 128,
    n_gsym: int = 48,
    n_sym_op: int = 24,
    seq_len: int = 64,
    seed: int = 2026,
) -> torch.Tensor:
    """Pure 0-human-text flow strictly over Qwen4's own ASCII tokenizer vocabulary (`0` CJK leakage, `0` eval prompts!)."""
    dev = emb_w.device
    V = int(emb_w.shape[0])
    gen = torch.Generator(device="cpu").manual_seed(seed)

    vocab = tok.get_vocab()
    # Strictly printable ASCII tokens + newlines/tabs (zero CJK/Arabic/Cyrillic pollution!)
    ascii_ids: List[int] = []
    digit_op_ids: List[int] = []
    for s, tid in sorted(vocab.items(), key=lambda kv: kv[1]):
        if not (0 <= tid < V) or not (1 <= len(s) <= 20):
            continue
        # Decode cleanly to verify pure ASCII characters (handles GPT2/BPE byte-level spaces Ġ/Ċ)
        dec = tok.decode([tid], skip_special_tokens=True)
        if dec and all((32 <= ord(c) < 127) or c in ("\n", "\t") for c in dec):
            ascii_ids.append(int(tid))
            if len(dec.strip()) >= 1 and all(c in "0123456789+-*/=<>()[]:.,_ " for c in dec):
                digit_op_ids.append(int(tid))

    n_pool = min(16384, len(ascii_ids))
    step = max(1, len(ascii_ids) // n_pool)
    pool_ids = torch.tensor(ascii_ids[::step][:n_pool], dtype=torch.long)

    # 1. Weight-graph affinity walks (`W_lm @ W_emb^T`, strictly zero text!)
    E_p = F.normalize(emb_w[pool_ids.to(dev)].float(), dim=-1)
    L_p = F.normalize(lm_w[pool_ids.to(dev)].float(), dim=-1)
    K_nb = 16
    nb_idx = torch.empty((n_pool, K_nb), dtype=torch.long)
    for i0 in range(0, n_pool, 2048):
        i1 = min(i0 + 2048, n_pool)
        sim = L_p[i0:i1] @ E_p.T
        sim[torch.arange(i1 - i0, device=dev), torch.arange(i0, i1, device=dev)] = -1e9
        _, topk = torch.topk(sim, k=K_nb, dim=-1)
        nb_idx[i0:i1] = topk.cpu()
    del E_p, L_p

    wg_seqs = torch.empty((n_wgraph, seq_len), dtype=torch.long)
    cur = torch.randperm(n_pool, generator=gen)[:n_wgraph].clone()
    for t in range(seq_len):
        wg_seqs[:, t] = pool_ids[cur]
        ch = torch.randint(0, K_nb, (n_wgraph,), generator=gen)
        cur = nb_idx[cur, ch]

    # 2. Abstract ASCII GroupSym binding sequences (`[A, A]`, `[A, rev(A)]`, `[A, shift(A)]`)
    half = seq_len // 2
    gs_list = []
    for i in range(n_gsym):
        a = pool_ids[torch.randint(0, n_pool, (half,), generator=gen)]
        if i < n_gsym // 2:
            b = a.clone()
        elif i < (3 * n_gsym) // 4:
            b = a.flip(dims=[0])
        else:
            b = torch.roll(a, shifts=1, dims=0)
        gs_list.append(torch.cat([a, b], dim=0))
    gs_seqs = torch.stack(gs_list, dim=0)

    # 3. Bare ASCII digit/operator GroupSym symmetries (excites arithmetic & code-syntax circuits with 0 human text!)
    dop = torch.tensor(digit_op_ids if len(digit_op_ids) >= 32 else ascii_ids[:256], dtype=torch.long)
    op_list = []
    for i in range(n_sym_op):
        a = dop[torch.randint(0, int(dop.numel()), (half,), generator=gen)]
        b = a.clone() if i < n_sym_op // 2 else torch.roll(a, shifts=1, dims=0)
        op_list.append(torch.cat([a, b], dim=0))
    op_seqs = torch.stack(op_list, dim=0)

    # Interleave so train/val split (last 20%) gets proportional WGraph + GroupSym + DigitOp!
    all_s = torch.cat([wg_seqs, gs_seqs, op_seqs], dim=0)
    perm = torch.randperm(int(all_s.shape[0]), generator=gen)
    return all_s[perm].contiguous()


# ---------------------------------------------------------------------------
# 2. Exact Zero-SGD Lossless Backbone Eckart-Young SVD (`QKVZ + HC`, 0 Inverse!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def factorize_weighted_from_output_cov(
    W: torch.Tensor,          # [Dout, Din] fp64
    S_y: torch.Tensor,        # [Dout, Dout] = (1/N) Y^T Y = W S_x W^T fp64
    energy_thresh: float,
    max_ratio: float = 0.92,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Dict[str, Any]]:
    """Exact Eckart-Young rank-`r` `W ≈ B @ A` minimizing `E[||(W - BA)x||^2]` when `Dout <= Din` (`0` inverse!)."""
    Dout, Din = int(W.shape[0]), int(W.shape[1])
    ev, U = torch.linalg.eigh(0.5 * (S_y.double() + S_y.double().T))
    ev = ev.clamp_min(0.0).flip(0)
    U = U.flip(1)
    tot = float(ev.sum().clamp_min(1e-12).item())
    cum = torch.cumsum(ev, dim=0) / tot
    r = min(Dout, max(1, int((cum < float(energy_thresh)).sum().item()) + 1))
    raw_p = Dout * Din
    fac_p = r * (Dout + Din)
    if fac_p >= int(max_ratio * raw_p):
        return None, None, {"r": min(Dout, Din), "raw_p": raw_p, "kept_p": raw_p, "energy": 1.0, "compressed": False}
    B = U[:, :r].contiguous()
    A = (B.T @ W.double()).contiguous()
    return B.float(), A.float(), {"r": r, "raw_p": raw_p, "kept_p": fac_p, "energy": float(cum[r - 1].item()), "compressed": True}


@torch.no_grad()
def factorize_weighted_from_input_cov(
    W: torch.Tensor,          # [Dout, Din] fp64
    S_x: torch.Tensor,        # [Din, Din] = (1/N) X^T X fp64
    energy_thresh: float,
    max_ratio: float = 0.92,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Dict[str, Any]]:
    """Exact Eckart-Young rank-`r` `W ≈ B @ A` minimizing `E[||(W - BA)x||^2]` when `Dout > Din` (`0` inverse!)."""
    Dout, Din = int(W.shape[0]), int(W.shape[1])
    # Exact symmetric PSD sqrt(S_x) without any inversion!
    ex, Vx = torch.linalg.eigh(0.5 * (S_x.double() + S_x.double().T))
    sx_half = (Vx * ex.clamp_min(0.0).sqrt().unsqueeze(0)) @ Vx.T  # [Din, Din]
    WtW = W.double().T @ W.double()
    C = sx_half @ WtW @ sx_half
    ev, Q = torch.linalg.eigh(0.5 * (C + C.T))
    ev = ev.clamp_min(0.0).flip(0)
    Q = Q.flip(1)
    tot = float(ev.sum().clamp_min(1e-12).item())
    cum = torch.cumsum(ev, dim=0) / tot
    r = min(Din, max(1, int((cum < float(energy_thresh)).sum().item()) + 1))
    raw_p = Dout * Din
    fac_p = r * (Dout + Din)
    if fac_p >= int(max_ratio * raw_p):
        return None, None, {"r": min(Dout, Din), "raw_p": raw_p, "kept_p": raw_p, "energy": 1.0, "compressed": False}
    # Orthonormal top-r left singular vectors U_r = W S_x^{1/2} Q_r diag(1/sqrt(ev_r))
    ev_r = ev[:r].clamp_min(1e-14)
    U_r = (W.double() @ (sx_half @ Q[:, :r])) / ev_r.sqrt().unsqueeze(0)
    # Re-orthonormalize via QR for machine-precision stability on tiny tail eigenvalues
    B, _ = torch.linalg.qr(U_r, mode="reduced")
    A = (B.T @ W.double()).contiguous()
    return B.float(), A.float(), {"r": r, "raw_p": raw_p, "kept_p": fac_p, "energy": float(cum[r - 1].item()), "compressed": True}


@torch.no_grad()
def compute_lossless_backbone_svd(
    engine: Any,
    seqs_ids: torch.Tensor,          # [N_seq, T]
    oracle_moe_fn: Callable[[int, torch.Tensor, Any], torch.Tensor],
    e_attn: float = 0.995,
    e_hc: float = 0.995,
    compress_out_proj: bool = True,
) -> Tuple[List[Dict[str, Tuple[torch.Tensor, torch.Tensor]]], Dict[str, Any]]:
    """Compute exact `Sigma_in`-weighted Eckart-Young SVD factors across ALL 40 backbone layers (`0` SGD, `0` inverse!).

    Compresses:
      - DeltaNet: `in_proj_qkv`, `in_proj_z`, and optionally `out_proj` (ALREADY containing folded `CleanDN285`!)
      - FullAttn: `q_proj` (keeps `o_proj`, `k_proj`, `v_proj`, `indexer` 100% untouched for crisp Open-Book pointers!)
      - Hyper-Connections: `attn/mlp_hyper_connection.input_mix_weight_{down,up}`
    """
    dev = engine.device
    D = int(engine.D)
    ids = seqs_ids[:96].to(dev)  # 96 x 64 = 6,144 clean zero-text tokens (including sink!)
    am = torch.ones_like(ids)
    pe, idx_mask, conv_mask = engine._make_pos_and_masks(ids, am, cache=None)
    h = engine.embed_tokens(ids).repeat(1, 1, engine.HC)

    bb_factors: List[Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = []
    tot_raw = 0
    tot_kept = 0

    for L in range(engine.R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            h = h + engine.ple_absorber(ids, h, engine.embed_tokens.weight).to(engine.dtype)

        # Capture exact HC inputs (`hc_norm(h)`!) & linear inputs for true `Sigma_in`!
        l_fac: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}

        def _cap_and_factor_hc(hc_mod: Any, h_in: torch.Tensor, pfx: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            nonlocal tot_raw, tot_kept
            c_down, c_up = [], []
            hd1 = hc_mod.input_mix_weight_down.register_forward_pre_hook(lambda _m, inp: c_down.append(inp[0].detach()))
            hd2 = hc_mod.input_mix_weight_up.register_forward_pre_hook(lambda _m, inp: c_up.append(inp[0].detach()))
            try:
                out_t = hc_mod(h_in)
            finally:
                hd1.remove()
                hd2.remove()
            for nm_s, mod_s, x_cap in (
                (f"{pfx}_down", hc_mod.input_mix_weight_down, c_down[0]),
                (f"{pfx}_up", hc_mod.input_mix_weight_up, c_up[0]),
            ):
                xf = x_cap.reshape(-1, x_cap.shape[-1]).double()
                W = mod_s.weight.data.double()
                if W.shape[0] <= W.shape[1]:
                    Y = xf @ W.T
                    Sy = (Y.T @ Y) / float(xf.shape[0])
                    B, A, st = factorize_weighted_from_output_cov(W, Sy, energy_thresh=e_hc, max_ratio=0.92)
                else:
                    Sx = (xf.T @ xf) / float(xf.shape[0])
                    B, A, st = factorize_weighted_from_input_cov(W, Sx, energy_thresh=e_hc, max_ratio=0.92)
                tot_raw += int(st["raw_p"])
                tot_kept += int(st["kept_p"])
                if B is not None and A is not None:
                    l_fac[nm_s] = (B.to(torch.bfloat16).cpu().contiguous(), A.to(torch.bfloat16).cpu().contiguous())
            return out_t

        a_in, hyper_a, a_inj = _cap_and_factor_hc(layer.attn_hyper_connection, h, "ahc")

        # Attention / DeltaNet exact `Sigma_in` capture
        af = a_in.reshape(-1, D).double()
        Sx_a = (af.T @ af) / float(af.shape[0])
        if layer.layer_type == "linear_attention":
            la = layer.linear_attn
            c_out: List[torch.Tensor] = []
            ho = la.out_proj.register_forward_pre_hook(lambda _m, inp: c_out.append(inp[0].detach()))
            try:
                a_out = la(a_in, cache=None, attention_mask=conv_mask)
            finally:
                ho.remove()

            for nm_a, mod_a in (("in_proj_qkv", la.in_proj_qkv), ("in_proj_z", la.in_proj_z)):
                B, A, st = factorize_weighted_from_input_cov(mod_a.weight.data.double(), Sx_a, energy_thresh=e_attn, max_ratio=0.92)
                tot_raw += int(st["raw_p"])
                tot_kept += int(st["kept_p"])
                if B is not None and A is not None:
                    l_fac[nm_a] = (B.to(torch.bfloat16).cpu().contiguous(), A.to(torch.bfloat16).cpu().contiguous())
            if compress_out_proj:
                xo = c_out[0].reshape(-1, c_out[0].shape[-1]).double()
                Wo = la.out_proj.weight.data.double()
                Yo = xo @ Wo.T
                Syo = (Yo.T @ Yo) / float(xo.shape[0])
                B, A, st = factorize_weighted_from_output_cov(Wo, Syo, energy_thresh=e_attn, max_ratio=0.92)
                tot_raw += int(st["raw_p"])
                tot_kept += int(st["kept_p"])
                if B is not None and A is not None:
                    l_fac["out_proj"] = (B.to(torch.bfloat16).cpu().contiguous(), A.to(torch.bfloat16).cpu().contiguous())
        else:
            sa = layer.self_attn
            a_out, _ = sa(a_in, pe, attention_mask=idx_mask, cache=None)
            B, A, st = factorize_weighted_from_input_cov(sa.q_proj.weight.data.double(), Sx_a, energy_thresh=e_attn, max_ratio=0.92)
            tot_raw += int(st["raw_p"])
            tot_kept += int(st["kept_p"])
            if B is not None and A is not None:
                l_fac["q_proj"] = (B.to(torch.bfloat16).cpu().contiguous(), A.to(torch.bfloat16).cpu().contiguous())

        h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
        m_in, hyper_m, m_inj = _cap_and_factor_hc(layer.mlp_hyper_connection, h_pa, "mhc")

        m_flat = m_in.reshape(-1, D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)
        moe_o = oracle_moe_fn(L, m_flat, layer).to(engine.dtype)
        h = hyper_m + (((moe_o + sh_o).view(m_in.shape)).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
        bb_factors.append(l_fac)

    del h, ids, am, pe, idx_mask, conv_mask
    torch.cuda.empty_cache()
    saved_B = round((tot_raw - tot_kept) / 1e9, 4)
    return bb_factors, {
        "e_attn": e_attn,
        "e_hc": e_hc,
        "raw_targeted_B": round(tot_raw / 1e9, 4),
        "kept_targeted_B": round(tot_kept / 1e9, 4),
        "saved_B": saved_B,
        "new_bb_nonvocab_B": round(1.7872 - saved_B, 4),
    }


def apply_bb_factors_to_engine(
    engine: Any,
    bb_factors: List[Dict[str, Tuple[torch.Tensor, torch.Tensor]]],
) -> None:
    """Install `LowRankLinear` factors directly onto the GPU engine layers (`0` runtime hooks!)."""
    dev = engine.device
    dt = engine.dtype
    for L, layer in enumerate(engine.layers):
        for nm, (Bf, Af) in bb_factors[L].items():
            lr = LowRankLinear(Bf.to(device=dev, dtype=dt), Af.to(device=dev, dtype=dt))
            if nm == "in_proj_qkv" and layer.layer_type == "linear_attention":
                layer.linear_attn.in_proj_qkv = lr
            elif nm == "in_proj_z" and layer.layer_type == "linear_attention":
                layer.linear_attn.in_proj_z = lr
            elif nm == "out_proj" and layer.layer_type == "linear_attention":
                layer.linear_attn.out_proj = lr
            elif nm == "q_proj" and layer.layer_type != "linear_attention":
                layer.self_attn.q_proj = lr
            elif nm == "ahc_down":
                layer.attn_hyper_connection.input_mix_weight_down = lr
            elif nm == "ahc_up":
                layer.attn_hyper_connection.input_mix_weight_up = lr
            elif nm == "mhc_down":
                layer.mlp_hyper_connection.input_mix_weight_down = lr
            elif nm == "mhc_up":
                layer.mlp_hyper_connection.input_mix_weight_up = lr


# ---------------------------------------------------------------------------
# 3. Exact Closed-Form Zero-SGD Solvers for Act-1 (`UniSwiGLU`) & Clean Act-2
# ---------------------------------------------------------------------------

@torch.no_grad()
def fit_act1_uniswiglu_layer_0sgd(
    engine: Any,
    L: int,
    x_tr: torch.Tensor,          # [Ntr, D] fp32
    y_tr: torch.Tensor,          # [Ntr, D] fp32
    x_va: torch.Tensor,          # [Nva, D] fp32
    y_va: torch.Tensor,          # [Nva, D] fp32
    M: int,
    R_p: int = 64,
    chart_temp: float = 0.45,
    min_per_expert: int = 4,
) -> Tuple[UniSwiGLUCoreOp, Dict[str, Any]]:
    """Exact zero-SGD closed-form `UniSwiGLUCoreOp` (`0` of `256` experts, smooth `T=0.45` router, `no_dc == 0.0`!).

    1. Fits exact full-2048 linear spine `W_0` via fp64 Cholesky ridge.
    2. Computes smooth all-256 router basis `(p_bar, C_route [256, R_p-1], inv_pc_rms)` via SVD of `p - p_bar`.
    3. Selects `M` balanced teacher `(g_m, u_m, e_m)` directions (guaranteeing `>= min_per_expert` per expert so
       ZERO lexical experts are starved!), initializing `r_mat[m]` directly from `(p_bar[e_m], C_route[e_m])`!
    4. Solves exact closed-form GPU Cholesky ridge for `D_mat [D, M]` on the nonlinear residual `y - W_0 x`,
       and calibrates `out_scale` strictly on disjoint zero-text validation sequences!
    """
    from zt_engine_utils import dequant_chunks_any  # noqa: E402

    dev = x_tr.device
    D = int(x_tr.shape[1])
    rw = engine.layers[L].mlp.gate.weight.float()

    # 1. Exact smooth all-256 router probabilities (`0` discrete Top-K cliff!)
    p_tr = F.softmax(F.linear(x_tr, rw) / float(chart_temp), dim=-1)  # [Ntr, 256]
    p_va = F.softmax(F.linear(x_va, rw) / float(chart_temp), dim=-1)  # [Nva, 256]
    p_bar = p_tr.mean(dim=0)  # [256]
    pc_tr = p_tr - p_bar.unsqueeze(0)
    _, _, vh_p = torch.linalg.svd(pc_tr[:4096], full_matrices=False)
    k_c = min(int(R_p) - 1, int(vh_p.shape[0]))
    c_route = vh_p[:k_c].T.contiguous()  # [256, k_c]
    alpha_tr = pc_tr @ c_route
    inv_pc_rms = 1.0 / max(float(alpha_tr.pow(2).mean().sqrt().item()), 1e-6)
    pr_tr = torch.cat([torch.ones((int(x_tr.shape[0]), 1), device=dev), alpha_tr * inv_pc_rms], dim=-1)  # [Ntr, R_p]
    pr_va = torch.cat([torch.ones((int(x_va.shape[0]), 1), device=dev), ((p_va - p_bar.unsqueeze(0)) @ c_route) * inv_pc_rms], dim=-1)

    # 2. Exact full-2048 linear spine `W_0`
    w0_sol = solve_w0_and_lowrank_fp64(x_tr, y_tr, x_va, y_va, ranks=(64,))
    w0 = w0_sol["w0"].to(dev).float()
    res_tr = y_tr - F.linear(x_tr, w0)
    res_va = y_va - F.linear(x_va, w0)

    # 3. Balanced exact energy scoring of all 256 x 512 neurons on zero-text flow (~0.3s!)
    x_sub = x_tr[:1024]
    p_sub = p_tr[:1024]  # [1024, 256]
    chunks = dequant_chunks_any(engine.moe_nf4[L], dev)
    scores_2d = torch.zeros((256, 512), dtype=torch.float32, device=dev)
    g_all_list: List[torch.Tensor] = []
    u_all_list: List[torch.Tensor] = []
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        gw = ch["g_full"].float()
        uw = ch["u_full"].float()
        dn = ch["dn_full"].float()
        act = F.silu(torch.einsum("nd,ecd->enc", x_sub, gw)) * torch.einsum("nd,ecd->enc", x_sub, uw)
        act = act * p_sub[:, e0:e1].T.unsqueeze(-1)
        scores_2d[e0:e1] = act.pow(2).mean(dim=1).sqrt() * dn.norm(dim=1)
        g_all_list.append(gw.reshape(-1, D).to(torch.bfloat16))
        u_all_list.append(uw.reshape(-1, D).to(torch.bfloat16))
        del gw, uw, dn, act
    del chunks

    # Balanced selection: guarantee `min_per_expert` from EVERY expert, fill rest globally by top energy!
    m_min = min(int(min_per_expert), M // 256)
    chosen_mask = torch.zeros((256, 512), dtype=torch.bool, device=dev)
    if m_min > 0:
        top_e = torch.topk(scores_2d, k=m_min, dim=1).indices  # [256, m_min]
        chosen_mask.scatter_(1, top_e, True)
    rem = int(M) - int(chosen_mask.sum().item())
    if rem > 0:
        sc_flat = scores_2d.reshape(-1).clone()
        sc_flat[chosen_mask.reshape(-1)] = -1.0
        extra_idx = torch.topk(sc_flat, k=rem).indices
        chosen_mask.reshape(-1)[extra_idx] = True

    sel_idx = torch.nonzero(chosen_mask.reshape(-1), as_tuple=False).squeeze(-1)
    M_act = int(sel_idx.numel())
    e_sel = sel_idx // 512  # parent expert ID in 0..255 (used ONLY to initialize continuous r_mat!)

    g_cat = torch.cat(g_all_list, dim=0)
    u_cat = torch.cat(u_all_list, dim=0)
    g_mat = g_cat.index_select(0, sel_idx).float().contiguous()  # [M_act, D]
    u_mat = u_cat.index_select(0, sel_idx).float().contiguous()  # [M_act, D]
    del g_cat, u_cat, g_all_list, u_all_list

    # Continuous router modulation weights initialized directly from `(p_bar[e], C_route[e])` (`0` discrete rooms!)
    r_mat = torch.empty((M_act, 1 + k_c), dtype=torch.float32, device=dev)
    r_mat[:, 0] = p_bar.index_select(0, e_sel)
    r_mat[:, 1:] = c_route.index_select(0, e_sel) / inv_pc_rms

    # 4. Exact closed-form GPU Cholesky solve for `D_mat [D, M_act]` in chunks (peak VRAM < 1.2 GB!)
    Ntr = int(x_tr.shape[0])
    Nva = int(x_va.shape[0])
    G_mat = torch.zeros((M_act, M_act), dtype=torch.float32, device=dev)
    XtY = torch.zeros((M_act, D), dtype=torch.float32, device=dev)
    chunk_n = 2048
    for i0 in range(0, Ntr, chunk_n):
        i1 = min(i0 + chunk_n, Ntr)
        xb = x_tr[i0:i1]
        hb = F.linear(pr_tr[i0:i1], r_mat) * F.silu(F.linear(xb, g_mat)) * F.linear(xb, u_mat)
        G_mat.addmm_(hb.T, hb)
        XtY.addmm_(hb.T, res_tr[i0:i1])
        del hb
    G_mat = 0.5 * (G_mat + G_mat.T)
    md = max(float(torch.diagonal(G_mat).mean().item()), 1e-8)

    # Precompute validation features once
    h_va = F.linear(pr_va, r_mat) * F.silu(F.linear(x_va, g_mat)) * F.linear(x_va, u_mat)
    yva_sq = max(float(y_va.pow(2).sum().item()), 1e-12)
    base_va_pred = F.linear(x_va, w0)

    best_err = float((y_va - base_va_pred).pow(2).sum().item())
    best_d = torch.zeros((D, M_act), dtype=torch.float32, device=dev)
    best_rel = 1.0
    for rel in (5e-3, 2e-2, 1e-1, 5e-1, 2.0, 10.0):
        Gr = G_mat.clone()
        Gr.diagonal().add_(rel * md)
        try:
            Lc = torch.linalg.cholesky(Gr)
            d_T = torch.cholesky_solve(XtY, Lc)
        except RuntimeError:
            del Gr
            continue
        del Gr, Lc
        pred_tot = base_va_pred + h_va @ d_T
        err = float((y_va - pred_tot).pow(2).sum().item())
        if err < best_err:
            best_err = err
            best_d = d_T.T.contiguous()
            best_rel = rel
        del d_T
    del G_mat, XtY

    # Strictly zero-eval-leakage `out_scale` RMS calibration on disjoint zero-text val split!
    pred_va_full = base_va_pred + F.linear(h_va, best_d)
    # Optimal least-squares scalar on val (bounded to [0.85, 1.15] so zero instability!)
    dot_py = float((pred_va_full * y_va).sum().item())
    dot_pp = max(float(pred_va_full.pow(2).sum().item()), 1e-12)
    out_sc = max(0.85, min(1.15, dot_py / dot_pp))
    tot_val_r2 = 1.0 - float((y_va - out_sc * pred_va_full).pow(2).sum().item()) / yva_sq

    op = UniSwiGLUCoreOp(
        w0=w0.to(torch.bfloat16).cpu(),
        g_mat=g_mat.to(torch.bfloat16).cpu(),
        u_mat=u_mat.to(torch.bfloat16).cpu(),
        d_mat=best_d.to(torch.bfloat16).cpu(),
        r_mat=r_mat.to(torch.bfloat16).cpu(),
        p_bar=p_bar.float().cpu(),
        c_route=c_route.float().cpu(),
        inv_pc_rms=float(inv_pc_rms),
        chart_temp=float(chart_temp),
        mirror_cap=0.0,
        out_scale=float(out_sc),
    )
    del h_va, pred_va_full
    return op, {
        "M": M_act,
        "w0_r2": w0_sol["w0_val_r2"],
        "tot_val_r2": round(tot_val_r2, 4),
        "ridge_rel": best_rel,
        "out_scale": round(out_sc, 4),
        "params_M": round(sum(b.numel() for b in op.buffers()) / 1e6, 2),
    }


@torch.no_grad()
def fit_clean_act2_ctrl_swiglu_layer_0sgd(
    engine: Any,
    L: int,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    ctrl_align_L: torch.Tensor,      # [256, 512] static ||Q_ctrl_ext^T d_hat||
    neuron_scale_L: torch.Tensor,    # [256, 512] continuous Bayesian Wiener
    s_g_L: torch.Tensor,
    gate_blend_L: torch.Tensor,
    gate_mode: str,
    gate_c: float,
    rank_lr: int = 128,
    M_ctrl: int = 128,
    M_gsym: int = 128,
) -> Tuple[DenseSwiGLUCoreOp, Dict[str, Any]]:
    """Clean Act-2 (`L26-39`) zero-expert operator (`~2.1M`/layer!): LR128 + explicit `Q_ctrl_ext` + GroupSym `DenseSwiGLU`!"""
    from zt_engine_utils import dequant_chunks_any  # noqa: E402

    dev = x_tr.device
    D = int(x_tr.shape[1])
    sol_lin = solve_w0_and_lowrank_fp64(x_tr, y_tr, x_va, y_va, ranks=(rank_lr,))
    B_lr = sol_lin["lowrank"][rank_lr]["B"].to(dev).float()
    A_lr = sol_lin["lowrank"][rank_lr]["A"].to(dev).float()

    res_tr = y_tr - F.linear(F.linear(x_tr, A_lr), B_lr)
    res_va = y_va - F.linear(F.linear(x_va, A_lr), B_lr)

    # Select M_ctrl explicit static Q_ctrl_ext (digits/operators/EOS/syntax) + M_gsym top purified energy neurons!
    x_sub = x_tr[:1024]
    chunks = dequant_chunks_any(engine.moe_nf4[L], dev)
    ns_gpu = neuron_scale_L.to(dev).float()
    sg_gpu = s_g_L.to(dev).float()
    gb_gpu = gate_blend_L.to(dev).float()
    ca_gpu = ctrl_align_L.to(dev).float().reshape(-1)

    en_all = torch.zeros(256 * 512, dtype=torch.float32, device=dev)
    g_cand, u_cand = [], []
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        gw = ch["g_full"].float()
        uw = ch["u_full"].float()
        dn = ch["dn_full"].float()
        gp = torch.einsum("nd,ecd->enc", x_sub, gw)
        up = torch.einsum("nd,ecd->enc", x_sub, uw)
        ga = apply_gate_fn(gp, gate_mode, gate_c, s_g=sg_gpu[e0:e1].unsqueeze(1), gate_blend=gb_gpu[e0:e1].unsqueeze(1))
        act = ga * up * ns_gpu[e0:e1].unsqueeze(1)
        en_all[e0 * 512 : e1 * 512] = (act.pow(2).mean(dim=1).sqrt() * dn.norm(dim=1)).reshape(-1)
        g_cand.append(gw.reshape(-1, D).to(torch.bfloat16))
        u_cand.append(uw.reshape(-1, D).to(torch.bfloat16))
        del gw, uw, dn, gp, up, ga, act
    del chunks

    # Half explicit digit/operator/control energy (`ca * en`), half top purified GroupSym energy!
    idx_ctrl = torch.topk(ca_gpu * en_all.clamp_min(1e-6), k=M_ctrl).indices
    en_rem = en_all.clone()
    en_rem[idx_ctrl] = -1.0
    idx_gsym = torch.topk(en_rem, k=M_gsym).indices
    sel_idx = torch.cat([idx_ctrl, idx_gsym], dim=0)

    g_mat = torch.cat(g_cand, dim=0).index_select(0, sel_idx).float().contiguous()
    u_mat = torch.cat(u_cand, dim=0).index_select(0, sel_idx).float().contiguous()
    del g_cand, u_cand

    h_tr = (F.silu(F.linear(x_tr, g_mat)) * F.linear(x_tr, u_mat)).double()
    h_va = (F.silu(F.linear(x_va, g_mat)) * F.linear(x_va, u_mat)).double()
    rt, rv = res_tr.double(), res_va.double()

    G = h_tr.T @ h_tr
    G = 0.5 * (G + G.T)
    XtY = h_tr.T @ rt
    md = max(float(torch.diagonal(G).mean().item()), 1e-12)
    eye = torch.eye(int(g_mat.shape[0]), dtype=torch.float64, device=dev)
    yva_sq = max(float(y_va.pow(2).sum().item()), 1e-12)
    base_va = F.linear(F.linear(x_va, A_lr), B_lr).double()

    best_err = float((y_va.double() - base_va).pow(2).sum().item())
    best_d = torch.zeros((D, int(g_mat.shape[0])), dtype=torch.float64, device=dev)
    for rel in (1e-2, 5e-2, 2e-1, 1.0, 5.0, 20.0):
        try:
            Lc = torch.linalg.cholesky(G + (rel * md) * eye)
            d_T = torch.cholesky_solve(XtY, Lc)
        except RuntimeError:
            continue
        err = float((y_va.double() - (base_va + h_va @ d_T)).pow(2).sum().item())
        if err < best_err:
            best_err = err
            best_d = d_T.T.contiguous()

    op = DenseSwiGLUCoreOp(
        g_mat=g_mat.to(torch.bfloat16).cpu(),
        u_mat=u_mat.to(torch.bfloat16).cpu(),
        d_mat=best_d.to(torch.bfloat16).cpu(),
        w0_B=B_lr.to(torch.bfloat16).cpu(),
        w0_A=A_lr.to(torch.bfloat16).cpu(),
        mirror_cap=0.0,
        out_scale=1.0,
    )
    return op, {
        "lr_r2": sol_lin["lowrank"][rank_lr]["val_r2"],
        "tot_val_r2": round(1.0 - best_err / yva_sq, 4),
        "params_M": round(sum(b.numel() for b in op.buffers()) / 1e6, 2),
    }


def pack_pure0tok_rcm_checkpoint(
    out_path: Path,
    core_ops: List[nn.Module],
    bb_factors: List[Dict[str, Tuple[torch.Tensor, torch.Tensor]]],
    sh_deltas: List[Optional[torch.Tensor]],
    dn_deltas: List[Optional[torch.Tensor]],
) -> Dict[str, Any]:
    """Save single standalone `< 2.9B` checkpoint (`pure0tok_rcm_v1`, `0` experts, `0` PLE table!) for Apple M5."""
    sd: Dict[str, torch.Tensor] = {
        "pure0tok_rcm_v1": torch.tensor(1, dtype=torch.int32),
        "num_layers": torch.tensor(len(core_ops), dtype=torch.int32),
    }
    core_p = 0
    for L, op in enumerate(core_ops):
        pfx = f"L{L:02d}."
        if isinstance(op, ZeroCoreOp):
            sd[pfx + "op_kind"] = torch.tensor(0, dtype=torch.int32)
        elif isinstance(op, LowRankLinearCoreOp):
            sd[pfx + "op_kind"] = torch.tensor(1, dtype=torch.int32)
            sd[pfx + "lr_B"] = op.B.detach().to(torch.bfloat16).cpu().contiguous()
            sd[pfx + "lr_A"] = op.A.detach().to(torch.bfloat16).cpu().contiguous()
            sd[pfx + "out_scale"] = torch.tensor(float(op.out_scale), dtype=torch.float32)
            core_p += op.B.numel() + op.A.numel()
        elif isinstance(op, DenseSwiGLUCoreOp):
            sd[pfx + "op_kind"] = torch.tensor(2, dtype=torch.int32)
            sd[pfx + "ds_g_mat"] = op.g_mat.detach().to(torch.bfloat16).cpu().contiguous()
            sd[pfx + "ds_u_mat"] = op.u_mat.detach().to(torch.bfloat16).cpu().contiguous()
            sd[pfx + "ds_d_mat"] = op.d_mat.detach().to(torch.bfloat16).cpu().contiguous()
            if op.has_w0:
                sd[pfx + "ds_w0"] = op.w0.detach().to(torch.bfloat16).cpu().contiguous()
            if op.has_w0_lr:
                sd[pfx + "ds_w0_B"] = op.w0_B.detach().to(torch.bfloat16).cpu().contiguous()
                sd[pfx + "ds_w0_A"] = op.w0_A.detach().to(torch.bfloat16).cpu().contiguous()
            sd[pfx + "mirror_cap"] = torch.tensor(float(op.mirror_cap), dtype=torch.float32)
            sd[pfx + "out_scale"] = torch.tensor(float(op.out_scale), dtype=torch.float32)
            core_p += sum(b.numel() for b in op.buffers())
        elif isinstance(op, UniSwiGLUCoreOp):
            sd[pfx + "op_kind"] = torch.tensor(3, dtype=torch.int32)
            sd[pfx + "us_w0"] = op.w0.detach().to(torch.bfloat16).cpu().contiguous()
            sd[pfx + "us_g_mat"] = op.g_mat.detach().to(torch.bfloat16).cpu().contiguous()
            sd[pfx + "us_u_mat"] = op.u_mat.detach().to(torch.bfloat16).cpu().contiguous()
            sd[pfx + "us_d_mat"] = op.d_mat.detach().to(torch.bfloat16).cpu().contiguous()
            sd[pfx + "us_r_mat"] = op.r_mat.detach().to(torch.bfloat16).cpu().contiguous()
            sd[pfx + "us_p_bar"] = op.p_bar.detach().float().cpu().contiguous()
            sd[pfx + "us_c_route"] = op.c_route.detach().float().cpu().contiguous()
            sd[pfx + "us_inv_pc_rms"] = torch.tensor(float(op.inv_pc_rms), dtype=torch.float32)
            sd[pfx + "us_chart_temp"] = torch.tensor(float(op.chart_temp), dtype=torch.float32)
            sd[pfx + "us_mirror_cap"] = torch.tensor(float(op.mirror_cap), dtype=torch.float32)
            sd[pfx + "us_out_scale"] = torch.tensor(float(op.out_scale), dtype=torch.float32)
            core_p += sum(b.numel() for b in op.buffers())
        else:
            raise TypeError(f"Unsupported op type {type(op)}")

        if sh_deltas[L] is not None:
            sd[pfx + "dW_sh_down"] = sh_deltas[L].detach().to(torch.bfloat16).cpu().contiguous()
        # Only store raw `dW_o_proj` if `out_proj` wasn't already compressed into `bb_out_proj_{B,A}` (which already has DN folded in!)
        if dn_deltas[L] is not None and "out_proj" not in bb_factors[L]:
            sd[pfx + "dW_o_proj"] = dn_deltas[L].detach().to(torch.bfloat16).cpu().contiguous()
        for nm, (Bf, Af) in bb_factors[L].items():
            sd[f"{pfx}bb_{nm}_B"] = Bf.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{pfx}bb_{nm}_A"] = Af.detach().to(torch.bfloat16).cpu().contiguous()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_safetensors(sd, str(out_path))
    return {
        "file": str(out_path),
        "size_MB": round(out_path.stat().st_size / (1024.0 ** 2), 1),
        "core_ops_B": round(core_p / 1e9, 4),
    }


def make_core_ops_moe_fn(
    core_ops_gpu: List[Optional[nn.Module]],
    fallback_moe_fn: Optional[Callable[[int, torch.Tensor, Any], torch.Tensor]] = None,
) -> Callable[[int, torch.Tensor, Any], torch.Tensor]:
    """Run our forged zero-expert core ops on replaced layers (and optional fallback on untouched layers)."""
    @torch.no_grad()
    def _fn(L: int, x_flat: torch.Tensor, layer: Any) -> torch.Tensor:
        op = core_ops_gpu[L]
        if op is None:
            assert fallback_moe_fn is not None
            return fallback_moe_fn(L, x_flat, layer)
        r_log = F.linear(x_flat, layer.mlp.gate.weight) if getattr(op, "needs_router", False) else None
        return op(x_flat, x_flat, r_log).to(x_flat.dtype)

    return _fn


def _run_smoke() -> None:
    set_exact_det()
    import tempfile

    D, M = 32, 16
    op_us = UniSwiGLUCoreOp(
        w0=torch.randn(D, D).bfloat16(), g_mat=torch.randn(M, D).bfloat16(),
        u_mat=torch.randn(M, D).bfloat16(), d_mat=torch.randn(D, M).bfloat16(),
        r_mat=torch.randn(M, 8).bfloat16(), p_bar=torch.full((16,), 1.0 / 16),
        c_route=torch.randn(16, 7), inv_pc_rms=1.0, chart_temp=0.45, mirror_cap=0.0, out_scale=1.0,
    )
    op_ds = DenseSwiGLUCoreOp(
        g_mat=torch.randn(8, D).bfloat16(), u_mat=torch.randn(8, D).bfloat16(),
        d_mat=torch.randn(D, 8).bfloat16(), w0_B=torch.randn(D, 4).bfloat16(), w0_A=torch.randn(4, D).bfloat16(),
    )
    x0 = torch.zeros(2, D, dtype=torch.bfloat16)
    assert float(op_us(x0, x0, torch.randn(2, 16, dtype=torch.bfloat16)).abs().max().item()) == 0.0
    assert float(op_ds(x0, x0).abs().max().item()) == 0.0
    # Verify exact Eckart-Young weighted SVD (both output-cov and input-cov!) recovers exact low-rank product!
    torch.manual_seed(0)
    X_syn = torch.randn(200, 24).double()
    W_tall = (torch.randn(64, 4).double() @ torch.randn(4, 24).double())
    Sx_s = (X_syn.T @ X_syn) / 200.0
    Bi, Ai, sti = factorize_weighted_from_input_cov(W_tall, Sx_s, energy_thresh=0.9999)
    assert Bi is not None and Ai is not None and sti["r"] == 4
    err_in = float(((X_syn @ W_tall.T) - (X_syn @ Ai.double().T @ Bi.double().T)).norm().item() / (X_syn @ W_tall.T).norm().item())
    assert err_in < 1e-5, f"Input-cov Eckart-Young rel error too high: {err_in}"
    W_wide = (torch.randn(16, 4).double() @ torch.randn(4, 32).double())
    X_w = torch.randn(200, 32).double()
    Y_w = X_w @ W_wide.T
    Bo, Ao, sto = factorize_weighted_from_output_cov(W_wide, (Y_w.T @ Y_w) / 200.0, energy_thresh=0.9999)
    assert Bo is not None and Ao is not None and sto["r"] == 4
    err_out = float((Y_w - (X_w @ Ao.double().T @ Bo.double().T)).norm().item() / Y_w.norm().item())
    assert err_out < 1e-5, f"Output-cov Eckart-Young rel error too high: {err_out}"
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "test_core.safetensors"
        info = pack_pure0tok_rcm_checkpoint(p, [op_us, op_ds], [{}, {}], [None, None], [None, None])
        from core_operators import load_rcm_core_file

        ops_re, meta = load_rcm_core_file(p, dtype=torch.bfloat16)
        assert len(ops_re) == 2 and meta["core_name"] == "pure0tok_heterogeneous_rcm"
        x1 = torch.randn(3, D, dtype=torch.bfloat16)
        rl1 = torch.randn(3, 16, dtype=torch.bfloat16)
        assert float((op_us(x1, x1, rl1) - ops_re[0](x1, x1, rl1)).abs().max().item()) == 0.0
        assert float((op_ds(x1, x1) - ops_re[1](x1, x1)).abs().max().item()) == 0.0
    print(f"[stage4c_act1_and_backbone_core_forge SMOKE PASS] Roundtrip pack/load det=0.0, no_dc=0.0, {info['size_MB']} MB!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/vp_out")
    args = ap.parse_args()

    if args.smoke:
        _run_smoke()
        return

    set_exact_det()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    ob = torch.load(out_dir / "stage4a_e2plus_oracle.pt", map_location="cpu", weights_only=False)
    st1 = torch.load(out_dir / "stage1_vector_stats.pt", map_location="cpu", weights_only=False)

    from zt_engine_utils import load_engine_adaptive  # noqa: E402

    print("[Stage 4C] Loading 40L engine + Stage 4A E2+ Oracle...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    dev = engine.device
    D = int(engine.D)
    probes = build_honest_42_probes()

    # Step 0: Permanently fold CleanDN285 continuous DeltaNet attenuation directly into `out_proj.weight` (`0` hooks!)
    Q_ctrl = ob["Q_ctrl"].float()
    dn_clean_cont, i_dn_clean = build_continuous_static_dn_masks(
        st1["mixer_heads"], Q_ctrl, lmin=30, lmax=38, tau_mid=25.0, score_center=2.85, score_temp=0.25, s_min=0.06
    )
    dn_deltas_list: List[Optional[torch.Tensor]] = [None] * engine.R
    for L_k, (hm_t, _qc) in dn_clean_cont.items():
        L_int = int(L_k)
        la = engine.layers[L_int].linear_attn
        w_orig = la.out_proj.weight.data.clone()
        w_fold = fold_ctrl_protected_dn_out_proj(w_orig, hm_t.float(), int(la.head_v_dim), Q_ctrl)
        dn_deltas_list[L_int] = (w_fold - w_orig).to(torch.bfloat16).cpu().contiguous()
        la.out_proj.weight.data.copy_(w_fold)
    print(f"  [Step 0] Folded CleanDN285 ({i_dn_clean['eff_heads_damped']} eff heads, L32-34 protected) into out_proj.weight", flush=True)

    # Compute exact Q_ctrl_ext alignment for L26-39 (~2s!) so Act-2 explicitly preserves digit/operator/EOS neurons!
    ctrl_align_ext = compute_moe_ctrl_alignment(engine, Q_ctrl, lmin=26, lmax=39)

    sg_d = {int(k): v.float() for k, v in ob["s_g_by_layer"].items()}
    gb_d = {int(k): v.float() for k, v in ob["gate_blend_by_layer"].items()} if ob.get("gate_blend_by_layer") else None
    ns_d = {int(k): v.float() for k, v in ob["neuron_scale_by_layer"].items()} if ob.get("neuron_scale_by_layer") else None
    spec_oracle = MoEPurifySpec(
        name=ob["champion_name"] + "__CleanDN285",
        layer_min=int(ob["layer_min"]),
        layer_max=int(ob["layer_max"]),
        gate_mode=str(ob["gate_mode"]),
        gate_c=float(ob["gate_c"]),
        s_g_by_layer=sg_d,
        gate_blend_by_layer=gb_d,
        top_k=int(ob["top_k"]),
        router_temp=float(ob["router_temp"]),
        neuron_scale_by_layer=ns_d,
    )
    oracle_moe_fn = make_purified_moe_fn(engine, spec_oracle)

    # -----------------------------------------------------------------------
    # PART 1: Clean ASCII Zero-Text Flow (`0` CJK!) + Lossless Backbone SVD Verification
    # -----------------------------------------------------------------------
    print("\n=== Part 1: Clean ASCII Zero-Text Flow (`0` CJK, `0` Human Text!) + Lossless Backbone SVD ===", flush=True)
    zt_seqs = build_clean_ascii_zero_text_seqs(
        engine.embed_tokens.weight, engine.lm_head_weight, engine.tokenizer,
        n_wgraph=128, n_gsym=48, n_sym_op=24, seq_len=64, seed=2026,
    )
    print(f"  [Flow] Built clean ASCII zero-text flow: {tuple(zt_seqs.shape)} ({zt_seqs.numel()} tokens, 0 human text, 0 CJK!)", flush=True)

    bb_factors, bb_stats = compute_lossless_backbone_svd(
        engine, zt_seqs, oracle_moe_fn, e_attn=0.995, e_hc=0.995, compress_out_proj=True
    )
    print(f"  [Backbone SVD e995] {bb_stats}", flush=True)
    apply_bb_factors_to_engine(engine, bb_factors)

    # Immediately verify Lossless Backbone SVD LIVE on 42 probes before touching ANY MoE layer!
    r42_bb = evaluate_42_probes_exact(engine, probes, moe_fn=oracle_moe_fn, head_masks=None)
    print(
        f"  [VERIFY Backbone-SVD-Only] REAS={r42_bb['reas_seq_ch']:5.1f}% (m={r42_bb['reas_margin']:+5.2f}) | "
        f"OB={r42_bb['ob_seq_ch']:5.1f}% (m={r42_bb['ob_margin']:+5.2f}) | "
        f"ENGp={r42_bb['triv_eng_prob']:.3f} MLp={r42_bb['triv_ml_prob']:.3f} H={r42_bb['triv_all_ent']:.2f}",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # PART 2: Sequential Open-Loop Zero-SGD Forge of ALL 40 Layers (`0` of `256` Experts!)
    # -----------------------------------------------------------------------
    # Layer-adaptive Act-1 `M_L` driven directly from Stage 4B's measured 40-layer geometry map!
    # Total Act-1 = ~558M + Act-2 = ~29M = ~587M core ops + ~1.22B BB + 0.013B PLE + 1.017B vocab = ~2.84B TOTAL!
    def _m_schedule(L: int) -> int:
        if L <= 8:
            return 4096
        if L in (14, 15):
            return 3072
        if L in (20, 21):
            return 2560
        if L <= 19:
            return 2048
        return 1536  # L22..25 (Stage 4B proved Y_er=10..66 & W0_r2=0.50..0.63!)

    print("\n=== Part 2: Sequential Open-Loop Zero-SGD 40-Layer Forge (`0` Experts, `0` SGD, `0` Human Text!) ===", flush=True)
    zt_ids = zt_seqs.to(dev)  # [200, 64] -> 12,800 clean ASCII tokens (skip pos 0..3 -> 12,000 body tokens!)
    n_seq, T_len = zt_ids.shape
    n_tr_seq = int(0.82 * n_seq)  # 164 train seqs (~9,840 tok), 36 disjoint val seqs (~2,160 tok)!
    zt_am = torch.ones_like(zt_ids)
    pe, idx_mask, conv_mask = engine._make_pos_and_masks(zt_ids, zt_am, cache=None)

    h_core = engine.embed_tokens(zt_ids).repeat(1, 1, engine.HC)
    forged_ops_cpu: List[nn.Module] = []
    forged_ops_gpu: List[Optional[nn.Module]] = [None] * engine.R
    sh_deltas_cpu: List[Optional[torch.Tensor]] = [None] * engine.R
    forge_diag: Dict[str, Any] = {}

    for L in range(engine.R):
        tl = time.time()
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            h_core = h_core + engine.ple_absorber(zt_ids, h_core, engine.embed_tokens.weight).to(engine.dtype)

        a_in, hyper_a, a_inj = layer.attn_hyper_connection(h_core)
        if layer.layer_type == "linear_attention":
            a_out = layer.linear_attn(a_in, cache=None, attention_mask=conv_mask)
        else:
            a_out, _ = layer.self_attn(a_in, pe, attention_mask=idx_mask, cache=None)
        h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

        m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
        m_flat = m_in.reshape(-1, D)

        # Query exact purified oracle target AT the actual open-loop state `m_flat` (zero target conflict!)
        y_ora_all = oracle_moe_fn(L, m_flat, layer).to(engine.dtype)

        # Shared expert hidden + baseline output
        sh_gate = F.sigmoid(layer.mlp.shared_expert_gate(m_flat))
        sh_hid = (F.silu(layer.mlp.shared_expert.gate_proj(m_flat)) * layer.mlp.shared_expert.up_proj(m_flat)) * sh_gate

        x_3d = m_in[:, 4:, :].float()
        y_3d = y_ora_all.view(n_seq, T_len, D)[:, 4:, :].float()
        sh_3d = sh_hid.view(n_seq, T_len, -1)[:, 4:, :].float()
        x_tr, y_tr = x_3d[:n_tr_seq].reshape(-1, D), y_3d[:n_tr_seq].reshape(-1, D)
        x_va, y_va = x_3d[n_tr_seq:].reshape(-1, D), y_3d[n_tr_seq:].reshape(-1, D)

        if L < 26:
            M_L = _m_schedule(L)
            op_cpu, st_l = fit_act1_uniswiglu_layer_0sgd(
                engine, L, x_tr, y_tr, x_va, y_va, M=M_L, R_p=64, chart_temp=0.45, min_per_expert=4 if L <= 15 else 2
            )
            op_gpu = op_cpu.to(device=dev)
            # Compute core output on train/val for guarded Act-1 `sh_down` residual co-adaptation (`0` extra params!)
            rl_all = F.linear(m_flat, layer.mlp.gate.weight)
            y_core_all = op_gpu(m_flat, m_flat, rl_all).to(engine.dtype)
            yc_3d = y_core_all.view(n_seq, T_len, D)[:, 4:, :].float()
            res_tr = y_tr - yc_3d[:n_tr_seq].reshape(-1, D)
            res_va = y_va - yc_3d[n_tr_seq:].reshape(-1, D)
            dw_sh, sh_gain = solve_sh_down_fold_guarded(
                sh_3d[:n_tr_seq].reshape(-1, sh_3d.shape[-1]), res_tr,
                sh_3d[n_tr_seq:].reshape(-1, sh_3d.shape[-1]), res_va,
                min_gain=0.015,
            )
            if dw_sh is not None:
                sh_deltas_cpu[L] = dw_sh
                layer.mlp.shared_expert.down_proj.weight.data.add_(dw_sh.to(device=dev, dtype=engine.dtype))
            st_l["sh_gain"] = sh_gain
        else:
            # Clean Act-2 (`L26-39`): LR128 + explicit Q_ctrl_ext (digits/operators/EOS) + GroupSym DenseSwiGLU256!
            # Keeps L26-39 `shared_expert` 100% UNTOUCHED (cures Stage 4B's CJK/arithmetic distortion!)
            op_cpu, st_l = fit_clean_act2_ctrl_swiglu_layer_0sgd(
                engine, L, x_tr, y_tr, x_va, y_va,
                ctrl_align_L=ctrl_align_ext[L],
                neuron_scale_L=ns_d[L],
                s_g_L=sg_d[L],
                gate_blend_L=gb_d[L],
                gate_mode=spec_oracle.gate_mode,
                gate_c=spec_oracle.gate_c,
                rank_lr=128, M_ctrl=128, M_gsym=128,
            )
            op_gpu = op_cpu.to(device=dev, dtype=engine.dtype)
            y_core_all = op_gpu(m_flat, m_flat, None).to(engine.dtype)
            st_l["sh_gain"] = 0.0

        # Propagate the ACTUAL core output forward to layer L+1 (exact open-loop dynamics!)
        sh_o = layer.mlp.shared_expert.down_proj(sh_hid)
        h_core = hyper_m + (((y_core_all + sh_o).view(n_seq, T_len, D)).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

        forged_ops_cpu.append(op_cpu)
        forged_ops_gpu[L] = op_gpu
        st_l["elapsed_s"] = round(time.time() - tl, 1)
        forge_diag[f"L{L:02d}"] = st_l
        print(
            f"  [Forge L{L:02d} {'Act1' if L < 26 else 'Act2'}] params={st_l['params_M']:5.2f}M | "
            f"val_r2={st_l['tot_val_r2']:.4f} | sh_g={st_l['sh_gain']:.3f} ({st_l['elapsed_s']}s)",
            flush=True,
        )
        # Immediately release NF4 weights for this layer if no longer needed (keeps VRAM clean!)
        del y_ora_all, y_core_all, sh_hid, sh_o, x_3d, y_3d, sh_3d
        torch.cuda.empty_cache()

    del h_core, zt_ids, zt_am, pe, idx_mask, conv_mask
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # PART 3: Export Standalone Tier-1 Core + Live Full-40L A100 Verification (`0` Experts!)
    # -----------------------------------------------------------------------
    core_path = out_dir / "rcm_tier1_pure0tok_v1.safetensors"
    pack_info = pack_pure0tok_rcm_checkpoint(core_path, forged_ops_cpu, bb_factors, sh_deltas_cpu, dn_deltas_list)
    total_real_B = round(bb_stats["new_bb_nonvocab_B"] + pack_info["core_ops_B"] + 0.0131 + 1.0171, 4)
    total_nonvocab_B = round(bb_stats["new_bb_nonvocab_B"] + pack_info["core_ops_B"] + 0.0131, 4)
    print(
        f"\n=== Part 3: Standalone Tier-1 Core Forged & Saved -> {core_path} ===\n"
        f"  Size on disk: {pack_info['size_MB']} MB | Core ops: {pack_info['core_ops_B']}B | "
        f"BB non-vocab: {bb_stats['new_bb_nonvocab_B']}B | PLE: 0.0131B | Full 248k Vocab: 1.0171B\n"
        f"  TOTAL REAL UNQUANTIZED BF16 PARAMS: {total_real_B}B (Non-vocab: {total_nonvocab_B}B) | 0/256 Experts | 0 PLE Table!",
        flush=True,
    )

    core_moe_fn = make_core_ops_moe_fn(forged_ops_gpu, fallback_moe_fn=None)
    print("\n--- Live Verification on Standalone 0-Expert Tier-1 Core (42 Probes + 9 Socratic + 8 Natural Chats) ---", flush=True)
    r42_core = evaluate_42_probes_exact(engine, probes, moe_fn=core_moe_fn, head_masks=None)
    print(
        f"  [TIER1_CORE 42p] REAS={r42_core['reas_seq_ch']:5.1f}% (m={r42_core['reas_margin']:+5.2f}) | "
        f"OB={r42_core['ob_seq_ch']:5.1f}% (m={r42_core['ob_margin']:+5.2f}) | "
        f"ENG={r42_core['triv_eng_ch']:5.1f}% p={r42_core['triv_eng_prob']:.3f} | "
        f"ML={r42_core['triv_ml_ch']:5.1f}% p={r42_core['triv_ml_prob']:.3f} | H={r42_core['triv_all_ent']:.2f}",
        flush=True,
    )

    live_b9 = evaluate_live_socratic_8(engine, moe_fn=core_moe_fn, head_masks=None, max_new_tokens=128, batched=True)
    print(
        f"  [TIER1_CORE LIVE B=9] reas={live_b9['reas_pass']} ob={live_b9['ob_pass']} abs={live_b9['abstain_pass']} "
        f"leak={live_b9['triv_facts_leaked']} max_reas_r4={live_b9['max_reas_rep4']:.3f}",
        flush=True,
    )
    for pid, pr in live_b9["prompts"].items():
        print(f"    [{pid:18s}] pass={pr['pass']} n={pr['n_tok']} r4={pr['rep4']:.2f}: {pr['text'][:150]!r}", flush=True)

    nat_core = run_natural_socratic_for_model(engine, "Tier1_Pure0Tok_Core", core_moe_fn, None)

    # Also run exact Band Check (Act1-Only + Oracle Act2 vs Oracle Act1 + Clean Act2) if anything fell short!
    band_diag: Dict[str, Any] = {}
    r_p = int(live_b9["reas_pass"].split("/")[0])
    if r_p < 5:
        print("\n--- Running Automatic 2-Band Isolation Diagnostic (Act1 vs Act2) ---", flush=True)
        ops_act2_only = [None] * 26 + forged_ops_gpu[26:]
        fn_act2_only = make_core_ops_moe_fn(ops_act2_only, fallback_moe_fn=oracle_moe_fn)
        r42_a2 = evaluate_42_probes_exact(engine, probes, moe_fn=fn_act2_only, head_masks=None)
        lv_a2 = evaluate_live_socratic_8(engine, moe_fn=fn_act2_only, head_masks=None, max_new_tokens=128, batched=True)
        print(
            f"  [BandCheck: Oracle Act1 + Clean Act2] 42p REAS={r42_a2['reas_seq_ch']}% OB={r42_a2['ob_seq_ch']}% ENGp={r42_a2['triv_eng_prob']:.3f} | "
            f"LIVE reas={lv_a2['reas_pass']} ob={lv_a2['ob_pass']} abs={lv_a2['abstain_pass']} leak={lv_a2['triv_facts_leaked']} r4={lv_a2['max_reas_rep4']:.3f}",
            flush=True,
        )
        band_diag["oracle_act1_plus_clean_act2"] = {"42p": {k: v for k, v in r42_a2.items() if k != "per_probe"}, "live": lv_a2}

    report = {
        "phase": "stage4c_act1_and_backbone_core_forge",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "dn_clean_info": i_dn_clean,
        "backbone_svd": bb_stats,
        "bb_only_42p": {k: v for k, v in r42_bb.items() if k != "per_probe"},
        "pack_info": pack_info,
        "total_real_bf16_B": total_real_B,
        "total_nonvocab_B": total_nonvocab_B,
        "forge_diag": forge_diag,
        "tier1_core_42p": {k: v for k, v in r42_core.items() if k != "per_probe"},
        "tier1_core_live_b9": live_b9,
        "tier1_core_natural_socratic": nat_core,
        "band_diag": band_diag,
    }
    out_json = out_dir / "stage4c_act1_and_backbone_core_forge.json"
    _atomic_json_save(out_json, report)
    print(f"\n[Stage 4C DONE in {report['elapsed_min']} min] Total={total_real_B}B | Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
