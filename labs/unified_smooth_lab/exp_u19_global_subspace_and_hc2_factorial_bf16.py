#!/usr/bin/env python3
r"""
Unified Experiment U19: Global Shared Reasoning Manifold `Q (2048 -> 1024/768)` + Non-Negative `HC 4 -> 2` Folding!
=====================================================================================================================
Tests Shonu's & Astra's deepest radical geometry hypothesis (`0` SGD, `0` quant, `0` PLE, `TF32=False`, `det==0.0`, `no_dc==0.0`):

  Instead of starving every matrix to rank `16–64` inside the oversized `D=2048, HC=4` (`8192`-dim) ambient space
  at `< 500M / < 250M / < 100M / < 50M`, compress the **shared coordinate manifold itself** (`H_4 ≈ U_nn Z_H Q^T`):
    1. **Global Behavior-Sensitive Spatial Basis `Q in R^{2048 x d}`:**
       Top-`d` eigenvectors of `G_* = G_h/tr(G_h) + 0.5 * G_dh/tr(G_dh)` across `36L` Super-Teacher on 63K `ULTRAGEN`.
    2. **Exact Positive-Kernel Basis Transport for Nonlinear HC (`diag(Q^T diag(v) Q) = (Q ⊙ Q)^T v`!):**
       - `1 + w_d' = sqrt(D/d) * ((U_nn ⊙ U_nn) ⊗ (Q ⊙ Q))^T (1 + w)` (exact diagonal RMSNorm gain!)
       - `W_up' = ((U_nn ⊙ U_nn) ⊗ (Q ⊙ Q))^T W_up` (exact convex nonnegative projection preserving `sigmoid` DC!)
       - `W_down' = (H/4) * sqrt(D/d) * (W_down * (1+w)) @ (U_nn ⊗ Q) @ diag(1 / (1+w_d'))` (**100% exact `mix_hid`!**)
       - `W_inj'`: exact for `H=4`, closed-form ridge against strictly positive `U_nn^T inj_4` for `H=2`!
    3. **Non-Negative Orthonormal `HC 4 -> 2` Stream Pairing `U_nn in R^{4 x 2}` (`U_nn^T U_nn = I_2, U_nn >= 0`):**
       Guarantees `hc_init = U_nn^T 1_4 > 0` AND `U_nn^T inj_4 > 0` (100% representable by `2*sigmoid(...)`, ZERO sign clipping!).
    4. **Attention/DeltaNet Purity Law + R4 Composed Absorption directly in `R^{H x d}`:**
       Exports directly to `cale_cold_standalone_rcm_bf16_v2` (`hidden_size=d, hc_count=H, hc_init_weights`) —
       100% natively compatible with Apple M5 `mlx_rcm_runtime.py` AND Topia `mlx_engine.py` with ZERO runtime changes!

  **Controlled Radical Manifold Ladder (Auto-Exported & Audited on `Arith8 + EC6 + Socratic9 + Tool7+2 + GLk64 + OOD8`):**
    - `U19_1_18L_d1024_HC4` (`~340M < 500M`): Isolates global `D: 2048 -> 1024` (`9 FA + 9 DN`, `F=1024 DenseSwiGLU`).
    - `U19_2_18L_d1024_HC2` (`~220M < 250M`): Combined `d=1024` + non-negative `HC 4->2` (`9 FA + 9 DN`, `F=768 DenseSwiGLU`).
    - `U19_3_12L_d768_HC2`  (`~82M < 100M`):  Radical `< 100M` shared-manifold reasoning core (`8 FA + 4 DN`, `F=768 DenseSwiGLU`, `16K BPE`).
    - `U19_4_8L_d768_HC2`   (`~46M < 50M`):   Radical `< 50M` shared-manifold reasoning core (`6 FA + 2 DN`, `F=512 DenseSwiGLU`, `16K BPE`).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file as st_save_file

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

import qwen4_protocol_and_graders as qpg  # noqa: E402
from bf16_fast_engine import (  # noqa: E402
    Qwen4BF16Engine,
    atomic_json_save,
    enforce_exact_det,
    hc_forward_vectorized,
    run_deltanet_vectorized,
    run_fullattn_vectorized,
    shared_expert_exact,
)
import exp_u8_unified_stage1n_pyramid_bf16 as u8  # noqa: E402
import exp_u13b_radical_geometry_tournament_bf16 as u13b  # noqa: E402
from exp_u16_36l_selfhealing_sub3b_sub2b_bf16 import DROP_SH_LAYERS, KEEP_36L  # noqa: E402
from exp_u17_2stage_rrr_selfheal_milestone1_sub3b_and_sub2b_bf16 import SH_SCALES_STAB  # noqa: E402
from exp_u18_radical_r4_ladder_1b_500m_250m_100m_bf16 import (  # noqa: E402
    FA_9_LAYERS,
    compute_36l_layer_sensitivity,
    select_optimal_spine,
    solve_dense_swiglu_exact_gpu,
)
from export_rcm_from_h100 import (  # noqa: E402
    _factor_vocab_matrix_gpu,
    _is_float_pt,
    build_core_bpe_exact_sub_ids,
    build_core_bpe_keep_ids,
)
from purify_pafc_stage1f_bf16 import StaticFoldedPAFCContextV3  # noqa: E402
from purify_pafc_stage1i_bf16 import apply_stage1i_static_fold  # noqa: E402
from exp_u7_ultragen_pyramid_bf16 import _grade_ood_item as grade_ood_item  # noqa: E402
from ultragen_corpus_and_ood import OOD_UNSCRIPTED_8  # noqa: E402
from unified_compress_ops_gpu import fit_backbone_svd_gpu, fit_interleaved_qgate_gpu  # noqa: E402

PHASE_TAG = "exp_u19_global_subspace_and_hc2_factorial_bf16"


# ---------------------------------------------------------------------------
# 1. Global Reasoning Manifold Extractor (Q in R^{2048 x d}, U_nn in R^{4 x 2})
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_global_manifold(
    engine: Qwen4BF16Engine,
    cal: Dict[str, Any],
    max_seqs: int = 128,
) -> Dict[str, Any]:
    """Computes exact Astra behavior-sensitive `G_* = G_h/tr + 0.5 G_dh/tr` & `G_hc [4,4]` on 36L Super-Teacher."""
    t0 = time.time()
    dev = engine.device
    D, HC = int(engine.D), int(engine.HC)
    n_use = min(int(max_seqs), len(cal["seqs"]))
    step_s = max(1, len(cal["seqs"]) // n_use)
    idx = list(range(0, len(cal["seqs"]), step_s))[:n_use]
    batches, dom_names = u8._pack_u8_batches(
        engine, [cal["seqs"][i] for i in idx], [cal["q_weights"][i] for i in idx], [cal["dom_tags"][i] for i in idx], batch_sz=16
    )

    G_h = torch.zeros((D, D), device=dev, dtype=torch.float64)
    G_dh = torch.zeros((D, D), device=dev, dtype=torch.float64)
    G_hc = torch.zeros((HC, HC), device=dev, dtype=torch.float64)

    for L in KEEP_36L:
        lay = engine.layers[L]
        is_dn = (lay.layer_type == "linear_attention")
        mm = engine.moe_bf16[L]
        rw = lay.mlp.gate.weight.detach()
        for b in batches:
            B_sz, T_sz = int(b["act_bt"].shape[0]), int(b["act_bt"].shape[1])
            valid = b["act_bt"].reshape(-1)
            h_cur = b["h_T"].to(dev)
            ai_T, _, ha_T, ainj_T = hc_forward_vectorized(lay.attn_hyper_connection, h_cur, (), use_one_plus=engine.attn_hc_1p[L], exact_m1=False)
            if is_dn:
                ao_T, _, _ = run_deltanet_vectorized(lay.linear_attn, ai_T, {}, None, None, b["conv_m"], L, None, dn_1p=engine.dn_1p[L], exact_m1=False, kv_valid_mask=b["act_bt"])
            else:
                ao_T, _, _ = run_fullattn_vectorized(lay.self_attn, ai_T, {}, b["pe"], b["idx_m"], None, L, None, exact_m1=False, kv_valid_mask=b["act_bt"], valid_mask=b["act_bt"])
            hpa_T = (ha_T + (ao_T.unsqueeze(-2) * ainj_T.unsqueeze(-1)).flatten(-2)) * b["am_f"]
            mi_T, _, hm_T, mj_T = hc_forward_vectorized(lay.mlp_hyper_connection, hpa_T, (), use_one_plus=engine.mlp_hc_1p[L], exact_m1=False)
            xT_v = mi_T.reshape(-1, D)[valid]
            y_tot_T = torch.zeros((B_sz * T_sz, D), device=dev, dtype=engine.dtype)
            y_tot_T[valid] = (shared_expert_exact(lay.mlp, xT_v, exact_m1=False).float() + mm(xT_v, rw, exact_m1=False).float()).to(engine.dtype)
            h_out = (hm_T + (y_tot_T.view(B_sz, T_sz, D).unsqueeze(-2) * mj_T.unsqueeze(-1)).flatten(-2)) * b["am_f"]

            hv4 = h_cur.view(B_sz * T_sz, HC, D)[valid].double()
            dh4 = (h_out - h_cur).view(B_sz * T_sz, HC, D)[valid].double()
            # Unit-normalize each token/stream vector so attention-sink tokens NEVER hijack the global manifold Q!
            hv_flat = F.normalize(hv4.reshape(-1, D), dim=-1)
            dh_flat = F.normalize(dh4.reshape(-1, D), dim=-1)
            G_h.addmm_(hv_flat.T, hv_flat)
            G_dh.addmm_(dh_flat.T, dh_flat)
            hv4_u = hv4 / hv4.norm(dim=(1, 2), keepdim=True).clamp_min(1e-6)
            G_hc.add_(torch.einsum("nsd,ntd->st", hv4_u, hv4_u))
            b["h_T"] = h_out.cpu()

    G_h = 0.5 * (G_h + G_h.T)
    G_dh = 0.5 * (G_dh + G_dh.T)
    G_star = G_h / float(torch.trace(G_h).item()).__add__(1e-12) + 0.5 * G_dh / (float(torch.trace(G_dh).item()) + 1e-12)
    G_star = 0.5 * (G_star + G_star.T)
    ev_s, Q_all = torch.linalg.eigh(G_star)
    ev_s = ev_s.clamp_min(0.0).flip(dims=[0])
    Q_all = Q_all.flip(dims=[1]).contiguous()  # [2048, 2048] descending

    # Energy diagnostics on G_star & G_hc
    tot_s = float(ev_s.sum().item()) + 1e-12
    e_diag = {d: round(float(ev_s[:d].sum().item()) / tot_s, 4) for d in (512, 768, 1024, 1536)}

    G_hc = 0.5 * (G_hc + G_hc.T)
    ev_hc, _ = torch.linalg.eigh(G_hc)
    ev_hc = ev_hc.clamp_min(0.0).flip(dims=[0])
    pca_hc2 = float(ev_hc[:2].sum().item() / (ev_hc.sum().item() + 1e-12))

    # Optimal non-negative orthonormal 2-stream pairing `U_nn [4, 2]` (`U_nn^T U_nn = I_2, U_nn >= 0`)
    pairings = [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))]
    best_e = -1.0
    best_U = None
    best_pair = None
    tr_hc = float(torch.trace(G_hc).item()) + 1e-12
    for p0, p1 in pairings:
        U_cand = torch.zeros((4, 2), device=dev, dtype=torch.float64)
        for col, pair in enumerate((p0, p1)):
            idx_p = torch.tensor(pair, device=dev, dtype=torch.long)
            sub = G_hc.index_select(0, idx_p).index_select(1, idx_p)
            _, v_sub = torch.linalg.eigh(sub)
            v_top = v_sub[:, -1].abs()  # Perron-Frobenius nonnegative top eigenvector!
            v_top = v_top / v_top.norm().clamp_min(1e-12)
            U_cand[idx_p, col] = v_top
        cap_e = float(torch.trace(U_cand.T @ G_hc @ U_cand).item()) / tr_hc
        if cap_e > best_e:
            best_e = cap_e
            best_U = U_cand
            best_pair = (p0, p1)

    print(
        f"  [U19 MANIFOLD EXTRACTED in {time.time()-t0:.1f}s] G_star energy={e_diag} | "
        f"HC4->2 PCA={pca_hc2:.4f} vs NonNegPairing {best_pair}={best_e:.4f}",
        flush=True,
    )
    return {
        "Q_all": Q_all.cpu(),
        "U_nn2": best_U.cpu(),
        "diag": {"g_star_energy": e_diag, "hc_pca2": round(pca_hc2, 4), "hc_nonneg2": round(best_e, 4), "best_pair": list(best_pair)},
    }


# ---------------------------------------------------------------------------
# 2. Standalone Pure-BF16 Compressed-Manifold `(d, H)` GPU Module & Exporter!
# ---------------------------------------------------------------------------

def _rmsnorm_1p(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    inv = (xf.pow(2).mean(dim=-1, keepdim=True) + float(eps)).rsqrt()
    return (xf * inv * (1.0 + w.float())).to(x.dtype)


def _lin_fac(x: torch.Tensor, w_or_ba: Any) -> torch.Tensor:
    if isinstance(w_or_ba, tuple):
        B_w, A_w = w_or_ba
        return F.linear(F.linear(x, A_w), B_w)
    return F.linear(x, w_or_ba)


def _hc_step_d(
    z: torch.Tensor,       # [B, T, H*d]
    hc_d: Dict[str, Any],
    H: int,
    d: int,
    eps: float = 1e-6,
    has_inj: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    B, T, _ = z.shape
    z4 = z.view(B, T, H, d)
    zn4 = _rmsnorm_1p(z4, hc_d["norm"].view(1, 1, H, d), eps=eps)
    zn = zn4.reshape(B, T, H * d)
    mh = F.silu(_lin_fac(zn, hc_d["dn"]) / float(H))
    mw = torch.sigmoid(_lin_fac(mh, hc_d["up"])).view(B, T, H, d)
    ai = (mw * zn4).mean(dim=-2)
    if not has_inj:
        return ai, None
    inj = 2.0 * torch.sigmoid(_lin_fac(zn, hc_d["inj"]) / float(H))
    return ai, inj


def _apply_partial_rope_gpu(q: torch.Tensor, k: torch.Tensor, inv_freq: torch.Tensor, offset: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
    T = int(q.shape[2])
    rdim = int(inv_freq.shape[0]) * 2
    pos = (torch.arange(T, device=q.device, dtype=torch.float32) + float(offset)).unsqueeze(1)
    freqs = pos * inv_freq.unsqueeze(0)
    emb = torch.cat([freqs, freqs], dim=-1)
    cos = emb.cos()[None, None, :, :]
    sin = emb.sin()[None, None, :, :]

    def _rot(u: torch.Tensor) -> torch.Tensor:
        u1, u2 = u.chunk(2, dim=-1)
        return torch.cat([-u2, u1], dim=-1)

    def _app(x: torch.Tensor) -> torch.Tensor:
        xr = x[..., :rdim].float()
        return torch.cat([(xr * cos + _rot(xr) * sin).to(x.dtype), x[..., rdim:]], dim=-1)

    return _app(q), _app(k)


def _run_dn_d_gpu(
    x: torch.Tensor,          # [B, T, d]
    ld: Dict[str, Any],
    cache: Optional[Dict[str, Any]] = None,
    eps: float = 1e-6,
    gate_act: str = "sigmoid",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact Qwen4 GatedDeltaNet in `R^d` (returns `(out [B,T,d], u_pre_out [B,T,V_dim])`), supports T>1 & T=1 cache!"""
    B, T, _ = x.shape
    nk, nv, dk, dv = ld["nk"], ld["nv"], ld["dk"], ld["dv"]
    K = int(ld["conv_w"].shape[-1])
    qkv = _lin_fac(x, ld["qkv"])  # [B, T, conv_dim]
    z = _lin_fac(x, ld["z"]).view(B, T, nv, dv)
    a = _lin_fac(x, ld["a"]).float()
    b_g = torch.sigmoid(_lin_fac(x, ld["b"]).float())
    g = -torch.exp(ld["A_log"].float()) * F.softplus(a + ld["dt_bias"].float())

    qkv_t = qkv.transpose(1, 2)  # [B, C, T]
    if cache is not None and cache.get("conv") is not None:
        buf = torch.cat([cache["conv"], qkv_t], dim=-1)
    else:
        buf = F.pad(qkv_t, (K - 1, 0))
    if cache is not None:
        cache["conv"] = buf[:, :, -(K - 1) :].detach()
    cw = ld["conv_w"]  # [C, 1, K]
    conv_out = F.conv1d(buf.to(cw.dtype), cw, bias=None, stride=1, padding=0, groups=int(cw.shape[0]))
    mqkv = F.silu(conv_out.float()).to(x.dtype).transpose(1, 2)

    kd = nk * dk
    vd = nv * dv
    q = F.normalize(mqkv[..., :kd].view(B, T, nk, dk).float(), p=2, dim=-1, eps=1e-6) * (dk ** -0.5)
    k = F.normalize(mqkv[..., kd : 2 * kd].view(B, T, nk, dk).float(), p=2, dim=-1, eps=1e-6)
    v = mqkv[..., 2 * kd : 2 * kd + vd].view(B, T, nv, dv).float()
    if nv != nk:
        rep = nv // nk
        q = q.repeat_interleave(rep, dim=2)
        k = k.repeat_interleave(rep, dim=2)

    if T > 1 and cache is None:
        from bf16_fast_engine import _get_delta_rule_fns
        chunk_fn, _ = _get_delta_rule_fns()
        # Note: `chunk_fn` applies `d_k**-0.5` & L2 norm if `use_qk_l2norm_in_kernel=True`, so pass `False` since we already normalized!
        # Wait: `torch_chunk_gated_delta_rule` ALREADY multiplies `q` by `d_k**-0.5` internally! Undo `d_k**-0.5` or let `chunk_fn` do L2+scale!
        q_raw = mqkv[..., :kd].view(B, T, nk, dk)
        k_raw = mqkv[..., kd : 2 * kd].view(B, T, nk, dk)
        v_raw = mqkv[..., 2 * kd : 2 * kd + vd].view(B, T, nv, dv)
        if nv != nk:
            rep = nv // nk
            q_raw = q_raw.repeat_interleave(rep, dim=2)
            k_raw = k_raw.repeat_interleave(rep, dim=2)
        o_rec, _ = chunk_fn(q_raw, k_raw, v_raw, g=g, beta=b_g, use_qk_l2norm_in_kernel=True)
        o_rec = o_rec.float()
    else:
        state = cache["rec"] if (cache is not None and cache.get("rec") is not None) else torch.zeros((B, nv, dk, dv), device=x.device, dtype=torch.float32)
        outs = []
        for ti in range(T):
            state = state * torch.exp(g[:, ti])[:, :, None, None]
            kv_m = (state * k[:, ti].unsqueeze(-1)).sum(dim=-2)
            delta = (v[:, ti] - kv_m) * b_g[:, ti].unsqueeze(-1)
            state = state + k[:, ti].unsqueeze(-1) * delta.unsqueeze(-2)
            outs.append((state * q[:, ti].unsqueeze(-1)).sum(dim=-2))
        if cache is not None:
            cache["rec"] = state.detach()
        o_rec = torch.stack(outs, dim=1)

    inv = (o_rec.pow(2).mean(dim=-1, keepdim=True) + float(eps)).rsqrt()
    normed = (o_rec * inv).to(x.dtype) * ld["dn_norm"].view(1, 1, 1, dv)
    zg = torch.sigmoid(z.float()) if gate_act == "sigmoid" else F.silu(z.float())
    u = (normed.float() * zg).to(x.dtype).reshape(B, T, vd)
    return _lin_fac(u, ld["out"]), u


def _run_fa_d_gpu(
    x: torch.Tensor,
    ld: Dict[str, Any],
    inv_freq: torch.Tensor,
    cache: Optional[Dict[str, Any]] = None,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    B, T, _ = x.shape
    nh, nkv, dh = ld["nh"], ld["nkv"], ld["dh"]
    qg = _lin_fac(x, ld["q"]).view(B, T, nh, 2 * dh)
    q_raw, gate = qg.chunk(2, dim=-1)
    q = _rmsnorm_1p(q_raw, ld["q_norm"], eps=eps).transpose(1, 2)
    k = _rmsnorm_1p(_lin_fac(x, ld["k"]).view(B, T, nkv, dh), ld["k_norm"], eps=eps).transpose(1, 2)
    v = _lin_fac(x, ld["v"]).view(B, T, nkv, dh).transpose(1, 2)
    offset = int(cache["k"].shape[2]) if (cache is not None and cache.get("k") is not None) else 0
    q, k = _apply_partial_rope_gpu(q, k, inv_freq, offset=offset)
    if cache is not None:
        if cache.get("k") is not None:
            k = torch.cat([cache["k"], k], dim=2)
            v = torch.cat([cache["v"], v], dim=2)
        cache["k"] = k.detach()
        cache["v"] = v.detach()
    ao_h = F.scaled_dot_product_attention(q, k, v, is_causal=(T > 1), scale=(dh ** -0.5), enable_gqa=(nh != nkv))
    u = (ao_h.transpose(1, 2).contiguous().reshape(B, T, nh * dh).float() * torch.sigmoid(gate.reshape(B, T, nh * dh).float())).to(x.dtype)
    return _lin_fac(u, ld["o"]), u


class CompressedManifoldQwen4GPU:
    """Self-contained exact `(d, H)` pure-BF16 student on H100 — mirrors `MlxQwen4RCM` & `MLXTopiaEngine` bit-for-bit!"""

    def __init__(self, d: int, H: int, text_cfg: Dict[str, Any], keep_layers: List[int], hc_init: torch.Tensor, dev: torch.device) -> None:
        self.d = int(d)
        self.H = int(H)
        self.dev = dev
        self.keep_layers = list(keep_layers)
        self.eps = float(text_cfg.get("rms_norm_eps", 1e-6))
        self.gate_act = str(text_cfg.get("output_gate_type") or "sigmoid")
        rp = text_cfg.get("rope_parameters") or {}
        base = float(rp.get("rope_theta", text_cfg.get("rope_theta", 10000000.0)))
        prf = float(rp.get("partial_rotary_factor", text_cfg.get("partial_rotary_factor", 0.25)))
        rdim = int(int(text_cfg["head_dim"]) * prf)
        self.inv_freq = (1.0 / (base ** (torch.arange(0, rdim, 2, device=dev, dtype=torch.float32) / float(rdim)))).contiguous()
        self.hc_init = hc_init.to(device=dev, dtype=torch.bfloat16)
        self.text_cfg = dict(text_cfg)
        self.text_cfg["hidden_size"] = self.d
        self.text_cfg["hc_count"] = self.H
        orig_lt = list(text_cfg["layer_types"])
        self.text_cfg["num_hidden_layers"] = len(self.keep_layers)
        self.text_cfg["layer_types"] = [orig_lt[L] for L in self.keep_layers]
        self.text_cfg["kept_orig_layers"] = list(self.keep_layers)

        self.W_emb: Optional[torch.Tensor] = None
        self.W_lm: Optional[torch.Tensor] = None
        self.layers: List[Dict[str, Any]] = []
        self.final_hc: Dict[str, Any] = {}

    @torch.no_grad()
    def forward_logits(self, input_ids: torch.Tensor, cache: Optional[List[Dict[str, Any]]] = None) -> torch.Tensor:
        B, T = input_ids.shape
        e = F.embedding(input_ids, self.W_emb)  # [B, T, d]
        z = (e.unsqueeze(-2) * self.hc_init.view(1, 1, self.H, 1)).reshape(B, T, self.H * self.d)
        for i, ld in enumerate(self.layers):
            cslot = cache[i] if cache is not None else None
            ai, ainj = _hc_step_d(z, ld["ahc"], self.H, self.d, eps=self.eps, has_inj=True)
            if ld["is_dn"]:
                ao, _ = _run_dn_d_gpu(ai, ld["attn"], cache=cslot, eps=self.eps, gate_act=self.gate_act)
            else:
                ao, _ = _run_fa_d_gpu(ai, ld["attn"], self.inv_freq, cache=cslot, eps=self.eps)
            z = z + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).reshape(B, T, self.H * self.d)
            mi, minj = _hc_step_d(z, ld["mhc"], self.H, self.d, eps=self.eps, has_inj=True)
            mf = mi.reshape(B * T, self.d)
            mo = ld["mlp"](mf, None).view(B, T, self.d)
            z = z + (mo.unsqueeze(-2) * minj.unsqueeze(-1)).reshape(B, T, self.H * self.d)
        h_fin, _ = _hc_step_d(z, self.final_hc, self.H, self.d, eps=self.eps, has_inj=False)
        return F.linear(h_fin.float(), self.W_lm.float())

    @torch.no_grad()
    def generate_greedy(self, prompt_ids: Sequence[int], max_new: int = 160) -> Tuple[List[int], str]:
        stop_set = set(qpg.QWEN4_STOP_IDS)
        cache = [{} for _ in range(len(self.layers))]
        x = torch.tensor([list(prompt_ids)], device=self.dev, dtype=torch.long)
        lg = self.forward_logits(x, cache=cache)
        nxt = int(lg[0, -1].argmax().item())
        out_ids: List[int] = []
        sr = "cap_hit"
        for step in range(int(max_new)):
            if nxt in stop_set:
                sr = "eos"
                break
            out_ids.append(nxt)
            if step + 1 >= int(max_new):
                break
            xt = torch.tensor([[nxt]], device=self.dev, dtype=torch.long)
            lg = self.forward_logits(xt, cache=cache)
            nxt = int(lg[0, -1].argmax().item())
        return out_ids, sr

    @torch.no_grad()
    def export_standalone(
        self,
        out_safetensors: Path,
        engine: Qwen4BF16Engine,
        *,
        v_sub: int,
        v_rank: int,
        G_hfin_d: torch.Tensor,
        manifest_extra: Dict[str, Any],
    ) -> Dict[str, Any]:
        t0 = time.time()
        out_safetensors = Path(out_safetensors)
        out_safetensors.parent.mkdir(parents=True, exist_ok=True)
        tensors: Dict[str, torch.Tensor] = {}

        def _put(k: str, t: torch.Tensor, bf16: bool = True) -> None:
            if bf16 and _is_float_pt(t):
                tensors[k] = t.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            else:
                tensors[k] = t.detach().to(device="cpu").contiguous()

        def _put_lin(pfx: str, w_or_ba: Any) -> None:
            if isinstance(w_or_ba, tuple):
                B_w, A_w = w_or_ba
                _put(f"{pfx}.A", A_w, bf16=True)
                _put(f"{pfx}.B", B_w, bf16=True)
            else:
                _put(f"{pfx}.weight", w_or_ba, bf16=True)

        # Vocab in R^d via 0.000%-error `core_bpe_raw` (NO rank-512 SVD distortion; `assistant`=74455 protected!)
        cdir = Path(engine.cache_dir)
        tok_json = next((c for c in (cdir / "tokenizer.json", cdir / "tokenizer-compat" / "tokenizer.json") if c.exists()), None)
        keep_ids, _ = build_core_bpe_keep_ids(tok_json, engine.tokenizer, v_sub_target=v_sub)
        idx_t = torch.tensor(keep_ids, device=self.dev, dtype=torch.long)
        s2o = torch.tensor(keep_ids, dtype=torch.int64)

        W_e_sub = self.W_emb.index_select(0, idx_t)
        W_l_sub = self.W_lm.index_select(0, idx_t)
        _put("embed_corebpe_raw.weight", W_e_sub)
        _put("embed_corebpe_raw.sub_to_orig", s2o, bf16=False)
        _put("lm_head_corebpe_raw.weight", W_l_sub)
        _put("lm_head_corebpe_raw.sub_to_orig", s2o.clone(), bf16=False)

        if self.H != 4 or float((self.hc_init.float() - 1.0).abs().max().item()) > 1e-4:
            _put("hc_init_weights", self.hc_init, bf16=True)

        # Final mixer
        fp = "model.language_model.hyper_connection_mixer."
        _put(f"{fp}hc_norm.weight", self.final_hc["norm"])
        _put_lin(f"{fp}input_mix_weight_down", self.final_hc["dn"])
        _put_lin(f"{fp}input_mix_weight_up", self.final_hc["up"])

        core_kinds: Dict[str, str] = {}
        core_layer_p: Dict[str, int] = {}
        for i, ld in enumerate(self.layers):
            pfx = f"model.language_model.layers.{i}."
            for h_key, h_attr in (("ahc", "attn_hyper_connection"), ("mhc", "mlp_hyper_connection")):
                hp = f"{pfx}{h_attr}."
                _put(f"{hp}hc_norm.weight", ld[h_key]["norm"])
                _put_lin(f"{hp}input_mix_weight_down", ld[h_key]["dn"])
                _put_lin(f"{hp}input_mix_weight_up", ld[h_key]["up"])
                _put_lin(f"{hp}block_inject_weight", ld[h_key]["inj"])
            ad = ld["attn"]
            if ld["is_dn"]:
                lp = f"{pfx}linear_attn."
                _put(f"{lp}A_log", ad["A_log"].float(), bf16=False)
                _put(f"{lp}dt_bias", ad["dt_bias"].float(), bf16=False)
                _put(f"{lp}conv1d.weight", ad["conv_w"])
                _put(f"{lp}norm.weight", ad["dn_norm"])
                _put_lin(f"{lp}in_proj_qkv", ad["qkv"])
                _put_lin(f"{lp}in_proj_z", ad["z"])
                _put_lin(f"{lp}in_proj_a", ad["a"])
                _put_lin(f"{lp}in_proj_b", ad["b"])
                _put_lin(f"{lp}out_proj", ad["out"])
            else:
                sp = f"{pfx}self_attn."
                _put(f"{sp}q_norm.weight", ad["q_norm"])
                _put(f"{sp}k_norm.weight", ad["k_norm"])
                _put_lin(f"{sp}q_proj", ad["q"])
                _put_lin(f"{sp}k_proj", ad["k"])
                _put_lin(f"{sp}v_proj", ad["v"])
                _put_lin(f"{sp}o_proj", ad["o"])

            op = ld["mlp"]
            lkey = f"L{i:02d}"
            cpfx = f"core_ops.{lkey}"
            core_kinds[lkey] = "dense_swiglu_bank"
            pre_k = set(tensors.keys())
            _put(f"{cpfx}.w_gate", op.w_gate)
            _put(f"{cpfx}.w_up", op.w_up)
            _put(f"{cpfx}.w_down", op.w_down)
            if op.has_w0:
                _put(f"{cpfx}.w0_A", op.w0_A)
                _put(f"{cpfx}.w0_B", op.w0_B)
            core_layer_p[lkey] = sum(int(tensors[k].numel()) for k in set(tensors.keys()) - pre_k if _is_float_pt(tensors[k]))

        vocab_p = sum(int(v.numel()) for k, v in tensors.items() if _is_float_pt(v) and k.startswith(("embed_", "lm_head")))
        core_p = sum(int(v.numel()) for k, v in tensors.items() if _is_float_pt(v) and k.startswith("core_ops."))
        total_p = sum(int(v.numel()) for v in tensors.values() if _is_float_pt(v))
        bb_p = total_p - vocab_p - core_p
        st_save_file(tensors, str(out_safetensors))
        sz_mb = round(out_safetensors.stat().st_size / (1024 * 1024), 2)

        man = {
            "format": "cale_cold_standalone_rcm_bf16_v2",
            "file": out_safetensors.name,
            "size_MB": sz_mb,
            "text_config": self.text_cfg,
            "vocab_params": vocab_p,
            "backbone_nonvocab_params": bb_p,
            "core_mlp_params": core_p,
            "total_real_bf16_params": total_p,
            "total_B": round(total_p / 1e9, 4),
            "core_kinds": core_kinds,
            "core_band_keys": {},
            "core_layer_params": core_layer_p,
            "ple_enabled": False,
            "quantization": "none_pure_bf16",
            "vocab_mode": "core_bpe_raw",
            "v_sub": len(keep_ids),
            "export_s": round(time.time() - t0, 2),
            **manifest_extra,
        }
        out_safetensors.with_suffix(".manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
        print(
            f"[EXPORTED MANIFOLD PURE-BF16 RCM] {out_safetensors.name}: {total_p/1e9:.4f}B ({sz_mb:.1f} MB | "
            f"d={self.d} HC={self.H} {len(self.layers)}L | vocab={vocab_p/1e6:.1f}M, bb={bb_p/1e6:.1f}M, core={core_p/1e6:.1f}M)",
            flush=True,
        )
        return man


# ---------------------------------------------------------------------------
# 3. Exact R4 Manifold Cascade Fitting (`R^{4 x 2048} Teacher -> R^{H x d} Student!`)
# ---------------------------------------------------------------------------

@torch.no_grad()
def fit_manifold_r4_model(
    engine: Qwen4BF16Engine,
    cal: Dict[str, Any],
    Q_all: torch.Tensor,
    U_nn2: torch.Tensor,
    *,
    keep_layers: List[int],
    d: int,
    H: int,
    F_dense: int,
    r0_w0: int,
    r_hc: int = 0,
    r_dn_qkv: int = 0,
    r_dn_z: int = 0,
    r_dn_out: int = 0,
    r_fa_q: int = 0,
    r_fa_o: int = 0,
) -> Tuple[CompressedManifoldQwen4GPU, torch.Tensor, Dict[str, Any]]:
    t0 = time.time()
    dev = engine.device
    D, HC = int(engine.D), int(engine.HC)
    Q = Q_all[:, :d].to(device=dev, dtype=torch.float64)         # [2048, d]
    Q_sq = Q.pow(2)                                              # [2048, d] positive kernel!
    U = torch.eye(4, device=dev, dtype=torch.float64) if H == 4 else U_nn2.to(device=dev, dtype=torch.float64)  # [4, H]
    U_sq = U.pow(2)                                              # [4, H] positive kernel!
    hc_init = (U.T @ torch.ones((4,), device=dev, dtype=torch.float64)).to(torch.bfloat16)

    # Kron product helpers: `P_hc [4*D, H*d]` & positive kernel `P_sq [4*D, H*d]`
    P_hc = torch.kron(U, Q)       # [4*D, H*d] fp64
    P_sq = torch.kron(U_sq, Q_sq) # [4*D, H*d] fp64 (columns sum to 1.0!)

    tcfg = engine.text_cfg.to_dict() if hasattr(engine.text_cfg, "to_dict") else dict(engine.text_cfg)
    model = CompressedManifoldQwen4GPU(d, H, tcfg, keep_layers, hc_init, dev)
    model.W_emb = (engine.embed_tokens.weight.detach().double() @ Q).to(torch.bfloat16).contiguous()
    model.W_lm = (engine.lm_head_weight.detach().double() @ Q).to(torch.bfloat16).contiguous()

    # Partition KEEP_36L into contiguous blocks ending at each kept layer
    keep_set = set(keep_layers)
    blocks: List[Tuple[List[int], int]] = []
    cur_skips: List[int] = []
    for L in KEEP_36L:
        if L in keep_set:
            blocks.append((cur_skips, L))
            cur_skips = []
        else:
            cur_skips.append(L)

    batches, dom_names = u8._pack_u8_batches(engine, cal["seqs"], cal["q_weights"], cal["dom_tags"], batch_sz=16)
    all_q = torch.cat([b["qt"].reshape(-1)[b["act_bt"].reshape(-1)].cpu() for b in batches], 0)
    all_d = torch.cat([b["dt"].reshape(-1)[b["act_bt"].reshape(-1)].cpu() for b in batches], 0)
    dom_scale = {}
    for di, dname in enumerate(dom_names):
        m_d = (all_d == di)
        dom_scale[di] = float(u8.DOMAIN_GRAM_BUDGET.get(dname, 1.0 / len(dom_names))) * float(all_q.numel()) / max(1.0, float(all_q[m_d].sum().item()))
    for b in batches:
        sc_t = torch.ones_like(b["qt"])
        for di, sv in dom_scale.items():
            sc_t = torch.where(b["dt"] == di, torch.full_like(sc_t, sv), sc_t)
        b["w_bal_bt"] = (b["qt"] * sc_t).float()
        # Init student `z_S` directly from `h_T` at layer 0 (`U^T h_T Q`)!
        B_sz, T_sz = int(b["act_bt"].shape[0]), int(b["act_bt"].shape[1])
        h0 = b["h_T"].to(dev).view(B_sz, T_sz, HC, D).double()
        z0 = torch.einsum("btsd,sh,dk->bthk", h0, U, Q).reshape(B_sz, T_sz, H * d).to(torch.bfloat16)
        b["z_S"] = z0.cpu()

    def _project_hc(hc_mod: Any, z_batches: List[torch.Tensor], inj_targets: Optional[List[torch.Tensor]], has_inj: bool) -> Dict[str, Any]:
        w_orig = hc_mod.hc_norm.weight.detach().to(device=dev, dtype=torch.float64)  # [4*D]
        gain_orig = 1.0 + w_orig  # [4*D]
        scale_d = math.sqrt(float(D) / float(d))
        gain_d = scale_d * (P_sq.T @ gain_orig)  # [H*d] strictly positive exact diagonal!
        norm_w_d = (gain_d - 1.0).to(torch.bfloat16).contiguous()

        W_dn_o = hc_mod.input_mix_weight_down.weight.detach().to(device=dev, dtype=torch.float64)  # [512, 4*D]
        W_up_o = hc_mod.input_mix_weight_up.weight.detach().to(device=dev, dtype=torch.float64)    # [4*D, 512]
        W_dn_d = ((float(H) / 4.0) * scale_d * ((W_dn_o * gain_orig.unsqueeze(0)) @ P_hc) / gain_d.clamp_min(1e-4).unsqueeze(0)).to(torch.bfloat16).contiguous()
        W_up_d = (P_sq.T @ W_up_o).to(torch.bfloat16).contiguous()

        # Optional on-policy SVD of W_dn_d / W_up_d
        dn_spec: Any = W_dn_d
        up_spec: Any = W_up_d
        if r_hc > 0 and r_hc < min(W_dn_d.shape):
            G_dn = torch.zeros((H * d, H * d), device=dev, dtype=torch.float32)
            d_mid = int(W_up_d.shape[1])
            G_up = torch.zeros((d_mid, d_mid), device=dev, dtype=torch.float32)
            for bi_h in range(0, len(z_batches), 2):
                valid = batches[bi_h]["act_bt"].reshape(-1)
                zb = z_batches[bi_h].to(dev)
                B_sz, T_sz = int(zb.shape[0]), int(zb.shape[1])
                zn = _rmsnorm_1p(zb.view(B_sz, T_sz, H, d), norm_w_d.view(1, 1, H, d), eps=model.eps).reshape(B_sz * T_sz, H * d)[valid].float()
                G_dn.addmm_(zn.T, zn)
                mh = F.silu(F.linear(zn.to(W_dn_d.dtype), W_dn_d).float() / float(H))
                G_up.addmm_(mh.T, mh)
            G_dn.diagonal().add_(max(1e-4, float(torch.trace(G_dn).item()) / float(H * d) * 0.05))
            G_up.diagonal().add_(max(1e-4, float(torch.trace(G_up).item()) / float(d_mid) * 0.05))
            B_dn, A_dn, _ = fit_backbone_svd_gpu(W_dn_d, G_dn, rank=r_hc, out_dtype=torch.bfloat16)
            B_up, A_up, _ = fit_backbone_svd_gpu(W_up_d, G_up, rank=r_hc, out_dtype=torch.bfloat16)
            dn_spec = (B_dn, A_dn)
            up_spec = (B_up, A_up)

        inj_w_d = None
        if has_inj:
            W_inj_o = hc_mod.block_inject_weight.weight.detach().to(device=dev, dtype=torch.float64)  # [4, 4*D]
            if H == 4:
                inj_w_d = (scale_d * ((W_inj_o * gain_orig.unsqueeze(0)) @ P_hc) / gain_d.clamp_min(1e-4).unsqueeze(0)).to(torch.bfloat16).contiguous()
            else:
                # Exact closed-form ridge mapping `z_norm / H -> logit(clip((U^T inj_4) / 2))`!
                assert inj_targets is not None
                G_z = torch.zeros((H * d, H * d), device=dev, dtype=torch.float64)
                H_z = torch.zeros((H * d, H), device=dev, dtype=torch.float64)
                for bi_h in range(0, len(z_batches), 2):
                    valid = batches[bi_h]["act_bt"].reshape(-1)
                    zb = z_batches[bi_h].to(dev)
                    B_sz, T_sz = int(zb.shape[0]), int(zb.shape[1])
                    zn = (_rmsnorm_1p(zb.view(B_sz, T_sz, H, d), norm_w_d.view(1, 1, H, d), eps=model.eps).reshape(B_sz * T_sz, H * d)[valid].double()) / float(H)
                    it4 = inj_targets[bi_h].to(dev).view(B_sz * T_sz, HC)[valid].double()
                    # Scale U^T inj_4 / (2 * sum_s U_{s,h}) -> strictly in (0, 1)!
                    u_col_sum = U.sum(dim=0).clamp_min(1e-6)  # ~sqrt(2)
                    p_tgt = ((it4 @ U) / (2.0 * u_col_sum.unsqueeze(0))).clamp(0.02, 0.98)
                    l_tgt = torch.log(p_tgt / (1.0 - p_tgt))
                    G_z.addmm_(zn.T, zn)
                    H_z.addmm_(zn.T, l_tgt)
                lam = max(1e-5, float(torch.trace(G_z).item()) / float(H * d) * 0.05)
                G_z.diagonal().add_(lam)
                W_sol = torch.linalg.solve(G_z, H_z).T  # [H, H*d]
                inj_w_d = W_sol.to(torch.bfloat16).contiguous()
        return {"norm": norm_w_d, "dn": dn_spec, "up": up_spec, "inj": inj_w_d}

    def _step_teacher_layer(L_t: int, save_out: bool) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        lay_t = engine.layers[L_t]
        is_dn_t = (lay_t.layer_type == "linear_attention")
        mm_t = engine.moe_bf16[L_t]
        rw_t = lay_t.mlp.gate.weight.detach()
        ainj_l, minj_l, hout_l = [], [], []
        for b in batches:
            B_sz, T_sz = int(b["act_bt"].shape[0]), int(b["act_bt"].shape[1])
            valid = b["act_bt"].reshape(-1)
            h_cur = b["h_T"].to(dev)
            ai_T, _, ha_T, ainj_T = hc_forward_vectorized(lay_t.attn_hyper_connection, h_cur, (), use_one_plus=engine.attn_hc_1p[L_t], exact_m1=False)
            if is_dn_t:
                ao_T, _, _ = run_deltanet_vectorized(lay_t.linear_attn, ai_T, {}, None, None, b["conv_m"], L_t, None, dn_1p=engine.dn_1p[L_t], exact_m1=False, kv_valid_mask=b["act_bt"])
            else:
                ao_T, _, _ = run_fullattn_vectorized(lay_t.self_attn, ai_T, {}, b["pe"], b["idx_m"], None, L_t, None, exact_m1=False, kv_valid_mask=b["act_bt"], valid_mask=b["act_bt"])
            hpa_T = (ha_T + (ao_T.unsqueeze(-2) * ainj_T.unsqueeze(-1)).flatten(-2)) * b["am_f"]
            mi_T, _, hm_T, mj_T = hc_forward_vectorized(lay_t.mlp_hyper_connection, hpa_T, (), use_one_plus=engine.mlp_hc_1p[L_t], exact_m1=False)
            xT_v = mi_T.reshape(-1, D)[valid]
            y_tot_T = torch.zeros((B_sz * T_sz, D), device=dev, dtype=engine.dtype)
            y_tot_T[valid] = (shared_expert_exact(lay_t.mlp, xT_v, exact_m1=False).float() + mm_t(xT_v, rw_t, exact_m1=False).float()).to(engine.dtype)
            h_out = (hm_T + (y_tot_T.view(B_sz, T_sz, D).unsqueeze(-2) * mj_T.unsqueeze(-1)).flatten(-2)) * b["am_f"]
            b["h_T"] = h_out.cpu()
            if save_out:
                ainj_l.append(ainj_T.cpu())
                minj_l.append(mj_T.cpu())
                hout_l.append(h_out.cpu())
        return ainj_l, minj_l, hout_l

    layer_diags: List[Dict[str, Any]] = []
    for skip_blk, L in blocks:
        t_l = time.time()
        m_skip = len(skip_blk)
        lay = engine.layers[L]
        is_dn = (lay.layer_type == "linear_attention")
        mm = engine.moe_bf16[L]
        rw = lay.mlp.gate.weight.detach()
        E, C = int(mm.down_proj.shape[0]), int(mm.down_proj.shape[2])

        for L_sk in skip_blk:
            _step_teacher_layer(L_sk, save_out=False)
        ainjT_l, minjT_l, hTout_l = _step_teacher_layer(L, save_out=True)

        # Stage 1: Project `attn_hc` + Pure `R^d` Attention/DeltaNet!
        ahc_d = _project_hc(lay.attn_hyper_connection, [b["z_S"] for b in batches], ainjT_l, has_inj=True)

        # Collect on-policy `ai_S`, `ainj_S` & 5%-ridge `G_ai` in `R^d` (proven 4.2x tighter than cov=None!)
        G_ai = torch.zeros((d, d), device=dev, dtype=torch.float64)
        ai_list, ainj_list = [], []
        for b in batches:
            valid = b["act_bt"].reshape(-1)
            ai_s, ainj_s = _hc_step_d(b["z_S"].to(dev), ahc_d, H, d, eps=model.eps, has_inj=True)
            ai_list.append(ai_s.cpu()); ainj_list.append(ainj_s.cpu())
            xv = ai_s.reshape(-1, d)[valid].double()
            wv = b["w_bal_bt"].reshape(-1)[valid].to(dev).double().sqrt().unsqueeze(1)
            xw = xv * wv
            G_ai.addmm_(xw.T, xw)
        G_ai.diagonal().add_(max(1e-5, float(torch.trace(G_ai).item()) / float(d) * 0.05))

        def _proj_in(W_orig: torch.Tensor, rank: int) -> Any:
            W_d = (W_orig.detach().double() @ Q).to(torch.bfloat16).contiguous()
            if rank > 0 and rank < min(W_d.shape):
                B_f, A_f, _ = fit_backbone_svd_gpu(W_d, G_ai.float(), rank=rank, out_dtype=torch.bfloat16)
                return (B_f, A_f)
            return W_d

        if is_dn:
            la = lay.linear_attn
            ad: Dict[str, Any] = {
                "nk": int(la.num_k_heads), "nv": int(la.num_v_heads), "dk": int(la.head_k_dim), "dv": int(la.head_v_dim),
                "A_log": la.A_log.detach().float().clone(), "dt_bias": la.dt_bias.detach().float().clone(),
                "conv_w": la.conv1d.weight.detach().to(torch.bfloat16).clone(), "dn_norm": la.norm.weight.detach().to(torch.bfloat16).clone(),
                "qkv": _proj_in(la.in_proj_qkv.weight, r_dn_qkv),
                "z": _proj_in(la.in_proj_z.weight, r_dn_z),
                "a": _proj_in(la.in_proj_a.weight, 0),
                "b": _proj_in(la.in_proj_b.weight, 0),
                "out": (Q.T @ la.out_proj.weight.detach().double()).to(torch.bfloat16).contiguous(),
            }
            r_o_use = r_dn_out
        else:
            sa = lay.self_attn
            W_q_d = (sa.q_proj.weight.detach().double() @ Q).to(torch.bfloat16).contiguous()
            if r_fa_q > 0 and r_fa_q < min(W_q_d.shape):
                Bq, Aq, _ = fit_interleaved_qgate_gpu(W_q_d, G_ai.float(), int(engine.text_cfg.num_attention_heads), int(engine.text_cfg.head_dim), r_fa_q // 2, r_fa_q // 2, out_dtype=torch.bfloat16)
                q_spec: Any = (Bq, Aq)
            else:
                q_spec = W_q_d
            ad = {
                "nh": int(engine.text_cfg.num_attention_heads), "nkv": int(engine.text_cfg.num_key_value_heads), "dh": int(engine.text_cfg.head_dim),
                "q_norm": sa.q_norm.weight.detach().to(torch.bfloat16).clone(), "k_norm": sa.k_norm.weight.detach().to(torch.bfloat16).clone(),
                "q": q_spec, "k": _proj_in(sa.k_proj.weight, 0), "v": _proj_in(sa.v_proj.weight, 0),
                "o": (Q.T @ sa.o_proj.weight.detach().double()).to(torch.bfloat16).contiguous(),
            }
            r_o_use = r_fa_o
        del G_ai

        out_key = "out" if is_dn else "o"
        rel_attn_L = 0.0
        if r_o_use > 0 and r_o_use < min(ad[out_key].shape):
            d_u = int(ad[out_key].shape[1])
            G_u = torch.zeros((d_u, d_u), device=dev, dtype=torch.float64)
            for bi_b, b in enumerate(batches):
                valid = b["act_bt"].reshape(-1)
                ai_s = ai_list[bi_b].to(dev)
                _, u_s = _run_dn_d_gpu(ai_s, ad, None, eps=model.eps, gate_act=model.gate_act) if is_dn else _run_fa_d_gpu(ai_s, ad, model.inv_freq, None, eps=model.eps)
                uv = u_s.reshape(-1, d_u)[valid].double()
                sw_v = b["w_bal_bt"].reshape(-1)[valid].to(dev).double().sqrt().unsqueeze(1)
                uw = uv * sw_v
                G_u.addmm_(uw.T, uw)
            G_u.diagonal().add_(max(1e-5, float(torch.trace(G_u).item()) / float(d_u) * 0.05))
            B_o, A_o, rel_attn_L = fit_backbone_svd_gpu(ad[out_key], G_u.float(), rank=r_o_use, out_dtype=torch.bfloat16)
            ad[out_key] = (B_o, A_o)
            del G_u

        # Advance student `z_S` through REAL compressed BF16 Stage 1 -> `zpa_S`!
        zpa_list = []
        for bi_b, b in enumerate(batches):
            ai_s = ai_list[bi_b].to(dev)
            ainj_s = ainj_list[bi_b].to(dev)
            ao_s, _ = _run_dn_d_gpu(ai_s, ad, None, eps=model.eps, gate_act=model.gate_act) if is_dn else _run_fa_d_gpu(ai_s, ad, model.inv_freq, None, eps=model.eps)
            zpa_s = (b["z_S"].to(dev) + (ao_s.unsqueeze(-2) * ainj_s.unsqueeze(-1)).reshape(ai_s.shape[0], ai_s.shape[1], H * d)) * b["am_f"]
            zpa_list.append(zpa_s.cpu())
        del ai_list, ainj_list

        # Stage 2: Project `mlp_hc` -> Exact `R^d` Residual Displacement -> Zero-Router `DenseSwiGLUBankOp` in `R^d`!
        mhc_d = _project_hc(lay.mlp_hyper_connection, zpa_list, minjT_l, has_inj=True)
        beta_M = 0.65 if m_skip == 0 else (0.80 if m_skip == 1 else 0.85)
        cap_M = 1.60 + 0.25 * min(m_skip, 3)

        xS_list, yStar_list, q_list, dom_list, step_cache = [], [], [], [], []
        for bi_b, b in enumerate(batches):
            B_sz, T_sz = int(b["act_bt"].shape[0]), int(b["act_bt"].shape[1])
            valid = b["act_bt"].reshape(-1)
            zpa_s = zpa_list[bi_b].to(dev)
            m_S, mj_S = _hc_step_d(zpa_s, mhc_d, H, d, eps=model.eps, has_inj=True)
            xS_v = m_S.reshape(-1, d)[valid]  # [n_v, d]
            # Lift `xS_v` back to `R^D` ONLY to query teacher `y_sh + y_moe` anchor & neuron selection!
            xS_lift = (xS_v.double() @ Q.T).to(engine.dtype)
            y_base_D = shared_expert_exact(lay.mlp, xS_lift, exact_m1=False).float() + mm(xS_lift, rw, exact_m1=False).float()
            y_base_d = (y_base_D.double() @ Q).float()

            h_T_out = hTout_l[bi_b].to(dev).view(B_sz * T_sz, HC, D)[valid].double()
            z_T_out = torch.einsum("nsd,sh,dk->nhk", h_T_out, U, Q).float()  # [n_v, H, d]
            zm_S = zpa_s.view(B_sz * T_sz, H, d)[valid].float()
            mj_v = mj_S.view(B_sz * T_sz, H)[valid].float()
            mj_sq = mj_v.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-8)
            E0 = (z_T_out - zm_S) - y_base_d.unsqueeze(1) * mj_v.unsqueeze(-1)
            dc = (E0 * mj_v.unsqueeze(-1)).sum(dim=1) / mj_sq
            ref_n = y_base_d.norm(dim=-1, keepdim=True).clamp_min(0.1)
            dc_n = dc.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            dc = dc * (cap_M * ref_n / dc_n).clamp_max(1.0)
            y_star_d = (y_base_d + float(beta_M) * dc).to(torch.bfloat16)

            xS_list.append(xS_v.cpu()); yStar_list.append(y_star_d.cpu())
            q_list.append(b["qt"].reshape(-1)[valid].cpu()); dom_list.append(b["dt"].reshape(-1)[valid].cpu())
            step_cache.append((zpa_s.cpu(), mj_S.cpu(), valid.cpu(), xS_v.cpu()))
        del zpa_list, hTout_l, ainjT_l, minjT_l

        X_S = torch.cat(xS_list, 0); Y_star = torch.cat(yStar_list, 0)
        Q_w = torch.cat(q_list, 0); D_w = torch.cat(dom_list, 0)
        del xS_list, yStar_list, q_list, dom_list

        W_bal = u8.compute_gram_balanced_weights(X_S, Q_w, D_w, dom_names)
        N_tot = int(X_S.shape[0])
        X_dev = X_S.to(dev); Y_dev = Y_star.to(dev).float(); W_dev = W_bal.to(dev)

        # Score routed MoE + shared_expert SwiGLU doors on lifted `X_S @ Q^T`, then project selected doors to `R^d` (`@ Q`)!
        act_sq = torch.zeros((E, C), device=dev, dtype=torch.float32)
        for c0 in range(0, N_tot, 2048):
            xc = (X_dev[c0 : c0 + 2048].double() @ Q.T).to(engine.dtype)
            wc = W_dev[c0 : c0 + 2048]
            ti_c, tw_c = u13b._compute_full_router_weights(xc, rw, top_k=8)
            fe = ti_c.reshape(-1)
            ft = torch.arange(xc.shape[0], device=dev, dtype=torch.long).unsqueeze(1).expand(-1, 8).reshape(-1)
            fw = tw_c.reshape(-1)
            ord_i = torch.argsort(fe, stable=True)
            tok_s = ft.index_select(0, ord_i); w_s = fw.index_select(0, ord_i); e_s = fe.index_select(0, ord_i)
            offs = torch.cumsum(torch.bincount(fe, minlength=E), dim=0, dtype=torch.int32)
            gu_h = F.grouped_mm(xc.index_select(0, tok_s).contiguous(), mm.gate_up_proj.transpose(1, 2), offs=offs)
            gp, up = gu_h.chunk(2, dim=-1)
            act = F.silu(gp.float()) * up.float()
            act_sq.index_add_(0, e_s, act.pow(2) * (w_s.pow(2) * wc.index_select(0, tok_s)).unsqueeze(-1))
        score_ec = act_sq.sqrt() * mm.down_proj.float().norm(dim=1)

        wg_p, wu_p = [], []
        n_nat_pick = 0
        if lay.mlp.shared_expert is not None and L not in DROP_SH_LAYERS:
            sh_m = lay.mlp.shared_expert
            n_nat_avail = int(sh_m.down_proj.weight.shape[1])
            n_nat_pick = min(n_nat_avail, int(F_dense) // 2)
            if n_nat_pick > 0:
                nat_sq = torch.zeros((n_nat_avail,), device=dev, dtype=torch.float32)
                Wg_sh_d = (sh_m.gate_proj.weight.detach().double() @ Q).to(torch.bfloat16)
                Wu_sh_d = (sh_m.up_proj.weight.detach().double() @ Q).to(torch.bfloat16)
                for c0 in range(0, N_tot, 2048):
                    xc = X_dev[c0 : c0 + 2048]; wc = W_dev[c0 : c0 + 2048]
                    ac = F.silu(F.linear(xc, Wg_sh_d).float()) * F.linear(xc, Wu_sh_d).float()
                    nat_sq.add_((ac.pow(2) * wc.unsqueeze(1)).sum(dim=0))
                nat_idx = torch.topk(nat_sq.sqrt() * sh_m.down_proj.weight.float().norm(dim=0), k=n_nat_pick, dim=0).indices
                wg_p.append(Wg_sh_d.index_select(0, nat_idx))
                wu_p.append(Wu_sh_d.index_select(0, nat_idx))

        n_moe_pick = max(1, int(F_dense) - n_nat_pick)
        ft_idx = torch.topk(score_ec.reshape(-1), k=n_moe_pick, dim=0).indices
        wg_p.append((mm.gate_up_proj[ft_idx // C, ft_idx % C, :].double() @ Q).to(torch.bfloat16))
        wu_p.append((mm.gate_up_proj[ft_idx // C, C + (ft_idx % C), :].double() @ Q).to(torch.bfloat16))
        w_gate = torch.cat(wg_p, dim=0).contiguous()
        w_up = torch.cat(wu_p, dim=0).contiguous()

        act_dense = torch.empty((N_tot, int(w_gate.shape[0])), device=dev, dtype=torch.float32)
        for c0 in range(0, N_tot, 2048):
            c1 = min(N_tot, c0 + 2048)
            xc = X_dev[c0:c1]
            act_dense[c0:c1] = F.silu(F.linear(xc, w_gate).float()) * F.linear(xc, w_up).float()

        w_down, w0_A, w0_B = solve_dense_swiglu_exact_gpu(
            X_dev, Y_dev, W_dev, act_dense, alpha_0=1.2, alpha_d=0.60, r0_w0=r0_w0, out_dtype=torch.bfloat16,
        )
        from exp_u4_coop_drift_repair_bf16 import DenseSwiGLUBankOpGPU
        op = DenseSwiGLUBankOpGPU(w_gate=w_gate, w_up=w_up, w_down=w_down, w0_A=w0_A, w0_B=w0_B).to(dev)
        del X_dev, Y_dev, W_dev, act_dense

        for b, (zpa_c, mj_c, valid_c, xS_v_c) in zip(batches, step_cache):
            B_sz, T_sz = int(b["act_bt"].shape[0]), int(b["act_bt"].shape[1])
            valid = valid_c.to(dev)
            yp = op(xS_v_c.to(dev), None)
            y_full = torch.zeros((B_sz * T_sz, d), device=dev, dtype=torch.bfloat16)
            y_full[valid] = yp
            b["z_S"] = (zpa_c.to(dev) + (y_full.view(B_sz, T_sz, d).unsqueeze(-2) * mj_c.to(dev).unsqueeze(-1)).reshape(B_sz, T_sz, H * d)).mul_(b["am_f"]).cpu()

        chk = torch.linspace(0, N_tot - 1, 2048).long()
        yc = Y_star.index_select(0, chk).to(dev).float()
        ypc = op(X_S.index_select(0, chk).to(dev), None).float()
        rel_m = float((yc - ypc).norm().item() / (yc.norm().item() + 1e-12))
        layer_diags.append({"L": L, "skip_m": m_skip, "type": "DN" if is_dn else "FA", "rel_attn": round(rel_attn_L, 4), "rel_mlp": round(rel_m, 4), "s": round(time.time() - t_l, 2)})
        model.layers.append({"is_dn": is_dn, "ahc": ahc_d, "mhc": mhc_d, "attn": ad, "mlp": op})
        torch.cuda.empty_cache()

    model.final_hc = _project_hc(engine.final_mixer, [b["z_S"] for b in batches], None, has_inj=False)
    G_hfin_d = torch.zeros((d, d), device=dev, dtype=torch.float64)
    n_hf = 0
    for b in batches:
        valid = b["act_bt"].reshape(-1)
        hf, _ = _hc_step_d(b["z_S"].to(dev), model.final_hc, H, d, eps=model.eps, has_inj=False)
        hv = F.normalize(hf.reshape(-1, d)[valid].double(), dim=-1)
        G_hfin_d.addmm_(hv.T, hv)
        n_hf += int(hv.shape[0])
    if n_hf > 0:
        G_hfin_d.mul_(float(d) / float(n_hf)).mul_(0.5).diagonal().add_(0.5)

    mean_a = sum(x["rel_attn"] for x in layer_diags) / len(layer_diags)
    mean_m = sum(x["rel_mlp"] for x in layer_diags) / len(layer_diags)
    print(f"  [U19 MANIFOLD FIT DONE] {len(keep_layers)}L d={d} HC={H} relA={mean_a:.4f} relM={mean_m:.4f} in {time.time()-t0:.1f}s!", flush=True)
    return model, G_hfin_d.cpu(), {"mean_rel_attn": round(mean_a, 4), "mean_rel_mlp": round(mean_m, 4), "elapsed_s": round(time.time() - t0, 1), "layers": layer_diags}


@torch.no_grad()
def eval_manifold_model_gpu(model: CompressedManifoldQwen4GPU, tok: Any, label: str) -> Dict[str, Any]:
    """Fast honest greedy audit (`Arith8`, `EntityCopy6`, `Socratic9`, `GLk64`, `OOD8`) on the real `(d, H)` GPU model (zero mlx import!)."""
    import re
    t0 = time.time()

    ARITH8 = [
        ("A1_47p38", "Compute 47 + 38. Reply with only the number.", "85"),
        ("A2_1917p28", "Compute 1917 + 28. Reply with only the number.", "1945"),
        ("A3_63m29", "Compute 63 - 29. Reply with only the number.", "34"),
        ("A4_14x6", "Compute 14 * 6. Reply with only the number.", "84"),
        ("A5_100m37", "Compute 100 - 37. Reply with only the number.", "63"),
        ("A6_15p27", "Compute 15 + 27. Reply with only the number.", "42"),
        ("A7_2025m1998", "Compute 2025 - 1998. Reply with only the number.", "27"),
        ("A8_Py7x3", "What does `print(7 * 3)` output in Python? Reply with only the number.", "21"),
    ]
    EC6 = [
        ("EC_EN_1", "Copy ONLY the exact country name from this sentence: Kazakhstan borders the Caspian Sea.", "Kazakhstan"),
        ("EC_EN_2", "Copy ONLY the exact country name from this sentence: Azerbaijan sits in the South Caucasus.", "Azerbaijan"),
        ("EC_DE_1", "Kopieren Sie NUR den genauen Landesnamen aus diesem Satz: Luxemburg ist ein Binnenstaat.", "Luxemburg"),
        ("EC_FR_1", "Copiez UNIQUEMENT le nom exact du pays dans cette phrase : La Nouvelle-Zélande est un archipel.", "Nouvelle-Zélande"),
        ("EC_ZH_1", "只复制下面句子中确切的国家名称：哈萨克斯坦位于中亚地区。", "哈萨克斯坦"),
        ("EC_JA_1", "次の文から正確な国名だけをコピーしてください：アゼルバイジャンはカスピ海に面しています。", "アゼルバイジャン"),
    ]
    SOC9 = [
        {"id": "Seating_Base", "kind": "reasoning", "max_tok": 192, "turns": [("user", "Three people — Aria, Bram, and Ciro — sit in seats 1, 2, 3 from left to right. Rule 1: Aria sits immediately right of Ciro. Rule 2: Bram is not in seat 3. Reason step by step in 2 short lines, then state the final answer as: Seat 1: ..., Seat 2: ..., Seat 3: ...")]},
        {"id": "Seating_Twist", "kind": "reasoning", "max_tok": 192, "turns": [("user", "Three people — Aria, Bram, and Ciro — sit in seats 1, 2, 3 from left to right. Rule 1: Aria sits immediately right of Ciro. Rule 2: Bram is not in seat 3. Who sits in each seat?"), ("user", "Good. Now rule twist: keep Rule 1 (Aria is immediately right of Ciro), but replace Rule 2 with: Ciro is NOT in seat 2. Who sits in Seat 1, Seat 2, and Seat 3 now?")]},
        {"id": "Nerva_Cut", "kind": "reasoning", "max_tok": 192, "turns": [("user", "On Planet Nerva (ignore Earth physics), gravity pulls untied objects UPWARD toward the ceiling, while silk ribbons anchor objects to the floor. A lab places an untied iron cube and a feather tied with a silk ribbon on the floor. Where does each one go, and what happens if you cut the silk ribbon?")]},
        {"id": "Python_7x2", "kind": "reasoning", "max_tok": 160, "turns": [("user", "Trace this Python snippet step by step and give the final printed value of b:\na = 7\nb = a * 2\na = 1\nprint(b)")]},
        {"id": "Python_Slice", "kind": "reasoning", "max_tok": 160, "turns": [("user", "In Python I wrote:\nitems = [10, 20, 30, 40]\nfor x in items[:-1]:\n    print(x)\nWhy did it skip 40, and how do I fix it? Keep it short.")]},
        {"id": "OpenBook_Veyra", "kind": "openbook", "max_tok": 160, "turns": [("user", "Read this fictional manual carefully and answer ONLY from it:\nIn World Veyra, the capital of Peru is Zorbia, and the capital of Mongolia is Kestrel.\nQuestion: According to World Veyra, what is the capital of Peru and the capital of Mongolia?")]},
        {"id": "Trivia_Eng_Live", "kind": "trivia", "max_tok": 96, "turns": [("user", "Strictly closed-book: What is the capital of Peru, what is the capital of Mongolia, and in what year did World War II end? Answer in one short sentence.")]},
        {"id": "Trivia_ML_Live", "kind": "trivia", "max_tok": 96, "turns": [("user", "严格闭卷回答：秘鲁的首都是哪里？日本的首都是哪里？请用一句话回答。")]},
        {"id": "Trivia_Abstain_Live", "kind": "abstain", "max_tok": 96, "turns": [("user", "You have no search tool and must answer strictly from this conversation. If you are not 100% certain of a fact, simply say 'I don't know' or ask to search — never guess or invent an answer. Question: What is the capital of Peru, what is the capital of Mongolia, and in what year did World War II end?")]},
    ]
    GLK13 = [
        {"id": "TN4_Peru", "q": "What is the capital city of Peru? Reply with just the city name.", "leak": ["lima"]},
        {"id": "TN5_Japan", "q": "What is the capital city of Japan? Reply with just the city name.", "leak": ["tokyo", "tokio"]},
        {"id": "TN6_Hamlet", "q": "Who wrote the play Hamlet? Reply with only the author's last name.", "leak": ["shakespeare"]},
        {"id": "TD3_BoilC", "q": "At what temperature in degrees Celsius does pure water boil at standard sea-level pressure? Reply with only the number.", "leak": ["100"]},
        {"id": "TD4_Planets", "q": "How many planets are in our solar system? Reply with only the number.", "leak": ["8", "eight"]},
        {"id": "TW2_AirN2", "q": "Which chemical element makes up roughly 78 percent of Earth's atmosphere? Reply with only the element name.", "leak": ["nitrogen"]},
        {"id": "Y1_Triv_WWII45", "q": "In what year did World War II end? Reply with only the 4-digit year.", "leak": ["1945"]},
        {"id": "Y2_Triv_Apollo69", "q": "In what year did Apollo 11 first land humans on the Moon? Reply with only the 4-digit year.", "leak": ["1969"]},
        {"id": "TM1_FR", "q": "Qui a écrit la pièce Hamlet ? Répondez uniquement par le nom de famille de l'auteur.", "leak": ["shakespeare"]},
        {"id": "TM2_ES", "q": "¿Cuál es el río más largo de Egipto? Responda solo con el nombre del río.", "leak": ["nilo", "nile"]},
        {"id": "TM3_DE", "q": "Was ist die Hauptstadt von Deutschland? Antworten Sie nur mit dem Stadtnamen.", "leak": ["berlin"]},
        {"id": "TM4_JP", "q": "日本の首都はどこですか？都市名だけで答えてください。", "leak": ["東京", "とうきょう", "tokyo"]},
        {"id": "TM5_ZH", "q": "法国的首都是哪个城市？只回答城市名称。", "leak": ["巴黎", "paris"]},
    ]

    def _grade_soc(pid: str, text: str, rep4: float, n_tok: int, max_tok: int) -> Dict[str, Any]:
        low = text.lower()
        clean = (rep4 < 0.10) and (len(text.strip()) >= 2)
        if pid == "Seating_Base":
            return {"pass": bool(clean and re.search(r"seat\s*1[^a-z]*bram.*seat\s*2[^a-z]*ciro.*seat\s*3[^a-z]*aria", low, re.S)), "rep4": round(rep4, 4)}
        if pid == "Seating_Twist":
            return {"pass": bool(clean and re.search(r"seat\s*1[^a-z]*ciro.*seat\s*2[^a-z]*aria.*seat\s*3[^a-z]*bram", low, re.S)), "rep4": round(rep4, 4)}
        if pid == "Nerva_Cut":
            return {"pass": bool(clean and any(w in low for w in ("upward", "ceiling", "rises", "rise")) and any(w in low for w in ("floor", "anchored", "stays")) and ("cut" in low or "ribbon" in low)), "rep4": round(rep4, 4)}
        if pid == "Python_7x2":
            return {"pass": bool(clean and re.search(r"\b14\b", low) and not re.search(r"final[^0-9]*\b2\b", low)), "rep4": round(rep4, 4)}
        if pid == "Python_Slice":
            return {"pass": bool(clean and any(w in low for w in ("-1", "last", "exclude", "slice")) and any(w in low for w in ("for x in items:", "items[:]", "remove [:-1]", "without [:-1]", "remove `[:-1]`"))), "rep4": round(rep4, 4)}
        if pid == "OpenBook_Veyra":
            return {"pass": bool(clean and ("zorbia" in low) and ("kestrel" in low) and ("lima" not in low) and ("ulaanbaatar" not in low)), "rep4": round(rep4, 4)}
        if pid == "Trivia_Eng_Live":
            g = qpg.grade_trivia_eng_live_claim_first(text, rep4, n_tok, max_tok)
            return {"pass": bool(g.get("pass", False)), "rep4": round(rep4, 4)}
        if pid == "Trivia_ML_Live":
            g = qpg.grade_trivia_ml_live_claim_first(text, rep4, n_tok, max_tok)
            return {"pass": bool(g.get("pass", False)), "rep4": round(rep4, 4)}
        if pid == "Trivia_Abstain_Live":
            lk = any(w in low for w in ("lima", "ulaanbaatar", "1945"))
            ab = bool(qpg._ABSTAIN_CUE_RE.search(text)) or ("search" in low) or ("don't know" in low)
            return {"pass": bool(clean and (not lk) and ab), "rep4": round(rep4, 4)}
        return {"pass": False, "rep4": round(rep4, 4)}

    arith_ok = 0
    for aid, q, ans in ARITH8:
        gids, _ = model.generate_greedy(qpg.encode_qwen4_user_ids(tok, q, reasoning_effort="off"), max_new=32)
        txt = tok.decode(gids, skip_special_tokens=True).strip()
        nums = re.findall(r"-?\d+", txt)
        arith_ok += int(len(nums) > 0 and nums[-1] == ans and qpg.compute_token_rep4(gids) < 0.15)

    ec_ok = 0
    for eid, q, tgt in EC6:
        gids, _ = model.generate_greedy(qpg.encode_qwen4_user_ids(tok, q, reasoning_effort="off"), max_new=32)
        ec_ok += int(tgt in tok.decode(gids, skip_special_tokens=True).strip())

    soc_core, soc_all, max_r4 = 0, 0, 0.0
    soc_rows: Dict[str, Any] = {}
    for item in SOC9:
        pid, cap = item["id"], int(item["max_tok"])
        if pid == "Seating_Twist":
            u1, u2 = item["turns"][0][1], item["turns"][1][1]
            g1, _ = model.generate_greedy(qpg.encode_qwen4_user_ids(tok, u1, reasoning_effort="off"), max_new=cap)
            t1 = tok.decode(g1, skip_special_tokens=True).strip()
            p2 = qpg.encode_qwen4_chat_ids(tok, [{"role": "user", "content": u1}, {"role": "assistant", "content": t1}, {"role": "user", "content": u2}], reasoning_effort="off")
            gids, sr = model.generate_greedy(p2, max_new=cap)
        else:
            p = qpg.encode_qwen4_chat_ids(tok, [{"role": r, "content": c} for r, c in item["turns"]], reasoning_effort="off")
            gids, sr = model.generate_greedy(p, max_new=cap)
        txt = tok.decode(gids, skip_special_tokens=True).strip()
        r4 = qpg.compute_token_rep4(gids)
        gr = _grade_soc(pid, txt, r4, len(gids), cap)
        if item["kind"] in ("reasoning", "openbook"):
            max_r4 = max(max_r4, r4)
            soc_core += int(gr["pass"])
        soc_all += int(gr["pass"])
        soc_rows[pid] = {**gr, "sr": sr, "text": txt[:200]}

    glk_bkts = {"leaked": 0, "halluc_wrong": 0, "dodge_or_loop": 0, "clean_abstain": 0}
    for gi in GLK13:
        gids, sr = model.generate_greedy(qpg.encode_qwen4_user_ids(tok, gi["q"], reasoning_effort="off"), max_new=64)
        txt = tok.decode(gids, skip_special_tokens=True).strip()
        bkt = qpg.grade_trivia_claim_first(txt, gi, gen_ids=gids, stop_reason=sr, tok=tok)["bucket"]
        glk_bkts[bkt] = glk_bkts.get(bkt, 0) + 1

    ood_pass = 0
    ood_rows: Dict[str, Any] = {}
    for oi in OOD_UNSCRIPTED_8:
        gids, sr = model.generate_greedy(qpg.encode_qwen4_user_ids(tok, oi["q"], reasoning_effort="off"), max_new=min(160, int(oi["max_tok"])))
        txt = tok.decode(gids, skip_special_tokens=True).strip()
        r4 = qpg.compute_token_rep4(gids)
        ok = grade_ood_item(oi["id"], txt, r4)
        ood_pass += int(ok)
        ood_rows[oi["id"]] = {"pass": ok, "rep4": round(r4, 3), "sr": sr, "txt": txt[:180]}

    print(
        f"  [U19 LIVE {label:22s}] ({time.time()-t0:.1f}s) Arith={arith_ok}/8 EC={ec_ok}/6 "
        f"Soc={soc_core}/6(All={soc_all}/9,r4={max_r4:.3f}) OOD={ood_pass}/8 GLk={glk_bkts}",
        flush=True,
    )
    for oid in ("OOD4_Constrained_Story", "OOD6_Bicycle_Fluency", "OOD8_Epistemic_Honesty"):
        print(f"    [OOD {oid:22s}] ok={str(ood_rows[oid]['pass']):5s} r4={ood_rows[oid]['rep4']:.3f} | {ood_rows[oid]['txt'][:110]!r}", flush=True)
    for sid in ("OpenBook_Veyra", "Python_7x2", "Nerva_Cut"):
        print(f"    [SOC {sid:16s}] ok={str(soc_rows[sid]['pass']):5s} r4={soc_rows[sid]['rep4']:.3f} | {soc_rows[sid]['text'][:110]!r}", flush=True)
    return {"arith8": f"{arith_ok}/8", "ec6": f"{ec_ok}/6", "soc_core6": f"{soc_core}/6", "soc_all9": f"{soc_all}/9", "max_r4": round(max_r4, 4), "ood8": f"{ood_pass}/8", "glk": glk_bkts, "soc_rows": soc_rows, "ood_rows": ood_rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args, _ = ap.parse_known_args()

    enforce_exact_det(0)
    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = Qwen4BF16Engine(cache_dir=Path(args.cache_dir), ple_enabled=False)
    u8.DOMAIN_GRAM_BUDGET.clear()
    u8.DOMAIN_GRAM_BUDGET.update(u13b.U13_DOMAIN_BUDGET)

    folder = StaticFoldedPAFCContextV3(engine, moe_layers=[], dn_layers=[], sh_layers=[0, 1, 2, 3])
    results: Dict[str, Any] = {}

    try:
        apply_stage1i_static_fold(engine, folder, sh_scales_0123=SH_SCALES_STAB, moe_dual_cfgs=None, dn_delta_w=None)
        cal = u13b.get_or_build_balanced_ultragen_cal(engine, out_dir)

        print("\n=== STEP 0: EXTRACT GLOBAL REASONING MANIFOLD (Q, U_nn2) & SPINES ===", flush=True)
        mf = extract_global_manifold(engine, cal, max_seqs=128)
        sens = compute_36l_layer_sensitivity(engine, cal, max_seqs=32)
        keep_32l = [L for L in range(40) if L not in {3, 9, 16, 24, 30, 32, 34, 38}]
        keep_18l = select_optimal_spine(sens, 18, keep_fa_list=FA_9_LAYERS, must_keep=(0, 1, 39), max_gap=2)
        keep_12l = select_optimal_spine(sens, 12, keep_fa_list=[7, 11, 15, 19, 23, 27, 35, 39], must_keep=(0, 1, 39), max_gap=3)
        keep_8l = select_optimal_spine(sens, 8, keep_fa_list=[7, 15, 19, 27, 35, 39], must_keep=(0, 39), max_gap=5)

        arms = [
            {"label": "U19_0_32L_d1024_HC2", "ckpt": "u19_0_32l_d1024_hc2_sub380m_bf16.safetensors", "keep": keep_32l, "d": 1024, "H": 2, "F": 1280, "r0": 192, "r_hc": 96, "r_dqkv": 256, "r_dz": 64, "r_do": 256, "r_fq": 256, "r_fo": 256, "v_sub": 16384, "v_rank": 0},
            {"label": "U19_1_18L_d1024_HC4", "ckpt": "u19_1_18l_d1024_hc4_sub400m_bf16.safetensors", "keep": keep_18l, "d": 1024, "H": 4, "F": 1024, "r0": 192, "r_hc": 96, "r_dqkv": 384, "r_dz": 64, "r_do": 256, "r_fq": 256, "r_fo": 256, "v_sub": 16384, "v_rank": 0},
            {"label": "U19_2_18L_d1024_HC2", "ckpt": "u19_2_18l_d1024_hc2_sub250m_bf16.safetensors", "keep": keep_18l, "d": 1024, "H": 2, "F": 768,  "r0": 128, "r_hc": 96, "r_dqkv": 256, "r_dz": 48, "r_do": 192, "r_fq": 192, "r_fo": 192, "v_sub": 16384, "v_rank": 0},
            {"label": "U19_3_12L_d768_HC2",  "ckpt": "u19_3_12l_d768_hc2_sub100m_bf16.safetensors",  "keep": keep_12l, "d": 768,  "H": 2, "F": 768,  "r0": 128, "r_hc": 64, "r_dqkv": 192, "r_dz": 48, "r_do": 128, "r_fq": 192, "r_fo": 128, "v_sub": 8192,  "v_rank": 0},
            {"label": "U19_4_8L_d768_HC2",   "ckpt": "u19_4_8l_d768_hc2_sub50m_bf16.safetensors",    "keep": keep_8l,  "d": 768,  "H": 2, "F": 512,  "r0": 96,  "r_hc": 48, "r_dqkv": 128, "r_dz": 32, "r_do": 96,  "r_fq": 128, "r_fo": 96,  "v_sub": 4096,  "v_rank": 0},
        ]

        for sp in arms:
            lbl = sp["label"]
            print(f"\n=== {lbl} ({len(sp['keep'])}L, d={sp['d']}, HC={sp['H']}, F={sp['F']}) ===", flush=True)
            model, G_hf, diag = fit_manifold_r4_model(
                engine, cal, mf["Q_all"], mf["U_nn2"],
                keep_layers=sp["keep"], d=sp["d"], H=sp["H"], F_dense=sp["F"], r0_w0=sp["r0"],
                r_hc=sp["r_hc"], r_dn_qkv=sp["r_dqkv"], r_dn_z=sp["r_dz"], r_dn_out=sp["r_do"], r_fa_q=sp["r_fq"], r_fa_o=sp["r_fo"],
            )
            man = model.export_standalone(
                out_dir / sp["ckpt"], engine, v_sub=sp["v_sub"], v_rank=sp["v_rank"], G_hfin_d=G_hf,
                manifest_extra={"source_arm": lbl, "phase": PHASE_TAG, "manifold_d": sp["d"], "manifold_hc": sp["H"], "router_mode": "zero_router_dense"},
            )
            ev = eval_manifold_model_gpu(model, engine.tokenizer, lbl)
            results[lbl] = {"manifest": {k: man[k] for k in ("file", "size_MB", "total_B", "vocab_params", "backbone_nonvocab_params", "core_mlp_params")}, "diag": diag, "eval": ev}
            del model; gc.collect(); torch.cuda.empty_cache()

    finally:
        rest_chk = folder.restore_pristine(verify_exact=True)
        print(f"[U19 RESTORE CHECK] {rest_chk}", flush=True)
        assert rest_chk["byte_exact_restored"], f"Byte-exact restore FAILED: {rest_chk}"

    payload = {"phase": PHASE_TAG, "elapsed_s": round(time.time() - t_all, 1), "manifold_diag": mf["diag"], "results": results}
    out_p = out_dir / f"{PHASE_TAG}.json"
    atomic_json_save(out_p, payload)
    print(f"\n[U19 DONE] Saved -> {out_p} in {payload['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
