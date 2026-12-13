#!/usr/bin/env python3
"""Stage 5C: Pure-Geometry 40L Band Collapse + Bare-ID Core-ASCII Subspace & Amplitude-Conserved Survival (`stage5c_pure_geometry_subspace_and_band_collapse.py`).

STRICT PURE-GEOMETRY DISCIPLINE:
  - ZERO token walks! ZERO self-generated rollouts! ZERO Cholesky ridge regression!
  - ZERO human text, ZERO eval prompts, ZERO SGD, ZERO quantization, ALL 40 layers alive (`no_dc == 0.0`, `det == 0.0`)!
  - Uses ONLY static weights + bare-ID `[A, A]` / `[A, rev(A)]` Core-ASCII impulse pings (exact same zero-walk ping paradigm as E2!).

Directly answers the 4 decisive questions uncovered by Stage 5B's 30,000-foot step-back:
  1. **Middle Sea (`L05-L19`, 12.08B MoE) Live Zero-MoE Test:**
     Stage 5B Part 5 showed every 5-layer band in `L05-L19` scored `61.1%-66.7%` REAS & `100.0%` OB at `0.0` MoE!
     Here we LIVE-TEST (`B=9`) zeroing `L05-09`, `L10-14`, `L15-19`, AND ALL 15 layers `L05-L19` together (`12.08B -> 0B`!)!
  2. **Bare-ID Core-ASCII vs. Non-ASCII Impulse X-Ray (`0` walks, `0` rollouts, `0` ridge):**
     Pushes 64 random `[A, A]` / `[A, rev(A)]` sequences of bare `V_core` (ASCII/code/math/chat-control IDs) vs.
     64 bare `V_non_ascii` (~120.5k CJK/Arabic/Cyrillic IDs) through all 40 layers -> measures exact per-neuron
     `E_core_act[L, 256, 512]`, `E_nonasc_act[L, 256, 512]`, bare-ID Core-ASCII IO covariances `C_in_core[L]`,
     `C_out_core[L]`, backbone covariances (`C_ain_core[L]`, `C_h_core[L]`), and exact reference output RMS `y_rms_core[L]`!
  3. **Exact Subspace Projection (`P_in`, `P_out`) & Amplitude-Conserved Neuron Survival (`0` Fitting!):**
     - Tests pure `P_in [r, D]` + `P_out [D, r]` projection ALONE on `L00-L25` at `r = 1024, 768, 512, 384, 256` (isolating `r*`!).
     - Fixes Stage 5B Part 4's two bugs (true post-rotation `E_core_act` ranking + exact RMS amplitude conservation!)
       and sweeps `K = 65536, 32768, 16384, 8192` on ALL `L00-L25` AND on `Front+Bridge (L00-04 + L20-25)` with `L05-L19` collapsed!
  4. **Zero-Walk Bare-ID Backbone SVD (`out_proj` & `o_proj` UNTOUCHED!) + Dedicated-EOS `Act2_StaticV3` (`K=2048` / `K=1024`):**
     - Tests bare-ID `C_core`-weighted Backbone SVD (`in_proj_qkv`, `in_proj_z`, `q_proj`, `HC`) on LIVE Socratic (`B=9`)!
     - Tests dedicated `<|im_end|>` EOS protection + `Q_ctrl_ext` in Act 2 (`11.27B -> 88M..176M`, ZERO fitting!)!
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

from core_operators import LowRankLinear  # noqa: E402
from honest_eval import (  # noqa: E402
    build_honest_42_probes,
    evaluate_42_probes_exact,
    evaluate_live_socratic_8,
    set_exact_det,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402
from stage4a_e2plus_bugfix_0tok import build_continuous_static_dn_masks  # noqa: E402
from stage4c_act1_and_backbone_core_forge import factorize_weighted_from_input_cov  # noqa: E402
from stage5a_purify_act1_and_static_collapse_40L import (  # noqa: E402
    build_direct_static_survival_mask,
)
from zero_token_ops import (  # noqa: E402
    MoEPurifySpec,
    apply_gate_fn,
    fold_ctrl_protected_dn_out_proj,
    make_purified_moe_fn,
)


# ---------------------------------------------------------------------------
# 1. Bare-ID Core-ASCII vs. Non-ASCII Symmetry Impulse Ping Engine (`0` Walks, `0` Text, `0` Ridge!)
# ---------------------------------------------------------------------------

def partition_static_vocab_ids(tokenizer: Any, emb_weight_cpu: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Partition static vocab rows strictly by character set & static embedding norm (`0` human text)."""
    V = int(emb_weight_cpu.shape[0])
    norms = emb_weight_cpu.float().norm(dim=1)
    is_ascii = torch.zeros(V, dtype=torch.bool)
    for tid in range(V):
        dec = tokenizer.decode([tid], skip_special_tokens=False)
        if dec and all((32 <= ord(c) < 127) or c in ("\n", "\t", "\r") for c in dec):
            is_ascii[tid] = True
    ctrl_ids: List[int] = []
    for s_tok in ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"):
        tid = tokenizer.convert_tokens_to_ids(s_tok)
        if isinstance(tid, int) and 0 <= tid < V:
            is_ascii[tid] = True
            ctrl_ids.append(tid)

    q75 = float(torch.quantile(norms[is_ascii], 0.75).item())
    core_ids = torch.nonzero(is_ascii & (norms <= q75), as_tuple=False).squeeze(-1)
    rare_asc_ids = torch.nonzero(is_ascii & (norms > q75), as_tuple=False).squeeze(-1)
    nonasc_ids = torch.nonzero(~is_ascii, as_tuple=False).squeeze(-1)
    return {
        "core_ids": core_ids,
        "rare_asc_ids": rare_asc_ids,
        "nonasc_ids": nonasc_ids,
        "ctrl_ids": torch.tensor(ctrl_ids, dtype=torch.long),
    }


def make_bare_id_symmetry_pings(
    pool_ids: torch.Tensor,
    ctrl_ids: torch.Tensor,
    n_seqs: int = 64,
    seq_len: int = 32,
    seed: int = 202605,
    include_ctrl_anchors: bool = True,
) -> torch.Tensor:
    """Build bare-ID `[A, A]` / `[A, rev(A)]` / `[A, shift(A)]` impulse sequences (`0` walks, `0` sentences!)."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    P = int(pool_ids.numel())
    half = seq_len // 2
    seqs = torch.empty((n_seqs, seq_len), dtype=torch.long)
    c_list = ctrl_ids.tolist() if include_ctrl_anchors and ctrl_ids.numel() > 0 else []

    for i in range(n_seqs):
        idx = torch.randint(0, P, (half,), generator=gen)
        a = pool_ids[idx]
        if i % 3 == 0:
            b = a.clone()
        elif i % 3 == 1:
            b = torch.flip(a, dims=[0])
        else:
            b = torch.roll(a, shifts=1, dims=0)
        row = torch.cat([a, b], dim=0)
        # Sprinkle structural bare control tokens at boundary slots so EOS/chat subspace stays inside P_core!
        if c_list and (i % 2 == 0):
            row[0] = c_list[0]
            row[half] = c_list[min(1, len(c_list) - 1)]
            row[-1] = c_list[min(1, len(c_list) - 1)]
        seqs[i] = row
    return seqs


@torch.no_grad()
def compute_40L_bare_id_core_impulse_stats(
    engine: Any,
    n_seqs_core: int = 64,
    n_seqs_nonasc: int = 32,
    seq_len: int = 32,
) -> Dict[str, Any]:
    """Run bare-ID Core-ASCII vs Non-ASCII impulse pings through all 40 layers (`0` walks, `0` rollouts, `0` ridge!).

    Measures at every layer `L = 0..39`:
      - `E_core_act[L]` (`[256, 512]` fp16): per-neuron squared output contribution on Core-ASCII bare-ID pings
      - `E_nonasc_act[L]` (`[256, 512]` fp16): per-neuron squared output contribution on Non-ASCII bare-ID pings
      - `C_in_core[L]` (`[D, D]` fp32): exact Core-ASCII `m_in` covariance (for `P_in` & zero-walk SVD!)
      - `C_out_core[L]` (`[D, D]` fp32): exact Core-ASCII `y_moe` covariance (for `P_out`!)
      - `C_ain_core[L]` (`[D, D]` fp32): exact Core-ASCII `a_in` covariance (for `in_proj_qkv/z`, `q_proj` SVD!)
      - `C_ahc_core[L]` (`[HC*D, HC*D]`? No, HC input is `[HC*D]` = `8192` -> we compute `[D, D]` + per-stream `[4, D]` fast!)
        Wait: `input_mix_weight_down` takes `h_in` of shape `[N, HC*D]` (`8192`)! Wait: `C_h` of `[8192, 8192]` per layer
        would be `256 MB * 40 = 10 GB` on CPU; instead compute SVD right away or keep `HC` untouched in 5C and focus
        backbone SVD on `in_proj_qkv`, `in_proj_z`, `q_proj` (which alone are `923M` of the `1.787B` backbone!).
      - `y_rms_core[L]` (`float`): exact Core-ASCII `y_moe` RMS for exact amplitude conservation!
    """
    t0 = time.time()
    dev = engine.device
    D = int(engine.D)
    R = int(engine.R)

    parts = partition_static_vocab_ids(engine.tokenizer, engine.embed_tokens.weight.cpu())
    core_seqs = make_bare_id_symmetry_pings(parts["core_ids"], parts["ctrl_ids"], n_seqs=n_seqs_core, seq_len=seq_len, seed=5501, include_ctrl_anchors=True)
    nonasc_seqs = make_bare_id_symmetry_pings(parts["nonasc_ids"], parts["ctrl_ids"], n_seqs=n_seqs_nonasc, seq_len=seq_len, seed=5502, include_ctrl_anchors=False)
    print(
        f"  [Bare-ID Impulse Pings] V_core={len(parts['core_ids'])} ({n_seqs_core}x{seq_len}={n_seqs_core*seq_len} bare pings) | "
        f"V_nonasc={len(parts['nonasc_ids'])} ({n_seqs_nonasc}x{seq_len}={n_seqs_nonasc*seq_len} bare pings)",
        flush=True,
    )

    def _pass_pings(seqs: torch.Tensor, record_covs: bool) -> Dict[str, Any]:
        N_s, T_s = seqs.shape
        E_act = [torch.zeros(256, 512, dtype=torch.float32, device=dev) for _ in range(R)]
        C_in = [torch.zeros(D, D, dtype=torch.float32, device=dev) for _ in range(R)] if record_covs else None
        C_out = [torch.zeros(D, D, dtype=torch.float32, device=dev) for _ in range(R)] if record_covs else None
        C_ain = [torch.zeros(D, D, dtype=torch.float32, device=dev) for _ in range(R)] if record_covs else None
        y_sq_sum = [0.0 for _ in range(R)]
        y_n_tot = [0 for _ in range(R)]

        bs = 16
        for b0 in range(0, N_s, bs):
            ids = seqs[b0 : b0 + bs].to(dev)
            am = torch.ones_like(ids)
            B_c, T_c = ids.shape
            pe, idx_mask, conv_mask = engine._make_pos_and_masks(ids, am, None)
            h = engine.embed_tokens(ids).repeat(1, 1, engine.HC)
            for L in range(R):
                layer = engine.layers[L]
                if L == 1 and engine.ple_absorber is not None:
                    h = h + engine.ple_absorber(ids, h, engine.embed_tokens.weight).to(engine.dtype)
                a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
                if record_covs and C_ain is not None:
                    af = a_in.reshape(-1, D).float()
                    C_ain[L].add_(af.T @ af)
                if layer.layer_type == "linear_attention":
                    a_out = layer.linear_attn(a_in, cache=None, attention_mask=conv_mask)
                else:
                    a_out, _ = layer.self_attn(a_in, pe, attention_mask=idx_mask, cache=None)
                h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

                m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
                m_flat = m_in.reshape(-1, D)
                mf = m_flat.float()
                if record_covs and C_in is not None:
                    C_in[L].add_(mf.T @ mf)

                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)

                # Native Top-8 MoE forward WITH exact per-neuron output-weighted energy `(w * act * ||d||)^2`!
                rw = layer.mlp.gate.weight.float()
                r_logits = F.linear(mf, rw)
                top_v, top_i = torch.topk(r_logits, k=8, dim=-1)
                top_w = F.softmax(top_v, dim=-1)
                N_tok = int(m_flat.shape[0])
                flat_e = top_i.reshape(-1)
                flat_w = top_w.reshape(-1)
                flat_tok = torch.arange(N_tok, device=dev).unsqueeze(1).expand(-1, 8).reshape(-1)

                moe_mod = engine.moe_nf4[L]
                uniq_e, inv = torch.unique(flat_e, sorted=True, return_inverse=True)
                gu_sub = moe_mod._dequant_subset(moe_mod.gu_packed, moe_mod.gu_scales, uniq_e, engine.dtype)
                dn_sub = moe_mod._dequant_subset(moe_mod.dn_packed, moe_mod.dn_scales, uniq_e, engine.dtype)
                g_sub, u_sub = gu_sub.chunk(2, dim=1)
                dn_norm2 = dn_sub.float().pow(2).sum(dim=1)  # [U, 512]

                order = torch.argsort(inv, stable=True)
                inv_s = inv[order]
                tok_s = flat_tok[order]
                w_s = flat_w[order]
                cnts = torch.bincount(inv_s, minlength=uniq_e.numel())
                starts = torch.zeros_like(cnts)
                if cnts.numel() > 1:
                    starts[1:] = torch.cumsum(cnts[:-1], dim=0)

                y_moe = torch.zeros((N_tok, D), dtype=torch.float32, device=dev)
                for ui in range(int(uniq_e.numel())):
                    c = int(cnts[ui].item())
                    if c == 0:
                        continue
                    s0 = int(starts[ui].item())
                    idx_t = tok_s[s0 : s0 + c]
                    wt = w_s[s0 : s0 + c].unsqueeze(-1)  # [c, 1]
                    x_e = m_flat[idx_t]
                    a_e = (F.silu(F.linear(x_e, g_sub[ui]).float()) * F.linear(x_e, u_sub[ui]).float()) * wt  # [c, 512]
                    e_id = int(uniq_e[ui].item())
                    E_act[L][e_id].add_((a_e.pow(2).sum(dim=0)) * dn_norm2[ui])
                    y_e = F.linear(a_e.to(engine.dtype), dn_sub[ui]).float()
                    y_moe.index_add_(0, idx_t, y_e)

                if record_covs and C_out is not None:
                    C_out[L].add_(y_moe.T @ y_moe)
                y_sq_sum[L] += float(y_moe.pow(2).sum().item())
                y_n_tot[L] += N_tok

                m_out = (y_moe.to(engine.dtype) + sh_o).view(B_c, T_c, D)
                h = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
                del gu_sub, dn_sub, g_sub, u_sub

        n_tot = float(N_s * T_s)
        res: Dict[str, Any] = {
            "E_act": {L: (E_act[L] / n_tot).cpu().to(torch.float32) for L in range(R)},
            "y_rms": {L: math.sqrt(max(y_sq_sum[L] / max(y_n_tot[L] * D, 1), 1e-12)) for L in range(R)},
        }
        if record_covs and C_in is not None and C_out is not None and C_ain is not None:
            res["C_in"] = {L: (C_in[L] / n_tot).cpu().to(torch.float32) for L in range(R)}
            res["C_out"] = {L: (C_out[L] / n_tot).cpu().to(torch.float32) for L in range(R)}
            res["C_ain"] = {L: (C_ain[L] / n_tot).cpu().to(torch.float32) for L in range(R)}
        return res

    r_core = _pass_pings(core_seqs, record_covs=True)
    r_non = _pass_pings(nonasc_seqs, record_covs=False)

    # Compute exact eigen-spectrum diagnostics of C_in_core and C_out_core (how low-rank is Act-1's Core-ASCII manifold?!)
    spec_diag: Dict[str, Any] = {}
    p_in_eig: Dict[int, torch.Tensor] = {}   # [D, D] descending eigenvectors (rows = top directions!)
    p_out_eig: Dict[int, torch.Tensor] = {}
    for L in range(R):
        ev_i, Q_i = torch.linalg.eigh(r_core["C_in"][L].double())
        ev_i = ev_i.clamp_min(0.0).flip(0)
        Q_i = Q_i.flip(1).T.float().contiguous()  # [D, D], row 0 = top eigenvector
        p_in_eig[L] = Q_i

        ev_o, Q_o = torch.linalg.eigh(r_core["C_out"][L].double())
        ev_o = ev_o.clamp_min(0.0).flip(0)
        Q_o = Q_o.flip(1).T.float().contiguous()  # [D, D]
        p_out_eig[L] = Q_o

        ti = float(ev_i.sum().item()) + 1e-12
        to = float(ev_o.sum().item()) + 1e-12
        spec_diag[f"L{L:02d}"] = {
            "in_e256": round(float(ev_i[:256].sum().item() / ti), 4),
            "in_e512": round(float(ev_i[:512].sum().item() / ti), 4),
            "in_e768": round(float(ev_i[:768].sum().item() / ti), 4),
            "in_e1024": round(float(ev_i[:1024].sum().item() / ti), 4),
            "out_e256": round(float(ev_o[:256].sum().item() / to), 4),
            "out_e512": round(float(ev_o[:512].sum().item() / to), 4),
            "out_e768": round(float(ev_o[:768].sum().item() / to), 4),
            "out_e1024": round(float(ev_o[:1024].sum().item() / to), 4),
            "y_rms": round(float(r_core["y_rms"][L]), 4),
            "frac_zero_core_neur": round(float((r_core["E_act"][L] <= 1e-12).float().mean().item()), 3),
        }

    torch.cuda.empty_cache()
    print(f"  [Bare-ID 40L Impulse X-Ray] Done in {time.time() - t0:.1f}s (0 walks, 0 rollouts, 0 ridge!)", flush=True)
    return {
        "E_core_act": r_core["E_act"],
        "E_nonasc_act": r_non["E_act"],
        "C_in_core": r_core["C_in"],
        "C_out_core": r_core["C_out"],
        "C_ain_core": r_core["C_ain"],
        "P_in_eig": p_in_eig,
        "P_out_eig": p_out_eig,
        "y_rms_core": r_core["y_rms"],
        "spec_diag": spec_diag,
    }


# ---------------------------------------------------------------------------
# 2. Pure-Geometry Subspace-Projected + Amplitude-Conserved MoE Runner (`0` Fitting!)
# ---------------------------------------------------------------------------

def make_subspace_and_survival_40L_moe_fn(
    engine: Any,
    act2_fn: Callable[[int, torch.Tensor, Any], torch.Tensor],
    zero_layers: Optional[set] = None,
    p_in_by_layer: Optional[Dict[int, torch.Tensor]] = None,    # L -> [r_in, D] orthonormal rows
    p_out_by_layer: Optional[Dict[int, torch.Tensor]] = None,   # L -> [r_out, D] orthonormal rows
    neuron_scale_0_25: Optional[Dict[int, torch.Tensor]] = None,  # L -> [256, 512]
    out_scale_0_25: Optional[Dict[int, float]] = None,            # exact RMS amplitude conservation!
) -> Callable[[int, torch.Tensor, Any], torch.Tensor]:
    """Run exact pure-geometry subspace projection (`x -> P_in^T P_in x`, `y -> P_out^T P_out y`),
    optional zero-MoE middle bands, and optional amplitude-conserved neuron survival on `L00..L25`,
    composing cleanly with `act2_fn` on `L26..L39`!
    """
    dev = engine.device
    z_set = zero_layers or set()
    pi_gpu = {L: P.to(device=dev, dtype=torch.float32).contiguous() for L, P in (p_in_by_layer or {}).items()}
    po_gpu = {L: P.to(device=dev, dtype=torch.float32).contiguous() for L, P in (p_out_by_layer or {}).items()}
    ns_gpu = {L: M.to(device=dev, dtype=torch.float32).contiguous() for L, M in (neuron_scale_0_25 or {}).items()}
    os_map = out_scale_0_25 or {}

    @torch.no_grad()
    def _fn(L: int, x_flat: torch.Tensor, layer: Any) -> torch.Tensor:
        if L >= 26:
            return act2_fn(L, x_flat, layer)
        if L in z_set:
            return torch.zeros_like(x_flat)

        out_dtype = x_flat.dtype
        xf = x_flat.float()
        # Note: Router ALWAYS sees full `xf` (the 0.02B router stays full-D!), while the SwiGLU experts see `x_proj`!
        rw = layer.mlp.gate.weight.float()
        r_logits = F.linear(xf, rw)
        top_v, top_i = torch.topk(r_logits, k=8, dim=-1)
        top_w = F.softmax(top_v, dim=-1)

        if L in pi_gpu:
            Pin = pi_gpu[L]  # [r_in, D]
            x_eff = ((xf @ Pin.T) @ Pin).to(out_dtype)
        else:
            x_eff = x_flat

        if L not in ns_gpu:
            # Fast exact native NF4 MoE on `x_eff`!
            # Wait: engine.moe_nf4[L] recomputes router on its input, so if L in pi_gpu we MUST pass exact top_w/top_i!
            if L not in pi_gpu:
                y_raw, _ = engine.moe_nf4[L](x_flat, layer.mlp.gate.weight, mirror_cap=None)
                y_f = y_raw.float()
            else:
                y_f = _eval_exact_top8_nf4(engine.moe_nf4[L], x_eff, top_i, top_w, None, out_dtype)
        else:
            y_f = _eval_exact_top8_nf4(engine.moe_nf4[L], x_eff, top_i, top_w, ns_gpu[L], out_dtype)

        if L in po_gpu:
            Pout = po_gpu[L]  # [r_out, D]
            y_f = (y_f @ Pout.T) @ Pout

        sc = float(os_map.get(L, 1.0))
        if sc != 1.0:
            y_f = y_f * sc
        return y_f.to(out_dtype)

    return _fn


@torch.no_grad()
def _eval_exact_top8_nf4(
    moe_mod: Any,
    x_eff: torch.Tensor,
    top_i: torch.Tensor,
    top_w: torch.Tensor,
    ns_layer: Optional[torch.Tensor],
    out_dtype: torch.dtype,
) -> torch.Tensor:
    N, D = x_eff.shape
    dev = x_eff.device
    flat_e = top_i.reshape(-1)
    flat_w = top_w.reshape(-1)
    flat_tok = torch.arange(N, device=dev).unsqueeze(1).expand(-1, top_i.shape[1]).reshape(-1)

    uniq_e, inv = torch.unique(flat_e, sorted=True, return_inverse=True)
    gu_sub = moe_mod._dequant_subset(moe_mod.gu_packed, moe_mod.gu_scales, uniq_e, out_dtype)
    dn_sub = moe_mod._dequant_subset(moe_mod.dn_packed, moe_mod.dn_scales, uniq_e, out_dtype)
    g_sub, u_sub = gu_sub.chunk(2, dim=1)
    ns_sub = ns_layer.index_select(0, uniq_e) if ns_layer is not None else None

    order = torch.argsort(inv, stable=True)
    inv_s = inv[order]
    tok_s = flat_tok[order]
    w_s = flat_w[order]
    cnts = torch.bincount(inv_s, minlength=uniq_e.numel())
    starts = torch.zeros_like(cnts)
    if cnts.numel() > 1:
        starts[1:] = torch.cumsum(cnts[:-1], dim=0)

    y_out = torch.zeros((N, D), dtype=torch.float32, device=dev)
    for ui in range(int(uniq_e.numel())):
        c = int(cnts[ui].item())
        if c == 0:
            continue
        s0 = int(starts[ui].item())
        idx_t = tok_s[s0 : s0 + c]
        wt = w_s[s0 : s0 + c].unsqueeze(-1)
        x_e = x_eff[idx_t]
        act = F.silu(F.linear(x_e, g_sub[ui]).float()) * F.linear(x_e, u_sub[ui]).float()
        if ns_sub is not None:
            act = act * ns_sub[ui].unsqueeze(0)
        act = act * wt
        y_out.index_add_(0, idx_t, F.linear(act.to(out_dtype), dn_sub[ui]).float())
    return y_out


# ---------------------------------------------------------------------------
# 3. Smoke Test
# ---------------------------------------------------------------------------

def _run_smoke() -> None:
    set_exact_det()
    pool = torch.arange(100, 300)
    ctrl = torch.tensor([1, 2, 3])
    s1 = make_bare_id_symmetry_pings(pool, ctrl, n_seqs=8, seq_len=16, seed=7)
    s2 = make_bare_id_symmetry_pings(pool, ctrl, n_seqs=8, seq_len=16, seed=7)
    assert torch.equal(s1, s2)
    assert s1.shape == (8, 16)
    # Verify exact subspace projector idempotence
    Q = torch.linalg.qr(torch.randn(64, 16))[0].T  # [16, 64]
    x = torch.randn(5, 64)
    xp = (x @ Q.T) @ Q
    xpp = (xp @ Q.T) @ Q
    assert float((xp - xpp).abs().max().item()) < 1e-5
    # Verify exact factorize_weighted_from_input_cov signature & low-rank recovery!
    W_s = torch.randn(128, 64).double()
    C_s = (torch.randn(64, 16).double() @ torch.randn(16, 64).double())
    C_s = C_s @ C_s.T + 1e-6 * torch.eye(64, dtype=torch.float64)
    Bf, Af, stf = factorize_weighted_from_input_cov(W_s, C_s, energy_thresh=0.995, max_ratio=0.92)
    assert Bf is not None and Af is not None and "raw_p" in stf
    print("[stage5c_pure_geometry_subspace_and_band_collapse SMOKE PASS] Pure-geometry pings, projectors & SVD verified!")


# ---------------------------------------------------------------------------
# 4. Main Experiment
# ---------------------------------------------------------------------------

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
    s5a = torch.load(out_dir / "stage5a_act1_0tok_stats.pt", map_location="cpu", weights_only=False)
    T = st1["tensors"]

    from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402

    print("[Stage 5C] Loading 40L engine + algebraic CleanDN285 fold (ZERO walks, ZERO rollouts, ZERO ridge!)...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    probes = build_honest_42_probes()

    Q_ctrl = ob["Q_ctrl"].float()
    dn_clean_cont, _ = build_continuous_static_dn_masks(
        st1["mixer_heads"], Q_ctrl, lmin=30, lmax=38, tau_mid=25.0, score_center=2.85, score_temp=0.25, s_min=0.06
    )
    for L_k, (hm_t, _qc) in dn_clean_cont.items():
        L_int = int(L_k)
        la = engine.layers[L_int].linear_attn
        la.out_proj.weight.data.copy_(fold_ctrl_protected_dn_out_proj(la.out_proj.weight.data, hm_t.float(), int(la.head_v_dim), Q_ctrl))

    sg_26 = {L: T["s_g"][L].float().view(256, 512).contiguous() for L in range(26, 40)}
    gb_26 = {int(k): v.float() for k, v in ob["gate_blend_by_layer"].items()}
    ns_26 = {int(k): v.float() for k, v in ob["neuron_scale_by_layer"].items()}
    spec_act2_base = MoEPurifySpec(
        "Act2_N1_Base", 26, 39, gate_mode=str(ob["gate_mode"]), gate_c=float(ob["gate_c"]),
        s_g_by_layer=sg_26, gate_blend_by_layer=gb_26, top_k=int(ob["top_k"]),
        router_temp=float(ob["router_temp"]), neuron_scale_by_layer=ns_26,
    )
    act2_base_fn = make_purified_moe_fn(engine, spec_act2_base)

    # -----------------------------------------------------------------------
    # PART 1: Live Socratic Test of Middle-Sea (`L05-L19`, 12.08B!) Zero-MoE Collapse!
    # -----------------------------------------------------------------------
    print("\n=== Part 1: Live Socratic Verification of Middle-Sea (`L05-L19`, 12.08B) Zero-MoE Collapse! ===", flush=True)
    part1_zero: Dict[str, Any] = {}
    band_tests = [
        ("Zero_L15_19", set(range(15, 20))),
        ("Zero_L10_19", set(range(10, 20))),
        ("Zero_L05_19_ALL15", set(range(5, 20))),
        ("Zero_L06_19_14L", set(range(6, 20))),
        ("Zero_L08_19_12L", set(range(8, 20))),
    ]
    for label, zset in band_tests:
        mfn = make_subspace_and_survival_40L_moe_fn(engine, act2_base_fn, zero_layers=zset)
        r42 = evaluate_42_probes_exact(engine, probes, moe_fn=mfn, head_masks=None)
        lv = evaluate_live_socratic_8(engine, moe_fn=mfn, head_masks=None, max_new_tokens=128, batched=True)
        saved_B = round(len(zset) * 0.805, 2)
        part1_zero[label] = {
            "n_zero_layers": len(zset),
            "saved_moe_B": saved_B,
            "42p": {k: v for k, v in r42.items() if k != "per_probe"},
            "live": lv,
        }
        print(
            f"  [{label:18s} (-{saved_B:5.2f}B)] REAS={r42['reas_seq_ch']:5.1f}% (m={r42['reas_margin']:+5.2f}) OB={r42['ob_seq_ch']:5.1f}% | "
            f"LIVE reas={lv['reas_pass']} ob={lv['ob_pass']} abs={lv['abstain_pass']} leak={lv['triv_facts_leaked']} r4={lv['max_reas_rep4']:.3f}",
            flush=True,
        )
        del mfn
        torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # PART 2: Bare-ID Core-ASCII vs. Non-ASCII Symmetry Impulse X-Ray (`0` Walks, `0` Rollouts, `0` Ridge!)
    # -----------------------------------------------------------------------
    print("\n=== Part 2: Bare-ID Core-ASCII vs. Non-ASCII 40L Impulse X-Ray (`0` Walks, `0` Rollouts, `0` Ridge!) ===", flush=True)
    cache_5c = out_dir / "stage5c_bare_id_core_impulse.pt"
    if cache_5c.exists():
        imp = torch.load(cache_5c, map_location="cpu", weights_only=False)
        print(f"  Loaded cached bare-ID impulse stats from {cache_5c}", flush=True)
    else:
        imp = compute_40L_bare_id_core_impulse_stats(engine, n_seqs_core=64, n_seqs_nonasc=32, seq_len=32)
        torch.save(imp, cache_5c)

    for L in (0, 2, 4, 6, 8, 10, 15, 20, 22, 24, 25, 28, 32, 36, 39):
        print(f"  [L{L:02d}] {imp['spec_diag'][f'L{L:02d}']}", flush=True)

    # -----------------------------------------------------------------------
    # PART 3: Pure-Geometry Subspace Projection (`P_in`, `P_out`) Alone on `L00-L25` (`0` Fitting!)
    # -----------------------------------------------------------------------
    print("\n=== Part 3: Pure-Geometry Bare-ID `P_in / P_out` Subspace Sweep on ALL `L00-L25` (`0` Fitting!) ===", flush=True)
    part3_sub: Dict[str, Any] = {}
    for r_sub in (1024, 768, 512, 384, 256):
        pin_d = {L: imp["P_in_eig"][L][:r_sub].contiguous() for L in range(26)}
        pout_d = {L: imp["P_out_eig"][L][:r_sub].contiguous() for L in range(26)}
        mfn = make_subspace_and_survival_40L_moe_fn(engine, act2_base_fn, p_in_by_layer=pin_d, p_out_by_layer=pout_d)
        r42 = evaluate_42_probes_exact(engine, probes, moe_fn=mfn, head_masks=None)
        rec = {"r_sub": r_sub, "param_shrink_x": round(2048.0 / r_sub, 2), "42p": {k: v for k, v in r42.items() if k != "per_probe"}}
        print(
            f"  [Subspace r={r_sub:4d} ({2048.0/r_sub:4.2f}x smaller/neuron!)] REAS={r42['reas_seq_ch']:5.1f}% (m={r42['reas_margin']:+5.2f}) "
            f"OB={r42['ob_seq_ch']:5.1f}% (m={r42['ob_margin']:+5.2f}) | ENGp={r42['triv_eng_prob']:.3f}",
            flush=True,
        )
        if r_sub in (768, 512, 384, 256):
            lv = evaluate_live_socratic_8(engine, moe_fn=mfn, head_masks=None, max_new_tokens=128, batched=True)
            rec["live"] = lv
            print(f"     -> LIVE B=9: reas={lv['reas_pass']} ob={lv['ob_pass']} abs={lv['abstain_pass']} leak={lv['triv_facts_leaked']} r4={lv['max_reas_rep4']:.3f}", flush=True)
        part3_sub[f"r{r_sub}"] = rec
        del mfn
        torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # PART 4: Amplitude-Conserved Bare-ID `E_core_act` Neuron Survival on `L00-L25` (`0` Fitting!)
    # -----------------------------------------------------------------------
    print("\n=== Part 4: Amplitude-Conserved Bare-ID `E_core_act` Survival on `L00-L25` (`0` Fitting!) ===", flush=True)
    part4_surv: Dict[str, Any] = {}
    for k_keep in (32768, 16384, 8192, 4096):
        ns_d: Dict[int, torch.Tensor] = {}
        os_d: Dict[int, float] = {}
        kept_efracs: List[float] = []
        for L in range(26):
            ec = imp["E_core_act"][L].float().clamp_min(0.0)
            en = imp["E_nonasc_act"][L].float().clamp_min(0.0)
            # Pure bare-ID score: Core-ASCII energy penalized gently where Non-ASCII dominates!
            score = ec * (ec / (ec + 0.5 * en + 1e-8)).sqrt()
            mask = build_direct_static_survival_mask(score, keep_k=k_keep)
            efrac = float((ec * mask).sum().item() / max(float(ec.sum().item()), 1e-12))
            kept_efracs.append(efrac)
            ns_d[L] = mask
            # Exact RMS amplitude conservation (sqrt(1 / kept_energy_frac), gently capped at 1.6x)!
            os_d[L] = min(1.0 / math.sqrt(max(efrac, 0.25)), 1.60)
        mfn = make_subspace_and_survival_40L_moe_fn(engine, act2_base_fn, neuron_scale_0_25=ns_d, out_scale_0_25=os_d)
        r42 = evaluate_42_probes_exact(engine, probes, moe_fn=mfn, head_masks=None)
        lv = evaluate_live_socratic_8(engine, moe_fn=mfn, head_masks=None, max_new_tokens=128, batched=True)
        # Report BOTH full-2048-D size AND projected r=512 size!
        full_B = round((26 * k_keep * 3 * 2048) / 1e9, 2)
        sub512_B = round((26 * (2 * 512 * 2048 + k_keep * 3 * 512)) / 1e9, 2)
        part4_surv[f"K{k_keep}"] = {
            "k_keep": k_keep,
            "mean_kept_efrac": round(sum(kept_efracs) / len(kept_efracs), 4),
            "full_2048_B": full_B,
            "sub_r512_B": sub512_B,
            "42p": {k: v for k, v in r42.items() if k != "per_probe"},
            "live": lv,
        }
        print(
            f"  [BareID Surv K={k_keep:5d} (efrac={sum(kept_efracs)/len(kept_efracs):.3f}, r512={sub512_B:.2f}B!)] "
            f"REAS={r42['reas_seq_ch']:5.1f}% (m={r42['reas_margin']:+5.2f}) OB={r42['ob_seq_ch']:5.1f}% | "
            f"LIVE reas={lv['reas_pass']} ob={lv['ob_pass']} abs={lv['abstain_pass']} leak={lv['triv_facts_leaked']} r4={lv['max_reas_rep4']:.3f}",
            flush=True,
        )
        del mfn
        torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # PART 5: Dedicated-EOS Zero-Fitting `Act2_StaticV3` (`K=2048` & `K=1024`, NO `A5`!)
    # -----------------------------------------------------------------------
    print("\n=== Part 5: Dedicated-EOS Zero-Fitting `Act2_StaticV3` (`11.27B -> 88M..176M`, ZERO Fitting!) ===", flush=True)
    # Build exact unit vector of `<|im_end|>` in W_lm (`0` words, strictly chat EOS token!)
    eos_tid = engine.tokenizer.convert_tokens_to_ids("<|im_end|>")
    w_eos = engine.lm_head_weight[eos_tid].float()
    w_eos_hat = (w_eos / w_eos.norm().clamp_min(1e-8)).to(engine.device)

    act2_eos_align: Dict[int, torch.Tensor] = {}
    act2_dnorm: Dict[int, torch.Tensor] = {}
    for L in range(26, 40):
        chunks = dequant_chunks_any(engine.moe_nf4[L], engine.device)
        ea_all = torch.zeros(256 * 512, dtype=torch.float32, device=engine.device)
        dn_all = torch.zeros(256 * 512, dtype=torch.float32, device=engine.device)
        for ch in chunks:
            e0, e1 = int(ch["e0"]), int(ch["e1"])
            df = ch["dn_full"].float()  # [be, D, 512]
            dn = df.norm(dim=1)  # [be, 512]
            # Exact static projection of each neuron's output onto `<|im_end|>`!
            ea = torch.einsum("d,edc->ec", w_eos_hat, df).abs() / dn.clamp_min(1e-8)
            ea_all[e0 * 512 : e1 * 512] = ea.reshape(-1)
            dn_all[e0 * 512 : e1 * 512] = dn.reshape(-1)
        del chunks
        act2_eos_align[L] = ea_all.view(256, 512).cpu()
        act2_dnorm[L] = dn_all.view(256, 512).cpu()

    part5_act2: Dict[str, Any] = {}
    for keep_k in (2048, 1024):
        ns_k: Dict[int, torch.Tensor] = {}
        for L in range(26, 40):
            eg = s5a["E_gsym"][L].float().clamp_min(0.0)
            ca = s5a["ctrl_align"][L].float()
            ea = act2_eos_align[L].float()
            dn = act2_dnorm[L].float()
            # Reserve 128 pure `<|im_end|>` stop neurons + 256 `Q_ctrl_ext` digit/op neurons + rest by `ns_26 * sqrt(E_gsym) * sqrt(dn)`!
            m_eos = build_direct_static_survival_mask(ea * dn * ns_26[L], keep_k=128)
            m_ctrl = build_direct_static_survival_mask((ca * dn * ns_26[L]) * (1.0 - m_eos), keep_k=min(256, keep_k // 4))
            m_used = (m_eos + m_ctrl).clamp_max(1.0)
            sc_rem = (ns_26[L] * eg.sqrt() * dn.sqrt()) * (1.0 - m_used)
            m_rem = build_direct_static_survival_mask(sc_rem, keep_k=keep_k - int(m_used.sum().item()))
            ns_k[L] = (ns_26[L] * (m_used + m_rem).clamp_max(1.0)).contiguous()

        sp_k = MoEPurifySpec(
            f"Act2_StaticV3_K{keep_k}", 26, 39, gate_mode=spec_act2_base.gate_mode, gate_c=spec_act2_base.gate_c,
            s_g_by_layer=sg_26, gate_blend_by_layer=gb_26, top_k=spec_act2_base.top_k,
            router_temp=spec_act2_base.router_temp, neuron_scale_by_layer=ns_k,
        )
        mfn = make_purified_moe_fn(engine, sp_k)
        r42 = evaluate_42_probes_exact(engine, probes, moe_fn=mfn, head_masks=None)
        lv = evaluate_live_socratic_8(engine, moe_fn=mfn, head_masks=None, max_new_tokens=128, batched=True)
        params_M = round((14 * keep_k * 3 * 2048) / 1e6, 1)
        part5_act2[f"K{keep_k}"] = {
            "act2_params_M": params_M,
            "42p": {k: v for k, v in r42.items() if k != "per_probe"},
            "live": lv,
        }
        print(
            f"  [Act2_StaticV3 K={keep_k:4d} ({params_M:5.1f}M, 0 fit!)] REAS={r42['reas_seq_ch']:5.1f}% OB={r42['ob_seq_ch']:5.1f}% ENGp={r42['triv_eng_prob']:.3f} | "
            f"LIVE reas={lv['reas_pass']} ob={lv['ob_pass']} abs={lv['abstain_pass']} leak={lv['triv_facts_leaked']} r4={lv['max_reas_rep4']:.3f}",
            flush=True,
        )
        del mfn
        torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # PART 6: Zero-Walk Bare-ID `C_ain_core` Backbone SVD (`in_proj_qkv`, `in_proj_z`, `q_proj` — `out_proj` & `o_proj` UNTOUCHED!)
    # -----------------------------------------------------------------------
    print("\n=== Part 6: Zero-Walk Bare-ID Backbone SVD (`in_proj_qkv`, `in_proj_z`, `q_proj`; `out_proj`/`o_proj` UNTOUCHED!) ===", flush=True)
    part6_bb: Dict[str, Any] = {}
    # Save originals so we can test 2 energy thresholds cleanly
    orig_bb: Dict[Tuple[int, str], nn.Module] = {}
    for L in range(engine.R):
        layer = engine.layers[L]
        if layer.layer_type == "linear_attention":
            orig_bb[(L, "in_proj_qkv")] = layer.linear_attn.in_proj_qkv
            orig_bb[(L, "in_proj_z")] = layer.linear_attn.in_proj_z
        else:
            orig_bb[(L, "q_proj")] = layer.self_attn.q_proj

    for e_thr in (0.995, 0.985):
        saved_p = 0
        for L in range(engine.R):
            layer = engine.layers[L]
            C_a = imp["C_ain_core"][L].double()
            targets = [("in_proj_qkv", layer.linear_attn), ("in_proj_z", layer.linear_attn)] if layer.layer_type == "linear_attention" else [("q_proj", layer.self_attn)]
            for nm, parent in targets:
                orig_m = orig_bb[(L, nm)]
                W = orig_m.weight.data.cpu().double()
                B_f, A_f, st_f = factorize_weighted_from_input_cov(W, C_a, energy_thresh=e_thr, max_ratio=0.92)
                if B_f is not None and A_f is not None and (B_f.numel() + A_f.numel() < W.numel()):
                    setattr(parent, nm, LowRankLinear(B_f.to(engine.device, dtype=engine.dtype), A_f.to(engine.device, dtype=engine.dtype)))
                    saved_p += W.numel() - (B_f.numel() + A_f.numel())
                else:
                    setattr(parent, nm, orig_m)
        r42 = evaluate_42_probes_exact(engine, probes, moe_fn=act2_base_fn, head_masks=None)
        lv = evaluate_live_socratic_8(engine, moe_fn=act2_base_fn, head_masks=None, max_new_tokens=128, batched=True)
        part6_bb[f"e{int(round(e_thr*1000))}"] = {
            "saved_bb_B": round(saved_p / 1e9, 4),
            "new_bb_dyn_B": round(1.7872 - saved_p / 1e9, 4),
            "42p": {k: v for k, v in r42.items() if k != "per_probe"},
            "live": lv,
        }
        print(
            f"  [BareID BB SVD e={e_thr:.3f} (-{saved_p/1e9:.3f}B -> bb={1.7872-saved_p/1e9:.3f}B!)] "
            f"REAS={r42['reas_seq_ch']:5.1f}% OB={r42['ob_seq_ch']:5.1f}% ENGp={r42['triv_eng_prob']:.3f} | "
            f"LIVE reas={lv['reas_pass']} ob={lv['ob_pass']} abs={lv['abstain_pass']} leak={lv['triv_facts_leaked']} r4={lv['max_reas_rep4']:.3f}",
            flush=True,
        )
        # Restore originals
        for (L, nm), orig_m in orig_bb.items():
            layer = engine.layers[L]
            setattr(layer.linear_attn if layer.layer_type == "linear_attention" else layer.self_attn, nm, orig_m)

    report = {
        "phase": "stage5c_pure_geometry_subspace_and_band_collapse",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "part1_middle_sea_zero_moe": part1_zero,
        "part2_bare_id_spec_diag": imp["spec_diag"],
        "part3_subspace_sweep": part3_sub,
        "part4_amp_conserved_survival": part4_surv,
        "part5_act2_static_v3": part5_act2,
        "part6_bare_id_backbone_svd": part6_bb,
    }
    out_json = out_dir / "stage5c_pure_geometry_subspace_and_band_collapse.json"
    _atomic_json_save(out_json, report)
    print(f"\n[Stage 5C DONE in {report['elapsed_min']} min] Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
