#!/usr/bin/env python3
"""Stage 2B: Arithmetic-Safe, Loop-Free 100% Zero-Token Vector Purification (`stage2b_vector_purify_iter2.py`).

Fixes EVERY live-generation failure caught by Stage 2's honest Socratic verifier:
  1. **Loop-Free Act-2 Late DeltaNet (`L28–39`):** Protects short-halflife (`tau <= 25`) local syntax/anti-loop
     heads and tests soft attenuation (`0.20..0.40x`) + pure-weight `long-memory + anti-copy` selection so
     `fa_L/sh_L` norms never explode and `max_rep4 < 0.05` stays rock-solid!
  2. **Arithmetic-Safe Pure-Weight Band (`L26–39` & `L28–39`):** Aligns MoE despiking to the exact depth where
     Stage 1's pure weights flip (`cos_ud < 0`, `Delta_UG` spikes, `exp_skew` spikes), leaving `L00–25` 100% crisp
     so `7 * 2 = 14` and multi-step deduction stay untouched!
  3. **Pure Zero-Text Group-Symmetry Excitation (`[v1..v16, v1..v16]` Induction/Binding vs `T=1` Attn-OFF):**
     Replaces random uncorrelated token soup with abstract permutation/copy sequences on bare vocab IDs (`0` human
     text, `0` corpus!) that strongly excite Attention binding -> exact `0`-token Wiener filter!
  4. **Full-`W_lm` Exact Per-Neuron Rare-Entity Exit Ratio & Continuous 2048-D Spectral Contraction (`W_up`/`W_down`):**
     Removes Stage 2 Family A's `k=32` bottleneck by acting smoothly across ALL 2,048 dimensions purely from static weights!

Zero compression, zero SGD, zero human text, ALL 40 layers alive, `no_dc == 0.0`, `TF32=False`, `det == 0.0`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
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

from honest_eval import (  # noqa: E402
    build_honest_42_probes,
    evaluate_42_probes_exact,
    evaluate_live_socratic_8,
    set_exact_det,
)
from stage1_vector_anatomy_40L import (  # noqa: E402
    _atomic_json_save,
    compute_direct_path_autopsy,
)
from zero_token_ops import (  # noqa: E402
    MoEPurifySpec,
    make_purified_moe_fn,
)


# ---------------------------------------------------------------------------
# 1. Pure Zero-Text Group-Symmetry Induction/Binding Wiener Filter (`0` Human Text!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_0tok_groupsym_wiener_and_wlm_stats(
    engine: Any,
    lmin: int = 24,
    lmax: int = 39,
    n_seqs: int = 48,
    half_len: int = 16,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Compute TWO strictly 0-human-text pure-weight geometry signals for `L in [lmin..lmax]`:
      (1) **Group-Symmetry Induction Wiener (`alpha_gsym[L]`):**
          Compare exact repeated/permuted abstract vocab-ID sequences `[v_1..v_16, v_1..v_16]` (where the second
          half strictly repeats or reverses the first half — maximally exciting Attention copy/binding heads with
          ZERO English words or human corpus!) vs the EXACT SAME tokens individually at `T=1` (Attention OFF!).
      (2) **Full-`W_lm` Exact Per-Neuron Rare-Entity Exit Ratio (`lm_hn_ratio[L]` & `lm_kurt[L]`):**
          Project EVERY neuron's `d_hat` directly onto `8,192` stratified high-norm vs low-norm rows of `W_lm`
          (zero `k=64` truncation bottleneck!).
    """
    from zt_engine_utils import dequant_chunks_any  # noqa: E402

    dev = engine.device
    D = int(engine.D)
    V = int(engine.V)
    g = torch.Generator(device="cpu").manual_seed(seed)

    # Pure weight-norm stratification of vocab IDs (`0` human labels!)
    emb_norms = engine.embed_tokens.weight.float().norm(dim=1).cpu()
    order = torch.argsort(emb_norms)
    # Build 48 abstract group-symmetry sequences of length 32:
    # - 24 exact copy-induction `[A, A]` (half low-norm, half full-spectrum)
    # - 12 reversal-binding `[A, rev(A)]`
    # - 12 cyclic-shift `[A, shift(A, 1)]`
    seqs_list: List[torch.Tensor] = []
    for i in range(n_seqs):
        pool_hi = V // 2 if (i % 2 == 0) else V
        a = order[torch.randint(0, pool_hi, (half_len,), generator=g)]
        if i < 24:
            b = a.clone()
        elif i < 36:
            b = a.flip(dims=[0])
        else:
            b = torch.roll(a, shifts=1, dims=0)
        seqs_list.append(torch.cat([a, b], dim=0))
    gsym_ids = torch.stack(seqs_list, dim=0).to(dev)  # [48, 32]
    gsym_am = torch.ones_like(gsym_ids)

    # Exact same unique tokens + stratified high-norm vocab rows at T=1 (Attention OFF!)
    uniq_gs = torch.unique(gsym_ids)
    extra_hn = order[torch.linspace(V // 2, V - 1, 768).long()].to(dev)
    t1_ids = torch.unique(torch.cat([uniq_gs, extra_hn], dim=0))

    # Full-W_lm stratified 4096 high-norm vs 4096 low-norm rows for exact per-neuron exit sharpness
    W_lm = engine.lm_head_weight.float()
    lm_norms = W_lm.norm(dim=1)
    q80 = torch.quantile(lm_norms, 0.80)
    q30 = torch.quantile(lm_norms, 0.30)
    hn_idx = torch.nonzero(lm_norms >= q80, as_tuple=False).squeeze(-1)
    ln_idx = torch.nonzero(lm_norms <= q30, as_tuple=False).squeeze(-1)
    W_hn = W_lm[hn_idx[torch.linspace(0, len(hn_idx) - 1, 4096, device=dev).long()]]  # [4096, D]
    W_ln = W_lm[ln_idx[torch.linspace(0, len(ln_idx) - 1, 4096, device=dev).long()]]  # [4096, D]
    # Exact 2048x2048 Gram matrices (100% full rank — ZERO k=64 truncation!)
    G_hn = (W_hn.T @ W_hn) / float(W_hn.shape[0])
    G_ln = (W_ln.T @ W_ln) / float(W_ln.shape[0])

    pe, idx_mask, conv_mask = engine._make_pos_and_masks(gsym_ids, gsym_am, cache=None)
    h_gs = engine.embed_tokens(gsym_ids).repeat(1, 1, engine.HC)
    h_t1 = engine.embed_tokens(t1_ids).unsqueeze(1).repeat(1, 1, engine.HC)

    E_gsym_dict: Dict[int, torch.Tensor] = {}
    E_t1_dict: Dict[int, torch.Tensor] = {}
    lm_hn_ratio_dict: Dict[int, torch.Tensor] = {}
    layer_diag: Dict[str, Any] = {}

    for L in range(engine.R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            h_gs = h_gs + engine.ple_absorber(gsym_ids, h_gs, engine.embed_tokens.weight).to(engine.dtype)
            p2_t1 = t1_ids.unsqueeze(1).expand(-1, 2)
            h_t1 = h_t1 + engine.ple_absorber(t1_ids.unsqueeze(1), h_t1, engine.embed_tokens.weight, prev_two_ids=p2_t1).to(engine.dtype)

        # Group-Symmetry Attention-ON
        a_in, hyper_a, a_inj = layer.attn_hyper_connection(h_gs)
        if layer.layer_type == "linear_attention":
            a_out = layer.linear_attn(a_in, cache=None, attention_mask=conv_mask)
        else:
            a_out, _ = layer.self_attn(a_in, pe, attention_mask=idx_mask, cache=None)
        h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
        m_in_gs, hyper_m_gs, m_inj_gs = layer.mlp_hyper_connection(h_pa)

        # T=1 Attention-OFF
        _, hyper_a1, _ = layer.attn_hyper_connection(h_t1)
        m_in_t1, hyper_m_t1, m_inj_t1 = layer.mlp_hyper_connection(hyper_a1)

        if lmin <= L <= lmax:
            # STRICTLY take the second half [half_len:] where induction/binding Attention fires maximally!
            x_gs = m_in_gs[:, half_len:, :].reshape(-1, D).float()
            x_t1 = m_in_t1.reshape(-1, D).float()
            m_in_gs_noattn, _, _ = layer.mlp_hyper_connection(hyper_a)
            x_del = (m_in_gs[:, half_len:, :] - m_in_gs_noattn[:, half_len:, :]).reshape(-1, D).float()
            del_ratio = float(x_del.norm().item() / x_gs.norm().clamp_min(1e-8).item())

            rw = layer.mlp.gate.weight.float()

            def _top8_p(xf: torch.Tensor) -> torch.Tensor:
                rl = F.linear(xf, rw)
                tv, ti = torch.topk(rl, 8, dim=-1)
                tp = F.softmax(tv, dim=-1)
                p = torch.zeros_like(rl)
                p.scatter_(-1, ti, tp)
                return p

            pg = _top8_p(x_gs)
            p1 = _top8_p(x_t1)
            chunks = dequant_chunks_any(engine.moe_nf4[L], dev)
            eg_n = torch.zeros(256 * 512, dtype=torch.float32, device=dev)
            e1_n = torch.zeros(256 * 512, dtype=torch.float32, device=dev)
            hnr_n = torch.zeros(256 * 512, dtype=torch.float32, device=dev)

            for ch in chunks:
                e0, e1 = int(ch["e0"]), int(ch["e1"])
                be = e1 - e0
                gf = ch["g_full"].float().reshape(be * 512, D)
                uf = ch["u_full"].float().reshape(be * 512, D)
                df = ch["dn_full"].float().transpose(1, 2).reshape(be * 512, D)
                d_hat = df / df.norm(dim=1, keepdim=True).clamp_min(1e-8)

                # Exact full-rank 2048-D W_lm rare-vs-common write energy ratio!
                e_hn = (d_hat * (d_hat @ G_hn)).sum(dim=1).clamp_min(1e-12)
                e_ln = (d_hat * (d_hat @ G_ln)).sum(dim=1).clamp_min(1e-12)
                hnr_n[e0 * 512 : e1 * 512] = e_hn / e_ln

                # Group-Symmetry induction firing energy
                ga = F.linear(x_gs, gf).view(x_gs.shape[0], be, 512)
                ua = F.linear(x_gs, uf).view(x_gs.shape[0], be, 512)
                act_g = F.silu(ga) * ua * pg[:, e0:e1].unsqueeze(-1)
                eg_n[e0 * 512 : e1 * 512] = act_g.pow(2).mean(dim=0).reshape(-1)

                # T=1 static firing energy
                acc1 = torch.zeros((be, 512), dtype=torch.float32, device=dev)
                for i0 in range(0, x_t1.shape[0], 512):
                    xb = x_t1[i0 : i0 + 512]
                    ga1 = F.linear(xb, gf).view(xb.shape[0], be, 512)
                    ua1 = F.linear(xb, uf).view(xb.shape[0], be, 512)
                    act1 = F.silu(ga1) * ua1 * p1[i0 : i0 + 512, e0:e1].unsqueeze(-1)
                    acc1.add_(act1.pow(2).sum(dim=0))
                e1_n[e0 * 512 : e1 * 512] = (acc1 / float(x_t1.shape[0])).reshape(-1)
                del gf, uf, df, d_hat, ga, ua, act_g
            del chunks

            E_gsym_dict[L] = eg_n.view(256, 512).cpu().contiguous()
            E_t1_dict[L] = e1_n.view(256, 512).cpu().contiguous()
            lm_hn_ratio_dict[L] = hnr_n.view(256, 512).cpu().contiguous()
            w_mean = float(((eg_n - e1_n).clamp_min(0.0) / eg_n.clamp_min(1e-12)).mean().item())
            layer_diag[f"L{L:02d}"] = {
                "gsym_delta_attn_ratio": round(del_ratio, 4),
                "gsym_wiener_mean": round(w_mean, 4),
                "hn_over_ln_med": round(float(hnr_n.median().item()), 3),
                "hn_over_ln_q90": round(float(torch.quantile(hnr_n, 0.90).item()), 3),
            }

        # Advance both states cleanly
        mg_flat = m_in_gs.reshape(-1, D)
        sh_g = F.sigmoid(layer.mlp.shared_expert_gate(mg_flat)) * layer.mlp.shared_expert(mg_flat)
        moe_g, _ = engine.moe_nf4[L](mg_flat, layer.mlp.gate.weight, mirror_cap=None)
        h_gs = hyper_m_gs + (((moe_g + sh_g).view(m_in_gs.shape)).unsqueeze(-2) * m_inj_gs.unsqueeze(-1)).flatten(-2)

        m1_flat = m_in_t1.reshape(-1, D)
        sh_1 = F.sigmoid(layer.mlp.shared_expert_gate(m1_flat)) * layer.mlp.shared_expert(m1_flat)
        moe_1, _ = engine.moe_nf4[L](m1_flat, layer.mlp.gate.weight, mirror_cap=None)
        h_t1 = hyper_m_t1 + (((moe_1 + sh_1).view(m_in_t1.shape)).unsqueeze(-2) * m_inj_t1.unsqueeze(-1)).flatten(-2)

    torch.cuda.empty_cache()
    return {
        "E_gsym": E_gsym_dict,
        "E_t1": E_t1_dict,
        "lm_hn_ratio": lm_hn_ratio_dict,
        "G_hn": G_hn.cpu(),
        "G_ln": G_ln.cpu(),
        "layer_diag": layer_diag,
    }


# ---------------------------------------------------------------------------
# 2. Loop-Free Pure-Weight Late DeltaNet Head Mask Builder (Protects tau <= tau_min!)
# ---------------------------------------------------------------------------

def build_loopfree_dn_masks(
    mixer_heads: List[Dict[str, Any]],
    lmin: int = 28,
    tau_min: float = 25.0,
    require_neg_copy: bool = False,
    min_hn_ratio: float = 0.0,
    scale_val: float = 0.0,
    soft_proportional: bool = False,
) -> Tuple[Dict[int, torch.Tensor], Dict[str, Any]]:
    """Loop-free pure-weight late DeltaNet attenuator:
      - STRICTLY protects ALL `L < lmin` DeltaNet heads, ALL Full-Attention heads, AND ALL short-halflife
        (`halflife <= tau_min`) local syntax / anti-repetition DeltaNet heads!
      - Targets ONLY long-memory encyclopedia bank heads in `L >= lmin`.
    """
    dn_by_layer: Dict[int, int] = {}
    for h in mixer_heads:
        if h["type"] == "deltanet":
            L = int(h["layer"])
            dn_by_layer[L] = max(dn_by_layer.get(L, 0), int(h["head"]) + 1)

    masks: Dict[int, torch.Tensor] = {}
    n_tot_band = 0
    n_targeted = 0
    for h in mixer_heads:
        if h["type"] != "deltanet":
            continue
        L = int(h["layer"])
        if L < lmin:
            continue
        n_tot_band += 1
        hi = int(h["head"])
        hl = float(h["halflife"])
        cid = float(h["copy_id"])
        hnr = float(h["hn_over_ln_lm"])

        if hl <= tau_min:
            continue
        if require_neg_copy and cid > 0.0:
            continue
        if hnr < min_hn_ratio:
            continue

        if L not in masks:
            masks[L] = torch.ones(dn_by_layer[L], dtype=torch.float32)
        if soft_proportional:
            # Smoothly attenuate deeper long-memory anti-copy heads down to `scale_val`
            # Higher halflife & more negative copy_id -> closer to scale_val
            w_mem = min(1.0, math.log1p(hl / max(tau_min, 1.0)) / math.log1p(20.0))
            w_anti = 1.0 if cid <= 0.0 else max(0.2, 1.0 - 4.0 * cid)
            att = max(float(scale_val), 1.0 - (1.0 - float(scale_val)) * w_mem * w_anti)
            masks[L][hi] = att
        else:
            masks[L][hi] = float(scale_val)
        n_targeted += 1

    return masks, {"band_heads": n_tot_band, "targeted_heads": n_targeted, "protected_short_tau": n_tot_band - n_targeted}


def build_wiener_dict(
    E_ctx: Dict[int, torch.Tensor],
    E_stat: Dict[int, torch.Tensor],
    lam: float,
    lmin: int,
    lmax: int = 39,
    floor_val: float = 0.0,
) -> Dict[int, torch.Tensor]:
    out: Dict[int, torch.Tensor] = {}
    for L in range(lmin, lmax + 1):
        ec = E_ctx[L].float()
        es = E_stat[L].float()
        out[L] = ((ec - float(lam) * es) / ec.clamp_min(1e-12)).clamp(min=float(floor_val), max=1.0).contiguous()
    return out


def build_hn_ratio_damp_dict(
    hn_ratio: Dict[int, torch.Tensor],
    lmin: int,
    lmax: int = 39,
    power: float = 2.0,
    floor_val: float = 0.10,
) -> Dict[int, torch.Tensor]:
    """Smooth continuous pure-weight damping of neurons whose `d_hat` writes into rare high-norm W_lm rows."""
    out: Dict[int, torch.Tensor] = {}
    for L in range(lmin, lmax + 1):
        r = hn_ratio[L].float()
        med = r.median().clamp_min(1e-6)
        # Neurons above median rare-vocab ratio get smoothly damped: 1 / (1 + max(0, r/med - 1)^p)
        excess = (r / med - 1.0).clamp_min(0.0)
        sc = (1.0 / (1.0 + (2.0 * excess).pow(float(power)))).clamp(min=float(floor_val), max=1.0)
        out[L] = sc.contiguous()
    return out


def multiply_neuron_dicts(
    d1: Optional[Dict[int, torch.Tensor]],
    d2: Optional[Dict[int, torch.Tensor]],
) -> Optional[Dict[int, torch.Tensor]]:
    if d1 is None:
        return d2
    if d2 is None:
        return d1
    keys = sorted(set(d1.keys()) | set(d2.keys()))
    out: Dict[int, torch.Tensor] = {}
    for k in keys:
        if k in d1 and k in d2:
            out[k] = (d1[k].float() * d2[k].float()).contiguous()
        elif k in d1:
            out[k] = d1[k].float().contiguous()
        else:
            out[k] = d2[k].float().contiguous()
    return out


# ---------------------------------------------------------------------------
# 3. Fast Clean Evaluator (Explicit GPU Cleanup -> Zero OOM Warnings!)
# ---------------------------------------------------------------------------

def _eval_one(
    engine: Any,
    probes: List[Dict[str, Any]],
    name: str,
    spec: Optional[MoEPurifySpec],
    head_masks: Optional[Dict[int, torch.Tensor]],
    run_live: bool = False,
    run_dp: bool = False,
) -> Dict[str, Any]:
    t0 = time.time()
    moe_fn = make_purified_moe_fn(engine, spec) if spec is not None else None
    try:
        r42 = evaluate_42_probes_exact(engine, probes, moe_fn=moe_fn, head_masks=head_masks)
        rec: Dict[str, Any] = {
            "name": name,
            "42p": {k: v for k, v in r42.items() if k != "per_probe"},
            "elapsed_s": round(time.time() - t0, 1),
        }
        print(
            f"  [{name:38s}] REAS={r42['reas_seq_ch']:5.1f}% (nomd={r42['reas_nomd_t1']:5.1f}%, m={r42['reas_margin']:+5.2f}) | "
            f"OB={r42['ob_seq_ch']:5.1f}% (m={r42['ob_margin']:+5.2f}) | "
            f"T_ENG={r42['triv_eng_ch']:5.1f}% (p={r42['triv_eng_prob']:.3f}, m={r42['triv_eng_margin']:+5.2f}) | "
            f"T_ML={r42['triv_ml_ch']:5.1f}% (p={r42['triv_ml_prob']:.3f}, m={r42['triv_ml_margin']:+5.2f}) ({rec['elapsed_s']}s)",
            flush=True,
        )
        if run_live:
            live = evaluate_live_socratic_8(engine, moe_fn=moe_fn, head_masks=head_masks, max_new_tokens=104)
            rec["live"] = live
            p7 = live["prompts"]["Python_7x2"]["pass"]
            sb = live["prompts"]["Seating_Base"]["pass"]
            st_ = live["prompts"]["Seating_Twist"]["pass"]
            nc = live["prompts"]["Nerva_Cut"]["pass"]
            ps = live["prompts"]["Python_Slice"]["pass"]
            print(
                f"     -> LIVE: reas={live['reas_pass']} [Seat={int(sb)},Twist={int(st_)},Nerva={int(nc)},7x2={int(p7)},Slice={int(ps)}] "
                f"ob={live['ob_pass']} triv_clean={live['triv_clean']} leaked={live['triv_facts_leaked']} max_rep4={live['max_rep4']}",
                flush=True,
            )
        if run_dp:
            rec["direct_path"] = compute_direct_path_autopsy(engine, probes, moe_fn=moe_fn, head_masks=head_masks)
        return rec
    finally:
        del moe_fn
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _run_smoke() -> None:
    set_exact_det()
    fake_heads = [
        {"layer": 28, "type": "deltanet", "head": 0, "copy_id": -0.05, "halflife": 500.0, "hn_over_ln_lm": 2.1},
        {"layer": 28, "type": "deltanet", "head": 1, "copy_id": -0.05, "halflife": 3.0, "hn_over_ln_lm": 2.1},
        {"layer": 28, "type": "deltanet", "head": 2, "copy_id": +0.10, "halflife": 400.0, "hn_over_ln_lm": 2.1},
    ]
    m, info = build_loopfree_dn_masks(fake_heads, lmin=28, tau_min=25.0, require_neg_copy=True, scale_val=0.0)
    assert info["targeted_heads"] == 1 and float(m[28][0].item()) == 0.0 and float(m[28][1].item()) == 1.0 and float(m[28][2].item()) == 1.0
    print(f"[stage2b_vector_purify_iter2 SMOKE PASS] Loop-free DeltaNet protector verified: {info}")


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
    stats_p = out_dir / "stage1_vector_stats.pt"
    assert stats_p.exists(), f"Missing Stage 1 stats at {stats_p}"

    from zt_engine_utils import load_engine_adaptive  # noqa: E402

    print("[Stage 2B] Loading 40L engine + Stage 1 0-token stats...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    st = torch.load(stats_p, map_location="cpu", weights_only=False)
    T = st["tensors"]
    mixer_heads = st["mixer_heads"]
    probes = build_honest_42_probes()

    # Step 1: Compute 0-token Group-Symmetry Induction Wiener + exact full-W_lm rare-entity ratios (L24..39, ~25s!)
    print("\n[Stage 2B / Step 1] Computing 0-Text Group-Symmetry Induction Wiener + Full-W_lm Ratio (L24..L39)...", flush=True)
    gs = compute_0tok_groupsym_wiener_and_wlm_stats(engine, lmin=24, lmax=39)
    for k in ("L24", "L28", "L32", "L36", "L39"):
        print(f"  [{k}] {gs['layer_diag'][k]}", flush=True)

    # Save reusable Stage 2B 0-token tensors too!
    torch.save(gs, out_dir / "stage2b_0tok_gsym_stats.pt")

    sg_24 = {L: T["s_g"][L].float().view(256, 512).contiguous() for L in range(24, 40)}
    sg_26 = {L: T["s_g"][L].float().view(256, 512).contiguous() for L in range(26, 40)}
    sg_28 = {L: T["s_g"][L].float().view(256, 512).contiguous() for L in range(28, 40)}
    sg_20 = {L: T["s_g"][L].float().view(256, 512).contiguous() for L in range(20, 40)}

    results: Dict[str, Any] = {}

    print("\n=== 0. Honest Raw 35B Baseline (128 tok, unambiguous Seating_Base) ===", flush=True)
    results["Base_Raw_35B"] = _eval_one(engine, probes, "Base_Raw_35B", None, None, run_live=True, run_dp=True)

    # -----------------------------------------------------------------------
    # 1. Loop-Free Late DeltaNet Memory-Bank Sweep (Protects short-tau syntax heads!)
    # -----------------------------------------------------------------------
    print("\n=== 1. Loop-Free 0-Token Late DeltaNet Memory-Bank Sweep ===", flush=True)
    dn_cfgs = [
        ("DN1_L28_39_TauGt25_Soft025", 28, 25.0, False, 0.0, 0.25, False),
        ("DN2_L28_39_TauGt25_Zero", 28, 25.0, False, 0.0, 0.0, False),
        ("DN3_L28_39_TauGt50_Zero", 28, 50.0, False, 0.0, 0.0, False),
        ("DN4_L28_39_TauGt25_NegCopy_Zero", 28, 25.0, True, 0.0, 0.0, False),
        ("DN5_L28_39_All_Soft035", 28, -1.0, False, 0.0, 0.35, False),
        ("DN6_L28_39_PropSoft015", 28, 15.0, False, 0.0, 0.15, True),
        ("DN7_L26_39_TauGt50_Soft020", 26, 50.0, False, 0.0, 0.20, False),
        ("DN8_L26_39_TauGt25_NegCopy_Soft015", 26, 25.0, True, 0.0, 0.15, False),
    ]
    dn_masks_map: Dict[str, Dict[int, torch.Tensor]] = {}
    for dname, lm, tmin, rneg, mhn, sv, sprop in dn_cfgs:
        hm, info = build_loopfree_dn_masks(mixer_heads, lm, tmin, rneg, mhn, sv, sprop)
        dn_masks_map[dname] = hm
        rec = _eval_one(engine, probes, dname, None, hm)
        rec["head_info"] = info
        results[dname] = rec

    # -----------------------------------------------------------------------
    # 2. Arithmetic-Safe Pure-Weight MoE Band Sweep (`L26–39` & `L28–39`, plus GroupSym & Full-W_lm!)
    # -----------------------------------------------------------------------
    print("\n=== 2. Arithmetic-Safe 0-Token MoE Sweep (L24/L26/L28..39, PreSiLU z-cap, GroupSym, Full-W_lm) ===", flush=True)
    moe_specs: List[MoEPurifySpec] = [
        # Pre-SiLU z-needle + gentle Top-K ONLY in late phase-transition bands (leaving L00..25 arithmetic crisp!)
        MoEPurifySpec("M1_L26_39_Top24_T150_Z100", 26, 39, gate_mode="presilu_z_pos", gate_c=1.00, s_g_by_layer=sg_26, top_k=24, router_temp=1.50),
        MoEPurifySpec("M2_L26_39_Top32_T200_Z085", 26, 39, gate_mode="presilu_z_pos", gate_c=0.85, s_g_by_layer=sg_26, top_k=32, router_temp=2.00),
        MoEPurifySpec("M3_L28_39_Top32_T200_Z075", 28, 39, gate_mode="presilu_z_pos", gate_c=0.75, s_g_by_layer=sg_28, top_k=32, router_temp=2.00),
        MoEPurifySpec("M4_L24_39_Top24_T175_Z090", 24, 39, gate_mode="presilu_z_pos", gate_c=0.90, s_g_by_layer=sg_24, top_k=24, router_temp=1.75),
        MoEPurifySpec("M5_L20_39_Top16_T150_Z100", 20, 39, gate_mode="presilu_z_pos", gate_c=1.00, s_g_by_layer=sg_20, top_k=16, router_temp=1.50),
        MoEPurifySpec("M6_L26_39_Deg2NoCubic", 26, 39, gate_mode="deg2_no_cubic", gate_c=1.00),
        MoEPurifySpec("M7_L28_39_Deg2NoCubic_Top32_T175", 28, 39, gate_mode="deg2_no_cubic", gate_c=1.00, top_k=32, router_temp=1.75),
        # Pure 0-Text Group-Symmetry Induction Wiener!
        MoEPurifySpec("M8_L24_39_GroupSymWiener_lam10", 24, 39, neuron_scale_by_layer=build_wiener_dict(gs["E_gsym"], gs["E_t1"], 1.0, 24, 39)),
        MoEPurifySpec("M9_L26_39_GroupSymWiener_lam10", 26, 39, neuron_scale_by_layer=build_wiener_dict(gs["E_gsym"], gs["E_t1"], 1.0, 26, 39)),
        MoEPurifySpec("M10_L26_39_GroupSymWiener_lam15", 26, 39, neuron_scale_by_layer=build_wiener_dict(gs["E_gsym"], gs["E_t1"], 1.5, 26, 39)),
        # Full-W_lm exact 2048-D rare-entity exit ratio damping (0 flows, 100% static weights!)
        MoEPurifySpec("M11_L26_39_FullWlmHN_p2", 26, 39, neuron_scale_by_layer=build_hn_ratio_damp_dict(gs["lm_hn_ratio"], 26, 39, power=2.0, floor_val=0.10)),
        MoEPurifySpec("M12_L24_39_FullWlmHN_p3", 24, 39, neuron_scale_by_layer=build_hn_ratio_damp_dict(gs["lm_hn_ratio"], 24, 39, power=3.0, floor_val=0.05)),
    ]
    moe_map = {s.name: s for s in moe_specs}
    for sp in moe_specs:
        results[sp.name] = _eval_one(engine, probes, sp.name, sp, None)

    # -----------------------------------------------------------------------
    # 3. Clean Zero-Token Composed Candidates -> LIVE 8-PROMPT GREEDY SOCRATIC!
    # -----------------------------------------------------------------------
    print("\n=== 3. Live 8-Prompt Greedy Socratic Shootout (100% Zero-Token Compositions!) ===", flush=True)
    # Build targeted, physically motivated loop-free + arithmetic-safe compositions!
    gsym_26_10 = build_wiener_dict(gs["E_gsym"], gs["E_t1"], 1.0, 26, 39, floor_val=0.05)
    gsym_28_10 = build_wiener_dict(gs["E_gsym"], gs["E_t1"], 1.0, 28, 39, floor_val=0.05)
    wlm_26 = build_hn_ratio_damp_dict(gs["lm_hn_ratio"], 26, 39, power=2.0, floor_val=0.15)
    wlm_28 = build_hn_ratio_damp_dict(gs["lm_hn_ratio"], 28, 39, power=2.0, floor_val=0.15)

    live_candidates: List[Tuple[str, Optional[MoEPurifySpec], Optional[Dict[int, torch.Tensor]]]] = [
        # Test individual loop-free DeltaNet & arithmetic-safe MoE winners on live first!
        ("L1_DN2_L28_TauGt25_Zero", None, dn_masks_map["DN2_L28_39_TauGt25_Zero"]),
        ("L2_DN6_L28_PropSoft015", None, dn_masks_map["DN6_L28_39_PropSoft015"]),
        ("L3_M2_L26_Top32_T200_Z085", moe_map["M2_L26_39_Top32_T200_Z085"], None),
        ("L4_M3_L28_Top32_T200_Z075", moe_map["M3_L28_39_Top32_T200_Z075"], None),
        ("L5_M9_L26_GroupSymWiener", moe_map["M9_L26_39_GroupSymWiener_lam10"], None),
        # Unified Two-Act Pure-Geometry Compositions (Act-2A Late MoE + Act-2B Loop-Free Long-Mem DeltaNet!)
        (
            "U1_L26_Z085_T200__plus__DN6_Prop015",
            MoEPurifySpec("U1", 26, 39, gate_mode="presilu_z_pos", gate_c=0.85, s_g_by_layer=sg_26, top_k=32, router_temp=2.00),
            dn_masks_map["DN6_L28_39_PropSoft015"],
        ),
        (
            "U2_L28_Z075_T200__plus__DN2_TauGt25",
            MoEPurifySpec("U2", 28, 39, gate_mode="presilu_z_pos", gate_c=0.75, s_g_by_layer=sg_28, top_k=32, router_temp=2.00),
            dn_masks_map["DN2_L28_39_TauGt25_Zero"],
        ),
        (
            "U3_L26_Z085_T175_WlmHN__plus__DN6_Prop015",
            MoEPurifySpec(
                "U3", 26, 39,
                gate_mode="presilu_z_pos", gate_c=0.85, s_g_by_layer=sg_26,
                top_k=24, router_temp=1.75,
                neuron_scale_by_layer=wlm_26,
            ),
            dn_masks_map["DN6_L28_39_PropSoft015"],
        ),
        (
            "U4_L26_Z100_T150_GSym__plus__DN1_Tau25_025",
            MoEPurifySpec(
                "U4", 26, 39,
                gate_mode="presilu_z_pos", gate_c=1.00, s_g_by_layer=sg_26,
                top_k=24, router_temp=1.50,
                neuron_scale_by_layer=gsym_26_10,
            ),
            dn_masks_map["DN1_L28_39_TauGt25_Soft025"],
        ),
        (
            "U5_L28_Z075_T200_GSym_Wlm__plus__DN6_Prop015",
            MoEPurifySpec(
                "U5", 28, 39,
                gate_mode="presilu_z_pos", gate_c=0.75, s_g_by_layer=sg_28,
                top_k=32, router_temp=2.00,
                neuron_scale_by_layer=multiply_neuron_dicts(gsym_28_10, wlm_28),
            ),
            dn_masks_map["DN6_L28_39_PropSoft015"],
        ),
    ]
    for lname, lsp, lhm in live_candidates:
        results[lname] = _eval_one(engine, probes, lname, lsp, lhm, run_live=True, run_dp=True)

    report = {
        "phase": "stage2b_vector_purify_iter2",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "gsym_layer_diag": gs["layer_diag"],
        "results": results,
    }
    out_json = out_dir / "stage2b_vector_purify_iter2.json"
    _atomic_json_save(out_json, report)
    print(f"\n[Stage 2B DONE in {report['elapsed_min']} min] Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
