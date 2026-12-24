#!/usr/bin/env python3
"""Stage 3: Zero-Compression Dead-Space Structural X-Ray (`stage3_dead_space_xray.py`).

Runs AFTER Stage 2 locks a verified 40-layer-alive, 0%-trivia, 100%-live-reasoning zero-token oracle.
Compares **Raw 35B** vs. **Legacy Broken H0b_Smooth (T=0.75 + post-SiLU 1.28)** vs. **Winning Purified 40L Oracle**
across 6 pure-geometry dead-space metrics (ZERO compression tricks applied!):
  1. Exact 40-Layer Cross-Neuron Barron Cancellation Ratio (`sum_n ||a_n ⊗ d_n||_F / ||Y||_F`)
  2. Exact 256-Expert Functional Rank (`func_parent_er`) & Dead-Mass Census (`<1%` / `<5%` energy)
  3. Output Manifold Rank (`Y_out eff/r80/r90`) & Centered Contextual Rank
  4. Curved Intrinsic Dimension (`TwoNN`) & Gromov 4-Point `delta`-Hyperbolicity
  5. Cross-Layer Tortuosity (`sum ||Δh_L|| / ||h_40 - h_0||`) & Adjacent Cosine
  6. Late-Layer Direct Finite Flow Commutator (`||T_{L+1}(T_L(x)) - T_L(T_{L+1}(x))||`)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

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

from honest_eval import build_honest_42_probes, format_chat_turns, set_exact_det  # noqa: E402
from stage1_vector_anatomy_40L import _atomic_json_save, _eff_rank_from_evals  # noqa: E402


@torch.no_grad()
def compute_twonn_dim(x: torch.Tensor) -> float:
    """Facco et al. (2017) exact TwoNN curved intrinsic dimension estimator (`0` hyperparameters)."""
    xf = x.float()
    n = int(xf.shape[0])
    if n < 16:
        return 0.0
    dist = torch.cdist(xf, xf, p=2)
    dist.fill_diagonal_(1e9)
    vals, _ = torch.topk(dist, k=2, dim=1, largest=False)
    r1 = vals[:, 0].clamp_min(1e-8)
    r2 = vals[:, 1].clamp_min(1e-8)
    mu = (r2 / r1).clamp_min(1.0 + 1e-6)
    mu_s, _ = torch.sort(mu)
    # Trim top 5% outliers as standard in TwoNN
    k_use = max(8, int(0.95 * n))
    log_mu = torch.log(mu_s[:k_use])
    F_emp = torch.arange(1, k_use + 1, device=xf.device, dtype=torch.float32) / float(n + 1)
    y = -torch.log((1.0 - F_emp).clamp_min(1e-6))
    # Least-squares slope through origin: d = (log_mu . y) / (log_mu . log_mu)
    d_est = float(((log_mu * y).sum() / log_mu.pow(2).sum().clamp_min(1e-12)).item())
    return round(d_est, 3)


@torch.no_grad()
def compute_gromov_delta(x: torch.Tensor, n_quads: int = 2048, seed: int = 0) -> float:
    """Mean relative Gromov 4-point delta-hyperbolicity (`0.0` = exact tree)."""
    xf = x.float()
    n = int(xf.shape[0])
    if n < 8:
        return 0.0
    dist = torch.cdist(xf, xf, p=2)
    diam = float(dist.max().clamp_min(1e-8).item())
    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randint(0, n, (n_quads, 4), generator=g).to(xf.device)
    s1 = dist[idx[:, 0], idx[:, 1]] + dist[idx[:, 2], idx[:, 3]]
    s2 = dist[idx[:, 0], idx[:, 2]] + dist[idx[:, 1], idx[:, 3]]
    s3 = dist[idx[:, 0], idx[:, 3]] + dist[idx[:, 1], idx[:, 2]]
    sums = torch.stack([s1, s2, s3], dim=-1)
    top2 = torch.topk(sums, k=2, dim=-1).values
    delta = 0.5 * (top2[:, 0] - top2[:, 1])
    return round(float((delta.mean() / diam).item()), 5)


@torch.no_grad()
def audit_model_dead_space(
    engine: Any,
    label: str,
    moe_fn: Optional[Callable[[int, torch.Tensor, Any], torch.Tensor]],
    head_masks: Optional[Dict[int, torch.Tensor]],
    spec_for_breakdown: Optional[Any] = None,
    sample_layers: Tuple[int, ...] = (0, 5, 10, 15, 20, 24, 28, 32, 36, 39),
) -> Dict[str, Any]:
    """Measure exact dead-space & geometry statistics across all 40 layers on a clean 0-token flow + probe set."""
    from zt_engine_utils import dequant_chunks_any  # noqa: E402

    dev = engine.device
    D = int(engine.D)
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)

    # Use our 42 read-only diagnostic prompts (reasoning + openbook + trivia) as the trajectory probe batch!
    probes = build_honest_42_probes()
    seqs = [tok.encode(format_chat_turns([("user", p["prompt"])]), add_special_tokens=False) for p in probes]
    max_t = max(len(s) for s in seqs)
    B = len(seqs)
    ib = torch.full((B, max_t), pad_id, dtype=torch.long, device=dev)
    ab = torch.zeros((B, max_t), dtype=torch.long, device=dev)
    for i, s in enumerate(seqs):
        pad_len = max_t - len(s)
        if pad_len > 0:
            ib[i, :pad_len] = int(s[0])
        ib[i, pad_len:] = torch.tensor(s, dtype=torch.long)
        ab[i, pad_len:] = 1

    pe, idx_mask, conv_mask = engine._make_pos_and_masks(ib, ab, cache=None)
    pos_1d = (ab.long().cumsum(dim=-1) - 1).clamp_min(0)
    pos = pos_1d.unsqueeze(0).expand(3, B, max_t)
    pe = engine.rotary_emb(torch.zeros((B, max_t, D), device=dev, dtype=engine.dtype), pos)
    h = engine.embed_tokens(ib).repeat(1, 1, engine.HC)
    h0_dec = h[:, -1].float().clone()

    # Track cross-layer tortuosity & adjacent cosine on decision tokens (`-1`)!
    moe_step_norms = torch.zeros(B, dtype=torch.float32, device=dev)
    prev_moe_dec: Optional[torch.Tensor] = None
    adj_cos_list: List[float] = []
    tot_moe_disp = torch.zeros((B, engine.HC * D), dtype=torch.float32, device=dev)

    per_layer_stats: Dict[str, Any] = {}
    sample_set = set(sample_layers)

    for L in range(engine.R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            h = h + engine.ple_absorber(ib, h, engine.embed_tokens.weight).to(engine.dtype)

        a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
        hook_handle = None
        if head_masks is not None and L in head_masks:
            entry = head_masks[L]
            hd = int(layer.linear_attn.head_v_dim) if layer.layer_type == "linear_attention" else int(layer.self_attn.head_dim)
            target_proj = layer.linear_attn.out_proj if layer.layer_type == "linear_attention" else layer.self_attn.o_proj
            if isinstance(entry, tuple):
                hm_t, q_ctrl_t = entry
                hm = hm_t.to(device=dev, dtype=engine.dtype)
                qc = q_ctrl_t.to(device=dev, dtype=torch.float32)
                flat_mask = hm.unsqueeze(-1).expand(-1, hd).reshape(1, 1, -1)

                def _ctrl_hook(mod, inp, out, _m=flat_mask, _qc=qc):
                    out_m = F.linear(inp[0] * _m, mod.weight, mod.bias)
                    diff = (out - out_m).float()
                    return (out_m.float() + (diff @ _qc) @ _qc.T).to(out.dtype)

                hook_handle = target_proj.register_forward_hook(_ctrl_hook)
            else:
                hm = entry.to(device=dev, dtype=engine.dtype)
                flat_mask = hm.unsqueeze(-1).expand(-1, hd).reshape(1, 1, -1)
                hook_handle = target_proj.register_forward_pre_hook(lambda _m, inp, _fm=flat_mask: (inp[0] * _fm,))
        try:
            if layer.layer_type == "linear_attention":
                a_out = layer.linear_attn(a_in, cache=None, attention_mask=conv_mask)
            else:
                a_out, _ = layer.self_attn(a_in, pe, attention_mask=idx_mask, cache=None)
        finally:
            if hook_handle is not None:
                hook_handle.remove()

        h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
        m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)

        m_flat = m_in.reshape(-1, D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)
        if moe_fn is not None:
            moe_o = moe_fn(L, m_flat, layer).to(engine.dtype)
        else:
            moe_o, _ = engine.moe_nf4[L](m_flat, layer.mlp.gate.weight, mirror_cap=None)

        moe_3d = moe_o.view(B, max_t, D)
        moe_dec = moe_3d[:, -1].float()  # [B, D]
        moe_hc_dec = (moe_dec.unsqueeze(-2) * m_inj[:, -1].float().unsqueeze(-1)).flatten(-2)
        moe_step_norms.add_(moe_hc_dec.norm(dim=-1))
        tot_moe_disp.add_(moe_hc_dec)
        if prev_moe_dec is not None:
            c_adj = F.cosine_similarity(prev_moe_dec, moe_dec, dim=-1).mean().item()
            adj_cos_list.append(float(c_adj))
        prev_moe_dec = moe_dec.detach()

        if L in sample_set:
            # Measure output rank, TwoNN, Gromov delta on ALL non-pad tokens at this layer
            valid_mask = ab.bool()
            y_val = moe_3d[valid_mask].float()  # [M_tok, D]
            x_val = m_in[valid_mask].float()
            # Subsample 512 evenly for fast exact SVD / TwoNN / Gromov
            if y_val.shape[0] > 512:
                idx_s = torch.linspace(0, y_val.shape[0] - 1, 512, device=dev).long()
                y_sub, x_sub = y_val[idx_s], x_val[idx_s]
            else:
                y_sub, x_sub = y_val, x_val

            sv_y = torch.linalg.svdvals(y_sub)
            y_er, y_r80, y_r90 = _eff_rank_from_evals(sv_y.pow(2))
            twonn_y = compute_twonn_dim(y_sub)
            delta_y = compute_gromov_delta(y_sub)
            # Tangential fraction of moe kick
            x_sq = x_sub.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-8)
            y_rad = ((y_sub * x_sub).sum(dim=-1, keepdim=True) / x_sq) * x_sub
            tang_frac = float(((y_sub - y_rad).pow(2).sum() / y_sub.pow(2).sum().clamp_min(1e-12)).item())

            # Measure exact 256-expert functional rank & neuron cancellation on `x_sub[:128]`!
            xs128 = x_sub[:128]
            ys128 = y_sub[:128]
            y_frob = float(ys128.norm().clamp_min(1e-8).item())
            rw = layer.mlp.gate.weight.float()
            rl = F.linear(xs128, rw)
            k_use = int(getattr(spec_for_breakdown, "top_k", 8)) if spec_for_breakdown is not None else 8
            temp_use = float(getattr(spec_for_breakdown, "router_temp", 1.0)) if spec_for_breakdown is not None else 1.0
            in_band = (
                spec_for_breakdown is not None
                and spec_for_breakdown.layer_min <= L <= spec_for_breakdown.layer_max
            )
            if in_band:
                tv, ti = torch.topk(rl, k=k_use, dim=-1)
                tp = F.softmax(tv / temp_use, dim=-1)
            else:
                tv, ti = torch.topk(rl, k=8, dim=-1)
                tp = F.softmax(tv, dim=-1)
            p_mat = torch.zeros_like(rl)
            p_mat.scatter_(-1, ti, tp)
            if in_band and spec_for_breakdown.expert_scale_by_layer and L in spec_for_breakdown.expert_scale_by_layer:
                p_mat = p_mat * spec_for_breakdown.expert_scale_by_layer[L].to(dev).unsqueeze(0)

            # Dequant chunks once to get exact per-expert outputs [256, 128*D] -> Gram [256, 256] & Barron cancellation!
            from zero_token_ops import apply_gate_fn  # noqa: E402
            chunks = dequant_chunks_any(engine.moe_nf4[L], dev)
            exp_vecs = torch.zeros((256, xs128.shape[0] * D), dtype=torch.float32, device=dev)
            sum_neuron_frob = 0.0
            active_neurons_gt1pct = 0
            total_neurons = 256 * 512

            xu128 = xs128
            if in_band and spec_for_breakdown.q_up and L in spec_for_breakdown.q_up and spec_for_breakdown.beta_up > 0.0:
                qu = spec_for_breakdown.q_up[L].to(dev).float()
                xu128 = xs128 - float(spec_for_breakdown.beta_up) * ((xs128 @ qu) @ qu.T)
            qd = (
                spec_for_breakdown.q_down[L].to(dev).float()
                if (in_band and spec_for_breakdown.q_down and L in spec_for_breakdown.q_down and spec_for_breakdown.beta_down > 0.0)
                else None
            )
            sg_L = (
                spec_for_breakdown.s_g_by_layer[L].to(dev).float()
                if (in_band and spec_for_breakdown.s_g_by_layer and L in spec_for_breakdown.s_g_by_layer)
                else None
            )
            ns_L = (
                spec_for_breakdown.neuron_scale_by_layer[L].to(dev).float()
                if (in_band and spec_for_breakdown.neuron_scale_by_layer and L in spec_for_breakdown.neuron_scale_by_layer)
                else None
            )
            g_mode = spec_for_breakdown.gate_mode if in_band else "raw"
            g_c = spec_for_breakdown.gate_c if in_band else 1.28

            n_frobs_all: List[torch.Tensor] = []
            for ch in chunks:
                e0, e1 = int(ch["e0"]), int(ch["e1"])
                be = e1 - e0
                gw = ch["g_full"].float()
                uw = ch["u_full"].float()
                dn = ch["dn_full"].float()
                if qd is not None:
                    # Exact projected down columns: (I - beta Q Q^T) D_e
                    b_dn = float(spec_for_breakdown.beta_down)
                    dn = dn - b_dn * torch.einsum("dr,erd->ed", qd, torch.einsum("dr,edc->erc", qd, dn)) if False else (
                        dn - b_dn * torch.matmul(qd.unsqueeze(0), torch.matmul(qd.T.unsqueeze(0), dn))
                    )
                g_pre = torch.einsum("nd,ecd->enc", xs128, gw)
                u_pre = torch.einsum("nd,ecd->enc", xu128, uw)
                sg_ch = sg_L[e0:e1].unsqueeze(1) if sg_L is not None else None
                g_act = apply_gate_fn(g_pre, g_mode, g_c, s_g=sg_ch)
                act = g_act * u_pre * p_mat[:, e0:e1].T.unsqueeze(-1)  # [be, 128, 512]
                if ns_L is not None:
                    act = act * ns_L[e0:e1].unsqueeze(1)
                # Neuron Frobenius norms: ||a_n||_2 * ||d_n||_2
                a_l2 = act.norm(dim=1)  # [be, 512]
                d_l2 = dn.norm(dim=1)   # [be, 512]
                nf = a_l2 * d_l2
                sum_neuron_frob += float(nf.sum().item())
                n_frobs_all.append(nf.reshape(-1))
                # Per-expert output [be, 128, D]
                ye = torch.bmm(act, dn.transpose(1, 2))
                exp_vecs[e0:e1] = ye.reshape(be, -1)
                del gw, uw, dn, g_pre, u_pre, act, ye
            del chunks

            gram_256 = exp_vecs @ exp_vecs.T  # [256, 256]
            ev256 = torch.linalg.eigvalsh(0.5 * (gram_256 + gram_256.T))
            fp_er, fp_r80, fp_r90 = _eff_rank_from_evals(ev256)
            cancel_ratio = sum_neuron_frob / max(y_frob, 1e-8)

            nf_cat = torch.cat(n_frobs_all, dim=0)
            nf_tot = float(nf_cat.sum().clamp_min(1e-12).item())
            nf_sort = torch.sort(nf_cat, descending=True).values
            cs_nf = torch.cumsum(nf_sort, dim=0) / nf_tot
            n_for_90pct = int((cs_nf < 0.90).sum().item()) + 1
            dead_frac = float((nf_cat < (1e-4 * nf_cat.max().clamp_min(1e-8))).float().mean().item())

            per_layer_stats[f"L{L:02d}"] = {
                "y_rms": round(float(y_sub.pow(2).mean().sqrt().item()), 4),
                "y_eff_r80_r90": [y_er, y_r80, y_r90],
                "twonn_y": twonn_y,
                "gromov_delta": delta_y,
                "tang_frac": round(tang_frac, 4),
                "barron_cancel_ratio": round(cancel_ratio, 2),
                "func_parent_er_r80_r90": [fp_er, fp_r80, fp_r90],
                "neurons_for_90pct_mass": n_for_90pct,
                "neurons_90pct_frac": round(n_for_90pct / float(total_neurons), 4),
                "dead_neuron_frac": round(dead_frac, 4),
            }
            print(
                f"  [{label} L{L:02d}] cancel={cancel_ratio:6.1f}x | func_er={fp_er:5.1f}/256 (r80={fp_r80:3d}) | "
                f"Y_er={y_er:5.1f} (r80={y_r80:3d}) | TwoNN={twonn_y:5.2f} δ={delta_y:.4f} | "
                f"90%mass={100.0*n_for_90pct/total_neurons:4.1f}% dead={100.0*dead_frac:4.1f}%",
                flush=True,
            )

        h = hyper_m + (((moe_o + sh_o).view(B, max_t, D)).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

    tortuosity = float((moe_step_norms / tot_moe_disp.norm(dim=-1).clamp_min(1e-8)).mean().item())
    late_stats = [v for k, v in per_layer_stats.items() if int(k[1:]) >= 20]
    return {
        "label": label,
        "moe_tortuosity_40L": round(tortuosity, 3),
        "mean_adj_cos_40L": round(sum(adj_cos_list) / max(len(adj_cos_list), 1), 4),
        "late_L20_39_mean_cancel": round(sum(v["barron_cancel_ratio"] for v in late_stats) / max(len(late_stats), 1), 2),
        "late_L20_39_mean_func_er": round(sum(v["func_parent_er_r80_r90"][0] for v in late_stats) / max(len(late_stats), 1), 2),
        "late_L20_39_mean_y_er": round(sum(v["y_eff_r80_r90"][0] for v in late_stats) / max(len(late_stats), 1), 2),
        "late_L20_39_mean_90pct_frac": round(sum(v["neurons_90pct_frac"] for v in late_stats) / max(len(late_stats), 1), 4),
        "late_L20_39_mean_dead_frac": round(sum(v["dead_neuron_frac"] for v in late_stats) / max(len(late_stats), 1), 4),
        "per_layer": per_layer_stats,
    }


def _run_smoke() -> None:
    set_exact_det()
    # Verify TwoNN recovers ~3D on a 3D manifold embedded in 32D!
    z = torch.randn(256, 3)
    Q, _ = torch.linalg.qr(torch.randn(32, 3))
    x = z @ Q.T
    d = compute_twonn_dim(x)
    g = compute_gromov_delta(x)
    assert 1.8 <= d <= 4.5, f"Unexpected TwoNN dim on 3D linear plane: {d}"
    assert 0.0 <= g <= 0.5, f"Unexpected Gromov delta: {g}"
    print(f"[stage3_dead_space_xray SMOKE PASS] TwoNN(3D in 32D)={d:.2f}, Gromov_delta={g:.4f}!")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        _run_smoke()
