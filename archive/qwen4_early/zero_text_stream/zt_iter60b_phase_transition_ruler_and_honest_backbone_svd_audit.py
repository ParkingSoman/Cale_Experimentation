#!/usr/bin/env python3
"""ZT-Iter 60B: **EXACT `K` PHASE-TRANSITION RULER (`K = 16, 20, 24, 32, 48`) + COMPLETE `0`-DREAMING HONEST BACKBONE/VOCAB SVD BUDGET AUDIT (`lm_head`, `embed_tokens`, `QKVZ`, `O_proj`, `shared_expert`)!**

After `ZT-Iter 60A` cleanly falsified cross-layer expert pooling (`+0.01`) and low-rank `(G, U, D)` factorization (`0.48 -> 0.22`), `60B` measures the TWO exact physical numbers that determine the entire path to `<= 2.94B` `>= 100%` frontier pure geometry:
  1. **PART 1 (~1.5m) — Complete Honest Dense Parameter Audit (`0` Dreams, `0` SGD!):**
     - Prints the exact tensor-by-tensor parameter breakdown of the entire `Qwen4-35B-A3B` non-MoE backbone (`embed_tokens`, `lm_head`, `QKVZ`, `O_proj/out_proj`, `shared_expert`, `HC`, `routers`, `ple`).
     - Tests exact `0`-dreaming `S11`-covariance SVD on `lm_head` (`0.509B`), `embed_tokens` (`0.509B`), `shared_expert` (`0.126B`), `O_proj/out_proj`, and `QKVZ` — verifying ZERO Oracle drop on the 26-probe microscope + live Socratic!
  2. **PART 2 (~3m) — Exact `K` Phase-Transition Ruler (`K = 16, 20, 24, 32, 48` Full-2048D `G_sys + EnC 1.0`) + `Mixed K=12` on `T=0.50/0.55`:**
     - Pinpoints the EXACT `K*` (and exact `L24` cosine!) where pure-geometry `CUR/Mixed + G_sys + EnC 1.0` crosses `>= 55.6% t1` + loop-free live Socratic reasoning (`0` dreams, `0` `W_lin`, `0` `Y_t` reg, `0` SGD)!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
WS_ROOT = THIS_DIR.parent
for _p in (
    str(THIS_DIR),
    str(WS_ROOT / "local_mac_lab"),
    str(WS_ROOT / "geometry_canvas"),
    str(WS_ROOT / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from frontier_smooth_oracle_xray import eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter32c_fullseq_corebpe_body_sink_dec_xray import get_core_bpe_ascii_ids  # noqa: E402
from zt_iter44a_whole_system_coupled_40L_analytic_dD_and_drift_heal import (  # noqa: E402
    GSYS_44A_CACHE,
    compute_whole_system_floor39_gsys,
)
from zt_iter48a_sparse16_r2equalized_phase_transition_breakthrough import capture_oracle_s_traj  # noqa: E402
from zt_iter50c_cur_manifold_body_balanced_and_subexpert_2p88B import apply_energy_conservation  # noqa: E402
from zt_iter55a_10000x_gaussian_operator_dfolding_and_choir_xray import make_true_zero_op  # noqa: E402
from zt_iter56a_exact_analytic_jacobian_and_nouser_wlin_2p9B import build_s11_uncond_asst_wgraph  # noqa: E402
from zt_iter58a_full256_subexpert_cur_and_indsilu_only_2p94B import est_params_B_58a, eval_40L_58a  # noqa: E402
from zt_iter58b_gsys_mixed_subcur_tail_and_coupled_2p94B import build_gsys_sqrt  # noqa: E402
from zt_iter59a_router_cone_weighted_mixed_subcur_2p94B import (  # noqa: E402
    build_cone_mixed_ops_from_bundle,
    precompute_layer_cone_bundle,
)
from zt_iter60a_10000x_stepback_crosslayer_pool_factorized_and_ruler import top_eigvecs_sym  # noqa: E402


@torch.no_grad()
def audit_exact_backbone_params(engine: Any) -> Dict[str, float]:
    """Exact honest parameter count of EVERY component in `Qwen4-35B-A3B` backbone (in Billions)."""
    buckets = {
        "embed_tokens": int(engine.embed_tokens.weight.numel()),
        "lm_head": int(engine.lm_head_weight.numel()),
        "ple_absorber": sum(int(p.numel()) for p in engine.ple_absorber.parameters()) if engine.ple_absorber is not None else 0,
        "final_mixer": sum(int(p.numel()) for p in engine.final_mixer.parameters()),
        "qkvz_attn_deltanet": 0,
        "o_out_proj": 0,
        "other_attn_norms_conv": 0,
        "hyper_connections": 0,
        "shared_experts": 0,
        "routers_L00_24": 0,
        "routers_L25_39_unused": 0,
    }
    for L, layer in enumerate(engine.layers):
        for name, p in layer.named_parameters():
            n = int(p.numel())
            if "mlp.gate.weight" in name:
                if L < 25:
                    buckets["routers_L00_24"] += n
                else:
                    buckets["routers_L25_39_unused"] += n
            elif "shared_expert" in name:
                buckets["shared_experts"] += n
            elif "hyper_connection" in name:
                buckets["hyper_connections"] += n
            elif any(k in name for k in ("q_proj", "k_proj", "v_proj", "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b")):
                buckets["qkvz_attn_deltanet"] += n
            elif any(k in name for k in ("o_proj", "out_proj")):
                buckets["o_out_proj"] += n
            else:
                buckets["other_attn_norms_conv"] += n
    out = {k: round(v / 1e9, 4) for k, v in buckets.items()}
    out["TOTAL_RAW_BACKBONE_B"] = round(sum(buckets.values()) / 1e9, 4)
    return out


@torch.no_grad()
def weighted_svd_rank_energy(W: torch.Tensor, C_in: torch.Tensor, energy_list: Tuple[float, ...] = (0.995, 0.990, 0.980, 0.960)) -> Dict[str, Any]:
    """Compute exact `C_in`-weighted SVD ranks `r` of linear matrix `W [out, in]` (`min ||(W - W_r) x||^2`)!"""
    dev = W.device
    out_d, in_d = int(W.shape[0]), int(W.shape[1])
    Cm = 0.5 * (C_in.to(dev).double() + C_in.to(dev).double().T)
    ev, V = torch.linalg.eigh(Cm)
    ev = ev.clamp_min(0.0)
    C_half = (V * ev.sqrt().unsqueeze(0)) @ V.T  # [in, in]
    # Singular values of `W @ C_half` == sqrt(eigs of `C_half @ W^T W @ C_half` or `W @ C_in @ W^T`):
    Wf = W.to(dev).double()
    if out_d <= in_d:
        M_s = Wf @ (Cm @ Wf.T)
    else:
        M_s = C_half @ ((Wf.T @ Wf) @ C_half)
    s2 = torch.linalg.eigvalsh(0.5 * (M_s + M_s.T)).clamp_min(0.0).flip(0)
    cum = s2.cumsum(0) / s2.sum().clamp_min(1e-12)
    raw_p = out_d * in_d
    res: Dict[str, Any] = {"shape": [out_d, in_d], "raw_M": round(raw_p / 1e6, 3)}
    for e_thr in energy_list:
        r = int((cum < e_thr).sum().item()) + 1
        r = min(r, min(out_d, in_d))
        fact_p = r * (out_d + in_d)
        save_p = max(0, raw_p - fact_p)
        res[f"e{int(round(1000*e_thr))}"] = {"r": r, "save_M": round(save_p / 1e6, 3)}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        torch.manual_seed(0)
        W = torch.randn(64, 32)
        X = torch.randn(100, 32)
        C = (X.T @ X) / 100.0
        r = weighted_svd_rank_energy(W, C)
        assert "e995" in r and r["e995"]["r"] <= 32
        print(f"[zt_iter60b SMOKE PASS] weighted_svd_rank_energy OK: {r}")
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    # =========================================================================
    # PART 1A (5s): EXACT HONEST TENSOR-BY-TENSOR BACKBONE BREAKDOWN!
    # =========================================================================
    print("\n=== [PART 1A: EXACT HONEST DENSE PARAMETER BREAKDOWN OF QWEN4-35B-A3B BACKBONE] ===", flush=True)
    bb_audit = audit_exact_backbone_params(engine)
    for k, v in bb_audit.items():
        print(f"  {k:<26}: {v:.4f}B", flush=True)

    core_ids = get_core_bpe_ascii_ids(tok, max_id=16384)
    ids_s11, dec_s11_i = build_s11_uncond_asst_wgraph(engine.embed_tokens.weight.data, engine.lm_head_weight.data, tok, core_ids, n_seqs=160, a_len=40, seed=561)

    _gobj = torch.load(str(GSYS_44A_CACHE), map_location="cpu", weights_only=False) if GSYS_44A_CACHE.exists() else {"G_sys": compute_whole_system_floor39_gsys(engine, ids_s11, n_batches=24, bs=2)}
    G_sys_40: List[torch.Tensor] = _gobj["G_sys"] if isinstance(_gobj, dict) else _gobj
    W_g_25 = [build_gsys_sqrt(G_sys_40[L], beta=0.85, power=0.25, dev=dev).cpu() for L in range(25)]

    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = [len(s) - 1 for s in p_toks]
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1

    # Intrinsic median scales `sc_50_65` & `sc_050` (~15s):
    m_t8 = capture_oracle_s_traj(engine, ids_s11, [-1.0] * R, [0.0] * R, [1.0] * R, zero_set=set(), max_L=25)
    T_50_65 = [0.50 if L < 6 else 0.65 for L in range(R)]
    T_50_55 = [0.50 if L < 6 else 0.55 for L in range(R)]
    mc_25 = [1.28 if L < 25 else 0.0 for L in range(R)]
    sc_50_65, sc_50_55 = [1.0] * R, [1.0] * R
    for L in range(25):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        X_sc = m_t8[L][:, 1:, :].float().reshape(-1, D)[::13][:512].to(dev)
        yn = eval_true_top8_chunks(chunks_L, X_sc, rw_f).norm(dim=-1)
        ys65 = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", T_50_65[L], 1.28, 1.0)
        ys55 = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", T_50_55[L], 1.28, 1.0)
        sc_50_65[L] = min(12.0, max(0.5, float(torch.median(yn / ys65.norm(dim=-1).clamp_min(1e-6)).item())))
        sc_50_55[L] = min(12.0, max(0.5, float(torch.median(yn / ys55.norm(dim=-1).clamp_min(1e-6)).item())))
        del chunks_L, X_sc, yn, ys65, ys55
    del m_t8
    z_25_39 = set(range(25, 40))

    m_s11_5065 = capture_oracle_s_traj(engine, ids_s11, T_50_65, mc_25, sc_50_65, zero_set=z_25_39, max_L=25)

    # Capture Oracle `h_ref_5065` & `h_fin_oracle_p` (bf16!):
    h_ref_5065: List[torch.Tensor] = []
    with torch.no_grad():
        pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
        hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
        for L in range(R):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(hp)
            ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            if L in z_25_39:
                co = torch.zeros_like(mf)
            else:
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                co = eval_chunks_mode(chunks_L, mf.float(), layer.mlp.gate.weight.float().to(dev), "soft", T_50_65[L], mc_25[L], sc_50_65[L]).to(engine.dtype)
                del chunks_L
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            h_ref_5065.append(hp[:18].cpu())
        h_fin_oracle_p = engine.final_mixer(hp).float().cpu()
        del hp

    # =========================================================================
    # PART 1B (45s): `0`-DREAMING `S11`-SVD AUDIT OF `lm_head` (`0.509B`), `embed` (`0.509B`), `QKVZ`, `O_proj`, `shared_expert`!
    # =========================================================================
    print("\n=== [PART 1B: `0`-DREAMING `S11`-COVARIANCE SVD AUDIT OF `lm_head`, `embed_tokens`, `QKVZ`, `O_proj`, `shared_expert`] ===", flush=True)
    N_s11, T_s11 = int(ids_s11.shape[0]), int(ids_s11.shape[1])
    C_hfin = torch.zeros((D, D), dtype=torch.float64, device=dev)
    C_ain_40 = [torch.zeros((D, D), dtype=torch.float64, device=dev) for _ in range(R)]
    C_min_40 = [torch.zeros((D, D), dtype=torch.float64, device=dev) for _ in range(R)]
    n_tok_c = 0
    with torch.no_grad():
        for b0 in range(0, min(64, N_s11), 16):
            b1 = min(b0 + 16, min(64, N_s11))
            ib = ids_s11[b0:b1].to(dev)
            ab = torch.ones((b1 - b0, T_s11), dtype=torch.long, device=dev)
            pe_b, idx_b, conv_b = engine._make_pos_and_masks(ib, ab, cache=None)
            h = engine.embed_tokens(ib).repeat(1, 1, HC)
            for L in range(R):
                layer = engine.layers[L]
                if L == 1 and engine.ple_absorber is not None:
                    h = h + engine.ple_absorber(ib, h, engine.embed_tokens.weight).to(engine.dtype)
                a_in, ha, ai = layer.attn_hyper_connection(h)
                af = a_in.reshape(-1, D).double()
                C_ain_40[L].add_(af.T @ af)
                ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_b) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_b, attention_mask=idx_b, cache=None)[0]
                m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
                mf = m_in.reshape(-1, D)
                mfd = mf.double()
                C_min_40[L].add_(mfd.T @ mfd)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                if L in z_25_39:
                    co = torch.zeros_like(mf)
                else:
                    chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                    co = eval_chunks_mode(chunks_L, mf.float(), layer.mlp.gate.weight.float().to(dev), "soft", T_50_65[L], mc_25[L], sc_50_65[L]).to(engine.dtype)
                    del chunks_L
                h = hm + ((co + sh_o).view(b1 - b0, T_s11, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            hf = engine.final_mixer(h).float().reshape(-1, D)
            C_hfin.add_(hf.double().T @ hf.double())
            n_tok_c += int(hf.shape[0])
            del h, hf
    C_hfin.div_(float(max(1, n_tok_c)))
    for L in range(R):
        C_ain_40[L].div_(float(max(1, n_tok_c)))
        C_min_40[L].div_(float(max(1, n_tok_c)))

    # 1. `lm_head` SVD test on 26-probe Oracle (FIXED bf16 cast!):
    lm_svd_res: Dict[str, Any] = {}
    hfp_g = h_fin_oracle_p.to(dev)
    for r_lm in (2048, 1280, 1024, 768, 512, 384, 256):
        if r_lm >= D:
            lg = F.linear(hfp_g.to(engine.dtype), engine.lm_head_weight).float()
        else:
            U_lm = top_eigvecs_sym(C_hfin, r_lm, dev)
            lg = F.linear(torch.matmul(torch.matmul(hfp_g, U_lm), U_lm.T).to(engine.dtype), engine.lm_head_weight).float()
        sm = score_variant_logits(torch.stack([lg[i, lp_list[i]] for i in range(Bp)], dim=0).cpu(), probes, tok)["summary"]
        ov, tr = sm["overall_reasoning"], sm["trivia_trap"]
        save_B = round((1.0 - r_lm / 2048.0) * 0.509 - (r_lm * 2048) / 1e9, 3)
        lm_svd_res[f"r{r_lm}"] = {"save_B": max(0.0, save_B), "ch": ov["choice_acc"], "t1": ov["top1_acc"], "p": ov["mean_prob"], "m": ov["mean_margin"]}
        print(f"  [lm_head S11-SVD r={r_lm:4d} (net save +{max(0.0, save_B):.3f}B)] | ch={100*ov['choice_acc']:4.1f}% t1={100*ov['top1_acc']:4.1f}% p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} TRIV={100*tr['top1_acc']:4.1f}%", flush=True)
    del C_hfin, hfp_g

    # 2. `embed_tokens` direct SVD spectrum (`248,320 × 2,048` = `0.509B`, 0 tokens — pure weight SVD!):
    We = engine.embed_tokens.weight.float()
    G_emb = (We.double().T @ We.double())
    ev_e = torch.linalg.eigvalsh(0.5 * (G_emb + G_emb.T)).clamp_min(0.0).flip(0)
    cum_e = ev_e.cumsum(0) / ev_e.sum().clamp_min(1e-12)
    print(f"  [embed_tokens pure-weight SVD energy] r512={100*cum_e[511]:.1f}% r768={100*cum_e[767]:.1f}% r1024={100*cum_e[1023]:.1f}% r1280={100*cum_e[1279]:.1f}% r1536={100*cum_e[1535]:.1f}%", flush=True)
    del G_emb, ev_e, cum_e

    # 3. `40L` `QKVZ` + `shared_expert` `S11`-weighted SVD savings audit!
    svd_totals = {e: {"qkvz_B": 0.0, "shared_B": 0.0} for e in ("e995", "e990", "e980", "e960")}
    for L, layer in enumerate(engine.layers):
        for name, p in layer.named_parameters():
            if p.ndim != 2 or int(p.shape[1]) != D:
                continue
            if any(k in name for k in ("q_proj", "k_proj", "v_proj", "in_proj_qkv", "in_proj_z")):
                rs = weighted_svd_rank_energy(p.data, C_ain_40[L])
                for ek in svd_totals:
                    svd_totals[ek]["qkvz_B"] += rs[ek]["save_M"] / 1e3
            elif "shared_expert" in name and ("gate_proj" in name or "up_proj" in name):
                rs = weighted_svd_rank_energy(p.data, C_min_40[L])
                for ek in svd_totals:
                    svd_totals[ek]["shared_B"] += rs[ek]["save_M"] / 1e3
    for ek, dv in svd_totals.items():
        print(f"  [40L S11-SVD {ek}] QKVZ saves +{dv['qkvz_B']:.3f}B | shared_gate/up saves +{dv['shared_B']:.3f}B | +unused_routers=+0.008B", flush=True)
    del C_ain_40, C_min_40
    torch.cuda.empty_cache()

    # =========================================================================
    # PART 2 (3m): EXACT `K` PHASE-TRANSITION RULER (`K = 16, 20, 24, 32, 48` FULL-40L + LIVE SOCRATIC!) + `T50_55` CHECK!
    # =========================================================================
    print("\n=== [PART 2: EXACT `K` PHASE-TRANSITION RULER (`K = 16, 20, 24, 32, 48`, FULL-2048D `G_sys + EnC 1.0`)] ===", flush=True)

    def _to_cpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in op.items()}

    def _to_gpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in op.items()}

    zero_15_cpu = [make_true_zero_op(D) for _ in range(15)]

    ops_by_K: Dict[int, List[Dict[str, Any]]] = {K: [] for K in (16, 20, 24, 32, 48)}
    for L in range(25):
        Tv, mc, sc = T_50_65[L], mc_25[L], sc_50_65[L]
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        Wg_L = W_g_25[L].to(dev)
        bundle = precompute_layer_cone_bundle(chunks_L, m_s11_5065[L], dec_s11_i, rw_f, Tv, mc, sc, W_g=Wg_L, n_gram=384)
        for K_r in (16, 20, 24, 32, 48):
            # Mix `K_r` whole experts for `Ruler`!
            op_r = build_cone_mixed_ops_from_bundle(chunks_L, bundle, mc, sc, M_total=K_r * 512, K_whole=K_r, W_g=Wg_L, configs=[("a0", 0.0, 0.015, 1e-4, 0.0, 1.0)])["a0"]
            ops_by_K[K_r].append(_to_cpu(op_r))
        del chunks_L, bundle, Wg_L
    del m_s11_5065
    torch.cuda.empty_cache()

    # Also build `T_50_55` `Mixed K=12` (`2.930B`) to test `T=0.55` mid-layers (where `L09/L15` single-layer `R²` jumped `+0.10` in `57B`!)
    m_s11_5055 = capture_oracle_s_traj(engine, ids_s11, T_50_55, mc_25, sc_50_55, zero_set=z_25_39, max_L=25)
    ops_t55_m12: List[Dict[str, Any]] = []
    for L in range(25):
        Tv, mc, sc = T_50_55[L], mc_25[L], sc_50_55[L]
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        Wg_L = W_g_25[L].to(dev)
        bundle = precompute_layer_cone_bundle(chunks_L, m_s11_5055[L], dec_s11_i, rw_f, Tv, mc, sc, W_g=Wg_L, n_gram=384)
        op_m = build_cone_mixed_ops_from_bundle(chunks_L, bundle, mc, sc, M_total=8064, K_whole=12, W_g=Wg_L, configs=[("a0", 0.0, 0.015, 0.002, 0.0, 1.0)])["a0"]
        ops_t55_m12.append(_to_cpu(op_m))
        del chunks_L, bundle, Wg_L
    del m_s11_5055
    torch.cuda.empty_cache()

    ruler_res: Dict[str, Any] = {}
    eval_list = [
        ("T50_55_MixedK12_Gsys_EnC100", apply_energy_conservation(ops_t55_m12, 1.00, 2.20) + zero_15_cpu, T_50_55),
    ] + [
        (f"Ruler_K{K_r:02d}_Gsys_EnC100", apply_energy_conservation(ops_by_K[K_r], 1.00, 2.20) + zero_15_cpu, T_50_65)
        for K_r in (16, 20, 24, 32, 48)
    ]

    for cname, ops_c, Tl_c in eval_list:
        est_B = est_params_B_58a(ops_c, D=D, base_B=1.690)
        ev = eval_40L_58a(engine, [_to_gpu(o) for o in ops_c], Tl_c, probes, ids_p, am_p, lp_list, h_ref_5065, run_socratic=True, max_new_tokens=96)
        torch.cuda.empty_cache()
        ov, tr = ev["probes"]["overall_reasoning"], ev["probes"]["trivia_trap"]
        ruler_res[cname] = {"est_B": est_B, "Full_40L": ev}
        print(
            f"\n  [{cname}] ({est_B:.3f}B @ base1.69) | ch={100*ov['choice_acc']:.1f}% t1={100*ov['top1_acc']:.1f}% "
            f"p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} | TRIV={100*tr['top1_acc']:.1f}% (p={tr['mean_prob']:.3f})",
            flush=True,
        )
        print(f"    traj: {ev['traj']}", flush=True)
        for sk, sv in ev["socratic"].items():
            print(f"    [{sk}] rep4={sv['rep4']:.3f}: {sv['text'].replace(chr(10), ' / ')[:160]}", flush=True)

    out = {
        "phase": "zt_iter60b_phase_transition_ruler_and_honest_backbone_svd_audit",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "bb_audit": bb_audit,
        "lm_svd_res": lm_svd_res,
        "svd_totals": svd_totals,
        "ruler_res": ruler_res,
    }
    _atomic_json_save(out, out_dir / "zt_iter60b_phase_transition_ruler_and_honest_backbone_svd_audit.json")
    print(f"\n[DONE] ZT-Iter 60B complete in {(time.time() - t0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
