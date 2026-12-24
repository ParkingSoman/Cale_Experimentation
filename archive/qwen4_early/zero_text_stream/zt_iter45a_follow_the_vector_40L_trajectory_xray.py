#!/usr/bin/env python3
"""ZT-Iter 45A (Mandatory 10,000x Step-Back): "Forget the Layers — Follow the Vector!" 40-Floor Trajectory Physics & Vector-Smoothing Oracle X-Ray!

Stops staring at 40 isolated MoE boxes and measures the ACTUAL journey of the thought vector `h(0) -> h(1) -> ... -> h(40)`!

Three decisive 90-second A100 experiments:
  1. **Part 1 — The Zig-Zag & Curvature X-Ray (Reasoning vs Trivia Vector Flight `L = 0..39`):**
     - Measures exact 4-lane Attention kick `Δa_L`, Shared Expert kick `Δs_L`, and MoE kick `Δm_L` (plus `co_L`) on all 18 Reasoning & 8 Trivia probes.
     - Computes **Path Tortuosity (Zig-Zag Ratio)** `sum ||Δm_L|| / ||sum Δm_L||` globally & in 2/4/8-layer windows, plus adjacent & 4-layer lookahead
       cancellation cosines `cos(Δm_L, Δm_{L+1})` and `cos(Δm_L, sum_{k=L+1..L+4} Δm_k)`!
     - Compares Reasoning vs Trivia vector physics per floor: kick norm ratio `||Δm_L|| / ||h_L||`, vector spikiness `max(|co_L|) / rms(co_L)`,
       kurtosis, turning angle, and global 40-floor trajectory effective rank!
  2. **Part 2 — Pure Vector-Smoothing Oracles (`0` Expert/Router Editing — Operate ONLY on the Vector `h(t)` and Kick `co_L`!):**
     - `O0_Teacher_35B`: Exact 35B teacher baseline.
     - `O1_ZeroMoE_BackboneOnly`: Literally `co_L = 0` on all 40 layers (`2.07B` backbone alone!).
     - `O2_UniformScale(α ∈ {0.25, 0.50, 0.75})`: Global MoE vector amplitude scaling.
     - `O3_VectorMomentum_EMA(β ∈ {0.75, 0.50, 0.35, 0.25})`: Temporal low-pass smoothing of the MoE kick across depth (`v_L = (1-β)v_{L-1} + β co_L`)!
     - `O4_VectorCoordClamp(c ∈ {4.0, 2.5, 1.5, 1.0} * rms)`: Smoothly shave sharp coordinate spikes off `co_L` (`c * tanh(co_L / c)`) — zero expert touching!
     - `O5_VectorNormClamp`: Cap violent single-floor norm spikes `||co_L||` along the path!
     - `O6_PerpKickDamp`: Damp sideways kicks perpendicular to the vector's running highway direction!
     - `O7_StrideSkip & BlockAblate`: Every-2nd MoE (`20/40`, `1x` & `2x`), Every-4th MoE (`10/40`, `1x` & `4x`), AND Leave-Out 10-layer blocks (`Zero L00–09`, `L10–19`, `L20–29`, `L30–39`)!
     - `O8_GlobalSubspace(r ∈ {64, 128, 256, 512})`: Project ALL 40 floors' `co_L` onto ONE global `r`-D tube from `0`-dreaming `S8`!
     - Automatically runs **Live Verbatim Socratic Interviews** (`Seating`, `Nerva`, `Python 7*2`, `Python [:-1]`, `Trivia`) on any oracle hitting `t1 >= 0.44` & `TRIV <= 0.25`!
  3. **Part 3 — Cross-Floor Macro-Block Smoothness Check (`w = 1, 2, 4, 8` Floors):**
     - Tests directly whether the NET cumulative MoE push `sum_{k=L}^{L+w-1} Δm_k` is smoother / more linear / lower-rank than single-layer `Δm_L`!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import DynamicCache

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

from fast_socratic_gpu_eval import _rep4_score  # noqa: E402
from frontier_smooth_oracle_xray import SOCRATIC_5_PROMPTS  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import load_engine_adaptive  # noqa: E402
from zt_iter32c_fullseq_corebpe_body_sink_dec_xray import get_core_bpe_ascii_ids  # noqa: E402
from zt_iter44a_whole_system_coupled_40L_analytic_dD_and_drift_heal import build_s8_uncond_wgraph  # noqa: E402


def _eff_rank_from_svals(s: torch.Tensor) -> Tuple[float, int]:
    p = (s.double().pow(2))
    tot = float(p.sum().item())
    if tot <= 1e-24:
        return 0.0, 0
    p = p / tot
    ent = float(-(p.clamp_min(1e-30) * p.clamp_min(1e-30).log()).sum().item())
    cs = torch.cumsum(p, dim=0)
    r90 = int((cs < 0.90).sum().item()) + 1
    return round(float(np.exp(ent)), 1), r90


@torch.no_grad()
def run_vector_oracle(
    engine: Any,
    probes: List[Dict[str, Any]],
    ids_p: torch.Tensor,
    am_p: torch.Tensor,
    lp_list: List[int],
    kick_fn: Callable[[int, torch.Tensor, torch.Tensor, Dict[str, Any]], torch.Tensor],
    run_socratic: bool = False,
    max_new_tokens: int = 80,
) -> Dict[str, Any]:
    """Run exact 35B forward with ONLY a pure vector-space transform `kick_fn(L, co_f, hm_f, state) -> co_new`!"""
    dev, R, D, HC, tok = engine.device, engine.R, engine.D, engine.HC, engine.tokenizer
    Bp, Tp = int(ids_p.shape[0]), int(ids_p.shape[1])
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
    state: Dict[str, Any] = {}
    for L in range(R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
        a_in, ha, ai = layer.attn_hyper_connection(hp)
        ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        m_in, hm, mi = layer.mlp_hyper_connection(hpa)
        mf = m_in.reshape(-1, D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
        co_mod = kick_fn(L, co.float(), m_in.reshape(-1, D).float(), state).to(engine.dtype)
        hp = hm + ((co_mod + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)

    h_fin = engine.final_mixer(hp)
    logits = F.linear(h_fin, engine.lm_head_weight).float()
    last_logits = torch.stack([logits[i, lp_list[i]] for i in range(Bp)], dim=0).cpu()
    res: Dict[str, Any] = {"probes": score_variant_logits(last_logits, probes, tok)["summary"]}

    if run_socratic:
        eos_set = {int(engine.text_cfg.eos_token_id)}
        for s_tok in ("<|im_end|>", "<|endoftext|>"):
            tid = tok.convert_tokens_to_ids(s_tok)
            if isinstance(tid, int) and tid >= 0:
                eos_set.add(tid)
        soc_out: Dict[str, Any] = {}
        for sname, sprompt in SOCRATIC_5_PROMPTS:
            pids = tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": sprompt}]), add_special_tokens=False)
            cache = DynamicCache(config=engine.text_cfg)
            cur_ids = torch.tensor([pids], dtype=torch.long, device=dev)
            hist = list(pids)
            gen_ids: List[int] = []
            for step in range(max_new_tokens):
                T_cur = int(cur_ids.shape[1])
                am_s = torch.ones((1, len(hist)), dtype=torch.long, device=dev)
                pe_s, idx_s, conv_s = engine._make_pos_and_masks(cur_ids, am_s, cache=cache)
                h = engine.embed_tokens(cur_ids).repeat(1, 1, HC)
                p2 = None if step == 0 else torch.tensor([[hist[-3] if len(hist) >= 3 else hist[-2], hist[-2]]], dtype=torch.long, device=dev)
                st_s: Dict[str, Any] = {}
                for L in range(R):
                    layer = engine.layers[L]
                    if L == 1 and engine.ple_absorber is not None:
                        h = h + engine.ple_absorber(cur_ids, h, engine.embed_tokens.weight, prev_two_ids=p2).to(engine.dtype)
                    a_in, ha, ai = layer.attn_hyper_connection(h)
                    ao = layer.linear_attn(a_in, cache=cache, attention_mask=conv_s) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_s, attention_mask=idx_s, cache=cache)[0]
                    hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
                    m_in, hm, mi = layer.mlp_hyper_connection(hpa)
                    mf = m_in.reshape(-1, D)
                    sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                    co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
                    co_mod = kick_fn(L, co.float(), mf.float(), st_s).to(engine.dtype)
                    h = hm + ((co_mod + sh_o).view(1, T_cur, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
                lg = F.linear(engine.final_mixer(h)[:, -1, :], engine.lm_head_weight).float()
                nxt = int(lg[0].argmax().item())
                if nxt in eos_set:
                    break
                gen_ids.append(nxt)
                hist.append(nxt)
                cur_ids = torch.tensor([[nxt]], dtype=torch.long, device=dev)
            txt = tok.decode(gen_ids, skip_special_tokens=True).strip()
            soc_out[sname] = {"text": txt, "rep4": round(_rep4_score(txt), 4), "n_tok": len(gen_ids)}
        res["socratic"] = soc_out
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        print("[zt_iter45a SMOKE PASS] Syntax & imports verified OK!")
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = []
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        lp_list.append(len(s) - 1)

    # =========================================================================
    # PART 1: THE 40-FLOOR VECTOR FLIGHT X-RAY (ZIG-ZAG, CANCELLATION, REAS vs TRIV!)
    # =========================================================================
    print("\n=== [PART 1: FOLLOW THE VECTOR — 40-FLOOR ZIG-ZAG, CANCELLATION & REAS vs TRIV TRAJECTORY X-RAY] ===", flush=True)
    H_dec = torch.empty((R + 1, Bp, HC * D), dtype=torch.float32)       # exact 4-lane vector at DEC pos across L=0..40
    Da_dec = torch.empty((R, Bp, HC * D), dtype=torch.float32)          # Attention kick on 4-lane highway
    Ds_dec = torch.empty((R, Bp, HC * D), dtype=torch.float32)          # Shared expert kick on 4-lane highway
    Dm_dec = torch.empty((R, Bp, HC * D), dtype=torch.float32)          # 256-expert MoE kick on 4-lane highway
    Co_dec = torch.empty((R, Bp, D), dtype=torch.float32)               # raw MoE output `co_L` at DEC
    Sh_dec = torch.empty((R, Bp, D), dtype=torch.float32)               # raw shared output `sh_L` at DEC
    Min_dec = torch.empty((R, Bp, D), dtype=torch.float32)              # `m_in` entering MoE at DEC

    # Also capture BODY tokens (first 256 body tokens across the 18 reasoning probes!)
    body_pairs = [(i, t) for i in range(18) for t in range(1, lp_list[i])][:256]
    Nb_p = len(body_pairs)
    b_i = torch.tensor([p[0] for p in body_pairs], dtype=torch.long, device=dev)
    b_t = torch.tensor([p[1] for p in body_pairs], dtype=torch.long, device=dev)
    d_i = torch.arange(Bp, device=dev)
    d_t = torch.tensor(lp_list, dtype=torch.long, device=dev)

    Dm_body = torch.empty((R, Nb_p, HC * D), dtype=torch.float32)
    Co_body = torch.empty((R, Nb_p, D), dtype=torch.float32)
    Min_body = torch.empty((R, Nb_p, D), dtype=torch.float32)

    with torch.no_grad():
        pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
        hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
        H_dec[0] = hp[d_i, d_t].float().cpu()
        for L in range(R):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(hp)
            ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            da_4 = (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            hpa = ha + da_4
            m_in, hm, mi = layer.mlp_hyper_connection(hpa)
            mf = m_in.reshape(-1, D)
            sh_o = (F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)).view(Bp, Tp, D)
            co_o, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
            co_o = co_o.view(Bp, Tp, D)
            ds_4 = (sh_o.unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            dm_4 = (co_o.unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            hp = hm + ds_4 + dm_4

            H_dec[L + 1] = hp[d_i, d_t].float().cpu()
            Da_dec[L] = da_4[d_i, d_t].float().cpu()
            Ds_dec[L] = ds_4[d_i, d_t].float().cpu()
            Dm_dec[L] = dm_4[d_i, d_t].float().cpu()
            Co_dec[L] = co_o[d_i, d_t].float().cpu()
            Sh_dec[L] = sh_o[d_i, d_t].float().cpu()
            Min_dec[L] = m_in[d_i, d_t].float().cpu()

            Dm_body[L] = dm_4[b_i, b_t].float().cpu()
            Co_body[L] = co_o[b_i, b_t].float().cpu()
            Min_body[L] = m_in[b_i, b_t].float().cpu()
        del hp

    def _tortuosity(K_seq: torch.Tensor) -> float:
        # K_seq: [W, N, dim] -> mean over N of (sum_w ||k_w||) / ||sum_w k_w||
        arc = K_seq.norm(dim=-1).sum(dim=0)
        net = K_seq.sum(dim=0).norm(dim=-1).clamp_min(1e-6)
        return round(float((arc / net).mean().item()), 3)

    def _adj_cos(K_seq: torch.Tensor) -> float:
        return round(float(F.cosine_similarity(K_seq[:-1], K_seq[1:], dim=-1).mean().item()), 4)

    def _lookahead_cos(K_seq: torch.Tensor, w: int = 4) -> float:
        cs = []
        for L in range(int(K_seq.shape[0]) - w):
            fut = K_seq[L + 1 : L + 1 + w].sum(dim=0)
            cs.append(float(F.cosine_similarity(K_seq[L], fut, dim=-1).mean().item()))
        return round(float(np.mean(cs)), 4)

    # Slices: ReasDec = [:18], TrivDec = [18:]
    zig_res = {
        "ReasDec_40L_tortuosity": {"MoE_4L": _tortuosity(Dm_dec[:, :18]), "MoE_co": _tortuosity(Co_dec[:, :18]), "Attn_4L": _tortuosity(Da_dec[:, :18]), "Shared_4L": _tortuosity(Ds_dec[:, :18])},
        "TrivDec_40L_tortuosity": {"MoE_4L": _tortuosity(Dm_dec[:, 18:]), "MoE_co": _tortuosity(Co_dec[:, 18:]), "Attn_4L": _tortuosity(Da_dec[:, 18:]), "Shared_4L": _tortuosity(Ds_dec[:, 18:])},
        "ReasBody_40L_tortuosity": {"MoE_4L": _tortuosity(Dm_body), "MoE_co": _tortuosity(Co_body)},
        "MoE_window_tortuosity_ReasDec": {
            "w2": round(float(np.mean([_tortuosity(Dm_dec[L : L + 2, :18]) for L in range(0, 40, 2)])), 3),
            "w4": round(float(np.mean([_tortuosity(Dm_dec[L : L + 4, :18]) for L in range(0, 40, 4)])), 3),
            "w8": round(float(np.mean([_tortuosity(Dm_dec[L : L + 8, :18]) for L in range(0, 40, 8)])), 3),
            "L00_09": _tortuosity(Dm_dec[0:10, :18]),
            "L10_19": _tortuosity(Dm_dec[10:20, :18]),
            "L20_29": _tortuosity(Dm_dec[20:30, :18]),
            "L30_39": _tortuosity(Dm_dec[30:40, :18]),
        },
        "cancellation_cos": {
            "ReasDec_adj": _adj_cos(Dm_dec[:, :18]), "ReasDec_fut4": _lookahead_cos(Dm_dec[:, :18], 4),
            "TrivDec_adj": _adj_cos(Dm_dec[:, 18:]), "TrivDec_fut4": _lookahead_cos(Dm_dec[:, 18:], 4),
            "ReasBody_adj": _adj_cos(Dm_body),       "ReasBody_fut4": _lookahead_cos(Dm_body, 4),
            "ReasDec_co_adj": _adj_cos(Co_dec[:, :18]), "TrivDec_co_adj": _adj_cos(Co_dec[:, 18:]),
        },
    }
    print(f"  [Tortuosity 40L (1.0=straight, 6.3=random walk)] ReasDec={zig_res['ReasDec_40L_tortuosity']} | TrivDec={zig_res['TrivDec_40L_tortuosity']} | ReasBody={zig_res['ReasBody_40L_tortuosity']}", flush=True)
    print(f"  [Window Tortuosity ReasDec] {zig_res['MoE_window_tortuosity_ReasDec']}", flush=True)
    print(f"  [Cancellation Cos (<0 = actively canceling!)] {zig_res['cancellation_cos']}", flush=True)

    # Per-floor Reasoning vs Trivia vector signature (`L = 0..39`, summarized in 4 bands + peak layers!)
    def _kurt_spike(X: torch.Tensor) -> Tuple[float, float]:
        # X: [N, D]
        rms = X.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
        u = X / rms
        peak = float(u.abs().max(dim=-1).values.mean().item())
        kurt = float(u.pow(4).mean(dim=-1).mean().item())
        return round(peak, 2), round(kurt, 1)

    floor_sig = []
    for L in range(R):
        r_ratio = float((Dm_dec[L, :18].norm(dim=-1) / H_dec[L, :18].norm(dim=-1).clamp_min(1e-6)).mean().item())
        t_ratio = float((Dm_dec[L, 18:].norm(dim=-1) / H_dec[L, 18:].norm(dim=-1).clamp_min(1e-6)).mean().item())
        r_m2s = float((Co_dec[L, :18].norm(dim=-1) / Sh_dec[L, :18].norm(dim=-1).clamp_min(1e-6)).mean().item())
        t_m2s = float((Co_dec[L, 18:].norm(dim=-1) / Sh_dec[L, 18:].norm(dim=-1).clamp_min(1e-6)).mean().item())
        rp, rk = _kurt_spike(Co_dec[L, :18])
        tp, tk = _kurt_spike(Co_dec[L, 18:])
        h_step_cos = float(F.cosine_similarity(H_dec[L, :18], H_dec[L + 1, :18], dim=-1).mean().item())
        dm_h_cos = float(F.cosine_similarity(Dm_dec[L, :18], H_dec[L, :18], dim=-1).mean().item())
        floor_sig.append({
            "L": L, "r_kick": round(r_ratio, 3), "t_kick": round(t_ratio, 3),
            "r_m2s": round(r_m2s, 2), "t_m2s": round(t_m2s, 2),
            "r_peak": rp, "t_peak": tp, "r_kurt": rk, "t_kurt": tk,
            "h_step_cos": round(h_step_cos, 3), "dm_h_cos": round(dm_h_cos, 3),
        })
    print("  [Per-Floor Vector Signature (every 4th floor + L39)]:", flush=True)
    for row in [floor_sig[i] for i in (0, 2, 4, 8, 12, 16, 20, 24, 28, 32, 36, 39)]:
        print(
            f"    L{row['L']:02d}: kick/h(R={row['r_kick']:.3f} T={row['t_kick']:.3f}) | MoE/Sh(R={row['r_m2s']:.2f} T={row['t_m2s']:.2f}) "
            f"| spike(R={row['r_peak']:.1f}/k={row['r_kurt']:.0f} T={row['t_peak']:.1f}/k={row['t_kurt']:.0f}) "
            f"| step_cos={row['h_step_cos']:.3f} dm_h_cos={row['dm_h_cos']:+.3f}",
            flush=True,
        )

    # Global 40-Floor Trajectory Subspace Rank (across ALL 40 floors combined!)
    s_co_all = torch.linalg.svdvals(Co_body.reshape(-1, D).to(dev)).cpu()
    s_co_dec = torch.linalg.svdvals(Co_dec[:, :18].reshape(-1, D).to(dev)).cpu()
    s_co_per_tok = [float(_eff_rank_from_svals(torch.linalg.svdvals(Co_dec[:, i, :].to(dev)).cpu())[0]) for i in range(18)]
    s_h_per_tok = [float(_eff_rank_from_svals(torch.linalg.svdvals(H_dec[:, i, :].view(R + 1, HC, D).mean(1).to(dev)).cpu())[0]) for i in range(18)]
    rank_res = {
        "Co_body_all40L_eff_r90": _eff_rank_from_svals(s_co_all),
        "Co_dec_all40L_eff_r90": _eff_rank_from_svals(s_co_dec),
        "Co_single_token_40L_eff_mean": round(float(np.mean(s_co_per_tok)), 2),
        "H_single_token_41L_eff_mean": round(float(np.mean(s_h_per_tok)), 2),
    }
    print(f"  [Global 40L Trajectory Rank] {rank_res}", flush=True)

    # Build 0-dreaming global MoE subspace `U_s8` (`[D, 512]`) from `S8_UncondWGraph` for `O8_GlobalSubspace`!
    core_ids = get_core_bpe_ascii_ids(tok, max_id=16384)
    ids_s8, _ = build_s8_uncond_wgraph(engine.embed_tokens.weight.data, engine.lm_head_weight.data, tok, core_ids, n_seqs=32, seq_len=40, seed=451)
    C_co_s8 = torch.zeros((D, D), dtype=torch.float64, device=dev)
    with torch.no_grad():
        bi = ids_s8.to(dev)
        ba = torch.ones_like(bi)
        pe_s, idx_s, conv_s = engine._make_pos_and_masks(bi, ba, cache=None)
        hs = engine.embed_tokens(bi).repeat(1, 1, HC)
        for L in range(R):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hs = hs + engine.ple_absorber(bi, hs, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(hs)
            ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_s) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_s, attention_mask=idx_s, cache=None)[0]
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            m_in, hm, mi = layer.mlp_hyper_connection(hpa)
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            co_o, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
            co_body_s8 = co_o.view(32, 40, D)[:, 1:, :].reshape(-1, D).double()
            C_co_s8.add_(co_body_s8.T @ co_body_s8)
            hs = hm + ((co_o + sh_o).view(32, 40, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        ev_u, V_u = torch.linalg.eigh(0.5 * (C_co_s8 + C_co_s8.T))
        U_s8_512 = V_u[:, -512:].flip(1).float().contiguous()
        del hs, bi, ba, C_co_s8, ev_u, V_u

    # =========================================================================
    # PART 2: PURE VECTOR-SMOOTHING ORACLES (`0` EXPERT/ROUTER EDITING!)
    # =========================================================================
    print("\n=== [PART 2: PURE VECTOR-SMOOTHING ORACLES (`0` EXPERT EDITING — OPERATE ONLY ON VECTOR `h(t)` & `co_L`!)] ===", flush=True)

    def _make_ema(beta: float, renorm: bool = False) -> Callable:
        def _fn(L: int, co: torch.Tensor, x: torch.Tensor, st: Dict[str, Any]) -> torch.Tensor:
            if "v" not in st:
                st["v"] = co.clone()
                return co
            v_new = (1.0 - beta) * st["v"] + beta * co
            st["v"] = v_new
            if renorm:
                v_new = v_new * (co.norm(dim=-1, keepdim=True) / v_new.norm(dim=-1, keepdim=True).clamp_min(1e-6))
            return v_new
        return _fn

    def _make_coord_clamp(c_mult: float, renorm: bool = False) -> Callable:
        def _fn(L: int, co: torch.Tensor, x: torch.Tensor, st: Dict[str, Any]) -> torch.Tensor:
            c = c_mult * co.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
            out = c * torch.tanh(co / c)
            if renorm:
                out = out * (co.norm(dim=-1, keepdim=True) / out.norm(dim=-1, keepdim=True).clamp_min(1e-6))
            return out
        return _fn

    def _make_perp_damp(lam_perp: float) -> Callable:
        def _fn(L: int, co: torch.Tensor, x: torch.Tensor, st: Dict[str, Any]) -> torch.Tensor:
            if "v" not in st:
                st["v"] = co.clone()
                return co
            u = st["v"] / st["v"].norm(dim=-1, keepdim=True).clamp_min(1e-6)
            par = (co * u).sum(dim=-1, keepdim=True) * u
            perp = co - par
            out = par + lam_perp * perp
            st["v"] = 0.5 * st["v"] + 0.5 * out
            return out
        return _fn

    def _make_subspace(r: int) -> Callable:
        Ur = U_s8_512[:, :r]
        def _fn(L: int, co: torch.Tensor, x: torch.Tensor, st: Dict[str, Any]) -> torch.Tensor:
            return (co @ Ur) @ Ur.T
        return _fn

    oracles: List[Tuple[str, Callable]] = [
        ("O0_Teacher_35B", lambda L, co, x, st: co),
        ("O1_ZeroMoE_BackboneOnly_2.07B", lambda L, co, x, st: torch.zeros_like(co)),
        ("O2a_ScaleMoE_0.50", lambda L, co, x, st: 0.50 * co),
        ("O2b_ScaleMoE_0.75", lambda L, co, x, st: 0.75 * co),
        ("O3a_VecEMA_b0.70", _make_ema(0.70, False)),
        ("O3b_VecEMA_b0.50", _make_ema(0.50, False)),
        ("O3c_VecEMA_b0.50_Renorm", _make_ema(0.50, True)),
        ("O3d_VecEMA_b0.30_Renorm", _make_ema(0.30, True)),
        ("O4a_CoordSpikeClamp_3.0rms", _make_coord_clamp(3.0, False)),
        ("O4b_CoordSpikeClamp_2.0rms", _make_coord_clamp(2.0, False)),
        ("O4c_CoordSpikeClamp_1.5rms", _make_coord_clamp(1.5, False)),
        ("O4d_CoordSpikeClamp_1.5rms_Renorm", _make_coord_clamp(1.5, True)),
        ("O4e_CoordSpikeClamp_1.0rms_Renorm", _make_coord_clamp(1.0, True)),
        ("O6a_PerpKickDamp_0.50", _make_perp_damp(0.50)),
        ("O6b_PerpKickDamp_0.25", _make_perp_damp(0.25)),
        ("O7a_Stride2_Even_1x (20/40)", lambda L, co, x, st: co if (L % 2 == 0) else torch.zeros_like(co)),
        ("O7b_Stride2_Even_2x (20/40)", lambda L, co, x, st: (2.0 * co) if (L % 2 == 0) else torch.zeros_like(co)),
        ("O7c_Stride2_Odd_1x  (20/40)", lambda L, co, x, st: co if (L % 2 == 1) else torch.zeros_like(co)),
        ("O7d_Stride4_1x      (10/40)", lambda L, co, x, st: co if (L % 4 == 0) else torch.zeros_like(co)),
        ("O7e_Stride4_2x      (10/40)", lambda L, co, x, st: (2.0 * co) if (L % 4 == 0) else torch.zeros_like(co)),
        ("O7f_Zero_L00_09", lambda L, co, x, st: torch.zeros_like(co) if L < 10 else co),
        ("O7g_Zero_L10_19", lambda L, co, x, st: torch.zeros_like(co) if (10 <= L < 20) else co),
        ("O7h_Zero_L20_29", lambda L, co, x, st: torch.zeros_like(co) if (20 <= L < 30) else co),
        ("O7i_Zero_L30_39", lambda L, co, x, st: torch.zeros_like(co) if L >= 30 else co),
        ("O7j_Zero_L20_39 (Only L00-19)", lambda L, co, x, st: torch.zeros_like(co) if L >= 20 else co),
        ("O7k_Zero_L00_19 (Only L20-39)", lambda L, co, x, st: torch.zeros_like(co) if L < 20 else co),
        ("O8a_GlobalSubspace_r128", _make_subspace(128)),
        ("O8b_GlobalSubspace_r256", _make_subspace(256)),
        ("O8c_GlobalSubspace_r512", _make_subspace(512)),
    ]

    oracle_res: Dict[str, Any] = {}
    for oname, fn in oracles:
        r = run_vector_oracle(engine, probes, ids_p, am_p, lp_list, fn, run_socratic=False)
        ov, tv = r["probes"]["overall_reasoning"], r["probes"]["trivia_trap"]
        de, cf, cs = r["probes"]["deduction"], r["probes"]["counterfactual"], r["probes"]["code_state"]
        print(
            f"  [{oname:34s}] REAS: ch={ov['choice_acc']:.3f} t1={ov['top1_acc']:.3f} p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} "
            f"(D={de['top1_acc']:.2f} C={cf['top1_acc']:.2f} S={cs['top1_acc']:.2f}) | TRIV={tv['top1_acc']:.3f}(p={tv['mean_prob']:.3f})",
            flush=True,
        )
        # Auto-interview any vector oracle achieving real reasoning + trivia wipe!
        if oname != "O0_Teacher_35B" and float(ov["top1_acc"]) >= 0.44 and float(tv["top1_acc"]) <= 0.25:
            r_soc = run_vector_oracle(engine, probes, ids_p, am_p, lp_list, fn, run_socratic=True, max_new_tokens=72)
            r["socratic"] = r_soc["socratic"]
            for sname, sd in r["socratic"].items():
                print(f"    [{oname} | {sname:12s} rep4={sd['rep4']:.2f}] -> {sd['text'][:210]!r}", flush=True)
        oracle_res[oname] = r

    # =========================================================================
    # PART 3: CROSS-FLOOR MACRO-BLOCK SMOOTHNESS CHECK (w = 1, 2, 4, 8 FLOORS!)
    # =========================================================================
    print("\n=== [PART 3: DOES THE NET MACRO-BLOCK PUSH `sum_{k=L..L+w-1} Δm_k` BECOME MORE LINEAR THAN SINGLE LAYERS?] ===", flush=True)
    # Using unseen `Min_body[L]` -> `Dm_body[L..L+w-1].sum(0)` (exact ridge-CV linear R² across 256 unseen body tokens, split 192/64!)
    macro_res: Dict[str, Any] = {}
    for w in (1, 2, 4, 8):
        r2s_lin = []
        torts = []
        for L in range(0, R, w):
            X_tr = Min_body[L, :192].to(dev)
            X_te = Min_body[L, 192:].to(dev)
            Y_tr = Co_body[L : L + w, :192].sum(dim=0).to(dev)
            Y_te = Co_body[L : L + w, 192:].sum(dim=0).to(dev)
            torts.append(_tortuosity(Co_body[L : L + w]))
            # Centered ridge linear fit `X_tr -> Y_tr` evaluated strictly out-of-sample on `X_te -> Y_te`!
            xm, ym = X_tr.mean(0, keepdim=True), Y_tr.mean(0, keepdim=True)
            Xc, Yc = (X_tr - xm).double(), (Y_tr - ym).double()
            A = Xc.T @ Xc + (0.5 * float(torch.trace(Xc.T @ Xc).item()) / D) * torch.eye(D, dtype=torch.float64, device=dev)
            W = torch.linalg.solve(A, Xc.T @ Yc).float()
            Yp = ym + (X_te - xm) @ W
            r2 = 1.0 - float((Y_te - Yp).pow(2).sum().item() / (Y_te - Y_te.mean(0, keepdim=True)).pow(2).sum().clamp_min(1e-8).item())
            r2s_lin.append(r2)
        macro_res[f"w{w}"] = {"mean_oos_linear_r2": round(float(np.mean(r2s_lin)), 4), "mean_tortuosity": round(float(np.mean(torts)), 3)}
        print(f"  [Macro window w={w}] mean out-of-sample linear R² = {macro_res[f'w{w}']['mean_oos_linear_r2']:+.4f} | mean tortuosity = {macro_res[f'w{w}']['mean_tortuosity']:.3f}", flush=True)

    out_p = out_dir / "zt_iter45a_follow_the_vector_40L_trajectory_xray.json"
    _atomic_json_save(
        {
            "phase": "zt_iter45a_follow_the_vector_40L_trajectory_xray",
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "zig_res": zig_res,
            "floor_sig": floor_sig,
            "rank_res": rank_res,
            "oracle_res": oracle_res,
            "macro_res": macro_res,
        },
        out_p,
    )
    print(f"\n[zt_iter45a] COMPLETE in {(time.time()-t0)/60:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
