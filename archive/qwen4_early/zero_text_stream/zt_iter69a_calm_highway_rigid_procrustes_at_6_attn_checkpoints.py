#!/usr/bin/env python3
"""ZT-Iter 69A: **CALM 60-SECOND VECTOR FORK — RIGID ORTHOGONAL PROCRUSTES ALIGNMENT (`Q_L^T Q_L = I`, `0.029B`) ON THE 4-LANE RESIDUAL HIGHWAY AT QWEN4'S 6 FULL-ATTENTION CHECKPOINTS (`L02, L06, L10, L14, L18, L22, L24`, 100% ZERO VOCAB WORD-SALAD, `0` MoE MUTATION, `0` SGD)!**

One calm, clean geometric question — zero frantic sweeps, zero vocab word-salad, zero ΔD / W_lin / W_route:
  - Loads our 100%-zero-word-salad base core (`G3_FramEmb_SubCUR_EnC100` from `/content/cache/zt_iter68a_best_40L_ops.pt`, built solely from continuous `W_emb` eigen-flows `E_framed`).
  - Places rigid Orthogonal Procrustes rotations `Q_L ∈ O(2048)` (+ 1 scalar length scale `s_L`) directly on the 4-lane residual highway `hp [B, T, 4, 2048]` right before Qwen4's 6 Full-Attention checkpoints (`after L02, L06, L10, L14, L18, L22`) + `after L24` entering the readout tail `L25–39`.
  - Runs 4 crisp scientific tests:
    1. `H0_Base_NoAlign`: Untouched `G3_FramEmb_SubCUR` (`L24 = 0.55, dc = 0.41`).
    2. `H1_ScalarLenOnly`: 7 scalars `s_L` only (`Q_L = I`, `0.000B`) — isolates length deflation vs. angular tilt.
    3. `H2_RigidQ_Shared_Eframed` (`+ H2b_NoScale` & `H2c_4LaneQ`): Sequential coupled rigid Procrustes computed strictly from 0-word-salad continuous `W_emb` flows `E_framed` (`0.029B` total).
    4. `DIAG_READONLY_OracleRigidQ_Ceiling`: Read-only diagnostic ceiling fitting rigid `Q_L` on unseen trajectories — cleanly forks in 60 seconds between static global tilt (`Q_L`) vs. direction-dependent spherical rotation (`h -> Rotate(h)`).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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

from frontier_smooth_oracle_xray import SOCRATIC_5_PROMPTS, eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter43b_40L_silu_voronoi_stein_socratic_breakthrough import _rep4_score  # noqa: E402
from zt_iter58a_full256_subexpert_cur_and_indsilu_only_2p94B import eval_subcur_op  # noqa: E402
from zt_iter68a_zero_word_salad_pure_geometry_perm_merge_and_embflow_2p93B import (  # noqa: E402
    OPS_68A_CACHE,
    build_continuous_wemb_eigen_flows,
    capture_continuous_flow_traj,
)

CHECKPOINTS = (2, 6, 10, 14, 18, 22, 24)
IMMUTABLE_69A_SNAP = Path("/content/cache/RCM_PURE_GEOM_VERIFIED_UNTOUCHED_69A.pt")


@torch.no_grad()
def fit_rigid_procrustes_4lane(
    H_core: torch.Tensor,         # [N, HC, D] fp32
    H_ora: torch.Tensor,          # [N, HC, D] fp32
    per_lane: bool = False,
    weights: Optional[torch.Tensor] = None,  # [N] optional token weights
    use_scale: bool = True,
) -> Dict[str, Any]:
    """Exact closed-form Orthogonal Procrustes `Q^T Q = I` + scalar length scale `s` on the 4-lane highway!"""
    N, HC, D = H_core.shape
    dev = H_core.device
    w = torch.ones((N, 1), dtype=torch.float64, device=dev) if weights is None else weights.double().reshape(N, 1)

    if not per_lane:
        Xc = (H_core.double() * w.sqrt().unsqueeze(-1)).reshape(N * HC, D)
        Xo = (H_ora.double() * w.sqrt().unsqueeze(-1)).reshape(N * HC, D)
        M = Xc.T @ Xo
        U, _, Vh = torch.linalg.svd(M, full_matrices=False)
        Q = (U @ Vh).to(torch.bfloat16)  # [D, D] exact orthogonal (`Q^T Q = I`)!
        if use_scale:
            sc = float(torch.median(H_ora.float().norm(dim=-1) / H_core.float().norm(dim=-1).clamp_min(1e-6)).item())
            sc = min(1.35, max(0.75, sc))
        else:
            sc = 1.0
        # Verify orthogonality & pre/post cosine:
        H_al = (H_core.float() @ Q.float()) * sc
        cos_pre = float(F.cosine_similarity(H_core.float().reshape(1, -1), H_ora.float().reshape(1, -1)).item())
        cos_post = float(F.cosine_similarity(H_al.reshape(1, -1), H_ora.float().reshape(1, -1)).item())
        return {"per_lane": False, "Q": Q, "scale": sc, "cos_pre": round(cos_pre, 4), "cos_post": round(cos_post, 4)}
    else:
        Qs = []
        scs = []
        H_al = torch.empty_like(H_core.float())
        for c in range(HC):
            Xc = H_core[:, c, :].double() * w.sqrt()
            Xo = H_ora[:, c, :].double() * w.sqrt()
            U, _, Vh = torch.linalg.svd(Xc.T @ Xo, full_matrices=False)
            Qc = (U @ Vh).to(torch.bfloat16)
            sc_c = float(torch.median(H_ora[:, c, :].float().norm(dim=-1) / H_core[:, c, :].float().norm(dim=-1).clamp_min(1e-6)).item()) if use_scale else 1.0
            sc_c = min(1.35, max(0.75, sc_c))
            Qs.append(Qc)
            scs.append(sc_c)
            H_al[:, c, :] = (H_core[:, c, :].float() @ Qc.float()) * sc_c
        cos_pre = float(F.cosine_similarity(H_core.float().reshape(1, -1), H_ora.float().reshape(1, -1)).item())
        cos_post = float(F.cosine_similarity(H_al.reshape(1, -1), H_ora.float().reshape(1, -1)).item())
        return {"per_lane": True, "Q": torch.stack(Qs, dim=0), "scale": scs, "cos_pre": round(cos_pre, 4), "cos_post": round(cos_post, 4)}


@torch.no_grad()
def apply_highway_align(hp: torch.Tensor, align: Optional[Dict[str, Any]], HC: int, D: int) -> torch.Tensor:
    """Apply rigid orthogonal rotation + scalar scale directly to 4-lane highway `hp [B, T, HC*D]`!"""
    if align is None:
        return hp
    B, T, _ = hp.shape
    h4 = hp.view(B, T, HC, D)
    if align.get("scalar_only", False):
        return (h4.float() * float(align["scale"])).to(hp.dtype).reshape(B, T, HC * D)
    if not align["per_lane"]:
        Q = align["Q"].to(hp.device, dtype=hp.dtype)
        sc = float(align["scale"])
        h_rot = torch.matmul(h4, Q)
        return (h_rot.float() * sc).to(hp.dtype).reshape(B, T, HC * D)
    else:
        Qs = align["Q"].to(hp.device, dtype=hp.dtype)  # [HC, D, D]
        scs = align["scale"]
        out = torch.empty_like(h4)
        for c in range(HC):
            out[:, :, c, :] = (torch.matmul(h4[:, :, c, :], Qs[c]).float() * float(scs[c])).to(hp.dtype)
        return out.reshape(B, T, HC * D)


@torch.no_grad()
def fit_sequential_highway_alignments(
    engine: Any,
    ops_40_gpu: List[Dict[str, Any]],
    T_list: List[float],
    mc_list: List[float],
    sc_list: List[float],
    E_cal: torch.Tensor,          # [B, T, D] bf16 (either 0-word-salad E_framed OR read-only diagnostic!)
    dec_pos: int,
    checkpoints: Tuple[int, ...] = CHECKPOINTS,
    per_lane: bool = False,
    use_scale: bool = True,
    scalar_only: bool = False,
    ids_cal_opt: Optional[torch.Tensor] = None,
    am_cal_opt: Optional[torch.Tensor] = None,
) -> Dict[int, Dict[str, Any]]:
    """Sequentially propagate BOTH Oracle and Core on `E_cal`; at each checkpoint `L ∈ checkpoints`, fit rigid `(Q_L, s_L)` and APPLY IT before continuing to `L+1`!"""
    D, HC, dev = engine.D, engine.HC, engine.device
    B, T, _ = E_cal.shape
    bs = 32
    ids_d = torch.zeros((B, T), dtype=torch.long, device=dev) if ids_cal_opt is None else ids_cal_opt.to(dev)
    am_d = torch.ones((B, T), dtype=torch.long, device=dev) if am_cal_opt is None else am_cal_opt.to(dev)

    h_ora = [E_cal[b0 : b0 + bs].to(dev).repeat(1, 1, HC).cpu() for b0 in range(0, B, bs)]
    h_cor = [x.clone() for x in h_ora]
    align_map: Dict[int, Dict[str, Any]] = {}
    max_ckpt = max(checkpoints)

    for L in range(max_ckpt + 1):
        layer = engine.layers[L]
        rw_f = layer.mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        op_L = ops_40_gpu[L]
        Tv, mc, sc = float(T_list[L]), float(mc_list[L]), float(sc_list[L])

        for idx_b, b0 in enumerate(range(0, B, bs)):
            b1 = min(b0 + bs, B)
            nb = b1 - b0
            pe_b, idx_m, conv_m = engine._make_pos_and_masks(ids_d[b0:b1], am_d[b0:b1], cache=None)

            # 1. Step Oracle:
            ho = h_ora[idx_b].to(dev)
            if L == 1 and ids_cal_opt is not None and engine.ple_absorber is not None:
                ho = ho + engine.ple_absorber(ids_d[b0:b1], ho, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(ho)
            ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_b, attention_mask=idx_m, cache=None)[0]
            m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            co = eval_chunks_mode(chunks_L, mf.float(), rw_f, "soft", Tv, mc if mc > 0.0 else None, sc).to(engine.dtype)
            h_ora[idx_b] = (hm + ((co + sh_o).view(nb, T, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)).cpu()
            del ho, a_in, ha, ai, ao, m_in, hm, mi, mf, sh_o, co

            # 2. Step Core:
            hc = h_cor[idx_b].to(dev)
            if L == 1 and ids_cal_opt is not None and engine.ple_absorber is not None:
                hc = hc + engine.ple_absorber(ids_d[b0:b1], hc, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(hc)
            ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_b, attention_mask=idx_m, cache=None)[0]
            m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            if op_L.get("is_zero", False):
                co = torch.zeros_like(mf)
            else:
                px = router_probs_any(mf.float(), rw_f, Tv)
                co = eval_subcur_op(mf.float(), px, op_L).to(engine.dtype)
            h_cor[idx_b] = (hm + ((co + sh_o).view(nb, T, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)).cpu()
            del hc, a_in, ha, ai, ao, m_in, hm, mi, mf, sh_o, co
        del chunks_L

        if L in checkpoints:
            Ho_all = torch.cat(h_ora, dim=0).view(B, T, HC, D)
            Hc_all = torch.cat(h_cor, dim=0).view(B, T, HC, D)
            # Use valid non-pad positions; give structural `dec_pos` and BOS (`pos 0`) 2× weight (still 0 vocab words!):
            mask_v = am_d.cpu() > 0
            w_tok = torch.ones((B, T), dtype=torch.float32)
            w_tok[:, 0] = 2.0
            if 0 <= dec_pos < T:
                w_tok[:, dec_pos] = 2.5
            Ho_f = Ho_all[mask_v].to(dev).float()
            Hc_f = Hc_all[mask_v].to(dev).float()
            wf = w_tok[mask_v].to(dev)
            if scalar_only:
                sc_v = float(torch.median(Ho_f.norm(dim=-1) / Hc_f.norm(dim=-1).clamp_min(1e-6)).item())
                sc_v = min(1.35, max(0.75, sc_v))
                cos_pre = float(F.cosine_similarity(Hc_f.reshape(1, -1), Ho_f.reshape(1, -1)).item())
                al = {"scalar_only": True, "scale": sc_v, "cos_pre": round(cos_pre, 4), "cos_post": round(cos_pre, 4)}
            else:
                al = fit_rigid_procrustes_4lane(Hc_f, Ho_f, per_lane=per_lane, weights=wf, use_scale=use_scale)
            align_map[L] = al
            # Apply `(Q_L, s_L)` immediately to `h_cor` so subsequent layers `L+1..` run on the aligned highway!
            for idx_b in range(len(h_cor)):
                h_cor[idx_b] = apply_highway_align(h_cor[idx_b].to(dev), al, HC, D).cpu()
            del Ho_all, Hc_all, Ho_f, Hc_f, wf

    del h_ora, h_cor
    return align_map


@torch.no_grad()
def eval_40L_69a(
    engine: Any,
    ops_40_gpu: List[Dict[str, Any]],
    T_list: List[float],
    align_map: Dict[int, Dict[str, Any]],
    probes: List[Dict[str, Any]],
    ids_p: torch.Tensor,
    am_p: torch.Tensor,
    lp_list: List[int],
    h_ref_40: List[torch.Tensor],
    run_socratic: bool = True,
    max_new_tokens: int = 96,
) -> Dict[str, Any]:
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    Bp, Tp = int(ids_p.shape[0]), int(ids_p.shape[1])
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
    traj: Dict[str, str] = {}
    for L in range(R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
        a_in, ha, ai = layer.attn_hyper_connection(hp)
        ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
        m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
        mf = m_in.reshape(-1, D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        op = ops_40_gpu[L]
        if op.get("is_zero", False):
            co = torch.zeros_like(mf)
        else:
            px = router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), float(T_list[L]))
            co = eval_subcur_op(mf.float(), px, op).to(engine.dtype)
        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        if L in align_map:
            hp = apply_highway_align(hp, align_map[L], HC, D)
        if L in (2, 6, 10, 14, 18, 22, 24, 39):
            hr, h18 = h_ref_40[L].to(dev).float(), hp[:18].float()
            cs, tcs, dcs, sks, nr = [], [], [], [], []
            for i in range(18):
                a_t, b_t = h18[i, 1 : lp_list[i] + 1], hr[i, 1 : lp_list[i] + 1]
                cs.append(float(F.cosine_similarity(a_t.reshape(1, -1), b_t.reshape(1, -1)).item()))
                tcs.append(float(F.cosine_similarity((a_t - a_t.mean(dim=0, keepdim=True)).reshape(1, -1), (b_t - b_t.mean(dim=0, keepdim=True)).reshape(1, -1)).item()))
                dcs.append(float(F.cosine_similarity(h18[i, lp_list[i] : lp_list[i] + 1], hr[i, lp_list[i] : lp_list[i] + 1]).item()))
                sks.append(float(F.cosine_similarity(h18[i, 0:1], hr[i, 0:1]).item()))
                nr.append(float(a_t.norm().item() / b_t.norm().clamp_min(1e-6).item()))
            traj[f"L{L:02d}"] = f"{sum(cs)/18:.2f}(tc={sum(tcs)/18:.2f},dc={sum(dcs)/18:.2f},sk={sum(sks)/18:.2f},{sum(nr)/18:.2f}x)"
    lg = F.linear(engine.final_mixer(hp), engine.lm_head_weight).float()
    sm = score_variant_logits(torch.stack([lg[i, lp_list[i]] for i in range(Bp)], dim=0).cpu(), probes, engine.tokenizer)["summary"]
    out: Dict[str, Any] = {"probes": sm, "traj": traj}

    if run_socratic and float(sm["overall_reasoning"]["top1_acc"]) >= 0.30:
        tok = engine.tokenizer
        eos_ids = {int(engine.text_cfg.eos_token_id)}
        if tok.eos_token_id is not None:
            eos_ids.add(int(tok.eos_token_id))
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            eos_ids.add(im_end)
        soc_out: Dict[str, Any] = {}
        for sk, sprompt in SOCRATIC_5_PROMPTS:
            prompt_ids = tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": sprompt}]), add_special_tokens=False)
            hist = list(prompt_ids)
            cache = DynamicCache(config=engine.text_cfg)
            cur = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
            gen_ids: List[int] = []
            for step in range(max_new_tokens):
                am_s = torch.ones((1, len(hist)), dtype=torch.long, device=dev)
                pe_s, idx_s, conv_s = engine._make_pos_and_masks(cur, am_s, cache=cache)
                hs = engine.embed_tokens(cur).repeat(1, 1, HC)
                for L in range(R):
                    layer = engine.layers[L]
                    if L == 1 and engine.ple_absorber is not None:
                        if step == 0:
                            hs = hs + engine.ple_absorber(cur, hs, engine.embed_tokens.weight).to(engine.dtype)
                        else:
                            p2 = torch.tensor([[hist[-3] if len(hist) >= 3 else -1, hist[-2] if len(hist) >= 2 else -1]], dtype=torch.long, device=dev)
                            hs = hs + engine.ple_absorber(cur, hs, engine.embed_tokens.weight, prev_two_ids=p2).to(engine.dtype)
                    a_in, ha, ai = layer.attn_hyper_connection(hs)
                    ao = layer.linear_attn(a_in, cache=cache, attention_mask=conv_s) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_s, attention_mask=idx_s, cache=cache)[0]
                    m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
                    mf = m_in.reshape(-1, D)
                    sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                    op = ops_40_gpu[L]
                    if op.get("is_zero", False):
                        co = torch.zeros_like(mf)
                    else:
                        px = router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), float(T_list[L]))
                        co = eval_subcur_op(mf.float(), px, op).to(engine.dtype)
                    hs = hm + ((co + sh_o).view(1, int(cur.shape[1]), D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
                    if L in align_map:
                        hs = apply_highway_align(hs, align_map[L], HC, D)
                lg_s = F.linear(engine.final_mixer(hs[:, -1:, :]), engine.lm_head_weight).float()
                nxt = int(lg_s[0, 0].argmax().item())
                if nxt in eos_ids:
                    break
                gen_ids.append(nxt)
                hist.append(nxt)
                cur = torch.tensor([[nxt]], dtype=torch.long, device=dev)
            txt = tok.decode(gen_ids, skip_special_tokens=True).strip()
            soc_out[sk] = {"text": txt, "rep4": _rep4_score(txt), "n_tok": len(gen_ids)}
        out["socratic"] = soc_out
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        torch.manual_seed(0)
        N, HC, D = 40, 4, 32
        H_ora = torch.randn(N, HC, D)
        Q_true, _ = torch.linalg.qr(torch.randn(D, D))
        H_cor = (H_ora @ Q_true.T) * 0.80
        al = fit_rigid_procrustes_4lane(H_cor, H_ora, per_lane=False, use_scale=True)
        QtQ = al["Q"].float().T @ al["Q"].float()
        assert float((QtQ - torch.eye(D)).abs().max().item()) < 1e-2
        assert al["cos_post"] > 0.999 and abs(al["scale"] - 1.25) < 0.05
        h_rec = apply_highway_align(H_cor.reshape(2, 20, HC * D).to(torch.bfloat16), al, HC, D)
        assert h_rec.shape == (2, 20, HC * D)
        print(f"[zt_iter69a SMOKE PASS] Rigid Orthogonal Procrustes verified (Q^T Q = I, cos: {al['cos_pre']} -> {al['cos_post']}, scale={al['scale']:.2f}, 7 ckpts = 0.029B)!")
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    assert OPS_68A_CACHE.exists(), f"Missing 0-word-salad base cache: {OPS_68A_CACHE}"
    ckpt68 = torch.load(str(OPS_68A_CACHE), map_location="cpu", weights_only=False)
    print(f"  [Loaded 100% 0-Word-Salad Base Core]: {ckpt68['name']} from {OPS_68A_CACHE}", flush=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    ops_40_gpu = [{k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in op.items()} for op in ckpt68["ops_40L"]]
    T_50_65 = list(ckpt68["T_list"])
    mc_25 = [1.28 if L < 25 else 0.0 for L in range(R)]

    # Build pure 0-word-salad continuous `W_emb` eigen-flows `E_framed` (0 vocab words!):
    W_emb = engine.embed_tokens.weight.data
    sys_ids = tok.encode("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n", add_special_tokens=False)
    mid_ids = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    E_framed, dec_framed = build_continuous_wemb_eigen_flows(
        W_emb, n_seqs=96, seq_len=24, ar_rho=0.65, seed=691,
        prefix_vecs=W_emb[torch.tensor(sys_ids, device=dev)],
        mid_vecs=W_emb[torch.tensor(mid_ids, device=dev)],
    )

    # Intrinsic median scales `sc_50_65` on `E_framed`:
    m_t8 = capture_continuous_flow_traj(engine, E_framed[:64], [-1.0] * R, [0.0] * R, [1.0] * R, max_L=25, bs=32)
    sc_50_65 = [1.0] * R
    for L in range(25):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        X_sc = m_t8[L][:, 1:, :].float().reshape(-1, D)[::7][:384].to(dev)
        yn = eval_true_top8_chunks(chunks_L, X_sc, rw_f).norm(dim=-1)
        ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", T_50_65[L], 1.28, 1.0)
        sc_50_65[L] = min(12.0, max(0.5, float(torch.median(yn / ys.norm(dim=-1).clamp_min(1e-6)).item())))
        del chunks_L, X_sc, yn, ys
    del m_t8

    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = [len(s) - 1 for s in p_toks]
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1

    # Capture Oracle `h_ref_40` on probes:
    z_25_39 = set(range(25, 40))
    h_ref_40: List[torch.Tensor] = []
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
                co = eval_chunks_mode(chunks_L, mf.float(), layer.mlp.gate.weight.float().to(dev), "soft", T_50_65[L], 1.28, sc_50_65[L]).to(engine.dtype)
                del chunks_L
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            h_ref_40.append(hp[:18].cpu())
        del hp

    print("\n=== [ZT-Iter 69A: CALM 60-SECOND RIGID HIGHWAY PROCRUSTES FORK AT 7 CHECKPOINTS (L02,L06,L10,L14,L18,L22,L24)] ===", flush=True)
    # 1. Fit each clean alignment map sequentially:
    al_scalar = fit_sequential_highway_alignments(engine, ops_40_gpu, T_50_65, mc_25, sc_50_65, E_framed, dec_framed, CHECKPOINTS, scalar_only=True)
    al_rigid_shared = fit_sequential_highway_alignments(engine, ops_40_gpu, T_50_65, mc_25, sc_50_65, E_framed, dec_framed, CHECKPOINTS, per_lane=False, use_scale=True)
    al_rigid_noscale = fit_sequential_highway_alignments(engine, ops_40_gpu, T_50_65, mc_25, sc_50_65, E_framed, dec_framed, CHECKPOINTS, per_lane=False, use_scale=False)
    al_rigid_4lane = fit_sequential_highway_alignments(engine, ops_40_gpu, T_50_65, mc_25, sc_50_65, E_framed, dec_framed, CHECKPOINTS, per_lane=True, use_scale=True)

    # Read-only diagnostic ceiling: rigid `Q_L` fit directly on unseen probe trajectories (NEVER saved as a model!):
    E_diag = engine.embed_tokens(ids_p[:18])
    al_diag_ora_shared = fit_sequential_highway_alignments(engine, ops_40_gpu, T_50_65, mc_25, sc_50_65, E_diag, -1, CHECKPOINTS, per_lane=False, use_scale=True, ids_cal_opt=ids_p[:18], am_cal_opt=am_p[:18])

    tests = [
        ("H0_Base_G3_FramEmb_NoAlign", {}, 2.930, False),
        ("H1_ScalarLenOnly_7Floats", al_scalar, 2.930, False),
        ("H2_RigidQ_Shared_Eframed_PlusScale", al_rigid_shared, 2.959, False),
        ("H2b_RigidQ_Shared_Eframed_NoScale", al_rigid_noscale, 2.959, False),
        ("H2c_RigidQ_4Lane_Eframed_PlusScale", al_rigid_4lane, 3.047, False),
        ("DIAG_READONLY_OracleRigidQ_Shared_Ceiling", al_diag_ora_shared, 2.959, True),
    ]

    res: Dict[str, Any] = {}
    verified_saved = False
    for name, amap, est_b, is_diag in tests:
        ev = eval_40L_69a(engine, ops_40_gpu, T_50_65, amap, probes, ids_p, am_p, lp_list, h_ref_40=h_ref_40, run_socratic=(not is_diag), max_new_tokens=96)
        ov, tr = ev["probes"]["overall_reasoning"], ev["probes"]["trivia_trap"]
        ckpt_stats = {f"L{L:02d}": {"pre": v["cos_pre"], "post": v["cos_post"], "sc": v["scale"] if not isinstance(v["scale"], list) else [round(x, 2) for x in v["scale"]]} for L, v in amap.items()}
        res[name] = {"est_B": est_b, "is_diag": is_diag, "ckpt_stats": ckpt_stats, "Full_40L": ev}
        print(
            f"\n  [{name}] ({est_b:.3f}B) | ch={100*ov['choice_acc']:.1f}% t1={100*ov['top1_acc']:.1f}% "
            f"p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} | TRIV={100*tr['top1_acc']:.1f}% (p={tr['mean_prob']:.3f})",
            flush=True,
        )
        print(f"    traj: {ev['traj']}", flush=True)
        if ckpt_stats:
            print("    fit cos (pre->post):", {k: f"{v['pre']:.3f}->{v['post']:.3f}" for k, v in ckpt_stats.items()}, flush=True)
        for sk, sv in ev.get("socratic", {}).items():
            print(f"    [{sk}] rep4={sv['rep4']:.3f}: {sv['text'].replace(chr(10), ' / ')[:160]}", flush=True)

        if (not is_diag) and (not verified_saved) and ov["top1_acc"] >= 0.555 and tr["top1_acc"] <= 0.125:
            amap_cpu = {L: {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in d.items()} for L, d in amap.items()}
            torch.save({"name": name, "T_list": T_50_65, "ops_40L": ckpt68["ops_40L"], "align_map": amap_cpu, "metrics": res[name]}, str(IMMUTABLE_69A_SNAP))
            verified_saved = True
            print(f"\n  *** [IMMUTABLE VERIFIED CHECKPOINT SAVED!] -> {IMMUTABLE_69A_SNAP} ({name}, t1={100*ov['top1_acc']:.1f}%) ***", flush=True)

    out = {
        "phase": "zt_iter69a_calm_highway_rigid_procrustes_at_6_attn_checkpoints",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "verified_saved": verified_saved,
        "res": res,
    }
    _atomic_json_save(out, out_dir / "zt_iter69a_calm_highway_rigid_procrustes_at_6_attn_checkpoints.json")
    print(f"\n[DONE] ZT-Iter 69A complete in {(time.time() - t0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
