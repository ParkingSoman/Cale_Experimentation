#!/usr/bin/env python3
"""ZT-Iter 22B: Phase-Locked Full-Highway Rigid "Plato's Key" Procrustes (`h -> h @ Q^T` on ALL 4 Streams, `Q^T Q = I`, ~4 Min!).

Directly tests Shonu's exact catch on `ZT-Iter 21B`:
  - In `ZT-Iter 21B`, folding `Q` into ONLY the reader weights (`M_a_fold`) rotated the Attention update `ao`
    while leaving the 4-stream residual highway `ha` unrotated -> `ha_unrotated + ao_rotated` broke phase alignment!
  - Here we rotate **BOTH together** by applying the exact rigid orthogonal rotation `Q` (`Q^T Q == I`, `lam_rel=0.05`)
    directly to ALL 4 streams of the residual highway `h` (`[B, T, 4, D] -> (h @ Q^T)`) BEFORE entering layer `L`!
    Now Attention (`a_in`), MLP (`m_in`), AND both residual highways (`ha`, `hm`) stay **100% phase-locked** in the
    exact same coordinate frame (ZERO stretching, ZERO collapse, ZERO phase break!).

Tests 5 clean phase-locked highway configurations in ~4 minutes on L4:
  - `H1_15B_SharedQ_Bounds_10_20_30`: One shared rigid `[D, D]` `Q_L` across all 4 streams at `L10, L20, L30` (`15B`).
  - `H2_15B_PerStreamQ_Bounds_10_20_30`: Four per-stream rigid `[D, D]` `Q_{L,s}` at `L10, L20, L30` (`15B`).
  - `H3_15B_SharedQ_All39`: Causal layer-by-layer rigid `Q_L` on the full 4-stream highway at ALL `L = 1..39` (`15B`).
  - `H4_15B_SharedQ_All39_Scaled`: Same with 1 global scalar `s_L` (`s_L * Q_L`) at ALL `L = 1..39` (`15B`).
  - `H5_R4_17A_Bounds_and_All39`: Phase-locked full-highway rigid `Q_L` on our `44.4%` `17A R4` core (+ `Q_fin` on GPU!).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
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

from core_operators import UniSwiGLUCoreOp, load_rcm_core_file  # noqa: E402
from fast_socratic_gpu_eval import _rep4_score  # noqa: E402
from frontier_smooth_oracle_xray import eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_foundry_exactprune_40L import build_chatwrap_token_dataset  # noqa: E402
from zt_iter9_chat_wrapped_clean_asst_and_u_polish import ASST_FP_CACHE  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks  # noqa: E402
from zt_iter12_autopsy_iter11_and_soft050_oracle import QUICK_SOCRATIC_PROMPTS  # noqa: E402
from zt_iter14_scale_clean_asst_192_and_iter13_autopsy import ASST_FP_V4_CACHE  # noqa: E402
from zt_iter21b_platos_key_procrustes_xray import solve_regularized_procrustes  # noqa: E402


@torch.no_grad()
def apply_highway_rot(h: torch.Tensor, Q_entry: torch.Tensor, HC: int, D: int) -> torch.Tensor:
    """Rotate ALL 4 streams of residual highway `h [B, T, HC*D]` cleanly (`Q` is `[D, D]` shared or `[HC, D, D]` per-stream)."""
    B, T, _ = h.shape
    hs = h.view(B, T, HC, D).float()
    if Q_entry.ndim == 2:
        hr = torch.matmul(hs, Q_entry.to(h.device, dtype=torch.float32).T)
    else:
        # Per-stream `[HC, D, D]`: `hr[b, t, s, :] = hs[b, t, s, :] @ Q[s]^T`
        Q_d = Q_entry.to(h.device, dtype=torch.float32)
        hr = torch.einsum("btsd,sdo->btso", hs, Q_d.transpose(-1, -2))
    return hr.reshape(B, T, HC * D).to(h.dtype)


@torch.no_grad()
def eval_highway_rotated_40L(
    engine: Any,
    ops_gpu: List[UniSwiGLUCoreOp],
    q_by_L: Dict[int, torch.Tensor],
    Q_fin: Optional[torch.Tensor],
    probes: List[Dict[str, Any]],
    ids_p: torch.Tensor,
    am_p: torch.Tensor,
    lp_list: List[int],
    label: str,
    run_socratic: bool = True,
) -> Dict[str, Any]:
    t0 = time.time()
    dev, R, D, HC, tok = engine.device, engine.R, engine.D, engine.HC, engine.tokenizer
    Bp, Tp = int(ids_p.shape[0]), int(ids_p.shape[1])

    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
    for L in range(R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
        if L in q_by_L:
            hp = apply_highway_rot(hp, q_by_L[L], HC, D)
        a_in, ha, ai = layer.attn_hyper_connection(hp)
        ao = (
            layer.linear_attn(a_in, cache=None, attention_mask=conv_p)
            if layer.layer_type == "linear_attention"
            else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
        )
        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        m_in, hm, mi = layer.mlp_hyper_connection(hpa)
        mf = m_in.reshape(-1, D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        co = ops_gpu[L](mf, mf, F.linear(mf, layer.mlp.gate.weight))
        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)

    h_fin = engine.final_mixer(hp)[torch.arange(Bp, device=dev), torch.tensor(lp_list, dtype=torch.long, device=dev)]
    if Q_fin is not None:
        h_fin = (h_fin.float() @ Q_fin.to(dev, dtype=torch.float32).T).to(engine.dtype)
    lg_p = F.linear(h_fin, engine.lm_head_weight).float().cpu()
    p_sum = score_variant_logits(lg_p, probes, tok)["summary"]

    replies: Dict[str, Any] = {}
    if run_socratic:
        eos_set = {int(engine.text_cfg.eos_token_id)}
        for ts in ("<|im_end|>", "<|endoftext|>"):
            tid = tok.convert_tokens_to_ids(ts)
            if isinstance(tid, int) and tid >= 0:
                eos_set.add(tid)
        for pname, ptxt in QUICK_SOCRATIC_PROMPTS:
            pids = tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": ptxt}]), add_special_tokens=False)
            cache = DynamicCache(config=engine.text_cfg)
            cur_ids = torch.tensor([pids], dtype=torch.long, device=dev)
            cur_am = torch.ones((1, len(pids)), dtype=torch.long, device=dev)
            prev2: Optional[torch.Tensor] = None
            gen_ids: List[int] = []
            for _ in range(72 + 1):
                pe, idx_m, conv_m = engine._make_pos_and_masks(cur_ids, cur_am, cache)
                h = engine.embed_tokens(cur_ids).repeat(1, 1, HC)
                T_c = int(cur_ids.shape[1])
                for L in range(R):
                    layer = engine.layers[L]
                    if L == 1 and engine.ple_absorber is not None:
                        h = h + engine.ple_absorber(cur_ids, h, engine.embed_tokens.weight, prev_two_ids=prev2).to(engine.dtype)
                    if L in q_by_L:
                        h = apply_highway_rot(h, q_by_L[L], HC, D)
                    a_in, ha, ai = layer.attn_hyper_connection(h)
                    ao = (
                        layer.linear_attn(a_in, cache=cache, attention_mask=conv_m)
                        if layer.layer_type == "linear_attention"
                        else layer.self_attn(a_in, pe, attention_mask=idx_m, cache=cache)[0]
                    )
                    hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
                    m_in, hm, mi = layer.mlp_hyper_connection(hpa)
                    mf = m_in.reshape(-1, D)
                    sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                    co = ops_gpu[L](mf, mf, F.linear(mf, layer.mlp.gate.weight))
                    h = hm + ((co + sh_o).view(1, T_c, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
                h_last = engine.final_mixer(h[:, -1:, :])
                if Q_fin is not None:
                    h_last = (h_last.float() @ Q_fin.to(dev, dtype=torch.float32).T).to(engine.dtype)
                nxt = int(F.linear(h_last, engine.lm_head_weight).float().argmax(dim=-1).item())
                if nxt in eos_set or len(gen_ids) >= 72:
                    break
                gen_ids.append(nxt)
                all_ids = pids + gen_ids
                prev2 = torch.tensor([[all_ids[-3] if len(all_ids) >= 3 else 0, all_ids[-2] if len(all_ids) >= 2 else 0]], dtype=torch.long, device=dev)
                cur_ids = torch.tensor([[nxt]], dtype=torch.long, device=dev)
                cur_am = torch.ones((1, len(all_ids)), dtype=torch.long, device=dev)
            txt = tok.decode(gen_ids, skip_special_tokens=True).strip()
            replies[pname] = {"text": txt, "rep4": _rep4_score(txt)}

    ov, dd, cf, cs, tr = p_sum["overall_reasoning"], p_sum["deduction"], p_sum["counterfactual"], p_sum["code_state"], p_sum["trivia_trap"]
    mean_rep4 = round(sum(r["rep4"] for r in replies.values()) / max(len(replies), 1), 3) if replies else 0.0
    print(
        f"\n=== [{label}] ({time.time()-t0:.1f}s) REAS: ch={ov['choice_acc']:.3f} t1={ov['top1_acc']:.3f} p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} col={ov['top1_collapse_rate']:.2f}({ov['dominant_top1']}) "
        f"| DED(ch={dd['choice_acc']:.2f},t1={dd['top1_acc']:.2f},m={dd['mean_margin']:+.2f}) CF(t1={cf['top1_acc']:.2f},m={cf['mean_margin']:+.2f}) CS(t1={cs['top1_acc']:.2f},m={cs['mean_margin']:+.2f}) "
        f"| TRIV(t1={tr['top1_acc']:.2f},p={tr['mean_prob']:.4f}) | mean_rep4={mean_rep4:.3f} ===",
        flush=True,
    )
    for pn, rd in replies.items():
        print(f"  [{pn:12s} rep4={rd['rep4']:.2f}] {rd['text'].replace(chr(10), ' | ')[:210]}", flush=True)
    return {"probes": p_sum, "mean_rep4": mean_rep4, "replies": replies, "elapsed_s": round(time.time() - t0, 1)}


@torch.no_grad()
def fit_causal_highway_procrustes(
    engine: Any,
    ops_gpu: List[UniSwiGLUCoreOp],
    ids_cal: torch.Tensor,
    am_cal: torch.Tensor,
    lens_cal: List[int],
    skips_cal: List[int],
    h_ora_by_L: Dict[int, torch.Tensor],    # L -> [N_tok, HC, D] fp16 CPU
    hfin_ora: torch.Tensor,                 # [N_tok, D] fp16 CPU
    align_layers: Set[int],
    per_stream: bool = False,
    lam_rel: float = 0.05,
    allow_scale: bool = False,
) -> Tuple[Dict[int, torch.Tensor], torch.Tensor, Dict[str, Any]]:
    """Causally fit phase-locked full-highway rigid rotations `Q_L` on ALL 4 streams of `h` (~15s total!)."""
    t0 = time.time()
    dev, R, D, HC = engine.device, engine.R, engine.D, engine.HC
    B, T_seq = int(ids_cal.shape[0]), int(ids_cal.shape[1])
    bs = 32
    h_rcm_buf = [
        engine.embed_tokens(ids_cal[i0 : min(i0 + bs, B)].to(dev)).repeat(1, 1, HC).to(torch.float16).cpu()
        for i0 in range(0, B, bs)
    ]
    q_by_L: Dict[int, torch.Tensor] = {}
    logs: List[Dict[str, Any]] = []

    for L in range(R):
        layer = engine.layers[L]
        # Apply PLE before alignment on L=1
        if L == 1 and engine.ple_absorber is not None:
            for k, i0 in enumerate(range(0, B, bs)):
                i1 = min(i0 + bs, B)
                bi = ids_cal[i0:i1].to(dev)
                hr = h_rcm_buf[k].to(dev, dtype=engine.dtype)
                h_rcm_buf[k] = (hr + engine.ple_absorber(bi, hr, engine.embed_tokens.weight).to(engine.dtype)).to(torch.float16).cpu()

        if L in align_layers:
            # Collect `[N_tok, HC, D]` RCM highway states!
            hr_list = []
            for k, i0 in enumerate(range(0, B, bs)):
                i1 = min(i0 + bs, B)
                hk = h_rcm_buf[k].view(i1 - i0, T_seq, HC, D)
                for j in range(i1 - i0):
                    lp, sk = lens_cal[i0 + j], skips_cal[i0 + j]
                    if lp > sk:
                        hr_list.append(hk[j, sk:lp])
            hr_cat = torch.cat(hr_list, dim=0)  # [N_tok, HC, D] fp16 CPU
            ho_cat = h_ora_by_L[L]              # [N_tok, HC, D] fp16 CPU

            if not per_stream:
                # One shared rigid `[D, D]` rotation across ALL 4 streams!
                QL, sL, cb, ca = solve_regularized_procrustes(
                    ho_cat.reshape(-1, D).to(dev), hr_cat.reshape(-1, D).to(dev), lam_rel=lam_rel, allow_scale=allow_scale
                )
                q_by_L[L] = QL.cpu()
            else:
                # 4 per-stream rigid `[D, D]` rotations `[HC, D, D]`!
                Qs = []
                cbs, cas, scs = [], [], []
                for s_i in range(HC):
                    Qs_i, s_i_sc, cb_i, ca_i = solve_regularized_procrustes(
                        ho_cat[:, s_i, :].to(dev), hr_cat[:, s_i, :].to(dev), lam_rel=lam_rel, allow_scale=allow_scale
                    )
                    Qs.append(Qs_i.cpu())
                    cbs.append(cb_i)
                    cas.append(ca_i)
                    scs.append(s_i_sc)
                q_by_L[L] = torch.stack(Qs, dim=0)
                cb, ca, sL = round(sum(cbs) / HC, 4), round(sum(cas) / HC, 4), round(sum(scs) / HC, 4)

            # Rotate `h_rcm_buf` IMMEDIATELY (causal!) so BOTH Attention + Highway + MLP enter layer L phase-locked!
            for k in range(len(h_rcm_buf)):
                h_rcm_buf[k] = apply_highway_rot(h_rcm_buf[k].to(dev, dtype=engine.dtype), q_by_L[L], HC, D).to(torch.float16).cpu()
            logs.append({"L": L, "h_cos_b": cb, "h_cos_a": ca, "s": sL})
            if L in (1, 9, 10, 19, 20, 29, 30, 39):
                print(f"    [Highway-Procrustes L{L:02d}] h_cos: {cb:.4f} -> {ca:.4f} (s={sL})", flush=True)

        # Advance `h_rcm_buf` cleanly through layer L!
        for k, i0 in enumerate(range(0, B, bs)):
            i1 = min(i0 + bs, B)
            bs_k = i1 - i0
            bi, ba = ids_cal[i0:i1].to(dev), am_cal[i0:i1].to(dev)
            pe_b, idx_b, conv_b = engine._make_pos_and_masks(bi, ba, cache=None)
            hr = h_rcm_buf[k].to(dev, dtype=engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(hr)
            ao = (
                layer.linear_attn(a_in, cache=None, attention_mask=conv_b)
                if layer.layer_type == "linear_attention"
                else layer.self_attn(a_in, pe_b, attention_mask=idx_b, cache=None)[0]
            )
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            m_in, hm, mi = layer.mlp_hyper_connection(hpa)
            mf = m_in.reshape(-1, D)
            sh_r = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            co = ops_gpu[L](mf, mf, F.linear(mf, layer.mlp.gate.weight)).to(engine.dtype)
            h_rcm_buf[k] = (hm + ((co + sh_r).view(bs_k, T_seq, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)).to(torch.float16).cpu()
            del bi, ba, pe_b, idx_b, conv_b, hr, a_in, ha, ai, ao, hpa, m_in, hm, mi, mf, sh_r, co

    # Final readout `Q_fin`
    hf_l = []
    for k, i0 in enumerate(range(0, B, bs)):
        i1 = min(i0 + bs, B)
        hf = engine.final_mixer(h_rcm_buf[k].to(dev, dtype=engine.dtype)).float()
        for j in range(i1 - i0):
            lp, sk = lens_cal[i0 + j], skips_cal[i0 + j]
            if lp > sk:
                hf_l.append(hf[j, sk:lp].to(torch.float16).cpu())
    hfin_rcm = torch.cat(hf_l, dim=0)
    Q_fin, sf, cfb, cfa = solve_regularized_procrustes(hfin_ora.to(dev), hfin_rcm.to(dev), lam_rel=lam_rel, allow_scale=False)
    print(f"    [Highway-Procrustes FINAL] h_fin_cos: {cfb:.4f} -> {cfa:.4f} ({time.time()-t0:.1f}s)", flush=True)
    return q_by_L, Q_fin.cpu(), {"final_cos_before": cfb, "final_cos_after": cfa, "layers": logs}


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(22)
    B, T, HC, D = 2, 5, 4, 32
    h = torch.randn(B, T, HC * D)
    Q_sh, _ = torch.linalg.qr(torch.randn(D, D))
    hr = apply_highway_rot(h, Q_sh, HC, D)
    # Exact norm preservation on every stream!
    n0 = h.view(B, T, HC, D).norm(dim=-1)
    n1 = hr.view(B, T, HC, D).norm(dim=-1)
    assert float((n0 - n1).abs().max().item()) < 1e-5
    Q_ps = torch.stack([torch.linalg.qr(torch.randn(D, D))[0] for _ in range(HC)], dim=0)
    hr2 = apply_highway_rot(h, Q_ps, HC, D)
    n2 = hr2.view(B, T, HC, D).norm(dim=-1)
    assert float((n0 - n2).abs().max().item()) < 1e-5
    print("[zt_iter22b SMOKE PASS] Phase-locked 4-stream shared & per-stream orthogonal highway rotation preserves exact stream norms (<1e-5)!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    ap.add_argument("--base_ckpt", type=str, default="/content/zt_out/rcm_zt_iter15b_ep_superteacher_240seq_40L_40L.safetensors")
    ap.add_argument("--r4_front_ckpt", type=str, default="/content/zt_out/zt_iter17a_best_L00_09_ops.safetensors")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=True)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    base_ops_cpu, _ = load_rcm_core_file(Path(args.base_ckpt), dtype=engine.dtype)
    ops_15b = [op.to(dev).eval() for op in base_ops_cpu]
    ops_r4 = [op for op in ops_15b]
    if Path(args.r4_front_ckpt).exists():
        sd_r4 = load_safetensors(str(args.r4_front_ckpt), device="cpu")
        for L in range(10):
            pfx = f"L{L:02d}."
            ops_r4[L] = UniSwiGLUCoreOp(
                w0=sd_r4[pfx + "us_w0"].to(dev, dtype=engine.dtype),
                g_mat=sd_r4[pfx + "us_g_mat"].to(dev, dtype=engine.dtype),
                u_mat=sd_r4[pfx + "us_u_mat"].to(dev, dtype=engine.dtype),
                d_mat=sd_r4[pfx + "us_d_mat"].to(dev, dtype=engine.dtype),
                r_mat=sd_r4[pfx + "us_r_mat"].to(dev, dtype=engine.dtype),
                p_bar=sd_r4[pfx + "us_p_bar"].float().to(dev),
                c_route=sd_r4[pfx + "us_c_route"].float().to(dev),
                inv_pc_rms=float(sd_r4[pfx + "us_inv_pc_rms"].item()),
                chart_temp=float(sd_r4[pfx + "us_chart_temp"].item()),
                mirror_cap=float(sd_r4[pfx + "us_mirror_cap"].item()),
                out_scale=float(sd_r4[pfx + "us_out_scale"].item()),
            ).eval()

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

    # Precompute Super-Teacher 4-stream highway states ONCE (`~50s`!) on `96` CleanAsst sequences!
    ds_cw = build_chatwrap_token_dataset(tok, pad_id, asst_cache=ASST_FP_V4_CACHE, extra_asst_caches=[ASST_FP_CACHE], max_len=128)
    n_c = min(96, int(ds_cw["n_tr_seqs"]))
    st = max(1, int(ds_cw["n_tr_seqs"]) // n_c)
    c_idx = list(range(0, int(ds_cw["n_tr_seqs"]), st))[:n_c]
    ids_cal, am_cal = ds_cw["ids"][c_idx], ds_cw["am"][c_idx]
    lens_cal = [ds_cw["lens"][i] for i in c_idx]
    skips_cal = [ds_cw["skips"][i] for i in c_idx]
    B_c, T_c = int(ids_cal.shape[0]), int(ids_cal.shape[1])
    bs = 32

    print("\n[zt_iter22b] Precomputing Super-Teacher 4-stream highway trajectory ONCE (~55s)...", flush=True)
    to0 = time.time()
    h_ora_buf = [
        engine.embed_tokens(ids_cal[i0 : min(i0 + bs, B_c)].to(dev)).repeat(1, 1, HC).to(torch.float16).cpu()
        for i0 in range(0, B_c, bs)
    ]
    h_ora_by_L: Dict[int, torch.Tensor] = {}
    for L in range(R):
        layer = engine.layers[L]
        rw_f = layer.mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        tp_L, mc_L = (0.75, 0.0) if L < 20 else (1.25, 1.28)
        mc_opt = mc_L if mc_L > 0.0 else None

        if L == 1 and engine.ple_absorber is not None:
            for k, i0 in enumerate(range(0, B_c, bs)):
                i1 = min(i0 + bs, B_c)
                bi = ids_cal[i0:i1].to(dev)
                ho = h_ora_buf[k].to(dev, dtype=engine.dtype)
                h_ora_buf[k] = (ho + engine.ple_absorber(bi, ho, engine.embed_tokens.weight).to(engine.dtype)).to(torch.float16).cpu()

        if L >= 1:
            hl = []
            for k, i0 in enumerate(range(0, B_c, bs)):
                i1 = min(i0 + bs, B_c)
                hk = h_ora_buf[k].view(i1 - i0, T_c, HC, D)
                for j in range(i1 - i0):
                    lp, sk = lens_cal[i0 + j], skips_cal[i0 + j]
                    if lp > sk:
                        hl.append(hk[j, sk:lp])
            h_ora_by_L[L] = torch.cat(hl, dim=0)

        sc_L = 1.0
        for k, i0 in enumerate(range(0, B_c, bs)):
            i1 = min(i0 + bs, B_c)
            bs_k = i1 - i0
            bi, ba = ids_cal[i0:i1].to(dev), am_cal[i0:i1].to(dev)
            pe_b, idx_b, conv_b = engine._make_pos_and_masks(bi, ba, cache=None)
            ho = h_ora_buf[k].to(dev, dtype=engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(ho)
            ao = (
                layer.linear_attn(a_in, cache=None, attention_mask=conv_b)
                if layer.layer_type == "linear_attention"
                else layer.self_attn(a_in, pe_b, attention_mask=idx_b, cache=None)[0]
            )
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            m_in, hm, mi = layer.mlp_hyper_connection(hpa)
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            vm = ba.bool().reshape(-1)
            if k == 0:
                mv = mf[vm][:2048].float()
                yr_c = eval_true_top8_chunks(chunks_L, mv, rw_f)
                ys_c = eval_chunks_mode(chunks_L, mv, rw_f, "soft", tp_L, mc_opt, 1.0)
                sc_L = min(10.0, max(0.5, float(yr_c.pow(2).mean().sqrt().clamp_min(1e-6).item()) / float(ys_c.pow(2).mean().sqrt().clamp_min(1e-6).item())))
            co = torch.zeros((int(mf.shape[0]), D), dtype=torch.float32, device=dev)
            if bool(vm.any().item()):
                co[vm] = eval_chunks_mode(chunks_L, mf[vm].float(), rw_f, "soft", tp_L, mc_opt, sc_L)
            h_ora_buf[k] = (hm + ((co.to(engine.dtype) + sh_o).view(bs_k, T_c, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)).to(torch.float16).cpu()
            del bi, ba, pe_b, idx_b, conv_b, ho, a_in, ha, ai, ao, hpa, m_in, hm, mi, mf, sh_o, co
        del chunks_L
        torch.cuda.empty_cache()

    hf_o_l = []
    for k, i0 in enumerate(range(0, B_c, bs)):
        i1 = min(i0 + bs, B_c)
        hf = engine.final_mixer(h_ora_buf[k].to(dev, dtype=engine.dtype)).float()
        for j in range(i1 - i0):
            lp, sk = lens_cal[i0 + j], skips_cal[i0 + j]
            if lp > sk:
                hf_o_l.append(hf[j, sk:lp].to(torch.float16).cpu())
    hfin_ora = torch.cat(hf_o_l, dim=0)
    del h_ora_buf
    print(f"[zt_iter22b] Super-Teacher highway precomputed in {time.time()-to0:.1f}s!", flush=True)

    # Now run ALL 5 Phase-Locked Full-Highway Rigid Procrustes tests (~15s each to fit + ~30s Socratic!)
    results: Dict[str, Any] = {}
    for label, ops_use, al_set, ps, lam, allow_sc, do_soc in (
        ("H1_15B_SharedQ_Bounds_10_20_30", ops_15b, {10, 20, 30}, False, 0.05, False, True),
        ("H2_15B_PerStreamQ_Bounds_10_20_30", ops_15b, {10, 20, 30}, True, 0.05, False, True),
        ("H3_15B_SharedQ_All39", ops_15b, set(range(1, 40)), False, 0.05, False, True),
        ("H4_15B_SharedQ_All39_Scaled", ops_15b, set(range(1, 40)), False, 0.05, True, True),
        ("H5a_R4_17A_SharedQ_Bounds_10_20_30", ops_r4, {10, 20, 30}, False, 0.05, False, True),
        ("H5b_R4_17A_PerStreamQ_All39", ops_r4, set(range(1, 40)), True, 0.05, False, True),
    ):
        print(f"\n--- Fitting {label} ---", flush=True)
        q_map, q_fin, alog = fit_causal_highway_procrustes(
            engine, ops_use, ids_cal, am_cal, lens_cal, skips_cal, h_ora_by_L, hfin_ora,
            align_layers=al_set, per_stream=ps, lam_rel=lam, allow_scale=allow_sc,
        )
        ev_no_qf = eval_highway_rotated_40L(engine, ops_use, q_map, None, probes, ids_p, am_p, lp_list, label, run_socratic=do_soc)
        ev_with_qf = eval_highway_rotated_40L(engine, ops_use, q_map, q_fin, probes, ids_p, am_p, lp_list, label + "+Qfin", run_socratic=False)
        results[label] = {"align_log": alog, "eval": ev_no_qf, "eval_plus_Qfin": ev_with_qf}

    out_p = out_dir / "zt_iter22b_full_highway_procrustes_xray.json"
    _atomic_json_save(
        {
            "phase": "zt_iter22b_full_highway_procrustes_xray",
            "external_datasets_used": 0,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "results": results,
        },
        out_p,
    )
    print(f"\n[zt_iter22b] COMPLETE in {(time.time()-t0)/60:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
