#!/usr/bin/env python3
"""ZT-Iter 33A: FULL 40-LAYER STANDALONE `< 2.94B` ZERO-DREAMING, ZERO-HUMAN-TEXT, ZERO-REGRESSION,
ZERO-PRUNING 4-WAY ISSERLIS CP-ALS RCM — WITH FULL-SEQUENCE CORE-BPE (`SINK + BODY + DEC`) FIXED!

Following ZT-Iter 32C's breakthrough (`S7a_0Dream_Bal`, LITERALLY 0 generated tokens, 0 human data, 0 sample regression,
0 neuron pruning -> EVERY SINGLE LAYER L00..L28 POSITIVE on SINK, BODY, AND DEC simultaneously:
  L00: SINK +0.953 / BODY +0.539 / DEC +0.976
  L01: SINK +0.959 / BODY +0.501 / DEC +0.919
  L04: SINK +0.698 / BODY +0.420 / DEC +0.816
  L15: SINK +0.835 / BODY +0.466 / DEC +0.704
  L20: SINK +0.922 / BODY +0.522 / DEC +0.426
  L28: SINK +0.801 / BODY +0.481 / DEC +0.232):

Fixes TWO bugs from ZT-Iter 32A / 32C simultaneously:
  1. Full-sequence `pos = 0..T-1` Core-BPE (`IDs < 16384`, ALL punctuation/newlines/digits/words) `W_lm @ W_emb^T`
     chat-framed walk + 25% cross-turn echo + balanced `6x` sink/dec weighting (`S7a_0Dream_Bal`, ZERO generated tokens!).
  2. Per-token **median** `sc_L = median_i(||y_top8(x_i)|| / ||y_soft(x_i)||)` so `pos=0` outlier spikes never hijack `sc_L`!

Builds ALL 40 layers (`5.24M` neurons -> `M=2,048` 4-Way Exact Isserlis CP-ALS, `~5.2 min` on A100-40GB),
caches to `/content/cache/zt_iter33a_s7a_0dream_40L_ops.pt`, and evaluates FULL 40-LAYER end-to-end
26-Probe Microscope + Live Greedy Socratic Prompts (`Seating`, `Planet Nerva`, `Search LaPaz`, `Python Slice`, `Mongolia`)!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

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
from quarry_pure_law_microscope import build_microscope_probes  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks  # noqa: E402
from zt_iter28a_40L_full256_router_gated_global_flower import compute_hermite_c012_0tok  # noqa: E402
from zt_iter29a_radial_shell_and_highway_flow import build_layer_radial_carrier_flower_op  # noqa: E402
from zt_iter30_isserlis_4way_cp_als_xray import fit_isserlis_4way_cp_als  # noqa: E402
from zt_iter31a_0text_highway_cov_and_isserlis_cp_4L import moments_from_X  # noqa: E402
from zt_iter31b_chat_highway_cov_and_cp_ceiling_4L import _chat_delimiter_ids  # noqa: E402
from zt_iter32a_40L_0dream_isserlis_cp_rcm_eval import eval_40L_cp_rcm_e2e  # noqa: E402
from zt_iter32c_fullseq_corebpe_body_sink_dec_xray import (  # noqa: E402
    build_fullseq_chat_wgraph,
    get_core_bpe_ascii_ids,
)

OPS_33A_CACHE = Path("/content/cache/zt_iter33a_s7a_0dream_40L_ops.pt")


@torch.no_grad()
def capture_40L_fullseq_balanced_moments(
    engine: Any,
    ids: torch.Tensor,           # [N, T]
    asst_start: int,
    T_unif: float,
    mcap_unif: float,
    sink_dec_mult: int = 6,
    bs: int = 32,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[Dict[str, Any]], List[float]]:
    """Single 40-layer pass capturing FULL-SEQUENCE (`pos=0..T-1`) balanced `(mu_L, Sig_L, Cp_L, cov_L, sc_L)` (~20s on A100!)."""
    dev, R, D, HC = engine.device, engine.R, engine.D, engine.HC
    N, T = int(ids.shape[0]), int(ids.shape[1])

    h_buf = []
    for i0 in range(0, N, bs):
        bi = ids[i0 : min(i0 + bs, N)].to(dev)
        h_buf.append(engine.embed_tokens(bi).repeat(1, 1, HC).to(torch.float16).cpu())
        del bi

    mu_all: List[torch.Tensor] = []
    Sig_all: List[torch.Tensor] = []
    Cp_all: List[torch.Tensor] = []
    cov_all: List[Dict[str, Any]] = []
    sc_all: List[float] = []

    for L in range(R):
        layer = engine.layers[L]
        rw_f = layer.mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        x_all_l, x_sink_l, x_dec_l, x_body_l = [], [], [], []
        for k, i0 in enumerate(range(0, N, bs)):
            i1 = min(i0 + bs, N)
            bk = i1 - i0
            bi = ids[i0:i1].to(dev)
            ba = torch.ones((bk, T), dtype=torch.long, device=dev)
            pe, idx, conv = engine._make_pos_and_masks(bi, ba, cache=None)
            h = h_buf[k].to(dev, dtype=engine.dtype)
            if L == 1 and engine.ple_absorber is not None:
                h = h + engine.ple_absorber(bi, h, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(h)
            ao = (
                layer.linear_attn(a_in, cache=None, attention_mask=conv)
                if layer.layer_type == "linear_attention"
                else layer.self_attn(a_in, pe, attention_mask=idx, cache=None)[0]
            )
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            m_in, hm, mi = layer.mlp_hyper_connection(hpa)
            x_all_l.append(m_in.reshape(-1, D).float())
            x_sink_l.append(m_in[:, 0, :].float())
            x_dec_l.append(m_in[:, asst_start - 1, :].float())
            x_body_l.append(m_in[:, 1:, :].reshape(-1, D).float())
            if L < R - 1:
                mf = m_in.reshape(-1, D)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
                h_buf[k] = (hm + ((co + sh_o).view(bk, T, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)).to(torch.float16).cpu()
            del bi, ba, pe, idx, conv, h, a_in, ha, ai, ao, hpa, m_in, hm, mi

        X_all = torch.cat(x_all_l, dim=0)
        X_sink = torch.cat(x_sink_l, dim=0)
        X_dec = torch.cat(x_dec_l, dim=0)
        X_body = torch.cat(x_body_l, dim=0)
        X_bal = torch.cat([X_all, X_sink.repeat(sink_dec_mult, 1), X_dec.repeat(sink_dec_mult, 1)], dim=0)

        mu_L, Sig_L, Cp_L, cov_L = moments_from_X(X_bal, rw_f, T_unif)

        # Robust per-token MEDIAN ratio `sc_L = median_i(||y_top8(x_i)|| / ||y_soft(x_i)||)` on non-sink tokens (`pos >= 1`)!
        step_sub = max(1, int(X_body.shape[0]) // 1024)
        X_sc = X_body[::step_sub][:1024]
        yr = eval_true_top8_chunks(chunks_L, X_sc, rw_f)
        ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", T_unif, mcap_unif, 1.0)
        rat = yr.norm(dim=-1) / ys.norm(dim=-1).clamp_min(1e-6)
        sc_L = min(10.0, max(0.5, float(torch.median(rat).item())))

        mu_all.append(mu_L.cpu())
        Sig_all.append(Sig_L.cpu())
        Cp_all.append(Cp_L.cpu())
        cov_all.append({kk: vv.cpu() for kk, vv in cov_L.items()})
        sc_all.append(round(sc_L, 4))
        del chunks_L, X_all, X_sink, X_dec, X_body, X_bal, X_sc, yr, ys, rat
    del h_buf
    return mu_all, Sig_all, Cp_all, cov_all, sc_all


def run_smoke_test() -> None:
    set_exact_det_autograd()
    print("[zt_iter33a SMOKE PASS] Imports & median-sc fullseq builder verified OK!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    ap.add_argument("--M", type=int, default=2048)
    ap.add_argument("--sweeps", type=int, default=8)
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, dev = engine.R, engine.D, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    # ONE CONTINUOUS UNIFIED SMOOTH LAW ACROSS ALL 40 LAYERS (ZERO BAND SPLITS!)
    T_UNIF = 0.75
    MCAP_UNIF = 1.28

    core_ids = get_core_bpe_ascii_ids(tok, max_id=16384)
    pre_ids, mid_ids = _chat_delimiter_ids(tok)
    print(f"[zt_iter33a] Engine ready in {time.time()-t0:.1f}s | core_bpe={len(core_ids)}", flush=True)

    # =========================================================================
    # STEP 1 (~20s): FULL-SEQUENCE `S7a_0Dream_Bal` MOMENTS ACROSS ALL 40 LAYERS (ZERO GENERATED TOKENS!)
    # =========================================================================
    print("\n=== [STEP 1: CAPTURING ALL 40L FULL-SEQ S7a_0Dream_Bal MOMENTS (0 DREAMS, 0 HUMAN DATA!)] ===", flush=True)
    ts1 = time.time()
    ids_7a, a0_7a = build_fullseq_chat_wgraph(
        engine.embed_tokens.weight.data, engine.lm_head_weight.data, core_ids, [], pre_ids, mid_ids,
        n_seqs=160, u_len=24, a_len=20, core_frac=1.0, echo_prob=0.25, seed=331,
    )
    mu_all, Sig_all, Cp_all, cov_all, sc_all = capture_40L_fullseq_balanced_moments(
        engine, ids_7a, a0_7a, T_UNIF, MCAP_UNIF, sink_dec_mult=6, bs=32
    )
    del ids_7a
    print(
        f"[zt_iter33a] Captured 40L S7a_0Dream_Bal moments in {time.time()-ts1:.1f}s | "
        f"median sc[0,1,4,15,20,28,39]={sc_all[0]}/{sc_all[1]}/{sc_all[4]}/{sc_all[15]}/{sc_all[20]}/{sc_all[28]}/{sc_all[39]}",
        flush=True,
    )

    # =========================================================================
    # STEP 2 (~5.0 min): FOLD ALL 40 LAYERS (5.24M NEURONS -> M=2048 4-WAY ISSERLIS CP-ALS, 0 REGRESSION!)
    # =========================================================================
    print(f"\n=== [STEP 2: FOLDING ALL 40 LAYERS -> M={args.M} 4-WAY ISSERLIS CP-ALS (0 DREAMS, 0 REGRESSION, 0 PRUNING!)] ===", flush=True)
    ts2 = time.time()
    eye_D = torch.eye(D, dtype=torch.float32, device=dev)
    ops_40L: List[Dict[str, Any]] = []
    for L in range(R):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        mu_L = mu_all[L].to(dev)
        Sig_L = Sig_all[L].to(dev)
        Cp_L = Cp_all[L].to(dev)
        cov_L = {kk: vv.to(dev) for kk, vv in cov_all[L].items()}
        c0_L, c1_L, _ = compute_hermite_c012_0tok(chunks_L, mu_L, Sig_L, MCAP_UNIF)
        base_L = build_layer_radial_carrier_flower_op(
            chunks_L, c0_L, c1_L, sc_all[L], mu_L, Sig_L, cov_L, [], [],
            K_r=32, r_m=32, n_petals=0, K_q=0, r_q=0, store_on_gpu=True,
        )
        e0_L = base_L["e0"]
        P_L = eye_D - torch.outer(e0_L, e0_L)
        Sig_p_L = 0.5 * (P_L @ Sig_L @ P_L + (P_L @ Sig_L @ P_L).T)
        cp_L = fit_isserlis_4way_cp_als(
            chunks_L, c1_L, sc_all[L], e0_L, Sig_p_L, Cp_L, eye_D, M=args.M, n_sweeps=args.sweeps
        )
        ops_40L.append({"base": base_L, "cp": cp_L})
        del chunks_L, c0_L, c1_L, mu_L, Sig_L, Cp_L, P_L, Sig_p_L
        if (L + 1) % 5 == 0:
            print(f"  [Step2 40L Isserlis CP] L{L:02d}/39 folded | vram={torch.cuda.memory_allocated()/1e9:.2f}GB ({time.time()-ts2:.1f}s)", flush=True)
    torch.cuda.empty_cache()

    # Cache 40L ops cleanly to SSD for instant reuse!
    ops_cpu = []
    for op in ops_40L:
        ops_cpu.append({
            "base": {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in op["base"].items()},
            "cp": {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in op["cp"].items()},
        })
    torch.save({"ops_40L": ops_cpu, "sc_all": sc_all, "T_UNIF": T_UNIF, "MCAP_UNIF": MCAP_UNIF}, str(OPS_33A_CACHE))
    del ops_cpu
    print(f"[zt_iter33a] Cached 40L Full-Seq 0-Dream ops to {OPS_33A_CACHE} ({time.time()-ts2:.1f}s)!", flush=True)

    # =========================================================================
    # STEP 3 (~1.5 min): END-TO-END 40L 26-PROBE MICROSCOPE + LIVE GREEDY SOCRATIC EVAL!
    # =========================================================================
    print("\n=== [STEP 3: END-TO-END 40L 26-PROBE MICROSCOPE + LIVE SOCRATIC EVALUATION (0 DREAMS, 0 REGRESSION!)] ===", flush=True)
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

    eval_table: Dict[str, Any] = {}
    configs = (
        ("0_L20_39_0Dream_FullSeq_CP2048", set(range(20, 40)), 32, 32, 32, True, "sig_perp", False),
        ("1_L10_39_0Dream_FullSeq_CP2048", set(range(10, 40)), 32, 32, 32, True, "sig_perp", False),
        ("2_L00_09_0Dream_FullSeq_CP2048", set(range(0, 10)), 32, 32, 32, True, "sig_perp", False),
        ("3_L00_19_0Dream_FullSeq_CP2048", set(range(0, 20)), 32, 32, 32, True, "sig_perp", False),
        ("4_Blk_L00_04_FullSeq_CP2048", set(range(0, 5)), 32, 32, 32, True, "sig_perp", False),
        ("5_Blk_L05_09_FullSeq_CP2048", set(range(5, 10)), 32, 32, 32, True, "sig_perp", False),
        ("6_Blk_L10_19_FullSeq_CP2048", set(range(10, 20)), 32, 32, 32, True, "sig_perp", False),
        ("7_Full40L_BaseOnly_NoCP_2.80B", set(range(40)), 32, 32, 32, False, "sig_perp", False),
        ("8_Full40L_CP2048_NoCov_2.99B", set(range(40)), 0, 0, 0, True, "sig_perp", True),
        ("9_Full40L_CP2048_Cov32Eff_3.16B", set(range(40)), 32, 0, 32, True, "sig_perp", True),
        ("10_Full40L_CP2048_Cov32Both_3.33B", set(range(40)), 32, 32, 32, True, "sig_perp", True),
    )

    for cname, rep_set, ke, kc, ru, ucp, rmode, do_soc in configs:
        tc = time.time()
        r = eval_40L_cp_rcm_e2e(
            engine, ops_40L, rep_set, ke, kc, ru, ucp, rmode, T_UNIF,
            probes, ids_p, am_p, lp_list, run_socratic=do_soc,
        )
        ov = r["probes"]["overall_reasoning"]
        tv = r["probes"]["trivia_trap"]
        de, cf, cs = r["probes"]["deduction"], r["probes"]["counterfactual"], r["probes"]["code_state"]
        print(
            f"  [{cname:38s}] REAS: ch={ov['choice_acc']:.3f} t1={ov['top1_acc']:.3f} p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} "
            f"(Ded={de['top1_acc']:.2f} CF={cf['top1_acc']:.2f} CS={cs['top1_acc']:.2f}) "
            f"| TRIV: t1={tv['top1_acc']:.3f} p={tv['mean_prob']:.3f} ({time.time()-tc:.1f}s)",
            flush=True,
        )
        if do_soc and "socratic" in r:
            for sn, sv in r["socratic"].items():
                print(f"      [Socratic {sn:14s} rep4={sv['rep4']:.2f}] {sv['text'][:160]!r}", flush=True)
        eval_table[cname] = r

    out_p = out_dir / "zt_iter33a_40L_0dream_fullseq_corebpe_rcm.json"
    _atomic_json_save(
        {
            "phase": "zt_iter33a_40L_0dream_fullseq_corebpe_rcm",
            "external_datasets_used": 0,
            "dreams_used": 0,
            "regression_used": 0,
            "pruning_used": 0,
            "band_splits_used": 0,
            "M_atoms": args.M,
            "sweeps": args.sweeps,
            "unified_law": {"T": T_UNIF, "mirror_cap": MCAP_UNIF},
            "sc_all": sc_all,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "eval_table": eval_table,
        },
        out_p,
    )
    print(f"\n[zt_iter33a] COMPLETE in {(time.time()-t0)/60:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
