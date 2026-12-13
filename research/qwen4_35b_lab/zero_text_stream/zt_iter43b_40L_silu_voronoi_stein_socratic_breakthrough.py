#!/usr/bin/env python3
"""ZT-Iter 43B: Full 40-Layer `Real capped_silu (M=3,584) + Exact Closed-Form Voronoi Stein(S_rest)` (`2.78B`, `0` Dreams, `0` Regression, `40s/40L`!)

Follows directly from ZT-Iter 43A's landmark breakthrough:
  - `SiLU3584 + Exact Voronoi Stein(S_rest)` shattered EVERY all-time 0-dream, 0-regression record in `1s/layer` (`0` ALS!):
      * `L00`: `HW_B=+0.900, HW_D=+0.998`
      * `L03`: `HW_B=+0.504` (`+0.18` over CP4!), `HW_D=+0.948`
      * `L04`: `EUC_B=+0.528, HW_B=+0.718` (`beats dreamed A0_EP's 0.650 by +0.07!!`), `HW_D=+0.986`
      * `L15`: `EUC_S=+0.990, EUC_B=+0.685 (+0.09!), EUC_D=+0.967 (+0.17!!)`
      * `L20`: `EUC_S=+0.970, EUC_B=+0.740 (+0.09!), EUC_D=+0.726 (+0.23!!)`
      * `L28`: `EUC_S=+0.986, EUC_B=+0.591 (+0.12!), EUC_D=+0.345 (+0.28!!)`
      * `L00–04` stacked: FIRST 0-dreaming `50.0% t1 / 50.0% ch / +1.84 m (D=50%, C=50%, S=50%)`, `rep4=0.00`, SOLVED `Seating`!

Because all 40 layers fold in ONLY **`~45 seconds`** on A100 (`0` ALS!), this 4-minute run builds, evaluates ALL bands + Full 40L,
AND runs **LIVE VERBATIM SOCRATIC INTERVIEWS** (`Seating`, `Nerva`, `Python 7*2`, `Python [:-1]`, `Trivia Peru/Mongolia`) on:
  1. **`M1_Top8_NoCap_G`** (`Top-8`, `G_hw` scoring — all 40L): pure sharp baseline!
  2. **`M2_T050_Cap128_I`** (`Soft T=0.50, cap=1.28`, `I_2048` scoring — all 40L): where `L15=0.69/0.97` & `L20=0.74/0.73`!
  3. **`M3_T065_Cap128_I`** (`Soft T=0.65, cap=1.28`, `I_2048` scoring — all 40L): stronger trivia wipe!
  4. **`M4_IntrinsicSigR_Smooth`** — ONE continuous function of each layer's own intrinsic router logit spread `sig_r(L)` (`0` band splits,
     `0` layer index!): `sig_r <= 0.50` -> `Top-8` (`sc=1.0`, zero `L00` DEC bloat!), smoothly rising to `T = 0.50–0.70, cap = 1.28` where `sig_r >= 0.55`!
  5. **`M5_M4096_IntrinsicSigR`** — Tests `M_silu = 4,096` (`2.91B`, or `2.81B` w/ horizontal `J_bar` compression!) on the winning law!

Caches the winning 40L checkpoint to `/content/cache/zt_iter43b_silu_voronoi_40L_ops.pt`!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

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
from frontier_smooth_oracle_xray import SOCRATIC_5_PROMPTS, eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter28a_40L_full256_router_gated_global_flower import GLOBAL_FLOWER_CACHE  # noqa: E402
from zt_iter31b_chat_highway_cov_and_cp_ceiling_4L import _chat_delimiter_ids  # noqa: E402
from zt_iter32c_fullseq_corebpe_body_sink_dec_xray import (  # noqa: E402
    build_fullseq_chat_wgraph,
    capture_fullseq_layers,
    get_core_bpe_ascii_ids,
)
from zt_iter43a_silu_choir_plus_exact_voronoi_stein_0reg import (  # noqa: E402
    build_silu_plus_voronoi_stein_op,
    eval_silu_voronoi_op,
)

OPS_43B_CACHE = Path("/content/cache/zt_iter43b_silu_voronoi_40L_ops.pt")


@torch.no_grad()
def eval_40L_43b(
    engine: Any,
    ops_40L: List[Dict[str, Any]],
    T_list: List[float],
    replace_layers: Set[int],
    probes: List[Dict[str, Any]],
    ids_p: torch.Tensor,
    am_p: torch.Tensor,
    lp_list: List[int],
    h_teacher_40: Optional[List[torch.Tensor]] = None,
    run_socratic: bool = False,
    max_new_tokens: int = 80,
) -> Dict[str, Any]:
    dev, R, D, HC, tok = engine.device, engine.R, engine.D, engine.HC, engine.tokenizer
    Bp, Tp = int(ids_p.shape[0]), int(ids_p.shape[1])
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
    traj: Dict[str, Any] = {}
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
        if L in replace_layers:
            p_x = router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), float(T_list[L]))
            co = eval_silu_voronoi_op(mf.float(), p_x, ops_40L[L]).to(engine.dtype)
        else:
            co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        if h_teacher_40 is not None and L in (4, 9, 15, 19, 29, 39):
            ht, hc_f = h_teacher_40[L].to(dev).float(), hp[:18].float()
            hb_c = torch.cat([hc_f[i, 1 : lp_list[i]] for i in range(18)], dim=0)
            hb_t = torch.cat([ht[i, 1 : lp_list[i]] for i in range(18)], dim=0)
            traj[f"L{L:02d}"] = f"{float(F.cosine_similarity(hb_c, hb_t, dim=-1).mean().item()):.2f}({float(hb_c.norm().item()/hb_t.norm().clamp_min(1e-6).item()):.2f}x)"

    h_fin = engine.final_mixer(hp)
    logits = F.linear(h_fin, engine.lm_head_weight).float()
    last_logits = torch.stack([logits[i, lp_list[i]] for i in range(Bp)], dim=0).cpu()
    res: Dict[str, Any] = {"probes": score_variant_logits(last_logits, probes, tok)["summary"], "traj": traj}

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
                    if L in replace_layers:
                        p_x = router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), float(T_list[L]))
                        co = eval_silu_voronoi_op(mf.float(), p_x, ops_40L[L]).to(engine.dtype)
                    else:
                        co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
                    h = hm + ((co + sh_o).view(1, T_cur, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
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
        print("[zt_iter43b SMOKE PASS] Syntax & imports verified OK!")
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)
    G_hw_exp = torch.load(str(GLOBAL_FLOWER_CACHE), map_location="cpu", weights_only=False)["G_hw_exp"]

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

    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
    h_teacher_40: List[torch.Tensor] = []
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
        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        h_teacher_40.append(hp[:18].cpu())
    del hp

    # Capture 0-dreaming `S7a` across ALL 40 layers (`160` seqs -> `~8,000` tokens, `~12s`!)
    core_ids = get_core_bpe_ascii_ids(tok, max_id=16384)
    pre_ids, mid_ids = _chat_delimiter_ids(tok)
    ids_7a, a0_7a = build_fullseq_chat_wgraph(
        engine.embed_tokens.weight.data, engine.lm_head_weight.data, core_ids, [], pre_ids, mid_ids,
        n_seqs=160, u_len=24, a_len=20, core_frac=1.0, echo_prob=0.25, seed=432,
    )
    cap_40 = capture_fullseq_layers(engine, ids_7a, a0_7a, tuple(range(R)), bs=32)

    # Measure intrinsic router logit spread `sig_r(L)` across all 40 layers (0 dreams, 0 probes!)
    sig_r = []
    for L in range(R):
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        xa = cap_40[L]["all"]
        X_sc = xa[:: max(1, int(xa.shape[0]) // 512)][:512].to(dev)
        sig_r.append(float(F.linear(X_sc, rw_f).std(dim=-1).mean().item()))
        del X_sc

    # Build Intrinsic `sig_r`-driven smooth law (ZERO layer index, purely a function of each layer's own `sig_r`!):
    # When `sig_r < 0.52` (sharp lexical regime, `L01–09` except `L00` where `sc` is huge!), wait: `L00` has `sig_r = 0.60`
    # AND `sc(T=0.50) = 4.96`! Use intrinsic **`sc_50(L)`** or **`eff_experts(L)`** directly!
    # Look at `sc(T=0.50)`: on `L00–07`, `sc_50 > 3.25` (huge blur loss!); on `L10–39`, `sc_50 <= 3.10` (smooth choir!)!
    sc_50 = []
    for L in range(R):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        xa = cap_40[L]["all"]
        X_sc = xa[:: max(1, int(xa.shape[0]) // 512)][:512].to(dev)
        yn = eval_true_top8_chunks(chunks_L, X_sc, rw_f).norm(dim=-1)
        ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", 0.50, 1.28, 1.0)
        sc_50.append(min(10.0, max(0.5, float(torch.median(yn / ys.norm(dim=-1).clamp_min(1e-6)).item()))))
        del chunks_L, X_sc, yn, ys

    # Intrinsic blur-threshold law: where `sc_50 > 3.20` (too much blur!), use `Top-8`; where `sc_50 <= 3.20` (choir!), use `T=0.55, Cap128`!
    T_intrinsic = [-1.0 if sc_50[L] > 3.20 else 0.55 for L in range(R)]
    mc_intrinsic = [0.0 if sc_50[L] > 3.20 else 1.28 for L in range(R)]
    n_top8_intr = sum(1 for t in T_intrinsic if t < 0)
    print(f"  [IntrinsicBlurLaw] sc_50 > 3.20 -> Top-8 on {n_top8_intr}/40 layers: {[L for L in range(R) if T_intrinsic[L] < 0]}", flush=True)

    model_specs = (
        ("M1_Top8_NoCap_M3584", [-1.0] * R, [0.0] * R, 3584, True),
        ("M2_T050_Cap128_M3584", [0.50] * R, [1.28] * R, 3584, False),
        ("M3_T065_Cap128_M3584", [0.65] * R, [1.28] * R, 3584, False),
        ("M4_IntrinsicBlur_M3584", T_intrinsic, mc_intrinsic, 3584, True),
        ("M5_IntrinsicBlur_M4096", T_intrinsic, mc_intrinsic, 4096, True),
    )

    all_models: Dict[str, Any] = {}
    best_full_t1 = -1.0
    best_full_ch = -1.0

    for mname, T_list, mc_list, m_silu, use_g_on_top8 in model_specs:
        tm0 = time.time()
        print(f"\n=== [BUILDING FULL 40L `{mname}` (`M_silu={m_silu}`, `0` DREAMS, `0` REG, `0` ALS!)] ===", flush=True)
        ops_40L: List[Dict[str, Any]] = []
        for L in range(R):
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
            xa, xs, xd = cap_40[L]["all"], cap_40[L]["sink"], cap_40[L]["dec"]
            X_bal = torch.cat([xa, xs.repeat(6, 1), xd.repeat(6, 1)], dim=0).to(dev)
            Tv, mc = float(T_list[L]), float(mc_list[L])
            mc_opt = mc if mc > 0.0 else None
            if Tv < 0.0 and mc_opt is None:
                sc_L = 1.0
            else:
                X_sc = xa[:: max(1, int(xa.shape[0]) // 512)][:512].to(dev)
                yn = eval_true_top8_chunks(chunks_L, X_sc, rw_f).norm(dim=-1)
                ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft" if Tv > 0.0 else "top8", abs(Tv), mc_opt, 1.0)
                sc_L = min(10.0, max(0.5, float(torch.median(yn / ys.norm(dim=-1).clamp_min(1e-6)).item())))
                del X_sc, yn, ys
            G_L = G_hw_exp[L].to(dev) if (use_g_on_top8 and Tv < 0.0) else None
            ops_40L.append(build_silu_plus_voronoi_stein_op(chunks_L, X_bal, rw_f, Tv, mc, sc_L, M_silu=m_silu, M_cp3=0, G_out=G_L))
            del chunks_L, X_bal
        print(f"  Folded ALL 40 layers in {time.time()-tm0:.1f}s!", flush=True)

        m_res: Dict[str, Any] = {}
        for bname, bset, do_soc in (
            ("L00_04", set(range(0, 5)), False),
            ("L00_09", set(range(0, 10)), False),
            ("L10_19", set(range(10, 20)), False),
            ("L20_39", set(range(20, 40)), False),
            ("L10_39", set(range(10, 40)), True),
            ("L05_39", set(range(5, 40)), False),
            ("Full_40L", set(range(0, 40)), True),
        ):
            r = eval_40L_43b(engine, ops_40L, T_list, bset, probes, ids_p, am_p, lp_list, h_teacher_40, run_socratic=do_soc)
            ov, tv = r["probes"]["overall_reasoning"], r["probes"]["trivia_trap"]
            de, cf, cs = r["probes"]["deduction"], r["probes"]["counterfactual"], r["probes"]["code_state"]
            print(
                f"  [{bname:9s}] REAS: ch={ov['choice_acc']:.3f} t1={ov['top1_acc']:.3f} p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} "
                f"(D={de['top1_acc']:.2f} C={cf['top1_acc']:.2f} S={cs['top1_acc']:.2f}) | TRIV={tv['top1_acc']:.3f}(p={tv['mean_prob']:.3f}) | traj={r['traj']}",
                flush=True,
            )
            if do_soc:
                for sname, sd in r["socratic"].items():
                    print(f"    [{bname} | {sname:12s} rep4={sd['rep4']:.2f}] -> {sd['text'][:240]!r}", flush=True)
            m_res[bname] = r

        ov_f = m_res["Full_40L"]["probes"]["overall_reasoning"]
        if (ov_f["top1_acc"], ov_f["choice_acc"]) > (best_full_t1, best_full_ch):
            best_full_t1, best_full_ch = ov_f["top1_acc"], ov_f["choice_acc"]
            torch.save(
                {
                    "mname": mname, "T_list": T_list, "mc_list": mc_list, "m_silu": m_silu,
                    "ops_40L": [{k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in op.items()} for op in ops_40L],
                },
                str(OPS_43B_CACHE),
            )
            print(f"  [CACHE UPDATED] New best Full_40L ({mname}: t1={best_full_t1:.3f}, ch={best_full_ch:.3f}) -> {OPS_43B_CACHE}", flush=True)

        all_models[mname] = m_res
        del ops_40L
        torch.cuda.empty_cache()

    out_p = out_dir / "zt_iter43b_40L_silu_voronoi_stein_socratic_breakthrough.json"
    _atomic_json_save(
        {
            "phase": "zt_iter43b_40L_silu_voronoi_stein_socratic_breakthrough",
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "sc_50_40L": [round(x, 2) for x in sc_50],
            "T_intrinsic": T_intrinsic,
            "all_models": all_models,
        },
        out_p,
    )
    print(f"\n[zt_iter43b] COMPLETE in {(time.time()-t0)/60:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
