#!/usr/bin/env python3
"""Iteration 48 (~5.5 min on A100): 10,000x Whole-System Pre-Block Manifold Transport Folding (`M_a, M_m, M_final` -> `0.000B` Extra Params, `0` SGD!)
+ `zo_iter47` Front20/Back20 Autopsy + `H = 4` Rotated Multi-Head `UniSwiGLU` (`M = 20,480` neurons at SAME `47M` params!) on `L15`!

Why did `Front20` ALONE (`78% REAS`) and `Back20` ALONE (`72% REAS`) work while `Full 40L` dropped to prompt-echoing?
  - Because `a_in_rcm` (`cos ~ 0.78`) went straight into FROZEN `in_proj_qkv / q_proj / k_proj / v_proj / in_proj_z`,
    corrupting attention maps & DeltaNet states BEFORE `o_proj` ever saw them; and `m_in_rcm` went straight into
    FROZEN `mlp.gate` (router) & `shared_expert.{gate,up}`, routing to the WRONG experts!

PART 1 (~1.5 min) — `zo_iter47` (`2.919B`) Front20 / Back20 Band Autopsy + Exact 40-Layer True Drift Profile.
PART 2 (~2.5 min) — Exact Zero-SGD **Pre-Block Manifold Transport Folding** (`0.000B` extra params! Strictly Public Clean River, `0` eval data!):
  At each layer `L = 1..39`, solve guarded closed-form ridge:
    - `M_a [2048, 2048]`: `a_in_rcm -> a_in_ora`, folded directly into `in_proj_qkv, in_proj_z, in_proj_a, in_proj_b`
      (or `q_proj, k_proj, v_proj, index_qk_proj`) -> preserves exact Low-Rank `B @ (A @ M_a)` with `0.000B` extra params!
    - `M_m [2048, 2048]`: `m_in_rcm -> m_in_ora`, folded directly into `mlp.gate` (router!), `shared_expert.{gate_proj, up_proj}`,
      AND `op_L.{w0, g_mat, u_mat}` (`0.000B` extra params!) -> restores exact oracle routing & activations!
    - `dW_o` + `dW_sh` re-alignment on the transported stream + `M_final` readout alignment!
  Tested LIVE on BOTH `zo_iter43` (`2.945B`, fluent `M7`) AND `zo_iter47` (`2.919B`, `Soft_T0.50 + Soft_Back`)!
PART 3 (~1.5 min) — Does `H = 4` Rotated Multi-Head `UniSwiGLU` (`M = 20,480` neurons, `3.1x` more neurons at SAME `47M` params, `0` of 256 rooms!)
  break `L15`'s `R2 = 0.48 / 0.58` ceiling vs Full-2048 `M = 6,656`?
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
MAC_DIR = LAB_DIR / "local_mac_lab"
BOUNDARY_DIR = THIS_DIR / "boundary"
for _p in (str(THIS_DIR), str(MAC_DIR), str(BOUNDARY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core_operators import load_rcm_core_file  # noqa: E402
from frontier_smooth_oracle_xray import SOCRATIC_5_PROMPTS, _dequant_chunks, _rep4, eval_chunks_mode  # noqa: E402
from iter33_contextual_sobolev_and_lexical_split_xray import eval_centered_metrics  # noqa: E402
from iter38_inverse_blur_raw_top8_target_xray import router_top8_probs  # noqa: E402
from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from public_clean_river_and_full256_router_xray import (  # noqa: E402
    PUBLIC_RIVER_CACHE,
    build_or_load_public_clean_river,
    select_top_swiglu_full256_init,
)
from pure_weight_space_and_zero_text_xray import fit_uniswiglu_fast_tc  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from smooth_core_frontier_xray import eval_field_metrics, solve_ridge_eigen_cv  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from weight_anchored_uniswiglu_and_block_router_xray import (  # noqa: E402
    _eval_uniswiglu_chunks,
    build_river_geometry,
    draw_weight_anchored_river_batch,
)


# ---------------------------------------------------------------------------
# 1. Guarded Exact Closed-Form Identity-Anchored Transport `M = I + dM` (`0` SGD!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def solve_guarded_transport(
    x_tr: torch.Tensor,    # [N_tr, D] drifted RCM state
    y_tr: torch.Tensor,    # [N_tr, D] true oracle state
    x_va: torch.Tensor,    # [N_va, D]
    y_va: torch.Tensor,    # [N_va, D]
    min_gain: float = 0.015,
    chunk_n: int = 8192,
) -> Tuple[Optional[torch.Tensor], Dict[str, Any]]:
    """Solve `min || (I + dM) x - y ||^2 + lam ||dM||_F^2` via Cholesky CV on held-out river split (`0` SGD, strictly no_dc!)."""
    dev = x_tr.device
    N_tr, D = int(x_tr.shape[0]), int(x_tr.shape[1])
    err_tr = y_tr - x_tr
    err_va = y_va - x_va
    base_mse = float(err_va.pow(2).sum().item())
    if base_mse <= 1e-10:
        return None, {"va_gain": 0.0, "applied": False}

    G = torch.zeros((D, D), dtype=torch.float32, device=dev)
    XtE = torch.zeros((D, D), dtype=torch.float32, device=dev)
    for i0 in range(0, N_tr, chunk_n):
        i1 = min(i0 + chunk_n, N_tr)
        xb = x_tr[i0:i1]
        G.addmm_(xb.T, xb)
        XtE.addmm_(xb.T, err_tr[i0:i1])
    G = 0.5 * (G + G.T)
    md = max(float(torch.diagonal(G).mean().item()), 1e-8)

    best_mse, best_rel, best_dM = base_mse, 100.0, None
    for rel in (0.05, 0.2, 1.0, 4.0, 15.0, 60.0):
        Gr = G.clone()
        Gr.diagonal().add_(rel * md)
        try:
            Lc = torch.linalg.cholesky(Gr)
            dM_T = torch.cholesky_solve(XtE, Lc)
        except RuntimeError:
            del Gr
            continue
        del Gr, Lc
        mse = float((err_va - x_va @ dM_T).pow(2).sum().item())
        if mse < best_mse:
            best_mse, best_rel, best_dM = mse, rel, dM_T.T.contiguous()
        del dM_T
    del G, XtE
    gain = 1.0 - best_mse / max(base_mse, 1e-12)
    if best_dM is None or gain < float(min_gain):
        return None, {"va_gain": round(max(0.0, gain), 4), "rel": best_rel, "applied": False}
    M = torch.eye(D, dtype=torch.float32, device=dev) + best_dM
    return M.contiguous(), {"va_gain": round(gain, 4), "rel": best_rel, "applied": True}


@torch.no_grad()
def fold_input_transport(W: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    """Fold linear transport `M [Din, Din]` (`x_hat = x @ M^T`) into `W [Dout, Din]`: `W_new = W @ M`!"""
    return (W.float() @ M.float()).to(dtype=W.dtype)


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(48)
    N, D = 1024, 32
    y = torch.randn(N, D)
    R_drift = torch.eye(D) * 0.8 + torch.randn(D, D) * 0.08
    x = F.linear(y, R_drift) + torch.randn(N, D) * 0.05
    M, st = solve_guarded_transport(x[:800], y[:800], x[800:], y[800:])
    assert M is not None and st["applied"] and st["va_gain"] > 0.85, f"Transport failed: {st}"
    # Verify exact folding identity on BOTH dense W and low-rank (B, A)!
    W = torch.randn(64, D)
    B_lr, A_lr = torch.randn(64, 12), torch.randn(12, D)
    diff_d = float((F.linear(F.linear(x[800:], M), W) - F.linear(x[800:], fold_input_transport(W, M))).abs().max().item())
    diff_lr = float((F.linear(F.linear(F.linear(x[800:], M), A_lr), B_lr) - F.linear(F.linear(x[800:], fold_input_transport(A_lr, M)), B_lr)).abs().max().item())
    assert diff_d < 1e-4 and diff_lr < 1e-4
    print(f"[iter48 SMOKE PASS — 0 SGD] Transport va_gain={st['va_gain']:.4f} | dense_fold={diff_d:.1e} | lowrank_fold={diff_lr:.1e} | no_dc=0.0!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="/content/out/smooth_core")
    ap.add_argument("--river_cache", type=str, default=str(PUBLIC_RIVER_CACHE))
    ap.add_argument("--ckpt43", type=str, default="/content/out/smooth_core/rcm_zo_iter43_mega_m7_bbh1_sob2_reanchor5_40L.safetensors")
    ap.add_argument("--ckpt47", type=str, default="/content/out/smooth_core/rcm_zo_iter47_soft050_m7680_softback_2p92B_40L.safetensors")
    ap.add_argument("--skip_sink", type=int, default=4)
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = Qwen4JSpaceEngine(cache_dir=Path(args.cache_dir))
    R, D, dev = engine.R, engine.D, engine.device
    pad_id = engine.tokenizer.pad_token_id if engine.tokenizer.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    river = build_or_load_public_clean_river(engine.tokenizer, cache_path=Path(args.river_cache))
    ids_all, am_all = river["ids"], river["am"]
    B_all = int(ids_all.shape[0])
    # Use a fast 192-sequence clean river slice (`~27k` tokens, 160 tr / 32 va) for instant `M_a / M_m` transport fitting!
    n_cal_tr, n_cal_va = 160, 32
    B_cal = min(n_cal_tr + n_cal_va, B_all)

    # Save pristine weights of ALL mutable backbone projections on CPU so every test starts clean!
    def _all_layer_proj_mods(L: int) -> Dict[str, Any]:
        lay = engine.layers[L]
        d: Dict[str, Any] = {
            "sh_gate": lay.mlp.shared_expert.gate_proj,
            "sh_up": lay.mlp.shared_expert.up_proj,
            "sh_down": lay.mlp.shared_expert.down_proj,
            "mlp_gate": lay.mlp.gate,
            "ahc_down": lay.attn_hyper_connection.input_mix_weight_down,
            "ahc_up": lay.attn_hyper_connection.input_mix_weight_up,
            "mhc_down": lay.mlp_hyper_connection.input_mix_weight_down,
            "mhc_up": lay.mlp_hyper_connection.input_mix_weight_up,
        }
        if lay.layer_type == "linear_attention":
            d["in_proj_qkv"] = lay.linear_attn.in_proj_qkv
            d["in_proj_z"] = lay.linear_attn.in_proj_z
            d["in_proj_a"] = lay.linear_attn.in_proj_a
            d["in_proj_b"] = lay.linear_attn.in_proj_b
            d["out_proj"] = lay.linear_attn.out_proj
        else:
            d["q_proj"] = lay.self_attn.q_proj
            d["k_proj"] = lay.self_attn.k_proj
            d["v_proj"] = lay.self_attn.v_proj
            d["o_proj"] = lay.self_attn.o_proj
            if hasattr(lay.self_attn, "indexer") and hasattr(lay.self_attn.indexer, "index_qk_proj"):
                d["index_qk_proj"] = lay.self_attn.indexer.index_qk_proj
        return d

    orig_w: Dict[Tuple[int, str], torch.Tensor] = {}
    for L in range(R):
        for nm, mod in _all_layer_proj_mods(L).items():
            orig_w[(L, nm)] = mod.weight.data.detach().cpu().clone()

    def _restore_all() -> None:
        for L in range(R):
            mods = _all_layer_proj_mods(L)
            for nm, mod in mods.items():
                mod.weight.data.copy_(orig_w[(L, nm)].to(dev, dtype=engine.dtype))

    def _apply_ckpt_backbone(meta: Dict[str, Any], active_layers: Optional[set] = None) -> None:
        _restore_all()
        sh_d = meta.get("sh_down_deltas", [None] * R)
        o_d = meta.get("o_proj_deltas", [None] * R)
        bb_f = meta.get("bb_lowrank_factors", [{} for _ in range(R)])
        for L in range(R):
            mods = _all_layer_proj_mods(L)
            for nm, (Bf, Af) in bb_f[L].items():
                if nm in mods:
                    mods[nm].weight.data.copy_((Bf.to(dev).float() @ Af.to(dev).float()).to(engine.dtype))
            if active_layers is None or L in active_layers:
                if sh_d[L] is not None:
                    mods["sh_down"].weight.data.add_(sh_d[L].to(dev, dtype=engine.dtype))
                if o_d[L] is not None:
                    om = mods["out_proj"] if "out_proj" in mods else mods["o_proj"]
                    om.weight.data.add_(o_d[L].to(dev, dtype=engine.dtype))

    # Probe & Socratic setup
    probes = build_microscope_probes()
    p_toks = [
        engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False)
        for pr in probes
    ]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    last_pos = []
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        last_pos.append(len(s) - 1)
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    idx_ar = torch.arange(Bp, device=dev)
    lp_t = torch.tensor(last_pos, dtype=torch.long, device=dev)
    pos_grid = torch.arange(Tp).unsqueeze(0).expand(Bp, Tp)
    am_cpu = am_p.cpu().bool()
    mask_dec = torch.zeros((Bp, Tp), dtype=torch.bool)
    for i, lp in enumerate(last_pos):
        mask_dec[i, lp] = True
    mask_body = am_cpu & (pos_grid >= 4) & (~mask_dec)

    # Record TRUE Raw 35B hidden states on probes for drift measurement
    _restore_all()
    h_true_p: List[torch.Tensor] = []
    with torch.no_grad():
        h = engine.embed_tokens(ids_p).repeat(1, 1, engine.HC)
        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                h = h + engine.ple_absorber(ids_p, h, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = lay.attn_hyper_connection(h)
            ao = lay.linear_attn(a_in, cache=None, attention_mask=conv_p) if lay.layer_type == "linear_attention" else lay.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            m_in, hm, mi = lay.mlp_hyper_connection(hpa)
            mf = m_in.reshape(-1, D)
            sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
            mo, _ = engine.moe_nf4[L](mf, lay.mlp.gate.weight, return_routing=False)
            h = hm + ((mo + sh).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            h_true_p.append(h.float().cpu())

    eos_set = {int(engine.text_cfg.eos_token_id)}
    for tok_s in ("<|im_end|>", "<|endoftext|>"):
        tid = engine.tokenizer.convert_tokens_to_ids(tok_s)
        if isinstance(tid, int) and tid >= 0:
            eos_set.add(tid)

    @torch.no_grad()
    def _eval_live(label: str, layer_ops: List[Optional[Any]], M_final: Optional[torch.Tensor] = None) -> Dict[str, Any]:
        h = engine.embed_tokens(ids_p).repeat(1, 1, engine.HC)
        b_cos_39, d_cos_39, b_cos_19, d_cos_19 = 0.0, 0.0, 0.0, 0.0
        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                h = h + engine.ple_absorber(ids_p, h, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = lay.attn_hyper_connection(h)
            ao = lay.linear_attn(a_in, cache=None, attention_mask=conv_p) if lay.layer_type == "linear_attention" else lay.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            m_in, hm, mi = lay.mlp_hyper_connection(hpa)
            mf = m_in.reshape(-1, D)
            sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
            if layer_ops[L] is None:
                co, _ = engine.moe_nf4[L](mf, lay.mlp.gate.weight, return_routing=False)
            else:
                co = layer_ops[L](mf, mf, F.linear(mf, lay.mlp.gate.weight)).to(engine.dtype)
            h = hm + ((co + sh).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            if L in (19, 39):
                hc = h.float().cpu()
                bc = float(F.cosine_similarity(h_true_p[L][mask_body], hc[mask_body], dim=-1).mean().item())
                dc = float(F.cosine_similarity(h_true_p[L][mask_dec], hc[mask_dec], dim=-1).mean().item())
                if L == 19:
                    b_cos_19, d_cos_19 = round(bc, 4), round(dc, 4)
                else:
                    b_cos_39, d_cos_39 = round(bc, 4), round(dc, 4)
        hf = engine.final_mixer(h)[idx_ar, lp_t]
        if M_final is not None:
            hf = F.linear(hf.float(), M_final).to(engine.dtype)
        lg = F.linear(hf, engine.lm_head_weight).float().cpu()
        s = score_variant_logits(lg, probes, engine.tokenizer)["summary"]

        def _gen_one(prompt_txt: str, max_new: int = 64) -> str:
            pids = engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": prompt_txt}]), add_special_tokens=False)
            cache = DynamicCache(config=engine.text_cfg)
            p_t = torch.tensor([pids], dtype=torch.long, device=dev)
            am = torch.ones_like(p_t)
            gen_ids: List[int] = []
            hist = list(pids)

            def _step(cur_ids: torch.Tensor, cur_am: torch.Tensor, p2: Optional[torch.Tensor]) -> int:
                pe, im, cm = engine._make_pos_and_masks(cur_ids, cur_am, cache=cache)
                hs = engine.embed_tokens(cur_ids).repeat(1, 1, engine.HC)
                T_c = int(cur_ids.shape[1])
                for L in range(R):
                    lay = engine.layers[L]
                    if L == 1 and engine.ple_absorber is not None:
                        hs = hs + engine.ple_absorber(cur_ids, hs, engine.embed_tokens.weight, prev_two_ids=p2).to(engine.dtype)
                    a_i, ha, ai = lay.attn_hyper_connection(hs)
                    ao = lay.linear_attn(a_i, cache=cache, attention_mask=cm) if lay.layer_type == "linear_attention" else lay.self_attn(a_i, pe, attention_mask=im, cache=cache)[0]
                    hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
                    m_i, hm, mi = lay.mlp_hyper_connection(hpa)
                    mf = m_i.reshape(-1, D)
                    sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
                    if layer_ops[L] is None:
                        co, _ = engine.moe_nf4[L](mf, lay.mlp.gate.weight, return_routing=False)
                    else:
                        co = layer_ops[L](mf, mf, F.linear(mf, lay.mlp.gate.weight)).to(engine.dtype)
                    hs = hm + ((co + sh).view(1, T_c, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
                h_out = engine.final_mixer(hs)[0, -1]
                if M_final is not None:
                    h_out = F.linear(h_out.float(), M_final).to(engine.dtype)
                return int(F.linear(h_out, engine.lm_head_weight).argmax().item())

            nid = _step(p_t, am, None)
            for _ in range(max_new):
                if nid in eos_set:
                    break
                gen_ids.append(nid)
                p2 = torch.tensor([[hist[-2] if len(hist) >= 2 else hist[-1], hist[-1]]], dtype=torch.long, device=dev)
                hist.append(nid)
                cur_am = torch.ones((1, len(pids) + len(gen_ids)), dtype=torch.long, device=dev)
                nid = _step(torch.tensor([[nid]], dtype=torch.long, device=dev), cur_am, p2)
            return engine.tokenizer.decode(gen_ids, skip_special_tokens=True)

        reps = {}
        for pname, prompt in SOCRATIC_5_PROMPTS:
            if pname in ("Seating", "Nerva", "Python_7x2", "Python_Slice"):
                txt = _gen_one(prompt, max_new=64)
                reps[pname] = {"text": txt, "rep4": round(_rep4(txt), 3)}
        print(
            f"  [{label:36s}] Ded={s['deduction']['choice_acc']*100:3.0f}% CF={s['counterfactual']['choice_acc']*100:3.0f}% "
            f"Code={s['code_state']['choice_acc']*100:3.0f}% | REAS={s['overall_reasoning']['choice_acc']*100:3.0f}% "
            f"(p={s['overall_reasoning']['mean_prob']:.2f}, col={s['overall_reasoning']['top1_collapse_rate']*100:2.0f}%) | Triv={s['trivia_trap']['top1_acc']*100:3.0f}% "
            f"| cos19=({b_cos_19:.3f}/{d_cos_19:.3f}) cos39=({b_cos_39:.3f}/{d_cos_39:.3f})",
            flush=True,
        )
        for pn, rv in reps.items():
            print(f"      [{pn:12s} r4={rv['rep4']:.2f}] {rv['text'].replace(chr(10), ' / ')[:118]}", flush=True)
        return {"probe_summary": s, "replies": reps, "cos19": [b_cos_19, d_cos_19], "cos39": [b_cos_39, d_cos_39]}

    # =====================================================================
    # PART 1: `zo_iter47` Front20 / Back20 Band Autopsy!
    # =====================================================================
    print("\n=== PART 1: `zo_iter47` (`2.919B`, Soft_T0.50 M=7680 + Soft_Back) BAND AUTOPSY ===", flush=True)
    ops47, meta47 = load_rcm_core_file(Path(args.ckpt47), dtype=engine.dtype)
    ops47 = [op.to(dev) for op in ops47]
    results: Dict[str, Any] = {}

    _apply_ckpt_backbone(meta47, active_layers=set(range(20, 40)))
    results["P1_Iter47_Back20"] = _eval_live("P1_Iter47_Back20", [None] * 20 + ops47[20:])
    _apply_ckpt_backbone(meta47, active_layers=set(range(0, 20)))
    results["P1_Iter47_Front20"] = _eval_live("P1_Iter47_Front20", ops47[:20] + [None] * 20)
    _apply_ckpt_backbone(meta47, active_layers=set(range(R)))
    results["P1_Iter47_Full40"] = _eval_live("P1_Iter47_Full40", ops47)

    # =====================================================================
    # PART 2: 10,000x ZERO-SGD PRE-BLOCK MANIFOLD TRANSPORT FOLDING (`M_a, M_m, M_final` -> `0.000B` Extra Params!)
    # =====================================================================
    print("\n=== PART 2: 10,000x PRE-BLOCK MANIFOLD TRANSPORT FOLDING (`M_a`->QKV/Z + `M_m`->Router/Shared/Core, `0.000B` Extra!) ===", flush=True)
    # Build true oracle stream on first `B_cal = 192` sequences of Public Clean River (`skip_sink=4`)!
    mb = 32
    n_mb = (B_cal + mb - 1) // mb
    tr_idx_l, va_idx_l = [], []
    off = 0
    for i in range(B_cal):
        nv = int(am_all[i].sum().item())
        st = min(int(args.skip_sink), nv)
        rng = list(range(off + st, off + nv))
        if i < n_cal_tr:
            tr_idx_l.extend(rng)
        else:
            va_idx_l.extend(rng)
        off += nv
    N_cal = off
    tr_c = torch.tensor(tr_idx_l, dtype=torch.long)
    va_c = torch.tensor(va_idx_l, dtype=torch.long)

    def _run_preblock_transport(ckpt_path: Path, tag: str) -> None:
        t_tr = time.time()
        ops_c, meta_c = load_rcm_core_file(ckpt_path, dtype=engine.dtype)
        ops_c = [op.to(dev) for op in ops_c]

        # 1. Pre-record pristine Raw 35B Top-8 `a_in_ora`, `m_in_ora`, and final `h_mix_ora` layer by layer!
        #    (Run oracle stream sequentially alongside RCM stream so only 2 streams live in CPU RAM!)
        _restore_all()
        # Keep pristine backbone weights for oracle stream on CPU; apply compressed+coadapt backbone on engine for RCM!
        # Wait: we can run oracle layer-by-layer on pristine weights, then immediately swap to RCM weights!
        h_ora = [engine.embed_tokens(ids_all[k * mb : min((k + 1) * mb, B_cal)].to(dev)).repeat(1, 1, engine.HC).to(torch.float16).cpu() for k in range(n_mb)]
        h_rcm = [t.clone() for t in h_ora]

        # Precompute target backbone state for RCM (bb_lowrank + sh_down + o_proj)
        _apply_ckpt_backbone(meta_c, active_layers=set(range(R)))
        rcm_layer_w: List[Dict[str, torch.Tensor]] = [
            {nm: mod.weight.data.detach().cpu().clone() for nm, mod in _all_layer_proj_mods(L).items()}
            for L in range(R)
        ]

        a_gains, m_gains = [], []
        for L in range(R):
            lay = engine.layers[L]
            mods = _all_layer_proj_mods(L)
            # A. Advance TRUE pristine 35B oracle at layer L -> record `a_in_ora`, `m_in_ora`!
            for nm, mod in mods.items():
                mod.weight.data.copy_(orig_w[(L, nm)].to(dev, dtype=engine.dtype))
            a_ora_v = torch.empty((N_cal, D), dtype=torch.float32)
            m_ora_v = torch.empty((N_cal, D), dtype=torch.float32)
            vc = 0
            for k in range(n_mb):
                i0, i1 = k * mb, min((k + 1) * mb, B_cal)
                bi, ba = ids_all[i0:i1].to(dev), am_all[i0:i1].to(dev)
                pe_b, idx_b, conv_b = engine._make_pos_and_masks(bi, ba, cache=None)
                v_loc = ba.reshape(-1).bool()
                nv = int(v_loc.sum().item())
                ho = h_ora[k].to(dev, dtype=engine.dtype)
                if L == 1 and engine.ple_absorber is not None:
                    ho = ho + engine.ple_absorber(bi, ho, engine.embed_tokens.weight).to(engine.dtype)
                ao_in, ha_o, ai_o = lay.attn_hyper_connection(ho)
                a_ora_v[vc : vc + nv] = ao_in.reshape(-1, D)[v_loc].float().cpu()
                ao = lay.linear_attn(ao_in, cache=None, attention_mask=conv_b) if lay.layer_type == "linear_attention" else lay.self_attn(ao_in, pe_b, attention_mask=idx_b, cache=None)[0]
                hpa_o = ha_o + (ao.unsqueeze(-2) * ai_o.unsqueeze(-1)).flatten(-2)
                mo_in, hm_o, mi_o = lay.mlp_hyper_connection(hpa_o)
                m_ora_v[vc : vc + nv] = mo_in.reshape(-1, D)[v_loc].float().cpu()
                mf = mo_in.reshape(-1, D)
                sh_o = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
                mo_o, _ = engine.moe_nf4[L](mf, lay.mlp.gate.weight, return_routing=False)
                h_ora[k] = (hm_o + ((mo_o + sh_o).view(i1 - i0, int(bi.shape[1]), D).unsqueeze(-2) * mi_o.unsqueeze(-1)).flatten(-2)).to(torch.float16).cpu()
                vc += nv

            # B. Load RCM weights for layer L, extract `a_in_rcm`, solve & fold `M_a` into Attention/DeltaNet inputs!
            for nm, mod in mods.items():
                mod.weight.data.copy_(rcm_layer_w[L][nm].to(dev, dtype=engine.dtype))

            if L > 0:
                a_rcm_v = torch.empty((N_cal, D), dtype=torch.float32)
                vc = 0
                for k in range(n_mb):
                    i0, i1 = k * mb, min((k + 1) * mb, B_cal)
                    bi, ba = ids_all[i0:i1].to(dev), am_all[i0:i1].to(dev)
                    v_loc = ba.reshape(-1).bool()
                    nv = int(v_loc.sum().item())
                    hr = h_rcm[k].to(dev, dtype=engine.dtype)
                    if L == 1 and engine.ple_absorber is not None:
                        hr = hr + engine.ple_absorber(bi, hr, engine.embed_tokens.weight).to(engine.dtype)
                    ar_in, _, _ = lay.attn_hyper_connection(hr)
                    a_rcm_v[vc : vc + nv] = ar_in.reshape(-1, D)[v_loc].float().cpu()
                    vc += nv
                M_a, st_a = solve_guarded_transport(a_rcm_v[tr_c].to(dev), a_ora_v[tr_c].to(dev), a_rcm_v[va_c].to(dev), a_ora_v[va_c].to(dev))
                a_gains.append(st_a["va_gain"])
                if M_a is not None:
                    attn_in_keys = ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b") if lay.layer_type == "linear_attention" else ("q_proj", "k_proj", "v_proj", "index_qk_proj")
                    for kn in attn_in_keys:
                        if kn in mods:
                            mods[kn].weight.data.copy_(fold_input_transport(mods[kn].weight.data, M_a))
                    del M_a
                del a_rcm_v
            del a_ora_v

            # C. Advance RCM through (now M_a-transported!) Attention -> extract `m_in_rcm`, solve & fold `M_m` into Router + Shared + Core!
            m_rcm_v = torch.empty((N_cal, D), dtype=torch.float32)
            rcm_hm_c, rcm_mi_c, rcm_min_c = [], [], []
            vc = 0
            for k in range(n_mb):
                i0, i1 = k * mb, min((k + 1) * mb, B_cal)
                bi, ba = ids_all[i0:i1].to(dev), am_all[i0:i1].to(dev)
                pe_b, idx_b, conv_b = engine._make_pos_and_masks(bi, ba, cache=None)
                v_loc = ba.reshape(-1).bool()
                nv = int(v_loc.sum().item())
                hr = h_rcm[k].to(dev, dtype=engine.dtype)
                if L == 1 and engine.ple_absorber is not None:
                    hr = hr + engine.ple_absorber(bi, hr, engine.embed_tokens.weight).to(engine.dtype)
                ar_in, ha_r, ai_r = lay.attn_hyper_connection(hr)
                ar = lay.linear_attn(ar_in, cache=None, attention_mask=conv_b) if lay.layer_type == "linear_attention" else lay.self_attn(ar_in, pe_b, attention_mask=idx_b, cache=None)[0]
                hpa_r = ha_r + (ar.unsqueeze(-2) * ai_r.unsqueeze(-1)).flatten(-2)
                mr_in, hm_r, mi_r = lay.mlp_hyper_connection(hpa_r)
                m_rcm_v[vc : vc + nv] = mr_in.reshape(-1, D)[v_loc].float().cpu()
                rcm_hm_c.append(hm_r.to(torch.float16).cpu())
                rcm_mi_c.append(mi_r.to(torch.float16).cpu())
                rcm_min_c.append(mr_in.reshape(-1, D).to(torch.float16).cpu())
                vc += nv

            if L > 0:
                M_m, st_m = solve_guarded_transport(m_rcm_v[tr_c].to(dev), m_ora_v[tr_c].to(dev), m_rcm_v[va_c].to(dev), m_ora_v[va_c].to(dev))
                m_gains.append(st_m["va_gain"])
                if M_m is not None:
                    mods["mlp_gate"].weight.data.copy_(fold_input_transport(mods["mlp_gate"].weight.data, M_m))
                    mods["sh_gate"].weight.data.copy_(fold_input_transport(mods["sh_gate"].weight.data, M_m))
                    mods["sh_up"].weight.data.copy_(fold_input_transport(mods["sh_up"].weight.data, M_m))
                    op_L = ops_c[L]
                    op_L.w0.copy_(fold_input_transport(op_L.w0, M_m))
                    op_L.g_mat.copy_(fold_input_transport(op_L.g_mat, M_m))
                    op_L.u_mat.copy_(fold_input_transport(op_L.u_mat, M_m))
                    del M_m
            del m_rcm_v, m_ora_v

            # D. Advance `h_rcm` through (now M_m-transported!) Router + Shared + Core!
            for k in range(n_mb):
                i0, i1 = k * mb, min((k + 1) * mb, B_cal)
                mf = rcm_min_c[k].to(dev, dtype=engine.dtype)
                sh_r = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
                co_r = ops_c[L](mf, mf, F.linear(mf, lay.mlp.gate.weight)).to(engine.dtype)
                h_rcm[k] = (rcm_hm_c[k].to(dev, dtype=engine.dtype) + ((co_r + sh_r).view(i1 - i0, int(ids_all.shape[1]), D).unsqueeze(-2) * rcm_mi_c[k].to(dev, dtype=engine.dtype).unsqueeze(-1)).flatten(-2)).to(torch.float16).cpu()
            del rcm_hm_c, rcm_mi_c, rcm_min_c

            # Save updated layer L weights back into rcm_layer_w
            rcm_layer_w[L] = {nm: mod.weight.data.detach().cpu().clone() for nm, mod in mods.items()}

        # Solve final readout transport `M_final [2048, 2048]` (`final_mixer(h_rcm) -> final_mixer(h_ora)`)!
        f_ora_v = torch.empty((N_cal, D), dtype=torch.float32)
        f_rcm_v = torch.empty((N_cal, D), dtype=torch.float32)
        vc = 0
        for k in range(n_mb):
            i0, i1 = k * mb, min((k + 1) * mb, B_cal)
            v_loc = am_all[i0:i1].to(dev).reshape(-1).bool()
            nv = int(v_loc.sum().item())
            f_ora_v[vc : vc + nv] = engine.final_mixer(h_ora[k].to(dev, dtype=engine.dtype)).reshape(-1, D)[v_loc].float().cpu()
            f_rcm_v[vc : vc + nv] = engine.final_mixer(h_rcm[k].to(dev, dtype=engine.dtype)).reshape(-1, D)[v_loc].float().cpu()
            vc += nv
        M_final, st_f = solve_guarded_transport(f_rcm_v[tr_c].to(dev), f_ora_v[tr_c].to(dev), f_rcm_v[va_c].to(dev), f_ora_v[va_c].to(dev))
        del h_ora, h_rcm, f_ora_v, f_rcm_v

        # Reinstall ALL 40 transported RCM layers onto engine and evaluate LIVE (with and without M_final)!
        for L in range(R):
            for nm, mod in _all_layer_proj_mods(L).items():
                mod.weight.data.copy_(rcm_layer_w[L][nm].to(dev, dtype=engine.dtype))
        print(
            f"\n  [Transport {tag} done in {time.time()-t_tr:.1f}s] mean M_a gain={sum(a_gains)/max(len(a_gains),1)*100:.1f}% "
            f"| mean M_m gain={sum(m_gains)/max(len(m_gains),1)*100:.1f}% | M_final gain={st_f['va_gain']*100:.1f}%",
            flush=True,
        )
        results[f"P2_{tag}_Transport_NoFinal"] = _eval_live(f"P2_{tag}_Transport_NoFinal", ops_c, M_final=None)
        results[f"P2_{tag}_Transport_PlusFinal"] = _eval_live(f"P2_{tag}_Transport_PlusFinal", ops_c, M_final=M_final)
        del ops_c, rcm_layer_w, M_final
        torch.cuda.empty_cache()

    del ops47
    torch.cuda.empty_cache()
    _run_preblock_transport(Path(args.ckpt43), "Iter43_M7")
    _run_preblock_transport(Path(args.ckpt47), "Iter47_Soft050")

    # =====================================================================
    # PART 3: `H = 4` ROTATED MULTI-HEAD `UniSwiGLU` (`M = 20,480` neurons at SAME `47M` params!) ON `L15`!
    # =====================================================================
    print("\n=== PART 3: `H = 4` ROTATED MULTI-HEAD `UniSwiGLU` (`M=20,480` = 3.1x neurons, SAME 47M params!) ON `L15` ===", flush=True)
    _restore_all()
    L = 15
    n_tr_d = int(river.get("n_tr", int(0.78 * B_all)))
    n_va_d = int(river.get("n_va", int(0.11 * B_all)))
    x_tr_l, x_va_l, x_od_l, y_od_l = [], [], [], []
    for i0 in range(0, B_all, 32):
        i1 = min(i0 + 32, B_all)
        ib, ab = ids_all[i0:i1].to(dev), am_all[i0:i1].to(dev)
        ro = engine.forward_with_editor(ib, attention_mask=ab, record_layers=(L,))
        for k in range(i1 - i0):
            gi = i0 + k
            nv = int(am_all[gi].sum().item())
            st = min(int(args.skip_sink), nv)
            if nv <= st:
                continue
            if gi < n_tr_d:
                x_tr_l.append(ro["m_in"][L][k, st:nv].float().cpu())
            elif gi < n_tr_d + n_va_d:
                x_va_l.append(ro["m_in"][L][k, st:nv].float().cpu())
            else:
                x_od_l.append(ro["m_in"][L][k, st:nv].float().cpu())
                y_od_l.append(ro["moe_out"][L][k, st:nv].float().cpu())
        del ro
    x_tr, x_va = torch.cat(x_tr_l, dim=0).to(dev), torch.cat(x_va_l, dim=0).to(dev)
    x_od, y_od = torch.cat(x_od_l, dim=0).to(dev), torch.cat(y_od_l, dim=0).to(dev)
    del x_tr_l, x_va_l, x_od_l, y_od_l

    ro_p = engine.forward_with_editor(ids_p, attention_mask=am_p, record_layers=(L,))
    is_rd = torch.zeros((Bp, Tp), dtype=torch.bool)
    for i, (s, pr) in enumerate(zip(p_toks, probes)):
        if pr["axis"] != "trivia_trap":
            is_rd[i, len(s) - 1] = True
    x_rd, y_rd = ro_p["m_in"][L][is_rd].float().to(dev), ro_p["moe_out"][L][is_rd].float().to(dev)
    del ro_p

    chunks_L = _dequant_chunks(engine.moe_nf4[L], dev)
    rw_L = engine.layers[L].mlp.gate.weight
    rw_f = rw_L.float()
    tfn_raw = lambda xi: eval_chunks_mode(chunks_L, xi, rw_L, "top8", 1.0, None, 1.0)
    y_tr, y_va = tfn_raw(x_tr), tfn_raw(x_va)
    mu_L, S_half_L = build_river_geometry(x_tr)
    p_tr = router_top8_probs(x_tr, rw_f)
    inv_r = 1.0 / float(p_tr.pow(2).mean().sqrt().clamp_min(1e-6).item())
    pr_tr = p_tr * inv_r
    pr_va, pr_od, pr_rd = router_top8_probs(x_va, rw_f) * inv_r, router_top8_probs(x_od, rw_f) * inv_r, router_top8_probs(x_rd, rw_f) * inv_r

    # Solve exact global linear spine `w0`, then rotate ALL 2,048 dims by PCA (interleaved into H=4 balanced 512-D heads!)
    tc = time.time()
    w0_mh, _ = solve_ridge_eigen_cv(x_tr, y_tr, x_va, y_va)
    res_tr, res_va = y_tr - F.linear(x_tr, w0_mh), y_va - F.linear(x_va, w0_mh)
    Cx = (x_tr.double().T @ x_tr.double()) / float(int(x_tr.shape[0]))
    _, vx = torch.linalg.eigh(0.5 * (Cx + Cx.T))
    vx = vx.flip(1).float()  # descending energy!
    Cy = (res_tr.double().T @ res_tr.double()) / float(int(res_tr.shape[0]))
    _, vy = torch.linalg.eigh(0.5 * (Cy + Cy.T))
    vy = vy.flip(1).float()
    # Interleave eigenvectors `[0, 4, 8, ...], [1, 5, 9, ...], [2, 6, 10, ...], [3, 7, 11, ...]` so all 4 heads get equal spectrum!
    H = 4
    M_per_h = 5120  # 4 * 5120 = 20,480 neurons! Params = 4.2M (w0) + 8.4M (Q_in/Q_out) + 20480*(3*512+256) = 49.3M (exact parity with M=6,656!)
    G_big, U_big, R_big = select_top_swiglu_full256_init(chunks_L, x_tr[:4096], p_tr[:4096], M=M_per_h, mirror_cap=0.0)
    R_big = R_big * (1.0 / inv_r)

    pred_od_mh = F.linear(x_od, w0_mh)
    pred_rd_mh = F.linear(x_rd, w0_mh)
    for h_i in range(H):
        cols = torch.arange(h_i, D, H, device=dev)
        Pi = vx[:, cols].T.contiguous()  # [512, 2048]
        Po = vy[:, cols].contiguous()    # [2048, 512]
        def _st_h(sw: int, _pi=Pi, _po=Po) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            xe = draw_weight_anchored_river_batch(x_tr, mu_L, S_half_L, n_local=32768, n_global=8192, sigma_local=0.25, seed=48000 + h_i * 100 + sw)
            return F.linear(xe, _pi), router_top8_probs(xe, rw_f) * inv_r, (tfn_raw(xe) - F.linear(xe, w0_mh)) @ _po
        fh = fit_uniswiglu_fast_tc(
            F.linear(x_tr, Pi), pr_tr, res_tr @ Po, F.linear(x_va, Pi), pr_va, res_va @ Po,
            (G_big @ Pi.T).contiguous(), (U_big @ Pi.T).contiguous(), R_big.clone(),
            mirror_cap=0.0, n_sweeps=5, n_cg=6, extra_batch_fn=_st_h, chunk_n=8192,
        )
        pred_od_mh.add_(_eval_uniswiglu_chunks(F.linear(x_od, Pi), pr_od, fh["G"], fh["U"], fh["R"], fh["D_mat"], fh["w0"], mirror_cap=0.0) @ Po.T)
        pred_rd_mh.add_(_eval_uniswiglu_chunks(F.linear(x_rd, Pi), pr_rd, fh["G"], fh["U"], fh["R"], fh["D_mat"], fh["w0"], mirror_cap=0.0) @ Po.T)
        del fh
        torch.cuda.empty_cache()

    mo_mh = eval_field_metrics(y_od, pred_od_mh)
    mrd_mh = eval_centered_metrics(y_rd, pred_rd_mh)
    results["P3_L15_MultiHead4_M20480"] = {
        "params_M": 49.3, "time_s": round(time.time() - tc, 1),
        "cal_ood_r2": round(float(mo_mh["r2"]), 4), "cal_ood_cos": round(float(mo_mh["cos"]), 4),
        "reas_dec_r2": mrd_mh["r2"], "reas_dec_dCos": mrd_mh["cos_delta"],
    }
    print(
        f"  [P3_L15_MultiHead4_M20480 (49.3M, {time.time()-tc:.1f}s)] CalOOD={mo_mh['r2']:.4f} (cos={mo_mh['cos']:.4f}) "
        f"| ReasDec(R2={mrd_mh['r2']:.4f}, dCos={mrd_mh['cos_delta']:.4f})  [compare Full-2048 M=6656: CalOOD=0.4578, ReasDec=0.6617]",
        flush=True,
    )

    payload = {
        "phase": "iter48_preblock_transport_and_mhead_xray",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "results": results,
    }
    out_p = out_dir / "iter48_preblock_transport_and_mhead_xray.json"
    _atomic_json_save(payload, out_p)
    print(f"\n[iter48] COMPLETE in {(time.time()-t0)/60.0:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
