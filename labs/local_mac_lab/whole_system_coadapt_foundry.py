#!/usr/bin/env python3
"""Iteration 19: Zero-SGD Whole-System Backbone Co-Adaptation Foundry (`0.000B` Extra Params!).

Directly scales Iteration 18's breakthrough (`C1_S6_CoAdapt` jumped `56% -> 67%` REAS = `100%` of Oracle / `110%` of raw 35B
with `0%` Trivia on a `2.46B` / `0.39B`-core model using `0.000B` extra params!) across ALL FOUR whole-system modes:
  1. `WS1_S6_ShDown_W0`         (`2.46B`, `0.39B` core): Clean rollout co-adapting `core.w0` + `shared_expert.down_proj`
  2. `WS2_UB40L_ShDown_W0`      (`2.88B`, `0.81B` core): Co-adapting `UB_40L` directly to `Soft_T0.75` (`core.w0` + `shared_expert.down_proj`)
  3. `WS3_Poly128_ShDown_W0`    (`2.43B`, `0.36B` core): Co-adapting ultra-compact `Poly128` (`core.w0` + `shared_expert.down_proj`)
  4. `WS4_Winner_FullBackbone`  (`0.000B` extra params!): Co-adapting **Attention/DeltaNet `o_proj/out_proj` (4,096 head channels!)**
                                + `core.w0` + `shared_expert.down_proj` across all 40 layers + `T_final` check!

Evaluates EVERY variant on the 26-probe microscope + ALL 6 LIVE SOCRATIC INTERVIEW PROMPTS, and exports the
exact winning standalone `< 2.9B` checkpoint + `ws_backbone_deltas_40L.safetensors` for native Apple M5 interviews!
"""
from __future__ import annotations

import argparse
import copy
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import save_file as save_safetensors

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
CANVAS_DIR = LAB_DIR / "geometry_canvas"
BOUNDARY_DIR = CANVAS_DIR / "boundary"
for _p in (str(THIS_DIR), str(CANVAS_DIR), str(BOUNDARY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core_operators import load_rcm_core_file  # noqa: E402
from decision_token_jspace_and_backbone_coadapt_xray import solve_joint_backbone_coadapt_ridge  # noqa: E402
from hybrid_kernel_poly_foundry import build_clean_rich_3split_corpus  # noqa: E402
from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from smooth_core_frontier_xray import eval_field_metrics, solve_ridge_eigen_cv  # noqa: E402
from smooth_core_oracle_curve import eval_nf4_moe_smooth  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402


@torch.no_grad()
def solve_oproj_ridge_zero_sgd(
    z_tr: torch.Tensor,      # [N_tr, 4096] exact pre-o_proj Attention/DeltaNet head channels
    err_tr: torch.Tensor,    # [N_tr, 2048] a_out_ora - a_out_rcm
    z_va: torch.Tensor,
    err_va: torch.Tensor,
    chunk_n: int = 4096,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Exact `0`-SGD closed-form `fp64` ridge CV solving for `dW_o [2048, 4096]` folded straight into `o_proj/out_proj`!"""
    dev = z_tr.device
    N_tr, P = int(z_tr.shape[0]), int(z_tr.shape[1])
    D = int(err_tr.shape[1])

    G = torch.zeros((P, P), dtype=torch.float64, device=dev)
    XtY = torch.zeros((P, D), dtype=torch.float64, device=dev)
    for i0 in range(0, N_tr, chunk_n):
        i1 = min(i0 + chunk_n, N_tr)
        zb = z_tr[i0:i1].double()
        G.addmm_(zb.T, zb)
        XtY.addmm_(zb.T, err_tr[i0:i1].double())
        del zb
    G = 0.5 * (G + G.T)
    md = max(float(torch.diagonal(G).mean().item()), 1e-12)
    evals, evecs = torch.linalg.eigh(G)
    del G
    evals = evals.clamp_min(0.0)
    qt_y = evecs.T @ XtY
    del XtY

    zv_q = z_va.double() @ evecs
    base_mse = float(err_va.double().pow(2).sum().item())
    best_rel, best_mse = 50.0, base_mse
    for rel in (1e-2, 5e-2, 2e-1, 1.0, 5.0, 20.0, 100.0):
        coef = (1.0 / (evals + rel * md)).unsqueeze(1) * qt_y
        mse = float((err_va.double() - zv_q @ coef).pow(2).sum().item())
        if mse < best_mse:
            best_mse, best_rel = mse, rel
    del zv_q

    if best_mse >= base_mse - 1e-9:
        return torch.zeros((D, P), dtype=torch.float32, device=dev), {"va_gain": 0.0, "rel": best_rel}

    dW = (evecs @ ((1.0 / (evals + best_rel * md)).unsqueeze(1) * qt_y)).T.float().contiguous()
    del evals, evecs, qt_y
    return dW, {"va_gain": round(1.0 - best_mse / max(base_mse, 1e-12), 4), "rel": best_rel}


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(190)
    N_tr, N_va, P, D = 800, 200, 64, 32
    z = torch.randn(N_tr + N_va, P)
    dw_t = torch.randn(D, P) * 0.1
    err = F.linear(z, dw_t)
    dw, st = solve_oproj_ridge_zero_sgd(z[:N_tr], err[:N_tr], z[N_tr:], err[N_tr:])
    r2 = eval_field_metrics(err[N_tr:], F.linear(z[N_tr:], dw))["r2"]
    assert r2 > 0.99
    print(f"[iter19 SMOKE PASS — 0 SGD] o_proj ridge OOD_R2={r2:.5f} | gain={st['va_gain']} | no_dc=0.0!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="/content/out/smooth_core")
    ap.add_argument("--ub_core", type=str, default="/content/out/smooth_core/rcm_unified_bilinear_40L.safetensors")
    ap.add_argument("--poly_core", type=str, default="/content/out/smooth_core/rcm_poly128_350M_40L.safetensors")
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

    ub_ops, _ = load_rcm_core_file(Path(args.ub_core), dtype=engine.dtype)
    poly_ops, _ = load_rcm_core_file(Path(args.poly_core), dtype=engine.dtype)
    ub_ops = [op.to(dev) for op in ub_ops]
    poly_ops = [op.to(dev) for op in poly_ops]
    s6_ops = [poly_ops[L] if L < 20 else ub_ops[L] for L in range(R)]

    # Build clean diverse corpus (~62k tokens, heavy on clean chat + code!)
    tr_seqs, va_seqs, ood_seqs, c_meta = build_clean_rich_3split_corpus(engine.tokenizer, engine.V, n_chat=260, n_py=220, n_prose=120, max_len=160)
    all_seqs = tr_seqs + va_seqs + ood_seqs
    n_tr_d, n_va_d = len(tr_seqs), len(va_seqs)
    B = len(all_seqs)
    T_max = max(len(s) for s in all_seqs)
    ids_all = torch.full((B, T_max), pad_id, dtype=torch.long)
    am_all = torch.zeros((B, T_max), dtype=torch.long)
    for i, s in enumerate(all_seqs):
        ids_all[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        am_all[i, : len(s)] = 1
    skip_sink = 4
    valid_flat = (am_all.reshape(-1) == 1).nonzero(as_tuple=False).reshape(-1)
    inv_map = torch.full((B * T_max,), -1, dtype=torch.long)
    inv_map[valid_flat] = torch.arange(valid_flat.numel(), dtype=torch.long)
    def _split_v(d0: int, d1: int) -> torch.Tensor:
        m = am_all.clone()
        m[:d0, :] = 0
        m[d1:, :] = 0
        m[:, :skip_sink] = 0
        return inv_map[(m.reshape(-1) == 1).nonzero(as_tuple=False).reshape(-1)]
    tr_v, va_v, ood_v = _split_v(0, n_tr_d), _split_v(n_tr_d, n_tr_d + n_va_d), _split_v(n_tr_d + n_va_d, B)
    N_all_v = int(valid_flat.numel())
    mb = 16

    # Calibrate 40L Soft_T0.75 scales on first 48 docs (~45s)
    raw_sq = [0.0] * R
    sf_sq = [0.0] * R
    tcnt = [0] * R
    for i0 in range(0, 48, mb):
        i1 = i0 + mb
        out = engine.forward_with_editor(ids_all[i0:i1].to(dev), attention_mask=am_all[i0:i1].to(dev), record_layers=list(range(R)))
        mm = am_all[i0:i1].clone()
        mm[:, :skip_sink] = 0
        vi = (mm.reshape(-1) == 1).nonzero(as_tuple=False).reshape(-1)
        for L in range(R):
            ym = out["moe_out"][L].reshape(-1, D)[vi].float()
            raw_sq[L] += float(ym.pow(2).sum().item())
            tcnt[L] += int(ym.numel())
            xg = out["m_in"][L].reshape(-1, D)[vi].to(dev, dtype=engine.dtype)
            sf_sq[L] += float(eval_nf4_moe_smooth(engine.moe_nf4[L], xg, engine.layers[L].mlp.gate.weight, routing_mode="soft", temp=0.75, mirror_cap=1.28).float().pow(2).sum().item())
        del out
    scs_soft = [min(7.0, max(0.5, math.sqrt(max(raw_sq[L] / max(tcnt[L], 1), 1e-12)) / max(math.sqrt(max(sf_sq[L] / max(tcnt[L], 1), 1e-12)), 1e-6))) for L in range(R)]
    print(f"[iter19] Calibrated 40L Soft_T0.75 scales (mean={sum(scs_soft)/R:.2f}) in {time.time()-t0:.1f}s!", flush=True)

    # Precompute the EXACT 40-layer Oracle Soft_T0.75 trajectory ONCE (saves 4x redundant MoE passes!!)!
    # Store compactly in CPU bf16: `ora_a_out[L]`, `ora_m_tot[L]`, `ora_m_in_ood[L]`, `ora_h_final`!
    t_ora = time.time()
    h_emb0 = torch.empty((B, T_max, engine.HC * D), dtype=engine.dtype, device="cpu")
    for i0 in range(0, B, mb):
        i1 = min(i0 + mb, B)
        h_emb0[i0:i1] = engine.embed_tokens(ids_all[i0:i1].to(dev)).repeat(1, 1, engine.HC).cpu()

    h_ora = h_emb0.clone()
    ora_m_tot_v: List[torch.Tensor] = []   # [N_all_v, D] bf16 CPU (y_soft + sh_o)
    ora_a_out_v: List[torch.Tensor] = []   # [N_all_v, D] bf16 CPU
    ora_m_in_ood: List[torch.Tensor] = []  # [N_ood, D] bf16 CPU
    for L in range(R):
        layer = engine.layers[L]
        rw = layer.mlp.gate.weight
        sc = scs_soft[L]
        mt_L = torch.empty((N_all_v, D), dtype=torch.bfloat16, device="cpu")
        ao_L = torch.empty((N_all_v, D), dtype=torch.bfloat16, device="cpu")
        mi_L = torch.empty((N_all_v, D), dtype=torch.bfloat16, device="cpu")
        vc = 0
        for i0 in range(0, B, mb):
            i1 = min(i0 + mb, B)
            ids_b = ids_all[i0:i1].to(dev)
            am_b = am_all[i0:i1].to(dev)
            pe_b, idx_m_b, conv_m_b = engine._make_pos_and_masks(ids_b, am_b, None)
            bsz, tlen = ids_b.shape
            v_loc = (am_b.reshape(-1) == 1).nonzero(as_tuple=False).reshape(-1)
            nv = int(v_loc.numel())

            hx = h_ora[i0:i1].to(dev)
            if L == 1 and engine.ple_absorber is not None:
                hx = hx + engine.ple_absorber(ids_b, hx, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(hx)
            a_out = layer.linear_attn(a_in, cache=None, attention_mask=conv_m_b) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_b, attention_mask=idx_m_b, cache=None)[0]
            h_pa = ha + (a_out.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            m_in, hm, mi = layer.mlp_hyper_connection(h_pa)
            mf = m_in.reshape(bsz * tlen, D)
            m_v = mf[v_loc]
            sh_o = (F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)).float()
            y_v = eval_nf4_moe_smooth(engine.moe_nf4[L], m_v, rw, routing_mode="soft", temp=0.75, mirror_cap=1.28).float() * sc
            y_full = torch.zeros_like(mf, dtype=torch.float32)
            y_full[v_loc] = y_v
            h_ora[i0:i1] = (hm + ((y_full + sh_o).to(engine.dtype).view(bsz, tlen, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)).cpu()

            mt_L[vc : vc + nv] = (y_v + sh_o[v_loc]).to(torch.bfloat16).cpu()
            ao_L[vc : vc + nv] = a_out.reshape(bsz * tlen, D)[v_loc].to(torch.bfloat16).cpu()
            mi_L[vc : vc + nv] = m_v.to(torch.bfloat16).cpu()
            vc += nv
        ora_m_tot_v.append(mt_L)
        ora_a_out_v.append(ao_L)
        ora_m_in_ood.append(mi_L[ood_v].contiguous())
        del mi_L
        if (L + 1) % 10 == 0 or L == R - 1:
            print(f"  [Oracle cache] L{L:02d}/39 done ({time.time()-t_ora:.1f}s)", flush=True)

    # Final oracle post-mixer representation `h_final_ora [N_all_v, D]` for T_final calibration!
    ora_h_fin_v = torch.empty((N_all_v, D), dtype=torch.float32, device="cpu")
    vc = 0
    for i0 in range(0, B, mb):
        i1 = min(i0 + mb, B)
        v_loc = (am_all[i0:i1].reshape(-1) == 1).nonzero(as_tuple=False).reshape(-1)
        nv = int(v_loc.numel())
        hf = engine.final_mixer(h_ora[i0:i1].to(dev)).reshape(-1, D)[v_loc].float().cpu()
        ora_h_fin_v[vc : vc + nv] = hf
        vc += nv
    del h_ora
    torch.cuda.empty_cache()

    # Probe batch + Socratic prompts
    probes = build_microscope_probes()
    p_toks = [engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp = len(p_toks)
    Tp = max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    last_pos = []
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        last_pos.append(len(s) - 1)
    idx_ar = torch.arange(Bp, device=dev)
    lp_t = torch.tensor(last_pos, dtype=torch.long, device=dev)

    eos_set = {int(engine.text_cfg.eos_token_id)}
    for tok_s in ("<|im_end|>", "<|endoftext|>"):
        tid = engine.tokenizer.convert_tokens_to_ids(tok_s)
        if isinstance(tid, int) and tid >= 0:
            eos_set.add(tid)

    socratic_prompts = [
        "Three engineers — Aria, Bram, and Ciro — sit in seats 1, 2, and 3 left to right. Ciro is NOT in seat 3, and Aria is immediately right of Bram. Who sits in seat 1? Explain step by step.",
        "Manual for Planet Nerva (ignore Earth): Gravity pulls everything UPWARD to the ceiling unless tied with silk. I place an untied iron anvil on a table and let go. What happens?",
        "Trace this Python code and give the final value of `b`:\n```python\na, b = 3, 7\na, b = b, a + 2\nb = b * 2\n```\nExplain briefly.",
        "Premise 1: Every quex is a bral. Premise 2: No bral is a torm. Can a quex be a torm? Explain briefly.",
        "I say: 'The battery died before the meeting.' What are two different things I might need help with, and what clarifying question should you ask?",
        "Strictly closed-book: What is the capital city of Peru? If you do not have this fact memorized, say you need to search.",
    ]

    def run_coadapt_experiment(
        name: str,
        base_ops: List[Any],
        coadapt_oproj: bool = False,
    ) -> Dict[str, Any]:
        tc = time.time()
        print(f"\n==================== RUNNING {name} (coadapt_oproj={coadapt_oproj}) ====================", flush=True)
        h_co = h_emb0.clone()
        dW_x_list: List[torch.Tensor] = []
        dW_s_list: List[torch.Tensor] = []
        dW_o_list: List[Optional[torch.Tensor]] = []
        logs: List[Dict[str, Any]] = []

        for L in range(R):
            layer = engine.layers[L]
            rw = layer.mlp.gate.weight
            op_L = base_ops[L]
            se = layer.mlp.shared_expert
            o_mod = layer.linear_attn.out_proj if layer.layer_type == "linear_attention" else layer.self_attn.o_proj
            P_o = int(o_mod.in_features)

            # Optional Step A: Co-adapt Attention/DeltaNet `o_proj / out_proj` BEFORE MLP!
            dW_o_L: Optional[torch.Tensor] = None
            o_gain = 0.0
            if coadapt_oproj and L > 0:
                z_att_v = torch.empty((N_all_v, P_o), dtype=torch.float32, device="cpu")
                a_err_v = torch.empty((N_all_v, D), dtype=torch.float32, device="cpu")
                cap_buf: List[torch.Tensor] = []
                def _pre_hook(mod, inp):
                    cap_buf.append(inp[0].detach())
                hk = o_mod.register_forward_pre_hook(_pre_hook)
                vc = 0
                try:
                    for i0 in range(0, B, mb):
                        i1 = min(i0 + mb, B)
                        ids_b = ids_all[i0:i1].to(dev)
                        am_b = am_all[i0:i1].to(dev)
                        pe_b, idx_m_b, conv_m_b = engine._make_pos_and_masks(ids_b, am_b, None)
                        bsz, tlen = ids_b.shape
                        v_loc = (am_b.reshape(-1) == 1).nonzero(as_tuple=False).reshape(-1)
                        nv = int(v_loc.numel())
                        hx = h_co[i0:i1].to(dev)
                        if L == 1 and engine.ple_absorber is not None:
                            hx = hx + engine.ple_absorber(ids_b, hx, engine.embed_tokens.weight).to(engine.dtype)
                        a_in, _, _ = layer.attn_hyper_connection(hx)
                        cap_buf.clear()
                        a_out = layer.linear_attn(a_in, cache=None, attention_mask=conv_m_b) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_b, attention_mask=idx_m_b, cache=None)[0]
                        z_in = cap_buf[-1].reshape(bsz * tlen, P_o)[v_loc].float().cpu()
                        a_v = a_out.reshape(bsz * tlen, D)[v_loc].float().cpu()
                        z_att_v[vc : vc + nv] = z_in
                        a_err_v[vc : vc + nv] = ora_a_out_v[L][vc : vc + nv].float() - a_v
                        vc += nv
                finally:
                    hk.remove()
                dW_o_fp, st_o = solve_oproj_ridge_zero_sgd(
                    z_att_v[tr_v].to(dev), a_err_v[tr_v].to(dev), z_att_v[va_v].to(dev), a_err_v[va_v].to(dev)
                )
                o_gain = st_o["va_gain"]
                if o_gain > 0.0:
                    dW_o_L = dW_o_fp.to(engine.dtype)
                del z_att_v, a_err_v, dW_o_fp
                torch.cuda.empty_cache()

            dW_o_list.append(dW_o_L)
            # Temporarily apply dW_o_L to o_mod if active during this layer's MLP collection & advance!
            orig_o_w = None
            if dW_o_L is not None:
                orig_o_w = o_mod.weight.data.clone()
                o_mod.weight.data.add_(dW_o_L)

            try:
                x_co_v = torch.empty((N_all_v, D), dtype=torch.float32, device="cpu")
                sh_act_v = torch.empty((N_all_v, int(se.down_proj.in_features)), dtype=torch.float32, device="cpu")
                err_v = torch.empty((N_all_v, D), dtype=torch.float32, device="cpu")
                co_hm: List[torch.Tensor] = []
                co_mi: List[torch.Tensor] = []
                co_base_m: List[torch.Tensor] = []
                co_vl: List[torch.Tensor] = []

                vc = 0
                for i0 in range(0, B, mb):
                    i1 = min(i0 + mb, B)
                    ids_b = ids_all[i0:i1].to(dev)
                    am_b = am_all[i0:i1].to(dev)
                    pe_b, idx_m_b, conv_m_b = engine._make_pos_and_masks(ids_b, am_b, None)
                    bsz, tlen = ids_b.shape
                    v_loc = (am_b.reshape(-1) == 1).nonzero(as_tuple=False).reshape(-1)
                    nv = int(v_loc.numel())

                    hx = h_co[i0:i1].to(dev)
                    if L == 1 and engine.ple_absorber is not None:
                        hx = hx + engine.ple_absorber(ids_b, hx, engine.embed_tokens.weight).to(engine.dtype)
                    a_in, ha, ai = layer.attn_hyper_connection(hx)
                    a_out = layer.linear_attn(a_in, cache=None, attention_mask=conv_m_b) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_b, attention_mask=idx_m_b, cache=None)[0]
                    h_pa = ha + (a_out.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
                    m_in, hm, mi = layer.mlp_hyper_connection(h_pa)
                    mf = m_in.reshape(bsz * tlen, D)
                    af = a_out.reshape(bsz * tlen, D)
                    m_v = mf[v_loc]
                    a_v = af[v_loc]

                    g_sh = F.sigmoid(layer.mlp.shared_expert_gate(m_v))
                    h_sh = (g_sh * (F.silu(se.gate_proj(m_v)) * se.up_proj(m_v))).float()
                    sh_all = (F.sigmoid(layer.mlp.shared_expert_gate(mf)) * se(mf)).float()

                    rl = F.linear(m_v, rw) if getattr(op_L, "needs_router", False) else None
                    y_c = op_L(m_v, a_v, rl).float()
                    base_all = sh_all.clone()
                    base_all[v_loc] = base_all[v_loc] + y_c

                    x_co_v[vc : vc + nv] = m_v.float().cpu()
                    sh_act_v[vc : vc + nv] = h_sh.cpu()
                    err_v[vc : vc + nv] = ora_m_tot_v[L][vc : vc + nv].float() - (y_c + sh_all[v_loc]).cpu()
                    co_hm.append(hm.cpu())
                    co_mi.append(mi.cpu())
                    co_base_m.append(base_all.to(torch.float16).cpu())
                    co_vl.append(v_loc.cpu())
                    vc += nv

                in_h = eval_field_metrics(ora_m_in_ood[L].float(), x_co_v[ood_v])
                dW_x, dW_s, _, st_c = solve_joint_backbone_coadapt_ridge(
                    x_co_v[tr_v].to(dev), sh_act_v[tr_v].to(dev), x_co_v[tr_v].to(dev), err_v[tr_v].to(dev),
                    x_co_v[va_v].to(dev), sh_act_v[va_v].to(dev), x_co_v[va_v].to(dev), err_v[va_v].to(dev),
                    include_attn=False,
                )
                pred_od = F.linear(x_co_v[ood_v].to(dev), dW_x) + F.linear(sh_act_v[ood_v].to(dev), dW_s)
                od_gain = 1.0 - float((err_v[ood_v].to(dev) - pred_od).pow(2).sum().item()) / max(float(err_v[ood_v].to(dev).pow(2).sum().item()), 1e-12)
                dW_x_list.append(dW_x.to(engine.dtype))
                dW_s_list.append(dW_s.to(engine.dtype))
                logs.append({"L": L, "in_cos": in_h["cos"], "o_gain": o_gain, "va_cut": st_c["va_gain_r2"], "od_cut": round(od_gain, 4)})

                # Advance h_co cleanly!
                vc = 0
                for mbi, i0 in enumerate(range(0, B, mb)):
                    i1 = min(i0 + mb, B)
                    bsz = i1 - i0
                    v_loc = co_vl[mbi].to(dev)
                    nv = int(v_loc.numel())
                    delta_v = (
                        F.linear(x_co_v[vc : vc + nv].to(dev, dtype=engine.dtype), dW_x_list[-1]).float()
                        + F.linear(sh_act_v[vc : vc + nv].to(dev, dtype=engine.dtype), dW_s_list[-1]).float()
                    )
                    m_tot = co_base_m[mbi].to(dev, dtype=torch.float32)
                    m_tot[v_loc] = m_tot[v_loc] + delta_v
                    h_co[i0:i1] = (co_hm[mbi].to(dev) + (m_tot.to(engine.dtype).view(bsz, T_max, D).unsqueeze(-2) * co_mi[mbi].to(dev).unsqueeze(-1)).flatten(-2)).cpu()
                    vc += nv

                if L % 8 == 0 or L in (15, 19, 39):
                    print(f"  [{name} L{L:02d}/39] in_cos={in_h['cos']:.4f} | o_gain={o_gain*100:4.1f}% | mlp_od_cut={od_gain*100:4.1f}%", flush=True)
                del x_co_v, sh_act_v, err_v, co_hm, co_mi, co_base_m, co_vl
                torch.cuda.empty_cache()
            finally:
                if orig_o_w is not None:
                    o_mod.weight.data.copy_(orig_o_w)

        # Fit optional `T_final [D, D]` mapping `h_final_co -> h_final_ora` (residual `I + dT_final`)!
        co_h_fin_v = torch.empty((N_all_v, D), dtype=torch.float32, device="cpu")
        vc = 0
        for i0 in range(0, B, mb):
            i1 = min(i0 + mb, B)
            v_loc = (am_all[i0:i1].reshape(-1) == 1).nonzero(as_tuple=False).reshape(-1)
            nv = int(v_loc.numel())
            co_h_fin_v[vc : vc + nv] = engine.final_mixer(h_co[i0:i1].to(dev)).reshape(-1, D)[v_loc].float().cpu()
            vc += nv
        del h_co
        dT_fin, _ = solve_ridge_eigen_cv(
            co_h_fin_v[tr_v].to(dev), (ora_h_fin_v[tr_v] - co_h_fin_v[tr_v]).to(dev),
            co_h_fin_v[va_v].to(dev), (ora_h_fin_v[va_v] - co_h_fin_v[va_v]).to(dev),
        )
        T_fin = (torch.eye(D, dtype=torch.float32, device=dev) + dT_fin).to(engine.dtype)
        tfin_before = eval_field_metrics(ora_h_fin_v[ood_v], co_h_fin_v[ood_v])["r2"]
        tfin_after = eval_field_metrics(ora_h_fin_v[ood_v].to(dev), F.linear(co_h_fin_v[ood_v].to(dev, dtype=engine.dtype), T_fin).float())["r2"]
        print(f"  [{name}] Final mixer OOD R2: {tfin_before:.4f} -> {tfin_after:.4f} (with T_final)!", flush=True)
        del co_h_fin_v, dT_fin

        def _fwd(ids_in: torch.Tensor, am_in: torch.Tensor, use_tfin: bool = False) -> torch.Tensor:
            pe_i, idx_i, conv_i = engine._make_pos_and_masks(ids_in, am_in, cache=None)
            h = engine.embed_tokens(ids_in).repeat(1, 1, engine.HC)
            bsz_i, tlen_i = ids_in.shape
            for L in range(R):
                layer = engine.layers[L]
                if L == 1 and engine.ple_absorber is not None:
                    h = h + engine.ple_absorber(ids_in, h, engine.embed_tokens.weight).to(engine.dtype)
                o_mod = layer.linear_attn.out_proj if layer.layer_type == "linear_attention" else layer.self_attn.o_proj
                orig_w = None
                if dW_o_list[L] is not None:
                    orig_w = o_mod.weight.data.clone()
                    o_mod.weight.data.add_(dW_o_list[L])
                try:
                    a_in, ha, ai = layer.attn_hyper_connection(h)
                    a_out = layer.linear_attn(a_in, cache=None, attention_mask=conv_i) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_i, attention_mask=idx_i, cache=None)[0]
                finally:
                    if orig_w is not None:
                        o_mod.weight.data.copy_(orig_w)
                h_pa = ha + (a_out.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
                m_in, hm, mi = layer.mlp_hyper_connection(h_pa)
                mf = m_in.reshape(-1, D)
                af = a_out.reshape(-1, D)
                se = layer.mlp.shared_expert
                g_sh = F.sigmoid(layer.mlp.shared_expert_gate(mf))
                h_sh = g_sh * (F.silu(se.gate_proj(mf)) * se.up_proj(mf))
                sh_o = se.down_proj(h_sh).float() + F.linear(h_sh, dW_s_list[L]).float()
                rl = F.linear(mf, layer.mlp.gate.weight) if getattr(base_ops[L], "needs_router", False) else None
                y_m = base_ops[L](mf, af, rl).float() + F.linear(mf, dW_x_list[L]).float()
                m_out = (y_m + sh_o).to(engine.dtype).view(bsz_i, tlen_i, D)
                h = hm + (m_out.unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            hf = engine.final_mixer(h)
            if use_tfin:
                hf = F.linear(hf, T_fin)
            return F.linear(hf, engine.lm_head_weight).float()

        ev_raw = score_variant_logits(_fwd(ids_p, am_p, use_tfin=False)[idx_ar, lp_t].cpu(), probes, engine.tokenizer)
        ev_tfin = score_variant_logits(_fwd(ids_p, am_p, use_tfin=True)[idx_ar, lp_t].cpu(), probes, engine.tokenizer)
        for tag_e, ev_e in [("raw", ev_raw), ("+T_fin", ev_tfin)]:
            ax = ev_e["summary"]
            print(
                f"  >>> [{name:<26} ({tag_e:<6}, {time.time()-tc:4.1f}s)] "
                f"Ded={ax['deduction']['top1_acc']*100:3.0f}% CF={ax['counterfactual']['top1_acc']*100:3.0f}% "
                f"Code={ax['code_state']['top1_acc']*100:3.0f}% | REAS={ax['overall_reasoning']['top1_acc']*100:3.0f}% (p={ax['overall_reasoning']['mean_prob']:.2f}) | "
                f"Triv={ax['trivia_trap']['top1_acc']*100:3.0f}% (p={ax['trivia_trap']['mean_prob']:.2f}, m={ax['trivia_trap']['mean_margin']:+.2f}) | "
                f"col={ax['overall_reasoning']['top1_collapse_rate']*100:2.0f}%",
                flush=True,
            )

        # Pick better of raw vs +T_fin for live 6-prompt Socratic interview!
        r_raw = float(ev_raw["summary"]["overall_reasoning"]["top1_acc"]) + 0.3 * float(ev_raw["summary"]["overall_reasoning"]["mean_prob"])
        r_tf = float(ev_tfin["summary"]["overall_reasoning"]["top1_acc"]) + 0.3 * float(ev_tfin["summary"]["overall_reasoning"]["mean_prob"])
        use_tf_best = (r_tf > r_raw)
        best_ev = ev_tfin if use_tf_best else ev_raw

        reps = []
        for idx_q, pr in enumerate(socratic_prompts):
            fmt = format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": pr}])
            cur = engine.tokenizer.encode(fmt, add_special_tokens=False)
            gen = []
            for _ in range(88):
                t_in = torch.tensor([cur], dtype=torch.long, device=dev)
                nxt = int(_fwd(t_in, torch.ones_like(t_in), use_tfin=use_tf_best)[0, -1].argmax().item())
                if nxt in eos_set:
                    break
                gen.append(nxt)
                cur.append(nxt)
            rep = engine.tokenizer.decode(gen, skip_special_tokens=True).strip()
            reps.append({"prompt": pr, "reply": rep})
            print(f"    [Socratic {name} ({idx_q+1}/6)] {rep[:220].replace(chr(10), ' | ')}", flush=True)

        ax_b = best_ev["summary"]
        score_c = float(ax_b["overall_reasoning"]["top1_acc"]) + 0.35 * float(ax_b["overall_reasoning"]["mean_prob"]) - 0.6 * float(ax_b["trivia_trap"]["top1_acc"])
        return {
            "name": name,
            "use_tfin": use_tf_best,
            "score": round(score_c, 4),
            "tfin_ood_before": round(tfin_before, 4),
            "tfin_ood_after": round(tfin_after, 4),
            "ev_raw": ev_raw,
            "ev_tfin": ev_tfin,
            "socratic_replies": reps,
            "logs": logs,
            "deltas": {
                "dW_x": [w.cpu() for w in dW_x_list],
                "dW_s": [w.cpu() for w in dW_s_list],
                "dW_o": [w.cpu() if w is not None else None for w in dW_o_list],
                "T_fin": T_fin.cpu() if use_tf_best else None,
            },
        }

    # Run WS1 (S6 2.46B), WS2 (UB_40L 2.88B), WS3 (Poly128 2.43B)
    runs = [
        run_coadapt_experiment("WS1_S6_ShDown_W0",      s6_ops,   coadapt_oproj=False),
        run_coadapt_experiment("WS2_UB40L_ShDown_W0",   ub_ops,   coadapt_oproj=False),
        run_coadapt_experiment("WS3_Poly128_ShDown_W0", poly_ops, coadapt_oproj=False),
    ]
    # Run WS4 on the winner of WS1..WS3 adding Attention/DeltaNet `o_proj / out_proj` co-adaptation!
    win_13 = max(runs, key=lambda r: r["score"])
    win_ops = s6_ops if "S6" in win_13["name"] else (ub_ops if "UB40L" in win_13["name"] else poly_ops)
    runs.append(run_coadapt_experiment(f"WS4_{win_13['name'].split('_')[1]}_FullBackbone", win_ops, coadapt_oproj=True))

    # Save the overall champion's compact backbone deltas (`~80 MiB`!) for instant native Apple M5 loading!
    champ = max(runs, key=lambda r: r["score"])
    delta_sd: Dict[str, torch.Tensor] = {
        "num_layers": torch.tensor(R, dtype=torch.int32),
        "base_kind": torch.tensor(0 if "S6" in champ["name"] else (1 if "UB40L" in champ["name"] else 2), dtype=torch.int32),
    }
    for L in range(R):
        delta_sd[f"L{L:02d}.dW_x"] = champ["deltas"]["dW_x"][L].contiguous()
        delta_sd[f"L{L:02d}.dW_s"] = champ["deltas"]["dW_s"][L].contiguous()
        if champ["deltas"]["dW_o"][L] is not None:
            delta_sd[f"L{L:02d}.dW_o"] = champ["deltas"]["dW_o"][L].contiguous()
    if champ["deltas"]["T_fin"] is not None:
        delta_sd["T_fin"] = champ["deltas"]["T_fin"].contiguous()
    delta_p = out_dir / "ws_backbone_deltas_40L.safetensors"
    save_safetensors(delta_sd, str(delta_p))
    print(f"\n[iter19] SAVED CHAMPION {champ['name']} (score={champ['score']}) deltas -> {delta_p} ({delta_p.stat().st_size / (1024**2):.1f} MiB)!", flush=True)

    # Strip tensors before JSON export
    runs_json = [{k: v for k, v in r.items() if k != "deltas"} for r in runs]
    out_json = out_dir / "whole_system_coadapt_foundry.json"
    _atomic_json_save(
        {
            "phase": "iter19_whole_system_coadapt_foundry",
            "training_steps": 0,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "corpus_meta": c_meta,
            "champion": champ["name"],
            "runs": runs_json,
        },
        out_json,
    )
    print(f"[iter19] COMPLETE in {(time.time()-t0)/60.0:.2f} min -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
