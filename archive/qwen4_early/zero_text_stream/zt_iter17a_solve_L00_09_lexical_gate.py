#!/usr/bin/env python3
"""ZT-Iter 17A: Solving the `L00–09` Lexical Gate (`0` Human Datasets, `0` SGD, ~12 Min Total!).

`ZT-Iter 16` proved with laser clarity that our `ZT-Iter 15B` zero-human-dataset `L10–39` ALREADY BEAT THE 35B TEACHER:
  - `L10–19`: `61.1% top1 / +2.74 margin` (110% of 35B teacher!)
  - `L20–29`: `77.8% choice / 72.2% top1 / +3.37 margin` (130% of 35B teacher! `CF=83%, CS=83%`!)
  - `L30–39`: `61.1% choice / +2.25 margin` + `88%` trivia wiped!
  - Turning OFF `o_proj` (`C2_Pure_EP`) cut `rep4` from `0.54 -> 0.01` and jumped `Full40` to `38.9% top1` (`CF=67%, CS=50%, 0% trivia`)!
  - **THE SOLE REMAINING BOTTLENECK IS `L00–09` (`27.8% top1`), where shrinking `M` to `1792..2816` & blurring to `T=0.75` starved lexical assembly!**

Forges ONLY `L00–09` (`10` layers, ~2.5 min per recipe!) under FOUR surgical recipes (`M = 4,608`, `240` CleanAsst + `T0-VocabT1` lexical coverage, `o_proj` OFF!) and evaluates EACH recipe BOTH isolated (`L00–09` only) AND spliced onto `ZT-Iter 15B`'s `L10–39` (`Full40` 26-probe microscope + 5-prompt live Socratic Interview!):
  - `R1_T050_M4608_Global`: Smooth `T=0.50`, `M=4,608` (global Top-M)
  - `R2_T035_M4608_Min4`: Sharp smooth `T=0.35`, `M=4,608`, `min_per_expert=4` (`0exp = 0` — ZERO empty experts!)
  - `R3_Top8_M4608_Global`: Unblurred exact `Top-8`, `M=4,608` (global Top-M)
  - `R4_Top8_M4608_Min8`: Unblurred exact `Top-8`, `M=4,608`, `min_per_expert=8` (`0exp = 0` — EVERY expert has >=8 neurons!)
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import save_file as save_safetensors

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
from frontier_smooth_oracle_xray import eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes  # noqa: E402
from smooth_core_frontier_xray import capped_silu, solve_ridge_eigen_cv  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_foundry_40L import pack_uniswiglu_layer  # noqa: E402
from zt_foundry_exactprune_40L import build_chatwrap_token_dataset  # noqa: E402
from zt_iter8_scale_invariant_sink_and_allocation import compute_scale_inv_weights, select_mask_balanced  # noqa: E402
from zt_iter9_chat_wrapped_clean_asst_and_u_polish import ASST_FP_CACHE  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any, score_neurons_general  # noqa: E402
from zt_iter14_scale_clean_asst_192_and_iter13_autopsy import ASST_FP_V4_CACHE  # noqa: E402
from zt_iter16_autopsy_iter15b_oproj_and_bands import eval_variant  # noqa: E402


@torch.no_grad()
def fit_exactprune_with_floor(
    chunks_L: List[Dict[str, torch.Tensor]],
    x_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_tr: torch.Tensor,
    y_va: torch.Tensor,
    rw: torch.Tensor,
    M_L: int,
    chart_temp: float,
    mcap: float,
    d_init_scale: float,
    scale_inv_power: float = 0.75,
    min_per_expert: int = 0,
    rms_power: float = 0.35,
    max_out_scale: float = 1.12,
    op_dtype: torch.dtype = torch.bfloat16,
) -> Tuple[UniSwiGLUCoreOp, Dict[str, Any]]:
    dev = x_tr.device
    D = int(x_tr.shape[1])
    mc_opt = float(mcap) if mcap > 0.0 else None

    n_tr_tot = int(x_tr.shape[0])
    if n_tr_tot > 24576:
        idx_sc = torch.linspace(0, n_tr_tot - 1, steps=24576, device=dev).long()
        x_sc, y_sc = x_tr[idx_sc], y_tr[idx_sc]
    else:
        x_sc, y_sc = x_tr, y_tr
    sc_mat, p_mean = score_neurons_general(chunks_L, x_sc, y_sc, rw, chart_temp, mc_opt, scale_inv_power=scale_inv_power)
    keep_mask, astats = select_mask_balanced(sc_mat, p_mean, M=M_L, alpha_debias=0.0, min_per_expert=int(min_per_expert))

    idx_ec = torch.nonzero(keep_mask, as_tuple=False)
    e_idx, c_idx = idx_ec[:, 0], idx_ec[:, 1]
    M = int(e_idx.shape[0])
    G_f = torch.empty((M, D), dtype=torch.float32, device=dev)
    U_f = torch.empty((M, D), dtype=torch.float32, device=dev)
    D_init = torch.empty((M, D), dtype=torch.float32, device=dev)
    for ch in chunks_L:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        mk = (e_idx >= e0) & (e_idx < e1)
        if not bool(mk.any().item()):
            continue
        pos = torch.nonzero(mk, as_tuple=False).squeeze(-1)
        le, lc = e_idx[pos] - e0, c_idx[pos]
        G_f[pos] = ch["g_full"][le, lc].float()
        U_f[pos] = ch["u_full"][le, lc].float()
        D_init[pos] = ch["dn_full"][le, :, lc].float() * float(d_init_scale)

    def _hidden(xi: torch.Tensor) -> torch.Tensor:
        p = router_probs_any(xi, rw, chart_temp)
        return capped_silu(F.linear(xi.float(), G_f), float(mcap)) * F.linear(xi.float(), U_f) * p[:, e_idx]

    def _eval(xi: torch.Tensor, W0: Optional[torch.Tensor], D_mat: torch.Tensor) -> torch.Tensor:
        N = int(xi.shape[0])
        y = torch.zeros((N, D), dtype=torch.float32, device=dev)
        for i0 in range(0, N, 4096):
            i1 = min(i0 + 4096, N)
            y[i0:i1] = _hidden(xi[i0:i1]) @ D_mat
        if W0 is not None:
            y = y + F.linear(xi.float(), W0.float())
        return y

    sw_tr = compute_scale_inv_weights(y_tr, power=scale_inv_power) if scale_inv_power > 0.0 else torch.ones((int(x_tr.shape[0]),), device=dev)
    sw_va = compute_scale_inv_weights(y_va, power=scale_inv_power) if scale_inv_power > 0.0 else torch.ones((int(x_va.shape[0]),), device=dev)

    res_tr = y_tr - _eval(x_tr, None, D_init)
    res_va = y_va - _eval(x_va, None, D_init)
    W0_1, _ = solve_ridge_eigen_cv(
        x_tr * sw_tr.unsqueeze(1), res_tr * sw_tr.unsqueeze(1),
        x_va * sw_va.unsqueeze(1), res_va * sw_va.unsqueeze(1),
    )

    res2_tr = res_tr - F.linear(x_tr.float(), W0_1.float())
    res2_va = res_va - F.linear(x_va.float(), W0_1.float())
    Gram = torch.zeros((M, M), dtype=torch.float64, device=dev)
    rhs = torch.zeros((M, D), dtype=torch.float64, device=dev)
    for i0 in range(0, int(x_tr.shape[0]), 4096):
        i1 = min(i0 + 4096, int(x_tr.shape[0]))
        swb = sw_tr[i0:i1].unsqueeze(1)
        hb = (_hidden(x_tr[i0:i1]) * swb).double()
        Gram.addmm_(hb.T, hb)
        rhs.addmm_(hb.T, (res2_tr[i0:i1] * swb).double())
        del hb
    Gram = 0.5 * (Gram + Gram.T)
    tr_g = float(torch.diagonal(Gram).mean().clamp_min(1e-8).item())

    H_va_w = torch.empty((int(x_va.shape[0]), M), dtype=torch.float32, device=dev)
    for v0 in range(0, int(x_va.shape[0]), 4096):
        v1 = min(v0 + 4096, int(x_va.shape[0]))
        H_va_w[v0:v1] = _hidden(x_va[v0:v1]) * sw_va[v0:v1].unsqueeze(1)
    r2_va_w = res2_va * sw_va.unsqueeze(1)
    best_err = float(r2_va_w.pow(2).mean().item())
    best_D = D_init
    best_lam = 0.0
    for lam_rel in (0.02, 0.1, 0.5, 2.0, 8.0, 32.0):
        A = Gram + (lam_rel * tr_g) * torch.eye(M, dtype=torch.float64, device=dev)
        try:
            dD = torch.cholesky_solve(rhs, torch.linalg.cholesky(A)).float()
        except RuntimeError:
            continue
        ev = float((r2_va_w - H_va_w @ dD).pow(2).mean().item())
        if ev < best_err:
            best_err = ev
            best_D = D_init + dD
            best_lam = float(lam_rel)

    res_p_tr = y_tr - _eval(x_tr, None, best_D)
    res_p_va = y_va - _eval(x_va, None, best_D)
    W0_f, _ = solve_ridge_eigen_cv(
        x_tr * sw_tr.unsqueeze(1), res_p_tr * sw_tr.unsqueeze(1),
        x_va * sw_va.unsqueeze(1), res_p_va * sw_va.unsqueeze(1),
    )

    pred_va = _eval(x_va, W0_f, best_D)
    va_r2 = round(1.0 - float((y_va - pred_va).pow(2).sum().item()) / max(float(y_va.pow(2).sum().item()), 1e-12), 4)
    va_rms = round(float(pred_va.pow(2).mean().sqrt().item() / max(float(y_va.pow(2).mean().sqrt().item()), 1e-8)), 4)
    out_sc = min(float(max_out_scale), max(1.0, (1.0 / max(va_rms, 0.35)) ** float(rms_power))) if (rms_power > 0.0 and va_rms < 0.99) else 1.0

    r_mat = torch.zeros((M, 256), dtype=torch.float32, device=dev)
    r_mat[torch.arange(M, device=dev), e_idx] = 1.0
    op_L = UniSwiGLUCoreOp(
        w0=W0_f.to(op_dtype).contiguous(),
        g_mat=G_f.to(op_dtype).contiguous(),
        u_mat=U_f.to(op_dtype).contiguous(),
        d_mat=best_D.T.to(op_dtype).contiguous(),
        r_mat=r_mat.to(op_dtype).contiguous(),
        p_bar=torch.full((256,), 1.0 / 256.0, dtype=torch.float32, device=dev),
        c_route=torch.empty((0,), dtype=torch.float32, device=dev),
        inv_pc_rms=1.0,
        chart_temp=float(chart_temp),
        mirror_cap=float(mcap),
        out_scale=float(out_sc),
    ).to(dev).eval()
    return op_L, {"M": M, "va_r2": va_r2, "va_rms": va_rms, "out_sc": round(out_sc, 3), "lamD": best_lam, "0exp": astats["n_zero_experts"]}


def run_smoke_test() -> None:
    set_exact_det_autograd()
    # Verify min_per_expert=8 guarantees 0exp=0 and pack_uniswiglu_layer signature works!
    sc = torch.rand(256, 512)
    sc[100:] = 0.0
    sc[100:] += torch.rand(156, 512) * 1e-5
    mk, st = select_mask_balanced(sc, torch.ones(256) / 256.0, M=4608, alpha_debias=0.0, min_per_expert=8)
    assert st["n_zero_experts"] == 0 and int(mk.sum().item()) == 4608
    D, M = 16, 8
    op = UniSwiGLUCoreOp(
        w0=torch.zeros(D, D), g_mat=torch.zeros(M, D), u_mat=torch.zeros(M, D),
        d_mat=torch.zeros(D, M), r_mat=torch.zeros(M, 256), p_bar=torch.full((256,), 1.0 / 256.0),
        c_route=torch.empty((0,)), inv_pc_rms=1.0, chart_temp=0.5, mirror_cap=0.0, out_scale=1.0,
    )
    sd_test: Dict[str, torch.Tensor] = {}
    pack_uniswiglu_layer(op, 0, sd_test)
    assert "L00.us_w0" in sd_test
    print(f"[zt_iter17a SMOKE PASS] min_per_expert=8 -> 0exp={st['n_zero_experts']} | M={int(mk.sum().item())} | pack OK!")


@torch.no_grad()
def inspect_deduction_logits(
    engine: Any,
    ops_gpu: List[Any],
    base_o_weights: List[torch.Tensor],
    base_sh_weights: List[torch.Tensor],
    rcm_layers: Set[int],
    probes: List[Dict[str, Any]],
    ids_p: torch.Tensor,
    am_p: torch.Tensor,
    lp_list: List[int],
    label: str,
) -> Dict[str, Any]:
    """Print exact top-3 predicted tokens & target/distractor logits for all 6 deduction probes (~8s!)."""
    dev, R, D, tok = engine.device, engine.R, engine.D, engine.tokenizer
    Bp, Tp = int(ids_p.shape[0]), int(ids_p.shape[1])
    for L in range(R):
        layer = engine.layers[L]
        o_mod = layer.linear_attn.out_proj if layer.layer_type == "linear_attention" else layer.self_attn.o_proj
        o_mod.weight.data.copy_(base_o_weights[L])
        layer.mlp.shared_expert.down_proj.weight.data.copy_(base_sh_weights[L])
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    hp = engine.embed_tokens(ids_p).repeat(1, 1, engine.HC)
    for L in range(R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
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
        rw_w = layer.mlp.gate.weight
        co = ops_gpu[L](mf, mf, F.linear(mf, rw_w)) if L in rcm_layers else engine.moe_nf4[L](mf, rw_w)[0]
        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
    h_fin = engine.final_mixer(hp)[torch.arange(Bp, device=dev), torch.tensor(lp_list, dtype=torch.long, device=dev)]
    lg_p = F.linear(h_fin, engine.lm_head_weight).float().cpu()
    per_ded: List[Dict[str, Any]] = []
    print(f"\n--- [DED X-RAY: {label}] ---", flush=True)
    for i, pr in enumerate(probes):
        if pr["axis"] != "deduction":
            continue
        row = lg_p[i]
        tv, ti = torch.topk(row, k=3)
        top3 = [(tok.decode([int(t)]), round(float(v), 2)) for v, t in zip(tv.tolist(), ti.tolist())]
        t_ids = tok.encode(" " + pr["target"], add_special_tokens=False)
        t_alt = tok.encode(pr["target"], add_special_tokens=False)
        t_lg = max(float(row[t_ids[0]]), float(row[t_alt[0]]))
        d_lgs = {}
        for d in pr["distractors"]:
            d1 = tok.encode(" " + d, add_special_tokens=False)[0]
            d2 = tok.encode(d, add_special_tokens=False)[0]
            d_lgs[d] = round(max(float(row[d1]), float(row[d2])), 2)
        rec = {"id": pr["id"], "target": pr["target"], "t_lg": round(t_lg, 2), "d_lgs": d_lgs, "top3": top3}
        per_ded.append(rec)
        print(f"  {pr['id']:18s} | tgt={pr['target']}({t_lg:+.1f}) vs {d_lgs} | top3={top3}", flush=True)
    return {"label": label, "deduction_probes": per_ded}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    ap.add_argument("--base_ckpt", type=str, default="/content/zt_out/rcm_zt_iter15b_ep_superteacher_240seq_40L_40L.safetensors")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=True)
    R, D, dev = engine.R, engine.D, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    # Load pristine base weights + ZT-Iter 15B's `L10–39` (which already beat 35B teacher at 110–130%!)
    base_ops_cpu, _ = load_rcm_core_file(Path(args.base_ckpt), dtype=engine.dtype)
    base_ops_gpu = [op.to(dev).eval() for op in base_ops_cpu]
    base_o_weights = [
        (engine.layers[L].linear_attn.out_proj if engine.layers[L].layer_type == "linear_attention" else engine.layers[L].self_attn.o_proj).weight.data.clone()
        for L in range(R)
    ]
    base_sh_weights = [engine.layers[L].mlp.shared_expert.down_proj.weight.data.clone() for L in range(R)]

    # Build 240-seq zero-human-dataset ChatWrap + 32 compact 64-token diverse Vocab lexical sequences (`0` human data!)
    ds = build_chatwrap_token_dataset(tok, pad_id, asst_cache=ASST_FP_V4_CACHE, extra_asst_caches=[ASST_FP_CACHE], max_len=160)
    # Add 32 pure-vocab lexical sequences (2,048 distinct clean English/code vocab tokens in 32x64 blocks — 0 external text!)
    vocab = tok.get_vocab()
    clean_vids = [
        tid for s, tid in sorted(vocab.items(), key=lambda kv: kv[1])
        if tid < engine.V and 2 <= len(s) <= 16 and all(32 <= ord(c) < 127 for c in s)
    ]
    # Stride across the entire ASCII English/code vocabulary (`4,096` distinct vocab tokens in `64` seqs x `64`!)
    step_v = max(1, len(clean_vids) // 4096)
    sel_v = clean_vids[::step_v][:4096]
    ids_base, am_base = ds["ids"], ds["am"]
    T_seq = int(ids_base.shape[1])
    n_tr_cw = int(ds["n_tr_seqs"])
    n_va_cw = int(ds["n_va_seqs"])
    # Append 64 pure-vocab lexical blocks ONLY to train split (never val!)
    n_voc_seqs = len(sel_v) // 64
    voc_ids = torch.full((n_voc_seqs, T_seq), pad_id, dtype=torch.long)
    voc_am = torch.zeros((n_voc_seqs, T_seq), dtype=torch.long)
    for k in range(n_voc_seqs):
        blk = sel_v[k * 64 : (k + 1) * 64]
        voc_ids[k, :64] = torch.tensor(blk, dtype=torch.long)
        voc_am[k, :64] = 1
    ids_all = torch.cat([ids_base[:n_tr_cw], voc_ids, ids_base[n_tr_cw:]], dim=0)
    am_all = torch.cat([am_base[:n_tr_cw], voc_am, am_base[n_tr_cw:]], dim=0)
    lens = ds["lens"][:n_tr_cw] + [64] * n_voc_seqs + ds["lens"][n_tr_cw:]
    skips = ds["skips"][:n_tr_cw] + [2] * n_voc_seqs + ds["skips"][n_tr_cw:]
    has_decs = ds["has_decs"][:n_tr_cw] + [False] * n_voc_seqs + ds["has_decs"][n_tr_cw:]
    n_tr_seqs = n_tr_cw + n_voc_seqs
    B = int(ids_all.shape[0])
    print(f"[zt_iter17a] Zero-human-dataset corpus: {n_tr_cw} ChatWrap + {n_voc_seqs} VocabLex train / {n_va_cw} val seqs (T={T_seq})", flush=True)

    # Precompute probes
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

    # Phase 0 (45s!): Cumulative Depth Sweep + Per-Probe DED X-Ray on ZT-Iter 15B (`o_proj` OFF!)
    base_scales = [float(op.out_scale) for op in base_ops_gpu]
    cum_diag: Dict[str, Any] = {}
    for dname, rset in (
        ("D_L10_39_Only", set(range(10, 40))),
        ("D_L00_24", set(range(25))),
        ("D_L00_29", set(range(30))),
        ("D_L00_34", set(range(35))),
        ("D_Full40", set(range(40))),
    ):
        cum_diag[dname] = eval_variant(
            engine, base_ops_gpu, base_o_weights, base_sh_weights, None, None, base_scales,
            set(), set(), rset, True, probes, ids_p, am_p, lp_list, label=dname, run_socratic=False,
        )
    ded_xray = {
        "D_L10_39_Only": inspect_deduction_logits(engine, base_ops_gpu, base_o_weights, base_sh_weights, set(range(10, 40)), probes, ids_p, am_p, lp_list, "D_L10_39_Only"),
        "D_Full40": inspect_deduction_logits(engine, base_ops_gpu, base_o_weights, base_sh_weights, set(range(40)), probes, ids_p, am_p, lp_list, "D_Full40"),
    }

    # Pre-capture EXACT teacher `m_in_ora` on `L00..L09` ONCE -> reused cleanly!
    bs_roll = 32
    h_init_buf = [
        engine.embed_tokens(ids_all[i0 : min(i0 + bs_roll, B)].to(dev)).repeat(1, 1, engine.HC).to(torch.float16).cpu()
        for i0 in range(0, B, bs_roll)
    ]

    recipes = [
        # (name, chart_temp, mcap, M_L, min_per_exp) — R1_T050_M4608_Global already measured (ch=0.667, t1=0.444, +2.12)!
        ("R5_T075_M4608_Min4", 0.75, 0.0, 4608, 4),
        ("R2_T035_M4608_Min4", 0.35, 0.0, 4608, 4),
        ("R3_Top8_M4608_Global", -1.0, 0.0, 4608, 0),
        ("R4_Top8_M4608_Min8", -1.0, 0.0, 4608, 8),
    ]

    all_results: Dict[str, Any] = {}
    best_rname = ""
    best_full40_score = -1.0
    best_L00_09_ops: Optional[List[UniSwiGLUCoreOp]] = None

    for rname, tp_L, mc_L, M_L, mpe in recipes:
        tr0 = time.time()
        print(f"\n==================== ZT-ITER 17A RECIPE: {rname} (T={tp_L}, M={M_L}, min_exp={mpe}) ====================", flush=True)
        h_ora_buf = [t.clone() for t in h_init_buf]
        h_rcm_buf = [t.clone() for t in h_init_buf]
        ops_front10: List[UniSwiGLUCoreOp] = []
        l_logs: List[Dict[str, Any]] = []
        mc_opt = float(mc_L) if mc_L > 0.0 else None

        for L in range(10):
            tl = time.time()
            layer = engine.layers[L]
            rw_f = layer.mlp.gate.weight.float().to(dev)
            se = layer.mlp.shared_expert

            x_rcm_tr_l, x_ora_tr_l, x_dec_tr_l, x_va_l, x_dec_va_l = [], [], [], [], []
            ora_hm, ora_mi, ora_min, rcm_hm, rcm_mi, rcm_min = [], [], [], [], [], []
            cos_sum, cos_cnt = 0.0, 0

            for k, i0 in enumerate(range(0, B, bs_roll)):
                i1 = min(i0 + bs_roll, B)
                bs_k = i1 - i0
                bi, ba = ids_all[i0:i1].to(dev), am_all[i0:i1].to(dev)
                pe_b, idx_b, conv_b = engine._make_pos_and_masks(bi, ba, cache=None)

                def _attn(hc_cpu: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                    h = hc_cpu.to(dev, dtype=engine.dtype)
                    if L == 1 and engine.ple_absorber is not None:
                        h = h + engine.ple_absorber(bi, h, engine.embed_tokens.weight).to(engine.dtype)
                    a_in, ha, ai = layer.attn_hyper_connection(h)
                    ao = (
                        layer.linear_attn(a_in, cache=None, attention_mask=conv_b)
                        if layer.layer_type == "linear_attention"
                        else layer.self_attn(a_in, pe_b, attention_mask=idx_b, cache=None)[0]
                    )
                    hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
                    return layer.mlp_hyper_connection(hpa)

                m_o, hm_o, mi_o = _attn(h_ora_buf[k])
                ora_hm.append(hm_o.to(torch.float16).cpu())
                ora_mi.append(mi_o.to(torch.float16).cpu())
                ora_min.append(m_o.reshape(-1, D).to(torch.float16).cpu())

                if L == 0:
                    m_r, hm_r, mi_r = m_o, hm_o, mi_o
                else:
                    m_r, hm_r, mi_r = _attn(h_rcm_buf[k])
                rcm_hm.append(hm_r.to(torch.float16).cpu())
                rcm_mi.append(mi_r.to(torch.float16).cpu())
                rcm_min.append(m_r.reshape(-1, D).to(torch.float16).cpu())

                for j in range(bs_k):
                    idx_g = i0 + j
                    lp, sk = lens[idx_g], skips[idx_g]
                    if lp <= sk:
                        continue
                    mo_s = m_o[j, sk:lp].float()
                    mr_s = m_r[j, sk:lp].float()
                    cos_sum += float(F.cosine_similarity(mo_s, mr_s, dim=-1).mean().item())
                    cos_cnt += 1
                    if idx_g < n_tr_seqs:
                        x_rcm_tr_l.append(mr_s.cpu())
                        if L > 0:
                            x_ora_tr_l.append(mo_s.cpu())
                        if has_decs[idx_g]:
                            x_dec_tr_l.append(mr_s[-1:].cpu())
                    else:
                        x_va_l.append(mr_s.cpu())
                        if has_decs[idx_g]:
                            x_dec_va_l.append(mr_s[-1:].cpu())
                del bi, ba, pe_b, idx_b, conv_b, m_o, hm_o, mi_o, m_r, hm_r, mi_r

            in_cos = round(cos_sum / max(cos_cnt, 1), 4)
            x_rcm_cat = torch.cat(x_rcm_tr_l, dim=0)
            if int(x_rcm_cat.shape[0]) > 49152:
                x_rcm_cat = x_rcm_cat[torch.linspace(0, int(x_rcm_cat.shape[0]) - 1, steps=49152).long()]
            tr_parts = [x_rcm_cat]
            if x_ora_tr_l:
                x_ora_cat = torch.cat(x_ora_tr_l, dim=0)
                if int(x_ora_cat.shape[0]) > 16384:
                    x_ora_cat = x_ora_cat[torch.linspace(0, int(x_ora_cat.shape[0]) - 1, steps=16384).long()]
                tr_parts.append(x_ora_cat)
            if x_dec_tr_l:
                tr_parts.append(torch.cat(x_dec_tr_l, dim=0).repeat(4, 1))
            x_tr = torch.cat(tr_parts, dim=0).to(dev)
            x_va = torch.cat([torch.cat(x_va_l, dim=0), torch.cat(x_dec_va_l, dim=0).repeat(4, 1)], dim=0).to(dev)

            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            if tp_L < 0.0:
                sc_L = 1.0
                y_tr = eval_true_top8_chunks(chunks_L, x_tr, rw_f, mcap=mc_opt)
                y_va = eval_true_top8_chunks(chunks_L, x_va, rw_f, mcap=mc_opt)
            else:
                y_raw_c = eval_true_top8_chunks(chunks_L, x_tr[:4096], rw_f, mcap=None)
                y_sm_c = eval_chunks_mode(chunks_L, x_tr[:4096], rw_f, "soft", tp_L, mc_opt, 1.0)
                sc_L = min(10.0, max(0.5, float(y_raw_c.pow(2).mean().sqrt().clamp_min(1e-6).item()) / float(y_sm_c.pow(2).mean().sqrt().clamp_min(1e-6).item())))
                del y_raw_c, y_sm_c
                y_tr = eval_chunks_mode(chunks_L, x_tr, rw_f, "soft", tp_L, mc_opt, sc_L)
                y_va = eval_chunks_mode(chunks_L, x_va, rw_f, "soft", tp_L, mc_opt, sc_L)

            op_L, st_L = fit_exactprune_with_floor(
                chunks_L, x_tr, x_va, y_tr, y_va, rw_f,
                M_L=M_L, chart_temp=tp_L, mcap=mc_L, d_init_scale=sc_L,
                scale_inv_power=0.75, min_per_expert=mpe, rms_power=0.35, max_out_scale=1.12, op_dtype=engine.dtype,
            )
            ops_front10.append(op_L)

            if L < 9:
                for k, i0 in enumerate(range(0, B, bs_roll)):
                    bs_k = min(bs_roll, B - i0)
                    vm = am_all[i0 : i0 + bs_k].bool().reshape(-1).to(dev)
                    mf_o = ora_min[k].to(dev, dtype=engine.dtype)
                    sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf_o)) * se(mf_o)
                    yo_m = torch.zeros((int(mf_o.shape[0]), D), dtype=torch.float32, device=dev)
                    if bool(vm.any().item()):
                        mf_v = mf_o[vm].float()
                        yo_m[vm] = eval_true_top8_chunks(chunks_L, mf_v, rw_f, mcap=mc_opt) if tp_L < 0.0 else eval_chunks_mode(chunks_L, mf_v, rw_f, "soft", tp_L, mc_opt, sc_L)
                    h_ora_buf[k] = (ora_hm[k].to(dev, dtype=engine.dtype) + ((yo_m.to(engine.dtype) + sh_o).view(bs_k, T_seq, D).unsqueeze(-2) * ora_mi[k].to(dev, dtype=engine.dtype).unsqueeze(-1)).flatten(-2)).to(torch.float16).cpu()

                    mf_r = rcm_min[k].to(dev, dtype=engine.dtype)
                    sh_r = F.sigmoid(layer.mlp.shared_expert_gate(mf_r)) * se(mf_r)
                    yr_m = op_L(mf_r, mf_r, router_logits=F.linear(mf_r.float(), rw_f)).to(engine.dtype)
                    h_rcm_buf[k] = (rcm_hm[k].to(dev, dtype=engine.dtype) + ((yr_m + sh_r).view(bs_k, T_seq, D).unsqueeze(-2) * rcm_mi[k].to(dev, dtype=engine.dtype).unsqueeze(-1)).flatten(-2)).to(torch.float16).cpu()

            dt_l = round(time.time() - tl, 1)
            l_logs.append({"L": L, "in_cos": in_cos, **st_L, "time_s": dt_l})
            print(f"  [L{L:02d}/09] in_cos={in_cos:.4f} | va_r2={st_L['va_r2']:.4f} | rms={st_L['va_rms']:.3f} | sc={st_L['out_sc']:.3f} | lamD={st_L['lamD']} | 0exp={st_L['0exp']:3d} ({dt_l:4.1f}s)", flush=True)
            del chunks_L, x_tr, x_va, y_tr, y_va, ora_hm, ora_mi, ora_min, rcm_hm, rcm_mi, rcm_min
            torch.cuda.empty_cache()

        # Evaluate BOTH: (1) Isolated `L00–09` Only, AND (2) Full40 Splice (`L00–09_NEW + L10–39_I15B`, `o_proj` OFF!) + Live 5-Prompt Socratic!
        spliced_ops = ops_front10 + base_ops_gpu[10:]
        spliced_scales = [float(op.out_scale) for op in spliced_ops]
        iso_res = eval_variant(
            engine, spliced_ops, base_o_weights, base_sh_weights, None, None, spliced_scales,
            set(), set(), set(range(10)), True, probes, ids_p, am_p, lp_list, label=f"{rname}_L00_09_Only", run_socratic=False,
        )
        full_res = eval_variant(
            engine, spliced_ops, base_o_weights, base_sh_weights, None, None, spliced_scales,
            set(), set(), set(range(40)), True, probes, ids_p, am_p, lp_list, label=f"{rname}_Full40_Splice", run_socratic=True,
        )
        all_results[rname] = {"elapsed_s": round(time.time() - tr0, 1), "layers": l_logs, "iso_L00_09": iso_res, "full40_splice": full_res}
        sc_f = float(full_res["probes"]["overall_reasoning"]["top1_acc"]) + float(full_res["probes"]["overall_reasoning"]["mean_prob"])
        if sc_f > best_full40_score:
            best_full40_score = sc_f
            best_rname = rname
            best_L00_09_ops = ops_front10
            best_tensors: Dict[str, torch.Tensor] = {}
            for _L, _op in enumerate(ops_front10):
                pack_uniswiglu_layer(_op, _L, best_tensors)
            save_safetensors(best_tensors, str(out_dir / "zt_iter17a_best_L00_09_ops.safetensors"), metadata={"best_recipe": rname})
        _atomic_json_save(
            {
                "phase": "zt_iter17a_solve_L00_09_lexical_gate",
                "external_datasets_used": 0,
                "best_recipe": best_rname,
                "elapsed_min": round((time.time() - t0) / 60.0, 2),
                "cum_diag": cum_diag,
                "ded_xray": ded_xray,
                "recipes": all_results,
            },
            out_dir / "zt_iter17a_solve_L00_09_lexical_gate.json",
        )
        del h_ora_buf, h_rcm_buf
        gc.collect()
        torch.cuda.empty_cache()

    out_p = out_dir / "zt_iter17a_solve_L00_09_lexical_gate.json"
    print(f"\n[zt_iter17a] COMPLETE in {(time.time()-t0)/60:.2f} min | BEST={best_rname} -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
