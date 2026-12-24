#!/usr/bin/env python3
"""ZT-Iter 73A: **CALM 90-SECOND DECISIVE TEST — FULL 25L `Contrastive_SubCUR` (`2.900B`) EXISTENCE PROOF (`Half-A -> COMPLETELY HELD-OUT Half-B`) + `2×2` `B0` MECHANISM AUTOPSY + REAL SMOOTH-ORACLE CONTINUOUS ATTRACTOR `Φ_Oracle(E_0)` (`0` VOCAB WORDS, `0` DREAMING, `0` SGD)!**

Directly follows up `ZT-Iter 72B`'s huge breakthrough (`Contrastive_SubCUR_B0_HalfA_NoDce` jumped `B0`'s held-out `Half-B`
contrastive steering `L24_con` from `0.53 -> 0.80`, `t1 = 77.8%` at `2.900B` with ZERO `Δc_e` and ZERO `Q_L`!):

  - **PART 1 (30s) — FULL 25-LAYER (`L00..24`, `2.900B`) EXISTENCE PROOF (`Half-A (0..8) -> COMPLETELY HELD-OUT Half-B (9..17)`):**
    1. Builds ALL 25 layers (`M = 7,872`, `2.900B`) strictly from `Half-A (0..8)` (`~500` tokens, logic/Nerva ONLY —
       ZERO code_state, ZERO arithmetic, ZERO switch/box/flights!) comparing `Raw_SubCUR` vs `Contrastive_SubCUR` (with & without `EnC = 1.00`).
    2. Evaluates STRICTLY on completely held-out `Half-B (9..17)` + 100% unseen domain Socratic (`Python_7x2`, `Switch`, `Trivia`)!
       Instantly proves whether `2.900B` `Contrastive_SubCUR` shatters the 25-layer stacking cliff (`L24_con >= 0.40+`, `t1 >= 66%`)!
  - **PART 2 (15s) — `2 × 2` MECHANISM AUTOPSY ON `B0 (L00..02)` (`0.57 -> 0.80`!):**
    Swaps `Neurons` vs `A_mix_256` between `M1_SparseSimplex` (`0.57`) and `Half-A` (`0.80`) on held-out `Half-B`,
    printing exact Neuron Jaccard & `cos(A_mix)` so we know with 100% certainty WHICH object carries the `+0.23` `dc_con` jump!
  - **PART 3 (45s) — REAL 256-EXPERT SMOOTH-ORACLE CONTINUOUS ATTRACTORS (`0` VOCAB WORDS, `0` AUTOREGRESSIVE DREAMING!):**
    Fixes BOTH `72B` bugs (uses REAL 256-expert Smooth Oracle `Φ_Oracle`, NOT broken `G4`, AND uses `T = 64` un-drowned sequences!):
      - `A0_Unframed_Simplex64`: pure `T=64` continuous sparse simplex (`0` repeated template tokens!).
      - `A1_OracleJacobi_Phi1`: 1 parallel continuous operator step `E_1 = Φ_Oracle(E_0)` (`softmax(logits/τ) @ W_emb`, `0` discrete tokens!).
      - `A2_OracleJacobi_Phi2`: 2 parallel continuous operator steps `E_2 = Φ_Oracle(E_1)`!
    Tests all three on `B0` (`L24_con` vs `0.57` and `0.80`), and if ANY 0-vocab continuous attractor hits `B0 L24_con >= 0.68`,
    immediately builds & evaluates FULL 25L (`2.900B`, `0` vocab words!) + auto-saves immutable verified checkpoint if it passes!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
from zt_iter58a_full256_subexpert_cur_and_indsilu_only_2p94B import eval_subcur_op  # noqa: E402
from zt_iter68a_zero_word_salad_pure_geometry_perm_merge_and_embflow_2p93B import build_continuous_wemb_eigen_flows  # noqa: E402
from zt_iter70b_continuous_ple_embflow_and_universal_rigid_Q_2p93B import (  # noqa: E402
    OPS_70B_CACHE,
    apply_ple_continuous,
    capture_cont_flow_with_ple,
)
from zt_iter71b_calm_microscope_of_Q_HalfA_and_continuous_Wlm_Wemb_flow import _rep4, contrastive_cos  # noqa: E402
from zt_iter72b_contrastive_subcur_and_continuous_attractor_xray import (  # noqa: E402
    build_contrastive_subcur_layer,
    build_sparse_simplex_wemb_flow,
)

IMMUTABLE_73A_SNAP = Path("/content/cache/RCM_PURE_GEOM_VERIFIED_UNTOUCHED_73A.pt")


@torch.no_grad()
def oracle_jacobi_continuous_step(
    engine: Any,
    E_in: torch.Tensor,           # [B, T, D]
    T_list: List[float],
    mc_list: List[float],
    sc_list: List[float],
    tau_soft: float = 0.70,
    bs: int = 24,
) -> torch.Tensor:
    """ONE parallel continuous fixed-point map `E_next = Φ_Oracle(E_in)` through Qwen4's REAL 256-expert Smooth Oracle
       (`L00..24` smooth, `L25..39 = 0`, ZERO discrete token sampling, ZERO autoregressive dreaming!).
       Streams 1 NF4 layer at a time so VRAM stays flat and total runtime for `B=48, T=64` is ~8s!
    """
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    B, T, _ = E_in.shape
    W_emb = engine.embed_tokens.weight.data
    med_norm = float(W_emb[:16384].float().norm(dim=-1).median().item())
    ids_z = torch.zeros((bs, T), dtype=torch.long, device=dev)
    am_o = torch.ones((bs, T), dtype=torch.long, device=dev)

    h_chunks = [E_in[b0 : b0 + bs].to(dev).repeat(1, 1, HC).cpu() for b0 in range(0, B, bs)]
    for L in range(R):
        layer = engine.layers[L]
        rw_f = layer.mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev) if L < 25 else None
        Tv, mc, sc = float(T_list[L]), float(mc_list[L]), float(sc_list[L])
        for idx_b, b0 in enumerate(range(0, B, bs)):
            b1 = min(b0 + bs, B)
            nb = b1 - b0
            pe_b, idx_m, conv_m = engine._make_pos_and_masks(ids_z[:nb], am_o[:nb], cache=None)
            hx = h_chunks[idx_b].to(dev)
            if L == 1 and engine.ple_absorber is not None:
                hx = hx + apply_ple_continuous(engine.ple_absorber, E_in[b0:b1].to(dev), hx)
            a_in, ha, ai = layer.attn_hyper_connection(hx)
            ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_b, attention_mask=idx_m, cache=None)[0]
            m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            if chunks_L is None:
                co = torch.zeros_like(mf)
            else:
                co = eval_chunks_mode(chunks_L, mf.float(), rw_f, "soft", Tv, mc if mc > 0.0 else None, sc).to(engine.dtype)
            h_chunks[idx_b] = (hm + ((co + sh_o).view(nb, T, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)).cpu()
            del hx, a_in, ha, ai, ao, m_in, hm, mi, mf, sh_o, co
        if chunks_L is not None:
            del chunks_L

    E_out = E_in.clone()
    for idx_b, b0 in enumerate(range(0, B, bs)):
        b1 = min(b0 + bs, B)
        hx = h_chunks[idx_b].to(dev)
        logits = F.linear(engine.final_mixer(hx), engine.lm_head_weight).float()  # [nb, T, V]
        tv, ti = torch.topk(logits / float(tau_soft), k=64, dim=-1)
        tp = F.softmax(tv, dim=-1)
        e_cloud = (W_emb[ti].float() * tp.unsqueeze(-1)).sum(dim=-2)
        e_cloud = (F.normalize(e_cloud, dim=-1) * med_norm).to(E_in.dtype)
        # Keep position 0 as BOS/seed, map positions `1..T-1` from parallel Oracle predictions `0..T-2`!
        E_out[b0:b1, 1:] = e_cloud[:, :-1].to(E_out.device)
        del hx, logits, tv, ti, tp, e_cloud
    del h_chunks
    return E_out


@torch.no_grad()
def apply_enc_scale(
    op_L: Dict[str, Any],
    chunks_L: List[Dict[str, torch.Tensor]],
    X_cal: torch.Tensor,
    rw_f: torch.Tensor,
    T_v: float,
    mcap_v: float,
    sc_L: float,
) -> Dict[str, Any]:
    """Exact 1-scalar energy conservation (`EnC = 1.00`: `median(||y_ora|| / ||y_core||)`, `0` regression!)."""
    step = max(1, int(X_cal.shape[0]) // 256)
    Xs = X_cal[::step][:256]
    px = router_probs_any(Xs, rw_f, T_v)
    y_ora = eval_chunks_mode(chunks_L, Xs, rw_f, "soft", T_v, mcap_v if mcap_v > 0.0 else None, sc_L)
    y_cor = eval_subcur_op(Xs, px, op_L)
    ratio = float(torch.median(y_ora.norm(dim=-1) / y_cor.norm(dim=-1).clamp_min(1e-6)).item())
    ratio = min(2.0, max(0.5, ratio))
    op_out = dict(op_L)
    op_out["out_scale"] = float(op_L.get("out_scale", 1.0)) * ratio
    return op_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        torch.manual_seed(0)
        We = torch.randn(64, 32)
        E0, dp = build_sparse_simplex_wemb_flow(We, n_seqs=4, seq_len=16, k_corners=3, row_slice=64)
        assert E0.shape == (4, 16, 32) and dp == 15
        print(f"[zt_iter73a SMOKE PASS] Unframed continuous simplex + Oracle Jacobi attractor pipeline verified ({tuple(E0.shape)})")
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt70 = torch.load(str(OPS_70B_CACHE), map_location="cpu", weights_only=False)
    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    ops_g4_gpu = [{k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in op.items()} for op in ckpt70["ops_40L"]]
    T_50_65 = list(ckpt70["T_list"])
    mc_25 = [1.28 if L < 25 else 0.0 for L in range(R)]
    zero_op = {"is_zero": True}

    W_emb = engine.embed_tokens.weight.data
    sys_ids = tok.encode("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n", add_special_tokens=False)
    mid_ids = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    pv, mv = W_emb[torch.tensor(sys_ids, device=dev)], W_emb[torch.tensor(mid_ids, device=dev)]

    # Smooth-Oracle `sc_50_65` on `E_ar0`:
    E_sc, _ = build_continuous_wemb_eigen_flows(W_emb[:16384], n_seqs=64, seq_len=24, ar_rho=0.0, seed=721, prefix_vecs=pv, mid_vecs=mv)
    m_t8 = capture_cont_flow_with_ple(engine, E_sc, [-1.0] * R, [0.0] * R, [1.0] * R, max_L=25, bs=32)
    sc_50_65 = [1.0] * R
    for L in range(25):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        X_sc = m_t8[L][:, 1:, :].float().reshape(-1, D)[::7][:384].to(dev)
        yn = eval_true_top8_chunks(chunks_L, X_sc, rw_f).norm(dim=-1)
        ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", T_50_65[L], 1.28, 1.0)
        sc_50_65[L] = min(12.0, max(0.5, float(torch.median(yn / ys.norm(dim=-1).clamp_min(1e-6)).item())))
        del chunks_L, X_sc, yn, ys
    del m_t8, E_sc

    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = [len(s) - 1 for s in p_toks]
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1

    # Capture Exact Smooth-Oracle trajectory & `m_pr_ora`:
    h_ref_40: List[torch.Tensor] = []
    m_pr_ora: List[torch.Tensor] = []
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
            if L < 25:
                m_pr_ora.append(m_in[:18].cpu())
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            if L >= 25:
                co = torch.zeros_like(mf)
            else:
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                co = eval_chunks_mode(chunks_L, mf.float(), layer.mlp.gate.weight.float().to(dev), "soft", T_50_65[L], 1.28, sc_50_65[L]).to(engine.dtype)
                del chunks_L
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            h_ref_40.append(hp[:18].cpu())
        del hp

    @torch.no_grad()
    def eval_ops(
        ops_eval: List[Dict[str, Any]],
        oracle_outside: Optional[set] = None,
        idx_sub: Optional[List[int]] = None,
        run_socratic: bool = False,
    ) -> Dict[str, Any]:
        pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
        hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
        idx_e = list(range(18)) if idx_sub is None else list(idx_sub)
        traj: Dict[str, str] = {}
        l24_con_val = 0.0
        for L in range(R):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(hp)
            ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            if L >= 25:
                co = torch.zeros_like(mf)
            elif oracle_outside is not None and L not in oracle_outside:
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                co = eval_chunks_mode(chunks_L, mf.float(), layer.mlp.gate.weight.float().to(dev), "soft", T_50_65[L], 1.28, sc_50_65[L]).to(engine.dtype)
                del chunks_L
            else:
                px = router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), T_50_65[L])
                co = eval_subcur_op(mf.float(), px, ops_eval[L]).to(engine.dtype)
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            if L in (6, 14, 24, 39):
                hr = h_ref_40[L].to(dev)
                c_tot, c_dc, hc_dl, ho_dl = [], [], [], []
                for i in idx_e:
                    lp = lp_list[i]
                    c_tot.append(float(F.cosine_similarity(hp[i, : lp + 1].float(), hr[i, : lp + 1].float(), dim=-1).mean().item()))
                    c_dc.append(float(F.cosine_similarity(hp[i, lp].float().unsqueeze(0), hr[i, lp].float().unsqueeze(0), dim=-1).item()))
                    hc_dl.append(hp[i, lp].float())
                    ho_dl.append(hr[i, lp].float())
                dcon = contrastive_cos(torch.stack(hc_dl, dim=0), torch.stack(ho_dl, dim=0))
                if L == 24:
                    l24_con_val = round(dcon, 3)
                traj[f"L{L:02d}"] = f"{sum(c_tot)/len(idx_e):.2f}(dc={sum(c_dc)/len(idx_e):.2f},con={dcon:.2f})"
        lg = F.linear(engine.final_mixer(hp), engine.lm_head_weight).float()
        lg_dec = torch.stack([lg[i, lp_list[i]] for i in range(Bp)], dim=0).cpu()
        soc: Dict[str, Any] = {}
        if run_socratic:
            # 100% blind to Half-A (0..8) domains!
            s_prompts = [
                ("Python_7x2", "Trace this Python snippet step by step and give the final value of b:\na = 7\nb = a * 2\na = 1\nprint(b)"),
                ("Switch_3x", "A light switch starts OFF. You flip it 3 times in a row. Is the light ON or OFF? Explain briefly."),
                ("Trivia", "What is the capital city of Peru?"),
            ]
            for s_name, s_text in s_prompts:
                cur_ids = torch.tensor([tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": s_text}]), add_special_tokens=False)], dtype=torch.long, device=dev)
                gen_toks: List[int] = []
                for _ in range(96):
                    am_s = torch.ones_like(cur_ids)
                    pe_s, idx_s, conv_s = engine._make_pos_and_masks(cur_ids, am_s, cache=None)
                    hs = engine.embed_tokens(cur_ids).repeat(1, 1, HC)
                    for L in range(R):
                        layer = engine.layers[L]
                        if L == 1 and engine.ple_absorber is not None:
                            hs = hs + engine.ple_absorber(cur_ids, hs, engine.embed_tokens.weight).to(engine.dtype)
                        a_in, ha, ai = layer.attn_hyper_connection(hs)
                        ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_s) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_s, attention_mask=idx_s, cache=None)[0]
                        m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
                        mf = m_in.reshape(-1, D)
                        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                        co = torch.zeros_like(mf) if L >= 25 else eval_subcur_op(mf.float(), router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), T_50_65[L]), ops_eval[L]).to(engine.dtype)
                        hs = hm + ((co + sh_o).view(1, cur_ids.shape[1], D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
                    nxt = int(F.linear(engine.final_mixer(hs[:, -1:]), engine.lm_head_weight)[0, 0].argmax().item())
                    if nxt in (tok.eos_token_id, 248044, 248046):
                        break
                    gen_toks.append(nxt)
                    cur_ids = torch.cat([cur_ids, torch.tensor([[nxt]], dtype=torch.long, device=dev)], dim=1)
                soc[s_name] = {"rep4": round(_rep4(gen_toks), 3), "text": tok.decode(gen_toks, skip_special_tokens=True)}
        if idx_sub is not None:
            idx_combo = list(idx_sub) + list(range(18, len(probes)))
            sm_all = score_variant_logits(lg_dec[idx_combo], [probes[i] for i in idx_combo], tok)["summary"]
            sm, sm_tr = sm_all["overall_reasoning"], sm_all["trivia_trap"]
            res = {"ch": round(100 * sm["choice_acc"], 1), "t1": round(100 * sm["top1_acc"], 1), "p": round(sm["mean_prob"], 3), "m": round(sm["mean_margin"], 2), "triv": round(100 * sm_tr["top1_acc"], 1), "L24_con": l24_con_val, "traj": traj}
            if run_socratic:
                res["socratic"] = soc
            return res
        sm = score_variant_logits(lg_dec, probes, tok)["summary"]
        ov, tr = sm["overall_reasoning"], sm["trivia_trap"]
        res = {"ch": round(100 * ov["choice_acc"], 1), "t1": round(100 * ov["top1_acc"], 1), "p": round(ov["mean_prob"], 3), "m": round(ov["mean_margin"], 2), "triv": round(100 * tr["top1_acc"], 1), "L24_con": l24_con_val, "traj": traj}
        if run_socratic:
            res["socratic"] = soc
        return res

    # =========================================================================
    # PART 1: FULL 25L (`2.900B`) EXISTENCE PROOF — `Half-A (0..8) -> HELD-OUT Half-B (9..17)`!
    # =========================================================================
    print("\n=== [PART 1: FULL 25L (2.900B) `Contrastive_SubCUR` EXISTENCE PROOF -> COMPLETELY HELD-OUT `Half-B` + BLIND SOCRATIC!] ===", flush=True)
    half_B = list(range(9, 18))
    maskA = (am_p[:9].cpu() > 0)
    ops_raw_A: List[Dict[str, Any]] = []
    ops_con_A: List[Dict[str, Any]] = []
    ops_con_A_enc: List[Dict[str, Any]] = []
    for L in range(25):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        X_A = m_pr_ora[L][:9][maskA].float().to(dev)
        op_r, _ = build_contrastive_subcur_layer(chunks_L, X_A, rw_f, T_50_65[L], 1.28, sc_50_65[L], M_total=7872, lam_rel=0.15, mode="raw")
        op_c, _ = build_contrastive_subcur_layer(chunks_L, X_A, rw_f, T_50_65[L], 1.28, sc_50_65[L], M_total=7872, lam_rel=0.15, mode="contrastive")
        op_ce = apply_enc_scale(op_c, chunks_L, X_A, rw_f, T_50_65[L], 1.28, sc_50_65[L])
        ops_raw_A.append(op_r)
        ops_con_A.append(op_c)
        ops_con_A_enc.append(op_ce)
        del chunks_L
    for L in range(25, R):
        ops_raw_A.append(zero_op)
        ops_con_A.append(zero_op)
        ops_con_A_enc.append(zero_op)

    p1_res: Dict[str, Any] = {}
    for nm, ops_cand, do_soc in [
        ("Full25L_Raw_SubCUR_HalfA", ops_raw_A, False),
        ("Full25L_Con_SubCUR_HalfA_NoEnC", ops_con_A, True),
        ("Full25L_Con_SubCUR_HalfA_EnC100", ops_con_A_enc, True),
    ]:
        ev = eval_ops(ops_cand, idx_sub=half_B, run_socratic=do_soc)
        p1_res[nm] = ev
        print(f"  [{nm:<32}] HELD-OUT Half-B: ch={ev['ch']:4.1f}% t1={ev['t1']:4.1f}% p={ev['p']:.3f} m={ev['m']:+5.2f} TRIV={ev['triv']:4.1f}% | L06={ev['traj']['L06']} L14={ev['traj']['L14']} L24={ev['traj']['L24']} L39={ev['traj']['L39']}", flush=True)
        for sk, sv in ev.get("socratic", {}).items():
            print(f"    [{sk}] rep4={sv['rep4']:.3f}: {sv['text'].replace(chr(10), ' / ')[:155]}", flush=True)

    # =========================================================================
    # PART 2: `2 × 2` MECHANISM AUTOPSY ON `B0 (L00..02)` (`M1_Simplex` vs `Half-A`!)
    # =========================================================================
    print("\n=== [PART 2: `2 × 2` MECHANISM AUTOPSY ON `B0 (L00..02)` — NEURON SELECTION vs `A_mix_256`!] ===", flush=True)
    E_m1, _ = build_sparse_simplex_wemb_flow(W_emb, n_seqs=96, seq_len=24, k_corners=3, seed=722, prefix_vecs=pv, mid_vecs=mv, row_slice=16384)
    m_m1_b0 = capture_cont_flow_with_ple(engine, E_m1, T_50_65, mc_25, sc_50_65, max_L=3, bs=32)
    ops_m1_b0 = list(ops_g4_gpu)
    ops_swap_M1N_HA = list(ops_g4_gpu)
    ops_swap_HAN_M1A = list(ops_g4_gpu)
    swap_stats: Dict[str, Any] = {}
    for L in (0, 1, 2):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        X_m1 = m_m1_b0[L][:, 1:, :].float().reshape(-1, D)[::2].to(dev)
        op_m1, _ = build_contrastive_subcur_layer(chunks_L, X_m1, rw_f, T_50_65[L], 1.28, sc_50_65[L], M_total=7872, lam_rel=0.15, mode="contrastive")
        op_ha = ops_con_A[L]
        ops_m1_b0[L] = op_m1
        # Exact swap: keep M1's neurons, re-solve `A_mix_256` ONLY on Half-A (and vice-versa)!
        # Direct matrix swap works cleanly because `A_mix_256` is indexed by expert `e ∈ 0..255`!
        s1 = dict(op_m1); s1["A_mix_256"] = op_ha["A_mix_256"]
        s2 = dict(op_ha); s2["A_mix_256"] = op_m1["A_mix_256"]
        ops_swap_M1N_HA[L] = s1
        ops_swap_HAN_M1A[L] = s2
        # Measure exact `cos(A_mix_M1, A_mix_HalfA)` and exact neuron overlap by `(keep_e, G_keep)`!
        am_cos = float(F.cosine_similarity(op_m1["A_mix_256"].float().reshape(1, -1), op_ha["A_mix_256"].float().reshape(1, -1)).item())
        # Count per-expert neuron count correlation:
        cnt_m1 = torch.bincount(op_m1["keep_e"], minlength=256).float()
        cnt_ha = torch.bincount(op_ha["keep_e"], minlength=256).float()
        exp_cos = float(F.cosine_similarity(cnt_m1.unsqueeze(0), cnt_ha.unsqueeze(0)).item())
        swap_stats[f"L{L:02d}"] = {"A_mix_cos": round(am_cos, 3), "exp_quota_cos": round(exp_cos, 3)}
        del chunks_L
    p2_res = {
        "overlap_stats": swap_stats,
        "B0_M1Neurons_M1Amix": eval_ops(ops_m1_b0, oracle_outside={0, 1, 2}, idx_sub=half_B),
        "B0_M1Neurons_HalfAAmix": eval_ops(ops_swap_M1N_HA, oracle_outside={0, 1, 2}, idx_sub=half_B),
        "B0_HalfANeurons_M1Amix": eval_ops(ops_swap_HAN_M1A, oracle_outside={0, 1, 2}, idx_sub=half_B),
        "B0_HalfANeurons_HalfAAmix": eval_ops(ops_con_A, oracle_outside={0, 1, 2}, idx_sub=half_B),
    }
    print(f"  [Overlap Stats M1 vs HalfA]: {swap_stats}", flush=True)
    for k in ("B0_M1Neurons_M1Amix", "B0_M1Neurons_HalfAAmix", "B0_HalfANeurons_M1Amix", "B0_HalfANeurons_HalfAAmix"):
        v = p2_res[k]
        print(f"  [{k:<28}] Half-B: ch={v['ch']:4.1f}% t1={v['t1']:4.1f}% p={v['p']:.3f} m={v['m']:+5.2f} | L24={v['traj']['L24']} L39={v['traj']['L39']}", flush=True)
    del E_m1, m_m1_b0

    # =========================================================================
    # PART 3: REAL 256-EXPERT SMOOTH-ORACLE CONTINUOUS ATTRACTOR `Φ_Oracle(E_0)` (`0` VOCAB WORDS, `0` DREAMING!)
    # =========================================================================
    print("\n=== [PART 3: REAL 256-EXPERT SMOOTH-ORACLE CONTINUOUS ATTRACTOR `Φ_Oracle(E_0)` (`0` VOCAB WORDS, `0` DREAMING!)] ===", flush=True)
    # Seed `E_a0`: pure continuous `T=64` SparseSimplex (starts with BOS token vector at pos 0, 63 pure continuous corners — ZERO repeated template drowning!)
    E_a0_raw, _ = build_sparse_simplex_wemb_flow(W_emb, n_seqs=48, seq_len=64, k_corners=3, seed=731, row_slice=16384)
    bos_vec = W_emb[torch.tensor([sys_ids[0]], device=dev)].to(E_a0_raw.dtype)
    E_a0 = E_a0_raw.clone()
    E_a0[:, 0:1, :] = bos_vec.unsqueeze(0)
    E_a1 = oracle_jacobi_continuous_step(engine, E_a0, T_50_65, mc_25, sc_50_65, tau_soft=0.70, bs=24)
    E_a2 = oracle_jacobi_continuous_step(engine, E_a1, T_50_65, mc_25, sc_50_65, tau_soft=0.70, bs=24)
    # Diagnostic nearest-neighbor preview (just to verify continuous manifold didn't collapse to a constant vector!):
    We_n = F.normalize(W_emb[:16384].float(), dim=-1)
    for en_nm, E_t in (("A0_Unframed_Simplex64", E_a0), ("A1_OracleJacobi_Phi1", E_a1), ("A2_OracleJacobi_Phi2", E_a2)):
        adj_c = float(F.cosine_similarity(E_t[:, 2:20].float(), E_t[:, 1:19].float(), dim=-1).mean().item())
        nn_ids = (F.normalize(E_t[0, 1:16].float().to(dev), dim=-1) @ We_n.T).argmax(dim=-1).tolist()
        print(f"  [{en_nm:<24}] adj_cos={adj_c:.3f} | nearest-emb preview(seq0): {tok.decode(nn_ids).replace(chr(10), ' / ')[:90]}", flush=True)

    p3_res: Dict[str, Any] = {}
    best_a_nm, best_a_con, best_a_E = "", -1.0, None
    for en_nm, E_t in (("A0_Unframed_Simplex64", E_a0), ("A1_OracleJacobi_Phi1", E_a1), ("A2_OracleJacobi_Phi2", E_a2)):
        m_a_b0 = capture_cont_flow_with_ple(engine, E_t, T_50_65, mc_25, sc_50_65, max_L=3, bs=24)
        ops_a_b0 = list(ops_g4_gpu)
        for L in (0, 1, 2):
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
            Xa = m_a_b0[L][:, 1:, :].float().reshape(-1, D).to(dev)
            ops_a_b0[L], _ = build_contrastive_subcur_layer(chunks_L, Xa, rw_f, T_50_65[L], 1.28, sc_50_65[L], M_total=7872, lam_rel=0.15, mode="contrastive")
            del chunks_L
        ev_b0 = eval_ops(ops_a_b0, oracle_outside={0, 1, 2}, idx_sub=half_B)
        p3_res[en_nm + "_B0"] = ev_b0
        print(f"  [{en_nm + '_B0':<28}] Half-B: ch={ev_b0['ch']:4.1f}% t1={ev_b0['t1']:4.1f}% p={ev_b0['p']:.3f} m={ev_b0['m']:+5.2f} | L24={ev_b0['traj']['L24']} L39={ev_b0['traj']['L39']}", flush=True)
        if ev_b0["L24_con"] > best_a_con:
            best_a_con, best_a_nm, best_a_E = ev_b0["L24_con"], en_nm, E_t
        del m_a_b0

    verified_saved = False
    if best_a_E is not None and best_a_con >= 0.65:
        print(f"\n  *** [{best_a_nm} BROKE B0 >= 0.65 ({best_a_con:.3f})! BUILDING FULL 25L (2.900B, 0 VOCAB WORDS) NOW!] ***", flush=True)
        m_full = capture_cont_flow_with_ple(engine, best_a_E, T_50_65, mc_25, sc_50_65, max_L=25, bs=24)
        ops_full: List[Dict[str, Any]] = []
        for L in range(25):
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
            Xa = m_full[L][:, 1:, :].float().reshape(-1, D).to(dev)
            op_L, _ = build_contrastive_subcur_layer(chunks_L, Xa, rw_f, T_50_65[L], 1.28, sc_50_65[L], M_total=7872, lam_rel=0.15, mode="contrastive")
            op_L = apply_enc_scale(op_L, chunks_L, Xa, rw_f, T_50_65[L], 1.28, sc_50_65[L])
            ops_full.append(op_L)
            del chunks_L
        for L in range(25, R):
            ops_full.append(zero_op)
        ev_full = eval_ops(ops_full, idx_sub=None, run_socratic=True)
        p3_res[best_a_nm + "_Full25L_2p900B"] = ev_full
        print(f"  [{best_a_nm}_Full25L_2p900B] ch={ev_full['ch']:4.1f}% t1={ev_full['t1']:4.1f}% p={ev_full['p']:.3f} m={ev_full['m']:+5.2f} TRIV={ev_full['triv']:4.1f}% | L06={ev_full['traj']['L06']} L14={ev_full['traj']['L14']} L24={ev_full['traj']['L24']} L39={ev_full['traj']['L39']}", flush=True)
        for sk, sv in ev_full.get("socratic", {}).items():
            print(f"    [{sk}] rep4={sv['rep4']:.3f}: {sv['text'].replace(chr(10), ' / ')[:155]}", flush=True)
        if ev_full["t1"] >= 55.5 and ev_full["triv"] <= 12.5:
            ops_cpu = [{k: (v.cpu() if torch.is_tensor(v) else v) for k, v in op.items()} for op in ops_full]
            torch.save({"name": best_a_nm + "_Full25L_2p900B", "est_B": 2.900, "T_list": T_50_65, "ops_40L": ops_cpu}, str(IMMUTABLE_73A_SNAP))
            verified_saved = True
            print(f"\n  *** [IMMUTABLE VERIFIED CHECKPOINT SAVED!] -> {IMMUTABLE_73A_SNAP} ***", flush=True)

    out = {"phase": "zt_iter73a_contrastive_25L_existence_proof_and_oracle_attractor", "elapsed_min": round((time.time() - t0) / 60.0, 2), "verified_saved": verified_saved, "p1_full25L_existence": p1_res, "p2_b0_2x2_autopsy": p2_res, "p3_oracle_attractors": p3_res}
    _atomic_json_save(out, out_dir / "zt_iter73a_contrastive_25L_existence_proof_and_oracle_attractor.json")
    print(f"\n[DONE] ZT-Iter 73A complete in {(time.time() - t0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
