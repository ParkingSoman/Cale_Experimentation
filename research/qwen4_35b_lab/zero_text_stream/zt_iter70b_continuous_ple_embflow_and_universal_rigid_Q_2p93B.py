#!/usr/bin/env python3
"""ZT-Iter 70B: **FIXING THE `25.2°` LAYER-1 `PLE` BUG IN CONTINUOUS `W_emb` FLOWS (`0` VOCAB WORDS!) + UNIVERSAL RIGID HIGHWAY ROTATION `Q_L` (`0.029B`, `<= 2.93B`, `0` Dreams, `0` Word-Salad, `0` SGD)!**

Built directly from the two crystal-clear discoveries of `ZT-Iter 69B + 70A`:
  1. `70A Part 1` exposed the exact fingerprint of `G3`'s tilt: **Lane 3 never tilted (`0.27°–0.66°`), while Lanes 0, 1, 2 tilted `20°–30°` starting right at Layer 2 (`25.2°`)** — the EXACT 3 lanes written by Layer-1 `StreamSeparatedPLEAbsorber`, which `68A`'s `capture_continuous_flow_traj` completely skipped!
  2. Reading `StreamSeparatedPLEAbsorber._featurize(e_m2, e_m1, e_0, h_mix)` revealed it operates **DIRECTLY ON PURE CONTINUOUS EMBEDDING VECTORS `(e_m2, e_m1, e_0)` — ZERO discrete token IDs needed!**
  3. **`ZT-Iter 70B` tests cleanly (100% ZERO vocab words, ZERO word-salad, ZERO dreams, ZERO SGD):**
     - **Step 1:** Rebuilds our `0`-word-salad base core **`G4_ContPLE_SubCUR`** (`M = 7,872` -> `2.900B` so adding `7` rigid `Q_L` stays strictly `2.929B < 2.94B`!) WITH exact continuous Layer-1 `PLE` active on clean top-SVD continuous `W_emb` flows!
     - **Step 2:** Computes Identity-Anchored Rigid Procrustes `Q_L = polar(H_c^T H_o + λ I)` (`0.029B`) on an **INDEPENDENT out-of-sample continuous `W_emb + PLE` flow** (preventing `69B`'s self-blindness!) AND directly measures `cos(Q_L^{0-word-salad} - I, Q_L^{Half-A} - I)` to verify exact geometric alignment!
     - **Step 3:** Evaluates Full-40L + Live Socratic (auto-saving untouched immutable checkpoint `/content/cache/RCM_PURE_GEOM_VERIFIED_UNTOUCHED_70B.pt` immediately on pass!) + clean read-only Half-A -> Held-Out Half-B check on `G4`!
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
from quarry_pure_law_microscope import build_microscope_probes  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter44a_whole_system_coupled_40L_analytic_dD_and_drift_heal import GSYS_44A_CACHE  # noqa: E402
from zt_iter50c_cur_manifold_body_balanced_and_subexpert_2p88B import apply_energy_conservation  # noqa: E402
from zt_iter55a_10000x_gaussian_operator_dfolding_and_choir_xray import make_true_zero_op  # noqa: E402
from zt_iter58a_full256_subexpert_cur_and_indsilu_only_2p94B import eval_subcur_op  # noqa: E402
from zt_iter58b_gsys_mixed_subcur_tail_and_coupled_2p94B import build_gsys_sqrt  # noqa: E402
from zt_iter59a_router_cone_weighted_mixed_subcur_2p94B import (  # noqa: E402
    build_cone_mixed_ops_from_bundle,
    precompute_layer_cone_bundle,
)
from zt_iter65b_routed_neuron_dD_and_sparse_depth_2p93B import est_params_B_65b  # noqa: E402
from zt_iter69a_calm_highway_rigid_procrustes_at_6_attn_checkpoints import (  # noqa: E402
    CHECKPOINTS,
    apply_highway_align,
    eval_40L_69a,
)
from zt_iter69b_calm_identity_anchored_procrustes_and_existence_proof import (  # noqa: E402
    eval_split_halfB,
    fit_identity_anchored_procrustes,
)
from zt_iter70a_anatomy_of_universal_rigid_rotation_and_0salad_geodesic import (  # noqa: E402
    build_top_svd_continuous_wemb_flow,
    fit_geodesic_mean_rotation_4lane,
)

IMMUTABLE_70B_SNAP = Path("/content/cache/RCM_PURE_GEOM_VERIFIED_UNTOUCHED_70B.pt")
OPS_70B_CACHE = Path("/content/cache/zt_iter70b_g4_contple_40L_ops.pt")


@torch.no_grad()
def apply_ple_continuous(ple_absorber: Any, E_cont: torch.Tensor, h_pre: torch.Tensor) -> torch.Tensor:
    """Apply Qwen4's exact `StreamSeparatedPLEAbsorber` DIRECTLY on pure continuous embedding flows `E_cont [B, T, D]` (`0` discrete token IDs!)."""
    HC = int(ple_absorber.w_streams.shape[0])
    D = int(ple_absorber.w_streams.shape[1])
    T = int(E_cont.shape[1])
    e_0 = E_cont
    e_m1 = torch.cat([E_cont[:, :1], E_cont[:, :-1]], dim=1)
    e_m2 = torch.cat([E_cont[:, :1], E_cont[:, :1], E_cont[:, :-2]], dim=1) if T >= 2 else e_m1
    h_mix = h_pre.unflatten(-1, (HC, D)).mean(dim=-2)
    feat = ple_absorber._featurize(e_m2, e_m1, e_0, h_mix)
    out_hc = torch.einsum("btf,hdf->bthd", feat, ple_absorber.w_streams)
    return out_hc.flatten(-2).to(h_pre.dtype)


@torch.no_grad()
def capture_cont_flow_with_ple(
    engine: Any,
    E_cont: torch.Tensor,
    T_list: List[float],
    mc_list: List[float],
    sc_list: List[float],
    max_L: int = 25,
    bs: int = 32,
) -> List[torch.Tensor]:
    """Propagate pure continuous `W_emb` flows `E_cont` through Layers `0..max_L-1` WITH exact continuous Layer-1 `PLE` active!"""
    D, HC, dev = engine.D, engine.HC, engine.device
    B, T, _ = E_cont.shape
    am_dummy = torch.ones((bs, T), dtype=torch.long, device=dev)
    ids_dummy = torch.zeros((bs, T), dtype=torch.long, device=dev)
    h_chunks = [E_cont[b0 : b0 + bs].to(dev).repeat(1, 1, HC).cpu() for b0 in range(0, B, bs)]
    out_m: List[torch.Tensor] = []

    for L in range(max_L):
        layer = engine.layers[L]
        rw_f = layer.mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        Tv, mc, sc = float(T_list[L]), float(mc_list[L]), float(sc_list[L])
        m_L_chunks = []
        for idx_b, b0 in enumerate(range(0, B, bs)):
            b1 = min(b0 + bs, B)
            nb = b1 - b0
            pe_b, idx_m, conv_m = engine._make_pos_and_masks(ids_dummy[:nb], am_dummy[:nb], cache=None)
            hb = h_chunks[idx_b].to(dev)
            if L == 1 and engine.ple_absorber is not None:
                hb = hb + apply_ple_continuous(engine.ple_absorber, E_cont[b0:b1].to(dev), hb)
            a_in, ha, ai = layer.attn_hyper_connection(hb)
            ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_b, attention_mask=idx_m, cache=None)[0]
            m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
            m_L_chunks.append(m_in.cpu())
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            if Tv < 0.0:
                co = eval_true_top8_chunks(chunks_L, mf.float(), rw_f).to(engine.dtype)
            else:
                co = eval_chunks_mode(chunks_L, mf.float(), rw_f, "soft", Tv, mc if mc > 0.0 else None, sc).to(engine.dtype)
            h_chunks[idx_b] = (hm + ((co + sh_o).view(nb, T, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)).cpu()
            del hb, a_in, ha, ai, ao, m_in, hm, mi, mf, sh_o, co
        out_m.append(torch.cat(m_L_chunks, dim=0))
        del chunks_L
    return out_m


@torch.no_grad()
def fit_seq_anchored_with_cont_ple(
    engine: Any,
    ops_40_gpu: List[Dict[str, Any]],
    T_list: List[float],
    mc_list: List[float],
    sc_list: List[float],
    E_cal: torch.Tensor,
    dec_pos: int,
    lam_rel: float,
    use_scale: bool = False,
    ids_cal_opt: Optional[torch.Tensor] = None,
    am_cal_opt: Optional[torch.Tensor] = None,
) -> Dict[int, Dict[str, Any]]:
    D, HC, dev = engine.D, engine.HC, engine.device
    B, T, _ = E_cal.shape
    bs = 32
    ids_d = torch.zeros((B, T), dtype=torch.long, device=dev) if ids_cal_opt is None else ids_cal_opt.to(dev)
    am_d = torch.ones((B, T), dtype=torch.long, device=dev) if am_cal_opt is None else am_cal_opt.to(dev)
    h_ora = [E_cal[b0 : b0 + bs].to(dev).repeat(1, 1, HC).cpu() for b0 in range(0, B, bs)]
    h_cor = [x.clone() for x in h_ora]
    align_map: Dict[int, Dict[str, Any]] = {}

    for L in range(max(CHECKPOINTS) + 1):
        layer = engine.layers[L]
        rw_f = layer.mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        op_L = ops_40_gpu[L]
        Tv, mc, sc = float(T_list[L]), float(mc_list[L]), float(sc_list[L])

        for idx_b, b0 in enumerate(range(0, B, bs)):
            b1 = min(b0 + bs, B)
            nb = b1 - b0
            pe_b, idx_m, conv_m = engine._make_pos_and_masks(ids_d[b0:b1], am_d[b0:b1], cache=None)
            E_b = E_cal[b0:b1].to(dev)
            for state_list, is_ora in ((h_ora, True), (h_cor, False)):
                hx = state_list[idx_b].to(dev)
                if L == 1 and engine.ple_absorber is not None:
                    if ids_cal_opt is not None:
                        hx = hx + engine.ple_absorber(ids_d[b0:b1], hx, engine.embed_tokens.weight).to(engine.dtype)
                    else:
                        hx = hx + apply_ple_continuous(engine.ple_absorber, E_b, hx)
                a_in, ha, ai = layer.attn_hyper_connection(hx)
                ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_b, attention_mask=idx_m, cache=None)[0]
                m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
                mf = m_in.reshape(-1, D)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                if is_ora:
                    co = eval_chunks_mode(chunks_L, mf.float(), rw_f, "soft", Tv, mc if mc > 0.0 else None, sc).to(engine.dtype)
                elif op_L.get("is_zero", False):
                    co = torch.zeros_like(mf)
                else:
                    px = router_probs_any(mf.float(), rw_f, Tv)
                    co = eval_subcur_op(mf.float(), px, op_L).to(engine.dtype)
                state_list[idx_b] = (hm + ((co + sh_o).view(nb, T, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)).cpu()
                del hx, a_in, ha, ai, ao, m_in, hm, mi, mf, sh_o, co
        del chunks_L

        if L in CHECKPOINTS:
            Ho_all = torch.cat(h_ora, dim=0).view(B, T, HC, D)
            Hc_all = torch.cat(h_cor, dim=0).view(B, T, HC, D)
            mask_v = am_d.cpu() > 0
            w_tok = torch.ones((B, T), dtype=torch.float32)
            w_tok[:, 0] = 2.0
            if 0 <= dec_pos < T:
                w_tok[:, dec_pos] = 2.5
            Hc_f, Ho_f = Hc_all[mask_v].to(dev).float(), Ho_all[mask_v].to(dev).float()
            al = fit_identity_anchored_procrustes(Hc_f, Ho_f, lam_rel=lam_rel, weights=w_tok[mask_v].to(dev), use_scale=use_scale)
            al["ang_4lane"] = fit_geodesic_mean_rotation_4lane(Hc_f, Ho_f, per_lane=True)["ang_deg"]
            align_map[L] = al
            for idx_b in range(len(h_cor)):
                h_cor[idx_b] = apply_highway_align(h_cor[idx_b].to(dev), al, HC, D).cpu()
            del Ho_all, Hc_all, Hc_f, Ho_f
    del h_ora, h_cor
    return align_map


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        from core_operators import StreamSeparatedPLEAbsorber
        torch.manual_seed(0)
        B, T, HC, D = 2, 6, 4, 32
        ple = StreamSeparatedPLEAbsorber(torch.randn(8, D), torch.randn(8, D), torch.randn(4, D), torch.randn(4, D), torch.randn(HC, D, 3 * 8 + 8 + 3 * 4))
        W_emb = torch.randn(50, D)
        ids = torch.randint(0, 50, (B, T))
        E_c = F.embedding(ids, W_emb)
        h_pre = torch.randn(B, T, HC * D)
        y_id = ple(ids, h_pre, W_emb)
        y_cont = apply_ple_continuous(ple, E_c, h_pre)
        err = float((y_id - y_cont).abs().max().item())
        assert err < 1e-5, f"Continuous PLE mismatch: {err}"
        # Check exact honest budget: `7,872` neurons × 25L (`2.900B`) + `7` rigid `Q_L` (`0.029B`) = `2.929B < 2.94B`!
        ops_m = [{"is_zero": False, "keep_e": torch.empty(7872), "A_mix_256": torch.empty(256, 256)} for _ in range(25)] + [make_true_zero_op(2048)] * 15
        eb = round(est_params_B_65b(ops_m) + 7 * 2048 * 2048 / 1e9, 3)
        assert eb < 2.94
        print(f"[zt_iter70b SMOKE PASS] Continuous L1 PLE matches exact discrete PLE to {err:.2e} (0 vocab IDs!) | Total budget with 7 rigid Q_L = {eb:.3f}B < 2.94B!")
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    W_emb = engine.embed_tokens.weight.data
    sys_ids = tok.encode("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n", add_special_tokens=False)
    mid_ids = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    pv, mv = W_emb[torch.tensor(sys_ids, device=dev)], W_emb[torch.tensor(mid_ids, device=dev)]

    # TWO INDEPENDENT 0-word-salad continuous `W_emb` flows (1 for building `G4`, 1 fresh out-of-sample for computing `Q_L`!):
    E_build, dec_build = build_top_svd_continuous_wemb_flow(W_emb, n_seqs=128, seq_len=24, top_r=256, ar_rho=0.65, seed=7010, prefix_vecs=pv, mid_vecs=mv, row_slice=16384)
    E_align, dec_align = build_top_svd_continuous_wemb_flow(W_emb, n_seqs=96, seq_len=24, top_r=128, ar_rho=0.75, seed=7099, prefix_vecs=pv, mid_vecs=mv, row_slice=8192)
    print(f"  [0-Word-Salad Continuous Flows + EXACT L1 PLE] E_build={tuple(E_build.shape)} | E_align(OOS)={tuple(E_align.shape)}", flush=True)

    _gobj = torch.load(str(GSYS_44A_CACHE), map_location="cpu", weights_only=False)
    G_sys_40: List[torch.Tensor] = _gobj["G_sys"] if isinstance(_gobj, dict) else _gobj
    W_g_25 = [build_gsys_sqrt(G_sys_40[L], beta=0.85, power=0.25, dev=dev).cpu() for L in range(25)]

    # Intrinsic median scales `sc_50_65` WITH exact continuous Layer-1 PLE active!
    m_t8 = capture_cont_flow_with_ple(engine, E_build[:64], [-1.0] * R, [0.0] * R, [1.0] * R, max_L=25, bs=32)
    T_50_65 = [0.50 if L < 6 else 0.65 for L in range(R)]
    mc_25 = [1.28 if L < 25 else 0.0 for L in range(R)]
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

    # =========================================================================
    # STEP 1: BUILD `G4_ContPLE_SubCUR` (`M = 7,872` -> `2.900B`, WITH EXACT L1 PLE!)
    # =========================================================================
    print("\n=== [STEP 1: BUILD 0-WORD-SALAD `G4_ContPLE_SubCUR` (EXACT CONTINUOUS L1 PLE, 2.900B BASE!)] ===", flush=True)
    m_build = capture_cont_flow_with_ple(engine, E_build, T_50_65, mc_25, sc_50_65, max_L=25, bs=32)
    ops_g4_raw: List[Dict[str, Any]] = []
    for L in range(25):
        Tv, mc, sc = T_50_65[L], mc_25[L], sc_50_65[L]
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        Wg_L = W_g_25[L].to(dev)
        b_L = precompute_layer_cone_bundle(chunks_L, m_build[L], dec_build, rw_f, Tv, mc, sc, W_g=Wg_L, n_gram=448)
        b_L["w_r"] = b_L["w_r"].clamp_min(1e-12).pow(0.5)
        op_L = build_cone_mixed_ops_from_bundle(chunks_L, b_L, mc, sc, M_total=7872, K_whole=12, W_g=Wg_L, configs=[("a0", 0.0, 0.015, 0.002, 0.0, 1.0)])["a0"]
        ops_g4_raw.append({k: (v.cpu() if torch.is_tensor(v) else v) for k, v in op_L.items()})
        del chunks_L, Wg_L, b_L, op_L
    del m_build
    zero_15 = [make_true_zero_op(D) for _ in range(15)]
    ops_g4_enc = apply_energy_conservation(ops_g4_raw, 1.00, 2.20) + zero_15
    torch.save({"name": "G4_ContPLE_SubCUR_7872_EnC100", "T_list": T_50_65, "ops_40L": ops_g4_enc}, str(OPS_70B_CACHE))
    ops_g4_gpu = [{k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in op.items()} for op in ops_g4_enc]

    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = [len(s) - 1 for s in p_toks]
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1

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

    # =========================================================================
    # STEP 2: EVAL `G4` BASE + OUT-OF-SAMPLE CONTINUOUS-PLE RIGID `Q_L` (`2.929B < 2.94B`!)
    # =========================================================================
    print("\n=== [STEP 2: `G4_ContPLE` BASE + OUT-OF-SAMPLE RIGID `Q_L` (`<= 2.929B`, 0 VOCAB WORDS!)] ===", flush=True)
    base_ev = eval_40L_69a(engine, ops_g4_gpu, T_50_65, {}, probes, ids_p, am_p, lp_list, h_ref_40=h_ref_40, run_socratic=True, max_new_tokens=96)
    ov0, tr0 = base_ev["probes"]["overall_reasoning"], base_ev["probes"]["trivia_trap"]
    print(f"  [G4_ContPLE_Base (2.900B)] ch={100*ov0['choice_acc']:.1f}% t1={100*ov0['top1_acc']:.1f}% p={ov0['mean_prob']:.3f} m={ov0['mean_margin']:+.2f} | TRIV={100*tr0['top1_acc']:.1f}% | traj={base_ev['traj']}", flush=True)

    # Fit read-only Half-A `Q_L` on `G4` to measure exact `cos(Q_oos - I, Q_HalfA - I)` AND held-out Half-B lift on `G4`:
    E_A = engine.embed_tokens(ids_p[:9])
    amap_A_05 = fit_seq_anchored_with_cont_ple(engine, ops_g4_gpu, T_50_65, mc_25, sc_50_65, E_A, -1, lam_rel=0.50, use_scale=False, ids_cal_opt=ids_p[:9], am_cal_opt=am_p[:9])
    amap_A_50 = fit_seq_anchored_with_cont_ple(engine, ops_g4_gpu, T_50_65, mc_25, sc_50_65, E_A, -1, lam_rel=5.00, use_scale=False, ids_cal_opt=ids_p[:9], am_cal_opt=am_p[:9])
    half_A, half_B = list(range(0, 9)), list(range(9, 18))
    print(f"  [G4 Half-A->Half-B Diag] NoAlign HalfB={eval_split_halfB(engine, ops_g4_gpu, T_50_65, {}, probes, ids_p, am_p, lp_list, h_ref_40, half_B)}", flush=True)
    print(f"  [G4 Half-A->Half-B lam=0.5] HalfB={eval_split_halfB(engine, ops_g4_gpu, T_50_65, amap_A_05, probes, ids_p, am_p, lp_list, h_ref_40, half_B)} | L02/06/18 ang={amap_A_05[2]['ang_4lane']}/{amap_A_05[6]['ang_4lane']}/{amap_A_05[18]['ang_4lane']}", flush=True)
    print(f"  [G4 Half-A->Half-B lam=5.0] HalfB={eval_split_halfB(engine, ops_g4_gpu, T_50_65, amap_A_50, probes, ids_p, am_p, lp_list, h_ref_40, half_B)}", flush=True)

    p2_res: Dict[str, Any] = {"G4_Base": base_ev}
    verified_saved = False
    I_D = torch.eye(D, device=dev)
    for lam in (0.25, 1.00, 5.00):
        amap_oos = fit_seq_anchored_with_cont_ple(engine, ops_g4_gpu, T_50_65, mc_25, sc_50_65, E_align, dec_align, lam_rel=lam, use_scale=False)
        # Measure geometric similarity `cos(Q_oos - I, Q_HalfA - I)` at every checkpoint!
        q_match = {}
        for L in CHECKPOINTS:
            d1 = (amap_oos[L]["Q"].float().to(dev) - I_D).reshape(1, -1)
            d2 = (amap_A_05[L]["Q"].float().to(dev) - I_D).reshape(1, -1)
            q_match[f"L{L:02d}"] = round(float(F.cosine_similarity(d1, d2).item()), 3)
        ev = eval_40L_69a(engine, ops_g4_gpu, T_50_65, amap_oos, probes, ids_p, am_p, lp_list, h_ref_40=h_ref_40, run_socratic=True, max_new_tokens=96)
        ov, tr = ev["probes"]["overall_reasoning"], ev["probes"]["trivia_trap"]
        p2_res[f"G4_OOS_Q_lam{lam:.2f}"] = {"q_match_vs_HalfA": q_match, "ang_L02_L18": [amap_oos[2]["ang_4lane"], amap_oos[18]["ang_4lane"]], "Full_40L": ev}
        print(f"\n  [G4 + OOS ContPLE Q_λ lam={lam:.2f} (2.929B)] ch={100*ov['choice_acc']:.1f}% t1={100*ov['top1_acc']:.1f}% p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} | TRIV={100*tr['top1_acc']:.1f}%", flush=True)
        print(f"    traj: {ev['traj']}", flush=True)
        print(f"    cos(Q_oos-I, Q_HalfA-I): {q_match} | OOS L02/L18 ang: {amap_oos[2]['ang_4lane']} / {amap_oos[18]['ang_4lane']}", flush=True)
        for sk, sv in ev.get("socratic", {}).items():
            print(f"    [{sk}] rep4={sv['rep4']:.3f}: {sv['text'].replace(chr(10), ' / ')[:155]}", flush=True)
        if (not verified_saved) and ov["top1_acc"] >= 0.555 and tr["top1_acc"] <= 0.125:
            amap_cpu = {L: {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in d.items()} for L, d in amap_oos.items()}
            torch.save({"name": f"G4_OOS_Q_lam{lam:.2f}", "est_B": 2.929, "T_list": T_50_65, "ops_40L": ops_g4_enc, "align_map": amap_cpu, "metrics": ev}, str(IMMUTABLE_70B_SNAP))
            verified_saved = True
            print(f"\n  *** [IMMUTABLE VERIFIED CHECKPOINT SAVED!] -> {IMMUTABLE_70B_SNAP} ***", flush=True)

    out = {"phase": "zt_iter70b_continuous_ple_embflow_and_universal_rigid_Q_2p93B", "elapsed_min": round((time.time() - t0) / 60.0, 2), "verified_saved": verified_saved, "p2_res": p2_res}
    _atomic_json_save(out, out_dir / "zt_iter70b_continuous_ple_embflow_and_universal_rigid_Q_2p93B.json")
    print(f"\n[DONE] ZT-Iter 70B complete in {(time.time() - t0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
