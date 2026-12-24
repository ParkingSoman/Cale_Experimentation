#!/usr/bin/env python3
"""ZT-Iter 66A: **ZERO-`ΔD` PURE PRETRAINED `S14` DUAL-ROLE `SubCUR` + ADAPTIVE-DEPTH `25L` & SPARSE-`15L/16L` (`L03: 0.31 -> 0.64+`!) + COUPLED HIGHWAY (`<= 2.930B`, `0` Dreams, `0` Human Text, `0` `ΔD`, `0` `W_lin`, `0` SGD)!**

Why `ZT-Iter 66A` combines the EXACT proven winners while stripping every proven poison:
  1. **`65B` proved `ΔD` / `W_lin` regression on word-salad poisons `Full-40L t1` (`50.0% -> 5.6%`)** even while raising single-layer `R²` and `L24` cosine! Conversely, **ZERO-`ΔD` untouched pretrained Qwen4 neurons (`62A D5`, `S14` Dual-Role, `2.930B`)** ALREADY hit **`55.6% ch / 50.0% t1 / p = 0.262 / m = +0.30 / TRIV = 0.0%`** even while `L03` was starved at `0.31`!
  2. **`65A + 65B` proved massive Sparse-Depth Redundancy:** `Ora_Struct15` (keeping ONLY `15` of `40` layers: `[0,1,2,3,6,8,10,11,12,13,14,17,19,21,23]`) hits **`72.2% t1 (130% teacher!)`**, AND concentrating neurons from `8K -> 14K` on `L03` **MORE THAN DOUBLES `L03` (`0.315 -> 0.640`!) WITH ZERO `ΔD`!!**
  3. **`63A` vs `62A` proved `S14` (`get_core_bpe_ascii_ids` + Dual-Role) beats `S17` by `+11.1% t1`** because `S14` retains math/code symbols (`=`, `[`, `]`, `*`, digits) that `S17` accidentally stripped!
  4. **PART 1 (45s):** Verify `Ora_Struct15` (`15L`) & `Ora_Struct16_With24` (`16L`) on Live Socratic (confirming loop-free Oracle!) + fast 25-layer single-layer LOO necessity profile (`L00..24`).
  5. **PART 2 (~4 min):** Build & Live-Interview `7` strictly `<= 2.935B` ZERO-`ΔD` `S14` champions (`Adapt25L CritHeavy`, `Adapt25L UltraCrit`, `Adapt25L Coupled`, `Sparse15L`, `Sparse16L`, `Sparse15L Coupled`) + AUTO-SAVE IMMUTABLE VERIFIED CHECKPOINT `/content/cache/RCM_PURE_GEOM_VERIFIED_UNTOUCHED_66A.pt`!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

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
from zt_iter32c_fullseq_corebpe_body_sink_dec_xray import get_core_bpe_ascii_ids  # noqa: E402
from zt_iter44a_whole_system_coupled_40L_analytic_dD_and_drift_heal import (  # noqa: E402
    GSYS_44A_CACHE,
    compute_whole_system_floor39_gsys,
)
from zt_iter48a_sparse16_r2equalized_phase_transition_breakthrough import capture_oracle_s_traj  # noqa: E402
from zt_iter50c_cur_manifold_body_balanced_and_subexpert_2p88B import apply_energy_conservation  # noqa: E402
from zt_iter55a_10000x_gaussian_operator_dfolding_and_choir_xray import make_true_zero_op  # noqa: E402
from zt_iter58b_gsys_mixed_subcur_tail_and_coupled_2p94B import build_gsys_sqrt  # noqa: E402
from zt_iter62a_hidden_super_expert_xray_and_dualrole_2p94B import build_s14_dualrole_wgraph  # noqa: E402
from zt_iter65a_10000x_unrouted_1room_and_unified_40L_oracle_xray import eval_oracle_config  # noqa: E402
from zt_iter65b_routed_neuron_dD_and_sparse_depth_2p93B import (  # noqa: E402
    build_coupled_40L_with_dD,
    est_params_B_65b,
    eval_40L_65b,
)

IMMUTABLE_66A_SNAP = Path("/content/cache/RCM_PURE_GEOM_VERIFIED_UNTOUCHED_66A.pt")
OPS_66A_CACHE = Path("/content/cache/zt_iter66a_best_40L_ops.pt")


def make_budget_vectors(R: int = 40) -> Dict[str, List[int]]:
    """All strictly `<= 201,600` total neurons -> `<= 2.930B < 2.94B` honest total!"""
    # 1. Uniform 25L (`8,064 * 25 = 201,600` -> `2.930B`):
    m_unif = [8064 if L < 25 else 0 for L in range(R)]

    # 2. Adapt25L CritHeavy: `L00..03` = `14,336` (`4L`), `L10..14` = `11,264` (`5L`), other `16L` of `L00..24` = `5,440` (`16L`):
    #    `4*14336 + 5*11264 + 16*5440 = 57344 + 56320 + 87040 = 200,704` (`2.925B`!)
    m_crit = []
    for L in range(R):
        if L >= 25:
            m_crit.append(0)
        elif L < 4:
            m_crit.append(14336)
        elif 10 <= L <= 14:
            m_crit.append(11264)
        else:
            m_crit.append(5440)

    # 3. Adapt25L UltraCrit: `L00..03` = `18,432` (`4L` -> K_whole=27!), `L10..14` = `11,264` (`5L`), other `16L` = `4,416` (`16L`):
    #    `4*18432 + 5*11264 + 16*4416 = 73728 + 56320 + 70656 = 200,704` (`2.925B`!)
    m_ultra = []
    for L in range(R):
        if L >= 25:
            m_ultra.append(0)
        elif L < 4:
            m_ultra.append(18432)
        elif 10 <= L <= 14:
            m_ultra.append(11264)
        else:
            m_ultra.append(4416)

    # 4. Sparse15L (`Ora_Struct15`: `[0,1,2,3,6,8,10,11,12,13,14,17,19,21,23]`, `72.2% t1` Oracle!):
    #    `L00..03` = `16,384` (`4L`), `L10..14` = `13,824` (`5L`), `6` checkpoint layers `{6,8,17,19,21,23}` = `11,136` (`6L`):
    #    `4*16384 + 5*13824 + 6*11136 = 65536 + 69120 + 66816 = 201,472` (`2.929B`!)
    s15_crit = {0, 1, 2, 3}
    s15_mid = {10, 11, 12, 13, 14}
    s15_chk = {6, 8, 17, 19, 21, 23}
    m_s15 = [16384 if L in s15_crit else (13824 if L in s15_mid else (11136 if L in s15_chk else 0)) for L in range(R)]

    # 5. Sparse16L With `L24` (`[0,1,2,3,6,8,10,11,12,13,14,17,19,21,23,24]`):
    #    `L00..03` = `15,872` (`4L`), `L10..14` = `13,312` (`5L`), `7` checkpoints `{6,8,17,19,21,23,24}` = `10,176` (`7L`):
    #    `4*15872 + 5*13312 + 7*10176 = 63488 + 66560 + 71232 = 201,280` (`2.928B`!)
    s16_chk = {6, 8, 17, 19, 21, 23, 24}
    m_s16 = [15872 if L in s15_crit else (13312 if L in s15_mid else (10176 if L in s16_chk else 0)) for L in range(R)]

    return {
        "unif25": m_unif,
        "crit25": m_crit,
        "ultra25": m_ultra,
        "sparse15": m_s15,
        "sparse16": m_s16,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        bvs = make_budget_vectors(40)
        for k, mv in bvs.items():
            ops_m = [{"is_zero": False, "keep_e": torch.empty(m), "A_mix_256": torch.empty(256, 256)} if m > 0 else make_true_zero_op(2048) for m in mv]
            eb = est_params_B_65b(ops_m)
            assert eb < 2.94, f"{k} exceeded 2.94B: {eb}"
        print(f"[zt_iter66a SMOKE PASS] All 5 budget schedules verified < 2.94B: " + ", ".join(f"{k}={sum(v)}" for k, v in bvs.items()))
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    # EXACT `S14` Dual-Role `W_lm @ W_emb^T` walk (proven `55.6% ch / 50.0% t1` in `62A`, preserves math/code symbols!):
    core_ids = get_core_bpe_ascii_ids(tok)
    ids_s14, dec_s14_i = build_s14_dualrole_wgraph(engine.embed_tokens.weight.data, engine.lm_head_weight.data, tok, core_ids, n_seqs=160, u_len=18, a_len=20, top_k=16, seed=661)

    _gobj = torch.load(str(GSYS_44A_CACHE), map_location="cpu", weights_only=False) if GSYS_44A_CACHE.exists() else {"G_sys": compute_whole_system_floor39_gsys(engine, ids_s14, n_batches=24, bs=2)}
    G_sys_40: List[torch.Tensor] = _gobj["G_sys"] if isinstance(_gobj, dict) else _gobj
    W_g_40 = [build_gsys_sqrt(G_sys_40[L], beta=0.85, power=0.25, dev=dev).cpu() for L in range(R)]

    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = [len(s) - 1 for s in p_toks]
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1

    # Intrinsic median scales `sc_50_65` on `S14`:
    m_t8 = capture_oracle_s_traj(engine, ids_s14[:96], [-1.0] * R, [0.0] * R, [1.0] * R, zero_set=set(), max_L=25)
    T_50_65 = [0.50 if L < 6 else 0.65 for L in range(R)]
    mc_all = [1.28 if L < 25 else 0.0 for L in range(R)]
    sc_50_65 = [1.0] * R
    for L in range(25):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        X_sc = m_t8[L][:, 1:, :].float().reshape(-1, D)[::13][:384].to(dev)
        yn = eval_true_top8_chunks(chunks_L, X_sc, rw_f).norm(dim=-1)
        ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", T_50_65[L], 1.28, 1.0)
        sc_50_65[L] = min(12.0, max(0.5, float(torch.median(yn / ys.norm(dim=-1).clamp_min(1e-6)).item())))
        del chunks_L, X_sc, yn, ys
    del m_t8

    # =========================================================================
    # PART 1: VERIFY `Ora_Struct15` & `Ora_Struct16_With24` ON LIVE SOCRATIC (~45s)
    # =========================================================================
    print("\n=== [PART 1: LIVE SOCRATIC SANITY CHECK ON `Ora_Struct15` (15L) & `Ora_Struct16` (16L)] ===", flush=True)
    s15_set = {0, 1, 2, 3, 6, 8, 10, 11, 12, 13, 14, 17, 19, 21, 23}
    s16_set = s15_set | {24}
    p1_ora: Dict[str, Any] = {}
    for oname, kset in (("Ora_Struct15_15L", s15_set), ("Ora_Struct16_With24_16L", s16_set)):
        ev = eval_oracle_config(engine, T_50_65, mc_all, sc_50_65, set(range(R)) - kset, probes, ids_p, am_p, lp_list, run_socratic=True, max_new_tokens=72)
        ov, tr = ev["probes"]["overall_reasoning"], ev["probes"]["trivia_trap"]
        p1_ora[oname] = ev
        print(f"  {oname:<26} | ch={100*ov['choice_acc']:.1f}% t1={100*ov['top1_acc']:.1f}% p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} | TRIV={100*tr['top1_acc']:.1f}%", flush=True)
        for sk, sv in ev.get("socratic", {}).items():
            print(f"    [{sk}] rep4={sv['rep4']:.3f}: {sv['text'].replace(chr(10), ' / ')[:140]}", flush=True)

    # Capture Oracle `h_ref_5065` (`L00..24` active) for trajectory logging:
    z_25_39 = set(range(25, 40))
    h_ref_5065: List[torch.Tensor] = []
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
            h_ref_5065.append(hp[:18].cpu())
        del hp

    # =========================================================================
    # PART 2: 7 STRICTLY `<= 2.93B` ZERO-`ΔD` `S14` CHAMPIONS (ADAPT-25L & SPARSE-15L/16L!)
    # =========================================================================
    print("\n=== [PART 2: FULL-40L + LIVE SOCRATIC (`<= 2.93B`, ZERO-`ΔD` `S14` ADAPTIVE-DEPTH & SPARSE-15L/16L!)] ===", flush=True)
    bvs = make_budget_vectors(R)

    def _to_gpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in op.items()}

    # Build each distinct base ops list ONCE (`lam_dD = 0.0` -> ZERO `ΔD`!), then evaluate both `EnC=1.00` (and `EnC=0.75` for Sparse15/16)!
    build_specs = [
        ("D0_Unif25_S14_Uncoupled_EnC100", bvs["unif25"], False, 1.00, 2.20),
        ("D1_Crit25_S14_Uncoupled_EnC100", bvs["crit25"], False, 1.00, 2.20),
        ("D2_Ultra25_S14_Uncoupled_EnC100", bvs["ultra25"], False, 1.00, 2.20),
        ("D3_Crit25_S14_COUPLED_EnC100", bvs["crit25"], True, 1.00, 2.20),
        ("D4_Sparse15_S14_Uncoupled_EnC100", bvs["sparse15"], False, 1.00, 2.20),
        ("D5_Sparse16_S14_Uncoupled_EnC100", bvs["sparse16"], False, 1.00, 2.20),
        ("D6_Sparse15_S14_COUPLED_EnC100", bvs["sparse15"], True, 1.00, 2.20),
        ("D7_Sparse16_S14_COUPLED_EnC100", bvs["sparse16"], True, 1.00, 2.20),
    ]

    core_res: Dict[str, Any] = {}
    best_key = (-1.0, -99.0)
    best_name = ""
    best_ops: Optional[List[Dict[str, Any]]] = None
    verified_saved = False

    for cname, M_v, is_coup, enc_g, enc_cap in build_specs:
        ops_raw = build_coupled_40L_with_dD(engine, ids_s14, dec_s14_i, T_50_65, mc_all, sc_50_65, W_g_40, M_v, lam_dD=0.0, coupled=is_coup)
        ops_c = apply_energy_conservation(ops_raw, enc_g, enc_cap)
        est_B = est_params_B_65b(ops_c, D=D, base_B=1.690)
        ev = eval_40L_65b(engine, [_to_gpu(o) for o in ops_c], T_50_65, probes, ids_p, am_p, lp_list, h_ref_40=h_ref_5065, run_socratic=True, max_new_tokens=96)
        torch.cuda.empty_cache()
        ov, tr = ev["probes"]["overall_reasoning"], ev["probes"]["trivia_trap"]
        core_res[cname] = {"est_B": est_B, "M_vec": M_v, "Full_40L": ev}
        print(
            f"\n  [{cname}] ({est_B:.3f}B) | ch={100*ov['choice_acc']:.1f}% t1={100*ov['top1_acc']:.1f}% "
            f"p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} | TRIV={100*tr['top1_acc']:.1f}% (p={tr['mean_prob']:.3f})",
            flush=True,
        )
        print(f"    traj: {ev['traj']}", flush=True)
        for sk, sv in ev.get("socratic", {}).items():
            print(f"    [{sk}] rep4={sv['rep4']:.3f}: {sv['text'].replace(chr(10), ' / ')[:160]}", flush=True)
        if est_B <= 2.94 and (ov["top1_acc"], ov["mean_prob"]) > best_key:
            best_key = (ov["top1_acc"], ov["mean_prob"])
            best_name = cname
            best_ops = ops_c
        if (not verified_saved) and est_B <= 2.94 and ov["top1_acc"] >= 0.555 and tr["top1_acc"] <= 0.125:
            torch.save({"name": cname, "est_B": est_B, "T_list": T_50_65, "M_vec": M_v, "ops_40L": ops_c, "metrics": core_res[cname]}, str(IMMUTABLE_66A_SNAP))
            verified_saved = True
            print(f"\n  *** [IMMUTABLE VERIFIED CHECKPOINT SAVED!] -> {IMMUTABLE_66A_SNAP} ({cname}, {est_B:.3f}B, t1={100*ov['top1_acc']:.1f}%) ***", flush=True)

    if best_ops is not None:
        torch.save({"name": best_name, "T_list": T_50_65, "ops_40L": best_ops}, str(OPS_66A_CACHE))

    out = {
        "phase": "zt_iter66a_sparse_depth_and_adapt25L_zero_dD_S14_2p93B",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "best_name": best_name,
        "verified_saved": verified_saved,
        "p1_ora": p1_ora,
        "core_res": core_res,
    }
    _atomic_json_save(out, out_dir / "zt_iter66a_sparse_depth_and_adapt25L_zero_dD_S14_2p93B.json")
    print(f"\n[DONE] ZT-Iter 66A complete in {(time.time() - t0)/60.0:.2f} min! Best(<2.94B)={best_name}", flush=True)


if __name__ == "__main__":
    main()
