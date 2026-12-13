#!/usr/bin/env python3
"""ZT-Final 09b (~40s on A100-40GB):
FAST STRICTLY `0`-TOKEN DIRECTIONAL PRECISION FLOOR (`1-bit / 1.58-bit / 2-bit / 3-bit` + `UnitDir_D`)
+ PURE `0`-TOKEN UNWEIGHTED BACKBONE SVD (`HC 0.995` + `QKVZ 0.997` -> `~1.63B`)!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict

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

from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_final_05_math_ideal_vector_microscope import (  # noqa: E402
    eval_chunks_with_custom_weights,
    make_poly_router_weights,
    project_tangential_radial,
)
from zt_final_08_zero_token_geometry_reset import apply_turning_angle_cap  # noqa: E402
from zt_final_09_zero_token_functional_gram_and_merging_xray import transform_chunks_v9  # noqa: E402
from zt_iter73b_10000x_nonstacking_6hop_and_routed_deg2_oracle_xray import fit_poly_to_capped_silu  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)
    c2 = tuple(fit_poly_to_capped_silu(2))

    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = [len(s) - 1 for s in p_toks]
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1

    rw_orig = [engine.layers[L].mlp.gate.weight.float().to(dev) for L in range(25)]

    @torch.no_grad()
    def eval_0tok(label: str, router_mode: str = "softmax", router_param: float = 0.50, global_scale: float = 2.0, wt_mode: str = "none") -> Dict[str, Any]:
        pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
        hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = lay.attn_hyper_connection(hp)
            ao = lay.linear_attn(a_in, cache=None, attention_mask=conv_p) if lay.layer_type == "linear_attention" else lay.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            m_in, hm, mi = lay.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
            if L >= 25:
                co = torch.zeros_like(mf)
            else:
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                if wt_mode != "none":
                    chunks_L = transform_chunks_v9(chunks_L, wt_mode)
                p_mat = make_poly_router_weights(mf.float(), rw_orig[L], router_mode, router_param)
                co_f = eval_chunks_with_custom_weights(chunks_L, mf.float(), p_mat, float(global_scale), c2)
                del chunks_L
                _, co_f = project_tangential_radial(co_f, mf.float())
                co_f = apply_turning_angle_cap(co_f, mf.float(), 1.0)
                co = co_f.to(engine.dtype)
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        lg = F.linear(engine.final_mixer(hp), engine.lm_head_weight).float()
        sm = score_variant_logits(torch.stack([lg[i, lp_list[i]] for i in range(Bp)], dim=0).cpu(), probes, tok)["summary"]
        ov, tr = sm["overall_reasoning"], sm["trivia_trap"]
        r = {
            "ch": round(100 * ov["choice_acc"], 1),
            "t1": round(100 * ov["top1_acc"], 1),
            "ded_t1": round(100 * sm["deduction"]["top1_acc"], 1),
            "cf_t1": round(100 * sm["counterfactual"]["top1_acc"], 1),
            "cs_t1": round(100 * sm["code_state"]["top1_acc"], 1),
            "p": round(ov["mean_prob"], 3),
            "m": round(ov["mean_margin"], 2),
            "triv": round(100 * tr["top1_acc"], 1),
            "col": round(100 * ov.get("top1_collapse_rate", 0.0), 1),
            "dom": ov.get("dominant_top1", ""),
        }
        print(
            f"  [{label:<38}] ch={r['ch']:4.1f}% t1={r['t1']:4.1f}% (D={r['ded_t1']:3.0f} C={r['cf_t1']:3.0f} Py={r['cs_t1']:3.0f}) "
            f"p={r['p']:.3f} m={r['m']:+5.2f} TRIV={r['triv']:4.1f}% col={r['col']:4.1f}%({r['dom']!r})",
            flush=True,
        )
        return r

    print("\n=== [PART A: `0`-TOKEN PER-NEURON DIRECTIONAL PRECISION FLOOR (`1-bit / 1.58-bit / 2-bit / 3-bit` + `UnitDir_D`)] ===", flush=True)
    pa: Dict[str, Any] = {}
    for nm, wm, rm, rp, gsc in [
        ("Q1_PerNeuron_1bit_Sign", "per_neuron_1bit", "softmax", 0.50, 2.0),
        ("Q2_PerNeuron_1p58bit_Ternary", "per_neuron_ternary_1p58", "softmax", 0.50, 2.0),
        ("Q3_PerNeuron_2bit_Lloyd", "per_neuron_2bit_lloyd", "softmax", 0.50, 2.0),
        ("Q4_PerNeuron_2bit_Lloyd_UnitD", "per_neuron_2bit_lloyd_unitd", "softmax", 0.50, 2.0),
        ("Q5_Group64_2bit_Lloyd", "group64_2bit_lloyd", "softmax", 0.50, 2.0),
        ("Q6_PerNeuron_3bit_Lloyd_UnitD", "per_neuron_3bit_lloyd_unitd", "softmax", 0.50, 2.0),
        ("Q7_Group64_2bit_Deg2Pos_0Soft", "group64_2bit_lloyd", "deg2_pos", 1.0, 3.0),
        ("Q8_PerNeuron_3bit_Deg2Pos_0Soft", "per_neuron_3bit_lloyd_unitd", "deg2_pos", 1.0, 3.0),
    ]:
        pa[nm] = eval_0tok(nm, router_mode=rm, router_param=rp, global_scale=gsc, wt_mode=wm)

    print("\n=== [PART B: LITERAL `0`-TOKEN UNWEIGHTED BACKBONE SVD (`HC 0.995` + `QKVZ 0.997`)] ===", flush=True)
    saved_params = 0
    with torch.no_grad():
        for L in range(R):
            lay = engine.layers[L]
            targets = [
                (lay.attn_hyper_connection.input_mix_weight_down, 0.995),
                (lay.attn_hyper_connection.input_mix_weight_up, 0.995),
                (lay.mlp_hyper_connection.input_mix_weight_down, 0.995),
                (lay.mlp_hyper_connection.input_mix_weight_up, 0.995),
            ]
            if lay.layer_type == "linear_attention":
                targets.append((lay.linear_attn.in_proj_qkv, 0.997))
                targets.append((lay.linear_attn.in_proj_z, 0.997))
            else:
                targets.append((lay.self_attn.q_proj, 0.997))
            for mod, ethr in targets:
                W = mod.weight.data.float()
                m_o, m_i = int(W.shape[0]), int(W.shape[1])
                U_s, S_s, Vh_s = torch.linalg.svd(W, full_matrices=False)
                ev = S_s.double() ** 2
                rk = int(((ev / ev.sum().clamp_min(1e-18)).cumsum(0) < ethr).sum().item()) + 1
                if rk * (m_o + m_i) < m_o * m_i:
                    saved_params += m_o * m_i - rk * (m_o + m_i)
                    mod.weight.data.copy_(((U_s[:, :rk] * S_s[:rk].unsqueeze(0)) @ Vh_s[:rk, :]).to(mod.weight.dtype))
    new_bb_B = round(2.064 - saved_params / 1e9, 3)
    print(f"  [0-Token Unweighted BB SVD] saved=-{saved_params/1e9:.3f}B -> honest base_B={new_bb_B:.3f}B!", flush=True)
    pb: Dict[str, Any] = {}
    pb["BB0Tok_Soft_Tang_AngleCap"] = eval_0tok(f"0TokBB_{new_bb_B:.3f}B_Soft_Tang_Cap", router_mode="softmax", router_param=0.50, global_scale=2.0)
    pb["BB0Tok_Deg2Pos_Tang_AngleCap"] = eval_0tok(f"0TokBB_{new_bb_B:.3f}B_Deg2Pos_Tang_Cap", router_mode="deg2_pos", router_param=1.0, global_scale=3.0)
    pb["BB0Tok_Group64_2bit"] = eval_0tok(f"0TokBB_{new_bb_B:.3f}B_Group64_2bit", router_mode="softmax", router_param=0.50, global_scale=2.0, wt_mode="group64_2bit_lloyd")

    out = {"phase": "zt_final_09b_zero_token_precision_and_bb", "elapsed_min": round((time.time() - t0) / 60.0, 2), "unweighted_0tok_bb_B": new_bb_B, "pa_precision": pa, "pb_backbone": pb}
    _atomic_json_save(out, out_dir / "zt_final_09b_zero_token_precision_and_bb.json")
    print(f"\n[DONE] ZT-Final 09b complete in {(time.time()-t0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
