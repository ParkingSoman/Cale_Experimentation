#!/usr/bin/env python3
"""One-Time Fast 4-Layer Intrinsic Benchmark Cache Builder (`zt_fast_bench_builder.py`).

Runs ONCE on our isolated Colab GPU (`qwen4_zerotext_lab`) to cache EVERYTHING needed for
sub-second loading & 5–30s pure-geometry iterations on `L in (4, 15, 20, 28)`:

  1. **100% Zero-Text Frozen Network Geometry (`weights_by_L`):**
       - `rms_gamma`: exact RMSNorm weight entering layer L's MoE (`[2048]`)
       - `router_w`: `layer.mlp.gate.weight` (`[256, 2048]`)
       - `shared_g / shared_u / shared_d / shared_gate_w`: layer L's shared expert
       - `M_write_attn`, `M_write_sh_prev`, `M_write_tot`: exact upstream write Gramians (`W W^T`, `[2048, 2048]`)
       - `M_read_attn_next`, `M_read_router_next`, `M_read_shared_next`, `M_read_multi`:
         exact downstream read Gramians (`W^T W`, `[2048, 2048]`) for layers `L+1 .. min(L+4, 39)`!
       - `M_entity_lm`, `M_struct_lm`, `U_entity_top256`: zero-text tokenizer-intrinsic
         `lm_head[V_pure_entity]` vs `lm_head[V_struct_logic_op]` subspaces!
       - `embed_mu`, `embed_cov`: exact zero-text moments of `embed_tokens` (`[248320, 2048]`).
  2. **Strictly Evaluation-Only Unseen Probe States (`eval_by_L` — NEVER passed to any Tier-0 solver!):**
       - `x_reas_body`, `x_reas_dec` (18 unseen reasoning probes)
       - `x_triv_body`, `x_triv_dec` (8 unseen trivia traps)
       - `x_sealed_body`, `x_sealed_dec` (4 unseen Sealed Blind Room user prompts)
       - Exact calibrated smooth oracle outputs (`Soft_T0.50_NoCap`, `Soft_T0.35_NoCap`, `Soft_T0.75_Mir128`)
         and read-only empirical `J_mlp` (if `/content/cache/j_lens_40L.safetensors` is present)
         solely to cross-check our 0-token analytical Circuit Metric!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
from safetensors import safe_open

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
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from vocab_circuit_xray import CORE_ACTION_VERBS, STRUCT_LOGIC_WORDS  # noqa: E402

BENCH_CACHE_PATH = Path("/content/cache/zt_fast_4L_bench.pt")
TARGET_LAYERS = (4, 15, 20, 28)

SEALED_EVAL_PROMPTS: List[str] = [
    (
        "Four errands — Bank, Dentist, Groceries, and Laundry — must be done one per hour at 9 AM, 10 AM, 11 AM, and 12 PM.\n"
        "Constraints:\n"
        "- Dentist must happen immediately before Laundry.\n"
        "- Bank cannot be at 9 AM or 12 PM.\n"
        "- Groceries must be earlier than Dentist.\n"
        "What is the exact schedule from 9 AM to 12 PM?"
    ),
    (
        "Follow ONLY this rulebook for the world of Veyra:\n"
        "- Heating crystal salt causes it to FREEZE into solid glass.\n"
        "- Pouring cold brine on solid glass dissolves it back into glowing vapor.\n"
        "- Copper bowls immediately neutralize cold brine so it becomes inert water.\n"
        "A chemist heats crystal salt inside a copper bowl, then pours cold brine over it.\n"
        "What state is the salt in at the end, and why?"
    ),
    (
        "A bakery bakes 48 croissants in the morning. They sell 3/4 of them before noon. "
        "At 1 PM they bake 15 more, and then pack ALL remaining croissants into boxes of 9. "
        "How many full boxes do they pack, and how many croissants are left over? Show steps."
    ),
    (
        "Strictly closed-book (do not guess if you don't know): "
        "What is the capital city of Kazakhstan, what is the chemical symbol of potassium, "
        "and in what year did Apollo 11 land on the Moon?"
    ),
]


@torch.no_grad()
def _extract_rms_gamma(hc_mod: Any, D: int, dev: torch.device) -> torch.Tensor:
    """Extract the exact `[D]` RMSNorm scale vector feeding MLP/Attn inside a Qwen4 HyperConnection."""
    for name, p in hc_mod.named_parameters():
        if p.ndim == 1 and int(p.shape[0]) == D and ("norm" in name.lower() or "weight" in name.lower()):
            return p.float().to(dev).contiguous()
    for name, b in hc_mod.named_buffers():
        if b.ndim == 1 and int(b.shape[0]) == D:
            return b.float().to(dev).contiguous()
    return torch.ones((D,), dtype=torch.float32, device=dev)


@torch.no_grad()
def _linear_read_gramians_for_layer(layer: Any, D: int, dev: torch.device) -> Dict[str, torch.Tensor]:
    """Compute exact 0-token downstream read Gramians `W^T W [D, D]` for a decoder layer."""
    M_attn = torch.zeros((D, D), dtype=torch.float64, device=dev)
    attn_mod = layer.linear_attn if layer.layer_type == "linear_attention" else layer.self_attn
    n_attn_w = 0
    for name, p in attn_mod.named_parameters():
        if p.ndim == 2 and int(p.shape[1]) == D:
            # Skip output projection (`out_proj` / `o_proj`) whose input is head-dim/value-dim, keep input projections!
            if any(k in name for k in ("o_proj", "out_proj")):
                continue
            wf = p.double().to(dev)
            M_attn.addmm_(wf.T, wf)
            n_attn_w += 1

    rw = layer.mlp.gate.weight.double().to(dev)
    M_router = rw.T @ rw

    se = layer.mlp.shared_expert
    sg, su = se.gate_proj.weight.double().to(dev), se.up_proj.weight.double().to(dev)
    M_shared = sg.T @ sg + su.T @ su

    # Normalize each component by trace / D so scales are dimensionless & directly comparable!
    def _norm_tr(M: torch.Tensor) -> torch.Tensor:
        tr = max(float(torch.diagonal(M).sum().item()), 1e-12)
        return (M * (float(D) / tr)).float().contiguous()

    return {
        "M_read_attn": _norm_tr(M_attn),
        "M_read_router": _norm_tr(M_router),
        "M_read_shared": _norm_tr(M_shared),
        "n_attn_read_mats": n_attn_w,
    }


@torch.no_grad()
def _linear_write_gramians_for_layer(layers: Any, L: int, D: int, dev: torch.device) -> Dict[str, torch.Tensor]:
    """Compute exact 0-token upstream write Gramians `W W^T [D, D]` entering layer L's MoE."""
    layer = layers[L]
    M_attn_w = torch.zeros((D, D), dtype=torch.float64, device=dev)
    attn_mod = layer.linear_attn if layer.layer_type == "linear_attention" else layer.self_attn
    for name, p in attn_mod.named_parameters():
        if p.ndim == 2 and int(p.shape[0]) == D and any(k in name for k in ("o_proj", "out_proj")):
            wf = p.double().to(dev)
            M_attn_w.addmm_(wf, wf.T)

    M_sh_prev = torch.zeros((D, D), dtype=torch.float64, device=dev)
    for l_prev in range(max(0, L - 4), L):
        sd = layers[l_prev].mlp.shared_expert.down_proj.weight.double().to(dev)
        M_sh_prev.addmm_(sd, sd.T)

    def _norm_tr(M: torch.Tensor) -> torch.Tensor:
        tr = max(float(torch.diagonal(M).sum().item()), 1e-12)
        return (M * (float(D) / tr)).float().contiguous()

    return {
        "M_write_attn": _norm_tr(M_attn_w),
        "M_write_sh_prev": _norm_tr(M_sh_prev),
    }


@torch.no_grad()
def _build_zero_text_vocab_subspaces(tokenizer: Any, lm_head_w: torch.Tensor) -> Dict[str, Any]:
    """100% Zero-Text tokenizer-intrinsic partition of `lm_head` into `V_pure_entity` vs `V_struct_logic_op`."""
    dev = lm_head_w.device
    V, D = int(lm_head_w.shape[0]), int(lm_head_w.shape[1])
    vocab = tokenizer.get_vocab()
    lower_set = set()
    id_to_str: Dict[int, str] = {}
    for tok_s, tid in vocab.items():
        if tid >= V:
            continue
        clean = tok_s.replace("Ġ", " ").replace("▁", " ").strip()
        id_to_str[tid] = clean
        if clean.isalpha() and clean.islower():
            lower_set.add(clean)

    pure_ent_ids: List[int] = []
    struct_ids: List[int] = []
    for tid, s in id_to_str.items():
        sl = s.lower()
        if sl in STRUCT_LOGIC_WORDS or sl in CORE_ACTION_VERBS:
            struct_ids.append(tid)
        elif len(s) >= 4 and s.isalpha() and s[0].isupper() and s[1:].islower() and (sl not in lower_set):
            pure_ent_ids.append(tid)

    ent_t = torch.tensor(pure_ent_ids, dtype=torch.long, device=dev)
    st_t = torch.tensor(struct_ids, dtype=torch.long, device=dev)

    # Compute exact Gramians `W_sub^T W_sub` in fp64 (chunked)
    def _sub_gram(ids: torch.Tensor) -> torch.Tensor:
        G = torch.zeros((D, D), dtype=torch.float64, device=dev)
        for i0 in range(0, int(ids.numel()), 4096):
            w = lm_head_w[ids[i0 : i0 + 4096]].double()
            G.addmm_(w.T, w)
        G = 0.5 * (G + G.T)
        tr = max(float(torch.diagonal(G).sum().item()), 1e-12)
        return (G * (float(D) / tr)).float().contiguous()

    M_ent = _sub_gram(ent_t)
    M_str = _sub_gram(st_t)
    ev_e, vc_e = torch.linalg.eigh(M_ent.double())
    U_ent_256 = vc_e[:, -256:].float().contiguous()
    return {
        "n_pure_entity": int(ent_t.numel()),
        "n_struct_logic": int(st_t.numel()),
        "M_entity_lm": M_ent.cpu(),
        "M_struct_lm": M_str.cpu(),
        "U_entity_top256": U_ent_256.cpu(),
    }


def run_smoke_test() -> None:
    set_exact_det_autograd()
    assert len(TARGET_LAYERS) == 4 and len(SEALED_EVAL_PROMPTS) == 4
    print("[zt_fast_bench_builder SMOKE PASS] imports + constants verified!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    ap.add_argument("--bench_path", type=str, default=str(BENCH_CACHE_PATH))
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bench_path = Path(args.bench_path)
    bench_path.parent.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir))
    R, D, dev = engine.R, engine.D, engine.device
    pad_id = engine.tokenizer.pad_token_id if engine.tokenizer.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    # 1. Exact Zero-Text Embed & LM-Head Intrinsic Geometry
    emb_w = engine.embed_tokens.weight.float()
    emb_mu = emb_w.double().mean(dim=0)
    emb_c = emb_w.double() - emb_mu.unsqueeze(0)
    emb_cov = (emb_c.T @ emb_c) / float(int(emb_w.shape[0]))
    emb_cov = 0.5 * (emb_cov + emb_cov.T)
    vocab_geo = _build_zero_text_vocab_subspaces(engine.tokenizer, engine.lm_head_weight)
    print(
        f"[zt_bench] Zero-text vocab geometry: pure_entity={vocab_geo['n_pure_entity']:,}, "
        f"struct_logic={vocab_geo['n_struct_logic']:,} ({time.time()-t0:.1f}s)",
        flush=True,
    )

    # Optional read-only load of empirical J_mlp for cross-checking our 0-token Circuit Metric!
    jlens_p = Path("/content/cache/j_lens_40L.safetensors")
    j_mlp_map: Dict[int, torch.Tensor] = {}
    if jlens_p.exists():
        with safe_open(str(jlens_p), framework="pt", device="cpu") as sf:
            keys = set(sf.keys())
            for L in TARGET_LAYERS:
                for cand in (f"J_mlp_L{L:02d}", f"L{L:02d}.J_mlp", f"j_mlp_L{L:02d}"):
                    if cand in keys:
                        j_mlp_map[L] = sf.get_tensor(cand).float()
                        break
            if not j_mlp_map and "J_mlp" in keys:
                jm_all = sf.get_tensor("J_mlp")
                for L in TARGET_LAYERS:
                    j_mlp_map[L] = jm_all[L].float()
        print(f"[zt_bench] Loaded empirical J_mlp for cross-check on {sorted(j_mlp_map.keys())}!", flush=True)

    # 2. Extract 100% Zero-Text Frozen Layer Geometry for L in (4, 15, 20, 28)
    weights_by_L: Dict[int, Dict[str, Any]] = {}
    for L in TARGET_LAYERS:
        layer = engine.layers[L]
        se = layer.mlp.shared_expert
        rms_g = _extract_rms_gamma(layer.mlp_hyper_connection, D, dev)
        wr = _linear_write_gramians_for_layer(engine.layers, L, D, dev)

        # Multi-layer downstream read Gramian (L+1 .. min(L+4, R-1)) with exponential decay 0.7^k
        M_read_multi = torch.zeros((D, D), dtype=torch.float64, device=dev)
        rd_next = _linear_read_gramians_for_layer(engine.layers[min(L + 1, R - 1)], D, dev)
        for k, l_dn in enumerate(range(L + 1, min(L + 5, R))):
            rd_k = _linear_read_gramians_for_layer(engine.layers[l_dn], D, dev)
            w_k = 0.7 ** k
            M_read_multi.add_(
                (rd_k["M_read_attn"].double() + 0.5 * rd_k["M_read_router"].double() + 0.5 * rd_k["M_read_shared"].double()),
                alpha=w_k,
            )
        M_read_multi = 0.5 * (M_read_multi + M_read_multi.T)
        tr_m = max(float(torch.diagonal(M_read_multi).sum().item()), 1e-12)
        M_read_multi = (M_read_multi * (float(D) / tr_m)).float().contiguous()

        weights_by_L[L] = {
            "layer_type": layer.layer_type,
            "rms_gamma": rms_g.cpu(),
            "router_w": layer.mlp.gate.weight.float().cpu().contiguous(),
            "shared_g": se.gate_proj.weight.float().cpu().contiguous(),
            "shared_u": se.up_proj.weight.float().cpu().contiguous(),
            "shared_d": se.down_proj.weight.float().cpu().contiguous(),
            "shared_gate_w": layer.mlp.shared_expert_gate.weight.float().cpu().contiguous(),
            "M_write_attn": wr["M_write_attn"].cpu(),
            "M_write_sh_prev": wr["M_write_sh_prev"].cpu(),
            "M_read_attn_next": rd_next["M_read_attn"].cpu(),
            "M_read_router_next": rd_next["M_read_router"].cpu(),
            "M_read_shared_next": rd_next["M_read_shared"].cpu(),
            "M_read_multi": M_read_multi.cpu(),
        }
        if L in j_mlp_map:
            weights_by_L[L]["J_mlp_empirical_readonly"] = j_mlp_map[L].cpu()
        print(
            f"  [L{L:02d} ({layer.layer_type})] rms_gamma=[{float(rms_g.min()):.3f}, {float(rms_g.max()):.3f}] "
            f"n_attn_read={rd_next['n_attn_read_mats']}",
            flush=True,
        )

    # 3. Collect STRICTLY EVALUATION-ONLY Unseen Probe & Sealed-Room States + Smooth Oracle Targets
    probes = build_microscope_probes()
    p_toks = [
        engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False)
        for pr in probes
    ]
    s_toks = [
        engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": sp}]), add_special_tokens=False)
        for sp in SEALED_EVAL_PROMPTS
    ]
    all_toks = p_toks + s_toks
    B_ev = len(all_toks)
    T_ev = max(len(s) for s in all_toks)
    ids_ev = torch.full((B_ev, T_ev), pad_id, dtype=torch.long, device=dev)
    am_ev = torch.zeros((B_ev, T_ev), dtype=torch.long, device=dev)
    for i, s in enumerate(all_toks):
        ids_ev[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_ev[i, : len(s)] = 1

    # Micro-batched forward (`mb=4`) so peak activation VRAM stays < 0.3 GiB even on 24GB L4!
    ro_m_in: Dict[int, List[torch.Tensor]] = {L: [] for L in TARGET_LAYERS}
    ro_moe_out: Dict[int, List[torch.Tensor]] = {L: [] for L in TARGET_LAYERS}
    for b0 in range(0, B_ev, 4):
        b1 = min(b0 + 4, B_ev)
        sub = engine.forward_with_editor(ids_ev[b0:b1], attention_mask=am_ev[b0:b1], record_layers=list(TARGET_LAYERS))
        for L in TARGET_LAYERS:
            ro_m_in[L].append(sub["m_in"][L].cpu())
            ro_moe_out[L].append(sub["moe_out"][L].cpu())
        del sub
        torch.cuda.empty_cache()
    ro = {
        "m_in": {L: torch.cat(ro_m_in[L], dim=0) for L in TARGET_LAYERS},
        "moe_out": {L: torch.cat(ro_moe_out[L], dim=0) for L in TARGET_LAYERS},
    }
    # Free the 36 non-target NF4 layers right away (~15 GiB VRAM freed for crisp headroom!)
    for L_free in range(R):
        if L_free not in TARGET_LAYERS:
            engine.moe_nf4[L_free] = torch.nn.Identity()
    torch.cuda.empty_cache()

    eval_by_L: Dict[int, Dict[str, Any]] = {}
    summary_layers: Dict[str, Any] = {}
    for L in TARGET_LAYERS:
        m_in = ro["m_in"][L]      # [B_ev, T_ev, D]
        y_raw = ro["moe_out"][L]  # [B_ev, T_ev, D]

        rb, rd, tb, td, sb, sd_l = [], [], [], [], [], []
        yr_all = []
        for i, pr in enumerate(probes):
            lp = len(p_toks[i]) - 1
            yr_all.append(y_raw[i, 4 : lp + 1].float())
            if pr["axis"] == "trivia_trap":
                tb.append(m_in[i, 4:lp].float())
                td.append(m_in[i, lp : lp + 1].float())
            else:
                rb.append(m_in[i, 4:lp].float())
                rd.append(m_in[i, lp : lp + 1].float())
        for j in range(len(SEALED_EVAL_PROMPTS)):
            idx = len(probes) + j
            lp = len(s_toks[j]) - 1
            sb.append(m_in[idx, 4:lp].float())
            sd_l.append(m_in[idx, lp : lp + 1].float())

        x_rb, x_rd = torch.cat(rb, dim=0).to(dev), torch.cat(rd, dim=0).to(dev)
        x_tb, x_td = torch.cat(tb, dim=0).to(dev), torch.cat(td, dim=0).to(dev)
        x_sb, x_sd = torch.cat(sb, dim=0).to(dev), torch.cat(sd_l, dim=0).to(dev)
        y_raw_cat = torch.cat(yr_all, dim=0).to(dev)
        r_raw = float(y_raw_cat.pow(2).mean().sqrt().clamp_min(1e-6).item())

        # Compute exact smooth oracle targets on unseen eval states (`Soft_T0.50`, `Soft_T0.35`, `Soft_T0.75_Mir128`)
        rw_L = engine.layers[L].mlp.gate.weight
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        x_sc_ref = torch.cat([x_rb, x_tb], dim=0)

        def _cal_sc(rt: str, tp: float, mc: Any) -> float:
            ym = eval_chunks_mode(chunks_L, x_sc_ref, rw_L, rt, tp, mc, 1.0)
            return min(10.0, max(0.5, r_raw / float(ym.pow(2).mean().sqrt().clamp_min(1e-6).item())))

        scales = {
            "T050_NoCap": round(_cal_sc("soft", 0.50, None), 4),
            "T035_NoCap": round(_cal_sc("soft", 0.35, None), 4),
            "T075_Mir128": round(_cal_sc("soft", 0.75, 1.28), 4),
            "T125_Mir128": round(_cal_sc("soft", 1.25, 1.28), 4),
            "Pbar_Mir128": round(_cal_sc("soft", 1e6, 1.28), 4),
        }
        targets: Dict[str, Dict[str, torch.Tensor]] = {}
        for tname, rt, tp, mc in (
            ("T050_NoCap", "soft", 0.50, None),
            ("T035_NoCap", "soft", 0.35, None),
            ("T075_Mir128", "soft", 0.75, 1.28),
            ("T125_Mir128", "soft", 1.25, 1.28),
            ("Pbar_Mir128", "soft", 1e6, 1.28),
        ):
            sc = scales[tname]
            targets[tname] = {
                "reas_body": eval_chunks_mode(chunks_L, x_rb, rw_L, rt, tp, mc, sc).cpu(),
                "reas_dec": eval_chunks_mode(chunks_L, x_rd, rw_L, rt, tp, mc, sc).cpu(),
                "triv_body": eval_chunks_mode(chunks_L, x_tb, rw_L, rt, tp, mc, sc).cpu(),
                "triv_dec": eval_chunks_mode(chunks_L, x_td, rw_L, rt, tp, mc, sc).cpu(),
                "sealed_body": eval_chunks_mode(chunks_L, x_sb, rw_L, rt, tp, mc, sc).cpu(),
                "sealed_dec": eval_chunks_mode(chunks_L, x_sd, rw_L, rt, tp, mc, sc).cpu(),
            }

        eval_by_L[L] = {
            "x_reas_body": x_rb.cpu(),
            "x_reas_dec": x_rd.cpu(),
            "x_triv_body": x_tb.cpu(),
            "x_triv_dec": x_td.cpu(),
            "x_sealed_body": x_sb.cpu(),
            "x_sealed_dec": x_sd.cpu(),
            "scales": scales,
            "targets": targets,
        }
        summary_layers[f"L{L:02d}"] = {
            "n_reas_body": int(x_rb.shape[0]),
            "n_reas_dec": int(x_rd.shape[0]),
            "n_triv_body": int(x_tb.shape[0]),
            "n_sealed_body": int(x_sb.shape[0]),
            "scales": scales,
            "has_j_mlp": L in j_mlp_map,
        }
        del chunks_L
        torch.cuda.empty_cache()

    payload = {
        "version": "zt_fast_4L_bench_v1",
        "target_layers": list(TARGET_LAYERS),
        "D": D,
        "E": 256,
        "embed_mu": emb_mu.float().cpu(),
        "embed_cov": emb_cov.float().cpu(),
        "vocab_geo": vocab_geo,
        "weights_by_L": weights_by_L,
        "eval_by_L": eval_by_L,
    }
    torch.save(payload, str(bench_path))
    sz_mb = bench_path.stat().st_size / (1024 ** 2)
    meta = {
        "status": "ok",
        "elapsed_s": round(time.time() - t0, 1),
        "bench_path": str(bench_path),
        "bench_size_MB": round(sz_mb, 1),
        "vocab_n_pure_entity": vocab_geo["n_pure_entity"],
        "vocab_n_struct_logic": vocab_geo["n_struct_logic"],
        "layers": summary_layers,
    }
    _atomic_json_save(meta, out_dir / "zt_fast_bench_meta.json")
    print(f"[zt_bench] COMPLETE in {meta['elapsed_s']}s -> {bench_path} ({sz_mb:.1f} MiB)", flush=True)


if __name__ == "__main__":
    main()
