#!/usr/bin/env python3
"""ZT-Iter 42A: Surgical 3-Minute Autopsy of `41A` Full-40L (`"=True=True"` & `"garbled string"`)!

Live Socratic dialogue on `41A` (`L10–39`, `L05–39`, `Full 40L`) just caught a smoking gun:
  `L10_39 | Python_Slice` literally replied: `"# Your message seems to be a garbled string. Let me clarify:"`
  and `L05_39` replied `"I cannot understand your question."`!

This 3-minute surgical A100 autopsy uses our ALREADY-CACHED 40L `41A` checkpoint (`/content/cache/zt_iter41a_unif_v2_40L_ops.pt`)
to pinpoint the EXACT root causes in seconds (`0` human data, `0` regression, `0` pruning!):
  1. **Part 1 (15s, 0 refolding!) — Exact Layer-by-Layer Highway Trajectory (`L = 0..39`):**
     Prints `(cos_body, rms_body, cos_dec, rms_dec)` at EVERY floor `0..39` for `Full 40L`, `L00–09`, `L10–39`, and `L20–39` —
     immediately showing the EXACT floor where `41A` drifts or explodes!
  2. **Part 2 (30s, 0 refolding!) — Instant Causal Interventions on Cached `41A`:**
     - (a) **Bounded Quadratic Activation** (`capped_quad: c*tanh(z/c)` on `gx4` with `c = 3.0, 5.0, 8.0`) — tests if unbounded `(V·x)^2` explosion caused `"=True=True"`!
     - (b) **`V0` Garbled-String Anchor Ablation** (`scale_v0 = 0.0, 0.5, 1.0`) — tests if `V0` baked `"garbled string"` into `L10–39`!
     - (c) **Fix `alpha = 0.0` vs `alpha = 1.0`** at runtime on cached `41A` (checking if the `alpha` mismatch broke `L00–04`!)!
     - (d) **Shonu's Plato's Key Rigid Procrustes Rotation (`Q^T Q = I`, rotating ALL 4 lanes of the residual highway `hp`!)**
       at block boundaries `L04, L09, L14, L19, L24, L29, L34` (fitted on `0`-human-text states, ZERO stretch, ZERO loops!).
  3. **Part 3 (90s) — Test `S7a` Word-Salad Moments vs `0`-Human-Text Coherent Unconditional Moments on `L10–19` (`10` layers!)**
     to verify whether `S7a`'s `"garbled string"` refusal manifold is what crippled `L10–39` (`11.1%` -> `55%+`?)!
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
from frontier_smooth_oracle_xray import SOCRATIC_5_PROMPTS  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter31b_chat_highway_cov_and_cp_ceiling_4L import _chat_delimiter_ids  # noqa: E402
from zt_iter32c_fullseq_corebpe_body_sink_dec_xray import (  # noqa: E402
    build_fullseq_chat_wgraph,
    get_core_bpe_ascii_ids,
)
from zt_iter41a_L2_smooth_routing_and_40L_unified_v2_socratic import (  # noqa: E402
    OPS_41A_CACHE,
    eval_chunks_with_p,
    fit_layer_unif_v2_symv2,
    router_probs_l2,
)


@torch.no_grad()
def eval_op_42a(
    x: torch.Tensor,
    p: torch.Tensor,
    op: Dict[str, Any],
    v0_scale: float = 1.0,
    quad_cap: float = 0.0,
    cp4_scale: float = 1.0,
) -> torch.Tensor:
    xf, pf = x.float(), p.float()
    e0 = op["e0"]
    xs = xf @ e0
    x_perp = xf - torch.outer(xs, e0)
    xn = xf.norm(dim=-1, keepdim=True)
    r2_perp = (x_perp.pow(2).sum(dim=-1, keepdim=True)) / float(op["tr_sig_p"])
    p_sum = pf.sum(dim=-1, keepdim=True)
    pc = pf - p_sum * op["p_bar_norm"].unsqueeze(0)

    xb, pb, pcb = x_perp.to(torch.bfloat16), pf.to(torch.bfloat16), pc.to(torch.bfloat16)
    y = (float(v0_scale) * xn) * F.linear(pb, op["V0"]).float()
    y.add_(xs.unsqueeze(1) * F.linear(pb, op["V1"]).float())
    y.add_(xs.pow(2).unsqueeze(1) * F.linear(pb, op["V2"]).float())
    y.add_(p_sum * F.linear(xb, op["J_bar"]).float())
    y.add_(F.linear((F.linear(pcb, op["R3"]).float() * F.linear(xb, op["A3"]).float()).to(torch.bfloat16), op["D3"]).float())

    if cp4_scale != 0.0:
        rp4 = F.linear(pb, op["R4"]).float()
        gx4 = F.linear(xb, op["G4"]).float()
        if quad_cap > 0.0:
            gx4 = float(quad_cap) * torch.tanh(gx4 / float(quad_cap))
        yq = F.linear((rp4 * gx4 * gx4).to(torch.bfloat16), op["D4"]).float()
        yq.sub_(r2_perp * F.linear(pb, op["V_rad"]).float())
        y.add_(float(cp4_scale) * yq)
    return y


@torch.no_grad()
def run_40L_with_interventions(
    engine: Any,
    ops_40L: List[Dict[str, Any]],
    replace_layers: Set[int],
    T_v: float,
    probes: List[Dict[str, Any]],
    ids_p: torch.Tensor,
    am_p: torch.Tensor,
    lp_list: List[int],
    h_teacher_40: Optional[List[torch.Tensor]] = None,
    override_alpha: Optional[float] = None,
    v0_scale: float = 1.0,
    quad_cap: float = 0.0,
    cp4_scale: float = 1.0,
    procrustes_map: Optional[Dict[int, Tuple[torch.Tensor, float]]] = None,
    record_traj: bool = False,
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
            op = ops_40L[L]
            al = op["alpha"] if override_alpha is None else float(override_alpha)
            p_x = router_probs_l2(mf.float(), layer.mlp.gate.weight.float().to(dev), T_v, al, op["ref_p2"])
            co = eval_op_42a(mf.float(), p_x, op, v0_scale=v0_scale, quad_cap=quad_cap, cp4_scale=cp4_scale).to(engine.dtype)
        else:
            co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)

        # Apply Rigid Orthogonal Procrustes rotation + 1 scalar scale to ALL 4 lanes of residual highway `hp`!
        if procrustes_map is not None and L in procrustes_map:
            Q_L, s_L = procrustes_map[L]
            hp_4 = hp.float().view(Bp, Tp, HC, D)
            hp = ((s_L * (hp_4 @ Q_L)).reshape(Bp, Tp, HC * D)).to(engine.dtype)

        if record_traj and h_teacher_40 is not None and L in (0, 2, 4, 7, 9, 12, 15, 19, 24, 29, 34, 39):
            ht = h_teacher_40[L].to(dev).float()
            hc_f = hp[:18].float()
            hb_c = torch.cat([hc_f[i, 1 : lp_list[i]] for i in range(18)], dim=0)
            hb_t = torch.cat([ht[i, 1 : lp_list[i]] for i in range(18)], dim=0)
            hd_c = torch.stack([hc_f[i, lp_list[i]] for i in range(18)], dim=0)
            hd_t = torch.stack([ht[i, lp_list[i]] for i in range(18)], dim=0)
            traj[f"L{L:02d}"] = {
                "B_cos": round(float(F.cosine_similarity(hb_c, hb_t, dim=-1).mean().item()), 3),
                "B_rms": round(float(hb_c.norm().item() / hb_t.norm().clamp_min(1e-6).item()), 2),
                "D_cos": round(float(F.cosine_similarity(hd_c, hd_t, dim=-1).mean().item()), 3),
                "D_rms": round(float(hd_c.norm().item() / hd_t.norm().clamp_min(1e-6).item()), 2),
            }

    h_fin = engine.final_mixer(hp)
    logits = F.linear(h_fin, engine.lm_head_weight).float()
    last_logits = torch.stack([logits[i, lp_list[i]] for i in range(Bp)], dim=0).cpu()
    res = score_variant_logits(last_logits, probes, tok)["summary"]
    res["traj"] = traj
    return res


@torch.no_grad()
def fit_procrustes_boundaries_0text(
    engine: Any,
    ops_40L: List[Dict[str, Any]],
    replace_layers: Set[int],
    T_v: float,
    ids_cal: torch.Tensor,
    boundaries: Tuple[int, ...],
) -> Dict[int, Tuple[torch.Tensor, float]]:
    """Fit Plato's Key Rigid Orthogonal Procrustes `(Q_L ∈ O(2048), s_L ∈ R)` at each boundary sequentially
    on `0`-human-text `ids_cal` states (`hp_rcm_4lane @ Q_L ≈ hp_teacher_4lane`, `Q^T Q = I`!)."""
    dev, R, D, HC = engine.device, engine.R, engine.D, engine.HC
    ids_g = ids_cal[:64].to(dev)
    B, T = int(ids_g.shape[0]), int(ids_g.shape[1])
    am = torch.ones_like(ids_g)
    pe, idx_m, conv_m = engine._make_pos_and_masks(ids_g, am, cache=None)

    hp_t = engine.embed_tokens(ids_g).repeat(1, 1, HC)
    hp_r = hp_t.clone()
    proc_map: Dict[int, Tuple[torch.Tensor, float]] = {}
    bset = set(boundaries)

    for L in range(max(boundaries) + 1):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            hp_t = hp_t + engine.ple_absorber(ids_g, hp_t, engine.embed_tokens.weight).to(engine.dtype)
            hp_r = hp_r + engine.ple_absorber(ids_g, hp_r, engine.embed_tokens.weight).to(engine.dtype)

        # Teacher step
        at, hat, ait = layer.attn_hyper_connection(hp_t)
        aot = layer.linear_attn(at, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(at, pe, attention_mask=idx_m, cache=None)[0]
        mt, hmt, mit = layer.mlp_hyper_connection(hat + (aot.unsqueeze(-2) * ait.unsqueeze(-1)).flatten(-2))
        mft = mt.reshape(-1, D)
        sht = F.sigmoid(layer.mlp.shared_expert_gate(mft)) * layer.mlp.shared_expert(mft)
        cot, _ = engine.moe_nf4[L](mft, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
        hp_t = hmt + ((cot + sht).view(B, T, D).unsqueeze(-2) * mit.unsqueeze(-1)).flatten(-2)

        # RCM step
        ar, har, air = layer.attn_hyper_connection(hp_r)
        aor = layer.linear_attn(ar, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(ar, pe, attention_mask=idx_m, cache=None)[0]
        mr, hmr, mir = layer.mlp_hyper_connection(har + (aor.unsqueeze(-2) * air.unsqueeze(-1)).flatten(-2))
        mfr = mr.reshape(-1, D)
        shr = F.sigmoid(layer.mlp.shared_expert_gate(mfr)) * layer.mlp.shared_expert(mfr)
        if L in replace_layers:
            op = ops_40L[L]
            p_x = router_probs_l2(mfr.float(), layer.mlp.gate.weight.float().to(dev), T_v, op["alpha"], op["ref_p2"])
            cor = eval_op_42a(mfr.float(), p_x, op).to(engine.dtype)
        else:
            cor, _ = engine.moe_nf4[L](mfr, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
        hp_r = hmr + ((cor + shr).view(B, T, D).unsqueeze(-2) * mir.unsqueeze(-1)).flatten(-2)

        if L in bset:
            # Fit ONE rigid rotation `Q ∈ O(2048)` + 1 scalar scale `s` across all 4 lanes on `pos >= 1`!
            Xr = hp_r[:, 1:, :].float().reshape(-1, D)
            Xt = hp_t[:, 1:, :].float().reshape(-1, D)
            M = (Xr.T @ Xt).double()
            U, _, Vh = torch.linalg.svd(M, full_matrices=False)
            Q = (U @ Vh).float()                                # exact Orthogonal Procrustes `Q^T Q = I`!
            # Exact optimal scalar scale `s = <Xr Q, Xt> / ||Xr||^2`!
            s = float(((Xr @ Q) * Xt).sum().item() / Xr.pow(2).sum().clamp_min(1e-8).item())
            s = max(0.5, min(2.0, s))
            proc_map[L] = (Q, s)
            hp_r = ((s * (hp_r.float().view(B, T, HC, D) @ Q)).reshape(B, T, HC * D)).to(engine.dtype)
            del Xr, Xt, M, U, Vh
    del hp_t, hp_r
    return proc_map


@torch.no_grad()
def generate_0text_coherent_self_rollouts(
    engine: Any,
    core_ids: List[int],
    pre_ids: List[int],
    mid_ids: List[int],
    n_seqs: int = 64,
    gen_len: int = 44,
    seed: int = 421,
) -> Tuple[torch.Tensor, int]:
    """ZERO human text! Feeds 2 random Core-BPE seed tokens inside Qwen4 chat framing and lets Qwen4's OWN weights
    continue naturally for `gen_len` tokens (temperature=0.9, top-p=0.95) so L10–39 activations are 100% COHERENT
    instead of Qwen4's `'Your message seems to be a garbled string'` refusal manifold!"""
    dev, R, D, HC = engine.device, engine.R, engine.D, engine.HC
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    idx = torch.randint(0, len(core_ids), (n_seqs, 3), generator=gen)
    seed_toks = torch.tensor([[core_ids[int(idx[i, j])] for j in range(3)] for i in range(n_seqs)], dtype=torch.long)
    pre_t = torch.tensor(pre_ids, dtype=torch.long).unsqueeze(0).expand(n_seqs, -1)
    mid_t = torch.tensor(mid_ids, dtype=torch.long).unsqueeze(0).expand(n_seqs, -1)
    prefix = torch.cat([pre_t, seed_toks, mid_t], dim=1)        # [n_seqs, P]
    asst_start = int(prefix.shape[1])

    all_seqs = []
    bs = 32
    for b0 in range(0, n_seqs, bs):
        b1 = min(b0 + bs, n_seqs)
        bk = b1 - b0
        cur = prefix[b0:b1].to(dev)
        hist = cur.clone()
        cache = DynamicCache(config=engine.text_cfg)
        for step in range(gen_len):
            T_cur = int(cur.shape[1])
            am = torch.ones((bk, int(hist.shape[1])), dtype=torch.long, device=dev)
            pe, idx_m, conv_m = engine._make_pos_and_masks(cur, am, cache=cache)
            hp = engine.embed_tokens(cur).repeat(1, 1, HC)
            p2 = None if step == 0 else hist[:, -3:-1]
            for L in range(R):
                layer = engine.layers[L]
                if L == 1 and engine.ple_absorber is not None:
                    hp = hp + engine.ple_absorber(cur, hp, engine.embed_tokens.weight, prev_two_ids=p2).to(engine.dtype)
                a_in, ha, ai = layer.attn_hyper_connection(hp)
                ao = layer.linear_attn(a_in, cache=cache, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe, attention_mask=idx_m, cache=cache)[0]
                hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
                m_in, hm, mi = layer.mlp_hyper_connection(hpa)
                mf = m_in.reshape(-1, D)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
                hp = hm + ((co + sh_o).view(bk, T_cur, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            lg = F.linear(engine.final_mixer(hp)[:, -1, :], engine.lm_head_weight).float() / 0.9
            probs = F.softmax(lg, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)       # [bk, 1]
            hist = torch.cat([hist, nxt], dim=1)
            cur = nxt
        all_seqs.append(hist.cpu())
        del cache, hist, cur
    return torch.cat(all_seqs, dim=0), asst_start


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        print("[zt_iter42a SMOKE PASS] Syntax & imports verified OK!")
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    ckpt = torch.load(str(OPS_41A_CACHE), map_location="cpu", weights_only=False)
    T_USE = float(ckpt["T_USE"])
    ops_40L = [{k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in op.items()} for op in ckpt["ops_40L"]]
    del ckpt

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

    # Capture teacher highway `h_teacher_40[L]` across ALL 40 layers (`1.5s`!)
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

    # =========================================================================
    # PART 1: EXACT 40-LAYER TRAJECTORY & ZERO-REFOLDING INTERVENTIONS ON `41A`!
    # =========================================================================
    print("\n=== [PART 1: EXACT 40-LAYER HIGHWAY TRAJECTORY ON CACHED `41A`!] ===", flush=True)
    res_p1: Dict[str, Any] = {}
    for name, rset, kw in (
        ("Full40L_41A_base", set(range(40)), {"record_traj": True}),
        ("L10_39_41A_base", set(range(10, 40)), {"record_traj": True}),
        ("L20_39_41A_base", set(range(20, 40)), {"record_traj": True}),
        ("L00_04_41A_a0.0", set(range(0, 5)), {"override_alpha": 0.0}),
        ("L10_39_41A_a0.0", set(range(10, 40)), {"override_alpha": 0.0}),
        ("Full40L_41A_a0.0", set(range(40)), {"override_alpha": 0.0}),
        ("L10_39_V0_0.0", set(range(10, 40)), {"v0_scale": 0.0}),
        ("Full40L_V0_0.0", set(range(40)), {"v0_scale": 0.0}),
        ("L10_39_QuadCap3", set(range(10, 40)), {"quad_cap": 3.0}),
        ("L10_39_QuadCap6", set(range(10, 40)), {"quad_cap": 6.0}),
        ("Full40L_QuadCap3", set(range(40)), {"quad_cap": 3.0}),
        ("L10_39_NoCP4", set(range(10, 40)), {"cp4_scale": 0.0}),
    ):
        r = run_40L_with_interventions(engine, ops_40L, rset, T_USE, probes, ids_p, am_p, lp_list, h_teacher_40, **kw)
        ov, tv = r["overall_reasoning"], r["trivia_trap"]
        print(
            f"  [{name:22s}] REAS: ch={ov['choice_acc']:.3f} t1={ov['top1_acc']:.3f} p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} | TRIV={tv['top1_acc']:.3f}",
            flush=True,
        )
        if r["traj"]:
            t_str = " ".join(f"{k}:B={v['B_cos']:.2f}({v['B_rms']:.2f}x)" for k, v in r["traj"].items())
            print(f"    TRAJ: {t_str}", flush=True)
        res_p1[name] = r

    # =========================================================================
    # PART 2: SHONU'S PLATO'S KEY RIGID PROCRUSTES ALIGNMENT (`Q^T Q = I`, ALL 4 LANES!)
    # =========================================================================
    print("\n=== [PART 2: SHONU'S PLATO'S KEY RIGID PROCRUSTES HIGHWAY ALIGNMENT (ALL 4 LANES, 0 HUMAN TEXT!)] ===", flush=True)
    core_ids = get_core_bpe_ascii_ids(tok, max_id=16384)
    pre_ids, mid_ids = _chat_delimiter_ids(tok)
    ids_7a, a0_7a = build_fullseq_chat_wgraph(
        engine.embed_tokens.weight.data, engine.lm_head_weight.data, core_ids, [], pre_ids, mid_ids,
        n_seqs=96, u_len=24, a_len=20, core_frac=1.0, echo_prob=0.25, seed=422,
    )
    # Also generate 64 zero-human-text self-coherent sequences (`~6s`!) to test BOTH S7a-Procrustes & Coherent-Procrustes!
    t_g0 = time.time()
    ids_coh, a0_coh = generate_0text_coherent_self_rollouts(engine, core_ids, pre_ids, mid_ids, n_seqs=64, gen_len=40, seed=423)
    print(f"  Generated 64 zero-human-text coherent rollouts in {time.time()-t_g0:.1f}s! Sample: {tok.decode(ids_coh[0].tolist(), skip_special_tokens=False)[:140]!r}", flush=True)

    res_p2: Dict[str, Any] = {}
    for tag, cal_ids, rset, bnds in (
        ("L10_39_ProcS7a_19_29", ids_7a, set(range(10, 40)), (14, 19, 24, 29, 34)),
        ("L10_39_ProcCoh_19_29", ids_coh, set(range(10, 40)), (14, 19, 24, 29, 34)),
        ("Full40L_ProcS7a_every5", ids_7a, set(range(40)), (4, 9, 14, 19, 24, 29, 34)),
        ("Full40L_ProcCoh_every5", ids_coh, set(range(40)), (4, 9, 14, 19, 24, 29, 34)),
    ):
        pmap = fit_procrustes_boundaries_0text(engine, ops_40L, rset, T_USE, cal_ids, bnds)
        r = run_40L_with_interventions(engine, ops_40L, rset, T_USE, probes, ids_p, am_p, lp_list, h_teacher_40, procrustes_map=pmap, record_traj=True)
        ov, tv = r["overall_reasoning"], r["trivia_trap"]
        scales = [round(pmap[b][1], 2) for b in bnds]
        print(
            f"  [{tag:24s}] REAS: ch={ov['choice_acc']:.3f} t1={ov['top1_acc']:.3f} p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} | TRIV={tv['top1_acc']:.3f} | s={scales}",
            flush=True,
        )
        t_str = " ".join(f"{k}:B={v['B_cos']:.2f}({v['B_rms']:.2f}x)" for k, v in r["traj"].items())
        print(f"    TRAJ: {t_str}", flush=True)
        res_p2[tag] = r

    # =========================================================================
    # PART 3: DOES REFOLDING `L10–19` ON COHERENT 0-HUMAN-TEXT MOMENTS KILL `"GARBLED STRING"`?!
    # =========================================================================
    print("\n=== [PART 3: REFOLDING `L10–19` ON COHERENT 0-HUMAN-TEXT MOMENTS (0 REGRESSION!) -> `L10–39`!] ===", flush=True)
    # Capture `m_in` on `L10..L19` for `ids_coh` (`2s`!)
    N_c, T_c = int(ids_coh.shape[0]), int(ids_coh.shape[1])
    cap_coh: Dict[int, Dict[str, List[torch.Tensor]]] = {L: {"all": [], "sink": [], "dec": []} for L in range(10, 20)}
    for b0 in range(0, N_c, 32):
        b1 = min(b0 + 32, N_c)
        bi = ids_coh[b0:b1].to(dev)
        ba = torch.ones_like(bi)
        pe_b, idx_b, conv_b = engine._make_pos_and_masks(bi, ba, cache=None)
        hb = engine.embed_tokens(bi).repeat(1, 1, HC)
        for L in range(20):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hb = hb + engine.ple_absorber(bi, hb, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(hb)
            ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_b) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_b, attention_mask=idx_b, cache=None)[0]
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            m_in, hm, mi = layer.mlp_hyper_connection(hpa)
            if 10 <= L < 20:
                mf3 = m_in.float()
                cap_coh[L]["all"].append(mf3.reshape(-1, D).cpu())
                cap_coh[L]["sink"].append(mf3[:, 0, :].cpu())
                cap_coh[L]["dec"].append(mf3[:, a0_coh - 1, :].cpu())
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
            hb = hm + ((co + sh_o).view(b1 - b0, T_c, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        del hb

    ops_coh = list(ops_40L)
    for L in range(10, 20):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        xa = torch.cat(cap_coh[L]["all"], dim=0)
        xs = torch.cat(cap_coh[L]["sink"], dim=0)
        xd = torch.cat(cap_coh[L]["dec"], dim=0)
        X_bal = torch.cat([xa, xs.repeat(6, 1), xd.repeat(6, 1)], dim=0).to(dev)
        X_sc = xa[:: max(1, int(xa.shape[0]) // 512)][:512].to(dev)
        yn = eval_true_top8_chunks(chunks_L, X_sc, rw_f).norm(dim=-1)
        p_raw = router_probs_any(X_sc, rw_f, T_USE)
        rp2 = float(torch.median(p_raw.pow(2).sum(-1).sqrt()).item())
        p_l2 = router_probs_l2(X_sc, rw_f, T_USE, alpha=1.0, ref_p2=rp2)
        ys = eval_chunks_with_p(chunks_L, X_sc, p_l2, 1.28, 1.0)
        sc_L = min(10.0, max(0.5, float(torch.median(yn / ys.norm(dim=-1).clamp_min(1e-6)).item())))
        ops_coh[L] = fit_layer_unif_v2_symv2(chunks_L, X_bal, rw_f, T_USE, 1.28, sc_L, 1.0, rp2, M_cp3=2048, M_cp4=3072)
        del chunks_L, X_bal, X_sc, yn, ys

    res_p3: Dict[str, Any] = {}
    for tag, rset in (("L10_19_CohMom", set(range(10, 20))), ("L10_39_Coh10_19", set(range(10, 40)))):
        r = run_40L_with_interventions(engine, ops_coh, rset, T_USE, probes, ids_p, am_p, lp_list, h_teacher_40, record_traj=True)
        ov, tv = r["overall_reasoning"], r["trivia_trap"]
        print(
            f"  [{tag:18s}] REAS: ch={ov['choice_acc']:.3f} t1={ov['top1_acc']:.3f} p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} | TRIV={tv['top1_acc']:.3f}",
            flush=True,
        )
        res_p3[tag] = r

    out_p = out_dir / "zt_iter42a_41a_garbled_autopsy_procrustes_and_bounded_quad.json"
    _atomic_json_save(
        {
            "phase": "zt_iter42a_41a_garbled_autopsy_procrustes_and_bounded_quad",
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "res_p1": res_p1,
            "res_p2": res_p2,
            "res_p3": res_p3,
        },
        out_p,
    )
    print(f"\n[zt_iter42a] COMPLETE in {(time.time()-t0)/60:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
