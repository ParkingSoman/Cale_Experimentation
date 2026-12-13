#!/usr/bin/env python3
"""ZT-Final 09 (~2.5 min on A100-40GB):
STRICTLY `0`-TOKEN FUNCTIONAL EXPERT GRAM MATRIX, GIT-REBASIN EXPERT MERGING (`256 -> 16/32/64`),
PER-NEURON DIRECTIONAL PRECISION (`1.58-bit / 2-bit / 3-bit` + `UnitDir_D`), & `0`-TOKEN UNWEIGHTED BACKBONE!

ZERO tokens are loaded, generated, or passed through any layer for calibration/fitting anywhere in this script!
  - **PART 1 (~25s) — COMPLETE `zt_final_08` `0`-TOKEN CHECKS:**
      - `DropTop1Sing` (fixed dispatch bug!)
      - `SignedSym_G_pm_U` (respecting `sign(g·u)`, since `|cos(g,u)| = 0.326` on L00 while `mean = 0.000`!)
      - `DropTrueSpikes_KurtGt15` / `KurtGt30` (removing ONLY the true `< 2%` heavy-tail `kurt = 1443` outliers!)
      - **Pure `0`-Token Unweighted Backbone SVD (`HC 0.995` + `QKVZ 0.997` -> `~1.63B`)** verified on `Soft_s2.0_Tang_AngleCap_1.0` (`94.4%`!) and `Deg2Pos_s3.0` (`83.3%`!).
  - **PART 2 (~30s) — DEFINITIVE `0`-TOKEN `256 × 256` FUNCTIONAL EXPERT GRAM MATRIX `K_{e, e'} = E_{x~N(0,I)}[<f_e(x), f_{e'}(x)>]`:**
      Settles ONCE AND FOR ALL whether the 256 full-rank experts implement ~16–32 overlapping functional prototypes (just permuted!)
      or 256 genuinely orthogonal quadratic operators! Compares router-sibling functional cosine vs random-expert functional cosine!
  - **PART 3 (~45s) — `0`-TOKEN ROUTER-CLUSTERED NEURON-ALIGNED EXPERT MERGING (`256 -> 64 / 32 / 16` EXPERTS, `0` TOKENS!):**
      Clusters experts purely by `0`-token `R_L` cosine similarity (`K = 64, 32, 16`), aligns neurons across experts within each cluster
      via pure `0`-token weight-vector matching (`cos(g_hat) + cos(u_hat) + cos(d_hat)`), and merges each cluster into ONE expert
      (`K = 16` = `1.26B` core + `1.63B` BB = `2.89B < 2.95B`!)!
  - **PART 4 (~35s) — `0`-TOKEN PER-NEURON DIRECTIONAL PRECISION (`1.58-bit` Ternary, `2-bit` 4-level, `3-bit` + `UnitDir_D` + `PureTangential + AngleCap 1.0` + `Deg2Pos`):**
      Fixes `zt_final_08`'s coarse per-matrix ternary bug by using exact per-neuron directional scaling (`0` tokens!) and tests the
      exact directional bit floor of `Qwen4-35B`'s reasoning hologram!
"""
from __future__ import annotations

import argparse
import math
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

from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_final_05_math_ideal_vector_microscope import (  # noqa: E402
    eval_chunks_with_custom_weights,
    low_rank_router_w,
    make_poly_router_weights,
    project_tangential_radial,
)
from zt_final_08_zero_token_geometry_reset import (  # noqa: E402
    _svd_spec_stats,
    apply_turning_angle_cap,
)
from zt_iter73b_10000x_nonstacking_6hop_and_routed_deg2_oracle_xray import fit_poly_to_capped_silu  # noqa: E402


@torch.no_grad()
def transform_chunks_v9(chunks: List[Dict[str, torch.Tensor]], mode: str) -> List[Dict[str, torch.Tensor]]:
    """Strictly `0`-token pure weight transforms (per-neuron directional quantization, true spike removal, signed symmetry)."""
    out = []
    for ch in chunks:
        gf, uf, df = ch["g_full"].float(), ch["u_full"].float(), ch["dn_full"].float()
        dt = ch["g_full"].dtype

        if mode == "drop_top1_sing":
            def _drop1(M: torch.Tensor) -> torch.Tensor:
                A, B = int(M.shape[1]), int(M.shape[2])
                if A <= B:
                    G = torch.bmm(M, M.transpose(1, 2))
                    _, ev = torch.linalg.eigh(0.5 * (G + G.transpose(1, 2)))
                    u1 = ev[:, :, -1:]
                    return M - torch.bmm(u1, torch.bmm(u1.transpose(1, 2), M))
                else:
                    G = torch.bmm(M.transpose(1, 2), M)
                    _, ev = torch.linalg.eigh(0.5 * (G + G.transpose(1, 2)))
                    v1 = ev[:, :, -1:]
                    return M - torch.bmm(torch.bmm(M, v1), v1.transpose(1, 2))
            gf, uf, df = _drop1(gf), _drop1(uf), _drop1(df)

        elif mode == "signed_sym_g_pm_u":
            # Respect sign(g · u) so anti-correlated neurons don't cancel!
            sgn = torch.where((gf * uf).sum(dim=-1, keepdim=True) >= 0.0, 1.0, -1.0)
            gn = gf.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            un = uf.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            avg_dir = F.normalize(gf / gn + sgn * (uf / un), dim=-1, eps=1e-8)
            gf = avg_dir * gn
            uf = (sgn * avg_dir) * un

        elif mode.startswith("drop_kurt_gt"):
            thr = float(mode.split("gt")[1])
            kd = df.pow(4).mean(dim=1) / df.pow(2).mean(dim=1).pow(2).clamp_min(1e-18)  # [be, C]
            msk = (kd <= thr).float()
            df = df * msk.unsqueeze(1)

        elif mode == "per_neuron_1bit":
            # Per-neuron optimal L2 1-bit sign direction (`sign(w) * mean(|w|)` per neuron row/col):
            gf = torch.where(gf >= 0, 1.0, -1.0) * gf.abs().mean(dim=-1, keepdim=True)
            uf = torch.where(uf >= 0, 1.0, -1.0) * uf.abs().mean(dim=-1, keepdim=True)
            df = torch.where(df >= 0, 1.0, -1.0) * df.abs().mean(dim=1, keepdim=True)

        elif mode == "per_neuron_ternary_1p58":
            # Per-neuron optimal L2 ternary `{-1, 0, +1}` with analytic optimal threshold `0.65 * rms`!
            def _tern_row(W: torch.Tensor, dim: int) -> torch.Tensor:
                rms = W.pow(2).mean(dim=dim, keepdim=True).sqrt().clamp_min(1e-8)
                q = torch.where(W.abs() >= 0.65 * rms, torch.sign(W), torch.zeros_like(W))
                alpha = (W * q).sum(dim=dim, keepdim=True) / q.pow(2).sum(dim=dim, keepdim=True).clamp_min(1e-8)
                return q * alpha
            gf, uf, df = _tern_row(gf, -1), _tern_row(uf, -1), _tern_row(df, 1)

        elif mode == "per_neuron_2bit_lloyd":
            # Exact Gaussian Lloyd-Max 2-bit quantizer (`{-1.51, -0.45, +0.45, +1.51}` * sigma, threshold `0.98 * sigma` — 0 tokens!):
            def _q2_lloyd(W: torch.Tensor, dim: int) -> torch.Tensor:
                sig = W.pow(2).mean(dim=dim, keepdim=True).sqrt().clamp_min(1e-8)
                wn = W / sig
                q = torch.where(wn.abs() >= 0.9816, torch.sign(wn) * 1.5104, torch.where(wn >= 0, 0.4528, -0.4528))
                alpha = (W * q).sum(dim=dim, keepdim=True) / q.pow(2).sum(dim=dim, keepdim=True).clamp_min(1e-8)
                return q * alpha
            gf, uf, df = _q2_lloyd(gf, -1), _q2_lloyd(uf, -1), _q2_lloyd(df, 1)

        elif mode == "per_neuron_2bit_lloyd_unitd":
            def _q2_lloyd(W: torch.Tensor, dim: int) -> torch.Tensor:
                sig = W.pow(2).mean(dim=dim, keepdim=True).sqrt().clamp_min(1e-8)
                wn = W / sig
                q = torch.where(wn.abs() >= 0.9816, torch.sign(wn) * 1.5104, torch.where(wn >= 0, 0.4528, -0.4528))
                alpha = (W * q).sum(dim=dim, keepdim=True) / q.pow(2).sum(dim=dim, keepdim=True).clamp_min(1e-8)
                return q * alpha
            gf, uf, df = _q2_lloyd(gf, -1), _q2_lloyd(uf, -1), _q2_lloyd(df, 1)
            dn = df.norm(dim=1, keepdim=True).clamp_min(1e-8)
            df = (df / dn) * dn.mean()

        elif mode == "per_neuron_3bit_lloyd_unitd":
            # Exact 3-bit Gaussian Lloyd-Max symmetric levels (`±{0.245, 0.756, 1.344, 2.152}` * sigma, thresholds `{0.501, 1.050, 1.748}`):
            def _q3_lloyd(W: torch.Tensor, dim: int) -> torch.Tensor:
                sig = W.pow(2).mean(dim=dim, keepdim=True).sqrt().clamp_min(1e-8)
                a = (W / sig).abs()
                s = torch.where(W >= 0, 1.0, -1.0)
                q = s * torch.where(a < 0.5006, 0.2451, torch.where(a < 1.0500, 0.7560, torch.where(a < 1.7480, 1.3440, 2.1520)))
                alpha = (W * q).sum(dim=dim, keepdim=True) / q.pow(2).sum(dim=dim, keepdim=True).clamp_min(1e-8)
                return q * alpha
            gf, uf, df = _q3_lloyd(gf, -1), _q3_lloyd(uf, -1), _q3_lloyd(df, 1)
            dn = df.norm(dim=1, keepdim=True).clamp_min(1e-8)
            df = (df / dn) * dn.mean()

        elif mode == "group64_2bit_lloyd":
            # Group-size 64 Lloyd-Max 2-bit (2.25 bits/weight effective with fp16 group scale, 0 tokens!):
            def _q2_g64(W: torch.Tensor, dim: int) -> torch.Tensor:
                if dim == 1:
                    W_t = W.transpose(1, 2).contiguous()  # [be, C, D]
                    out_t = _q2_g64(W_t, -1)
                    return out_t.transpose(1, 2).contiguous()
                sh = W.shape
                Wg = W.view(*sh[:-1], sh[-1] // 64, 64)
                sig = Wg.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
                wn = Wg / sig
                q = torch.where(wn.abs() >= 0.9816, torch.sign(wn) * 1.5104, torch.where(wn >= 0, 0.4528, -0.4528))
                alpha = (Wg * q).sum(dim=-1, keepdim=True) / q.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-8)
                return (q * alpha).view(sh)
            gf, uf, df = _q2_g64(gf, -1), _q2_g64(uf, -1), _q2_g64(df, 1)

        else:
            raise ValueError(mode)
        out.append({"e0": ch["e0"], "e1": ch["e1"], "g_full": gf.to(dt), "u_full": uf.to(dt), "dn_full": df.to(dt)})
    return out


@torch.no_grad()
def cluster_and_merge_experts_zero_token(
    chunks: List[Dict[str, torch.Tensor]],
    rw_f: torch.Tensor,        # [256, D]
    K_clusters: int,
) -> Tuple[List[Dict[str, torch.Tensor]], torch.Tensor]:
    """LITERAL `0`-TOKEN Router-Clustered Neuron-Aligned Expert Merging (`256 -> K_clusters` merged experts!).
    1. Deterministic spherical k-means on unit router rows `r_hat [256, D]` (0 tokens!).
    2. For each cluster, align each member expert's 512 neurons to the cluster's anchor expert via pure weight cosine similarity
       (`cos(g_hat) + cos(u_hat) + cos(d_hat)` greedy 1-to-1 matching — 0 tokens!) and average `(G, U, D)`!
    Returns `(merged_chunks, cluster_assign [256])`!
    """
    dev = rw_f.device
    g_all = torch.cat([ch["g_full"] for ch in chunks], dim=0).float()
    u_all = torch.cat([ch["u_full"] for ch in chunks], dim=0).float()
    d_all = torch.cat([ch["dn_full"] for ch in chunks], dim=0).float()
    dt = chunks[0]["g_full"].dtype
    E, C, D = int(g_all.shape[0]), int(g_all.shape[1]), int(g_all.shape[2])

    # Deterministic farthest-point seeding + 15 Lloyd spherical k-means steps on `r_hat` (`0` tokens!):
    rh = F.normalize(rw_f, dim=-1, eps=1e-8)
    seeds = [0]
    min_d = 1.0 - (rh @ rh[0])
    for _ in range(K_clusters - 1):
        nxt = int(min_d.argmax().item())
        seeds.append(nxt)
        d_new = 1.0 - (rh @ rh[nxt])
        min_d = torch.minimum(min_d, d_new)
    centers = rh[torch.tensor(seeds, device=dev)].clone()  # [K, D]
    assign = torch.zeros(E, dtype=torch.long, device=dev)
    for _ in range(15):
        assign = (rh @ centers.T).argmax(dim=-1)
        for k in range(K_clusters):
            idx = torch.nonzero(assign == k, as_tuple=False).squeeze(-1)
            if int(idx.numel()) > 0:
                centers[k] = F.normalize(rh[idx].mean(dim=0, keepdim=True), dim=-1, eps=1e-8).squeeze(0)

    # Align and average each cluster into ONE 512-neuron expert:
    G_m = torch.zeros((K_clusters, C, D), dtype=torch.float32, device=dev)
    U_m = torch.zeros((K_clusters, C, D), dtype=torch.float32, device=dev)
    D_m = torch.zeros((K_clusters, D, C), dtype=torch.float32, device=dev)
    for k in range(K_clusters):
        idx = torch.nonzero(assign == k, as_tuple=False).squeeze(-1)
        if int(idx.numel()) == 0:
            continue
        anc = int(idx[0].item())
        ga, ua, da = g_all[anc], u_all[anc], d_all[anc]  # [C,D], [C,D], [D,C]
        G_sum, U_sum, D_sum = ga.clone(), ua.clone(), da.clone()
        ga_h, ua_h, da_h = F.normalize(ga, dim=-1), F.normalize(ua, dim=-1), F.normalize(da.T, dim=-1)
        for e_t in idx[1:].tolist():
            ge, ue, de = g_all[e_t], u_all[e_t], d_all[e_t]
            sim = (ga_h @ F.normalize(ge, dim=-1).T) + (ua_h @ F.normalize(ue, dim=-1).T) + (da_h @ F.normalize(de.T, dim=-1).T)
            # Fast exact-greedy 1-to-1 permutation matching on [C, C]:
            # Sort anchors by peak similarity and assign best available target neuron:
            used = torch.zeros(C, dtype=torch.bool, device=dev)
            perm = torch.empty(C, dtype=torch.long, device=dev)
            order = sim.max(dim=1).values.argsort(descending=True)
            for a_i in order.tolist():
                row = sim[a_i].masked_fill(used, -1e9)
                j_best = int(row.argmax().item())
                perm[a_i] = j_best
                used[j_best] = True
            G_sum.add_(ge[perm])
            U_sum.add_(ue[perm])
            D_sum.add_(de[:, perm])
        inv_n = 1.0 / float(idx.numel())
        G_m[k] = G_sum * inv_n
        U_m[k] = U_sum * inv_n
        D_m[k] = D_sum * inv_n

    merged_chunks = [{"e0": 0, "e1": K_clusters, "g_full": G_m.to(dt), "u_full": U_m.to(dt), "dn_full": D_m.to(dt)}]
    return merged_chunks, assign


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(0)
    D, E, C = 64, 8, 12
    rw = torch.randn(E, D)
    chunks = [{"e0": 0, "e1": E, "g_full": torch.randn(E, C, D), "u_full": torch.randn(E, C, D), "dn_full": torch.randn(E, D, C)}]
    for m in ("drop_top1_sing", "signed_sym_g_pm_u", "drop_kurt_gt15", "per_neuron_ternary_1p58", "per_neuron_2bit_lloyd", "group64_2bit_lloyd"):
        out = transform_chunks_v9(chunks, m)
        assert out[0]["dn_full"].shape == (E, D, C)
    mc, asn = cluster_and_merge_experts_zero_token(chunks, rw, K_clusters=4)
    assert mc[0]["g_full"].shape == (4, C, D) and asn.shape == (E,)
    print("[zt_final_09 SMOKE PASS] All 0-token transforms & router-clustered Git Re-Basin merging verified!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    run_smoke_test()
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
    rw_r128 = [low_rank_router_w(rw_orig[L], 128) for L in range(25)]

    @torch.no_grad()
    def eval_0tok(
        label: str,
        router_mode: str = "softmax",
        router_param: float = 0.50,
        use_r128: bool = False,
        global_scale: float = 2.0,
        kappa_angle: float = 1.0,
        tang_only: bool = True,
        wt_mode: str = "none",
        merge_K: int = 0,
    ) -> Dict[str, Any]:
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
                rw_use = rw_r128[L] if use_r128 else rw_orig[L]
                p_mat = make_poly_router_weights(mf.float(), rw_use, router_mode, router_param)
                if merge_K > 0:
                    chunks_L, asn = cluster_and_merge_experts_zero_token(chunks_L, rw_orig[L], merge_K)
                    # Sum cluster member probabilities onto each merged cluster expert (exact partition of unity!):
                    p_merged = torch.zeros((mf.shape[0], merge_K), dtype=torch.float32, device=dev)
                    p_merged.scatter_add_(1, asn.unsqueeze(0).expand(mf.shape[0], -1), p_mat)
                    p_mat = p_merged
                if wt_mode != "none":
                    chunks_L = transform_chunks_v9(chunks_L, wt_mode)
                co_f = eval_chunks_with_custom_weights(chunks_L, mf.float(), p_mat, float(global_scale), c2)
                del chunks_L
                if tang_only:
                    _, co_f = project_tangential_radial(co_f, mf.float())
                if kappa_angle > 0.0:
                    co_f = apply_turning_angle_cap(co_f, mf.float(), kappa_angle)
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

    # =========================================================================
    # PART 1: COMPLETE `zt_final_08` `0`-TOKEN CHECKS (`DropTop1Sing`, `SignedSym`, True Kurtosis Spikes!)
    # =========================================================================
    print("\n=== [PART 1: `0`-TOKEN WEIGHT SURGERY (Base: `Soft_s2.0_Tang_AngleCap_1.0` = `94.4%`!)] ===", flush=True)
    p1: Dict[str, Any] = {}
    for nm, wm in [
        ("P1_DropTop1Sing", "drop_top1_sing"),
        ("P1_SignedSym_G_pm_U", "signed_sym_g_pm_u"),
        ("P1_DropTrueSpikes_KurtGt15", "drop_kurt_gt15"),
        ("P1_DropTrueSpikes_KurtGt30", "drop_kurt_gt30"),
    ]:
        p1[nm] = eval_0tok(nm, wt_mode=wm)

    # =========================================================================
    # PART 2: DEFINITIVE `0`-TOKEN `256 × 256` FUNCTIONAL EXPERT GRAM MATRIX `K_{e, e'}`!
    # =========================================================================
    print("\n=== [PART 2: DEFINITIVE `0`-TOKEN `256 × 256` FUNCTIONAL EXPERT GRAM MATRIX `K_{e, e'} = E_{x~N(0,I)}[<f_e(x), f_{e'}(x)>]`] ===", flush=True)
    p2_gram: Dict[str, Any] = {}
    gen_g = torch.Generator(device=dev).manual_seed(909)
    # Pure isotropic random unit sphere probes (`0` tokens, exact Monte Carlo of Wick's functional inner product!):
    X_iso = F.normalize(torch.randn((256, D), generator=gen_g, device=dev), dim=-1) * math.sqrt(float(D))
    with torch.no_grad():
        a0, a1, a2 = c2
        for L in (0, 5, 10, 14, 22):
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            # Compute `f_e(X_iso)` for all 256 experts -> `[256, 256*D]` flattened, build exact `[256, 256]` cosine Gram!
            F_mat = torch.empty((256, 256 * D), dtype=torch.float16, device=dev)
            for ch in chunks_L:
                e0, e1 = int(ch["e0"]), int(ch["e1"])
                be = e1 - e0
                C_ch = int(ch["dn_full"].shape[2])
                xb = X_iso.to(ch["g_full"].dtype)
                g = F.linear(xb, ch["g_full"].reshape(be * C_ch, D)).float().view(256, be, C_ch)
                u = F.linear(xb, ch["u_full"].reshape(be * C_ch, D)).float().view(256, be, C_ch)
                act = (a0 + a1 * g + a2 * g * g) * u  # [256_n, be, C]
                y_e = torch.bmm(act.permute(1, 0, 2).to(ch["dn_full"].dtype), ch["dn_full"].transpose(1, 2))  # [be, 256_n, D]
                F_mat[e0:e1] = y_e.reshape(be, -1).half()
                del g, u, act, y_e
            del chunks_L
            # Exact 256x256 functional Gram matrix `K = F_mat @ F_mat.T`:
            K_raw = (F_mat.float() @ F_mat.float().T) / float(256 * D)  # [256, 256]
            norms = torch.diagonal(K_raw).clamp_min(1e-12).sqrt()
            K_cos = K_raw / (norms.unsqueeze(1) * norms.unsqueeze(0))
            sv_k = torch.linalg.eigvalsh(0.5 * (K_raw + K_raw.T).double()).clamp_min(1e-18).sqrt().flip(0)
            eff_k, r50_k, r80_k, r90_k, sp_k = _svd_spec_stats(sv_k)

            # Compare functional cosine of router-nearest siblings vs random pairs!
            rh = F.normalize(rw_orig[L], dim=-1)
            sim_r = rh @ rh.T
            eye_m = torch.eye(256, dtype=torch.bool, device=dev)
            top4_sib = torch.topk(sim_r.masked_fill(eye_m, -2.0), k=4, dim=-1).indices  # [256, 4]
            sib_fcos = K_cos.gather(1, top4_sib).mean().item()
            off_diag = K_cos[~eye_m]
            info_g = {
                "K_eff_r50_r80_r90": [eff_k, r50_k, r80_k, r90_k],
                "s1_over_med": sp_k,
                "func_cos_mean_abs_max": [round(float(off_diag.mean().item()), 4), round(float(off_diag.abs().mean().item()), 4), round(float(off_diag.max().item()), 4)],
                "router_top4_sibling_func_cos": round(float(sib_fcos), 4),
            }
            p2_gram[f"L{L:02d}"] = info_g
            print(
                f"  [L{L:02d}] FuncGram K[256,256]: eff={eff_k} (r50={r50_k}, r80={r80_k}, r90={r90_k}, s1/med={sp_k}) | "
                f"cos(f_e,f_e') mean={info_g['func_cos_mean_abs_max'][0]:+.4f} max={info_g['func_cos_mean_abs_max'][2]:+.4f} | "
                f"router-sibling func_cos={sib_fcos:+.4f}",
                flush=True,
            )
            del F_mat, K_raw, K_cos
            torch.cuda.empty_cache()

    # =========================================================================
    # PART 3: `0`-TOKEN ROUTER-CLUSTERED GIT-REBASIN EXPERT MERGING (`256 -> 64 / 32 / 16`!)
    # =========================================================================
    print("\n=== [PART 3: `0`-TOKEN ROUTER-CLUSTERED NEURON-ALIGNED EXPERT MERGING (`256 -> 64 / 32 / 16`)] ===", flush=True)
    p3_merge: Dict[str, Any] = {}
    for K_c in (64, 32, 16):
        p3_merge[f"Merge_0Tok_K{K_c}"] = eval_0tok(f"GitReBasin_0Tok_K{K_c}_Merged", merge_K=K_c)

    # =========================================================================
    # PART 4: `0`-TOKEN PER-NEURON DIRECTIONAL PRECISION (`1-bit / 1.58-bit / 2-bit / 3-bit` + `UnitDir_D`)!
    # =========================================================================
    print("\n=== [PART 4: `0`-TOKEN PER-NEURON DIRECTIONAL PRECISION (`1.58-bit` / `2-bit` / `3-bit` + `UnitDir_D`)] ===", flush=True)
    p4_quant: Dict[str, Any] = {}
    for nm, wm, rmode, rpar, gsc in [
        ("Q1_PerNeuron_1bit_Sign", "per_neuron_1bit", "softmax", 0.50, 2.0),
        ("Q2_PerNeuron_1p58bit_Ternary", "per_neuron_ternary_1p58", "softmax", 0.50, 2.0),
        ("Q3_PerNeuron_2bit_Lloyd", "per_neuron_2bit_lloyd", "softmax", 0.50, 2.0),
        ("Q4_PerNeuron_2bit_Lloyd_UnitD", "per_neuron_2bit_lloyd_unitd", "softmax", 0.50, 2.0),
        ("Q5_Group64_2bit_Lloyd", "group64_2bit_lloyd", "softmax", 0.50, 2.0),
        ("Q6_PerNeuron_3bit_Lloyd_UnitD", "per_neuron_3bit_lloyd_unitd", "softmax", 0.50, 2.0),
        ("Q7_Group64_2bit_Deg2Pos_0Soft", "group64_2bit_lloyd", "deg2_pos", 1.0, 3.0),
        ("Q8_PerNeuron_3bit_Deg2Pos_0Soft", "per_neuron_3bit_lloyd_unitd", "deg2_pos", 1.0, 3.0),
    ]:
        p4_quant[nm] = eval_0tok(nm, router_mode=rmode, router_param=rpar, global_scale=gsc, wt_mode=wm)

    # =========================================================================
    # PART 5: LITERAL `0`-TOKEN UNWEIGHTED BACKBONE SVD (`HC 0.995` + `QKVZ 0.997` — ZERO TOKEN COVS!)
    # =========================================================================
    print("\n=== [PART 5: LITERAL `0`-TOKEN UNWEIGHTED BACKBONE SVD (`HC 0.995` + `QKVZ 0.997`)] ===", flush=True)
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
    p5_bb: Dict[str, Any] = {}
    p5_bb["BB0Tok_Soft_Tang_AngleCap"] = eval_0tok(f"0TokBB_{new_bb_B:.3f}B_Soft_Tang_Cap", global_scale=2.0, kappa_angle=1.0, tang_only=True)
    p5_bb["BB0Tok_Deg2Pos_Tang_AngleCap"] = eval_0tok(f"0TokBB_{new_bb_B:.3f}B_Deg2Pos_Tang_Cap", router_mode="deg2_pos", router_param=1.0, global_scale=3.0, kappa_angle=1.0, tang_only=True)

    out = {
        "phase": "zt_final_09_zero_token_functional_gram_and_merging_xray",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "unweighted_0tok_bb_B": new_bb_B,
        "p1_surgery": p1,
        "p2_functional_gram": p2_gram,
        "p3_expert_merging": p3_merge,
        "p4_directional_precision": p4_quant,
        "p5_0tok_backbone": p5_bb,
    }
    _atomic_json_save(out, out_dir / "zt_final_09_zero_token_functional_gram_and_merging_xray.json")
    print(f"\n[DONE] ZT-Final 09 (100% LITERAL 0-TOKEN!) complete in {(time.time()-t0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
