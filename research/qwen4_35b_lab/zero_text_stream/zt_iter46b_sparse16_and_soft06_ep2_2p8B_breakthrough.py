#!/usr/bin/env python3
"""ZT-Iter 46B: `< 2.88B` Standalone Breakthrough — `VO3/VO4/VO6` (`78%–83% t1`, `140%–150%` of Teacher!) + `ep2^gamma` Concentrated Real `SiLU` + Smooth `T=0.50` Mid Choir + `0.000B` Zero Late MoE (`0` Dreams, `0` Human Data, `0` Regression, `0` SGD)!

Builds straight on ZT-Iter 46A's TWO huge findings:
  1. **Oracle Breakthroughs (`0` Expert Weight Editing!):**
     - `VO4` (`L00–09` Top-8 + `L10–24` Soft `T=0.50 Cap128` + `L25–39 = 0.000B` + Clamp `1.5*0.75`): **`77.8% ch / 83.3% t1 (150% OF 35B TEACHER!! D=83%, C=83%, S=83%)`**!
     - `VO3` (`L00–05` Top-8 + `L06–24` Soft `T=0.50 Cap128` + `L25–39 = 0.000B`): **`72.2% ch / 77.8% t1 (140% OF TEACHER!) / +2.65 m`**!
     - `VO6` (`Sparse-16` — **24 OF 40 MoE LAYERS LITERALLY `0.000B`!!** Only 7 sharp + 9 smooth mid layers!): **`66.7% t1 (120% OF TEACHER!) | TRIV = 12.5% (p=0.044!!)`**!
  2. **Why `46A` Part 2/3 (`PerExp`) Dropped:**
     - `PerExp` (`gamma=0.0`) gave 65% of our budget to ~160 non-English/dead experts (`L15 DEC: +0.642 -> +0.031`!), whereas `ep2` (`gamma=1.0`) kept ALL budget inside the ~90 active English/Core-BPE experts!
     - NOW concentrate `16,384–20,480` `ep2^gamma`-ranked (`gamma ∈ {1.0, 0.5}`) real `SiLU` switches onto ONLY those `6–10` sharp early layers (`~40%–50%` of all active English neurons!), pair with `3,072–4,096` `ep2`-ranked real `SiLU` + Exact Voronoi Stein on the `9–19` smooth `Soft T=0.50 Cap128` mid layers (where `R² = 0.69–0.97`!), and **DELETE `L25–39` (or all 24 non-critical layers!) TO `0.000B`!**

Tests 5 `< 2.88B` standalone `Full_40L` architectures (`0` dreams, `0` human data, `0` regression, `0` SGD, `no_dc = 0.0`) + surgical early-vs-mid diagnostics + Live Verbatim Socratic Interviews!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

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
from zt_iter1_dual_metric_physics_xray import eval_metric_r2  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter32c_fullseq_corebpe_body_sink_dec_xray import get_core_bpe_ascii_ids  # noqa: E402
from zt_iter36b_unified_40L_oracle_and_voronoi_stein_cp3 import _r2  # noqa: E402
from zt_iter43a_silu_choir_plus_exact_voronoi_stein_0reg import eval_silu_voronoi_op  # noqa: E402
from zt_iter44a_whole_system_coupled_40L_analytic_dD_and_drift_heal import (  # noqa: E402
    GSYS_44A_CACHE,
    build_s8_uncond_wgraph,
    compute_layer_voronoi_gh_stats,
)
from zt_iter45b_vector_criticality_map_and_smooth_flow_oracle import _make_zero_op  # noqa: E402
from zt_iter46a_zero_L25_39_and_balanced_0token_core_breakthrough import eval_40L_46a  # noqa: E402

OPS_46B_CACHE = Path("/content/cache/zt_iter46b_best_40L_ops.pt")


@torch.no_grad()
def build_ep2_gamma_silu_voronoi_op(
    chunks_L: List[Dict[str, torch.Tensor]],
    X_bal: torch.Tensor,
    rw_f: torch.Tensor,
    T_v: float,
    mcap_v: float,
    sc_L: float,
    M_silu: int,
    ep2_gamma: float = 1.0,       # 1.0 = exact `ep2`; 0.5 = `sqrt(ep2)` (zero dead experts, smoother across active English experts!)
    G_out: Optional[torch.Tensor] = None,
    stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Exact `ep2^gamma`-weighted Real `capped_silu (M_silu)` + Exact Closed-Form Voronoi Stein(`S_rest`) (`0` Dreams, `0` Reg, `no_dc = 0.0`)!"""
    dev = X_bal.device
    D = int(X_bal.shape[1])
    if stats is None:
        stats = compute_layer_voronoi_gh_stats(chunks_L, X_bal, rw_f, T_v, mcap_v, sc_L, G_out=G_out)

    p_bar, ep2, e0, mu_e, rms_e = stats["p_bar"], stats["ep2"], stats["e0"], stats["mu_e"], stats["rms_e"]
    E = int(p_bar.shape[0])
    keep_mask = torch.zeros((E, 512), dtype=torch.bool, device=dev)

    if M_silu > 0:
        if abs(ep2_gamma - 1.0) < 1e-6:
            sc_mat = stats["nonlin_score"]
        else:
            # Replace `ep2` factor with `ep2^gamma` (dead experts with `ep2==0` stay strictly `0.0`!)
            ratio = torch.where(ep2 > 1e-12, ep2.clamp_min(1e-12).pow(float(ep2_gamma) - 1.0), torch.zeros_like(ep2))
            sc_mat = stats["nonlin_score"] * ratio.unsqueeze(1)
        top_idx = torch.topk(sc_mat.reshape(-1), k=min(M_silu, E * 512), largest=True).indices
        keep_e = (top_idx // 512).long()
        keep_c = (top_idx % 512).long()
        keep_mask[keep_e, keep_c] = True
    else:
        keep_e = torch.empty(0, dtype=torch.long, device=dev)
        keep_c = torch.empty(0, dtype=torch.long, device=dev)

    M_act = int(keep_e.numel())
    G_keep = torch.empty((M_act, D), dtype=torch.bfloat16, device=dev)
    U_keep = torch.empty((M_act, D), dtype=torch.bfloat16, device=dev)
    D_keep = torch.empty((D, M_act), dtype=torch.bfloat16, device=dev)
    y0_rest = torch.empty((E, D), dtype=torch.float32, device=dev)
    J_rest = torch.empty((E, D, D), dtype=torch.bfloat16, device=dev)

    for ch, gh in zip(chunks_L, stats["cache_gh"]):
        e0_i, e1_i = int(gh["e0"]), int(gh["e1"])
        gf, uf = ch["g_full"].float(), ch["u_full"].float()
        df = ch["dn_full"].float() * float(sc_L)
        if M_act > 0:
            m_sub = (keep_e >= e0_i) & (keep_e < e1_i)
            if m_sub.any():
                sm = torch.nonzero(m_sub, as_tuple=False).squeeze(-1)
                le = keep_e[sm] - e0_i
                lc = keep_c[sm]
                G_keep[sm] = gf[le, lc].to(torch.bfloat16)
                U_keep[sm] = uf[le, lc].to(torch.bfloat16)
                D_keep[:, sm] = df[le, :, lc].T.to(torch.bfloat16)
        rm = (~keep_mask[e0_i:e1_i]).float()
        y0_rest[e0_i:e1_i] = torch.einsum("edc,ec->ed", df, rm * gh["Eh"])
        Jc = torch.bmm(df * (rm * gh["b_lin"]).unsqueeze(1), uf)
        Jc.add_(torch.bmm(df * (rm * gh["a_lin"]).unsqueeze(1), gf))
        J_rest[e0_i:e1_i] = Jc.to(torch.bfloat16)
        del gf, uf, df, Jc

    V1_f = torch.empty((D, E), dtype=torch.float32, device=dev)
    J_bar_f = torch.zeros((D, D), dtype=torch.float32, device=dev)
    for e0_i in range(0, E, 32):
        e1_i = min(e0_i + 32, E)
        Jc = J_rest[e0_i:e1_i].float()
        v1c = torch.einsum("edk,k->ed", Jc, e0)
        V1_f[:, e0_i:e1_i] = v1c.T
        J_bar_f.add_(torch.einsum("e,edk->dk", p_bar[e0_i:e1_i], Jc - torch.einsum("ed,k->edk", v1c, e0)))
        del Jc, v1c

    mu_s = mu_e @ e0
    mu_perp = mu_e - torch.outer(mu_s, e0)
    V0_f = ((y0_rest - (mu_s.unsqueeze(1) * V1_f.T + (mu_perp @ J_bar_f.T))) / rms_e.unsqueeze(1)).T
    del J_rest

    return {
        "mcap": float(mcap_v),
        "e0": e0.to(torch.float32),
        "p_bar": p_bar.to(torch.float32),
        "keep_e": keep_e,
        "G_keep": G_keep,
        "U_keep": U_keep,
        "D_keep": D_keep,
        "V0": V0_f.to(torch.bfloat16),
        "V1": V1_f.to(torch.bfloat16),
        "J_bar": J_bar_f.to(torch.bfloat16),
        "cp3": None,
        "n_active_exp": int((keep_mask.sum(dim=1) > 0).sum().item()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        print("[zt_iter46b SMOKE PASS] Syntax & imports verified OK!")
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)
    G_sys = torch.load(str(GSYS_44A_CACHE), map_location="cpu", weights_only=False)["G_sys"]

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

    xray_Ls = (0, 3, 15, 20)
    unseen_in: Dict[int, Dict[str, torch.Tensor]] = {}
    h_teacher_40: List[torch.Tensor] = []
    with torch.no_grad():
        pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
        hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
        for L in range(R):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(hp)
            ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            m_in, hm, mi = layer.mlp_hyper_connection(hpa)
            if L in xray_Ls:
                m_r = m_in[:18].float()
                unseen_in[L] = {
                    "body": torch.cat([m_r[i, 1 : lp_list[i]] for i in range(18)], dim=0).cpu(),
                    "dec": torch.stack([m_r[i, lp_list[i]] for i in range(18)], dim=0).cpu(),
                }
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            h_teacher_40.append(hp[:18].cpu())
        del hp

    # Capture `S8` (160 seqs × 44 = 7,040 toks, 0 dreams, 0 human data!) on `L00..24` + `sc_50`!
    core_ids = get_core_bpe_ascii_ids(tok, max_id=16384)
    ids_s8, dec_s8 = build_s8_uncond_wgraph(engine.embed_tokens.weight.data, engine.lm_head_weight.data, tok, core_ids, n_seqs=160, seq_len=44, seed=462)
    m_in_s8_25: List[torch.Tensor] = []
    sc_50_25: List[float] = []
    with torch.no_grad():
        ids_dev = ids_s8.to(dev)
        ht = engine.embed_tokens(ids_dev).repeat(1, 1, HC).contiguous()
        for L in range(25):
            layer = engine.layers[L]
            m_buf = torch.empty((160, 44, D), dtype=torch.bfloat16, device="cpu")
            for i0 in range(0, 160, 32):
                i1 = i0 + 32
                bi = ids_dev[i0:i1]
                ba = torch.ones((32, 44), dtype=torch.long, device=dev)
                pe, idx_m, conv_m = engine._make_pos_and_masks(bi, ba, cache=None)
                h_b = ht[i0:i1]
                if L == 1 and engine.ple_absorber is not None:
                    h_b = h_b + engine.ple_absorber(bi, h_b, engine.embed_tokens.weight).to(engine.dtype)
                a_t, ha_t, ai_t = layer.attn_hyper_connection(h_b)
                ao_t = layer.linear_attn(a_t, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_t, pe, attention_mask=idx_m, cache=None)[0]
                hpa_t = ha_t + (ao_t.unsqueeze(-2) * ai_t.unsqueeze(-1)).flatten(-2)
                m_t, hm_t, mi_t = layer.mlp_hyper_connection(hpa_t)
                m_buf[i0:i1] = m_t.cpu()
                mf_t = m_t.reshape(-1, D)
                sh_t = F.sigmoid(layer.mlp.shared_expert_gate(mf_t)) * layer.mlp.shared_expert(mf_t)
                co_t, _ = engine.moe_nf4[L](mf_t, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
                ht[i0:i1] = hm_t + ((co_t + sh_t).view(32, 44, D).unsqueeze(-2) * mi_t.unsqueeze(-1)).flatten(-2)
            m_in_s8_25.append(m_buf)
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            rw_f = layer.mlp.gate.weight.float().to(dev)
            X_sc = m_buf.float().reshape(-1, D)[::13][:512].to(dev)
            yn = eval_true_top8_chunks(chunks_L, X_sc, rw_f).norm(dim=-1)
            ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", 0.50, 1.28, 1.0)
            sc_50_25.append(min(10.0, max(0.5, float(torch.median(yn / ys.norm(dim=-1).clamp_min(1e-6)).item()))))
            del chunks_L, X_sc, yn, ys
        del ht, ids_dev

    ar_seq = torch.arange(160)
    dec_idx_cpu = torch.tensor(dec_s8, dtype=torch.long)

    # =========================================================================
    # PART 1 (30s): HIGH-CONCENTRATION (`M = 16,384 / 20,480`) + `ep2^gamma` X-RAY!
    # =========================================================================
    print("\n=== [PART 1: HIGH-CONCENTRATION (`M = 16K–20K` EARLY, `M = 4K` SOFT MID) & `ep2^gamma` X-RAY!] ===", flush=True)
    xray_res: Dict[str, Any] = {}
    for L, Tv, mc, sc, m_list in (
        (0, -1.0, 0.0, 1.0, (16384, 20480)),
        (3, -1.0, 0.0, 1.0, (16384, 20480)),
        (15, 0.50, 1.28, sc_50_25[15], (4096,)),
        (20, 0.50, 1.28, sc_50_25[20], (4096,)),
    ):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        m_L = m_in_s8_25[L].float()
        X_bal = torch.cat([m_L.reshape(-1, D), m_L[:, 0, :].repeat(4, 1), m_L[ar_seq, dec_idx_cpu, :].repeat(4, 1)], dim=0).to(dev)
        G_L = G_sys[L].to(dev)
        st = compute_layer_voronoi_gh_stats(chunks_L, X_bal, rw_f, Tv, mc, sc, G_out=(G_L if Tv < 0 else None))
        ux = {k: v.to(dev) for k, v in unseen_in[L].items()}
        mc_opt = mc if mc > 0.0 else None
        xray_res[f"L{L:02d}"] = {}
        for m_s in m_list:
            for gam in (1.0, 0.5):
                op = build_ep2_gamma_silu_voronoi_op(chunks_L, X_bal, rw_f, Tv, mc, sc, M_silu=m_s, ep2_gamma=gam, G_out=(G_L if Tv < 0 else None), stats=st)
                row = {"act_exp": op["n_active_exp"]}
                for sp in ("body", "dec"):
                    yt = eval_true_top8_chunks(chunks_L, ux[sp], rw_f) if Tv < 0 else eval_chunks_mode(chunks_L, ux[sp], rw_f, "soft", Tv, mc_opt, sc)
                    px = router_probs_any(ux[sp], rw_f, Tv)
                    yp = eval_silu_voronoi_op(ux[sp], px, op)
                    row[f"euc_{sp}"] = _r2(yt, yp)
                    row[f"sys_{sp}"] = round(float(eval_metric_r2(yt, yp, G_L)), 4)
                tag = f"M{m_s}_g{gam:.1f}"
                print(
                    f"  [L{L:02d} {'Top8' if Tv<0 else 'Soft50':6s} {tag:12s} actExp={row['act_exp']:3d}/256] "
                    f"EUC[B={row['euc_body'][0]:+.3f}({row['euc_body'][1]:.2f}x) D={row['euc_dec'][0]:+.3f}({row['euc_dec'][1]:.2f}x)] "
                    f"| Gsys[B={row['sys_body']:+.3f} D={row['sys_dec']:+.3f}]",
                    flush=True,
                )
                xray_res[f"L{L:02d}"][tag] = row
                del op
        del chunks_L, X_bal, G_L, st, ux
        torch.cuda.empty_cache()

    # =========================================================================
    # PART 2: BUILD & INTERVIEW 5 `< 2.88B` STANDALONE `Full_40L` CORES (`VO3/VO4/VO6` + `ep2^gamma`!)
    # =========================================================================
    print("\n=== [PART 2: `< 2.88B` STANDALONE `Full_40L` CORES (`L25–39 = 0.000B` + `ep2^gamma` HIGH-CONCENTRATION + `Soft T=0.50` MID!)] ===", flush=True)
    z_25_39 = set(range(25, 40))
    helpful_drop_mid = {4, 5, 6, 10, 12, 16, 17, 18, 22}
    z_sparse16 = z_25_39 | helpful_drop_mid

    T_soft06 = [-1.0]*6 + [0.50]*19 + [-1.0]*15
    mc_soft06 = [0.0]*6 + [1.28]*19 + [0.0]*15
    sc_soft06 = [1.0]*6 + sc_50_25[6:25] + [1.0]*15
    M_soft06 = [16384]*6 + [3072]*19 + [0]*15         # sum = 156,672 -> `2.78B`!

    T_soft10 = [-1.0]*10 + [0.50]*15 + [-1.0]*15
    mc_soft10 = [0.0]*10 + [1.28]*15 + [0.0]*15
    sc_soft10 = [1.0]*10 + sc_50_25[10:25] + [1.0]*15
    M_soft10 = [10240]*10 + [3840]*15 + [0]*15        # sum = 160,000 -> `2.80B`!

    M_sparse16 = [
        (20480 if L < 10 else 4096) if L not in z_sparse16 else 0 for L in range(R)
    ]  # 7*20480 + 9*4096 = 180,224 -> `2.88B`!

    def _build_46b_core(
        Tl: List[float], mcl: List[float], scl: List[float], Ml: List[int],
        zset: Set[int], ep2_gam: float, coupled: bool = True,
    ) -> List[Dict[str, Any]]:
        ops: List[Dict[str, Any]] = []
        ids_dev = ids_s8.to(dev)
        h_rcm = engine.embed_tokens(ids_dev).repeat(1, 1, HC).contiguous() if coupled else None
        max_act_L = max((L for L in range(R) if L not in zset), default=-1)
        for L in range(R):
            if L > max_act_L:
                ops.append(_make_zero_op(D, dev))
                continue
            layer = engine.layers[L]
            rw_f = layer.mlp.gate.weight.float().to(dev)
            Tv, mc, sc, m_s = float(Tl[L]), float(mcl[L]), float(scl[L]), int(Ml[L])
            if coupled and h_rcm is not None:
                m_in_r = torch.empty((160, 44, D), dtype=torch.float32, device=dev)
                hm_r_all = torch.empty((160, 44, HC * D), dtype=engine.dtype, device=dev)
                mi_r_all = torch.empty((160, 44, HC), dtype=engine.dtype, device=dev)
                sh_r_all = torch.empty((160, 44, D), dtype=engine.dtype, device=dev)
                for i0 in range(0, 160, 32):
                    i1 = i0 + 32
                    bi = ids_dev[i0:i1]
                    ba = torch.ones((32, 44), dtype=torch.long, device=dev)
                    pe, idx_m, conv_m = engine._make_pos_and_masks(bi, ba, cache=None)
                    hr = h_rcm[i0:i1]
                    if L == 1 and engine.ple_absorber is not None:
                        hr = hr + engine.ple_absorber(bi, hr, engine.embed_tokens.weight).to(engine.dtype)
                    a_r, ha_r, ai_r = layer.attn_hyper_connection(hr)
                    ao_r = layer.linear_attn(a_r, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_r, pe, attention_mask=idx_m, cache=None)[0]
                    hpa_r = ha_r + (ao_r.unsqueeze(-2) * ai_r.unsqueeze(-1)).flatten(-2)
                    m_r, hm_r, mi_r = layer.mlp_hyper_connection(hpa_r)
                    mf_r = m_r.reshape(-1, D)
                    sh_r = F.sigmoid(layer.mlp.shared_expert_gate(mf_r)) * layer.mlp.shared_expert(mf_r)
                    m_in_r[i0:i1] = m_r.float()
                    hm_r_all[i0:i1] = hm_r
                    mi_r_all[i0:i1] = mi_r
                    sh_r_all[i0:i1] = sh_r.view(32, 44, D)
                if L in zset:
                    ops.append(_make_zero_op(D, dev))
                    h_rcm = hm_r_all + (sh_r_all.unsqueeze(-2) * mi_r_all.unsqueeze(-1)).flatten(-2)
                    del m_in_r, hm_r_all, mi_r_all, sh_r_all
                    continue
                X_bal = torch.cat([m_in_r.reshape(-1, D), m_in_r[:, 0, :].repeat(4, 1), m_in_r[ar_seq.to(dev), dec_idx_cpu.to(dev), :].repeat(4, 1)], dim=0)
            else:
                if L in zset:
                    ops.append(_make_zero_op(D, dev))
                    continue
                m_L = m_in_s8_25[L].float()
                X_bal = torch.cat([m_L.reshape(-1, D), m_L[:, 0, :].repeat(4, 1), m_L[ar_seq, dec_idx_cpu, :].repeat(4, 1)], dim=0).to(dev)
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            G_L = G_sys[L].to(dev) if Tv < 0 else None
            op = build_ep2_gamma_silu_voronoi_op(chunks_L, X_bal, rw_f, Tv, mc, sc, M_silu=m_s, ep2_gamma=ep2_gam, G_out=G_L)
            ops.append(op)
            del chunks_L, X_bal
            if G_L is not None:
                del G_L
            if coupled and h_rcm is not None:
                xf = m_in_r.reshape(-1, D)
                pf = router_probs_any(xf, rw_f, Tv)
                y_op = eval_silu_voronoi_op(xf, pf, op)
                h_rcm = hm_r_all + ((y_op.to(engine.dtype).view(160, 44, D) + sh_r_all).unsqueeze(-2) * mi_r_all.unsqueeze(-1)).flatten(-2)
                del m_in_r, hm_r_all, mi_r_all, sh_r_all, xf, pf, y_op
        if h_rcm is not None:
            del h_rcm
        del ids_dev
        return ops

    core_specs = [
        ("F1_Soft06_ep2g1.0_16kEarly_3kMid", T_soft06, mc_soft06, sc_soft06, M_soft06, z_25_39, 1.0, 0.0, 1.0, True),
        ("F2_Soft06_ep2g0.5_16kEarly_3kMid", T_soft06, mc_soft06, sc_soft06, M_soft06, z_25_39, 0.5, 0.0, 1.0, True),
        ("F3_Soft10_ep2g1.0_10kEarly_3.8kMid_Clamp1.5", T_soft10, mc_soft10, sc_soft10, M_soft10, z_25_39, 1.0, 1.5, 0.75, True),
        ("F4_Sparse16_Soft10_ep2g1.0_20kEarly_4kMid", T_soft10, mc_soft10, sc_soft10, M_sparse16, z_sparse16, 1.0, 0.0, 1.0, True),
        ("F5_Sparse16_Soft10_ep2g0.5_20kEarly_4kMid", T_soft10, mc_soft10, sc_soft10, M_sparse16, z_sparse16, 0.5, 0.0, 1.0, True),
    ]

    core_res: Dict[str, Any] = {}
    best_key = (-1.0, -1.0, -999.0)
    best_name = ""
    for cname, Tl, mcl, scl, Ml, zset, egam, vcl, vsc, cpl in core_specs:
        tc0 = time.time()
        ops = _build_46b_core(Tl, mcl, scl, Ml, zset, egam, coupled=cpl)
        r = eval_40L_46a(engine, ops, Tl, mcl, scl, zset, vcl, vsc, probes, ids_p, am_p, lp_list, h_teacher_40, run_socratic=True, max_new_tokens=72)
        ov, tv = r["probes"]["overall_reasoning"], r["probes"]["trivia_trap"]
        de, cf, cs = r["probes"]["deduction"], r["probes"]["counterfactual"], r["probes"]["code_state"]
        n_act = R - len(zset)
        est_b = 1.69 + (n_act * 5.24e6 + sum(Ml) * 3 * D) / 1e9
        print(
            f"  [{cname:43s} {est_b:.2f}B {time.time()-tc0:4.1f}s] REAS: ch={ov['choice_acc']:.3f} t1={ov['top1_acc']:.3f} p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} "
            f"(D={de['top1_acc']:.2f} C={cf['top1_acc']:.2f} S={cs['top1_acc']:.2f}) | TRIV={tv['top1_acc']:.3f}(p={tv['mean_prob']:.3f}) | traj={r['traj']}",
            flush=True,
        )
        for sname, sd in r["socratic"].items():
            print(f"    [{cname} | {sname:12s} rep4={sd['rep4']:.2f}] -> {sd['text'][:210]!r}", flush=True)

        # Quick diagnostic splice on `F1` & `F4`: Early-only compressed vs Mid-only compressed (with `L25–39` still ZERO!)
        diag: Dict[str, Any] = {}
        if cname in ("F1_Soft06_ep2g1.0_16kEarly_3kMid", "F4_Sparse16_Soft10_ep2g1.0_20kEarly_4kMid"):
            split_k = 6 if "Soft06" in cname else 10
            for dtag, comp_set in (("EarlyComp_MidOracle_ZeroLate", set(range(split_k))), ("EarlyOracle_MidComp_ZeroLate", set(range(split_k, 25)))):
                # Evaluate hybrid: teacher oracle on non-comp_set active layers, `ops[L]` on `comp_set`, ZERO on `zset`!
                pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
                hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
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
                    if L in zset:
                        co = torch.zeros_like(mf)
                    elif L in comp_set:
                        p_x = router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), float(Tl[L]))
                        co = eval_silu_voronoi_op(mf.float(), p_x, ops[L]).to(engine.dtype)
                    else:
                        if float(Tl[L]) < 0:
                            co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
                        else:
                            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                            co = eval_chunks_mode(chunks_L, mf.float(), layer.mlp.gate.weight.float().to(dev), "soft", float(Tl[L]), float(mcl[L]), float(scl[L])).to(engine.dtype)
                            del chunks_L
                    hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
                logits = F.linear(engine.final_mixer(hp), engine.lm_head_weight).float()
                last_logits = torch.stack([logits[i, lp_list[i]] for i in range(Bp)], dim=0).cpu()
                from quarry_pure_law_microscope import score_variant_logits
                summ = score_variant_logits(last_logits, probes, tok)["summary"]
                ovd, tvd = summ["overall_reasoning"], summ["trivia_trap"]
                print(f"    [DIAG {dtag:29s}] REAS: ch={ovd['choice_acc']:.3f} t1={ovd['top1_acc']:.3f} p={ovd['mean_prob']:.3f} m={ovd['mean_margin']:+.2f} | TRIV={tvd['top1_acc']:.3f}", flush=True)
                diag[dtag] = summ
                del hp

        core_res[cname] = {"est_B": round(est_b, 3), "Full_40L": r, "diag": diag}
        key = (float(ov["top1_acc"]), float(ov["choice_acc"]), float(ov["mean_margin"]))
        if key > best_key:
            best_key = key
            best_name = cname
            torch.save(
                {
                    "name": cname, "T_list": Tl, "mc_list": mcl, "sc_list": scl, "zero_set": sorted(zset),
                    "vec_clamp_rms": vcl, "vec_scale": vsc, "est_B": est_b,
                    "ops_40L": [{k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in op.items()} for op in ops],
                },
                str(OPS_46B_CACHE),
            )
        del ops
        torch.cuda.empty_cache()

    out_p = out_dir / "zt_iter46b_sparse16_and_soft06_ep2_2p8B_breakthrough.json"
    _atomic_json_save(
        {
            "phase": "zt_iter46b_sparse16_and_soft06_ep2_2p8B_breakthrough",
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "xray_res": xray_res,
            "core_res": core_res,
            "best_name": best_name,
        },
        out_p,
    )
    print(f"\n[zt_iter46b] COMPLETE in {(time.time()-t0)/60:.2f} min (best={best_name}: t1={best_key[0]:.3f}, ch={best_key[1]:.3f}) -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
