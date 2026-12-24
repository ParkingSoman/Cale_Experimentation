#!/usr/bin/env python3
"""ZT-Iter 47A: Crack `L06–24` Mid Choir -> First `< 2.88B`, `0`-Dreaming, `0`-Regression, `Full_40L` Reasoning Core Breakthrough!

ZT-Iter 46B's surgical diagnostic just split the entire 40-layer problem wide open:
  - **`L00–05` COMPRESSED (`16K` `SiLU` + Voronoi Stein, `0` dreams, `0` reg!) + `L25–39` ZERO (`0.000B`)**
    ALREADY hit **`55.6% ch / 55.6% t1 (100.0% OF 35B TEACHER!) / p = 0.528 / m = +1.61 | TRIV = 12.5%`**!
  - **ONLY `L06–24` broke (`5.6% t1`, `L15 cos = 0.61`, `L24 cos = 0.40`)!**

Why did `L06–24` break in `46B` when `43B` (`S7a`) got `L15 = 0.84, L19 = 0.74 (38.9% t1)`?
  1. **`S8` Template Bug:** `80%` of `S8` dropped Qwen4's `<|im_start|>system\nReasoning effort is set to off.<|im_end|>`
     and `<think></think>` chat prefix — putting `L10–24` in the wrong mode (`L15 cos: 0.84 -> 0.61`)!
     **FIX (`S9_CleanChat_WGraph`):** `100%` keep the exact Qwen4 system + `<think></think>` template with SHORT (3–5 token)
     clean Core-BPE user turns (no 24-word garbled-user refusal!) + 30 Core-BPE assistant walk tokens (`0` dreams, `0` human data!).
  2. **`L06–09` Sharpness + `T` Plateau (`0.50 / 0.65 / 0.80 / 1.00`) + `VorCP3`:**
     Tests the exact layer-by-layer `L06..24` `R²` autopsy (`S8` vs `S9_CleanChat`, `coupled=False` vs `True`),
     the wide smooth temperature plateau on `L10–24` with `L25–39 = 0.000B`, AND adds closed-form `VorCP3 (M_cp3 = 1,024)`
     (only `+0.04B` across `L10–24`!) so per-expert Jacobian shifts `(p_e - p_bar_e)(J_e - J_bar) x_perp` are preserved!

Judged strictly on `Full_40L` 26-probe (`ch / t1 / p / m`, `TRIV`) + Live Verbatim Socratic Dialogue (`Seating`, `Nerva`, `Python 7*2`, `Python [:-1]`, `Trivia`)!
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
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter31a_0text_highway_cov_and_isserlis_cp_4L import build_s3_vocab_wgraph_ids  # noqa: E402
from zt_iter31b_chat_highway_cov_and_cp_ceiling_4L import _chat_delimiter_ids  # noqa: E402
from zt_iter32c_fullseq_corebpe_body_sink_dec_xray import get_core_bpe_ascii_ids  # noqa: E402
from zt_iter36b_unified_40L_oracle_and_voronoi_stein_cp3 import _r2  # noqa: E402
from zt_iter37b_deg2_radial_and_ghw_40L_breakthrough import fit_voronoi_carrier_cp3_G  # noqa: E402
from zt_iter43a_silu_choir_plus_exact_voronoi_stein_0reg import eval_silu_voronoi_op  # noqa: E402
from zt_iter44a_whole_system_coupled_40L_analytic_dD_and_drift_heal import (  # noqa: E402
    GSYS_44A_CACHE,
    build_s8_uncond_wgraph,
    compute_layer_voronoi_gh_stats,
)
from zt_iter45b_vector_criticality_map_and_smooth_flow_oracle import _make_zero_op  # noqa: E402
from zt_iter46a_zero_L25_39_and_balanced_0token_core_breakthrough import eval_40L_46a  # noqa: E402

OPS_47A_CACHE = Path("/content/cache/zt_iter47a_best_40L_ops.pt")


@torch.no_grad()
def build_s9_clean_chat_wgraph(
    W_emb: torch.Tensor,
    W_lm: torch.Tensor,
    tok: Any,
    core_ids: List[int],
    n_seqs: int = 160,
    u_len: int = 4,
    a_len: int = 28,
    seed: int = 471,
) -> Tuple[torch.Tensor, int]:
    """100% Exact Qwen4 Chat Template (`system: Reasoning effort is set to off` + `<think></think>`) with SHORT (4-tok) clean Core-BPE user turn + 28-tok assistant walk (`0` dreams, `0` human data, ZERO 24-word garbled refusal!)."""
    pre_ids, mid_ids = _chat_delimiter_ids(tok)
    raw = build_s3_vocab_wgraph_ids(W_emb, W_lm, core_ids, pre_ids[0], n_seqs=n_seqs, seq_len=1 + u_len + a_len, top_k=32, seed=seed)
    pre_t = torch.tensor(pre_ids, dtype=torch.long).unsqueeze(0).expand(n_seqs, -1)
    mid_t = torch.tensor(mid_ids, dtype=torch.long).unsqueeze(0).expand(n_seqs, -1)
    ids = torch.cat([pre_t, raw[:, 1 : 1 + u_len], mid_t, raw[:, 1 + u_len : 1 + u_len + a_len]], dim=1)
    dec_pos = len(pre_ids) + u_len + len(mid_ids) - 1
    return ids, dec_pos


@torch.no_grad()
def build_silu_voronoi_cp3_op(
    chunks_L: List[Dict[str, torch.Tensor]],
    X_bal: torch.Tensor,
    rw_f: torch.Tensor,
    T_v: float,
    mcap_v: float,
    sc_L: float,
    M_silu: int,
    M_cp3: int = 0,
    ep2_gamma: float = 1.0,
    G_out: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """`Real capped_silu (M_silu, ep2^gamma) + Exact Voronoi Stein (V0, V1, J_bar + optional CP3(M_cp3))` (`0` Dreams, `0` Reg, `no_dc = 0.0`)!"""
    dev = X_bal.device
    N, D = int(X_bal.shape[0]), int(X_bal.shape[1])
    stats = compute_layer_voronoi_gh_stats(chunks_L, X_bal, rw_f, T_v, mcap_v, sc_L, G_out=G_out)
    P, p_bar, ep2, e0, mu_e, rms_e = stats["P"], stats["p_bar"], stats["ep2"], stats["e0"], stats["mu_e"], stats["rms_e"]
    E = int(p_bar.shape[0])

    keep_mask = torch.zeros((E, 512), dtype=torch.bool, device=dev)
    if M_silu > 0:
        if abs(ep2_gamma - 1.0) < 1e-6:
            sc_mat = stats["nonlin_score"]
        else:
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

    if M_cp3 > 0:
        Pc = P - p_bar.unsqueeze(0)
        C_p_c = 0.5 * ((Pc.T @ Pc) / float(N) + ((Pc.T @ Pc) / float(N)).T)
        P_perp = torch.eye(D, dtype=torch.float32, device=dev) - torch.outer(e0, e0)
        Sig_wp = 0.5 * (P_perp @ stats["Sig_within"] @ P_perp + (P_perp @ stats["Sig_within"] @ P_perp).T)
        st_rest = {
            "y0_all": y0_rest, "J_all": J_rest, "mu_e": mu_e, "rms_e": rms_e,
            "p_bar": p_bar, "C_p_c": C_p_c, "e0": e0, "Sig_within_p": Sig_wp,
        }
        cp3 = fit_voronoi_carrier_cp3_G(st_rest, G_out, M=M_cp3, n_sweeps=6)
        V1_f = cp3["V1"].float()
        J_bar_f = cp3["J_bar"].float()
    else:
        V1_f = torch.empty((D, E), dtype=torch.float32, device=dev)
        J_bar_f = torch.zeros((D, D), dtype=torch.float32, device=dev)
        for e0_i in range(0, E, 32):
            e1_i = min(e0_i + 32, E)
            Jc = J_rest[e0_i:e1_i].float()
            v1c = torch.einsum("edk,k->ed", Jc, e0)
            V1_f[:, e0_i:e1_i] = v1c.T
            J_bar_f.add_(torch.einsum("e,edk->dk", p_bar[e0_i:e1_i], Jc - torch.einsum("ed,k->edk", v1c, e0)))
            del Jc, v1c
        cp3 = None

    mu_s = mu_e @ e0
    mu_perp = mu_e - torch.outer(mu_s, e0)
    y_pred_mu = mu_s.unsqueeze(1) * V1_f.T + (mu_perp @ J_bar_f.T)
    if cp3 is not None:
        pc_e = torch.eye(E, dtype=torch.float32, device=dev) - p_bar.unsqueeze(0)
        y_pred_mu.add_(((pc_e @ cp3["R3"].float().T) * (mu_perp @ cp3["A3"].float().T)) @ cp3["D3"].float().T)
    V0_f = ((y0_rest - y_pred_mu) / rms_e.unsqueeze(1)).T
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
        "cp3": cp3,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        print("[zt_iter47a SMOKE PASS] Syntax & imports verified OK!")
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
            if L < 25:
                m_r = m_in[:18].float()
                unseen_in[L] = {
                    "sink": m_r[:, 0, :].cpu(),
                    "body": torch.cat([m_r[i, 1 : lp_list[i]] for i in range(18)], dim=0).cpu(),
                    "dec": torch.stack([m_r[i, lp_list[i]] for i in range(18)], dim=0).cpu(),
                }
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            h_teacher_40.append(hp[:18].cpu())
        del hp

    # Capture `S9_CleanChat_WGraph` (100% exact Qwen4 chat template + short 4-tok user turn, 0 dreams, 0 human data!)
    core_ids = get_core_bpe_ascii_ids(tok, max_id=16384)
    ids_s9, dec_s9 = build_s9_clean_chat_wgraph(engine.embed_tokens.weight.data, engine.lm_head_weight.data, tok, core_ids, n_seqs=160, u_len=4, a_len=28, seed=471)
    T_s9 = int(ids_s9.shape[1])
    print(f"  [S9_CleanChat sample 0] {tok.decode(ids_s9[0].tolist(), skip_special_tokens=False)[:150]!r}", flush=True)

    m_in_s9_25: List[torch.Tensor] = []
    sc_T_25: Dict[float, List[float]] = {0.50: [], 0.65: [], 0.85: [], 1.00: []}
    with torch.no_grad():
        ids_dev = ids_s9.to(dev)
        ht = engine.embed_tokens(ids_dev).repeat(1, 1, HC).contiguous()
        for L in range(25):
            layer = engine.layers[L]
            m_buf = torch.empty((160, T_s9, D), dtype=torch.bfloat16, device="cpu")
            for i0 in range(0, 160, 32):
                i1 = i0 + 32
                bi = ids_dev[i0:i1]
                ba = torch.ones((32, T_s9), dtype=torch.long, device=dev)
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
                ht[i0:i1] = hm_t + ((co_t + sh_t).view(32, T_s9, D).unsqueeze(-2) * mi_t.unsqueeze(-1)).flatten(-2)
            m_in_s9_25.append(m_buf)
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            rw_f = layer.mlp.gate.weight.float().to(dev)
            X_sc = m_buf.float().reshape(-1, D)[::13][:512].to(dev)
            yn = eval_true_top8_chunks(chunks_L, X_sc, rw_f).norm(dim=-1)
            for Tv in (0.50, 0.65, 0.85, 1.00):
                ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", Tv, 1.28, 1.0)
                sc_T_25[Tv].append(min(10.0, max(0.5, float(torch.median(yn / ys.norm(dim=-1).clamp_min(1e-6)).item()))))
            del chunks_L, X_sc, yn
        del ht, ids_dev

    # =========================================================================
    # PART 1 (30s): WIDE SMOOTH TEMPERATURE PLATEAU ON `L06–24` WITH `L25–39 = 0.000B` + PER-LAYER `L06..24` R² AUTOPSY!
    # =========================================================================
    print("\n=== [PART 1A: WIDE SMOOTH `T` PLATEAU ORACLE ON `L06–24` WITH `L25–39 = 0.000B`!] ===", flush=True)
    z_25_39 = set(range(25, 40))
    plateau_res: Dict[str, Any] = {}
    for Tv in (0.50, 0.65, 0.85, 1.00):
        Tl = [-1.0]*6 + [Tv]*19 + [-1.0]*15
        mcl = [0.0]*6 + [1.28]*19 + [0.0]*15
        scl = [1.0]*6 + sc_T_25[Tv][6:25] + [1.0]*15
        r = eval_40L_46a(engine, None, Tl, mcl, scl, z_25_39, 0.0, 1.0, probes, ids_p, am_p, lp_list, h_teacher_40, run_socratic=False)
        ov, tv = r["probes"]["overall_reasoning"], r["probes"]["trivia_trap"]
        de, cf, cs = r["probes"]["deduction"], r["probes"]["counterfactual"], r["probes"]["code_state"]
        print(
            f"  [Oracle L06-24 T={Tv:.2f} | Zero L25-39] REAS: ch={ov['choice_acc']:.3f} t1={ov['top1_acc']:.3f} p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} "
            f"(D={de['top1_acc']:.2f} C={cf['top1_acc']:.2f} S={cs['top1_acc']:.2f}) | TRIV={tv['top1_acc']:.3f}(p={tv['mean_prob']:.3f})",
            flush=True,
        )
        plateau_res[f"T{Tv:.2f}"] = r

    print("\n=== [PART 1B: EXACT LAYER-BY-LAYER `L06..24` R² AUTOPSY (`S9_CleanChat`, `T=0.65`, `M=3,072`, `VorLin` vs `VorCP3`)!] ===", flush=True)
    layer_autopsy: Dict[str, Any] = {}
    for L in range(6, 25):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        m_L = m_in_s9_25[L].float()
        X_bal = torch.cat([m_L.reshape(-1, D), m_L[:, 0, :].repeat(4, 1), m_L[:, dec_s9, :].repeat(4, 1)], dim=0).to(dev)
        sc = sc_T_25[0.65][L]
        ux = {k: v.to(dev) for k, v in unseen_in[L].items()}
        op_lin = build_silu_voronoi_cp3_op(chunks_L, X_bal, rw_f, 0.65, 1.28, sc, M_silu=3072, M_cp3=0)
        row = {"sc": round(sc, 2)}
        for sp in ("sink", "body", "dec"):
            yt = eval_chunks_mode(chunks_L, ux[sp], rw_f, "soft", 0.65, 1.28, sc)
            px = router_probs_any(ux[sp], rw_f, 0.65)
            yp = eval_silu_voronoi_op(ux[sp], px, op_lin)
            row[sp] = _r2(yt, yp)
        print(
            f"  [L{L:02d} T=0.65 sc={row['sc']:4.2f} M3072 VorLin] EUC: S={row['sink'][0]:+.3f}({row['sink'][1]:.2f}x) "
            f"B={row['body'][0]:+.3f}({row['body'][1]:.2f}x) D={row['dec'][0]:+.3f}({row['dec'][1]:.2f}x)",
            flush=True,
        )
        layer_autopsy[f"L{L:02d}"] = row
        del chunks_L, X_bal, ux, op_lin
    torch.cuda.empty_cache()

    # =========================================================================
    # PART 2: BUILD & INTERVIEW 6 `< 2.88B` STANDALONE `Full_40L` CORES (`S9_CleanChat` + `T=0.65/0.85` + `VorCP3` + `coupled=False vs True`!)
    # =========================================================================
    print("\n=== [PART 2: `< 2.88B` STANDALONE `Full_40L` CORES (`S9_CleanChat` + `T=0.65/0.85` + `VorCP3` + `L25–39 = 0.000B`!)] ===", flush=True)

    def _build_47a(
        Tl: List[float], mcl: List[float], scl: List[float], Ml: List[int], Mcp3_l: List[int],
        zset: Set[int], coupled: bool,
    ) -> List[Dict[str, Any]]:
        ops: List[Dict[str, Any]] = []
        ids_dev = ids_s9.to(dev)
        h_rcm = engine.embed_tokens(ids_dev).repeat(1, 1, HC).contiguous() if coupled else None
        max_act = max((L for L in range(R) if L not in zset), default=-1)
        for L in range(R):
            if L > max_act:
                ops.append(_make_zero_op(D, dev))
                continue
            layer = engine.layers[L]
            rw_f = layer.mlp.gate.weight.float().to(dev)
            Tv, mc, sc, m_s, m_c = float(Tl[L]), float(mcl[L]), float(scl[L]), int(Ml[L]), int(Mcp3_l[L])
            if coupled and h_rcm is not None:
                m_in_r = torch.empty((160, T_s9, D), dtype=torch.float32, device=dev)
                hm_r_all = torch.empty((160, T_s9, HC * D), dtype=engine.dtype, device=dev)
                mi_r_all = torch.empty((160, T_s9, HC), dtype=engine.dtype, device=dev)
                sh_r_all = torch.empty((160, T_s9, D), dtype=engine.dtype, device=dev)
                for i0 in range(0, 160, 32):
                    i1 = i0 + 32
                    bi = ids_dev[i0:i1]
                    ba = torch.ones((32, T_s9), dtype=torch.long, device=dev)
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
                    sh_r_all[i0:i1] = sh_r.view(32, T_s9, D)
                if L in zset:
                    ops.append(_make_zero_op(D, dev))
                    h_rcm = hm_r_all + (sh_r_all.unsqueeze(-2) * mi_r_all.unsqueeze(-1)).flatten(-2)
                    del m_in_r, hm_r_all, mi_r_all, sh_r_all
                    continue
                X_bal = torch.cat([m_in_r.reshape(-1, D), m_in_r[:, 0, :].repeat(4, 1), m_in_r[:, dec_s9, :].repeat(4, 1)], dim=0)
            else:
                if L in zset:
                    ops.append(_make_zero_op(D, dev))
                    continue
                m_L = m_in_s9_25[L].float()
                X_bal = torch.cat([m_L.reshape(-1, D), m_L[:, 0, :].repeat(4, 1), m_L[:, dec_s9, :].repeat(4, 1)], dim=0).to(dev)
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            G_L = G_sys[L].to(dev) if Tv < 0 else None
            op = build_silu_voronoi_cp3_op(chunks_L, X_bal, rw_f, Tv, mc, sc, M_silu=m_s, M_cp3=m_c, ep2_gamma=1.0, G_out=G_L)
            ops.append(op)
            del chunks_L, X_bal
            if G_L is not None:
                del G_L
            if coupled and h_rcm is not None:
                xf = m_in_r.reshape(-1, D)
                pf = router_probs_any(xf, rw_f, Tv)
                y_op = eval_silu_voronoi_op(xf, pf, op)
                h_rcm = hm_r_all + ((y_op.to(engine.dtype).view(160, T_s9, D) + sh_r_all).unsqueeze(-2) * mi_r_all.unsqueeze(-1)).flatten(-2)
                del m_in_r, hm_r_all, mi_r_all, sh_r_all, xf, pf, y_op
        if h_rcm is not None:
            del h_rcm
        del ids_dev
        return ops

    def _make_cfg(split_k: int, T_mid: float, m_early: int, m_mid: int, cp3_mid: int) -> Tuple[List[float], List[float], List[float], List[int], List[int]]:
        Tl = [-1.0]*split_k + [T_mid]*(25 - split_k) + [-1.0]*15
        mcl = [0.0]*split_k + [1.28]*(25 - split_k) + [0.0]*15
        scl = [1.0]*split_k + sc_T_25[T_mid][split_k:25] + [1.0]*15
        Ml = [m_early]*split_k + [m_mid]*(25 - split_k) + [0]*15
        Mcp3 = [0]*split_k + [cp3_mid]*(25 - split_k) + [0]*15
        return Tl, mcl, scl, Ml, Mcp3

    specs = [
        ("G1_S9_T065_L06_24_16kE_3kM_Uncoupled", *_make_cfg(6, 0.65, 16384, 3072, 0), z_25_39, False),
        ("G2_S9_T065_L06_24_16kE_3kM_Coupled",   *_make_cfg(6, 0.65, 16384, 3072, 0), z_25_39, True),
        ("G3_S9_T085_L06_24_16kE_3kM_Uncoupled", *_make_cfg(6, 0.85, 16384, 3072, 0), z_25_39, False),
        ("G4_S9_T100_L06_24_16kE_3kM_Uncoupled", *_make_cfg(6, 1.00, 16384, 3072, 0), z_25_39, False),
        ("G5_S9_T065_L06_24_15kE_2.5kM_CP3_1024", *_make_cfg(6, 0.65, 15360, 2560, 1024), z_25_39, False),
        ("G6_S9_T085_L10_24_10kE_3.5kM_CP3_1024", *_make_cfg(10, 0.85, 10240, 3584, 1024), z_25_39, False),
    ]

    core_res: Dict[str, Any] = {}
    best_key = (-1.0, -1.0, -999.0)
    best_name = ""
    for cname, Tl, mcl, scl, Ml, Mcp3_l, zset, cpl in specs:
        tc0 = time.time()
        ops = _build_47a(Tl, mcl, scl, Ml, Mcp3_l, zset, coupled=cpl)
        r = eval_40L_46a(engine, ops, Tl, mcl, scl, zset, 0.0, 1.0, probes, ids_p, am_p, lp_list, h_teacher_40, run_socratic=True, max_new_tokens=72)
        ov, tv = r["probes"]["overall_reasoning"], r["probes"]["trivia_trap"]
        de, cf, cs = r["probes"]["deduction"], r["probes"]["counterfactual"], r["probes"]["code_state"]
        n_act = R - len(zset)
        cp3_p = sum(m * (256 + 2 * D) for m in Mcp3_l)
        est_b = 1.69 + (n_act * 5.24e6 + sum(Ml) * 3 * D + cp3_p) / 1e9
        print(
            f"  [{cname:41s} {est_b:.2f}B {time.time()-tc0:4.1f}s] REAS: ch={ov['choice_acc']:.3f} t1={ov['top1_acc']:.3f} p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} "
            f"(D={de['top1_acc']:.2f} C={cf['top1_acc']:.2f} S={cs['top1_acc']:.2f}) | TRIV={tv['top1_acc']:.3f}(p={tv['mean_prob']:.3f}) | traj={r['traj']}",
            flush=True,
        )
        for sname, sd in r["socratic"].items():
            print(f"    [{cname} | {sname:12s} rep4={sd['rep4']:.2f}] -> {sd['text'][:210]!r}", flush=True)

        # Quick Early-vs-Mid diagnostic on G1, G3, G5:
        diag: Dict[str, Any] = {}
        if cname in ("G1_S9_T065_L06_24_16kE_3kM_Uncoupled", "G3_S9_T085_L06_24_16kE_3kM_Uncoupled", "G5_S9_T065_L06_24_15kE_2.5kM_CP3_1024"):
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
                elif L >= 6:
                    p_x = router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), float(Tl[L]))
                    co = eval_silu_voronoi_op(mf.float(), p_x, ops[L]).to(engine.dtype)
                else:
                    co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
                hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            logits = F.linear(engine.final_mixer(hp), engine.lm_head_weight).float()
            last_logits = torch.stack([logits[i, lp_list[i]] for i in range(Bp)], dim=0).cpu()
            summ = score_variant_logits(last_logits, probes, tok)["summary"]
            ovd, tvd = summ["overall_reasoning"], summ["trivia_trap"]
            print(f"    [DIAG MidComp_Only (L06-24 Comp, L00-05 Oracle, L25-39 ZERO)] REAS: ch={ovd['choice_acc']:.3f} t1={ovd['top1_acc']:.3f} p={ovd['mean_prob']:.3f} m={ovd['mean_margin']:+.2f} | TRIV={tvd['top1_acc']:.3f}", flush=True)
            diag["MidComp_Only"] = summ
            del hp

        core_res[cname] = {"est_B": round(est_b, 3), "Full_40L": r, "diag": diag}
        key = (float(ov["top1_acc"]), float(ov["choice_acc"]), float(ov["mean_margin"]))
        if key > best_key:
            best_key = key
            best_name = cname
            torch.save(
                {
                    "name": cname, "T_list": Tl, "mc_list": mcl, "sc_list": scl, "zero_set": sorted(zset), "est_B": est_b,
                    "ops_40L": [{k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in op.items()} for op in ops],
                },
                str(OPS_47A_CACHE),
            )
        del ops
        torch.cuda.empty_cache()

    out_p = out_dir / "zt_iter47a_crack_L06_24_mid_choir_and_full40L_breakthrough.json"
    _atomic_json_save(
        {
            "phase": "zt_iter47a_crack_L06_24_mid_choir_and_full40L_breakthrough",
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "plateau_res": plateau_res,
            "layer_autopsy": layer_autopsy,
            "core_res": core_res,
            "best_name": best_name,
        },
        out_p,
    )
    print(f"\n[zt_iter47a] COMPLETE in {(time.time()-t0)/60:.2f} min (best={best_name}: t1={best_key[0]:.3f}, ch={best_key[1]:.3f}) -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
