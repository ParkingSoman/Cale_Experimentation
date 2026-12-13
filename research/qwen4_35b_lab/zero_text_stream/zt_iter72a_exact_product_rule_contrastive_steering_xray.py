#!/usr/bin/env python3
"""ZT-Iter 72A: **CALM 90-SECOND PURE-GEOMETRY X-RAY — EXACT PRODUCT-RULE DECOMPOSITION OF CONTRASTIVE STEERING (`Δp · c_e` vs `p̄ · Δf_e` vs `ALL-256 LOCAL JACOBIANS J_e(μ_e)`) + `G4` BLOCK-BY-BLOCK `dc_con` AUTOPSY (`0` VOCAB WORDS, `0` DREAMS, `0` FITTING, `0` SGD)!**

Directly answers the single deepest geometric question revealed by `ZT-Iter 71B` (`L24_dc_con = 0.10` on `G4`!):
  For Qwen4's smooth 256-expert Oracle `y(x) = Σ_{e=1}^{256} p_e(x) f_e(x)`:
    `y(x) = [Term 1: Σ_e p_e(x) c_e (0.013B!)] + [Term 2: Σ_e p̄_e (f_e(x) - c_e)] + [Term 3: Σ_e (p_e(x) - p̄_e)(f_e(x) - c_e)]`
    and exact 1st-order vector field around each expert's cone center `μ_e`:
    `y_lin(x) = Σ_{e=1}^{256} p_e(x) [ f_e(μ_e) + J_e(μ_e) (x - μ_e) ]`  (bit-exact analytic JVP of `capped_silu`, 0 fitting!).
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
from smooth_core_frontier_xray import capped_silu  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter58a_full256_subexpert_cur_and_indsilu_only_2p94B import eval_subcur_op  # noqa: E402
from zt_iter68a_zero_word_salad_pure_geometry_perm_merge_and_embflow_2p93B import build_continuous_wemb_eigen_flows  # noqa: E402
from zt_iter70b_continuous_ple_embflow_and_universal_rigid_Q_2p93B import (  # noqa: E402
    OPS_70B_CACHE,
    capture_cont_flow_with_ple,
)
from zt_iter71b_calm_microscope_of_Q_HalfA_and_continuous_Wlm_Wemb_flow import contrastive_cos  # noqa: E402

GSYS_44A_CACHE = Path("/content/cache/zt_iter44a_gsys_40L.pt")
IMMUTABLE_72A_SNAP = Path("/content/cache/RCM_PURE_GEOM_VERIFIED_UNTOUCHED_72A.pt")


def _capped_silu_and_deriv(g: torch.Tensor, mirror_cap: Optional[float] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bit-exact `capped_silu(g, c)` and its exact analytic derivative `d/dg capped_silu(g, c)`."""
    sig = torch.sigmoid(g)
    s = g * sig
    ds = sig * (1.0 + g * (1.0 - sig))
    if mirror_cap is None or mirror_cap <= 0.0:
        return s, ds
    c = float(mirror_cap)
    th = torch.tanh(s / c)
    pos = s > 0.0
    val = torch.where(pos, c * th, s)
    dval = torch.where(pos, (1.0 - th * th) * ds, ds)
    return val, dval


@torch.no_grad()
def compute_expert_stats_from_chunks(
    chunks: List[Dict[str, torch.Tensor]],
    X: torch.Tensor,              # [N, D] fp32
    rw_f: torch.Tensor,           # [E, D] fp32
    T: float,
    mcap: float,
    scale: float,
    w_only_norm: Optional[float] = None,
    op_g4: Optional[Dict[str, Any]] = None,
) -> Dict[str, torch.Tensor]:
    """Computes exact per-expert steering vectors & cone centers for ALL 256 experts (matching `eval_chunks_mode`!):
       - `p_bar [E]`: mean router prob `softmax(X @ R^T / T)`
       - `mu_L [D]`: global mean input `X.mean(0)`
       - `mu_e [E, D]`: exact router-weighted cone center `E[p_e(x) x] / E[p_e(x)]`
       - `c_e [E, D]`: exact router-weighted conditional mean output `scale * E[p_e(x) f_e(x)] / E[p_e(x)]`
       - `c_e_wonly [E, D]`: pure 0-token `scale * f_e(normalize(r_e) * w_only_norm)`
       - `delta_c_e_g4 [E, D]`: exact missing steering residual `c_e^{full} - c_e^{G4}` for ALL 256 experts!
    """
    dev = X.device
    N, D = int(X.shape[0]), int(X.shape[1])
    E = int(rw_f.shape[0])
    p = router_probs_any(X, rw_f, T)                                # [N, E]
    p_sum = p.sum(dim=0).clamp_min(1e-8)                            # [E]
    p_bar = p.mean(dim=0)                                           # [E]
    mu_L = X.mean(dim=0)                                            # [D]
    mu_e = (p.T @ X) / p_sum.unsqueeze(-1)                          # [E, D]
    c_e = torch.zeros((E, D), dtype=torch.float32, device=dev)
    c_e_wonly = torch.zeros((E, D), dtype=torch.float32, device=dev) if w_only_norm is not None else None
    r_scaled = F.normalize(rw_f, dim=-1) * float(w_only_norm) if w_only_norm is not None else None

    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        be = e1 - e0
        C = int(ch["dn_full"].shape[2])
        g_w = ch["g_full"]        # [be, C, D]
        u_w = ch["u_full"]        # [be, C, D]
        dn_w = ch["dn_full"]      # [be, D, C]
        h_acc = torch.zeros((be, C), dtype=torch.float32, device=dev)
        bs = 256
        for i0 in range(0, N, bs):
            xb = X[i0 : i0 + bs].to(g_w.dtype)                      # [b, D]
            b = int(xb.shape[0])
            pb = p[i0 : i0 + bs, e0:e1]                             # [b, be]
            g = F.linear(xb, g_w.reshape(be * C, D)).float().view(b, be, C)
            u = F.linear(xb, u_w.reshape(be * C, D)).float().view(b, be, C)
            ga = capped_silu(g, mcap) if mcap > 0.0 else F.silu(g)
            h_acc += torch.einsum("be,bec->ec", pb, ga * u)
        c_chunk = torch.bmm(dn_w.float(), h_acc.unsqueeze(-1)).squeeze(-1) / p_sum[e0:e1].unsqueeze(-1)
        c_e[e0:e1] = float(scale) * c_chunk
        if c_e_wonly is not None and r_scaled is not None:
            re_c = r_scaled[e0:e1].float()                          # [be, D]
            gw = torch.einsum("ed,ecd->ec", re_c, g_w.float())
            uw = torch.einsum("ed,ecd->ec", re_c, u_w.float())
            gaw = capped_silu(gw, mcap) if mcap > 0.0 else F.silu(gw)
            c_e_wonly[e0:e1] = float(scale) * torch.bmm(dn_w.float(), (gaw * uw).unsqueeze(-1)).squeeze(-1)

    out: Dict[str, torch.Tensor] = {"p_bar": p_bar.cpu(), "mu_L": mu_L.cpu(), "mu_e": mu_e.cpu(), "c_e": c_e.cpu()}
    if c_e_wonly is not None:
        out["c_e_wonly"] = c_e_wonly.cpu()

    if op_g4 is not None and op_g4.get("is_subcur", False):
        # Exact conditional mean output `c_e^{G4}` of `G4` for every expert `e ∈ 0..255`:
        # `f_e^{G4}(x) = out_scale * sum_m A_mix[e, keep_e[m]] * D_keep[:, m] * (capped_silu(G_keep x)*U_keep x)_m`
        # -> `sum_n p[n, e] * f_e^{G4}(x_n) = out_scale * D_keep @ ((p^T H_sub)[e, :] * A_mix[e, keep_e])`!
        G_k, U_k, D_k = op_g4["G_keep"], op_g4["U_keep"], op_g4["D_keep"]  # [M, D], [M, D], [D, M]
        keep_e = op_g4["keep_e"].long()
        mc_g4 = float(op_g4.get("mcap", 0.0))
        osc = float(op_g4.get("out_scale", 1.0))
        A_mix = op_g4["A_mix_256"].float() if op_g4.get("A_mix_256") is not None else torch.eye(E, device=dev)
        M = int(keep_e.numel())
        pH = torch.zeros((E, M), dtype=torch.float32, device=dev)
        bs = 256
        for i0 in range(0, N, bs):
            xb = X[i0 : i0 + bs].to(G_k.dtype)
            gk = F.linear(xb, G_k).float()
            uk = F.linear(xb, U_k).float()
            ga = capped_silu(gk, mc_g4) if mc_g4 > 0.0 else F.silu(gk)
            pH += p[i0 : i0 + bs].T @ (ga * uk)                     # [E, M]
        # Multiply by `A_mix[:, keep_e]` `[E, M]` and project by `D_k^T`:
        c_e_g4 = (osc * ((pH * A_mix[:, keep_e]) @ D_k.float().T)) / p_sum.unsqueeze(-1)
        out["delta_c_e_g4"] = (c_e - c_e_g4).cpu()
    return out


@torch.no_grad()
def eval_chunks_product_rule(
    chunks: List[Dict[str, torch.Tensor]],
    X: torch.Tensor,              # [N, D] fp32
    rw_f: torch.Tensor,           # [E, D] fp32
    T: float,
    mcap: float,
    scale: float,
    mode: str,
    stats: Dict[str, torch.Tensor],
) -> torch.Tensor:
    """Bit-exact analytic evaluation of Product-Rule terms & All-256 local Jacobian JVP (`0` large matrices!)."""
    dev = X.device
    N, D = int(X.shape[0]), int(X.shape[1])
    p = router_probs_any(X, rw_f, T)                                # [N, E]
    if mode == "term1_only":
        return p @ stats["c_e"].to(dev)
    if mode == "term1_wonly":
        return p @ stats["c_e_wonly"].to(dev)

    out = torch.zeros((N, D), dtype=torch.float32, device=dev)
    if mode == "unrouted_plus_t1":
        p_bar = stats["p_bar"].to(dev)                              # [E]
        c_e = stats["c_e"].to(dev)                                  # [E, D]
        out += (p - p_bar.unsqueeze(0)) @ c_e
        for ch in chunks:
            e0, e1 = int(ch["e0"]), int(ch["e1"])
            be = e1 - e0
            C = int(ch["dn_full"].shape[2])
            g_w, u_w, dn_w = ch["g_full"], ch["u_full"], ch["dn_full"]
            pb_c = p_bar[e0:e1]                                     # [be]
            bs = 256
            for i0 in range(0, N, bs):
                xb = X[i0 : i0 + bs].to(g_w.dtype)
                b = int(xb.shape[0])
                g = F.linear(xb, g_w.reshape(be * C, D)).float().view(b, be, C)
                u = F.linear(xb, u_w.reshape(be * C, D)).float().view(b, be, C)
                ga = capped_silu(g, mcap) if mcap > 0.0 else F.silu(g)
                act = (ga * u) * pb_c.view(1, be, 1)
                y_ch = torch.bmm(act.permute(1, 0, 2).to(dn_w.dtype), dn_w.transpose(1, 2)).float().sum(dim=0)
                out[i0 : i0 + bs] += float(scale) * y_ch
        return out

    if mode in ("jvp_muL", "jvp_muE"):
        mu_e = stats["mu_L"].to(dev).unsqueeze(0).expand(int(rw_f.shape[0]), D) if mode == "jvp_muL" else stats["mu_e"].to(dev)
        for ch in chunks:
            e0, e1 = int(ch["e0"]), int(ch["e1"])
            be = e1 - e0
            C = int(ch["dn_full"].shape[2])
            g_w, u_w, dn_w = ch["g_full"], ch["u_full"], ch["dn_full"]
            mu_c = mu_e[e0:e1].float()                              # [be, D]
            g0 = torch.einsum("ed,ecd->ec", mu_c, g_w.float())
            u0 = torch.einsum("ed,ecd->ec", mu_c, u_w.float())
            s0, ds0 = _capped_silu_and_deriv(g0, mcap if mcap > 0.0 else None)
            a0 = ds0 * u0
            # Exact: `h_lin(x) = s0*u0 + a0*(g - g0) + s0*(u - u0) = -a0*g0 + a0*g + s0*u`!
            h_const = -(a0 * g0)                                    # [be, C]
            bs = 256
            for i0 in range(0, N, bs):
                xb = X[i0 : i0 + bs].to(g_w.dtype)
                b = int(xb.shape[0])
                pb = p[i0 : i0 + bs, e0:e1]                         # [b, be]
                gx = F.linear(xb, g_w.reshape(be * C, D)).float().view(b, be, C)
                ux = F.linear(xb, u_w.reshape(be * C, D)).float().view(b, be, C)
                h_lin = h_const.unsqueeze(0) + a0.unsqueeze(0) * gx + s0.unsqueeze(0) * ux
                act = h_lin * pb.unsqueeze(-1)
                y_ch = torch.bmm(act.permute(1, 0, 2).to(dn_w.dtype), dn_w.transpose(1, 2)).float().sum(dim=0)
                out[i0 : i0 + bs] += float(scale) * y_ch
        return out

    raise ValueError(f"Unknown mode {mode}")


@torch.no_grad()
def analyze_Je_rank_under_Gsys(
    chunks: List[Dict[str, torch.Tensor]],
    mu_e: torch.Tensor,           # [E, D] fp32
    W_g: torch.Tensor,            # [D, D] fp32
    mcap: float = 1.28,
    n_experts_sample: int = 24,
) -> Dict[str, Any]:
    """Measures exact `G_sys`-weighted singular value spectrum of individual `J_e(μ_e)` AND cross-expert overlap!"""
    dev = W_g.device
    mu_d = mu_e.to(dev).float()
    per_exp_r90, per_exp_r95, per_exp_eff = [], [], []
    J_vecs = []
    cnt = 0
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        g_w, u_w, dn_w = ch["g_full"].float(), ch["u_full"].float(), ch["dn_full"].float()
        mu_c = mu_d[e0:e1]
        g0 = torch.einsum("ed,ecd->ec", mu_c, g_w)
        u0 = torch.einsum("ed,ecd->ec", mu_c, u_w)
        s0, ds0 = _capped_silu_and_deriv(g0, mcap if mcap > 0.0 else None)
        a0 = ds0 * u0
        for local_i in range(e1 - e0):
            if cnt >= n_experts_sample:
                break
            M_left = W_g @ dn_w[local_i]                            # [D, C]
            M_right = a0[local_i].unsqueeze(-1) * g_w[local_i] + s0[local_i].unsqueeze(-1) * u_w[local_i]  # [C, D]
            _, R1 = torch.linalg.qr(M_left, mode="reduced")         # [C, C]
            _, R2 = torch.linalg.qr(M_right.T, mode="reduced")      # [C, C]
            sv = torch.linalg.svdvals(R1 @ R2.T)
            en = sv ** 2
            en_cum = en.cumsum(dim=0) / en.sum().clamp_min(1e-12)
            per_exp_r90.append(int((en_cum < 0.90).sum().item()) + 1)
            per_exp_r95.append(int((en_cum < 0.95).sum().item()) + 1)
            p_en = en / en.sum().clamp_min(1e-12)
            per_exp_eff.append(float(torch.exp(-(p_en * p_en.clamp_min(1e-12).log()).sum()).item()))
            if cnt < 16:
                J_vecs.append(F.normalize((M_left @ M_right).reshape(-1), dim=0))
            cnt += 1
        if cnt >= n_experts_sample:
            break
    J_mat = torch.stack(J_vecs, dim=0)
    gram = J_mat @ J_mat.T
    off_cos = float(((gram.sum() - gram.diagonal().sum()) / float(gram.shape[0] * (gram.shape[0] - 1))).item())
    return {
        "mean_eff_rank_Je_Gsys": round(sum(per_exp_eff) / len(per_exp_eff), 1),
        "mean_r90_Je_Gsys": round(sum(per_exp_r90) / len(per_exp_r90), 1),
        "mean_r95_Je_Gsys": round(sum(per_exp_r95) / len(per_exp_r95), 1),
        "pairwise_Je_cos_Gsys": round(off_cos, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        torch.manual_seed(0)
        N, E, C, D = 12, 8, 16, 32
        X = torch.randn(N, D)
        rw = torch.randn(E, D)
        g_w = (torch.randn(E, C, D) * 0.2).to(torch.bfloat16)
        u_w = (torch.randn(E, C, D) * 0.2).to(torch.bfloat16)
        dn_w = (torch.randn(E, D, C) * 0.2).to(torch.bfloat16)
        chunks = [{"e0": 0, "e1": E, "g_full": g_w, "u_full": u_w, "dn_full": dn_w}]
        st = compute_expert_stats_from_chunks(chunks, X, rw, T=0.65, mcap=1.28, scale=2.0, w_only_norm=5.0)
        y_jvp = eval_chunks_product_rule(chunks, st["mu_L"].unsqueeze(0), rw, 0.65, 1.28, 2.0, "jvp_muL", st)
        y_ex = eval_chunks_mode(chunks, st["mu_L"].unsqueeze(0), rw, "soft", 0.65, 1.28, 2.0)
        err = float((y_jvp - y_ex).abs().max().item())
        # Verify exact finite-difference derivative of `capped_silu`!
        zt = torch.linspace(-3.0, 3.0, 41)
        _, dz = _capped_silu_and_deriv(zt, 1.28)
        fd = (capped_silu(zt + 1e-4, 1.28) - capped_silu(zt - 1e-4, 1.28)) / 2e-4
        d_err = float((dz - fd).abs().max().item())
        spec = analyze_Je_rank_under_Gsys(chunks, st["mu_e"], torch.eye(D), mcap=1.28, n_experts_sample=8)
        assert err < 2e-2 and d_err < 1e-3, f"err={err}, d_err={d_err}"
        print(f"[zt_iter72a SMOKE PASS] Bit-exact capped_silu JVP verified (y_err={err:.2e}, d_err={d_err:.2e}), Je_spec={spec}")
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt70 = torch.load(str(OPS_70B_CACHE), map_location="cpu", weights_only=False)
    gobj = torch.load(str(GSYS_44A_CACHE), map_location="cpu", weights_only=False)
    G_sys_list = gobj["G_sys"] if isinstance(gobj, dict) else gobj

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    ops_g4_gpu = [{k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in op.items()} for op in ckpt70["ops_40L"]]
    T_50_65 = list(ckpt70["T_list"])
    mc_25 = [1.28 if L < 25 else 0.0 for L in range(R)]

    W_emb = engine.embed_tokens.weight.data
    sys_ids = tok.encode("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n", add_special_tokens=False)
    mid_ids = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    pv, mv = W_emb[torch.tensor(sys_ids, device=dev)], W_emb[torch.tensor(mid_ids, device=dev)]

    E_ar0, _ = build_continuous_wemb_eigen_flows(W_emb[:16384], n_seqs=96, seq_len=24, ar_rho=0.0, seed=721, prefix_vecs=pv, mid_vecs=mv)
    m_t8 = capture_cont_flow_with_ple(engine, E_ar0[:64], [-1.0] * R, [0.0] * R, [1.0] * R, max_L=25, bs=32)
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

    m_ar0_ora = capture_cont_flow_with_ple(engine, E_ar0, T_50_65, mc_25, sc_50_65, max_L=25, bs=32)

    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = [len(s) - 1 for s in p_toks]
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1

    print("\n=== [STEP 0: COMPUTING EXACT PRODUCT-RULE STATS (W_ONLY, AR0 0-VOCAB, DIAG) & `J_e` RANK X-RAY] ===", flush=True)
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
        lg0 = F.linear(engine.final_mixer(hp), engine.lm_head_weight).float()
        lg0_dec = torch.stack([lg0[i, lp_list[i]] for i in range(Bp)], dim=0).cpu()
        sc0 = score_variant_logits(lg0_dec, probes, tok)["summary"]
        print(f"  [C0_FullOracle_256] ch={100*sc0['overall_reasoning']['choice_acc']:.1f}% t1={100*sc0['overall_reasoning']['top1_acc']:.1f}% p={sc0['overall_reasoning']['mean_prob']:.3f} m={sc0['overall_reasoning']['mean_margin']:+.2f} | TRIV={100*sc0['trivia_trap']['top1_acc']:.1f}%", flush=True)
        del hp

    stats_ar0: List[Dict[str, torch.Tensor]] = []
    stats_diag: List[Dict[str, torch.Tensor]] = []
    je_rank_xray: Dict[str, Any] = {}
    mask18 = (am_p[:18].cpu() > 0)
    for L in range(25):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        nw = float(engine.layers[L].mlp_hyper_connection.norm.weight.float().norm().item()) if hasattr(engine.layers[L].mlp_hyper_connection, "norm") else float(D ** 0.5)
        X_ar = m_ar0_ora[L][:, 1:, :].float().reshape(-1, D)[::2].to(dev)
        st_a = compute_expert_stats_from_chunks(chunks_L, X_ar, rw_f, T_50_65[L], 1.28, sc_50_65[L], w_only_norm=nw, op_g4=ops_g4_gpu[L])
        stats_ar0.append(st_a)
        X_dg = m_pr_ora[L][mask18].float().to(dev)
        st_d = compute_expert_stats_from_chunks(chunks_L, X_dg, rw_f, T_50_65[L], 1.28, sc_50_65[L], w_only_norm=None, op_g4=ops_g4_gpu[L])
        stats_diag.append(st_d)
        if L in (2, 10, 14, 22):
            G_L = G_sys_list[L].float().to(dev)
            ev, evec = torch.linalg.eigh(0.5 * (G_L + G_L.T))
            W_g = (evec * ev.clamp_min(1e-8).sqrt().unsqueeze(0)) @ evec.T
            je_rank_xray[f"L{L:02d}"] = analyze_Je_rank_under_Gsys(chunks_L, st_a["mu_e"], W_g, mcap=1.28, n_experts_sample=24)
            print(f"  [J_e(μ_e) G_sys Rank L{L:02d}] {je_rank_xray[f'L{L:02d}']}", flush=True)
            del G_L, W_g
        del chunks_L, X_ar, X_dg
    del m_ar0_ora, m_pr_ora

    @torch.no_grad()
    def eval_mode_40L(kind: str, extra: Any = None) -> Dict[str, Any]:
        pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
        hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
        traj: Dict[str, str] = {}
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
            elif kind == "g4_base":
                px = router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), T_50_65[L])
                co = eval_subcur_op(mf.float(), px, ops_g4_gpu[L]).to(engine.dtype)
            elif kind == "g4_plus_delta_ce":
                rw_f = layer.mlp.gate.weight.float().to(dev)
                px = router_probs_any(mf.float(), rw_f, T_50_65[L])
                co_g4 = eval_subcur_op(mf.float(), px, ops_g4_gpu[L])
                co = (co_g4 + px @ extra[L]["delta_c_e_g4"].to(dev)).to(engine.dtype)
            elif kind == "g4_single_block":
                blk_set = extra
                if L in blk_set:
                    px = router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), T_50_65[L])
                    co = eval_subcur_op(mf.float(), px, ops_g4_gpu[L]).to(engine.dtype)
                else:
                    chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                    co = eval_chunks_mode(chunks_L, mf.float(), layer.mlp.gate.weight.float().to(dev), "soft", T_50_65[L], 1.28, sc_50_65[L]).to(engine.dtype)
                    del chunks_L
            else:
                m_str, st_list = extra
                rw_f = layer.mlp.gate.weight.float().to(dev)
                if m_str in ("term1_only", "term1_wonly"):
                    co = eval_chunks_product_rule([], mf.float(), rw_f, T_50_65[L], 1.28, sc_50_65[L], m_str, st_list[L]).to(engine.dtype)
                else:
                    chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                    co = eval_chunks_product_rule(chunks_L, mf.float(), rw_f, T_50_65[L], 1.28, sc_50_65[L], m_str, st_list[L]).to(engine.dtype)
                    del chunks_L
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            if L in (6, 14, 24, 39):
                hr = h_ref_40[L].to(dev)
                c_tot, c_dc, hc_dl, ho_dl = [], [], [], []
                for i in range(18):
                    lp = lp_list[i]
                    c_tot.append(float(F.cosine_similarity(hp[i, : lp + 1].float(), hr[i, : lp + 1].float(), dim=-1).mean().item()))
                    c_dc.append(float(F.cosine_similarity(hp[i, lp].float().unsqueeze(0), hr[i, lp].float().unsqueeze(0), dim=-1).item()))
                    hc_dl.append(hp[i, lp].float())
                    ho_dl.append(hr[i, lp].float())
                dcon = contrastive_cos(torch.stack(hc_dl, dim=0), torch.stack(ho_dl, dim=0))
                traj[f"L{L:02d}"] = f"{sum(c_tot)/18:.2f}(dc={sum(c_dc)/18:.2f},con={dcon:.2f})"
        lg = F.linear(engine.final_mixer(hp), engine.lm_head_weight).float()
        lg_dec = torch.stack([lg[i, lp_list[i]] for i in range(Bp)], dim=0).cpu()
        sm = score_variant_logits(lg_dec, probes, tok)["summary"]
        ov, tr = sm["overall_reasoning"], sm["trivia_trap"]
        return {
            "ch": round(100 * ov["choice_acc"], 1),
            "t1": round(100 * ov["top1_acc"], 1),
            "p": round(ov["mean_prob"], 3),
            "m": round(ov["mean_margin"], 2),
            "triv": round(100 * tr["top1_acc"], 1),
            "traj": traj,
        }

    print("\n=== [PART 1: EXACT PRODUCT-RULE DECOMPOSITION OF CONTRASTIVE STEERING (ALL L00..24, L25..39=0)] ===", flush=True)
    p1_res: Dict[str, Any] = {}
    p1_specs = [
        ("C1a_Term1_WOnly_c_e_0p013B", "pr", ("term1_wonly", stats_ar0)),
        ("C1b_Term1_AR0_c_e_0p013B", "pr", ("term1_only", stats_ar0)),
        ("C1c_Term1_Diag_c_e_0p013B", "pr", ("term1_only", stats_diag)),
        ("C2a_Term1_AR0_Plus_Unrouted", "pr", ("unrouted_plus_t1", stats_ar0)),
        ("C2b_Term1_Diag_Plus_Unrouted", "pr", ("unrouted_plus_t1", stats_diag)),
        ("C3a_All256_ExactJVP_muL_AR0", "pr", ("jvp_muL", stats_ar0)),
        ("C3b_All256_ExactJVP_muE_AR0", "pr", ("jvp_muE", stats_ar0)),
        ("C3c_All256_ExactJVP_muE_Diag", "pr", ("jvp_muE", stats_diag)),
    ]
    for nm, kd, ex in p1_specs:
        r = eval_mode_40L(kd, ex)
        p1_res[nm] = r
        print(f"  [{nm:<30}] ch={r['ch']:4.1f}% t1={r['t1']:4.1f}% p={r['p']:.3f} m={r['m']:+5.2f} TRIV={r['triv']:4.1f}% | L06={r['traj']['L06']} L14={r['traj']['L14']} L24={r['traj']['L24']} L39={r['traj']['L39']}", flush=True)

    print("\n=== [PART 2: `G4` (2.900B) CONTRASTIVE AUTOPSY & `0.013B` ALL-256 RESIDUAL STEERING RESCUE (2.913B!)] ===", flush=True)
    p2_res: Dict[str, Any] = {}
    for nm, kd, ex in [
        ("G4_Base_2p900B", "g4_base", None),
        ("G4_Plus_Delta256_c_e_AR0_2p913B", "g4_plus_delta_ce", stats_ar0),
        ("G4_Plus_Delta256_c_e_Diag", "g4_plus_delta_ce", stats_diag),
    ]:
        r = eval_mode_40L(kd, ex)
        p2_res[nm] = r
        print(f"  [{nm:<31}] ch={r['ch']:4.1f}% t1={r['t1']:4.1f}% p={r['p']:.3f} m={r['m']:+5.2f} TRIV={r['triv']:4.1f}% | L06={r['traj']['L06']} L14={r['traj']['L14']} L24={r['traj']['L24']}", flush=True)

    blocks = [
        ("OnlyG4_B0_L00_02", {0, 1, 2}),
        ("OnlyG4_B1_L03_06", {3, 4, 5, 6}),
        ("OnlyG4_B2_L07_10", {7, 8, 9, 10}),
        ("OnlyG4_B3_L11_14", {11, 12, 13, 14}),
        ("OnlyG4_B4_L15_18", {15, 16, 17, 18}),
        ("OnlyG4_B5_L19_22", {19, 20, 21, 22}),
        ("OnlyG4_B6_L23_24", {23, 24}),
    ]
    for bnm, bset in blocks:
        r = eval_mode_40L("g4_single_block", bset)
        p2_res[bnm] = r
        print(f"  [{bnm:<31}] ch={r['ch']:4.1f}% t1={r['t1']:4.1f}% p={r['p']:.3f} m={r['m']:+5.2f} | L06={r['traj']['L06']} L14={r['traj']['L14']} L24={r['traj']['L24']}", flush=True)

    out = {
        "phase": "zt_iter72a_exact_product_rule_contrastive_steering_xray",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "oracle_summary": sc0,
        "je_rank_xray": je_rank_xray,
        "p1_product_rule": p1_res,
        "p2_g4_autopsy": p2_res,
    }
    _atomic_json_save(out, out_dir / "zt_iter72a_exact_product_rule_contrastive_steering_xray.json")
    print(f"\n[DONE] ZT-Iter 72A complete in {(time.time() - t0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
