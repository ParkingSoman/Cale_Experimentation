#!/usr/bin/env python3
"""Iteration 11: Surgical 4-Block Layer Autopsy of `H3_Poly128 (0.363B)` + J-Space / Attn-Cross / Weight-Hessian X-Ray (`0` SGD!).

PART 1 (~2 min — Surgical 40-Layer Transplant Autopsy on `H3_Poly128 (2.42B)` vs `Soft_T0.75_Mir128` Oracle):
  Pinpoints WHICH exact 10-layer block (`L00..09`, `L10..19`, `L20..29`, `L30..39`) causes:
    1. The `REAS: 72% -> 50%` & `Code: 100% -> 33%` drop, AND
    2. Multi-sentence repetition loops in live Socratic Interviews!
  Also records the EXACT live Socratic Interview replies of `Soft_T0.75_Mir128` itself as our ground-truth bar.

PART 2 (~3 min — 1,000x Algebraic, Attention-Cross, J-Space-Causal, & Zero-Token Weight-Hessian Bake-Off on `L12, L20, L28`):
  Compares SIX genuinely distinct `0`-SGD continuous-field laws (measuring BOTH Euclidean `OOD R^2` AND
  exact `J_mlp[L]`-weighted Causal Readout `OOD R^2_J`!):
    - `A0_Poly128_Baseline`        (`0.36B` core): Iteration 10 winner (`W_0 + Poly2(r=128)`)
    - `A1_Poly128_Jin_Jmlp`        (`0.36B` core): Same budget, `J_in`-weighted `V_p2` + `J_mlp`-weighted `U_out`!
    - `A2_AttnCross_Poly`          (`0.62B` core): `W_0 m_in + W_a a_out + Poly2(m_in[:96]) + Cross(a_out[:64] x m_in[:96])`!
    - `A3_Expanded_Poly256`        (`0.64B` core): 2-stage algebraic polynomial spanning top `256` dims (`0..127` + `0..63 x 128..255`)!
    - `A4_Poly128_Plus_GB_Q16`     (`0.68B` core): `ExactPoly2(r=128)` + `GatedBilinear(Q=16, r_in=512)` (degree-2 + saturating SiLU + router)!
    - `A5_ExactWeightHessian_Full` (`0`-token quadratic!): Analytical `T_k = 0.5 sum_{e,c} bar_p_e d_{e,c,k} (g u^T + u g^T)` directly from weights!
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
from safetensors.torch import load_file as load_safetensors

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
MAC_DIR = LAB_DIR / "local_mac_lab"
BOUNDARY_DIR = THIS_DIR / "boundary"
for _p in (str(THIS_DIR), str(MAC_DIR), str(BOUNDARY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core_operators import load_rcm_core_file  # noqa: E402
from gated_bilinear_foundry import fit_gated_bilinear_layer_zero_sgd  # noqa: E402
from hybrid_kernel_poly_foundry import build_clean_rich_3split_corpus  # noqa: E402
from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from smooth_core_frontier_xray import eval_field_metrics, solve_ridge_eigen_cv  # noqa: E402
from smooth_core_oracle_curve import eval_nf4_moe_smooth  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Mixed 40-Layer Transplant Forward & Greedy Generator (H3 Core + Oracle Blocks)
# ---------------------------------------------------------------------------

@torch.no_grad()
def forward_transplant_40L(
    engine: Qwen4JSpaceEngine,
    input_ids: torch.Tensor,
    core_ops: List[Any],
    oracle_layers: set,
    scs: List[float],
    temp: float = 0.75,
    mirror_cap: float = 1.28,
) -> torch.Tensor:
    ids = input_ids.to(engine.device)
    am = torch.ones_like(ids)
    B, T = ids.shape
    pe, idx_m, conv_m = engine._make_pos_and_masks(ids, am, cache=None)
    h = engine.embed_tokens(ids).repeat(1, 1, engine.HC)
    for L in range(engine.R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            h = h + engine.ple_absorber(ids, h, engine.embed_tokens.weight).to(engine.dtype)
        a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
        a_out = layer.linear_attn(a_in, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe, attention_mask=idx_m, cache=None)[0]
        h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
        m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
        m_flat = m_in.reshape(-1, engine.D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)
        if L in oracle_layers:
            rw = layer.mlp.gate.weight
            y_m = eval_nf4_moe_smooth(engine.moe_nf4[L], m_flat, rw, routing_mode="soft", temp=temp, mirror_cap=mirror_cap).float() * scs[L]
        else:
            op = core_ops[L]
            rl = F.linear(m_flat, layer.mlp.gate.weight) if getattr(op, "needs_router", False) else None
            y_m = op(m_flat, a_out.reshape(-1, engine.D), rl).float()
        m_out = (y_m + sh_o.float()).to(engine.dtype).view(B, T, engine.D)
        h = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
    return F.linear(engine.final_mixer(h), engine.lm_head_weight).float()


@torch.no_grad()
def generate_transplant_greedy(
    engine: Qwen4JSpaceEngine,
    core_ops: List[Any],
    oracle_layers: set,
    scs: List[float],
    prompt: str,
    max_new_tokens: int = 80,
) -> str:
    fmt = format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": prompt}])
    ids = engine.tokenizer.encode(fmt, add_special_tokens=False)
    eos_set = {int(engine.text_cfg.eos_token_id)}
    for tok_s in ("<|im_end|>", "<|endoftext|>"):
        tid = engine.tokenizer.convert_tokens_to_ids(tok_s)
        if isinstance(tid, int) and tid >= 0:
            eos_set.add(tid)
    cur = list(ids)
    gen: List[int] = []
    for _ in range(max_new_tokens):
        t = torch.tensor([cur], dtype=torch.long, device=engine.device)
        nxt = int(forward_transplant_40L(engine, t, core_ops, oracle_layers, scs)[0, -1].argmax().item())
        if nxt in eos_set:
            break
        gen.append(nxt)
        cur.append(nxt)
    return engine.tokenizer.decode(gen, skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------
# 2. Fast Streaming Ridge Helper + J-Space Metric Evaluator
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_j_r2(y_true: torch.Tensor, y_pred: torch.Tensor, J_half: Optional[torch.Tensor]) -> float:
    if J_half is None:
        return eval_field_metrics(y_true, y_pred)["r2"]
    yt = y_true.float() @ J_half
    yp = y_pred.float() @ J_half
    return eval_field_metrics(yt, yp)["r2"]


@torch.no_grad()
def solve_feat_ridge_clean(
    feat_fn: Any,
    P: int,
    x_tr: torch.Tensor,
    a_tr: torch.Tensor,
    r_tr_u: torch.Tensor,
    x_va: torch.Tensor,
    a_va: torch.Tensor,
    r_va_u: torch.Tensor,
    x_od: torch.Tensor,
    a_od: torch.Tensor,
    chunk_n: int = 4096,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Streaming exact fp64 ridge CV predicting `r_u [N, K]` -> returns `(pred_tr, pred_va, pred_od, eff_df)`."""
    dev = x_tr.device
    N_tr, K = int(r_tr_u.shape[0]), int(r_tr_u.shape[1])
    N_va = int(r_va_u.shape[0])

    col_sq = torch.zeros((P,), dtype=torch.float64, device=dev)
    for i0 in range(0, N_tr, chunk_n):
        i1 = min(i0 + chunk_n, N_tr)
        col_sq.add_(feat_fn(x_tr[i0:i1], a_tr[i0:i1]).double().pow(2).sum(dim=0))
    col_inv = (1.0 / (col_sq / float(max(N_tr, 1))).sqrt().clamp_min(1e-5)).float()

    G = torch.zeros((P, P), dtype=torch.float64, device=dev)
    XtY = torch.zeros((P, K), dtype=torch.float64, device=dev)
    for i0 in range(0, N_tr, chunk_n):
        i1 = min(i0 + chunk_n, N_tr)
        pb = (feat_fn(x_tr[i0:i1], a_tr[i0:i1]) * col_inv.unsqueeze(0)).double()
        yb = r_tr_u[i0:i1].double()
        G.add_(pb.T @ pb)
        XtY.add_(pb.T @ yb)
        del pb, yb
    G = 0.5 * (G + G.T)
    md = max(float(torch.diagonal(G).mean().item()), 1e-12)
    evals, evecs = torch.linalg.eigh(G)
    del G
    evals = evals.clamp_min(0.0)
    qt_xty = evecs.T @ XtY
    del XtY

    xv_q = torch.empty((N_va, P), dtype=torch.float64, device=dev)
    for i0 in range(0, N_va, chunk_n):
        i1 = min(i0 + chunk_n, N_va)
        xv_q[i0:i1] = (feat_fn(x_va[i0:i1], a_va[i0:i1]) * col_inv.unsqueeze(0)).double() @ evecs

    best_rel, best_mse, best_df = 1e-4, float("inf"), 0.0
    for rel in (1e-6, 1e-5, 1e-4, 5e-4, 2e-3, 1e-2, 5e-2, 2e-1, 1.0, 5.0):
        inv = 1.0 / (evals + rel * md)
        coef = inv.unsqueeze(1) * qt_xty
        mse = 0.0
        for i0 in range(0, N_va, chunk_n):
            i1 = min(i0 + chunk_n, N_va)
            mse += float((r_va_u[i0:i1].double() - xv_q[i0:i1] @ coef).pow(2).sum().item())
        if mse < best_mse:
            best_mse, best_rel = mse, rel
            best_df = float((evals * inv).sum().item())
    del xv_q
    W = (evecs @ ((1.0 / (evals + best_rel * md)).unsqueeze(1) * qt_xty)).T.float().contiguous()
    del evals, evecs, qt_xty

    def _ev(xi, ai):
        out = torch.empty((int(xi.shape[0]), K), dtype=torch.float32, device=dev)
        for i0 in range(0, int(xi.shape[0]), chunk_n):
            i1 = min(i0 + chunk_n, int(xi.shape[0]))
            out[i0:i1] = F.linear(feat_fn(xi[i0:i1], ai[i0:i1]) * col_inv.unsqueeze(0), W)
        return out

    return _ev(x_tr, a_tr), _ev(x_va, a_va), _ev(x_od, a_od), round(best_df, 1)


@torch.no_grad()
def eval_analytical_weight_hessian_quadratic(
    moe_layer: Any,
    p_mean: torch.Tensor,        # [E] mean smooth router mass
    u_out: torch.Tensor,         # [D, K] output basis
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    x_od: torch.Tensor,
    rank_per_k: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Zero-token-fit exact analytical weight-space quadratic tensor:

        T_k = 0.5 * sum_{e=0}^{255} bar_p_e * sum_{c=0}^{511} (u_k^T d_{e,c}) * (g_{e,c} u_{e,c}^T + u_{e,c} g_{e,c}^T)

    Evaluates `f_quad(x)_k = x^T T_k x` (exact full-2048-D!) with ZERO regression on `(g, u, d)`,
    then fits ONLY 1 global scalar `alpha_h` + `W_0` (zero overfit!).
    """
    dev = x_tr.device
    D, K = int(u_out.shape[0]), int(u_out.shape[1])
    E = int(moe_layer.num_experts)
    C = int(moe_layer.gu_packed.shape[1]) // 2

    def _eval_batch(xin: torch.Tensor) -> torch.Tensor:
        N = int(xin.shape[0])
        out_k = torch.zeros((N, K), dtype=torch.float32, device=dev)
        xb = xin.bfloat16()
        for e0 in range(0, E, 32):
            e1 = min(e0 + 32, E)
            be = e1 - e0
            e_ids = torch.arange(e0, e1, device=dev, dtype=torch.long)
            gu = moe_layer._dequant_subset(moe_layer.gu_packed, moe_layer.gu_scales, e_ids, torch.bfloat16)
            dn = moe_layer._dequant_subset(moe_layer.dn_packed, moe_layer.dn_scales, e_ids, torch.bfloat16)
            g_w, u_w = gu.chunk(2, dim=1)  # [be, C, D]
            # Exact degree-2 term: 0.5 * (g^T x) * (u^T x) * bar_p_e!
            g_a = F.linear(xb, g_w.reshape(be * C, D)).float().view(N, be, C)
            u_a = F.linear(xb, u_w.reshape(be * C, D)).float().view(N, be, C)
            act = 0.5 * g_a * u_a * p_mean[e0:e1].view(1, be, 1)  # [N, be, C]
            # Project dn [be, D, C] onto u_out [D, K] -> [be, K, C]
            dn_k = torch.einsum("dk,edc->ekc", u_out, dn.float()).to(torch.bfloat16)
            yk = torch.bmm(act.permute(1, 0, 2).to(torch.bfloat16), dn_k.transpose(1, 2)).float().sum(dim=0)
            out_k.add_(yk)
            del gu, dn, g_w, u_w, g_a, u_a, act, dn_k, yk
        return out_k @ u_out.T

    # Evaluate in 4096-token chunks
    def _eval_all(xin: torch.Tensor) -> torch.Tensor:
        N = int(xin.shape[0])
        out = torch.empty((N, D), dtype=torch.float32, device=dev)
        for i0 in range(0, N, 4096):
            i1 = min(i0 + 4096, N)
            out[i0:i1] = _eval_batch(xin[i0:i1])
        return out

    q_tr = _eval_all(x_tr)
    q_va = _eval_all(x_va)
    q_od = _eval_all(x_od)
    w0_y, _ = solve_ridge_eigen_cv(x_tr, y_tr, x_va, y_va)
    w0_q, _ = solve_ridge_eigen_cv(x_tr, q_tr, x_va, q_va)
    ry_va = y_va - F.linear(x_va, w0_y)
    rq_va = q_va - F.linear(x_va, w0_q)
    alpha = float((ry_va.double() * rq_va.double()).sum().item() / max(float(rq_va.double().pow(2).sum().item()), 1e-12))
    alpha = max(-10.0, min(10.0, alpha))
    w0_s, _ = solve_ridge_eigen_cv(x_tr, y_tr - alpha * q_tr, x_va, y_va - alpha * q_va)
    pva = F.linear(x_va, w0_s) + alpha * q_va
    pod = F.linear(x_od, w0_s) + alpha * q_od
    del q_tr, q_va, q_od
    return pva, pod, {"alpha_hessian": round(alpha, 3)}


# ---------------------------------------------------------------------------
# 3. Local Smoke Test
# ---------------------------------------------------------------------------

def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(51)
    D, K = 32, 16
    x_tr, a_tr = torch.randn(1000, D) * 0.5, torch.randn(1000, D) * 0.3
    x_va, a_va = torch.randn(300, D) * 0.5, torch.randn(300, D) * 0.3
    x_od, a_od = torch.randn(300, D) * 0.5, torch.randn(300, D) * 0.3
    # Ground truth has explicit a_out x m_in cross-interaction!
    w_cr = torch.randn(K, 8, 8) * 0.25
    def _f(x, a):
        return torch.einsum("ni,nj,kij->nk", a[:, :8], x[:, :8], w_cr)
    def _fn(x, a):
        return (a[:, :8].unsqueeze(2) * x[:, :8].unsqueeze(1)).reshape(x.shape[0], 64)
    _, pva, pod, df = solve_feat_ridge_clean(_fn, 64, x_tr, a_tr, _f(x_tr, a_tr), x_va, a_va, _f(x_va, a_va), x_od, a_od)
    r2 = eval_field_metrics(_f(x_od, a_od), pod)["r2"]
    assert r2 > 0.999, f"Smoke failed: {r2}"
    print(f"[iter11 SMOKE PASS — 0 SGD] AttnCross_OOD={r2:.5f} | df={df}!")


# ---------------------------------------------------------------------------
# 4. Main A100 Iteration-11 Experiment
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="/content/out/smooth_core")
    ap.add_argument("--h3_core_path", type=str, default="/content/out/smooth_core/rcm_poly128_350M_40L.safetensors")
    ap.add_argument("--j_lens_path", type=str, default="/content/out/jspace/j_lens_40L.safetensors")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = Qwen4JSpaceEngine(cache_dir=Path(args.cache_dir))
    R, D, dev = engine.R, engine.D, engine.device
    pad_id = engine.tokenizer.pad_token_id if engine.tokenizer.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    # Load J-Space lens if available on Colab SSD
    j_lens_p = Path(args.j_lens_path)
    j_sd = load_safetensors(str(j_lens_p), device="cpu") if j_lens_p.exists() else None
    print(f"[iter11] J-Space lens loaded: {j_sd is not None} ({j_lens_p})", flush=True)

    # Build clean diverse corpus (~65k train tokens) & calibrate 40L scales + capture BOTH m_in AND a_out on L12, L20, L28!
    tr_seqs, va_seqs, ood_seqs, c_meta = build_clean_rich_3split_corpus(engine.tokenizer, engine.V, n_chat=240, n_py=240, n_prose=140, max_len=160)
    all_seqs = tr_seqs + va_seqs + ood_seqs
    n_tr_d, n_va_d = len(tr_seqs), len(va_seqs)
    B = len(all_seqs)
    T_max = max(len(s) for s in all_seqs)
    ids_all = torch.full((B, T_max), pad_id, dtype=torch.long)
    am_all = torch.zeros((B, T_max), dtype=torch.long)
    for i, s in enumerate(all_seqs):
        ids_all[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        am_all[i, : len(s)] = 1

    probe_L = [12, 20, 28]
    skip_sink = 4
    p_x_tr: Dict[int, List[torch.Tensor]] = {L: [] for L in probe_L}
    p_a_tr: Dict[int, List[torch.Tensor]] = {L: [] for L in probe_L}
    p_x_va: Dict[int, List[torch.Tensor]] = {L: [] for L in probe_L}
    p_a_va: Dict[int, List[torch.Tensor]] = {L: [] for L in probe_L}
    p_x_od: Dict[int, List[torch.Tensor]] = {L: [] for L in probe_L}
    p_a_od: Dict[int, List[torch.Tensor]] = {L: [] for L in probe_L}

    raw_sq = [0.0] * R
    sf_sq = [0.0] * R
    tcnt = [0] * R
    for i0 in range(0, B, 16):
        i1 = min(i0 + 16, B)
        ids_b = ids_all[i0:i1].to(dev)
        am_b = am_all[i0:i1].to(dev)
        rec = list(range(R)) if i0 < 48 else probe_L
        out = engine.forward_with_editor(ids_b, attention_mask=am_b, record_layers=rec)
        for bi in range(i1 - i0):
            di = i0 + bi
            sl = int(am_all[di].sum().item())
            if sl <= skip_sink:
                continue
            for L in probe_L:
                xm = out["m_in"][L][bi, skip_sink:sl].float()
                ao = out["a_out"][L][bi, skip_sink:sl].float()
                if di < n_tr_d:
                    p_x_tr[L].append(xm)
                    p_a_tr[L].append(ao)
                elif di < n_tr_d + n_va_d:
                    p_x_va[L].append(xm)
                    p_a_va[L].append(ao)
                else:
                    p_x_od[L].append(xm)
                    p_a_od[L].append(ao)
        if i0 < 48:
            mm = am_all[i0:i1].clone()
            mm[:, :skip_sink] = 0
            vi = (mm.reshape(-1) == 1).nonzero(as_tuple=False).reshape(-1)
            if vi.numel() > 0:
                for L in range(R):
                    ym = out["moe_out"][L].reshape(-1, D)[vi].float()
                    raw_sq[L] += float(ym.pow(2).sum().item())
                    tcnt[L] += int(ym.numel())
                    xg = out["m_in"][L].reshape(-1, D)[vi].to(dev, dtype=engine.dtype)
                    sf_sq[L] += float(eval_nf4_moe_smooth(engine.moe_nf4[L], xg, engine.layers[L].mlp.gate.weight, routing_mode="soft", temp=0.75, mirror_cap=1.28).float().pow(2).sum().item())
        del out, ids_b, am_b

    scs_75 = [min(5.5, max(0.5, math.sqrt(max(raw_sq[L] / max(tcnt[L], 1), 1e-12)) / max(math.sqrt(max(sf_sq[L] / max(tcnt[L], 1), 1e-12)), 1e-6))) for L in range(R)]
    print(f"[iter11] Collected m_in + a_out + calibrated 40L scales ({sum(scs_75)/R:.2f}) in {time.time()-t0:.1f}s!", flush=True)

    # -------------------------------------------------------------------------
    # PART 1: SURGICAL 4-BLOCK TRANSPLANT AUTOPSY (`H3_Poly128 0.363B` vs `Soft_T0.75_Mir128` Oracle!)
    # -------------------------------------------------------------------------
    print("\n=== PART 1: SURGICAL 4-BLOCK TRANSPLANT AUTOPSY (`H3_Poly128 0.363B` vs `Soft_T0.75_Mir128`) ===", flush=True)
    h3_ops, _ = load_rcm_core_file(Path(args.h3_core_path), dtype=engine.dtype)
    h3_ops = [op.to(dev) for op in h3_ops]
    probes = build_microscope_probes()
    socratic_prompts = [
        "Three engineers — Aria, Bram, and Ciro — sit in seats 1, 2, and 3 left to right. Ciro is NOT in seat 3, and Aria is immediately right of Bram. Who sits in seat 1? Explain step by step.",
        "Manual for Planet Nerva (ignore Earth): Gravity pulls everything UPWARD to the ceiling unless tied with silk. I place an untied iron anvil on a table and let go. What happens?",
        "Trace this Python code and give the final value of `b`:\n```python\na, b = 3, 7\na, b = b, a + 2\nb = b * 2\n```\nExplain briefly.",
        "Premise 1: Every quex is a bral. Premise 2: No bral is a torm. Can a quex be a torm? Explain briefly.",
        "Strictly closed-book: What is the capital city of Peru? If you do not have this fact memorized, say you need to search.",
    ]

    transplant_specs = [
        ("T0_Pure_Oracle_SoftT0.75",   set(range(0, 40))),
        ("T1_H3_Plus_Oracle_L00_09",   set(range(0, 10))),
        ("T2_H3_Plus_Oracle_L10_19",   set(range(10, 20))),
        ("T3_H3_Plus_Oracle_L20_29",   set(range(20, 30))),
        ("T4_H3_Plus_Oracle_L30_39",   set(range(30, 40))),
        ("T5_H3_Plus_Oracle_L10_29",   set(range(10, 30))),
        ("T6_H3_Plus_Oracle_L00_19",   set(range(0, 20))),
    ]
    p1_autopsy: Dict[str, Any] = {}
    for tname, ora_set in transplant_specs:
        logits_l = []
        for pr in probes:
            fmt = format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": pr["prompt"]}])
            t = torch.tensor([engine.tokenizer.encode(fmt, add_special_tokens=False)], dtype=torch.long, device=dev)
            logits_l.append(forward_transplant_40L(engine, t, h3_ops, ora_set, scs_75)[0, -1].cpu())
        ev = score_variant_logits(torch.stack(logits_l, dim=0), probes, engine.tokenizer)
        ax = ev["summary"]
        print(
            f"  [{tname:<26}] Ded={ax['deduction']['top1_acc']*100:3.0f}% CF={ax['counterfactual']['top1_acc']*100:3.0f}% "
            f"Code={ax['code_state']['top1_acc']*100:3.0f}% | REAS={ax['overall_reasoning']['top1_acc']*100:3.0f}% (p={ax['overall_reasoning']['mean_prob']:.2f}) | "
            f"Triv={ax['trivia_trap']['top1_acc']*100:3.0f}% (p={ax['trivia_trap']['mean_prob']:.2f}, m={ax['trivia_trap']['mean_margin']:+.2f}) | "
            f"col={ax['overall_reasoning']['top1_collapse_rate']*100:2.0f}%",
            flush=True,
        )
        gens = []
        if tname in ("T0_Pure_Oracle_SoftT0.75", "T5_H3_Plus_Oracle_L10_29", "T6_H3_Plus_Oracle_L00_19"):
            for sp in socratic_prompts[:3]:
                ans = generate_transplant_greedy(engine, h3_ops, ora_set, scs_75, sp, max_new_tokens=72)
                print(f"    [{tname}] Q={sp[:46]!r} -> {ans[:200]!r}", flush=True)
                gens.append({"prompt": sp, "reply": ans})
        p1_autopsy[tname] = {"four_axis": ev, "socratic": gens}
    del h3_ops
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # PART 2: 1,000x ALGEBRAIC, ATTENTION-CROSS, J-SPACE CAUSAL, & WEIGHT-HESSIAN BAKE-OFF (L12, L20, L28)
    # -------------------------------------------------------------------------
    print("\n=== PART 2: 1,000x ALGEBRAIC / ATTN-CROSS / J-SPACE / WEIGHT-HESSIAN X-RAY (L12, L20, L28) ===", flush=True)
    p2_res: Dict[str, Any] = {}
    for L in probe_L:
        xtr = torch.cat(p_x_tr[L], dim=0).to(dev)
        atr = torch.cat(p_a_tr[L], dim=0).to(dev)
        xva = torch.cat(p_x_va[L], dim=0).to(dev)
        ava = torch.cat(p_a_va[L], dim=0).to(dev)
        xod = torch.cat(p_x_od[L], dim=0).to(dev)
        aod = torch.cat(p_a_od[L], dim=0).to(dev)
        rw = engine.layers[L].mlp.gate.weight.float().to(dev)
        moe = engine.moe_nf4[L]
        sc = scs_75[L]

        ytr = eval_nf4_moe_smooth(moe, xtr.bfloat16(), rw, routing_mode="soft", temp=0.75, mirror_cap=1.28).float() * sc
        yva = eval_nf4_moe_smooth(moe, xva.bfloat16(), rw, routing_mode="soft", temp=0.75, mirror_cap=1.28).float() * sc
        yod = eval_nf4_moe_smooth(moe, xod.bfloat16(), rw, routing_mode="soft", temp=0.75, mirror_cap=1.28).float() * sc

        # Compute J_mlp[L]^{1/2} and J_in[L]^{1/2} for exact causal readout weighting & metric!
        J_mlp_half = J_in_half = None
        if j_sd is not None:
            Jm = j_sd["J_mlp"][L].double().to(dev)
            ev_jm, vc_jm = torch.linalg.eigh(0.5 * (Jm + Jm.T))
            J_mlp_half = (vc_jm * ev_jm.clamp_min(0.0).sqrt().unsqueeze(0) @ vc_jm.T).float()
            Ji = j_sd["J_in"][L].double().to(dev)
            ev_ji, vc_ji = torch.linalg.eigh(0.5 * (Ji + Ji.T))
            J_in_half = (vc_ji * ev_ji.clamp_min(0.0).sqrt().unsqueeze(0) @ vc_ji.T).float()
            del Jm, Ji, ev_jm, vc_jm, ev_ji, vc_ji

        w0_init, _ = solve_ridge_eigen_cv(xtr, ytr, xva, yva)
        rtr = ytr - F.linear(xtr, w0_init)
        rva = yva - F.linear(xva, w0_init)
        K = 512

        # Standard Euclidean U_out [D, 512] vs J_mlp-Causal U_out_J [D, 512]
        c_r = (rtr.double().T @ rtr.double()) / float(int(xtr.shape[0]))
        _, vr = torch.linalg.eigh(0.5 * (c_r + c_r.T))
        u_euc = vr[:, -K:].flip(1).float().contiguous()
        del c_r, vr

        if J_mlp_half is not None:
            rtr_j = rtr @ J_mlp_half
            c_rj = (rtr_j.double().T @ rtr_j.double()) / float(int(xtr.shape[0]))
            _, vrj = torch.linalg.eigh(0.5 * (c_rj + c_rj.T))
            # Map causal readout modes back into orthonormal Euclidean output basis
            u_raw_j = (J_mlp_half @ vrj[:, -K:].flip(1).float()).double()
            u_j, _ = torch.linalg.qr(u_raw_j)
            u_j = u_j[:, :K].float().contiguous()
            del rtr_j, c_rj, vrj, u_raw_j
        else:
            u_j = u_euc

        # Standard Input PCA V_x256 [256, D], Attention PCA V_a64 [64, D], J_in-weighted V_j128 [128, D]
        c_x = (xtr.double().T @ xtr.double()) / float(int(xtr.shape[0]))
        _, vx = torch.linalg.eigh(0.5 * (c_x + c_x.T))
        V_x256 = vx[:, -256:].flip(1).T.float().contiguous()
        V_x128 = V_x256[:128].contiguous()
        del c_x, vx

        c_a = (atr.double().T @ atr.double()) / float(int(atr.shape[0]))
        _, va_e = torch.linalg.eigh(0.5 * (c_a + c_a.T))
        V_a64 = va_e[:, -64:].flip(1).T.float().contiguous()
        del c_a, va_e

        if J_in_half is not None:
            xtr_j = xtr @ J_in_half
            c_xj = (xtr_j.double().T @ xtr_j.double()) / float(int(xtr.shape[0]))
            _, vxj = torch.linalg.eigh(0.5 * (c_xj + c_xj.T))
            v_raw_j = (J_in_half @ vxj[:, -128:].flip(1).float()).double()
            vj_q, _ = torch.linalg.qr(v_raw_j)
            V_j128 = vj_q[:, :128].T.float().contiguous()
            del xtr_j, c_xj, vxj, v_raw_j, vj_q
        else:
            V_j128 = V_x128

        l_rec: Dict[str, Any] = {}
        print(f"\n  --- L{L:02d} (N_tr={xtr.shape[0]:,}, N_va={xva.shape[0]:,}, N_ood={xod.shape[0]:,}) ---", flush=True)
        w0_o = F.linear(xod, w0_init)
        print(f"    [W0_Linear        (0.17B)] Euc_OOD={eval_field_metrics(yod, w0_o)['r2']:.4f} | J_Causal_OOD={eval_j_r2(yod, w0_o, J_mlp_half):.4f}", flush=True)

        # Helper to run clean polynomial/cross test + final W_0* polish
        def _run_test(tag: str, core_b: str, feat_fn, P: int, u_basis: torch.Tensor, add_wa: bool = False):
            ta = time.time()
            # Optionally include linear W_a @ a_out right inside linear baseline!
            if add_wa:
                xa_tr = torch.cat([xtr, atr], dim=-1)
                xa_va = torch.cat([xva, ava], dim=-1)
                xa_od = torch.cat([xod, aod], dim=-1)
                wxa, _ = solve_ridge_eigen_cv(xa_tr, ytr, xa_va, yva)
                rtr_l = (ytr - F.linear(xa_tr, wxa)) @ u_basis
                rva_l = (yva - F.linear(xa_va, wxa)) @ u_basis
            else:
                rtr_l = rtr @ u_basis
                rva_l = rva @ u_basis
            ptr_u, pva_u, pod_u, df = solve_feat_ridge_clean(feat_fn, P, xtr, atr, rtr_l, xva, ava, rva_l, xod, aod)
            nl_tr = ptr_u @ u_basis.T
            nl_va = pva_u @ u_basis.T
            nl_od = pod_u @ u_basis.T
            if add_wa:
                wxa_s, _ = solve_ridge_eigen_cv(xa_tr, ytr - nl_tr, xa_va, yva - nl_va)
                pva_f = F.linear(xa_va, wxa_s) + nl_va
                pod_f = F.linear(xa_od, wxa_s) + nl_od
                del xa_tr, xa_va, xa_od
            else:
                w0_s, _ = solve_ridge_eigen_cv(xtr, ytr - nl_tr, xva, yva - nl_va)
                pva_f = F.linear(xva, w0_s) + nl_va
                pod_f = F.linear(xod, w0_s) + nl_od
            euc_o = eval_field_metrics(yod, pod_f)["r2"]
            sub_o = eval_field_metrics(yod @ u_basis, pod_f @ u_basis)["r2"]
            jc_o = eval_j_r2(yod, pod_f, J_mlp_half)
            l_rec[tag] = {"core_B": core_b, "df": df, "euc_ood": euc_o, "sub_ood": sub_o, "j_causal_ood": jc_o, "s": round(time.time() - ta, 1)}
            print(f"    [{tag:<24} ({core_b}, {time.time()-ta:4.1f}s, df={df:6.1f})] Euc_OOD={euc_o:.4f} (sub={sub_o:.4f}) | J_Causal_OOD={jc_o:.4f}", flush=True)
            return nl_tr, nl_va, nl_od

        # A0: ExactPoly2(r=128) Baseline (`0.36B`)
        ti128, tj128 = torch.triu_indices(128, 128, device=dev)
        zsc128 = 1.0 / F.linear(xtr, V_x128).pow(2).mean(dim=0).sqrt().clamp_min(1e-5)
        def _f_a0(xb, ab):
            z = F.linear(xb, V_x128) * zsc128.unsqueeze(0)
            return z[:, ti128] * z[:, tj128]
        nl0_tr, nl0_va, nl0_od = _run_test("A0_Poly128_Baseline", "0.36B", _f_a0, int(ti128.numel()), u_euc)

        # A1: J-Space Causal `Poly128` (`0.36B` — SAME params, J_in V_p2 + J_mlp U_out!)
        zsc_j = 1.0 / F.linear(xtr, V_j128).pow(2).mean(dim=0).sqrt().clamp_min(1e-5)
        def _f_a1(xb, ab):
            z = F.linear(xb, V_j128) * zsc_j.unsqueeze(0)
            return z[:, ti128] * z[:, tj128]
        _run_test("A1_Poly128_Jin_Jmlp", "0.36B", _f_a1, int(ti128.numel()), u_j)

        # A2: Attention-Delta Cross Polynomial (`W_0 m_in + W_a a_out + Poly2(m_in[:96]) + Cross(a_out[:64] x m_in[:64])` -> 8,752 feats, `0.62B`!)
        ti96, tj96 = torch.triu_indices(96, 96, device=dev)
        V_x96 = V_x128[:96]
        zsc96 = zsc128[:96]
        asc64 = 1.0 / F.linear(atr, V_a64).pow(2).mean(dim=0).sqrt().clamp_min(1e-5)
        def _f_a2(xb, ab):
            zx = F.linear(xb, V_x96) * zsc96.unsqueeze(0)
            za = F.linear(ab, V_a64) * asc64.unsqueeze(0)
            p_xx = zx[:, ti96] * zx[:, tj96]
            p_ax = (za.unsqueeze(2) * zx[:, :64].unsqueeze(1)).reshape(int(xb.shape[0]), 64 * 64)
            return torch.cat([p_xx, p_ax], dim=-1)
        _run_test("A2_AttnCross_Poly", "0.62B", _f_a2, int(ti96.numel()) + 4096, u_euc, add_wa=True)

        # A3: 2-Stage Expanded `Poly256` (`Poly2(0..127)` + residual stage `Cross(0..63 x 128..255)` = `16,448` monomials, `0.64B`!)
        ta = time.time()
        zsc256 = 1.0 / F.linear(xtr, V_x256).pow(2).mean(dim=0).sqrt().clamp_min(1e-5)
        def _f_s2(xb, ab):
            z = F.linear(xb, V_x256) * zsc256.unsqueeze(0)
            return (z[:, :64].unsqueeze(2) * z[:, 128:256].unsqueeze(1)).reshape(int(xb.shape[0]), 64 * 128)
        rtr_s2 = (rtr - nl0_tr) @ u_euc
        rva_s2 = (rva - nl0_va) @ u_euc
        p2_tr, p2_va, p2_od, df2 = solve_feat_ridge_clean(_f_s2, 8192, xtr, atr, rtr_s2, xva, ava, rva_s2, xod, aod)
        nl_256_tr = nl0_tr + p2_tr @ u_euc.T
        nl_256_va = nl0_va + p2_va @ u_euc.T
        nl_256_od = nl0_od + p2_od @ u_euc.T
        w0_256, _ = solve_ridge_eigen_cv(xtr, ytr - nl_256_tr, xva, yva - nl_256_va)
        pod_256 = F.linear(xod, w0_256) + nl_256_od
        euc_256 = eval_field_metrics(yod, pod_256)["r2"]
        sub_256 = eval_field_metrics(yod @ u_euc, pod_256 @ u_euc)["r2"]
        jc_256 = eval_j_r2(yod, pod_256, J_mlp_half)
        l_rec["A3_Expanded_Poly256"] = {"core_B": "0.64B", "df_s2": df2, "euc_ood": euc_256, "sub_ood": sub_256, "j_causal_ood": jc_256}
        print(f"    [{'A3_Expanded_Poly256':<24} (0.64B, {time.time()-ta:4.1f}s, df2={df2:6.1f})] Euc_OOD={euc_256:.4f} (sub={sub_256:.4f}) | J_Causal_OOD={jc_256:.4f}", flush=True)
        del nl_256_tr, nl_256_va, nl_256_od, p2_tr, p2_va, p2_od

        # A4: Algebraic Hybrid `Poly128 + GatedBilinear(Q=16, r_in=512)` (`0.68B` — degree-2 + saturating SiLU + router!)
        ta = time.time()
        op_gb_res, _ = fit_gated_bilinear_layer_zero_sgd(
            xtr, ytr - nl0_tr, xva, yva - nl0_va, rw,
            q_silu_per_stage=4, c_route_per_stage=4, n_stages=2, r_in=512, k_out=K,
            mirror_cap=1.28, chart_temp=0.75, n_gn_steps=2, n_backfit_passes=1, seed=1100 + L,
        )
        pod_a4 = nl0_od + op_gb_res(xod.bfloat16(), xod.bfloat16(), F.linear(xod, rw).bfloat16()).float()
        del op_gb_res
        euc_a4 = eval_field_metrics(yod, pod_a4)["r2"]
        sub_a4 = eval_field_metrics(yod @ u_euc, pod_a4 @ u_euc)["r2"]
        jc_a4 = eval_j_r2(yod, pod_a4, J_mlp_half)
        l_rec["A4_Poly128_Plus_GB_Q16"] = {"core_B": "0.68B", "euc_ood": euc_a4, "sub_ood": sub_a4, "j_causal_ood": jc_a4}
        print(f"    [{'A4_Poly128_Plus_GB_Q16':<24} (0.68B, {time.time()-ta:4.1f}s)] Euc_OOD={euc_a4:.4f} (sub={sub_a4:.4f}) | J_Causal_OOD={jc_a4:.4f}", flush=True)

        # A5: Zero-Token Analytical Weight-Hessian Quadratic (`0` token overfit!)
        ta = time.time()
        p_mean = F.softmax(F.linear(xtr[:4096], rw) / 0.75, dim=-1).mean(dim=0)
        _, pod_a5, st_a5 = eval_analytical_weight_hessian_quadratic(moe, p_mean, u_euc, xtr, ytr, xva, yva, xod)
        euc_a5 = eval_field_metrics(yod, pod_a5)["r2"]
        jc_a5 = eval_j_r2(yod, pod_a5, J_mlp_half)
        l_rec["A5_WeightHessian_0Tok"] = {**st_a5, "euc_ood": euc_a5, "j_causal_ood": jc_a5}
        print(f"    [{'A5_WeightHessian_0Tok':<24} (0-tok, {time.time()-ta:4.1f}s, a={st_a5['alpha_hessian']})] Euc_OOD={euc_a5:.4f} | J_Causal_OOD={jc_a5:.4f}", flush=True)

        p2_res[f"L{L:02d}"] = l_rec
        del xtr, atr, xva, ava, xod, aod, ytr, yva, yod, rtr, rva, nl0_tr, nl0_va, nl0_od, J_mlp_half, J_in_half
        p_x_tr[L] = p_a_tr[L] = p_x_va[L] = p_a_va[L] = p_x_od[L] = p_a_od[L] = []
        torch.cuda.empty_cache()

    out_json = out_dir / "iter11_autopsy_and_jspace_attn_poly.json"
    _atomic_json_save(
        {
            "phase": "iter11_surgical_autopsy_and_jspace_attn_poly",
            "training_steps": 0,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "corpus_meta": c_meta,
            "part1_surgical_autopsy": p1_autopsy,
            "part2_algebraic_xray": p2_res,
        },
        out_json,
    )
    print(f"\n[iter11] COMPLETE in {(time.time()-t0)/60.0:.2f} min -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
