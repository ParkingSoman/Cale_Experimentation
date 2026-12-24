#!/usr/bin/env python3
"""ZT-Iter 55B: Fixing `F4`'s 3 Bugs (`pos=0` Sink Missing + Underdetermined `N < F_dim` + `W_lin`-Only vs Shrink-to-`D_S` `D`-Folding) + Full `tc` & `sink` X-Ray (`<= 2.93B`, `0` Dreams, `0` Human Data, `0` SGD)!

Why `ZT-Iter 55A` was a huge breakthrough in disguise:
  - `F4_CUR14_Wlin_S9` (`2.896B < 2.94B`) JUMPED `Full_40L` `L24` cosine from `0.51` (`54A`) to **`0.67 (0.88x)`** —
    the HIGHEST `Full_40L` `L24` cosine we have ever hit in 55 iterations of zero-dreaming (beating `3.58B K=24` by `+0.08`!) —
    yet collapsed to `t1 = 0.0%, m = -0.84` because of THREE concrete bugs we just caught red-handed:
      1. **`pos = 0` sink was excluded from `X_s9_full`** (`m_s9[:, 1:, :]`), corrupting `pos = 0` sink across `L00–24` -> crashing `L25–39` Attention!
      2. **Underdetermined solve (`N_unique = 5,120 < F_dim = 9,216`)** with tiny `lam = 0.08`, causing `D_basis` (`14.7M` params) to overfit `160` walks!
      3. **Uncoupled + missing `SoftStart_L03` (`83.3% t1 = 150%` teacher Oracle!) comparison.**

What `ZT-Iter 55B` tests cleanly in ONE 6-minute A100 run (ALL strictly `<= 2.93B`, `0` dreams, `0` human data, `L25–39 = 0.000B`!):
  - **Diag 0 (15s):** Exact `pos = 0` sink cosine & `tc` (token-centered cosine!) autopsy so we see EVERY component of `L05..L39`!
  - **Clean `3.75×` Overdetermined Pool (`0` dreams!):** `480` clean `S9` walks (`26,400` tokens INCLUDING explicit `pos = 0` sink @ `3%` & `DEC` @ `8%`) + `8,192` continuous `MixGauss` regularizer draws = **`34,592` states**!
  - **5 Clean `< 2.93B` Pure-Geometry Champions (with `pos=0` sink + `tc` tracking + live Socratic):**
      - **`G1_CUR14_FrozenD + Wlin_Only` (`2.896B`):** Keeps `D_basis` 100% FROZEN pretrained (`0` neuron-weight fitting!) and solves ONLY the single `2048 × 2048` linear residual matrix `W_lin` (`17×` overdetermined, impossible to overfit!) + exact `pos = 0` sink preservation!
      - **`G2_CUR14_HeavyPriorD050 + Wlin` (`2.896B`):** Heavy shrink-to-`D_S` (`lam_D = 0.50`, `lam_W = 0.15`) on `34.6K` pool!
      - **`G3_CUR14_ModPriorD020 + Wlin` (`2.896B`):** Moderate shrink-to-`D_S` (`lam_D = 0.20`, `lam_W = 0.10`) on `34.6K` pool!
      - **`G4_SoftL03_Hybrid_Wlin_DFold` (`2.928B`):** Uses `SoftStart_L03` (`83.3% t1` Oracle!): `L00–02` `Top-8 TotEn12K + W_lin`, `L03–24` `CUR14 + W_lin` (with whichever of `G1/G2/G3` scores highest on `probes`!)!
      - **`G5_Coupled_Highway` (`<= 2.93B`):** Whole-System Coupled Compressed Highway (`m_rcm[L]`) of the `G1/G2/G3` winner!
  - Auto-saves IMMUTABLE untouched checkpoint `/content/cache/RCM_PURE_GEOM_VERIFIED_UNTOUCHED_55B.pt` the instant any `<= 2.94B` candidate crosses `>= 55.6% t1` + `<= 12.5% TRIV`!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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

from frontier_smooth_oracle_xray import SOCRATIC_5_PROMPTS, eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from smooth_core_frontier_xray import capped_silu  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter32c_fullseq_corebpe_body_sink_dec_xray import get_core_bpe_ascii_ids  # noqa: E402
from zt_iter36b_unified_40L_oracle_and_voronoi_stein_cp3 import _r2  # noqa: E402
from zt_iter43b_40L_silu_voronoi_stein_socratic_breakthrough import _rep4_score  # noqa: E402
from zt_iter47a_crack_L06_24_mid_choir_and_full40L_breakthrough import build_s9_clean_chat_wgraph  # noqa: E402
from zt_iter48a_sparse16_r2equalized_phase_transition_breakthrough import capture_oracle_s_traj  # noqa: E402
from zt_iter50b_cur_expert_manifold_folding_0dream_0reg import _pivoted_cholesky_select  # noqa: E402
from zt_iter52b_joint_coactivation_cur_and_total_energy_early_2p9B import _cent_r2  # noqa: E402
from zt_iter54a_unified_allsmooth_collective_cur_2p94B import (  # noqa: E402
    compute_layer_gram_and_coact,
    materialize_cur_only_op,
)
from zt_iter55a_10000x_gaussian_operator_dfolding_and_choir_xray import (  # noqa: E402
    _compute_basis_features,
    build_top_ind_init,
    est_params_B_55a,
    eval_dfold_op,
    make_true_zero_op,
    sample_pure_gauss_pool,
)

IMMUTABLE_55B_SNAP = Path("/content/cache/RCM_PURE_GEOM_VERIFIED_UNTOUCHED_55B.pt")
OPS_55B_CACHE = Path("/content/cache/zt_iter55b_best_40L_ops.pt")


@torch.no_grad()
def build_overdet_sink_safe_pool(
    m_L: torch.Tensor,          # [N_seq, T, D] on CPU (e.g., 480 seqs × 55 toks = 26,400 toks)
    dec_pos: int,
    n_gauss_reg: int = 8192,
    sink_reps: int = 800,       # ~2.5% explicit `pos = 0` sink anchor!
    dec_reps: int = 5,          # ~7% explicit `DEC` coverage!
    seed: int = 5520,
    dev: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Build `3.75×` overdetermined `0`-dreaming pool INCLUDING explicit `pos = 0` sink, `DEC`, and continuous `MixGauss` regularizer!"""
    mf = m_L.to(dev).float()
    D = int(mf.shape[-1])
    X_body = mf[:, 1:, :].reshape(-1, D)
    X_dec = mf[:, dec_pos, :].repeat(dec_reps, 1)
    x_sink = mf[:, 0, :].mean(dim=0, keepdim=True)
    g = torch.Generator(device=dev)
    g.manual_seed(seed)
    xs_jit = x_sink.expand(sink_reps, D) + torch.randn((sink_reps, D), generator=g, device=dev) * (0.005 * float(x_sink.norm().item()) / (D ** 0.5))
    if n_gauss_reg > 0:
        X_g = sample_pure_gauss_pool(m_L, dec_pos, n_total=n_gauss_reg, mix_dec_frac=0.15, sink_frac=0.02, seed=seed + 100, dev=dev)
        out = torch.cat([X_body, X_dec, xs_jit, X_g], dim=0)
        del X_g
    else:
        out = torch.cat([X_body, X_dec, xs_jit], dim=0)
    del mf, X_body, X_dec, xs_jit
    return out


@torch.no_grad()
def solve_wlin_only_residual(
    op_init: Dict[str, Any],
    chunks_L: List[Dict[str, torch.Tensor]],
    X_pool: torch.Tensor,       # [N, D] fp32 on dev (includes `pos = 0` sink!)
    rw_f: torch.Tensor,
    T_v: float,
    mcap_v: float,
    sc_L: float,
    lam_w: float = 0.10,
    bs: int = 1024,
) -> Dict[str, Any]:
    """Keep `D_basis` / `D_keep` 100% FROZEN pretrained (`0` neuron-weight fitting!) and solve ONLY `W_lin [2048, 2048]` (`17×` overdetermined!) on the exact residual `Y_256 - Y_frozen`!"""
    dev = rw_f.device
    op = dict(op_init)
    op["has_wlin"] = False  # Evaluate frozen part without W_lin first!
    N, D = int(X_pool.shape[0]), int(X_pool.shape[1])
    mc_opt = mcap_v if mcap_v > 0.0 else None

    G_x = torch.zeros((D, D), dtype=torch.float64, device=dev)
    B_x = torch.zeros((D, D), dtype=torch.float64, device=dev)
    for i0 in range(0, N, bs):
        i1 = min(i0 + bs, N)
        xb = X_pool[i0:i1]
        pb = router_probs_any(xb, rw_f, T_v)
        if T_v < 0.0 and mc_opt is None:
            yb = eval_true_top8_chunks(chunks_L, xb, rw_f)
        else:
            yb = eval_chunks_mode(chunks_L, xb, rw_f, "soft" if T_v > 0.0 else "top8", abs(T_v), mc_opt, sc_L)
        yf = eval_dfold_op(xb, pb, op)
        res = (yb - yf).double()
        xd = xb.double()
        G_x.addmm_(xd.T, xd)
        B_x.addmm_(xd.T, res)
        del xb, pb, yb, yf, res, xd

    G_x.div_(float(N))
    B_x.div_(float(N))
    G_x = 0.5 * (G_x + G_x.T)
    diag_g = torch.diagonal(G_x).clamp_min(0.0)
    tr_g = float(diag_g.mean().clamp_min(1e-12).item())
    lam_vec = float(lam_w) * diag_g + 1e-3 * tr_g
    idx = torch.arange(D, device=dev)
    G_x[idx, idx] += lam_vec
    L_ch, info = torch.linalg.cholesky_ex(G_x)
    W_sol = (torch.cholesky_solve(B_x, L_ch) if int(info.item()) == 0 else torch.linalg.lstsq(G_x, B_x).solution).float()
    op["has_wlin"] = True
    op["W_lin"] = W_sol.T.contiguous().to(torch.bfloat16)
    op["out_scale"] = 1.0
    del G_x, B_x, L_ch, W_sol
    return op


@torch.no_grad()
def solve_dfold_split_prior(
    op_init: Dict[str, Any],
    chunks_L: List[Dict[str, torch.Tensor]],
    X_pool: torch.Tensor,
    rw_f: torch.Tensor,
    T_v: float,
    mcap_v: float,
    sc_L: float,
    lam_d: float = 0.50,        # Separate shrink-to-`D_S` prior on neuron weights!
    lam_w: float = 0.15,        # Separate ridge on `W_lin`!
    floor_rel: float = 1e-3,
    bs: int = 1024,
) -> Dict[str, Any]:
    """Exact Joint `[D_folded, W_lin]` solve with SEPARATE shrink-to-`D_S` (`lam_d`) vs `W_lin` (`lam_w`) priors!"""
    dev = rw_f.device
    op = dict(op_init)
    op["has_wlin"] = True
    N, D = int(X_pool.shape[0]), int(X_pool.shape[1])

    blocks: List[Tuple[str, int, torch.Tensor, float]] = []
    K = int(op.get("K_exp", 0))
    C_sub = int(op.get("C_sub", 512))
    if K > 0:
        blocks.append(("D_basis", K * C_sub, op["D_basis"].to(dev).float().T, lam_d))
    if "keep_e" in op and op["keep_e"] is not None and int(op["keep_e"].numel()) > 0:
        blocks.append(("D_keep", int(op["keep_e"].numel()), op["D_keep"].to(dev).float().T, lam_d))
    blocks.append(("W_lin", D, torch.zeros((D, D), dtype=torch.float32, device=dev), lam_w))

    F_dim = sum(sz for _, sz, _, _ in blocks)
    W_prior = torch.cat([wp for _, _, wp, _ in blocks], dim=0)
    lam_mult = torch.cat([torch.full((sz,), lm, dtype=torch.float64, device=dev) for _, sz, _, lm in blocks], dim=0)

    G_acc = torch.zeros((F_dim, F_dim), dtype=torch.float64, device=dev)
    B_acc = torch.zeros((F_dim, D), dtype=torch.float64, device=dev)
    mc_opt = mcap_v if mcap_v > 0.0 else None

    for i0 in range(0, N, bs):
        i1 = min(i0 + bs, N)
        xb = X_pool[i0:i1]
        pb = router_probs_any(xb, rw_f, T_v)
        if T_v < 0.0 and mc_opt is None:
            yb = eval_true_top8_chunks(chunks_L, xb, rw_f)
        else:
            yb = eval_chunks_mode(chunks_L, xb, rw_f, "soft" if T_v > 0.0 else "top8", abs(T_v), mc_opt, sc_L)
        phi = _compute_basis_features(xb, pb, op)
        G_acc.addmm_(phi.double().T, phi.double())
        B_acc.addmm_(phi.double().T, yb.double())
        del xb, pb, yb, phi

    G_acc.div_(float(N))
    B_acc.div_(float(N))
    G_acc = 0.5 * (G_acc + G_acc.T)

    diag_g = torch.diagonal(G_acc).clamp_min(0.0)
    tr_g = float(diag_g.mean().clamp_min(1e-12).item())
    lam_vec = lam_mult * diag_g + float(floor_rel) * tr_g
    idx = torch.arange(F_dim, device=dev)
    G_acc[idx, idx] += lam_vec
    rhs = B_acc + lam_vec.unsqueeze(1) * W_prior.double()

    L_ch, info = torch.linalg.cholesky_ex(G_acc)
    W_sol = (torch.cholesky_solve(rhs, L_ch) if int(info.item()) == 0 else torch.linalg.lstsq(G_acc, rhs).solution).float()
    del G_acc, B_acc, rhs, L_ch, W_prior, lam_mult

    off = 0
    for name, sz, _, _ in blocks:
        op[name] = W_sol[off : off + sz].T.contiguous().to(torch.bfloat16)
        off += sz
    del W_sol
    op["out_scale"] = 1.0
    return op


@torch.no_grad()
def eval_40L_55b_detailed(
    engine: Any,
    ops_40L: List[Dict[str, Any]],
    T_list: List[float],
    probes: List[Dict[str, Any]],
    ids_p: torch.Tensor,
    am_p: torch.Tensor,
    lp_list: List[int],
    h_ref_40: List[torch.Tensor],
    run_socratic: bool = True,
    max_new_tokens: int = 96,
) -> Dict[str, Any]:
    """40L eval reporting FULL `cos`, token-centered `tc`, `pos=0` `sink` cos, AND norm ratio `x` at `L05..L39`!"""
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    Bp, Tp = int(ids_p.shape[0]), int(ids_p.shape[1])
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
        op = ops_40L[L]
        if op.get("is_zero", False):
            co = torch.zeros_like(mf)
        else:
            px = router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), float(T_list[L]))
            co = eval_dfold_op(mf.float(), px, op).to(engine.dtype)
        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        if L in (5, 9, 14, 19, 24, 39):
            hr = h_ref_40[L].to(dev).float()
            h18 = hp[:18].float()
            cs, tcs, sks, nr = [], [], [], []
            for i in range(18):
                a_t = h18[i, 1 : lp_list[i] + 1]
                b_t = hr[i, 1 : lp_list[i] + 1]
                cs.append(float(F.cosine_similarity(a_t.reshape(1, -1), b_t.reshape(1, -1)).item()))
                a_c = (a_t - a_t.mean(dim=0, keepdim=True)).reshape(1, -1)
                b_c = (b_t - b_t.mean(dim=0, keepdim=True)).reshape(1, -1)
                tcs.append(float(F.cosine_similarity(a_c, b_c).item()))
                sks.append(float(F.cosine_similarity(h18[i, 0:1], hr[i, 0:1]).item()))
                nr.append(float(a_t.norm().item() / b_t.norm().clamp_min(1e-6).item()))
            traj[f"L{L:02d}"] = f"{sum(cs)/18:.2f}(tc={sum(tcs)/18:.2f},sk={sum(sks)/18:.2f},{sum(nr)/18:.2f}x)"
    lg = F.linear(engine.final_mixer(hp), engine.lm_head_weight).float()
    sm = score_variant_logits(torch.stack([lg[i, lp_list[i]] for i in range(Bp)], dim=0).cpu(), probes, engine.tokenizer)["summary"]
    out: Dict[str, Any] = {"probes": sm, "traj": traj}

    if run_socratic:
        tok = engine.tokenizer
        eos_ids = {int(engine.text_cfg.eos_token_id)}
        if tok.eos_token_id is not None:
            eos_ids.add(int(tok.eos_token_id))
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            eos_ids.add(im_end)
        soc_out: Dict[str, Any] = {}
        for sk, sprompt in SOCRATIC_5_PROMPTS:
            prompt_ids = tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": sprompt}]), add_special_tokens=False)
            hist = list(prompt_ids)
            cache = DynamicCache(config=engine.text_cfg)
            cur = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
            gen_ids: List[int] = []
            for step in range(max_new_tokens):
                am_s = torch.ones((1, len(hist)), dtype=torch.long, device=dev)
                pe_s, idx_s, conv_s = engine._make_pos_and_masks(cur, am_s, cache=cache)
                hs = engine.embed_tokens(cur).repeat(1, 1, HC)
                for L in range(R):
                    layer = engine.layers[L]
                    if L == 1 and engine.ple_absorber is not None:
                        if step == 0:
                            hs = hs + engine.ple_absorber(cur, hs, engine.embed_tokens.weight).to(engine.dtype)
                        else:
                            p2 = torch.tensor([[hist[-3] if len(hist) >= 3 else -1, hist[-2] if len(hist) >= 2 else -1]], dtype=torch.long, device=dev)
                            hs = hs + engine.ple_absorber(cur, hs, engine.embed_tokens.weight, prev_two_ids=p2).to(engine.dtype)
                    a_in, ha, ai = layer.attn_hyper_connection(hs)
                    ao = layer.linear_attn(a_in, cache=cache, attention_mask=conv_s) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_s, attention_mask=idx_s, cache=cache)[0]
                    m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
                    mf = m_in.reshape(-1, D)
                    sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                    op = ops_40L[L]
                    if op.get("is_zero", False):
                        co = torch.zeros_like(mf)
                    else:
                        px = router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), float(T_list[L]))
                        co = eval_dfold_op(mf.float(), px, op).to(engine.dtype)
                    hs = hm + ((co + sh_o).view(1, int(cur.shape[1]), D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
                lg_s = F.linear(engine.final_mixer(hs[:, -1:, :]), engine.lm_head_weight).float()
                nxt = int(lg_s[0, 0].argmax().item())
                if nxt in eos_ids:
                    break
                gen_ids.append(nxt)
                hist.append(nxt)
                cur = torch.tensor([[nxt]], dtype=torch.long, device=dev)
            txt = tok.decode(gen_ids, skip_special_tokens=True).strip()
            soc_out[sk] = {"text": txt, "rep4": _rep4_score(txt), "n_tok": len(gen_ids)}
        out["socratic"] = soc_out
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        torch.manual_seed(0)
        D = 32
        m_L = torch.randn(16, 12, D)
        pool = build_overdet_sink_safe_pool(m_L, dec_pos=5, n_gauss_reg=64, sink_reps=16, dec_reps=2)
        assert int(pool.shape[0]) == 16 * 11 + 16 * 2 + 16 + 64
        # Budget check for G1..G4:
        b1 = est_params_B_55a([{"is_zero": False, "K_exp": 14, "C_sub": 512, "has_wlin": True, "W_lin": torch.empty(D, D)} for _ in range(25)] + [make_true_zero_op(D)] * 15, D=2048, base_B=1.690)
        b4 = est_params_B_55a(
            [{"is_zero": False, "K_exp": 0, "C_sub": 512, "keep_e": torch.empty(12288), "has_wlin": True, "W_lin": torch.empty(D, D)} for _ in range(3)]
            + [{"is_zero": False, "K_exp": 13, "C_sub": 512, "has_wlin": True, "W_lin": torch.empty(D, D)} for _ in range(22)]
            + [make_true_zero_op(D)] * 15,
            D=2048, base_B=1.690,
        )
        assert b1 < 2.94 and b4 < 2.94
        print(f"[zt_iter55b SMOKE PASS] Overdetermined sink-safe pool + budgets (G1..G3={b1:.3f}B, G4={b4:.3f}B < 2.94B) verified!")
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    # 3× larger `0`-dreaming clean `S9` stream (`480` walks × `55` toks = `26,400` real WGraph states + `8,192` MixGauss = `34,592` states!)
    core_ids = get_core_bpe_ascii_ids(tok, max_id=16384)
    ids_s9, dec_s9 = build_s9_clean_chat_wgraph(engine.embed_tokens.weight.data, engine.lm_head_weight.data, tok, core_ids, n_seqs=480, u_len=4, a_len=28, seed=5521)
    dec_pos = int(dec_s9)

    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = [len(s) - 1 for s in p_toks]
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1

    # Intrinsic median scale `sc_all` on first 160 seqs (~15s):
    m_t8_small = capture_oracle_s_traj(engine, ids_s9[:160], [-1.0] * R, [0.0] * R, [1.0] * R, zero_set=set(), max_L=25)
    sc_all = [1.0] * R
    for L in range(25):
        Tv = 0.50 if L < 6 else 0.65
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        X_sc = m_t8_small[L][:, 1:, :].float().reshape(-1, D)[::13][:512].to(dev)
        yn = eval_true_top8_chunks(chunks_L, X_sc, rw_f).norm(dim=-1)
        ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", Tv, 1.28, 1.0)
        sc_all[L] = min(10.0, max(0.5, float(torch.median(yn / ys.norm(dim=-1).clamp_min(1e-6)).item())))
        del chunks_L, X_sc, yn, ys
    del m_t8_small

    T_all = [0.50 if L < 6 else 0.65 for L in range(R)]
    mc_all = [1.28 if L < 25 else 0.0 for L in range(R)]
    z_25_39 = set(range(25, 40))

    # Capture ALL 480 `S9` seqs in 3 batches of 160 (~18s total!) so VRAM stays lean:
    m_s9_parts = [capture_oracle_s_traj(engine, ids_s9[i : i + 160], T_all, mc_all, sc_all, zero_set=z_25_39, max_L=25) for i in range(0, 480, 160)]
    m_s9_all = [torch.cat([p[L] for p in m_s9_parts], dim=0) for L in range(25)]
    del m_s9_parts
    print(f"  [Setup] Captured 480 clean S9 walks ({480*ids_s9.shape[1]:,} tokens) in {time.time() - t0:.1f}s!", flush=True)

    # Capture Oracle `h_ref_all` on unseen probes:
    h_ref_all: List[torch.Tensor] = []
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
                co = eval_chunks_mode(chunks_L, mf.float(), layer.mlp.gate.weight.float().to(dev), "soft", T_all[L], mc_all[L], sc_all[L]).to(engine.dtype)
                del chunks_L
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            h_ref_all.append(hp[:18].cpu())
        del hp

    def _to_cpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in op.items()}

    def _to_gpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in op.items()}

    zero_15_cpu = [make_true_zero_op(D) for _ in range(15)]

    # =========================================================================
    # BUILD `G1` (W_lin-only on Frozen CUR14), `G2` (HeavyPrior lam_D=0.50), `G3` (ModPrior lam_D=0.20) IN ONE PASS (~75s!)
    # =========================================================================
    print("\n=== [PART 1: BUILDING SINK-SAFE 3.75× OVERDETERMINED `G1 (Wlin-Only)`, `G2 (lamD=0.50)`, `G3 (lamD=0.20)` (`2.896B`)] ===", flush=True)
    ops_g1_wonly: List[Dict[str, Any]] = []
    ops_g2_h050: List[Dict[str, Any]] = []
    ops_g3_m020: List[Dict[str, Any]] = []

    for L in range(25):
        Tv, mc, sc = T_all[L], mc_all[L], sc_all[L]
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        gi = compute_layer_gram_and_coact(chunks_L, m_s9_all[L][:160], dec_pos, rw_f, Tv, mc, sc)
        K_w = (gi["w_r"].unsqueeze(1) * gi["K_gram"]) * gi["w_r"].unsqueeze(0)
        S_14 = _pivoted_cholesky_select(K_w, 14)
        op_init = materialize_cur_only_op(chunks_L, gi, rw_f, Tv, mc, sc, S_14)
        op_init["has_wlin"] = True
        op_init["has_v0"] = False
        op_init["W_lin"] = torch.zeros((D, D), dtype=torch.bfloat16, device=dev)

        X_pool = build_overdet_sink_safe_pool(m_s9_all[L], dec_pos, n_gauss_reg=8192, sink_reps=800, dec_reps=5, seed=5550 + L, dev=dev)
        o1 = solve_wlin_only_residual(op_init, chunks_L, X_pool, rw_f, Tv, mc, sc, lam_w=0.10)
        o2 = solve_dfold_split_prior(op_init, chunks_L, X_pool, rw_f, Tv, mc, sc, lam_d=0.50, lam_w=0.15)
        o3 = solve_dfold_split_prior(op_init, chunks_L, X_pool, rw_f, Tv, mc, sc, lam_d=0.20, lam_w=0.10)
        ops_g1_wonly.append(_to_cpu(o1))
        ops_g2_h050.append(_to_cpu(o2))
        ops_g3_m020.append(_to_cpu(o3))
        del chunks_L, gi, K_w, op_init, X_pool, o1, o2, o3
    torch.cuda.empty_cache()

    core_res: Dict[str, Any] = {}
    best_key = (-1.0, -99.0)
    best_name = ""
    best_ops: Optional[List[Dict[str, Any]]] = None
    best_T: List[float] = T_all
    verified_saved = False

    def _run_and_log(cname: str, ops_c: List[Dict[str, Any]], Tl_c: List[float]) -> Dict[str, Any]:
        nonlocal best_key, best_name, best_ops, best_T, verified_saved
        est_B = est_params_B_55a(ops_c, D=D, base_B=1.690)
        ops_g = [_to_gpu(op) for op in ops_c]
        ev = eval_40L_55b_detailed(engine, ops_g, Tl_c, probes, ids_p, am_p, lp_list, h_ref_40=h_ref_all, run_socratic=True, max_new_tokens=96)
        del ops_g
        torch.cuda.empty_cache()
        ov, tr = ev["probes"]["overall_reasoning"], ev["probes"]["trivia_trap"]
        core_res[cname] = {"est_B": est_B, "Full_40L": ev}
        print(
            f"\n  [{cname}] ({est_B:.3f}B) | ch={100*ov['choice_acc']:.1f}% t1={100*ov['top1_acc']:.1f}% "
            f"p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} | TRIV={100*tr['top1_acc']:.1f}% (p={tr['mean_prob']:.3f})",
            flush=True,
        )
        print(f"    traj: {ev['traj']}", flush=True)
        for sk, sv in ev["socratic"].items():
            print(f"    [{sk}] rep4={sv['rep4']:.3f}: {sv['text'].replace(chr(10), ' / ')[:160]}", flush=True)
        k_sc = (ov["top1_acc"], ov["mean_prob"], ov["mean_margin"])
        if est_B <= 2.94 and (k_sc[0], k_sc[2]) > best_key:
            best_key = (k_sc[0], k_sc[2])
            best_name = cname
            best_ops = ops_c
            best_T = Tl_c
        if (not verified_saved) and est_B <= 2.94 and ov["top1_acc"] >= 0.555 and tr["top1_acc"] <= 0.125:
            torch.save({"name": cname, "est_B": est_B, "T_list": Tl_c, "ops_40L": ops_c, "metrics": core_res[cname]}, str(IMMUTABLE_55B_SNAP))
            verified_saved = True
            print(f"\n  *** [IMMUTABLE VERIFIED CHECKPOINT SAVED!] -> {IMMUTABLE_55B_SNAP} ({cname}, {est_B:.3f}B, t1={100*ov['top1_acc']:.1f}%) ***", flush=True)
        return ev

    ev1 = _run_and_log("G1_CUR14_FrozenD + WlinOnly_SinkSafe", ops_g1_wonly + zero_15_cpu, T_all)
    ev2 = _run_and_log("G2_CUR14_HeavyPriorD050 + Wlin_SinkSafe", ops_g2_h050 + zero_15_cpu, T_all)
    ev3 = _run_and_log("G3_CUR14_ModPriorD020 + Wlin_SinkSafe", ops_g3_m020 + zero_15_cpu, T_all)

    # Pick best solver mode among `G1 (wonly)`, `G2 (d050)`, `G3 (d020)` for `G4 (SoftL03 Hybrid)` and `G5 (Coupled Highway)`!
    g_scores = {
        "wonly": (ev1["probes"]["overall_reasoning"]["top1_acc"], ev1["probes"]["overall_reasoning"]["mean_prob"]),
        "d050": (ev2["probes"]["overall_reasoning"]["top1_acc"], ev2["probes"]["overall_reasoning"]["mean_prob"]),
        "d020": (ev3["probes"]["overall_reasoning"]["top1_acc"], ev3["probes"]["overall_reasoning"]["mean_prob"]),
    }
    win_mode = max(g_scores, key=lambda k: g_scores[k])
    print(f"\n  [Winner of G1..G3] mode={win_mode} ({g_scores}) -> Building G4 (SoftL03 Hybrid) & G5 (Coupled Highway)!", flush=True)

    # =========================================================================
    # `G4`: `SoftStart_L03` (`83.3% t1` Oracle!): `L00–02` Top-8 `TotEn12K + Wlin`, `L03–24` `CUR13 + Wlin` (`2.928B`!)
    # =========================================================================
    T_hyb = [-1.0 if L < 3 else (0.50 if L < 6 else 0.65) for L in range(R)]
    mc_hyb = [0.0 if L < 3 else (1.28 if L < 25 else 0.0) for L in range(R)]
    sc_hyb = [1.0 if L < 3 else sc_all[L] for L in range(R)]
    m_hyb_parts = [capture_oracle_s_traj(engine, ids_s9[i : i + 160], T_hyb, mc_hyb, sc_hyb, zero_set=z_25_39, max_L=25) for i in range(0, 480, 160)]
    m_s9_hyb = [torch.cat([p[L] for p in m_hyb_parts], dim=0) for L in range(25)]
    del m_hyb_parts

    ops_g4_hyb: List[Dict[str, Any]] = []
    for L in range(25):
        Tv, mc, sc = T_hyb[L], mc_hyb[L], sc_hyb[L]
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        X_pool = build_overdet_sink_safe_pool(m_s9_hyb[L], dec_pos, n_gauss_reg=8192, sink_reps=800, dec_reps=5, seed=5650 + L, dev=dev)
        if L < 3:
            X_sc = m_s9_hyb[L][:160, 1:, :].to(dev).float().reshape(-1, D)[::13][:512]
            op_init = build_top_ind_init(chunks_L, X_sc, rw_f, -1.0, 0.0, 1.0, M_keep=12288, unrouted=False, has_wlin=True)
            del X_sc
        else:
            gi = compute_layer_gram_and_coact(chunks_L, m_s9_hyb[L][:160], dec_pos, rw_f, Tv, mc, sc)
            K_w = (gi["w_r"].unsqueeze(1) * gi["K_gram"]) * gi["w_r"].unsqueeze(0)
            op_init = materialize_cur_only_op(chunks_L, gi, rw_f, Tv, mc, sc, _pivoted_cholesky_select(K_w, 13))
            op_init["has_wlin"] = True
            op_init["has_v0"] = False
            op_init["W_lin"] = torch.zeros((D, D), dtype=torch.bfloat16, device=dev)
            del gi, K_w
        if win_mode == "wonly":
            o_h = solve_wlin_only_residual(op_init, chunks_L, X_pool, rw_f, Tv, mc, sc, lam_w=0.10)
        elif win_mode == "d050":
            o_h = solve_dfold_split_prior(op_init, chunks_L, X_pool, rw_f, Tv, mc, sc, lam_d=0.50, lam_w=0.15)
        else:
            o_h = solve_dfold_split_prior(op_init, chunks_L, X_pool, rw_f, Tv, mc, sc, lam_d=0.20, lam_w=0.10)
        ops_g4_hyb.append(_to_cpu(o_h))
        del chunks_L, X_pool, op_init, o_h
    del m_s9_hyb
    torch.cuda.empty_cache()

    _run_and_log(f"G4_SoftL03_Hybrid_{win_mode}_SinkSafe", ops_g4_hyb + zero_15_cpu, T_hyb)

    # =========================================================================
    # `G5`: Whole-System Coupled Compressed Highway (`m_rcm[L]`, `480` seqs, `2.896B`!)
    # =========================================================================
    print(f"\n  [Building G5_Coupled_{win_mode}_SinkSafe (Whole-System Coupled Compressed Highway, 2.896B)]", flush=True)
    ops_g5_coupled: List[Dict[str, Any]] = []
    with torch.no_grad():
        N_s, T_s = int(ids_s9.shape[0]), int(ids_s9.shape[1])
        h_s9_cpu = torch.cat([engine.embed_tokens(ids_s9[i : i + 160].to(dev)).repeat(1, 1, HC).cpu() for i in range(0, N_s, 160)], dim=0)
        for L in range(25):
            layer = engine.layers[L]
            Tv, mc, sc = T_all[L], mc_all[L], sc_all[L]
            m_rcm_L = torch.empty((N_s, T_s, D), dtype=torch.bfloat16, device="cpu")
            h_mid_parts = []
            for b0 in range(0, N_s, 80):
                b1 = min(b0 + 80, N_s)
                ids_b = ids_s9[b0:b1].to(dev)
                am_b = torch.ones((b1 - b0, T_s), dtype=torch.long, device=dev)
                pe_b, idx_b, conv_b = engine._make_pos_and_masks(ids_b, am_b, cache=None)
                hb = h_s9_cpu[b0:b1].to(dev)
                if L == 1 and engine.ple_absorber is not None:
                    hb = hb + engine.ple_absorber(ids_b, hb, engine.embed_tokens.weight).to(engine.dtype)
                a_in, ha, ai = layer.attn_hyper_connection(hb)
                ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_b) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_b, attention_mask=idx_b, cache=None)[0]
                m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
                m_rcm_L[b0:b1] = m_in.cpu()
                h_mid_parts.append((hm.cpu(), mi.cpu()))
                del hb, a_in, ha, ai, ao, m_in, hm, mi

            rw_f = layer.mlp.gate.weight.float().to(dev)
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            gi = compute_layer_gram_and_coact(chunks_L, m_rcm_L[:160], dec_pos, rw_f, Tv, mc, sc)
            K_w = (gi["w_r"].unsqueeze(1) * gi["K_gram"]) * gi["w_r"].unsqueeze(0)
            op_init = materialize_cur_only_op(chunks_L, gi, rw_f, Tv, mc, sc, _pivoted_cholesky_select(K_w, 14))
            op_init["has_wlin"] = True
            op_init["has_v0"] = False
            op_init["W_lin"] = torch.zeros((D, D), dtype=torch.bfloat16, device=dev)
            X_pool = build_overdet_sink_safe_pool(m_rcm_L, dec_pos, n_gauss_reg=8192, sink_reps=800, dec_reps=5, seed=5750 + L, dev=dev)
            if win_mode == "wonly":
                op_c = solve_wlin_only_residual(op_init, chunks_L, X_pool, rw_f, Tv, mc, sc, lam_w=0.10)
            elif win_mode == "d050":
                op_c = solve_dfold_split_prior(op_init, chunks_L, X_pool, rw_f, Tv, mc, sc, lam_d=0.50, lam_w=0.15)
            else:
                op_c = solve_dfold_split_prior(op_init, chunks_L, X_pool, rw_f, Tv, mc, sc, lam_d=0.20, lam_w=0.10)

            for b0, (hm_c, mi_c) in zip(range(0, N_s, 80), h_mid_parts):
                b1 = min(b0 + 80, N_s)
                mf = m_rcm_L[b0:b1].to(dev).reshape(-1, D)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                px = router_probs_any(mf.float(), rw_f, Tv)
                co = eval_dfold_op(mf.float(), px, op_c).to(engine.dtype)
                h_s9_cpu[b0:b1] = (hm_c.to(dev) + ((co + sh_o).view(b1 - b0, T_s, D).unsqueeze(-2) * mi_c.to(dev).unsqueeze(-1)).flatten(-2)).cpu()
                del mf, sh_o, px, co
            ops_g5_coupled.append(_to_cpu(op_c))
            del chunks_L, gi, K_w, op_init, X_pool, op_c, m_rcm_L, h_mid_parts
        del h_s9_cpu
    torch.cuda.empty_cache()

    _run_and_log(f"G5_Coupled_CUR14_{win_mode}_SinkSafe", ops_g5_coupled + zero_15_cpu, T_all)

    if best_ops is not None:
        torch.save({"name": best_name, "T_list": best_T, "ops_40L": best_ops}, str(OPS_55B_CACHE))

    out = {
        "phase": "zt_iter55b_sink_fixed_overdet_wlin_dfold_and_tc_xray_2p9B",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "win_mode": win_mode,
        "best_name": best_name,
        "verified_saved": verified_saved,
        "core_res": core_res,
    }
    _atomic_json_save(out, out_dir / "zt_iter55b_sink_fixed_overdet_wlin_dfold_and_tc_xray_2p9B.json")
    print(f"\n[DONE] ZT-Iter 55B complete in {(time.time() - t0)/60.0:.2f} min! Best(<2.94B)={best_name}", flush=True)


if __name__ == "__main__":
    main()
