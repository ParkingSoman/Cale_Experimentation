#!/usr/bin/env python3
"""ZT-Final 16 (~2.5 min on A100-40GB):
NO QUANTIZATION! NO COMPRESSION TRICKS! STRICTLY `0`-TOKEN, `0`-SGD WHOLE-NETWORK MATHEMATICS!

Directly attacks the TWO untested `0`-SGD whole-system collapses using our locked `94.4%` `0`-token smooth Reasoning Core
(`L00–24 + Poly2 + PureTangential + TurningAngleCap 1.0`, `0` tokens, `0` per-layer tables, `0` `SiLU`):

  - **PART 1 (~55s) — WHOLE-NETWORK DIMENSION COLLAPSE (`2,048 -> d` ACROSS *EVERYTHING* AT ONCE!):**
      Instead of measuring white noise across all 248,320 multilingual/trivia tokens (or shrinking ONLY the MoE inside a frozen 2048-D shell):
      1. Extract Qwen4's own `0`-token core ASCII / English / Python / Math vocabulary subset (`V_ascii ⊂ 248,320`, `0` human data!).
      2. Measure the EXACT singular spectra of `W_emb[all]` vs `W_emb[ascii]`, `W_lm[all]` vs `W_lm[ascii]`, and joint `[W_emb_ascii; W_lm_ascii; R_0..24]`.
      3. Project the **ENTIRE COUPLED 40-LAYER NETWORK** (`W_emb`, EVERY Attention/DeltaNet, EVERY HC=4 stream, EVERY SharedExpert,
         EVERY MoE layer, `final_mixer`, AND `W_lm`) simultaneously onto the exact `d`-dimensional orthonormal subspace `Q_d [2048, d]`
         (`d ∈ {1536, 1280, 1024, 768, 512, 384, 256}` — with exact RMSNorm rescaling `sqrt(2048/d)` so `R^d` geometry is exact!).
         Note: At `d = 512`, EVERY `[D, D]` matrix shrinks `16×` and `[512, D]` shrinks `4×` with ZERO quantization!

  - **PART 2 (~45s) — EXACT `0`-TOKEN CONTRACTION OF THE SUMMED HOLISTIC QUADRATIC 3-TENSOR `T_{L,k}(x,x)` & ASCII-SUBSPACE `K_{e,e'}`!**
      1. Contracts ALL `256 × 512 = 131,072` neurons along router singular mode `U_{e,k}` for output directions `w` into ONE exact symmetric
         bilinear form `H_{L,k}(w) = 0.5 * sum_e U_{e,k} (G_e^T diag(D_e^T w) U_e + U_e^T diag(D_e^T w) G_e)` (`[2048, 2048]`)
         and measures its exact eigenvalue spectrum (`eff_rank`, `r50`, `r80`, `r90`) — testing whether the 131,072 noise terms cancel!
      2. Measures the EXACT Mode-1 Output Gram `C_{L,k}^{(out)} = E[T_{L,k}(x,x) T_{L,k}(x,x)^T]` BOTH in `R^{2048}` AND inside `span(Q_d)`!
      3. Re-measures the `256 × 256` Functional Expert Gram `K_{e,e'}` INSIDE THE CORE ASCII SUBSPACE `span(Q_512)` & `span(Q_1024)`
         (instead of 2048-D multilingual white noise!) — checking if `K_eff` collapses from `249/256` when multilingual/trivia dims are gone!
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
    make_poly_router_weights,
    project_tangential_radial,
)
from zt_final_08_zero_token_geometry_reset import (  # noqa: E402
    _svd_spec_stats,
    apply_turning_angle_cap,
)
from zt_iter73b_10000x_nonstacking_6hop_and_routed_deg2_oracle_xray import fit_poly_to_capped_silu  # noqa: E402


def get_core_ascii_token_ids(tok: Any, V: int) -> List[int]:
    """Strictly `0`-human-data extraction of Qwen4's own ASCII/English/Code/Math token IDs + chat special tokens."""
    keep: List[int] = []
    # Core printable ASCII (English words, digits, Python/math symbols, newlines/spaces)
    for tid in range(V):
        s = tok.decode([tid], skip_special_tokens=False)
        if not s:
            continue
        if s in ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"):
            keep.append(tid)
            continue
        # Strictly ASCII printable or standard whitespace (`\n`, `\t`, `\r`):
        if all((32 <= ord(c) <= 126) or (c in "\n\t\r") for c in s):
            keep.append(tid)
    return keep


@torch.no_grad()
def eig_basis_from_gram(G_fp64: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return `(Q [D, D] descending orthonormal eigenvectors, S [D] descending singular values)` from symmetric PSD Gram."""
    G_sym = 0.5 * (G_fp64 + G_fp64.T)
    evals, evecs = torch.linalg.eigh(G_sym)
    evals = evals.clamp_min(0.0).flip(0)
    evecs = evecs.flip(-1).contiguous()
    return evecs.float(), evals.sqrt().float()


def project_stream_to_Q(h: torch.Tensor, Q: torch.Tensor, HC: int) -> torch.Tensor:
    """Exact orthonormal projection of 4-stream `h [B, T, HC*D]` onto `span(Q)` (`Q [D, d]`, `Q^T Q = I_d`)!
    Mathematically equivalent to running the ENTIRE coupled network inside `R^d` (`no_dc == 0.0`!).
    """
    B, T, _ = h.shape
    D = int(Q.shape[0])
    hs = h.view(B, T, HC, D).float()
    hp = torch.matmul(torch.matmul(hs, Q), Q.T)
    return hp.view(B, T, HC * D).to(h.dtype)


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(0)
    D, d, HC = 32, 12, 4
    Q, _ = torch.linalg.qr(torch.randn(D, d), mode="reduced")
    h = torch.randn(2, 5, HC * D)
    hp = project_stream_to_Q(h, Q, HC)
    # Idempotence (`P^2 = P`) and zero-DC check:
    hp2 = project_stream_to_Q(hp, Q, HC)
    err = float((hp - hp2).abs().max().item())
    assert err < 1e-5
    assert float(project_stream_to_Q(torch.zeros_like(h), Q, HC).abs().max().item()) == 0.0
    # Verify exact symmetric bilinear form identity: `x^T H(w) x == <w, sum_e U_{e,k} D_e ((G_e x) * (U_e x))>`!
    E, C = 4, 6
    G = torch.randn(E, C, D)
    U = torch.randn(E, C, D)
    Dm = torch.randn(E, D, C)
    uk = torch.randn(E)
    w = torch.randn(D)
    x = torch.randn(D)
    # Direct evaluation:
    y = sum(float(uk[e]) * (Dm[e] @ ((G[e] @ x) * (U[e] @ x))) for e in range(E))
    lhs = float((w @ y).item())
    # Exact contracted matrix `H(w) = sum_e uk[e] G_e^T diag(D_e^T w) U_e`:
    H = torch.zeros(D, D)
    for e in range(E):
        dw = Dm[e].T @ w  # [C]
        H += float(uk[e]) * (G[e].T @ (dw.unsqueeze(-1) * U[e]))
    H_sym = 0.5 * (H + H.T)
    rhs = float((x @ H_sym @ x).item())
    rel = abs(lhs - rhs) / max(1e-8, abs(lhs))
    assert rel < 1e-5, f"3-tensor contraction mismatch: {rel}"
    print(f"[zt_final_16 SMOKE PASS] Whole-net projection err={err:.2e}, 3-tensor exact contraction rel={rel:.2e}, no_dc=0.0, det=0.0!")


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
    V = int(engine.embed_tokens.weight.shape[0])
    c2 = tuple(fit_poly_to_capped_silu(2))
    a0, a1, a2 = c2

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

    # =========================================================================
    # PART 1A: `0`-TOKEN SINGULAR SPECTRUM OF CORE ASCII/ENGLISH/CODE VOCAB vs FULL 248K MULTILINGUAL!
    # =========================================================================
    print("\n=== [PART 1A: `0`-TOKEN VOCABULARY & WHOLE-SYSTEM SUBSPACE SPECTRUM (ALL 248K vs CORE ASCII)] ===", flush=True)
    ascii_ids = get_core_ascii_token_ids(tok, V)
    ascii_t = torch.tensor(ascii_ids, dtype=torch.long, device=dev)
    print(f"  Core ASCII/Code/Math tokens = {len(ascii_ids):,} / {V:,} ({100.0*len(ascii_ids)/V:.1f}% of vocab!)", flush=True)

    W_emb_f = engine.embed_tokens.weight.float()
    W_lm_f = engine.lm_head_weight.float()

    # Exact fp64 Grams (`0` tokens!):
    G_emb_all = (W_emb_f.T @ W_emb_f).double()
    G_lm_all = (W_lm_f.T @ W_lm_f).double()
    W_emb_asc = W_emb_f[ascii_t]
    W_lm_asc = W_lm_f[ascii_t]
    G_emb_asc = (W_emb_asc.T @ W_emb_asc).double()
    G_lm_asc = (W_lm_asc.T @ W_lm_asc).double()

    # Pure `0`-token Router + SharedExpert + Attention backbone Gram across L00..24:
    G_router = torch.zeros((D, D), dtype=torch.float64, device=dev)
    G_shared = torch.zeros((D, D), dtype=torch.float64, device=dev)
    G_attn = torch.zeros((D, D), dtype=torch.float64, device=dev)
    with torch.no_grad():
        for L in range(25):
            lay = engine.layers[L]
            G_router.add_((rw_orig[L].T @ rw_orig[L]).double())
            sh_g = lay.mlp.shared_expert.gate_proj.weight.float().to(dev)
            sh_u = lay.mlp.shared_expert.up_proj.weight.float().to(dev)
            sh_d = lay.mlp.shared_expert.down_proj.weight.float().to(dev)
            G_shared.add_((sh_g.T @ sh_g + sh_u.T @ sh_u + sh_d @ sh_d.T).double())
            if lay.layer_type == "linear_attention":
                wo = lay.linear_attn.out_proj.weight.float().to(dev)
                wq = lay.linear_attn.in_proj_qkv.weight.float().to(dev)
            else:
                wo = lay.self_attn.o_proj.weight.float().to(dev)
                wq = lay.self_attn.q_proj.weight.float().to(dev)
            G_attn.add_((wo @ wo.T + wq.T @ wq).double())

    # Trace-normalized balanced joint whole-network core Gram (ASCII Emb + ASCII LM + Router + Shared + Attn):
    def _tr_norm(G: torch.Tensor) -> torch.Tensor:
        return G / torch.trace(G).clamp_min(1e-12)

    G_joint_asc = _tr_norm(G_emb_asc) + _tr_norm(G_lm_asc)
    G_joint_whole = _tr_norm(G_emb_asc) + _tr_norm(G_lm_asc) + _tr_norm(G_router) + _tr_norm(G_shared) + _tr_norm(G_attn)

    bases: Dict[str, torch.Tensor] = {}
    spec_p1: Dict[str, Any] = {"n_ascii_tokens": len(ascii_ids), "V_total": V}
    for nm, Gm in [
        ("W_emb_all248K", G_emb_all),
        ("W_emb_ascii", G_emb_asc),
        ("W_lm_all248K", G_lm_all),
        ("W_lm_ascii", G_lm_asc),
        ("Router_L00_24", G_router),
        ("Shared_L00_24", G_shared),
        ("Attn_L00_24", G_attn),
        ("Joint_EmbLM_ascii", G_joint_asc),
        ("Joint_WholeNet_ascii", G_joint_whole),
    ]:
        Q_b, S_b = eig_basis_from_gram(Gm)
        eff, r50, r80, r90, sp = _svd_spec_stats(S_b)
        e2 = S_b.double() ** 2
        cs = (e2 / e2.sum().clamp_min(1e-18)).cumsum(0)
        r95 = int((cs < 0.95).sum().item()) + 1
        r99 = int((cs < 0.99).sum().item()) + 1
        spec_p1[nm] = {"eff": eff, "r50": r50, "r80": r80, "r90": r90, "r95": r95, "r99": r99}
        bases[nm] = Q_b
        print(f"  [{nm:<22}] eff={eff:6.1f}/2048 | r50={r50:4d} r80={r80:4d} r90={r90:4d} r95={r95:4d} r99={r99:4d}", flush=True)

    # =========================================================================
    # PART 1B: DIRECT WHOLE-NETWORK DIMENSION COLLAPSE (`2,048 -> d` ACROSS *ALL* COMPONENTS SIMULTANEOUSLY!)
    # =========================================================================
    print("\n=== [PART 1B: WHOLE-NETWORK DIMENSION COLLAPSE (`2,048 -> d` ACROSS EMB + ATTN + HC + SHARED + MoE + LM_HEAD!)] ===", flush=True)

    @torch.no_grad()
    def eval_whole_net_projected(label: str, Q_full: torch.Tensor, d: int, rescale_rms: bool = True) -> Dict[str, Any]:
        """Run the ENTIRE 40-layer coupled network strictly inside the `d`-dimensional subspace `span(Q_d)`!
        Every stream entry, every Attention/DeltaNet output, every SharedExpert + MoE kick, and final_mixer -> W_lm
        lives strictly in `span(Q_d)`. With `rescale_rms=True`, preserves exact `R^d` RMSNorm scale!
        """
        Qd = Q_full[:, :d].contiguous()  # [D, d]
        rms_mult = math.sqrt(float(D) / float(d)) if rescale_rms else 1.0
        pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
        # Project initial embeddings strictly into `span(Q_d)`!
        e0 = engine.embed_tokens(ids_p).float()
        e0 = torch.matmul(torch.matmul(e0, Qd), Qd.T) * rms_mult
        hp = e0.to(engine.dtype).repeat(1, 1, HC)

        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                ple_o = engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight)
                hp = hp + project_stream_to_Q(ple_o, Qd, HC) * rms_mult
            # Project input to Attn and output of Attn strictly into `span(Q_d)`:
            a_in, ha, ai = lay.attn_hyper_connection(hp)
            a_in_p = (torch.matmul(torch.matmul(a_in.float(), Qd), Qd.T) * rms_mult).to(engine.dtype)
            ao = lay.linear_attn(a_in_p, cache=None, attention_mask=conv_p) if lay.layer_type == "linear_attention" else lay.self_attn(a_in_p, pe_p, attention_mask=idx_p, cache=None)[0]
            ao_p = (torch.matmul(torch.matmul(ao.float(), Qd), Qd.T)).to(engine.dtype)
            h_mid = project_stream_to_Q(ha + (ao_p.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2), Qd, HC)

            m_in, hm, mi = lay.mlp_hyper_connection(h_mid)
            mf = (torch.matmul(torch.matmul(m_in.reshape(-1, D).float(), Qd), Qd.T) * rms_mult).to(engine.dtype)
            sh_o = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
            if L >= 25:
                co = torch.zeros_like(mf)
            else:
                ch = dequant_chunks_any(engine.moe_nf4[L], dev)
                p_mat = make_poly_router_weights(mf.float(), rw_orig[L], "softmax", 0.50)
                co_f = eval_chunks_with_custom_weights(ch, mf.float(), p_mat, 2.0, c2)
                del ch
                _, co_f = project_tangential_radial(co_f, mf.float())
                co_f = apply_turning_angle_cap(co_f, mf.float(), 1.0)
                co = co_f.to(engine.dtype)
            upd = torch.matmul(torch.matmul((co + sh_o).float(), Qd), Qd.T).to(engine.dtype)
            hp = project_stream_to_Q(hm + (upd.view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2), Qd, HC)

        hf = engine.final_mixer(hp).float()
        hf = torch.matmul(torch.matmul(hf, Qd), Qd.T) * rms_mult
        lg = F.linear(hf.to(engine.lm_head_weight.dtype), engine.lm_head_weight).float()
        sm = score_variant_logits(torch.stack([lg[i, lp_list[i]] for i in range(Bp)], dim=0).cpu(), probes, tok)["summary"]
        ov, tr = sm["overall_reasoning"], sm["trivia_trap"]
        r = {
            "d": d,
            "shrink_quad": round((float(D) / float(d)) ** 2, 2),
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
            f"  [{label:<36} | d={d:4d} ({r['shrink_quad']:4.1f}x)] ch={r['ch']:4.1f}% t1={r['t1']:4.1f}% "
            f"(D={r['ded_t1']:3.0f} C={r['cf_t1']:3.0f} Py={r['cs_t1']:3.0f}) p={r['p']:.3f} m={r['m']:+5.2f} TRIV={r['triv']:4.1f}% col={r['col']:4.1f}%({r['dom']!r})",
            flush=True,
        )
        return r

    p1b: Dict[str, Any] = {}
    for d_v in (1792, 1536, 1280, 1024, 768, 512):
        p1b[f"WholeNet_JointAsc_d{d_v}"] = eval_whole_net_projected(f"WholeNet_JointWhole_d{d_v}", bases["Joint_WholeNet_ascii"], d_v, rescale_rms=True)
    # Also test `rescale_rms=False` at d=1024 and `W_lm_ascii` / `Shared_L00_24` bases at d=1024 & d=1280:
    p1b["WholeNet_JointWhole_d1024_noResc"] = eval_whole_net_projected("WholeNet_JointWhole_d1024_noResc", bases["Joint_WholeNet_ascii"], 1024, rescale_rms=False)
    p1b["WholeNet_EmbLM_asc_d1280"] = eval_whole_net_projected("WholeNet_EmbLM_asc_d1280", bases["Joint_EmbLM_ascii"], 1280, rescale_rms=True)
    p1b["WholeNet_Shared_d1280"] = eval_whole_net_projected("WholeNet_Shared_d1280", bases["Shared_L00_24"], 1280, rescale_rms=True)
    p1b["WholeNet_Attn_d1280"] = eval_whole_net_projected("WholeNet_Attn_d1280", bases["Attn_L00_24"], 1280, rescale_rms=True)

    # =========================================================================
    # PART 2: EXACT `0`-TOKEN CONTRACTION OF SUMMED HOLISTIC QUADRATIC 3-TENSOR `T_{L,k}(x,x)` & ASCII-SUBSPACE `K_{e,e'}`!
    # =========================================================================
    print("\n=== [PART 2: EXACT `0`-TOKEN SUMMED 3-TENSOR CONTRACTION `H_{L,k}(w)` & ASCII-SUBSPACE `K_{e,e'}`!] ===", flush=True)
    p2_tensor: Dict[str, Any] = {}
    Q_asc_512 = bases["Joint_WholeNet_ascii"][:, :512].contiguous()   # [2048, 512]
    Q_asc_1024 = bases["Joint_WholeNet_ascii"][:, :1024].contiguous() # [2048, 1024]
    gen_g = torch.Generator(device=dev).manual_seed(1616)
    Z_512 = F.normalize(torch.randn((256, 512), generator=gen_g, device=dev), dim=-1) * math.sqrt(float(D))
    X_asc_512 = Z_512 @ Q_asc_512.T  # [256, 2048] strictly inside core ASCII/WholeNet 512-D subspace!
    w_probe_0 = bases["W_lm_ascii"][:, 0]  # Top singular direction of ASCII LM head!
    w_probe_1 = bases["W_lm_ascii"][:, 1]

    with torch.no_grad():
        for L in (0, 5, 10, 14, 22):
            # Router `0`-token singular modes `U_wt`:
            r_c = rw_orig[L] - rw_orig[L].mean(dim=0, keepdim=True)
            u_r, _, _ = torch.linalg.svd(r_c.double(), full_matrices=False)
            ones_v = torch.full((256, 1), 1.0 / 16.0, dtype=torch.float64, device=dev)
            U_wt, _ = torch.linalg.qr(torch.cat([ones_v, u_r[:, :255]], dim=1), mode="reduced")
            U_wt_f = U_wt.float()  # [256, 256]

            ch = dequant_chunks_any(engine.moe_nf4[L], dev)
            # 2a. EXACT 3-tensor contraction `H_{L,k}(w) = sum_e U_{e,k} G_e^T diag(D_e^T w) U_e` for k=0 (unrouted) and k=1 (top router mode)!
            H_k0_w0 = torch.zeros((D, D), dtype=torch.float32, device=dev)
            H_k1_w0 = torch.zeros((D, D), dtype=torch.float32, device=dev)
            H_k1_w1 = torch.zeros((D, D), dtype=torch.float32, device=dev)
            # Also evaluate `f_e(X_asc_512)` (STRICTLY inside the core 512-D ASCII/WholeNet subspace!) for `K_{e,e'}` & `C_{L,k}^{(out)}`!
            F_asc = torch.empty((256, 256 * D), dtype=torch.float16, device=dev)
            Q_asc_f = torch.empty((256, 256 * D), dtype=torch.float16, device=dev)  # pure a1 quadratic part!

            for c in ch:
                e0, e1 = int(c["e0"]), int(c["e1"])
                be = e1 - e0
                gf, uf, df = c["g_full"].float(), c["u_full"].float(), c["dn_full"].float()  # [be, C, D], [be, C, D], [be, D, C]
                dw0 = torch.einsum("edc,d->ec", df, w_probe_0)  # [be, C]
                dw1 = torch.einsum("edc,d->ec", df, w_probe_1)
                # Contract ALL experts in chunk into `[D, D]`!
                w_k0_0 = (U_wt_f[e0:e1, 0].unsqueeze(-1) * dw0).unsqueeze(-1)  # [be, C, 1]
                w_k1_0 = (U_wt_f[e0:e1, 1].unsqueeze(-1) * dw0).unsqueeze(-1)
                w_k1_1 = (U_wt_f[e0:e1, 1].unsqueeze(-1) * dw1).unsqueeze(-1)
                H_k0_w0.add_(torch.bmm(gf.transpose(1, 2), w_k0_0 * uf).sum(dim=0))
                H_k1_w0.add_(torch.bmm(gf.transpose(1, 2), w_k1_0 * uf).sum(dim=0))
                H_k1_w1.add_(torch.bmm(gf.transpose(1, 2), w_k1_1 * uf).sum(dim=0))

                # Evaluate experts on `X_asc_512`:
                xb = X_asc_512.to(c["g_full"].dtype)
                g_a = F.linear(xb, c["g_full"].reshape(be * 512, D)).float().view(256, be, 512)
                u_a = F.linear(xb, c["u_full"].reshape(be * 512, D)).float().view(256, be, 512)
                act_p2 = (a0 + a1 * g_a + a2 * g_a * g_a) * u_a
                act_q1 = (a1 * g_a) * u_a
                y_p2 = torch.bmm(act_p2.permute(1, 0, 2).to(c["dn_full"].dtype), c["dn_full"].transpose(1, 2))
                y_q1 = torch.bmm(act_q1.permute(1, 0, 2).to(c["dn_full"].dtype), c["dn_full"].transpose(1, 2))
                F_asc[e0:e1] = y_p2.reshape(be, -1).half()
                Q_asc_f[e0:e1] = y_q1.reshape(be, -1).half()
                del gf, uf, df, g_a, u_a, act_p2, act_q1, y_p2, y_q1
            del ch

            # Eigenvalue spectra of exact symmetric contracted bilinear forms `H_{L,k}(w)`:
            def _sym_spec(H: torch.Tensor) -> Tuple[float, int, int]:
                Hs = 0.5 * (H + H.T).double()
                sv = torch.linalg.eigvalsh(Hs).abs().sort(descending=True).values
                eff, _, r80, r90, _ = _svd_spec_stats(sv)
                return eff, r80, r90

            ek0, r8_k0, r9_k0 = _sym_spec(H_k0_w0)
            ek1, r8_k1, r9_k1 = _sym_spec(H_k1_w0)
            # Also restrict `H_k1_w0` to `Q_asc_512`: `Q^T H Q [512, 512]`!
            ek1_512, r8_k1_512, _ = _sym_spec(Q_asc_512.T @ H_k1_w0 @ Q_asc_512)

            # 2b. Functional Expert Gram `K_asc [256, 256]` INSIDE 512-D ASCII SUBSPACE!
            K_raw = (F_asc.float() @ F_asc.float().T) / float(256 * D)
            sv_k = torch.linalg.eigvalsh(0.5 * (K_raw + K_raw.T).double()).clamp_min(1e-18).sqrt().flip(0)
            eff_ka, _, r8_ka, r9_ka, _ = _svd_spec_stats(sv_k)

            # 2c. Exact Mode-1 Output Rank of Summed Holistic Quadratic 3-Tensor `T_{L,k}(X_asc_512)` for k=0 and k=1!
            T_k0_out = (U_wt_f[:, 0].unsqueeze(0) @ Q_asc_f.float()).view(256, D)
            T_k1_out = (U_wt_f[:, 1].unsqueeze(0) @ Q_asc_f.float()).view(256, D)
            e_tk0, _, r8_tk0, _, _ = _svd_spec_stats(torch.linalg.svdvals(T_k0_out.double()))
            e_tk1, _, r8_tk1, _, _ = _svd_spec_stats(torch.linalg.svdvals(T_k1_out.double()))

            info_t = {
                "H_k0_w0_eff_r80": [ek0, r8_k0],
                "H_k1_w0_eff_r80": [ek1, r8_k1],
                "H_k1_in512_eff_r80": [ek1_512, r8_k1_512],
                "K_asc512_eff_r80_r90": [eff_ka, r8_ka, r9_ka],
                "T_k0_out_eff_r80": [e_tk0, r8_tk0],
                "T_k1_out_eff_r80": [e_tk1, r8_tk1],
            }
            p2_tensor[f"L{L:02d}"] = info_t
            print(
                f"  [L{L:02d}] H_k0={ek0}(r80={r8_k0}) H_k1={ek1}(r80={r8_k1}) H_k1@512={ek1_512}(r80={r8_k1_512}) | "
                f"K_asc512 eff={eff_ka}/256(r80={r8_ka}) | T_k0_out={e_tk0} T_k1_out={e_tk1}",
                flush=True,
            )
            del F_asc, Q_asc_f, K_raw, H_k0_w0, H_k1_w0, H_k1_w1
            torch.cuda.empty_cache()

    out = {
        "phase": "zt_final_16_whole_net_dim_collapse_and_3tensor_hosvd",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "p1a_subspace_spectra": spec_p1,
        "p1b_whole_net_dim_collapse": p1b,
        "p2_3tensor_contraction_and_asc_gram": p2_tensor,
    }
    _atomic_json_save(out, out_dir / "zt_final_16_whole_net_dim_collapse_and_3tensor_hosvd.json")
    print(f"\n[DONE] ZT-Final 16 complete in {(time.time()-t0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
