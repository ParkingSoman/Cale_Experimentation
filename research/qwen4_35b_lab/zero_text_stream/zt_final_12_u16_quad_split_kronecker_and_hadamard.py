#!/usr/bin/env python3
"""ZT-Final 12 (~2.2 min on A100-40GB):
100% LITERAL `0`-TOKEN PURE-MATH BREAKTHROUGH PROBE:
  1. **DISSECTING `CollapsedDU_0Tok_U16` (`100%` DEDUCTION CHOICE!) & EXACT `a_0 / a_1 / a_2` ROUTED-VS-UNROUTED SPLIT:**
     - Tests `CollapsedDU_U16` (16 holistic matrices, ZERO experts!) across fine scales + `SharedExpert` + `W_lm` gauge surgery!
     - Tests ALL 6 combinations of **which term (`a_0`, `a_1`, `a_2`) needs routing vs unrouted `1/256` vs `U16`**!
  2. **`0`-TOKEN KRONECKER / BLOCK-FACTOR RANK X-RAY OF `(G_e, U_e, D_e)` (`L00, L10, L14, L22`):**
     - Checks whether the flat-spectrum `[512, 2048]` matrices have hidden low Kronecker / Monarch rank (full-rank 512 with `16x` fewer params!).
  3. **`0`-TOKEN ORTHOGONAL HADAMARD ROTATION (`H^T H = I`, `0` params!) + DIRECTIONAL SPHERE-PACKING (`1.58-bit / 2-bit` + `UnitDir_D`):**
     - Spreads all `kurt = 1,443` weight spikes into exact Gaussian `kurt = 3.00` before `1.58-bit` / `2-bit` Lloyd-Max directional quantization!
     - Combines with dropping the `5–9` least-critical floors (`L19, L12, L13, L03, L04, ...` -> `KeepTop20`, `KeepTop18`, `KeepTop16`)!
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
from zt_final_10_bully_the_network_whole_system_xray import (  # noqa: E402
    build_wlm_gauge_projectors,
    project_out_orthonormal,
)
from zt_final_11_routed_bilinear_wlin_and_interior_bully import eval_routed_linear_chunks  # noqa: E402
from zt_iter73b_10000x_nonstacking_6hop_and_routed_deg2_oracle_xray import fit_poly_to_capped_silu  # noqa: E402


def build_sylvester_hadamard(n: int, device: torch.device) -> torch.Tensor:
    """Exact orthonormal Walsh-Hadamard matrix `H [n, n]` (`H @ H.T == I`, `n` power of 2, LITERAL `0` params!)."""
    assert (n & (n - 1)) == 0 and n >= 1
    H = torch.ones((1, 1), dtype=torch.float32, device=device)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H * (1.0 / math.sqrt(float(n)))


@torch.no_grad()
def hadamard_quant_chunks(
    chunks: List[Dict[str, torch.Tensor]],
    H_D: torch.Tensor,         # [D, D] exact orthonormal Hadamard
    H_C: torch.Tensor,         # [C, C] exact orthonormal Hadamard (used for double-sided rotation!)
    q_mode: str,               # "tern_1p58" | "lloyd_2bit" | "lloyd_2bit_g64" | "lloyd_2bit_unitd" | "lloyd_3bit_unitd"
    double_sided: bool = True, # rotate BOTH `D` and `C` axes (`H_C @ W @ H_D`) -> exact Gaussian `kurt=3.0`!
) -> List[Dict[str, torch.Tensor]]:
    """LITERAL `0`-TOKEN Hadamard-Incoherent Directional Quantization (`W_hat = H_L^T Q(H_L W H_R) H_R`)!"""
    def _quant_matrix(M: torch.Tensor, mode: str) -> torch.Tensor:
        # M: [be, A, B] where last dim B is quantized (or group-64 along B)
        if mode == "tern_1p58":
            rms = M.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
            q = torch.where(M.abs() >= 0.612 * rms, torch.sign(M), torch.zeros_like(M))
            alpha = (M * q).sum(dim=-1, keepdim=True) / q.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-8)
            return q * alpha
        if mode in ("lloyd_2bit", "lloyd_2bit_unitd"):
            sig = M.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
            wn = M / sig
            q = torch.where(wn.abs() >= 0.9816, torch.sign(wn) * 1.5104, torch.where(wn >= 0, 0.4528, -0.4528))
            alpha = (M * q).sum(dim=-1, keepdim=True) / q.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-8)
            return q * alpha
        if mode == "lloyd_2bit_g64":
            sh = M.shape
            Mg = M.view(*sh[:-1], sh[-1] // 64, 64)
            sig = Mg.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
            wn = Mg / sig
            q = torch.where(wn.abs() >= 0.9816, torch.sign(wn) * 1.5104, torch.where(wn >= 0, 0.4528, -0.4528))
            alpha = (Mg * q).sum(dim=-1, keepdim=True) / q.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-8)
            return (q * alpha).view(sh)
        if mode == "lloyd_3bit_unitd":
            sig = M.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
            a = (M / sig).abs()
            s = torch.where(M >= 0, 1.0, -1.0)
            q = s * torch.where(a < 0.5006, 0.2451, torch.where(a < 1.0500, 0.7560, torch.where(a < 1.7480, 1.3440, 2.1520)))
            alpha = (M * q).sum(dim=-1, keepdim=True) / q.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-8)
            return q * alpha
        raise ValueError(mode)

    out = []
    for ch in chunks:
        gf, uf, df = ch["g_full"].float(), ch["u_full"].float(), ch["dn_full"].float()
        dt = ch["g_full"].dtype
        # Rotate `G, U [be, C, D]` and `D^T [be, C, D]`:
        def _rot_q_unrot(W: torch.Tensor) -> torch.Tensor:
            if double_sided:
                Wr = torch.matmul(torch.matmul(H_C, W), H_D)
                Wq = _quant_matrix(Wr, q_mode)
                return torch.matmul(torch.matmul(H_C.T, Wq), H_D.T)
            else:
                Wr = torch.matmul(W, H_D)
                Wq = _quant_matrix(Wr, q_mode)
                return torch.matmul(Wq, H_D.T)

        gf_q = _rot_q_unrot(gf)
        uf_q = _rot_q_unrot(uf)
        df_q = _rot_q_unrot(df.transpose(1, 2).contiguous()).transpose(1, 2).contiguous()
        if "unitd" in q_mode:
            dn = df_q.norm(dim=1, keepdim=True).clamp_min(1e-8)
            df_q = (df_q / dn) * dn.mean()
        out.append({"e0": ch["e0"], "e1": ch["e1"], "g_full": gf_q.to(dt), "u_full": uf_q.to(dt), "dn_full": df_q.to(dt)})
    return out


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(0)
    H32 = build_sylvester_hadamard(32, torch.device("cpu"))
    H16 = build_sylvester_hadamard(16, torch.device("cpu"))
    orth_err = float((H32 @ H32.T - torch.eye(32)).abs().max().item())
    assert orth_err < 1e-5
    # Verify spiky matrix kurtosis drops dramatically under double-sided Hadamard:
    W_spiky = torch.randn(1, 16, 32) * 0.1
    W_spiky[0, 0, 0] = 50.0
    k_before = float((W_spiky.pow(4).mean() / W_spiky.pow(2).mean().pow(2)).item())
    W_rot = torch.matmul(torch.matmul(H16, W_spiky), H32)
    k_after = float((W_rot.pow(4).mean() / W_rot.pow(2).mean().pow(2)).item())
    assert k_after < 5.0 and k_before > 100.0
    print(f"[zt_final_12 SMOKE PASS] Hadamard orth_err={orth_err:.2e}, spike kurtosis {k_before:.1f} -> {k_after:.2f}!")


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
    wlm_proj = build_wlm_gauge_projectors(engine.lm_head_weight, tok)
    H_D = build_sylvester_hadamard(D, dev)       # [2048, 2048]
    H_C = build_sylvester_hadamard(512, dev)     # [512, 512]

    # Pure `0`-token router left-singular basis `U_wt_25`:
    U_wt_25: List[torch.Tensor] = []
    with torch.no_grad():
        for L in range(25):
            r_c = rw_orig[L] - rw_orig[L].mean(dim=0, keepdim=True)
            u_r, _, _ = torch.linalg.svd(r_c.double(), full_matrices=False)
            ones_v = torch.full((256, 1), 1.0 / 16.0, dtype=torch.float64, device=dev)
            Q_wt, _ = torch.linalg.qr(torch.cat([ones_v, u_r[:, :255]], dim=1), mode="reduced")
            U_wt_25.append(Q_wt.float().cpu())

    CRIT_ORDER = [14, 0, 11, 1, 23, 7, 2, 6, 9, 15, 8, 5, 21, 17, 10, 16, 22, 18, 20, 24, 13, 4, 3, 12, 19]

    @torch.no_grad()
    def eval_fn(label: str, layer_fn, sh_scale: float = 1.0, check_proj_nl: bool = False) -> Dict[str, Any]:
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
            if L < 25 and sh_scale != 1.0:
                sh_o = sh_o * float(sh_scale)
            co = torch.zeros_like(mf) if L >= 25 else layer_fn(L, mf.float()).to(engine.dtype)
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        hf = engine.final_mixer(hp).float()
        h_dec = torch.stack([hf[i, lp_list[i]] for i in range(Bp)], dim=0)

        def _score(h_in: torch.Tensor, tag: str) -> Dict[str, Any]:
            lg_dec = F.linear(h_in.to(engine.lm_head_weight.dtype), engine.lm_head_weight).float().cpu()
            sm = score_variant_logits(lg_dec, probes, tok)["summary"]
            ov, tr = sm["overall_reasoning"], sm["trivia_trap"]
            r = {
                "ch": round(100 * ov["choice_acc"], 1),
                "t1": round(100 * ov["top1_acc"], 1),
                "ded_ch": round(100 * sm["deduction"]["choice_acc"], 1),
                "ded_t1": round(100 * sm["deduction"]["top1_acc"], 1),
                "cf_ch": round(100 * sm["counterfactual"]["choice_acc"], 1),
                "cf_t1": round(100 * sm["counterfactual"]["top1_acc"], 1),
                "cs_ch": round(100 * sm["code_state"]["choice_acc"], 1),
                "cs_t1": round(100 * sm["code_state"]["top1_acc"], 1),
                "p": round(ov["mean_prob"], 3),
                "m": round(ov["mean_margin"], 2),
                "triv": round(100 * tr["top1_acc"], 1),
                "col": round(100 * ov.get("top1_collapse_rate", 0.0), 1),
                "dom": ov.get("dominant_top1", ""),
            }
            print(
                f"  [{tag:<42}] ch={r['ch']:4.1f}%(D{r['ded_ch']:3.0f}/C{r['cf_ch']:3.0f}/P{r['cs_ch']:3.0f}) "
                f"t1={r['t1']:4.1f}%(D{r['ded_t1']:3.0f}/C{r['cf_t1']:3.0f}/P{r['cs_t1']:3.0f}) "
                f"p={r['p']:.3f} m={r['m']:+5.2f} TRIV={r['triv']:4.1f}% col={r['col']:4.1f}%({r['dom']!r})",
                flush=True,
            )
            return r

        res = _score(h_dec, label)
        if check_proj_nl:
            res["proj_nl"] = _score(project_out_orthonormal(h_dec, wlm_proj["nl_row"]), f"{label} + proj_nl")
        return res

    # =========================================================================
    # PART 1: DISSECTING `CollapsedDU_U16` (`100%` Ded!) & EXACT `a_0 / a_1 / a_2` ROUTED-VS-UNROUTED SPLIT!
    # =========================================================================
    print("\n=== [PART 1A: `CollapsedDU_0Tok_U16` FINE SCALE & GAUGE CHECK] ===", flush=True)
    p1: Dict[str, Any] = {}
    for sc, sh_s in [(0.08, 1.0), (0.15, 1.0), (0.15, 1.3), (0.22, 1.0)]:
        def _mk_u16(s_v=sc):
            def _f(L: int, mf: torch.Tensor) -> torch.Tensor:
                ch = dequant_chunks_any(engine.moe_nf4[L], dev)
                p = make_poly_router_weights(mf, rw_orig[L], "softmax", 0.50)
                Um = U_wt_25[L][:, :16].to(dev)
                p = (p @ Um) @ Um.T
                y = eval_routed_linear_chunks(ch, mf, p, s_v, "du")
                del ch
                _, y = project_tangential_radial(y, mf)
                return apply_turning_angle_cap(y, mf, 1.0)
            return _f
        p1[f"U16_s{sc}_sh{sh_s}"] = eval_fn(f"CollapsedDU_U16_s{sc}_sh{sh_s}", _mk_u16(), sh_scale=sh_s, check_proj_nl=(sc == 0.15 and sh_s == 1.0))

    print("\n=== [PART 1B: EXACT `0`-TOKEN `a_0 / a_1 / a_2` ROUTED-VS-UNROUTED SPLIT (`Poly2` Base = `94.4%`!)] ===", flush=True)
    def _mk_split(p0_kind: str, p1_kind: str, p2_kind: str):
        def _f(L: int, mf: torch.Tensor) -> torch.Tensor:
            ch = dequant_chunks_any(engine.moe_nf4[L], dev)
            p_soft = make_poly_router_weights(mf, rw_orig[L], "softmax", 0.50)
            p_unr = torch.full_like(p_soft, 1.0 / 256.0)
            Um16 = U_wt_25[L][:, :16].to(dev)
            p_u16 = (p_soft @ Um16) @ Um16.T
            def _pick(k: str) -> Optional[torch.Tensor]:
                if k == "zero": return None
                if k == "soft": return p_soft
                if k == "unr": return p_unr
                if k == "u16": return p_u16
                raise ValueError(k)
            y = torch.zeros_like(mf)
            p0, p1m, p2m = _pick(p0_kind), _pick(p1_kind), _pick(p2_kind)
            if p0 is not None:
                y.add_(eval_chunks_with_custom_weights(ch, mf, p0, 2.0, (a0, 0.0, 0.0)))
            if p1m is not None:
                y.add_(eval_chunks_with_custom_weights(ch, mf, p1m, 2.0, (0.0, a1, 0.0)))
            if p2m is not None:
                y.add_(eval_chunks_with_custom_weights(ch, mf, p2m, 2.0, (0.0, 0.0, a2)))
            del ch
            _, y = project_tangential_radial(y, mf)
            return apply_turning_angle_cap(y, mf, 1.0)
        return _f

    for nm, k0, k1, k2 in [
        ("S1_RoutedA0_UnrA1A2", "soft", "unr", "unr"),
        ("S2_U16A0_UnrA1A2", "u16", "unr", "unr"),
        ("S3_UnrA0_RoutedA1A2", "unr", "soft", "soft"),
        ("S4_ZeroA0_RoutedA1A2", "zero", "soft", "soft"),
        ("S5_RoutedA0A1_UnrA2", "soft", "soft", "unr"),
        ("S6_RoutedA0A1_ZeroA2_Poly1", "soft", "soft", "zero"),
        ("S7_RoutedA0A2_ZeroA1", "soft", "zero", "soft"),
        ("S8_RoutedA0A1_U16A2", "soft", "soft", "u16"),
    ]:
        p1[nm] = eval_fn(nm, _mk_split(k0, k1, k2))

    # =========================================================================
    # PART 2: `0`-TOKEN KRONECKER / BLOCK-FACTOR RANK X-RAY OF `(G_e, U_e, D_e)`!
    # =========================================================================
    print("\n=== [PART 2: `0`-TOKEN KRONECKER / BLOCK-FACTOR RANK X-RAY (`512x2048` -> `(32x64) x (16x32)`)] ===", flush=True)
    p2_kron: Dict[str, Any] = {}
    with torch.no_grad():
        for L in (0, 10, 14, 22):
            ch = dequant_chunks_any(engine.moe_nf4[L], dev)
            g_all = torch.cat([c["g_full"] for c in ch], dim=0).float()  # [256, 512, 2048]
            d_all = torch.cat([c["dn_full"] for c in ch], dim=0).float() # [256, 2048, 512]
            del ch
            ek_g, r8_g, ek_d, r8_d = [], [], [], []
            for e in range(0, 256, 32):
                # Van Loan Kronecker rearrangement: [32, 16, 64, 32] -> [32*64, 16*32] = [2048, 512]!
                Kg = g_all[e].view(32, 16, 64, 32).permute(0, 2, 1, 3).reshape(2048, 512)
                Kd = d_all[e].T.contiguous().view(32, 16, 64, 32).permute(0, 2, 1, 3).reshape(2048, 512)
                eg, _, r8g, _, _ = _svd_spec_stats(torch.linalg.svdvals(Kg))
                ed, _, r8d, _, _ = _svd_spec_stats(torch.linalg.svdvals(Kd))
                ek_g.append(eg); r8_g.append(r8g); ek_d.append(ed); r8_d.append(r8d)
            p2_kron[f"L{L:02d}"] = {
                "G_kron_eff_r80": [round(sum(ek_g)/8, 1), round(sum(r8_g)/8, 1)],
                "D_kron_eff_r80": [round(sum(ek_d)/8, 1), round(sum(r8_d)/8, 1)],
            }
            print(f"  [L{L:02d}] Kronecker(32x64 @ 16x32): G_eff={p2_kron[f'L{L:02d}']['G_kron_eff_r80'][0]}/512 (r80={p2_kron[f'L{L:02d}']['G_kron_eff_r80'][1]}) | D_eff={p2_kron[f'L{L:02d}']['D_kron_eff_r80'][0]}/512 (r80={p2_kron[f'L{L:02d}']['D_kron_eff_r80'][1]})", flush=True)
            del g_all, d_all

    # =========================================================================
    # PART 3: `0`-TOKEN ORTHOGONAL HADAMARD ROTATION + DIRECTIONAL LATTICE (`1.58-bit / 2-bit / 3-bit`) + SPARSE FLOORS!
    # =========================================================================
    print("\n=== [PART 3: `0`-TOKEN HADAMARD-INCOHERENT DIRECTIONAL QUANTIZATION (`1.58-bit / 2-bit / 3-bit` + `KeepTop20/18/16`!)] ===", flush=True)
    p3_had: Dict[str, Any] = {}
    for nm, qm, dbl, top_k in [
        ("H1_Had2S_1p58bit_Tern_25L", "tern_1p58", True, 25),
        ("H2_Had2S_2bit_Lloyd_25L", "lloyd_2bit", True, 25),
        ("H3_Had2S_2bit_Lloyd_UnitD_25L", "lloyd_2bit_unitd", True, 25),
        ("H4_Had2S_2bit_G64_25L", "lloyd_2bit_g64", True, 25),
        ("H5_Had1S_2bit_G64_25L", "lloyd_2bit_g64", False, 25),
        ("H6_Had2S_3bit_UnitD_25L", "lloyd_3bit_unitd", True, 25),
        ("H7_Had2S_2bit_G64_Top20L", "lloyd_2bit_g64", True, 20),
        ("H8_Had2S_2bit_G64_Top18L", "lloyd_2bit_g64", True, 18),
        ("H9_Had2S_3bit_UnitD_Top20L", "lloyd_3bit_unitd", True, 20),
        ("H10_BF16_Top20L_Zero5", "none", False, 20),
        ("H11_BF16_Top18L_Zero7", "none", False, 18),
    ]:
        act_set = set(range(25)) if top_k >= 25 else set(CRIT_ORDER[:top_k])
        def _mk_had(q_m=qm, db=dbl, aset=act_set):
            def _f(L: int, mf: torch.Tensor) -> torch.Tensor:
                if L not in aset:
                    return torch.zeros_like(mf)
                ch = dequant_chunks_any(engine.moe_nf4[L], dev)
                if q_m != "none":
                    ch = hadamard_quant_chunks(ch, H_D, H_C, q_m, double_sided=db)
                p = make_poly_router_weights(mf, rw_orig[L], "softmax", 0.50)
                y = eval_chunks_with_custom_weights(ch, mf, p, 2.0, c2)
                del ch
                _, y = project_tangential_radial(y, mf)
                return apply_turning_angle_cap(y, mf, 1.0)
            return _f
        p3_had[nm] = eval_fn(nm, _mk_had())

    out = {
        "phase": "zt_final_12_u16_quad_split_kronecker_and_hadamard",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "p1_u16_and_term_splits": p1,
        "p2_kronecker_xray": p2_kron,
        "p3_hadamard_and_sparse": p3_had,
    }
    _atomic_json_save(out, out_dir / "zt_final_12_u16_quad_split_kronecker_and_hadamard.json")
    print(f"\n[DONE] ZT-Final 12 complete in {(time.time()-t0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
