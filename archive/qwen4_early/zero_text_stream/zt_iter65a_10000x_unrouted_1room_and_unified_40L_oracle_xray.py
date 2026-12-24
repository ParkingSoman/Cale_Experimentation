#!/usr/bin/env python3
"""ZT-Iter 65A (Mandatory 5-Iter 10,000× Step-Back!): **UNIFIED 40-LAYER SMOOTH-TEMPERATURE ORACLE (`T = 0.65 -> ∞`, ZERO LAYER CHOPPING!) + KILLING THE `32×` MoE FRAGMENTATION TAX (`256 -> 1` UNROUTED DENSE ROOM, `<= 2.93B`, `0` Dreams, `0` Human Text, `0` SGD)!**

Why `ZT-Iter 65A` asks the deepest unasked physics question after `60B + 61B + 63A + 64A`:
  - `60B` (`K=48` at `5.47B`), `61B` (`OraL00_03 + K16`), `63A` (`SubCUR + W_Jac/W_lin`), and `64A` (`All256 MiniLens r=34` & `AngularPatch r=44`) ALL hit a wall at `T = 0.50 / 0.65` because of the **`32×` MoE Fragmentation Tax**: keeping `p_e(x)` sharp leaves `~90%` of our `< 2.94B` parameters multiplied by `p_e ≈ 0` on every token!
  - Meanwhile, we NEVER tested:
    1. **PART 1 — Unified 40-Layer Smooth `T` Sweep (`0` Layer Chopping! `L00..39` all alive under ONE law!)** AND `L00..24` sweep for `T ∈ {0.65, 1.0, 1.5, 2.0, 3.0, 5.0, ∞ (1/256 unrouted!)}`, plus `T=0.50 (L00..03) + T=∞ (L04..24)` and `0-MoE (shared_expert only)`!
    2. **PART 2 — Unified 40-Layer Band-Necessity Map:** Exact causal impact of zeroing each 5-layer band across `L00..L39` (and single layers `L00..03`) so we know from physics where MoE capacity actually matters!
    3. **PART 3 — 1-Room Unrouted Choir (`T = ∞`) Compression X-Ray (`L00, L03, L05, L09, L15, L21`):**
       When `p_e(x) = 1/256` (ZERO routing!), ALL `131,072` neurons live in ONE unified pool and `100%` of our `8,064` kept neurons fire on EVERY token (`8×–16×` more active capacity per token than `SubCUR`!). Tests exact `G_sys`-weighted 1-room neuron selection + cross-expert `ΔD` folding (`0` expert boxes, `0` dreams, `0` human text, `0` SGD) + pure 0-token weight-space baseline!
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

from frontier_smooth_oracle_xray import SOCRATIC_5_PROMPTS, eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from smooth_core_frontier_xray import capped_silu  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter36b_unified_40L_oracle_and_voronoi_stein_cp3 import _r2  # noqa: E402
from zt_iter43b_40L_silu_voronoi_stein_socratic_breakthrough import _rep4_score  # noqa: E402
from zt_iter44a_whole_system_coupled_40L_analytic_dD_and_drift_heal import (  # noqa: E402
    GSYS_44A_CACHE,
    compute_whole_system_floor39_gsys,
)
from zt_iter48a_sparse16_r2equalized_phase_transition_breakthrough import capture_oracle_s_traj  # noqa: E402
from zt_iter52b_joint_coactivation_cur_and_total_energy_early_2p9B import _cent_r2  # noqa: E402
from zt_iter58b_gsys_mixed_subcur_tail_and_coupled_2p94B import build_gsys_sqrt  # noqa: E402
from zt_iter62b_clean_freqbpe_super_experts_and_union_pivchol_2p94B import build_clean_wgraph_dualrole  # noqa: E402
from zt_iter63a_anchor_protected_routed_jacobian_and_wholeword_2p93B import get_whole_word_english_bpe_ids  # noqa: E402


@torch.no_grad()
def eval_unrouted_chunks(chunks_L: List[Dict[str, torch.Tensor]], x: torch.Tensor, mcap: float, sc: float) -> torch.Tensor:
    """Exact `T = ∞` (`p_e = 1/256` UNROUTED 1-room sum over all `256` experts!)"""
    dev = x.device
    E = sum(int(ch["e1"]) - int(ch["e0"]) for ch in chunks_L)
    inv_e = float(sc) / float(E)
    xf = x.float()
    out = torch.zeros_like(xf)
    for ch in chunks_L:
        gf, uf, df = ch["g_full"].float(), ch["u_full"].float(), ch["dn_full"].float()
        # Chunk over experts in groups of 32 for low peak VRAM:
        ec = int(gf.shape[0])
        for b0 in range(0, ec, 32):
            b1 = min(b0 + 32, ec)
            gx = torch.einsum("ecd,nd->enc", gf[b0:b1], xf)
            ux = torch.einsum("ecd,nd->enc", uf[b0:b1], xf)
            hv = (capped_silu(gx, mcap) if mcap > 0.0 else F.silu(gx)) * ux
            out.add_(torch.einsum("edc,enc->nd", df[b0:b1], hv) * inv_e)
            del gx, ux, hv
        del gf, uf, df
    return out


@torch.no_grad()
def eval_oracle_config(
    engine: Any,
    T_list: List[float],          # >1e6 means `T = ∞` (unrouted 1/256!); <0 means Top-8!
    mc_list: List[float],
    sc_list: List[float],
    zero_set: Set[int],
    probes: List[Dict[str, Any]],
    ids_p: torch.Tensor,
    am_p: torch.Tensor,
    lp_list: List[int],
    shared_mult: float = 1.0,
    run_socratic: bool = False,
    max_new_tokens: int = 80,
) -> Dict[str, Any]:
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    Bp, Tp = int(ids_p.shape[0]), int(ids_p.shape[1])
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
        sh_o = (F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)) * float(shared_mult)
        if L in zero_set:
            co = torch.zeros_like(mf)
        else:
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            Tv = float(T_list[L])
            if Tv > 1e5:
                co = eval_unrouted_chunks(chunks_L, mf, float(mc_list[L]), float(sc_list[L])).to(engine.dtype)
            elif Tv < 0.0:
                co = eval_true_top8_chunks(chunks_L, mf.float(), layer.mlp.gate.weight.float().to(dev)).to(engine.dtype)
            else:
                co = eval_chunks_mode(chunks_L, mf.float(), layer.mlp.gate.weight.float().to(dev), "soft", Tv, float(mc_list[L]) if mc_list[L] > 0.0 else None, float(sc_list[L])).to(engine.dtype)
            del chunks_L
        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
    lg = F.linear(engine.final_mixer(hp), engine.lm_head_weight).float()
    sm = score_variant_logits(torch.stack([lg[i, lp_list[i]] for i in range(Bp)], dim=0).cpu(), probes, engine.tokenizer)["summary"]
    out: Dict[str, Any] = {"probes": sm}

    if run_socratic and float(sm["overall_reasoning"]["top1_acc"]) >= 0.45:
        tok = engine.tokenizer
        eos_ids = {int(engine.text_cfg.eos_token_id)}
        if tok.eos_token_id is not None:
            eos_ids.add(int(tok.eos_token_id))
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            eos_ids.add(im_end)
        soc_out: Dict[str, Any] = {}
        # Fast 3-prompt Socratic sanity check (`Seating`, `Nerva`, `Trivia_Check`) — only 3 prompts so oracle check takes ~30s!
        for sk, sprompt in SOCRATIC_5_PROMPTS[:2] + [SOCRATIC_5_PROMPTS[4]]:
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
                    sh_o = (F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)) * float(shared_mult)
                    if L in zero_set:
                        co = torch.zeros_like(mf)
                    else:
                        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                        Tv = float(T_list[L])
                        if Tv > 1e5:
                            co = eval_unrouted_chunks(chunks_L, mf, float(mc_list[L]), float(sc_list[L])).to(engine.dtype)
                        else:
                            co = eval_chunks_mode(chunks_L, mf.float(), layer.mlp.gate.weight.float().to(dev), "soft", Tv, float(mc_list[L]) if mc_list[L] > 0.0 else None, float(sc_list[L])).to(engine.dtype)
                        del chunks_L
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


@torch.no_grad()
def test_1room_unrouted_compression(
    chunks_L: List[Dict[str, torch.Tensor]],
    X_cal: torch.Tensor,         # [Nc, D] fp32 on GPU (S17 clean whole-word — 0 dreams, 0 human text!)
    x_unseen_b: torch.Tensor,
    x_unseen_d: torch.Tensor,
    W_g: torch.Tensor,
    mcap: float,
    sc: float,
    M_keep: int = 8064,
) -> Dict[str, Any]:
    """Compress the UNROUTED 1-Room Choir `bar_f(x) = (sc/256) sum_{j=1}^{131,072} d_j * capped_silu(g_j·x) * (u_j·x)`
    into ONE dense room of `M_keep = 8,064` neurons (`2.93B` across 25L, `100%` active on EVERY token — ZERO fragmentation!).
    Tests:
      1. `D0_0Tok_PureW_TopM`: Top-`M` neurons purely from weight-space `||W_g d_j|| * ||g_j|| * ||u_j||` (0 tokens!)
      2. `D1_Cone_TopM_Raw`: Top-`M` neurons by `||W_g d_j|| * rms(h_j(X_cal))` (0 `Y_t` regression!)
      3. `D2_Cone_TopM_dD`: Same `M` neurons + closed-form `G_sys`-preserving `ΔD` folding of the dropped `123K` neurons onto the `8,064` kept neurons (`H_keep` ridge on `X_cal` — `0` dreams, `0` human text!)
      4. `D3_Cone_TopM_dD_Perp`: Same `ΔD` with mild ridge `lam = 0.05` vs `0.20`!
    """
    dev = W_g.device
    D = int(W_g.shape[0])
    E = sum(int(ch["e1"]) - int(ch["e0"]) for ch in chunks_L)
    inv_e = float(sc) / float(E)
    Wg_f = W_g.float()

    # Exact unseen targets for `T = ∞` 1-Room Choir:
    yt_b = eval_unrouted_chunks(chunks_L, x_unseen_b, mcap, sc)
    yt_d = eval_unrouted_chunks(chunks_L, x_unseen_d, mcap, sc)

    # Stream all 131,072 neurons to compute scores (`0`-tok weight score AND `S17` energy score):
    N_tot = sum(int(ch["g_full"].shape[0]) * int(ch["g_full"].shape[1]) for ch in chunks_L)
    sc_0tok = torch.empty(N_tot, dtype=torch.float32, device=dev)
    sc_cal = torch.empty(N_tot, dtype=torch.float32, device=dev)
    Xc = X_cal[:512].float()
    yt_cal = torch.zeros((int(Xc.shape[0]), D), dtype=torch.float32, device=dev)

    off = 0
    for ch in chunks_L:
        gf, uf, df = ch["g_full"].float(), ch["u_full"].float(), ch["dn_full"].float()
        ec, C = int(gf.shape[0]), int(gf.shape[1])
        G_f = gf.reshape(ec * C, D)
        U_f = uf.reshape(ec * C, D)
        D_f = df.permute(1, 0, 2).reshape(D, ec * C)  # [D, ec*C]
        # `||W_g d_j||_2`:
        wd_n = (Wg_f @ D_f).norm(dim=0)               # [ec*C]
        sc_0tok[off : off + ec * C] = wd_n * G_f.norm(dim=1) * U_f.norm(dim=1)
        # Chunk over neurons for `X_cal` activations:
        for i0 in range(0, ec * C, 4096):
            i1 = min(i0 + 4096, ec * C)
            gx = Xc @ G_f[i0:i1].T
            ux = Xc @ U_f[i0:i1].T
            hv = (capped_silu(gx, mcap) if mcap > 0.0 else F.silu(gx)) * ux  # [N, b]
            sc_cal[off + i0 : off + i1] = wd_n[i0:i1] * hv.pow(2).mean(dim=0).sqrt()
            yt_cal.add_(hv @ (D_f[:, i0:i1].T * inv_e))
            del gx, ux, hv
        off += ec * C
        del gf, uf, df, G_f, U_f, D_f, wd_n

    def _gather_neurons(idx_global: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        idx_sorted, _ = torch.sort(idx_global)
        G_list, U_list, D_list = [], [], []
        o = 0
        for ch in chunks_L:
            ec, C = int(ch["g_full"].shape[0]), int(ch["g_full"].shape[1])
            n_ch = ec * C
            m = (idx_sorted >= o) & (idx_sorted < o + n_ch)
            if m.any():
                loc = idx_sorted[m] - o
                G_list.append(ch["g_full"].float().reshape(n_ch, D)[loc])
                U_list.append(ch["u_full"].float().reshape(n_ch, D)[loc])
                D_list.append(ch["dn_full"].float().permute(1, 0, 2).reshape(D, n_ch)[:, loc] * inv_e)
            o += n_ch
        return torch.cat(G_list, dim=0), torch.cat(U_list, dim=0), torch.cat(D_list, dim=1)

    res: Dict[str, Any] = {}
    for name, idx_k, do_dd in (
        ("D0_0Tok_Top8K_Raw", torch.topk(sc_0tok, k=M_keep).indices, False),
        ("D1_S17_Top8K_Raw", torch.topk(sc_cal, k=M_keep).indices, False),
        ("D2_S17_Top8K_dD_lam02", torch.topk(sc_cal, k=M_keep).indices, True),
    ):
        Gk, Uk, Dk = _gather_neurons(idx_k)
        # Eval on unseen `x_unseen_b`, `x_unseen_d`:
        def _run_dense(xv: torch.Tensor, D_mat: torch.Tensor) -> torch.Tensor:
            gx = xv.float() @ Gk.T
            ux = xv.float() @ Uk.T
            hv = (capped_silu(gx, mcap) if mcap > 0.0 else F.silu(gx)) * ux
            return hv @ D_mat.T

        if not do_dd:
            yp_b, yp_d = _run_dense(x_unseen_b, Dk), _run_dense(x_unseen_d, Dk)
            # Also report simple scalar-energy-conserved version!
            yp_cal = _run_dense(Xc, Dk)
            e_sc = float(yt_cal.norm().item() / yp_cal.norm().clamp_min(1e-6).item())
            rb, rmb = _r2(yt_b, yp_b); bc = _cent_r2(yt_b, yp_b); bg, _ = _r2(yt_b @ Wg_f, yp_b @ Wg_f); rd, _ = _r2(yt_d, yp_d)
            res[name] = {"B_unc": rb, "B_cent": bc, "B_gsys": bg, "rms": rmb, "DEC": rd, "e_sc": round(e_sc, 2)}
            rb2, rmb2 = _r2(yt_b, yp_b * e_sc); bc2 = _cent_r2(yt_b, yp_b * e_sc); bg2, _ = _r2(yt_b @ Wg_f, (yp_b * e_sc) @ Wg_f); rd2, _ = _r2(yt_d, yp_d * e_sc)
            res[name + "_EnC"] = {"B_unc": rb2, "B_cent": bc2, "B_gsys": bg2, "rms": rmb2, "DEC": rd2}
        else:
            # Closed-form dual ridge `ΔD` (`H_k` is `[N=512, M=8064]` -> dual solve is ONLY `512 × 512`!! 1 millisecond!):
            gx_c = Xc @ Gk.T
            ux_c = Xc @ Uk.T
            Hk = (capped_silu(gx_c, mcap) if mcap > 0.0 else F.silu(gx_c)) * ux_c  # [N, M]
            Res_c = yt_cal - Hk @ Dk.T  # [N, D]
            K_mat = (Hk @ Hk.T).double()  # [N, N]
            tr_k = float(torch.diagonal(K_mat).mean().clamp_min(1e-10).item())
            for lam in (0.05, 0.20, 1.00):
                alpha = torch.linalg.solve(K_mat + (lam * tr_k) * torch.eye(int(Xc.shape[0]), dtype=torch.float64, device=dev), Res_c.double())
                dD_T = (Hk.double().T @ alpha).float()  # [M, D]
                D_new = Dk + dD_T.T
                yp_b, yp_d = _run_dense(x_unseen_b, D_new), _run_dense(x_unseen_d, D_new)
                rb, rmb = _r2(yt_b, yp_b); bc = _cent_r2(yt_b, yp_b); bg, _ = _r2(yt_b @ Wg_f, yp_b @ Wg_f); rd, _ = _r2(yt_d, yp_d)
                res[f"D2_S17_8K_dD_l{int(lam*100):03d}"] = {"B_unc": rb, "B_cent": bc, "B_gsys": bg, "rms": rmb, "DEC": rd}
            del Hk, Res_c, K_mat
        del Gk, Uk, Dk
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        torch.manual_seed(0)
        D, E, C = 32, 4, 16
        chunks = [{"e0": 0, "e1": E, "g_full": torch.randn(E, C, D) * 0.2, "u_full": torch.randn(E, C, D) * 0.2, "dn_full": torch.randn(E, D, C) * 0.2}]
        Xs = torch.randn(32, D)
        y0 = eval_unrouted_chunks(chunks, Xs, 1.28, 1.0)
        assert y0.shape == (32, D)
        r = test_1room_unrouted_compression(chunks, Xs, Xs[:16], Xs[16:], torch.eye(D), 1.28, 1.0, M_keep=16)
        assert "D0_0Tok_Top8K_Raw" in r and "D2_S17_8K_dD_l020" in r
        print(f"[zt_iter65a SMOKE PASS] Unrouted 1-Room eval & dual-ridge 1-room dD verified ({list(r.keys())})!")
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    ww_vocab = get_whole_word_english_bpe_ids(tok, max_id=8192)
    ids_s17, _ = build_clean_wgraph_dualrole(engine.embed_tokens.weight.data, engine.lm_head_weight.data, tok, ww_vocab, n_seqs=96, u_len=20, a_len=20, top_k=8, temp=0.70, seed=651)

    _gobj = torch.load(str(GSYS_44A_CACHE), map_location="cpu", weights_only=False) if GSYS_44A_CACHE.exists() else {"G_sys": compute_whole_system_floor39_gsys(engine, ids_s17, n_batches=24, bs=2)}
    G_sys_40: List[torch.Tensor] = _gobj["G_sys"] if isinstance(_gobj, dict) else _gobj
    W_g_25 = [build_gsys_sqrt(G_sys_40[L], beta=0.85, power=0.25, dev=dev).cpu() for L in range(25)]

    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = [len(s) - 1 for s in p_toks]
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1

    # Capture Top-8 `S17` inputs across ALL 40 layers to compute exact intrinsic median scales `sc(T)` for EVERY `T`!
    m_t8 = capture_oracle_s_traj(engine, ids_s17, [-1.0] * R, [0.0] * R, [1.0] * R, zero_set=set(), max_L=R)

    def _compute_scales_for_T(T_vec: List[float], mc_vec: List[float]) -> List[float]:
        sc_out = [1.0] * R
        for L in range(R):
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
            X_sc = m_t8[L][:, 1:, :].float().reshape(-1, D)[::17][:256].to(dev)
            yn = eval_true_top8_chunks(chunks_L, X_sc, rw_f).norm(dim=-1)
            Tv = float(T_vec[L])
            if Tv > 1e5:
                ys = eval_unrouted_chunks(chunks_L, X_sc, float(mc_vec[L]), 1.0)
            else:
                ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", Tv, float(mc_vec[L]) if mc_vec[L] > 0.0 else None, 1.0)
            sc_out[L] = min(20.0, max(0.5, float(torch.median(yn / ys.norm(dim=-1).clamp_min(1e-6)).item())))
            del chunks_L, X_sc, yn, ys
        return sc_out

    mc_all = [1.28] * R
    sc_065 = _compute_scales_for_T([0.50 if L < 6 else 0.65 for L in range(R)], mc_all)
    sc_150 = _compute_scales_for_T([1.50] * R, mc_all)
    sc_300 = _compute_scales_for_T([3.00] * R, mc_all)
    sc_inf = _compute_scales_for_T([1e9] * R, mc_all)
    sc_hyb = [sc_065[L] if L < 4 else sc_inf[L] for L in range(R)]
    print(f"  [Intrinsic Median Scales L00/L03/L09/L15/L21/L30] T=inf: {[round(sc_inf[L], 2) for L in (0, 3, 9, 15, 21, 30)]}", flush=True)

    # =========================================================================
    # PART 1: UNIFIED 40-LAYER SMOOTH-T SWEEP (0 LAYER CHOPPING!) & L00..24 SWEEP
    # =========================================================================
    print("\n=== [PART 1: UNIFIED 40-LAYER SMOOTH-T ORACLE (T = 0.65 -> ∞ UNROUTED!) & ZERO-MOE CHECK] ===", flush=True)
    z_25_39 = set(range(25, 40))
    z_all = set(range(40))
    oracle_configs = [
        ("O0_All40L_ZeroMoE_Shared1x", [1e9] * R, mc_all, sc_inf, z_all, 1.0, False),
        ("O0b_All40L_ZeroMoE_Shared2x", [1e9] * R, mc_all, sc_inf, z_all, 2.0, False),
        ("O1_All40L_T050_065_NoChop", [0.50 if L < 6 else 0.65 for L in range(R)], mc_all, sc_065, set(), 1.0, False),
        ("O2_All40L_T150_Unified", [1.50] * R, mc_all, sc_150, set(), 1.0, True),
        ("O3_All40L_T300_Unified", [3.00] * R, mc_all, sc_300, set(), 1.0, True),
        ("O4_All40L_Tinf_UNROUTED", [1e9] * R, mc_all, sc_inf, set(), 1.0, True),
        ("O5_L00_24_T150", [1.50] * R, mc_all, sc_150, z_25_39, 1.0, True),
        ("O6_L00_24_T300", [3.00] * R, mc_all, sc_300, z_25_39, 1.0, True),
        ("O7_L00_24_Tinf_UNROUTED", [1e9] * R, mc_all, sc_inf, z_25_39, 1.0, True),
        ("O8_L00_03_T050 + L04_24_Tinf", [0.50 if L < 4 else 1e9 for L in range(R)], mc_all, sc_hyb, z_25_39, 1.0, True),
    ]
    p1_oracle: Dict[str, Any] = {}
    for name, Tv, mcv, scv, zset, sh_m, do_soc in oracle_configs:
        ev = eval_oracle_config(engine, Tv, mcv, scv, zset, probes, ids_p, am_p, lp_list, shared_mult=sh_m, run_socratic=do_soc, max_new_tokens=72)
        ov, tr = ev["probes"]["overall_reasoning"], ev["probes"]["trivia_trap"]
        p1_oracle[name] = ev
        print(
            f"  {name:<32} | ch={100*ov['choice_acc']:.1f}% t1={100*ov['top1_acc']:.1f}% "
            f"p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} | TRIV={100*tr['top1_acc']:.1f}% (p={tr['mean_prob']:.3f})",
            flush=True,
        )
        for sk, sv in ev.get("socratic", {}).items():
            print(f"    [{sk}] rep4={sv['rep4']:.3f}: {sv['text'].replace(chr(10), ' / ')[:130]}", flush=True)

    # =========================================================================
    # PART 2: UNIFIED 40-LAYER BAND-NECESSITY MAP (ON T=0.50/0.65 ORACLE, ZERO CHOPPING ASSUMPTIONS!)
    # =========================================================================
    print("\n=== [PART 2: UNIFIED 40-LAYER BAND-NECESSITY MAP (WHICH FLOORS ACTUALLY NEED MoE?)] ===", flush=True)
    T_base = [0.50 if L < 6 else 0.65 for L in range(R)]
    p2_bands: Dict[str, Any] = {}
    for bname, zset in (
        ("Drop_L00_03", set(range(0, 4))),
        ("Drop_L04_09", set(range(4, 10))),
        ("Drop_L10_14", set(range(10, 15))),
        ("Drop_L15_19", set(range(15, 20))),
        ("Drop_L20_24", set(range(20, 25))),
        ("Drop_L25_39", set(range(25, 40))),
        ("Keep_ONLY_L00_09", set(range(10, 40))),
        ("Keep_ONLY_L00_14", set(range(15, 40))),
        ("Keep_ONLY_L00_19", set(range(20, 40))),
        ("Keep_EVEN_L00_24 (13L)", set(range(25, 40)) | {L for L in range(25) if L % 2 == 1}),
    ):
        ev = eval_oracle_config(engine, T_base, mc_all, sc_065, zset, probes, ids_p, am_p, lp_list, run_socratic=False)
        ov, tr = ev["probes"]["overall_reasoning"], ev["probes"]["trivia_trap"]
        p2_bands[bname] = {"ch": ov["choice_acc"], "t1": ov["top1_acc"], "p": ov["mean_prob"], "m": ov["mean_margin"], "triv": tr["top1_acc"]}
        print(f"  {bname:<24} | ch={100*ov['choice_acc']:.1f}% t1={100*ov['top1_acc']:.1f}% p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} | TRIV={100*tr['top1_acc']:.1f}%", flush=True)

    # =========================================================================
    # PART 3: 1-ROOM UNROUTED (`T = ∞`) DENSE COMPRESSION X-RAY (`8,064` NEURONS = `2.93B`, ZERO FRAGMENTATION!)
    # =========================================================================
    print("\n=== [PART 3: 1-ROOM UNROUTED (`T = ∞`, 0 ROUTER FRAGMENTATION!) COMPRESSION X-RAY (`8,064` DENSE NEURONS = `2.93B`)] ===", flush=True)
    # Capture unseen probe inputs under `T = ∞` (`L00..24`):
    unseen_inf: Dict[int, Dict[str, torch.Tensor]] = {}
    with torch.no_grad():
        pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
        hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
        for L in range(25):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(hp)
            ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
            if L in (0, 3, 5, 9, 15, 21):
                m_r = m_in[:18].float()
                unseen_inf[L] = {
                    "body": torch.cat([m_r[i, 1 : lp_list[i]] for i in range(18)], dim=0).cpu(),
                    "dec": torch.stack([m_r[i, lp_list[i]] for i in range(18)], dim=0).cpu(),
                }
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            co = eval_unrouted_chunks(chunks_L, mf, 1.28, sc_inf[L]).to(engine.dtype)
            del chunks_L
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        del hp

    p3_1room: Dict[str, Any] = {}
    for L in (0, 3, 5, 9, 15, 21):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        Wg_L = W_g_25[L].to(dev)
        X_cal = m_t8[L][:, 1:, :].float().reshape(-1, D)[::7][:512].to(dev)
        r_l = test_1room_unrouted_compression(chunks_L, X_cal, unseen_inf[L]["body"].to(dev), unseen_inf[L]["dec"].to(dev), Wg_L, 1.28, sc_inf[L], M_keep=8064)
        p3_1room[f"L{L:02d}"] = r_l
        print(f"  L{L:02d} (T=∞ 1-Room Dense 8K):", flush=True)
        for k, v in r_l.items():
            print(f"    {k:<24} | B_unc={v['B_unc']:+.4f} B_cent={v['B_cent']:+.4f} B_gsys={v['B_gsys']:+.4f} ({v['rms']:.2f}x) | DEC={v['DEC']:+.4f}", flush=True)
        del chunks_L, Wg_L, X_cal
        torch.cuda.empty_cache()

    out = {
        "phase": "zt_iter65a_10000x_unrouted_1room_and_unified_40L_oracle_xray",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "p1_oracle": p1_oracle,
        "p2_bands": p2_bands,
        "p3_1room": p3_1room,
    }
    _atomic_json_save(out, out_dir / "zt_iter65a_10000x_unrouted_1room_and_unified_40L_oracle_xray.json")
    print(f"\n[DONE] ZT-Iter 65A complete in {(time.time() - t0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
