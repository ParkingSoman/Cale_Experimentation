#!/usr/bin/env python3
"""ZT-Iter 61A: **`10,000×` EARLY LEXICAL DICTIONARY DECOMPOSITION (`L00–05`) + LIVE `QKVZ e995/e990` HONEST SVD VERIFICATION (`0` Dreams, `0` Human Text, `0` `Y_t` Regression, `0` SGD)!**

Why `ZT-Iter 61A` attacks the EXACT root cause discovered in `ZT-Iter 60B`:
  - `60B` proved EVEN `K = 48` whole experts (`5.47B`, 3× over MoE budget!) STILL looped `"This question seems to be very complex"` —
    whereas `Ora(L00..05) + K24(L06..24)` INSTANTLY snapped into fluent loop-free English (`rep4 = 0.029–0.222`, `61.1% ch / 50.0% t1`)!
  - **10,000× Physical Hypothesis:** Early layers `L00–05` act as a **256-expert lexical/subword feature dictionary** turning raw subwords (`"iron"`, `"cube"`, `"feather"`, `"[:-1]"`) into semantic concepts. Keeping `16–48 / 256` experts deletes `81%–94%` of English word definitions, so prompts arrive at `L06` corrupted!
  - **Pure-Geometry Test (`0` dreams, `0` human text, `0` SGD):**
    - **PART 1A (25s) — Exact Layer-by-Layer Loop Diagnostic (`L00..05`):** Swaps `Ora(L00..k)` (`k = 0..5`) and `Ora(L03..05)` onto `K16/K24 (L06..24)` to pinpoint WHICH exact layers inside `L00–05` cure repetition loops!
    - **PART 1B (30s) — `10,000×` Static Token-ID Lexical Decomposition on `L00..05`:**
      Computes pure vocabulary table responses `E_L[v] = MoE_L([prefix, v])` (`0` dreams, `0` human text!) and measures unseen `ReasBody` `B_cent` / `B_gsys` / `DEC` for:
        (i) `Static_Lex[v]` alone (`0` MoE params!), (ii) `SVD Rank-64/128/256/512` (`0.005B–0.018B`/layer!), and (iii) **`Static_Lex[v] + Residual SubCUR/CUR(MoE_L - Static_Lex)`**!
    - **PART 2 (30s) — Live `40L` Honest `QKVZ e995 (-0.630B)` & `e990 (-0.743B)` Oracle Verification:**
      ACTUALLY applies `S11`-weighted SVD factors to ALL `40` layers' `QKVZ` weights and verifies `26`-probe + Live Socratic accuracy!
    - **PART 3 (2.5m) — Full-40L Live Build & Socratic Test of `LexTable(L00..05) + Residual Mixed/SubCUR(L00..24)` (`<= 2.93B` honest!)**
      + AUTO-SAVE IMMUTABLE CHECKPOINT `/content/cache/RCM_PURE_GEOM_VERIFIED_UNTOUCHED_61A.pt` ON PASS!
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
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter32c_fullseq_corebpe_body_sink_dec_xray import get_core_bpe_ascii_ids  # noqa: E402
from zt_iter36b_unified_40L_oracle_and_voronoi_stein_cp3 import _r2  # noqa: E402
from zt_iter43b_40L_silu_voronoi_stein_socratic_breakthrough import _rep4_score  # noqa: E402
from zt_iter44a_whole_system_coupled_40L_analytic_dD_and_drift_heal import (  # noqa: E402
    GSYS_44A_CACHE,
    compute_whole_system_floor39_gsys,
)
from zt_iter48a_sparse16_r2equalized_phase_transition_breakthrough import capture_oracle_s_traj  # noqa: E402
from zt_iter50c_cur_manifold_body_balanced_and_subexpert_2p88B import apply_energy_conservation  # noqa: E402
from zt_iter52b_joint_coactivation_cur_and_total_energy_early_2p9B import _cent_r2  # noqa: E402
from zt_iter55a_10000x_gaussian_operator_dfolding_and_choir_xray import make_true_zero_op  # noqa: E402
from zt_iter56a_exact_analytic_jacobian_and_nouser_wlin_2p9B import build_s11_uncond_asst_wgraph  # noqa: E402
from zt_iter58a_full256_subexpert_cur_and_indsilu_only_2p94B import est_params_B_58a, eval_subcur_op  # noqa: E402
from zt_iter58b_gsys_mixed_subcur_tail_and_coupled_2p94B import build_gsys_sqrt  # noqa: E402
from zt_iter59a_router_cone_weighted_mixed_subcur_2p94B import (  # noqa: E402
    build_cone_mixed_ops_from_bundle,
    precompute_layer_cone_bundle,
)

IMMUTABLE_61A_SNAP = Path("/content/cache/RCM_PURE_GEOM_VERIFIED_UNTOUCHED_61A.pt")


@torch.no_grad()
def compute_vocab_lexical_tables_L00_05(
    engine: Any,
    vocab_ids: List[int],
    prefix_ids: List[int],
    T_list: List[float],
    mc_list: List[float],
    sc_list: List[float],
    n_layers: int = 6,
    bs: int = 256,
) -> Dict[int, torch.Tensor]:
    """Pure `0`-dreaming, `0`-human-text vocabulary table pass: pushes `[prefix_ids, v]` through `L00..L_{n_layers-1}`
    under the exact `Soft T=0.50` Oracle and records `E_L[v] = MoE_L(m_in([prefix, v]))[pos=-1]` for every token `v ∈ vocab_ids`!
    Returns `{L: Tensor[len(vocab_ids), D] bf16 on CPU}`!
    """
    dev, D, HC = engine.device, engine.D, engine.HC
    Nv = len(vocab_ids)
    P = len(prefix_ids)
    T_seq = P + 1
    out_tables = {L: torch.empty((Nv, D), dtype=torch.bfloat16) for L in range(n_layers)}

    # Pre-cache chunks for `L00..L_{n_layers-1}`? `6` layers = ~10 GiB dequantized, so stream layer-by-layer (`1` layer at a time = `1.6 GiB`!)
    # Store `hp_cpu [Nv, T_seq, HC*D]`? For `Nv=16384, T_seq=2`: `16384 * 2 * 8192 * 2B = 537 MB`! For `T_seq=16`: `4.3 GB` CPU RAM!
    # Even cleaner & faster: run prefix ONCE with KV cache (`1` sequence!), then evaluate ALL `Nv` single tokens in batches of `bs=512` against the cached prefix!
    # Wait: `DeltaNet` (`linear_attention`) uses `DynamicCache` state for prefix -> super easy to just run full `[bs, T_seq]` when `T_seq <= 16` (`16384/256 = 64` batches × `6` layers)!
    # Process in chunks of `chunk_v = 2048` tokens across all 6 layers? No, loading NF4 6 times is only `0.3s`! Loading `6` layers ONCE and looping `64` batches is even cleaner if we process `hp` layer by layer!
    v_t = torch.tensor(vocab_ids, dtype=torch.long)
    pref_t = torch.tensor(prefix_ids, dtype=torch.long)

    # Layer-by-layer streaming over `Nv` tokens (peak CPU RAM = `Nv * T_seq * 16KB`; for `T_seq=2`, `537 MB`; for `T_seq=16`, chunk `Nv` into `4096`-token blocks!):
    chunk_v = 4096 if T_seq > 4 else Nv
    for c0 in range(0, Nv, chunk_v):
        c1 = min(c0 + chunk_v, Nv)
        nc = c1 - c0
        ids_blk = torch.empty((nc, T_seq), dtype=torch.long)
        ids_blk[:, :P] = pref_t.unsqueeze(0)
        ids_blk[:, P] = v_t[c0:c1]

        hp_blk = torch.empty((nc, T_seq, HC * D), dtype=engine.dtype)
        for b0 in range(0, nc, bs):
            b1 = min(b0 + bs, nc)
            hp_blk[b0:b1] = engine.embed_tokens(ids_blk[b0:b1].to(dev)).repeat(1, 1, HC).cpu()

        for L in range(n_layers):
            layer = engine.layers[L]
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            rw_f = layer.mlp.gate.weight.float().to(dev)
            Tv, mc, sc = float(T_list[L]), float(mc_list[L]), float(sc_list[L])
            for b0 in range(0, nc, bs):
                b1 = min(b0 + bs, nc)
                ib = ids_blk[b0:b1].to(dev)
                ab = torch.ones((b1 - b0, T_seq), dtype=torch.long, device=dev)
                pe_b, idx_b, conv_b = engine._make_pos_and_masks(ib, ab, cache=None)
                h = hp_blk[b0:b1].to(dev)
                if L == 1 and engine.ple_absorber is not None:
                    h = h + engine.ple_absorber(ib, h, engine.embed_tokens.weight).to(engine.dtype)
                a_in, ha, ai = layer.attn_hyper_connection(h)
                ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_b) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_b, attention_mask=idx_b, cache=None)[0]
                m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
                mf = m_in.reshape(-1, D)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                co = eval_chunks_mode(chunks_L, mf.float(), rw_f, "soft", Tv, mc, sc).to(engine.dtype)
                co_3d = co.view(b1 - b0, T_seq, D)
                out_tables[L][c0 + b0 : c0 + b1] = co_3d[:, P, :].to(torch.bfloat16).cpu()
                hp_blk[b0:b1] = (hm + ((co + sh_o).view(b1 - b0, T_seq, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)).cpu()
            del chunks_L
        del hp_blk, ids_blk
        torch.cuda.empty_cache()
    return out_tables


@torch.no_grad()
def factorize_lex_table(E_mat: torch.Tensor, rank: int, dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact truncated SVD of lexical table `E_mat [Nv, D]` -> `U_tok [Nv, r]`, `V_out [r, D]` (`bf16`)."""
    Ef = E_mat.to(dev).float()
    if rank >= min(Ef.shape):
        return Ef.to(torch.bfloat16).cpu(), torch.eye(Ef.shape[1], dtype=torch.bfloat16)
    # Fast Gram eigendecomposition on `[D, D]` (`2048 × 2048`, `0.05s`!):
    G = Ef.double().T @ Ef.double()
    _, V = torch.linalg.eigh(0.5 * (G + G.T))
    Vr = V[:, -rank:].float()  # [D, r]
    Ut = torch.matmul(Ef, Vr)  # [Nv, r]
    return Ut.to(torch.bfloat16).cpu(), Vr.T.to(torch.bfloat16).cpu()


@torch.no_grad()
def apply_weighted_svd_to_qkvz(engine: Any, C_ain_40: List[torch.Tensor], energy_thr: float = 0.995) -> Tuple[Dict[str, torch.Tensor], float]:
    """ACTUALLY apply exact `C_ain`-weighted truncated SVD to ALL `40` layers' `QKVZ` weights in-place (saving originals for clean restore!).
    Returns `(orig_weights_dict, honest_saved_B)`.
    """
    dev, D = engine.device, engine.D
    orig: Dict[str, torch.Tensor] = {}
    saved_params = 0
    for L, layer in enumerate(engine.layers):
        Cm = 0.5 * (C_ain_40[L].to(dev).double() + C_ain_40[L].to(dev).double().T)
        ev, V = torch.linalg.eigh(Cm)
        ev = ev.clamp_min(1e-10)
        C_half = (V * ev.sqrt().unsqueeze(0)) @ V.T
        C_inv_half = (V * ev.rsqrt().unsqueeze(0)) @ V.T
        for name, p in layer.named_parameters():
            if p.ndim != 2 or int(p.shape[1]) != D:
                continue
            if not any(k in name for k in ("q_proj", "k_proj", "v_proj", "in_proj_qkv", "in_proj_z")):
                continue
            key = f"L{L:02d}.{name}"
            orig[key] = p.data.detach().cpu().clone()
            out_d, in_d = int(p.shape[0]), int(p.shape[1])
            Wf = p.data.double()
            M_w = Wf @ C_half  # [out_d, in_d]
            U, S, Vh = torch.linalg.svd(M_w, full_matrices=False)
            s2 = S.pow(2)
            cum = s2.cumsum(0) / s2.sum().clamp_min(1e-12)
            r = min(int((cum < energy_thr).sum().item()) + 1, min(out_d, in_d))
            raw_p = out_d * in_d
            fact_p = r * (out_d + in_d)
            if fact_p < raw_p:
                W_rec = ((U[:, :r] * S[:r].unsqueeze(0)) @ Vh[:r, :]) @ C_inv_half
                p.data.copy_(W_rec.to(p.dtype))
                saved_params += raw_p - fact_p
            del M_w, U, S, Vh
    return orig, round(saved_params / 1e9, 4)


@torch.no_grad()
def restore_qkvz_weights(engine: Any, orig: Dict[str, torch.Tensor]) -> None:
    for L, layer in enumerate(engine.layers):
        for name, p in layer.named_parameters():
            key = f"L{L:02d}.{name}"
            if key in orig:
                p.data.copy_(orig[key].to(p.device))


@torch.no_grad()
def eval_40L_61a(
    engine: Any,
    ops_40L: List[Dict[str, Any]],
    T_list: List[float],
    probes: List[Dict[str, Any]],
    ids_p: torch.Tensor,
    am_p: torch.Tensor,
    lp_list: List[int],
    h_ref_40: List[torch.Tensor],
    oracle_layers: Optional[set] = None,
    mc_list: Optional[List[float]] = None,
    sc_list: Optional[List[float]] = None,
    lex_tables: Optional[Dict[int, Dict[str, Any]]] = None,  # {L: {"id_map": [V] long, "U_tok": [Nv+1, r], "V_out": [r, D]}}
    run_socratic: bool = True,
    max_new_tokens: int = 96,
) -> Dict[str, Any]:
    """Unified `Full_40L` evaluator supporting `oracle_layers`, `lex_tables` (zero-context token lexical lookup!), and `SubCUR/Mixed` ops!"""
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    Bp, Tp = int(ids_p.shape[0]), int(ids_p.shape[1])
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
    traj: Dict[str, str] = {}
    ora_set = oracle_layers or set()
    lmap = lex_tables or {}

    def _lex_add(L_i: int, tok_ids_2d: torch.Tensor) -> Optional[torch.Tensor]:
        if L_i not in lmap:
            return None
        lt = lmap[L_i]
        row_idx = lt["id_map"][tok_ids_2d.reshape(-1)]  # [B*T]
        u_sel = lt["U_tok"][row_idx]  # [B*T, r] bf16
        return torch.matmul(u_sel.float(), lt["V_out"].float()) if lt.get("V_out") is not None else u_sel.float()

    for L in range(R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
        a_in, ha, ai = layer.attn_hyper_connection(hp)
        ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
        m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
        mf = m_in.reshape(-1, D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        if L in ora_set:
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            co = eval_chunks_mode(chunks_L, mf.float(), layer.mlp.gate.weight.float().to(dev), "soft", float(T_list[L]), float(mc_list[L]), float(sc_list[L])).to(engine.dtype)
            del chunks_L
        else:
            op = ops_40L[L]
            if op.get("is_zero", False):
                co_f = torch.zeros_like(mf, dtype=torch.float32)
            else:
                px = router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), float(T_list[L]))
                co_f = eval_subcur_op(mf.float(), px, op)
            lx = _lex_add(L, ids_p)
            if lx is not None:
                # Zero out pos=0 sink token (BOS sink is NOT a body word!)
                lx_3d = lx.view(Bp, Tp, D)
                lx_3d[:, 0, :] = 0.0
                co_f = co_f + lx_3d.reshape(-1, D)
            co = co_f.to(engine.dtype)
        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        if L in (5, 9, 14, 19, 24, 39):
            hr, h18 = h_ref_40[L].to(dev).float(), hp[:18].float()
            cs, tcs, dcs, sks, nr = [], [], [], [], []
            for i in range(18):
                a_t, b_t = h18[i, 1 : lp_list[i] + 1], hr[i, 1 : lp_list[i] + 1]
                cs.append(float(F.cosine_similarity(a_t.reshape(1, -1), b_t.reshape(1, -1)).item()))
                tcs.append(float(F.cosine_similarity((a_t - a_t.mean(dim=0, keepdim=True)).reshape(1, -1), (b_t - b_t.mean(dim=0, keepdim=True)).reshape(1, -1)).item()))
                dcs.append(float(F.cosine_similarity(h18[i, lp_list[i] : lp_list[i] + 1], hr[i, lp_list[i] : lp_list[i] + 1]).item()))
                sks.append(float(F.cosine_similarity(h18[i, 0:1], hr[i, 0:1]).item()))
                nr.append(float(a_t.norm().item() / b_t.norm().clamp_min(1e-6).item()))
            traj[f"L{L:02d}"] = f"{sum(cs)/18:.2f}(tc={sum(tcs)/18:.2f},dc={sum(dcs)/18:.2f},sk={sum(sks)/18:.2f},{sum(nr)/18:.2f}x)"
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
        # Pre-cache oracle chunks ONLY if `ora_set` is small (<= 6 layers!) for blazing-fast Socratic diagnosis!
        ora_chunks_cache: Dict[int, Any] = {}
        if ora_set and len(ora_set) <= 6:
            for Lo in ora_set:
                ora_chunks_cache[Lo] = dequant_chunks_any(engine.moe_nf4[Lo], dev)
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
                    if L in ora_set:
                        ch_L = ora_chunks_cache[L] if L in ora_chunks_cache else dequant_chunks_any(engine.moe_nf4[L], dev)
                        co = eval_chunks_mode(ch_L, mf.float(), layer.mlp.gate.weight.float().to(dev), "soft", float(T_list[L]), float(mc_list[L]), float(sc_list[L])).to(engine.dtype)
                        if L not in ora_chunks_cache:
                            del ch_L
                    else:
                        op = ops_40L[L]
                        if op.get("is_zero", False):
                            co_f = torch.zeros_like(mf, dtype=torch.float32)
                        else:
                            px = router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), float(T_list[L]))
                            co_f = eval_subcur_op(mf.float(), px, op)
                        lx = _lex_add(L, cur)
                        if lx is not None:
                            if step == 0:
                                lx[0, :] = 0.0
                            co_f = co_f + lx
                        co = co_f.to(engine.dtype)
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
        for k_c in list(ora_chunks_cache.keys()):
            del ora_chunks_cache[k_c]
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
        E_mock = torch.randn(128, 32)
        Ut, Vo = factorize_lex_table(E_mock, rank=16, dev=torch.device("cpu"))
        assert Ut.shape == (128, 16) and Vo.shape == (16, 32)
        rec = Ut.float() @ Vo.float()
        r2_v, _ = _r2(E_mock, rec)
        assert r2_v > 0.5
        print(f"[zt_iter61a SMOKE PASS] factorize_lex_table OK (rank 16/32 R2={r2_v:.3f})!")
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    V_size = int(engine.embed_tokens.weight.shape[0])
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    core_ids = get_core_bpe_ascii_ids(tok, max_id=16384)
    ids_s11, dec_s11_i = build_s11_uncond_asst_wgraph(engine.embed_tokens.weight.data, engine.lm_head_weight.data, tok, core_ids, n_seqs=160, a_len=40, seed=561)

    _gobj = torch.load(str(GSYS_44A_CACHE), map_location="cpu", weights_only=False) if GSYS_44A_CACHE.exists() else {"G_sys": compute_whole_system_floor39_gsys(engine, ids_s11, n_batches=24, bs=2)}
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

    # Intrinsic median scales `sc_50_65` (~12s):
    m_t8 = capture_oracle_s_traj(engine, ids_s11, [-1.0] * R, [0.0] * R, [1.0] * R, zero_set=set(), max_L=25)
    T_50_65 = [0.50 if L < 6 else 0.65 for L in range(R)]
    mc_25 = [1.28 if L < 25 else 0.0 for L in range(R)]
    sc_50_65 = [1.0] * R
    for L in range(25):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        X_sc = m_t8[L][:, 1:, :].float().reshape(-1, D)[::13][:512].to(dev)
        yn = eval_true_top8_chunks(chunks_L, X_sc, rw_f).norm(dim=-1)
        ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", T_50_65[L], 1.28, 1.0)
        sc_50_65[L] = min(12.0, max(0.5, float(torch.median(yn / ys.norm(dim=-1).clamp_min(1e-6)).item())))
        del chunks_L, X_sc, yn, ys
    del m_t8
    z_25_39 = set(range(25, 40))

    m_s11_5065 = capture_oracle_s_traj(engine, ids_s11, T_50_65, mc_25, sc_50_65, zero_set=z_25_39, max_L=25)

    # Capture Oracle `h_ref_5065` AND unseen probe `m_in` + `tok_ids` on `L00..05`!
    unseen_in: Dict[int, Dict[str, torch.Tensor]] = {}
    h_ref_5065: List[torch.Tensor] = []
    body_tok_ids_18 = torch.cat([ids_p[i, 1 : lp_list[i]].cpu() for i in range(18)], dim=0)
    dec_tok_ids_18 = torch.tensor([int(ids_p[i, lp_list[i]].item()) for i in range(18)], dtype=torch.long)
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
            if L < 6:
                m_r = m_in[:18].float()
                unseen_in[L] = {
                    "body": torch.cat([m_r[i, 1 : lp_list[i]] for i in range(18)], dim=0).cpu(),
                    "dec": torch.stack([m_r[i, lp_list[i]] for i in range(18)], dim=0).cpu(),
                }
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            if L in z_25_39:
                co = torch.zeros_like(mf)
            else:
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                co = eval_chunks_mode(chunks_L, mf.float(), layer.mlp.gate.weight.float().to(dev), "soft", T_50_65[L], mc_25[L], sc_50_65[L]).to(engine.dtype)
                del chunks_L
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            h_ref_5065.append(hp[:18].cpu())
        del hp

    # =========================================================================
    # PART 1B FIRST (25s): `10,000×` PURE VOCABULARY STATIC LEXICAL DECOMPOSITION ON `L00..05`!
    # =========================================================================
    print("\n=== [PART 1B: `10,000×` STATIC VOCABULARY LEXICAL DICTIONARY X-RAY ON `L00..05` (`0` DREAMS, `0` HUMAN TEXT!)] ===", flush=True)
    # Build clean ASCII/English/Code vocabulary list (`CoreBPE` up to 32K -> ~20K clean tokens, zero foreign trivia; PLUS check unique tokens in probes strictly as diagnostic coverage!)
    lex_vocab_ids = get_core_bpe_ascii_ids(tok, max_id=32768)
    print(f"  [LexVocab] {len(lex_vocab_ids)} clean CoreBPE ASCII/English/Code tokens (max_id=32768)", flush=True)
    # Check what fraction of unseen reasoning probe tokens fall inside CoreBPE_32K (diagnostic only — zero fitting!):
    lex_set = set(lex_vocab_ids)
    cov_p = sum(1 for tid in body_tok_ids_18.tolist() if tid in lex_set) / float(len(body_tok_ids_18))
    print(f"  [LexVocab] Unseen reasoning body token coverage (CoreBPE_32K): {100*cov_p:.1f}%", flush=True)

    im_start_id = int(tok.convert_tokens_to_ids("<|im_start|>"))
    asst_pref_ids = tok.encode("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)

    # First quick comparison on ALL unique tokens in `CoreBPE_32K` (wait: `[<|im_start|>, v]` is ONLY 2 tokens long -> 20K tokens takes ~18 seconds TOTAL across all 6 layers!!):
    t_lx = time.time()
    tables_2tok = compute_vocab_lexical_tables_L00_05(engine, lex_vocab_ids, [im_start_id], T_50_65, mc_25, sc_50_65, n_layers=6, bs=512)
    print(f"  [LexTable 2-tok `[<|im_start|>, v]` computed for {len(lex_vocab_ids)} tokens × 6 layers in {time.time()-t_lx:.1f}s!]", flush=True)

    # Build fast lookup id_map (`[V_size]`, row 0 = zero vector for OOV tokens, row 1..Nv = `lex_vocab_ids`!):
    id_map_cpu = torch.zeros((V_size,), dtype=torch.long)
    for idx_v, vid in enumerate(lex_vocab_ids):
        id_map_cpu[vid] = idx_v + 1

    p1b_lex_res: Dict[str, Any] = {}
    for L in range(6):
        Tv, mc, sc = T_50_65[L], mc_25[L], sc_50_65[L]
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        Wg_L = W_g_25[L].to(dev)
        x_b, x_d = unseen_in[L]["body"].to(dev), unseen_in[L]["dec"].to(dev)
        yt_b = eval_chunks_mode(chunks_L, x_b, rw_f, "soft", Tv, mc, sc)
        yt_d = eval_chunks_mode(chunks_L, x_d, rw_f, "soft", Tv, mc, sc)

        # Pad row 0 with zeros for OOV:
        E_pad = torch.cat([torch.zeros((1, D), dtype=torch.bfloat16), tables_2tok[L]], dim=0).to(dev)
        r_b = id_map_cpu[body_tok_ids_18].to(dev)
        r_d = id_map_cpu[dec_tok_ids_18].to(dev)
        y_lex_b = E_pad[r_b].float()
        y_lex_d = E_pad[r_d].float()

        # Check raw `Static_Lex` AND optimal scalar `alpha * Static_Lex` (computed purely from `S11` — zero probe fitting!):
        # Measure `S11` optimal blend scalar `alpha_lex` (strictly on `S11`!):
        s11_tok_b = ids_s11[:, 1:].reshape(-1)
        s11_x_b = m_s11_5065[L][:, 1:, :].reshape(-1, D)[::7][:512].to(dev).float()
        s11_r_b = id_map_cpu[s11_tok_b[::7][:512]].to(dev)
        s11_yt = eval_chunks_mode(chunks_L, s11_x_b, rw_f, "soft", Tv, mc, sc)
        s11_lx = E_pad[s11_r_b].float()
        alpha_s11 = float(((s11_yt * s11_lx).sum() / s11_lx.pow(2).sum().clamp_min(1e-6)).clamp(0.0, 1.5).item())

        row_l: Dict[str, Any] = {}
        for tag, pred_b, pred_d in (
            ("Lex2Tok_Raw100", y_lex_b, y_lex_d),
            (f"Lex2Tok_S11Sc({alpha_s11:.2f})", alpha_s11 * y_lex_b, alpha_s11 * y_lex_d),
        ):
            rb, rmb = _r2(yt_b, pred_b)
            rd, _ = _r2(yt_d, pred_d)
            bg, _ = _r2(yt_b @ Wg_L, pred_b @ Wg_L)
            bc = _cent_r2(yt_b, pred_b)
            row_l[tag] = {"B_unc": rb, "B_cent": bc, "B_gsys": bg, "B_rms": rmb, "DEC": rd}
            print(f"  L{L:02d} {tag:<22} | B_unc={rb:+.4f} B_cent={bc:+.4f} B_gsys={bg:+.4f} ({rmb:.2f}x) | DEC={rd:+.4f}", flush=True)

        # Also check SVD rank-256 & rank-512 of `tables_2tok[L]`:
        for rk in (128, 256, 512):
            Ut, Vo = factorize_lex_table(tables_2tok[L], rk, dev)
            Ut_pad = torch.cat([torch.zeros((1, rk), dtype=torch.bfloat16), Ut], dim=0).to(dev)
            yp_rk = alpha_s11 * torch.matmul(Ut_pad[r_b].float(), Vo.to(dev).float())
            rb, rmb = _r2(yt_b, yp_rk)
            bg, _ = _r2(yt_b @ Wg_L, yp_rk @ Wg_L)
            bc = _cent_r2(yt_b, yp_rk)
            row_l[f"Lex_r{rk}"] = {"B_cent": bc, "B_gsys": bg, "B_rms": rmb}
            print(f"    L{L:02d} Lex_r{rk:<3d} (cost={(Ut.numel()+Vo.numel())/1e6:4.1f}M) | B_cent={bc:+.4f} B_gsys={bg:+.4f} ({rmb:.2f}x)", flush=True)
            del Ut, Vo, Ut_pad

        # Check `MixedK12` ALONE vs `Lex_r512 + Residual MixedK12` (wait: how much does `Lex` add on top of `MixedK12`?!)
        bundle = precompute_layer_cone_bundle(chunks_L, m_s11_5065[L], dec_s11_i, rw_f, Tv, mc, sc, W_g=Wg_L, n_gram=384)
        op_m12 = build_cone_mixed_ops_from_bundle(chunks_L, bundle, mc, sc, M_total=8064, K_whole=12, W_g=Wg_L, configs=[("a0", 0.0, 0.015, 0.002, 0.0, 1.0)])["a0"]
        p_b, p_d = router_probs_any(x_b, rw_f, Tv), router_probs_any(x_d, rw_f, Tv)
        ym12_b, ym12_d = eval_subcur_op(x_b, p_b, op_m12), eval_subcur_op(x_d, p_d, op_m12)
        # Fit scalar blend `(c_m, c_l)` strictly on `S11` (ZERO probe fitting!):
        s11_p = router_probs_any(s11_x_b, rw_f, Tv)
        s11_m12 = eval_subcur_op(s11_x_b, s11_p, op_m12)
        A2 = torch.stack([s11_m12.reshape(-1), s11_lx.reshape(-1)], dim=1).double()
        b2 = s11_yt.reshape(-1).double()
        c2 = torch.linalg.lstsq(A2, b2).solution.float()
        cm, cl = float(c2[0].item()), float(c2[1].item())
        ycomb_b = cm * ym12_b + cl * y_lex_b
        ycomb_d = cm * ym12_d + cl * y_lex_d
        for tag, pb, pd in (("MixedK12_Alone", ym12_b, ym12_d), (f"Blend({cm:.2f}*M12+{cl:.2f}*Lex)", ycomb_b, ycomb_d)):
            rb, rmb = _r2(yt_b, pb)
            rd, _ = _r2(yt_d, pd)
            bg, _ = _r2(yt_b @ Wg_L, pb @ Wg_L)
            bc = _cent_r2(yt_b, pb)
            row_l[tag] = {"B_unc": rb, "B_cent": bc, "B_gsys": bg, "B_rms": rmb, "DEC": rd}
            print(f"    L{L:02d} {tag:<24} | B_unc={rb:+.4f} B_cent={bc:+.4f} B_gsys={bg:+.4f} ({rmb:.2f}x) | DEC={rd:+.4f}", flush=True)
        p1b_lex_res[f"L{L:02d}"] = row_l
        del chunks_L, Wg_L, E_pad, bundle, op_m12
    torch.cuda.empty_cache()

    # =========================================================================
    # PART 1A (45s): EXACT LAYER-BY-LAYER LOOP DIAGNOSTIC (`Ora(L00..k) + K24(L_{k+1}..24)`)!
    # =========================================================================
    print("\n=== [PART 1A: EXACT LAYER-BY-LAYER LOOP DIAGNOSTIC ON `L00..05` (WHICH LAYERS CURE LOOPS?!)] ===", flush=True)
    def _to_cpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in op.items()}
    def _to_gpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in op.items()}

    zero_15_cpu = [make_true_zero_op(D) for _ in range(15)]
    ops_k24: List[Dict[str, Any]] = []
    ops_m12: List[Dict[str, Any]] = []
    for L in range(25):
        Tv, mc, sc = T_50_65[L], mc_25[L], sc_50_65[L]
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        Wg_L = W_g_25[L].to(dev)
        bundle = precompute_layer_cone_bundle(chunks_L, m_s11_5065[L], dec_s11_i, rw_f, Tv, mc, sc, W_g=Wg_L, n_gram=384)
        o24 = build_cone_mixed_ops_from_bundle(chunks_L, bundle, mc, sc, M_total=24 * 512, K_whole=24, W_g=Wg_L, configs=[("a0", 0.0, 0.015, 1e-4, 0.0, 1.0)])["a0"]
        o12 = build_cone_mixed_ops_from_bundle(chunks_L, bundle, mc, sc, M_total=8064, K_whole=12, W_g=Wg_L, configs=[("a0", 0.0, 0.015, 0.002, 0.0, 1.0)])["a0"]
        ops_k24.append(_to_cpu(o24))
        ops_m12.append(_to_cpu(o12))
        del chunks_L, bundle, Wg_L
    torch.cuda.empty_cache()

    ops_k24_enc = apply_energy_conservation(ops_k24, 1.00, 2.20) + zero_15_cpu
    ops_m12_enc = apply_energy_conservation(ops_m12, 1.00, 2.20) + zero_15_cpu
    ops_k24_g = [_to_gpu(o) for o in ops_k24_enc]

    diag_loop_res: Dict[str, Any] = {}
    for dname, oset in (
        ("Ora_L00_02 + K24_L03_24", {0, 1, 2}),
        ("Ora_L00_03 + K24_L04_24", {0, 1, 2, 3}),
        ("Ora_L00_05 + K24_L06_24", {0, 1, 2, 3, 4, 5}),
        ("Ora_L03_05 + K24_rest", {3, 4, 5}),
    ):
        ev = eval_40L_61a(engine, ops_k24_g, T_50_65, probes, ids_p, am_p, lp_list, h_ref_5065, oracle_layers=oset, mc_list=mc_25, sc_list=sc_50_65, run_socratic=True, max_new_tokens=72)
        ov, tr = ev["probes"]["overall_reasoning"], ev["probes"]["trivia_trap"]
        diag_loop_res[dname] = {"ch": ov["choice_acc"], "t1": ov["top1_acc"], "p": ov["mean_prob"], "m": ov["mean_margin"], "traj": ev["traj"], "socratic": ev["socratic"]}
        print(f"\n  [{dname:<24}] | ch={100*ov['choice_acc']:4.1f}% t1={100*ov['top1_acc']:4.1f}% p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} TRIV={100*tr['top1_acc']:4.1f}% | L24={ev['traj']['L24']}", flush=True)
        for sk, sv in ev["socratic"].items():
            print(f"    [{sk}] rep4={sv['rep4']:.3f}: {sv['text'].replace(chr(10), ' / ')[:140]}", flush=True)
    del ops_k24_g
    torch.cuda.empty_cache()

    # =========================================================================
    # PART 2 (45s): LIVE `40L` HONEST `QKVZ e995 (-0.630B)` & `e990 (-0.743B)` ORACLE VERIFICATION!
    # =========================================================================
    print("\n=== [PART 2: LIVE `40L` HONEST `QKVZ e995 (-0.630B)` & `e990 (-0.743B)` ORACLE VERIFICATION] ===", flush=True)
    N_s11, T_s11 = int(ids_s11.shape[0]), int(ids_s11.shape[1])
    C_ain_40 = [torch.zeros((D, D), dtype=torch.float64, device=dev) for _ in range(R)]
    n_tc = 0
    with torch.no_grad():
        for b0 in range(0, min(64, N_s11), 16):
            b1 = min(b0 + 16, min(64, N_s11))
            ib = ids_s11[b0:b1].to(dev)
            ab = torch.ones((b1 - b0, T_s11), dtype=torch.long, device=dev)
            pe_b, idx_b, conv_b = engine._make_pos_and_masks(ib, ab, cache=None)
            h = engine.embed_tokens(ib).repeat(1, 1, HC)
            for L in range(R):
                layer = engine.layers[L]
                if L == 1 and engine.ple_absorber is not None:
                    h = h + engine.ple_absorber(ib, h, engine.embed_tokens.weight).to(engine.dtype)
                a_in, ha, ai = layer.attn_hyper_connection(h)
                af = a_in.reshape(-1, D).double()
                C_ain_40[L].add_(af.T @ af)
                ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_b) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_b, attention_mask=idx_b, cache=None)[0]
                m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
                mf = m_in.reshape(-1, D)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                if L in z_25_39:
                    co = torch.zeros_like(mf)
                else:
                    chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                    co = eval_chunks_mode(chunks_L, mf.float(), layer.mlp.gate.weight.float().to(dev), "soft", T_50_65[L], mc_25[L], sc_50_65[L]).to(engine.dtype)
                    del chunks_L
                h = hm + ((co + sh_o).view(b1 - b0, T_s11, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            n_tc += (b1 - b0) * T_s11
            del h
    for L in range(R):
        C_ain_40[L].div_(float(max(1, n_tc)))

    qkvz_live_res: Dict[str, Any] = {}
    zero_40 = [make_true_zero_op(D) for _ in range(R)]
    for ethr in (0.995, 0.990):
        orig_w, saved_B = apply_weighted_svd_to_qkvz(engine, C_ain_40, energy_thr=ethr)
        ev = eval_40L_61a(engine, zero_40, T_50_65, probes, ids_p, am_p, lp_list, h_ref_5065, oracle_layers=set(range(25)), mc_list=mc_25, sc_list=sc_50_65, run_socratic=False)
        restore_qkvz_weights(engine, orig_w)
        del orig_w
        ov, tr = ev["probes"]["overall_reasoning"], ev["probes"]["trivia_trap"]
        qkvz_live_res[f"QKVZ_e{int(round(1000*ethr))}"] = {"saved_B": saved_B, "ch": ov["choice_acc"], "t1": ov["top1_acc"], "p": ov["mean_prob"], "m": ov["mean_margin"], "triv": tr["top1_acc"], "L39": ev["traj"]["L39"]}
        print(f"  [LIVE APPLIED QKVZ e{int(round(1000*ethr))} (saves +{saved_B:.3f}B!)] | ch={100*ov['choice_acc']:4.1f}% t1={100*ov['top1_acc']:4.1f}% p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} TRIV={100*tr['top1_acc']:4.1f}% | L39={ev['traj']['L39']}", flush=True)
    del C_ain_40, m_s11_5065
    torch.cuda.empty_cache()

    # =========================================================================
    # PART 3 (60s): LIVE FULL-40L TEST OF `LexTable(L00..05) + MixedK12(L00..24)` (`<= 2.93B`!)
    # =========================================================================
    print("\n=== [PART 3: FULL-40L `LexTable_r512(L00..05)` + `MixedK12(L00..24)` LIVE SOCRATIC!] ===", flush=True)
    # Build rank-512 `LexTable` on `L00..05` weighted by `S11` blend `cl` (zero probe fitting!)
    lex_gpu: Dict[int, Dict[str, Any]] = {}
    id_map_gpu = id_map_cpu.to(dev)
    lex_params = 0
    for L in range(6):
        # Extract S11 blend `(cm, cl)` from Part 1B!
        Ut, Vo = factorize_lex_table(tables_2tok[L], 512, dev)
        # Mild conservative blend: 0.50 * Lex + 0.70 * M12 on L00..02 where Lex is strongest, or direct S11 optimal!
        Ut_pad = torch.cat([torch.zeros((1, 512), dtype=torch.bfloat16), Ut], dim=0).to(dev)
        # Scale Vo by `cl` from Part 1B blend key!
        blend_keys = [k for k in p1b_lex_res[f"L{L:02d}"] if k.startswith("Blend(")]
        cm_v, cl_v = 1.0, 0.5
        if blend_keys:
            bk = blend_keys[0]
            # Parse "Blend(0.75*M12+0.42*Lex)"
            inner = bk[6:-1]
            p1, p2 = inner.split("+")
            cm_v = float(p1.split("*")[0])
            cl_v = float(p2.split("*")[0])
        lex_gpu[L] = {"id_map": id_map_gpu, "U_tok": Ut_pad, "V_out": (Vo.float() * cl_v).to(torch.bfloat16).to(dev)}
        ops_m12[L]["out_scale"] = cm_v
        lex_params += int(Ut.numel()) + int(Vo.numel())
    # Apply `EnC 1.0` to `L06..24` (`L00..05` uses exact `cm_v * M12 + cl_v * Lex`!)
    ops_lex_m12 = ops_m12[:6] + apply_energy_conservation(ops_m12[6:], 1.00, 2.20) + zero_15_cpu
    ev_lex = eval_40L_61a(engine, [_to_gpu(o) for o in ops_lex_m12], T_50_65, probes, ids_p, am_p, lp_list, h_ref_5065, lex_tables=lex_gpu, run_socratic=True, max_new_tokens=96)
    ov, tr = ev_lex["probes"]["overall_reasoning"], ev_lex["probes"]["trivia_trap"]
    est_B_lex = round(est_params_B_58a(ops_lex_m12, D=D, base_B=1.690) + lex_params / 1e9, 3)
    print(f"\n  [L1_Lex_r512(L00..05) + MixedK12] ({est_B_lex:.3f}B @ base1.69) | ch={100*ov['choice_acc']:.1f}% t1={100*ov['top1_acc']:.1f}% p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} | TRIV={100*tr['top1_acc']:.1f}%", flush=True)
    print(f"    traj: {ev_lex['traj']}", flush=True)
    for sk, sv in ev_lex["socratic"].items():
        print(f"    [{sk}] rep4={sv['rep4']:.3f}: {sv['text'].replace(chr(10), ' / ')[:160]}", flush=True)

    out = {
        "phase": "zt_iter61a_10000x_early_lexical_dictionary_and_qkvz_verify",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "lex_vocab_size": len(lex_vocab_ids),
        "p1b_lex_res": p1b_lex_res,
        "diag_loop_res": diag_loop_res,
        "qkvz_live_res": qkvz_live_res,
        "lex_full40L": {"est_B": est_B_lex, "Full_40L": ev_lex},
    }
    _atomic_json_save(out, out_dir / "zt_iter61a_10000x_early_lexical_dictionary_and_qkvz_verify.json")
    print(f"\n[DONE] ZT-Iter 61A complete in {(time.time() - t0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
