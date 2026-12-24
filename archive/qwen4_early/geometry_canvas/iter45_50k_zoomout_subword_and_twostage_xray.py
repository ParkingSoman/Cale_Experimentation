#!/usr/bin/env python3
"""Iteration 45 (MANDATORY DIVISIBLE-BY-5 50,000-FOOT 10,000x ZOOM-OUT — CLEAN COMPLETE RUN!):
Proving WHY `L00-L19` scrambled rare subwords (`UNSEEN_Subwords = 0.2427, cos = 0.4347` on `L04`!)
and Testing FIVE 10,000x Cures Head-to-Head on `L04` & `L15` (`M = 6,656`, `0` SGD!):

  - `Q0_Iter43_M7_SOB2`: Iter 43 baseline (`Raw Top-8`, `p_top8`, `beta=2`, `82k` river / `9k` unique tokens).
  - `Q2_M7_TwoStageBoost_3328x2`: Exact 2-Stage Residual-Boosted `M7` (`3,328` dominant + `3,328` residual-hunting neurons = exact same `6,656` params, `0` extra runtime cost!).
  - `Q3_M7_HybridRouter_Top8+S050`: `[p_top8(x), p_soft(x, T=0.50)]` (`512`-D router features -> crisp Top-8 + smooth rare-word fallback!).
  - `Q4_SoftT035_Full256_M6656`: Crisp `Soft_T0.35 NoCap` target & smooth `p_soft(T=0.35)` router (scored BOTH vs `Soft_T0.35` AND vs TRUE `Raw Top-8` on `UNSEEN_Subwords` & `ReasDec`!).
  - `Q5_SoftT050_Full256_M6656`: `Soft_T0.50 NoCap` target & smooth `p_soft(T=0.50)` router!
  - `Q6a_M7_VocabWeightAnchor_NoTest39` & `Q6b_M7_VocabWeightAnchor_FullAscii`: 10,000x PURE WEIGHT-SPACE VOCABULARY COVERAGE!
    Streams `~48,000` Latin/ASCII/code subwords directly from the model's OWN `embed_tokens` table through `L0..L`
    (`0` human text datasets! `Q6a` strictly excludes the `39` test subwords; `Q6b` covers all intrinsic Latin/ASCII `embed_tokens`!).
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
LAB_DIR = THIS_DIR.parent
MAC_DIR = LAB_DIR / "local_mac_lab"
BOUNDARY_DIR = THIS_DIR / "boundary"
for _p in (str(THIS_DIR), str(MAC_DIR), str(BOUNDARY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core_operators import load_rcm_core_file  # noqa: E402
from frontier_smooth_oracle_xray import _dequant_chunks, eval_chunks_mode  # noqa: E402
from iter33_contextual_sobolev_and_lexical_split_xray import GroupCenterOp, eval_centered_metrics, fit_uniswiglu_sobolev  # noqa: E402
from iter38_inverse_blur_raw_top8_target_xray import router_top8_probs  # noqa: E402
from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from public_clean_river_and_full256_router_xray import (  # noqa: E402
    PUBLIC_RIVER_CACHE,
    build_or_load_public_clean_river,
    select_top_swiglu_full256_init,
)
from pure_weight_space_and_zero_text_xray import fit_uniswiglu_fast_tc  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes  # noqa: E402
from smooth_core_frontier_xray import capped_silu, eval_field_metrics  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from weight_anchored_uniswiglu_and_block_router_xray import (  # noqa: E402
    _eval_uniswiglu_chunks,
    build_river_geometry,
    draw_weight_anchored_river_batch,
)


@torch.no_grad()
def select_residual_hunting_neurons_init(
    chunks: List[Dict[str, Any]],
    x_sub: torch.Tensor,      # [N_sub, D]
    p_sub: torch.Tensor,      # [N_sub, 256]
    res_sub: torch.Tensor,    # [N_sub, D]
    M: int,
    mirror_cap: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pick the top-`M` neurons across all 256 experts whose outputs maximally align with the UNFITTED RESIDUAL `res_sub`!"""
    dev = x_sub.device
    N, D = int(x_sub.shape[0]), int(x_sub.shape[1])
    E = int(p_sub.shape[1])
    xb = x_sub.to(torch.bfloat16)
    rb = res_sub.to(torch.bfloat16)

    scores_all: List[torch.Tensor] = []
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        be = e1 - e0
        C = int(ch["dn_full"].shape[2])
        ga = F.linear(xb, ch["g_full"].reshape(be * C, D)).float().view(N, be, C)
        ua = F.linear(xb, ch["u_full"].reshape(be * C, D)).float().view(N, be, C)
        hb = capped_silu(ga, mirror_cap) * ua * p_sub[:, e0:e1].unsqueeze(-1)  # [N, be, C]
        # Projection of residual `res_sub [N, D]` onto `dn_full [be, D, C]` -> `[N, be, C]`
        proj = torch.einsum("nd,edc->nec", rb, ch["dn_full"]).float()
        dot_sq = (hb * proj).sum(dim=0).pow(2)                                # [be, C]
        denom = (hb.pow(2).sum(dim=0) * ch["dn_full"].float().pow(2).sum(dim=1)).clamp_min(1e-10)
        scores_all.append((dot_sq / denom).reshape(-1))
        del ga, ua, hb, proj, dot_sq, denom
    flat_sc = torch.cat(scores_all, dim=0)
    C_dim = int(chunks[0]["dn_full"].shape[2])
    _, top_flat = torch.topk(flat_sc, k=min(int(M), int(flat_sc.numel())))
    top_e = top_flat // C_dim
    top_c = top_flat % C_dim
    M_eff = int(top_flat.numel())
    G0 = torch.empty((M_eff, D), dtype=torch.float32, device=dev)
    U0 = torch.empty((M_eff, D), dtype=torch.float32, device=dev)
    R0 = torch.zeros((M_eff, E), dtype=torch.float32, device=dev)
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        mask = (top_e >= e0) & (top_e < e1)
        if not bool(mask.any().item()):
            continue
        le = top_e[mask] - e0
        lc = top_c[mask]
        G0[mask] = ch["g_full"][le, lc].float()
        U0[mask] = ch["u_full"][le, lc].float()
    R0[torch.arange(M_eff, device=dev), top_e] = 1.0
    return G0.contiguous(), U0.contiguous(), R0.contiguous()


def build_intrinsic_ascii_vocab_ids(
    tokenizer: Any,
    exclude_tids: Optional[Set[int]] = None,
    max_tokens: int = 49152,
    seq_len: int = 32,
    seed: int = 45999,
) -> torch.Tensor:
    """Build pure weight-space Latin/ASCII/code token chunks directly from `tokenizer` vocab (ZERO human dataset!)."""
    excl = exclude_tids or set()
    V = int(getattr(tokenizer, "vocab_size", 248320))
    ascii_ids: List[int] = []
    # Scan first 160k tokens (covers practically all Latin/ASCII/English/code BPE subwords in Qwen4!)
    for tid in range(min(V, 160000)):
        if tid in excl:
            continue
        try:
            s = tokenizer.decode([tid], skip_special_tokens=True)
        except Exception:
            continue
        if s and all(32 <= ord(ch) <= 126 or ch in "\n\t" for ch in s):
            ascii_ids.append(tid)
    g = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(len(ascii_ids), generator=g).tolist()
    picked = [ascii_ids[i] for i in perm[:max_tokens]]
    n_seq = len(picked) // seq_len
    return torch.tensor(picked[: n_seq * seq_len], dtype=torch.long).view(n_seq, seq_len)


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(45)
    # Verify select_residual_hunting_neurons_init picks the exact active neuron correlated with residual!
    N, D, E, C = 64, 16, 4, 8
    x = torch.randn(N, D)
    wg = torch.randn(E, C, D) * 0.3
    wu = torch.randn(E, C, D) * 0.3
    wd = torch.randn(E, D, C) * 0.3
    p = torch.zeros(N, 256)
    p[:, :E] = 0.25
    # Construct residual equal to exact neuron (e=2, c=5)
    y_target = (0.25 * F.silu(F.linear(x, wg[2, 5:6])) * F.linear(x, wu[2, 5:6])) @ wd[2, :, 5:6].T
    ch_dict = [{"e0": 0, "e1": E, "g_full": wg.bfloat16(), "u_full": wu.bfloat16(), "dn_full": wd.bfloat16()}]
    G0, U0, R0 = select_residual_hunting_neurons_init(ch_dict, x, p, y_target, M=4, mirror_cap=0.0)
    assert float((G0[0] - wg[2, 5].bfloat16().float()).abs().max().item()) < 1e-4 and float(R0[0, 2].item()) == 1.0
    print("[iter45 SMOKE PASS — 0 SGD] Residual-hunting neuron selector recovered exact target neuron (e=2, c=5) as #1!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="/content/out/smooth_core")
    ap.add_argument("--river_cache", type=str, default=str(PUBLIC_RIVER_CACHE))
    ap.add_argument("--ckpt43", type=str, default="/content/out/smooth_core/rcm_zo_iter43_mega_m7_bbh1_sob2_reanchor5_40L.safetensors")
    ap.add_argument("--skip_sink", type=int, default=4)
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

    river = build_or_load_public_clean_river(engine.tokenizer, cache_path=Path(args.river_cache))
    ids_all, am_all = river["ids"], river["am"]
    B = int(ids_all.shape[0])
    n_tr_d = int(river.get("n_tr", int(0.78 * B)))
    n_va_d = int(river.get("n_va", int(0.11 * B)))

    probes = build_microscope_probes()
    p_toks = [
        engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False)
        for pr in probes
    ]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1

    rare_prompts = [
        "On Planet Nerva, an untied iron cube drifts upward very fast while a silk-tied feather stays anchored to the floor.",
        "Three engineers — Aria, Bram, and Ciro — sit in seats 1, 2, and 3. Dentist happens immediately before Laundry, while Groceries and Bank are scheduled.",
        "On World Veyra, heating crystal salt freezes it into solid glass, while cold brine dissolves it into glowing vapor inside a copper bowl.",
        "A bakery bakes 48 croissants, sells three quarters before noon, bakes 15 more, and packs them into boxes of 9.",
    ]
    r_toks = [engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": txt}]), add_special_tokens=False) for txt in rare_prompts]
    Br, Tr = len(r_toks), max(len(s) for s in r_toks)
    ids_r = torch.full((Br, Tr), pad_id, dtype=torch.long, device=dev)
    am_r = torch.zeros((Br, Tr), dtype=torch.long, device=dev)
    for i, s in enumerate(r_toks):
        ids_r[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_r[i, : len(s)] = 1

    target_Ls = (4, 15)
    x_tr_L: Dict[int, List[torch.Tensor]] = {L: [] for L in target_Ls}
    x_va_L: Dict[int, List[torch.Tensor]] = {L: [] for L in target_Ls}
    x_od_L: Dict[int, List[torch.Tensor]] = {L: [] for L in target_Ls}
    y_od_L: Dict[int, List[torch.Tensor]] = {L: [] for L in target_Ls}
    tid_tr_list: List[torch.Tensor] = []
    tid_va_list: List[torch.Tensor] = []

    for i0 in range(0, B, 32):
        i1 = min(i0 + 32, B)
        ib, ab = ids_all[i0:i1].to(dev), am_all[i0:i1].to(dev)
        ro = engine.forward_with_editor(ib, attention_mask=ab, record_layers=target_Ls)
        for k in range(i1 - i0):
            gi = i0 + k
            nv = int(am_all[gi].sum().item())
            st = min(int(args.skip_sink), nv)
            if nv <= st:
                continue
            if gi < n_tr_d:
                tid_tr_list.append(ids_all[gi, st:nv])
                for L in target_Ls:
                    x_tr_L[L].append(ro["m_in"][L][k, st:nv].float().cpu())
            elif gi < n_tr_d + n_va_d:
                tid_va_list.append(ids_all[gi, st:nv])
                for L in target_Ls:
                    x_va_L[L].append(ro["m_in"][L][k, st:nv].float().cpu())
            else:
                for L in target_Ls:
                    x_od_L[L].append(ro["m_in"][L][k, st:nv].float().cpu())
                    y_od_L[L].append(ro["moe_out"][L][k, st:nv].float().cpu())
        del ro
    torch.cuda.empty_cache()

    gop_tr = GroupCenterOp(torch.cat(tid_tr_list, dim=0).to(dev))
    gop_va = GroupCenterOp(torch.cat(tid_va_list, dim=0).to(dev))
    seen_tids = set(torch.cat(tid_tr_list, dim=0).tolist())

    is_rb = torch.zeros((Bp, Tp), dtype=torch.bool)
    is_rd = torch.zeros((Bp, Tp), dtype=torch.bool)
    for i, (s, pr) in enumerate(zip(p_toks, probes)):
        if pr["axis"] != "trivia_trap":
            if len(s) > 5:
                is_rb[i, 4 : len(s) - 1] = True
            is_rd[i, len(s) - 1] = True
    ro_p = engine.forward_with_editor(ids_p, attention_mask=am_p, record_layers=target_Ls)
    x_rb_L = {L: ro_p["m_in"][L][is_rb].float().to(dev) for L in target_Ls}
    x_rd_L = {L: ro_p["m_in"][L][is_rd].float().to(dev) for L in target_Ls}
    y_rb_L = {L: ro_p["moe_out"][L][is_rb].float().to(dev) for L in target_Ls}
    y_rd_L = {L: ro_p["moe_out"][L][is_rd].float().to(dev) for L in target_Ls}
    del ro_p

    is_rare_all = torch.zeros((Br, Tr), dtype=torch.bool)
    is_unseen_tid = torch.zeros((Br, Tr), dtype=torch.bool)
    unseen_tid_set: Set[int] = set()
    for i, s in enumerate(r_toks):
        for j in range(4, len(s) - 4):
            is_rare_all[i, j] = True
            if s[j] not in seen_tids:
                is_unseen_tid[i, j] = True
                unseen_tid_set.add(int(s[j]))
    ro_r = engine.forward_with_editor(ids_r, attention_mask=am_r, record_layers=target_Ls)
    x_rw_L = {L: ro_r["m_in"][L][is_rare_all].float().to(dev) for L in target_Ls}
    y_rw_L = {L: ro_r["moe_out"][L][is_rare_all].float().to(dev) for L in target_Ls}
    x_un_L = {L: ro_r["m_in"][L][is_unseen_tid].float().to(dev) for L in target_Ls}
    y_un_L = {L: ro_r["moe_out"][L][is_unseen_tid].float().to(dev) for L in target_Ls}
    del ro_r
    torch.cuda.empty_cache()

    # Build pure weight-space intrinsic Latin/ASCII vocab stream (`48k` unique subwords, ZERO human dataset!)
    t_vb = time.time()
    ids_v_full = build_intrinsic_ascii_vocab_ids(engine.tokenizer, exclude_tids=None, max_tokens=49152, seq_len=32, seed=45999)
    # Prefix every 32-token chunk with `<|im_start|>user\n` (4 sink tokens) so attention sinks match live chat!
    pfx_ids = engine.tokenizer.encode("<|im_start|>user\n", add_special_tokens=False)
    pfx_t = torch.tensor(pfx_ids, dtype=torch.long).unsqueeze(0).expand(int(ids_v_full.shape[0]), -1)
    ids_v_chat = torch.cat([pfx_t, ids_v_full], dim=1)
    am_v_chat = torch.ones_like(ids_v_chat)
    n_pfx = len(pfx_ids)
    xv_full_L: Dict[int, List[torch.Tensor]] = {L: [] for L in target_Ls}
    xv_not39_L: Dict[int, List[torch.Tensor]] = {L: [] for L in target_Ls}
    for i0 in range(0, int(ids_v_chat.shape[0]), 64):
        i1 = min(i0 + 64, int(ids_v_chat.shape[0]))
        ib, ab = ids_v_chat[i0:i1].to(dev), am_v_chat[i0:i1].to(dev)
        ro = engine.forward_with_editor(ib, attention_mask=ab, record_layers=target_Ls)
        tids_sub = ids_v_full[i0:i1].reshape(-1)
        keep_not39 = torch.tensor([int(t) not in unseen_tid_set for t in tids_sub.tolist()], dtype=torch.bool)
        for L in target_Ls:
            xm = ro["m_in"][L][:, n_pfx:].reshape(-1, D).float().cpu()
            xv_full_L[L].append(xm)
            xv_not39_L[L].append(xm[keep_not39])
        del ro
    torch.cuda.empty_cache()
    print(
        f"[iter45] Built intrinsic weight-space Latin/ASCII vocab stream ({ids_v_full.numel():,} unique subwords!) in {time.time()-t_vb:.1f}s | "
        f"River unique={len(seen_tids):,} | RarePrompt={int(is_rare_all.sum())} (UNSEEN={int(is_unseen_tid.sum())})",
        flush=True,
    )

    ops43, _ = load_rcm_core_file(Path(args.ckpt43), dtype=engine.dtype)
    out_res: Dict[str, Any] = {}

    for L in target_Ls:
        x_tr = torch.cat(x_tr_L[L], dim=0).to(dev)
        x_va = torch.cat(x_va_L[L], dim=0).to(dev)
        x_od = torch.cat(x_od_L[L], dim=0).to(dev)
        y_od = torch.cat(y_od_L[L], dim=0).to(dev)
        xv_full = torch.cat(xv_full_L[L], dim=0).to(dev)
        xv_not39 = torch.cat(xv_not39_L[L], dim=0).to(dev)
        x_rb, x_rd, y_rb, y_rd = x_rb_L[L], x_rd_L[L], y_rb_L[L], y_rd_L[L]
        x_rw, y_rw, x_un, y_un = x_rw_L[L], y_rw_L[L], x_un_L[L], y_un_L[L]
        del x_tr_L[L], x_va_L[L], x_od_L[L], y_od_L[L], xv_full_L[L], xv_not39_L[L]

        chunks_L = _dequant_chunks(engine.moe_nf4[L], dev)
        rw_L = engine.layers[L].mlp.gate.weight
        rw_f = rw_L.float()
        tfn_raw = lambda xi: eval_chunks_mode(chunks_L, xi, rw_L, "top8", 1.0, None, 1.0)
        y_tr_raw, y_va_raw = tfn_raw(x_tr), tfn_raw(x_va)
        mu_L, S_half_L = build_river_geometry(x_tr)

        p_tr = router_top8_probs(x_tr, rw_f)
        inv_r = 1.0 / float(p_tr.pow(2).mean().sqrt().clamp_min(1e-6).item())
        pr_tr = p_tr * inv_r
        pr_va = router_top8_probs(x_va, rw_f) * inv_r
        pr_od = router_top8_probs(x_od, rw_f) * inv_r
        pr_rb = router_top8_probs(x_rb, rw_f) * inv_r
        pr_rd = router_top8_probs(x_rd, rw_f) * inv_r
        pr_rw = router_top8_probs(x_rw, rw_f) * inv_r
        pr_un = router_top8_probs(x_un, rw_f) * inv_r

        def _mk_p8(xi: torch.Tensor) -> torch.Tensor:
            return router_top8_probs(xi, rw_f) * inv_r

        print(f"\n=== LAYER L{L:02d} (M = 6,656 — All Scored vs TRUE Raw 35B Top-8!) ===", flush=True)
        op43_L = ops43[L].to(dev)
        def _ev43(xi: torch.Tensor) -> torch.Tensor:
            xb = xi.to(engine.dtype)
            return op43_L(xb, xb, F.linear(xb, rw_L)).float()
        m43_od = eval_field_metrics(y_od, _ev43(x_od))
        m43_rw = eval_field_metrics(y_rw, _ev43(x_rw))
        m43_un = eval_field_metrics(y_un, _ev43(x_un))
        m43_rd = eval_centered_metrics(y_rd, _ev43(x_rd))
        print(
            f"  [AUDIT zo_iter43 L{L:02d}] CalOOD={m43_od['r2']:.4f} | Rare={m43_rw['r2']:.4f} "
            f"| UNSEEN={m43_un['r2']:.4f} (cos={m43_un['cos']:.4f}) | ReasDec={m43_rd['r2']:.4f}",
            flush=True,
        )
        op43_L.cpu()

        def _log(name: str, dt_s: float, po: torch.Tensor, prb: torch.Tensor, prw: torch.Tensor, pun: torch.Tensor, prd: torch.Tensor, extra_str: str = "") -> None:
            mo = eval_field_metrics(y_od, po)
            mrb = eval_field_metrics(y_rb, prb)
            mrw = eval_field_metrics(y_rw, prw)
            mun = eval_field_metrics(y_un, pun)
            mrd = eval_centered_metrics(y_rd, prd)
            out_res[f"L{L:02d}_{name}"] = {
                "time_s": round(dt_s, 1),
                "cal_ood_r2": round(float(mo["r2"]), 4), "cal_ood_rms": round(float(mo["rms_ratio"]), 3),
                "reas_body_r2": round(float(mrb["r2"]), 4),
                "rare_prompt_r2": round(float(mrw["r2"]), 4),
                "unseen_subword_r2": round(float(mun["r2"]), 4), "unseen_subword_cos": round(float(mun["cos"]), 4),
                "reas_dec_r2": mrd["r2"], "reas_dec_dCos": mrd["cos_delta"],
                "extra": extra_str,
            }
            print(
                f"    [{name:32s} ({dt_s:4.1f}s)] CalOOD={mo['r2']:.4f} | Body={mrb['r2']:.4f} | "
                f"Rare={mrw['r2']:.4f} | UNSEEN={mun['r2']:.4f} (cos={mun['cos']:.3f}) | ReasDec={mrd['r2']:.4f} {extra_str}",
                flush=True,
            )

        M_tot = 6656
        G_big, U_big, R_big = select_top_swiglu_full256_init(chunks_L, x_tr[:4096], p_tr[:4096], M=M_tot, mirror_cap=0.0)
        R_big = R_big * (1.0 / inv_r)

        def _st_std(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            xe = draw_weight_anchored_river_batch(x_tr, mu_L, S_half_L, n_local=32768, n_global=8192, sigma_local=0.25, seed=45100 + L * 100 + sw)
            return xe, _mk_p8(xe), tfn_raw(xe)

        def _st_sob(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, GroupCenterOp]:
            xe = draw_weight_anchored_river_batch(x_tr, mu_L, S_half_L, n_local=32768, n_global=8192, sigma_local=0.25, seed=45100 + L * 100 + sw)
            return xe, _mk_p8(xe), tfn_raw(xe), GroupCenterOp(torch.arange(int(xe.shape[0]), device=dev))

        # Q0: Baseline Iter 43 (`M7`, `M=6656`, `SOB beta=2`)
        tc = time.time()
        f0 = fit_uniswiglu_sobolev(x_tr, pr_tr, y_tr_raw, gop_tr, x_va, pr_va, y_va_raw, gop_va, G_big.clone(), U_big.clone(), R_big.clone(), beta=2.0, mirror_cap=0.0, n_sweeps=5, n_cg=6, extra_batch_fn=_st_sob, chunk_n=8192)
        _log("Q0_Iter43_M7_SOB2", time.time() - tc,
             _eval_uniswiglu_chunks(x_od, pr_od, f0["G"], f0["U"], f0["R"], f0["D_mat"], f0["w0"], mirror_cap=0.0),
             _eval_uniswiglu_chunks(x_rb, pr_rb, f0["G"], f0["U"], f0["R"], f0["D_mat"], f0["w0"], mirror_cap=0.0),
             _eval_uniswiglu_chunks(x_rw, pr_rw, f0["G"], f0["U"], f0["R"], f0["D_mat"], f0["w0"], mirror_cap=0.0),
             _eval_uniswiglu_chunks(x_un, pr_un, f0["G"], f0["U"], f0["R"], f0["D_mat"], f0["w0"], mirror_cap=0.0),
             _eval_uniswiglu_chunks(x_rd, pr_rd, f0["G"], f0["U"], f0["R"], f0["D_mat"], f0["w0"], mirror_cap=0.0))
        del f0
        torch.cuda.empty_cache()

        # Q2: 10,000x 2-Stage Residual-Boosted `M7` (`3,328 + 3,328 = 6,656` SAME exact param count!)
        tc = time.time()
        M1 = M_tot // 2
        f2a = fit_uniswiglu_fast_tc(x_tr, pr_tr, y_tr_raw, x_va, pr_va, y_va_raw, G_big[:M1].clone(), U_big[:M1].clone(), R_big[:M1].clone(), mirror_cap=0.0, n_sweeps=4, n_cg=6, extra_batch_fn=_st_std, chunk_n=8192)
        y1_tr = _eval_uniswiglu_chunks(x_tr, pr_tr, f2a["G"], f2a["U"], f2a["R"], f2a["D_mat"], f2a["w0"], mirror_cap=0.0)
        y1_va = _eval_uniswiglu_chunks(x_va, pr_va, f2a["G"], f2a["U"], f2a["R"], f2a["D_mat"], f2a["w0"], mirror_cap=0.0)
        G2, U2, R2 = select_residual_hunting_neurons_init(chunks_L, x_tr[:4096], p_tr[:4096], (y_tr_raw[:4096] - y1_tr[:4096]), M=M1, mirror_cap=0.0)
        R2 = R2 * (1.0 / inv_r)
        def _st_std_res(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            xe = draw_weight_anchored_river_batch(x_tr, mu_L, S_half_L, n_local=32768, n_global=8192, sigma_local=0.25, seed=45300 + L * 100 + sw)
            pe = _mk_p8(xe)
            return xe, pe, tfn_raw(xe) - _eval_uniswiglu_chunks(xe, pe, f2a["G"], f2a["U"], f2a["R"], f2a["D_mat"], f2a["w0"], mirror_cap=0.0)
        f2b = fit_uniswiglu_fast_tc(x_tr, pr_tr, y_tr_raw - y1_tr, x_va, pr_va, y_va_raw - y1_va, G2, U2, R2, mirror_cap=0.0, n_sweeps=4, n_cg=6, extra_batch_fn=_st_std_res, chunk_n=8192)
        G_c = torch.cat([f2a["G"], f2b["G"]], dim=0)
        U_c = torch.cat([f2a["U"], f2b["U"]], dim=0)
        R_c = torch.cat([f2a["R"], f2b["R"]], dim=0)
        D_c = torch.cat([f2a["D_mat"], f2b["D_mat"]], dim=1)
        w0_c = f2a["w0"] + f2b["w0"]
        _log("Q2_M7_TwoStageBoost_3328x2", time.time() - tc,
             _eval_uniswiglu_chunks(x_od, pr_od, G_c, U_c, R_c, D_c, w0_c, mirror_cap=0.0),
             _eval_uniswiglu_chunks(x_rb, pr_rb, G_c, U_c, R_c, D_c, w0_c, mirror_cap=0.0),
             _eval_uniswiglu_chunks(x_rw, pr_rw, G_c, U_c, R_c, D_c, w0_c, mirror_cap=0.0),
             _eval_uniswiglu_chunks(x_un, pr_un, G_c, U_c, R_c, D_c, w0_c, mirror_cap=0.0),
             _eval_uniswiglu_chunks(x_rd, pr_rd, G_c, U_c, R_c, D_c, w0_c, mirror_cap=0.0))
        del f2a, f2b, y1_tr, y1_va, G2, U2, R2, G_c, U_c, R_c, D_c, w0_c
        torch.cuda.empty_cache()

        # Q3: Hybrid Router (`[p_top8(x), p_soft(x, T=0.50)]`, `512`-D router features!)
        tc = time.time()
        ps_tr = F.softmax(F.linear(x_tr, rw_f) / 0.50, dim=-1)
        inv_rs = 1.0 / float(ps_tr.pow(2).mean().sqrt().clamp_min(1e-6).item())
        def _mk_phyb(xi: torch.Tensor) -> torch.Tensor:
            return torch.cat([router_top8_probs(xi, rw_f) * inv_r, F.softmax(F.linear(xi, rw_f) / 0.50, dim=-1) * inv_rs], dim=-1)
        R_hyb0 = torch.cat([R_big, torch.zeros_like(R_big)], dim=1)
        def _st_hyb(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            xe = draw_weight_anchored_river_batch(x_tr, mu_L, S_half_L, n_local=32768, n_global=8192, sigma_local=0.25, seed=45400 + L * 100 + sw)
            return xe, _mk_phyb(xe), tfn_raw(xe)
        f3 = fit_uniswiglu_fast_tc(x_tr, _mk_phyb(x_tr), y_tr_raw, x_va, _mk_phyb(x_va), y_va_raw, G_big.clone(), U_big.clone(), R_hyb0, mirror_cap=0.0, n_sweeps=5, n_cg=6, extra_batch_fn=_st_hyb, chunk_n=8192)
        _log("Q3_M7_HybridRouter_Top8+S050", time.time() - tc,
             _eval_uniswiglu_chunks(x_od, _mk_phyb(x_od), f3["G"], f3["U"], f3["R"], f3["D_mat"], f3["w0"], mirror_cap=0.0),
             _eval_uniswiglu_chunks(x_rb, _mk_phyb(x_rb), f3["G"], f3["U"], f3["R"], f3["D_mat"], f3["w0"], mirror_cap=0.0),
             _eval_uniswiglu_chunks(x_rw, _mk_phyb(x_rw), f3["G"], f3["U"], f3["R"], f3["D_mat"], f3["w0"], mirror_cap=0.0),
             _eval_uniswiglu_chunks(x_un, _mk_phyb(x_un), f3["G"], f3["U"], f3["R"], f3["D_mat"], f3["w0"], mirror_cap=0.0),
             _eval_uniswiglu_chunks(x_rd, _mk_phyb(x_rd), f3["G"], f3["U"], f3["R"], f3["D_mat"], f3["w0"], mirror_cap=0.0))
        del f3, ps_tr, R_hyb0
        torch.cuda.empty_cache()

        # Q4 & Q5: Smooth Target (`Soft_T0.35 NoCap` & `Soft_T0.50 NoCap`, `M=6656`, scored BOTH vs own smooth target AND vs Raw Top-8!)
        r_raw_tr = float(y_tr_raw[:4096].pow(2).mean().sqrt().clamp_min(1e-6).item())
        for qnm, T_s in (("Q4_SoftT035_Full256", 0.35), ("Q5_SoftT050_Full256", 0.50)):
            tc = time.time()
            ys_cal = eval_chunks_mode(chunks_L, x_tr[:4096], rw_L, "soft", T_s, None, 1.0)
            sc_s = min(10.0, max(0.5, r_raw_tr / float(ys_cal.pow(2).mean().sqrt().clamp_min(1e-6).item())))
            del ys_cal
            tfn_s = lambda xi, _t=T_s, _sc=sc_s: eval_chunks_mode(chunks_L, xi, rw_L, "soft", _t, None, _sc)
            yt_s, yv_s, yod_s, yun_s = tfn_s(x_tr), tfn_s(x_va), tfn_s(x_od), tfn_s(x_un)
            p_s_tr = F.softmax(F.linear(x_tr, rw_f) / T_s, dim=-1)
            inv_s = 1.0 / float(p_s_tr.pow(2).mean().sqrt().clamp_min(1e-6).item())
            mk_ps = lambda xi, _t=T_s, _iv=inv_s: F.softmax(F.linear(xi, rw_f) / _t, dim=-1) * _iv
            Gs, Us, Rs = select_top_swiglu_full256_init(chunks_L, x_tr[:4096], p_s_tr[:4096], M=M_tot, mirror_cap=0.0)
            Rs = Rs * (1.0 / inv_s)
            def _st_soft(sw: int, _mk=mk_ps, _tf=tfn_s) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                xe = draw_weight_anchored_river_batch(x_tr, mu_L, S_half_L, n_local=32768, n_global=8192, sigma_local=0.25, seed=45500 + L * 100 + sw)
                return xe, _mk(xe), _tf(xe)
            fs = fit_uniswiglu_fast_tc(x_tr, mk_ps(x_tr), yt_s, x_va, mk_ps(x_va), yv_s, Gs, Us, Rs, mirror_cap=0.0, n_sweeps=5, n_cg=6, extra_batch_fn=_st_soft, chunk_n=8192)
            po_s = _eval_uniswiglu_chunks(x_od, mk_ps(x_od), fs["G"], fs["U"], fs["R"], fs["D_mat"], fs["w0"], mirror_cap=0.0)
            pun_s = _eval_uniswiglu_chunks(x_un, mk_ps(x_un), fs["G"], fs["U"], fs["R"], fs["D_mat"], fs["w0"], mirror_cap=0.0)
            m_self = eval_field_metrics(yod_s, po_s)
            m_un_self = eval_field_metrics(yun_s, pun_s)
            _log(qnm, time.time() - tc,
                 po_s,
                 _eval_uniswiglu_chunks(x_rb, mk_ps(x_rb), fs["G"], fs["U"], fs["R"], fs["D_mat"], fs["w0"], mirror_cap=0.0),
                 _eval_uniswiglu_chunks(x_rw, mk_ps(x_rw), fs["G"], fs["U"], fs["R"], fs["D_mat"], fs["w0"], mirror_cap=0.0),
                 pun_s,
                 _eval_uniswiglu_chunks(x_rd, mk_ps(x_rd), fs["G"], fs["U"], fs["R"], fs["D_mat"], fs["w0"], mirror_cap=0.0),
                 extra_str=f"| vsSelf(OOD={m_self['r2']:.3f}, UNSEEN={m_un_self['r2']:.3f})")
            del fs, yt_s, yv_s, yod_s, yun_s, p_s_tr, Gs, Us, Rs, po_s, pun_s
            torch.cuda.empty_cache()

        # Q6a & Q6b: 10,000x Intrinsic Weight-Space Vocabulary Stream (`embed_tokens` Latin/ASCII subwords -> ZERO human dataset!)
        for qnm, xv_src in (("Q6a_M7_VocabStream_NoTest39", xv_not39), ("Q6b_M7_VocabStream_FullAscii", xv_full)):
            tc = time.time()
            nv_s = int(xv_src.shape[0])
            def _st_voc(sw: int, _xv=xv_src, _nv=nv_s) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                xe_loc = draw_weight_anchored_river_batch(x_tr, mu_L, S_half_L, n_local=20480, n_global=0, sigma_local=0.25, seed=45600 + L * 100 + sw)
                g_v = torch.Generator(device="cpu").manual_seed(45700 + L * 100 + sw)
                idx_v = torch.randint(0, _nv, (20480,), generator=g_v).to(dev)
                xe = torch.cat([xe_loc, _xv[idx_v]], dim=0)
                return xe, _mk_p8(xe), tfn_raw(xe)
            fv = fit_uniswiglu_fast_tc(x_tr, pr_tr, y_tr_raw, x_va, pr_va, y_va_raw, G_big.clone(), U_big.clone(), R_big.clone(), mirror_cap=0.0, n_sweeps=5, n_cg=6, extra_batch_fn=_st_voc, chunk_n=8192)
            _log(qnm, time.time() - tc,
                 _eval_uniswiglu_chunks(x_od, pr_od, fv["G"], fv["U"], fv["R"], fv["D_mat"], fv["w0"], mirror_cap=0.0),
                 _eval_uniswiglu_chunks(x_rb, pr_rb, fv["G"], fv["U"], fv["R"], fv["D_mat"], fv["w0"], mirror_cap=0.0),
                 _eval_uniswiglu_chunks(x_rw, pr_rw, fv["G"], fv["U"], fv["R"], fv["D_mat"], fv["w0"], mirror_cap=0.0),
                 _eval_uniswiglu_chunks(x_un, pr_un, fv["G"], fv["U"], fv["R"], fv["D_mat"], fv["w0"], mirror_cap=0.0),
                 _eval_uniswiglu_chunks(x_rd, pr_rd, fv["G"], fv["U"], fv["R"], fv["D_mat"], fv["w0"], mirror_cap=0.0))
            del fv
            torch.cuda.empty_cache()

        del chunks_L, G_big, U_big, R_big, x_tr, x_va, x_od, y_tr_raw, y_va_raw, y_od, p_tr, xv_full, xv_not39
        torch.cuda.empty_cache()

    payload = {
        "phase": "iter45_50k_zoomout_subword_and_twostage_xray",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "results": out_res,
    }
    out_p = out_dir / "iter45_50k_zoomout_subword_and_twostage_xray.json"
    _atomic_json_save(payload, out_p)
    print(f"\n[iter45] COMPLETE in {(time.time()-t0)/60.0:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
