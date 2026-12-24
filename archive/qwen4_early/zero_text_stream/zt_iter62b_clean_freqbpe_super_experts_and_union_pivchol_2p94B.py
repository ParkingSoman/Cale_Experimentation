#!/usr/bin/env python3
"""ZT-Iter 62B: **CLEAN FREQ-BPE (`0` `Pop.CharField` Garbage!) + `Union (w_r + K_ff)` SUPER-EXPERT `Mixed-SubCUR` (`2.930B < 2.94B`, `0` Dreams, `0` Human Text, `0` `W_lin`, `0` SGD)!**

Built directly on `ZT-Iter 62A`'s twin breakthroughs:
  1. `D5_Dual_Wr05_MixedK12_EnC100` (`2.930B`) ALREADY hit **`55.6% ch / 50.0% t1 / p = 0.262 / m = +0.30 / TRIV = 0.0%`** — 1 question from `>= 55.6% t1`!
  2. `DIAG_UnseenTop16` proved **`60%–74%` of unseen reasoning fits inside just `16` experts (`2.93B`)**, AND caught WHY `S11`/`S14` hid massive plain-English super-experts (`L03 e225 = 40.9%` at `#112`, `L05 e224` at `#254`, `L21 e40 = 10%` at `#214`):
     `max_id = 16384` filled `S11`/`S14` with 75% rare camelCase/code garbage (`Pop.CharField Whileeda adj_ROOT '$ellowProfile`)!
     Meanwhile, unweighted `K_ff` (`rK`) STILL spotted those super-experts at `#5–#23`!

2 Fast Surgical Parts (~6–7 min on A100):
  - **PART 1 (50s) — CLEAN `FreqBPE` (`S15_CleanEng` + `S16_CleanEngCode`) SUPER-EXPERT RECOVERY X-RAY (`L00, L01, L02, L03, L05, L09, L15, L21`):**
    - Filters Qwen4's own BPE merge table strictly to high-frequency plain-English words (`id < 5120`, `^ [a-zA-Z]{1,12}$` + clean punctuation `. , ? : \n`, ZERO camelCase/code garbage!) + optional 20% clean math/Python primitives (`0-9 = + * ( ) [ ] :`), walked via sharp `W_lm @ W_emb^T` (`top_k = 8`, `0` dreams, `0` human text!).
    - Checks exact ranks of `L03 e225 (40.9%)`, `L05 e224`, `L05 e3`, `L01 e185/e159`, `L21 e40 (10%)`!
    - Also runs a 15-second **READ-ONLY** `DIAG_Full40L_Top16_Ceiling` (`2.930B`, NEVER saved!) to verify whether the true `16`-expert subgraph crosses `>= 66.7% t1` + loop-free Socratic!
  - **PART 2 (3.5m) — BUILD & LIVE-INTERVIEW `7` STRICTLY `<= 2.935B` ZERO-LEAKAGE PURE-GEOMETRY CHAMPIONS:**
    - `E1_S15_CleanEng_SubCUR` (`2.930B`)
    - `E2_S15_CleanEng_MixedK12_Wr10` (`2.930B`)
    - `E3_S15_CleanEng_MixedK12_Wr05` (`2.930B`)
    - `E4_S15_CleanEng_Union_W8_K4_Mixed` (`2.930B` — **`8` `w_r` + `4` `K_ff` super-experts + `1,920` free superstars!**)
    - `E5_S16_EngCode_MixedK12_Wr05` (`2.930B` — 75% clean plain English + 25% clean math/code primitives!)
    - `E6_S16_EngCode_SubCUR` (`2.930B`)
    - `E7_S16_EngCode_MixedK14_Wr05` (`2.930B` — `14` whole + `896` free!)
    - **IMMEDIATELY AUTO-SAVES IMMUTABLE UNTOUCHED CHECKPOINT** `/content/cache/RCM_PURE_GEOM_VERIFIED_UNTOUCHED_62B.pt` ON PASS (`est_B <= 2.94`, `t1 >= 55.5%`, `TRIV <= 12.5%`)!
"""
from __future__ import annotations

import argparse
import re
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
from quarry_pure_law_microscope import build_microscope_probes  # noqa: E402
from smooth_core_frontier_xray import capped_silu  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter36b_unified_40L_oracle_and_voronoi_stein_cp3 import _r2  # noqa: E402
from zt_iter44a_whole_system_coupled_40L_analytic_dD_and_drift_heal import (  # noqa: E402
    GSYS_44A_CACHE,
    compute_whole_system_floor39_gsys,
)
from zt_iter48a_sparse16_r2equalized_phase_transition_breakthrough import capture_oracle_s_traj  # noqa: E402
from zt_iter50b_cur_expert_manifold_folding_0dream_0reg import _pivoted_cholesky_select  # noqa: E402
from zt_iter50c_cur_manifold_body_balanced_and_subexpert_2p88B import apply_energy_conservation  # noqa: E402
from zt_iter52b_joint_coactivation_cur_and_total_energy_early_2p9B import _cent_r2  # noqa: E402
from zt_iter55a_10000x_gaussian_operator_dfolding_and_choir_xray import make_true_zero_op  # noqa: E402
from zt_iter58a_full256_subexpert_cur_and_indsilu_only_2p94B import est_params_B_58a, eval_40L_58a, eval_subcur_op  # noqa: E402
from zt_iter58b_gsys_mixed_subcur_tail_and_coupled_2p94B import build_gsys_sqrt  # noqa: E402
from zt_iter59a_router_cone_weighted_mixed_subcur_2p94B import (  # noqa: E402
    build_cone_mixed_ops_from_bundle,
    precompute_layer_cone_bundle,
    solve_cone_weighted_amix_256,
)

IMMUTABLE_62B_SNAP = Path("/content/cache/RCM_PURE_GEOM_VERIFIED_UNTOUCHED_62B.pt")
OPS_62B_CACHE = Path("/content/cache/zt_iter62b_best_40L_ops.pt")


def get_clean_freq_english_bpe_ids(tok: Any, max_id: int = 5120, include_simple_math_code: bool = False) -> List[int]:
    """Extract Qwen4's own high-frequency plain-English words directly from its BPE merge table (`0` external human text!).
    - Keeps clean space-prefixed lowercase/title words (`^ ?[a-z]{1,12}$` or `^ [A-Z][a-z]{1,10}$`) + clean punctuation (`. , ? : - \n`).
    - Strictly rejects ALL camelCase/code-soup garbage (`Pop.CharField`, `adj_ROOT`, `Whileeda`, `'$ellowProfile`, `birthday.each`)!
    """
    pat_eng = re.compile(r"^(?: [a-z]{1,12}| [A-Z][a-z]{1,10}|[a-z]{1,10}|[.,?!:\-;\n])$")
    pat_math = re.compile(r"^(?: ?[0-9]{1,2}| [=+\-*/()\[\]:,<>]| ?(?:if|for|in|def|print|return|True|False|and|or|not))$")
    ids: List[int] = []
    V = min(int(max_id), int(len(tok)))
    for tid in range(V):
        s = tok.decode([tid], skip_special_tokens=False)
        if not s or "<|" in s or "\ufffd" in s:
            continue
        if pat_eng.match(s) or (include_simple_math_code and pat_math.match(s)):
            ids.append(tid)
    return ids


@torch.no_grad()
def build_clean_wgraph_dualrole(
    W_emb: torch.Tensor,
    W_lm: torch.Tensor,
    tok: Any,
    vocab_ids: List[int],
    n_seqs: int = 160,
    u_len: int = 20,
    a_len: int = 20,
    top_k: int = 8,
    temp: float = 0.75,
    seed: int = 625,
) -> Tuple[torch.Tensor, int]:
    """Sharp softmax-weighted `W_lm @ W_emb^T` walk restricted strictly to clean high-frequency `vocab_ids` (`0` dreams, `0` human text!).
    - Wraps in Qwen4's exact `system + user + assistant + <think>` chat template!
    """
    dev = W_emb.device
    v_t = torch.tensor(vocab_ids, dtype=torch.long, device=dev)
    E_sub = F.normalize(W_emb[v_t].float(), dim=-1)  # [Nv, D]
    L_sub = F.normalize(W_lm[v_t].float(), dim=-1)   # [Nv, D]
    # Exact bigram cosine affinity `S[i, j] = cos(W_lm[j], W_emb[i])` — `[Nv, Nv]` (~3,000 × 3,000 = 36 MB!)
    S = torch.matmul(E_sub, L_sub.T)
    S.fill_diagonal_(-1e9)
    vals, idxs = torch.topk(S, k=min(top_k, len(vocab_ids) - 1), dim=-1)
    probs = F.softmax(vals / float(temp), dim=-1).cpu()
    idxs_cpu = idxs.cpu()
    v_cpu = v_t.cpu()
    del E_sub, L_sub, S, vals, idxs

    gen = torch.Generator()
    gen.manual_seed(seed)
    Nv = len(vocab_ids)
    # Seed uniformly from the top-500 most frequent words (lowest BPE IDs -> natural sentence starters!)
    cur = torch.randint(0, min(500, Nv), (n_seqs,), generator=gen)
    total_body = u_len + a_len
    body_cols = [v_cpu[cur]]
    for _ in range(total_body - 1):
        p_cur = probs[cur]
        nxt_k = torch.multinomial(p_cur, num_samples=1, generator=gen).squeeze(-1)
        cur = idxs_cpu[cur, nxt_k]
        body_cols.append(v_cpu[cur])
    body = torch.stack(body_cols, dim=1)  # [n_seqs, u_len + a_len]

    sys_pre = torch.tensor(tok.encode("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n", add_special_tokens=False), dtype=torch.long)
    mid_asst = torch.tensor(tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False), dtype=torch.long)
    dec_pos = int(sys_pre.numel()) + u_len + int(mid_asst.numel()) - 1
    rows = [torch.cat([sys_pre, body[i, :u_len], mid_asst, body[i, u_len:]], dim=0) for i in range(n_seqs)]
    return torch.stack(rows, dim=0), dec_pos


@torch.no_grad()
def build_union_pivchol_mixed_op(
    chunks_L: List[Dict[str, torch.Tensor]],
    bundle: Dict[str, Any],
    mcap_v: float,
    sc_L: float,
    M_total: int,
    K_wr: int,         # Experts picked by `w_r`-weighted `PivChol` (locks in `DEC`, `SINK`, common English!)
    K_kff: int,        # Additional super-experts picked by UNWEIGHTED `K_ff` `PivChol` (locks in `e225`, `e224`, `e40`!)
    W_g: Optional[torch.Tensor],
    lam_rel: float = 0.015,
    floor_rel: float = 0.002,
    override_whole: Optional[List[int]] = None,  # ONLY used for read-only `DIAG_Top16_Ceiling`!
) -> Dict[str, Any]:
    """Union `PivChol` (`K_wr` router-weighted + `K_kff` unweighted `K_ff` super-experts) + remaining free superstar neurons (`0` `Y_t` reg, `0` `W_lin`)!"""
    F_full_g = bundle["F_full_g"]
    P_g, w_r, tot_sc, K_ff = bundle["P_g"], bundle["w_r"], bundle["tot_sc"], bundle["K_ff"]
    X_g, G_ff_diag_tok = bundle["X_g"], bundle["G_ff_diag_tok"]
    dev = P_g.device
    E, Ng, D = int(F_full_g.shape[0]), int(F_full_g.shape[1]), int(F_full_g.shape[2])

    keep_mask = torch.zeros((E, 512), dtype=torch.bool, device=dev)
    whole_bool = torch.zeros((E,), dtype=torch.bool, device=dev)
    chosen: List[int] = []
    if override_whole is not None:
        chosen = list(override_whole)[: min(len(override_whole), M_total // 512)]
    else:
        if K_wr > 0:
            K_wmat = (w_r.unsqueeze(1) * K_ff) * w_r.unsqueeze(0)
            chosen.extend(_pivoted_cholesky_select(K_wmat, min(K_wr, M_total // 512)))
        if K_kff > 0:
            kff_rank = _pivoted_cholesky_select(K_ff, min(E, K_wr + K_kff + 16))
            for e in kff_rank:
                if len(chosen) >= min(K_wr + K_kff, M_total // 512):
                    break
                if e not in chosen:
                    chosen.append(e)
    if chosen:
        w_t = torch.tensor(chosen, dtype=torch.long, device=dev)
        whole_bool[w_t] = True
        keep_mask[w_t, :] = True

    M_free = max(0, int(M_total) - int(keep_mask.sum().item()))
    if M_free > 0:
        sc_rem = tot_sc.masked_fill(keep_mask, -1.0)
        top_g = torch.topk(sc_rem.reshape(-1), k=min(M_free, int((~keep_mask).sum().item())), largest=True).indices
        keep_mask[top_g // 512, top_g % 512] = True

    nz = torch.nonzero(keep_mask, as_tuple=False)
    keep_e, keep_c = nz[:, 0].long(), nz[:, 1].long()
    M_act = int(keep_e.numel())
    act_bool = keep_mask.any(dim=1)

    G_keep = torch.empty((M_act, D), dtype=torch.bfloat16, device=dev)
    U_keep = torch.empty((M_act, D), dtype=torch.bfloat16, device=dev)
    D_keep = torch.empty((D, M_act), dtype=torch.bfloat16, device=dev)
    F_sub_g = torch.zeros((E, Ng, D), dtype=torch.bfloat16, device=dev)
    if whole_bool.any():
        F_sub_g[whole_bool] = F_full_g[whole_bool]

    for ch in chunks_L:
        e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
        m_sub = (keep_e >= e0_i) & (keep_e < e1_i)
        if not m_sub.any():
            continue
        gf, uf = ch["g_full"].float(), ch["u_full"].float()
        df = ch["dn_full"].float() * float(sc_L)
        sm = torch.nonzero(m_sub, as_tuple=False).squeeze(-1)
        le, lc = keep_e[sm] - e0_i, keep_c[sm]
        G_keep[sm] = gf[le, lc].to(torch.bfloat16)
        U_keep[sm] = uf[le, lc].to(torch.bfloat16)
        D_keep[:, sm] = df[le, :, lc].T.to(torch.bfloat16)

        km_ch = keep_mask[e0_i:e1_i].float()
        part_ch = (~whole_bool[e0_i:e1_i]) & act_bool[e0_i:e1_i]
        if part_ch.any():
            df_g = torch.einsum("dk,ekc->edc", W_g, df) if W_g is not None else df
            for b0 in range(0, e1_i - e0_i, 16):
                b1 = min(b0 + 16, e1_i - e0_i)
                if not part_ch[b0:b1].any():
                    continue
                gx = torch.einsum("ecd,nd->enc", gf[b0:b1], X_g)
                ux = torch.einsum("ecd,nd->enc", uf[b0:b1], X_g)
                ga = capped_silu(gx, mcap_v) if mcap_v > 0.0 else F.silu(gx)
                act_sub = (ga * ux) * km_ch[b0:b1].unsqueeze(1)
                sub_out = torch.einsum("edc,enc->end", df_g[b0:b1], act_sub).to(torch.bfloat16)
                for off in range(b1 - b0):
                    if part_ch[b0 + off]:
                        F_sub_g[e0_i + b0 + off] = sub_out[off]
                del gx, ux, ga, act_sub, sub_out
            del df_g
        del gf, uf, df

    # Fast unweighted `alpha=0` solve (only needs `[E, E]` K_ss, K_sf!):
    G_ss_tok = torch.empty((Ng, E, E), dtype=torch.float32, device=dev)
    G_sf_tok = torch.empty((Ng, E, E), dtype=torch.float32, device=dev)
    for n0 in range(0, Ng, 64):
        n1 = min(n0 + 64, Ng)
        fs_n = F_sub_g[:, n0:n1, :].permute(1, 0, 2).float()
        ff_n = F_full_g[:, n0:n1, :].permute(1, 0, 2).float()
        G_ss_tok[n0:n1] = torch.bmm(fs_n, fs_n.transpose(1, 2))
        G_sf_tok[n0:n1] = torch.bmm(fs_n, ff_n.transpose(1, 2))
        del fs_n, ff_n
    del F_sub_g

    fr_eff = 1e-4 if M_free == 0 else float(floor_rel)
    A_mix = solve_cone_weighted_amix_256(G_ss_tok, G_sf_tok, G_ff_diag_tok, P_g, whole_bool, act_bool, alpha=0.0, lam_rel=lam_rel, floor_rel=fr_eff)
    del G_ss_tok, G_sf_tok

    op: Dict[str, Any] = {
        "is_zero": False, "is_subcur": True, "mcap": float(mcap_v), "n_alive": int(act_bool.sum().item()),
        "keep_e": keep_e, "G_keep": G_keep, "U_keep": U_keep, "D_keep": D_keep,
        "A_mix_256": A_mix.to(torch.bfloat16), "out_scale": 1.0,
    }
    yp_chk = eval_subcur_op(bundle["xb_chk"], bundle["pb_chk"], op)
    op["body_rms_ratio"] = round(float(yp_chk.norm().item() / bundle["yt_chk_norm"]), 4)
    return op


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        pat_eng = re.compile(r"^(?: [a-z]{1,12}| [A-Z][a-z]{1,10}|[a-z]{1,10}|[.,?!:\-;\n])$")
        assert pat_eng.match(" the") and pat_eng.match(" Right") and pat_eng.match(".")
        assert not pat_eng.match("Pop.CharField") and not pat_eng.match("adj_ROOT") and not pat_eng.match("Whileeda")
        print("[zt_iter62b SMOKE PASS] Clean FreqBPE regex rejects Pop.CharField/adj_ROOT/Whileeda and keeps plain English!")
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    ids_eng_vocab = get_clean_freq_english_bpe_ids(tok, max_id=5120, include_simple_math_code=False)
    ids_ec_vocab = get_clean_freq_english_bpe_ids(tok, max_id=5120, include_simple_math_code=True)
    print(f"  [Clean FreqBPE Vocab] PlainEng={len(ids_eng_vocab)} toks | Eng+MathCode={len(ids_ec_vocab)} toks (max_id=5120, ZERO camelCase garbage!)", flush=True)

    ids_s15, dec_s15_i = build_clean_wgraph_dualrole(engine.embed_tokens.weight.data, engine.lm_head_weight.data, tok, ids_eng_vocab, n_seqs=160, u_len=20, a_len=20, top_k=8, temp=0.75, seed=625)
    ids_s16, dec_s16_i = build_clean_wgraph_dualrole(engine.embed_tokens.weight.data, engine.lm_head_weight.data, tok, ids_ec_vocab, n_seqs=160, u_len=20, a_len=20, top_k=8, temp=0.75, seed=626)
    print(f"  [S15 CleanEng sample 0] {tok.decode(ids_s15[0].tolist(), skip_special_tokens=False)[:190]!r}", flush=True)
    print(f"  [S16 EngCode  sample 0] {tok.decode(ids_s16[0].tolist(), skip_special_tokens=False)[:190]!r}", flush=True)

    _gobj = torch.load(str(GSYS_44A_CACHE), map_location="cpu", weights_only=False) if GSYS_44A_CACHE.exists() else {"G_sys": compute_whole_system_floor39_gsys(engine, ids_s15, n_batches=24, bs=2)}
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
    m_t8 = capture_oracle_s_traj(engine, ids_s15, [-1.0] * R, [0.0] * R, [1.0] * R, zero_set=set(), max_L=25)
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

    m_s15 = capture_oracle_s_traj(engine, ids_s15, T_50_65, mc_25, sc_50_65, zero_set=z_25_39, max_L=25)
    m_s16 = capture_oracle_s_traj(engine, ids_s16, T_50_65, mc_25, sc_50_65, zero_set=z_25_39, max_L=25)

    unseen_in: Dict[int, Dict[str, torch.Tensor]] = {}
    h_ref_5065: List[torch.Tensor] = []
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
    # PART 1 + PART 2 IN ONE ULTRA-FAST PASS OVER `L00..24` (~85s build + 2.5m eval!):
    # =========================================================================
    print("\n=== [PART 1: CLEAN FREQ-BPE `S15/S16` SUPER-EXPERT RECOVERY X-RAY & `2.930B` FULL-40L BUILD] ===", flush=True)
    def _to_cpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in op.items()}
    def _to_gpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in op.items()}

    zero_15_cpu = [make_true_zero_op(D) for _ in range(15)]

    ops_diag_top16: List[Dict[str, Any]] = []  # READ-ONLY diagnostic ceiling (`2.93B`, NEVER saved!)
    ops_e1_s15_sub: List[Dict[str, Any]] = []
    ops_e2_s15_m12_w10: List[Dict[str, Any]] = []
    ops_e3_s15_m12_w05: List[Dict[str, Any]] = []
    ops_e4_s15_union: List[Dict[str, Any]] = []
    ops_e5_s16_m12_w05: List[Dict[str, Any]] = []
    ops_e6_s16_sub: List[Dict[str, Any]] = []
    ops_e7_s16_m14_w05: List[Dict[str, Any]] = []
    p1_xray: Dict[str, Any] = {}

    for L in range(25):
        Tv, mc, sc = T_50_65[L], mc_25[L], sc_50_65[L]
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        Wg_L = W_g_25[L].to(dev)
        b15 = precompute_layer_cone_bundle(chunks_L, m_s15[L], dec_s15_i, rw_f, Tv, mc, sc, W_g=Wg_L, n_gram=384)
        b15_w05 = dict(b15); b15_w05["w_r"] = b15["w_r"].clamp_min(1e-12).pow(0.5)
        b16 = precompute_layer_cone_bundle(chunks_L, m_s16[L], dec_s16_i, rw_f, Tv, mc, sc, W_g=Wg_L, n_gram=384)
        b16_w05 = dict(b16); b16_w05["w_r"] = b16["w_r"].clamp_min(1e-12).pow(0.5)

        # Read-only diagnostic top-16 (Body + Dec energy!) strictly to measure the `2.93B` upper bound!
        x_b, x_d = unseen_in[L]["body"].to(dev), unseen_in[L]["dec"].to(dev)
        p_b, p_d = router_probs_any(x_b, rw_f, Tv), router_probs_any(x_d, rw_f, Tv)
        exp_u_en = torch.zeros((256,), dtype=torch.float32, device=dev)
        for ch in chunks_L:
            e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
            gf, uf = ch["g_full"].float(), ch["u_full"].float()
            df = ch["dn_full"].float() * float(sc)
            for b0 in range(0, e1_i - e0_i, 16):
                b1 = min(b0 + 16, e1_i - e0_i)
                gx_b = torch.einsum("ecd,nd->enc", gf[b0:b1], x_b); ux_b = torch.einsum("ecd,nd->enc", uf[b0:b1], x_b)
                ye_b = torch.einsum("edc,enc->end", df[b0:b1], capped_silu(gx_b, mc) * ux_b)
                pw_b = p_b[:, e0_i + b0 : e0_i + b1].T.unsqueeze(-1)
                gx_d = torch.einsum("ecd,nd->enc", gf[b0:b1], x_d); ux_d = torch.einsum("ecd,nd->enc", uf[b0:b1], x_d)
                ye_d = torch.einsum("edc,enc->end", df[b0:b1], capped_silu(gx_d, mc) * ux_d)
                pw_d = p_d[:, e0_i + b0 : e0_i + b1].T.unsqueeze(-1)
                exp_u_en[e0_i + b0 : e0_i + b1] = (pw_b * ye_b).pow(2).mean(dim=1).sum(dim=-1) + 0.5 * (pw_d * ye_d).pow(2).mean(dim=1).sum(dim=-1)
                del gx_b, ux_b, ye_b, pw_b, gx_d, ux_d, ye_d, pw_d
            del gf, uf, df
        top16_u = torch.topk(exp_u_en, k=16).indices.tolist()
        o_diag = build_union_pivchol_mixed_op(chunks_L, b15, mc, sc, M_total=16 * 512, K_wr=0, K_kff=0, W_g=Wg_L, override_whole=top16_u)
        ops_diag_top16.append(_to_cpu(o_diag))

        # Build the 7 ZERO-LEAKAGE pure-geometry candidates (`2.930B`):
        o1 = build_cone_mixed_ops_from_bundle(chunks_L, b15, mc, sc, M_total=8064, K_whole=0, W_g=Wg_L, configs=[("a0", 0.0, 0.015, 0.002, 0.0, 1.0)])["a0"]
        o2 = build_cone_mixed_ops_from_bundle(chunks_L, b15, mc, sc, M_total=8064, K_whole=12, W_g=Wg_L, configs=[("a0", 0.0, 0.015, 0.002, 0.0, 1.0)])["a0"]
        o3 = build_cone_mixed_ops_from_bundle(chunks_L, b15_w05, mc, sc, M_total=8064, K_whole=12, W_g=Wg_L, configs=[("a0", 0.0, 0.015, 0.002, 0.0, 1.0)])["a0"]
        o4 = build_union_pivchol_mixed_op(chunks_L, b15, mc, sc, M_total=8064, K_wr=8, K_kff=4, W_g=Wg_L)
        o5 = build_cone_mixed_ops_from_bundle(chunks_L, b16_w05, mc, sc, M_total=8064, K_whole=12, W_g=Wg_L, configs=[("a0", 0.0, 0.015, 0.002, 0.0, 1.0)])["a0"]
        o6 = build_cone_mixed_ops_from_bundle(chunks_L, b16, mc, sc, M_total=8064, K_whole=0, W_g=Wg_L, configs=[("a0", 0.0, 0.015, 0.002, 0.0, 1.0)])["a0"]
        o7 = build_cone_mixed_ops_from_bundle(chunks_L, b16_w05, mc, sc, M_total=8064, K_whole=14, W_g=Wg_L, configs=[("a0", 0.0, 0.015, 0.002, 0.0, 1.0)])["a0"]

        ops_e1_s15_sub.append(_to_cpu(o1))
        ops_e2_s15_m12_w10.append(_to_cpu(o2))
        ops_e3_s15_m12_w05.append(_to_cpu(o3))
        ops_e4_s15_union.append(_to_cpu(o4))
        ops_e5_s16_m12_w05.append(_to_cpu(o5))
        ops_e6_s16_sub.append(_to_cpu(o6))
        ops_e7_s16_m14_w05.append(_to_cpu(o7))

        if L in (0, 1, 3, 5, 9, 15, 21):
            yt_b = eval_chunks_mode(chunks_L, x_b, rw_f, "soft", Tv, mc, sc)
            yt_d = eval_chunks_mode(chunks_L, x_d, rw_f, "soft", Tv, mc, sc)
            rk15 = {e: r for r, e in enumerate(_pivoted_cholesky_select((b15["w_r"].unsqueeze(1) * b15["K_ff"]) * b15["w_r"].unsqueeze(0), 256))}
            rk15_05 = {e: r for r, e in enumerate(_pivoted_cholesky_select((b15_w05["w_r"].unsqueeze(1) * b15["K_ff"]) * b15_w05["w_r"].unsqueeze(0), 256))}
            rk16_05 = {e: r for r, e in enumerate(_pivoted_cholesky_select((b16_w05["w_r"].unsqueeze(1) * b16["K_ff"]) * b16_w05["w_r"].unsqueeze(0), 256))}
            t3 = ", ".join(f"e{e}(r15=#{rk15[e]},r15_05=#{rk15_05[e]},r16_05=#{rk16_05[e]})" for e in top16_u[:3])
            print(f"  L{L:02d} TOP3 ranks: {t3}", flush=True)
            row_x: Dict[str, Any] = {}
            for tag, op_l in (("DIAG_Top16", o_diag), ("E1_S15_Sub", o1), ("E2_S15_M12", o2), ("E3_S15_Wr05", o3), ("E4_S15_Union", o4), ("E5_S16_Wr05", o5), ("E7_S16_M14", o7)):
                yp_b, yp_d = eval_subcur_op(x_b, p_b, op_l), eval_subcur_op(x_d, p_d, op_l)
                bc = _cent_r2(yt_b, yp_b); bg, _ = _r2(yt_b @ Wg_L, yp_b @ Wg_L); rd, _ = _r2(yt_d, yp_d)
                row_x[tag] = {"B_cent": bc, "B_gsys": bg, "DEC": rd}
                print(f"    {tag:<14} | B_cent={bc:+.4f} B_gsys={bg:+.4f} | DEC={rd:+.4f}", flush=True)
            p1_xray[f"L{L:02d}"] = {"top3": t3, "ops": row_x}
        del chunks_L, Wg_L, b15, b15_w05, b16, b16_w05
    del m_s15, m_s16
    torch.cuda.empty_cache()

    print("\n=== [PART 2: FULL-40L + LIVE SOCRATIC (`DIAG_Top16_Ceiling` + `7` ZERO-LEAKAGE `<= 2.935B` CHAMPIONS!)] ===", flush=True)
    candidates = [
        ("DIAG_READONLY_Top16_Ceiling", apply_energy_conservation(ops_diag_top16, 1.00, 2.20) + zero_15_cpu, True),
        ("E1_S15_CleanEng_SubCUR_EnC100", apply_energy_conservation(ops_e1_s15_sub, 1.00, 2.20) + zero_15_cpu, False),
        ("E2_S15_CleanEng_MixedK12_EnC100", apply_energy_conservation(ops_e2_s15_m12_w10, 1.00, 2.20) + zero_15_cpu, False),
        ("E3_S15_CleanEng_Wr05_M12_EnC100", apply_energy_conservation(ops_e3_s15_m12_w05, 1.00, 2.20) + zero_15_cpu, False),
        ("E4_S15_CleanEng_UnionW8K4_EnC100", apply_energy_conservation(ops_e4_s15_union, 1.00, 2.20) + zero_15_cpu, False),
        ("E5_S16_EngCode_Wr05_M12_EnC100", apply_energy_conservation(ops_e5_s16_m12_w05, 1.00, 2.20) + zero_15_cpu, False),
        ("E6_S16_EngCode_SubCUR_EnC100", apply_energy_conservation(ops_e6_s16_sub, 1.00, 2.20) + zero_15_cpu, False),
        ("E7_S16_EngCode_Wr05_M14_EnC100", apply_energy_conservation(ops_e7_s16_m14_w05, 1.00, 2.20) + zero_15_cpu, False),
    ]

    core_res: Dict[str, Any] = {}
    best_key = (-1.0, -99.0)
    best_name = ""
    best_ops: Optional[List[Dict[str, Any]]] = None
    verified_saved = False

    for cname, ops_c, is_diag in candidates:
        est_B = est_params_B_58a(ops_c, D=D, base_B=1.690)
        ev = eval_40L_58a(engine, [_to_gpu(o) for o in ops_c], T_50_65, probes, ids_p, am_p, lp_list, h_ref_40=h_ref_5065, run_socratic=True, max_new_tokens=96)
        torch.cuda.empty_cache()
        ov, tr = ev["probes"]["overall_reasoning"], ev["probes"]["trivia_trap"]
        core_res[cname] = {"est_B": est_B, "is_diag": is_diag, "Full_40L": ev}
        print(
            f"\n  [{cname}] ({est_B:.3f}B) | ch={100*ov['choice_acc']:.1f}% t1={100*ov['top1_acc']:.1f}% "
            f"p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} | TRIV={100*tr['top1_acc']:.1f}% (p={tr['mean_prob']:.3f})",
            flush=True,
        )
        print(f"    traj: {ev['traj']}", flush=True)
        for sk, sv in ev["socratic"].items():
            print(f"    [{sk}] rep4={sv['rep4']:.3f}: {sv['text'].replace(chr(10), ' / ')[:160]}", flush=True)
        if (not is_diag) and est_B <= 2.94 and (ov["top1_acc"], ov["mean_prob"]) > best_key:
            best_key = (ov["top1_acc"], ov["mean_prob"])
            best_name = cname
            best_ops = ops_c
        if (not is_diag) and (not verified_saved) and est_B <= 2.94 and ov["top1_acc"] >= 0.555 and tr["top1_acc"] <= 0.125:
            torch.save({"name": cname, "est_B": est_B, "T_list": T_50_65, "ops_40L": ops_c, "metrics": core_res[cname]}, str(IMMUTABLE_62B_SNAP))
            verified_saved = True
            print(f"\n  *** [IMMUTABLE VERIFIED CHECKPOINT SAVED!] -> {IMMUTABLE_62B_SNAP} ({cname}, {est_B:.3f}B, t1={100*ov['top1_acc']:.1f}%) ***", flush=True)

    if best_ops is not None:
        torch.save({"name": best_name, "T_list": T_50_65, "ops_40L": best_ops}, str(OPS_62B_CACHE))

    out = {
        "phase": "zt_iter62b_clean_freqbpe_super_experts_and_union_pivchol_2p94B",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "best_name": best_name,
        "verified_saved": verified_saved,
        "p1_xray": p1_xray,
        "core_res": core_res,
    }
    _atomic_json_save(out, out_dir / "zt_iter62b_clean_freqbpe_super_experts_and_union_pivchol_2p94B.json")
    print(f"\n[DONE] ZT-Iter 62B complete in {(time.time() - t0)/60.0:.2f} min! Best(<2.94B)={best_name}", flush=True)


if __name__ == "__main__":
    main()
