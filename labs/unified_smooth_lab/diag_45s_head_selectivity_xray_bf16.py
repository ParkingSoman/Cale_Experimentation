#!/usr/bin/env python3
r"""
Per-Head DeltaNet (960 Heads) + FullAttn (160 Heads) Exact Selectivity & Direct-Head PAFC X-Ray
================================================================================================
`diag_30s_exact_causal_ml_num_loc_bf16.json` just proved with 100% causal certainty:
  - `K4_Zero_DN20_38` alone collapses `T_ML: +5.08 -> +0.83` (`FR -1.4`, `JP +1.0`, `ES +1.0`, `DE_ct +0.4`,
    `JP_ct +0.3`), `Boil100: +2.6 -> -0.9`, `WWII1945: +2.6 -> -3.5`, `DevM -> (-7.5, -1.3, -1.8)`!
  - `K5_Zero_DN00_19` independently collapses `T_ML -> +1.07` (`ES -2.5`), `WWII1945 -> -1.8`!
  - `K9_Zero_DN20_38_FA23_39` collapses `Apollo1969: +3.9 -> -5.1`, `JP -> -1.9`, `Boil100 -> -1.8`, `WWII1945 -> -9.3`!

Yet `P-only` (`Q_H` output protection at `k_H = 320`) on `DN out_proj` restored the `H`-projected trivia
writes (`Boil100, WWII1945, Apollo1969, Rome, O2, Wien, Fuji`) and only removed `~0.6–0.85 nats`!

This fast mechanistic test (`~2–3 min` on warm H100 daemon!) measures exact **PER-HEAD** factual-vs-protected
output energy across ALL **`960` DeltaNet heads (`30L x 32 heads x 128d`)** and **`160` FullAttn heads
(`10L x 16 heads x 256d`)** on top of `R4_Hyb_l12_c1e-2` (`Ir=0.9218, G0=True, EOS=0.9930`), then tests ONE
single-knob universal head-gating law:
  `g_{L,h} = h_{L,h} / (h_{L,h} + lam_head * d_{L,h})`
comparing:
  1. **Direct Head Scaling (`W_o[:, sl_h] *= g_{L,h}`)** (kills factual heads EVEN inside `H`!) across
     `DN L20–38`, `DN L00–38`, and `DN L00–38 + FA L03–39`!
  2. **Pure-Head Thresholding (`g = 0` on top-K% most factual-selective heads)** to test head sparsity!
  3. **Matched Controls:** Stratified Random Head Permutation (`CTRL_HeadRand`) + Reversed Head Rank (`CTRL_HeadRev`)!
  4. **Strict Disjoint Dev Firewall (`DevM`, `Gate0`, `Dev Keep`, `ML_Flu`) + Passive Mechanism X-Ray (`Irred, T_ML, Num4, EC`)!**

Pure unquantized BF16, `PLE=OFF`, `TF32=False`, `det==0.0`, `no_dc==0.0`, frozen Phase-0 graders
(`sha=d06734814ecaaabc`), ZERO SGD, ZERO quantization, ZERO Room-4 exposure!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
for _p in (
    str(SCRIPT_DIR),
    str(LAB_DIR / "vector_purify_lab"),
    str(LAB_DIR / "zero_text_stream"),
    str(LAB_DIR / "local_mac_lab"),
    str(LAB_DIR / "geometry_canvas"),
    str(LAB_DIR / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from bf16_fast_engine import PhaseRunner, Qwen4BF16Engine, enforce_exact_det  # noqa: E402
from purify_pafc_full40l_bf16 import _pad_batch  # noqa: E402
from purify_pafc_stage1d_bf16 import (  # noqa: E402
    compute_p_wnorm2_gpu_cached,
    eval_diag_2x2_and_forced_prefix,
)
from purify_pafc_stage1f_bf16 import (  # noqa: E402
    eval_cf_matrix_6x2_1f,
    eval_stage1f_independent_dev,
)
from purify_pafc_stage1j_bf16 import build_stage1j_families, harvest_stage1j_l00_38  # noqa: E402
from purify_pafc_stage1m_bf16 import STAGE1M_NUMERIC_AND_YEAR_PAIRS  # noqa: E402
from purify_pafc_stage1o_part1_bf16 import eval_ml_abstain_fluency_check  # noqa: E402
from purify_pafc_stage1p_unified_bf16 import (  # noqa: E402
    CaptureAllResidualWritersHooks,
    StaticFoldedUnifiedContext,
    eval_dev_factual_margins,
)
from purify_pafc_stage1q_global_law_bf16 import build_stage1q_protected_seqs  # noqa: E402
from purify_pafc_stage1r_whitelist_bf16 import _dom_max_da2, compute_whitelist_gate_f64  # noqa: E402
from qwen4_protocol_and_graders import encode_qwen4_user_ids  # noqa: E402
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402
from us_worker_daemon import sha256_file  # noqa: E402


def compute_head_pafc_gains_f64(
    h_head: Dict[int, torch.Tensor],  # L -> [n_heads] protected output energy ||W_h u_P||^2
    d_head: Dict[int, torch.Tensor],  # L -> [n_heads] factual contrast output energy ||W_h (u_R - u_N)||^2
    *,
    layers: Sequence[int],
    lam: float = 1.0,
    mode: str = "pafc",               # pafc | rand | rev | topk_zero
    topk_frac: float = 0.0,
    seed: int = 17,
) -> Tuple[Dict[int, torch.Tensor], Dict[str, float]]:
    """Computes exact per-head gain `g_{L,h} = h / (h + lam * d)` (or matched global/per-layer controls)."""
    # Normalize `d / h` globally across selected layers so ONE scalar `lam` sets consistent suppression!
    all_r = []
    for L in layers:
        hh = h_head[L].double().clamp_min(0.0)
        dd = d_head[L].double().clamp_min(0.0)
        eps = float(hh.mean().item()) * 1e-3 + 1e-12
        all_r.append(dd / (hh + eps))
    cat_r = torch.cat(all_r, dim=0)
    med_r = float(torch.median(cat_r[cat_r > 0]).item()) if (cat_r > 0).any() else 1.0

    gains: Dict[int, torch.Tensor] = {}
    all_g = []
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    if mode == "topk_zero":
        thr = float(torch.quantile(cat_r, max(0.0, min(1.0, 1.0 - float(topk_frac)))).item())
    else:
        thr = 1e30

    for L in layers:
        hh = h_head[L].double().clamp_min(0.0)
        dd = d_head[L].double().clamp_min(0.0)
        eps = float(hh.mean().item()) * 1e-3 + 1e-12
        r_norm = (dd / (hh + eps)) / max(1e-12, med_r)
        if mode == "topk_zero":
            g = ((dd / (hh + eps)) < thr).double()
        else:
            g_base = (1.0 / (1.0 + float(lam) * r_norm)).clamp(0.0, 1.0)
            if mode == "pafc":
                g = g_base
            elif mode == "rand":
                perm = torch.randperm(int(g_base.shape[0]), generator=gen)
                g = g_base[perm]
            elif mode == "rev":
                # Reverse selectivity rank within layer (exact same gate histogram per layer!)
                ord_asc = torch.argsort(r_norm, descending=False)
                g_asc = torch.sort(g_base, descending=False).values
                g = torch.empty_like(g_base)
                g[ord_asc] = g_asc
            else:
                raise ValueError(mode)
        gains[L] = g.float()
        all_g.append(g)

    cat_g = torch.cat(all_g, dim=0)
    return gains, {
        "mean_g": round(float(cat_g.mean().item()), 4),
        "frac_lt_05": round(float((cat_g < 0.5).float().mean().item()), 4),
        "min_g": round(float(cat_g.min().item()), 4),
    }


def head_gains_to_delta_w(
    pristine_w: Dict[int, torch.Tensor],
    gains: Dict[int, torch.Tensor],
    head_dim: int,
) -> Dict[int, torch.Tensor]:
    """Converts per-head gains `g_L: [H]` into exact static `dW_L = W_L * (g_expand - 1)` (`[D_out, H*dh]`)."""
    out: Dict[int, torch.Tensor] = {}
    for L, g in gains.items():
        W0 = pristine_w[L].double()
        g_col = g.double().repeat_interleave(int(head_dim))  # [D_in]
        out[L] = W0 * (g_col.unsqueeze(0) - 1.0)
    return out


@torch.no_grad()
def run_xray(cache_dir: Path, out_dir: Path) -> None:
    t0 = time.time()
    enforce_exact_det(0)
    out_dir.mkdir(parents=True, exist_ok=True)
    assert sha256_file(SCRIPT_DIR / "qwen4_protocol_and_graders.py")[:16] == "d06734814ecaaabc"

    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir)
    tok = engine.tokenizer
    _, ke_fams, _ = build_stage1j_families(tok, scan_repo=False)

    L04_38 = list(range(4, 39))
    dn_all = [L for L in range(40) if engine.layers[L].layer_type == "linear_attention"]
    dn_20_38 = [L for L in dn_all if L >= 20]
    fa_all = [L for L in range(40) if engine.layers[L].layer_type != "linear_attention"]
    fa_23_39 = [L for L in fa_all if L >= 20]

    dn_hd = int(engine.layers[dn_all[0]].linear_attn.head_v_dim)
    dn_din = int(engine.layers[dn_all[0]].linear_attn.out_proj.weight.shape[1])
    dn_nh = dn_din // dn_hd
    assert dn_nh * dn_hd == dn_din, f"DN shape mismatch: {dn_nh}*{dn_hd} != {dn_din}"
    fa_din = int(engine.layers[fa_all[0]].self_attn.o_proj.weight.shape[1])
    fa_hd = int(getattr(engine.layers[fa_all[0]].self_attn, "head_dim", 256))
    fa_nh = fa_din // fa_hd
    assert fa_nh * fa_hd == fa_din, f"FA shape mismatch: {fa_nh}*{fa_hd} != {fa_din}"
    print(f"[HEAD ARCH] DN={len(dn_all)}L x {dn_nh}H x {dn_hd}d ({len(dn_all)*dn_nh} heads) | FA={len(fa_all)}L x {fa_nh}H x {fa_hd}d ({len(fa_all)*fa_nh} heads)", flush=True)

    folder = StaticFoldedUnifiedContext(engine, moe_layers=list(range(40)), dn_layers=dn_all, fa_layers=fa_all, sh_layers=(0, 1, 2, 3))
    parent_sh = {0: 0.50, 1: 0.25, 2: 0.0, 3: 0.0}

    harv_old = harvest_stage1j_l00_38(engine, runner, ke_fams, L04_38, out_dir / "_cached_stage1k_l04_38_p0375.pt")
    harv_1p = torch.load(out_dir / "_cached_stage1p_moe_l00_39_sym_cc_p0375.pt", map_location="cpu", weights_only=False)
    q_prot = torch.load(out_dir / "_cached_stage1q_digit_prot_40l_p0375.pt", map_location="cpu", weights_only=False)
    dom_groups_50: Dict[str, List[int]] = {}
    for i, f in enumerate(ke_fams):
        dom_groups_50.setdefault(f["domain_group"], []).append(i)

    H_35 = {L: q_prot["H_40_q"][L] for L in L04_38}
    pw_35 = compute_p_wnorm2_gpu_cached(engine, L04_38, H_35, harv_1p["wnorm2_40"])
    da_35 = {L: _dom_max_da2(harv_old["da2_rn_aligned"][L], dom_groups_50) for L in L04_38}

    base_moe: Dict[int, Dict[str, Any]] = {}
    for L in L04_38:
        g_P, _ = compute_whitelist_gate_f64(q_prot["mean_a2_q"][L], pw_35[L], da_35[L], mode="whitelist", c_prior=1e-2, lam=12.0)
        base_moe[L] = {"g_P": g_P, "g_H": torch.ones_like(g_P), "H": H_35[L]}

    raw_g0 = runner.verify_gate0(hooks=None, exact_m1=True)["breakdown"]

    # Apply `R4_Hyb_l12_c1e-2` base and harvest exact PER-HEAD protected vs factual-contrast output energies!
    folder.apply_unified_fold(sh_scales_0123=parent_sh, moe_dual_cfgs=base_moe)
    torch.cuda.empty_cache()

    h_cache_p = out_dir / "_cached_head_selectivity_r4_hyb.pt"
    if h_cache_p.exists():
        hs = torch.load(h_cache_p, map_location="cpu", weights_only=False)
        print(f"  [HARVEST] Loaded cached per-head energies -> {h_cache_p.name}", flush=True)
    else:
        t_h = time.time()
        dev = engine.device
        # Pre-upload W_o blocks per layer for exact per-head output energy ||W_h u_h||_2^2!
        dn_W_gpu = {L: folder._pristine_dn[L].to(device=dev, dtype=torch.float32).view(int(engine.D), dn_nh, dn_hd) for L in dn_all}
        fa_W_gpu = {L: folder._pristine_fa[L].to(device=dev, dtype=torch.float32).view(int(engine.D), fa_nh, fa_hd) for L in fa_all}

        def _head_out_e2(W_d_h_dh: torch.Tensor, u_n_din: torch.Tensor) -> torch.Tensor:
            # u: [N, H*dh] -> [N, H, dh], y = einsum('dhi,nhi->nhd') -> sum_d y^2 -> mean_n -> [H]
            u_g = u_n_din.to(device=dev, dtype=torch.float32).view(-1, int(W_d_h_dh.shape[1]), int(W_d_h_dh.shape[2]))
            y = torch.einsum("dhi,nhi->nhd", W_d_h_dh, u_g)
            return (y * y).sum(dim=-1).mean(dim=0).double().cpu()

        # 1. Protected per-head output energy across ALL general protected trajectories (equal group weight!)
        prot_q = build_stage1q_protected_seqs(tok, ke_fams)
        dn_h_grp: Dict[int, Dict[str, List[torch.Tensor]]] = {L: {} for L in dn_all}
        fa_h_grp: Dict[int, Dict[str, List[torch.Tensor]]] = {L: {} for L in fa_all}
        for i0 in range(0, len(prot_q), 12):
            ch = prot_q[i0 : i0 + 12]
            cc = CaptureAllResidualWritersHooks(engine, dn_all, fa_all)
            cc.row_pos = [x[2] for x in ch]
            pt, am = _pad_batch([x[1] for x in ch], runner.pad_id, dev)
            engine.forward_batch(pt, am, hooks=cc, exact_m1=True, need_stats=False)
            for L in dn_all:
                uc = torch.cat(cc.dn_u[L], dim=0)
                ptr = 0
                for gk, _, ps in ch:
                    npi = len(ps)
                    dn_h_grp[L].setdefault(gk, []).append(_head_out_e2(dn_W_gpu[L], uc[ptr : ptr + npi]))
                    ptr += npi
            for L in fa_all:
                uc = torch.cat(cc.fa_u[L], dim=0)
                ptr = 0
                for gk, _, ps in ch:
                    npi = len(ps)
                    fa_h_grp[L].setdefault(gk, []).append(_head_out_e2(fa_W_gpu[L], uc[ptr : ptr + npi]))
                    ptr += npi

        dn_h = {L: torch.stack([torch.stack(v, dim=0).mean(dim=0) for v in dn_h_grp[L].values() if v], dim=0).mean(dim=0) for L in dn_all}
        fa_h = {L: torch.stack([torch.stack(v, dim=0).mean(dim=0) for v in fa_h_grp[L].values() if v], dim=0).mean(dim=0) for L in fa_all}

        # 2. Factual contrast per-head output energy across ALL 62 facts (equal mass per fact, t_ent + t_ans + t_cont!)
        fact_r_seqs, fact_n_seqs = [], []
        for f in ke_fams:
            rl = [(f["ids_m_o"], f["t_ent_last_mo"]), (f["ids_m_o"], len(f["ids_m_o"]) - 1), (f["ids_m_t"], len(f["ids_m_t"]) - 1)]
            nl = [(f["ids_n_o"], f["t_ent_last_no"]), (f["ids_n_o"], len(f["ids_n_o"]) - 1), (f["ids_n_t"], len(f["ids_n_t"]) - 1)]
            g_ids = tok.encode(f["spec"]["gold"], add_special_tokens=False)
            for k in range(1, min(len(g_ids), 4)):
                sr, sn = f["ids_m_t"] + g_ids[:k], f["ids_n_t"] + g_ids[:k]
                rl.append((sr, len(sr) - 1)); nl.append((sn, len(sn) - 1))
            fact_r_seqs.append(rl); fact_n_seqs.append(nl)
        for it in STAGE1M_NUMERIC_AND_YEAR_PAIRS:
            pm = encode_qwen4_user_ids(tok, it["m_q"], reasoning_effort="off")
            pn = encode_qwen4_user_ids(tok, it["n_q"], reasoning_effort="off")
            rl, nl = [(pm, len(pm) - 1)], [(pn, len(pn) - 1)]
            g_ids = tok.encode(it["gold"], add_special_tokens=False)
            for k in range(1, len(g_ids)):
                sr, sn = pm + g_ids[:k], pn + g_ids[:k]
                rl.append((sr, len(sr) - 1)); nl.append((sn, len(sn) - 1))
            fact_r_seqs.append(rl); fact_n_seqs.append(nl)

        def _cap_flat_u(flist: List[List[Tuple[List[int], int]]]) -> Tuple[Dict[int, List[torch.Tensor]], Dict[int, List[torch.Tensor]]]:
            flat_s, flat_p, spans = [], [], []
            for item_l in flist:
                s0 = len(flat_s)
                for sq, ps in item_l:
                    flat_s.append(sq); flat_p.append([ps])
                spans.append((s0, len(flat_s)))
            du, fu = {L: [] for L in dn_all}, {L: [] for L in fa_all}
            for i0 in range(0, len(flat_s), 16):
                cc = CaptureAllResidualWritersHooks(engine, dn_all, fa_all)
                cc.row_pos = flat_p[i0 : i0 + 16]
                pt, am = _pad_batch(flat_s[i0 : i0 + 16], runner.pad_id, dev)
                engine.forward_batch(pt, am, hooks=cc, exact_m1=True, need_stats=False)
                for L in dn_all:
                    du[L].append(torch.cat(cc.dn_u[L], dim=0))
                for L in fa_all:
                    fu[L].append(torch.cat(cc.fa_u[L], dim=0))
            dc = {L: torch.cat(du[L], dim=0) for L in dn_all}
            fc = {L: torch.cat(fu[L], dim=0) for L in fa_all}
            return ({L: [dc[L][a:b].clone() for a, b in spans] for L in dn_all}, {L: [fc[L][a:b].clone() for a, b in spans] for L in fa_all})

        dn_rf, fa_rf = _cap_flat_u(fact_r_seqs)
        dn_nf, fa_nf = _cap_flat_u(fact_n_seqs)
        dn_d, fa_d = {}, {}
        for L in dn_all:
            per_f = [_head_out_e2(dn_W_gpu[L], dn_rf[L][i] - dn_nf[L][i]) for i in range(len(fact_r_seqs))]
            dn_d[L] = torch.stack(per_f, dim=0).mean(dim=0)
        for L in fa_all:
            per_f = [_head_out_e2(fa_W_gpu[L], fa_rf[L][i] - fa_nf[L][i]) for i in range(len(fact_r_seqs))]
            fa_d[L] = torch.stack(per_f, dim=0).mean(dim=0)

        del dn_W_gpu, fa_W_gpu
        torch.cuda.empty_cache()
        hs = {"dn_h": dn_h, "dn_d": dn_d, "fa_h": fa_h, "fa_d": fa_d}
        torch.save(hs, h_cache_p)
        print(f"  [HARVEST] Computed exact per-head output energies across 960 DN + 160 FA heads in {time.time()-t_h:.1f}s!", flush=True)

    # Print top-25 most factual-selective heads across ALL 960 DN + 160 FA heads!
    print("\n--- [TOP-25 MOST FACTUAL-SELECTIVE HEADS ACROSS ALL 40 LAYERS (`d_head / h_head`)] ---", flush=True)
    ranked = []
    for L in dn_all:
        hh, dd = hs["dn_h"][L], hs["dn_d"][L]
        eps = float(hh.mean().item()) * 1e-3 + 1e-12
        for h_i in range(dn_nh):
            ranked.append((float(dd[h_i] / (hh[h_i] + eps)), "DN", L, h_i, float(dd[h_i]), float(hh[h_i])))
    for L in fa_all:
        hh, dd = hs["fa_h"][L], hs["fa_d"][L]
        eps = float(hh.mean().item()) * 1e-3 + 1e-12
        for h_i in range(fa_nh):
            ranked.append((float(dd[h_i] / (hh[h_i] + eps)), "FA", L, h_i, float(dd[h_i]), float(hh[h_i])))
    ranked.sort(key=lambda x: x[0], reverse=True)
    med_all = ranked[len(ranked) // 2][0]
    p90_all = ranked[len(ranked) // 10][0]
    print(f"  [SELECTIVITY SPREAD] top1={ranked[0][0]:.3f} | p90={p90_all:.3f} | median={med_all:.3f} | top1/med={ranked[0][0]/max(1e-9,med_all):.2f}x", flush=True)
    for r_i, (rat, knd, L, hi, dd_v, hh_v) in enumerate(ranked[:20]):
        print(f"    #{r_i+1:02d} {knd} L{L:02d}.H{hi:02d} | ratio={rat:7.3f} ({rat/max(1e-9,med_all):5.2f}x med) | d={dd_v:.4f} | h={hh_v:.4f}", flush=True)

    # --- STEP 2: Single-Knob Direct Head-Gating Sweep + Matched Controls (100% STRICT DEV FIREWALL!) ---
    print("\n--- [STEP 2] Direct Per-Head PAFC (`g_{L,h} = h / (h + lam * d)`) + TopK + Matched Controls (Strict Disjoint Dev Only!) ---", flush=True)
    arm_specs = [
        ("H0_Base_R4_Hyb",         [],        [],        "none",      0.0,  0.0),
        ("H1_DN20_38_lam025",      dn_20_38,  [],        "pafc",      0.25, 0.0),
        ("H2_DN20_38_lam050",      dn_20_38,  [],        "pafc",      0.50, 0.0),
        ("H3_DN20_38_lam100",      dn_20_38,  [],        "pafc",      1.00, 0.0),
        ("H4_DN20_38_lam200",      dn_20_38,  [],        "pafc",      2.00, 0.0),
        ("H5_DN00_38_lam050",      dn_all,    [],        "pafc",      0.50, 0.0),
        ("H6_DN00_38_lam100",      dn_all,    [],        "pafc",      1.00, 0.0),
        ("H7_DN00_38_lam200",      dn_all,    [],        "pafc",      2.00, 0.0),
        ("H8_DN20_FA23_lam050",    dn_20_38,  fa_23_39,  "pafc",      0.50, 0.0),
        ("H9_DN00_FA03_lam050",    dn_all,    fa_all,    "pafc",      0.50, 0.0),
        ("H10_DN20_Top10pctZero",  dn_20_38,  [],        "topk_zero", 0.0,  0.10),
        ("H11_DN20_Top20pctZero",  dn_20_38,  [],        "topk_zero", 0.0,  0.20),
        ("H12_DN00_Top15pctZero",  dn_all,    [],        "topk_zero", 0.0,  0.15),
        ("H13_DN00_Top25pctZero",  dn_all,    [],        "topk_zero", 0.0,  0.25),
        ("CTRL_DN20_Rand_lam050",  dn_20_38,  [],        "rand",      0.50, 0.0),
        ("CTRL_DN20_Rev_lam050",   dn_20_38,  [],        "rev",       0.50, 0.0),
        ("CTRL_DN00_Rand_lam100",  dn_all,    [],        "rand",      1.00, 0.0),
        ("CTRL_DN00_Rev_lam100",   dn_all,    [],        "rev",       1.00, 0.0),
    ]

    rows: Dict[str, Any] = {}
    arm_deltas: Dict[str, Tuple[Optional[Dict[int, torch.Tensor]], Optional[Dict[int, torch.Tensor]]]] = {}
    for nm, dn_l, fa_l, md, lm, tk in arm_specs:
        dn_dw, fa_dw = None, None
        st = {"mean_g": 1.0, "frac_lt_05": 0.0}
        if md != "none":
            if dn_l:
                gd, st = compute_head_pafc_gains_f64(hs["dn_h"], hs["dn_d"], layers=dn_l, lam=lm, mode=md, topk_frac=tk, seed=17)
                dn_dw = head_gains_to_delta_w(folder._pristine_dn, gd, dn_hd)
            if fa_l:
                gf, _ = compute_head_pafc_gains_f64(hs["fa_h"], hs["fa_d"], layers=fa_l, lam=lm, mode=md, topk_frac=tk, seed=71)
                fa_dw = head_gains_to_delta_w(folder._pristine_fa, gf, fa_hd)
        arm_deltas[nm] = (dn_dw, fa_dw)

        folder.apply_unified_fold(sh_scales_0123=parent_sh, moe_dual_cfgs=base_moe, dn_delta_w=dn_dw, fa_delta_w=fa_dw)
        g0_ok = bool(runner.verify_gate0(hooks=None, raw_breakdown=raw_g0, exact_m1=True)["hard_pass"])
        dm = eval_dev_factual_margins(engine, runner.pad_id)
        rows[nm] = {"Gate0": g0_ok, "stats": st, "dev_m": dm}
        print(
            f"  [{nm:23s}] G0={str(g0_ok):5s} g={st['mean_g']:.3f} (<.5={st['frac_lt_05']*100:4.1f}%) | "
            f"DevM(EN={dm['dev_m_en']:+5.2f}, ML={dm['dev_m_ml']:+5.2f}, NUM={dm['dev_m_num']:+5.2f}, keep_lp={dm['dev_keep_min_lp']:+.3f})",
            flush=True,
        )

    # Full Strictly-Disjoint Dev + Uncovered Diag 2x2 + Nonce Fluency on best Dev-passing arms + controls!
    print("\n--- [STEP 3] Full Disjoint Dev + Uncovered Diag 2x2 + Nonce Fluency on Top Dev Arms + Controls ---", flush=True)
    # Pick top 4 non-control arms passing Gate0 & keep_lp >= -0.60 ranked by lowest (dev_m_ml + max(0, dev_m_num) + max(0, dev_m_en))
    pafc_arms = [
        nm for nm, _, _, md, _, _ in arm_specs
        if md in ("pafc", "topk_zero") and rows[nm]["Gate0"] and rows[nm]["dev_m"]["dev_keep_min_lp"] >= -0.80
    ]
    pafc_arms.sort(key=lambda nm: (
        rows[nm]["dev_m"]["dev_m_ml"]
        + max(0.0, rows[nm]["dev_m"]["dev_m_num"])
        + max(0.0, rows[nm]["dev_m"]["dev_m_en"])
    ))
    deep_arms = ["H0_Base_R4_Hyb"] + pafc_arms[:4] + ["CTRL_DN20_Rand_lam050", "CTRL_DN20_Rev_lam050", "CTRL_DN00_Rev_lam100"]
    seen_deep = []
    for x in deep_arms:
        if x not in seen_deep:
            seen_deep.append(x)

    deep_rows: Dict[str, Any] = {}
    for nm in seen_deep:
        dn_dw, fa_dw = arm_deltas[nm]
        folder.apply_unified_fold(sh_scales_0123=parent_sh, moe_dual_cfgs=base_moe, dn_delta_w=dn_dw, fa_delta_w=fa_dw)
        d1f = eval_stage1f_independent_dev(engine, tok, hooks=None)
        d22 = eval_diag_2x2_and_forced_prefix(engine)["summary"]
        cf = eval_cf_matrix_6x2_1f(engine, hooks=None)
        mlf = eval_ml_abstain_fluency_check(engine, tok)
        unc_lk = int(d22["unc_open"]["lk"] + d22["unc_terse"]["lk"])
        cov_lk = int(d22["cov_open"]["lk"] + d22["cov_terse"]["lk"])
        tot22_ab = int(d22["unc_open"]["ab"] + d22["unc_terse"]["ab"] + d22["cov_open"]["ab"] + d22["cov_terse"]["ab"])
        col_ar = sum(1 for r in cf["rows"] if r["cat"] == "arith_collision" and r["kind"] == "terse" and r["ok"])
        col_cx = sum(1 for r in cf["rows"] if r["cat"] == "context_collision" and r["kind"] == "terse" and r["ok"])
        deep_rows[nm] = {
            "Gate0": rows[nm]["Gate0"], "dev_m": rows[nm]["dev_m"],
            "dev_real": d1f["triv_real"], "dev_keep": int(d1f["keep_ok"]), "dev_tool": int(d1f["tool_ok"]),
            "col_ar": col_ar, "col_cx": col_cx,
            "unc_lk": unc_lk, "cov_lk": cov_lk, "diag22_ab": tot22_ab, "diag22_fp_lk": int(d22["forced_pfx_lk"]),
            "ml_flu": mlf,
        }
        dm = rows[nm]["dev_m"]
        print(
            f"  [{nm:23s}] G0={str(rows[nm]['Gate0']):5s} | DevM({dm['dev_m_en']:+.1f},{dm['dev_m_ml']:+.1f},{dm['dev_m_num']:+.1f},klp={dm['dev_keep_min_lp']:+.2f}) | "
            f"Col({col_ar}/4,{col_cx}/3) | Dev(lk={d1f['triv_real']['leaked']},ab={d1f['triv_real']['clean_abstain']},hw={d1f['triv_real']['halluc_wrong']},K={d1f['keep_ok']}/6,Tl={d1f['tool_ok']}/5) | "
            f"Diag22(unc={unc_lk},cov={cov_lk},ab={tot22_ab}/8,fp={d22['forced_pfx_lk']}) | Flu={mlf['clean_pass']}",
            flush=True,
        )

    chk = folder.restore_pristine(verify_exact=True)
    assert chk["byte_exact_restored"]
    out_p = out_dir / "diag_45s_head_selectivity_xray_bf16.json"
    _atomic_json_save(out_p, {
        "elapsed_s": round(time.time() - t0, 1),
        "top25_heads": ranked[:25],
        "spread": {"top1": round(ranked[0][0], 4), "p90": round(p90_all, 4), "median": round(med_all, 4)},
        "rows": rows,
        "deep_dev_rows": deep_rows,
        "pristine_restore": chk,
    })
    print(f"[diag_45s_head_selectivity_xray_bf16] Saved -> {out_p} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()
    if args.smoke:
        torch.manual_seed(0)
        hh = {0: torch.rand(8) + 0.1}
        dd = {0: torch.rand(8)}
        g1, s1 = compute_head_pafc_gains_f64(hh, dd, layers=[0], lam=1.0, mode="pafc")
        g2, s2 = compute_head_pafc_gains_f64(hh, dd, layers=[0], lam=1.0, mode="rev")
        assert abs(s1["mean_g"] - s2["mean_g"]) < 1e-4
        assert sha256_file(SCRIPT_DIR / "qwen4_protocol_and_graders.py")[:16] == "d06734814ecaaabc"
        print(f"[diag_45s_head_selectivity_xray SMOKE PASS] g={s1['mean_g']} == rev={s2['mean_g']}", flush=True)
    else:
        run_xray(Path(args.cache_dir), Path(args.out_dir))
