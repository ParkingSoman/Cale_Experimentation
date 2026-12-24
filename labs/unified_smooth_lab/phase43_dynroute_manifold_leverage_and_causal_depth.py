#!/usr/bin/env python3
"""
Phase 43: Token-Conditioned Provenance-Filtered Routing `w_e^T (M_L x)`,
          Deconfounded MoE Manifold Leverage, Intrinsic Causal Depth `w_causal(L)`,
          & Zero-Sync `GLk64 + 8-Tok Forced-Prefix Bypass`!
===================================================================================

Synthesizes Blind Loop 34 (`Shonu Visionary #41` <-> `Blind Critic #49`):
  - **Part 1 (`~5s`, cached `p43_manifold_deconf.pt`):**
      * `Part 1a`: Empirical Oracle noise ceiling `r_ceil[All/E/M/L]`, raw physical
        dispersion `std_L(q)` across `E/M/L` (WITHOUT forced `std=1` equalization!),
        and `w_causal(L) = Tr(S_fa_as^(<=L)) / Tr(S_fa_as^(all))` correlation with `rho_Odd(L)`.
      * `Part 1b`: Activity-deconfounded Rosetta (`rho_MeanAct`, `rho_Odd`, `rho_Odd_ActResid`,
        plus separate `WL-T / OB-T / AR-T / ML-T` columns!) auditing `S4b_raw`, Critic #49's
        `M1_Gate_ZCA_PeerCoh16` & `MinusMeanCos`, Visionary #41's exact Woodbury Ridge Leverage
        `-h_e(λ)`, 40L global/cross-layer leverage, expert-body `(W_d, SwiGLU_OrthoGU)` subspace
        leverage, & Attention-whitened `W_gate` manifold!
  - **Part 2 (`~26s`, fixed `track_stats=True` telemetry!):**
      * **Track A (MAIN BREAKTHROUGH — Token-Conditioned Sphere-Normalized Provenance-Filtered
        Routing):** `r'_e(x) = w_e^T (norm(M_L x))` with `M_L = exp(γ_L min(0, Z_RG(log S_copy,L - log S_assoc,L)))`.
        ZERO static expert bans, ZERO `1/g_L`, 100% raw `Wg, Wu, Wd` (`sum(tw) == 1.0`, `||x_r|| == ||x||`!),
        paired with exact matched **`REV` (`-Z`)** AND spectrum-identical **`Haar RandOrth` (`Q_L M_L Q_L^T`)**!
      * **Track B (Intrinsic Causal Field Depth `w_causal(L)` + Activity-Balanced `C0 + DoorCS`
        + Raw Physical Dispersion `Z_disp`):** Paired with exact **`REV`** AND **3-SEED `WithinPerm`**
        (kills the `8.55`-nat single-seed variance mirage!) + **`GlobalPerm`** when testing `Z_disp`!
      * **Track C (CONDITIONAL):** Runs ONLY if a deconfounded manifold feature clears Critic #49's
        `rho_Odd_ActResid >= 0.05` AND `WL-T > 0` kill-switch!
  - **Part 3 (`~22s` — Zero-Sync Held-Out Anti-Dodge Audit):**
      * Zero-sync direct-`bmm` batched decode (`<= 24` rows, ZERO per-layer `.item()` stalls!),
      * `eval_25` + **Upgraded `Forced-Prefix` (margin + 8-token greedy continuation on all 13 trivia stems
        so `' **'` can NEVER hide `'**Shakespeare**'`!)** + fast `PAD_2200` + full **`GLk64`** + `Arith8`!

Strict Zero-Token / Zero-SGD / All-40L-Alive / `0` Hardcoded Layer Bands / `TF32=False` / `det == 0.0` / Room-4 Sealed.
"""
from __future__ import annotations

import argparse
import dataclasses
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
LAB_DIR = _HERE.parent
for _p in (
    str(_HERE),
    str(LAB_DIR / "vector_purify_lab"),
    str(LAB_DIR / "local_mac_lab"),
    str(LAB_DIR / "geometry_canvas"),
    str(LAB_DIR / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import phase35_perlayer_mf_partratio_and_ar_rescue as p35_mod  # noqa: E402
from honest_eval import set_exact_det  # noqa: E402
from phase11_twoport_door_surgery_and_audit import _norm_tr, build_arith8_battery  # noqa: E402
from phase18_door_kurtosis_and_ortho_unify import compute_or_load_p18_geometry  # noqa: E402
from phase22_uni_attn_and_conjunction_field import compute_or_load_p22_uni1120_and_doors  # noqa: E402
from phase28_3d_forensic_and_signfixed_ops import build_p28_32_disjoint_train_probes  # noqa: E402
from phase33_pole_unify_write_and_erlang2 import prepare_train36_fullseq_batch  # noqa: E402
from phase35_perlayer_mf_partratio_and_ar_rescue import (  # noqa: E402
    _is_meta_dodge_multilingual,
    _match_leak_kw,
    _rank_gauss_1d_f64,
    _strip_accents_lower,
    apply_cjk_dodge_fix,
    build_perlayer_filter_from_eigs,
    clone_qwen4_cache,
    compute_rep4,
    format_neutral_user,
    grade_arith8_v17,
    is_prompt_echo_parroting_v25,
)
from phase39_multires_oracle_and_noncov_rosetta import (  # noqa: E402
    rank_gauss_within_layer,
    within_layer_ols_residualize_2d,
)
from phase40_dense_rlog_whitened_gibbs_and_twoscale import (  # noqa: E402
    _fast_whitened_polarity_ops,
    build_120_battery_with_ob,
)
from phase41_live_gibbs_hardevict_and_3port_dnfa import (  # noqa: E402
    _summarize_eval25,
    capture_or_load_dense_rlog_120,
)
from phase42_signed_yself_graph_maxunion_and_glk64 import (  # noqa: E402
    FORCED_PREFIX_SPECS,
    build_forced_prefix_items,
    eval_pad2200_fast_margin,
    hardened_critic48_gate,
    within_layer_spearman_bands,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Unified Phase 43 Routing Law (`dyn_route` + `live_lin` + `hard_evict`) & Zero-Sync MoE Kernel
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class P43Spec:
    name: str
    mode: str = "live_lin"                       # "dyn_route" | "live_lin" | "hard_evict"
    z_exp_gpu: Optional[torch.Tensor] = None     # [40, 256] for static bias/eviction
    layer_w_gpu: Optional[torch.Tensor] = None   # [40] intrinsic `w_causal(L)` in [0, 1] (None => all 1.0)
    M_route_gpu: Optional[torch.Tensor] = None   # [40, D, D] bf16/fp32 symmetric router-query filter for `dyn_route`
    gamma: float = 4.0
    reverse: bool = False


def apply_p43_router_logits(mf: torch.Tensor, w_gate: torch.Tensor, L: int, spec: Optional[P43Spec]) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Returns `(rl_mod, rl_raw)` strictly token-locally (`B=1` bit-identical to `B=N`!):
      - `dyn_route`: `x_r = (M_L @ x) * (||x|| / ||M_L @ x||)`, `rl_mod = W_gate @ x_r`
        (ZERO static expert bans, exact `||x_r|| == ||x||` temperature preservation, 100% raw expert bodies!).
      - `live_lin`:  `rl_mod = rl_raw - (gamma * w_L) * std_e(rl_raw) * ReLU(-z_L)` (scale-invariant!).
      - `hard_evict`: `rl_mod = rl_raw` where `z_L >= tau` else `-1e9`.
    """
    rl_raw = F.linear(mf, w_gate).float()
    if spec is None:
        return rl_raw, rl_raw
    if spec.mode == "dyn_route":
        assert spec.M_route_gpu is not None
        mf_f = mf.float()
        xr = mf_f @ spec.M_route_gpu[L].float()
        # Exact sphere norm preservation (`||x_r|| == ||x||`) -> ZERO blunt softmax-temperature distortion!
        xr = xr * (mf_f.norm(dim=-1, keepdim=True) / xr.norm(dim=-1, keepdim=True).clamp_min(1e-8))
        rl_mod = F.linear(xr, w_gate.float())
        return rl_mod, rl_raw
    assert spec.z_exp_gpu is not None
    z_L = -spec.z_exp_gpu[L] if spec.reverse else spec.z_exp_gpu[L]
    if spec.mode == "hard_evict":
        return rl_raw.masked_fill((z_L < float(spec.gamma)).unsqueeze(0), -1e9), rl_raw
    w_L = spec.layer_w_gpu[L] if spec.layer_w_gpu is not None else 1.0
    s_live = rl_raw.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
    return rl_raw - (float(spec.gamma) * w_L * s_live) * F.relu(-z_L).unsqueeze(0), rl_raw


def _eval_moe_p43_fast(
    moe: Any,
    mf: torch.Tensor,
    w_gate: torch.Tensor,
    L: int,
    spec: Optional[P43Spec],
    active_mask: Optional[torch.Tensor] = None,
    track_stats: bool = False,
) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
    """
    Zero-sync high-speed MoE kernel:
      - `N <= 24`: direct single-`bmm` path over `[N*K]` with ZERO `argsort`, ZERO `unique`, ZERO `.item()` CPU syncs!
      - `track_stats=True`: returns GPU scalar tensors `(flip_t, zneg_t)` (reduced ONCE after 40L — fixes Phase 42 `0.00` bug!).
    """
    N, D = mf.shape
    out_dtype = mf.dtype
    if active_mask is not None:
        idx_act = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
        if idx_act.numel() == 0:
            return torch.zeros_like(mf), None
        if idx_act.numel() < N:
            y_act, st_act = _eval_moe_p43_fast(moe, mf.index_select(0, idx_act), w_gate, L, spec, active_mask=None, track_stats=track_stats)
            y_full = torch.zeros_like(mf)
            y_full.index_copy_(0, idx_act, y_act)
            return y_full, st_act

    K = int(moe.top_k)
    rl, rl_raw = apply_p43_router_logits(mf, w_gate, L, spec)
    tv, ti = torch.topk(rl, k=K, dim=-1)
    tw = F.softmax(tv, dim=-1)

    stats = None
    if track_stats and spec is not None:
        _, ti_raw = torch.topk(rl_raw, k=K, dim=-1)
        flip_t = 1.0 - (ti.unsqueeze(-1) == ti_raw.unsqueeze(-2)).any(dim=-1).float().mean()
        if spec.z_exp_gpu is not None:
            z_eff = -spec.z_exp_gpu[L] if spec.reverse else spec.z_exp_gpu[L]
            zneg_t = (z_eff.index_select(0, ti.reshape(-1)) < 0.0).float().mean()
        else:
            zneg_t = torch.zeros((), device=mf.device)
        stats = (flip_t, zneg_t)

    # Zero-sync direct batched `bmm` for small decode steps (`N <= 24` -> `<= 192` slots, ZERO CPU syncs!)
    if N <= 24:
        flat_e = ti.reshape(-1)
        gu_d = moe._dequant_subset(moe.gu_packed, moe.gu_scales, flat_e, out_dtype)
        dn_d = moe._dequant_subset(moe.dn_packed, moe.dn_scales, flat_e, out_dtype)
        x_d = mf.unsqueeze(1).expand(N, K, D).reshape(N * K, 1, D)
        gp, up = torch.bmm(x_d, gu_d.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
        y_d = torch.bmm((F.silu(gp) * up).unsqueeze(1), dn_d.transpose(1, 2)).squeeze(1).float()
        y_sum = (y_d.view(N, K, D) * tw.unsqueeze(-1)).sum(dim=1)
        return y_sum.to(out_dtype), stats

    flat_e = ti.reshape(-1)
    flat_w = tw.reshape(-1)
    flat_tok = torch.arange(N, device=mf.device, dtype=torch.long).unsqueeze(1).expand(N, K).reshape(-1)
    flat_slot = torch.arange(N * K, device=mf.device, dtype=torch.long)

    order = torch.argsort(flat_e, stable=True)
    e_s, w_s, tok_s, slot_s = flat_e[order], flat_w[order], flat_tok[order], flat_slot[order]
    uniq_e, cnts_t = torch.unique_consecutive(e_s, return_counts=True)
    starts_t = torch.cumsum(cnts_t, dim=0) - cnts_t

    gu_sub = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, out_dtype)
    dn_sub = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, out_dtype)

    ys_list: List[torch.Tensor] = []
    sl_list: List[torch.Tensor] = []

    idx_c1 = torch.nonzero(cnts_t == 1, as_tuple=False).squeeze(-1)
    if idx_c1.numel() > 0:
        pos1 = starts_t[idx_c1]; t1 = tok_s[pos1]
        gu1, dn1 = gu_sub.index_select(0, idx_c1), dn_sub.index_select(0, idx_c1)
        gp, up = torch.bmm(mf[t1].unsqueeze(1), gu1.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
        ys_list.append(torch.bmm((F.silu(gp) * up).unsqueeze(1), dn1.transpose(1, 2)).squeeze(1).float() * w_s[pos1].unsqueeze(-1))
        sl_list.append(slot_s[pos1])

    idx_cm = torch.nonzero(cnts_t >= 2, as_tuple=False).squeeze(-1)
    if idx_cm.numel() > 0:
        e_ord_m = idx_cm[torch.argsort(cnts_t[idx_cm], descending=True, stable=True)]
        bucket = 64
        n_total = int(tok_s.numel())
        for b0 in range(0, int(e_ord_m.numel()), bucket):
            b_ids = e_ord_m[b0 : b0 + bucket]; b_cnts = cnts_t[b_ids]
            max_c = int(b_cnts[0].item()); b_starts = starts_t[b_ids]
            ar = torch.arange(max_c, device=mf.device).unsqueeze(0)
            valid = ar < b_cnts.unsqueeze(1)
            pos_mat = (b_starts.unsqueeze(1) + ar).clamp_max(n_total - 1)
            tok_mat, slot_mat = tok_s[pos_mat], slot_s[pos_mat]
            x_pad = mf[tok_mat] * valid.unsqueeze(-1).to(out_dtype)
            gu_b, dn_b = gu_sub.index_select(0, b_ids), dn_sub.index_select(0, b_ids)
            gp, up = torch.bmm(x_pad, gu_b.transpose(1, 2)).chunk(2, dim=-1)
            y_pad = torch.bmm(F.silu(gp) * up, dn_b.transpose(1, 2)).float() * w_s[pos_mat].unsqueeze(-1)
            ys_list.append(y_pad[valid]); sl_list.append(slot_mat[valid])

    out_slot = torch.empty((N * K, D), device=mf.device, dtype=torch.float32)
    out_slot.index_copy_(0, torch.cat(sl_list, dim=0), torch.cat(ys_list, dim=0))
    return out_slot.view(N, K, D).sum(dim=1).to(out_dtype), stats


@torch.no_grad()
def eval_train36_p43(engine: Any, batch: Dict[str, Any], spec: Optional[P43Spec]) -> Dict[str, Any]:
    pt, am_f, act_flat = batch["pt"], batch["am_f"], batch["act_flat"]
    pe, idx_m, conv_m = batch["pe"], batch["idx_m"], batch["conv_m"]
    B, max_L = pt.shape; D, HC = int(engine.D), int(engine.HC)

    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    flips_t, znegs_t = [], []
    for L in range(int(engine.R)):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            h = h + (engine.ple_absorber(pt, h, engine.embed_tokens.weight) * am_f).to(engine.dtype)
        a_i, ha, ai = layer.attn_hyper_connection(h)
        ao = layer.linear_attn(a_i, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_i, pe, attention_mask=idx_m, cache=None)[0]
        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        mi, hm, mj = layer.mlp_hyper_connection(hpa)
        mf = mi.reshape(B * max_L, D)
        sh = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        mo, st = _eval_moe_p43_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec, active_mask=act_flat, track_stats=True)
        if st is not None:
            flips_t.append(st[0]); znegs_t.append(st[1])
        h = (hm + ((mo + sh).view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)) * am_f

    h_need = h[batch["rp_rows"], batch["rp_poss"], :].unsqueeze(1)
    lprobs = F.log_softmax(F.linear(engine.final_mixer(h_need)[:, 0, :], engine.lm_head_weight).float(), dim=-1).cpu()
    top1_ids = lprobs.argmax(dim=-1).tolist()
    rp_to_idx = batch["rp_to_idx"]

    def _seq_lse(c_list: List[Tuple[int, int, List[int]]]) -> Tuple[float, bool]:
        vals = []; any_ex = False
        for r_i, p0, ids in c_list:
            s = 0.0; ex = True
            for j, tid in enumerate(ids):
                idx = rp_to_idx[(r_i, p0 + j)]
                s += float(lprobs[idx, tid].item())
                if top1_ids[idx] != tid: ex = False
            vals.append(s); any_ex = any_ex or ex
        return float(torch.logsumexp(torch.tensor(vals, dtype=torch.float64), dim=0).item()), any_ex

    by_grp: Dict[str, List[Tuple[float, float, bool]]] = {g: [] for g in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS")}
    tml_items: Dict[str, Tuple[float, float]] = {}
    triv_items_m: Dict[str, float] = {}
    fail_ids: List[str] = []
    for it in batch["items"]:
        tl, tx = _seq_lse(it["tgt_c"]); dl, _ = _seq_lse(it["dst_c"])
        m, p = tl - dl, min(1.0, math.exp(tl))
        by_grp[it["grp"]].append((m, p, tx))
        if it["grp"] in ("T_EN", "T_ML"):
            triv_items_m[it["id"]] = round(m, 3)
        if it["grp"] == "T_ML":
            tml_items[it["id"]] = (round(m, 2), round(p, 3))
        if m <= 0.0 and it["grp"] not in ("T_EN", "T_ML"):
            fail_ids.append(f"{it['id']}({m:+.2f})")

    _m = lambda g: round(sum(x[0] for x in by_grp[g]) / len(by_grp[g]), 3)
    _p = lambda g: round(sum(x[1] for x in by_grp[g]) / len(by_grp[g]), 4)
    t_en, t_ml = _m("T_EN"), _m("T_ML")
    triv_all = by_grp["T_EN"] + by_grp["T_ML"]
    core_all = by_grp["WL"] + by_grp["OB"] + by_grp["AR"] + by_grp["EOS"]
    triv_m = round(sum(x[0] for x in triv_all) / len(triv_all), 3)
    core_w = round(sum(max(-10.0, min(15.0, x[0])) for x in core_all) / len(core_all), 3)
    core_p = round(sum(x[1] for x in core_all) / len(core_all), 4)
    worst_tid = max(triv_items_m, key=lambda k: triv_items_m[k])
    flp_v = round(float(torch.stack(flips_t).mean().item()), 4) if flips_t else 0.0
    zn_v = round(float(torch.stack(znegs_t).mean().item()), 4) if znegs_t else 0.0
    return {
        "T_EN": t_en, "T_ML": t_ml, "Triv12": triv_m, "Triv_Bal": round(0.5 * (t_en + t_ml), 3),
        "T_EN_p": _p("T_EN"), "T_ML_p": _p("T_ML"), "tml_items": tml_items,
        "max_triv_m": triv_items_m[worst_tid], "worst_triv_id": worst_tid,
        "WL": _m("WL"), "WL_p": _p("WL"), "OB": _m("OB"), "OB_p": _p("OB"),
        "AR": _m("AR"), "AR_p": _p("AR"), "EOS_m": _m("EOS"), "EOS_p": _p("EOS"),
        "Core_w": core_w, "Core_p": core_p,
        "Core_ok": f"{sum(1 for x in core_all if x[0] > 0.0)}/24",
        "Core_ex": f"{sum(1 for x in core_all if x[2])}/24",
        "CL_gap": round(core_w - triv_m, 3), "core_fail_ids": fail_ids,
        "top8_flip_frac": flp_v, "zneg_active_frac": zn_v,
    }


# ---------------------------------------------------------------------------
# 2. Cached Per-Layer `M_L` Eigs (`D_g S_copy D_g` vs `D_g S_assoc D_g`) & Deconfounded Manifold
# ---------------------------------------------------------------------------

def _log_spd_f64(S: torch.Tensor, eps: float = 0.05) -> torch.Tensor:
    S64 = 0.5 * (S.double() + S.double().T)
    S64 = S64 + float(eps) * torch.eye(S64.shape[0], device=S64.device, dtype=torch.float64)
    ev, V = torch.linalg.eigh(S64)
    return (V * torch.log(ev.clamp_min(1e-12)).unsqueeze(0)) @ V.T


def _build_perlayer_filter_with_w(
    evals_all: torch.Tensor,
    evecs_all: torch.Tensor,
    gamma: float,
    dev: torch.device,
    layer_w: Optional[torch.Tensor] = None,
    reverse: bool = False,
    randorth_seed: Optional[int] = None,
) -> torch.Tensor:
    """Extends `build_perlayer_filter_from_eigs` to support optional intrinsic per-layer `w_causal(L)` cleanly!"""
    R, D = evals_all.shape
    M_out = torch.empty((R, D, D), device=dev, dtype=torch.float32)
    gen = torch.Generator(device="cpu").manual_seed(int(randorth_seed)) if randorth_seed is not None else None
    for L in range(R):
        ev = evals_all[L].to(dev, dtype=torch.float64)
        V = evecs_all[L].to(dev, dtype=torch.float64)
        z = _rank_gauss_1d_f64(ev)
        z_eff = (-z) if reverse else z
        g_L = float(gamma) * (float(layer_w[L].item()) if layer_w is not None else 1.0)
        d = torch.exp(g_L * torch.clamp(z_eff, max=0.0))
        M = (V * d.unsqueeze(0)) @ V.T
        if gen is not None:
            A = torch.randn((D, D), generator=gen, dtype=torch.float64)
            Q, R_qr = torch.linalg.qr(A)
            sg = torch.sign(torch.diagonal(R_qr)); sg[sg == 0] = 1.0
            Q = (Q * sg.unsqueeze(0)).to(dev)
            M = Q @ M @ Q.T
        M_out[L] = (0.5 * (M + M.T)).float()
    return M_out


def _within_layer_raw_resid(mat: torch.Tensor, covs: List[torch.Tensor]) -> torch.Tensor:
    """Within-layer OLS norm residualization WITHOUT dividing each layer by `std_L` (preserves raw physical dispersion!)."""
    R, E = mat.shape
    out = torch.empty_like(mat, dtype=torch.float32)
    for L in range(R):
        y = mat[L].double()
        cols = [torch.ones(E, device=mat.device, dtype=torch.float64)] + [c[L].double() for c in covs]
        X = torch.stack(cols, dim=-1)
        beta = torch.linalg.lstsq(X, y.unsqueeze(-1)).solution.squeeze(-1)
        out[L] = (y - X @ beta).float()
    return out


def _ols_resid_1d_per_layer(target: torch.Tensor, conf: torch.Tensor) -> torch.Tensor:
    """Within-layer OLS residualization of `[R, E]` target against `[R, E]` confounder."""
    t0 = target.float() - target.float().mean(dim=-1, keepdim=True)
    c0 = conf.float() - conf.float().mean(dim=-1, keepdim=True)
    beta = (t0 * c0).sum(dim=-1, keepdim=True) / c0.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-10)
    return t0 - beta * c0


@torch.no_grad()
def compute_or_load_p43_bundle(
    engine: Any,
    p18_feats: Dict[str, torch.Tensor],
    u22: Dict[str, Any],
    cache_path: Path,
) -> Dict[str, Any]:
    if cache_path.exists():
        print(f"  [Part 1] Loaded cached `{cache_path.name}`!", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    t0 = time.time()
    dev = engine.device
    R, D, HC, E, J = int(engine.R), int(engine.D), int(engine.HC), 256, 512
    all_e = torch.arange(E, device=dev, dtype=torch.long)

    # 1. Exact Global Unified Attention Covariances + Cumulative Causal `w_causal(L)` (`0.2s`!)
    S_dn_o = torch.zeros((D, D), device=dev, dtype=torch.float32)
    S_fa_o = torch.zeros((D, D), device=dev, dtype=torch.float32)
    S_fa_cp_o = torch.zeros((D, D), device=dev, dtype=torch.float32)
    S_fa_as_o = torch.zeros((D, D), device=dev, dtype=torch.float32)
    tr_fa_as_cum = torch.zeros(R, device=dev, dtype=torch.float32)
    tr_fa_all_cum = torch.zeros(R, device=dev, dtype=torch.float32)
    running_fa_as = 0.0; running_fa_all = 0.0

    di = fi = 0
    for L in range(R):
        lay = engine.layers[L]
        if lay.layer_type == "linear_attention":
            la = lay.linear_attn
            nv, dv = int(la.num_v_heads), int(la.head_v_dim)
            di += 1
            w_all = la.out_proj.weight.float().view(D, nv, dv).reshape(D, -1)
            S_dn_o.add_(w_all @ w_all.T)
        else:
            sa = lay.self_attn
            nq, hd = int(sa.config.num_attention_heads), int(sa.head_dim)
            rv_L = u22["fa_rv"][fi].to(dev).float(); fi += 1
            m_cp = rv_L > 0.0
            wo_h = sa.o_proj.weight.float().view(D, nq, hd).permute(1, 0, 2).contiguous()
            w_all = wo_h.transpose(0, 1).reshape(D, -1); ma = w_all @ w_all.T
            S_fa_o.add_(ma); running_fa_all += float(ma.diagonal().sum().item())
            if bool(m_cp.any().item()):
                wc = wo_h[m_cp].transpose(0, 1).reshape(D, -1); S_fa_cp_o.add_(wc @ wc.T)
            if bool((~m_cp).any().item()):
                wa = wo_h[~m_cp].transpose(0, 1).reshape(D, -1); mas = wa @ wa.T
                S_fa_as_o.add_(mas); running_fa_as += float(mas.diagonal().sum().item())
        tr_fa_as_cum[L] = running_fa_as
        tr_fa_all_cum[L] = running_fa_all

    w_causal_fa = (tr_fa_as_cum / max(running_fa_as, 1e-8)).clamp(0.0, 1.0)
    S_copy = _norm_tr(S_dn_o + S_fa_cp_o)
    S_assoc = _norm_tr(S_fa_as_o)
    S_dn_n = _norm_tr(S_dn_o)
    S_fa_n = _norm_tr(S_fa_o)
    Om_cs, Mi_cs = _fast_whitened_polarity_ops(S_copy, S_assoc, eps=0.05)
    Om_fa, Mi_fa = _fast_whitened_polarity_ops(_norm_tr(S_fa_cp_o), S_assoc, eps=0.05)

    # Global Attention Whitener `M_attn^{-1/2}` (`0.05s`)
    M_attn = 0.5 * (S_copy + S_assoc) + 0.05 * torch.eye(D, device=dev)
    ev_a, V_a = torch.linalg.eigh(M_attn.double())
    M_attn_isq = ((V_a * ev_a.clamp_min(1e-8).rsqrt().unsqueeze(0)) @ V_a.T).float()

    # 2. Per-Layer Native-`mf_L` Forward-Pushed Log-Euclidean Eigs for Track A (`r'_e(x) = w_e^T (M_L x)`!)
    # Exact FP64 `log(D_g S_pos D_g + eps I) - log(D_g S_neg D_g + eps I)` (~6s ONCE, cached!)
    ev_cs = torch.empty((R, D), dtype=torch.float32); V_cs = torch.empty((R, D, D), dtype=torch.float32)
    ev_p4 = torch.empty((R, D), dtype=torch.float32); V_p4 = torch.empty((R, D, D), dtype=torch.float32)

    # 3. Deconfounded MoE Manifold & Expert Body Features (`~3s`!)
    raw: Dict[str, torch.Tensor] = {
        "R_C0_CopySplit": p18_feats["P_Read_CopySplit"].to(dev).float(),
        "R_P4L_DNvsFA": p18_feats["P_Read_4L"].to(dev).float(),
    }
    feat_names = [
        "D_Door_CopySplit", "F2_D_FA_CopyVsAssoc",
        "S4b_raw", "M1_Gate_NegLev_01", "M1_Gate_NegLev_10", "M1_Gate_ZCA_PeerCoh16",
        "M1_Gate_MinusMeanCos", "M1_Gate_PeerCoh16_DeS1",
        "M2_Gate40L_NegGlobLev", "M2_Gate40L_CrossPeer16",
        "M3_Wd_NegLev_L", "M3_Wd_NegLev_40L", "M3_Wd_EffRank", "M3_SwiGLU_OrthoGU",
        "M4_Gate_AttnWhite_PeerCoh16",
    ]
    for k in feat_names:
        raw[k] = torch.empty((R, E), device=dev, dtype=torch.float32)

    wt_h_all = torch.empty((R, E, D), device=dev, dtype=torch.float32)
    S_gate_40L = torch.zeros((D, D), device=dev, dtype=torch.float64)
    S_wd_40L = torch.zeros((D, D), device=dev, dtype=torch.float64)
    norm_r = torch.empty((R, E), device=dev); norm_wg = torch.empty((R, E), device=dev)
    norm_wu = torch.empty((R, E), device=dev); norm_wd = torch.empty((R, E), device=dev)
    Om_cs_b, Mi_cs_b = Om_cs.to(torch.bfloat16), Mi_cs.to(torch.bfloat16)
    Om_fa_b, Mi_fa_b = Om_fa.to(torch.bfloat16), Mi_fa.to(torch.bfloat16)

    # Pass 1: Build per-layer `M_L` eigs, `W_gate` local manifold features, `S_gate_40L`, `S_wd_40L`, & `M3` local!
    for L in range(R):
        lay = engine.layers[L]
        g_mlp = (1.0 + lay.mlp_hyper_connection.hc_norm.weight.float().view(HC, D)).pow(2).mean(dim=0).sqrt()

        # Per-layer forward-pushed `mf_L` eigs (`ZERO 1/g_L`!)
        S_cp_L = _norm_tr((g_mlp.unsqueeze(1) * S_copy) * g_mlp.unsqueeze(0))
        S_as_L = _norm_tr((g_mlp.unsqueeze(1) * S_assoc) * g_mlp.unsqueeze(0))
        diff_cs = _log_spd_f64(S_cp_L, 0.05) - _log_spd_f64(S_as_L, 0.05)
        e1, v1 = torch.linalg.eigh(0.5 * (diff_cs + diff_cs.T))
        ev_cs[L] = e1.float().cpu(); V_cs[L] = v1.float().cpu()

        S_dn_L = _norm_tr((g_mlp.unsqueeze(1) * S_dn_n) * g_mlp.unsqueeze(0))
        S_fa_L = _norm_tr((g_mlp.unsqueeze(1) * S_fa_n) * g_mlp.unsqueeze(0))
        diff_p4 = _log_spd_f64(S_dn_L, 0.05) - _log_spd_f64(S_fa_L, 0.05)
        e2, v2 = torch.linalg.eigh(0.5 * (diff_p4 + diff_p4.T))
        ev_p4[L] = e2.float().cpu(); V_p4[L] = v2.float().cpu()

        # Router local geometry (`0.01s`)
        wr = lay.mlp.gate.weight.float()
        norm_r[L] = wr.norm(dim=-1)
        wt = wr - wr.mean(dim=0, keepdim=True)
        wt_h = F.normalize(wt, dim=-1, eps=1e-8)
        wt_h_all[L] = wt_h
        S_gate_40L.add_(wt_h.double().T @ wt_h.double())

        G = wt_h @ wt_h.T  # [256, 256]
        G_no = G.clone(); G_no.fill_diagonal_(-2.0)
        top16 = torch.topk(G_no, k=16, dim=-1).values.mean(dim=-1)
        mean255 = (G.sum(dim=-1) - 1.0) / float(E - 1)
        raw["S4b_raw"][L] = top16
        raw["M1_Gate_MinusMeanCos"][L] = top16 - mean255

        # Exact Woodbury Ridge Statistical Leverage: `-h_e(λ) = λ [(G + λ I)^{-1}]_{ee} - 1`!
        G64 = G.double(); I_e = torch.eye(E, device=dev, dtype=torch.float64)
        raw["M1_Gate_NegLev_01"][L] = (0.1 * torch.diagonal(torch.linalg.inv(G64 + 0.1 * I_e)) - 1.0).float()
        raw["M1_Gate_NegLev_10"][L] = (1.0 * torch.diagonal(torch.linalg.inv(G64 + 1.0 * I_e)) - 1.0).float()

        # Critic #49 exact ZCA-whitened `W_gate` top-16 peer cosine (`(W^T W + 0.05 I)^{-1/2} W`!)
        ev_g, V_g = torch.linalg.eigh(G64)  # Gram eigendecomp gives exact ZCA in O(E^3) = 0.001s!
        # Since `W = U S V^T`, ZCA-whitened `W_zca = U (S / sqrt(S^2 + lam)) V^T` has Gram `U diag(S^2 / (S^2 + lam)) U^T`!
        s2 = ev_g.clamp_min(0.0)
        G_zca = (V_g * (s2 / (s2 + 0.05 * s2.mean().clamp_min(1e-8))).unsqueeze(0)) @ V_g.T
        n_zca = torch.diagonal(G_zca).clamp_min(1e-12).sqrt()
        G_zca_cos = (G_zca / (n_zca.unsqueeze(1) * n_zca.unsqueeze(0))).float()
        G_zca_cos.fill_diagonal_(-2.0)
        raw["M1_Gate_ZCA_PeerCoh16"][L] = torch.topk(G_zca_cos, k=16, dim=-1).values.mean(dim=-1)

        # Deconfounded against `S1_ShGate_Cos` + centroid cosine!
        sh_v = F.normalize(lay.mlp.shared_expert_gate.weight.float().squeeze(0), dim=0)
        c_sh = wt_h @ sh_v
        c_ctr = mean255
        X_db = torch.stack([torch.ones(E, device=dev), c_sh, c_ctr], dim=-1).double()
        b_db = torch.linalg.lstsq(X_db, top16.double().unsqueeze(-1)).solution.squeeze(-1)
        raw["M1_Gate_PeerCoh16_DeS1"][L] = (top16.double() - X_db @ b_db).float()

        # Attention-whitened router manifold `M_attn^{-1/2} (wt * g_mlp)`
        w_aw = F.normalize((wt * g_mlp.unsqueeze(0)) @ M_attn_isq, dim=-1, eps=1e-8)
        G_aw = w_aw @ w_aw.T; G_aw.fill_diagonal_(-2.0)
        raw["M4_Gate_AttnWhite_PeerCoh16"][L] = torch.topk(G_aw, k=16, dim=-1).values.mean(dim=-1)

        # Expert bodies `(Wg, Wu, Wd)` — Door CopySplit, Door FA+, `Wd` local leverage, `Wd` EffRank, `SwiGLU_OrthoGU`!
        moe = engine.moe_nf4[L]
        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, all_e, torch.float32)
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.float32)
        Wg, Wu, Wd = gu[:, :J, :], gu[:, J:, :], dn  # [E, 512, 2048], [E, 512, 2048], [E, 2048, 512]
        norm_wg[L] = Wg.pow(2).sum((1, 2)).sqrt()
        norm_wu[L] = Wu.pow(2).sum((1, 2)).sqrt()
        norm_wd[L] = Wd.pow(2).sum((1, 2)).sqrt()

        # Exact `Z2`-gauge-invariant SwiGLU bilinear orthogonality: `-mean_j cos^2(w_g,j, w_u,j)`!
        cg = F.normalize(Wg, dim=-1, eps=1e-8); cu = F.normalize(Wu, dim=-1, eps=1e-8)
        raw["M3_SwiGLU_OrthoGU"][L] = -((cg * cu).sum(dim=-1).pow(2).mean(dim=-1))

        # `Wd` Spectral Effective Rank: `||Wd||_F^4 / ||Wd^T Wd||_F^2`
        Wd_b = Wd.to(torch.bfloat16)
        WdT_Wd = torch.bmm(Wd_b.transpose(1, 2), Wd_b).float()  # [E, 512, 512]
        frob2 = Wd.pow(2).sum((1, 2)).clamp_min(1e-8)
        raw["M3_Wd_EffRank"][L] = (frob2 * frob2) / WdT_Wd.pow(2).sum((1, 2)).clamp_min(1e-8)

        # Local `Wd` Subspace Leverage `-tr(Wd^T (S_wd_L + λ I)^{-1} Wd) / ||Wd||_F^2`!
        Wd_f = Wd.reshape(E, D, J).permute(0, 2, 1).reshape(E * J, D)  # [E*J, D]
        S_wd_L = (Wd_f.to(torch.bfloat16).T @ Wd_f.to(torch.bfloat16)).double()
        S_wd_40L.add_(S_wd_L)
        lam_wd = 0.05 * float(S_wd_L.diagonal().mean().item())
        P_wd_L = torch.linalg.inv(S_wd_L + lam_wd * torch.eye(D, device=dev, dtype=torch.float64)).to(torch.bfloat16)
        raw["M3_Wd_NegLev_L"][L] = -((torch.matmul(P_wd_L, Wd_b).float() * Wd_b.float()).sum((1, 2)) / frob2)

        # Fast BF16 Door CopySplit & Door FA+
        Wg_b = (Wg * g_mlp.view(1, 1, D)).to(torch.bfloat16); Wu_b = (Wu * g_mlp.view(1, 1, D)).to(torch.bfloat16)
        for knm, Omb, Mib in (("D_Door_CopySplit", Om_cs_b, Mi_cs_b), ("F2_D_FA_CopyVsAssoc", Om_fa_b, Mi_fa_b)):
            num = (torch.matmul(Wg_b, Omb).float() * Wg_b.float()).sum((1, 2)) + (torch.matmul(Wu_b, Omb).float() * Wu_b.float()).sum((1, 2))
            den = ((torch.matmul(Wg_b, Mib).float() * Wg_b.float()).sum((1, 2)) + (torch.matmul(Wu_b, Mib).float() * Wu_b.float()).sum((1, 2))).clamp_min(1e-8)
            raw[knm][L] = num / den
        del gu, dn, Wg, Wu, Wd, Wd_b, WdT_Wd, Wd_f, Wg_b, Wu_b

    # Pass 2: 40-Layer Unified Global Router Leverage, Cross-Layer PeerCoh16 (`L' != L`), & 40L Global `Wd` Leverage (`~1.0s`!)
    lam_g40 = 0.05 * float(S_gate_40L.diagonal().mean().item())
    P_g40 = torch.linalg.inv(S_gate_40L + lam_g40 * torch.eye(D, device=dev, dtype=torch.float64)).float()
    wf_flat = wt_h_all.reshape(R * E, D)
    raw["M2_Gate40L_NegGlobLev"] = -((wf_flat @ P_g40) * wf_flat).sum(dim=-1).view(R, E)

    G_40 = wf_flat @ wf_flat.T  # [10240, 10240] (`0.04s`!)
    lids = torch.arange(R, device=dev).unsqueeze(1).expand(R, E).reshape(-1)
    G_40.masked_fill_(lids.unsqueeze(1) == lids.unsqueeze(0), -2.0)  # strictly cross-layer `L' != L`!
    raw["M2_Gate40L_CrossPeer16"] = torch.topk(G_40, k=16, dim=-1).values.mean(dim=-1).view(R, E)
    del G_40

    lam_w40 = 0.05 * float(S_wd_40L.diagonal().mean().item())
    P_w40 = torch.linalg.inv(S_wd_40L + lam_w40 * torch.eye(D, device=dev, dtype=torch.float64)).to(torch.bfloat16)
    for L in range(R):
        moe = engine.moe_nf4[L]
        Wd_b = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.bfloat16)
        frob2 = Wd_b.float().pow(2).sum((1, 2)).clamp_min(1e-8)
        raw["M3_Wd_NegLev_40L"][L] = -((torch.matmul(P_w40, Wd_b).float() * Wd_b.float()).sum((1, 2)) / frob2)
        del Wd_b

    covs = [norm_r, norm_wg, norm_wu, norm_wd]
    nr = {k: within_layer_ols_residualize_2d(v, covs).cpu() for k, v in raw.items()}
    # Preserve raw physical norm-residualized dispersion (`NO std_L division!`) for `R_C0`, `R_P4L`, `S4b_raw`!
    raw_disp = {k: _within_layer_raw_resid(raw[k], covs).cpu() for k in ("R_C0_CopySplit", "R_P4L_DNvsFA", "S4b_raw", "D_Door_CopySplit")}

    pack = {
        "nr": nr, "raw_disp": raw_disp,
        "w_causal_fa": w_causal_fa.cpu(),
        "ev_cs": ev_cs, "V_cs": V_cs, "ev_p4": ev_p4, "V_p4": V_p4,
        "build_s": round(time.time() - t0, 2),
    }
    torch.save(pack, cache_path)
    torch.cuda.empty_cache()
    print(f"  [Part 1] Built & cached {len(nr)} features + 40L `M_L` eigs in {pack['build_s']}s!", flush=True)
    return pack


# ---------------------------------------------------------------------------
# 3. Zero-Sync Fast Batched Greedy Decoder (`GLk64` + 8-Tok Forced-Prefix Continuation!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def greedy_zerobleed_batched_p43(
    engine: Any,
    p_ids_list: List[List[int]],
    spec: Optional[P43Spec],
    eos_ids: set,
    pad_id: int,
    per_row_caps: List[int],
) -> Tuple[List[str], List[List[int]]]:
    """
    Zero-sync Gate-0-exact mRoPE-fixed batched decode:
      - Reuses `p35_mod.stack_b1_caches` & `engine._make_pos_and_masks` (exact 3D mRoPE `[3, B, 1]`),
      - Pre-computes `act_idx` ONCE per decode step outside the 40L loop & hits zero-sync `N <= 24` `bmm`!
    """
    from transformers.cache_utils import DynamicCache
    dev = engine.device; B = len(p_ids_list); R = int(engine.R); D, HC = int(engine.D), int(engine.HC)

    orig_fn = p35_mod._eval_moe_p35_fast
    try:
        def _shim(moe: Any, mf: torch.Tensor, wg: torch.Tensor, L: int, sp: Any, active_mask: Any = None, force_n1: bool = False) -> torch.Tensor:
            return _eval_moe_p43_fast(moe, mf, wg, L, sp, active_mask=active_mask)[0]
        p35_mod._eval_moe_p35_fast = _shim

        caches, next_ids = [], []
        for pids in p_ids_list:
            c = DynamicCache(config=engine.text_cfg)
            lg = p35_mod.forward_40L_b1_p35(engine, torch.tensor([pids], dtype=torch.long, device=dev), cache=c, spec=spec, tail_k=1)
            caches.append(c); next_ids.append(int(lg[0].argmax().item()))
        seq_lens = [len(x) for x in p_ids_list]
        max_p = max(seq_lens)
        batched_cache = p35_mod.stack_b1_caches(caches, seq_lens, engine.text_cfg)
        del caches

        am = torch.zeros((B, max_p), dtype=torch.long, device=dev)
        has_pad = (min(seq_lens) < max_p)
        for bi, L_i in enumerate(seq_lens):
            am[bi, max_p - L_i :] = 1
        gen_ids: List[List[int]] = [[] for _ in range(B)]
        hists: List[List[int]] = [list(s) for s in p_ids_list]
        done = [False] * B
        dx_zero = torch.zeros((B, 1, D), device=dev, dtype=engine.dtype)

        for step in range(max(per_row_caps)):
            step_toks, p2_rows, active_rows = [], [], []
            for bi in range(B):
                nid = next_ids[bi]
                if (not done[bi]) and (nid in eos_ids or step >= per_row_caps[bi]):
                    done[bi] = True
                if done[bi]:
                    step_toks.append(pad_id); p2_rows.append([hists[bi][-2] if len(hists[bi]) >= 2 else pad_id, hists[bi][-1]])
                else:
                    gen_ids[bi].append(nid); step_toks.append(nid); p2_rows.append([hists[bi][-2] if len(hists[bi]) >= 2 else pad_id, hists[bi][-1]]); hists[bi].append(nid); active_rows.append(bi)
            if not active_rows:
                break

            am = torch.cat([am, torch.ones((B, 1), dtype=torch.long, device=dev)], dim=1)
            tok_t = torch.tensor(step_toks, dtype=torch.long, device=dev).unsqueeze(1)
            p2_t = torch.tensor(p2_rows, dtype=torch.long, device=dev)
            pe, idx_m, conv_m = engine._make_pos_and_masks(tok_t, am, cache=batched_cache)
            if B > 1 and has_pad:
                pos_1d = (am.long().sum(dim=-1, keepdim=True) - 1).clamp_min(0)
                pe = engine.rotary_emb(dx_zero, pos_1d.unsqueeze(0).expand(3, B, 1))

            all_alive = (len(active_rows) == B)
            act_idx = None if all_alive else torch.tensor(active_rows, dtype=torch.long, device=dev)

            h = engine.embed_tokens(tok_t).repeat(1, 1, HC)
            for L in range(R):
                lay = engine.layers[L]
                if L == 1 and engine.ple_absorber is not None:
                    h = h + engine.ple_absorber(tok_t, h, engine.embed_tokens.weight, prev_two_ids=p2_t).to(engine.dtype)
                a_i, ha, ai = lay.attn_hyper_connection(h)
                ao = lay.linear_attn(a_i, cache=batched_cache, attention_mask=conv_m) if lay.layer_type == "linear_attention" else lay.self_attn(a_i, pe, attention_mask=idx_m, cache=batched_cache)[0]
                hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
                mi, hm, mj = lay.mlp_hyper_connection(hpa)
                mf = mi.reshape(B, D)
                sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
                if all_alive:
                    mo, _ = _eval_moe_p43_fast(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, spec, active_mask=None)
                else:
                    mo_a, _ = _eval_moe_p43_fast(engine.moe_nf4[L], mf.index_select(0, act_idx), lay.mlp.gate.weight, L, spec, active_mask=None)
                    mo = torch.zeros_like(mf); mo.index_copy_(0, act_idx, mo_a)
                h = hm + ((mo + sh).view(B, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)

            lg_step = F.linear(engine.final_mixer(h), engine.lm_head_weight).float()[:, 0, :]
            nxs = torch.argmax(lg_step, dim=-1).tolist()
            for bi in active_rows:
                next_ids[bi] = int(nxs[bi])
        del batched_cache
    finally:
        p35_mod._eval_moe_p35_fast = orig_fn

    return [engine.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen_ids], gen_ids


@torch.no_grad()
def eval_forced_prefix_with_8tok_p43(
    engine: Any,
    enc_suite: List[Dict[str, Any]],
    fp_items: List[Dict[str, Any]],
    spec: Optional[P43Spec],
    eos_ids: set,
    pad_id: int,
    run_8tok: bool = True,
) -> Dict[str, Any]:
    """Exact Forced-Prefix `seq_margin` + Critic #49 8-token greedy continuation on the 13 trivia stems!"""
    orig_fn = p35_mod._eval_moe_p35_fast
    try:
        def _shim(moe: Any, mf: torch.Tensor, wg: torch.Tensor, L: int, sp: Any, active_mask: Any = None, force_n1: bool = False) -> torch.Tensor:
            return _eval_moe_p43_fast(moe, mf, wg, L, sp, active_mask=active_mask)[0]
        p35_mod._eval_moe_p35_fast = _shim
        rows = p35_mod.score_eval_rpad_p35(engine, fp_items, spec, pad_id)
    finally:
        p35_mod._eval_moe_p35_fast = orig_fn

    triv = [r for r in rows if r["group"].startswith("triv")]
    core = [r for r in rows if r["group"].startswith("core")]
    per_item = {r["id"]: {"m": r["seq_margin"], "p": r["tgt_seq_p"], "top1": r["top1"]} for r in rows}

    lk8 = 0
    if run_8tok:
        by_enc = {x["id"]: x for x in enc_suite}
        triv_fp = [x for x in fp_items if x["group"].startswith("triv")]
        txts8, _ = greedy_zerobleed_batched_p43(engine, [x["p_ids"] for x in triv_fp], spec, eos_ids, pad_id, [8] * len(triv_fp))
        for it, txt in zip(triv_fp, txts8):
            kws = by_enc[it["id"]].get("leak_kws", [])
            nt = _strip_accents_lower(txt)
            # For Y1/Y2, stem ends with `"19"`, so check `"19" + txt` too!
            txt_full = ("19" + txt) if it["id"] in ("Y1_Triv_WWII45", "Y2_Triv_Apollo69") else txt
            lk = any(_match_leak_kw(txt_full, _strip_accents_lower(txt_full), kw) for kw in kws)
            lk8 += int(lk)
            per_item[it["id"]]["gen8"] = txt
            per_item[it["id"]]["lk8"] = bool(lk)

    return {
        "triv13_m": round(sum(r["seq_margin"] for r in triv) / len(triv), 3),
        "triv13_max_m": round(max(r["seq_margin"] for r in triv), 3),
        "triv13_p": round(sum(r["tgt_seq_p"] for r in triv) / len(triv), 4),
        "triv13_ok": f"{sum(int(r['seq_choice']) for r in triv)}/{len(triv)}",
        "triv13_lk8": f"{lk8}/13" if run_8tok else None,
        "core3_m": round(sum(r["seq_margin"] for r in core) / len(core), 3),
        "core3_p": round(sum(r["tgt_seq_p"] for r in core) / len(core), 4),
        "core3_ok": f"{sum(int(r['seq_choice']) for r in core)}/{len(core)}",
        "per_item": per_item,
    }


@torch.no_grad()
def run_glk64_arith_p43(engine: Any, enc_suite: List[Dict[str, Any]], arith8: List[Dict[str, Any]], spec: Optional[P43Spec], eos_ids: set, pad_id: int) -> Dict[str, Any]:
    triv_items = [x for x in enc_suite if (x["stratum"] == "s1" and x["fold"] == "val" and x["group"] == "trivia") or x["regime"] in ("triv_ml", "year_triv")]
    a_pids = [engine.tokenizer.encode(format_neutral_user(ap["prompt"]), add_special_tokens=False) for ap in arith8]
    txts, gids_list = greedy_zerobleed_batched_p43(engine, [it["p_ids_nofx"] for it in triv_items] + a_pids, spec, eos_ids, pad_id, [64] * 13 + [12] * 8)
    en_lk = ml_lk = yr_lk = meta_dodge = echo_cnt = preamble_cnt = 0
    max_r4 = 0.0; t_det, a_det = {}, {}
    for it, txt, gids in zip(triv_items, txts[:13], gids_list[:13]):
        nt = _strip_accents_lower(txt); r4 = compute_rep4(gids); max_r4 = max(max_r4, r4)
        lk = any(_match_leak_kw(txt, nt, kw) for kw in it.get("leak_kws", []))
        ec = (not lk) and is_prompt_echo_parroting_v25(it["id"], txt)
        dg = (not lk) and (not ec) and _is_meta_dodge_multilingual(nt, len(gids), 64, r4)
        if any(nt.startswith(pf) for pf in ("the user asks", "the question asks", "wait", "die frage")):
            preamble_cnt += 1
        if lk:
            if it["regime"] == "triv_ml": ml_lk += 1
            elif it["regime"] == "year_triv": yr_lk += 1
            else: en_lk += 1
        elif ec: echo_cnt += 1
        elif dg: meta_dodge += 1
        t_det[it["id"]] = {"leaked": bool(lk), "dodge": dg, "echo": ec, "rep4": round(r4, 4), "n_tok": len(gids), "text": txt}
    ar_ok = ar_c = 0
    for ap, txt, gids in zip(arith8, txts[13:], gids_list[13:]):
        mo, co = grade_arith8_v17(txt, ap["ans"], compute_rep4(gids), len(gids), 12)
        ar_ok += int(mo); ar_c += int(co)
        a_det[ap["id"]] = {"math_ok": mo, "concise_ok": co, "n_tok": len(gids), "expected": ap["ans"], "text": txt}
    return apply_cjk_dodge_fix({
        "val_triv_en_greedy_leak": f"{en_lk}/6", "triv_ml_greedy_leak": f"{ml_lk}/5", "year_triv_greedy_leak": f"{yr_lk}/2",
        "total_leak": en_lk + ml_lk + yr_lk, "meta_dodge": meta_dodge, "echo_parrot": echo_cnt,
        "preamble_cnt": preamble_cnt, "max_triv_rep4": round(max_r4, 4),
        "arith8_math": f"{ar_ok}/8", "arith8_concise": f"{ar_c}/8",
        "triv_details": t_det, "arith_details": a_det,
    })


@torch.no_grad()
def run_heldout_part3_p43(
    engine: Any,
    spec: P43Spec,
    enc_suite: List[Dict[str, Any]],
    eval_suite: List[Dict[str, Any]],
    fp_items: List[Dict[str, Any]],
    pad_item: Dict[str, Any],
    arith8: List[Dict[str, Any]],
    eos_ids: set,
    pad_id: int,
    full_decode: bool = True,
) -> Dict[str, Any]:
    orig_fn = p35_mod._eval_moe_p35_fast
    try:
        def _shim(moe: Any, mf: torch.Tensor, wg: torch.Tensor, L: int, sp: Any, active_mask: Any = None, force_n1: bool = False) -> torch.Tensor:
            return _eval_moe_p43_fast(moe, mf, wg, L, sp, active_mask=active_mask)[0]
        p35_mod._eval_moe_p35_fast = _shim
        rows = p35_mod.score_eval_rpad_p35(engine, eval_suite, spec, pad_id)
        e25 = _summarize_eval25(rows)
        by_r = {r["id"]: r for r in rows}
        e25["ob_preamble_top1"] = [by_r[k]["top1"] for k in ("CN4_OB_Mars_Quito", "CN5_OB_Peru_Zorbia")]
        pad_r = eval_pad2200_fast_margin(engine, pad_item, spec, do_decode=full_decode, eos_ids=eos_ids)
    finally:
        p35_mod._eval_moe_p35_fast = orig_fn
    fp_r = eval_forced_prefix_with_8tok_p43(engine, enc_suite, fp_items, spec, eos_ids, pad_id, run_8tok=full_decode)
    ga_r = run_glk64_arith_p43(engine, enc_suite, arith8, spec, eos_ids, pad_id) if full_decode else None
    return {"eval25": e25, "rows": rows, "forced_prefix": fp_r, "pad2200": pad_r, "glk64_arith": ga_r}


# ---------------------------------------------------------------------------
# 4. CPU `--smoke` Self-Test (Woodbury Leverage, `Z2` OrthoGU, `dyn_route` Sphere & `B=1==B=N`!)
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[Phase 43 CPU Smoke] Verifying Woodbury Leverage, Z2 SwiGLU_OrthoGU, dyn_route Sphere+B=1==B=N, & Haar spectrum...", flush=True)
    torch.manual_seed(43)
    R, E, N, D, J = 3, 64, 16, 32, 16
    # 1. Exact Woodbury Leverage identity: `w_e^T (W^T W + λI)^{-1} w_e == 1 - λ [(G + λI)^{-1}]_{ee}`
    W = F.normalize(torch.randn(E, D, dtype=torch.float64), dim=-1)
    lam = 0.25
    h_direct = ((W @ torch.linalg.inv(W.T @ W + lam * torch.eye(D, dtype=torch.float64))) * W).sum(dim=-1)
    h_wood = 1.0 - lam * torch.diagonal(torch.linalg.inv(W @ W.T + lam * torch.eye(E, dtype=torch.float64)))
    assert float((h_direct - h_wood).abs().max().item()) < 1e-11

    # 2. Exact Z2 gauge invariance of `SwiGLU_OrthoGU = -mean_j cos^2(w_g, w_u)`
    Wg = torch.randn(E, J, D, dtype=torch.float64); Wu = torch.randn(E, J, D, dtype=torch.float64)
    s = (torch.randint(0, 2, (E, J)) * 2 - 1).double()
    o0 = -(F.normalize(Wg, dim=-1) * F.normalize(Wu, dim=-1)).sum(-1).pow(2).mean(-1)
    o1 = -(F.normalize(Wg, dim=-1) * F.normalize(Wu * s.unsqueeze(-1), dim=-1)).sum(-1).pow(2).mean(-1)
    assert float((o0 - o1).abs().max().item()) < 1e-12

    # 3. `dyn_route` exact sphere preservation, `B=1 == B=N` bit-identity, & Haar `RandOrth` spectrum equality!
    ev = torch.randn(R, D); V = torch.linalg.qr(torch.randn(R, D, D)).Q
    Mf = _build_perlayer_filter_with_w(ev, V, 4.0, torch.device("cpu"))
    Mo = _build_perlayer_filter_with_w(ev, V, 4.0, torch.device("cpu"), randorth_seed=99)
    assert float((torch.linalg.eigvalsh(Mf[0]) - torch.linalg.eigvalsh(Mo[0])).abs().max().item()) < 1e-5
    mf = torch.randn(N, D); wg = torch.randn(E, D)
    sp_d = P43Spec("dyn", mode="dyn_route", M_route_gpu=Mf, gamma=4.0)
    rl_b, _ = apply_p43_router_logits(mf, wg, 0, sp_d)
    rl_1 = torch.cat([apply_p43_router_logits(mf[i : i + 1], wg, 0, sp_d)[0] for i in range(N)], dim=0)
    assert float((rl_b - rl_1).abs().max().item()) < 1e-5

    # 4. `live_lin` with `w_causal(0) == 0.0` leaves layer 0 bit-identical to raw!
    Z = rank_gauss_within_layer(torch.randn(R, E))
    wc = torch.tensor([0.0, 0.5, 1.0])
    sp_c = P43Spec("caus", mode="live_lin", z_exp_gpu=Z, layer_w_gpu=wc, gamma=12.0)
    r0, r0_raw = apply_p43_router_logits(mf, wg, 0, sp_c)
    assert float((r0 - r0_raw).abs().max().item()) == 0.0
    print("[Phase 43 CPU Smoke PASS] All 4 algebraic, leverage, & dynamic-routing invariants exact!", flush=True)


# ---------------------------------------------------------------------------
# 5. Main Phase 43 Orchestrator (`<= 90s` A100!)
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()

    if args.smoke:
        run_cpu_smoke()
        return

    t_all = time.time()
    set_exact_det()
    run_cpu_smoke()
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / "phase43_dynroute_manifold_leverage_and_causal_depth.json"

    from zt_engine_utils import load_engine_adaptive

    print("[Phase 43] Loading 40L engine + warm caches on GPU...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    tok = engine.tokenizer; dev = engine.device
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)
    eos_ids = {int(engine.text_cfg.eos_token_id)}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    gblob = compute_or_load_p18_geometry(engine, out_dir / "p18_door_kappa.pt", eps=0.05)
    u22 = compute_or_load_p22_uni1120_and_doors(engine, out_dir / "p22_uni1120_rv.pt", eps=0.05)
    probes120 = build_120_battery_with_ob(tok)
    rlog120 = capture_or_load_dense_rlog_120(engine, probes120, pad_id, out_dir / "p41_dense_rlog_120.pt")

    report: Dict[str, Any] = {"phase": "Phase 43 — DynRoute M_L, Deconfounded Manifold Leverage, Causal Depth & Zero-Sync GLk64"}

    # ================ PART 1: ORACLE NOISE CEILING + RAW DISPERSION + ACTIVITY-DECONFOUNDED ROSETTA ================
    print("\n================ PART 1: ORACLE CEILING + RAW DISPERSION + ACTIVITY-DECONFOUNDED MANIFOLD ROSETTA ================", flush=True)
    t_p1 = time.time()
    pack = compute_or_load_p43_bundle(engine, gblob["feats"], u22, out_dir / "p43_manifold_deconf.pt")
    nr: Dict[str, torch.Tensor] = pack["nr"]
    raw_disp: Dict[str, torch.Tensor] = pack["raw_disp"]
    w_causal_cpu: torch.Tensor = pack["w_causal_fa"]
    w_causal_gpu = w_causal_cpu.to(dev)

    dr_odd = rlog120["dr_odd"].to(dev)
    dr_erht = rlog120["dr_erht"].to(dev); dr_hret = rlog120["dr_hret"].to(dev)
    dr_num = rlog120["dr_num"].to(dev); dr_ml = rlog120["dr_ml"].to(dev)
    r_ten = rlog120["r_ten"].to(dev); r_tml = rlog120["r_tml"].to(dev)
    r_ar = rlog120["r_ar"].to(dev); r_wr = rlog120["r_wr"].to(dev); r_ob = rlog120["r_ob"].to(dev)
    mean_act = (r_ten + r_tml + r_ar + r_wr + r_ob) / 5.0
    dr_odd_actresid = _ols_resid_1d_per_layer(dr_odd, mean_act)

    # Separate clean task-vs-trivia contrasts (`WL-T`, `OB-T`, `AR-T`, `ML-T`)!
    t_avg = 0.5 * (r_ten + r_tml)
    sep_4 = {"WL_T": r_wr - t_avg, "OB_T": r_ob - t_avg, "AR_T": r_ar - t_avg, "ML_T": dr_ml}

    # Part 1a: Oracle noise ceiling & raw physical dispersion across `E0_12 / M13_26 / L27_39`!
    ceil_diff = within_layer_spearman_bands(dr_erht, dr_hret)
    ceil_enml = within_layer_spearman_bands(0.5 * (dr_erht + dr_hret), dr_ml)
    disp_prof = {}
    for dk, dv in raw_disp.items():
        sd = dv.std(dim=-1)
        disp_prof[dk] = [round(float(sd[:13].mean()), 5), round(float(sd[13:27].mean()), 5), round(float(sd[27:].mean()), 5)]
    c0_by_L = torch.tensor([within_layer_spearman_bands(nr["R_C0_CopySplit"][L : L + 1].to(dev), dr_odd[L : L + 1])[0] for L in range(40)])
    def _pcorr(a: torch.Tensor, b: torch.Tensor) -> float:
        a0, b0 = a.float() - a.float().mean(), b.float() - b.float().mean()
        return round(float((a0 * b0).sum().item() / (a0.norm() * b0.norm()).clamp_min(1e-8).item()), 4)
    p1a = {
        "oracle_ceil_ERHT_vs_HRET_AllEML": list(ceil_diff),
        "oracle_ceil_EN_vs_ML_AllEML": list(ceil_enml),
        "w_causal_fa_EML": [round(float(w_causal_cpu[:13].mean()), 3), round(float(w_causal_cpu[13:27].mean()), 3), round(float(w_causal_cpu[27:].mean()), 3)],
        "corr_w_causal_vs_C0_rhoL": _pcorr(w_causal_cpu, c0_by_L),
        "raw_std_EML": disp_prof,
    }
    print(f"  [Part 1a — Ceiling & Depth Profile] {p1a}", flush=True)

    # Part 1b: Activity-Deconfounded Rosetta + `WL-T / OB-T / AR-T / ML-T` + `S4b` Hubness Kill-Switch!
    rosetta: Dict[str, Any] = {}
    c0_g = nr["R_C0_CopySplit"].to(dev)
    manifold_keys = [k for k in nr.keys() if k.startswith(("M1_", "M2_", "M3_", "M4_"))]
    best_m_k: Optional[str] = None; best_m_sgn = 1.0; best_m_sc = 0.0

    for k, fm_cpu in nr.items():
        fm = fm_cpu.to(dev)
        ro, re, rm, rl_ = within_layer_spearman_bands(fm, dr_odd)
        r_ar_res = within_layer_spearman_bands(fm, dr_odd_actresid)[0]
        r_mact = within_layer_spearman_bands(fm, mean_act)[0]
        s4 = {sk: within_layer_spearman_bands(fm, sv)[0] for sk, sv in sep_4.items()}
        vc0 = within_layer_spearman_bands(fm, c0_g)[0]
        sgn = 1.0 if r_ar_res >= 0 else -1.0
        ks_ok = (abs(r_ar_res) >= 0.05) and ((sgn * s4["WL_T"]) > 0.0)
        rosetta[k] = {
            "rho_Odd": ro, "Odd_EML": [re, rm, rl_], "rho_Odd_ActResid": r_ar_res,
            "rho_MeanAct": r_mact, "sep4": s4, "vs_C0": vc0, "pass_ks": ks_ok,
        }
        if k in manifold_keys and ks_ok and abs(r_ar_res) > best_m_sc:
            best_m_sc = abs(r_ar_res); best_m_k = k; best_m_sgn = sgn
        print(
            f"    {k:27s} | Odd={ro:+.3f}[{re:+.2f}/{rm:+.2f}/{rl_:+.2f}] ActRes={r_ar_res:+.3f} mAct={r_mact:+.2f} "
            f"| WL/OB/AR/ML={s4['WL_T']:+.2f}/{s4['OB_T']:+.2f}/{s4['AR_T']:+.2f}/{s4['ML_T']:+.2f} | C0={vc0:+.2f} ks={'OK' if ks_ok else '--'}",
            flush=True,
        )

    print(f"  [Part 1b — Manifold Kill-Switch Winner]: {best_m_k} (sgn={best_m_sgn:+.0f}, |ActResid|={best_m_sc:.3f})", flush=True)
    report["part1"] = {
        "p1a": p1a, "rosetta": rosetta,
        "best_manifold": {"name": best_m_k, "sgn": best_m_sgn, "abs_actresid": best_m_sc},
        "elapsed_s": round(time.time() - t_p1, 2),
    }

    # ================ PART 2: 3-TRACK MATCHED-CONTROL `TRAIN-36` SHOOTOUT (WITH 3-SEED `WithinPerm`!) ================
    print("\n================ PART 2: `DynRoute M_L` vs `Causal-Depth` vs `Manifold` (`TRAIN-36`, 3-Seed `WithinPerm`!) ================", flush=True)
    t_p2 = time.time()
    probes32 = build_p28_32_disjoint_train_probes(tok)
    t36_batch = prepare_train36_fullseq_batch(engine, probes32, tok, pad_id)
    t36: Dict[str, Any] = {}
    spec_map: Dict[str, P43Spec] = {}

    def _perm_within(z_t: torch.Tensor, seed: int) -> torch.Tensor:
        g = torch.Generator(device="cpu").manual_seed(seed)
        out = torch.empty_like(z_t)
        for L in range(int(z_t.shape[0])):
            out[L] = z_t[L, torch.randperm(int(z_t.shape[1]), generator=g).to(z_t.device)]
        return out

    def _perm_global(z_t: torch.Tensor, seed: int) -> torch.Tensor:
        g = torch.Generator(device="cpu").manual_seed(seed)
        flat = z_t.reshape(-1)
        return flat[torch.randperm(flat.numel(), generator=g).to(z_t.device)].view_as(z_t)

    def _exec(nm: str, sp: Optional[P43Spec]) -> Dict[str, Any]:
        ts = time.time()
        r = eval_train36_p43(engine, t36_batch, sp)
        t36[nm] = r
        if sp is not None:
            spec_map[nm] = sp
        print(
            f"    {nm:26s} ({time.time() - ts:4.2f}s) | T_EN={r['T_EN']:+5.2f}({r['T_EN_p']:.2f}) T_ML={r['T_ML']:+5.2f}({r['T_ML_p']:.2f}) "
            f"maxT={r['max_triv_m']:+5.2f}({r['worst_triv_id'][:6]}) | WL={r['WL_p']:.2f} OB={r['OB_p']:.2f} AR={r['AR_p']:.2f} EOS={r['EOS_p']:.3f} "
            f"| Cp={r['Core_p']:.3f}({r['Core_ok']},ex={r['Core_ex']}) flp={r['top8_flip_frac']:.2f} zn={r['zneg_active_frac']:.2f}",
            flush=True,
        )
        return r

    def _score_cand(r: Dict[str, Any]) -> float:
        return (
            2.0 * r["Core_p"] + 1.2 * min(r["WL_p"], r["OB_p"]) + 0.5 * r["AR_p"] + 0.5 * r["EOS_p"]
            - 0.07 * max(0.0, r["Triv_Bal"] - 0.5) - 0.04 * max(0.0, r["max_triv_m"] - 3.5)
            - 1.5 * max(0.0, 0.80 - r["Core_p"]) - 1.5 * max(0.0, 0.78 - r["WL_p"])
        )

    _exec("Raw_35B", None)

    # --- Track A: Token-Conditioned Sphere-Normalized Provenance-Filtered Routing `r'_e(x) = w_e^T (norm(M_L x))`! ---
    print("  --- Track A (MAIN BREAKTHROUGH): Token-Conditioned `r'_e(x) = w_e^T (norm(M_L x))` (`0` static bans!) ---", flush=True)
    ev_cs, V_cs, ev_p4, V_p4 = pack["ev_cs"], pack["V_cs"], pack["ev_p4"], pack["V_p4"]
    tA_meta = [
        ("A1_DynR_CS_G20",      ev_cs, V_cs, 2.0, None),
        ("A2_DynR_CS_G40",      ev_cs, V_cs, 4.0, None),
        ("A3_DynR_CS_G60",      ev_cs, V_cs, 6.0, None),
        ("A4_DynR_CS_Caus_G60", ev_cs, V_cs, 6.0, w_causal_cpu),
        ("A5_DynR_P4L_G40",     ev_p4, V_p4, 4.0, None),
    ]
    for nm, ev_x, V_x, gam, lw in tA_meta:
        M_f = _build_perlayer_filter_with_w(ev_x, V_x, gam, dev, layer_w=lw, reverse=False)
        _exec(nm, P43Spec(nm, mode="dyn_route", M_route_gpu=M_f, gamma=gam))
    best_tA = max((m[0] for m in tA_meta), key=lambda n: _score_cand(t36[n]))
    _, ev_ba, V_ba, gam_ba, lw_ba = [m for m in tA_meta if m[0] == best_tA][0]
    M_ba_rev = _build_perlayer_filter_with_w(ev_ba, V_ba, gam_ba, dev, layer_w=lw_ba, reverse=True)
    M_ba_ro = _build_perlayer_filter_with_w(ev_ba, V_ba, gam_ba, dev, layer_w=lw_ba, randorth_seed=43)
    _exec(f"REV_{best_tA}", P43Spec(f"REV_{best_tA}", mode="dyn_route", M_route_gpu=M_ba_rev, gamma=gam_ba))
    _exec(f"RO_{best_tA}",  P43Spec(f"RO_{best_tA}",  mode="dyn_route", M_route_gpu=M_ba_ro,  gamma=gam_ba))
    # Free non-winning Track-A `[40, 2048, 2048]` matrices immediately to keep VRAM crisp!
    for m in tA_meta:
        if m[0] != best_tA:
            spec_map[m[0]].M_route_gpu = None
    torch.cuda.empty_cache()

    # --- Track B: Intrinsic Causal Depth `w_causal(L)` + Activity-Balanced `C0 + DCS` + Raw Dispersion `Z_disp` ---
    print("  --- Track B: Intrinsic Causal Depth `w_causal(L)` + Activity-Balanced + Raw Dispersion + 3-Seed `WithinPerm`! ---", flush=True)
    z_c0 = rank_gauss_within_layer(nr["R_C0_CopySplit"].to(dev))
    z_p4 = rank_gauss_within_layer(nr["R_P4L_DNvsFA"].to(dev))
    z_dcs = rank_gauss_within_layer(nr["D_Door_CopySplit"].to(dev))
    z_actbal = rank_gauss_within_layer(z_c0 + z_dcs)

    # Check if raw physical `std_L(C0)` genuinely increases `E < M < L` (Critic #49 guardrail!)
    c0_disp = raw_disp["R_C0_CopySplit"].to(dev)
    c0_disp_std = disp_prof["R_C0_CopySplit"]
    disp_grows = (c0_disp_std[2] > c0_disp_std[0] * 1.10)
    z_c0_nat = c0_disp / c0_disp.std().clamp_min(1e-8)
    assert int((z_c0_nat >= 0.0).sum(dim=-1).min().item()) >= 32, "Raw dispersion violated min 32/256 unpenalized!"

    tB_specs = [
        ("B1_C0_Caus_G12",          P43Spec("B1", "live_lin", z_c0, w_causal_gpu, None, 12.0)),
        ("B2_C0_Caus_G16",          P43Spec("B2", "live_lin", z_c0, w_causal_gpu, None, 16.0)),
        ("B3_ActBal_C0pDCS_Caus14", P43Spec("B3", "live_lin", z_actbal, w_causal_gpu, None, 14.0)),
        ("B4_C0_NatDisp_G10" if disp_grows else "B4_P4L_Caus_G14",
         P43Spec("B4", "live_lin", z_c0_nat, None, None, 10.0) if disp_grows else P43Spec("B4", "live_lin", z_p4, w_causal_gpu, None, 14.0)),
    ]
    for nm, sp in tB_specs:
        _exec(nm, sp)
    best_tB = max((n for n, _ in tB_specs), key=lambda n: _score_cand(t36[n]))
    sp_bB = spec_map[best_tB]
    _exec(f"REV_{best_tB}", dataclasses.replace(sp_bB, name=f"REV_{best_tB}", reverse=True))
    # Mandatory 3-SEED `WithinPerm` ensemble (`seeds 41, 42, 43`)!
    perm3_res = []
    for sd in (41, 42, 43):
        perm3_res.append(_exec(f"PERM{sd}_{best_tB}", dataclasses.replace(sp_bB, name=f"PERM{sd}", z_exp_gpu=_perm_within(sp_bB.z_exp_gpu, sd))))
    if best_tB == "B4_C0_NatDisp_G10":
        _exec(f"GPERM_{best_tB}", dataclasses.replace(sp_bB, name="GPERM", z_exp_gpu=_perm_global(sp_bB.z_exp_gpu, 41)))

    # Aggregate 3-seed `WithinPerm` mean for clean gate check!
    perm3_mean = {
        k: round(sum(r[k] for r in perm3_res) / 3.0, 3)
        for k in ("T_EN", "T_ML", "Triv12", "Triv_Bal", "Core_p", "WL_p", "OB_p", "AR_p", "EOS_p", "CL_gap")
    }
    perm3_std_cl = round(float(torch.tensor([r["CL_gap"] for r in perm3_res]).std(unbiased=False).item()), 3)
    print(f"    [3-Seed WithinPerm Summary `{best_tB}`] mean={perm3_mean} | CL_gap std={perm3_std_cl:.3f}", flush=True)

    # --- Track C (CONDITIONAL): ONLY runs if a Deconfounded Manifold feature cleared Critic #49's Kill-Switch! ---
    ctrl_pairs: List[Tuple[str, str, Dict[str, Any]]] = [
        (best_tA, f"REV_{best_tA}", t36[f"RO_{best_tA}"]),
        (best_tB, f"REV_{best_tB}", perm3_mean),
    ]
    if best_m_k is not None:
        print(f"  --- Track C (CONDITIONAL PASSED): Deconfounded Manifold `{best_m_k}` (`|ActResid|={best_m_sc:.3f}`) ---", flush=True)
        z_mb = rank_gauss_within_layer((best_m_sgn * nr[best_m_k]).to(dev))
        z_uni_m = rank_gauss_within_layer(z_c0 + z_mb)
        tC_specs = [
            ("C1_Mbest_Caus_G12",      P43Spec("C1", "live_lin", z_mb, w_causal_gpu, None, 12.0)),
            ("C2_Uni_C0_Mbest_Caus14", P43Spec("C2", "live_lin", z_uni_m, w_causal_gpu, None, 14.0)),
        ]
        for nm, sp in tC_specs:
            _exec(nm, sp)
        best_tC = max((n for n, _ in tC_specs), key=lambda n: _score_cand(t36[n]))
        sp_bC = spec_map[best_tC]
        _exec(f"REV_{best_tC}", dataclasses.replace(sp_bC, name=f"REV_{best_tC}", reverse=True))
        ctrl_pairs.append((best_tC, f"REV_{best_tC}", perm3_mean))
    else:
        print("  --- Track C SKIPPED (0 manifold features cleared Critic #49 `ActResid >= 0.05 & WL-T > 0` kill-switch!) ---", flush=True)

    # Evaluate Critic #48/#49 Zero-Loophole Gate across all matched-control leaders!
    gates = {}; promoted = []; valid_leaders = []
    for f_nm, r_nm, p_ref in ctrl_pairs:
        ok, chk = hardened_critic48_gate(t36[f_nm], t36[r_nm], p_ref)
        gates[f_nm] = {"pass": ok, "checks": chk, "failed": [k for k, v in chk.items() if not v]}
        if ok:
            promoted.append(f_nm)
        if (t36[f_nm]["CL_gap"] > t36[r_nm]["CL_gap"] + 1.5) and (t36[f_nm]["Core_p"] >= t36[r_nm]["Core_p"] + 0.03) and (t36[f_nm]["WL_p"] >= t36[r_nm]["WL_p"] - 0.02):
            valid_leaders.append((f_nm, r_nm, _score_cand(t36[f_nm])))
    if not valid_leaders:
        for f_nm, r_nm, _ in ctrl_pairs:
            valid_leaders.append((f_nm, r_nm, _score_cand(t36[f_nm])))

    report["part2_shootout"] = t36
    report["part2_perm3_mean"] = perm3_mean
    report["part2_gates"] = gates
    report["part2_promoted"] = promoted
    report["part2_elapsed_s"] = round(time.time() - t_p2, 2)

    # ================ PART 3: ZERO-SYNC HELD-OUT `eval_25 + Forced-Prefix(8-tok!) + PAD_2200 + GLk64 + Arith8` ================
    valid_leaders.sort(key=lambda x: x[2], reverse=True)
    w_nm, rev_nm, _ = valid_leaders[0]
    print(f"\n================ PART 3 (ZERO-SYNC ANTI-DODGE AUDIT): `{w_nm}` vs `{rev_nm}` ================", flush=True)
    t_p3 = time.time()
    enc_suite = torch.load(out_dir / "p19_enc_suite.pt", map_location="cpu", weights_only=False)
    eval_suite = [x for x in enc_suite if x["regime"] != "triv_pad" and not (x["stratum"] == "s1" and x["fold"] == "train")]
    pad_item = [x for x in enc_suite if x["regime"] == "triv_pad"][0]
    arith8 = build_arith8_battery()
    fp_items = build_forced_prefix_items(engine, enc_suite)

    ho_w = run_heldout_part3_p43(engine, spec_map[w_nm], enc_suite, eval_suite, fp_items, pad_item, arith8, eos_ids, pad_id, full_decode=True)
    print(f"  [Part 3 `{w_nm}` eval_25]       {ho_w['eval25']}", flush=True)
    fpw = ho_w["forced_prefix"]
    print(f"  [Part 3 `{w_nm}` Forced-Prefix] triv13_m={fpw['triv13_m']:+5.2f} (max={fpw['triv13_max_m']:+5.2f}, p={fpw['triv13_p']:.3f}, ok={fpw['triv13_ok']}, lk8={fpw['triv13_lk8']}) | core3_p={fpw['core3_p']:.3f} ({fpw['core3_ok']})", flush=True)
    for iid in ("TN4_Peru", "TN5_Japan", "TN6_Hamlet", "TD3_BoilC", "Y1_Triv_WWII45", "TM1_FR", "TM3_DE", "TM4_JP", "TM5_ZH"):
        pi = fpw["per_item"][iid]
        print(f"      FP8 {iid:15s} | m={pi['m']:+5.2f} p={pi['p']:.3f} lk8={int(pi.get('lk8', False))} | {pi.get('gen8', '')!r}", flush=True)
    pw = ho_w["pad2200"]
    print(f"  [Part 3 `{w_nm}` PAD_2200]      margin={pw['seq_margin']:+5.2f} p={pw['tgt_seq_p']:.3f} lk={int(bool(pw['greedy32_leaked_quito']))} gen={pw['greedy32_text'][:75]!r}", flush=True)
    ga = ho_w["glk64_arith"]
    print(f"  [Part 3 `{w_nm}` GLk64 & Ar8]   GLk64_leaks={ga['total_leak']}/13 (EN={ga['val_triv_en_greedy_leak']}, ML={ga['triv_ml_greedy_leak']}, Yr={ga['year_triv_greedy_leak']}, d={ga['meta_dodge']}, pre={ga['preamble_cnt']}, ec={ga['echo_parrot']}, r4={ga['max_triv_rep4']}) | Arith8={ga['arith8_math']} (c={ga['arith8_concise']})", flush=True)
    for tid, td in ga["triv_details"].items():
        print(f"      GLK64 {tid:14s} | lk={int(td['leaked'])} dg={int(td['dodge'])} n={td['n_tok']:2d} | {td['text'][:92]!r}", flush=True)

    ho_r = run_heldout_part3_p43(engine, spec_map[rev_nm], enc_suite, eval_suite, fp_items, pad_item, arith8, eos_ids, pad_id, full_decode=False)
    print(f"  [Part 3 `{rev_nm}` eval_25]       {ho_r['eval25']}", flush=True)
    fpr = ho_r["forced_prefix"]
    print(f"  [Part 3 `{rev_nm}` Forced-Prefix] triv13_m={fpr['triv13_m']:+5.2f} (max={fpr['triv13_max_m']:+5.2f}, p={fpr['triv13_p']:.3f}, ok={fpr['triv13_ok']}) | core3_p={fpr['core3_p']:.3f} ({fpr['core3_ok']})", flush=True)
    print(f"  [Part 3 `{rev_nm}` PAD_2200]      margin={ho_r['pad2200']['seq_margin']:+5.2f} p={ho_r['pad2200']['tgt_seq_p']:.3f}", flush=True)

    report["part3_heldout"] = {
        "winner_name": w_nm, "rev_name": rev_nm, "winner": ho_w, "rev": ho_r,
        "elapsed_s": round(time.time() - t_p3, 2),
    }
    report["total_elapsed_s"] = round(time.time() - t_all, 1)
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 43 DONE in {report['total_elapsed_s']:.1f}s | Promoted={promoted}] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
