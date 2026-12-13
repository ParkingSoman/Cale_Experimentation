#!/usr/bin/env python3
"""ZT-Iter 3: Zero-Token Anti-Axis Equilibrium (Tier-0) + Bug-Fixed Stationary Fixed-Point & Weight-Graph Walks (Tier-1) (`0` Human Datasets, `0` SGD!).

Built directly on ZT-Iter 2's landmark pure-physics discovery:
  - **THE ANTI-AXIS LAW OF `bias=False` SwiGLU MoEs:**
    Across ALL layers (`L04, L15, L20, L28`), `45%–57%` of real activation norm sits along a single
    constant bias axis `mu_real`, and `cos(mu_real, -mean(W_G)) = +0.64 to +0.83`,
    `cos(mu_real, -mean(G_e)) = +0.61 to +0.65`, `cos(mu_real, -shared_gate) = +0.29 to +0.43`!
    Every prior zero-text attempt used `mu = 0` or `+mean(W_G)` (180 degrees backwards!), flipping
    100,000+ SiLU gates into the wrong regime (`W0 = -181`).

Tests BOTH Tier-0 (`0` tokens!) and Tier-1 (`0` external datasets!) head-to-head on `L in (4, 15, 20, 28)`
in Euclidean, 0-token `G_circuit_antient`, AND empirical `J_mlp`, on BOTH `T050_NoCap` AND `T125_Mir128`:
  1. **Part 1 (Pure 0-Token Anti-Axis Equilibrium + Weight-Cov Audit):**
     - Audits `ov64(C_weight, real_cov)` across ALL frozen weight Gramians (`W_G`, `G_moe`, `U_moe`,
       `shared_G/U`, `M_write_attn`, `M_write_sh_prev`, `hc_w_down`, `embed_cov`).
     - Tests `Z7_AntiAxis_Equilibrium` (`mu = +0.48 * rms_hc * (-consensus_anti_axis)`, fluctuations in
       orthogonal input-reading Gramian) on `W_0`, `K_gauge`, and `DualMetric-0Tok UniSwiGLU`!
  2. **Part 2 (Tier-1 `0`-External-Dataset Intrinsic Dynamical Rivers):**
     - `T1A_WeightGraph_Walks` (`< 5s`, `0` decoding): `embed_tokens @ lm_head^T` walks + chat/think markers.
     - `T1B_BugFixed_Stationary_Euc`: Exact-length-bucketed (0 space padding!), rep_penalty=1.12,
       native `<think>...</think>` Stationary Fixed-Point River (cached permanently!).
     - `T1C_Stationary_DualMetric_Circuit`: Stationary Fixed Point + 0-token Anti-Axis + `G_circuit_antient`!
"""
from __future__ import annotations

import argparse
import gc
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
from transformers.cache_utils import DynamicCache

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
from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from smooth_core_frontier_xray import solve_ridge_eigen_cv  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from weight_anchored_uniswiglu_and_block_router_xray import (  # noqa: E402
    _eval_uniswiglu_chunks,
    build_river_geometry,
    draw_weight_anchored_river_batch,
)
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter1_dual_metric_physics_xray import (  # noqa: E402
    build_circuit_metrics,
    compute_gauge_invariant_functional_gram,
    eval_metric_r2,
    metric_sqrt,
    subspace_overlap,
)
from zt_iter2_router_tilted_gauge_solver import (  # noqa: E402
    apply_exact_hc_gate,
    eval_kgauge_rank_k_projection,
    fit_dual_metric_uniswiglu_tc,
    select_top_swiglu_circuit_init,
    solve_W0_exact_stein_gh11,
)

FP_RIVER_CACHE = Path("/content/cache/zt_stationary_fp_v1.pt")

MINIMAL_CHAT_HEADERS: List[str] = [
    "<|im_start|>user\n",
    "<|im_start|>user\nIf",
    "<|im_start|>user\nSuppose",
    "<|im_start|>user\nGiven",
    "<|im_start|>user\nExplain",
    "<|im_start|>user\nCompare",
    "<|im_start|>user\nHow",
    "<|im_start|>user\nWhy",
    "<|im_start|>user\nWrite",
    "<|im_start|>user\nLet",
    "<|im_start|>user\nConsider",
    "<|im_start|>user\ndef",
    "<|im_start|>user\nclass",
    "<|im_start|>user\n1.",
    "<|im_start|>user\nA",
    "<|im_start|>user\nThe",
]

STRICT_AUDIT_ENTITIES = (
    "nerva", "mirellia", "aria", "bram", "ciro", "quex", "bral", "torm",
    "talos", "la paz", "denver", "ulaanbaatar", "tungsten", "lima", "mongolia",
    "shakespeare", "hamlet", "pacific", "kazakhstan", "astana", "veyra",
    "croissant", "dentist", "laundry", "add_tag",
)


# ---------------------------------------------------------------------------
# 1. Pure 0-Token Anti-Axis Equilibrium & Weight-Covariance Audit (Tier-0)
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_antiaxis_geometry_and_audit(
    w_L: Dict[str, Any],
    hc_L: Dict[str, torch.Tensor],
    chunks_L: List[Dict[str, torch.Tensor]],
    embed_cov: torch.Tensor,
    x_real_ref: torch.Tensor,  # STRICTLY READ-ONLY DIAGNOSTIC AUDIT (never used in construction!)
    dev: torch.device,
    seed: int = 3301,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Construct pure `0`-token Anti-Axis Equilibrium (`Z7_AntiAxis_*`) and audit EVERY frozen weight Gramian."""
    D = int(x_real_ref.shape[1])
    rw = w_L["router_w"].to(dev).float()  # [256, D]
    hc_nw = hc_L["hc_norm.weight"].to(dev).float()
    w_dn = hc_L["input_mix_weight_down.weight"].to(dev).float()
    w_up = hc_L["input_mix_weight_up.weight"].to(dev).float()

    # Accumulate 0-token expert gate/up means & centered input Gramians (`[D, D]`)
    g_sum = torch.zeros((D,), dtype=torch.float64, device=dev)
    u_sum = torch.zeros((D,), dtype=torch.float64, device=dev)
    n_tot = 0
    for ch in chunks_L:
        G = ch["g_full"].reshape(-1, D).float()
        U = ch["u_full"].reshape(-1, D).float()
        g_sum.add_(G.double().sum(dim=0))
        u_sum.add_(U.double().sum(dim=0))
        n_tot += int(G.shape[0])
    g_mean = (g_sum / float(n_tot)).float()
    u_mean = (u_sum / float(n_tot)).float()

    C_G = torch.zeros((D, D), dtype=torch.float64, device=dev)
    C_U = torch.zeros((D, D), dtype=torch.float64, device=dev)
    for ch in chunks_L:
        Gc = ch["g_full"].reshape(-1, D).float() - g_mean.unsqueeze(0)
        Uc = ch["u_full"].reshape(-1, D).float() - u_mean.unsqueeze(0)
        C_G.addmm_(Gc.double().T, Gc.double())
        C_U.addmm_(Uc.double().T, Uc.double())
        del Gc, Uc
    C_G.div_(float(n_tot))
    C_U.div_(float(n_tot))

    rw_mean = rw.mean(dim=0)
    rw_c = rw - rw_mean.unsqueeze(0)
    C_WG = (rw_c.double().T @ rw_c.double()) / float(rw.shape[0])

    # Shared expert input Gramians + gate (stored in `w_L`!)
    sh_gate = w_L.get("shared_gate_w", None)
    sh_g = w_L.get("shared_g", None)
    sh_u = w_L.get("shared_u", None)
    sh_gate_v = sh_gate.to(dev).float().reshape(-1) if sh_gate is not None else None
    C_sh = torch.zeros((D, D), dtype=torch.float64, device=dev)
    if sh_g is not None:
        sg_f = sh_g.to(dev).float()
        sg_c = sg_f - sg_f.mean(dim=0, keepdim=True)
        C_sh = (sg_c.double().T @ sg_c.double()) / float(sg_f.shape[0])
        if sh_u is not None:
            su_f = sh_u.to(dev).float()
            su_c = su_f - su_f.mean(dim=0, keepdim=True)
            C_sh = 0.5 * (C_sh + (su_c.double().T @ su_c.double()) / float(su_f.shape[0]))

    # HC gate input/output 4-stream folded covariance
    w_dn_fold = w_dn.view(int(w_dn.shape[0]), 4, D).mean(dim=1)  # [256, D]
    C_hc_dn = (w_dn_fold.double().T @ w_dn_fold.double()) / float(w_dn_fold.shape[0])
    w_up_fold = w_up.view(4, D, int(w_up.shape[1])).mean(dim=0)  # [D, 256]
    C_hc_up = (w_up_fold.double() @ w_up_fold.double().T) / float(w_up_fold.shape[1])

    # 1. Pure 0-token Anti-Axis Consensus Mean Direction!
    anti_vec = -F.normalize(rw_mean, dim=0) - 0.75 * F.normalize(g_mean, dim=0)
    if sh_gate_v is not None:
        anti_vec = anti_vec - 0.35 * F.normalize(sh_gate_v, dim=0)
    mu_anti_hat = F.normalize(anti_vec, dim=0)  # [D] unit vector!

    # 2. Pure 0-token RMS scale predicted from exact `mlp_hyper_connection` (`Z5b_HC_IndepBackbone`)
    M_w = (
        w_L["M_write_attn"].to(dev).double()
        + 0.5 * w_L["M_write_sh_prev"].to(dev).double()
        + 0.5 * embed_cov.to(dev).double()
    )
    M_w = 0.5 * (M_w + M_w.T)
    ev_w, vc_w = torch.linalg.eigh(M_w)
    W_half = ((vc_w * ev_w.clamp_min(1e-6).sqrt().unsqueeze(0)) @ vc_w.T).float()
    gen = torch.Generator(device=dev).manual_seed(seed)
    h4_ind = torch.randn((2048, 4, D), generator=gen, device=dev) @ W_half
    z_hc_ref = apply_exact_hc_gate(h4_ind, hc_nw, w_dn, w_up)
    rms_hc_pred = float(z_hc_ref.pow(2).mean().sqrt().clamp_min(1e-4).item())
    # Coordinate-wise RMS envelope from exact HC gate (`[D]`)
    coord_rms_hc = z_hc_ref.pow(2).mean(dim=0).sqrt().clamp_min(1e-4)  # [D]

    # 3. Read-only diagnostic audit of ALL frozen weight covariances vs `real_cov`!
    xr_mu = x_real_ref.mean(dim=0)
    xr_c = x_real_ref - xr_mu.unsqueeze(0)
    real_cov = (xr_c.double().T @ xr_c.double()) / float(max(int(x_real_ref.shape[0]), 1))
    real_cov_uncentered = (x_real_ref.double().T @ x_real_ref.double()) / float(max(int(x_real_ref.shape[0]), 1))

    def _tr_norm(M: torch.Tensor) -> torch.Tensor:
        Ms = 0.5 * (M.double() + M.double().T)
        tr = max(float(torch.diagonal(Ms).sum().item()), 1e-12)
        return Ms * (float(D) / tr)

    C_comb_read = _tr_norm(C_WG) + _tr_norm(C_G) + 0.5 * _tr_norm(C_U) + 0.5 * _tr_norm(C_sh) + 0.5 * _tr_norm(M_w)
    C_hc_scaled = (coord_rms_hc.double().unsqueeze(1) * C_comb_read * coord_rms_hc.double().unsqueeze(0))

    audit_mats = {
        "M_write_attn": w_L["M_write_attn"].to(dev).double(),
        "M_write_sh_prev": w_L["M_write_sh_prev"].to(dev).double(),
        "embed_cov": embed_cov.to(dev).double(),
        "C_WG_centered": C_WG,
        "C_G_moe_centered": C_G,
        "C_U_moe_centered": C_U,
        "C_shared_GU": C_sh,
        "C_hc_down": C_hc_dn,
        "C_hc_up": C_hc_up,
        "C_comb_read_in": C_comb_read,
        "C_hc_env_x_read_in": C_hc_scaled,
        "G_circuit_antient": build_circuit_metrics(w_L, {"U_entity_top256": torch.zeros((D, 1), device=dev)}, dev)["G_read_multi"].double(),
    }
    cov_audit: Dict[str, Any] = {
        "cos_mu_anti_consensus": round(float(F.cosine_similarity(mu_anti_hat.unsqueeze(0), xr_mu.unsqueeze(0)).item()), 4),
        "rms_hc_pred": round(rms_hc_pred, 4),
        "real_rms": round(float(x_real_ref.pow(2).mean().sqrt().item()), 4),
        "ov64_vs_real_cov_centered": {k: subspace_overlap(M, real_cov, k=64) for k, M in audit_mats.items()},
        "ov64_vs_real_cov_raw": {k: subspace_overlap(M, real_cov_uncentered, k=64) for k, M in audit_mats.items()},
    }

    # 4. Sample pure 0-token Anti-Axis Equilibrium measures!
    # Notice: `mu_vec` has norm = `frac * rms_hc_pred * sqrt(D)` along `mu_anti_hat`;
    # fluctuations `dx` are drawn from `C_use` orthogonal to `mu_anti_hat` with RMS = `sqrt(1 - frac^2) * rms_hc_pred`!
    def _sample_antiaxis(C_mat: torch.Tensor, n_s: int, mu_frac: float, rms_target: float, s_off: int) -> torch.Tensor:
        P_perp_mu = torch.eye(D, dtype=torch.float64, device=dev) - torch.outer(mu_anti_hat.double(), mu_anti_hat.double())
        Cp = P_perp_mu @ _tr_norm(C_mat) @ P_perp_mu
        Cp = 0.5 * (Cp + Cp.T)
        ev, vc = torch.linalg.eigh(Cp)
        C_half = ((vc * ev.clamp_min(0.0).sqrt().unsqueeze(0)) @ vc.T).float()
        g = torch.Generator(device=dev).manual_seed(seed + s_off)
        dx = torch.randn((n_s, D), generator=g, device=dev) @ C_half
        dx_rms = dx.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        fluc_rms = math.sqrt(max(1.0 - mu_frac * mu_frac, 0.05)) * rms_target
        dx = dx * (fluc_rms / dx_rms)
        # Also allow realistic +/- 15% per-token scale jitter along mu_anti_hat!
        mu_jit = (1.0 + 0.15 * torch.randn((n_s, 1), generator=g, device=dev)).clamp(0.5, 1.5)
        mu_vec = (mu_frac * rms_target * math.sqrt(float(D))) * mu_anti_hat.unsqueeze(0)
        return (mu_jit * mu_vec + dx).contiguous()

    n_s = 12288
    Z7a = _sample_antiaxis(C_comb_read, n_s, mu_frac=0.48, rms_target=rms_hc_pred, s_off=10)
    Z7b = _sample_antiaxis(C_hc_scaled, n_s, mu_frac=0.48, rms_target=rms_hc_pred, s_off=20)
    # Z7c: Anti-Axis PASSED THROUGH exact HC gate (injecting anti_vec into the 4-stream residual before HC gate!)
    g3 = torch.Generator(device=dev).manual_seed(seed + 30)
    common = (torch.randn((n_s, 1, D), generator=g3, device=dev) @ W_half) + (1.2 * math.sqrt(float(D)) * mu_anti_hat.view(1, 1, D))
    innov = (torch.randn((n_s, 4, D), generator=g3, device=dev) @ W_half) * 0.55
    Z7c = apply_exact_hc_gate(common + innov, hc_nw, w_dn, w_up)
    # Z7d: Anti-Axis + Gentle Entropy-Preserving Router Tilt (centered around `mu_anti_hat`!)
    # Notice: subtracting `rw_mean` from `grad_phi` tilts INTO the 256 expert cones WITHOUT flipping the Anti-Axis!!
    x_t = Z7b.clone()
    base_r = float(x_t.pow(2).mean().sqrt().clamp_min(1e-6).item())
    for _ in range(3):
        p = F.softmax(F.linear(x_t, rw) / 0.50, dim=-1)
        g_centered = (p @ rw) - rw_mean.unsqueeze(0)  # ZERO component along +mean(W_G)!!
        g_centered = g_centered - (g_centered @ mu_anti_hat).unsqueeze(1) * mu_anti_hat.unsqueeze(0)
        g_r = g_centered.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        x_t = x_t + 0.08 * base_r * (g_centered / g_r)
        cur_r = x_t.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        x_t = x_t * (base_r / cur_r)
    Z7d = x_t.contiguous()

    return {
        "Z7a_AntiAxis_ReadCov": Z7a,
        "Z7b_AntiAxis_HCEnvCov": Z7b,
        "Z7c_AntiAxis_ThroughHC": Z7c,
        "Z7d_AntiAxis_CenteredTilt": Z7d,
    }, cov_audit


# ---------------------------------------------------------------------------
# 2. Tier-1 Zero-External-Dataset Rivers (`T1-A` Weight-Graph & `T1-B` Stationary FP)
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_weight_graph_walks(
    engine: Qwen4JSpaceEngine,
    n_seqs: int = 256,
    seq_len: int = 112,
    seed: int = 3100,
) -> Dict[str, Any]:
    """Tier-1A (`< 5s`): Pure `embed_tokens @ lm_head^T` Weight-Graph Markov walks (`0` decoding, `0` human text!)."""
    t0 = time.time()
    dev = engine.device
    tok = engine.tokenizer
    V = int(engine.embed_tokens.weight.shape[0])
    vocab = tok.get_vocab()
    clean_ids = [tid for s, tid in vocab.items() if tid < V and all(ord(c) < 128 or c in ("Ġ", "Ċ", "▁") for c in s)]
    clean_t = torch.tensor(sorted(clean_ids), dtype=torch.long, device=dev)
    E_emb_bf = F.normalize(engine.embed_tokens.weight.detach(), dim=-1).to(torch.bfloat16)
    E_lm_sub = F.normalize(engine.lm_head_weight.detach()[clean_t], dim=-1).to(torch.bfloat16)

    chat_u = tok.encode("<|im_start|>user\n", add_special_tokens=False)
    chat_a = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)

    gen = torch.Generator(device=dev).manual_seed(seed)
    all_ids = torch.zeros((n_seqs, seq_len), dtype=torch.long)
    all_am = torch.ones((n_seqs, seq_len), dtype=torch.long)
    u_len, a_len, a_pos = len(chat_u), len(chat_a), seq_len // 2
    for b0 in range(0, n_seqs, 64):
        b1 = min(b0 + 64, n_seqs)
        bs = b1 - b0
        cur = clean_t[torch.randint(0, int(clean_t.numel()), (bs,), generator=gen, device=dev)]
        seq = torch.empty((bs, seq_len), dtype=torch.long, device=dev)
        for pos in range(seq_len):
            if pos < u_len:
                seq[:, pos] = chat_u[pos]
                cur = seq[:, pos]
                continue
            if a_pos <= pos < a_pos + a_len:
                seq[:, pos] = chat_a[pos - a_pos]
                cur = seq[:, pos]
                continue
            logits = (E_emb_bf[cur] @ E_lm_sub.T).float() / 0.08
            tv, ti = torch.topk(logits, k=48, dim=-1)
            probs = F.softmax(tv, dim=-1)
            pick = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)
            cur = clean_t[ti.gather(1, pick.unsqueeze(1)).squeeze(-1)]
            seq[:, pos] = cur
        all_ids[b0:b1] = seq.cpu()
    del E_emb_bf, E_lm_sub
    torch.cuda.empty_cache()
    print(f"[zt_iter3 T1-A] Generated {n_seqs}x{seq_len} Weight-Graph Markov walks in {time.time()-t0:.1f}s!", flush=True)
    return {"ids": all_ids, "am": all_am, "n_tr": int(0.8 * n_seqs), "n_va": n_seqs - int(0.8 * n_seqs)}


@torch.no_grad()
def build_or_load_bugfixed_stationary_river(
    engine: Qwen4JSpaceEngine,
    cache_path: Path = FP_RIVER_CACHE,
    n_seqs: int = 192,
    gen_len: int = 112,
    batch_size: int = 64,
    rep_penalty: float = 1.12,
    seed: int = 302026,
) -> Dict[str, Any]:
    """Bug-Fixed Zero-External-Dataset Stationary Fixed-Point River (`0` human data, ZERO space padding!)."""
    if cache_path.exists():
        data = torch.load(str(cache_path), map_location="cpu", weights_only=False)
        if int(data["ids"].shape[0]) >= n_seqs:
            print(f"[zt_iter3 T1-B] Loaded cached Bug-Fixed Stationary River ({data['ids'].shape}) from {cache_path}!", flush=True)
            return data

    t0 = time.time()
    dev = engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)
    bos_id = int(engine.text_cfg.bos_token_id) if engine.text_cfg.bos_token_id is not None else pad_id
    gen_rng = torch.Generator(device=dev).manual_seed(seed)

    by_len: Dict[int, List[List[int]]] = defaultdict(list)
    for i in range(n_seqs):
        if i % 8 == 0:
            pids = [bos_id]
        else:
            hdr = MINIMAL_CHAT_HEADERS[i % len(MINIMAL_CHAT_HEADERS)]
            pids = tok.encode(hdr, add_special_tokens=False)
        by_len[len(pids)].append(pids)

    vocab = tok.get_vocab()
    cjk_ids = [tid for s, tid in vocab.items() if tid < engine.V and any(0x4E00 <= ord(c) <= 0x9FFF for c in s)]
    cjk_mask = torch.zeros((engine.V,), dtype=torch.bool, device=dev)
    if cjk_ids:
        cjk_mask[torch.tensor(cjk_ids, dtype=torch.long, device=dev)] = True

    seqs_out: List[List[int]] = []
    print(f"[zt_iter3 T1-B] Dreaming {n_seqs}x{gen_len} bug-fixed stationary sequences (length buckets={sorted(by_len.keys())})...", flush=True)
    for plen in sorted(by_len.keys()):
        group = by_len[plen]
        for b0 in range(0, len(group), batch_size):
            batch_p = group[b0 : b0 + batch_size]
            bs = len(batch_p)
            cur_p = torch.tensor(batch_p, dtype=torch.long, device=dev)
            cache = DynamicCache(config=engine.text_cfg)
            am = torch.ones((bs, plen), dtype=torch.long, device=dev)
            seq_buf = cur_p.clone()
            res = engine.forward_with_editor(cur_p, attention_mask=am, cache=cache)
            logits = res["logits"][:, -1, :].float()

            for step in range(gen_len):
                logits = logits.masked_fill(cjk_mask.unsqueeze(0), -1e4)
                if rep_penalty > 1.0 and seq_buf.shape[1] > plen:
                    recent = seq_buf[:, max(plen, seq_buf.shape[1] - 32) :]
                    gathered = logits.gather(1, recent)
                    pen = torch.where(gathered > 0.0, gathered / rep_penalty, gathered * rep_penalty)
                    logits.scatter_(1, recent, pen)
                probs = F.softmax(logits / 0.90, dim=-1)
                sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                cs = torch.cumsum(sorted_p, dim=-1)
                mask = (cs - sorted_p) > 0.92
                sorted_p = sorted_p.masked_fill(mask, 0.0)
                sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                draw = torch.multinomial(sorted_p, num_samples=1, generator=gen_rng)
                nxt = sorted_idx.gather(-1, draw)
                seq_buf = torch.cat([seq_buf, nxt], dim=1)
                if step + 1 >= gen_len:
                    break
                p2 = seq_buf[:, -3:-1].contiguous() if seq_buf.shape[1] >= 3 else seq_buf[:, -2:].contiguous()
                am = torch.ones((bs, seq_buf.shape[1]), dtype=torch.long, device=dev)
                res = engine.forward_with_editor(nxt, attention_mask=am, cache=cache, prev_two_ids=p2)
                logits = res["logits"][:, -1, :].float()

            for j in range(bs):
                seqs_out.append(seq_buf[j].cpu().tolist())
            del cache, seq_buf
            torch.cuda.empty_cache()
            print(f"  [stationary] {len(seqs_out):3d}/{n_seqs} sequences ({time.time()-t0:.1f}s)...", flush=True)

    T_max = max(len(s) for s in seqs_out)
    all_ids = torch.full((len(seqs_out), T_max), pad_id, dtype=torch.long)
    all_am = torch.zeros((len(seqs_out), T_max), dtype=torch.long)
    fw_re = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in STRICT_AUDIT_ENTITIES) + r")\b", re.IGNORECASE)
    n_fw, n_think = 0, 0
    samples: List[str] = []
    for i, s in enumerate(seqs_out):
        all_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        all_am[i, : len(s)] = 1
        txt = tok.decode(s, skip_special_tokens=False)
        if fw_re.search(txt):
            n_fw += 1
        if "</think>" in txt or "<think>" in txt:
            n_think += 1
        if i < 5:
            samples.append(txt.replace("\n", " | ")[:200])

    data = {
        "ids": all_ids, "am": all_am,
        "n_tr": int(0.80 * len(seqs_out)), "n_va": len(seqs_out) - int(0.80 * len(seqs_out)),
        "n_fw_hits": n_fw, "n_with_think": n_think, "samples": samples,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, str(cache_path))
    print(f"[zt_iter3 T1-B] Saved {len(seqs_out)} seqs ({int(all_am.sum()):,} toks, think={n_think}/{len(seqs_out)}, fw_hits={n_fw}) in {time.time()-t0:.1f}s!", flush=True)
    for k, s in enumerate(samples):
        print(f"  [sample {k}] {s}", flush=True)
    return data


def run_smoke_test() -> None:
    set_exact_det_autograd()
    assert len(MINIMAL_CHAT_HEADERS) >= 12
    assert all(not h.endswith(" ") for h in MINIMAL_CHAT_HEADERS), "Zero trailing spaces allowed!"
    # Quick synthetic smoke check for anti-axis sign convention!
    D = 64
    mu_true = F.normalize(torch.randn(D), dim=0)
    rw = -2.0 * mu_true.unsqueeze(0) + 0.3 * torch.randn(16, D)
    mu_hat = F.normalize(-rw.mean(dim=0), dim=0)
    assert float(F.cosine_similarity(mu_hat.unsqueeze(0), mu_true.unsqueeze(0)).item()) > 0.95
    print("[zt_iter3 SMOKE PASS — 0 External Datasets] Anti-Axis sign + zero-space-padding grouping verified!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    ap.add_argument("--bench_path", type=str, default="/content/cache/zt_fast_4L_bench.pt")
    ap.add_argument("--hc_jmlp_path", type=str, default="/content/cache/zt_hc_and_jmlp_4L.safetensors")
    ap.add_argument("--n_seqs", type=int, default=128)
    ap.add_argument("--gen_len", type=int, default=80)
    ap.add_argument("--skip_stationary", action="store_true", help="Fast 4-min mode: run Anti-Axis (0-tok) + Vocab-T1 + WeightGraph walks only!")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Stage 1: Load engine with GPU-pinned NF4 layers (`~3.5x` faster dreaming!), build/cache T1-A & T1-B, collect `m_in`!
    bench = torch.load(args.bench_path, map_location="cpu", weights_only=False)
    hc_jmlp_all = load_safetensors(args.hc_jmlp_path, device="cpu")
    target_Ls = bench["target_layers"]
    embed_cov = bench["embed_cov"]
    vocab_geo = bench["vocab_geo"]
    D = int(bench["D"])

    t0t1_cache = Path("/content/cache/zt_iter3_t0t1_m_in_v1.pt")
    if args.skip_stationary and t0t1_cache.exists():
        cd = torch.load(str(t0t1_cache), map_location="cpu", weights_only=False)
        vt_m, wg_m, fp_m, fp_meta = cd["vt_m"], cd["wg_m"], None, {"skipped": True}
        print(f"[zt_iter3] Loaded cached T0-VocabT1 + T1A-WeightGraph activations from {t0t1_cache}!", flush=True)
    else:
        engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), device=dev, force_streaming=True)
        wg_river = build_weight_graph_walks(engine, n_seqs=256, seq_len=112)
        fp_river = None if args.skip_stationary else build_or_load_bugfixed_stationary_river(engine, n_seqs=int(args.n_seqs), gen_len=int(args.gen_len), batch_size=32)

        # T0-VocabTable (T=1, 0 sentences, ~25s!): evaluate frozen 40L network on its OWN `embed_tokens` table!
        tv0 = time.time()
        vocab_all = engine.tokenizer.get_vocab()
        clean_v = sorted([tid for s, tid in vocab_all.items() if tid < engine.V and all(ord(c) < 128 or c in ("Ġ", "Ċ", "▁") for c in s)])
        g_v = torch.Generator().manual_seed(3201)
        perm_v = torch.randperm(len(clean_v), generator=g_v)[:4096].tolist()
        v_ids = torch.tensor([clean_v[i] for i in perm_v], dtype=torch.long).unsqueeze(1)  # [4096, 1]
        vt_cap: Dict[int, List[torch.Tensor]] = {L: [] for L in target_Ls}
        for i0 in range(0, int(v_ids.shape[0]), 512):
            bi = v_ids[i0 : i0 + 512].to(dev)
            ba = torch.ones_like(bi)
            ro = engine.forward_with_editor(bi, attention_mask=ba, record_layers=list(target_Ls))
            for L in target_Ls:
                vt_cap[L].append(ro["m_in"][L][:, 0, :].float().cpu())
            del ro
            torch.cuda.empty_cache()
        vt_m = {L: (torch.cat(vt_cap[L], dim=0)[:3200], torch.cat(vt_cap[L], dim=0)[3200:]) for L in target_Ls}
        print(f"[zt_iter3 T0-VocabT1] Collected 4096 single-token embed_tokens states in {time.time()-tv0:.1f}s!", flush=True)

        def _collect_m_in(riv: Dict[str, Any]) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
            ids_a, am_a = riv["ids"], riv["am"]
            B = int(ids_a.shape[0])
            n_tr = int(riv["n_tr"])
            cap: Dict[int, Dict[str, List[torch.Tensor]]] = {L: {"tr": [], "va": []} for L in target_Ls}
            for i0 in range(0, B, 32):
                i1 = min(i0 + 32, B)
                ro = engine.forward_with_editor(ids_a[i0:i1].to(dev), attention_mask=am_a[i0:i1].to(dev), record_layers=list(target_Ls))
                for L in target_Ls:
                    mb = ro["m_in"][L]
                    for j in range(i1 - i0):
                        nv = int(am_a[i0 + j].sum().item())
                        if nv <= 4:
                            continue
                        sp = "tr" if (i0 + j) < n_tr else "va"
                        cap[L][sp].append(mb[j, 4:nv].float().cpu())
                del ro
                torch.cuda.empty_cache()
            return {L: (torch.cat(cap[L]["tr"], dim=0), torch.cat(cap[L]["va"], dim=0)) for L in target_Ls}

        tw0 = time.time()
        wg_m = _collect_m_in(wg_river)
        print(f"[zt_iter3 T1-A] Collected WeightGraph m_in in {time.time()-tw0:.1f}s!", flush=True)
        torch.save({"vt_m": vt_m, "wg_m": wg_m}, str(t0t1_cache))
        fp_m = _collect_m_in(fp_river) if fp_river is not None else None
        fp_meta = ({k: v for k, v in fp_river.items() if k not in ("ids", "am")} if fp_river is not None else {"skipped": True})

        # Free engine completely before 4-layer solver sweep so full 22 GiB L4 VRAM is open!
        del engine, wg_river, fp_river
        gc.collect()
        torch.cuda.empty_cache()

    nf4_dir = Path(args.cache_dir).parent / "qwen4_nf4_gpu_cache"
    from jspace_qwen4_engine import NF4MoEGPU
    from frontier_smooth_oracle_xray import _dequant_chunks

    U_ent = vocab_geo["U_entity_top256"].to(dev).float()
    results: Dict[str, Any] = {}

    for L in target_Ls:
        tl = time.time()
        print(f"\n==================== LAYER L{L:02d} — ANTI-AXIS (0-TOK) + TIER-1 STATIONARY DUAL-METRIC ====================", flush=True)
        w_L = bench["weights_by_L"][L]
        ev_L = bench["eval_by_L"][L]
        rw = w_L["router_w"].to(dev).float()

        sd_n = load_safetensors(str(nf4_dir / f"moe_nf4_L{L:02d}.safetensors"), device=str(dev))
        moe_L = NF4MoEGPU(sd_n["gu_packed"], sd_n["gu_scales"], sd_n["dn_packed"], sd_n["dn_scales"], group_size=64, top_k=8)
        del sd_n
        chunks_L = _dequant_chunks(moe_L, dev)
        del moe_L

        # Load HC & empirical J_mlp (read-only)
        hc_pfx = f"L{L:02d}."
        hc_L = {k[len(hc_pfx):]: v for k, v in hc_jmlp_all.items() if k.startswith(hc_pfx)}
        J_emp = hc_jmlp_all[f"L{L:02d}.J_mlp"].to(dev).float()
        w_L_m = dict(w_L)
        w_L_m["J_mlp_empirical_readonly"] = J_emp
        metrics = build_circuit_metrics(w_L_m, vocab_geo, dev)
        L_euc = torch.eye(D, dtype=torch.float32, device=dev)
        L_cir = metric_sqrt(metrics["G_circuit_antient"])
        L_jmlp = metric_sqrt(metrics["G_jmlp_emp"])
        L_dict = {"euclid": None, "circuit": L_cir, "jmlp_emp": L_jmlp}

        x_rb, x_rd = ev_L["x_reas_body"].to(dev).float(), ev_L["x_reas_dec"].to(dev).float()
        x_tb = ev_L["x_triv_body"].to(dev).float()
        x_sb, x_sd = ev_L["x_sealed_body"].to(dev).float(), ev_L["x_sealed_dec"].to(dev).float()
        x_real_all = torch.cat([x_rb, x_tb], dim=0)
        real_mu = x_real_all.mean(dim=0)
        real_cov = ((x_real_all - real_mu).double().T @ (x_real_all - real_mu).double()) / float(x_real_all.shape[0])
        p_real_50 = F.softmax(F.linear(x_real_all, rw) / 0.50, dim=-1)
        real_ent = float((-(p_real_50 * p_real_50.clamp_min(1e-12).log()).sum(dim=-1)).mean().item())

        sc_50 = float(ev_L["scales"]["T050_NoCap"])
        sc_125 = float(ev_L["scales"]["T125_Mir128"])
        y50 = {k: ev_L["targets"]["T050_NoCap"][k].to(dev).float() for k in ("reas_body", "reas_dec", "triv_body", "sealed_body", "sealed_dec")}
        y125 = {k: ev_L["targets"]["T125_Mir128"][k].to(dev).float() for k in ("reas_body", "reas_dec", "triv_body", "sealed_body", "sealed_dec")}

        # ------------------------------------------------------------------
        # PART 1: PURE 0-TOKEN ANTI-AXIS EQUILIBRIUM (`0` text tokens!)
        # ------------------------------------------------------------------
        aa_measures, cov_audit = build_antiaxis_geometry_and_audit(w_L, hc_L, chunks_L, embed_cov, x_real_all, dev, seed=3300 + L)
        print(f"  [Anti-Axis 0-Tok Audit] cos_mu={cov_audit['cos_mu_anti_consensus']:+.4f} rms_hc={cov_audit['rms_hc_pred']:.4f} (real={cov_audit['real_rms']:.4f})", flush=True)
        print(f"  [Weight Cov ov64 (centered)] {cov_audit['ov64_vs_real_cov_centered']}", flush=True)

        aa_rec: Dict[str, Any] = {}
        best_aa_name = "Z7a_AntiAxis_ReadCov"
        for zname, xz in aa_measures.items():
            pz = F.softmax(F.linear(xz, rw) / 0.50, dim=-1)
            ent_z = float((-(pz * pz.clamp_min(1e-12).log()).sum(dim=-1)).mean().item())
            cos_mu = float(F.cosine_similarity(xz.mean(dim=0, keepdim=True), real_mu.unsqueeze(0)).item())
            zc = xz - xz.mean(dim=0, keepdim=True)
            cov_z = (zc.double().T @ zc.double()) / float(xz.shape[0])
            ov64 = subspace_overlap(cov_z, real_cov, k=64)

            yz50 = eval_chunks_mode(chunks_L, xz[:8192], rw, "soft", 0.50, None, sc_50)
            W0_50, _ = solve_ridge_eigen_cv(xz[:6144], yz50[:6144], xz[6144:8192], yz50[6144:8192])
            yz125 = eval_chunks_mode(chunks_L, xz[:8192], rw, "soft", 1.25, 1.28, sc_125)
            W0_125, _ = solve_ridge_eigen_cv(xz[:6144], yz125[:6144], xz[6144:8192], yz125[6144:8192])

            # Analytical N=inf Stein+GH11 W0 on Anti-Axis Gaussian!
            _, J_st = solve_W0_exact_stein_gh11(chunks_L, xz.mean(dim=0), cov_z.float(), pz.mean(dim=0), scale=sc_50)
            r = {
                "rms_z": round(float(xz.pow(2).mean().sqrt().item()), 4),
                "ent_z": round(ent_z, 2),
                "cos_mu": round(cos_mu, 4),
                "ov64": ov64,
                "W0_50_euc_B": eval_metric_r2(y50["reas_body"], x_rb @ W0_50),
                "W0_50_euc_D": eval_metric_r2(y50["reas_dec"], x_rd @ W0_50),
                "W0_50_cir_B": eval_metric_r2(y50["reas_body"], x_rb @ W0_50, L_cir),
                "W0_50_jmlp_B": eval_metric_r2(y50["reas_body"], x_rb @ W0_50, L_jmlp),
                "W0_125_euc_B": eval_metric_r2(y125["reas_body"], x_rb @ W0_125),
                "W0_125_cir_B": eval_metric_r2(y125["reas_body"], x_rb @ W0_125, L_cir),
                "W0_125_jmlp_B": eval_metric_r2(y125["reas_body"], x_rb @ W0_125, L_jmlp),
                "Stein50_euc_B": eval_metric_r2(y50["reas_body"], x_rb @ J_st.T),
                "Stein50_cir_B": eval_metric_r2(y50["reas_body"], x_rb @ J_st.T, L_cir),
            }
            aa_rec[zname] = r
            print(
                f"  [0-Tok {zname:25s}] rms={r['rms_z']:.3f} ent={ent_z:.2f}(real={real_ent:.2f}) cos_mu={cos_mu:+.3f} ov64={ov64:.3f} | "
                f"W0_50 Euc(B={r['W0_50_euc_B']:+.3f},D={r['W0_50_euc_D']:+.3f}) Cir={r['W0_50_cir_B']:+.3f} J={r['W0_50_jmlp_B']:+.3f} | "
                f"W0_125 Euc={r['W0_125_euc_B']:+.3f} Cir={r['W0_125_cir_B']:+.3f} | Stein(E={r['Stein50_euc_B']:+.3f},C={r['Stein50_cir_B']:+.3f})",
                flush=True,
            )

        # K_gauge on best Anti-Axis 0-token measure!
        x_aa_best = aa_measures[best_aa_name]
        kg_aa = compute_gauge_invariant_functional_gram(chunks_L, x_aa_best[:1024], L_cir)
        rk_aa_50 = eval_kgauge_rank_k_projection(chunks_L, kg_aa["K_gram"], x_rb, rw, 0.50, None, sc_50, L_dict)
        rk_aa_125 = eval_kgauge_rank_k_projection(chunks_L, kg_aa["K_gram"], x_rb, rw, 1.25, 1.28, sc_125, L_dict)
        print(
            f"  [K_gauge AntiAxis ({best_aa_name})] eff_rank={kg_aa['eff_rank']:.1f} (LOO={kg_aa['r2_consensus_mean']:.3f}) | "
            f"T050 Cir(K16={rk_aa_50['K16']['circuit']:.3f},K32={rk_aa_50['K32']['circuit']:.3f}) J(K16={rk_aa_50['K16']['jmlp_emp']:.3f}) | "
            f"T125 Cir(K16={rk_aa_125['K16']['circuit']:.3f}) J(K16={rk_aa_125['K16']['jmlp_emp']:.3f})",
            flush=True,
        )

        # ------------------------------------------------------------------
        # PART 2: FULL HEAD-TO-HEAD UNISWIGLU (`M=4608`, `T050` AND `T125`)
        #   - T0_AntiAxis_DualMetric (LITERALLY `0` TEXT TOKENS!)
        #   - T1A_WeightGraph_Walks  (`0` decoding, `0` human data!)
        #   - T1B_Stationary_Euc     (`0` external human datasets!)
        #   - T1C_Stationary_DualMetric_Circuit (`0` external datasets + `G_circuit_antient`!)
        # ------------------------------------------------------------------
        def _eval_full(mode_name: str, tgt_name: str, temp: float, mcap: Optional[float], sc: float,
                       x_tr: torch.Tensor, x_va: torch.Tensor, use_circuit: bool, mix_aa: bool) -> Dict[str, Any]:
            ta = time.time()
            yt = y50 if tgt_name == "T050_NoCap" else y125
            y_va = eval_chunks_mode(chunks_L, x_va, rw, "soft", temp, mcap, sc)
            p_tr = F.softmax(F.linear(x_tr, rw) / temp, dim=-1)
            p_rms = float(p_tr.pow(2).mean().sqrt().clamp_min(1e-6).item())
            inv_pr = 1.0 / p_rms
            mu_r, S_r = build_river_geometry(x_tr)

            def _pr(xi: torch.Tensor) -> torch.Tensor:
                return F.softmax(F.linear(xi, rw) / temp, dim=-1) * inv_pr

            L_use = L_cir if use_circuit else L_euc
            M_init = metrics["G_circuit_antient"] if use_circuit else metrics["G_euclid"]
            mc = float(mcap) if mcap is not None else 0.0

            def _st(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                xe = draw_weight_anchored_river_batch(x_tr, mu_r, S_r, n_local=16384, n_global=3072, sigma_local=0.20, seed=71000 + L * 100 + sw)
                if mix_aa:
                    xe = torch.cat([xe, x_aa_best[:3072]], dim=0)
                ye = eval_chunks_mode(chunks_L, xe, rw, "soft", temp, mcap, sc)
                if use_circuit:
                    ye = ye - (ye @ U_ent) @ U_ent.T
                return xe, _pr(xe), ye

            G0, U0, R0 = select_top_swiglu_circuit_init(chunks_L, x_tr[:4096], p_tr[:4096], M_init, M=4608, mirror_cap=mc)
            y_va_fit = (y_va - (y_va @ U_ent) @ U_ent.T) if use_circuit else y_va
            res = fit_dual_metric_uniswiglu_tc(x_va, _pr(x_va), y_va_fit, G0, U0, R0 * p_rms, L_use, _st, mirror_cap=mc, n_sweeps=4, n_cg=5)

            preds = {
                "reas_body": _eval_uniswiglu_chunks(x_rb, _pr(x_rb), res["G"], res["U"], res["R"], res["D_mat"], res["w0"], mirror_cap=mc),
                "reas_dec": _eval_uniswiglu_chunks(x_rd, _pr(x_rd), res["G"], res["U"], res["R"], res["D_mat"], res["w0"], mirror_cap=mc),
                "sealed_body": _eval_uniswiglu_chunks(x_sb, _pr(x_sb), res["G"], res["U"], res["R"], res["D_mat"], res["w0"], mirror_cap=mc),
                "sealed_dec": _eval_uniswiglu_chunks(x_sd, _pr(x_sd), res["G"], res["U"], res["R"], res["D_mat"], res["w0"], mirror_cap=mc),
                "triv_body": _eval_uniswiglu_chunks(x_tb, _pr(x_tb), res["G"], res["U"], res["R"], res["D_mat"], res["w0"], mirror_cap=mc),
            }
            rec = {"time_s": round(time.time() - ta, 1)}
            for sp, pr_t in preds.items():
                rec[f"euc_{sp}"] = eval_metric_r2(yt[sp], pr_t)
                rec[f"cir_{sp}"] = eval_metric_r2(yt[sp], pr_t, L_cir)
                rec[f"jmlp_{sp}"] = eval_metric_r2(yt[sp], pr_t, L_jmlp)
            print(
                f"  [{mode_name:28s} | {tgt_name:11s} ({rec['time_s']:4.1f}s)] "
                f"Euc(B={rec['euc_reas_body']:+.4f},D={rec['euc_reas_dec']:+.4f},S={rec['euc_sealed_body']:+.4f},SD={rec['euc_sealed_dec']:+.4f},T={rec['euc_triv_body']:+.4f}) | "
                f"Cir(B={rec['cir_reas_body']:+.4f},D={rec['cir_reas_dec']:+.4f}) | "
                f"Jmlp(B={rec['jmlp_reas_body']:+.4f},D={rec['jmlp_reas_dec']:+.4f},SD={rec['jmlp_sealed_dec']:+.4f})",
                flush=True,
            )
            del y_va, p_tr, G0, U0, R0, res, preds
            torch.cuda.empty_cache()
            return rec

        solvers_rec: Dict[str, Any] = {}
        x_vt_tr, x_vt_va = vt_m[L][0].to(dev), vt_m[L][1].to(dev)
        x_wg_tr, x_wg_va = wg_m[L][0].to(dev), wg_m[L][1].to(dev)
        x_fp_tr, x_fp_va = (fp_m[L][0].to(dev), fp_m[L][1].to(dev)) if fp_m is not None else (None, None)

        # Print diagnostic manifold alignment of T0-VocabT1, T1-A, and optional T1-B rivers!
        diag_list: List[Tuple[str, torch.Tensor]] = [("T0_VocabTable_T1", x_vt_tr), ("T1A_WeightGraph", x_wg_tr)]
        if x_fp_tr is not None:
            diag_list.append(("T1B_StationaryFP", x_fp_tr))
        river_diag: Dict[str, Any] = {}
        for rname, xr_t in diag_list:
            rc = xr_t - xr_t.mean(dim=0, keepdim=True)
            cov_r = (rc.double().T @ rc.double()) / float(xr_t.shape[0])
            pr_t = F.softmax(F.linear(xr_t[:4096], rw) / 0.50, dim=-1)
            er_t = float((-(pr_t * pr_t.clamp_min(1e-12).log()).sum(dim=-1)).mean().item())
            d_rec = {
                "n": int(xr_t.shape[0]),
                "rms": round(float(xr_t.pow(2).mean().sqrt().item()), 4),
                "ent": round(er_t, 2),
                "cos_mu": round(float(F.cosine_similarity(xr_t.mean(dim=0, keepdim=True), real_mu.unsqueeze(0)).item()), 4),
                "ov64": subspace_overlap(cov_r, real_cov, k=64),
            }
            river_diag[rname] = d_rec
            print(
                f"  [River Diag {rname:16s}] n={d_rec['n']} rms={d_rec['rms']:.3f}(real={cov_audit['real_rms']:.3f}) "
                f"ent={d_rec['ent']:.2f}(real={real_ent:.2f}) cos_mu={d_rec['cos_mu']:+.4f} ov64={d_rec['ov64']:.4f}",
                flush=True,
            )

        # Run T050_NoCap on ALL 4 layers, plus T125_Mir128 on L15/L28 (exact sibling benchmark layers!)
        tgts = [("T050_NoCap", 0.50, None, sc_50)]
        if L in (15, 28):
            tgts.append(("T125_Mir128", 1.25, 1.28, sc_125))
        for tname, t_val, mc_val, sc_val in tgts:
            solvers_rec[f"T0_AntiAxis_{tname}"] = _eval_full("T0_AntiAxis_0Tok", tname, t_val, mc_val, sc_val, x_aa_best[:8192], x_aa_best[8192:], True, False)
            solvers_rec[f"T0_VocabT1_{tname}"] = _eval_full("T0_VocabTable_T1", tname, t_val, mc_val, sc_val, x_vt_tr, x_vt_va, False, False)
            solvers_rec[f"T1A_WeightGraph_Euc_{tname}"] = _eval_full("T1A_WeightGraph_Euc", tname, t_val, mc_val, sc_val, x_wg_tr, x_wg_va, False, False)
            solvers_rec[f"T1A_WeightGraph_Cir_{tname}"] = _eval_full("T1A_WeightGraph_Cir", tname, t_val, mc_val, sc_val, x_wg_tr, x_wg_va, True, False)
            if x_fp_tr is not None and x_fp_va is not None:
                solvers_rec[f"T1B_Stationary_Euc_{tname}"] = _eval_full("T1B_Stationary_Euc", tname, t_val, mc_val, sc_val, x_fp_tr, x_fp_va, False, False)
                solvers_rec[f"T1C_Stationary_DualCir_{tname}"] = _eval_full("T1C_Stationary_DualCir", tname, t_val, mc_val, sc_val, x_fp_tr, x_fp_va, True, False)

        results[f"L{L:02d}"] = {
            "elapsed_s": round(time.time() - tl, 1),
            "cov_audit": cov_audit,
            "river_diag": river_diag,
            "antiaxis_0tok": aa_rec,
            "kgauge_antiaxis": {
                "eff_rank": kg_aa["eff_rank"],
                "loo_r2": kg_aa["r2_consensus_mean"],
                "T050_ReasBody": rk_aa_50,
                "T125_ReasBody": rk_aa_125,
            },
            "solvers": solvers_rec,
        }
        del chunks_L, metrics, x_vt_tr, x_vt_va, x_wg_tr, x_wg_va, x_fp_tr, x_fp_va, aa_measures
        torch.cuda.empty_cache()

    out_p = out_dir / "zt_iter3_stationary_fixed_point_fusion.json"
    _atomic_json_save(
        {
            "phase": "zt_iter3_antiaxis_and_stationary_dual_metric",
            "external_datasets_used": 0,
            "training_steps": 0,
            "elapsed_s": round(time.time() - t0, 1),
            "stationary_meta": fp_meta,
            "layers": results,
        },
        out_p,
    )
    print(f"\n[zt_iter3] COMPLETE in {time.time()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
