#!/usr/bin/env python3
"""ZT-Iter 6: `loss_mask=1` Clean Assistant-Mode Stationary Fixed Point (`0` Human Datasets!) + Boundary-Augmented Subspace-SwiGLU vs Full-Rank Exact-Prune vs UniSwiGLU (`< 2.95B` Bakeoff!).

Built directly on ZT-Iter 5's two landmark discoveries:
  1. **Discovery A (`5B PurePrune` `0`-Token Breakthrough):**
     Selecting `16,384` pretrained SwiGLU neurons via our `0`-token Anti-Axis Law ALREADY BEAT `109,000`
     human text tokens (`Iter 33`) on `L28` with ZERO fitting (`ReasBody J=+0.559 vs +0.492`,
     `ReasDec J=+0.553 vs -0.144`!), while `T1B_FP` hit `L15 ReasDec J=+0.979` & `L20 ReasBody J=+0.750`!
  2. **Discovery B (`5A` Subspace Ceiling & The `loss_mask=0` Dreaming Fix):**
     Real reasoning lives inside a `256–384`-D subspace (`Oracle r=384`: `0.91–0.96` across all 4 layers!),
     PLUS a small dedicated `~16`-D `</think>\\n\\n` decision-boundary subspace!
     ZT-Iter 4's dreaming only reached `ov64 = 0.11` because `<|im_start|>user\\n` sits in SFT `loss_mask = 0`
     (garbled `"榜 eekahomodularstundgran.md"`). Dreaming directly in **`loss_mask = 1` Assistant Mode**
     (`<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n<1-token-starter>`) produces 100% clean, coherent,
     native Qwen4 reasoning trajectories + exact `</think>\\n\\n` boundary tokens with `0` human datasets!

Evaluates FOUR `< 2.95B` architectures head-to-head across `L in (4, 15, 20, 28)` (`T050_NoCap` & `T125_Mir128`):
  - **Arch A (`SubSwiGLU_M16384_r256`, `2.78B`):** `16,384` pretrained router-gated neurons in boundary-augmented `r=256`.
  - **Arch B (`SubSwiGLU_M14336_r384x256`, `2.88B`):** `14,336` pretrained router-gated neurons in `r_in=384, r_out=256`.
  - **Arch C (`FullRank_ExactPrune_M3328`, `2.89B`):** `3,328` FULL-RANK `2048`-D pretrained router-gated neurons (0 subspace loss!) + `W_0` + `D_refit`.
  - **Arch D (`UniSwiGLU_M4608`):** Standard `UniSwiGLU` on Clean Assistant-Mode FP (direct comparison vs sibling `Iter 32/33`!).
"""
from __future__ import annotations

import argparse
import gc
import re
import sys
import time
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

from frontier_smooth_oracle_xray import _dequant_chunks, eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import NF4MoEGPU, Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from smooth_core_frontier_xray import capped_silu, solve_ridge_eigen_cv  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from weight_anchored_uniswiglu_and_block_router_xray import (  # noqa: E402
    _eval_uniswiglu_chunks,
    build_river_geometry,
    draw_weight_anchored_river_batch,
)
from zt_engine_utils import load_engine_adaptive  # noqa: E402
from zt_iter1_dual_metric_physics_xray import (  # noqa: E402
    build_circuit_metrics,
    eval_metric_r2,
    metric_sqrt,
    subspace_overlap,
)
from zt_iter2_router_tilted_gauge_solver import (  # noqa: E402
    fit_dual_metric_uniswiglu_tc,
    select_top_swiglu_circuit_init,
)
from zt_iter3_stationary_fixed_point_fusion import (  # noqa: E402
    STRICT_AUDIT_ENTITIES,
    build_antiaxis_geometry_and_audit,
)
from zt_iter5_1000x_subspace_swiglu_xray import (  # noqa: E402
    eval_subspace_projected_moe,
    fit_factorized_subspace_swiglu_d_only,
    score_pretrained_neurons_0tok,
    top_k_eigh_basis,
)

ASST_FP_CACHE = Path("/content/cache/zt_asst_fp_v3.pt")
ASST_FP_MIN_CACHE = Path("/content/cache/zt_asst_fp_v3_min_4L.pt")

# Minimal generic 1-token English/code discourse starters inside `loss_mask=1` Assistant mode (0 external data, 0 puzzles!)
ASSISTANT_STARTERS: List[str] = [
    "Let", "First", "Step", "Here", "To", "Suppose", "Given", "If",
    "We", "The", "In", "Consider", "A", "def", "For", "When",
    "Note", "Because", "Next", "Now", "Since", "Then", "From", "Using",
    "Look", "Start", "Check", "Compare", "Assume", "Notice", "Yes", "No",
]


@torch.no_grad()
def build_or_load_clean_assistant_fp(
    engine: Qwen4JSpaceEngine,
    cache_path: Path = ASST_FP_CACHE,
    n_seqs: int = 48,
    gen_len: int = 88,
    rep_penalty: float = 1.12,
    seed: int = 602026,
) -> Dict[str, Any]:
    """Generate `n_seqs x gen_len` 100% `loss_mask=1` clean Assistant-mode stationary trajectories in ONE single batch!"""
    if cache_path.exists():
        data = torch.load(str(cache_path), map_location="cpu", weights_only=False)
        if int(data["ids"].shape[0]) >= n_seqs:
            print(f"[zt_iter6 AsstFP] Loaded cached Clean Assistant FP ({data['ids'].shape}) from {cache_path}!", flush=True)
            return data

    t0 = time.time()
    dev = engine.device
    tok = engine.tokenizer
    # Pure Qwen4 native assistant header (includes exact `</think>\n\n` boundary!) + 1 single generic starter!
    base_hdr = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    base_ids = tok.encode(base_hdr, add_special_tokens=False)
    target_len = len(base_ids) + 1

    exact_prompts: List[List[int]] = []
    for w in ASSISTANT_STARTERS:
        pids = tok.encode(base_hdr + w, add_special_tokens=False)
        if len(pids) == target_len:
            exact_prompts.append(pids)
    assert len(exact_prompts) >= 16, f"Expected >= 16 exact-len assistant starters, got {len(exact_prompts)}"

    batch_p = [exact_prompts[i % len(exact_prompts)] for i in range(n_seqs)]
    cur_p = torch.tensor(batch_p, dtype=torch.long, device=dev)  # [n_seqs, target_len]
    plen = int(cur_p.shape[1])

    # Suppress CJK drift cleanly (pure unicode range, 0 external text!)
    vocab = tok.get_vocab()
    cjk_ids = [tid for s, tid in vocab.items() if tid < engine.V and any(0x4E00 <= ord(c) <= 0x9FFF for c in s)]
    cjk_mask = torch.zeros((engine.V,), dtype=torch.bool, device=dev)
    if cjk_ids:
        cjk_mask[torch.tensor(cjk_ids, dtype=torch.long, device=dev)] = True

    gen_rng = torch.Generator(device=dev).manual_seed(seed)
    cache = DynamicCache(config=engine.text_cfg)
    am = torch.ones((n_seqs, plen), dtype=torch.long, device=dev)
    seq_buf = cur_p.clone()

    print(
        f"[zt_iter6 AsstFP] Single-batch loss_mask=1 Assistant dreaming {n_seqs}x{gen_len} (exact plen={plen}, {len(exact_prompts)} starters, 0 padding!)...",
        flush=True,
    )
    res = engine.forward_with_editor(cur_p, attention_mask=am, cache=cache)
    logits = res["logits"][:, -1, :].float()
    del res

    for step in range(gen_len):
        logits = logits.masked_fill(cjk_mask.unsqueeze(0), -1e4)
        if rep_penalty > 1.0 and seq_buf.shape[1] > plen:
            recent = seq_buf[:, max(plen, seq_buf.shape[1] - 32) :]
            gathered = logits.gather(1, recent)
            pen = torch.where(gathered > 0.0, gathered / rep_penalty, gathered * rep_penalty)
            logits.scatter_(1, recent, pen)

        probs = F.softmax(logits / 0.85, dim=-1)
        sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
        cs = torch.cumsum(sorted_p, dim=-1)
        mask = (cs - sorted_p) > 0.90
        sorted_p = sorted_p.masked_fill(mask, 0.0)
        sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        draw = torch.multinomial(sorted_p, num_samples=1, generator=gen_rng)
        nxt = sorted_idx.gather(-1, draw)
        seq_buf = torch.cat([seq_buf, nxt], dim=1)
        if (step + 1) % 16 == 0 or step == 0 or (step + 1) == gen_len:
            dt = time.time() - t0
            print(f"  [asst dream] step {step+1:3d}/{gen_len} ({dt:5.1f}s, {(step+1)/max(dt,1e-3):.2f} steps/s, {n_seqs*(step+1)/max(dt,1e-3):.0f} tok/s)", flush=True)
        if step + 1 >= gen_len:
            break
        p2 = seq_buf[:, -3:-1].contiguous() if seq_buf.shape[1] >= 3 else seq_buf[:, -2:].contiguous()
        am = torch.ones((n_seqs, seq_buf.shape[1]), dtype=torch.long, device=dev)
        res = engine.forward_with_editor(nxt, attention_mask=am, cache=cache, prev_two_ids=p2)
        logits = res["logits"][:, -1, :].float()
        del res

    all_ids = seq_buf.cpu()
    all_am = torch.ones_like(all_ids)
    del cache, seq_buf
    torch.cuda.empty_cache()

    fw_re = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in STRICT_AUDIT_ENTITIES) + r")\b", re.IGNORECASE)
    n_fw = 0
    samples: List[str] = []
    for i in range(n_seqs):
        txt = tok.decode(all_ids[i].tolist(), skip_special_tokens=False)
        if fw_re.search(txt):
            n_fw += 1
        if i < 6:
            samples.append(txt.replace("\n", " | ")[:240])

    data = {
        "ids": all_ids,
        "am": all_am,
        "plen": plen,
        "boundary_idx": len(base_ids) - 1,  # exact index of final `\n\n` after `</think>`!
        "n_tr": int(0.80 * n_seqs),
        "n_va": n_seqs - int(0.80 * n_seqs),
        "n_fw_hits": n_fw,
        "samples": samples,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, str(cache_path))
    print(f"[zt_iter6 AsstFP] Saved {n_seqs}x{all_ids.shape[1]} ({int(all_am.sum()):,} clean asst toks, fw_hits={n_fw}) in {time.time()-t0:.1f}s!", flush=True)
    for k, s in enumerate(samples):
        print(f"  [asst_dream {k}] {s}", flush=True)
    return data


@torch.no_grad()
def build_boundary_augmented_basis(
    x_body: torch.Tensor,
    x_bnd: torch.Tensor,
    r_tot: int,
    r_bnd: int = 16,
) -> torch.Tensor:
    """Orthonormal `[D, r_tot]` basis combining top-`(r_tot - r_bnd)` body SVD + top-`r_bnd` `</think>` boundary SVD!"""
    D = int(x_body.shape[1])
    C_b = (x_body.double().T @ x_body.double())
    V_body = top_k_eigh_basis(C_b, r_tot - r_bnd)  # [D, r_tot - r_bnd]
    # Project boundary states orthogonal to `V_body` and extract top `r_bnd` boundary directions!
    xb_perp = x_bnd.double() - (x_bnd.double() @ V_body.double()) @ V_body.double().T
    C_bnd = xb_perp.T @ xb_perp
    _, vc_bnd = torch.linalg.eigh(0.5 * (C_bnd + C_bnd.T))
    V_bnd = vc_bnd[:, -r_bnd:].float()
    # Exact QR re-orthonormalization
    Q, _ = torch.linalg.qr(torch.cat([V_body, V_bnd], dim=1), mode="reduced")
    return Q[:, :r_tot].contiguous()


@torch.no_grad()
def fit_fullrank_exact_prune_core(
    chunks_L: List[Dict[str, torch.Tensor]],
    keep_mask: torch.Tensor,      # [256, 512] bool (`M = 3,328` -> `2.89B` total!)
    x_tr: torch.Tensor,
    x_va: torch.Tensor,
    rw: torch.Tensor,
    temp: float,
    mcap: Optional[float],
    scale: float,
    x_eval_dict: Dict[str, torch.Tensor],
    y_eval_dict: Dict[str, torch.Tensor],
    L_cir: torch.Tensor,
    L_jmlp: torch.Tensor,
) -> Dict[str, Any]:
    """Full-Rank (`2048`-D, ZERO subspace loss!) Exact-Router-Gated Pruned SwiGLU (`M = 3,328`, `2.89B`) + `W_0` + Dual-Ridge `D_refit`!"""
    t0 = time.time()
    dev = x_tr.device
    D = int(x_tr.shape[1])
    mc = float(mcap) if mcap is not None else 0.0

    idx_ec = torch.nonzero(keep_mask, as_tuple=False)
    e_idx, c_idx = idx_ec[:, 0], idx_ec[:, 1]
    M = int(e_idx.shape[0])
    G_f = torch.empty((M, D), dtype=torch.float32, device=dev)
    U_f = torch.empty((M, D), dtype=torch.float32, device=dev)
    D_init = torch.empty((M, D), dtype=torch.float32, device=dev)
    for ch in chunks_L:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        mk = (e_idx >= e0) & (e_idx < e1)
        if not bool(mk.any().item()):
            continue
        pos = torch.nonzero(mk, as_tuple=False).squeeze(-1)
        le, lc = e_idx[pos] - e0, c_idx[pos]
        G_f[pos] = ch["g_full"][le, lc].float()
        U_f[pos] = ch["u_full"][le, lc].float()
        D_init[pos] = ch["dn_full"][le, :, lc].float() * float(scale)

    def _eval(xi: torch.Tensor, W0: Optional[torch.Tensor], D_mat: torch.Tensor) -> torch.Tensor:
        p = F.softmax(F.linear(xi.float(), rw.float()) / max(float(temp), 1e-4), dim=-1)
        H = capped_silu(xi.float() @ G_f.T, mc) * (xi.float() @ U_f.T) * p[:, e_idx]
        y = H @ D_mat
        if W0 is not None:
            y = y + xi.float() @ W0
        return y

    zf_rec: Dict[str, Any] = {}
    for sp, xe in x_eval_dict.items():
        pr0 = _eval(xe, None, D_init)
        zf_rec[f"euc_{sp}"] = eval_metric_r2(y_eval_dict[sp], pr0)
        zf_rec[f"cir_{sp}"] = eval_metric_r2(y_eval_dict[sp], pr0, L_cir)
        zf_rec[f"jmlp_{sp}"] = eval_metric_r2(y_eval_dict[sp], pr0, L_jmlp)

    y_tr_t = eval_chunks_mode(chunks_L, x_tr, rw, "soft", temp, mcap, scale)
    y_va_t = eval_chunks_mode(chunks_L, x_va, rw, "soft", temp, mcap, scale)
    res_tr = y_tr_t - _eval(x_tr, None, D_init)
    res_va = y_va_t - _eval(x_va, None, D_init)
    W0_res, _ = solve_ridge_eigen_cv(x_tr, res_tr, x_va, res_va)

    # Exact Primal Ridge Cholesky `(H^T H + lam I) Delta_D = H^T (res - x W0_res)` (`[3328, 3328]` takes 0.08s!)
    p_tr = F.softmax(F.linear(x_tr.float(), rw.float()) / max(float(temp), 1e-4), dim=-1)
    H_tr = capped_silu(x_tr.float() @ G_f.T, mc) * (x_tr.float() @ U_f.T) * p_tr[:, e_idx]
    p_va = F.softmax(F.linear(x_va.float(), rw.float()) / max(float(temp), 1e-4), dim=-1)
    H_va = capped_silu(x_va.float() @ G_f.T, mc) * (x_va.float() @ U_f.T) * p_va[:, e_idx]
    rhs = H_tr.double().T @ (res_tr - x_tr @ W0_res).double()
    Gram = H_tr.double().T @ H_tr.double()
    tr_g = float(torch.diagonal(Gram).mean().clamp_min(1e-8).item())
    yv_t = res_va - x_va @ W0_res
    best_err, best_D = 1e30, D_init
    for lam_rel in (0.02, 0.1, 0.5, 2.0, 8.0, 32.0):
        A = Gram + (lam_rel * tr_g) * torch.eye(M, dtype=torch.float64, device=dev)
        try:
            dD = torch.cholesky_solve(rhs, torch.linalg.cholesky(A)).float()
        except RuntimeError:
            continue
        ev = float((yv_t - H_va @ dD).pow(2).mean().item())
        if ev < best_err:
            best_err = ev
            best_D = D_init + dD

    w0_rec, dr_rec = {}, {}
    for sp, xe in x_eval_dict.items():
        pr1 = _eval(xe, W0_res, D_init)
        pr2 = _eval(xe, W0_res, best_D)
        w0_rec[f"euc_{sp}"] = eval_metric_r2(y_eval_dict[sp], pr1)
        w0_rec[f"cir_{sp}"] = eval_metric_r2(y_eval_dict[sp], pr1, L_cir)
        w0_rec[f"jmlp_{sp}"] = eval_metric_r2(y_eval_dict[sp], pr1, L_jmlp)
        dr_rec[f"euc_{sp}"] = eval_metric_r2(y_eval_dict[sp], pr2)
        dr_rec[f"cir_{sp}"] = eval_metric_r2(y_eval_dict[sp], pr2, L_cir)
        dr_rec[f"jmlp_{sp}"] = eval_metric_r2(y_eval_dict[sp], pr2, L_jmlp)

    params_M = (D * D + M * 3 * D) / 1e6
    return {
        "M": M, "params_M_per_L": round(params_M, 2),
        "total_40L_B": round(2.07 + 40.0 * params_M / 1e3, 3),
        "time_s": round(time.time() - t0, 1),
        "zero_fit": zf_rec, "w0_compensated": w0_rec, "w0_plus_d_refit": dr_rec,
    }


def run_smoke_test() -> None:
    set_exact_det_autograd()
    assert len(ASSISTANT_STARTERS) >= 24
    # Verify boundary-augmented QR basis produces exact orthonormal `[D, r_tot]`
    xb = torch.randn(128, 64)
    xd = torch.randn(32, 64)
    Q = build_boundary_augmented_basis(xb, xd, r_tot=24, r_bnd=4)
    assert Q.shape == (64, 24)
    assert float((Q.T @ Q - torch.eye(24)).abs().max().item()) < 1e-5
    print("[zt_iter6 SMOKE PASS — Clean Assistant FP + 4-Arch <2.95B Bakeoff] OK!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    ap.add_argument("--bench_path", type=str, default="/content/cache/zt_fast_4L_bench.pt")
    ap.add_argument("--hc_jmlp_path", type=str, default="/content/cache/zt_hc_and_jmlp_4L.safetensors")
    ap.add_argument("--n_seqs", type=int, default=48)
    ap.add_argument("--gen_len", type=int, default=88)
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bench = torch.load(args.bench_path, map_location="cpu", weights_only=False)
    hc_jmlp_all = load_safetensors(args.hc_jmlp_path, device="cpu")
    target_Ls = bench["target_layers"]
    embed_cov = bench["embed_cov"]
    vocab_geo = bench["vocab_geo"]
    D = int(bench["D"])

    # Stage 1: Dream (or load cached) Clean `loss_mask=1` Assistant-Mode FP + capture `m_in` (body + `</think>` boundary!)
    if ASST_FP_MIN_CACHE.exists():
        cd = torch.load(str(ASST_FP_MIN_CACHE), map_location="cpu", weights_only=False)
        asst_m, asst_bnd, asst_meta = cd["asst_m"], cd["asst_bnd"], cd["asst_meta"]
        print(f"[zt_iter6] Loaded cached Clean Assistant FP m_in from {ASST_FP_MIN_CACHE}!", flush=True)
    else:
        # Leave 13.5 GiB headroom (`~14` NF4 layers GPU-pinned -> ~4.5s/step x 88 = ~6.5 min, 100% OOM-proof for bs=48!)
        engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), device=dev, pin_headroom_gb=15.0)
        asst_riv = build_or_load_clean_assistant_fp(engine, cache_path=ASST_FP_CACHE, n_seqs=int(args.n_seqs), gen_len=int(args.gen_len))
        ids_a, am_a = asst_riv["ids"], asst_riv["am"]
        B = int(ids_a.shape[0])
        n_tr = int(asst_riv["n_tr"])
        b_idx = int(asst_riv["boundary_idx"])
        cap: Dict[int, Dict[str, List[torch.Tensor]]] = {L: {"tr": [], "va": [], "bnd": []} for L in target_Ls}
        tc0 = time.time()
        for i0 in range(0, B, 16):
            i1 = min(i0 + 16, B)
            ro = engine.forward_with_editor(ids_a[i0:i1].to(dev), attention_mask=am_a[i0:i1].to(dev), record_layers=list(target_Ls))
            for L in target_Ls:
                mb = ro["m_in"][L]
                for j in range(i1 - i0):
                    sp = "tr" if (i0 + j) < n_tr else "va"
                    # Skip first 2 sink tokens (`<|im_start|>`, `assistant`), KEEP `</think>\n\n` boundary + all generated tokens!
                    cap[L][sp].append(mb[j, 2:].float().cpu())
                    cap[L]["bnd"].append(mb[j, max(2, b_idx - 2) : b_idx + 2].float().cpu())
            del ro
            torch.cuda.empty_cache()
        asst_m = {L: (torch.cat(cap[L]["tr"], dim=0), torch.cat(cap[L]["va"], dim=0)) for L in target_Ls}
        asst_bnd = {L: torch.cat(cap[L]["bnd"], dim=0) for L in target_Ls}
        asst_meta = {k: v for k, v in asst_riv.items() if k not in ("ids", "am")}
        torch.save({"asst_m": asst_m, "asst_bnd": asst_bnd, "asst_meta": asst_meta}, str(ASST_FP_MIN_CACHE))
        print(f"[zt_iter6] Collected & cached Clean Assistant FP m_in in {time.time()-tc0:.1f}s -> {ASST_FP_MIN_CACHE}", flush=True)
        del engine, asst_riv
        gc.collect()
        torch.cuda.empty_cache()

    nf4_dir = Path(args.cache_dir).parent / "qwen4_nf4_gpu_cache"
    results: Dict[str, Any] = {}

    for L in target_Ls:
        tl = time.time()
        print(f"\n==================== LAYER L{L:02d} — ZT-ITER 6 (CLEAN ASSISTANT FP + 4-ARCH <2.95B BAKEOFF) ====================", flush=True)
        w_L = bench["weights_by_L"][L]
        ev_L = bench["eval_by_L"][L]
        rw = w_L["router_w"].to(dev).float()

        sd_n = load_safetensors(str(nf4_dir / f"moe_nf4_L{L:02d}.safetensors"), device=str(dev))
        moe_L = NF4MoEGPU(sd_n["gu_packed"], sd_n["gu_scales"], sd_n["dn_packed"], sd_n["dn_scales"], group_size=64, top_k=8)
        del sd_n
        chunks_L = _dequant_chunks(moe_L, dev)
        del moe_L

        hc_pfx = f"L{L:02d}."
        hc_L = {k[len(hc_pfx):]: v for k, v in hc_jmlp_all.items() if k.startswith(hc_pfx)}
        J_emp = hc_jmlp_all[f"L{L:02d}.J_mlp"].to(dev).float()
        w_L_m = dict(w_L)
        w_L_m["J_mlp_empirical_readonly"] = J_emp
        metrics = build_circuit_metrics(w_L_m, vocab_geo, dev)
        L_euc = torch.eye(D, dtype=torch.float32, device=dev)
        L_cir = metric_sqrt(metrics["G_circuit_antient"])
        L_jmlp = metric_sqrt(metrics["G_jmlp_emp"])

        x_rb, x_rd = ev_L["x_reas_body"].to(dev).float(), ev_L["x_reas_dec"].to(dev).float()
        x_tb = ev_L["x_triv_body"].to(dev).float()
        x_sb, x_sd = ev_L["x_sealed_body"].to(dev).float(), ev_L["x_sealed_dec"].to(dev).float()
        x_eval = {"reas_body": x_rb, "reas_dec": x_rd, "sealed_body": x_sb, "sealed_dec": x_sd, "triv_body": x_tb}
        x_real_all = torch.cat([x_rb, x_tb], dim=0)
        real_mu = x_real_all.mean(dim=0)
        real_cov = ((x_real_all - real_mu).double().T @ (x_real_all - real_mu).double()) / float(x_real_all.shape[0])

        x_tr, x_va = asst_m[L][0].to(dev), asst_m[L][1].to(dev)
        x_bnd = asst_bnd[L].to(dev)
        xc = x_tr - x_tr.mean(dim=0, keepdim=True)
        cov_tr = (xc.double().T @ xc.double()) / float(x_tr.shape[0])
        p_tr50 = F.softmax(F.linear(x_tr, rw) / 0.50, dim=-1)
        ent_tr = float((-(p_tr50 * p_tr50.clamp_min(1e-12).log()).sum(dim=-1)).mean().item())
        diag = {
            "n_tr": int(x_tr.shape[0]),
            "rms": round(float(x_tr.pow(2).mean().sqrt().item()), 4),
            "real_rms": round(float(x_real_all.pow(2).mean().sqrt().item()), 4),
            "ent": round(ent_tr, 2),
            "cos_mu": round(float(F.cosine_similarity(x_tr.mean(dim=0, keepdim=True), real_mu.unsqueeze(0)).item()), 4),
            "ov64": subspace_overlap(cov_tr, real_cov, k=64),
            "ov128": subspace_overlap(cov_tr, real_cov, k=128),
            "ov256": subspace_overlap(cov_tr, real_cov, k=256),
        }
        print(
            f"  [CleanAsstFP Diag] n={diag['n_tr']} rms={diag['rms']:.3f}(real={diag['real_rms']:.3f}) ent={diag['ent']:.2f} "
            f"cos_mu={diag['cos_mu']:+.4f} ov64={diag['ov64']:.4f} ov128={diag['ov128']:.4f} ov256={diag['ov256']:.4f}",
            flush=True,
        )

        sc_50 = float(ev_L["scales"]["T050_NoCap"])
        sc_125 = float(ev_L["scales"]["T125_Mir128"])
        y50 = {k: ev_L["targets"]["T050_NoCap"][k].to(dev).float() for k in x_eval}
        y125 = {k: ev_L["targets"]["T125_Mir128"][k].to(dev).float() for k in x_eval}

        # Check Boundary-Augmented Subspace Ceiling (`r = 256, 384, 512`)!
        y_tr_50 = eval_chunks_mode(chunks_L, x_tr, rw, "soft", 0.50, None, sc_50)
        y_bnd_50 = eval_chunks_mode(chunks_L, x_bnd, rw, "soft", 0.50, None, sc_50)
        ceil_rec: Dict[str, Any] = {}
        for r in (256, 384, 512):
            Vin = build_boundary_augmented_basis(x_tr, x_bnd, r_tot=r, r_bnd=16)
            Vout = build_boundary_augmented_basis(y_tr_50, y_bnd_50, r_tot=r, r_bnd=16)
            yb = eval_subspace_projected_moe(chunks_L, x_rb, rw, 0.50, None, sc_50, Vin, Vout)
            yd = eval_subspace_projected_moe(chunks_L, x_rd, rw, 0.50, None, sc_50, Vin, Vout)
            ceil_rec[f"r{r}"] = {
                "euc_B": eval_metric_r2(y50["reas_body"], yb),
                "euc_D": eval_metric_r2(y50["reas_dec"], yd),
                "jmlp_B": eval_metric_r2(y50["reas_body"], yb, L_jmlp),
                "jmlp_D": eval_metric_r2(y50["reas_dec"], yd, L_jmlp),
            }
            print(
                f"  [CleanAsst+Bnd Ceiling r={r:3d}] T050 Euc(B={ceil_rec[f'r{r}']['euc_B']:+.3f},D={ceil_rec[f'r{r}']['euc_D']:+.3f}) "
                f"J(B={ceil_rec[f'r{r}']['jmlp_B']:+.3f},D={ceil_rec[f'r{r}']['jmlp_D']:+.3f})",
                flush=True,
            )

        # Build 0-token Anti-Axis + CleanAsstFP combined neuron importance!
        aa_m, _ = build_antiaxis_geometry_and_audit(w_L, hc_L, chunks_L, embed_cov, x_real_all, dev, seed=6600 + L)
        sc_aa = score_pretrained_neurons_0tok(chunks_L, metrics["G_circuit_antient"], aa_m["Z7a_AntiAxis_ReadCov"][:2048], rw, 0.50, None, dev)
        sc_asst50 = score_pretrained_neurons_0tok(chunks_L, None, x_tr[:2048], rw, 0.50, None, dev)
        sc_asst125 = score_pretrained_neurons_0tok(chunks_L, None, x_tr[:2048], rw, 1.25, 1.28, dev)
        sc_comb50 = (sc_asst50 / sc_asst50.mean().clamp_min(1e-12)) + 0.5 * (sc_aa / sc_aa.mean().clamp_min(1e-12))

        def _mask_topM(sc_mat: torch.Tensor, M: int) -> torch.Tensor:
            flat = sc_mat.reshape(-1)
            _, top_i = torch.topk(flat, k=min(int(M), int(flat.numel())))
            mk = torch.zeros_like(flat, dtype=torch.bool)
            mk[top_i] = True
            return mk.view_as(sc_mat)

        # Check pure 2048-D pruning at M=3328 vs M=16384!
        arch_rec: Dict[str, Any] = {}
        Vin256 = build_boundary_augmented_basis(x_tr, x_bnd, r_tot=256, r_bnd=16)
        Vout256 = build_boundary_augmented_basis(y_tr_50, y_bnd_50, r_tot=256, r_bnd=16)
        Vin384 = build_boundary_augmented_basis(x_tr, x_bnd, r_tot=384, r_bnd=16)

        # Arch A & B: Subspace-SwiGLU (< 2.95B) on T050!
        arch_rec["A_SubSwiGLU_M16384_r256_T050"] = fit_factorized_subspace_swiglu_d_only(
            chunks_L, _mask_topM(sc_comb50, 16384), Vin256, Vout256, x_tr, x_va, rw, 0.50, None, sc_50, x_eval, y50, L_cir, L_jmlp
        )
        arch_rec["B_SubSwiGLU_M14336_r384x256_T050"] = fit_factorized_subspace_swiglu_d_only(
            chunks_L, _mask_topM(sc_comb50, 14336), Vin384, Vout256, x_tr, x_va, rw, 0.50, None, sc_50, x_eval, y50, L_cir, L_jmlp
        )
        # Arch C: Full-Rank Exact-Router-Gated Pruned SwiGLU (`M = 3,328`, `2.89B`, ZERO subspace loss!) on BOTH T050 & T125!
        arch_rec["C1_FullRank_ExactPrune_M3328_T050"] = fit_fullrank_exact_prune_core(
            chunks_L, _mask_topM(sc_comb50, 3328), x_tr, x_va, rw, 0.50, None, sc_50, x_eval, y50, L_cir, L_jmlp
        )
        arch_rec["C2_FullRank_ExactPrune_M3328_T125"] = fit_fullrank_exact_prune_core(
            chunks_L, _mask_topM(sc_asst125, 3328), x_tr, x_va, rw, 1.25, 1.28, sc_125, x_eval, y125, L_cir, L_jmlp
        )

        for aname, rec in arch_rec.items():
            zf, dr = rec["zero_fit"], rec["w0_plus_d_refit"]
            print(
                f"  [Arch {aname:33s} ({rec['total_40L_B']:.2f}B, {rec['time_s']:4.1f}s)]\n"
                f"      ZeroFit: Euc(B={zf['euc_reas_body']:+.4f},D={zf['euc_reas_dec']:+.4f},SD={zf['euc_sealed_dec']:+.4f}) | J(B={zf['jmlp_reas_body']:+.4f},D={zf['jmlp_reas_dec']:+.4f})\n"
                f"      +DRefit: Euc(B={dr['euc_reas_body']:+.4f},D={dr['euc_reas_dec']:+.4f},S={dr['euc_sealed_body']:+.4f},SD={dr['euc_sealed_dec']:+.4f},T={dr['euc_triv_body']:+.4f}) | "
                f"Cir(B={dr['cir_reas_body']:+.4f},D={dr['cir_reas_dec']:+.4f}) | J(B={dr['jmlp_reas_body']:+.4f},D={dr['jmlp_reas_dec']:+.4f},SD={dr['jmlp_sealed_dec']:+.4f})",
                flush=True,
            )

        # Arch D: Standard `UniSwiGLU` (`M=4608`) on Clean Assistant-Mode FP (`T050` + `T125` on L15/L28)!
        for tname, temp, mcap, sc, yt in (
            ("T050_NoCap", 0.50, None, sc_50, y50),
            *( [("T125_Mir128", 1.25, 1.28, sc_125, y125)] if L in (15, 28) else [] ),
        ):
            ta = time.time()
            mc = float(mcap) if mcap is not None else 0.0
            y_va_t = eval_chunks_mode(chunks_L, x_va, rw, "soft", temp, mcap, sc)
            p_tr_t = F.softmax(F.linear(x_tr, rw) / temp, dim=-1)
            p_rms = float(p_tr_t.pow(2).mean().sqrt().clamp_min(1e-6).item())
            inv_pr = 1.0 / p_rms
            mu_r, S_r = build_river_geometry(x_tr)

            def _pr(xi: torch.Tensor) -> torch.Tensor:
                return F.softmax(F.linear(xi, rw) / temp, dim=-1) * inv_pr

            def _st(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                xe = draw_weight_anchored_river_batch(x_tr, mu_r, S_r, n_local=16384, n_global=3072, sigma_local=0.18, seed=91000 + L * 100 + sw)
                ye = eval_chunks_mode(chunks_L, xe, rw, "soft", temp, mcap, sc)
                return xe, _pr(xe), ye

            G0, U0, R0 = select_top_swiglu_circuit_init(chunks_L, x_tr[:4096], p_tr_t[:4096], metrics["G_euclid"], M=4608, mirror_cap=mc)
            res = fit_dual_metric_uniswiglu_tc(x_va, _pr(x_va), y_va_t, G0, U0, R0 * p_rms, L_euc, _st, mirror_cap=mc, n_sweeps=5, n_cg=6)
            d_rec = {"time_s": round(time.time() - ta, 1)}
            for sp, xe in x_eval.items():
                pr_t = _eval_uniswiglu_chunks(xe, _pr(xe), res["G"], res["U"], res["R"], res["D_mat"], res["w0"], mirror_cap=mc)
                d_rec[f"euc_{sp}"] = eval_metric_r2(yt[sp], pr_t)
                d_rec[f"cir_{sp}"] = eval_metric_r2(yt[sp], pr_t, L_cir)
                d_rec[f"jmlp_{sp}"] = eval_metric_r2(yt[sp], pr_t, L_jmlp)
            arch_rec[f"D_UniSwiGLU_M4608_{tname}"] = d_rec
            print(
                f"  [Arch D_UniSwiGLU_M4608_{tname:11s} ({d_rec['time_s']:4.1f}s)] "
                f"Euc(B={d_rec['euc_reas_body']:+.4f},D={d_rec['euc_reas_dec']:+.4f},S={d_rec['euc_sealed_body']:+.4f},SD={d_rec['euc_sealed_dec']:+.4f},T={d_rec['euc_triv_body']:+.4f}) | "
                f"Cir(B={d_rec['cir_reas_body']:+.4f},D={d_rec['cir_reas_dec']:+.4f}) | "
                f"J(B={d_rec['jmlp_reas_body']:+.4f},D={d_rec['jmlp_reas_dec']:+.4f},SD={d_rec['jmlp_sealed_dec']:+.4f})",
                flush=True,
            )
            del y_va_t, p_tr_t, G0, U0, R0, res
            torch.cuda.empty_cache()

        results[f"L{L:02d}"] = {
            "elapsed_s": round(time.time() - tl, 1),
            "asst_diag": diag,
            "bnd_subspace_ceiling": ceil_rec,
            "architectures": arch_rec,
        }
        del chunks_L, metrics, aa_m, x_tr, x_va, x_bnd
        torch.cuda.empty_cache()

    out_p = out_dir / "zt_iter6_clean_assistant_fp_and_arch_bakeoff.json"
    _atomic_json_save(
        {
            "phase": "zt_iter6_clean_assistant_fp_and_arch_bakeoff",
            "external_datasets_used": 0,
            "training_steps": 0,
            "elapsed_s": round(time.time() - t0, 1),
            "asst_meta": asst_meta,
            "layers": results,
        },
        out_p,
    )
    print(f"\n[zt_iter6] COMPLETE in {time.time()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
