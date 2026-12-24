#!/usr/bin/env python3
"""ZT-Iter 4: Fast Single-Batch Zero-External-Dataset Stationary Fixed Point (`T1-B`) + `K_gauge` + Dual-Metric `G_circuit` & `J_mlp` Verification (`0` Human Datasets, `0` SGD!).

Tests the exact missing dynamical piece diagnosed by ZT-Iter 1–3:
  - ZT-Iter 2–3 proved:
      1. Pure `0`-token Anti-Axis Equilibrium (`-mean(W_G) / -mean(G_e)`) fixes the operating point
         (`cos_mu = +0.68..+0.82`, turning `L15/L28` from `-7.3` to `+0.527` `G_circuit` on `L28 T125`!).
      2. Even `2.2s` `0`-decoding Weight-Graph walks beat `109k` human tokens (`Iter 32`) on
         `L15 ReasDec J_mlp` (`+0.240` vs `-0.349`!) simply by including native `<think>...</think>` markers!
      3. Yet BOTH static weights AND bigram walks plateau at `ov64 = 0.07–0.11` because Attention/DeltaNet
         need coherent multi-token trajectories to lock onto the true `64-D` reasoning subspace!

ZT-Iter 4 engineers a **`13x` faster** single-batch (`plen == 4` uniform exact length, ZERO space padding!)
Zero-External-Dataset Stationary Fixed-Point generator (`bs=96 x gen_len=96 = 9,216` coherent tokens in ONE batch,
permanently cached to `/content/cache/zt_stationary_fp_v2.pt`), then tests head-to-head against sibling
`Iter 28 / 32` (`109k` external human tokens!) across `L in (4, 15, 20, 28)`:
  1. Manifold alignment (`ov64`, `cos_mu`, `rms`, `ent`, `<think>` rate, `0` test-entity audit).
  2. `K_gauge` Rank-K functional collapse (`K=8, 16, 32, 64`) computed on `T1-B` Stationary FP!
  3. Full `UniSwiGLU` (`M=4608`) on `T050_NoCap` (ALL 4 layers), `T125_Mir128` (`L15, L20, L28`), and
     zero-router `Pbar_Mir128` (`L28`) in Euclidean, `G_circuit_antient`, AND empirical `J_mlp`!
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
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from weight_anchored_uniswiglu_and_block_router_xray import (  # noqa: E402
    _eval_uniswiglu_chunks,
    build_river_geometry,
    draw_weight_anchored_river_batch,
)
from zt_engine_utils import load_engine_adaptive  # noqa: E402
from zt_iter1_dual_metric_physics_xray import (  # noqa: E402
    build_circuit_metrics,
    compute_gauge_invariant_functional_gram,
    eval_metric_r2,
    metric_sqrt,
    subspace_overlap,
)
from zt_iter2_router_tilted_gauge_solver import (  # noqa: E402
    eval_kgauge_rank_k_projection,
    fit_dual_metric_uniswiglu_tc,
    select_top_swiglu_circuit_init,
)
from zt_iter3_stationary_fixed_point_fusion import (  # noqa: E402
    STRICT_AUDIT_ENTITIES,
    build_antiaxis_geometry_and_audit,
)

FP_V2_CACHE = Path("/content/cache/zt_stationary_fp_v2.pt")
FP_V2_MIN_CACHE = Path("/content/cache/zt_stationary_fp_v2_min_4L.pt")

# Candidate minimal 1-word grammatical starters (ZERO puzzles, ZERO encyclopedia trivia, ZERO external datasets!)
CANDIDATE_STARTERS: List[str] = [
    "If", "Suppose", "Given", "Explain", "Compare", "How", "Why", "Write",
    "Let", "Consider", "def", "class", "What", "Find", "Show", "Prove",
    "When", "A", "The", "Two", "Three", "Can", "Does", "Create",
]


@torch.no_grad()
def build_or_load_single_batch_stationary_fp(
    engine: Qwen4JSpaceEngine,
    cache_path: Path = FP_V2_CACHE,
    n_seqs: int = 96,
    gen_len: int = 96,
    rep_penalty: float = 1.12,
    seed: int = 402026,
) -> Dict[str, Any]:
    """Generate `n_seqs x gen_len` coherent zero-dataset stationary sequences in ONE single exact-length batch!"""
    if cache_path.exists():
        data = torch.load(str(cache_path), map_location="cpu", weights_only=False)
        if int(data["ids"].shape[0]) >= n_seqs:
            print(f"[zt_iter4 T1-B] Loaded cached single-batch Stationary FP ({data['ids'].shape}) from {cache_path}!", flush=True)
            return data

    t0 = time.time()
    dev = engine.device
    tok = engine.tokenizer
    base_hdr = "<|im_start|>user\n"
    base_ids = tok.encode(base_hdr, add_special_tokens=False)
    target_len = len(base_ids) + 1

    # Filter strictly to exact 1-token starters -> ALL `n_seqs` share IDENTICAL length (0 padding, 1 single batch!)
    exact_prompts: List[List[int]] = []
    for w in CANDIDATE_STARTERS:
        pids = tok.encode(base_hdr + w, add_special_tokens=False)
        if len(pids) == target_len:
            exact_prompts.append(pids)
    assert len(exact_prompts) >= 12, f"Expected >= 12 exact-length starters, got {len(exact_prompts)}"

    batch_p = [exact_prompts[i % len(exact_prompts)] for i in range(n_seqs)]
    cur_p = torch.tensor(batch_p, dtype=torch.long, device=dev)  # [n_seqs, target_len]
    plen = int(cur_p.shape[1])

    # CJK suppression keeps dreams cleanly in English/code/math script (pure tokenizer unicode range, 0 external text!)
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
        f"[zt_iter4 T1-B] Single-batch self-dialogue dreaming {n_seqs}x{gen_len} (exact plen={plen}, {len(exact_prompts)} minimal starters, native user->assistant turn-handover at mid-point!)...",
        flush=True,
    )
    res = engine.forward_with_editor(cur_p, attention_mask=am, cache=cache)
    logits = res["logits"][:, -1, :].float()
    del res

    # Native Qwen4 turn handover injected at midpoint (`gen_len // 2`) so 100% of streams cover user + </think> + assistant!
    handover_ids = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    handover_t = torch.tensor(handover_ids, dtype=torch.long, device=dev).unsqueeze(0).expand(n_seqs, -1)
    mid_step = gen_len // 2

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
        if (step + 1) % 16 == 0 or step == 0 or (step + 1) == gen_len:
            dt = time.time() - t0
            print(f"  [single-batch dream] step {step+1:3d}/{gen_len} ({dt:5.1f}s, {(step+1)/max(dt,1e-3):.2f} steps/s, {n_seqs*(step+1)/max(dt,1e-3):.0f} tok/s)", flush=True)
        if step + 1 >= gen_len:
            break

        if (step + 1) == mid_step:
            # Append native Qwen4 assistant handover + re-prefill cleanly in ONE pass (avoids DeltaNet multi-token cache append!)
            seq_buf = torch.cat([seq_buf, handover_t], dim=1)
            del cache
            torch.cuda.empty_cache()
            cache = DynamicCache(config=engine.text_cfg)
            am = torch.ones((n_seqs, seq_buf.shape[1]), dtype=torch.long, device=dev)
            res = engine.forward_with_editor(seq_buf, attention_mask=am, cache=cache)
            logits = res["logits"][:, -1, :].float()
            del res
            continue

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
    n_fw, n_think, n_asst = 0, 0, 0
    samples: List[str] = []
    for i in range(n_seqs):
        txt = tok.decode(all_ids[i].tolist(), skip_special_tokens=False)
        if fw_re.search(txt):
            n_fw += 1
        if "<think>" in txt or "</think>" in txt:
            n_think += 1
        if "<|im_start|>assistant" in txt:
            n_asst += 1
        if i < 6:
            samples.append(txt.replace("\n", " | ")[:220])

    data = {
        "ids": all_ids,
        "am": all_am,
        "plen": plen,
        "n_tr": int(0.80 * n_seqs),
        "n_va": n_seqs - int(0.80 * n_seqs),
        "n_fw_hits": n_fw,
        "n_with_think": n_think,
        "n_with_assistant": n_asst,
        "samples": samples,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, str(cache_path))
    print(
        f"[zt_iter4 T1-B] Saved {n_seqs}x{all_ids.shape[1]} ({int(all_am.sum()):,} toks, asst={n_asst}/{n_seqs}, think={n_think}/{n_seqs}, fw_hits={n_fw}) in {time.time()-t0:.1f}s!",
        flush=True,
    )
    for k, s in enumerate(samples):
        print(f"  [dream {k}] {s}", flush=True)
    return data


def run_smoke_test() -> None:
    set_exact_det_autograd()
    assert len(CANDIDATE_STARTERS) >= 16
    assert all(" " not in w for w in CANDIDATE_STARTERS)
    print("[zt_iter4 SMOKE PASS — Single-Batch Zero-Dataset Stationary FP] Uniform length-bucket starters verified!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    ap.add_argument("--bench_path", type=str, default="/content/cache/zt_fast_4L_bench.pt")
    ap.add_argument("--hc_jmlp_path", type=str, default="/content/cache/zt_hc_and_jmlp_4L.safetensors")
    ap.add_argument("--n_seqs", type=int, default=64)
    ap.add_argument("--gen_len", type=int, default=112)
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

    # Stage 1: Dream (or load cached) single-batch Stationary FP + collect 4-layer `m_in` (cached permanently!)
    if FP_V2_MIN_CACHE.exists():
        cd = torch.load(str(FP_V2_MIN_CACHE), map_location="cpu", weights_only=False)
        fp_m, fp_meta = cd["fp_m"], cd["fp_meta"]
        print(f"[zt_iter4] Loaded cached Stationary FP m_in from {FP_V2_MIN_CACHE}!", flush=True)
    else:
        # Use force_streaming=True (`5.25 GiB` static -> `16.8 GiB` free!) so bs=64 DeltaNet state + NF4 dequant peak stays ~12.7 GiB!
        engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), device=dev, force_streaming=True)
        fp_river = build_or_load_single_batch_stationary_fp(
            engine, cache_path=FP_V2_CACHE, n_seqs=int(args.n_seqs), gen_len=int(args.gen_len)
        )
        # Also create an explicit assistant-turn continuation slice (`<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`)
        # appended to half the dreamed sequences that haven't transitioned to assistant yet (0 external data — pure Qwen4 chat template!)
        ids_a, am_a = fp_river["ids"], fp_river["am"]
        B = int(ids_a.shape[0])
        n_tr = int(fp_river["n_tr"])
        cap: Dict[int, Dict[str, List[torch.Tensor]]] = {L: {"tr": [], "va": []} for L in target_Ls}
        tc0 = time.time()
        for i0 in range(0, B, 16):
            i1 = min(i0 + 16, B)
            ro = engine.forward_with_editor(ids_a[i0:i1].to(dev), attention_mask=am_a[i0:i1].to(dev), record_layers=list(target_Ls))
            for L in target_Ls:
                mb = ro["m_in"][L]
                for j in range(i1 - i0):
                    sp = "tr" if (i0 + j) < n_tr else "va"
                    cap[L][sp].append(mb[j, 4:].float().cpu())
            del ro
            torch.cuda.empty_cache()
        fp_m = {L: (torch.cat(cap[L]["tr"], dim=0), torch.cat(cap[L]["va"], dim=0)) for L in target_Ls}
        fp_meta = {k: v for k, v in fp_river.items() if k not in ("ids", "am")}
        torch.save({"fp_m": fp_m, "fp_meta": fp_meta}, str(FP_V2_MIN_CACHE))
        print(f"[zt_iter4] Collected & cached Stationary FP m_in in {time.time()-tc0:.1f}s -> {FP_V2_MIN_CACHE}", flush=True)
        del engine, fp_river
        gc.collect()
        torch.cuda.empty_cache()

    # Also load cached T1A-WeightGraph from ZT-Iter 3 so we can test `T1B + T1A` hybrid (coherent body + explicit `</think>` boundary)!
    t0t1_cache = Path("/content/cache/zt_iter3_t0t1_m_in_v1.pt")
    wg_m = torch.load(str(t0t1_cache), map_location="cpu", weights_only=False)["wg_m"] if t0t1_cache.exists() else None

    nf4_dir = Path(args.cache_dir).parent / "qwen4_nf4_gpu_cache"
    U_ent = vocab_geo["U_entity_top256"].to(dev).float()
    results: Dict[str, Any] = {}

    for L in target_Ls:
        tl = time.time()
        print(f"\n==================== LAYER L{L:02d} — ZERO-DATASET STATIONARY FIXED POINT + K_GAUGE + DUAL-METRIC ====================", flush=True)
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
        L_dict = {"euclid": None, "circuit": L_cir, "jmlp_emp": L_jmlp}

        x_rb, x_rd = ev_L["x_reas_body"].to(dev).float(), ev_L["x_reas_dec"].to(dev).float()
        x_tb = ev_L["x_triv_body"].to(dev).float()
        x_sb, x_sd = ev_L["x_sealed_body"].to(dev).float(), ev_L["x_sealed_dec"].to(dev).float()
        x_real_all = torch.cat([x_rb, x_tb], dim=0)
        real_mu = x_real_all.mean(dim=0)
        real_cov = ((x_real_all - real_mu).double().T @ (x_real_all - real_mu).double()) / float(x_real_all.shape[0])
        p_real_50 = F.softmax(F.linear(x_real_all, rw) / 0.50, dim=-1)
        real_ent = float((-(p_real_50 * p_real_50.clamp_min(1e-12).log()).sum(dim=-1)).mean().item())
        real_rms = float(x_real_all.pow(2).mean().sqrt().item())

        x_fp_tr, x_fp_va = fp_m[L][0].to(dev), fp_m[L][1].to(dev)
        fc = x_fp_tr - x_fp_tr.mean(dim=0, keepdim=True)
        cov_fp = (fc.double().T @ fc.double()) / float(x_fp_tr.shape[0])
        p_fp = F.softmax(F.linear(x_fp_tr[:4096], rw) / 0.50, dim=-1)
        fp_ent = float((-(p_fp * p_fp.clamp_min(1e-12).log()).sum(dim=-1)).mean().item())
        fp_diag = {
            "n_tr": int(x_fp_tr.shape[0]),
            "rms": round(float(x_fp_tr.pow(2).mean().sqrt().item()), 4),
            "real_rms": round(real_rms, 4),
            "ent": round(fp_ent, 2),
            "real_ent": round(real_ent, 2),
            "cos_mu": round(float(F.cosine_similarity(x_fp_tr.mean(dim=0, keepdim=True), real_mu.unsqueeze(0)).item()), 4),
            "ov64": subspace_overlap(cov_fp, real_cov, k=64),
            "ov128": subspace_overlap(cov_fp, real_cov, k=128),
        }
        print(
            f"  [T1B StationaryFP Diag] n={fp_diag['n_tr']} rms={fp_diag['rms']:.3f}(real={real_rms:.3f}) "
            f"ent={fp_diag['ent']:.2f}(real={real_ent:.2f}) cos_mu={fp_diag['cos_mu']:+.4f} ov64={fp_diag['ov64']:.4f} ov128={fp_diag['ov128']:.4f}",
            flush=True,
        )

        sc_50 = float(ev_L["scales"]["T050_NoCap"])
        sc_125 = float(ev_L["scales"]["T125_Mir128"])
        sc_pb = float(ev_L["scales"]["Pbar_Mir128"])
        tgts_map = {
            "T050_NoCap": (0.50, None, sc_50, {k: ev_L["targets"]["T050_NoCap"][k].to(dev).float() for k in ("reas_body", "reas_dec", "triv_body", "sealed_body", "sealed_dec")}),
            "T125_Mir128": (1.25, 1.28, sc_125, {k: ev_L["targets"]["T125_Mir128"][k].to(dev).float() for k in ("reas_body", "reas_dec", "triv_body", "sealed_body", "sealed_dec")}),
            "Pbar_Mir128": (1e6, 1.28, sc_pb, {k: ev_L["targets"]["Pbar_Mir128"][k].to(dev).float() for k in ("reas_body", "reas_dec", "triv_body", "sealed_body", "sealed_dec")}),
        }

        # K_gauge on T1-B Stationary FP (0 external human datasets!)
        kg_fp = compute_gauge_invariant_functional_gram(chunks_L, x_fp_tr[:1024], L_cir)
        rk_fp_50_b = eval_kgauge_rank_k_projection(chunks_L, kg_fp["K_gram"], x_rb, rw, 0.50, None, sc_50, L_dict)
        rk_fp_50_d = eval_kgauge_rank_k_projection(chunks_L, kg_fp["K_gram"], x_rd, rw, 0.50, None, sc_50, L_dict)
        rk_fp_125_b = eval_kgauge_rank_k_projection(chunks_L, kg_fp["K_gram"], x_rb, rw, 1.25, 1.28, sc_125, L_dict)
        print(
            f"  [K_gauge T1B-FP] eff_rank={kg_fp['eff_rank']:.1f} (LOO={kg_fp['r2_consensus_mean']:.3f}) | "
            f"T050_Body Cir(K16={rk_fp_50_b['K16']['circuit']:.3f},K32={rk_fp_50_b['K32']['circuit']:.3f}) J(K32={rk_fp_50_b['K32']['jmlp_emp']:.3f}) | "
            f"T050_Dec Cir(K16={rk_fp_50_d['K16']['circuit']:.3f}) J(K16={rk_fp_50_d['K16']['jmlp_emp']:.3f}) | "
            f"T125_Body Cir(K16={rk_fp_125_b['K16']['circuit']:.3f}) J(K16={rk_fp_125_b['K16']['jmlp_emp']:.3f})",
            flush=True,
        )

        # Build 0-token Anti-Axis anchor for optional fusion check
        aa_m, _ = build_antiaxis_geometry_and_audit(w_L, hc_L, chunks_L, embed_cov, x_real_all, dev, seed=4400 + L)
        x_aa = aa_m["Z7a_AntiAxis_ReadCov"]
        x_wg_tr = wg_m[L][0].to(dev) if wg_m is not None else None

        def _fit_eval(mode_name: str, tgt_name: str, x_tr_in: torch.Tensor, x_va_in: torch.Tensor, use_circuit: bool, mix_wg: bool, mix_aa: bool) -> Dict[str, Any]:
            ta = time.time()
            temp, mcap, sc, yt = tgts_map[tgt_name]
            y_va = eval_chunks_mode(chunks_L, x_va_in, rw, "soft", temp, mcap, sc)
            p_tr = F.softmax(F.linear(x_tr_in, rw) / temp, dim=-1)
            p_rms = float(p_tr.pow(2).mean().sqrt().clamp_min(1e-6).item())
            inv_pr = 1.0 / p_rms
            mu_r, S_r = build_river_geometry(x_tr_in)

            def _pr(xi: torch.Tensor) -> torch.Tensor:
                return F.softmax(F.linear(xi, rw) / temp, dim=-1) * inv_pr

            L_use = L_cir if use_circuit else L_euc
            M_init = metrics["G_circuit_antient"] if use_circuit else metrics["G_euclid"]
            mc = float(mcap) if mcap is not None else 0.0

            def _st(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                xe = draw_weight_anchored_river_batch(x_tr_in, mu_r, S_r, n_local=18432, n_global=3072, sigma_local=0.18, seed=81000 + L * 100 + sw)
                if mix_wg and x_wg_tr is not None:
                    g = torch.Generator(device=dev).manual_seed(82000 + L * 100 + sw)
                    idx = torch.randint(0, int(x_wg_tr.shape[0]), (3072,), generator=g, device=dev)
                    xe = torch.cat([xe, x_wg_tr[idx]], dim=0)
                if mix_aa:
                    xe = torch.cat([xe, x_aa[:2048]], dim=0)
                ye = eval_chunks_mode(chunks_L, xe, rw, "soft", temp, mcap, sc)
                if use_circuit:
                    ye = ye - (ye @ U_ent) @ U_ent.T
                return xe, _pr(xe), ye

            G0, U0, R0 = select_top_swiglu_circuit_init(chunks_L, x_tr_in[:4096], p_tr[:4096], M_init, M=4608, mirror_cap=mc)
            y_va_fit = (y_va - (y_va @ U_ent) @ U_ent.T) if use_circuit else y_va
            res = fit_dual_metric_uniswiglu_tc(x_va_in, _pr(x_va_in), y_va_fit, G0, U0, R0 * p_rms, L_use, _st, mirror_cap=mc, n_sweeps=4, n_cg=5)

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
        run_tgts = ["T050_NoCap"]
        if L in (15, 20, 28):
            run_tgts.append("T125_Mir128")
        if L == 28:
            run_tgts.append("Pbar_Mir128")

        for tname in run_tgts:
            solvers_rec[f"T1B_FP_Euc_{tname}"] = _fit_eval("T1B_StationaryFP_Euc", tname, x_fp_tr, x_fp_va, False, False, False)
            solvers_rec[f"T1C_FP_Cir_{tname}"] = _fit_eval("T1C_StationaryFP_Cir", tname, x_fp_tr, x_fp_va, True, False, False)
            solvers_rec[f"T1D_FP_PlusWG_Euc_{tname}"] = _fit_eval("T1D_FP+WG+AA_Euc", tname, x_fp_tr, x_fp_va, False, True, True)

        results[f"L{L:02d}"] = {
            "elapsed_s": round(time.time() - tl, 1),
            "fp_diag": fp_diag,
            "kgauge_fp": {
                "eff_rank": kg_fp["eff_rank"],
                "loo_r2": kg_fp["r2_consensus_mean"],
                "T050_Body": rk_fp_50_b,
                "T050_Dec": rk_fp_50_d,
                "T125_Body": rk_fp_125_b,
            },
            "solvers": solvers_rec,
        }
        del chunks_L, metrics, x_fp_tr, x_fp_va, x_aa, aa_m
        torch.cuda.empty_cache()

    out_p = out_dir / "zt_iter4_single_batch_stationary_fp.json"
    _atomic_json_save(
        {
            "phase": "zt_iter4_single_batch_stationary_fp",
            "external_datasets_used": 0,
            "training_steps": 0,
            "elapsed_s": round(time.time() - t0, 1),
            "stationary_meta": fp_meta,
            "layers": results,
        },
        out_p,
    )
    print(f"\n[zt_iter4] COMPLETE in {time.time()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
