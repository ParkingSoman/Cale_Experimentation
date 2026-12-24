#!/usr/bin/env python3
"""Phase 1 (v2): Exact 40-Layer Anthropic Jacobian Lens (`J-Lens`) & World-2 J-Space X-Ray.

100% ZERO SGD, ZERO exam/interview/trivia prompt leakage, exact `0.000e+00` determinism (`TF32=False`).
Matches `anthropics/jacobian-lens/jlens/fitting.py` adapted faithfully to Qwen4-35B's `HC=4` streams:

  1. Exact residual-highway Jacobians across ALL 40 layers via all-valid-positions VJP (`skip_first=16`,
     BOS prepended, cotangent summed across all valid target positions `p' >= p` and averaged over source `p`):
       - `J_hc[40, 2048, 8192]`  = E[mean_p sum_{p'>=p} d h_final[p'] / d h_post_L[p]]  (exact 4-stream J-Lens!)
       - `J_mlp[40, 2048, 2048]` = E[mean_p sum_{p'>=p} d h_final[p'] / d m_out_L[p]]   (exact MoE-write J-Lens!)
  2. Convergence Audit: Sweep-0 vs. Sweep-1 cosine at every layer (`J_hc` & `J_mlp`).
  3. J-Lens (`W_U @ J_hc[L] @ h_post_L`) vs. Naive Logit-Lens Readout Check on held-out sentences!
  4. Decisive World-2 Re-Audit in J-Space Coordinates across all 40 layers:
       - Effective rank (`eff_rank`, `r50`, `r80`, `r90`) of `J_hc` and `J_mlp` (Global Workspace band!).
       - Ambient `W_down` vs. J-Space `J_mlp @ W_down` effective rank & cross-expert subspace overlap!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import save_file as save_safetensors

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
MAC_LAB_DIR = LAB_DIR / "local_mac_lab"
BOUNDARY_DIR = THIS_DIR / "boundary"
for _p in (str(THIS_DIR), str(MAC_LAB_DIR), str(BOUNDARY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402


def load_clean_calibration_texts(n_docs: int = 400) -> Tuple[List[str], str]:
    """Load clean fictional prose + procedural Python snippets (zero encyclopedia/exam leakage)."""
    texts: List[str] = []
    source = "synthetic_fallback"
    try:
        from datasets import load_dataset  # type: ignore

        ds = load_dataset("roneneldan/TinyStories", split="validation", streaming=True)
        for row in ds:
            t = str(row.get("text", "")).strip()
            if len(t) >= 300:
                texts.append(t)
            if len(texts) >= int(n_docs * 0.8):
                break
        source = "TinyStories_val+clean_python_proc"
    except Exception as exc:
        print(f"[phase1] TinyStories unavailable ({exc}); using clean procedural stories+code", flush=True)

    rng_names = ["Taro", "Mina", "Kael", "Sora", "Bram", "Lira", "Dax", "Nori"]
    rng_objs = ["crate", "lever", "lantern", "compass", "prism", "wheel", "valve", "pulley"]
    rng_colors = ["amber", "cobalt", "emerald", "crimson", "silver", "ivory", "indigo", "copper"]
    idx = 0
    while len(texts) < n_docs:
        a = rng_names[idx % len(rng_names)]
        b = rng_names[(idx * 3 + 1) % len(rng_names)]
        c = rng_names[(idx * 5 + 2) % len(rng_names)]
        o1 = rng_objs[idx % len(rng_objs)]
        o2 = rng_objs[(idx * 2 + 3) % len(rng_objs)]
        col = rng_colors[idx % len(rng_colors)]
        if idx % 2 == 0:
            texts.append(
                f"In the workshop, {a} placed a {col} {o1} to the left of the small {o2}. "
                f"Before opening the upper hatch, {b} checked whether the pressure gauge stayed below three units. "
                f"Because the inner latch remained shut whenever the outer handle turned clockwise, {c} reversed "
                f"the sequence carefully. First, rotate the brass dial twice; second, slide the metal pin free; "
                f"third, lift the lid slowly and record every reading in the notebook. Later, {a} measured the "
                f"gap with a wooden ruler and noticed the spring had shifted slightly toward the corner."
            )
        else:
            step = (idx % 7) + 2
            lim = (idx % 5) + 4
            texts.append(
                f"def transform_values(items, step={step}, limit={lim}):\n"
                f"    total = 0\n"
                f"    kept = []\n"
                f"    for idx, val in enumerate(items):\n"
                f"        adjusted = (val + step) if (idx % 2 == 0) else (val - 1)\n"
                f"        if adjusted >= limit:\n"
                f"            kept.append(adjusted)\n"
                f"            total += adjusted\n"
                f"    return total, kept\n"
                f"# Verify that empty inputs return zero and an empty list without raising errors.\n"
                f"assert transform_values([]) == (0, [])\n"
            )
        idx += 1
    return texts[:n_docs], source


def build_calibration_windows(
    tokenizer: Any,
    bos_id: int,
    texts: List[str],
    n_windows: int,
    seq_len: int = 80,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack BOS-prefixed clean windows `[n_windows, seq_len]` matching Anthropic's `force_bos=True`."""
    all_chunks: List[List[int]] = []
    body_len = seq_len - 1
    for txt in texts:
        ids = tokenizer.encode(txt, add_special_tokens=False)
        if len(ids) < 40:
            continue
        for start in range(0, max(1, len(ids) - body_len + 1), max(16, body_len // 2)):
            ch = ids[start : start + body_len]
            if len(ch) >= 40:
                all_chunks.append([bos_id] + ch)
    assert len(all_chunks) > 0, "No calibration chunks produced!"

    input_ids = torch.zeros((n_windows, seq_len), dtype=torch.long)
    attn_mask = torch.zeros((n_windows, seq_len), dtype=torch.long)
    for i in range(n_windows):
        ch = all_chunks[i % len(all_chunks)]
        L = min(len(ch), seq_len)
        input_ids[i, :L] = torch.tensor(ch[:L], dtype=torch.long)
        attn_mask[i, :L] = 1
    return input_ids, attn_mask


def make_haar_orthogonal(dim: int, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    g = torch.randn((dim, dim), generator=gen, dtype=torch.float32)
    q, r = torch.linalg.qr(g)
    d = torch.sign(torch.diag(r))
    d[d == 0] = 1.0
    return (q * d.unsqueeze(0)).contiguous()


def spectrum_metrics_from_sv(sv: torch.Tensor) -> Dict[str, Any]:
    e = sv.float() ** 2
    tot = float(e.sum().item())
    if tot <= 1e-12:
        return {"eff_rank": 1.0, "r50": 1, "r80": 1, "r90": 1, "r95": 1, "sv_top5": [0.0], "frob_norm": 0.0}
    p = (e / tot).clamp_min(1e-15)
    ent = float(-(p * p.log()).sum().item())
    eff = float(math.exp(ent))
    cdf = torch.cumsum(p, dim=0)
    return {
        "eff_rank": round(eff, 2),
        "r50": int((cdf < 0.50).sum().item()) + 1,
        "r80": int((cdf < 0.80).sum().item()) + 1,
        "r90": int((cdf < 0.90).sum().item()) + 1,
        "r95": int((cdf < 0.95).sum().item()) + 1,
        "sv_top5": [round(float(x), 4) for x in sv[:5].tolist()],
        "frob_norm": round(math.sqrt(tot), 4),
    }


@torch.no_grad()
def pairwise_subspace_overlap_from_mats(mats: torch.Tensor, r_sub: int = 32, n_sample: int = 48) -> float:
    E, D, C = mats.shape
    step = max(1, E // n_sample)
    idx = list(range(0, E, step))[:n_sample]
    bases: List[torch.Tensor] = []
    for ei in idx:
        u, _, _ = torch.linalg.svd(mats[ei], full_matrices=False)
        bases.append(u[:, :r_sub])
    U = torch.stack(bases, dim=0)
    S = U.shape[0]
    ov_sum = 0.0
    n_pairs = 0
    for i in range(S - 1):
        prods = torch.matmul(U[i].T.unsqueeze(0), U[i + 1 :])
        ov = (prods ** 2).sum(dim=(-2, -1)) / float(r_sub)
        ov_sum += float(ov.sum().item())
        n_pairs += int(ov.numel())
    return round(ov_sum / max(n_pairs, 1), 5)


@torch.no_grad()
def run_jlens_vs_logitlens_check(
    engine: Qwen4JSpaceEngine,
    J_hc_cpu: torch.Tensor,  # [40, D, 4*D] fp32 on CPU
) -> List[Dict[str, Any]]:
    """Verify exact 4-stream J-Lens (`W_U @ J_hc[L] @ h_post_L`) vs. naive `final_mixer` logit lens!"""
    probes = [
        "Fact: The currency used in the country shaped like a boot is the",
        "If every blix is a zorn and no zorn is a krel, then no blix can be a",
        "The wooden box is heavier than the glass jar, and the glass jar is heavier than the feather. The lightest object is the",
        "def add_one(x):\n    return x + 1\n# Calling add_one(5) returns",
    ]
    check_layers = [8, 16, 20, 24, 28, 32, 36, 39]
    W_U = engine.lm_head_weight.float()
    bos = int(engine.text_cfg.bos_token_id)
    rows: List[Dict[str, Any]] = []
    for txt in probes:
        ids = [bos] + engine.tokenizer.encode(txt, add_special_tokens=False)
        t_ids = torch.tensor([ids], dtype=torch.long, device=engine.device)
        am = torch.ones_like(t_ids)
        out = engine.forward_with_editor(t_ids, attention_mask=am, record_layers=check_layers)
        final_logits = out["logits"][0, -1].to(engine.device)
        final_top5 = [engine.tokenizer.decode([i]) for i in torch.topk(final_logits, k=5).indices.tolist()]
        layer_cmp: Dict[str, Any] = {}
        for L in check_layers:
            h_post = out["h_post"][L][0, -1].to(engine.device)  # [4*D]
            # Naive logit lens: pass layer-L 4-stream state straight into final_mixer + lm_head
            naive_h = engine.final_mixer(h_post.to(engine.dtype).view(1, 1, -1))[0, 0].float()
            naive_logits = F.linear(naive_h, W_U)
            naive_top5 = [engine.tokenizer.decode([i]) for i in torch.topk(naive_logits, k=5).indices.tolist()]

            # Exact 4-stream Jacobian lens: J_hc[L] @ h_post -> W_U
            J_L = J_hc_cpu[L].to(engine.device)
            j_h = J_L @ h_post
            jlens_logits = F.linear(j_h, W_U)
            jlens_top5 = [engine.tokenizer.decode([i]) for i in torch.topk(jlens_logits, k=5).indices.tolist()]

            cos_naive = float(F.cosine_similarity(naive_logits.unsqueeze(0), final_logits.unsqueeze(0)).item())
            cos_jlens = float(F.cosine_similarity(jlens_logits.unsqueeze(0), final_logits.unsqueeze(0)).item())
            layer_cmp[f"L{L:02d}"] = {
                "naive_top5": naive_top5,
                "jlens_top5": jlens_top5,
                "logit_cos_naive": round(cos_naive, 4),
                "logit_cos_jlens": round(cos_jlens, 4),
            }
        rows.append({"prompt": txt, "final_top5": final_top5, "layers": layer_cmp})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", type=str, required=True)
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--sweeps", type=int, default=2, help="Number of full 2048-D Haar-orthogonal sweeps")
    ap.add_argument("--batch_size", type=int, default=16, help="Sequences per batched all-valid-pos VJP step")
    ap.add_argument("--seq_len", type=int, default=80, help="BOS-prefixed sequence length (63 valid pos/seq!)")
    ap.add_argument("--skip_first", type=int, default=16)
    ap.add_argument("--n_docs", type=int, default=400)
    ap.add_argument("--xray_stride", type=int, default=2)
    args = ap.parse_args()

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = Qwen4JSpaceEngine(cache_dir=Path(args.cache_dir))
    R, D, HC = engine.R, engine.D, engine.HC
    bos_id = int(engine.text_cfg.bos_token_id)

    # 0. Exact 0.0 determinism check (forward & 40L VJP)
    probe_ids = [bos_id] + engine.tokenizer.encode(
        "Let us verify exact numerical determinism across all forty layers of Qwen4 right now with enough tokens.",
        add_special_tokens=False,
    )
    pt = torch.tensor([probe_ids], dtype=torch.long, device=engine.device)
    am = torch.ones_like(pt)
    l1 = engine.forward_with_editor(pt, attention_mask=am)["logits"]
    l2 = engine.forward_with_editor(pt, attention_mask=am)["logits"]
    det_fwd = float((l1 - l2).abs().max().item())
    print(f"[phase1] Determinism check (forward): max_abs_diff = {det_fwd:.3e}", flush=True)

    u_test = torch.zeros((1, D), device=engine.device)
    u_test[0, 0] = 1.0
    g1_hc, g1_mlp = engine.compute_batch_vjp_all_layers(pt.cpu(), am.cpu(), u_test, skip_first=4)
    g2_hc, g2_mlp = engine.compute_batch_vjp_all_layers(pt.cpu(), am.cpu(), u_test, skip_first=4)
    det_vjp_hc = float((g1_hc - g2_hc).abs().max().item())
    det_vjp_mlp = float((g1_mlp - g2_mlp).abs().max().item())
    print(f"[phase1] Determinism check (40L VJP): hc={det_vjp_hc:.3e}, mlp={det_vjp_mlp:.3e}", flush=True)
    del l1, l2, g1_hc, g1_mlp, g2_hc, g2_mlp
    torch.cuda.empty_cache()

    # 1. Clean BOS-prefixed calibration windows (ZERO exam prompts!)
    texts, corpus_src = load_clean_calibration_texts(n_docs=args.n_docs)
    total_samples = args.sweeps * D
    cal_ids, cal_am = build_calibration_windows(engine.tokenizer, bos_id, texts, n_windows=total_samples, seq_len=args.seq_len)
    n_valid_per_seq = max(1, args.seq_len - args.skip_first - 1)
    print(
        f"[phase1] Calibration: {total_samples} BOS-prefixed windows x {n_valid_per_seq} valid pos/seq "
        f"= {total_samples * n_valid_per_seq:,} valid token positions! (src={corpus_src})",
        flush=True,
    )

    # 2. Accumulate exact 4-stream J_hc [40, D, 4*D] and J_mlp [40, D, D] (all-valid-positions Anthropic estimator!)
    J_hc_sweeps: List[torch.Tensor] = []
    J_mlp_sweeps: List[torch.Tensor] = []
    bs = int(args.batch_size)
    t_vjp = time.time()

    for sw in range(args.sweeps):
        Q = make_haar_orthogonal(D, seed=2000 + sw).to(engine.device)
        # Keep J_hc_acc [40, 2048, 8192] on CPU fp32 (2.68 GB RAM, 0 VRAM!) and accumulate per batch cleanly
        J_hc_acc = torch.zeros((R, D, HC * D), dtype=torch.float32, device="cpu")
        J_mlp_acc = torch.zeros((R, D, D), dtype=torch.float32, device=engine.device)
        base_idx = sw * D

        for i0 in range(0, D, bs):
            i1 = min(i0 + bs, D)
            b_ids = cal_ids[base_idx + i0 : base_idx + i1]
            b_am = cal_am[base_idx + i0 : base_idx + i1]
            u_b = Q[i0:i1]  # [B, D] on GPU

            g_hc, g_mlp = engine.compute_batch_vjp_all_layers(b_ids, b_am, u_b, skip_first=args.skip_first)
            J_mlp_acc += torch.einsum("bd,rbe->rde", u_b, g_mlp)

            # Accumulate J_hc layer-by-layer to keep peak VRAM low (< 26 GB!)
            u_cpu = u_b.cpu()
            g_hc_cpu = g_hc.cpu()
            J_hc_acc += torch.einsum("bd,rbe->rde", u_cpu, g_hc_cpu)
            del g_hc, g_mlp, g_hc_cpu

            step_in_sw = (i0 // bs) + 1
            if step_in_sw % 16 == 0 or i1 == D:
                elapsed = time.time() - t_vjp
                done_steps = sw * math.ceil(D / bs) + step_in_sw
                tot_steps = args.sweeps * math.ceil(D / bs)
                print(
                    f"  [VJP sweep {sw+1}/{args.sweeps}] {i1:4d}/{D} dims ({done_steps}/{tot_steps} steps, "
                    f"{elapsed:.1f}s elapsed, VRAM={torch.cuda.memory_allocated()/1e9:.1f}GB)",
                    flush=True,
                )

        J_hc_sweeps.append(J_hc_acc)
        J_mlp_sweeps.append(J_mlp_acc.cpu())
        del J_mlp_acc, Q
        torch.cuda.empty_cache()

    J_hc_mean = torch.stack(J_hc_sweeps, dim=0).mean(dim=0)    # [40, D, 4*D] fp32 CPU
    J_mlp_mean = torch.stack(J_mlp_sweeps, dim=0).mean(dim=0)  # [40, D, D] fp32 CPU

    sweep_cos_hc: List[float] = []
    sweep_cos_mlp: List[float] = []
    if len(J_hc_sweeps) >= 2:
        for L in range(R):
            c_hc = float(F.cosine_similarity(J_hc_sweeps[0][L].reshape(-1), J_hc_sweeps[1][L].reshape(-1), dim=0).item())
            c_mlp = float(F.cosine_similarity(J_mlp_sweeps[0][L].reshape(-1), J_mlp_sweeps[1][L].reshape(-1), dim=0).item())
            sweep_cos_hc.append(round(c_hc, 4))
            sweep_cos_mlp.append(round(c_mlp, 4))
    del J_hc_sweeps, J_mlp_sweeps
    gc.collect()

    # Save exact fp16 J-Lens on Colab SSD (`J_hc` + `J_mlp`)
    lens_path = out_dir / "j_lens_40L.safetensors"
    save_safetensors(
        {
            "J_hc": J_hc_mean.to(torch.float16).contiguous(),
            "J_mlp": J_mlp_mean.to(torch.float16).contiguous(),
        },
        str(lens_path),
    )
    print(f"[phase1] Saved {lens_path} ({lens_path.stat().st_size / (1024**2):.1f} MiB)", flush=True)

    # 3. Verify J-Lens vs Naive Logit Lens!
    print("[phase1] Running exact 4-stream J-Lens vs. Naive Logit-Lens readout check...", flush=True)
    readout_check = run_jlens_vs_logitlens_check(engine, J_hc_mean)
    for rc in readout_check[:2]:
        print(f"  Prompt: {rc['prompt']!r} -> final={rc['final_top5']}", flush=True)
        for lk in ("L16", "L24", "L32", "L36"):
            lc = rc["layers"][lk]
            print(
                f"    {lk}: jlens_cos={lc['logit_cos_jlens']:+.3f} {lc['jlens_top5'][:4]} | "
                f"naive_cos={lc['logit_cos_naive']:+.3f} {lc['naive_top5'][:4]}",
                flush=True,
            )

    # 4. Decisive 40-Layer J-Space SVD & World-2 (J_mlp @ W_down) X-Ray!
    print("[phase1] Running 40-layer J-Space SVD & World-2 (J_mlp @ W_down) X-Ray...", flush=True)
    layer_reports: List[Dict[str, Any]] = []
    for L in range(R):
        j_hc_L = J_hc_mean[L].to(engine.device)    # [2048, 8192]
        j_mlp_L = J_mlp_mean[L].to(engine.device)  # [2048, 2048]
        sv_hc = torch.linalg.svdvals(j_hc_L)
        sv_mlp = torch.linalg.svdvals(j_mlp_L)
        rep: Dict[str, Any] = {
            "layer": L,
            "layer_type": engine.layers[L].layer_type,
            "J_hc": spectrum_metrics_from_sv(sv_hc),
            "J_mlp": spectrum_metrics_from_sv(sv_mlp),
            "sweep_cos_hc": sweep_cos_hc[L] if sweep_cos_hc else None,
            "sweep_cos_mlp": sweep_cos_mlp[L] if sweep_cos_mlp else None,
        }

        if L % max(1, int(args.xray_stride)) == 0 or L == R - 1:
            with torch.no_grad():
                W_down = engine.moe_nf4[L].dequant_all_down_fp32()  # [256, 2048, 512]
                gram_amb = torch.einsum("edc,efc->df", W_down, W_down)
                eig_amb = torch.linalg.eigvalsh(0.5 * (gram_amb + gram_amb.T)).clamp_min(0.0).flip(0).sqrt()
                amb_spec = spectrum_metrics_from_sv(eig_amb)
                amb_ov = pairwise_subspace_overlap_from_mats(W_down, r_sub=32, n_sample=48)

                JW = torch.einsum("ab,ebc->eac", j_mlp_L, W_down)
                gram_js = torch.einsum("edc,efc->df", JW, JW)
                eig_js = torch.linalg.eigvalsh(0.5 * (gram_js + gram_js.T)).clamp_min(0.0).flip(0).sqrt()
                js_spec = spectrum_metrics_from_sv(eig_js)
                js_ov = pairwise_subspace_overlap_from_mats(JW, r_sub=32, n_sample=48)

                exp_e = (JW ** 2).sum(dim=(-2, -1))
                exp_p = (exp_e / exp_e.sum().clamp_min(1e-12)).clamp_min(1e-15)
                exp_eff_n = float(math.exp(-(exp_p * exp_p.log()).sum().item()))

                rep["world2_ambient_Wdown"] = {
                    "eff_rank": amb_spec["eff_rank"],
                    "r80": amb_spec["r80"],
                    "r90": amb_spec["r90"],
                    "cross_expert_ov32": amb_ov,
                }
                rep["world2_jspace_JWdown"] = {
                    "eff_rank": js_spec["eff_rank"],
                    "r80": js_spec["r80"],
                    "r90": js_spec["r90"],
                    "cross_expert_ov32": js_ov,
                    "overlap_gain_vs_ambient": round(js_ov / max(amb_ov, 1e-6), 2),
                    "expert_j_energy_eff_n": round(exp_eff_n, 2),
                }
                del W_down, JW, gram_amb, gram_js
        del j_hc_L, j_mlp_L
        layer_reports.append(rep)
        if L % 4 == 0 or L == R - 1:
            w2s = ""
            if "world2_jspace_JWdown" in rep:
                a = rep["world2_ambient_Wdown"]
                j = rep["world2_jspace_JWdown"]
                w2s = (
                    f" | Amb_er={a['eff_rank']:.0f} (ov={a['cross_expert_ov32']:.4f}) -> "
                    f"JS_er={j['eff_rank']:.0f} (ov={j['cross_expert_ov32']:.4f}, {j['overlap_gain_vs_ambient']}x!)"
                )
            print(
                f"  L{L:02d} ({rep['layer_type'][:4]}): J_hc_er={rep['J_hc']['eff_rank']:6.1f} "
                f"(sw_hc={rep['sweep_cos_hc']}, sw_mlp={rep['sweep_cos_mlp']}){w2s}",
                flush=True,
            )

    summary = {
        "phase": "phase1_v2_anthropic_4stream_jlens_and_world2_xray",
        "model": "Qwen/Qwen4-35B-A3B (PLE OFF, NF4 MoE + BF16 backbone)",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "determinism": {"fwd_max_abs_diff": det_fwd, "vjp_hc_diff": det_vjp_hc, "vjp_mlp_diff": det_vjp_mlp},
        "calibration": {
            "source": corpus_src,
            "sweeps": args.sweeps,
            "total_windows": total_samples,
            "seq_len": args.seq_len,
            "valid_pos_per_seq": n_valid_per_seq,
            "total_valid_token_positions": total_samples * n_valid_per_seq,
        },
        "mean_sweep_cos_hc": round(sum(sweep_cos_hc) / max(len(sweep_cos_hc), 1), 4) if sweep_cos_hc else None,
        "mean_sweep_cos_mlp": round(sum(sweep_cos_mlp) / max(len(sweep_cos_mlp), 1), 4) if sweep_cos_mlp else None,
        "jlens_readout_check": readout_check,
        "layers": layer_reports,
    }
    out_json = out_dir / "jspace_phase1_lens_audit.json"
    _atomic_json_save(summary, out_json)
    print(f"[phase1] COMPLETE in {summary['elapsed_min']:.2f} min -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
