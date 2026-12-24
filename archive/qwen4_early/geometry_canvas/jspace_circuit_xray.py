#!/usr/bin/env python3
"""Phase 3: Pure Reasoning Circuit X-Ray Under the J-Space Firewall (`jspace_circuit_xray.py`).

100% ZERO SGD, ZERO exam/interview fitting leakage, exact `TF32=False` determinism.
Compares `Raw_35B` vs. `J-Clean_35B` (under the Live Dynamic J-Space Firewall) across ALL 40 layers
to expose the TRUE Reasoning Core geometry and directly measure `< 3B` compressibility:

  1. All-40-Layer Per-Neuron J-Space Attribution (`[40, 256, 512]`):
       - Exact weight write through `J_mlp[L]` into Allowed Reasoning J-Space vs. Banned Encyclopedia J-Space
         (illuminating `L00..L26` where naive `lm_head` was blind!).
       - Next-layer Attention Q/K/V + Router circuit-write alignment.
       - Live J-Clean activation frequency & energy vs. Raw 35B.
  2. Four Decisive `< 3B` Compressibility Metrics (Raw vs. J-Clean):
       - Expert routing concentration (`K_eff` active experts per layer).
       - Output effective rank (`Ambient` vs. `J-Space` projected).
       - Held-out `1`-room dense (`3,545`-neuron/L, `< 2.95B`) exact-SwiGLU closed-form approximation
         accuracy (both ambient cosine and J-Space workspace cosine!).
  3. Saves `jspace_circuit_scores_40L.safetensors` + `jspace_phase3_circuit_xray.json`.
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
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
MAC_LAB_DIR = LAB_DIR / "local_mac_lab"
BOUNDARY_DIR = THIS_DIR / "boundary"
for _p in (str(THIS_DIR), str(MAC_LAB_DIR), str(BOUNDARY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from jspace_firewall import LiveJSpaceFirewall, build_dynamic_context_whitelist, build_jspace_vocab_masks  # noqa: E402
from jspace_lens_builder import load_clean_calibration_texts, spectrum_metrics_from_sv  # noqa: E402
from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from vocab_circuit_xray import partition_qwen4_vocab  # noqa: E402


@torch.no_grad()
def build_vocab_class_gram(W_U: torch.Tensor, token_ids: torch.Tensor, max_tokens: int = 8192) -> torch.Tensor:
    """Build normalized `[D, D]` covariance matrix `E[w_t w_t^T]` for a vocabulary class."""
    ids = token_ids
    if ids.numel() > max_tokens:
        step = max(1, ids.numel() // max_tokens)
        ids = ids[::step][:max_tokens]
    W_sub = F.normalize(W_U.index_select(0, ids.to(W_U.device)).float(), dim=-1)  # [M, D]
    return (W_sub.T @ W_sub) / float(max(W_sub.shape[0], 1))


@torch.no_grad()
def capped_silu(z: torch.Tensor, cap: float = 1.28) -> torch.Tensor:
    s = F.silu(z)
    return torch.where(s > 0.0, cap * torch.tanh(s / cap), s)


@torch.no_grad()
def fit_single_room_diagnostic(
    X_tr: torch.Tensor,      # [N_tr, D]
    Y_tr: torch.Tensor,      # [N_tr, D]
    X_val: torch.Tensor,     # [N_val, D]
    Y_val: torch.Tensor,     # [N_val, D]
    W_g_sel: torch.Tensor,   # [K, D]
    W_u_sel: torch.Tensor,   # [K, D]
    J_mlp_L: torch.Tensor,   # [D, D]
    mirror_cap: float = 1.28,
    ridge: float = 2e-2,
    include_w0_spine: bool = False,
) -> Dict[str, float]:
    """Closed-form `0`-SGD fit of ONE dense `< 2.95B` exact-SwiGLU room (optionally + `W_0` linear spine!)."""
    K_use = 2860 if include_w0_spine else W_g_sel.shape[0]
    Wg = W_g_sel[:K_use]
    Wu = W_u_sel[:K_use]
    Phi_tr = capped_silu(F.linear(X_tr, Wg), mirror_cap) * F.linear(X_tr, Wu)
    Phi_val = capped_silu(F.linear(X_val, Wg), mirror_cap) * F.linear(X_val, Wu)

    if include_w0_spine:
        # Joint closed-form solve for [W_0 (2048), W_down (2860)] -> exact same 21.77M params/layer (<2.95B)!
        # Scale X to match Phi RMS so ridge regularization is balanced across linear + nonlinear blocks!
        x_scale = float(Phi_tr.pow(2).mean().sqrt().item() / X_tr.pow(2).mean().sqrt().clamp_min(1e-6).item())
        F_tr = torch.cat([X_tr * x_scale, Phi_tr], dim=-1)
        F_val = torch.cat([X_val * x_scale, Phi_val], dim=-1)
    else:
        F_tr, F_val = Phi_tr, Phi_val

    G = F_tr.T @ F_tr
    tr_scale = float(G.diagonal().mean().item())
    lam = max(ridge * tr_scale, 1e-4)
    G.diagonal().add_(lam)
    W_all = torch.linalg.solve(G, F_tr.T @ Y_tr)

    Y_pred = F_val @ W_all
    amb_cos = float(F.cosine_similarity(Y_pred, Y_val, dim=-1).mean().item())
    amb_r2 = float(1.0 - (Y_pred - Y_val).pow(2).sum().item() / Y_val.pow(2).sum().clamp_min(1e-12).item())

    JY_pred = Y_pred @ J_mlp_L.T
    JY_val = Y_val @ J_mlp_L.T
    js_cos = float(F.cosine_similarity(JY_pred, JY_val, dim=-1).mean().item())
    js_r2 = float(1.0 - (JY_pred - JY_val).pow(2).sum().item() / JY_val.pow(2).sum().clamp_min(1e-12).item())

    return {
        "amb_val_cos": round(amb_cos, 4),
        "amb_val_r2": round(amb_r2, 4),
        "jspace_val_cos": round(js_cos, 4),
        "jspace_val_r2": round(js_r2, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", type=str, required=True)
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--lens_path", type=str, required=True)
    ap.add_argument("--n_seqs", type=int, default=64, help="Clean generic reasoning/code sequences for X-ray")
    ap.add_argument("--seq_len", type=int, default=128)
    ap.add_argument("--workspace_start", type=int, default=26)
    ap.add_argument("--workspace_end", type=int, default=39)
    ap.add_argument("--single_room_k", type=int, default=3545)
    ap.add_argument("--fit_stride", type=int, default=4, help="Run 1-room closed-form fit diagnostic every N layers")
    args = ap.parse_args()

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = Qwen4JSpaceEngine(cache_dir=Path(args.cache_dir))
    R, D = engine.R, engine.D
    lens_sd = load_safetensors(args.lens_path, device=str(engine.device))
    J_hc = lens_sd["J_hc"]
    J_mlp = lens_sd["J_mlp"].float()
    W_U = engine.lm_head_weight  # bf16 (zero extra VRAM!)

    vm = build_jspace_vocab_masks(engine.tokenizer, engine.V)
    part = partition_qwen4_vocab(engine.tokenizer, engine.V)
    allow_ids = torch.cat([part["classes"]["struct_logic_op"], part["classes"]["core_verbs"]], dim=0)
    ban_ids = vm["pure_mask"].nonzero(as_tuple=False).squeeze(1)

    print("[phase3] Building J-Space Allowed vs. Banned class Gramians...", flush=True)
    G_allow = build_vocab_class_gram(W_U, allow_ids, max_tokens=8192)  # [D, D]
    G_ban = build_vocab_class_gram(W_U, ban_ids, max_tokens=8192)      # [D, D]

    # 1. Clean trajectories (encyclopedia-free reasoning/stories/code; ZERO exam prompts!)
    texts, src = load_clean_calibration_texts(n_docs=max(args.n_seqs * 2, 160))
    seqs: List[Tuple[str, List[int]]] = []
    for txt in texts:
        ids = engine.tokenizer.encode(txt, add_special_tokens=False)[: args.seq_len]
        if len(ids) >= 64:
            seqs.append((txt, ids))
        if len(seqs) >= args.n_seqs:
            break
    print(f"[phase3] Collected {len(seqs)} clean trajectories (src={src}, len<={args.seq_len})", flush=True)

    ws_layers = list(range(int(args.workspace_start), int(args.workspace_end) + 1))
    fw_strict = LiveJSpaceFirewall(
        J_hc, W_U, vm["pure_mask"].to(engine.device), vm["id_to_str"], ws_layers,
        global_top_m=32, max_project_k=12, beta=1.0, steer_search_alpha=0.0,
        non_ascii_mask=None, edit_last_token_only=False,
    )

    # 2. Collect Raw vs. J-Clean states & routing across all 40 layers
    print("[phase3] Running Raw vs. J-Clean trajectories across all 40 layers...", flush=True)
    all_layers = list(range(R))
    raw_m_in: List[List[torch.Tensor]] = [[] for _ in range(R)]
    raw_moe_out: List[List[torch.Tensor]] = [[] for _ in range(R)]
    jc_m_in: List[List[torch.Tensor]] = [[] for _ in range(R)]
    jc_moe_out: List[List[torch.Tensor]] = [[] for _ in range(R)]
    raw_exp_mass = torch.zeros((R, 256), dtype=torch.float64)
    jc_exp_mass = torch.zeros((R, 256), dtype=torch.float64)

    for si, (txt, ids) in enumerate(seqs):
        t_ids = torch.tensor([ids], dtype=torch.long, device=engine.device)
        am = torch.ones_like(t_ids)

        out_raw = engine.forward_with_editor(t_ids, attention_mask=am, record_layers=all_layers, record_routing=True)
        fw_strict.reset_logs()
        allow_m = build_dynamic_context_whitelist(engine.tokenizer, txt, vm["stem_to_ids"], engine.V)
        fw_strict.set_context_whitelist(allow_m)
        out_jc = engine.forward_with_editor(
            t_ids, attention_mask=am, editor=fw_strict, mirror_cap=1.28, record_layers=all_layers, record_routing=True
        )

        # Skip first 8 sink tokens for clean statistics
        for L in range(R):
            raw_m_in[L].append(out_raw["m_in"][L][0, 8:])
            raw_moe_out[L].append(out_raw["moe_out"][L][0, 8:])
            jc_m_in[L].append(out_jc["m_in"][L][0, 8:])
            jc_moe_out[L].append(out_jc["moe_out"][L][0, 8:])

            ti_r = out_raw["routing"][L]["top_i"][8:].reshape(-1)
            tw_r = out_raw["routing"][L]["top_w"][8:].float().reshape(-1)
            raw_exp_mass[L].scatter_add_(0, ti_r.long(), tw_r.double())

            ti_j = out_jc["routing"][L]["top_i"][8:].reshape(-1)
            tw_j = out_jc["routing"][L]["top_w"][8:].float().reshape(-1)
            jc_exp_mass[L].scatter_add_(0, ti_j.long(), tw_j.double())

        if (si + 1) % 16 == 0 or si == len(seqs) - 1:
            print(f"  [trajectories] {si+1}/{len(seqs)} done ({time.time()-t0:.1f}s)", flush=True)

    # Free J_hc + firewall before per-layer weight attribution (keeps VRAM < 26 GB!)
    del J_hc, fw_strict, lens_sd
    torch.cuda.empty_cache()

    # 3. Per-layer J-Space Neuron Attribution + Compressibility Audit
    print("[phase3] Computing all-40-layer J-Space neuron attribution & 1-room fit diagnostics...", flush=True)
    w_j_allow_all = torch.zeros((R, 256, 512), dtype=torch.float16)
    w_j_ban_all = torch.zeros((R, 256, 512), dtype=torch.float16)
    jclean_score_all = torch.zeros((R, 256, 512), dtype=torch.float16)
    layer_reports: List[Dict[str, Any]] = []

    for L in range(R):
        J_L = J_mlp[L]  # [D, D] on GPU
        # Pull layer metrics onto GPU
        X_jc = torch.cat(jc_m_in[L], dim=0).to(engine.device)      # [N, D]
        Y_jc = torch.cat(jc_moe_out[L], dim=0).to(engine.device)   # [N, D]
        Y_raw = torch.cat(raw_moe_out[L], dim=0).to(engine.device) # [N, D]
        N = X_jc.shape[0]

        # Rank & routing metrics
        sv_raw_amb = torch.linalg.svdvals(Y_raw[:: max(1, N // 2048)])
        sv_jc_amb = torch.linalg.svdvals(Y_jc[:: max(1, N // 2048)])
        sv_raw_js = torch.linalg.svdvals((Y_raw[:: max(1, N // 2048)]) @ J_L.T)
        sv_jc_js = torch.linalg.svdvals((Y_jc[:: max(1, N // 2048)]) @ J_L.T)

        pr = (raw_exp_mass[L] / raw_exp_mass[L].sum().clamp_min(1e-12)).clamp_min(1e-15)
        pj = (jc_exp_mass[L] / jc_exp_mass[L].sum().clamp_min(1e-12)).clamp_min(1e-15)
        k_eff_raw = float(math.exp(-(pr * pr.log()).sum().item()))
        k_eff_jc = float(math.exp(-(pj * pj.log()).sum().item()))

        # Per-neuron J-Space weight write attribution across all 256*512 neurons!
        # Let M_allow = J_L^T G_allow J_L, M_ban = J_L^T G_ban J_L -> energy of d_c is d_c^T M d_c!
        M_allow = J_L.T @ G_allow @ J_L
        M_ban = J_L.T @ G_ban @ J_L
        W_dn = engine.moe_nf4[L].dequant_all_down_fp32()  # [256, D, 512]
        # Compute quadratic forms vectorized: [256, 512]
        # D_flat: [256*512, D]
        D_flat = W_dn.permute(0, 2, 1).reshape(-1, D)
        d_norm2 = (D_flat ** 2).sum(dim=-1).clamp_min(1e-12)
        e_allow = ((D_flat @ M_allow) * D_flat).sum(dim=-1).clamp_min(0.0) / d_norm2
        e_ban = ((D_flat @ M_ban) * D_flat).sum(dim=-1).clamp_min(0.0) / d_norm2
        del W_dn, D_flat
        torch.cuda.empty_cache()

        # Live J-Clean activation variance for every neuron (weighted by expert routing!)
        W_g, W_u = engine.moe_nf4[L].dequant_all_gate_up_fp32()  # [256, 512, D]
        # Sample up to 1024 J-Clean token inputs for exact conditional firing energy
        X_sub = X_jc[:: max(1, N // 1024)]
        r_logits = F.linear(X_sub, engine.layers[L].mlp.gate.weight.float())
        tv, ti = torch.topk(r_logits, k=8, dim=-1)
        tw = F.softmax(tv, dim=-1)
        neuron_jc_e = torch.zeros((256, 512), device=engine.device, dtype=torch.float32)
        for e in range(256):
            mask_e = (ti == e)
            if not bool(mask_e.any().item()):
                continue
            tok_idx, slot_idx = mask_e.nonzero(as_tuple=True)
            we = tw[tok_idx, slot_idx].unsqueeze(-1)  # [m, 1]
            xe = X_sub.index_select(0, tok_idx)       # [m, D]
            act = capped_silu(F.linear(xe, W_g[e]), 1.28) * F.linear(xe, W_u[e])  # [m, 512]
            neuron_jc_e[e] = ((we * act) ** 2).sum(dim=0) / float(X_sub.shape[0])

        # Pure J-Space Reasoning Score: high J-Clean active energy * allowed-to-banned J-space purity!
        ea_2d = e_allow.view(256, 512)
        eb_2d = e_ban.view(256, 512)
        purity = ea_2d / (ea_2d + eb_2d + 1e-8)
        j_score = neuron_jc_e.sqrt() * (0.25 + purity) * d_norm2.view(256, 512).sqrt()

        w_j_allow_all[L] = ea_2d.to(torch.float16).cpu()
        w_j_ban_all[L] = eb_2d.to(torch.float16).cpu()
        jclean_score_all[L] = j_score.to(torch.float16).cpu()

        rep: Dict[str, Any] = {
            "layer": L,
            "k_eff_raw": round(k_eff_raw, 2),
            "k_eff_jclean": round(k_eff_jc, 2),
            "raw_amb_er": spectrum_metrics_from_sv(sv_raw_amb)["eff_rank"],
            "jc_amb_er": spectrum_metrics_from_sv(sv_jc_amb)["eff_rank"],
            "raw_js_er": spectrum_metrics_from_sv(sv_raw_js)["eff_rank"],
            "jc_js_er": spectrum_metrics_from_sv(sv_jc_js)["eff_rank"],
            "mean_j_purity": round(float(purity.mean().item()), 4),
        }

        # Direct 1-room (<2.95B -> K=3545 neurons/L) closed-form diagnostic on stride layers!
        if L % max(1, int(args.fit_stride)) == 0 or L == R - 1:
            n_tr = int(N * 0.8)
            # Pick balanced top-K switches across experts (prevents single-expert hogging!)
            per_e = max(1, int(args.single_room_k) // 256)
            rem = int(args.single_room_k) - per_e * 256
            sel_g_list, sel_u_list = [], []
            top_per_e = torch.topk(j_score, k=min(per_e + 1, 512), dim=-1).indices  # [256, per_e+1]
            for e in range(256):
                take = per_e + (1 if e < rem else 0)
                cols = top_per_e[e, :take]
                sel_g_list.append(W_g[e, cols])
                sel_u_list.append(W_u[e, cols])
            W_g_sel = torch.cat(sel_g_list, dim=0)
            W_u_sel = torch.cat(sel_u_list, dim=0)

            rep["one_room_jclean_fit"] = fit_single_room_diagnostic(
                X_jc[:n_tr], Y_jc[:n_tr], X_jc[n_tr:], Y_jc[n_tr:], W_g_sel, W_u_sel, J_L, mirror_cap=1.28,
                include_w0_spine=False,
            )
            rep["w0_plus_swiglu_jclean_fit"] = fit_single_room_diagnostic(
                X_jc[:n_tr], Y_jc[:n_tr], X_jc[n_tr:], Y_jc[n_tr:], W_g_sel, W_u_sel, J_L, mirror_cap=1.28,
                include_w0_spine=True,
            )
            X_raw_all = torch.cat(raw_m_in[L], dim=0).to(engine.device)
            rep["one_room_raw_fit"] = fit_single_room_diagnostic(
                X_raw_all[:n_tr], Y_raw[:n_tr], X_raw_all[n_tr:], Y_raw[n_tr:], W_g_sel, W_u_sel, J_L, mirror_cap=1.28,
                include_w0_spine=False,
            )
            del X_raw_all, W_g_sel, W_u_sel

        layer_reports.append(rep)
        if L % 4 == 0 or L == R - 1:
            fit_s = ""
            if "one_room_jclean_fit" in rep:
                fj = rep["one_room_jclean_fit"]
                fw0 = rep["w0_plus_swiglu_jclean_fit"]
                fr = rep["one_room_raw_fit"]
                fit_s = (
                    f" | 1-Room(3545): amb={fj['amb_val_cos']:.3f}/JS={fj['jspace_val_cos']:.3f} | "
                    f"W0+2860: amb={fw0['amb_val_cos']:.3f}/JS={fw0['jspace_val_cos']:.3f} "
                    f"(vs Raw JS={fr['jspace_val_cos']:.3f})"
                )
            print(
                f"  L{L:02d}: K_eff {rep['k_eff_raw']:.0f}->{rep['k_eff_jclean']:.0f} | "
                f"Amb_er {rep['raw_amb_er']:.0f}->{rep['jc_amb_er']:.0f} | "
                f"JS_er {rep['raw_js_er']:.0f}->{rep['jc_js_er']:.0f}{fit_s}",
                flush=True,
            )

        del X_jc, Y_jc, Y_raw, W_g, W_u
        torch.cuda.empty_cache()
        # Free raw CPU lists for layer L once processed
        raw_m_in[L].clear()
        raw_moe_out[L].clear()
        jc_m_in[L].clear()
        jc_moe_out[L].clear()

    scores_path = out_dir / "jspace_circuit_scores_40L.safetensors"
    save_safetensors(
        {
            "w_j_allow": w_j_allow_all,
            "w_j_ban": w_j_ban_all,
            "jclean_score": jclean_score_all,
            "raw_exp_mass": raw_exp_mass.float(),
            "jc_exp_mass": jc_exp_mass.float(),
        },
        str(scores_path),
    )

    out_json = out_dir / "jspace_phase3_circuit_xray.json"
    _atomic_json_save(
        {
            "phase": "phase3_jspace_circuit_xray",
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "n_seqs": len(seqs),
            "single_room_k": int(args.single_room_k),
            "layers": layer_reports,
        },
        out_json,
    )
    print(f"[phase3] COMPLETE in {(time.time()-t0)/60.0:.2f} min -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
