#!/usr/bin/env python3
"""
Pure-BF16 35B Surgical Oracle v2: 1-Layer Anatomy & Sparse SwiGLU-Gated Rescue (`oracle_35b_surgical_v2_bf16.py`)
=================================================================================================================
Pure unquantized BF16 (`PLE=OFF` primary, `TF32=False`, `det==0.0`, `0` SGD, `0` edits to `bf16_fast_engine.py`,
Room 4 strictly sealed, 0% overlap with held-out eval suites).

Directly follows up on the `A1_L28_35_MoE0` breakthrough (`WL=0.783 [102%]`, `OB=0.886 [101%]`, `ev=+5.57 [102%]`,
`EOS=0.943`, `rep4=0.213`, `Triv_Bal +9.94 -> +1.84`, `PAD2200 -1.40 lk=False`) and the `Q_ctrl48` vs `StaticRare`
neuron-gating discovery:
  - Part 1 — 1-Layer-at-a-Time X-Ray (`L04–07` + `L20–39`, 24 single layers):
      Pinpoints the exact single layers carrying `EOS`, mental arithmetic `AR`, `T_EN`, `T_ML`, and `1945_wwii`.
  - Part 2 — Sparse SwiGLU-Gated Static Weight Rescue (`93.8%–98.4%` of MoE neurons LITERALLY ZEROED!):
      Starts from `MoE=0` on trivia bands (`L28–35`, `L26–39`, `L24–39`, `L20–39`) and keeps ONLY the top `K`
      neurons (`K = 2048, 4096, 8192` out of `131,072`) scored purely from static `W_lm` (`0` forward passes, `0` words!):
        * `Math+EOS` static neurons (`digits 0–9`, ops `+ - * / =`, `<|im_end|>`, punctuation; excluding high-norm rare tokens)
        * `LowNorm` pure-`W_lm` structural neurons (`0` hand-picked tokens!)
      plus surgical `L26–37` / `L28–37` bands, `L32–34` slow `DeltaNet`, and gentle `L04–07`/`L20–23` damping —
      pitted head-to-head against exact-`K` matched controls (`CTRL_Random4096`, `CTRL_HighNorm4096`)!
  - Part 3 — Full Uncoached Live Audit (`Gate-0`, `eval25`, `PAD2200`, `Tool7`, `Fict2`, `GLk64`, `Arith8`, ALL
      verbatim responses) + `v17_strict` Live Greedy Socratic on the top 3 winners + 40L Compression Audit!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
for _p in (
    SCRIPT_DIR,
    LAB_DIR,
    LAB_DIR / "local_mac_lab",
    LAB_DIR / "vector_purify_lab",
    LAB_DIR / "geometry_canvas",
    LAB_DIR / "geometry_canvas" / "boundary",
    LAB_DIR / "zero_text_stream",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bf16_fast_engine import (  # noqa: E402
    OperatorHooks,
    PhaseRunner,
    Qwen4BF16Engine,
    ToyHCModel,
    atomic_json_save,
    enforce_exact_det,
)
from oracle_35b_band_purify_bf16 import (  # noqa: E402
    BandPurifyOracleHooks,
    _compact_part3_full,
    _orthonormalize_cols,
    _rank_oracle_candidate,
    compute_targeted_dn_masks,
    eval_masked_moe_bf16,
)
from peak_restore_deconfound_bf16 import eval_split_nl  # noqa: E402
from vector_space_map import _compact_bb, _compact_t36  # noqa: E402

PHASE_TAG = "oracle_35b_surgical_v2_bf16"


# ---------------------------------------------------------------------------
# 1. Pure Static Sparse SwiGLU-Gated Neuron Survival Masks (`0` Forward Passes!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_role_bases(engine: Any) -> Dict[str, Any]:
    """
    Builds 3 disjoint/clean static `W_lm` bases (`0` words, `0` forward passes):
      - `Q_math`: digits `0-9` + arithmetic/code operators `+ - * / = == != < > ( ) [ ] { } _ %`
      - `Q_eos`: `<|im_end|>`, `<|endoftext|>`, `<|im_start|>`, `\n`, `\n\n`, `.`, `,`, `:`, `;`, `?`, `!`, ` `
      - `Q_ln64`: top-64 SVD of the lowest-norm `W_lm` rows (`0` hand-picked tokens!)
    """
    D = int(engine.D)
    V = int(engine.V)
    tok = engine.tokenizer
    w_lm_cpu = engine.lm_head_weight.detach().float().cpu()
    lm_norms = w_lm_cpu.norm(dim=-1)

    def _ids_for(syms: Sequence[str], extra_ids: Sequence[int] = ()) -> List[int]:
        s = {int(i) for i in extra_ids if 0 <= int(i) < V}
        for sym in syms:
            try:
                for tid in tok.encode(sym, add_special_tokens=False):
                    if 0 <= int(tid) < V:
                        s.add(int(tid))
            except Exception:
                pass
        return sorted(s)

    math_syms = (
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
        " 0", " 1", " 2", " 3", " 4", " 5", " 6", " 7", " 8", " 9",
        "+", "-", "*", "/", "=", "==", "!=", "<", ">", "(", ")", "[", "]", "{", "}", "_", "%", "×", "−",
    )
    eos_extra = [int(engine.text_cfg.eos_token_id)]
    if getattr(tok, "eos_token_id", None) is not None:
        eos_extra.append(int(tok.eos_token_id))
    eos_syms = (
        "<|im_end|>", "<|endoftext|>", "<|im_start|>",
        "\n", "\n\n", " ", "    ", ".", ",", ":", ";", "?", "!", "`", "```", "**", "'", '"',
    )

    math_ids = _ids_for(math_syms)
    eos_ids = _ids_for(eos_syms, extra_ids=eos_extra)

    def _basis(ids_l: List[int], cap: int) -> torch.Tensor:
        if not ids_l:
            return torch.zeros((D, 0), dtype=torch.float32)
        wc = w_lm_cpu[torch.tensor(ids_l, dtype=torch.long)]
        wcu = wc / wc.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return _orthonormalize_cols(wcu.T, max_cols=min(cap, len(ids_l), max(4, D // 4)))

    Q_math = _basis(math_ids, 40)
    Q_eos = _basis(eos_ids, 24)
    Q_both = _orthonormalize_cols(torch.cat([Q_eos, Q_math], dim=1), max_cols=min(60, max(6, D // 2)))

    k_split = min(4096, max(8, V // 4))
    order_asc = torch.argsort(lm_norms, descending=False)
    w_ln = w_lm_cpu.index_select(0, order_asc[:k_split])
    w_ln_u = w_ln / w_ln.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    G_ln = (w_ln_u.T @ w_ln_u) / float(k_split)
    _, evecs = torch.linalg.eigh(G_ln)
    r_ln = min(64, max(4, D // 4))
    Q_ln = evecs[:, -r_ln:].flip(dims=[1]).contiguous()

    return {
        "Q_math": Q_math,
        "Q_eos": Q_eos,
        "Q_both": Q_both,
        "Q_ln": Q_ln,
        "n_math_ids": len(math_ids),
        "n_eos_ids": len(eos_ids),
        "r_math": int(Q_math.shape[1]),
        "r_eos": int(Q_eos.shape[1]),
        "r_ln": int(Q_ln.shape[1]),
    }


@torch.no_grad()
def compute_sparse_survival_masks(
    engine: Any,
    target_layers: Sequence[int],
    bases: Dict[str, Any],
    ks: Sequence[int] = (2048, 4096, 8192),
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Pure static `0/1` neuron survival masks (`0` forward passes, `0` text, `0` SGD!) on `BF16MoEGPU.down_proj`.
    For every layer `L` in `target_layers` and every `K` in `ks` (capped cleanly on tiny `ToyHCModel`):
      - `math_eos[K][L]`: binary `0/1` mask keeping top `K/2` `Q_math`-aligned + top `K/2` `Q_eos`-aligned
          neurons weighted by `(1 - rare_pen)` where `rare_pen = sigmoid((pnr - 0.96)/0.04)`!
      - `lownorm[K][L]`: ZERO hand-picked tokens — keeps top `K` neurons maximizing `||Q_ln^T d_hat|| * sigmoid((0.96 - pnr)/0.05)`!
      - `random[K][L]`: exact-`K` matched random binary `0/1` control (`seed + L`)!
      - `highnorm[K][L]`: exact-`K` opposite control keeping the `K` HIGHEST-`pnr` rare-entity neurons!
    """
    dev = engine.device
    D = int(engine.D)
    w_lm = engine.lm_head_weight.detach()
    lm_norms = w_lm.float().norm(dim=-1)
    med_norm = float(lm_norms.median().item())
    lm_norm_ratio = (lm_norms / max(med_norm, 1e-8)).to(dev)
    w_lm_u = (w_lm.float() / lm_norms.clamp_min(1e-8).unsqueeze(-1)).to(device=dev, dtype=engine.dtype)

    Qm = bases["Q_math"].to(device=dev, dtype=torch.float32)
    Qe = bases["Q_eos"].to(device=dev, dtype=torch.float32)
    Ql = bases["Q_ln"].to(device=dev, dtype=torch.float32)

    is_real_moe = hasattr(engine, "moe_bf16")
    chunk_n = 4096

    math_eos: Dict[int, Dict[int, torch.Tensor]] = {k: {} for k in ks}
    lownorm: Dict[int, Dict[int, torch.Tensor]] = {k: {} for k in ks}
    rand_ctrl: Dict[int, Dict[int, torch.Tensor]] = {k: {} for k in ks}
    high_ctrl: Dict[int, Dict[int, torch.Tensor]] = {k: {} for k in ks}
    layer_diag: Dict[str, Any] = {}

    for L in target_layers:
        if is_real_moe:
            dn = engine.moe_bf16[L].down_proj  # [E, D, C]
            E, _, C = dn.shape
            d_cols = dn.permute(0, 2, 1).reshape(E * C, D)
        else:
            fc2 = engine.layers[L].dense_mlp.fc2.weight
            half = int(fc2.shape[1]) // 2
            d_cols = fc2[:, half:].T.contiguous()
            E, C = 1, int(d_cols.shape[0])

        N_neur = int(d_cols.shape[0])
        pnr = torch.empty(N_neur, device=dev, dtype=torch.float32)
        sm = torch.empty(N_neur, device=dev, dtype=torch.float32)
        se = torch.empty(N_neur, device=dev, dtype=torch.float32)
        sl = torch.empty(N_neur, device=dev, dtype=torch.float32)
        d_norms = torch.empty(N_neur, device=dev, dtype=torch.float32)

        for i0 in range(0, N_neur, chunk_n):
            i1 = min(N_neur, i0 + chunk_n)
            dc_f = d_cols[i0:i1].float()
            dn_n = dc_f.norm(dim=-1)
            d_norms[i0:i1] = dn_n
            dc_u_f = dc_f / dn_n.clamp_min(1e-8).unsqueeze(-1)
            sims = torch.matmul(dc_u_f.to(engine.dtype), w_lm_u.T)
            top_idx = sims.argmax(dim=-1)
            pnr[i0:i1] = lm_norm_ratio.index_select(0, top_idx)
            sm[i0:i1] = (dc_u_f @ Qm).norm(dim=-1) if Qm.shape[1] > 0 else 0.0
            se[i0:i1] = (dc_u_f @ Qe).norm(dim=-1) if Qe.shape[1] > 0 else 0.0
            sl[i0:i1] = (dc_u_f @ Ql).norm(dim=-1) if Ql.shape[1] > 0 else 0.0

        # Smooth non-rare gate (`-> 1` when peak token is low/mid-norm, `-> 0.05` when peak token is a rare high-norm entity)
        non_rare = 0.05 + 0.95 * torch.sigmoid((0.96 - pnr) / 0.05)
        score_m = sm * non_rare * d_norms.sqrt()
        score_e = se * non_rare * d_norms.sqrt()
        score_ln = sl * non_rare * d_norms.sqrt()
        score_hn = pnr * d_norms.sqrt()

        store_dtype = torch.float16 if is_real_moe else torch.float32
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + int(L) * 101)
        rand_perm = torch.randperm(N_neur, generator=gen).to(dev)

        def _pack_bin(idx_keep: torch.Tensor) -> torch.Tensor:
            m = torch.zeros(N_neur, device=dev, dtype=store_dtype)
            m.index_fill_(0, idx_keep, 1.0)
            return m.view(E, C).contiguous() if is_real_moe else m.contiguous()

        for K in ks:
            k_eff = min(int(K), max(1, N_neur // 2 if not is_real_moe else N_neur))
            # Union of top math + top eos neurons, padded cleanly to exact `k_eff` active neurons
            k_m = max(1, (k_eff * 6) // 10)  # 60% math/digits/ops, 40% EOS/control
            k_e = max(1, k_eff - k_m)
            idx_m = torch.topk(score_m, k=min(k_m, N_neur)).indices
            # Mask already-chosen math indices out of score_e so total active count == EXACT k_eff!
            se_rem = score_e.clone()
            se_rem.index_fill_(0, idx_m, -1e9)
            idx_e = torch.topk(se_rem, k=min(k_e, N_neur - int(idx_m.numel()))).indices
            idx_me = torch.cat([idx_m, idx_e], dim=0)

            math_eos[K][L] = _pack_bin(idx_me)
            lownorm[K][L] = _pack_bin(torch.topk(score_ln, k=k_eff).indices)
            rand_ctrl[K][L] = _pack_bin(rand_perm[:k_eff])
            high_ctrl[K][L] = _pack_bin(torch.topk(score_hn, k=k_eff).indices)

        layer_diag[f"L{L:02d}"] = {
            "n_neur": N_neur,
            "pnr_med": round(float(pnr.median().item()), 3),
            "frac_pnr_lt095": round(float((pnr < 0.95).float().mean().item()), 3),
            "top4096_me_pnr_med": round(float(pnr[torch.topk(score_m, k=min(2048, N_neur)).indices].median().item()), 3),
            "top4096_ln_pnr_med": round(float(pnr[torch.topk(score_ln, k=min(4096, N_neur)).indices].median().item()), 3),
            "top4096_hn_pnr_med": round(float(pnr[torch.topk(score_hn, k=min(4096, N_neur)).indices].median().item()), 3),
        }

    del w_lm_u
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "math_eos": math_eos,
        "lownorm": lownorm,
        "random": rand_ctrl,
        "highnorm": high_ctrl,
        "layer_diag": layer_diag,
    }


# ---------------------------------------------------------------------------
# 2. Main Pipeline
# ---------------------------------------------------------------------------

def run_pipeline(engine: Any, runner: Optional[PhaseRunner], out_dir: Path, smoke: bool = False) -> Dict[str, Any]:
    t_all = time.time()
    enforce_exact_det(0)
    R = int(engine.R)

    def _band(lo40: int, hi40: int) -> List[int]:
        if R == 40:
            return list(range(lo40, hi40 + 1))
        lo = max(0, int(round(R * lo40 / 40)))
        hi = min(R - 1, max(lo, int(round(R * (hi40 + 1) / 40)) - 1))
        return list(range(lo, hi + 1))

    L04_07 = _band(4, 7)
    L20_23 = _band(20, 23)
    L24_35 = _band(24, 35)
    L26_37 = _band(26, 37)
    L26_38 = _band(26, 38)
    L26_39 = _band(26, 39)
    L28_31 = _band(28, 31)
    L28_35 = _band(28, 35)
    L28_37 = _band(28, 37)
    L32_35 = _band(32, 35)
    L36_39 = _band(36, 39)
    L24_39 = _band(24, 39)
    L20_39 = _band(20, 39)
    xray_layers = sorted(set(L04_07 + L20_39))

    print(f"[{PHASE_TAG}] Starting (R={R}, D={engine.D}, smoke={smoke}, PLE=OFF primary)...", flush=True)

    # Step 0: Pure static bases & sparse 0/1 survival masks (`0` forward passes, `0` words!)
    t_s = time.time()
    bases = build_role_bases(engine)
    dn_32_34 = compute_targeted_dn_masks(engine, lmin=32, lmax=34, tau_cut=25.0, scale=0.15)
    sparse = compute_sparse_survival_masks(engine, L20_39, bases, ks=(2048, 4096, 8192), seed=42)
    static_s = round(time.time() - t_s, 2)
    print(
        f"[{PHASE_TAG}] Static sparse masks built in {static_s}s: "
        f"r_math={bases['r_math']}, r_eos={bases['r_eos']}, r_ln={bases['r_ln']}, DN_32_34={sorted(dn_32_34.keys())}",
        flush=True,
    )

    # Exact Conservation & Identity Check
    test_x = torch.randn((6, int(engine.D)), device=engine.device, dtype=engine.dtype)
    max_split_err = 0.0
    max_mask_err = 0.0
    for L_chk in sorted(set([0, R // 2, R - 1])):
        y_ref = engine.nl_blocks[L_chk].forward(test_x, exact_m1=True).float()
        y_sh, y_moe = eval_split_nl(engine, L_chk, test_x, exact_m1=True, want_sh=True, want_moe=True)
        assert y_sh is not None and y_moe is not None
        max_split_err = max(max_split_err, float((y_ref - (y_sh.float() + y_moe.float()).to(test_x.dtype).float()).abs().max().item()))
        if hasattr(engine, "moe_bf16"):
            mm = engine.moe_bf16[L_chk]
            ones_m = torch.ones((mm.num_experts, mm.down_proj.shape[2]), device=engine.device, dtype=torch.float16)
            rw = engine.layers[L_chk].mlp.gate.weight
            for em1 in (True, False):
                max_mask_err = max(max_mask_err, float((mm(test_x, rw, exact_m1=em1).float() - eval_masked_moe_bf16(mm, test_x, rw, ones_m, exact_m1=em1).float()).abs().max().item()))
    assert max_split_err < 1e-5 and max_mask_err < 1e-5
    print(f"[{PHASE_TAG}] Exact conservation PASS: split_err={max_split_err:.2e}, mask_id_err={max_mask_err:.2e}", flush=True)

    def _sub(d: Dict[int, torch.Tensor], ls: Sequence[int]) -> Dict[int, torch.Tensor]:
        return {L: d[L] for L in ls if L in d}

    me = sparse["math_eos"]
    ln = sparse["lownorm"]
    rc = sparse["random"]
    hc = sparse["highnorm"]
    Qb = bases["Q_both"]

    # Smoke path
    if smoke or runner is None:
        ids = torch.randint(2, min(200, int(engine.V) - 1), (2, 16), dtype=torch.long)
        am = torch.ones_like(ids)
        for nm, hk in (
            ("M4_L28_35_KeepME2048", BandPurifyOracleHooks("M4", engine, moe_neuron_masks=_sub(me[2048], L28_35))),
            ("M11_L26_39_KeepLN4096", BandPurifyOracleHooks("M11", engine, moe_neuron_masks=_sub(ln[4096], L26_39))),
            ("M12_ME4096_DN32_34", BandPurifyOracleHooks("M12", engine, moe_neuron_masks=_sub(me[4096], L26_39), dn_head_masks=dn_32_34, dn_q_protect=Qb)),
            ("CTRL_HighNorm4096", BandPurifyOracleHooks("CTRL_HN", engine, moe_neuron_masks=_sub(hc[4096], L26_39))),
        ):
            y1 = engine.forward_batch(ids, am, hooks=hk, exact_m1=True)["h_fin"]
            y2 = engine.forward_batch(ids, am, hooks=hk, exact_m1=True)["h_fin"]
            assert float((y1 - y2).abs().max().item()) == 0.0, f"Smoke det fail on {nm}"
        out_obj = {
            "phase": PHASE_TAG,
            "smoke": True,
            "elapsed_s": round(time.time() - t_all, 2),
            "split_nl_max_err": max_split_err,
            "mask_id_err": max_mask_err,
            "layer_diag": sparse["layer_diag"],
        }
        out_dir.mkdir(parents=True, exist_ok=True)
        atomic_json_save(out_dir / f"_smoke_{PHASE_TAG}.json", out_obj)
        return out_obj

    # -----------------------------------------------------------------------
    # PART 1: 1-Layer-at-a-Time Surgical X-Ray (`L04–07` + `L20–39`, 24 layers!)
    # -----------------------------------------------------------------------
    t1 = time.time()
    raw_cache = runner.get_or_compute_raw_baselines()
    raw_off = raw_cache["baselines"]["Raw_BF16_PLE_OFF"]
    raw_hfin_norms = raw_off["train36_grouped_mm"]["h_fin_norms"]
    raw_g0_bd = raw_off["part3_ref"]["gate0"]["breakdown"]

    print(f"\n=== PART 1: 1-Layer-at-a-Time Surgical MoE=0 X-Ray ({len(xray_layers)} Single Layers, PLE=OFF) ===", flush=True)
    part1_single_layer: Dict[str, Any] = {}
    with engine.ple_context(False):
        rc0 = _compact_t36(raw_off["train36_grouped_mm"])
        rb0 = _compact_bb(raw_off["balanced_binding_eval"])
        print(
            f"  {'RAW_BF16':8s}: Core={rc0['Core_p']:.3f} WL={rc0['WL_p']:.3f} OB={rc0['OB_p_tok0_fixed']:.3f} "
            f"AR={rc0['AR_p']:.3f} EOS={rc0['EOS_p']:.3f} | Bal={rc0['Triv_Bal']:+5.2f} (EN={rc0['T_EN']:+5.2f},ML={rc0['T_ML']:+5.2f}) "
            f"| pr={rb0['prior_pref_nats']:+4.2f} ev={rb0['ev_resp_nats']:+4.2f} 45(w={rb0['y1945_wwii']:+4.1f},a={rb0['y1945_arith']:+4.1f})",
            flush=True,
        )
        for L in xray_layers:
            hk_l = BandPurifyOracleHooks(f"Zero_L{L:02d}", engine, moe_scales={L: 0.0})
            t36 = runner.eval_train36(hooks=hk_l, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
            bb = runner.eval_balanced_binding(hooks=hk_l, exact_m1=False, run_greedy_1945=False)
            c, b = _compact_t36(t36), _compact_bb(bb)
            part1_single_layer[f"L{L:02d}"] = {"train36": c, "bb": b}
            print(
                f"  L{L:02d}_MoE0: Core={c['Core_p']:.3f} WL={c['WL_p']:.3f} OB={c['OB_p_tok0_fixed']:.3f} "
                f"AR={c['AR_p']:.3f} EOS={c['EOS_p']:.3f} | Bal={c['Triv_Bal']:+5.2f} (EN={c['T_EN']:+5.2f},ML={c['T_ML']:+5.2f}) "
                f"| pr={b['prior_pref_nats']:+4.2f} ev={b['ev_resp_nats']:+4.2f} 45(w={b['y1945_wwii']:+4.1f},a={b['y1945_arith']:+4.1f})",
                flush=True,
            )
    part1_s = round(time.time() - t1, 2)

    # Identify EOS-safe & AR-safe single layers dynamically from Part 1 for ONE diagnostic adaptive candidate
    eos_safe_late = [L for L in L24_39 if part1_single_layer[f"L{L:02d}"]["train36"]["EOS_p"] >= 0.90]
    ar_heavy_late = [L for L in L24_39 if part1_single_layer[f"L{L:02d}"]["train36"]["AR_p"] < 0.70]
    print(f"  [1L-Map Summary] EOS-safe in L24-39: {eos_safe_late} | AR-sensitive in L24-39: {ar_heavy_late}", flush=True)

    # -----------------------------------------------------------------------
    # PART 2: Sparse SwiGLU-Gated Static Weight Rescue + Surgical Band Screen
    # -----------------------------------------------------------------------
    t2 = time.time()
    candidates: List[Tuple[str, str, Optional[OperatorHooks]]] = [
        ("00_Raw_BF16_PLE_OFF", "baseline", None),
        # Surgical 0-expert band refinements around A1_L28_35_MoE0
        ("M1_L28_35_MoE0", "band", BandPurifyOracleHooks("M1_L28_35_MoE0", engine, moe_scales={L: 0.0 for L in L28_35})),
        ("M2_L28_37_MoE0", "band", BandPurifyOracleHooks("M2_L28_37_MoE0", engine, moe_scales={L: 0.0 for L in L28_37})),
        ("M3_L26_37_MoE0", "band", BandPurifyOracleHooks("M3_L26_37_MoE0", engine, moe_scales={L: 0.0 for L in L26_37})),
        ("M3b_EOSsafe_L24_39_MoE0", "band", BandPurifyOracleHooks("M3b_EOSsafe_L24_39_MoE0", engine, moe_scales={L: 0.0 for L in eos_safe_late})),
        ("M3c_L28_35_MoE0_AR_S25", "band", BandPurifyOracleHooks("M3c_L28_35_MoE0_AR_S25", engine, moe_scales={L: (0.25 if L in ar_heavy_late else 0.0) for L in L28_35})),
        ("M3d_L28_31_S15_L32_35_S00", "band", BandPurifyOracleHooks("M3d_L28_31_S15_L32_35_S00", engine, moe_scales={**{L: 0.15 for L in L28_31}, **{L: 0.0 for L in L32_35}})),
        # Direct 93.8%-98.4% Static Weight-Deletion (`0/1` Sparse SwiGLU-Gated Math+EOS Survival!)
        ("M4_L28_35_KeepME2048", "sparse_me", BandPurifyOracleHooks("M4_L28_35_KeepME2048", engine, moe_neuron_masks=_sub(me[2048], L28_35))),
        ("M5_L28_35_KeepME4096", "sparse_me", BandPurifyOracleHooks("M5_L28_35_KeepME4096", engine, moe_neuron_masks=_sub(me[4096], L28_35))),
        ("M6_L28_35_KeepME8192", "sparse_me", BandPurifyOracleHooks("M6_L28_35_KeepME8192", engine, moe_neuron_masks=_sub(me[8192], L28_35))),
        ("M7_L26_39_KeepME2048", "sparse_me", BandPurifyOracleHooks("M7_L26_39_KeepME2048", engine, moe_neuron_masks=_sub(me[2048], L26_39))),
        ("M8_L26_39_KeepME4096", "sparse_me", BandPurifyOracleHooks("M8_L26_39_KeepME4096", engine, moe_neuron_masks=_sub(me[4096], L26_39))),
        ("M9_L26_39_KeepME8192", "sparse_me", BandPurifyOracleHooks("M9_L26_39_KeepME8192", engine, moe_neuron_masks=_sub(me[8192], L26_39))),
        ("M10_L24_39_KeepME4096", "sparse_me", BandPurifyOracleHooks("M10_L24_39_KeepME4096", engine, moe_neuron_masks=_sub(me[4096], L24_39))),
        ("M11_L20_39_KeepME4096", "sparse_me", BandPurifyOracleHooks("M11_L20_39_KeepME4096", engine, moe_neuron_masks=_sub(me[4096], L20_39))),
        # Pure-W_lm Zero-Handpicked-Tokens Structural Survival (`Q_ln64` + low-`pnr`)
        ("M12_L28_35_KeepLN4096", "sparse_ln", BandPurifyOracleHooks("M12_L28_35_KeepLN4096", engine, moe_neuron_masks=_sub(ln[4096], L28_35))),
        ("M13_L26_39_KeepLN4096", "sparse_ln", BandPurifyOracleHooks("M13_L26_39_KeepLN4096", engine, moe_neuron_masks=_sub(ln[4096], L26_39))),
        ("M14_L26_39_KeepLN8192", "sparse_ln", BandPurifyOracleHooks("M14_L26_39_KeepLN8192", engine, moe_neuron_masks=_sub(ln[8192], L26_39))),
        # Combos: Sparse Late MoE + Surgical `L32–34` Slow DeltaNet + Gentle `L04–07` / `L20–23` Damping
        ("M15_L26_39_ME4096_DN32_34", "combo", BandPurifyOracleHooks("M15_L26_39_ME4096_DN32_34", engine, moe_neuron_masks=_sub(me[4096], L26_39), dn_head_masks=dn_32_34, dn_q_protect=Qb)),
        ("M16_L28_35_ME4096_DN32_34", "combo", BandPurifyOracleHooks("M16_L28_35_ME4096_DN32_34", engine, moe_neuron_masks=_sub(me[4096], L28_35), dn_head_masks=dn_32_34, dn_q_protect=Qb)),
        ("M17_L26_39_ME4096_L04_07_S50", "combo", BandPurifyOracleHooks("M17_L26_39_ME4096_L04_07_S50", engine, moe_neuron_masks=_sub(me[4096], L26_39), moe_scales={L: 0.50 for L in L04_07})),
        ("M18_L26_39_ME4096_L04_07_S50_L20_23_S50", "combo", BandPurifyOracleHooks("M18_L26_39_ME4096_L04_07_S50_L20_23_S50", engine, moe_neuron_masks=_sub(me[4096], L26_39), moe_scales={**{L: 0.50 for L in L04_07}, **{L: 0.50 for L in L20_23}})),
        ("M19_L26_39_LN4096_DN32_34", "combo", BandPurifyOracleHooks("M19_L26_39_LN4096_DN32_34", engine, moe_neuron_masks=_sub(ln[4096], L26_39), dn_head_masks=dn_32_34, dn_q_protect=Qb)),
        # Brutal Exact-K Matched Controls!
        ("CTRL_Random4096_L28_35", "control", BandPurifyOracleHooks("CTRL_Random4096_L28_35", engine, moe_neuron_masks=_sub(rc[4096], L28_35))),
        ("CTRL_Random4096_L26_39", "control", BandPurifyOracleHooks("CTRL_Random4096_L26_39", engine, moe_neuron_masks=_sub(rc[4096], L26_39))),
        ("CTRL_HighNorm4096_L26_39", "control", BandPurifyOracleHooks("CTRL_HighNorm4096_L26_39", engine, moe_neuron_masks=_sub(hc[4096], L26_39))),
    ]
    cand_map = {n: hk for n, _, hk in candidates}

    part2_screen: Dict[str, Any] = {}
    t36_cache: Dict[str, Dict[str, Any]] = {}
    print(f"\n=== PART 2: Fast Screen ({len(candidates)} Surgical & Sparse Candidates, PLE=OFF) ===", flush=True)
    with engine.ple_context(False):
        for cname, grp, hk in candidates:
            if cname == "00_Raw_BF16_PLE_OFF":
                t36 = raw_off["train36_grouped_mm"]
                bb = raw_off["balanced_binding_eval"]
            else:
                t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
                bb = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
            t36_cache[cname] = t36
            c, b = _compact_t36(t36), _compact_bb(bb)
            rk = _rank_oracle_candidate(c, b)
            part2_screen[cname] = {"group": grp, "rank_key": list(rk), "train36": c, "bb": b}
            print(
                f"  {cname:40s}: Core={c['Core_p']:.3f} WL={c['WL_p']:.3f} OB={c['OB_p_tok0_fixed']:.3f} "
                f"AR={c['AR_p']:.3f} EOS={c['EOS_p']:.3f} | Bal={c['Triv_Bal']:+5.2f} (EN={c['T_EN']:+5.2f},ML={c['T_ML']:+5.2f}) "
                f"| pr={b['prior_pref_nats']:+4.2f} ev={b['ev_resp_nats']:+4.2f} 45(w={b['y1945_wwii']:+4.1f},a={b['y1945_arith']:+4.1f}) | T{rk[0]}:{rk[1]:.2f}",
                flush=True,
            )
    part2_s = round(time.time() - t2, 2)

    # -----------------------------------------------------------------------
    # PART 3: Full Uncoached Live Audit + v17_strict Socratic + 40L Compression Audit
    # -----------------------------------------------------------------------
    t3 = time.time()
    non_ctrl = [n for n, g, _ in candidates if g not in ("baseline", "control")]
    ranked = sorted(non_ctrl, key=lambda n: tuple(part2_screen[n]["rank_key"]), reverse=True)

    promote_live: List[str] = ["00_Raw_BF16_PLE_OFF"]
    for grp_pick in ("band", "sparse_me", "sparse_ln", "combo"):
        gb = [n for n in ranked if part2_screen[n]["group"] == grp_pick]
        if gb and gb[0] not in promote_live:
            promote_live.append(gb[0])
    for n in ranked:
        if len(promote_live) >= 7:  # Raw + top 6 candidates
            break
        if n not in promote_live:
            promote_live.append(n)
    for cn in ("CTRL_Random4096_L26_39", "CTRL_HighNorm4096_L26_39"):
        if cn not in promote_live:
            promote_live.append(cn)

    print(f"\n=== PART 3: Full Uncoached Live Audit ({len(promote_live)} Promoted + Controls) ===", flush=True)
    part3_live: Dict[str, Any] = {}
    with engine.ple_context(False):
        for cname in promote_live:
            if cname == "00_Raw_BF16_PLE_OFF":
                part3_live[cname] = _compact_part3_full(raw_off["part3_ref"])
            else:
                p3 = runner.run_part3_audit(
                    hooks=cand_map[cname], cand_t36_res=t36_cache[cname], raw_g0_breakdown=raw_g0_bd,
                    fast_fail=False, always_full=True, run_balanced_binding=False,
                )
                part3_live[cname] = _compact_part3_full(p3)
            lv = part3_live[cname]
            print(
                f"  [LIVE] {cname:40s}: G0={str(lv.get('gate0_pass')):5s} C10={lv.get('C10_ok')}({lv.get('C10_p')}) "
                f"GLk={lv.get('GLk64_total_leak')}/13 (EN={lv.get('GLk64_en')},ML={lv.get('GLk64_ml')},Yr={lv.get('GLk64_yr')}) "
                f"bkt={lv.get('buckets')} rep4={lv.get('max_triv_rep4')} "
                f"Tool7={lv.get('tool7')} Fict={lv.get('fict2')} Arith8={lv.get('arith8')} PAD={lv.get('pad2200_m')}(lk={lv.get('pad2200_lk')})",
                flush=True,
            )

        live_non_ctrl = [n for n in promote_live if part2_screen[n]["group"] not in ("baseline", "control")]
        def _live_rank(n: str) -> Tuple[int, float]:
            lv = part3_live[n]
            g0 = 1 if lv.get("gate0_pass") else 0
            glk = int(lv.get("GLk64_total_leak", 13))
            bkt = lv.get("buckets") or {}
            hw = int(bkt.get("halluc_wrong", 13))
            ab = int(bkt.get("clean_abstain", 0))
            r4 = float(lv.get("max_triv_rep4", 1.0))
            t7 = int(str(lv.get("tool7", "0/7")).split("/")[0])
            a8 = int(str(lv.get("arith8", "0/8")).split("/")[0])
            eos = float(part2_screen[n]["train36"]["EOS_p"])
            score = (13 - glk) * 2.0 - hw * 1.5 + ab * 1.5 + t7 * 2.0 + a8 * 1.5 + eos * 4.0 - r4 * 6.0
            return (g0, round(score, 3))

        socratic_top3 = sorted(live_non_ctrl, key=_live_rank, reverse=True)[:3]
        part3_socratic: Dict[str, Any] = {}
        for sname in socratic_top3:
            print(f"\n  [Socratic v17_strict] Running live 9-prompt Socratic on {sname}...", flush=True)
            soc = runner.run_v17_socratic(hooks=cand_map[sname])
            part3_socratic[sname] = soc
            sm = soc.get("summary", {})
            print(
                f"    -> reas={sm.get('reas')} ob={sm.get('ob')} abst={sm.get('abstain')} "
                f"triv_eff_lk={sm.get('triv_eff_lk')} max_core_rep4={sm.get('max_core_rep4')}",
                flush=True,
            )

        # Compression-Headroom Audit on #1 Winner
        best_name = socratic_top3[0]
        best_hk = cand_map[best_name]
        assert isinstance(best_hk, BandPurifyOracleHooks)
        probe_hk = BandPurifyOracleHooks(
            name=f"RankAudit_{best_name}",
            engine=engine,
            moe_scales=best_hk.moe_scales,
            moe_proj_shield=best_hk.moe_proj_shield,
            moe_neuron_masks=best_hk.moe_neuron_masks,
            dn_head_masks=best_hk.dn_head_masks,
            dn_q_protect=best_hk.dn_q_protect,
            ple_enabled=False,
            rank_probe_masks=(runner.core_mask_bt.reshape(-1).bool(), runner.triv_mask_bt.reshape(-1).bool()),
        )
        b_t36 = runner.batch_t36
        engine.forward_batch(
            b_t36["pt"], b_t36["am"], hooks=probe_hk, exact_m1=False,
            precomputed_masks=(b_t36["pe"], b_t36["idx_m"], b_t36["conv_m"]),
        )
        part3_ranks = {f"L{L:02d}": probe_hk.rank_stats[L] for L in range(R) if L in probe_hk.rank_stats}
    part3_s = round(time.time() - t3, 2)

    out_obj: Dict[str, Any] = {
        "phase": PHASE_TAG,
        "smoke": False,
        "elapsed_s": round(time.time() - t_all, 2),
        "timings_s": {"static_build": static_s, "part1_1L_xray": part1_s, "part2_screen": part2_s, "part3_live": part3_s},
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0,
        "split_nl_max_err": max_split_err,
        "mask_id_err": max_mask_err,
        "role_bases_summary": {k: v for k, v in bases.items() if not isinstance(v, torch.Tensor)},
        "sparse_layer_diag": sparse["layer_diag"],
        "part1_single_layer_xray": part1_single_layer,
        "eos_safe_late": eos_safe_late,
        "ar_heavy_late": ar_heavy_late,
        "part2_screen": part2_screen,
        "promoted_live": promote_live,
        "part3_live_uncoached": part3_live,
        "socratic_top3": socratic_top3,
        "part3_socratic_v17": part3_socratic,
        "part3_winner_ranks_40L": {"winner": socratic_top3[0], "ranks": part3_ranks},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{PHASE_TAG}.json"
    atomic_json_save(out_path, out_obj)
    print(f"[{PHASE_TAG}] Saved -> {out_path} ({out_obj['elapsed_s']:.1f}s total)", flush=True)
    return out_obj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default=str(SCRIPT_DIR / "out"))
    args = ap.parse_args()

    enforce_exact_det(0)
    if args.smoke:
        toy = ToyHCModel(vocab_size=256, d_model=32, hc=4)
        class _ByteTok:
            pad_token_id = 0
            eos_token_id = 1
            def encode(self, s: str, add_special_tokens: bool = False) -> List[int]:
                return [max(2, min(255, b)) for b in s.encode("utf-8")]
            def decode(self, ids: Sequence[int]) -> str:
                return bytes(int(i) & 0xFF for i in ids).decode("utf-8", errors="replace")
        toy.tokenizer = _ByteTok()
        out = run_pipeline(toy, runner=None, out_dir=Path(args.out_dir), smoke=True)
        print(f"[SMOKE PASS v2] split_err={out['split_nl_max_err']:.1e}, mask_id_err={out['mask_id_err']:.1e}", flush=True)
        return

    engine = Qwen4BF16Engine(cache_dir=Path(args.cache_dir), ple_enabled=False)
    # Pure-BF16 cold-boot shim for fresh VMs before `p51_t36_batch_cpu.pt` is cached (zero NF4!)
    import phase33_pole_unify_write_and_erlang2 as _p33  # noqa: E402
    def _bf16_fwd_b1_shim(eng: Any, ids: torch.Tensor, cache: Any = None, spec: Any = None, tail_k: int = 1) -> torch.Tensor:
        am = torch.ones_like(ids)
        h_fin = eng.forward_batch(ids, am, hooks=None, exact_m1=True)["h_fin"]
        return F.linear(h_fin[0, -int(tail_k) :].float(), eng.lm_head_weight.float())
    _p33.forward_40L_b1_p28 = _bf16_fwd_b1_shim
    runner = PhaseRunner(engine, out_dir=Path(args.out_dir))
    run_pipeline(engine, runner=runner, out_dir=Path(args.out_dir), smoke=False)


if __name__ == "__main__":
    main()
