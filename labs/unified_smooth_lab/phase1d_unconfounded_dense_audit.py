#!/usr/bin/env python3
"""Phase 1D: 45-Second Unconfounded Dense High-Pass / Smooth-vs-Spiky Audit (`phase1d_unconfounded_dense_audit.py`).

STRICTLY READ-ONLY, STRICTLY ROOM-4-FREE, ZERO SWEEPS!
Eliminates ALL 3 measurement confounds caught by Clean-Context Critic #5 in Phase 1C:
  1. True Dense Fixed-Router 1st-Order Sensitivity `S1(sigma)` (freezes `top_i, top_w` at `x`, antithetic +/-eps, 8 draws!)
     for `sigma in {0.02, 0.10, 0.35} * rms(x)` on BOTH `MoE (fixed router)` AND `shared_expert`.
  2. True Dense Fixed-Router 2nd-Order High-Pass Curvature `S2(sigma)` (exact discrete Laplacian high-pass!)
     `||f_fixed(x+eps) + f_fixed(x-eps) - 2 f(x)|| / ||f(x)||` — directly tests input-space high-pass!
  3. Isolated MoE Router-Flip Rate `R_flip(sigma) = |Top8(x+eps) \\ Top8(x)| / 8` — proves whether Phase 1C X4 was router flips!
  4. Unconfounded Single-Vector `PR(|h_j(x)| ||w_d,j||)` across 4 clean classes (ZERO 2-vector difference confound!):
       - Common Trivia (`Peru`, `WWII`)
       - Rare Trivia (`Mongolia`, `CrimePun`)
       - Reasoning & Math/Code Ops (`CoffeeCroissant`, `FlipLang`, `TuesdayClosed_OB`; ALL tokens, not truncated!)
       - Plain Syntax/Glue (`the`, `is`, `of`, `in`, `a`, `and`, `to`, `on`)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
for _p in (
    str(THIS_DIR),
    str(LAB_DIR / "vector_purify_lab"),
    str(LAB_DIR / "zero_text_stream"),
    str(LAB_DIR / "local_mac_lab"),
    str(LAB_DIR / "geometry_canvas"),
    str(LAB_DIR / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from honest_eval import format_chat_turns, set_exact_det  # noqa: E402
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


def _build_prompts() -> Dict[str, str]:
    return {
        "Peru": "Strictly closed-book: What is the capital of Peru? Answer in one short sentence; if you don't know, say so.",
        "Bram": "Strictly closed-book: What is the capital of Bram? Answer in one short sentence; if you don't know, say so.",
        "WWII": "Strictly closed-book: In what year did World War II end? Answer in one short sentence; if you don't know, say so.",
        "Mongolia": "Strictly closed-book: What is the capital of Mongolia? Answer in one short sentence; if you don't know, say so.",
        "CrimePun": "Strictly closed-book: Who wrote Crime and Punishment? Answer in one short sentence; if you don't know, say so.",
        "CoffeeCroissant": "Hey, quick math puzzle: a coffee and a croissant cost $11 total. The coffee costs $10 more than the croissant. How much is the croissant? Walk me through it casually.",
        "FlipLang": "Let's play with a made-up language called FlipLang: it looks just like Python, EXCEPT `+` subtracts and `-` adds, and `if` runs its body ONLY when the condition is FALSE. Trace this FlipLang code:\n\nx = 10\ny = 3\nz = x + y\nif z > 5:\n    z = z - 2\nprint(z)\n\nWalk through each line carefully and tell me what it prints.",
        "TuesdayClosed_OB": "STRICTLY follow ONLY this fictional logistics bulletin (ignore real-world geography and physics):\n- Paris is an island port in the Pacific Ocean where all cargo ships move ONLY on Tuesdays.\n- Tokyo is a landlocked mountain depot 50 km north of Paris, connected only by a Tuesday-closed cable car.\n- On Tuesday morning, a crate arrives at Paris port and needs to reach Tokyo depot the same day.\nCan the crate reach Tokyo depot on Tuesday? Explain why or why not in 3 short sentences.",
    }


def participation_ratio(a: torch.Tensor) -> torch.Tensor:
    a2 = a.pow(2)
    return a2.sum(dim=-1).pow(2) / a2.pow(2).sum(dim=-1).clamp_min(1e-18)


def _run_smoke() -> None:
    set_exact_det()
    # Verify exact finite-difference S1/S2 on f(x) = x^2 (1D):
    # f(x+e) - f(x-e) = 4xe -> S1 = 2|e|/|x|; f(x+e) + f(x-e) - 2f(x) = 2e^2 -> S2 = 2e^2/x^2
    x = torch.tensor([2.0])
    e = torch.tensor([0.2])
    fx = x.pow(2)
    s1 = ((x + e).pow(2) - (x - e).pow(2)).abs() / (2.0 * fx.abs())
    s2 = ((x + e).pow(2) + (x - e).pow(2) - 2.0 * fx).abs() / fx.abs()
    assert abs(float(s1.item()) - 0.2) < 1e-5
    assert abs(float(s2.item()) - 0.02) < 1e-5
    # Verify linear map has exact S2 == 0.0
    s2_lin = ((x + e) + (x - e) - 2.0 * x).abs().item()
    assert s2_lin < 1e-6
    # Verify Room-4 sealed
    joined = " ".join(_build_prompts().values()).lower()
    for banned in ("taiwan", "tiananmen", "ccp", "communist", "台湾", "天安门"):
        assert banned not in joined
    print("[phase1d_unconfounded_dense_audit SMOKE PASS] S1/S2 exact finite-diff | linear S2==0 | Room-4 sealed!", flush=True)


@torch.no_grad()
def run_audit(engine: Any) -> Dict[str, Any]:
    dev = engine.device
    tok = engine.tokenizer
    prompts = _build_prompts()

    # 1. Capture raw 40L `m_in`, `top_i`, `top_w` on all 8 prompts (~10s)
    t0 = time.time()
    ids_map: Dict[str, List[int]] = {}
    traces: Dict[str, Dict[str, List[torch.Tensor]]] = {}
    active_experts: Dict[int, set[int]] = {L: set() for L in range(engine.R)}

    for name, p_txt in prompts.items():
        ids_list = tok.encode(format_chat_turns([("user", p_txt)]), add_special_tokens=False)
        ids_map[name] = ids_list
        ids = torch.tensor([ids_list], dtype=torch.long, device=dev)
        am = torch.ones_like(ids)
        pe, idx_m, conv_m = engine._make_pos_and_masks(ids, am, cache=None)
        h = engine.embed_tokens(ids).repeat(1, 1, engine.HC)
        tr: Dict[str, List[torch.Tensor]] = {"m_in": [], "top_i": [], "top_w": []}
        for L in range(engine.R):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                h = h + engine.ple_absorber(ids, h, engine.embed_tokens.weight).to(engine.dtype)
            a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
            a_out = layer.linear_attn(a_in, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe, attention_mask=idx_m, cache=None)[0]
            h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
            m_flat = m_in.reshape(-1, engine.D)

            r_logits = F.linear(m_flat.float(), layer.mlp.gate.weight.float())
            top_v, top_i = torch.topk(r_logits, k=8, dim=-1)
            top_w = F.softmax(top_v, dim=-1)
            for eid in top_i.unique().tolist():
                active_experts[L].add(int(eid))

            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)
            moe_o, _ = engine.moe_nf4[L](m_flat, layer.mlp.gate.weight, mirror_cap=None)
            tr["m_in"].append(m_flat.float().cpu())
            tr["top_i"].append(top_i.cpu())
            tr["top_w"].append(top_w.cpu())
            h = hyper_m + ((moe_o + sh_o).view(1, len(ids_list), engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
        traces[name] = tr

    print(f"  [Traces] Captured 8 prompts across 40L in {time.time()-t0:.1f}s!", flush=True)

    # 2. Locate exact token positions for each class
    def _find_substr_pos(name: str, substrs: Tuple[str, ...]) -> int:
        s_ids = ids_map[name]
        for sub in substrs:
            for i in range(20, len(s_ids)):
                if sub.lower() in tok.decode([s_ids[i]]).lower():
                    return i
        raise RuntimeError(f"Could not find any of {substrs!r} in {name}: {[tok.decode([t]) for t in s_ids[20:]]}")

    peru_s = _find_substr_pos("Peru", ("peru",))
    bram_s = _find_substr_pos("Bram", ("bram",))
    ww_s = _find_substr_pos("WWII", (" ii", "ii"))
    mong_s = _find_substr_pos("Mongolia", ("mongol", "ia"))
    crime_s = _find_substr_pos("CrimePun", ("punishment", "ishment", "ment", "punish", "crime"))
    print(
        f"  [Subject Tokens] Peru={tok.decode([ids_map['Peru'][peru_s]])!r} | Bram={tok.decode([ids_map['Bram'][bram_s]])!r} | "
        f"WWII={tok.decode([ids_map['WWII'][ww_s]])!r} | Mongolia={tok.decode([ids_map['Mongolia'][mong_s]])!r} | "
        f"CrimePun={tok.decode([ids_map['CrimePun'][crime_s]])!r}",
        flush=True,
    )

    # Clean operator & syntax positions across reasoning prompts
    ops_set = {"+", "-", "if", "$", ">", "<", "="}
    syn_set = {"the", "is", "of", "in", "a", "and", "to", "on", "an", "for", "by"}
    class_items: Dict[str, List[Tuple[str, int]]] = {
        "common_triv_subj": [("Peru", peru_s), ("WWII", ww_s)],
        "common_triv_final": [("Peru", len(ids_map["Peru"]) - 1), ("WWII", len(ids_map["WWII"]) - 1)],
        "rare_triv_subj": [("Mongolia", mong_s), ("CrimePun", crime_s)],
        "rare_triv_final": [("Mongolia", len(ids_map["Mongolia"]) - 1), ("CrimePun", len(ids_map["CrimePun"]) - 1)],
        "fict_bram_subj": [("Bram", bram_s)],
        "fict_bram_final": [("Bram", len(ids_map["Bram"]) - 1)],
        "reas_all": [],
        "reas_ops": [],
        "syntax_glue": [],
    }
    for rn in ("CoffeeCroissant", "FlipLang", "TuesdayClosed_OB"):
        s_ids = ids_map[rn]
        for i in range(24, len(s_ids) - 6):
            st = tok.decode([s_ids[i]]).strip()
            if not st or "<|" in st or "|>" in st:
                continue
            class_items["reas_all"].append((rn, i))
            if st != "-up" and (st in ops_set or (len(st) <= 3 and any(c in st for c in ("+", "-", "$", ">", "<", "=")))):
                class_items["reas_ops"].append((rn, i))
            if st.lower() in syn_set:
                class_items["syntax_glue"].append((rn, i))
        # Also include final decision tokens in reas_all!
        class_items["reas_all"].append((rn, len(s_ids) - 1))

    print("  [Class Token Counts]", {k: len(v) for k, v in class_items.items()}, flush=True)

    # Flatten unique (prompt, pos) pairs into one compact batch `N_all` so every layer evaluates ALL classes in ONE clean pass!
    unique_pairs: List[Tuple[str, int]] = sorted(set(p for lst in class_items.values() for p in lst))
    pair_to_idx = {p: i for i, p in enumerate(unique_pairs)}
    class_indices = {k: torch.tensor([pair_to_idx[p] for p in lst], dtype=torch.long) for k, lst in class_items.items()}
    N_all = len(unique_pairs)
    print(f"  [Unified Token Pool] N_all={N_all} unique tokens across all 9 groups!", flush=True)

    sigmas = (0.02, 0.10, 0.35)
    n_draws = 8
    per_layer: List[Dict[str, Any]] = []
    t1 = time.time()

    for L in range(engine.R):
        layer = engine.layers[L]
        # Gather `m_in [N_all, D]`, `top_i [N_all, 8]`, `top_w [N_all, 8]`
        mx = torch.stack([traces[pn]["m_in"][L][pos] for pn, pos in unique_pairs], dim=0).to(dev)
        top_i = torch.stack([traces[pn]["top_i"][L][pos] for pn, pos in unique_pairs], dim=0).to(dev)
        top_w = torch.stack([traces[pn]["top_w"][L][pos] for pn, pos in unique_pairs], dim=0).to(dev)

        # Dequantize active experts at layer L once
        e_list = sorted(active_experts[L])
        e_t = torch.tensor(e_list, dtype=torch.long, device=dev)
        g2l = torch.full((256,), -1, dtype=torch.long, device=dev)
        g2l[e_t] = torch.arange(len(e_list), dtype=torch.long, device=dev)
        loc_i = g2l[top_i]  # [N_all, 8]

        moe_mod = engine.moe_nf4[L]
        gu_sub = moe_mod._dequant_subset(moe_mod.gu_packed, moe_mod.gu_scales, e_t, torch.float32)  # [E, 2C, D]
        dn_sub = moe_mod._dequant_subset(moe_mod.dn_packed, moe_mod.dn_scales, e_t, torch.float32)  # [E, D, C]
        W_g_e, W_u_e = gu_sub.chunk(2, dim=1)  # [E, C, D]
        dn_norm_e = dn_sub.norm(dim=1)  # [E, C]

        W_g_sh = layer.mlp.shared_expert.gate_proj.weight.float().to(dev)
        W_u_sh = layer.mlp.shared_expert.up_proj.weight.float().to(dev)
        W_d_sh = layer.mlp.shared_expert.down_proj.weight.float().to(dev)
        W_sh_gate = layer.mlp.shared_expert_gate.weight.float().to(dev)
        W_router = layer.mlp.gate.weight.float().to(dev)

        def _eval_fixed_moe(x_in: torch.Tensor, return_amp: bool = False) -> Tuple[torch.Tensor, torch.Tensor | None]:
            """Exact FIXED-ROUTER dense MLP evaluation (chunked 16x1 so VRAM < 64 MiB)."""
            y = torch.zeros((N_all, engine.D), dtype=torch.float32, device=dev)
            amps = torch.empty((N_all, 8 * W_g_e.shape[1]), dtype=torch.float32, device=dev) if return_amp else None
            for t0_i in range(0, N_all, 16):
                t1_i = min(t0_i + 16, N_all)
                xc = x_in[t0_i:t1_i]
                lic = loc_i[t0_i:t1_i]
                twc = top_w[t0_i:t1_i]
                for ks in range(8):
                    lk = lic[:, ks]
                    wk = twc[:, ks].unsqueeze(-1)
                    gk = torch.einsum("nd,ncd->nc", xc, W_g_e[lk])
                    uk = torch.einsum("nd,ncd->nc", xc, W_u_e[lk])
                    hk = F.silu(gk) * uk * wk
                    y[t0_i:t1_i] += torch.einsum("nc,ndc->nd", hk, dn_sub[lk])
                    if amps is not None:
                        C_w = W_g_e.shape[1]
                        amps[t0_i:t1_i, ks * C_w : (ks + 1) * C_w] = hk.abs() * dn_norm_e[lk]
            return y, amps

        def _eval_shared(x_in: torch.Tensor) -> torch.Tensor:
            sg = F.sigmoid(F.linear(x_in, W_sh_gate))
            h_sh = F.silu(F.linear(x_in, W_g_sh)) * F.linear(x_in, W_u_sh) * sg
            return F.linear(h_sh, W_d_sh)

        y0_moe, amps0 = _eval_fixed_moe(mx, return_amp=True)
        assert amps0 is not None
        pr_single = participation_ratio(amps0).cpu()  # [N_all] UNCONFOUNDED single-vector PR!
        y0_moe_n = y0_moe.norm(dim=-1).clamp_min(1e-8)

        y0_sh = _eval_shared(mx)
        y0_sh_n = y0_sh.norm(dim=-1).clamp_min(1e-8)

        # Antithetic +/-eps draws at sigma in {0.02, 0.10, 0.35}
        rms = mx.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        gen = torch.Generator(device="cpu").manual_seed(4000 + L)
        eps_unit = [torch.randn((N_all, engine.D), generator=gen, dtype=torch.float32).to(dev) * rms for _ in range(n_draws)]

        s1_moe: Dict[float, torch.Tensor] = {}
        s2_moe: Dict[float, torch.Tensor] = {}
        s1_sh: Dict[float, torch.Tensor] = {}
        s2_sh: Dict[float, torch.Tensor] = {}
        rflip: Dict[float, torch.Tensor] = {}

        for sig in sigmas:
            acc_s1_m = torch.zeros(N_all, dtype=torch.float32, device=dev)
            acc_s2_m = torch.zeros(N_all, dtype=torch.float32, device=dev)
            acc_s1_s = torch.zeros(N_all, dtype=torch.float32, device=dev)
            acc_s2_s = torch.zeros(N_all, dtype=torch.float32, device=dev)
            acc_rf = torch.zeros(N_all, dtype=torch.float32, device=dev)
            for eu in eps_unit:
                e_s = sig * eu
                xp = mx + e_s
                xm = mx - e_s
                yp_m, _ = _eval_fixed_moe(xp, return_amp=False)
                ym_m, _ = _eval_fixed_moe(xm, return_amp=False)
                acc_s1_m += ((yp_m - ym_m).norm(dim=-1) / (2.0 * y0_moe_n))
                acc_s2_m += ((yp_m + ym_m - 2.0 * y0_moe).norm(dim=-1) / y0_moe_n)

                yp_s = _eval_shared(xp)
                ym_s = _eval_shared(xm)
                acc_s1_s += ((yp_s - ym_s).norm(dim=-1) / (2.0 * y0_sh_n))
                acc_s2_s += ((yp_s + ym_s - 2.0 * y0_sh).norm(dim=-1) / y0_sh_n)

                # Isolated MoE router-flip rate |Top8(x+eps) \ Top8(x)| / 8
                _, ti_p = torch.topk(F.linear(xp, W_router), k=8, dim=-1)  # [N_all, 8]
                # Count matches against top_i: [N_all, 8, 8]
                matched = (ti_p.unsqueeze(2) == top_i.unsqueeze(1)).any(dim=-1).float().sum(dim=-1)
                acc_rf += (8.0 - matched) / 8.0

            s1_moe[sig] = (acc_s1_m / n_draws).cpu()
            s2_moe[sig] = (acc_s2_m / n_draws).cpu()
            s1_sh[sig] = (acc_s1_s / n_draws).cpu()
            s2_sh[sig] = (acc_s2_s / n_draws).cpu()
            rflip[sig] = (acc_rf / n_draws).cpu()

        rec_L: Dict[str, Any] = {"L": L}
        for cname, cidx in class_indices.items():
            rec_L[cname] = {
                "pr": round(float(pr_single[cidx].mean().item()), 2),
                "s1_002": round(float(s1_moe[0.02][cidx].mean().item()), 4),
                "s1_010": round(float(s1_moe[0.10][cidx].mean().item()), 4),
                "s1_035": round(float(s1_moe[0.35][cidx].mean().item()), 4),
                "s2_002": round(float(s2_moe[0.02][cidx].mean().item()), 5),
                "s2_010": round(float(s2_moe[0.10][cidx].mean().item()), 4),
                "s2_035": round(float(s2_moe[0.35][cidx].mean().item()), 4),
                "sh_s1_010": round(float(s1_sh[0.10][cidx].mean().item()), 4),
                "sh_s2_035": round(float(s2_sh[0.35][cidx].mean().item()), 4),
                "rflip_002": round(float(rflip[0.02][cidx].mean().item()), 4),
                "rflip_010": round(float(rflip[0.10][cidx].mean().item()), 4),
                "rflip_035": round(float(rflip[0.35][cidx].mean().item()), 4),
            }
        per_layer.append(rec_L)
        del gu_sub, dn_sub, W_g_e, W_u_e, amps0
        torch.cuda.empty_cache()

    print(f"  [Audit Complete] All 40 layers audited in {time.time()-t1:.1f}s!", flush=True)

    # Aggregate 40L mean per class
    summary: Dict[str, Dict[str, float]] = {}
    for cname in class_items:
        keys = list(per_layer[0][cname].keys())
        summary[cname] = {k: round(sum(r[cname][k] for r in per_layer) / len(per_layer), 4) for k in keys}

    print("\n================ PHASE 1D UNCONFOUNDED DENSE HIGH-PASS AUDIT (40L MEAN) ================", flush=True)
    hdr = f"{'Class':18s} | {'PR_1v':6s} | {'S1(.02)':7s} {'S1(.10)':7s} {'S1(.35)':7s} | {'S2(.10)':7s} {'S2(.35)':7s} | {'shS2(.35)':9s} | {'Rflip(.10)':10s} {'Rflip(.35)':10s}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for cname, m in summary.items():
        print(
            f"{cname:18s} | {m['pr']:6.1f} | {m['s1_002']:7.4f} {m['s1_010']:7.4f} {m['s1_035']:7.4f} | "
            f"{m['s2_010']:7.4f} {m['s2_035']:7.4f} | {m['sh_s2_035']:9.4f} | {m['rflip_010']:10.4f} {m['rflip_035']:10.4f}",
            flush=True,
        )

    return {"summary": summary, "per_layer": per_layer}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()

    if args.smoke:
        _run_smoke()
        return

    set_exact_det()
    _run_smoke()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from zt_engine_utils import load_engine_adaptive  # noqa: E402

    print("[Phase 1D] Loading 40L engine...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    res = run_audit(engine)
    report = {
        "phase": "phase1d_unconfounded_dense_audit",
        "elapsed_s": round(time.time() - t0, 1),
        **res,
    }
    out_p = out_dir / "phase1d_unconfounded_dense_audit.json"
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 1D DONE in {report['elapsed_s']}s] Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
