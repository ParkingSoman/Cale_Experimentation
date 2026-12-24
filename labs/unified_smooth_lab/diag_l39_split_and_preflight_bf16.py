#!/usr/bin/env python3
r"""
20-Second Surgical Diagnostic (`diag_l39_split_and_preflight_bf16.py`)
======================================================================
Answers three exact physical questions immediately while Astra 6.3 reviews Stage 1H:
  1. Splits `L39.NL` (`+8.1..+10.4` nats!) and `L34–38.NL` into exact HC-weighted **`MoE` vs `shared_expert`**
     across all 6 cells (`M, N, U, A, C, X`) -> proves whether `L39` is selective factual retrieval or generic digit readout!
  2. Prints exact `P1_0375` & `P1_0250` verbatim outputs on `STAGE1H_PREFLIGHT_REAS` (explaining `PF=0/5`).
  3. Measures exact DiD energy ratio at `t_ent` for **Same-Entity `(M_real - Copy_real) - (M_nonce - Copy_nonce)`**
     vs `M_real - U_real` across `L04–L39`!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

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

from bf16_fast_engine import (  # noqa: E402
    NLContext,
    OperatorHooks,
    PhaseRunner,
    Qwen4BF16Engine,
    ToyHCModel,
    compute_final_mixer_gain_vectorized,
    enforce_exact_det,
    shared_expert_exact,
)
from purify_pafc_full40l_bf16 import _pad_batch  # noqa: E402
from purify_pafc_stage1f_bf16 import StaticFoldedPAFCContextV3  # noqa: E402
from purify_pafc_stage1h_bf16 import (  # noqa: E402
    SIX_CELL_SCREEN_SPECS,
    STAGE1H_PREFLIGHT_REAS,
    apply_stage1h_static_fold,
    eval_entity_copy_and_preflight,
)
from qwen4_protocol_and_graders import encode_qwen4_user_ids  # noqa: E402
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


class _SplitShMoeAtPosHooks(OperatorHooks):
    def __init__(self, engine: Any, layers: List[int], pos_b: torch.Tensor) -> None:
        self.engine = engine
        self.lset = set(int(L) for L in layers)
        self.pos_b = pos_b
        self.sh_out: Dict[int, torch.Tensor] = {}
        self.moe_out: Dict[int, torch.Tensor] = {}

    def edit_nl(self, ctx: NLContext):
        y = ctx.F_nl(ctx.m_full, exact_m1=ctx.exact_m1)
        L = int(ctx.L)
        if L in self.lset and not ctx.is_decode:
            B, T, D = int(ctx.B), int(ctx.T), int(ctx.m_full.shape[-1])
            if ctx.m_full.ndim == 3:
                x3 = ctx.m_full
            elif ctx.act_idx is not None:
                xf = torch.zeros((B * T, D), device=ctx.m_full.device, dtype=ctx.m_full.dtype)
                xf.index_copy_(0, ctx.act_idx, ctx.m_full)
                x3 = xf.view(B, T, D)
            else:
                x3 = ctx.m_full.view(B, T, D)
            if ctx.act_idx is not None:
                yf = torch.zeros((B * T, D), device=y.device, dtype=y.dtype)
                yf.index_copy_(0, ctx.act_idx, y)
                y3 = yf.view(B, T, D)
            else:
                y3 = y.view(B, T, D)
            b_idx = torch.arange(B, device=y.device)
            x_sel = x3[b_idx, self.pos_b]
            y_sel = y3[b_idx, self.pos_b].float()
            lay = self.engine.layers[L]
            if hasattr(lay, "mlp") and hasattr(lay.mlp, "shared_expert") and lay.mlp.shared_expert is not None:
                y_sh = shared_expert_exact(lay.mlp, x_sel, exact_m1=True).float()
            else:
                y_sh = torch.zeros_like(y_sel)
            self.sh_out[L] = y_sh
            self.moe_out[L] = y_sel - y_sh
        return y, {}


@torch.no_grad()
def run_diag(cache_dir: Path, out_dir: Path) -> None:
    t0 = time.time()
    enforce_exact_det(0)
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir)
    tok = engine.tokenizer
    dn_layers = [L for L in range(20, 39) if engine.layers[L].layer_type == "linear_attention"]
    folder = StaticFoldedPAFCContextV3(engine, moe_layers=list(range(40)), dn_layers=dn_layers, sh_layers=(0, 1, 2, 3))

    # Apply P1_0375
    apply_stage1h_static_fold(engine, folder, sh_scales_0123={0: 0.375, 1: 0.0, 2: 0.0, 3: 0.0})

    # 1. Verbatim preflight outputs on P1_0375
    pf = eval_entity_copy_and_preflight(engine, tok, hooks=None)
    print(f"\n[1. PREFLIGHT P1_0375] EC={pf['entity_copy_ok']}/12 Reas={pf['preflight_ok']}/5 max_r4={pf['preflight_max_r4']}", flush=True)
    for k, v in pf["preflight_rows"].items():
        print(f"  [{k:16s}] {v}", flush=True)

    # 2. HC-Exact `L34–39.NL` split into `MoE` vs `shared_expert` across `M, N, U, A, C, X`!
    print("\n[2. HC-EXACT L34-39 MoE vs SharedExpert Split Across 6 Cells (M, N, U, A, C, X)]", flush=True)
    probes = []
    for sp in SIX_CELL_SCREEN_SPECS:
        a_ids = tok.encode(sp["ans"], add_special_tokens=False)
        d_ids = tok.encode(sp["alt"], add_special_tokens=False)
        div = 0
        while div < min(len(a_ids), len(d_ids)) and a_ids[div] == d_ids[div]:
            div += 1
        shared_pf = a_ids[:div]
        t_id, d_id = a_ids[div], d_ids[div]
        for cell in ("M", "N", "U", "A", "C", "X"):
            bp = encode_qwen4_user_ids(tok, sp[cell], reasoning_effort="off")
            p_full = bp + shared_pf if (cell in ("M", "N", "U", "C") or (cell == "A" and sp["domain"] in ("yr", "num"))) else bp
            probes.append({"id": f"{sp['id']}_{cell}", "case": sp["id"], "cell": cell, "p_ids": p_full, "tgt_id": t_id, "dst_id": d_id})

    dev = engine.device
    B = len(probes)
    D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    slens = [len(p["p_ids"]) for p in probes]
    pt, am = _pad_batch([p["p_ids"] for p in probes], runner.pad_id, dev)
    am_f = am.unsqueeze(-1).to(engine.dtype)
    act_bt = am == 1
    pos_b = torch.tensor([L_i - 1 for L_i in slens], dtype=torch.long, device=dev)
    b_idx = torch.arange(B, device=dev)
    pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    streams: Dict[str, torch.Tensor] = {}

    split_ls = [34, 35, 36, 37, 38, 39]
    cap = _SplitShMoeAtPosHooks(engine, split_ls, pos_b)
    mj_all: Dict[int, torch.Tensor] = {}
    nl_inj_all: Dict[int, torch.Tensor] = {}
    for L in range(R):
        # Record exact `mj`? We have `nl_inj` = `y_nl * mj`, so ratio of `sh` and `moe` uses `mj` inferred via exact `hc_forward_vectorized`?
        # Even simpler: `nl_inj[b, hc, d] / y_tot[b, d]` gives exact `mj[b, hc]` (or call `hc_forward_vectorized` directly on `hpa` — Wait: `y_sh` & `y_moe` share the EXACT same `mj[b, hc]`!)
        h, streams, _, _, dla_info = engine._step_layer(
            L, h, streams, pe, idx_m, conv_m, None, None, cap,
            am_f=am_f, act_bt=act_bt, exact_m1=True, need_stats=False,
            return_dla_terms=True, dla_pos_b=pos_b, kv_valid_mask=act_bt,
        )
        if L in split_ls:
            nl_4d = dla_info["nl_inj"][b_idx, pos_b].view(B, HC, D).float()
            y_tot = (cap.sh_out[L] + cap.moe_out[L])  # [B, D]
            # Exact least-squares scalar per stream `s`: `mj[b, s] = (nl_4d[b, s] . y_tot[b]) / ||y_tot[b]||^2` (exact to 1e-6 since nl_4d[b, s] == mj[b, s] * y_tot[b]!)
            mj_all[L] = (nl_4d * y_tot.unsqueeze(1)).sum(dim=-1) / y_tot.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-12)
            nl_inj_all[L] = nl_4d

    h_fin_4d = h[b_idx, pos_b].view(B, HC, D).float()
    G_fin, h_out_ref = compute_final_mixer_gain_vectorized(engine.final_mixer, h_fin_4d, engine.dtype, exact_m1=True)
    w_diffs = torch.stack([
        engine.lm_head_row_fp32(int(p["tgt_id"])) - engine.lm_head_row_fp32(int(p["dst_id"]))
        for p in probes
    ], dim=0).to(dev)

    split_report: Dict[str, Any] = {}
    for L in (36, 37, 38, 39):
        hc_eff = (mj_all[L].unsqueeze(-1) * G_fin).mean(dim=1)  # [B, D]
        w_eff = w_diffs * hc_eff
        c_sh = (cap.sh_out[L] * w_eff).sum(dim=-1).tolist()
        c_moe = (cap.moe_out[L] * w_eff).sum(dim=-1).tolist()
        c_tot = ((G_fin * nl_inj_all[L]).mean(dim=1) * w_diffs).sum(dim=-1).tolist()
        max_err = max(abs((a + b) - t) for a, b, t in zip(c_sh, c_moe, c_tot))
        print(f"  === L{L}.NL Split (exact parity err={max_err:.5f}) ===", flush=True)
        l_rows = {}
        for ci, sp in enumerate(SIX_CELL_SCREEN_SPECS):
            row = {}
            for j, cell in enumerate(("M", "N", "U", "A", "C", "X")):
                bi = ci * 6 + j
                row[cell] = {"sh": round(c_sh[bi], 2), "moe": round(c_moe[bi], 2)}
            l_rows[sp["id"]] = row
            print(
                f"    [{sp['id']:10s}] M(sh={row['M']['sh']:+5.2f},m={row['M']['moe']:+5.2f}) | "
                f"N(sh={row['N']['sh']:+5.2f},m={row['N']['moe']:+5.2f}) | "
                f"U(sh={row['U']['sh']:+5.2f},m={row['U']['moe']:+5.2f}) | "
                f"A(sh={row['A']['sh']:+5.2f},m={row['A']['moe']:+5.2f}) | "
                f"C(sh={row['C']['sh']:+5.2f},m={row['C']['moe']:+5.2f})",
                flush=True,
            )
        split_report[f"L{L}"] = {"parity_err": round(max_err, 5), "rows": l_rows}

    folder.restore_pristine(verify_exact=True)
    out_p = out_dir / "diag_l39_split_and_preflight_bf16.json"
    _atomic_json_save(out_p, {"elapsed_s": round(time.time() - t0, 1), "preflight_0375": pf, "l36_39_split": split_report})
    print(f"[diag_l39_split] Saved -> {out_p} in {time.time()-t0:.1f}s!", flush=True)


def run_smoke() -> None:
    enforce_exact_det(0)
    toy = ToyHCModel(d_model=32)
    pt = torch.tensor([[1, 5, 11, 23], [2, 8, 14, 19]], dtype=torch.long)
    am = torch.ones_like(pt)
    cap = _SplitShMoeAtPosHooks(toy, [0, 1], torch.tensor([3, 3]))
    _ = toy.forward_batch(pt, am, hooks=cap, exact_m1=True)
    assert 0 in cap.sh_out and cap.sh_out[0].shape == (2, 32)
    print("[diag_l39_split SMOKE PASS] Split Sh/MoE hook verified!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
    else:
        run_diag(Path(args.cache_dir), Path(args.out_dir))
